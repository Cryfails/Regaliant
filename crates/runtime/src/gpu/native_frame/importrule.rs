//! The import rule of the live engine's windows (U3 of the live plan): what a range of the game's memory IS decides how the device
//! gets it. The rule reads the memory map's protection of every piece of the range; it never looks at an address, a module name, a
//! shader or a frame.
//!
//! | class | what it is | how the device gets it |
//! |---|---|---|
//! | `Writable` | CPU-writable memory (heap, data, direct and flexible memory) | imported in place (`VK_EXT_external_memory_host`), coherent types only |
//! | `ReadOnly` | pages the CPU cannot write (a module's relocated read-only data, a read-only mapping) | a copy in a system-memory buffer, made once: nothing can change the bytes while the pages stay read-only |
//! | `Code` | pages the CPU can execute (a module's code, the port's stubs) | refused `import_code_pages`: the GPU never reads them (the shader store holds the programs as device binaries) |
//!
//! A range is served by one buffer, so it must lie in one run of one class: a range that crosses a class boundary is refused
//! `import_mixed_protection`. A page with no access is the hole `arena_gap`.
//!
//! Why read-only pages are not imported: on this card's driver the import of a page the CPU cannot write is refused
//! (`vkAllocateMemory` answers `VK_ERROR_OUT_OF_DEVICE_MEMORY`); the probe test `import_by_protection_off_the_game` prints the driver's
//! answer for every Windows page protection. Vulkan (VK_EXT_external_memory_host, VkImportMemoryHostPointerInfoEXT) says only that "the
//! application must ensure that the imported memory range remains valid and accessible for the lifetime of the imported memory object",
//! and that the allocation may fail with `VK_ERROR_OUT_OF_DEVICE_MEMORY`; which pages a driver can pin is the driver's answer, so the
//! engine does not retry a range per command: a refused range is remembered (`VkWindows::failed`).
//!
//! Cost: one memory-map lock and a walk of the range's pieces per window made (once per window, not per command). A read-only window
//! costs one copy of its run (a module's relocated data is about a megabyte) and a class check when it is found again.

use crate::mem::{PROT_CPU_EXEC, PROT_CPU_WRITE, PROT_GPU_READ, PROT_GPU_WRITE, Vma, VmaKind};
use std::collections::BTreeMap;

/// The window's range crosses from one class of memory to another.
pub const IMPORT_MIXED_PROTECTION: &str = "import_mixed_protection";
/// The range is code (executable pages): the GPU never reads it.
pub const IMPORT_CODE_PAGES: &str = "import_code_pages";

/// What a run of the game's memory is, for the import rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Writable,
    ReadOnly,
    Code,
}

impl Class {
    /// The class of a mapping's protection bits (`mem::win_prot`'s reading of them: a CPU or GPU write makes it writable, a CPU
    /// execute makes it code). None: no access at all.
    pub fn of_prot(prot: u32) -> Option<Class> {
        let cpu = prot & 7;
        let gpu_rw = prot & (PROT_GPU_READ | PROT_GPU_WRITE) != 0;
        if cpu == 0 && !gpu_rw {
            return None;
        }
        Some(if cpu & PROT_CPU_EXEC != 0 {
            Class::Code
        } else if cpu & PROT_CPU_WRITE != 0 || gpu_rw {
            Class::Writable
        } else {
            Class::ReadOnly
        })
    }
}

/// The run of one class around `addr` inside [lo, hi): the pieces next to each other that are mapped and of the class of the piece
/// `addr` is in, clamped to [lo, hi). None: `addr` is not mapped or has no access.
pub fn run_around(vmas: &BTreeMap<u64, Vma>, addr: u64, lo: u64, hi: u64) -> Option<(u64, u64, Class)> {
    let v = vmas.range(..=addr).next_back().map(|(_, v)| v).filter(|v| addr < v.end())?;
    if v.kind == VmaKind::Reserved {
        return None;
    }
    let class = Class::of_prot(v.prot)?;
    let same = |p: &Vma| p.kind != VmaKind::Reserved && Class::of_prot(p.prot) == Some(class);
    let (mut start, mut end) = (v.start, v.end());
    while start > lo {
        match vmas.range(..start).next_back().map(|(_, p)| p).filter(|p| p.end() == start && same(p)) {
            Some(p) => start = p.start,
            None => break,
        }
    }
    while end < hi {
        match vmas.get(&end).filter(|p| same(p)) {
            Some(p) => end = p.end(),
            None => break,
        }
    }
    Some((start.max(lo), end.min(hi), class))
}

/// The class of the piece mapped at `at` (None: nothing there, reserved address space, or no access).
pub fn class_at(vmas: &BTreeMap<u64, Vma>, at: u64) -> Option<Class> {
    let v = vmas.range(..=at).next_back().map(|(_, v)| v).filter(|v| at < v.end() && v.kind != VmaKind::Reserved)?;
    Class::of_prot(v.prot)
}

/// First accessible mapping at or after `start` and before `end`. Reserved and no-access spans are holes.
pub(super) fn next_mapped(vmas: &BTreeMap<u64, Vma>, start: u64, end: u64) -> Option<u64> {
    if start >= end {
        return None;
    }
    if class_at(vmas, start).is_some() {
        return Some(start);
    }
    vmas.range(start..end).find_map(|(&base, v)| {
        (v.end() > base && v.kind != VmaKind::Reserved && Class::of_prot(v.prot).is_some()).then_some(base)
    })
}

/// How the device gets [base, end) when the run of `class` that holds `base` ends at `run_end` and the memory after it is of class
/// `next` (None: nothing mapped): the class to serve it with, or the refusal's name. A range the run does not hold is the hole
/// `arena_gap` when nothing is mapped after the run, else `import_mixed_protection` (a buffer cannot be made of two classes).
pub fn serve(class: Class, run_end: u64, end: u64, next: Option<Class>) -> Result<Class, &'static str> {
    if end > run_end {
        return Err(match next {
            Some(n) if n != class => IMPORT_MIXED_PROTECTION,
            _ => super::issue::seam::hole::ARENA_GAP,
        });
    }
    match class {
        Class::Code => Err(IMPORT_CODE_PAGES),
        other => Ok(other),
    }
}

/// What a request got of the run it starts in under G487 carry (`serve_carrying`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Served {
    pub class: Class,
    /// The end of the part of the request the run holds: the request's own end, or the end of the run where the memory after it holds no page.
    pub end: u64,
    /// The bytes of the request past that end (no mapping holds them): counted unproven. None: the run holds the whole request.
    pub gap: Option<super::compute::GuestRange>,
}

/// [`serve`] under G487 carry (unit N22-KC2): a request that runs past the end of its run into memory no mapping holds is served over the run that
/// exists, and the gap is counted (`note_range_gap_carried`: one count, one capped line, site `importrule.serve`). Vulkan gives no memory to import for an
/// unmapped page (VK_EXT_external_memory_host imports host memory that "remains valid and accessible"; there is none), so the window is the run's and the
/// consumer takes the bytes past it as the hole they are. The caller (`winhost`'s import) cuts its window to `Served::end`.
///
/// Must change nothing: a request the run holds, a request that crosses into another class (`import_mixed_protection`: one buffer cannot be made of two
/// classes), code pages (`import_code_pages`) and a request that runs past a run the window's own bounds cut (the memory after it is mapped, of the same
/// class: not a hole, the window is too small, `arena_gap` as `serve` names it) answer exactly as `serve` does.
pub fn serve_carrying(class: Class, run_end: u64, end: u64, next: Option<Class>) -> Result<Served, &'static str> {
    if end > run_end && next.is_none() {
        // The run's own class decides first (code is never served), then the gap is the tail past it.
        let class = serve(class, run_end, run_end, next)?;
        let gap = super::compute::GuestRange { base: run_end, len: end - run_end };
        super::images::sparse::host::note_range_gap_carried("importrule.serve", "window_tail", gap);
        return Ok(Served { class, end: run_end, gap: Some(gap) });
    }
    serve(class, run_end, end, next).map(|class| Served { class, end, gap: None })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::PROT_CPU_READ;

    fn vma(start: u64, size: u64, kind: VmaKind, prot: u32) -> (u64, Vma) {
        (start, Vma { start, size, kind, prot, phys: 0, mtype: 0, name: String::new(), slots: 0, off: 0, born: 0 })
    }

    const RO: u32 = PROT_CPU_READ;
    const RW: u32 = PROT_CPU_READ | PROT_CPU_WRITE;
    const RX: u32 = PROT_CPU_READ | PROT_CPU_EXEC;

    /// A module the way the loader leaves it: code, read-only data, relocated read-only data (RELRO), writable data.
    fn module() -> BTreeMap<u64, Vma> {
        [
            vma(0x1000_0000, 0x40_0000, VmaKind::Module, RX),
            vma(0x1040_0000, 0x20_0000, VmaKind::Module, RO),
            vma(0x1060_0000, 0x10_0000, VmaKind::Module, RO),
            vma(0x1070_0000, 0x30_0000, VmaKind::Module, RW),
            vma(0x10a0_0000, 0x10_0000, VmaKind::Reserved, 0),
            vma(0x10b0_0000, 0x10_0000, VmaKind::Flexible, RW),
        ]
        .into()
    }

    #[test]
    fn n23kc3_next_mapped_stops_at_the_first_accessible_byte() {
        let mut vmas = module();
        let no_access = 0x10c0_0000;
        let empty = 0x10d0_0000;
        let after = 0x10f0_0000;
        vmas.extend([
            vma(no_access, 0x10_0000, VmaKind::Flexible, 0),
            vma(empty, 0, VmaKind::Flexible, RW),
            vma(after, 0x10_0000, VmaKind::Module, RX),
        ]);
        assert_eq!(next_mapped(&vmas, 0x10a0_0000, 0x10c0_0000), Some(0x10b0_0000), "reserved");
        assert_eq!(next_mapped(&vmas, no_access, after + 1), Some(after), "no access, empty and absent");
        assert_eq!(next_mapped(&vmas, no_access, after), None, "the end is exclusive");
        assert_eq!(next_mapped(&vmas, after, no_access), None, "reversed");
        for base in [0x1010_0000, 0x1040_0000, 0x1070_0000] {
            assert_eq!(next_mapped(&vmas, base, base + 1), Some(base));
            assert_eq!(next_mapped(&vmas, base, base), None);
        }
    }

    #[test]
    fn the_class_of_a_protection_is_what_the_pages_allow() {
        assert_eq!(Class::of_prot(RW), Some(Class::Writable));
        assert_eq!(Class::of_prot(RO), Some(Class::ReadOnly));
        assert_eq!(Class::of_prot(RX), Some(Class::Code));
        // Executable and writable is code first: the GPU reads no code.
        assert_eq!(Class::of_prot(RW | PROT_CPU_EXEC), Some(Class::Code));
        // Direct memory the GPU writes is writable whatever the CPU bits are (`mem::win_prot`).
        assert_eq!(Class::of_prot(PROT_GPU_READ | PROT_GPU_WRITE | RO), Some(Class::Writable));
        assert_eq!(Class::of_prot(0), None);
    }

    #[test]
    fn a_run_stops_where_the_class_changes_and_a_range_over_the_boundary_is_named() {
        let vmas = module();
        // The read-only data and the relocated data beside it are one read-only run; the writable data is another.
        let (s, e, c) = run_around(&vmas, 0x1050_0000, 0x1040_0000, 0x1080_0000).unwrap();
        assert_eq!((s, e, c), (0x1040_0000, 0x1070_0000, Class::ReadOnly));
        assert_eq!(serve(c, e, 0x1060_0000, class_at(&vmas, e)), Ok(Class::ReadOnly));
        // A range that reaches into the writable data is not one window: named, whatever its start.
        assert_eq!(serve(c, e, 0x1080_0000, class_at(&vmas, e)), Err(IMPORT_MIXED_PROTECTION));
        let (s, e, c) = run_around(&vmas, 0x1070_0000, 0x1060_0000, 0x1090_0000).unwrap();
        assert_eq!((s, e, c), (0x1070_0000, 0x1090_0000, Class::Writable));
        assert_eq!(serve(c, e, 0x1090_0000, class_at(&vmas, e)), Ok(Class::Writable));
    }

    #[test]
    fn code_is_refused_by_name_and_a_hole_is_not_a_class() {
        let vmas = module();
        let (_, e, c) = run_around(&vmas, 0x1010_0000, 0x1000_0000, 0x1040_0000).unwrap();
        assert_eq!(c, Class::Code);
        assert_eq!(serve(c, e, 0x1020_0000, class_at(&vmas, e)), Err(IMPORT_CODE_PAGES));
        // A range that runs out of the run into nothing is the hole, not a protection mixture.
        let (_, e, c) = run_around(&vmas, 0x10b0_0000, 0x10b0_0000, 0x10c0_0000).unwrap();
        assert_eq!(serve(c, e, 0x10d0_0000, class_at(&vmas, e)), Err(crate::gpu::native_frame::issue::seam::hole::ARENA_GAP));
        assert_eq!(run_around(&vmas, 0x10a0_0000, 0x10a0_0000, 0x10b0_0000), None, "reserved address space is no memory");
        assert_eq!(run_around(&vmas, 0x2000_0000, 0x2000_0000, 0x2010_0000), None, "unmapped");
    }

    #[test]
    fn the_rule_reads_no_address_two_ranges_of_one_class_are_served_alike() {
        // The same layout 0x10_0000_0000 higher: the same answers (nothing in the rule is keyed on where a range is).
        let shift = 0x10_0000_0000u64;
        let moved: BTreeMap<u64, Vma> = module().into_values().map(|v| vma(v.start + shift, v.size, v.kind, v.prot)).collect();
        let a = run_around(&module(), 0x1050_0000, 0x1040_0000, 0x1080_0000).unwrap();
        let b = run_around(&moved, 0x1050_0000 + shift, 0x1040_0000 + shift, 0x1080_0000 + shift).unwrap();
        assert_eq!((a.0 + shift, a.1 + shift, a.2), b);
        // The source of this file names no address or module (the rule is by protection).
        let text = include_str!("importrule.rs");
        let code: String = text.lines().take_while(|l| !l.contains("#[cfg(test)]")).filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
        assert!(!code.contains("0x8") && !code.contains("eboot") && !code.contains("relro"), "no address or module in the rule");
    }

    /// U3's cause, on the game's own segment table (its eboot's program headers: code, read-only data, the RELRO pages, writable data,
    /// as `loader.rs` protects them): the first live boot's refused windows began at a window-aligned address inside the RELRO pages
    /// (read-only) and ended in the writable data after them, because the old window was every non-empty page around the request.
    /// The driver imports only read-write pages (probe `import_by_protection_off_the_game`), so that window was refused. The run of one class
    /// around the request starts where the class changes: the request in the writable data is one writable window, the one in the RELRO
    /// pages is a read-only one, and a request that crosses the line is named, not imported.
    #[test]
    fn a_window_over_the_relro_boundary_is_split_by_class_not_refused_whole() {
        let base = 0x8_0000_0000u64;
        let vmas: BTreeMap<u64, Vma> = [
            vma(base, 0x1e7_c000, VmaKind::Module, RX),
            vma(base + 0x1e7_c000, 0x2570000 - 0x1e7_c000, VmaKind::Module, RO),
            vma(base + 0x257_0000, 0x26dc000 - 0x2570000, VmaKind::Module, RO),
            vma(base + 0x26d_c000, 0x3371000 - 0x26dc000, VmaKind::Module, RW),
        ]
        .into();
        let window = 1u64 << 20;
        let (req, len) = (base + 0x26e_1140, 0x100u64);
        let (lo, hi) = (req & !(window - 1), (req + len).next_multiple_of(window));
        // The old window rule: every non-empty page around the request, clamped to the window. It reaches back over the RELRO pages.
        assert!(lo < base + 0x26d_c000, "the old window starts inside the read-only pages");
        // The rule: the run of the request's own class.
        let (s, e, c) = run_around(&vmas, req, lo, hi).unwrap();
        assert_eq!((s, c), (base + 0x26d_c000, Class::Writable));
        assert_eq!(serve(c, e, req + len, class_at(&vmas, e)), Ok(Class::Writable));
        // A request inside the RELRO pages is its own read-only window.
        let (s, e, c) = run_around(&vmas, base + 0x260_1000, base + 0x260_0000, base + 0x270_0000).unwrap();
        assert_eq!((s, e, c), (base + 0x260_0000, base + 0x26d_c000, Class::ReadOnly));
        // One that reaches over the boundary is named.
        assert_eq!(serve(c, e, base + 0x26e_0000, class_at(&vmas, e)), Err(IMPORT_MIXED_PROTECTION));
    }

    /// Not a check of the suite (needs the device): `cargo test ... import_by_protection_off_the_game -- --ignored --nocapture`.
    /// For every Windows page protection, a private region of two pages is made, set to that protection, and the live engine's own
    /// import (`Ctx::import_host_coherent`) is asked for it; the driver's answer and the device's host-pointer limits are printed.
    /// A region of one writable page with one read-only page beside it is the mixed case. Nothing is kept: every region is freed.
    #[test]
    #[ignore = "needs the device"]
    fn import_by_protection_off_the_game() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use ash::vk;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
            PAGE_WRITECOPY, VirtualAlloc, VirtualFree, VirtualProtect,
        };
        crate::gpu::native_pass::direct::device::enable_tool();
        crate::gpu::vk::init().unwrap();
        let c = crate::gpu::vk::ctx();
        let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
        unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut p2) };
        let limits = p2.properties.limits;
        println!(
            "limits: minImportedHostPointerAlignment {:#x}, maxMemoryAllocationCount {}, maxStorageBufferRange {:#x}",
            host.min_imported_host_pointer_alignment, limits.max_memory_allocation_count, limits.max_storage_buffer_range
        );
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let page = 0x1000usize;
        let size = 0x20000usize;
        // (name, protection of the first half, protection of the second half)
        let cases: [(&str, u32, u32); 8] = [
            ("PAGE_READWRITE", PAGE_READWRITE, PAGE_READWRITE),
            ("PAGE_READONLY", PAGE_READONLY, PAGE_READONLY),
            ("PAGE_EXECUTE_READ", PAGE_EXECUTE_READ, PAGE_EXECUTE_READ),
            ("PAGE_EXECUTE_READWRITE", PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_READWRITE),
            ("PAGE_WRITECOPY", PAGE_WRITECOPY, PAGE_WRITECOPY),
            ("PAGE_NOACCESS", PAGE_NOACCESS, PAGE_NOACCESS),
            ("read-only then read-write (mixed)", PAGE_READONLY, PAGE_READWRITE),
            ("read-write then read-only (mixed)", PAGE_READWRITE, PAGE_READONLY),
        ];
        for (name, first, second) in cases {
            let base = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
            assert_ne!(base, 0);
            let touched = unsafe { std::slice::from_raw_parts_mut(base as *mut u8, size) };
            for i in (0..size).step_by(page) {
                touched[i] = 1;
            }
            let mut old = 0u32;
            unsafe {
                VirtualProtect(base as _, size / 2, first, &mut old);
                VirtualProtect((base + size / 2) as _, size / 2, second, &mut old);
            }
            let r = c.import_host_coherent(base as u64, size as u64, usage);
            match &r {
                Ok(_) => println!("{name}: import of {size:#x} bytes ACCEPTED"),
                Err(e) => println!("{name}: import of {size:#x} bytes REFUSED: {e}"),
            }
            if let Ok((b, m, _)) = r {
                unsafe {
                    c.device.destroy_buffer(b, None);
                    c.device.free_memory(m, None);
                }
            }
            unsafe {
                VirtualProtect(base as _, size, PAGE_READWRITE, &mut old);
                VirtualFree(base as _, 0, MEM_RELEASE);
            }
        }
    }
    /// N22-KC2: a request that runs past the end of its run into memory nothing maps is served over the run, the gap counted; strict `serve` still names
    /// `arena_gap`. Must change nothing: a request inside the run, a request into another class, code pages, and a run cut by the window's own bounds
    /// answer as `serve` does, for every class and every next class.
    #[test]
    fn n22kc2_a_request_past_the_run_into_nothing_is_served_to_the_end_of_the_run_and_the_gap_counted() {
        let vmas = module();
        let hole = crate::gpu::native_frame::issue::seam::hole::ARENA_GAP;
        // The flexible memory ends at 0x10c0_0000 and nothing is mapped after it.
        let (_, e, c) = run_around(&vmas, 0x10b0_0000, 0x10b0_0000, 0x10c0_0000).unwrap();
        assert_eq!((e, c, class_at(&vmas, e)), (0x10c0_0000, Class::Writable, None));
        assert_eq!(serve(c, e, 0x10d0_0000, None), Err(hole), "strict: the hole");
        let before = crate::gpu::native_frame::images::sparse::host::arena_gap_carried();
        let got = serve_carrying(c, e, 0x10d0_0000, None).unwrap();
        assert_eq!(got.class, Class::Writable);
        assert_eq!(got.end, e, "the window is the run's");
        assert_eq!(got.gap, Some(super::super::compute::GuestRange { base: e, len: 0x10_0000 }));
        assert!(crate::gpu::native_frame::images::sparse::host::arena_gap_carried() > before, "the gap is counted");
        // A read-only run followed by nothing is served as a copy of the run, the same way.
        let (_, ro_end, ro) = run_around(&vmas, 0x1050_0000, 0x1040_0000, 0x1070_0000).unwrap();
        assert_eq!(serve_carrying(ro, ro_end, ro_end + 0x1000, None).map(|s| (s.class, s.end)), Ok((Class::ReadOnly, ro_end)));
        // One byte past the run is a gap of one byte.
        assert_eq!(serve_carrying(c, e, e + 1, None).unwrap().gap, Some(super::super::compute::GuestRange { base: e, len: 1 }));
        // Must change nothing: code is refused by name whether or not a hole follows; a mixture of classes is refused by name.
        assert_eq!(serve_carrying(Class::Code, 0x2000, 0x3000, None), Err(IMPORT_CODE_PAGES));
        assert_eq!(serve_carrying(Class::Code, 0x2000, 0x1000, None), Err(IMPORT_CODE_PAGES));
        assert_eq!(serve_carrying(Class::ReadOnly, 0x2000, 0x3000, Some(Class::Writable)), Err(IMPORT_MIXED_PROTECTION));
        assert_eq!(serve_carrying(Class::Writable, 0x2000, 0x3000, Some(Class::Code)), Err(IMPORT_MIXED_PROTECTION));
        // A run the window's bounds cut (the memory after it is of its own class) is not a hole: `arena_gap` as `serve` names it.
        assert_eq!(serve_carrying(Class::Writable, 0x2000, 0x3000, Some(Class::Writable)), Err(hole));
        // Every request the run holds answers as `serve`, with no gap, for every class and next class.
        for class in [Class::Writable, Class::ReadOnly, Class::Code] {
            for next in [None, Some(Class::Writable), Some(Class::ReadOnly), Some(Class::Code)] {
                for end in [0x1000u64, 0x1fff, 0x2000] {
                    let want = serve(class, 0x2000, end, next);
                    let got = serve_carrying(class, 0x2000, end, next);
                    assert_eq!(got.map(|s| s.class), want, "{class:?} {next:?} {end:#x}");
                    if let Ok(served) = got {
                        assert_eq!((served.end, served.gap), (end, None), "{class:?} {next:?} {end:#x}");
                    }
                }
            }
        }
    }
}
