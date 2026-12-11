//! Direct/flexible memory, mmap family and memory queries.

use super::errno::*;
use super::{posix_ret, sce};
use crate::hle::{Registry, cstr};
use crate::mem::{self, MEM, MemState, PAGE, VmaKind};
use crate::{reg, sysv};

const MAP_FIXED: i32 = 0x10;
const MAP_NO_OVERWRITE: i32 = 0x80;
const MAP_ANON: i32 = 0x1000;
const MAP_FAILED: u64 = u64::MAX;

/// PS5 default flexible memory budget (param.json has no kernel override).
const FLEXIBLE_TOTAL: u64 = 1024 << 20;

#[cfg(test)]
pub(crate) mod depth_test_mapping {
    use super::*;

    pub fn alloc(size: u64, align: u64) -> i64 {
        // The isolated depth tests use the real mapping calls. A slow map
        // can consult the process clock in their diagnostics.
        super::super::time::init();
        let mut physical = -1;
        assert_eq!(unsafe { sceKernelAllocateDirectMemory(0, mem::DMEM_SIZE as i64, size, align, 0, &mut physical) }, 0);
        physical
    }

    pub fn map(mut va: u64, size: u64, physical: i64) {
        // A slow mapping enters hitch logging, which reads the process clock.
        // The isolated depth and sparse-image fixtures do not boot the kernel.
        super::super::time::init_fixture_once(4_000_000_000);
        let expected = va;
        let protection = mem::PROT_CPU_READ | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
        assert_eq!(unsafe { sceKernelMapDirectMemory(&mut va, size, protection as i32, MAP_FIXED, physical, PAGE) }, 0);
        assert_eq!(va, expected);
    }

    pub fn unmap(va: u64, size: u64) {
        assert_eq!(unsafe { sceKernelMunmap(va, size) }, 0);
    }

    pub fn release(physical: i64, size: u64) {
        assert_eq!(unsafe { sceKernelReleaseDirectMemory(physical, size) }, 0);
    }
}

/// Picks a virtual address for a new mapping following PS4 hint/fixed rules.
fn choose_addr(st: &MemState, hint: u64, size: u64, align: u64, flags: i32) -> Result<u64, i32> {
    let align = align.max(PAGE);
    if flags & MAP_FIXED != 0 {
        if hint % PAGE != 0 || hint < mem::GUEST_BASE || hint + size > mem::GUEST_END {
            return Err(EINVAL);
        }
        if flags & MAP_NO_OVERWRITE != 0 {
            let mut a = hint;
            while a < hint + size {
                if let Some(v) = st.find(a) {
                    if v.kind != VmaKind::Reserved {
                        return Err(ENOMEM);
                    }
                    a = v.end();
                } else {
                    a += PAGE;
                }
            }
        }
        return Ok(hint);
    }
    let start = if hint >= mem::GUEST_BASE { hint } else { mem::MMAP_BASE };
    st.find_free(start, size, align, mem::GUEST_END).ok_or(ENOMEM)
}

/// No type given: a direct mapping keeps the type of the allocation it maps (shadPS4 `sceKernelMapDirectMemory` calls
/// `sceKernelMapDirectMemory2` with type -1, `memory.cpp`; `DmemMemoryType::Invalid` = no override, `dmem_map.cpp`).
const KEEP_TYPE: i32 = -1;

/// `DS_MEM_TRAIL`: the call's record, ended with its result and the address it chose.
fn map_common(addr_io: *mut u64, len: u64, prot: i32, flags: i32, kind: VmaKind, phys: u64, align: u64, name: &str) -> i32 {
    map_typed(addr_io, len, prot, flags, kind, phys, align, name, KEEP_TYPE)
}

/// `map_common` with the type a `sceKernelMapDirectMemory2` call passes (`KEEP_TYPE`: none).
#[allow(clippy::too_many_arguments)]
fn map_typed(addr_io: *mut u64, len: u64, prot: i32, flags: i32, kind: VmaKind, phys: u64, align: u64, name: &str, mtype: i32) -> i32 {
    let hint = if addr_io.is_null() { 0 } else { unsafe { *addr_io } };
    let t = crate::memtrail::begin(
        match kind {
            VmaKind::Direct => "map direct",
            VmaKind::Reserved => "reserve",
            _ => "map flexible",
        },
        || format!("hint {hint:#x}, len {len:#x}, prot {prot:#x}, flags {flags:#x}, phys {phys:#x}, align {align:#x}, name '{name}'"),
        hint,
        hint.saturating_add(mem::align_up(len, PAGE)),
        false,
    );
    let r = map_common_call(addr_io, len, prot, flags, kind, phys, align, name, mtype);
    if let Some(t) = t {
        let a = if addr_io.is_null() { 0 } else { unsafe { *addr_io } };
        t.end(r as i64, &format!("-> {a:#x}"), (r == 0).then(|| (a, a.saturating_add(mem::align_up(len, PAGE)))));
    }
    r
}

#[allow(clippy::too_many_arguments)]
fn map_common_call(addr_io: *mut u64, len: u64, prot: i32, flags: i32, kind: VmaKind, phys: u64, align: u64, name: &str, mtype: i32) -> i32 {
    if addr_io.is_null() || len == 0 {
        return sce(EINVAL);
    }
    let len = mem::align_up(len, PAGE);
    let hint = unsafe { *addr_io };
    let mut st = MEM.lock();
    let addr = match choose_addr(&st, hint, len, align, flags) {
        Ok(a) => a,
        Err(e) => return sce(e),
    };
    // A direct mapping carries the type its physical memory has from the start (the rule at `MemState::dmem_set_type`); a type
    // the call passes is set on the physical range it maps once the map succeeded. Flexible and reserved mappings have none (0).
    let direct_type = (kind == VmaKind::Direct).then_some(mtype);
    let vma_type = direct_type.map_or(0, |t| st.direct_map_type(phys, t));
    match st.map(addr, len, kind, prot as u32, phys, vma_type, name) {
        Ok(a) => {
            if direct_type.is_some_and(|t| t != KEEP_TYPE) {
                st.dmem_set_type(phys, phys + len, mtype);
            }
            unsafe { *addr_io = a };
            crate::debug!("map {:?} {:#x}+{:#x} prot={:#x} flags={:#x} phys={:#x} '{}'", kind, a, len, prot, flags, phys, name);
            0
        }
        Err(e) => {
            crate::error!("map {:?} at {:#x}+{:#x} failed: {:?}", kind, addr, len, e);
            sce(ENOMEM)
        }
    }
}

fn flexible(addr_io: *mut u64, len: u64, prot: i32, flags: i32, name: &str) -> i32 {
    {
        let st = MEM.lock();
        if st.flexible_used + mem::align_up(len, PAGE) > FLEXIBLE_TOTAL {
            crate::warn!("flexible memory exhausted ({:#x} used, {:#x} requested)", st.flexible_used, len);
            return sce(ENOMEM);
        }
    }
    map_common(addr_io, len, prot, flags, VmaKind::Flexible, 0, 0, name)
}

#[repr(C)]
struct BatchEntry {
    start: u64,
    offset: u64,
    length: u64,
    protection: u8,
    mtype: u8,
    reserved: u16,
    operation: i32,
}

fn batch_map(entries: *const BatchEntry, n: i32, out: *mut i32, flags: i32) -> i32 {
    let mut done = 0;
    let mut result = 0;
    for i in 0..n.max(0) as usize {
        let e = unsafe { &*entries.add(i) };
        let mut a = e.start;
        let r = match e.operation {
            0 => map_common(&mut a, e.length, e.protection as i32, flags | MAP_FIXED, VmaKind::Direct, e.offset, 0, "batch"),
            1 => {
                let t = crate::memtrail::begin("batch unmap", || format!("entry {i}, start {:#x}, len {:#x}", e.start, e.length), e.start, e.start + e.length, false);
                MEM.lock().unmap_range(e.start, e.start + e.length);
                if let Some(t) = t {
                    t.end(0, "", None);
                }
                0
            }
            2 => {
                let t = crate::memtrail::begin("batch protect", || format!("entry {i}, start {:#x}, len {:#x}, prot {:#x}", e.start, e.length, e.protection), e.start, e.start + e.length, false);
                let r = match MEM.lock().protect(e.start, e.start + e.length, e.protection as u32) {
                    Ok(()) => 0,
                    Err(_) => sce(EINVAL),
                };
                if let Some(t) = t {
                    t.end(r as i64, "", None);
                }
                r
            }
            3 => flexible(&mut a, e.length, e.protection as i32, flags | MAP_FIXED, "batch-flex"),
            // ORBIS_KERNEL_MAP_OP_TYPE_PROTECT (shadPS4 `memory.h` `MemoryOpTypes`): protection and memory type over the range.
            // Census label `mtype_change_recorded`.
            4 => {
                let t = crate::memtrail::begin("batch type protect (op 4, mtype_change_recorded)", || format!("entry {i}, start {:#x}, len {:#x}, prot {:#x}, type {}", e.start, e.length, e.protection, e.mtype), e.start, e.start + e.length, false);
                let r = match MEM.lock().protect_type(e.start, e.start + e.length, e.protection as u32, e.mtype as i32) {
                    Ok(()) => 0,
                    Err(_) => sce(EINVAL),
                };
                if let Some(t) = t {
                    t.end(r as i64, "", None);
                }
                r
            }
            // The public enum ends at 4: a larger value is a named refusal (EINVAL), `batch_map_op_invalid`.
            op => {
                let t = crate::memtrail::begin("batch_map_op_invalid", || format!("entry {i}, operation {op}"), e.start, e.start.saturating_add(e.length), false);
                if let Some(t) = t {
                    t.end(sce(EINVAL) as i64, "", None);
                }
                sce(EINVAL)
            }
        };
        if r != 0 {
            result = r;
            break;
        }
        done += 1;
    }
    if !out.is_null() {
        unsafe { *out = done };
    }
    result
}

#[repr(C)]
struct VirtualQueryInfo {
    start: u64,
    end: u64,
    offset: u64,
    protection: i32,
    memory_type: i32,
    bits: u32,
    name: [u8; 32],
}

sysv! {
    fn sceKernelGetDirectMemorySize() -> u64 { mem::DMEM_SIZE }
    fn sceKernelAllocateDirectMemory(start: i64, end: i64, len: u64, align: u64, mtype: i32, out: *mut i64) -> i32 {
        if out.is_null() || len == 0 || len % PAGE != 0 || (align != 0 && !align.is_power_of_two()) { return sce(EINVAL); }
        let t = crate::memtrail::begin("allocate direct memory", || format!("search {start:#x}..{end:#x}, len {len:#x}, align {align:#x}, type {mtype}"), 0, 0, true);
        let r = match MEM.lock().dmem_allocate(start.max(0) as u64, end.max(0) as u64, len, align, mtype) {
            Some(p) => {
                *out = p as i64;
                crate::debug!("dmem alloc {:#x}+{:#x} align {:#x} type {}", p, len, align, mtype);
                0
            }
            None => {
                crate::warn!("direct memory allocation failed: {:#x} bytes in [{:#x}, {:#x})", len, start, end);
                sce(EAGAIN)
            }
        };
        if let Some(t) = t {
            let p = if r == 0 { *out as u64 } else { 0 };
            t.end(r as i64, &format!("-> physical {p:#x}"), (r == 0).then(|| (p, p + len)));
        }
        r
    }
    fn sceKernelAllocateMainDirectMemory(len: u64, align: u64, mtype: i32, out: *mut i64) -> i32 {
        sceKernelAllocateDirectMemory(0, mem::DMEM_SIZE as i64, len, align, mtype, out)
    }
    fn sceKernelReleaseDirectMemory(start: i64, len: u64) -> i32 {
        let t = crate::memtrail::begin("release direct memory", || format!("physical {start:#x}, len {len:#x}"), start as u64, (start as u64).saturating_add(len), true);
        MEM.lock().dmem_release(start as u64, len);
        if let Some(t) = t {
            t.end(0, "", None);
        }
        0
    }
    fn sceKernelCheckedReleaseDirectMemory(start: i64, len: u64) -> i32 {
        let t = crate::memtrail::begin("checked release direct memory", || format!("physical {start:#x}, len {len:#x}"), start as u64, (start as u64).saturating_add(len), true);
        MEM.lock().dmem_release(start as u64, len);
        if let Some(t) = t {
            t.end(0, "", None);
        }
        0
    }
    fn sceKernelAvailableDirectMemorySize(start: i64, end: i64, align: u64, out_start: *mut i64, out_size: *mut u64) -> i32 {
        let (s, n) = MEM.lock().dmem_largest_free(start.max(0) as u64, end.max(0) as u64);
        let a = align.max(PAGE);
        let s2 = mem::align_up(s, a);
        let n2 = n.saturating_sub(s2 - s);
        if !out_start.is_null() { *out_start = s2 as i64; }
        if !out_size.is_null() { *out_size = n2; }
        if n2 == 0 { sce(ENOMEM) } else { 0 }
    }
    fn sceKernelGetDirectMemoryType(start: i64, mtype: *mut i32, out_start: *mut i64, out_end: *mut i64) -> i32 {
        let st = MEM.lock();
        let s = start as u64;
        for (&b, blk) in st.dmem.range(..=s).rev().take(1) {
            if s < b + blk.size {
                if !mtype.is_null() { *mtype = blk.mtype; }
                if !out_start.is_null() { *out_start = b as i64; }
                if !out_end.is_null() { *out_end = (b + blk.size) as i64; }
                return 0;
            }
        }
        sce(ENOENT)
    }
    fn sceKernelMapDirectMemory(addr: *mut u64, len: u64, prot: i32, flags: i32, phys: i64, align: u64) -> i32 {
        map_common(addr, len, prot, flags, VmaKind::Direct, phys as u64, align, "dmem")
    }
    // shadPS4 `memory.cpp` `sceKernelMapDirectMemory2`: a type below -1 or above 10 is EINVAL; -1 keeps the allocation's type,
    // any other sets the type of the physical range the mapping covers.
    fn sceKernelMapDirectMemory2(addr: *mut u64, len: u64, mtype: i32, prot: i32, flags: i32, phys: i64, align: u64) -> i32 {
        if !(-1..=10).contains(&mtype) { return sce(EINVAL); }
        map_typed(addr, len, prot, flags, VmaKind::Direct, phys as u64, align, "dmem", mtype)
    }
    fn sceKernelMapNamedDirectMemory(addr: *mut u64, len: u64, prot: i32, flags: i32, phys: i64, align: u64, name: *const u8) -> i32 {
        map_common(addr, len, prot, flags, VmaKind::Direct, phys as u64, align, cstr(name))
    }
    fn sceKernelMapFlexibleMemory(addr: *mut u64, len: u64, prot: i32, flags: i32) -> i32 {
        flexible(addr, len, prot, flags, "flexible")
    }
    fn sceKernelMapNamedFlexibleMemory(addr: *mut u64, len: u64, prot: i32, flags: i32, name: *const u8) -> i32 {
        flexible(addr, len, prot, flags, cstr(name))
    }
    fn sceKernelMapNamedSystemFlexibleMemory(addr: *mut u64, len: u64, prot: i32, flags: i32, name: *const u8) -> i32 {
        flexible(addr, len, prot, flags, cstr(name))
    }
    fn sceKernelReleaseFlexibleMemory(addr: u64, len: u64) -> i32 {
        let t = crate::memtrail::begin("release flexible memory", || format!("addr {addr:#x}, len {len:#x}"), addr, addr.saturating_add(mem::align_up(len, PAGE)), false);
        MEM.lock().unmap_range(addr, addr + mem::align_up(len, PAGE));
        if let Some(t) = t {
            t.end(0, "", None);
        }
        0
    }
    fn sceKernelAvailableFlexibleMemorySize(out: *mut u64) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        *out = FLEXIBLE_TOTAL.saturating_sub(MEM.lock().flexible_used);
        0
    }
    fn sceKernelMunmap(addr: u64, len: u64) -> i32 {
        if addr % PAGE != 0 || len == 0 { return sce(EINVAL); }
        let t = crate::memtrail::begin("unmap", || format!("addr {addr:#x}, len {len:#x}"), addr, addr.saturating_add(mem::align_up(len, PAGE)), false);
        MEM.lock().unmap_range(addr, addr + mem::align_up(len, PAGE));
        if let Some(t) = t {
            t.end(0, "", None);
        }
        0
    }
    fn sceKernelMprotect(addr: u64, len: u64, prot: i32) -> i32 {
        let start = mem::align_down(addr, PAGE);
        let end = mem::align_up(addr + len, PAGE);
        let t = crate::memtrail::begin("protect", || format!("addr {addr:#x}, len {len:#x}, prot {prot:#x}"), start, end, false);
        let r = match MEM.lock().protect(start, end, prot as u32) { Ok(()) => 0, Err(_) => sce(EINVAL) };
        if let Some(t) = t {
            t.end(r as i64, "", None);
        }
        r
    }
    fn sceKernelMtypeprotect(addr: u64, len: u64, mtype: i32, prot: i32) -> i32 {
        let start = mem::align_down(addr, PAGE);
        let end = mem::align_up(addr + len, PAGE);
        let t = crate::memtrail::begin("type protect (mtype_change_recorded)", || format!("addr {addr:#x}, len {len:#x}, type {mtype}, prot {prot:#x}"), start, end, false);
        let r = match MEM.lock().protect_type(start, end, prot as u32, mtype) { Ok(()) => 0, Err(_) => sce(EINVAL) };
        if let Some(t) = t {
            t.end(r as i64, "", None);
        }
        r
    }
    fn sceKernelReserveVirtualRange(addr: *mut u64, len: u64, flags: i32, align: u64) -> i32 {
        map_common(addr, len, 0, flags, VmaKind::Reserved, 0, align, "reserved")
    }
    fn sceKernelQueryMemoryProtection(addr: u64, start: *mut u64, end: *mut u64, prot: *mut u32) -> i32 {
        let t = crate::memtrail::begin("query protection", || format!("addr {addr:#x}"), addr, addr.saturating_add(1), false);
        let st = MEM.lock();
        let (r, note) = match st.find(addr) {
            Some(v) if v.kind != VmaKind::Reserved => {
                if !start.is_null() { *start = v.start; }
                if !end.is_null() { *end = v.end() - 1; }
                if !prot.is_null() { *prot = v.prot; }
                (0, if t.is_some() { format!("-> start {:#x}, last byte {:#x}, prot {:#x}", v.start, v.end() - 1, v.prot) } else { String::new() })
            }
            _ => (sce(EACCES), String::new()),
        };
        drop(st);
        if let Some(t) = t {
            t.end(r as i64, &note, None);
        }
        r
    }
    fn sceKernelVirtualQuery(addr: u64, flags: i32, info: *mut u8, size: u64) -> i32 {
        if info.is_null() || size < std::mem::size_of::<VirtualQueryInfo>() as u64 { return sce(EINVAL); }
        let t = crate::memtrail::begin("virtual query", || format!("addr {addr:#x}, flags {flags:#x}"), addr, addr.saturating_add(1), false);
        let st = MEM.lock();
        let mut v = match st.find(addr) {
            Some(v) => Some(v.clone()),
            None if flags & 1 != 0 => st.vmas.range(addr..).next().map(|(_, v)| v.clone()),
            None => None,
        };
        // A direct mapping answers with the type of the physical memory behind the queried address and extends only as far as
        // that type does (the rule at `MemState::dmem_set_type`; shadPS4 `MemoryManager::VirtualQuery`): the same answer as
        // `sceKernelGetDirectMemoryType` gives for the physical address, whichever mapping of it asks.
        if let Some(v) = v.as_mut().filter(|v| v.kind == VmaKind::Direct) {
            let p = v.phys + addr.clamp(v.start, v.end() - 1) - v.start;
            if let Some((t, lo, hi)) = st.dmem_type_run(p) {
                let s = v.start + lo.saturating_sub(v.phys);
                let e = v.end().min(v.start + hi.saturating_sub(v.phys));
                v.phys += s - v.start;
                v.start = s;
                v.size = e - s;
                v.mtype = t;
            }
        }
        let Some(v) = v else {
            drop(st);
            if let Some(t) = t {
                t.end(sce(EACCES) as i64, "", None);
            }
            return sce(EACCES);
        };
        if let Some(t) = t {
            drop(st);
            t.end(0, &format!("-> {:?} {:#x}..{:#x} prot {:#x} type {} offset {:#x} '{}'", v.kind, v.start, v.end(), v.prot, v.mtype, v.phys, v.name), None);
        }
        let mut q = VirtualQueryInfo { start: v.start, end: v.end(), offset: v.phys, protection: v.prot as i32, memory_type: v.mtype, bits: 0, name: [0; 32] };
        q.bits = match v.kind {
            VmaKind::Flexible => 1 | 0x10,
            VmaKind::Direct => 2 | 0x10,
            VmaKind::Reserved => 0,
            _ => 0x10,
        };
        let n = v.name.len().min(31);
        q.name[..n].copy_from_slice(&v.name.as_bytes()[..n]);
        std::ptr::write_unaligned(info as *mut VirtualQueryInfo, q);
        0
    }
    fn sceKernelBatchMap(entries: *const BatchEntry, n: i32, out: *mut i32) -> i32 {
        batch_map(entries, n, out, MAP_FIXED)
    }
    fn sceKernelBatchMap2(entries: *const BatchEntry, n: i32, out: *mut i32, flags: i32) -> i32 {
        batch_map(entries, n, out, flags)
    }
    fn sceKernelMmap(addr: u64, len: u64, prot: i32, flags: i32, fd: i32, offset: i64, out: *mut u64) -> i32 {
        let r = mmap(addr, len, prot, flags, fd, offset);
        if r == MAP_FAILED { return sce(ENOMEM); }
        *out = r;
        0
    }
    fn mmap(addr: u64, len: u64, prot: i32, flags: i32, fd: i32, offset: i64) -> u64 {
        let mut a = addr;
        if flags & MAP_ANON != 0 || fd < 0 {
            let r = map_common(&mut a, len, prot, flags, VmaKind::Flexible, 0, 0, "mmap");
            if r != 0 { posix_ret(r); return MAP_FAILED; }
            return a;
        }
        // File-backed: private copy of the file contents.
        let r = map_common(&mut a, len, prot | 3, flags, VmaKind::Flexible, 0, 0, "mmap-file");
        if r != 0 { posix_ret(r); return MAP_FAILED; }
        let buf = std::slice::from_raw_parts_mut(a as *mut u8, len as usize);
        match super::fs::pread_fd(fd, buf, offset as u64) {
            Ok(_) => {
                crate::warn!("mmap of fd {fd} at {a:#x}+{len:#x}: private copy (not shared)");
                a
            }
            Err(e) => { super::set_errno(e); MAP_FAILED }
        }
    }
    fn munmap(addr: u64, len: u64) -> i32 {
        posix_ret(sceKernelMunmap(addr, len))
    }
    fn mprotect(addr: u64, len: u64, prot: i32) -> i32 { posix_ret(sceKernelMprotect(addr, len, prot)) }
    fn msync(addr: u64, len: u64, flags: i32) -> i32 { 0 }
    fn madvise(addr: u64, len: u64, advice: i32) -> i32 { 0 }
    fn getpagesize() -> i32 { PAGE as i32 }
    fn sceKernelIsStack(addr: u64, start: *mut u64, end: *mut u64) -> i32 { sce(EINVAL) }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        sceKernelGetDirectMemorySize, sceKernelAllocateDirectMemory, sceKernelAllocateMainDirectMemory,
        sceKernelReleaseDirectMemory, sceKernelCheckedReleaseDirectMemory, sceKernelAvailableDirectMemorySize,
        sceKernelGetDirectMemoryType, sceKernelMapDirectMemory, sceKernelMapDirectMemory2, sceKernelMapNamedDirectMemory,
        sceKernelMapFlexibleMemory, sceKernelMapNamedFlexibleMemory, sceKernelMapNamedSystemFlexibleMemory,
        sceKernelReleaseFlexibleMemory, sceKernelAvailableFlexibleMemorySize, sceKernelMunmap, sceKernelMprotect,
        sceKernelMtypeprotect, sceKernelReserveVirtualRange, sceKernelQueryMemoryProtection, sceKernelVirtualQuery,
        sceKernelBatchMap, sceKernelBatchMap2, sceKernelMmap, mmap, munmap, mprotect, msync, madvise, getpagesize,
        sceKernelIsStack,
    ]);
    reg!(r, "libScePosix", [mmap, munmap, mprotect, msync, madvise, getpagesize]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::{DmemBlock, PROT_CPU_READ, PROT_CPU_WRITE, Vma};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

    const RW: u32 = PROT_CPU_READ | PROT_CPU_WRITE;
    const PHYS: u64 = 0x100_0000;

    /// What `sceKernelVirtualQuery` answers at `a`: (start, end, offset, protection, memory type).
    unsafe fn query(a: u64) -> (u64, u64, u64, i32, i32) {
        let mut q = std::mem::MaybeUninit::<VirtualQueryInfo>::zeroed();
        assert_eq!(sceKernelVirtualQuery(a, 0, q.as_mut_ptr() as *mut u8, std::mem::size_of::<VirtualQueryInfo>() as u64), 0);
        let q = q.assume_init();
        (q.start, q.end, q.offset, q.protection, q.memory_type)
    }

    /// What `sceKernelGetDirectMemoryType` answers at physical `p`: (type, block start, block end).
    unsafe fn dmem_type(p: u64) -> (i32, i64, i64) {
        let (mut t, mut s, mut e) = (-1i32, 0i64, 0i64);
        assert_eq!(sceKernelGetDirectMemoryType(p as i64, &mut t, &mut s, &mut e), 0);
        (t, s, e)
    }

    /// Real committed host memory under a direct mapping of `pages` pages at `base` (physical `PHYS`, one block of type 3) and a
    /// flexible mapping of 2 pages after it; a block of type 2 follows the direct one in physical memory.
    fn setup(base: u64, pages: u64) -> (u64, u64) {
        // These bodies run in separate processes and can hit process-time diagnostics.
        super::super::time::init_fixture_once(4_000_000_000);
        let size = (pages + 2) * PAGE;
        assert!(!unsafe { VirtualAlloc(base as _, size as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.is_null());
        let vma = |start: u64, size: u64, kind: VmaKind, phys: u64, name: &str| Vma { start, size, kind, prot: RW, phys, mtype: 0, name: name.into(), slots: 0, off: 0, born: 0 };
        let mut st = MEM.lock();
        st.vmas.insert(base, vma(base, pages * PAGE, VmaKind::Direct, PHYS, "d"));
        st.vmas.insert(base + pages * PAGE, vma(base + pages * PAGE, 2 * PAGE, VmaKind::Flexible, 0, "f"));
        st.dmem.insert(PHYS, DmemBlock::test_block(pages * PAGE, 3));
        st.dmem.insert(PHYS + pages * PAGE, DmemBlock::test_block(PAGE, 2));
        (base, PHYS)
    }

    fn entry(start: u64, length: u64, protection: u8, mtype: u8, operation: i32) -> BatchEntry {
        BatchEntry { start, offset: 0, length, protection, mtype, reserved: 0, operation }
    }

    fn run(entries: &[BatchEntry]) -> (i32, i32) {
        let mut done = -1;
        let r = batch_map(entries.as_ptr(), entries.len() as i32, &mut done, MAP_FIXED);
        (r, done)
    }

    /// Operation 4 over part of a direct mapping changes protection and type of that part only (the mapping splits at both ends);
    /// the pieces before and after, the neighbours and the physical blocks outside the range keep theirs. Every value of the
    /// type byte is recorded; each protection (none, read, read-write) is applied; operation 2 over the same range keeps the type.
    #[test]
    fn batch_op4_sets_type_and_protection_of_its_range_only() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::batch_op4_sets_type_and_protection_of_its_range_only")) {
            return;
        }
        super::super::time::init_fixture_once(4_000_000_000);
        let (a, p) = setup(0x7F12_0000_0000, 8);
        unsafe {
            assert_eq!(run(&[entry(a + 2 * PAGE, 2 * PAGE, PROT_CPU_READ as u8, 5, 4)]), (0, 1));
            assert_eq!(query(a), (a, a + 2 * PAGE, p, RW as i32, 3), "before the range: untouched (the allocation's type)");
            assert_eq!(query(a + 3 * PAGE), (a + 2 * PAGE, a + 4 * PAGE, p + 2 * PAGE, PROT_CPU_READ as i32, 5), "the range: type and protection");
            assert_eq!(query(a + 4 * PAGE), (a + 4 * PAGE, a + 8 * PAGE, p + 4 * PAGE, RW as i32, 3), "after the range: untouched");
            assert_eq!(dmem_type(p + PAGE), (3, p as i64, (p + 2 * PAGE) as i64));
            assert_eq!(dmem_type(p + 2 * PAGE + 5), (5, (p + 2 * PAGE) as i64, (p + 4 * PAGE) as i64), "the physical block answers with the new type");
            assert_eq!(dmem_type(p + 7 * PAGE), (3, (p + 4 * PAGE) as i64, (p + 8 * PAGE) as i64));
            assert_eq!(dmem_type(p + 8 * PAGE), (2, p as i64 + 8 * PAGE as i64, p as i64 + 9 * PAGE as i64), "the next block");
            assert_eq!(query(a + 8 * PAGE).4, 0, "the flexible neighbour");
            // Nochange: operation 2 over the range changes the protection and keeps the type, in the mapping and the block.
            assert_eq!(run(&[entry(a + 2 * PAGE, 2 * PAGE, RW as u8, 0, 2)]), (0, 1));
            assert_eq!(query(a + 2 * PAGE), (a + 2 * PAGE, a + 4 * PAGE, p + 2 * PAGE, RW as i32, 5), "op 2 keeps the type");
            assert_eq!(dmem_type(p + 2 * PAGE).0, 5);
            // Every protection and every value of the type byte, over the first page.
            for prot in [0u8, PROT_CPU_READ as u8, RW as u8] {
                for t in 0..=255u8 {
                    assert_eq!(run(&[entry(a, PAGE, prot, t, 4)]), (0, 1));
                    assert_eq!(query(a), (a, a + PAGE, p, prot as i32, t as i32));
                    assert_eq!(dmem_type(p).0, t as i32);
                    assert_eq!(dmem_type(p + PAGE).0, 3, "the page after keeps its block");
                }
            }
            // A flexible mapping records the type too (no physical block); two entries run in order and both count.
            assert_eq!(run(&[entry(a + 8 * PAGE, 2 * PAGE, RW as u8, 7, 4), entry(a + 4 * PAGE, PAGE, PROT_CPU_READ as u8, 9, 4)]), (0, 2));
            assert_eq!(query(a + 9 * PAGE).4, 7);
            assert_eq!(query(a + 4 * PAGE), (a + 4 * PAGE, a + 5 * PAGE, p + 4 * PAGE, PROT_CPU_READ as i32, 9));
            assert_eq!(dmem_type(p + 8 * PAGE).0, 2, "a flexible mapping touches no physical block");
        }
    }

    /// `sceKernelMtypeprotect` does the same as operation 4: type and protection of the range, an unaligned range widened to
    /// pages, a reserved piece in the range keeps its answers.
    #[test]
    fn mtypeprotect_records_the_type_with_the_protection() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::mtypeprotect_records_the_type_with_the_protection")) {
            return;
        }
        let (a, p) = setup(0x7F13_0000_0000, 4);
        {
            let mut st = MEM.lock();
            let r = a + 6 * PAGE;
            st.vmas.insert(r, Vma { start: r, size: 2 * PAGE, kind: VmaKind::Reserved, prot: 0, phys: 0, mtype: 0, name: "r".into(), slots: 0, off: 0, born: 0 });
        }
        unsafe {
            // Unaligned: bytes 0x10..0x20 into page 1 widen to that page.
            assert_eq!(sceKernelMtypeprotect(a + PAGE + 0x10, 0x10, 10, PROT_CPU_READ as i32), 0);
            assert_eq!(query(a + PAGE), (a + PAGE, a + 2 * PAGE, p + PAGE, PROT_CPU_READ as i32, 10));
            assert_eq!(query(a), (a, a + PAGE, p, RW as i32, 3), "the page before");
            assert_eq!(query(a + 2 * PAGE).4, 3, "the page after");
            assert_eq!(dmem_type(p + PAGE + 1), (10, (p + PAGE) as i64, (p + 2 * PAGE) as i64));
            assert_eq!(dmem_type(p).0, 3);
            // Across the mapped end and into the flexible mapping and the reserved range: mapped pieces change, the reserved one keeps its type.
            assert_eq!(sceKernelMtypeprotect(a + 3 * PAGE, 5 * PAGE, 4, RW as i32), 0);
            assert_eq!(query(a + 3 * PAGE).4, 4);
            assert_eq!(query(a + 4 * PAGE).4, 4);
            assert_eq!(query(a + 6 * PAGE).4, 0, "reserved");
            assert_eq!(dmem_type(p + 3 * PAGE).0, 4);
            assert_eq!(dmem_type(p + 4 * PAGE).0, 2, "the block after the mapping");
            // Every value of the type argument, negative included, is answered as given.
            for t in [0, 1, 2, 3, 255, 256, i32::MAX, -1] {
                assert_eq!(sceKernelMtypeprotect(a, PAGE, t, RW as i32), 0);
                assert_eq!(query(a).4, t);
                assert_eq!(dmem_type(p).0, t);
            }
            // Nochange: mprotect over the same page keeps the type.
            assert_eq!(sceKernelMprotect(a, PAGE, PROT_CPU_READ as i32), 0);
            assert_eq!(query(a).3, PROT_CPU_READ as i32);
            assert_eq!(query(a).4, -1);
        }
    }

    /// Operations above 4 (and a negative one) are refused with EINVAL, named `batch_map_op_invalid`, before anything changes; the
    /// entries before them count as done; operations 0..=4 are not refused.
    #[test]
    fn batch_ops_above_4_are_invalid_and_change_nothing() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::batch_ops_above_4_are_invalid_and_change_nothing")) {
            return;
        }
        let (a, p) = setup(0x7F14_0000_0000, 4);
        unsafe {
            for op in [5, 6, 7, 100, -1, i32::MAX] {
                assert_eq!(run(&[entry(a, PAGE, PROT_CPU_READ as u8, 9, op)]), (sce(EINVAL), 0), "op {op}");
                assert_eq!(query(a), (a, a + 4 * PAGE, p, RW as i32, 3), "op {op} changed nothing");
                assert_eq!(dmem_type(p).0, 3);
            }
            // After a good op 4 entry: it counts, the refused one stops the batch and the later entry does not run.
            assert_eq!(run(&[entry(a, PAGE, PROT_CPU_READ as u8, 6, 4), entry(a + PAGE, PAGE, PROT_CPU_READ as u8, 8, 5), entry(a + 2 * PAGE, PAGE, PROT_CPU_READ as u8, 8, 4)]), (sce(EINVAL), 1));
            assert_eq!(query(a).4, 6);
            assert_eq!(query(a + PAGE).4, 3, "the refused entry");
            assert_eq!(query(a + 2 * PAGE).4, 3, "the entry after it never ran");
        }
    }

    /// A second direct mapping of the physical pages `from..from + pages` of the allocation (from `PHYS`) at `at`, with the type a map call gives it
    /// (`direct_map_type`, what `map_typed` passes to `MemState::map`).
    fn map_alias(at: u64, from: u64, pages: u64, given: i32) {
        let mut st = MEM.lock();
        assert!(!unsafe { VirtualAlloc(at as _, (pages * PAGE) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.is_null());
        let t = st.direct_map_type(PHYS + from * PAGE, given);
        st.vmas.insert(at, Vma { start: at, size: pages * PAGE, kind: VmaKind::Direct, prot: RW, phys: PHYS + from * PAGE, mtype: t, name: "alias".into(), slots: 0, off: 0, born: 0 });
    }

    /// A direct mapping carries the type of the allocation it maps from the start: `direct_map_type` answers it for every value
    /// of the physical type (and 0 where nothing is allocated); a type the call passes (`sceKernelMapDirectMemory2`, -1 = none)
    /// wins and is then set on the physical range; both queries agree. Flexible and reserved maps carry 0 as before.
    #[test]
    fn direct_map_carries_the_allocation_type_from_the_start() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::direct_map_carries_the_allocation_type_from_the_start")) {
            return;
        }
        let (a, p) = setup(0x7F15_0000_0000, 4);
        {
            let mut st = MEM.lock();
            for t in (-1..=10).chain([255, i32::MAX]) {
                st.dmem_set_type(p, p + 4 * PAGE, t.max(0));
                assert_eq!(st.direct_map_type(p + PAGE, -1), t.max(0), "no type given: the allocation's");
                assert_eq!(st.direct_map_type(p + PAGE, 4), 4, "a type given wins");
            }
            assert_eq!(st.direct_map_type(p + 100 * PAGE, -1), 0, "no allocation under it");
            assert_eq!(st.direct_map_type(p + 100 * PAGE, 6), 6);
            st.dmem_set_type(p, p + 4 * PAGE, 3);
        }
        // A mapping made after the allocation was typed 3 answers 3 in both queries, before any op 4 or Mtypeprotect.
        map_alias(a + 0x100 * PAGE, 0, 2, -1);
        unsafe {
            assert_eq!(query(a + 0x100 * PAGE), (a + 0x100 * PAGE, a + 0x102 * PAGE, p, RW as i32, 3));
            assert_eq!(dmem_type(p).0, 3);
            // A type given with the map: the whole physical range it maps takes it, both queries answer it, the page after keeps its own.
            map_alias(a + 0x200 * PAGE, 2, 1, 9);
            MEM.lock().dmem_set_type(p + 2 * PAGE, p + 3 * PAGE, 9);
            assert_eq!(query(a + 0x200 * PAGE).4, 9);
            assert_eq!(dmem_type(p + 2 * PAGE).0, 9);
            assert_eq!(query(a + 3 * PAGE).4, 3, "the page after: the first mapping keeps the allocation's type");
            assert_eq!(query(a + 2 * PAGE).4, 9, "the other mapping of that page answers it too");
            // Nochange: a flexible mapping answers 0 and a reserved one too.
            assert_eq!(query(a + 4 * PAGE).4, 0);
        }
    }

    /// Two mappings of one physical range: the type belongs to the physical allocation (the rule at `MemState::dmem_set_type`).
    /// Operation 4 through one mapping retypes the other too and `sceKernelGetDirectMemoryType` follows; `sceKernelMtypeprotect`
    /// through the other retypes the first; a mapping of other physical pages is not touched; protection stays per mapping.
    #[test]
    fn a_type_change_through_one_mapping_is_the_allocations_for_every_mapping_of_it() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::a_type_change_through_one_mapping_is_the_allocations_for_every_mapping_of_it")) {
            return;
        }
        let (a, p) = setup(0x7F16_0000_0000, 8);
        let b = a + 0x100 * PAGE;
        map_alias(b, 2, 4, -1); // physical pages 2..6 again, at b
        unsafe {
            assert_eq!(query(b).4, 3);
            // Retype pages 3..5 through the alias: the original mapping answers it, split where the type changes; both read the same.
            assert_eq!(run(&[entry(b + PAGE, 2 * PAGE, PROT_CPU_READ as u8, 6, 4)]), (0, 1));
            assert_eq!(query(b + PAGE), (b + PAGE, b + 3 * PAGE, p + 3 * PAGE, PROT_CPU_READ as i32, 6));
            assert_eq!(query(a + 3 * PAGE), (a + 3 * PAGE, a + 5 * PAGE, p + 3 * PAGE, RW as i32, 6), "the other mapping answers the new type, keeps its protection");
            assert_eq!(query(a), (a, a + 3 * PAGE, p, RW as i32, 3), "the original is clipped where the type changes");
            assert_eq!(query(a + 5 * PAGE), (a + 5 * PAGE, a + 8 * PAGE, p + 5 * PAGE, RW as i32, 3));
            assert_eq!(query(b), (b, b + PAGE, p + 2 * PAGE, RW as i32, 3), "the alias before its retyped part");
            assert_eq!(dmem_type(p + 3 * PAGE).0, 6);
            assert_eq!(dmem_type(p + 2 * PAGE).0, 3);
            assert_eq!(dmem_type(p + 5 * PAGE).0, 3);
            assert_eq!(dmem_type(p + 8 * PAGE).0, 2, "the block after the allocation");
            // Mtypeprotect through the original retypes the alias's page 4 (physical page 4) and nothing else.
            assert_eq!(sceKernelMtypeprotect(a + 4 * PAGE, PAGE, 1, RW as i32), 0);
            assert_eq!(query(b + 2 * PAGE).4, 1);
            assert_eq!(query(b + 3 * PAGE).4, 3, "physical page 5");
            assert_eq!(query(b + PAGE).4, 6, "physical page 3 keeps the earlier change");
            assert_eq!(dmem_type(p + 4 * PAGE).0, 1);
            // The part after the retyped pages is one extent of type 3 again.
            assert_eq!(query(a + 5 * PAGE), (a + 5 * PAGE, a + 8 * PAGE, p + 5 * PAGE, RW as i32, 3));
            // Nochange: protection only (op 2 and mprotect) keeps the type in every mapping.
            assert_eq!(run(&[entry(b + PAGE, PAGE, RW as u8, 0, 2)]), (0, 1));
            assert_eq!(sceKernelMprotect(a + 4 * PAGE, PAGE, PROT_CPU_READ as i32), 0);
            assert_eq!(query(b + PAGE).4, 6);
            assert_eq!(query(a + 4 * PAGE).4, 1);
            assert_eq!(query(a + 3 * PAGE).4, 6);
        }
    }

    /// One direct mapping over two allocations of different types: `sceKernelVirtualQuery` answers the part around the queried
    /// address (extent and type, offset of its first byte) and `flags & 1` (the next mapping at or after the address) answers the
    /// first part; two touching allocations of one type read as one extent; a mapping whose allocation was released answers its
    /// own recorded type, whole.
    #[test]
    fn virtual_query_follows_the_type_of_the_physical_memory_behind_the_address() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::virtual_query_follows_the_type_of_the_physical_memory_behind_the_address")) {
            return;
        }
        let base = 0x7F17_0000_0000u64;
        let size = 8 * PAGE;
        assert!(!unsafe { VirtualAlloc(base as _, size as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.is_null());
        {
            let mut st = MEM.lock();
            // Physical: pages 0..2 type 3, 2..4 type 3 (a second allocation), 4..6 type 5, 6..8 not allocated.
            st.dmem.insert(PHYS, DmemBlock::test_block(2 * PAGE, 3));
            st.dmem.insert(PHYS + 2 * PAGE, DmemBlock::test_block(2 * PAGE, 3));
            st.dmem.insert(PHYS + 4 * PAGE, DmemBlock::test_block(2 * PAGE, 5));
            st.vmas.insert(base, Vma { start: base, size, kind: VmaKind::Direct, prot: RW, phys: PHYS, mtype: 3, name: "d".into(), slots: 0, off: 0, born: 0 });
        }
        unsafe {
            assert_eq!(query(base), (base, base + 4 * PAGE, PHYS, RW as i32, 3), "two allocations of one type: one extent");
            assert_eq!(query(base + 3 * PAGE + 7).1, base + 4 * PAGE);
            assert_eq!(query(base + 5 * PAGE), (base + 4 * PAGE, base + 6 * PAGE, PHYS + 4 * PAGE, RW as i32, 5));
            // The part with no allocation under it: no run, the mapping whole as recorded (3), the old answer.
            assert_eq!(query(base + 7 * PAGE), (base, base + 8 * PAGE, PHYS, RW as i32, 3));
            // flags & 1 from an address before the mapping: the first part.
            let mut q = std::mem::MaybeUninit::<VirtualQueryInfo>::zeroed();
            assert_eq!(sceKernelVirtualQuery(base - PAGE, 1, q.as_mut_ptr() as *mut u8, std::mem::size_of::<VirtualQueryInfo>() as u64), 0);
            let q = q.assume_init();
            assert_eq!((q.start, q.end, q.offset, q.memory_type), (base, base + 4 * PAGE, PHYS, 3));
            // The type of the physical pages at the first query agrees with GetDirectMemoryType at each part.
            assert_eq!(dmem_type(PHYS + 5 * PAGE).0, 5);
            assert_eq!(dmem_type(PHYS + PAGE).0, 3);
        }
    }

    /// Nochange: flexible mappings, reserved ranges and `sceKernelMprotect` / operation 2 answer as before (type 0 until a type
    /// call names them), and a flexible mapping's type stays its own (no physical block to share).
    #[test]
    fn flexible_and_protect_only_answers_are_unchanged() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::flexible_and_protect_only_answers_are_unchanged")) {
            return;
        }
        let (a, p) = setup(0x7F18_0000_0000, 2);
        unsafe {
            let (s, e, _, prot, t) = query(a + 2 * PAGE);
            assert_eq!((s, e, prot, t), (a + 2 * PAGE, a + 4 * PAGE, RW as i32, 0));
            assert_eq!(sceKernelMprotect(a + 2 * PAGE, PAGE, PROT_CPU_READ as i32), 0);
            let (s, e, _, prot, t) = query(a + 2 * PAGE);
            assert_eq!((s, e, prot, t), (a + 2 * PAGE, a + 3 * PAGE, PROT_CPU_READ as i32, 0));
            assert_eq!(run(&[entry(a + 3 * PAGE, PAGE, PROT_CPU_READ as u8, 0, 2)]), (0, 1));
            assert_eq!(query(a + 3 * PAGE).4, 0);
            assert_eq!(query(a), (a, a + 2 * PAGE, p, RW as i32, 3), "direct: the allocation's type");
            // A flexible piece typed by op 4 keeps it alone; the direct neighbour is untouched.
            assert_eq!(run(&[entry(a + 2 * PAGE, PAGE, RW as u8, 8, 4)]), (0, 1));
            assert_eq!(query(a + 2 * PAGE).4, 8);
            assert_eq!(query(a + 3 * PAGE).4, 0);
            assert_eq!(query(a + PAGE).4, 3);
            assert_eq!(dmem_type(p).0, 3);
        }
    }
}
