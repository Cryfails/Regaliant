//! The compute programs the game's executable holds (`eboot.bin`): the built-in shader objects the game registers itself, with no
//! bundle behind them (lane wstore, S2).
//!
//! The executable is read as the port's loader reads it (`loader::load_bytes`): a decrypted SELF container is rebuilt into its ELF
//! (`dsconfig::self_file::decrypted_elf`), `sce_elf::Module::parse` gives the segments and the dynamic table, each loadable
//! segment is copied to its virtual address, and the relocations are applied (`loader::relocate`): a `RELATIVE` relocation
//! writes `base + addend`, here with base 0, so every pointer the game's data holds is a virtual address of the image. No code
//! runs and nothing is mapped into the guest's address space.
//!
//! A shader object is 0x130 bytes laid out as `sceAgcCreateShader` registers them (`wholeset::compute_capture`: magic `1234` and
//! 0x18 in its first two words, its own size at 0x40, its code size at 0x44, its stage at 0x5a; its pointer fields are offsets from
//! their own address). The code is not inline. Where an object's code is comes from the game's own data, by two sources:
//!
//! * the pointer slots: the executable's data holds the object's address in one pointer slot and the code's address in the next
//!   8-byte slot (both `RELATIVE` relocations), which is how the game's tables of built-in programs are laid out;
//! * the game's own code: its registration code names an object and then its code in two `lea r64, [rip+disp32]` instructions one
//!   after the other (Intel SDM Vol. 2A, LEA: REX.W 8D /r; a ModRM of mod 00 and r/m 101 addresses RIP-relative, a 32-bit displacement
//!   from the address of the next instruction). The first names an object (an address where a shader object begins), the second the
//!   address of its code. The code is scanned for the pairs in the executable segments of the loaded image; no code runs.
//!
//! An object is placed only where one of the two says so (or both, and they agree: a conflict is `eboot_object_unresolved`). The
//! table layout (each code at the next 0x100 after the previous one's end, `find_programs`) is a third reading only: it is checked
//! against the proofs (counted), and an object only the layout places is `eboot_object_layout_only`: counted, never built. The
//! built-in programs the game dispatched were found here under the hash its dispatches carry (checked by the cover verb).

use super::wholeset::{RawStage, BUNDLE_COMPUTE, BUNDLE_PIXEL, BUNDLE_VERTEX};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The refusal for a shader object of the executable the game's own data does not place (or places at two addresses).
pub(super) const UNRESOLVED: &str = "eboot_object_unresolved";
/// The refusal for a shader object only the table layout places: counted, not built.
pub(super) const LAYOUT_ONLY: &str = "eboot_object_layout_only";

/// The magic words of a registered shader object's first two words (`RegisteredStage::read`).
const MAGIC: u32 = 0x3433_3231;
const MAGIC2: u32 = 0x18;

/// Which of the game's own data places an object's code.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Proof {
    /// The pointer slots (an object slot and the code slot after it).
    Slot,
    /// The game's code: two RIP-relative `lea` instructions, the object and then its code.
    Code,
    /// Both, at the same address.
    Both,
}

/// One built-in shader program: its object and code as the file form of a bundle entry has them.
pub(super) struct EbootProgram {
    /// The object's virtual address in the image.
    pub object_at: u64,
    pub code_at: u64,
    pub raw: RawStage,
    pub proof: Proof,
}

/// What the executable holds.
#[derive(Default)]
pub(super) struct EbootSet {
    pub programs: Vec<EbootProgram>,
    /// The vertex and pixel objects the same proofs place (`wholeset::GameSet::add_eboot` makes stages and pairs of them).
    pub graphics: Vec<EbootProgram>,
    /// Compute objects no proof places, or two proofs place at different addresses (`eboot_object_unresolved`).
    pub unresolved: u32,
    /// Compute objects only the table layout places (`eboot_object_layout_only`): not built.
    pub layout_only: u32,
    /// The same two counts for the vertex and pixel objects.
    pub graphics_unresolved: u32,
    pub graphics_layout_only: u32,
    /// Shader objects of the executable that are not compute (vertex, pixel).
    pub graphics_objects: u32,
    /// Objects placed by each proof (every stage), and how the table layout reads the placed objects: where the layout walk has an
    /// address for a placed object, whether it is the proof's.
    pub by_slot: u32,
    pub by_code: u32,
    pub by_both: u32,
    pub layout_agrees: u32,
    pub layout_differs: u32,
    /// The executable could not be read: its name (`eboot_missing`, `eboot_unreadable`).
    pub unread: Option<&'static str>,
}

fn rd32(b: &[u8], at: u64) -> Option<u32> {
    let at = usize::try_from(at).ok()?;
    b.get(at..at.checked_add(4)?).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
}

fn rd64(b: &[u8], at: u64) -> Option<u64> {
    let at = usize::try_from(at).ok()?;
    b.get(at..at.checked_add(8)?).map(|x| u64::from_le_bytes(x.try_into().unwrap()))
}

/// The header size a shader object states, when `at` starts one (`RegisteredStage::read`'s own bounds: 0x60 to 64 KiB).
fn object_extent(image: &[u8], at: u64) -> Option<(u32, u32, u8)> {
    if rd32(image, at)? != MAGIC || rd32(image, at + 4)? != MAGIC2 {
        return None;
    }
    let (header, code) = (rd32(image, at + 0x40)?, rd32(image, at + 0x44)?);
    let stage = *image.get(usize::try_from(at + 0x5a).ok()?)?;
    ((0x60..=64 * 1024).contains(&header) && (4..=256 * 1024).contains(&code)).then_some((header, code, stage))
}

/// The code of a packed shader table is laid out one object after the next, each code starting at the next multiple of this.
const CODE_ALIGN: u64 = 0x100;

/// `lea r64, [rip+disp32]` at `at` (REX.W or REX.W+R, opcode 8D, ModRM mod 00 r/m 101, a 32-bit displacement from the next
/// instruction): the address it names. Intel SDM Vol. 2A, LEA.
fn rip_lea(image: &[u8], at: usize) -> Option<u64> {
    let b = image.get(at..at.checked_add(7)?)?;
    if (b[0] != 0x48 && b[0] != 0x4C) || b[1] != 0x8D || b[2] & 0xC7 != 0x05 {
        return None;
    }
    let disp = i64::from(i32::from_le_bytes([b[3], b[4], b[5], b[6]]));
    u64::try_from((at as i64).checked_add(7)?.checked_add(disp)?).ok()
}

/// The code addresses the game's code names for each object: in `ranges` (the executable segments of the image), an object's address
/// named by a RIP-relative `lea` and then another `lea` right after it names the code. Cost: one pass over the segments, offline.
fn code_pairs(image: &[u8], ranges: &[(usize, usize)], objects: &BTreeMap<u64, (u32, u32, u8)>) -> BTreeMap<u64, Vec<u64>> {
    let mut out: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for &(start, end) in ranges {
        let end = end.min(image.len());
        let mut at = start;
        while at + 14 <= end {
            // (The opcode byte is the cheap test.)
            if image[at + 1] == 0x8D {
                if let Some(object) = rip_lea(image, at).filter(|a| objects.contains_key(a)) {
                    if let Some(code) = rip_lea(image, at + 7) {
                        let size = u64::from(objects[&object].1);
                        if code.checked_add(size).is_some_and(|e| e <= image.len() as u64) {
                            let list = out.entry(object).or_default();
                            if !list.contains(&code) {
                                list.push(code);
                            }
                        }
                    }
                }
            }
            at += 1;
        }
    }
    out
}

/// The built-in shader programs of an image whose pointer slots are `slots` (slot address, the value its relocation writes) and whose
/// executable segments are `ranges`, and the counts of what did not resolve. The image is the loaded executable: segments at their
/// virtual addresses, relocations applied.
///
/// Every shader object the image holds is found by its own header. An object's code is placed by the game's own data: a slot that
/// holds the object and the next slot the code (`slots`), and a pair of RIP-relative `lea` instructions in the game's code naming the
/// object and then its code (`code_pairs`). Two proofs of one object must name the same address; otherwise the object is
/// `eboot_object_unresolved`, as is an object that has none and no layout address.
///
/// The game also keeps its built-in shaders as a packed table: the objects follow one another in memory, their codes follow one
/// another in a code area, each at the next `CODE_ALIGN` after the previous code's end. A run of objects that follow each other is
/// read as one table where the first object of the run is anchored (has a proof) and every later anchor of the run sits exactly where
/// the layout puts it; an anchor that does not leaves the objects since the previous anchor without a layout address and the run starts
/// again at that anchor. Objects after the run's last anchor have a layout address only when a later anchor check held and no anchor
/// failed. This reading places nothing: an object only the layout places is `eboot_object_layout_only` (counted, never built), and the
/// layout's address of each placed object is compared with its proof's (`layout_agrees`, `layout_differs`).
pub(super) fn find_programs(image: &[u8], slots: &BTreeMap<u64, u64>, ranges: &[(usize, usize)]) -> EbootSet {
    let mut set = EbootSet::default();
    // Every object the image holds, by address: (header size, code size, stage).
    let mut objects: BTreeMap<u64, (u32, u32, u8)> = BTreeMap::new();
    let mut at = 0usize;
    while at + 8 <= image.len() {
        if image[at..at + 4] == MAGIC.to_le_bytes() {
            if let Some(extent) = object_extent(image, at as u64) {
                objects.insert(at as u64, extent);
            }
        }
        at += 4;
    }
    // The codes the proofs give each object: the slots', then the game's code's.
    let mut anchors: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut by_slot: BTreeSet<u64> = BTreeSet::new();
    let mut by_code: BTreeSet<u64> = BTreeSet::new();
    for (&slot, &value) in slots {
        if objects.contains_key(&value) {
            if let Some(&code_at) = slots.get(&(slot + 8)) {
                by_slot.insert(value);
                let list = anchors.entry(value).or_default();
                if !list.contains(&code_at) {
                    list.push(code_at);
                }
            }
        }
    }
    for (object, codes) in code_pairs(image, ranges, &objects) {
        by_code.insert(object);
        let list = anchors.entry(object).or_default();
        for code_at in codes {
            if !list.contains(&code_at) {
                list.push(code_at);
            }
        }
    }
    // The objects that follow each other, in order, read as a packed table: the layout's address of each.
    let addrs: Vec<u64> = objects.keys().copied().collect();
    let mut layout: BTreeMap<u64, u64> = BTreeMap::new();
    let mut i = 0;
    while i < addrs.len() {
        let mut run = vec![addrs[i]];
        while let Some(&next) = addrs.get(i + run.len()) {
            let last = *run.last().unwrap();
            if next != last + u64::from(objects[&last].0) {
                break;
            }
            run.push(next);
        }
        i += run.len();
        // Walk the run: `pending` are the objects since the last anchor, with the code the layout gives each.
        let mut pending: Vec<(u64, u64)> = Vec::new();
        let mut cursor: Option<u64> = None;
        let (mut checked, mut failed) = (false, false);
        for &obj in &run {
            let size = objects[&obj].1;
            let list = anchors.get(&obj).map(Vec::as_slice).unwrap_or(&[]);
            let code_at = match (cursor, list) {
                (Some(want), [_, ..]) if list.contains(&want) => {
                    checked = true;
                    for (o, c) in pending.drain(..) {
                        layout.insert(o, c);
                    }
                    layout.insert(obj, want);
                    want
                }
                (Some(want), [one]) => {
                    // An anchor the layout does not reach: the objects since the last anchor have no layout address.
                    failed = true;
                    pending.clear();
                    layout.insert(obj, want);
                    *one
                }
                (None, [one]) => *one,
                (_, [_, _, ..]) => {
                    // An object two proofs place at different codes: the layout cannot say which; the run starts again after it.
                    failed = true;
                    pending.clear();
                    cursor = None;
                    continue;
                }
                (Some(want), []) => {
                    pending.push((obj, want));
                    want
                }
                (None, []) => continue,
            };
            cursor = Some((code_at + u64::from(size) + CODE_ALIGN - 1) & !(CODE_ALIGN - 1));
        }
        if checked && !failed {
            for (o, c) in pending.drain(..) {
                layout.insert(o, c);
            }
        }
    }
    for (&obj, &(header, code_size, stage)) in &objects {
        let (kind, compute) = match stage {
            0 => (BUNDLE_COMPUTE, true),
            1 => (BUNDLE_PIXEL, false),
            2 => (BUNDLE_VERTEX, false),
            _ => {
                set.graphics_objects += 1;
                continue;
            }
        };
        if !compute {
            set.graphics_objects += 1;
        }
        let refuse = |set: &mut EbootSet, only_layout: bool| match (compute, only_layout) {
            (true, true) => set.layout_only += 1,
            (true, false) => set.unresolved += 1,
            (false, true) => set.graphics_layout_only += 1,
            (false, false) => set.graphics_unresolved += 1,
        };
        let placed = match anchors.get(&obj).map(Vec::as_slice) {
            Some([one]) => *one,
            Some(_) => {
                refuse(&mut set, false);
                continue;
            }
            None => {
                refuse(&mut set, layout.contains_key(&obj));
                continue;
            }
        };
        let (object, code) = (
            usize::try_from(obj).ok().and_then(|a| image.get(a..a.checked_add(header as usize)?)),
            usize::try_from(placed).ok().and_then(|a| image.get(a..a.checked_add(code_size as usize)?)),
        );
        let (Some(object), Some(code)) = (object, code) else {
            refuse(&mut set, false);
            continue;
        };
        let proof = match (by_slot.contains(&obj), by_code.contains(&obj)) {
            (true, true) => Proof::Both,
            (true, false) => Proof::Slot,
            _ => Proof::Code,
        };
        match proof {
            Proof::Slot => set.by_slot += 1,
            Proof::Code => set.by_code += 1,
            Proof::Both => set.by_both += 1,
        }
        match layout.get(&obj) {
            Some(&l) if l == placed => set.layout_agrees += 1,
            Some(_) => set.layout_differs += 1,
            None => {}
        }
        let program = EbootProgram { object_at: obj, code_at: placed, raw: RawStage { kind, code: code.to_vec(), object: object.to_vec() }, proof };
        if compute { set.programs.push(program) } else { set.graphics.push(program) }
    }
    set.programs.sort_by_key(|p| p.object_at);
    set.graphics.sort_by_key(|p| p.object_at);
    set
}

/// The image of the executable and the pointer slots its `RELATIVE` relocations fill, or why not.
fn load_image(bytes: Vec<u8>) -> Result<(Vec<u8>, BTreeMap<u64, u64>, Vec<(usize, usize)>), String> {
    let bytes = if dsconfig::self_file::is_self(&bytes) { dsconfig::self_file::decrypted_elf(&bytes)? } else { bytes };
    let m = sce_elf::Module::parse(bytes).map_err(|e| e.to_string())?;
    let dynamic = m.dynamic().map_err(|e| e.to_string())?;
    let span = usize::try_from(m.image_span(0x1000)).map_err(|_| "image size")?;
    // (A sane size: the loader maps the same span.)
    if span == 0 || span > 1 << 31 {
        return Err("image size".into());
    }
    let mut image = vec![0u8; span];
    for (i, ph) in m.phdrs.iter().enumerate() {
        if matches!(ph.p_type, sce_elf::PT_LOAD | sce_elf::PT_SCE_RELRO) {
            if let Some(data) = m.segment_data(i) {
                let at = usize::try_from(ph.p_vaddr).map_err(|_| "segment address")?;
                image.get_mut(at..at.checked_add(data.len()).ok_or("segment size")?).ok_or("segment past the image")?.copy_from_slice(data);
            }
        }
    }
    // The executable segments: PT_LOAD with PF_X (flag bit 0).
    let ranges: Vec<(usize, usize)> = m.phdrs.iter()
        .filter(|ph| ph.p_type == sce_elf::PT_LOAD && ph.p_flags & 1 != 0)
        .filter_map(|ph| Some((usize::try_from(ph.p_vaddr).ok()?, usize::try_from(ph.p_vaddr.checked_add(ph.p_filesz)?).ok()?)))
        .collect();
    let mut slots = BTreeMap::new();
    for r in dynamic.relas.iter().chain(dynamic.plt_relas.iter()) {
        if r.r_type() != sce_elf::reloc::RELATIVE {
            continue;
        }
        let at = usize::try_from(r.offset).map_err(|_| "relocation offset")?;
        let value = (r.addend as u64).to_le_bytes();
        image.get_mut(at..at.checked_add(8).ok_or("relocation offset")?).ok_or("relocation outside the image")?.copy_from_slice(&value);
        slots.insert(r.offset, r.addend as u64);
    }
    Ok((image, slots, ranges))
}

/// The executables read so far, by game folder: the dry run, the compute set and the cover verb each ask for the same one.
static READ: Mutex<Vec<(PathBuf, Arc<EbootSet>)>> = Mutex::new(Vec::new());

/// The built-in shader programs of the game folder's executable (`<game>/eboot.bin`), read once per folder.
pub(super) fn read(game: &Path) -> Arc<EbootSet> {
    if let Some((_, found)) = READ.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(p, _)| p == game) {
        return found.clone();
    }
    let path = game.join("eboot.bin");
    let set = match std::fs::read(&path) {
        Err(_) => EbootSet { unread: Some("eboot_missing"), ..Default::default() },
        Ok(bytes) => match load_image(bytes) {
            Ok((image, slots, ranges)) => find_programs(&image, &slots, &ranges),
            Err(_) => EbootSet { unread: Some("eboot_unreadable"), ..Default::default() },
        },
    };
    let set = Arc::new(set);
    READ.lock().unwrap_or_else(|e| e.into_inner()).push((game.to_owned(), set.clone()));
    set
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::compute::{REG_PGM_LO, REG_NUM_THREAD_X, REG_RSRC1, REG_RSRC2};

    /// A compute object as the files lay it out: 0x60 prefix, the SH pairs after it.
    fn object(code_bytes: u32, rsrc2: u32) -> Vec<u8> {
        let pairs = [(REG_PGM_LO, 0u32), (REG_PGM_LO + 1, 0), (REG_NUM_THREAD_X, 64), (REG_NUM_THREAD_X + 1, 1), (REG_NUM_THREAD_X + 2, 1), (REG_RSRC1, 0x402c_0000), (REG_RSRC2, rsrc2)];
        let len = 0x60 + 8 * pairs.len();
        let mut o = vec![0u8; len];
        o[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        o[4..8].copy_from_slice(&MAGIC2.to_le_bytes());
        o[0x40..0x44].copy_from_slice(&(len as u32).to_le_bytes());
        o[0x44..0x48].copy_from_slice(&code_bytes.to_le_bytes());
        o[0x5a] = 0;
        o[0x5c] = pairs.len() as u8;
        // The SH pair pointer (0x20): the offset from the field's own address to the pairs at 0x60.
        o[0x20..0x28].copy_from_slice(&0x40u64.to_le_bytes());
        for (i, (reg, value)) in pairs.iter().enumerate() {
            o[0x60 + 8 * i..0x64 + 8 * i].copy_from_slice(&reg.to_le_bytes());
            o[0x64 + 8 * i..0x68 + 8 * i].copy_from_slice(&value.to_le_bytes());
        }
        o
    }

    #[test]
    fn an_object_paired_with_its_code_by_the_next_slot_is_a_program_and_an_unpaired_one_is_named() {
        let mut image = vec![0u8; 0x4000];
        let (a, b) = (object(4, 0x90), object(4, 0x92));
        image[0x1000..0x1000 + a.len()].copy_from_slice(&a);
        image[0x1200..0x1200 + b.len()].copy_from_slice(&b);
        // The code: s_endpgm.
        image[0x2000..0x2004].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
        // A table: slot 0x3000 holds object a and the next slot its code; slot 0x3018 holds object b and nothing paired.
        let slots: BTreeMap<u64, u64> = [(0x3000, 0x1000), (0x3008, 0x2000), (0x3018, 0x1200)].into();
        for (&s, &v) in &slots {
            image[s as usize..s as usize + 8].copy_from_slice(&v.to_le_bytes());
        }
        let set = find_programs(&image, &slots, &[]);
        assert_eq!((set.programs.len(), set.unresolved, set.graphics_objects), (1, 1, 0));
        assert_eq!((set.by_slot, set.by_code, set.by_both), (1, 0, 0));
        let p = &set.programs[0];
        assert_eq!((p.object_at, p.code_at, p.raw.code.len(), p.raw.object.len()), (0x1000, 0x2000, 4, a.len()));
        // The capture the file form makes is the program's own: RSRC2 and the thread counts come from the object.
        let cap = super::super::wholeset::compute_capture(&p.raw).unwrap();
        let regs = super::super::compute::ComputeRegs::read(&cap.header).unwrap();
        assert_eq!((regs.rsrc2, regs.num_thread), (0x90, [64, 1, 1]));
        assert_eq!(cap.modifier, 0, "a null specials pointer is a zero modifier, as the capture reads it");
    }

    #[test]
    fn a_code_address_past_the_image_leaves_the_object_unresolved_and_a_graphics_object_is_counted_apart() {
        let mut image = vec![0u8; 0x2000];
        let a = object(8, 0x90);
        image[0x100..0x100 + a.len()].copy_from_slice(&a);
        let mut g = object(8, 0x90);
        g[0x5a] = 1;
        image[0x400..0x400 + g.len()].copy_from_slice(&g);
        let slots: BTreeMap<u64, u64> = [(0x1000, 0x100), (0x1008, 0xff_0000), (0x1010, 0x400), (0x1018, 0x800)].into();
        let set = find_programs(&image, &slots, &[]);
        assert_eq!((set.programs.len(), set.unresolved, set.graphics_objects), (0, 1, 1));
    }

    /// Four objects that follow each other (codes of 4, 0x108, 4 and 4 bytes) and the slots that pair `anchored` of them with the code
    /// address the slot table states for it.
    fn packed(anchors: &[(usize, u64)]) -> EbootSet {
        let mut image = vec![0u8; 0x8000];
        let sizes = [4u32, 0x108, 4, 4];
        let mut at = 0x1000usize;
        let mut starts = Vec::new();
        for (i, &size) in sizes.iter().enumerate() {
            let o = object(size, 0x90 + i as u32);
            starts.push(at as u64);
            image[at..at + o.len()].copy_from_slice(&o);
            at += o.len();
        }
        let mut slots = BTreeMap::new();
        for (n, &(index, code)) in anchors.iter().enumerate() {
            let slot = 0x6000 + 0x20 * n as u64;
            slots.insert(slot, starts[index]);
            slots.insert(slot + 8, code);
        }
        find_programs(&image, &slots, &[])
    }

    #[test]
    fn the_layout_only_checks_the_proofs_and_places_nothing() {
        // Object 0 at 0x2000 ends 0x2004, so object 1 sits at 0x2100 (it ends 0x2208) and object 2 at 0x2300: the anchor on 2 agrees. The
        // objects the layout alone reaches (1 and 3) are named and counted, never built.
        let set = packed(&[(0, 0x2000), (2, 0x2300)]);
        let at: Vec<(u64, u64)> = set.programs.iter().map(|p| (p.object_at, p.code_at)).collect();
        assert_eq!((set.unresolved, set.layout_only, set.layout_agrees, set.layout_differs, at), (0, 2, 1, 0, vec![(0x1000, 0x2000), (0x1130, 0x2300)]));
    }

    #[test]
    fn an_anchor_the_layout_does_not_reach_leaves_the_objects_since_the_last_anchor_and_after_the_run_unresolved() {
        let set = packed(&[(0, 0x2000), (2, 0x2400)]);
        let at: Vec<u64> = set.programs.iter().map(|p| p.object_at).collect();
        assert_eq!((set.unresolved, set.layout_only, set.layout_differs, at), (2, 0, 1, vec![0x1000, 0x1130]));
        // With no second anchor nothing checks the layout: the unpaired objects stay named.
        let set = packed(&[(0, 0x2000)]);
        assert_eq!((set.unresolved, set.layout_only, set.programs.len()), (3, 0, 1));
        // An unpaired first object has no code to start from.
        let set = packed(&[(1, 0x2100)]);
        assert_eq!((set.unresolved, set.layout_only, set.programs.len()), (3, 0, 1));
    }

    /// `lea rax, [rip+disp]` at `at` naming `target`.
    fn lea(image: &mut [u8], at: usize, target: u64) {
        let disp = (target as i64 - (at as i64 + 7)) as i32;
        image[at..at + 3].copy_from_slice(&[0x48, 0x8D, 0x05]);
        image[at + 3..at + 7].copy_from_slice(&disp.to_le_bytes());
    }

    /// An image with two objects at 0x1000 and 0x1098 (codes of 4 bytes), code areas at 0x2000 and 0x2100, and a text segment at 0x3000.
    fn coded() -> Vec<u8> {
        let mut image = vec![0u8; 0x4000];
        for (k, rsrc2) in [0x90u32, 0x92].into_iter().enumerate() {
            let o = object(4, rsrc2);
            image[0x1000 + 0x98 * k..0x1000 + 0x98 * k + o.len()].copy_from_slice(&o);
        }
        image
    }

    #[test]
    fn the_games_own_code_naming_an_object_and_then_its_code_places_it() {
        let mut image = coded();
        // Registration code: lea (object 0), lea (its code); then object 1 and its code.
        lea(&mut image, 0x3000, 0x1000);
        lea(&mut image, 0x3007, 0x2000);
        lea(&mut image, 0x3010, 0x1098);
        lea(&mut image, 0x3017, 0x2100);
        let set = find_programs(&image, &BTreeMap::new(), &[(0x3000, 0x3100)]);
        let at: Vec<(u64, u64, Proof)> = set.programs.iter().map(|p| (p.object_at, p.code_at, p.proof)).collect();
        assert_eq!((set.unresolved, set.layout_only, set.by_code, at), (0, 0, 2, vec![(0x1000, 0x2000, Proof::Code), (0x1098, 0x2100, Proof::Code)]));
        // The layout reads the same: the first anchors the run (it has no layout address), the second agrees (0x2000 + 4 rounds up to 0x2100).
        assert_eq!((set.layout_agrees, set.layout_differs), (1, 0));
        // Outside the executable segments nothing is read as code.
        let set = find_programs(&image, &BTreeMap::new(), &[]);
        assert_eq!((set.programs.len(), set.unresolved), (0, 2));
        // An object named but not followed by a lea of its code is not placed by the code.
        let mut one = coded();
        lea(&mut one, 0x3000, 0x1000);
        let set = find_programs(&one, &BTreeMap::new(), &[(0x3000, 0x3100)]);
        assert_eq!((set.programs.len(), set.unresolved), (0, 2));
    }

    #[test]
    fn a_slot_and_the_code_that_agree_are_both_proofs_and_two_codes_for_one_object_are_unresolved() {
        let mut image = coded();
        lea(&mut image, 0x3000, 0x1000);
        lea(&mut image, 0x3007, 0x2000);
        let slots: BTreeMap<u64, u64> = [(0x3800, 0x1000), (0x3808, 0x2000)].into();
        let set = find_programs(&image, &slots, &[(0x3000, 0x3100)]);
        assert_eq!((set.programs.len(), set.by_both, set.unresolved), (1, 1, 1));
        assert_eq!(set.programs[0].proof, Proof::Both);
        // The slot names another code: the object is not placed.
        let slots: BTreeMap<u64, u64> = [(0x3800, 0x1000), (0x3808, 0x2200)].into();
        let set = find_programs(&image, &slots, &[(0x3000, 0x3100)]);
        assert_eq!((set.programs.len(), set.unresolved), (0, 2));
    }

    #[test]
    fn a_missing_executable_is_named_and_reads_nothing() {
        let set = read(Path::new("no-such-game-folder-for-the-test"));
        assert_eq!((set.unread, set.programs.len()), (Some("eboot_missing"), 0));
    }
}
