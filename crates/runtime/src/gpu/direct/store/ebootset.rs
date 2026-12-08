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
//! their own address). The code is not inline: the executable's data holds the object's address in one pointer slot and the
//! code's address in the next 8-byte slot (both `RELATIVE` relocations), which is how the game's tables of built-in programs
//! are laid out (checked against the registered content hashes of the capture inputs by the cover verb: a built-in program the
//! game dispatched is found here under the hash its dispatches carry). An object no slot pairs with a code address, or whose code
//! is outside the image, is named `eboot_object_unresolved`; nothing is guessed from the code's neighbours.

use super::wholeset::{RawStage, BUNDLE_COMPUTE, BUNDLE_PIXEL, BUNDLE_VERTEX};
use std::collections::BTreeMap;
use std::path::Path;

/// The refusal for a shader object of the executable that no pointer slot pairs with its code.
pub(super) const UNRESOLVED: &str = "eboot_object_unresolved";

/// The magic words of a registered shader object's first two words (`RegisteredStage::read`).
const MAGIC: u32 = 0x3433_3231;
const MAGIC2: u32 = 0x18;

/// One built-in compute program: its object and code as the file form of a bundle entry has them.
pub(super) struct EbootProgram {
    /// The object's virtual address in the image.
    pub object_at: u64,
    pub code_at: u64,
    pub raw: RawStage,
}

/// What the executable holds.
#[derive(Default)]
pub(super) struct EbootSet {
    pub programs: Vec<EbootProgram>,
    /// The vertex and pixel objects the same layout resolves (the cover verb names them; the store builds no pair from them).
    pub graphics: Vec<EbootProgram>,
    /// Compute objects by the name they were not resolved with (`eboot_object_unresolved`).
    pub unresolved: u32,
    /// Shader objects of the executable that are not compute (vertex, pixel): counted, not built by this verb.
    pub graphics_objects: u32,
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

/// The compute programs of an image whose pointer slots are `slots` (slot address, the value its relocation writes), and the
/// counts of what did not resolve. The image is the loaded executable: segments at their virtual addresses, relocations applied.
///
/// Every shader object the image holds is found by its own header (not only those a slot names). An object a slot pairs with a
/// code address (the next slot) is an anchor. The game also keeps its built-in shaders as a packed table: the objects follow one
/// another in memory, their codes follow one another in a code area, each at the next `CODE_ALIGN` after the previous code's end,
/// and only some objects have a slot of their own. A run of objects that follow each other is therefore read as one table only
/// where the data itself shows the layout: the first object of the run must be an anchor, and every later anchor of the run must
/// sit exactly where the layout puts it. An anchor that does not leaves the objects since the previous anchor unresolved, and the
/// run starts again at that anchor. Objects after the run's last anchor have no anchor to check them, so they are taken only
/// when the run had a later anchor check at all and no anchor of it failed. Anything else is `eboot_object_unresolved`.
pub(super) fn find_programs(image: &[u8], slots: &BTreeMap<u64, u64>) -> EbootSet {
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
    // The codes the slots pair with each object.
    let mut anchors: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (&slot, &value) in slots {
        if objects.contains_key(&value) {
            if let Some(&code_at) = slots.get(&(slot + 8)) {
                let list = anchors.entry(value).or_default();
                if !list.contains(&code_at) {
                    list.push(code_at);
                }
            }
        }
    }
    // The objects that follow each other, in order.
    let addrs: Vec<u64> = objects.keys().copied().collect();
    let mut resolved: BTreeMap<u64, u64> = BTreeMap::new();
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
                        resolved.insert(o, c);
                    }
                    resolved.insert(obj, want);
                    want
                }
                (Some(_), [one]) => {
                    failed = true;
                    pending.clear();
                    resolved.insert(obj, *one);
                    *one
                }
                (None, [one]) => {
                    resolved.insert(obj, *one);
                    *one
                }
                (_, [_, _, ..]) => {
                    // An object two slots pair with different codes: the layout cannot say which; the run starts again after it.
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
                resolved.insert(o, c);
            }
        }
    }
    for (&obj, &(header, code_size, stage)) in &objects {
        let kind = match stage {
            0 => BUNDLE_COMPUTE,
            1 => BUNDLE_PIXEL,
            2 => BUNDLE_VERTEX,
            _ => {
                set.graphics_objects += 1;
                continue;
            }
        };
        if stage != 0 {
            set.graphics_objects += 1;
        }
        let Some(&code_at) = resolved.get(&obj) else {
            set.unresolved += u32::from(stage == 0);
            continue;
        };
        let object = usize::try_from(obj).ok().and_then(|a| image.get(a..a.checked_add(header as usize)?));
        let code = usize::try_from(code_at).ok().and_then(|a| image.get(a..a.checked_add(code_size as usize)?));
        let (Some(object), Some(code)) = (object, code) else {
            set.unresolved += u32::from(stage == 0);
            continue;
        };
        let program = EbootProgram { object_at: obj, code_at, raw: RawStage { kind, code: code.to_vec(), object: object.to_vec() } };
        if stage == 0 { set.programs.push(program) } else { set.graphics.push(program) }
    }
    set.programs.sort_by_key(|p| p.object_at);
    set
}

/// The image of the executable and the pointer slots its `RELATIVE` relocations fill, or why not.
fn load_image(bytes: Vec<u8>) -> Result<(Vec<u8>, BTreeMap<u64, u64>), String> {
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
    Ok((image, slots))
}

/// The built-in compute programs of the game folder's executable (`<game>/eboot.bin`).
pub(super) fn read(game: &Path) -> EbootSet {
    let path = game.join("eboot.bin");
    let Ok(bytes) = std::fs::read(&path) else { return EbootSet { unread: Some("eboot_missing"), ..Default::default() } };
    match load_image(bytes) {
        Ok((image, slots)) => find_programs(&image, &slots),
        Err(_) => EbootSet { unread: Some("eboot_unreadable"), ..Default::default() },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::compute::{REG_PGM_LO, REG_NUM_THREAD_X, REG_RSRC2};

    /// A compute object as the files lay it out: 0x60 prefix, the SH pairs after it.
    fn object(code_bytes: u32, rsrc2: u32) -> Vec<u8> {
        let pairs = [(REG_PGM_LO, 0u32), (REG_PGM_LO + 1, 0), (REG_NUM_THREAD_X, 64), (REG_NUM_THREAD_X + 1, 1), (REG_NUM_THREAD_X + 2, 1), (REG_RSRC2, rsrc2)];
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
        let set = find_programs(&image, &slots);
        assert_eq!((set.programs.len(), set.unresolved, set.graphics_objects), (1, 1, 0));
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
        let set = find_programs(&image, &slots);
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
        find_programs(&image, &slots)
    }

    #[test]
    fn a_packed_table_takes_the_codes_the_layout_gives_where_every_anchor_agrees() {
        // Object 0 at 0x2000 ends 0x2004, so object 1 sits at 0x2100 (it ends 0x2208) and object 2 at 0x2300: the anchor on 2 agrees.
        let set = packed(&[(0, 0x2000), (2, 0x2300)]);
        let at: Vec<(u64, u64)> = set.programs.iter().map(|p| (p.object_at, p.code_at)).collect();
        assert_eq!((set.unresolved, at), (0, vec![(0x1000, 0x2000), (0x1090, 0x2100), (0x1120, 0x2300), (0x11b0, 0x2400)]));
    }

    #[test]
    fn an_anchor_the_layout_does_not_reach_leaves_the_objects_since_the_last_anchor_and_after_the_run_open() {
        let set = packed(&[(0, 0x2000), (2, 0x2400)]);
        let at: Vec<u64> = set.programs.iter().map(|p| p.object_at).collect();
        assert_eq!((set.unresolved, at), (2, vec![0x1000, 0x1120]));
        // With no second anchor nothing checks the layout: the unpaired objects stay named.
        let set = packed(&[(0, 0x2000)]);
        assert_eq!((set.unresolved, set.programs.len()), (3, 1));
        // An unpaired first object has no code to start from.
        let set = packed(&[(1, 0x2100)]);
        assert_eq!((set.unresolved, set.programs.len()), (3, 1));
    }

    #[test]
    fn a_missing_executable_is_named_and_reads_nothing() {
        let set = read(Path::new("no-such-game-folder-for-the-test"));
        assert_eq!((set.unread, set.programs.len()), (Some("eboot_missing"), 0));
    }
}
