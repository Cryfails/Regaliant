//! Which kinds of store a stage's program makes: the record the offline tool saves with each stage.
//!
//! It reads only rdna's public decoder (`decode_program`, `Inst::name`, `Inst::ds_gds`,
//! `Inst::flat_saddr`, `Inst::simm16`) and never changes a file under `crates/rdna`, so
//! `rdna::SOURCE_HASH`, the captures and the translator cache stay as they are. The words it
//! decodes are the words the translator decoded (`Sources::check`), so the record describes the
//! game's program: a superset of what our SPIR-V does (it drops FLAT, SCRATCH, VGPR-address
//! global and SMEM stores).
//!
//! The rule is strict: the safe answer only when proven. A name the classifier does not know, an
//! encoding it does not understand and every way a wave can leave the decoded instruction list
//! (an indirect jump, a call, a trap, a return from exception, a branch to anything that is not
//! a decoded instruction, running off the end) set `UNKNOWN`, which counts as an address store.

use rdna::{Enc, Inst};

/// MUBUF `buffer_store_*` and `buffer_atomic_*`, MTBUF `tbuffer_store_*`: through a V# binding.
pub(in crate::gpu::native_pass) const BUFFER_STORE: u32 = 1 << 0;
/// MIMG `image_store*` and `image_atomic_*`: through a T# binding.
pub(in crate::gpu::native_pass) const IMAGE_STORE: u32 = 1 << 1;
/// GLOBAL store or atomic with an SGPR base (`saddr` is not off).
pub(in crate::gpu::native_pass) const GLOBAL_SADDR: u32 = 1 << 2;
/// GLOBAL store or atomic with a VGPR address (`saddr` is off).
pub(in crate::gpu::native_pass) const GLOBAL_VADDR: u32 = 1 << 3;
/// FLAT store or atomic.
pub(in crate::gpu::native_pass) const FLAT: u32 = 1 << 4;
/// SCRATCH store.
pub(in crate::gpu::native_pass) const SCRATCH: u32 = 1 << 5;
/// SMEM `s_store_dword*` and `s_atomic_*` (a 64-bit SGPR address).
pub(in crate::gpu::native_pass) const SMEM_ADDRESS: u32 = 1 << 6;
/// SMEM `s_scratch_store_dword*`.
pub(in crate::gpu::native_pass) const SMEM_SCRATCH: u32 = 1 << 7;
/// SMEM `s_buffer_store_dword*` and `s_buffer_atomic_*`.
pub(in crate::gpu::native_pass) const SMEM_BUFFER: u32 = 1 << 8;
/// Any DS that reaches the global data share (the gds bit, `ds_gws_*`, `ds_ordered_count`).
pub(in crate::gpu::native_pass) const GDS: u32 = 1 << 9;
/// Anything not proven: an unknown name, or a way out of the decoded list.
pub(in crate::gpu::native_pass) const UNKNOWN: u32 = 1 << 10;
/// Information: an LDS write or atomic (on-chip, not memory).
pub(in crate::gpu::native_pass) const LDS: u32 = 1 << 16;
/// Information: an export (render target, position or parameter; not memory).
pub(in crate::gpu::native_pass) const EXPORT: u32 = 1 << 17;
/// Information: an atomic of any segment. Its segment bit decides.
pub(in crate::gpu::native_pass) const ATOMIC: u32 = 1 << 18;

/// Every bit a record may carry.
pub(in crate::gpu::native_pass) const KNOWN: u32 = (1 << 11) - 1 | LDS | EXPORT | ATOMIC;
/// The stores that go through no binding whose written bit is set.
pub(in crate::gpu::native_pass) const UNBOUND: u32 = (1 << 11) - 1 & !(BUFFER_STORE | IMAGE_STORE);

/// The classifier's version, saved in each Stores row. A row of another version is unknown.
pub(in crate::gpu::native_pass) const VERSION: u32 = 1;

/// The error of a program the decoder refuses.
pub(super) const UNDECODED: &str = "recipe_store_kinds_undecoded";

/// What a stage's program stores to, as a bit set of the constants above.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct StoreKinds(pub u32);

impl StoreKinds {
    /// Every store the program makes goes through a binding whose written bit is set: no
    /// address store, no SMEM or GDS store, nothing unknown. False for any bit this version
    /// does not name.
    pub fn no_address_stores(self) -> bool {
        self.0 & !KNOWN == 0 && self.0 & UNBOUND == 0
    }

    /// The program stores to memory or the GDS in some way, or may.
    pub fn any_store(self) -> bool {
        self.0 & !KNOWN != 0 || self.0 & ((1 << 11) - 1) != 0
    }
}

/// Classify a decoded program, the list `rdna::decode_program` makes.
pub(super) fn classify(insts: &[Inst]) -> StoreKinds {
    let mut pcs: Vec<u32> = insts.iter().map(|inst| inst.pc).collect();
    pcs.sort_unstable();
    let mut kinds = insts.iter().fold(0, |kinds, inst| kinds | inst_kinds(inst, &pcs));
    // A wave that runs off the last decoded instruction continues in code the record never saw.
    if !insts.last().is_some_and(ends_the_wave) {
        kinds |= UNKNOWN;
    }
    StoreKinds(kinds)
}

/// Decode `code` as the translator does and classify it. Returns the kinds and the number of
/// instructions scanned.
pub(super) fn scan(code: &[u32]) -> Result<(StoreKinds, u32), &'static str> {
    let insts = rdna::decode_program(code).map_err(|_| UNDECODED)?;
    Ok((classify(&insts), insts.len() as u32))
}

/// An instruction after which no later instruction runs: it ends the wave or always jumps.
fn ends_the_wave(inst: &Inst) -> bool {
    inst.enc == Enc::Sopp
        && matches!(inst.name(), Some("s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_branch"))
}

fn is_branch(name: &str) -> bool {
    // The prefixes `decode_program` itself reads a branch by.
    name.starts_with("s_branch") || name.starts_with("s_cbranch")
}

/// A store form: no store, a store, or an atomic (which stores).
#[derive(Clone, Copy)]
enum Form {
    Other,
    Store,
    Atomic,
}

/// The form of a memory instruction by name: each segment lists its load, store and atomic
/// prefixes and the exact or prefix names that touch no data. None: a name not in any list.
fn form(name: &str, loads: &[&str], stores: &[&str], atomics: &[&str], other: &[&str]) -> Option<Form> {
    let any = |list: &[&str]| list.iter().any(|prefix| name.starts_with(prefix));
    if any(stores) {
        Some(Form::Store)
    } else if any(atomics) {
        Some(Form::Atomic)
    } else if any(loads) || any(other) {
        Some(Form::Other)
    } else {
        None
    }
}

/// A segment's bit for a form, and ATOMIC for an atomic. An unknown name is UNKNOWN.
fn segment(form: Option<Form>, bit: u32) -> u32 {
    match form {
        Some(Form::Other) => 0,
        Some(Form::Store) => bit,
        Some(Form::Atomic) => bit | ATOMIC,
        None => UNKNOWN,
    }
}

/// The names a DS instruction reads or permutes with: no write of any kind.
const DS_NO_WRITE: &[&str] = &["ds_read", "ds_swizzle_b32", "ds_permute_b32", "ds_bpermute_b32", "ds_nop"];
/// The DS writes that are not read-modify-write.
const DS_WRITE: &[&str] = &["ds_write", "ds_append", "ds_consume"];
/// The DS read-modify-write families (atomics, with or without return).
const DS_ATOMIC: &[&str] = &[
    "ds_add", "ds_sub", "ds_rsub", "ds_inc", "ds_dec", "ds_min", "ds_max", "ds_and", "ds_or", "ds_xor",
    "ds_mskor", "ds_cmpst", "ds_wrxchg", "ds_wrap", "ds_condxchg",
];

fn inst_kinds(inst: &Inst, pcs: &[u32]) -> u32 {
    let Some(name) = inst.name() else { return UNKNOWN };
    let starts = |list: &[&str]| list.iter().any(|prefix| name.starts_with(prefix));
    match inst.enc {
        Enc::Exp => EXPORT,
        Enc::Mubuf => segment(form(name, &["buffer_load_"], &["buffer_store_"], &["buffer_atomic_"],
            &["buffer_gl0_inv", "buffer_gl1_inv"]), BUFFER_STORE),
        Enc::Mtbuf => segment(form(name, &["tbuffer_load_"], &["tbuffer_store_"], &[], &[]), BUFFER_STORE),
        Enc::Mimg => segment(form(name, &["image_load", "image_sample", "image_gather4", "image_get_", "image_msaa_load", "image_bvh"],
            &["image_store"], &["image_atomic_"], &[]), IMAGE_STORE),
        Enc::Flat => segment(form(name, &["flat_load_"], &["flat_store_"], &["flat_atomic_"], &[]), FLAT),
        Enc::Global => segment(form(name, &["global_load_"], &["global_store_"],&["global_atomic_"], &[]),
            // `saddr` 125 is `off`: the address is in a VGPR pair.
            if inst.flat_saddr() == rdna::OP_NULL { GLOBAL_VADDR } else { GLOBAL_SADDR }),
        Enc::Scratch => segment(form(name, &["scratch_load_"], &["scratch_store_"], &["scratch_atomic_"], &[]), SCRATCH),
        Enc::Smem => {
            if starts(&["s_scratch_store_"]) {
                SMEM_SCRATCH
            } else if starts(&["s_buffer_store_"]) {
                SMEM_BUFFER
            } else if starts(&["s_buffer_atomic_"]) {
                SMEM_BUFFER | ATOMIC
            } else if starts(&["s_store_"]) {
                SMEM_ADDRESS
            } else if starts(&["s_atomic_"]) {
                SMEM_ADDRESS | ATOMIC
            } else if starts(&["s_load_", "s_scratch_load_", "s_buffer_load_", "s_gl1_inv", "s_dcache_", "s_atc_probe",
                "s_memtime", "s_memrealtime", "s_get_waveid_in_workgroup"])
            {
                0
            } else {
                UNKNOWN
            }
        }
        Enc::Ds => {
            let atomic = starts(DS_ATOMIC);
            let write = atomic || starts(DS_WRITE);
            let gds = inst.ds_gds() || name.starts_with("ds_gws_") || name == "ds_ordered_count";
            if !write && !gds && !starts(DS_NO_WRITE) {
                return UNKNOWN;
            }
            let mut kinds = 0;
            if gds {
                kinds |= GDS;
            } else if write {
                kinds |= LDS;
            }
            if atomic { kinds | ATOMIC } else { kinds }
        }
        // No memory address operand: a known name is no store, but it may leave the list.
        Enc::Sop1 if matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64") => UNKNOWN,
        Enc::Sopk if matches!(name, "s_call_b64" | "s_subvector_loop_begin" | "s_subvector_loop_end") => UNKNOWN,
        Enc::Sopp if name == "s_trap" => UNKNOWN,
        Enc::Sopp if is_branch(name) => {
            // The target must be an instruction of the list: both the decoder and the analysis
            // skip a target that is not, without a word.
            let target = i64::from(inst.pc) + 4 + 4 * i64::from(inst.simm16() as i16);
            match u32::try_from(target) {
                Ok(target) if pcs.binary_search(&target).is_ok() => 0,
                _ => UNKNOWN,
            }
        }
        Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk | Enc::Sopp
        | Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p | Enc::Vintrp => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::{tables, Ext};

    const END: u32 = 0xbf810000;

    fn inst(enc: Enc, op: u16, pc: u32) -> Inst {
        Inst { enc, op, pc, len: 1, w0: 0, w1: 0, lit: None, ext: Ext::None, nsa: [0; 12] }
    }

    /// The kinds of one instruction alone (no list around it, so no branch target).
    fn alone(inst: &Inst) -> u32 {
        inst_kinds(inst, &[inst.pc])
    }

    fn table(enc: Enc) -> tables::Table {
        match enc {
            Enc::Sop2 => tables::SOP2,
            Enc::Sopk => tables::SOPK,
            Enc::Sop1 => tables::SOP1,
            Enc::Sopc => tables::SOPC,
            Enc::Sopp => tables::SOPP,
            Enc::Smem => tables::SMEM,
            Enc::Vop2 => tables::VOP2,
            Enc::Vop1 => tables::VOP1,
            Enc::Vopc => tables::VOPC,
            Enc::Vop3 => tables::VOP3,
            Enc::Vop3p => tables::VOP3P,
            Enc::Vintrp => tables::VINTRP,
            Enc::Ds => tables::DS,
            Enc::Mubuf => tables::MUBUF,
            Enc::Mtbuf => tables::MTBUF,
            Enc::Mimg => tables::MIMG,
            Enc::Exp => &[],
            Enc::Flat => tables::FLAT,
            Enc::Global => tables::GLOBAL,
            Enc::Scratch => tables::SCRATCH,
        }
    }

    /// An instruction of `enc` with the table's opcode, and its name.
    fn named(enc: Enc, op: u16) -> (Inst, &'static str) {
        let i = inst(enc, op, 0);
        let name = i.name().unwrap_or_else(|| panic!("{enc:?} {op:#x} has no name"));
        (i, name)
    }

    #[test]
    fn every_memory_name_lands_in_its_expected_bucket() {
        // (encoding, segment bit) of the segments with one bit; the expected bucket is stated
        // here from the names themselves, independently of `inst_kinds`.
        let simple = [
            (Enc::Mubuf, BUFFER_STORE, "buffer_"),
            (Enc::Mtbuf, BUFFER_STORE, "tbuffer_"),
            (Enc::Mimg, IMAGE_STORE, "image_"),
            (Enc::Flat, FLAT, "flat_"),
            (Enc::Scratch, SCRATCH, "scratch_"),
        ];
        for (enc, bit, prefix) in simple {
            let mut stores = 0;
            for &(op, _) in table(enc) {
                let (i, name) = named(enc, op);
                assert!(name.starts_with(prefix), "{name}");
                let kinds = alone(&i);
                assert_eq!(kinds & UNKNOWN, 0, "{name} is unknown");
                let store = name.contains("_store") || name.contains("_atomic");
                let atomic = name.contains("_atomic");
                assert_eq!(kinds, if store { bit | if atomic { ATOMIC } else { 0 } } else { 0 }, "{name}");
                stores += usize::from(store);
            }
            assert!(stores >= 8, "{enc:?}: the table has stores");
        }
        // GLOBAL by saddr: off (125) is a VGPR address.
        for (saddr, bit) in [(125u32, GLOBAL_VADDR), (2, GLOBAL_SADDR), (0, GLOBAL_SADDR), (124, GLOBAL_SADDR)] {
            for &(op, _) in tables::GLOBAL {
                let (mut i, name) = named(Enc::Global, op);
                i.w1 = saddr << 16;
                assert_eq!(i.flat_saddr(), saddr as u16);
                let store = name.contains("_store") || name.contains("_atomic");
                let atomic = name.contains("_atomic");
                assert_eq!(alone(&i), if store { bit | if atomic { ATOMIC } else { 0 } } else { 0 }, "{name} saddr {saddr}");
            }
        }
        // SMEM: three store buckets.
        for &(op, _) in tables::SMEM {
            let (i, name) = named(Enc::Smem, op);
            let expected = match name {
                n if n.starts_with("s_scratch_store_") => SMEM_SCRATCH,
                n if n.starts_with("s_buffer_store_") => SMEM_BUFFER,
                n if n.starts_with("s_buffer_atomic_") => SMEM_BUFFER | ATOMIC,
                n if n.starts_with("s_store_") => SMEM_ADDRESS,
                n if n.starts_with("s_atomic_") => SMEM_ADDRESS | ATOMIC,
                _ => 0,
            };
            assert_eq!(alone(&i), expected, "{name}");
            assert!(expected != 0 || name.contains("load") || name.starts_with("s_dcache_") || name.contains("inv")
                || name.starts_with("s_atc_probe") || name.starts_with("s_mem") || name == "s_get_waveid_in_workgroup", "{name}");
        }
        // The memory-bit part of the draft's table: every store bucket is reachable.
        let mut seen = 0;
        for enc in [Enc::Mubuf, Enc::Mtbuf, Enc::Mimg, Enc::Flat, Enc::Scratch, Enc::Smem] {
            for &(op, _) in table(enc) {
                seen |= alone(&inst(enc, op, 0));
            }
        }
        assert_eq!(seen & (BUFFER_STORE | IMAGE_STORE | FLAT | SCRATCH | SMEM_ADDRESS | SMEM_SCRATCH | SMEM_BUFFER),
            BUFFER_STORE | IMAGE_STORE | FLAT | SCRATCH | SMEM_ADDRESS | SMEM_SCRATCH | SMEM_BUFFER);
    }

    #[test]
    fn every_ds_name_is_lds_or_gds_never_unknown() {
        for &(op, _) in tables::DS {
            let (mut i, name) = named(Enc::Ds, op);
            let kinds = alone(&i);
            assert_eq!(kinds & UNKNOWN, 0, "{name}");
            let gws = name.starts_with("ds_gws_") || name == "ds_ordered_count";
            assert_eq!(kinds & GDS != 0, gws, "{name} without the gds bit");
            let write = !(name.starts_with("ds_read") || gws
                || matches!(name, "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32" | "ds_nop"));
            assert_eq!(kinds & LDS != 0, write && !gws, "{name}");
            assert_eq!(StoreKinds(kinds).no_address_stores(), !gws, "{name}");
            // The gds bit (w0 bit 17) moves any DS into GDS and out of the on-chip LDS.
            i.w0 = 1 << 17;
            assert!(i.ds_gds());
            let with_gds = alone(&i);
            assert_eq!(with_gds & (GDS | LDS), GDS, "{name} with the gds bit");
            assert!(!StoreKinds(with_gds).no_address_stores(), "{name} with the gds bit");
        }
    }

    #[test]
    fn exports_and_lds_are_information_only() {
        let export = inst(Enc::Exp, 0, 0);
        assert_eq!(alone(&export), EXPORT);
        assert!(StoreKinds(EXPORT).no_address_stores() && !StoreKinds(EXPORT).any_store());
        let (write, _) = named(Enc::Ds, tables::DS.iter().find(|(_, n)| *n == "ds_write_b32").unwrap().0);
        assert_eq!(alone(&write), LDS);
        assert!(StoreKinds(LDS | EXPORT | ATOMIC).no_address_stores());
        assert!(!StoreKinds(LDS | EXPORT | ATOMIC).any_store());
        // A bit this version does not name is never safe.
        assert!(!StoreKinds(1 << 20).no_address_stores());
        assert!(StoreKinds(1 << 20).any_store());
    }

    #[test]
    fn a_none_name_is_unknown_in_every_encoding_and_never_safe() {
        for enc in [Enc::Sop2, Enc::Sopk, Enc::Sop1, Enc::Sopc, Enc::Sopp, Enc::Smem, Enc::Vop2, Enc::Vop1, Enc::Vopc,
            Enc::Vop3, Enc::Vop3p, Enc::Vintrp, Enc::Ds, Enc::Mubuf, Enc::Mtbuf, Enc::Mimg, Enc::Flat, Enc::Global, Enc::Scratch]
        {
            let op = (0..1024u16).find(|&op| inst(enc, op, 0).name().is_none())
                .unwrap_or_else(|| panic!("{enc:?} has no unnamed opcode"));
            let i = inst(enc, op, 0);
            assert_eq!(alone(&i), UNKNOWN, "{enc:?} {op:#x}");
            assert!(!StoreKinds(alone(&i)).no_address_stores());
            assert!(StoreKinds(alone(&i)).any_store());
        }
        // EXP has a name for every opcode.
        assert!((0..1024u16).all(|op| inst(Enc::Exp, op, 0).name().is_some()));
    }

    #[test]
    fn non_memory_names_are_no_store_except_the_ways_out_of_the_list() {
        let escapes = ["s_setpc_b64", "s_swappc_b64", "s_rfe_b64", "s_call_b64", "s_trap",
            "s_subvector_loop_begin", "s_subvector_loop_end"];
        let mut escaped = Vec::new();
        for enc in [Enc::Sop2, Enc::Sopk, Enc::Sop1, Enc::Sopc, Enc::Sopp, Enc::Vop2, Enc::Vop1, Enc::Vopc, Enc::Vop3, Enc::Vop3p, Enc::Vintrp] {
            let ops: Vec<u16> = if enc == Enc::Vop3 { (0..1024).collect() } else { table(enc).iter().map(|e| e.0).collect() };
            for op in ops {
                let i = inst(enc, op, 8);
                let Some(name) = i.name() else { continue };
                // A branch inside the list (to itself, a decoded pc) is clean.
                let kinds = inst_kinds(&i, &[8]);
                let simm_zero = is_branch(name) && enc == Enc::Sopp;
                let expected = if escapes.contains(&name) {
                    escaped.push(name);
                    UNKNOWN
                } else if simm_zero {
                    // simm16 0 targets pc + 4, which is not in `[8]`.
                    UNKNOWN
                } else {
                    0
                };
                assert_eq!(kinds, expected, "{enc:?} {name}");
                if simm_zero {
                    assert_eq!(inst_kinds(&i, &[8, 12]), 0, "{name} to a decoded pc");
                }
            }
        }
        escaped.sort_unstable();
        let mut want = escapes.to_vec();
        want.sort_unstable();
        assert_eq!(escaped, want, "every escape is in a table the decoder names");
    }

    // Real words. s_endpgm, s_nop, s_branch (simm16), s_cbranch_scc0 (simm16).
    const NOP: u32 = 0xbf800000;
    fn branch(simm: i16) -> u32 { 0xbf820000 | u32::from(simm as u16) }
    fn cbranch(simm: i16) -> u32 { 0xbf840000 | u32::from(simm as u16) }
    /// FLAT, SCRATCH and GLOBAL words: segment 0, 1 and 2, opcode, saddr. Two dwords.
    fn flat(segment: u32, name: &str, saddr: u32) -> [u32; 2] {
        let table = match segment { 0 => tables::FLAT, 1 => tables::SCRATCH, _ => tables::GLOBAL };
        let op = table.iter().find(|(_, n)| *n == name).unwrap_or_else(|| panic!("no {name}")).0 as u32;
        [0x37 << 26 | segment << 14 | op << 18, saddr << 16 | 1 << 8]
    }
    fn smem(name: &str) -> [u32; 2] {
        let op = tables::SMEM.iter().find(|(_, n)| *n == name).unwrap_or_else(|| panic!("no {name}")).0 as u32;
        [0x3d << 26 | op << 18, 0]
    }

    fn kinds_of(code: &[u32]) -> StoreKinds {
        scan(code).unwrap().0
    }

    fn names_of(code: &[u32]) -> Vec<&'static str> {
        rdna::decode_program(code).unwrap().iter().map(|i| i.name().unwrap_or("?")).collect()
    }

    #[test]
    fn real_words_decode_to_the_expected_buckets() {
        let program = |words: &[u32]| {
            let mut code = words.to_vec();
            code.push(END);
            code
        };
        let cases: [(&str, [u32; 2], u32); 8] = [
            ("global_store_dword", flat(2, "global_store_dword", 125), GLOBAL_VADDR),
            ("global_store_dword", flat(2, "global_store_dword", 2), GLOBAL_SADDR),
            ("global_load_dword", flat(2, "global_load_dword", 125), 0),
            ("flat_store_dword", flat(0, "flat_store_dword", 0), FLAT),
            ("scratch_store_dword", flat(1, "scratch_store_dword", 0), SCRATCH),
            ("s_store_dword", smem("s_store_dword"), SMEM_ADDRESS),
            ("s_scratch_store_dword", smem("s_scratch_store_dword"), SMEM_SCRATCH),
            ("s_buffer_store_dword", smem("s_buffer_store_dword"), SMEM_BUFFER),
        ];
        for (name, words, bit) in cases {
            let code = program(&words);
            assert_eq!(names_of(&code), [name, "s_endpgm"]);
            let (kinds, count) = scan(&code).unwrap();
            assert_eq!((kinds, count), (StoreKinds(bit), 2), "{name}");
            assert_eq!(kinds.no_address_stores(), bit == 0, "{name}");
        }
        // Atomics, with and without glc (w0 bit 16), set the same segment bit and ATOMIC.
        for glc in [0, 1 << 16] {
            for (segment, name, saddr, bit) in [
                (0, "flat_atomic_add", 0, FLAT), (2, "global_atomic_add", 2, GLOBAL_SADDR), (2, "global_atomic_add", 125, GLOBAL_VADDR),
            ] {
                let mut words = flat(segment, name, saddr);
                words[0] |= glc;
                let code = program(&words);
                assert_eq!(names_of(&code), [name, "s_endpgm"]);
                assert_eq!(kinds_of(&code), StoreKinds(bit | ATOMIC), "{name} glc {glc:#x}");
            }
            let mut words = smem("s_atomic_add");
            words[0] |= glc;
            assert_eq!(kinds_of(&program(&words)), StoreKinds(SMEM_ADDRESS | ATOMIC));
        }
    }

    #[test]
    fn a_read_only_program_with_lds_and_exports_is_safe() {
        // ds_write_b32 v0, v1, then exp, then the end. Words from the decoder's own fields.
        let ds_write = tables::DS.iter().find(|(_, n)| *n == "ds_write_b32").unwrap().0 as u32;
        let code = [0x36 << 26 | ds_write << 18, 1 << 8, 0x3e << 26 | 1, 0, END];
        assert_eq!(names_of(&code), ["ds_write_b32", "exp", "s_endpgm"]);
        let (kinds, count) = scan(&code).unwrap();
        assert_eq!((kinds, count), (StoreKinds(LDS | EXPORT), 3));
        assert!(kinds.no_address_stores() && !kinds.any_store());
        // The same DS with the gds bit is GDS: not safe.
        let gds = [code[0] | 1 << 17, code[1], code[2], code[3], END];
        assert_eq!(kinds_of(&gds), StoreKinds(GDS | EXPORT));
        assert!(!kinds_of(&gds).no_address_stores());
        // Only the end: no stores at all.
        assert_eq!(scan(&[END]).unwrap(), (StoreKinds(0), 1));
    }

    #[test]
    fn undecodable_code_has_no_record() {
        assert_eq!(scan(&[0xffff_ffff]), Err(UNDECODED));
        assert_eq!(scan(&[NOP, 0xffff_ffff, END]), Err(UNDECODED));
        // A FLAT instruction cut off after its first dword.
        assert_eq!(scan(&[0x37 << 26]), Err(UNDECODED));
        assert_eq!(scan(&[NOP, 0x37 << 26]), Err(UNDECODED));
    }

    fn assert_unknown(code: &[u32], why: &str) {
        let kinds = kinds_of(code);
        assert_eq!(kinds, StoreKinds(UNKNOWN), "{why}");
        assert!(!kinds.no_address_stores(), "{why}");
        assert!(kinds.any_store(), "{why}");
    }

    #[test]
    fn s_call_b64_is_unknown() {
        let code = [0xbb000000, END];
        assert_eq!(names_of(&code), ["s_call_b64", "s_endpgm"]);
        assert_unknown(&code, "a call enters code outside the list");
    }

    #[test]
    fn s_setpc_b64_is_unknown() {
        let code = [0xbe802000, END];
        assert_eq!(names_of(&code), ["s_setpc_b64", "s_endpgm"]);
        assert_unknown(&code, "an indirect jump");
    }

    #[test]
    fn s_swappc_b64_is_unknown() {
        let code = [0xbe802100, END];
        assert_eq!(names_of(&code), ["s_swappc_b64", "s_endpgm"]);
        assert_unknown(&code, "an indirect call");
    }

    #[test]
    fn s_rfe_b64_is_unknown() {
        let code = [0xbe802200, END];
        assert_eq!(names_of(&code), ["s_rfe_b64", "s_endpgm"]);
        assert_unknown(&code, "a return from exception");
    }

    #[test]
    fn s_trap_is_unknown() {
        let code = [0xbf920000, END];
        assert_eq!(names_of(&code), ["s_trap", "s_endpgm"]);
        assert_unknown(&code, "a trap enters the trap handler");
    }

    #[test]
    fn subvector_loops_are_unknown() {
        for word in [0xbd800000, 0xbe000000] {
            let code = [word, END];
            assert!(["s_subvector_loop_begin", "s_subvector_loop_end"].contains(&names_of(&code)[0]), "{:?}", names_of(&code));
            assert_unknown(&code, "a loop branch the decoder does not follow");
        }
    }

    #[test]
    fn a_branch_to_anything_but_a_decoded_pc_is_unknown() {
        // To the end instruction (pc 8): fine, for the unconditional and the conditional form.
        assert_eq!(kinds_of(&[branch(1), NOP, END]), StoreKinds(0));
        assert_eq!(kinds_of(&[cbranch(1), NOP, END]), StoreKinds(0));
        // A loop to itself, and backwards to the start.
        assert_eq!(kinds_of(&[NOP, cbranch(-2), END]), StoreKinds(0));
        // Past the end of the code (pc 16 of 12 bytes), and far past it.
        assert_unknown(&[branch(2), NOP, END], "one instruction past the end");
        assert_unknown(&[cbranch(100), END], "far past the end");
        // Before the start.
        assert_unknown(&[cbranch(-3), END], "before the first instruction");
        assert_unknown(&[NOP, cbranch(i16::MIN), END], "far before the start");
        // Into the middle of a two-dword instruction (the FLAT's second dword is pc 8).
        let [w0, w1] = flat(0, "flat_load_dword", 0);
        assert_unknown(&[cbranch(1), w0, w1, END], "into the second dword of an instruction");
        // To the first dword of the two-dword instruction is fine.
        assert_eq!(kinds_of(&[cbranch(0), w0, w1, END]), StoreKinds(0));
    }

    #[test]
    fn running_off_the_end_of_the_list_is_unknown() {
        // No s_endpgm, no jump: the wave continues in code the record never saw.
        assert_unknown(&[NOP], "a program with no end");
        assert_unknown(&[NOP, cbranch(-2)], "a conditional branch can fall through");
        // An unconditional jump back ends the list.
        assert_eq!(kinds_of(&[NOP, branch(-2)]), StoreKinds(0));
        // No instructions at all.
        assert_eq!(classify(&[]), StoreKinds(UNKNOWN));
        // An end in the middle and a store after it: the list's last instruction decides.
        assert_eq!(kinds_of(&[END, NOP, END]), StoreKinds(0));
    }

    #[test]
    fn an_escape_next_to_a_store_keeps_both_bits() {
        let [w0, w1] = flat(0, "flat_store_dword", 0);
        assert_eq!(kinds_of(&[w0, w1, 0xbe802000, END]), StoreKinds(FLAT | UNKNOWN));
    }
}
