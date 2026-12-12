//! The shader program registers of a stage (SPI_SHADER_PGM_RSRC1 and RSRC2 of the pixel and NGG stages) as the translation reads them: the stage's EXCP_EN
//! (`FloatMode::excp_en`, read back by `s_getreg_b32` of MODE) and SHARED_VGPR_CNT (`vgprs::Allocation::shared`). Each value is tested, and the values the
//! earlier forms had (no EXCP_EN, no shared VGPRs) must change nothing: not the hash, not the words, not the module.

use super::floatmode::{getreg_mode, FloatMode, HwReg, EXCP_EN_MASK, HWREG_MODE};
use super::tests::cs_spec;
use super::*;
use crate::tables::{Table, SOP1, VOP1};
use crate::vgprs::Allocation;
use std::hash::{Hash, Hasher};

fn hash_of<T: Hash>(t: &T) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    t.hash(&mut h);
    h.finish()
}

fn op(t: Table, n: &str) -> u32 {
    t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap_or_else(|| panic!("{n}")).0 as u32
}

const END: u32 = 0xBF81_0000;

/// `v_mov_b32 v<dst>, v1`.
fn mov(dst: u32) -> Vec<u32> {
    vec![(0x3F << 25) | (dst << 17) | (op(VOP1, "v_mov_b32") << 9) | 257, END]
}

const GAME: FloatMode = FloatMode { mode: 0xC0, dx10_clamp: true, ieee: false, fp16_ovfl: false, excp_en: 0 };

/// Must change nothing: a mode with no EXCP_EN hashes as the four-field mode did (a tuple of the four fields hashes each in order), writes the word it wrote
/// (FLOAT_MODE, DX10_CLAMP, IEEE and FP16_OVFL as bits 0 to 10), and an allocation with no shared VGPRs hashes as the two-field one did and writes the words it wrote.
#[test]
fn covspish_game_float_mode_and_allocation_hash_and_words_are_unchanged() {
    for (mode, clamp, ieee, ovfl) in [(0xC0u8, true, false, false), (0, false, false, false), (0xF3, true, true, true)] {
        let fm = FloatMode { mode, dx10_clamp: clamp, ieee, fp16_ovfl: ovfl, excp_en: 0 };
        assert_eq!(hash_of(&fm), hash_of(&(mode, clamp, ieee, ovfl)), "{fm:?}");
        assert_eq!(fm.word(), u32::from(mode) | u32::from(clamp) << 8 | u32::from(ieee) << 9 | u32::from(ovfl) << 10);
        assert_eq!(FloatMode::from_word(fm.word()), Some(fm));
    }
    assert_eq!(GAME.word(), 0x1C0);
    for (encoded, allocated) in [(24u32, 24u32), (20, 32), (4, 8), (512, 512)] {
        let a = Allocation { encoded, allocated, shared: 0 };
        assert_eq!(hash_of(&a), hash_of(&(encoded, allocated)));
    }
    // The spec of a game stage: its words and its hash carry no token of the new fields.
    let mut s = cs_spec([1, 1, 1]);
    s.float_mode = Some(GAME);
    s.vgprs = Some(Allocation::of_field(5, true));
    let words = s.to_words();
    assert!(words.contains(" m1c0") && words.contains(" g24.24"), "{words}");
    assert_eq!(Spec::from_words(&words), Some(s.clone()));
    let mut t = s.clone();
    t.float_mode = Some(GAME.with_excp(0));
    t.vgprs = Some(Allocation::of_field(5, true).with_shared(0));
    assert_eq!(hash_of(&t), hash_of(&s));
    assert_eq!(t.to_words(), words);
}

/// EXCP_EN, every one of its 512 values: carried in the mode word and read by `s_getreg_b32` of MODE[20:12] exactly (RDNA 2 ISA 3.5 Table 4, 5.8); a
/// value of a wider register word keeps its nine bits; each value is a different hash and a different word, and the other MODE bits do not move.
#[test]
fn covspish_excp_en_every_value_is_carried_and_read_by_getreg() {
    let field = HwReg { id: HWREG_MODE, offset: 12, size: 9 }.encode().unwrap();
    let whole = HwReg { id: HWREG_MODE, offset: 0, size: 32 }.encode().unwrap();
    let mut hashes = std::collections::HashSet::new();
    let mut words = std::collections::HashSet::new();
    for v in 0..=u32::from(EXCP_EN_MASK) {
        let fm = GAME.with_excp(v);
        assert_eq!(u32::from(fm.excp_en), v);
        assert_eq!(getreg_mode(fm, field), Ok(v), "EXCP_EN {v:#x}");
        // The whole register: FLOAT_MODE, DX10_CLAMP and EXCP_EN, and no other bit.
        assert_eq!(getreg_mode(fm, whole), Ok(0xC0 | 1 << 8 | v << 12), "EXCP_EN {v:#x}");
        assert_eq!(FloatMode::from_word(fm.word()), Some(fm));
        assert!(hashes.insert(hash_of(&fm)) && words.insert(fm.word()), "{v:#x}: a mode of its own");
        // The same value in the upper bits of an RSRC2 word is the nine bits only.
        assert_eq!(GAME.with_excp(v | 0xFFFF_FE00), fm);
        // Another field of the mode is not moved by it.
        assert_eq!((fm.mode, fm.dx10_clamp, fm.ieee, fm.fp16_ovfl), (0xC0, true, false, false));
        assert_eq!(fm.refusal(), None, "EXCP_EN is no refusal");
    }
    assert_eq!(FloatMode::from_word(1 << 20), None);
}

/// A module made under a nonzero EXCP_EN declares the same float controls as under none (Vulkan raises no float exception), and its marker carries the
/// mode, which the device-facing step reads back.
#[test]
fn covspish_excp_en_changes_the_marker_and_nothing_of_the_float_controls() {
    let code = crate::decode_program(&mov(3)).unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    let build = |excp: u32| {
        let mut s = cs_spec([1, 1, 1]);
        s.known_active = true;
        s.float_mode = Some(GAME.with_excp(excp));
        translate(&code, &plan, &s).unwrap().spirv
    };
    let (plain, with) = (build(0), build(0x1A5));
    assert_ne!(plain, with, "the marker differs");
    assert_eq!(super::floatmode::read_marker(&plain).map(|m| m.0), Some(GAME));
    assert_eq!(super::floatmode::read_marker(&with).map(|m| m.0), Some(GAME.with_excp(0x1A5)));
    // Everything but the marker's text is the same module: the same length less the text's words, and no new capability or execution mode.
    let strip = |m: &[u32]| {
        let module = rspirv::dr::load_words(m).unwrap();
        (module.capabilities.len(), module.extensions.len(), module.execution_modes.len(), module.functions.len(), module.types_global_values.len())
    };
    assert_eq!(strip(&plain), strip(&with));
}

/// SHARED_VGPR_CNT, every value: the allocation's field of the RSRC2 word [31:28]; a word of the earlier form has 0; the words carry it only when nonzero and
/// read it back; each value is a hash of its own.
#[test]
fn covspish_shared_vgprs_every_value_is_carried_in_the_allocation() {
    let base = Allocation::of_field(5, true);
    let mut hashes = std::collections::HashSet::new();
    for n in 0..16u32 {
        let a = base.with_shared(n << 28 | 0x0FFF_FFFF);
        assert_eq!(a.shared, n);
        assert_eq!((a.encoded, a.allocated), (base.encoded, base.allocated));
        assert!(hashes.insert(hash_of(&a)), "{n}");
        assert_eq!(a.has_shared(true), n != 0);
        assert!(!a.has_shared(false), "only a wave64 holds shared VGPRs");
        let mut s = cs_spec([1, 1, 1]);
        s.vgprs = Some(a);
        let words = s.to_words();
        assert_eq!(words.contains(&format!("g{}.{}.{n}", a.encoded, a.allocated)), n != 0, "{words}");
        assert_eq!(Spec::from_words(&words), Some(s), "{words}");
    }
    // A shared count of 0 or above 15 in the words is no allocation.
    let mut s = cs_spec([1, 1, 1]);
    s.vgprs = Some(base);
    let words = s.to_words();
    assert_eq!(Spec::from_words(&words.replace("g24.24", "g24.24.0")), None);
    assert_eq!(Spec::from_words(&words.replace("g24.24", "g24.24.16")), None);
    assert_eq!(Spec::from_words(&words.replace("g24.24", "g24.24.3.3")), None);
}

/// A wave64 stage with shared VGPRs: a program that names no VGPR at or past its private allocation is translated exactly as under none (the same module);
/// one that names a VGPR at or past it, or reaches one through M0, is refused `shared_vgpr_access`; a wave32 stage and a stage with no shared VGPRs are never
/// refused by it (RDNA 2 ISA 3.6.5).
#[test]
fn covspish_shared_vgprs_are_taken_unless_the_program_names_one() {
    let build = |words: &[u32], wave64: bool, shared: u32| {
        let code = crate::decode_program(words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut s = cs_spec([1, 1, 1]);
        s.known_active = true;
        s.wave64 = wave64;
        s.vgprs = Some(Allocation::of_field(0, wave64).with_shared(shared << 28));
        translate(&code, &plan, &s).map(|o| o.spirv)
    };
    // The allocation of VGPRS 0 is 8 registers for a wave64, 16 for a wave32.
    let inside = mov(7);
    let past = mov(8);
    for shared in 1..16 {
        let none = build(&inside, true, 0).unwrap();
        assert_eq!(build(&inside, true, shared).unwrap(), none, "a program inside its private registers is the same module, shared {shared}");
        assert_eq!(build(&past, true, shared).err().as_deref(), Some(SHARED_VGPR_ACCESS), "shared {shared}");
        // A wave32 stage holds none (ISA 3.6.5: wave64 only): the same program, no refusal.
        assert!(build(&mov(15), false, shared).is_ok(), "wave32, shared {shared}");
    }
    assert!(build(&past, true, 0).is_ok(), "no shared VGPRs: not this rule's");
    // An M0-relative access is bounded by nothing in the code.
    let relative = vec![(0x3F << 25) | (3 << 17) | (op(VOP1, "v_movrels_b32") << 9) | 257, END];
    assert!(build(&relative, true, 0).is_ok());
    assert_eq!(build(&relative, true, 1).err().as_deref(), Some(SHARED_VGPR_ACCESS));
}

/// An NGG stage with OC_LDS_EN (`RSRC2_NGG_OC_LDS_EN`): SGPR 4 holds the off-chip LDS base (RDNA 2 ISA 3.12.2, Geometry Shader table), which no stage of the engine
/// writes, so a program that reads SGPR 4 is refused `ngg_offchip_lds_base_read`; a program that reads any other SGPR, the same program with the bit clear, and a
/// stage that is not the NGG stage are translated as they were (the same module).
#[test]
fn covspish_oc_lds_en_refuses_a_read_of_sgpr_4_and_nothing_else() {
    let translated = |words: &[u32], stage: Stage, rsrc2: u32| {
        let code = crate::decode_program(words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut s = cs_spec([1, 1, 1]);
        s.stage = stage;
        s.cs_rsrc2 = rsrc2;
        translate(&code, &plan, &s).unwrap()
    };
    // `s_mov_b32 s5, s<src>`.
    let mov = |src: u32| vec![0xBE80_0000 | 5 << 16 | op(SOP1, "s_mov_b32") << 8 | src, END];
    let (read4, read6) = (mov(4), mov(6));
    let refused = |o: &Output| o.warnings.iter().any(|w| w.contains(NGG_OFFCHIP_LDS_BASE_READ));
    assert!(refused(&translated(&read4, Stage::Vertex, RSRC2_NGG_OC_LDS_EN)));
    assert!(refused(&translated(&read4, Stage::Vertex, RSRC2_NGG_OC_LDS_EN | RSRC2_TRAP_PRESENT)));
    // Not the register, not the bit, not the stage.
    let ok6 = translated(&read6, Stage::Vertex, RSRC2_NGG_OC_LDS_EN);
    assert!(!refused(&ok6) && ok6.warnings.is_empty(), "{:?}", ok6.warnings);
    assert_eq!(ok6.spirv, translated(&read6, Stage::Vertex, 0).spirv, "a program that does not read SGPR 4 is the same module");
    assert!(!refused(&translated(&read4, Stage::Vertex, 0)));
    assert!(!refused(&translated(&read4, Stage::Vertex, RSRC2_TRAP_PRESENT)));
    assert!(!refused(&translated(&read4, Stage::Fragment, RSRC2_NGG_OC_LDS_EN)));
    assert!(!refused(&translated(&read4, Stage::Compute, RSRC2_NGG_OC_LDS_EN)));
}
