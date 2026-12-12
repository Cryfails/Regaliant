//! The shader program registers of the pixel and NGG stages (SPI_SHADER_PGM_RSRC1 and RSRC2, SPI_SHADER_POS_FORMAT, IDX_FORMAT, COL_FORMAT; the coverage
//! part `covspish`): every value of each field is taken or refused by its name, with a test. The rules are the `FIELDS` entries and the carried fields
//! (`FloatMode::excp_en`, `Allocation::shared`); this module holds their tests, and the values the saves write must change nothing.

use super::*;
use rdna::translate::floatmode::{self, FloatMode};

fn lane() -> NativeStages {
    NativeStages::with_device(false, DeviceFacts::default())
}

fn pixel(lane: &NativeStages, regs: &Regs) -> Result<Spec, &'static str> {
    lane.pixel_spec(regs).map_err(|e| e.detail)
}

fn vertex(lane: &NativeStages, regs: &Regs) -> Result<Spec, &'static str> {
    lane.vertex_spec(regs, None).map_err(|e| e.detail)
}

fn field(row: &str) -> &'static Fld {
    FIELDS.iter().find(|f| f.row == row).unwrap_or_else(|| panic!("{row}"))
}

fn set(regs: &mut Regs, row: &str, x: u32) {
    iface_write(regs, field(row), 0, x);
}

/// The rows of each stage: (DX10_CLAMP, FLOAT_MODE, FP16_OVFL, IEEE_MODE) and their refusal names.
const PS_FLOAT: [&str; 4] = ["sh-0010", "sh-0011", "sh-0012", "sh-0014"];
const NGG_FLOAT: [&str; 4] = ["sh-0108", "sh-0109", "sh-0110", "sh-0113"];

/// Rows 0010 to 0014 and 0108 to 0113: every one of the 2048 values of (FLOAT_MODE, DX10_CLAMP, IEEE_MODE, FP16_OVFL) in both stages is decided by
/// `FloatMode`: where it has no refusal the stage is taken and `Spec::float_mode` is `FloatMode::from_rsrc1`, and nothing else of the spec moves; where it
/// has one (FP_ROUND 1 or 2 and FP_DENORM 1 or 2, which no program of the game's files sets: covspish2 census) the stage is refused by the name of the FLOAT_MODE
/// field. IEEE_MODE and FP16_OVFL take both values (the translation has a rule for each, `rdna` `floatmode`), in every combination.
#[test]
fn covspish_float_fields_every_value_decide_by_float_mode() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    let base = iface_baseline();
    let (want_ps, want_vs) = (pixel(&lane, &base).unwrap(), vertex(&lane, &base).unwrap());
    assert_eq!(want_ps.float_mode, Some(FloatMode { mode: 0xC0, dx10_clamp: true, ieee: false, fp16_ovfl: false, excp_en: 0 }), "the baseline is the game's mode");
    assert_eq!(want_vs.float_mode, want_ps.float_mode);
    let (mut taken, mut refused) = (0, 0);
    for ngg in [false, true] {
        let [dx, mode, ovfl, ieee] = if ngg { NGG_FLOAT } else { PS_FLOAT };
        let rsrc1 = if ngg { GS_RSRC1 } else { PS_RSRC1 };
        let (kind, want) = if ngg { (StageKind::Vertex, &want_vs) } else { (StageKind::Fragment, &want_ps) };
        for row in [ovfl, ieee] {
            assert!(matches!(field(row).rule, Rule::Any) && field(row).refusal.is_empty(), "{row} takes both values");
        }
        for m in 0..256u32 {
            for d in 0..2 {
                for i in 0..2 {
                    for o in 0..2 {
                        let mut regs = base.clone();
                        set(&mut regs, mode, m);
                        set(&mut regs, dx, d);
                        set(&mut regs, ieee, i);
                        set(&mut regs, ovfl, o);
                        let fm = FloatMode::from_rsrc1(kind, sh(&regs, rsrc1));
                        assert_eq!((u32::from(fm.mode), fm.dx10_clamp, fm.ieee, fm.fp16_ovfl), (m, d == 1, i == 1, o == 1));
                        let got = if ngg { vertex(&lane, &regs) } else { pixel(&lane, &regs) };
                        let note = format!("ngg {ngg} FLOAT_MODE {m:#x} DX10_CLAMP {d} IEEE {i} FP16_OVFL {o}");
                        match fm.refusal() {
                            None => {
                                let spec = got.unwrap_or_else(|e| panic!("{note}: refused {e}"));
                                assert_eq!(spec.float_mode, Some(fm), "{note}");
                                assert_eq!(&Spec { float_mode: want.float_mode, ..spec }, want, "{note}: nothing else moves");
                                taken += 1;
                            }
                            Some(why) => {
                                let name = got.err().unwrap_or_else(|| panic!("{note}: taken, FloatMode refuses {why}"));
                                assert_eq!(name, field(mode).refusal, "{note}");
                                assert!(matches!(why, floatmode::refusal::ROUND_DIRECTED | floatmode::refusal::DENORM_PARTIAL), "{note}: {why}");
                                refused += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    // 16 FLOAT_MODE values x 2 DX10_CLAMP x 2 IEEE_MODE x 2 FP16_OVFL, in both stages; every other of the 2048 per stage is refused.
    assert_eq!((taken, refused), (2 * 128, 2 * (2048 - 128)));
}

/// A refusal of the float mode stops the draw: the stage is not prepared and the detail is the field's name, not a translator warning only (a module
/// made for FP_ROUND 1 would declare no float control at all, `floatmode::declare`). A made-up device report that offers no rounding mode refuses the module
/// that asks for one at load, by name.
#[test]
fn covspish_float_refusal_stops_the_draw_and_the_device_report_names_the_unoffered_mode() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    for (row, value, name, ngg) in [("sh-0011", 0x01, "ps_float_mode", false), ("sh-0011", 0x20, "ps_float_mode", false), ("sh-0109", 0x30 | 0x04, "ngg_float_mode", true),
                                    ("sh-0109", 0x80, "ngg_float_mode", true)] {
        let mut regs = iface_baseline();
        set(&mut regs, row, value);
        let got = if ngg { vertex(&lane, &regs) } else { pixel(&lane, &regs) };
        assert_eq!(got.err(), Some(name), "{row}");
    }
    // Made-up device report: no rounding mode and no signed-zero-inf-nan control. The module of the game's mode is refused at load by name.
    let none = crate::gpu::spirv_code::FloatFacts::NONE;
    let game = FloatMode { mode: 0xC0, dx10_clamp: true, ieee: false, fp16_ovfl: false, excp_en: 0 };
    assert_eq!(crate::gpu::spirv_code::float_plan(game, false, &none), Err(floatmode::refusal::ROUND_UNOFFERED));
}

/// Rows 0021 and 0044 (FWD_PROGRESS of the pixel and NGG stages): both values taken, nothing else of the spec moves, and the census counts the draws that carry 1
/// by name; the saves' value (0) counts nothing.
#[test]
fn covspish_fwd_progress_both_values_taken_and_counted() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    let base = iface_baseline();
    let (want_ps, want_vs) = (pixel(&lane, &base).unwrap(), vertex(&lane, &base).unwrap());
    assert!(counted_nonzero(&base).is_empty());
    for (row, ngg, name) in [("sh-0013", false, "SPI_SHADER_PGM_RSRC1_PS.FWD_PROGRESS"), ("sh-0111", true, "SPI_SHADER_PGM_RSRC1_GS.FWD_PROGRESS")] {
        assert!(matches!(field(row).rule, Rule::Counted));
        for x in 0..2 {
            let mut regs = base.clone();
            set(&mut regs, row, x);
            if ngg {
                assert_eq!(vertex(&lane, &regs).unwrap(), want_vs, "{row} {x}");
            } else {
                assert_eq!(pixel(&lane, &regs).unwrap(), want_ps, "{row} {x}");
            }
            assert_eq!(counted_nonzero(&regs), if x == 1 { vec![name] } else { Vec::new() }, "{row} {x}");
        }
    }
}

/// Rows 0002 to 0006 (SPI_SHADER_POS_FORMAT POS0 to POS4): POS0 is the position and takes 4COMP only; POS1 to POS4 take NONE or 4COMP; 1, 2 and 3 (1COMP, 2COMP,
/// 4COMPRESS: no read source says what a position export of them puts in the other channels) and every value past the enum are refused `spi_pos_format`. Nothing
/// else of the vertex spec moves; every slot at 4COMP together (the RADV form of a draw with all its exports) is taken.
#[test]
fn covspish_pos_slots_every_value() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    let base = iface_baseline();
    let want = vertex(&lane, &base).unwrap();
    for (slot, row) in ["ctx-0382", "ctx-0383", "ctx-0384", "ctx-0385", "ctx-0386"].into_iter().enumerate() {
        for x in 0..16u32 {
            let mut regs = base.clone();
            set(&mut regs, row, x);
            let taken = if slot == 0 { x == 4 } else { x == 0 || x == 4 };
            match vertex(&lane, &regs) {
                Ok(spec) => {
                    assert!(taken, "POS{slot} {x}");
                    assert_eq!(spec, want, "POS{slot} {x}");
                }
                Err(name) => {
                    assert!(!taken, "POS{slot} {x}: {name}");
                    assert_eq!(name, "spi_pos_format", "POS{slot} {x}");
                }
            }
        }
    }
    let mut regs = base.clone();
    for row in ["ctx-0382", "ctx-0383", "ctx-0384", "ctx-0385", "ctx-0386"] {
        set(&mut regs, row, 4);
    }
    assert_eq!(vertex(&lane, &regs).unwrap(), want);
}

/// Row 0001 (SPI_SHADER_IDX_FORMAT IDX0): 1COMP (the vertex index) is taken; NONE, 2COMP (the per-primitive layer, viewport index and shading rate: no
/// stage of the translation carries a per-primitive output, Vulkan's vertex-stage Layer and ViewportIndex are per vertex), 4COMPRESS, 4COMP and every value past
/// the enum are refused `spi_idx_format`.
#[test]
fn covspish_idx_format_every_value() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    let base = iface_baseline();
    let want = vertex(&lane, &base).unwrap();
    for x in 0..16u32 {
        let mut regs = base.clone();
        set(&mut regs, "ctx-0381", x);
        match vertex(&lane, &regs) {
            Ok(spec) => {
                assert_eq!(x, 1);
                assert_eq!(spec, want);
            }
            Err(name) => {
                assert_ne!(x, 1);
                assert_eq!(name, "spi_idx_format", "{x}");
            }
        }
    }
}

/// Rows 0007 to 0014 (SPI_SHADER_COL_FORMAT COL0 to COL7): the nibbles 0 to 9 (SPI_SHADER_EX_FORMAT ZERO, 32_R, 32_GR, 32_AR, FP16_ABGR, UNORM16_ABGR,
/// SNORM16_ABGR, UINT16_ABGR, SINT16_ABGR, 32_ABGR) are taken and reach the translation (`MrtSpec::export_format`), 10 to 15 are refused `spi_col_format`, in every slot.
#[test]
fn covspish_col_format_every_nibble() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    let base = iface_baseline();
    for slot in 0..8u32 {
        let row = format!("ctx-{:04}", 388 + slot);
        let f = field(&row);
        assert_eq!((f.addr, f.lo, f.w), (0x28714, 4 * slot as u8, 4), "{row}");
        for x in 0..16u32 {
            let mut regs = base.clone();
            iface_write(&mut regs, f, 0, x);
            match pixel(&lane, &regs) {
                Ok(spec) => {
                    assert!(x <= 9, "{row} {x}");
                    assert_eq!(u32::from(spec.mrt[slot as usize].export_format), x, "{row} {x}");
                }
                Err(name) => {
                    assert!(x > 9, "{row} {x}: {name}");
                    assert_eq!(name, "spi_col_format", "{row} {x}");
                }
            }
        }
    }
}

/// Rows 0029 and 0054 (EXCP_EN): with no trap handler every one of the 512 values is taken in both stages, carried in `FloatMode::excp_en` (the PS field [24:16],
/// the GS field [15:7]), and `s_getreg_b32` of MODE[20:12] reads it back; nothing else of the spec moves. Rows 0035 and 0059 (TRAP_PRESENT): with a handler present
/// and an exception enabled the stage is refused `excp_en_with_trap_handler`; with a handler and none enabled it is taken, as before.
#[test]
fn covspish_excp_en_every_value_taken_and_read_by_getreg_and_refused_with_a_handler() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    let base = iface_baseline();
    let (want_ps, want_vs) = (pixel(&lane, &base).unwrap(), vertex(&lane, &base).unwrap());
    let simm = floatmode::HwReg { id: floatmode::HWREG_MODE, offset: 12, size: 9 }.encode().unwrap();
    for (excp, trap, ngg) in [("sh-0021", "sh-0027", false), ("sh-0121", "sh-0126", true)] {
        assert_eq!(field(excp).w, 9);
        for x in 0..512u32 {
            let mut regs = base.clone();
            set(&mut regs, excp, x);
            let spec = (if ngg { vertex(&lane, &regs) } else { pixel(&lane, &regs) }).unwrap_or_else(|e| panic!("{excp} {x}: {e}"));
            let fm = spec.float_mode.unwrap();
            assert_eq!(u32::from(fm.excp_en), x);
            assert_eq!(floatmode::getreg_mode(fm, simm), Ok(x), "{excp} {x}");
            let want = if ngg { &want_vs } else { &want_ps };
            assert_eq!(&Spec { float_mode: want.float_mode, ..spec }, want, "{excp} {x}");
            // A handler present.
            set(&mut regs, trap, 1);
            let got = if ngg { vertex(&lane, &regs) } else { pixel(&lane, &regs) };
            if x == 0 {
                assert!(got.is_ok(), "{excp} {x}: a handler and no exception enabled");
            } else {
                assert_eq!(got.err(), Some("excp_en_with_trap_handler"), "{excp} {x}");
            }
        }
    }
}

/// Rows 0034 and 0058 (SHARED_VGPR_CNT): every one of the 16 values is taken in both stages and carried in the stage's allocation; the other fields of the spec do
/// not move. (The translation refuses a wave64 program that names a shared register: `rdna` `covspish_shared_vgprs_are_taken_unless_the_program_names_one`.)
#[test]
fn covspish_shared_vgprs_every_value_taken_and_carried() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    let base = iface_baseline();
    let (want_ps, want_vs) = (pixel(&lane, &base).unwrap(), vertex(&lane, &base).unwrap());
    for (row, ngg) in [("sh-0026", false), ("sh-0125", true)] {
        for x in 0..16u32 {
            let mut regs = base.clone();
            set(&mut regs, row, x);
            let spec = (if ngg { vertex(&lane, &regs) } else { pixel(&lane, &regs) }).unwrap_or_else(|e| panic!("{row} {x}: {e}"));
            let want = if ngg { &want_vs } else { &want_ps };
            assert_eq!(spec.vgprs.unwrap().shared, x, "{row} {x}");
            assert_eq!(&Spec { vgprs: want.vgprs, ..spec }, want, "{row} {x}");
        }
    }
}

/// Row 0055 (LDS_SIZE of the NGG stage, 8 bits) and 0030 (EXTRA_LDS_SIZE of the pixel stage, 8 bits): every value is taken and changes nothing of the spec: no
/// program the engine runs reads the allocation (a vertex or pixel stage has no workgroup memory in the translation). Rows 0045 and 0053 (GS_VGPR_COMP_CNT and
/// ES_VGPR_COMP_CNT): GS_VGPR_COMP_CNT takes 0 to 3; ES_VGPR_COMP_CNT takes 0 and 3 and refuses 1 and 2, whose user VGPRs no source gives, by name.
#[test]
fn covspish_lds_sizes_and_vgpr_component_counts_every_value() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    let base = iface_baseline();
    let (want_ps, want_vs) = (pixel(&lane, &base).unwrap(), vertex(&lane, &base).unwrap());
    for x in 0..256u32 {
        let mut regs = base.clone();
        set(&mut regs, "sh-0122", x);
        assert_eq!(vertex(&lane, &regs).unwrap(), want_vs, "LDS_SIZE {x}");
        let mut regs = base.clone();
        set(&mut regs, "sh-0022", x);
        assert_eq!(pixel(&lane, &regs).unwrap(), want_ps, "EXTRA_LDS_SIZE {x}");
    }
    for x in 0..4u32 {
        let mut regs = base.clone();
        set(&mut regs, "sh-0112", x);
        assert_eq!(vertex(&lane, &regs).unwrap(), want_vs, "GS_VGPR_COMP_CNT {x}");
        let mut regs = base.clone();
        set(&mut regs, "sh-0120", x);
        match vertex(&lane, &regs) {
            Ok(spec) => {
                assert!(x == 0 || x == 3, "ES_VGPR_COMP_CNT {x}");
                assert_eq!(spec, want_vs);
            }
            Err(name) => {
                assert!(x == 1 || x == 2, "ES_VGPR_COMP_CNT {x}");
                assert_eq!(name, "ngg_rsrc_bits");
            }
        }
    }
}

/// Rows 0023 (LOAD_PROVOKING_VTX), 0026 and 0049 (PRIV), 0033 and 0057 (SCRATCH_EN) and 0036 (WAVE_CNT_EN): the value 1 stays refused by the field's name (the
/// extra SGPRs, the scratch memory and the privilege mode have no translation form or no source), and 0 is taken: the values the saves write. No program of the
/// game's files sets any of them (covspish2 census over every graphics program of the bundles: PS 8973 programs and NGG 1275, each count 0). OC_LDS_EN (row 0056)
/// is no longer in the list: one program sets it.
#[test]
fn covspish_priv_provoke_wavecnt_scratch_oclds_refuse_by_name_and_zero_is_taken() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    let base = iface_baseline();
    for (row, name, ngg) in [("sh-0015", "ps_rsrc_bits", false), ("sh-0018", "ps_rsrc_bits", false), ("sh-0025", "ps_rsrc_bits", false), ("sh-0030", "ps_rsrc_bits", false),
                             ("sh-0116", "ngg_rsrc_bits", true), ("sh-0124", "ngg_rsrc_bits", true)] {
        for x in 0..2 {
            let mut regs = base.clone();
            set(&mut regs, row, x);
            let got = if ngg { vertex(&lane, &regs) } else { pixel(&lane, &regs) };
            assert_eq!(got.err(), (x == 1).then_some(name), "{row} {x}");
        }
    }
}

/// Must change nothing: the registers the saves write (the RSRC1 and RSRC2 words of the pixel and NGG stages, the three export format registers) give the same
/// specs as before the fields were read: the game's float mode (word 0x1C0, no EXCP_EN) and allocation (no shared VGPRs), so a stored program's key is the key of
/// the earlier decode.
#[test]
fn covspish_game_specs_keep_their_float_mode_allocation_and_words() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    for (rsrc1, rsrc2, ngg) in [(0x022C_0043u32, 0x0u32, false), (0x022C_00C2, 0x104, false), (0x622C_0042, 0x30000, true), (0x622C_0106, 0x30018, true)] {
        let mut regs = iface_baseline();
        let (a1, a2) = if ngg { (GS_RSRC1, GS_RSRC2) } else { (PS_RSRC1, PS_RSRC2) };
        assert!(regs.set(super::super::regs::Space::Sh, a1, rsrc1));
        assert!(regs.set(super::super::regs::Space::Sh, a2, rsrc2));
        let spec = if ngg { vertex(&lane, &regs) } else { pixel(&lane, &regs) }.unwrap_or_else(|e| panic!("{rsrc1:#x} {rsrc2:#x}: {e}"));
        let fm = spec.float_mode.unwrap();
        assert_eq!(fm.excp_en, 0);
        assert_eq!(fm, FloatMode::from_rsrc1(if ngg { StageKind::Vertex } else { StageKind::Fragment }, rsrc1));
        assert_eq!(spec.vgprs.unwrap().shared, 0);
        let words = spec.to_words();
        assert!(words.contains(" m1c0"), "{words}");
        assert_eq!(Spec::from_words(&words), Some(spec), "{words}");
    }
}

/// Row 0056 (OC_LDS_EN of the NGG stage, SPI_SHADER_PGM_RSRC2_GS [18]; one program of the game's files sets it, the tessellation test's domain shader): both values
/// are taken and the bit is kept in the stage's spec (`RSRC2_NGG_OC_LDS_EN` of `Spec::cs_rsrc2`, with TRAP_PRESENT and nothing else of the word), so the
/// translation can tell the SGPR 4 it adds (RDNA 2 ISA 3.12.2). The spec of a stage with the bit clear is the baseline's, as before.
#[test]
fn covspish_oc_lds_en_both_values_taken_and_kept_in_the_spec() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let lane = lane();
    let base = iface_baseline();
    let want = vertex(&lane, &base).unwrap();
    assert_eq!(want.cs_rsrc2, 0);
    assert!(matches!(field("sh-0123").rule, Rule::Any));
    for x in 0..2u32 {
        let mut regs = base.clone();
        set(&mut regs, "sh-0123", x);
        let spec = vertex(&lane, &regs).unwrap_or_else(|e| panic!("OC_LDS_EN {x}: {e}"));
        assert_eq!(spec.cs_rsrc2, x * rdna::translate::RSRC2_NGG_OC_LDS_EN, "{x}");
        assert_eq!(&Spec { cs_rsrc2: 0, ..spec }, &want, "OC_LDS_EN {x}: nothing else moves");
        // With a trap handler too: both bits kept, nothing else of the word.
        set(&mut regs, "sh-0126", 1);
        let spec = vertex(&lane, &regs).unwrap();
        assert_eq!(spec.cs_rsrc2, x * rdna::translate::RSRC2_NGG_OC_LDS_EN | rdna::translate::RSRC2_TRAP_PRESENT);
    }
    // The pixel stage has no such bit in its spec: its word is the trap and collision bits only.
    assert_eq!(pixel(&lane, &base).unwrap().cs_rsrc2 & rdna::translate::RSRC2_NGG_OC_LDS_EN, 0);
}
