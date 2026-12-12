//! The tessellation form of a draw: what the registers of a tessellation set say, as the engine's hull pass and generated stages take it
//! (`rdna::translate::tess`). Pure: a register file in, a form or a refusal name out; nothing here touches the device or the draw.
//!
//! The rings the hull pass and the domain program share are the engine's own (`rdna::translate::tess::ring_plan`): their sizes come from the
//! programs' proven reach and the draw's patches, and no register of the game's ring setup (`VGT_TF_RING_SIZE`, `VGT_HS_OFFCHIP_PARAM`,
//! `VGT_TF_MEMORY_BASE`) is read: AMD's own drivers place and size those rings (they are the system's, ISA 3.12.2 gives the programs the slot offsets only).
#![allow(dead_code)]

use super::super::regs::{Regs, Space};
use super::super::targets::ctx;
use rdna::translate::tess::{self, LsHsConfig, TesModes};

/// `VGT_HOS_MAX_TESS_LEVEL` and `VGT_HOS_MIN_TESS_LEVEL` (context 0x28A18 and 0x28A1C; `gfx103.json`, float words), `VGT_LS_HS_CONFIG` (0x28B58),
/// `VGT_TF_PARAM` (0x28B6C) and `VGT_SHADER_STAGES_EN.HS_W32_EN` (bit 21), at the addresses `gfx103.json` gives their `register_mappings`.
const HOS_MAX: u32 = 0x28A18;
const HOS_MIN: u32 = 0x28A1C;
const LS_HS_CONFIG: u32 = 0x28B58;
const TF_PARAM: u32 = 0x28B6C;
const STAGES: u32 = 0x28B54;

/// A `VGT_HOS_*_TESS_LEVEL` that is NaN, negative or infinite, or a minimum above the maximum: no source gives it a result.
pub const HOS_UNPROVEN: &str = "tess_hos_unproven";
/// The device offers no tessellation shader.
pub const STAGE_NOT_OFFERED: &str = "tess_stage_not_offered";
/// `VGT_HOS_MAX_TESS_LEVEL` above `maxTessellationGenerationLevel`.
pub const LEVEL_OVER_DEVICE: &str = "tess_level_over_device";
/// A patch size (`HS_NUM_INPUT_CP`) above `maxTessellationPatchSize`.
pub const PATCH_OVER_DEVICE: &str = "tess_patch_size_over_device";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TessForm {
    pub modes: TesModes,
    pub config: LsHsConfig,
    pub hos_min: f32,
    pub hos_max: f32,
    /// `VGT_SHADER_STAGES_EN.HS_W32_EN`: the hull wave is 32 lanes (1) or 64 (0).
    pub hull_wave32: bool,
}

impl TessForm {
    /// The form of a draw whose `VGT_SHADER_STAGES_EN` is the tessellation set (the caller has classified it): the first field no source defines is
    /// a refusal by name. Cost: about eight register reads, once per tessellation draw; no allocation.
    pub fn of(regs: &Regs) -> Result<TessForm, &'static str> {
        let modes = tess::tf_modes(ctx(regs, TF_PARAM))?;
        let config = tess::ls_hs_config(ctx(regs, LS_HS_CONFIG))?;
        let level = |addr| {
            let v = f32::from_bits(ctx(regs, addr));
            (v.is_finite() && v >= 0.0).then_some(v).ok_or(HOS_UNPROVEN)
        };
        let (hos_min, hos_max) = (level(HOS_MIN)?, level(HOS_MAX)?);
        if hos_min > hos_max {
            return Err(HOS_UNPROVEN);
        }
        Ok(TessForm { modes, config, hos_min, hos_max, hull_wave32: ctx(regs, STAGES) >> 21 & 1 != 0 })
    }
}

/// What the device offers (Vulkan features and limits as reported; a made-up report in tests).
#[derive(Clone, Copy, Debug)]
pub struct TessDevice {
    pub tessellation_shader: bool,
    pub max_tessellation_generation_level: u32,
    pub max_tessellation_patch_size: u32,
}

impl TessDevice {
    /// The device's own report (`Capabilities`: the enabled feature and the two limits), never a card's name (G372).
    pub(crate) fn of(caps: &crate::gpu::native_pass::direct::device::Capabilities) -> TessDevice {
        TessDevice { tessellation_shader: caps.tessellation, max_tessellation_generation_level: caps.tess_max_level, max_tessellation_patch_size: caps.tess_max_patch }
    }

    /// The named stop for a device that cannot run the form: no tessellation shader, a maximum level above the device's, or a patch size above it.
    pub fn check(&self, form: &TessForm) -> Result<(), &'static str> {
        if !self.tessellation_shader {
            return Err(STAGE_NOT_OFFERED);
        }
        if form.hos_max > self.max_tessellation_generation_level as f32 {
            return Err(LEVEL_OVER_DEVICE);
        }
        if form.config.input_cp > self.max_tessellation_patch_size {
            return Err(PATCH_OVER_DEVICE);
        }
        Ok(())
    }
}

/// The draw has no LS program (`SPI_SHADER_PGM_LO_LS`/`HI_LS` 0): the front-end wave's first half is the program that jumps to the HS (AMD RDNA 2 ISA 3.12.2,
/// "Front End Shader (LS+HS)": s6 and s7 hold the HS shader address), so a set with no first half has no hull wave to run. The game ships none (its one hull
/// program has 0 in the register's pair, `covvgt3t` plan section 0).
pub const LS_PROGRAM_UNREGISTERED: &str = "tess_ls_program_unregistered";
/// The draw has no HS program.
pub const HS_PROGRAM_MISSING: &str = "tess_hs_program_missing";
/// An indirect or GPU-counted draw: the hull passes are chunks of the patches the draw makes, and the count is on the GPU (each chunk needs it to size its
/// thread groups and its rings), so the draw is refused rather than read back.
pub const DRAW_COUNT_ON_GPU: &str = "tess_draw_count_on_gpu";

/// The programs and the count a tessellation draw needs before its form is made: both halves of the front end are registered and the draw's count is the
/// packet's. Cost: three compares.
pub fn admit(ls_addr: u64, hull_addr: u64, count_on_gpu: bool) -> Result<(), &'static str> {
    if hull_addr == 0 {
        return Err(HS_PROGRAM_MISSING);
    }
    if ls_addr == 0 {
        return Err(LS_PROGRAM_UNREGISTERED);
    }
    if count_on_gpu {
        return Err(DRAW_COUNT_ON_GPU);
    }
    Ok(())
}

/// The hull passes of a draw: `(first patch, patches)` of each chunk, in order. A chunk is whole thread groups of `patches_per_group` patches
/// (the last may be partial) and at most `groups_per_chunk` groups; `total` is the draw's patches over all its instances.
pub fn chunks(total: u32, patches_per_group: u32, groups_per_chunk: u32) -> impl Iterator<Item = (u32, u32)> {
    let step = patches_per_group.saturating_mul(groups_per_chunk).max(1);
    (0..total.div_ceil(step)).map(move |i| (i * step, step.min(total - i * step)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::translate::tess::{Domain, Output, Spacing};

    fn set(r: &mut Regs, a: u32, v: u32) {
        if a >= 0x30000 { r.set(Space::Uc, (a - 0x30000) / 4, v); } else { r.set(Space::Ctx, (a - 0x28000) / 4, v); }
    }

    /// The registers of the game's hull program (hs_main) and a made-up ring setup (which no route reads).
    fn game() -> Regs {
        let mut r = Regs::new();
        for (a, v) in [
            (STAGES, 0x0200_2000 | 1 | 1 << 2 | 1 << 3 | 1 << 8), (TF_PARAM, 0x40069), (LS_HS_CONFIG, 0xC355), (HOS_MAX, 64f32.to_bits()), (HOS_MIN, 1f32.to_bits()),
            (0x30938, 0x2000), (0x3093C, 0x40 | 1 << 10), (0x30940, 0x1234), (0x30984, 0x2),
        ] {
            set(&mut r, a, v);
        }
        r
    }

    #[test]
    fn the_games_registers_give_the_hull_form() {
        let f = TessForm::of(&game()).unwrap();
        assert_eq!(f.modes, TesModes { domain: Domain::Triangles, spacing: Spacing::FractionalOdd, output: Output::TrianglesCcw });
        assert_eq!(f.config, LsHsConfig { patches: 85, input_cp: 3, output_cp: 3 });
        assert_eq!((f.hos_min, f.hos_max, f.hull_wave32), (1.0, 64.0, false));
        let mut w = game();
        set(&mut w, STAGES, 0x0200_2000 | 1 << 21);
        assert!(TessForm::of(&w).unwrap().hull_wave32);
    }

    /// The rings are the engine's: the game's ring registers, at any value or never written, change nothing in the form.
    #[test]
    fn the_games_ring_registers_are_never_read() {
        let base = TessForm::of(&game()).unwrap();
        for (a, v) in [(0x30938, 0), (0x30938, 0xFFFF), (0x3093C, 0), (0x3093C, 0xFFF), (0x30940, 0), (0x30940, u32::MAX), (0x30984, 0xFF)] {
            let mut r = game();
            set(&mut r, a, v);
            assert_eq!(TessForm::of(&r), Ok(base), "{a:#x} = {v:#x}");
        }
        let mut none = Regs::unwritten();
        for (x, v) in [(TF_PARAM, 0x40069), (LS_HS_CONFIG, 0xC355), (HOS_MAX, 64f32.to_bits()), (HOS_MIN, 1f32.to_bits())] {
            none.write_by_addr(x, v);
        }
        assert_eq!(TessForm::of(&none), Ok(TessForm { hull_wave32: base.hull_wave32, ..base }));
    }

    #[test]
    fn every_unproven_register_value_is_named() {
        let with = |a, v| { let mut r = game(); set(&mut r, a, v); TessForm::of(&r) };
        assert_eq!(with(TF_PARAM, 3), Err(tess::TYPE_UNDEFINED));
        assert_eq!(with(LS_HS_CONFIG, 0), Err(tess::LS_HS_UNPROVEN));
        for bad in [f32::NAN, -1.0, f32::INFINITY] {
            assert_eq!(with(HOS_MAX, bad.to_bits()), Err(HOS_UNPROVEN));
            assert_eq!(with(HOS_MIN, bad.to_bits()), Err(HOS_UNPROVEN));
        }
        assert_eq!(with(HOS_MIN, 65f32.to_bits()), Err(HOS_UNPROVEN));
        assert_eq!(with(HOS_MIN, 0), Ok(TessForm { hos_min: 0.0, ..TessForm::of(&game()).unwrap() }));
    }

    #[test]
    fn tess_device_facts_from_made_up_reports() {
        let form = TessForm::of(&game()).unwrap();
        let ok = TessDevice { tessellation_shader: true, max_tessellation_generation_level: 64, max_tessellation_patch_size: 32 };
        assert_eq!(ok.check(&form), Ok(()));
        assert_eq!(TessDevice { tessellation_shader: false, ..ok }.check(&form), Err(STAGE_NOT_OFFERED));
        assert_eq!(TessDevice { max_tessellation_generation_level: 32, ..ok }.check(&form), Err(LEVEL_OVER_DEVICE));
        assert_eq!(TessDevice { max_tessellation_patch_size: 2, ..ok }.check(&form), Err(PATCH_OVER_DEVICE));
        assert_eq!(TessDevice { max_tessellation_patch_size: 3, ..ok }.check(&form), Ok(()));
    }

    #[test]
    fn tess_draw_refusals_are_named() {
        assert_eq!(admit(0x1000, 0x2000, false), Ok(()));
        assert_eq!(admit(0, 0x2000, false), Err(LS_PROGRAM_UNREGISTERED), "the game's own set: no first half");
        assert_eq!(admit(0x1000, 0, false), Err(HS_PROGRAM_MISSING));
        assert_eq!(admit(0, 0, false), Err(HS_PROGRAM_MISSING));
        assert_eq!(admit(0x1000, 0x2000, true), Err(DRAW_COUNT_ON_GPU));
    }

    /// Rows COVVGT-0007, 0008, 0012 under any device (G372): the device's facts enter only as what its report says, with a named refusal for each report
    /// that is too small, tested against reports made up here (no card, driver or vendor is named anywhere).
    #[test]
    fn tess_device_of_made_up_reports() {
        use crate::gpu::native_pass::direct::device::Capabilities;
        let form = TessForm {
            modes: rdna::translate::tess::TesModes { domain: rdna::translate::tess::Domain::Triangles, spacing: rdna::translate::tess::Spacing::FractionalOdd, output: rdna::translate::tess::Output::TrianglesCcw },
            config: rdna::translate::tess::LsHsConfig { patches: 85, input_cp: 3, output_cp: 3 },
            hos_min: 1.0,
            hos_max: 64.0,
            hull_wave32: false,
        };
        let report = |tessellation, tess_max_level, tess_max_patch| TessDevice::of(&Capabilities { tessellation, tess_max_level, tess_max_patch, ..Default::default() });
        // A report with no tessellation shader, a smaller level limit, a smaller patch limit: each its own name; a report that offers all: the form.
        assert_eq!(report(false, 0, 0).check(&form), Err(STAGE_NOT_OFFERED));
        assert_eq!(report(true, 16, 32).check(&form), Err(LEVEL_OVER_DEVICE));
        assert_eq!(report(true, 64, 2).check(&form), Err(PATCH_OVER_DEVICE));
        assert_eq!(report(true, 64, 3).check(&form), Ok(()));
        assert_eq!(report(true, 1024, 4096).check(&form), Ok(()));
        // The limits are the report's: a form with a lower level is accepted by the report that refused the higher one.
        assert_eq!(report(true, 16, 32).check(&TessForm { hos_max: 16.0, ..form }), Ok(()));
    }

    #[test]
    fn hull_chunks_fit_the_games_rings() {
        let all = |t, p, g| chunks(t, p, g).collect::<Vec<_>>();
        // An exact fit, one over, an empty draw, and a chunk of one group.
        assert_eq!(all(85 * 24, 85, 24), vec![(0, 2040)]);
        assert_eq!(all(85 * 24 + 1, 85, 24), vec![(0, 2040), (2040, 1)]);
        assert_eq!(all(0, 85, 24), vec![]);
        assert_eq!(all(200, 85, 1), vec![(0, 85), (85, 85), (170, 30)]);
        // Every patch is in exactly one chunk, in order, for every granularity.
        for groups in 1..=7 {
            for total in [1, 84, 85, 86, 500] {
                let c = all(total, 85, groups);
                assert_eq!(c.iter().map(|x| x.1).sum::<u32>(), total);
                assert!(c.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
                assert!(c.iter().all(|x| x.1 <= 85 * groups));
            }
        }
    }
}
