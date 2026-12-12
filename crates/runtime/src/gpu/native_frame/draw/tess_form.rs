//! The tessellation form of a draw: what the registers of a tessellation set say, as the engine's hull pass and generated stages take it
//! (`rdna::translate::tess`). Pure: a register file in, a form or a refusal name out; nothing here touches the device or the draw.
//!
//! Status (covvgt3t): the draw path has no caller yet (`vgt::stage_set` still refuses the tessellation set under the names it always gave,
//! because the hull pass and the patch draw are not built), so this module is the decode, the device checks and the chunk plan the route
//! will use, with their tests.
#![allow(dead_code)]

use super::super::regs::{Regs, Space};
use super::super::targets::ctx;
use rdna::translate::tess::{self, LsHsConfig, TesModes};

/// `VGT_HOS_MAX_TESS_LEVEL` and `VGT_HOS_MIN_TESS_LEVEL` (context 0x28A18 and 0x28A1C; `gfx103.json`, float words), `VGT_LS_HS_CONFIG` (0x28B58),
/// `VGT_TF_PARAM` (0x28B6C), `VGT_SHADER_STAGES_EN.HS_W32_EN` (bit 21), and the uconfig ring registers `VGT_TF_RING_SIZE` (0x30938, SIZE bits 15:0),
/// `VGT_HS_OFFCHIP_PARAM` (0x3093C: OFFCHIP_BUFFERING bits 9:0, OFFCHIP_GRANULARITY bits 11:10), `VGT_TF_MEMORY_BASE` (0x30940) and
/// `VGT_TF_MEMORY_BASE_HI` (0x30984, BASE_HI bits 7:0), each at the address `gfx103.json` gives its `register_mappings`.
const HOS_MAX: u32 = 0x28A18;
const HOS_MIN: u32 = 0x28A1C;
const LS_HS_CONFIG: u32 = 0x28B58;
const TF_PARAM: u32 = 0x28B6C;
const STAGES: u32 = 0x28B54;
const TF_RING_SIZE: u32 = 0x30938;
const HS_OFFCHIP_PARAM: u32 = 0x3093C;
const TF_MEMORY_BASE: u32 = 0x30940;
const TF_MEMORY_BASE_HI: u32 = 0x30984;

/// A `VGT_HOS_*_TESS_LEVEL` that is NaN, negative or infinite, or a minimum above the maximum: no source gives it a result.
pub const HOS_UNPROVEN: &str = "tess_hos_unproven";
/// A ring register of the tessellation set that the command stream never wrote (the name follows the colon).
pub const RING_UNWRITTEN: &str = "tess_ring_register_unwritten";
/// A ring that cannot hold one thread group of the hull pass.
pub const RING_TOO_SMALL: &str = "tess_ring_too_small";
/// The device offers no tessellation shader.
pub const STAGE_NOT_OFFERED: &str = "tess_stage_not_offered";
/// `VGT_HOS_MAX_TESS_LEVEL` above `maxTessellationGenerationLevel`.
pub const LEVEL_OVER_DEVICE: &str = "tess_level_over_device";
/// A patch size (`HS_NUM_INPUT_CP`) above `maxTessellationPatchSize`.
pub const PATCH_OVER_DEVICE: &str = "tess_patch_size_over_device";

fn ring_unwritten(name: &'static str) -> &'static str {
    match name {
        "VGT_TF_RING_SIZE" => "tess_ring_register_unwritten:VGT_TF_RING_SIZE",
        "VGT_HS_OFFCHIP_PARAM" => "tess_ring_register_unwritten:VGT_HS_OFFCHIP_PARAM",
        "VGT_TF_MEMORY_BASE" => "tess_ring_register_unwritten:VGT_TF_MEMORY_BASE",
        _ => "tess_ring_register_unwritten:VGT_TF_MEMORY_BASE_HI",
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TessForm {
    pub modes: TesModes,
    pub config: LsHsConfig,
    pub hos_min: f32,
    pub hos_max: f32,
    /// `VGT_SHADER_STAGES_EN.HS_W32_EN`: the hull wave is 32 lanes (1) or 64 (0).
    pub hull_wave32: bool,
    /// The factor ring: its device address (`VGT_TF_MEMORY_BASE` and its high bits, both in units of 256 bytes) and its dwords.
    pub tf_ring_address: u64,
    pub tf_ring_dwords: u32,
    /// The off-chip ring: the buffers its register names, and the dwords of one buffer (OFFCHIP_GRANULARITY 0 to 3 = 8K, 4K, 2K, 1K dwords).
    pub offchip_buffers: u32,
    pub offchip_buffer_dwords: u32,
}

impl TessForm {
    /// The form of a draw whose `VGT_SHADER_STAGES_EN` is the tessellation set (the caller has classified it): the first field no source defines is
    /// a refusal by name. Cost: about a dozen register reads, once per tessellation draw; no allocation.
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
        let uc = |addr: u32| regs.get(Space::Uc, (addr - 0x30000) / 4);
        for (addr, name) in [(TF_RING_SIZE, "VGT_TF_RING_SIZE"), (HS_OFFCHIP_PARAM, "VGT_HS_OFFCHIP_PARAM"), (TF_MEMORY_BASE, "VGT_TF_MEMORY_BASE"), (TF_MEMORY_BASE_HI, "VGT_TF_MEMORY_BASE_HI")] {
            if !regs.proven_addr(addr) {
                return Err(ring_unwritten(name));
            }
        }
        let param = uc(HS_OFFCHIP_PARAM);
        Ok(TessForm {
            modes,
            config,
            hos_min,
            hos_max,
            hull_wave32: ctx(regs, STAGES) >> 21 & 1 != 0,
            tf_ring_address: (u64::from(uc(TF_MEMORY_BASE_HI) & 0xFF) << 32 | u64::from(uc(TF_MEMORY_BASE))) << 8,
            tf_ring_dwords: uc(TF_RING_SIZE) & 0xFFFF,
            offchip_buffers: param & 0x3FF,
            offchip_buffer_dwords: 0x2000 >> (param >> 10 & 3),
        })
    }

    /// The thread groups of the hull pass one chunk holds: the fewer of the off-chip ring's buffers and the factor ring's slots (each slot is
    /// `NUM_PATCHES * factor_dwords` dwords, and its byte offset fits the 16-bit TF buffer base). Using the register's own buffer count as the slot count is the safe reading: PAL says the
    /// field is "the number of buffers that the hardware uses" (`gfx9GraphicsPipeline.cpp`), and a radv-style `count - 2` would only be
    /// smaller; fewer slots than the ring holds always stay inside it. 0 is the refusal [`RING_TOO_SMALL`].
    pub fn groups_per_chunk(&self) -> Result<u32, &'static str> {
        let slot_dwords = self.config.patches * self.modes.domain.factor_dwords();
        // The TF buffer base the hull wave starts with is 16 bits (AMD RDNA 2 ISA 3.12.2, "Front End Shader (LS+HS)": s4 "TF buffer base
        // [15:0]"), in bytes as the soffset of the hull program's factor stores: the last slot's offset must fit it.
        let fits = 0xFFFF / (slot_dwords * 4) + 1;
        let tf_slots = (self.tf_ring_dwords / slot_dwords).min(fits);
        let slots = self.offchip_buffers.min(tf_slots);
        if slots == 0 { Err(RING_TOO_SMALL) } else { Ok(slots) }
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

    /// The registers of the game's hull program (hs_main) and a made-up ring.
    fn game() -> Regs {
        let mut r = Regs::new();
        for (a, v) in [
            (STAGES, 0x0200_2000 | 1 | 1 << 2 | 1 << 3 | 1 << 8), (TF_PARAM, 0x40069), (LS_HS_CONFIG, 0xC355), (HOS_MAX, 64f32.to_bits()), (HOS_MIN, 1f32.to_bits()),
            (TF_RING_SIZE, 0x2000), (HS_OFFCHIP_PARAM, 0x40 | 1 << 10), (TF_MEMORY_BASE, 0x1234), (TF_MEMORY_BASE_HI, 0x2),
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
        assert_eq!(f.tf_ring_address, (2u64 << 32 | 0x1234) << 8);
        assert_eq!((f.tf_ring_dwords, f.offchip_buffers, f.offchip_buffer_dwords), (0x2000, 0x40, 0x1000));
        // 8192 / (85 * 4) = 24 factor slots, 64 off-chip buffers: 24 groups a chunk.
        assert_eq!(f.groups_per_chunk(), Ok(24));
        let mut w = game();
        set(&mut w, STAGES, 0x0200_2000 | 1 << 21);
        assert!(TessForm::of(&w).unwrap().hull_wave32);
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
        for (a, name) in [(TF_RING_SIZE, "VGT_TF_RING_SIZE"), (HS_OFFCHIP_PARAM, "VGT_HS_OFFCHIP_PARAM"), (TF_MEMORY_BASE, "VGT_TF_MEMORY_BASE"), (TF_MEMORY_BASE_HI, "VGT_TF_MEMORY_BASE_HI")] {
            let mut r = Regs::unwritten();
            for (x, v) in [(TF_PARAM, 0x40069), (LS_HS_CONFIG, 0xC355), (HOS_MAX, 64f32.to_bits()), (HOS_MIN, 1f32.to_bits()), (TF_RING_SIZE, 1), (HS_OFFCHIP_PARAM, 1), (TF_MEMORY_BASE, 1), (TF_MEMORY_BASE_HI, 1)] {
                if x != a { r.write_by_addr(x, v); }
            }
            assert_eq!(TessForm::of(&r), Err(ring_unwritten(name)), "{name}");
        }
        // A ring that cannot hold one group, or has no buffer.
        assert_eq!(TessForm::of(&{ let mut r = game(); set(&mut r, TF_RING_SIZE, 339); r }).unwrap().groups_per_chunk(), Err(RING_TOO_SMALL));
        assert_eq!(TessForm::of(&{ let mut r = game(); set(&mut r, HS_OFFCHIP_PARAM, 0); r }).unwrap().groups_per_chunk(), Err(RING_TOO_SMALL));
        assert_eq!(TessForm::of(&{ let mut r = game(); set(&mut r, TF_RING_SIZE, 340); r }).unwrap().groups_per_chunk(), Ok(1));
        // The 16-bit TF buffer base: a group takes 1360 bytes, so offsets 0 to 48 * 1360 = 65280 fit and the 50th group (66640) does not: a ring that
        // holds 192 groups and an off-chip ring of 1023 buffers still give 49.
        let mut big = game();
        set(&mut big, TF_RING_SIZE, 0xFFFF);
        set(&mut big, HS_OFFCHIP_PARAM, 0x3FF);
        assert_eq!(TessForm::of(&big).unwrap().groups_per_chunk(), Ok(49));
    }

    #[test]
    fn the_granularity_field_picks_the_buffer_size() {
        for (g, dwords) in [(0, 8192), (1, 4096), (2, 2048), (3, 1024)] {
            let mut r = game();
            set(&mut r, HS_OFFCHIP_PARAM, 8 | g << 10);
            assert_eq!(TessForm::of(&r).unwrap().offchip_buffer_dwords, dwords);
        }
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
