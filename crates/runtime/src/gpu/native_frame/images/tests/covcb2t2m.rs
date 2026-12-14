//! covcb2t2m: render target mip chains, colour and depth. One image holds every level (laid out per addrlib); a draw binds a one-level view of
//! the level its registers name; a later sample sees every level.
//!
//! Rules (plan covcb2t2m-plan.md): R1 level count = MAX_MIP + 1 (PAL gfx9ColorTargetView.cpp, Mesa ac_init_gfx10_cb_surface and
//! ac_init_gfx9_ds_surface); R2 the bound level = MIP_LEVEL / MIPID; R3 MIP0_WIDTH/HEIGHT and DB_DEPTH_SIZE_XY are level 0; R4 the three named
//! refusals (`target_mip_outside_chain`, `target_mip_chain_msaa`, `target_mip_chain_past_extent`: AMD addrlib ValidateNonSwModeParams,
//! VUID-VkImageCreateInfo-samples-02257 and -mipLevels-00958); R5 the image holds the chain; R6 the attachment is a one-level view of extent
//! max(w0 >> l, 1); R7 writes are recorded per (base, level, layer).
//!
//! Cost per frame: decode is about six shifts and compares per bound slot and the depth target, no allocation; a bind is one extent shift;
//! the barrier interval work is the same with a shifted key; a chain target holds at most 4/3 of level 0, only when MAX_MIP is above 0.

use super::*;
use crate::gpu::native_frame::images::ledger::WriteLedger;

const MIP_NAMES: [&str; 3] = [name::TARGET_MIP_OUTSIDE_CHAIN, name::TARGET_MIP_CHAIN_MSAA, name::TARGET_MIP_CHAIN_PAST_EXTENT];

/// The refusal the rules R4 give for a level inside or outside a chain of `max_mip + 1` levels on a `w x h` level 0 of `1 << log_samples` samples.
fn expected(level: u32, max_mip: u32, log_samples: u32, w: u32, h: u32) -> Option<&'static str> {
    if level > max_mip {
        Some(name::TARGET_MIP_OUTSIDE_CHAIN)
    } else if max_mip > 0 && log_samples > 0 {
        Some(name::TARGET_MIP_CHAIN_MSAA)
    } else if max_mip + 1 > w.max(h).max(1).ilog2() + 1 {
        Some(name::TARGET_MIP_CHAIN_PAST_EXTENT)
    } else {
        None
    }
}

fn mip_stop(got: &Result<TargetSpec, &'static str>) -> Option<&'static str> {
    got.as_ref().err().copied().filter(|why| MIP_NAMES.contains(why))
}

fn colour_chain_regs(slot: u32, (w, h): (u32, u32), log_samples: u32, level: u32, max_mip: u32) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000);
    set(&mut r, 0x28C6C + 0x3C * slot, level << 26);
    set(&mut r, 0x28C70 + 0x3C * slot, 10 << 2);
    // NUM_SAMPLES (14:12) and NUM_FRAGMENTS (16:15) both the log2 of the samples: no EQAA.
    set(&mut r, 0x28C74 + 0x3C * slot, (log_samples << 12) | (log_samples << 15));
    set(&mut r, 0x28EC0 + 4 * slot, ((w - 1) << 14) | (h - 1) | (max_mip << 28));
    set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    r
}

/// CB_COLORn_VIEW.MIP_LEVEL 0..15 against CB_COLORn_ATTRIB2.MAX_MIP 0..15, on three level 0 extents and 1, 2 and 4 fragments: the
/// decode takes exactly the (level, chain) pairs the rules give, the level count is MAX_MIP + 1, the bound level is MIP_LEVEL, level 0 stays the
/// register extent, and every other pair is refused by its own name.
#[test]
fn covcb2t2m_colour_every_mip_level_and_max_mip() {
    let slot = 1u32;
    let (mut taken, mut refused) = (0u32, 0u32);
    for (w, h) in [(1920u32, 1080u32), (256, 256), (1, 1)] {
        for log_samples in 0..3u32 {
            for max_mip in 0..16u32 {
                for level in 0..16u32 {
                    let r = colour_chain_regs(slot, (w, h), log_samples, level, max_mip);
                    let got = color_target_spec(&r, slot);
                    let want = expected(level, max_mip, log_samples, w, h);
                    let ctx = format!("{w}x{h} samples {} MAX_MIP {max_mip} MIP_LEVEL {level}: {got:?}", 1 << log_samples);
                    assert_eq!(mip_stop(&got), want, "{ctx}");
                    if want.is_none() && log_samples == 0 {
                        let t = got.unwrap_or_else(|why| panic!("{ctx}: {why}"));
                        assert_eq!((t.mip, t.levels, t.width, t.height), (level, max_mip + 1, w, h), "{ctx}");
                        assert_eq!(t.level_extent(), ((w >> level).max(1), (h >> level).max(1)), "{ctx}");
                        taken += 1;
                    } else if want.is_some() {
                        refused += 1;
                    }
                }
            }
        }
    }
    assert!(taken > 0 && refused > 0, "{taken} {refused}");
}

fn depth_chain_regs(stencil: bool, (w, h): (u32, u32), log_samples: u32, level: u32, max_mip: u32) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x28048, 0x10d2_9600);
    set(&mut r, 0x2801C, (w - 1) | ((h - 1) << 16));
    // D32 float, swizzle mode 24, the samples, MAXMIP.
    set(&mut r, 0x28040, 0x183 | (log_samples << 2) | (max_mip << 16));
    set(&mut r, 0x28044, if stencil { 1 | (24 << 4) } else { 0 });
    set(&mut r, 0x2804C, 0x10d2_9600 + 0x2_0000);
    set(&mut r, 0x28008, level << 26);
    r
}

/// DB_DEPTH_VIEW.MIPID 0..15 against DB_Z_INFO.MAXMIP 0..15, with and without the stencil plane (which takes the same MAXMIP and MIPID:
/// DB_STENCIL_INFO has no MAXMIP) and DB_Z_INFO.NUM_SAMPLES 0..3.
#[test]
fn covcb2t2m_depth_every_mipid_and_maxmip() {
    let mut taken = 0u32;
    for stencil in [false, true] {
        for (w, h) in [(1920u32, 1080u32), (256, 256), (1, 1)] {
            for log_samples in 0..4u32 {
                for max_mip in 0..16u32 {
                    for level in 0..16u32 {
                        let got = depth_target_spec(&depth_chain_regs(stencil, (w, h), log_samples, level, max_mip));
                        let want = expected(level, max_mip, log_samples, w, h);
                        let ctx = format!("stencil {stencil} {w}x{h} samples {} MAXMIP {max_mip} MIPID {level}: {got:?}", 1 << log_samples);
                        assert_eq!(mip_stop(&got), want, "{ctx}");
                        // One sample, the chain and the level inside it: the depth target is decoded in full.
                        if want.is_none() && log_samples == 0 {
                            let t = got.unwrap_or_else(|why| panic!("{ctx}: {why}"));
                            assert_eq!((t.mip, t.levels, t.width, t.height, t.stencil), (level, max_mip + 1, w, h, stencil), "{ctx}");
                            taken += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(taken > 0);
}

/// The level count is the device's to offer: a chain longer than the format's `maxMipLevels` is `image_over_limit` (the create path), made from a
/// made-up VkImageFormatProperties, so the same code runs on every device.
#[test]
fn covcb2t2m_level_count_unoffered_stops_by_name() {
    use super::super::create::{format_extent_fits, surveyed_image_extent};
    use super::super::createinfo::ExtentCheck;
    let info = |max_mip_levels| vk::ImageFormatProperties {
        max_extent: vk::Extent3D { width: 16384, height: 16384, depth: 1 }, max_mip_levels, max_array_layers: 2048,
        sample_counts: vk::SampleCountFlags::TYPE_1, max_resource_size: u64::MAX,
    };
    let req = |levels| Request { format: vk::Format::R8G8B8A8_UNORM, volume: false, cube: false, width: 1920, height: 1080, depth: 1, levels, layers: 1, target: false };
    for offered in [1u32, 4, 11, 15] {
        for levels in 1..=16u32 {
            let fits = levels <= offered;
            assert_eq!(format_extent_fits(&req(levels), info(offered)), fits, "{levels} of {offered}");
            let check = surveyed_image_extent(&req(levels), false, Some(true), Some(Some(info(offered))));
            assert_eq!(matches!(check, ExtentCheck::Fits), fits, "{levels} of {offered}");
            assert_eq!(matches!(check, ExtentCheck::OverLimit), !fits, "{levels} of {offered}");
        }
    }
    assert_eq!(name::IMAGE_OVER_LIMIT, "image_over_limit");
}

/// R7: a store to level 2 of a chain is recorded for (base, 2, layer) and for no other level; a refused area clears the (base, level, layer) cell
/// it names and leaves the other levels' stores.
#[test]
fn covcb2t2m_write_records_its_level() {
    use crate::gpu::native_frame::compute::At;
    use crate::gpu::native_frame::draw::color_pass::End;
    let base = 0x1000_0000u64;
    let at = At { queue: 1, submit: 1, packet: 0, seq: 3 };
    let end = Arc::new(End::new(at, 5));
    let mut ledger = WriteLedger::default();
    ledger.color_store(base, 2, (1, 2), &end, at);
    for (level, layer, held) in [(2, 1, true), (2, 2, true), (2, 0, false), (2, 3, false), (0, 1, false), (1, 1, false), (3, 1, false)] {
        assert_eq!(ledger.last_color_store((base, level, layer)).is_some(), held, "level {level} layer {layer}");
    }
    ledger.color_store(base, 0, (0, 1), &end, at);
    ledger.refuse_color_area(base, 2, (1, 1), (0, 0, 16, 16), (16, 16));
    assert!(ledger.last_color_store((base, 2, 1)).is_none(), "the refused cell lost its store");
    assert!(ledger.last_color_store((base, 2, 2)).is_some(), "another layer of the level keeps it");
    assert!(ledger.last_color_store((base, 0, 0)).is_some(), "another level keeps it");
    // Whole-level cover is per (level, layer) too.
    ledger.record_levels(base, 1, 1, (0, 2));
    assert!(ledger.level_recorded(base, 1, (0, 2)));
    assert!(!ledger.level_recorded(base, 0, (0, 2)));
    assert!(!ledger.level_recorded(base, 2, (0, 2)));
}

/// Two slots of one image at different levels are two subresources, not an alias; the same level is (unless they are layers of one array).
#[test]
fn covcb2t2m_two_levels_are_not_aliases() {
    let slot_regs = |levels: [u32; 2]| {
        let mut r = Regs::new();
        for (slot, level) in levels.into_iter().enumerate() {
            let slot = slot as u32;
            set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000);
            set(&mut r, 0x28C6C + 0x3C * slot, level << 26);
            set(&mut r, 0x28C70 + 0x3C * slot, 10 << 2);
            set(&mut r, 0x28EC0 + 4 * slot, (255 << 14) | 255 | (3 << 28));
            set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
        }
        r
    };
    let slots = |r: &Regs| (0..2).map(|s| color_target_spec(r, s)).collect::<Vec<_>>();
    let a = slots(&slot_regs([0, 1]));
    let b = slots(&slot_regs([1, 1]));
    assert!(a.iter().chain(b.iter()).all(Result::is_ok), "{a:?} {b:?}");
    assert_eq!((a[0].as_ref().unwrap().base, a[0].as_ref().unwrap().mip, a[1].as_ref().unwrap().mip), (a[1].as_ref().unwrap().base, 0, 1));
    assert_eq!((b[0].as_ref().unwrap().mip, b[1].as_ref().unwrap().mip), (1, 1));
}

/// A chain target's draw decode: the extent of the bound level, the image extent of level 0, the level count the image holds.
#[test]
fn covcb2t2m_level_zero_changes_nothing() {
    // The saves' words (every MIP_LEVEL and MAX_MIP 0): the decode is one level, level 0, the register extent.
    let r = colour_chain_regs(1, (64, 32), 0, 0, 0);
    let t = color_target_spec(&r, 1).unwrap();
    assert_eq!((t.mip, t.levels, t.width, t.height, t.level_extent()), (0, 1, 64, 32, (64, 32)));
    let d = depth_target_spec(&depth_chain_regs(false, (1920, 1080), 0, 0, 0)).unwrap();
    assert_eq!((d.mip, d.levels, d.width, d.height, d.level_extent()), (0, 1, 1920, 1080, (1920, 1080)));
    // The chain of 1 x 1 is one level; the extent never goes below 1.
    assert_eq!(super::super::target_spec::mip_extent(5, 3, 0), (5, 3));
    assert_eq!(super::super::target_spec::mip_extent(5, 3, 1), (2, 1));
    assert_eq!(super::super::target_spec::mip_extent(5, 3, 4), (1, 1));
}

/// The DCC of a chain (HwlComputeDccInfo with numMipLevels above 1): longer than the one level's, the chain's own size (the whole fill of it is in
/// `alias.rs`: `covcb2t2m_dcc_chain_fill_is_whole_or_named_partial`).
#[test]
fn covcb2t2m_dcc_chain_size_is_the_whole_chain() {
    let t = TargetSpec { base: 0x10bf_9000_00, format: vk::Format::R8G8B8A8_UNORM, width: 512, height: 512, layers: 1, slice: 0, slice_count: 1,
        sw_mode: 27, compressed: true, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
    let mut regs = Regs::new();
    set(&mut regs, 0x28EE0 + 4, (27 << 14) | (1 << 24) | (1 << 30));
    let one = super::super::target_spec::dcc_bind(&regs, 1, &t).size.unwrap();
    let chain = super::super::target_spec::dcc_bind(&regs, 1, &TargetSpec { levels: 5, ..t }).size.unwrap();
    assert!(chain > one, "a chain adds the blocks of its other levels: {chain} {one}");
    let direct = metaclear::dcc_size_chain(512, 512, 1, 4, 27, true, 1, false, 5,
        super::super::target_spec::chain_first_tail(&super::super::target_spec::target_desc(&TargetSpec { levels: 5, ..t }, false).unwrap()).unwrap()).unwrap();
    assert_eq!(chain, direct);
    // A format the table cannot size stays the named stop.
    let none = super::super::target_spec::dcc_bind(&regs, 1, &TargetSpec { format: vk::Format::BC1_RGB_UNORM_BLOCK, levels: 5, ..t }).size;
    assert_eq!(none, Err(metaclear::name::EXTENT_UNPROVEN));
}

/// A depth chain's HTILE (AddrLib `HwlComputeHtileInfo` with `numMipLevels` above 1, `metaclear::htile_size_chain`): one level is the plain size, a
/// chain adds the blocks of its other levels (and the tail block), every slice repeats the chain, and what the table cannot size stays the named stop.
#[test]
fn covcb2t2m_htile_chain_is_the_whole_chain() {
    let t = TargetSpec { base: 0x10d2_9600_00, format: vk::Format::D32_SFLOAT, width: 1024, height: 1024, layers: 1, slice: 0, slice_count: 1,
        sw_mode: 24, compressed: true, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
    let one = depth_layout::htile_stride(&t, true).unwrap();
    assert_eq!(Ok(one), metaclear::htile_size(1024, 1024, 1, 24, true));
    assert_eq!(metaclear::htile_size_chain(1024, 1024, 1, 24, true, 1, 1), Ok(one));
    let chain = depth_layout::htile_stride(&TargetSpec { levels: 4, ..t }, true).unwrap();
    assert!(chain > one, "a chain adds the blocks of its other levels: {chain} {one}");
    let tail = super::super::target_spec::chain_first_tail(&super::super::target_spec::target_desc(&TargetSpec { levels: 4, ..t }, true).unwrap()).unwrap();
    assert_eq!(Ok(chain), metaclear::htile_size_chain(1024, 1024, 1, 24, true, 4, tail));
    // Layers repeat the chain.
    assert_eq!(metaclear::htile_size_chain(1024, 1024, 3, 24, true, 4, tail), Ok(3 * chain));
    // No tail: the offset starts at 0 and every level takes its own blocks, so the chain is the sum of the single levels' sizes.
    let sum: u64 = (0..4).map(|i| metaclear::htile_size(1024 >> i, 1024 >> i, 1, 24, true).unwrap()).sum();
    assert_eq!(metaclear::htile_size_chain(1024, 1024, 1, 24, true, 4, 4), Ok(sum));
    // A tail (the levels from 2 up) takes one block in front of the levels before it.
    let block = metaclear::htile_size(1, 1, 1, 24, true).unwrap();
    let before: u64 = (0..2).map(|i| metaclear::htile_size(1024 >> i, 1024 >> i, 1, 24, true).unwrap()).sum();
    assert_eq!(metaclear::htile_size_chain(1024, 1024, 1, 24, true, 4, 2), Ok(before + block));
    // Not the HTILE swizzle, not pipe aligned, a chain past 16 levels or a tail past the chain: the named stop, never a guess.
    for bad in [metaclear::htile_size_chain(1024, 1024, 1, 27, true, 4, 4), metaclear::htile_size_chain(1024, 1024, 1, 24, false, 4, 4),
        metaclear::htile_size_chain(1024, 1024, 1, 24, true, 17, 4), metaclear::htile_size_chain(1024, 1024, 1, 24, true, 4, 5)] {
        assert_eq!(bad, Err(metaclear::name::EXTENT_UNPROVEN));
    }
}

/// covcb2t2m2f R8: addrlib's `GetMipSize` is `ShiftCeil(Max(mip0Width, 1u), mipId)` (gfx10addrlib.h): the ceiling of the size over 2^i. An odd
/// width of 2049 has a level 1 of 1025 (two meta-block columns), not 1024 (one); both chains (HTILE and DCC) take the ceiling.
#[test]
fn covcb2t2m2f_chain_levels_are_the_ceiling_of_the_size() {
    let single = |w, h| metaclear::htile_size(w, h, 1, 24, true).unwrap();
    assert_ne!(single(1025, 512), single(1024, 512), "the fixture crosses a meta-block column");
    assert_eq!(metaclear::htile_size_chain(2049, 1024, 1, 24, true, 2, 2), Ok(single(2049, 1024) + single(1025, 512)));
    assert_eq!(metaclear::htile_size_chain(2049, 1025, 1, 24, true, 3, 3), Ok(single(2049, 1025) + single(1025, 513) + single(513, 257)));
    // A level past the last size is one texel (Max(.., 1)): 1x1 at mip 3 of a 5x5 target.
    assert_eq!(metaclear::htile_size_chain(5, 5, 1, 24, true, 4, 4), Ok(4 * single(1, 1)));
    // Power-of-two sizes are unchanged (floor = ceiling).
    let sum: u64 = (0..4).map(|i| single(1024 >> i, 1024 >> i)).sum();
    assert_eq!(metaclear::htile_size_chain(1024, 1024, 1, 24, true, 4, 4), Ok(sum));
    let dcc = |w, h| metaclear::dcc_size(w, h, 1, 4, 27, true, 1, false);
    if let (Ok(a), Ok(b), Ok(c)) = (dcc(2049, 1024), dcc(1025, 512), metaclear::dcc_size_chain(2049, 1024, 1, 4, 27, true, 1, false, 2, 2)) {
        assert_eq!(c, a + b);
    }
}
