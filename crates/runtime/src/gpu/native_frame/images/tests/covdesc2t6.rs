//! covdesc2t6 R1 (COVDESC-0002b): the T# MIN_LOD past a multi-level view is the sampler's clamp, one sampler object for each (T#, S#) pair.

use super::*;
use crate::gpu::native_pass::rres_sampler::{self, Mip, SampleUses, SamplerCaps};

/// A 2D T# of 64 x 32 texels (a chain of 7 levels) viewed as levels `base..=last` with MIN_LOD `lod` (4.8 fixed point).
fn t(base: u32, last: u32, lod: u32) -> [u32; 8] {
    let mut w = good();
    w[1] |= lod << 8;
    w[3] |= (base << 12) | (last << 16);
    w[5] = last << 4;
    w
}

/// Every MIN_LOD (0 to 4095) of every view range of the chain: the sampler's floor is the view's last level in view space exactly when the value is above the view's last
/// level's index and the view has more than one level; the view and the sampler never both leave a past value unclamped for a sampling use, on a device with or without the
/// view's `minLod`, whatever mix of samples and fetches the view serves.
#[test]
fn sampler_lod_floor_is_the_views_last_level_for_every_min_lod_past_it() {
    let sample = ImageUses { sample: true, ..Default::default() };
    let mixes = [
        sample,
        ImageUses { gather: true, ..Default::default() },
        ImageUses { sample: true, fetch: true, ..Default::default() },
        ImageUses { gather: true, store: true, ..Default::default() },
        ImageUses { sample: true, gather: true, fetch: true, store: true, ..Default::default() },
        ImageUses { other: true, compared: true, fetch: true, ..Default::default() },
    ];
    let (mut past_multi, mut within, mut one_level) = (0u32, 0u32, 0u32);
    for base in 0..=3u32 {
        for last in base..=6u32 {
            let q = last - base;
            for lod in 0..=0xfffu32 {
                let raw = t(base, last, lod);
                let floor = sampler_lod_floor(&raw);
                let past = lod > last * 256;
                if past && q > 0 {
                    assert_eq!(floor as u32, q * 256, "base {base} last {last} lod {lod:#x}");
                    past_multi += 1;
                } else {
                    assert_eq!(floor, 0, "base {base} last {last} lod {lod:#x}");
                    if past { one_level += 1 } else { within += 1 }
                }
                // The two carriers agree for every sampling use: a value past the view is clamped by the view's `minLod` or by the sampler, never by neither.
                if lod % 97 != 0 && lod != 0xfff && lod != last * 256 + 1 {
                    continue;
                }
                let s = texture_spec(&raw).unwrap();
                for &u in &mixes {
                    for supported in [false, true] {
                        let view = view_min_lod(&s.t, s.view_levels, false, supported, u);
                        if past && q > 0 {
                            match view {
                                Ok(v) => assert!(v == (last * 256) || (v == 0 && floor != 0), "{u:?} {supported} base {base} last {last} lod {lod:#x}: view {v}"),
                                Err(n) => assert_eq!(n, name::TEXTURE_MIN_LOD_RANGE, "{u:?} {supported}"),
                            }
                            // The mixed and the unsupported forms are the sampler's alone.
                            if u.fetch || u.store || !supported {
                                assert!(view == Ok(0) || u.other && !u.compared, "{u:?} {supported}: {view:?}");
                            }
                        }
                    }
                }
            }
        }
    }
    // The ranges were all met: values past a multi-level view, within a view, and past a one level view (no clamp to choose).
    assert!(past_multi > 0 && within > 0 && one_level > 0);
}

/// Must change nothing: an MSAA T# (types 14 and 15 are fetched, not filtered), a MIN_LOD at or below the BASE_LEVEL, a LAST_LEVEL beyond the chain (taken into it, covdesc2t3)
/// and an all-zero T# have no floor; a LAST_LEVEL past the chain is clamped to the chain's last level first, so its floor is the chain's.
#[test]
fn sampler_lod_floor_is_zero_for_every_other_t() {
    for ty in [14u32, 15] {
        let mut m = t(0, 3, 0xfff);
        m[3] = (m[3] & !(0xf << 28)) | (ty << 28);
        assert_eq!(sampler_lod_floor(&m), 0, "type {ty}");
    }
    assert_eq!(sampler_lod_floor(&[0; 8]), 0);
    assert_eq!(sampler_lod_floor(&t(2, 5, 2 * 256)), 0);
    assert_eq!(sampler_lod_floor(&t(2, 5, 2 * 256 + 1)), 0, "within the view: the view's own minLod");
    assert_eq!(sampler_lod_floor(&t(2, 5, 5 * 256)), 0);
    assert_eq!(sampler_lod_floor(&t(2, 5, 5 * 256 + 1)), 3 * 256);
    // The chain of the 64 x 32 image has 7 levels (0..=6): LAST_LEVEL 15 is level 6, a view of levels 1..=6, so q = 5.
    let mut w = t(1, 15, 0xfff);
    w[5] = 0;
    assert_eq!(sampler_lod_floor(&w), 5 * 256);
}

/// The spec under the floor: `minLod` and `maxLod` both the floor in every mip mode, every other field unchanged, floor 0 the spec itself; a sampler of unnormalized coordinates
/// (LOD 0 to 0) refuses by name; the Vulkan create info holds the value; the memo keys differ.
#[test]
fn a_floor_makes_the_sampler_min_lod_and_max_lod_the_views_last_level() {
    let caps = SamplerCaps { non_seamless: false, mirror_once: true, anisotropy: true, max_lod_bias: 16.0, max_anisotropy: 16.0 };
    // MIN_LOD 1.0 and MAX_LOD 15.0 in the S# words (word 1 bits 11:0 and 23:12).
    let base = rres_sampler::decode_for([0, 256 | (0xf00 << 12), 0, 0], false, caps, SampleUses::default()).unwrap();
    assert_eq!((base.min_lod, base.max_lod), (256, 0xf00));
    for floor in [256u16, 3 * 256, 5 * 256, 0xf00] {
        for mip in [Mip::None, Mip::Point, Mip::Linear] {
            let spec = rres_sampler::SamplerSpec { mip, ..base };
            let held = lod_floor_spec(spec, floor).unwrap();
            assert_eq!((held.min_lod, held.max_lod), (u32::from(floor), u32::from(floor)));
            assert_eq!(rres_sampler::SamplerSpec { min_lod: spec.min_lod, max_lod: spec.max_lod, ..held }, spec, "nothing else changes");
            let (lo, hi) = rres_sampler::lod_interval(&held);
            // A mip filter of none keeps the Vulkan recipe `[minLod, minLod + 0.25]`: it rounds to the level.
            assert_eq!((lo, hi), if mip == Mip::None { (u32::from(floor), u32::from(floor) + 64) } else { (u32::from(floor), u32::from(floor)) });
            let ci = rres_sampler::create_info(&held);
            assert_eq!(ci.min_lod, f32::from(floor) / 256.0);
            assert_eq!(ci.max_lod, if mip == Mip::None { (u32::from(floor) + 64) as f32 / 256.0 } else { f32::from(floor) / 256.0 });
        }
    }
    // Floor 0 is the S#'s own spec.
    assert_eq!(lod_floor_spec(base, 0), Ok(base));
    // Unnormalized coordinates cannot hold a clamp.
    let unnorm = rres_sampler::SamplerSpec { unnormalized: true, min_lod: 0, max_lod: 0, ..base };
    assert_eq!(lod_floor_spec(unnorm, 256), Err(name::TEXTURE_MIN_LOD_RANGE));
    assert_eq!(lod_floor_spec(unnorm, 0), Ok(unnorm));
    // The sampler object key and the bindless key both tell a floor from none; none is the key it always was.
    use crate::gpu::native_frame::bindless::Key;
    let s = [2u32, 0, 0, 0];
    let b = rres_sampler::BorderTable::Unproven;
    assert_eq!(Key::ssharp_full(&s, false, None, None, b, 0), Key::ssharp(&s, false, None));
    assert_eq!(Key::ssharp_full(&s, false, None, None, b, 0).words[7], 0);
    assert_ne!(Key::ssharp_full(&s, false, None, None, b, 768), Key::ssharp_full(&s, false, None, None, b, 0));
    assert_ne!(Key::ssharp_full(&s, true, None, None, b, 768), Key::ssharp_full(&s, true, None, None, b, 1280));
    assert_eq!(Key::ssharp_full(&s, false, None, Some(3), b, 768).words[5], 4, "the perf_mod word is not touched");
}

/// The census: a T# whose MIN_LOD is past a multi-level view is counted (`noted_t_min_lod_sampler_clamp`, bit 12 of `inert_notes`) so a capture shows how often the clamp is met;
/// every other T# is not.
#[test]
fn the_census_counts_a_min_lod_past_a_multi_level_view() {
    assert_ne!(inert_notes(&t(0, 3, 0xfff)) & (1 << 12), 0);
    assert_ne!(inert_notes(&t(0, 3, 3 * 256 + 1)) & (1 << 12), 0);
    for w in [t(0, 3, 3 * 256), t(0, 3, 0), t(0, 0, 0xfff), good()] {
        assert_eq!(inert_notes(&w) & (1 << 12), 0, "{w:?}");
    }
}
