//! Pure tests of the fill proof pairs, the D16 depth family, the view interval and the DB_Z_INFO MAXMIP refusal (piece imgpure).
use super::*;
use crate::gpu::native_frame::metaclear::{Found, MetaFill, Pending};

/// The choice `NativeImages::meta_clear` makes between the run of the bound slices and the whole image is `fill_pick` (planes.rs),
/// called here directly: no copy of it lives in the tests.

const LO: u64 = 0x10_0000;
const PER: u64 = 0x8000;

/// Layered clears add and a whole-image clear wins. Sources: addrlib Gfx10Lib `HwlComputeHtileInfo` and `HwlComputeDccInfo` size the
/// metadata of an array as one slice's bytes times the slices, each slice its own run (`slice_run`); a fill of the whole extent is
/// the clear of every slice. Pending fills: a later fill replaces what it overlaps (`Pending::add`).
#[test]
fn two_binds_of_different_slices_add_and_a_whole_image_clear_wins() {
    let size = 4 * PER;
    let mut covered = [false; 4];
    fn cover(covered: &mut [bool; 4], s: Option<(u32, u32)>) {
        match s {
            Some((first, n)) => (first..first + n).for_each(|l| covered[l as usize] = true),
            None => *covered = [true; 4],
        }
    }
    let mut meta = Pending::default();
    // The game clears slice 0, binds it and draws, then clears slice 2, binds it and draws: the clears of the two binds add up.
    meta.add(LO, LO + PER, 0);
    let (found, slices) = fill_pick(&mut meta, LO, size, 4, 0, 1);
    assert!(matches!(found, Found::Whole(MetaFill { lo: LO, hi, .. }) if hi == LO + PER));
    assert_eq!(slices, Some((0, 1)));
    cover(&mut covered, slices);
    assert!(meta.is_empty(), "the bind took its extent");
    meta.add(LO + 2 * PER, LO + 3 * PER, 0);
    let (_, slices) = fill_pick(&mut meta, LO, size, 4, 2, 1);
    assert_eq!(slices, Some((2, 1)));
    cover(&mut covered, slices);
    assert_eq!(covered, [true, false, true, false], "slices 0 and 2 cleared, 1 and 3 untouched");
    // A bind of a run of slices clears that run (slices 1 and 2 of four), by the fills that hold the run together.
    meta.add(LO + PER, LO + 2 * PER, 0);
    meta.add(LO + 2 * PER, LO + 3 * PER, 0);
    assert_eq!(fill_pick(&mut meta, LO, size, 4, 1, 2).1, Some((1, 2)));
    // A fill of the whole extent is a whole-image clear whatever slice the bind names (count 1 of 4, slice 3).
    meta.add(LO, LO + size, 0);
    let (found, slices) = fill_pick(&mut meta, LO, size, 4, 3, 1);
    assert!(matches!(found, Found::Whole(f) if f.lo == LO && f.hi == LO + size));
    assert_eq!(slices, None, "no slice run: the clear is the whole image");
    cover(&mut covered, slices);
    assert_eq!(covered, [true; 4]);
    // The same fill in per-slice pieces of one word is one whole fill too (a memset in pieces).
    for s in 0..4u64 {
        meta.add(LO + s * PER, LO + (s + 1) * PER, 0);
    }
    assert_eq!(fill_pick(&mut meta, LO, size, 4, 1, 1).1, None);
}

/// Must change nothing: a bind of the whole array with only some slices filled, a run that is not a proper part of the array, a
/// fill of another word, or a bytes count the slices do not divide is not a clear (the fill stays partial, named at the bind).
#[test]
fn a_bind_that_is_not_a_proper_run_of_slices_clears_nothing_it_cannot_prove() {
    let size = 4 * PER;
    let mut meta = Pending::default();
    meta.add(LO, LO + PER, 0);
    // The whole array bound, slice 0 filled: partial, no slice run (count == layers).
    let (found, slices) = fill_pick(&mut meta, LO, size, 4, 0, 4);
    assert!(matches!(found, Found::Partial(_)) && slices.is_none());
    // Slices 0 and 1 bound but only slice 0 filled: the run of two is partial.
    meta.add(LO, LO + PER, 0);
    let (found, slices) = fill_pick(&mut meta, LO, size, 4, 0, 2);
    assert!(matches!(found, Found::Partial(_)) && slices.is_none());
    // A one-layer image has no slice run: a partial fill stays partial.
    meta.add(LO, LO + PER / 2, 0);
    assert!(matches!(fill_pick(&mut meta, LO, PER, 1, 0, 1), (Found::Partial(_), None)));
    // Two pieces with different words are not one fill.
    meta.add(LO, LO + 2 * PER, 0);
    meta.add(LO + PER, LO + 2 * PER, 7);
    assert!(matches!(fill_pick(&mut meta, LO, 2 * PER, 2, 0, 2), (Found::Partial(_), None)));
    // No fill: nothing found, nothing taken.
    assert_eq!(fill_pick(&mut meta, LO, size, 4, 1, 1), (Found::None, None));
    // A bytes count the slices do not divide.
    assert_eq!(slice_run(LO, 4 * PER + 1, 4, 1, 1), None);
}

/// Every value of the bind fields reaches the pure choice as the code defines it: a count of zero, a count of the whole array, a
/// run past the end, and a bytes count that does not divide are no slice run (the partial find stays, and is taken); a fill the
/// bound extent does not touch is no find. Must change nothing: the fills outside the extent stay pending after a bind. Sources:
/// addrlib `HwlComputeDccInfo` and `HwlComputeHtileInfo` (one slice's bytes times the slices).
#[test]
fn the_fill_pick_covers_every_form_of_the_bind_and_takes_only_its_extent() {
    let size = 4 * PER;
    for (slice, count) in [(0u32, 0u32), (0, 4), (1, 4), (3, 2), (4, 1), (u32::MAX, 2)] {
        let mut meta = Pending::default();
        meta.add(LO, LO + PER, 0);
        let (found, slices) = fill_pick(&mut meta, LO, size, 4, slice, count);
        assert!(matches!(found, Found::Partial(_)) && slices.is_none(), "slice {slice} count {count}");
        assert!(meta.is_empty(), "a partial find takes its extent");
    }
    // The bytes of the extent do not divide by the slices: the run is unknown, the find stays partial.
    let mut meta = Pending::default();
    meta.add(LO, LO + PER, 0);
    assert!(matches!(fill_pick(&mut meta, LO, 4 * PER + 2, 4, 0, 1), (Found::Partial(_), None)));
    // Every proper run of a four-slice array is picked when its own fill is pending.
    for (slice, count) in [(0u32, 1u32), (1, 1), (2, 1), (3, 1), (0, 2), (1, 2), (2, 2), (0, 3), (1, 3)] {
        let mut meta = Pending::default();
        meta.add(LO + u64::from(slice) * PER, LO + u64::from(slice + count) * PER, 0);
        let (found, slices) = fill_pick(&mut meta, LO, size, 4, slice, count);
        assert!(matches!(found, Found::Whole(_)));
        assert_eq!(slices, Some((slice, count)));
        assert!(meta.is_empty());
    }
    // A single-layer image is never a slice run: a whole fill is the whole image.
    let mut meta = Pending::default();
    meta.add(LO, LO + PER, 3);
    let (found, slices) = fill_pick(&mut meta, LO, PER, 1, 0, 1);
    assert!(matches!(found, Found::Whole(f) if f.word == 3) && slices.is_none());
    // Must change nothing: fills outside the bound extent are neither found nor taken; no fill at all is no find.
    let mut meta = Pending::default();
    meta.add(LO + 8 * PER, LO + 9 * PER, 0);
    meta.add(LO - PER, LO, 0);
    assert_eq!(fill_pick(&mut meta, LO, size, 4, 1, 1), (Found::None, None));
    assert_eq!(meta.len(), 2, "the fills beside the extent stay pending");
    // After the bind took its extent a second bind of it finds nothing.
    meta.add(LO, LO + size, 0);
    assert!(matches!(fill_pick(&mut meta, LO, size, 4, 0, 1).0, Found::Whole(_)));
    assert_eq!(fill_pick(&mut meta, LO, size, 4, 0, 1), (Found::None, None));
}

/// Two writes in a row leave no fill: the first write removes the fills it overlaps (`Pending::subtract`) and the second has none to
/// keep, so a bind finds nothing and the image keeps its `target_dcc` or `target_htile` start name (a fill the engine cannot prove is
/// no clear). Sources: addrlib sizes (above); `meta_unresolved`/`pending` name the hole at use.
#[test]
fn two_unknown_writes_leave_no_fill() {
    let size = 2 * PER;
    let mut meta = Pending::default();
    meta.add(LO, LO + size, 0);
    // An unknown write over part, then another over the rest: nothing is left, the earlier fill is not kept.
    meta.subtract(LO, LO + PER);
    assert!(matches!(meta.find(LO, LO + size), Found::None | Found::Partial(_)));
    meta.subtract(LO + PER, LO + size);
    assert!(meta.is_empty());
    assert_eq!(meta.find(LO, LO + size), Found::None);
    // Two writes over the same bytes: the second changes nothing more than the first did.
    meta.add(LO, LO + size, 0);
    meta.subtract(LO + 0x100, LO + 0x200);
    let once = meta.clone().len();
    meta.subtract(LO + 0x100, LO + 0x200);
    assert_eq!(meta.len(), once);
    assert!(matches!(meta.find(LO, LO + size), Found::Partial(_)), "a hole in the fill: partial, never whole");
    assert_eq!(fill_pick(&mut meta, LO, size, 2, 0, 1).1, None);
    // A write after a fill that does not touch it leaves the fill whole (must change nothing).
    let mut other = Pending::default();
    other.add(LO, LO + size, 0);
    other.subtract(LO + size, LO + size + 0x100);
    other.subtract(LO - 0x100, LO);
    assert!(matches!(other.find(LO, LO + size), Found::Whole(_)));
    // Names: the start holes the bind leaves are the metadata's own (the names the image keeps until a clear drops them).
    assert_eq!(name::TARGET_DCC, "target_dcc");
    assert_eq!(name::TARGET_HTILE, "target_htile");
}

/// A D16 depth image read through R16_UNORM is the same depth-family rule as D32 through R32_SFLOAT. Vulkan spec, Formats:
/// VK_FORMAT_D16_UNORM and VK_FORMAT_R16_UNORM are 16-bit unsigned normalized texels; D32_SFLOAT and R32_SFLOAT 32-bit floats.
#[test]
fn d16_over_r16_is_the_depth_family() {
    use vk::{Format as F, ImageAspectFlags as A};
    // Pin the prior values without calling the reference core.
    let d16: &[F] = &[F::D16_UNORM, F::D16_UNORM_S8_UINT];
    let d32: &[F] = &[F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT];
    let ds = A::DEPTH | A::STENCIL;
    for (format, family, aspects) in [
        (F::R16_UNORM, d16, A::COLOR), (F::D16_UNORM, d16, A::DEPTH), (F::D16_UNORM_S8_UINT, d16, ds),
        (F::R32_SFLOAT, d32, A::COLOR), (F::D32_SFLOAT, d32, A::DEPTH), (F::D32_SFLOAT_S8_UINT, d32, ds),
        (F::S8_UINT, &[], A::STENCIL), (F::D24_UNORM_S8_UINT, &[], ds),
        (F::R8_UINT, &[], A::COLOR), (F::R16_SFLOAT, &[], A::COLOR), (F::R8_UNORM, &[], A::COLOR),
    ] {
        assert_eq!(vkformat::depth_family(format), family, "{format:?}");
        assert_eq!(vkformat::image_aspects(format), aspects, "{format:?}");
    }
    assert!(vkformat::depth_family(F::X8_D24_UNORM_PACK32).is_empty());
    // The plane read: an R16_UNORM T# of the image's size over a D16 image reads its depth plane, as R32 does over D32.
    let r16 = plane_tsharp(0x10c7880000, 7);
    assert_eq!(r16.format, F::R16_UNORM);
    let r32 = plane_tsharp(0x10c7880000, 22);
    for d16 in [F::D16_UNORM, F::D16_UNORM_S8_UINT] {
        let img = held(Made::Depth, d16, true);
        assert!(reads_depth_plane(&img, &r16), "{d16:?}");
        assert!(!reads_depth_plane(&img, &r32), "R32 over a 16-bit depth image is no depth read");
        assert!(!reads_depth_plane(&SurfaceFacts { sw_mode: 27, ..img }, &r16));
        assert!(!reads_depth_plane(&SurfaceFacts { width: 1920, ..img }, &r16));
        assert!(!reads_depth_plane(&SurfaceFacts { volume: true, ..img }, &r16));
    }
    for d32 in [F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT] {
        let img = held(Made::Depth, d32, true);
        assert!(reads_depth_plane(&img, &r32) && !reads_depth_plane(&img, &r16), "{d32:?}");
    }
    assert!(!reads_depth_plane(&held(Made::Texture, F::R16_UNORM, true), &r16), "a colour image is no depth plane");
    // The depth twin of a compare read is the same pairing, and a depth bind over an R16 read replaces it for a 16-bit target.
    assert_eq!(depth_twin(F::R16_UNORM), Some(F::D16_UNORM));
    assert_eq!(depth_twin(F::R32_SFLOAT), Some(F::D32_SFLOAT));
    assert_eq!(depth_twin(F::R16_SFLOAT), None);
    let d16 = TargetSpec { format: F::D16_UNORM, ..title_depth() };
    let d16s8 = TargetSpec { format: F::D16_UNORM_S8_UINT, ..title_depth() };
    for t in [d16, d16s8] {
        assert!(holds_depth_plane(&held(Made::Texture, F::R16_UNORM, true), &t));
        assert!(replaces_depth_read(&held(Made::Texture, F::R16_UNORM, false), &t));
        assert!(!replaces_depth_read(&held(Made::Texture, F::R16_UNORM, true), &t), "written: the bytes move through a buffer");
        assert!(!holds_depth_plane(&held(Made::Texture, F::R32_SFLOAT, true), &t));
    }
    assert!(!holds_depth_plane(&held(Made::Texture, F::R16_UNORM, true), &title_depth()));
}

/// A T# of the 256x256 RGBA8 chain of 6 levels viewing `base..=last`: the first level of the mip tail and the layout.
fn chain() -> (u32, NativeLayout) {
    let s = texture_spec(&view_tsharp(6, 0, 5, 1)).unwrap();
    let l = s.layout.unwrap();
    (l.mips.iter().position(|m| m.tail.is_some()).expect("the chain has a tail") as u32, l)
}

/// The view interval: RDNA2 ISA Table 45 BASE_LEVEL (largest mip in the view, bits 111:108) and LAST_LEVEL (smallest, 115:112). A base
/// level in the mip tail ends the interval at the tail block (the tail holds every smaller mip); a 3D T# gives none (the whole slice is
/// read); an empty (LAST < BASE) or out-of-range interval, or a layout the old and the native tiling disagree on, gives none.
#[test]
fn view_fill_gives_the_tail_block_for_a_base_in_the_tail_and_none_for_3d_and_bad_intervals() {
    let (tail, layout) = chain();
    assert!(tail >= 1 && tail < 6);
    let tail_block = 1u64 << layout.block_log2;
    // Every base from the first tail level to the last level: the tail block alone, the levels as the T# names them.
    for base in tail..6u32 {
        let s = texture_spec(&view_tsharp(6, base, 5, 1)).unwrap();
        let v = view_fill(&s).unwrap_or_else(|| panic!("base {base} in the tail"));
        assert_eq!((v.lo, v.hi, v.base_level, v.last_level), (0, tail_block, base, 5), "base {base}");
    }
    // Must change nothing: a base just above the tail ends at that mip's own end, a view of level 0 only is level 0's bytes, the
    // whole chain is the whole slice.
    let above = tail - 1;
    let v = view_fill(&texture_spec(&view_tsharp(6, above, 5, 1)).unwrap()).unwrap();
    let m = &layout.mips[above as usize];
    assert_eq!((v.lo, v.hi), (0, m.offset + ((m.pitch as u64 * m.padded_height as u64) << layout.elem_log2)));
    let v = view_fill(&texture_spec(&view_tsharp(6, 0, 0, 1)).unwrap()).unwrap();
    let m0 = &layout.mips[0];
    assert_eq!((v.lo, v.hi), (m0.offset, m0.offset + ((m0.pitch as u64 * m0.padded_height as u64) << layout.elem_log2)));
    let v = view_fill(&texture_spec(&view_tsharp(6, 0, 5, 1)).unwrap()).unwrap();
    assert_eq!((v.lo, v.hi), (0, layout.slice_size));
    // 3D: a volume has a layout and still no interval (the whole slice is read).
    let vol = texture_spec(&volume(0x1000_0000, 4, 9)).unwrap();
    assert_eq!(vol.dim, Dim::D3);
    assert!(vol.layout.is_ok());
    assert_eq!(view_fill(&vol), None);
    // An empty interval (last below base), a last level past the chain, a layout without the level, another slice size or layers.
    let good = texture_spec(&view_tsharp(6, 1, 5, 1)).unwrap();
    assert!(view_fill(&good).is_some());
    let mut s = good.clone();
    (s.t.base_level, s.t.last_level) = (3, 2);
    assert_eq!(view_fill(&s), None, "empty: last below base");
    let mut s = good.clone();
    s.t.last_level = 6;
    assert_eq!(view_fill(&s), None, "last level past the 6 levels of the resource");
    let mut s = good.clone();
    s.layout.as_mut().unwrap().mips.truncate(3);
    assert_eq!(view_fill(&s), None, "the layout has no level 5");
    let mut s = good.clone();
    s.layout.as_mut().unwrap().slice_size -= 1;
    assert_eq!(view_fill(&s), None, "the old and the native slice differ");
    let mut s = good.clone();
    s.layers = 2;
    assert_eq!(view_fill(&s), None, "another layer count");
    let mut s = good;
    s.layout = Err(Refusal::ThickUnmodeled);
    assert_eq!(view_fill(&s), None, "no layout");
}

/// DB_Z_INFO.MAXMIP (bits 19:16, Mesa gfx103.json; `DB_Z_INFO__MAXMIP_MASK` 0x000F0000 in gc_10_3_0_sh_mask.h) is the levels minus one of
/// the depth surface (covcb2t2m R1): MAXMIP + 1 levels, every one the image holds; a chain longer than the extent holds is
/// `target_mip_chain_past_extent` and one with more than a sample `target_mip_chain_msaa`.
#[test]
fn depth_maxmip_above_zero_is_a_chain_or_a_named_refusal() {
    assert_eq!(name::TARGET_MIP_CHAIN_PAST_EXTENT, "target_mip_chain_past_extent");
    let mut r = Regs::new();
    // D32 float, swizzle mode 24, HTILE on, 1920x1080.
    set(&mut r, 0x28048, 0x10d2_9600);
    set(&mut r, 0x2801C, 1919 | (1079 << 16));
    let zinfo = 0xa000_0183u32;
    set(&mut r, 0x28040, zinfo);
    let one = depth_target_spec(&r).unwrap();
    assert_eq!((one.format, one.width, one.height, one.sw_mode, one.layers), (vk::Format::D32_SFLOAT, 1920, 1080, 24, 1));
    // MAXMIP 1 to 10 is a chain of that many levels plus one (1920 x 1080 has 11), 11 to 15 is past the extent; for every depth format (D16,
    // D32, D32 with stencil), and no other bit of the word moves it.
    for (z, s) in [(0x183u32, 0u32), (0x181, 0), (0x183, 1)] {
        // The planes are proven (`depthproof.rs`: a base is non-zero and on its swizzle block): a stencil plane (DB_STENCIL_INFO bit 0)
        // is bound at its own base register (DB_STENCIL_WRITE_BASE) in its own mode (bits 8:4), 64 KiB aligned and 32 MiB past the
        // depth plane, so the only fault the loop below has is MAXMIP.
        set(&mut r, 0x28044, if s == 1 { s | (24 << 4) } else { s });
        set(&mut r, 0x2804C, 0x10d2_9600 + 0x2_0000);
        for maxmip in 1..16u32 {
            set(&mut r, 0x28040, z | (maxmip << 16));
            let got = depth_target_spec(&r);
            if maxmip <= 10 {
                let t = got.unwrap_or_else(|why| panic!("z {z:#x} stencil {s} maxmip {maxmip}: {why}"));
                assert_eq!((t.levels, t.mip, t.width, t.height), (maxmip + 1, 0, 1920, 1080), "z {z:#x} stencil {s} maxmip {maxmip}");
            } else {
                assert_eq!(got.unwrap_err(), name::TARGET_MIP_CHAIN_PAST_EXTENT, "z {z:#x} stencil {s} maxmip {maxmip}");
            }
        }
        set(&mut r, 0x28040, z);
        assert!(depth_target_spec(&r).is_ok(), "z {z:#x} stencil {s} maxmip 0");
    }
    // Must change nothing: MAXMIP 0 with the fields around bits 19:16 set (bits 15:13 reserved, bit 20 ITERATE_256) is as before.
    set(&mut r, 0x28044, 0);
    set(&mut r, 0x28040, zinfo | (1 << 20));
    assert_eq!(depth_target_spec(&r).unwrap(), one);
}
