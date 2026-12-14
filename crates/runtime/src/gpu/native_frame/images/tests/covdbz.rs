// covdbz: the depth and stencil surface registers at the target decode (`depth_target_spec`, `htile_bind`, the layout rules), every
// value of each field. Sources: Mesa `gfx10.json` and `gfx103.json` (the fields), Linux `gc_10_3_0_sh_mask.h` (the masks), AMD addrlib
// `addrtypes.h` (swizzle mode names), Mesa `ac_descriptors.c` (`ac_init_gfx9_ds_surface`, `ac_set_mutable_ds_surface_fields`: what a driver
// writes into each field).
use super::*;

const DEPTH: u64 = 0x1040_0000_00;
const STENCIL: u64 = 0x1040_8000_00;
/// The guest base `db` gives the stencil plane (and, with no depth plane, the surface).
pub(super) const STENCIL_BASE_OF_DB: u64 = STENCIL;
const META: u64 = 0x1041_0000_00;

/// A 64x64 depth target: `z` is DB_Z_INFO.FORMAT, `stencil` the stencil plane, `htile` TILE_SURFACE_ENABLE; both planes mode 24.
pub(super) fn db(z: u32, stencil: bool, htile: bool) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x2801C, (63 << 16) | 63);
    set(&mut r, 0x28040, z | (24 << 4) | (u32::from(htile) << 29));
    set(&mut r, 0x28044, u32::from(stencil) | (24 << 4));
    set(&mut r, 0x28ABC, 1 << 18);
    for (low, high, base) in [
        (0x28048, 0x28068, DEPTH), (0x28050, 0x28070, DEPTH),
        (0x2804C, 0x2806C, STENCIL), (0x28054, 0x28074, STENCIL),
        (0x28014, 0x28078, META),
    ] {
        set(&mut r, low, (base >> 8) as u32);
        set(&mut r, high, (base >> 40) as u32);
    }
    r
}

fn with_bits(r: &mut Regs, addr: u32, lo: u32, hi: u32, v: u32) {
    let mask = if hi - lo == 31 { u32::MAX } else { ((1u32 << (hi - lo + 1)) - 1) << lo };
    let w = (ctx_reg(r, addr) & !mask) | ((v << lo) & mask);
    set(r, addr, w);
}

/// Exercise every guest format and check the exact holder on a device reporting all formats.
/// The legacy mapping of Z_24 is a separate control.
#[test]
fn covdbz2_depth_format_every_pair_maps_or_is_named() {
    use depth_formats::{DepthConv, DepthOffer, with_made_up_offer};
    use vk::Format as F;
    let mut bound = 0;
    for z in 0..4u32 {
        for stencil in [false, true] {
            let want = match (z, stencil) {
                (0, false) => None,
                (0, true) => Some(F::S8_UINT),
                (1, false) => Some(F::D16_UNORM),
                (1, true) => Some(F::D16_UNORM_S8_UINT),
                (2, false) => Some(F::X8_D24_UNORM_PACK32),
                (2, true) => Some(F::D24_UNORM_S8_UINT),
                (3, false) => Some(F::D32_SFLOAT),
                (3, true) => Some(F::D32_SFLOAT_S8_UINT),
                _ => unreachable!(),
            };
            assert_eq!(format_table::depth_target_pc(z, stencil).ok(), want, "native table z {z} stencil {stencil}");
            // The old table (the direct path reads it) keeps its meaning: Z_24 stays unmapped.
            assert_eq!(format_table::depth_target(z, stencil).ok(), if z == 2 { None } else { want }, "old table z {z} stencil {stencil}");
            let spec = with_made_up_offer(DepthOffer::ALL, || depth_target_spec(&db(z, stencil, false)));
            match (z, stencil) {
                (0, false) => assert_eq!(spec, Err(name::TARGET_UNBOUND)),
                // S8 holds only the stencil plane and takes its base from the stencil registers.
                (0, true) => {
                    let t = spec.unwrap();
                    assert_eq!((t.format, t.guest_format(), t.conv, t.stencil, t.has_depth(), t.base),
                        (F::S8_UINT, F::S8_UINT, DepthConv::Exact, true, false, STENCIL));
                    bound += 1;
                }
                _ => {
                    let t = spec.unwrap_or_else(|e| panic!("z {z} stencil {stencil}: {e}"));
                    assert_eq!((Some(t.format), Some(t.guest_format()), t.conv, t.stencil, t.has_depth()),
                        (want, want, DepthConv::Exact, stencil, true));
                    assert_eq!(t.base, DEPTH);
                    // The guest depth element: 2 bytes for Z_16, 4 for Z_24 (one word) and Z_32_FLOAT.
                    assert_eq!(format_table::target_depth_bytes(t.format), Some(if z == 1 { 2 } else { 4 }));
                    assert!(target_desc(&t, true).is_ok(), "z {z} stencil {stencil}");
                    bound += 1;
                }
            }
        }
    }
    assert_eq!(bound, 7);

    // Decode preserves the guest target under a withheld offer. The real bind refuses it before allocation.
    use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};
    let arena = super::depthslice4::empty();
    let mut images = NativeImages::new();
    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    with_made_up_offer(DepthOffer::NONE, || {
        for (z, stencil) in [(0, true), (1, true), (2, false), (2, true)] {
            let regs = db(z, stencil, false);
            let guest = format_table::depth_target_pc(z, stencil).unwrap();
            assert_eq!(depth_target_spec(&regs).unwrap().guest_format(), guest);
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            assert_eq!(images.bind_depth(&mut io, &regs, false).err(), Some(depth_formats::DEPTH_FORMAT_UNOFFERED),
                "z {z} stencil {stencil}");
        }
    });
    assert!(images.active.surfaces.is_empty());
    assert!(rec.0.is_empty());
}

/// Rows COVDBZ-0002: the held format under made-up device reports (every optional format offered, none, each one missing): the guest format itself
/// where offered, else `depth_format_unoffered`; the formats the engine always made are never refused here. A report is built from the features
/// of each format (`offer_of`), so a format with attachment but no sampled feature is not offered.
#[test]
fn covdbz2_depth_format_every_pair_with_made_up_offers() {
    use vk::Format as F;
    use depth_formats::{DepthConv, DepthOffer, Held, held_with, offer_of, required, DEPTH_FORMAT_UNOFFERED};
    let all = [F::D16_UNORM_S8_UINT, F::X8_D24_UNORM_PACK32, F::D24_UNORM_S8_UINT];
    let report = |offered: &'static [F]| offer_of(move |f| if offered.contains(&f) { required() } else { vk::FormatFeatureFlags::empty() });
    assert_eq!(report(&[F::D16_UNORM_S8_UINT, F::X8_D24_UNORM_PACK32, F::D24_UNORM_S8_UINT]), DepthOffer { s8: false, d32: false, d32_s8: false, ..DepthOffer::ALL });
    assert_eq!(report(&[F::D16_UNORM_S8_UINT, F::X8_D24_UNORM_PACK32, F::D24_UNORM_S8_UINT, F::S8_UINT, F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT]), DepthOffer::ALL);
    assert_eq!(report(&[]), DepthOffer::NONE);
    // A format with the attachment feature alone (no sampling, no transfers) is not offered.
    assert_eq!(offer_of(|_| vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT), DepthOffer::NONE);
    let offers = [
        DepthOffer::ALL, DepthOffer::NONE,
        DepthOffer { d16_s8: false, ..DepthOffer::ALL }, DepthOffer { x8_d24: false, ..DepthOffer::ALL }, DepthOffer { d24_s8: false, ..DepthOffer::ALL },
    ];
    let mut cases = 0;
    for z in 0..4u32 {
        for stencil in [false, true] {
            let Ok(guest) = format_table::depth_target_pc(z, stencil) else { continue };
            for offer in offers {
                let offered = match guest {
                    F::D16_UNORM_S8_UINT => offer.d16_s8,
                    F::X8_D24_UNORM_PACK32 => offer.x8_d24,
                    F::D24_UNORM_S8_UINT => offer.d24_s8,
                    F::S8_UINT => offer.s8,
                    _ => true,
                };
                // Offered: the guest itself. Not offered: the fallback format (covdbz4: D32_SFLOAT holds a 24 or 16 bit unorm, a price named
                // `depth_held_wider`) where this report offers one, else the named stop (the table is `covdbz4_held_every_guest_with_made_up_offers`).
                let got = held_with(guest, &offer);
                if offered {
                    assert_eq!(got, Ok(Held { format: guest, conv: DepthConv::Exact }), "z {z} stencil {stencil} offer {offer:?}");
                } else if offer == DepthOffer::NONE {
                    assert_eq!(got, Err(DEPTH_FORMAT_UNOFFERED), "z {z} stencil {stencil}");
                } else {
                    let held = got.unwrap_or_else(|e| panic!("z {z} stencil {stencil} offer {offer:?}: {e}"));
                    assert_ne!(held.conv, DepthConv::Exact);
                    assert_eq!(depth_formats::guest_of(held.format, held.conv), guest);
                }
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 7 * 5);
    for f in all {
        assert!(held_with(f, &DepthOffer::NONE).is_err());
        assert_eq!(held_with(f, &DepthOffer::ALL), Ok(Held { format: f, conv: DepthConv::Exact }));
    }
    // No device in a unit test: the process offer is empty, so the optional formats stop by name and the always-made ones pass.
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    assert_eq!(depth_formats::current(), DepthOffer::NONE);
    assert_eq!(depth_formats::held(F::D32_SFLOAT_S8_UINT).map(|h| h.format), Ok(F::D32_SFLOAT_S8_UINT));
    assert_eq!(depth_formats::held(F::D16_UNORM).map(|h| h.format), Ok(F::D16_UNORM));
    assert_eq!(depth_formats::held(F::X8_D24_UNORM_PACK32), Err(DEPTH_FORMAT_UNOFFERED));
}

/// Rows COVDBZ-0002, Z_24: the guest word is one 32-bit element (depth unorm in bits 23:0), which Vulkan's depth aspect copy of X8_D24_UNORM_PACK32
/// and of D24_UNORM_S8_UINT moves as 4 bytes (Copies, Table 1); the stencil aspect of the combined one is 1 byte. The guest transfer sites
/// (`guest_depth_bytes`) keep a 24-bit packing unserved, as before.
#[test]
fn covdbz2_z24_word_copies_as_x8_d24() {
    use vk::Format as F;
    use vk::ImageAspectFlags as A;
    assert_eq!(format_table::aspect_bytes(F::X8_D24_UNORM_PACK32, A::DEPTH), Some(4));
    assert_eq!(format_table::aspect_bytes(F::D24_UNORM_S8_UINT, A::DEPTH), Some(4));
    assert_eq!(format_table::aspect_bytes(F::D24_UNORM_S8_UINT, A::STENCIL), Some(1));
    assert_eq!(format_table::aspect_bytes(F::X8_D24_UNORM_PACK32, A::STENCIL), None);
    assert_eq!(format_table::target_depth_bytes(F::X8_D24_UNORM_PACK32), Some(4));
    assert_eq!(format_table::target_depth_bytes(F::D24_UNORM_S8_UINT), Some(4));
    assert_eq!(format_table::guest_depth_bytes(F::X8_D24_UNORM_PACK32), None);
    assert_eq!(format_table::guest_depth_bytes(F::D24_UNORM_S8_UINT), None);
    // A Z_24 target lays its depth plane out as a 4-byte element, the size of a Z_32_FLOAT plane.
    let z24 = depth_target_spec(&db(2, true, false)).unwrap();
    let z32 = depth_target_spec(&db(3, true, false)).unwrap();
    assert_eq!(extent_bytes(&target_desc(&z24, true).unwrap()), extent_bytes(&target_desc(&z32, true).unwrap()));
}

/// Rows COVDBZ-0004 and 0015: SW_MODE 0..31 of the depth plane and of the stencil plane (AMD addrlib `AddrSwizzleMode`): the layout is built for
/// the 14 modes with a pattern table, and every other value (linear without a pitch, 3, 4, 7, 8, 11 to 16, 19, 20, 23, 28 to 31) is refused
/// by the layout rule's own name. The depth plane's size is the 4-byte element's, the stencil plane's the 1-byte element's.
#[test]
fn covdbz_depth_sw_mode_every_value_on_both_planes() {
    const MAPPED: [u32; 14] = [1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 24, 25, 26, 27];
    let mut laid_out = 0;
    for sw in 0..32u32 {
        let mapped = MAPPED.contains(&sw);
        // The depth plane: mode `sw`, stencil plane at the saves' mode 24.
        let mut r = db(3, true, false);
        with_bits(&mut r, 0x28040, 4, 8, sw);
        let z = depth_target_spec(&r).and_then(|t| {
            assert_eq!(t.sw_mode, sw);
            extent_bytes(&target_desc(&t, true)?)
        });
        assert_eq!(z.is_ok(), mapped, "depth plane mode {sw}: {z:?}");
        // The stencil plane: mode `sw`, depth plane at mode 24.
        let mut r = db(3, true, false);
        with_bits(&mut r, 0x28044, 4, 8, sw);
        let sinfo = ctx_reg(&r, 0x28044);
        let s = depth_target_spec(&r).and_then(|t| {
            assert_eq!(t.stencil_sw_mode, sw);
            stencil_bytes(&t, sinfo, t.stencil_base).map(|range| range.len)
        });
        assert_eq!(s.is_ok(), mapped, "stencil plane mode {sw}: {s:?}");
        if let (Ok(z), Ok(s)) = (z, s) {
            assert!(z > 0 && s > 0 && z >= s, "mode {sw}: depth {z} stencil {s}");
            laid_out += 1;
        }
    }
    assert_eq!(laid_out, MAPPED.len());
}

/// Rows COVDBZ-0001 and 0009: DB_DEPTH_VIEW.MIPID (bits 29:26) and DB_Z_INFO.MAXMIP (bits 19:16), every value of each, on the merged tree (the depth mip
/// chains of fixm6dimp: a level view of a chain of MAXMIP + 1 levels). A 64 x 64 surface has a chain of at most 7 levels (Vulkan "Conventional Images":
/// `floor(log2(max(w, h))) + 1`), and the level MIPID must be inside the chain; every other pair is named. MIPID 0 with MAXMIP 0 is the one-level target
/// of the saves, as it was.
#[test]
fn covdbz_depth_mip_every_maxmip_and_mipid() {
    let base = depth_target_spec(&db(3, true, false)).unwrap();
    assert_eq!((base.layers, base.slice, base.slice_count, base.mip, base.levels), (1, 0, 1, 0, 1));
    for maxmip in 0..16u32 {
        for mipid in 0..16u32 {
            let mut r = db(3, true, false);
            with_bits(&mut r, 0x28040, 16, 19, maxmip);
            set(&mut r, 0x28008, mipid << 26);
            let ok = mipid <= maxmip && maxmip <= 6;
            let got = depth_target_spec(&r);
            assert_eq!(got.is_ok(), ok, "maxmip {maxmip} mipid {mipid}: {got:?}");
            if let Ok(t) = got {
                assert_eq!((t.mip, t.levels), (mipid, maxmip + 1), "maxmip {maxmip} mipid {mipid}");
            }
            assert_eq!(depth_target_view(ctx_reg(&r, 0x28008), ctx_reg(&r, 0x28040), ctx_reg(&r, 0x2801C)).is_ok(), ok);
        }
    }
    // Must change nothing: the one-level target is the same spec it was.
    assert_eq!(depth_target_spec(&db(3, true, false)), Ok(base));
}

/// Rows COVDBZ-0005, 0006, 0010 to 0014, 0016, 0017, 0020, 0021, 0027, 0032: the parameters of the card's own compression and HTILE state
/// (Mesa `ac_set_mutable_ds_surface_fields`): every value of each, beside the game's HTILE target, changes neither the target description
/// nor the HTILE binding (base, size, alignment).
#[test]
fn covdbz_htile_fields_change_nothing_in_the_spec_and_the_bind() {
    let base = db(3, true, true);
    let t = depth_target_spec(&base).unwrap();
    assert!(t.compressed && t.stencil_tiled);
    let bind = htile_bind(&base, &t);
    let want = (bind.base, bind.size, bind.pipe_aligned);
    assert_eq!(bind.base, META);
    let fields = [
        (0x28040u32, 9u32, 10u32), (0x28040, 11, 11), (0x28040, 20, 20), (0x28040, 23, 26), (0x28040, 27, 27), (0x28040, 28, 28), (0x28040, 31, 31),
        (0x28044, 9, 10), (0x28044, 11, 11), (0x28044, 20, 20), (0x28044, 27, 27),
        (0x28ABC, 1, 1), (0x28ABC, 16, 16),
    ];
    let mut cases = 0;
    for (addr, lo, hi) in fields {
        for v in 0..(1u32 << (hi - lo + 1)) {
            let mut r = base.clone();
            with_bits(&mut r, addr, lo, hi, v);
            assert_eq!(depth_target_spec(&r), Ok(t), "{addr:#x} {lo}:{hi} value {v}");
            let b = htile_bind(&r, &t);
            assert_eq!((b.base, b.size, b.pipe_aligned), want, "{addr:#x} {lo}:{hi} value {v}");
            cases += 1;
        }
    }
    assert_eq!(cases, 44, "{cases}");
}
