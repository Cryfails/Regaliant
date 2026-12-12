//! fixm6dimp4: the multisample plane move of the depth lend (`plane_msaa.rs`), fourth pass.
//!
//! Pure tests (made-up device reports, G372): the route of every offer, plane, direction, format pair and sample count; the preflight of a lent
//! multisampled plane; a refused export that changes nothing; single-sample swaps that do not change. Device tests (a real device, skipped with
//! the reason printed where it lacks something): the maintenance8 copy and the sample pass move every sample of 2, 4 and 8 samples exactly, the
//! sample index kept; each prints `DEVICE-RUN <device> <route> <samples> <bytes compared>` and fails when no byte was compared.
use super::*;
use crate::gpu::native_frame::images::plane_msaa::{self, Dir, PlaneMsaaOffer, Route};
use crate::gpu::native_frame::issue::arena::Written;
use crate::gpu::native_frame::issue::barrier::VkRecorder;
use crate::gpu::native_frame::issue::seam::fakes::OneRun;
use crate::gpu::native_frame::issue::seam::HoleSink;
use crate::gpu::vk as gvk;
use ash::vk::Handle as _;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use vk::Format as F;

// ---------------------------------------------------------------------------------------------
// The route
// ---------------------------------------------------------------------------------------------

fn offers() -> Vec<(&'static str, PlaneMsaaOffer)> {
    let pass = PlaneMsaaOffer { copy: false, sample_rate: false, stencil_export: false, float32_exact: false, push_descriptor: true, attachment: true };
    vec![
        ("none", PlaneMsaaOffer::NONE),
        ("copy only", PlaneMsaaOffer { copy: true, ..PlaneMsaaOffer::NONE }),
        ("pass", pass),
        ("pass, sample rate", PlaneMsaaOffer { sample_rate: true, ..pass }),
        ("pass, stencil export", PlaneMsaaOffer { stencil_export: true, ..pass }),
        ("pass, float exact", PlaneMsaaOffer { float32_exact: true, ..pass }),
        ("pass, everything", PlaneMsaaOffer { sample_rate: true, stencil_export: true, float32_exact: true, ..pass }),
        ("pass, no push descriptor", PlaneMsaaOffer { push_descriptor: false, float32_exact: true, ..pass }),
        ("pass, no attachment use", PlaneMsaaOffer { attachment: false, float32_exact: true, ..pass }),
        ("copy and pass", PlaneMsaaOffer { copy: true, sample_rate: true, stencil_export: true, float32_exact: true, ..pass }),
    ]
}

/// What `route` says for one case, written out per case rather than computed the same way.
fn expected(offer: &PlaneMsaaOffer, dir: Dir, plane: DsPlane, depth: F, colour: F, samples: u32) -> Result<Route, &'static str> {
    if ![2, 4, 8].contains(&samples) {
        return Err(name::IMAGE_MSAA_COPY);
    }
    let listed = match plane {
        DsPlane::Depth => match depth {
            F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT | F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT => [F::R32_SFLOAT, F::R32_SINT, F::R32_UINT].contains(&colour),
            F::D16_UNORM | F::D16_UNORM_S8_UINT => [F::R16_SFLOAT, F::R16_UNORM, F::R16_SNORM, F::R16_UINT, F::R16_SINT].contains(&colour),
            _ => false,
        },
        DsPlane::Stencil => [F::S8_UINT, F::D16_UNORM_S8_UINT, F::D24_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT].contains(&depth)
            && [F::R8_UINT, F::R8_SINT, F::R8_UNORM, F::R8_SNORM].contains(&colour),
    };
    if !listed {
        return Err(name::IMAGE_MSAA_PLANE_FORMAT);
    }
    if offer.copy && plane == DsPlane::Depth {
        return Ok(Route::Copy);
    }
    if !offer.push_descriptor {
        return Err(name::IMAGE_MSAA_COPY);
    }
    match plane {
        DsPlane::Depth if depth != F::D32_SFLOAT && depth != F::D32_SFLOAT_S8_UINT => Err(name::IMAGE_MSAA_PLANE_UNORM),
        DsPlane::Depth if dir == Dir::Import => Err(name::IMAGE_MSAA_PLANE_DEPTH),
        DsPlane::Depth if !offer.float32_exact => Err(name::IMAGE_MSAA_PLANE_FLOAT),
        DsPlane::Depth if !offer.attachment => Err(name::IMAGE_MSAA_PLANE_ATTACHMENT),
        DsPlane::Depth => Ok(Route::Pass { sample_rate: offer.sample_rate, stencil_ref: false }),
        DsPlane::Stencil if colour != F::R8_UINT => Err(name::IMAGE_MSAA_PLANE_CONVERSION),
        DsPlane::Stencil if !offer.attachment => Err(name::IMAGE_MSAA_PLANE_ATTACHMENT),
        DsPlane::Stencil => Ok(Route::Pass { sample_rate: offer.sample_rate, stencil_ref: dir == Dir::Import && offer.stencil_export }),
    }
}

/// -01..-06, -09, -10: every offer against every direction, plane, depth format, colour format and sample count (1 and 16 included).
#[test]
fn fixm6dimp4_route_covers_every_offer_format_plane_and_count() {
    let depths = [F::D16_UNORM, F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT, F::D16_UNORM_S8_UINT, F::D24_UNORM_S8_UINT, F::S8_UINT];
    let colours = [F::R32_SFLOAT, F::R32_SINT, F::R32_UINT, F::R16_SFLOAT, F::R16_UNORM, F::R16_SNORM, F::R16_UINT, F::R16_SINT,
        F::R8_UINT, F::R8_SINT, F::R8_UNORM, F::R8_SNORM, F::R8G8_UNORM, F::R8G8B8A8_UNORM];
    let mut seen = std::collections::BTreeMap::<&'static str, u32>::new();
    let mut routes = 0u32;
    for (what, offer) in offers() {
        for dir in [Dir::Export, Dir::Import] {
            for plane in [DsPlane::Depth, DsPlane::Stencil] {
                for depth in depths {
                    for colour in colours {
                        for samples in [1, 2, 4, 8, 16] {
                            let got = plane_msaa::route(offer, dir, plane, depth, colour, samples);
                            assert_eq!(got, expected(&offer, dir, plane, depth, colour, samples), "{what} {dir:?} {plane:?} {depth:?} {colour:?} {samples}");
                            match got {
                                Ok(_) => routes += 1,
                                Err(why) => *seen.entry(why).or_default() += 1,
                            }
                        }
                    }
                }
            }
        }
    }
    // Every name of the piece is reached by some case, and routes exist.
    for why in [name::IMAGE_MSAA_COPY, name::IMAGE_MSAA_PLANE_FORMAT, name::IMAGE_MSAA_PLANE_FLOAT, name::IMAGE_MSAA_PLANE_UNORM,
        name::IMAGE_MSAA_PLANE_DEPTH, name::IMAGE_MSAA_PLANE_ATTACHMENT, name::IMAGE_MSAA_PLANE_CONVERSION] {
        assert!(seen.contains_key(why), "no case reaches {why}");
    }
    assert!(routes > 0);
}

/// The cases a game reaches, spelled out (not computed from the rule): D32 and D32S8 depth, the stencil byte, a 16-bit depth, a bad pair.
#[test]
fn fixm6dimp4_route_spelled_out_cases() {
    let all = PlaneMsaaOffer { copy: true, sample_rate: true, stencil_export: true, float32_exact: true, push_descriptor: true, attachment: true };
    let pass = PlaneMsaaOffer { copy: false, ..all };
    let r = plane_msaa::route;
    // The copy serves every listed depth pair, both ways, at 2, 4 and 8 samples; the stencil plane never takes it.
    for samples in [2, 4, 8] {
        for (depth, colour) in [(F::D32_SFLOAT, F::R32_UINT), (F::D32_SFLOAT_S8_UINT, F::R32_SFLOAT), (F::D16_UNORM, F::R16_UNORM), (F::D16_UNORM_S8_UINT, F::R16_SINT)] {
            for dir in [Dir::Export, Dir::Import] {
                assert_eq!(r(all, dir, DsPlane::Depth, depth, colour, samples), Ok(Route::Copy), "{depth:?} {colour:?} {samples}");
            }
        }
        assert_eq!(r(all, Dir::Export, DsPlane::Stencil, F::D32_SFLOAT_S8_UINT, F::R8_UINT, samples), Ok(Route::Pass { sample_rate: true, stencil_ref: false }));
        assert_eq!(r(all, Dir::Import, DsPlane::Stencil, F::D32_SFLOAT_S8_UINT, F::R8_UINT, samples), Ok(Route::Pass { sample_rate: true, stencil_ref: true }));
        assert_eq!(r(all, Dir::Import, DsPlane::Stencil, F::D32_SFLOAT_S8_UINT, F::R8_SNORM, samples), Err(name::IMAGE_MSAA_PLANE_CONVERSION), "a format only the copy could serve");
        let no_push = PlaneMsaaOffer { push_descriptor: false, ..all };
        assert_eq!(r(no_push, Dir::Export, DsPlane::Stencil, F::D32_SFLOAT_S8_UINT, F::R8_UINT, samples), Err(name::IMAGE_MSAA_COPY));
        assert_eq!(r(no_push, Dir::Export, DsPlane::Depth, F::D32_SFLOAT_S8_UINT, F::R32_UINT, samples), Ok(Route::Copy), "the depth copy needs no pass");
    }
    // The pass: a float depth export and the stencil byte both ways, with the device's own sample-rate and stencil-export offers.
    assert_eq!(r(pass, Dir::Export, DsPlane::Depth, F::D32_SFLOAT, F::R32_SFLOAT, 4), Ok(Route::Pass { sample_rate: true, stencil_ref: false }));
    assert_eq!(r(pass, Dir::Export, DsPlane::Stencil, F::D32_SFLOAT_S8_UINT, F::R8_UINT, 8), Ok(Route::Pass { sample_rate: true, stencil_ref: false }));
    assert_eq!(r(pass, Dir::Import, DsPlane::Stencil, F::D32_SFLOAT_S8_UINT, F::R8_UINT, 2), Ok(Route::Pass { sample_rate: true, stencil_ref: true }));
    let bits = PlaneMsaaOffer { sample_rate: false, stencil_export: false, ..pass };
    assert_eq!(r(bits, Dir::Import, DsPlane::Stencil, F::D32_SFLOAT_S8_UINT, F::R8_UINT, 2), Ok(Route::Pass { sample_rate: false, stencil_ref: false }));
    // What the pass never does, each by its own name.
    assert_eq!(r(pass, Dir::Import, DsPlane::Depth, F::D32_SFLOAT, F::R32_SFLOAT, 4), Err(name::IMAGE_MSAA_PLANE_DEPTH));
    assert_eq!(r(pass, Dir::Export, DsPlane::Depth, F::D16_UNORM, F::R16_UNORM, 4), Err(name::IMAGE_MSAA_PLANE_UNORM));
    assert_eq!(r(pass, Dir::Import, DsPlane::Depth, F::D16_UNORM, F::R16_UINT, 4), Err(name::IMAGE_MSAA_PLANE_UNORM));
    assert_eq!(r(PlaneMsaaOffer { float32_exact: false, ..pass }, Dir::Export, DsPlane::Depth, F::D32_SFLOAT, F::R32_UINT, 4), Err(name::IMAGE_MSAA_PLANE_FLOAT));
    assert_eq!(r(pass, Dir::Export, DsPlane::Stencil, F::D32_SFLOAT_S8_UINT, F::R8_UNORM, 4), Err(name::IMAGE_MSAA_PLANE_CONVERSION));
    // A pair Vulkan does not list, a count the layout does not model, and a device with nothing.
    assert_eq!(r(all, Dir::Export, DsPlane::Depth, F::D32_SFLOAT, F::R8G8B8A8_UNORM, 4), Err(name::IMAGE_MSAA_PLANE_FORMAT));
    assert_eq!(r(all, Dir::Export, DsPlane::Depth, F::D32_SFLOAT, F::R16_UNORM, 4), Err(name::IMAGE_MSAA_PLANE_FORMAT));
    assert_eq!(r(all, Dir::Export, DsPlane::Depth, F::D32_SFLOAT, F::R32_SFLOAT, 16), Err(name::IMAGE_MSAA_COPY));
    assert_eq!(r(all, Dir::Export, DsPlane::Depth, F::D32_SFLOAT, F::R32_SFLOAT, 1), Err(name::IMAGE_MSAA_COPY));
    assert_eq!(r(PlaneMsaaOffer::NONE, Dir::Export, DsPlane::Depth, F::D32_SFLOAT, F::R32_SFLOAT, 4), Err(name::IMAGE_MSAA_COPY));
}

/// A made-up device report gives the offer: nothing keyed to a name, a vendor or a driver, only to what it offers.
#[test]
fn fixm6dimp4_the_offer_is_only_the_device_report() {
    use crate::gpu::offer::Report;
    let nothing = Report::nothing();
    assert_eq!(PlaneMsaaOffer::of_report(&nothing, true), PlaneMsaaOffer { attachment: true, ..PlaneMsaaOffer::NONE });
    let everything = Report::everything();
    let offered = PlaneMsaaOffer::of_report(&everything, true);
    assert_eq!(offered.copy, everything.depth_color_copy());
    assert_eq!(offered.sample_rate, everything.features.sample_rate_shading);
    assert_eq!(offered.stencil_export, everything.extensions.contains("VK_EXT_shader_stencil_export"));
    assert_eq!(offered.push_descriptor, everything.limits.max_push_descriptors >= 1);
    // The device's name is the log line's only: another name, the same offer.
    let renamed = Report { name: "another".into(), ..everything.clone() };
    assert_eq!(PlaneMsaaOffer::of_report(&renamed, true), offered);
    // One feature at a time.
    let mut r = nothing.clone();
    r.features.sample_rate_shading = true;
    assert!(PlaneMsaaOffer::of_report(&r, false).sample_rate);
    r.limits.shader_float_controls = [2, 0, 0, 0, 0];
    assert!(!PlaneMsaaOffer::of_report(&r, false).float32_exact, "both the signed zero and the denormal masks are asked");
    r.limits.shader_float_controls = [2, 2, 0, 0, 0];
    assert!(PlaneMsaaOffer::of_report(&r, false).float32_exact);
    r.limits.max_push_descriptors = 32;
    assert!(PlaneMsaaOffer::of_report(&r, false).push_descriptor);
}

// ---------------------------------------------------------------------------------------------
// The preflight of a lent multisampled plane
// ---------------------------------------------------------------------------------------------

const DEPTH: u64 = 0x1040_0000_00;
const STENCIL: u64 = 0x1040_8000_00;
const META: u64 = 0x1041_0000_00;
const DEPTH_IMAGE: u64 = 0x11;
const COLOUR_IMAGE: u64 = 0x22;

fn db(z: u32, htile: bool, meta: u64) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x2801C, (63 << 16) | 63);
    set(&mut r, 0x28040, z | (24 << 4) | (u32::from(htile) << 29));
    set(&mut r, 0x28044, 24 << 4);
    set(&mut r, 0x28ABC, 1 << 18);
    for (low, high, base) in [(0x28048, 0x28068, DEPTH), (0x28050, 0x28070, DEPTH), (0x2804C, 0x2806C, STENCIL), (0x28054, 0x28074, STENCIL), (0x28014, 0x28078, meta)] {
        set(&mut r, low, (base >> 8) as u32);
        set(&mut r, high, (base >> 40) as u32);
    }
    r
}

struct Store(ManuallyDrop<NativeImages>);
impl Deref for Store {
    type Target = NativeImages;
    fn deref(&self) -> &NativeImages { &self.0 }
}
impl DerefMut for Store {
    fn deref_mut(&mut self) -> &mut NativeImages { &mut self.0 }
}

/// A store (fake image handles, never dropped) whose depth image of `samples` samples was exported to the colour image of the T# (`code`: 22 R32_FLOAT,
/// 7 R16_UNORM) and lent.
fn exported(z: u32, code: u32, samples: u32, colour_samples: u32, offer: PlaneMsaaOffer, unrestricted: bool) -> (Store, TargetSpec, DepthLayout) {
    let r = db(z, true, META);
    let mut t = depth_target_spec(&r).unwrap();
    let meta = t.compressed.then(|| htile_bind(&r, &t));
    let proof = DepthLayout::for_target(&t, meta.as_ref(), None).unwrap();
    t.samples = samples;
    let desc = target_desc(&t, true).unwrap();
    let layout = NativeLayout::for_game(&desc).unwrap();
    let mut depth = refill::entry(t.base, layout, t.format, Made::Depth, 1, t.layers);
    (depth.width, depth.height, depth.samples, depth.aspect) = (t.width, t.height, samples, vkformat::image_aspects(t.format));
    depth.depth_layout = Some(proof);
    depth.image = vk::Image::from_raw(DEPTH_IMAGE);
    let tex = texture_spec(&[
        (DEPTH >> 8) as u32, ((DEPTH >> 40) as u32 & 0xff) | (code << 20) | (3 << 30),
        15 | (63 << 14) | (1 << 31), 4 | (5 << 3) | (6 << 6) | (7 << 9) | (24 << 20) | (9 << 28), 0, 0, 0, 0,
    ]).unwrap();
    let mut colour = refill::entry(DEPTH, tex.layout.unwrap(), tex.format, Made::Texture, 1, t.layers);
    (colour.width, colour.height, colour.native_made, colour.samples) = (64, 64, true, colour_samples);
    colour.image = vk::Image::from_raw(COLOUR_IMAGE);
    let mut im = Store(ManuallyDrop::new(NativeImages::new()));
    im.refills.transfer_caps = Some(TransferCaps::of_device(unrestricted));
    im.refills.plane_msaa = Some(offer);
    im.surf_insert(DEPTH, colour);
    im.lend_depth(DEPTH, depth);
    (im, t, proof)
}

/// -07: a lent multisampled depth image is taken back where the colour image has its sample count (4 and 4), not where it does not (1 and 4).
#[test]
fn fixm6dimp4_a_lent_msaa_htile_depth_image_is_taken_back() {
    let copy = PlaneMsaaOffer { copy: true, ..PlaneMsaaOffer::NONE };
    for samples in [2, 4, 8] {
        let (im, t, proof) = exported(3, 22, samples, samples, copy, true);
        assert_eq!(im.depth_bindings.lent.len(), 1, "{samples} samples");
        assert!(im.lend_matches(&t, proof, DEPTH, &im.active.surfaces[&DEPTH]), "lent back at {samples} and {samples}");
        let (im, t, proof) = exported(3, 22, samples, 1, copy, true);
        assert!(!im.lend_matches(&t, proof, DEPTH, &im.active.surfaces[&DEPTH]), "a one-sample colour image is not the lent image's plane at {samples}");
    }
}

/// -05, -10: the import's preflight by offer. The copy route passes (D32 needs the device's unrestricted-depth offer, as at one sample); no route keeps
/// `image_msaa_copy_unserved`; the pass names what it cannot do; a count the layout does not model is the old name.
#[test]
fn fixm6dimp4_the_msaa_import_preflight_names_its_route() {
    let copy = PlaneMsaaOffer { copy: true, ..PlaneMsaaOffer::NONE };
    let pass = PlaneMsaaOffer { copy: false, sample_rate: true, stencil_export: true, float32_exact: true, push_descriptor: true, attachment: true };
    for (z, code, what) in [(3, 22, "D32"), (1, 7, "D16")] {
        for (offer, unrestricted, want) in [
            (PlaneMsaaOffer::NONE, true, Err(name::IMAGE_MSAA_COPY)),
            (copy, true, Ok(())),
            (pass, true, Err(if z == 3 { name::IMAGE_MSAA_PLANE_DEPTH } else { name::IMAGE_MSAA_PLANE_UNORM })),
        ] {
            let (im, t, proof) = exported(z, code, 4, 4, offer, unrestricted);
            assert_eq!(im.preflight_imports(&t, proof), want, "{what} offer {offer:?}");
        }
        // The copy route into a D32 image keeps the earlier range refusal (after the multisample check, so the order of refusals is unchanged).
        let (im, t, proof) = exported(z, code, 4, 4, copy, false);
        assert_eq!(im.preflight_imports(&t, proof), if z == 3 { Err(IMAGE_REFILL_DEPTH_RANGE) } else { Ok(()) }, "{what} without the unrestricted offer");
        let (im, t, proof) = exported(z, code, 4, 4, PlaneMsaaOffer::NONE, false);
        assert_eq!(im.preflight_imports(&t, proof), Err(name::IMAGE_MSAA_COPY), "{what}: no route is reported before the range");
    }
    // 16 samples is no count the layout models.
    let (im, t, proof) = exported(3, 22, 16, 16, copy, true);
    assert_eq!(im.preflight_imports(&t, proof), Err(name::IMAGE_MSAA_COPY));
}

/// -12 (must change nothing): at one sample the offer is never asked, whatever it is.
#[test]
fn fixm6dimp4_single_sample_swap_is_unchanged() {
    for (_, offer) in offers() {
        for (z, code) in [(3, 22), (1, 7)] {
            let (im, t, proof) = exported(z, code, 1, 1, offer, true);
            assert_eq!(im.preflight_imports(&t, proof), Ok(()), "z {z} offer {offer:?}");
        }
    }
    assert_eq!(plane_msaa::route(PlaneMsaaOffer { copy: true, ..PlaneMsaaOffer::NONE }, Dir::Export, DsPlane::Depth, F::D32_SFLOAT, F::R32_SFLOAT, 1), Err(name::IMAGE_MSAA_COPY),
        "a one-sample plane is never a route of this module: the buffer route keeps it");
}

/// A recorder that records nothing and counts: a refusal must not reach it.
#[derive(Default)]
struct Count {
    uses: u32,
    cmds: u32,
}

impl Recorder for Count {
    fn cmd(&mut self) -> vk::CommandBuffer {
        self.cmds += 1;
        vk::CommandBuffer::null()
    }
    fn buffer_use(&mut self, _b: BufRef, _u: Use) {}
    fn image_use(&mut self, _image: vk::Image, _aspect: vk::ImageAspectFlags, _u: Use) {
        self.uses += 1;
    }
    fn cp_write(&mut self, _dst: BufRef, _words: &[u32]) -> Result<(), &'static str> { Err("no_device") }
    fn cp_copy(&mut self, _src: BufRef, _dst: BufRef) -> Result<(), &'static str> { Err("no_device") }
    fn cp_fill(&mut self, _dst: BufRef, _value: u32) -> Result<(), &'static str> { Err("no_device") }
    fn read_back(&mut self, _src: BufRef, _out: &mut [u8]) -> Result<(), &'static str> { Err("no_device") }
}

struct Sink;
impl HoleSink for Sink {
    fn hole(&mut self, _h: Hole) {}
}

/// -10: an export with no route (or none for its pair) is refused by name before anything is taken: the depth image is still the surface, no
/// command was recorded, the ledger's rows and the graveyard are as they were.
#[test]
fn fixm6dimp4_a_refused_msaa_export_changes_nothing() {
    let pass = PlaneMsaaOffer { copy: false, sample_rate: true, stencil_export: true, float32_exact: false, push_descriptor: true, attachment: true };
    for (offer, want) in [
        (PlaneMsaaOffer::NONE, name::IMAGE_MSAA_COPY),
        (pass, name::IMAGE_MSAA_PLANE_FLOAT),
    ] {
        let r = db(3, true, META);
        let t = depth_target_spec(&r).unwrap();
        let desc = target_desc(&t, true).unwrap();
        let layout = NativeLayout::for_game(&desc).unwrap();
        let mut depth = refill::entry(t.base, layout, t.format, Made::Depth, 1, t.layers);
        (depth.width, depth.height, depth.samples, depth.aspect, depth.image) = (t.width, t.height, 4, vkformat::image_aspects(t.format), vk::Image::from_raw(DEPTH_IMAGE));
        let meta = t.compressed.then(|| htile_bind(&r, &t));
        depth.depth_layout = Some(DepthLayout::for_target(&t, meta.as_ref(), None).unwrap());
        let mut im = Store(ManuallyDrop::new(NativeImages::new()));
        im.refills.plane_msaa = Some(offer);
        im.surf_insert(DEPTH, depth);
        let words = [(DEPTH >> 8) as u32, ((DEPTH >> 40) as u32 & 0xff) | (22 << 20) | (3 << 30), 15 | (63 << 14) | (1 << 31),
            4 | (5 << 3) | (6 << 6) | (7 << 9) | (24 << 20) | (9 << 28), 0, 0, 0, 0];
        let spec = TextureSpec { dim: Dim::D2Msaa, samples: 4, ..texture_spec(&words).unwrap() };
        let (arena, mut rec, mut sink) = (OneRun { base: 0x1000_0000, bytes: Vec::new(), save_holes: Vec::new() }, Count::default(), Sink);
        let before = (im.active.surfaces[&DEPTH].image, im.active.surfaces[&DEPTH].made, im.active.surfaces.len(), im.retirement.graveyard.len(), im.contents.grown);
        let result = im.depth_plane_to_colour(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, &spec);
        assert_eq!(result, Err(want), "offer {offer:?}");
        let after = (im.active.surfaces[&DEPTH].image, im.active.surfaces[&DEPTH].made, im.active.surfaces.len(), im.retirement.graveyard.len(), im.contents.grown);
        assert_eq!(before, after, "a refused swap changes nothing");
        assert_eq!((rec.uses, rec.cmds), (0, 0), "and records nothing");
    }
}

// ---------------------------------------------------------------------------------------------
// The device: the copy and the pass move every sample
// ---------------------------------------------------------------------------------------------

const W: u32 = 37;
const H: u32 = 19;
const LAYERS: u32 = 2;
const SENTINEL: u8 = 0xcd;

/// A host-visible buffer with a device address.
struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    addr: u64,
    size: usize,
}

impl Buf {
    fn new(size: usize, fill: u8) -> Buf {
        let c = gvk::ctx();
        let (buf, mem, ptr) = c.host_buffer(size as u64, vk::BufferUsageFlags::STORAGE_BUFFER).expect("host buffer");
        unsafe { std::ptr::write_bytes(ptr, fill, size) };
        Buf { buf, mem, ptr, addr: c.buffer_address(buf), size }
    }

    fn write(&self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= self.size);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(at), bytes.len()) };
    }

    fn read(&self) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }.to_vec()
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        let c = gvk::ctx();
        unsafe {
            c.device.unmap_memory(self.mem);
            c.device.destroy_buffer(self.buf, None);
            c.device.free_memory(self.mem, None);
        }
    }
}

/// One image with its memory and views.
struct Img {
    image: vk::Image,
    mem: vk::DeviceMemory,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    views: Vec<vk::ImageView>,
    /// The storage view of the whole array (a colour image the msaa kernels fill and read).
    storage: Option<vk::ImageView>,
}

impl Img {
    fn make(format: vk::Format, samples: u32, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> Result<Img, String> {
        let c = gvk::ctx();
        let aspect = vkformat::image_aspects(format);
        unsafe {
            let ci = vk::ImageCreateInfo::default().flags(flags).image_type(vk::ImageType::TYPE_2D).format(format)
                .extent(vk::Extent3D { width: W, height: H, depth: 1 }).mip_levels(1).array_layers(LAYERS)
                .samples(vk::SampleCountFlags::from_raw(samples)).tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED);
            let image = c.device.create_image(&ci, None).map_err(|e| format!("vkCreateImage {format:?} x{samples}: {e}"))?;
            let req = c.device.get_image_memory_requirements(image);
            let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local memory type")?;
            let mem = c.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).map_err(|e| format!("vkAllocateMemory: {e}"))?;
            c.device.bind_image_memory(image, mem, 0).map_err(|e| format!("vkBindImageMemory: {e}"))?;
            Ok(Img { image, mem, format, aspect, views: Vec::new(), storage: None })
        }
    }

    /// A 2D view of one layer: the aspect named (a depth image's views each take one aspect).
    fn layer_view(&mut self, aspect: vk::ImageAspectFlags, layer: u32) -> vk::ImageView {
        let c = gvk::ctx();
        let vi = vk::ImageViewCreateInfo::default().image(self.image).view_type(vk::ImageViewType::TYPE_2D).format(self.format)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: layer, layer_count: 1 });
        let v = unsafe { c.device.create_image_view(&vi, None) }.expect("view");
        self.views.push(v);
        v
    }

    fn layer_views(&mut self, aspect: vk::ImageAspectFlags) -> Vec<vk::ImageView> {
        (0..LAYERS).map(|l| self.layer_view(aspect, l)).collect()
    }

    fn storage_view(&mut self) {
        let c = gvk::ctx();
        let key = msaaimg::storage_key(self.format, LAYERS).expect("storage key");
        let vi = vk::ImageViewCreateInfo::default().image(self.image).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(vk::Format::from_raw(key.format))
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: LAYERS });
        let v = unsafe { c.device.create_image_view(&vi, None) }.expect("storage view");
        self.views.push(v);
        self.storage = Some(v);
    }

    fn side(&self) -> plane_msaa::Side {
        plane_msaa::Side { image: self.image, aspect: self.aspect, width: W, height: H, layers: LAYERS }
    }
}

impl Drop for Img {
    fn drop(&mut self) {
        let c = gvk::ctx();
        unsafe {
            for v in &self.views {
                c.device.destroy_image_view(*v, None);
            }
            crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, self.image);
            c.device.free_memory(self.mem, None);
        }
    }
}

struct Dev {
    rec: VkRecorder,
    name: String,
    offer: PlaneMsaaOffer,
    _one: crate::mem::test_state::GroupGuard,
}

static COMPARED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn dev(what: &str) -> Option<Dev> {
    let one = crate::mem::test_state::DEVICE.lock();
    if let Err(e) = gvk::init() {
        eprintln!("{what} skipped: no Vulkan device ({e})");
        return None;
    }
    let rec = match VkRecorder::new(Vec::new(), Arc::new(Written::default())) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{what} skipped: no recorder ({e})");
            return None;
        }
    };
    let c = gvk::ctx();
    let props = unsafe { c.instance.get_physical_device_properties(c.pdev) };
    let name = props.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if !msaaimg::available() {
        eprintln!("{what} skipped: the engine's multisampled image kernels are unavailable on {name}");
        return None;
    }
    COMPARED.store(0, std::sync::atomic::Ordering::SeqCst);
    let offer = PlaneMsaaOffer::of_device();
    eprintln!("{what}: device {name}, offer {offer:?}");
    Some(Dev { rec, name, offer, _one: one })
}

/// A multisampled colour image the kernels fill and read, or why the device lists none.
fn colour_image(format: vk::Format, samples: u32) -> Result<Img, String> {
    let c = gvk::ctx();
    let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features;
    let attach = features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT);
    let uint = msaaimg::uint_format(format_table::aspect_bytes(format, vk::ImageAspectFlags::COLOR).unwrap()).is_some();
    let shape = msaaimg::shape(samples, false, false, attach, c.storage_image_multisample, uint, |u, f| msaaimg::sample_counts(format, u, f)).map_err(|e| e.to_string())?;
    shape.offer.contents.map_err(|e| e.to_string())?;
    let mut img = Img::make(format, samples, shape.usage, shape.flags)?;
    img.storage_view();
    Ok(img)
}

/// A multisampled depth image of `format`, or why the device lists none.
fn depth_image(format: vk::Format, samples: u32) -> Result<Img, String> {
    let usage = msaaimg::usage_ms(true, false, false);
    if !msaaimg::sample_counts(format, usage, msaaimg::create_flags(true, false, false)).contains(vk::SampleCountFlags::from_raw(samples)) {
        return Err(format!("the device lists no {samples}-sample {format:?} image"));
    }
    Img::make(format, samples, usage, msaaimg::create_flags(true, false, false))
}

fn plane_bytes(texel: usize) -> usize {
    (W * H) as usize * texel
}

fn region_of(samples: u32, elem_log2: u32) -> (usize, usize) {
    let stride = msaaimg::plane_stride(W, H, elem_log2) as usize;
    (stride, stride * samples as usize + 16)
}

/// The planes of both layers of a colour image: sample `s` of layer `l`, texel `i`. 32-bit: a float in [0, 1) with, at texel 0 of the even samples,
/// -0.0 and at texel 1 a denormal (a copy keeps every bit; a pass keeps them only with `float32_exact`). 8-bit: a byte using every bit.
fn pattern(texel: usize, samples: u32, specials: bool) -> Vec<u8> {
    let elem_log2 = texel.trailing_zeros();
    let (stride, region) = region_of(samples, elem_log2);
    let mut out = vec![SENTINEL; region * LAYERS as usize];
    for l in 0..LAYERS as usize {
        for s in 0..samples as usize {
            for i in 0..(W * H) as usize {
                let at = l * region + s * stride + i * texel;
                if texel == 4 {
                    let v = if specials && i == 0 && s % 2 == 0 {
                        (-0.0f32).to_bits()
                    } else if specials && i == 1 {
                        1 + s as u32
                    } else {
                        ((((l * 8 + s) * 1024 + (i % 1024)) as f32) / 65536.0).to_bits()
                    };
                    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
                } else {
                    for b in 0..texel {
                        out[at + b] = ((i * 7 + s * 31 + l * 13 + b * 101 + 1) & 0xff) as u8;
                    }
                }
            }
        }
    }
    out
}

fn first_difference(got: &[u8], want: &[u8], samples: u32, texel: usize) -> Option<String> {
    let elem_log2 = texel.trailing_zeros();
    let (stride, region) = region_of(samples, elem_log2);
    for l in 0..LAYERS as usize {
        for s in 0..samples as usize {
            let a = l * region + s * stride;
            let b = a + plane_bytes(texel);
            if let Some(i) = got[a..b].iter().zip(&want[a..b]).position(|(x, y)| x != y) {
                let t = i / texel;
                return Some(format!("layer {l} sample {s} texel ({}, {}) byte {}: got {:#04x}, want {:#04x}", t % W as usize, t / W as usize, i % texel, got[a + i], want[a + i]));
            }
        }
    }
    COMPARED.fetch_add((LAYERS as usize * samples as usize * plane_bytes(texel)) as u64, std::sync::atomic::Ordering::SeqCst);
    None
}

impl Dev {
    fn jobs(img: &Img, samples: u32, elem_log2: u32, buf: &Buf, region: usize) -> Vec<msaaimg::Job> {
        let stride = msaaimg::plane_stride(W, H, elem_log2);
        (0..LAYERS).map(|layer| msaaimg::Job {
            view: img.storage.unwrap(), addr: buf.addr + (layer as usize * region) as u64, width: W, height: H, frags: samples, elem_log2, layer, stride,
        }).collect()
    }

    /// The colour image gets `bytes` (the kernel's planes).
    fn fill(&mut self, img: &Img, samples: u32, texel: usize, bytes: &[u8]) {
        let elem_log2 = texel.trailing_zeros();
        let (_, region) = region_of(samples, elem_log2);
        let buf = Buf::new(bytes.len(), SENTINEL);
        buf.write(0, bytes);
        self.rec.image_use(img.image, vk::ImageAspectFlags::COLOR, Use::Write);
        msaaimg::record(self.rec.cmd(), &Self::jobs(img, samples, elem_log2, &buf, region), false).expect("store kernel");
        self.rec.submit_wait().expect("submit");
    }

    /// The colour image's planes, read through the load kernel.
    fn read(&mut self, img: &Img, samples: u32, texel: usize) -> Vec<u8> {
        let elem_log2 = texel.trailing_zeros();
        let (_, region) = region_of(samples, elem_log2);
        let buf = Buf::new(region * LAYERS as usize, SENTINEL);
        self.rec.image_use(img.image, vk::ImageAspectFlags::COLOR, Use::Write);
        msaaimg::record(self.rec.cmd(), &Self::jobs(img, samples, elem_log2, &buf, region), true).expect("load kernel");
        self.rec.submit_wait().expect("submit");
        buf.read()
    }

    fn ran(&self, what: &str, route: &str, samples: u32) {
        let compared = COMPARED.swap(0, std::sync::atomic::Ordering::SeqCst);
        assert!(compared > 0, "{what}: no byte was compared");
        eprintln!("DEVICE-RUN {} {route} {samples} samples {compared} bytes compared ({what})", self.name);
    }
}

/// The maintenance8 copy: colour -> depth -> colour for the depth plane of D32S8 (R32_UINT and R32_SFLOAT, -0.0 and a denormal among the values), every
/// sample, both layers. The stencil plane does not take the copy (`plane_msaa.rs`, "The stencil copy").
#[test]
fn fixm6dimp4_device_copy_route_round_trips_every_sample() {
    let what = "fixm6dimp4_device_copy_route_round_trips_every_sample";
    let Some(mut d) = dev(what) else { return };
    if !d.offer.copy {
        eprintln!("{what} skipped: {} does not enable VK_KHR_maintenance8 (the copy route is not offered)", d.name);
        return;
    }
    let errors = gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed);
    let mut ran = Vec::new();
    for samples in [2u32, 4, 8] {
        let Ok(depth) = depth_image(F::D32_SFLOAT_S8_UINT, samples) else {
            eprintln!("{what}: no {samples}-sample D32S8 image here; skipped");
            continue;
        };
        for (plane, colour_format, texel) in [(DsPlane::Depth, F::R32_UINT, 4usize), (DsPlane::Depth, F::R32_SFLOAT, 4)] {
            let (Ok(src), Ok(back)) = (colour_image(colour_format, samples), colour_image(colour_format, samples)) else {
                eprintln!("{what}: no {samples}-sample {colour_format:?} storage image here; skipped");
                continue;
            };
            let want = pattern(texel, samples, true);
            d.fill(&src, samples, texel, &want);
            let route = plane_msaa::route(d.offer, Dir::Import, plane, F::D32_SFLOAT_S8_UINT, colour_format, samples).expect("the copy route");
            assert_eq!(route, Route::Copy);
            eprintln!("{what}: {samples} samples {plane:?} {colour_format:?}: import copy");
            plane_msaa::record_copy(&mut d.rec, Dir::Import, plane, &depth.side(), &src.side()).expect("import copy");
            d.rec.submit_wait().expect("submit after the import copy");
            eprintln!("{what}: {samples} samples {plane:?} {colour_format:?}: export copy");
            plane_msaa::record_copy(&mut d.rec, Dir::Export, plane, &depth.side(), &back.side()).expect("export copy");
            d.rec.submit_wait().expect("submit after the export copy");
            eprintln!("{what}: {samples} samples {plane:?} {colour_format:?}: read");
            let got = d.read(&back, samples, texel);
            assert_eq!(first_difference(&got, &want, samples, texel), None, "{plane:?} {colour_format:?} {samples} samples");
            // Must change nothing: the source colour image still holds what it held (a copy reads it only).
            let again = d.read(&src, samples, texel);
            assert_eq!(first_difference(&again, &want, samples, texel), None, "{plane:?} the source is untouched");
            d.ran(what, &format!("copy {plane:?} {colour_format:?}"), samples);
            ran.push((samples, plane, colour_format));
        }
    }
    assert!(!ran.is_empty(), "nothing ran on {}", d.name);
    d.rec.submit_wait().ok();
    gvk::ctx().wait_idle();
    assert_eq!(gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed), errors, "the validation layer reported an error");
}

/// The sample pass: the stencil byte colour -> depth image -> colour, with the stencil reference where the device offers it and the bit route,
/// at sample rate and one draw a sample, every sample count the device lists.
#[test]
fn fixm6dimp4_device_pass_route_round_trips_the_stencil_plane() {
    let what = "fixm6dimp4_device_pass_route_round_trips_the_stencil_plane";
    let Some(mut d) = dev(what) else { return };
    if !d.offer.push_descriptor || !d.offer.attachment {
        eprintln!("{what} skipped: {} has no push descriptors or no attachment use of R8_UINT ({:?})", d.name, d.offer);
        return;
    }
    let errors = gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed);
    let mut ran = 0;
    for samples in [2u32, 4, 8] {
        let Ok(mut depth) = depth_image(F::D32_SFLOAT_S8_UINT, samples) else {
            eprintln!("{what}: no {samples}-sample D32S8 image here; skipped");
            continue;
        };
        for sample_rate in [false, true] {
            if sample_rate && !d.offer.sample_rate { continue }
            for stencil_ref in [false, true] {
                if stencil_ref && !d.offer.stencil_export { continue }
                let (Ok(mut src), Ok(mut back)) = (colour_image(F::R8_UINT, samples), colour_image(F::R8_UINT, samples)) else {
                    eprintln!("{what}: no {samples}-sample R8_UINT storage image here; skipped");
                    continue;
                };
                let want = pattern(1, samples, false);
                d.fill(&src, samples, 1, &want);
                let stencil_views = depth.layer_views(vk::ImageAspectFlags::STENCIL);
                let src_views = src.layer_views(vk::ImageAspectFlags::COLOR);
                let back_views = back.layer_views(vk::ImageAspectFlags::COLOR);
                // Into the stencil aspect, then out of it into the second colour image.
                eprintln!("{what}: {samples} samples sample_rate {sample_rate} stencil_ref {stencil_ref}: import pass");
                plane_msaa::record_pass(&mut d.rec, &plane_msaa::Pass {
                    dir: Dir::Import, plane: DsPlane::Stencil, depth: depth.side(), colour: src.side(), depth_format: F::D32_SFLOAT_S8_UINT, colour_format: F::R8_UINT,
                    samples, sample_rate, stencil_ref, float32_exact: d.offer.float32_exact, src_views: &src_views, dst_views: &stencil_views, pattern: None,
                }).expect("import pass");
                d.rec.submit_wait().expect("submit after the import pass");
                eprintln!("{what}: {samples} samples sample_rate {sample_rate} stencil_ref {stencil_ref}: export pass");
                plane_msaa::record_pass(&mut d.rec, &plane_msaa::Pass {
                    dir: Dir::Export, plane: DsPlane::Stencil, depth: depth.side(), colour: back.side(), depth_format: F::D32_SFLOAT_S8_UINT, colour_format: F::R8_UINT,
                    samples, sample_rate, stencil_ref, float32_exact: d.offer.float32_exact, src_views: &stencil_views, dst_views: &back_views, pattern: None,
                }).expect("export pass");
                d.rec.submit_wait().expect("submit after the export pass");
                eprintln!("{what}: read");
                let got = d.read(&back, samples, 1);
                assert_eq!(first_difference(&got, &want, samples, 1), None, "{samples} samples, sample_rate {sample_rate}, stencil_ref {stencil_ref}");
                d.ran(what, &format!("pass stencil sample_rate={sample_rate} stencil_ref={stencil_ref}"), samples);
                ran += 1;
            }
        }
    }
    assert!(ran > 0, "nothing ran on {}", d.name);
    gvk::ctx().wait_idle();
    assert_eq!(gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed), errors, "the validation layer reported an error");
}

/// The sample pass exports a D32 depth plane to R32_SFLOAT, R32_UINT and R32_SINT, every sample, sample rate and one draw a sample. The depth image is
/// filled through the copy where the device has it (a pass cannot import a depth float: `image_msaa_plane_depth_nonfinite`). The -0.0 and denormal
/// texels are compared where the device preserves them (`float32_exact`), and the device without them is asserted to name `image_msaa_plane_float_inexact`.
#[test]
fn fixm6dimp4_device_pass_route_exports_a_d32_plane() {
    let what = "fixm6dimp4_device_pass_route_exports_a_d32_plane";
    let Some(mut d) = dev(what) else { return };
    if !d.offer.copy {
        eprintln!("{what} skipped: {} has no maintenance8 copy to put per-sample depth values into a multisample depth image", d.name);
        return;
    }
    if !d.offer.push_descriptor || !d.offer.attachment {
        eprintln!("{what} skipped: {} has no push descriptors or no attachment use of the R32 formats ({:?})", d.name, d.offer);
        return;
    }
    let forced = PlaneMsaaOffer { copy: false, ..d.offer };
    let exact = d.offer.float32_exact;
    if !exact {
        // The engine refuses this pass on such a device (asserted); the shader is still run here, without the float controls and on normal
        // values only, to prove the sample, layer and format mapping (a denormal or a negative zero may be flushed or changed there).
        assert_eq!(plane_msaa::route(forced, Dir::Export, DsPlane::Depth, F::D32_SFLOAT_S8_UINT, F::R32_UINT, 4), Err(name::IMAGE_MSAA_PLANE_FLOAT), "a device without the float controls names it");
        eprintln!("{what}: {} does not preserve float32 denormals and signed zero: the engine refuses the pass by name (asserted); the shader runs on normal values", d.name);
    }
    let errors = gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed);
    let mut ran = 0;
    for samples in [2u32, 4, 8] {
        let Ok(mut depth) = depth_image(F::D32_SFLOAT_S8_UINT, samples) else {
            eprintln!("{what}: no {samples}-sample D32S8 image here; skipped");
            continue;
        };
        let Ok(filler) = colour_image(F::R32_UINT, samples) else {
            eprintln!("{what}: no {samples}-sample R32_UINT storage image here; skipped");
            continue;
        };
        let want = pattern(4, samples, exact);
        d.fill(&filler, samples, 4, &want);
        plane_msaa::record_copy(&mut d.rec, Dir::Import, DsPlane::Depth, &depth.side(), &filler.side()).expect("fill the depth plane through the copy");
        d.rec.submit_wait().expect("submit");
        let depth_views = depth.layer_views(vk::ImageAspectFlags::DEPTH);
        for colour_format in [F::R32_SFLOAT, F::R32_UINT, F::R32_SINT] {
            for sample_rate in [false, true] {
                if sample_rate && !d.offer.sample_rate { continue }
                let Ok(mut out) = colour_image(colour_format, samples) else {
                    eprintln!("{what}: no {samples}-sample {colour_format:?} storage image here; skipped");
                    continue;
                };
                if exact {
                    let route = plane_msaa::route(forced, Dir::Export, DsPlane::Depth, F::D32_SFLOAT_S8_UINT, colour_format, samples).expect("the pass route");
                    assert!(matches!(route, Route::Pass { stencil_ref: false, .. }));
                }
                let out_views = out.layer_views(vk::ImageAspectFlags::COLOR);
                plane_msaa::record_pass(&mut d.rec, &plane_msaa::Pass {
                    dir: Dir::Export, plane: DsPlane::Depth, depth: depth.side(), colour: out.side(), depth_format: F::D32_SFLOAT_S8_UINT, colour_format, samples,
                    sample_rate, stencil_ref: false, float32_exact: exact, src_views: &depth_views, dst_views: &out_views, pattern: None,
                }).expect("export pass");
                d.rec.submit_wait().expect("submit");
                let got = d.read(&out, samples, 4);
                assert_eq!(first_difference(&got, &want, samples, 4), None, "{samples} samples {colour_format:?} sample_rate {sample_rate}");
                d.ran(what, &format!("pass D32 {colour_format:?} sample_rate={sample_rate}"), samples);
                ran += 1;
            }
        }
    }
    assert!(ran > 0, "nothing ran on {}", d.name);
    gvk::ctx().wait_idle();
    assert_eq!(gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed), errors, "the validation layer reported an error");
}

/// A 16-bit depth plane by the copy (D16_UNORM and R16_UINT: every 16-bit value is a valid unorm depth), both ways, every sample. The test itself is
/// `zd16.rs`, a module that sorts last: a device that fails a copy here may be lost for the tests after it.
pub(super) fn d16_copy_round_trips() {
    let what = "fixm6dimp4_zd16_device_copy_route_round_trips_a_d16_plane";
    let Some(mut d) = dev(what) else { return };
    if !d.offer.copy {
        eprintln!("{what} skipped: {} does not enable VK_KHR_maintenance8", d.name);
        return;
    }
    let mut ran = 0;
    for samples in [2u32, 4, 8] {
        let Ok(depth) = depth_image(F::D16_UNORM, samples) else {
            eprintln!("{what}: no {samples}-sample D16 image here; skipped");
            continue;
        };
        let (Ok(src), Ok(back)) = (colour_image(F::R16_UINT, samples), colour_image(F::R16_UINT, samples)) else {
            eprintln!("{what}: no {samples}-sample R16_UINT storage image here; skipped");
            continue;
        };
        let want = pattern(2, samples, false);
        d.fill(&src, samples, 2, &want);
        eprintln!("{what}: {samples} samples: import copy");
        plane_msaa::record_copy(&mut d.rec, Dir::Import, DsPlane::Depth, &depth.side(), &src.side()).expect("import copy");
        d.rec.submit_wait().expect("submit after the import copy");
        eprintln!("{what}: {samples} samples: export copy");
        plane_msaa::record_copy(&mut d.rec, Dir::Export, DsPlane::Depth, &depth.side(), &back.side()).expect("export copy");
        d.rec.submit_wait().expect("submit after the export copy");
        let got = d.read(&back, samples, 2);
        assert_eq!(first_difference(&got, &want, samples, 2), None, "D16 {samples} samples");
        d.ran(what, "copy D16 R16_UINT", samples);
        ran += 1;
    }
    assert!(ran > 0, "nothing ran on {}", d.name);
}

/// fixm6dev, research probe (never in the engine's path; `plane_msaa::route` is not changed by it). The one run that kept the stencil copy refused lost
/// the device after a `vkCmdCopyImage` of an R8_UINT multisample colour image into the stencil aspect of a D32_SFLOAT_S8_UINT image, in a test run beside
/// other tests (`plane_msaa.rs`, "The stencil copy"). This runs that copy alone, under `DEVICE` and with the device's queues now held one user at a time
/// (Vulkan, Threading Behavior): colour -> stencil aspect -> a second colour image, at 2, 4 and 8 samples, both layers, every byte compared. It reports
/// `PROBE-RESULT lost at <step>` and fails when the device is lost, and `PROBE-RESULT clean` after every byte matched. Ignored: run by name with
/// `--include-ignored`.
#[test]
#[ignore = "research probe of the stencil copy: run alone by name"]
fn fixm6dev_stencil_copy_probe() {
    let what = "fixm6dev_stencil_copy_probe";
    let Some(mut d) = dev(what) else { return };
    if !d.offer.copy {
        eprintln!("{what} skipped: {} does not enable VK_KHR_maintenance8 (the copy is not offered)", d.name);
        return;
    }
    let errors = gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed);
    let mut ran = 0;
    for samples in [2u32, 4, 8] {
        let Ok(depth) = depth_image(F::D32_SFLOAT_S8_UINT, samples) else {
            eprintln!("{what}: no {samples}-sample D32S8 image here; skipped");
            continue;
        };
        let (Ok(src), Ok(back)) = (colour_image(F::R8_UINT, samples), colour_image(F::R8_UINT, samples)) else {
            eprintln!("{what}: no {samples}-sample R8_UINT storage image here; skipped");
            continue;
        };
        let want = pattern(1, samples, false);
        d.fill(&src, samples, 1, &want);
        for (step, dir, colour) in [("import copy", Dir::Import, &src), ("export copy", Dir::Export, &back)] {
            plane_msaa::record_copy(&mut d.rec, dir, DsPlane::Stencil, &depth.side(), &colour.side()).expect("record the stencil copy");
            if let Err(e) = d.rec.submit_wait() {
                eprintln!("PROBE-RESULT lost at {step}, {samples} samples, device '{}': {e}", d.name);
                panic!("the device was lost at the {step} of {samples} samples: {e}");
            }
        }
        let got = d.read(&back, samples, 1);
        assert_eq!(first_difference(&got, &want, samples, 1), None, "stencil copy {samples} samples");
        d.ran(what, "copy Stencil R8_UINT", samples);
        ran += 1;
    }
    assert!(ran > 0, "nothing ran on {}", d.name);
    gvk::ctx().wait_idle();
    assert_eq!(gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed), errors, "the validation layer reported an error");
    eprintln!("PROBE-RESULT clean on device '{}': {ran} sample counts, every byte compared", d.name);
}

/// fixm6dev: the probe above, each run in a fresh child process of this test binary (a fresh device each time), three plain runs and one with the Khronos
/// validation layer (`DS_VK_VALIDATION=1`). It prints each child's `PROBE-RESULT`, `DEVICE-RUN` and validation lines and fails when any run lost the device.
/// Ignored: run by name with `--include-ignored --nocapture`. Research only.
#[test]
#[ignore = "research probe of the stencil copy: four child processes, run by name"]
fn fixm6dev_stencil_copy_probe_in_fresh_processes() {
    // Holds `DEVICE` for the four runs, so the in-process probe above (which takes it) never runs beside them: each run is alone on the device.
    let _device = crate::mem::test_state::DEVICE.lock();
    let probe = concat!(module_path!(), "::fixm6dev_stencil_copy_probe");
    let (_, probe) = probe.split_once("::").expect("test path");
    let mut lost = 0;
    for (run, validation) in [(1, false), (2, false), (3, false), (4, true)] {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", probe, "--nocapture", "--test-threads=1", "--include-ignored"]);
        if validation {
            cmd.env("DS_VK_VALIDATION", "1");
        }
        let out = cmd.output().expect("the probe child starts");
        let text = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        eprintln!("PROBE-CHILD {run} validation={validation} exit={:?}", out.status.code());
        for l in text.lines().filter(|l| l.contains("PROBE-RESULT") || l.contains("DEVICE-RUN") || l.contains("skipped") || l.contains("VUID") || l.contains("alidation") || l.contains("test result") || l.contains("panicked")) {
            eprintln!("PROBE-CHILD {run}: {l}");
        }
        if !out.status.success() {
            lost += 1;
        }
    }
    assert_eq!(lost, 0, "{lost} of 4 probe runs failed (lost device or an error)");
}
