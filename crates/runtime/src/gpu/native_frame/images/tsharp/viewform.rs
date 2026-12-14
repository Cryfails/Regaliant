//! The view of a T# the stage declares as another dimension than its own (`ImageUses::key_form`, `stagedecode::decide_stage_dimension`).
//!
//! The MIMG instruction names the dimension (DIM) the shader reads the resource as; the T# names the resource's own (TYPE). RDNA 2 ISA, MIMG: "DIM:
//! Dimensionality of the resource constant. Set to bits [3:1] of the resource type field." Vulkan has a view of an image as another type wherever
//! its "Image View Type" table (`vulkan-spec-r18/resources.txt`, Table 2, `translate::view_need`) lists one, so the image of the T# is made once and each
//! form the draw reads it in is a view of it (`Group::textures`, keyed by `(T#, form)`). Every pair below is the Vulkan view of that pair, with the layers
//! the T# names and the flags the image carries:
//!
//! | T# own      | declared      | view                                                    | what it asks of the image or the device                |
//! |-------------|---------------|---------------------------------------------------------|--------------------------------------------------------|
//! | 1D, 2D, MS  | its array     | `2D_ARRAY`, the one layer                               | nothing (a 1D T# is a 2D image of height 1)            |
//! | an array    | its non-array | `2D`, the T#'s first layer                              | nothing                                                |
//! | cube, cube array | 2D       | `2D`, the T#'s first layer (a face)                     | nothing                                                |
//! | cube, cube array | 2D array | `2D_ARRAY`, the T#'s layers                             | nothing                                                |
//! | 2D array    | cube, cube array | `CUBE_ARRAY` (sampled), the T#'s layers, a multiple of 6 | `CUBE_COMPATIBLE` image (VUID-VkImageViewCreateInfo-image-01003), `imageCubeArray` (-viewType-01004) |
//! | 3D          | 2D            | `2D`, the slice (NOT live: see `form_view`)             | `2D_VIEW_COMPATIBLE` image, `sampler2DViewOf3D` or `image2DViewOf3D`, one level |
//!
//! Every other pair is `translate::view_need`'s `None`, which names its Vulkan line (`translate::view_source`).
//!
//! Cost: pure shape arithmetic, once per view made (a cached view is found by its key and never gets here again); nothing per frame.

use super::*;
use crate::gpu::native_frame::issue::seam::ViewForm;
use rdna::translate::{ImageDim, ViewOffer};

/// The cube array view needs `imageCubeArray` (VUID-VkImageViewCreateInfo-viewType-01004); the name `viewcheck` gives it too.
pub(super) const CUBE_ARRAY_UNOFFERED: &str = "image_view_cube_array_feature_missing";
/// A cube array view's layer count is a multiple of 6 (VUID-VkImageViewCreateInfo-viewType-02961); the name `viewcheck` gives it too.
pub(super) const CUBE_LAYERS: &str = "image_view_cube_array_layers_not_multiple_of_six";
/// The pair has no view in Vulkan's Table 2 (`translate::view_source` names the line).
pub(super) const NO_VIEW: &str = "image_view_none";
/// A 3D image as a 2D array: VUID-VkDescriptorImageInfo-imageView-06712.
pub(super) const TWO_D_ARRAY_OF_THREE_D: &str = "image_view_2d_array_of_3d";
/// A 2D view of a 3D image has one level (VUID-VkImageViewCreateInfo-image-04970).
pub(super) const TWO_D_OF_THREE_D_LEVELS: &str = "image_view_2d_of_3d_needs_one_level";
/// A sampled 2D view of a 3D image needs `sampler2DViewOf3D` (VUID-VkDescriptorImageInfo-imageView-06714).
pub(super) const SAMPLED_TWO_D_OF_THREE_D: &str = "image_view_sampled_2d_of_3d_unoffered";
/// A storage 2D view of a 3D image needs `image2DViewOf3D` (VUID-VkDescriptorImageInfo-imageView-06713).
pub(super) const STORAGE_TWO_D_OF_THREE_D: &str = "image_view_storage_2d_of_3d_unoffered";

/// The view of one form of a T#: its type, the layers (first, count) it covers and the slice window of a 3D view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ViewShape {
    pub ty: vk::ImageViewType,
    pub layers: (u32, u32),
    pub slices: (u32, u32),
    /// The view is of the T#'s own dimension (every stage that agrees with its T#, and the legacy 2D read as a 2D array of the same one layer).
    pub own: bool,
}

/// The dimension the T# itself names (a cube and a cube array by its layer count), None for a type no image is made of.
pub(super) fn own_dim(t: &Tsharp) -> Option<ImageDim> {
    ImageDim::from_type(t.ty, t.depth.saturating_sub(t.base_array))
}

fn same_dim(a: ImageDim, b: ImageDim) -> bool {
    use ImageDim::{Cube, CubeArray};
    a == b || (matches!(a, Cube | CubeArray) && matches!(b, Cube | CubeArray))
}

/// The dimension a form declares where it is not the T#'s own, and the pair is not the one the spec itself already is (`decide_texture_spec` makes the
/// one-layer 2D-array spec of a 2D T# a stage reads as a 2D array): `Some(declared)`. None for the T#'s own view.
pub(super) fn declared_other(t: &Tsharp, form: ViewForm) -> Option<ImageDim> {
    match form {
        ViewForm::As(d) => own_dim(t).filter(|&own| !same_dim(own, d)).map(|_| d),
        _ => None,
    }
}

/// Whether the use reads the T# as a dimension that the spec does not already describe (the replay's stand-in image is made of the spec, so it has the
/// spec's view and no other): any other dimension than the T#'s own and than the 2D-as-2D-array case the spec makes itself. Pure.
pub(in crate::gpu::native_frame) fn foreign(t: &Tsharp, uses: ImageUses) -> bool {
    match declared_other(t, uses.key_form()) {
        None => matches!(uses.key_form(), ViewForm::Mixed),
        Some(ImageDim::D2Array) => own_dim(t) != Some(ImageDim::D2),
        Some(_) => true,
    }
}

/// The view of the form `form` of the T# the spec `s` is made of, for a sampled read (`write` false) or a storage view, with what the device offers.
///
/// * The T#'s own view (`Unset`, or a form equal to the T#'s own dimension): the view the spec says, as it always was.
/// * `Mixed` (two uses of one T# that declare different dimensions): refused, one view cannot be both (`image_view_forms_differ`).
/// * A pair Vulkan has no view for: `image_view_none`; a 3D image as a 2D array: `image_view_2d_array_of_3d` (its source in the module doc).
/// * A cube array view: refused by name where the T#'s layers are no multiple of 6 or the device has no `imageCubeArray`; the image's own
///   `CUBE_COMPATIBLE` flag is asked where the view is made (`view_in_with`: `image_cube_unsupported`).
/// * A 2D view of a 3D image: built here and tested, and gated closed live (`images::view_form_built(D3, D2)`) until the image is made with
///   `VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT` (VUID-VkDescriptorImageInfo-imageView-07795 and -07796), a flag of the image's create info
///   (`createinfo.rs`, `Entry`).
pub(super) fn form_view(s: &TextureSpec, form: ViewForm, write: bool, offer: &ViewOffer) -> Result<ViewShape, &'static str> {
    let own_view = ViewShape { ty: texture_view_type(s.dim, write), layers: (s.base_layer, s.view_layers), slices: s.slices, own: true };
    let declared = match form {
        ViewForm::Unset => return Ok(own_view),
        ViewForm::Mixed => return Err(name::IMAGE_VIEW_FORMS_DIFFER),
        // A form the engine serves from an image of its own (`images/shadow.rs`, unit N20-DC3): the T#'s own image is bound as it is, with its own view, and the
        // consumer asks for the shadow or the class view of it. `bind_texture` takes the form off before it gets here; a use that still carries one gets the own view.
        ViewForm::Shadow(_) | ViewForm::ShadowClass(..) | ViewForm::Class(_) => return Ok(own_view),
        ViewForm::As(d) => d,
    };
    let Some(own) = own_dim(&s.t) else { return Ok(own_view) };
    if same_dim(own, declared) {
        return Ok(own_view);
    }
    use ImageDim::*;
    let (ty, layers, slices) = match (own, declared) {
        // A non-array T# as its array: the one layer.
        (D1, D1Array) | (D2, D2Array) | (D2Msaa, D2MsaaArray) => (vk::ImageViewType::TYPE_2D_ARRAY, (0, 1), (0, 0)),
        // An array T# as its non-array, and a cube as one face: the T#'s first layer.
        (D1Array, D1) | (D2Array, D2) | (D2MsaaArray, D2Msaa) | (Cube | CubeArray, D2) => (vk::ImageViewType::TYPE_2D, (s.base_layer, 1), (0, 0)),
        // A cube as a 2D array: its faces are the layers.
        (Cube | CubeArray, D2Array) => (vk::ImageViewType::TYPE_2D_ARRAY, (s.base_layer, s.view_layers), (0, 0)),
        // A 2D array as cubes: a sampled cube array of the T#'s layers (a storage one is the 2D-array view, as a cube T# is stored through).
        (D2Array, Cube | CubeArray) => {
            let ty = texture_view_type(Dim::CubeArray, write);
            if ty == vk::ImageViewType::CUBE_ARRAY {
                if !offer.cube_array {
                    return Err(CUBE_ARRAY_UNOFFERED);
                }
                if s.view_layers == 0 || s.view_layers % 6 != 0 {
                    return Err(CUBE_LAYERS);
                }
            }
            (ty, (s.base_layer, s.view_layers), (0, 0))
        }
        // A volume as a 2D image: the slice the window starts at (the first, with no window), one level.
        (D3, D2) => {
            if s.view_levels != 1 {
                return Err(TWO_D_OF_THREE_D_LEVELS);
            }
            if write && !offer.storage_2d_of_3d {
                return Err(STORAGE_TWO_D_OF_THREE_D);
            }
            if !write && !offer.sampled_2d_of_3d {
                return Err(SAMPLED_TWO_D_OF_THREE_D);
            }
            (vk::ImageViewType::TYPE_2D, (s.slices.0, 1), (0, 0))
        }
        (D3, D2Array) => return Err(TWO_D_ARRAY_OF_THREE_D),
        _ => return Err(NO_VIEW),
    };
    Ok(ViewShape { ty, layers, slices, own: false })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::translate::{view_need, ViewNeed};

    fn t_of(ty: u32, depth: u32, base_array: u32) -> Tsharp {
        let mut t = Tsharp::decode(&[0; 8]);
        (t.ty, t.depth, t.base_array) = (ty, depth, base_array);
        t
    }

    /// A spec of a made-up T#: `dim` the image's own, `layers` the T#'s layers from `base`.
    fn spec(dim: Dim, t: Tsharp, base: u32, layers: u32, levels: u32) -> TextureSpec {
        let mut s = texture_spec(&[0x10e91200, 0xc4700000, 0x010dc1df, 0x91b30fac, 0, 0x00700030, 0x307b0000, 0x0010ea73]).unwrap();
        s.t = t;
        s.dim = dim;
        (s.base_layer, s.view_layers, s.view_levels, s.layers) = (base, layers, levels, base + layers);
        s.slices = (0, 0);
        s
    }

    const ALL: [ImageDim; 9] = [ImageDim::D1, ImageDim::D2, ImageDim::D3, ImageDim::Cube, ImageDim::CubeArray, ImageDim::D1Array, ImageDim::D2Array, ImageDim::D2Msaa, ImageDim::D2MsaaArray];

    fn offer(cube_array: bool, sampled: bool, storage: bool) -> ViewOffer {
        ViewOffer { cube_array, sampled_2d_of_3d: sampled, storage_2d_of_3d: storage }
    }

    /// A T# and its image of every dimension: (type, depth, base array, image dim, layers) of 6 layers where it is an array.
    fn own_of(d: ImageDim) -> (Tsharp, Dim, u32) {
        match d {
            ImageDim::D1 => (t_of(8, 1, 0), Dim::D2, 1),
            ImageDim::D2 => (t_of(9, 1, 0), Dim::D2, 1),
            ImageDim::D3 | ImageDim::D3OrD2 => (t_of(10, 4, 0), Dim::D3, 1),
            ImageDim::Cube => (t_of(11, 6, 0), Dim::Cube, 6),
            ImageDim::CubeArray => (t_of(11, 12, 0), Dim::CubeArray, 12),
            ImageDim::D1Array => (t_of(12, 6, 0), Dim::D2Array, 6),
            ImageDim::D2Array => (t_of(13, 6, 0), Dim::D2Array, 6),
            ImageDim::D2Msaa => (t_of(14, 1, 0), Dim::D2Msaa, 1),
            ImageDim::D2MsaaArray => (t_of(15, 6, 0), Dim::D2MsaaArray, 6),
        }
    }

    /// Every pair of the 9 dimensions: the form's view is Vulkan's (`view_need`), and what each asks is asked: the view type, the layers, the offer, the
    /// refusal. Where the pair has no view the refusal is named; the volume as a 2D array has its own name.
    #[test]
    fn every_dimension_pair_gets_the_view_vulkan_gives_it_or_a_named_refusal() {
        let all = offer(true, true, true);
        for own in ALL {
            let (t, dim, layers) = own_of(own);
            for declared in ALL {
                let s = spec(dim, t.clone(), 0, layers, 1);
                let got = form_view(&s, ViewForm::As(declared), false, &all);
                let same = same_dim(own, declared);
                match (own, declared) {
                    _ if same => assert!(got.unwrap().own, "{own:?} as itself"),
                    (ImageDim::D3, ImageDim::D2Array) => assert_eq!(got, Err(TWO_D_ARRAY_OF_THREE_D)),
                    _ if view_need(own, declared).is_none() => assert_eq!(got, Err(NO_VIEW), "{own:?} as {declared:?}"),
                    _ => {
                        let v = got.unwrap_or_else(|why| panic!("{own:?} as {declared:?}: {why}"));
                        assert!(!v.own, "{own:?} as {declared:?}");
                        assert!(view_need(own, declared).is_some());
                    }
                }
            }
        }
    }

    /// The view type, layers and slices of each built pair, sampled and stored through.
    #[test]
    fn each_built_pair_takes_its_view_type_and_its_layers() {
        let all = offer(true, true, true);
        let view = |own: ImageDim, declared: ImageDim, base: u32, layers: u32, write: bool| {
            let (t, dim, _) = own_of(own);
            let s = spec(dim, t, base, layers, 1);
            form_view(&s, ViewForm::As(declared), write, &all)
        };
        let shape = |ty, layers, slices| Ok(ViewShape { ty, layers, slices, own: false });
        use vk::ImageViewType as V;
        use ImageDim::*;
        for write in [false, true] {
            // The one layer of a non-array T# as its array.
            assert_eq!(view(D1, D1Array, 0, 1, write), shape(V::TYPE_2D_ARRAY, (0, 1), (0, 0)));
            assert_eq!(view(D2, D2Array, 0, 1, write), shape(V::TYPE_2D_ARRAY, (0, 1), (0, 0)));
            assert_eq!(view(D2Msaa, D2MsaaArray, 0, 1, write), shape(V::TYPE_2D_ARRAY, (0, 1), (0, 0)));
            // The T#'s first layer of an array T# as its non-array (its base array layer, not 0).
            assert_eq!(view(D2Array, D2, 2, 4, write), shape(V::TYPE_2D, (2, 1), (0, 0)));
            assert_eq!(view(D1Array, D1, 2, 4, write), shape(V::TYPE_2D, (2, 1), (0, 0)));
            assert_eq!(view(D2MsaaArray, D2Msaa, 2, 4, write), shape(V::TYPE_2D, (2, 1), (0, 0)));
            // A cube: a face as 2D, its faces as a 2D array.
            assert_eq!(view(Cube, D2, 6, 6, write), shape(V::TYPE_2D, (6, 1), (0, 0)));
            assert_eq!(view(CubeArray, D2Array, 0, 12, write), shape(V::TYPE_2D_ARRAY, (0, 12), (0, 0)));
        }
        // A 2D array as cubes: sampled, the cube array of the layers; stored through, the 2D array as a cube T# is stored through.
        assert_eq!(view(D2Array, Cube, 0, 6, false), shape(V::CUBE_ARRAY, (0, 6), (0, 0)));
        assert_eq!(view(D2Array, CubeArray, 6, 12, false), shape(V::CUBE_ARRAY, (6, 12), (0, 0)));
        assert_eq!(view(D2Array, CubeArray, 0, 7, true), shape(V::TYPE_2D_ARRAY, (0, 7), (0, 0)));
        // A volume as a 2D image: the slice, one level.
        assert_eq!(view(D3, D2, 0, 1, false), shape(V::TYPE_2D, (0, 1), (0, 0)));
        assert_eq!(view(D3, D2, 0, 1, true), shape(V::TYPE_2D, (0, 1), (0, 0)));
        // The own view is the spec's, in every form that names it (a cube and a cube array are one case).
        let (t, dim, layers) = own_of(Cube);
        let s = spec(dim, t, 0, layers, 1);
        for form in [ViewForm::Unset, ViewForm::As(Cube), ViewForm::As(CubeArray)] {
            let v = form_view(&s, form, false, &all).unwrap();
            assert_eq!((v.ty, v.layers, v.own), (V::CUBE_ARRAY, (0, 6), true), "{form:?}");
            let v = form_view(&s, form, true, &all).unwrap();
            assert_eq!((v.ty, v.own), (V::TYPE_2D_ARRAY, true), "{form:?} stored through");
        }
    }

    /// Item 5: a cube array view of a 2D-array T# whose layers are no multiple of 6 is refused by name, where a stored 2D array of any count is not; the
    /// device's `imageCubeArray` is asked of every cube view.
    #[test]
    fn a_cube_array_view_needs_layers_in_sixes_and_the_device_feature() {
        let (t, dim, _) = own_of(ImageDim::D2Array);
        let all = offer(true, true, true);
        for (layers, ok) in [(1, false), (5, false), (6, true), (7, false), (12, true), (13, false), (0, false)] {
            let s = spec(dim, t.clone(), 0, layers, 1);
            let got = form_view(&s, ViewForm::As(ImageDim::CubeArray), false, &all);
            assert_eq!(got.is_ok(), ok, "{layers} layers: {got:?}");
            if !ok {
                assert_eq!(got, Err(CUBE_LAYERS), "{layers} layers");
            }
            // Must change nothing: a storage view is the 2D array of any count.
            assert!(form_view(&s, ViewForm::As(ImageDim::CubeArray), true, &all).is_ok(), "{layers} layers stored through");
        }
        // A made-up device with no cube array: the same T# is refused before its layers are asked.
        let s = spec(dim, t.clone(), 0, 6, 1);
        assert_eq!(form_view(&s, ViewForm::As(ImageDim::Cube), false, &offer(false, true, true)), Err(CUBE_ARRAY_UNOFFERED));
        assert!(form_view(&s, ViewForm::As(ImageDim::Cube), true, &offer(false, true, true)).is_ok());
        // Must change nothing: a cube T# read as a cube array, and every view that is no cube, ask the device for nothing.
        let (ct, cdim, cl) = own_of(ImageDim::Cube);
        assert!(form_view(&spec(cdim, ct, 0, cl, 1), ViewForm::As(ImageDim::CubeArray), false, &offer(false, false, false)).is_ok());
        assert!(form_view(&s, ViewForm::As(ImageDim::D2), false, &offer(false, false, false)).is_ok());
    }

    /// A 2D view of a volume asks the device's feature of the descriptor (sampled or storage), a single level, and takes the window's first slice.
    #[test]
    fn a_2d_view_of_a_volume_asks_its_feature_and_one_level() {
        let (t, dim, _) = own_of(ImageDim::D3);
        let s = spec(dim, t.clone(), 0, 1, 1);
        let declared = ViewForm::As(ImageDim::D2);
        for (sampled, storage) in [(false, false), (true, false), (false, true), (true, true)] {
            let o = offer(true, sampled, storage);
            assert_eq!(form_view(&s, declared, false, &o).is_ok(), sampled, "sampled {sampled}");
            assert_eq!(form_view(&s, declared, true, &o).is_ok(), storage, "storage {storage}");
            if !sampled {
                assert_eq!(form_view(&s, declared, false, &o), Err(SAMPLED_TWO_D_OF_THREE_D));
            }
            if !storage {
                assert_eq!(form_view(&s, declared, true, &o), Err(STORAGE_TWO_D_OF_THREE_D));
            }
        }
        let all = offer(true, true, true);
        let mut many = spec(dim, t.clone(), 0, 1, 3);
        assert_eq!(form_view(&many, declared, false, &all), Err(TWO_D_OF_THREE_D_LEVELS));
        // The window's first slice is the layer; the view is no sliced 3D one.
        many.view_levels = 1;
        many.slices = (2, 3);
        let v = form_view(&many, declared, true, &all).unwrap();
        assert_eq!((v.ty, v.layers, v.slices), (vk::ImageViewType::TYPE_2D, (2, 1), (0, 0)));
        // Must change nothing: the volume's own view is the sliced 3D one, with the device offering nothing of the 2D view.
        let own = form_view(&many, ViewForm::Unset, true, &offer(false, false, false)).unwrap();
        assert_eq!((own.ty, own.layers, own.slices, own.own), (vk::ImageViewType::TYPE_3D, (many.base_layer, many.view_layers), (2, 3), true));
    }

    /// `Mixed` is refused; `Unset` is the spec's view; a T# of a type no image is made of keeps the spec's view (its image is refused elsewhere).
    #[test]
    fn mixed_forms_are_refused_and_the_own_view_is_the_spec_s() {
        let all = offer(true, true, true);
        let (t, dim, layers) = own_of(ImageDim::D2);
        let s = spec(dim, t, 0, layers, 1);
        assert_eq!(form_view(&s, ViewForm::Mixed, false, &all), Err(name::IMAGE_VIEW_FORMS_DIFFER));
        // The forms the engine serves from an image of its own keep the own view of the T#, whatever the device offers (and are no foreign dimension).
        for form in [ViewForm::Shadow(ImageDim::D2), ViewForm::Shadow(ImageDim::D2Array), ViewForm::ShadowClass(ImageDim::D2, vk::Format::R32_UINT), ViewForm::Class(vk::Format::R32_UINT)] {
            let got = form_view(&s, form, false, &offer(false, false, false)).unwrap();
            assert!(got.own, "{form:?}");
            assert_eq!(declared_other(&t_of(3, 1, 0), form), None, "{form:?}");
        }
        let own = form_view(&s, ViewForm::Unset, false, &all).unwrap();
        assert_eq!((own.ty, own.layers, own.slices, own.own), (vk::ImageViewType::TYPE_2D, (0, 1), (0, 0), true));
        let s = spec(Dim::D2, t_of(3, 1, 0), 0, 1, 1);
        assert!(form_view(&s, ViewForm::As(ImageDim::D2Array), false, &all).unwrap().own);
    }

    /// The view builder takes the pairs `images::view_form_built` opens: every one it opens has a view here (with a device offering everything), and
    /// the one it keeps closed is the volume as 2D.
    #[test]
    fn the_pairs_the_engine_opens_are_the_pairs_the_view_maker_builds() {
        let all = offer(true, true, true);
        for own in ALL {
            let (t, dim, layers) = own_of(own);
            for declared in ALL {
                let s = spec(dim, t.clone(), 0, layers, 1);
                let built = form_view(&s, ViewForm::As(declared), false, &all).is_ok();
                let open = crate::gpu::native_frame::images::view_form_built(own, declared);
                if open {
                    assert!(built, "{own:?} as {declared:?} is open and has no view");
                }
                if built && !open {
                    assert_eq!((own, declared), (ImageDim::D3, ImageDim::D2), "{own:?} as {declared:?} has a view and is closed");
                }
            }
        }
    }

    /// `foreign` marks the forms the spec does not describe (the replay's stand-in image has the spec's view and no other).
    #[test]
    fn a_stand_in_serves_only_the_forms_the_spec_describes() {
        let uses = |form| ImageUses::default().with_form(form);
        let two_d = t_of(9, 1, 0);
        assert!(!foreign(&two_d, ImageUses::default()));
        assert!(!foreign(&two_d, uses(ViewForm::As(ImageDim::D2))));
        // A 2D T# read as a 2D array is the spec's own one-layer array (`decide_texture_spec`); a cube read as one is not.
        assert!(!foreign(&two_d, uses(ViewForm::As(ImageDim::D2Array))));
        assert!(foreign(&t_of(11, 6, 0), uses(ViewForm::As(ImageDim::D2Array))));
        assert!(foreign(&t_of(13, 6, 0), uses(ViewForm::As(ImageDim::CubeArray))));
        assert!(foreign(&t_of(8, 1, 0), uses(ViewForm::As(ImageDim::D1Array))));
        assert!(foreign(&two_d, uses(ViewForm::Mixed)));
        // A form equal to the T#'s own, in either cube case, is no other view.
        assert!(!foreign(&t_of(11, 6, 0), uses(ViewForm::As(ImageDim::CubeArray))));
        let _ = ViewNeed::Plain;
    }
}
