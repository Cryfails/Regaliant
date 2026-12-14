//! Bind alternative recipes to K/S's immutable Stage 1b shader products.
//! G consumes these products when recording. A lookup miss never compiles a
//! shader on the graphics queue and never substitutes the direct form.

use super::super::resource::{PreparedShader, StoreIdentity};
use rdna::{
    analysis::Plan,
    translate::{Spec, Stage},
};
use std::sync::Arc;

/// The invocation model an alternative actually records. In particular a
/// prepass and a replacement draw require independently prepared products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrimitiveRoute {
    Direct,
    RectangleGeometry,
    RectangleExpansion,
    MeshGeometry,
    GeometryExpansion,
    NativeTessellation,
    TessellationExpansion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Primitive {
    Ordinary,
    Rectangle,
    Geometry,
    Tessellation,
}

/// The enable bits are for the exact draw tuple, including limits and output
/// interface. Generic extension availability does not establish those bits.
pub(crate) fn primitive_route(primitive: Primitive, direct: bool) -> PrimitiveRoute {
    use PrimitiveRoute as R;
    match (primitive, direct) {
        (Primitive::Ordinary, _) => R::Direct,
        (Primitive::Rectangle, true) => R::RectangleGeometry,
        (Primitive::Rectangle, false) => R::RectangleExpansion,
        (Primitive::Geometry, true) => R::MeshGeometry,
        (Primitive::Geometry, false) => R::GeometryExpansion,
        (Primitive::Tessellation, true) => R::NativeTessellation,
        (Primitive::Tessellation, false) => R::TessellationExpansion,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShaderVariant {
    pub key: u64,
    pub stage: Stage,
}

pub(crate) enum VariantLookup<'a> {
    /// K obtains the expected plan from the exact decoded program, not the
    /// product's key. S retains the same plan allocation when it prepares it.
    Ready {
        plan: &'a Arc<Plan>,
        spec: &'a Spec,
        shader: &'a PreparedShader,
    },
    Pending,
    Refused(&'static str),
}

impl ShaderVariant {
    /// Validate when resolving a prepared form, then retain the returned
    /// product with the form. The key is a lookup aid. The expected plan and
    /// specialization also need to agree, even for a matching key.
    pub(crate) fn require<'a>(self, device: &StoreIdentity, prepared: VariantLookup<'a>) -> Result<&'a PreparedShader, &'static str> {
        let (plan, spec, prepared) = match prepared {
            VariantLookup::Ready { plan, spec, shader } => (plan, spec, shader),
            VariantLookup::Pending => return Err(super::super::forms::refusal::PENDING),
            VariantLookup::Refused(name) => return Err(name),
        };
        if &prepared.device != device {
            return Err("store_device_identity_mismatch");
        }
        if self.key != prepared.key || self.stage != spec.stage || !Arc::ptr_eq(&prepared.plan, plan) || &prepared.spec != spec {
            return Err("native_alternative_shader_variant_mismatch");
        }
        if prepared.out.spirv.is_empty() {
            return Err("native_alternative_shader_module_missing");
        }
        Ok(prepared)
    }
}

/// The prepass emits the data that the prepared raster stage consumes.
/// Compare both variants before G allocates scratch or records any part of
/// the draw, so a pending reader cannot leave a partially recorded operation.
pub(crate) struct ExpansionShaders<'a> {
    pub preprocess: &'a PreparedShader,
    pub rasterize: &'a PreparedShader,
}

pub(crate) fn expansion_shaders<'a>(
    device: &StoreIdentity,
    preprocess: (u64, VariantLookup<'a>),
    rasterize: (u64, VariantLookup<'a>),
) -> Result<ExpansionShaders<'a>, &'static str> {
    let prepass = ShaderVariant { key: preprocess.0, stage: Stage::Compute };
    let raster = ShaderVariant { key: rasterize.0, stage: Stage::Vertex };
    Ok(ExpansionShaders { preprocess: prepass.require(device, preprocess.1)?, rasterize: raster.require(device, rasterize.1)? })
}

#[cfg(test)]
#[test]
fn n13r_missing_rectangle_form_does_not_select_the_direct_program() {
    use PrimitiveRoute::{RectangleExpansion, RectangleGeometry};
    assert_eq!(primitive_route(Primitive::Rectangle, false), RectangleExpansion);
    assert_eq!(primitive_route(Primitive::Rectangle, true), RectangleGeometry);
    let identity = StoreIdentity { uuid: [0; ash::vk::UUID_SIZE], binary_version: 0, pipeline_cache_uuid: [0; ash::vk::UUID_SIZE], modes: 0 };
    let variant = ShaderVariant { key: 1, stage: Stage::Compute };
    assert_eq!(variant.require(&identity, VariantLookup::Pending).err(), Some("form_pending"));
    assert_eq!(variant.require(&identity, VariantLookup::Refused("rect_list_geometry_unoffered")).err(), Some("rect_list_geometry_unoffered"));
}
