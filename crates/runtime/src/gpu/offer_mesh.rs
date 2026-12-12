//! What a device offers for the mesh stage, and the decision a geometry-set draw takes from it (round covvgt3g; owner G372, G375 b).
//!
//! The geometry set of a draw (an NGG ES+GS program) runs as one `VK_EXT_mesh_shader` workgroup of one wave per group of input primitives
//! (`native_frame::draw::vgt_gs`). A device fact enters only as what the device reports ([`MeshOffer`], read once with the rest of the
//! report), with a named stop for each fact it does not offer and a test on made-up reports (`tests` below). Nothing here reads a vendor,
//! a device id, a name or a driver version.
//!
//! The stops (each says which fact is missing; the geometry draw is refused under that name and nothing is drawn):
//! `ngg_gs_mesh_extension_not_offered`, `ngg_gs_mesh_shader_unoffered` (the extension without the `meshShader` feature),
//! `ngg_gs_mesh_shared_memory`, `ngg_gs_mesh_invocations`, `ngg_gs_mesh_output_vertices`, `ngg_gs_mesh_output_primitives`,
//! `ngg_gs_mesh_output_components`, `ngg_gs_mesh_output_memory`, `ngg_gs_mesh_output_layers`, `ngg_gs_mesh_group_count`,
//! `ngg_gs_mesh_subgroup_size`.
//!
//! Cost: [`MeshOffer::query`] runs once at device creation (one properties and one features query, only where the extension is offered).
//! [`MeshOffer::stop`] is a dozen integer compares and [`MeshOffer::launches`] two integer divisions, once per geometry draw; vertex-only draws
//! never call either.

use ash::vk;

pub const EXTENSION: &str = "VK_EXT_mesh_shader";

/// Whether the device was created with `VK_EXT_mesh_shader` and its `meshShader` feature enabled (set once at device creation,
/// `direct::device::Enable`). Where it is, every graphics bind names the mesh stage (null for a vertex draw) and the engine's fixed push range
/// and bindless table are visible to it ([`graphics_stages`]); where it is not, nothing about a draw or a layout changes.
static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records that the device enables the mesh stage (device creation only).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the device enables the mesh stage.
pub fn is_enabled() -> bool {
    ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The stage bit the fixed layouts add for the mesh stage: `MESH_EXT` where the device enables it, nothing else.
pub fn graphics_stages() -> vk::ShaderStageFlags {
    if is_enabled() { vk::ShaderStageFlags::MESH_EXT } else { vk::ShaderStageFlags::empty() }
}

/// The mesh stage's reported features and limits (VkPhysicalDeviceMeshShaderFeaturesEXT, VkPhysicalDeviceMeshShaderPropertiesEXT) and the
/// subgroup facts the 32-lane form needs. All zero or false where the extension is not offered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshOffer {
    /// `VK_EXT_mesh_shader` is offered by the device.
    pub extension: bool,
    /// `meshShader`: mesh shaders can be used.
    pub mesh_shader: bool,
    /// `taskShader`: read only to say it is not needed; the route uses no task shader (`VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT`).
    pub task_shader: bool,
    pub max_work_group_total_count: u32,
    pub max_work_group_count: [u32; 3],
    pub max_work_group_invocations: u32,
    pub max_work_group_size: [u32; 3],
    pub max_shared_memory_size: u32,
    pub max_output_components: u32,
    pub max_output_vertices: u32,
    pub max_output_primitives: u32,
    pub max_output_layers: u32,
    pub max_output_memory_size: u32,
    /// The device's default subgroup size (`VkPhysicalDeviceSubgroupProperties::subgroupSize`) and whether the mesh stage can be made to run
    /// with 32 lanes (`VkPhysicalDeviceVulkan13Properties::requiredSubgroupSizeStages` has the mesh bit, with the `subgroupSizeControl` feature, and
    /// 32 lies within `minSubgroupSize..=maxSubgroupSize`).
    pub subgroup_size: u32,
    pub subgroup_32_requirable: bool,
}

impl MeshOffer {
    /// A device that offers nothing of the mesh stage.
    pub const NONE: MeshOffer = MeshOffer {
        extension: false, mesh_shader: false, task_shader: false, max_work_group_total_count: 0, max_work_group_count: [0; 3],
        max_work_group_invocations: 0, max_work_group_size: [0; 3], max_shared_memory_size: 0, max_output_components: 0, max_output_vertices: 0,
        max_output_primitives: 0, max_output_layers: 0, max_output_memory_size: 0, subgroup_size: 0, subgroup_32_requirable: false,
    };

    /// The device can be asked for the mesh stage (extension and feature): what the device enables.
    pub const fn offered(&self) -> bool {
        self.extension && self.mesh_shader
    }
}

/// What one translated geometry program needs from the mesh stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshNeed {
    /// The workgroup's invocations: one wave (32 or 64 lanes).
    pub lanes: u32,
    /// Workgroup memory in bytes (`LDS_SIZE` units of 128 dwords).
    pub shared_bytes: u32,
    /// The most output vertices and primitives the shader declares (the wave's lanes: thread i is vertex i and primitive i).
    pub out_vertices: u32,
    pub out_primitives: u32,
    /// Components of the output variables of one vertex and of one primitive, built-ins and layer included.
    pub components_per_vertex: u32,
    pub components_per_primitive: u32,
    /// The layers of the bound target (1 when the program writes no layer).
    pub layers: u32,
}

pub const NO_EXTENSION: &str = "ngg_gs_mesh_extension_not_offered";
pub const NO_FEATURE: &str = "ngg_gs_mesh_shader_unoffered";
pub const SHARED_MEMORY: &str = "ngg_gs_mesh_shared_memory";
pub const INVOCATIONS: &str = "ngg_gs_mesh_invocations";
pub const OUTPUT_VERTICES: &str = "ngg_gs_mesh_output_vertices";
pub const OUTPUT_PRIMITIVES: &str = "ngg_gs_mesh_output_primitives";
pub const OUTPUT_COMPONENTS: &str = "ngg_gs_mesh_output_components";
pub const OUTPUT_MEMORY: &str = "ngg_gs_mesh_output_memory";
pub const OUTPUT_LAYERS: &str = "ngg_gs_mesh_output_layers";
pub const GROUP_COUNT: &str = "ngg_gs_mesh_group_count";
pub const SUBGROUP_SIZE: &str = "ngg_gs_mesh_subgroup_size";

impl MeshOffer {
    /// The first fact of the device that the program's needs are not within, by name; `None` when the route is offered.
    ///
    /// The output memory is an upper bound: every output variable takes a whole 16-byte location per output (the spec's formula is not in the
    /// local copies, and a count that never falls below the real one only ever stops a draw, never lets one through).
    pub fn stop(&self, need: &MeshNeed) -> Option<&'static str> {
        if !self.extension {
            return Some(NO_EXTENSION);
        }
        if !self.mesh_shader {
            return Some(NO_FEATURE);
        }
        if need.shared_bytes > self.max_shared_memory_size {
            return Some(SHARED_MEMORY);
        }
        if need.lanes > self.max_work_group_invocations || need.lanes > self.max_work_group_size[0] {
            return Some(INVOCATIONS);
        }
        if need.out_vertices > self.max_output_vertices {
            return Some(OUTPUT_VERTICES);
        }
        if need.out_primitives > self.max_output_primitives {
            return Some(OUTPUT_PRIMITIVES);
        }
        // maxMeshOutputComponents: "the maximum number of components of output variables which can be output from the mesh shader stage",
        // read per output kind (the components of one vertex and the components of one primitive each within it).
        if need.components_per_vertex.max(need.components_per_primitive) > self.max_output_components {
            return Some(OUTPUT_COMPONENTS);
        }
        let bytes = need.out_vertices.saturating_mul(need.components_per_vertex.div_ceil(4) * 16)
            .saturating_add(need.out_primitives.saturating_mul(need.components_per_primitive.div_ceil(4) * 16));
        if bytes > self.max_output_memory_size {
            return Some(OUTPUT_MEMORY);
        }
        if need.layers > self.max_output_layers.max(1) {
            return Some(OUTPUT_LAYERS);
        }
        if self.max_work_group_count[0] == 0 || self.max_work_group_total_count == 0 {
            return Some(GROUP_COUNT);
        }
        // The translator's cross-lane code is written for 32 lanes (`offer_modes`): the stage must run with 32, by default or by requirement.
        if self.subgroup_size != 32 && !self.subgroup_32_requirable {
            return Some(SUBGROUP_SIZE);
        }
        None
    }

    /// How a draw of `groups` workgroups is launched: `(per, launches)`, each launch `vkCmdDrawMeshTasksEXT(per, 1, 1)` except the last, which
    /// takes the rest. A draw within `maxMeshWorkGroupCount[0]` and `maxMeshWorkGroupTotalCount` is one launch; a larger one is split, and each
    /// split is a counted line of the report (`launches - 1` extra launches). `None` for a device that offers no group count.
    pub fn launches(&self, groups: u32) -> Option<(u32, u32)> {
        let per = self.max_work_group_count[0].min(self.max_work_group_total_count);
        if per == 0 {
            return None;
        }
        Some((per.min(groups.max(1)), groups.div_ceil(per)))
    }

    /// Whether one launch of `groups` workgroups (x) and `instances` (y) is within the device's group counts: each of x, y within `maxMeshWorkGroupCount`
    /// and the product within `maxMeshWorkGroupTotalCount`. A draw past them is a named stop (`GROUP_COUNT`): the shader reads its group's number from
    /// the launch, so a split launch has no form (its second part would start again at group 0).
    pub fn fits(&self, groups: u32, instances: u32) -> bool {
        groups <= self.max_work_group_count[0]
            && instances <= self.max_work_group_count[1]
            && u64::from(groups) * u64::from(instances) <= u64::from(self.max_work_group_total_count)
    }

    /// Reads the mesh facts of `pdev` where the device offers the extension (once per device, with the rest of the report).
    pub fn query(instance: &ash::Instance, pdev: vk::PhysicalDevice, extensions: &std::collections::BTreeSet<String>, p13: &vk::PhysicalDeviceVulkan13Properties<'_>, subgroup_size: u32, subgroup_size_control: bool) -> Self {
        if !extensions.contains(EXTENSION) {
            return Self::default();
        }
        let mut mesh = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut mesh);
        let mut feat = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut feat);
        // SAFETY: `instance` and `pdev` are live handles of one instance; each query writes only the one structure it chains.
        unsafe {
            instance.get_physical_device_properties2(pdev, &mut p2);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let required = p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::MESH_EXT);
        Self {
            extension: true,
            mesh_shader: feat.mesh_shader != 0,
            task_shader: feat.task_shader != 0,
            max_work_group_total_count: mesh.max_mesh_work_group_total_count,
            max_work_group_count: mesh.max_mesh_work_group_count,
            max_work_group_invocations: mesh.max_mesh_work_group_invocations,
            max_work_group_size: mesh.max_mesh_work_group_size,
            max_shared_memory_size: mesh.max_mesh_shared_memory_size,
            max_output_components: mesh.max_mesh_output_components,
            max_output_vertices: mesh.max_mesh_output_vertices,
            max_output_primitives: mesh.max_mesh_output_primitives,
            max_output_layers: mesh.max_mesh_output_layers,
            max_output_memory_size: mesh.max_mesh_output_memory_size,
            subgroup_size,
            subgroup_32_requirable: required && subgroup_size_control && p13.min_subgroup_size <= 32 && 32 <= p13.max_subgroup_size,
        }
    }

    /// A made-up report of a device that offers the mesh stage with generous limits (tests).
    #[cfg(test)]
    pub fn everything() -> Self {
        Self {
            extension: true,
            mesh_shader: true,
            task_shader: false,
            max_work_group_total_count: 4_194_304,
            max_work_group_count: [65_535, 65_535, 65_535],
            max_work_group_invocations: 128,
            max_work_group_size: [128, 128, 128],
            max_shared_memory_size: 28_672,
            max_output_components: 128,
            max_output_vertices: 256,
            max_output_primitives: 256,
            max_output_layers: 8,
            max_output_memory_size: 32_768,
            subgroup_size: 32,
            subgroup_32_requirable: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The game's two programs at wave 32 and 64 (LDS 19 and 30 units of 128 dwords).
    fn need(lanes: u32, lds_units: u32) -> MeshNeed {
        MeshNeed { lanes, shared_bytes: lds_units * 512, out_vertices: lanes, out_primitives: lanes, components_per_vertex: 16, components_per_primitive: 2, layers: 1 }
    }

    #[test]
    fn mesh_route_follows_the_device_report() {
        let full = MeshOffer::everything();
        for (lanes, lds) in [(32, 19), (64, 19), (32, 30), (64, 30)] {
            assert_eq!(full.stop(&need(lanes, lds)), None, "{lanes} lanes, {lds} units");
        }
        // No extension, and the extension without the feature: each its own name, in this order.
        assert_eq!(MeshOffer::default().stop(&need(32, 19)), Some(NO_EXTENSION));
        assert_eq!(MeshOffer { mesh_shader: false, ..full }.stop(&need(32, 19)), Some(NO_FEATURE));
        assert_eq!(MeshOffer { extension: false, ..full }.stop(&need(32, 19)), Some(NO_EXTENSION));
        // Each limit one under what the program needs.
        let n = need(64, 30);
        assert_eq!(MeshOffer { max_shared_memory_size: n.shared_bytes - 1, ..full }.stop(&n), Some(SHARED_MEMORY));
        assert_eq!(MeshOffer { max_work_group_invocations: 63, ..full }.stop(&n), Some(INVOCATIONS));
        assert_eq!(MeshOffer { max_work_group_size: [63, 64, 64], ..full }.stop(&n), Some(INVOCATIONS));
        assert_eq!(MeshOffer { max_output_vertices: 63, ..full }.stop(&n), Some(OUTPUT_VERTICES));
        assert_eq!(MeshOffer { max_output_primitives: 63, ..full }.stop(&n), Some(OUTPUT_PRIMITIVES));
        assert_eq!(MeshOffer { max_output_components: 15, ..full }.stop(&n), Some(OUTPUT_COMPONENTS));
        assert_eq!(MeshOffer { max_output_memory_size: 64 * 64 + 64 * 16 - 1, ..full }.stop(&n), Some(OUTPUT_MEMORY));
        assert_eq!(MeshOffer { max_output_memory_size: 64 * 64 + 64 * 16, ..full }.stop(&n), None);
        assert_eq!(MeshOffer { max_output_layers: 1, ..full }.stop(&MeshNeed { layers: 2, ..n }), Some(OUTPUT_LAYERS));
        assert_eq!(MeshOffer { max_output_layers: 2, ..full }.stop(&MeshNeed { layers: 2, ..n }), None);
        assert_eq!(MeshOffer { max_work_group_count: [0; 3], ..full }.stop(&n), Some(GROUP_COUNT));
        assert_eq!(MeshOffer { max_work_group_total_count: 0, ..full }.stop(&n), Some(GROUP_COUNT));
        // The stage's subgroup size: 32 by default, or by requirement; 64 with no way to ask for 32 is a stop.
        assert_eq!(MeshOffer { subgroup_size: 64, subgroup_32_requirable: false, ..full }.stop(&n), Some(SUBGROUP_SIZE));
        assert_eq!(MeshOffer { subgroup_size: 64, subgroup_32_requirable: true, ..full }.stop(&n), None);
        assert_eq!(MeshOffer { subgroup_size: 32, subgroup_32_requirable: false, ..full }.stop(&n), None);
        // The task shader is never needed: a device without one is the same route.
        assert_eq!(MeshOffer { task_shader: true, ..full }.stop(&n), full.stop(&n));
    }

    /// A launch is within the device's counts for each of its two dimensions and for their product.
    #[test]
    fn a_launch_fits_the_device_group_counts_in_each_dimension_and_in_total() {
        let m = MeshOffer { max_work_group_count: [100, 10, 1], max_work_group_total_count: 500, ..MeshOffer::everything() };
        assert!(m.fits(100, 5) && m.fits(0, 1) && m.fits(50, 10));
        assert!(!m.fits(101, 1), "x past the count");
        assert!(!m.fits(1, 11), "y past the count");
        assert!(!m.fits(100, 6), "the product past the total");
        assert!(!MeshOffer::NONE.fits(1, 1));
    }

    #[test]
    fn mesh_launches_split_only_past_the_group_count_limits() {
        let full = MeshOffer::everything();
        assert_eq!(full.launches(1), Some((1, 1)));
        assert_eq!(full.launches(65_535), Some((65_535, 1)));
        assert_eq!(full.launches(65_536), Some((65_535, 2)));
        assert_eq!(full.launches(0), Some((1, 0)));
        // The total count binds when it is the smaller.
        assert_eq!(MeshOffer { max_work_group_total_count: 1000, ..full }.launches(2500), Some((1000, 3)));
        assert_eq!(MeshOffer { max_work_group_count: [0; 3], ..full }.launches(5), None);
    }
}
