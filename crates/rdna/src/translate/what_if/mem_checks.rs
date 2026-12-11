//! CPU-only replay checks shared with memory lowering.
//! Domains vary typed fields of decoded instructions. Proofs inspect the
//! producer of a module value; they never create a placeholder SPIR-V id.

use super::{Projection, Site, Verdict, Visit};
use crate::seal::{Evaluation, Off};
use crate::{
    Enc, Inst,
    analysis::Plan,
    format,
    translate::{self as tr, ImageDim, NumClass, ResSpec, Spec, Stage, mem, mem::decisions, preflight},
};

const PS: &str = "AMD RDNA2 ISA §3.12; gfx103 SPI_PS_INPUT_ADDR; AMD LLPC BuiltInSampleId; Vulkan Shader Interfaces, SampleId and SampleMask";
const COMPUTE: &str = "AMD RDNA2 ISA §3.12 Compute Shader Initial Wave State; gfx103 COMPUTE_PGM_RSRC2 and COMPUTE_NUM_THREAD; Vulkan WorkgroupId";
const SMEM: &str = "AMD RDNA2 ISA §§7.2, 13.2.1 SMEM; Tables 73–74";
const INTERP: &str =
    "AMD RDNA2 ISA §13.4.1 VINTRP, Table 93; Vulkan Fragment Shader Barycentric Interpolation";
const BUFFER_FORMAT: &str = "AMD RDNA2 ISA Tables 37, 47 and §13.6.1 MTBUF FORMAT; AMD/Mesa GFX10_FORMAT; Vulkan Vertex Input and Texel Buffers";
const BUFFER: &str = "AMD RDNA2 ISA §13.6, Tables 96–99 MTBUF and MUBUF";
const GLOBAL: &str = "AMD RDNA2 ISA §13.8.1, Tables 102–103 FLAT/GLOBAL";
const IMAGE: &str = "AMD RDNA2 ISA §§9, 13.7.1, Tables 100–101 MIMG; Vulkan Storage Image and Storage Image Texel Buffers";
const SAMPLE: &str =
    "AMD RDNA2 ISA §9, Tables 100–101 MIMG; SPIR-V OpImageQueryLod and Image Operands";
const TABLE: &str =
    "AMD RDNA2 ISA §§7.2, 9.2 SMEM and image resources; native table declaration in translate_with";
const RING: &str =
    "Vulkan Push Constant Interface; native refusal-ring declarations in translate_with";
const EXPORT: &str = "AMD RDNA2 ISA Tables 56 and 106 EXP TARGET; gfx103 PA_CL_VS_OUT_CNTL";
const DS: &str = "AMD RDNA2 ISA §§11, 13.5.1, Tables 94–95 DS; Vulkan Workgroup Storage Class";

macro_rules! sites {
    ($( $key:ident, $id:literal, $reason:literal, $mode:literal, $source:ident; )*) => {
        $(pub(in crate::translate) const $key: &Site = &Site {
            id: $id, refusal: $reason, source: $source, stand_in: $mode,
        };)*
    };
}

sites! {
    COVERAGE, "site.93e0de6774d0.1", "pixel_sample_coverage_unproved", "P", PS;
    WORKGROUP, "site.2241c201b023.1", "compute_workgroup_id_unemitted", "P", COMPUTE;
    TG_SUBGROUP, "site.7051c1c58ffe.1", "tg_size_subgroup_waves", "P", COMPUTE;
    TG_WAVES, "site.92eb11bce022.1", "tg_size_waves_over_field", "V", COMPUTE;
    SMEM_ADDRESS, "site.1a37e6bef946.1", "scalar_load_address_unresolved", "P", SMEM;
    SMEM_RESOURCE, "site.670a2111c6e2.1", "scalar_buffer_resource_missing", "P", SMEM;
    SMEM_FORM, "site.356a33eff6e7.1", "scalar_memory_form_unsupported", "V", SMEM;
    INTERP_LAYOUT, "site.6531bf24aad5.1", "interp_geometry_inputs_selected", "P", INTERP;
    INTERP_LOAD, "site.7d8aa2b70031.1", "interp_geometry_input_load_selected", "P", INTERP;
    BARYCENTRIC, "site.2d34c12bacf3.1", "interp_barycentric_input_unemitted", "P", INTERP;
    FLOAT_LOAD, "site.b1d39b94679c.1", "float_buffer_load_component_width", "V", BUFFER_FORMAT;
    FLOAT_STORE, "site.08c8d83dacfb.1", "float_buffer_store_component_width", "V", BUFFER_FORMAT;
    RT_STORE, "site.34f17488923c.1", "runtime_format_store_inputs_unemitted", "P", BUFFER_FORMAT;
    RT_LOAD, "site.dc0a832c65a9.1", "runtime_format_load_inputs_unemitted", "P", BUFFER_FORMAT;
    SWZ_KIND, "site.b1738eddd7f0.1", "swizzled_buffer_address_entry_missing", "P", BUFFER_FORMAT;
    SWZ_RANGE, "site.641d1a378994.1", "swizzled_buffer_address_range_unemitted", "P", BUFFER_FORMAT;
    BUFFER_FLAGS, "site.d4229ad0f742.1", "translation_buffer_lds_tfe_unsupported", "V", BUFFER;
    ATTR_VAR, "site.e17bf32cd193.1", "vertex_attribute_input_unemitted", "P", BUFFER_FORMAT;
    ATTR_PLAN, "site.79e08c4f5c12.1", "vertex_attribute_plan_missing", "P", BUFFER_FORMAT;
    RAW_PLAN, "site.2bc21d5736f9.1", "raw_texel_access_plan_missing", "P", BUFFER_FORMAT;
    RAW_LOAD_FN, "site.8b79dbfb9c0d.1", "raw_texel_load_function_unemitted", "P", BUFFER_FORMAT;
    TEXEL_PLAN, "site.9fd7b284dba7.1", "texel_access_plan_missing", "P", BUFFER_FORMAT;
    TEXEL_CLASS, "site.b7759e8b7e14.1", "texel_view_class_missing", "P", BUFFER_FORMAT;
    TEXEL_WRITE, "site.8de7d7c9eef7.1", "texel_store_view_not_storage", "P", BUFFER_FORMAT;
    GLOBAL_RESOURCE, "site.983b1d3d20c0.1", "global_base_resource_missing", "P", GLOBAL;
    BUFFER_LOAD_D16, "site.2eb0448bf6a7.1", "buffer_formatted_load_d16_unsupported", "V", BUFFER;
    BUFFER_STORE_D16, "site.2eb0448bf6a7.2", "buffer_formatted_store_d16_unsupported", "V", BUFFER;
    BUFFER_LOAD, "site.6b8473baeace.1", "buffer_load_form_unsupported", "V", BUFFER;
    BUFFER_STORE, "site.1591f9d36087.1", "buffer_store_form_unsupported", "V", BUFFER;
    BUFFER_ATOMIC, "site.1591f9d36087.2", "buffer_atomic_form_unsupported", "V", BUFFER;
    BUFFER_FORM, "site.1591f9d36087.3", "buffer_memory_form_unsupported", "V", BUFFER;
    IMAGE_RESOURCE, "site.f8d3faf7c435.1", "image_resource_missing", "P", IMAGE;
    IMAGE_PACKED, "site.02cec22ba216.1", "image_a16_d16_unsupported", "V", IMAGE;
    IMAGE_WRITE, "site.30e55a144888.1", "image_store_view_not_storage", "P", IMAGE;
    IMAGE_MIP, "site.cb8aec359430.1", "image_store_mip_view_unemitted", "P", IMAGE;
    IMAGE_ATOMIC_VIEW, "site.12ce99eb8023.1", "image_atomic_view_not_integer_storage", "P", IMAGE;
    IMAGE_ATOMIC_FORM, "site.d3541361a219.1", "image_atomic_form_unsupported", "V", IMAGE;
    IMAGE_FORM, "site.f6dac0f34cc2.1", "image_memory_form_unsupported", "V", IMAGE;
    TABLE_INDEX, "site.a49052c3aeab.1", "image_table_index_offset_unemitted", "P", TABLE;
    TABLE_ENTRY, "site.dcc59730564a.1", "image_table_entry_offset_unemitted", "P", TABLE;
    TABLE_PAIR, "site.baaa5798d2cd.1", "image_table_pair_offset_unemitted", "P", TABLE;
    RING_VALUES, "site.c16142be28f7.1", "refusal_ring_values_unemitted", "P", RING;
    RING_FUNCTION, "site.45827e44b624.1", "refusal_ring_function_unemitted", "P", RING;
    RING_PUSH, "site.a871e3964204.1", "refusal_ring_push_constants_unemitted", "P", RING;
    SAMPLER, "site.5ae30768ff03.1", "sample_sampler_missing", "P", IMAGE;
    QUERY_STAGE, "site.da375c805373.1", "image_get_lod_stage_unsupported", "P", SAMPLE;
    CUBE_GRAD, "site.02384bdfd6ae.1", "cube_derivatives_replaced", "V", SAMPLE;
    MIN_LOD, "site.6466ec1eb0ca.1", "image_min_lod_clamp_ignored", "V", SAMPLE;
    POSITION, "site.5f732b233b0f.1", "export_pos_channels_undefined", "V", EXPORT;
    GDS_BINDING, "site.1091fa02e1f4.1", "gds_binding_missing", "P", DS;
    GDS_BARRIER, "site.f710d160bf62.1", "gds_wave_sync_ignored", "V", DS;
    GDS_ORDERED, "site.7306bc11709f.1", "gds_ordered_count_approximated", "V", DS;
    GDS_ATOMIC, "site.11dcc0fc5ca0.1", "gds_form_unsupported", "V", DS;
    DS_OFFSET, "site.dab8244cfd43.1", "ds_permute_offset1_unsupported", "V", DS;
    DS_FORWARD, "site.0dfb9f2c31c5.1", "ds_permute_forward_approximated", "V", DS;
    DS_LDS, "site.afc34af9c37e.1", "ds_lds_unemitted", "P", DS;
    DS_ATOMIC, "site.950707713cc5.1", "ds_atomic_form_unsupported", "V", DS;
    DS_FORM, "site.3e0aceb8e04a.1", "ds_lds_form_unsupported", "V", DS;
}

/// Operand survey and estimates for the replay report.
#[derive(Clone, Copy, Debug)]
pub struct MemoryVisit {
    visit: Visit,
    pub selector: bool,
}

impl MemoryVisit {
    pub fn visit(self) -> Visit {
        self.visit
    }

}

#[derive(Clone, Copy)]
pub(in crate::translate) struct Checked<T> {
    pub value: T,
    site: &'static Site,
    pass: bool,
}

impl<T> Checked<T> {
    fn visit(self, pc: Option<u32>, proof: Option<&'static str>) -> MemoryVisit {
        self.decision().visit(pc, proof)
    }
}

// Reports describe operands and projected domains without issuing evidence.
#[inline]
fn coverage(per_sample: bool) -> Checked<bool> {
    let value = decisions::decide_coverage(&mut Evaluation::<Off>::off(), per_sample);
    Checked { site: COVERAGE, pass: value, value }
}

#[inline]
fn subgroup_waves(subgroup: bool) -> Checked<bool> {
    let value = decisions::decide_subgroup_waves(&mut Evaluation::<Off>::off(), subgroup);
    Checked { site: TG_SUBGROUP, pass: value, value }
}

#[inline]
fn wave_count(waves: u64) -> Checked<bool> {
    let value = decisions::decide_wave_count(&mut Evaluation::<Off>::off(), waves);
    Checked { site: TG_WAVES, pass: value, value }
}

#[inline]
fn buffer_flags(ins: &Inst) -> Checked<bool> {
    let value = decisions::decide_buffer_flags(&mut Evaluation::<Off>::off(), ins);
    Checked { site: BUFFER_FLAGS, pass: value, value }
}

#[inline]
fn attr_var(declared: bool, raw: bool) -> Checked<bool> {
    let value = decisions::decide_attr_var(&mut Evaluation::<Off>::off(), declared, raw);
    Checked { site: ATTR_VAR, pass: value, value }
}

#[inline]
fn texel_write(storage: bool) -> Checked<bool> {
    let value = decisions::decide_texel_write(&mut Evaluation::<Off>::off(), storage);
    Checked { site: TEXEL_WRITE, pass: value, value }
}

#[inline]
fn buffer_load_d16(suffix: &str) -> Checked<bool> {
    let value = decisions::decide_buffer_load_d16(&mut Evaluation::<Off>::off(), suffix);
    Checked { site: BUFFER_LOAD_D16, pass: value, value }
}

#[inline]
fn buffer_store_d16(suffix: &str) -> Checked<bool> {
    let value = decisions::decide_buffer_store_d16(&mut Evaluation::<Off>::off(), suffix);
    Checked { site: BUFFER_STORE_D16, pass: value, value }
}

#[inline]
fn buffer_atomic(op: &str) -> Checked<bool> {
    let value = decisions::decide_buffer_atomic(&mut Evaluation::<Off>::off(), op);
    Checked { site: BUFFER_ATOMIC, pass: value, value }
}

#[inline]
fn image_packed(name: &str, a16: bool, d16: bool) -> Checked<bool> {
    let value = decisions::decide_image_packed(&mut Evaluation::<Off>::off(), name, a16, d16);
    Checked { site: IMAGE_PACKED, pass: value, value }
}

#[inline]
fn image_write(storage: bool) -> Checked<bool> {
    let value = decisions::decide_image_write(&mut Evaluation::<Off>::off(), storage);
    Checked { site: IMAGE_WRITE, pass: value, value }
}

#[inline]
fn image_mip(mips: bool) -> Checked<bool> {
    let value = decisions::decide_image_mip(&mut Evaluation::<Off>::off(), mips);
    Checked { site: IMAGE_MIP, pass: value, value }
}

#[inline]
fn query_stage(stage: Stage) -> Checked<bool> {
    let value = decisions::decide_query_stage(&mut Evaluation::<Off>::off(), stage);
    Checked { site: QUERY_STAGE, pass: value, value }
}

#[inline]
fn cube_grad(derivatives: bool) -> Checked<bool> {
    let value = decisions::decide_cube_grad(&mut Evaluation::<Off>::off(), derivatives);
    Checked { site: CUBE_GRAD, pass: value, value }
}

#[inline]
fn min_lod(clamp: bool, lod: bool) -> Checked<bool> {
    let value = decisions::decide_min_lod(&mut Evaluation::<Off>::off(), clamp, lod);
    Checked { site: MIN_LOD, pass: value, value }
}

#[inline]
fn position(target: u32, layout: bool) -> Checked<bool> {
    let value = decisions::decide_position(&mut Evaluation::<Off>::off(), target, layout);
    Checked { site: POSITION, pass: value, value }
}

#[inline]
fn gds_barrier(name: &str) -> Checked<bool> {
    let value = decisions::decide_gds_barrier(&mut Evaluation::<Off>::off(), name);
    Checked { site: GDS_BARRIER, pass: value, value }
}

#[inline]
fn gds_ordered(name: &str) -> Checked<bool> {
    let value = decisions::decide_gds_ordered(&mut Evaluation::<Off>::off(), name);
    Checked { site: GDS_ORDERED, pass: value, value }
}

#[inline]
fn ds_offset(offset1: u32) -> Checked<bool> {
    let value = decisions::decide_ds_offset(&mut Evaluation::<Off>::off(), offset1);
    Checked { site: DS_OFFSET, pass: value, value }
}

#[inline]
fn ds_forward(name: &str) -> Checked<bool> {
    let value = decisions::decide_ds_forward(&mut Evaluation::<Off>::off(), name);
    Checked { site: DS_FORWARD, pass: value, value }
}

#[inline]
fn image_atomic_form(op: &str) -> Checked<bool> {
    let value = decisions::decide_image_atomic_form(&mut Evaluation::<Off>::off(), op);
    Checked { site: IMAGE_ATOMIC_FORM, pass: value, value }
}

#[inline]
fn smem_address<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_smem_address(&mut Evaluation::<Off>::off(), value);
    Checked { site: SMEM_ADDRESS, pass: value.is_some(), value }
}

#[inline]
fn smem_resource<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = value;
    Checked { site: SMEM_RESOURCE, pass: value.is_some(), value }
}

#[inline]
fn barycentric<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_barycentric(&mut Evaluation::<Off>::off(), value);
    Checked { site: BARYCENTRIC, pass: value.is_some(), value }
}

#[inline]
fn rt_store<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_rt_store(&mut Evaluation::<Off>::off(), value);
    Checked { site: RT_STORE, pass: value.is_some(), value }
}

#[inline]
fn rt_load<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_rt_load(&mut Evaluation::<Off>::off(), value);
    Checked { site: RT_LOAD, pass: value.is_some(), value }
}

#[inline]
fn swz_kind<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_swz_kind(&mut Evaluation::<Off>::off(), value);
    Checked { site: SWZ_KIND, pass: value.is_some(), value }
}

#[inline]
fn swz_range<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_swz_range(&mut Evaluation::<Off>::off(), value);
    Checked { site: SWZ_RANGE, pass: value.is_some(), value }
}

#[inline]
fn attr_plan<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_attr_plan(&mut Evaluation::<Off>::off(), value);
    Checked { site: ATTR_PLAN, pass: value.is_some(), value }
}

#[inline]
fn raw_plan<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_raw_plan(&mut Evaluation::<Off>::off(), value);
    Checked { site: RAW_PLAN, pass: value.is_some(), value }
}

#[inline]
fn raw_load_fn<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_raw_load_fn(&mut Evaluation::<Off>::off(), value);
    Checked { site: RAW_LOAD_FN, pass: value.is_some(), value }
}

#[inline]
fn texel_plan<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_texel_plan(&mut Evaluation::<Off>::off(), value);
    Checked { site: TEXEL_PLAN, pass: value.is_some(), value }
}

#[inline]
fn global_resource<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = value;
    Checked { site: GLOBAL_RESOURCE, pass: value.is_some(), value }
}

#[inline]
fn image_resource<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = value;
    Checked { site: IMAGE_RESOURCE, pass: value.is_some(), value }
}

#[inline]
fn table_index<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_table_index(&mut Evaluation::<Off>::off(), value);
    Checked { site: TABLE_INDEX, pass: value.is_some(), value }
}

#[inline]
fn table_entry<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_table_entry(&mut Evaluation::<Off>::off(), value);
    Checked { site: TABLE_ENTRY, pass: value.is_some(), value }
}

#[inline]
fn table_pair<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_table_pair(&mut Evaluation::<Off>::off(), value);
    Checked { site: TABLE_PAIR, pass: value.is_some(), value }
}

#[inline]
fn ring_values<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_ring_values(&mut Evaluation::<Off>::off(), value);
    Checked { site: RING_VALUES, pass: value.is_some(), value }
}

#[inline]
fn ring_function<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_ring_function(&mut Evaluation::<Off>::off(), value);
    Checked { site: RING_FUNCTION, pass: value.is_some(), value }
}

#[inline]
fn ring_push<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_ring_push(&mut Evaluation::<Off>::off(), value);
    Checked { site: RING_PUSH, pass: value.is_some(), value }
}

#[inline]
fn sampler<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_sampler(&mut Evaluation::<Off>::off(), value);
    Checked { site: SAMPLER, pass: value.is_some(), value }
}

#[inline]
fn gds_binding<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_gds_binding(&mut Evaluation::<Off>::off(), value);
    Checked { site: GDS_BINDING, pass: value.is_some(), value }
}

#[inline]
fn ds_lds<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_ds_lds(&mut Evaluation::<Off>::off(), value);
    Checked { site: DS_LDS, pass: value.is_some(), value }
}

#[inline]
fn gds_atomic<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_gds_atomic(&mut Evaluation::<Off>::off(), value);
    Checked { site: GDS_ATOMIC, pass: value.is_some(), value }
}

#[inline]
fn ds_atomic<T>(value: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_ds_atomic(&mut Evaluation::<Off>::off(), value);
    Checked { site: DS_ATOMIC, pass: value.is_some(), value }
}

#[inline]
fn workgroup<A, B>(batch: Option<A>, builtin: Option<B>) -> Checked<Option<Result<A, B>>> {
    let value = decisions::decide_workgroup(&mut Evaluation::<Off>::off(), batch, builtin);
    Checked { site: WORKGROUP, pass: value.is_some(), value }
}

#[inline]
fn interp_layout<T>(geometry: Option<T>) -> Checked<Option<T>> {
    let value = decisions::decide_interp_layout(&mut Evaluation::<Off>::off(), geometry);
    Checked { site: INTERP_LAYOUT, pass: value.is_none(), value }
}

#[inline]
fn interp_load<T, G>(variable: Result<T, G>) -> Checked<Result<T, G>> {
    let value = decisions::decide_interp_load(&mut Evaluation::<Off>::off(), variable);
    Checked { site: INTERP_LOAD, pass: value.is_ok(), value }
}

#[inline]
fn image_atomic_view<T>(element: Option<T>, storage: bool, mips: bool, class: NumClass) -> Checked<Option<T>> {
    let value = decisions::decide_image_atomic_view(&mut Evaluation::<Off>::off(), element, storage, mips, class);
    Checked { site: IMAGE_ATOMIC_VIEW, pass: value.is_some(), value }
}

#[inline]
fn float_load(bits: u32) -> Checked<u32> {
    let value = decisions::decide_float_load(&mut Evaluation::<Off>::off(), bits);
    Checked { site: FLOAT_LOAD, pass: matches!(value, 10 | 11 | 16 | 32), value }
}

#[inline]
fn float_store(bits: u32) -> Checked<u32> {
    let value = decisions::decide_float_store(&mut Evaluation::<Off>::off(), bits);
    Checked { site: FLOAT_STORE, pass: matches!(value, 16 | 32), value }
}

#[inline]
fn texel_class(class: NumClass) -> Checked<NumClass> {
    let value = decisions::decide_texel_class(&mut Evaluation::<Off>::off(), class);
    Checked { site: TEXEL_CLASS, pass: !matches!(value, NumClass::Any), value }
}

#[inline]
fn smem_form(name: &str) -> Checked<ScalarForm> {
    let value = decisions::decide_smem_form(&mut Evaluation::<Off>::off(), name);
    Checked { site: SMEM_FORM, pass: !matches!(value, ScalarForm::Unsupported), value }
}

#[inline]
fn buffer_form(name: &str) -> Checked<MemForm<'_>> {
    let value = decisions::decide_buffer_form(&mut Evaluation::<Off>::off(), name);
    Checked { site: BUFFER_FORM, pass: !matches!(value, MemForm::Unsupported), value }
}

#[inline]
fn buffer_load(kind: &str) -> Checked<LoadForm> {
    let value = decisions::decide_buffer_load(&mut Evaluation::<Off>::off(), kind);
    Checked { site: BUFFER_LOAD, pass: !matches!(value, LoadForm::Unsupported), value }
}

#[inline]
fn buffer_store(kind: &str) -> Checked<StoreForm> {
    let value = decisions::decide_buffer_store(&mut Evaluation::<Off>::off(), kind);
    Checked { site: BUFFER_STORE, pass: !matches!(value, StoreForm::Unsupported), value }
}

#[inline]
fn image_form(name: &str) -> Checked<ImageForm<'_>> {
    let value = decisions::decide_image_form(&mut Evaluation::<Off>::off(), name);
    Checked { site: IMAGE_FORM, pass: !matches!(value, ImageForm::Unsupported), value }
}

#[inline]
fn ds_form(name: &str) -> Checked<DsForm> {
    let value = decisions::decide_ds_form(&mut Evaluation::<Off>::off(), name);
    Checked { site: DS_FORM, pass: !matches!(value, DsForm::Unsupported), value }
}
#[derive(Clone, Copy)]
pub(in crate::translate) enum ScalarForm {
    CacheOrProbe,
    TimerOrWave,
    Unsupported,
}

#[derive(Clone, Copy)]
pub(in crate::translate) enum MemForm<'a> {
    FormatLoad(&'a str),
    FormatStore(&'a str),
    Load(&'a str),
    Store(&'a str),
    Atomic(&'a str),
    Unsupported,
}

#[derive(Clone, Copy)]
pub(in crate::translate) enum LoadForm {
    Narrow,
    Dwords(u32),
    Half,
    Unsupported,
}

#[derive(Clone, Copy)]
pub(in crate::translate) enum StoreForm {
    Dwords(u32),
    Narrow,
    Unsupported,
}

#[derive(Clone, Copy)]
pub(in crate::translate) enum ImageForm<'a> {
    Load,
    Store,
    Atomic(&'a str),
    Info,
    Sample,
    Unsupported,
}

#[derive(Clone, Copy)]
pub(in crate::translate) enum Atomic {
    Swap,
    CompareSwap,
    Add,
    Sub,
    SMin,
    UMin,
    SMax,
    UMax,
    And,
    Or,
    Xor,
}

#[inline]
pub(in crate::translate) fn atomic(op: &str) -> Option<Atomic> {
    Some(match op {
        "swap" => Atomic::Swap,
        "cmpswap" => Atomic::CompareSwap,
        "add" => Atomic::Add,
        "sub" => Atomic::Sub,
        "smin" | "min_i32" => Atomic::SMin,
        "umin" | "min_u32" => Atomic::UMin,
        "smax" | "max_i32" => Atomic::SMax,
        "umax" | "max_u32" => Atomic::UMax,
        "and" => Atomic::And,
        "or" => Atomic::Or,
        "xor" => Atomic::Xor,
        _ => return None,
    })
}

pub(in crate::translate) fn gds_opcode(name: &str) -> Option<Atomic> {
    let op = name.trim_start_matches("ds_").replace("_rtn", "");
    let op = op
        .trim_end_matches("_u32")
        .trim_end_matches("_i32")
        .trim_end_matches("_b32");
    atomic(match op {
        "min" if name.ends_with("i32") => "smin",
        "max" if name.ends_with("i32") => "smax",
        "min" => "umin",
        "max" => "umax",
        "wrxchg" => "swap",
        op => op,
    })
}

pub(in crate::translate) fn ds_opcode(name: &str) -> Option<Atomic> {
    let op = name.trim_start_matches("ds_").replace("_rtn", "");
    let signed = op.ends_with("_i32");
    let op = op
        .trim_end_matches("_u32")
        .trim_end_matches("_i32")
        .trim_end_matches("_b32");
    atomic(match op {
        "min" if signed => "smin",
        "max" if signed => "smax",
        "min" => "umin",
        "max" => "umax",
        "wrxchg" => "swap",
        "cmpst" => "cmpswap",
        op => op,
    })
}


#[derive(Clone, Copy)]
pub(in crate::translate) enum DsForm {
    Write,
    WritePair,
    WriteNarrow,
    Read,
    ReadPair,
    ReadNarrow,
    Atomic,
    Unsupported,
}

#[derive(Clone, Copy, Debug)]
struct Decision {
    site: &'static Site,
    pass: bool,
}

impl Decision {
    fn visit(self, pc: Option<u32>, proof: Option<&'static str>) -> MemoryVisit {
        let verdict = match proof {
            Some(proof) => Verdict::Assumed {
                pass: self.pass,
                proof,
            },
            None => Verdict::Exact(self.pass),
        };
        self.with_verdict(pc, verdict)
    }

    fn with_verdict(self, pc: Option<u32>, verdict: Verdict) -> MemoryVisit {
        MemoryVisit {
            visit: Visit {
                site: self.site,
                operand: pc.map(u64::from),
                verdict,
            },
            selector: self.site == INTERP_LAYOUT || self.site == INTERP_LOAD,
        }
    }
}

impl<T> Checked<T> {
    fn decision(&self) -> Decision {
        Decision {
            site: self.site,
            pass: self.pass,
        }
    }
}

type Report<'a> = &'a mut dyn FnMut(MemoryVisit);

fn project(
    pc: Option<u32>,
    fields: &'static str,
    encodings: u8,
    test: impl Fn(u8) -> Option<Decision>,
    visit: Report<'_>,
) {
    let mut domain = Projection {
        fields,
        encodings,
        applicable_bits: 0,
        pass_bits: 0,
    };
    let mut sample = None;
    for i in 0..encodings {
        if let Some(decision) = test(i) {
            debug_assert!(sample.is_none_or(|prior: Decision| prior.site == decision.site));
            sample = Some(decision);
            domain.observe(i, Some(decision.pass));
        }
    }
    if let Some(mark) = sample {
        visit(mark.with_verdict(pc, Verdict::Projected(domain)));
    }
}

#[derive(Clone, Copy)]
struct FormChecks {
    checks: [Option<Decision>; 3],
}

impl FormChecks {
    fn new<T>(form: Checked<T>, detail: Option<Decision>) -> Self {
        Self {
            checks: [Some(form.decision()), detail, None],
        }
    }

    fn none() -> Self {
        Self { checks: [None; 3] }
    }
}

fn buffer_forms(name: &str) -> FormChecks {
    let form = buffer_form(name);
    let detail = match form.value {
        MemForm::FormatLoad(suffix) => Some(buffer_load_d16(suffix).decision()),
        MemForm::FormatStore(suffix) => Some(buffer_store_d16(suffix).decision()),
        MemForm::Load(kind) => Some(buffer_load(kind).decision()),
        MemForm::Store(kind) => Some(buffer_store(kind).decision()),
        MemForm::Atomic(op) => Some(buffer_atomic(op).decision()),
        MemForm::Unsupported => None,
    };
    FormChecks::new(form, detail)
}

fn smem_forms(name: &str) -> FormChecks {
    if name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword") {
        return FormChecks::none();
    }
    FormChecks::new(smem_form(name), None)
}

fn image_forms(name: &str) -> FormChecks {
    let form = image_form(name);
    let detail = match form.value {
        ImageForm::Atomic(op) => Some(image_atomic_form(op).decision()),
        ImageForm::Sample => {
            let args = mem::sample_operands(name);
            (!args.get_lod).then(|| min_lod(args.clamp, args.lod).decision())
        }
        _ => None,
    };
    FormChecks::new(form, detail)
}

fn ds_forms(name: &str, gds: bool, identity: bool) -> FormChecks {
    if gds {
        let barrier = gds_barrier(name);
        if !barrier.value {
            return FormChecks::new(barrier, None);
        }
        let ordered = gds_ordered(name);
        let regular = !matches!(
            name,
            "ds_append" | "ds_consume" | "ds_ordered_count" | "ds_write_b32" | "ds_read_b32"
        );
        return FormChecks {
            checks: [
                Some(barrier.decision()),
                Some(ordered.decision()),
                regular.then(|| gds_atomic(gds_opcode(name)).decision()),
            ],
        };
    }
    if name == "ds_swizzle_b32" {
        return FormChecks::none();
    }
    if matches!(name, "ds_bpermute_b32" | "ds_permute_b32") {
        return if identity {
            FormChecks::none()
        } else {
            FormChecks::new(ds_forward(name), None)
        };
    }
    let form = ds_form(name);
    let atomic =
        matches!(form.value, DsForm::Atomic).then(|| ds_atomic(ds_opcode(name)).decision());
    FormChecks::new(form, atomic)
}

fn instruction_forms(ins: &Inst, identity: bool) -> FormChecks {
    let name = ins.name().unwrap_or("");
    match ins.enc {
        Enc::Smem => smem_forms(name),
        Enc::Mubuf | Enc::Mtbuf if !name.starts_with("buffer_gl") => {
            buffer_forms(name.trim_start_matches('t'))
        }
        Enc::Global if !preflight::global_lds(ins) => {
            buffer_forms(&name.replacen("global_", "buffer_", 1))
        }
        Enc::Mimg => image_forms(name),
        Enc::Ds => ds_forms(name, ins.ds_gds(), identity),
        _ => FormChecks::none(),
    }
}

/// Project only OP. The other instruction words stay fixed. Some checks
/// apply to only one opcode family, so inapplicable slots stay out of its mask.
fn opcode_domain(inst: &Inst, identity: bool, visit: Report<'_>) {
    use std::sync::OnceLock;
    static DOMAINS: [OnceLock<Vec<MemoryVisit>>; 8] = [const { OnceLock::new() }; 8];
    let (key, fields): (usize, &[&str]) = match inst.enc {
        Enc::Smem => (
            0,
            &[
                "SMEM.OP 0..63",
                "SMEM.OP 64..127",
                "SMEM.OP 128..191",
                "SMEM.OP 192..255",
            ],
        ),
        Enc::Mubuf => (
            1,
            &[
                "MUBUF.OP 0..63",
                "MUBUF.OP 64..127",
                "MUBUF.OP 128..191",
                "MUBUF.OP 192..255",
            ],
        ),
        Enc::Mtbuf => (2, &["MTBUF.OP 0..15"]),
        Enc::Global => (3, &["GLOBAL.OP 0..63", "GLOBAL.OP 64..127"]),
        Enc::Mimg => (
            4,
            &[
                "MIMG.OP 0..63",
                "MIMG.OP 64..127",
                "MIMG.OP 128..191",
                "MIMG.OP 192..255",
            ],
        ),
        Enc::Ds if inst.ds_gds() => (
            5,
            &[
                "DS.GDS=1 OP 0..63",
                "DS.GDS=1 OP 64..127",
                "DS.GDS=1 OP 128..191",
                "DS.GDS=1 OP 192..255",
            ],
        ),
        Enc::Ds if identity => (
            6,
            &[
                "DS.GDS=0 OP 0..63",
                "DS.GDS=0 OP 64..127",
                "DS.GDS=0 OP 128..191",
                "DS.GDS=0 OP 192..255",
            ],
        ),
        Enc::Ds => (
            7,
            &[
                "DS.GDS=0 OP 0..63",
                "DS.GDS=0 OP 64..127",
                "DS.GDS=0 OP 128..191",
                "DS.GDS=0 OP 192..255",
            ],
        ),
        _ => return,
    };
    let rows = DOMAINS[key].get_or_init(|| {
        let mut rows = Vec::new();
        collect_opcode_domain(inst, identity, fields, &mut |row| rows.push(row));
        rows
    });
    rows.iter().copied().for_each(visit);
}

fn collect_opcode_domain(inst: &Inst, identity: bool, fields: &[&'static str], visit: Report<'_>) {
    for (group, &fields) in fields.iter().enumerate() {
        let len = if inst.enc == Enc::Mtbuf { 16 } else { 64 };
        let mut masks: Vec<(Decision, Projection)> = Vec::new();
        for index in 0..len {
            // The visitor varies a typed field. These alternate opcodes are
            // never decoded as program bytes or passed to SPIR-V emission.
            let field = Inst {
                op: (group as u16) * 64 + u16::from(index),
                ..*inst
            };
            for decision in instruction_forms(&field, identity)
                .checks
                .into_iter()
                .flatten()
            {
                let mask =
                    if let Some(at) = masks.iter().position(|(key, _)| key.site == decision.site) {
                        &mut masks[at].1
                    } else {
                        masks.push((
                            decision,
                            Projection {
                                fields,
                                encodings: len,
                                applicable_bits: 0,
                                pass_bits: 0,
                            },
                        ));
                        &mut masks.last_mut().expect("appended mask").1
                    };
                mask.observe(index, Some(decision.pass));
            }
        }
        for (decision, domain) in masks {
            visit(decision.with_verdict(None, Verdict::Projected(domain)));
        }
    }
}

fn proof<T>(checked: Checked<T>, pc: Option<u32>, producer: &'static str, visit: Report<'_>) {
    visit(checked.visit(pc, Some(producer)));
}

fn form_results(
    forms: FormChecks,
    pc: Option<u32>,
    proof_name: Option<&'static str>,
    visit: Report<'_>,
) {
    for decision in forms.checks.into_iter().flatten() {
        visit(decision.visit(pc, proof_name));
    }
}

/// Compute replay knows these fields independently of resource specialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeMemoryInputs {
    pub rsrc2: Option<u32>,
    /// Proven COMPUTE_NUM_THREAD_X/Y/Z words, in axis order.
    pub num_thread: [Option<u32>; 3],
    pub partial_tg_en: bool,
    /// Present only when COMPUTE_DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS is set.
    pub thread_launch: Option<ThreadLaunch>,
    pub wave64: bool,
}

/// Saved thread dimensions reduced to the facts the wave predicates consume.
/// A complete launch and an empty launch both have no partial group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadLaunch {
    NoTail,
    Tail([u32; 3]),
    Refused(&'static str),
}

type GroupBounds = ([u32; 3], [u32; 3]);

impl ComputeMemoryInputs {
    fn wave_width(self) -> u32 {
        if self.wave64 { 64 } else { 32 }
    }

    fn group_bounds(self, partial: bool) -> Result<GroupBounds, &'static str> {
        let mut min = [1; 3];
        let mut max = [u32::from(u16::MAX); 3];
        for (axis, word) in self.num_thread.into_iter().enumerate() {
            let Some(word) = word else { continue };
            // AMD gc_10_3_0_sh_mask.h, COMPUTE_NUM_THREAD_X/Y/Z.
            let full = word & 0xffff;
            if full == 0 {
                return Err("compute_num_thread_full_zero");
            }
            // RADV radv_get_dispatch_params: NUM_THREAD_PARTIAL is the
            // remainder on the last group along each axis. An aligned axis
            // uses the full count. Zero and counts above full have no proof.
            let count = if partial { word >> 16 } else { full };
            if !(1..=full).contains(&count) {
                return Err("compute_num_thread_partial_outside_full");
            }
            min[axis] = count;
            max[axis] = count;
        }
        Ok((min, max))
    }

    pub fn with_thread_dimensions(mut self, end: [Option<u32>; 3], start: [Option<u32>; 3]) -> Self {
        self.thread_launch = Some(self.resolve_thread_launch(end, start).unwrap_or_else(ThreadLaunch::Refused));
        self
    }

    fn resolve_thread_launch(self, end: [Option<u32>; 3], start: [Option<u32>; 3]) -> Result<ThreadLaunch, &'static str> {
        let [Some(x), Some(y), Some(z)] = end else {
            return Err("compute_thread_dimensions_arguments_unproved");
        };
        let [Some(sx), Some(sy), Some(sz)] = start else {
            return Err("compute_thread_dimensions_start_unproved");
        };
        if self.num_thread.contains(&None) {
            return Err("compute_subgroup_local_size_unproved");
        }
        let (full, _) = self.group_bounds(false)?;
        let end = [x, y, z];
        let start = [sx, sy, sz];
        // RADV radv_get_dispatch_params asserts START is group aligned and
        // rounds the thread endpoint up to get the group endpoint. Its
        // partial count is the remainder, with a full count on aligned axes.
        if (0..3).any(|axis| start[axis] % full[axis] != 0) {
            return Err("dispatch_start_not_group_aligned");
        }
        let partial = self.partial_tg_en.then(|| self.group_bounds(true)).transpose()?;
        if (0..3).any(|axis| end[axis] <= start[axis]) {
            return Ok(ThreadLaunch::NoTail);
        }
        let last = std::array::from_fn(|axis| 1 + (end[axis] - 1) % full[axis]);
        // RADV emits both sources for an unaligned direct thread launch.
        // Agreement proves the edge without assuming which source wins.
        if partial.is_some_and(|(counts, _)| counts != last) {
            return Err("compute_thread_dimensions_partial_counts_disagree");
        }
        Ok(if last == full { ThreadLaunch::NoTail } else { ThreadLaunch::Tail(last) })
    }

    fn last_group_bounds(self) -> Result<Option<GroupBounds>, &'static str> {
        match self.thread_launch {
            Some(ThreadLaunch::Tail(last)) => Ok(Some((last, last))),
            Some(ThreadLaunch::Refused(reason)) => Err(reason),
            Some(ThreadLaunch::NoTail) => Ok(None),
            None if self.partial_tg_en => self.group_bounds(true).map(Some),
            None => Ok(None),
        }
    }

    pub fn last_group_subgroup(self) -> LastGroupSubgroup {
        let (min, max) = match self.last_group_bounds() {
            Ok(Some(bounds)) => bounds,
            Ok(None) => return LastGroupSubgroup::Disabled,
            Err(reason) => return LastGroupSubgroup::Refused(reason),
        };
        let width = self.wave_width();
        if min == max {
            return LastGroupSubgroup::Exact(last_group_subgroup_branch(min, width));
        }
        // An unknown register word varies both halves, with 1 <= partial <=
        // full <= 65535. Every positive partial count can pair with a full
        // count in that interval. For the subgroup predicate, Y and Z do not
        // affect the outcome. X is either fixed, or its interval contains
        // both 1 and the subgroup width, representatives of the two classes.
        let first = last_group_subgroup_branch(min, width);
        let other = (min[0] != max[0]).then(|| {
            last_group_subgroup_branch([width, min[1], min[2]], width)
        });
        LastGroupSubgroup::Projected { min, max, first, other }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubgroupBranch {
    pub id: &'static str,
    pub pass: bool,
    pub counts: [u32; 3],
    pub threads: u64,
    pub wave_width: u32,
    pub waves: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LastGroupSubgroup {
    Disabled,
    Refused(&'static str),
    Exact(SubgroupBranch),
    Projected {
        min: [u32; 3],
        max: [u32; 3],
        first: SubgroupBranch,
        other: Option<SubgroupBranch>,
    },
}

impl LastGroupSubgroup {
    pub fn refusal(self) -> Option<&'static str> {
        match self {
            Self::Disabled | Self::Exact(SubgroupBranch { pass: true, .. }) => None,
            Self::Exact(_) => Some("compute_subgroup_partial_group_not_full"),
            Self::Refused(reason) => Some(reason),
            Self::Projected { .. } => Some("compute_subgroup_partial_count_unproved"),
        }
    }
}

fn last_group_subgroup_branch(counts: [u32; 3], wave_width: u32) -> SubgroupBranch {
    // Vulkan Shaders, Full Subgroups: required full subgroups launch "with
    // all invocations active". VUID-VkShaderCreateInfoEXT-flags-08417:
    // "the local workgroup size in the X dimension of the shader must be a multiple of subgroupSize".
    // This also implies a divisible invocation count for positive Y and Z.
    let (id, pass) = if counts[0] % wave_width == 0 {
        ("compute.subgroup.last_group.full", true)
    } else {
        ("compute.subgroup.last_group.incomplete", false)
    };
    let threads = group_threads(counts);
    SubgroupBranch {
        id,
        pass,
        counts,
        threads,
        wave_width,
        waves: threads.div_ceil(u64::from(wave_width)),
    }
}

// AMD gc_10_3_0_sh_mask.h COMPUTE_PGM_RSRC2.TG_SIZE_EN (bit 10).
// RDNA2 ISA §3.12, Compute Shader: the enabled SGPR carries a 5-bit wave ID
// and a 6-bit count of the workgroup's waves.
const TG_SIZE_EN: u32 = 1 << 10;

fn group_threads(local: [u32; 3]) -> u64 {
    local.into_iter().map(|axis| u64::from(axis.max(1))).product()
}

fn group_waves(local: [u32; 3], wave64: bool) -> u64 {
    group_threads(local).div_ceil(if wave64 { 64 } else { 32 })
}

/// Check the shader side of the optional subgroup-wave diagnostic. The
/// emitter's existing structural exclusions apply. A whole, one-dimensional
/// wave can be matched to one full Vulkan subgroup. Programs with guest
/// branches need their own reconvergence proof and stay on the native route.
pub fn subgroup_wave_structure(code: &[Inst], inputs: ComputeMemoryInputs) -> Result<(), &'static str> {
    let rsrc2 = inputs.rsrc2.ok_or("compute_subgroup_rsrc2_unproved")?;
    if inputs.num_thread.contains(&None) {
        return Err("compute_subgroup_local_size_unproved");
    }
    let (local, _) = inputs.group_bounds(false)?;
    if !inputs.wave64 {
        return Err("compute_subgroup_wave32_unsupported");
    }
    if local != [64, 1, 1] {
        return Err("compute_subgroup_single_full_wave_unproved");
    }
    if mem::lds_dwords(rsrc2) != 0 {
        return Err("compute_subgroup_lds_allocated");
    }
    if code.is_empty() {
        return Err("compute_subgroup_program_unavailable");
    }
    let structured = tr::block_starts(code).len() == 1;
    if let Some(reason) = tr::sg_waves_refusal(Stage::Compute, inputs.wave64, code, structured) {
        return Err(reason);
    }
    if code.iter().any(|ins| ins.branch_target().is_some() || matches!(
        ins.base_name(), Some("s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_call_b64")
    )) {
        return Err("compute_subgroup_control_flow_unproved");
    }
    if !crate::wavemask::reads_mask_values(code, inputs.wave64) {
        return Err("compute_subgroup_mask_value_unused");
    }
    Ok(())
}

fn stage_inputs(
    code: &[Inst], stage: Stage, spec: Option<&Spec>, compute: Option<ComputeMemoryInputs>, visit: Report<'_>,
) {
    if stage == Stage::Fragment {
        match spec {
            Some(spec)
                if spec.ps_input_addr & (1 << 14) != 0
                    && spec.sample_mode != tr::SampleMode::Multi =>
            {
                visit(coverage(spec.sample_mode == tr::SampleMode::PerSample).visit(None, None));
            }
            None => project(
                None,
                "pixel coverage: bit0=SAMPLE_COVERAGE_EN, bit1=per_sample",
                4,
                |i| (i & 1 != 0).then(|| coverage(i & 2 != 0).decision()),
                visit,
            ),
            _ => {}
        }
    }
    if stage != Stage::Compute {
        return;
    }
    proof(
        workgroup(None::<()>, Some(())),
        None,
        "compute_entry_declares_batch_or_WorkgroupId",
        visit,
    );
    if let Some(inputs) = compute {
        match inputs.rsrc2 {
            Some(word) if word & TG_SIZE_EN == 0 => return,
            Some(_) => {
                // The store's portable compute specialization sets sg_waves=false.
                visit(subgroup_waves(false).visit(None, None));
            }
            None => {
                project(
                    None, "COMPUTE_PGM_RSRC2.TG_SIZE_EN", 2,
                    |enabled| (enabled != 0).then(|| subgroup_waves(false).decision()), visit,
                );
            }
        }
        replay_wave_count(inputs, false, inputs.group_bounds(false), visit);
        if let Some(bounds) = inputs.last_group_bounds().transpose() {
            replay_wave_count(inputs, true, bounds, visit);
        }
        return;
    }

    match spec {
        Some(spec) if spec.cs_rsrc2 & TG_SIZE_EN != 0 => {
            visit(subgroup_waves(tr::wave_setup::<true>(code, spec).4).visit(None, None));
            visit(wave_count(group_waves(spec.cs_local_size, spec.wave64)).visit(None, None));
        }
        None => {
            project(
                None,
                "TG_SIZE_EN=1, subgroup-wave proof: 0 absent, 1 established",
                2,
                |i| Some(subgroup_waves(i != 0).decision()),
                visit,
            );
            project_wave_count(visit);
        }
        _ => {}
    }
}

fn replay_wave_count(
    inputs: ComputeMemoryInputs, partial: bool, bounds: Result<GroupBounds, &'static str>, visit: Report<'_>,
) {
    let (min, max) = match bounds {
        Ok(bounds) => bounds,
        Err(reason) => {
            visit(MemoryVisit {
                visit: Visit { site: TG_WAVES, operand: None, verdict: Verdict::Residual(reason) },
                selector: false,
            });
            return;
        }
    };
    let low = group_waves(min, inputs.wave64);
    let high = group_waves(max, inputs.wave64);
    let enable_missing = inputs.rsrc2.is_none();
    if min == max && !enable_missing {
        let mut row = wave_count(low).visit(None, None);
        if partial {
            row.visit.operand = Some(low);
        }
        visit(row);
        return;
    }
    let fields = match (partial, min == max) {
        (false, true) => "COMPUTE_PGM_RSRC2.TG_SIZE_EN",
        (true, true) if inputs.thread_launch.is_some() => "TG_SIZE_EN over captured thread-dimension last group",
        (true, true) => "TG_SIZE_EN over captured COMPUTE_NUM_THREAD_X/Y/Z.NUM_THREAD_PARTIAL",
        (false, false) => "TG_SIZE_EN and NUM_THREAD_FULL: feasible minimum/maximum group waves",
        (true, false) => "TG_SIZE_EN and NUM_THREAD_PARTIAL: feasible minimum/maximum last-group waves",
    };
    // Wave count is monotonic in each positive count. If both extrema take
    // the same native branch it holds throughout. Otherwise the extrema
    // witness both classes of the <=32 threshold. An unknown TG_SIZE_EN has
    // one additional, inactive class.
    let inactive = u8::from(enable_missing);
    let classes = inactive + if min == max { 1 } else { 2 };
    project(None, fields, classes, |class| {
        class.checked_sub(inactive).map(|i| wave_count(if i == 0 { low } else { high }).decision())
    }, visit);
}

fn project_wave_count(visit: Report<'_>) {
    project(
        None,
        "TG_SIZE_EN=1, group waves: 0=1..32, 1=33 or more",
        2,
        |i| Some(wave_count(if i == 0 { 32 } else { 33 }).decision()),
        visit,
    );
}

fn interpolation(code: &[Inst], spec: Option<&Spec>, visit: Report<'_>) {
    let Some(spec) = spec else {
        if code.iter().any(|ins| ins.enc == Enc::Vintrp) {
            project(
                None,
                "per-vertex interpolation input route: 0=barycentric array, 1=geometry varyings",
                2,
                |i| Some(interp_layout((i != 0).then_some(())).decision()),
                visit,
            );
            project(
                None,
                "per-vertex interpolation load route: 0=barycentric array, 1=geometry varyings",
                2,
                |i| Some(interp_load(if i == 0 { Ok(()) } else { Err(()) }).decision()),
                visit,
            );
            project(
                None,
                "smooth per-vertex interpolation: barycentric input emitted",
                2,
                |i| Some(barycentric((i != 0).then_some(())).decision()),
                visit,
            );
        }
        return;
    };
    let locations = tr::per_vertex_locations(code, spec);
    let geometry = if spec.bary_gs && !spec.barycentric && !locations.is_empty() {
        tr::bary_gs_io(code, spec, &locations)
    } else {
        None
    };
    if !spec.barycentric && geometry.is_none() {
        return;
    }
    for ins in code.iter().filter(|ins| ins.enc == Enc::Vintrp) {
        let Some((loc, flat)) = tr::attr_location(spec, ins.intrp_attr()) else {
            continue;
        };
        if !locations.contains(&loc) {
            continue;
        }
        let gs_at = geometry
            .as_ref()
            .and_then(|io| io.per_vertex.iter().find(|(at, _)| *at == loc));
        let pc = Some(ins.pc);
        proof(
            interp_layout(gs_at),
            pc,
            "geometry_stage_emits_three_vertex_varyings_at_location",
            visit,
        );
        proof(
            interp_load(gs_at.ok_or(())),
            pc,
            "per_vertex_variable_route_selected_by_location",
            visit,
        );
        if !flat && ins.base_name() != Some("v_interp_mov_f32") {
            // Both successful stage input routes emit a barycentric source.
            proof(
                barycentric((spec.barycentric || geometry.is_some()).then_some(())),
                pc,
                "smooth_per_vertex_input_requires_stage_barycentric_value",
                visit,
            );
        }
    }
}

fn scalar_memory(ins: &Inst, plan: Option<&Plan>, visit: Report<'_>) {
    let name = ins.name().unwrap_or("");
    let pc = Some(ins.pc);
    let plain = name.starts_with("s_load_dword");
    let buffered = name.starts_with("s_buffer_load_dword");
    match plan {
        Some(plan) => {
            let res = preflight::resource(plan, ins);
            let load = plan.inst_load.get(&ins.pc);
            if buffered || (plain && load.is_none() && res.is_some()) {
                proof(
                    smem_resource(res),
                    pc,
                    "scalar_binding_is_declared_at_instruction",
                    visit,
                );
            } else if plain {
                proof(
                    smem_address(load),
                    pc,
                    "scalar_address_is_resolved_by_program_provenance",
                    visit,
                );
            }
        }
        None => {
            if plain {
                project(
                    pc,
                    "scalar load address proven by SGPR provenance",
                    2,
                    |i| Some(smem_address((i != 0).then_some(())).decision()),
                    visit,
                );
            }
            if plain || buffered {
                project(
                    pc,
                    "scalar buffer binding proven by SGPR provenance",
                    2,
                    |i| Some(smem_resource((i != 0).then_some(())).decision()),
                    visit,
                );
            }
        }
    }
}

fn buffer_format<T>(
    known: Option<u16>,
    check: fn(u32) -> Checked<T>,
    pc: Option<u32>,
    visit: Report<'_>,
) {
    let evaluate = |id| {
        let format = mem::storage_buffer_format(id).filter(|fmt| fmt.num == format::Num::Float)?;
        let mut widths = format.bits.into_iter().filter(|&width| width != 0);
        let first = check(u32::from(widths.next()?)).decision();
        let pass = first.pass & widths.all(|width| check(u32::from(width)).decision().pass);
        Some(Decision { pass, ..first })
    };
    if let Some(id) = known {
        if let Some(mark) = evaluate(id) {
            visit(mark.visit(
                pc,
                Some("unified_format_selects_each_float_component_width"),
            ));
        }
    }
    for (base, fields) in [(0, "unified FORMAT 0..63"), (64, "unified FORMAT 64..127")] {
        project(
            pc,
            fields,
            64,
            |index| evaluate(base + u16::from(index)),
            visit,
        );
    }
}

fn native_buffer(
    ins: &Inst,
    resource: Option<usize>,
    fp: Option<&tr::fmtplan::FormatPlan>,
    spec: Option<&Spec>,
    store: bool,
    visit: Report<'_>,
) {
    let pc = Some(ins.pc);
    let attr = fp.and_then(|fp| fp.attrs.iter().find(|row| row.pc == ins.pc));
    let texel = fp.and_then(|fp| fp.texels.iter().find(|row| row.pc == ins.pc));
    if fp.is_some_and(|fp| fp.unpacked.iter().any(|row| row.pc == ins.pc)) {
        return;
    }
    let texel_declared = resource
        .zip(fp)
        .and_then(|(resource, fp)| fp.texel_of(resource));
    let past_limit = spec
        .and_then(|spec| spec.vertex_input_limit)
        .is_some_and(|limit| attr.is_some_and(|row| row.past(limit)));
    if attr.is_some() || texel_declared.is_none() {
        proof(
            attr_var(attr.is_some() && !past_limit, past_limit),
            pc,
            "formatted_instruction_has_declared_vertex_location_or_raw_limit_route",
            visit,
        );
        proof(
            attr_plan(attr),
            pc,
            "native_vertex_fetch_has_per_instruction_format_plan_row",
            visit,
        );
    }
    if texel_declared.is_some() || (store && fp.is_none()) {
        proof(
            texel_plan(texel),
            pc,
            "formatted_texel_instruction_has_per_instruction_format_plan_row",
            visit,
        );
        let (class, storage) = texel_declared.unwrap_or((NumClass::Any, false));
        // A class-agnostic plan makes three concrete image variables.
        let class = if class == NumClass::Any && texel_declared.is_some() {
            NumClass::Float
        } else {
            class
        };
        proof(
            texel_class(class),
            pc,
            "texel_lowering_selects_concrete_numeric_variable_from_plan",
            visit,
        );
        if store {
            proof(
                texel_write(storage),
                pc,
                "format_plan_contains_a_store_for_texel_binding",
                visit,
            );
        }
    }
    let raw = past_limit
        || texel_declared.is_some() && spec.is_some_and(|spec| spec.addresses && spec.bindless);
    if raw {
        if !past_limit {
            proof(
                raw_plan(texel),
                pc,
                "raw_texel_branch_has_per_instruction_format_plan_row",
                visit,
            );
        }
        if !store {
            proof(
                raw_load_fn(spec.filter(|spec| spec.addresses && spec.bindless)),
                pc,
                "module_emits_raw_load_function_for_native_address_buffers",
                visit,
            );
        }
    }
}

fn unresolved_buffer_proofs(pc: Option<u32>, store: bool, visit: Report<'_>) {
    project(
        pc,
        "vertex fetch: bit0=input variable, bit1=raw route at Location limit",
        4,
        |i| Some(attr_var(i & 1 != 0, i & 2 != 0).decision()),
        visit,
    );
    for (field, predicate) in [
        (
            "vertex attribute format plan row",
            attr_plan::<()> as fn(Option<()>) -> _,
        ),
        ("texel buffer format plan row", texel_plan::<()>),
        ("raw texel buffer format plan row", raw_plan::<()>),
    ] {
        project(
            pc,
            field,
            2,
            |i| Some(predicate((i != 0).then_some(())).decision()),
            visit,
        );
    }
    project(
        pc,
        "texel variable class: 0=float, 1=sint, 2=uint, 3=not specialized",
        4,
        |i| {
            Some(
                texel_class(
                    [
                        NumClass::Float,
                        NumClass::Sint,
                        NumClass::Uint,
                        NumClass::Any,
                    ][usize::from(i)],
                )
                .decision(),
            )
        },
        visit,
    );
    if store {
        project(
            pc,
            "texel store view: 0=sampled 1=storage",
            2,
            |i| Some(texel_write(i != 0).decision()),
            visit,
        );
    } else {
        project(
            pc,
            "raw load function declaration",
            2,
            |i| Some(raw_load_fn((i != 0).then_some(())).decision()),
            visit,
        );
    }
}

fn buffer(
    ins: &Inst,
    plan: Option<&Plan>,
    spec: Option<&Spec>,
    fp: Option<&tr::fmtplan::FormatPlan>,
    visit: Report<'_>,
) {
    let pc = Some(ins.pc);
    let resource_proof = plan
        .is_none_or(|plan| preflight::resource(plan, ins).is_none())
        .then_some("buffer_resource_bound_before_flags");
    visit(buffer_flags(ins).visit(pc, resource_proof));
    if ins.enc == Enc::Mtbuf {
        // MTBUF reuses bit 16 as OP[0]. Hold it fixed in the TFE domain.
        project(
            pc,
            "MTBUF.TFE with OP[0] held fixed",
            2,
            |i| {
                let w1 = (ins.w1 & !(1 << 23)) | (u32::from(i) << 23);
                Some(buffer_flags(&Inst { w1, ..*ins }).decision())
            },
            visit,
        );
    } else {
        project(
            pc,
            "MUBUF: bit0=LDS bit1=TFE",
            4,
            |i| {
                let w0 = (ins.w0 & !(1 << 16)) | (u32::from(i & 1) << 16);
                let w1 = (ins.w1 & !(1 << 23)) | (u32::from(i >> 1) << 23);
                Some(buffer_flags(&Inst { w0, w1, ..*ins }).decision())
            },
            visit,
        );
    }

    let name = ins.name().unwrap_or("").trim_start_matches('t');
    if name.starts_with("buffer_gl") {
        return;
    }
    let res = plan
        .and_then(|plan| preflight::resource(plan, ins))
        .map(|(r, _)| r);
    let known = res.zip(spec).map(|(r, spec)| match spec.resources.get(r) {
        Some(ResSpec::Buffer { format, .. }) => u16::from(*format),
        _ => 0,
    });
    let format = if ins.enc == Enc::Mtbuf {
        Some(ins.mtbuf_format() as u16)
    } else {
        known
    };
    let address = matches!((res, plan, spec), (Some(r), Some(plan), Some(spec))
        if spec.addresses && (r >= 64 || spec.gpu_res & (1u64 << r) == 0)
            && plan.resources.get(r).is_some_and(|res| res.kind == crate::analysis::ResKind::Buffer));
    if address {
        proof(
            swz_kind(res),
            pc,
            "address_preload_emits_kind_for_addressed_buffer",
            visit,
        );
        proof(
            swz_range(res),
            pc,
            "address_preload_emits_base_and_range_for_addressed_buffer",
            visit,
        );
    } else if spec.is_none() {
        project(
            pc,
            "addressed buffer kind declaration: 0=missing 1=emitted",
            2,
            |i| Some(swz_kind((i != 0).then_some(())).decision()),
            visit,
        );
        project(
            pc,
            "addressed buffer range declaration: 0=missing 1=emitted",
            2,
            |i| Some(swz_range((i != 0).then_some(())).decision()),
            visit,
        );
    }
    let store = match buffer_form(name).value {
        MemForm::FormatLoad(suffix) if buffer_load_d16(suffix).value => false,
        MemForm::FormatStore(suffix) if buffer_store_d16(suffix).value => true,
        _ => return,
    };
    if known == Some(u16::from(tr::FORMAT_NATIVE)) {
        native_buffer(ins, res, fp, spec, store, visit);
        return;
    }
    if known.is_none() {
        unresolved_buffer_proofs(pc, store, visit);
    }
    if format == Some(u16::from(tr::FORMAT_RT)) || format.is_none() {
        let word_and_table = spec.zip(res).filter(|(s, r)| {
            matches!(
                s.resources.get(*r),
                Some(ResSpec::Buffer {
                    format: tr::FORMAT_RT,
                    ..
                })
            )
        });
        if format.is_some() {
            if store {
                proof(
                    rt_store(word_and_table),
                    pc,
                    "runtime_vsharp_has_word3_and_module_format_table",
                    visit,
                );
            } else {
                proof(
                    rt_load(word_and_table),
                    pc,
                    "runtime_vsharp_has_word3_and_module_format_table",
                    visit,
                );
            }
            return;
        }
        project(
            pc,
            "runtime format inputs: bit0=V#.word3, bit1=module FORMAT table",
            4,
            |i| {
                let operands = (i & 1 != 0).then_some(()).zip((i & 2 != 0).then_some(()));
                Some(if store {
                    rt_store(operands).decision()
                } else {
                    rt_load(operands).decision()
                })
            },
            visit,
        );
    }
    if store {
        buffer_format(format, float_store, pc, visit);
    } else {
        buffer_format(format, float_load, pc, visit);
    }
}

fn image(
    ins: &Inst,
    mip_resources: &std::collections::BTreeSet<usize>,
    stage: Stage,
    plan: Option<&Plan>,
    spec: Option<&Spec>,
    visit: Report<'_>,
) {
    let pc = Some(ins.pc);
    let name = ins.name().unwrap_or("");
    let res = plan.and_then(|plan| preflight::resource(plan, ins));
    if plan.is_some() {
        proof(
            image_resource(res),
            pc,
            "MIMG_resource_assigned_to_instruction",
            visit,
        );
    } else {
        project(
            pc,
            "MIMG resource provenance: 0=absent 1=resolved",
            2,
            |i| Some(image_resource((i != 0).then_some(())).decision()),
            visit,
        );
    }
    let image_proof = res
        .is_none()
        .then_some("MIMG_resource_bound_before_packed_check");
    visit(image_packed(name, ins.mimg_a16(), ins.mimg_d16()).visit(pc, image_proof));
    project(
        pc,
        "bit0=MIMG.A16 bit1=MIMG.D16",
        4,
        |i| Some(image_packed(name, i & 1 != 0, i & 2 != 0).decision()),
        visit,
    );
    let binding = res.and_then(|(r, _)| plan.and_then(|p| p.resources.get(r)));
    let storage = binding.map(|r| r.written);
    let table = binding.filter(|r| r.kind == crate::analysis::ResKind::ImageTable);
    let table_offset = table.and_then(|r| preflight::table_load(r).ok());
    let image_spec = res
        .zip(spec)
        .and_then(|((r, _), spec)| preflight::image_spec(spec, r));
    let mip_instructions = res.is_some_and(|(index, _)| mip_resources.contains(&index));
    let mips = storage
        .zip(spec)
        .map(|(storage, spec)| storage && spec.mip_views && mip_instructions);
    if table.is_some() {
        if spec.is_none_or(|spec| !spec.bindless) {
            proof(
                table_index(table_offset),
                pc,
                "table_uses_plain_index_variable_declared_from_scalar_load_pc",
                visit,
            );
        }
        if spec.is_none_or(|spec| spec.bindless) {
            proof(
                table_entry(table_offset),
                pc,
                "table_uses_bindless_index_variable_declared_from_scalar_load_pc",
                visit,
            );
            if matches!(image_form(name).value, ImageForm::Sample)
                && res.is_some_and(|(_, sampler)| sampler.is_some())
            {
                proof(
                    table_pair(table_offset),
                    pc,
                    "table_sampler_pair_uses_index_variable_for_same_scalar_load_pc",
                    visit,
                );
            }
        }
    }
    match image_form(name).value {
        ImageForm::Store => {
            if let Some(storage) = storage {
                proof(
                    image_write(storage),
                    pc,
                    "image_binding_has_a_store_in_the_program",
                    visit,
                );
            } else {
                project(
                    pc,
                    "image binding: sampled/storage",
                    2,
                    |i| Some(image_write(i != 0).decision()),
                    visit,
                );
            }
            if name == "image_store_mip" {
                if let Some(mips) = mips {
                    proof(
                        image_mip(mips),
                        pc,
                        "storage_binding_has_per_mip_views",
                        visit,
                    );
                } else {
                    project(
                        pc,
                        "image binding: per-mip storage views absent/present",
                        2,
                        |i| Some(image_mip(i != 0).decision()),
                        visit,
                    );
                }
            }
        }
        ImageForm::Atomic(_) => {
            if let (Some(storage), Some(mips), Some(ResSpec::Image { class, .. })) =
                (storage, mips, image_spec)
            {
                let classes: &[NumClass] = if *class == NumClass::Any {
                    &[NumClass::Float, NumClass::Sint, NumClass::Uint]
                } else {
                    std::slice::from_ref(class)
                };
                for &class in classes {
                    proof(
                        image_atomic_view((!mips).then_some(()), storage, mips, class),
                        pc,
                        "image_atomic_has_concrete_integer_storage_element_without_mip_array",
                        visit,
                    );
                }
            } else {
                project(
                    pc,
                    "image atomic: bit0=texel pointer bit1=storage bit2=mips bit4:3=numeric class (float,sint,uint,any)",
                    32,
                    |i| {
                        Some(
                            image_atomic_view(
                                (i & 1 != 0).then_some(()),
                                i & 2 != 0,
                                i & 4 != 0,
                                [
                                    NumClass::Float,
                                    NumClass::Sint,
                                    NumClass::Uint,
                                    NumClass::Any,
                                ][usize::from(i >> 3)],
                            )
                            .decision(),
                        )
                    },
                    visit,
                );
            }
        }
        ImageForm::Sample => {
            if let Some((_, sampler_index)) = res {
                proof(
                    sampler(sampler_index),
                    pc,
                    "sample_instruction_has_a_sampler_resource",
                    visit,
                );
            } else {
                project(
                    pc,
                    "MIMG sampler provenance: 0=absent 1=resolved",
                    2,
                    |i| Some(sampler((i != 0).then_some(())).decision()),
                    visit,
                );
            }
            let args = mem::sample_operands(name);
            if args.get_lod {
                proof(
                    query_stage(stage),
                    pc,
                    "image_lod_query_is_in_fragment_stage",
                    visit,
                );
            } else {
                match image_spec {
                    Some(ResSpec::Image { dim, .. }) => {
                        if mem::is_cube(*dim)
                            || !args.derivative
                                && (args.lod || args.lod_zero || stage != Stage::Fragment)
                        {
                            visit(cube_grad(args.derivative).visit(pc, None));
                        }
                    }
                    _ => project(
                        pc,
                        "image sampling explicit-LOD branch: bit0=cube view bit1=derivative opcode",
                        4,
                        |i| {
                            (i & 1 != 0
                                || i & 2 == 0
                                    && (args.lod || args.lod_zero || stage != Stage::Fragment))
                                .then(|| cube_grad(i & 2 != 0).decision())
                        },
                        visit,
                    ),
                }
            }
        }
        _ => {}
    }
}

fn data_share(ins: &Inst, stage: Stage, spec: Option<&Spec>, rsrc2: Option<u32>, visit: Report<'_>) {
    let pc = Some(ins.pc);
    let name = ins.name().unwrap_or("");
    if ins.ds_gds() {
        if let Some(spec) = spec {
            proof(
                gds_binding((!spec.bindless).then_some(())),
                pc,
                "GDS_opcode_has_fixed_descriptor_binding",
                visit,
            );
        } else {
            project(
                pc,
                "GDS binding: 0=absent(bindless) 1=present(fixed)",
                2,
                |i| Some(gds_binding((i != 0).then_some(())).decision()),
                visit,
            );
        }
    } else if matches!(name, "ds_permute_b32" | "ds_bpermute_b32") {
        if spec.is_none_or(|spec| spec.lane_identity) {
            visit(ds_offset(ins.ds_offset1()).visit(
                pc,
                if spec.is_none() {
                    Some("lane_identity_proved")
                } else {
                    None
                },
            ));
            for (group, field) in [
                "DS.OFFSET1 0..63",
                "DS.OFFSET1 64..127",
                "DS.OFFSET1 128..191",
                "DS.OFFSET1 192..255",
            ]
            .into_iter()
            .enumerate()
            {
                project(
                    pc,
                    field,
                    64,
                    |i| Some(ds_offset((group as u32) * 64 + u32::from(i)).decision()),
                    visit,
                );
            }
        }
    } else if name != "ds_swizzle_b32" {
        if stage != Stage::Compute {
            if !name.ends_with("_addtid_b32") {
                proof(
                    ds_lds(None::<()>),
                    pc,
                    "non_compute_entry_has_no_workgroup_LDS_declaration",
                    visit,
                );
            }
        } else if let Some(word) = rsrc2 {
            // AMD gc_10_3_0_sh_mask.h COMPUTE_PGM_RSRC2.LDS_SIZE [23:15].
            // The shared native predicate consumes the workgroup declaration.
            let lds = mem::lds_dwords(word) != 0;
            if lds || !name.ends_with("_addtid_b32") {
                visit(ds_lds(lds.then_some(())).visit(pc, None));
            }
        } else {
            project(
                pc,
                "COMPUTE_PGM_RSRC2.LDS_SIZE: 0=zero, 1=nonzero",
                2,
                |i| {
                    (i != 0 || !name.ends_with("_addtid_b32"))
                        .then(|| ds_lds((i != 0).then_some(())).decision())
                },
                visit,
            );
        }
    }
}

fn ring(plan: Option<&Plan>, spec: Option<&Spec>, visit: Report<'_>) {
    let Some((plan, spec)) = plan.zip(spec) else {
        if plan.is_some_and(|plan| {
            plan.resources.iter().any(|r| {
                r.kind == crate::analysis::ResKind::ImageTable
                    || tr::unproven_global(r)
                    || r.formatted
            })
        }) {
            for (field, predicate) in [
                (
                    "refusal ring push constant block declared",
                    ring_push::<()> as fn(Option<()>) -> _,
                ),
                (
                    "refusal ring constants read in entry block",
                    ring_values::<()>,
                ),
                ("refusal ring shared function emitted", ring_function::<()>),
            ] {
                project(
                    None,
                    field,
                    2,
                    |i| Some(predicate((i != 0).then_some(())).decision()),
                    visit,
                );
            }
        }
        return;
    };
    let calls_ring = tr::buffer_ring(plan, spec)
        || spec.bindless
            && plan.resources.iter().any(|r| {
                r.kind == crate::analysis::ResKind::ImageTable
                    || spec.addresses && tr::unproven_global(r)
            });
    if calls_ring {
        proof(
            ring_push((!spec.batched).then_some(())),
            None,
            "nonbatched_refusal_ring_push_constant_block",
            visit,
        );
        proof(
            ring_values((!spec.batched).then_some(())),
            None,
            "entry_block_reads_refusal_ring_constants_before_callers",
            visit,
        );
        proof(
            ring_function(Some(())),
            None,
            "module_with_refusal_ring_calls_emits_shared_refusal_function",
            visit,
        );
    }
}

/// Visit the memory-domain and emission predicates without instantiating a
/// module. A missing binding or specialization carries a named proof or a
/// finite field domain. Nothing is published to the translator or device.
pub fn memory_lowering(
    code: &[Inst],
    stage: Stage,
    plan: Option<&Plan>,
    spec: Option<&Spec>,
    visit: impl FnMut(MemoryVisit),
) {
    memory_lowering_with_inputs(code, stage, plan, spec, None, visit);
}

pub fn compute_memory_lowering(
    code: &[Inst],
    plan: Option<&Plan>,
    inputs: ComputeMemoryInputs,
    visit: impl FnMut(MemoryVisit),
) {
    memory_lowering_with_inputs(code, Stage::Compute, plan, None, Some(inputs), visit);
}

fn memory_lowering_with_inputs(
    code: &[Inst],
    stage: Stage,
    plan: Option<&Plan>,
    spec: Option<&Spec>,
    compute: Option<ComputeMemoryInputs>,
    mut visit: impl FnMut(MemoryVisit),
) {
    let visit = &mut visit;
    let rsrc2 = compute.map_or_else(|| spec.map(|spec| spec.cs_rsrc2), |inputs| inputs.rsrc2);
    stage_inputs(code, stage, spec, compute, visit);
    if stage == Stage::Fragment {
        interpolation(code, spec, visit);
    }
    let fmt = plan.zip(spec).and_then(|(plan, spec)| {
        spec.resources
            .iter()
            .any(|r| {
                matches!(
                    r,
                    ResSpec::Buffer {
                        format: tr::FORMAT_NATIVE,
                        ..
                    }
                )
            })
            .then(|| tr::fmtplan::format_plan(code, plan, stage == Stage::Vertex).ok())
            .flatten()
    });
    let mut projected = Vec::new();
    let mip_resources = plan.map_or_else(std::collections::BTreeSet::new, |plan| {
        tr::mip_resources(code, plan)
    });
    for ins in code {
        let pc = Some(ins.pc);
        let identity = spec.is_some_and(|spec| spec.lane_identity);
        let form_proof = match ins.enc {
            Enc::Mimg
                if preflight::image_packed_unsupported(
                    ins.name().unwrap_or(""),
                    ins.mimg_a16(),
                    ins.mimg_d16(),
                ) =>
            {
                Some("MIMG_encoding_supported_by_address_data_width")
            }
            Enc::Ds if ins.ds_gds() && spec.is_none_or(|spec| spec.bindless) => {
                Some("GDS_binding_is_emitted")
            }
            Enc::Ds
                if spec.is_none()
                    && matches!(ins.name(), Some("ds_permute_b32" | "ds_bpermute_b32")) =>
            {
                Some("lane_identity_not_available")
            }
            Enc::Ds
                if !ins.ds_gds()
                    && !matches!(
                        ins.name(),
                        Some("ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32")
                    )
                    && (stage != Stage::Compute || rsrc2.is_none_or(|word| mem::lds_dwords(word) == 0)) =>
            {
                Some("LDS_is_emitted_for_data_share")
            }
            Enc::Mubuf | Enc::Mtbuf | Enc::Global | Enc::Mimg
                if plan.is_none_or(|plan| preflight::resource(plan, ins).is_none()) =>
            {
                Some("instruction_resource_bound")
            }
            _ => None,
        };
        form_results(instruction_forms(ins, identity), pc, form_proof, visit);
        let key = (ins.enc, ins.enc == Enc::Ds && ins.ds_gds());
        if !projected.contains(&key)
            && !matches!(ins.enc, Enc::Global if preflight::global_lds(ins))
        {
            projected.push(key);
            opcode_domain(ins, identity, visit);
        }
        match ins.enc {
            Enc::Smem => scalar_memory(ins, plan, visit),
            Enc::Mubuf | Enc::Mtbuf => buffer(ins, plan, spec, fmt.as_ref(), visit),
            Enc::Mimg => image(ins, &mip_resources, stage, plan, spec, visit),
            Enc::Ds => data_share(ins, stage, spec, rsrc2, visit),
            Enc::Global if !preflight::global_lds(ins) => {
                if let Some(plan) = plan {
                    proof(
                        global_resource(preflight::resource(plan, ins)),
                        pc,
                        "GLOBAL_SGPR_base_proves_bound_resource",
                        visit,
                    );
                } else {
                    project(
                        pc,
                        "GLOBAL_SGPR_base_provenance: 0=absent 1=resolved",
                        2,
                        |i| Some(global_resource((i != 0).then_some(())).decision()),
                        visit,
                    );
                }
            }
            Enc::Exp => {
                let target = ins.exp_target();
                if let Some(spec) = spec {
                    if matches!(
                        mem::export_target(target),
                        mem::ExportTarget::AdditionalPosition
                    ) {
                        visit(position(target, spec.vs_out.is_some()).visit(pc, None));
                    }
                }
                let count = 64;
                for (layout, field) in [
                    (false, "EXP.TARGET without PA_CL_VS_OUT_CNTL layout"),
                    (true, "EXP.TARGET with PA_CL_VS_OUT_CNTL layout"),
                ] {
                    if spec.is_none_or(|spec| spec.vs_out.is_some() == layout) {
                        project(
                            pc,
                            field,
                            count,
                            |i| {
                                let i = u32::from(i);
                                matches!(
                                    mem::export_target(i),
                                    mem::ExportTarget::AdditionalPosition
                                )
                                .then(|| position(i, layout).decision())
                            },
                            visit,
                        );
                    }
                }
            }
            _ => {}
        }
    }
    ring(plan, spec, visit);
}

#[cfg(test)]
pub(in crate::translate) mod tests;
