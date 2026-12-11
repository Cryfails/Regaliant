//! Memory-lowering decisions adopted by the production translator.
//! Each evaluating arm returns the native value. The caller consumes it
//! before it emits, warns, or refuses. The return adapters specialize away
//! when the caller has no replay witness request.

use super::diagnostics::MemoryPoint;
use super::{ExportTarget, ImageDim, NumClass, Stage};
use crate::analysis::Plan;
use crate::seal::{Evaluation, EvaluationPolicy, Off};
use crate::translate::what_if::mem_checks::{
    DsForm, ImageForm, LoadForm, MemForm, ScalarForm, StoreForm,
};
use crate::translate::{EmissionHook, mem, preflight};
use crate::{Inst, format};

pub(super) enum BufferLoadFormat {
    Defined(format::Format),
    Invalid,
    Unsupported,
}

// Only On asks the operand provider for evidence. Admission to the batch
// still requires the registered producer and consumer below.
macro_rules! evaluate {
    ($hook_type:ty, $hook:ident, $pc:ident, $predicate:literal, $decide:path, $adopt:path, $($arg:ident),+) => {{
        if const { <$hook_type as EmissionHook>::MEMORY_DECISIONS }
            && let Some(mut evaluation) = $hook.memory_evaluation($predicate, $pc.into())
        {
            let native = $decide(&mut evaluation, $($arg),+);
            return $adopt(&mut evaluation, native);
        }
        $decide(&mut Evaluation::<Off>::off(), $($arg),+)
    }};
}

#[inline]
pub(super) fn coverage<H: EmissionHook>(hook: &mut H, pc: Option<u32>, per_sample: bool) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.coverage",
        decide_coverage,
        adopt_coverage,
        per_sample
    )
}

#[inline]
pub(in crate::translate) fn decide_coverage<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    per_sample: bool,
) -> bool {
    match !per_sample {
        true => crate::decide!(P, evaluation, "translate.memory.coverage.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.coverage.refused", false),
    }
}

#[inline]
fn adopt_coverage<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.coverage.consume", native)
}

#[inline]
pub(super) fn subgroup_waves<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    subgroup: bool,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.subgroup_waves",
        decide_subgroup_waves,
        adopt_subgroup_waves,
        subgroup
    )
}

#[inline]
pub(in crate::translate) fn decide_subgroup_waves<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    subgroup: bool,
) -> bool {
    match !subgroup {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.subgroup_waves.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.subgroup_waves.refused",
            false
        ),
    }
}

#[inline]
fn adopt_subgroup_waves<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.subgroup_waves.consume",
        native
    )
}

#[inline]
pub(super) fn wave_count<H: EmissionHook>(hook: &mut H, pc: Option<u32>, waves: u64) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.wave_count",
        decide_wave_count,
        adopt_wave_count,
        waves
    )
}

#[inline]
pub(in crate::translate) fn decide_wave_count<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    waves: u64,
) -> bool {
    match waves <= 32 {
        true => crate::decide!(P, evaluation, "translate.memory.wave_count.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.wave_count.refused", false),
    }
}

#[inline]
fn adopt_wave_count<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.wave_count.consume", native)
}

#[inline]
pub(super) fn buffer_flags<H: EmissionHook>(hook: &mut H, pc: Option<u32>, ins: &Inst) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.buffer_flags",
        decide_buffer_flags,
        adopt_buffer_flags,
        ins
    )
}

#[inline]
pub(in crate::translate) fn decide_buffer_flags<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    ins: &Inst,
) -> bool {
    match !preflight::buffer_lds_tfe(ins) {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_flags.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_flags.refused",
            false
        ),
    }
}

#[inline]
fn adopt_buffer_flags<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.buffer_flags.consume",
        native
    )
}

#[inline]
pub(super) fn attr_var<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    declared: bool,
    raw: bool,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.attr_var",
        decide_attr_var,
        adopt_attr_var,
        declared,
        raw
    )
}

#[inline]
pub(in crate::translate) fn decide_attr_var<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    declared: bool,
    raw: bool,
) -> bool {
    match declared || raw {
        true => crate::decide!(P, evaluation, "translate.memory.attr_var.accepted", true),
        false => false,
    }
}

#[inline]
fn adopt_attr_var<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.attr_var.consume", native)
}

#[inline]
pub(super) fn texel_write<H: EmissionHook>(hook: &mut H, pc: Option<u32>, storage: bool) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.texel_write",
        decide_texel_write,
        adopt_texel_write,
        storage
    )
}

#[inline]
pub(in crate::translate) fn decide_texel_write<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    storage: bool,
) -> bool {
    match storage {
        true => crate::decide!(P, evaluation, "translate.memory.texel_write.accepted", true),
        false => false,
    }
}

#[inline]
fn adopt_texel_write<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.texel_write.consume",
        native
    )
}

#[inline]
pub(super) fn buffer_load_d16<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    suffix: &str,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.buffer_load_d16",
        decide_buffer_load_d16,
        adopt_buffer_load_d16,
        suffix
    )
}

#[inline]
pub(in crate::translate) fn decide_buffer_load_d16<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    suffix: &str,
) -> bool {
    match !suffix.starts_with("d16") {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_load_d16.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_load_d16.refused",
            false
        ),
    }
}

#[inline]
fn adopt_buffer_load_d16<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.buffer_load_d16.consume",
        native
    )
}

#[inline]
pub(super) fn buffer_store_d16<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    suffix: &str,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.buffer_store_d16",
        decide_buffer_store_d16,
        adopt_buffer_store_d16,
        suffix
    )
}

#[inline]
pub(in crate::translate) fn decide_buffer_store_d16<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    suffix: &str,
) -> bool {
    match !suffix.starts_with("d16") {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_store_d16.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_store_d16.refused",
            false
        ),
    }
}

#[inline]
fn adopt_buffer_store_d16<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.buffer_store_d16.consume",
        native
    )
}

#[inline]
pub(super) fn buffer_atomic<H: EmissionHook>(hook: &mut H, pc: Option<u32>, op: &str) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.buffer_atomic",
        decide_buffer_atomic,
        adopt_buffer_atomic,
        op
    )
}

#[inline]
pub(in crate::translate) fn decide_buffer_atomic<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    op: &str,
) -> bool {
    let native =
        !(op.ends_with("_x2") || op.starts_with('f') || matches!(op, "csub" | "inc" | "dec"));
    match native {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_atomic.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_atomic.refused",
            false
        ),
    }
}

#[inline]
fn adopt_buffer_atomic<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.buffer_atomic.consume",
        native
    )
}

#[inline]
pub(super) fn image_packed<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    name: &str,
    a16: bool,
    d16: bool,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.image_packed",
        decide_image_packed,
        adopt_image_packed,
        name,
        a16,
        d16
    )
}

#[inline]
pub(in crate::translate) fn decide_image_packed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    name: &str,
    a16: bool,
    d16: bool,
) -> bool {
    match !preflight::image_packed_unsupported(name, a16, d16) {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_packed.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_packed.refused",
            false
        ),
    }
}

#[inline]
fn adopt_image_packed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.image_packed.consume",
        native
    )
}

#[inline]
pub(super) fn image_write<H: EmissionHook>(hook: &mut H, pc: Option<u32>, storage: bool) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.image_write",
        decide_image_write,
        adopt_image_write,
        storage
    )
}

#[inline]
pub(in crate::translate) fn decide_image_write<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    storage: bool,
) -> bool {
    match storage {
        true => crate::decide!(P, evaluation, "translate.memory.image_write.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.image_write.refused", false),
    }
}

#[inline]
fn adopt_image_write<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.image_write.consume",
        native
    )
}

#[inline]
pub(super) fn image_mip<H: EmissionHook>(hook: &mut H, pc: Option<u32>, mips: bool) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.image_mip",
        decide_image_mip,
        adopt_image_mip,
        mips
    )
}

#[inline]
pub(in crate::translate) fn decide_image_mip<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    mips: bool,
) -> bool {
    match mips {
        true => crate::decide!(P, evaluation, "translate.memory.image_mip.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.image_mip.refused", false),
    }
}

#[inline]
fn adopt_image_mip<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.image_mip.consume", native)
}

#[inline]
pub(super) fn query_stage<H: EmissionHook>(hook: &mut H, pc: Option<u32>, stage: Stage) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.query_stage",
        decide_query_stage,
        adopt_query_stage,
        stage
    )
}

#[inline]
pub(in crate::translate) fn decide_query_stage<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    stage: Stage,
) -> bool {
    match mem::sample_lod_stage(stage) {
        true => crate::decide!(P, evaluation, "translate.memory.query_stage.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.query_stage.refused", false),
    }
}

#[inline]
fn adopt_query_stage<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.query_stage.consume",
        native
    )
}

#[inline]
pub(super) fn cube_grad<H: EmissionHook>(hook: &mut H, pc: Option<u32>, derivatives: bool) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.cube_grad",
        decide_cube_grad,
        adopt_cube_grad,
        derivatives
    )
}

#[inline]
pub(in crate::translate) fn decide_cube_grad<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    derivatives: bool,
) -> bool {
    match !derivatives {
        true => crate::decide!(P, evaluation, "translate.memory.cube_grad.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.cube_grad.refused", false),
    }
}

#[inline]
fn adopt_cube_grad<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.cube_grad.consume", native)
}

#[inline]
pub(super) fn min_lod<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    clamp: bool,
    lod: bool,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.min_lod",
        decide_min_lod,
        adopt_min_lod,
        clamp,
        lod
    )
}

#[inline]
pub(in crate::translate) fn decide_min_lod<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    clamp: bool,
    lod: bool,
) -> bool {
    match !mem::sample_ignores_clamp(clamp, lod) {
        true => crate::decide!(P, evaluation, "translate.memory.min_lod.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.min_lod.refused", false),
    }
}

#[inline]
fn adopt_min_lod<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.min_lod.consume", native)
}

#[inline]
pub(super) fn position<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    target: u32,
    layout: bool,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.position",
        decide_position,
        adopt_position,
        target,
        layout
    )
}

#[inline]
pub(in crate::translate) fn decide_position<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    target: u32,
    layout: bool,
) -> bool {
    match target < 16 && layout {
        true => crate::decide!(P, evaluation, "translate.memory.position.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.position.refused", false),
    }
}

#[inline]
fn adopt_position<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.position.consume", native)
}

#[inline]
pub(super) fn gds_barrier<H: EmissionHook>(hook: &mut H, pc: Option<u32>, name: &str) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.gds_barrier",
        decide_gds_barrier,
        adopt_gds_barrier,
        name
    )
}

#[inline]
pub(in crate::translate) fn decide_gds_barrier<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    name: &str,
) -> bool {
    match !name.starts_with("ds_gws_") {
        true => crate::decide!(P, evaluation, "translate.memory.gds_barrier.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.gds_barrier.refused", false),
    }
}

#[inline]
fn adopt_gds_barrier<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.gds_barrier.consume",
        native
    )
}

#[inline]
pub(super) fn gds_ordered<H: EmissionHook>(hook: &mut H, pc: Option<u32>, name: &str) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.gds_ordered",
        decide_gds_ordered,
        adopt_gds_ordered,
        name
    )
}

#[inline]
pub(in crate::translate) fn decide_gds_ordered<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    name: &str,
) -> bool {
    match name != "ds_ordered_count" {
        true => crate::decide!(P, evaluation, "translate.memory.gds_ordered.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.gds_ordered.refused", false),
    }
}

#[inline]
fn adopt_gds_ordered<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.gds_ordered.consume",
        native
    )
}

#[inline]
pub(super) fn ds_offset<H: EmissionHook>(hook: &mut H, pc: Option<u32>, offset1: u32) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.ds_offset",
        decide_ds_offset,
        adopt_ds_offset,
        offset1
    )
}

#[inline]
pub(in crate::translate) fn decide_ds_offset<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    offset1: u32,
) -> bool {
    match offset1 == 0 {
        true => crate::decide!(P, evaluation, "translate.memory.ds_offset.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.ds_offset.refused", false),
    }
}

#[inline]
fn adopt_ds_offset<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.ds_offset.consume", native)
}

#[inline]
pub(super) fn ds_forward<H: EmissionHook>(hook: &mut H, pc: Option<u32>, name: &str) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.ds_forward",
        decide_ds_forward,
        adopt_ds_forward,
        name
    )
}

#[inline]
pub(in crate::translate) fn decide_ds_forward<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    name: &str,
) -> bool {
    match name != "ds_permute_b32" {
        true => crate::decide!(P, evaluation, "translate.memory.ds_forward.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.ds_forward.refused", false),
    }
}

#[inline]
fn adopt_ds_forward<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.ds_forward.consume", native)
}

#[inline]
pub(super) fn image_atomic_form<H: EmissionHook>(hook: &mut H, pc: Option<u32>, op: &str) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.image_atomic_form",
        decide_image_atomic_form,
        adopt_image_atomic_form,
        op
    )
}

#[inline]
pub(in crate::translate) fn decide_image_atomic_form<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    op: &str,
) -> bool {
    let native = matches!(
        op,
        "swap"
            | "cmpswap"
            | "add"
            | "sub"
            | "smin"
            | "umin"
            | "smax"
            | "umax"
            | "and"
            | "or"
            | "xor"
    );
    match native {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_atomic_form.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_atomic_form.refused",
            false
        ),
    }
}

#[inline]
fn adopt_image_atomic_form<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.image_atomic_form.consume",
        native
    )
}

#[inline]
pub(super) fn smem_address<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.smem_address",
        decide_smem_address,
        adopt_smem_address,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_smem_address<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.smem_address.present",
            Some(value)
        ),
        None => crate::decide!(P, evaluation, "translate.memory.smem_address.absent", None),
    }
}

#[inline]
fn adopt_smem_address<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.smem_address.consume",
        native
    )
}

#[inline]
pub(super) fn smem_resource<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    plan: &Plan,
    ins: &Inst,
) -> Option<(usize, Option<usize>)> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.smem_resource",
        decide_smem_resource,
        adopt_smem_resource,
        plan,
        ins
    )
}

#[inline]
pub(in crate::translate) fn decide_smem_resource<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    plan: &Plan,
    ins: &Inst,
) -> Option<(usize, Option<usize>)> {
    match preflight::resource(plan, ins) {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.smem_resource.present",
            Some(value)
        ),
        None => crate::decide!(P, evaluation, "translate.memory.smem_resource.absent", None),
    }
}

#[inline]
fn adopt_smem_resource<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<(usize, Option<usize>)>,
) -> Option<(usize, Option<usize>)> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.smem_resource.consume",
        native
    )
}

#[inline]
pub(super) fn barycentric<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.barycentric",
        decide_barycentric,
        adopt_barycentric,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_barycentric<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.barycentric.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_barycentric<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.barycentric.consume",
        native
    )
}

#[inline]
pub(super) fn rt_store<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.rt_store",
        decide_rt_store,
        adopt_rt_store,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_rt_store<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.rt_store.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_rt_store<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.rt_store.consume", native)
}

#[inline]
pub(super) fn rt_load<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.rt_load",
        decide_rt_load,
        adopt_rt_load,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_rt_load<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.rt_load.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_rt_load<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.rt_load.consume", native)
}

#[inline]
pub(super) fn swz_kind<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.swz_kind",
        decide_swz_kind,
        adopt_swz_kind,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_swz_kind<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.swz_kind.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_swz_kind<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.swz_kind.consume", native)
}

#[inline]
pub(super) fn swz_range<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.swz_range",
        decide_swz_range,
        adopt_swz_range,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_swz_range<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.swz_range.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_swz_range<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.swz_range.consume", native)
}

#[inline]
pub(super) fn attr_plan<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.attr_plan",
        decide_attr_plan,
        adopt_attr_plan,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_attr_plan<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.attr_plan.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_attr_plan<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.attr_plan.consume", native)
}

#[inline]
pub(super) fn raw_plan<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.raw_plan",
        decide_raw_plan,
        adopt_raw_plan,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_raw_plan<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.raw_plan.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_raw_plan<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.raw_plan.consume", native)
}

#[inline]
pub(super) fn raw_load_fn<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.raw_load_fn",
        decide_raw_load_fn,
        adopt_raw_load_fn,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_raw_load_fn<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.raw_load_fn.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_raw_load_fn<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.raw_load_fn.consume",
        native
    )
}

#[inline]
pub(super) fn texel_plan<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.texel_plan",
        decide_texel_plan,
        adopt_texel_plan,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_texel_plan<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.texel_plan.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_texel_plan<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.texel_plan.consume", native)
}

#[inline]
pub(super) fn global_resource<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    plan: &Plan,
    ins: &Inst,
) -> Option<(usize, Option<usize>)> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.global_resource",
        decide_global_resource,
        adopt_global_resource,
        plan,
        ins
    )
}

#[inline]
pub(in crate::translate) fn decide_global_resource<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    plan: &Plan,
    ins: &Inst,
) -> Option<(usize, Option<usize>)> {
    match preflight::resource(plan, ins) {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.global_resource.present",
            Some(value)
        ),
        None => crate::decide!(
            P,
            evaluation,
            "translate.memory.global_resource.absent",
            None
        ),
    }
}

#[inline]
fn adopt_global_resource<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<(usize, Option<usize>)>,
) -> Option<(usize, Option<usize>)> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.global_resource.consume",
        native
    )
}

#[inline]
pub(super) fn image_resource<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    plan: &Plan,
    ins: &Inst,
) -> Option<(usize, Option<usize>)> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.image_resource",
        decide_image_resource,
        adopt_image_resource,
        plan,
        ins
    )
}

#[inline]
pub(in crate::translate) fn decide_image_resource<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    plan: &Plan,
    ins: &Inst,
) -> Option<(usize, Option<usize>)> {
    match preflight::resource(plan, ins) {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_resource.present",
            Some(value)
        ),
        None => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_resource.absent",
            None
        ),
    }
}

#[inline]
fn adopt_image_resource<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<(usize, Option<usize>)>,
) -> Option<(usize, Option<usize>)> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.image_resource.consume",
        native
    )
}

#[inline]
pub(super) fn table_index<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.table_index",
        decide_table_index,
        adopt_table_index,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_table_index<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.table_index.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_table_index<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.table_index.consume",
        native
    )
}

#[inline]
pub(super) fn table_entry<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.table_entry",
        decide_table_entry,
        adopt_table_entry,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_table_entry<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.table_entry.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_table_entry<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.table_entry.consume",
        native
    )
}

#[inline]
pub(super) fn table_pair<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.table_pair",
        decide_table_pair,
        adopt_table_pair,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_table_pair<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.table_pair.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_table_pair<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.table_pair.consume", native)
}

#[inline]
pub(super) fn ring_values<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.ring_values",
        decide_ring_values,
        adopt_ring_values,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_ring_values<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.ring_values.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_ring_values<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.ring_values.consume",
        native
    )
}

#[inline]
pub(super) fn ring_function<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.ring_function",
        decide_ring_function,
        adopt_ring_function,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_ring_function<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.ring_function.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_ring_function<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.ring_function.consume",
        native
    )
}

#[inline]
pub(super) fn ring_push<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.ring_push",
        decide_ring_push,
        adopt_ring_push,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_ring_push<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.ring_push.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_ring_push<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.ring_push.consume", native)
}

#[inline]
pub(super) fn sampler<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.sampler",
        decide_sampler,
        adopt_sampler,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_sampler<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.sampler.present",
            Some(value)
        ),
        None => crate::decide!(P, evaluation, "translate.memory.sampler.absent", None),
    }
}

#[inline]
fn adopt_sampler<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.sampler.consume", native)
}

#[inline]
pub(super) fn gds_binding<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.gds_binding",
        decide_gds_binding,
        adopt_gds_binding,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_gds_binding<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.gds_binding.present",
            Some(value)
        ),
        None => None,
    }
}

#[inline]
fn adopt_gds_binding<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.gds_binding.consume",
        native
    )
}

#[inline]
pub(super) fn ds_lds<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.ds_lds",
        decide_ds_lds,
        adopt_ds_lds,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_ds_lds<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.ds_lds.present",
            Some(value)
        ),
        None => crate::decide!(P, evaluation, "translate.memory.ds_lds.absent", None),
    }
}

#[inline]
fn adopt_ds_lds<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.ds_lds.consume", native)
}

#[inline]
pub(super) fn gds_atomic<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.gds_atomic",
        decide_gds_atomic,
        adopt_gds_atomic,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_gds_atomic<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.gds_atomic.present",
            Some(value)
        ),
        None => crate::decide!(P, evaluation, "translate.memory.gds_atomic.absent", None),
    }
}

#[inline]
fn adopt_gds_atomic<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.gds_atomic.consume", native)
}

#[inline]
pub(super) fn ds_atomic<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    value: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.ds_atomic",
        decide_ds_atomic,
        adopt_ds_atomic,
        value
    )
}

#[inline]
pub(in crate::translate) fn decide_ds_atomic<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    value: Option<T>,
) -> Option<T> {
    match value {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.ds_atomic.present",
            Some(value)
        ),
        None => crate::decide!(P, evaluation, "translate.memory.ds_atomic.absent", None),
    }
}

#[inline]
fn adopt_ds_atomic<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(P, evaluation, "translate.memory.ds_atomic.consume", native)
}

#[inline]
pub(super) fn buffer_resource<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    plan: &Plan,
    ins: &Inst,
) -> Option<(usize, Option<usize>)> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.buffer_resource",
        decide_buffer_resource,
        adopt_buffer_resource,
        plan,
        ins
    )
}

#[inline]
pub(in crate::translate) fn decide_buffer_resource<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    plan: &Plan,
    ins: &Inst,
) -> Option<(usize, Option<usize>)> {
    match preflight::resource(plan, ins) {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_resource.present",
            Some(value)
        ),
        None => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_resource.absent",
            None
        ),
    }
}

#[inline]
fn adopt_buffer_resource<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<(usize, Option<usize>)>,
) -> Option<(usize, Option<usize>)> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.buffer_resource.consume",
        native
    )
}

#[inline]
pub(super) fn workgroup<H: EmissionHook, A, B>(
    hook: &mut H,
    pc: Option<u32>,
    batch: Option<A>,
    builtin: Option<B>,
) -> Option<Result<A, B>> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.workgroup",
        decide_workgroup,
        adopt_workgroup,
        batch,
        builtin
    )
}

#[inline]
pub(in crate::translate) fn decide_workgroup<P: EvaluationPolicy, A, B>(
    evaluation: &mut Evaluation<'_, P>,
    batch: Option<A>,
    builtin: Option<B>,
) -> Option<Result<A, B>> {
    match batch.map(Ok).or_else(|| builtin.map(Err)) {
        Some(Ok(value)) => crate::decide!(
            P,
            evaluation,
            "translate.memory.workgroup.batch",
            Some(Ok(value))
        ),
        Some(Err(value)) => crate::decide!(
            P,
            evaluation,
            "translate.memory.workgroup.builtin",
            Some(Err(value))
        ),
        // stage_inputs creates WorkgroupId whenever batch_wg is absent.
        // Keep the existing error path if an invalid builder ever violates it.
        None => None,
    }
}

#[inline]
fn adopt_workgroup<P: EvaluationPolicy, A, B>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<Result<A, B>>,
) -> Option<Result<A, B>> {
    crate::consume_decision!(P, evaluation, "translate.memory.workgroup.consume", native)
}

#[inline]
pub(super) fn interp_layout<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    geometry: Option<T>,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.interp_layout",
        decide_interp_layout,
        adopt_interp_layout,
        geometry
    )
}

#[inline]
pub(in crate::translate) fn decide_interp_layout<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    geometry: Option<T>,
) -> Option<T> {
    match geometry {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.interp_layout.geometry",
            Some(value)
        ),
        None => crate::decide!(
            P,
            evaluation,
            "translate.memory.interp_layout.fragment",
            None
        ),
    }
}

#[inline]
fn adopt_interp_layout<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.interp_layout.consume",
        native
    )
}

#[inline]
pub(super) fn interp_load<H: EmissionHook, T, G>(
    hook: &mut H,
    pc: Option<u32>,
    variable: Result<T, G>,
) -> Result<T, G> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.interp_load",
        decide_interp_load,
        adopt_interp_load,
        variable
    )
}

#[inline]
pub(in crate::translate) fn decide_interp_load<P: EvaluationPolicy, T, G>(
    evaluation: &mut Evaluation<'_, P>,
    variable: Result<T, G>,
) -> Result<T, G> {
    match variable {
        Err(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.interp_load.geometry",
            Err(value)
        ),
        Ok(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.interp_load.fragment",
            Ok(value)
        ),
    }
}

#[inline]
fn adopt_interp_load<P: EvaluationPolicy, T, G>(
    evaluation: &mut Evaluation<'_, P>,
    native: Result<T, G>,
) -> Result<T, G> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.interp_load.consume",
        native
    )
}

#[inline]
pub(super) fn image_atomic_view<H: EmissionHook, T>(
    hook: &mut H,
    pc: Option<u32>,
    element: Option<T>,
    storage: bool,
    mips: bool,
    class: NumClass,
) -> Option<T> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.image_atomic_view",
        decide_image_atomic_view,
        adopt_image_atomic_view,
        element,
        storage,
        mips,
        class
    )
}

#[inline]
pub(in crate::translate) fn decide_image_atomic_view<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    element: Option<T>,
    storage: bool,
    mips: bool,
    class: NumClass,
) -> Option<T> {
    let native =
        element.filter(|_| storage && !mips && matches!(class, NumClass::Uint | NumClass::Sint));
    match native {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_atomic_view.present",
            Some(value)
        ),
        None => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_atomic_view.absent",
            None
        ),
    }
}

#[inline]
fn adopt_image_atomic_view<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<T>,
) -> Option<T> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.image_atomic_view.consume",
        native
    )
}

#[inline]
pub(super) fn float_load<H: EmissionHook>(hook: &mut H, pc: MemoryPoint, bits: u32) -> u32 {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.float_load",
        decide_float_load,
        adopt_float_load,
        bits
    )
}

#[inline]
pub(in crate::translate) fn decide_float_load<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    bits: u32,
) -> u32 {
    match bits {
        10 => crate::decide!(P, evaluation, "translate.memory.float_load.width-10", 10),
        11 => crate::decide!(P, evaluation, "translate.memory.float_load.width-11", 11),
        16 => crate::decide!(P, evaluation, "translate.memory.float_load.width-16", 16),
        32 => crate::decide!(P, evaluation, "translate.memory.float_load.width-32", 32),
        other => other,
    }
}

#[inline]
fn adopt_float_load<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: u32) -> u32 {
    crate::consume_decision!(P, evaluation, "translate.memory.float_load.consume", native)
}

#[inline]
pub(super) fn float_store<H: EmissionHook>(hook: &mut H, pc: MemoryPoint, bits: u32) -> u32 {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.float_store",
        decide_float_store,
        adopt_float_store,
        bits
    )
}

#[inline]
pub(in crate::translate) fn decide_float_store<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    bits: u32,
) -> u32 {
    match bits {
        16 => crate::decide!(P, evaluation, "translate.memory.float_store.width-16", 16),
        32 => crate::decide!(P, evaluation, "translate.memory.float_store.width-32", 32),
        other => crate::decide!(
            P,
            evaluation,
            "translate.memory.float_store.unsupported-width",
            other
        ),
    }
}

#[inline]
fn adopt_float_store<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: u32) -> u32 {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.float_store.consume",
        native
    )
}

#[inline]
pub(super) fn texel_class<H: EmissionHook>(
    hook: &mut H,
    pc: MemoryPoint,
    class: NumClass,
) -> NumClass {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.texel_class",
        decide_texel_class,
        adopt_texel_class,
        class
    )
}

#[inline]
pub(in crate::translate) fn decide_texel_class<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    class: NumClass,
) -> NumClass {
    match class {
        NumClass::Float => crate::decide!(
            P,
            evaluation,
            "translate.memory.texel_class.float",
            NumClass::Float
        ),
        NumClass::Sint => crate::decide!(
            P,
            evaluation,
            "translate.memory.texel_class.sint",
            NumClass::Sint
        ),
        NumClass::Uint => crate::decide!(
            P,
            evaluation,
            "translate.memory.texel_class.uint",
            NumClass::Uint
        ),
        NumClass::Any => NumClass::Any,
    }
}

#[inline]
fn adopt_texel_class<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: NumClass,
) -> NumClass {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.texel_class.consume",
        native
    )
}

#[inline]
pub(super) fn smem_form<H: EmissionHook>(hook: &mut H, pc: Option<u32>, name: &str) -> ScalarForm {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.smem_form",
        decide_smem_form,
        adopt_smem_form,
        name
    )
}

#[inline]
pub(in crate::translate) fn decide_smem_form<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    name: &str,
) -> ScalarForm {
    match name {
        "s_dcache_inv"
        | "s_gl1_inv"
        | "s_dcache_wb"
        | "s_dcache_discard"
        | "s_dcache_discard_x2"
        | "s_atc_probe"
        | "s_atc_probe_buffer" => crate::decide!(
            P,
            evaluation,
            "translate.memory.smem_form.cache-or-probe",
            ScalarForm::CacheOrProbe
        ),
        "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup" => crate::decide!(
            P,
            evaluation,
            "translate.memory.smem_form.timer-or-wave",
            ScalarForm::TimerOrWave
        ),
        _ => crate::decide!(
            P,
            evaluation,
            "translate.memory.smem_form.unsupported",
            ScalarForm::Unsupported
        ),
    }
}

#[inline]
fn adopt_smem_form<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: ScalarForm,
) -> ScalarForm {
    crate::consume_decision!(P, evaluation, "translate.memory.smem_form.consume", native)
}

#[inline]
pub(super) fn buffer_form<'a, H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    name: &'a str,
) -> MemForm<'a> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.buffer_form",
        decide_buffer_form,
        adopt_buffer_form,
        name
    )
}

#[inline]
pub(in crate::translate) fn decide_buffer_form<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    name: &'a str,
) -> MemForm<'a> {
    if let Some(suffix) = name.strip_prefix("buffer_load_format_") {
        return crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_form.format-load",
            MemForm::FormatLoad(suffix)
        );
    }
    if let Some(suffix) = name.strip_prefix("buffer_store_format_") {
        return crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_form.format-store",
            MemForm::FormatStore(suffix)
        );
    }
    if let Some(suffix) = name.strip_prefix("buffer_load_") {
        return crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_form.load",
            MemForm::Load(suffix)
        );
    }
    if let Some(suffix) = name.strip_prefix("buffer_store_") {
        return crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_form.store",
            MemForm::Store(suffix)
        );
    }
    if let Some(suffix) = name.strip_prefix("buffer_atomic_") {
        return crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_form.atomic",
            MemForm::Atomic(suffix)
        );
    }
    crate::decide!(
        P,
        evaluation,
        "translate.memory.buffer_form.unsupported",
        MemForm::Unsupported
    )
}

#[inline]
fn adopt_buffer_form<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: MemForm<'a>,
) -> MemForm<'a> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.buffer_form.consume",
        native
    )
}

#[inline]
pub(super) fn buffer_load<H: EmissionHook>(hook: &mut H, pc: Option<u32>, kind: &str) -> LoadForm {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.buffer_load",
        decide_buffer_load,
        adopt_buffer_load,
        kind
    )
}

#[inline]
pub(in crate::translate) fn decide_buffer_load<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    kind: &str,
) -> LoadForm {
    match kind {
        "dword" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_load.dword",
            LoadForm::Dwords(1)
        ),
        "dwordx2" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_load.dwordx2",
            LoadForm::Dwords(2)
        ),
        "dwordx3" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_load.dwordx3",
            LoadForm::Dwords(3)
        ),
        "dwordx4" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_load.dwordx4",
            LoadForm::Dwords(4)
        ),
        "ubyte" | "sbyte" | "ushort" | "sshort" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_load.narrow",
            LoadForm::Narrow
        ),
        "ubyte_d16" | "ubyte_d16_hi" | "sbyte_d16" | "sbyte_d16_hi" | "short_d16"
        | "short_d16_hi" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_load.half",
            LoadForm::Half
        ),
        _ => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_load.unsupported",
            LoadForm::Unsupported
        ),
    }
}

#[inline]
fn adopt_buffer_load<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: LoadForm,
) -> LoadForm {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.buffer_load.consume",
        native
    )
}

#[inline]
pub(super) fn buffer_store<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    kind: &str,
) -> StoreForm {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.buffer_store",
        decide_buffer_store,
        adopt_buffer_store,
        kind
    )
}

#[inline]
pub(in crate::translate) fn decide_buffer_store<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    kind: &str,
) -> StoreForm {
    match kind {
        "dword" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_store.dword",
            StoreForm::Dwords(1)
        ),
        "dwordx2" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_store.dwordx2",
            StoreForm::Dwords(2)
        ),
        "dwordx3" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_store.dwordx3",
            StoreForm::Dwords(3)
        ),
        "dwordx4" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_store.dwordx4",
            StoreForm::Dwords(4)
        ),
        "byte" | "short" | "byte_d16_hi" | "short_d16_hi" => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_store.narrow",
            StoreForm::Narrow
        ),
        _ => crate::decide!(
            P,
            evaluation,
            "translate.memory.buffer_store.unsupported",
            StoreForm::Unsupported
        ),
    }
}

#[inline]
fn adopt_buffer_store<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: StoreForm,
) -> StoreForm {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.buffer_store.consume",
        native
    )
}

#[inline]
pub(super) fn image_form<'a, H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    name: &'a str,
) -> ImageForm<'a> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.image_form",
        decide_image_form,
        adopt_image_form,
        name
    )
}

#[inline]
pub(in crate::translate) fn decide_image_form<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    name: &'a str,
) -> ImageForm<'a> {
    match name {
        "image_load" | "image_load_mip" => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_form.load",
            ImageForm::Load
        ),
        "image_store" | "image_store_mip" => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_form.store",
            ImageForm::Store
        ),
        n if n.starts_with("image_atomic_") => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_form.atomic",
            ImageForm::Atomic(&n["image_atomic_".len()..])
        ),
        "image_get_resinfo" => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_form.info",
            ImageForm::Info
        ),
        n if n.starts_with("image_sample")
            || n.starts_with("image_gather4")
            || n == "image_get_lod" =>
        {
            crate::decide!(
                P,
                evaluation,
                "translate.memory.image_form.sample",
                ImageForm::Sample
            )
        }
        _ => crate::decide!(
            P,
            evaluation,
            "translate.memory.image_form.unsupported",
            ImageForm::Unsupported
        ),
    }
}

#[inline]
fn adopt_image_form<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: ImageForm<'a>,
) -> ImageForm<'a> {
    crate::consume_decision!(P, evaluation, "translate.memory.image_form.consume", native)
}

#[inline]
pub(super) fn ds_form<H: EmissionHook>(hook: &mut H, pc: Option<u32>, name: &str) -> DsForm {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.ds_form",
        decide_ds_form,
        adopt_ds_form,
        name
    )
}

#[inline]
pub(in crate::translate) fn decide_ds_form<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    name: &str,
) -> DsForm {
    match name {
        "ds_write_b32"
        | "ds_write_b64"
        | "ds_write_b96"
        | "ds_write_b128"
        | "ds_write_addtid_b32" => crate::decide!(
            P,
            evaluation,
            "translate.memory.ds_form.write",
            DsForm::Write
        ),
        "ds_write2_b32" | "ds_write2st64_b32" | "ds_write2_b64" | "ds_write2st64_b64" => {
            crate::decide!(
                P,
                evaluation,
                "translate.memory.ds_form.write-pair",
                DsForm::WritePair
            )
        }
        "ds_write_b8" | "ds_write_b16" | "ds_write_b8_d16_hi" | "ds_write_b16_d16_hi" => {
            crate::decide!(
                P,
                evaluation,
                "translate.memory.ds_form.write-narrow",
                DsForm::WriteNarrow
            )
        }
        "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" | "ds_read_addtid_b32" => {
            crate::decide!(P, evaluation, "translate.memory.ds_form.read", DsForm::Read)
        }
        "ds_read2_b32" | "ds_read2st64_b32" | "ds_read2_b64" | "ds_read2st64_b64" => {
            crate::decide!(
                P,
                evaluation,
                "translate.memory.ds_form.read-pair",
                DsForm::ReadPair
            )
        }
        "ds_read_u8" | "ds_read_i8" | "ds_read_u16" | "ds_read_i16" => crate::decide!(
            P,
            evaluation,
            "translate.memory.ds_form.read-narrow",
            DsForm::ReadNarrow
        ),
        n if n.ends_with("_u32") || n.ends_with("_i32") || n.ends_with("_b32") => crate::decide!(
            P,
            evaluation,
            "translate.memory.ds_form.atomic",
            DsForm::Atomic
        ),
        _ => crate::decide!(
            P,
            evaluation,
            "translate.memory.ds_form.unsupported",
            DsForm::Unsupported
        ),
    }
}

#[inline]
fn adopt_ds_form<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: DsForm,
) -> DsForm {
    crate::consume_decision!(P, evaluation, "translate.memory.ds_form.consume", native)
}

#[inline]
pub(super) fn lds_limit<H: EmissionHook>(hook: &mut H, pc: Option<u32>, dwords: u32) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.lds_limit",
        decide_lds_limit,
        adopt_lds_limit,
        dwords
    )
}

#[inline]
pub(in crate::translate) fn decide_lds_limit<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    dwords: u32,
) -> bool {
    match !mem::lds_over_limit(dwords) {
        true => crate::decide!(P, evaluation, "translate.memory.lds_limit.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.lds_limit.refused", false),
    }
}

#[inline]
fn adopt_lds_limit<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.lds_limit.consume", native)
}

#[inline]
pub(super) fn load_format<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    fmt: u16,
) -> BufferLoadFormat {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.load_format",
        decide_load_format,
        adopt_load_format,
        fmt
    )
}

#[inline]
pub(in crate::translate) fn decide_load_format<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    fmt: u16,
) -> BufferLoadFormat {
    match mem::storage_buffer_format(fmt) {
        Some(format) => crate::decide!(
            P,
            evaluation,
            "translate.memory.load_format.defined",
            BufferLoadFormat::Defined(format)
        ),
        None if mem::warn_invalid_load_format(fmt) => crate::decide!(
            P,
            evaluation,
            "translate.memory.load_format.unsupported",
            BufferLoadFormat::Unsupported
        ),
        None => crate::decide!(
            P,
            evaluation,
            "translate.memory.load_format.invalid",
            BufferLoadFormat::Invalid
        ),
    }
}

#[inline]
fn adopt_load_format<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: BufferLoadFormat,
) -> BufferLoadFormat {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.load_format.consume",
        native
    )
}

#[inline]
pub(super) fn store_format<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    fmt: u16,
) -> Option<format::Format> {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.store_format",
        decide_store_format,
        adopt_store_format,
        fmt
    )
}

#[inline]
pub(in crate::translate) fn decide_store_format<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    fmt: u16,
) -> Option<format::Format> {
    match mem::storage_buffer_format(fmt) {
        Some(value) => crate::decide!(
            P,
            evaluation,
            "translate.memory.store_format.present",
            Some(value)
        ),
        None => crate::decide!(P, evaluation, "translate.memory.store_format.absent", None),
    }
}

#[inline]
fn adopt_store_format<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: Option<format::Format>,
) -> Option<format::Format> {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.store_format.consume",
        native
    )
}

#[inline]
pub(super) fn color_compare<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    compare: bool,
    depth: bool,
    manual: bool,
    query: bool,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.color_compare",
        decide_color_compare,
        adopt_color_compare,
        compare,
        depth,
        manual,
        query
    )
}

#[inline]
pub(in crate::translate) fn decide_color_compare<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    compare: bool,
    depth: bool,
    manual: bool,
    query: bool,
) -> bool {
    match !mem::sample_ignores_color_compare(compare, depth, manual, query) {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.color_compare.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.color_compare.refused",
            false
        ),
    }
}

#[inline]
fn adopt_color_compare<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.color_compare.consume",
        native
    )
}

#[inline]
pub(super) fn cube_dimension<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    idim: ImageDim,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.cube_dimension",
        decide_cube_dimension,
        adopt_cube_dimension,
        idim
    )
}

#[inline]
pub(in crate::translate) fn decide_cube_dimension<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    idim: ImageDim,
) -> bool {
    match !mem::sample_cube_dimension_mismatch(idim) {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.cube_dimension.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.cube_dimension.refused",
            false
        ),
    }
}

#[inline]
fn adopt_cube_dimension<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.cube_dimension.consume",
        native
    )
}

#[inline]
pub(super) fn sample_offset<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    rdim: ImageDim,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.sample_offset",
        decide_sample_offset,
        adopt_sample_offset,
        rdim
    )
}

#[inline]
pub(in crate::translate) fn decide_sample_offset<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    rdim: ImageDim,
) -> bool {
    match mem::sample_offset_allowed(rdim) {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.sample_offset.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.sample_offset.refused",
            false
        ),
    }
}

#[inline]
fn adopt_sample_offset<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.sample_offset.consume",
        native
    )
}

#[inline]
pub(super) fn gather_offset<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    rdim: ImageDim,
) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.gather_offset",
        decide_gather_offset,
        adopt_gather_offset,
        rdim
    )
}

#[inline]
pub(in crate::translate) fn decide_gather_offset<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    rdim: ImageDim,
) -> bool {
    match mem::sample_offset_allowed(rdim) {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.gather_offset.accepted",
            true
        ),
        false => crate::decide!(
            P,
            evaluation,
            "translate.memory.gather_offset.refused",
            false
        ),
    }
}

#[inline]
fn adopt_gather_offset<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.gather_offset.consume",
        native
    )
}

#[inline]
pub(super) fn packed_export<H: EmissionHook>(hook: &mut H, pc: Option<u32>, en: u32) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.packed_export",
        decide_packed_export,
        adopt_packed_export,
        en
    )
}

#[inline]
pub(in crate::translate) fn decide_packed_export<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    en: u32,
) -> bool {
    match mem::packed_export_enable_supported(en) {
        true => crate::decide!(
            P,
            evaluation,
            "translate.memory.packed_export.accepted",
            true
        ),
        false => false,
    }
}

#[inline]
fn adopt_packed_export<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: bool,
) -> bool {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.packed_export.consume",
        native
    )
}

#[inline]
pub(super) fn mrt_format<H: EmissionHook>(hook: &mut H, pc: Option<u32>, format: u8) -> bool {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.mrt_format",
        decide_mrt_format,
        adopt_mrt_format,
        format
    )
}

#[inline]
pub(in crate::translate) fn decide_mrt_format<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    format: u8,
) -> bool {
    match mem::mrt_format_supported(format) {
        true => crate::decide!(P, evaluation, "translate.memory.mrt_format.accepted", true),
        false => crate::decide!(P, evaluation, "translate.memory.mrt_format.refused", false),
    }
}

#[inline]
fn adopt_mrt_format<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, native: bool) -> bool {
    crate::consume_decision!(P, evaluation, "translate.memory.mrt_format.consume", native)
}

#[inline]
pub(super) fn export_target<H: EmissionHook>(
    hook: &mut H,
    pc: Option<u32>,
    target: u32,
) -> ExportTarget {
    evaluate!(
        H,
        hook,
        pc,
        "translate.memory.export_target",
        decide_export_target,
        adopt_export_target,
        target
    )
}

#[inline]
pub(in crate::translate) fn decide_export_target<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    target: u32,
) -> ExportTarget {
    match target {
        0..=7 => crate::decide!(
            P,
            evaluation,
            "translate.memory.export_target.color",
            ExportTarget::Color
        ),
        8 => crate::decide!(
            P,
            evaluation,
            "translate.memory.export_target.depth",
            ExportTarget::Depth
        ),
        9 | 20 => crate::decide!(
            P,
            evaluation,
            "translate.memory.export_target.nodata",
            ExportTarget::NoData
        ),
        12 => crate::decide!(
            P,
            evaluation,
            "translate.memory.export_target.position",
            ExportTarget::Position
        ),
        13..=16 => crate::decide!(
            P,
            evaluation,
            "translate.memory.export_target.additionalposition",
            ExportTarget::AdditionalPosition
        ),
        32..=63 => crate::decide!(
            P,
            evaluation,
            "translate.memory.export_target.parameter",
            ExportTarget::Parameter
        ),
        _ => ExportTarget::Undefined,
    }
}

#[inline]
fn adopt_export_target<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    native: ExportTarget,
) -> ExportTarget {
    crate::consume_decision!(
        P,
        evaluation,
        "translate.memory.export_target.consume",
        native
    )
}
