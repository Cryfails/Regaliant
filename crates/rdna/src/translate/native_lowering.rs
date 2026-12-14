//! Preparation-only lowering of a decoded and linked stage.

use crate::Inst;
use crate::analysis::Plan;
use crate::translate::{self, Output, SgFrame, Spec, Stage, fmtplan::FormatPlan};

#[path = "native_lowering/image_reach.rs"]
mod image_reach;
pub use image_reach::{
    CommandInput, CommandInputs, ImageAccessGuard, ImageAccessVariant, prove_image_accesses,
    specialize_image_accesses,
};

#[derive(Clone, Copy)]
pub struct Profile {
    /// Size of the shader's subgroup, or zero if the stage cannot use subgroups.
    pub subgroup_lanes: u32,
    /// The compute executable requires this size and full subgroups.
    pub full_compute_subgroups: bool,
    pub subgroup_ballot: bool,
    pub subgroup_shuffle: bool,
    /// The device offers the reductions and reconvergence needed for aggregation.
    pub subgroup_aggregation: bool,
    pub pops_memory_model: bool,
}

pub struct Lowered {
    pub spec: Spec,
    pub output: Output,
    pub formats: FormatPlan,
    pub selected_lod: Option<translate::lodfeed::SelectedLayout>,
}

#[derive(Debug)]
pub struct Refusal {
    pub name: &'static str,
    pub detail: String,
}

impl Refusal {
    fn named(name: &'static str) -> Self {
        Self {
            name,
            detail: String::new(),
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.detail.is_empty() {
            f.write_str(self.name)
        } else {
            write!(f, "{}: {}", self.name, self.detail)
        }
    }
}

pub fn lower(code: &[Inst], plan: &Plan, spec: Spec, profile: Profile) -> Result<Lowered, Refusal> {
    lower_with_feedback(code, plan, spec, profile, &[])
}

pub fn lower_with_feedback(
    code: &[Inst],
    plan: &Plan,
    mut spec: Spec,
    profile: Profile,
    selected_pairs: &[(usize, usize)],
) -> Result<Lowered, Refusal> {
    if code.is_empty() {
        return Err(Refusal::named("native_shader_empty_program"));
    }
    check_extent(code)?;
    if spec.has_marks() || spec.probe.is_some() || spec.dump.is_some() {
        return Err(Refusal::named("native_shader_instrumented_spec"));
    }
    if spec.sg_waves || spec.per_lane || spec.lane_votes || spec.lockstep_off {
        return Err(Refusal::named("native_shader_reference_lane_mode"));
    }
    if !plan.errors.is_empty() {
        let detail = translate::pops::delivery_mask(code, &spec)
            .err()
            .unwrap_or_else(|| plan.errors.join("; "));
        return Err(lowering_refusal("native_shader_analysis_refused", detail));
    }
    let lanes = profile.subgroup_lanes;
    let mut frame = SgFrame::for_size(lanes);
    if lanes == 0 {
        frame = SgFrame::Refused("subgroup_stage_not_offered");
    }
    if spec.stage == Stage::Compute {
        // For identity-sensitive subgroup operations, an index derived
        // from the subgroup is valid only with a fixed size and full groups.
        let threads = spec
            .cs_local_size
            .into_iter()
            .try_fold(1u32, |n, axis| n.checked_mul(axis))
            .filter(|&n| n > 0 && n <= 1024)
            .ok_or_else(|| Refusal::named("workgroup_over_limit"))?;
        let subgroup_identity = profile.full_compute_subgroups
            && lanes.is_power_of_two()
            && (32..=128).contains(&lanes);
        let has_lane_exchange = code.iter().any(crate::cross_lane);
        let needs_full_wave = spec.wave64
            && code.iter().any(|inst| {
                matches!(
                    inst.base_name(),
                    Some("v_readlane_b32" | "v_readfirstlane_b32")
                )
            });
        let needs_workgroup = !subgroup_identity
            || !profile.subgroup_ballot
            || !profile.subgroup_shuffle
            || (needs_full_wave && lanes < 64);
        if needs_workgroup && has_lane_exchange && straight_line_exchange(code) {
            frame = SgFrame::Workgroup;
            spec.lane_identity = false;
            spec.lane_pad = false;
        } else if subgroup_identity {
            spec.lane_identity = true;
            spec.lane_pad = threads % lanes != 0;
        } else {
            if has_lane_exchange {
                let name = frame.refusal().unwrap_or("lane_identity_device");
                return Err(Refusal::named(name));
            }
            spec.lane_identity = false;
            spec.lane_pad = false;
        }
    }

    let selected_lod = if selected_pairs.is_empty() {
        None
    } else {
        Some(
            translate::lodfeed::SelectedLayout::new(code, plan, &spec, selected_pairs)
                .map_err(Refusal::named)?,
        )
    };
    let output = translate::translate_prepared(
        code,
        plan,
        &spec,
        frame,
        lanes,
        profile.pops_memory_model,
        profile.subgroup_aggregation,
        selected_lod.as_ref(),
    )
    .map_err(|detail| lowering_refusal("native_shader_lowering_refused", detail))?;
    if let Some(warning) = output.warnings.first() {
        return Err(lowering_refusal(
            "native_shader_lowering_warning",
            warning.clone(),
        ));
    }
    if spec.partial_tail && !output.partial_tail && spec.cs_local_size != [1; 3] {
        return Err(Refusal::named("partial_tail_module_unmasked"));
    }
    let formats = translate::fmtplan::format_plan(code, plan, spec.stage == Stage::Vertex)
        .map_err(Refusal::named)?;
    Ok(Lowered {
        spec,
        output,
        formats,
        selected_lod,
    })
}

fn straight_line_exchange(code: &[Inst]) -> bool {
    // The generic uniformity analysis treats lane-read results as uniform.
    // Across a multi-wave workgroup, they can differ by wave. Until branch
    // dependencies are proven at that scope, use only a straight-line phase.
    !code.iter().any(|inst| inst.branch_target().is_some())
        && code
            .iter()
            .filter(|inst| crate::cross_lane(inst))
            .all(|inst| match inst.ext {
                crate::Ext::Dpp16(_) | crate::Ext::Dpp8(..) => true,
                crate::Ext::None => matches!(
                    inst.base_name(),
                    Some(
                        "v_readlane_b32"
                            | "v_readfirstlane_b32"
                            | "v_permlane16_b32"
                            | "v_permlanex16_b32"
                    )
                ),
                _ => false,
            })
}

fn check_extent(code: &[Inst]) -> Result<(), Refusal> {
    let invalid = |pc| Refusal {
        name: "native_shader_program_extent_unproved",
        detail: format!("no decoded successor at {pc:#x}"),
    };
    if code[0].pc != 0
        || code.iter().any(|inst| inst.len == 0)
        || code
            .windows(2)
            .any(|pair| pair[0].pc.saturating_add(u32::from(pair[0].len) * 4) > pair[1].pc)
    {
        return Err(invalid(0));
    }
    let mut seen = vec![false; code.len()];
    let mut pending = vec![0];
    let mut end = false;
    while let Some(index) = pending.pop() {
        if std::mem::replace(&mut seen[index], true) {
            continue;
        }
        let inst = &code[index];
        if inst.is_endpgm() {
            end = true;
            continue;
        }
        if let Some(target) = inst.branch_target() {
            let target = code
                .binary_search_by_key(&target, |i| i.pc)
                .map_err(|_| invalid(target))?;
            pending.push(target);
            if inst.base_name() == Some("s_branch") {
                continue;
            }
        }
        let next = inst
            .pc
            .checked_add(u32::from(inst.len) * 4)
            .ok_or_else(|| invalid(inst.pc))?;
        if !code.get(index + 1).is_some_and(|other| other.pc == next) {
            return Err(invalid(next));
        }
        pending.push(index + 1);
    }
    if !end {
        return Err(Refusal::named("native_shader_program_end_unproved"));
    }
    Ok(())
}

fn lowering_refusal(fallback: &'static str, detail: String) -> Refusal {
    use translate::floatmode::refusal as float;
    use translate::sgframe::refusal as subgroup;
    let name = translate::pops::refusal(&detail)
        .or_else(|| {
            [
                float::FLUSH_OP_IN_PRESERVE,
                float::MODE_CHANGED,
                float::HWREG_PAST_BIT_31,
                float::HEADER_MISSING,
                float::ROUND_DIRECTED,
                float::DENORM_PARTIAL,
                subgroup::SUBGROUP_BELOW_GUEST_WAVE,
                subgroup::SUBGROUP_OVER_BALLOT_WIDTH,
                subgroup::SUBGROUP_NOT_POWER_OF_TWO,
                subgroup::LANE_MODE_NEEDS_32,
                "subgroup_stage_not_offered",
                "partial_tail_module_unmasked",
                "workgroup_lane_phase_unproven",
            ]
            .into_iter()
            .find(|name| {
                detail
                    .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
                    .any(|part| part == *name)
            })
        })
        .unwrap_or(fallback);
    Refusal { name, detail }
}

/// Count the actual shared memory declared by the emitter, including any
/// temporary lane exchange. Its workgroup storage is u32 scalars and arrays.
pub fn shared_bytes(words: &[u32]) -> Result<u64, &'static str> {
    use rspirv::dr::Operand as O;
    use rspirv::spirv::{Op, StorageClass};
    let module = rspirv::dr::load_words(words).map_err(|_| "native_shader_spirv_unreadable")?;
    let mut scalar_and_array_sizes = crate::HashMap::<u32, u64>::default();
    let mut constants = crate::HashMap::<u32, u64>::default();
    let mut pointers = crate::HashMap::<u32, u32>::default();
    let unknown = "native_shader_workgroup_storage_unknown";
    let mut total = 0u64;
    for inst in module.types_global_values {
        match (inst.class.opcode, inst.operands.as_slice(), inst.result_id) {
            (Op::TypeInt, [O::LiteralBit32(32), _], Some(id)) => {
                scalar_and_array_sizes.insert(id, 4);
            }
            (Op::Constant, [O::LiteralBit32(value)], Some(id)) => {
                constants.insert(id, u64::from(*value));
            }
            (Op::TypeArray, [O::IdRef(element), O::IdRef(length)], Some(id)) => {
                if let (Some(&size), Some(&length)) =
                    (scalar_and_array_sizes.get(element), constants.get(length))
                {
                    scalar_and_array_sizes.insert(id, size.checked_mul(length).ok_or(unknown)?);
                }
            }
            (
                Op::TypePointer,
                [O::StorageClass(StorageClass::Workgroup), O::IdRef(ty)],
                Some(id),
            ) => {
                pointers.insert(id, *ty);
            }
            (Op::Variable, [O::StorageClass(StorageClass::Workgroup), ..], _) => {
                let ty = pointers
                    .get(&inst.result_type.ok_or(unknown)?)
                    .ok_or(unknown)?;
                total = total
                    .checked_add(*scalar_and_array_sizes.get(ty).ok_or(unknown)?)
                    .ok_or(unknown)?;
            }
            _ => {}
        }
    }
    Ok(total)
}
