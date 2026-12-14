//! Native shader preparation for the immutable device profile and K's
//! linked stage inputs. The record is built before issue or store lookup.

use crate::gpu::native_frame::resource::{DeviceProfile, PreparedShader, ShaderPreparation};
use crate::gpu::spirv_code;
use rdna::analysis::Plan;
use rdna::native_lowering::{self, Refusal};
use rdna::translate::{self, BindingKind, Spec, Stage};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub(crate) struct NativeShaderPreparation;

pub(crate) fn hash_words(words: &[u32]) -> u64 {
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    words.hash(&mut hash);
    hash.finish()
}

impl ShaderPreparation for NativeShaderPreparation {
    fn prepare(
        &self,
        profile: &DeviceProfile,
        program: &[rdna::Inst],
        plan: Arc<Plan>,
        spec: Spec,
    ) -> Result<Arc<PreparedShader>, &'static str> {
        Self::prepare_decoded(profile, program, plan, spec).map_err(|err| err.name)
    }
}

impl NativeShaderPreparation {
    /// Prepare a known executable extent. The caller owns its header or
    /// registration version and checks that exact identity at lookup.
    pub(crate) fn prepare_words(
        profile: &DeviceProfile,
        words: &[u32],
        code_hash: u64,
        spec: Spec,
    ) -> Result<Arc<PreparedShader>, Refusal> {
        if hash_words(words) != code_hash {
            return Err(named("native_shader_code_hash_mismatch"));
        }
        let program = rdna::decode_native_program(words).map_err(|err| Refusal {
            name: "native_shader_decode_failed",
            detail: err.0,
        })?;
        let plan = Arc::new(rdna::analysis::analyze_native(
            &program,
            spec.user_sgprs,
            spec.user_base,
            &translate::spec_seeds(&spec),
        ));
        Self::prepare_decoded(profile, &program, plan, spec)
    }

    pub(crate) fn prepare_decoded(
        profile: &DeviceProfile,
        program: &[rdna::Inst],
        plan: Arc<Plan>,
        spec: Spec,
    ) -> Result<Arc<PreparedShader>, Refusal> {
        let device = profile.identity().map_err(named)?;
        let route = profile.modes.lowering_profile(&profile.offer, spec.stage);
        let stage = spec.stage;
        let native_lowering::Lowered {
            spec,
            mut output,
            formats,
        } = native_lowering::lower(program, &plan, spec, route).map_err(|mut refusal| {
            if !refusal.detail.is_empty() {
                refusal.detail = format!("{stage:?}: {}", refusal.detail);
            }
            refusal
        })?;
        if output
            .bindings
            .iter()
            .any(|binding| binding.kind == BindingKind::Marks)
        {
            return Err(named("native_shader_written_bit_binding"));
        }
        output.spirv =
            spirv_code::finalize_prepared(output.spirv, &profile.modes).map_err(named)?;
        if let Some(missing) = profile.offer.module_missing(&output.spirv) {
            return Err(named(missing.detail()));
        }
        if spec.stage == Stage::Compute {
            let local = if output.group_padded_lanes == 0 {
                spec.cs_local_size
            } else {
                [
                    spec.cs_local_size.into_iter().product::<u32>() + output.group_padded_lanes,
                    1,
                    1,
                ]
            };
            let shared = native_lowering::shared_bytes(&output.spirv).map_err(named)?;
            profile
                .offer
                .workgroup_fits(local, 1024, shared, u64::MAX)
                .map_err(named)?;
        }
        let mut id = std::collections::hash_map::DefaultHasher::new();
        for inst in program {
            (inst.pc, inst.len, inst.w0, inst.w1, inst.lit, inst.nsa).hash(&mut id);
        }
        spec.hash(&mut id);
        (
            device.uuid,
            device.binary_version,
            device.pipeline_cache_uuid,
            device.modes,
        )
            .hash(&mut id);
        output.spirv.hash(&mut id);

        let mut atomic_res: Vec<_> = program
            .iter()
            .filter(|inst| {
                inst.base_name().is_some_and(|name| {
                    name.starts_with("buffer_atomic_")
                        || name.starts_with("global_atomic_")
                        || name.starts_with("image_atomic_")
                })
            })
            .filter_map(|inst| plan.inst_res.get(&inst.pc).map(|entry| entry.0))
            .collect();
        atomic_res.sort_unstable();
        atomic_res.dedup();
        let lod_feed_at = spec.lod_stats.then(|| translate::lod_feed_offset(&plan));
        let agnostic = translate::class_agnostic_images(program, &plan).into();
        Ok(Arc::new(PreparedShader {
            device,
            key: id.finish(),
            plan,
            spec,
            out: output,
            atomic_res: atomic_res.into(),
            lod_feed_at,
            agnostic,
            fmt: Arc::new(formats),
        }))
    }
}

fn named(name: &'static str) -> Refusal {
    Refusal {
        name,
        detail: String::new(),
    }
}
