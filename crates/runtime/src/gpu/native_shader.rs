//! Native shader preparation for the immutable device profile and K's
//! linked stage inputs. The record is built before issue or store lookup.

use crate::gpu::native_frame::resource::{DeviceProfile, PreparedShader, ShaderPreparation};
use crate::gpu::spirv_code;
use rdna::analysis::{Plan, ScalarLoad};
use rdna::native_lowering::{self, CommandInputs, ImageAccessGuard, Refusal};
use rdna::translate::{self, BindingKind, Spec, Stage};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub(crate) struct NativeShaderPreparation;

/// An executable and the proof required to switch to its smaller binding plan.
pub(crate) struct PreparedConditionalShader {
    pub code: Arc<[rdna::Inst]>,
    pub shader: Arc<PreparedShader>,
    pub guard: ImageAccessGuard,
}

/// Adapts a dispatch's register snapshot and ordered resource evidence.
/// An unresolved load, stale version or unproved view returns None. The
/// callbacks must keep any successful proof pinned through issue.
pub(crate) struct DispatchInputEvidence<'a> {
    pub user: &'a [u32],
    pub plan: &'a Plan,
    pub scalar: &'a dyn Fn(&ScalarLoad, u32) -> Option<u32>,
    pub image: &'a dyn Fn(u32, usize, u32) -> Option<u32>,
}

impl CommandInputs for DispatchInputEvidence<'_> {
    fn user_word(&self, word: u16) -> Option<u32> {
        self.user.get(usize::from(word)).copied()
    }

    fn scalar_word(&self, load: usize, word: u32) -> Option<u32> {
        let load = self.plan.loads.get(load)?;
        (word < load.dwords)
            .then(|| (self.scalar)(load, word))
            .flatten()
    }

    fn uniform_image_load(&self, pc: u32, resource: usize, component: u32) -> Option<u32> {
        if self.plan.inst_res.get(&pc) != Some(&(resource, None)) {
            return None;
        }
        (self.image)(pc, resource, component)
    }
}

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
    /// Prepare a command-specific form off the frame thread.
    pub(crate) fn prepare_for_command(
        profile: &DeviceProfile,
        program: &[rdna::Inst],
        plan: &Plan,
        spec: &Spec,
        inputs: &impl native_lowering::CommandInputs,
    ) -> Result<Option<Arc<PreparedShader>>, Refusal> {
        Self::prepare_conditional(profile, program, plan, spec, inputs)
            .map(|variant| variant.map(|variant| variant.shader))
    }

    pub(crate) fn prepare_conditional(
        profile: &DeviceProfile,
        program: &[rdna::Inst],
        plan: &Plan,
        spec: &Spec,
        inputs: &(impl CommandInputs + ?Sized),
    ) -> Result<Option<PreparedConditionalShader>, Refusal> {
        let Some(variant) = native_lowering::prove_image_accesses(program, plan, spec, inputs)
        else {
            return Ok(None);
        };
        let shader =
            Self::prepare_decoded(profile, &variant.code, Arc::new(variant.plan), variant.spec)?;
        Ok(Some(PreparedConditionalShader {
            code: variant.code.into(),
            shader,
            guard: variant.guard,
        }))
    }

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
        Self::prepare_variant(profile, program, plan, spec, &[]).map(|(shader, _)| shader)
    }

    /// I supplies the exact selected pairs. The returned layout describes
    /// the immutable metadata buffer the resolver must fill and pin.
    pub(crate) fn prepare_selected_feedback(
        profile: &DeviceProfile,
        program: &[rdna::Inst],
        plan: Arc<Plan>,
        spec: Spec,
        pairs: &[(usize, usize)],
    ) -> Result<(Arc<PreparedShader>, translate::lodfeed::SelectedLayout), Refusal> {
        let (shader, layout) = Self::prepare_variant(profile, program, plan, spec, pairs)?;
        Ok((
            shader,
            layout.ok_or_else(|| named(translate::lodfeed::name::TSHARP_GPU_RESOLVED))?,
        ))
    }

    fn prepare_variant(
        profile: &DeviceProfile,
        program: &[rdna::Inst],
        plan: Arc<Plan>,
        spec: Spec,
        selected_pairs: &[(usize, usize)],
    ) -> Result<
        (
            Arc<PreparedShader>,
            Option<translate::lodfeed::SelectedLayout>,
        ),
        Refusal,
    > {
        let device = profile.identity().map_err(named)?;
        let route = profile.modes.lowering_profile(&profile.offer, spec.stage);
        let stage = spec.stage;
        let native_lowering::Lowered {
            spec,
            mut output,
            formats,
            selected_lod,
        } = native_lowering::lower_with_feedback(program, &plan, spec, route, selected_pairs)
            .map_err(|mut refusal| {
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
        let shader = Arc::new(PreparedShader {
            device,
            key: id.finish(),
            plan,
            spec,
            out: output,
            atomic_res: atomic_res.into(),
            lod_feed_at,
            agnostic,
            fmt: Arc::new(formats),
        });
        Ok((shader, selected_lod))
    }
}

fn named(name: &'static str) -> Refusal {
    Refusal {
        name,
        detail: String::new(),
    }
}
