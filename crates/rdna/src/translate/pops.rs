//! Native GFX10.3 POPS admission. The packed guest inputs have no general Vulkan equivalent.
//!
//! AMD RDNA 2 ISA §3.12.2 and §5.2 define delivery, HWREG25 and source 239.
//! Mesa's POPS hardware notes and ACO's pops_await_overlapped_waves document the GFX10.3
//! fields and the volatile wait. ACO lower_to_hw_instr emits the poll and ordered release.
//! LLVM b65d79f: IntrinsicsAMDGPU.td marks the poll volatile. SOPInstructions.td
//! selects S_MOV_B32_sideeffects from SRC_POPS_EXITING_WAVE_ID for a separate read.
//! https://docs.mesa3d.org/drivers/amd/hw/pops.html

use super::EmissionHook;
#[cfg(test)]
use super::what_if::wave_checks;
use super::{ok, ps_collision_sgprs, Spec, Stage, R, T};
use crate::seal::{Evaluation, EvaluationPolicy, Input, Off, On, WitnessBatch};
use crate::{bits, Enc, Ext, Inst, OP_NULL, OP_POPS_EXITING_WAVE_ID, OP_SCC, OP_VCC_LO};
use std::collections::VecDeque;

mod decisions;
pub mod seal_domain;
use decisions::*;

pub const COLLISION_STATE: &str = "pops_collision_state_unmodeled";
pub const WAIT_SEQUENCE: &str = "pops_wait_sequence_unmatched";
pub const MEMORY_UNOFFERED: &str = "pops_memory_visibility_unoffered";
pub const INPUT_UNAVAILABLE: &str = "pops_collision_input_unavailable";
pub const EXITING_OUTSIDE_PIXEL: &str = "pops_exiting_wave_id_outside_pixel_stage";

/// PA_SC_SHADER_CONTROL.LOAD_COLLISION_WAVEID. Quad delivery is independent.
pub const WAVE_DELIVERY: u32 = 1 << 2;

pub fn refusal(error: &str) -> Option<&'static str> {
    let first = error.split(|c: char| c == ':' || c.is_whitespace()).next()?;
    [
        COLLISION_STATE,
        WAIT_SEQUENCE,
        INPUT_UNAVAILABLE,
        MEMORY_UNOFFERED,
        EXITING_OUTSIDE_PIXEL,
        "message_ordered_ps_done",
    ]
    .into_iter()
    .find(|&name| first == name)
}

pub fn check_delivery(required: u32, pa_sc_shader_control: u32) -> Result<(), &'static str> {
    admit_pops_delivery(&mut crate::seal::Evaluation::off(), required, pa_sc_shader_control)
}

#[inline]
pub fn check_delivery_evaluated<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, required: u32, control: u32,
) -> Result<(), &'static str> {
    admit_pops_delivery(evaluation, required, control)
}

pub fn admit_pops_delivery<P: crate::seal::EvaluationPolicy>(
    evaluation: &mut crate::seal::Evaluation<'_, P>, required: u32, control: u32,
) -> Result<(), &'static str> {
    let result = check_delivery_with::<P, false>(evaluation, required, control, &mut |_| {});
    crate::consume_decision!(P, evaluation, "draw.program.pixel_interlock_delivery.consume", result)
}

#[inline]
fn check_delivery_with<P: crate::seal::EvaluationPolicy, const REPLAY: bool>(
    evaluation: &mut crate::seal::Evaluation<'_, P>, required: u32, control: u32, visit: &mut impl FnMut(Visit),
) -> Result<(), &'static str> {
    if required & !control == 0 {
        if REPLAY {
            visit(Visit { site: DELIVERY, operand: Some(u64::from(control)), verdict: Verdict::Native(NativePredicate::decided(DELIVERY, true)) });
        }
        crate::decide!(P, evaluation, "draw.program.pixel_interlock_delivery.delivered", Ok(()))
    } else {
        if REPLAY {
            visit(Visit { site: DELIVERY, operand: Some(u64::from(control)), verdict: Verdict::Native(NativePredicate::decided(DELIVERY, false)) });
        }
        crate::decide!(P, evaluation, "draw.program.pixel_interlock_delivery.unavailable", Err(INPUT_UNAVAILABLE))
    }
}

pub(crate) fn observe_delivery(required: u32, control: Option<u32>, mut visit: impl FnMut(Visit)) {
    if required == 0 {
        return;
    }
    if let Some(word) = control {
        let _ = check_delivery_with::<_, true>(&mut crate::seal::Evaluation::off(), required, word, &mut visit);
    }
    if required != WAVE_DELIVERY {
        // Native POPS preparation can only require WAVE_DELIVERY. For an
        // independent multi-bit caller, check_delivery's exact mask rule covers
        // all words: the required bits must all be set, other bits are free.
        visit(Visit { site: DELIVERY, operand: None, verdict: Verdict::Masked(Masked {
            fields: "PA_SC_SHADER_CONTROL with the requested producer bits held",
            variable: u32::MAX, mask: required, expected: required,
        }) });
        return;
    }
    // prepare/delivery_mask only return zero or WAVE_DELIVERY. Holding all
    // other bits at zero represents both equivalence classes of this test.
    let mut domain = Projection { fields: "PA_SC_SHADER_CONTROL.LOAD_COLLISION_WAVEID", encodings: 2, applicable_bits: 0, pass_bits: 0 };
    for bit in 0..2 {
        let _ = check_delivery_with::<_, true>(&mut crate::seal::Evaluation::off(), required, u32::from(bit) << 2, &mut |row| {
            domain.observe(bit, row.verdict.exact_result());
        });
    }
    visit(Visit { site: DELIVERY, operand: None, verdict: Verdict::Projected(domain) });
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Region {
    start: usize,
    body: usize,
    release: usize,
    begin_pc: u32,
    end_pc: u32,
    /// UniformMemory and/or ImageMemory used by the admitted ordered section.
    memory: spirv::MemorySemantics,
}

use rspirv::spirv;

impl Region {
    pub(super) fn preserves_memory(self, code: &[Inst], plan: &super::Plan, spec: &Spec) -> bool {
        // A guest load satisfied through the CPU-populated SGPR data block would not
        // observe writes from older overlapping fragments. The native path must issue it
        // on the GPU at the original PC.
        code[self.body..self.release].iter().all(|i| {
            plan.inst_load
                .get(&i.pc)
                .is_none_or(|&slot| slot < 64 && spec.gpu_loads & (1u64 << slot) != 0)
        })
    }

    pub(super) fn uses_memory(self) -> bool {
        !self.memory.is_empty()
    }

    pub(super) fn body(self, code: &[Inst]) -> Vec<Inst> {
        code[..self.start].iter().chain(&code[self.body..]).copied().collect()
    }

    pub(super) fn is_release(self, pc: u32) -> bool {
        self.end_pc == pc
    }

    pub(super) fn removes(self, index: usize) -> bool {
        (self.start..self.body).contains(&index)
    }
}

pub(super) fn is_boundary<H: EmissionHook>(tr: &T<'_, H>, pc: u32) -> bool {
    tr.pops_region.is_some_and(|r| pc == r.begin_pc || pc == r.end_pc)
}

pub(super) fn is_release<H: EmissionHook>(tr: &T<'_, H>, pc: u32) -> bool {
    tr.pops_region.is_some_and(|r| r.is_release(pc))
}

pub(super) fn boundary<H: EmissionHook>(tr: &mut T<'_, H>, pc: u32) -> R<()> {
    let Some(region) = tr.pops_region else { return Ok(()) };
    // Vulkan, Fragment Operations: interlock "imposes additional ordering constraints on
    // operations performed within them". Scope and ordering are supplied by the interlock
    // execution mode. Availability and visibility are supplied inside the boundaries.
    if pc == region.begin_pc {
        ok(tr.b.begin_invocation_interlock_ext())?;
        if !region.memory.is_empty() {
            memory_barrier(
                tr,
                region.memory | spirv::MemorySemantics::ACQUIRE | spirv::MemorySemantics::MAKE_VISIBLE,
            )?;
        }
    }
    if pc == region.end_pc {
        if !region.memory.is_empty() {
            memory_barrier(
                tr,
                region.memory | spirv::MemorySemantics::RELEASE | spirv::MemorySemantics::MAKE_AVAILABLE,
            )?;
        }
        ok(tr.b.end_invocation_interlock_ext())?;
    }
    Ok(())
}

/// Flag the accesses subject to the emitted barriers. Vulkan's memory model §Private
/// vs. Non-Private and SPIR-V OpMemoryBarrier require the NonPrivate operands for
/// shader-based ordering. UniformMemory includes physical storage buffer addresses
/// (SPV_KHR_physical_storage_buffer). Keep physical loads' existing Aligned operands.
pub(super) fn mark_ordered_accesses<const REPLAY: bool>(
    module: &mut rspirv::dr::Module,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>,
) -> R<()> {
    mark_ordered_evaluated(&mut Evaluation::<Off>::off(), module, observer)
}

fn mark_ordered_evaluated<P: EvaluationPolicy, const REPLAY: bool>(
    evaluation: &mut Evaluation<'_, P>, module: &mut rspirv::dr::Module,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>,
) -> R<()> {
    let result = mark_ordered(&mut OneEvaluation(evaluation), module, observer);
    consume_interlock(evaluation, result)
}

#[inline(always)]
fn consume_interlock<P: EvaluationPolicy, T>(evaluation: &mut Evaluation<'_, P>, adopted: T) -> T {
    crate::consume_decision!(P, evaluation, "pops.interlock.consume", adopted)
}

/// Apply the same ordered-access pass used by native translation to a supplied module.
pub fn mark_ordered_module<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, module: &mut rspirv::dr::Module,
) -> R<()> {
    mark_ordered_evaluated(evaluation, module, &mut Observer::<false, _>(|_| {}))
}

fn mark_ordered<const REPLAY: bool>(
    trace: &mut impl PopsTrace, module: &mut rspirv::dr::Module,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>,
) -> R<()> {
    use rspirv::dr::Operand;
    use spirv::{ImageOperands, MemoryAccess, Op, StorageClass};

    let shared_types: crate::HashSet<_> = module
        .types_global_values
        .iter()
        .filter_map(|i| {
            if i.class.opcode == Op::TypePointer
                && matches!(
                    i.operands.first(),
                    Some(Operand::StorageClass(
                        StorageClass::StorageBuffer
                            | StorageClass::PhysicalStorageBuffer
                            | StorageClass::Uniform
                            | StorageClass::Image
                    ))
                )
            {
                i.result_id
            } else {
                None
            }
        })
        .collect();
    let shared_pointers: crate::HashSet<_> = module
        .all_inst_iter()
        .filter_map(|i| i.result_type.filter(|t| shared_types.contains(t)).and(i.result_id))
        .collect();

    let mut phase = 0u8;
    for ins in module.all_inst_iter_mut() {
        match ins.class.opcode {
            op @ (Op::BeginInvocationInterlockEXT | Op::EndInvocationInterlockEXT) => {
                let expected = u8::from(op == Op::EndInvocationInterlockEXT);
                let operand = (u64::from(phase) << 16) | op as u64;
                let ordered = trace.check(INTERLOCK_ORDER, operand, |evaluation| interlock_order(evaluation, phase, expected));
                if REPLAY {
                    observer.survey(INTERLOCK_ORDER, operand, ordered.is_ok());
                }
                ordered?;
                phase += 1;
            }
            _ if phase != 1 => {}
            Op::Load | Op::Store if matches!(ins.operands.first(), Some(Operand::IdRef(p)) if shared_pointers.contains(p)) =>
            {
                let at = if ins.class.opcode == Op::Load { 1 } else { 2 };
                if let Some(Operand::MemoryAccess(flags)) = ins.operands.get_mut(at) {
                    *flags |= MemoryAccess::NON_PRIVATE_POINTER;
                } else {
                    ins.operands
                        .push(Operand::MemoryAccess(MemoryAccess::NON_PRIVATE_POINTER));
                }
            }
            Op::ImageRead
            | Op::ImageSparseRead
            | Op::ImageFetch
            | Op::ImageSparseFetch
            | Op::ImageSampleImplicitLod
            | Op::ImageSampleExplicitLod => {
                non_private_texel(ins, 2);
            }
            Op::ImageWrite
            | Op::ImageGather
            | Op::ImageDrefGather
            | Op::ImageSampleDrefImplicitLod
            | Op::ImageSampleDrefExplicitLod => {
                non_private_texel(ins, 3);
            }
            // Atomics are non-private by definition. The image reference, pointer and
            // memory scope stay those selected by the existing memory emitter.
            _ => {}
        }
    }
    let complete = trace.check(INTERLOCK_COMPLETE, u64::from(phase), |evaluation| interlock_complete(evaluation, phase));
    if REPLAY {
        observer.survey(INTERLOCK_COMPLETE, u64::from(phase), complete.is_ok());
    }
    return complete;

    fn non_private_texel(ins: &mut rspirv::dr::Instruction, at: usize) {
        if let Some(Operand::ImageOperands(flags)) = ins.operands.get_mut(at) {
            *flags |= ImageOperands::NON_PRIVATE_TEXEL;
        } else {
            ins.operands
                .push(Operand::ImageOperands(ImageOperands::NON_PRIVATE_TEXEL));
        }
    }
}

fn memory_barrier<H: EmissionHook>(tr: &mut T<'_, H>, semantics: spirv::MemorySemantics) -> R<()> {
    let scope = tr.u(spirv::Scope::Device as u32);
    let semantics = tr.u(semantics.bits());
    ok(tr.b.memory_barrier(scope, semantics))
}

pub(super) fn is_packer(i: &Inst) -> bool {
    i.enc == Enc::Sopk && matches!(i.op, 0x12 | 0x13 | 0x15) && i.simm16() & 63 == 25
}

fn is_done(i: &Inst) -> bool {
    i.enc == Enc::Sopp && (i.op == 30 || (i.op == 16 && i.simm16() == 7))
}

pub(super) fn scalar_slots(i: &Inst) -> [u16; 3] {
    match i.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => match i.ext {
            Ext::Sdwa(w) => [
                if bits(w, 23, 1) != 0 {
                    bits(w, 0, 8) as u16
                } else {
                    OP_NULL
                },
                if bits(w, 31, 1) != 0 {
                    bits(i.w0, 9, 8) as u16
                } else {
                    OP_NULL
                },
                OP_NULL,
            ],
            Ext::None => [i.src(0), OP_NULL, OP_NULL],
            _ => [OP_NULL; 3],
        },
        _ => [i.src(0), i.src(1), i.src(2)],
    }
}

/// Cheap operand-239 prefilter. Consult instruction signatures only when the encoding can
/// contain it. This never treats a literal word, a VGPR number, or an unused slot as a read.
fn reads_exit(i: &Inst) -> bool {
    reads_exit_with(i, &mut crate::vgprs::valu_source_widths)
}

fn reads_exit_with(i: &Inst, source_widths: &mut impl FnMut(&Inst) -> Option<[u16; 3]>) -> bool {
    use Enc::*;
    let exit = OP_POPS_EXITING_WAVE_ID;
    match i.enc {
        Sop1 => i.ssrc0() == exit && !matches!(i.name(), Some("s_getpc_b64" | "s_cbranch_join" | "s_rfe_restore_b64")),
        Sop2 | Sopc => i.ssrc0() == exit || i.ssrc1() == exit,
        Mubuf | Mtbuf => i.buf_soffset() == exit,
        Vop1 | Vop2 | Vopc | Vop3 | Vop3p => {
            let slots = scalar_slots(i);
            slots.contains(&exit)
                && source_widths(i).map_or(true, |widths| {
                    slots
                        .into_iter()
                        .zip(widths)
                        .any(|(reg, width)| reg == exit && width != 0)
                })
        }
        _ => false,
    }
}

/// Run at native translation and, for stored ordered stages, at store load. A zero mask
/// means the draw has no POPS producer requirement. Neither path reads guest VRAM state.
pub fn delivery_mask(code: &[Inst], spec: &Spec) -> Result<u32, String> {
    delivery_mask_evaluated(&mut Evaluation::<Off>::off(), code, spec)
}

/// The returned requirement is adopted by the native shader or stored-stage caller.
#[inline]
pub fn delivery_mask_evaluated<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, code: &[Inst], spec: &Spec,
) -> Result<u32, String> {
    let prepared = prepare_with(code, spec, &mut Proofs::<false, _>(|_| {}), &mut OneEvaluation(evaluation));
    adopt_preparation(evaluation, prepared, |result| result)
}

#[inline]
fn adopt_preparation<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>, prepared: R<Option<Region>>,
    adopt: impl FnOnce(Result<u32, String>) -> T,
) -> T {
    let requirement = prepared.map(|region| if region.is_some() { WAVE_DELIVERY } else { 0 });
    let adopted = adopt(requirement);
    consume_prepare(evaluation, adopted)
}

#[inline(always)]
fn consume_prepare<P: EvaluationPolicy, T>(evaluation: &mut Evaluation<'_, P>, adopted: T) -> T {
    crate::consume_decision!(P, evaluation, "pops.prepare.consume", adopted)
}

use super::what_if::pops_checks::{INTERLOCK_COMPLETE, INTERLOCK_ORDER, Observer};
use super::what_if::{Masked, Projection, Site, Verdict, Visit};

const BOOL: &str = "AMD RDNA2 ISA §5.8, ORDERED_PS_DONE and POPS receive state";
const MASK: &str = "AMD RDNA2 ISA §§3.12.2, 5.2 and 5.8, collision SGPRs, exiting-wave operand and POPS_PACKER";
const WAIT: &str = "AMD RDNA2 ISA §§3.12.2, 5.8 and 12.5, collision delivery, POPS_PACKER and ordered completion; Vulkan VK_EXT_fragment_shader_interlock";
const CONTROL: &str = "AMD RDNA2 ISA §§12.5 and 13.1.5, SOPP branch targets and ordered end; Vulkan Fragment Operations, Fragment Shader Interlock";

const fn site(id: &'static str, refusal: &'static str, source: &'static str, stand_in: &'static str) -> Site {
    Site { id, refusal, source, stand_in }
}

const DELIVERY: &Site = &site("site.f41b53c0c61c.1", INPUT_UNAVAILABLE, "Mesa gfx103 PA_SC_SHADER_CONTROL.LOAD_COLLISION_WAVEID; AMD RDNA2 ISA §3.12.2", "V");
const COLLISION_RANGE: &Site = &site("site.c46f020341c4.1", INPUT_UNAVAILABLE, MASK, "V");

const BAD_MESSAGE: &Site = &site("site.46a0c18a00c5.1", "message_ordered_ps_done", BOOL, "V");
const OUTSIDE_PIXEL: &Site = &site("site.ebc27aae534d.1", EXITING_OUTSIDE_PIXEL, MASK, "V");
const NON_FRAGMENT: &Site = &site("site.f8a4d4d749ce.1", COLLISION_STATE, MASK, "V");
const NO_PROTOCOL: &Site = &site("site.f8a4d4d749ce.2", COLLISION_STATE, WAIT, "P");
const NO_START: &Site = &site("site.2e72e34d19f5.1", WAIT_SEQUENCE, WAIT, "P");
const WAIT_SHAPE: &Site = &site("site.64734d1ddd40.1", WAIT_SEQUENCE, WAIT, "P");
const NO_WAVE_SLOT: &Site = &site("site.c46f020341c4.2", INPUT_UNAVAILABLE, MASK, "P");
const NO_INTERLOCK: &Site = &site("site.2e72e34d19f5.2", WAIT_SEQUENCE, WAIT, "P");
const NO_RELEASE: &Site = &site("site.dff5c70049dc.1", WAIT_SEQUENCE, BOOL, "P");
const RELEASE_SHAPE: &Site = &site("site.2e72e34d19f5.3", WAIT_SEQUENCE, BOOL, "P");
const RELEASE_IMMEDIATE: &Site = &site("site.2e72e34d19f5.4", WAIT_SEQUENCE, BOOL, "V");
const STRAY_POP: &Site = &site("site.f8a4d4d749ce.3", COLLISION_STATE, MASK, "P");

const INITIALIZED_WAVE: &Site = &site("site.73e7642ff5c5.1", WAIT_SEQUENCE, MASK, "P");
const VALID_USE: &Site = &site("site.6be303bbd1c4.1", COLLISION_STATE, MASK, "P");
const LIVE_READ: &Site = &site("site.52485a408e39.1", "pops_collision_or_wait_register_read", MASK, "P");
const READ_SUCCESSOR: &Site = &site("site.e1196cd6ae2c.1", "pops_unknown_control_flow", CONTROL, "P");

const DIRECT_FLOW: &Site = &site("site.785eb2f9315a.1", WAIT_SEQUENCE, CONTROL, "P");
const SUCCESSORS: &Site = &site("site.45d5046d41f6.1", WAIT_SEQUENCE, CONTROL, "P");
const FORWARD_FLOW: &Site = &site("site.785eb2f9315a.2", WAIT_SEQUENCE, CONTROL, "P");
const START_PHASE: &Site = &site("site.785eb2f9315a.3", WAIT_SEQUENCE, CONTROL, "P");
const VM_OR_TRAP: &Site = &site("site.785eb2f9315a.4", WAIT_SEQUENCE, "AMD RDNA2 ISA Table 106 EXP.VM and §12.5 S_TRAP; Mesa gfx103 SPI_SHADER_PGM_RSRC2_PS.TRAP_PRESENT", "V");
const RELEASE_PHASE: &Site = &site("site.785eb2f9315a.5", WAIT_SEQUENCE, WAIT, "P");
const NO_CROSS_LANE: &Site = &site("site.785eb2f9315a.6", WAIT_SEQUENCE, "AMD RDNA2 ISA §§12.8, 12.12, 12.13 and 13.3.9–13.3.10; Vulkan Fragment Operations, Fragment Shader Interlock", "P");
const END_PHASE: &Site = &site("site.785eb2f9315a.7", WAIT_SEQUENCE, CONTROL, "P");
const NEXT_EDGE: &Site = &site("site.785eb2f9315a.8", WAIT_SEQUENCE, CONTROL, "P");
const JOIN_PHASE: &Site = &site("site.785eb2f9315a.9", WAIT_SEQUENCE, CONTROL, "P");
const COMPLETED: &Site = &site("site.785eb2f9315a.10", WAIT_SEQUENCE, CONTROL, "P");

struct Proofs<const REPLAY: bool, F>(F);

trait PopsTrace {
    type Policy: EvaluationPolicy;

    fn check<T>(
        &mut self, site: &'static Site, operand: u64,
        decide: impl FnOnce(&mut Evaluation<'_, Self::Policy>) -> T,
    ) -> T;

    #[inline(always)]
    fn varied<T>(&mut self, site: &'static Site, operand: u64, _: impl FnOnce() -> &'static str,
        decide: impl FnOnce(&mut Evaluation<'_, Self::Policy>) -> T,
    ) -> T {
        self.check(site, operand, decide)
    }
}

struct OneEvaluation<'e, 'batch, P: EvaluationPolicy>(&'e mut Evaluation<'batch, P>);

impl<P: EvaluationPolicy> PopsTrace for OneEvaluation<'_, '_, P> {
    type Policy = P;

    #[inline(always)]
    fn check<T>(
        &mut self, _: &'static Site, _: u64,
        decide: impl FnOnce(&mut Evaluation<'_, P>) -> T,
    ) -> T {
        decide(self.0)
    }
}

struct ReplayTrace<'a, F> {
    batch: &'a mut WitnessBatch,
    input: F,
}

impl<F: FnMut(&'static Site, u64, &'static str) -> Input> PopsTrace for ReplayTrace<'_, F> {
    type Policy = On;

    fn check<T>(
        &mut self, site: &'static Site, operand: u64,
        decide: impl FnOnce(&mut Evaluation<'_, On>) -> T,
    ) -> T {
        self.varied(site, operand, || "premise", decide)
    }

    fn varied<T>(&mut self, site: &'static Site, operand: u64, class: impl FnOnce() -> &'static str,
        decide: impl FnOnce(&mut Evaluation<'_, On>) -> T,
    ) -> T {
        let mut evaluation = Evaluation::<On>::begin(self.batch, || (self.input)(site, operand, class()));
        let result = decide(&mut evaluation);
        match site {
            INTERLOCK_ORDER | INTERLOCK_COMPLETE => consume_interlock(&mut evaluation, result),
            _ => consume_prepare(&mut evaluation, result),
        }
    }
}

pub fn mark_ordered_traced(
    module: &mut rspirv::dr::Module, batch: &mut WitnessBatch,
    input: impl FnMut(&'static Site, u64, &'static str) -> Input,
) -> R<()> {
    mark_ordered(&mut ReplayTrace { batch, input }, module, &mut Observer::<false, _>(|_| {}))
}

impl<const REPLAY: bool, F: FnMut(Visit)> Proofs<REPLAY, F> {
    #[inline]
    fn project(&mut self, site: &'static Site, pc: Option<u32>, domain: Projection) {
        if REPLAY {
            (self.0)(Visit { site, operand: pc.map(u64::from), verdict: Verdict::Projected(domain) });
        }
    }

    #[inline(always)]
    fn adopt<T>(&mut self, site: &'static Site, pc: Option<u32>, result: R<T>) -> R<T> {
        if REPLAY {
            (self.0)(Visit { site, operand: pc.map(u64::from), verdict: Verdict::Exact(result.is_ok()) });
        }
        result
    }
}

// S_SENDMSG with exact immediate 7 is the admitted legacy alias. Other
// encodings with the same message low nibble remain the native refusal.
fn bad_message(i: &Inst) -> bool {
    i.enc == Enc::Sopp && i.simm16() & 15 == 7 && (i.op == 17 || i.op == 16 && i.simm16() != 7)
}

pub(super) fn prepare(code: &[Inst], spec: &Spec) -> R<Option<Region>> {
    prepare_with(code, spec, &mut Proofs::<false, _>(|_| {}), &mut OneEvaluation(&mut Evaluation::<Off>::off()))
}

/// Visit message and operand checks for each decoded instruction. These can
/// report siblings even if an earlier instruction prevents a POPS region.
pub(super) fn instruction_checks(code: &[Inst], fragment: bool, mut visit: impl FnMut(Visit)) {
    for i in code {
        if i.enc == Enc::Sopp && matches!(i.op, 16 | 17) {
            visit(Visit::exact(BAD_MESSAGE, i.pc, Some(!bad_message(i)), "-"));
        }
        if reads_exit(i) {
            visit(Visit::exact(OUTSIDE_PIXEL, i.pc, Some(fragment), "-"));
        }
    }
}

pub(super) fn observe_prepare(code: &[Inst], spec: &Spec, mut visit: impl FnMut(Visit)) -> Option<u32> {
    observe_prepare_evaluated(&mut Evaluation::<Off>::off(), code, spec, &mut visit, Result::ok)
}

/// Run the native POPS preparation once for the replay stage specialization.
/// The replay caller adopts its producer requirement before publishing the seal.
pub fn observe_prepare_evaluated<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>, code: &[Inst], spec: &Spec,
    mut visit: impl FnMut(Visit), adopt: impl FnOnce(Result<u32, String>) -> T,
) -> T {
    let prepared = observe_preparation(&mut OneEvaluation(evaluation), code, spec, &mut visit);
    adopt_preparation(evaluation, prepared, adopt)
}

pub(super) fn prepare_traced(
    code: &[Inst], spec: &Spec, batch: &mut WitnessBatch,
    input: impl FnMut(&'static Site, u64, &'static str) -> Input,
) -> R<Option<Region>> {
    prepare_with(code, spec, &mut Proofs::<false, _>(|_| {}), &mut ReplayTrace { batch, input })
}

/// Fixture consumer of the native POPS producer requirement.
pub fn delivery_mask_traced(
    code: &[Inst], spec: &Spec, batch: &mut WitnessBatch,
    input: impl FnMut(&'static Site, u64, &'static str) -> Input,
) -> Result<u32, String> {
    prepare_traced(code, spec, batch, input)
        .map(|region| if region.is_some() { WAVE_DELIVERY } else { 0 })
}

fn observe_preparation(
    trace: &mut impl PopsTrace, code: &[Inst], spec: &Spec, mut visit: impl FnMut(Visit),
) -> R<Option<Region>> {
    let mut proofs = Proofs::<true, _>(|row: Visit| {
        // The command observer already records these independent predicates.
        if row.site != BAD_MESSAGE && row.site != OUTSIDE_PIXEL {
            visit(row);
        }
    });
    let prepared = prepare_with(code, spec, &mut proofs, trace);
    wave_checks::pops_alu(code, spec.stage, prepared.as_ref().ok().copied(), &mut visit);
    prepared
}

fn prepare_with<const REPLAY: bool>(
    code: &[Inst], spec: &Spec, proofs: &mut Proofs<REPLAY, impl FnMut(Visit)>,
    trace: &mut impl PopsTrace,
) -> R<Option<Region>> {
    let (wave, quad) = ps_collision_sgprs(spec);
    let mut uses_special = false;
    let mut has_packer_write = false;
    let mut has_poll = false;
    for i in code {
        proofs.adopt(BAD_MESSAGE, Some(i.pc), trace.varied(BAD_MESSAGE, u64::from(i.pc),
            || seal_domain::message_class(i), |evaluation| message(evaluation, i)))?;
        let poll = reads_exit(i);
        proofs.adopt(OUTSIDE_PIXEL, Some(i.pc), trace.varied(OUTSIDE_PIXEL, u64::from(i.pc),
            || seal_domain::exit_class(spec.stage, poll), |evaluation| exit_operand(evaluation, poll, spec.stage)))?;
        has_poll |= poll;
        has_packer_write |= is_packer(i) && i.name() == Some("s_setreg_b32");
        uses_special |= poll || is_packer(i) || is_done(i);
    }
    if !uses_special && wave.is_none() && quad.is_none() {
        return Ok(None);
    }
    trace.varied(COLLISION_RANGE, 0, || "packed-collision-inputs",
        |evaluation| require_collision_inputs(wave, quad, evaluation))?;
    let raw = collision_input(wave) | collision_input(quad);
    if !uses_special {
        check_reads(code, raw, None, proofs, trace)?;
        return Ok(None);
    }
    // A standalone read/register/message is not an attempt at the guarded inter-wave protocol.
    if REPLAY {
        let mut domain = Projection { fields: "native stage index=0:vertex,1:fragment,2:compute, with POPS special use", encodings: 3, applicable_bits: 0, pass_bits: 0 };
        for (index, stage) in [Stage::Vertex, Stage::Fragment, Stage::Compute].into_iter().enumerate() {
            domain.observe(index as u8, Some(protocol_stage(&mut Evaluation::<Off>::off(), stage).is_ok()));
        }
        proofs.project(NON_FRAGMENT, None, domain);
    }
    proofs.adopt(NON_FRAGMENT, None, trace.varied(NON_FRAGMENT, 0, || seal_domain::stage_class(spec.stage),
        |evaluation| protocol_stage(evaluation, spec.stage)))?;
    let wave_slot = u32::from(spec.user_base) + u32::from(spec.user_sgprs) + 1;
    let is_guard = |i: &Inst| overlap_guard(i, wave_slot).is_some();
    proofs.adopt(NO_PROTOCOL, None, trace.check(NO_PROTOCOL, 0, |evaluation| protocol(evaluation, code, has_packer_write, has_poll, is_guard)))?;
    let start = proofs.adopt(NO_START, None, trace.check(NO_START, 0, |evaluation| protocol_start(evaluation, code, is_guard)))?;
    let mut bad_state = false;
    let matched = match_wait(code, start, wave_slot as u16, &mut bad_state);
    let (body, scratch) = proofs.adopt(WAIT_SHAPE, Some(code[start].pc), trace.check(WAIT_SHAPE, u64::from(code[start].pc), |evaluation| wait_shape(evaluation, matched, bad_state)))?;
    proofs.adopt(NO_WAVE_SLOT, None, trace.check(NO_WAVE_SLOT, 0, |evaluation| wave_slot_present(evaluation, wave)))?;
    proofs.adopt(NO_INTERLOCK, None, trace.check(NO_INTERLOCK, 0, |evaluation| interlock_offer(evaluation, spec)))?;
    let mut releases = code.iter().enumerate().filter(|(_, i)| is_done(i));
    let release = proofs.adopt(NO_RELEASE, None, trace.check(NO_RELEASE, 0, |evaluation| release_present(evaluation, &mut releases)))?;
    proofs.adopt(RELEASE_SHAPE, Some(code[release].pc), trace.check(RELEASE_SHAPE, u64::from(code[release].pc), |evaluation| release_shape(evaluation, code, release, body, &mut releases)))?;
    proofs.adopt(RELEASE_IMMEDIATE, Some(code[release].pc), trace.varied(RELEASE_IMMEDIATE, u64::from(code[release].pc),
        || seal_domain::release_class(&code[release]), |evaluation| release_immediate(evaluation, &code[release])))?;
    for (at, i) in code.iter().enumerate() {
        if (start..body).contains(&at) || at == release {
            continue;
        }
        proofs.adopt(STRAY_POP, Some(i.pc), trace.check(STRAY_POP, u64::from(i.pc), |evaluation| stray_instruction(evaluation, i)))?;
    }
    let mut region = Region {
        start,
        body,
        release,
        begin_pc: code[body].pc,
        end_pc: code[release].pc,
        memory: spirv::MemorySemantics::empty(),
    };
    region.memory = prove_boundaries(code, region, spec, proofs, trace)?;
    check_reads(code, raw, Some((region, scratch)), proofs, trace)?;
    Ok(Some(region))
}

#[inline]
fn collision_input(reg: Option<u32>) -> u128 {
    reg.filter(|&r| r < u32::from(OP_VCC_LO)).map_or(0, |r| 1u128 << r)
}

#[inline]
fn require_collision_inputs<P: EvaluationPolicy>(
    wave: Option<u32>, quad: Option<u32>, evaluation: &mut Evaluation<'_, P>,
) -> R<()> {
    if wave.is_some_and(|r| r >= u32::from(OP_VCC_LO)) || quad.is_some_and(|r| r >= u32::from(OP_VCC_LO)) {
        // Native pixel specs start at s0 and clamp the user count to 32.
        // The RDNA2 ISA §3.12.2 packing ends no later than s34. Only direct
        // callers constructing specs outside the pixel domain can fail here.
        Err(INPUT_UNAVAILABLE.into())
    } else {
        crate::decide!(P, evaluation, "pops.collision_range.pass", Ok(()))
    }
}

fn span(first: u16, width: u16) -> u128 {
    if first >= 128 {
        return 0;
    }
    ((1u128 << width) - 1) << first
}

const SCC: u128 = 1u128 << 127;
// The scoreboard tracks SCC separately from real SGPRs. The only tracked data registers
// are ordinary s0..s105, so bit 127 has no register interpretation here.
const SGPRS: u128 = (1u128 << OP_VCC_LO) - 1;

#[derive(Default)]
struct Access {
    reads: u128,
    kills: u128,
}

impl Access {
    fn read(&mut self, op: u16, width: u16) {
        self.reads |= if op == OP_SCC {
            SCC
        } else if width == 2 && op & 1 != 0 {
            span(op - 1, 3) & SGPRS
        } else {
            span(op, width) & SGPRS
        };
    }

    fn write(&mut self, op: u16, width: u16) {
        if width != 2 || op & 1 == 0 {
            self.kills |= span(op, width) & SGPRS;
        }
    }
}

/// SGPR reads and *definite* complete definitions. A compare/readlane carried out under
/// EXEC is not a definite overwrite. Unknown source shapes keep the incoming value live.
fn access(i: &Inst) -> Access {
    access_with(i, &mut crate::vgprs::valu_source_widths)
}

fn access_with(i: &Inst, source_widths: &mut impl FnMut(&Inst) -> Option<[u16; 3]>) -> Access {
    use Enc::*;
    let mut a = Access::default();
    let name = i.base_name().unwrap_or("");
    let pair = name.ends_with("64");
    let w = if pair { 2 } else { 1 };
    match i.enc {
        Sop1 => {
            if name.starts_with("s_movrel") {
                // M0-relative scalar source can select any ordinary SGPR. Relative destinations
                // leave their old value live and the explicit source is still read.
                if !name.starts_with("s_movreld") {
                    a.reads |= SGPRS;
                }
                a.read(i.ssrc0(), w);
            } else {
                if name != "s_getpc_b64" {
                    let src = if name.starts_with("s_bitset") { 1 } else { w };
                    a.read(i.ssrc0(), src);
                }
                if name.starts_with("s_bitset") || name.starts_with("s_cmov") {
                    a.read(i.sdst(), w);
                }
                if name.starts_with("s_cmov") {
                    a.reads |= SCC;
                } else if !matches!(name, "s_setpc_b64" | "s_rfe_b64" | "s_mov_fed_b32" | "") {
                    let dst = if name == "s_bitreplicate_b64_b32" {
                        2
                    } else if name.contains("_i32_") && !name.contains("exec") {
                        1
                    } else {
                        w
                    };
                    a.write(i.sdst(), dst);
                }
            }
        }
        Sop2 | Sopc => {
            // BFE/BFM and shifts have a narrow control operand even for a pair data operand.
            let narrow1 = name.contains("bfe")
                || name.contains("bfm")
                || name.contains("shl")
                || name.contains("shr")
                || name.starts_with("s_bitcmp");
            a.read(i.ssrc0(), if name.contains("bfm") { 1 } else { w });
            a.read(i.ssrc1(), if narrow1 { 1 } else { w });
            if i.enc == Sop2 {
                a.write(i.sdst(), w);
                if name.contains("cselect") || matches!(name, "s_addc_u32" | "s_subb_u32") {
                    a.reads |= SCC;
                }
            }
        }
        Sopk => match name {
            "s_movk_i32" | "s_getreg_b32" => a.write(i.sdst(), 1),
            "s_cmovk_i32" => {
                a.reads |= SCC;
                a.read(i.sdst(), 1);
            }
            "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" => a.read(i.sdst(), 1),
            "s_addk_i32" | "s_mulk_i32" | "s_setreg_b32" => a.read(i.sdst(), 1),
            name if name.starts_with("s_cmpk_") => a.read(i.sdst(), 1),
            _ => {}
        },
        Sopp => {
            if matches!(name, "s_cbranch_scc0" | "s_cbranch_scc1") {
                a.reads |= SCC;
            }
        }
        Smem => {
            if !matches!(
                name,
                "s_memtime"
                    | "s_memrealtime"
                    | "s_get_waveid_in_workgroup"
                    | "s_gl1_inv"
                    | "s_dcache_inv"
                    | "s_dcache_wb"
            ) {
                if !name.starts_with("s_scratch_") {
                    a.read(
                        i.smem_sbase(),
                        if name.starts_with("s_buffer_") || name == "s_atc_probe_buffer" {
                            4
                        } else {
                            2
                        },
                    );
                }
                a.read(i.smem_soffset(), 1);
            }
            if let Some((_, suffix)) = name.split_once("load_dword") {
                a.write(
                    i.sdst(),
                    match suffix {
                        "" => 1,
                        "x2" => 2,
                        "x4" => 4,
                        "x8" => 8,
                        "x16" => 16,
                        _ => 0,
                    },
                );
            } else if matches!(name, "s_memtime" | "s_memrealtime") {
                a.write(i.sdst(), 2);
            } else if name.contains("store_dword") || name.contains("atomic") {
                let width = if name.ends_with("x4") {
                    4
                } else if name.ends_with("x2") {
                    2
                } else {
                    1
                };
                a.read(i.sdst(), if name.contains("cmpswap") { 2 * width } else { width });
            }
        }
        Vop1 | Vop2 | Vopc | Vop3 | Vop3p => {
            if let Some(widths) = source_widths(i) {
                for (reg, width) in scalar_slots(i).into_iter().zip(widths) {
                    if width != 0 {
                        a.read(reg, width);
                    }
                }
            } else if !name.starts_with("v_movrel") && name != "v_swaprel_b32" {
                // Unsupported VALU signatures can use any of their encoded scalar source slots.
                for reg in scalar_slots(i) {
                    a.read(reg, 4);
                }
            }
            // V_READLANE ignores EXEC; V_READFIRSTLANE and vector compares do not.
            if name == "v_readlane_b32" {
                a.write(i.vdst(), 1);
            }
        }
        Mubuf | Mtbuf => {
            a.read(i.buf_srsrc(), 4);
            a.read(i.buf_soffset(), 1);
        }
        Mimg => {
            a.read(i.mimg_srsrc(), if bits(i.w0, 15, 1) != 0 { 4 } else { 8 });
            if name.starts_with("image_sample") || name.starts_with("image_gather") || name.starts_with("image_get_lod")
            {
                a.read(i.mimg_ssamp(), 4);
            }
        }
        Global | Scratch => a.read(i.flat_saddr(), if i.enc == Global { 2 } else { 1 }),
        Flat | Vintrp | Ds | Exp => {}
    }
    if name.is_empty() && matches!(i.enc, Sop1 | Sop2 | Sopc | Sopk | Smem) {
        a.reads |= SGPRS | SCC;
        a.kills = 0;
    } else if crate::uniform::writes_scc(i) && !name.starts_with("s_cmov") {
        a.kills |= SCC;
    }
    a
}

fn branch(i: &Inst, code: &[Inst]) -> Option<usize> {
    code.binary_search_by_key(&i.branch_target()?, |i| i.pc).ok()
}

fn indirect(i: &Inst) -> bool {
    i.name().is_some_and(|name| {
        name.starts_with("s_setpc")
            || name.starts_with("s_swappc")
            || name.starts_with("s_call")
            || name.starts_with("s_rfe")
            || name.starts_with("s_subvector_loop")
            || matches!(
                name,
                "s_cbranch_join" | "s_endpgm_saved" | "s_sethalt" | "s_setkill" | "s_code_end" | "s_sendmsghalt"
            )
    })
}

fn successors(code: &[Inst], at: usize) -> Option<[Option<usize>; 2]> {
    let i = &code[at];
    if i.is_endpgm() {
        return Some([None; 2]);
    }
    if indirect(i) {
        return None;
    }
    let next = (at + 1 < code.len()).then_some(at + 1);
    if i.branch_target().is_some() {
        return Some([Some(branch(i, code)?), if i.op == 2 { None } else { next }]);
    }
    Some([next, None])
}

fn may_write_wave(i: &Inst, wave: u128) -> bool {
    let name = i.base_name().unwrap_or("");
    if name.starts_with("s_movreld") || name == "s_movrelsd_2_b32" {
        return true;
    }
    super::writes_sgpr(i, wave.trailing_zeros() as u16)
}

fn check_reads<const REPLAY: bool>(
    code: &[Inst], raw: u128, matched: Option<(Region, u128)>, proofs: &mut Proofs<REPLAY, impl FnMut(Visit)>,
    trace: &mut impl PopsTrace,
) -> R<()> {
    if code.is_empty() {
        return Ok(());
    }
    let mut incoming = vec![None; code.len()];
    let mut pending = VecDeque::from([0]);
    incoming[0] = Some((raw, false));
    let wave = raw & raw.wrapping_neg();
    while let Some(at) = pending.pop_front() {
        let (mut live, mut clobbered) = incoming[at].unwrap();
        let i = &code[at];
        let edges = if let Some((r, scratch)) = matched.filter(|(r, _)| at == r.start) {
            proofs.adopt(INITIALIZED_WAVE, Some(i.pc), trace.check(INITIALIZED_WAVE, u64::from(i.pc), |evaluation| initialized_wave(evaluation, live, wave, clobbered)))?;
            live |= scratch;
            [Some(r.body), None]
        } else {
            let a = access(i);
            proofs.adopt(VALID_USE, Some(i.pc), trace.check(VALID_USE, u64::from(i.pc), |evaluation| valid_use(evaluation, i, at, matched.map(|(region, _)| region))))?;
            proofs.adopt(LIVE_READ, Some(i.pc), trace.check(LIVE_READ, u64::from(i.pc), |evaluation| safe_read(evaluation, live, raw, &a)))?;
            live &= !a.kills;
            if matched.is_some_and(|(r, _)| at < r.start) {
                clobbered |= a.kills & wave != 0 || may_write_wave(i, wave);
            }
            proofs.adopt(READ_SUCCESSOR, Some(i.pc), trace.check(READ_SUCCESSOR, u64::from(i.pc), |evaluation| read_successor(evaluation, code, at, live, matched.is_some())))?
        };
        for next in edges.into_iter().flatten() {
            let (previous, lost) = incoming[next].unwrap_or_default();
            let joined = (previous | live, lost || clobbered);
            if incoming[next] != Some(joined) {
                incoming[next] = Some(joined);
                pending.push_back(next);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Value {
    #[default]
    Unknown,
    Imm(u32),
    Wave,
    ShiftedWave(u8),
    Current,
    Newest,
    Packer,
    ShiftedPacker,
    EnabledPacker,
    Remap,
    Exiting,
    NewestRemapped,
    ExitRemapped,
}

fn constant(i: &Inst, reg: u16) -> Option<u32> {
    match reg {
        128..=192 => Some(u32::from(reg - 128)),
        193..=208 => Some(0u32.wrapping_sub(u32::from(reg - 192))),
        255 => i.lit,
        _ => None,
    }
}

fn extract(value: Value, lo: u32, width: u32) -> Option<Value> {
    use Value::*;
    match (value, lo, width) {
        (Wave, 0, 10) => Some(Current),
        (Wave, 16, 10) => Some(Newest),
        (Wave, 28, 2) => Some(Packer),
        _ => None,
    }
}

fn binary(name: &str, a: Value, b: Value) -> Option<Value> {
    use Value::*;
    if let Some(v) = match (name, a, b) {
        ("s_bfe_u32", v, Imm(k)) => extract(v, k & 31, k >> 16),
        ("s_lshr_b32", Wave, Imm(shift @ (16 | 28))) => Some(ShiftedWave(shift as u8)),
        ("s_lshl_b32", Packer, Imm(1)) => Some(ShiftedPacker),
        ("s_lshl1_add_u32", Packer, Imm(1)) => Some(EnabledPacker),
        _ => None,
    } {
        return Some(v);
    }
    for (a, b) in [(a, b), (b, a)] {
        match (name, a, b) {
            ("s_and_b32", Wave, Imm(0x3ff)) => return Some(Current),
            ("s_and_b32", ShiftedWave(16), Imm(0x3ff)) => return Some(Newest),
            ("s_and_b32", ShiftedWave(28), Imm(3)) => return Some(Packer),
            ("s_nand_b32", Wave, Imm(0x3ff)) => return Some(Remap),
            ("s_or_b32" | "s_add_i32" | "s_add_u32", ShiftedPacker, Imm(1)) => return Some(EnabledPacker),
            ("s_add_i32" | "s_add_u32", Remap, Newest) => return Some(NewestRemapped),
            ("s_add_i32" | "s_add_u32", Remap, Exiting) => return Some(ExitRemapped),
            _ => {}
        }
    }
    None
}

fn unsigned_exit_condition(i: &Inst, a: Value, b: Value) -> Option<bool> {
    use Value::*;
    match (i.name()?, a, b) {
        ("s_cmp_gt_u32", ExitRemapped, NewestRemapped) | ("s_cmp_lt_u32", NewestRemapped, ExitRemapped) => Some(true),
        ("s_cmp_le_u32", ExitRemapped, NewestRemapped) | ("s_cmp_ge_u32", NewestRemapped, ExitRemapped) => Some(false),
        _ => None,
    }
}

/// The guard's SCC polarity and the ordinary SGPR it clobbers, if any.
fn overlap_guard(i: &Inst, wave: u32) -> Option<(bool, u128)> {
    let a = i.ssrc0();
    let b = i.ssrc1();
    let wave_first = u32::from(a) == wave;
    if i.enc == Enc::Sopc && wave_first && constant(i, b) == Some(31) {
        return match i.name()? {
            "s_bitcmp1_b32" => Some((true, 0)),
            "s_bitcmp0_b32" => Some((false, 0)),
            _ => None,
        };
    }
    // S_AND (one nonzero bit), S_BFE and S_LSHR (one extracted bit) all set SCC
    // on nonzero, RDNA 2 ISA section 12.1. The clobbered destination must remain local
    // to the removed region, and cannot replace W before the overlap path uses it.
    if i.enc != Enc::Sop2 || i.sdst() >= OP_VCC_LO || u32::from(i.sdst()) == wave {
        return None;
    }
    let matches = match i.name()? {
        "s_and_b32" => {
            wave_first && constant(i, b) == Some(1 << 31) || u32::from(b) == wave && constant(i, a) == Some(1 << 31)
        }
        "s_bfe_u32" => wave_first && constant(i, b) == Some(0x1_001f),
        "s_lshr_b32" => wave_first && constant(i, b) == Some(31),
        _ => false,
    };
    matches.then(|| (true, span(i.sdst(), 1)))
}

/// Match the wait by symbolic 32-bit definitions and two concrete control-flow edges,
/// retaining the original instruction PCs for all operations outside it.
fn match_wait(code: &[Inst], start: usize, wave: u16, bad_state: &mut bool) -> Option<(usize, u128)> {
    let guard = &code[start];
    let jump = code.get(start + 1)?;
    let (overlap_when_scc, guard_write) = overlap_guard(guard, u32::from(wave))?;
    let overlap_taken = match jump.name()? {
        "s_cbranch_scc1" => overlap_when_scc,
        "s_cbranch_scc0" => !overlap_when_scc,
        _ => return None,
    };
    let target = branch(jump, code)?;
    let (overlap, body) = if overlap_taken {
        let skip = code.get(start + 2)?;
        if skip.name()? != "s_branch" || target != start + 3 {
            return None;
        }
        (target, branch(skip, code)?)
    } else {
        (start + 2, target)
    };
    if overlap >= body {
        return None;
    }

    let mut values = [Value::Unknown; 106];
    *values.get_mut(wave as usize)? = Value::Wave;
    let mut defs = [None; 106];
    let mut dependencies = Vec::new();
    let mut packer = None;
    let mut poll = None;
    let mut scratch = SCC | guard_write;
    let mut slept_at = None;
    let mut compare = None;
    let mut compare_inputs = [None; 2];
    let mut packer_input = None;
    let mut conditional = None;
    let mut last_scc = None;
    for at in overlap..body {
        let i = &code[at];
        let name = i.name()?;
        if matches!(name, "s_cbranch_scc0" | "s_cbranch_scc1") {
            conditional = Some(at);
            break;
        }
        let value = |reg| {
            if reg == OP_POPS_EXITING_WAVE_ID {
                Value::Exiting
            } else if let Some(k) = constant(i, reg) {
                Value::Imm(k)
            } else {
                values.get(reg as usize).copied().unwrap_or_default()
            }
        };
        let def = |reg| defs.get(reg as usize).copied().flatten();
        if reads_exit(i) {
            if poll.replace(at).is_some() || packer.is_none() {
                return None;
            }
        }
        let (out, inputs) = match (i.enc, name) {
            (Enc::Sopp, "s_nop") => continue,
            (Enc::Sopp, "s_sleep") if i.simm16() == u16::MAX => {
                if slept_at.replace(at).is_some() {
                    return None;
                }
                continue;
            }
            (Enc::Sopk, _) if is_packer(i) => {
                if name != "s_setreg_b32"
                    || i.simm16() != ((2 << 11) | 25)
                    || packer.replace(at).is_some()
                    || value(i.sdst()) != Value::EnabledPacker
                {
                    *bad_state = true;
                    return None;
                }
                packer_input = def(i.sdst());
                continue;
            }
            (Enc::Sopc, _) => {
                if compare.is_some() {
                    return None;
                }
                compare = Some((at, unsigned_exit_condition(i, value(i.ssrc0()), value(i.ssrc1()))?));
                compare_inputs = [def(i.ssrc0()), def(i.ssrc1())];
                last_scc = Some(at);
                continue;
            }
            (Enc::Sopk, "s_movk_i32") => (Value::Imm(i.simm16() as i16 as i32 as u32), [None; 2]),
            (Enc::Sop1, "s_mov_b32") => (value(i.ssrc0()), [def(i.ssrc0()), None]),
            (Enc::Sop1, "s_not_b32") if value(i.ssrc0()) == Value::Current => (Value::Remap, [def(i.ssrc0()), None]),
            (Enc::Sop2, _) => (
                binary(name, value(i.ssrc0()), value(i.ssrc1()))?,
                [def(i.ssrc0()), def(i.ssrc1())],
            ),
            _ => return None,
        };
        if out == Value::Unknown || out == Value::Exiting && name != "s_mov_b32" {
            return None;
        }
        let d = i.sdst() as usize;
        *values.get_mut(d)? = out;
        defs[d] = Some(at);
        scratch |= 1u128 << d;
        dependencies.push((at, inputs));
        if crate::uniform::writes_scc(i) {
            last_scc = Some(at);
        }
    }
    let cond_at = conditional?;
    let cond = &code[cond_at];
    let (cmp_at, exit_when_scc) = compare?;
    if last_scc != Some(cmp_at) {
        return None;
    }
    let exit_taken = (cond.op == 5) == exit_when_scc;
    let taken = branch(cond, code)?;
    let (loop_at, sleep_at) = if exit_taken {
        // ACO normally branches out, sleeps on the retry edge, and branches back to the poll.
        if taken != body || cond_at + 3 != body || slept_at.is_some() {
            return None;
        }
        let sleep = &code[cond_at + 1];
        let back = &code[cond_at + 2];
        if sleep.name()? != "s_sleep" || sleep.simm16() != u16::MAX || back.name()? != "s_branch" {
            return None;
        }
        (branch(back, code)?, cond_at + 1)
    } else {
        if cond_at + 1 != body {
            return None;
        }
        (taken, slept_at?)
    };
    let poll = poll?;
    if loop_at <= packer? || loop_at > poll || poll >= cmp_at || sleep_at < loop_at {
        return None;
    }

    // The retry must evaluate the same expression from the *new* exiting ID. A read of a
    // setup definition clobbered anywhere on the back edge would make the symbolic result
    // from the first iteration insufficient.
    for at in loop_at..=cmp_at {
        let i = &code[at];
        let regs = match i.enc {
            Enc::Sop1 => [i.ssrc0(), OP_NULL],
            Enc::Sop2 | Enc::Sopc => [i.ssrc0(), i.ssrc1()],
            _ => continue,
        };
        for reg in regs.into_iter().filter(|&r| r < OP_VCC_LO) {
            if code[loop_at..at].iter().any(|p| access(p).kills & span(reg, 1) != 0) {
                continue;
            }
            if code[at..cond_at].iter().any(|p| access(p).kills & span(reg, 1) != 0) {
                return None;
            }
        }
    }

    // A removable instruction must contribute to the packer or the compare, apart from
    // the explicit branch, sleep and padding. A dead copy of a collision value is still a use.
    let mut needed = compare_inputs
        .into_iter()
        .chain([packer_input])
        .flatten()
        .collect::<Vec<_>>();
    for (at, inputs) in dependencies.into_iter().rev() {
        if !needed.contains(&at) {
            return None;
        }
        needed.extend(inputs.into_iter().flatten());
    }
    Some((body, scratch))
}

const VM: u8 = 1 << 0;
const VS: u8 = 1 << 1;
const LGKM: u8 = 1 << 2;

fn waits(i: &Inst) -> u8 {
    let imm = u32::from(i.simm16());
    match i.name() {
        // GFX10.3 S_WAITCNT: VMCNT[5:4] at [15:14], VMCNT[3:0] at [3:0],
        // LGKMCNT[5:0] at [13:8]. A nonzero threshold does not prove a particular access retired.
        Some("s_waitcnt") => u8::from(imm & 0xc00f == 0) * VM | u8::from(imm & 0x3f00 == 0) * LGKM,
        Some("s_waitcnt_vscnt") if i.sdst() == OP_NULL && imm == 0 => VS,
        Some("s_waitcnt_vmcnt") if i.sdst() == OP_NULL && imm == 0 => VM,
        Some("s_waitcnt_lgkmcnt") if i.sdst() == OP_NULL && imm == 0 => LGKM,
        _ => 0,
    }
}

fn memory(i: &Inst) -> (u8, spirv::MemorySemantics) {
    use spirv::MemorySemantics as M;
    match i.enc {
        Enc::Mimg | Enc::Mubuf | Enc::Mtbuf | Enc::Flat | Enc::Global | Enc::Scratch => {
            let name = i.base_name().unwrap_or("");
            let counter = if name.contains("store") || name.contains("atomic") && !i.glc() {
                VS
            } else {
                VM
            };
            let storage = match i.enc {
                Enc::Mimg => M::IMAGE_MEMORY,
                // Formatted buffer accesses may use a texel view or a buffer address.
                Enc::Mubuf | Enc::Mtbuf if name.contains("format") => M::IMAGE_MEMORY | M::UNIFORM_MEMORY,
                _ => M::UNIFORM_MEMORY,
            };
            (counter, storage)
        }
        Enc::Smem | Enc::Ds => (LGKM, M::UNIFORM_MEMORY),
        _ => (0, M::empty()),
    }
}

/// Walk the remaining forward CFG. Propagate outstanding hardware counters and the
/// phase of the single interlock. A join with conflicting phases permits a bypass and
/// fails. Reject back edges here, so the boundary actions can only execute once.
fn prove_boundaries<const REPLAY: bool>(
    code: &[Inst], region: Region, spec: &Spec, proofs: &mut Proofs<REPLAY, impl FnMut(Visit)>,
    trace: &mut impl PopsTrace,
) -> R<spirv::MemorySemantics> {
    proofs.adopt(DIRECT_FLOW, None, trace.check(DIRECT_FLOW, 0, |evaluation| direct_flow(evaluation, spec)))?;
    let mut states = vec![None; code.len()];
    states[0] = Some((0u8, 0u8));
    let mut completed = false;
    let mut storage = spirv::MemorySemantics::empty();
    for (at, i) in code.iter().enumerate() {
        if (region.start..region.body).contains(&at) && at != region.start {
            continue;
        }
        // Check even non-reachable instructions: an external edge to any removed PC
        // would leave an invalid target in the emitted program.
        let edges = if at == region.start {
            [Some(region.body), None]
        } else {
            proofs.adopt(SUCCESSORS, Some(i.pc), trace.check(SUCCESSORS, u64::from(i.pc), |evaluation| boundary_edges(evaluation, code, at)))?
        };
        for next in edges.into_iter().flatten() {
            proofs.adopt(FORWARD_FLOW, Some(i.pc), trace.check(FORWARD_FLOW, u64::from(i.pc), |evaluation| forward_edge(evaluation, i, region, at, next)))?;
        }
        let Some((mut phase, mut outstanding)) = states[at] else {
            continue;
        };
        if at == region.body {
            proofs.adopt(START_PHASE, Some(i.pc), trace.check(START_PHASE, u64::from(i.pc), |evaluation| start_phase(evaluation, phase)))?;
            phase = 1;
        }
        // The translator's valid-mask export can terminate an invocation. Do not
        // permit one to bypass either boundary.
        if REPLAY {
            let export = i.enc == Enc::Exp;
            if export || i.name() == Some("s_trap") {
                let mut domain = Projection { fields: if export { "EXP.VM" } else { "SPI_SHADER_PGM_RSRC2_PS.TRAP_PRESENT for S_TRAP" }, encodings: 2, applicable_bits: 0, pass_bits: 0 };
                for bit in 0..2 {
                    domain.observe(bit, Some(allows_early_termination(phase, || bit != 0)));
                }
                proofs.project(VM_OR_TRAP, Some(i.pc), domain);
            }
        }
        proofs.adopt(VM_OR_TRAP, Some(i.pc), trace.varied(VM_OR_TRAP, u64::from(i.pc),
            || seal_domain::termination_class(phase, decisions::is_terminating(i, spec)),
            |evaluation| early_termination(evaluation, i, phase, spec)))?;
        if at == region.release {
            proofs.adopt(RELEASE_PHASE, Some(i.pc), trace.check(RELEASE_PHASE, u64::from(i.pc), |evaluation| release_phase(evaluation, i, phase, outstanding)))?;
            phase = 2;
        }
        if phase == 1 {
            proofs.adopt(NO_CROSS_LANE, Some(i.pc), trace.check(NO_CROSS_LANE, u64::from(i.pc), |evaluation| no_cross_lane(evaluation, i)))?;
            let (issued, kind) = memory(i);
            outstanding = (outstanding & !waits(i)) | issued;
            storage |= kind;
        }
        if i.is_endpgm() {
            proofs.adopt(END_PHASE, Some(i.pc), trace.check(END_PHASE, u64::from(i.pc), |evaluation| end_phase(evaluation, phase)))?;
            completed = true;
        } else {
            proofs.adopt(NEXT_EDGE, Some(i.pc), trace.check(NEXT_EDGE, u64::from(i.pc), |evaluation| next_edge(evaluation, i, edges)))?;
        }
        for next in edges.into_iter().flatten() {
            if let Some((other, pending)) = states[next] {
                proofs.adopt(JOIN_PHASE, Some(i.pc), trace.check(JOIN_PHASE, u64::from(i.pc), |evaluation| join_phase(evaluation, other, phase)))?;
                outstanding |= pending;
            }
            states[next] = Some((phase, outstanding));
        }
    }
    proofs.adopt(COMPLETED, None, trace.check(COMPLETED, 0, |evaluation| decisions::completed(evaluation, completed)))?;
    Ok(storage)
}

#[inline]
fn allows_early_termination(phase: u8, terminates: impl FnOnce() -> bool) -> bool {
    phase >= 2 || !terminates()
}

#[cfg(test)]
pub(super) mod tests;
