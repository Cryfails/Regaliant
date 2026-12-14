//! Optional live diagnosis only. Reuse the original registered object, never synthesize a header,
//! change a binding or compile a shader. Only complete, ordered, plain image_sample_lz shapes.
use super::*;
use super::super::guest::GuestReader;
use crate::gpu::native_pass::direct::store::compute::{ComputeCapture, ComputeRegs, ComputeShape};
use std::{path::PathBuf, sync::{OnceLock, atomic::{AtomicUsize, Ordering::Relaxed}}};

fn sampled(dim: ImageDim) -> ResSpec {
    ResSpec::Image { dim, class: NumClass::Float, depth: false }
}

#[cold]
#[allow(clippy::too_many_arguments)]
pub(super) fn observe(
    at: &At, id: &ComputeId, prog: &CsProgram, regs: &Regs, plan: &Plan, slot: &ResSlot,
    guest: &GuestReader<'_, false, impl Watch>, user: &[u32], first: [u32; 8], actual: ResSpec,
) {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    static ATTEMPTS: AtomicUsize = AtomicUsize::new(0);
    if slot.spec != sampled(ImageDim::D3) || actual != sampled(ImageDim::D2) || guest.lax.is_some()
        || !guest.blanket || guest.unrun.is_none() || !prog.object.bindless || !prog.object.addresses
    {
        return;
    }
    let Some(dir) = DIR.get_or_init(|| std::env::var_os("DS_LIVE_SPEC_INPUT").filter(|s| !s.is_empty()).map(PathBuf::from)) else { return };
    if ATTEMPTS.load(Relaxed) >= 32 || ATTEMPTS.fetch_add(1, Relaxed) >= 32 { return; }
    let hash = id.cs.get();
    let save = || -> Result<u64, &'static str> {
        if plan.resources.len() > 64 || [REG_PGM_LO, REG_PGM_LO + 1, REG_RSRC1, REG_RSRC2, REG_NUM_THREAD_X, REG_NUM_THREAD_X + 1, REG_NUM_THREAD_X + 2]
            .into_iter().any(|r| !regs.proven(Space::Sh, r))
        {
            return Err("unproved_inputs");
        }
        let mask = (0..user.len() as u32).filter(|&n| regs.proven(Space::Sh, REG_USER_DATA + n)).fold(0u32, |m, n| m | (1u32 << n));
        let path = dir.join("source").join(format!("{hash:016x}.a7cc"));
        let capture = ComputeCapture::read(&path).map_err(|_| "source_unavailable")?;
        let header = ComputeRegs::read(&capture.header).map_err(|_| "source_header")?;
        if capture.code_hash != hash || capture.from_registers || (capture.modifier & INITIATOR_W32 == 0) != id.spec.wave64
            || header.rsrc1 != prog.rsrc1 || header.rsrc2 != prog.rsrc2 || header.num_thread != prog.object.local_size
        {
            return Err("source_differs");
        }
        let insts = rdna::decode_native_program(&capture.code).map_err(|_| "source_decode")?;
        let observer = GuestReader::<true> {
            arena: guest.arena, stale: guest.stale, unrun: guest.unrun, blanket: true, log: None,
            sub: guest.sub, lax: None, watch: (),
        };
        let mut resources = Vec::with_capacity(plan.resources.len());
        for (i, res) in plan.resources.iter().enumerate() {
            let words = |n| {
                if res.dwords.len() != n { return Err("descriptor_length"); }
                if !res.dwords.iter().all(|p| descriptor_user_proved(p, mask)) { return Err("unproved_user"); }
                dispatch_descriptor(&observer, res, user, program_address(regs)).map_err(|why| why.verdict)?.ok_or("device_descriptor")
            };
            resources.push(match res.kind {
                ResKind::Buffer => buffer_spec_of_form(res.formatted),
                ResKind::Global => ResSpec::Global,
                ResKind::Sampler => {
                    let s = words(4)?;
                    crate::info!("NFRAME LIVE shape_s q{} #{} program={hash:016x} resource={i} words={:08x?}", at.queue, at.seq, &s[..4]);
                    ResSpec::Sampler
                }
                ResKind::Image if !res.written => {
                    let mut seen = false;
                    for ins in &insts {
                        if let Some(&(r, sampler)) = plan.inst_res.get(&ins.pc) && r == i {
                            if ins.name() != Some("image_sample_lz") || ins.mimg_dim() != 2 || sampler.is_none() {
                                return Err("other_image_use");
                            }
                            seen = true;
                        }
                    }
                    if !seen { return Err("image_use_missing"); }
                    let t = words(8)?;
                    if i == slot.res as usize && t != first { return Err("descriptor_changed"); }
                    let image = Tsharp::decode(&t);
                    let spec = image_spec(&image)?;
                    if image.base == 0 || (spec != sampled(ImageDim::D2) && spec != sampled(ImageDim::D3)) {
                        return Err("other_image_spec");
                    }
                    crate::info!("NFRAME LIVE shape_t q{} #{} program={hash:016x} resource={i} words={t:08x?}", at.queue, at.seq);
                    spec
                }
                _ => return Err("table_or_store"),
            });
        }
        if resources.get(slot.res as usize) != Some(&actual) { return Err("shape_differs"); }
        let shape = ComputeShape { capture, wave64: id.spec.wave64, resources, addresses: true };
        shape.write(dir).map_err(|_| "shape_write")?;
        Ok(shape.id())
    };
    let result = save();
    crate::info!("NFRAME LIVE shape_input q{} #{} program={hash:016x} result={result:016x?}", at.queue, at.seq);
}
