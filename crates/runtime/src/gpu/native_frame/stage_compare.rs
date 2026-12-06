//! TEST ONLY (cargo feature `stage-compare`, off by default): every draw's stages are prepared twice, by the old core's
//! preparation (`shaders::prepare_ngg` and `prepare_ps`, reading the process's memory) and by the native decode
//! (`stagedecode::NativeStages`, reading the arena), and compared field by field. The lane runs on the native pair.
//!
//! A row is printed for each mismatch; the summary (`STAGE-COMPARE ...`) is printed when the lane is dropped. A draw the
//! old core prepared and the native decode refuses is a *tightening* row (listed apart, never a mismatch: the native
//! decode reads through the arena, which proves what the save proves); a draw the native decode prepared and the old
//! core refused, or any other difference, is a mismatch.

use super::draw::{Instance, StageIo, StageMem, StagePair, Stages, refusal};
use super::regs::Regs;
use super::stagedecode::{Book, NativeStage, NativeStages};
use super::targets;
use crate::gpu::native_pass::direct::store::fromsave::StageView;
use crate::gpu::shaders::{self, Prepared, RegRead};
use std::time::Instant;

struct RegView<'a>(&'a Regs);

impl RegRead for RegView<'_> {
    fn sh(&self, i: u32) -> u32 {
        self.0.sh.get(i as usize).copied().unwrap_or(0)
    }
    fn ctx(&self, a: u32) -> u32 {
        targets::ctx(self.0, a)
    }
}

/// The old core's stage preparation over the walk's registers (guest memory is read in place).
#[derive(Default)]
pub struct OldStages {
    /// The text of the last failure (the refusal name stays `stage_prepare_failed`).
    pub last_error: Option<String>,
    book: Book,
}

type OldPair = Result<(StagePair, Prepared, Option<Prepared>), &'static str>;

impl OldStages {
    fn prepare_full(&mut self, regs: &Regs) -> OldPair {
        let view = RegView(regs);
        let (vs_addr, ps_addr) = (shaders::ngg_addr_of(&view), shaders::ps_addr_of(&view));
        let (instance, vs_header) = self.book.register(vs_addr);
        let (_, ps_header) = self.book.register(ps_addr);
        let mut fail = |e: String| {
            self.last_error = Some(e);
            refusal::STAGE_PREPARE_FAILED
        };
        let vs = shaders::prepare_ngg(&view).map_err(&mut fail)?;
        let ps = if ps_addr != 0 { Some(shaders::prepare_ps(&view).map_err(&mut fail)?) } else { None };
        self.book.note_code(vs_addr, vs.code_hash)?;
        if let Some(p) = &ps {
            self.book.note_code(ps_addr, p.code_hash)?;
        }
        let push = crate::gpu::exec::push_fits_out;
        let ps_view = ps.as_ref().map(|p| p as &dyn StageView);
        let plain = self.book.shared_key(push, regs, &vs, ps_view, vs_header, ps_header, None);
        let indirect = match instance {
            Instance::Slot(slot) => Some(match shaders::with_base_instance(u16::from(slot), || shaders::prepare_ngg(&view)) {
                Ok(based) => self.book.shared_key(push, regs, &based, ps_view, vs_header, ps_header, Some(slot)),
                Err(e) => {
                    self.last_error = Some(e);
                    Err(refusal::STAGE_PREPARE_FAILED)
                }
            }),
            Instance::NoSlot | Instance::Unread => None,
        };
        let pair = StagePair {
            vertex: StageIo::of(&vs), pixel: ps.as_ref().map(StageIo::of), instance, header: vs_header.map(|h| h.0), key: Some(plain), key_indirect: indirect,
        };
        Ok((pair, vs, ps))
    }
}

/// Both preparations over every draw.
pub struct CompareStages {
    old: OldStages,
    native: NativeStages,
    draws: u64,
    both_refused: u64,
    equal: u64,
    mismatches: u64,
    tightenings: Vec<String>,
    old_ns: u64,
    native_ns: u64,
    old_warm_ns: u64,
    native_warm_ns: u64,
    warm_draws: u64,
}

impl CompareStages {
    pub fn new() -> CompareStages {
        CompareStages {
            old: OldStages::default(), native: NativeStages::new(true), draws: 0, both_refused: 0, equal: 0, mismatches: 0, tightenings: Vec::new(),
            old_ns: 0, native_ns: 0, old_warm_ns: 0, native_warm_ns: 0, warm_draws: 0,
        }
    }
}

impl Default for CompareStages {
    fn default() -> Self {
        CompareStages::new()
    }
}

/// The ranges of `reads` merged into disjoint sorted spans (what the lane asks the unrun book).
fn coverage(reads: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = reads.iter().map(|&(a, n)| (a, a + n)).collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (a, b) in v {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// The SGPR data with the words the LOD statistics' translation reads (res-info word 0 of each image, the tables' LOD
/// words) zeroed when the stage's translation has none: the native decode leaves them zero.
fn masked_sgpr(io: &StageIo, tr_lod_stats: bool, plan: &rdna::analysis::Plan) -> Vec<u32> {
    let mut d = io.sgpr_data.clone();
    if !tr_lod_stats {
        let ri = rdna::translate::res_info_offset(plan) as usize;
        for k in 0..plan.resources.len() {
            if let Some(w) = d.get_mut(ri + rdna::translate::RES_INFO_DWORDS as usize * k) {
                *w = 0;
            }
        }
        let lod = rdna::translate::lod_info_offset(plan) as usize;
        let tables = plan.resources.iter().filter(|r| r.kind == rdna::analysis::ResKind::ImageTable).count();
        for w in d.iter_mut().skip(lod).take(tables * rdna::translate::IMAGE_TABLE_LEN as usize) {
            *w = 0;
        }
    }
    d
}

fn stage_diff(what: &str, old_io: &StageIo, old: &Prepared, new_io: &StageIo, new: &NativeStage, out: &mut Vec<String>) {
    fn d(out: &mut Vec<String>, what: &str, field: &str, same: bool) {
        if !same {
            out.push(format!("{what}.{field}"));
        }
    }
    d(out, what, "code_hash", old_io.code_hash == new_io.code_hash);
    if old_io.code_hash != new_io.code_hash {
        out.push(format!("{what}.code_hash_old={:#x} new={:#x} insts {}/{} last_pc {:?}/{:?}", old_io.code_hash, new_io.code_hash, old.insts().len(), new.insts().len(), old.insts().last().map(|i| i.pc), new.insts().last().map(|i| i.pc)));
    }
    d(out, what, "code_insts", old.insts().len() == new.insts().len() && old.insts().iter().zip(new.insts()).all(|(a, b)| a.pc == b.pc && a.len == b.len));
    let (mut so, mut sn) = (old.spec().clone(), new.spec().clone());
    so.code_base = 0;
    sn.code_base = 0;
    d(out, what, "spec", so == sn);
    if so != sn {
        out.push(format!("{what}.spec_old={} spec_new={}", so.to_words(), sn.to_words()));
    }
    d(out, what, "bindings", old_io.bindings.len() == new_io.bindings.len() && old_io.bindings.iter().zip(&new_io.bindings).all(|(a, b)| a.binding == b.binding && a.kind == b.kind));
    d(out, what, "resources", old_io.resources == new_io.resources);
    d(out, what, "written", old_io.written == new_io.written);
    d(out, what, "read", old_io.read == new_io.read);
    d(out, what, "res_info", old_io.res_info == new_io.res_info);
    d(out, what, "sgpr_pc", old_io.sgpr_pc == new_io.sgpr_pc);
    d(out, what, "hw_bounds", old_io.hw_bounds == new_io.hw_bounds);
    d(out, what, "unchecked_res", old_io.unchecked_res == new_io.unchecked_res);
    d(out, what, "mrt_mask", old_io.mrt_mask == new_io.mrt_mask);
    if old_io.mrt_mask != new_io.mrt_mask {
        out.push(format!("{what}.mrt_mask_old={:?} new={:?}", old_io.mrt_mask, new_io.mrt_mask));
    }
    d(out, what, "address_mode", old_io.address_mode == new_io.address_mode);
    d(out, what, "batched", old_io.batched == new_io.batched);
    d(out, what, "sample_uses", old_io.sample_uses == new_io.sample_uses);
    d(out, what, "image_uses", old_io.image_uses == new_io.image_uses);
    d(out, what, "reads", coverage(&old_io.reads) == coverage(&new_io.reads));
    let (mo, mn) = (masked_sgpr(old_io, old.spec().lod_stats, old.plan()), masked_sgpr(new_io, new.spec().lod_stats, new.plan()));
    if mo != mn {
        let at = mo.iter().zip(&mn).position(|(a, b)| a != b).unwrap_or(mo.len().min(mn.len()));
        out.push(format!("{what}.sgpr_data(len {}/{}, first at {at}: {:#x?}/{:#x?})", mo.len(), mn.len(), mo.get(at), mn.get(at)));
    }
}

impl Stages for CompareStages {
    fn last_refusal(&self) -> Option<&'static str> {
        self.native.last_error
    }
    fn prepare(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<StagePair, &'static str> {
        self.draws += 1;
        let t0 = Instant::now();
        let old = self.old.prepare_full(regs);
        let t1 = Instant::now();
        let new = self.native.prepare_stages(regs, mem);
        let t2 = Instant::now();
        self.old_ns += (t1 - t0).as_nanos() as u64;
        self.native_ns += (t2 - t1).as_nanos() as u64;
        // The same preparation again, warm (every cache filled): what a draw costs in steady state.
        let (w0, w1, w2);
        {
            w0 = Instant::now();
            let _ = self.old.prepare_full(regs);
            w1 = Instant::now();
            let _ = self.native.prepare_stages(regs, mem);
            w2 = Instant::now();
        }
        self.old_warm_ns += (w1 - w0).as_nanos() as u64;
        self.native_warm_ns += (w2 - w1).as_nanos() as u64;
        self.warm_draws += 1;
        let mut diffs: Vec<String> = Vec::new();
        match (&old, &new) {
            (Err(a), Err(b)) => {
                if a == b {
                    self.both_refused += 1;
                } else {
                    diffs.push(format!("refusal old={a} native={b} ({:?})", self.native.last_error));
                }
            }
            (Ok(_), Err(b)) => {
                let row = format!("draw {}: old prepared, native refused {b} ({})", self.draws, self.native.last_error.unwrap_or("-"));
                eprintln!("STAGE-COMPARE TIGHTEN {row}");
                self.tightenings.push(row);
            }
            (Err(a), Ok(_)) => diffs.push(format!("old refused {a} ({}), native prepared", self.old.last_error.as_deref().unwrap_or("-"))),
            (Ok((op, ovs, ops)), Ok((np, nvs, nps))) => {
                if op.key != np.key {
                    diffs.push(format!("key old={:?} native={:?}", op.key, np.key));
                }
                if op.key_indirect != np.key_indirect {
                    diffs.push(format!("key_indirect old={:?} native={:?}", op.key_indirect, np.key_indirect));
                }
                if op.instance != np.instance || op.header != np.header {
                    diffs.push("instance_or_header".to_string());
                }
                stage_diff("vs", &op.vertex, ovs, &np.vertex, nvs.as_ref().expect("a vertex stage"), &mut diffs);
                match (ops, nps, &op.pixel, &np.pixel) {
                    (Some(o), Some(n), Some(oi), Some(ni)) => stage_diff("ps", oi, o, ni, n, &mut diffs),
                    (None, None, None, None) => {}
                    _ => diffs.push("pixel_stage_presence".to_string()),
                }
            }
        }
        if !diffs.is_empty() {
            self.mismatches += 1;
            eprintln!("STAGE-COMPARE MISMATCH draw {}: {}", self.draws, diffs.join("; "));
        } else if old.is_ok() && new.is_ok() {
            self.equal += 1;
        }
        new.map(|(pair, ..)| pair)
    }

    fn begin_frame(&mut self) {
        self.old.book.begin_frame();
        self.native.begin_frame();
    }
}

impl Drop for CompareStages {
    fn drop(&mut self) {
        let per = |ns: u64| if self.warm_draws == 0 { 0 } else { ns / self.warm_draws };
        eprintln!(
            "STAGE-COMPARE draws={} equal={} both_refused={} tightened={} mismatches={} cold_ns_per_draw old={} native={} warm_ns_per_draw old={} native={}",
            self.draws, self.equal, self.both_refused, self.tightenings.len(), self.mismatches,
            self.old_ns / self.draws.max(1), self.native_ns / self.draws.max(1), per(self.old_warm_ns), per(self.native_warm_ns),
        );
    }
}
