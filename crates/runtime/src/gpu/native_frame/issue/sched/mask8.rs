//! Strict saved replay only. Observe one explicitly selected pair of direct
//! dispatches. This diagnostic has no authority over image or command acceptance.
use super::super::arena::write_stamp;
use super::*;
use crate::gpu::native_frame::{compute as cs, guest, regs::Space, resolve, ring};

type Check<T> = Result<T, &'static str>;

const DIMS: [u32; 3] = [80, 45, 17];
const BYTES: u64 = 80 * 45 * 17 * 32;

pub(super) struct Probe {
    producer: At,
    consumer: At,
    programs: [u64; 2],
    range: GuestRange,
    phase: Phase,
    versions: Arc<super::super::arena::PageVersions>,
    watch: Option<u64>,
}

enum Phase {
    Waiting,
    Armed {
        before: u64,
        common: u64,
        buffer: BufRef,
        holes: usize,
    },
    Produced {
        before: u64,
        after: u64,
        common: u64,
        buffer: BufRef,
    },
    Finished,
}

impl Drop for Probe {
    fn drop(&mut self) {
        if let Some(id) = self.watch.take() {
            self.versions.unwatch(id);
        }
    }
}

impl Probe {
    // One request per frame. No title selectors, names or paths built into the walk.
    pub(super) fn request(host: &FileHost) -> Option<Box<Self>> {
        let request = std::env::var("DS_REPLAY_MASK8").ok()?;
        let values: Option<Vec<_>> = request.split(':').map(|s| u64::from_str_radix(s, 16).ok()).collect();
        let Some(&[wanted, pq, ps, pn, pp, ph, cq, cs, cn, cp, ch, base]) = values.as_deref() else {
            eprintln!("mask8 inconclusive malformed selector");
            return None;
        };
        if wanted != host.frame() as u64 || ph == 0 || ch == 0 || base & 3 != 0 || base.checked_add(BYTES).is_none() {
            return None;
        }
        Some(Box::new(Self {
            producer: At {
                queue: pq.try_into().ok()?,
                submit: ps,
                seq: pn,
                packet: pp,
            },
            consumer: At {
                queue: cq.try_into().ok()?,
                submit: cs,
                seq: cn,
                packet: cp,
            },
            programs: [ph, ch],
            range: GuestRange { base, len: BYTES },
            phase: Phase::Waiting,
            versions: host.versions(),
            watch: None,
        }))
    }

    fn binding<D: ReplayDiagnostics, P: PicturePolicy>(
        &self,
        w: &World<D, P>,
        at: At,
        d: &DispatchPacket,
        program: u64,
        regs: &Regs,
        writer: bool,
    ) -> Check<(u64, BufRef)> {
        if w.unrun.run_all
            || d.predicated
            || d.initiator != 65
            || d.indirect.is_some()
            || program != self.programs[usize::from(!writer)]
            || d.groups != Some(if writer { [10, 6, 17] } else { [16384, 1, 1] })
        {
            return Err("command mismatch");
        }
        let sh = |idx| {
            regs.proven(Space::Sh, idx)
                .then(|| regs.get(Space::Sh, idx))
                .ok_or("unproved SH")
        };
        let local = [
            sh(cs::REG_NUM_THREAD_X)?,
            sh(cs::REG_NUM_THREAD_X + 1)?,
            sh(cs::REG_NUM_THREAD_X + 2)?,
        ];
        if [0, 1, 2]
            .into_iter()
            .any(|i| regs.get(Space::Sh, cs::REG_START_X + i) != 0)
            || local != (if writer { [8, 8, 1] } else { [64, 1, 1] })
        {
            return Err("local size mismatch");
        }
        let arena = &w.arena;
        let sub = arena.submission(at.queue, at.submit);
        let word = |base: u64| -> Check<u32> {
            let r = GuestRange { base, len: 4 };
            if base & 3 != 0
                || base.checked_add(4).is_none()
                || w.unrun.covers(r)
                || arena.gpu_written(r)
                || arena.non_resident(r)
                || arena.unordered_sparse_map(r, false)
                || w.images.guest_sync_owed(arena, r)
            {
                return Err("unproved descriptor source");
            }
            if let Some(kind) = arena.save_hole(r) {
                return guest::rewrote_version(arena, sub, r, kind).ok_or("no submission version");
            }
            let mut bytes = [0; 4];
            arena.read(r, &mut bytes)?;
            Ok(u32::from_le_bytes(bytes))
        };
        let add = |a: u64, b: u64| a.checked_add(b).ok_or("pointer overflow");
        let join = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
        let pointer = |a| -> Check<u64> { Ok(join(word(a)?, word(add(a, 4)?)?)) };
        let root = join(sh(cs::REG_USER_DATA)?, sh(cs::REG_USER_DATA + 1)?);
        let common = pointer(root)?;
        let table = pointer(add(root, if writer { 8 } else { 16 })?)?;
        if [word(table)?, word(add(table, 4)?)?, word(add(table, 8)?)?] != DIMS {
            return Err("grid mismatch");
        }
        let desc = add(table, if writer { 0x90 } else { 0xe0 })?;
        let r = self.range;
        let expected = [
            r.base as u32,
            0x40000 | ((r.base >> 32) as u32),
            (BYTES / 4) as u32,
            0x14004,
        ];
        if r.base >> 48 != 0
            || [
                word(desc)?,
                word(add(desc, 4)?)?,
                word(add(desc, 8)?)?,
                word(add(desc, 12)?)?,
            ] != expected
            || w.unrun.covers(r)
            || arena.save_hole(r).is_some()
            || arena.non_resident(r)
            || arena.unordered_sparse_map(r, false)
            || w.images.guest_sync_owed(arena, r)
        {
            return Err("unproved table binding");
        }
        Ok((common, arena.locate(r)?))
    }

    pub(super) fn before<D: ReplayDiagnostics, P: PicturePolicy>(
        &mut self,
        w: &mut World<D, P>,
        at: At,
        d: &DispatchPacket,
        program: u64,
        regs: &Regs,
    ) -> Check<()> {
        if at != self.producer && at != self.consumer {
            return Ok(());
        }
        w.close_draw();
        let writer = at == self.producer;
        let (common, buffer) = self.binding(w, at, d, program, regs, writer)?;
        if writer && matches!(self.phase, Phase::Waiting) {
            self.phase = Phase::Armed {
                before: write_stamp(),
                common,
                buffer,
                holes: w.holes.0.len(),
            };
            return Ok(());
        }
        let Phase::Produced {
            before,
            after,
            common: original,
            buffer: source,
        } = self.phase
        else {
            return Err("missing or duplicate producer");
        };
        let r = self.range;
        if writer
            || original != common
            || buffer != source
            || !self.watch.is_some_and(|id| self.versions.watching(id))
            || !w.arena.gpu_written_newer(r, before)
            || !w.arena.gpu_written_none_newer(r, after)
            || w.unrun.taint.is_tainted(self.producer.cmd())
        {
            return Err("stale producer");
        }
        // The walk holds its world lock through both fences. Inspect a copy of
        // the completed ring. after_fence() would drain the normal frame's notes.
        // A failed recorder fence may have lost the frame's pending work.
        // Keep that failure visible even when this probe returns inconclusive.
        let failed_fence = |reason: &'static str| {
            let mut h = Hole::new(reason, r.base);
            h.at = Some(at);
            h
        };
        if let Err(reason) = w.submit_wait() {
            w.holes.hole(failed_fence(reason));
            return Err(reason);
        }
        let prefix = w.rec.ring().bytes();
        if prefix.get(4..8) != Some(ring::CAP.to_le_bytes().as_slice()) || !ring::holes_from_bytes(&prefix).is_empty() {
            return Err("GPU prefix hole");
        }
        let mut uses = ring::uses_from_bytes(&prefix);
        uses.retain(|u| u.code != USE_KEYMISS_WORDS && u.code != rdna::kernels::USE_POINTER_CANONICAL);
        if !resolve::strict_prefix_clean(&uses, &w.unrun) {
            return Err("unproved GPU prefix");
        }
        drop(uses);
        drop(prefix);
        let mut bytes = vec![0; BYTES as usize];
        if let Err(reason) = w.rec.read_back(buffer, &mut bytes) {
            // Staging allocation can fail before the diagnostic copy is submitted.
            if !matches!(reason, "vk_alloc_failed" | "read_back_length") {
                w.holes.hole(failed_fence(reason));
            }
            return Err(reason);
        }
        w.rec.release_read_staging();
        let mut union = [0u32; 8];
        for cell in bytes.chunks_exact(32) {
            for (dst, v) in union.iter_mut().zip(cell.chunks_exact(4)) {
                *dst |= u32::from_le_bytes([v[0], v[1], v[2], v[3]]);
            }
        }
        let [groups, leaves @ ..] = union;
        if groups & !0x7f != 0 {
            return Err("group out of bounds");
        }
        // A subgroup can combine different cells at each level. Never mask
        // individual cell leaves using only that cell's group bits.
        let upper: [u32; 7] = std::array::from_fn(|i| if groups & (1u32 << i) != 0 { leaves[i] } else { 0 });
        eprintln!(
            "mask8 fenced producer={:?} consumer={at:?} base={:#x} epochs={before}..{after} groups={groups:08x} leaves={leaves:08x?} upper={upper:08x?}",
            self.producer, r.base
        );
        self.phase = Phase::Finished;
        Ok(())
    }

    pub(super) fn after<D: ReplayDiagnostics, P: PicturePolicy>(
        &mut self,
        w: &World<D, P>,
        at: At,
        verdict: Verdict,
        tainted: bool,
    ) -> Check<()> {
        if at != self.producer {
            return Ok(());
        }
        let Phase::Armed {
            before,
            common,
            buffer,
            holes,
        } = self.phase
        else {
            return Err("producer not armed");
        };
        if !clean_writer(verdict, tainted, w.arena.gpu_written_newer(self.range, before))
            || holes != w.holes.0.len()
            || w.unrun.covers(self.range)
        {
            return Err("unproved producer");
        }
        self.watch = Some(self.versions.watch(self.range.base, self.range.base + self.range.len));
        self.phase = Phase::Produced {
            before,
            after: write_stamp(),
            common,
            buffer,
        };
        Ok(())
    }

    pub(super) fn finished(&self) -> bool {
        matches!(self.phase, Phase::Finished)
    }
}

fn clean_writer(verdict: Verdict, tainted: bool, current: bool) -> bool {
    verdict == Verdict::Done && !tainted && current
}

#[cfg(test)]
#[test]
fn stale_partial_or_tainted_writer_never_qualifies() {
    let versions = Arc::new(super::super::arena::PageVersions::default());
    let writes = Written::tracked(versions.clone());
    writes.add(0, BYTES);
    let before = write_stamp();
    let admitted = |tainted| clean_writer(Verdict::Done, tainted, writes.newer_than(0, BYTES, before));
    assert!(!admitted(false));
    writes.add(0, BYTES - 4);
    assert!(!admitted(false));
    writes.add(BYTES - 4, BYTES);
    assert!(admitted(false));
    assert!(!admitted(true));
    let watch = versions.watch(0, BYTES);
    writes.add(BYTES, 3 * BYTES);
    assert!(versions.watching(watch));
    writes.add_unbounded(0, BYTES);
    assert!(!versions.watching(watch));
    assert!(!admitted(false));
}
