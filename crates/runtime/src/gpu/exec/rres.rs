//! Try-only mirror placement on the owning executor. The walk retains the
//! returned tokens until ownership is decided.
#![allow(dead_code)] // C2-W supplies the live preflight and ownership CAS.

use std::sync::atomic::Ordering::{Acquire, Relaxed};

use ash::vk;

use super::{
    CP_WRITES, Exec, LAPS_MODE, LAPS_SAMPLED, PAGE_MEMO_RANGE, PAGE_MEMO_SLOTS,
    RepStamp, SLOT_REP_SLOTS, laps, memo_gens, page_memo_check_on, place_census_mode,
    place_memo_set, watch_range,
};
use crate::gpu::{fe2, precache, resident, shaders, tune, verify};
use crate::gpu::resident::{MIRROR_BASE, PAGE};
use crate::mem;
use crate::gpu::native_pass::rres_w as w;

pub(in crate::gpu) mod snapshot;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Refusal {
    Batch,
    Fe2Off,
    Config(&'static str),
    Busy(&'static str),
    BufferPlace(&'static str),
    BufferCpw,
    IndexCpw,
    LateRoom,
    MapMoved,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Batch => f.write_str("resolver_batch"),
            Self::Fe2Off => f.write_str("resolver_fe2_off"),
            Self::Config(switch) => write!(f, "resolver_config:{switch}"),
            Self::Busy(lock) => write!(f, "resolver_busy:{lock}"),
            Self::BufferPlace(reason) => write!(f, "resolver_buffer_place:{reason}"),
            Self::BufferCpw => f.write_str("resolver_buffer_cpw"),
            Self::IndexCpw => f.write_str("index_cp_write"),
            Self::LateRoom => f.write_str("resolver_late_room"),
            Self::MapMoved => f.write_str("resolver_map_moved"),
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct PlaceConfig {
    pub fe2: bool,
    pub r2_check: bool,
    pub late_place: u64,
    pub img_once: u64,
    fuse_war: u64,
    rec_up: u64,
    spike_snap: u64,
    const_snap: u64,
    mirror_mode: bool,
    run_cross_orders: bool,
    lane: bool,
    r2: bool,
    slot_rep: u64,
    late_allowed: bool,
    memo_allowed: bool,
    page_allowed: bool,
    rep_allowed: bool,
}

impl PlaceConfig {
    /// Read during arm to initialize the old core's lazy switches, then
    /// capture their live values once per walk on its owning thread.
    pub(in crate::gpu) fn read() -> Self {
        let lane = tune::lane();
        let watching = watch_range().is_some();
        let callers = fe2::callers_on();
        let slow = fe2::slow_place_us() != 0;
        let census = place_census_mode() != 0;
        let verifying = verify::enabled();
        let timing = laps();
        let page_check = page_memo_check_on();
        Self {
            fe2: fe2::on(), r2_check: shaders::r2_check(), late_place: tune::late_place(),
            img_once: tune::img_once(), fuse_war: tune::fuse_war(), rec_up: tune::rec_up(),
            spike_snap: tune::spike_snap(), const_snap: tune::const_snap(),
            mirror_mode: resident::mirror_mode(),
            run_cross_orders: tune::run_cross() == 3 && tune::rc3_label() == 3,
            lane, r2: tune::r2(), slot_rep: tune::slot_rep(),
            late_allowed: lane && !verifying && !callers && !slow && !watching && !census
                && (!timing || LAPS_MODE.load(Relaxed) == LAPS_SAMPLED),
            memo_allowed: !slow && (!callers || fe2::callers_keep_memo()) && (!census || callers),
            page_allowed: lane && !watching,
            rep_allowed: !watching && !census && !page_check && !callers && !slow
                && !verifying && !timing && !crate::gpu::runcensus::active(),
        }
    }

    fn check(self, recorder: bool) -> Result<(), Refusal> {
        if !self.fe2 {
            return Err(Refusal::Fe2Off);
        }
        for (bad, name) in [
            (self.late_place != 2, "late_place"), (self.fuse_war != 0, "fuse_war"),
            (self.rec_up != 0, "rec_up"), (self.spike_snap != 0, "spike_snap"),
            (self.const_snap != 0, "const_snap"), (self.r2_check, "r2_check"),
            (self.img_once != 2, "img_once"), (recorder, "rec2"),
            (self.mirror_mode, "mirror_mode"), (self.run_cross_orders, "run_cross"),
        ] {
            if bad {
                return Err(Refusal::Config(name));
            }
        }
        Ok(())
    }
}

pub(in crate::gpu) struct PlacementWalk {
    config: PlaceConfig,
    batch: u64,
    map_gen: u64,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum PlacementKind {
    Index,
    Vertex { slot: Option<usize>, written: bool, sized: bool },
}

type Range = (u64, u64); // [lo, hi)
type Binding = (vk::Buffer, u64, u64); // buffer, offset, available bytes

#[derive(Clone, Copy)]
enum Update {
    Memo,
    Late(Range),
    Lean(Range),
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Placement {
    pub binding: Binding,
    want: u32,
    update: Update,
}

impl Exec {
    pub(in crate::gpu) fn w_config(&self, config: PlaceConfig) -> Result<(), Refusal> { config.check(self.rec2) }

    pub(super) fn w_sync_batch(&self) { w::batch(self.batch_count, self.recording); }

    pub(in crate::gpu) fn w_batch(&self) -> u64 { self.batch_count }

    pub(in crate::gpu) fn w_batch_open(&self) -> bool { self.placement_batch_open() }

    pub(in crate::gpu) fn w_begin(&mut self) -> Result<bool, crate::gpu::native_pass::rres_w::Reason> {
        use crate::gpu::native_pass::rres_w::Reason;
        if self.recording { return Ok(false); }
        // Old begin may grow the slot vector, wait for release, apply parked
        // work, or take defer::FREE's blocking lock. Only move a ready begin.
        let deferred_lists = crate::gpu::vk::defer::wanted(if self.deferred { 4 } else { 1 });
        if self.stopped || self.held || self.past || self.rec2 || self.compute_cp || self.parked != 0
            || deferred_lists || self.slots.get(self.cur).is_none_or(|slot| slot.seq != 0)
        {
            return Err(Reason::BeginBusy);
        }
        self.begin();
        if self.placement_batch_open() { Ok(true) } else { Err(Reason::Batch) }
    }

    fn placement_batch_open(&self) -> bool {
        self.recording && !self.stopped && self.open_gen.load(Relaxed) != u64::MAX
    }

    pub(in crate::gpu) fn begin_place_try(&self, config: PlaceConfig) -> Result<PlacementWalk, Refusal> {
        config.check(self.rec2)?;
        if !self.placement_batch_open() {
            return Err(Refusal::Batch);
        }
        if mem::repaged_pending() {
            return Err(Refusal::Busy("repaged"));
        }
        Ok(PlacementWalk { config, batch: self.batch_count, map_gen: mem::MAP_GEN.load(Acquire) })
    }

    /// The owner calls this for each distinct placement. All answers are dry.
    pub(in crate::gpu) fn place_try(&self, walk: &PlacementWalk, kind: PlacementKind, base: u64, size: u64) -> Result<Placement, Refusal> {
        if self.batch_count != walk.batch || !self.placement_batch_open() {
            return Err(Refusal::Batch);
        }
        if mem::MAP_GEN.load(Acquire) != walk.map_gen {
            return Err(Refusal::MapMoved);
        }
        let index = matches!(kind, PlacementKind::Index);
        match kind {
            PlacementKind::Vertex { written: true, .. } => return Err(Refusal::BufferPlace("written")),
            PlacementKind::Vertex { sized: false, .. } => return Err(Refusal::BufferPlace("unsized")),
            _ => {}
        }
        if size == 0 || base.checked_add(size).is_none() {
            return Err(Refusal::BufferPlace("size"));
        }
        if !fe2::in_span(base, size) {
            return Err(Refusal::BufferPlace("span"));
        }
        match CP_WRITES.latest_try(&[(base, size)]) {
            Err(()) => return Err(Refusal::Busy("write_log")),
            Ok(Some(_)) if index => return Err(Refusal::IndexCpw),
            Ok(Some(_)) => return Err(Refusal::BufferCpw),
            Ok(None) => {}
        }
        if self.cpw_overlaps(base, size) {
            return Err(Refusal::BufferPlace("cpw"));
        }

        let ep = precache::epoch() as u32;
        let want = self.fe2_want(ep);
        let config = walk.config;
        if config.slot_rep == 2 && config.rep_allowed && !self.past_grow && self.rec_up == 0 {
            // place_binding sets late_ok for V#; place_index leaves it clear.
            let stamp = RepStamp {
                batch: self.batch_count, ep, want, map_gen: walk.map_gen, seq: self.slot_rep_gen,
                tune_gen: tune::generation(), flip: crate::gpu::frame_now() as u32,
                flags: self.held as u32 | (self.past as u32) << 1
                    | ((!index) as u32) << 3 | (self.deferred as u32) << 4 | (self.compute_cp as u32) << 5,
            };
            if index {
                if let Some(e) = self.ix_rep.filter(|e| {
                    base >= e.lo && base + size <= e.end.min(e.hi) && e.gens.is_some()
                        && config.lane && e.stamp == stamp && e.gens == memo_gens(e.lo, e.end - e.lo)
                }) {
                    return Ok(Placement { binding: (e.buf, base - MIRROR_BASE, e.hi - base), want, update: Update::Memo });
                }
            } else if !self.slot_rep_tab.is_empty() {
                let PlacementKind::Vertex { slot: Some(key), .. } = kind else {
                    return Err(Refusal::BufferPlace("slot_rep"));
                };
                let i = ((key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize % SLOT_REP_SLOTS;
                let e = self.slot_rep_tab[i];
                if e.kind != 0 && e.key == key && e.base == base && e.size == size && !e.written
                    && e.stamp == stamp && e.gens == memo_gens(base, size)
                {
                    return Ok(Placement { binding: e.result, want, update: Update::Memo });
                }
            }
        }

        let late_miss = if index {
            "memo_miss"
        } else {
            match self.late_answer_try(walk, base, size, want) {
                Ok(answer) => return Ok(answer),
                Err(reason) => reason,
            }
        };
        if self.past_grow || !config.memo_allowed {
            return Err(Refusal::BufferPlace(late_miss));
        }
        let set = place_memo_set(base, size, false);
        if let Some(i) = self.place_memo_way(set, base, size, false) {
            let m = self.place_memo[i];
            if m.batch == walk.batch && m.ep == ep && m.want == want && m.map_gen == walk.map_gen
                && (m.gens.is_none() || m.gens == memo_gens(base, size))
            {
                return Ok(Placement { binding: m.result, want, update: Update::Memo });
            }
        }
        if config.page_allowed && let Ok((lo, hi)) = pages(base, size) {
            let key = (walk.batch, ep, want, walk.map_gen);
            if self.pm_key == key && (lo..hi).step_by(PAGE as usize).all(|p| {
                let entry = self.page_memo[(p / PAGE) as usize & (PAGE_MEMO_SLOTS - 1)];
                entry.stamp == self.pm_gen && entry.page & !1 == p && entry.wgen == fe2::word_gen(p)
            }) && let Some((buffer, _)) = resident::mirror_buffer() {
                return Ok(Placement { binding: (buffer, base - MIRROR_BASE, hi - base), want, update: Update::Memo });
            }
            if let Ok((range, binding)) = readable_backing(config.r2, base, size)
                && fe2::quick_fine(lo, hi, want)
            {
                return Ok(Placement { binding, want, update: Update::Lean(range) });
            }
        }
        Err(Refusal::BufferPlace(late_miss))
    }

    fn late_answer_try(&self, walk: &PlacementWalk, base: u64, size: u64, want: u32) -> Result<Placement, &'static str> {
        if !walk.config.late_allowed || self.past_grow || self.held || self.past || self.rec_up != 0 {
            return Err("exec");
        }
        let (range, binding) = readable_backing(walk.config.r2, base, size)?;
        if !self.late.is_empty() && self.late_map_gen != walk.map_gen {
            return Err("map");
        }
        Ok(Placement { binding, want, update: Update::Late(range) })
    }

    pub(in crate::gpu) fn check_late_room(&self, answers: &[Placement]) -> Result<(), Refusal> {
        check_late_room(&self.late, answers)
    }

    /// Run the owner's disposition CAS between validation and the old writes.
    /// The callback performs only the CAS. All guest map publishers hold MEM,
    /// so MAP_GEN cannot move between its recheck and that CAS. Backing bits
    /// likewise stay fixed under the mirror's backing guard.
    pub(in crate::gpu) fn commit(&mut self, walk: &PlacementWalk, answers: &[Placement], claim: impl FnOnce() -> bool) -> Result<bool, Refusal> {
        if self.batch_count != walk.batch || !self.placement_batch_open() {
            return Err(Refusal::Batch);
        }
        self.check_late_room(answers)?;
        let _mapping = mem::MEM.try_lock().ok_or(Refusal::Busy("mapping"))?;
        check_commit_map(walk.map_gen, mem::MAP_GEN.load(Acquire), self.late.first().map(|_| self.late_map_gen))?;
        if mem::repaged_pending() {
            return Err(Refusal::Busy("repaged"));
        }
        resident::with_backing_try(|| {
            for answer in answers {
                if let Update::Late((lo, hi)) | Update::Lean((lo, hi)) = answer.update
                    && !resident::backed_try(lo, hi - lo)
                {
                    return Err(Refusal::BufferPlace("backed"));
                }
            }
            if !claim() {
                return Ok(false);
            }
            for answer in answers {
                if let Update::Late((lo, hi)) | Update::Lean((lo, hi)) = answer.update {
                    // Match the old hook's residency stamp while backing is retained.
                    resident::backed_now(lo, hi - lo);
                }
                apply(answer, &mut self.late, &mut self.late_seen, &mut self.late_map_gen, &mut self.fe2_min_want, walk.map_gen);
            }
            Ok(true)
        }).ok_or(Refusal::Busy("backing"))?
    }
}

fn pages(base: u64, size: u64) -> Result<Range, &'static str> {
    let lo = base & !(PAGE - 1);
    let hi = (base + size).next_multiple_of(PAGE);
    if hi - lo > PAGE_MEMO_RANGE * PAGE {
        return Err("size");
    }
    Ok((lo, hi))
}

fn readable_backing(r2: bool, base: u64, size: u64) -> Result<(Range, Binding), &'static str> {
    let (lo, hi) = pages(base, size)?;
    let end = base + size;
    // The same grid answer as rg_readable with the blocking diagnostic off.
    if !r2 || (end - 1) >> 16 > (base >> 16) + 64 || mem::rg_table(base, end) != Some(true) {
        return Err("read");
    }
    let (buffer, _) = resident::mirror_buffer().ok_or("backed")?;
    if !resident::backed_try(lo, hi - lo) {
        return Err("backed");
    }
    Ok(((lo, hi), (buffer, base - MIRROR_BASE, hi - base)))
}

fn check_late_room(late: &Vec<Range>, answers: &[Placement]) -> Result<(), Refusal> {
    let pending = answers.iter().filter(|a| matches!(a.update, Update::Late(_))).count();
    if pending > late.capacity() - late.len() {
        return Err(Refusal::LateRoom);
    }
    Ok(())
}

fn check_commit_map(expected: u64, current: u64, late_map: Option<u64>) -> Result<(), Refusal> {
    if current != expected || late_map.is_some_and(|generation| generation != expected) {
        return Err(Refusal::MapMoved);
    }
    Ok(())
}

fn apply(answer: &Placement, late: &mut Vec<Range>, seen: &mut [Range; 64], late_map_gen: &mut u64, min_want: &mut u32, map_gen: u64) {
    if let Update::Late(range) = answer.update {
        late_append(late, seen, late_map_gen, range, || map_gen);
    }
    *min_want = (*min_want).min(answer.want);
}

fn late_slot((lo, hi): Range) -> usize {
    (((lo >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (hi >> 12).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)) >> 58) as usize
}

pub(super) fn late_append(late: &mut Vec<Range>, seen: &mut [Range; 64], late_map_gen: &mut u64, range: Range, map_gen: impl FnOnce() -> u64) -> bool {
    let slot = late_slot(range);
    if seen[slot] == range {
        return false;
    }
    seen[slot] = range;
    if late.is_empty() {
        *late_map_gen = map_gen();
    }
    late.push(range);
    true
}

/// Each interval carries the index of its first range in the sorted list.
pub(super) fn late_intervals(late: &[Range]) -> Vec<(u64, u64, usize)> {
    let mut intervals: Vec<(u64, u64, usize)> = Vec::with_capacity(late.len().min(64));
    for (i, &(a, b)) in late.iter().enumerate() {
        match intervals.last_mut() {
            Some(l) if a <= l.1 && b.max(l.1) - l.0 <= 256 * PAGE => l.1 = l.1.max(b),
            _ => intervals.push((a, b, i)),
        }
    }
    intervals
}
