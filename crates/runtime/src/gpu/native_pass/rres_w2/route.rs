use std::fmt::Write as _;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{Acquire, Relaxed};
use std::{cell::RefCell, sync::Arc};

use super::{EPOCH, LOCAL, Reopen, Score};

macro_rules! names {
    ($name:ident, $all:ident, $($id:ident => $text:literal),+ $(,)?) => {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[repr(usize)]
        pub(in crate::gpu) enum $name { $($id),+ }
        const $all: &[&str] = &[$($text),+];
    };
}
names!(Route, ROUTES,
    CopyKernel => "copy_kernel_snapshot", Listed => "listed_snapshot", Spike => "spike_snapshot",
    Constant => "constant_snapshot", Repeat => "repeat_reuse", Slot => "slot_reuse",
    LastIndex => "last_index", Late => "late", ExactMemo => "exact_memo", PageMemo => "page_memo",
    Quick => "quick", SharedRun => "shared_run", Full => "full_fe2", Mirror => "mirror_mode",
    Home => "home", ResidentBind => "resident_bind", ResidentShadow => "resident_shadow",
    Tiny => "tiny_snapshot", Data => "data_snapshot", IndexSnapshot => "index_snapshot",
    BatchCopy => "batch_start_copy", PreCopy => "pre_copy", Mapped => "mapped_span",
    Clipped => "mapped_clipped", Unimportable => "unimportable_snapshot_64k", Dummy => "dummy",
    Null => "hw_bounds_null", Unmapped => "unmapped", Stopped => "stopped",
    UploadFailed => "upload_failed", Unknown => "unknown",
);
names!(Call, CALLS, Begin => "begin", Binding => "place_binding", Home => "home_bind", Index => "place_index");
const OUTCOMES: [&str; 5] = ["called", "ok", "miss", "selected", "refused"];
const SOURCES: [&str; 3] = ["preflight", "old_attempt", "old_bound"];
pub(in crate::gpu) const VERTEX: usize = 0;
pub(in crate::gpu) const INDEX: usize = 1;

names!(ExtraRefusal, EXTRA,
    PairWaysFull => "resolver_busy:store_pair_ways",
    StoreMissing => "resolver_store_id_missing", StoreUnsealed => "resolver_store_id_unsealed",
    PlanMissing => "resolver_resource_plan_missing", PlanUnsealed => "resolver_resource_plan_unsealed",
    ImageCacheBusy => "resolver_busy:clear_images", ClearOverwrite => "clear_overwrite_pending",
    ClearPending => "clear_pending", ClearAliased => "clear_aliased", ClearSubstitution => "clear_substitution", ClearUnknown => "clear_unproven",
    Fallback => "resolver_fallback_unproven", UnimportableSnapshot => "resolver_buffer_snapshot_needed:unimportable_64k",
    Card => "index_card_path", Address => "resolver_address_path", Begin => "resolver_begin_unproven",
    Late => "resolver_late_unproven", Upload => "resolver_upload_failed", Capacity => "defer_capacity",
    Shadow => "resolver_shadow_moved", Full => "resolver_full_range_unproven", Index => "index_effective_address",
    IndexSnapshot => "resolver_buffer_snapshot_needed:index_snapshot",
    BatchCopy => "resolver_buffer_snapshot_needed:batch_start_copy",
    DataSnapshot => "resolver_buffer_snapshot_needed:data_snapshot", TinySnapshot => "resolver_buffer_snapshot_needed:tiny_snapshot",
    PreCopy => "resolver_buffer_snapshot_needed:pre_copy", Constant => "resolver_buffer_snapshot_needed:constant_snapshot",
    Spike => "resolver_buffer_snapshot_needed:spike_snapshot",
);
const REASONS: usize = super::super::rres_w::REASONS.len() + EXTRA.len();
const _: () = assert!(REASONS <= u128::BITS as usize);

const BEGIN_LIMIT: usize = 512;
const BEGIN_PROBES: usize = 16;
const BEGIN_RESULTS: [&str; 5] = [
    "recorded",
    "driver_ok",
    "driver_error",
    "merged",
    "unobserved",
];

struct BeginCell {
    key: AtomicU64,
    counts: [AtomicU64; BEGIN_RESULTS.len()],
}
impl BeginCell {
    const fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            counts: [const { AtomicU64::new(0) }; BEGIN_RESULTS.len()],
        }
    }
}

pub(super) struct Counts {
    calls: [[AtomicU64; CALLS.len()]; 2],
    route: [[[[AtomicU64; OUTCOMES.len()]; ROUTES.len()]; SOURCES.len()]; 2],
    first: [AtomicU64; REASONS],
    any: [AtomicU64; REASONS],
    begin: [BeginCell; BEGIN_LIMIT],
    begin_lost: AtomicU64,
}
impl Default for Counts {
    fn default() -> Self {
        Self {
            calls: [const { [const { AtomicU64::new(0) }; CALLS.len()] }; 2],
            route: [const {
                [const { [const { [const { AtomicU64::new(0) }; OUTCOMES.len()] }; ROUTES.len()] };
                    SOURCES.len()]
            }; 2],
            first: [const { AtomicU64::new(0) }; REASONS],
            any: [const { AtomicU64::new(0) }; REASONS],
            begin: [const { BeginCell::new() }; BEGIN_LIMIT],
            begin_lost: AtomicU64::new(0),
        }
    }
}

impl Counts {
    pub(super) fn refused(&self, first: super::super::rres_w::Reason) {
        self.first[first as usize].fetch_add(1, Relaxed);
        self.any[first as usize].fetch_add(1, Relaxed);
    }

    #[allow(dead_code)] // consumed when a checked preflight can move operations
    pub(super) fn extra(&self, reason: ExtraRefusal, first: bool) {
        let i = super::super::rres_w::REASONS.len() + reason as usize;
        if first {
            self.first[i].fetch_add(1, Relaxed);
        }
        self.any[i].fetch_add(1, Relaxed);
    }

    fn begin_result(&self, key: u64, outcome: usize) {
        let slot = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - BEGIN_LIMIT.ilog2())) as usize;
        for step in 0..BEGIN_PROBES {
            let cell = &self.begin[(slot + step) & (BEGIN_LIMIT - 1)];
            let present = cell.key.load(Relaxed);
            if present == key
                || present == 0
                    && match cell.key.compare_exchange(0, key, Relaxed, Relaxed) {
                        Ok(_) => true,
                        Err(published) => published == key,
                    }
            {
                cell.counts[outcome].fetch_add(1, Relaxed);
                return;
            }
        }
        self.begin_lost.fetch_add(1, Relaxed);
    }

    pub(super) fn render(&self, out: &mut String, view: &str, matched: u64, reconciled: bool) {
        let load = |c: &AtomicU64| c.load(Acquire);
        for (owner, row) in ["preflight", "old_draw"].into_iter().zip(&self.calls) {
            for (function, calls) in CALLS.iter().zip(row) {
                let calls = load(calls);
                let _ = writeln!(
                    out,
                    "NPASS RRES_CALL label=W2 view={view} owner={owner} function={function} calls={calls}"
                );
            }
        }
        for (kind, counters) in ["vertex", "index"].into_iter().zip(&self.route) {
            for (source, counters) in SOURCES.into_iter().zip(counters) {
                for (route, counters) in ROUTES.iter().zip(counters) {
                    for (outcome, count) in OUTCOMES.into_iter().zip(counters) {
                        let n = load(count);
                        if n == 0 && (source != "old_attempt" || !matches!(outcome, "ok" | "miss"))
                        {
                            continue;
                        }
                        let _ = writeln!(
                            out,
                            "NPASS RRES_ROUTE label=W2 view={view} kind={kind} source={source} route={route} outcome={outcome} count={n}"
                        );
                    }
                }
            }
        }
        let reasons = super::super::rres_w::REASONS
            .iter()
            .map(|r| r.name())
            .chain(EXTRA.iter().copied());
        for (i, reason) in reasons.enumerate() {
            for (count, members) in [("first", load(&self.first[i])), ("any", load(&self.any[i]))] {
                if reconciled {
                    let share = members as f64 / matched as f64;
                    let _ = writeln!(
                        out,
                        "NPASS RRES_REFUSE label=W2 view={view} reason={reason} count={count} members={members} share_of_matched_members={share:.6}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "NPASS RRES_REFUSE label=W2 view={view} reason={reason} count={count} members={members} share_of_matched_members=unavailable"
                    );
                }
            }
        }
        for cell in &self.begin {
            let Some(key) = load(&cell.key).checked_sub(1) else {
                continue;
            };
            let buffer = if key & 1 == 0 { "main" } else { "prologue" };
            let mode = if key & 2 == 0 { "direct" } else { "deferred" };
            let requested = (key >> 2) & 0xffff;
            let selected = key >> 18;
            for (result, count) in BEGIN_RESULTS.into_iter().zip(&cell.counts) {
                let n = load(count);
                if n != 0 {
                    let _ = writeln!(
                        out,
                        "NPASS RRES_BEGIN label=W2 view={view} buffer={buffer} requested_slot={requested} selected_slot={selected} mode={mode} result={result} count={n}"
                    );
                }
            }
        }
        let lost = load(&self.begin_lost);
        if lost != 0 {
            let _ = writeln!(
                out,
                "NPASS RRES_BEGIN label=W2 view={view} buffer=unknown requested_slot=unknown selected_slot=unknown mode=unknown result=unobserved count={lost}"
            );
        }
    }
}

fn for_member(f: impl FnOnce(&Arc<Score>)) {
    if EPOCH.load(Relaxed) == 0 {
        return;
    }
    LOCAL.with_borrow(|local| {
        if let Some(r) = local
            && r.packet.2
            && r.part.as_ref().is_some_and(|p| p.at == r.packet.0)
        {
            f(&r.score);
        }
    });
}

#[inline]
pub(in crate::gpu) fn call(call: Call) {
    for_member(|s| {
        s.routes.calls[1][call as usize].fetch_add(1, Relaxed);
    });
}

#[inline]
pub(in crate::gpu) fn attempted(kind: usize, route: Route, ok: bool) {
    for_member(|s| {
        let row = &s.routes.route[kind][1][route as usize];
        row[0].fetch_add(1, Relaxed);
        row[if ok { 1 } else { 2 }].fetch_add(1, Relaxed);
    });
}

#[inline]
pub(in crate::gpu) fn attempt<T>(kind: usize, route: Route, result: Option<T>) -> Option<T> {
    attempted(kind, route, result.is_some());
    result
}

#[inline]
pub(in crate::gpu) fn selected(kind: usize, route: Route) {
    for_member(|s| {
        s.routes.route[kind][2][route as usize][3].fetch_add(1, Relaxed);
    });
}

pub(in crate::gpu) fn early(
    copy: bool,
    listed: bool,
    spike: bool,
    constant: bool,
) -> Option<Route> {
    if copy {
        Some(Route::CopyKernel)
    } else if listed {
        Some(Route::Listed)
    } else if spike {
        Some(Route::Spike)
    } else if constant {
        Some(Route::Constant)
    } else {
        None
    }
}

pub(in crate::gpu) struct BeginTicket {
    score: Arc<Score>,
    key: u64,
    cb: u64,
    reopen: Option<Reopen>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu) enum BeginObservation {
    Unconfirmed,
    Direct,
    Deferred(Reopen),
}

struct BeginState {
    ticket: Option<BeginTicket>,
    // Once the shim takes the ticket, this identifies its admitted receipt
    // for the recording-side acknowledgement in begin_result.
    reopen: Option<Reopen>,
}

impl BeginState {
    const EMPTY: Self = Self { ticket: None, reopen: None };
}

thread_local! { static BEGIN: RefCell<BeginState> = const { RefCell::new(BeginState::EMPTY) }; }

pub(in crate::gpu) fn begin_issue(
    requested: usize,
    selected: usize,
    prologue: bool,
    cb: u64,
    batch: u64,
) -> bool {
    let epoch = EPOCH.load(Relaxed);
    if epoch == 0 {
        return false;
    }
    LOCAL.with_borrow(|local| {
        let Some(r) = local.as_ref().filter(|r| r.score.epoch == epoch) else {
            return false;
        };
        let on_member = r.packet.2 && r.part.as_ref().is_some_and(|p| p.at == r.packet.0);
        if !on_member && (prologue || r.close.is_none()) {
            return false;
        }
        let key = 1 + ((selected as u64) << 18 | (requested as u64) << 2 | u64::from(prologue));
        BEGIN.replace(BeginState {
            ticket: Some(BeginTicket { score: r.score.clone(), key, cb, reopen: None }),
            reopen: if prologue { None } else { r.pending_reopen(batch) },
        });
        true
    })
}

pub(in crate::gpu) fn begin_result(ok: bool) -> BeginObservation {
    let BeginState { ticket, reopen } = BEGIN.replace(BeginState::EMPTY);
    if let Some(ticket) = ticket
        && ticket.score.epoch == EPOCH.load(Relaxed)
    {
        let cb = ticket.cb;
        ticket.played(cb, Some(ok));
        if ok { BeginObservation::Direct } else { BeginObservation::Unconfirmed }
    } else if ok && let Some(reopen) = reopen.filter(|r| r.epoch == EPOCH.load(Relaxed)) {
        BeginObservation::Deferred(reopen)
    } else {
        BeginObservation::Unconfirmed
    }
}

pub(in crate::gpu) fn deferred_begin(cb: u64) -> Option<BeginTicket> {
    let epoch = EPOCH.load(Relaxed);
    if epoch == 0 {
        return None;
    }
    BEGIN.with_borrow_mut(|current| {
        let mut ticket = current.ticket.take_if(|ticket| ticket.cb == cb && ticket.score.epoch == epoch)?;
        current.reopen = current.reopen.filter(|reopen| ticket.score.admit_begin(*reopen));
        ticket.reopen = current.reopen;
        ticket.key += 2;
        ticket.score.routes.begin_result(ticket.key, 0);
        Some(ticket)
    })
}

impl BeginTicket {
    pub(in crate::gpu) fn played(mut self, cb: u64, ok: Option<bool>) {
        let outcome = match ok {
            Some(true) => 1,
            Some(false) => 2,
            None => 4,
        };
        self.score.routes.begin_result(self.key, outcome);
        if let Some(reopen) = self.reopen.take() {
            self.score.settle_begin(reopen, if cb == self.cb { ok } else { None });
        }
    }
}

impl Drop for BeginTicket {
    fn drop(&mut self) {
        if let Some(reopen) = self.reopen.take() {
            self.score.settle_begin(reopen, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rres_w2_early_snapshot_order_matches_overlapping_predicates() {
        assert_eq!(early(true, true, true, true), Some(Route::CopyKernel));
        assert_eq!(early(false, true, true, true), Some(Route::Listed));
        assert_eq!(early(false, false, true, true), Some(Route::Spike));
        assert_eq!(early(false, false, false, true), Some(Route::Constant));
    }

    #[test]
    fn rres_w2_deferred_recording_does_not_count_as_driver_success() {
        let score = Arc::new(Score::default());
        // Requested slot 7, the old fallback selected slot zero.
        let key = 1 + (7 << 2) + 2;
        let ticket = BeginTicket {
            score: score.clone(),
            key,
            cb: 1,
            reopen: None,
        };
        score.routes.begin_result(key, 0);
        ticket.played(1, Some(false));
        let mut out = String::new();
        score.routes.render(&mut out, "6", 0, false);
        assert!(
            out.contains("requested_slot=7 selected_slot=0 mode=deferred result=recorded count=1")
        );
        assert!(out.contains(
            "requested_slot=7 selected_slot=0 mode=deferred result=driver_error count=1"
        ));
        assert!(!out.contains("mode=deferred result=driver_ok"));
    }
}
