//! The C2 consumer borrows the same sealed payload that Begin validated.

use super::*;
use crate::gpu::native_pass::direct::counts::{C2Phase, C2Price, C2Prices, C2Summary};
use crate::gpu::native_pass::direct::{part::{self, Refusal, RuntimeRoute, Tag}, record::DrawWords};
use crate::gpu::vk::defer;
use std::ops::Range;

pub(super) struct Part<'a> {
    pub(super) tag: Tag,
    walk: &'a Walk,
    view: MemberView<'a>,
    pub(super) ordinals: Range<usize>,
}

impl<'a> Part<'a> {
    pub(super) fn from_hit(hit: &DrawHit<'a>, recording: u64, to: u64) -> Option<Self> {
        let view = hit.pool.view(hit.walk);
        let first = hit.hint.member;
        let to = to.min(hit.sealed.span.walk.bytes.end);
        let end = view.partition(|member| member.draw < to);
        (first < end).then_some(Self {
            tag: Tag { slot: hit.hint.slot, serial: hit.walk.serial, recording },
            walk: hit.walk, view, ordinals: first..end,
        })
    }

    pub(super) fn member(&self, index: usize) -> Option<(&Member, &Run, DrawWords)> {
        if !self.ordinals.contains(&index) { return None; }
        let member = self.view.member(index)?;
        let words = member.settled.and(member.record).ok()?;
        let run = self.view.run_of(member)?;
        Some((member, run, DrawWords(words)))
    }
}

static RECORDINGS: AtomicU64 = AtomicU64::new(1);

// C2W_ROOM counters, by slot. The first eight add up over recorders, the last two keep the largest.
const ROOM_PARTS: usize = 0;
const ROOM_MEMBERS: usize = 1;
const ROOM_UNHELD: usize = 2;
const ROOM_SHORT: usize = 3;
const ROOM_UNKNOWN: usize = 4;
const ROOM_OPS_SUM: usize = 5;
const ROOM_RESERVED: usize = 6;
const ROOM_HELD: usize = 7;
const ROOM_OPS_MAX: usize = 8;
const ROOM_WORDS_MAX: usize = 9;
const ROOM_SUMS: usize = ROOM_OPS_MAX;
const ROOM_SLOTS: usize = 10;

/// Early closes of a part by reason: parts and old members, at and after the recording start.
const CLOSE_CELLS: usize = 4;

#[derive(Clone, Copy, Default)]
struct Row {
    parts: u64,
    members: u64,
    start_parts: u64,
    start_members: u64,
    first_rva: u32,
}

pub(super) struct Local {
    recording: u64,
    decision: Option<(Tag, usize, Option<Refusal>, bool)>,
    opening: [Row; Refusal::ALL.len()],
    room: [u64; ROOM_SLOTS],
    closing: [[u64; CLOSE_CELLS]; Refusal::ALL.len()],
    price: C2Price,
    pub(super) c3: c3::Local,
}

impl Local {
    pub(super) fn new() -> Self {
        Self { recording: RECORDINGS.fetch_add(1, Relaxed), decision: None,
            opening: [Row::default(); Refusal::ALL.len()], room: [0; ROOM_SLOTS],
            closing: [[0; CLOSE_CELLS]; Refusal::ALL.len()], price: C2Price::new(true), c3: Default::default() }
    }

    /// The room decision of a part that reached it: refused by name before P3, with the counts that size it.
    fn room_decision(&mut self, members: usize) -> Refusal {
        let ready = defer::native_ready();
        let snap = if ready { defer::native_snapshot() } else { None };
        let reason = part::room_open(members, snap, ready);
        self.note_room(reason, members);
        reason
    }

    fn note_room(&mut self, reason: Refusal, members: usize) {
        let need = part::ops_need(members) as u64;
        let room = &mut self.room;
        room[ROOM_PARTS] += 1;
        room[ROOM_MEMBERS] += members as u64;
        room[match reason { Refusal::Unheld => ROOM_UNHELD, Refusal::DeferRoomShort => ROOM_SHORT, _ => ROOM_UNKNOWN }] += 1;
        room[ROOM_OPS_SUM] += need;
        room[ROOM_OPS_MAX] = room[ROOM_OPS_MAX].max(need);
        room[ROOM_WORDS_MAX] = room[ROOM_WORDS_MAX].max(part::words_known(members) as u64);
    }

    /// A reservation was made for a part (P3 and P7 call this; no part reserves before them).
    #[allow(dead_code)]
    fn note_reserved(&mut self) { self.room[ROOM_RESERVED] += 1; }

    /// A member's claim passed its hold.
    #[allow(dead_code)]
    fn note_held(&mut self) { self.room[ROOM_HELD] += 1; }

    /// A part closed early by `reason` (`Prepared::early_close`), once, with the members left old.
    #[allow(dead_code)]
    fn close_early(&mut self, reason: Refusal, start: bool, members_old: u64) {
        let row = &mut self.closing[reason as usize];
        let at = 2 * usize::from(start);
        row[at] += 1;
        row[at + 1] += members_old;
    }

    pub(super) fn recording(&self) -> u64 { self.recording }

    fn note_existing(&mut self, hint: DrawHint) -> bool {
        let Some((tag, member, reason, start)) = self.decision else { return false; };
        if tag.slot != hint.slot || tag.serial != hint.serial { return false; }
        if hint.member > member {
            if let Some(reason) = reason {
                let row = &mut self.opening[reason as usize];
                row.members += 1;
                row.start_members += u64::from(start);
            }
            self.decision = Some((tag, hint.member, reason, start));
        }
        true
    }

    fn refuse(&mut self, part: &Part<'_>, reason: Refusal, start: bool) {
        let row = &mut self.opening[reason as usize];
        row.parts += 1;
        row.start_parts += u64::from(start);
        if row.first_rva == 0 { row.first_rva = part.walk.caller_rva; }
        row.members += 1;
        row.start_members += u64::from(start);
        self.decision = Some((part.tag, part.ordinals.start, Some(reason), start));
    }

    pub(super) fn fold(&self, totals: &Totals) {
        totals.matched.fetch_add(self.c3.old_entries, Relaxed);
        totals.price.fold(&self.price);
        for (slot, (total, count)) in totals.room.iter().zip(self.room).enumerate() {
            if count == 0 { continue; }
            if slot < ROOM_SUMS { total.fetch_add(count, Relaxed); } else { total.fetch_max(count, Relaxed); }
        }
        for (total, row) in totals.closing.iter().zip(self.closing) {
            for (cell, count) in total.iter().zip(row) {
                if count != 0 { cell.fetch_add(count, Relaxed); }
            }
        }
        for (total, row) in totals.rows.iter().zip(self.opening) {
            if row.members == 0 { continue; }
            for (cell, count) in total[..4].iter().zip([row.parts, row.members, row.start_parts, row.start_members]) {
                cell.fetch_add(count, Relaxed);
            }
            let _ = total[4].compare_exchange(0, u64::from(row.first_rva), Relaxed, Relaxed);
        }
    }
}

pub(super) struct Totals {
    rows: [[AtomicU64; 5]; Refusal::ALL.len()],
    room: [AtomicU64; ROOM_SLOTS],
    closing: [[AtomicU64; CLOSE_CELLS]; Refusal::ALL.len()],
    matched: AtomicU64,
    price: C2Prices,
}

impl Totals {
    pub(super) const fn new() -> Self {
        Self { rows: [const { [const { AtomicU64::new(0) }; 5] }; Refusal::ALL.len()],
            room: [const { AtomicU64::new(0) }; ROOM_SLOTS],
            closing: [const { [const { AtomicU64::new(0) }; CLOSE_CELLS] }; Refusal::ALL.len()],
            matched: AtomicU64::new(0), price: C2Prices::new() }
    }

    pub(super) fn c3_refusals(&self, out: &mut String, label: &str) -> u64 {
        let mut total = 0;
        for &reason in Refusal::ALL {
            let [parts, members, start_parts, start_members, first_rva] =
                self.rows[reason as usize].each_ref().map(|cell| cell.load(Relaxed));
            total += parts;
            let name = reason.name();
            let [closed_parts, closed_old, closed_start_parts, closed_start_old] =
                self.closing[reason as usize].each_ref().map(|cell| cell.load(Relaxed));
            let guard = matches!(reason, Refusal::Root | Refusal::DepthClip | Refusal::Viewport | Refusal::BiasClamp | Refusal::ShaderControl);
            for (start, parts, members, closed, old) in [
                (0, parts.saturating_sub(start_parts), members.saturating_sub(start_members), closed_parts, closed_old),
                (1, start_parts, start_members, closed_start_parts, closed_start_old),
            ] {
                let fault = u8::from(guard && start == 1 && parts != 0);
                let _ = writeln!(out, "NPASS C3_REFUSED label={label} phase=open reason={name} walks=0 parts={parts} members={members} at_recording_start={start} parts_at_recording_start={} first_rva={first_rva:#x} chunk_state_fault={fault}", parts * start);
                let _ = writeln!(out, "NPASS C3 label={label} part_closed_early={closed} reason={name} at_recording_start={start} parts={closed} members_old={old}");
            }
        }
        total
    }

    /// The room decision census. Every part that reached it is refused by name before P3.
    fn render_room(&self, out: &mut String, label: &str, view: Option<u32>) {
        let [parts, members, unheld, short, unknown, ops_sum, reserved, held, ops_max, words_max] =
            self.room.each_ref().map(|cell| cell.load(Relaxed));
        let closed: u64 = self.closing.iter().map(|row| row[0].load(Relaxed) + row[2].load(Relaxed)).sum();
        let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
        let _ = writeln!(out, "NPASS C2W_ROOM label={label} view={view} parts={parts} members={members} unheld={unheld} room_short={short} room_unknown_p3={unknown} ops_need_max={ops_max} ops_need_sum={ops_sum} words_known_max={words_max} words_need=unavailable:p3_plan gap_allowance=0 reserved_parts={reserved} held_claims={held} closed_early={closed}");
    }

    fn render_c2(&self, out: &mut String, label: &str, price: &C2Summary, hz: u64, pair: f64) {
        let matched = self.matched.load(Relaxed);
        for &reason in Refusal::ALL {
            let [parts, members, start_parts, start_members, first_rva] =
                self.rows[reason as usize].each_ref().map(|cell| cell.load(Relaxed));
            let name = reason.name();
            let _ = writeln!(out, "NPASS C2_REFUSE label={label} phase=open reason={name} parts={parts} members={members} start_parts={start_parts} start_members={start_members} first_rva={first_rva:#x}");
        }
        for reason in super::super::rres_w::REASONS {
            let name = reason.name();
            if name.starts_with("resolver_") && !Refusal::ALL.iter().any(|reason| reason.name() == name) {
                let _ = writeln!(out, "NPASS C2_REFUSE label={label} phase=open reason={name} parts=0 members=0 start_parts=0 start_members=0 first_rva=0x0");
            }
        }
        let work = price.work;
        let wait = price.sync_wait_us(hz, pair);
        let _ = writeln!(out, "NPASS C2 label={label} arm=2 matched={matched} prepared_parts={} split_draws={} sync_waited_parts={} sync_wait_us={wait:.3}", work.prepared, work.emitted, work.sync_waited);
    }
}

pub(super) fn render(out: &mut String, label: &str, view: Option<u32>, flips: u64, pair: f64,
    score: Option<&c3::Score>,
) {
    let Some(score) = score else { return; };
    let totals = &score.opening;
    let price = C2Summary::collect(Some(&totals.price), pair);
    let hz = crate::gpu::flightrec::frequency_hz();
    totals.render_c2(out, label, &price, hz, pair);
    let (old_draw_in_owned, replay_after_emit) = score.redraw_counts();
    report_price_and_smoke(out, label, flips, hz, pair, &price, old_draw_in_owned, replay_after_emit);
    use super::super::direct::{counts::default_line, record::LINE_WIDTH_DEFAULT};
    let _ = writeln!(out, "{}", default_line(LINE_WIDTH_DEFAULT));
    render_inputs(out, label, view, totals.matched.load(Relaxed));
    totals.render_room(out, label, view);
}

fn report_price_and_smoke(out: &mut String, label: &str, flips: u64, hz: u64, pair: f64, price: &C2Summary,
    old_draw_in_owned: u64, replay_after_emit: u64,
) {
    price.render_price(out, label, flips, hz, pair);
    let work = price.work;
    let family = if work.emitted > work.other { "ad8bc0:0" } else if work.other > 0 { "other" } else { "0" };
    let _ = writeln!(out, "NPASS C2_SMOKE label={label} flips={flips} split_draws={} owned_parts={} given_up={} emitted={} old_draw_in_owned={old_draw_in_owned} replay_after_emit={replay_after_emit} family={family} other={}", work.emitted, work.owned, work.given_up, work.emitted, work.other);
}

fn render_inputs(out: &mut String, label: &str, view: Option<u32>, matched: u64) {
    let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
    for (rows, reason) in [
        (&[28, 30, 31, 32, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52][..], "program_interface"),
        (&[29], "program_interface"),
        (&[66], "line_width_interval_unverified"),
        (&[77, 78, 80], "viewport_or_clip_unavailable"),
        (&[87], "live_bias_clamp_uncompared"),
        (&[90, 93, 94, 95, 96], "rendering_claim_unavailable"),
    ] {
        for &row in rows {
            let required = if matches!(row, 31..=32 | 39..=52) { "unavailable".to_owned() } else { matched.to_string() };
            let _ = writeln!(out, "NPASS C2_INPUT label={label} view={view} row={row} matched={matched} required={required} resolved=0 equal=0 different=0 non_use=0 missing={reason}:{matched}");
        }
    }
}

pub(in crate::gpu) fn issue_native(at: u64, to: u64, worker: bool, first_command: bool) -> RuntimeRoute {
    let Some(hint) = LOWER.with(|lower| lower.get().and_then(|draw| draw.draw_hint)) else { return RuntimeRoute::Old; };
    CURRENT.with_borrow_mut(|current| {
        if current.epoch != hint.epoch { return RuntimeRoute::Old; }
        let start = crate::gpu::flightrec::now();
        if let Some(local) = current.c2w.as_mut() && local.note_existing(hint) {
            local.c3.old_entries += 1;
            local.c3.time(2, start);
            return RuntimeRoute::Old;
        }
        let Some(origin) = &current.origin else { return RuntimeRoute::Old; };
        let Some(hit) = hinted_draw(origin, at, current.epoch, hint) else { return RuntimeRoute::Old; };
        let local = current.c2w.get_or_insert_with(|| Box::new(Local::new()));
        let Some(part) = Part::from_hit(&hit, local.recording, to) else {
            local.price.note(C2Phase::Preflight, crate::gpu::flightrec::now().saturating_sub(start));
            return RuntimeRoute::Old;
        };
        if hit.sealed.acceptance == c3::Acceptance::Legacy {
            local.decision = Some((part.tag, part.ordinals.start, None, worker && first_command));
            local.c3.old_entries += 1;
            local.price.note(C2Phase::Preflight, local.c3.time(1, start));
            return RuntimeRoute::Old;
        }
        // P3 supplies the word need, P7 the claim, SH actions and rendering.
        // Until both, a readable worker part stays old by name.
        let reason = if !worker { Refusal::MainCp }
            else if part.member(part.ordinals.start).is_none() { Refusal::MemberUnsettled }
            else { local.room_decision(part.ordinals.len()) };
        local.refuse(&part, reason, worker && first_command);
        local.c3.old_entries += 1;
        local.price.note(C2Phase::Preflight, local.c3.time(1, start));
        RuntimeRoute::Old
    })
}

pub(in crate::gpu) fn given_up() {
    CURRENT.with_borrow_mut(|current| {
        if let Some(local) = current.c2w.as_mut() { local.price.given_up(); }
    });
}

pub(in crate::gpu) fn old_attempt_stopped() {
    CURRENT.with_borrow_mut(|current| {
        if let Some(local) = &mut current.c2w { local.c3.stops += 1; }
    });
}

pub(in crate::gpu) fn skipped() {
    CURRENT.with_borrow_mut(|current| {
        current.c2w.get_or_insert_with(|| Box::new(Local::new())).c3.skipped += 1;
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::direct::{
        part::{self, ClearState, Identity, Preflight},
        record::{Family, SHADOW_WALK},
    };

    const TAG: Tag = Tag { slot: 7, serial: 4, recording: 3 };
    const ID: Identity = Identity { batch: 1, command_buffer: 2, rendering: 3, target: 4 };
    const CLEAR: ClearState = ClearState { substitutes_draw: false, pending: false };
    const FAMILY: Family = Family { rva: SHADOW_WALK, kind: 0, mask: 1, single_mask: true, draw_index: 0 };

    fn row<'a>(report: &'a str, prefix: &str) -> &'a str {
        let mut rows = report.lines().filter(|line| line.starts_with(prefix));
        let first = rows.next().expect("missing report row");
        assert!(rows.next().is_none(), "duplicate {prefix}");
        first
    }

    #[test]
    fn c2_price_and_smoke_count_a_prepared_part_that_issues() {
        fn clock() -> u64 {
            thread_local! { static TICKS: Cell<u64> = const { Cell::new(0) }; }
            TICKS.with(|ticks| { let start = ticks.get(); ticks.set(start + 10); start })
        }
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut local = Local::new();
        local.price = C2Price::with_clock(true, clock);
        let refused = part::preflight::<()>(TAG, FAMILY, 0..1, ID,
            ClearState { pending: true, ..CLEAR }, &mut local.price, |_| panic!("pending clear"));
        assert!(matches!(refused, Preflight::Refused(Refusal::ClearPending)));
        let Preflight::Prepared(mut ready) =
            part::preflight(TAG, FAMILY, 0..2, ID, CLEAR, &mut local.price, |price| {
                price.sync(|| ((), true));
                price.phase(C2Phase::Resolve, |_| ());
                Ok((ID, Some(())))
            })
        else { panic!("expected prepared part") };
        for member in 0..2 {
            assert_eq!(ready.issue(TAG, member, DrawWords([1, 1, 0, 0, 0]), &mut local.price, |_| Ok(()), || true,
                |_, _, price| {
                    if member == 0 {
                        price.phase(C2Phase::Bindings, |price| price.phase(C2Phase::State, |_| ()));
                    }
                }), RuntimeRoute::Issued);
            local.price.given_up();
        }
        local.price.phase(C2Phase::Close, |_| drop(ready));
        score.fold(&local);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert!(row(&out, "NPASS C2 label=N ").contains("prepared_parts=1 split_draws=2 sync_waited_parts=1"));
        let price = row(&out, "NPASS C2_PRICE label=N ");
        assert!(price.contains("draws=2 hits=9"));
        for field in ["preflight_hits=2", "sync_hits=1", "bindings_hits=1", "resolve_hits=1",
            "state_hits=1", "issue_hits=2", "close_hits=1", "threads=1", "timer_pair_ticks=1.000"]
        {
            assert!(price.split_whitespace().any(|word| word == field), "{price}");
        }
        let smoke = row(&out, "NPASS C2_SMOKE label=N ");
        assert!(smoke.contains("flips=32 split_draws=2 owned_parts=1 given_up=2 emitted=2"));
        assert!(smoke.ends_with("family=ad8bc0:0 other=0"));

        let summary = C2Summary::collect(Some(&score.opening.price), 1.0);
        out.clear();
        report_price_and_smoke(&mut out, "N", 32, 1_000_000_000, 1.0, &summary, 0, 0);
        let price = row(&out, "NPASS C2_PRICE label=N ");
        for field in ["preflight_ns=38.000", "sync_ns=9.000", "bindings_ns=19.000",
            "resolve_ns=9.000", "state_ns=9.000", "issue_ns=28.000", "close_ns=9.000",
            "timer_overhead_ns=9.000", "sync_wait_us=0.009", "largest_thread_us=0.004", "us_per_flip=0.004"]
        {
            assert!(price.split_whitespace().any(|word| word == field), "{price}");
        }
    }

    #[test]
    fn c2_off_omits_rows_and_never_calls_the_clock() {
        let mut price = C2Price::with_clock(false, || panic!("off clock read"));
        let Preflight::Prepared(mut ready) =
            part::preflight(TAG, FAMILY, 0..1, ID, CLEAR, &mut price, |price| {
                price.sync(|| ((), true));
                Ok((ID, Some(())))
            })
        else { panic!("expected prepared part") };
        assert_eq!(ready.issue(TAG, 0, DrawWords([1, 1, 0, 0, 0]), &mut price, |_| Ok(()), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        price.given_up();
        price.phase(C2Phase::Close, |_| drop(ready));
        let mut out = String::new();
        render(&mut out, "A", Some(6), 0, 5.0, None);
        assert!(out.is_empty());
        let prices = C2Prices::new();
        prices.fold(&price);
        let summary = C2Summary::collect(Some(&prices), 5.0);
        report_price_and_smoke(&mut out, "A", 0, 1, 5.0, &summary, 0, 0);
        for (kind, line) in [("C2_PRICE", row(&out, "NPASS C2_PRICE label=A ")),
            ("C2_SMOKE", row(&out, "NPASS C2_SMOKE label=A "))]
        {
            for word in line.split_whitespace().skip(3) {
                let (_, value) = word.split_once('=').unwrap_or_else(|| panic!("{kind}: {word}"));
                assert_eq!(value.parse::<f64>().unwrap(), 0.0, "{kind}: {word}");
            }
        }
    }

    #[test]
    fn room_decisions_and_early_closes_print_by_name() {
        use ash::vk::{self, Handle};
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut local = Local::new();
        for (reason, members) in [(Refusal::Unheld, 3), (Refusal::DeferRoomShort, 5), (Refusal::RoomUnknownP3, 7)] {
            local.note_room(reason, members);
        }
        // Outside a game nothing is installed, so a real decision is refused as unheld.
        assert_eq!(local.room_decision(4), Refusal::Unheld);
        local.note_reserved();
        local.note_held();
        // A part that issues member 0, then finds its batch changed before member 1's claim.
        defer::claim([vk::CommandBuffer::from_raw(0x81), vk::CommandBuffer::from_raw(0x82)]);
        let room = part::Room::reserve(ID, 5, 3, 32).unwrap();
        let Preflight::Prepared(mut ready) =
            part::preflight(TAG, FAMILY, 0..3, ID, CLEAR, &mut local.price, |_| Ok((ID, Some(room))))
        else { panic!("expected prepared part") };
        let live = |batch| part::Live { identity: Identity { batch, ..ID }, handles: 5, snap: defer::native_snapshot(), words_left: 8 };
        assert_eq!(ready.issue(TAG, 0, DrawWords([1, 1, 0, 0, 0]), &mut local.price, |r| r.hold(&live(1), 3, 0), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        assert_eq!(ready.issue(TAG, 1, DrawWords([1, 1, 0, 0, 0]), &mut local.price, |r| r.hold(&live(2), 3, 1),
            || panic!("claimed"), |_, _, _| panic!("emitted")), RuntimeRoute::Old);
        let reason = ready.early_close().unwrap();
        assert_eq!(reason, Refusal::RoomBatchChanged);
        local.close_early(reason, true, 2);
        let _ = defer::release();
        score.fold(&local);
        let mut out = String::new();
        score.opening.c3_refusals(&mut out, "N");
        let closed: Vec<_> = out.lines().filter(|line| line.starts_with("NPASS C3 label=N ") && !line.contains("part_closed_early=0 ")).collect();
        assert_eq!(closed, ["NPASS C3 label=N part_closed_early=1 reason=room_batch_changed at_recording_start=1 parts=1 members_old=2"]);
        assert!(out.contains("NPASS C3 label=N part_closed_early=0 reason=room_batch_changed at_recording_start=0 parts=0 members_old=0"));
        assert_eq!(out.lines().filter(|line| line.starts_with("NPASS C3 label=N ")).count(), 2 * Refusal::ALL.len());
        out.clear();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        let words = part::words_known(7);
        assert_eq!(row(&out, "NPASS C2W_ROOM "), format!("NPASS C2W_ROOM label=N view=6 parts=4 members=19 unheld=2 room_short=1 room_unknown_p3=1 ops_need_max=121 ops_need_sum={} words_known_max={words} words_need=unavailable:p3_plan gap_allowance=0 reserved_parts=1 held_claims=1 closed_early=1",
            part::ops_need(3) + part::ops_need(5) + part::ops_need(7) + part::ops_need(4)));
        // Seven room reasons joined the 81 rows: one row for each reason, and the resolver names.
        assert_eq!(out.lines().filter(|line| line.starts_with("NPASS C2_REFUSE ")).count(), 88);
        for name in ["defer_room_short", "room_unknown_p3", "room_batch_changed", "room_cb_changed",
            "room_rendering_changed", "room_handles_changed", "room_grew"]
        {
            assert!(out.contains(&format!("NPASS C2_REFUSE label=N phase=open reason={name} parts=0")), "{name}");
        }
        assert!(row(&out, "NPASS C2_REFUSE label=N phase=open reason=defer_capacity ").contains("parts=0 members=0"));
    }
}
