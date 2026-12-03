//! The C2 consumer borrows the same sealed payload that Begin validated.

use super::*;
use crate::gpu::native_pass::direct::{part::{Refusal, RuntimeRoute, Tag}, record::DrawWords};
use std::ops::Range;

pub(super) struct Part<'a> {
    pub(super) tag: Tag,
    walk: &'a Walk,
    members: &'a [MaybeUninit<Member>],
    runs: &'a [MaybeUninit<Run>],
    ordinals: Range<usize>,
}

impl<'a> Part<'a> {
    fn from_hit(hit: &DrawHit<'a>, recording: u64, to: u64) -> Option<Self> {
        let slot = &hit.pool.slots[hit.hint.slot];
        let members = unsafe { &(&*slot.members.get())[..hit.walk.count] };
        let runs = unsafe { &(&*slot.runs.get())[..hit.walk.run_count] };
        let first = hit.hint.member;
        let to = to.min(hit.sealed.span.walk.bytes.end);
        let count = members[first..].partition_point(|member| unsafe { member.assume_init_ref() }.draw < to);
        (count != 0).then_some(Self {
            tag: Tag { slot: hit.hint.slot, serial: hit.walk.serial, recording },
            walk: hit.walk, members, runs, ordinals: first..first + count,
        })
    }

    fn member(&self, index: usize) -> Option<(&Member, &Run, DrawWords)> {
        if !self.ordinals.contains(&index) { return None; }
        let member = unsafe { self.members[index].assume_init_ref() };
        let words = member.settled.and(member.record).ok()?;
        let run = unsafe { self.runs.get(member.run)?.assume_init_ref() };
        Some((member, run, DrawWords(words)))
    }
}

static RECORDINGS: AtomicU64 = AtomicU64::new(1);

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
    decision: Option<(Tag, usize, Refusal, bool)>,
    opening: [Row; Refusal::ALL.len()],
}

impl Local {
    fn new() -> Self {
        Self { recording: RECORDINGS.fetch_add(1, Relaxed), decision: None, opening: [Row::default(); Refusal::ALL.len()] }
    }

    fn note_existing(&mut self, hint: DrawHint) -> bool {
        let Some((tag, member, reason, start)) = self.decision else { return false; };
        if tag.slot != hint.slot || tag.serial != hint.serial { return false; }
        if hint.member > member {
            let row = &mut self.opening[reason as usize];
            row.members += 1;
            row.start_members += u64::from(start);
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
        self.decision = Some((part.tag, part.ordinals.start, reason, start));
    }

    pub(super) fn fold(&self, totals: &Totals) {
        for (total, row) in totals.0.iter().zip(self.opening) {
            if row.members == 0 { continue; }
            for (cell, count) in total[..4].iter().zip([row.parts, row.members, row.start_parts, row.start_members]) {
                cell.fetch_add(count, Relaxed);
            }
            let _ = total[4].compare_exchange(0, u64::from(row.first_rva), Relaxed, Relaxed);
        }
    }
}

pub(super) struct Totals([[AtomicU64; 5]; Refusal::ALL.len()]);

impl Totals {
    pub(super) const fn new() -> Self { Self([const { [const { AtomicU64::new(0) }; 5] }; Refusal::ALL.len()]) }

    pub(super) fn reset(&self) {
        for cell in self.0.iter().flatten() { cell.store(0, Relaxed); }
    }

    pub(super) fn render(&self, out: &mut String, label: &str, view: Option<u32>) {
        let mut matched = 0;
        for &reason in Refusal::ALL {
            let [parts, members, start_parts, start_members, first_rva] =
                self.0[reason as usize].each_ref().map(|cell| cell.load(Relaxed));
            matched += members;
            let name = reason.name();
            let _ = writeln!(out, "NPASS C2_REFUSE label={label} phase=open reason={name} parts={parts} members={members} start_parts={start_parts} start_members={start_members} first_rva={first_rva:#x}");
        }
        for reason in super::super::rres_w::REASONS {
            let name = reason.name();
            if name.starts_with("resolver_") && !Refusal::ALL.iter().any(|reason| reason.name() == name) {
                let _ = writeln!(out, "NPASS C2_REFUSE label={label} phase=open reason={name} parts=0 members=0 start_parts=0 start_members=0 first_rva=0x0");
            }
        }
        let _ = writeln!(out, "NPASS C2 label={label} arm=2 matched={matched} prepared_parts=0 split_draws=0 sync_waited_parts=0 sync_wait_us=0");
        render_inputs(out, label, view, matched);
    }
}

fn render_inputs(out: &mut String, label: &str, view: Option<u32>, matched: u64) {
    let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
    for (rows, reason) in [
        (&[28, 30, 31, 32, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52][..], "program_interface"),
        (&[29, 66], "l7a_preset_defaults_unavailable"),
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
        if current.c2w.as_mut().is_some_and(|local| local.note_existing(hint)) { return RuntimeRoute::Old; }
        let Some(origin) = &current.origin else { return RuntimeRoute::Old; };
        let Some(hit) = hinted_draw(origin, at, current.epoch, hint) else { return RuntimeRoute::Old; };
        let local = current.c2w.get_or_insert_with(|| Box::new(Local::new()));
        let Some(part) = Part::from_hit(&hit, local.recording, to) else { return RuntimeRoute::Old; };
        // P7 supplies the old rendering claim and member CAS. Until the
        // owner can prove protected room, even a readable worker part stays old.
        let reason = if !worker { Refusal::MainCp }
            else if part.member(part.ordinals.start).is_none() { Refusal::MemberUnsettled }
            else { Refusal::Capacity };
        local.refuse(&part, reason, worker && first_command);
        RuntimeRoute::Old
    })
}
