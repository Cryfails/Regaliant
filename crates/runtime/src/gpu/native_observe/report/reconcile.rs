use super::super::{Row, Tag, U, code};
use super::wire::{Capture, range};
use code::disposition as d;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

// L1 v1 Words subtypes. Roots from worker shares name their original root.
const ROOT_ORIGIN: u64 = 10;
const ROOT_SHARE: u64 = 11;
const PACKET_OPERANDS: u64 = 12;
const PACKET_PRIVATE_OP: u64 = 13;
const EXECUTION: u64 = 16;
const COPY_TRANSLATE: u64 = 1;
const SPAN_WRITTEN: u64 = 1;
const SPAN_CALLER_VERIFIED: u64 = 2;
const PATCH_BEFORE: u64 = 0x203;
const PATCH_AFTER: u64 = 0x204;
const FIBER_INIT: u64 = 1;
const FIBER_FINALIZE: u64 = 2;
const FIBER_CONTEXT: u64 = 5;

pub(super) const DRAW: u64 = code::kind::DRAW;
pub(super) const DISPATCH: u64 = code::kind::DISPATCH;
pub(super) const SIDE: u64 = code::kind::SIDE_EFFECT;
pub(super) const HELPER: u64 = code::kind::HOST_HELPER;

pub(super) fn kind(n: u64) -> &'static str {
    match n {
        DRAW => "draw",
        DISPATCH => "dispatch",
        SIDE => "side_effect",
        HELPER => "host_helper",
        _ => "unknown",
    }
}

pub(super) fn kept(n: u64) -> bool {
    matches!(n, d::KEPT | d::ACCEPTED | d::SUBSTITUTE | d::SUBMITTED | d::COMPLETE)
}

pub(super) fn within(outer: &Range<u64>, inner: &Range<u64>) -> bool {
    outer.start <= inner.start && inner.end <= outer.end
}

pub(super) fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

pub(super) struct Intervals<T> {
    rows: Vec<(Range<u64>, T)>,
    max_end: Vec<u64>,
}

impl<T> Intervals<T> {
    pub fn new(mut rows: Vec<(Range<u64>, T)>) -> Self {
        rows.sort_unstable_by_key(|(r, _)| r.start);
        let mut end = 0;
        let max_end = rows
            .iter()
            .map(|(r, _)| {
                end = end.max(r.end);
                end
            })
            .collect();
        Self { rows, max_end }
    }

    pub fn query<'a>(&'a self, query: &'a Range<u64>) -> impl Iterator<Item = &'a (Range<u64>, T)> {
        let start = self.max_end.partition_point(|&end| end <= query.start);
        let end = self.rows.partition_point(|(r, _)| r.start < query.end);
        self.rows[start.min(end)..end].iter().filter(move |(r, _)| overlaps(r, query))
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Origin {
    pub q: u64,
    pub submit: u64,
    pub accepted_buffer: u64,
    pub enqueue_sequence: u64,
    pub packet_sequence: u64,
    pub original: u64,
    pub api: u64,
    pub attempt: u64,
    pub packet: u64,
    pub root: u64,
    pub path: Vec<[u64; 6]>,
    pub rank: Vec<u64>,
}

impl Origin {
    pub fn cohort(&self, cap: &Capture) -> Option<u64> {
        if self.enqueue_sequence == U {
            return None;
        }
        let flip_submission = self.q == u64::from(crate::gpu::GFX)
            && cap.meta.boundaries.iter().any(|b| b.queue == self.q && b.submission == self.submit);
        let sequence = if flip_submission { self.packet_sequence } else { self.enqueue_sequence };
        sequence.checked_add(1).filter(|&n| n != U)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Join {
    Explained(u64),
    Incomplete(u64),
    Ambiguous,
    Unowned,
    WriterOnly,
}

#[derive(Clone)]
pub(super) struct Command {
    pub id: u64,
    pub flip: Option<u64>,
    pub cohort: Option<u64>,
    pub execution_flip: Option<u64>,
    pub origin: Origin,
    pub kind: u64,
    pub ordinal: u64,
    pub count: u64,
    pub outcome: u64,
    pub vk_calls: Option<u64>,
    pub executed: bool,
    pub recorded: bool,
    pub discarded: bool,
    pub family: String,
    pub program: String,
    pub join: Join,
    pub candidates: usize,
    pub patched: bool,
    pub copied: bool,
    pub reason: &'static str,
    pub writer_site: u64,
}

#[derive(Default)]
pub(super) struct Lower {
    pub commands: Vec<Command>,
    pub origins: HashMap<u64, Origin>,
    pub faults: BTreeSet<&'static str>,
}

type SubmitKey = (u64, u64, u64);
type BatchKey = (u64, u64);

struct QueueIndex<'a> {
    submits: BTreeMap<SubmitKey, &'a Row>,
    attempts: BTreeMap<BatchKey, Vec<&'a Row>>,
}

impl<'a> QueueIndex<'a> {
    fn new(cap: &'a Capture, faults: &mut BTreeSet<&'static str>) -> Self {
        let mut submits = BTreeMap::new();
        let mut attempts: BTreeMap<_, Vec<_>> = BTreeMap::new();
        let mut ordinals: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
        let mut roots = BTreeSet::new();
        for row in &cap.rows {
            let w = row.w;
            match row.tag {
                t if t == Tag::Submit as u16 => {
                    if w[1] != U && w[2] != U && !ordinals.entry((w[0], w[1])).or_default().insert(w[2]) {
                        faults.insert("duplicate_submit_ordinal");
                    }
                    if w[7] == d::ACCEPTED
                        && ([w[0], w[1], w[2], w[3], w[4], w[5], w[6]].contains(&U)
                            || w[5].checked_mul(4).and_then(|n| range(w[4], n)).is_none()
                            || submits.insert((w[0], w[1], w[3]), row).is_some())
                    {
                        faults.insert("accepted_submit");
                    }
                }
                t if t == Tag::Root as u16 && w[7] == 0 => {
                    roots.insert((w[0], w[1], w[2]));
                }
                t if t == Tag::Batch as u16 => attempts.entry((w[2], w[0])).or_default().push(row),
                _ => {}
            }
        }
        for (key, row) in &submits {
            let before_end = if super::super::has_accepted_edges(cap.meta.version) {
                match single_definition(cap, row.id, code::words::SUBMIT_SEQUENCE).as_deref() {
                    Some([seq]) if *seq != U => *seq < cap.meta.numbers[1],
                    _ => {
                        faults.insert("missing_or_conflicting_submission_cohort");
                        continue;
                    }
                }
            } else {
                row.tick < cap.meta.ticks[1]
            };
            if before_end && !roots.contains(key) {
                faults.insert("submit_without_root");
            }
        }
        if super::super::has_accepted_edges(cap.meta.version) && cap.meta.queues.values().any(|&flags| flags & 32 != 0 && flags & 28 == 0) {
            faults.insert("active_queue_without_evidence");
        }
        let mut next = BTreeMap::new();
        for (&(q, seq, ordinal), _) in &submits {
            let n = next.entry((q, seq)).or_insert(0);
            if *n != ordinal {
                faults.insert("accepted_ordinal_gap");
            }
            *n = ordinal.saturating_add(1);
        }
        Self { submits, attempts }
    }

    fn disposition(&self, q: u64, attempt: u64, require_completion: bool) -> Option<bool> {
        let rows = self.attempts.get(&(q, attempt))?;
        let complete = rows.iter().any(|r| r.w[3] == d::COMPLETE);
        let submitted = complete || !require_completion && rows.iter().any(|r| r.w[3] == d::SUBMITTED);
        let discarded = rows.iter().any(|r| matches!(r.w[3], d::DISCARDED | d::REJECTED | d::FAILED));
        match (submitted, discarded) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        }
    }
}

fn single_definition(cap: &Capture, id: u64, subtype: u64) -> Option<Vec<u64>> {
    let mut rows = cap.children(id, Tag::Words).filter(|r| r.w[0] == subtype && r.w[1] == 0);
    let r = rows.next()?;
    if rows.next().is_some() {
        return None;
    }
    cap.definition(r.id, subtype)
}

fn packet_origin(cap: &Capture, evidence: &QueueIndex<'_>, packet: &Row, occurrences: &HashMap<u64, u64>) -> Option<Origin> {
    let mut path = Vec::new();
    let mut rank = Vec::new();
    let mut p = packet;
    let leaf = cap.get(packet.parent).filter(|r| r.tag == Tag::Root as u16)?;
    let q = leaf.w[0];
    let submit = leaf.w[1];
    let ordinal = leaf.w[2];
    let measured = super::super::has_accepted_edges(cap.meta.version);
    let submit_row = evidence.submits.get(&(q, submit, ordinal))?;
    let enqueue_sequence = if measured {
        let [value] = *single_definition(cap, submit_row.id, code::words::SUBMIT_SEQUENCE)?.as_slice() else { return None };
        if value == U { return None; }
        value
    } else {
        U
    };
    let packet_sequence = if measured { packet.w[5] } else { U };
    if measured && if q == u64::from(crate::gpu::GFX) { packet_sequence == U || packet_sequence < enqueue_sequence } else { packet_sequence != U } {
        return None;
    }
    for _ in 0..64 {
        let mut r = cap.get(p.parent).filter(|r| r.tag == Tag::Root as u16)?;
        let [rq, rs, ro, base, bytes, invocation, _, parent] = r.w;
        let [va, offset, dw, header, mut private, replay, kind, sequence] = p.w;
        let origin_ok = !measured || match single_definition(cap, r.id, ROOT_ORIGIN).as_deref() {
            Some([original, _, cohort, original_ordinal, original_bytes]) if super::super::has_bounded_layout(cap.meta.version) => {
                *original == submit_row.w[4] && *cohort == enqueue_sequence && *original_ordinal == submit_row.w[2]
                    && Some(*original_bytes) == submit_row.w[5].checked_mul(4)
            }
            Some([original, _, cohort]) if !super::super::has_bounded_layout(cap.meta.version) => {
                *original == submit_row.w[4] && *cohort == enqueue_sequence
            }
            _ => false,
        };
        if (rq, rs, ro) != (q, submit, ordinal)
            || [invocation, sequence, offset, dw, header].contains(&U)
            || !measured && replay == U
            || !origin_ok
            || base.checked_add(offset) != Some(va)
            || !within(&range(base, bytes)?, &range(va, dw.checked_mul(4)?)?)
        {
            return None;
        }
        let mut normalized_offset = offset;
        if let Some(share) = single_definition(cap, r.id, ROOT_SHARE) {
            let [source, source_base, _, _] = *share.as_slice() else { return None };
            let owner = cap
                .get(source)
                .filter(|n| n.tag == Tag::Root as u16 && n.w[0..3] == r.w[0..3] && n.w[3] == source_base && r.parent == source)?;
            if owner.w[7] != parent || !within(&range(owner.w[3], owner.w[4])?, &range(base, bytes)?) {
                return None;
            }
            normalized_offset = va.checked_sub(source_base)?;
            r = owner;
        }
        if private == U {
            if let Some(nums) = single_definition(cap, p.id, PACKET_PRIVATE_OP) {
                if let [code] = nums.as_slice() {
                    private = *code;
                }
            }
        }
        let replay_occurrence = if measured || replay == sequence { *occurrences.get(&p.id)? } else { replay };
        path.push([normalized_offset, dw, header, private, replay_occurrence, kind]);
        // Worker ranges record their own sequence. Their position in the
        // parent buffer supplies the shared program order.
        rank.push(if r.id == p.parent { sequence } else { normalized_offset });
        if parent == 0 {
            if single_definition(cap, r.id, ROOT_ORIGIN).is_some_and(|v| v.first() != Some(&submit_row.w[4])) {
                return None;
            }
            path.reverse();
            rank.reverse();
            return Some(Origin {
                q,
                submit,
                accepted_buffer: ordinal,
                enqueue_sequence,
                packet_sequence,
                original: submit_row.w[2],
                api: submit_row.w[6],
                attempt: leaf.w[6],
                packet: packet.id,
                root: r.id,
                path,
                rank,
            });
        }
        p = cap.get(parent).filter(|n| n.tag == Tag::Packet as u16)?;
        if r.parent != parent {
            return None;
        }
    }
    None
}

fn stages<'a>(cap: &'a Capture, id: u64) -> Vec<&'a Row> {
    cap.children(id, Tag::Stage).collect()
}

fn program_role(cap: &Capture, row: &Row, origin: &Origin) -> (String, String) {
    if row.w[0] != DISPATCH {
        return ("unknown".into(), "unknown".into());
    }
    let mut stage = stages(cap, row.id);
    if stage.is_empty() {
        stage = stages(cap, origin.packet);
    }
    if stage.len() != 1 || stage[0].w[0] != 2 || stage[0].w[1] == U || stage[0].w[1] == 0 {
        return ("unknown".into(), "unknown".into());
    }
    let s = stage[0];
    let role = match (s.w[1], s.w[3]) {
        (0x1008993700, 0x208101c0dbff7558) | (0x1008994d00, 0x4c2d416528595ddd) | (0x1008997600, 0x7770c704a05d223d) => {
            "triangle_index_cull"
        }
        (0x1008998c00, 0xb6fd993a465b22d9) => "triangle_index_cull_variant_unknown",
        (0x1008991200, 0xd07cc984c3426d63) => "object_plane_cull",
        (0x1008881200, 0x6825ea61efbc0222) => "modulo_copy",
        _ => "unknown",
    };
    (role.into(), format!("cs_{:#x}_{}", s.w[1], super::hex(s.w[3])))
}

struct UpperIndex<'a> {
    spans: Intervals<&'a Row>,
    edits: Intervals<&'a Row>,
    buffers: HashMap<u64, Vec<&'a Row>>,
    constructions: Intervals<&'a Row>,
    fibers: HashMap<u64, Vec<&'a Row>>,
}

impl<'a> UpperIndex<'a> {
    fn new(cap: &'a Capture) -> Self {
        let mut spans = Vec::new();
        let mut edits = Vec::new();
        let mut buffers: HashMap<u64, Vec<&Row>> = HashMap::new();
        let mut constructions = Vec::new();
        let mut fibers: HashMap<u64, Vec<&Row>> = HashMap::new();
        for r in &cap.rows {
            let w = r.w;
            if r.tag == Tag::Span as u16 {
                if let Some(s) = w[3].checked_sub(w[2]).and_then(|n| range(w[2], n)) {
                    spans.push((s, r));
                }
            } else if matches!(r.tag, t if t == Tag::Patch as u16 || t == Tag::Copy as u16) {
                if let Some(s) = range(w[2], w[4]) {
                    edits.push((s, r));
                }
            } else if r.tag == Tag::Buffer as u16 {
                buffers.entry(w[0]).or_default().push(r);
                if w[5] == code::buffer::INIT {
                    if let Some(rng) = w[2].checked_sub(w[1]).and_then(|n| range(w[1], n)) {
                        constructions.push((rng, r));
                    }
                }
            } else if r.tag == Tag::Fiber as u16 {
                fibers.entry(w[0]).or_default().push(r);
            }
        }
        Self {
            spans: Intervals::new(spans),
            edits: Intervals::new(edits),
            buffers,
            fibers,
            constructions: Intervals::new(constructions),
        }
    }

    fn find(&self, cap: &Capture, outcome: &Row, submit: &Row, cmd: &mut Command) {
        let Some(packet) = cap.get(cmd.origin.packet) else { return };
        let Some(mut bytes) = packet.w[2].checked_mul(4).and_then(|n| range(packet.w[0], n)) else { return };
        let mut end = submit;
        let mut construction = None;
        let mut patches = Vec::new();
        for _ in 0..64 {
            let mut copies = Vec::new();
            for (destination, edit) in self.edits.query(&bytes) {
                let edit = *edit;
                if edit.tick > end.tick || construction.is_some_and(|e| edit.w[3] != e) {
                    continue;
                }
                if edit.tag == Tag::Patch as u16 {
                    cmd.patched = true;
                    if !within(destination, &bytes)
                        || edit.w[0] != bytes.start
                        || !cap.before(edit, end)
                        || cap.crosses_off(edit.tick, end.tick)
                    {
                        cmd.reason = "patch_order_or_range_unproven";
                        return;
                    }
                    patches.push((destination.start - bytes.start, edit));
                    continue;
                }
                if edit.w[5] == COPY_TRANSLATE
                    && within(destination, &bytes)
                    && edit.w[1] != U
                    && edit.w[3] != U
                    && cap.before(edit, end)
                    && !cap.crosses_off(edit.tick, end.tick)
                    && !self
                        .constructions
                        .query(&bytes)
                        .any(|(_, r)| r.w[4] != edit.w[3] && edit.tick <= r.tick && r.tick <= end.tick)
                {
                    copies.push((destination.start, edit));
                } else {
                    cmd.reason = "copy_origin_unknown";
                    return;
                }
            }
            match copies.as_slice() {
                [] => break,
                [(destination, edit)] => {
                    let Some(source) =
                        edit.w[0].checked_add(bytes.start - destination).and_then(|b| range(b, bytes.end - bytes.start))
                    else {
                        return;
                    };
                    if edit.w[0] == U {
                        return;
                    }
                    bytes = source;
                    construction = Some(edit.w[1]);
                    end = edit;
                    cmd.copied = true;
                }
                _ => {
                    cmd.reason = "copy_origin_unknown";
                    return;
                }
            }
        }
        let mut owners = BTreeMap::<u64, Vec<&Row>>::new();
        let mut writer_only = BTreeSet::new();
        patches.sort_unstable_by_key(|&(_, r)| (r.tick, r.id));
        for (span_range, span) in self.spans.query(&bytes) {
            let span = *span;
            let [cb, epoch, _, _, writer, kind, invocation, flags] = span.w;
            if kind != cmd.kind
                || cb == U
                || !within(span_range, &bytes)
                || construction.is_some_and(|known| epoch != U && known != epoch)
                || !cap.before(span, end)
                || cap.crosses_off(span.tick, end.tick)
            {
                continue;
            }
            let Some(upper) = cap.ancestor(span, Tag::Upper) else {
                if (flags & (SPAN_WRITTEN | SPAN_CALLER_VERIFIED)) == (SPAN_WRITTEN | SPAN_CALLER_VERIFIED)
                    && writer != U
                    && !self.constructions.query(&bytes).any(|(_, r)| span.tick <= r.tick && r.tick <= end.tick)
                    && packet_matches_writer(cap, packet, span, &patches)
                {
                    writer_only.insert(writer);
                }
                continue;
            };
            if epoch == U {
                continue;
            }
            if !patches.is_empty() && !packet_matches_writer(cap, packet, span, &patches) {
                cmd.reason = "patch_values_unproven";
                continue;
            }
            let Some(buffers) = self.buffers.get(&cb) else { continue };
            let live = buffers
                .iter()
                .filter(|&&r| r.w[5] == code::buffer::INIT && r.tick <= end.tick && r.w[1] <= bytes.start && bytes.end <= r.w[2])
                .collect::<Vec<_>>();
            let init = live.iter().copied().filter(|&r| r.w[4] == epoch && cap.before(r, span)).collect::<Vec<_>>();
            if init.len() != 1
                || live.iter().any(|&&r| r.w[4] != epoch && r.tick >= init[0].tick)
                || cap.crosses_off(init[0].tick, end.tick)
            {
                continue;
            }
            if invocation == U
                || upper.w[2] != invocation
                || upper.w[1] == U
                || upper.w[4] == U
                || upper.w[1] != init[0].w[6]
                || !cap.before(upper, span)
                || !self.activation(cap, upper, span)
            {
                continue;
            }
            owners.entry(upper.id).or_default().push(span);
        }
        cmd.candidates = owners.len();
        if owners.len() > 1 {
            cmd.join = Join::Ambiguous;
            cmd.reason = "multiple_owners";
        } else if let Some((&id, spans)) = owners.first_key_value() {
            let identities = cap.children(id, Tag::Identity).map(|r| r.w).collect::<BTreeSet<_>>();
            if spans.iter().any(|span| values_match(cap, outcome, span, &identities)) {
                cmd.family = super::num(identities.first().unwrap()[6]);
                cmd.join = Join::Explained(id);
                cmd.reason = "none";
            } else {
                cmd.join = Join::Incomplete(id);
                cmd.reason = "unchecked_values_or_expansion";
            }
        } else if !writer_only.is_empty() {
            cmd.join = Join::WriterOnly;
            cmd.reason = "writer_only";
            if writer_only.len() == 1 {
                cmd.writer_site = *writer_only.first().unwrap();
            }
        } else if cmd.reason != "patch_values_unproven" {
            cmd.reason = "no_scoped_activation";
        }
    }

    fn activation(&self, cap: &Capture, upper: &Row, span: &Row) -> bool {
        let context = |id| cap.children(id, Tag::Fiber).find(|r| r.w[4] == FIBER_CONTEXT);
        let (Some(entry), Some(write)) = (context(upper.id), context(span.id)) else { return false };
        let [fiber, generation, low, high, ..] = entry.w;
        if entry.w[..4] != write.w[..4] || [fiber, generation, low, high].contains(&U) || !(low..high).contains(&upper.w[4]) {
            return false;
        }
        !self.fibers.get(&fiber).into_iter().flatten().any(|r| {
            upper.tick <= r.tick
                && r.tick <= span.tick
                && ((r.w[4] == FIBER_INIT && r.w[1] != generation) || r.w[4] == FIBER_FINALIZE)
        })
    }
}

fn packet_matches_writer(cap: &Capture, packet: &Row, span: &Row, patches: &[(u64, &Row)]) -> bool {
    let Some(expected) = single_definition(cap, span.id, code::words::ARGUMENTS) else { return false };
    let Some((width, words)) = expected.split_first() else { return false };
    let [_, _, dw, header, ..] = packet.w;
    if dw.checked_mul(4) != Some(*width) {
        return false;
    }
    let mut words = words.to_vec();
    let mut previous = span;
    for &(offset, patch) in patches {
        let (Some(before), Some(after)) = (cap.definition(patch.w[6], PATCH_BEFORE), cap.definition(patch.w[7], PATCH_AFTER))
        else {
            return false;
        };
        let i = (offset / 4) as usize;
        if offset % 4 != 0
            || before.len() != after.len()
            || before.contains(&U)
            || (after.len() as u64).checked_mul(4) != Some(patch.w[4])
            || !cap.before(previous, patch)
        {
            return false;
        }
        let Some(actual) = words.get_mut(i..i + after.len()) else { return false };
        if *actual != *before.as_slice() {
            return false;
        }
        actual.copy_from_slice(&after);
        previous = patch;
    }
    if words.first() != Some(&header) {
        return false;
    }
    let Some(actual) = single_definition(cap, packet.id, PACKET_OPERANDS) else { return dw == 1 };
    !actual.is_empty() && actual.iter().all(|&v| words.get((v >> 32) as usize + 1) == Some(&(v & 0xffff_ffff)))
}

fn values_match(cap: &Capture, lower: &Row, span: &Row, identity: &BTreeSet<[u64; 8]>) -> bool {
    if identity.len() != 1 || identity.first().is_none_or(|i| i[5] == U || i[6] == U) {
        return false;
    }
    // Expanded facts must describe this member. Never credit a packet's
    // shared arguments or stages to a member from another activation.
    let expected = cap.children(span.id, Tag::Outcome).collect::<Vec<_>>();
    let ordinals = expected.iter().map(|r| r.w[2]).collect::<BTreeSet<_>>();
    if expected.len() as u64 != lower.w[5]
        || ordinals.len() != expected.len()
        || ordinals.last().and_then(|&n| n.checked_add(1)) != Some(lower.w[5])
        || expected.iter().any(|r| r.w[0] != lower.w[0] || r.w[5] != lower.w[5])
    {
        return false;
    }
    let Some(expected) = expected.into_iter().find(|r| r.w[2] == lower.w[2]) else { return false };
    if expected.w[..6] != lower.w[..6] || expected.w[5] == U {
        return false;
    }
    let defs = |id| {
        cap.children(id, Tag::Words)
            .filter(|r| r.w[0] == code::words::ARGUMENTS && r.w[1] == 0)
            .map(|r| cap.definition(r.id, r.w[0]))
            .collect::<Option<BTreeSet<_>>>()
    };
    let Some(args) = defs(lower.id) else { return false };
    if args.is_empty() || defs(expected.id).as_ref() != Some(&args) || args.iter().flatten().any(|&w| w == U) {
        return false;
    }
    let selected = |id| {
        stages(cap, id)
            .iter()
            .map(|s| {
                Some((
                    s.w[0],
                    s.w[1],
                    s.w[2],
                    s.w[3],
                    cap.definition(s.w[4], code::words::STAGE_KEY)?,
                    cap.definition(s.w[5], code::words::PIPELINE_KEY)?,
                    s.w[6],
                    s.w[7],
                ))
            })
            .collect::<Option<BTreeSet<_>>>()
    };
    let Some(stages) = selected(lower.id) else { return false };
    if stages.is_empty()
        || selected(expected.id).as_ref() != Some(&stages)
        || stages.iter().any(|(s, a, g, h, x, y, p, i)| [*s, *a, *g, *h, *p, *i].contains(&U) || x.contains(&U) || y.contains(&U))
    {
        return false;
    }
    let slots = |id| {
        cap.children(id, Tag::Slot)
            .map(|s| {
                let [r, slot, storage, base, offset, bytes, view, access] = s.w;
                Some((r, slot, storage, base, offset, bytes, cap.definition(view, code::words::VIEW)?, access))
            })
            .collect::<Option<BTreeSet<_>>>()
    };
    let Some(bound) = slots(lower.id) else { return false };
    !bound.is_empty()
        && slots(expected.id).as_ref() == Some(&bound)
        && bound.iter().all(|(r, s, g, b, o, n, v, a)| ![*r, *s, *g, *b, *o, *n, *a].contains(&U) && !v.contains(&U))
}

pub(super) fn lower(cap: &Capture) -> Lower {
    let mut out = Lower::default();
    let queues = QueueIndex::new(cap, &mut out.faults);
    let upper = UpperIndex::new(cap);
    let mut invocations = BTreeSet::new();
    let mut packet_rows = cap.rows.iter().filter(|r| r.tag == Tag::Packet as u16).collect::<Vec<_>>();
    packet_rows.sort_unstable_by_key(|r| (r.parent, r.w[7]));
    let mut counts = HashMap::<_, u64>::new();
    let mut occurrences = HashMap::new();
    for row in &packet_rows {
        let next = counts.entry((row.parent, row.w[0])).or_default();
        occurrences.insert(row.id, *next);
        *next += 1;
    }
    for row in packet_rows {
        if !invocations.insert((row.parent, row.w[7])) {
            out.faults.insert("packet_sequence_or_origin");
        }
        if let Some(o) = packet_origin(cap, &queues, row, &occurrences) {
            out.origins.insert(row.id, o);
        } else if cap.flip(row.tick).is_some() {
            out.faults.insert("packet_sequence_or_origin");
        }
    }
    let mut seen = BTreeSet::new();
    let mut members = BTreeMap::<_, BTreeSet<_>>::new();
    for row in cap.rows.iter().filter(|r| r.tag == Tag::Outcome as u16 && cap.ancestor(r, Tag::Span).is_none()) {
        let [kind, disp, ordinal, _, _, count, _, attempt] = row.w;
        let packet = cap.ancestor(row, Tag::Packet);
        let execution_flip = cap.flip(row.tick);
        let origin = packet.and_then(|p| out.origins.get(&p.id)).cloned().unwrap_or(Origin {
            q: U,
            submit: U,
            accepted_buffer: U,
            enqueue_sequence: U,
            packet_sequence: U,
            original: U,
            api: U,
            attempt: U,
            root: 0,
            packet: packet.map_or(0, |p| p.id),
            path: Vec::new(),
            rank: Vec::new(),
        });
        let measured = super::super::has_accepted_edges(cap.meta.version);
        let cohort = if measured { origin.cohort(cap) } else { execution_flip };
        let flip = cohort.filter(|n| cap.flips.iter().any(|f| f.n == *n));
        if measured && kind <= SIDE && (execution_flip.is_some() || flip.is_some()) && cohort.is_none() {
            out.faults.insert("missing_or_conflicting_submission_cohort");
        }
        let final_state = queues.disposition(origin.q, attempt, measured);
        let is_kept = final_state == Some(true) && kept(disp) && (origin.attempt == U || attempt == origin.attempt);
        if attempt != U {
            members.entry((origin.q, attempt)).or_default().insert(row.id);
        }
        let vk_calls = single_definition(cap, row.id, EXECUTION).and_then(|definition| match definition.as_slice() {
            [_, calls] if *calls != U => Some(*calls),
            _ => None,
        });
        if (flip.is_some() || execution_flip.is_some())
            && kept(disp)
            && kind <= SIDE
            && (final_state.is_none() || (origin.attempt != U && attempt != origin.attempt) || ordinal == U)
        {
            out.faults.insert("unsettled_outcome_or_member");
        }
        let (family, program) = program_role(cap, row, &origin);
        let mut cmd = Command {
            id: row.id,
            flip,
            cohort,
            execution_flip,
            origin,
            kind,
            ordinal,
            count,
            outcome: disp,
            vk_calls,
            executed: is_kept && kind <= SIDE,
            recorded: is_kept,
            discarded: final_state == Some(false) || disp == d::DISCARDED,
            family,
            program,
            join: Join::Unowned,
            candidates: 0,
            patched: false,
            copied: false,
            reason: "no_packet_origin",
            writer_site: U,
        };
        if cmd.executed {
            let o = &cmd.origin;
            if !seen.insert((o.q, o.submit, o.accepted_buffer, o.path.clone(), ordinal, kind)) {
                out.faults.insert("multiple_kept_attempts_or_duplicate_member");
                cmd.executed = false;
            }
        }
        if let Some(submit) = cap.get(cmd.origin.root).and_then(|root| queues.submits.get(&(root.w[0], root.w[1], root.w[2]))) {
            upper.find(cap, row, submit, &mut cmd);
        }
        out.commands.push(cmd);
    }
    for (key, rows) in &queues.attempts {
        for row in rows {
            let [_, _, _, _, _, first, count, _] = row.w;
            // A write can be the first evidence, even in a batch with no commands.
            let write_parent = cap.get(row.parent).is_some_and(|p| p.tag == Tag::Sync as u16
                && p.w[7] == code::sync::WRITE && (p.w[0], p.w[6]) == *key);
            let ids = members.get(key);
            let member_count = ids.map_or(0, |ids| ids.len() as u64);
            let first_valid = if count == 0 { first == U } else { ids.is_some_and(|ids| ids.contains(&first)) };
            if (!write_parent && (count == 0 || row.parent != first)) || member_count != count || !first_valid {
                out.faults.insert("batch_member_manifest");
            }
        }
    }
    // Every accepted attempt entering the interval must settle, even when its
    // final result arrives after all counted flips.
    if cap.rows.iter().any(|r| {
        r.tag == Tag::Root as u16 && r.tick < cap.meta.ticks[1] && r.w[6] != U && queues.disposition(r.w[0], r.w[6], super::super::has_accepted_edges(cap.meta.version)).is_none()
    }) {
        out.faults.insert("unsettled_root");
    }
    out
}
