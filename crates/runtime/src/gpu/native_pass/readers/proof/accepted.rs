//! Match the proof journal to accepted queue entries outside the measured window.

use std::collections::BTreeMap;

use super::{AcceptedInputs, Report, Row, arena, order::*};
use crate::gpu::native_pass::order::{self as lane, Event, Key, Receipt, Recording, Route};

const FORK: u64 = 0xa04ed0;
const WALK: u64 = 0xad8bc0;
const DRAW: u64 = 0xad8f08;
const EOP: u64 = 0x1d18830;
const WAIT_DONE: u64 = 0x904126;

#[derive(Default)]
pub(super) struct AcceptedRows {
    copies: Vec<AcceptedCopy>,
    draws: Vec<AcceptedDraw>,
    walks: Vec<AcceptedWalk>,
    handoffs: Vec<Handoff>,
    writes: Vec<Accepted>,
    material_edges: Vec<SignalWait>,
    labels: Vec<arena::Label>,
    arena_edges: Vec<(Accepted, Accepted)>,
    order_complete: bool,
    arena_complete: bool,
}

#[derive(Default)]
struct Invocation {
    begin: Option<Row>,
    end: Option<Row>,
    ambiguous: bool,
}

impl Invocation {
    fn at(&self, row: Row, frame: u64) -> Option<u64> {
        let (a, b) = self.begin.zip(self.end)?;
        (!self.ambiguous && a.end <= row.start && row.end <= b.start
            && a.words[2] == frame
            && (b.words[2] == frame || b.words[2] as u32 == (frame as u32).wrapping_add(1))).then_some(a.start)
    }
}

fn render_invocations(rows: &[Row]) -> BTreeMap<u64, Vec<Invocation>> {
    let mut views = BTreeMap::<u64, Vec<Invocation>>::new();
    let mut open = BTreeMap::<(u64, u64), Invocation>::new();
    for &row in rows {
        let key = (row.thread, row.words[0]);
        match row.site {
            0xa14730 => {
                let ambiguous = !open.is_empty();
                for invocation in open.values_mut() { invocation.ambiguous = true; }
                let invocation = Invocation { begin: Some(row), end: None, ambiguous };
                if let Some(prior) = open.insert(key, invocation)
                    && let Some(begin) = prior.begin
                {
                    views.entry(begin.words[2]).or_default().push(prior);
                }
            }
            0xa151a0 => {
                if let Some(mut invocation) = open.remove(&key)
                    && let Some(begin) = invocation.begin
                {
                    invocation.end = Some(row);
                    views.entry(begin.words[2]).or_default().push(invocation);
                }
            }
            _ => {}
        }
    }
    for invocation in open.into_values() {
        if let Some(begin) = invocation.begin {
            views.entry(begin.words[2]).or_default().push(invocation);
        }
    }
    views
}

fn unique<T>(mut values: impl Iterator<Item = T>) -> Option<T> {
    let first = values.next()?;
    values.next().is_none().then_some(first)
}

fn position(key: Key, object: u64, generation: u64, producer: u64, invocation: u64, view: u64) -> Accepted {
    let entry = key.entry();
    Accepted {
        queue: if key.route() == Route::Acb { Queue::Acb } else { Queue::Dcb },
        port_queue: u64::from(entry.queue),
        n: key.n(),
        s: u64::from(key.s()),
        object, generation, producer, invocation, view,
        port_submission: entry.sequence,
        port_entry: u64::from(entry.ordinal),
        port_position: u64::from(key.s()),
    }
}

fn convert(receipt: Receipt, invocation: u64, view: u64) -> Accepted {
    let r = receipt.recording;
    position(receipt.key, r.object, r.generation, r.producer, invocation, view)
}

fn copy_route(row: Row) -> Option<(u64, u32, CopyRoute)> {
    match (row.site, row.kind >> 32, row.kind as u32) {
        (0x9131c0, 0xa047e3, route @ (0xa12f03 | 0xa13ea8 | 0xa0eee9)) =>
            Some((0xa047e3, route, CopyRoute::Constants(u64::from(route)))),
        (0x9131c0, 0xa00d70, route @ 0xa14cca) => Some((0xa00d70, route, CopyRoute::ResourceFirst)),
        (0x9131c0, 0xa00d70, route @ 0xa14ed4) => Some((0xa00d70, route, CopyRoute::ResourceSecond)),
        (0x914e10, 0, 0xaac8e2) | (0x912e60, 0, 0xaad2c2) =>
            Some((row.kind, 0, CopyRoute::Material)),
        _ => None,
    }
}

impl AcceptedRows {
    pub(super) fn join(epoch: u64, report: &Report<'_>, rows: &[Row]) -> Self {
        let mut result = Self::default();
        if !report.complete || lane::capture_has_loss(epoch) { return result; }

        let views = render_invocations(rows);
        let view = |row: Row, frame: u64| {
            let [invocation] = views.get(&frame)?.as_slice() else { return None; };
            invocation.at(row, frame)
        };

        let mut buffers = BTreeMap::<_, Vec<(Recording, Option<Receipt>)>>::new();
        for draws in [false, true] {
            lane::visit_recordings(epoch, draws, |r, accepted| {
                buffers.entry(r.object).or_default().push((r, accepted));
            });
        }
        let mut by_frame = BTreeMap::<_, Vec<Receipt>>::new();
        for &(r, receipt) in buffers.values().flatten() {
            if let Some(receipt) = receipt { by_frame.entry(r.frame).or_default().push(receipt); }
        }

        result.order_complete = true;
        result.arena_complete = true;
        let mut accepted_copies = BTreeMap::<u64, Vec<(Receipt, AcceptedCopy)>>::new();
        for &row in rows {
            let Some((site, caller, route)) = copy_route(row) else { continue; };
            let [_, source, dest, bytes, cb, _, frame, generation] = row.words;
            let occurrence = buffers.get(&cb).and_then(|list| unique(list.iter()
                .filter(|(r, _)| r.event == Event::Copy && r.generation == generation
                    && r.site == site && r.caller == caller && u64::from(r.frame) == frame
                    && r.args[0] == source && r.args[1] == dest && r.args[2].checked_mul(4) == Some(bytes))));
            let Some(&(_, Some(receipt))) = occurrence else {
                if report.scored(row) {
                    result.order_complete = false;
                    result.arena_complete = false;
                }
                continue;
            };
            // The arena uses the accepted route across all views, including the
            // leading guard frame. The order checks also need the invocation.
            let invocation = view(row, frame);
            let copy = AcceptedCopy {
                key: convert(receipt, invocation.unwrap_or(0), frame),
                route, source, bytes, frame: frame as u32, job: generation,
            };
            result.copies.push(copy);
            if let Some(invocation) = invocation {
                accepted_copies.entry(invocation).or_default().push((receipt, copy));
            } else if report.scored(row) {
                result.order_complete = false;
            }
        }

        let mut label_waits = BTreeMap::<_, Option<Row>>::new();
        for &row in rows.iter().filter(|row| row.site == WAIT_DONE) {
            let [_, generation, _, label, value, ..] = row.words;
            label_waits.entry((generation as u32, label, value))
                .and_modify(|entry| *entry = None).or_insert(Some(row));
        }
        for &row in rows {
            match row.site {
                EOP => {
                    let [cb, address, frame, offset, _, generation, producer, _] = row.words;
                    if let Some(key) = lane::accepted_position(epoch, cb, generation, offset) {
                        let observed_tick = label_waits.get(&((frame as u32).wrapping_add(2), address, frame))
                            .copied().flatten().filter(|wait| wait.start >= row.end).map(|wait| wait.end);
                        result.labels.push(arena::Label {
                            key: position(key, cb, generation, producer, 0, frame),
                            frame: frame as u32, address, observed_tick,
                        });
                    } else if report.scored(row) {
                        result.arena_complete = false;
                    }
                }
                FORK if report.scored(row) && row.words[4] & 3 == 2 => {
                    let [ctx, encoder, slot, _, flags, _, frame, cb] = row.words;
                    let fork = buffers.get(&cb).and_then(|list| unique(list.iter().filter(|(r, _)|
                        r.event == Event::Fork && u64::from(r.frame) == frame && r.args == [ctx, encoder, slot, flags])));
                    if let Some((&(_, Some(receipt)), invocation)) = fork.zip(view(row, frame)) {
                        let key = convert(receipt, invocation, frame);
                        result.handoffs.push(Handoff { key, row });
                        for &(record, accepted) in &buffers[&cb] {
                            if record.generation != key.generation || record.producer != key.producer
                                || record.event == Event::Fork { continue; }
                            if let Some(accepted) = accepted {
                                result.writes.push(convert(accepted, invocation, frame));
                            } else {
                                result.order_complete = false;
                            }
                        }
                    } else {
                        result.order_complete = false;
                    }
                }
                WALK | DRAW if report.scored(row) => {
                    if !result.join_walk(epoch, row, &view, &buffers, &accepted_copies) {
                        result.order_complete = false;
                    }
                }
                _ => {}
            }
        }
        result.bind_edges(rows, &view, &by_frame, &accepted_copies);
        result
    }

    fn join_walk(
        &mut self, epoch: u64, row: Row, view: &impl Fn(Row, u64) -> Option<u64>,
        buffers: &BTreeMap<u64, Vec<(Recording, Option<Receipt>)>>,
        copies: &BTreeMap<u64, Vec<(Receipt, AcceptedCopy)>>,
    ) -> bool {
        let (cb, offset, ctx, section, constants, frame, generation) = if row.site == WALK {
            let [ctx, _, constants, cb, offset, frame, section, generation] = row.words;
            (cb, offset, ctx, section, constants, frame, generation)
        } else {
            let [cb, offset, ctx, constants, frame, section, _, generation] = row.words;
            (cb, offset, ctx, section, constants, frame, generation)
        };
        let Some(invocation) = view(row, frame) else { return false; };
        let Some(key) = lane::accepted_position(epoch, cb, generation, offset) else { return false; };
        let Some(list) = buffers.get(&cb) else { return false; };
        let is_draw = |r: &Recording| r.event == Event::Draw && r.generation == generation
            && r.args[1..] == [constants, ctx, section];
        let draw = if row.site == DRAW {
            let matching = list.iter().filter_map(|(r, receipt)| receipt.filter(|v|
                is_draw(r) && v.key == key && r.args[0] == row.words[6]));
            unique(matching)
        } else {
            // Only the producer comes from the member. The walk itself has
            // an independently captured position and construction generation.
            list.iter().filter_map(|(r, receipt)| receipt.filter(|v| is_draw(r)
                && v.key.entry() == key.entry() && v.key.s() >= key.s()))
                .min_by_key(|v| v.key.s())
        };
        let Some(draw) = draw else { return false; };
        let key = position(key, cb, generation, draw.recording.producer, invocation, frame);
        let items = copies.get(&invocation).map_or(&[][..], Vec::as_slice);
        let mut constant_routes = items.iter().filter_map(|(_, c)| match c.route {
            CopyRoute::Constants(route) if c.job == generation && c.key.producer == key.producer
                && c.key.earlier(key) == Some(true) => Some(route),
            _ => None,
        });
        let constants_route = constant_routes.next()
            .filter(|route| constant_routes.all(|other| other == *route)).unwrap_or(0);
        if row.site == WALK {
            self.walks.push(AcceptedWalk { key, constants_source: constants, constants_route, job: generation, row });
        } else {
            let mut material = items.iter().filter_map(|(_, c)| (c.route == CopyRoute::Material)
                .then_some(c.key.queue == Queue::Acb));
            let material_acb = material.next().filter(|route| material.all(|other| other == *route));
            self.draws.push(AcceptedDraw { key, constants_route, job: generation, material_acb, row });
        }
        true
    }

    fn bind_edges(
        &mut self, rows: &[Row], view: &impl Fn(Row, u64) -> Option<u64>,
        by_frame: &BTreeMap<u32, Vec<Receipt>>, copies: &BTreeMap<u64, Vec<(Receipt, AcceptedCopy)>>,
    ) {
        let mut clears = BTreeMap::<_, Vec<Row>>::new();
        for &row in rows.iter().filter(|r| r.site == 0x9151d0 && r.kind == 0xaac928) {
            if let Some(invocation) = view(row, row.words[3]) {
                clears.entry((invocation, row.words[1])).or_default().push(row);
            }
        }
        for &row in rows.iter().filter(|r| matches!(r.site, 0xa0e45a | 0xa2b6cd)) {
            let [cb, label, offset, frame, _, generation, ..] = row.words;
            let Some(invocation) = view(row, frame) else { continue; };
            let Some(frame_receipts) = by_frame.get(&(frame as u32)) else { continue; };
            let Some(wait) = unique(frame_receipts.iter().copied().filter(|receipt| {
                let r = receipt.recording;
                r.event == Event::Wait && r.object == cb && r.generation == generation
                    && r.args[0] == label && u64::from(receipt.key.s()) == offset
            })) else { continue; };
            let signals = frame_receipts.iter().copied().filter(|receipt|
                receipt.recording.event == Event::Signal && receipt.recording.args[0] == label);
            let Some(signal) = unique(signals) else { continue; };
            let Some([clear]) = clears.get(&(invocation, label)).map(Vec::as_slice) else { continue; };
            // The fingerprinted +9151d0 route clears the CPU label at
            // +91526f before issuing the release that writes one.
            if clear.words[0] != signal.recording.object || clear.words[2] != 1
                || clear.end > row.start || signal.recording.site != 0x1d18f4f
                || lane::QueueEdge::from_proved_label(signal, wait).is_none()
            { continue; }
            let Some((_, copy)) = copies.get(&invocation).and_then(|list| unique(list.iter()
                .filter(|(receipt, copy)| copy.route == CopyRoute::Material
                    && receipt.recording.generation == signal.recording.generation
                    && receipt.key.earlier_than(signal.key)))) else { continue; };
            let signal = convert(signal, invocation, frame);
            let wait = convert(wait, invocation, frame);
            self.material_edges.push(SignalWait {
                signal, wait, signal_address: label, wait_address: label, ordered_copy: copy.key,
            });
            for eop in self.labels.iter().filter(|eop| eop.frame == frame as u32) {
                if wait.earlier(eop.key) == Some(true) {
                    self.arena_edges.push((copy.key, eop.key));
                }
            }
        }
    }

    pub(super) fn inputs(&self) -> AcceptedInputs<'_> {
        AcceptedInputs {
            order: self.order_complete.then_some(Receipts {
                copies: &self.copies, draws: &self.draws, walks: &self.walks,
                handoffs: &self.handoffs, writes: &self.writes, material_edges: &self.material_edges,
            }),
            arena: self.arena_complete.then_some(arena::Receipts {
                copies: &self.copies, labels: &self.labels, proved_copy_edges: &self.arena_edges,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_render_invocation_has_its_own_view_even_on_a_reused_stack() {
        let edge = |site, tick, frame| Row {
            site, start: tick, end: tick + 1, thread: 7, kind: 0,
            words: [0x5000, 0, frame, 0, 0, 0, 0, 0],
        };
        let rows = [
            edge(0xa14730, 10, 30),
            edge(0xa151a0, 20, 31),
            edge(0xa14730, 30, 31),
            edge(0xa151a0, 40, 32),
        ];
        let views = render_invocations(&rows);
        assert_eq!(views[&30][0].at(edge(WALK, 15, 30), 30), Some(10));
        assert_eq!(views[&31][0].at(edge(WALK, 35, 31), 31), Some(30));
        assert_eq!(views[&31][0].at(edge(WALK, 15, 31), 31), None);
    }
}
