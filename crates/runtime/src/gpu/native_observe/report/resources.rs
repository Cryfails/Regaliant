use super::super::{Row, Tag, U, code};
use super::reconcile::{Intervals, Lower, within};
use super::wire::{Capture, range};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use code::publication::{DIRECT_FREED, MAPPED, MAPPING_CHANGE, SHADER, SHADER_INSERT, UNMAPPED, UNMAPPED_FOR_REPLACEMENT};

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Storage {
    Known(u64, u64, u64),
    Candidate(u64, u64, u64, u64),
}

#[derive(Default)]
pub(super) struct Uses {
    pub all: u64,
    pub ready: u64,
    known: BTreeSet<Storage>,
    covered: BTreeSet<Storage>,
    unknown: BTreeSet<Storage>,
    pub first_seen: u64,
    pub first_before_ready: u64,
    pub first_bind_only: u64,
    pub created_unused: u64,
    pub late_write: u64,
    pub reused: u64,
    pub missing_free: u64,
}

impl Uses {
    pub fn generations(&self) -> (usize, usize, usize) {
        (self.covered.len(), self.known.len(), self.unknown.len())
    }

    fn add(&mut self, u: &Use) {
        self.all += 1;
        self.ready += u.ready as u64;
        match &u.storage {
            Storage::Known(..) => {
                self.known.insert(u.storage.clone());
                if u.ready {
                    self.covered.insert(u.storage.clone());
                }
            }
            Storage::Candidate(..) => {
                self.unknown.insert(u.storage.clone());
            }
        }
        self.first_seen += u.first as u64;
        self.first_before_ready += u.before_ready as u64;
        self.late_write += u.invalidated as u64;
        self.reused += u.reused as u64;
        self.missing_free += u.missing_free as u64;
    }
}

#[derive(Default)]
pub(super) struct Publications {
    pub published: u64,
    pub ranges: u64,
    pub bytes: u128,
    pub used: u64,
    pub partial: u64,
    pub retired: u64,
    pub left_censored: u64,
    pub unknown_order: u64,
}

struct Use {
    storage: Storage,
    first: bool,
    ready: bool,
    before_ready: bool,
    invalidated: bool,
    reused: bool,
    missing_free: bool,
}

#[derive(Default)]
pub(super) struct Resources {
    pub uses: BTreeMap<(u64, u64, u64, String), Uses>,
    pub pubs: BTreeMap<u64, Publications>,
    pub unresolved: HashMap<u64, u64>,
    pub unchecked: BTreeSet<u64>,
    pub details: BTreeMap<(u64, u64, String, String, &'static str), u64>,
}

fn shader_insert(cap: &Capture, pub_row: &Row) -> Option<(u64, u64)> {
    let mut defs = cap.children(pub_row.id, Tag::Words).filter(|r| r.w[0] == SHADER_INSERT && r.w[1] == 0);
    let def = cap.definition(defs.next()?.id, SHADER_INSERT)?;
    if defs.next().is_some() {
        return None;
    }
    match def.as_slice() {
        [order, code::disposition::COMPLETE, previous]
            if *order != 0 && *order != U && *previous != U && pub_row.w[2] != 0 && pub_row.w[2] != U =>
        {
            Some((*order, *previous))
        }
        _ => None,
    }
}

pub(super) fn collect(cap: &Capture, lower: &Lower) -> Resources {
    let mut result = Resources::default();
    let mut pub_ranges = Vec::new();
    let mut changes = Vec::new();
    let mut commits = HashMap::<u64, Vec<(&Row, u64)>>::new();
    let mut insertions = HashMap::<u64, Vec<(&Row, u64)>>::new();
    let mut retired = BTreeSet::new();
    for r in &cap.rows {
        let w = r.w;
        if r.tag == Tag::Publish as u16 && !(cap.meta.version == 4 && w[0] == super::super::watch::MESH_READY) {
            let counts = result.pubs.entry(w[0]).or_default();
            counts.published += 1;
            if let Some(rng) = range(w[3], w[4]) {
                counts.ranges += 1;
                counts.bytes += u128::from(w[4]);
                pub_ranges.push((rng, r));
            }
            counts.left_censored += cap.crosses_off(cap.meta.boot.1, r.tick) as u64;
            if w[0] == SHADER {
                if let Some((order, previous)) = shader_insert(cap, r) {
                    commits.entry(w[2]).or_default().push((r, order));
                    insertions.entry(w[3]).or_default().push((r, order));
                    if previous != 0 {
                        retired.insert((w[0], previous));
                    }
                } else {
                    counts.unknown_order += 1;
                }
            }
        } else if r.tag == Tag::Lifetime as u16
            && matches!(w[0], MAPPING_CHANGE | MAPPED | UNMAPPED | UNMAPPED_FOR_REPLACEMENT | DIRECT_FREED)
        {
            if let Some(rng) = range(w[3], w[4]) {
                changes.push((rng, r));
            } else if (w[3], w[4]) == (U, U) {
                // A lifetime with an unknown extent can still name storage.
                changes.push((0..U, r));
            }
        } else if r.tag == Tag::Sync as u16 && matches!(w[7], code::sync::COMMITTED_WRITE | code::sync::PUBLISH) {
            if let Some(rng) = range(w[4], w[5]) {
                changes.push((rng, r));
            }
        }
    }
    let publications = Intervals::new(pub_ranges);
    let changes = Intervals::new(changes);
    let mut used = BTreeSet::new();
    let mut partial = BTreeSet::new();
    let mut observed = BTreeSet::new();
    let mut cmds = lower.commands.iter().filter(|c| c.executed).collect::<Vec<_>>();
    cmds.sort_unstable_by_key(|c| cap.get(c.id).map(|r| (r.tick, r.id)));
    for cmd in cmds {
        let Some(outcome) = cap.get(cmd.id) else { continue };
        let mut slots = cap.children(cmd.id, Tag::Slot).collect::<Vec<_>>();
        let mut stages = cap.children(cmd.id, Tag::Stage).collect::<Vec<_>>();
        // A shared packet binding can only stand for its sole member.
        if outcome.w[5] == 1 {
            if slots.is_empty() {
                slots.extend(cap.children(cmd.origin.packet, Tag::Slot));
            }
            if stages.is_empty() {
                stages.extend(cap.children(cmd.origin.packet, Tag::Stage));
            }
        }
        for stage in &stages {
            slots.extend(cap.children(stage.id, Tag::Slot));
        }
        if slots.is_empty() && stages.is_empty() {
            result.unchecked.insert(cmd.id);
        }
        for stage in stages {
            let [_, base, registration, ..] = stage.w;
            let publication = commits.get(&registration).and_then(|rows| {
                let [(p, order)] = rows.as_slice() else { return None };
                (base != U
                    && !cap.crosses_off(p.tick, stage.tick)
                    && p.w[3] == base
                    && range(p.w[3], p.w[4]).is_some()
                    && !insertions.get(&base).into_iter().flatten().any(|(later, seq)| seq > order && !cap.before(stage, later)))
                .then_some(*p)
            });
            let known = registration != U && registration != 0 && base != U;
            let storage = if known {
                Storage::Known(SHADER, base, registration)
            } else {
                Storage::Candidate(SHADER, stage.w[0], base, stage.id)
            };
            let invalidated = publication
                .and_then(|p| range(p.w[3], p.w[4]).map(|r| (p, r)))
                .is_some_and(|(p, rng)| changes.query(&rng).any(|(_, r)| r.tick <= stage.tick && !cap.before(r, p)));
            // The actual selected registration is a consume witness. Its
            // matching insertion may be logged after this selection.
            let ready = publication.is_some() && !invalidated;
            if ready {
                used.insert(publication.unwrap().id);
            }
            let first = observed.insert(storage.clone());
            let Some(flip) = cmd.flip else { continue };
            let key = (flip, cmd.origin.q, cmd.kind, "shader".to_string());
            result.uses.entry(key).or_default().add(&Use {
                storage,
                first,
                ready,
                before_ready: false,
                invalidated,
                reused: publication.and_then(|p| shader_insert(cap, p)).is_some_and(|(_, old)| old != 0),
                missing_free: false,
            });
            if !ready {
                *result.unresolved.entry(cmd.id).or_default() += 1;
                *result
                    .details
                    .entry((cmd.origin.q, cmd.kind, cmd.family.clone(), "shader".into(), "shader_generation_unproven"))
                    .or_default() += 1;
            }
        }
        for slot in slots {
            let [kind, packed, token, base, offset, bytes, _, access] = slot.w;
            if access != U && access & (code::slot_access::NULL | code::slot_access::UNBOUND) != 0 {
                // These are binding states with no underlying resource use.
                continue;
            }
            let resource = match (kind, packed >> 48) {
                (_, code::stage::INDEX) => "index".into(),
                (_, code::stage::ARGUMENTS) => "argument".into(),
                (_, code::stage::ATTACHMENTS) => "attachment".into(),
                (code::resource::IMAGE, _) => "image".into(),
                (code::resource::BUFFER, _) => "buffer".into(),
                (code::resource::SAMPLER, _) => "sampler".into(),
                _ => super::num(kind),
            };
            let rng = (base != U && offset != U).then(|| base.checked_add(offset)).flatten().and_then(|b| range(b, bytes));
            let mut overlap = Vec::new();
            if let Some(ref rng) = rng {
                overlap.extend(publications.query(rng).filter(|(_, r)| r.w[0] != SHADER));
            }
            let mut invalidated = false;
            let mut before_ready = false;
            for (written, p) in &overlap {
                if !within(written, rng.as_ref().unwrap()) {
                    partial.insert(p.id);
                    continue;
                }
                if token == U || token == 0 || token != p.w[2] {
                    continue;
                }
                before_ready |= cap.before(slot, p);
                let changed = changes.query(rng.as_ref().unwrap()).any(|(_, r)| p.tick <= r.tick && r.tick <= slot.tick);
                invalidated |= changed;
                // A matching number alone does not establish cross-lane
                // storage, view, mip, content-version or completion identity.
            }
            let storage = Storage::Candidate(
                kind,
                base,
                token,
                if token != U && token != 0 && base != U {
                    0
                } else {
                    // Unknown tokens do not collapse all unknown storage into one
                    // optimistic candidate. Retain the independently observed use.
                    slot.id
                },
            );
            let first = observed.insert(storage.clone());
            let Some(flip) = cmd.flip else { continue };
            let key = (flip, cmd.origin.q, cmd.kind, resource.clone());
            result.uses.entry(key).or_default().add(&Use {
                storage,
                first,
                ready: false,
                before_ready,
                invalidated,
                reused: overlap.iter().map(|(_, p)| (p.w[1], p.w[2])).collect::<BTreeSet<_>>().len() > 1,
                missing_free: token != U && base != U,
            });
            *result.unresolved.entry(cmd.id).or_default() += 1;
            *result
                .details
                .entry((
                    cmd.origin.q,
                    cmd.kind,
                    cmd.family.clone(),
                    resource,
                    if rng.is_none() || packed == U {
                        "unknown_use_range"
                    } else if invalidated {
                        "intervening_change"
                    } else if overlap.is_empty() {
                        "no_publisher"
                    } else {
                        "storage_version_or_order_unproven"
                    },
                ))
                .or_default() += 1;
        }
    }
    for r in cap.rows.iter().filter(|r| r.tag == Tag::Publish as u16) {
        let counts = result.pubs.entry(r.w[0]).or_default();
        counts.used += used.contains(&r.id) as u64;
        counts.partial += partial.contains(&r.id) as u64;
        counts.retired += retired.contains(&(r.w[0], r.w[2])) as u64;
    }
    result
}
