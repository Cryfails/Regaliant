use super::super::{Tag, U, code};
use super::reconcile::{Command, Join, Lower, SIDE};
use super::wire::Capture;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

type Path = Vec<[u64; 6]>;
type Role = (u64, u64, Vec<Path>);
type Stream = Vec<(Role, Vec<usize>)>;
type SequenceKey = (u64, u64, u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Previous {
    Found(usize),
    Ambiguous,
    Missing,
}

// Build roles from observed packet structure. Addresses, code, descriptors
// and signatures are never inputs to this step.
fn correspondence(cap: &Capture, lower: &Lower, complete: bool) -> Vec<Previous> {
    let mut result = vec![Previous::Missing; lower.commands.len()];
    let mut split = vec![false; lower.commands.len()];
    if !complete {
        return result;
    }
    let mut packet_order = BTreeMap::<SequenceKey, Vec<_>>::new();
    for origin in lower.origins.values() {
        packet_order.entry((origin.q, origin.submit, origin.original)).or_default().push((
            &origin.rank,
            &origin.path,
            origin.api,
        ));
    }
    let roles: BTreeMap<_, Role> = packet_order
        .into_iter()
        .map(|(key, mut packets)| {
            packets.sort_unstable();
            packets.dedup();
            (key, (packets[0].2, key.2, packets.into_iter().map(|(_, path, _)| path.clone()).collect()))
        })
        .collect();
    let mut commands = BTreeMap::<(u64, SequenceKey), Vec<usize>>::new();
    let mut role_flips = BTreeMap::<SequenceKey, BTreeSet<Option<u64>>>::new();
    for (i, c) in lower.commands.iter().enumerate().filter(|(_, c)| c.executed && c.kind < SIDE) {
        let o = &c.origin;
        let key = (o.q, o.submit, o.original);
        role_flips.entry(key).or_default().insert(c.flip);
        if let Some(flip) = c.flip {
            commands.entry((flip, key)).or_default().push(i);
        }
    }
    let mut streams = BTreeMap::<(u64, u64), Stream>::new();
    for ((flip, key), mut indices) in commands {
        let Some(role) = roles.get(&key) else { continue };
        indices.sort_unstable_by_key(|&i| {
            let c = &lower.commands[i];
            (&c.origin.rank, &c.origin.path, c.ordinal, c.kind)
        });
        if role_flips[&key].len() != 1 {
            for &i in &indices {
                split[i] = true;
                result[i] = Previous::Ambiguous;
            }
        }
        streams.entry((flip, key.0)).or_default().push((role.clone(), indices));
    }
    let measured = cap.flips.iter().map(|f| f.n).collect::<BTreeSet<_>>();
    for (&(flip, q), current) in &streams {
        let Some(previous_flip) = flip.checked_sub(1).filter(|n| measured.contains(n)) else { continue };
        let Some(previous) = streams.get(&(previous_flip, q)) else { continue };
        let roles_equal = current.iter().map(|(r, _)| r).eq(previous.iter().map(|(r, _)| r));
        let mut multiplicity = BTreeMap::<_, usize>::new();
        for (role, _) in current {
            *multiplicity.entry(role).or_default() += 1;
        }
        if !roles_equal {
            for (_, group) in current {
                for &i in group {
                    result[i] = Previous::Ambiguous;
                }
            }
            continue;
        }
        for ((role, now), (_, before)) in current.iter().zip(previous) {
            let occurrence = |i: usize| {
                let c = &lower.commands[i];
                (&c.origin.rank, &c.origin.path, c.ordinal, c.kind)
            };
            let unique = multiplicity[role] == 1
                && now.iter().copied().map(occurrence).eq(before.iter().copied().map(occurrence))
                && now.windows(2).all(|p| occurrence(p[0]) != occurrence(p[1]))
                && before.iter().all(|&i| !split[i]);
            for (position, &i) in now.iter().enumerate() {
                if unique && result[i] != Previous::Ambiguous {
                    result[i] = Previous::Found(before[position]);
                } else {
                    result[i] = Previous::Ambiguous;
                }
            }
        }
    }
    result
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Canonical {
    path: u64,
    words: Vec<u64>,
}

#[derive(Default)]
struct Signatures {
    ids: HashMap<Arc<Canonical>, usize>,
    digests: HashMap<(usize, u64, u64), usize>,
    definitions: HashMap<(usize, u64, u64, u64), Option<usize>>,
    collisions: BTreeSet<(usize, u64, u64)>,
}

// Expand capture-local references before comparing across writers or flips.
fn program_words(cap: &Capture, id: u64) -> Option<Vec<u64>> {
    let refs = cap.definition(id, code::words::PROGRAM)?;
    let (&n, rest) = refs.split_first()?;
    let (&pipeline, stages) = rest.split_last()?;
    if n > 16 || stages.len() != 2 * n as usize { return None; }
    let mut body = vec![n];
    for stage in stages.chunks_exact(2) {
        body.push(stage[0]);
        if stage[1] == 0 {
            body.push(0);
            continue;
        }
        let kind = cap.get(stage[1])?.w[0];
        if !matches!(kind, code::words::STAGE_KEY | code::words::GENERATED_STAGE) { return None; }
        let key = cap.definition(stage[1], kind)?;
        body.extend([kind, key.len() as u64]);
        body.extend(key);
    }
    body.extend(cap.definition(pipeline, code::words::PIPELINE_KEY)?);
    Some(body)
}

impl Signatures {
    fn read(&mut self, cap: &Capture, cmd: &Command, part: usize) -> Option<usize> {
        let component = [code::signature::PROGRAM, code::signature::BOUND][part];
        let mut rows = cap.children(cmd.id, Tag::Signature).filter(|r| r.w[0] == component);
        let row = rows.next()?;
        if rows.next().is_some() {
            return None;
        }
        let [_, definition, lo, hi, flags, count, path, _] = row.w;
        if definition == U || flags != 1 || path == U || (part == 1 && count == U) {
            return None;
        }
        let key = (part, definition, path, count);
        let id = if let Some(&value) = self.definitions.get(&key) {
            value?
        } else {
            let body = if part == 0 {
                program_words(cap, definition)
            } else {
                cap.definition(definition, code::words::BOUND_SET).filter(|w| count == 0 && w.as_slice() == [0])
            }
                .map(|mut words| {
                    if part == 1 {
                        words.insert(0, count);
                    }
                    let value = Arc::new(Canonical { path, words });
                    let next = self.ids.len();
                    *self.ids.entry(value).or_insert(next)
                });
            self.definitions.insert(key, body);
            body?
        };
        let digest = (part, lo, hi);
        if lo != U && hi != U && *self.digests.entry(digest).or_insert(id) != id {
            self.collisions.insert(digest);
        }
        Some(id)
    }
}

#[derive(Default)]
pub(super) struct RepeatCount {
    pub same: u64,
    pub changed: u64,
    pub unknown: u64,
    pub ambiguous: u64,
    pub no_previous: u64,
}

impl RepeatCount {
    pub fn comparable(&self) -> u64 {
        self.same + self.changed
    }
    pub fn all(&self) -> u64 {
        self.comparable() + self.unknown + self.ambiguous + self.no_previous
    }
}

#[derive(Default)]
pub(super) struct Distinct {
    pub uses: u64,
    pub program: BTreeSet<usize>,
    pub bound: BTreeSet<usize>,
    pub pair: BTreeSet<(usize, usize)>,
    pub incomplete: u64,
}

type RepeatKey = (u64, u64, String, u64, u64, usize);
type DistinctKey = (&'static str, String, String, u64);

#[derive(Default)]
pub(super) struct Repeat {
    pub counts: BTreeMap<RepeatKey, RepeatCount>,
    pub distinct: BTreeMap<DistinctKey, Distinct>,
    pub digest_collisions: usize,
}

pub(super) fn collect(cap: &Capture, lower: &Lower) -> Repeat {
    let mut output = Repeat::default();
    let adjacent = correspondence(
        cap,
        lower,
        cap.faults.is_empty() && lower.faults.is_empty() && cap.meta.drops() == 0 && cap.flips.len() == 8,
    );
    let mut signatures = Signatures::default();
    let sigs: Vec<_> = lower
        .commands
        .iter()
        .map(|c| if c.executed { [signatures.read(cap, c, 0), signatures.read(cap, c, 1)] } else { [None; 2] })
        .collect();
    output.digest_collisions = signatures.collisions.len();
    for (i, c) in lower.commands.iter().enumerate().filter(|(_, c)| c.executed && c.flip.is_some() && c.kind < SIDE) {
        let mut classes = BTreeSet::from([U]);
        for id in [c.id, c.origin.packet] {
            for row in cap.children(id, Tag::Class) {
                if row.w[0] == c.kind
                    && row.w[2] != U
                    && row.w[2] != 0
                    && (id == c.id || cap.get(c.id).is_some_and(|r| r.w[5] == 1))
                {
                    classes.insert(row.w[1]);
                }
            }
        }
        let previous = adjacent[i];
        for class in classes {
            for part in 0..3 {
                for (flip, q, family) in [
                    (c.flip.unwrap(), c.origin.q, c.family.clone()),
                    (c.flip.unwrap(), U, c.family.clone()),
                    (U, U, c.family.clone()),
                    (U, U, "all".into()),
                ] {
                    let counts = output.counts.entry((flip, q, family, c.kind, class, part)).or_default();
                    match previous {
                        Previous::Missing => counts.no_previous += 1,
                        Previous::Ambiguous => counts.ambiguous += 1,
                        Previous::Found(j) => match comparison(sigs[i], sigs[j], part) {
                            Some(true) => counts.same += 1,
                            Some(false) => counts.changed += 1,
                            None => counts.unknown += 1,
                        },
                    }
                }
            }
        }
        let mut identity = [const { None }; 3];
        if let Join::Explained(owner) = c.join {
            // Within an explicitly scoped activation each ID is stable.
            // V1 carries no general cross-activation object lifetime witness.
            let mut rows = cap.children(owner, Tag::Identity);
            if let Some(row) = rows.next().filter(|_| rows.next().is_none()) {
                for (column, slot) in [3, 4, 5].into_iter().zip(&mut identity) {
                    if row.w[column] != U && row.w[column] != 0 {
                        *slot = Some(format!("{owner:x}.{:x}", row.w[column]));
                    }
                }
            }
        }
        let tuple = match &identity {
            [Some(a), Some(b), Some(p)] => Some(format!("{a},{b},{p}")),
            _ => None,
        };
        for (name, key) in ["item", "material", "pass", "item,material,pass"].into_iter().zip(identity.into_iter().chain([tuple]))
        {
            let known = key.is_some();
            let stats =
                output.distinct.entry((name, key.unwrap_or_else(|| "unknown".into()), c.family.clone(), c.kind)).or_default();
            stats.uses += 1;
            let [program, bound] = sigs[i];
            if known {
                if let Some(p) = program {
                    stats.program.insert(p);
                }
                if let Some(b) = bound {
                    stats.bound.insert(b);
                }
                if let (Some(p), Some(b)) = (program, bound) {
                    stats.pair.insert((p, b));
                }
            }
            stats.incomplete += (!known || program.is_none() || bound.is_none()) as u64;
        }
    }
    output
}

fn comparison(a: [Option<usize>; 2], b: [Option<usize>; 2], part: usize) -> Option<bool> {
    match part {
        0 | 1 => Some(a[part]? == b[part]?),
        _ => Some((a[0]?, a[1]?) == (b[0]?, b[1]?)),
    }
}
