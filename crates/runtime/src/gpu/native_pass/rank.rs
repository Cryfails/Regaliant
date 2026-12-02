use std::fmt::Write;

use super::witness::Member;

const GROUPS: [&str; 12] = [
    "viewport_scissor", "input_assembly", "raster", "depth_bias", "depth",
    "stencil", "multisample", "blend_slots", "blend_constants_logic",
    "vertex_input", "formats", "attachments",
];
const VALUES: usize = 256;

// Zero marks a missing observation. Hash whole words in a fixed order.
#[derive(Clone, Copy)]
pub(in crate::gpu) struct Digest(u64);

impl Digest {
    pub(in crate::gpu) const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    pub(in crate::gpu) fn add(&mut self, word: u64) {
        self.0 = (self.0 ^ word).wrapping_mul(0x0100_0000_01b3);
    }

    pub(in crate::gpu) fn finish(self) -> u64 {
        self.0.max(1)
    }
}

pub(in crate::gpu) fn hash(words: impl IntoIterator<Item = u64>) -> u64 {
    let mut digest = Digest::new();
    for word in words {
        digest.add(word);
    }
    digest.finish()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct State(pub(in crate::gpu) [u64; GROUPS.len()]);

struct Rank<const N: usize> {
    counts: [(u64, u64); N],
    distinct: usize,
    members: u64,
    member_changes: u64,
    walk_changes: u64,
    walks: u64,
    dropped: u64,
}

impl<const N: usize> Rank<N> {
    fn new() -> Self {
        Self { counts: [(0, 0); N], distinct: 0, members: 0, member_changes: 0, walk_changes: 0, walks: 0, dropped: 0 }
    }

    fn observe(&mut self, hash: u64, previous: u64) {
        self.members += 1;
        self.member_changes += u64::from(previous != 0 && hash != previous);
        let start = (hash ^ (hash >> 32)) as usize % N;
        for i in 0..N {
            let (key, count) = &mut self.counts[(start + i) % N];
            if *count == 0 {
                *key = hash;
                self.distinct += 1;
            }
            if *key == hash {
                *count += 1;
                return;
            }
        }
        self.dropped += 1;
    }
}

#[derive(Default)]
struct Boundary {
    first: State,
    last: State,
}

pub(super) struct Ranking {
    ranks: [Rank<VALUES>; GROUPS.len()],
    // One boundary pair per completion, bounded by the completion inbox.
    boundaries: Vec<(u32, Boundary)>,
}

impl Ranking {
    pub(super) fn new() -> Self {
        Self { ranks: std::array::from_fn(|_| Rank::new()), boundaries: Vec::new() }
    }

    pub(super) fn walk(&mut self, ordinal: u32, members: &[Member]) {
        self.observe_walk(ordinal, members.iter().map(|member| member.draw.rank));
    }

    fn observe_walk(&mut self, ordinal: u32, states: impl IntoIterator<Item = State>) {
        let mut boundary = Boundary::default();
        let mut seen = [false; GROUPS.len()];
        for (i, state) in states.into_iter().enumerate() {
            if i == 0 {
                boundary.first = state;
            }
            for (group, &value) in state.0.iter().enumerate() {
                if value != 0 {
                    self.ranks[group].observe(value, boundary.last.0[group]);
                    seen[group] = true;
                }
            }
            boundary.last = state;
        }
        for (rank, seen) in self.ranks.iter_mut().zip(seen) {
            rank.walks += u64::from(seen);
        }
        self.boundaries.push((ordinal, boundary));
    }

    pub(super) fn render(mut self, label: &str, out: &mut String) {
        self.boundaries.sort_unstable_by_key(|&(ordinal, _)| ordinal);
        for pair in self.boundaries.windows(2) {
            let [(previous, a), (current, b)] = pair else { unreachable!() };
            if previous + 1 != *current {
                continue;
            }
            for (i, rank) in self.ranks.iter_mut().enumerate() {
                let (last, first) = (a.last.0[i], b.first.0[i]);
                rank.walk_changes += u64::from(last != 0 && first != 0 && last != first);
            }
        }
        for (group, rank) in GROUPS.iter().zip(self.ranks) {
            let (hash, count) = rank.counts.into_iter().max_by_key(|&(hash, count)| (count, hash)).unwrap();
            let _ = writeln!(out, "NPASS RANK label={label} group={group} members={} distinct={} member_changes={} walk_changes={} walks={} top={hash:016x}:{count} dropped={}",
                rank.members, rank.distinct, rank.member_changes, rank.walk_changes, rank.walks, rank.dropped);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(value: u64) -> State {
        let mut state = State::default();
        state.0[0] = value;
        state
    }

    #[test]
    fn counts_member_and_walk_changes_in_sample_order() {
        let mut ranks = Ranking::new();
        ranks.observe_walk(2, [state(3)]);
        ranks.observe_walk(0, [state(1), state(1), state(2)]);
        ranks.observe_walk(1, [state(1), State::default(), state(3)]);
        ranks.observe_walk(4, [state(2)]);
        let mut out = String::new();
        ranks.render("L", &mut out);
        assert_eq!(out.lines().next().unwrap(),
            "NPASS RANK label=L group=viewport_scissor members=7 distinct=3 member_changes=1 walk_changes=1 walks=4 top=0000000000000001:3 dropped=0");
        assert!(out.lines().nth(1).unwrap().contains("members=0 distinct=0"));
    }

    #[test]
    fn a_full_rank_still_counts_existing_values_and_changes() {
        let mut rank = Rank::<2>::new();
        for (value, previous) in [(1, 0), (3, 1), (5, 3), (1, 5)] {
            rank.observe(value, previous);
        }
        assert_eq!((rank.distinct, rank.members, rank.member_changes, rank.dropped), (2, 4, 3, 1));
        assert!(rank.counts.contains(&(1, 2)));
    }
}
