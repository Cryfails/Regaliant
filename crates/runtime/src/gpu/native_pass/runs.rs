use std::fmt::Write;
use std::ops::AddAssign;

use super::game::WalkInputs;
use super::witness::IndirectOperands;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Record {
    base: u64,
    offset: u32,
    index_count: Option<u32>,
}

impl From<IndirectOperands> for Record {
    fn from(args: IndirectOperands) -> Self {
        Self { base: args.base, offset: args.offset, index_count: args.words.map(|words| words[0]) }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct Material {
    pointer: u64,
    technique: i32,
}

pub(super) type TitleMember = (u16, Material);

pub(super) fn title_members(inputs: &WalkInputs, technique: i32) -> Option<Vec<TitleMember>> {
    inputs.members.get().ok()?.iter().map(|member| {
        let run = inputs.runs.get(member.run)?.material.get().ok()?;
        Some((member.visible.bit, Material { pointer: run.pointer, technique }))
    }).collect()
}

#[derive(Default)]
pub(super) struct Runs {
    walks: u64,
    members: u64,
    runs: u64,
    max: u64,
    contiguous_runs: u64,
    contiguous_members: u64,
    records_read: u64,
    zero_count_members: u64,
    members_per_walk_max: u64,
}

struct Run {
    material: Material,
    members: u64,
    contiguous: bool,
    last: Option<(u64, u32)>,
}

impl Runs {
    pub(super) fn walk(members: impl IntoIterator<Item = (Material, Option<Record>)>) -> Self {
        let mut result = Self { walks: 1, ..Self::default() };
        let mut run: Option<Run> = None;
        for (material, operands) in members {
            result.members += 1;
            if let Some(index_count) = operands.and_then(|args| args.index_count) {
                result.records_read += 1;
                result.zero_count_members += u64::from(index_count == 0);
            }
            let record = operands.filter(|args| args.base != 0).map(|args| (args.base, args.offset));
            if let Some(current) = run.as_mut().filter(|current| current.material == material) {
                current.members += 1;
                current.contiguous &= current.last.zip(record).is_some_and(|((base, offset), (next_base, next_offset))| {
                    base == next_base && offset.checked_add(20) == Some(next_offset)
                });
                current.last = record;
            } else {
                result.finish(run.replace(Run { material, members: 1, contiguous: record.is_some(), last: record }));
            }
        }
        result.finish(run);
        result.members_per_walk_max = result.members;
        result
    }

    fn finish(&mut self, run: Option<Run>) {
        if let Some(run) = run {
            self.runs += 1;
            self.max = self.max.max(run.members);
            if run.contiguous {
                self.contiguous_runs += 1;
                self.contiguous_members += run.members;
            }
        }
    }

    pub(super) fn render(&self, label: &str, out: &mut String) {
        let mean = if self.runs == 0 { 0.0 } else { self.members as f64 / self.runs as f64 };
        let zero = if self.records_read == 0 { "-".to_owned() } else { self.zero_count_members.to_string() };
        let _ = writeln!(out, "NPASS RUNS label={label} walks={} members={} runs={} members_per_run_mean={mean:.3} members_per_run_max={} contiguous_runs={} contiguous_members={} zero_count_members={zero} members_per_walk_max={}",
            self.walks, self.members, self.runs, self.max, self.contiguous_runs, self.contiguous_members, self.members_per_walk_max);
    }
}

impl AddAssign<&Self> for Runs {
    fn add_assign(&mut self, other: &Self) {
        self.walks += other.walks;
        self.members += other.members;
        self.runs += other.runs;
        self.max = self.max.max(other.max);
        self.contiguous_runs += other.contiguous_runs;
        self.contiguous_members += other.contiguous_members;
        self.records_read += other.records_read;
        self.zero_count_members += other.zero_count_members;
        self.members_per_walk_max = self.members_per_walk_max.max(other.members_per_walk_max);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_runs_contiguity_and_known_zero_indices() {
        let a = Material { pointer: 1, technique: 2 };
        let b = Material { pointer: 1, technique: 3 };
        let c = Material { pointer: 2, technique: 3 };
        let args = |base, offset, index_count| Some(Record { base, offset, index_count });
        let mut runs = Runs::walk([
            (a, args(8, 0, Some(7))),
            (a, args(8, 20, Some(0))),
            (a, args(8, 40, None)),
            (b, args(8, 60, None)),
            (b, args(9, 80, None)),
            (c, args(9, 100, None)),
            (c, None),
        ]);
        runs += &Runs::walk([(a, args(8, 120, None))]);
        let mut out = String::new();
        runs.render("L", &mut out);
        assert_eq!(out, "NPASS RUNS label=L walks=2 members=8 runs=4 members_per_run_mean=2.000 members_per_run_max=3 contiguous_runs=2 contiguous_members=4 zero_count_members=1 members_per_walk_max=7\n");
        out.clear();
        Runs::walk([(a, None)]).render("L", &mut out);
        assert!(out.ends_with("contiguous_runs=0 contiguous_members=0 zero_count_members=- members_per_walk_max=1\n"));
    }

    #[test]
    fn live_walk_members_reach_the_runs_line() {
        use super::super::game::{GameMemory, GameScope, read_live_walk};
        // Index-setter (live) walks must still carry material identity.
        let mut regions: Vec<(u64, Vec<u8>)> = Vec::new();
        let words = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let quads = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        regions.push((0x1060, (2u32 | (1 << 16)).to_le_bytes().to_vec()));
        regions.push((0x2000, 0b1111u64.to_le_bytes().to_vec()));
        regions.push((0x3000, quads(&[0x4000, 0x4100, 0x4200, 0x4300, 0x4400])));
        regions.push((0x4000, words(&[0, 2])));
        regions.push((0x4100, words(&[0])));
        regions.push((0x4200, quads(&[0xa000, 0xb000])));
        regions.push((0x4300, vec![0; 32]));
        regions.push((0x4400, [1u32; 4].iter().flat_map(|x| x.to_le_bytes()).collect()));
        let read = |address: u64, out: &mut [u8]| {
            let (start, bytes) = regions.iter().find(|(start, bytes)| {
                address >= *start && address + out.len() as u64 <= start + bytes.len() as u64
            })?;
            let at = (address - start) as usize;
            out.copy_from_slice(&bytes[at..at + out.len()]);
            Some(())
        };
        let scope = GameScope::for_test(0x1000, 0x2000);
        let inputs = read_live_walk(&scope, &GameMemory::new(&read), 4, 0x3000, 1);
        let title = title_members(&inputs, 5).expect("live walk must have material identity");
        let runs = Runs::walk(title.into_iter().map(|(_, material)| (material, None)));
        let mut out = String::new();
        runs.render("L", &mut out);
        assert!(out.starts_with("NPASS RUNS label=L walks=1 members=4 runs=2 "), "{out}");
    }
}
