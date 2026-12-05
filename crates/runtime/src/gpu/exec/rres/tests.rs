use super::*;
use ash::vk::Handle;
use crate::gpu::native_pass::direct::count_allocations;

const A: u64 = 0x10_0000_1000;
const B: u64 = 0x10_0000_f000;
const MAP: u64 = 6;

#[derive(Debug, PartialEq, Eq)]
struct FakeExecutor {
    late: Vec<Range>,
    seen: [Range; 64],
    late_map_gen: u64,
    min_want: u32,
}

impl FakeExecutor {
    fn new() -> Self {
        Self { late: Vec::with_capacity(4), seen: [(0, 0); 64], late_map_gen: 0, min_want: u32::MAX }
    }

    fn place_try(&self, base: u64, available: bool) -> Result<Placement, Refusal> {
        if !available {
            return Err(Refusal::BufferPlace("memo_miss"));
        }
        Ok(Placement {
            binding: (vk::Buffer::from_raw(9), base - MIRROR_BASE, PAGE),
            want: if base == B { 8 } else { 9 },
            update: Update::Late((base, base + PAGE)),
            walk: 1,
        })
    }

    fn old_draw(&mut self, base: u64) -> vk::DescriptorBufferInfo {
        late_append(&mut self.late, &mut self.seen, &mut self.late_map_gen, (base, base + PAGE), || MAP);
        self.min_want = self.min_want.min(if base == B { 8 } else { 9 });
        vk::DescriptorBufferInfo { buffer: vk::Buffer::from_raw(9), offset: base - MIRROR_BASE, range: PAGE }
    }

    fn commit(&mut self, answers: &[Placement]) -> Result<(), Refusal> {
        check_late_room(&self.late, answers)?;
        for answer in answers {
            apply(answer, &mut self.late, &mut self.seen, &mut self.late_map_gen, &mut self.min_want, MAP);
        }
        Ok(())
    }

    fn flushed(&mut self) -> Vec<Range> {
        self.late.sort_unstable();
        late_intervals(&self.late).into_iter().map(|(lo, hi, _)| (lo, hi)).collect()
    }
}

fn info(info: vk::DescriptorBufferInfo) -> Binding {
    (info.buffer, info.offset, info.range)
}

#[test]
fn rres_refused_slot_37_walk_leaves_the_old_draw_in_control() {
    assert_eq!(late_slot((A, A + PAGE)), 37);
    assert_eq!(late_slot((B, B + PAGE)), 37);
    let mut refused = FakeExecutor::new();
    let mut control = FakeExecutor::new();
    let (_, allocations) = count_allocations(|| {
        assert!(refused.place_try(A, true).is_ok());
        assert!(refused.place_try(B, true).is_ok());
        assert!(matches!(refused.place_try(A, false), Err(Refusal::BufferPlace("memo_miss"))));
    });
    assert_eq!(allocations, 0);
    assert_eq!(refused, control);
    for base in [A, B, A] {
        assert_eq!(info(refused.old_draw(base)), info(control.old_draw(base)));
    }
    assert_eq!(refused, control);
    assert_eq!(refused.flushed(), [(A, A + PAGE), (B, B + PAGE)]);
    assert_eq!(refused.flushed(), control.flushed());
}

#[test]
fn rres_won_slot_37_walk_commits_once_per_distinct_range() {
    let mut won = FakeExecutor::new();
    let mut control = FakeExecutor::new();
    let (answers, allocations) = count_allocations(|| {
        let answers = [won.place_try(A, true).unwrap(), won.place_try(B, true).unwrap()];
        won.commit(&answers).unwrap();
        answers
    });
    assert_eq!(allocations, 0);
    for i in [0, 1, 0] {
        let base = [A, B][i];
        assert_eq!(answers[i].binding, info(control.old_draw(base)));
    }
    // The old A,B,A order appends A twice after B evicts it from slot 37.
    // The won walk commits only the two distinct ranges.
    assert_eq!((won.late.len(), control.late.len()), (2, 3));
    assert_eq!((won.late_map_gen, won.min_want), (control.late_map_gen, control.min_want));
    assert_eq!(won.flushed(), [(A, A + PAGE), (B, B + PAGE)]);
    assert_eq!(won.flushed(), control.flushed());
}

#[test]
fn rres_late_room_rejects_only_the_oversize_walk() {
    let mut exec = FakeExecutor::new();
    let answer = exec.place_try(A, true).unwrap();
    let too_many = vec![answer; exec.late.capacity() + 1];
    let (result, allocations) = count_allocations(|| exec.commit(&too_many));
    assert_eq!((result, allocations), (Err(Refusal::LateRoom), 0));
    assert!(exec.late.is_empty());
    assert_eq!(exec.commit(&[answer]), Ok(()));
}

#[test]
fn rres_commit_map_refuses_before_the_claim_on_generation_change() {
    assert_eq!(check_commit_map(MAP, MAP + 1, None), Err(Refusal::MapMoved));
    assert_eq!(check_commit_map(MAP, MAP, Some(MAP - 1)), Err(Refusal::MapMoved));
    assert_eq!(check_commit_map(MAP, MAP, Some(MAP)), Ok(()));
}

/// RRES.31: a walk is good only on the executor that made it.
#[test]
fn rres31_walk_from_another_executor_refuses_batch() {
    assert_eq!(check_walk_executor(7, 7), Ok(()));
    assert_eq!(check_walk_executor(7, 8), Err(Refusal::Batch));
}

/// RRES.31: every answer must come from the walk it is committed with.
#[test]
fn rres31_answer_from_another_walk_refuses_batch() {
    let exec = FakeExecutor::new();
    let own = exec.place_try(A, true).unwrap();
    assert_eq!(check_answers(1, &[own, own]), Ok(()));
    let other = Placement { walk: 2, ..own };
    assert_eq!(check_answers(1, &[own, other]), Err(Refusal::Batch));
    assert_eq!(check_answers(1, &[]), Ok(()));
}

/// RRES.31: walk serials are never 0 and never repeat.
#[test]
fn rres31_walk_serials_are_unique() {
    let a = PLACE_SERIAL.fetch_add(1, Relaxed).max(1);
    let b = PLACE_SERIAL.fetch_add(1, Relaxed).max(1);
    assert!(a != 0 && b > a);
}

/// RRES.31: commit checks the executor and the answers before anything else that could write.
#[test]
fn rres31_commit_checks_come_before_the_claim() {
    let src = include_str!("../rres.rs");
    let commit = &src[src.find("pub(in crate::gpu) fn commit(").unwrap()..];
    let checks = commit.find("check_answers(walk.serial, answers)?").unwrap();
    assert!(checks < commit.find("claim()").unwrap());
    assert!(checks < commit.find("apply(answer").unwrap());
}
