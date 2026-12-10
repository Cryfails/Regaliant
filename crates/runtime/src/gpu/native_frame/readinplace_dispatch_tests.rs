//! `reads_in_place_no_draw_time_copy` for a dispatch (rows L1-ex1-0031, 0129, 0139, 0140): the command binds the guest range it reads
//! and records no copy of it, no upload of its bytes and no wait for it. A child of `seam_consumer`, which owns the fakes.

use super::*;

/// A pattern the guest's buffer holds when the command is recorded, and the one the CPU leaves there afterwards.
const BEFORE: u32 = 0xC0DE_0001;
const AFTER: u32 = 0xC0DE_0002;

fn fill(t: &mut Rig, word: u32) {
    let at = (BUFFER - MEM) as usize;
    for i in 0..16 {
        t.arena.bytes[at + 4 * i..at + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
    }
}

/// What the dispatch recorded that could hold bytes of the buffer: the uploaded blocks, the CP writes, and every recorder call that
/// copies, fills, reads back (a submit and a wait) or waits.
fn assert_no_copy(t: &Rig, what: &str) {
    assert!(t.rec.cp_writes.is_empty(), "{what}: a CP write");
    assert!(t.rec.log.iter().all(|l| l.starts_with("buffer ") || l.starts_with("image ")), "{what}: {:?}", t.rec.log);
    let g = t.gpu.lock();
    for b in &g.blocks {
        assert!(!b.contains(&BEFORE) && !b.contains(&AFTER), "{what}: an uploaded block holds the buffer's bytes");
    }
}

/// Rows 0129 (tiny read-only binding), 0139 and 0140 (recorded upload and its race): the dispatch binds the arena run itself, whatever
/// the guest holds; the CPU rewriting the bytes after the record leaves the recorded stream, the uploaded blocks and the bound ranges
/// exactly as they were, and a second record of the same dispatch after the rewrite is the same stream.
#[test]
fn a_read_binding_is_the_guest_range_in_place_and_a_rewrite_after_the_record_changes_nothing_recorded() {
    let mut t = rig(vec![]);
    fill(&mut t, BEFORE);
    let p = hash_of(&READER);
    let regs = regs_for(READER_AT, TABLE);
    assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs), Verdict::Done, "{:?}", t.holes.0);
    assert_no_copy(&t, "first record");
    let (log_one, blocks_one, runs_one) = {
        let g = t.gpu.lock();
        (t.rec.log.clone(), g.blocks.clone(), g.runs.clone())
    };
    // The bound range is the arena run behind the V#: no staging buffer, the guest address as the offset.
    assert_eq!(runs_one[0].0[1], Desc::Storage { binding: 1, buffer: vk::Buffer::null(), offset: 0x2000, range: 64 });
    // The CPU rewrites the buffer after the record: nothing already recorded can change, and the same dispatch recorded again is the same.
    fill(&mut t, AFTER);
    {
        let g = t.gpu.lock();
        assert_eq!((&t.rec.log, &g.blocks, g.runs.len()), (&log_one, &blocks_one, 1));
    }
    assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs), Verdict::Done, "{:?}", t.holes.0);
    assert_no_copy(&t, "second record");
    let g = t.gpu.lock();
    assert_eq!(g.blocks[1], blocks_one[0], "the uploaded block is the same whatever the buffer holds");
    // (The fake device hands out each uploaded block at a new offset; the guest range itself is bound at the same place.)
    assert_eq!((&g.runs[1].0[1], &g.runs[1].1), (&runs_one[0].0[1], &runs_one[0].1), "the binding is the same whatever the buffer holds");
    assert_eq!(&t.rec.log[t.rec.log.len() / 2..], &log_one[..], "the recorder is told the same");
}

/// Row 0031: a one-group dispatch (the shape of the two level-load kernels of the old core's synchronous list) gets no completion wait,
/// for any program: the recorder is never asked to read back (a submit and a wait), and the same holds for a writer and for several
/// groups. The program is not looked at: the same two programs, any hash.
#[test]
fn a_dispatch_is_never_waited_for_after_it_is_recorded_whatever_the_program() {
    for (program, at, groups) in [(&READER[..], READER_AT, [1, 1, 1]), (&READER[..], READER_AT, [4, 1, 1]), (&WRITER[..], WRITER_AT, [1, 1, 1]), (&WRITER[..], WRITER_AT, [2, 2, 2])] {
        let mut t = rig(vec![]);
        let p = hash_of(program);
        assert_eq!(t.dispatch(&direct_packet(groups, 0), p, &regs_for(at, TABLE)), Verdict::Done, "{:?} {groups:?}: {:?}", at, t.holes.0);
        assert!(t.rec.log.iter().all(|l| !l.starts_with("read_back")), "{:?} {groups:?}: {:?}", at, t.rec.log);
        assert_eq!(t.gpu.lock().runs.len(), 1);
    }
}

/// The same through the live context (no unrun book): the dispatch is recorded in place with no copy and no wait.
#[test]
fn the_live_context_records_a_read_binding_in_place_too() {
    let mut t = rig(vec![]);
    t.live = true;
    fill(&mut t, BEFORE);
    let p = hash_of(&READER);
    assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done, "{:?}", t.holes.0);
    assert_no_copy(&t, "live record");
    assert_eq!(t.gpu.lock().runs[0].0[1], Desc::Storage { binding: 1, buffer: vk::Buffer::null(), offset: 0x2000, range: 64 });
}
