//! The CPU blank flip is named `Lost::Blank` (row `fuvoclockblank`): the title's own
//! `sceVideoOutSubmitFlip` of buffer -1 (FACTS.md item 1: two per boot) counts in the native
//! present's lost-flip row like every other flip the display does not show, and nothing is
//! presented for it (the last picture stays). The tests use a recording closure in place of
//! `present::note_lost`, so the present worker's own exact-count tests never see these flips.

use super::*;
use crate::gpu::native_frame::present::Lost;

fn flip(index: i32, cpu: bool) -> Flip {
    Flip { index, arg: 0, submit_tsc: 1, ready: true, ticket: 0, cpu }
}

/// What `note_cpu_flip` reports for a flip: its name and the lost kinds it named.
fn run(f: &Flip, native: bool) -> (Option<&'static str>, Vec<Lost>) {
    let mut lost = Vec::new();
    let name = super::note_cpu_flip(f, 1, || native, |k| lost.push(k));
    (name, lost)
}

#[test]
fn a_cpu_flip_with_index_minus_one_counts_one_blank() {
    // Native or not, the old presenter or the native one: no buffer is no picture.
    for native in [false, true] {
        assert_eq!(run(&flip(-1, true), native), (Some("cpu_flip_blank"), vec![Lost::Blank]), "native {native}");
    }
    // Any negative index is the same blank flip, once each.
    for index in [-1, -2, i32::MIN] {
        assert_eq!(run(&flip(index, true), true).1, vec![Lost::Blank], "index {index}");
    }
    // It is named by the same token the worker's blank flips carry.
    assert_eq!(Lost::Blank.name(), crate::gpu::native_frame::livepresent::name::PRESENT_FLIP_BLANK);
}

#[test]
fn a_flip_with_a_real_index_counts_no_blank_and_a_gpu_flip_none() {
    // Must change nothing: a CPU flip with a buffer names `cpu_flip_not_presented` (native only)
    // but is not a lost blank; a GPU flip, with or without a buffer, is never named here.
    for index in [0, 1, 2, 5, 15] {
        assert_eq!(run(&flip(index, true), true), (Some("cpu_flip_not_presented"), vec![]), "index {index}");
        assert_eq!(run(&flip(index, true), false), (None, vec![]), "index {index}");
        assert_eq!(run(&flip(index, false), true), (None, vec![]), "gpu index {index}");
    }
    for native in [false, true] {
        assert_eq!(run(&flip(-1, false), native), (None, vec![]), "a GPU flip is counted by the worker, not here");
    }
}

#[test]
fn the_thread_names_the_blank_through_note_lost_and_shows_no_buffer_for_it() {
    let src = include_str!("../videoout.rs").replace("\r\n", "\n");
    let at = src.find("\nfn vblank_thread(").expect("fn vblank_thread") + 1;
    let end = src[at..].find("\n}\n").expect("end of vblank_thread") + at;
    let thread = &src[at..end];
    // The one call: the real counter is handed in where the thread notes a shown CPU flip.
    assert_eq!(thread.matches("note_cpu_flip(&f, p.count, native_presents, crate::gpu::native_frame::present::note_lost);").count(), 1);
    // A flip with no buffer sets no picture to present: `show` is assigned only behind `f.index >= 0`.
    let guard = thread.find("if f.index >= 0 {").expect("the index guard");
    let assign = thread.find("show = p.buffers[f.index as usize];").expect("the show assignment");
    assert!(guard < assign && assign - guard < 60, "show is set only for a real index");
    assert_eq!(thread.matches("show = ").count(), 1, "the one guarded assignment");
}
