//! The words the job-group hooks read from the title's memory.

use super::*;

fn put64(at: u64, value: u64) { unsafe { (at as *mut u64).write_unaligned(value) } }
fn put32(at: u64, value: u32) { unsafe { (at as *mut u32).write_unaligned(value) } }

fn handle(n: u64) -> u64 { 0x5000u64.wrapping_add(0x10u64.wrapping_mul(n)) }

/// What H1 reads: the descriptor, the params block, the vector and G, as the title lays them out.
fn lay_out(base: u64, idx: i32) -> (u64, u64, u64) {
    let (d, p, vector, group) = (base + 0x100, base + 0x400, base + 0x500, base + 0x600);
    for n in 0..16 { put64(vector + 8 * n, handle(n)); }
    put32(p + 0xd0, idx as u32);
    put64(p + 0xd8, vector);
    put64(d + 0x88, group);
    put64(d + 0x98, handle(idx as u64));
    put64(d + 0xa8, if idx > 0 { handle(idx as u64 - 1) } else { 0 });
    put64(d + 0xb0, 0);
    put32(d + 0xb8, 0);
    put32(group, 1);
    put32(group + 4, 42);
    put32(group + 8, 9);
    (d, p, group)
}

#[test]
fn h1_reads_the_descriptor_the_vector_and_the_group_with_bounded_reads() {
    crate::mem::np12_unarmed_fixture(|base, _| {
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, 0x1000) };
        for idx in [0i32, 1, 7, 15] {
            let (d, p, group) = lay_out(base, idx);
            let words = read_kick(d, p, group).unwrap();
            let prev = if idx > 0 { handle(idx as u64 - 1) } else { 0 };
            assert_eq!(words, KickWords {
                g: group, p, idx, own: handle(idx as u64), prev,
                d_g: group, d_h: handle(idx as u64), d_prev: prev, d_value: 0, d_kind: 0,
                mode: 1, frame: 42, aux: 9,
            });
        }
        // Past the vector (the kick has no bounds check): the vector is not read.
        let (d, p, group) = lay_out(base, 16);
        let words = read_kick(d, p, group).unwrap();
        assert_eq!((words.idx, words.own, words.prev), (16, 0, 0));
        let (d, p, group) = lay_out(base, -1);
        assert_eq!(read_kick(d, p, group).map(|words| (words.idx, words.own, words.prev)), Some((-1, 0, 0)));
        // An unreadable word reads nothing.
        let (d, p, group) = lay_out(base, 3);
        assert_eq!(read_kick(0, p, group), None);
        assert_eq!(read_kick(d, 0, group), None);
        assert_eq!(read_kick(d, p, 0), None);
    });
}

#[test]
fn h2_and_h3_tell_the_job_runner_from_the_direct_mode_by_the_return_address() {
    crate::mem::np12_unarmed_fixture(|base, _| {
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, 0x1000) };
        let (_, _, group) = lay_out(base, 2);
        let image = crate::jobidle::image_base();
        let rbp = base + 0x800;
        for (ret, job) in [(0x83c463, true), (0x83c47e, true), (0xa08f88, false), (0x83c461, false), (0, false)] {
            put64(rbp + 8, image.wrapping_add(ret));
            assert_eq!(job_path(rbp), Some(job), "return {ret:#x}");
            assert_eq!(read_start(group, rbp), Some(StartWords { g: group, job, mode: 1, frame: 42, aux: 9 }));
        }
        assert_eq!(job_path(0), None);
        assert_eq!(read_start(0, rbp), None);
    });
}
