//! The job-group hooks of the game-order receipt: H1 at the kick that queues a SubmitJob, H2 where the job's closure
//! starts submitting, H3 where it ends (`clip::stamp::ue::serial`, "the cross-job edge").
//!
//! They are armed only with the clip stamp. The site flag is set by the arm only while the stamp's epoch is the arm's
//! (`sites::arm`), and `sites::dispatch` checks the stamp's epoch again before any handler here runs, so with the
//! stamp off a hit costs the one gate load every patched site costs and no more. A handler does bounded checked reads
//! of the title's words and hands them to `serial`; it takes no lock and never waits.

use super::super::clip::stamp::ue::serial::{self, KickWords, StartWords};
use super::super::order;
use super::sites::{Abi, Fingerprint, Handler, HookArgs, Site, Sites};

pub(super) const GROUP: &str = "submit_serial";

/// `call 0x834c40` that queues the SubmitJob (rsi = descriptor, r13 = params block, rbx = SubmitGroup); idx++ follows.
const KICK: u64 = 0xa08ef0;
/// After the join, before the first submit: `lea rdi,[rbp-0x38]; call` (rbx = SubmitGroup, rbp = closure frame).
const START: u64 = 0xa188b8;
/// Every path of the closure reaches it after the final DCB (`mov rax,[r14]; cmp rax,[rbp-0x30]`; rbx = SubmitGroup).
const END: u64 = 0xa1896c;

/// The scheduler's job runner calls the closure through the thunk at 0xa19200 (`jmp [rax+0x18]`), so the closure's
/// return address is the instruction after one of its two `call rax` (0x83c461, 0x83c47c). The direct mode enters the
/// closure by the kick's own jump (`jmp` at 0xa08f83) and returns into the kick's caller.
const JOB_RUNNER_RETURNS: [u64; 2] = [0x83c463, 0x83c47e];

const fn fingerprint(rva: u64, len: usize, hash: u64) -> Fingerprint {
    Fingerprint { rva, len, hash }
}

fn site(code: Fingerprint, handler: fn(&HookArgs<'_>)) -> Site {
    Site { code, handler: Handler::Submit(handler), abi: Abi::default(), optional: false }
}

pub(super) fn sites() -> Sites {
    Sites {
        name: GROUP,
        hooks: vec![
            site(fingerprint(KICK, 5, 0xb89931cd74d6699c), kick),
            site(fingerprint(START, 9, 0x2777ff816367ea8d), start),
            site(fingerprint(END, 7, 0x873ac32ea3935f0d), end),
        ],
        // What the words the handlers read mean: the job runner's two calls, the thunk, the closure's head (the join)
        // and the kick's descriptor and vector setup.
        callers: const { &[
            fingerprint(0x83c459, 0x0c, 0xf3df16b661ac0b8f),
            fingerprint(0x83c474, 0x0c, 0xf3e922b661b47478),
            fingerprint(0xa19200, 0x09, 0xd955129a0f768a9f),
            fingerprint(0xa18840, 0x78, 0x4f30ab6c1d44a31c),
            fingerprint(0xa08e5f, 0x91, 0x5f6bb7ad191154ac),
            fingerprint(0xa08ef5, 0x07, 0x89da8f211d475db4),
        ] },
    }
}

fn le64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

fn le32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

/// The kick's words: the descriptor `d`, the params block `p` and the group `g` (the registers), and the vector.
pub(super) fn read_kick(d: u64, p: u64, g: u64) -> Option<KickWords> {
    // D+0x88 .. D+0xbc: G, the handle at +0x98, the wait's object, value and kind at +0xa8, +0xb0 and +0xb8.
    let descriptor: [u8; 0x34] = order::checked(d.checked_add(0x88)?)?;
    // P+0xd0: idx (i32), P+0xd8: the handle vector.
    let params: [u8; 16] = order::checked(p.checked_add(0xd0)?)?;
    let group: [u8; 12] = order::checked(g)?;
    let idx = le32(&params, 0) as i32;
    let vector = le64(&params, 8);
    let (mut own, mut prev) = (0, 0);
    if (0..serial::JOB_SLOTS).contains(&idx) {
        // Both words in one read where there is a previous one.
        if idx == 0 {
            own = order::word(vector)?;
        } else {
            let pair: [u8; 16] = order::checked(vector.checked_add(8 * (idx as u64 - 1))?)?;
            (prev, own) = (le64(&pair, 0), le64(&pair, 8));
        }
    }
    Some(KickWords {
        g, p, idx, own, prev,
        d_g: le64(&descriptor, 0), d_h: le64(&descriptor, 0x10), d_prev: le64(&descriptor, 0x20),
        d_value: le64(&descriptor, 0x28), d_kind: le32(&descriptor, 0x30),
        mode: le32(&group, 0), frame: le32(&group, 4), aux: le32(&group, 8),
    })
}

/// Whether the closure whose frame is `rbp` was entered by the job runner (its return address).
pub(super) fn job_path(rbp: u64) -> Option<bool> {
    let ret = order::word(rbp.checked_add(8)?)?.checked_sub(crate::jobidle::image_base())?;
    Some(JOB_RUNNER_RETURNS.contains(&ret))
}

/// G's words and the path.
pub(super) fn read_start(g: u64, rbp: u64) -> Option<StartWords> {
    let group: [u8; 12] = order::checked(g)?;
    Some(StartWords { g, job: job_path(rbp)?, mode: le32(&group, 0), frame: le32(&group, 4), aux: le32(&group, 8) })
}

fn kick(args: &HookArgs<'_>) {
    if let Some(words) = read_kick(args.gpr(6), args.gpr(13), args.gpr(3)) {
        serial::kick_queued(args.epoch, &words);
    }
}

fn start(args: &HookArgs<'_>) {
    if let Some(words) = read_start(args.gpr(3), args.gpr(5)) {
        serial::group_start(args.epoch, &words);
    }
}

fn end(args: &HookArgs<'_>) {
    // The same frame as H2: the closure's return address says which path entered it.
    if let Some(job) = job_path(args.gpr(5)) {
        serial::group_end(args.epoch, args.gpr(3), job);
    }
}

#[cfg(test)]
mod tests;
