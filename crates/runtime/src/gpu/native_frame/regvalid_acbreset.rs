//! What ACB_RESET leaves of the SH register file: the console default of every SH register the console's default table names, proven as that
//! default; every other SH register unproven and marked reset-unset (`register_unset_after_acb_reset:<NAME>` until the game writes it).
//!
//! Source of the rule: the owner's decision 12-09 ("Take the console default"). No primary text says what the private packet (`sceAgcAcbResetQueue`'s
//! `pop::ACB_RESET`) does to the SH registers (lists/PLAN/acbsrc-answer.md: AMD's public headers, PAL and Mesa have no such packet), so the reset is
//! defined as leaving the queue's console default state: the engine applies the defaults it applies at queue start (`console::fresh`, the registers
//! `hle::libs::agc_defaults` names, what the game sees on the console before it writes any). A register that table does not name, or names with two
//! different values, has no console default and stays unproven. A later write by the game proves a register as before. The context and UCONFIG
//! files, a new queue, CLEAR_STATE and a saved frame's seed are not touched by this rule.
//!
//! Cost: built once (`OnceLock`, from `console::fresh`, no new table read). Per ACB_RESET (CPU only, the reader thread, no GPU work): the SH file
//! (4 KiB) filled with 0, about 10 stores of the non-zero console values, and two 128 B bitmap copies: the same work as the unsourced reset it replaces.
//! Per draw or dispatch: nothing new (the proof test is the one `regvalid` already does).

use super::SH_WORDS;
use super::console;
use std::sync::OnceLock;

/// The SH file after an ACB_RESET.
pub struct AcbReset {
    /// The non-zero console values (register index, value); every other SH register is 0 (a named zero default, or the unproven placeholder).
    pub values: Vec<(u16, u32)>,
    /// The registers proven as their console default (one bit each).
    pub proof: [u64; SH_WORDS],
    /// The registers left unproven (marked reset-unset): every register the console does not name.
    pub unset: [u64; SH_WORDS],
}

pub fn state() -> &'static AcbReset {
    static S: OnceLock<AcbReset> = OnceLock::new();
    S.get_or_init(|| {
        let f = console::fresh();
        let mut unset = [0u64; SH_WORDS];
        for (u, p) in unset.iter_mut().zip(f.proof.sh.iter()) {
            *u = !*p;
        }
        AcbReset { values: f.sh.clone(), proof: f.proof.sh, unset }
    })
}
