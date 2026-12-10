//! One compressed-surface rule at every check, and the compression flag set before the first check of a texture use (fdccflag2).
//!
//! A surface is compressed when its frame-start hole says so (`Entry::metadata`: DCC or HTILE metadata held the contents when the frame
//! began) or when a use of it said its compression is on (`Entry::dcc`: T# word 6 bit 21 `Compression Enable`, RDNA2 ISA Table 45, or the
//! DCC or HTILE registers of a target; set for the surface's life, `NativeImages::note_compression`). A proven or saved start leaves
//! `metadata` false, so a check that tests it alone lets such a surface through: [`Entry::compressed`] is the one test every check makes
//! (`refill_plan`, `refill_mark`, and the sync of the surface's bytes to the arena in `guestsync.rs`).
//!
//! The flag is set before the first check of the use that says it: `texture_used` checks the cells the arena holds newer bytes of
//! (`refill_for_texture`) before the surface is resolved, and the old order noted the T#'s flag only after that check, so the first use of a
//! surface as a compressed texture was checked as plain. [`NativeImages::note_texture_compression`] notes it first.
//!
//! Cost per texture or storage bind: one test of a T# word; when `Compression Enable` is set, one T# base decode and one lookup (the
//! lookup `note_compression` already makes). No CPU or GPU work per draw beyond that, nothing is recorded.

use super::*;

impl Entry {
    /// The surface's data bytes are the console's compressed bytes, not texels: its frame-start hole says so, or a use did.
    pub(super) fn compressed(&self) -> bool {
        self.metadata || self.dcc
    }
}

impl NativeImages {
    /// The T# of a texture or storage use says its compression is on: noted for the surface at its base, before the use's first check.
    /// A T# without the bit, and a base no surface is held at, change nothing (a surface made by this use is noted after it is made).
    pub(super) fn note_texture_compression(&mut self, tsharp: &[u32; 8]) {
        if tsharp[6] & DCC_ENABLE == 0 {
            return;
        }
        let base = Tsharp::decode(tsharp).base;
        self.note_compression(base, true);
    }
}
