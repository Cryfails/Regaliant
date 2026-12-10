//! The register file of one native reader queue: context, SH and UCONFIG registers.
//!
//! Copied from `gpu/cp.rs` (`Regs`, `Space`, `set_reg`, `reg`, `reg_by_addr`, `clear_context`, the
//! context stack) and stripped: no chunk snapshots, no high-water marks, no frame probe (all of
//! them served the old parallel planner or the old executor). What is kept is what the packet walk
//! needs: the write and read paths, the clear-state values and the context save and restore of the
//! private context-state packet. The old core's validity bits are replaced by the proof bits of
//! `regvalid` (one written bit per register, set by every write path): a register nothing wrote has
//! no value to apply, and a draw or dispatch that applies one refuses by its name.

pub mod regdisp;

pub const CTX_BASE: u32 = 0x28000;
pub const SH_BASE: u32 = 0xB000;
pub const UC_BASE: u32 = 0x30000;
pub const CTX_DWORDS: usize = 0x2000;
pub const SH_DWORDS: usize = 0x400;
pub const UC_DWORDS: usize = 0x4000;

#[path = "regvalid.rs"]
pub mod regvalid;
use regvalid::Proof;

/// VGT_INDEX_TYPE (uconfig dword index), written by the INDEX_TYPE packet.
pub const REG_VGT_INDEX_TYPE: u32 = crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Space {
    Ctx,
    Sh,
    Uc,
}

/// Register file of one queue.
#[derive(Clone)]
pub struct Regs {
    pub ctx: Vec<u32>,
    pub sh: Vec<u32>,
    pub uc: Vec<u32>,
    /// Writes to registers the disposition table names, not yet folded into the reader's skips (`regdisp::fold`).
    pub pending: regdisp::Pending,
    /// Test builds only (cmdscan's clear-state reliance count): per context register, what its value came from. 0 the clear-state
    /// default (`clear_context` ran and nothing wrote the register since), 1 written (SET, pair table, register-form write), 2 not
    /// known (the register file was seeded or never cleared in this run). Not in the shipping binary.
    #[cfg(test)]
    pub wstat: Vec<u8>,
    /// Which registers were written (see `regvalid`): the proof a draw or dispatch needs of every register it applies.
    pub proof: Proof,
    /// The packet being walked is predicated (a SET_PREDICATION is active and it carries the predicate bit): the reader applies it as if it
    /// ran, but whether it ran is not known, so a register it writes keeps the value and loses its proof bit (set by the walk, per packet).
    pub unproven_writes: bool,
}

/// A saved context register file (the private context-state packet's push), with its proof bits.
#[derive(Clone)]
pub struct ContextState {
    words: Vec<u32>,
    proof: [u64; CTX_DWORDS / 64],
    /// The registers AMD's reset value stands for (`Proof::ctx_reset`).
    reset: [u64; CTX_DWORDS / 64],
    /// The registers a new queue's start default stands for (`Proof::ctx_start`).
    start: [u64; CTX_DWORDS / 64],
    #[cfg(test)]
    wstat: Vec<u8>,
}

impl ContextState {
    /// A saved context stack entry proves the words present in the save.
    pub fn from_words(mut words: Vec<u32>) -> ContextState {
        let supplied = words.len().min(CTX_DWORDS);
        words.resize(CTX_DWORDS, 0);
        let mut proof = [0; CTX_DWORDS / 64];
        prove_prefix(&mut proof, supplied);
        ContextState {
            words,
            proof,
            reset: [0; CTX_DWORDS / 64],
            start: [0; CTX_DWORDS / 64],
            #[cfg(test)]
            wstat: {
                let mut status = vec![0; CTX_DWORDS];
                status[..supplied].fill(2);
                status
            },
        }
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }
}

// Only words present in a saved register file are evidence for its state.
fn prove_prefix(bits: &mut [u64], words: usize) {
    let (full, tail) = (words / 64, words % 64);
    bits[..full].fill(!0);
    if let Some(last) = bits.get_mut(full) {
        *last = (1u64 << tail) - 1;
    }
}

impl Default for Regs {
    fn default() -> Self {
        Self::new()
    }
}

impl Regs {
    /// A new queue: the registers the console's default tables name hold their console values and are proven, in all three files; every other
    /// register is 0 and unproven (the live path's start; a draw or dispatch refuses until the registers it applies are written, a clear
    /// state or a reset proves them, or the console named them). `regvalid_console.rs` has the rule and its sources.
    pub fn fresh() -> Regs {
        let mut r = Regs::zeroed();
        let f = regvalid::console::fresh();
        for (words, list) in [(&mut r.ctx, &f.ctx), (&mut r.sh, &f.sh), (&mut r.uc, &f.uc)] {
            for &(i, v) in list {
                words[i as usize] = v;
            }
        }
        r.proof = f.proof.clone();
        // No pending note for the queue-start values (as for the console values): they are not writes of the game's, a CLEAR_STATE notes its own.
        r
    }

    /// Every register 0 and unproven (what `fresh` was before the console defaults; the base of `fresh` and of test builds' `new`).
    fn zeroed() -> Regs {
        Regs {
            ctx: vec![0; CTX_DWORDS],
            sh: vec![0; SH_DWORDS],
            uc: vec![0; UC_DWORDS],
            pending: regdisp::Pending::default(),
            #[cfg(test)]
            wstat: vec![2; CTX_DWORDS],
            proof: Proof::none(),
            unproven_writes: false,
        }
    }

    /// The register file of a new reader: `fresh`. Test builds only: every register is 0 and proven, so the many tests that build a partial
    /// register state by hand and then run a draw or dispatch through it are not about proof or the console defaults; the tests of the
    /// proof itself (`regvalid`'s) start from `fresh`.
    #[cfg(not(test))]
    pub fn new() -> Regs {
        Regs::fresh()
    }

    #[cfg(test)]
    pub fn new() -> Regs {
        Regs::zeroed().proven_for_test()
    }

    /// Test builds only: a queue that has written nothing and has no console default (every register 0 and unproven): the starting point of the
    /// tests of the write paths. (`fresh` is the console defaults.)
    #[cfg(test)]
    pub fn unwritten() -> Regs {
        Regs::zeroed()
    }

    /// Test builds only: every register of the three files proven.
    #[cfg(test)]
    pub fn proven_for_test(mut self) -> Regs {
        self.proof = Proof::all();
        self
    }

    /// The register `index` of `space` has been written.
    #[inline]
    pub fn proven(&self, space: Space, index: u32) -> bool {
        self.proof.test(space, index)
    }

    /// Whether the register at absolute byte address `a` (the form `by_addr` reads) has been written.
    #[inline]
    pub fn proven_addr(&self, a: u32) -> bool {
        match a {
            0x28000..=0x2FFFF => self.proven(Space::Ctx, (a - CTX_BASE) / 4),
            0xB000..=0xBFFF => self.proven(Space::Sh, (a - SH_BASE) / 4),
            0x30000..=0x3FFFF => self.proven(Space::Uc, (a - UC_BASE) / 4),
            _ => false,
        }
    }

    pub(super) fn seed_words(&mut self, ctx: &[u32], sh: &[u32], uc: &[u32]) {
        self.proof = Proof::none();
        for (dst, src, bits) in [
            (&mut self.ctx, ctx, self.proof.ctx.as_mut_slice()),
            (&mut self.sh, sh, self.proof.sh.as_mut_slice()),
            (&mut self.uc, uc, self.proof.uc.as_mut_slice()),
        ] {
            let supplied = dst.len().min(src.len());
            dst[..supplied].copy_from_slice(&src[..supplied]);
            dst[supplied..].fill(0);
            prove_prefix(bits, supplied);
        }
    }

    #[cfg(test)]
    pub fn prove_all(&mut self) {
        self.proof = Proof::all();
    }

    /// The value of every register of `space` is no longer known (a load or a write the walk does not carry out): its proof clears.
    pub fn unprove(&mut self, space: Space) {
        self.proof.unset_all(space);
    }

    /// The value of registers `first .. first + n` of `space` is no longer known.
    pub fn unprove_range(&mut self, space: Space, first: u32, n: u32) {
        self.proof.unset_run(space, first, n);
    }

    /// The value of the register at absolute address `r` (the forms `write_by_addr` takes) is no longer known.
    pub fn unprove_addr(&mut self, r: u32) {
        if let Some((space, index)) = Self::resolve(r) {
            self.proof.unset(space, index);
        }
    }

    /// The file and index of an absolute register address, in the forms `write_by_addr` takes (byte address, or MMIO dword offset).
    fn resolve(r: u32) -> Option<(Space, u32)> {
        Some(match r {
            0x28000..=0x2FFFF => (Space::Ctx, (r - CTX_BASE) / 4),
            0xB000..=0xBFFF => (Space::Sh, (r - SH_BASE) / 4),
            0x30000..=0x3FFFF => (Space::Uc, (r - UC_BASE) / 4),
            1..=0xFFFF => return Self::resolve(r * 4),
            _ => return None,
        })
    }

    /// Test builds only: context register `index` was written by a path that bypasses `set` (a pair table written into the array).
    #[cfg(test)]
    pub fn mark_written(&mut self, space: Space, index: u32) {
        if space == Space::Ctx && let Some(w) = self.wstat.get_mut(index as usize) {
            *w = 1;
        }
    }

    /// Writes register `index` of `space`; false when the index is out of the file (the write is dropped).
    #[inline]
    pub fn set(&mut self, space: Space, index: u32, value: u32) -> bool {
        let v = match space {
            Space::Ctx => &mut self.ctx,
            Space::Sh => &mut self.sh,
            Space::Uc => &mut self.uc,
        };
        match v.get_mut(index as usize) {
            Some(slot) => {
                *slot = value;
                if self.unproven_writes {
                    self.proof.unset(space, index);
                } else {
                    self.proof.set(space, index);
                }
                if regdisp::attn(space, index) {
                    self.pending.note(space, index);
                }
                // A single write (WRITE_DATA, INDEX_TYPE, the versioned pair fallback): probed and counted at once (`regdisp::layout`).
                if regdisp::layout::probe(regdisp::flag_word(space, index as usize), value) != 0 {
                    self.pending.note_layout(space, index, value);
                }
                #[cfg(test)]
                self.mark_written(space, index);
                true
            }
            None => false,
        }
    }

    /// A pair table (LOAD_*_REG): `n` pairs of {register offset (low 16 bits), value}, `word(2 i)` and `word(2 i + 1)`. Each pair inside the file
    /// takes its proof bit (or loses it under `unproven_writes`, as `set` does), and the values are written in one pass by `regdisp::apply_pairs`
    /// (one load of the flag word per write: the disposition bit counted in `pending` and the register layout label, `regdisp::layout`). Returns how
    /// many pairs named an index past the file (dropped; the caller names them `reg_beyond_file`).
    #[inline]
    pub fn apply_pairs(&mut self, space: Space, n: usize, word: impl Fn(usize) -> u32) -> usize {
        self.proof_run(space, n, |i| word(2 * i) & 0xFFFF);
        let beyond = regdisp::apply_pairs(self, space, n, |i| (word(2 * i), word(2 * i + 1)));
        #[cfg(test)]
        for i in 0..n {
            self.mark_written(space, word(2 * i) & 0xFFFF);
        }
        beyond
    }

    /// One SET packet's run: `p(i)` for `i` in `1..n` is written to registers `first`, `first + 1`, ... (an index past the file is dropped, as
    /// `set` does). The same writes as one `set` each: the proof bits as `set` leaves them, then the values in one pass, the register layout label
    /// (`regdisp::layout`) probed per write into one word and looked at once after the run: a run whose values set no bit only one table defines
    /// is done; any other is read again by `regdisp::rescan`.
    #[inline]
    pub fn set_run(&mut self, space: Space, first: u32, n: u64, p: &dyn Fn(u64) -> u32) {
        self.proof_run(space, n.saturating_sub(1) as usize, |i| first.wrapping_add(i as u32));
        regdisp::set_run(self, space, first, n, p);
        #[cfg(test)]
        for i in 1..n {
            self.mark_written(space, first.wrapping_add((i - 1) as u32));
        }
    }

    /// The proof bits of `n` writes to the registers `at(0)`, `at(1)`, ... of `space` (those inside the file): set, or cleared (with the reset and
    /// start marks) when the packet's writes are unproven (`unproven_writes`, a predicated packet), exactly what `set` does for each.
    #[inline]
    fn proof_run(&mut self, space: Space, n: usize, at: impl Fn(usize) -> u32) {
        let len = self.array_mut(space).len();
        let prove = !self.unproven_writes;
        for i in 0..n {
            let o = at(i);
            if (o as usize) < len {
                if prove {
                    self.proof.set(space, o);
                } else {
                    self.proof.unset(space, o);
                }
            }
        }
    }

    /// The register array of `space` (a pair table is written into it in one pass).
    #[inline]
    pub fn array_mut(&mut self, space: Space) -> &mut [u32] {
        match space {
            Space::Ctx => &mut self.ctx,
            Space::Sh => &mut self.sh,
            Space::Uc => &mut self.uc,
        }
    }

    #[inline]
    pub fn get(&self, space: Space, index: u32) -> u32 {
        let v = match space {
            Space::Ctx => &self.ctx,
            Space::Sh => &self.sh,
            Space::Uc => &self.uc,
        };
        v.get(index as usize).copied().unwrap_or(0)
    }

    /// Register read by absolute byte address (COPY_DATA and WRITE_DATA register forms).
    pub fn by_addr(&self, a: u32) -> u32 {
        match a {
            0x28000..=0x2FFFF => self.get(Space::Ctx, (a - CTX_BASE) / 4),
            0xB000..=0xBFFF => self.get(Space::Sh, (a - SH_BASE) / 4),
            0x30000..=0x3FFFF => self.get(Space::Uc, (a - UC_BASE) / 4),
            _ => 0,
        }
    }

    /// Writes a register by absolute address; the dword-index (MMIO offset) form too. False: not a known space.
    pub fn write_by_addr(&mut self, r: u32, v: u32) -> bool {
        match Self::resolve(r) {
            Some((space, index)) => self.set(space, index, v),
            None => false,
        }
    }

    pub fn save_context(&self) -> ContextState {
        ContextState {
            words: self.ctx.clone(),
            proof: self.proof.ctx,
            reset: self.proof.ctx_reset,
            start: self.proof.ctx_start,
            #[cfg(test)]
            wstat: self.wstat.clone(),
        }
    }

    pub fn restore_context(&mut self, saved: ContextState) {
        self.ctx = saved.words;
        self.proof.ctx = saved.proof;
        self.proof.ctx_reset = saved.reset;
        self.proof.ctx_start = saved.start;
        self.proof.start_live = saved.start.iter().any(|&w| w != 0);
        #[cfg(test)]
        {
            self.wstat = saved.wstat;
        }
    }

    /// CLEAR_STATE: the context registers the console's defaults name take their console values and are proven; every other register of Mesa's
    /// `gfx103_emulate_clear_state` takes Mesa's value and is proven (but PA_SC_TILE_STEERING_OVERRIDE, the device's); every register neither names
    /// takes AMD's reset value and holds it (`Proof::ctx_reset`); the rest, which no source names, is 0 and unproven
    /// (`regvalid::console::clear_context`). The SH and UCONFIG files are untouched.
    pub fn clear_context(&mut self) {
        regvalid::console::clear_context(&mut self.ctx, &mut self.proof);
        // Each non-zero value the clear stores is a write like any other: one the disposition table names is counted (`regdisp::fold`).
        for &(i, _) in &regvalid::console::clear_state().words {
            if regdisp::attn(Space::Ctx, u32::from(i)) {
                self.pending.note(Space::Ctx, u32::from(i));
            }
        }
        #[cfg(test)]
        self.wstat.fill(0);
    }

    /// ACB_RESET: the SH registers the console's default table names take their console default and are proven as it (the owner's decision: the reset
    /// leaves the console default state, `regvalid_acbreset.rs`); every other SH register is unproven (value unknown, held as 0 only as the file's
    /// placeholder, every applied read is proof-gated) and a draw or dispatch that needs one refuses `register_unset_after_acb_reset:<NAME>` until the
    /// game writes it. The other two files and the context stack are untouched.
    pub fn clear_sh(&mut self) {
        let s = regvalid::acbreset::state();
        self.sh.fill(0);
        for &(i, v) in &s.values {
            self.sh[i as usize] = v;
        }
        self.proof.sh = s.proof;
        self.proof.sh_reset = s.unset;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_get_and_bounds() {
        let mut r = Regs::new();
        assert!(r.set(Space::Sh, 0x20C, 7));
        assert_eq!(r.get(Space::Sh, 0x20C), 7);
        assert!(r.set(Space::Sh, 0x10, 7));
        assert_eq!(r.get(Space::Sh, 0x10), 7);
        assert!(!r.set(Space::Sh, SH_DWORDS as u32, 1));
        assert_eq!(r.get(Space::Sh, SH_DWORDS as u32), 0);
    }

    #[test]
    fn by_address_forms() {
        let mut r = Regs::new();
        assert!(r.write_by_addr(CTX_BASE + 4 * 5, 9));
        assert_eq!(r.get(Space::Ctx, 5), 9);
        assert_eq!(r.by_addr(CTX_BASE + 4 * 5), 9);
        // The dword-index (MMIO offset) form.
        assert!(r.write_by_addr(SH_BASE / 4 + 3, 4));
        assert_eq!(r.get(Space::Sh, 3), 4);
        assert!(!r.write_by_addr(0x7000_0000, 1));
    }

    #[test]
    fn context_push_pop_and_clear() {
        let mut r = Regs::new();
        r.set(Space::Ctx, 3, 5);
        let saved = r.save_context();
        r.clear_context();
        assert_eq!(r.get(Space::Ctx, 3), 0);
        r.restore_context(saved);
        assert_eq!(r.get(Space::Ctx, 3), 5);
        // Clear state takes the command processor's values (Mesa `gfx103_emulate_clear_state`): PA_SC_SCREEN_SCISSOR_BR 0x40004000.
        r.clear_context();
        assert_eq!(r.get(Space::Ctx, 0xD), 0x4000_4000);
    }
}
