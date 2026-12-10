//! The register file of one native reader queue: context, SH and UCONFIG registers.
//!
//! Copied from `gpu/cp.rs` (`Regs`, `Space`, `set_reg`, `reg`, `reg_by_addr`, `clear_context`, the
//! context stack) and stripped: no chunk snapshots, no high-water marks, no frame probe (all of
//! them served the old parallel planner or the old executor). What is kept is what the packet walk
//! needs: the write and read paths, the clear-state values and the context save and restore of the
//! private context-state packet. The old core's validity bits are replaced by the proof bits of
//! `regvalid` (one written bit per register, set by every write path): a register nothing wrote has
//! no value to apply, and a draw or dispatch that applies one refuses by its name.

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
    #[cfg(test)]
    wstat: Vec<u8>,
}

impl ContextState {
    /// A saved register file from its words (a saved frame's context stack): every register proven, as a seeded file is
    /// (`Reader::seed`).
    pub fn from_words(mut words: Vec<u32>) -> ContextState {
        words.resize(CTX_DWORDS, 0);
        ContextState {
            words,
            proof: [!0; CTX_DWORDS / 64],
            #[cfg(test)]
            wstat: vec![2; CTX_DWORDS],
        }
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }
}

impl Default for Regs {
    fn default() -> Self {
        Self::new()
    }
}

impl Regs {
    /// A queue that has written no register: every proof bit clear (the live path's start; a draw or dispatch refuses until the
    /// registers it applies are written, or a clear state proves them).
    pub fn fresh() -> Regs {
        Regs {
            ctx: vec![0; CTX_DWORDS],
            sh: vec![0; SH_DWORDS],
            uc: vec![0; UC_DWORDS],
            #[cfg(test)]
            wstat: vec![2; CTX_DWORDS],
            proof: Proof::none(),
            unproven_writes: false,
        }
    }

    /// The register file of a new reader: `fresh`. Test builds only: every register is proven, so the many tests that build a partial
    /// register state by hand and then run a draw or dispatch through it are not about proof; the tests of the proof itself
    /// (`regvalid`'s) start from `fresh`.
    #[cfg(not(test))]
    pub fn new() -> Regs {
        Regs::fresh()
    }

    #[cfg(test)]
    pub fn new() -> Regs {
        Regs::fresh().proven_for_test()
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

    /// Every register of the three files proven (a saved frame's state is the test input that defines the frame's start).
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
                #[cfg(test)]
                self.mark_written(space, index);
                true
            }
            None => false,
        }
    }

    /// A pair table (LOAD_*_REG): `n` pairs of {register offset (low 16 bits), value}, `word(2 i)` and `word(2 i + 1)`; the pairs inside the
    /// file are written in one pass, each with its proof bit.
    #[inline]
    pub fn apply_pairs(&mut self, space: Space, n: usize, word: impl Fn(usize) -> u32) {
        let prove = !self.unproven_writes;
        let (arr, bits) = match space {
            Space::Ctx => (&mut self.ctx[..], &mut self.proof.ctx[..]),
            Space::Sh => (&mut self.sh[..], &mut self.proof.sh[..]),
            Space::Uc => (&mut self.uc[..], &mut self.proof.uc[..]),
        };
        for i in 0..n {
            let o = (word(2 * i) & 0xFFFF) as usize;
            if let Some(slot) = arr.get_mut(o) {
                *slot = word(2 * i + 1);
                let (w, b) = (o >> 6, 1u64 << (o & 63));
                if prove {
                    bits[w] |= b;
                } else {
                    bits[w] &= !b;
                }
            }
        }
        #[cfg(test)]
        for i in 0..n {
            self.mark_written(space, word(2 * i) & 0xFFFF);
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
            #[cfg(test)]
            wstat: self.wstat.clone(),
        }
    }

    pub fn restore_context(&mut self, saved: ContextState) {
        self.ctx = saved.words;
        self.proof.ctx = saved.proof;
        #[cfg(test)]
        {
            self.wstat = saved.wstat;
        }
    }

    /// CLEAR_STATE: the context registers take the values the command processor's clear state gives them (Mesa's
    /// `gfx103_emulate_clear_state`, `regvalid::CLEAR_103`; every other context word 0), and exactly those registers are proven
    /// (`regvalid` has the sources and the one exception, PA_SC_TILE_STEERING_OVERRIDE). The SH and UCONFIG files are untouched.
    pub fn clear_context(&mut self) {
        regvalid::clear_context_words(&mut self.ctx);
        self.proof.clear_state();
        #[cfg(test)]
        self.wstat.fill(0);
    }

    /// ACB_RESET: the SH registers back to zero, and none of them proven (no source gives a compute queue's registers a value after
    /// the reset: the game writes the ones its dispatch applies).
    pub fn clear_sh(&mut self) {
        self.sh.fill(0);
        self.proof.unset_all(Space::Sh);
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
