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
    /// The partial last thread group of the dispatch being walked (`compute::whole_launch`, covcomp2): set only in the reader's per-dispatch
    /// canonical copy of the file, never by a register write; every other file holds the default (a launch of whole groups).
    pub tail: PartialTail,
}

/// What a dispatch's thread counts say about its last group (`compute::partial_tail_of`): the thread count of the last group on each axis, 0
/// where the axis is whole (RADV `radv_get_dispatch_params`: COMPUTE_NUM_THREAD_PARTIAL, or the dimension in threads modulo the group size).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PartialTail {
    pub counts: [u32; 3],
    /// PARTIAL_TG_EN was clear and a NUM_THREAD_PARTIAL half held a count that is neither 0 nor the full count: taken as no effect (the bit is the
    /// enable), counted (`dispatch_partial_count_without_enable`).
    pub inert_count: bool,
    /// An indirect dispatch with USE_THREAD_DIMENSIONS (covcomp3): the dimensions in threads are in GPU memory, so the last group's counts are made on
    /// the device (the arguments job writes them into the command's SGPR block, `ring::CS_PARTIAL_FROM_BLOCK`); `counts` then holds only what the
    /// registers say (PARTIAL_TG_EN, which a dimension in threads overrides: covcomp4, `thread_dimensions_decide_the_last_group`).
    pub indirect_dims: bool,
    /// PARTIAL_TG_EN with a count of 0 on the axis (covcomp4, best evidence `partial_count_zero_last_group_empty`): the last group of that axis has no
    /// threads, so it launches no waves and the axis loses its last group (the direct launch's group count is one less, `compute::whole_launch`; an indirect
    /// launch's arguments job takes one group off, `ARGS_EMPTY_LAST`). `counts` is 0 on such an axis (the groups that remain are whole on it).
    pub empty_last: [bool; 3],
}

/// A saved context register file (the private context-state packet's push), with its proof bits.
#[derive(Clone)]
pub struct ContextState {
    words: Vec<u32>,
    proof: [u64; CTX_DWORDS / 64],
    /// The registers a new queue's start default stands for (`Proof::ctx_start`).
    start: [u64; CTX_DWORDS / 64],
    clear_conflicts: [u64; regvalid::CLEAR_CONFLICT_WORDS],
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
            start: [0; CTX_DWORDS / 64],
            clear_conflicts: [0; regvalid::CLEAR_CONFLICT_WORDS],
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
            tail: PartialTail::default(),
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
    pub(super) fn resolve(r: u32) -> Option<(Space, u32)> {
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

    /// Apply a stable snapshot of an AGC LOAD_*_REG table. The whole packet is refused before values,
    /// proof or the disposition counters change if any low-16-bit offset is outside the file.
    #[inline]
    pub fn apply_pairs(&mut self, space: Space, pairs: &[(u32, u32)]) -> bool {
        let len = self.array_mut(space).len();
        if pairs.iter().any(|&(offset, _)| Self::pair_offset(offset) as usize >= len) {
            return false;
        }
        self.proof_run(space, pairs.len(), |i| pairs[i].0 & 0xFFFF);
        regdisp::apply_pairs(self, space, pairs);
        #[cfg(test)]
        for &(offset, _) in pairs {
            self.mark_written(space, offset & 0xFFFF);
        }
        true
    }

    /// AGC register tables use the low 16 bits of each offset word.
    const fn pair_offset(word: u32) -> u32 {
        word & 0xffff
    }

    pub(super) fn register_count(&self, space: Space) -> usize {
        match space {
            Space::Ctx => self.ctx.len(),
            Space::Sh => self.sh.len(),
            Space::Uc => self.uc.len(),
        }
    }

    /// PAL CmdUtil::BuildSetSeqContextRegs describes one inclusive run. Validate its end before
    /// writing any of it, including its proof and disposition counters.
    #[inline]
    pub fn set_run(&mut self, space: Space, first: u32, n: u64, p: &dyn Fn(u64) -> u32) -> bool {
        let count = n.saturating_sub(1);
        if !self.run_fits(space, first, count) {
            return false;
        }
        self.proof_run(space, count as usize, |i| first + i as u32);
        regdisp::set_run(self, space, first, n, p);
        #[cfg(test)]
        for i in 1..n {
            self.mark_written(space, first + (i - 1) as u32);
        }
        true
    }

    #[inline(always)]
    pub(super) fn run_fits(&mut self, space: Space, first: u32, count: u64) -> bool {
        self.run_fits_with::<rdna::seal::Off>(&mut rdna::seal::Evaluation::off(), space, first, count)
    }

    #[inline(always)]
    pub(super) fn run_fits_with<P: rdna::seal::EvaluationPolicy>(
        &mut self,
        evaluation: &mut rdna::seal::Evaluation<'_, P>,
        space: Space,
        first: u32,
        count: u64,
    ) -> bool {
        let fits = u64::from(first).saturating_add(count) <= self.array_mut(space).len() as u64;
        if const { P::SEALED_EVALUATION } {
            match (space, fits) {
                (Space::Sh, true) => rdna::decide!(P, evaluation, "translation.reader.packet.sh_run.yes", true),
                (Space::Sh, false) => rdna::decide!(P, evaluation, "translation.reader.packet.sh_run.no", false),
                (Space::Uc, true) => rdna::decide!(P, evaluation, "translation.reader.packet.uconfig_index_run.yes", true),
                (Space::Uc, false) => rdna::decide!(P, evaluation, "translation.reader.packet.uconfig_index_run.no", false),
                (Space::Ctx, _) => fits,
            }
        } else {
            fits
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

    /// The clear-state refusal for an unproven register-form CP read.
    pub(super) fn clear_conflict_at(&self, r: u32) -> Option<&'static str> {
        let (space, index) = Self::resolve(r)?;
        if space == Space::Ctx { self.proof.clear_conflict(index) } else { None }
    }

    pub fn save_context(&self) -> ContextState {
        ContextState {
            words: self.ctx.clone(),
            proof: self.proof.ctx,
            start: self.proof.ctx_start,
            clear_conflicts: self.proof.ctx_clear_conflicts,
            #[cfg(test)]
            wstat: self.wstat.clone(),
        }
    }

    pub fn restore_context(&mut self, saved: ContextState) {
        self.ctx = saved.words;
        self.proof.ctx = saved.proof;
        self.proof.ctx_start = saved.start;
        self.proof.ctx_clear_conflicts = saved.clear_conflicts;
        self.proof.start_live = saved.start.iter().any(|&w| w != 0);
        #[cfg(test)]
        {
            self.wstat = saved.wstat;
        }
    }

    /// CLEAR_STATE proves the resolved, device-independent context words. It replaces
    /// context proof and leaves SH and UCONFIG alone.
    pub fn clear_context(&mut self) {
        let state = regvalid::console::clear_context(&mut self.ctx, &mut self.proof);
        for &i in &state.dispositions {
            self.pending.note(Space::Ctx, u32::from(i));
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
        // The game's AGC clear value for PA_SC_SCREEN_SCISSOR_BR is 0x40004000.
        r.clear_context();
        assert_eq!(r.get(Space::Ctx, 0xD), 0x4000_4000);
    }
}
