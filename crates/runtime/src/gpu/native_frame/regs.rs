//! The register file of one native reader queue: context, SH and UCONFIG registers.
//!
//! Copied from `gpu/cp.rs` (`Regs`, `Space`, `set_reg`, `reg`, `reg_by_addr`, `clear_context`, the
//! context stack) and stripped: no validity bits, no chunk snapshots, no high-water marks, no
//! frame probe (all of them served the old parallel planner or the old executor). What is kept is
//! what the packet walk needs: the write and read paths, the clear-state values and the context
//! save and restore of the private context-state packet.

pub mod regdisp;

pub const CTX_BASE: u32 = 0x28000;
pub const SH_BASE: u32 = 0xB000;
pub const UC_BASE: u32 = 0x30000;
pub const CTX_DWORDS: usize = 0x2000;
pub const SH_DWORDS: usize = 0x400;
pub const UC_DWORDS: usize = 0x4000;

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
}

/// A saved context register file (the private context-state packet's push).
#[derive(Clone)]
pub struct ContextState {
    words: Vec<u32>,
    #[cfg(test)]
    wstat: Vec<u8>,
}

impl ContextState {
    /// A saved register file from its words (a saved frame's context stack).
    pub fn from_words(mut words: Vec<u32>) -> ContextState {
        words.resize(CTX_DWORDS, 0);
        ContextState {
            words,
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
    pub fn new() -> Regs {
        Regs {
            ctx: vec![0; CTX_DWORDS],
            sh: vec![0; SH_DWORDS],
            uc: vec![0; UC_DWORDS],
            pending: regdisp::Pending::default(),
            #[cfg(test)]
            wstat: vec![2; CTX_DWORDS],
        }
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

    /// One SET packet's run: `p(i)` for `i` in `1..n` is written to registers `first`, `first + 1`, ... (an index past the file is dropped, as
    /// `set` does). The same writes as one `set` each, but the register layout label (`regdisp::layout`) is probed per write into one word and
    /// looked at once after the run: a run whose values set no bit only one table defines is done; any other is read again by `regdisp::rescan`.
    #[inline]
    pub fn set_run(&mut self, space: Space, first: u32, n: u64, p: &dyn Fn(u64) -> u32) {
        regdisp::set_run(self, space, first, n, p);
        #[cfg(test)]
        for i in 1..n {
            self.mark_written(space, first.wrapping_add((i - 1) as u32));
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
        let (space, index) = match r {
            0x28000..=0x2FFFF => (Space::Ctx, (r - CTX_BASE) / 4),
            0xB000..=0xBFFF => (Space::Sh, (r - SH_BASE) / 4),
            0x30000..=0x3FFFF => (Space::Uc, (r - UC_BASE) / 4),
            1..=0xFFFF => return self.write_by_addr(r * 4, v),
            _ => return false,
        };
        self.set(space, index, v)
    }

    pub fn save_context(&self) -> ContextState {
        ContextState {
            words: self.ctx.clone(),
            #[cfg(test)]
            wstat: self.wstat.clone(),
        }
    }

    pub fn restore_context(&mut self, saved: ContextState) {
        self.ctx = saved.words;
        #[cfg(test)]
        {
            self.wstat = saved.wstat;
        }
    }

    /// Resets the context registers to their clear-state values: zero, except the registers with a
    /// non-zero Agc register default (assumed to be the hardware clear state; e.g. CB_COLOR_CONTROL
    /// = 0x00CC0010, scissor bottom-right corners 0x40004000: the title leaves these unprogrammed
    /// for ordinary draws).
    pub fn clear_context(&mut self) {
        self.ctx.fill(0);
        // The defaults are the clear state's own values, not writes of the game's stream: a refused register among them is named (as
        // before), and a default that sets a bit only one register table defines is not counted as a layout write (`regdisp::layout`).
        for &(i, val) in context_defaults() {
            if let Some(slot) = self.ctx.get_mut(i as usize) {
                *slot = val;
                if regdisp::attn(Space::Ctx, i) {
                    self.pending.note(Space::Ctx, i);
                }
            }
        }
        #[cfg(test)]
        self.wstat.fill(0);
    }

    /// ACB_RESET: the SH registers back to zero.
    pub fn clear_sh(&mut self) {
        self.sh.fill(0);
    }
}

/// The context registers' clear-state values: zero, except the registers with a non-zero Agc
/// register default.
pub fn context_defaults() -> &'static [(u32, u32)] {
    static DEFAULTS: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    DEFAULTS.get_or_init(|| {
        let mut v = Vec::new();
        for def in crate::hle::libs::agc_defaults::PUBLIC.iter().chain(crate::hle::libs::agc_defaults::INTERNAL) {
            if matches!(def.table(), 0 | 3) {
                v.extend(def.regs.iter().filter(|r| r.1 != 0).copied());
            }
        }
        v
    })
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
        // Clear state keeps the Agc defaults that are non-zero.
        r.clear_context();
        let last: std::collections::HashMap<u32, u32> = context_defaults().iter().copied().collect();
        for (i, v) in last {
            if (i as usize) < CTX_DWORDS {
                assert_eq!(r.get(Space::Ctx, i), v);
            }
        }
    }
}
