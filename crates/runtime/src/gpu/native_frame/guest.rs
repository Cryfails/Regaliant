//! Guest words as a native lane reads them (the compute consumer's dispatches and the draw lane's stage decode):
//! through the walk's arena, never the process's memory. A word a skipped command may have written, one a dispatch
//! wrote that the CPU view has not been given, or one the save does not prove is not read: it is a named refusal.

use super::compute::{GuestRange, Verdict, refusal};
use super::issue::arena::RangeSet;
use super::issue::seam::{Arena, Unrun};
use rdna::analysis::{Prov, Ptr};

/// Why a dispatch is skipped: the verdict's name, the hole's name, and the address the hole is about.
#[derive(Clone, Debug)]
pub(super) struct Why {
    pub(super) verdict: &'static str,
    pub(super) detail: Option<u32>,
    pub(super) hole: String,
    pub(super) addr: Option<u64>,
}

impl Why {
    pub(super) fn new(name: &'static str) -> Why {
        Why { verdict: name, detail: None, hole: name.to_string(), addr: None }
    }

    pub(super) fn at(name: &'static str, addr: u64) -> Why {
        Why { addr: Some(addr), ..Why::new(name) }
    }

    pub(super) fn named(verdict: &'static str, hole: impl Into<String>, addr: u64) -> Why {
        Why { verdict, detail: None, hole: hole.into(), addr: Some(addr) }
    }

    pub(super) fn verdict(&self) -> Verdict {
        match self.detail {
            Some(d) => Verdict::SkipDetail(self.verdict, d),
            None => Verdict::Skip(self.verdict),
        }
    }
}

/// Guest words as the walk may use them: not written by an earlier dispatch of the frame (the CPU does not
/// know those bytes), and proven by the save.
pub(super) struct Guest<'a> {
    pub(super) arena: &'a dyn Arena,
    pub(super) written: &'a [GuestRange],
    /// What dispatches wrote that the CPU view has not been given yet (read back by the walk when asked).
    pub(super) stale: &'a RangeSet,
    /// What the walk skipped: a word a skipped command may have written is not the save's.
    pub(super) unrun: Option<&'a Unrun>,
    /// Whether an unknown writer counts (a dispatch about to run: yes; naming what a skipped one would have written:
    /// no, so that its own cause shows and one unknown does not make every later one).
    pub(super) blanket: bool,
    /// A draw's read: every word read is logged here (address, bytes; adjacent words join), and the unrun book is not
    /// asked (the draw lane checks the logged ranges against it at the draw, `check_unrun_reads`). None: a dispatch's.
    pub(super) log: Option<&'a std::cell::RefCell<Vec<(u64, u64)>>>,
    /// The save tool's number of the submission the dispatch is in (`Arena::submission`), for the page versions the save
    /// holds of a page the CPU rewrote between reads. None: the save gives no numbering.
    pub(super) sub: Option<u32>,
    /// `--run-all`: a word a skipped command may have written, or the save does not prove, is read from the arena as it
    /// stands and noted here (address, the name it would have been refused by) instead of being refused. A word a
    /// recorded dispatch wrote that the CPU view has not been given is still not read (`desc_block_gpu_written`).
    pub(super) lax: Option<&'a std::cell::RefCell<Vec<(u64, &'static str)>>>,
}

/// The save hole kind whose pages the save holds versions of (`cpuv-<i>.bin`).
const REWROTE_KIND: &str = "cpu_rewrote_between_reads";

pub(super) fn overlaps(a: GuestRange, b: GuestRange) -> bool {
    a.base < b.base + b.len && b.base < a.base + a.len
}

/// Whether `r` lies wholly inside what earlier dispatches wrote.
pub(super) fn covered(written: &[GuestRange], r: GuestRange) -> bool {
    let mut spans: Vec<(u64, u64)> = written.iter().filter(|w| overlaps(**w, r)).map(|w| (w.base, w.base + w.len)).collect();
    spans.sort_unstable();
    let mut at = r.base;
    for (lo, hi) in spans {
        if lo > at {
            break;
        }
        at = at.max(hi);
    }
    at >= r.base + r.len
}

impl Guest<'_> {
    pub(super) fn word(&self, addr: u64) -> Result<u32, Why> {
        let r = GuestRange { base: addr, len: 4 };
        if self.log.is_none() {
            if self.stale.overlaps(addr, addr + 4) {
                return Err(Why::at(refusal::DESC_BLOCK_GPU_WRITTEN, addr));
            }
            // A word a skipped command may have written is not the save's.
            if self.unrun.is_some_and(|u| if self.blanket { u.covers(r) } else { u.covers_known(r) }) {
                match self.lax {
                    Some(l) => l.borrow_mut().push((addr, refusal::UNRUN_WRITER_READ)),
                    None => return Err(Why::at(refusal::UNRUN_WRITER_READ, addr)),
                }
            }
        }
        // A word a dispatch wrote and the walk read back is the device's, whatever the save says of the frame start.
        if !covered(self.written, r) {
            if let Some(kind) = self.arena.save_hole(r) {
                // A page the CPU rewrote between reads: the save holds the version each submission sees. The word is
                // that version's when no other hole names it (the kind is checked besides this one: any other one stays
                // a refusal) and the save holds a version of the page for this submission.
                if kind == REWROTE_KIND && self.arena.save_hole_besides(r, REWROTE_KIND).is_none() {
                    if let Some(w) = self.sub.and_then(|s| self.arena.cpu_word(s, addr)) {
                        return Ok(w);
                    }
                }
                match self.lax {
                    Some(l) => l.borrow_mut().push((addr, super::draw::save_kind_name(kind))),
                    None => return Err(Why::named(refusal::DESC_NOT_PROVEN, kind, addr)),
                }
            }
        }
        let mut b = [0u8; 4];
        self.arena.read(r, &mut b).map_err(|n| Why::at(n, addr))?;
        if let Some(log) = self.log {
            let mut log = log.borrow_mut();
            match log.last_mut() {
                Some(last) if last.0 + last.1 == addr => last.1 += 4,
                _ => log.push((addr, 4)),
            }
        }
        Ok(u32::from_le_bytes(b))
    }

    pub(super) fn ptr(&self, p: &Ptr, user: &[u32], code_base: u64) -> Result<u64, Why> {
        match p {
            Ptr::User(i) => match (user.get(*i as usize), user.get(*i as usize + 1)) {
                (Some(&lo), Some(&hi)) => Ok(lo as u64 | (hi as u64) << 32),
                _ => Err(Why::new(refusal::DESC_UNRESOLVED)),
            },
            Ptr::Mem(inner, off) => {
                let at = self.ptr(inner, user, code_base)? + *off as u64;
                Ok(self.word(at)? as u64 | (self.word(at + 4)? as u64) << 32)
            }
            Ptr::Pc(o) => Ok(code_base + *o),
        }
    }

    pub(super) fn prov(&self, p: &Prov, user: &[u32], code_base: u64) -> Result<u32, Why> {
        match p {
            Prov::User(i) => user.get(*i as usize).copied().ok_or_else(|| Why::new(refusal::DESC_UNRESOLVED)),
            Prov::Const(c) => Ok(*c),
            Prov::Mem(ptr, off) => self.word(self.ptr(ptr, user, code_base)? + *off as u64),
            Prov::PtrLo(ptr, b) => Ok((self.ptr(ptr, user, code_base)? + *b as u64) as u32),
            Prov::PtrHi(ptr, b) => Ok(((self.ptr(ptr, user, code_base)? + *b as u64) >> 32) as u32),
            Prov::Unknown | Prov::Table(..) => Err(Why::new(refusal::DESC_UNRESOLVED)),
        }
    }
}
