//! Guest words as a native lane reads them (the compute consumer's dispatches and the draw lane's stage decode):
//! through the walk's arena, never the process's memory. A word a skipped command may have written, one a dispatch
//! wrote that the CPU view has not been given, or one the save does not prove is not read: it is a named refusal.

use super::compute::{GuestRange, Verdict, refusal};
use super::issue::arena::RangeSet;
use super::issue::seam::{Arena, BufRef, Recorder, Unrun, hole};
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
    /// `--run-all`, only with `lax` (after the asks to read device results back are used up): a word in a range device
    /// work wrote reads as the CPU view holds it (the saved bytes), noted in `lax` as `desc_block_gpu_written`
    /// (stand-in `desc_words_saved_bytes`).
    pub(super) saved: bool,
}

/// The save hole kind whose pages the save holds versions of (`cpuv-<i>.bin`).
const REWROTE_KIND: &str = "cpu_rewrote_between_reads";

/// The pages of `r` that carry a save hole, for the replay's per-submission page swap. Some(pages): every hole page of `r`
/// is named only `cpu_rewrote_between_reads`, lies in the arena, was written by no recorded device work, and the save holds
/// a version of it for submission `sub`; the pages are (page, version number), none when `r` crosses no hole. None: a hole
/// page of another kind or with another kind beside it, or one with no version for `sub` (or `sub` unknown): the range
/// stays a named hole.
pub(super) fn rewrote_pages(arena: &dyn Arena, written: &[GuestRange], sub: Option<u32>, r: GuestRange) -> Option<Vec<(u64, u32)>> {
    const PAGE: u64 = 4096;
    let mut out = Vec::new();
    let mut page = r.base & !(PAGE - 1);
    // The whole pages `r` touches carry no hole: nothing to walk (the same answer as the walk, without a lookup per page).
    let end = r.base.saturating_add(r.len);
    if arena.save_hole(GuestRange { base: page, len: end.saturating_add(PAGE - 1).saturating_sub(page) & !(PAGE - 1) }).is_none() {
        return Some(out);
    }
    while page < end {
        let gp = GuestRange { base: page, len: PAGE };
        if let Some(kind) = arena.save_hole(gp) {
            if kind != REWROTE_KIND || arena.save_hole_besides(gp, REWROTE_KIND).is_some() {
                return None;
            }
            // A swap would overwrite what device work wrote there.
            if arena.gpu_written(gp) || written.iter().any(|w| overlaps(*w, gp)) || arena.locate(gp).is_err() {
                return None;
            }
            let (ver, _) = arena.cpu_page(sub?, page)?;
            out.push((page, ver));
        }
        page += PAGE;
    }
    Some(out)
}

/// Records the swaps `rewrote_pages` named: each page whose device version is not the one submission `sub` sees is written
/// with it (`cp_write`: `vkCmdUpdateBuffer` and its barrier), in the order of the replay's commands, so a reader recorded
/// earlier read the earlier version. Not inside a rendering instance.
pub(super) fn swap_pages(arena: &dyn Arena, rec: &mut dyn Recorder, sub: u32, pages: &[(u64, u32)]) -> Result<(), &'static str> {
    for &(page, ver) in pages {
        if arena.cpu_on_device(page) == Some(ver) {
            continue;
        }
        let (_, bytes) = arena.cpu_page(sub, page).ok_or("cpu_page_missing")?;
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let at = arena.locate(GuestRange { base: page, len: 4096 })?;
        rec.cp_write(BufRef { len: 4096, ..at }, &words)?;
        arena.set_cpu_on_device(page, ver);
    }
    Ok(())
}

/// Whether recording `pages` would write anything (a page whose device version differs).
pub(super) fn swaps_needed(arena: &dyn Arena, pages: &[(u64, u32)]) -> bool {
    pages.iter().any(|&(p, v)| arena.cpu_on_device(p) != Some(v))
}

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
                match self.lax {
                    Some(l) if self.saved => l.borrow_mut().push((addr, refusal::DESC_BLOCK_GPU_WRITTEN)),
                    _ => return Err(Why::at(refusal::DESC_BLOCK_GPU_WRITTEN, addr)),
                }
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
                        self.note_read(addr);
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
        match self.lax {
            // `--run-all` (stand-ins): a word device work wrote reads as the CPU view holds it; a word in no saved block
            // (an arena gap: the save holds no byte there) reads as zero. Each is noted by the hole's name.
            Some(l) => {
                if self.saved && self.stale.overlaps(addr, addr + 4) {
                    // (noted above)
                } else if self.saved && self.arena.gpu_written(r) {
                    l.borrow_mut().push((addr, refusal::DESC_BLOCK_GPU_WRITTEN));
                }
                let read = if self.saved { self.arena.read_stand_in(r, &mut b) } else { self.arena.read(r, &mut b) };
                match read {
                    Ok(()) => {}
                    Err(hole::ARENA_GAP) => {
                        l.borrow_mut().push((addr, hole::ARENA_GAP));
                        b = [0u8; 4];
                    }
                    Err(n) => return Err(Why::at(n, addr)),
                }
            }
            None => self.arena.read(r, &mut b).map_err(|n| Why::at(n, addr))?,
        }
        self.note_read(addr);
        Ok(u32::from_le_bytes(b))
    }

    /// The word at `addr` goes on the read log (a decode's reads are checked against what skipped commands wrote).
    fn note_read(&self, addr: u64) {
        if let Some(log) = self.log {
            let mut log = log.borrow_mut();
            match log.last_mut() {
                Some(last) if last.0 + last.1 == addr => last.1 += 4,
                _ => log.push((addr, 4)),
            }
        }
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
