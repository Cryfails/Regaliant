//! Piece lrrmap: the live replay maps each saved run the way the save's own mapping table says, not all writable.
//!
//! The save tool records, once per saved frame, the kernel's own map table at the hold (`maps-<i>.bin`, the values the title gave
//! `MemState::map`), one class byte per saved block (`cls-<i>.bin`), the PRT apertures (`prt.<i>.<k>`) and the mapping changes made
//! between the hold and the frame's end (`mapchg.<i>.<k>`, `changes_known`). `plan` turns them into the calls a boot's own
//! mapping made for the saved bytes, and `FramePlan::apply` makes them: the apertures first, then one `MemState::map` per run with
//! the recorded kind, protection, physical address and memory type, unchanged (Module and Internal included: `map` takes any kind).
//!
//! What is mapped is the saved bytes and nothing else: a call covers a saved block's extent clipped to one record, so a byte the save
//! does not hold stays unmapped (the engine refuses it by its own names; no byte is ever zero filled). Where a clipped piece begins
//! inside a Direct record its physical address moves on by the same offset (`MemState::split_at` does the same to a split Direct
//! mapping); for the other kinds the record's `phys` is kept (it is not an address there: records merge only when it is equal).
//!
//! Refusals (each block named; a refused block is not mapped and is not in `blocks`, so the player loads nothing into it):
//! * `lr_map_changes_unknown`: the save's change log did not reach back to the hold (`changes_known=0`), so no block's mapping is
//!   known to be the frame's (SAVETOOL-BRIEF section 3).
//! * `lr_map_block_unmapped_at_hold`: class byte 0xFE, no record under the block.
//! * `lr_map_changed_during_frame`: the block overlaps a `mapchg` range, memory the title mapped or unmapped after the hold.
//! * `lr_map_block_in_reserved`: the block overlaps a Reserved record; reserved memory holds no bytes, so there is nothing to place.
//! * `lr_map_block_partly_unmapped`: class byte 0xFF over a gap in the table; the bytes over the gap have no mapping to live in.
//!
//! A record whose flags bit 2 says its protection word has bits outside the five the kernel acts on (`PROT_KNOWN`) is NOT refused: a
//! boot passed that word to `MemState::map`, which acts on the five bits (`win_prot`, `gpu_write_class_in`) and keeps the word as given,
//! so the live host passes the same word, verbatim, and the engine sees the mapping a boot made. No source on disk gives the other
//! bits (0x40, 0x80 in the title save) a meaning, so none is given one here: they are counted, never acted on. `FramePlan::extra_prot`
//! counts the mapped records and blocks that carry them and the extra-bit words seen, and `ExtraProt::note_line` is the one named note
//! line (`lr_map_prot_extra_bits`).
//! A class byte 0xFF over records of different class (module segments of different protection meeting inside one block) is NOT
//! refused: the block is mapped by its records, one call each.
//!
//! A save with no `maps` line for the frame identifies each run of adjacent blocks as a separate saved allocation. It has no
//! Direct address or aperture. Table-based replay uses only recorded physical coverage. Touching Direct ranges are kept separate
//! unless overlapping views prove shared physical bytes. A map table does not record the original kernel allocation boundaries.
//!
//! Cost per frame (CPU, once, at load; nothing per draw or dispatch, no GPU work): one pass over the frame's blocks (about 12,600 in the
//! title save), each one binary search of the table (about 4,800 records) and a walk over the records it spans, then a sort of the
//! accepted pieces; one `MemState::map` per merged run. The extra-bit count adds one mask test per record walked and one push per
//! mapped block that touches such a record (a sort of those record indices at the end): no allocation per block. The save's `maps` and `cls` files are read once per frame.

#![allow(dead_code)]

use crate::gpu::native_frame::file_host::{BLOCK_BYTES, Save};
use crate::gpu::native_frame::savefmt::{CLS_MIXED, CLS_UNMAPPED, FRAME_BLOCK_BYTES, class_byte};
use crate::mem::{DMEM_SIZE, GUEST_BASE, GUEST_END, MAP_FLAG_FILE, MapRec, MemError, MemState, PAGE, PROT_CPU_READ, PROT_CPU_WRITE, PROT_KNOWN, VmaKind, win_prot};

/// The name a mapping from a table record carries (`MemState::map`'s `name`; the table does not hold names).
pub(crate) const SAVED_NAME: &str = "replay-saved";
/// The name of a record whose flags bit 0 says it is a file map (`MemState::map`'s name `mmap-file`, which the engine's own
/// `gpu_write_class_in` reads as ours, not the title's).
pub(crate) const FILE_NAME: &str = "mmap-file";
/// A saved run with no recorded map table uses host-owned memory. `phys` is unused for this kind.
pub(crate) const LEGACY_KIND: VmaKind = VmaKind::Flexible;
pub(crate) const LEGACY_PROT: u32 = 3;
pub(crate) const LEGACY_NAME: &str = "replay-saved-allocation";

pub(crate) const REFUSE_CHANGES_UNKNOWN: &str = "lr_map_changes_unknown";
pub(crate) const REFUSE_UNMAPPED: &str = "lr_map_block_unmapped_at_hold";
pub(crate) const REFUSE_CHANGED: &str = "lr_map_changed_during_frame";
/// The name of the one note line that counts the mapped records with protection bits outside the five the kernel acts on.
pub(crate) const NOTE_EXTRA_PROT: &str = "lr_map_prot_extra_bits";
pub(crate) const REFUSE_RESERVED: &str = "lr_map_block_in_reserved";
pub(crate) const REFUSE_GAP: &str = "lr_map_block_partly_unmapped";

/// One `MemState::map` call, with the values it takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MapCall {
    pub start: u64,
    pub size: u64,
    pub kind: VmaKind,
    pub prot: u32,
    pub phys: u64,
    pub mtype: i32,
    pub name: &'static str,
}

impl MapCall {
    pub fn end(&self) -> u64 {
        self.start + self.size
    }

    /// The call on a map table.
    pub fn map_into(&self, st: &mut MemState) -> Result<u64, MemError> {
        if self.kind != VmaKind::Direct {
            return st.map(self.start, self.size, self.kind, self.prot, self.phys, self.mtype, self.name);
        }
        if self.start < GUEST_BASE || self.start.checked_add(self.size).is_none_or(|end| end > GUEST_END) {
            return Err(MemError::Invalid);
        }
        let interval = DirectInterval::from_call(self)?;
        if !crate::sections::on() && st.vmas.values().any(|view| {
            view.kind == VmaKind::Direct && view.phys < interval.end && interval.start < view.phys + view.size
                && view.phys.wrapping_sub(view.start) != self.phys.wrapping_sub(self.start)
        }) {
            return Err(MemError::Invalid);
        }
        let added = interval.restore(st)?;
        let result = st.map(self.start, self.size, self.kind, self.prot, self.phys, self.mtype, self.name);
        if result.is_err() {
            for (lo, hi) in added {
                st.dmem_release(lo, hi - lo);
            }
        }
        result
    }

    /// Runs `f` (which writes the saved bytes into the run) with the host's pages of the run writable, and puts the recorded
    /// protection back after it: a Module or a read-only mapping is read-only to the process, as in a boot, where the loader fills
    /// it before it protects it. A run the host already holds writable (`win_prot`) is not touched: one check, no host call.
    /// Cost: two `VirtualProtect` calls per non-writable run, once at load.
    pub fn with_host_writable<R>(&self, f: impl FnOnce() -> R) -> Result<R, String> {
        self.with_slice_writable(self.start, self.size, f)
    }

    pub fn with_slice_writable<R>(&self, start: u64, size: u64, f: impl FnOnce() -> R) -> Result<R, String> {
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, PAGE_READWRITE};
        if start < self.start || size == 0 || start.checked_add(size).is_none_or(|end| end > self.end()) {
            return Err("saved slice exceeds its mapping".into());
        }
        let w = win_prot(self.prot);
        if w == PAGE_READWRITE || w == PAGE_EXECUTE_READWRITE {
            return Ok(f());
        }
        let err = |what: &str, e: MemError| format!("{what} {start:#x}+{size:#x}: {e:?}");
        // Through the memory manager's own helper: it puts the protection back and tells the held-copy table the range was written.
        crate::mem::with_host_pages_writable(start, size, PROT_CPU_READ | PROT_CPU_WRITE, self.prot, f).map_err(|(what, e)| err(what, e))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirectInterval {
    start: u64,
    end: u64,
    mtype: i32,
}

impl DirectInterval {
    fn from_call(call: &MapCall) -> Result<Self, MemError> {
        let end = call.phys.checked_add(call.size).filter(|&end| end <= DMEM_SIZE).ok_or(MemError::Invalid)?;
        if call.size == 0 {
            return Err(MemError::Invalid);
        }
        Ok(Self { start: call.phys, end, mtype: call.mtype })
    }

    /// Reuse recorded physical coverage without replacing an existing lifetime. Only allocate exact holes.
    fn restore(self, st: &mut MemState) -> Result<Vec<(u64, u64)>, MemError> {
        let mut gaps = Vec::new();
        let mut at = self.start;
        let first = st.dmem.range(..=at).next_back().map_or(at, |(&base, _)| base);
        for (&base, block) in st.dmem.range(first..self.end) {
            let end = base + block.size;
            if end <= at {
                continue;
            }
            if block.mtype != self.mtype {
                return Err(MemError::Invalid);
            }
            if at < base {
                gaps.push((at, base));
            }
            at = end;
        }
        if at < self.end {
            gaps.push((at, self.end));
        }
        if gaps.iter().any(|&(lo, _)| lo % PAGE != 0) {
            return Err(MemError::Invalid);
        }
        for (i, &(lo, hi)) in gaps.iter().enumerate() {
            if st.dmem_allocate(lo, hi, hi - lo, PAGE, self.mtype) != Some(lo) {
                for &(start, end) in &gaps[..i] {
                    st.dmem_release(start, end - start);
                }
                return Err(MemError::NoSpace);
            }
        }
        Ok(gaps)
    }
}

/// A saved block the plan maps (its bytes go to `addr`; `len` is `blocks.idx`'s, a block may be shorter than 64 KiB).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlannedBlock {
    pub addr: u64,
    pub hash: u64,
    pub len: u32,
}

/// A saved block the live host does not map, and the name of why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockRefusal {
    pub addr: u64,
    pub name: &'static str,
}

/// The mapped records whose protection word has bits outside the five the kernel acts on (`PROT_KNOWN`): a count, not a refusal.
/// The word itself goes to `MemState::map` whole (`MapCall::prot`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExtraProt {
    /// Records of the table with such a word that at least one mapped block touches.
    pub records: usize,
    /// Mapped blocks that touch at least one such record.
    pub blocks: usize,
    /// The distinct extra-bit words (`prot & !PROT_KNOWN`) those records carry, ascending.
    pub values: Vec<u32>,
}

impl ExtraProt {
    /// The one note line, None when no mapped record has extra bits (no line then).
    pub fn note_line(&self) -> Option<String> {
        if self.records == 0 {
            return None;
        }
        let values: Vec<String> = self.values.iter().map(|v| format!("{v:#x}")).collect();
        Some(format!("{NOTE_EXTRA_PROT}: records={} blocks={} extra_bits=[{}]", self.records, self.blocks, values.join(",")))
    }
}

/// What `plan` makes of one saved frame.
#[derive(Debug, Default)]
pub(crate) struct FramePlan {
    /// The mapped records and blocks with protection bits outside the five the kernel acts on (`note_line` names them).
    pub extra_prot: ExtraProt,
    /// The map calls, by address, disjoint.
    pub calls: Vec<MapCall>,
    /// The apertures to set (index 0 to 2, `(base, size)`, `(0, 0)` where the save names none): None for a save with no table.
    pub prt: Option<[(u64, u64); 3]>,
    /// The blocks the calls cover, by address.
    pub blocks: Vec<PlannedBlock>,
    /// The blocks left out, by address.
    pub refused: Vec<BlockRefusal>,
    /// Made from the save's table (false: the old all-writable mapping).
    pub from_table: bool,
}

impl FramePlan {
    /// The name `addr`'s block was refused by, if it was.
    pub fn refusal_at(&self, addr: u64) -> Option<&'static str> {
        self.refused.binary_search_by_key(&addr, |r| r.addr).ok().map(|k| self.refused[k].name)
    }

    /// Refusal names with the count of blocks each names, sorted by name.
    pub fn refusal_counts(&self) -> Vec<(&'static str, usize)> {
        let mut m: std::collections::BTreeMap<&'static str, usize> = std::collections::BTreeMap::new();
        for r in &self.refused {
            *m.entry(r.name).or_default() += 1;
        }
        m.into_iter().collect()
    }

    /// Makes the plan: the apertures first (`set_prt`, only when the save has a table), then each call in address order (`map_one`).
    /// Returns what `map_one` refused, as text; a failed call is not retried and does not stop the others (as `census::map_frame`).
    /// The caller loads the bytes of `blocks` only after this returns, or from inside `map_one` after the run it was called for.
    pub fn apply(&self, set_prt: impl FnOnce([(u64, u64); 3]), mut map_one: impl FnMut(&MapCall) -> Result<(), String>) -> Vec<String> {
        if let Some(t) = self.prt {
            set_prt(t);
        }
        let mut problems = Vec::new();
        for c in &self.calls {
            if let Err(e) = map_one(c) {
                problems.push(format!("map_failed {:#x}+{:#x} ({e})", c.start, c.size));
            }
        }
        problems
    }

    fn direct_intervals(&self) -> Result<(Vec<DirectInterval>, bool), String> {
        let mut ranges = self.calls.iter().filter(|call| call.kind == VmaKind::Direct)
            .map(|call| DirectInterval::from_call(call).map_err(|e| format!("recorded_direct_interval {:#x}+{:#x}: {e:?}", call.phys, call.size)))
            .collect::<Result<Vec<_>, _>>()?;
        ranges.sort_unstable_by_key(|r| r.start);
        let mut shared = false;
        let mut intervals: Vec<DirectInterval> = Vec::new();
        for next in ranges {
            match intervals.last_mut() {
                Some(prev) if next.start < prev.end => {
                    if next.mtype != prev.mtype {
                        return Err(format!("recorded_direct_alias_type at {:#x}", next.start));
                    }
                    prev.end = prev.end.max(next.end);
                    shared = true;
                }
                // Touching ranges alone do not prove a shared allocation.
                _ => intervals.push(next),
            }
        }
        Ok((intervals, shared))
    }

    /// Restore the physical intervals before installing any views. Two views of
    /// the same recorded bytes need shared host storage as well as a common lifetime.
    pub fn apply_to_process(&self) -> Result<bool, String> {
        let (intervals, shared) = self.direct_intervals()?;
        if shared && !crate::sections::on() {
            return Err("recorded_direct_alias_without_shared_backing".into());
        }
        let mut st = crate::mem::MEM.lock();
        let mut added = Vec::new();
        for interval in intervals {
            match interval.restore(&mut st) {
                Ok(gaps) => added.extend(gaps),
                Err(e) => {
                    for (lo, hi) in added {
                        st.dmem_release(lo, hi - lo);
                    }
                    return Err(format!("recorded_direct_allocation {:#x}..{:#x}: {e:?}", interval.start, interval.end));
                }
            }
        }
        if let Some(table) = self.prt {
            *crate::hle::kernel::ps5::PRT_APERTURES.lock() = table;
        }
        for (i, call) in self.calls.iter().enumerate() {
            // The whole plan already has backing, including overlaps in either VA order.
            if let Err(e) = st.map(call.start, call.size, call.kind, call.prot, call.phys, call.mtype, call.name) {
                for prior in &self.calls[..i] {
                    st.unmap_range(prior.start, prior.end());
                }
                for (lo, hi) in added {
                    st.dmem_release(lo, hi - lo);
                }
                return Err(format!("map_failed {:#x}+{:#x} ({e:?})", call.start, call.size));
            }
        }
        Ok(shared)
    }
}

/// One block of the frame's list, as the table plan reads it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ListedBlock {
    pub addr: u64,
    pub hash: u64,
    /// The block's length from `blocks.idx`, or the name of why the save has none (the save's own hole name).
    pub len: Result<u32, &'static str>,
}

/// The plan for frame `frame` of `save`.
pub(crate) fn plan(save: &Save, frame: usize) -> Result<FramePlan, String> {
    if save.maps(frame)?.is_none() {
        return plan_legacy(save, frame);
    }
    plan_from_save(save, frame)
}

fn plan_from_save(save: &Save, frame: usize) -> Result<FramePlan, String> {
    let recs = save.maps(frame)?.ok_or_else(|| format!("frame {frame} has no map table"))?;
    let known = save.meta.maps.get(frame).and_then(|m| m.as_ref()).map(|m| m.changes_known).ok_or_else(|| format!("frame {frame} has no maps line"))?;
    let cls = save.block_classes(frame)?.ok_or_else(|| format!("frame {frame} has no class bytes"))?;
    let path = save.dir.join(format!("frame-{frame}.blocks"));
    let raw = super::super::file_host::load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if raw.len() % FRAME_BLOCK_BYTES != 0 {
        return Err(format!("{}: {} bytes is not a whole number of {FRAME_BLOCK_BYTES}-byte records", path.display(), raw.len()));
    }
    let list: Vec<ListedBlock> = raw
        .chunks_exact(FRAME_BLOCK_BYTES)
        .map(|c| {
            let (addr, hash) = (u64::from_le_bytes(c[0..8].try_into().unwrap()), u64::from_le_bytes(c[8..16].try_into().unwrap()));
            ListedBlock { addr, hash, len: save.block_len(hash).map_err(|e| e.0) }
        })
        .collect();
    let (no_prt, no_chg) = (Vec::new(), Vec::new());
    let prt = save.meta.prt.get(frame).unwrap_or(&no_prt);
    let chg = save.meta.mapchg.get(frame).unwrap_or(&no_chg);
    plan_from_table(&list, &cls, &recs, known, prt, chg)
}

/// The table plan, pure: `list` the frame's blocks in the order of `frame-<i>.blocks`, `cls` their class bytes, `recs` the map table
/// (sorted, disjoint), `known` the save's `changes_known`, `prt` and `chg` its `prt` and `mapchg` lines. A class byte that is not what
/// the table gives for the block, a block listed twice and a kind no record can have are errors: the save is wrong, not refused.
pub(crate) fn plan_from_table(
    list: &[ListedBlock],
    cls: &[u8],
    recs: &[MapRec],
    known: bool,
    prt: &[(u32, u64, u64)],
    chg: &[(u64, u64, u64)],
) -> Result<FramePlan, String> {
    if list.len() != cls.len() {
        return Err(format!("{} class bytes for {} blocks", cls.len(), list.len()));
    }
    let mut table = [(0u64, 0u64); 3];
    for &(i, base, size) in prt {
        *table.get_mut(i as usize).ok_or_else(|| format!("prt names aperture {i}, the kernel has 0 to 2"))? = (base, size);
    }
    let mut out = FramePlan { prt: Some(table), from_table: true, ..Default::default() };
    // (record index, start, end) of every accepted piece.
    let mut pieces: Vec<(usize, u64, u64)> = Vec::new();
    // The records with extra protection bits that a mapped block touches (indices into `recs`), and how many such blocks there are.
    let mut extra_recs: Vec<usize> = Vec::new();
    let mut extra_blocks = 0usize;
    for (b, &c) in list.iter().zip(cls) {
        let len = match b.len {
            Ok(l) => l as u64,
            Err(name) => {
                out.refused.push(BlockRefusal { addr: b.addr, name });
                continue;
            }
        };
        let end = b.addr.checked_add(len).ok_or_else(|| format!("block {:#x} runs past the address space", b.addr))?;
        let first = recs.partition_point(|r| r.end() <= b.addr);
        let (mut at, mut seen, mut differ, mut gap, mut reserved, mut last) = (b.addr, None::<u8>, false, false, false, first);
        for (k, r) in recs[first..].iter().enumerate().take_while(|(_, r)| r.start < end) {
            if VmaKind::from_code(r.kind).is_none() {
                return Err(format!("the record at {:#x} has the unknown kind {}", r.start, r.kind));
            }
            let rc = class_byte(r.kind, r.prot);
            gap |= r.start > at;
            differ |= seen.is_some_and(|s| s != rc);
            seen = Some(rc);
            reserved |= r.kind == VmaKind::Reserved.code();
            at = r.end();
            last = first + k + 1;
        }
        gap |= seen.is_some() && at < end;
        let expect = match seen {
            None => CLS_UNMAPPED,
            Some(_) if gap || differ => CLS_MIXED,
            Some(s) => s,
        };
        if c != expect {
            return Err(format!("the class byte of block {:#x} is {c:#x}, the map table gives {expect:#x}", b.addr));
        }
        let name = if !known {
            Some(REFUSE_CHANGES_UNKNOWN)
        } else if c == CLS_UNMAPPED {
            Some(REFUSE_UNMAPPED)
        } else if chg.iter().any(|&(_, lo, hi)| lo < end && b.addr < hi) {
            Some(REFUSE_CHANGED)
        } else if reserved {
            Some(REFUSE_RESERVED)
        } else if gap {
            Some(REFUSE_GAP)
        } else {
            None
        };
        if let Some(name) = name {
            out.refused.push(BlockRefusal { addr: b.addr, name });
            continue;
        }
        out.blocks.push(PlannedBlock { addr: b.addr, hash: b.hash, len: len as u32 });
        let before = extra_recs.len();
        for (k, r) in recs[first..last].iter().enumerate() {
            pieces.push((first + k, r.start.max(b.addr), r.end().min(end)));
            if r.prot & !PROT_KNOWN != 0 {
                extra_recs.push(first + k);
            }
        }
        extra_blocks += (extra_recs.len() > before) as usize;
    }
    out.blocks.sort_unstable_by_key(|b| b.addr);
    out.refused.sort_unstable_by_key(|b| b.addr);
    if let Some(w) = out.blocks.windows(2).find(|w| w[0].addr + w[0].len as u64 > w[1].addr) {
        return Err(format!("block {:#x} is listed twice or overlaps the next", w[0].addr));
    }
    if let Some(w) = out.refused.windows(2).find(|w| w[0].addr == w[1].addr) {
        return Err(format!("block {:#x} is listed twice", w[0].addr));
    }
    extra_recs.sort_unstable();
    extra_recs.dedup();
    let mut values: Vec<u32> = extra_recs.iter().map(|&k| recs[k].prot & !PROT_KNOWN).collect();
    values.sort_unstable();
    values.dedup();
    out.extra_prot = ExtraProt { records: extra_recs.len(), blocks: extra_blocks, values };
    pieces.sort_unstable_by_key(|p| p.1);
    let mut merged: Vec<(usize, u64, u64)> = Vec::with_capacity(pieces.len());
    for p in pieces {
        match merged.last_mut() {
            Some(m) if m.0 == p.0 && m.2 == p.1 => m.2 = p.2,
            _ => merged.push(p),
        }
    }
    for (k, lo, hi) in merged {
        let r = &recs[k];
        let kind = VmaKind::from_code(r.kind).ok_or_else(|| format!("the record at {:#x} has the unknown kind {}", r.start, r.kind))?;
        let phys = if kind == VmaKind::Direct { r.phys.checked_add(lo - r.start).ok_or_else(|| format!("the record at {:#x}: physical address overflows", r.start))? } else { r.phys };
        let name = if r.flags & MAP_FLAG_FILE != 0 { FILE_NAME } else { SAVED_NAME };
        out.calls.push(MapCall { start: lo, size: hi - lo, kind, prot: r.prot, phys, mtype: r.mtype, name });
    }
    Ok(out)
}

/// The old mapping, for a save with no table: every readable block writable, one call per run of adjacent blocks, as
/// `census::map_frame` makes them (it takes `frame_blocks`, sorts by address, and a short block ends its run).
fn plan_legacy(save: &Save, frame: usize) -> Result<FramePlan, String> {
    let map = save.frame_blocks(frame)?;
    let mut list: Vec<(u64, u64)> = map.iter().map(|(&a, &h)| (a, h)).collect();
    list.sort();
    let mut out = FramePlan::default();
    let mut run: Option<(u64, u64)> = None;
    let flush = |run: &mut Option<(u64, u64)>, calls: &mut Vec<MapCall>| {
        if let Some((s, e)) = run.take() {
            calls.push(MapCall { start: s, size: e - s, kind: LEGACY_KIND, prot: LEGACY_PROT, phys: 0, mtype: 0, name: LEGACY_NAME });
        }
    };
    for (addr, hash) in list {
        let len = match save.block_len(hash) {
            Ok(l) => l,
            Err((name, _)) => {
                out.refused.push(BlockRefusal { addr, name });
                continue;
            }
        };
        out.blocks.push(PlannedBlock { addr, hash, len });
        match run {
            Some((_, e)) if e == addr => run.as_mut().unwrap().1 = addr + len as u64,
            _ => {
                flush(&mut run, &mut out.calls);
                run = Some((addr, addr + len as u64));
            }
        }
        // A short block ends its run.
        if len as u64 != BLOCK_BYTES {
            flush(&mut run, &mut out.calls);
        }
    }
    flush(&mut run, &mut out.calls);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::file_host::testsave::{Deflate, TestFrame, display, temp_dir, write};
    use crate::gpu::native_frame::lr::host::ReplayHost;
    use crate::gpu::native_frame::savefmt as sf;
    use crate::mem::{MAP_FLAG_HOST_HOLE, PROT_CPU_EXEC, PROT_GPU_READ, PROT_GPU_WRITE};
    use std::sync::Arc;

    const RW: u32 = PROT_CPU_READ | PROT_CPU_WRITE;
    const GPU: u32 = PROT_GPU_READ | PROT_GPU_WRITE;
    const B: u64 = BLOCK_BYTES;

    fn rec(start: u64, size: u64, kind: VmaKind, prot: u32) -> MapRec {
        MapRec { start, size, phys: 0, prot, mtype: 0, kind: kind.code(), flags: if prot & !crate::mem::PROT_KNOWN != 0 { crate::mem::MAP_FLAG_EXTRA_PROT } else { 0 } }
    }

    fn blk(addr: u64) -> ListedBlock {
        ListedBlock { addr, hash: addr ^ 0x5555, len: Ok(B as u32) }
    }

    /// The class bytes the writer makes for these blocks (`save::class_bytes`), so each test states only the table and the blocks.
    fn cls_of(list: &[ListedBlock], recs: &[MapRec]) -> Vec<u8> {
        let blocks: Vec<(u64, u32)> = list.iter().map(|b| (b.addr, *b.len.as_ref().unwrap())).collect();
        crate::gpu::native_frame::save::class_bytes(&blocks, recs)
    }

    fn plan_of(list: &[ListedBlock], recs: &[MapRec], known: bool, chg: &[(u64, u64, u64)]) -> FramePlan {
        plan_from_table(list, &cls_of(list, recs), recs, known, &[], chg).unwrap()
    }

    /// Each kind and each protection word maps verbatim: Direct (physical address and type), Flexible, Module, Internal, a GPU-only
    /// record, a file map, and every protection bit alone; a piece inside a Direct record moves its physical address on.
    #[test]
    fn each_record_is_mapped_with_its_recorded_values() {
        let direct = MapRec { phys: 0x1234_0000, mtype: 3, ..rec(0x10_0000_0000, 0x40_0000, VmaKind::Direct, RW | GPU) };
        let flex = MapRec { mtype: 1, ..rec(0x10_0040_0000, 0x8_0000, VmaKind::Flexible, RW) };
        let module = rec(0x8_0000_0000, 0x4_0000, VmaKind::Module, PROT_CPU_READ | PROT_CPU_EXEC);
        let internal = rec(0x4_0000_0000, 0x2_0000, VmaKind::Internal, RW);
        let gpu_only = MapRec { phys: 7, ..rec(0x10_0100_0000, 0x2_0000, VmaKind::Flexible, GPU) };
        let file = MapRec { flags: MAP_FLAG_FILE, ..rec(0x30_0000_0000, 0x2_0000, VmaKind::Flexible, RW) };
        let mut recs = vec![internal, module, direct, flex, gpu_only, file];
        // Every protection bit alone, and none, as Module records (the kernel acts on five bits).
        for (i, p) in [0u32, 0x1, 0x2, 0x4, 0x10, 0x20].into_iter().enumerate() {
            recs.push(rec(0x40_0000_0000 + i as u64 * 0x10_0000, B, VmaKind::Module, p));
        }
        recs.sort_by_key(|r| r.start);
        let list: Vec<ListedBlock> = vec![
            blk(0x4_0000_0000),
            blk(0x4_0001_0000),
            blk(0x8_0000_0000),
            blk(0x10_0000_0000), // inside the Direct record at its start
            blk(0x10_0010_0000), // 1 MiB in: phys moves on by 1 MiB
            blk(0x10_0011_0000), // adjacent to the one before: one call
            blk(0x10_0040_0000),
            blk(0x10_0100_0000),
            blk(0x30_0000_0000),
            blk(0x40_0000_0000),
            blk(0x40_0010_0000),
            blk(0x40_0020_0000),
            blk(0x40_0030_0000),
            blk(0x40_0040_0000),
            blk(0x40_0050_0000),
        ];
        let p = plan_of(&list, &recs, true, &[]);
        assert!(p.refused.is_empty(), "{:?}", p.refused);
        let want = vec![
            MapCall { start: 0x4_0000_0000, size: 0x2_0000, kind: VmaKind::Internal, prot: RW, phys: 0, mtype: 0, name: SAVED_NAME },
            MapCall { start: 0x8_0000_0000, size: B, kind: VmaKind::Module, prot: PROT_CPU_READ | PROT_CPU_EXEC, phys: 0, mtype: 0, name: SAVED_NAME },
            MapCall { start: 0x10_0000_0000, size: B, kind: VmaKind::Direct, prot: RW | GPU, phys: 0x1234_0000, mtype: 3, name: SAVED_NAME },
            MapCall { start: 0x10_0010_0000, size: 2 * B, kind: VmaKind::Direct, prot: RW | GPU, phys: 0x1234_0000 + 0x10_0000, mtype: 3, name: SAVED_NAME },
            MapCall { start: 0x10_0040_0000, size: B, kind: VmaKind::Flexible, prot: RW, phys: 0, mtype: 1, name: SAVED_NAME },
            MapCall { start: 0x10_0100_0000, size: B, kind: VmaKind::Flexible, prot: GPU, phys: 7, mtype: 0, name: SAVED_NAME },
            MapCall { start: 0x30_0000_0000, size: B, kind: VmaKind::Flexible, prot: RW, phys: 0, mtype: 0, name: FILE_NAME },
        ];
        assert_eq!(&p.calls[..want.len()], &want[..]);
        let prots: Vec<u32> = p.calls[want.len()..].iter().map(|c| c.prot).collect();
        assert_eq!(prots, vec![0, 0x1, 0x2, 0x4, 0x10, 0x20], "every protection word as recorded");
        assert!(p.calls[want.len()..].iter().all(|c| c.kind == VmaKind::Module && c.size == B));
        assert_eq!(p.calls.len(), want.len() + 6);
        assert_eq!(p.blocks.len(), list.len());
        assert!(p.from_table);
        // A block inside a record clips to the block (the rest of the record stays unmapped), however large the record.
        assert!(p.calls.iter().all(|c| c.size <= 2 * B));
    }

    /// The apertures are set before the first map call, the unnamed ones are zero, and a range no saved block touches is not mapped
    /// (not a whole record, not the gap inside it between two saved runs).
    #[test]
    fn apertures_come_first_and_unsaved_ranges_stay_unmapped() {
        let big = rec(0x10_0000_0000, 0x100_0000, VmaKind::Flexible, RW);
        let other = rec(0x20_0000_0000, 0x10_0000, VmaKind::Direct, RW);
        let recs = vec![big, other];
        let list = vec![blk(0x10_0000_0000), blk(0x10_0050_0000)];
        let cls = cls_of(&list, &recs);
        let prt = [(2u32, 0x4000u64, 0x8000u64), (0, 0x10_0000_0000, 0xec_0000_0000)];
        let p = plan_from_table(&list, &cls, &recs, true, &prt, &[]).unwrap();
        assert_eq!(p.prt, Some([(0x10_0000_0000, 0xec_0000_0000), (0, 0), (0x4000, 0x8000)]));
        assert_eq!(p.calls.iter().map(|c| (c.start, c.size)).collect::<Vec<_>>(), vec![(0x10_0000_0000, B), (0x10_0050_0000, B)], "the 16 MiB record maps its two saved blocks only; `other` maps nothing");
        let events = std::cell::RefCell::new(Vec::new());
        let problems = p.apply(|t| events.borrow_mut().push(format!("prt {t:x?}")), |c| {
            events.borrow_mut().push(format!("map {:x}", c.start));
            Ok(())
        });
        assert!(problems.is_empty());
        let e = events.into_inner();
        assert_eq!(e.len(), 3);
        assert!(e[0].starts_with("prt ") && e[1] == "map 1000000000" && e[2] == "map 1000500000", "{e:?}");
        // A call that fails is named and the others still run.
        let seen = std::cell::Cell::new(0);
        let problems = p.apply(|_| {}, |c| {
            seen.set(seen.get() + 1);
            if c.start == 0x10_0000_0000 { Err("Busy".into()) } else { Ok(()) }
        });
        assert_eq!((problems.len(), seen.get()), (1, 2));
        assert!(problems[0].contains("map_failed 0x1000000000+0x10000") && problems[0].contains("Busy"), "{problems:?}");
        // No aperture index outside 0 to 2.
        assert!(plan_from_table(&list, &cls, &recs, true, &[(3, 0x1000, 0x1000)], &[]).is_err());
    }

    /// The table maps for real: through `MemState::map` the table holds exactly the recorded kind, protection, physical address, type
    /// and name for every kind (Module and Internal too), and an unsaved byte is in no mapping. The host's pages of a read-only run
    /// are written through `with_host_writable` and are read-only again after it.
    #[test]
    fn the_calls_make_the_recorded_mapping_in_the_kernel_table() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, VirtualQuery};
        crate::hle::kernel::time::init();
        static TAKE: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        let _serial = TAKE.lock();
        let base = 0x7a0_0000_0000u64;
        let recs = vec![
            MapRec { phys: 0x40_0000, mtype: 2, ..rec(base, 4 * B, VmaKind::Direct, RW | GPU) },
            rec(base + 0x10_0000, 2 * B, VmaKind::Flexible, GPU),
            rec(base + 0x20_0000, B, VmaKind::Module, PROT_CPU_READ | PROT_CPU_EXEC),
            rec(base + 0x30_0000, B, VmaKind::Internal, RW),
            // Protection words with bits outside the five (0xf3 is the title's Direct word), kept whole by the kernel table.
            MapRec { phys: 0x100_0000, mtype: 1, ..rec(base + 0x40_0000, 2 * B, VmaKind::Direct, RW | GPU | 0xC0) },
            rec(base + 0x50_0000, B, VmaKind::Flexible, RW | 0x100),
        ];
        let list = vec![blk(base + B), blk(base + 2 * B), blk(base + 0x10_0000), blk(base + 0x20_0000), blk(base + 0x30_0000), blk(base + 0x40_0000), blk(base + 0x40_0000 + B), blk(base + 0x50_0000)];
        let p = plan_of(&list, &recs, true, &[]);
        let problems = p.apply(|_| {}, |c| c.map_into(&mut crate::mem::MEM.lock()).map(|_| ()).map_err(|e| format!("{e:?}")));
        assert!(problems.is_empty(), "{problems:?}");
        {
            let st = crate::mem::MEM.lock();
            let v = st.find(base + B).unwrap();
            assert_eq!((v.start, v.size, v.kind, v.prot, v.phys, v.mtype, v.name.as_str()), (base + B, 2 * B, VmaKind::Direct, RW | GPU, 0x40_0000 + B, 2, SAVED_NAME));
            let v = st.find(base + 0x10_0000).unwrap();
            assert_eq!((v.kind, v.prot, v.size), (VmaKind::Flexible, GPU, B));
            let v = st.find(base + 0x20_0000).unwrap();
            assert_eq!((v.kind, v.prot), (VmaKind::Module, PROT_CPU_READ | PROT_CPU_EXEC));
            let v = st.find(base + 0x30_0000).unwrap();
            assert_eq!((v.kind, v.prot), (VmaKind::Internal, RW));
            let v = st.find(base + 0x40_0000).unwrap();
            assert_eq!((v.kind, v.prot, v.size, v.phys, v.mtype), (VmaKind::Direct, 0xF3, 2 * B, 0x100_0000, 1), "the extra bits are kept as a boot keeps them");
            assert_eq!(st.find(base + 0x50_0000).unwrap().prot, RW | 0x100);
            assert!(st.find(base).is_none() && st.find(base + 3 * B).is_none() && st.find(base + 0x10_0000 + B).is_none(), "unsaved bytes are in no mapping");
            assert_eq!(st.dmem_type_at(0x40_0000 + B), Some(2));
            assert_eq!(st.dmem_type_at(0x40_0000), None, "only recorded bytes get backing");
        }
        // The module's pages are read-only to the process; the bytes go in through the bracket and the protection comes back.
        let module = p.calls.iter().find(|c| c.kind == VmaKind::Module).unwrap();
        module.with_host_writable(|| unsafe { std::ptr::write_volatile(module.start as *mut u8, 0xA5) }).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile(module.start as *const u8) }, 0xA5);
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        unsafe { VirtualQuery(module.start as _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
        assert_eq!(mbi.Protect, PAGE_EXECUTE_READ, "the recorded protection is back");
        // A writable run is not touched.
        let direct = &p.calls[0];
        assert_eq!(direct.with_host_writable(|| 41 + 1).unwrap(), 42);
        for c in &p.calls {
            crate::mem::MEM.lock().unmap_range(c.start, c.end());
        }
        crate::mem::MEM.lock().dmem_release(0x40_0000 + B, 2 * B);
        crate::mem::MEM.lock().dmem_release(0x100_0000, 2 * B);
    }

    #[test]
    fn n16h_direct_intervals_keep_aliases_and_refuse_guessed_relationships() {
        let base = 0x7a2_0000_0000;
        let physical = 0x2f00_0000;
        let view = |va, phys, size, mtype| MapCall { start: va, size, kind: VmaKind::Direct, prot: PROT_CPU_READ, phys, mtype, name: SAVED_NAME };
        let left = view(base, physical, 2 * PAGE, 4);
        let alias = view(base + B, physical + PAGE, 2 * PAGE, 4);
        let adjacent = view(base + 2 * B, physical + 3 * PAGE, PAGE, 4);
        let mut plan = FramePlan { calls: vec![alias.clone(), adjacent, left.clone()], ..Default::default() };
        let (intervals, shared) = plan.direct_intervals().unwrap();
        assert!(shared);
        assert_eq!(intervals, [
            DirectInterval { start: physical, end: physical + 3 * PAGE, mtype: 4 },
            DirectInterval { start: physical + 3 * PAGE, end: physical + 4 * PAGE, mtype: 4 },
        ]);
        let mut st = MemState::for_test();
        intervals[0].restore(&mut st).unwrap();
        assert!(DirectInterval::from_call(&alias).unwrap().restore(&mut st).unwrap().is_empty());
        assert_eq!(st.dmem.len(), 1);
        assert_eq!(st.dmem_type_at(physical + 3 * PAGE), None);
        plan.calls[0].mtype = 5;
        assert!(plan.direct_intervals().unwrap_err().contains("recorded_direct_alias_type"));
        assert_eq!(DirectInterval::from_call(&plan.calls[0]).unwrap().restore(&mut st), Err(MemError::Invalid));
        assert_eq!(st.dmem_type_at(physical + PAGE), Some(4));
    }

    #[test]
    fn n16h_direct_backing_refuses_an_unmapped_byte_and_a_replaced_allocation() {
        crate::hle::kernel::time::init();
        let start = 0x7a3_0000_0000;
        let phys = 0x2f10_0000;
        let call = MapCall { start, size: B, kind: VmaKind::Direct, prot: PROT_CPU_READ, phys, mtype: 4, name: SAVED_NAME };
        let map = || call.map_into(&mut crate::mem::MEM.lock()).unwrap();
        map();
        let old = crate::mem::direct_backing(start, start + B).expect("saved view has a lifetime");
        assert_eq!(old.physical, phys);
        assert!(crate::mem::direct_backing(start, start + B + 1).is_none());
        assert!(crate::mem::direct_backing_current(old));
        crate::mem::MEM.lock().dmem_release(phys, B);
        map();
        let replaced = crate::mem::direct_backing(start, start + B).expect("replacement is backed");
        assert_ne!(old.lifetime, replaced.lifetime);
        assert!(!crate::mem::direct_backing_current(old));
        assert!(crate::mem::direct_backing_current(replaced));
        crate::mem::MEM.lock().dmem_release(phys, B);
    }

    /// Each refusal by its own name, with the blocks around it still mapped: a block no record is under (0xFE), a mapchg range (inside, spanning, and touching without overlap), a Reserved record (and the host-hole one), a block over a gap;
    /// and with `changes_known=0` every block.
    #[test]
    fn blocks_are_refused_by_name_and_the_others_still_map() {
        let ok = rec(0x10_0000_0000, 0x10_0000, VmaKind::Flexible, RW);
        let extra = rec(0x11_0000_0000, 0x2_0000, VmaKind::Direct, RW | GPU | 0xC0);
        let reserved = rec(0x12_0000_0000, 0x2_0000, VmaKind::Reserved, 0);
        let host = MapRec { flags: MAP_FLAG_HOST_HOLE, ..rec(0x12_1000_0000, B, VmaKind::Reserved, 0) };
        let edge = rec(0x13_0000_0000, 0x1_8000, VmaKind::Flexible, RW);
        let recs = vec![ok, extra, reserved, host, edge];
        let list = vec![
            blk(0x10_0000_0000), // mapped
            blk(0x10_0001_0000), // mapped
            blk(0x10_0002_0000), // touches the change below at its end: mapped
            blk(0x10_0003_0000), // inside a change
            blk(0x10_0004_0000), // the change spans it
            blk(0x10_0005_0000), // starts where the change ends: mapped
            blk(0x11_0000_0000), // prot bits outside the five: mapped, as a boot did (not a refusal)
            blk(0x12_0000_0000), // reserved
            blk(0x12_1000_0000), // the host's own reservation
            blk(0x14_0000_0000), // under no record
            blk(0x13_0000_0000), // mapped
            blk(0x13_0001_0000), // half over the record's end: a gap
        ];
        let chg = [(5, 0x10_0003_0000, 0x10_0003_4000), (6, 0x10_0003_8000, 0x10_0005_0000)];
        let p = plan_of(&list, &recs, true, &chg);
        let name = |a: u64| p.refusal_at(a);
        assert_eq!(name(0x10_0000_0000), None);
        assert_eq!(name(0x10_0001_0000), None);
        assert_eq!(name(0x10_0002_0000), None);
        assert_eq!(name(0x10_0003_0000), Some(REFUSE_CHANGED));
        assert_eq!(name(0x10_0004_0000), Some(REFUSE_CHANGED));
        assert_eq!(name(0x10_0005_0000), None, "a change that ends where the block starts does not overlap it");
        assert_eq!(name(0x11_0000_0000), None, "extra protection bits are not a refusal");
        assert_eq!(name(0x12_0000_0000), Some(REFUSE_RESERVED));
        assert_eq!(name(0x12_1000_0000), Some(REFUSE_RESERVED));
        assert_eq!(name(0x14_0000_0000), Some(REFUSE_UNMAPPED));
        assert_eq!(name(0x13_0000_0000), None);
        assert_eq!(name(0x13_0001_0000), Some(REFUSE_GAP));
        assert_eq!(p.refused.len(), 6);
        let blocks: Vec<u64> = p.blocks.iter().map(|b| b.addr).collect();
        assert_eq!(blocks, vec![0x10_0000_0000, 0x10_0001_0000, 0x10_0002_0000, 0x10_0005_0000, 0x11_0000_0000, 0x13_0000_0000]);
        // Calls: the first three blocks run together, the fifth alone; nothing over a refused block.
        assert_eq!(p.calls.iter().map(|c| (c.start, c.size)).collect::<Vec<_>>(), vec![(0x10_0000_0000, 3 * B), (0x10_0005_0000, B), (0x11_0000_0000, B), (0x13_0000_0000, B)]);
        assert_eq!(p.calls[2].prot, RW | GPU | 0xC0, "the word goes to the call whole");
        assert_eq!(p.extra_prot, ExtraProt { records: 1, blocks: 1, values: vec![0xC0] });
        let counts = p.refusal_counts();
        let want: std::collections::BTreeMap<&str, usize> = [(REFUSE_CHANGED, 2), (REFUSE_UNMAPPED, 1), (REFUSE_GAP, 1), (REFUSE_RESERVED, 2)].into_iter().collect();
        assert_eq!(counts.into_iter().collect::<std::collections::BTreeMap<_, _>>(), want);
        // changes_known = 0: every block, none mapped.
        let q = plan_of(&list, &recs, false, &[]);
        assert!(q.calls.is_empty() && q.blocks.is_empty());
        assert_eq!(q.refusal_counts(), vec![(REFUSE_CHANGES_UNKNOWN, list.len())]);
        assert_eq!(q.extra_prot, ExtraProt::default(), "a refused block is not counted");
        // A block with a short length ends at its own length: it is under the record, the full-size one would not be.
        let short = ListedBlock { len: Ok(0x8000), ..blk(0x13_0001_0000) };
        let r = plan_of(&[short], &recs, true, &[]);
        assert_eq!((r.calls.len(), r.refused.len()), (1, 0));
        assert_eq!((r.calls[0].start, r.calls[0].size), (0x13_0001_0000, 0x8000));
    }

    /// A block over records of different class (module segments of different protection meeting inside one block) is mapped by its
    /// records, one call each; a block over two records of one class that differ in type maps both with their own type.
    #[test]
    fn a_block_over_records_of_different_class_maps_both() {
        let a = rec(0x8_0026_0000, 0x1_C000, VmaKind::Module, PROT_CPU_READ | PROT_CPU_EXEC);
        let b = rec(a.end(), 0x1_4000, VmaKind::Module, PROT_CPU_READ);
        let c = MapRec { mtype: 5, ..rec(0x8_0030_0000, 0x1_8000, VmaKind::Flexible, RW) };
        let d = MapRec { mtype: 6, ..rec(c.end(), 0x1_8000, VmaKind::Flexible, RW) };
        let recs = vec![a, b, c, d];
        let list = vec![blk(0x8_0027_0000), blk(0x8_0028_0000), blk(0x8_0031_0000)];
        let cls = cls_of(&list, &recs);
        assert_eq!(cls[0], CLS_MIXED, "the first block holds the end of `a` and the start of `b`");
        assert_eq!(cls[1], class_byte(VmaKind::Module.code(), PROT_CPU_READ));
        assert_eq!(cls[2], class_byte(VmaKind::Flexible.code(), RW), "the memory type is not in the class byte");
        let p = plan_from_table(&list, &cls, &recs, true, &[], &[]).unwrap();
        assert!(p.refused.is_empty(), "{:?}", p.refused);
        let calls: Vec<(u64, u64, VmaKind, u32, i32)> = p.calls.iter().map(|c| (c.start, c.size, c.kind, c.prot, c.mtype)).collect();
        assert_eq!(
            calls,
            vec![
                (0x8_0027_0000, 0xC000, VmaKind::Module, PROT_CPU_READ | PROT_CPU_EXEC, 0),
                (0x8_0027_C000, 0x1_4000, VmaKind::Module, PROT_CPU_READ, 0),
                (0x8_0031_0000, 0x8000, VmaKind::Flexible, RW, 5),
                (0x8_0031_8000, 0x8000, VmaKind::Flexible, RW, 6),
            ],
            "{calls:x?}"
        );
        assert_eq!(p.blocks.len(), 3);
    }

    /// A class byte that is not what the table gives, a count that differs, a block listed twice and a kind no record can have are
    /// errors, not refusals.
    #[test]
    fn a_save_that_contradicts_itself_is_an_error() {
        let recs = vec![rec(0x10_0000_0000, 0x4_0000, VmaKind::Flexible, RW)];
        let list = vec![blk(0x10_0000_0000)];
        let good = cls_of(&list, &recs);
        assert!(plan_from_table(&list, &good, &recs, true, &[], &[]).is_ok());
        assert!(plan_from_table(&list, &[CLS_UNMAPPED], &recs, true, &[], &[]).unwrap_err().contains("class byte"));
        assert!(plan_from_table(&list, &[CLS_MIXED], &recs, true, &[], &[]).unwrap_err().contains("class byte"));
        assert!(plan_from_table(&list, &[good[0] ^ 1], &recs, true, &[], &[]).is_err());
        assert!(plan_from_table(&list, &[], &recs, true, &[], &[]).unwrap_err().contains("class bytes"));
        let twice = vec![blk(0x10_0000_0000), blk(0x10_0000_0000)];
        assert!(plan_from_table(&twice, &cls_of(&twice, &recs), &recs, true, &[], &[]).is_err());
        let bad = vec![MapRec { kind: 9, ..recs[0] }];
        assert!(plan_from_table(&list, &[0x20], &bad, true, &[], &[]).unwrap_err().contains("unknown kind"));
        // A block the save cannot size is refused by the save's own name, and the rest still maps.
        let lost = ListedBlock { len: Err("block_missing"), ..blk(0x10_0001_0000) };
        let both = vec![blk(0x10_0000_0000), lost];
        let cls = vec![good[0], 0];
        let p = plan_from_table(&both, &cls, &recs, true, &[], &[]).unwrap();
        assert_eq!((p.calls.len(), p.refusal_at(0x10_0001_0000)), (1, Some("block_missing")));
    }

    /// A record whose protection word has bits outside the five maps verbatim and is counted in one note line, never refused: every
    /// extra bit alone (bit 3, 0x40, 0x80, 0x100, the top bit), the title's Direct word 0xf3, the whole word; a record under two blocks
    /// counts once, two records that differ only in the extra bits map by their own word, a Direct piece moves its physical address on;
    /// and a table with only known bits changes nothing (no count, no note line, the same calls).
    #[test]
    fn extra_protection_bits_map_verbatim_and_are_counted_not_refused() {
        let words = [RW | 0x8, RW | 0x40, RW | 0x80, RW | 0x100, RW | 0x8000_0000, RW | GPU | 0xC0, 0xFFFF_FFFF, 0xC0, 0x8];
        let mut recs: Vec<MapRec> = words.iter().enumerate().map(|(i, &w)| rec(0x50_0000_0000 + i as u64 * 0x10_0000, B, VmaKind::Module, w)).collect();
        // One Direct record under two blocks (one record, two blocks, the second piece's physical address moved on).
        recs.push(MapRec { phys: 0x2000_0000, mtype: 3, ..rec(0x60_0000_0000, 2 * B, VmaKind::Direct, RW | GPU | 0xC0) });
        // Two records of one class in one block that differ only in the extra bits (the class byte does not hold them).
        recs.push(rec(0x70_0000_0000, B / 2, VmaKind::Flexible, RW | 0x40));
        recs.push(rec(0x70_0000_0000 + B / 2, B / 2, VmaKind::Flexible, RW | 0x80));
        recs.sort_by_key(|r| r.start);
        let mut list: Vec<ListedBlock> = words.iter().enumerate().map(|(i, _)| blk(0x50_0000_0000 + i as u64 * 0x10_0000)).collect();
        list.extend([blk(0x60_0000_0000), blk(0x60_0000_0000 + B), blk(0x70_0000_0000)]);
        let p = plan_of(&list, &recs, true, &[]);
        assert!(p.refused.is_empty(), "{:?}", p.refused);
        assert_eq!(p.blocks.len(), list.len());
        for (i, &w) in words.iter().enumerate() {
            let c = p.calls.iter().find(|c| c.start == 0x50_0000_0000 + i as u64 * 0x10_0000).unwrap();
            assert_eq!((c.kind, c.prot, c.size), (VmaKind::Module, w, B), "word {w:#x} goes to the call as it is");
        }
        let d = p.calls.iter().find(|c| c.start == 0x60_0000_0000).unwrap();
        assert_eq!((d.size, d.prot, d.phys, d.mtype), (2 * B, RW | GPU | 0xC0, 0x2000_0000, 3), "two blocks of one record are one call");
        let halves: Vec<(u64, u64, u32)> = p.calls.iter().filter(|c| c.start >= 0x70_0000_0000).map(|c| (c.start, c.size, c.prot)).collect();
        assert_eq!(halves, vec![(0x70_0000_0000, B / 2, RW | 0x40), (0x70_0000_0000 + B / 2, B / 2, RW | 0x80)]);
        // Records: 9 words + the Direct one + 2 halves = 12; blocks: 9 + 2 + 1 = 12.
        assert_eq!(p.extra_prot.records, 12);
        assert_eq!(p.extra_prot.blocks, 12);
        let mut want: Vec<u32> = vec![0x8, 0x40, 0x80, 0x100, 0x8000_0000, 0xC0, 0xFFFF_FFC8];
        want.sort_unstable();
        assert_eq!(p.extra_prot.values, want);
        assert_eq!(p.extra_prot.note_line().unwrap(), "lr_map_prot_extra_bits: records=12 blocks=12 extra_bits=[0x8,0x40,0x80,0xc0,0x100,0x80000000,0xffffffc8]");
        // The same table with the extra bits taken off: the same calls but for the word, no count and no note line.
        let known: Vec<MapRec> = recs.iter().map(|r| MapRec { prot: r.prot & crate::mem::PROT_KNOWN, flags: 0, ..*r }).collect();
        let q = plan_of(&list, &known, true, &[]);
        assert_eq!(q.extra_prot, ExtraProt::default());
        assert_eq!(q.extra_prot.note_line(), None);
        assert_eq!(q.calls.len(), p.calls.len());
        assert!(q.calls.iter().all(|c| c.prot & !crate::mem::PROT_KNOWN == 0));
        // The other refusals still apply to a record with extra bits, and such a block is not counted.
        let res = rec(0x80_0000_0000, B, VmaKind::Reserved, 0x40);
        let chg_rec = rec(0x81_0000_0000, B, VmaKind::Flexible, RW | 0x80);
        let ok_rec = rec(0x82_0000_0000, B, VmaKind::Flexible, RW | 0x80);
        let recs2 = vec![res, chg_rec, ok_rec];
        let list2 = vec![blk(0x80_0000_0000), blk(0x81_0000_0000), blk(0x82_0000_0000), blk(0x83_0000_0000)];
        let r = plan_of(&list2, &recs2, true, &[(1, 0x81_0000_0000, 0x81_0000_1000)]);
        assert_eq!((r.refusal_at(0x80_0000_0000), r.refusal_at(0x81_0000_0000), r.refusal_at(0x82_0000_0000), r.refusal_at(0x83_0000_0000)), (Some(REFUSE_RESERVED), Some(REFUSE_CHANGED), None, Some(REFUSE_UNMAPPED)));
        assert_eq!(r.extra_prot, ExtraProt { records: 1, blocks: 1, values: vec![0x80] });
        assert_eq!(r.extra_prot.note_line().unwrap(), "lr_map_prot_extra_bits: records=1 blocks=1 extra_bits=[0x80]");
    }

    /// One test save on disk: blocks, and optionally a map table with class bytes, apertures and changes.
    fn save_on_disk(tag: &str, blocks: &[(u64, usize)], extra: Option<(&[MapRec], &str)>) -> (Arc<Save>, std::path::PathBuf) {
        let dir = temp_dir(tag);
        let frame = TestFrame { flip: 7, display: display(), trace: Vec::new(), blocks: blocks.iter().map(|&(a, n)| (a, vec![(a >> 16) as u8 | 1; n])).collect() };
        write(&dir, "title", &[frame], Deflate::Zlib);
        if let Some((recs, lines)) = extra {
            sf::write_maps(&dir, 0, recs).unwrap();
            let blocks: Vec<(u64, u32)> = blocks.iter().map(|&(a, n)| (a, n as u32)).collect();
            sf::write_cls(&dir, 0, &crate::gpu::native_frame::save::class_bytes(&blocks, recs)).unwrap();
            let meta = dir.join("meta.txt");
            let mut text = std::fs::read_to_string(&meta).unwrap();
            text.push_str(&format!("frame.0.maps=maps-0.bin records={} gen=3..3 changes_known=1 cls=cls-0.bin\n{lines}", recs.len()));
            std::fs::write(&meta, text).unwrap();
        }
        (Arc::new(Save::open(&dir).expect("the test save opens")), dir)
    }

    /// A save written with a map table plans from it, end to end (files, meta lines, host); a save without one maps as the replay
    /// did: one Flexible, protection 3, physical 0, type 0 mapping per run of adjacent blocks, a short block ending its run, no
    /// aperture set; and the two differ only in what they say.
    #[test]
    fn a_save_with_a_table_plans_from_it_and_one_without_maps_as_before() {
        let blocks: Vec<(u64, usize)> = vec![(0x20_0000_0000, 65536), (0x20_0001_0000, 65536), (0x20_0002_0000, 4096), (0x20_0003_0000, 65536), (0x20_0010_0000, 65536)];
        // No table.
        let (old, dir) = save_on_disk("lrrmap-old", &blocks, None);
        let p = plan(&old, 0).unwrap();
        assert!(!p.from_table && p.prt.is_none() && p.refused.is_empty());
        let calls: Vec<(u64, u64)> = p.calls.iter().map(|c| (c.start, c.size)).collect();
        assert_eq!(calls, vec![(0x20_0000_0000, 0x2_1000), (0x20_0003_0000, 0x1_0000), (0x20_0010_0000, 0x1_0000)]);
        assert!(p.calls.iter().all(|c| (c.kind, c.prot, c.phys, c.mtype, c.name) == (VmaKind::Flexible, 3, 0, 0, LEGACY_NAME)));
        assert_eq!(p.blocks.len(), 5);
        let touched = std::cell::Cell::new(false);
        assert!(p.apply(|_| touched.set(true), |_| Ok(())).is_empty());
        assert!(!touched.get(), "an old save sets no aperture");
        let host = ReplayHost::over(Arc::new(crate::gpu::native_frame::effects::SparseHost::new()), old.clone(), 0).unwrap();
        assert_eq!(host.map_plan().unwrap().calls, p.calls);
        drop((host, old));
        let _ = std::fs::remove_dir_all(&dir);
        // With a table.
        let recs = vec![
            MapRec { phys: 0x8000_0000, mtype: 1, ..rec(0x20_0000_0000, 0x4_0000, VmaKind::Direct, RW | GPU) },
            rec(0x20_0010_0000, 0x1_0000, VmaKind::Module, PROT_CPU_READ | PROT_CPU_EXEC),
        ];
        let lines = "prt.0.0=0 1000000000 ec00000000\nprt.0.1=2 4000 8000\n";
        let (new, dir) = save_on_disk("lrrmap-new", &blocks, Some((&recs, lines)));
        let p = plan(&new, 0).unwrap();
        assert!(p.from_table && p.refused.is_empty());
        assert_eq!(p.prt, Some([(0x10_0000_0000, 0xec_0000_0000), (0, 0), (0x4000, 0x8000)]));
        let calls: Vec<(u64, u64, VmaKind, u32, u64, i32)> = p.calls.iter().map(|c| (c.start, c.size, c.kind, c.prot, c.phys, c.mtype)).collect();
        assert_eq!(
            calls,
            vec![
                (0x20_0000_0000, 0x2_1000, VmaKind::Direct, RW | GPU, 0x8000_0000, 1),
                (0x20_0003_0000, 0x1_0000, VmaKind::Direct, RW | GPU, 0x8003_0000, 1),
                (0x20_0010_0000, 0x1_0000, VmaKind::Module, PROT_CPU_READ | PROT_CPU_EXEC, 0, 0),
            ],
            "the short block's extent ends where the block ends"
        );
        // A mapchg line refuses the block it overlaps, by name, through the meta.
        drop((p, new));
        let _ = std::fs::remove_dir_all(&dir);
        let (new, dir) = save_on_disk("lrrmap-chg", &blocks, Some((&recs, "mapchg.0.0=3 2000010000 2000011000\n")));
        let p = plan(&new, 0).unwrap();
        assert_eq!(p.refusal_at(0x20_0001_0000), Some(REFUSE_CHANGED));
        assert_eq!(p.refused.len(), 1);
        assert_eq!(p.prt, Some([(0, 0); 3]), "a table with no aperture line sets none: all zero");
        // A cls file whose byte count differs from the block list is the save's own error.
        std::fs::write(dir.join("cls-0.bin"), [0x20u8]).unwrap();
        let broken = Save::open(&dir).unwrap();
        assert!(plan(&broken, 0).is_err());
        drop((p, new, broken));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The title save's frame 0 plans from its own table (an ignored test: the save is read from `DS_LRRMAP_SAVE`, a count only).
    #[test]
    #[ignore]
    fn the_title_save_frame_zero_counts() {
        let Ok(dir) = std::env::var("DS_LRRMAP_SAVE") else {
            eprintln!("DS_LRRMAP_SAVE is not set: nothing counted");
            return;
        };
        let save = Save::open(std::path::Path::new(&dir)).unwrap();
        for frame in 0..save.meta.frames {
            let t = std::time::Instant::now();
            let p = plan(&save, frame).unwrap();
            eprintln!(
                "lrrmap frame {frame}: {} blocks mapped in {} calls ({} bytes), refused {:?}, prt {:x?}, plan took {:?}",
                p.blocks.len(),
                p.calls.len(),
                p.calls.iter().map(|c| c.size).sum::<u64>(),
                p.refusal_counts(),
                p.prt,
                t.elapsed()
            );
            eprintln!("lrrmap frame {frame}: {}", p.extra_prot.note_line().unwrap_or_else(|| format!("{NOTE_EXTRA_PROT}: none")));
        }
    }
}
