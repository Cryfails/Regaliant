//! Guest words as a native lane reads them (the compute consumer's dispatches and the draw lane's stage decode):
//! through the walk's arena, never the process's memory. A word a skipped command may have written, one a dispatch
//! wrote that the CPU view has not been given, or one the save does not prove is not read: it is a named refusal.

use super::compute::{GuestRange, Verdict, decisive_table_visit, refusal};
use super::resolve::{Chain, Op, Src};
use super::issue::arena::RangeSet;
use super::issue::allwhy::what_if::{Outcome, wifrange::{RangeRule as R, Watch, seal_range}};
use super::issue::seam::{Arena, BookRef, BufRef, Recorder, hole};
use crate::gpu::desc::Vsharp;
use rdna::analysis::{Prov, Ptr};
use rdna::seal::{Evaluation, EvaluationPolicy};

/// RDNA2 ISA §7.2.1 uses the V# base, stride, and record count for scalar buffer loads. Table 37
/// defines Num_records in units of stride, or bytes at stride zero. Scalar loads ignore the low two
/// address bits and do not support a swizzled layout. This is the resource's declared span.
pub(super) fn scalar_vsharp_range(v: &Vsharp) -> Result<GuestRange, Why> {
    scalar_vsharp_range_with(v, ())
}

pub(super) fn scalar_vsharp_range_with<W: Watch>(v: &Vsharp, watch: W) -> Result<GuestRange, Why> {
    scalar_vsharp_range_deciding(v, watch, |_| {})
}

pub(super) fn scalar_vsharp_range_deciding<W: Watch>(v: &Vsharp, watch: W, on_linearity: impl FnOnce(bool)) -> Result<GuestRange, Why> {
    super::issue::allwhy::what_if::wifrange::evaluate_range!(
        watch, "guest.rs::scalar_vsharp_range", "descriptor.vsharp.scalar_linear",
        "resolved scalar buffer layout controls", scalar_vsharp_range_evaluated, v, watch, on_linearity)
}

#[inline(always)]
fn decide_scalar_linearity<P: EvaluationPolicy>(v: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> bool {
    if super::ranges::descriptor_linear(v) {
        rdna::decide!(P, evaluation, "descriptor.vsharp.scalar_linear.linear", true)
    } else {
        rdna::decide!(P, evaluation, "descriptor.vsharp.scalar_linear.swizzled", false)
    }
}

#[inline(always)]
fn use_scalar_linearity<P: EvaluationPolicy>(linear: bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    rdna::consume_decision!(P, evaluation, "descriptor.vsharp.scalar_linear.use", linear)
}

#[inline(always)]
pub(super) fn scalar_vsharp_range_evaluated<W: Watch, P: EvaluationPolicy>(
    v: &Vsharp, watch: W, on_linearity: impl FnOnce(bool), evaluation: &mut Evaluation<'_, P>,
) -> Result<GuestRange, Why> {
    scalar_vsharp_range_with_linearity(v, watch, |v| {
        let result = decide_scalar_linearity(v, evaluation);
        use_scalar_linearity(result, evaluation)
    }, on_linearity)
}

#[inline(always)]
pub(super) fn scalar_vsharp_range_with_linearity<W: Watch>(
    v: &Vsharp, watch: W, linearity: impl FnOnce(&Vsharp) -> bool, on_linearity: impl FnOnce(bool),
) -> Result<GuestRange, Why> {
    if W::ENABLED {
        super::fmtbuf::observe_vsharp_fields(Some(v.raw[3]), watch);
    }
    // (A scalar memory read does not read TYPE, FORMAT or the unlisted bits: ISA 7.2.1 "Buffer constant fields used: base_address, stride,
    // num_records. Other fields are ignored", so the fields are recorded for the census and decide nothing; covdesc2v2, COVDESC-0045.)
    let _fields_are_inert = super::fmtbuf::v_sharp_fields_watched(v, watch);
    // A scalar memory read of a V# whose SWIZZLE_ENABLE or ADD_TID is set is a linear read, whatever the layout bits say: RDNA2 ISA 7.2.1,
    // "Buffer constant fields used: base_address, stride, num_records. Other fields are ignored. Scalar memory read does not support
    // swizzled buffers. Stride is used only for memory address bounds checking, not for computing the address to access." (the layout
    // is a vector-memory property, `scalar_reads_of_a_swizzled_v_sharp_are_linear`). The layout test is still made (the census
    // counts the swizzled ones) but decides nothing.
    let _layout_is_linear = linearity(v);
    on_linearity(true);
    super::ranges::checked_scalar_span(v, watch)
        .ok_or_else(|| Why::at(refusal::IMAGE_TABLE_EXTENT, v.base & !3))
}

/// What a scalar-read V# declares (RDNA2 ISA 7.2.1 and Table 37): NUM_RECORDS in units of STRIDE, bytes at stride 0, from BASE_ADDRESS with its two low
/// bits ignored. The product is the declared bound that the hardware checks every access against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScalarSpan {
    /// NUM_RECORDS x max(1, STRIDE) bytes from the base, all inside the 48-bit guest address space: the resource's own extent.
    Bounded(GuestRange),
    /// The product runs past the end of the 48-bit guest address space (the base is below 2^48 by construction, so an all ones NUM_RECORDS
    /// with a large STRIDE at a high base does it). Every byte from `base` to the end of the space is in range by the descriptor, so the
    /// descriptor itself gives no extent a table can be sized by: the bytes a reader actually reaches are the only bound
    /// ([`ScalarSpan::within_reach`]). `base` is the V# base with its two low bits cleared.
    Unbounded { base: u64 },
}

impl ScalarSpan {
    /// The range a reader that reaches `reach` bytes from the base may use. Bounded: the declared span as it is (the caller checks its own
    /// reach against it, as it always did). Unbounded: `[base, base + reach)`, the bytes the shader's analysed index reach (a table) or
    /// its pointer slot (a scalar load at a known offset) touches. That range is inside the declared span, because the declared span covers
    /// the rest of the space. Refused only when the reach itself runs past the end of the 48-bit space: no memory exists there (the amdgpu
    /// GMC's 48-bit GPU virtual address; the GPU takes a page fault) so there is no result to reproduce.
    /// Cost: one compare, no allocation.
    pub(super) fn within_reach(self, reach: u64) -> Result<GuestRange, Why> {
        match self {
            ScalarSpan::Bounded(range) => Ok(range),
            ScalarSpan::Unbounded { base } => super::ranges::guest_range(base, reach)
                .map_err(|_| Why::at(refusal::IMAGE_TABLE_EXTENT, base)),
        }
    }
}

/// How many unbounded scalar V# were named in the log this process (a cap, so a frame full of them cannot flood it).
static UNBOUNDED_SPANS_LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
const UNBOUNDED_SPANS_LOG_CAP: u32 = 8;

/// The span a scalar V# declares, [`scalar_vsharp_range_with`]'s answer with its one refusal (the product runs past the guest space) made
/// the `Unbounded` span instead of an error. The watch, the layout test and the field census are the same calls as there. The first few
/// unbounded ones are named in the log (their words), so a run says which V# values reach this.
pub(super) fn scalar_vsharp_span_with<W: Watch>(v: &Vsharp, watch: W) -> Result<ScalarSpan, Why> {
    match scalar_vsharp_range_with(v, watch) {
        Ok(range) => Ok(ScalarSpan::Bounded(range)),
        Err(why) if why.verdict == refusal::IMAGE_TABLE_EXTENT => {
            let seen = UNBOUNDED_SPANS_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if seen < UNBOUNDED_SPANS_LOG_CAP {
                crate::info!(
                    "NFRAME scalar vsharp unbounded base={:#x} stride={} num_records={:#x} (declared span passes the 48-bit space; bounded by the reader's reach)",
                    v.base & !3, v.stride, v.num_records);
            }
            Ok(ScalarSpan::Unbounded { base: v.base & !3 })
        }
        Err(why) => Err(why),
    }
}

/// Why a dispatch is skipped: the verdict's name, the hole's name, and the address the hole is about.
#[derive(Clone, Debug)]
pub(super) struct Why {
    pub(super) verdict: &'static str,
    pub(super) detail: Option<u32>,
    pub(super) hole: String,
    pub(super) addr: Option<u64>,
    /// The levels and layers of the image the reader read (`Hole::span`).
    pub(super) span: Option<super::issue::seam::Span>,
}

impl Why {
    pub(super) fn new(name: &'static str) -> Why {
        Why { verdict: name, detail: None, hole: name.to_string(), addr: None, span: None }
    }

    pub(super) fn at(name: &'static str, addr: u64) -> Why {
        Why { addr: Some(addr), ..Why::new(name) }
    }

    pub(super) fn named(verdict: &'static str, hole: impl Into<String>, addr: u64) -> Why {
        Why { verdict, detail: None, hole: hole.into(), addr: Some(addr), span: None }
    }

    pub(super) fn verdict(&self) -> Verdict {
        match self.detail {
            Some(d) => Verdict::SkipDetail(self.verdict, d),
            None => Verdict::Skip(self.verdict),
        }
    }
}

/// Canonical pointers taken at their low 48 bits since the last [`take_pointer_canonical_high`] (the census row `pointer_canonical_high`).
/// Only the canonical branch of [`pointer_address`] writes it, one relaxed add; every other pointer touches nothing.
static POINTER_CANONICAL_HIGH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The census row `pointer_canonical_high`: how many guest pointers were taken at their low 48 bits since the last call, and clears it
/// (the replay tool prints it per frame; the game never calls this). It holds the host walk's own and, added at the frame's close
/// ([`add_pointer_canonical_high`]), the resolver kernel's.
pub(super) fn take_pointer_canonical_high() -> u64 {
    POINTER_CANONICAL_HIGH.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Adds the canonical pointers the resolver kernel took at their low 48 bits on the device (its USE entries `USE_POINTER_CANONICAL`, read from
/// the ring after the frame's fence: a replay or test build) to the census row `pointer_canonical_high`. One add for a frame.
pub(super) fn add_pointer_canonical_high(n: u64) {
    POINTER_CANONICAL_HIGH.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// A pointer's value as an address to read or fetch through, by its bits 63:48 (`h`):
/// - `h` = 0: the address is the value (bits 47:0; a V# base and the 48-bit PC are this form: RDNA 2 ISA 8.1.8 Table 37, 3.12).
/// - `h` = 0xFFFF with bit 47 set: the canonical, sign-extended form of a 48-bit GPU virtual address. The Linux amdgpu GMC defines the
///   GPU virtual address as 48 bits sign-extended from bit 47 (the VA hole between 0x0000_8000_0000_0000 and 0xFFFF_8000_0000_0000
///   is no address), so the address is bits 47:0. Counted as `pointer_canonical_high`. The PS5's own handling of an address with these
///   bits is not documented; this is the best evidence answer (owner G391), general to every value of the field, never keyed to a save.
/// - any other `h` (a V#'s stride and swizzle fields read as a pointer lie there, V# word 1 bits 31:16; 0xFFFF with bit 47 clear is no
///   sign extension of anything): the named refusal [`refusal::POINTER_HIGH_BITS`] (the value is its detail), never a read at a masked
///   or an out of range address.
///
/// The rule itself is `rdna::kernels::pointer_decode`, the one the resolver kernel's chain applies to each pointer it reads on the device
/// (`desc_resolve`, after each `Op::Deref64`), so a pointer read by the host walk and one read by the device take one address.
///
/// See [`Guest::ptr_addr`]. Cost: one shift and compare per pointer read, at the walk; the canonical form adds one relaxed counter add.
pub(super) fn pointer_address(value: u64) -> Result<u64, Why> {
    let (addr, canonical) = pointer_form(value)?;
    if canonical {
        POINTER_CANONICAL_HIGH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(addr)
}

/// [`pointer_address`] without the census: the address, and whether the value was the canonical high form (bits 63:48 set, taken at its low 48).
pub(super) fn pointer_form(value: u64) -> Result<(u64, bool), Why> {
    pointer_form_evaluated(value, &mut Evaluation::off())
}

#[inline(always)]
fn decide_pointer_form<P: EvaluationPolicy>(value: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(u64, bool), Why> {
    match rdna::kernels::pointer_decode(value) {
        Some((address, true)) => rdna::decide!(P, evaluation, "guest.pointer.address_form.sign_extended", Ok((address, true))),
        Some((address, false)) => rdna::decide!(P, evaluation, "guest.pointer.address_form.unsigned", Ok((address, false))),
        None => rdna::decide!(P, evaluation, "guest.pointer.address_form.reserved", Err(Why::at(refusal::POINTER_HIGH_BITS, value))),
    }
}

#[inline(always)]
pub(super) fn pointer_form_evaluated<P: EvaluationPolicy>(value: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(u64, bool), Why> {
    let form = decide_pointer_form(value, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.pointer.address_form.use", form)
}

pub(super) fn pointer_upper_outcome(high: Option<u32>) -> Outcome {
    use rdna::kernels::{POINTER_ADDR_BITS, POINTER_CANONICAL_HIGH};
    // Only the high dword can supply bits 63:47. The strict decoder's two
    // accepted forms therefore give two inclusive intervals over the high word.
    high.map_or(Outcome::U32EdgeWindows {
        low_end: (1 << (POINTER_ADDR_BITS - 32)) - 1,
        high_start: ((POINTER_CANONICAL_HIGH << 1 | 1) << (POINTER_ADDR_BITS - 33)) as u32,
    }, |word| Outcome::Exact(pointer_form(u64::from(word) << 32).is_ok()))
}

/// Guest words as the walk may use them: proven by the save, and not written by a skipped command. A word a shader of
/// the frame wrote is the device's, not the CPU's: `word` refuses it by name and reads nothing, and a descriptor or scalar
/// load that stands on one is followed on the device (`chain`, `resolve.rs`).
pub(super) type Guest<'a> = GuestReader<'a, false>;

pub(super) struct GuestReader<'a, const OBSERVE: bool, W: Watch = ()> {
    pub(super) arena: &'a dyn Arena,
    /// What dispatches wrote this frame (the CPU view has not been given it).
    pub(super) stale: &'a RangeSet,
    /// What the walk skipped: a word a skipped command may have written is not the save's.
    pub(super) unrun: Option<BookRef<'a>>,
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
    /// shader of the frame wrote is still not read (`desc_gpu_written_load`): the device resolves it.
    pub(super) lax: Option<&'a std::cell::RefCell<Vec<(u64, &'static str)>>>,
    pub(super) watch: W,
}

/// A 32-bit value as the CPU knows it, or the chain of pointers the device follows to it from the first word a shader wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Val {
    Known(u32),
    Gpu(Chain),
}

/// A 64-bit address as the CPU knows it, or the chain the device follows to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Addr {
    Known(u64),
    Gpu(Chain),
}

impl Val {
    /// The resolver's word of a value.
    pub(super) fn src(&self) -> Src {
        match self {
            Val::Known(v) => Src::Known(*v),
            Val::Gpu(c) => Src::Chain(c.clone()),
        }
    }
}

/// How many copies deep a forwarded word is followed (a descriptor copied into a table that is copied again).
const FORWARD_DEPTH: u8 = 4;

/// The save hole kind whose pages the save holds versions of (`cpuv-<i>.bin`).
const REWROTE_KIND: &str = "cpu_rewrote_between_reads";

/// The word of the version of its page that submission `sub` sees, for the word `r` (4 bytes) whose first save hole is
/// named `kind`: Some when the hole is `cpu_rewrote_between_reads` alone (no other hole names the word) and the save holds a
/// version of the page for `sub`. None: the word stays a named hole. The one test `Guest::word` and the run-all
/// check of a stage's reads (`unversioned_save_hole`) share.
pub(super) fn rewrote_version(arena: &dyn Arena, sub: Option<u32>, r: GuestRange, kind: &str) -> Option<u32> {
    if kind == REWROTE_KIND && arena.save_hole_besides(r, REWROTE_KIND).is_none() {
        sub.and_then(|s| arena.cpu_word(s, r.base))
    } else {
        None
    }
}

/// The name of the first save hole of `range` that the save does not settle for submission `sub`: a word whose hole is
/// `cpu_rewrote_between_reads` alone and for which the save holds the version this submission sees is read as that
/// version (`Guest::word` reads it so, strict or not) and is no hole. None: the range crosses no hole, or only such words.
/// Cost: one lookup for the range; word by word only for a range that crosses a hole.
pub(super) fn unversioned_save_hole<'a>(arena: &'a dyn Arena, sub: Option<u32>, range: GuestRange) -> Option<&'a str> {
    let first = arena.save_hole(range)?;
    let end = range.base.saturating_add(range.len);
    let mut at = range.base;
    while at < end {
        let w = GuestRange { base: at, len: 4 };
        if let Some(kind) = arena.save_hole(w) {
            if rewrote_version(arena, sub, w, kind).is_none() {
                return Some(kind);
            }
        }
        at = at.saturating_add(4);
    }
    // A range of no length names the hole it sits in as before.
    if range.len == 0 { Some(first) } else { None }
}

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

#[inline(always)]
fn check_pointer_alignment<P: EvaluationPolicy>(off: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    if off & 3 == 0 {
        rdna::decide!(P, evaluation, "guest.pointer.slot_aligned.aligned", true)
    } else {
        rdna::decide!(P, evaluation, "guest.pointer.slot_aligned.misaligned", false)
    }
}

#[inline(always)]
fn check_pointer_slot<P: EvaluationPolicy>(at: u64, off: u32, len: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u64, Why> {
    if !check_pointer_alignment(off, evaluation) {
        return Err(Why::at(refusal::IMAGE_TABLE_EXTENT, at));
    }
    if u64::from(off) + 8 <= len {
        rdna::decide!(P, evaluation, "guest.pointer.slot_fits.within_span", Ok(at))
    } else {
        rdna::decide!(P, evaluation, "guest.pointer.slot_fits.exceeds_span", Err(Why::at(refusal::IMAGE_TABLE_EXTENT, at)))
    }
}

#[inline(always)]
fn decide_writer_blocked<P: EvaluationPolicy>((book, blanket, deferred, range): (Option<BookRef<'_>>, bool, bool, GuestRange), evaluation: &mut Evaluation<'_, P>) -> bool {
    match !deferred && book.is_some_and(|book| if blanket { book.covers(range) } else { book.covers_known(range) }) {
        true => rdna::decide!(P, evaluation, "guest.word.writer.yes", true),
        false => rdna::decide!(P, evaluation, "guest.word.writer.no", false),
    }
}

#[inline(always)]
fn check_writer_blocked<P: EvaluationPolicy>(operand: (Option<BookRef<'_>>, bool, bool, GuestRange), evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_writer_blocked(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.word.writer.use", result)
}

#[inline(always)]
fn decide_ordered_word<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    match operand() {
        ok @ Ok(_) => rdna::decide!(P, evaluation, "guest.word.value.supplied", ok),
        err @ Err(_) => rdna::decide!(P, evaluation, "guest.word.value.unavailable", err),
    }
}

#[inline(always)]
fn check_ordered_word<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    let result = decide_ordered_word(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.word.value.use", result)
}

#[inline(always)]
fn decide_ordered_device<P: EvaluationPolicy>(operand: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    match operand() {
        true => rdna::decide!(P, evaluation, "guest.word.device.yes", true),
        false => rdna::decide!(P, evaluation, "guest.word.device.no", false),
    }
}

#[inline(always)]
fn check_ordered_device<P: EvaluationPolicy>(operand: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_ordered_device(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.word.device.use", result)
}

#[inline(always)]
fn decide_forward_depth<P: EvaluationPolicy>(operand: u8, evaluation: &mut Evaluation<'_, P>) -> bool {
    match operand < FORWARD_DEPTH {
        true => rdna::decide!(P, evaluation, "guest.word.forward_depth.yes", true),
        false => rdna::decide!(P, evaluation, "guest.word.forward_depth.no", false),
    }
}

#[inline(always)]
fn check_forward_depth<P: EvaluationPolicy>(operand: u8, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_forward_depth(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.word.forward_depth.use", result)
}

#[inline(always)]
fn decide_forward_source<P: EvaluationPolicy>(operand: (&dyn Arena, u64), evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    match operand.0.forward_source(operand.1) {
        some @ Some(_) => rdna::decide!(P, evaluation, "guest.word.forward_source.supplied", some),
        None => rdna::decide!(P, evaluation, "guest.word.forward_source.unavailable", None),
    }
}

#[inline(always)]
fn check_forward_source<P: EvaluationPolicy>(operand: (&dyn Arena, u64), evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    let result = decide_forward_source(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.word.forward_source.use", result)
}

#[inline(always)]
fn decide_save_route<'a, P: EvaluationPolicy>(operand: (&'a dyn Arena, GuestRange), evaluation: &mut Evaluation<'_, P>) -> Option<&'a str> {
    match operand.0.save_hole(operand.1) {
        hole @ Some(_) => rdna::decide!(P, evaluation, "guest.word.save_contents.yes", hole),
        None => rdna::decide!(P, evaluation, "guest.word.save_contents.no", None),
    }
}

#[inline(always)]
fn check_save_route<'a, P: EvaluationPolicy>(operand: (&'a dyn Arena, GuestRange), evaluation: &mut Evaluation<'_, P>) -> Option<&'a str> {
    let result = decide_save_route(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.word.save_contents.use", result)
}

#[inline(always)]
fn decide_save_version<P: EvaluationPolicy>(operand: (&dyn Arena, Option<u32>, GuestRange, &str), evaluation: &mut Evaluation<'_, P>) -> Option<u32> {
    match rewrote_version(operand.0, operand.1, operand.2, operand.3) {
        some @ Some(_) => rdna::decide!(P, evaluation, "guest.word.save_version.supplied", some),
        None => rdna::decide!(P, evaluation, "guest.word.save_version.unavailable", None),
    }
}

#[inline(always)]
fn check_save_version<P: EvaluationPolicy>(operand: (&dyn Arena, Option<u32>, GuestRange, &str), evaluation: &mut Evaluation<'_, P>) -> Option<u32> {
    let result = decide_save_version(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.word.save_version.use", result)
}

#[inline(always)]
fn decide_contents_proved<P: EvaluationPolicy>(operand: Option<u32>, evaluation: &mut Evaluation<'_, P>) -> bool {
    match operand.is_some() {
        true => rdna::decide!(P, evaluation, "guest.word.contents_proved.yes", true),
        false => rdna::decide!(P, evaluation, "guest.word.contents_proved.no", false),
    }
}

#[inline(always)]
fn check_contents_proved<P: EvaluationPolicy>(operand: Option<u32>, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_contents_proved(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.word.contents_proved.use", result)
}

#[inline(always)]
fn decide_arena_word<P: EvaluationPolicy>(operand: (&dyn Arena, GuestRange, &mut [u8; 4]), evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    match operand.0.read(operand.1, operand.2) {
        ok @ Ok(_) => rdna::decide!(P, evaluation, "guest.word.arena_read.supplied", ok),
        err @ Err(_) => rdna::decide!(P, evaluation, "guest.word.arena_read.unavailable", err),
    }
}

#[inline(always)]
fn check_arena_word<P: EvaluationPolicy>(operand: (&dyn Arena, GuestRange, &mut [u8; 4]), evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_arena_word(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.word.arena_read.use", result)
}

#[inline(always)]
fn decide_chain_device<P: EvaluationPolicy>(operand: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    match operand() {
        true => rdna::decide!(P, evaluation, "guest.pointer.device_chain.yes", true),
        false => rdna::decide!(P, evaluation, "guest.pointer.device_chain.no", false),
    }
}

#[inline(always)]
fn check_chain_device<P: EvaluationPolicy>(operand: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_chain_device(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.pointer.device_chain.use", result)
}

#[inline(always)]
fn decide_slot_device<P: EvaluationPolicy>(operand: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    match operand() {
        true => rdna::decide!(P, evaluation, "guest.pointer.device_slot.yes", true),
        false => rdna::decide!(P, evaluation, "guest.pointer.device_slot.no", false),
    }
}

#[inline(always)]
fn check_slot_device<P: EvaluationPolicy>(operand: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_slot_device(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.pointer.device_slot.use", result)
}

#[inline(always)]
fn decide_source_device<P: EvaluationPolicy>(operand: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    match operand() {
        true => rdna::decide!(P, evaluation, "guest.word.device_source.yes", true),
        false => rdna::decide!(P, evaluation, "guest.word.device_source.no", false),
    }
}

#[inline(always)]
fn check_source_device<P: EvaluationPolicy>(operand: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_source_device(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.word.device_source.use", result)
}

#[inline(always)]
fn decide_provenance_word<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    match operand() {
        ok @ Ok(_) => rdna::decide!(P, evaluation, "guest.provenance.word.supplied", ok),
        err @ Err(_) => rdna::decide!(P, evaluation, "guest.provenance.word.unavailable", err),
    }
}

#[inline(always)]
fn check_provenance_word<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    let result = decide_provenance_word(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.provenance.word.use", result)
}

#[inline(always)]
fn decide_provenance_address<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<Val, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<Val, Why> {
    match operand() {
        ok @ Ok(_) => rdna::decide!(P, evaluation, "guest.provenance.address.supplied", ok),
        err @ Err(_) => rdna::decide!(P, evaluation, "guest.provenance.address.unavailable", err),
    }
}

#[inline(always)]
fn check_provenance_address<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<Val, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<Val, Why> {
    let result = decide_provenance_address(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.provenance.address.use", result)
}

#[inline(always)]
fn decide_binding_word<P: EvaluationPolicy>(operand: Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    match operand {
        ok @ Ok(_) => rdna::decide!(P, evaluation, "guest.vsharp.binding_word.supplied", ok),
        err @ Err(_) => rdna::decide!(P, evaluation, "guest.vsharp.binding_word.unavailable", err),
    }
}

#[inline(always)]
fn check_binding_word<P: EvaluationPolicy>(operand: Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    let result = decide_binding_word(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.vsharp.binding_word.use", result)
}

#[inline(always)]
fn decide_scalar_word<P: EvaluationPolicy>(operand: Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    match operand {
        ok @ Ok(_) => rdna::decide!(P, evaluation, "guest.vsharp.scalar_word.supplied", ok),
        err @ Err(_) => rdna::decide!(P, evaluation, "guest.vsharp.scalar_word.unavailable", err),
    }
}

#[inline(always)]
fn check_scalar_word<P: EvaluationPolicy>(operand: Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    let result = decide_scalar_word(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.vsharp.scalar_word.use", result)
}

#[inline(always)]
fn decide_binding_clean<P: EvaluationPolicy>(operand: (Option<usize>, Option<&std::cell::RefCell<Vec<(u64, &'static str)>>>), evaluation: &mut Evaluation<'_, P>) -> bool {
    match operand.0 == operand.1.map(|log| log.borrow().len()) {
        true => rdna::decide!(P, evaluation, "guest.vsharp.no_substitution.yes", true),
        false => rdna::decide!(P, evaluation, "guest.vsharp.no_substitution.no", false),
    }
}

#[inline(always)]
fn check_binding_clean<P: EvaluationPolicy>(operand: (Option<usize>, Option<&std::cell::RefCell<Vec<(u64, &'static str)>>>), evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_binding_clean(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.vsharp.no_substitution.use", result)
}

#[inline(always)]
fn decide_pointer_low<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    match operand() {
        word @ Ok(_) => rdna::decide!(P, evaluation, "guest.pointer.low_word.supplied", word),
        why @ Err(_) => rdna::decide!(P, evaluation, "guest.pointer.low_word.unavailable", why),
    }
}

#[inline(always)]
fn check_pointer_low<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    let result = decide_pointer_low(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.pointer.low_word.use", result)
}

#[inline(always)]
fn decide_pointer_high<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    match operand() {
        word @ Ok(_) => rdna::decide!(P, evaluation, "guest.pointer.raw_high_word.supplied", word),
        why @ Err(_) => rdna::decide!(P, evaluation, "guest.pointer.raw_high_word.unavailable", why),
    }
}

#[inline(always)]
fn check_pointer_high<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    let result = decide_pointer_high(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.pointer.raw_high_word.use", result)
}

#[inline(always)]
fn decide_address_high<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    match operand() {
        word @ Ok(_) => rdna::decide!(P, evaluation, "guest.pointer.address_high_word.supplied", word),
        why @ Err(_) => rdna::decide!(P, evaluation, "guest.pointer.address_high_word.unavailable", why),
    }
}

#[inline(always)]
fn check_address_high<P: EvaluationPolicy>(operand: impl FnOnce() -> Result<u32, Why>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, Why> {
    let result = decide_address_high(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.pointer.address_high_word.use", result)
}

#[inline(always)]
fn decide_pair_form<'a, P: EvaluationPolicy>(
    words: &'a [Prov], evaluation: &mut Evaluation<'_, P>,
) -> Option<&'a [Prov; 2]> {
    match <&[Prov; 2]>::try_from(words) {
        Ok(pair) => rdna::decide!(P, evaluation, "guest.pointer.pair_form.pair", Some(pair)),
        Err(_) => rdna::decide!(P, evaluation, "guest.pointer.pair_form.other", None),
    }
}

#[inline(always)]
fn check_pair_form<'a, P: EvaluationPolicy>(
    words: &'a [Prov], evaluation: &mut Evaluation<'_, P>,
) -> Option<&'a [Prov; 2]> {
    let pair = decide_pair_form(words, evaluation);
    rdna::consume_decision!(P, evaluation, "guest.pointer.pair_form.use", pair)
}
impl<const OBSERVE: bool, W: Watch> GuestReader<'_, OBSERVE, W> {
    fn pointer(&self, value: u64) -> Result<u64, Why> {
        let result = if self.watch.seals_ranges() {
            super::issue::allwhy::what_if::wifrange::evaluate_range!(
                self.watch, "guest.rs::GuestReader::ptr_addr", "guest.pointer.address_form",
                "ordered raw pointer word pair", pointer_form_evaluated, value).map(|(addr, canonical)| {
                    if !OBSERVE && canonical { add_pointer_canonical_high(1); }
                    addr
                })
        } else if OBSERVE {
            pointer_form(value).map(|(address, _)| address)
        } else {
            pointer_address(value)
        };
        if W::ENABLED {
            self.watch.exact(R::PointerForm, result.is_ok(), Some(value));
            decisive_table_visit(self.watch, R::PointerForm, 0, "guest_pointer_address_decodes", result.is_ok(), Some(value));
        }
        result
    }

    #[inline(always)]
    pub(super) fn word_result(&self, rule: R, part: u8, result: &Result<u32, Why>) {
        if W::ENABLED {
            self.decisive_word(rule, part, result);
            match result {
                Ok(value) => self.watch.record(rule, part, Outcome::Exact(true), Some(u64::from(*value)), None),
                Err(why) => {
                    self.watch.record(rule, part, Outcome::Exact(false), why.addr, Some(why.verdict));
                    if matches!(why.verdict, refusal::DESC_GPU_WRITTEN_LOAD | refusal::UNRUN_WRITER_READ | refusal::DESC_NOT_PROVEN) {
                        self.watch.unknown_payload(rule, part, why.addr);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn decisive_word(&self, rule: R, part: u8, result: &Result<u32, Why>) {
        #[cfg(test)]
        {
            let branch = match rule {
                R::GuestWord => "ordered_guest_read_supplied_word",
                R::ProvWord => "word_provenance_supplied_value",
                R::VsharpWord => "descriptor_provenance_supplied_word",
                R::TableWord => "table_guest_read_supplied_word",
                R::ResourceWord => "dispatch_provenance_supplied_word",
                _ => return,
            };
            decisive_table_visit(self.watch, rule, part, branch, result.is_ok(), result.as_ref().ok().map(|&word| u64::from(word)));
        }
        #[cfg(not(test))]
        let _ = (rule, part, result);
    }

    /// Whether a shader of the frame wrote any byte of `[addr, addr + len)`: the CPU view does not hold what the device holds.
    /// A shader of the frame wrote it, and the CPU cannot say what: a range every written part of which is a proven copy of
    /// memory the walk holds (`Arena::forwarded`) is the CPU's.
    pub(super) fn gpu_written(&self, addr: u64, len: u64) -> bool {
        self.gpu_written_raw(addr, len) && !self.arena.forwarded(GuestRange { base: addr, len })
    }

    /// `DS_HEAP_PROBE` (research): whether a shader of the frame wrote the dword (`word_via` would not read it from the arena).
    pub(super) fn gpu_written_raw_probe(&self, addr: u64) -> bool {
        self.gpu_written_raw(addr, 4)
    }

    fn gpu_written_raw(&self, addr: u64, len: u64) -> bool {
        self.stale.overlaps(addr, addr.saturating_add(len)) || self.arena.gpu_written(GuestRange { base: addr, len })
    }

    /// Whether this reader belongs to a live call (G487: a live call carries a missing proof instead of refusing, and never invents a value).
    #[inline]
    pub(super) fn is_live(&self) -> bool {
        matches!(self.unrun, Some(BookRef::Live(..)))
    }

    /// Whether this reader may supply a stand-in word for a replay (`--run-all`): the lax log is given and the call is not live. A live
    /// reader's log only holds words a skipped writer covers, read as the arena holds them (the game's own bytes).
    #[inline]
    pub(super) fn stands_in(&self) -> bool {
        self.lax.is_some() && !self.is_live()
    }

    /// Whether a word read so far was a replay stand-in or a save-proof substitute: the log is not empty and the call is not live.
    /// (A live call's words are the game's own memory; each is counted as unproven by the dispatch, never trusted as a proof.)
    #[inline]
    pub(super) fn substituted(&self) -> bool {
        !self.is_live() && self.lax.is_some_and(|l| !l.borrow().is_empty())
    }

    /// How many words the log holds (0 without one): a proof that must not rest on a carried word compares it before and after its reads.
    #[inline]
    pub(super) fn carried_len(&self) -> usize {
        self.lax.map_or(0, |l| l.borrow().len())
    }

    /// A word a skipped command may have written is not the save's (and not a copy's destination, whose source it may have changed).
    fn unrun_check(&self, addr: u64) -> Result<(), Why> {
        let r = GuestRange { base: addr, len: 4 };
        let blocked = seal_range!(self.watch, "guest.word.writer", 0, (self.unrun, self.blanket, self.log.is_some(), r), check_writer_blocked);
        if W::ENABLED {
            self.watch.under_predicate("guest.rs::GuestReader::unrun_check", || {
                self.watch.writer(blocked, r, self.unrun, self.blanket);
                decisive_table_visit(self.watch, R::GuestWriter, 0, "ordered_read_has_no_unrun_writer", !blocked, Some(addr));
            });
        }
        if blocked {
            match self.lax {
                Some(l) => {
                    self.watch.substituted_operand();
                    l.borrow_mut().push((addr, refusal::UNRUN_WRITER_READ));
                },
                None => return Err(Why::at(refusal::UNRUN_WRITER_READ, addr)),
            }
        }
        Ok(())
    }

    pub(super) fn word(&self, addr: u64) -> Result<u32, Why> {
        self.watch.under_predicate("guest.rs::GuestReader::word", || {
            self.word_with_evidence(R::GuestWord, 0, || seal_range!(self.watch, "guest.word.value", 0, || self.word_via(addr, 0), check_ordered_word))
        })
    }

    /// Record the value the ordered reader actually supplies. A substituted
    /// replay word keeps its taint when a consumer records it under its own rule.
    #[inline]
    pub(super) fn word_with_evidence(
        &self, rule: R, part: u8, read: impl FnOnce() -> Result<u32, Why>,
    ) -> Result<u32, Why> {
        let before = self.word_taint_offset();
        let result = read();
        self.record_word_since(rule, part, &result, before);
        result
    }

    #[inline(always)]
    fn word_taint_offset(&self) -> Option<usize> {
        if W::ENABLED { self.lax.map(|log| log.borrow().len()) } else { None }
    }

    #[inline]
    fn record_word_since(&self, rule: R, part: u8, result: &Result<u32, Why>, before: Option<usize>) {
        if W::ENABLED
            && let (Some(log), Some(before), Ok(word)) = (self.lax, before, result)
            && let Some(&(_, reason)) = log.borrow().get(before)
        {
            self.watch.record(rule, part, Outcome::TaintedWord(reason), Some(u64::from(*word)), None);
            self.decisive_word(rule, part, result);
            return;
        }
        self.word_result(rule, part, result);
    }

    /// `word`, through at most `FORWARD_DEPTH` copies: a copy of a copy is the word its first source holds.
    fn word_via(&self, addr: u64, depth: u8) -> Result<u32, Why> {
        self.watch.under_predicate("guest.rs::GuestReader::word_via", || self.read_current_word(addr, depth))
    }

    #[inline]
    fn read_current_word(&self, addr: u64, depth: u8) -> Result<u32, Why> {
        let r = GuestRange { base: addr, len: 4 };
        // A word a shader of the frame wrote is the device's: nothing is read, whatever the save holds there, unless a proven
        // copy made it from memory the walk holds (`copyproof.rs`): then it is the word the copy read.
        let device = seal_range!(self.watch, "guest.word.device", 0, || self.gpu_written_raw(addr, 4), check_ordered_device);
        if W::ENABLED {
            self.watch.route(R::GuestDevice, device, "device_written");
            decisive_table_visit(self.watch, R::GuestDevice, 0, "ordered_read_uses_device_forwarding", device, Some(addr));
        }
        if device {
            let within_budget = seal_range!(self.watch, "guest.word.forward_depth", usize::from(depth), depth, check_forward_depth);
            let source = if within_budget {
                seal_range!(self.watch, "guest.word.forward_source", 0, (self.arena, addr), check_forward_source)
            } else { None };
            if W::ENABLED {
                self.watch.exact(R::GuestCopyDepth, within_budget, Some(u64::from(depth)));
                decisive_table_visit(self.watch, R::GuestCopyDepth, 0, "guest_forwarding_has_depth_budget", within_budget, Some(u64::from(depth)));
                self.watch.exact(R::GuestCopySource, source.is_some(), Some(addr));
                if within_budget {
                    decisive_table_visit(self.watch, R::GuestCopySource, 0, "guest_forwarding_has_current_source", source.is_some(), Some(addr));
                }
            }
            let Some(source) = source else { return Err(Why::at(refusal::DESC_GPU_WRITTEN_LOAD, addr)) };
            self.unrun_check(addr)?;
            self.note_read(r);
            return self.word_via(source, depth + 1);
        }
        let writer = self.unrun_check(addr);
        if W::ENABLED && writer.is_err() {
            // The skipped writer can change the bytes. Only test whether the
            // existing save supplies contents under the explicit condition
            // that none of the tracked writers changes this dword.
            let hole = self.arena.save_hole(r);
            let version = hole.and_then(|kind| rewrote_version(self.arena, self.sub, r, kind));
            self.watch.assumed_contents(hole.is_none() || version.is_some(), addr);
            self.watch.under_proof("skipped_writers_leave_this_dword_unchanged", || {
                self.watch.route(R::GuestSave, hole.is_some(), "saved_word_has_proof_hole");
                if hole.is_some() {
                    self.watch.exact(R::GuestVersion, version.is_some(), self.sub.map(u64::from));
                }
            });
        }
        writer?;
        let mut version = None;
        let hole = seal_range!(self.watch, "guest.word.save_contents", 0, (self.arena, r), check_save_route);
        if W::ENABLED {
            self.watch.route(R::GuestSave, hole.is_some(), "saved_word_has_proof_hole");
            decisive_table_visit(self.watch, R::GuestSave, 0, "guest_read_requires_saved_page_version", hole.is_some(), Some(addr));
        }
        if let Some(kind) = hole {
            // A page the CPU rewrote between reads: the save holds the version each submission sees. The word is
            // that version's when no other hole names it (the kind is checked besides this one: any other one stays
            // a refusal) and the save holds a version of the page for this submission.
            version = seal_range!(self.watch, "guest.word.save_version", 0, (self.arena, self.sub, r, kind), check_save_version);
            if W::ENABLED {
                self.watch.exact(R::GuestVersion, version.is_some(), self.sub.map(u64::from));
                decisive_table_visit(self.watch, R::GuestVersion, 0, "ordered_read_found_saved_page_version", version.is_some(), self.sub.map(u64::from));
                self.watch.exact(R::GuestContents, version.is_some(), Some(addr));
                decisive_table_visit(self.watch, R::GuestContents, 0, "holed_word_has_proven_versioned_contents", version.is_some(), Some(addr));
            }
            if !seal_range!(self.watch, "guest.word.contents_proved", 0, version, check_contents_proved) {
                // (A live call never takes the save's word as a stand-in: the bytes are not the game's own, so the refusal stays.)
                match self.lax.filter(|_| !self.is_live()) {
                    Some(l) => {
                        self.watch.substituted_operand();
                        l.borrow_mut().push((addr, super::draw::save_kind_name(kind)));
                    },
                    None => return Err(Why::named(refusal::DESC_NOT_PROVEN, kind, addr)),
                }
            }
        }
        if W::ENABLED && hole.is_none() {
            self.watch.exact(R::GuestContents, true, Some(addr));
        }
        let value = match version {
            Some(w) => w,
            None => {
                let mut b = [0u8; 4];
                let read = seal_range!(self.watch, "guest.word.arena_read", 0, (self.arena, r, &mut b), check_arena_word);
                if W::ENABLED {
                    self.watch.result(R::GuestRead, &read);
                    decisive_table_visit(self.watch, R::GuestRead, 0, "arena_reads_current_guest_word", read.is_ok(), Some(addr));
                }
                match read {
                    Ok(()) => {}
                    // The actual run-all path keeps its stand-in. The
                    // shadow report needs an observed word: an arena gap
                    // supplies no bytes for this predicate to evaluate.
                    // G487 carry (unit N22-KC2): a live reader that keeps a log reads a word no mapping holds as the zero word a robust PC read of memory
                    // with no page gives (the buffer has no byte there; `robustBufferAccess` answers zero, the same value a non-resident block gives), and
                    // notes it by name in the log (`arena_gap`, with its address): the dispatch's end counts it unproven (`note_carried`), and the census
                    // counts the gap (`note_range_gap_carried`: count, one capped line). There is no byte of the game's to read, so none is invented: the
                    // word is the hole itself, and a descriptor read from it is judged by the checks after it (a zero base, an empty extent), as for any
                    // value. A live reader with no log (it cannot carry the count to a command) refuses `arena_gap`, as before; a replay keeps its stand-in.
                    Err(hole::ARENA_GAP) if self.is_live() && self.lax.is_some() && !self.watch.surveys_operands() => {
                        if let Some(l) = self.lax {
                            l.borrow_mut().push((addr, hole::ARENA_GAP));
                        }
                        super::images::sparse::host::note_range_gap_carried("guest.word", "descriptor_word", GuestRange { base: addr, len: 4 });
                        b = [0u8; 4];
                    }
                    Err(hole::ARENA_GAP) if self.stands_in() && !self.watch.surveys_operands() => {
                        if let Some(l) = self.lax {
                            self.watch.substituted_operand();
                            l.borrow_mut().push((addr, hole::ARENA_GAP));
                        }
                        b = [0u8; 4];
                    }
                    Err(n) => return Err(Why::at(n, addr)),
                }
                u32::from_le_bytes(b)
            }
        };
        self.note_read(GuestRange { base: addr, len: 4 });
        Ok(value)
    }

    /// A known range used by a stage goes on the read log, so the draw can check it against skipped writers.
    pub(super) fn note_read(&self, range: GuestRange) {
        if let Some(log) = self.log {
            let mut log = log.borrow_mut();
            match log.last_mut() {
                Some(last) if last.0 + last.1 == range.base => last.1 += range.len,
                _ => log.push((range.base, range.len)),
            }
        }
    }

    /// The 64-bit value a pointer is made of: two dwords read as one number (the arithmetic of a pointer, `s_add_u32` and
    /// `s_addc_u32` on the pair, is defined on every bit). To read or fetch through it, use [`Guest::ptr_addr`].
    pub(super) fn ptr(&self, p: &Ptr, user: &[u32], code_base: u64) -> Result<u64, Why> {
        self.ptr_with_use::<false>(p, user, code_base)
    }

    #[inline]
    fn ptr_with_use<const ADDRESS: bool>(&self, p: &Ptr, user: &[u32], code_base: u64) -> Result<u64, Why> {
        match p {
            Ptr::User(i) => {
                let (lo, hi) = (self.user_word(user, *i as usize), self.user_word(user, *i as usize + 1));
                if W::ENABLED {
                    self.watch.under_predicate("guest.rs::GuestReader::ptr", || {
                        self.watch.exact(R::PointerLo, lo.is_some(), Some(u64::from(*i)));
                        decisive_table_visit(self.watch, R::PointerLo, 0, "pointer_user_low_word_available", lo.is_some(), Some(u64::from(*i)));
                        self.watch.exact(R::PointerHi, hi.is_some(), Some(u64::from(*i) + 1));
                        decisive_table_visit(self.watch, R::PointerHi, 0, "pointer_user_high_word_available", hi.is_some(), Some(u64::from(*i) + 1));
                    });
                }
                match (lo, hi) {
                    (Some(lo), Some(hi)) => Ok(lo as u64 | (hi as u64) << 32),
                    _ => Err(Why::new(refusal::DESC_UNRESOLVED)),
                }
            }
            Ptr::Mem(inner, off) => {
                let at = self.ptr_addr(inner, user, code_base)? + *off as u64;
                self.word_pair_for_use::<ADDRESS>(at, false)
            }
            Ptr::Buffer(vsharp, off) => {
                let range = self.scalar_binding_reaching(vsharp, user, code_base, u64::from(*off) + 8)?;
                let at = self.pointer_slot(range, *off)?;
                self.word_pair_for_use::<ADDRESS>(at, false)
            }
            Ptr::Pc(o) => Ok(code_base + *o),
        }
    }

    #[inline(always)]
    fn user_word(&self, user: &[u32], index: usize) -> Option<u32> {
        if self.watch.user_proven(index) { user.get(index).copied() } else { None }
    }

    /// The address a pointer names, for a read or a fetch through it (a scalar load, a descriptor word in memory, a table's
    /// base). The RDNA 2 ISA gives bits 47:0 of a V# base and the 48-bit PC, and says nothing of bits 63:48 of the 64-bit
    /// address of `s_load` ("ADDR = SGPR[base] + inst_offset + ...", the SMEM chapter): what the hardware does with them is not
    /// defined there: a pair whose bits 63:48 are all 1 with bit 47 set is the canonical GPU virtual address and is taken at its low 48
    /// bits (amdgpu's 48-bit sign-extended VA, `pointer_address`); a pair with any other bit of them set (the stride and swizzle fields of a
    /// V# lie in them) is refused by name and never read as an address or masked. Cost: one shift and compare per pointer read, at the walk.
    pub(super) fn ptr_addr(&self, p: &Ptr, user: &[u32], code_base: u64) -> Result<u64, Why> {
        self.watch.under_predicate("guest.rs::GuestReader::ptr_addr", || {
            let raw = self.ptr_with_use::<true>(p, user, code_base);
            if W::ENABLED {
                if let Ptr::User(index) = p {
                    let high = self.user_word(user, *index as usize + 1);
                    self.watch.exact(R::PointerHi, high.is_some(), Some(u64::from(*index) + 1));
                    decisive_table_visit(self.watch, R::PointerHi, 0, "guest_pointer_address_has_user_high_word", high.is_some(), Some(u64::from(*index) + 1));
                    if raw.is_err() {
                        self.watch.record(R::PointerForm, 0, pointer_upper_outcome(high), high.map(u64::from), None);
                    }
                } else if raw.is_err() {
                    self.watch.unknown(R::PointerForm, "pointer_value_unproved");
                }
            }
            self.pointer(raw?)
        })
    }

    fn word_pair_for_use<const ADDRESS: bool>(&self, at: u64, address: bool) -> Result<u64, Why> {
        // Read both addresses in the diagnostic instance. The canonical
        // instance preserves the original low-word-first short circuit.
        let low = seal_range!(self.watch, "guest.pointer.low_word", 0, || self.word(at), check_pointer_low);
        let read_high = || {
            if ADDRESS {
                seal_range!(self.watch, "guest.pointer.address_high_word", 1, || self.word(at + 4), check_address_high)
            } else {
                seal_range!(self.watch, "guest.pointer.raw_high_word", 1, || self.word(at + 4), check_pointer_high)
            }
        };
        if self.watch.surveys_operands() {
            let high = read_high();
            self.word_result(R::PointerLo, 0, &low);
            self.word_result(R::PointerHi, 1, &high);
            if address && (low.is_err() || high.is_err()) {
                let high_word = high.as_ref().ok().copied();
                self.watch.record(R::PointerForm, 0, pointer_upper_outcome(high_word), high_word.map(u64::from), None);
            }
            return Ok(u64::from(low?) | u64::from(high?) << 32);
        }
        Ok(u64::from(low?) | u64::from(read_high()?) << 32)
    }

    pub(super) fn prov(&self, p: &Prov, user: &[u32], code_base: u64) -> Result<u32, Why> {
        let read = || match p {
            Prov::User(i) => self.user_word(user, *i as usize).ok_or_else(|| Why::new(refusal::DESC_UNRESOLVED)),
            Prov::Const(c) => Ok(*c),
            Prov::Mem(ptr, off) => self.word(self.ptr_addr(ptr, user, code_base)? + *off as u64),
            Prov::PtrLo(ptr, b) => Ok((self.ptr(ptr, user, code_base)? + *b as u64) as u32),
            Prov::PtrHi(ptr, b) => Ok(((self.ptr(ptr, user, code_base)? + *b as u64) >> 32) as u32),
            Prov::Unknown | Prov::Table(..) => Err(Why::new(refusal::DESC_UNRESOLVED)),
        };
        let result = seal_range!(self.watch, "guest.provenance.word", 0, read, check_provenance_word);
        self.watch.under_predicate("guest.rs::GuestReader::prov", || self.word_result(R::ProvWord, 0, &result));
        result
    }

    /// `ptr`, or the chain the device follows to it when a pointer on the way is a word a shader of the frame wrote. The known
    /// prefix is read through the arena as ever (`word`); from the first GPU-written pointer on nothing is read.
    pub(super) fn chain_ptr(&self, p: &Ptr, user: &[u32], code_base: u64) -> Result<Addr, Why> {
        match p {
            Ptr::User(_) | Ptr::Pc(_) => self.ptr_addr(p, user, code_base).map(Addr::Known),
            Ptr::Mem(inner, off) => match self.chain_ptr(inner, user, code_base)? {
                Addr::Known(a) => {
                    let at = a + *off as u64;
                    let device = seal_range!(self.watch, "guest.pointer.device_chain", 0, || self.gpu_written(at, 8), check_chain_device);
                    if W::ENABLED {
                        self.watch.under_predicate("guest.rs::GuestReader::chain_ptr", || {
                            self.watch.route(R::PointerDevice, device, "device_written_pair");
                            decisive_table_visit(self.watch, R::PointerDevice, 0, "memory_pointer_uses_device_chain", device, Some(at));
                        });
                    }
                    if device {
                        if W::ENABLED {
                            self.watch.record(R::PointerForm, 0, pointer_upper_outcome(None), None, None);
                        }
                        return Ok(Addr::Gpu(Chain { base: a, ops: vec![Op::Deref64(*off)] }));
                    }
                    self.pointer(self.word_pair_for_use::<true>(at, true)?).map(Addr::Known)
                }
                Addr::Gpu(mut c) => {
                    c.ops.push(Op::Deref64(*off));
                    Ok(Addr::Gpu(c))
                }
            },
            Ptr::Buffer(vsharp, off) => {
                let source = self.scalar_binding_reaching(vsharp, user, code_base, u64::from(*off) + 8)?;
                self.pointer_in_binding(source, *off)
            }
        }
    }

    /// Decode the actual SH resource used by the scalar instruction.
    /// A V# whose declared span runs past the guest space is refused here (`image_table_extent_unknown`), as before: this form knows no reach to
    /// bound it by. A reader that knows its reach calls [`Self::scalar_binding_reaching`] (a pointer slot: its offset + 8) or
    /// [`Self::scalar_extent`] (a table: the shader's analysed extent decides).
    pub(super) fn scalar_binding(&self, words: &[Prov; 4], user: &[u32], code_base: u64) -> Result<GuestRange, Why> {
        scalar_vsharp_range_with(&self.scalar_descriptor(words, user, code_base)?, self.watch)
    }

    /// The span the scalar V# declares: `Bounded` as [`Self::scalar_binding`] gives it, or `Unbounded` where that refuses for a product past the
    /// guest space. Every other refusal (a word not read, a substituted word) is the same as there.
    pub(super) fn scalar_extent(&self, words: &[Prov; 4], user: &[u32], code_base: u64) -> Result<ScalarSpan, Why> {
        scalar_vsharp_span_with(&self.scalar_descriptor(words, user, code_base)?, self.watch)
    }

    /// The scalar V#'s binding for a reader that touches `reach` bytes from its base: the declared span, or (the declared span passes the guest
    /// space) `[base, base + reach)`.
    pub(super) fn scalar_binding_reaching(&self, words: &[Prov; 4], user: &[u32], code_base: u64, reach: u64) -> Result<GuestRange, Why> {
        self.scalar_extent(words, user, code_base)?.within_reach(reach)
    }

    fn scalar_descriptor(&self, words: &[Prov; 4], user: &[u32], code_base: u64) -> Result<Vsharp, Why> {
        self.watch.under_predicate("guest.rs::GuestReader::binding_vsharp", || {
            self.read_binding_vsharp::<true>(words, user, code_base, Some("guest.rs::GuestReader::scalar_binding"), |known| super::ranges::observe_scalar_span(known, self.watch))
        })
    }

    pub(super) fn binding_vsharp(&self, words: &[Prov; 4], user: &[u32], code_base: u64) -> Result<Vsharp, Why> {
        self.watch.under_predicate("guest.rs::GuestReader::binding_vsharp", || self.read_binding_vsharp::<false>(words, user, code_base, None, |_| {}))
    }

    pub(super) fn binding_vsharp_with(&self, words: &[Prov; 4], user: &[u32], code_base: u64, missing: impl FnOnce([Option<u32>; 4])) -> Result<Vsharp, Why> {
        self.watch.under_predicate("guest.rs::GuestReader::binding_vsharp", || self.read_binding_vsharp::<false>(words, user, code_base, None, missing))
    }

    #[inline]
    fn read_binding_vsharp<const SCALAR: bool>(&self, words: &[Prov; 4], user: &[u32], code_base: u64, caller: Option<&'static str>, missing: impl FnOnce([Option<u32>; 4])) -> Result<Vsharp, Why> {
        let before = self.lax.map(|l| l.borrow().len());
        let mut raw = [0; 4];
        let mut known = [None; 4];
        let mut first = None;
        for (i, (word, prov)) in raw.iter_mut().zip(words).enumerate() {
            let taint_offset = self.word_taint_offset();
            let result = self.chain_prov(prov, user, code_base).and_then(|value| match value {
                Val::Known(value) => Ok(value),
                Val::Gpu(chain) => {
                    if W::ENABLED {
                        self.watch.unknown_payload(R::VsharpWord, i as u8, Some(chain.base));
                    }
                    Err(Why::at(refusal::IMAGE_TABLE_EXTENT, chain.base))
                }
            });
            let result = if SCALAR {
                seal_range!(self.watch, "guest.vsharp.scalar_word", i, result, check_scalar_word)
            } else {
                seal_range!(self.watch, "guest.vsharp.binding_word", i, result, check_binding_word)
            };
            self.record_word_since(R::VsharpWord, i as u8, &result, taint_offset);
            if W::ENABLED && let Some(caller) = caller {
                self.watch.under_predicate(caller, || self.record_word_since(R::VsharpWord, i as u8, &result, taint_offset));
            }
            if W::ENABLED && i == 3 {
                // TYPE and reserved bits are siblings of the missing words.
                // They do not require an address, stride or record count.
                super::fmtbuf::observe_vsharp_fields(result.as_ref().ok().copied(), self.watch);
            }
            match result {
                Ok(value) => {
                    *word = value;
                    if W::ENABLED { known[i] = Some(value); }
                }
                Err(why) if !self.watch.surveys_operands() => return Err(why),
                Err(why) => { first.get_or_insert(why); }
            }
        }
        if let Some(why) = first {
            if W::ENABLED {
                missing(known);
            }
            return Err(why);
        }
        let v = Vsharp::decode(&raw);
        let untouched = seal_range!(self.watch, "guest.vsharp.no_substitution", 0, (before, self.lax), check_binding_clean);
        if W::ENABLED {
            self.watch.exact(R::VsharpUntainted, untouched, Some(v.base));
            decisive_table_visit(self.watch, R::VsharpUntainted, 0, "vsharp_has_no_substituted_word", untouched, Some(v.base));
        }
        // (A live call's descriptor words that a skipped writer covers are the game's own memory: carried, counted by the dispatch.)
        if !untouched && !self.is_live() {
            return Err(Why::at(refusal::IMAGE_TABLE_EXTENT, v.base));
        }
        Ok(v)
    }

    pub(super) fn pointer_slot(&self, range: GuestRange, off: u32) -> Result<u64, Why> {
        super::issue::allwhy::what_if::wifrange::evaluate_range!(
            self.watch, "guest.rs::GuestReader::pointer_slot", "guest.pointer.slot_aligned",
            "resolved scalar buffer and pointer offset", Self::pointer_slot_evaluated, self, range, off)
    }

    #[inline(always)]
    fn pointer_slot_evaluated<P: EvaluationPolicy>(&self, range: GuestRange, off: u32, evaluation: &mut Evaluation<'_, P>) -> Result<u64, Why> {
        let at = range.base + u64::from(off);
        let aligned = off & 3 == 0;
        let fits = u64::from(off) + 8 <= range.len;
        if W::ENABLED {
            self.watch.under_predicate("guest.rs::GuestReader::pointer_slot", || {
                self.watch.exact(R::PointerAligned, aligned, Some(u64::from(off)));
                decisive_table_visit(self.watch, R::PointerAligned, 0, "scalar_pointer_slot_is_dword_aligned", aligned, Some(u64::from(off)));
                self.watch.exact(R::PointerFits, fits, Some(u64::from(off)));
                if aligned {
                    decisive_table_visit(self.watch, R::PointerFits, 0, "aligned_scalar_slot_contains_two_words", fits, Some(u64::from(off)));
                }
                // RDNA2 ISA §7.2.1: scalar dwords are aligned. The
                // pointer consumes two dwords in the declared Table 37 span.
                self.watch.record(R::PointerAligned, 1, Outcome::MaskEqual { mask: 3, expected: 0 }, None, None);
                let hi = range.len.checked_sub(8);
                self.watch.record(R::PointerFits, 1, Outcome::UnsignedWindow {
                    lo: u64::from(hi.is_none()),
                    hi: hi.unwrap_or(0),
                    max: u64::from(u32::MAX),
                }, Some(range.len), Some("declared_scalar_span_bytes"));
            });
        }
        let result = check_pointer_slot(at, off, range.len, evaluation);
        rdna::consume_decision!(P, evaluation, "guest.pointer.slot.use", result)
    }

    pub(super) fn pointer_in_binding(&self, range: GuestRange, off: u32) -> Result<Addr, Why> {
        self.pointer_in_binding_evaluated(range, off, &mut Evaluation::off())
    }

    #[inline(always)]
    pub(super) fn pointer_in_binding_evaluated<P: EvaluationPolicy>(
        &self, range: GuestRange, off: u32, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<Addr, Why> {
        let at = if P::SEALED_EVALUATION {
            self.pointer_slot_evaluated(range, off, evaluation)
        } else {
            self.pointer_slot(range, off)
        }?;
        let device = seal_range!(self.watch, "guest.pointer.device_slot", 0, || self.gpu_written(at, 8), check_slot_device);
        if W::ENABLED {
            self.watch.under_predicate("guest.rs::GuestReader::pointer_in_binding", || {
                self.watch.route(R::PointerDevice, device, "device_written_slot");
                decisive_table_visit(self.watch, R::PointerDevice, 0, "validated_pointer_slot_uses_device_chain", device, Some(at));
            });
        }
        if device {
            if W::ENABLED {
                self.watch.record(R::PointerForm, 0, pointer_upper_outcome(None), None, None);
            }
            Ok(Addr::Gpu(Chain { base: range.base, ops: vec![Op::Deref64(off)] }))
        } else {
            let raw = self.word_pair_for_use::<true>(at, true)?;
            if W::ENABLED {
                return self.pointer(raw).map(Addr::Known);
            }
            let value = if self.watch.seals_ranges() { self.pointer(raw) } else { pointer_address(raw) };
            Ok(Addr::Known(value?))
        }
    }

    /// The dword at `addr`, or (a shader of the frame wrote it) the one-op chain the device follows to it: the words of an image
    /// table's entries, read by the CPU where it holds them and by the device where it does not.
    pub(super) fn word_src(&self, addr: u64) -> Result<Src, Why> {
        let device = seal_range!(self.watch, "guest.word.device_source", 0, || self.gpu_written(addr, 4), check_source_device);
        if W::ENABLED {
            self.watch.under_predicate("guest.rs::GuestReader::word_src", || {
                self.watch.route(R::GuestDevice, device, "device_word_chain");
                decisive_table_visit(self.watch, R::GuestDevice, 0, "table_word_uses_device_chain", device, Some(addr));
            });
        }
        if device {
            return Ok(Src::Chain(Chain { base: addr, ops: vec![Op::Deref32(0)] }));
        }
        self.word(addr).map(Src::Known)
    }

    /// The address a pointer made of two descriptor words holds (an image table's base, `Resource::dwords` of two words), as
    /// the address (known, or the chain the device follows to the pointer) and the bias to add to it: the words are the
    /// halves of `ptr + bias`, or the dword pair stored at `off` from `ptr`, or both known. Any other form is not resolved.
    pub(super) fn pair_addr(&self, d: &[Prov], user: &[u32], code_base: u64) -> Result<(Addr, u32), Why> {
        let pair = seal_range!(self.watch, "guest.pointer.pair_form", 0, d, check_pair_form);
        let result = (|| match pair.ok_or_else(|| Why::new(refusal::DESC_UNRESOLVED))? {
            [Prov::PtrLo(p0, b0), Prov::PtrHi(p1, b1)] if p0 == p1 && b0 == b1 => Ok((self.chain_ptr(p0, user, code_base)?, *b0)),
            [Prov::Mem(p0, o0), Prov::Mem(p1, o1)] if p0 == p1 && *o1 == o0.wrapping_add(4) => {
                Ok((self.chain_ptr(&Ptr::Mem(Box::new(p0.clone()), *o0), user, code_base)?, 0))
            }
            [lo, hi] => {
                let l = self.chain_prov(lo, user, code_base);
                let (l, h) = if self.watch.surveys_operands() {
                    let h = self.chain_prov(hi, user, code_base);
                    (l?, h?)
                } else {
                    (l?, self.chain_prov(hi, user, code_base)?)
                };
                match (l, h) {
                    (Val::Known(l), Val::Known(h)) => Ok((Addr::Known(self.pointer(u64::from(l) | u64::from(h) << 32)?), 0)),
                    _ => Err(Why::new(refusal::DESC_UNRESOLVED)),
                }
            }
        })();
        if W::ENABLED {
            self.watch.under_predicate("guest.rs::GuestReader::pair_addr", || {
                self.watch.exact(R::PointerPair, d.len() == 2, Some(d.len() as u64));
                decisive_table_visit(self.watch, R::PointerPair, 0, "pointer_pair_resolves", result.is_ok(), Some(d.len() as u64));
            });
        }
        result
    }

    /// `prov`, or the chain the device follows to the value (see `chain_ptr`).
    pub(super) fn chain_prov(&self, p: &Prov, user: &[u32], code_base: u64) -> Result<Val, Why> {
        let read = || match p {
            Prov::User(_) | Prov::Const(_) | Prov::Unknown | Prov::Table(..) => self.prov(p, user, code_base).map(Val::Known),
            Prov::Mem(ptr, off) => match self.chain_ptr(ptr, user, code_base)? {
                Addr::Known(a) => {
                    let at = a + *off as u64;
                    if self.gpu_written(at, 4) {
                        return Ok(Val::Gpu(Chain { base: a, ops: vec![Op::Deref32(*off)] }));
                    }
                    Ok(Val::Known(self.word(at)?))
                }
                Addr::Gpu(mut c) => {
                    c.ops.push(Op::Deref32(*off));
                    Ok(Val::Gpu(c))
                }
            },
            Prov::PtrLo(ptr, b) => Ok(match self.chain_ptr(ptr, user, code_base)? {
                Addr::Known(a) => Val::Known((a + *b as u64) as u32),
                Addr::Gpu(mut c) => {
                    c.ops.push(Op::Lo(*b));
                    Val::Gpu(c)
                }
            }),
            Prov::PtrHi(ptr, b) => Ok(match self.chain_ptr(ptr, user, code_base)? {
                Addr::Known(a) => Val::Known(((a + *b as u64) >> 32) as u32),
                Addr::Gpu(mut c) => {
                    c.ops.push(Op::Hi(*b));
                    Val::Gpu(c)
                }
            }),
        };
        let result = if self.watch.seals_ranges() && matches!(p, Prov::Mem(..) | Prov::PtrLo(..) | Prov::PtrHi(..)) {
            seal_range!(self.watch, "guest.provenance.address", 0, read, check_provenance_address)
        } else {
            read()
        };
        if W::ENABLED && !matches!(p, Prov::User(_) | Prov::Const(_) | Prov::Unknown | Prov::Table(..)) {
            self.watch.under_predicate("guest.rs::GuestReader::chain_prov", || {
                match &result {
                    Ok(Val::Known(word)) => self.watch.exact(R::ProvWord, true, Some(u64::from(*word))),
                    Ok(Val::Gpu(chain)) => self.watch.unknown_payload(R::ProvWord, 0, Some(chain.base)),
                    Err(_) => {}
                }
                decisive_table_visit(self.watch, R::ProvAddress, 0, "memory_provenance_resolves", result.is_ok(), None);
                self.watch.record(R::ProvAddress, 0, Outcome::Exact(result.is_ok()),
                    result.as_ref().err().and_then(|why| why.addr), result.as_ref().err().map(|why| why.verdict));
            });
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A guest memory of dwords, addressed by byte from 0.
    struct Words(Vec<u32>);

    impl Arena for Words {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> {
            Err(hole::ARENA_GAP)
        }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            if r.base + r.len > 4 * self.0.len() as u64 {
                return Err(hole::ARENA_GAP);
            }
            for (k, b) in out.iter_mut().enumerate() {
                let at = r.base as usize + k;
                *b = self.0[at / 4].to_le_bytes()[at % 4];
            }
            Ok(())
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            None
        }
    }

    fn guest<'a>(arena: &'a dyn Arena, stale: &'a RangeSet) -> Guest<'a> {
        Guest { arena, stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: () }
    }

    /// The words of a V# (base `base`, stride `stride`, `hi` the word 1 bits 31:30: CACHE_SWIZZLE and SWIZZLE_ENABLE).
    fn vsharp(base: u64, stride: u32, hi: u32) -> [u32; 4] {
        [base as u32, (base >> 32) as u32 & 0xffff | stride << 16 | hi, 64, 0xFAC]
    }

    fn refused(w: Result<impl std::fmt::Debug, Why>, value: u64) {
        let why = w.expect_err("a pointer with bits 63:48 set is no address");
        assert_eq!((why.verdict, why.addr), ("pointer_bits_63_48_undefined", Some(value)), "{why:?}");
    }

    /// Rows proof-0187 and proof-0210 (the refusal `pointer_bits_63_48_undefined`, RDNA2 ISA 8.1 "Scalar Memory Addressing": `ADDR = SGPR[base] +
    /// inst_offset + ...` and no word on bits 63:48 of the 64-bit pair): a V# where the program expects a pointer lies in bits 63:48 with its
    /// stride (61:48) and its swizzle bits (62, 63), through every way the walk reads a pointer: the user-data pair, a pair stored in memory, the
    /// two halves of a descriptor's table pointer.
    #[test]
    fn a_v_sharp_where_a_pointer_is_expected_is_refused_by_name_whatever_its_bits_63_to_48() {
        let mut mem = vec![0u32; 256];
        let g_ok = 0x1234_5600u64;
        // The pair a V# of stride 0 and no swizzle bits is, is a valid pointer by its value: the refusal is of the value, never a guess of what the
        // pair "is".
        let plain = vsharp(g_ok, 0, 0);
        // Memory at 0x100: the V# whose bits 63:48 are set by the stride; 0x110: one with CACHE_SWIZZLE; 0x120: SWIZZLE_ENABLE; 0x130: the plain one.
        for (at, w) in [(0x100usize, vsharp(g_ok, 16, 0)), (0x110, vsharp(g_ok, 0, 1 << 30)), (0x120, vsharp(g_ok, 0, 1 << 31)), (0x130, plain)] {
            mem[at / 4..at / 4 + 4].copy_from_slice(&w);
        }
        let arena = Words(mem);
        let stale = RangeSet::default();
        let g = guest(&arena, &stale);
        for (name, w) in [("stride", vsharp(g_ok, 16, 0)), ("stride 0x3fff", vsharp(g_ok, 0x3fff, 0)), ("cache swizzle", vsharp(g_ok, 0, 1 << 30)), ("swizzle enable", vsharp(g_ok, 0, 1 << 31)), ("all", vsharp(g_ok, 0x3fff, 3 << 30))] {
            let value = u64::from(w[0]) | u64::from(w[1]) << 32;
            assert!(value >> 48 != 0, "{name}");
            // The user-data pair (a V# in user data that the program reads through).
            refused(g.chain_ptr(&Ptr::User(0), &w, 0), value);
            refused(g.ptr_addr(&Ptr::User(0), &w, 0), value);
            // The halves of a table pointer, both known.
            refused(g.pair_addr(&[Prov::Const(w[0]), Prov::Const(w[1])], &[], 0), value);
            refused(g.pair_addr(&[Prov::User(0), Prov::User(1)], &w, 0), value);
        }
        // A pair stored in memory: the pointer is the first two dwords of the V# there.
        for (at, stride, hi) in [(0x100u32, 16u32, 0u32), (0x110, 0, 1 << 30), (0x120, 0, 1 << 31)] {
            let w = vsharp(g_ok, stride, hi);
            let value = u64::from(w[0]) | u64::from(w[1]) << 32;
            let user = [at, 0];
            refused(g.chain_ptr(&Ptr::Mem(Box::new(Ptr::User(0)), 0), &user, 0), value);
            refused(g.prov(&Prov::Mem(Ptr::Mem(Box::new(Ptr::User(0)), 0), 8), &user, 0), value);
        }
        // The plain pair is read: the same walk, a value with bits 63:48 clear.
        let user = [0x130u32, 0];
        match g.chain_ptr(&Ptr::Mem(Box::new(Ptr::User(0)), 0), &user, 0).expect("bits 63:48 are clear") {
            Addr::Known(a) => assert_eq!(a, g_ok),
            Addr::Gpu(_) => panic!("known"),
        }
        assert_eq!(g.ptr_addr(&Ptr::User(0), &[plain[0], plain[1]], 0).unwrap(), g_ok);
    }

    /// Every value of the pointer's bits 63:48 (`h`, all 65536) with bit 47 clear and set: only h = 0 (any bit 47) and h = 0xFFFF with bit 47 set
    /// are addresses (the amdgpu GMC's 48-bit sign-extended GPU VA: bit 47 set, so bits 63:48 all set); each other value is the named refusal with the
    /// value as detail. A refused value is never masked. The low bits are carried through unchanged.
    #[test]
    fn a_pointer_is_an_address_only_for_zero_or_canonical_high_bits_for_every_value_of_bits_63_to_48() {
        let low = 0x0000_1234_5678u64;
        for h in 0..=0xFFFFu64 {
            for b47 in [0u64, 1] {
                let v = h << 48 | b47 << 47 | low;
                let got = pointer_form(v).map_err(|w| (w.verdict, w.addr));
                match (h, b47) {
                    (0, _) => assert_eq!(got, Ok((v, false)), "{v:#x}"),
                    (0xFFFF, 1) => assert_eq!(got, Ok((1 << 47 | low, true)), "{v:#x}"),
                    _ => assert_eq!(got, Err(("pointer_bits_63_48_undefined", Some(v))), "{v:#x}"),
                }
            }
        }
        assert_eq!(pointer_address(0xFFFF_8000_0000_1000).unwrap(), 0x8000_0000_1000);
        assert_eq!(pointer_address(0xFFFF_FFFF_FFFF_FFFF).unwrap(), 0xFFFF_FFFF_FFFF);
        assert_eq!(pointer_address(0x0010_0000_0000_1000).unwrap_err().verdict, "pointer_bits_63_48_undefined");
        // The census row counts only the canonical form (others run in parallel and may add to it, so the count is a lower bound here).
        take_pointer_canonical_high();
        pointer_address(0xFFFF_8000_0000_2000).unwrap();
        pointer_address(0xFFFF_8000_0000_3000).unwrap();
        assert!(take_pointer_canonical_high() >= 2);
    }

    /// A canonical pair in the walk, through every way the walk reads a pointer: the user-data pair, a pair stored in memory, the two halves of a
    /// table pointer: each resolves to bits 47:0. A V# of stride 0x3fff and both swizzle bits over a base with bit 47 clear (bits 63:48 all set
    /// but bit 47 clear) and every other high bit stay refused.
    #[test]
    fn a_canonical_pair_resolves_to_its_low_48_bits_through_every_way_the_walk_reads_a_pointer() {
        let mut mem = vec![0u32; 256];
        // Memory at 0x100: the canonical pointer 0xFFFF_8000_0000_1000; at 0x110: the non canonical 0x0010_0000_0000_1000.
        mem[0x100 / 4..0x100 / 4 + 2].copy_from_slice(&[0x1000, 0xFFFF_8000]);
        mem[0x110 / 4..0x110 / 4 + 2].copy_from_slice(&[0x1000, 0x0010_0000]);
        let arena = Words(mem);
        let stale = RangeSet::default();
        let g = guest(&arena, &stale);
        let canon = [0x1000u32, 0xFFFF_8000];
        let want = 0x8000_0000_1000u64;
        assert_eq!(g.ptr_addr(&Ptr::User(0), &canon, 0).unwrap(), want);
        match g.chain_ptr(&Ptr::User(0), &canon, 0).unwrap() {
            Addr::Known(a) => assert_eq!(a, want),
            Addr::Gpu(_) => panic!("known"),
        }
        match g.chain_ptr(&Ptr::Mem(Box::new(Ptr::User(0)), 0), &[0x100, 0], 0).unwrap() {
            Addr::Known(a) => assert_eq!(a, want),
            Addr::Gpu(_) => panic!("known"),
        }
        match g.pair_addr(&[Prov::Const(canon[0]), Prov::Const(canon[1])], &[], 0).unwrap() {
            (Addr::Known(a), 0) => assert_eq!(a, want),
            other => panic!("{other:?}"),
        }
        match g.pair_addr(&[Prov::User(0), Prov::User(1)], &canon, 0).unwrap() {
            (Addr::Known(a), 0) => assert_eq!(a, want),
            other => panic!("{other:?}"),
        }
        // Must change nothing: the same walk over a pair stored in memory with other high bits is the refusal, as before.
        refused(g.chain_ptr(&Ptr::Mem(Box::new(Ptr::User(0)), 0), &[0x110, 0], 0), 0x0010_0000_0000_1000);
        refused(g.ptr_addr(&Ptr::User(0), &[0x1000, 0x0010_0000], 0), 0x0010_0000_0000_1000);
        // 0xFFFF in bits 63:48 with bit 47 clear is no sign extension: refused.
        refused(g.ptr_addr(&Ptr::User(0), &[0x1000, 0xFFFF_0000], 0), 0xFFFF_0000_0000_1000);
    }

    /// An arena of dwords like [`Words`] whose every word is a save hole (`gpu_image_contents`): a replay's save does not prove it.
    struct Holed(Words);

    impl Arena for Holed {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            self.0.locate(r)
        }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            self.0.read(r, out)
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            Some("gpu_image_contents")
        }
    }

    const WRITTEN: u64 = 0x40;
    const VALUE: u32 = 0xabcd_1234;

    /// A memory with `VALUE` at `WRITTEN` and a shared live book on which a skipped command wrote the dword there.
    fn skipped_writer() -> (Words, super::super::issue::seam::LiveBook) {
        let mut mem = vec![0u32; 64];
        mem[WRITTEN as usize / 4] = VALUE;
        let shared = super::super::issue::seam::LiveBook::default();
        {
            let mut book = shared.write();
            book.cmd = 7;
            book.note(GuestRange { base: WRITTEN, len: 4 });
        }
        shared.mark();
        (Words(mem), shared)
    }

    /// G487 (unit C, guest.rs): a word a skipped writer covers. A live reader with the log reads it from memory as it is and notes it by
    /// name (address, `unrun_writer_read`): the bytes are the game's own, the writer never ran. The same reader without the log (every
    /// reader that is not a dispatch's own) refuses by that name, as before. A word no skipped writer covers is read as before and notes
    /// nothing (the must-change-nothing case).
    #[test]
    fn a_live_reader_carries_a_word_a_skipped_writer_covers_and_a_reader_without_the_log_refuses() {
        let (arena, shared) = skipped_writer();
        let (stale, delta) = (RangeSet::default(), super::super::issue::seam::Unrun::default());
        let log = std::cell::RefCell::new(Vec::new());
        let carrying = Guest { arena: &arena, stale: &stale, unrun: Some(BookRef::Live(&shared, &delta)), blanket: true, log: None, sub: None, lax: Some(&log), watch: () };
        assert!(carrying.is_live() && !carrying.stands_in(), "a live reader never stands in");
        assert_eq!(carrying.word(WRITTEN).unwrap(), VALUE);
        assert_eq!(*log.borrow(), vec![(WRITTEN, refusal::UNRUN_WRITER_READ)]);
        assert_eq!(carrying.carried_len(), 1);
        assert!(!carrying.substituted(), "a live reader's carried word is no replay substitute");
        // Not covered: read as before, nothing noted.
        assert_eq!(carrying.word(0).unwrap(), 0);
        assert_eq!(log.borrow().len(), 1);
        // No log: the refusal, by name and address.
        let strict = Guest { arena: &arena, stale: &stale, unrun: Some(BookRef::Live(&shared, &delta)), blanket: true, log: None, sub: None, lax: None, watch: () };
        let why = strict.word(WRITTEN).unwrap_err();
        assert_eq!((why.verdict, why.addr), (refusal::UNRUN_WRITER_READ, Some(WRITTEN)));
        assert_eq!(strict.carried_len(), 0);
    }

    /// G487: the arena-gap zero word. A `--run-all` reader (plain book, log) reads the gap as zero and notes `arena_gap` as a replay stand-in; a live reader
    /// with the log reads it as zero too and notes it as a carried word (N22-KC2: counted unproven, never a stand-in); a reader with no log refuses
    /// `arena_gap` in both books.
    #[test]
    fn the_arena_gap_zero_word_is_a_replay_stand_in_and_a_live_carried_word() {
        let arena = Words(vec![0u32; 64]);
        let stale = RangeSet::default();
        let gap = 0x1000u64;
        let replay_book = super::super::issue::seam::Unrun { run_all: true, ..Default::default() };
        let log = std::cell::RefCell::new(Vec::new());
        let replay = Guest { arena: &arena, stale: &stale, unrun: Some(BookRef::Plain(&replay_book)), blanket: true, log: None, sub: None, lax: Some(&log), watch: () };
        assert!(replay.stands_in());
        assert_eq!(replay.word(gap).unwrap(), 0);
        assert_eq!(*log.borrow(), vec![(gap, hole::ARENA_GAP)]);
        assert!(replay.substituted());
        let shared = super::super::issue::seam::LiveBook::default();
        let delta = super::super::issue::seam::Unrun::default();
        let live_log = std::cell::RefCell::new(Vec::new());
        let live = Guest { arena: &arena, stale: &stale, unrun: Some(BookRef::Live(&shared, &delta)), blanket: true, log: None, sub: None, lax: Some(&live_log), watch: () };
        // G487 (N22-KC2): a live reader that keeps a log carries the gap: the zero word, noted by name and address, counted.
        let before = super::super::images::sparse::host::arena_gap_carried();
        assert_eq!(live.word(gap).unwrap(), 0);
        assert_eq!(*live_log.borrow(), vec![(gap, hole::ARENA_GAP)]);
        assert_eq!(live.carried_len(), 1);
        assert!(!live.substituted(), "a live reader's carried word is no replay substitute");
        assert!(super::super::images::sparse::host::arena_gap_carried() > before, "the gap is counted");
        // Must change nothing: a word the arena holds is read as it is and notes nothing; a live reader with no log still refuses.
        assert_eq!(live.word(0).unwrap(), 0);
        assert_eq!(live_log.borrow().len(), 1);
        let live_bare = Guest { arena: &arena, stale: &stale, unrun: Some(BookRef::Live(&shared, &delta)), blanket: true, log: None, sub: None, lax: None, watch: () };
        let why = live_bare.word(gap).unwrap_err();
        assert_eq!((why.verdict, why.addr), (hole::ARENA_GAP, Some(gap)));
        let bare = Guest { arena: &arena, stale: &stale, unrun: Some(BookRef::Plain(&replay_book)), blanket: true, log: None, sub: None, lax: None, watch: () };
        assert_eq!(bare.word(gap).unwrap_err().verdict, hole::ARENA_GAP);
    }

    /// G487 must-change-nothing: a word the save does not prove (a hole) is a replay stand-in too. A `--run-all` reader reads it and notes the
    /// hole's name; a live reader with the log still refuses `desc_not_proven` (the bytes are not the game's own).
    #[test]
    fn a_save_hole_word_is_read_by_a_run_all_reader_and_refused_by_a_live_one() {
        let arena = Holed(Words(vec![7u32; 64]));
        let stale = RangeSet::default();
        let replay_book = super::super::issue::seam::Unrun { run_all: true, ..Default::default() };
        let log = std::cell::RefCell::new(Vec::new());
        let replay = Guest { arena: &arena, stale: &stale, unrun: Some(BookRef::Plain(&replay_book)), blanket: true, log: None, sub: None, lax: Some(&log), watch: () };
        assert_eq!(replay.word(0x10).unwrap(), 7);
        assert_eq!(log.borrow().len(), 1);
        let shared = super::super::issue::seam::LiveBook::default();
        let delta = super::super::issue::seam::Unrun::default();
        let live_log = std::cell::RefCell::new(Vec::new());
        let live = Guest { arena: &arena, stale: &stale, unrun: Some(BookRef::Live(&shared, &delta)), blanket: true, log: None, sub: None, lax: Some(&live_log), watch: () };
        assert_eq!(live.word(0x10).unwrap_err().verdict, refusal::DESC_NOT_PROVEN);
        assert!(live_log.borrow().is_empty());
    }

    /// G487: the descriptor of a live reader whose words a skipped writer covers is read from memory as it is (the V# `untouched` check
    /// no longer refuses it live); a replay reader that substituted a word still refuses `image_table_extent`.
    #[test]
    fn a_v_sharp_with_a_carried_word_is_read_live_and_refused_in_a_replay() {
        let g_ok = 0x1234_5600u64;
        let v = vsharp(g_ok, 0, 0);
        let mut mem = vec![0u32; 64];
        mem[WRITTEN as usize / 4..WRITTEN as usize / 4 + 4].copy_from_slice(&v);
        let arena = Words(mem);
        let stale = RangeSet::default();
        let words = [Prov::Mem(Ptr::User(0), 0), Prov::Mem(Ptr::User(0), 4), Prov::Mem(Ptr::User(0), 8), Prov::Mem(Ptr::User(0), 12)];
        let user = [WRITTEN as u32, 0];
        // A live book with a skipped writer over the first word of the descriptor.
        let shared = super::super::issue::seam::LiveBook::default();
        {
            let mut book = shared.write();
            book.cmd = 9;
            book.note(GuestRange { base: WRITTEN, len: 4 });
        }
        shared.mark();
        let delta = super::super::issue::seam::Unrun::default();
        let log = std::cell::RefCell::new(Vec::new());
        let live = Guest { arena: &arena, stale: &stale, unrun: Some(BookRef::Live(&shared, &delta)), blanket: true, log: None, sub: None, lax: Some(&log), watch: () };
        let got = live.binding_vsharp(&words, &user, 0).expect("a live reader carries the descriptor");
        assert_eq!(got.base, g_ok);
        assert_eq!(*log.borrow(), vec![(WRITTEN, refusal::UNRUN_WRITER_READ)]);
        // The same descriptor in a replay's book: the substituted word makes the descriptor refuse, as before.
        let mut replay_book = super::super::issue::seam::Unrun { run_all: true, ..Default::default() };
        replay_book.cmd = 9;
        replay_book.note(GuestRange { base: WRITTEN, len: 4 });
        let replay_log = std::cell::RefCell::new(Vec::new());
        let replay = Guest { arena: &arena, stale: &stale, unrun: Some(BookRef::Plain(&replay_book)), blanket: true, log: None, sub: None, lax: Some(&replay_log), watch: () };
        assert_eq!(replay.binding_vsharp(&words, &user, 0).unwrap_err().verdict, refusal::IMAGE_TABLE_EXTENT);
        assert_eq!(replay_log.borrow().len(), 1);
    }

    /// The chain the device follows (a pointer on the way a shader of the frame wrote): its known prefix is the decoded address, the same
    /// address rule the kernel applies to each pointer it reads (`rdna::kernels::pointer_decode`). A canonical pointer stored in memory the CPU
    /// holds is the chain's base at its low 48 bits; a plain one is unchanged; any other bits 63:48 are the refusal before any chain is made.
    #[test]
    fn a_chain_the_device_follows_starts_at_the_decoded_address_of_its_known_prefix() {
        let mut mem = vec![0u32; 256];
        mem[0x100 / 4..0x100 / 4 + 2].copy_from_slice(&[0x1000, 0xFFFF_8000]);
        mem[0x110 / 4..0x110 / 4 + 2].copy_from_slice(&[0x1000, 0]);
        mem[0x120 / 4..0x120 / 4 + 2].copy_from_slice(&[0x1000, 0x0010_0000]);
        let arena = Words(mem);
        let mut stale = RangeSet::default();
        // A shader of the frame wrote the dwords 0x10 past each pointer's address.
        stale.add(0x8000_0000_1010, 0x8000_0000_1020);
        stale.add(0x1010, 0x1020);
        let g = guest(&arena, &stale);
        let through = |at: u32| g.chain_ptr(&Ptr::Mem(Box::new(Ptr::Mem(Box::new(Ptr::User(0)), 0)), 0x10), &[at, 0], 0);
        match through(0x100).unwrap() {
            Addr::Gpu(c) => assert_eq!((c.base, c.ops.len()), (0x8000_0000_1000, 1)),
            Addr::Known(_) => panic!("a chain"),
        }
        match through(0x110).unwrap() {
            Addr::Gpu(c) => assert_eq!((c.base, c.ops.len()), (0x1000, 1)),
            Addr::Known(_) => panic!("a chain"),
        }
        refused(through(0x120), 0x0010_0000_0000_1000);
    }

    /// Memory that answers every address with the dword 0x1000, so a pointer slot anywhere in the space reads as the pair 0x0000_1000_0000_1000.
    struct Flat;

    impl Arena for Flat {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> {
            Err(hole::ARENA_GAP)
        }
        fn read(&self, _: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            for (k, b) in out.iter_mut().enumerate() {
                *b = 0x1000u32.to_le_bytes()[k % 4];
            }
            Ok(())
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            None
        }
    }

    /// The words of a buffer V# with the given base, stride and NUM_RECORDS (TYPE 0, the usual word 3).
    fn sized_vsharp(base: u64, stride: u32, records: u32) -> [u32; 4] {
        [base as u32, (base >> 32) as u32 & 0xffff | stride << 16, records, 0xFAC]
    }

    fn consts(w: [u32; 4]) -> [Prov; 4] {
        [Prov::Const(w[0]), Prov::Const(w[1]), Prov::Const(w[2]), Prov::Const(w[3])]
    }

    /// L13e, RDNA2 ISA 7.2.1 and Table 37, for every value of BASE_ADDRESS, STRIDE and NUM_RECORDS the cases below pick the edges of: a scalar V# is
    /// `Bounded` by NUM_RECORDS x max(1, STRIDE) bytes from the base with its two low bits cleared exactly when that fits the 48-bit space, and
    /// `Unbounded` (never an error) when it passes it. The old range form keeps its refusal, with the base as the address.
    #[test]
    fn a_scalar_v_sharp_span_is_bounded_exactly_when_records_times_stride_fits_the_guest_space() {
        use super::super::ranges::GUEST_END;
        let bases = [0u64, 3, 4, 0x1003, 1 << 32, 1 << 47, GUEST_END - 0x1_0000_0000, GUEST_END - 0x1000, GUEST_END - 4, GUEST_END - 1];
        let strides = [0u32, 1, 2, 4, 16, 0x3fff];
        let records = [0u32, 1, 64, 0x1_0000, 0x7fff_ffff, u32::MAX];
        let (mut bounded, mut unbounded) = (0, 0);
        for base in bases {
            for stride in strides {
                for n in records {
                    let v = Vsharp::decode(&sized_vsharp(base, stride, n));
                    assert_eq!(v.base, base, "the helper keeps the 48 bit base");
                    let len = u64::from(n) * u64::from(stride.max(1));
                    let at = base & !3;
                    let fits = len <= GUEST_END - at;
                    let got = scalar_vsharp_span_with(&v, ()).expect("a span is never an error");
                    let old = scalar_vsharp_range(&v).map_err(|w| (w.verdict, w.addr));
                    if fits {
                        bounded += 1;
                        assert_eq!(got, ScalarSpan::Bounded(GuestRange { base: at, len }), "{base:#x} {stride} {n:#x}");
                        assert_eq!(old, Ok(GuestRange { base: at, len }));
                        let kept = got.within_reach(len + 8).expect("a bounded span is never refused by a reach");
                        assert_eq!((kept.base, kept.len), (at, len), "a bounded span stays as declared");
                    } else {
                        unbounded += 1;
                        assert_eq!(got, ScalarSpan::Unbounded { base: at }, "{base:#x} {stride} {n:#x}");
                        assert_eq!(old, Err((refusal::IMAGE_TABLE_EXTENT, Some(at))), "the range form keeps its refusal");
                    }
                }
            }
        }
        assert!(bounded > 0 && unbounded > 0, "both arms are exercised: {bounded} {unbounded}");
    }

    /// L13e: an unbounded span is bounded by the reach of the reader, up to the last byte of the 48-bit space; a reach past it is the one
    /// refusal that stays (no memory is there), named `image_table_extent_unknown` at the base.
    #[test]
    fn an_unbounded_scalar_v_sharp_is_bounded_by_the_reach_of_its_reader() {
        use super::super::ranges::GUEST_END;
        let base = 0xF000_0000_0000u64;
        let v = Vsharp::decode(&sized_vsharp(base, 0x3fff, u32::MAX));
        let span = scalar_vsharp_span_with(&v, ()).unwrap();
        assert_eq!(span, ScalarSpan::Unbounded { base });
        let room = GUEST_END - base;
        for reach in [0u64, 8, 32, 0x1000, room - 1, room] {
            let r = span.within_reach(reach).unwrap_or_else(|w| panic!("reach {reach:#x}: {w:?}"));
            assert_eq!((r.base, r.len), (base, reach));
        }
        for reach in [room + 1, room + 8, u64::MAX] {
            let why = span.within_reach(reach).unwrap_err();
            assert_eq!((why.verdict, why.addr), (refusal::IMAGE_TABLE_EXTENT, Some(base)), "reach {reach:#x}");
        }
        // A base with its two low bits set names the cleared base.
        let low = Vsharp::decode(&sized_vsharp(base | 3, 0x3fff, u32::MAX));
        assert_eq!(scalar_vsharp_span_with(&low, ()).unwrap(), ScalarSpan::Unbounded { base });
    }

    /// L13e through the reader: a table's V# that passes the guest space comes back as `Unbounded` from `scalar_extent` (the shader's analysed
    /// extent then decides, in the caller), a read slot at a known offset is bounded by offset + 8 and read, and a bounded V# is as it was.
    #[test]
    fn a_scalar_binding_through_an_unbounded_v_sharp_is_bounded_by_its_reach_and_a_bounded_one_is_unchanged() {
        let arena = Flat;
        let stale = RangeSet::default();
        let g = guest(&arena, &stale);
        let base = 0xF000_0000_0000u64;
        let unbounded = consts(sized_vsharp(base, 0x3fff, u32::MAX));
        // The old form refuses it, as before.
        let why = g.scalar_binding(&unbounded, &[], 0).unwrap_err();
        assert_eq!((why.verdict, why.addr), (refusal::IMAGE_TABLE_EXTENT, Some(base)));
        // The extent form names it.
        assert_eq!(g.scalar_extent(&unbounded, &[], 0).unwrap(), ScalarSpan::Unbounded { base });
        // The reaching form gives the reach, and the slot check passes inside it and refuses past it.
        let range = g.scalar_binding_reaching(&unbounded, &[], 0, 0x28).unwrap();
        assert_eq!((range.base, range.len), (base, 0x28));
        assert_eq!(g.pointer_slot(range, 0x20).unwrap(), base + 0x20);
        assert_eq!(g.pointer_slot(range, 0x24).unwrap_err().verdict, refusal::IMAGE_TABLE_EXTENT);
        // A pointer read through the V# at offset 0x20 is read, not refused (the slot holds the dword 0x1000 twice).
        let ptr = Ptr::Buffer(Box::new(unbounded.clone()), 0x20);
        assert_eq!(g.ptr_addr(&ptr, &[], 0).unwrap(), 0x0000_1000_0000_1000);
        assert!(matches!(g.chain_ptr(&ptr, &[], 0), Ok(Addr::Known(0x0000_1000_0000_1000))));
        // A misaligned offset is still the slot refusal, bounded or not.
        assert_eq!(g.ptr_addr(&Ptr::Buffer(Box::new(unbounded.clone()), 0x22), &[], 0).unwrap_err().verdict, refusal::IMAGE_TABLE_EXTENT);
        // A slot whose offset + 8 passes the end of the space has no memory: refused at the base.
        let near_end = consts(sized_vsharp(super::super::ranges::GUEST_END - 8, 0x3fff, u32::MAX));
        assert_eq!(g.scalar_extent(&near_end, &[], 0).unwrap(), ScalarSpan::Unbounded { base: super::super::ranges::GUEST_END - 8 });
        assert_eq!(g.ptr_addr(&Ptr::Buffer(Box::new(near_end.clone()), 0), &[], 0).unwrap(), 0x0000_1000_0000_1000);
        let why = g.ptr_addr(&Ptr::Buffer(Box::new(near_end), 4), &[], 0).unwrap_err();
        assert_eq!((why.verdict, why.addr), (refusal::IMAGE_TABLE_EXTENT, Some(super::super::ranges::GUEST_END - 8)));
        // Must change nothing: a bounded V# (base 0x100, 64 records of 4 bytes = 256) is the same range from all three forms, whatever the reach.
        let bounded = consts(sized_vsharp(0x100, 4, 64));
        let want = GuestRange { base: 0x100, len: 256 };
        assert_eq!(g.scalar_binding(&bounded, &[], 0).unwrap(), want);
        assert_eq!(g.scalar_extent(&bounded, &[], 0).unwrap(), ScalarSpan::Bounded(want));
        for reach in [0u64, 8, 256, 0x1_0000] {
            assert_eq!(g.scalar_binding_reaching(&bounded, &[], 0, reach).unwrap(), want);
        }
        // Its slot check is as it was: the last slot fits, one past it refuses.
        assert_eq!(g.pointer_slot(want, 248).unwrap(), 0x100 + 248);
        assert_eq!(g.pointer_slot(want, 252).unwrap_err().verdict, refusal::IMAGE_TABLE_EXTENT);
        assert_eq!(g.ptr_addr(&Ptr::Buffer(Box::new(bounded.clone()), 248), &[], 0).unwrap(), 0x0000_1000_0000_1000);
        assert_eq!(g.ptr_addr(&Ptr::Buffer(Box::new(bounded), 252), &[], 0).unwrap_err().verdict, refusal::IMAGE_TABLE_EXTENT);
    }
}
