//! Bounded scalar evidence from the title's upper command sites.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::hle::libs::fiber::{ObserveStack, observe_stack};

use super::{Row, Tag, U, code, emit, emit_history, words};

static SERIAL: AtomicU64 = AtomicU64::new(1);

pub(crate) fn serial() -> u64 {
    SERIAL.fetch_add(1, Relaxed)
}

// The gate restores its two temporary pushes before saving the usual bank.
// push rsp saves the value after the red zone and eleven saved registers.
pub(crate) fn site_rsp(saved: u64) -> Option<u64> {
    saved.checked_add(0x80 + 11 * 8)
}

pub(crate) fn invocation(site: u64, saved_rsp: u64, entry: bool, ctx: u64, frame: u64, history: bool) -> u64 {
    let rsp = site_rsp(saved_rsp).unwrap_or(U);
    let stack = observe_stack(false);
    let caller = entry.then(|| entry_caller(site, rsp, &stack)).flatten();
    let emit_root = if history { emit_history } else { emit };
    let id = emit_root(Tag::Upper, 0, [
        site, stack.token(), serial(), if entry { rsp } else { U },
        caller.map_or(U, |call| call.slot), caller.map_or(U, |call| call.rva), ctx, frame,
    ]);
    if id != 0 && !history {
        if !entry {
            words(id, code::words::SITE_STACK, &[rsp]);
        }
        stack_row(id, &stack);
    }
    id
}

pub(crate) fn gap(parent: u64, site: u64, reason: u64, count: u64) {
    if parent != 0 && count != 0 {
        emit(Tag::Gap, parent, [reason, site, U, U, U, U, U, count]);
    }
}

pub(crate) fn missing_count(fields: &[u64]) -> u64 {
    fields.iter().filter(|&&v| v == U).count() as u64
}

pub(crate) fn missing(parent: u64, site: u64, fields: &[u64]) {
    gap(parent, site, code::upper::MISSING_FIELD, missing_count(fields));
}

pub(crate) fn read<const N: usize>(addr: u64, offset: i64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    read_into(addr, offset, &mut bytes)?;
    Some(bytes)
}

fn read_into(addr: u64, offset: i64, bytes: &mut [u8]) -> Option<()> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Memory::{
        MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let start = addr.checked_add_signed(offset)?;
    let n = bytes.len();
    let end = start.checked_add(n as u64)?;
    if addr < 0x10000 || addr == U || start < 0x10000 || n == 0 || n > 16
        || crate::hosted::armed(start) || crate::hosted::armed(end - 1)
    {
        return None;
    }
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let queried = unsafe { VirtualQuery(start as *const _, &mut mbi, std::mem::size_of_val(&mbi)) };
    if queried == 0 || mbi.State != MEM_COMMIT
        || !matches!(mbi.Protect, PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
        || end > (mbi.BaseAddress as u64).checked_add(mbi.RegionSize as u64)?
    {
        return None;
    }
    let mut got = 0;
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), start as *const _, bytes.as_mut_ptr().cast(), n, &mut got) };
    (ok != 0 && got == n).then_some(())
}

pub(crate) fn read64(addr: u64, offset: i64) -> u64 {
    read(addr, offset).map(u64::from_le_bytes).unwrap_or(U)
}

pub(crate) fn read32(addr: u64, offset: i64) -> u64 {
    read(addr, offset).map(u32::from_le_bytes).map(u64::from).unwrap_or(U)
}

pub(crate) fn read16(addr: u64, offset: i64) -> u64 {
    read(addr, offset).map(u16::from_le_bytes).map(u64::from).unwrap_or(U)
}

pub(crate) fn pair64(addr: u64, offset: i64) -> (u64, u64) {
    read::<16>(addr, offset).map_or((U, U), |b| {
        (u64::from_le_bytes(b[..8].try_into().unwrap()), u64::from_le_bytes(b[8..].try_into().unwrap()))
    })
}

pub(crate) fn pair32(addr: u64, offset: i64) -> (u64, u64) {
    read(addr, offset).map(u64::from_le_bytes)
        .map_or((U, U), |v| (u64::from(v as u32), v >> 32))
}

pub(crate) fn stack_row(parent: u64, stack: &ObserveStack) {
    emit(Tag::Fiber, parent, [stack.fiber, stack.generation, stack.low, stack.high,
        code::fiber::CONTEXT, stack.worker, U, U]);
}

pub(crate) fn buffer_init(cb: u64, begin: u64, end: u64) {
    if !super::history(super::group::HISTORY) {
        return;
    }
    let stack = observe_stack(false);
    let cursor = read64(cb, crate::hle::libs::agc::cb::CURSOR_UP as i64);
    let id = emit(Tag::Buffer, 0, [cb, begin, end, cursor, serial(), code::buffer::INIT, stack.token(), U]);
    missing(id, 0x1d0a4fb, &[cursor]);
    if id != 0 && super::detail() && end > begin && stack.contains(begin, end - begin) {
        emit(Tag::Gap, id, [code::upper::COPY_ORIGIN_UNKNOWN, 0x1d18c80, U, U, U, begin, end - begin, 1]);
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct CodeBytes {
    start: u64,
    bytes: [u8; 15],
    len: u8,
}

impl CodeBytes {
    fn new(start: u64, source: &[u8]) -> Self {
        let mut bytes = [0; 15];
        bytes[..source.len()].copy_from_slice(source);
        Self { start, bytes, len: source.len() as u8 }
    }

    fn unchanged(&self) -> bool {
        let len = usize::from(self.len);
        let mut bytes = [0; 15];
        read_into(self.start, 0, &mut bytes[..len]).is_some() && bytes[..len] == self.bytes[..len]
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct CallSite {
    ret: u64,
    target: u64,
    code: CodeBytes,
    slot: Option<u64>,
    thunk: Option<CodeBytes>,
}

struct TitleCalls {
    base: u64,
    end: u64,
    calls: Vec<CallSite>,
}

static TITLE_CALLS: OnceLock<TitleCalls> = OnceLock::new();
const ENTRIES: [u64; 5] = [code::upper::DRAW_WALK, code::upper::LOD, code::upper::WHOLE,
    code::upper::ADDED, code::upper::FRAME_SUBMIT];

/// Index decoded call boundaries from function starts at observation boot.
/// A PLT target is accepted only through its resolved RIP-relative jump slot.
pub(crate) fn prepare_callers(base: u64, image: &[u8], ranges: &[(u64, u64)]) {
    use iced_x86::{Decoder, DecoderOptions, FlowControl, Mnemonic};

    let Some(end) = base.checked_add(image.len() as u64) else { return };
    crate::exception::prepare_observe_unwind();
    let mut hle = Vec::new();
    if let Some(agc) = crate::hle::registry().by_lib.get("libSceAgc") {
        hle.extend(agc.values().filter(|e| !e.is_data).map(|e| e.addr));
        hle.sort_unstable();
    }
    let slot = |addr: u64| -> Option<u64> {
        let at = addr.checked_sub(base)? as usize;
        let bytes = image.get(at..at.checked_add(8)?)?;
        Some(u64::from_le_bytes(bytes.try_into().ok()?))
    };
    let thunk = |addr: u64| -> Option<(u64, u64, CodeBytes)> {
        let bytes = image.get(addr.checked_sub(base)? as usize..)?;
        let mut d = Decoder::with_ip(64, &bytes[..bytes.len().min(15)], addr, DecoderOptions::NONE);
        let mut jump = d.decode();
        if jump.mnemonic() == Mnemonic::Endbr64 {
            jump = d.decode();
        }
        if jump.mnemonic() == Mnemonic::Jmp && jump.is_ip_rel_memory_operand() {
            let pointer = jump.ip_rel_memory_address();
            let target = slot(pointer)?;
            let code = CodeBytes::new(addr, &bytes[..d.position()]);
            Some((target, pointer, code))
        } else {
            None
        }
    };
    let mut calls = Vec::new();
    for &(lo, hi) in ranges {
        let Some(body) = image.get(lo as usize..hi as usize) else { continue };
        let mut d = Decoder::with_ip(64, body, base + lo, DecoderOptions::NONE);
        while d.can_decode() {
            let start = d.position();
            let ins = d.decode();
            if ins.is_invalid() {
                break;
            }
            let target = match ins.flow_control() {
                FlowControl::Call => {
                    let target = ins.near_branch_target();
                    if ENTRIES.iter().any(|&site| base + site == target) || hle.binary_search(&target).is_ok() {
                        Some((target, None, None))
                    } else {
                        thunk(target).filter(|(t, _, _)| hle.binary_search(t).is_ok())
                            .map(|(target, pointer, code)| (target, Some(pointer), Some(code)))
                    }
                }
                FlowControl::IndirectCall if ins.is_ip_rel_memory_operand() => {
                    let pointer = ins.ip_rel_memory_address();
                    slot(pointer).filter(|t| hle.binary_search(t).is_ok())
                        .map(|target| (target, Some(pointer), None))
                }
                _ => None,
            };
            if let Some((target, slot, thunk)) = target {
                let code = CodeBytes::new(ins.ip(), &body[start..d.position()]);
                calls.push(CallSite { ret: ins.next_ip(), target, code, slot, thunk });
            }
        }
    }
    calls.sort_unstable_by_key(|call| call.ret);
    calls.dedup();
    let _ = TITLE_CALLS.set(TitleCalls { base, end, calls });
}

fn call_site(calls: &[CallSite], ret: u64, expected: Option<u64>) -> Option<&CallSite> {
    let idx = calls.partition_point(|call| call.ret < ret);
    let call = calls.get(idx)?;
    if call.ret != ret || calls.get(idx + 1).is_some_and(|other| other.ret == ret)
        || expected.is_some_and(|target| target != call.target)
    {
        return None;
    }
    Some(call)
}

fn verified_call(image: &TitleCalls, ret: u64, expected: Option<u64>) -> Option<&CallSite> {
    let call = call_site(&image.calls, ret, expected)?;
    if !call.code.unchanged() || call.thunk.is_some_and(|thunk| !thunk.unchanged())
        || call.slot.is_some_and(|slot| read64(slot, 0) != call.target)
    {
        return None;
    }
    Some(call)
}

#[derive(Clone, Copy)]
struct ReturnSlot {
    slot: u64,
    rva: u64,
}

const UNKNOWN_SLOT: ReturnSlot = ReturnSlot { slot: U, rva: U };

fn entry_caller(site: u64, rsp: u64, stack: &ObserveStack) -> Option<ReturnSlot> {
    let image = TITLE_CALLS.get()?;
    if rsp & 7 != 0 || !stack.contains(rsp, 8) {
        return None;
    }
    let ret = read64(rsp, 0);
    let call = verified_call(image, ret, Some(image.base + site))?;
    Some(ReturnSlot { slot: rsp, rva: call.code.start - image.base })
}

const HOST_LIMIT: u64 = 16;
const CALLER_SLOTS: usize = 3;

pub(crate) struct CallerWitness {
    pub stack: ObserveStack,
    pub writer_rva: u64,
    slots: [ReturnSlot; CALLER_SLOTS],
    count: usize,
    steps: u64,
    ticks: u64,
}

impl CallerWitness {
    pub(crate) fn unknown() -> Self {
        Self {
            stack: ObserveStack { fiber: U, generation: U, low: 0, high: 0, worker: U, saved_guest_rsp: U },
            writer_rva: U, slots: [UNKNOWN_SLOT; CALLER_SLOTS], count: 0, steps: 0, ticks: 0,
        }
    }

    pub(crate) fn totals(&self) -> [u64; 3] {
        [self.ticks, self.steps, u64::from(self.writer_rva != U)]
    }

    pub(crate) fn span(&self, cb: u64, begin: u64, end: u64, kind: u64, written: bool) -> (u64, [u64; 8]) {
        let mut flags = if written { code::span::WRITTEN } else { code::span::ALLOC_FAILED };
        if self.writer_rva != U {
            flags |= code::span::CALLER_VERIFIED;
        }
        // A verified import call is only writer evidence. None of these slots
        // proves a live engine activation with an item or pass owner.
        (0, [cb, U, begin, end, self.writer_rva, kind, U, flags])
    }

    pub(crate) fn record(&self, parent: u64) {
        if self.stack.worker == U {
            return;
        }
        stack_row(parent, &self.stack);
        words(parent, code::words::CALLER_COLLECTION, &[self.ticks, self.steps, self.count as u64, self.stack.saved_guest_rsp]);
        if self.count != 0 {
            let mut fields = [U; CALLER_SLOTS * 2];
            for (slot, pair) in self.slots[..self.count].iter().zip(fields.chunks_exact_mut(2)) {
                pair.copy_from_slice(&[slot.slot, slot.rva]);
            }
            words(parent, code::words::CALLER_FRAMES, &fields[..self.count * 2]);
        }
    }
}

#[repr(C, align(16))]
struct AlignedContext(windows_sys::Win32::System::Diagnostics::Debug::CONTEXT);

/// Called before the allocator can call back into the title or move a fiber.
/// The first return slot comes from host unwind data. Following frame pointers
/// yields candidates for the next trace, with no activation assigned to them.
pub(crate) fn callers(expected_hle: Option<u64>) -> CallerWitness {
    let start = super::now();
    let mut result = CallerWitness { stack: observe_stack(true), writer_rva: U,
        slots: [UNKNOWN_SLOT; CALLER_SLOTS], count: 0, steps: 0, ticks: 0 };
    if let Some(image) = TITLE_CALLS.get() {
        collect_callers(image, expected_hle, &mut result);
    }
    result.ticks = super::now().saturating_sub(start);
    result
}

#[inline(never)]
fn collect_callers(image: &TitleCalls, expected_hle: Option<u64>, out: &mut CallerWitness) {
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlCaptureContext, RtlVirtualUnwind};

    let mut c: AlignedContext = unsafe { std::mem::zeroed() };
    let (base, limit) = crate::hle::libs::fiber::teb_bounds();
    let in_host_stack = |addr: u64| limit <= addr && addr.checked_add(8).is_some_and(|end| end <= base);
    let (host_base, host_end) = crate::exception::host_image();
    unsafe { RtlCaptureContext(&mut c.0) };
    while out.steps < HOST_LIMIT && (host_base..host_end).contains(&c.0.Rip) {
        let rsp = c.0.Rsp;
        if rsp & 7 != 0 || !(in_host_stack(rsp) || out.stack.contains(rsp, 8)) {
            return;
        }
        out.steps += 1;
        let Some((base, function)) = crate::exception::observe_host_function(c.0.Rip) else { return };
        if function.is_null() {
            let ret = read64(rsp, 0);
            if ret == U {
                return;
            }
            c.0.Rip = ret;
            c.0.Rsp = rsp + 8;
        } else {
            let mut data = std::ptr::null_mut();
            let mut frame = 0;
            unsafe { RtlVirtualUnwind(0, base, c.0.Rip, function, &mut c.0, &mut data, &mut frame, std::ptr::null_mut()) };
        }
        if c.0.Rsp <= rsp && (in_host_stack(rsp) == in_host_stack(c.0.Rsp)) {
            return;
        }
    }
    let ret = c.0.Rip;
    let Some(slot) = c.0.Rsp.checked_sub(8) else { return };
    if !(image.base..image.end).contains(&ret) || !out.stack.contains(slot, 8) || read64(slot, 0) != ret {
        return;
    }
    out.slots[0] = ReturnSlot { slot, rva: ret - image.base };
    out.count = 1;
    if let Some(call) = verified_call(image, ret, expected_hle) {
        if !(image.base..image.end).contains(&call.target) {
            out.writer_rva = call.code.start - image.base;
        }
    }
    let mut bp = c.0.Rbp;
    while out.count < CALLER_SLOTS && bp & 7 == 0 && bp >= c.0.Rsp && out.stack.contains(bp, 16) {
        let Some(bytes) = read::<16>(bp, 0) else { break };
        let next = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let ret = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        if !(image.base..image.end).contains(&ret) {
            break;
        }
        out.slots[out.count] = ReturnSlot { slot: bp + 8, rva: ret - image.base };
        out.count += 1;
        if next <= bp {
            break;
        }
        bp = next;
    }
}

/// The writer disposition L3 can derive from a Span without matching packets.
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum SpanDisposition {
    AllocationFailed,
    WriterOnly,
    Unmatched,
    OwnerCandidate,
}

pub(crate) fn span_disposition(parent: u64, span: &[u64; 8]) -> SpanDisposition {
    let [_, _, begin, end, writer, _, invocation, flags] = *span;
    if flags == U || flags & code::span::WRITTEN != 0 && flags & code::span::ALLOC_FAILED != 0 {
        return SpanDisposition::Unmatched;
    }
    if flags & code::span::ALLOC_FAILED != 0 {
        return SpanDisposition::AllocationFailed;
    }
    if flags & code::span::WRITTEN == 0 || end == U || end <= begin {
        return SpanDisposition::Unmatched;
    }
    if parent != 0 && invocation != 0 && invocation != U {
        return SpanDisposition::OwnerCandidate;
    }
    if writer != U && flags & code::span::CALLER_VERIFIED != 0 {
        return SpanDisposition::WriterOnly;
    }
    SpanDisposition::Unmatched
}

/// Translate a complete destination interval through one verified Copy row.
/// L3 must first check lifetime, order, and uniqueness of the edge.
pub(crate) fn copy_origin(row: &Row, epoch: u64, begin: u64, end: u64) -> Option<(u64, u64, u64)> {
    let [source, from_epoch, destination, to_epoch, bytes, op, _, _] = row.w;
    if row.tag != Tag::Copy as u16 || op != code::copy::TRANSLATE
        || [source, from_epoch, destination, to_epoch, bytes, begin, end].contains(&U)
        || from_epoch == 0 || to_epoch == 0 || to_epoch != epoch || begin >= end
    {
        return None;
    }
    let source_end = source.checked_add(bytes)?;
    let destination_end = destination.checked_add(bytes)?;
    if source_end == U || destination_end == U || begin < destination || end > destination_end {
        return None;
    }
    Some((from_epoch, source.checked_add(begin - destination)?, source.checked_add(end - destination)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_pass_upper_caller_walker_crosses_either_host_stack_placement() {
        use crate::hle::libs::fiber;

        let image = TitleCalls { base: 0, end: 0, calls: Vec::new() };
        let (_, results) = fiber::test_hook_stacks(|on_host| {
            if !on_host { return [0; 2]; }
            let (low, high) = fiber::test_hook_host_bounds();
            [high, low.saturating_sub(0x10000)].map(|floor| {
                let mut witness = CallerWitness::unknown();
                fiber::test_with_deallocation_stack(floor, || {
                    collect_callers(&image, None, &mut witness);
                });
                witness.steps
            })
        });
        assert!(results[0] > 0, "walker did not enter its host frames");
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn different_invocation_reusing_worker_and_slot_keeps_no_owner() {
        let stack = ObserveStack { fiber: 0, generation: U, low: 0x8000, high: 0xb000, worker: 12, saved_guest_rsp: U };
        let slot = 0x9000;
        let walk = 0xa1f290;
        let import = 0x7000;
        let calls = [
            CallSite { ret: 0x105, target: walk, code: CodeBytes::new(0x100, &[0; 5]), slot: None, thunk: None },
            CallSite { ret: 0x205, target: import, code: CodeBytes::new(0x200, &[0; 5]), slot: None, thunk: None },
        ];
        let old = [walk, stack.token(), 5, slot, slot, 0x100, U, U];
        assert!(call_site(&calls, 0x105, Some(old[0])).is_some());
        assert!(call_site(&calls, 0x205, Some(old[0])).is_none());
        let call = call_site(&calls, 0x205, Some(import)).unwrap();
        let later = CallerWitness {
            stack, writer_rva: call.code.start,
            slots: [ReturnSlot { slot, rva: 0x205 }, UNKNOWN_SLOT, UNKNOWN_SLOT],
            count: 1, steps: 1, ticks: 1,
        };
        assert_eq!(later.stack.token(), old[1]);
        assert_eq!(later.slots[0].slot, old[4]);
        let (parent, span) = later.span(0xc000, 0xd000, 0xd010, code::kind::DRAW, true);
        assert_eq!(parent, 0);
        assert_eq!(span[6], U);
        assert_eq!(span_disposition(parent, &span), SpanDisposition::WriterOnly);
    }

    #[test]
    fn copy_translation_requires_matching_epoch_and_full_range() {
        let mut edge = Row { tick: 0, id: 1, parent: 0, w: [0x100, 10, 0x800, 11, 0x40, code::copy::TRANSLATE, U, U],
            epoch: 1, tag: Tag::Copy as u16, writer: 0 };
        assert_eq!(copy_origin(&edge, 11, 0x810, 0x840), Some((10, 0x110, 0x140)));
        assert_eq!(copy_origin(&edge, 10, 0x810, 0x840), None);
        assert_eq!(copy_origin(&edge, 11, 0x810, 0x844), None);
        edge.w[1] = U;
        assert_eq!(copy_origin(&edge, 11, 0x810, 0x840), None);
    }
}
