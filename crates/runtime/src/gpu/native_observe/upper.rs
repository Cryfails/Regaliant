//! Bounded scalar evidence from the title's upper command sites.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Tag, U, code, emit, emit_history, words};

static INVOCATION: AtomicU64 = AtomicU64::new(1);

// The gate restores its two temporary pushes before saving the usual bank.
// push rsp saves the value after the red zone and eleven saved registers.
pub(crate) fn site_rsp(saved: u64) -> Option<u64> {
    saved.checked_add(0x80 + 11 * 8)
}

pub(crate) fn invocation(site: u64, saved_rsp: u64, entry: bool, ctx: u64, frame: u64, history: bool) -> u64 {
    let rsp = site_rsp(saved_rsp).unwrap_or(U);
    let emit_root = if history { emit_history } else { emit };
    let id = emit_root(Tag::Upper, 0, [
        site, U, INVOCATION.fetch_add(1, Relaxed), if entry { rsp } else { U }, U, U, ctx, frame,
    ]);
    if id != 0 && !entry {
        words(id, code::words::SITE_STACK, &[rsp]);
    }
    id
}

pub(crate) fn gap(parent: u64, site: u64, reason: u64, count: u64) {
    if parent != 0 && count != 0 {
        emit(Tag::Gap, parent, [reason, site, U, U, U, U, U, count]);
    }
}

pub(crate) fn missing(parent: u64, site: u64, fields: &[u64]) {
    gap(parent, site, code::upper::MISSING_FIELD, fields.iter().filter(|&&v| v == U).count() as u64);
}

pub(crate) fn read<const N: usize>(addr: u64, offset: i64) -> Option<[u8; N]> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Memory::{
        MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let start = addr.checked_add_signed(offset)?;
    let end = start.checked_add(N as u64)?;
    if addr < 0x10000 || addr == U || start < 0x10000 || N == 0 || N > 16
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
    let mut bytes = [0; N];
    let mut got = 0;
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), start as *const _, bytes.as_mut_ptr().cast(), N, &mut got) };
    (ok != 0 && got == N).then_some(bytes)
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

pub(crate) fn pair32(addr: u64, offset: i64) -> (u64, u64) {
    read(addr, offset).map(u64::from_le_bytes)
        .map_or((U, U), |v| (u64::from(v as u32), v >> 32))
}
