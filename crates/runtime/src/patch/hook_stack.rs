//! Stack guard measurements for prepared native-pass test windows.

use std::fmt::Write;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::Acquire, Ordering::Release};

use iced_x86::code_asm::*;

use crate::hle::libs::fiber::{OBJ_ALT_BASE, OBJ_ALT_TOP};

static SITES: AtomicPtr<Site> = AtomicPtr::new(std::ptr::null_mut());
static ACTIVE: AtomicU32 = AtomicU32::new(0);

pub(super) struct Site {
    rva: u64,
    hits: AtomicU64,
    minimum: AtomicU64,
    on_guest: AtomicU64,
    next: AtomicPtr<Site>,
}

impl Site {
    pub(super) fn new(rva: u64) -> Box<Self> {
        Box::new(Self {
            rva,
            hits: AtomicU64::new(0),
            minimum: AtomicU64::new(0),
            on_guest: AtomicU64::new(0),
            next: AtomicPtr::new(std::ptr::null_mut()),
        })
    }

    // Install at load time, before the trampoline can execute. The generated
    // code embeds this address, so it stays valid for the process lifetime.
    pub(super) fn install(site: Box<Self>) {
        let site = Box::leak(site);
        let address = site as *mut Self;
        let _ = SITES.fetch_update(Release, Relaxed, |head| {
            site.next.store(head, Relaxed);
            Some(address)
        });
    }

    fn reset(&self, epoch: u32) {
        let tag = u64::from(epoch) << 32;
        self.hits.store(tag, Relaxed);
        self.on_guest.store(tag, Relaxed);
        // Reverse the epoch for a minimum so a late hit cannot change a
        // newer window. A virgin minimum means at least 4 GiB of headroom.
        self.minimum.store((u64::from(!epoch) << 32) | u64::from(u32::MAX), Relaxed);
    }

    fn snapshot(&self, epoch: u32) -> (u32, u32, u32) {
        let count = |cell: &AtomicU64| {
            let word = cell.load(Relaxed);
            if word >> 32 == u64::from(epoch) { word as u32 } else { 0 }
        };
        (count(&self.hits), self.minimum.load(Relaxed) as u32, count(&self.on_guest))
    }
}

fn sites() -> impl Iterator<Item = &'static Site> {
    let mut next = SITES.load(Acquire);
    std::iter::from_fn(move || {
        let site = unsafe { next.as_ref() }?;
        next = site.next.load(Relaxed);
        Some(site)
    })
}

pub(crate) fn arm(epoch: u32) {
    for site in sites() {
        site.reset(epoch);
    }
    ACTIVE.store(epoch, Release);
}

pub(crate) fn stop() {
    ACTIVE.store(0, Release);
}

pub(crate) fn render(out: &mut String, label: &str, epoch: u32) {
    let mut site_count = 0;
    let mut min_free = u32::MAX;
    let mut guest_calls = 0_u64;
    for site in sites() {
        let (hits, minimum, on_guest) = site.snapshot(epoch);
        guest_calls += u64::from(on_guest);
        if hits != 0 {
            site_count += 1;
            min_free = min_free.min(minimum);
            let _ = writeln!(out, "NPASS HOOKSTACK label={label} site={:#x} hits={hits} min_free_at_entry={minimum} host_depth_max=unavailable", site.rva);
        }
    }
    if site_count == 0 {
        min_free = 0;
    }
    let _ = writeln!(out, "NPASS HOOKSTACK_TOTAL label={label} sites={site_count} min_free_at_entry={min_free} on_guest_stack_calls={guest_calls}");
}

// RDX holds the exact entry headroom sampled before moving RSP. Commit the
// sample on the host, outside the diversion clock. This uses GPRs only.
pub(super) fn emit(a: &mut CodeAssembler, site: &Site) -> Result<(), IcedError> {
    let mut done = a.create_label();
    let mut minimum = a.create_label();
    let mut count = a.create_label();
    let mut on_guest = a.create_label();

    a.mov(r10, ACTIVE.as_ptr() as u64)?;
    a.mov(r10d, dword_ptr(r10))?;
    a.test(r10d, r10d)?;
    a.jz(done)?;

    a.mov(r8d, u32::MAX)?;
    a.cmp(rdx, r8)?;
    a.cmova(rdx, r8)?;
    a.mov(r8d, r10d)?;
    a.not(r8d)?;
    a.shl(r8, 32)?;
    a.or(rdx, r8)?;
    a.mov(r11, site.minimum.as_ptr() as u64)?;
    a.mov(rax, qword_ptr(r11))?;
    a.set_label(&mut minimum)?;
    a.cmp(rax, rdx)?;
    a.jbe(count)?;
    a.lock().cmpxchg(qword_ptr(r11), rdx)?;
    a.jne(minimum)?;

    a.set_label(&mut count)?;
    increment(a, &site.hits)?;

    // Verify the actual stack pointer, independently of the entry test.
    // A guest entry that never reached its host stack is a failed switch.
    a.cmp(rsp, qword_ptr(rbp + OBJ_ALT_BASE as i32))?;
    a.jb(on_guest)?;
    a.cmp(rsp, qword_ptr(rbp + OBJ_ALT_TOP as i32))?;
    a.jb(done)?;
    a.set_label(&mut on_guest)?;
    increment(a, &site.on_guest)?;
    a.nop()?; // Attach the increment's completion label before `done`.
    a.set_label(&mut done)
}

// Saturating relaxed increment for the epoch in R10D. An old invocation
// cannot increment a counter reset for a different report window.
fn increment(a: &mut CodeAssembler, cell: &AtomicU64) -> Result<(), IcedError> {
    let mut retry = a.create_label();
    let mut done = a.create_label();
    a.mov(r11, cell.as_ptr() as u64)?;
    a.mov(rax, qword_ptr(r11))?;
    a.set_label(&mut retry)?;
    a.mov(r8, rax)?;
    a.shr(r8, 32)?;
    a.cmp(r8d, r10d)?;
    a.jne(done)?;
    a.cmp(eax, -1)?;
    a.je(done)?;
    a.lea(r8, ptr(rax + 1))?;
    a.lock().cmpxchg(qword_ptr(r11), r8)?;
    a.jne(retry)?;
    a.set_label(&mut done)
}
