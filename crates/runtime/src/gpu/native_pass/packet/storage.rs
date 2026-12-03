//! Committed chunks owned by the packet descriptor until its last release.

use std::cell::UnsafeCell;
use std::cmp::Ordering as Cmp;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

use super::{Member, Run};
use super::super::readers::pool::DemandZero;

pub(super) const WIDTH: usize = 32;
// WD-CHUNKS bounds whole-window demand by 7,246 and 7,300 chunks.
// The bank has at least 40% margin even if every captured walk is held.
pub(in crate::gpu::native_pass) const CHUNKS: usize = 10_240;
const STRIPES: usize = 64;
const STRIPE: usize = 160;
const GROUPS: usize = 80;
const GROUP: usize = 128;
type Id = u16;

const _: () = {
    assert!(GROUPS * GROUP == CHUNKS && CHUNKS == STRIPES * STRIPE);
    assert!(CHUNKS < u16::MAX as usize && CHUNKS * WIDTH <= u32::MAX as usize);
    assert!(size_of::<Member>() == 112 && size_of::<Run>() == 280);
    assert!(size_of::<Chunk>() == 13_096 && CHUNKS * size_of::<Chunk>() == 134_103_040);
};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RunRef {
    ordinal: u32,
    cell: u32,
}

fn cell(id: Id, offset: usize) -> u32 { ((id as usize - 1) * WIDTH + offset) as u32 }
fn split(cell: u32) -> (Id, usize) {
    let cell = cell as usize;
    ((cell / WIDTH + 1) as Id, cell % WIDTH)
}

#[repr(C)]
struct Chunk {
    members: UnsafeCell<[MaybeUninit<Member>; WIDTH]>,
    runs: UnsafeCell<[MaybeUninit<Run>; WIDTH]>,
    groups: UnsafeCell<[Id; GROUPS]>,
    directory: UnsafeCell<[Id; GROUP]>,
    settle: UnsafeCell<[u32; WIDTH]>,
    next: UnsafeCell<u32>,
}

// The bitmap grants ownership until the exclusive return. An initialized
// chain becomes shared only through its descriptor's publication.
unsafe impl Sync for Chunk {}

pub(in crate::gpu::native_pass) struct FreeChunks {
    bits: [[AtomicU64; 3]; STRIPES],
    credit: AtomicUsize,
}

impl FreeChunks {
    pub(in crate::gpu::native_pass) fn new(n: usize) -> Self {
        assert!(n <= CHUNKS);
        Self {
            bits: std::array::from_fn(|stripe| std::array::from_fn(|word| {
                let count = n.saturating_sub(stripe * STRIPE + word * 64).min((STRIPE - word * 64).min(64));
                AtomicU64::new(if count == 0 { 0 } else { u64::MAX >> (64 - count) })
            })),
            credit: AtomicUsize::new(n),
        }
    }

    pub(in crate::gpu::native_pass) fn take(&self, home: usize) -> Option<Id> {
        self.take_noted(home, || {})
    }

    fn take_noted(&self, home: usize, reserved: impl FnOnce()) -> Option<Id> {
        self.credit.fetch_update(Acquire, Relaxed, |n| n.checked_sub(1)).ok()?;
        reserved();
        // A credit guarantees a free bit. Account for other concurrent clears.
        loop {
            for distance in 0..STRIPES {
                let stripe = (home + distance) % STRIPES;
                for (word, bits) in self.bits[stripe].iter().enumerate() {
                    let mut seen = bits.load(Relaxed);
                    while seen != 0 {
                        let bit = seen.trailing_zeros() as usize;
                        let mask = 1 << bit;
                        seen = bits.fetch_and(!mask, Acquire);
                        if seen & mask != 0 { return Some((stripe * STRIPE + word * 64 + bit + 1) as Id); }
                    }
                }
            }
        }
    }

    pub(in crate::gpu::native_pass) fn put(&self, id: Id) {
        let id = id as usize - 1;
        let local = id % STRIPE;
        let bit = 1 << (local % 64);
        let old = self.bits[id / STRIPE][local / 64].fetch_or(bit, Release);
        debug_assert_eq!(old & bit, 0);
        self.credit.fetch_add(1, Release);
    }
}

pub(super) struct Bank {
    chunks: DemandZero<Chunk>,
    free: FreeChunks,
}

impl Bank {
    pub(super) fn new(count: usize) -> Result<Self, &'static str> {
        // The links and directories may start at zero. The payloads start uninitialized.
        let chunks = unsafe { DemandZero::try_new(count) }.ok_or("npass packet chunk bank allocation failed")?;
        Ok(Self { chunks, free: FreeChunks::new(count) })
    }

    pub(super) fn count(&self) -> usize { self.chunks.len() }
    pub(super) fn bytes(&self) -> usize { size_of_val(&*self.chunks) }

    #[cfg(test)]
    pub(super) fn available(&self) -> usize { self.free.credit.load(Acquire) }

    #[cfg(test)]
    pub(super) fn reuse_pair(&self) -> [u16; 2] {
        let ids = std::array::from_fn(|_| self.free.take(0).unwrap());
        assert!(self.free.take(0).is_none());
        for id in ids { self.free.put(id); }
        ids
    }
    fn chunk(&self, id: Id) -> &Chunk { &self.chunks[id as usize - 1] }
    fn next(&self, id: Id) -> Id { unsafe { *self.chunk(id).next.get() as Id } }

    fn locate(&self, chain: Chain, ordinal: usize) -> Id {
        let q = ordinal / WIDTH;
        let group = unsafe { (&*self.chunk(chain.first).groups.get())[q / GROUP] };
        unsafe { (&*self.chunk(group).directory.get())[q % GROUP] }
    }

    /// The caller exclusively owns this unpublished chain.
    pub(super) unsafe fn writer<'a>(&'a self, chain: &'a mut Chain, home: usize) -> Writer<'a> {
        Writer { bank: self, chain, home }
    }

    /// The caller pins the initialized prefix for the lifetime of this view.
    pub(super) unsafe fn view(&self, chain: Chain, len: usize, runs: usize) -> MemberView<'_> {
        MemberView { bank: self, chain, len, runs }
    }

    /// The acceptor exclusively owns the initialized prefix until publication.
    pub(super) unsafe fn accept(&self, chain: Chain, len: usize, runs: usize) -> Accept<'_> {
        Accept { view: unsafe { self.view(chain, len, runs) } }
    }

    /// The last owner detaches once and reads next before freeing each chunk.
    pub(super) unsafe fn release(&self, chain: &mut Chain, mut len: usize, mut runs: usize, mut note: impl FnMut()) {
        let mut id = std::mem::take(chain).first;
        while id != 0 {
            let chunk = self.chunk(id);
            let next = self.next(id);
            let (members, run_cells) = (len.min(WIDTH), runs.min(WIDTH));
            unsafe {
                for member in &mut (&mut *chunk.members.get())[..members] { member.assume_init_drop(); }
                for run in &mut (&mut *chunk.runs.get())[..run_cells] { run.assume_init_drop(); }
            }
            len -= members;
            runs -= run_cells;
            note();
            self.free.put(id);
            id = next;
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Chain { first: Id, tail: Id, run_tail: Id }

pub(super) struct Writer<'a> { bank: &'a Bank, chain: &'a mut Chain, home: usize }

impl Writer<'_> {
    pub(super) fn ensure_room(&mut self, ordinal: usize, reserved: impl FnOnce()) -> bool {
        if ordinal % WIDTH != 0 { return true; }
        let Some(id) = self.bank.free.take_noted(self.home, reserved) else { return false; };
        unsafe { *self.bank.chunk(id).next.get() = 0; }
        if self.chain.first == 0 { self.chain.first = id; }
        if self.chain.tail != 0 { unsafe { *self.bank.chunk(self.chain.tail).next.get() = u32::from(id); } }
        self.chain.tail = id;
        let q = ordinal / WIDTH;
        let head = self.bank.chunk(self.chain.first);
        if q % GROUP == 0 { unsafe { (&mut *head.groups.get())[q / GROUP] = id; } }
        let leader = unsafe { (&*head.groups.get())[q / GROUP] };
        unsafe { (&mut *self.bank.chunk(leader).directory.get())[q % GROUP] = id; }
        true
    }

    pub(super) fn push_run(&mut self, ordinal: usize, value: Run) -> RunRef {
        let offset = ordinal % WIDTH;
        if offset == 0 { self.chain.run_tail = self.bank.locate(*self.chain, ordinal); }
        let id = self.chain.run_tail;
        unsafe { (&mut *self.bank.chunk(id).runs.get())[offset].write(value); }
        RunRef { ordinal: ordinal as u32, cell: cell(id, offset) }
    }

    pub(super) fn push_member(&mut self, ordinal: usize, value: Member) {
        unsafe { (&mut *self.bank.chunk(self.chain.tail).members.get())[ordinal % WIDTH].write(value); }
    }
}

#[derive(Clone, Copy)]
pub(super) struct MemberView<'a> { bank: &'a Bank, chain: Chain, len: usize, runs: usize }

impl<'a> MemberView<'a> {
    pub(super) fn len(self) -> usize { self.len }
    pub(super) fn handle(self, i: usize) -> Option<u32> {
        (i < self.len).then(|| cell(self.bank.locate(self.chain, i), i % WIDTH))
    }
    pub(super) fn member(self, i: usize) -> Option<&'a Member> {
        Some(unsafe { self.physical(self.handle(i)?) })
    }
    /// The cached handle belongs to this pinned chain and initialized ordinal.
    pub(super) unsafe fn physical(self, handle: u32) -> &'a Member {
        let (id, offset) = split(handle);
        unsafe { (&*self.bank.chunk(id).members.get())[offset].assume_init_ref() }
    }
    pub(super) fn run(self, i: usize) -> Option<&'a Run> {
        if i >= self.runs { return None; }
        let id = self.bank.locate(self.chain, i);
        Some(unsafe { (&*self.bank.chunk(id).runs.get())[i % WIDTH].assume_init_ref() })
    }
    pub(super) fn run_of(self, member: &Member) -> Option<&'a Run> {
        if self.run_ordinal(member) >= self.runs { return None; }
        let (id, offset) = split(member.run.cell);
        Some(unsafe { (&*self.bank.chunk(id).runs.get())[offset].assume_init_ref() })
    }
    pub(super) fn run_ordinal(self, member: &Member) -> usize { member.run.ordinal as usize }

    pub(super) fn members(self) -> Members<'a> { self.members_from(0) }
    pub(super) fn handles(self) -> impl Iterator<Item = u32> + use<'a> {
        let mut cursor = self.members();
        std::iter::from_fn(move || cursor.next_cell().map(|(id, offset)| cell(id, offset)))
    }
    pub(super) fn members_from(self, first: usize) -> Members<'a> {
        let left = self.len.saturating_sub(first);
        let id = if left == 0 { 0 } else { self.bank.locate(self.chain, first) };
        Members { bank: self.bank, left, id, offset: first % WIDTH }
    }
    pub(super) fn runs(self) -> impl Iterator<Item = &'a Run> {
        let mut id = self.chain.first;
        let mut offset = 0;
        (0..self.runs).map(move |_| {
            let run = unsafe { (&*self.bank.chunk(id).runs.get())[offset].assume_init_ref() };
            offset += 1;
            if offset == WIDTH { offset = 0; id = self.bank.next(id); }
            run
        })
    }
    fn search(self, mut cmp: impl FnMut(&Member) -> Cmp) -> Result<usize, usize> {
        // Keep the slice search's comparison order and final probe.
        let mut size = self.len;
        if size == 0 { return Err(0); }
        let mut base = 0;
        while size > 1 {
            let half = size / 2;
            let mid = base + half;
            if cmp(self.member(mid).unwrap()) != Cmp::Greater { base = mid; }
            size -= half;
        }
        match cmp(self.member(base).unwrap()) {
            Cmp::Equal => Ok(base), Cmp::Less => Err(base + 1), Cmp::Greater => Err(base),
        }
    }
    pub(super) fn find_draw_by_key(self, at: u64, mut step: impl FnMut()) -> Result<usize, usize> {
        self.search(|member| { step(); member.draw.cmp(&at) })
    }
    pub(super) fn partition(self, mut before: impl FnMut(&Member) -> bool) -> usize {
        self.search(|member| if before(member) { Cmp::Less } else { Cmp::Greater }).unwrap_err()
    }
}

pub(super) struct Members<'a> { bank: &'a Bank, left: usize, id: Id, offset: usize }

impl Members<'_> {
    fn next_cell(&mut self) -> Option<(Id, usize)> {
        if self.left == 0 { return None; }
        let result = (self.id, self.offset);
        self.left -= 1;
        self.offset += 1;
        if self.offset == WIDTH { self.offset = 0; self.id = self.bank.next(self.id); }
        Some(result)
    }
}

impl<'a> Iterator for Members<'a> {
    type Item = &'a Member;
    fn next(&mut self) -> Option<Self::Item> {
        let (id, offset) = self.next_cell()?;
        Some(unsafe { (&*self.bank.chunk(id).members.get())[offset].assume_init_ref() })
    }
}

pub(super) struct Accept<'a> { view: MemberView<'a> }

impl<'a> Accept<'a> {
    pub(super) fn view(&self) -> MemberView<'_> { self.view }
    pub(super) fn handles(&self) -> impl Iterator<Item = u32> + use<'a> {
        self.view.handles()
    }
    pub(super) fn get(&self, handle: u32) -> &Member { unsafe { self.view.physical(handle) } }
    pub(super) fn get_mut(&mut self, handle: u32) -> &mut Member {
        let (id, offset) = split(handle);
        unsafe { (&mut *self.view.bank.chunk(id).members.get())[offset].assume_init_mut() }
    }
    pub(super) fn link(&self, handle: u32) -> u32 {
        let (id, offset) = split(handle);
        unsafe { (&*self.view.bank.chunk(id).settle.get())[offset] }
    }
    // Links store one-based physical handles. Zero terminates the list.
    pub(super) fn set_link(&mut self, handle: u32, next: u32) {
        let (id, offset) = split(handle);
        unsafe { (&mut *self.view.bank.chunk(id).settle.get())[offset] = next; }
    }
}
