//! Family 1 walk packets. A producer writes its open slot; acceptance claims closed slots.
use std::cell::UnsafeCell;
use std::fmt::Write as _;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicUsize, AtomicU64, Ordering::*};

use super::readers::pool::DemandZero;

// NP10-REPORT.md:10749: peak 200 members, 512 slots (2.56x).
const MEMBERS: usize = 512;
// WD-WALKPACKET.md section 5: 31 walks per flip in all, held at most two flips.
// Bound 62 per producer, 256 slots (4.13x).
const PENDING: usize = 256;
// DIAG-NP10-HANDOVER.md section 4: 13 job threads. Allow three other walk
// threads for the sizing bound of 16; 64 producer slots (4x).
const PRODUCERS: usize = 64;
// span.rs MAX_SUBMIT_ENTRIES: the old bound of 64 was exceeded in round 10.
// Use 1024 entries (16x the old bound) and print the observed high water.
const SUBMISSION_ENTRIES: usize = 1024;

const FREE: u8 = 0;
const OPEN: u8 = 1;
const CLOSED: u8 = 2;
const CLAIMED: u8 = 3;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Bounds {
    begin: u64,
    end: u64,
    cursor: u64,
    ceiling: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Member {
    draw: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Walk {
    epoch: u64,
    serial: u64,
    producer: u64,
    caller_rva: u32,
    frame: u64,
    cb: u64,
    encoder: u64,
    bounds: Bounds,
    span_end: u64,
    hash: u64,
    count: usize,
}

struct Slot {
    state: AtomicU8,
    walk: UnsafeCell<MaybeUninit<Walk>>,
    members: UnsafeCell<[MaybeUninit<Member>; MEMBERS]>,
}

// OPEN has one producer, CLOSED is immutable until claimed with one CAS,
// and CLAIMED has one consumer. No payload is read from a FREE slot.
unsafe impl Sync for Slot {}

struct Cap {
    hits: AtomicU64,
    peak: AtomicUsize,
}

impl Cap {
    const fn new() -> Self {
        Self { hits: AtomicU64::new(0), peak: AtomicUsize::new(0) }
    }

    fn see(&self, count: usize) { self.peak.fetch_max(count, Relaxed); }
    fn hit(&self) { self.hits.fetch_add(1, Relaxed); }

    fn render(&self, out: &mut String, label: &str, table: &str, size: usize) {
        let hits = self.hits.load(Relaxed);
        let high_water = self.peak.load(Relaxed);
        let _ = writeln!(out, "NPASS PACKET_CAP label={label} table={table} size={size} hits={hits} high_water={high_water}");
    }

    fn reset(&self) {
        self.hits.store(0, Relaxed);
        self.peak.store(0, Relaxed);
    }
}

// TRACE-PASS-SETUP.md section 3. These are title inputs, frozen on the producer.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
struct Owner {
    format: u8,
    kind: u8,
    usage: u8,
    aa: u8,
    flags: u8,
    stencil_present: u8,
    pad: [u8; 2],
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
struct Raster {
    mode: u32,
    cull: u32,
    bias0: u32,
    bias1: u32,
    ret_rva: u32,
    serial_lo: u32,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
struct PassSlot {
    serial: u64,
    encoder: u64,
    bind_rva: u32,
    valid: u32,
    colours: [u64; 8],
    depth: u64,
    set_flags: u32,
    pad0: u32,
    owners: [Owner; 9],
    extent: [u32; 2],
    raster: [Raster; 3],
    ds_preset: u64,
    ds_reference: u8,
    pad1: [u8; 3],
    ds_ret_rva: u32,
    ds_serial_lo: u32,
    pad2: u32,
}

const _: () = {
    assert!(size_of::<PassSlot>() == 0x118);
    assert!(std::mem::offset_of!(PassSlot, colours) == 0x18);
    assert!(std::mem::offset_of!(PassSlot, depth) == 0x58);
    assert!(std::mem::offset_of!(PassSlot, set_flags) == 0x60);
    assert!(std::mem::offset_of!(PassSlot, owners) == 0x68);
    assert!(std::mem::offset_of!(PassSlot, extent) == 0xb0);
    assert!(std::mem::offset_of!(PassSlot, raster) == 0xb8);
    assert!(std::mem::offset_of!(PassSlot, ds_preset) == 0x100);
    assert!(std::mem::offset_of!(PassSlot, ds_reference) == 0x108);
    assert!(std::mem::offset_of!(PassSlot, ds_ret_rva) == 0x10c);
    assert!(std::mem::offset_of!(PassSlot, ds_serial_lo) == 0x110);
};

const SPOT: u32 = 0xa12ed6;
const CASCADE: u32 = 0xa136ed;
const CASCADE_ALT: u32 = 0xa137fb;

const BIND: u64 = 0x912080;
const CONSTRUCT_RASTER: u64 = 0x902357;
const PRESET: u64 = 0x911ab0;

static ACTIVE: AtomicU64 = AtomicU64::new(0);
const PRESET_SWITCH: u64 = 1 << 63;

fn epoch() -> u64 { ACTIVE.load(Relaxed) & !PRESET_SWITCH }

pub(super) fn setup_wanted(rva: u64, epoch: u64) -> bool {
    let active = ACTIVE.load(Relaxed);
    epoch != 0 && active & !PRESET_SWITCH == epoch
        && (matches!(rva, BIND | CONSTRUCT_RASTER) || rva == PRESET && active & PRESET_SWITCH != 0)
}

fn title_rva(memory: &Memory, rsp: Option<u64>, image: u64) -> u32 {
    rsp.and_then(|rsp| memory.u64(rsp, 0))
        .and_then(|address| address.checked_sub(image))
        .and_then(|rva| u32::try_from(rva).ok()).unwrap_or(0)
}

fn capture_bind(
    pass: &mut PassSlot, memory: &Memory, encoder: u64, caller: u32, set: u64,
) {
    *pass = PassSlot { serial: pass.serial.wrapping_add(1), encoder, bind_rva: caller, ..Default::default() };
    let Some(bytes) = memory.read::<80>(set, 0) else { return };
    for (i, owner) in pass.colours.iter_mut().enumerate() { *owner = qword(&bytes, i * 8); }
    pass.depth = qword(&bytes, 0x40);
    pass.set_flags = dword(&bytes, 0x48);
    for (i, address) in pass.colours.into_iter().chain([pass.depth]).enumerate() {
        if address == 0 { continue; }
        let Some([format, kind, usage, aa, flags]) = memory.read::<5>(address, 0x60) else { return; };
        let stencil_present = if i == 8 {
            let Some(stencil) = memory.u64(address, 0xa0) else { return; };
            u8::from(stencil != 0)
        } else { 0 };
        pass.owners[i] = Owner { format, kind, usage, aa, flags, stencil_present, pad: [0; 2] };
    }
    let target = pass.colours.into_iter().zip(pass.owners)
        .find_map(|(owner, info)| (owner != 0 && info.usage | 2 == 3).then_some(owner))
        .unwrap_or(pass.depth);
    if target != 0 {
        let Some(extent) = memory.read::<8>(target, 0x264) else { return; };
        pass.extent = [dword(&extent, 0), dword(&extent, 4)];
    }
    pass.valid = 1;
}

pub(super) fn capture_setup(
    site: u64, encoder: u64, second: u64, third: u64, rsp: Option<u64>, bias: Option<[u32; 2]>, tag: u64,
) {
    if !setup_wanted(site, tag) { return; }
    let Some(pool) = POOL.get() else { return; };
    let Some(producer) = super::span::producer() else { return; };
    let memory = Memory::current();
    let image = crate::jobidle::image_base();
    let caller = title_rva(&memory, rsp, image);
    pool.producer(producer, site == BIND, |_, state| {
        if state.pass_epoch != tag {
            state.pass_epoch = tag;
            state.pass.valid = 0;
        }
        let pass = &mut state.pass;
        match site {
            BIND => capture_bind(pass, &memory, encoder, caller, second),
            CONSTRUCT_RASTER if (third as u32) < 3 => {
                let Some([bias0, bias1]) = bias else { return; };
                let k = (third & 3) as usize;
                pass.raster[k] = Raster {
                    mode: second as u32, cull: third as u32, bias0, bias1,
                    ret_rva: caller, serial_lo: pass.serial as u32,
                };
                pass.valid |= 2 << k;
            }
            PRESET if matches!(caller, 0xa13001 | 0xa13f94) && encoder == pass.encoder => {
                pass.ds_preset = second;
                pass.ds_reference = third as u8;
                pass.ds_ret_rva = caller;
                pass.ds_serial_lo = pass.serial as u32;
                pass.valid |= 16;
            }
            _ => {}
        }
    });
}

struct Memory {
    mapping: u64,
}

impl Memory {
    fn current() -> Self { Self { mapping: crate::mem::MAP_GEN.load(Acquire) } }

    fn copy(&self, address: u64, bytes: &mut [u8]) -> Option<()> {
        crate::mem::copy_checked_walk(address, bytes, self.mapping).ok()
    }

    fn read<const N: usize>(&self, base: u64, offset: u64) -> Option<[u8; N]> {
        if base == 0 { return None; }
        let mut bytes = [0; N];
        self.copy(base.checked_add(offset)?, &mut bytes)?;
        Some(bytes)
    }

    fn u64(&self, base: u64, offset: u64) -> Option<u64> {
        self.read(base, offset).map(u64::from_le_bytes)
    }
}

fn dword(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn qword(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[derive(Default)]
struct ProducerState {
    pass_epoch: u64,
    pass: PassSlot,
    open: Option<usize>,
    next: usize,
    serial: u64,
}

struct Producer {
    owner: AtomicU64,
    busy: AtomicU8,
    pending: AtomicUsize,
    retired: AtomicU8,
    data: UnsafeCell<ProducerState>,
}

impl Producer {
    fn new() -> Self {
        Self {
            owner: AtomicU64::new(0), busy: AtomicU8::new(0), pending: AtomicUsize::new(0),
            retired: AtomicU8::new(0), data: UnsafeCell::new(ProducerState::default()),
        }
    }

    fn claim(&self) -> Option<ProducerClaim<'_>> {
        self.busy.compare_exchange(0, 1, Acquire, Relaxed).ok()?;
        Some(ProducerClaim(self))
    }
}

// Producer metadata is only accessed with its own bounded atomic claim.
// Acceptance uses a separate claim on individual immutable packet slots.
unsafe impl Sync for Producer {}

struct ProducerClaim<'a>(&'a Producer);

impl ProducerClaim<'_> {
    fn state(&mut self) -> &mut ProducerState {
        unsafe { &mut *self.0.data.get() }
    }
}

impl Drop for ProducerClaim<'_> {
    fn drop(&mut self) { self.0.busy.store(0, Release); }
}

struct Pool {
    producers: Box<[Producer]>,
    slots: DemandZero<Slot>,
    producer_cap: Cap,
    pending_cap: Cap,
    member_cap: Cap,
    submission_cap: Cap,
    live_producers: AtomicUsize,
}

impl Pool {
    fn new() -> Self {
        Self {
            producers: (0..PRODUCERS).map(|_| Producer::new()).collect(),
            // The atomic state is zero (FREE), and both payloads are MaybeUninit.
            slots: unsafe { DemandZero::new(PRODUCERS * PENDING) },
            producer_cap: Cap::new(), pending_cap: Cap::new(), member_cap: Cap::new(),
            submission_cap: Cap::new(), live_producers: AtomicUsize::new(0),
        }
    }

    fn bytes(&self) -> usize {
        self.producers.len() * size_of::<Producer>() + self.slots.len() * size_of::<Slot>() + size_of::<Self>()
    }

    fn producer_index(&self, who: u64, enroll: bool) -> Option<usize> {
        let start = who as usize % self.producers.len();
        if let Some(index) = self.find_producer(who, start) { return Some(index); }
        if !enroll || who == 0 { return None; }
        for step in 0..self.producers.len() {
            let index = (start + step) % self.producers.len();
            let producer = &self.producers[index];
            if producer.owner.load(Relaxed) != 0 { continue; }
            let Some(mut claim) = producer.claim() else { continue; };
            if producer.owner.load(Relaxed) != 0 { continue; }
            *claim.state() = ProducerState::default();
            producer.retired.store(0, Relaxed);
            self.producer_cap.see(self.live_producers.fetch_add(1, Relaxed) + 1);
            producer.owner.store(who, Release);
            return Some(index);
        }
        self.producer_cap.hit();
        None
    }

    fn find_producer(&self, who: u64, start: usize) -> Option<usize> {
        (0..self.producers.len()).map(|step| (start + step) % self.producers.len())
            .find(|&index| who != 0 && self.producers[index].owner.load(Acquire) == who)
    }

    fn producer<T>(&self, who: u64, enroll: bool, run: impl FnOnce(usize, &mut ProducerState) -> T) -> Option<T> {
        let index = self.producer_index(who, enroll)?;
        let producer = &self.producers[index];
        let mut guard = producer.claim()?;
        if producer.owner.load(Relaxed) != who || producer.retired.load(Relaxed) != 0 { return None; }
        Some(run(index, guard.state()))
    }

    fn reserve(&self, index: usize, producer: &mut ProducerState, mut walk: Walk) -> Option<usize> {
        if producer.open.is_some() { return None; }
        for step in 0..PENDING {
            let offset = (producer.next + step) % PENDING;
            let id = index * PENDING + offset;
            let slot = &self.slots[id];
            if slot.state.load(Relaxed) != FREE
                || slot.state.compare_exchange(FREE, OPEN, Acquire, Relaxed).is_err()
            {
                continue;
            }
            self.pending_cap.see(self.producers[index].pending.fetch_add(1, Relaxed) + 1);
            producer.next = (offset + 1) % PENDING;
            producer.serial = producer.serial.wrapping_add(1);
            walk.serial = producer.serial;
            unsafe { (*slot.walk.get()).write(walk); }
            producer.open = Some(id);
            return Some(id);
        }
        self.pending_cap.hit();
        None
    }

    fn append(&self, id: usize, member: Member) -> bool {
        let slot = &self.slots[id];
        // Called only with the producer claim and its current open slot.
        let walk = unsafe { (*slot.walk.get()).assume_init_mut() };
        if walk.count >= MEMBERS {
            if walk.count == MEMBERS { self.member_cap.hit(); }
            walk.count += 1;
            self.member_cap.see(walk.count);
            return false;
        }
        unsafe { (&mut *slot.members.get())[walk.count].write(member); }
        walk.count += 1;
        self.member_cap.see(walk.count);
        true
    }

    fn close(&self, id: usize) { self.slots[id].state.store(CLOSED, Release); }

    fn release(&self, id: usize) {
        let index = id / PENDING;
        self.slots[id].state.store(FREE, Release);
        let producer = &self.producers[index];
        if producer.pending.fetch_sub(1, AcqRel) == 1 && producer.retired.load(Acquire) != 0 {
            self.release_producer(index);
        }
    }

    fn release_producer(&self, index: usize) {
        let producer = &self.producers[index];
        let Some(_guard) = producer.claim() else { return; };
        if producer.retired.load(Relaxed) != 0 && producer.pending.load(Acquire) == 0
            && producer.owner.swap(0, Release) != 0
        {
            self.live_producers.fetch_sub(1, Relaxed);
        }
    }

    fn caps(&self, out: &mut String, label: &str) {
        self.producer_cap.render(out, label, "producers", PRODUCERS);
        self.pending_cap.render(out, label, "pending_per_producer", PENDING);
        self.member_cap.render(out, label, "members_per_walk", MEMBERS);
        self.submission_cap.render(out, label, "submission_entries", SUBMISSION_ENTRIES);
    }
}

static POOL: OnceLock<Pool> = OnceLock::new();

pub(super) fn install() -> usize { POOL.get_or_init(Pool::new).bytes() }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_producer_ring_reports_cap_and_keeps_earlier_walks() {
        let pool = Pool::new();
        let who = 3;
        for draw in 1..=PENDING {
            pool.producer(who, true, |index, producer| {
                let id = pool.reserve(index, producer, Walk { producer: who, ..Default::default() }).unwrap();
                assert!(pool.append(id, Member { draw: draw as u64 }));
                producer.open = None;
                pool.close(id);
            }).unwrap();
        }
        pool.producer(who, false, |index, producer| {
            assert_eq!(pool.reserve(index, producer, Walk::default()), None);
            let first = index * PENDING;
            assert_eq!(pool.slots[first].state.load(Acquire), CLOSED);
            assert_eq!(unsafe { (*pool.slots[first].members.get())[0].assume_init_ref().draw }, 1);
            pool.release(first);
            assert!(pool.reserve(index, producer, Walk::default()).is_some());
        }).unwrap();
        let mut text = String::new();
        pool.caps(&mut text, "K");
        assert!(text.contains("table=pending_per_producer size=256 hits=1 high_water=256"));
        assert!(text.contains("table=producers size=64 hits=0 high_water=1"));
    }
}
