//! The root call's own record: the bytes of the slots the title's root array pointed at, and the
//! material it selected, kept at the call of `+9819d0` (returning to `+ad8e38`).
//!
//! The slot words are staged by the title before that call and a later walk can reuse the memory,
//! so they are read at the call and nowhere else. A ring keeps them by ticket for the walk's close.
//! Nothing here proves the console's command processor saw the same bytes: this is a snapshot of
//! what the title held at the call. It is armed with the `stream_receipts` switch, like the stream
//! table of the same call.
//!
//! The extents are the bytes the title's programs are witnessed to read (`part.rs`
//! `witnessed_slot_bytes`): slot 1 up to `0x97c`, slot 8 up to `0x2d0`, and slot 4's material block
//! at the size the title's material gives. Slots 6 and 3 have no witnessed extent, so they stay
//! unreadable by name rather than being given one.

use std::sync::Mutex;

use super::super::game::TraceId;
use crate::gpu::native_pass::direct::record::ROOT_SLOTS;

pub(in crate::gpu::native_pass) const SLOTS: usize = ROOT_SLOTS.len();

const fn trace(reason: &'static str, next_rva: u32) -> TraceId {
    TraceId { reason, next_rva }
}

pub(super) const UNARMED: TraceId = trace("root_slots_unarmed", 0x9819d0);
pub(super) const ABSENT: TraceId = trace("root_slot_not_in_mask", 0x9819d0);
pub(super) const POINTER: TraceId = trace("root_slot_pointer_unread", 0x9819d0);
pub(super) const UNWITNESSED: TraceId = trace("root_slot_extent_unwitnessed", 0x9819d0);
pub(super) const MATERIAL_ADDRESS: TraceId = trace("root_slot_material_address_differs", 0x9819d0);
pub(in crate::gpu::native_pass) const OVER: TraceId = trace("root_slot_over_capacity", 0x9819d0);
pub(in crate::gpu::native_pass) const UNREAD: TraceId = trace("root_slot_bytes_unread", 0x9819d0);
pub(in crate::gpu::native_pass) const SUPERSEDED: TraceId = trace("root_slot_record_superseded", 0x9819d0);
pub(in crate::gpu::native_pass) const LOCKED: TraceId = trace("root_slot_log_unavailable", 0x9819d0);

/// How many bytes of a slot are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Extent {
    Bytes(u32),
    /// The title's material block size for this call.
    Material,
    Unwitnessed,
}

/// In `ROOT_SLOTS` order: bits 1, 4, 6, 8, 3.
pub(super) const EXTENTS: [Extent; SLOTS] =
    [Extent::Bytes(0x980), Extent::Material, Extent::Unwitnessed, Extent::Bytes(0x2d0), Extent::Unwitnessed];
pub(super) const MATERIAL_CAPACITY: u32 = 0x1000;

const ENTRIES: usize = 512;
/// Where each slot's bytes sit in a ring entry, and how many fit there.
const OFFSETS: [usize; SLOTS] = [0, 0x980, 0, 0x1980, 0];
const CAPACITY: [usize; SLOTS] = [0x980, MATERIAL_CAPACITY as usize, 0, 0x2d0, 0];
const ENTRY_BYTES: usize = 0x1980 + 0x2d0;

const _: () = {
    let mut i = 0;
    while i < SLOTS {
        if let Extent::Bytes(len) = EXTENTS[i] {
            assert!(len as usize <= CAPACITY[i]);
        }
        assert!(OFFSETS[i] + CAPACITY[i] <= ENTRY_BYTES);
        i += 1;
    }
};

/// One slot's place in game memory: the address the root array held and the bytes kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct SlotRef {
    pub(in crate::gpu::native_pass) address: u64,
    pub(in crate::gpu::native_pass) len: u32,
}

/// What the title held at one walk root call. A slot that could not be kept carries its trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct RootRecord {
    /// The material the walk frame selected.
    pub(in crate::gpu::native_pass) material: u64,
    /// The material's slot mask (`+0x3f4`).
    pub(in crate::gpu::native_pass) mask: u32,
    pub(in crate::gpu::native_pass) slots: [Result<SlotRef, TraceId>; SLOTS],
}

struct Ring {
    epoch: u64,
    next: u32,
    tickets: Vec<u64>,
    records: Vec<Option<RootRecord>>,
    bytes: Vec<u8>,
}

static RING: Mutex<Ring> = Mutex::new(Ring::new());

fn index(ticket: u64) -> Option<usize> {
    (ticket as u32).checked_sub(1).map(|n| n as usize % ENTRIES)
}

impl Ring {
    const fn new() -> Self {
        Self { epoch: 0, next: 0, tickets: Vec::new(), records: Vec::new(), bytes: Vec::new() }
    }

    fn keep(&mut self, epoch: u64, record: RootRecord, buffer: &[u8; ENTRY_BYTES]) -> Result<u64, TraceId> {
        if self.bytes.is_empty() {
            self.tickets = vec![0; ENTRIES];
            self.records = vec![None; ENTRIES];
            self.bytes = vec![0; ENTRIES * ENTRY_BYTES];
        }
        if epoch < self.epoch {
            return Err(SUPERSEDED);
        }
        if epoch > self.epoch {
            self.epoch = epoch;
            self.next = 0;
        }
        let ticket = (epoch << 32) | (u64::from(self.next) + 1);
        self.next = self.next.checked_add(1).ok_or(SUPERSEDED)?;
        let at = index(ticket).ok_or(SUPERSEDED)?;
        self.tickets[at] = ticket;
        self.records[at] = Some(record);
        self.bytes[at * ENTRY_BYTES..][..ENTRY_BYTES].copy_from_slice(buffer);
        Ok(ticket)
    }

    fn get(&self, ticket: u64, arena: &mut Vec<u8>) -> Result<(RootRecord, [usize; SLOTS]), TraceId> {
        let at = index(ticket).filter(|&at| self.tickets.get(at) == Some(&ticket)).ok_or(SUPERSEDED)?;
        let record = self.records[at].ok_or(SUPERSEDED)?;
        let entry = &self.bytes[at * ENTRY_BYTES..][..ENTRY_BYTES];
        let mut starts = [0; SLOTS];
        for (i, slot) in record.slots.iter().enumerate() {
            starts[i] = arena.len();
            if let Ok(at) = slot {
                arena.extend_from_slice(&entry[OFFSETS[i]..OFFSETS[i] + at.len as usize]);
            }
        }
        Ok((record, starts))
    }
}

/// Reads each planned slot into an entry image. A slot that cannot be read, or that does not fit
/// its capacity, keeps its own refusal.
fn read_slots(
    mut record: RootRecord,
    read: &mut dyn FnMut(u64, &mut [u8]) -> Option<()>,
) -> (RootRecord, [u8; ENTRY_BYTES]) {
    let mut buffer = [0u8; ENTRY_BYTES];
    for (i, slot) in record.slots.iter_mut().enumerate() {
        let Ok(at) = *slot else { continue };
        let len = at.len as usize;
        *slot = if len > CAPACITY[i] {
            Err(OVER)
        } else if read(at.address, &mut buffer[OFFSETS[i]..OFFSETS[i] + len]).is_some() {
            Ok(at)
        } else {
            Err(UNREAD)
        };
    }
    (record, buffer)
}

/// Reads each planned slot with `read` and keeps the record under a ticket. The call gets a ticket
/// even when some slots refused; each keeps its own trace.
pub(super) fn record(
    epoch: u64,
    record: RootRecord,
    read: &mut dyn FnMut(u64, &mut [u8]) -> Option<()>,
) -> Result<u64, TraceId> {
    let (record, buffer) = read_slots(record, read);
    RING.lock().map_err(|_| LOCKED)?.keep(epoch, record, &buffer)
}

/// The record under `ticket`, with each kept slot's bytes appended to `arena`; the starts are
/// offsets into it. A ticket whose entry the ring has since reused is superseded, never another
/// call's bytes.
pub(in crate::gpu::native_pass) fn take(ticket: u64, arena: &mut Vec<u8>) -> Result<(RootRecord, [usize; SLOTS]), TraceId> {
    RING.lock().map_err(|_| LOCKED)?.get(ticket, arena)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record_of(address: u64, len: u32) -> RootRecord {
        RootRecord { material: 0x77, mask: 0x14b, slots: std::array::from_fn(|i| if i == 0 { Ok(SlotRef { address, len }) } else { Err(UNWITNESSED) }) }
    }

    fn keep(ring: &mut Ring, epoch: u64, record: RootRecord, read: &mut dyn FnMut(u64, &mut [u8]) -> Option<()>) -> u64 {
        let (record, buffer) = read_slots(record, read);
        ring.keep(epoch, record, &buffer).unwrap()
    }

    #[test]
    fn a_kept_slot_comes_back_with_the_bytes_read_at_the_call() {
        let mut ring = Ring::new();
        let mut read = |address: u64, out: &mut [u8]| {
            out.iter_mut().enumerate().for_each(|(i, byte)| *byte = (address as u8).wrapping_add(i as u8));
            Some(())
        };
        let ticket = keep(&mut ring, 40, record_of(0x1000, 0x20), &mut read);
        let mut arena = Vec::new();
        let (kept, starts) = ring.get(ticket, &mut arena).unwrap();
        assert_eq!(kept.slots[0], Ok(SlotRef { address: 0x1000, len: 0x20 }));
        assert_eq!(kept.slots[2], Err(UNWITNESSED));
        assert_eq!((starts[0], arena.len()), (0, 0x20));
        assert!(arena.iter().enumerate().all(|(i, &byte)| byte == (i as u8)));
    }

    #[test]
    fn an_unread_or_oversized_slot_keeps_its_refusal_and_never_a_value() {
        let mut ring = Ring::new();
        let ticket = keep(&mut ring, 41, record_of(0x1000, 0x20), &mut |_, _| None);
        let (kept, _) = ring.get(ticket, &mut Vec::new()).unwrap();
        assert_eq!(kept.slots[0], Err(UNREAD));
        let ticket = keep(&mut ring, 41, record_of(0x1000, 0x981), &mut |_, _| Some(()));
        let (kept, _) = ring.get(ticket, &mut Vec::new()).unwrap();
        assert_eq!(kept.slots[0], Err(OVER));
    }

    #[test]
    fn a_ticket_the_ring_reused_is_superseded() {
        let mut ring = Ring::new();
        let first = keep(&mut ring, 42, record_of(0x1000, 4), &mut |_, _| Some(()));
        for _ in 0..ENTRIES {
            keep(&mut ring, 42, record_of(0x2000, 4), &mut |_, _| Some(()));
        }
        assert_eq!(ring.get(first, &mut Vec::new()).err(), Some(SUPERSEDED));
        assert_eq!(ring.get(0, &mut Vec::new()).err(), Some(SUPERSEDED));
        let later = keep(&mut ring, 43, record_of(0x3000, 4), &mut |_, _| Some(()));
        assert_eq!(ring.get(later, &mut Vec::new()).map(|(kept, _)| kept.slots[0]), Ok(Ok(SlotRef { address: 0x3000, len: 4 })));
        assert_eq!(ring.keep(42, record_of(0x1000, 4), &[0; ENTRY_BYTES]), Err(SUPERSEDED));
    }
}
