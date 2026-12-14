//! The GPU refusal ring (GPU-data plan, step 5, contract C1): one engine buffer a shader appends to when it refuses
//! to resolve something, read by the host after the frame's last fence and turned into named holes.
//!
//! Layout (little endian). Header, 16 bytes: `{count, cap, overflow, frame}`. Then `cap` entries of 32 bytes each:
//! `{seq u32, code u32, addr u64, detail u32, kind u32, extra u64}`. A shader takes a slot with one atomic add on
//! `count`; a slot at or past `cap` is not written and sets `overflow` instead (to the sequence number of the first command that
//! found the ring full, plus one). A shader names a refusal only when its command's gate has not seen the refusal's exact key
//! (`rdna::translate::ring`, `GATE_WORDS`: a few words of device-local memory for each command, [`Gates`]), so the ring holds about one
//! entry for each distinct refusal of a command, not one for each lane that hit it; the reader folds what repeats
//! ([`holes_from_bytes_with`]).
//!
//! * `seq` is the command's sequence number (the walk's `At::seq`) and `detail` is its queue (`At::queue`).
//! * `kind` is [`KIND_HOLE`] or [`KIND_USE`]. A HOLE entry is a refusal and becomes a named hole. A USE entry records
//!   what a GPU-resolved read bound; it is written only by a replay or test translator option and is never a hole
//!   here (a shipping shader never writes one).
//! * `code` names the refusal through the one fixed table below ([`code_name`]).
//!
//! The ring is reset at frame start (one `vkCmdUpdateBuffer` of the 16-byte header, which sets `cap` and `frame`) and
//! read only after the frame's final fence ([`Ring::holes_after_fence`]); nothing is read inside the frame. Its
//! device address is carried in `seam::Ctx::ring` for the shaders that append to it.
//!
//! Vulkan rules this relies on, from the Vulkan specification: `vkCmdUpdateBuffer` needs `TRANSFER_DST` usage, a
//! 4-byte aligned offset and size, and a size of at most 65536 bytes; a shader write becomes visible to a host read
//! only through a memory dependency whose destination is `PIPELINE_STAGE_2_HOST` and access `ACCESS_2_HOST_READ`,
//! recorded before the submit whose fence the host then waits on.

use super::issue::seam::Hole;
use super::compute::At;
use crate::gpu::vk::ctx;
use ash::vk;
use std::collections::{BTreeMap, BTreeSet, btree_map};
use std::num::NonZeroU64;
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, Off, On, Provenance, RowKey, Run};

pub const HEADER_BYTES: usize = rdna::translate::ring::HEADER_BYTES as usize;
pub const ENTRY_BYTES: usize = rdna::translate::ring::ENTRY_BYTES as usize;
/// Entries the ring holds (a clean frame has none). A replay's USE entries (one for each resource each resolve job binds) are the bulk of it:
/// the run-all replay of the 1-1 frame asked for 104979 slots against the 4096 this ring held before (`ring_overflow`, with the count the
/// hole carries), so the ring holds 2^18. The host reads only the entries a frame filled (`Ring::bytes`), so the size costs the device
/// buffer (8 MiB, once) and nothing per frame; a frame that still asks for more names `ring_overflow`, as before.
pub const CAP: u32 = 1 << 18;
/// Bytes of the header and the entries: what the host reads.
pub const READ_BYTES: usize = HEADER_BYTES + CAP as usize * ENTRY_BYTES;
pub const KIND_HOLE: u32 = 0;
pub const KIND_USE: u32 = 1;

/// An image table entry of 0 to 63 named together with others (`rdna::translate::ring::CODE_IMAGE_TABLE_ENTRY_MASK`): `extra` holds one bit for each entry.
pub const CODE_IMAGE_TABLE_ENTRY_MASK: u32 = rdna::translate::ring::CODE_IMAGE_TABLE_ENTRY_MASK;

/// The hole for a count or overflow bit past the ring's capacity: some refusals were not recorded.
pub const RING_OVERFLOW: &str = "ring_overflow";
/// An entry whose code is not in the table, or whose kind is neither HOLE nor USE.
pub const RING_CODE_UNKNOWN: &str = "ring_code_unknown";

/// A destination-select component of an image descriptor was SEL_1 (RDNA2 ISA, the image resource's dst_sel fields);
/// refused, never mapped to 0.
pub const CODE_DESC_GPU_DST_SEL_ONE: u32 = rdna::translate::ring::CODE_DESC_GPU_DST_SEL_ONE;
/// An image table index of 64 or more (the shader's own refusal; it holds the null slot instead).
pub const CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE: u32 = rdna::translate::ring::CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE;
/// An image table entry the CPU left at the null slot; the entry's index is the entry's `extra`.
pub const CODE_IMAGE_TABLE_ENTRY: u32 = rdna::translate::ring::CODE_IMAGE_TABLE_ENTRY;
/// The hole name of [`CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE`].
pub const IMAGE_TABLE_INDEX_OUT_OF_RANGE: &str = "image_table_index_out_of_range";

/// The descriptor resolver's refusals (`resolve.rs`, GPU-data plan step 7; the kernel is `rdna::kernels::desc_resolve`). `addr` is
/// the guest address the job's first word chain starts at. The resource gets the null outcome (bindless slot 0, size 0).
pub const CODE_DESC_GPU_UNMAPPED: u32 = rdna::translate::ring::CODE_DESC_GPU_UNMAPPED;
pub const CODE_DESC_GPU_IMAGE_UNREGISTERED: u32 = rdna::translate::ring::CODE_DESC_GPU_IMAGE_UNREGISTERED;
pub const CODE_DESC_GPU_SAMPLER_UNREGISTERED: u32 = rdna::translate::ring::CODE_DESC_GPU_SAMPLER_UNREGISTERED;
pub const CODE_DESC_GPU_SPEC_DIFFERS: u32 = rdna::translate::ring::CODE_DESC_GPU_SPEC_DIFFERS;
pub const CODE_DESC_GPU_LAYOUT: u32 = rdna::translate::ring::CODE_DESC_GPU_LAYOUT;
pub const CODE_DESC_GPU_REFUSED: u32 = rdna::translate::ring::CODE_DESC_GPU_REFUSED;
/// A lane of a program read or wrote through a global pointer whose extent the analysis does not prove, at an offset the arena run
/// the CPU bound for it does not hold (`addr` is the byte offset from the pointer). The access read 0 or was dropped (the
/// address form's rule); the hole names that the data was not there.
pub const CODE_GLOBAL_OUT_OF_EXTENT: u32 = rdna::translate::ring::CODE_GLOBAL_OUT_OF_EXTENT;
/// A lane of a program read or wrote through a buffer whose V# does not check the byte offset (OOB_SELECT 1 or 2, RDNA2 ISA 8.1, Table 35),
/// at an offset outside what the engine bound (`addr` is the byte offset from the V#'s base, `extra` the plan's resource index). The hardware
/// reads memory past the bytes the V# states; the engine binds the arena run behind the base for every access form, so only a lane past that
/// run is named: the access read 0 or was dropped and the hole names that the data was not given. One code, one name, in every access form.
pub const CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT: u32 = rdna::translate::ring::CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT;
/// A lane ran an access through a V# the CPU left undecided (`fmtbuf::executed_only`, covdesc2v2): its TYPE is not 0, it has a word 3 bit no
/// source lists, or a formatted access reads a FORMAT no source names. No source gives the access a result, so the refusal is named when a lane
/// runs it, by the V# refusal's own name (`addr` the lane's byte offset, `extra` the plan's resource index).
pub const CODE_BUFFER_TYPE_NOT_BUFFER_EXECUTED: u32 = rdna::translate::ring::CODE_BUFFER_TYPE_NOT_BUFFER_EXECUTED;
pub const CODE_BUFFER_WORDS_UNMAPPED_EXECUTED: u32 = rdna::translate::ring::CODE_BUFFER_WORDS_UNMAPPED_EXECUTED;
pub const CODE_BUFFER_FORMAT_UNSUPPORTED_EXECUTED: u32 = rdna::translate::ring::CODE_BUFFER_FORMAT_UNSUPPORTED_EXECUTED;
/// A lane gave a 2D-array image instruction a slice outside the layers of the view bound to the image (`addr` the slice's bits, `extra`
/// the view's layer count): for a 2D T# read as a one-layer 2D array every slice but 0, a texel nothing defines. The draw is marked.
pub const CODE_IMAGE_SLICE_OUT_OF_RANGE: u32 = rdna::translate::ring::CODE_IMAGE_SLICE_OUT_OF_RANGE;
/// The hole that follows the first USE entry the replay's strict check after the fence fails: every picture from that command
/// on rests on a read the CPU's own books do not prove (the replay counts it as not proven).
pub const RING_TAINTS_AFTER: &str = "ring_taints_after";

/// The fixed table from a ring code to its hole name. Code 0 is not a code (a zeroed entry). An image table entry's
/// name ([`CODE_IMAGE_TABLE_ENTRY`]) is `image_table_entry:<why>`, the why the CPU noted for that entry ([`TableNote`]).
pub fn code_name(code: u32) -> Option<&'static str> {
    match code {
        CODE_DESC_GPU_DST_SEL_ONE => Some("desc_gpu_dst_sel_one"),
        CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE => Some(IMAGE_TABLE_INDEX_OUT_OF_RANGE),
        CODE_IMAGE_TABLE_ENTRY => Some("image_table_entry"),
        CODE_DESC_GPU_UNMAPPED => Some("desc_gpu_unmapped"),
        rdna::kernels::CODE_DESC_GPU_BUFFER_UNBOUNDED => Some(super::draw::refusal::BUFFER_UNBOUNDED),
        CODE_DESC_GPU_IMAGE_UNREGISTERED => Some("desc_gpu_image_unregistered"),
        CODE_DESC_GPU_SAMPLER_UNREGISTERED => Some("desc_gpu_sampler_unregistered"),
        CODE_DESC_GPU_SPEC_DIFFERS => Some("desc_gpu_spec_differs"),
        CODE_DESC_GPU_LAYOUT => Some("desc_gpu_layout"),
        CODE_DESC_GPU_REFUSED => Some("desc_gpu_refused"),
        CODE_GLOBAL_OUT_OF_EXTENT => Some("global_out_of_extent"),
        CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT => Some("buffer_unchecked_out_of_extent"),
        CODE_BUFFER_TYPE_NOT_BUFFER_EXECUTED => Some(crate::gpu::desc::V_TYPE_NOT_BUFFER),
        CODE_BUFFER_WORDS_UNMAPPED_EXECUTED => Some(crate::gpu::desc::V_WORDS_UNMAPPED),
        CODE_BUFFER_FORMAT_UNSUPPORTED_EXECUTED => Some(super::fmtbuf::refusal::FORMAT_UNSUPPORTED),
        CODE_IMAGE_SLICE_OUT_OF_RANGE => Some("image_slice_out_of_range"),
        // The args job's refusals (`resolve.rs`, `rdna::kernels::JOB_ARGS`; statics, so guards and not patterns).
        // A V# the resolver kernel read whose TYPE (word 3 bits 31:30) is not 0, or that has a bit set that no source lists (word 3 bits 20:19 and 25):
        // the CPU's `buffer_type_not_buffer` and `buffer_words_unmapped` (`gpu::desc::Vsharp::unmapped_field`), named the same.
        c if c == rdna::kernels::CODE_DESC_GPU_TYPE_NOT_BUFFER => Some(crate::gpu::desc::V_TYPE_NOT_BUFFER),
        c if c == rdna::kernels::CODE_DESC_GPU_WORDS_UNMAPPED => Some(crate::gpu::desc::V_WORDS_UNMAPPED),
        // A pointer the resolver kernel's chain read whose bits 63:48 the one address rule (`rdna::kernels::pointer_decode`) gives no address: the host walk's own refusal, by its name.
        c if c == rdna::kernels::CODE_POINTER_HIGH_BITS => Some(super::compute::refusal::POINTER_HIGH_BITS),
        c if c == rdna::kernels::CODE_ARGS_VERTEX_WORD => Some("indirect_base_vertex"),
        c if c == rdna::kernels::CODE_ARGS_INSTANCE_WORD => Some("indirect_start_instance"),
        c if c == rdna::kernels::CODE_ARGS_PAST_INDEX => Some("indirect_args_past_index_buffer"),
        c if c == rdna::kernels::CODE_ARGS_GROUPS_OVER_LIMIT => Some("indirect_groups_over_limit"),
        // The LOD feedback kernel's taint (`lodfeed::ring_name`: a nearest-mip tie the sampler leaves to the device).
        c if c == rdna::translate::lodfeed::CODE_LOD_STATS_TAINT => super::lodfeed::ring_name(c),
        _ => None,
    }
}

/// What the CPU knows of one command's image table: why each entry it left at the null slot has no view. The shader
/// names the entry by its index (`extra`); the reason is the CPU's, so it is kept beside the ring for the frame.
#[derive(Clone, Debug)]
pub struct TableNote {
    pub at: At,
    /// Entries the table holds (an index at or past it is `beyond_entries`).
    pub entries: u32,
    /// (entry index, why it holds the null slot, the T# base address when it has one).
    pub failed: Vec<(u32, String, u64)>,
}

/// The notes of a frame, shared by the ring and the lanes that fill tables.
#[derive(Clone, Default)]
pub struct Notes(std::sync::Arc<std::sync::Mutex<Vec<TableNote>>>);

impl Notes {
    pub fn add(&self, n: TableNote) {
        self.0.lock().unwrap().push(n);
    }

    pub(super) fn take(&self) -> Vec<TableNote> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

#[cfg(test)]
#[path = "ring/fiximgc_witnesses.rs"]
pub(crate) mod fiximgc_witnesses;

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// A raw ring slot for strict resolver tests. Retain unexpected kinds
/// and repeated refusals so they cannot be mistaken for a clean job.
#[cfg(test)]
#[derive(Debug)]
pub(super) struct RawRingEntry {
    pub seq: u32,
    pub code: u32,
    pub addr: u64,
    pub queue: u32,
    pub kind: u32,
    pub extra: u64,
}

#[cfg(test)]
pub(super) fn raw_test_entries(b: &[u8]) -> Result<Vec<RawRingEntry>, &'static str> {
    if b.len() < HEADER_BYTES {
        return Err("missing refusal ring header");
    }
    let entries = &b[HEADER_BYTES..];
    let (count, cap, overflow) = (u32_at(b, 0), u32_at(b, 4), u32_at(b, 8));
    let slots = entries.chunks_exact(ENTRY_BYTES);
    if !slots.remainder().is_empty() || overflows(count, cap.min(slots.len() as u32), overflow) {
        return Err("incomplete refusal ring");
    }
    Ok(slots.take(count as usize).map(|slot| RawRingEntry {
        seq: u32_at(slot, 0),
        code: u32_at(slot, 4),
        addr: u64_at(slot, 8),
        queue: u32_at(slot, 16),
        kind: u32_at(slot, 20),
        extra: u64_at(slot, 24),
    }).collect())
}

/// The holes a ring's bytes name, in slot order; `ring_overflow` (address 0) last when `overflow` is set or `count`
/// is past what the ring holds.
pub fn holes_from_bytes(b: &[u8]) -> Vec<Hole> {
    holes_from_bytes_with(b, &[])
}

/// As [`holes_from_bytes`], with the CPU's notes on the frame's image tables. Legacy hole files fold table entries
/// by sequence and entry or index.
pub fn holes_from_bytes_with(b: &[u8], notes: &[TableNote]) -> Vec<Hole> {
    take_legacy_ring_parse(&mut Evaluation::<Off>::off(), b, notes)
}

#[inline(always)]
fn forward_legacy_ring_parse<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, bytes: &[u8], notes: &[TableNote],
) -> Vec<Hole> {
    rdna::decide!(P, evaluation, "image.ring.legacy_parse.forwarded",
        read_holes::<LegacyTableKey>(bytes, notes))
}

#[inline(always)]
fn take_legacy_ring_parse<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, bytes: &[u8], notes: &[TableNote],
) -> Vec<Hole> {
    let holes = forward_legacy_ring_parse(evaluation, bytes, notes);
    rdna::consume_decision!(P, evaluation, "image.ring.legacy_parse.consume", holes)
}

trait TableKey {
    type Key: Ord;
    fn of(queue: u32, seq: u32, code: u32, value: u64) -> Self::Key;
    fn matches(at: &At, queue: u32, seq: u32) -> bool;
}

struct LegacyTableKey;

impl TableKey for LegacyTableKey {
    type Key = (u32, u32, u64);

    #[inline(always)]
    fn of(_: u32, seq: u32, code: u32, value: u64) -> Self::Key { (seq, code, value) }

    #[inline(always)]
    fn matches(at: &At, _: u32, seq: u32) -> bool { at.seq == u64::from(seq) }
}

struct DiagnosticTableKey;

impl TableKey for DiagnosticTableKey {
    type Key = (u32, u32, u32, u64);

    fn of(queue: u32, seq: u32, code: u32, value: u64) -> Self::Key { (queue, seq, code, value) }

    fn matches(at: &At, queue: u32, seq: u32) -> bool { at.queue == queue && at.seq == u64::from(seq) }
}

const HEADER_ROW: RowKey<'static> = RowKey {
    family: "wifimg", owner: "ring.rs::read_observed_holes", check: "image.fence.ring_header",
    part: "0", prerequisite: "fence complete and canonical ring available",
};
const FITS_ROW: RowKey<'static> = RowKey {
    check: "image.fence.ring_fits", prerequisite: "ring header and readable capacity", ..HEADER_ROW
};
const KIND_ROW: RowKey<'static> = RowKey {
    check: "image.fence.ring_kind", prerequisite: "entry inside readable capacity", ..HEADER_ROW
};

const TABLE_NOTE_ROW: RowKey<'static> = RowKey {
    owner: "ring.rs::holes_from_bytes_with", check: "image.fence.table_note",
    prerequisite: "table refusal identifies index and command", ..HEADER_ROW
};
const TABLE_FORM_ROW: RowKey<'static> = RowKey {
    check: "image.fence.table_index_or_mask", prerequisite: "refusal kind and entry bits", ..TABLE_NOTE_ROW
};
const FOLD_ROW: RowKey<'static> = RowKey {
    check: "image.fence.fold_duplicate", prerequisite: "matching diagnostic code, key and command", ..TABLE_NOTE_ROW
};
const LEGACY_PARSE_ROW: RowKey<'static> = RowKey {
    check: "forward:legacy_ring_parse", part: "-", prerequisite: "same fenced bytes and notes", ..TABLE_NOTE_ROW
};
const DIAGNOSTIC_PARSE_ROW: RowKey<'static> = RowKey {
    owner: "ring.rs::after_fence_with_diagnostics", check: "forward:diagnostic_ring_parse",
    prerequisite: "successful frame fence", ..LEGACY_PARSE_ROW
};

struct RingEvidence<'a, P: EvaluationPolicy> {
    batch: &'a mut P::Batch,
    run: Run,
    fence: u64,
}

impl<P: EvaluationPolicy> RingEvidence<'_, P> {
    #[inline(always)]
    fn begin(&mut self, row: RowKey<'static>, command: u64, version: u64) -> Evaluation<'_, P> {
        Evaluation::begin(self.batch, || {
            let (scenario, class, provenance) = match self.run {
                Run::Replay { .. } => ("ring_replay", "fenced_bytes", Provenance::Exact {
                    facts: "mapped canonical refusal ring bytes after the final fence",
                }),
                Run::Fixture if row == LEGACY_PARSE_ROW || row == DIAGNOSTIC_PARSE_ROW => {
                    ("ring_forwarding", "canonical_bytes", Provenance::Premise {
                        missing: row.prerequisite, preserved: "the original parser byte slice and table notes",
                    })
                }
                Run::Fixture if row == HEADER_ROW || row == TABLE_NOTE_ROW => {
                    let (class, premise, preserved) = if row == HEADER_ROW {
                        ("readable_length", "completed native frame fence", "readable byte length of the canonical ring slice")
                    } else {
                        ("command_note", "matching command-time table note", "diagnostic queue and command identity from the ring")
                    };
                    ("ring_domain", class, Provenance::Premise { missing: premise, preserved })
                }
                Run::Fixture => {
                    let (class, domain) = match row {
                        FITS_ROW => ("header_capacity", "count versus min(advertised capacity, readable slots), and first overflow"),
                        TABLE_FORM_ROW => ("table_form", "actual index, note count and singleton or mask encoding"),
                        FOLD_ROW => ("folded_key", "table singleton, table mask or minimum-address data for the full fold key"),
                        _ => ("entry_encoding", "USE, named HOLE, table mask HOLE, unknown HOLE code and all other kinds"),
                    };
                    ("ring_domain", class, Provenance::Varied {
                        domain, representative: "canonical ring ABI fixture", preserved: "actual encoded header and entry bytes",
                    })
                }
            };
            Input {
                row, scenario, class, run: self.run, provenance,
                occurrence: Occurrence { command, version, generation: self.fence },
                device_offer: 0, specialization: "canonical refusal ring",
            }
        })
    }
}

#[inline(always)]
fn decide_ring_header<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, bytes: &[u8]) -> bool {
    if bytes.len() < HEADER_BYTES {
        return rdna::decide!(P, evaluation, "image.ring.header.short", false);
    }
    rdna::decide!(P, evaluation, "image.ring.header.readable", true)
}

#[inline(always)]
fn take_ring_header<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, bytes: &[u8]) -> bool {
    let readable = decide_ring_header(evaluation, bytes);
    rdna::consume_decision!(P, evaluation, "image.ring.header.consume", readable)
}

#[inline(always)]
fn decide_ring_fits<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, count: u32, room: u32, first: u32,
) -> bool {
    if overflows(count, room, first) {
        return rdna::decide!(P, evaluation, "image.ring.fits.overflow", false);
    }
    rdna::decide!(P, evaluation, "image.ring.fits.complete", true)
}

#[inline(always)]
fn take_ring_fits<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, count: u32, room: u32, first: u32,
) -> bool {
    let fits = decide_ring_fits(evaluation, count, room, first);
    rdna::consume_decision!(P, evaluation, "image.ring.fits.consume", fits)
}

enum EntryRoute {
    Use,
    Named(&'static str),
    Mask,
    Unknown,
}

#[inline(always)]
fn decide_entry_route<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, kind: u32, code: u32,
) -> EntryRoute {
    match (kind, code_name(code)) {
        (KIND_USE, _) => rdna::decide!(P, evaluation, "image.ring.kind.use", EntryRoute::Use),
        (KIND_HOLE, Some(name)) => rdna::decide!(P, evaluation, "image.ring.kind.named", EntryRoute::Named(name)),
        (KIND_HOLE, None) if code == CODE_IMAGE_TABLE_ENTRY_MASK => {
            rdna::decide!(P, evaluation, "image.ring.kind.mask", EntryRoute::Mask)
        }
        _ => rdna::decide!(P, evaluation, "image.ring.kind.unknown", EntryRoute::Unknown),
    }
}

#[inline(always)]
fn take_entry_route<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, kind: u32, code: u32,
) -> EntryRoute {
    let route = decide_entry_route(evaluation, kind, code);
    rdna::consume_decision!(P, evaluation, "image.ring.kind.consume", route)
}

// The queue and sequence are separate fields of rdna::translate::mem::ring_name_function.
#[inline(always)]
fn decide_table_note<'a, K: TableKey, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, notes: &'a [TableNote], queue: u32, seq: u32,
) -> Option<&'a TableNote> {
    match notes.iter().find(|n| K::matches(&n.at, queue, seq)) {
        Some(note) => rdna::decide!(P, evaluation, "image.ring.note.found", Some(note)),
        None => rdna::decide!(P, evaluation, "image.ring.note.missing", None),
    }
}

#[inline(always)]
fn take_table_note<'a, K: TableKey, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, notes: &'a [TableNote], queue: u32, seq: u32,
) -> Option<&'a TableNote> {
    let note = decide_table_note::<K, P>(evaluation, notes, queue, seq);
    rdna::consume_decision!(P, evaluation, "image.ring.note.consume", note)
}

enum TableOperand<'a> {
    Entry(u32, &'a TableNote),
    Mask(u64),
}

enum TableResolution<'a> {
    Recorded(&'a str, u64),
    Beyond,
    Unnoted,
    Bits(NonZeroU64),
    EmptyMask,
}

#[inline(always)]
fn decide_table_form<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, operand: TableOperand<'a>,
) -> TableResolution<'a> {
    match operand {
        TableOperand::Entry(index, note) => match note.failed.iter().find(|f| f.0 == index) {
            Some(f) => rdna::decide!(P, evaluation, "image.ring.form.recorded", TableResolution::Recorded(f.1.as_str(), f.2)),
            None if !table_index_fits(index, note.entries) => {
                rdna::decide!(P, evaluation, "image.ring.form.beyond", TableResolution::Beyond)
            }
            None => rdna::decide!(P, evaluation, "image.ring.form.unnoted_in_range", TableResolution::Unnoted),
        },
        TableOperand::Mask(mask) => match NonZeroU64::new(mask) {
            Some(bits) => rdna::decide!(P, evaluation, "image.ring.form.mask", TableResolution::Bits(bits)),
            None => rdna::decide!(P, evaluation, "image.ring.form.empty_mask", TableResolution::EmptyMask),
        },
    }
}

#[inline(always)]
fn take_table_form<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, operand: TableOperand<'a>,
) -> TableResolution<'a> {
    let form = decide_table_form(evaluation, operand);
    rdna::consume_decision!(P, evaluation, "image.ring.form.consume", form)
}

type ExtentKey = (u32, u32, u32, u64);

enum FoldKey<'a, K> {
    Table(&'a mut BTreeSet<K>, K),
    Extent(btree_map::Entry<'a, ExtentKey, usize>),
}

enum FoldEntry<'a> {
    First(Option<btree_map::VacantEntry<'a, ExtentKey, usize>>),
    Repeat(Option<btree_map::OccupiedEntry<'a, ExtentKey, usize>>),
}

#[inline(always)]
fn decide_fold<'a, P: EvaluationPolicy, K: Ord>(
    evaluation: &mut Evaluation<'_, P>, key: FoldKey<'a, K>,
) -> FoldEntry<'a> {
    let entry = match key {
        FoldKey::Table(seen, key) => {
            if seen.insert(key) { FoldEntry::First(None) } else { FoldEntry::Repeat(None) }
        }
        FoldKey::Extent(slot) => match slot {
            btree_map::Entry::Vacant(entry) => FoldEntry::First(Some(entry)),
            btree_map::Entry::Occupied(entry) => FoldEntry::Repeat(Some(entry)),
        },
    };
    match entry {
        first @ FoldEntry::First(_) => rdna::decide!(P, evaluation, "image.ring.fold.first", first),
        repeat @ FoldEntry::Repeat(_) => rdna::decide!(P, evaluation, "image.ring.fold.repeat", repeat),
    }
}

#[inline(always)]
fn take_fold<'a, P: EvaluationPolicy, K: Ord>(
    evaluation: &mut Evaluation<'_, P>, key: FoldKey<'a, K>,
) -> FoldEntry<'a> {
    let entry = decide_fold(evaluation, key);
    rdna::consume_decision!(P, evaluation, "image.ring.fold.consume", entry)
}

fn read_holes<K: TableKey>(b: &[u8], notes: &[TableNote]) -> Vec<Hole> {
    read_holes_with::<K, Off, false>(b, notes,
        &mut RingEvidence { batch: &mut (), run: Run::Fixture, fence: 0 }, |_, _, _| {})
}

fn read_observed_holes(b: &[u8], notes: &[TableNote], scope: &mut super::issue::allwhy::what_if::Scope) -> Vec<Hole> {
    let fence = if b.len() >= HEADER_BYTES { u64::from(u32_at(b, 12)) } else { 0 };
    let run = Run::Replay { capture: fence };
    let mut batch = rdna::seal::WitnessBatch::default();
    let mut forwarding = rdna::seal::WitnessBatch::default();
    let holes = take_diagnostic_ring_parse(
        &mut RingEvidence::<On> { batch: &mut forwarding, run, fence }.begin(DIAGNOSTIC_PARSE_ROW, u64::MAX, 0),
        &mut RingEvidence::<On> { batch: &mut batch, run, fence },
        b, notes, |queue, seq, refusal| scope.table_refusal(queue, seq, refusal),
    );
    scope.push_image_witness_batch(batch);
    scope.push_image_witness_batch(forwarding);
    holes
}

fn forward_diagnostic_ring_parse<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, seal: &mut RingEvidence<'_, P>, bytes: &[u8], notes: &[TableNote],
    observe: impl FnMut(u32, u32, TableRefusal),
) -> Vec<Hole> {
    rdna::decide!(P, evaluation, "image.ring.diagnostic_parse.forwarded",
        read_holes_with::<DiagnosticTableKey, P, true>(bytes, notes, seal, observe))
}

fn take_diagnostic_ring_parse<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, seal: &mut RingEvidence<'_, P>, bytes: &[u8], notes: &[TableNote],
    observe: impl FnMut(u32, u32, TableRefusal),
) -> Vec<Hole> {
    let result = forward_diagnostic_ring_parse(evaluation, seal, bytes, notes, observe);
    rdna::consume_decision!(P, evaluation, "image.ring.diagnostic_parse.consume", result)
}

pub(super) fn table_index_fits(index: u32, count: u32) -> bool { index < count }

fn table_mask_contains(mask: u64, index: u32) -> bool { mask >> index & 1 != 0 }

fn overflows(count: u32, room: u32, first: u32) -> bool {
    first != 0 || count > room
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TableRefusal {
    Index(u64),
    Null(u32),
}

#[cfg(test)]
pub(super) fn observe_table_ring_bytes(bytes: &[u8], visitor: impl FnMut(u32, u32, TableRefusal)) {
    read_holes_with::<DiagnosticTableKey, Off, true>(bytes, &[],
        &mut RingEvidence { batch: &mut (), run: Run::Fixture, fence: 0 }, visitor);
}

fn read_holes_with<K: TableKey, P: EvaluationPolicy, const OBSERVE: bool>(
    b: &[u8], notes: &[TableNote], seal: &mut RingEvidence<'_, P>,
    mut visit: impl FnMut(u32, u32, TableRefusal),
) -> Vec<Hole> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    // The refusals a shader's gate may name more than once (a second value in a word of one, a command without a block): one hole for each
    // (queue, command, code, key), with the smallest `addr` of the entries (the entry that came first is not the same on every run).
    let mut folded = BTreeMap::new();
    if !take_ring_header(&mut seal.begin(HEADER_ROW, 0, 0), b) {
        return out;
    }
    let (count, cap, overflow) = (u32_at(b, 0), u32_at(b, 4), u32_at(b, 8));
    let fits = ((b.len() - HEADER_BYTES) / ENTRY_BYTES) as u32;
    let room = cap.min(fits);
    // The hole of one image table entry the CPU left at the null slot, named from the note of its command.
    let table_entry = |seal: &mut RingEvidence<'_, P>, at: At, version, entry, note: Option<&TableNote>| {
        let form = note.map_or(TableResolution::Unnoted, |note| {
            take_table_form(&mut seal.begin(TABLE_FORM_ROW, at.cmd(), version), TableOperand::Entry(entry, note))
        });
        let (why, base) = match form {
            TableResolution::Recorded(reason, base) => (reason, base),
            TableResolution::Beyond => ("beyond_entries", 0),
            TableResolution::Unnoted => ("unnoted", 0),
            _ => unreachable!("the table entry used the singleton form"),
        };
        let mut hole = Hole::new(format!("image_table_entry:{why}"), base);
        hole.at = Some(note.map_or(at, |n| n.at));
        hole
    };
    for i in 0..count.min(room) as usize {
        let o = HEADER_BYTES + i * ENTRY_BYTES;
        let (seq, code, addr, detail, kind) = (u32_at(b, o), u32_at(b, o + 4), u64_at(b, o + 8), u32_at(b, o + 16), u32_at(b, o + 20));
        let at = At { queue: detail, submit: 0, packet: addr, seq: u64::from(seq) };
        let table_at = At { packet: 0, ..at };
        let command = if P::SEALED_EVALUATION { at.cmd() } else { 0 };
        // Reserve low bits for individual entries of a table mask. The slot
        // version identifies which part of the mapped fence produced the fact.
        let version = ((i as u64) + 1) << 6;
        let route = take_entry_route(&mut seal.begin(KIND_ROW, command, version), kind, code);
        match route {
            EntryRoute::Use => {}
            EntryRoute::Named(IMAGE_TABLE_INDEX_OUT_OF_RANGE) => {
                let key = FoldKey::Table(&mut seen, K::of(detail, seq, code, addr));
                let fold = take_fold(&mut seal.begin(FOLD_ROW, command, version), key);
                if let FoldEntry::First(_) = fold {
                    if OBSERVE { visit(detail, seq, TableRefusal::Index(addr)); }
                    let note = take_table_note::<K, P>(&mut seal.begin(TABLE_NOTE_ROW, command, version), notes, detail, seq);
                    let mut h = Hole::new(IMAGE_TABLE_INDEX_OUT_OF_RANGE, addr);
                    h.at = Some(note.map_or(table_at, |n| n.at));
                    out.push(h);
                }
            }
            EntryRoute::Named(_) if code == CODE_IMAGE_TABLE_ENTRY => {
                let entry = u64_at(b, o + 24) as u32;
                let key = FoldKey::Table(&mut seen, K::of(detail, seq, code, u64::from(entry)));
                let fold = take_fold(&mut seal.begin(FOLD_ROW, command, version), key);
                if let FoldEntry::First(_) = fold {
                    if OBSERVE { visit(detail, seq, TableRefusal::Null(entry)); }
                    let note = take_table_note::<K, P>(&mut seal.begin(TABLE_NOTE_ROW, command, version), notes, detail, seq);
                    out.push(table_entry(seal, table_at, version, entry, note));
                }
            }
            // Each bit names one null entry, with the same fold key as a singleton.
            EntryRoute::Mask => {
                let operand = TableOperand::Mask(u64_at(b, o + 24));
                let form = take_table_form(&mut seal.begin(TABLE_FORM_ROW, command, version), operand);
                if let TableResolution::Bits(mask) = form {
                    for entry in (0..64u32).filter(|&e| table_mask_contains(mask.get(), e)) {
                        let key = FoldKey::Table(&mut seen, K::of(detail, seq, CODE_IMAGE_TABLE_ENTRY, u64::from(entry)));
                        let version = version | u64::from(entry);
                        let fold = take_fold(&mut seal.begin(FOLD_ROW, command, version), key);
                        if let FoldEntry::First(_) = fold {
                            if OBSERVE { visit(detail, seq, TableRefusal::Null(entry)); }
                            let note = take_table_note::<K, P>(&mut seal.begin(TABLE_NOTE_ROW, command, version), notes, detail, seq);
                            out.push(table_entry(seal, table_at, version, entry, note));
                        }
                    }
                }
            }
            EntryRoute::Named(name) => {
                if code == CODE_GLOBAL_OUT_OF_EXTENT || code == CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT || code == CODE_IMAGE_SLICE_OUT_OF_RANGE {
                    // The key is the entry's extra word: the resource, or the view's layer count.
                    let key = u64_at(b, o + 24);
                    let key = FoldKey::<K::Key>::Extent(folded.entry((detail, seq, code, key)));
                    let fold = take_fold(&mut seal.begin(FOLD_ROW, command, version), key);
                    match fold {
                        FoldEntry::Repeat(Some(e)) => {
                            let h: &mut Hole = &mut out[*e.get()];
                            if addr < h.addr {
                                h.addr = addr;
                                h.at = Some(at);
                            }
                        }
                        FoldEntry::First(Some(e)) => {
                            e.insert(out.len());
                            let mut h = Hole::new(name, addr);
                            h.at = Some(at);
                            out.push(h);
                        }
                        _ => unreachable!("the extent used its address-preserving fold key"),
                    }
                } else {
                    let mut h = Hole::new(name, addr);
                    h.at = Some(at);
                    out.push(h);
                }
            }
            EntryRoute::Unknown => out.push(Hole::new(RING_CODE_UNKNOWN, addr)),
        }
    }
    if !take_ring_fits(&mut seal.begin(FITS_ROW, 0, 0), count, room, overflow) {
        // What was lost: `addr` is the count of refusals that asked for a slot (the slots taken, entries or not), and `detail` the
        // sequence number of the first command that found the ring full (the overflow word holds it plus one; no detail when only
        // the count shows it).
        let mut h = Hole::new(RING_OVERFLOW, u64::from(count));
        h.detail = overflow.checked_sub(1);
        out.push(h);
    }
    out
}

/// Resolver key-miss evidence, the code emitted in rdna::kernels::desc_resolve.
pub(super) const USE_KEYMISS_WORDS: u32 = 100;

/// One USE entry of the ring: what a GPU-resolved read bound (replay and test builds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UseEntry {
    pub seq: u32,
    pub queue: u32,
    /// `rdna::translate::ring::USE_BUFFER`, `USE_IMAGE` or `USE_LOAD`.
    pub code: u32,
    /// Buffer and load: the guest address. Image: the bindless array (binding).
    pub addr: u64,
    /// Buffer and load: the bytes. Image: the index in the array.
    pub extra: u64,
}

/// The USE entries a ring's bytes hold, in slot order.
pub fn uses_from_bytes(b: &[u8]) -> Vec<UseEntry> {
    let mut cursor = 0;
    uses_since(b, &mut cursor).0
}

/// Retains the exact byte ranges of canonical resolver writes only for the
/// completed WhatIf frame. Ordinary USE entries do not carry diagnostic state.
pub(in crate::gpu::native_frame) struct FencedResolverUses {
    pub(super) capture: u64,
    pub(super) fence_epoch: u64,
    pub(super) entries: Vec<(UseEntry, std::ops::Range<u64>)>,
}

/// Reads only entries appended after a replay tool's previous fence, without
/// consuming the draw/dispatch notes or the final strict check's entries.
fn uses_since(b: &[u8], cursor: &mut usize) -> (Vec<UseEntry>, bool) {
    uses_since_with::<false>(b, cursor, |_, _| {})
}

#[inline(always)]
fn decide_fenced_use<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, bytes: &[u8], offset: usize,
) -> Option<UseEntry> {
    if u32_at(bytes, offset + 20) != KIND_USE {
        return None;
    }
    rdna::decide!(P, evaluation, "image.picture.fenced_use.accepted", Some(UseEntry {
        seq: u32_at(bytes, offset), queue: u32_at(bytes, offset + 16), code: u32_at(bytes, offset + 4),
        addr: u64_at(bytes, offset + 8), extra: u64_at(bytes, offset + 24),
    }))
}

#[inline(always)]
pub(super) fn take_fenced_use<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, bytes: &[u8], offset: usize,
) -> Option<UseEntry> {
    let entry = decide_fenced_use(evaluation, bytes, offset);
    rdna::consume_decision!(P, evaluation, "image.picture.fenced_use.consume", entry)
}

#[inline(always)]
pub(super) fn use_writer_identity(bytes: &[u8], offset: usize) -> (u32, u32) {
    (u32_at(bytes, offset + 16), u32_at(bytes, offset))
}

fn uses_since_with<const RECORD: bool>(
    b: &[u8], cursor: &mut usize, visit: impl FnMut(UseEntry, usize),
) -> (Vec<UseEntry>, bool) {
    read_uses_with::<RECORD>(b, cursor, visit, |bytes, offset|
        take_fenced_use(&mut Evaluation::<Off>::off(), bytes, offset))
}

#[inline]
pub(super) fn read_uses_with<const RECORD: bool>(
    b: &[u8], cursor: &mut usize, mut visit: impl FnMut(UseEntry, usize),
    mut decode: impl FnMut(&[u8], usize) -> Option<UseEntry>,
) -> (Vec<UseEntry>, bool) {
    let mut out = Vec::new();
    if b.len() < HEADER_BYTES {
        return (out, false);
    }
    let (count, cap) = (u32_at(b, 0), u32_at(b, 4));
    let fits = ((b.len() - HEADER_BYTES) / ENTRY_BYTES) as u32;
    let end = count.min(cap.min(fits)) as usize;
    for i in *cursor..end {
        let o = HEADER_BYTES + i * ENTRY_BYTES;
        if let Some(entry) = decode(b, o) {
            if RECORD { visit(entry, o); }
            out.push(entry);
        }
    }
    *cursor = end;
    (out, count as usize > end || u32_at(b, 8) != 0)
}

/// Words of a stage's gate block, bytes of it (`rdna::translate::ring::GATE_WORDS`, `GATE_BYTES`).
pub const GATE_BYTES: u64 = rdna::translate::ring::GATE_BYTES as u64;
/// Blocks the gate buffer holds (a draw takes two: its vertex and pixel stages'; a dispatch one): 2^18, 8 MiB of device-local memory, made
/// once. A command past what a frame has zeroed gets no block (address 0) and its lanes name their refusals without a gate (as the ring's
/// contract had it before gates): extra entries the reader folds, never fewer.
pub const GATE_BLOCKS: u32 = 1 << 18;

/// The command gates of the ring (`rdna::translate::ring`, `GATE_WORDS`): a device-local buffer of blocks the shaders' refusal sites test
/// before they append, handed out one command at a time (`take`) and zeroed at each frame start ([`Ring::reset`]). The host never reads it.
/// The handle is shared by the ring and the walk's context; the counters are the frame's own.
#[derive(Clone, Default)]
pub struct Gates(Option<std::sync::Arc<GateBook>>);

#[derive(Default)]
struct GateBook {
    /// The buffer's device address (0 without bufferDeviceAddress: no gates).
    base: u64,
    /// The next block to hand out.
    next: std::sync::atomic::AtomicU32,
    /// Blocks this frame's reset zeroed: the ones `take` may hand out.
    filled: std::sync::atomic::AtomicU32,
    /// Blocks asked for past what was zeroed this frame (commands that got none).
    missed: std::sync::atomic::AtomicU32,
}

impl Gates {
    /// A handle with no buffer: every `take` is 0 (a test's context, a device without addresses).
    pub fn none() -> Gates {
        Gates(None)
    }

    /// A handle over a gate buffer of `blocks` blocks at device address `base` that its owner keeps zeroed on the host (the live engine's
    /// rings, `live_ring`: host-visible memory, zeroed again when a ring is recycled, never by a device command). `take` hands out blocks
    /// until the `blocks` are used; a command after that is ungated (`missed`), as in a frame that outgrew its zeroed blocks.
    pub fn over(base: u64, blocks: u32) -> Gates {
        Gates(Some(std::sync::Arc::new(GateBook { base, filled: std::sync::atomic::AtomicU32::new(blocks), ..Default::default() })))
    }

    /// The blocks handed out since the last `rearm`, at most the buffer's own (the ones the owner must zero before it hands them out again).
    pub fn taken(&self) -> u32 {
        use std::sync::atomic::Ordering::Relaxed;
        self.0.as_ref().map_or(0, |g| g.next.load(Relaxed).min(g.filled.load(Relaxed)))
    }

    /// Commands that asked for a block past what the buffer held since the last `rearm`.
    pub fn missed(&self) -> u32 {
        self.0.as_ref().map_or(0, |g| g.missed.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Starts the hand-out over: the owner has zeroed the blocks `taken` named.
    pub fn rearm(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(g) = &self.0 {
            g.next.store(0, Relaxed);
            g.missed.store(0, Relaxed);
        }
    }

    /// The device address of `blocks` consecutive zeroed blocks for one command (a pixel stage's follows the vertex stage's), or 0 when
    /// this frame has no more: that command is not gated. One relaxed atomic add.
    pub fn take(&self, blocks: u32) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(g) = &self.0 else { return 0 };
        let at = g.next.fetch_add(blocks, Relaxed);
        if u64::from(at) + u64::from(blocks) <= u64::from(g.filled.load(Relaxed)) {
            g.base + u64::from(at) * GATE_BYTES
        } else {
            g.missed.fetch_add(1, Relaxed);
            0
        }
    }
}

pub struct Ring {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    addr: u64,
    /// Frames this ring was reset for (the header's `frame`).
    frame: u32,
    notes: Notes,
    /// The gate buffer (device-local; none without a device address) and the book of what a frame took.
    gate_buffer: Option<(vk::Buffer, vk::DeviceMemory)>,
    gates: Gates,
    /// The most blocks any frame took so far: what the next reset zeroes, with headroom (the first reset zeroes them all).
    gate_high: u32,
}

// SAFETY: the mapped pointer is the ring's own memory; the walk is the only user.
unsafe impl Send for Ring {}

impl Ring {
    const BYTES: u64 = READ_BYTES as u64;

    /// A storage buffer with a device address, in host-visible coherent memory, mapped for good.
    pub fn create() -> Result<Ring, String> {
        let c = ctx();
        let (buffer, memory, ptr) = c.host_buffer(Self::BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)?;
        let addr = c.buffer_address(buffer);
        unsafe { std::ptr::write_bytes(ptr, 0, HEADER_BYTES + CAP as usize * ENTRY_BYTES) };
        // The gates: device-local, so the atomics of a refusing wave are not made in host-visible memory. A device that gives no buffer an
        // address has no ring either (`addr` 0), and no gates.
        let (gate_buffer, gates) = match c.device_buffer_addressed(u64::from(GATE_BLOCKS) * GATE_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST) {
            Ok((b, m, a)) if a != 0 => (Some((b, m)), Gates(Some(std::sync::Arc::new(GateBook { base: a, ..Default::default() })))),
            Ok((b, m, _)) => {
                unsafe {
                    c.device.destroy_buffer(b, None);
                    c.device.free_memory(m, None);
                }
                (None, Gates::none())
            }
            Err(e) => return Err(format!("the ring's gate buffer: {e}")),
        };
        Ok(Ring { buffer, memory, ptr, addr, frame: 0, notes: Notes::default(), gate_buffer, gates, gate_high: 0 })
    }

    /// The notes the lanes leave for this frame's image tables.
    pub fn notes(&self) -> Notes {
        self.notes.clone()
    }

    /// The buffer's device address (0 when the device has none).
    pub fn address(&self) -> u64 {
        self.addr
    }

    /// The command gates (a handle the walk's context carries; `Gates::take` hands out a command's blocks).
    pub fn gates(&self) -> Gates {
        self.gates.clone()
    }

    /// What the frame's gates did, for one log line: (blocks taken, blocks zeroed, commands that got none).
    pub fn gate_line(&self) -> (u32, u32, u32) {
        use std::sync::atomic::Ordering::Relaxed;
        self.gates.0.as_ref().map_or((0, 0, 0), |g| (g.next.load(Relaxed).min(GATE_BLOCKS), g.filled.load(Relaxed), g.missed.load(Relaxed)))
    }

    /// Records the frame-start reset: the 16-byte header becomes `{0, CAP, 0, frame}`, the gate blocks the frame may hand out are
    /// zeroed, and the writes are made visible to every later command.
    pub fn reset(&mut self, cb: vk::CommandBuffer) {
        let c = ctx();
        let mut h = [0u8; HEADER_BYTES];
        h[4..8].copy_from_slice(&CAP.to_le_bytes());
        h[12..16].copy_from_slice(&self.frame.to_le_bytes());
        self.frame = self.frame.wrapping_add(1);
        // The gates: the first frame zeroes the whole buffer (a fresh device allocation holds nothing defined), the next the most blocks any
        // frame has taken with a quarter more (a frame that takes more than it was given has its later commands ungated, and the next
        // frame is given what this one asked for). One fill of device-local memory, a few microseconds. Vulkan, `vkCmdFillBuffer`: the buffer
        // has `TRANSFER_DST` usage, the offset and the size are multiples of 4 (a block is 32 bytes), and the command is recorded outside a
        // render pass instance (the reset is the frame's first command).
        let first = self.frame == 1;
        if let (Some((gb, _)), Some(g)) = (&self.gate_buffer, &self.gates.0) {
            use std::sync::atomic::Ordering::Relaxed;
            let asked = g.next.swap(0, Relaxed);
            g.missed.store(0, Relaxed);
            self.gate_high = self.gate_high.max(asked.min(GATE_BLOCKS));
            let blocks = if first { GATE_BLOCKS } else { (self.gate_high + self.gate_high / 4 + 1024).min(GATE_BLOCKS) };
            g.filled.store(blocks, Relaxed);
            unsafe { c.device.cmd_fill_buffer(cb, *gb, 0, u64::from(blocks) * GATE_BYTES, 0) };
        }
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe {
            c.device.cmd_update_buffer(cb, self.buffer, 0, &h);
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
        }
    }

    /// Records the dependency that makes the ring's shader writes visible to the host; goes before a submit whose
    /// fence the host waits on.
    pub fn to_host(&self, cb: vk::CommandBuffer) {
        let c = ctx();
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe { c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    }

    /// The bytes the host sees. Only after the fence of the submit that ended with [`Ring::to_host`].
    pub fn bytes(&self) -> Vec<u8> {
        // The header first, then the entries the shaders took (a count past the capacity is read as the capacity: the reader names the overflow).
        let mut v = vec![0u8; HEADER_BYTES];
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, v.as_mut_ptr(), HEADER_BYTES) };
        let used = u32_at(&v, 0).min(u32_at(&v, 4)).min(CAP) as usize;
        v.resize(HEADER_BYTES + used * ENTRY_BYTES, 0);
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(HEADER_BYTES), v.as_mut_ptr().add(HEADER_BYTES), used * ENTRY_BYTES) };
        v
    }

    /// The holes the frame's shaders named. Read after the frame's final fence (replay and test builds; a live
    /// frame reads it late, for the log only).
    pub fn holes_after_fence(&self) -> Vec<Hole> {
        holes_from_bytes_with(&self.bytes(), &self.notes.take())
    }

    /// The holes and the USE entries of the frame's shaders, from one read of the ring after the final fence.
    pub fn after_fence(&self) -> (Vec<Hole>, Vec<UseEntry>) {
        let b = self.bytes();
        (holes_from_bytes_with(&b, &self.notes.take()), uses_from_bytes(&b))
    }

    /// The diagnostic replay uses the same mapped ring bytes and drained notes as the legacy report.
    pub(super) fn after_fence_with_diagnostics<'a, W: super::issue::allwhy::what_if::Policy>(
        &self, fence_epoch: u64, scope: impl FnOnce() -> &'a mut super::issue::allwhy::what_if::Scope,
    ) -> (Vec<Hole>, Vec<UseEntry>, Vec<Hole>) {
        let b = self.bytes();
        let notes = self.notes.take();
        let (legacy, exact, uses) = if W::ENABLED {
            let scope = scope();
            let exact = read_observed_holes(&b, &notes, scope);
            let mut entries = Vec::new();
            let uses = uses_since_with::<true>(&b, &mut 0, |entry, offset| {
                if entry.code != USE_KEYMISS_WORDS && entry.code != rdna::kernels::USE_POINTER_CANONICAL {
                    let byte = offset as u64;
                    entries.push((entry, byte..byte + ENTRY_BYTES as u64));
                }
            }).0;
            scope.remember_fenced_resolver_uses(FencedResolverUses {
                capture: u64::from(self.frame), fence_epoch, entries,
            });
            let mut batch = rdna::seal::WitnessBatch::default();
            let legacy = take_legacy_ring_parse(
                &mut RingEvidence::<On> { batch: &mut batch, run: Run::Replay { capture: u64::from(self.frame) }, fence: fence_epoch }
                    .begin(LEGACY_PARSE_ROW, u64::MAX, 0),
                &b, &notes,
            );
            scope.push_image_witness_batch(batch);
            (legacy, exact, uses)
        } else {
            let exact = read_holes::<DiagnosticTableKey>(&b, &notes);
            let uses = uses_from_bytes(&b);
            (holes_from_bytes_with(&b, &notes), exact, uses)
        };
        (legacy, uses, exact)
    }

    /// Test seed: bytes written into the mapped ring as a shader would have left them.
    #[cfg(test)]
    pub fn seed(&self, b: &[u8]) {
        assert!(b.len() as u64 <= Self::BYTES);
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), self.ptr, b.len()) };
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        let c = ctx();
        unsafe {
            c.device.destroy_buffer(self.buffer, None);
            c.device.free_memory(self.memory, None);
            if let Some((b, m)) = self.gate_buffer.take() {
                c.device.destroy_buffer(b, None);
                c.device.free_memory(m, None);
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    fn ring_bytes(count: u32, cap: u32, overflow: u32, entries: &[(u32, u32, u64, u32, u32)]) -> Vec<u8> {
        let mut b = vec![0u8; HEADER_BYTES + cap as usize * ENTRY_BYTES];
        b[0..4].copy_from_slice(&count.to_le_bytes());
        b[4..8].copy_from_slice(&cap.to_le_bytes());
        b[8..12].copy_from_slice(&overflow.to_le_bytes());
        for (i, (seq, code, addr, detail, kind)) in entries.iter().enumerate() {
            let o = HEADER_BYTES + i * ENTRY_BYTES;
            b[o..o + 4].copy_from_slice(&seq.to_le_bytes());
            b[o + 4..o + 8].copy_from_slice(&code.to_le_bytes());
            b[o + 8..o + 16].copy_from_slice(&addr.to_le_bytes());
            b[o + 16..o + 20].copy_from_slice(&detail.to_le_bytes());
            b[o + 20..o + 24].copy_from_slice(&kind.to_le_bytes());
        }
        b
    }

    #[test]
    fn picture_ring_cursor_reads_only_new_entries_and_leaves_the_final_scan_intact() {
        let image = rdna::translate::ring::USE_IMAGE;
        let first = (3, image, 7, 2, KIND_USE);
        let second = (5, image, 9, 2, KIND_USE);
        let mut cursor = 0;
        let initial = ring_bytes(1, 2, 0, &[first]);
        let (uses, overflow) = uses_since(&initial, &mut cursor);
        assert_eq!((uses.len(), uses[0].seq, cursor, overflow), (1, 3, 1, false));
        assert_eq!(uses_since(&initial, &mut cursor), (vec![], false));
        let full = ring_bytes(3, 2, 6, &[first, second]);
        let (uses, overflow) = uses_since(&full, &mut cursor);
        assert_eq!((uses.len(), uses[0].seq, cursor, overflow), (1, 5, 2, true));
        assert_eq!(uses_from_bytes(&full).len(), 2);
        assert_eq!(uses_since(&full, &mut cursor), (vec![], true));
    }

    #[test]
    fn wifimg_fenced_ring_preserves_holes_and_reports_unowned_entries() {
        use super::super::issue::allwhy::{Collect, ReplayDiagnostics, what_if::{On, Policy, Scope, Summary}};
        let seq = 19;
        let command = |queue, packet| At { queue, submit: 7, packet, seq: u64::from(seq) };
        let a = command(0, 0x4100);
        let b = command(1, 0x4200);
        let bytes = ring_bytes(5, 4, 20, &[
            (seq, CODE_DESC_GPU_UNMAPPED, 0x1000, a.queue, KIND_HOLE),
            (seq, CODE_DESC_GPU_UNMAPPED, 0x2000, b.queue, KIND_HOLE),
            (seq, CODE_DESC_GPU_UNMAPPED, 0x3000, 9, KIND_HOLE),
            (seq, u32::MAX, 0x4000, 1, KIND_HOLE),
        ]);
        let mut scope = Scope::default();
        for at in [a, b] { scope.packet(at, 0, 0, 0, false); }
        let exact = read_observed_holes(&bytes, &[], &mut scope);
        assert_eq!(exact, read_holes::<DiagnosticTableKey>(&bytes, &[]));
        assert_eq!(exact, holes_from_bytes_with(&bytes, &[]));
        assert_eq!(exact.len(), 5);
        assert_eq!(exact.last().unwrap().name, RING_OVERFLOW);
        scope.fence();
        let mut report = String::new();
        let mut canonical = Collect::start(&Default::default(), 3);
        On::finish(scope, Collect::collecting(&mut canonical), &mut Summary::default(), &mut report);
        for at in [a, b, command(9, 0)] {
            let identity = format!("command={:#x}", at.cmd());
            assert!(report.lines().any(|line| line.starts_with("image_seal check=image.fence.ring_kind")
                && line.contains(&identity)), "{report}");
        }
        assert!(report.lines().any(|line| line.starts_with("image_seal check=image.fence.ring_fits")
            && line.contains("outcome=Fail")), "{report}");
        let empty = ring_bytes(0, 0, 0, &[]);
        let mut clean = Scope::default();
        assert!(read_observed_holes(&empty, &[], &mut clean).is_empty());
        assert!(uses_from_bytes(&empty).is_empty());
    }

    #[test]
    fn a_seeded_entry_is_one_hole_with_its_seq_and_address() {
        let b = ring_bytes(1, 8, 0, &[(77, CODE_DESC_GPU_DST_SEL_ONE, 0xdead_0000, 2, KIND_HOLE)]);
        let h = holes_from_bytes(&b);
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].name, "desc_gpu_dst_sel_one");
        assert_eq!(h[0].addr, 0xdead_0000);
        assert_eq!(h[0].at.map(|a| (a.queue, a.seq)), Some((2, 77)));
        assert_eq!(h[0].to_string(), "hole desc_gpu_dst_sel_one 0xdead0000 q2 #77");
    }

    /// The kernel's refusal of a pointer whose bits 63:48 the one address rule gives no address is named as the host walk's own refusal, and its
    /// canonical count is a USE entry (parsed, never a hole).
    #[test]
    fn a_kernel_pointer_refusal_has_the_host_walks_name_and_its_canonical_count_is_a_use() {
        let code = rdna::kernels::CODE_POINTER_HIGH_BITS;
        assert_eq!(code_name(code), Some("pointer_bits_63_48_undefined"));
        assert_eq!(code_name(code), Some(super::super::compute::refusal::POINTER_HIGH_BITS));
        let b = ring_bytes(2, 8, 0, &[(9, code, 0x1_0000_0200, 3, KIND_HOLE), (9, rdna::kernels::USE_POINTER_CANONICAL, 0xFFFF_8000_0000_1000, 3, KIND_USE)]);
        let h = holes_from_bytes(&b);
        assert_eq!(h.len(), 1);
        assert_eq!((h[0].name.as_str(), h[0].addr), ("pointer_bits_63_48_undefined", 0x1_0000_0200));
        let u = uses_from_bytes(&b);
        assert_eq!(u.len(), 1);
        assert_eq!((u[0].code, u[0].addr), (rdna::kernels::USE_POINTER_CANONICAL, 0xFFFF_8000_0000_1000));
    }

    #[test]
    fn resolver_refusals_are_named_and_use_entries_are_parsed_not_named() {
        let b = ring_bytes(
            4,
            8,
            0,
            &[(90, CODE_DESC_GPU_UNMAPPED, 0x4_0000_1000, 1, KIND_HOLE), (70, CODE_DESC_GPU_IMAGE_UNREGISTERED, 0x4_0000_2000, 0, KIND_HOLE), (71, 2, 5, 0, KIND_USE), (72, 1, 0x10, 3, KIND_USE)],
        );
        let h = holes_from_bytes(&b);
        assert_eq!(h.iter().map(|h| (h.name.as_str(), h.addr)).collect::<Vec<_>>(), [("desc_gpu_unmapped", 0x4_0000_1000), ("desc_gpu_image_unregistered", 0x4_0000_2000)]);
        assert_eq!(h[0].at.map(|a| (a.queue, a.seq)), Some((1, 90)));
        // A hole alone taints nothing: only the strict check after the fence names `ring_taints_after`.
        assert!(h.iter().all(|h| !h.name.starts_with(RING_TAINTS_AFTER)));
        let u = uses_from_bytes(&b);
        assert_eq!(u, [UseEntry { seq: 71, queue: 0, code: 2, addr: 5, extra: 0 }, UseEntry { seq: 72, queue: 3, code: 1, addr: 0x10, extra: 0 }]);
        let raw = raw_test_entries(&b).unwrap();
        assert_eq!(raw.len(), 4);
        assert_eq!((raw[0].queue, raw[0].seq, raw[0].addr, raw[0].kind), (1, 90, h[0].addr, KIND_HOLE));
        assert_eq!((raw[2].kind, raw[2].code), (KIND_USE, u[0].code));
        assert!(raw_test_entries(&b[..HEADER_BYTES + 3 * ENTRY_BYTES]).is_err());
    }

    #[test]
    fn an_empty_ring_and_a_use_entry_name_nothing() {
        assert!(holes_from_bytes(&ring_bytes(0, 8, 0, &[])).is_empty());
        assert!(holes_from_bytes(&ring_bytes(1, 8, 0, &[(1, 5, 0x10, 0, KIND_USE)])).is_empty());
    }

    #[test]
    fn overflow_is_ring_overflow_after_the_recorded_entries() {
        let e = (3, CODE_DESC_GPU_DST_SEL_ONE, 0x40, 0, KIND_HOLE);
        let h = holes_from_bytes(&ring_bytes(2, 2, 1, &[e, e]));
        assert_eq!(h.iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["desc_gpu_dst_sel_one", "desc_gpu_dst_sel_one", "ring_overflow"]);
        // A count past the capacity without the bit is the same overflow; entries past the ring are never read.
        let h = holes_from_bytes(&ring_bytes(5, 2, 0, &[e, e]));
        assert_eq!(h.len(), 3);
        assert_eq!(h[2].name, RING_OVERFLOW);
    }

    /// What the shader does for the lanes that name a refusal (`rdna::translate::ring::gate_tangle` for each subgroup of up to 32, then the
    /// append of `ring_append`): the command's gate block (None: it has none) and the ring as bytes, for `lanes` lanes of one command.
    fn lanes_name(gate: &mut Option<[u32; 8]>, ring: &mut Vec<u8>, seq: u32, queue: u32, code: u32, addr: u32, extra: u32, lanes: u32) {
        use rdna::translate::ring as rg;
        let cap = u32_at(ring, 4);
        let key = match code {
            CODE_IMAGE_TABLE_ENTRY => rg::Gate::Entry(extra),
            CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE => rg::Gate::Index(addr),
            CODE_IMAGE_SLICE_OUT_OF_RANGE => rg::Gate::Layers(extra),
            _ => rg::Gate::Res(extra),
        };
        let mut left = lanes;
        while left > 0 {
            let n = left.min(32);
            left -= n;
            for (c, k) in rg::gate_tangle(gate.as_mut(), &vec![key; n as usize]) {
                let (c, extra) = if c == 0 { (code, k) } else { (c, k) };
                let slot = u32_at(ring, 0);
                ring[0..4].copy_from_slice(&(slot + 1).to_le_bytes());
                if slot >= cap {
                    if u32_at(ring, 8) == 0 {
                        ring[8..12].copy_from_slice(&(seq + 1).to_le_bytes());
                    }
                    continue;
                }
                let o = HEADER_BYTES + slot as usize * ENTRY_BYTES;
                // The key a value gate names is the value itself; the entry keeps the lane's own address and `extra`.
                let (addr_out, extra_out) = match c {
                    CODE_IMAGE_TABLE_ENTRY_MASK => (0, extra),
                    CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE => (u64::from(addr), 0),
                    CODE_IMAGE_TABLE_ENTRY | CODE_IMAGE_SLICE_OUT_OF_RANGE | CODE_GLOBAL_OUT_OF_EXTENT | CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT => (u64::from(addr), u64::from(extra_of(c, extra, k))),
                    _ => (u64::from(addr), extra),
                };
                ring[o..o + 4].copy_from_slice(&seq.to_le_bytes());
                ring[o + 4..o + 8].copy_from_slice(&c.to_le_bytes());
                ring[o + 8..o + 16].copy_from_slice(&addr_out.to_le_bytes());
                ring[o + 16..o + 20].copy_from_slice(&queue.to_le_bytes());
                ring[o + 20..o + 24].copy_from_slice(&KIND_HOLE.to_le_bytes());
                ring[o + 24..o + 32].copy_from_slice(&extra_out.to_le_bytes());
            }
        }
    }

    /// The `extra` of an entry whose key the gate returned (`k`).
    fn extra_of(_code: u32, _extra: u64, k: u64) -> u32 {
        k as u32
    }

    fn empty_ring(cap: u32) -> Vec<u8> {
        let mut b = vec![0u8; HEADER_BYTES + cap as usize * ENTRY_BYTES];
        b[4..8].copy_from_slice(&cap.to_le_bytes());
        b
    }

    #[test]
    fn wifimg_fiximgc_table_folds_keep_queue_identity() {
        use super::super::issue::allwhy::what_if::Scope;
        let mut b = empty_ring(8);
        let at = At { queue: 3, seq: 9, packet: 0x100, submit: 1 };
        lanes_name(&mut Some([0; 8]), &mut b, 9, 3, CODE_IMAGE_TABLE_ENTRY, 0, 61, 1);
        lanes_name(&mut None, &mut b, 9, 3, CODE_IMAGE_TABLE_ENTRY, 0, 61, 1);
        lanes_name(&mut Some([0; 8]), &mut b, 9, 4, CODE_IMAGE_TABLE_ENTRY, 0, 61, 1);
        for count in [61, 62] {
            let notes = [TableNote { at, entries: count, failed: Vec::new() }];
            let observed = read_observed_holes(&b, &notes, &mut Scope::default());
            assert_eq!(observed, read_holes::<DiagnosticTableKey>(&b, &notes));
            assert_eq!(observed.len(), 2);
            assert_eq!(observed[0].name, if count > 61 { "image_table_entry:unnoted" } else { "image_table_entry:beyond_entries" });
            assert_eq!(observed[0].at.unwrap().queue, 3);
            assert_eq!(observed[1].at.unwrap().queue, 4);
        }
    }

    /// The frame that overflowed the ring (1-1 under `--run-all`): a draw whose lanes all select a null image table entry. 100000 lanes
    /// of one refusal take one slot and no overflow; the entries are the same refusals the reader names, the CPU's notes included.
    #[test]
    fn a_hundred_thousand_lanes_of_one_refusal_take_one_slot() {
        let gate = || Some([0u32; 8]);
        let (mut g, mut ring) = (gate(), empty_ring(8));
        lanes_name(&mut g, &mut ring, 50006, u32::MAX, CODE_IMAGE_TABLE_ENTRY, 0, 4, 100_000);
        assert_eq!(u32_at(&ring, 0), 1);
        let h = holes_from_bytes(&ring);
        assert_eq!(h.iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["image_table_entry:unnoted"]);
        // Two entries of the same table (one tangle's mask, one more bit), and the same entry of another command (its own gate) and of the
        // same sequence number on a compute queue (its own gate).
        lanes_name(&mut g, &mut ring, 50006, u32::MAX, CODE_IMAGE_TABLE_ENTRY, 0, 5, 1000);
        let (mut g2, mut g3) = (gate(), gate());
        lanes_name(&mut g2, &mut ring, 50007, u32::MAX, CODE_IMAGE_TABLE_ENTRY, 0, 4, 1000);
        lanes_name(&mut g3, &mut ring, 50006, 1, CODE_IMAGE_TABLE_ENTRY, 0, 4, 1000);
        assert_eq!(u32_at(&ring, 0), 4);
        assert_eq!(u32_at(&ring, 8), 0, "no overflow");
        // (The reader keeps one hole for each (command number, entry), as it did: the compute queue's command 50006 is the graphics queue's.)
        assert_eq!(holes_from_bytes(&ring).len(), 3, "one hole each: (50006, 4), (50006, 5), (50007, 4)");
        // An out-of-range index is told apart by the index (past 64 too), a resource's refusal by the resource, not by its offsets.
        // (Two values of one gate word are each named by every tangle but the first's: `a_gate_names_each_refusal_once...` in `rdna`.)
        lanes_name(&mut gate(), &mut ring, 9, u32::MAX, CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, 64, 0, 100);
        lanes_name(&mut gate(), &mut ring, 10, u32::MAX, CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, 70, 0, 100);
        let mut g = gate();
        lanes_name(&mut g, &mut ring, 9, u32::MAX, CODE_GLOBAL_OUT_OF_EXTENT, 0x100, 2, 100);
        lanes_name(&mut g, &mut ring, 9, u32::MAX, CODE_GLOBAL_OUT_OF_EXTENT, 0x2000, 2, 100);
        assert_eq!(u32_at(&ring, 0), 7);
    }

    /// More distinct refusals than the ring has slots still give `ring_overflow`, now with what was lost: the count of refusals that asked for
    /// a slot and the first command that found the ring full.
    #[test]
    fn more_distinct_refusals_than_slots_still_overflow_and_say_where() {
        let mut ring = empty_ring(4);
        for entry in 0..6u32 {
            lanes_name(&mut Some([0u32; 8]), &mut ring, 100 + entry, u32::MAX, CODE_IMAGE_TABLE_ENTRY, 0, entry, 50);
        }
        assert_eq!((u32_at(&ring, 0), u32_at(&ring, 8)), (6, 105));
        let h = holes_from_bytes(&ring);
        assert_eq!(h.len(), 5);
        let over = h.last().unwrap();
        assert_eq!((over.name.as_str(), over.addr, over.detail), (RING_OVERFLOW, 6, Some(104)));
    }

    /// The refusals of every width (a sequence number past 2^17, a detail of 256 or more, a queue past 6) are named once like any other: each
    /// takes one slot however many lanes hit it, a ring too small for them says `ring_overflow` with the count of the refusals that asked and
    /// the first command that found the ring full.
    #[test]
    fn refusals_of_every_width_are_named_once_and_overflow_keeps_the_count_and_the_first_command() {
        let mut ring = empty_ring(4);
        let wide: [(u32, u32, u32, u32, u32); 6] = [
            (1 << 20, u32::MAX, CODE_IMAGE_TABLE_ENTRY, 0, 4),
            (u32::MAX, 0x50, CODE_IMAGE_TABLE_ENTRY, 0, 4),
            (7, 9, CODE_IMAGE_TABLE_ENTRY, 0, 300),
            (7, 9, CODE_IMAGE_TABLE_ENTRY, 0, u32::MAX - 1),
            (8, 9, CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, 0xFFFF_0000, 0),
            (9, u32::MAX - 1, CODE_GLOBAL_OUT_OF_EXTENT, 0x40, u32::MAX - 1),
        ];
        let which = [0, 1, 2, 3, 4, 5];
        let mut gates = vec![Some([0u32; 8]); 6];
        for (&w, &(seq, queue, code, addr, extra)) in which.iter().zip(&wide) {
            lanes_name(&mut gates[w], &mut ring, seq, queue, code, addr, extra, 1000);
        }
        // Six distinct refusals, six asks, four entries; the first command that found the ring full is the fifth.
        assert_eq!((u32_at(&ring, 0), u32_at(&ring, 8)), (6, 9));
        let h = holes_from_bytes(&ring);
        assert_eq!(h.len(), 5);
        let over = h.last().unwrap();
        assert_eq!((over.name.as_str(), over.addr, over.detail), (RING_OVERFLOW, 6, Some(8)));
    }

    /// A command with no gate block (the host's capacity ran out): every lane names its refusal, the reader folds the repeats of an entry
    /// and of a resource's extent (the smallest address), and nothing is lost.
    #[test]
    fn a_command_with_no_gate_names_every_lane_and_the_reader_folds_them() {
        let mut ring = empty_ring(64);
        lanes_name(&mut None, &mut ring, 5, u32::MAX, CODE_IMAGE_TABLE_ENTRY, 0, 4, 10);
        assert_eq!(u32_at(&ring, 0), 10);
        assert_eq!(holes_from_bytes(&ring).len(), 1, "one hole for (command, entry)");
        let b = ring_bytes(
            3,
            8,
            0,
            &[(6, CODE_GLOBAL_OUT_OF_EXTENT, 0x300, u32::MAX, KIND_HOLE), (6, CODE_GLOBAL_OUT_OF_EXTENT, 0x100, u32::MAX, KIND_HOLE), (6, CODE_GLOBAL_OUT_OF_EXTENT, 0x200, u32::MAX, KIND_HOLE)],
        );
        let h = holes_from_bytes(&b);
        assert_eq!(h.iter().map(|h| (h.name.as_str(), h.addr)).collect::<Vec<_>>(), [("global_out_of_extent", 0x100)]);
        // Another resource (`extra`) of the same command is another hole, and so is another command.
        let mut b = ring_bytes(3, 8, 0, &[(6, CODE_GLOBAL_OUT_OF_EXTENT, 0x300, u32::MAX, KIND_HOLE), (6, CODE_GLOBAL_OUT_OF_EXTENT, 0x100, u32::MAX, KIND_HOLE), (7, CODE_GLOBAL_OUT_OF_EXTENT, 0x200, u32::MAX, KIND_HOLE)]);
        b[HEADER_BYTES + ENTRY_BYTES + 24] = 9;
        assert_eq!(holes_from_bytes(&b).len(), 3);
    }

    /// An entry mask is one hole for each bit, each named from the CPU's note of its command, once for each (command, entry) (a lone entry of
    /// the same command is not named twice).
    #[test]
    fn an_entry_mask_is_one_hole_for_each_bit() {
        let at = At { queue: 4_294_967_295, submit: 0, packet: 0x1000, seq: 9 };
        let notes = [TableNote { at, entries: 3, failed: vec![(1, "texture_unmapped".to_string(), 0xa000)] }];
        let mut b = ring_bytes(3, 8, 0, &[(9, CODE_IMAGE_TABLE_ENTRY_MASK, 0, u32::MAX, KIND_HOLE), (9, CODE_IMAGE_TABLE_ENTRY, 0, u32::MAX, KIND_HOLE), (9, CODE_IMAGE_TABLE_ENTRY_MASK, 0, u32::MAX, KIND_HOLE)]);
        let set = |b: &mut Vec<u8>, i: usize, v: u64| {
            let o = HEADER_BYTES + i * ENTRY_BYTES + 24;
            b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        };
        set(&mut b, 0, 1 << 1 | 1 << 7 | 1 << 63);
        set(&mut b, 1, 7);
        set(&mut b, 2, 1 << 1);
        let h = holes_from_bytes_with(&b, &notes);
        let names: Vec<(&str, u64)> = h.iter().map(|h| (h.name.as_str(), h.addr)).collect();
        assert_eq!(names, [("image_table_entry:texture_unmapped", 0xa000), ("image_table_entry:beyond_entries", 0), ("image_table_entry:beyond_entries", 0)]);
        assert!(h.iter().all(|h| h.at == Some(at)));
    }

    #[test]
    fn table_holes_with_equal_sequence_and_entry_keep_both_original_queues() {
        let a = At { queue: 0, submit: 1, packet: 0x1000, seq: 9 };
        let b = At { queue: 0x50, packet: 0x2000, ..a };
        let notes = [
            TableNote { at: b, entries: 1, failed: vec![(0, "texture_format".into(), 0x8000)] },
            TableNote { at: a, entries: 1, failed: vec![(0, "texture_unmapped".into(), 0x9000)] },
        ];
        let mut bytes = ring_bytes(3, 8, 0, &[
            (9, CODE_IMAGE_TABLE_ENTRY_MASK, 0, a.queue, KIND_HOLE),
            (9, CODE_IMAGE_TABLE_ENTRY, 0, b.queue, KIND_HOLE),
            (9, CODE_IMAGE_TABLE_ENTRY, 0, a.queue, KIND_HOLE),
        ]);
        bytes[HEADER_BYTES + 24] = 1;
        assert_eq!(holes_from_bytes_with(&bytes, &notes).len(), 1, "legacy fold");
        let holes = read_holes::<DiagnosticTableKey>(&bytes, &notes);
        assert_eq!(holes.iter().map(|h| (h.at, h.name.as_str(), h.addr)).collect::<Vec<_>>(), [
            (Some(a), "image_table_entry:texture_unmapped", 0x9000),
            (Some(b), "image_table_entry:texture_format", 0x8000),
        ]);
    }

    #[test]
    fn an_unknown_code_or_kind_is_named_not_dropped() {
        let h = holes_from_bytes(&ring_bytes(2, 4, 0, &[(1, 99, 0x20, 0, KIND_HOLE), (1, 1, 0x30, 0, 7)]));
        assert_eq!(h.iter().map(|h| (h.name.as_str(), h.addr)).collect::<Vec<_>>(), [(RING_CODE_UNKNOWN, 0x20), (RING_CODE_UNKNOWN, 0x30)]);
    }

    /// The image table's shader refusals: an index of 70 is one hole with the index, an entry the CPU left at the null
    /// slot is named by the CPU's reason for it, and a lane that repeats a refusal does not repeat the hole.
    #[test]
    fn image_table_refusals_name_the_index_and_the_cpus_reason() {
        let at = At { queue: 4_294_967_295, submit: 0, packet: 0x1000, seq: 9 };
        let notes = [TableNote { at, entries: 3, failed: vec![(1, "texture_unmapped".to_string(), 0xa000)] }];
        let mut b = ring_bytes(
            5,
            16,
            0,
            &[
                (9, CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, 70, 0, KIND_HOLE),
                (9, CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, 70, 0, KIND_HOLE),
                (9, CODE_IMAGE_TABLE_ENTRY, 0, 0, KIND_HOLE),
                (9, CODE_IMAGE_TABLE_ENTRY, 0, 0, KIND_HOLE),
                (9, CODE_IMAGE_TABLE_ENTRY, 0, 0, KIND_HOLE),
            ],
        );
        for (i, entry) in [0u64, 1, 7].into_iter().enumerate() {
            let o = HEADER_BYTES + (2 + i) * ENTRY_BYTES + 24;
            b[o..o + 8].copy_from_slice(&entry.to_le_bytes());
        }
        let h = holes_from_bytes_with(&b, &notes);
        let names: Vec<(&str, u64)> = h.iter().map(|h| (h.name.as_str(), h.addr)).collect();
        assert_eq!(
            names,
            [
                ("image_table_index_out_of_range", 70),
                ("image_table_entry:unnoted", 0),
                ("image_table_entry:texture_unmapped", 0xa000),
                ("image_table_entry:beyond_entries", 0)
            ]
        );
        assert_eq!(h[0].at, Some(at));
    }

    /// Needs a device: `cargo test ... ring_on_the_device -- --ignored`. A reset writes the header; seeded entries
    /// come back through the host after a fence.
    #[test]
    #[ignore]
    fn ring_on_the_device() {
        let _device = crate::mem::test_state::DEVICE.lock();
        crate::gpu::vk::init().unwrap();
        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
        let mut r = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
        r.submit_wait().unwrap();
        let ring = r.ring();
        let b = ring.bytes();
        assert_eq!((u32_at(&b, 0), u32_at(&b, 4), u32_at(&b, 8)), (0, CAP, 0), "reset by the recorder");
        assert!(ring.holes_after_fence().is_empty());
        ring.seed(&ring_bytes(1, CAP, 0, &[(9, CODE_DESC_GPU_DST_SEL_ONE, 0x1234, 1, KIND_HOLE)]));
        let h = ring.holes_after_fence();
        assert_eq!((h.len(), h[0].addr), (1, 0x1234));
    }
}
