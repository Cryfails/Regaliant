//! The slot resolver of the owned pass close: named refusals, and native index and buffer answers from our own
//! upload arena.
//!
//! `RresSlots` is the close-time resolve (`resolve_index`, `resolve_resource`, `finish`), and the adapter that lets the
//! current `SlotResolver` trait call it. Every input check that needs only the draw's own words is done here and
//! refuses by name. A valid index or plain vertex-stage buffer is copied once, guest to arena, through
//! `GuestWords::copy` (the checked walk pinned to the part's mapping generation) into bytes the pass reserved in a
//! `PassBytes` arena. The answer points at the arena, never at the fe2 mirror or the old image cache (no `place_try`,
//! `view_try` or `sampler_try` call). An image still refuses `rres_native_source_missing`. A sampler is answered from
//! the native frozen sampler store (`rres_sampler`, native: not yet checked) when the resolver was given one
//! (`with_samplers`); without one it refuses `rres_native_source_missing` as before. A pixel-stage resource still
//! refuses `rres_pixel_words_unread` (F6).
//!
//! No answer is staged until the pass is proven: `finish` checks the write set and hands back a `Closing` that holds
//! every answer; `Closing::commit` runs the settle, the re-read and the batch check in that order and releases the
//! answers only if all three pass. Any refusal drops every answer.
//!
//! A copy needs the copy stamp the pass's settle epoch came with (`rres_settle::CopySettle::begin`), given to
//! `RresSlots::with_stamp`: without one every copy refuses `rres_copy_epoch_missing`, before anything is reserved.
//! `Closing::commit` hands the settle that stamp, the reads and the write set.
//!
//! Off is zero work: nothing builds an `RresSlots` unless the caller does, and no caller is wired yet.
//! The refusal names come first from the check order below; none defaults a width, a size, a format or a layout.

#![allow(dead_code)]

use std::collections::HashMap;

use ash::vk;
use rdna::translate::ResSpec;

use super::rres_sampler::SamplerStore;
use super::rres_settle::CopyStamp;
use super::direct::{
    bindings::{Descriptor, GuestWords, INFO_DWORDS},
    derive::Index,
    plan::{Kind, LoweredResource},
    walk::IndexBinding,
};
use crate::gpu::desc::{Tsharp, Vsharp};
use crate::gpu::images::ImageKey;
use crate::mem::GuestCopyError;

/// A named refusal of one index or resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct SlotRefusal(pub &'static str);

/// The pass's own upload arena, as the resolver sees it. The per-pass arena implements this; it is all the resolver
/// assumes of it. `reserve` hands back the offset and the writable bytes of one range, `len` bytes long, aligned to
/// `align`. `bytes` reads a range back for the re-read.
pub(in crate::gpu) trait PassBytes {
    fn reserve(&mut self, len: u64, align: u64) -> Result<(u64, &mut [u8]), SlotRefusal>;
    fn bytes(&self, offset: u64, len: u64) -> Option<&[u8]>;
    fn buffer(&self) -> vk::Buffer;
    fn storage_align(&self) -> u64;
    fn max_storage_range(&self) -> u64;
}

/// Index width is not 2 or 4 bytes.
pub(in crate::gpu::native_pass) const INDEX_WIDTH: &str = "rres_index_width";
/// Count times width overflows or is zero.
pub(in crate::gpu::native_pass) const INDEX_SIZE: &str = "rres_index_size";
/// The index base is null.
pub(in crate::gpu::native_pass) const INDEX_NULL: &str = "rres_index_null";
/// The index base is not a multiple of the width.
pub(in crate::gpu::native_pass) const INDEX_UNALIGNED: &str = "rres_index_unaligned";
/// The draw's indirect record was not read (no proven first and count).
pub(in crate::gpu::native_pass) const INDEX_ARGS_UNREAD: &str = "rres_index_args_unread";
/// The draw's first plus count is past the index buffer's element count.
pub(in crate::gpu::native_pass) const INDEX_ARGS_OVER: &str = "rres_index_args_over";
/// The index range is outside the guest's addresses.
pub(in crate::gpu::native_pass) const INDEX_RANGE: &str = "rres_index_range";
/// The resource is written, or not a plain buffer.
pub(in crate::gpu::native_pass) const BUFFER_KIND: &str = "rres_buffer_kind";
/// The raw words are not 4, 8 and 4 for a buffer, image and sampler.
pub(in crate::gpu::native_pass) const WORDS_SHAPE: &str = "rres_words_shape";
/// The V# has no size, a zero size or one over `u32::MAX`.
pub(in crate::gpu::native_pass) const BUFFER_UNSIZED: &str = "rres_buffer_unsized";
/// The V# range is outside the guest's addresses.
pub(in crate::gpu::native_pass) const BUFFER_RANGE: &str = "rres_buffer_range";
/// The padded buffer range is over the device's largest storage range.
pub(in crate::gpu::native_pass) const BUFFER_SHORT: &str = "rres_buffer_short";
/// The arena's storage alignment is zero, or its bias does not fit an info word.
pub(in crate::gpu::native_pass) const BUFFER_ALIGN: &str = "rres_buffer_align";
/// Pixel-stage descriptor words are not read by a proven read yet (F6).
pub(in crate::gpu::native_pass) const PIXEL_WORDS_UNREAD: &str = "rres_pixel_words_unread";
/// No `ResSpec` was given, or the words do not match it.
pub(in crate::gpu::native_pass) const SPEC_UNPROVEN: &str = "rres_spec_unproven";
/// Every input is valid, and there is no native source for the answer.
pub(in crate::gpu::native_pass) const NATIVE_SOURCE_MISSING: &str = "rres_native_source_missing";
/// A copy was asked of a resolver built without a copy stamp (`RresSlots::new`): no settle epoch was taken at the
/// pass's open, so nothing may be copied.
pub(in crate::gpu::native_pass) const COPY_EPOCH_MISSING: &str = "rres_copy_epoch_missing";
/// The copy read a range the MEM table does not hold readable.
pub(in crate::gpu::native_pass) const COPY_TABLE: &str = "rres_copy_table";
/// The mapping moved since the part opened.
pub(in crate::gpu::native_pass) const COPY_GENERATION: &str = "rres_copy_generation";
/// The range is armed (write-protected for the forward layer).
pub(in crate::gpu::native_pass) const COPY_ARMED: &str = "rres_copy_armed";
/// The copy faulted.
pub(in crate::gpu::native_pass) const COPY_FAULT: &str = "rres_copy_fault";
/// The arena gave back fewer bytes than the range it reserved.
pub(in crate::gpu::native_pass) const RESERVE_LEN: &str = "rres_slot_reserve_len";
/// A copied range overlaps the pass's attachments or a member's written range.
pub(in crate::gpu::native_pass) const COPY_PASS_WRITTEN: &str = "rres_copy_pass_written";
/// A byte of a copied range is not what the guest holds now.
pub(in crate::gpu::native_pass) const REREAD_MOVED: &str = "rres_reread_moved";
/// The re-read could not read a copied range back from the arena.
pub(in crate::gpu::native_pass) const REREAD_ARENA: &str = "rres_reread_arena";
pub(in crate::gpu::native_pass) const REREAD_TABLE: &str = "rres_reread_table";
pub(in crate::gpu::native_pass) const REREAD_GENERATION: &str = "rres_reread_generation";
pub(in crate::gpu::native_pass) const REREAD_ARMED: &str = "rres_reread_armed";
pub(in crate::gpu::native_pass) const REREAD_FAULT: &str = "rres_reread_fault";

fn copy_name(error: GuestCopyError) -> &'static str {
    match error {
        GuestCopyError::Table => COPY_TABLE,
        GuestCopyError::Generation => COPY_GENERATION,
        GuestCopyError::Armed => COPY_ARMED,
        GuestCopyError::Fault => COPY_FAULT,
    }
}

fn reread_name(error: GuestCopyError) -> &'static str {
    match error {
        GuestCopyError::Table => REREAD_TABLE,
        GuestCopyError::Generation => REREAD_GENERATION,
        GuestCopyError::Armed => REREAD_ARMED,
        GuestCopyError::Fault => REREAD_FAULT,
    }
}

/// One draw's first index and index count, from the proven indirect record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct IndexArgs {
    pub first: u32,
    pub count: u32,
}

/// One range copied guest to arena. `offset` is where the guest's first byte (`base`) landed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Copied {
    pub base: u64,
    pub len: u64,
    pub offset: u64,
}

/// One answer the walk gets for a draw.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) enum Answer {
    Index(IndexBinding),
    Resource(Descriptor, [u32; INFO_DWORDS]),
}

/// What a close hands back once it is proven. Never seen before the settle, the re-read and the batch check pass.
#[derive(Default)]
pub(in crate::gpu::native_pass) struct SlotAnswers {
    /// Every answer given, in call order.
    pub answers: Vec<Answer>,
    /// The distinct guest ranges read, unsorted.
    pub reads: Vec<(u64, u64)>,
    pub copied: Vec<Copied>,
    /// Empty until M5 (images).
    pub sampled: Vec<ImageKey>,
}

/// What the settle of a close is handed: the stamp the resolver was built with (none: it had none), the distinct guest
/// ranges read, and the write set `finish` was given.
pub(in crate::gpu::native_pass) struct CopyReads<'a> {
    pub stamp: Option<CopyStamp>,
    pub reads: &'a [(u64, u64)],
    pub written: &'a [(u64, u64)],
}

/// The close after `finish`: its answers are held back. Run the settle on `reads`, the re-read on `copied`, then the
/// batch check, through `commit`. It keeps the copy stamp and the write set for the settle.
pub(in crate::gpu::native_pass) struct Closing {
    out: SlotAnswers,
    stamp: Option<CopyStamp>,
    written: Vec<(u64, u64)>,
}

impl Closing {
    pub(in crate::gpu::native_pass) fn reads(&self) -> &[(u64, u64)] { &self.out.reads }

    pub(in crate::gpu::native_pass) fn copied(&self) -> &[Copied] { &self.out.copied }

    /// Runs `settle` (on the stamp, the reads and the write set), then `reread` (on the copies), then `batch`, stopping
    /// at the first refusal. Only when all three pass are the answers given out; any refusal drops every one. A
    /// `&'static str` refusal keeps its own name.
    pub(in crate::gpu::native_pass) fn commit(
        self,
        settle: impl FnOnce(CopyReads<'_>) -> Result<(), &'static str>,
        reread: impl FnOnce(&[Copied]) -> Result<(), SlotRefusal>,
        batch: impl FnOnce() -> Result<(), &'static str>,
    ) -> Result<SlotAnswers, SlotRefusal> {
        settle(CopyReads { stamp: self.stamp, reads: &self.out.reads, written: &self.written }).map_err(SlotRefusal)?;
        reread(&self.out.copied)?;
        batch().map_err(SlotRefusal)?;
        Ok(self.out)
    }
}

/// What `resolve_resource` accepted after the input checks.
enum Checked {
    Buffer { v: Vsharp, size: u64 },
    Image,
    Sampler { s: [u32; 4], compare: bool },
}

/// The seen-range key: (guest base, length, alignment, reserved range length). The reserved length tells an index copy
/// from a padded buffer copy of the same bytes.
type SeenKey = (u64, u64, u64, u64);

/// The close-time resolver. It holds the pass's arena and the guest's memory, and no walk, executor or cache handle:
/// it cannot call the old core.
pub(in crate::gpu::native_pass) struct RresSlots<'a> {
    bytes: &'a mut dyn PassBytes,
    mem: &'a mut dyn GuestWords,
    /// One copy per distinct range: key to the arena offset of the reserved range.
    seen: HashMap<SeenKey, u64>,
    out: SlotAnswers,
    /// The first refusal the `SlotResolver` adapter saw.
    refused: Option<&'static str>,
    /// The copy stamp of the pass (its settle epoch was taken with it). None: nothing may be copied.
    stamp: Option<CopyStamp>,
    /// The native sampler store. None: a sampler refuses `rres_native_source_missing`.
    samplers: Option<&'a SamplerStore>,
}

impl<'a> RresSlots<'a> {
    /// A resolver with no copy stamp: it answers what needs no copy and refuses every copy
    /// (`rres_copy_epoch_missing`).
    pub(in crate::gpu::native_pass) fn new(bytes: &'a mut dyn PassBytes, mem: &'a mut dyn GuestWords) -> Self {
        Self { bytes, mem, seen: HashMap::new(), out: SlotAnswers::default(), refused: None, stamp: None, samplers: None }
    }

    /// A resolver whose copies are settled by the epoch `stamp` came with (`CopySettle::begin`).
    pub(in crate::gpu::native_pass) fn with_stamp(bytes: &'a mut dyn PassBytes, mem: &'a mut dyn GuestWords, stamp: CopyStamp) -> Self {
        Self { stamp: Some(stamp), ..Self::new(bytes, mem) }
    }

    /// Answers samplers from the native frozen store `samplers` (native: not yet checked). Without it a sampler
    /// refuses `rres_native_source_missing`.
    pub(in crate::gpu::native_pass) fn with_samplers(self, samplers: &'a SamplerStore) -> Self {
        Self { samplers: Some(samplers), ..self }
    }

    /// The first refusal name the adapter saw, if any.
    pub(in crate::gpu::native_pass) fn refused(&self) -> Option<&'static str> { self.refused }

    /// One draw's index binding. `args` is the draw's first and count from the proven indirect record.
    pub(in crate::gpu::native_pass) fn resolve_index(
        &mut self, index: Index, args: Option<IndexArgs>,
    ) -> Result<IndexBinding, SlotRefusal> {
        let size = check_index(index)?;
        let args = args.ok_or(SlotRefusal(INDEX_ARGS_UNREAD))?;
        if u64::from(args.first) + u64::from(args.count) > u64::from(index.count) {
            return Err(SlotRefusal(INDEX_ARGS_OVER));
        }
        if !crate::gpu::cp::valid(index.base, size) { return Err(SlotRefusal(INDEX_RANGE)); }
        let offset = self.copy(index.base, size, 4, 0, size)?;
        let format = if index.width == 4 { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 };
        let binding = IndexBinding { buffer: self.bytes.buffer(), offset, format };
        self.out.answers.push(Answer::Index(binding));
        Ok(binding)
    }

    pub(in crate::gpu::native_pass) fn resolve_resource(
        &mut self, resource: &LoweredResource, spec: Option<&ResSpec>, pixel: bool, raw: &[u32],
    ) -> Result<(Descriptor, [u32; INFO_DWORDS]), SlotRefusal> {
        match check_resource(resource, spec, pixel, raw)? {
            Checked::Buffer { v, size } => self.resolve_buffer(resource, &v, size),
            Checked::Image => Err(SlotRefusal(NATIVE_SOURCE_MISSING)),
            Checked::Sampler { s, compare } => self.resolve_sampler(resource, s, compare),
        }
    }

    /// A sampler is the native store's engine object for the game's exact words and the recipe's compare flag. Its
    /// refusals keep their own `rres_sampler_*` names. The info words of a sampler are zero.
    fn resolve_sampler(
        &mut self, resource: &LoweredResource, s: [u32; 4], compare: bool,
    ) -> Result<(Descriptor, [u32; INFO_DWORDS]), SlotRefusal> {
        let store = self.samplers.ok_or(SlotRefusal(NATIVE_SOURCE_MISSING))?;
        let sampler = store.get(s, compare).map_err(|refusal| SlotRefusal(refusal.name))?;
        let descriptor = Descriptor::Sampler(resource.binding, sampler);
        let info = [0; INFO_DWORDS];
        self.out.answers.push(Answer::Resource(descriptor, info));
        Ok((descriptor, info))
    }

    /// A buffer is copied to an arena offset aligned to the device's storage alignment, with the guest base's low bits
    /// kept as the bias, so a dword load lands where the game's did. The head and tail of the padded range are zero.
    fn resolve_buffer(
        &mut self, resource: &LoweredResource, v: &Vsharp, size: u64,
    ) -> Result<(Descriptor, [u32; INFO_DWORDS]), SlotRefusal> {
        let align = self.bytes.storage_align();
        if align == 0 { return Err(SlotRefusal(BUFFER_ALIGN)); }
        let bias = v.base % align;
        let bias_word = u32::try_from(bias).map_err(|_| SlotRefusal(BUFFER_ALIGN))?;
        let range = bias.checked_add(size).map(|n| n.next_multiple_of(4)).filter(|&n| n <= self.bytes.max_storage_range())
            .ok_or(SlotRefusal(BUFFER_SHORT))?;
        let offset = self.copy(v.base, size, align, bias, range)?;
        let descriptor = Descriptor::Buffer(resource.binding, vk::DescriptorBufferInfo { buffer: self.bytes.buffer(), offset, range });
        let info = [bias_word, v.stride, size as u32, v.index_limit()];
        self.out.answers.push(Answer::Resource(descriptor, info));
        Ok((descriptor, info))
    }

    /// One copy per distinct range. Reserves `range` bytes aligned to `align`, zeroes the `bias` bytes before the guest's
    /// and the pad after, and copies `len` guest bytes at `bias`. Bytes reserved before a refusal stay charged. Returns
    /// the offset of the reserved range.
    fn copy(&mut self, base: u64, len: u64, align: u64, bias: u64, range: u64) -> Result<u64, SlotRefusal> {
        // No stamp, no copy: checked before the seen lookup and before anything is reserved.
        if self.stamp.is_none() { return Err(SlotRefusal(COPY_EPOCH_MISSING)); }
        let key = (base, len, align, range);
        if let Some(&offset) = self.seen.get(&key) { return Ok(offset); }
        let (offset, slice) = self.bytes.reserve(range, align)?;
        let slice = slice.get_mut(..range as usize).ok_or(SlotRefusal(RESERVE_LEN))?;
        let (head, tail) = (bias as usize, (bias + len) as usize);
        slice[..head].fill(0);
        self.mem.copy(base, &mut slice[head..tail]).map_err(|error| SlotRefusal(copy_name(error)))?;
        slice[tail..].fill(0);
        self.seen.insert(key, offset);
        self.out.reads.push((base, len));
        self.out.copied.push(Copied { base, len, offset: offset + bias });
        Ok(offset)
    }

    /// Ends the resolve. Every copied range must be disjoint from `written` (the pass's depth and color attachments and
    /// every member's written range, from the caller), else `rres_copy_pass_written`. The answers stay held in the
    /// `Closing` until `commit`.
    pub(in crate::gpu::native_pass) fn finish(self, written: &[(u64, u64)]) -> Result<Closing, SlotRefusal> {
        for copied in &self.out.copied {
            if written.iter().any(|&w| overlaps((copied.base, copied.len), w)) {
                return Err(SlotRefusal(COPY_PASS_WRITTEN));
            }
        }
        Ok(Closing { out: self.out, stamp: self.stamp, written: written.to_vec() })
    }

    fn note(&mut self, refusal: SlotRefusal) {
        self.refused.get_or_insert(refusal.0);
    }
}

/// Whether two (base, len) ranges share a byte. An empty range shares none.
fn overlaps(a: (u64, u64), b: (u64, u64)) -> bool {
    let (a_end, b_end) = (u128::from(a.0) + u128::from(a.1), u128::from(b.0) + u128::from(b.1));
    a.1 != 0 && b.1 != 0 && u128::from(a.0) < b_end && u128::from(b.0) < a_end
}

/// The re-read (the settle's re-read rule, only after the settle says `Proven`): every copied guest range read again
/// in 4 KiB chunks and compared with the arena's bytes. A difference refuses `rres_reread_moved`; a failed read keeps
/// its own `rres_reread_<error>` name.
pub(in crate::gpu::native_pass) fn reread(
    copied: &[Copied], bytes: &dyn PassBytes, mem: &mut dyn GuestWords,
) -> Result<(), SlotRefusal> {
    let mut chunk = [0u8; 4096];
    for c in copied {
        let mut done = 0u64;
        while done < c.len {
            let n = (c.len - done).min(chunk.len() as u64);
            let again = &mut chunk[..n as usize];
            mem.copy(c.base + done, again).map_err(|error| SlotRefusal(reread_name(error)))?;
            let ours = c.offset.checked_add(done).and_then(|at| bytes.bytes(at, n))
                .filter(|ours| ours.len() as u64 == n).ok_or(SlotRefusal(REREAD_ARENA))?;
            if ours != &*again { return Err(SlotRefusal(REREAD_MOVED)); }
            done += n;
        }
    }
    Ok(())
}

/// The index's input checks. `Index.width` is in bytes (2 or 4).
fn check_index(index: Index) -> Result<u64, SlotRefusal> {
    if index.width != 2 && index.width != 4 { return Err(SlotRefusal(INDEX_WIDTH)); }
    let size = u64::from(index.count).checked_mul(u64::from(index.width))
        .filter(|&size| size > 0).ok_or(SlotRefusal(INDEX_SIZE))?;
    if index.base == 0 { return Err(SlotRefusal(INDEX_NULL)); }
    if index.base % u64::from(index.width) != 0 { return Err(SlotRefusal(INDEX_UNALIGNED)); }
    Ok(size)
}

/// The resource's input checks, in order: kind, words shape, pixel, spec, then the words' own values.
fn check_resource(resource: &LoweredResource, spec: Option<&ResSpec>, pixel: bool, raw: &[u32]) -> Result<Checked, SlotRefusal> {
    if resource.kind == Kind::Buffer && (resource.written || resource.global != Some(false)) {
        return Err(SlotRefusal(BUFFER_KIND));
    }
    let shape = match resource.kind { Kind::Buffer => 4, Kind::Image => 8, Kind::Sampler { .. } => 4 };
    if raw.len() != shape { return Err(SlotRefusal(WORDS_SHAPE)); }
    if pixel { return Err(SlotRefusal(PIXEL_WORDS_UNREAD)); }
    let spec = spec.ok_or(SlotRefusal(SPEC_UNPROVEN))?;
    match (resource.kind, spec) {
        (Kind::Buffer, ResSpec::Buffer { format, dst_sel }) => {
            let v = Vsharp::decode(raw);
            if (v.format, v.dst_sel) != (*format, *dst_sel) { return Err(SlotRefusal(SPEC_UNPROVEN)); }
            let size = v.byte_size().filter(|&n| n > 0 && n <= u64::from(u32::MAX)).ok_or(SlotRefusal(BUFFER_UNSIZED))?;
            if !crate::gpu::cp::valid(v.base, size) { return Err(SlotRefusal(BUFFER_RANGE)); }
            Ok(Checked::Buffer { v, size })
        }
        (Kind::Image, ResSpec::Image { dim, .. }) => {
            let t = Tsharp::decode(raw);
            if rdna::translate::ImageDim::from_type(t.ty, t.depth) != Some(*dim) { return Err(SlotRefusal(SPEC_UNPROVEN)); }
            Ok(Checked::Image)
        }
        (Kind::Sampler { compare }, ResSpec::Sampler) => Ok(Checked::Sampler { s: [raw[0], raw[1], raw[2], raw[3]], compare }),
        _ => Err(SlotRefusal(SPEC_UNPROVEN)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use rdna::translate::{ImageDim, NumClass};

    fn index(base: u64, count: u32, width: u8) -> Index { Index { base, count, width } }

    fn resource(kind: Kind, written: bool, global: Option<bool>) -> LoweredResource {
        LoweredResource {
            kind, resource: 0, binding: 1, info_dst: 0, written, global,
            words: Default::default(), descriptor: Default::default(),
        }
    }

    fn buffer() -> LoweredResource { resource(Kind::Buffer, false, Some(false)) }
    fn image() -> LoweredResource { resource(Kind::Image, false, None) }
    fn sampler() -> LoweredResource { resource(Kind::Sampler { compare: false }, false, None) }

    const FORMAT: u8 = 75;
    const DST: u16 = 0xfac;
    const BASE: u64 = 0x4_0000_1000;

    fn vsharp(base: u64, stride: u32, records: u32, oob: u32) -> [u32; 4] {
        [base as u32, (base >> 32) as u32 | (stride << 16), records, u32::from(DST) | (u32::from(FORMAT) << 12) | (oob << 28)]
    }

    fn spec_buffer() -> ResSpec { ResSpec::Buffer { format: FORMAT, dst_sel: DST } }
    fn spec_image() -> ResSpec { ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false } }
    fn tsharp(ty: u32) -> [u32; 8] { [0, 0, 0, ty << 28, 0, 0, 0, 0] }

    fn name<T>(r: Result<T, SlotRefusal>) -> &'static str { match r { Err(refusal) => refusal.0, Ok(_) => panic!("accepted") } }

    /// The byte the pattern memory holds at a guest address: never zero, so a zeroed pad shows.
    fn pat(address: u64) -> u8 { (address as u8).wrapping_mul(29) | 0x40 }

    fn pattern(base: u64, len: u64) -> Vec<u8> { (0..len).map(|i| pat(base + i)).collect() }

    /// A Vec-backed `PassBytes`, filled with 0xEE so a pad that is not zeroed shows.
    struct Arena {
        mem: Vec<u8>,
        used: u64,
        align: u64,
        max: u64,
        reserves: u64,
        short_slice: bool,
    }

    impl Arena {
        fn new(len: usize, align: u64, max: u64) -> Self { Self { mem: vec![0xee; len], used: 0, align, max, reserves: 0, short_slice: false } }
    }

    impl PassBytes for Arena {
        fn reserve(&mut self, len: u64, align: u64) -> Result<(u64, &mut [u8]), SlotRefusal> {
            if len == 0 { return Err(SlotRefusal("rres_arena_range")); }
            let start = self.used.next_multiple_of(align);
            let end = start + len;
            if end > self.mem.len() as u64 { return Err(SlotRefusal("rres_arena_full")); }
            self.used = end;
            self.reserves += 1;
            let end = if self.short_slice { end - 1 } else { end };
            Ok((start, &mut self.mem[start as usize..end as usize]))
        }

        fn bytes(&self, offset: u64, len: u64) -> Option<&[u8]> {
            self.mem.get(usize::try_from(offset).ok()?..usize::try_from(offset.checked_add(len)?).ok()?)
        }

        fn buffer(&self) -> vk::Buffer { vk::Buffer::from_raw(12) }
        fn storage_align(&self) -> u64 { self.align }
        fn max_storage_range(&self) -> u64 { self.max }
    }

    /// Guest memory that is the pattern everywhere. `error` fails the copy with that number (1 is the first);
    /// `xor_after` flips the low bit of one byte for every copy past that number.
    #[derive(Default)]
    struct Pattern {
        copies: u64,
        error: Option<(u64, GuestCopyError)>,
        xor_after: Option<(u64, u64)>,
    }

    impl GuestWords for Pattern {
        fn copy(&mut self, address: u64, out: &mut [u8]) -> Result<(), GuestCopyError> {
            self.copies += 1;
            if let Some((at, error)) = self.error { if self.copies == at { return Err(error); } }
            for (i, byte) in out.iter_mut().enumerate() {
                let at = address + i as u64;
                *byte = pat(at);
                if let Some((after, target)) = self.xor_after { if self.copies > after && target == at { *byte ^= 1; } }
            }
            Ok(())
        }

        fn forwarded(&mut self, _address: u64, _guest: u32) -> crate::gpu::forward::PacketWord {
            panic!("the slot resolver never asks the forward layer")
        }
    }

    struct Rig {
        arena: Arena,
        mem: Pattern,
    }

    impl Rig {
        fn new() -> Self { Self { arena: Arena::new(1 << 16, 16, 1 << 20), mem: Pattern::default() } }
        fn slots(&mut self) -> RresSlots<'_> { RresSlots::with_stamp(&mut self.arena, &mut self.mem, CopyStamp::test(7)) }
    }

    fn args(first: u32, count: u32) -> Option<IndexArgs> { Some(IndexArgs { first, count }) }

    fn buffer_name(v: &[u32], spec: Option<&ResSpec>, r: &LoweredResource, pixel: bool) -> &'static str {
        let mut rig = Rig::new();
        let result = rig.slots().resolve_resource(r, spec, pixel, v);
        name(result)
    }

    fn resolve_buffer(rig: &mut Rig, words: &[u32; 4]) -> (Descriptor, [u32; INFO_DWORDS]) {
        rig.slots().resolve_resource(&buffer(), Some(&spec_buffer()), false, words).unwrap_or_else(|r| panic!("refused {}", r.0))
    }

    fn buffer_info(d: Descriptor) -> (u32, vk::DescriptorBufferInfo) {
        match d { Descriptor::Buffer(binding, info) => (binding, info), _ => panic!("not a buffer") }
    }

    #[test]
    fn rres_slot_index_checks_refuse_by_name() {
        let mut rig = Rig::new();
        let mut slots = rig.slots();
        assert_eq!(name(slots.resolve_index(index(0x1000, 3, 8), args(0, 3))), INDEX_WIDTH);
        assert_eq!(name(slots.resolve_index(index(0x1000, 3, 0), args(0, 3))), INDEX_WIDTH);
        assert_eq!(name(slots.resolve_index(index(0x1000, 0, 2), args(0, 0))), INDEX_SIZE);
        assert_eq!(name(slots.resolve_index(index(0, 3, 2), args(0, 3))), INDEX_NULL);
        assert_eq!(name(slots.resolve_index(index(0x1002, 3, 4), args(0, 3))), INDEX_UNALIGNED);
        assert_eq!(name(slots.resolve_index(index(0x1001, 3, 2), args(0, 3))), INDEX_UNALIGNED);
        assert_eq!(check_index(index(0x1000, 3, 4)).unwrap(), 12);
        assert_eq!(check_index(index(0x1002, u32::MAX, 2)).unwrap(), u64::from(u32::MAX) * 2);
        drop(slots);
        assert_eq!(rig.arena.reserves, 0);
    }

    #[test]
    fn rres_slot_index_args_and_range_refuse_by_name() {
        let mut rig = Rig::new();
        let mut slots = rig.slots();
        let ix = index(BASE, 6, 2);
        assert_eq!(name(slots.resolve_index(ix, None)), INDEX_ARGS_UNREAD);
        assert_eq!(name(slots.resolve_index(ix, args(4, 3))), INDEX_ARGS_OVER);
        assert_eq!(name(slots.resolve_index(ix, args(0, 7))), INDEX_ARGS_OVER);
        assert_eq!(name(slots.resolve_index(ix, args(u32::MAX, u32::MAX))), INDEX_ARGS_OVER);
        // Outside the guest's addresses, with valid args.
        assert_eq!(name(slots.resolve_index(index(0x1000, 6, 2), args(0, 6))), INDEX_RANGE);
        assert_eq!(name(slots.resolve_index(index(0x7ff_ffff_fffe, 6, 2), args(0, 6))), INDEX_RANGE);
        // The args window up to the buffer's last element passes, and an empty window at the end too.
        assert!(slots.resolve_index(ix, args(3, 3)).is_ok());
        assert!(slots.resolve_index(ix, args(6, 0)).is_ok());
        drop(slots);
        assert_eq!(rig.arena.reserves, 1);
    }

    #[test]
    fn rres_slot_valid_index_copies_the_right_bytes() {
        for (base, width) in [(BASE, 2u8), (BASE, 4), (BASE + 2, 2), (BASE + 12, 4)] {
            let mut rig = Rig::new();
            let ix = index(base, 5, width);
            let binding = rig.slots().resolve_index(ix, args(0, 5)).unwrap();
            let size = 5 * u64::from(width);
            assert_eq!(binding.buffer, vk::Buffer::from_raw(12));
            assert_eq!(binding.format, if width == 4 { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 });
            assert_eq!(binding.offset % 4, 0);
            assert_eq!(binding.offset % u64::from(width), 0);
            assert_eq!(rig.arena.bytes(binding.offset, size).unwrap(), &pattern(base, size)[..]);
            assert_eq!(rig.arena.used, binding.offset + size);
        }
        // A second index starts past the first, 4-aligned, and does not touch it.
        let mut rig = Rig::new();
        let first = rig.slots().resolve_index(index(BASE, 3, 2), args(0, 3)).unwrap();
        let second = rig.slots().resolve_index(index(BASE + 0x100, 3, 4), args(0, 3)).unwrap();
        assert_eq!((first.offset, second.offset), (0, 8));
        assert_eq!(rig.arena.bytes(0, 6).unwrap(), &pattern(BASE, 6)[..]);
        assert_eq!(rig.arena.bytes(8, 12).unwrap(), &pattern(BASE + 0x100, 12)[..]);
    }

    #[test]
    fn rres_slot_buffer_checks_refuse_by_name() {
        let spec = spec_buffer();
        let good = vsharp(BASE, 16, 16, 3);
        assert_eq!(buffer_name(&good, Some(&spec), &resource(Kind::Buffer, true, Some(false)), false), BUFFER_KIND);
        assert_eq!(buffer_name(&good, Some(&spec), &resource(Kind::Buffer, false, Some(true)), false), BUFFER_KIND);
        assert_eq!(buffer_name(&good, Some(&spec), &resource(Kind::Buffer, false, None), false), BUFFER_KIND);
        assert_eq!(buffer_name(&good[..3], Some(&spec), &buffer(), false), WORDS_SHAPE);
        assert_eq!(buffer_name(&[0; 8], Some(&spec), &buffer(), false), WORDS_SHAPE);
        // No range check: no size.
        assert_eq!(buffer_name(&vsharp(BASE, 16, 16, 2), Some(&spec), &buffer(), false), BUFFER_UNSIZED);
        // Zero records, and a size over u32::MAX.
        assert_eq!(buffer_name(&vsharp(BASE, 16, 0, 3), Some(&spec), &buffer(), false), BUFFER_UNSIZED);
        // A size over u32::MAX needs the records count (OOB_SELECT 0 or 1: NumRecords counts records of `stride` bytes,
        // RDNA2 ISA 8.1.5 tables 33 and 35): 0x1000_0000 records of 16 bytes is 2^32 bytes.
        assert_eq!(buffer_name(&vsharp(BASE, 16, 0x1000_0000, 0), Some(&spec), &buffer(), false), BUFFER_UNSIZED);
        // Raw OOB_SELECT 3 on an unswizzled V# counts bytes (the same tables), so 0x1000_0000 is that many bytes: sized, then
        // over this rig's storage range.
        assert_eq!(buffer_name(&vsharp(BASE, 16, 0x1000_0000, 3), Some(&spec), &buffer(), false), BUFFER_SHORT);
        // Outside the guest's addresses.
        assert_eq!(buffer_name(&vsharp(0x1000, 16, 16, 3), Some(&spec), &buffer(), false), BUFFER_RANGE);
        // A format that is not the spec's.
        let other = ResSpec::Buffer { format: FORMAT + 1, dst_sel: DST };
        assert_eq!(buffer_name(&good, Some(&other), &buffer(), false), SPEC_UNPROVEN);
    }

    #[test]
    fn rres_slot_shape_checks_other_kinds() {
        let spec = spec_image();
        assert_eq!(buffer_name(&[0; 4], Some(&spec), &image(), false), WORDS_SHAPE);
        assert_eq!(buffer_name(&[0; 8], Some(&ResSpec::Sampler), &sampler(), false), WORDS_SHAPE);
    }

    #[test]
    fn rres_slot_spec_none_refuses_spec_unproven() {
        let good = vsharp(BASE, 16, 16, 3);
        assert_eq!(buffer_name(&good, None, &buffer(), false), SPEC_UNPROVEN);
        assert_eq!(buffer_name(&tsharp(9), None, &image(), false), SPEC_UNPROVEN);
        assert_eq!(buffer_name(&[0; 4], None, &sampler(), false), SPEC_UNPROVEN);
        // A spec of another kind is not a proof either.
        assert_eq!(buffer_name(&good, Some(&ResSpec::Sampler), &buffer(), false), SPEC_UNPROVEN);
        assert_eq!(buffer_name(&tsharp(10), Some(&spec_image()), &image(), false), SPEC_UNPROVEN);
    }

    #[test]
    fn rres_slot_pixel_refuses_pixel_words_unread() {
        let good = vsharp(BASE, 16, 16, 3);
        assert_eq!(buffer_name(&good, Some(&spec_buffer()), &buffer(), true), PIXEL_WORDS_UNREAD);
        assert_eq!(buffer_name(&tsharp(9), Some(&spec_image()), &image(), true), PIXEL_WORDS_UNREAD);
        assert_eq!(buffer_name(&[0; 4], None, &sampler(), true), PIXEL_WORDS_UNREAD);
    }

    #[test]
    fn rres_slot_image_and_sampler_still_refuse_native_source_missing() {
        let mut rig = Rig::new();
        assert_eq!(buffer_name(&tsharp(9), Some(&spec_image()), &image(), false), NATIVE_SOURCE_MISSING);
        assert_eq!(buffer_name(&[0; 4], Some(&ResSpec::Sampler), &sampler(), false), NATIVE_SOURCE_MISSING);
        // They copy nothing and reserve nothing, in the same rig as a buffer would use.
        let mut slots = rig.slots();
        assert_eq!(name(slots.resolve_resource(&image(), Some(&spec_image()), false, &tsharp(9))), NATIVE_SOURCE_MISSING);
        assert_eq!(name(slots.resolve_resource(&sampler(), Some(&ResSpec::Sampler), false, &[0; 4])), NATIVE_SOURCE_MISSING);
        let closing = slots.finish(&[]).unwrap();
        assert!(closing.reads().is_empty() && closing.copied().is_empty());
        assert_eq!((rig.arena.reserves, rig.arena.used, rig.mem.copies), (0, 0, 0));
    }

    #[test]
    fn rres_slot_buffer_info_words_range_and_pad() {
        // Aligned base: bias 0, size 10 pads to a 12-byte range with a zeroed tail.
        let mut rig = Rig::new();
        let (d, info) = resolve_buffer(&mut rig, &vsharp(BASE, 0, 10, 3));
        let (binding, di) = buffer_info(d);
        assert_eq!((binding, di.buffer, di.offset, di.range), (1, vk::Buffer::from_raw(12), 0, 12));
        assert_eq!(info, [0, 0, 10, u32::MAX]);
        assert_eq!(rig.arena.bytes(0, 10).unwrap(), &pattern(BASE, 10)[..]);
        assert_eq!(rig.arena.bytes(10, 2).unwrap(), &[0, 0]);
        // Structured, 4-aligned size: info [0, stride, size, records], no pad.
        let mut rig = Rig::new();
        let (d, info) = resolve_buffer(&mut rig, &vsharp(BASE + 16, 16, 3, 0));
        assert_eq!((buffer_info(d).1.range, info), (48, [0, 16, 48, 3]));
    }

    #[test]
    fn rres_slot_misaligned_base_keeps_the_bias() {
        for (low, size) in [(4u64, 10u32), (3, 10), (8, 48), (15, 1), (1, 7)] {
            let mut rig = Rig::new();
            // Something first, so the buffer's offset is not 0.
            rig.slots().resolve_index(index(BASE + 0x40, 3, 2), args(0, 3)).unwrap();
            let base = BASE + 0x100 + low;
            let (d, info) = resolve_buffer(&mut rig, &vsharp(base, 0, size, 3));
            let di = buffer_info(d).1;
            let (bias, size64) = (base % 16, u64::from(size));
            assert_eq!(bias, low);
            assert_eq!(di.offset % 16, 0, "the descriptor offset is storage aligned");
            assert_eq!(di.range, (bias + size64).next_multiple_of(4));
            assert_eq!(info, [bias as u32, 0, size, u32::MAX]);
            let whole = rig.arena.bytes(di.offset, di.range).unwrap();
            assert!(whole[..bias as usize].iter().all(|&b| b == 0), "head is zero");
            assert_eq!(&whole[bias as usize..(bias + size64) as usize], &pattern(base, size64)[..]);
            assert!(whole[(bias + size64) as usize..].iter().all(|&b| b == 0), "tail is zero");
        }
    }

    #[test]
    fn rres_slot_one_range_twice_gives_one_copy_and_one_read() {
        let mut rig = Rig::new();
        let mut slots = rig.slots();
        let words = vsharp(BASE + 4, 0, 10, 3);
        let first = slots.resolve_resource(&buffer(), Some(&spec_buffer()), false, &words).unwrap();
        let again = slots.resolve_resource(&buffer(), Some(&spec_buffer()), false, &words).unwrap();
        assert_eq!(buffer_info(first.0).1.offset, buffer_info(again.0).1.offset);
        assert_eq!(first.1, again.1);
        let ix = index(BASE, 3, 4);
        let a = slots.resolve_index(ix, args(0, 3)).unwrap();
        // Another window of the same buffer is the same copy.
        let b = slots.resolve_index(ix, args(1, 2)).unwrap();
        assert_eq!(a, b);
        let closing = slots.finish(&[]).unwrap();
        assert_eq!((closing.reads().len(), closing.copied().len()), (2, 2));
        assert_eq!((rig.arena.reserves, rig.mem.copies), (2, 2));
    }

    #[test]
    fn rres_slot_finish_keeps_distinct_reads_and_copies() {
        let mut rig = Rig::new();
        let mut slots = rig.slots();
        let words = vsharp(BASE + 4, 0, 10, 3);
        slots.resolve_resource(&buffer(), Some(&spec_buffer()), false, &words).unwrap();
        slots.resolve_resource(&buffer(), Some(&spec_buffer()), false, &words).unwrap();
        slots.resolve_index(index(BASE + 0x200, 3, 4), args(0, 3)).unwrap();
        let closing = slots.finish(&[]).unwrap();
        assert_eq!(closing.reads(), &[(BASE + 4, 10), (BASE + 0x200, 12)]);
        let offsets: Vec<_> = closing.copied().iter().map(|c| (c.base, c.len)).collect();
        assert_eq!(offsets, [(BASE + 4, 10), (BASE + 0x200, 12)]);
        // Copied.offset is where the guest's first byte landed: past the 4 byte bias.
        assert_eq!(closing.copied()[0].offset % 16, 4);
    }

    #[test]
    fn rres_slot_buffer_range_over_max_refuses_buffer_short() {
        let words = vsharp(BASE + 4, 0, 10, 3);
        // Bias 4 + size 10 pads to 16.
        let mut rig = Rig::new();
        rig.arena.max = 15;
        assert_eq!(name(rig.slots().resolve_resource(&buffer(), Some(&spec_buffer()), false, &words)), BUFFER_SHORT);
        assert_eq!((rig.arena.reserves, rig.mem.copies), (0, 0));
        rig.arena.max = 16;
        assert!(rig.slots().resolve_resource(&buffer(), Some(&spec_buffer()), false, &words).is_ok());
        // Without the bias the same 10 bytes need only 12.
        let mut rig = Rig::new();
        rig.arena.max = 12;
        assert!(rig.slots().resolve_resource(&buffer(), Some(&spec_buffer()), false, &vsharp(BASE, 0, 10, 3)).is_ok());
        rig.arena.max = 11;
        assert_eq!(name(rig.slots().resolve_resource(&buffer(), Some(&spec_buffer()), false, &vsharp(BASE + 0x100, 0, 10, 3))), BUFFER_SHORT);
    }

    #[test]
    fn rres_slot_zero_storage_align_refuses_buffer_align() {
        let mut rig = Rig::new();
        rig.arena.align = 0;
        assert_eq!(name(rig.slots().resolve_resource(&buffer(), Some(&spec_buffer()), false, &vsharp(BASE, 0, 10, 3))), BUFFER_ALIGN);
        assert_eq!(rig.arena.reserves, 0);
        // A bias too big for an info word.
        let mut rig = Rig::new();
        rig.arena.align = 1 << 40;
        assert_eq!(name(rig.slots().resolve_resource(&buffer(), Some(&spec_buffer()), false, &vsharp(BASE + 0x1_0000_0000 + 8, 0, 10, 3))), BUFFER_ALIGN);
    }

    #[test]
    fn rres_slot_copy_errors_refuse_by_name() {
        for (error, expect) in [
            (GuestCopyError::Table, COPY_TABLE), (GuestCopyError::Generation, COPY_GENERATION),
            (GuestCopyError::Armed, COPY_ARMED), (GuestCopyError::Fault, COPY_FAULT),
        ] {
            let mut rig = Rig::new();
            rig.mem.error = Some((1, error));
            assert_eq!(name(rig.slots().resolve_index(index(BASE, 3, 2), args(0, 3))), expect);
            let mut rig = Rig::new();
            rig.mem.error = Some((1, error));
            assert_eq!(name(rig.slots().resolve_resource(&buffer(), Some(&spec_buffer()), false, &vsharp(BASE, 0, 10, 3))), expect);
            // A failed copy leaves no answer and no read, and the reserved bytes stay charged.
            assert_eq!(rig.arena.reserves, 1);
            let closing = rig.slots().finish(&[]).unwrap();
            assert!(closing.reads().is_empty() && closing.copied().is_empty());
        }
    }

    #[test]
    fn rres_slot_arena_refusals_pass_through() {
        let mut rig = Rig::new();
        rig.arena = Arena::new(8, 16, 1 << 20);
        assert_eq!(name(rig.slots().resolve_index(index(BASE, 3, 4), args(0, 3))), "rres_arena_full");
        assert_eq!(name(rig.slots().resolve_resource(&buffer(), Some(&spec_buffer()), false, &vsharp(BASE, 0, 10, 3))), "rres_arena_full");
        // An arena that hands back a short slice is a refusal, not a panic.
        let mut rig = Rig::new();
        rig.arena.short_slice = true;
        assert_eq!(name(rig.slots().resolve_index(index(BASE, 3, 4), args(0, 3))), RESERVE_LEN);
    }

    fn built(rig: &mut Rig) -> RresSlots<'_> {
        let mut slots = rig.slots();
        slots.resolve_index(index(BASE, 4, 4), args(0, 4)).unwrap();
        slots.resolve_resource(&buffer(), Some(&spec_buffer()), false, &vsharp(BASE + 0x1000, 0, 100, 3)).unwrap();
        slots
    }

    #[test]
    fn rres_slot_write_set_overlap_refuses() {
        let mut rig = Rig::new();
        // Disjoint, touching on either side, empty, none, far away and wrapping past the guest: all pass.
        let fine: [&[(u64, u64)]; 7] = [
            &[], &[(BASE + 16, 0x10)], &[(BASE + 16, 0x1000 - 16), (BASE + 0x1064, 8)], &[(BASE + 8, 0)], &[(0, 16)],
            &[(BASE + 0x2000, 0x100)], &[(u64::MAX - 8, 100)],
        ];
        for written in fine {
            assert!(built(&mut rig).finish(written).is_ok(), "{written:?}");
        }
        // The index range hit by its first byte, its last byte, inside, and covered; the buffer's last and first byte.
        let bad: [&[(u64, u64)]; 7] = [
            &[(BASE + 15, 1)], &[(BASE - 8, 9)], &[(BASE + 4, 4)], &[(BASE - 100, 1000)],
            &[(BASE + 0x1063, 1)], &[(BASE + 0x2000, 8), (BASE + 0x1000, 1)], &[(BASE + 0x1000 - 1, u64::MAX)],
        ];
        for written in bad {
            assert_eq!(name(built(&mut rig).finish(written)), COPY_PASS_WRITTEN, "{written:?}");
        }
    }

    #[test]
    fn rres_slot_reread_passes_and_names_a_moved_byte() {
        let mut rig = Rig::new();
        let mut slots = rig.slots();
        slots.resolve_index(index(BASE, 4, 4), args(0, 4)).unwrap();
        // 10000 bytes: three chunks, the last one 1808 bytes.
        slots.resolve_resource(&buffer(), Some(&spec_buffer()), false, &vsharp(BASE + 0x1000 + 4, 0, 10000, 3)).unwrap();
        let closing = slots.finish(&[]).unwrap();
        assert_eq!(reread(closing.copied(), &rig.arena, &mut rig.mem), Ok(()));
        // A byte that differs in each chunk, and at the very first and last byte, is moved.
        for at in [BASE, BASE + 15, BASE + 0x1000 + 4, BASE + 0x1000 + 4 + 4095, BASE + 0x1000 + 4 + 4096, BASE + 0x1000 + 4 + 9999] {
            rig.mem.xor_after = Some((rig.mem.copies, at));
            assert_eq!(reread(closing.copied(), &rig.arena, &mut rig.mem), Err(SlotRefusal(REREAD_MOVED)), "{at:#x}");
        }
        rig.mem.xor_after = None;
        assert_eq!(reread(closing.copied(), &rig.arena, &mut rig.mem), Ok(()));
        // An empty list reads nothing.
        let before = rig.mem.copies;
        assert_eq!(reread(&[], &rig.arena, &mut rig.mem), Ok(()));
        assert_eq!(rig.mem.copies, before);
    }

    #[test]
    fn rres_slot_reread_errors_refuse_by_name() {
        let mut rig = Rig::new();
        let mut slots = rig.slots();
        slots.resolve_index(index(BASE, 4, 4), args(0, 4)).unwrap();
        let closing = slots.finish(&[]).unwrap();
        for (error, expect) in [
            (GuestCopyError::Table, REREAD_TABLE), (GuestCopyError::Generation, REREAD_GENERATION),
            (GuestCopyError::Armed, REREAD_ARMED), (GuestCopyError::Fault, REREAD_FAULT),
        ] {
            rig.mem.error = Some((rig.mem.copies + 1, error));
            assert_eq!(reread(closing.copied(), &rig.arena, &mut rig.mem), Err(SlotRefusal(expect)));
        }
        rig.mem.error = None;
        // A copy the arena cannot give back (past its end, or overflowing).
        let past = [Copied { base: BASE, len: 8, offset: rig.arena.mem.len() as u64 - 4 }];
        assert_eq!(reread(&past, &rig.arena, &mut rig.mem), Err(SlotRefusal(REREAD_ARENA)));
        let wrap = [Copied { base: BASE, len: 8, offset: u64::MAX - 2 }];
        assert_eq!(reread(&wrap, &rig.arena, &mut rig.mem), Err(SlotRefusal(REREAD_ARENA)));
    }

    #[test]
    fn rres_slot_copy_without_a_stamp_refuses() {
        let mut rig = Rig::new();
        let mut bare = RresSlots::new(&mut rig.arena, &mut rig.mem);
        assert_eq!(name(bare.resolve_index(index(BASE, 3, 2), args(0, 3))), COPY_EPOCH_MISSING);
        assert_eq!(name(bare.resolve_resource(&buffer(), Some(&spec_buffer()), false, &vsharp(BASE, 0, 10, 3))), COPY_EPOCH_MISSING);
        let closing = bare.finish(&[]).unwrap();
        assert!(closing.reads().is_empty() && closing.copied().is_empty());
        // Nothing reserved, nothing copied; a bare resolver still refuses the input checks first.
        assert_eq!((rig.arena.reserves, rig.arena.used, rig.mem.copies), (0, 0, 0));
        let mut bare = RresSlots::new(&mut rig.arena, &mut rig.mem);
        assert_eq!(name(bare.resolve_index(index(BASE, 3, 3), args(0, 3))), INDEX_WIDTH);
        // The stamp comes out of `commit` with the reads and finish's write set; a bare resolver hands none.
        let seen = |stamped: bool| {
            let mut rig = Rig::new();
            let mut slots = if stamped { rig.slots() } else { RresSlots::new(&mut rig.arena, &mut rig.mem) };
            let _ = slots.resolve_index(index(BASE, 4, 4), args(0, 4));
            let got = std::cell::Cell::new(None);
            let _ = slots.finish(&[(0x10, 4), (0x20, 8)]).unwrap().commit(
                |c| { got.set(Some((c.stamp.is_some(), c.reads.len(), c.written.to_vec()))); Err("stop") },
                |_| Ok(()), || Ok(()),
            );
            got.take()
        };
        assert_eq!(seen(true), Some((true, 1, vec![(0x10, 4), (0x20, 8)])));
        assert_eq!(seen(false), Some((false, 0, vec![(0x10, 4), (0x20, 8)])));
    }

    #[test]
    fn rres_slot_a_later_refusal_discards_the_answers() {
        use std::cell::RefCell;
        let calls = RefCell::new(Vec::new());
        let run = |settle: Result<(), &'static str>, again: Result<(), SlotRefusal>, batch: Result<(), &'static str>| {
            calls.borrow_mut().clear();
            let mut rig = Rig::new();
            let mut slots = rig.slots();
            slots.resolve_index(index(BASE, 4, 4), args(0, 4)).unwrap();
            slots.resolve_resource(&buffer(), Some(&spec_buffer()), false, &vsharp(BASE + 0x1000, 0, 100, 3)).unwrap();
            let closing = slots.finish(&[]).unwrap();
            closing.commit(
                |c| { calls.borrow_mut().push(format!("settle {}", c.reads.len())); settle },
                |copied| { calls.borrow_mut().push(format!("reread {}", copied.len())); again },
                || { calls.borrow_mut().push("batch".to_string()); batch },
            )
        };
        // All three pass: both answers come out, in order, with the reads and copies.
        let done = run(Ok(()), Ok(()), Ok(())).unwrap_or_else(|r| panic!("refused {}", r.0));
        assert_eq!(done.answers.len(), 2);
        assert!(matches!(done.answers[0], Answer::Index(_)) && matches!(done.answers[1], Answer::Resource(..)));
        assert_eq!((done.reads.len(), done.copied.len(), done.sampled.len()), (2, 2, 0));
        assert_eq!(*calls.borrow(), ["settle 2", "reread 2", "batch"]);
        // A refusal at each step: its own name, nothing handed out, and no later step runs.
        assert_eq!(name(run(Err("rres_settle_map_moved"), Ok(()), Ok(()))), "rres_settle_map_moved");
        assert_eq!(*calls.borrow(), ["settle 2"]);
        assert_eq!(name(run(Ok(()), Err(SlotRefusal(REREAD_MOVED)), Ok(()))), REREAD_MOVED);
        assert_eq!(*calls.borrow(), ["settle 2", "reread 2"]);
        assert_eq!(name(run(Ok(()), Ok(()), Err("rres_arena_batch_moved"))), "rres_arena_batch_moved");
        assert_eq!(*calls.borrow(), ["settle 2", "reread 2", "batch"]);
    }

    #[test]
    fn rres_slot_the_real_reread_gates_a_commit() {
        let mut rig = Rig::new();
        let mut slots = rig.slots();
        slots.resolve_index(index(BASE, 4, 4), args(0, 4)).unwrap();
        let closing = slots.finish(&[]).unwrap();
        let (arena, mem) = (&rig.arena, &mut rig.mem);
        mem.xor_after = Some((mem.copies, BASE + 3));
        let result = closing.commit(|_| Ok(()), |copied| reread(copied, arena, mem), || Ok(()));
        assert_eq!(name(result), REREAD_MOVED);
    }

    #[test]
    fn rres_slot_finish_with_nothing_resolved_is_empty() {
        let mut rig = Rig::new();
        let mut slots = rig.slots();
        let _ = slots.resolve_index(index(0x1000, 3, 2), None);
        let done = slots.finish(&[(BASE, 100)]).unwrap().commit(|r| { assert!(r.reads.is_empty() && r.stamp == Some(CopyStamp::test(7)) && r.written == [(BASE, 100)]); Ok(()) }, |c| { assert!(c.is_empty()); Ok(()) }, || Ok(()));
        let done = done.unwrap_or_else(|r| panic!("refused {}", r.0));
        assert!(done.answers.is_empty() && done.reads.is_empty() && done.copied.is_empty() && done.sampled.is_empty());
        assert_eq!((rig.arena.reserves, rig.arena.used, rig.mem.copies), (0, 0, 0));
    }

    /// A trilinear wrap sampler's words, a recipe row with the compare flag, and the store built from them.
    fn plain_words() -> [u32; 4] { [0, 2048 << 12, (2 << 26) | (1 << 22) | (1 << 20), 0] }

    fn store_of(keys: &[([u32; 4], bool)]) -> super::SamplerStore {
        use super::super::rres_sampler::{SamplerCaps, SamplerStore};
        let caps = SamplerCaps { mirror_once: true, max_lod_bias: 15.0, max_anisotropy: 16.0, anisotropy: true, non_seamless: false };
        let mut made = 100u64;
        SamplerStore::build(keys.iter().copied(), caps, 8, &mut |_| { made += 1; Ok(vk::Sampler::from_raw(made)) }).unwrap().0
    }

    #[test]
    fn rres_slot_sampler_with_a_store_answers_the_games_exact_words() {
        let store = store_of(&[(plain_words(), false), (plain_words(), true)]);
        let mut rig = Rig::new();
        let mut slots = rig.slots().with_samplers(&store);
        let (descriptor, info) = slots.resolve_resource(&sampler(), Some(&ResSpec::Sampler), false, &plain_words()).unwrap();
        assert_eq!(info, [0; INFO_DWORDS]);
        match descriptor { Descriptor::Sampler(binding, handle) => assert_eq!((binding, handle), (1, vk::Sampler::from_raw(101))), _ => panic!("not a sampler") }
        // The recipe row's compare flag is part of the key.
        let compare = resource(Kind::Sampler { compare: true }, false, None);
        match slots.resolve_resource(&compare, Some(&ResSpec::Sampler), false, &plain_words()).unwrap().0 {
            Descriptor::Sampler(_, handle) => assert_eq!(handle, vk::Sampler::from_raw(102)),
            _ => panic!("not a sampler"),
        }
        let closing = slots.finish(&[]).unwrap().commit(|_| Ok(()), |_| Ok(()), || Ok(())).unwrap();
        assert_eq!(closing.answers.len(), 2);
        // A sampler reads no guest bytes.
        assert!(closing.reads.is_empty() && closing.copied.is_empty());
        assert_eq!((rig.arena.reserves, rig.mem.copies), (0, 0));
    }

    #[test]
    fn rres_slot_sampler_refusals_keep_the_stores_names() {
        let store = store_of(&[(plain_words(), false)]);
        let mut rig = Rig::new();
        let mut slots = rig.slots().with_samplers(&store);
        let mut run = |words: [u32; 4]| name(slots.resolve_resource(&sampler(), Some(&ResSpec::Sampler), false, &words));
        assert_eq!(run([4, 0, 0, 0]), super::super::rres_sampler::ADDR_MODE);
        assert_eq!(run([0, 0, 0, 3 << 30]), super::super::rres_sampler::BORDER_TABLE);
        assert_eq!(run([1 << 15, 0, 0, 0]), super::super::rres_sampler::BITS_UNMAPPED);
        assert_eq!(run([1, 0, (1 << 22) | (1 << 20), 0]), super::super::rres_sampler::UNLISTED);
        // A ratio above 4 keeps its name through the slot arm; a ratio that maps (inert with these filters) is a valid key the store does not hold.
        assert_eq!(run([5 << 9, 0, 0, 0]), super::super::rres_sampler::BITS_UNMAPPED);
        assert_eq!(run([2 << 9, 0, 0, 0]), super::super::rres_sampler::UNLISTED);
        assert!(slots.finish(&[]).unwrap().commit(|_| Ok(()), |_| Ok(()), || Ok(())).unwrap().answers.is_empty());
    }

    /// Changes nothing: no store given (the pass off, or no startup build) leaves the sampler arm as it was, and a
    /// store does not move the pixel (F6) or image refusals.
    #[test]
    fn rres_slot_sampler_without_a_store_and_other_kinds_are_unchanged() {
        assert!(super::super::rres_sampler::installed().is_none());
        assert_eq!(buffer_name(&plain_words(), Some(&ResSpec::Sampler), &sampler(), false), NATIVE_SOURCE_MISSING);
        // Without a store an aniso word is still the same missing source: the refusal needs the native store (off: no change).
        assert_eq!(buffer_name(&[2 << 9, 0, 0, 0], Some(&ResSpec::Sampler), &sampler(), false), NATIVE_SOURCE_MISSING);
        let store = store_of(&[(plain_words(), false)]);
        let mut rig = Rig::new();
        let mut slots = rig.slots().with_samplers(&store);
        assert_eq!(name(slots.resolve_resource(&sampler(), Some(&ResSpec::Sampler), true, &plain_words())), PIXEL_WORDS_UNREAD);
        assert_eq!(name(slots.resolve_resource(&sampler(), None, false, &plain_words())), SPEC_UNPROVEN);
        assert_eq!(name(slots.resolve_resource(&sampler(), Some(&ResSpec::Sampler), false, &[0; 8])), WORDS_SHAPE);
        assert_eq!(name(slots.resolve_resource(&image(), Some(&spec_image()), false, &tsharp(9))), NATIVE_SOURCE_MISSING);
        assert_eq!(rig.arena.reserves, 0);
    }
}
