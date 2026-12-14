//! Pure bind checks. The descriptor is synthetic, with the dimensions, format and
//! guest spans of the observed sample. No device image or guest allocation is made.
use super::*;
use ash::vk::Handle as _;
use crate::gpu::native_frame::images::tests::refill::{Arn, entry};
use crate::gpu::native_frame::issue::seam::{Hole, HoleSink, fakes::NoteRecorder};

const BASE: u64 = 0x10_c125_0000;
const META: GuestRange = GuestRange { base: 0x10_ea7f_8000, len: 0x48000 };
const OVERLAP: GuestRange = GuestRange { base: 0x10_c454_0000, len: 0x48000 };

fn fixture() -> (NativeImages, TextureSpec) {
    let (w, h) = (3839, 2159);
    let words = [
        (BASE >> 8) as u32, (71 << 20) | ((w & 3) << 30), (w >> 2) | (h << 14),
        4 | (5 << 3) | (6 << 6) | (7 << 9) | (27 << 20) | (9 << 28), 0, 0,
        DCC_ENABLE | DCC_PIPE_ALIGNED | DCC_ALPHA_ON_MSB | (((META.base >> 8) as u32) << 24),
        (META.base >> 16) as u32,
    ];
    let s = texture_spec(&words).unwrap();
    assert_eq!(s.format, vk::Format::R16G16B16A16_SFLOAT);
    assert_eq!(texture_dcc_meta(&s), Ok((META.base, META.len)));
    let mut im = NativeImages::new();
    im.retirement.live_retire = true;
    im.refills.transfer_caps = Some(TransferCaps::default());
    let e = entry(BASE, s.layout.as_ref().unwrap().clone(), s.format, Made::Color, 1, 1);
    assert_eq!(e.cell_span(0, 0), Some((BASE, 0x10_c521_0000)));
    im.surf_insert(BASE, e);
    im.note_compression(BASE, true);
    im.meta_note_dcc(BASE, META.base, META.len);
    ImageStore::memory_written(&mut im, OVERLAP);
    assert!(im.refill_will_serve(BASE));
    (im, s)
}

struct Sink;
impl HoleSink for Sink {
    fn hole(&mut self, _: Hole) { panic!("unexpected hole") }
}

fn bind(im: &mut NativeImages, words: &[u32; 8], write: bool, uses: ImageUses) -> Result<(), &'static str> {
    let mut rec = NoteRecorder::default();
    let arena = Arn::new(BASE, 0);
    let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut Sink };
    let result = im.refill_for_texture(&mut io, words, write, uses, None);
    assert!(rec.0.is_empty(), "the refill must not record a copy or a clear");
    result
}

const REFUSED: Result<(), &'static str> = Err(name::IMAGE_GUEST_BYTES_COMPRESSED);

#[test]
fn exact_fill_reaches_the_normal_clear_after_an_older_data_overlap() {
    let (mut im, s) = fixture();
    let words = &s.t.raw;
    assert_eq!(bind(&mut im, words, false, ImageUses::default()), REFUSED);
    ImageStore::meta_filled(&mut im, META, 0);
    // A generic refill still refuses these compressed bytes. A matching
    // texture or storage view defers to the clear and leaves the debt intact.
    let plain = im.refill_plan(&Arn::new(BASE, 0), BASE, (0, 0), (0, 1), TransferCaps::default(), &|| true);
    assert_eq!(plain.err(), REFUSED.err());
    let read_write = ImageUses { fetch: true, store: true, ..ImageUses::default() };
    let store_only = ImageUses { store: true, ..ImageUses::default() };
    for (write, uses) in [(false, ImageUses::default()), (true, read_write), (true, store_only)] {
        assert_eq!(bind(&mut im, words, write, uses), Ok(()));
    }
    assert!(im.refill_will_serve(BASE) && !im.meta_cleared(BASE));
    let value = im.texture_dcc_clear(&s).expect("the resolver still owns the exact fill");
    // SAFETY: the descriptor is RGBA16F.
    assert_eq!(unsafe { value.float32 }, [0.0; 4]);
    assert!(im.texture_dcc_clear(&s).is_none());
    im.after_meta_clear(BASE, Some((0, 0)));
    assert!(!im.refill_will_serve(BASE) && im.meta_cleared(BASE));
    ImageStore::memory_written(&mut im, OVERLAP);
    assert!(!im.refill_will_serve(BASE));
    im.active.surfaces.clear();
}

#[test]
fn grouped_metadata_clears_only_the_held_plane_and_never_a_skipped_output() {
    // A 1280x720 storage view. Its 24 KiB metadata is the last plane of a
    // 36 KiB fill. A separate data write reaches only the suffix of the image.
    let words = [0x10ca6b00, 0xc2400000, 0x00b3c13f, 0x91b003ac, 0, 0x00700000, 0x907b0000, 0x0010ea7e];
    let s = texture_spec(&words).unwrap();
    let base = s.t.base;
    let (lo, len) = texture_dcc_meta(&s).unwrap();
    let hi = lo + len;
    let group = GuestRange { base: lo - 0x3000, len: len + 0x3000 };
    assert_eq!((lo, hi), (0x10ea7e9000, 0x10ea7ef000));
    let mut im = NativeImages::new();
    im.retirement.live_retire = true;
    im.refills.transfer_caps = Some(TransferCaps::default());
    let e = entry(base, s.layout.as_ref().unwrap().clone(), s.format, Made::Texture, 1, 1);
    assert_eq!(e.cell_span(0, 0), Some((base, 0x10caa70000)));
    im.surf_insert(base, e);
    im.note_compression(base, true);
    im.meta_note_dcc(base, lo, len);
    ImageStore::memory_written(&mut im, GuestRange { base: 0x10ca8f0000, len: 0x1200000 });
    ImageStore::meta_filled(&mut im, group, 0);
    let store = ImageUses { store: true, ..ImageUses::default() };
    assert_eq!(bind(&mut im, &words, true, store), Ok(()));
    assert!(im.texture_dcc_bind_clear(&s, true, Some(false)).unwrap().is_some());
    assert!(im.refill_will_serve(base) && !im.meta_cleared(base));

    // The skipped output cuts just its own interval. The next reader cannot
    // recover either from the old clear or from a partial write to its data.
    ImageStore::unrun_texture_write(&mut im, &words);
    assert_eq!(bind(&mut im, &words, false, ImageUses::default()), REFUSED);
    assert!(im.texture_dcc_bind_clear(&s, true, None).unwrap().is_none());
    assert!(matches!(im.refills.meta.find(group.base, lo), metaclear::Found::Whole(_)));

    ImageStore::meta_filled(&mut im, group, 0);
    assert_eq!(bind(&mut im, &words, false, ImageUses::default()), Ok(()));
    let clear = im.texture_dcc_bind_clear(&s, true, None).unwrap().unwrap();
    // SAFETY: B10G11R11 uses the floating-point member.
    assert_eq!(unsafe { clear.value.float32 }, [0.0; 4]);
    im.consume_texture_dcc_clear(&s, clear);
    assert!(matches!(im.refills.meta.find(group.base, lo), metaclear::Found::Whole(_)));
    assert_eq!(im.refills.meta.find(lo, hi), metaclear::Found::None);
    im.active.surfaces.clear();
}

#[test]
fn grouped_metadata_requires_matching_placement_and_an_unbroken_current_value() {
    let (mut im, s) = fixture();
    let lo = META.base;
    let hi = lo + META.len;
    let group = GuestRange { base: lo - 4096, len: META.len + 8192 };
    ImageStore::meta_filled(&mut im, group, 0);
    im.meta_note_dcc(BASE, lo - 4096, META.len);
    assert_eq!(bind(&mut im, &s.t.raw, false, ImageUses::default()), REFUSED);
    assert!(im.texture_dcc_bind_clear(&s, true, None).unwrap().is_none());
    im.meta_note_dcc(BASE, lo, META.len);
    let last = GuestRange { base: hi - 4, len: 4 };
    ImageStore::memory_written(&mut im, last);
    assert_eq!(bind(&mut im, &s.t.raw, false, ImageUses::default()), REFUSED);
    ImageStore::meta_filled(&mut im, last, 0xc0c0_c0c0);
    assert_eq!(bind(&mut im, &s.t.raw, false, ImageUses::default()), REFUSED);
    ImageStore::meta_filled(&mut im, group, 0xc0c0_c0c0);
    let clear = im.texture_dcc_bind_clear(&s, true, Some(true)).unwrap().unwrap();
    // SAFETY: RGBA16F uses the floating-point member.
    assert_eq!(unsafe { clear.value.float32 }, [1.0; 4]);
    im.consume_texture_dcc_clear(&s, clear);
    for (a, b) in [(lo - 4096, lo), (hi, hi + 4096)] {
        assert!(matches!(im.refills.meta.find(a, b), metaclear::Found::Whole(f) if (f.lo, f.hi, f.word) == (a, b, 0xc0c0_c0c0)));
    }
    assert_eq!(im.refills.meta.find(lo, hi), metaclear::Found::None);
    im.active.surfaces.clear();
}

#[test]
fn competing_writes_and_nonclear_codes_do_not_satisfy_the_read() {
    let (mut im, s) = fixture();
    let words = &s.t.raw;
    for word in [0x1010_1010, 0x2020_2020, 0x3737_3737, 0x0000_0040] {
        ImageStore::meta_filled(&mut im, META, word);
        assert_eq!(bind(&mut im, words, false, ImageUses::default()), REFUSED);
    }
    ImageStore::meta_filled(&mut im, META, 0);
    let piece = GuestRange { base: META.base + 4, len: 4 };
    ImageStore::meta_filled(&mut im, piece, 0x4040_4040);
    assert_eq!(bind(&mut im, words, false, ImageUses::default()), REFUSED);
    ImageStore::meta_filled(&mut im, META, 0);
    ImageStore::memory_written(&mut im, piece);
    assert_eq!(bind(&mut im, words, false, ImageUses::default()), REFUSED);
    ImageStore::meta_filled(&mut im, META, 0);
    ImageStore::unrun_texture_write(&mut im, words);
    assert_eq!(bind(&mut im, words, false, ImageUses::default()), REFUSED);
    ImageStore::meta_filled(&mut im, META, 0xC0C0_C0C0);
    assert_eq!(bind(&mut im, words, false, ImageUses::default()), Ok(()));
    let value = im.texture_dcc_clear(&s).unwrap();
    assert_eq!(unsafe { value.float32 }, [1.0; 4]);
    im.active.surfaces.clear();
}

#[test]
fn a_different_reader_or_alias_debt_keeps_the_original_refusal() {
    let (mut im, s) = fixture();
    ImageStore::meta_filled(&mut im, META, 0);
    let mut other = s.t.raw;
    other[7] += 1;
    assert_eq!(bind(&mut im, &other, false, ImageUses::default()), REFUSED);
    other = s.t.raw;
    other[6] = 0;
    other[7] = 0;
    assert_eq!(bind(&mut im, &other, false, ImageUses::default()), REFUSED);
    im.refills.refill.stale.get_mut(&BASE).unwrap().alias_put(BASE, BASE + 4, BASE - 4);
    assert_eq!(bind(&mut im, &s.t.raw, false, ImageUses::default()), REFUSED);
    let store_only = ImageUses { store: true, ..ImageUses::default() };
    assert_eq!(bind(&mut im, &s.t.raw, true, store_only), REFUSED);
    assert!(im.texture_dcc_clear(&s).is_some());
    im.active.surfaces.clear();
}

#[test]
fn an_expired_fill_cannot_clear_a_marked_image() {
    struct Unknown;
    impl dcckeys::WriterProof for Unknown {
        fn generation(&self) -> u64 { 1 }
        fn backing(&self, _: u64, _: u64) -> Option<crate::mem::DirectBacking> { None }
        fn current(&self, _: &[crate::mem::DirectBacking]) -> Vec<bool> { unreachable!() }
    }
    let (mut im, s) = fixture();
    im.refills.meta_writes.writers = Some(Box::new(Unknown));
    ImageStore::meta_filled(&mut im, META, 0);
    assert_eq!(bind(&mut im, &s.t.raw, false, ImageUses::default()), Ok(()));
    im.meta_carried_flip(im.freshness.fresh.stamp());
    assert!(im.stale_held_meta(BASE).is_err());
    assert_eq!(bind(&mut im, &s.t.raw, false, ImageUses::default()), REFUSED);
    let store_only = ImageUses { store: true, ..ImageUses::default() };
    assert_eq!(bind(&mut im, &s.t.raw, true, store_only), REFUSED);
    assert!(im.refill_will_serve(BASE));
    ImageStore::meta_filled(&mut im, META, 0);
    assert_eq!(bind(&mut im, &s.t.raw, false, ImageUses::default()), Ok(()));
    im.active.surfaces.clear();
}

#[test]
fn held_clear_recording_failure_keeps_fill_debt_and_holes() {
    struct ClearRecorder {
        command: vk::CommandBuffer,
        refuse_image_use: bool,
        failed: Option<&'static str>,
        uses: usize,
    }

    impl Recorder for ClearRecorder {
        fn cmd(&mut self) -> vk::CommandBuffer { self.command }
        fn image_use(&mut self, _: vk::Image, aspect: vk::ImageAspectFlags, usage: Use) {
            assert_eq!(aspect, vk::ImageAspectFlags::COLOR);
            assert_eq!(usage, Use::TransferDst);
            self.uses += 1;
            self.failed = self.refuse_image_use.then_some("fixture_recording_failed");
        }
        fn failed(&self) -> Option<&'static str> { self.failed }
        fn buffer_use(&mut self, _: BufRef, _: Use) { unreachable!() }
        fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { unreachable!() }
        fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { unreachable!() }
        fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { unreachable!() }
        fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { unreachable!() }
    }

    let group = GuestRange { base: META.base - 4096, len: META.len + 8192 };
    for (command, refuse_image_use, refusal, fill) in [
        (vk::CommandBuffer::null(), false, name::IMAGE_UPLOAD, META),
        (vk::CommandBuffer::from_raw(1), true, "fixture_recording_failed", META),
        (vk::CommandBuffer::from_raw(1), true, "fixture_recording_failed", group),
    ] {
        let (mut im, spec) = fixture();
        let e = im.active.surfaces.get_mut(&BASE).unwrap();
        e.pending.push(name::TEXTURE_DCC.to_string());
        e.created_holes = true;
        ImageStore::meta_filled(&mut im, fill, 0);
        let record = |im: &mut NativeImages| {
            let mut rec = ClearRecorder { command, refuse_image_use, failed: None, uses: 0 };
            let arena = Arn::new(BASE, 0);
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut Sink };
            let clear = im.texture_dcc_clear_candidate(&spec).expect("the exact fill stays pending");
            assert_eq!(im.clear_texture_dcc(&mut io, BASE, clear, &spec), Err(refusal));
            assert_eq!(rec.uses, 1);
        };
        // A retry may make the clear real. This fake also fails the retry.
        record(&mut im);
        record(&mut im);
        assert!(matches!(im.refills.meta.find(fill.base, fill.base + fill.len), metaclear::Found::Whole(_)));
        assert!(im.owned_device().is_none());
        assert!(im.refill_will_serve(BASE) && !im.meta_cleared(BASE));
        assert!(!im.contents.ledger.cover_full(&(BASE, 0, 0)));
        assert_eq!(im.active.surfaces[&BASE].pending, [name::TEXTURE_DCC]);
        assert!(im.active.surfaces[&BASE].created_holes);
        im.active.surfaces.clear();
    }
}

/// An initialization scope's recorder for the DCC clear: the lifetime opens and closes, the claims name one operation or refuse by `fail`,
/// and a plain clear shows as one `image_use` (its command buffer is null, so it stops before any device call).
struct InitRecorder {
    claims: InitClaims,
    uses: usize,
    finished: usize,
}

struct InitClaims {
    fail: Option<&'static str>,
}

impl crate::gpu::native_frame::resource::WriteClaims for InitClaims {
    fn operation(&self, at: crate::gpu::native_frame::compute::At, ordinal: u32) -> Result<crate::gpu::native_frame::resource::Operation, &'static str> {
        use crate::gpu::native_frame::resource::{Batch, Operation, Timeline};
        match self.fail {
            Some(why) => Err(why),
            None => Ok(Operation { at, batch: Batch { value: 1, timeline: Timeline::Queue(1) }, recording: 1, ordinal }),
        }
    }
    fn declare(&mut self, _: crate::gpu::native_frame::resource::WriteDeclaration, _: &crate::gpu::native_frame::resource::BindingProof) -> Result<crate::gpu::native_frame::resource::Claim, &'static str> { unreachable!() }
    fn reserve(&mut self, _: crate::gpu::native_frame::resource::Claim, _: vk::CommandBuffer, _: &[crate::gpu::native_frame::resource::Backing]) -> Result<(), &'static str> { unreachable!() }
    fn carry(&mut self, _: crate::gpu::native_frame::resource::Claim, _: crate::gpu::native_frame::resource::Operation, _: &crate::gpu::native_frame::resource::BindingProof) -> Result<crate::gpu::native_frame::resource::Claim, &'static str> { unreachable!() }
    fn recorded(&mut self, _: crate::gpu::native_frame::resource::Claim, _: vk::CommandBuffer, _: &[crate::gpu::native_frame::resource::Store], _: &mut Vec<crate::gpu::native_frame::resource::RecordedWrite>) -> Result<(), &'static str> { unreachable!() }
    fn cancel(&mut self, _: crate::gpu::native_frame::resource::Claim) -> Result<(), &'static str> { unreachable!() }
    fn no_draw(&mut self, _: crate::gpu::native_frame::compute::At, _: crate::gpu::native_frame::resource::NoDraw) -> Result<(), &'static str> { unreachable!() }
}

impl Recorder for InitRecorder {
    fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::null() }
    fn image_use(&mut self, _: vk::Image, aspect: vk::ImageAspectFlags, usage: Use) {
        assert_eq!((aspect, usage), (vk::ImageAspectFlags::COLOR, Use::TransferDst));
        self.uses += 1;
    }
    fn failed(&self) -> Option<&'static str> { None }
    fn begin_texture_lifetime(&mut self, _: crate::gpu::native_frame::compute::At) -> Result<u32, &'static str> { Ok(0) }
    fn finish_texture_lifetime(&mut self, _: bool) -> Result<(), &'static str> {
        self.finished += 1;
        Ok(())
    }
    fn write_claims(&mut self) -> Result<&mut dyn crate::gpu::native_frame::resource::WriteClaims, &'static str> { Ok(&mut self.claims) }
    fn buffer_use(&mut self, _: BufRef, _: Use) { unreachable!() }
    fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { unreachable!() }
    fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { unreachable!() }
    fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { unreachable!() }
    fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { unreachable!() }
}

#[test]
fn n17fix_a_dcc_clear_without_a_fill_receipt_runs_the_plain_clear_of_the_game_value() {
    use crate::gpu::native_frame::compute::At;
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    for (fail, uses, finished, why) in [
        // No recorded fill of the metadata words: the clear is the plain one of the game's value (the null command buffer ends it).
        (None, 1, 1, name::IMAGE_UPLOAD),
        // Any other failure of the recording is still the bind's failure, with no clear recorded.
        (Some("fixture_claims_failed"), 0, 1, "fixture_claims_failed"),
    ] {
        let (mut im, spec) = fixture();
        im.initialization_at = Some(at);
        ImageStore::meta_filled(&mut im, META, 0);
        let clear = im.texture_dcc_clear_candidate(&spec).expect("the exact fill stays pending");
        // SAFETY: the descriptor is RGBA16F.
        assert_eq!(unsafe { clear.value.float32 }, [0.0; 4]);
        let mut rec = InitRecorder { claims: InitClaims { fail }, uses: 0, finished: 0 };
        let arena = Arn::new(BASE, 0);
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut Sink };
        assert_eq!(im.clear_texture_dcc(&mut io, BASE, clear, &spec), Err(why));
        assert_eq!((rec.uses, rec.finished), (uses, finished));
        assert!(im.initialization_writes.is_empty());
        // Nothing was consumed: the fill debt stays for the retry.
        assert!(matches!(im.refills.meta.find(META.base, META.base + META.len), metaclear::Found::Whole(_)));
        assert!(!im.meta_cleared(BASE));
        im.active.surfaces.clear();
    }
    for miss in ["resource_clear_producer_missing", "resource_clear_fill_changed", "resource_clear_dependency_pending"] {
        assert!(super::super::planes::dcc_clear_unrecorded(miss), "{miss}");
    }
    for other in [name::TEXTURE_DCC_FILL_PARTIAL, "resource_clear_fill_placement", "resource_lifetime_order_unavailable", name::IMAGE_UPLOAD] {
        assert!(!super::super::planes::dcc_clear_unrecorded(other), "{other}");
    }
}

/// No direct backing: every fill is unproven and goes stale at a flip unless a proven store retires it.
struct NoBacking;
impl dcckeys::WriterProof for NoBacking {
    fn generation(&self) -> u64 { 1 }
    fn backing(&self, _: u64, _: u64) -> Option<crate::mem::DirectBacking> { None }
    fn current(&self, _: &[crate::mem::DirectBacking]) -> Vec<bool> { unreachable!() }
}

/// pm11gi second L1794-1795: a fill wider than the image's keys, taken whole by a store-only bind. Gives the store, its own event table, the fill
/// and the whole level's rectangle.
fn taken_fill() -> (NativeImages, TextureSpec, &'static crate::gpu::native_frame::copyfresh::Freshness, GuestRange, Vec<(u32, CoverRect)>) {
    let (mut im, s) = fixture();
    let table: &'static crate::gpu::native_frame::copyfresh::Freshness = Box::leak(Box::new(crate::gpu::native_frame::copyfresh::Freshness::new()));
    im.freshness.fresh = crate::gpu::native_frame::streamnote::Cursor::over(table);
    im.refills.meta_writes.writers = Some(Box::new(NoBacking));
    let group = GuestRange { base: META.base - 4096, len: META.len + 8192 };
    ImageStore::meta_filled(&mut im, group, 0x1010_1010);
    im.refills.meta.take(META.base, META.base + META.len);
    let e = &im.active.surfaces[&BASE];
    let whole = vec![(0, (0, 0, e.width, e.height))];
    (im, s, table, group, whole)
}

#[test]
fn a_store_that_covers_every_cell_retires_the_taken_fill_over_its_own_keys_only() {
    let (mut im, s, _, group, whole) = taken_fill();
    let (lo, hi) = (META.base, META.base + META.len);
    assert_eq!(im.refills.meta_writes.superseded, 0);
    ImageStore::store_proved_dcc_overwrite(&mut im, &s.t.raw, BASE, 0, &|| whole.clone());
    assert_eq!(im.refills.meta_writes.superseded, 1);
    let carried: Vec<_> = im.refills.meta_writes.carried.iter().map(|c| (c.lo, c.hi)).collect();
    assert_eq!(carried, vec![(group.base, lo), (hi, group.base + group.len)], "the fill outside the image's keys stays carried");
    im.meta_carried_flip(im.freshness.fresh.stamp());
    assert_eq!(im.stale_held_meta(BASE), Ok(()), "the replaced keys are not stale at the flip");
    assert!(im.stale_carried_meta(group.base, lo).is_err() && im.stale_carried_meta(hi, group.base + group.len).is_err(), "the outer pieces are judged as before");
    im.active.surfaces.clear();
}

#[test]
fn a_store_that_covers_every_cell_after_the_flip_ends_the_stale_mark_over_its_own_keys_only() {
    let (mut im, s, _, group, whole) = taken_fill();
    let (lo, hi) = (META.base, META.base + META.len);
    im.meta_carried_flip(im.freshness.fresh.stamp());
    assert!(im.refills.meta_writes.carried.is_empty());
    assert_eq!(im.stale_held_meta(BASE), Err(dcckeys::why::FILL_STALE), "the unproven fill went stale at the flip");
    ImageStore::store_proved_dcc_overwrite(&mut im, &s.t.raw, BASE, 0, &|| whole.clone());
    assert_eq!(im.refills.meta_writes.stale_retired, 1);
    assert_eq!(im.refills.meta_writes.superseded, 0, "no carried fill was left to retire");
    assert_eq!(im.stale_held_meta(BASE), Ok(()), "the rewritten keys are the store's own");
    assert!(im.stale_carried_meta(group.base, lo).is_err() && im.stale_carried_meta(hi, group.base + group.len).is_err(),
        "the stale bytes the store did not cover stay refused");
    im.active.surfaces.clear();
}

#[test]
fn a_partial_unproven_or_shared_store_leaves_the_stale_mark() {
    const OTHER: u64 = 0x10_d000_0000;
    for case in ["partial", "compression_off", "alias_debt", "other_level", "pending_fill", "shared_keys"] {
        let (mut im, s, _, _, mut rects) = taken_fill();
        im.meta_carried_flip(im.freshness.fresh.stamp());
        let mut words = s.t.raw;
        let mut level = 0;
        match case {
            "partial" => rects[0].1.3 /= 2,
            "compression_off" => words[6] &= !DCC_ENABLE,
            "alias_debt" => im.refills.refill.stale.get_mut(&BASE).unwrap().alias_put(BASE, BASE + 4, BASE - 4),
            "other_level" => level = 1,
            "pending_fill" => ImageStore::meta_filled(&mut im, META, 0x1010_1010),
            "shared_keys" => {
                im.surf_insert(OTHER, entry(OTHER, s.layout.as_ref().unwrap().clone(), s.format, Made::Color, 1, 1));
                im.meta_note_dcc(OTHER, META.base, META.len);
            }
            _ => unreachable!(),
        }
        let before = im.stale_held_meta(BASE);
        ImageStore::store_proved_dcc_overwrite(&mut im, &words, BASE, level, &|| rects.clone());
        assert_eq!(im.refills.meta_writes.stale_retired, 0, "{case}");
        assert_eq!(im.stale_held_meta(BASE), before, "{case}");
        if case != "pending_fill" {
            assert_eq!(before, Err(dcckeys::why::FILL_STALE), "{case}");
        }
        im.active.surfaces.clear();
    }
}

#[test]
fn a_partial_unproven_or_shared_store_leaves_the_fill_to_the_flip() {
    use crate::gpu::native_frame::copyfresh::Event;
    const OTHER: u64 = 0x10_d000_0000;
    for case in ["partial", "cpu_event", "compression_off", "alias_debt", "other_level", "pending_fill", "shared_keys"] {
        let (mut im, s, table, _, mut rects) = taken_fill();
        let mut words = s.t.raw;
        let mut level = 0;
        match case {
            "partial" => rects[0].1.3 /= 2,
            "cpu_event" => table.invalidate(META.base + 0x100, 0x100, Event::PortWrite),
            "compression_off" => words[6] &= !DCC_ENABLE,
            "alias_debt" => im.refills.refill.stale.get_mut(&BASE).unwrap().alias_put(BASE, BASE + 4, BASE - 4),
            "other_level" => level = 1,
            "pending_fill" => ImageStore::meta_filled(&mut im, META, 0x1010_1010),
            "shared_keys" => {
                im.surf_insert(OTHER, entry(OTHER, s.layout.as_ref().unwrap().clone(), s.format, Made::Color, 1, 1));
                im.meta_note_dcc(OTHER, META.base, META.len);
            }
            _ => unreachable!(),
        }
        ImageStore::store_proved_dcc_overwrite(&mut im, &words, BASE, level, &|| rects.clone());
        assert_eq!(im.refills.meta_writes.superseded, 0, "{case}");
        im.meta_carried_flip(im.freshness.fresh.stamp());
        assert_eq!(im.stale_held_meta(BASE), Err(dcckeys::why::FILL_STALE), "{case}");
        im.active.surfaces.clear();
    }
}

/// fill82: the same held target as `fixture`, bound as a colour target with its DCC, with no older data write (a refill owed over the cell turns the
/// opening proof off in `record_color_stores`), its own event table and memory with no writer proof (every fill goes stale at a flip unless retired).
fn raster_target() -> (NativeImages, crate::gpu::native_frame::issue::seam::Surface, &'static crate::gpu::native_frame::copyfresh::Freshness) {
    let (w, h) = (3839, 2159);
    let words = [
        (BASE >> 8) as u32, (71 << 20) | ((w & 3) << 30), (w >> 2) | (h << 14),
        4 | (5 << 3) | (6 << 6) | (7 << 9) | (27 << 20) | (9 << 28), 0, 0,
        DCC_ENABLE | DCC_PIPE_ALIGNED | DCC_ALPHA_ON_MSB | (((META.base >> 8) as u32) << 24),
        (META.base >> 16) as u32,
    ];
    let s = texture_spec(&words).unwrap();
    let mut im = NativeImages::new();
    im.retirement.live_retire = true;
    let e = entry(BASE, s.layout.as_ref().unwrap().clone(), s.format, Made::Color, 1, 1);
    let surface = crate::gpu::native_frame::issue::seam::Surface {
        base: BASE, image: e.image, view: vk::ImageView::null(), format: e.format,
        extent: vk::Extent3D { width: e.width, height: e.height, depth: 1 },
        aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR,
    };
    im.surf_insert(BASE, e);
    im.note_compression(BASE, true);
    im.meta_note_dcc(BASE, META.base, META.len);
    let table: &'static crate::gpu::native_frame::copyfresh::Freshness = Box::leak(Box::new(crate::gpu::native_frame::copyfresh::Freshness::new()));
    im.freshness.fresh = crate::gpu::native_frame::streamnote::Cursor::over(table);
    im.refills.meta_writes.writers = Some(Box::new(NoBacking));
    (im, surface, table)
}

/// The target bind took the fill (its clear is the image's), as `taken_fill`.
fn take_raster_fill(im: &mut NativeImages) {
    ImageStore::meta_filled(im, META, 0);
    im.refills.meta.take(META.base, META.base + META.len);
}

/// One recorded opening draw of a colour pass into the target's only cell: `area` is the opening proof (DONT_CARE, every channel), None none.
fn raster_pass(im: &mut NativeImages, surface: crate::gpu::native_frame::issue::seam::Surface, area: Option<CoverRect>) {
    use crate::gpu::native_frame::draw::color_pass::{End, Read};
    let at = crate::gpu::native_frame::compute::At { queue: 3, submit: 5, packet: 0, seq: 7 };
    let write = Read { surface, level: 0, layers: (0, 1), samples: 1 };
    let mut pass = End::new(at, 19);
    if let Some(area) = area {
        pass.opening_area = area;
        pass.opening_reads.push(write);
    }
    let end = std::sync::Arc::new(pass);
    ImageStore::record_color_stores(im, &[Some(write)], &end, at);
    end.finish();
}

#[test]
fn a_whole_opening_raster_pass_retires_the_taken_fill_over_the_target_keys() {
    let (mut im, surface, _) = raster_target();
    let (lo, hi) = (META.base, META.base + META.len);
    let full = (0, 0, surface.extent.width, surface.extent.height);
    take_raster_fill(&mut im);
    raster_pass(&mut im, surface, Some(full));
    assert_eq!(im.refills.meta_writes.superseded, 1, "record_color_stores kept the opening proof and retired the keys");
    assert!(im.refills.meta_writes.carried.is_empty(), "the fill covered only the target's keys");
    im.meta_carried_flip(im.freshness.fresh.stamp());
    assert_eq!(im.stale_held_meta(BASE), Ok(()), "the keys are the pass's own, not the dropped fill's");
    assert!(im.stale_carried_meta(lo, hi).is_ok());
    im.active.surfaces.clear();
}

#[test]
fn a_whole_opening_raster_pass_after_the_flip_ends_the_stale_mark() {
    let (mut im, surface, _) = raster_target();
    let full = (0, 0, surface.extent.width, surface.extent.height);
    take_raster_fill(&mut im);
    im.meta_carried_flip(im.freshness.fresh.stamp());
    assert_eq!(im.stale_held_meta(BASE), Err(dcckeys::why::FILL_STALE), "the unproven fill went stale at the flip");
    raster_pass(&mut im, surface, Some(full));
    assert_eq!((im.refills.meta_writes.stale_retired, im.refills.meta_writes.superseded), (1, 0));
    assert_eq!(im.stale_held_meta(BASE), Ok(()));
    im.active.surfaces.clear();
}

/// Negative controls: a partial or unproven opening, a pass recorded before the fill, a CPU event over the keys, compression off, a pending fill
/// and keys another held image shares all leave the fill to the flip, which makes it stale as before.
#[test]
fn a_partial_unproven_earlier_or_shared_raster_pass_leaves_the_fill_to_the_flip() {
    use crate::gpu::native_frame::copyfresh::Event;
    const OTHER: u64 = 0x10_d000_0000;
    for case in ["partial", "no_proof", "pass_before_fill", "cpu_event", "compression_off", "pending_fill", "shared_keys"] {
        let (mut im, surface, table) = raster_target();
        let mut area = Some((0, 0, surface.extent.width, surface.extent.height));
        if case == "pass_before_fill" {
            raster_pass(&mut im, surface, area);
        }
        take_raster_fill(&mut im);
        match case {
            "partial" => area = Some((0, 0, surface.extent.width, surface.extent.height / 2)),
            "no_proof" => area = None,
            "pass_before_fill" => {}
            "cpu_event" => table.invalidate(META.base + 0x100, 0x100, Event::PortWrite),
            "compression_off" => im.active.surfaces.get_mut(&BASE).unwrap().dcc = false,
            "pending_fill" => ImageStore::meta_filled(&mut im, META, 0x1010_1010),
            "shared_keys" => {
                let layout = im.active.surfaces[&BASE].layout.clone().unwrap();
                im.surf_insert(OTHER, entry(OTHER, layout, surface.format, Made::Color, 1, 1));
                im.meta_note_dcc(OTHER, META.base, META.len);
            }
            _ => unreachable!(),
        }
        if case != "pass_before_fill" {
            raster_pass(&mut im, surface, area);
        }
        assert_eq!(im.refills.meta_writes.superseded, 0, "{case}");
        im.meta_carried_flip(im.freshness.fresh.stamp());
        if case == "compression_off" {
            assert_eq!(im.stale_carried_meta(META.base, META.base + META.len), Err(dcckeys::why::FILL_STALE), "{case}");
        } else {
            assert_eq!(im.stale_held_meta(BASE), Err(dcckeys::why::FILL_STALE), "{case}");
        }
        im.active.surfaces.clear();
    }
}
