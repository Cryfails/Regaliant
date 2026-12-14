use super::*;
use crate::gpu::native_frame::{
    file_host::{Meta, SparseMapEvidence},
    images::{NoDiag, WithPictures, sparse::{dense, host, offer::{SparseFamily, SparseReport, offer_of}}},
    issue::seam::{BufRef, ImageStore},
    prtpics::policy::Off as PicturesOff,
};
use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};

const PRIMARY: GuestRange = GuestRange { base: 0x10000, len: 0x4000 };
const STENCIL: GuestRange = GuestRange { base: 0x20000, len: 0x4000 };
const METADATA: GuestRange = GuestRange { base: 0x30000, len: 0x4000 };
const HEADER: &str = "format=NFSAVE4\nscreen=test\nexe=test.exe\nframes=1\nframe.0.flip=1\n";
const ONE_CHANGE: &str = "frame.0.maps=maps-0.bin records=0 gen=7..8 changes_known=1 cls=cls-0.bin\n";

struct SavedFrame(SparseMapEvidence);

impl SavedFrame {
    fn new(change: &str) -> Self {
        let lines = if change.is_empty() {
            HEADER.to_string()
        } else {
            format!("{HEADER}{ONE_CHANGE}mapchg.0.0=8 {change}\n")
        };
        Self(Meta::parse(&lines).unwrap().sparse_map_evidence(&[0]))
    }
}

impl Arena for SavedFrame {
    fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { unreachable!() }
    fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { unreachable!() }
    fn save_hole(&self, _: GuestRange) -> Option<&str> { unreachable!() }
    fn unordered_sparse_map(&self, range: GuestRange, depth: bool) -> bool {
        self.0.may_change(range, depth)
    }
}

pub(crate) fn map_order_batch() -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    // The complete log can intersect each plane independently, miss all planes
    // (including touching endpoints), or distinguish depth backing from color on a
    // HostWrite. A missing log is the remaining input from the capture reader.
    let tests = [
        ("10000 14000 unmap", false, None, None, false),
        ("20000 24000 unmap", true, Some(STENCIL), Some(METADATA), false),
        ("30000 34000 unmap", true, Some(STENCIL), Some(METADATA), false),
        ("14000 20000 unmap", true, Some(STENCIL), Some(METADATA), true),
        ("20000 24000 unmap", true, None, Some(METADATA), true),
        ("30000 34000 unmap", true, Some(STENCIL), None, true),
        ("10000 14000 host-write", false, None, None, true),
        ("10000 14000 host-write", true, None, None, false),
        ("20000 24000 host-write", true, Some(STENCIL), None, false),
        ("30000 34000 host-write", true, None, Some(METADATA), false),
        ("10000 14000", false, None, None, false),
        ("10000 14000 map 1 10 40000", false, None, None, false),
        ("", false, None, None, false),
    ];
    for (index, (change, depth, stencil, metadata, proven)) in tests.into_iter().enumerate() {
        let arena = SavedFrame::new(change);
        let occurrence = Occurrence { command: index as u64, version: 1, generation: 7 };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || Input {
            row: REPLAY_MAP_ORDER_ROW, scenario: "image_replay", class: "native_input",
            occurrence, run: Run::Fixture,
            provenance: Provenance::Exact { facts: "NFSAVE4 frame map log and image plane ranges" },
            device_offer: 0, specialization: "native sparse creation",
        });
        let expected = if proven { Ok(()) } else { Err(name::PRT_REPLAY_MAP_ORDER_UNPROVEN) };
        assert_eq!(take_replay_map_order(&mut evaluation, &arena, PRIMARY, depth, stencil, || metadata), expected, "{change:?}");
        assert_eq!(take_replay_map_order(&mut Evaluation::<Off>::off(), &arena, PRIMARY, depth, stencil, || metadata), expected);
    }
    batch
}

#[test]
fn fixrsparse2_replay_map_order_audit() {
    use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};
    let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
    let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter()
        .filter(|row| row.key == REPLAY_MAP_ORDER_ROW).collect();
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter()
        .filter(|entry| entry.row == REPLAY_MAP_ORDER_ROW).collect();
    assert_eq!((rows.len(), entries.len()), (1, 2));
    let batch = map_order_batch();
    let audit = verify(rows, &entries, [&batch], AuditMode::Unit { expected: &[] }, &Proofs::default()).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}

#[test]
fn fixrsparse2_strict_keeps_dense_creation_and_proven_stays_sparse() {
    let _device = crate::mem::test_state::DEVICE.lock();
    // The image store reads the device context. Another test used to start it: with a narrow filter this one ran alone and panicked "Vulkan not
    // initialized". It starts the context itself and, like the other device tests, is skipped on a machine with no Vulkan device.
    if let Err(e) = crate::gpu::vk::init() {
        eprintln!("fixrsparse2 device test skipped: no Vulkan device ({e})");
        return;
    }
    let unordered = SavedFrame::new("10000 14000 unmap");
    let untouched = SavedFrame::new("14000 18000 unmap");
    let offer = offer_of(&SparseReport {
        binding: true, image2d: true, strict: true,
        families: vec![SparseFamily { flags: vk::QueueFlags::SPARSE_BINDING, count: 1 }],
        ..Default::default()
    });
    let ask = Ask {
        format: vk::Format::R8G8B8A8_UNORM, usage: vk::ImageUsageFlags::SAMPLED,
        flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume: false,
        samples: vk::SampleCountFlags::TYPE_1, width: 256, height: 128, depth: 1, layers: 1, levels: 1,
    };
    let mut probe = make::fakes::FakeProbe::yes();
    // The base's replay store had no binder. The offer check then selected dense creation.
    let base = make::verdict(true, false, false, &offer, &ask, &mut probe);
    assert_eq!(base, make::Verdict::Dense(name::PRT_SPARSE_UNSUPPORTED));

    let mut replay = NativeImages::<WithPictures<NoDiag, PicturesOff>>::with_diagnostics();
    host::attach_replay(&mut replay, Some(&offer), host::ReplayBind::default);
    assert_eq!(make::verdict(true, replay.sparse.attached(), false, &offer, &ask, &mut probe), make::Verdict::Sparse);

    let route = replay.replay_map_fallback(&unordered, PRIMARY, false, None, || panic!("primary already settles the decision"));
    let Some(Made::Dense(reason)) = route else { panic!("strict must take the base's dense path") };
    assert_eq!(reason, name::PRT_REPLAY_MAP_ORDER_UNPROVEN);
    assert!(dense::route_of(Some(reason)).is_dense());
    assert_eq!(replay.sparse.notes.get(reason), Some(&1));

    assert!(replay.replay_map_fallback(&untouched, PRIMARY, false, None, || None).is_none());
    assert!(take_sparse_host(&mut Evaluation::<Off>::off(), &replay.sparse).is_some());
    assert_eq!(replay.sparse.notes.get(reason), Some(&1));

    let mut live = NativeImages::new();
    assert!(live.replay_map_fallback(&unordered, PRIMARY, false, None, || panic!("live never asks map order")).is_none());
    assert!(live.sparse.notes.is_empty());
}

#[test]
fn fixrsparse2_taint_follows_the_held_image() {
    use crate::gpu::native_frame::images::{Made as ImageMade, alias};
    let desc = SurfaceDesc { sw_mode: 24, format: 22, width: 128, height: 128, levels: 1, slices: 1, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc).unwrap();
    let mut entry = alias::tests::entry(PRIMARY.base, layout.clone(), 1, 1, ImageMade::Texture);
    let mut replay = NativeImages::<WithPictures<NoDiag, PicturesOff>>::with_diagnostics();
    assert!(!replay.replay_map_order_unproven(PRIMARY.base, None));
    let dense = |fallback| dense::Dense {
        fallback, base: PRIMARY.base, slice: layout.slice_size, layers: 1,
        lo: 0, hi: layout.slice_size, view: None, mips: 0..1, spans: vec![], depth_runs: None,
    };
    entry.dense = Some(dense(name::PRT_SPARSE_UNSUPPORTED));
    replay.active.surfaces.insert(PRIMARY.base, entry);
    let ordinary_dense = replay.replay_map_order_unproven(PRIMARY.base, None);

    replay.active.surfaces.get_mut(&PRIMARY.base).unwrap().dense = Some(dense(name::PRT_REPLAY_MAP_ORDER_UNPROVEN));
    let named_dense = replay.replay_map_order_unproven(PRIMARY.base, Some(vk::Image::null()));
    let current = replay.replay_map_order_unproven(PRIMARY.base, None);
    let unrelated = replay.replay_map_order_unproven(STENCIL.base, None);
    let replaced = replay.replay_map_order_unproven(PRIMARY.base, Some(<vk::Image as vk::Handle>::from_raw(1)));
    // The entry has no device allocation. Remove it before the store's Vulkan teardown.
    replay.active.surfaces.remove(&PRIMARY.base);

    assert!(!ordinary_dense);
    assert!(named_dense && current);
    assert!(!unrelated && !replaced);
}
