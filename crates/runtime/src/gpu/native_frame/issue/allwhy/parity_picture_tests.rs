//! Fenced-picture parity from allwhy6-plan.md, "Existing parity debt".

use super::*;
use crate::gpu::native_frame::{
    bindless::{self, Key, Purpose, Slot},
    file_host::{Save, testsave},
    images::{self, NativeImages, WithPictures},
    issue::{
        allwhy::{self, Census},
        barrier::parity_fence,
        seam::{Surface, Use},
    },
    replay_cli::decode_png,
    resolve::{Job, Resolver, Src, Stamp, record_picture_batches},
    ring::{self, TableNote, UseEntry},
};
use crate::gpu::vk::{ctx, init};
use ash::vk;
use std::{
    cell::{Cell, RefCell},
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const DIRECT: u64 = 0x1400_0000;
const RESOLVED: u64 = DIRECT + 0x1_0000;
const OTHER: u64 = RESOLVED + 0x1_0000;
const BASES: [u64; 3] = [DIRECT, RESOLVED, OTHER];
const SIDE: u32 = 16;
const RGBA: vk::Format = vk::Format::R8G8B8A8_UNORM;
const READ_LAYOUT: vk::ImageLayout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
const FIRST: At = At {
    queue: 1,
    submit: 2,
    seq: 7,
    packet: 0x7010,
};
const OPPOSITE: At = At {
    queue: 2,
    submit: 3,
    seq: 7,
    packet: 0x7020,
};
const FAILED: At = At {
    queue: 1,
    submit: 2,
    seq: 8,
    packet: 0x8010,
};
const SKIP: &str = crate::gpu::native_frame::draw::refusal::DRAW_PREDICATED;

/// RDNA2 ISA Table 45, a 2D RGBA8 UNORM T# with identity selectors and 64 KiB S layout.
fn descriptor(base: u64) -> [u32; 8] {
    let select = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let last = SIDE - 1;
    [
        (base >> 8) as u32,
        (56 << 20) | ((last & 3) << 30),
        (last >> 2) | (last << 14) | (1 << 31),
        select | (9 << 20) | (9 << 28),
        0,
        0,
        0,
        0,
    ]
}

fn pixels(image: usize) -> Vec<u8> {
    (0..SIDE * SIDE)
        .flat_map(|i| {
            [
                (i % SIDE * 17) as u8,
                (i / SIDE * 17) as u8,
                [19, 121, 237][image],
                255,
            ]
        })
        .collect()
}

// This directory is newly created for this test. Remove only its fixture files,
// each by the exact path returned by read_dir.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        fn remove_test_files(in_dir: &Path) {
            if let Ok(entries) = fs::read_dir(in_dir) {
                for entry in entries.flatten() {
                    if let Ok(kind) = entry.file_type() {
                        if kind.is_dir() {
                            remove_test_files(&entry.path());
                        } else if kind.is_file() {
                            let _ = fs::remove_file(entry.path());
                        }
                    }
                }
            }
        }
        remove_test_files(&self.0);
    }
}

struct SlotWords(vk::Buffer, vk::DeviceMemory, *mut u8);

impl SlotWords {
    fn new() -> Self {
        let (buf, memory, mapped) = ctx()
            .host_buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER)
            .expect("resolver output block");
        unsafe { std::ptr::write_bytes(mapped, 0, 16) };
        Self(buf, memory, mapped)
    }

    fn read(&self) -> [u32; 4] {
        // Vulkan Synchronization and Cache Control, Host Read Ordering Guarantees.
        // VkRecorder records the shader-to-host dependency and waits for the fence.
        std::array::from_fn(|i| unsafe { self.2.cast::<u32>().add(i).read() })
    }
}

impl Drop for SlotWords {
    fn drop(&mut self) {
        let c = ctx();
        unsafe {
            c.device.unmap_memory(self.1);
            c.device.destroy_buffer(self.0, None);
            c.device.free_memory(self.1, None);
        }
    }
}

#[derive(Debug, PartialEq)]
struct Outcome {
    verdicts: Vec<Verdict>,
    tally: Tally,
    holes: Vec<Hole>,
    ring_bytes: Vec<u8>,
    resolved_bases: Vec<u64>,
    direct_bytes: Vec<u8>,
}

struct Fixture {
    scratch: Scratch,
    save: Arc<Save>,
    cell: Cell<usize>,
    pictures: RefCell<[Option<BTreeMap<String, Vec<u8>>>; 2]>,
    census: RefCell<[Option<Vec<(&'static str, u64)>>; 2]>,
}

impl Fixture {
    fn new() -> Self {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let scratch = Scratch(std::env::temp_dir().join(format!(
            "native-parity-pictures-{}-{suffix}",
            std::process::id()
        )));
        fs::create_dir(&scratch.0).unwrap();
        let blocks = BASES
            .into_iter()
            .enumerate()
            .map(|(index, base)| {
                let layout = images::texture_spec(&descriptor(base))
                    .unwrap()
                    .layout
                    .unwrap();
                let mut tiled = vec![0; layout.slice_size as usize];
                layout.tile_mip(&pixels(index), 0, 0, &mut tiled).unwrap();
                (base, tiled)
            })
            .collect();
        testsave::write(
            &scratch.0,
            "picture-parity",
            &[testsave::TestFrame {
                flip: 0,
                display: testsave::display(),
                trace: Vec::new(),
                blocks,
            }],
            testsave::Deflate::Raw,
        );
        let save = Arc::new(Save::open(&scratch.0).unwrap());
        Self {
            scratch,
            save,
            cell: Cell::default(),
            pictures: RefCell::default(),
            census: RefCell::default(),
        }
    }
}

fn register(s: Surface, rec: &mut impl Recorder) -> Slot {
    rec.image_use(s.image, s.aspect, Use::Read);
    let binding = bindless::binding_of_view(vk::ImageViewType::TYPE_2D, RGBA, false).unwrap();
    bindless::table()
        .unwrap()
        .sampled(
            s.view,
            READ_LAYOUT,
            binding,
            Some(Key::tsharp(&descriptor(s.base), Purpose::SampledReadOnly)),
        )
        .unwrap()
}

fn expected_use(at: At, slot: Slot) -> UseEntry {
    UseEntry {
        seq: at.seq as u32,
        queue: at.queue,
        code: rdna::translate::ring::USE_IMAGE,
        addr: u64::from(slot.binding),
        extra: u64::from(slot.index),
    }
}

fn record_slots<D: ReplayDiagnostics, P: PicturePolicy>(
    w: &mut World<D, P>,
    resolver: &mut Resolver,
    buffer: vk::Buffer,
    specs: &[(At, Surface, Slot, u32)],
) {
    let jobs: Vec<_> = specs
        .iter()
        .map(|&(_, surface, slot, word)| {
            let mut job = Job::table_entry(
                descriptor(surface.base).map(Src::Known).to_vec(),
                word,
                slot.binding,
            );
            job.block = (buffer, 0);
            job
        })
        .collect();
    let runs = w.arena.device_runs();
    let address = w.rec.ring().address();
    let epoch = w.rec.write_epoch();
    if let Some(limit) = w.rec.picture_resolve_jobs() {
        assert!(limit >= jobs.len());
        // One real resolver batch and fence can complete reads from two console
        // queues with the same sequence number on the replay's VkQueue.
        record_picture_batches::<allwhy::what_if::Off>(
            &mut w.rec,
            limit,
            &jobs,
            epoch,
            &mut *w.images,
            |cb, chunk, stamp, picture_ring, _| {
                assert_eq!(chunk.len(), jobs.len());
                for (job, &(at, ..)) in chunk.iter().zip(specs) {
                    resolver.record_pictures(
                        cb,
                        std::slice::from_ref(job),
                        stamp,
                        at.seq as u32,
                        at.queue,
                        address,
                        &runs,
                        picture_ring,
                    )?;
                }
                Ok(true)
            },
        )
        .unwrap();
        w.images.note_prt_resolver_reads();
    } else {
        assert!(!P::ENABLED, "picture resolver setup failed");
        let cb = w.rec.cmd();
        let stamp = Stamp {
            recording: w.rec.recording(),
            start: epoch,
            now: epoch,
        };
        for (job, &(at, ..)) in jobs.iter().zip(specs) {
            resolver
                .record(
                    cb,
                    std::slice::from_ref(job),
                    stamp,
                    at.seq as u32,
                    at.queue,
                    address,
                    &runs,
                    true,
                )
                .unwrap();
        }
    }
}

fn note_result<D: ReplayDiagnostics, P: PicturePolicy>(
    w: &mut World<D, P>,
    at: At,
    verdict: Verdict,
) {
    if D::ENABLED {
        let frame = D::collecting(&mut w.allwhy);
        let first = allwhy::first_hole(w.holes.holes(), at, verdict);
        frame.finish(at, op::DRAW_INDEX_AUTO, verdict, first, false, false);
    }
    w.draws.note(verdict);
}

fn direct_read<D: ReplayDiagnostics, P: PicturePolicy>(
    w: &mut World<D, P>,
    at: At,
    surface: Surface,
) {
    w.images.set_command(at.cmd());
    assert_eq!(
        w.with_ctx(|cx, _, _| cx
            .images
            .texture(&mut cx.io, &descriptor(surface.base), false)),
        Ok(surface)
    );
    note_result(w, at, Verdict::Done);
    w.prt_reads(at, false, &Verdict::Done, false);
}

fn seed_canonical_ring<P: PicturePolicy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(rec: &VkRecorder<P, F>) -> Vec<u32> {
    // A two-entry logical ring makes every later resolver append overflow.
    // Both records address entry zero but their console queues differ.
    let mut words = vec![2, 2, 0, 0];
    for (at, name) in [
        (FIRST, "parity_first_queue"),
        (OPPOSITE, "parity_opposite_queue"),
    ] {
        rec.ring().notes().add(TableNote {
            at,
            entries: 1,
            failed: vec![(0, name.into(), at.packet)],
        });
        words.extend([
            at.seq as u32,
            ring::CODE_IMAGE_TABLE_ENTRY,
            0,
            0,
            at.queue,
            ring::KIND_HOLE,
            0,
            0,
        ]);
    }
    rec.ring().seed(&word_bytes(&words));
    words
}

fn word_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn pictures_on_disk(cell_dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let folder = cell_dir.join("prtpics-f0");
    let root_files: Vec<_> = fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    let names = [
        format!("texture-{DIRECT:x}-0"),
        format!("texture-{RESOLVED:x}-1"),
    ];
    assert_eq!(
        root_files.into_iter().collect::<BTreeSet<_>>(),
        [
            "textures.tsv".to_string(),
            "descriptor-coverage.txt".to_string(),
            names[0].clone(),
            names[1].clone()
        ]
        .into()
    );
    let read = |name: &str| fs::read(folder.join(name)).unwrap();
    let mut output = BTreeMap::new();
    let index = read("textures.tsv");
    let rows: Vec<_> = std::str::from_utf8(&index).unwrap().lines().collect();
    assert_eq!(rows.len(), 3, "two distinct captures: {rows:?}");
    assert!(
        rows[1].contains("old_source=saved_guest_blocks_frame_start")
            && rows[1].contains("references=2 first=draw q1 #1 submit=2 packet=0x1010")
    );
    assert!(
        rows[2].contains("old_source=saved_guest_blocks_frame_start")
            && rows[2]
                .contains("references=1 first=draw q1 #7 submit=2 packet=0x7010 device_resolved")
    );
    output.insert("textures.tsv".into(), index);
    let coverage = read("descriptor-coverage.txt");
    assert_eq!(coverage, b"q1 #8 submit=2 packet=0x8010 vk_wait_failed\n");
    output.insert("descriptor-coverage.txt".into(), coverage);
    for (i, name) in names.iter().enumerate() {
        let mut read = |file: &str| {
            let key = format!("{name}/{file}");
            let bytes = read(&key);
            output.insert(key, bytes.clone());
            bytes
        };
        let rgba = pixels(i);
        let pair: Vec<_> = rgba
            .chunks_exact(SIDE as usize * 4)
            .flat_map(|row| row.iter().chain(row).copied())
            .collect();
        for (file, width, expected) in [
            ("mip-0-native.png", SIDE, &rgba),
            ("mip-0-old.png", SIDE, &rgba),
            ("mip-0-side.png", SIDE * 2, &pair),
        ] {
            let png = decode_png(&read(file)).unwrap();
            assert_eq!(
                (png.width, png.height, &png.rgba),
                (width, SIDE, expected),
                "{name}/{file}"
            );
        }
        let commands = read("commands.txt");
        let expected: &[u8] = if i == 0 {
            b"draw q1 #1 submit=2 packet=0x1010\ndraw q1 #9 submit=2 packet=0x9010\n"
        } else {
            b"draw q1 #7 submit=2 packet=0x7010 device_resolved\n"
        };
        assert_eq!(commands, expected);
        let regions = String::from_utf8(read("regions.txt")).unwrap();
        let rows: Vec<_> = regions.lines().skip(1).collect();
        assert_eq!(rows.len(), 1);
        assert!(
            rows[0].starts_with(
                "mip=0 layer=0 sample=0 x=0 y=0 width=16 height=16 resident resident=256 "
            ),
            "{regions}"
        );
        let mips = String::from_utf8(read("mips.tsv")).unwrap();
        assert_eq!(
            mips.lines().nth(1),
            Some("0\t16\t16\t1\t1\t16\t16\t1\tavailable")
        );
    }
    output
}

impl allwhy::ParityFixture for Fixture {
    type Outcome = Outcome;

    fn run<D: ReplayDiagnostics, P: PicturePolicy>(&self, run_all: bool) -> Outcome {
        let cell = self.cell.get();
        self.cell.set(cell + 1);
        let out = self.scratch.0.join(format!("cell-{cell}"));
        fs::create_dir(&out).unwrap();
        let host = Arc::new(FileHost::new(self.save.clone(), 0).unwrap());
        let arena = GpuArena::build(&host, 0).unwrap();
        let mut rec = VkRecorder::<P, D::WriterFence>::with_writer_fences(Vec::new(), arena.written.clone()).unwrap();
        let mut images = NativeImages::<WithPictures<D::Images, P>>::with_diagnostics();
        images.set_run_all(run_all);
        if D::ENABLED {
            images.observe_image_frame(0);
        }
        let missing = images.parity_unowned_view(OTHER + 0x1_0000);
        assert_eq!(missing, Err(images::name::IMAGE_CREATE));
        let mut start_holes = HoleBook::default();
        let [direct, resolved, other] = BASES.map(|base| {
            let mut io = Io {
                arena: &arena,
                rec: &mut rec,
                holes: &mut start_holes,
            };
            let surface = images
                .texture(&mut io, &descriptor(base), false)
                .expect("the synthetic save holds the complete texture");
            images.parity_dense_picture(base);
            surface
        });
        assert!(start_holes.holes().is_empty(), "{:?}", start_holes.holes());
        let resolved_slot = register(resolved, &mut rec);
        let other_slot = register(other, &mut rec);
        assert_eq!(resolved_slot.binding, other_slot.binding);
        assert_ne!(resolved_slot.index, other_slot.index);
        assert!(resolved_slot.index > 0 && other_slot.index > 0);
        let copy = |rec: &mut VkRecorder<P, D::WriterFence>| {
            rec.read_image(
                direct.image,
                direct.aspect,
                direct.extent,
                u64::from(SIDE * SIDE * 4),
            )
            .unwrap()
        };
        assert_eq!(
            copy(&mut rec),
            pixels(0),
            "direct bytes before picture completion"
        );
        let mut full_ring = seed_canonical_ring(&rec);
        let mut frame = P::frame(&P::output(&out), &self.save, 0).unwrap();
        if P::ENABLED {
            images.log_writers();
            rec.reset_picture_descriptors();
            rec.note_picture_setup(&mut frame);
            assert!(rec.picture_resolve_jobs().is_some());
        }
        let mut consumers = Consumers::not_drawn_yet();
        consumers.images = Box::new(images);
        let mut totals = D::Totals::default();
        let block = SlotWords::new();
        let mut resolver = Resolver::new();
        let mut w =
            World::<D, P>::with_diagnostics(arena, rec, consumers, D::start(&totals, 0), frame);
        w.unrun.run_all = run_all;
        let first_direct = At {
            seq: 1,
            packet: 0x1010,
            ..FIRST
        };
        let before_direct = w.rec.submits;
        direct_read(&mut w, first_direct, direct);
        assert_eq!(w.rec.submits - before_direct, u64::from(P::ENABLED));

        // The picture ring must take both entries even with no space in the frame ring.
        // Put the opposite queue first to detect a sequence-only lookup or early exit.
        record_slots(
            &mut w,
            &mut resolver,
            block.0,
            &[
                (OPPOSITE, other, other_slot, 1),
                (FIRST, resolved, resolved_slot, 0),
            ],
        );
        note_result(&mut w, FIRST, Verdict::Done);
        let before_resolved = w.rec.submits;
        w.prt_reads(FIRST, false, &Verdict::Done, false);
        assert_eq!(w.rec.submits - before_resolved, 2 * u64::from(P::ENABLED));
        let mut cursor = 0;
        if P::ENABLED {
            let ring = w.rec.picture_descriptors().unwrap();
            assert_eq!(
                ring.uses_after_fence(&mut cursor),
                (
                    &[
                        expected_use(OPPOSITE, other_slot),
                        expected_use(FIRST, resolved_slot)
                    ][..],
                    false
                )
            );
        }

        // A skipped command can have resolver output in flight, but must not capture
        // that output or a direct read reported during its unsuccessful bind.
        w.images.log_read(OTHER, &|| "skipped direct read".into());
        record_slots(
            &mut w,
            &mut resolver,
            block.0,
            &[(OPPOSITE, other, other_slot, 2)],
        );
        let before_skip = w.rec.submits;
        let skip = Verdict::SkipDetail(SKIP, 0x31);
        let mut skip_hole = Hole::new(SKIP, OPPOSITE.packet);
        skip_hole.at = Some(OPPOSITE);
        skip_hole.detail = Some(0x31);
        w.holes.hole(skip_hole.clone());
        note_result(&mut w, OPPOSITE, skip);
        w.prt_reads(OPPOSITE, false, &skip, false);
        assert_eq!(w.rec.submits - before_skip, u64::from(P::ENABLED));
        if P::ENABLED {
            assert_eq!(
                w.rec
                    .picture_descriptors()
                    .unwrap()
                    .uses_after_fence(&mut cursor),
                (&[expected_use(OPPOSITE, other_slot)][..], false)
            );
        }

        record_slots(
            &mut w,
            &mut resolver,
            block.0,
            &[(FAILED, other, other_slot, 3)],
        );
        note_result(&mut w, FAILED, Verdict::Done);
        let before_failure = w.rec.submits;
        let consumed =
            parity_fence::with_timeout(|| w.prt_reads(FAILED, false, &Verdict::Done, false));
        assert_eq!(consumed, P::ENABLED);
        assert_eq!(w.rec.submits - before_failure, u64::from(P::ENABLED));
        if P::ENABLED {
            assert_eq!(
                w.rec
                    .picture_descriptors()
                    .unwrap()
                    .uses_after_fence(&mut cursor),
                (&[][..], false)
            );
            assert_eq!(
                w.rec.begin_picture_resolve(),
                Err("prt_picture_descriptor_ring_fence_pending")
            );
        } else {
            assert!(w.rec.picture_descriptors().is_none());
        }
        let before_repeat = w.rec.submits;
        direct_read(
            &mut w,
            At {
                seq: 9,
                packet: 0x9010,
                ..FIRST
            },
            direct,
        );
        assert_eq!(
            w.rec.submits, before_repeat,
            "the repeated direct read must not recapture"
        );

        w.close_draw();
        w.rec.submit_wait().unwrap();
        if P::ENABLED {
            assert_eq!(
                w.rec
                    .picture_descriptors()
                    .unwrap()
                    .uses_after_fence(&mut cursor),
                (&[expected_use(FAILED, other_slot)][..], false)
            );
        }
        let slots = block.read();
        assert_eq!(
            slots,
            [
                resolved_slot.index,
                other_slot.index,
                other_slot.index,
                other_slot.index
            ],
            "resolved output dwords"
        );
        let resolved_bases = {
            let table = bindless::existing().unwrap();
            slots
                .into_iter()
                .map(|slot| table.slot_view(resolved_slot.binding, slot).unwrap().base)
                .collect()
        };
        assert_eq!(resolved_bases, [RESOLVED, OTHER, OTHER, OTHER]);

        full_ring[0] += 4;
        // The descriptor resolver's append_resolve_entry writes the overflow bit to 1.
        full_ring[2] = 1;
        let ring_bytes = w.rec.ring().bytes();
        assert_eq!(
            ring_bytes,
            word_bytes(&full_ring),
            "bounded canonical entries and overflow"
        );
        w.holes_after_fence();
        assert_eq!(w.rec.ring().bytes(), ring_bytes);
        let mut owned = Hole::new("image_table_entry:parity_first_queue", FIRST.packet);
        owned.at = Some(FIRST);
        let mut overflow = Hole::new(ring::RING_OVERFLOW, 6);
        overflow.detail = Some(0);
        assert_eq!(w.holes.holes(), [skip_hole, owned, overflow]);
        let holes = w.holes.holes().to_vec();
        let tally = w.draws.clone();
        assert_eq!((tally.done, tally.tainted, tally.refused()), (4, 0, 1));
        let direct_bytes = copy(&mut w.rec);
        assert_eq!(direct_bytes, pixels(0), "direct bytes after all fences");
        let text = w.images.census_names();
        assert_eq!(text.is_empty(), !<D::Census as Census>::ENABLED);
        if <D::Census as Census>::ENABLED {
            let mut cells = self.census.borrow_mut();
            let expected = &mut cells[usize::from(run_all)];
            if let Some(expected) = expected {
                assert_eq!(*expected, text);
            } else {
                *expected = Some(text);
            }
        }

        let (_, _, _, diag, pics) = w.into_parts();
        let report = D::finish(diag, &mut totals);
        assert_eq!(report.is_some(), D::ENABLED);
        if let Some(report) = report {
            let first = report
                .lines()
                .find(|line| line.starts_with("q1 #7 "))
                .unwrap();
            let opposite = report
                .lines()
                .find(|line| line.starts_with("q2 #7 "))
                .unwrap();
            assert!(
                first.contains("strict:\"image_table_entry:parity_first_queue\"")
                    && !first.contains("parity_opposite_queue"),
                "{first}"
            );
            assert!(
                opposite.contains("strict:\"image_table_entry:parity_opposite_queue\"")
                    && !opposite.contains("parity_first_queue")
                    && opposite.contains("detail=0x31"),
                "{opposite}"
            );
            assert!(
                report.lines().any(|line| line.starts_with("frame_event:")
                    && line.contains("ViewImage")
                    && line.contains("owner=None")
                    && line.contains(images::name::IMAGE_CREATE)),
                "{report}"
            );
        }
        P::finish(pics, 0).unwrap();
        if P::ENABLED {
            let actual = pictures_on_disk(&out);
            let mut cells = self.pictures.borrow_mut();
            let expected = &mut cells[usize::from(run_all)];
            if let Some(expected) = expected {
                assert_eq!(*expected, actual);
            } else {
                *expected = Some(actual);
            }
        } else {
            assert!(fs::read_dir(&out).unwrap().next().is_none());
        }
        Outcome {
            verdicts: vec![
                Verdict::Done,
                Verdict::Done,
                skip,
                Verdict::Done,
                Verdict::Done,
            ],
            tally,
            holes,
            ring_bytes,
            resolved_bases,
            direct_bytes,
        }
    }
}

#[test]
fn fenced_pictures_preserve_canonical_outcomes_across_recorders() {
    let _one = crate::mem::test_state::DEVICE.lock();
    let _stream = bindless::one_stream();
    init().expect("fenced-picture parity requires a Vulkan device");
    allwhy::check_parity(Fixture::new());
}
