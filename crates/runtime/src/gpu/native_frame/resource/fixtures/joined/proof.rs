//! Assertions over actual reader and recorder observations. The observation
//! interface accepts evidence after it exists in production. It never
//! supplies resources, completes work, or authorizes a command.
//!
//! Join the taps at successful publish_claims, final read pinning, actual
//! dispatch/draw recording, and the retained source of before_flip_at.
//! Readback events come from the completed native copy or CPU hook.
//! Emit refusals at the operation that first fails. A missing tap leaves
//! the corresponding assertion red instead of substituting census rows.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::{fs, path::Path};

use ash::vk;
use parking_lot::Mutex;

use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    issue::seam::Use,
    live::Wait,
    present::validation::CopyId,
    replay_cli,
    resource::{
        Access, Backing, ClearValue, Content, Coverage, Dependency, IndirectRecord, Operation,
        Phase, Producer, QueueOrder, Region, Resource, ResourceVersion, Storage, Timeline,
        VersionId, checked_end,
    },
    submit,
};

use super::capture::{
    COMPANION, CPU_OUTPUT, CPU_PROGRAM, Case, Command, FRAME, HDR, Inputs, LIVE_LOG,
    LifetimePackets, MASK, Output, Packet, SCENE_DEPTH, title_mask_reference,
};
use super::session::Replay;

/// W9's joined observer takes the actual returned version from publication,
/// the final pinned read from binding, and the result of a real copy/readback.
/// Each case starts with an empty journal in its own process.
#[allow(dead_code)] // Fixture-only integration taps take the recorded values.
#[derive(Debug)]
pub(in crate::gpu::native_frame) enum Event {
    Published(ResourceVersion),
    Pinned {
        reader: Operation,
        usage: Use,
        region: Region,
        version: VersionId,
        backing: Backing,
    },
    Indirect(IndirectRecord),
    BufferBinding {
        at: At,
        program: u64,
        output: u32,
        bytes: GuestRange,
        backing: Vec<Backing>,
    },
    Issued {
        at: At,
        program: u64,
    },
    ShadowInputs {
        at: At,
        program: u64,
        scene: Option<VersionId>,
        splits: [u32; 4],
        active_layers: Vec<u32>,
    },
    Attachment {
        at: At,
        target: Region,
        may_discard: bool,
        full_overwrite: bool,
        prior: Vec<VersionId>,
    },
    Refused {
        at: At,
        program: u64,
        region: Option<Region>,
        reason: &'static str,
    },
    Readback {
        region: Region,
        bytes: Vec<u8>,
        versions: Vec<VersionId>,
        backing: Vec<Backing>,
    },
    LifetimeClear {
        operation: Operation,
        metadata: Vec<VersionId>,
    },
    Display {
        copy: CopyId,
        ordinal: u64,
        address: u64,
        operation: Operation,
        source: Vec<VersionId>,
    },
}

#[derive(Debug)]
pub(super) struct Observation {
    frame: usize,
    event: Event,
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static FRAME_NUMBER: AtomicUsize = AtomicUsize::new(0);
static OBSERVATIONS: Mutex<Vec<Observation>> = Mutex::new(Vec::new());

pub(super) fn begin() {
    assert!(!ACTIVE.swap(true, Ordering::SeqCst));
}

pub(super) fn frame(number: usize) {
    FRAME_NUMBER.store(number, Ordering::SeqCst);
}

/// Call with observations from the native consumers, outside store locks.
/// The closure keeps test collection off in the ordinary test suite.
#[allow(dead_code)] // Called by the integration taps once joined.
pub(in crate::gpu::native_frame) fn observe(make: impl FnOnce() -> Event) {
    if ACTIVE.load(Ordering::SeqCst) {
        let event = make();
        OBSERVATIONS.lock().push(Observation {
            frame: FRAME_NUMBER.load(Ordering::SeqCst),
            event,
        });
    }
}

pub(in crate::gpu::native_frame) fn collecting() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub(super) fn take() -> Vec<Observation> {
    assert!(ACTIVE.swap(false, Ordering::SeqCst));
    std::mem::take(&mut *OBSERVATIONS.lock())
}

pub(super) fn observation_count() -> Option<u64> {
    Some(OBSERVATIONS.try_lock()?.len() as u64)
}

struct Journal<'a> {
    observations: &'a [Observation],
    versions: BTreeMap<VersionId, &'a ResourceVersion>,
}

fn image_base(region: Region) -> Option<u64> {
    match region.resource {
        Resource::Image { span, .. } => Some(span.base),
        _ => None,
    }
}

fn packet(at: At) -> Packet {
    Packet {
        queue: at.queue,
        address: at.packet,
    }
}

fn writer(version: &ResourceVersion) -> Option<Operation> {
    match &version.producer {
        Producer::Gpu { write, .. } => Some(write.declaration().op),
        Producer::Host { .. } => None,
    }
}

fn contains(outer: GuestRange, inner: GuestRange) -> bool {
    outer.base <= inner.base && checked_end(outer).unwrap() >= checked_end(inner).unwrap()
}

fn overlaps(a: GuestRange, b: GuestRange) -> bool {
    a.base < checked_end(b).unwrap() && b.base < checked_end(a).unwrap()
}

fn stored_bytes(version: &ResourceVersion, bytes: GuestRange) -> bool {
    let Producer::Gpu { write, .. } = &version.producer else {
        return false;
    };
    let store = write.store();
    contains(version.region.bytes, bytes)
        && contains(store.region.bytes, bytes)
        && match store.overwrite {
            Coverage::Whole => true,
            Coverage::Bytes(covered) => contains(covered, bytes),
            Coverage::None | Coverage::Texels { .. } => false,
        }
}

impl<'a> Journal<'a> {
    fn new(replay: &'a Replay) -> Self {
        let mut versions = BTreeMap::new();
        for row in &replay.observations {
            if let Event::Published(version) = &row.event {
                assert_ne!(version.id, VersionId(0));
                if let Some(op) = writer(version) {
                    assert_ne!(op.batch.value, 0);
                    assert_ne!(op.recording, 0);
                }
                assert!(
                    versions.insert(version.id, version).is_none(),
                    "a successful publication reused version {:?}",
                    version.id
                );
            }
        }
        Self {
            observations: &replay.observations,
            versions,
        }
    }

    fn events(&self, frame: usize) -> impl Iterator<Item = &'a Event> + '_ {
        self.observations
            .iter()
            .filter(move |row| row.frame == frame)
            .map(|row| &row.event)
    }

    fn output(&self, frame: usize, occurrence: Packet) -> Vec<&'a ResourceVersion> {
        self.events(frame)
            .filter_map(|event| match event {
                Event::Published(version)
                    if writer(version).is_some_and(|op| packet(op.at) == occurrence) =>
                {
                    Some(version)
                }
                _ => None,
            })
            .collect()
    }

    fn pins(&self, frame: usize, occurrence: Packet) -> Vec<&'a ResourceVersion> {
        self.events(frame)
            .filter_map(|event| match event {
                Event::Pinned {
                    reader,
                    version,
                    region,
                    backing,
                    ..
                } if packet(reader.at) == occurrence => {
                    Some(self.pinned_version(*version, *region, *backing))
                }
                _ => None,
            })
            .collect()
    }

    fn pinned_version(
        &self,
        version: VersionId,
        region: Region,
        backing: Backing,
    ) -> &'a ResourceVersion {
        let pinned = self.versions[&version];
        assert!(contains(pinned.region.bytes, region.bytes));
        match (pinned.region.resource, region.resource) {
            (
                Resource::Image { id, surface, span },
                Resource::Image {
                    id: bound,
                    surface: view,
                    span: advertised,
                },
            ) => {
                assert_eq!(id, bound, "pinned an earlier image lifetime");
                assert_eq!((surface.image, surface.aspect), (view.image, view.aspect));
                assert!(span.intersects(&advertised));
            }
            (version_resource, reader_resource) => assert_eq!(
                std::mem::discriminant(&version_resource),
                std::mem::discriminant(&reader_resource),
                "pinned a different resource kind",
            ),
        }
        assert_eq!(
            backing.allocation, pinned.backing.allocation,
            "pinned a different allocation"
        );
        assert!(
            backing
                .overlaps(pinned.backing)
                .expect("revalidate pinned physical backing")
        );
        assert!(!matches!(
            pinned.content,
            Content::Unknown(_) | Content::Pending { .. }
        ));
        pinned
    }

    fn edge(&self, frame: usize, producer: Packet, consumer: Packet, base: u64) {
        let ids = self
            .output(frame, producer)
            .into_iter()
            .filter(|v| image_base(v.region).unwrap_or(v.region.bytes.base) == base)
            .map(|v| v.id)
            .collect::<BTreeSet<_>>();
        assert!(!ids.is_empty(), "{producer:?} did not publish {base:#x}");
        assert!(
            self.pins(frame, consumer)
                .iter()
                .any(|version| ids.contains(&version.id)),
            "{consumer:?} did not pin {producer:?}'s version at {base:#x}"
        );
    }

    fn readback(
        &self,
        frame: usize,
        output: &[&ResourceVersion],
        check: impl Fn(Region) -> bool,
    ) -> &[u8] {
        let ids: BTreeSet<_> = output.iter().map(|v| v.id).collect();
        assert!(!ids.is_empty(), "readback has no published producer");
        let (bytes, versions, runs) = self
            .events(frame)
            .find_map(|event| match event {
                Event::Readback {
                    region,
                    bytes,
                    versions,
                    backing,
                } if check(*region)
                    && !versions.is_empty()
                    && versions.iter().all(|version| ids.contains(version)) =>
                {
                    Some((bytes, versions, backing))
                }
                _ => None,
            })
            .expect("missing actual readback of the ordered producer");
        assert!(!bytes.is_empty() && !runs.is_empty());
        for id in versions {
            let version = self.versions[id];
            assert!(
                writer(version).is_some_and(completed),
                "{id:?} was read before completion"
            );
            assert!(
                runs.iter()
                    .any(|run| run.allocation == version.backing.allocation
                        && run.overlaps(version.backing) == Ok(true)),
                "readback changed the physical backing for {id:?}"
            );
        }
        bytes
    }
}

fn completed(op: Operation) -> bool {
    submit::global()
        .expect("queue order service")
        .phase(op.batch)
        == Ok(Phase::Completed)
}

fn value<'a>(row: &'a str, key: &str) -> Option<&'a str> {
    row.split_whitespace()
        .find_map(|word| word.strip_prefix(key)?.strip_prefix('='))
}

fn logged_dispatch<'a>(replay: &'a Replay, command: &Command) -> &'a str {
    let queue = command.packet.queue.to_string();
    let pc = format!("{:#x}", command.packet.address);
    let row = replay
        .log
        .iter()
        .find(|row| {
            row.contains("LR COMMAND DISPATCH")
                && value(row, "frame") == Some("3")
                && value(row, "q") == Some(queue.as_str())
                && value(row, "pc") == Some(pc.as_str())
        })
        .unwrap_or_else(|| {
            panic!(
                "production reader never dispatched census line {}: {command:?}",
                command.line
            )
        });
    if let Some(shader) = command.shader {
        let actual = format!("{shader:016x}");
        assert_eq!(value(row, "program"), Some(actual.as_str()), "{row}");
    }
    assert_eq!(value(row, "outcome"), Some("clean"), "{row}");
    row
}

fn by_number(inputs: &Inputs, queue: u32, number: u64) -> Packet {
    inputs
        .commands
        .iter()
        .find(|command| command.packet.queue == queue && command.number == number)
        .expect("census checkpoint")
        .packet
}

fn recorded_outputs(journal: &Journal<'_>, inputs: &Inputs) {
    for command in &inputs.commands {
        assert!(
            journal.events(FRAME).any(|event| matches!(event,
                Event::Issued { at, program } if packet(*at) == command.packet
                    && command.shader.is_none_or(|expected| expected == *program)
            )),
            "no native issue for census line {} ({:?})",
            command.line,
            command.packet
        );
        let versions = journal.output(FRAME, command.packet);
        for expected in &command.outputs {
            let exists = versions.iter().any(|version| match expected {
                Output::Image(base) => image_base(version.region) == Some(*base),
                Output::Buffer(range) => {
                    matches!(
                        version.region.resource,
                        Resource::Buffer(_) | Resource::Metadata(_)
                    ) && overlaps(version.region.bytes, *range)
                }
            });
            assert!(
                exists,
                "no real publication for {expected:?} at census line {} ({:?})",
                command.line, command.packet
            );
        }
        journal.pins(FRAME, command.packet);
    }
}

fn shadow(journal: &Journal<'_>, inputs: &Inputs, replay: &Replay) {
    let [mask, companion] = inputs.commands.as_slice() else {
        panic!("expected both title shadow dispatches")
    };
    logged_dispatch(replay, mask);
    logged_dispatch(replay, companion);
    let mask_writer = journal.output(FRAME, mask.packet);
    let companion_writer = journal.output(FRAME, companion.packet);
    for command in [mask, companion] {
        let inputs = journal
            .events(FRAME)
            .find_map(|event| match event {
                Event::ShadowInputs {
                    at,
                    program,
                    scene,
                    splits,
                    active_layers,
                } if packet(*at) == command.packet && Some(*program) == command.shader => {
                    Some((scene, splits, active_layers))
                }
                _ => None,
            })
            .expect("missing command-time shadow branch evidence");
        assert_eq!(*inputs.1, [(-10_000.0f32).to_bits(); 4]);
        assert!(
            inputs.2.is_empty(),
            "the title dispatch reached an unneeded comparison"
        );
        if command.packet == mask.packet {
            let scene = inputs
                .0
                .expect("the mask dispatch must read actual scene depth");
            let version = journal.versions[&scene];
            assert_eq!(image_base(version.region), Some(SCENE_DEPTH));
            assert_eq!(version.content, Content::Clear(ClearValue::Depth(0)));
            assert!(
                writer(version).is_some(),
                "scene depth must have a recorded producer"
            );
            assert!(
                journal
                    .pins(FRAME, mask.packet)
                    .iter()
                    .any(|v| v.id == scene)
            );
        }
    }
    let reference = title_mask_reference(&inputs.saves);
    assert_eq!(
        journal.readback(FRAME, &mask_writer, |region| image_base(region)
            == Some(MASK)),
        reference.as_slice(),
    );
    let companion = journal.readback(FRAME, &companion_writer, |region| {
        region.bytes
            == GuestRange {
                base: COMPANION,
                len: 16,
            }
    });
    assert_eq!(
        companion.len(),
        16,
        "both dispatches must produce their own outputs"
    );
    for offset in [0, 4, 8, 12] {
        let word = GuestRange {
            base: COMPANION + offset,
            len: 4,
        };
        assert!(
            companion_writer
                .iter()
                .any(|v| matches!(v.region.resource, Resource::Buffer(_)) && stored_bytes(v, word)),
            "no recorded companion store at byte {offset}"
        );
    }
}

fn active_shadow(journal: &Journal<'_>) {
    for shader in [0x47d03bf597a82414, 0x07c787a8fdccbcae] {
        let (at, layers) = journal
            .events(FRAME)
            .find_map(|event| match event {
                Event::ShadowInputs {
                    at,
                    program,
                    splits,
                    active_layers,
                    ..
                } if *program == shader => {
                    for (&bits, nominal) in splits.iter().zip([5.21f32, 20.42, 62.50, 245.27]) {
                        assert!((f32::from_bits(bits) - nominal).abs() < 0.02);
                    }
                    Some((*at, active_layers))
                }
                _ => None,
            })
            .expect("production must prove the active gameplay branch or name the missing input");
        assert!(
            !layers.is_empty(),
            "gameplay comparison must retain its reached layers"
        );
        let occurrence = packet(at);
        let pins = journal.pins(FRAME, occurrence);
        for &layer in layers {
            let depth = pins.iter().any(|version| match version.region.resource {
                Resource::Image { surface, span, .. } => {
                    surface.aspect.contains(vk::ImageAspectFlags::DEPTH)
                        && span.first <= layer
                        && layer - span.first < span.count
                        && writer(version).is_some()
                }
                _ => false,
            });
            if !depth {
                assert!(
                    journal.events(FRAME).any(|event| match event {
                        Event::Refused {
                            at: failed,
                            program,
                            region: Some(region),
                            reason,
                        } => {
                            *failed == at
                                && *program == shader
                                && (reason.contains("depth")
                                    || matches!(
                                        *reason,
                                        "image_contents_unproven" | "read_before_write"
                                    ))
                                && matches!(region.resource, Resource::Image { span, .. } if
                                span.first <= layer && layer - span.first < span.count)
                        }
                        _ => false,
                    }),
                    "no real producer or named refusal for gameplay comparison layer {layer}"
                );
                assert!(journal.output(FRAME, occurrence).is_empty());
            }
        }
    }
}

fn lighting(journal: &Journal<'_>, inputs: &Inputs) {
    recorded_outputs(journal, inputs);
    let gfx = |n| by_number(inputs, crate::gpu::GFX, n);
    let fog = |n| by_number(inputs, 64, n);
    let ambient = by_number(inputs, 56, 2);
    let distinct_ambient: BTreeSet<_> = journal
        .output(FRAME, ambient)
        .iter()
        .filter_map(|v| image_base(v.region))
        .collect();
    assert_eq!(
        distinct_ambient,
        BTreeSet::from([0x10e0fc0000, 0x10e1830000])
    );
    journal.edge(FRAME, gfx(57), ambient, 0x10e0fc0000);
    journal.edge(FRAME, ambient, gfx(63), 0x10e0fc0000);
    journal.edge(FRAME, ambient, gfx(97), 0x10e1830000);
    journal.edge(FRAME, by_number(inputs, 48, 1), gfx(63), MASK);
    journal.edge(FRAME, fog(6), fog(7), 0x100ec7ff00);
    journal.edge(FRAME, fog(7), fog(8), 0x10d9020000);
    journal.edge(FRAME, fog(8), fog(9), 0x10d67a0000);
    journal.edge(FRAME, fog(9), fog(10), 0x10f5f60000);
    journal.edge(FRAME, fog(10), gfx(117), 0x10faa60000);
    journal.edge(FRAME, gfx(116), gfx(117), 0x10e3900000);
    for (consumer, base, levels) in [(106, 0x10e9120000, 4), (115, 0x10e1fb0000, 6)] {
        let spans: Vec<_> = journal
            .pins(FRAME, gfx(consumer))
            .iter()
            .filter_map(|v| match v.region.resource {
                Resource::Image { span, .. } if span.base == base => Some(span),
                _ => None,
            })
            .collect();
        for level in 0..levels {
            assert!(
                spans.iter().any(|span| span.has_level(level)),
                "missing consumed mip {level} at {base:#x}"
            );
        }
    }
    let indirect: Vec<_> = journal
        .events(FRAME)
        .filter_map(|event| match event {
            Event::Indirect(record)
                if inputs
                    .commands
                    .iter()
                    .any(|c| c.packet == packet(record.consumer.at)) =>
            {
                Some(record)
            }
            _ => None,
        })
        .collect();
    assert!(
        !indirect.is_empty(),
        "no production indirect invocation was ordered"
    );
    for record in indirect {
        assert_eq!(record.launch.len, 12);
        assert!(contains(record.record, record.launch));
        assert!(!record.pieces.is_empty());
        for &(range, version) in record.pieces.iter() {
            assert!(contains(journal.versions[&version].region.bytes, range));
            for read in record
                .shader_reads
                .iter()
                .filter(|&&read| overlaps(read, range))
            {
                assert!(journal.events(FRAME).any(|event| matches!(event,
                    Event::Pinned { reader, usage, region, version: pinned, .. }
                        if *reader == record.consumer && *usage != Use::Indirect
                            && *pinned == version && overlaps(region.bytes, *read))));
            }
        }
    }
    let hdr = journal.output(FRAME, gfx(117));
    assert!(
        journal
            .pins(FRAME, gfx(117))
            .iter()
            .any(|v| image_base(v.region) == Some(HDR))
    );
    let hdr = journal.readback(FRAME, &hdr, |region| image_base(region) == Some(HDR));
    assert_eq!(hdr.len(), 3840 * 2160 * 8);
}

fn lifetime(journal: &Journal<'_>, inputs: &Inputs) {
    let recorded = inputs.lifetime.as_ref().expect("recorded draw lifetime");
    let order = submit::global().expect("queue order service");
    lifetime_steps(
        journal,
        recorded,
        GuestRange {
            base: 0x10ea768000,
            len: 0x14000,
        },
        0x10e0fc0000,
        &*order,
    );
}

fn lifetime_steps(
    journal: &Journal<'_>,
    recorded: &LifetimePackets,
    metadata: GuestRange,
    target: u64,
    order: &dyn QueueOrder,
) {
    let hdr = vk::Format::R16G16B16A16_SFLOAT;
    let rgba = vk::Format::R8G8B8A8_UNORM;
    let ordered = |writer: Operation, op: Operation, usage| {
        let game_position = |op: Operation| (op.at.submit, op.at.seq, op.ordinal);
        (writer.at.queue != op.at.queue || game_position(writer) < game_position(op))
            && order.dependency(writer, Access::Gpu { op, usage }) == Ok(Dependency::Ready)
    };
    let pins = || {
        journal.events(FRAME).filter_map(|event| match event {
            Event::Pinned {
                reader,
                usage,
                region,
                version,
                backing,
            } => Some((*reader, *usage, *region, *version, *backing)),
            _ => None,
        })
    };
    let older: Vec<_> = journal.output(FRAME, recorded.ambient)
        .into_iter()
        .filter(|v| matches!(v.region.resource, Resource::Image { surface, .. } if surface.format == rgba))
        .collect();
    let old_bases: BTreeSet<_> = older.iter().filter_map(|v| image_base(v.region)).collect();
    assert_eq!(
        old_bases.len(),
        2,
        "ambient dispatch did not publish both RGBA8 outputs"
    );
    let mut fill: Vec<_> = journal
        .output(FRAME, recorded.fill)
        .into_iter()
        .filter(|v| {
            matches!(v.region.resource, Resource::Metadata(_))
                && v.content == Content::Clear(ClearValue::Fill(0))
                && stored_bytes(v, v.region.bytes)
        })
        .collect();
    fill.sort_by_key(|v| v.region.bytes.base);
    let fill_op = fill
        .first()
        .and_then(|v| writer(v))
        .expect("missing original metadata fill");
    for v in &older {
        assert!(
            pins().any(|(reader, usage, region, id, backing)| {
                if id == v.id
                    && reader.at.queue == crate::gpu::GFX
                    && ordered(writer(v).unwrap(), reader, usage)
                    && ordered(reader, fill_op, Use::Write)
                {
                    journal.pinned_version(id, region, backing);
                    true
                } else {
                    false
                }
            }),
            "ambient output did not reach an ordered graphics-queue lighting reader"
        );
    }
    let mut end = metadata.base;
    for v in &fill {
        assert_eq!(
            writer(v),
            Some(fill_op),
            "metadata fill mixed command occurrences"
        );
        assert_eq!(
            v.region.bytes.base, end,
            "metadata fill has a gap or overlap"
        );
        end = checked_end(v.region.bytes).unwrap();
    }
    assert_eq!(
        end,
        checked_end(metadata).unwrap(),
        "metadata fill did not cover the entire range"
    );

    let clear: Vec<_> = pins()
        .filter(|(reader, _, _, _, _)| packet(reader.at) == recorded.draw)
        .filter_map(|(reader, usage, region, id, backing)| {
            let version = journal.pinned_version(id, region, backing);
            (image_base(version.region) == Some(target)
                && version.content
                    == Content::Clear(ClearValue::Color {
                        format: hdr,
                        words: [0; 4],
                    }))
            .then_some((reader, usage, version))
        })
        .collect();
    let &(draw_reader, _, clear_version) =
        clear.first().expect("missing typed RGBA16F initialization");
    let clear_op = writer(clear_version).expect("typed clear must be recorded");
    let fill_ids: BTreeSet<_> = fill.iter().map(|v| v.id).collect();
    assert!(
        journal.events(FRAME).any(|event| matches!(event,
            Event::LifetimeClear { operation, metadata } if *operation == clear_op
                && metadata.iter().copied().collect::<BTreeSet<_>>() == fill_ids
        )),
        "the typed clear did not consume the complete recorded fill"
    );
    assert!(
        ordered(fill_op, clear_op, Use::TransferDst),
        "typed clear was not ordered after the fill"
    );
    for (reader, usage, version) in clear {
        let Resource::Image { id, surface, .. } = version.region.resource else {
            unreachable!()
        };
        assert_eq!(surface.format, hdr);
        assert!(older.iter().all(|old| !matches!(old.region.resource, Resource::Image { id: old_id, .. } if old_id == id)),
            "typed clear reused the ambient image lifetime");
        assert_eq!(writer(version), Some(clear_op), "more than one typed clear");
        assert_eq!(
            reader.at, draw_reader.at,
            "different draw occurrence read the typed clear"
        );
        assert!(
            ordered(clear_op, reader, usage),
            "draw did not pin the ordered typed clear"
        );
    }
    assert!(
        journal.events(FRAME).any(|event| matches!(event,
        Event::Issued { at, .. } if *at == draw_reader.at)),
        "recorded draw did not issue"
    );
    let exports = journal.output(FRAME, recorded.draw);
    let mut attachment = None;
    for format in [hdr, rgba] {
        let versions: BTreeMap<_, _> = exports
            .iter()
            .filter_map(|&v| {
                let Resource::Image { id, surface, .. } = v.region.resource else {
                    return None;
                };
                let op = writer(v).unwrap();
                if op.at != draw_reader.at || surface.format != format {
                    return None;
                }
                Some((v.id, (id, op)))
            })
            .collect();
        let &(image, _) = versions
            .values()
            .next()
            .unwrap_or_else(|| panic!("missing independent {format:?} export"));
        assert!(
            versions.values().all(|&(id, _)| id == image),
            "ambiguous {format:?} export"
        );
        assert_ne!(
            attachment.replace(image),
            Some(image),
            "both exports used the same image lifetime"
        );
        let readers: BTreeSet<_> = pins()
            .filter_map(|(reader, usage, region, id, backing)| {
                let &(_, producer) = versions.get(&id)?;
                if reader.at == producer.at || !ordered(producer, reader, usage) {
                    return None;
                }
                journal.pinned_version(id, region, backing);
                Some(reader.at)
            })
            .collect();
        assert!(
            readers.len() >= 2,
            "the {format:?} export did not reach both later readers"
        );
    }
}

fn post(journal: &Journal<'_>, inputs: &Inputs) {
    recorded_outputs(journal, inputs);
    let gfx = |n| by_number(inputs, crate::gpu::GFX, n);
    let first = journal.output(FRAME, gfx(119));
    assert!(
        first
            .iter()
            .any(|v| matches!(v.region.resource, Resource::Buffer(_)))
    );
    let reduction = journal.pins(FRAME, gfx(137));
    for number in 120..=131 {
        let destination = if number % 2 == 0 {
            0x1008ca5480
        } else {
            0x1008cb5480
        };
        let versions = journal.output(FRAME, gfx(number));
        assert!(versions.iter().any(|v| v.region.bytes.base == destination));
        let earlier = if number <= 121 { 119 } else { number - 2 };
        let earlier_ids: BTreeSet<_> = journal
            .output(FRAME, gfx(earlier))
            .iter()
            .filter(|v| v.region.bytes.base == destination)
            .map(|v| v.id)
            .collect();
        for load in journal.pins(FRAME, gfx(number)).into_iter().filter(|v| {
            matches!(v.region.resource, Resource::Buffer(_))
                && versions
                    .iter()
                    .any(|out| overlaps(v.region.bytes, out.region.bytes))
        }) {
            assert!(
                earlier_ids.contains(&load.id)
                    || earlier == 119 && first.iter().any(|piece| piece.id == load.id),
                "reduction #{number} loaded stale bytes at {destination:#x}"
            );
        }
    }
    for base in [0x1008ca5480, 0x1008cb5480] {
        let latest: BTreeSet<_> = (132..=136)
            .flat_map(|number| journal.output(FRAME, gfx(number)))
            .filter(|v| v.region.bytes.base == base)
            .map(|v| v.id)
            .collect();
        assert!(
            reduction.iter().any(|v| latest.contains(&v.id)),
            "final reduction did not use the updated bytes at {base:#x}"
        );
    }
    let bloom: Vec<_> = inputs
        .commands
        .iter()
        .filter(|c| (944..=1147).contains(&c.line))
        .collect();
    let mut by_base = BTreeMap::new();
    let mut additive = 0;
    for command in bloom {
        let mut written = BTreeMap::<u64, BTreeSet<VersionId>>::new();
        for version in journal.output(FRAME, command.packet) {
            if let Some(base) = image_base(version.region) {
                written.entry(base).or_default().insert(version.id);
            }
        }
        for (base, ids) in written {
            if let Some(prior) = by_base.insert(base, ids) {
                assert!(
                    journal
                        .pins(FRAME, command.packet)
                        .iter()
                        .any(|v| prior.contains(&v.id)),
                    "ascending bloom discarded its descending destination at {base:#x}"
                );
                additive += 1;
            }
        }
    }
    assert!(additive > 0, "no additive bloom destination was proved");
    let history = journal.output(FRAME, gfx(142));
    for base in [0x10f2880000, 0x10d9350000] {
        assert!(
            history.iter().any(|v| image_base(v.region) == Some(base)),
            "missing RG8 history sibling"
        );
    }
    for (reader, base) in [
        (143, 0x10d9350000),
        (145, 0x10f2880000),
        (148, 0x10f2880000),
    ] {
        journal.edge(FRAME, gfx(142), gfx(reader), base);
    }
    for number in 145..=149 {
        assert!(
            !journal.output(FRAME, gfx(number)).is_empty(),
            "postprocessing draw #{number} never published"
        );
    }
}

fn three_pictures(journal: &Journal<'_>, inputs: &Inputs, replay: &Replay) {
    assert_eq!(replay.pictures.len(), 3);
    let mut history = BTreeSet::new();
    let mut seen_ids = BTreeSet::new();
    let mut seen_sources = BTreeSet::new();
    for (frame, actual) in replay.pictures.iter().enumerate() {
        let display = inputs.save.meta.display[frame].as_ref().unwrap();
        assert_eq!(actual.address, display.address);
        let id = actual
            .ticket
            .validation_copy()
            .expect("ticket has no production copy ID");
        let (op, source) = journal
            .events(frame)
            .find_map(|event| match event {
                Event::Display {
                    copy,
                    ordinal,
                    address,
                    operation,
                    source,
                } if *copy == id && *ordinal == actual.ordinal && *address == display.address => {
                    Some((*operation, source))
                }
                _ => None,
            })
            .expect("display copy did not retain its exact source version");
        assert!(completed(op));
        assert!(!source.is_empty());
        for version in source {
            let source = journal.versions[version];
            assert_eq!(image_base(source.region), Some(display.address));
            assert!(journal.events(frame).any(|event| matches!(event,
                Event::Published(v) if v.id == source.id)));
            assert!(
                seen_sources.insert(source.id),
                "display inherited an earlier picture's write"
            );
        }
        let ordinal = actual.ordinal.to_string();
        let associated = replay
            .log
            .iter()
            .find(|row| {
                row.contains("RPERF COPY ")
                    && value(row, "stage") == Some("associated")
                    && value(row, "flip") == Some(ordinal.as_str())
            })
            .expect("copy was never associated with its recorded flip");
        let copy = value(associated, "id").unwrap();
        assert!(seen_ids.insert(copy));
        let recording = op.recording.to_string();
        let batch = op.batch.value.to_string();
        let timeline = match op.batch.timeline {
            Timeline::Queue(slot) => format!("queue/{slot}"),
            Timeline::GraphicsSide(slot) => format!("graphics/{slot}"),
            Timeline::SparseBind => panic!("copy reported on a sparse bind timeline"),
        };
        let progress = |stage| {
            replay
                .log
                .iter()
                .position(|row| {
                    row.contains("RPERF COPY ")
                        && value(row, "stage") == Some(stage)
                        && value(row, "id") == Some(copy)
                        && value(row, "recording") == Some(recording.as_str())
                        && value(row, "batch") == Some(batch.as_str())
                        && value(row, "timeline") == Some(timeline.as_str())
                })
                .expect("copy batch progress")
        };
        assert!(progress("submitted") < progress("completed"));
        let windows: Vec<_> = replay
            .log
            .iter()
            .filter(|row| {
                row.contains("RPERF WINDOW ") && value(row, "flip") == Some(ordinal.as_str())
            })
            .collect();
        assert!(windows.iter().all(|row| value(row, "kind") == Some("fresh")
            && value(row, "copy") == Some(copy)
            && value(row, "stage") != Some("failed")));
        assert_eq!(
            windows
                .iter()
                .filter(|row| value(row, "stage") == Some("presented"))
                .count(),
            1
        );
        let reference =
            replay_cli::decode_png(&fs::read(inputs.save.picture_path(frame)).unwrap()).unwrap();
        assert_eq!(
            (actual.pixels.width, actual.pixels.height),
            (reference.width, reference.height)
        );
        let differences = actual
            .pixels
            .rgba
            .iter()
            .zip(&reference.rgba)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(actual.pixels.rgba.len(), reference.rgba.len());
        assert_eq!(
            differences, 0,
            "saved flip {} has {differences} differing channel bytes",
            inputs.save.meta.flip[frame]
        );
        if inputs.case == Case::Pictures {
            history = temporal_history(journal, frame, &history);
        }
    }
}

const TEMPORAL_PROGRAM: u64 = 0x22c1675d4824cf80;

fn temporal_history(
    journal: &Journal<'_>,
    frame: usize,
    previous: &BTreeSet<VersionId>,
) -> BTreeSet<VersionId> {
    let at = journal
        .events(frame)
        .find_map(|event| match event {
            Event::Issued {
                at,
                program: TEMPORAL_PROGRAM,
            } => Some(*at),
            _ => None,
        })
        .expect("recorded temporal compute with outputs 6 and 7");
    let pins = journal.pins(frame, packet(at));
    if !previous.is_empty() {
        assert!(
            pins.iter().any(|v| previous.contains(&v.id)),
            "temporal dispatch lost previous frame's history"
        );
    }
    let mut bases = BTreeSet::new();
    let history = journal
        .output(frame, packet(at))
        .into_iter()
        .filter_map(|v| match v.region.resource {
            Resource::Image { surface, span, .. } if surface.format == vk::Format::R8G8_UNORM => {
                bases.insert(span.base);
                Some(v.id)
            }
            _ => None,
        })
        .collect();
    assert_eq!(bases.len(), 2, "temporal command omitted an RG8 output");
    history
}

pub(super) fn opening_refusal(perf: &Path) {
    let live = fs::read_to_string(perf.join(LIVE_LOG)).expect("recorded opening refusal log");
    for (display, command, reason) in [
        (
            "display=0x1019f00000",
            "#3965",
            "source=present_not_written",
        ),
        ("display=0x1017f00000", "#5540", "source=read_before_write"),
    ] {
        assert!(
            live.lines().any(|row| row.contains("present_probe ")
                && row.contains(display)
                && row.contains(command)
                && row.contains(reason)),
            "archived opening lost the named display refusal for {command}"
        );
    }
}

fn opening(journal: &Journal<'_>, inputs: &Inputs, replay: &Replay) {
    three_pictures(journal, inputs, replay);
    let chains: [&[u64]; 3] = [
        &[2064, 2073, 2078, 2088, 2120, 2250],
        &[3381, 3511, 3760, 3768, 3810, 3820, 3834, 3965],
        &[5335, 5343, 5384, 5394, 5409, 5540],
    ];
    for (frame, (chain, address)) in chains
        .into_iter()
        .zip([0x1017f00000, 0x1019f00000, 0x1017f00000])
        .enumerate()
    {
        assert_eq!(replay.pictures[frame].address, address);
        let mut last = BTreeSet::new();
        for &number in chain {
            let versions: BTreeSet<_> = journal
                .events(frame)
                .filter_map(|event| match event {
                    Event::Published(v)
                        if writer(v).is_some_and(|op| {
                            op.at.queue == crate::gpu::GFX && op.at.seq == number
                        }) =>
                    {
                        Some(v.id)
                    }
                    _ => None,
                })
                .collect();
            assert!(
                !versions.is_empty(),
                "opening producer #{number} published no output"
            );
            last = versions;
        }
        assert!(journal.events(frame).any(|event| matches!(event,
            Event::Display { address: base, source, .. } if *base == address
                && !source.is_empty() && source.iter().all(|id| last.contains(id)))));
    }
    let previous = temporal_history(journal, 1, &BTreeSet::new());
    temporal_history(journal, 2, &previous);
    for (seq, base, requires_load) in [(3785, 0x10cb4f0000, true), (3794, 0x10cc3f0000, false)] {
        let (at, full, prior) = journal
            .events(1)
            .find_map(|event| match event {
                Event::Attachment {
                    at,
                    target,
                    may_discard,
                    full_overwrite,
                    prior,
                } if at.queue == crate::gpu::GFX
                    && at.seq == seq
                    && image_base(*target) == Some(base) =>
                {
                    if requires_load {
                        assert!(
                            *may_discard && !*full_overwrite,
                            "draw #{seq} discarded fragments"
                        );
                    }
                    Some((*at, *full_overwrite, prior))
                }
                _ => None,
            })
            .expect("missing live overlap attachment decision");
        let writes = journal.output(1, packet(at));
        assert!(writes.iter().any(|v| image_base(v.region) == Some(base)));
        if requires_load || !full {
            assert!(
                !prior.is_empty(),
                "draw #{seq} had uncovered texels and no proven load"
            );
            let pins = journal.pins(1, packet(at));
            assert!(prior.iter().all(|id| pins.iter().any(|v| v.id == *id)));
        }
    }
}

fn cpu(journal: &Journal<'_>, inputs: &Inputs, replay: &Replay) {
    let [command] = inputs.commands.as_slice() else {
        panic!("expected the saved CPU-output dispatch")
    };
    assert_eq!(command.shader, Some(CPU_PROGRAM));
    let live =
        fs::read_to_string(inputs.perf.join(LIVE_LOG)).expect("live flip 429 CPU refusal evidence");
    assert!(
        live.lines()
            .any(|row| row.contains("STOP cpu_read_of_unrun_output")
                && row.contains("range 0x10209ae000+0x4")
                && row.contains("writer q80 #59408")
                && row.contains("flip 429"))
    );
    assert!(live.lines().any(|row| row.contains("cpu_word_stop ")
        && row.contains("physical_alias=unresolved")
        && row.contains("store_word=0x11de5013f0")));
    assert_eq!(
        Wait::UnknownWriter {
            rseq: 292180,
            slot: 7
        }
        .stop_name(),
        Some("cpu_read_of_unrun_output")
    );

    if cpu_word(
        journal,
        command.packet,
        replay.cpu_word.expect("CPU hook did not run"),
        completed,
    ) {
        logged_dispatch(replay, command);
    }
}

fn word_backing(backing: Backing, word: GuestRange) -> Option<(u64, Storage)> {
    let part = backing.clip(word).ok()?;
    let lifetime = match part.storage {
        Storage::Direct(run) => run.backing.lifetime,
        Storage::Owned { lifetime, .. } => lifetime,
    };
    (part.allocation != 0 && lifetime != 0).then_some((part.allocation, part.storage))
}

fn cpu_word(
    journal: &Journal<'_>,
    command: Packet,
    (verdict, observed): (Wait, Option<[u8; 4]>),
    completed: impl Fn(Operation) -> bool,
) -> bool {
    let word = GuestRange {
        len: 4,
        ..CPU_OUTPUT
    };
    let mut stores = BTreeMap::new();
    for v in journal.output(FRAME, command) {
        if !matches!(v.region.resource, Resource::Buffer(_))
            || !stored_bytes(v, word)
            || !matches!(
                v.content,
                Content::Plain | Content::Clear(ClearValue::Fill(_))
            )
        {
            continue;
        }
        let Producer::Gpu { write, .. } = &v.producer else {
            continue;
        };
        let declaration = write.declaration();
        let Some(identity) = word_backing(v.backing, word) else {
            continue;
        };
        if declaration.output == 0
            && word_backing(write.backing(), word) == Some(identity)
            && journal.events(FRAME).any(|event| {
                matches!(event,
                    Event::BufferBinding { at, program: CPU_PROGRAM, output: 0, bytes, backing }
                        if *at == declaration.op.at && *bytes == CPU_OUTPUT
                            && backing.iter().any(|&run| word_backing(run, word) == Some(identity))
                )
            })
            && completed(declaration.op)
        {
            stores.insert(v.id, identity);
        }
    }
    if stores.is_empty() {
        assert_eq!(
            verdict.stop_name(),
            Some("cpu_read_of_unrun_output"),
            "saved read got through without a proven store to the first word"
        );
        assert!(observed.is_none());
        assert!(journal.events(FRAME).any(|event| matches!(event,
            Event::Refused { at, program: CPU_PROGRAM, reason, .. } if packet(*at) == command
                && (reason.contains("store") || reason.contains("producer") || reason.contains("backing")
                    || reason.contains("output") || reason.contains("image"))
        )), "no exact store or named missing writer proof for saved gfx #827");
        return false;
    }
    assert_eq!(verdict, Wait::Done);
    let actual = journal
        .events(FRAME)
        .find_map(|event| match event {
            // The naturally aligned word fits in one physical piece. A larger
            // read, another writer, or only overlapping storage proves no bytes.
            Event::Readback {
                region,
                bytes,
                versions,
                backing,
            } if region.bytes == word => {
                let ([id], [run]) = (versions.as_slice(), backing.as_slice()) else {
                    return None;
                };
                (stores
                    .get(id)
                    .is_some_and(|&identity| word_backing(*run, word) == Some(identity)))
                .then_some(bytes)
            }
            _ => None,
        })
        .expect("missing first-word readback from the completed store's backing");
    assert_eq!(
        actual.as_slice(),
        observed.expect("completed CPU word").as_slice()
    );
    true
}

pub(super) fn check(inputs: &Inputs, replay: &Replay) {
    let journal = Journal::new(replay);
    match inputs.case {
        Case::Shadow => shadow(&journal, inputs, replay),
        Case::ShadowOneOne | Case::ShadowFourTwo => active_shadow(&journal),
        Case::Lighting => lighting(&journal, inputs),
        Case::Lifetime => lifetime(&journal, inputs),
        Case::Post => post(&journal, inputs),
        Case::Pictures => three_pictures(&journal, inputs, replay),
        Case::Opening => opening(&journal, inputs, replay),
        Case::Cpu => cpu(&journal, inputs, replay),
    }
}

#[cfg(test)]
mod unit_l {
    use super::*;
    use ash::vk::Handle;
    use std::sync::Arc;

    use crate::gpu::native_frame::{
        issue::seam::{BufRef, RangeMark, Span, Surface},
        resource::{Batch, ImageId, RecordedWrite, Store, WriteDeclaration},
    };

    fn replay(events: Vec<Event>) -> Replay {
        Replay {
            observations: events
                .into_iter()
                .map(|event| Observation {
                    frame: FRAME,
                    event,
                })
                .collect(),
            log: Vec::new(),
            pictures: Vec::new(),
            cpu_word: None,
        }
    }

    fn operation(batch: Batch, seq: u64) -> Operation {
        Operation {
            at: At {
                queue: crate::gpu::GFX,
                submit: 1,
                packet: 0x1000 + seq * 4,
                seq,
            },
            batch,
            recording: 1,
            ordinal: 0,
        }
    }

    fn backing(bytes: GuestRange) -> Backing {
        Backing {
            allocation: 1,
            storage: Storage::Owned {
                bytes,
                offset: 0,
                lifetime: 1,
            },
            mark: RangeMark {
                touched: 0,
                image: 0,
                cp: 0,
                map: 1,
                copies: 0,
            },
            watch: 1,
        }
    }

    fn buffer(bytes: GuestRange, metadata: bool) -> Region {
        let buffer = BufRef {
            buffer: vk::Buffer::from_raw(1),
            offset: 0,
            len: bytes.len,
        };
        let resource = if metadata {
            Resource::Metadata(buffer)
        } else {
            Resource::Buffer(buffer)
        };
        Region {
            resource,
            bytes,
            rect: None,
            z: None,
            samples: None,
        }
    }

    fn version(
        id: u64,
        op: Operation,
        backing: Backing,
        region: Region,
        content: Content,
    ) -> ResourceVersion {
        let store = Store {
            region,
            content,
            overwrite: Coverage::Whole,
            origin: None,
        };
        let declaration = WriteDeclaration {
            op,
            output: 0,
            usage: Use::Write,
            reach: region,
            load: Coverage::None,
            overwrite: Coverage::Whole,
        };
        ResourceVersion {
            id: VersionId(id),
            region,
            backing,
            producer: Producer::Gpu {
                write: Arc::new(RecordedWrite::fixture(declaration, backing, store)),
                phase: Phase::Recorded,
            },
            content,
            origin: None,
        }
    }

    fn binding(at: At, run: Backing) -> Event {
        Event::BufferBinding {
            at,
            program: CPU_PROGRAM,
            output: 0,
            bytes: CPU_OUTPUT,
            backing: vec![run],
        }
    }

    fn cpu_op() -> Operation {
        operation(
            Batch {
                timeline: Timeline::Queue(0),
                value: 1,
            },
            1,
        )
    }

    const WORD: GuestRange = GuestRange {
        len: 4,
        ..CPU_OUTPUT
    };
    const VALUE: [u8; 4] = [1, 2, 3, 4];

    fn first_word_readback(run: Backing) -> Event {
        Event::Readback {
            region: Region {
                resource: Resource::Host,
                ..buffer(WORD, false)
            },
            bytes: VALUE.to_vec(),
            versions: vec![VersionId(1)],
            backing: vec![run],
        }
    }

    #[test]
    fn cpu_accepts_a_completed_first_word_on_owned_or_direct_storage() {
        let op = cpu_op();
        let owned = backing(CPU_OUTPUT);
        let direct = Backing {
            storage: Storage::Direct(crate::mem::BackingRun {
                guest: CPU_OUTPUT.base,
                backing: crate::mem::DirectBacking {
                    physical: 0x2000,
                    len: CPU_OUTPUT.len,
                    lifetime: 1,
                    exposure: 1,
                },
                writer_protected: true,
            }),
            ..owned
        };
        for run in [owned, direct] {
            let piece = run.clip(WORD).unwrap();
            let replay = replay(vec![
                binding(op.at, run),
                Event::Published(version(1, op, piece, buffer(WORD, false), Content::Plain)),
                first_word_readback(piece),
            ]);
            assert!(cpu_word(
                &Journal::new(&replay),
                packet(op.at),
                (Wait::Done, Some(VALUE)),
                |seen| seen == op
            ));
        }
    }

    #[test]
    fn cpu_retains_the_refusal_without_an_exact_completed_store_on_the_binding() {
        let op = cpu_op();
        let run = backing(CPU_OUTPUT);
        let refused = Wait::UnknownWriter { rseq: 1, slot: 0 };
        let cases = [
            (
                GuestRange {
                    base: WORD.base + 4,
                    ..WORD
                },
                run,
                true,
            ),
            (GuestRange { len: 3, ..WORD }, run, true),
            (WORD, run, false),
            (
                WORD,
                Backing {
                    allocation: 2,
                    ..run
                },
                true,
            ),
            (
                WORD,
                Backing {
                    storage: Storage::Owned {
                        bytes: CPU_OUTPUT,
                        offset: 0,
                        lifetime: 2,
                    },
                    ..run
                },
                true,
            ),
            (
                WORD,
                Backing {
                    storage: Storage::Owned {
                        bytes: CPU_OUTPUT,
                        offset: 2,
                        lifetime: 1,
                    },
                    ..run
                },
                true,
            ),
        ];
        for (bytes, store, completed) in cases {
            let replay = replay(vec![
                binding(op.at, run),
                Event::Published(version(
                    1,
                    op,
                    store.clip(bytes).unwrap(),
                    buffer(bytes, false),
                    Content::Plain,
                )),
                Event::Refused {
                    at: op.at,
                    program: CPU_PROGRAM,
                    region: None,
                    reason: "missing_exact_store",
                },
            ]);
            assert!(!cpu_word(
                &Journal::new(&replay),
                packet(op.at),
                (refused, None),
                |_| completed
            ));
        }
        let replay = replay(vec![Event::Refused {
            at: op.at,
            program: CPU_PROGRAM,
            region: None,
            reason: "resource_missing_backing",
        }]);
        assert!(!cpu_word(
            &Journal::new(&replay),
            packet(op.at),
            (refused, None),
            |_| true
        ));
    }

    #[test]
    #[should_panic(expected = "missing first-word readback from the completed store's backing")]
    fn cpu_rejects_readback_from_an_overlapping_storage_offset() {
        let op = cpu_op();
        let run = backing(CPU_OUTPUT);
        let piece = run.clip(WORD).unwrap();
        let replay = replay(vec![
            binding(op.at, run),
            Event::Published(version(1, op, piece, buffer(WORD, false), Content::Plain)),
            first_word_readback(Backing {
                storage: Storage::Owned {
                    bytes: WORD,
                    offset: 1,
                    lifetime: 1,
                },
                ..piece
            }),
        ]);
        cpu_word(
            &Journal::new(&replay),
            packet(op.at),
            (Wait::Done, Some(VALUE)),
            |_| true,
        );
    }

    fn image(base: u64, image: u64, format: vk::Format) -> Region {
        let handle = vk::Image::from_raw(image);
        let aspect = vk::ImageAspectFlags::COLOR;
        let surface = Surface {
            base,
            image: handle,
            view: vk::ImageView::from_raw(image),
            format,
            aspect,
            image_aspect: aspect,
            extent: vk::Extent3D {
                width: 2,
                height: 2,
                depth: 1,
            },
        };
        let id = ImageId {
            logical: image,
            incarnation: 1,
        };
        Region {
            resource: Resource::Image {
                id,
                surface,
                span: Span {
                    base,
                    lo: 0,
                    hi: 0,
                    first: 0,
                    count: 1,
                },
            },
            bytes: GuestRange { base, len: 32 },
            rect: None,
            z: None,
            samples: None,
        }
    }

    fn pinned(reader: Operation, v: &ResourceVersion) -> Event {
        Event::Pinned {
            reader,
            usage: Use::Read,
            region: v.region,
            version: v.id,
            backing: v.backing,
        }
    }

    fn lifetime_example(change: impl FnOnce(&mut Vec<Event>)) {
        let (order, slot, value) = submit::resource_fixture_order();
        let op = |seq| {
            operation(
                Batch {
                    timeline: Timeline::Queue(slot),
                    value,
                },
                seq,
            )
        };
        let recorded = LifetimePackets {
            ambient: packet(op(1).at),
            fill: packet(op(3).at),
            draw: packet(op(5).at),
        };
        let rgba = vk::Format::R8G8B8A8_UNORM;
        let hdr = vk::Format::R16G16B16A16_SFLOAT;
        let target = 0x5000;
        let metadata = GuestRange {
            base: 0x9000,
            len: 16,
        };
        let publish = |id, seq, region: Region, content| {
            version(id, op(seq), backing(region.bytes), region, content)
        };
        let ambient_a = publish(1, 1, image(target, 1, rgba), Content::Native);
        let ambient_b = publish(2, 1, image(0x5020, 2, rgba), Content::Native);
        let fill = |id, base| {
            publish(
                id,
                3,
                buffer(GuestRange { base, len: 8 }, true),
                Content::Clear(ClearValue::Fill(0)),
            )
        };
        let clear = publish(
            5,
            4,
            image(target, 3, hdr),
            Content::Clear(ClearValue::Color {
                format: hdr,
                words: [0; 4],
            }),
        );
        let hdr = publish(6, 5, image(0x6000, 4, hdr), Content::Native);
        let rgba = publish(7, 5, image(0x7000, 5, rgba), Content::Native);
        let mut events = vec![
            Event::Published(ambient_a.clone()),
            Event::Published(ambient_b.clone()),
            pinned(op(2), &ambient_a),
            pinned(op(2), &ambient_b),
            Event::Published(fill(3, metadata.base)),
            Event::Published(fill(4, metadata.base + 8)),
            Event::LifetimeClear {
                operation: op(4),
                metadata: vec![VersionId(3), VersionId(4)],
            },
            Event::Published(clear.clone()),
            pinned(op(5), &clear),
            Event::Issued {
                at: op(5).at,
                program: 1,
            },
            Event::Published(hdr.clone()),
            Event::Published(rgba.clone()),
            pinned(op(6), &hdr),
            pinned(op(7), &hdr),
            pinned(op(8), &rgba),
            pinned(op(9), &rgba),
        ];
        change(&mut events);
        lifetime_steps(
            &Journal::new(&replay(events)),
            &recorded,
            metadata,
            target,
            &*order,
        );
    }

    #[test]
    fn lifetime_checks_the_complete_five_step_sequence() {
        lifetime_example(|_| {});
    }

    #[test]
    #[should_panic(expected = "metadata fill did not cover the entire range")]
    fn lifetime_refuses_an_incomplete_fill() {
        lifetime_example(|events| {
            events.retain(|event| {
                !matches!(event,
            Event::Published(v) if v.id == VersionId(4))
            })
        });
    }

    #[test]
    #[should_panic(expected = "missing typed RGBA16F initialization")]
    fn lifetime_requires_a_typed_clear_of_the_new_image() {
        lifetime_example(|events| {
            events.retain(|event| {
                !matches!(
                    event,
                    Event::Pinned {
                        version: VersionId(5),
                        ..
                    }
                )
            });
        });
    }

    #[test]
    #[should_panic(expected = "typed clear did not consume the complete recorded fill")]
    fn lifetime_refuses_a_clear_with_only_part_of_the_fill() {
        lifetime_example(|events| {
            for event in events {
                if let Event::LifetimeClear { metadata, .. } = event {
                    metadata.pop();
                }
            }
        });
    }

    #[test]
    #[should_panic(expected = "typed clear was not ordered after the fill")]
    fn lifetime_refuses_a_clear_before_its_fill() {
        lifetime_example(|events| {
            let earlier = |op: Operation| operation(op.batch, 2);
            for event in events {
                match event {
                    Event::LifetimeClear { operation, .. } => *operation = earlier(*operation),
                    Event::Published(v) if v.id == VersionId(5) => {
                        *v = version(
                            5,
                            earlier(writer(v).unwrap()),
                            v.backing,
                            v.region,
                            v.content,
                        );
                    }
                    _ => {}
                }
            }
        });
    }

    #[test]
    #[should_panic(expected = "recorded draw did not issue")]
    fn lifetime_requires_the_draw_issue() {
        lifetime_example(|events| events.retain(|event| !matches!(event, Event::Issued { .. })));
    }

    #[test]
    #[should_panic(expected = "missing independent R8G8B8A8_UNORM export")]
    fn lifetime_requires_a_separate_rgba8_export() {
        lifetime_example(|events| {
            events.retain(|event| {
                !matches!(event,
                    Event::Published(v) if v.id == VersionId(7)
                )
            });
        });
    }

    #[test]
    #[should_panic(expected = "export did not reach both later readers")]
    fn lifetime_refuses_an_export_with_a_reader_before_the_draw() {
        lifetime_example(|events| {
            for event in events {
                if let Event::Pinned {
                    reader,
                    version: VersionId(7),
                    ..
                } = event
                {
                    *reader = operation(reader.batch, 2);
                    break;
                }
            }
        });
    }
}
