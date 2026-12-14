use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::gpu::native_frame::{
    compute::GuestRange,
    file_host::Save,
    savefmt::fnv1a64,
    trace::{
        HEADER_BYTES, KIND_INDIRECT_BUFFER, KIND_SUBMISSION_BUFFER, KIND_SUBMISSION_START, Record,
    },
};

use super::commands::{Buffer, Queues, Root, Submission};

#[path = "initial.rs"]
pub(super) mod initial;

/// The trace writes each root after its indirect buffers, even when records on
/// different queues interleave. A START belongs only to the queue that wrote it.
pub(super) fn command_occurrences(records: Vec<Record>) -> Result<Queues, String> {
    let mut queues = Queues::new();
    let mut open: BTreeMap<u32, (Submission, Vec<Buffer>)> = BTreeMap::new();
    let mut starts = 0;
    let mut close = |queue, (submission, indirect): (Submission, Vec<Buffer>)| {
        if !indirect.is_empty() {
            return Err(format!(
                "queue {queue:#x} submission {} has indirect records without a root",
                submission.occurrence
            ));
        }
        // The player skips empty submissions. Their START still counts for
        // frame-wide occurrence and for the player's CPU version schedule.
        if !submission.roots.is_empty() {
            queues.entry(queue).or_default().push_back(submission);
        }
        Ok(())
    };
    for (record, r) in records.into_iter().enumerate() {
        match r.kind {
            KIND_SUBMISSION_START => {
                let submission = Submission {
                    occurrence: starts,
                    roots: Default::default(),
                };
                starts += 1;
                if let Some(previous) = open.insert(r.queue, (submission, Vec::new())) {
                    close(r.queue, previous)?;
                }
            }
            KIND_SUBMISSION_BUFFER | KIND_INDIRECT_BUFFER => {
                let (submission, indirect) = open.get_mut(&r.queue).ok_or_else(|| {
                    format!(
                        "queue {:#x} trace record {record} has no submission START",
                        r.queue
                    )
                })?;
                let dwords =
                    u32::try_from(r.words.len()).map_err(|_| "command length exceeds u32")?;
                if dwords == 0
                    || r.base % 4 != 0
                    || r.base.checked_add(4 * u64::from(dwords)).is_none()
                {
                    return Err(format!(
                        "invalid range for trace record {record} at {:#x}",
                        r.base
                    ));
                }
                let buffer = Buffer {
                    record,
                    addr: r.base,
                    dwords,
                    words: r.words,
                    consumed: false,
                };
                if r.kind == KIND_SUBMISSION_BUFFER {
                    submission.roots.push_back(Root {
                        direct: buffer,
                        indirect: std::mem::take(indirect),
                    });
                } else {
                    indirect.push(buffer);
                }
            }
            _ => {}
        }
    }
    for (queue, submission) in open {
        close(queue, submission)?;
    }
    Ok(queues)
}

pub(super) const FRAME: usize = 3;
pub(super) const MASK: u64 = 0x10e8130000;
pub(super) const COMPANION: u64 = 0x10209d0000;
pub(super) const SCENE_DEPTH: u64 = 0x10c7880000;
pub(super) const HDR: u64 = 0x10bf900000;
pub(super) const CPU_PROGRAM: u64 = 0x3e12b366310d57e0;
pub(super) const CPU_OUTPUT: GuestRange = GuestRange {
    base: 0x10209ae000,
    len: 0x660,
};

const TITLE_CENSUS: &str = "m1-out/lzsweep-tmp/census/title-5357289c-f3/census-3.txt";
const CPU_CENSUS: &str = "m1-out/m2-mf-census/1-1/f3/census-3.txt";
const CPU_GROUPS: &str = "m1-out/m2-mf-census/1-1/f3/census-3-groups.txt";
pub(super) const LIVE_LOG: &str =
    "coverage/rounds/livewin/astra-pm12ci-first/tour/s1-native-pm12ci-start/session/dsport.log";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Case {
    Shadow,
    ShadowOneOne,
    ShadowFourTwo,
    Lighting,
    Lifetime,
    Post,
    Pictures,
    Opening,
    Cpu,
}

impl Case {
    const ALL: [Self; 9] = [
        Self::Shadow,
        Self::ShadowOneOne,
        Self::ShadowFourTwo,
        Self::Lighting,
        Self::Lifetime,
        Self::Post,
        Self::Pictures,
        Self::Opening,
        Self::Cpu,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Shadow => "shadow",
            Self::ShadowOneOne => "shadow-1-1",
            Self::ShadowFourTwo => "shadow-4-2",
            Self::Lighting => "lighting",
            Self::Lifetime => "lifetime",
            Self::Post => "post",
            Self::Pictures => "pictures",
            Self::Opening => "opening",
            Self::Cpu => "cpu",
        }
    }

    pub fn parse(name: &str) -> Self {
        Self::ALL
            .into_iter()
            .find(|case| case.name() == name)
            .expect("joined fixture case")
    }

    fn recording(self) -> (&'static str, Option<&'static str>) {
        match self {
            // The three census windows address this exact recording. A
            // replacement must carry its own census and proof windows.
            Self::Shadow | Self::Lighting | Self::Post => ("title-5357289c", Some(TITLE_CENSUS)),
            Self::ShadowOneOne => ("1-1-v1-0e11cdec", None),
            Self::ShadowFourTwo | Self::Lifetime => ("4-2-v6-0e11cdec", None),
            Self::Pictures => ("title-0e11cdec", None),
            Self::Opening => unreachable!("opening has its own capture directory"),
            Self::Cpu => ("1-1-v1-d7f2be2e", Some(CPU_CENSUS)),
        }
    }

    pub fn last(self) -> usize {
        if self.pictures() { 2 } else { FRAME }
    }

    pub fn pictures(self) -> bool {
        matches!(self, Self::Pictures | Self::Opening)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Packet {
    pub queue: u32,
    pub address: u64,
}

#[derive(Debug)]
pub(super) struct Command {
    pub packet: Packet,
    pub number: u64,
    pub line: usize,
    pub shader: Option<u64>,
    pub outputs: Vec<Output>,
}

#[derive(Debug)]
pub(super) enum Output {
    Buffer(GuestRange),
    Image(u64),
}

pub(super) struct LifetimePackets {
    pub ambient: Packet,
    pub fill: Packet,
    pub draw: Packet,
}

pub(super) struct Inputs {
    pub case: Case,
    pub save: Arc<Save>,
    pub initial: initial::ContentsBeforeCapture,
    pub saves: PathBuf,
    pub perf: PathBuf,
    pub commands: Vec<Command>,
    pub lifetime: Option<LifetimePackets>,
}

impl Inputs {
    pub fn open(case: Case, saves: &Path) -> Self {
        let perf = saves
            .parent()
            .expect("per-run data above the capture directory");
        let (dir, census) = if case == Case::Opening {
            (PathBuf::from(
                std::env::var_os("RPERF_JOINED_OPENING").expect("opening capture directory"),
            ), None)
        } else {
            let (scene, census) = case.recording();
            (saves.join(scene), census)
        };
        let save = Arc::new(Save::open(&dir).expect("open the genuine capture"));
        assert!(save.meta.frames > case.last());
        if case == Case::Opening {
            assert!(
                save.meta.flip[0] < 2438,
                "a later title capture cannot prove the opening"
            );
        }
        let windows: &[RangeInclusive<usize>] = match case {
            Case::Shadow => &[529..=553],
            Case::Lighting => &[529..=553, 571..=694, 1191..=1220, 1233..=3276],
            Case::Post => &[944..=1147, 3282..=3400, 3414..=3534],
            Case::Cpu => &[6460..=6464],
            _ => &[],
        };
        let commands = census.map_or_else(Vec::new, |path| census_window(perf, path, windows));
        let packets = save.records(case.last()).expect("frame command trace");
        for command in &commands {
            assert!(
                packets.iter().any(|r| {
                    r.kind != KIND_SUBMISSION_START
                        && r.queue == command.packet.queue
                        && command
                            .packet
                            .address
                            .checked_sub(r.base)
                            .is_some_and(|delta| {
                                delta % 4 == 0
                                    && r.words
                                        .get((delta / 4) as usize)
                                        .is_some_and(|word| word >> 30 == 3)
                            })
                }),
                "census command from another capture: {command:?}"
            );
        }
        let lifetime = (case == Case::Lifetime).then(|| lifetime_packets(&save));
        if case == Case::Cpu {
            let [command] = commands.as_slice() else {
                panic!("the CPU census must select one command")
            };
            assert_eq!(command.number, 827);
            assert_eq!(command.shader, Some(CPU_PROGRAM));
            assert!(
                matches!(command.outputs.as_slice(), [Output::Buffer(range)] if *range == CPU_OUTPUT)
            );
            let groups = fs::read_to_string(perf.join(CPU_GROUPS)).expect("grouped CPU census");
            assert!(groups.lines().collect::<Vec<_>>().windows(2).any(|pair| {
                pair[0].contains("0x10089bb000 (3e12b366310d57e0)")
                    && pair[1].contains("V# 0x10209ae000 +0x660")
            }));
        }
        Self {
            case,
            initial: initial::ContentsBeforeCapture::new(save.clone()),
            save,
            saves: saves.to_owned(),
            perf: perf.to_owned(),
            commands,
            lifetime,
        }
    }

}

#[test]
fn n16k_keeps_the_census_with_its_recording() {
    for case in [Case::Lighting, Case::Post, Case::Shadow] {
        assert_eq!(case.recording(), ("title-5357289c", Some(TITLE_CENSUS)));
    }
    assert_eq!(Case::Cpu.recording(), ("1-1-v1-d7f2be2e", Some(CPU_CENSUS)));
    assert_eq!(Case::Pictures.recording(), ("title-0e11cdec", None));
    assert_eq!(Case::Lifetime.recording(), ("4-2-v6-0e11cdec", None));
}

fn hex(word: &str) -> u64 {
    u64::from_str_radix(word.strip_prefix("0x").unwrap_or(word), 16)
        .expect("capture hexadecimal field")
}

fn census_window(root: &Path, relative: &str, windows: &[RangeInclusive<usize>]) -> Vec<Command> {
    let text = fs::read_to_string(root.join(relative)).expect("recorded command census");
    let mut commands = Vec::new();
    let mut current: Option<Command> = None;
    for (index, row) in text.lines().enumerate() {
        let line = index + 1;
        let fields: Vec<_> = row.split_whitespace().collect();
        match fields.as_slice() {
            ["cmd", queue, number, "draw" | "dispatch", _, "at", address] => {
                commands.extend(current.take());
                if windows.iter().any(|range| range.contains(&line)) {
                    current = Some(Command {
                        packet: Packet {
                            queue: if *queue == "gfx" {
                                crate::gpu::GFX
                            } else {
                                hex(queue.strip_prefix("acb").expect("census queue")) as u32
                            },
                            address: hex(address),
                        },
                        number: number
                            .trim_start_matches('#')
                            .parse()
                            .expect("census command number"),
                        line,
                        shader: None,
                        outputs: Vec::new(),
                    });
                }
            }
            ["stage", "cs" | "ps", _, "code_hash", hash, ..] => {
                if let Some(command) = &mut current {
                    command.shader = Some(hex(hash));
                }
            }
            ["cs" | "ps", _, kind, base, rest @ ..] if rest.contains(&"written") => {
                if let Some(command) = &mut current {
                    match (*kind, rest) {
                        ("V#", ["bytes", len, ..]) => {
                            command.outputs.push(Output::Buffer(GuestRange {
                                base: hex(base),
                                len: hex(len),
                            }));
                        }
                        ("T#", _) => command.outputs.push(Output::Image(hex(base))),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    commands.extend(current);
    assert!(
        !commands.is_empty(),
        "no recorded commands in census windows {windows:?}"
    );
    commands
}

fn lifetime_packets(save: &Save) -> LifetimePackets {
    let records = save.records(FRAME).expect("4-2 frame three");
    let packet_at = |offset: usize| {
        let mut cursor = 8; // NFTRACE1 magic
        for record in &records {
            let start = cursor + HEADER_BYTES;
            cursor = start + record.words.len() * 4;
            if (start..cursor).contains(&offset) {
                assert_eq!((offset - start) % 4, 0);
                let word = record.words[(offset - start) / 4];
                return (
                    Packet {
                        queue: record.queue,
                        address: record.base + (offset - start) as u64,
                    },
                    word,
                );
            }
        }
        panic!("missing recorded 4-2 trace offset {offset:#x}");
    };
    let (ambient, ambient_header) = packet_at(0x59a00);
    let (_, metadata_word) = packet_at(0x627b0);
    let (fill, fill_header) = packet_at(0x62848);
    let (_, target_header) = packet_at(0x62f38);
    let (_, pixel_shader_header) = packet_at(0x634e8);
    let (draw, draw_header) = packet_at(0x635f8);
    assert_eq!(metadata_word, 0xea768000);
    assert_eq!(
        [
            ambient_header,
            fill_header,
            target_header,
            pixel_shader_header,
            draw_header
        ],
        [0xc0031502, 0xc0031502, 0xc0029f00, 0xc0026300, 0xc0012d00]
    );
    LifetimePackets {
        ambient,
        fill,
        draw,
    }
}

/// Read only the chosen reference from a multi-gigabyte capture.
pub(super) fn title_mask_reference(saves: &Path) -> Vec<u8> {
    let save = Save::open(&saves.join("title-0e11cdec")).expect("title comparison image");
    let meta = save.meta.gimg[FRAME]
        .as_ref()
        .expect("recorded title texels");
    let image = meta
        .recs
        .iter()
        .find(|r| {
            r.base == MASK
                && r.vkformat == 16
                && r.width == 3840
                && r.height == 2160
                && (r.levels, r.layers, r.depth) == (1, 1, 1)
        })
        .expect("captured RG8 mask");
    let file_frame = image.from.map_or(FRAME, |frame| frame as usize);
    let mut file =
        File::open(save.dir.join(format!("gimg-{file_frame}.bin"))).expect("mask byte file");
    file.seek(SeekFrom::Start(image.offset)).unwrap();
    let mut bytes = vec![0; image.bytes.try_into().unwrap()];
    file.read_exact(&mut bytes).unwrap();
    assert_eq!(fnv1a64(&bytes), image.fnv, "captured mask hash");
    assert!(bytes.iter().all(|&b| b == 0xff));
    bytes
}
