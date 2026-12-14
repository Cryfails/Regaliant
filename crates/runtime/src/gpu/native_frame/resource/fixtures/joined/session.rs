use std::collections::BTreeSet;
use std::sync::{Arc, atomic::Ordering};
use std::thread;
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::Mutex;

use crate::gpu::{self, native_frame as nf};
use nf::{
    FlipSink,
    effects::{Host, LiveHost},
    live::{self, Wait},
    livepresent::Ticket,
    lr::{
        carry::{Carry, Env, GuestMem, Written},
        count, hdrless,
        host::{ReplayHost, command_probe},
        player::{self, Engine, FrameEnd, Obs, QueueObs, SavedMem},
        regfeed,
        shot::{self, ShotOps, VkShotOps},
    },
    offscreen::DisplayLayout,
    replay_cli::{self, Picture},
    submit::{self, Spine},
};

use super::capture::{CPU_OUTPUT, Case, Inputs, command_occurrences};
use super::proof::{self, Observation};
use super::{backing, commands};

pub(super) struct Replay {
    pub log: Vec<String>,
    pub observations: Vec<Observation>,
    pub pictures: Vec<CapturedPicture>,
    pub cpu_word: Option<(Wait, Option<[u8; 4]>)>,
}

pub(super) struct CapturedPicture {
    pub ordinal: u64,
    pub address: u64,
    pub ticket: Ticket,
    pub pixels: Picture,
}

struct WindowSink {
    worker: Arc<dyn FlipSink>,
    tickets: Mutex<Vec<(u64, u64, Option<Ticket>)>>,
}

impl FlipSink for WindowSink {
    fn flip(&self, ordinal: u64, address: u64, width: u32, height: u32, format: u32) {
        self.flip_with(ordinal, address, width, height, format, None);
    }

    fn flip_with(
        &self,
        ordinal: u64,
        address: u64,
        width: u32,
        height: u32,
        format: u32,
        ticket: Option<Ticket>,
    ) {
        self.tickets.lock().push((ordinal, address, ticket.clone()));
        self.worker
            .flip_with(ordinal, address, width, height, format, ticket);
    }
}

struct LiveEngine {
    host: Arc<ReplayHost>,
    spine: Arc<Spine>,
    memory: ReplayMemory,
    commands: Option<(usize, Arc<commands::Report>)>,
}

impl LiveEngine {
    fn print_unfinished(&self, frame: usize) {
        for queue in self.observe().queues {
            if queue.done < queue.submitted {
                let wait = self.spine.blocked_wait(queue.id).map_or_else(
                    || "none".to_owned(),
                    |req| {
                        format!(
                            "addr={:#x} wide={} func={} mask={:#x} reference={:#x}",
                            req.addr, req.wide, req.func, req.mask, req.reference
                        )
                    },
                );
                println!(
                    "joined frame {frame} unfinished queue {:#x} done={} submitted={} blocked={} final wait={wait}",
                    queue.id, queue.done, queue.submitted, queue.blocked
                );
            }
        }
    }
}

struct ReplayMemory(Arc<LiveHost>);

impl GuestMem for ReplayMemory {
    fn map(&self, address: u64, bytes: u64) -> Result<(), String> {
        SavedMem.map(address, bytes)
    }

    fn write(&self, address: u64, bytes: &[u8]) -> bool {
        let generation = crate::mem::MAP_GEN.load(Ordering::Acquire);
        if !SavedMem.write(address, bytes) {
            return false;
        }
        self.0.note_cpu_write(address, bytes.len() as u64);
        crate::mem::record_cpu_port_write(address, bytes.len() as u64, Some(generation));
        true
    }
}

impl Engine for LiveEngine {
    fn version_host(&self) -> Option<&ReplayHost> {
        Some(&self.host)
    }

    fn observe(&self) -> Obs {
        let queues = gpu::QUEUES
            .lock()
            .iter()
            .map(|queue| QueueObs {
                id: queue.id,
                submitted: queue.submitted.load(Ordering::SeqCst),
                blocked: queue.cp_waiting.load(Ordering::SeqCst),
                done: queue.done.load(Ordering::SeqCst),
            })
            .collect();
        Obs {
            queues,
            slots_busy: (0..submit::MAX_QUEUES).any(|slot| self.spine.holds_work(slot)),
            flips: self.host.flips(),
        }
    }

    fn intake(&self, queue: u32, buffers: Vec<(u64, u32)>) {
        nf::intake(queue, buffers);
    }

    fn write(&self, address: u64, bytes: &[u8]) -> bool {
        self.memory.write(address, bytes)
    }

    fn pause(&self) {
        if let Some((frame, report)) = &self.commands
            && report.reader_stopped()
        {
            self.print_unfinished(*frame);
            report.check(*frame);
        }
        thread::sleep(Duration::from_micros(250));
    }
}

pub(super) fn replay(inputs: &Inputs) -> Replay {
    let save = &inputs.save;
    let pictures = inputs.case.pictures();
    if !pictures {
        replay_cli::headless_setup();
    } else {
        assert!(
            nf::present::validation::ENABLED,
            "compile with RPERF_PRESENT_VALIDATION=1"
        );
    }
    crate::log::tap_on();
    proof::begin();
    crate::mem::reserve_guest_range().expect("reserve captured guest address range");
    gpu::vk::init().expect("Vulkan device for the live reader");
    if pictures {
        assert!(
            gpu::vk::PRESENT_WAIT.load(Ordering::Relaxed),
            "recorded picture validation unavailable: selected Vulkan device does not expose enabled present ID and present wait (DS_PRESENT_STATS=1)"
        );
    }
    backing::load_first(save);
    let cpu = Arc::new(LiveHost::new());
    let host =
        Arc::new(ReplayHost::over(cpu.clone(), save.clone(), 0).expect("start captured host"));
    assert!(live::set_host(host.clone()));
    assert!(live::set_start_seeds(
        save.regs(0).unwrap().expect("recorded initial registers")
    ));
    live::ensure_built_with_history(true).expect("build the native consumers and recorder");
    player::make_forms_wait().expect("load prepared draw forms");
    let mut headerless = hdrless::Feed::new(&live::replay_keys().expect("prepared compute keys"));
    let mut registered = BTreeSet::new();
    let window = pictures.then(|| {
        gpu::vk::present::init("Recorded native frame fixture")
            .expect("open the native fixture window");
        nf::start_present();
        assert!(
            nf::present::started(),
            "the production window worker did not start"
        );
        let sink = Arc::new(WindowSink {
            worker: nf::current_sink(),
            tickets: Mutex::new(Vec::new()),
        });
        nf::set_flip_sink(sink.clone());
        sink
    });
    let mut engine = LiveEngine {
        host,
        spine: submit::global().expect("native queue spine"),
        memory: ReplayMemory(cpu),
        commands: None,
    };
    let mut carry = Carry::new(save.clone()).expect("load recorded CPU and backing changes");
    let mut written = Vec::new();
    let mut device_wrote_calls = 0;
    let mut capture = Vec::new();
    let mut log = Vec::new();
    let mut cursor = 0;
    for frame in 0..=inputs.case.last() {
        proof::frame(frame);
        let records = save.records(frame).expect("parse captured command buffers");
        let versions = save
            .cpu_versions(frame)
            .expect("read captured CPU page versions")
            .unwrap_or_default();
        let mut plan = player::feed_plan(&records, &versions).expect("original submission order");
        // The worker receives these words at its fetch. Only the submission and
        // CPU-version schedule of the legacy feed plan are used here.
        plan.words.clear();
        let commands = command_occurrences(records).expect("recorded command occurrences");
        if frame != 0 {
            written.push(Written::take(&engine.host));
            let step = carry
                .plan(frame, &written)
                .expect("plan the next recorded frame");
            let calls = engine.host.wrote_calls();
            carry
                .apply(
                    &step,
                    &Env {
                        mem: &engine.memory,
                        host: &engine.host,
                        held: &live::held_ranges(),
                        note: &count::note_holes,
                        device_wrote_calls: calls - device_wrote_calls,
                    },
                )
                .expect("carry genuine inputs and keep existing GPU versions");
            device_wrote_calls = calls;
        }
        let programs =
            hdrless::pre_pass(save, frame).expect("find the recorded shader registrations");
        regfeed::register_all(&player::new_pairs(&mut registered, &programs.pairs));
        headerless
            .feed(&programs)
            .expect("register prepared headerless programs");
        player::watch_versions(&engine.host, save, frame, &versions, &written)
            .expect("arm recorded CPU page versions");
        engine.host.set_recording(true);
        command_probe::begin(frame);
        let flips = engine.host.flips();
        let report = commands::install(commands);
        engine.commands = Some((frame, report.clone()));
        let end = player::play_frame(&engine, &plan, &versions, flips);
        engine.commands = None;
        command_probe::finish(frame);
        engine.print_unfinished(frame);
        commands::finish();
        report.check(frame);
        assert_eq!(
            end.expect("native frame execution"),
            FrameEnd::Flip,
            "frame {frame} did not finish its original queue work"
        );
        assert_eq!(
            engine.host.flips() - flips,
            1,
            "expected one recorded flip in frame {frame}"
        );
        if let Some(window) = &window {
            capture.push(read_picture(window));
        }
        let (rows, next) = crate::log::tap_read(cursor);
        log.extend(rows);
        cursor = next;
    }
    let cpu_word = (inputs.case == Case::Cpu).then(|| {
        let verdict =
            live::wait_for_writers(CPU_OUTPUT.base, 4).expect("installed live CPU read gate");
        let word = if verdict == Wait::Done && crate::mem::readable(CPU_OUTPUT.base, 4) {
            Some(engine.host.rd32(CPU_OUTPUT.base).to_le_bytes())
        } else {
            None
        };
        (verdict, word)
    });
    Replay {
        log,
        observations: proof::take(),
        pictures: capture,
        cpu_word,
    }
}

fn read_picture(window: &WindowSink) -> CapturedPicture {
    let (ordinal, address, ticket) = {
        let mut tickets = window.tickets.lock();
        assert_eq!(tickets.len(), 1, "expected a single production flip ticket");
        tickets.pop().unwrap()
    };
    let ticket = ticket.expect("the recorded display producer supplied no fresh ticket");
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let (rows, _) = crate::log::tap_read(0);
        let flip = format!("flip={ordinal}");
        if rows.iter().any(|row| {
            row.contains("RPERF WINDOW ")
                && row.contains("stage=presented ")
                && row.split_whitespace().any(|word| word == flip)
                && row.contains("kind=fresh ")
        }) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "flip {ordinal} lacked a fresh window presentation"
        );
        thread::sleep(Duration::from_millis(10));
    }
    let layout =
        DisplayLayout::of(vk::Format::from_raw(ticket.format)).expect("ticket display format");
    let finish = VkShotOps::new()
        .submit(&ticket)
        .expect("record display readback");
    let raw = finish().expect("completed display readback");
    let pixels = replay_cli::decode_png(&shot::png_of_ticket(layout, &raw, &ticket))
        .expect("decode the production ticket pixels");
    CapturedPicture {
        ordinal,
        address,
        ticket,
        pixels,
    }
}
