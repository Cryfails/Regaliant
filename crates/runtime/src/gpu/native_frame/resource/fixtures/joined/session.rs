use std::collections::BTreeSet;
use std::sync::{Arc, atomic::Ordering, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::Mutex;

use crate::gpu::native_pass::direct::store::compute::ReplayExecutable;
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
use super::{ADVANCED, QUEUES, REPLAY_PHASE, STARTUP_PHASE, backing, commands};

/// The original executable of the game folder named by `RPERF_JOINED_GAME` (else `DS_GAME`).
fn game_executable() -> Option<Arc<ReplayExecutable>> {
    let folder = std::env::var_os("RPERF_JOINED_GAME")
        .or_else(|| std::env::var_os("DS_GAME"))
        .map(std::path::PathBuf::from);
    let found = folder.as_deref().and_then(hdrless::executable_in);
    if found.is_none() {
        println!("joined: no readable eboot.bin (RPERF_JOINED_GAME or DS_GAME names the game folder): captures without a kernel map table keep their executable compute programs unregistered");
    }
    found
}

pub(super) struct Phases {
    start: Instant,
    phase: &'static str,
    since: Instant,
}

impl Phases {
    pub(super) fn new() -> Self {
        let start = Instant::now();
        let phase = "open captured inputs";
        println!("{STARTUP_PHASE}{phase}");
        Self {
            start,
            phase,
            since: start,
        }
    }

    fn startup(&mut self, phase: &'static str) {
        self.begin(STARTUP_PHASE, None, phase);
    }

    pub(super) fn replay(&mut self, frame: Option<usize>, phase: &'static str) {
        self.begin(REPLAY_PHASE, frame, phase);
    }

    fn begin(&mut self, prefix: &str, frame: Option<usize>, phase: &'static str) {
        let now = Instant::now();
        let frame = frame.map_or_else(String::new, |frame| format!("frame {frame} "));
        println!(
            "{prefix}{frame}{phase}: elapsed={:.3}s previous={} duration={:.3}s",
            now.duration_since(self.start).as_secs_f64(),
            self.phase,
            now.duration_since(self.since).as_secs_f64()
        );
        self.phase = phase;
        self.since = now;
    }
}

// The replay thread can be stuck inside a queue or driver call. Sample only
// atomics and try-locks so diagnostics can still reach the parent in that case.
struct QueueMonitor {
    stop: mpsc::Sender<()>,
    reader: Option<thread::JoinHandle<()>>,
}

impl QueueMonitor {
    fn start(host: Arc<ReplayHost>, spine: Arc<Spine>) -> Self {
        let (stop, stopped) = mpsc::channel();
        let reader = thread::spawn(move || {
            let mut last = [0; 7];
            loop {
                let mut current = last;
                let mut queues = String::new();
                if let Some(registered) = gpu::QUEUES.try_lock() {
                    current[0] = 0;
                    current[1] = 0;
                    for queue in registered.iter() {
                        let submitted = queue.submitted.load(Ordering::Relaxed);
                        let done = queue.done.load(Ordering::Relaxed);
                        current[0] += submitted;
                        current[1] += done;
                        if done < submitted {
                            let blocked = queue.cp_waiting.load(Ordering::Relaxed);
                            queues.push_str(&format!(
                                " queue={:#x} walked={done}/{submitted} blocked={blocked}",
                                queue.id
                            ));
                        }
                    }
                    if queues.is_empty() {
                        queues.push_str(" no unfinished readers");
                    }
                } else {
                    queues.push_str(" reader queue table busy");
                }
                current[2] = 0;
                current[3] = 0;
                for slot in 0..submit::MAX_QUEUES {
                    let submitted = spine.submitted_through(slot);
                    let done = spine.done_value(slot);
                    current[2] += submitted;
                    current[3] += done;
                    if done < submitted {
                        queues.push_str(&format!(" slot={slot} completed={done}/{submitted}"));
                    }
                }
                current[4] = host.flips();
                current[5] = host.wrote_calls();
                current[6] = proof::observation_count().unwrap_or(last[6]);
                let advanced = current.iter().zip(last).any(|(&now, before)| now > before);
                let prefix = if advanced { ADVANCED } else { QUEUES };
                println!(
                    "{prefix}flips={} reader={}/{} native={}/{} writes={} observations={};{queues}",
                    current[4],
                    current[1],
                    current[0],
                    current[3],
                    current[2],
                    current[5],
                    current[6]
                );
                for (before, now) in last.iter_mut().zip(current) {
                    *before = (*before).max(now);
                }
                if !matches!(
                    stopped.recv_timeout(Duration::from_secs(5)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    break;
                }
            }
        });
        Self {
            stop,
            reader: Some(reader),
        }
    }
}

impl Drop for QueueMonitor {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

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

pub(super) fn replay(inputs: &mut Inputs, phases: &mut Phases) -> Replay {
    let held_save = inputs.save.clone();
    let save = &held_save;
    let pictures = inputs.case.pictures();
    phases.startup("initialize guest space and Vulkan");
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
    phases.startup("restore initial backing");
    backing::load_first(save);
    phases.startup("initialize native queues");
    let cpu = Arc::new(LiveHost::new());
    let host =
        Arc::new(ReplayHost::over(cpu.clone(), save.clone(), 0).expect("start captured host"));
    assert!(live::set_host(host.clone()));
    assert!(live::set_start_seeds(
        save.regs(0).unwrap().expect("recorded initial registers")
    ));
    live::ensure_built_with_history(true).expect("build the native consumers and recorder");
    phases.startup("load prepared shaders");
    player::make_forms_wait().expect("load prepared draw forms");
    // A saved program is registered only when one prepared form holds its complete code and recorded dispatch configuration. A
    // capture with no kernel map table proves its executable code from the game's own executable (`RPERF_JOINED_GAME`, else `DS_GAME`,
    // name the game folder); without it those programs stay unregistered by name.
    let mut headerless = hdrless::Feed::with_prepared(live::replay_forms().expect("prepared compute forms"));
    let executable = game_executable();
    let mut registered = BTreeSet::new();
    let window = pictures.then(|| {
        phases.startup("start production window");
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
    phases.startup("load recorded memory changes");
    let mut carry = Carry::new(save.clone()).expect("load recorded CPU and backing changes");
    // The contents from before the capture close here, before the first game submission: no later hold, retry or address reuse reopens them.
    inputs.initial.seal();
    phases.replay(None, "startup complete");
    let _monitor = QueueMonitor::start(engine.host.clone(), engine.spine.clone());
    let mut written = Vec::new();
    let mut device_wrote_calls = 0;
    let mut capture = Vec::new();
    let mut log = Vec::new();
    let mut cursor = 0;
    for frame in 0..=inputs.case.last() {
        phases.replay(Some(frame), "read original commands");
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
            phases.replay(Some(frame), "restore recorded changes");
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
        phases.replay(Some(frame), "register shaders");
        let programs = hdrless::pre_pass_with_executable(save, frame, executable.clone())
            .expect("find the recorded shader registrations");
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
        phases.replay(Some(frame), "run native queues");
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
            phases.replay(Some(frame), "read presented pixels");
            capture.push(read_picture(window));
        }
        let (rows, next) = crate::log::tap_read(cursor);
        log.extend(rows);
        cursor = next;
        phases.replay(Some(frame), "frame complete");
    }
    let cpu_word = (inputs.case == Case::Cpu).then(|| {
        phases.replay(Some(inputs.case.last()), "verify CPU visibility");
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
