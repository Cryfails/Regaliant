//! Piece rreg: registrations from the saved registry's finds for the live replay.
//!
//! The game's shader objects were registered by its own `sceAgcCreateShader` before the save; the live replay's process has no such
//! registry yet, so the live lookups (`AgcRegistry`) would find nothing. This file makes the registrations again, from the saved
//! memory, through the HLE's own registration call (`agc::register_saved_shader`), in two steps made once at the replay's start:
//!
//! 1. [`pre_pass`]: the saved host's reader-only walk of the frame (the walk `replay_cli::run_frame` makes for its text; no device,
//!    nothing drawn), with the saved registry (`SavedRegistry`) asked, for each command, about the programs it runs: the compute
//!    program of a dispatch, the vertex (NGG) and pixel programs of a draw (the stages the draw lane decodes, `stagedecode`). The
//!    registry's finds are the (header, code) pairs a header laid out after the code identified (`SavedRegistry::found`).
//! 2. [`register_all`]: each pair is registered with `register_saved_shader(header, code)`, with the saved frame's memory mapped
//!    in this process. A pair the call refuses is counted under the call's own name.
//!
//! A program with no header (the eboot's own compute programs) is not listed and stays unregistered: the live lookup refuses a
//! dispatch on it by name (`cs_pgm_unregistered`), a compute-lane matter.
//!
//! Cost: replay start only. The walk took 2 to 7 ms at merge 24 (the blocks it touches inflate once); the registration is one
//! registry insert per program. Nothing runs per frame, draw or dispatch afterwards.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::gpu::native_frame::NoSink;
use crate::gpu::native_frame::census;
use crate::gpu::native_frame::compute::{self, ProgramRegistry};
use crate::gpu::native_frame::effects::LabelBook;
use crate::gpu::native_frame::file_host::{FileHost, Save};
use crate::gpu::native_frame::issue::arena::{plan_runs, LiveTable, RangeSet, RUN_CAP};
use crate::gpu::native_frame::issue::sched::SavedRegistry;
use crate::gpu::native_frame::reader::{CommandCtx, CommandHook, Reader};
use crate::gpu::native_frame::stagedecode::{self, StageObjects};
use crate::gpu::native_frame::trace;
use crate::hle::libs::agc;
use crate::hle::libs::agc_cmd::op;

/// The refusal name of a header whose words the process cannot read (its pages are not mapped): the saved registry's name for the same
/// thing (`SavedRegistry::find`), never a crash and never a registration over zeros.
pub const HEADER_UNREAD: &str = crate::gpu::native_frame::draw::refusal::SHADER_HEADER_UNREAD;

/// What `register_all` did, by name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegisterReport {
    /// Pairs the registration call accepted.
    pub registered: usize,
    /// Of those, registrations whose program address is not the code address the header followed (the header's own program register
    /// names another program: the game's registration, made as the game made it).
    pub at_other_address: usize,
    /// Pairs refused, by the call's name (`header_magic`, `stage_without_program_register`, `program_register_pair_missing`) or
    /// `HEADER_UNREAD`.
    pub refused: BTreeMap<&'static str, usize>,
}

impl RegisterReport {
    /// One line for the replay's report.
    pub fn line(&self) -> String {
        let refused: Vec<String> = self.refused.iter().map(|(n, c)| format!("{n} {c}")).collect();
        format!("registrations: {} made ({} at another program address), refused: {}", self.registered, self.at_other_address, if refused.is_empty() { "none".to_string() } else { refused.join(", ") })
    }
}

/// The blocks frame `frame` lists, as the registry reads them: runs and live ranges as the arena builds them
/// (`GpuArena::load_frame`: a block whose length the save index does not give is not live), made without a device.
pub(super) fn frame_table(save: &Save, frame: usize) -> Result<LiveTable, String> {
    let list = save.frame_blocks(frame)?;
    let mut sizes: Vec<(u64, u64)> = Vec::with_capacity(list.len());
    let mut live = RangeSet::default();
    for (&addr, &hash) in list.iter() {
        if let Ok(len) = save.block_len(hash) {
            sizes.push((addr, len as u64));
            live.add(addr, addr + len as u64);
        }
    }
    sizes.sort_unstable();
    let (runs, _) = plan_runs(&sizes, RUN_CAP);
    Ok(LiveTable::new(Arc::new(runs), live))
}

/// Asks the registry for the programs each command runs, the same lookups the issue walk's hook and the draw lane make
/// (`sched::Hook`, `stagedecode::prepare_stages`): a dispatch's compute program, a draw's vertex and pixel programs.
pub(super) struct AskRegistry {
    pub(super) registry: Arc<SavedRegistry>,
}

impl CommandHook for AskRegistry {
    fn command(&mut self, c: &CommandCtx) {
        if matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) {
            let addr = compute::program_address(c.regs);
            if addr != 0 {
                let _ = self.registry.lookup(addr);
            }
            return;
        }
        let clean = census::clean_copy(c.regs);
        for addr in [stagedecode::vertex_addr(&clean.0), stagedecode::pixel_addr(&clean.0)] {
            if addr != 0 {
                let _ = self.registry.object(addr);
            }
        }
    }
}

fn queue_name(id: u32) -> String {
    if id == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{id:#x}") }
}

/// The (header address, code address) of every program frame `frame` of the save runs that a header laid out after its code names,
/// sorted and without repeats. Reader-only: one walk of the frame's records over a host of the saved memory, no device, no draw.
/// Errors are the save's (a frame or file that does not load).
#[cfg_attr(not(test), allow(dead_code))]
pub fn pre_pass(save: &Arc<Save>, frame: usize) -> Result<Vec<(u64, u64)>, String> {
    let walk = walk_frame(save, frame, &|w| Box::new(AskRegistry { registry: w.registry.clone() }))?;
    Ok(walk.registry.found())
}

/// What a reader-only walk of one frame stands on: the registry of the frame's saved memory (no headerless program known to it), the
/// host of that memory and the frame's listed blocks.
pub(super) struct Walk {
    pub registry: Arc<SavedRegistry>,
    pub host: Arc<FileHost>,
    pub table: Arc<LiveTable>,
}

/// The reader-only walk of frame `frame` (see [`pre_pass`]) with the hook `make` gives each queue's reader. Returns what it stood on,
/// whose registry holds what the hooks' lookups found.
pub(super) fn walk_frame(save: &Arc<Save>, frame: usize, make: &dyn Fn(&Walk) -> Box<dyn CommandHook>) -> Result<Walk, String> {
    let host = Arc::new(FileHost::new(save.clone(), frame)?);
    let registry = Arc::new(SavedRegistry::unframed(host.clone(), Vec::new()));
    let table = Arc::new(frame_table(save, frame)?);
    registry.begin_frame(table.clone());
    let walk = Walk { registry, host: host.clone(), table };
    let records = save.records(frame)?;
    let seeds = save.regs(frame)?;
    let seeds = seeds.as_deref().unwrap_or(&[]);
    host.reset(frame)?;
    let book = Arc::new(LabelBook::default());
    let mut readers: Vec<Reader> = Vec::new();
    for r in &records {
        let i = match readers.iter().position(|x| x.queue == r.queue) {
            Some(i) => i,
            None => {
                let mut rd = Reader::new(&queue_name(r.queue), r.queue, r.queue != crate::gpu::GFX, host.clone(), book.clone());
                // Accept flips on the saved host without sending them to the replay's window.
                rd.sink = Some(Arc::new(NoSink));
                if let Some((_, seed)) = seeds.iter().find(|(q, _)| *q == r.queue) {
                    rd.seed(seed);
                }
                rd.hook = Some(make(&walk));
                readers.push(rd);
                readers.len() - 1
            }
        };
        match r.kind {
            trace::KIND_SUBMISSION_START => readers[i].counts.submits += 1,
            trace::KIND_INDIRECT_BUFFER | trace::KIND_SUBMISSION_BUFFER => {
                host.put(r.base, &r.words);
                if r.kind == trace::KIND_SUBMISSION_BUFFER {
                    readers[i].run(r.base, r.words.len() as u32);
                }
            }
            _ => {}
        }
    }
    Ok(walk)
}

/// Whether every word `agc::register_saved_shader(h, ..)` reads from the header at `h` is readable: the header's fixed fields, the SH
/// register pairs its count names, and (a stage 2 header) the specials words `instance_offset_slot_of` reads. That call reads raw
/// memory; a word the process cannot read is a named refusal here, not a fault.
fn header_readable(h: u64, readable: &dyn Fn(u64, u64) -> bool) -> bool {
    use agc::shader::*;
    // Magic, version, the register pointer, the code size, the type byte and the register count: the header up to its count.
    if !readable(h, NUM_SH + 1) {
        return false;
    }
    let (regs, stage, n, specials) = unsafe {
        (
            std::ptr::read_unaligned((h + SH_REGS) as *const u64),
            std::ptr::read_unaligned((h + TYPE) as *const u8),
            u64::from(std::ptr::read_unaligned((h + NUM_SH) as *const u8)),
            std::ptr::read_unaligned((h + SPECIALS) as *const u64),
        )
    };
    // The loop reads the pair at `regs + 8 i` and the next, for i up to n - 2: `regs .. regs + 8 n`.
    if n > 0 && !readable(regs, 8 * n) {
        return false;
    }
    // The draw modifier (a u64) and the user data range's end (a u16 at +2) of a primitive shader's specials.
    if stage == 2 && specials != 0 && !readable(specials + agc::specials::USER_DATA_RANGE, agc::specials::DRAW_MODIFIER + 8 - agc::specials::USER_DATA_RANGE) {
        return false;
    }
    true
}

/// Registers every (header, code) pair of `list` with the game's own registration call, the saved frame's memory being mapped in this
/// process. Each pair's refusal is counted by its name.
pub fn register_all(list: &[(u64, u64)]) -> RegisterReport {
    register_all_with(list, &crate::mem::readable)
}

/// `register_all` with the readability test given (the process's map, `crate::mem::readable`; a test's own).
pub fn register_all_with(list: &[(u64, u64)], readable: &dyn Fn(u64, u64) -> bool) -> RegisterReport {
    let mut report = RegisterReport::default();
    for &(h, code) in list {
        if !header_readable(h, readable) {
            *report.refused.entry(HEADER_UNREAD).or_default() += 1;
            continue;
        }
        match agc::register_saved_shader(h, code) {
            Ok(program) => {
                report.registered += 1;
                report.at_other_address += usize::from(program != code);
            }
            Err(name) => *report.refused.entry(name).or_default() += 1,
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::gpu::native_frame::{FlipSink, clear_flip_sink, set_flip_sink};
    use crate::gpu::native_frame::compute::{AgcRegistry, Lookup};
    use crate::gpu::native_frame::effects::Host;
    use crate::gpu::native_frame::file_host::testsave::{display, temp_dir, write, Deflate, TestFrame};
    use crate::hle::libs::agc_cmd::{DS_MAGIC, pop};
    use agc::shader::*;

    /// A shader object's memory in this process: `code` 256-aligned with the header 0x100 after it, so the registry (keyed by program
    /// address) takes real addresses. `kind` is the stage; `program_offset` moves the program the header's SH register pair names
    /// off the code address (a multiple of 256).
    struct Object {
        /// Leaked: an address is never handed out again, so a registration of one test is never another test's.
        mem: &'static mut [u8],
        code: u64,
        header: u64,
        regs: u64,
        specials: u64,
    }

    impl Object {
        fn new(kind: u8, code_bytes: u32, program_offset: u64) -> Object {
            let mem: &'static mut [u8] = vec![0u8; 0x1000].leak();
            let start = mem.as_ptr() as u64;
            let base = (start + 255) & !255;
            let (code, header, regs, specials) = (base, base + 0x100, base + 0x180, base + 0x200);
            let put = |mem: &mut [u8], at: u64, bytes: &[u8]| {
                let o = (at - start) as usize;
                mem[o..o + bytes.len()].copy_from_slice(bytes);
            };
            put(mem, header, &MAGIC.to_le_bytes());
            put(mem, header + 4, &VERSION.to_le_bytes());
            put(mem, header + SH_REGS, &regs.to_le_bytes());
            put(mem, header + SPECIALS, &specials.to_le_bytes());
            put(mem, header + SHADER_SIZE, &code_bytes.to_le_bytes());
            put(mem, header + TYPE, &[kind]);
            put(mem, header + NUM_SH, &[2]);
            if let Some(lo_reg) = program_register(kind) {
                let program = code + program_offset;
                put(mem, regs, &lo_reg.to_le_bytes());
                put(mem, regs + 4, &((program >> 8) as u32).to_le_bytes());
                put(mem, regs + 8, &(lo_reg + 1).to_le_bytes());
                put(mem, regs + 12, &((program >> 40) as u32 & 0xFF).to_le_bytes());
            }
            Object { mem, code, header, regs, specials }
        }

        fn pair(&self) -> (u64, u64) {
            (self.header, self.code)
        }

        fn poke(&mut self, at: u64, bytes: &[u8]) {
            let o = (at - self.mem.as_ptr() as u64) as usize;
            self.mem[o..o + bytes.len()].copy_from_slice(bytes);
        }
    }

    fn everything(_: u64, _: u64) -> bool {
        true
    }

    /// Everything is readable except bytes in `[from, from + len)`.
    fn all_but(from: u64, len: u64) -> impl Fn(u64, u64) -> bool {
        move |a, n| a + n <= from || a >= from + len
    }

    #[test]
    fn every_stage_kind_the_game_registers_is_registered_with_its_declared_size() {
        // Kinds 0 (compute), 1 (pixel), 2 (NGG vertex; its specials pointer names zeros), 3, 6 and 7: each registers under its code
        // address, and the registry the live lookups use gives the size the header declares.
        let kinds = [0u8, 1, 2, 3, 6, 7];
        let objects: Vec<Object> = kinds.into_iter().map(|k| Object::new(k, 0x100 + 0x40 * u32::from(k), 0)).collect();
        let list: Vec<(u64, u64)> = objects.iter().map(Object::pair).collect();
        let report = register_all_with(&list, &everything);
        assert_eq!(report, RegisterReport { registered: 6, at_other_address: 0, refused: BTreeMap::new() });
        for (k, o) in kinds.into_iter().zip(&objects) {
            let got = AgcRegistry.lookup(o.code);
            assert!(matches!(got, Lookup::Registered { size, .. } if size == 0x100 + 0x40 * k as usize), "kind {k}: {got:?}");
        }
    }

    #[test]
    fn a_pair_the_call_refuses_is_counted_under_the_calls_name_and_registers_nothing() {
        // The kinds the game has no program register for (4, 5, 8, 255), a header with a wrong magic, and a header whose register
        // count leaves no pair.
        let mut objects: Vec<Object> = [4u8, 5, 8, 255].into_iter().map(|k| Object::new(k, 0x100, 0)).collect();
        let mut bad = Object::new(0, 0x100, 0);
        bad.poke(bad.header, &[0xFF]);
        objects.push(bad);
        let mut none = Object::new(1, 0x100, 0);
        none.poke(none.header + NUM_SH, &[1]);
        objects.push(none);
        let list: Vec<(u64, u64)> = objects.iter().map(Object::pair).collect();
        let report = register_all_with(&list, &everything);
        let want: BTreeMap<&'static str, usize> = [("header_magic", 1), ("program_register_pair_missing", 1), ("stage_without_program_register", 4)].into_iter().collect();
        assert_eq!(report, RegisterReport { registered: 0, at_other_address: 0, refused: want });
        for o in &objects {
            assert_eq!(AgcRegistry.lookup(o.code), Lookup::Absent);
        }
    }

    #[test]
    fn a_header_that_names_another_program_registers_under_that_program_as_the_game_does() {
        // Code of 0x400 bytes before the header, the program register pair naming code + 0x100: registered at that address with the size
        // `register_saved_shader` gives (code + code bytes - program).
        let o = Object::new(0, 0x400, 0x100);
        let report = register_all_with(&[o.pair()], &everything);
        assert_eq!((report.registered, report.at_other_address, report.refused.len()), (1, 1, 0));
        assert!(matches!(AgcRegistry.lookup(o.code + 0x100), Lookup::Registered { size: 0x300, .. }));
        assert_eq!(AgcRegistry.lookup(o.code), Lookup::Absent);
    }

    #[test]
    fn a_word_the_process_cannot_read_is_a_named_refusal_and_a_word_nothing_reads_is_not() {
        // Each range the call reads, taken away in turn, for a pixel header (no specials read) and a primitive shader's (specials read).
        for kind in [1u8, 2] {
            let ranges = |o: &Object| [("the fixed fields", o.header, NUM_SH + 1), ("the register pairs", o.regs, 16)];
            for i in 0..2 {
                let o = Object::new(kind, 0x100, 0);
                let (what, from, len) = ranges(&o)[i];
                let report = register_all_with(&[o.pair()], &all_but(from, len));
                assert_eq!((report.registered, report.refused.get(HEADER_UNREAD).copied()), (0, Some(1)), "kind {kind}, {what}");
                assert_eq!(AgcRegistry.lookup(o.code), Lookup::Absent, "kind {kind}, {what}");
            }
        }
        // The specials words (the modifier and the range word, 0x14 to 0x20 of the specials): read for stage 2 only.
        let prim = Object::new(2, 0x100, 0);
        let denied = all_but(prim.specials + agc::specials::USER_DATA_RANGE, agc::specials::DRAW_MODIFIER + 8 - agc::specials::USER_DATA_RANGE);
        assert_eq!(register_all_with(&[prim.pair()], &denied).refused.get(HEADER_UNREAD), Some(&1), "stage 2");
        let pixel = Object::new(1, 0x100, 0);
        let denied = all_but(pixel.specials, 0x40);
        assert_eq!(register_all_with(&[pixel.pair()], &denied).registered, 1, "stage 1 reads no specials");
        // A header with a specials pointer of 0 reads none either.
        let mut nospec = Object::new(2, 0x100, 0);
        nospec.poke(nospec.header + SPECIALS, &0u64.to_le_bytes());
        let denied = all_but(nospec.specials, 0x40);
        assert_eq!(register_all_with(&[nospec.pair()], &denied).registered, 1, "no specials");
    }

    #[test]
    fn the_real_readability_test_refuses_unmapped_headers_by_name() {
        // `register_all` asks the process's guest map: heap memory is not in it, so the pair is unread and nothing is registered.
        let o = Object::new(0, 0x100, 0);
        let report = register_all(&[o.pair()]);
        assert_eq!(report.registered, 0);
        assert_eq!(report.refused.get(HEADER_UNREAD), Some(&1));
        assert_eq!(AgcRegistry.lookup(o.code), Lookup::Absent);
        assert!(report.line().contains("shader_header_unread 1"));
        assert_eq!(RegisterReport::default().line(), "registrations: 0 made (0 at another program address), refused: none");
    }

    // ---- the pre-pass over a test save

    const OB: u64 = 0x4_0000_0000;

    fn put(mem: &mut [u8], at: u64, bytes: &[u8]) {
        let o = (at - OB) as usize;
        mem[o..o + bytes.len()].copy_from_slice(bytes);
    }

    /// A header of stage `kind` at `h` after the code at `code` (`code_bytes` long), its register pair at `h + 0x60`.
    fn put_header(mem: &mut [u8], h: u64, kind: u8, code: u64, code_bytes: u32) {
        put(mem, h, &MAGIC.to_le_bytes());
        put(mem, h + 4, &VERSION.to_le_bytes());
        put(mem, h + SH_REGS, &(h + 0x60).to_le_bytes());
        put(mem, h + SHADER_SIZE, &code_bytes.to_le_bytes());
        put(mem, h + TYPE, &[kind]);
        put(mem, h + NUM_SH, &[2]);
        let lo_reg = program_register(kind).expect("a kind with a program register");
        put(mem, h + 0x60, &lo_reg.to_le_bytes());
        put(mem, h + 0x64, &((code >> 8) as u32).to_le_bytes());
        put(mem, h + 0x68, &(lo_reg + 1).to_le_bytes());
        put(mem, h + 0x6C, &((code >> 40) as u32 & 0xFF).to_le_bytes());
    }

    fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
        let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
        v.extend_from_slice(payload);
        v
    }

    fn set_sh(reg: u32, program: u64) -> Vec<u32> {
        pkt(op::SET_SH_REG, &[reg, (program >> 8) as u32, (program >> 40) as u32 & 0xFF])
    }

    /// A trace file: for each (queue, words), a submission start and a submission buffer at `base`.
    fn trace_of(buffers: &[(u32, u64, Vec<u32>)]) -> Vec<u8> {
        let buf = trace::SharedBuf::default();
        let w = trace::TraceWriter::with_writer(Box::new(buf.clone())).unwrap();
        w.set_active(true);
        for (queue, base, words) in buffers {
            w.record(*queue, trace::KIND_SUBMISSION_START, 1, &[]);
            w.record(*queue, trace::KIND_SUBMISSION_BUFFER, *base, words);
        }
        w.set_active(false);
        let bytes = buf.0.lock().clone();
        bytes
    }

    #[test]
    fn registration_walk_keeps_flips_off_the_production_sink() {
        // The production sink is process-wide. Use a fresh process so parallel tests cannot replace it.
        const CHILD: &str = "DS_TEST_REGFEED_FLIP_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let test = format!("{}::registration_walk_keeps_flips_off_the_production_sink", module_path!().split_once("::").unwrap().1);
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &test, "--nocapture"])
                .env(CHILD, "1")
                .status()
                .expect("start the isolated flip test");
            assert!(status.success(), "isolated flip test failed: {status}");
            return;
        }

        #[derive(Default)]
        struct WindowEvents(AtomicUsize);

        impl FlipSink for WindowEvents {
            fn flip(&self, _: u64, _: u64, _: u32, _: u32, _: u32) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let flip = pkt(op::NOP, &[DS_MAGIC, pop::FLIP, 1, 0, 0, 0, 0]);
        let gfx = crate::gpu::GFX;
        let trace = trace_of(&[(gfx, OB, flip.clone()), (0x50, OB + 0x1000, flip.clone())]);
        let dir = std::env::temp_dir().join(format!("nfsave-regfeed-flips-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        write(&dir, "regfeed", &[TestFrame { flip: 1, display: display(), trace, blocks: Vec::new() }], Deflate::Zlib);
        let save = Arc::new(Save::open(&dir).unwrap());

        let sink = Arc::new(WindowEvents::default());
        set_flip_sink(sink.clone());
        let walk = walk_frame(&save, 0, &|w| Box::new(AskRegistry { registry: w.registry.clone() })).unwrap();
        let registration_flips = walk.host.note_flip();
        let registration_events = sink.0.load(Ordering::Relaxed);

        let mut reader = Reader::new("gfx", gfx, false, walk.host.clone(), Arc::new(LabelBook::default()));
        reader.run(OB, flip.len() as u32);
        let replay_events = sink.0.load(Ordering::Relaxed);
        clear_flip_sink();

        drop(reader);
        drop(walk);
        drop(save);
        for file in ["frame-0.blocks", "cmd-0.nftrace", "picture-0.png", "blocks.bin", "blocks.idx", "meta.txt"] {
            std::fs::remove_file(dir.join(file)).unwrap();
        }
        std::fs::remove_dir(dir).unwrap();

        assert_eq!(registration_flips, 2, "both saved queues processed a flip");
        assert_eq!(registration_events, 0, "the registration walk must send no window events");
        assert_eq!(replay_events, 1, "a normal reader must still reach the production sink");
    }

    /// One frame: a compute program A (header after it) and a headerless one E run by the compute queue; the graphics queue draws with an
    /// NGG vertex program B and a pixel program C (headers after them); a compute program D with a header that no command runs; and
    /// the compute queue also runs program A again (the list has no repeats).
    fn frame_save(tag: &str) -> Arc<Save> {
        let mut mem = vec![0u8; 0x1_0000];
        put_header(&mut mem, OB + 0x100, 0, OB, 0x100);
        put_header(&mut mem, OB + 0x500, 2, OB + 0x400, 0x100);
        put_header(&mut mem, OB + 0x900, 1, OB + 0x800, 0x100);
        put_header(&mut mem, OB + 0xD00, 0, OB + 0xC00, 0x100);
        // E: an s_endpgm at the start of the program at +0x2000 and nothing after it (no header).
        put(&mut mem, OB + 0x2000, &0xBF81_0000u32.to_le_bytes());
        let cs = [set_sh(0x20C, OB), pkt(op::DISPATCH_DIRECT, &[4, 1, 1, 1]), set_sh(0x20C, OB + 0x2000), pkt(op::DISPATCH_DIRECT, &[4, 1, 1, 1]), set_sh(0x20C, OB), pkt(op::DISPATCH_DIRECT, &[4, 1, 1, 1])].concat();
        let gfx = [set_sh(0xC8, OB + 0x400), set_sh(0x8, OB + 0x800), pkt(op::DRAW_INDEX_AUTO, &[3, 2])].concat();
        let trace = trace_of(&[(crate::gpu::GFX, OB + 0x1_0000, gfx), (0x50, OB + 0x1_1000, cs)]);
        let dir = temp_dir(tag);
        write(&dir, "regfeed", &[TestFrame { flip: 1, display: display(), trace, blocks: vec![(OB, mem)] }], Deflate::Zlib);
        Arc::new(Save::open(&dir).unwrap())
    }

    #[test]
    fn the_pre_pass_lists_the_headers_of_the_programs_the_frame_runs_and_no_other() {
        let save = frame_save("regfeed-pre");
        let found = pre_pass(&save, 0).expect("the frame walks");
        // A (dispatched twice), B (the draw's vertex stage) and C (its pixel stage), by header address. D no command runs and E has no
        // header: neither is listed.
        assert_eq!(found, vec![(OB + 0x100, OB), (OB + 0x500, OB + 0x400), (OB + 0x900, OB + 0x800)]);
        // Running it again gives the same list (a pre-pass is made from the save alone).
        assert_eq!(pre_pass(&save, 0).unwrap(), found);
        assert!(pre_pass(&save, 1).is_err(), "a frame the save does not have is the save's error");
    }

    #[test]
    fn the_saved_memory_the_pre_pass_walks_is_left_as_it_was() {
        // Must change nothing: the pre-pass's host is its own; a host over the same save and frame reads the same bytes after it.
        let save = frame_save("regfeed-same");
        let before = {
            let host = FileHost::new(save.clone(), 0).unwrap();
            [host.rd32(OB + 0x100), host.rd32(OB + 0x2000)]
        };
        let _ = pre_pass(&save, 0).unwrap();
        let host = FileHost::new(save, 0).unwrap();
        assert_eq!([host.rd32(OB + 0x100), host.rd32(OB + 0x2000)], before);
        assert_eq!(before, [MAGIC, 0xBF81_0000]);
    }
}
