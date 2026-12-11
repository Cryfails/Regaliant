//! Shader-object fixtures supply AGC header bytes to the replay registry.

use super::*;
use crate::gpu::native_frame::{
    file_host::{FileHost, Save, testsave},
    issue::{arena::{LiveTable, RangeSet, RunTable}, sched::SavedRegistry, seam::fakes::OneRun},
};
use crate::hle::libs::agc::shader::{CODE, MAGIC, NUM_SH, SHADER_SIZE, SH_REGS, TYPE, VERSION, program_register};
use std::{ops::{Deref, DerefMut}, path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

#[derive(Clone, Copy)]
pub(super) enum Header {
    Registered,
    Headerless,
    NoProgramPair,
    Unread,
    DifferentProgram,
    NoProgramRegister,
}

pub(super) struct ShaderFixture<C: Census> {
    stages: NativeStages<C>,
    _scratch: Scratch,
}

impl<C: Census> Deref for ShaderFixture<C> {
    type Target = NativeStages<C>;
    fn deref(&self) -> &Self::Target { &self.stages }
}

impl<C: Census> DerefMut for ShaderFixture<C> {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.stages }
}

impl<C: Census> ShaderFixture<C> {
    pub(super) fn new(program: u64, words: &[u32], header: Header, device: DeviceFacts) -> Self {
        let block = program & !0xffff;
        let entry = (program - block) as usize;
        let code_size = (words.len() * 4) as u32;
        let header_at = entry + (code_size as usize).next_multiple_of(256);
        let registers_at = header_at + 0x80;
        assert!(program & 255 == 0 && !words.is_empty() && registers_at + 16 <= 0x10000);
        let mut bytes = vec![0; registers_at + 16];
        for (i, word) in words.iter().enumerate() {
            bytes[entry + 4 * i..entry + 4 * (i + 1)].copy_from_slice(&word.to_le_bytes());
        }
        if !matches!(header, Header::Headerless) {
            let mut put = |at: usize, input: &[u8]| bytes[at..at + input.len()].copy_from_slice(input);
            let kind = if matches!(header, Header::NoProgramRegister) { 4 } else { 1 };
            put(header_at, &MAGIC.to_le_bytes());
            put(header_at + 4, &VERSION.to_le_bytes());
            put(header_at + CODE as usize, &program.to_le_bytes());
            put(header_at + SHADER_SIZE as usize, &code_size.to_le_bytes());
            put(header_at + SH_REGS as usize, &(block + registers_at as u64).to_le_bytes());
            put(header_at + TYPE as usize, &[kind]);
            put(header_at + NUM_SH as usize, &[2]);
            let reg = if matches!(header, Header::NoProgramPair) { 0 } else { program_register(kind).unwrap_or(0) };
            let entry_address = if matches!(header, Header::DifferentProgram) { program + 256 } else { program };
            put(registers_at, &reg.to_le_bytes());
            put(registers_at + 4, &((entry_address >> 8) as u32).to_le_bytes());
            put(registers_at + 8, &(reg + 1).to_le_bytes());
            put(registers_at + 12, &((entry_address >> 40) as u32).to_le_bytes());
            if matches!(header, Header::Unread) {
                bytes.truncate(registers_at + 12);
            }
        }
        let len = bytes.len() as u64;
        let scratch = Scratch::new();
        testsave::write(&scratch.0, "stage-object-test", &[testsave::TestFrame {
            flip: 1, display: testsave::display(), trace: Vec::new(), blocks: vec![(block, bytes)],
        }], testsave::Deflate::Zlib);
        let save = Arc::new(Save::open(&scratch.0).unwrap());
        let host = Arc::new(FileHost::new(save, 0).unwrap());
        let mut live = RangeSet::default();
        live.add(block, block + len);
        let runs = Arc::new(RunTable::new(vec![(block, len)]));
        let registry = Arc::new(SavedRegistry::new(host, Arc::new(LiveTable::new(runs, live))));
        let stages = NativeStages::on_saved(false, device, registry);
        Self { stages, _scratch: scratch }
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("stage-object-{}-{now}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for name in ["frame-0.blocks", "cmd-0.nftrace", "picture-0.png", "blocks.bin", "blocks.idx", "meta.txt"] {
            let _ = std::fs::remove_file(self.0.join(name));
        }
    }
}

pub(crate) fn stage_object_seal_fixtures() -> rdna::seal::WitnessBatch {
    use outcome_seal::{OBJECT_E, adopt_object, scenario};
    use rdna::seal::{Provenance, Run, WitnessBatch};

    let mut batch = WitnessBatch::default();
    let at = super::super::compute::At { queue: 0, submit: 1, seq: 0, packet: 0 };
    let program = 0x1000;
    let extra = OneRun { base: program, bytes: END_PGM.to_le_bytes().to_vec(), save_holes: Vec::new() };
    for (header, branch, detail) in [
        (Header::Registered, "registered", None),
        (Header::Headerless, "headerless", None),
        (Header::NoProgramPair, "registered", None),
        (Header::Unread, "refused", Some(refusal::SHADER_HEADER_UNREAD)),
        (Header::DifferentProgram, "refused", Some(refusal::SHADER_HEADER_PROGRAM_DIFFERS)),
        (Header::NoProgramRegister, "refused", Some(refusal::SHADER_STAGE_WITHOUT_PROGRAM_REGISTER)),
    ] {
        let fixture: ShaderFixture<super::super::images::NoDiag> = ShaderFixture::new(program, &[END_PGM], header, DeviceFacts::default());
        let native = register(&*fixture.objects, program);
        let (object, lookup) = fixture.inspect_replay_object(program, &extra).unwrap();
        assert_eq!(fixture.inspect_object(program), Some((object, lookup)));
        assert_eq!(lookup, fixture.registry.lookup(program));
        assert_eq!(native.as_ref().err().copied(), detail);
        for &row in OBJECT_E {
            let result = scenario(&mut batch, Run::Fixture, at, row,
                Provenance::Exact { facts: "AGC object bytes resolved by SavedRegistry::inspect_replay" },
                |evaluation| adopt_object(evaluation, object));
            assert_eq!(result, native, "{}", row.check);
            let (receipt, _, input) = batch.events().last().unwrap();
            assert_eq!(input.row, row);
            assert_eq!(receipt.branch(), format!("translation.stage.object.{branch}"), "{}", row.check);
        }
        if matches!(header, Header::Headerless) {
            assert_eq!(lookup, Lookup::Absent);
            assert_eq!(NativeStages::<super::super::images::NoDiag>::program_words(&extra, program, lookup), Ok(vec![END_PGM]));
        }
    }
    batch
}
