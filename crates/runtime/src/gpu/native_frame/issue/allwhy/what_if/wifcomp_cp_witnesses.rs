use super::*;
use crate::gpu::native_frame::compute::GuestRange;
use crate::gpu::native_frame::{
    effects::{Host, LabelBook, SparseHost},
    file_host::{
        FileHost, Save,
        testsave::{Deflate, TestFrame, display, write},
    },
    fillproof::{self, ENDPGM, FillShape, RSRC2, insts, kernel, lshl_add, store, user, vop1_mov, vsharp},
    issue::{
        allwhy::{CollectWithWhatIf, ReplayDiagnostics},
        arena::GpuArena,
        barrier::VkRecorder,
        sched::{Consumers, QueueHost, SavedRegistry, Shared, World},
        seam::{Arena, BufRef, Recorder},
    },
    prtpics::policy::Off,
    reader::{CommandCtx, CommandHook, Reader},
};
use crate::hle::libs::agc_cmd::op;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

const AT: At = At {
    queue: 1,
    submit: 0,
    seq: 0,
    packet: 0x1000,
};
const BASE: u64 = 0x4_0000_0000;
const BLOCK: u64 = 0x10000;
const STREAM: u64 = BASE + 0x100000;
type Diagnostics = CollectWithWhatIf;

#[derive(Default)]
struct Evidence {
    pass: bool,
    fail: bool,
    assumed_pass: bool,
    assumed_fail: bool,
    domain: bool,
}

#[derive(Default)]
struct Witnesses(BTreeMap<&'static str, Evidence>);

impl Witnesses {
    fn observe(&mut self, scope: &Scope) {
        for visit in scope
            .checks
            .values()
            .flatten()
            .filter(|visit| visit.compute_native.is_some())
        {
            let row = self.0.entry(visit.rule.metadata().0).or_default();
            match visit.outcome {
                Outcome::Exact(true) | Outcome::Selector { taken: true, .. } => row.pass = true,
                Outcome::Exact(false)
                | Outcome::Selector { taken: false, .. }
                | Outcome::Unresolved("vk_wait_failed") => row.fail = true,
                Outcome::Assumed { pass: true, .. } => row.assumed_pass = true,
                Outcome::Assumed { pass: false, .. } => row.assumed_fail = true,
                Outcome::Finite { .. }
                | Outcome::MaskEqual { .. }
                | Outcome::Interval { .. }
                | Outcome::WifComp(_) => row.domain = true,
                _ => {}
            }
        }
    }
}

fn assert_visit(scope: &Scope, rule: Rule, part: u8, outcome: Outcome) {
    assert!(
        scope.checks.values().flatten().any(|visit| {
            visit.rule == rule
                && visit.part == part
                && visit.outcome == outcome
                && visit.compute_native.is_some()
        }),
        "{} part={part} expected {outcome:?}",
        rule.metadata().0
    );
}

fn present(scope: &Scope, check: Check, outcome: Outcome) {
    assert_visit(scope, check.rule(), 0, outcome);
}

pub(super) fn fill_operand_seal_fixtures() -> (rdna::seal::WitnessBatch, Vec<rdna::seal::Input>) {
    use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

    let mut batch = WitnessBatch::default();
    let mut expected = Vec::new();
    let mut input = |owner, check, prerequisite, class, domain, representative| {
        let input = Input {
            row: RowKey { family: "wifcomp", owner, check, part: "0", prerequisite },
            scenario: "fill-operands",
            class,
            occurrence: Occurrence { command: expected.len() as u64 + 1, version: 0, generation: 0 },
            run: Run::Fixture,
            provenance: Provenance::Varied { domain, representative, preserved: "all earlier fill prerequisites" },
            device_offer: 0,
            specialization: "native formatted buffer fill proof",
        };
        expected.push(input.clone());
        input
    };

    for code in 0..128 {
        let class = match rdna::format::gfx10(code) {
            None => "unlisted",
            Some(f) if f.components() != 0 && f.bits[..f.components()].iter().all(|&bits| bits == 32) => "dwords",
            Some(_) => "wrong_width",
        };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
            "fillproof.rs::dispatch_fill", "dispatch.proof.fill.format", "known operands of fill shape",
            class, "V# FORMAT[6:0]", "one encoding from the gfx10 format table",
        ));
        assert_eq!(fillproof::fill_format_with(code as u8, &mut evaluation).is_some(), class == "dwords");
    }

    let mut shape = FillShape { vsharp: 0, comps: 4, data: [4; 4], shift: 6, sys: 8 };
    for supplied in 1..=4 {
        shape.comps = supplied;
        for components in 1..=4 {
            for stride in [0, 4 * components - 1, 4 * components, 4 * components + 1, (1 << 14) - 1] {
                let full = stride == 4 * components && u32::from(supplied) >= components;
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.stride", "known operands of fill shape",
                    if full { "full" } else { "partial" }, "V# STRIDE[13:0], FORMAT and store component counts",
                    "both sides of the component-count product and every typed store width",
                ));
                assert_eq!(fillproof::fill_stride_with(&shape, stride, components, &mut evaluation), full);
            }
        }
    }
    for shift in 0..32 {
        shape.shift = shift;
        // The earlier topology guard leaves powers of two and maps a
        // zero FULL field to one. No other group size reaches this check.
        for power in 0..16 {
            let matching = power == shift;
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                "fillproof.rs::dispatch_fill", "dispatch.proof.fill.group_size", "known operands of fill shape",
                if matching { "matching_shift" } else { "different_shift" },
                "NUM_THREAD_X.FULL[15:0] after the topology guard, and the program's five-bit left shift",
                "one legal power of two and one decoded shift",
            ));
            assert_eq!(fillproof::fill_group_size_with(&shape, 1 << power, &mut evaluation), matching);
        }
    }
    for sys in [8, 31, 32, 105] {
        shape.sys = sys;
        for enabled in [false, true] {
            for count in 0u32..32 {
                let matching = enabled && count == u32::from(sys);
                let class = if !enabled { "disabled" } else if matching { "enabled_match" } else { "wrong_sgpr" };
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.group_id", "known operands of fill shape",
                    class, "TGID_X_EN and USER_SGPR[4:0] with the system SGPR from the program",
                    "one of the 64 launch control encodings",
                ));
                let controls = (u32::from(enabled) << 7) | (count << 1);
                assert_eq!(fillproof::fill_group_id_with(&shape, controls, &mut evaluation), matching);
            }
        }
    }
    for float in [false, true] {
        for word in [0, 1, 0x8000_0000, 0x3f80_0000, 0x7fc0_0000, u32::MAX] {
            let class = if !float { "integer" } else if word == 0 { "positive_zero" } else { "float_other_bits" };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                "fillproof.rs::dispatch_fill", "dispatch.proof.fill.float", "known operands of fill shape",
                class, "decoded 32-bit component kind and the word supplied by a user SGPR",
                "integer words, positive float zero, and the complement of its exact bits",
            ));
            assert_eq!(fillproof::fill_float_word_with(float, word, &mut evaluation), !float || word == 0);
        }
    }
    for byte in 0..=255u8 {
        let repeated = u32::from_le_bytes([byte; 4]);
        for (word, result) in [(repeated, Some(byte)), (repeated ^ (1 << 8), None),
            (repeated ^ (1 << 16), None), (repeated ^ (1 << 24), None)]
        {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                "fillproof.rs::uniform_byte", "dispatch.proof.fill_byte",
                "identified clean fill proof or fixed word under fill premises",
                if result.is_some() { "repeated" } else { "mixed" },
                "u32 fill word, partitioned by equality of each upper byte to the low byte",
                "all 256 uniform words and a difference at each upper-byte position",
            ));
            assert_eq!(fillproof::uniform_byte_with(word, &mut evaluation), result);
        }
    }
    (batch, expected)
}

fn fill_program(witnesses: &mut Witnesses) {
    let good = kernel(6);
    let mut walk = |words: &[u32], reject: Option<Check>| {
        let code = insts(words);
        let actual = fillproof::prove(&code, 8);
        assert_eq!(actual.is_err(), reject.is_some());
        let mut scope = Scope::default();
        Trace::<true>::new(Some(&mut scope), AT).program_shapes(1, 0x1000, 8, || Ok(code));
        if let Some(rule) = reject {
            assert!(scope.checks[&AT].iter().any(|visit| visit.compute_native.is_some()
                && visit.rule == rule.rule()
                && matches!(
                    visit.outcome,
                    Outcome::Exact(false) | Outcome::Selector { taken: false, .. }
                )));
        }
        witnesses.observe(&scope);
    };

    walk(&good, None);
    // A decoded VOP1 outside the fill subset.
    let cvt = rdna::tables::VOP1
        .iter()
        .find(|(_, name)| *name == "v_cvt_f32_i32")
        .unwrap()
        .0;
    let mut opaque = good.clone();
    opaque[2] = (opaque[2] & !(0xff << 9)) | (u32::from(cvt) << 9);
    walk(&opaque, Some(Check::FillProgOpcode));
    for (word, bit) in [(0, 8), (0, 11), (0, 15), (1, 27), (1, 29)] {
        let mut modified = good.clone();
        modified[word] |= 1 << bit;
        walk(&modified, Some(Check::FillProgModifiers));
    }
    let mut nonlinear = good.clone();
    nonlinear[..2].copy_from_slice(&lshl_add(4, 4, 128 + 6, 256));
    walk(&nonlinear, Some(Check::FillProgLinear));
    for (word, bit) in [(6, 0), (6, 12), (6, 13), (7, 24)] {
        let mut form = good.clone();
        form[word] ^= 1 << bit;
        walk(&form, Some(Check::FillProgForm));
    }
    let mut index = good.clone();
    index[7] &= !0xff;
    walk(&index, Some(Check::FillProgIndex));
    for part in 0..4 {
        let mut data = good.clone();
        data[2 + part] = vop1_mov(part as u32, 128)[0];
        walk(&data, Some(Check::FillProgData));
    }
    let mut descriptor = good.clone();
    descriptor[7] ^= 2 << 16; // s[8:11], outside the eight user SGPRs.
    walk(&descriptor, Some(Check::FillProgDesc));
    walk(&[ENDPGM], Some(Check::FillProgStores));
    let mut repeated = good[..8].to_vec();
    repeated.extend_from_slice(&good[6..]);
    walk(&repeated, Some(Check::FillProgStores));
    for name in ["x", "xy", "xyz", "xyzw"] {
        let mut program = good[..6].to_vec();
        program.extend(store(&format!("buffer_store_format_{name}"), 4, 0, 0));
        program.push(ENDPGM);
        walk(&program, None);
    }
}

fn fill_dispatch(witnesses: &mut Witnesses) {
    let shape = fillproof::prove(&insts(&kernel(6)), 8).unwrap();
    let descriptor = vsharp(BASE);
    let clean = user(descriptor, [0; 4]);
    let cases = [
        (Check::FillUserDesc, &clean[..3], [64, 1, 1], RSRC2),
        (Check::FillUserData, &clean[..4], [64, 1, 1], RSRC2),
        (Check::FillGroupSize, &clean[..], [32, 1, 1], RSRC2),
        (Check::FillGroupId, &clean[..], [64, 1, 1], RSRC2 ^ (1 << 7)),
    ];
    let run = |shape: &fillproof::FillShape, words: &[u32], local, rsrc2| {
        let mut scope = Scope::default();
        let strict = fillproof::dispatch_fill(shape, words, rsrc2, [16, 1, 1], local, true);
        let observed = fillproof::dispatch_fill_native(
            shape,
            words,
            rsrc2,
            [16, 1, 1],
            local,
            true,
            |rule, outcome, reason, predicate| {
                scope.native_receipt(AT, rule.rule(), 0, outcome, None, Some(reason), predicate)
            },
        );
        assert_eq!(strict, observed);
        Trace::<true>::new(Some(&mut scope), AT).fill_proof(
            shape,
            words,
            rsrc2,
            [16, 1, 1],
            local,
            true,
        );
        scope
    };
    let success = run(&shape, &clean, [64, 1, 1], RSRC2);
    witnesses.observe(&success);
    for (check, words, local, rsrc2) in cases {
        let scope = run(&shape, words, local, rsrc2);
        present(&scope, check, Outcome::Exact(false));
        witnesses.observe(&scope);
    }
    // USER_SGPR is five bits, TGID_X_EN one. All other bits are irrelevant.
    for bits in 0..64u32 {
        let controls = ((bits & 31) << 1) | ((bits >> 5) << 7);
        let scope = run(&shape, &clean, [64, 1, 1], controls | 0xffff_ff41);
        present(&scope, Check::FillGroupId, Outcome::Exact(bits == 40));
    }
    // NUM_THREAD_FULL is u16. The nonzero inputs partition by their
    // least-set bit, so higher bits cannot change the group-size predicate.
    for bit in 0..16 {
        for local in [1 << bit, (0xffff << bit) & 0xffff] {
            let scope = run(&shape, &clean, [local, 1, 1], RSRC2);
            present(&scope, Check::FillGroupSize, Outcome::Exact(bit == 6));
        }
    }
    present(
        &run(&shape, &clean, [0, 1, 1], RSRC2),
        Check::FillGroupSize,
        Outcome::Exact(false),
    );
    // STRIDE is u14. The only allowed stride for each applicable format is
    // four times its component count. Every encoded format is exercised.
    for format in 0..128u32 {
        for stride in [0, 4, 8, 12, 16, 0x3fff] {
            let mut words = clean.clone();
            words[1] = (words[1] & !(0x3fff << 16)) | (stride << 16);
            words[3] = (words[3] & !(127 << 12)) | (format << 12);
            let scope = run(&shape, &words, [64, 1, 1], RSRC2);
            if let Some(format) = rdna::format::gfx10(format as u16).filter(|f| {
                f.components() > 0 && f.bits[..f.components()].iter().all(|&bits| bits == 32)
            }) {
                present(
                    &scope,
                    Check::FillStride,
                    Outcome::Exact(stride == 4 * format.components() as u32),
                );
            }
            witnesses.observe(&scope);
        }
    }
    for i in 0..4 {
        let mut words = clean.clone();
        words[4 + i] = u32::MAX;
        let scope = run(&shape, &words, [64, 1, 1], RSRC2);
        present(&scope, Check::FillComponents, Outcome::Exact(false));
        witnesses.observe(&scope);
    }
    // The two word classes for typed float stores are +0 and every other bit pattern.
    for word in [0, 1, 0x8000_0000, 0x7fc0_0000, u32::MAX] {
        let mut words = user(descriptor, [word; 4]);
        words[3] = (words[3] & !(127 << 12)) | (77 << 12);
        let scope = run(&shape, &words, [64, 1, 1], RSRC2);
        present(&scope, Check::FillFloat, Outcome::Exact(word == 0));
        witnesses.observe(&scope);
    }
    let mut partial = clean.iter().copied().map(Some).collect::<Vec<_>>();
    for i in [1, 3, 4] {
        partial[i] = None;
    }
    let mut scope = Scope::default();
    Trace::<true>::new(Some(&mut scope), AT).partial_fill_proof(
        &shape,
        &partial[..],
        RSRC2,
        [16, 1, 1],
        [64, 1, 1],
        true,
    );
    for (check, domain) in [
        (Check::FillGroupSize, Domain::FillGroupSize(6)),
        (Check::FillGroupId, Domain::FillGroupId(1 << 40)),
    ] {
        present(&scope, check, Outcome::WifComp(domain));
    }
    for (rule, predicate) in [
        (Check::FillStride, 0),
        (Check::FillComponents, 1),
        (Check::FillFloat, 2),
    ] {
        assert!(scope.checks[&AT].iter().any(|visit| visit.compute_native.is_some()
            && visit.rule == rule.rule()
            && matches!(
                (predicate, visit.outcome),
                (0, Outcome::WifComp(Domain::FillStride(_)))
                    | (1, Outcome::WifComp(Domain::FillComponents { .. }))
                    | (2, Outcome::WifComp(Domain::FillFloatWord))
            )));
    }
    witnesses.observe(&scope);
}

struct Hook(Arc<Mutex<Scope>>);
impl CommandHook for Hook {
    fn command(&mut self, _: &CommandCtx) {}
    fn what_if_native_dma_check(
        &mut self,
        at: At,
        check: Check,
        part: u8,
        outcome: Outcome,
        value: Option<u64>,
        predicate: NativePredicate,
    ) {
        self.0
            .lock()
            .unwrap()
            .native_receipt(at, check.rule(), part, outcome, value, None, predicate);
    }

    fn what_if_dma_form(&mut self, at: At, control: u32, command: u32) {
        crate::gpu::native_frame::effects::what_if_dma_form(
            &mut self.0.lock().unwrap(),
            at,
            control,
            command,
        );
    }
}

fn reader(host: Arc<dyn Host>, hook: Arc<Mutex<Scope>>) -> Reader<Diagnostics> {
    let mut reader = Reader::with_diagnostics(
        "cp-native-witness",
        1,
        false,
        host,
        Arc::new(LabelBook::default()),
    );
    reader.hook = Some(Box::new(Hook(hook)));
    reader
}

fn packet(opcode: u32, payload: &[u32]) -> Vec<u32> {
    let mut words = vec![(3 << 30) | ((((payload.len()) as u32) - 1) << 16) | (opcode << 8)];
    words.extend(payload);
    words
}

fn pal_dma(witnesses: &mut Witnesses) {
    const DEST: u32 = 0x20_0000;
    const COMMAND: u64 = 0x10_0000;
    let host = Arc::new(SparseHost::new());
    host.set_limits(u64::MAX, u64::from(DEST) + 8);
    let scope = Arc::new(Mutex::new(Scope::default()));
    let mut reader = reader(host.clone(), scope.clone());
    let mut run = |control, command, dst: u32| {
        let words = packet(op::DMA_DATA, &[control, 0x1234_1234, 0, dst, 0, command]);
        host.put(COMMAND, &words);
        reader.run(COMMAND, words.len() as u32);
        std::mem::take(&mut *scope.lock().unwrap())
    };

    // PAL ordinal7: the byte count predicates depend only on zero, the
    // low two bits, and the >4 boundary. Enumerate all selector and flag bits.
    for src in 0..4u32 {
        for flags in 0..16u32 {
            for bytes in [0, 1, 2, 3, 4, 5, 6, 7, 8, 0x3ff_fffc, 0x3ff_ffff] {
                let scope = run(src << 29, (flags << 26) | bytes, DEST);
                let sas = flags & 1 != 0;
                let das = flags & 2 != 0;
                let saic = flags & 4 != 0;
                let daic = flags & 8 != 0;
                if src == 1 || (src == 2 && bytes != 0 && !das) {
                    present(&scope, Check::DmaSpace, Outcome::Exact(!sas));
                }
                if bytes != 0 && !das {
                    present(&scope, Check::DmaEncoding, Outcome::Exact(true));
                    present(&scope, Check::DmaGds, Outcome::Exact(src != 1));
                    let reg = src == 0 && sas;
                    if src == 2 || reg || ((src == 0 || src == 3) && (saic || daic)) {
                        present(&scope, Check::DmaDwords, Outcome::Exact(bytes % 4 == 0));
                    }
                    if reg {
                        present(
                            &scope,
                            Check::DmaRegIncrement,
                            Outcome::Exact(saic || bytes <= 4),
                        );
                    }
                }
                witnesses.observe(&scope);
            }
        }
    }
    for (dst_form, executes) in [(0, true), (1, false), (2, false), (3, true)] {
        let scope = run((2 << 29) | (dst_form << 20), 4, DEST);
        assert_eq!(
            scope
                .checks
                .values()
                .flatten()
                .any(|visit| visit.rule == Check::DmaDstMap.rule()),
            executes
        );
    }
    host.wr32(u64::from(DEST) + 4, 0x5a5a_5a5a);
    for (daic, mapped) in [(false, false), (true, true)] {
        let scope = run(2 << 29, (u32::from(daic) << 29) | 8, DEST + 4);
        present(&scope, Check::DmaDstMap, Outcome::Exact(mapped));
        witnesses.observe(&scope);
        assert_eq!(
            host.get(u64::from(DEST) + 4),
            if mapped { 0x1234_1234 } else { 0x5a5a_5a5a }
        );
    }
    let unchanged = run(2 << 29, 0, DEST + 4);
    assert!(
        !unchanged
            .checks
            .values()
            .flatten()
            .any(|visit| visit.rule == Check::DmaDstMap.rule())
    );
    assert_eq!(host.get(u64::from(DEST) + 4), 0x1234_1234);
}

struct SaveFixture(std::path::PathBuf);
impl SaveFixture {
    fn new() -> Self {
        let suffix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("native-cp-witness-{}-{suffix}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let fixture = Self(dir);
        write(
            &fixture.0,
            "cp-witness",
            &[TestFrame {
                flip: 1,
                display: display(),
                trace: Vec::new(),
                blocks: vec![(BASE, vec![0; BLOCK as usize])],
            }],
            Deflate::Zlib,
        );
        fixture
    }
}

impl Drop for SaveFixture {
    fn drop(&mut self) {
        for file in [
            "frame-0.blocks",
            "cmd-0.nftrace",
            "picture-0.png",
            "blocks.bin",
            "blocks.idx",
            "meta.txt",
        ] {
            let _ = std::fs::remove_file(self.0.join(file));
        }
        let _ = std::fs::remove_dir(&self.0);
    }
}

fn world(fixture: &SaveFixture, queues: usize) -> Arc<Shared<Diagnostics, Off>> {
    let host = Arc::new(FileHost::new(Arc::new(Save::open(&fixture.0).unwrap()), 0).unwrap());
    let arena = GpuArena::build(&host, 0).unwrap();
    let rec = VkRecorder::new(arena.buffers(), arena.written.clone()).unwrap();
    let consumers = Consumers::not_drawn_yet();
    let registry = Arc::new(SavedRegistry::unframed(host.clone(), Vec::new()));
    let evidence = Diagnostics::start(&Default::default(), 0);
    Shared::new(
        World::with_diagnostics(arena, rec, consumers, evidence, ()),
        host,
        queues,
        registry,
    )
}

fn schedule(witnesses: &mut Witnesses, fixture: &SaveFixture) {
    let sh = world(fixture, 1);
    let host = QueueHost::witness_host(sh.clone(), 0);
    let mut seq = 0;
    let mut packet = |opcode| {
        seq += 1;
        let at = At { seq, ..AT };
        host.replay_cp_packet(Some((at, opcode, true)));
        at
    };
    let source = BASE + 0x100;
    let frame_space = BASE + BLOCK * 2;
    let absent_source = BASE + BLOCK * 3;
    let crossing = BASE + BLOCK - 4;
    let gap = frame_space + BLOCK - 4;
    let mut fills = Vec::new();
    let untouched = sh.host.rd32(BASE);
    packet(op::COPY_DATA);
    assert!(host.check_read(source, 4, "witness_cpu_read"));
    packet(op::DMA_DATA);
    host.copy(BASE + 0x200, source, 4);
    sh.written.add(source, source + 8);
    packet(op::COPY_DATA);
    assert!(!host.check_read(source, 4, "witness_cpu_read"));
    packet(op::DMA_DATA);
    host.copy(BASE + 0x204, source, 4);
    assert!(sh.written.overlaps(BASE + 0x204, BASE + 0x208));
    for (dst, src, len) in [(BASE + 0x300, absent_source, 4), (crossing, source, 8)] {
        packet(op::DMA_DATA);
        host.copy(dst, src, len);
    }
    for residue in 0..4 {
        packet(op::DMA_DATA);
        host.copy(BASE + 0x400 + residue * 8, source, 4 + residue);
        packet(op::DMA_DATA);
        host.fill32(BASE + 0x500 + residue * 9, u32::MAX, 1);
        packet(op::WRITE_DATA);
        host.wr32(BASE + 0x600 + residue * 9, residue as u32);
        sh.world().flush_pending();
    }
    for (dst, word, len) in [
        (frame_space, 0, 1),
        (frame_space + 4, 0x7f00_8042, 1),
        (frame_space + 8, u32::MAX, 1),
        (BASE + 0x800, 0, 0),
        (gap, 0, 2),
    ] {
        fills.push(packet(op::DMA_DATA));
        host.fill32(dst, word, len);
    }
    packet(op::WRITE_DATA);
    host.wr64(gap, 0); // No device placement, so offset must be evaluated over all values.
    sh.world().flush_pending();

    let mut w = sh.world();
    assert!(
        w.arena
            .locate(GuestRange {
                base: frame_space,
                len: 12
            })
            .is_ok()
    );
    assert!(
        w.arena
            .locate(GuestRange {
                base: frame_space + 12,
                len: 4
            })
            .is_err()
    );
    assert_eq!(sh.host.rd32(BASE), untouched);
    assert_eq!(sh.host.rd32(BASE + 0x800), 0);
    w.submit_wait().unwrap();
    let mut bytes = [0; 12];
    let placed: BufRef = w
        .arena
        .locate(GuestRange {
            base: frame_space,
            len: 12,
        })
        .unwrap();
    w.rec.read_back(placed, &mut bytes).unwrap();
    assert_eq!(
        bytes,
        [0, 0, 0, 0, 0x42, 0x80, 0, 0x7f, 0xff, 0xff, 0xff, 0xff]
    );

    drop(w);
    let failed = packet(op::DMA_DATA);
    host.fill32(frame_space + 32, 0, 1);
    let mut w = sh.world();
    w.rec.fail_next_cp_wait();
    assert_eq!(w.submit_wait(), Err("vk_wait_failed"));
    let scope = Diagnostics::what_if(&mut w.allwhy);
    for at in [fills[0], failed] {
        let expected = if at == failed {
            Outcome::Unresolved("vk_wait_failed")
        } else {
            Outcome::Exact(true)
        };
        assert!(scope.checks[&at].iter().any(|visit| visit.compute_native.is_some()
            && visit.rule == Check::CpCompletion.rule()
            && visit.outcome == expected));
    }
    witnesses.observe(scope);
}

fn wait_poll(witnesses: &mut Witnesses, fixture: &SaveFixture) {
    let word = BASE + 0x300;
    let payload = [0x13, word as u32, (word >> 32) as u32, 1, u32::MAX, 0];
    let wide = [
        0x13,
        word as u32,
        (word >> 32) as u32,
        1,
        0,
        u32::MAX,
        u32::MAX,
        0,
    ];
    for (opcode, args) in [
        (op::WAIT_REG_MEM, payload.as_slice()),
        (op::WAIT_REG_MEM64, wide.as_slice()),
    ] {
        let words = packet(opcode, args);
        for state in 0..4 {
            let sh = world(fixture, if state == 1 || state == 2 { 2 } else { 1 });
            let host = Arc::new(QueueHost::witness_host(sh.clone(), 0));
            sh.host.put(STREAM, &words);
            if state == 0 {
                sh.written.add(word, word + 8);
            }
            let scope = Arc::new(Mutex::new(Scope::default()));
            let mut reader = reader(host, scope.clone());
            std::thread::scope(|threads| {
                if state == 1 || state == 2 {
                    threads.spawn(|| {
                        sh.baton.start(1);
                        if state == 1 {
                            sh.written.add(word, word + 8);
                        } else {
                            sh.host.wr32(word, 1);
                        }
                        sh.baton.progress();
                        sh.baton.finish(1);
                    });
                }
                reader.run(STREAM, words.len() as u32);
            });
            let scope = scope.lock().unwrap();
            present(&scope, Check::DmaWaitRead, Outcome::Exact(state != 0));
            match state {
                1 => assert_visit(&scope, Check::DmaWaitRead.rule(), 1, Outcome::Exact(false)),
                2 => assert_visit(&scope, Check::DmaWaitRead.rule(), 1, Outcome::Exact(true)),
                3 => present(
                    &scope,
                    Check::DmaWaitStop,
                    Outcome::Selector {
                        taken: true,
                        route: "wait_baton_stopped",
                    },
                ),
                _ => (),
            }
            witnesses.observe(&scope);
        }
    }
}

fn picture_fences(witnesses: &mut Witnesses) {
    for fail in [false, true] {
        let mut scope = Scope::default();
        let decoded =
            crate::gpu::native_frame::prtpics::picture_fence_witness(fail, |result, predicate| {
                scope.cp_native_readback_fence(AT, Check::PictureFence, result, predicate);
            });
        assert_eq!(
            decoded,
            if fail {
                Err("vk_wait_failed".into())
            } else {
                Ok(())
            }
        );
        witnesses.observe(&scope);
    }
}

const OWNED: [&str; 39] = [
    "cp.cpu_read.current",
    "cp.fill.word",
    "cp.copy.cpu_stale",
    "cp.record.placement",
    "cp.write.alignment",
    "cp.dma.form.encoding",
    "cp.dma.form.source_space",
    "cp.dma.form.gds",
    "cp.dma.form.dwords",
    "cp.dma.form.register_increment",
    "cp.fill.destination",
    "cp.fill.zero",
    "cp.fill.alignment",
    "cp.copy.source",
    "cp.copy.destination",
    "cp.copy.length_alignment",
    "cp.record",
    "dispatch.proof.fill.user_descriptor",
    "dispatch.proof.fill.user_values",
    "dispatch.proof.fill.stride",
    "dispatch.proof.fill.group_size",
    "dispatch.proof.fill.group_id",
    "dispatch.proof.fill.components",
    "dispatch.proof.fill.float",
    "cp.dma.wait.read",
    "cp.dma.wait.stop",
    "cp.record.new_run",
    "cp.record.written",
    "cp.record.completion",
    "dispatch.proof.fill.program.opcode",
    "dispatch.proof.fill.program.modifiers",
    "dispatch.proof.fill.program.linear",
    "dispatch.proof.fill.program.stores",
    "dispatch.proof.fill.program.form",
    "dispatch.proof.fill.program.index",
    "dispatch.proof.fill.program.data",
    "dispatch.proof.fill.program.descriptor",
    "cp.dma.destination_mapped",
    "cp.record.picture_fence",
];

fn valid_absent_input(detail: &str) -> bool {
    let Some((input, origin)) = detail
        .strip_prefix("absent_input=")
        .and_then(|rest| rest.split_once("; from="))
    else {
        return false;
    };
    !input.trim().is_empty()
        && ["save:", "producer:", "readback:"].into_iter().any(|kind| {
            origin
                .strip_prefix(kind)
                .is_some_and(|field| !field.trim().is_empty())
        })
}

#[test]
fn cp_native_witnesses_cover_catalogue() {
    let mut witnesses = Witnesses::default();
    fill_program(&mut witnesses);
    fill_dispatch(&mut witnesses);
    pal_dma(&mut witnesses);
    let _device = crate::gpu::native_frame::bindless::one_stream();
    crate::gpu::vk::init().expect("CP witness audit needs the native Vulkan recorder");
    let fixture = SaveFixture::new();
    schedule(&mut witnesses, &fixture);
    wait_poll(&mut witnesses, &fixture);
    picture_fences(&mut witnesses);

    // A caller-written verdict has no native receipt.
    let mut scripted = Scope::default();
    scripted.check(
        AT,
        Check::PictureFence.rule(),
        0,
        Outcome::Exact(false),
        None,
    );
    let mut rejected = Witnesses::default();
    rejected.observe(&scripted);
    assert!(rejected.0.is_empty());
    for bad in [
        "fixture missing",
        "witness missing",
        "result pair missing",
        "need a legal recording attempt",
        "absent_input=; from=readback:pixels",
        "absent_input=pixels; from=readback:",
    ] {
        assert!(!valid_absent_input(bad));
    }
    assert!(valid_absent_input(
        "absent_input=before-image stencil sample; from=readback:per-sample stencil plane"
    ));

    let mut marked = 0;
    let mut problems = Vec::new();
    for line in CATALOGUE.lines().skip(1) {
        let row = CatalogueRow::parse(line).unwrap();
        if !OWNED.contains(&row.id) {
            continue;
        }
        marked += 1;
        if row.status == "residual" {
            if !valid_absent_input(row.detail) {
                problems.push(format!("{} lacks the absent input and its origin", row.id));
            }
            continue;
        }
        let Some(evidence) = witnesses.0.get(row.id) else {
            problems.push(format!("{} has no native predicate receipt", row.id));
            continue;
        };
        let valid = match (row.status, row.mode) {
            ("native-total", "E" | "V") => evidence.pass && !evidence.fail && evidence.domain,
            ("native-paired", "E" | "G") => evidence.pass && evidence.fail,
            ("native-paired", "P") => {
                evidence.pass && evidence.fail && evidence.assumed_pass && evidence.assumed_fail
            }
            ("native-paired", "V") => evidence.pass && evidence.fail && evidence.domain,
            _ => false,
        };
        if !valid {
            problems.push(format!("{} missing native {} evidence: pass={} fail={} assumed_pass={} assumed_fail={} domain={}",
                row.id, row.mode, evidence.pass, evidence.fail, evidence.assumed_pass, evidence.assumed_fail, evidence.domain));
        }
    }
    assert_eq!(marked, OWNED.len(), "CP catalogue rows changed");
    assert!(
        problems.is_empty(),
        "{}",
        problems.join(
            "
"
        )
    );
}
