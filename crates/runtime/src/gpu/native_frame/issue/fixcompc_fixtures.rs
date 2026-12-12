use super::*;
use crate::gpu::{
    native_frame::{
        file_host::{Save, testsave::{Deflate, TestFrame, display, write}},
        fillproof::{self, ENDPGM, RSRC2, insts, kernel, lshl_add, store, user, vop1_mov, vsharp},
        issue::{allwhy::CollectWithWhatIf, arena::arena_usage, barrier::{CpTransfer, fill_word_with}},
        prtpics::picture_fence_sealed,
    },
    vk::test_failure::{Call, CpHeapReport, with_cp_heap_report, with_failures},
};
use crate::seal_audit::{Direction, DomainProof};
use rdna::seal::{On, Run, WitnessBatch};
use std::{path::PathBuf, sync::OnceLock};

const AT: At = At { queue: 1, submit: 0, seq: 0, packet: 0x1000 };
const BASE: u64 = 0x4_0000_0000;
const BLOCK: u64 = 0x1_0000;
type Diagnostics = CollectWithWhatIf;
type FixtureWorld = World<Diagnostics>;

pub(crate) fn fixcompc_seal_fixtures() -> &'static [WitnessBatch] {
    static FIXTURES: OnceLock<Vec<WitnessBatch>> = OnceLock::new();
    FIXTURES.get_or_init(|| {
        let mut batches = vec![fill(), device_reports()];
        batches.extend(transfers_and_fences());
        batches
    })
}

fn device_reports() -> WitnessBatch {
    use ash::vk::{self, MemoryPropertyFlags as Memory, QueueFlags as Queue};
    use crate::gpu::vk::{self as device, CP_HEAP_NO_FIT, CP_QUEUE};
    use rdna::seal::{Evaluation, Input, Occurrence, Provenance};

    let mut batch = WitnessBatch::default();
    let mut seq = 0;
    for flags in [vec![], vec![Queue::TRANSFER], vec![Queue::GRAPHICS, Queue::COMPUTE],
                  vec![Queue::TRANSFER, Queue::GRAPHICS | Queue::COMPUTE],
                  vec![Queue::GRAPHICS | Queue::COMPUTE, Queue::GRAPHICS | Queue::COMPUTE | Queue::TRANSFER]] {
        let reports = flags.iter().map(|&queue_flags| vk::QueueFamilyProperties {
            queue_flags, queue_count: 1, ..Default::default()
        }).collect::<Vec<_>>();
        let expected = if reports.len() == 2 && flags[1].contains(Queue::GRAPHICS | Queue::COMPUTE) {
            Ok(if flags[0].contains(Queue::GRAPHICS | Queue::COMPUTE) { 0 } else { 1 })
        } else { Err("no Vulkan device with graphics+compute") };
        seq += 1;
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || Input {
            row: CP_QUEUE, scenario: "fixcompc", class: "operands",
            occurrence: Occurrence { command: seq, version: 0, generation: 0 },
            run: Run::Fixture, provenance: Provenance::Exact { facts: "Vulkan queue family reports" },
            device_offer: 0, specialization: "CP pool",
        });
        let choice = device::decide_cp_queue_family(&reports, &mut evaluation);
        assert_eq!(device::adopt_cp_queue_family(choice, &mut evaluation), expected);
        assert_eq!(device::decide_cp_queue_family(&reports, &mut Evaluation::off()), expected);
    }
    let mut memory = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 3, memory_heap_count: 3, ..Default::default()
    };
    memory.memory_heaps[0].size = 128;
    memory.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    memory.memory_heaps[1].size = 256;
    memory.memory_heaps[1].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    memory.memory_heaps[2].size = 256;
    memory.memory_types[0] = vk::MemoryType { property_flags: Memory::HOST_VISIBLE | Memory::HOST_COHERENT, heap_index: 2 };
    memory.memory_types[1] = vk::MemoryType { property_flags: Memory::DEVICE_LOCAL, heap_index: 0 };
    memory.memory_types[2] = vk::MemoryType {
        property_flags: Memory::DEVICE_LOCAL | Memory::HOST_VISIBLE | Memory::HOST_COHERENT, heap_index: 1,
    };
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    budget.heap_budget[..3].copy_from_slice(&[100, 200, 256]);
    budget.heap_usage[..3].copy_from_slice(&[40, 10, 0]);
    let eligible_types = unsafe { device::cp_memory_type_mask(&memory, &vk::DeviceCreateInfo::default()) };
    for (reported, bits, size, expected) in [
        (false, 0b111, 128, Ok(1)), (false, 0b111, 129, Ok(2)),
        (false, 0b111, 257, Err(CP_HEAP_NO_FIT)), (false, 0b001, 1, Err(CP_HEAP_NO_FIT)),
        (true, 0b111, 60, Ok(1)), (true, 0b111, 61, Ok(2)),
        (true, 0b100, 190, Ok(2)), (true, 0b100, 191, Err(CP_HEAP_NO_FIT)),
        (true, 0b010, 61, Err(CP_HEAP_NO_FIT)), (true, 0, 1, Err(CP_HEAP_NO_FIT)),
    ] {
        let requirement = vk::MemoryRequirements { size, alignment: 1, memory_type_bits: bits };
        let offer = reported.then_some(&budget);
        let mut trace = seal::Trace::<On>::new(&mut batch, Run::Fixture, Some(AT), 0);
        assert_eq!(device::cp_heap_type(&memory, offer, requirement, eligible_types, &mut trace.entry(&seal::CP_HEAP, || size)), expected);
        assert_eq!(device::cp_heap_type(&memory, offer, requirement, eligible_types, &mut Evaluation::off()), expected);
    }
    for (report, expected) in cp_heap_feature_reports() {
        let mut trace = seal::Trace::<On>::new(&mut batch, Run::Fixture, Some(AT), 0);
        let choice = device::cp_heap_type(
            &report.memory, report.budget.as_ref(), report.requirements, report.eligible_types,
            &mut trace.entry(&seal::CP_HEAP, || report.requirements.size),
        );
        assert_eq!(choice, expected);
    }
    batch
}

fn cp_heap_feature_reports() -> impl Iterator<Item = (CpHeapReport, Result<u32, &'static str>)> {
    use ash::vk::{self, MemoryPropertyFlags as Memory};
    use crate::gpu::vk::{CP_HEAP_NO_FIT, cp_memory_type_mask};

    let mut memory = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 7, memory_heap_count: 5, ..Default::default()
    };
    let local = Memory::DEVICE_LOCAL;
    let coherent = local | Memory::DEVICE_COHERENT_AMD;
    for (i, (property_flags, heap_index)) in [
        (local, 0),
        (local, 2),
        (local | Memory::HOST_VISIBLE | Memory::HOST_COHERENT, 1),
        (local | Memory::LAZILY_ALLOCATED, 0),
        (local | Memory::PROTECTED, 0),
        (coherent, 3),
        (coherent | Memory::DEVICE_UNCACHED_AMD, 4),
    ].into_iter().enumerate() {
        memory.memory_types[i] = vk::MemoryType { property_flags, heap_index };
    }
    memory.memory_heaps[..5].fill(vk::MemoryHeap { size: 4 * BLOCK, flags: vk::MemoryHeapFlags::DEVICE_LOCAL });
    // VkMemoryHeapFlagBits: VK_MEMORY_HEAP_TILE_MEMORY_BIT_QCOM = 0x00000008.
    memory.memory_heaps[2].flags |= vk::MemoryHeapFlags::from_raw(0x0000_0008);
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    budget.heap_budget[..5].fill(2 * BLOCK);
    budget.heap_usage[..2].fill(BLOCK + 1);

    [
        (None, true, 0b110_0101, Err(CP_HEAP_NO_FIT)),
        (Some(false), true, 0b110_0101, Err(CP_HEAP_NO_FIT)),
        (Some(true), true, 0b110_0101, Ok(5)),
        (Some(false), false, 0b010_0000, Err(CP_HEAP_NO_FIT)),
        (Some(true), false, 0b010_0000, Ok(5)),
        (Some(false), false, 0b100_0000, Err(CP_HEAP_NO_FIT)),
        (Some(true), false, 0b100_0000, Ok(6)),
        (Some(false), false, 0b110_0101, Ok(0)),
        (Some(true), false, 0b110_0101, Ok(0)),
    ].into_iter().map(move |(enabled, reported, memory_type_bits, expected)| {
        let mut feature = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default()
            .device_coherent_memory(enabled == Some(true));
        let extensions = [ash::amd::device_coherent_memory::NAME.as_ptr()];
        let mut create = vk::DeviceCreateInfo::default();
        if enabled.is_some() {
            create = create.enabled_extension_names(&extensions).push_next(&mut feature);
        }
        let mut core = vk::PhysicalDeviceVulkan11Features::default().protected_memory(true);
        let create = create.push_next(&mut core);
        let eligible_types = unsafe { cp_memory_type_mask(&memory, &create) };
        // The ordinary buffer's mask excludes the tile, lazy, and protected types.
        assert_eq!(eligible_types, if enabled == Some(true) { 0b110_0101 } else { 0b000_0101 });
        let requirements = vk::MemoryRequirements { size: BLOCK, alignment: BLOCK, memory_type_bits };
        (CpHeapReport { memory, budget: reported.then_some(budget), requirements, eligible_types }, expected)
    })
}

#[test]
fn cp_heap_recording_policies_adopt_the_same_memory_type_and_refusal() {
    use ash::vk::{self, MemoryPropertyFlags as Memory};
    use crate::gpu::{native_frame::issue::allwhy::{Collect, StrictCensus}, vk::CP_HEAP_NO_FIT};
    use super::super::arena::ARENA_FRAME_SPACE_ALLOC;

    fn check<D: ReplayDiagnostics>(
        fixture: &SyntheticMemory, report: CpHeapReport,
        expected: (&'static str, Option<u32>),
    ) {
        let shared = fixture.world_for::<D>();
        let mut world = shared.world();
        let fill = |world: &mut World<D>, base| {
            world.cp_op(GuestRange { base, len: 4 }, CpTransfer::Fill(0), Some(AT)).map_err(|failure| failure.name)
        };
        let (result, memory_type) = with_cp_heap_report(report, || fill(&mut world, BASE + 2 * BLOCK));
        assert_eq!((result, memory_type), (Err(expected.0), expected.1));

        // The same attempt over an existing saved block needs no allocation.
        let (result, memory_type) = with_cp_heap_report(report, || fill(&mut world, BASE));
        assert_eq!((result, memory_type), (Ok(false), None));
    }

    let _device = crate::gpu::native_frame::bindless::one_stream();
    crate::gpu::vk::init().expect("the native recorder needs a Vulkan device");
    let fixture = SyntheticMemory::new();
    let mut memory = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 2, memory_heap_count: 2, ..Default::default()
    };
    for i in 0..2 {
        memory.memory_heaps[i] = vk::MemoryHeap { size: 4 * BLOCK, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        memory.memory_types[i] = vk::MemoryType { property_flags: Memory::DEVICE_LOCAL, heap_index: i as u32 };
    }
    memory.memory_types[1].property_flags |= Memory::HOST_VISIBLE | Memory::HOST_COHERENT;
    let requirements = vk::MemoryRequirements { size: BLOCK, alignment: BLOCK, memory_type_bits: 0b11 };
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    budget.heap_budget[..2].copy_from_slice(&[2 * BLOCK, 2 * BLOCK]);
    budget.heap_usage[..2].copy_from_slice(&[BLOCK + 1, BLOCK]);
    let mut no_fit = budget;
    no_fit.heap_usage[1] += 1;
    let eligible_types = unsafe { crate::gpu::vk::cp_memory_type_mask(&memory, &vk::DeviceCreateInfo::default()) };
    let budget_reports = [(None, Ok(0)), (Some(budget), Ok(1)), (Some(no_fit), Err(CP_HEAP_NO_FIT))]
        .into_iter().map(|(budget, expected)| (CpHeapReport { memory, budget, requirements, eligible_types }, expected));
    for (report, expected) in budget_reports.chain(cp_heap_feature_reports()) {
        let expected = match expected {
            Ok(index) => (ARENA_FRAME_SPACE_ALLOC, Some(index)),
            Err(reason) => (reason, None),
        };
        check::<NoDiag>(&fixture, report, expected);
        check::<StrictCensus>(&fixture, report, expected);
        check::<Collect>(&fixture, report, expected);
        check::<CollectWithWhatIf>(&fixture, report, expected);
    }
}

fn fill() -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    let mut at = AT;
    let mut program = |words: &[u32], expected: Result<(), &'static str>| {
        at.seq += 1;
        let code = insts(words);
        let mut trace = seal::Trace::<On>::new(&mut batch, Run::Fixture, Some(at), 0);
        let sealed = fillproof::prove_evaluated(
            &code, 8, &mut super::super::allwhy::what_if::wifcomp::ProofTrace::<false>(None), &mut trace,
        );
        assert_eq!(sealed, fillproof::prove(&code, 8), "program {words:x?}");
        assert_eq!(sealed.map(|_| ()), expected, "program {words:x?}");
    };
    let good = kernel(6);
    let reason = "fill_proof_branch_or_unlisted_scalar_op";
    program(&good, Ok(()));
    for wait_or_nop in [0xBF80_0000, 0xBF8C_0000] {
        program(&[&[wait_or_nop][..], &good].concat(), Ok(()));
    }
    program(&[&[0xBF82_0000][..], &good].concat(), Err(reason));
    // The native decoder finishes at S_ENDPGM. A trailing word does
    // not enter program order or become an invented refusal witness.
    program(&[&good[..], &[ENDPGM]].concat(), Ok(()));
    program(&good[..good.len() - 1], Err(reason));
    program(&[ENDPGM], Err("fill_proof_no_store"));
    program(&[&good[..8], &good[6..]].concat(), Err("fill_proof_more_than_one_store"));

    let opcode = rdna::tables::VOP1.iter().find(|(_, name)| *name == "v_cvt_f32_i32").unwrap().0;
    let mut words = good.clone();
    words[2] = (words[2] & !(0xff << 9)) | (u32::from(opcode) << 9);
    program(&words, Err("fill_proof_instruction_without_rule"));

    // Every modifier field examined by VOP3, including the last bit of
    // ABS, NEG and OPSEL and both bits of OMOD.
    for (word, mask) in [(0, 0x0000_ff00), (1, 0xf800_0000u32)] {
        for bit in 0..32 {
            if mask & (1 << bit) == 0 {
                continue;
            }
            let mut words = good.clone();
            words[word] |= 1 << bit;
            program(&words, Err("fill_proof_instruction_modifiers"));
        }
    }
    for extension in [rdna::OP_DPP16, rdna::OP_DPP8, rdna::OP_DPP8FI, rdna::OP_SDWA] {
        let mut words = good.clone();
        words[2] = (words[2] & !0x1ff) | u32::from(extension);
        words.insert(3, 0);
        program(&words, Err("fill_proof_instruction_modifiers"));
    }
    for shift in 0..=64 {
        let mut words = good.clone();
        words[..2].copy_from_slice(&lshl_add(4, 8, 128 + shift, 256));
        program(&words, if shift < 32 { Ok(()) } else { Err("fill_proof_index_not_linear_thread_id") });
    }
    let mut words = good.clone();
    words[..2].copy_from_slice(&lshl_add(4, 4, 128 + 6, 256));
    program(&words, Err("fill_proof_index_not_linear_thread_id"));

    for &(_, name) in rdna::tables::MUBUF.iter().filter(|(_, n)| n.starts_with("buffer_store_format_")) {
        let mut words = good[..6].to_vec();
        words.extend(store(name, 4, 0, 0));
        words.push(ENDPGM);
        let normal = matches!(name, "buffer_store_format_x" | "buffer_store_format_xy"
            | "buffer_store_format_xyz" | "buffer_store_format_xyzw");
        program(&words, if normal { Ok(()) } else { Err("fill_proof_store_form") });
    }
    for (word, bit) in [(6, 0), (6, 11), (6, 12), (6, 13), (7, 24), (7, 31)] {
        let mut words = good.clone();
        words[word] ^= 1 << bit;
        program(&words, Err("fill_proof_store_form"));
    }
    for scalar_offset in 0..=255 {
        let mut words = good.clone();
        words[7] = (words[7] & 0x00ff_ffff) | (scalar_offset << 24);
        program(&words, if matches!(scalar_offset as u16, 128 | rdna::OP_NULL) {
            Ok(())
        } else {
            Err("fill_proof_store_form")
        });
    }
    for part in 0..4 {
        let mut words = good.clone();
        words[2 + part] = vop1_mov(part as u32, 128)[0];
        program(&words, Err("fill_proof_data_not_user_data"));
    }
    let mut words = good.clone();
    words[7] ^= 2 << 16;
    program(&words, Err("fill_proof_descriptor_not_user_data"));

    let shape = fillproof::prove(&insts(&good), 8).unwrap();
    let original = user(vsharp(BASE), [0; 4]);
    let mut dispatch = |user: &[u32], groups, local, whole, expected| {
        at.seq += 1;
        let mut trace = seal::Trace::<On>::new(&mut batch, Run::Fixture, Some(at), 0);
        let result = fillproof::dispatch_fill_evaluated(&shape, user, RSRC2, groups, local, whole, &mut trace);
        assert_eq!(result, fillproof::dispatch_fill(&shape, user, RSRC2, groups, local, whole));
        assert_eq!(result.map(|_| ()), expected, "user={user:x?} groups={groups:?} local={local:?} whole={whole}");
    };
    let groups = [16, 1, 1];
    let local = [64, 1, 1];
    for len in 0..=original.len() {
        dispatch(&original[..len], groups, local, true,
            if len < original.len() { Err(fillproof::why::USER_SHORT) } else { Ok(()) });
    }
    for selects in 0..=0xfff {
        let mut words = original.clone();
        words[3] = (words[3] & !0xfff) | selects;
        dispatch(&words, groups, local, true, if selects == 0xfac { Ok(()) } else { Err(fillproof::why::SWIZZLE) });
    }
    for mode in 0..4 {
        for thread_id in 0..=1 {
            let mut words = original.clone();
            words[1] |= mode << 30;
            words[3] |= thread_id << 23;
            // (Mode bit 0 is CACHE_SWIZZLE, word 1 bit 30: inert, Table 37 "swizzle texture cache TC L0 cache banks"; covdesc2v2, COVDESC-0034.)
            dispatch(&words, groups, local, true, if mode & 2 == 0 && thread_id == 0 { Ok(()) } else { Err(fillproof::why::ADDRESSING) });
        }
        let mut words = original.clone();
        words[3] = (words[3] & !(3 << 28)) | (mode << 28);
        dispatch(&words, groups, local, true, if mode <= 1 { Ok(()) } else { Err(fillproof::why::UNCHECKED) });
    }
    for (grid, block, whole) in [
        (groups, local, false), ([16, 2, 1], local, true), ([16, 1, 2], local, true),
        (groups, [64, 2, 1], true), (groups, [64, 1, 2], true), (groups, [63, 1, 1], true),
    ] {
        dispatch(&original, grid, block, whole, Err(fillproof::why::LAUNCH));
    }
    for component in 0..4 {
        let mut words = original.clone();
        words[4 + component] = u32::MAX;
        dispatch(&words, groups, local, true, Err(fillproof::why::COMPONENTS));
    }
    for count in [0, 1, 1024, u32::MAX] {
        for group_count in [0, 1, 16, u32::MAX] {
            let mut words = original.clone();
            words[2] = count;
            dispatch(&words, [group_count, 1, 1], local, true,
                if count == 0 || group_count == 0 { Err(fillproof::why::EMPTY) } else { Ok(()) });
        }
    }
    batch
}

struct SyntheticMemory(PathBuf);

impl SyntheticMemory {
    fn new() -> Self {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("fixcompc-unit-{}-{unique}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        let memory = Self(path);
        write(&memory.0, "test", &[TestFrame {
            flip: 1,
            display: display(),
            trace: Vec::new(),
            blocks: vec![(BASE, vec![0; BLOCK as usize])],
        }], Deflate::Zlib);
        memory
    }

    fn world(&self) -> Arc<Shared<Diagnostics>> {
        self.world_for()
    }

    fn world_for<D: ReplayDiagnostics>(&self) -> Arc<Shared<D>> {
        let host = Arc::new(FileHost::new(Arc::new(Save::open(&self.0).unwrap()), 0).unwrap());
        let arena = GpuArena::build(&host, 0).unwrap();
        let rec = VkRecorder::<PicturesOff, D::WriterFence>::with_writer_fences(arena.buffers(), arena.written.clone()).unwrap();
        let registry = Arc::new(SavedRegistry::unframed(host.clone(), Vec::new()));
        let mut state = D::start(&Default::default(), 0);
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            D::what_if(&mut state).prepare_fixcompc_fixture_offer();
        }
        Shared::new(World::with_diagnostics(arena, rec, Consumers::not_drawn_yet(), state, ()),
            host, 1, registry)
    }
}

impl Drop for SyntheticMemory {
    fn drop(&mut self) {
        for name in ["frame-0.blocks", "cmd-0.nftrace", "picture-0.png", "blocks.bin", "blocks.idx", "meta.txt"] {
            let _ = std::fs::remove_file(self.0.join(name));
        }
        let _ = std::fs::remove_dir(&self.0);
    }
}

fn set_packet(host: &QueueHost<Diagnostics, PicturesOff>, seq: &mut u64, opcode: u32) {
    *seq += 1;
    host.replay_cp_packet(Some((At { seq: *seq, ..AT }, opcode, true)));
}

fn take_events(world: &mut FixtureWorld) -> WitnessBatch {
    Diagnostics::what_if(&mut world.allwhy).take_fixcompc_fixture_events()
}

fn transfers_and_fences() -> Vec<WitnessBatch> {
    let _device = crate::gpu::native_frame::bindless::one_stream();
    crate::gpu::vk::init().expect("the native recorder needs a Vulkan device");
    let memory = SyntheticMemory::new();
    let shared = memory.world();
    let host = QueueHost::witness_host(shared.clone(), 0);
    let mut seq = 0;
    let src = BASE + 0x100;
    let dst = BASE + 0x200;
    let frame_space = BASE + 2 * BLOCK;
    let missing = BASE + 4 * BLOCK;
    let sentinel = host.rd32(BASE);
    set_packet(&host, &mut seq, op::COPY_DATA);
    assert!(host.check_read(src, 4, "fixture_stale_cpu"));
    set_packet(&host, &mut seq, op::DMA_DATA);
    host.copy(dst, src, 4);
    shared.written.add(src, src + 8);
    set_packet(&host, &mut seq, op::COPY_DATA);
    assert!(!host.check_read(src, 4, "fixture_stale_cpu"));
    set_packet(&host, &mut seq, op::DMA_DATA);
    host.copy(dst + 4, src, 4);
    assert!(shared.written.overlaps(dst + 4, dst + 8));

    for (from, to, bytes) in [
        (missing, dst, 4), (src, BASE + BLOCK - 4, 8), (src, src + 4, 8),
        (src, dst, 0), (src, missing, 0),
    ] {
        set_packet(&host, &mut seq, op::DMA_DATA);
        host.copy(to, from, bytes);
    }
    for residue in 0..4 {
        for (from, to, bytes) in [
            (src + residue, dst, 4), (src, dst + residue, 4), (src, dst, 4 + residue),
        ] {
            set_packet(&host, &mut seq, op::DMA_DATA);
            host.copy(to, from, bytes);
        }
        set_packet(&host, &mut seq, op::DMA_DATA);
        host.fill32(BASE + 0x300 + 8 * residue + residue, residue as u32, 1);
        set_packet(&host, &mut seq, op::WRITE_DATA);
        host.wr32(BASE + 0x400 + 8 * residue + residue, u32::MAX);
        shared.world().flush_pending();
    }
    for (addr, value, count) in [
        (frame_space, 0x1234_5678, 1), (frame_space + 4, u32::MAX, 1), (dst, 0, 0),
        (missing, 0, 0), (frame_space + BLOCK - 4, 0, 2),
    ] {
        set_packet(&host, &mut seq, op::DMA_DATA);
        host.fill32(addr, value, count);
    }
    set_packet(&host, &mut seq, op::DMA_DATA);
    host.copy(dst, frame_space, 4);
    set_packet(&host, &mut seq, op::DMA_DATA);
    host.copy(frame_space + BLOCK, src, 4);
    set_packet(&host, &mut seq, op::DMA_DATA);
    with_failures(&[Call::DeviceBuffer(arena_usage())], || host.fill32(missing + 4, 0, 1));

    let mut world = shared.world();
    assert_eq!(host.rd32(BASE), sentinel);
    assert!(world.holes.0.iter().any(|h| h.name == super::super::arena::ARENA_FRAME_SPACE_ALLOC));
    {
        let World { arena, allwhy, .. } = &mut *world;
        let mut trace = Diagnostics::what_if(allwhy).fixcompc_trace(Some(At { seq: seq + 1, ..AT }));
        let overflow = GuestRange { base: u64::MAX, len: 2 };
        assert!(arena.locate_cp(overflow, &mut trace).is_err());
        assert!(arena.cp_target_evaluated(overflow, Some(&seal::COPY_DESTINATION), &mut trace).is_err());
        assert!(arena.cp_target_evaluated(overflow, Some(&seal::CP_DESTINATION), &mut trace).is_err());
    }
    world.submit_wait().unwrap();
    let mut read = [0; 8];
    let buffer = world.arena.locate(GuestRange { base: frame_space, len: 8 }).unwrap();
    world.rec.read_back(buffer, &mut read).unwrap();
    assert_eq!(read, [0x78, 0x56, 0x34, 0x12, 255, 255, 255, 255]);
    let mut batches = vec![take_events(&mut world)];
    drop(world);
    drop(host);
    drop(shared);
    for (fault, expected) in [
        (Some(Call::CpEndCommand), "vk_end_failed"), (Some(Call::CpResetFence), "vk_submit_failed"),
        (Some(Call::CpSubmit), "vk_submit_failed"), (Some(Call::CpResetCommand), "vk_submit_failed"),
        (None, "vk_wait_failed"),
    ] {
        let shared = memory.world();
        let host = QueueHost::witness_host(shared.clone(), 0);
        set_packet(&host, &mut seq, op::DMA_DATA);
        host.fill32(BASE + 32, 42, 1);
        let mut world = shared.world();
        let result = if let Some(fault) = fault {
            with_failures(&[fault], || world.submit_wait())
        } else {
            world.rec.fail_next_cp_wait();
            world.submit_wait()
        };
        assert_eq!(result, Err(expected));
        batches.push(take_events(&mut world));
    }
    let mut pictures = WitnessBatch::default();
    for fault in [None, Some(Call::CpEndCommand), Some(Call::CpResetFence), Some(Call::CpSubmit), Some(Call::CpResetCommand)] {
        let mut trace = seal::Trace::<On>::new(&mut pictures, Run::Fixture, Some(AT), seal::device_offer());
        let mut read = || picture_fence_sealed(false, &mut trace, |_| {});
        let result = match fault {
            Some(fault) => with_failures(&[fault], read),
            None => read(),
        };
        assert_eq!(result.is_err(), fault.is_some());
    }
    let mut trace = seal::Trace::<On>::new(&mut pictures, Run::Fixture, Some(AT), seal::device_offer());
    assert_eq!(picture_fence_sealed(true, &mut trace, |_| {}), Err(String::from("vk_wait_failed")));
    batches.push(pictures);
    batches
}

const FILL_WORD_PREMISE: &str = "The accepted nonempty fill supplies vkCmdFillBuffer's uint32_t data argument.";
const OPERANDS: &[(&str, &str)] = &[("fixcompc", "operands")];

pub(crate) fn fill_word_proof() -> DomainProof<'static> {
    DomainProof {
        row: seal::FILL_WORD.row,
        direction: Direction::PassesForAll,
        predicate: "wifcomp.fixcompc.fill_word",
        branch: "wifcomp.fixcompc.fill_word.uint32",
        source: "Vulkan vkCmdFillBuffer data parameter",
        premises: FILL_WORD_PREMISE,
        classes: OPERANDS,
        exclusion: "Vulkan takes exactly uint32_t. For every bit pattern the native branch returns that same u32.",
        test: "fixcompc_fill_word_domain",
        executable: fill_word_domain,
        earlier_stop: None,
        stop_inputs: &[],
    }
}

fn fill_word_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != OPERANDS || premises != FILL_WORD_PREMISE {
        return false;
    }
    [0, 1, 0x8000_0000, u32::MAX].into_iter().chain((0..32).map(|bit| 1 << bit))
        .all(|word| fill_word_with(CpTransfer::Fill(word), &mut Evaluation::off()) == Some(word))
}

#[test]
fn fixcompc_fill_word_domain() {
    assert!(fill_word_domain(OPERANDS, FILL_WORD_PREMISE));
    assert!(!fill_word_domain(&[], FILL_WORD_PREMISE));
    assert!(!fill_word_domain(OPERANDS, "any-sized integer"));
    assert_eq!(std::mem::size_of::<seal::Trace<'_, rdna::seal::Off>>(), 0);
}
