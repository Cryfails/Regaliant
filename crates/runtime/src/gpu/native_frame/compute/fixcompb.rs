//! Inputs for the compute dispatch seal. All receipts come from the production entries.

use super::{dispatch_seal as seal, *};
use crate::gpu::native_frame::hostlife::{vk_lost, vk_lost_pair};
use rdna::analysis::{BackingReach, Prov, Ptr, Resource};
use rdna::seal::{Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

#[derive(Default)]
struct Cases {
    batch: WitnessBatch,
    sequence: u64,
}

impl Cases {
    fn next(&mut self, row: RowKey<'static>, provenance: Provenance) -> Evaluation<'_, On> {
        self.sequence += 1;
        let device_offer = match &provenance {
            Provenance::Device { offer, .. } => *offer,
            _ => 0,
        };
        Evaluation::begin(&mut self.batch, || Input {
            row,
            scenario: "dispatch",
            class: "input",
            occurrence: Occurrence {
                command: self.sequence,
                version: 0,
                generation: 0,
            },
            run: Run::Fixture,
            provenance,
            device_offer,
            specialization: "native compute",
        })
    }
}

const EXACT: Provenance = Provenance::Exact {
    facts: "explicit command or device report",
};

fn varied(domain: &'static str, representative: &'static str) -> Provenance {
    Provenance::Varied {
        domain,
        representative,
        preserved: "remaining dispatch operands held",
    }
}

fn premise(missing: &'static str) -> Provenance {
    Provenance::Premise {
        missing,
        preserved: "dispatch operands, order and guest mapping held",
    }
}

macro_rules! check {
    ($cases:expr, $row:ident, $kind:expr, $expected:expr, $call:ident($($arg:expr),* $(,)?)) => {{
        let on = seal::$call(&mut $cases.next(seal::$row, $kind), $($arg),*);
        let off = seal::$call(&mut Evaluation::off(), $($arg),*);
        assert_eq!(on, $expected, "{}", seal::$row.check);
        assert_eq!(off, on, "Off changed {}", seal::$row.check);
    }};
}


fn dispatch_packets(cases: &mut Cases) {
    use super::super::reader::{DISPATCH_PACKET, consume_dispatch_packet, decide_dispatch_packet};
    for predicated in [false, true] {
        for (indirect, words, unknown) in [
            (false, 0, false), (false, 1, false), (false, 2, false),
            (false, 3, false), (false, 4, false), (false, 5, false),
            (true, 0, false), (true, 1, false), (true, 2, false),
            (true, 2, true), (true, 3, false), (true, 3, true), (true, 4, false),
        ] {
            let payload = [4, 7, 13, 11, 9];
            let read = |i: u64| {
                assert!(i < words);
                payload[i as usize]
            };
            let mut on = cases.next(DISPATCH_PACKET, premise("packet payload"));
            let unknown = if unknown { 2 } else { 0 };
            let result = decide_dispatch_packet(&mut on, indirect, predicated, words, &read, unknown, 0x1000);
            let result = consume_dispatch_packet(&mut on, result);
            let mut off = Evaluation::off();
            let control = decide_dispatch_packet(&mut off, indirect, predicated, words, &read, unknown, 0x1000);
            let describe = |result: Result<DispatchPacket, &'static str>| {
                result.map(|packet| (packet.groups, packet.indirect, packet.initiator, packet.predicated))
            };
            assert_eq!(describe(result), describe(control));
            let expected = match (indirect, words, unknown) {
                (false, 4.., _) => Ok((Some([4, 7, 13]), None, 11, predicated)),
                (true, 3.., _) => Ok((None, Some(GuestRange { base: (7u64 << 32) | 4, len: 12 }), 13, predicated)),
                (true, 2, 2) => Err(refusal::SET_BASE_UNKNOWN),
                (true, 2, _) => Ok((None, Some(GuestRange { base: 0x1004, len: 12 }), 7, predicated)),
                _ => Err(refusal::PACKET_SHORT),
            };
            assert_eq!(describe(control), expected);
        }
    }
}

fn packet_and_geometry(cases: &mut Cases) {
    for predicated in [false, true] {
        check!(
            cases,
            PREDICATION,
            EXACT,
            !predicated,
            predication_allows(predicated)
        );
    }

    // The enable selector reads only COMPUTE_SHADER_EN and whether any
    // unknown bit is nonzero. Each of the 32 individual bits and each
    // enable value exercises the OR of all unknown bits.
    for bit in 0..32 {
        for enable in [0, INITIATOR_COMPUTE_SHADER_EN] {
            let init = (1u32 << bit) | enable;
            let executes =
                init & INITIATOR_COMPUTE_SHADER_EN != 0 || (1u32 << bit) & INITIATOR_KNOWN == 0;
            check!(cases, ENABLE, EXACT, executes, execute_shader(init));
            let unknown = init & !INITIATOR_KNOWN;
            let refusal =
                (unknown != 0).then_some((refusal::INITIATOR_BITS_UNKNOWN, Some(unknown)));
            check!(cases, INITIATOR, EXACT, refusal, check_initiator(init));
        }
    }
    check!(cases, ENABLE, EXACT, false, execute_shader(0));
    for count in 0..=31 {
        check!(
            cases,
            USER_SGPRS,
            varied("five-bit USER_SGPR count", "each encoding"),
            count <= 16,
            user_sgprs_fit(count)
        );
    }

    // The low 16 bits are never used by the partial-count decision. The
    // upper half is compared to zero, so zero and nonzero are equivalent
    // classes. Exercise every upper-half bit and both lower-half extremes.
    for partial in [0, u16::MAX].into_iter().chain((0..16).map(|i| 1 << i)) {
        for full in [0, u16::MAX] {
            let words = (u32::from(partial) << 16) | u32::from(full);
            check!(
                cases,
                PARTIAL,
                varied(
                    "zero or nonzero NUM_THREAD_PARTIAL",
                    "both low-half extremes"
                ),
                partial == 0,
                partial_count_is_clear(words)
            );
        }
    }
    let mut regs = Regs::new();
    for axis in 0..3 {
        regs.set(Space::Sh, REG_NUM_THREAD_X + axis, 1);
    }
    for enable in [0, INITIATOR_PARTIAL_TG_EN] {
        check!(
            cases,
            PARTIAL_ENABLE,
            varied("partial enable on all-clear counts", "both enable flags"),
            enable == 0,
            check_partial_enable(enable, &regs)
        );
    }

    for (dim, start, pass) in [
        (0, 0, true),
        (0, 1, false),
        (2, 1, true),
        (u32::MAX - 1, u32::MAX, false),
        (u32::MAX, u32::MAX, true),
    ] {
        check!(
            cases,
            PAST_END,
            varied("unsigned DIM versus START", "less, equal or greater"),
            pass,
            direct_axis_reaches_start(dim, start)
        );
    }
    // DMA/PM4 counts are unsigned. The launch uses local.max(1). Every
    // value of local has the zero-remainder class, and all local values
    // greater than one have the nonzero-remainder class.
    for local in 1..=u32::from(u16::MAX) {
        assert!(seal::direct_start_aligned(
            &mut Evaluation::off(),
            local,
            local
        ));
        assert!(seal::direct_whole_threads(
            &mut Evaluation::off(),
            local,
            local
        ));
        if local > 1 {
            assert!(!seal::direct_start_aligned(
                &mut Evaluation::off(),
                local - 1,
                local
            ));
            assert!(!seal::direct_whole_threads(
                &mut Evaluation::off(),
                local - 1,
                local
            ));
        }
    }
    for (operand, local, pass) in [
        (0, 3, true),
        (1, 1, true),
        (3, 3, true),
        (4, 3, false),
        (u32::MAX, 2, false),
        (u32::MAX, u32::from(u16::MAX), true),
    ] {
        let varied = varied(
            "START or DIM modulo the nonzero local size",
            "zero, exact, remainder and high endpoint",
        );
        check!(
            cases,
            ALIGNMENT,
            varied.clone(),
            pass,
            direct_start_aligned(operand, local)
        );
        check!(
            cases,
            WHOLE_THREADS,
            varied,
            pass,
            direct_whole_threads(operand, local)
        );
    }
    for (base, count, max, pass) in [
        (0, 1, 1, true),
        (1, 1, 2, true),
        (2, 1, 2, false),
        (1, 2, 2, false),
        (u32::MAX - 1, 1, u32::MAX, true),
        (u32::MAX - 1, 2, u32::MAX, false),
    ] {
        check!(
            cases,
            BASE,
            varied(
                "base and count against an offered limit",
                "both comparisons at equality and one beyond"
            ),
            pass,
            direct_base_fits(base, count, max)
        );
    }
    for zero in 0..8 {
        let groups = std::array::from_fn(|axis| u32::from(zero & (1 << axis) == 0));
        check!(
            cases,
            ZERO_WORK,
            varied(
                "zero/nonzero partition on all three dimensions",
                "all zero-axis masks"
            ),
            zero == 0,
            direct_count_nonzero(groups)
        );
        check!(
            cases,
            INDIRECT_START,
            varied(
                "zero/nonzero partition on all start registers",
                "all start-axis masks"
            ),
            if zero == 7 {
                Ok(())
            } else {
                Err(refusal::INDIRECT_DISPATCH_START_OFFSET)
            },
            check_indirect_start(groups)
        );
    }
}

struct Mapping {
    base: u64,
    bytes: [u8; 64],
    gpu: bool,
}

impl Mapping {
    fn bounds(&self, range: GuestRange) -> Option<std::ops::Range<usize>> {
        let start = usize::try_from(range.base.checked_sub(self.base)?).ok()?;
        let end = start.checked_add(usize::try_from(range.len).ok()?)?;
        self.bytes.get(start..end).map(|_| start..end)
    }
}

impl Arena for Mapping {
    fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
        let bounds = self
            .bounds(range)
            .ok_or(super::super::issue::seam::hole::ARENA_GAP)?;
        Ok(BufRef {
            buffer: vk::Buffer::null(),
            offset: bounds.start as u64,
            len: range.len,
        })
    }

    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let bounds = self
            .bounds(range)
            .ok_or(super::super::issue::seam::hole::ARENA_GAP)?;
        out.copy_from_slice(&self.bytes[bounds]);
        Ok(())
    }

    fn save_hole(&self, _: GuestRange) -> Option<&str> {
        None
    }

    fn gpu_written(&self, range: GuestRange) -> bool {
        self.gpu && self.bounds(range).is_some()
    }
}

fn guest_inputs(cases: &mut Cases) {
    let mut buffer = Mapping {
        base: 0x10000,
        bytes: [0; 64],
        gpu: false,
    };
    let origin = buffer.base;
    buffer.bytes[..8].copy_from_slice(&origin.to_le_bytes());
    let args = GuestRange {
        base: origin,
        len: 12,
    };
    let placed = buffer.locate(args).unwrap();
    let observed =
        seal::adopt_indirect_arguments(&mut cases.next(seal::INDIRECT_EXTENT, EXACT), placed);
    assert_eq!(
        (observed.buffer, observed.offset, observed.len),
        (placed.buffer, placed.offset, 12)
    );
    for base in [origin - 1, origin, origin + 52, origin + 53] {
        let range = GuestRange { base, len: 12 };
        let expected = buffer.locate(range);
        let mut eval = cases.next(
            seal::INDIRECT_PLACEMENT,
            premise("indirect argument placement"),
        );
        assert_eq!(
            seal::place_indirect(&mut eval, &buffer, range).map(|b| (b.offset, b.len)),
            expected.map(|b| (b.offset, b.len))
        );
        drop(eval);
        let mut eval = cases.next(
            seal::BUFFER_PLACE,
            premise("resource backing mapped at the command"),
        );
        assert_eq!(
            seal::locate_compute_buffer(&mut eval, &buffer, range).map(|b| (b.offset, b.len)),
            expected.map(|b| (b.offset, b.len))
        );
    }
    let mut unrun = Unrun::default();
    for (written, covered) in [
        (None, false),
        (
            Some(GuestRange {
                base: origin + 12,
                len: 4,
            }),
            false,
        ),
        (
            Some(GuestRange {
                base: origin + 8,
                len: 4,
            }),
            true,
        ),
    ] {
        if let Some(range) = written {
            unrun.note(range);
        }
        let book = super::super::issue::seam::UnrunBook::replay(&mut unrun);
        check!(
            cases,
            INDIRECT_WRITER,
            premise("indirect writer availability"),
            covered,
            check_indirect_writer(&book, args)
        );
    }
    let stale = RangeSet::default();
    let user = [origin as u32, 0];
    let read_pointer = Ptr::Mem(Box::new(Ptr::User(0)), 0);
    for gpu in [false, true] {
        buffer.gpu = gpu;
        let guest = Guest {
            arena: &buffer,
            stale: &stale,
            unrun: None,
            blanket: true,
            log: None,
            sub: None,
            lax: None,
            watch: (),
        };
        for ptr in [Ptr::User(0), Ptr::User(1), Ptr::Pc(0), read_pointer.clone()] {
            let mut eval = cases.next(
                seal::SCALAR_POINTER,
                premise("scalar pointer and its source address"),
            );
            let actual = seal::read_scalar_pointer(&mut eval, &guest, &ptr, &user, origin);
            assert_eq!(
                actual.map_err(|why| why.verdict),
                guest
                    .chain_ptr(&ptr, &user, origin)
                    .map_err(|why| why.verdict)
            );
        }
        for address in [origin, origin + 60, origin + 64] {
            let mut eval = cases.next(
                seal::SCALAR_WORD,
                premise("scalar load word at proved address"),
            );
            let actual = seal::read_scalar_word(&mut eval, &guest, address);
            assert_eq!(
                actual.map_err(|why| why.verdict),
                guest.word(address).map_err(|why| why.verdict)
            );
        }
        for prov in [
            Prov::Const(1),
            Prov::User(1),
            Prov::User(2),
            Prov::Mem(Ptr::User(0), 0),
            Prov::Mem(Ptr::User(0), 64),
        ] {
            let mut eval = cases.next(seal::DESCRIPTOR_WORD, premise("descriptor source dword"));
            let actual = seal::read_descriptor_word(&mut eval, &guest, &prov, &user, origin);
            drop(eval);
            let expected = guest.chain_prov(&prov, &user, origin);
            assert_eq!(actual.map_err(|why| why.verdict), expected.as_ref().map(Clone::clone).map_err(|why| why.verdict));
            let operands = [prov];
            let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
            let binding = read_compute_binding(&guest, &operands, &user, origin, &mut ShadowTrace::<false>::new(None, at), 0, ());
            let mut evaluation = cases.next(seal::DESCRIPTOR_BIND, premise("shader descriptor source words"));
            assert_eq!(seal::adopt_descriptor_binding(&mut evaluation, binding).map(|_| ()).map_err(|why| why.verdict),
                expected.map(|_| ()).map_err(|why| why.verdict));
        }
    }
}

fn resource(kind: ResKind, written: bool, read: bool, atomic: bool) -> Resource {
    Resource {
        kind,
        dwords: Vec::new(),
        written,
        read,
        atomic,
        formatted: false,
        table: None,
        extent: None,
        proven_extent: None,
        proven_index: 0,
        proven_voffset: 0,
        proven_soffset: 0,
        scalar: false,
    }
}

fn program(bindings: Vec<CsBinding>) -> CsProgram {
    CsProgram {
        object: ComputeObject {
            shader: vk::ShaderEXT::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            push: true,
            sgpr_pc: false,
            bindless: false,
            addresses: false,
            lod_stats: false,
            local_size: [1, 2, 3],
        },
        bindings,
        rsrc2: 6,
        rsrc1: 0,
        vgprs: Ok(rdna::vgprs::Extent {
            fixed: 0,
            relative: false,
        }),
        uses: Ok(reguse::Uses::default()),
        denorm32_left: false,
        partial_tail: false,
    }
}

fn store_and_resources(cases: &mut Cases) {
    let mut regs = Regs::new();
    let mut prog = program(Vec::new());
    for axis in 0..3 {
        regs.set(
            Space::Sh,
            REG_NUM_THREAD_X + axis as u32,
            prog.object.local_size[axis],
        );
    }
    for rsrc2 in [prog.rsrc2, 0] {
        regs.set(Space::Sh, REG_RSRC2, rsrc2);
        for local in [prog.object.local_size, [0; 3]] {
            check!(
                cases,
                HEADER_MATCH,
                varied(
                    "RSRC2 and XYZ local size equality",
                    "both tuple fields independently match or differ"
                ),
                rsrc2 == prog.rsrc2 && local == prog.object.local_size,
                check_store_header_match(local, &regs, &prog)
            );
        }
        check!(
            cases,
            HEADER_DECODE,
            varied(
                "NUM_THREAD_PARTIAL and header words",
                "all three exact local sizes"
            ),
            Ok(DispatchHeader {
                rsrc2,
                local: prog.object.local_size
            }),
            decode_store_header(&regs)
        );
        for axis in 0..3 {
            let index = REG_NUM_THREAD_X + axis as u32;
            regs.set(Space::Sh, index, 1 << 16);
            check!(
                cases,
                HEADER_DECODE,
                varied(
                    "NUM_THREAD_PARTIAL and header words",
                    "nonzero upper half on one axis"
                ),
                Err(refusal::PARTIAL_GROUP),
                decode_store_header(&regs)
            );
            regs.set(Space::Sh, index, prog.object.local_size[axis]);
        }
    }
    for order in [WaveOrder::Free, WaveOrder::AnyValid, WaveOrder::Refused] {
        for queue in [crate::gpu::GFX, 0] {
            check!(
                cases,
                GFX_ORDER,
                EXACT,
                order != WaveOrder::Refused || queue != crate::gpu::GFX,
                gfx_order_allowed(order, queue)
            );
        }
        for flag in [
            0,
            INITIATOR_ORDERED_APPEND_ENBL,
            INITIATOR_ORDERED_APPEND_MODE,
            INITIATOR_ORDERED_APPEND,
        ] {
            check!(
                cases,
                APPEND_ORDER,
                EXACT,
                order != WaveOrder::Refused || flag == 0,
                append_order_allowed(order, flag)
            );
        }
    }

    let mut plan = Plan::default();
    for dwords in [0, SGPR_BLOCK_MAX, SGPR_BLOCK_MAX + 1, u32::MAX] {
        check!(
            cases,
            SGPR_BLOCK,
            EXACT,
            dwords <= SGPR_BLOCK_MAX,
            plain_sgpr_block_fits(dwords)
        );
    }
    for (kind, binding) in [
        (ResKind::Buffer, BindKind::Buffer),
        (ResKind::Global, BindKind::Buffer),
        (ResKind::Sampler, BindKind::Sampler),
        (ResKind::Image, BindKind::Image),
        (ResKind::ImageTable, BindKind::ImageTable),
    ] {
        for written in [false, true] {
            plan.resources = vec![resource(kind, written, true, false)];
            for (reported, slot, writes) in [
                (binding, 0, written),
                (binding, 0, !written),
                (binding, 1, written),
            ] {
                prog.bindings = vec![CsBinding {
                    res: slot,
                    kind: reported,
                    writes,
                }];
                check!(
                    cases,
                    BINDING_COUNT,
                    EXACT,
                    slot == 0 && writes == written,
                    program_bindings_match(&plan, &prog)
                );
            }
            prog.bindings.clear();
            check!(
                cases,
                BINDING_COUNT,
                EXACT,
                false,
                program_bindings_match(&plan, &prog)
            );
        }
        for size in [None, Some(0), Some(4), Some(u64::MAX)] {
            let expected = size.ok_or(if kind == ResKind::Global {
                super::super::draw::refusal::BUFFER_UNBOUNDED_GLOBAL
            } else {
                super::super::draw::refusal::BUFFER_UNBOUNDED
            });
            check!(
                cases,
                BUFFER_SIZE,
                premise("bounded resource extent"),
                expected,
                require_buffer_size(size, kind)
            );
        }
    }

    let mut slots = ComputeSlots {
        sgpr: 0,
        res: Vec::new(),
        watchdog: None,
        bindings: 1,
    };
    let v = Vsharp::decode(&[0, 0, 0, 0]);
    for formatted in [false, true] {
        let own = buffer_spec_of_form(formatted);
        let other = buffer_spec_of_form(!formatted);
        for spec in [own, other] {
            check!(
                cases,
                BUFFER_SPEC,
                varied(
                    "raw and formatted resource representation",
                    "matching and different stored slot"
                ),
                spec == own,
                buffer_spec_matches(formatted, &v, spec)
            );
        }
    }
    slots.res.push(ResSlot {
        res: 3,
        binding: 1,
        spec: buffer_spec_of_form(false),
        unsupported: None,
        mips: false,
        address: false,
    });
    for index in [0, 3, 4] {
        let mut eval = cases.next(seal::RESOURCE_SLOT, premise("a recorded program binding"));
        assert_eq!(
            seal::lookup_resource_slot(&mut eval, &slots, index).map(|s| s.res),
            (index == 3).then_some(3)
        );
    }
    for written in [false, true] {
        for read in [false, true] {
            check!(
                cases,
                MIP_READ,
                EXACT,
                written && !read,
                storage_mips_write_only(&resource(ResKind::Image, written, read, false))
            );
        }
    }
    for base in 0..16 {
        for last in 0..16 {
            let t = Tsharp::decode(&[1, 0, 0, (9 << 28) | (last << 16) | (base << 12), 0, 0, 0, 0]);
            check!(
                cases,
                MIP_SPAN,
                varied("two four-bit T# mip fields", "all 256 encodings"),
                last >= base && last - base < tr::MIP_VIEWS,
                storage_mips_span_fits(&t)
            );
        }
    }
}

struct ReportedDevice {
    null_storage: bool,
    range: u64,
}
impl CsGpu for ReportedDevice {
    fn storage_align(&self) -> u64 {
        16
    }
    fn max_range(&self) -> u64 {
        self.range
    }
    fn null_storage(&self) -> bool {
        self.null_storage
    }
    fn upload(
        &mut self,
        _: vk::CommandBuffer,
        _: &[u32],
    ) -> Result<(vk::Buffer, u64), &'static str> {
        unreachable!()
    }
    fn dispatch(
        &mut self,
        _: vk::CommandBuffer,
        _: &ComputeObject,
        _: &[Desc],
        _: Launch,
    ) -> Result<(), &'static str> {
        unreachable!()
    }
    fn reset(&mut self) {}
    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        unreachable!()
    }
}

fn device_limits(cases: &mut Cases) {
    for null_storage in [false, true] {
        for range in [0, 1, 16, u64::MAX] {
            let gpu = ReportedDevice {
                null_storage,
                range,
            };
            for storage in [false, true] {
                check!(
                    cases,
                    STORAGE_NULL,
                    EXACT,
                    !storage || null_storage,
                    storage_null_available(storage, &gpu)
                );
                for len in [1, range.max(1), range.saturating_add(1).max(1), u64::MAX] {
                    check!(
                        cases,
                        STORAGE_EXTENT,
                        EXACT,
                        !storage || len <= range,
                        storage_range_fits(storage, len, &gpu)
                    );
                }
            }
        }
    }
    let over = Err("buffer_over_device_range");
    for (offset, len, align, max, expected) in [
        (0, 1, 4, 1, Ok((0, 1, 0))),
        (3, 1, 4, 4, Ok((0, 4, 3))),
        (3, 1, 4, 3, over),
        (0, 0, 4, 0, over),
        (1, u64::MAX, 4, u64::MAX, over),
        (1 << 32, 1, 1 << 33, u64::MAX, over),
        (u64::MAX, 1, 1, u64::MAX, over),
    ] {
        check!(
            cases,
            STORAGE_WINDOW,
            EXACT,
            expected,
            place_storage_window(offset, len, align, max, ())
        );
    }
}

pub(crate) fn fixcompb_fixture_batch() -> WitnessBatch {
    let mut cases = Cases::default();
    dispatch_packets(&mut cases);
    packet_and_geometry(&mut cases);
    guest_inputs(&mut cases);
    store_and_resources(&mut cases);
    device_limits(&mut cases);
    contents_and_store_routes(&mut cases);
    backing_interval(&mut cases);
    overwrite_operands(&mut cases);
    register_domains(&mut cases);
    partial_tail_inputs(&mut cases);
    program_use_inputs(&mut cases);
    proof_operands(&mut cases);
    native_sampler_inputs(&mut cases);
    native_recording_inputs(&mut cases);
    launch_recording_inputs(&mut cases);
    table_reader_inputs(&mut cases);
    cases.batch
}

/// The partial last thread group rows (covcomp2): `partial_tail_of` for every field form (PARTIAL_TG_EN with every kind of count, thread dimensions,
/// both, neither, a direct and an indirect launch) and `partial_tail_program` for every program form.
fn partial_tail_inputs(cases: &mut Cases) {
    use super::super::regs::PartialTail;
    let full = [8u32, 4, 2];
    let words = |half: [u32; 3]| -> [u32; 3] { std::array::from_fn(|k| (half[k] << 16) | full[k]) };
    let (en, thread) = (INITIATOR_PARTIAL_TG_EN, INITIATOR_USE_THREAD_DIMENSIONS);
    let tail = |counts: [u32; 3], inert_count: bool| Ok(PartialTail { counts, inert_count, ..Default::default() });
    let indirect_dims = |counts: [u32; 3], inert_count: bool| Ok(PartialTail { counts, inert_count, indirect_dims: true, ..Default::default() });
    // PARTIAL_TG_EN with a count of 0 on an axis: the last group of that axis has no threads (covcomp4).
    let empty = |counts: [u32; 3], empty_last: [bool; 3]| Ok(PartialTail { counts, empty_last, ..Default::default() });
    let groups = Some([3, 2, 1]);
    let dim = Some([19, 4, 3]);
    let domain = || varied("PARTIAL_TG_EN, USE_THREAD_DIMENSIONS and the NUM_THREAD_PARTIAL halves", "each form");
    for (initiator, half, dim_in, expected) in [
        // PARTIAL_TG_EN clear: the halves are not read.
        (0, [0, 0, 0], groups, tail([0; 3], false)),
        (0, [8, 4, 2], groups, tail([0; 3], false)),
        (0, [5, 0, 0], groups, tail([0; 3], true)),
        (0, [9, 4, 2], groups, tail([0; 3], true)),
        // PARTIAL_TG_EN set: every axis 1 to its full count.
        (en, [8, 4, 2], groups, tail([0; 3], false)),
        (en, [3, 4, 2], groups, tail([3, 0, 0], false)),
        (en, [8, 1, 1], groups, tail([0, 1, 1], false)),
        (en, [7, 3, 1], groups, tail([7, 3, 1], false)),
        (en, [0, 0, 0], groups, empty([0; 3], [true; 3])),
        (en, [3, 0, 2], groups, empty([3, 0, 0], [false, true, false])),
        (en, [0, 4, 2], groups, empty([0; 3], [true, false, false])),
        (en, [9, 4, 2], groups, Err(refusal::PARTIAL_GROUP)),
        (en, [8, 5, 2], groups, Err(refusal::PARTIAL_GROUP)),
        // An indirect launch (no CPU dimensions): PARTIAL_TG_EN counts apply to its last groups, on the device (covcomp3).
        (en, [3, 4, 2], None, tail([3, 0, 0], false)),
        (en, [8, 4, 2], None, tail([0; 3], false)),
        (en, [0, 0, 0], None, empty([0; 3], [true; 3])),
        (en, [3, 0, 2], None, empty([3, 0, 0], [false, true, false])),
        (en, [9, 4, 2], None, Err(refusal::PARTIAL_GROUP)),
        // The dimensions in threads: the remainder of each axis is the last group's count.
        (thread, [0, 0, 0], dim, tail([3, 0, 1], false)),
        (thread, [0, 0, 0], Some([16, 8, 4]), tail([0; 3], false)),
        // Thread dimensions on an indirect launch: the device makes the counts (the dimensions are GPU memory).
        // (With PARTIAL_TG_EN too the dimension decides: the registers' counts are not read, whatever they are.)
        (thread, [0, 0, 0], None, indirect_dims([0; 3], false)),
        (thread | en, [3, 4, 1], None, indirect_dims([0; 3], false)),
        (thread | en, [8, 4, 2], None, indirect_dims([0; 3], false)),
        (thread | en, [0, 0, 0], None, indirect_dims([0; 3], false)),
        (thread | en, [9, 0, 7], None, indirect_dims([0; 3], false)),
        (thread, [5, 0, 0], None, indirect_dims([0; 3], true)),
        (thread | en, [3, 4, 1], dim, tail([3, 0, 1], false)),
        (thread | en, [4, 4, 1], dim, tail([3, 0, 1], false)),
        (thread | en, [0, 0, 0], dim, tail([3, 0, 1], false)),
        (thread | en, [9, 0, 7], dim, tail([3, 0, 1], false)),
        (thread, [5, 0, 0], dim, tail([3, 0, 1], true)),
        (thread, [5, 0, 0], Some([16, 8, 4]), tail([0; 3], true)),
    ] {
        check!(cases, PARTIAL_TAIL, domain(), expected, partial_tail_of(initiator, words(half), dim_in));
    }
    let mut masked = program(Vec::new());
    masked.partial_tail = true;
    let unmasked = program(Vec::new());
    let mut lanes = masked.clone();
    lanes.uses = Ok(reguse::Uses { lane_layout: true, ..Default::default() });
    let mut one_thread = unmasked.clone();
    one_thread.object.local_size = [1; 3];
    let mut size_word = masked.clone();
    size_word.rsrc2 |= super::dispatch_seal::RSRC2_TG_SIZE_EN;
    let mut unscanned = masked.clone();
    unscanned.uses = Err("program_use_decode_failed");
    let whole = PartialTail::default();
    let some = PartialTail { counts: [3, 0, 0], ..Default::default() };
    let indirect_tail = PartialTail { indirect_dims: true, ..Default::default() };
    for (tail, prog, expected) in [
        (whole, &unmasked, None),
        (some, &masked, None),
        (some, &unmasked, Some((refusal::PARTIAL_TAIL_MODULE_UNMASKED, 0))),
        // Lane-layout programs and thread-group size words are taken: the module makes the tail group's lanes and size word (covcomp3).
        (some, &lanes, None),
        (some, &size_word, None),
        (some, &one_thread, None),
        (indirect_tail, &masked, None),
        (indirect_tail, &unmasked, Some((refusal::PARTIAL_TAIL_MODULE_UNMASKED, 0))),
        (indirect_tail, &one_thread, None),
        (some, &unscanned, Some(("program_use_decode_failed", 0))),
    ] {
        check!(cases, PARTIAL_PROGRAM, varied("the program's partial-group form", "each form"), expected, partial_tail_program(&tail, prog));
    }
}

/// The program-use rows (covcomp3): `program_use` for every field that depends on what the program's code can see (PRIV, FWD_PROGRESS, SCRATCH_EN,
/// SHARED_VGPR_CNT) and a trap temporary read, with a program that sees it, one that does not, and one the scan could not read.
fn program_use_inputs(cases: &mut Cases) {
    let field = |name: &str| *FIELDS.iter().find(|f| f.name == name).expect("a ProgramUse field");
    let regs_with = |names: &[&str]| {
        let mut regs = Regs::new();
        for name in names {
            let f = field(name);
            regs.set(Space::Sh, f.index, regs.get(Space::Sh, f.index) | 1 << f.lo);
        }
        regs
    };
    let (priv_f, fwd, scratch, shared) = ("COMPUTE_PGM_RSRC1.PRIV", "COMPUTE_PGM_RSRC1.FWD_PROGRESS", "COMPUTE_PGM_RSRC2.SCRATCH_EN", "COMPUTE_PGM_RSRC3.SHARED_VGPR_CNT");
    let with_uses = |uses: reguse::Uses| {
        let mut p = program(Vec::new());
        p.uses = Ok(uses);
        p
    };
    let blind = with_uses(reguse::Uses::default());
    let mut unscanned = blind.clone();
    unscanned.uses = Err("program_use_decode_failed");
    let mut relative = blind.clone();
    relative.vgprs = Ok(rdna::vgprs::Extent { fixed: 0, relative: true });
    let at = |name: &str| field(name).address();
    let domain = || varied("PRIV, FWD_PROGRESS, SCRATCH_EN, SHARED_VGPR_CNT and the program's use of them", "each form");
    let all = regs_with(&[priv_f, fwd, scratch, shared]);
    let ttmp_read = with_uses(reguse::Uses { ttmp_read: true, names_ttmp: true, ..Default::default() });
    let names_ttmp = with_uses(reguse::Uses { names_ttmp: true, ..Default::default() });
    let hw_state = with_uses(reguse::Uses { reads_hw_state: true, ..Default::default() });
    let looping = with_uses(reguse::Uses { memory_read_loop: true, ..Default::default() });
    let scratchy = with_uses(reguse::Uses { scratch_touched: true, ..Default::default() });
    for (regs, prog, expected) in [
        // Nothing set: the saved frames' words, no code is read.
        (Regs::new(), &blind, None),
        (Regs::new(), &looping, None),
        // A trap temporary read is refused whatever PRIV says.
        (Regs::new(), &ttmp_read, Some((refusal::TTMP_READ_UNPRIVILEGED, at(priv_f)))),
        (regs_with(&[priv_f]), &ttmp_read, Some((refusal::TTMP_READ_UNPRIVILEGED, at(priv_f)))),
        // PRIV.
        (regs_with(&[priv_f]), &blind, None),
        (regs_with(&[priv_f]), &names_ttmp, Some((refusal::PRIV_TRAP_HANDLER_MODE, at(priv_f)))),
        (regs_with(&[priv_f]), &hw_state, Some((refusal::PRIV_TRAP_HANDLER_MODE, at(priv_f)))),
        (regs_with(&[priv_f]), &unscanned, Some(("program_use_decode_failed", at(priv_f)))),
        // FWD_PROGRESS.
        (regs_with(&[fwd]), &blind, None),
        (regs_with(&[fwd]), &looping, Some((refusal::FWD_PROGRESS_MEMORY_READ_LOOP, at(fwd)))),
        (regs_with(&[fwd]), &unscanned, Some(("program_use_decode_failed", at(fwd)))),
        // SCRATCH_EN.
        (regs_with(&[scratch]), &blind, None),
        (regs_with(&[scratch]), &scratchy, Some((refusal::SCRATCH_OFFSET_READ, at(scratch)))),
        (regs_with(&[scratch]), &unscanned, Some(("program_use_decode_failed", at(scratch)))),
        // SHARED_VGPR_CNT: reachable when the scan of the VGPRs cannot show it is not.
        (regs_with(&[shared]), &blind, None),
        (regs_with(&[shared]), &relative, Some((refusal::SHARED_VGPR_REACHABLE, at(shared)))),
        // Every field set, a program that sees none of them.
        (all, &blind, None),
    ] {
        check!(cases, PROGRAM_USE, domain(), expected, program_use(&regs, prog));
    }
}

fn contents_and_store_routes(cases: &mut Cases) {
    use crate::gpu::native_pass::direct::store::compute::{
        self as stored, ComputeCapture, ComputeIndex,
    };

    fn insert(
        index: &mut ComputeIndex,
        code: &[u32],
        local: [u32; 3],
        specs: &[ResSpec],
    ) -> ComputeId {
        let capture = ComputeCapture::from_dispatch_registers(code, RSRC1, RSRC2, local).unwrap();
        let native = stored::lower_in(&capture, true, Some(specs), false).unwrap();
        let record = native.program.id();
        index.insert(&native.program, &native.resources).unwrap();
        index.set_recipe(record, &native.recipe).unwrap();
        index.set_object(
            record,
            ComputeObject {
                local_size: local,
                ..program(Vec::new()).object
            },
        );
        ComputeId {
            cs: NonZeroU64::new(capture.code_hash).unwrap(),
            spec: ComputeSpec { wave64: true },
        }
    }

    const RSRC1: u32 = (192 << 12) | (1 << 21) | (1 << 30);
    const RSRC2: u32 = (2 << 1) | (1 << 7);
    const END: u32 = 0xbf81_0000;
    const READ_BUFFER: [u32; 9] = [
        0xf4080100, 0xfa000000, 0xf4000200, 0xfa000010, 0xbf8cc07f, 0xe0301000, 0x80010100,
        0x7e040208, END,
    ];
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut indexed = ComputeIndex::new();
    let local = [64, 1, 1];
    let id = insert(&mut indexed, &[END], local, &[]);
    {
        let mut eval = cases.next(
            seal::STORE_ID,
            premise("registered program with a store manifest"),
        );
        assert!(seal::lookup_store_id(&mut eval, &indexed, &id).is_ok());
    }
    let slots = {
        let mut eval = cases.next(
            seal::STORE_SLOTS,
            premise("matching strict program and manifest"),
        );
        seal::lookup_store_slots(&mut eval, &indexed, None, None, None, &id).unwrap()
    };
    {
        let mut eval = cases.next(
            seal::STORE_SLOTS,
            premise("lax program manifest selected by the dispatch"),
        );
        let lax = LaxProgram {
            program: program(Vec::new()),
            slots: slots.clone(),
            forms: Vec::new(),
        };
        assert_eq!(
            seal::lookup_store_slots(&mut eval, &indexed, Some(&lax), None, None, &id),
            Ok(slots)
        );
    }

    insert(&mut indexed, &[END], [2, 1, 1], &[]);
    {
        let mut eval = cases.next(
            seal::STORE_ID,
            premise("several stored headers for the registered program"),
        );
        assert_eq!(
            seal::lookup_store_id(&mut eval, &indexed, &id).unwrap_err(),
            refusal::STORE_HEADER_AMBIGUOUS
        );
    }
    for (x, pass) in [(64, true), (2, true), (3, false)] {
        let header = DispatchHeader {
            rsrc2: RSRC2,
            local: [x, 1, 1],
        };
        let mut eval = cases.next(
            seal::STORE_HEADER,
            premise("dispatch header standing in for unavailable program facts"),
        );
        assert_eq!(
            seal::lookup_store_header(&mut eval, &indexed, &id, &header).is_ok(),
            pass
        );
        drop(eval);
        let mut eval = cases.next(seal::STORE_SLOTS, premise("header's slot manifest"));
        assert_eq!(
            seal::lookup_store_slots(&mut eval, &indexed, None, None, Some(&header), &id).is_ok(),
            pass
        );
    }

    let own = buffer_spec_of_form(false);
    let other = ResSpec::Buffer {
        format: 1,
        dst_sel: 0,
    };
    let buffer = insert(&mut indexed, &READ_BUFFER, local, &[own]);
    insert(&mut indexed, &READ_BUFFER, local, &[other]);
    {
        let mut eval = cases.next(
            seal::STORE_ID,
            premise("several stored resource specs for the registered program"),
        );
        assert_eq!(
            seal::lookup_store_id(&mut eval, &indexed, &buffer).unwrap_err(),
            refusal::STORE_SPEC_AMBIGUOUS
        );
    }
    for (spec, pass) in [
        (Some(own), true),
        (Some(other), true),
        (None, false),
        (Some(buffer_spec_of_form(true)), false),
    ] {
        let mut eval = cases.next(
            seal::STORE_SPEC_LOOKUP,
            premise("resource specialization from the command's descriptor"),
        );
        assert_eq!(
            seal::lookup_store_specs(&mut eval, &indexed, &buffer, &[spec], false).is_ok(),
            pass
        );
        drop(eval);
        let mut eval = cases.next(
            seal::STORE_SLOTS,
            premise("resource specialization's slot manifest"),
        );
        assert_eq!(
            seal::lookup_store_slots(
                &mut eval,
                &indexed,
                None,
                Some((&[spec], false)),
                None,
                &buffer
            )
            .is_ok(),
            pass
        );
    }
    {
        let mut eval = cases.next(
            seal::STORE_ID,
            premise("registered program missing from the strict manifest"),
        );
        assert_eq!(
            seal::lookup_store_id(&mut eval, &NoComputeStore, &id).unwrap_err(),
            refusal::STORE_MISS
        );
    }

    let mut mapping = Mapping {
        base: 0x10000,
        bytes: [0; 64],
        gpu: false,
    };
    mapping.bytes[..4].copy_from_slice(&END.to_le_bytes());
    let origin = mapping.base;
    let mut regs = Regs::new();
    regs.set(Space::Sh, REG_PGM_LO, (origin >> 8) as u32);
    regs.set(Space::Sh, REG_RSRC2, RSRC2);
    for (axis, size) in local.into_iter().enumerate() {
        regs.set(Space::Sh, REG_NUM_THREAD_X + axis as u32, size);
    }
    let at = At {
        queue: 0,
        submit: 1,
        packet: 0x200,
        seq: 2,
    };
    let mut compute = SeamCompute::new(
        Arc::new(indexed),
        Box::new(ReportedDevice {
            null_storage: true,
            range: 64,
        }),
    );
    for (hash, pass) in [
        (id.cs.get(), true),
        (buffer.cs.get(), false),
        (id.cs.get(), true),
    ] {
        let mut eval = cases.next(
            seal::STORE_PLAN,
            premise("registered code at the dispatch's program address"),
        );
        let plan = seal::adopt_compute_plan(
            &mut eval,
            &mut compute,
            &mapping,
            hash,
            origin,
            RSRC2,
            tid_seeds(&regs),
        );
        assert_eq!(plan.is_ok(), pass);
        drop(eval);
        let mut eval = cases.next(
            seal::STORE_SPECS,
            premise("resource words for the dispatch's store lookup"),
        );
        let specs =
            seal::adopt_dispatch_specs(&mut eval, &mut compute, &mapping, None, &at, &regs, hash);
        assert_eq!(specs.is_ok(), pass);
    }
}

fn backing_interval(cases: &mut Cases) {
    use super::super::ranges::{RecordedBindings, TableBackings};
    let arena = Mapping {
        base: 0x10000,
        bytes: [0; 64],
        gpu: false,
    };
    let stale = RangeSet::default();
    let guest = Guest {
        arena: &arena,
        stale: &stale,
        unrun: None,
        blanket: true,
        log: None,
        sub: None,
        lax: None,
        watch: (),
    };
    let mut backing = resource(ResKind::Buffer, false, true, false);
    backing.dwords = [arena.base as u32, 0, 64, 3 << 28]
        .into_iter()
        .map(Prov::Const)
        .collect();
    let mut plan = Plan::default();
    plan.resources.push(backing);
    plan.table_siblings.push((0, BackingReach::End(32)));
    let recorded = RecordedBindings::new(&plan);
    let view = recorded
        .target(&guest, &[], &[], arena.base, arena.base)
        .expect("recorded 64-byte V#");
    let mut fold = TableBackings::new(&plan);
    fold.declare(0, arena.base, 0, view);
    for (bias, expected) in [
        (0, Ok(Some(Some(32)))),
        (32, Ok(Some(Some(64)))),
        (64, Err("buffer_access_outside_binding")),
    ] {
        fold.include(0, bias, 1);
        check!(
            cases,
            RESOURCE_BACKING,
            premise("independent V# backing declaration"),
            expected,
            require_resource_backing(&fold, 0)
        );
    }
    let mut unrun = Unrun::default();
    for (writer_len, expected) in [(0, false), (4, true)] {
        let range = GuestRange {
            base: arena.base,
            len: 4,
        };
        unrun.note(GuestRange {
            base: range.base,
            len: writer_len,
        });
        let book = super::super::issue::seam::UnrunBook::replay(&mut unrun);
        check!(
            cases,
            BUFFER_WRITER,
            premise("the preceding writer's effect on the placed read interval"),
            expected,
            check_buffer_writer(&book, range)
        );
    }
}

fn overwrite_operands(cases: &mut Cases) {
    use super::super::storeproof::{Grid, Level, Slice, StoreShape};
    let shape = StoreShape {
        x: Grid {
            axis: 0,
            shift: 1,
            bound: None,
        },
        y: None,
        slice: Slice::Plane,
        level: Level::Base,
    };
    let stores = Ok(vec![shape]);
    let refused = Err("store_proof_branch");
    for kind in [
        ResKind::Buffer,
        ResKind::Image,
        ResKind::ImageTable,
        ResKind::Global,
        ResKind::Sampler,
    ] {
        for flags in 0..8 {
            let res = resource(kind, flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
            check!(
                cases,
                OVERWRITE_WRITE_ONLY,
                EXACT,
                kind == ResKind::Image && flags == 1,
                overwrite_write_only(&res)
            );
        }
    }
    for shapes in [None, Some(&refused), Some(&stores)] {
        let mut eval = cases.next(seal::OVERWRITE_SHAPE, EXACT);
        let usable = seal::overwrite_shapes(&mut eval, shapes);
        assert_eq!(usable.is_some(), shapes.is_some_and(Result::is_ok));
        drop(eval);
        let mut eval = cases.next(seal::OVERWRITE_ELIGIBLE, EXACT);
        assert_eq!(
            seal::overwrite_eligibility(&mut eval, usable).is_some(),
            usable.is_some()
        );
        drop(eval);
        for whole in [false, true] {
            let launch = overwrite::Launch {
                user: &[],
                groups: [4, 1, 1],
                local: [2, 1, 1],
                whole_groups: whole,
            };
            if usable.is_some() {
                check!(
                    cases,
                    OVERWRITE_WHOLE,
                    EXACT,
                    whole,
                    overwrite_whole_launch(&launch)
                );
            }
            for row in [seal::OVERWRITE_ARM, seal::OVERWRITE_DONE] {
                let mut eval = cases.next(row, EXACT);
                let adopted = seal::overwrite_notification(&mut eval, usable, whole);
                assert_eq!(adopted.is_some(), usable.is_some() && whole);
            }
        }
    }
    for store_level in 0..16 {
        for view_level in 0..16 {
            check!(
                cases,
                OVERWRITE_RECTANGLES,
                varied(
                    "two four-bit mip indices",
                    "all matching and mismatching pairs"
                ),
                store_level == view_level,
                overwrite_matches_level(store_level, view_level)
            );
        }
    }
}

fn register_domains(cases: &mut Cases) {
    let mut prog = program(Vec::new());
    let mut regs = Regs::new();
    // The rules `Undefined` and `Unmodeled` are kept for any field a source leaves open or defines and nothing models; no field of the
    // table holds them now (every compute field has its rule), so each is exercised on a stand-in field of COMPUTE_VMID, whose real rule
    // (`WaveOnly`) no dispatch reads: the sealed branches keep their cases.
    let stand_ins = [
        Field { row: "stand-in", name: "stand-in Undefined field", space: Space::Sh, index: 0x214, lo: 0, bits: 4, rule: FieldRule::Undefined, why: "" },
        Field { row: "stand-in", name: "stand-in Unmodeled field", space: Space::Sh, index: 0x214, lo: 0, bits: 4, rule: FieldRule::Unmodeled(1), why: "" },
    ];
    let fields: Vec<Field> = FIELDS.iter().chain(stand_ins.iter()).filter(|f| f.space == Space::Sh).copied().collect();
    for f in fields.iter() {
        let max = f.mask() >> f.lo;
        // Field rules read only the comparison listed in FIELDS. The named
        // threshold and its adjacent encodings exhaust each ordering class.
        let center = match f.rule {
            FieldRule::AtMost(v) | FieldRule::Unmodeled(v) => v,
            FieldRule::Program => (prog.rsrc1 & f.mask()) >> f.lo,
            _ => 0,
        };
        for field in [
            0,
            max.min(1),
            center.saturating_sub(1),
            center,
            center.saturating_add(1).min(max),
            max,
        ] {
            for trap in [0, rdna::translate::RSRC2_TRAP_PRESENT] {
                regs.set(Space::Sh, REG_RSRC2, trap);
                let word = (regs.get(Space::Sh, f.index) & !f.mask()) | (field << f.lo);
                regs.set(Space::Sh, f.index, word);
                let expected = field_refusal(&regs, f, Some(&prog));
                check!(
                    cases,
                    REGISTER_FIELD,
                    varied(
                        "SH register FIELDS, value width and trap dependency",
                        f.name
                    ),
                    expected,
                    check_compute_field(&regs, f, Some(&prog))
                );
                let detailed = FIELDS
                    .iter()
                    .filter(|f| f.space == Space::Sh)
                    .find_map(|f| field_refusal(&regs, f, Some(&prog)))
                    .or_else(|| {
                        vgpr_refusal(
                            regs.get(Space::Sh, REG_RSRC1) & checks().vgpr_mask,
                            &prog,
                            true,
                        )
                    });
                assert_eq!(registers_refusal(&regs, &prog, true), detailed);
                regs.set(Space::Sh, f.index, word & !f.mask());
            }
        }
    }
    for wave64 in [false, true] {
        for field in 0..=rdna::vgprs::FIELD_MASK {
            let allocated = rdna::vgprs::Allocation::of_field(field, wave64).allocated;
            for (fixed, relative, store_field, expected) in [
                (allocated, false, field, None),
                (
                    allocated + 1,
                    false,
                    field,
                    Some((refusal::VGPR_BEYOND_ALLOCATION, 0xB848)),
                ),
                (allocated, true, field, None),
                (
                    allocated,
                    true,
                    field ^ 1,
                    Some((refusal::VGPR_ALLOCATION_DIFFERS, 0xB848)),
                ),
            ] {
                prog.vgprs = Ok(rdna::vgprs::Extent { fixed, relative });
                prog.rsrc1 = store_field;
                check!(
                    cases,
                    REGISTER_VGPR,
                    varied(
                        "allocation encodings, wave32/64 and M0-relative extent",
                        "field and extent boundary"
                    ),
                    expected,
                    check_compute_vgpr(field, &prog, wave64)
                );
            }
        }
    }
    // A saved record may retain the named refusal from the native program
    // extent pass, before an allocation is compared.
    prog.vgprs = Err("vgpr_extent_unproved");
    check!(
        cases,
        REGISTER_VGPR,
        varied(
            "registered program VGPR extent",
            "unavailable extent result"
        ),
        Some(("vgpr_extent_unproved", 0xB848)),
        check_compute_vgpr(0, &prog, false)
    );
}

fn proof_operands(cases: &mut Cases) {
    use super::super::{copyproof, fillproof};
    let fill = fillproof::prove(&fillproof::insts(&fillproof::kernel(6)), 8);
    let fill_refused = fillproof::prove(&fillproof::insts(&[fillproof::ENDPGM]), 8);
    for proof in [&fill, &fill_refused] {
        check!(
            cases,
            FILL_SHAPE,
            EXACT,
            proof.as_ref().ok(),
            use_fill_shape(proof)
        );
    }
    let shape = fill.as_ref().expect("linear fill kernel");
    let user = fillproof::user(fillproof::vsharp(0x1000_0000), [0; 4]);
    for (local, pass) in [([64, 1, 1], true), ([32, 1, 1], false)] {
        let mut eval = cases.next(
            seal::FILL_LAUNCH,
            premise("known fill descriptor and direct launch size"),
        );
        let observed = seal::prove_fill_launch(
            &mut eval,
            shape,
            &user,
            fillproof::RSRC2,
            [1, 1, 1],
            local,
            true,
        );
        assert_eq!(observed.is_ok(), pass);
        let strict =
            fillproof::dispatch_fill(shape, &user, fillproof::RSRC2, [1, 1, 1], local, true);
        assert_eq!(
            observed.map(|f| (f.range, f.word)),
            strict.map(|f| (f.range, f.word))
        );
    }

    // RDNA2 ISA Table 31 MUBUF: one indexed dword load and store, the
    // two user-data V#s select distinct ranges. VGPR0 is the thread index.
    let encode = |opcode, descriptor: u32| {
        let op = rdna::tables::MUBUF
            .iter()
            .find(|(_, name)| *name == opcode)
            .unwrap()
            .0;
        [
            0xe000_2000 | u32::from(op) << 18,
            (128 << 24) | (descriptor << 16) | (4 << 8),
        ]
    };
    let [l0, l1] = encode("buffer_load_dword", 0);
    let [s0, s1] = encode("buffer_store_dword", 1);
    let code = rdna::decode_program(&[l0, l1, 0xbf8c_0000, s0, s1, fillproof::ENDPGM]).unwrap();
    let copy = copyproof::prove(&code, 8);
    let copy_refused = copyproof::prove(&fillproof::insts(&[fillproof::ENDPGM]), 8);
    for (proof, pass) in [(&copy, true), (&copy_refused, false)] {
        let mut eval = cases.next(seal::COPY_SHAPE, EXACT);
        assert_eq!(seal::use_copy_shape(&mut eval, proof).is_some(), pass);
    }
    let shape = copy.as_ref().unwrap();
    let user = [
        0x1000_0000,
        4 << 16,
        4,
        3 << 28,
        0x2000_0000,
        4 << 16,
        4,
        3 << 28,
    ];
    for whole in [true, false] {
        let mut eval = cases.next(
            seal::COPY_LAUNCH,
            premise("known source, destination and native copy launch"),
        );
        let read = |address| Ok(address as u32);
        let observed = seal::prove_copy_launch(
            &mut eval,
            shape,
            &user,
            fillproof::RSRC2,
            [1, 1, 1],
            [4, 1, 1],
            whole,
            &read,
        );
        let strict = copyproof::dispatch_copy(
            shape,
            &user,
            fillproof::RSRC2,
            [1, 1, 1],
            [4, 1, 1],
            whole,
            &read,
        );
        assert_eq!(
            observed.map(|c| (c.src, c.dst)),
            strict.map(|c| (c.src, c.dst))
        );
        assert_eq!(
            copyproof::dispatch_copy(
                shape,
                &user,
                fillproof::RSRC2,
                [1, 1, 1],
                [4, 1, 1],
                whole,
                &read
            )
            .is_ok(),
            whole
        );
    }
}

fn native_sampler_inputs(cases: &mut Cases) {
    let _stream = super::super::bindless::one_stream();
    crate::gpu::vk::init().expect("native Vulkan sampler fixture");
    let mut images = super::super::images::NativeImages::new();
    // RDNA2 ISA Table 46 BORDER_COLOR_TYPE 3 uses the console border
    // table. The native sampler accepts the built-in colors instead.
    for compare in [false, true] {
        for border in 0..4 {
            let words = [0, 0, 0, border << 30];
            let mut eval = cases.next(
                seal::SAMPLER_BINDING,
                premise("sampler descriptor with an available native image store"),
            );
            assert_eq!(
                seal::make_sampler_binding(
                    &mut eval,
                    &mut images,
                    &words,
                    compare,
                    SampleUses::default()
                )
                .is_ok(),
                border < 3
            );
        }
    }
    let sampler = ResSlot {
        res: 1,
        binding: 2,
        spec: ResSpec::Sampler,
        unsupported: Some(compare::SLOT),
        mips: false,
        address: false,
    };
    let slots = ComputeSlots {
        sgpr: 0,
        res: vec![sampler],
        watchdog: None,
        bindings: 3,
    };
    let view = Surface {
        base: 0x1000_0000,
        image: vk::Image::null(),
        view: vk::ImageView::null(),
        format: vk::Format::D32_SFLOAT,
        extent: vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        },
        aspect: vk::ImageAspectFlags::DEPTH,
        image_aspect: vk::ImageAspectFlags::DEPTH,
    };
    for (bound, pass) in [
        (Vec::new(), false),
        (
            vec![Bound::Image {
                runtime_word: None,
                res: 0,
                binding: 1,
                surface: view,
                written: false,
                words: [1, 0, 0, (9 << 28) | 4, 0, 0, 0, 0],
            }],
            true,
        ),
    ] {
        let mut eval = cases.next(
            seal::SAMPLER_VIEW,
            premise("depth comparison pair and bound view"),
        );
        assert_eq!(
            seal::prove_sampler_view(&mut eval, &[(0, 1)], &slots, &bound, &mut images).is_ok(),
            pass
        );
    }
}

const COMMAND_BUFFER_PROOF: &str =
    "VkRecorder::cmd returns a begun command buffer after successful Vulkan begin";
const COMMAND_BUFFER_CLASSES: &[(&str, &str)] = &[("dispatch", "input")];

fn command_buffer_domain(classes: &[(&str, &str)], premise: &str) -> bool {
    use super::super::issue::{arena::Written, barrier::VkRecorder, seam::Recorder};
    if classes != COMMAND_BUFFER_CLASSES || premise != COMMAND_BUFFER_PROOF {
        return false;
    }
    // VkRecorder::begin stops on a Vulkan begin failure. After it returns,
    // Recorder::failed is the trait default, which has no failure variant.
    let _stream = super::super::bindless::one_stream();
    if crate::gpu::vk::init().is_err() {
        return false;
    }
    let Ok(mut recorder) = VkRecorder::new(Vec::new(), Arc::new(Written::default())) else {
        return false;
    };
    recorder.cmd() != vk::CommandBuffer::null() && recorder.failed().is_none()
}

pub(crate) fn fixcompb_domain_proof() -> crate::seal_audit::DomainProof<'static> {
    use crate::seal_audit::{Direction, DomainProof};
    DomainProof {
        row: seal::COMMAND_BUFFER,
        direction: Direction::PassesForAll,
        predicate: "wifcomp.dispatch.record.command_buffer",
        branch: "wifcomp.dispatch.record.command_buffer.acquired",
        source: "issue/barrier.rs::VkRecorder::begin and issue/seam.rs::Recorder::failed",
        premises: COMMAND_BUFFER_PROOF,
        classes: COMMAND_BUFFER_CLASSES,
        exclusion: "the replay's recorder stops on Vulkan begin failure before it supplies any command buffer",
        test: "command_buffer_domain",
        executable: command_buffer_domain,
        earlier_stop: None,
        stop_inputs: &[],
    }
}

fn native_recording_inputs(cases: &mut Cases) {
    use super::super::issue::{arena::Written, barrier::VkRecorder, seam::Recorder};
    let _stream = super::super::bindless::one_stream();
    crate::gpu::vk::init().expect("native Vulkan dispatch fixture");
    let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    let offer = crate::gpu::offer::current().unwrap();
    for limit in [0, (SGPR_WINDOW_BYTES - 1) as u32, SGPR_WINDOW_BYTES as u32, u32::MAX] {
        let mut report = offer.report.clone();
        report.limits.max_uniform_buffer_range = limit;
        let offer = crate::gpu::offer::Offer::from_report(report);
        let mut evaluation = cases.next(seal::SGPR_WINDOW, EXACT);
        let expected = (u64::from(limit) < SGPR_WINDOW_BYTES).then_some(crate::gpu::offer::UNIFORM_RANGE_BELOW_SGPR_WINDOW);
        assert_eq!(offer.sgpr_window_with(&mut evaluation), expected);
        assert_eq!(offer.sgpr_window_refusal(), expected);
    }
    let provenance = Provenance::Device {
        offer: u64::from(offer.report.limits.max_uniform_buffer_range),
        observation: "Vulkan ledger and the offered SGPR window",
    };
    let cb = recorder.cmd();
    check!(
        cases,
        COMMAND_BUFFER,
        provenance.clone(),
        Ok(()),
        recording_command_buffer(&recorder)
    );
    let mut gpu = VkGpu::new();
    for resolved in [false, true] {
        let mut eval = cases.next(seal::SGPR_UPLOAD, provenance.clone());
        assert!(seal::upload_dispatch_sgpr(&mut eval, &mut gpu, cb, &[0; 4], resolved).is_ok());
    }
    assert!(offer.sgpr_window_refusal().is_none());
    // Use the ring's real placement refusal for each upload producer.
    // No failure injection or invalid Vulkan call is needed.
    gpu.at = SGPR_RING_BYTES;
    gpu.host_at = SGPR_RING_BYTES;
    for resolved in [false, true] {
        let mut eval = cases.next(seal::SGPR_UPLOAD, provenance.clone());
        assert!(seal::upload_dispatch_sgpr(&mut eval, &mut gpu, cb, &[0; 4], resolved).is_err());
    }
    recorder.submit_wait().unwrap();

    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let device = crate::gpu::vk::ctx();
    let (buffer, memory) = device.device_buffer(WATCHDOG_SLOT_BYTES, usage).unwrap();
    let source = BufRef { buffer, offset: 0, len: WATCHDOG_SLOT_BYTES };
    recorder.cp_fill(source, 0).unwrap();
    let mut bytes = [0; WATCHDOG_SLOT_BYTES as usize];
    let mut evaluation = cases.next(seal::WATCHDOG_FENCE, provenance.clone());
    assert_eq!(seal::read_watchdog_fence(&mut evaluation, &mut recorder, source, &mut bytes), Ok(()));
    drop(evaluation);
    recorder.fail_next_cp_wait();
    let mut evaluation = cases.next(seal::WATCHDOG_FENCE, provenance);
    assert!(seal::read_watchdog_fence(&mut evaluation, &mut recorder, source, &mut bytes).is_err());
    drop(recorder);
    unsafe {
        device.device.destroy_buffer(buffer, None);
        device.device.free_memory(memory, None);
    }
}

fn launch_recording_inputs(cases: &mut Cases) {
    use super::super::issue::{arena::Written, barrier::VkRecorder, seam::Recorder};
    use crate::gpu::vk::test_failure::{Call, with_failures};
    use rspirv::{binary::Assemble, dr::Builder, spirv};

    // The ordinary Vulkan pipeline runs the same launch calls on devices
    // where the unit-test setup did not enable shader objects.
    struct PipelineGpu<'a> {
        device: &'a ash::Device,
        pipeline: vk::Pipeline,
    }
    impl CsGpu for PipelineGpu<'_> {
        fn storage_align(&self) -> u64 { unreachable!("launch fixture uses no bound storage") }
        fn max_range(&self) -> u64 { unreachable!("launch fixture uses no bound storage") }
        fn upload(&mut self, _: vk::CommandBuffer, _: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
            unreachable!("launch fixture uses no SGPR upload")
        }
        fn dispatch(&mut self, cb: vk::CommandBuffer, _: &ComputeObject, descs: &[Desc], launch: Launch) -> Result<(), &'static str> {
            assert!(descs.is_empty());
            unsafe {
                self.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                record_vulkan_launch(self.device, cb, vk::PipelineLayout::null(), launch);
            }
            Ok(())
        }
        #[cfg(feature = "loop-watchdog")]
        fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
            unreachable!("launch fixture has no watchdog buffer")
        }
        fn reset(&mut self) {}
    }

    let _stream = super::super::bindless::one_stream();
    let device = crate::gpu::vk::ctx();
    let mut builder = Builder::new();
    builder.set_version(1, 0);
    builder.capability(spirv::Capability::Shader);
    builder.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let unit = builder.type_void();
    let signature = builder.type_function(unit, vec![]);
    let main = builder.begin_function(unit, None, spirv::FunctionControl::NONE, signature).unwrap();
    builder.begin_block(None).unwrap();
    builder.ret().unwrap();
    builder.end_function().unwrap();
    builder.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    builder.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);
    let words = builder.module().assemble();
    let shader = unsafe { device.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).map_err(vk_lost("vkCreateShaderModule")) }.unwrap();
    let layout = unsafe { device.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).map_err(vk_lost("vkCreatePipelineLayout")) }.unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout).flags(vk::PipelineCreateFlags::DISPATCH_BASE);
    let pipeline = unsafe { device.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None).map_err(vk_lost_pair("vkCreateComputePipelines")) }.unwrap()[0];
    let mut gpu = PipelineGpu { device: &device.device, pipeline };
    let mut native = VkGpu::new();
    let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    let (buffer, memory) = device.device_buffer(12, vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::TRANSFER_DST).unwrap();
    let args = BufRef { buffer, offset: 0, len: 12 };
    recorder.cp_write(args, &[1, 1, 1]).unwrap();
    recorder.buffer_use(args, Use::Indirect);
    let cb = recorder.cmd();
    let object = ComputeObject {
        shader: vk::ShaderEXT::null(), set_layout: vk::DescriptorSetLayout::null(), pipeline_layout: layout,
        push: false, sgpr_pc: false, bindless: false, addresses: false, lod_stats: false, local_size: [1; 3],
    };
    let provenance = Provenance::Device { offer: 0, observation: "Vulkan launch and descriptor-pool result" };
    for launch in [Launch::Direct([1; 3]), Launch::Base { start: [1, 0, 0], count: [1; 3] }, Launch::Indirect { buffer, offset: 0, word: 0 }] {
        let mut evaluation = cases.next(seal::RECORD_LAUNCH, provenance.clone());
        assert_eq!(seal::record_dispatch_launch(&mut evaluation, &mut gpu, cb, &object, &[], launch), Ok(()));
        drop(evaluation);
        let mut evaluation = cases.next(seal::RECORD_LAUNCH, provenance.clone());
        with_failures(&[Call::CpDescriptorPool], || {
            assert!(seal::record_dispatch_launch(&mut evaluation, &mut native, cb, &object, &[], launch).is_err());
        });
    }
    recorder.submit_wait().unwrap();
    unsafe {
        device.device.destroy_pipeline(pipeline, None);
        device.device.destroy_pipeline_layout(layout, None);
        device.device.destroy_shader_module(shader, None);
        device.device.destroy_buffer(buffer, None);
        device.device.free_memory(memory, None);
    }
}

fn table_reader_inputs(cases: &mut Cases) {
    use super::super::bindless::{self, TableFacts};
    for nonuniform in [false, true] {
        for update in [false, true] {
            let report = TableFacts {
                nonuniform_sampled: nonuniform,
                update_after_bind_sampled: update,
                max_sampled: 4,
                max_samplers: 0,
            };
            bindless::with_test_table_facts(report, || {
                for entries in [0, 1, 3, 4, 5, u64::MAX] {
                    let expected = bindless::table_gate_of(&report, entries, 0);
                    check!(
                        cases,
                        TABLE_EXTENT,
                        premise("known table extent and device offer"),
                        expected,
                        table_extent_allowed(entries)
                    );
                }
            });
        }
    }
    let arena = Mapping {
        base: 0x10000,
        bytes: [0; 64],
        gpu: false,
    };
    let stale = RangeSet::default();
    let guest = Guest {
        arena: &arena,
        stale: &stale,
        unrun: None,
        blanket: true,
        log: None,
        sub: None,
        lax: None,
        watch: (),
    };
    for dword in 0..8 {
        for base in [arena.base, arena.base + arena.bytes.len() as u64] {
            let address = base + 4 * u64::from(dword);
            let mut eval = cases.next(
                seal::TABLE_WORD,
                premise("command-time CPU mapping for the table entry word"),
            );
            let observed = seal::read_cpu_table_word(&mut eval, &guest, dword, address);
            assert_eq!(
                observed.map_err(|e| e.verdict),
                guest.word(address).map_err(|e| e.verdict)
            );
        }
    }
}

#[test]
fn fixcompb_native_instruction_fixtures() {
    let mut cases = Cases::default();
    register_domains(&mut cases);
    proof_operands(&mut cases);
}

#[test]
fn fixcompb_reported_device_fixtures() {
    let _device = crate::mem::test_state::DEVICE.lock();
    let mut cases = Cases::default();
    native_sampler_inputs(&mut cases);
    native_recording_inputs(&mut cases);
    table_reader_inputs(&mut cases);
}

const INDIRECT_EXTENT_PREMISE: &str =
    "indirect packet reader supplies three group-count words and arena lookup succeeded";

fn indirect_extent_domain(classes: &[(&str, &str)], premise: &str) -> bool {
    classes == [("dispatch", "input")]
        && premise == INDIRECT_EXTENT_PREMISE
        && std::mem::size_of::<vk::DispatchIndirectCommand>() == 12
        && [0, 4, u64::MAX - 12].into_iter().all(|offset| {
            let source = BufRef {
                buffer: vk::Buffer::null(),
                offset,
                len: 12,
            };
            let args = seal::adopt_indirect_arguments(&mut Evaluation::off(), source);
            (args.buffer, args.offset, args.len) == (source.buffer, offset, 12)
        })
}

pub(crate) fn fixcompb_indirect_extent_proof() -> crate::seal_audit::DomainProof<'static> {
    use crate::seal_audit::{Direction, DomainProof};
    DomainProof {
        row: seal::INDIRECT_EXTENT,
        direction: Direction::PassesForAll,
        predicate: "wifcomp.dispatch.indirect.extent",
        branch: "wifcomp.dispatch.indirect.extent.accepted",
        source: "reader.rs::Reader::cs_dispatch and Vulkan VkDispatchIndirectCommand",
        premises: INDIRECT_EXTENT_PREMISE,
        classes: &[("dispatch", "input")],
        exclusion: "both native indirect packet layouts have a three-dword argument payload, and placement refuses an unmapped interval earlier",
        test: "indirect_extent_domain",
        executable: indirect_extent_domain,
        earlier_stop: None,
        stop_inputs: &[],
    }
}
