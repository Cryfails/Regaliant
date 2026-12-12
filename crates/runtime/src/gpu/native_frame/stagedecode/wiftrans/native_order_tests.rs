use super::*;
use super::super::object_fixture::{Header, ShaderFixture};
use crate::gpu::native_frame::{images::NoDiag, issue::seam::fakes::{NoImages, OneRun}};
use std::cell::Cell;

const AT: At = At { queue: 0, submit: 7, seq: 1, packet: 0x2000 };
const VS: u64 = 0x1000;
const PS: u64 = 0x1400;

struct Reads {
    memory: OneRun,
    refuse_vertex: bool,
    native: RefCell<Vec<GuestRange>>,
    held: Cell<usize>,
}

impl Reads {
    fn programs(vs: &[u32], ps: &[u32]) -> Self {
        let mut bytes: Vec<_> = vs.iter().flat_map(|word| word.to_le_bytes()).collect();
        bytes.resize((PS - VS) as usize, 0);
        bytes.extend(ps.iter().flat_map(|word| word.to_le_bytes()));
        Self {
            memory: OneRun { base: VS, bytes, save_holes: Vec::new() },
            refuse_vertex: false, native: RefCell::default(), held: Cell::new(0),
        }
    }
}

impl Arena for Reads {
    fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> { self.memory.locate(range) }
    fn save_hole(&self, range: GuestRange) -> Option<&str> { self.memory.save_hole(range) }
    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.native.borrow_mut().push(range);
        if self.refuse_vertex && range.base == VS {
            return Err("fixture_native_program_unreadable");
        }
        self.memory.read(range, out)
    }
    fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
        if sub != 7 { return None; }
        self.held.set(self.held.get() + 1);
        let mut bytes = [0; 4];
        self.memory.read(GuestRange { base: addr, len: 4 }, &mut bytes).ok()?;
        Some(u32::from_le_bytes(bytes))
    }
    fn read_for_what_if(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.held.set(self.held.get() + 1);
        self.memory.read(range, out)
    }
}

fn regs(pixel: bool) -> Regs {
    let mut regs = iface_baseline().proven_for_test();
    regs.set(Space::Sh, ES_PGM_LO, (VS >> 8) as u32);
    regs.set(Space::Sh, PS_PGM_LO, if pixel { (PS >> 8) as u32 } else { 0 });
    regs
}

fn memory(arena: &dyn Arena) -> StageMem<'_> {
    StageMem { arena, images: &NoImages, sub: Some(7), shaders: None }
}

fn replay(stages: &NativeStages<NoDiag>, regs: &Regs, arena: &dyn Arena) -> Scope {
    let mut scope = Scope::default();
    scope.shader_checks.start_sealed_replay();
    stages.what_if_stages(AT, regs, &memory(arena), false, None, &mut scope);
    scope
}

fn saw(scope: &Scope, check: Check, part: u8, outcome: Outcome) -> bool {
    scope.shader_test_rows(AT, check).any(|(seen, result, _)| seen == part && result == outcome)
}

#[test]
fn stage_registration_refusal_stops_the_conditional_range_study() {
    let arena = Reads::programs(&[END_PGM], &[END_PGM]);
    let mut stages = ShaderFixture::<NoDiag>::new(PS, &[END_PGM], Header::Unread, DeviceFacts::default());
    let regs = regs(true);
    let mem = memory(&arena);
    let mut scope = Scope::default();
    scope.shader_checks.start_sealed_replay();
    let capture = super::super::super::issue::allwhy::what_if::wifrange::Capture::new(AT, &mut scope, 0);
    stages.observe_binding_ranges(&regs, &mem, None, &capture);
    assert_eq!(On::seal_batch(&mut scope).events().count(), 0);
    assert_eq!(stages.prepare_stages(&regs, &mem).err(), Some(refusal::SHADER_HEADER_UNREAD));
    assert!(arena.native.borrow().is_empty());
    assert_eq!(arena.held.get(), 0);
}

#[test]
fn replay_never_prepares_pixel_after_vertex_decode_refuses() {
    let words = [0xd400_0000]; // Truncated two-word instruction.
    let arena = Reads::programs(&words, &[END_PGM]);
    let mut stages = ShaderFixture::<NoDiag>::new(VS, &words, Header::Registered, DeviceFacts::default());
    let regs = regs(true);
    let scope = replay(&stages, &regs, &arena);
    assert!(saw(&scope, Check::ProgramBytes, 0, Outcome::Exact(false)));
    assert!(!scope.shader_test_rows(AT, Check::StageSpec).any(|(part, _, _)| part == 1));
    assert!(arena.native.borrow().iter().all(|range| range.base == VS));
    assert!(stages.prepare_stages(&regs, &memory(&arena)).is_err());
}

#[test]
fn replay_refuses_registers_before_reading_or_planning_the_stage() {
    let arena = Reads::programs(&[END_PGM], &[]);
    let mut stages = ShaderFixture::<NoDiag>::new(VS, &[END_PGM], Header::Registered, DeviceFacts::default());
    let mut regs = regs(true);
    assert!(regs.write_by_addr(VGT_SHADER_STAGES_EN, 0));
    assert!(regs.write_by_addr(SPI_PS_IN_CONTROL, 33));
    regs.unprove_addr(SPI_SHADER_COL_FORMAT);
    let mut scope = replay(&stages, &regs, &arena);
    assert!(saw(&scope, Check::StageSpec, 0, Outcome::Exact(false)));
    assert!(!On::seal_batch(&mut scope).events().any(|(event, _, _)| event.predicate().starts_with("translation.pixel.")
        || event.predicate() == "translation.field.input_count"));
    assert_eq!(scope.shader_test_rows(AT, Check::ProgramBytes).count(), 0);
    assert_eq!(scope.shader_test_rows(AT, Check::Plan).count(), 0);
    assert_eq!(stages.prepare_stages(&regs, &memory(&arena)).err(), Some(refusal::STAGE_PREPARE_FAILED));
    assert_eq!(stages.last_error, Some(LEGACY_STAGE_ENABLED));
    assert!(arena.native.borrow().is_empty());
}

#[test]
fn replay_does_not_lower_vertex_before_pixel_preparation_accepts() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let arena = Reads::programs(&[END_PGM], &[END_PGM]);
    let mut stages = ShaderFixture::<NoDiag>::new(VS, &[END_PGM], Header::Registered, DeviceFacts::default());
    let mut regs = regs(true);
    for count in [33, 0] {
        assert!(regs.write_by_addr(SPI_PS_IN_CONTROL, count));
        let scope = replay(&stages, &regs, &arena);
        assert!(saw(&scope, Check::StageSpec, 1, Outcome::Exact(count == 0)));
        assert_eq!(scope.shader_test_rows(AT, Check::Translation).count(), if count == 0 { 2 } else { 0 });
        assert_eq!(scope.shader_test_rows(AT, Check::StagePayload).count(), if count == 0 { 2 } else { 0 });
        assert_eq!(stages.prepare_stages(&regs, &memory(&arena)).is_ok(), count == 0);
    }
}

#[test]
pub(super) fn replay_does_not_retry_an_unread_native_program_with_held_bytes() {
    let mut arena = Reads::programs(&[END_PGM], &[]);
    let mut stages = ShaderFixture::<NoDiag>::new(VS, &[END_PGM], Header::Registered, DeviceFacts::default());
    let regs = regs(false);
    let mut kept = [0; 4];
    arena.read_for_what_if(GuestRange { base: VS, len: 4 }, &mut kept).unwrap();
    assert_eq!(u32::from_le_bytes(kept), END_PGM);
    arena.held.set(0);
    for unread in [true, false] {
        arena.refuse_vertex = unread;
        arena.native.borrow_mut().clear();
        let scope = replay(&stages, &regs, &arena);
        assert!(saw(&scope, Check::ProgramBytes, 0, Outcome::Exact(!unread)));
        assert_eq!(arena.native.borrow().len(), 1);
        assert_eq!(arena.held.get(), 0);
        assert_eq!(stages.prepare_stages(&regs, &memory(&arena)).is_ok(), !unread);
        if unread { assert_eq!(stages.last_error, Some(cs_refusal::PGM_UNREADABLE)); }
        // The fake arena has no version stamp, so build a fresh read cache.
        stages.code.clear();
    }
}

#[test]
fn replay_checks_code_changes_after_both_posts_and_stops_at_the_first_change() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let arena = Reads::programs(&[END_PGM], &[END_PGM]);
    let mut stages = ShaderFixture::<NoDiag>::new(VS, &[END_PGM], Header::Registered, DeviceFacts::default());
    let regs = regs(true);
    let hash = content_hash(&[END_PGM]);
    stages.book.note_code(VS, hash ^ 1).unwrap();
    stages.book.frame += 1;
    let scope = replay(&stages, &regs, &arena);
    assert_eq!(scope.shader_test_rows(AT, Check::StagePayload).count(), 2);
    assert!(saw(&scope, Check::CodeChanged, 0, Outcome::Exact(false)));
    assert!(!scope.shader_test_rows(AT, Check::CodeChanged).any(|(part, _, _)| part == 1));
    assert_eq!(stages.prepare_stages(&regs, &memory(&arena)).err(), Some(refusal::STAGE_CODE_CHANGED));
    stages.book.seen.clear();
    let scope = replay(&stages, &regs, &arena);
    assert!(saw(&scope, Check::CodeChanged, 0, Outcome::Exact(true)));
    assert!(saw(&scope, Check::CodeChanged, 1, Outcome::Exact(true)));
    assert!(stages.prepare_stages(&regs, &memory(&arena)).is_ok());
}

#[test]
fn replay_drops_the_prefix_of_a_failed_decode() {
    // RDNA2 SOPP S_NOP, followed by an incomplete two-word instruction.
    let words = [0xbf80_0000, 0xd400_0000];
    let arena = Reads::programs(&words, &[]);
    let stages = ShaderFixture::<NoDiag>::new(VS, &words, Header::Registered, DeviceFacts::default());
    let mut scope = replay(&stages, &regs(false), &arena);
    assert!(saw(&scope, Check::ProgramBytes, 0, Outcome::Exact(false)));
    assert_eq!(scope.shader_test_rows(AT, Check::Instruction).count(), 0);
    assert_eq!(scope.shader_test_rows(AT, Check::Plan).count(), 0);
    assert!(!On::seal_batch(&mut scope).events().any(|(event, _, _)| {
        event.predicate().starts_with("rdna.") || event.predicate() == "translation.stage.post"
    }));
}

#[test]
fn replay_never_probes_stored_lod_after_plain_lowering_refuses() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // The same ordered-pixel SOPP refusal as stage_lowering_fixtures.
    let words = vec![0xbf9e_0000];
    let code = NativeStages::<NoDiag>::decode_words(words.clone(), content_hash(&words)).unwrap();
    let plan = Plan {
        resources: vec![rdna::analysis::Resource {
            kind: ResKind::ImageTable, dwords: Vec::new(), written: false, read: true,
            formatted: false, atomic: false, table: Some(0), extent: None, proven_extent: None,
            proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
        }],
        ..Default::default()
    };
    let spec = Spec {
        bindless: true, lod_stats: true,
        ..common_spec_of(&DeviceFacts::default(), StageKind::Fragment)
    };
    assert!(store_form_bindless(&spec));
    assert!(lower_stage(&code.insts, &plan, &plain_spec(&spec)).is_err());
    let arena = Reads::programs(&[END_PGM], &words);
    let mem = memory(&arena);
    let regs = regs(true);
    let mut scope = Scope::default();
    let mut visit = Visit { at: AT, regs: &regs, mem: &mem, unrun: None, scope: &mut scope };
    assert!(visit.translation(PIXEL, &code, &plan, &spec, None).is_err());
    assert!(saw(&scope, Check::Translation, 1, Outcome::Exact(false)));
    assert_eq!(scope.shader_test_rows(AT, Check::Rdna(translate::what_if::pops_checks::LOD_OFFSET)).count(), 0);
}

#[test]
fn replay_seals_all_held_count_values_with_an_unproved_interface_predecessor() {
    let arena = Reads::programs(&[END_PGM], &[END_PGM]);
    let stages = ShaderFixture::<NoDiag>::new(VS, &[END_PGM], Header::Registered, DeviceFacts::default());
    for value in 0..=63 {
        let mut regs = regs(true);
        assert!(regs.write_by_addr(SPI_PS_IN_CONTROL, value));
        regs.unprove_addr(SPI_PS_INPUT_ENA);
        let mut scope = replay(&stages, &regs, &arena);
        let mut branches = On::seal_batch(&mut scope).events().filter_map(|(event, _, input)| {
            (input.row.check == "stage.pixel.input_count").then_some(event.branch())
        });
        let expected = if value <= 32 { "translation.field.input_count.pass" } else { "translation.field.input_count.fail" };
        assert_eq!(branches.next(), Some(expected), "NUM_INTERP={value}");
        assert!(branches.all(|branch| branch == expected));
    }
    let mut blocked = regs(true);
    assert!(blocked.write_by_addr(SPI_PS_IN_CONTROL, 33));
    let ena = blocked.by_addr(SPI_PS_INPUT_ENA);
    assert!(blocked.write_by_addr(SPI_PS_INPUT_ENA, ena ^ 1));
    blocked.unprove_addr(SPI_SHADER_COL_FORMAT);
    let mut scope = replay(&stages, &blocked, &arena);
    assert!(!On::seal_batch(&mut scope).events().any(|(_, _, input)| input.row.check == "stage.pixel.input_count"));
}

#[test]
fn held_count_seals_before_any_unproved_export_or_control() {
    let arena = Reads::programs(&[END_PGM], &[END_PGM]);
    let stages = ShaderFixture::<NoDiag>::new(VS, &[END_PGM], Header::Registered, DeviceFacts::default());
    for (count, expected) in [(32, "translation.field.input_count.pass"), (33, "translation.field.input_count.fail")] {
        let mut regs = regs(true);
        assert!(regs.write_by_addr(SPI_PS_IN_CONTROL, count));
        regs.unprove_addr(SPI_SHADER_COL_FORMAT);
        regs.unprove_addr(SPI_PS_INPUT_CNTL_0);
        let mut scope = replay(&stages, &regs, &arena);
        let batch = On::seal_batch(&mut scope);
        let mut sealed = batch.events().filter(|(_, _, input)| input.row.check == "stage.pixel.input_count");
        assert_eq!(sealed.next().map(|(event, _, _)| event.branch()), Some(expected));
        assert!(sealed.all(|(event, _, _)| event.branch() == expected));
        assert!(!arena.native.borrow().iter().any(|range| range.base == PS));
        if count == 33 {
            assert!(!batch.events().any(|(event, _, _)| {
                event.predicate() == "translation.pixel.control" || event.predicate() == "translation.field.input_wrap"
            }));
        }
    }
}

#[test]
fn partial_pixel_domains_reach_each_native_guard_in_order() {
    use pixel_seal::Guard;
    let modes = &crate::gpu::offer_modes::Modes::NONE;
    let stages = NativeStages::<NoDiag>::with_device(false, DeviceFacts::default());
    let mut regs = regs(true);
    let f = folded();
    let interface_word = f.pixel.iter().find(|pin| pin.mask != 0
        && pin.addr != SPI_PS_INPUT_ADDR && pin.addr != SPI_BARYC_CNTL).unwrap().addr;
    for addr in [
        0x28be0, 0x28804, interface_word, SPI_BARYC_CNTL, SPI_PS_INPUT_ADDR, SPI_PS_INPUT_ENA,
        SPI_PS_IN_CONTROL, SPI_SHADER_COL_FORMAT, SPI_PS_INPUT_CNTL_0, DB_SHADER_CONTROL,
    ] {
        regs.unprove_addr(addr);
    }

    let mut reached = Vec::new();
    let mut modes_seen = Vec::new();
    spec_domain::pixel_partitions(&regs, &stages.device, |trial, guard, class| {
        if guard == Guard::Mode {
            modes_seen.push(super::super::super::msaa::pixel_mode(trial, trial.by_addr(SPI_PS_INPUT_ADDR)));
            return;
        }
        let result = stages.pixel_spec_with(trial, modes);
        let refusal = result.as_ref().err().map(|reason| reason.detail);
        match (guard, class) {
            (Guard::Interface, _) => assert!(refusal.is_some_and(|reason| {
                f.pixel.iter().any(|pin| pin.refusal == reason) || f.pixel_choices.iter().any(|choice| choice.refusal == reason)
            }), "{refusal:?}"),
            (Guard::SamplePosition, _) => assert_eq!(refusal, Some("ps_per_sample_pos_float_location")),
            (Guard::SampleCoverage, _) => assert_eq!(refusal, Some("ps_per_sample_coverage")),
            (Guard::Layout, _) => assert_eq!(refusal, Some("ps_input_ena")),
            (Guard::Count, "num_interp_out_of_bounds") => assert_eq!(refusal, Some("ps_in_control_count")),
            (Guard::Export(_), _) => assert_eq!(refusal, Some("spi_col_format")),
            (Guard::Control(_), "reserved_control_bits") => assert_eq!(refusal, Some("ps_input_control_bits")),
            (Guard::Control(_), "unsupported_offset_flat_pair") => assert_eq!(refusal, Some("ps_input_offset")),
            (Guard::Wrap, "nonzero_wrap_in_declared_prefix") => assert_eq!(refusal, Some(translate::CYL_WRAP_UNOFFERED)),
            (Guard::Pops, _) => assert!(refusal.is_some_and(|reason| {
                pixel_pops(trial.by_addr(DB_SHADER_CONTROL), false).err() == Some(reason)
            }), "{refusal:?}"),
            (Guard::Accept, _) => assert!(result.is_ok(), "{refusal:?}"),
            _ => {}
        }
        reached.push((guard, class));
    });
    assert_eq!(modes_seen, [translate::SampleMode::Single, translate::SampleMode::Multi, translate::SampleMode::PerSample]);
    let mode_start = reached.iter().position(|(guard, _)| *guard == Guard::SamplePosition).unwrap();
    let sampled = &reached[mode_start..];
    let required = [
        (Guard::SamplePosition, "per_sample_position"),
        (Guard::SampleCoverage, "per_sample_coverage"),
        (Guard::Layout, "unequal_enable_address"),
        (Guard::Count, "num_interp_out_of_bounds"),
        (Guard::Count, "num_interp_in_bounds"),
        (Guard::Export(0), "first_refused_export_format"),
        (Guard::Export(7), "first_refused_export_format"),
        (Guard::Control(0), "reserved_control_bits"),
        (Guard::Control(0), "unsupported_offset_flat_pair"),
        (Guard::Control(0), "accepted_control"),
        (Guard::Wrap, "no_added_wrap_in_declared_prefix"),
        (Guard::Wrap, "nonzero_wrap_in_declared_prefix"),
        (Guard::Pops, "refused_pops_form"),
        (Guard::Accept, "accepted_pixel_registers"),
    ];
    let mut cursor = sampled.iter();
    for step in required {
        assert!(cursor.any(|&visit| visit == step), "missing or reordered guard {}", step.1);
    }
    assert!(reached[..mode_start].iter().any(|(guard, _)| *guard == Guard::Interface));
}

pub(super) fn descriptor_refusal_blocks_the_scalar_read() {
    // The native plan needs a V# at TABLE and a separate scalar word at
    // TABLE+16. A V# whose TYPE no source gives a result (RDNA2 ISA Table 37: 0 for a buffer) is no longer refused at decode when a lane of
    // the stage can name it (covdesc2v2, COVDESC-0045, "decide only what executes"): the stage is decoded with the V# undecided, so the
    // scalar word and the pixel stage are read as for any V#, and the vector access that runs names the refusal (`fmtbuf::executed_only`).
    const WORDS: [u32; 9] = [0xf4080104, 0xfa000000, 0xf4000204, 0xfa000010, 0xbf8cc07f, 0xe0301000, 0x80010100, 0x7e040208, END_PGM];
    const TABLE: u64 = VS + 0x80;
    let mut arena = Reads::programs(&WORDS, &[END_PGM]);
    let mut regs = regs(true);
    regs.set(Space::Sh, GS_RSRC2, 2 << 1);
    regs.set(Space::Sh, GS_USER_DATA, TABLE as u32);
    for refuses in [true, false] {
        let type_word = if refuses { 3 << 30 } else { 3 << 28 };
        for (index, word) in [VS as u32, 0, 4, type_word, 0x1234].into_iter().enumerate() {
            let offset = (TABLE - VS) as usize + index * 4;
            arena.memory.bytes[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        let mut stages = ShaderFixture::<NoDiag>::new(VS, &WORDS, Header::Registered, DeviceFacts::default());
        for path in ["replay", "range_research", "native"] {
            arena.native.borrow_mut().clear();
            match path {
                "replay" => {
                    let scope = replay(&stages, &regs, &arena);
                    assert!(saw(&scope, Check::Resources, 0, Outcome::Exact(true)));
                }
                "range_research" => {
                    let mut scope = Scope::default();
                    scope.shader_checks.start_sealed_replay();
                    let capture = super::super::super::issue::allwhy::what_if::wifrange::Capture::new(AT, &mut scope, 0);
                    stages.observe_binding_ranges(&regs, &memory(&arena), None, &capture);
                    assert_eq!(On::seal_batch(&mut scope).events().count(), 0);
                }
                "native" => {
                    let result = stages.prepare_stages(&regs, &memory(&arena));
                    let (_, vs, ps) = result.as_ref().ok().expect("the stage is decoded: the V# is undecided, not refused");
                    let undecided = [vs, ps].into_iter().flatten().flat_map(|stage| stage.resources.iter())
                        .find_map(|r| match r { Resolved::Buffer(v) => crate::gpu::native_frame::fmtbuf::deferred_name(v), _ => None });
                    assert_eq!(undecided, refuses.then_some("buffer_type_not_buffer"));
                }
                _ => unreachable!(),
            }
            let reads = arena.native.borrow();
            assert!(reads.iter().any(|range| range.base == TABLE), "{path}: {reads:?}");
            assert!(reads.iter().any(|range| range.base == TABLE + 16), "{path}: {reads:?}");
            assert!(reads.iter().any(|range| range.base == PS), "{path}: {reads:?}");
        }
    }
}
