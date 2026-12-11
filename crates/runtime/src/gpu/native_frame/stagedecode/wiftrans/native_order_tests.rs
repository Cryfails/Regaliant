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
fn legacy_survey_checks_both_objects_before_it_reads_a_program() {
    let arena = Reads::programs(&[END_PGM], &[END_PGM]);
    let mut stages = ShaderFixture::<NoDiag>::new(PS, &[END_PGM], Header::Unread, DeviceFacts::default());
    let regs = regs(true);
    let mem = memory(&arena);
    stages.observe_unprepared(&regs, &mem, None, &mut Evidence::default());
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
    let mut regs = regs(false);
    assert!(regs.write_by_addr(VGT_SHADER_STAGES_EN, 0));
    let scope = replay(&stages, &regs, &arena);
    assert!(saw(&scope, Check::StageSpec, 0, Outcome::Exact(false)));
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
    assert!(!visit.translation(PIXEL, &code, &plan, &spec, None));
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

pub(super) fn descriptor_refusal_blocks_the_scalar_read() {
    // The native plan needs a V# at TABLE and a separate scalar word at
    // TABLE+16. Only the descriptor is reached when its TYPE is refused.
    const WORDS: [u32; 9] = [0xf4080104, 0xfa000000, 0xf4000204, 0xfa000010, 0xbf8cc07f, 0xe0301000, 0x80010100, 0x7e040208, END_PGM];
    const TABLE: u64 = VS + 0x80;
    let mut arena = Reads::programs(&WORDS, &[]);
    for (index, word) in [VS as u32, 0, 4, 3 << 30, 0x1234].into_iter().enumerate() {
        let offset = (TABLE - VS) as usize + index * 4;
        arena.memory.bytes[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }
    let mut regs = regs(false);
    regs.set(Space::Sh, GS_RSRC2, 2 << 1);
    regs.set(Space::Sh, GS_USER_DATA, TABLE as u32);
    let stages = ShaderFixture::<NoDiag>::new(VS, &WORDS, Header::Registered, DeviceFacts::default());
    let scope = replay(&stages, &regs, &arena);
    assert!(saw(&scope, Check::Resources, 0, Outcome::Exact(false)));
    assert_eq!(scope.shader_test_rows(AT, Check::StagePayload).count(), 0);
    assert!(!arena.native.borrow().iter().any(|range| range.base == TABLE + 16));
}
