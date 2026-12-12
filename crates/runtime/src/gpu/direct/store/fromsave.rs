//! A native store input made from a saved frame (lane F1, no game).
//!
//! The existing builder (`--native-objects prepare <input> <store>`) reads a capture folder: `manifest.txt` and
//! `programs/<id>.a7p`. The game writes those from its draws (`capture.rs`). Here a replay of a saved frame
//! writes them from the draws the native reader walks: each draw's stages are prepared from the registers at
//! the draw (`shaders::prepare_ngg`, `prepare_ps`, the stage preparation the old core uses), and the record is
//! made as `capture::program` makes it: header bytes read from the shader object next to the code (as
//! `shader_created` reads them after relocation, the same bytes the save holds), the stage's code words,
//! translation spec, SPIR-V hash and resource write bits, and the pair's descriptor layout.
//!
//! What a saved frame cannot give is named, never made up:
//! - `store_ids` is `unformed:saved_frame`. The game's content hash is taken over the header before AGC
//!   relocates it; the save holds it relocated. The pair is found by its own record id (`Program::id`, a hash
//!   of header, code and spec), which the draw's own stages give again.
//! - A stage with no header next to its code (the eboot-resident ones) gets the header record's 0x1e byte
//!   prefix, all zero: no stage kind (1 pixel, 2 vertex), no register pairs, no semantic words. A vertex
//!   stage's header is read by the build only for its semantic output words and its stage kind; with the kind
//!   absent the pixel inputs come from the pixel stage's registered controls alone (`pixel_input_controls`).
//!   The instance-offset slot is read for draws whose arguments the GPU reads (indirect): the draw's vertex stage is
//!   then prepared in the base-instance form (`shaders::with_base_instance`, the translator's `base_instance_sgpr`
//!   = 8 + slot), and the record's spec says so. That record is a pair of its own (its id covers the spec), so a
//!   pair made in the plain form and one made in the base-instance form are never the same entry.
//! - A draw that needs a geometry stage the store has no form of (rect list, barycentric) is refused by name
//!   here: `rect_list_gs`, `bary_gs`.

use super::super::bindings::ResourceWriteBits;
use super::super::capture;
use super::super::store_id::Unformed;
use super::{Counts, Family, Manifest, NativeTag, NativeTags, PairRow, Program, StageRecord, words_hash};
use crate::gpu::shaders::Prepared;
use rdna::analysis::ResKind;
use std::collections::BTreeMap;
use std::path::Path;

/// SPI_SHADER_PGM_LO_ES (the NGG stage) and SPI_SHADER_PGM_LO_PS, as `agc::program_register` has them.
const NGG_PGM_LO: u32 = 0xC8;
const PS_PGM_LO: u32 = 0x8;
/// VGT_PRIMITIVE_TYPE value of a rect list.
const RECT_LIST: u32 = 0x11;

/// A stage of a draw: what the old core's preparation made, and where its shader object's header is
/// (None: no header next to the code).
pub(crate) struct Stage<'a> {
    pub prepared: &'a dyn StageView,
    pub header: Option<u64>,
}

/// What a stage's record needs of a prepared stage: its decoded code, its translation's spec and output, and the plan
/// it was translated under. Implemented by the old core's `Prepared` (the store tool) and by the native lane's own
/// stage decode (`native_frame::stagedecode`).
pub(crate) trait StageView {
    fn insts(&self) -> &[rdna::Inst];
    fn code_hash(&self) -> u64;
    fn spec(&self) -> &rdna::translate::Spec;
    fn output(&self) -> &rdna::translate::Output;
    fn plan(&self) -> &rdna::analysis::Plan;
    /// The translation's own key (`Translated::key`): what the draw lane's key memo is made from.
    fn translation_key(&self) -> u64;
}

impl StageView for Prepared {
    fn insts(&self) -> &[rdna::Inst] {
        &self.insts
    }
    fn code_hash(&self) -> u64 {
        self.code_hash
    }
    fn spec(&self) -> &rdna::translate::Spec {
        &self.tr.spec
    }
    fn output(&self) -> &rdna::translate::Output {
        &self.tr.out
    }
    fn plan(&self) -> &rdna::analysis::Plan {
        &self.tr.plan
    }
    fn translation_key(&self) -> u64 {
        self.tr.key
    }
}

/// Whether the stages' descriptors fit a push layout (the device's limit and the engine's switch).
pub(crate) type PushFits = fn(&[&rdna::translate::Output]) -> bool;

/// What `SavedInput::add` made of a draw's pair.
#[derive(Clone, Debug)]
pub(crate) struct Made {
    /// The record id (`Program::id`), the name of its `.a7p` file and of its built files.
    pub id: u64,
    pub vs_code_hash: u64,
    pub ps_code_hash: Option<u64>,
    /// Whether each stage's header bytes were read from a shader object (false: the 0x1e zero prefix).
    pub vs_header: bool,
    pub ps_header: bool,
    pub push: bool,
    /// The user-data slot the vertex stage takes the draw's start instance from (None: the plain form).
    pub instance_slot: Option<u8>,
    /// The clause of the recipe's mode check each stage fails (`recipe::mode_clause`) in the translation the
    /// build makes (the record's canonical spec), if any: what the build will name `recipe_unsupported_mode`.
    pub vs_mode: Option<&'static str>,
    pub ps_mode: Option<&'static str>,
    /// Why the record cannot be made canonical (the build's `program_refused` reason), if it cannot.
    pub canonical: Option<String>,
    /// Where the canonical specs (made from the shader headers) differ from the specs the old core's stage
    /// preparation made from the draw's registers: names of the fields. Empty: the headers and the registers agree.
    pub spec_differs: Vec<&'static str>,
    /// Pixel input controls taken from the draw's registers (the vertex stage has no header, so the
    /// game's semantic mapping cannot run): how many.
    pub controls_from_registers: usize,
    /// The id the built pair has in the store folder (`<id>-vs-<driver>.bin`): the record's id after it is made
    /// canonical (`tool::canonical_program`). None: the record cannot be made canonical (`canonical` says why).
    pub built_id: Option<u64>,
}

#[derive(Default)]
pub(crate) struct SavedInput {
    programs: BTreeMap<u64, Program>,
    modes: BTreeMap<u64, BuildFacts>,
    rows: BTreeMap<Family, Vec<PairRow>>,
    counts: BTreeMap<Family, Counts>,
}

/// The header record of a stage that has no shader object: its fixed prefix, empty.
fn absent_header() -> Vec<u8> {
    vec![0; 0x1e]
}

/// Reads the header record of the shader object at an address for a stage whose program register is `program_lo`
/// (`capture::saved_header`'s record): from the process's mapped frame, or from a saved frame's own memory.
pub(crate) type HeaderRecords<'a> = &'a dyn Fn(u64, u32) -> Option<Vec<u8>>;

fn stage_record(stage: &Stage, program_lo: u32, header_of: HeaderRecords) -> Result<(StageRecord, bool), &'static str> {
    let p = stage.prepared;
    let code = capture::code_words(p.insts(), p.code_hash()).ok_or("code_words_unread")?;
    let spec = p.spec();
    if spec.code_base != 0 {
        return Err("spec_code_base");
    }
    let (header, read) = match stage.header {
        Some(h) => (header_of(h, program_lo).ok_or("header_unreadable")?, true),
        None => (absent_header(), false),
    };
    Ok((StageRecord {
        header,
        code,
        code_hash: p.code_hash(),
        spec: spec.to_words(),
        spirv_hash: words_hash(&crate::gpu::spirv_code::module_code_for_objects(&p.output().spirv)),
        original_modules: Vec::new(),
        write_bits: Some(p.plan().resources.iter().map(|resource| ResourceWriteBits {
            written: resource.written,
            global: match resource.kind {
                ResKind::Buffer => Some(false),
                ResKind::Global => Some(true),
                _ => None,
            },
        }).collect()),
    }, read))
}

/// SPI_PS_IN_CONTROL and SPI_PS_INPUT_CNTL_0 (context register dword indices from 0x28000).
use crate::gpu::native_frame::stagedecode::{PS_INPUT_CNTL_NO_EFFECT, PS_IN_CONTROL_NO_EFFECT};
const SPI_PS_IN_CONTROL: u32 = 0x1b6;
const SPI_PS_INPUT_CNTL_0: u32 = 0x191;

/// The vertex stage has no header, so the game's rule from the two stages' semantic words cannot give the
/// pixel inputs. They come from the registers the draw ran with instead: SPI_PS_INPUT_CNTL_<i> for each
/// declared interpolator the pixel header has no pair for, appended to the header's context pairs as the
/// game's own `SetContextReg` of them is. The declared count must equal the registers'. A control with a
/// bit the translator's `PsInput` cannot carry (FP16 halves) refuses, as the semantic path does.
/// Returns how many pairs were added.
fn controls_from_registers(ps: &mut StageRecord, ctx: &dyn Fn(u32) -> u32) -> Result<usize, &'static str> {
    let header = &mut ps.header;
    let cx = usize::from(*header.get(0x1b).ok_or("pixel_header")?);
    let pairs = header.get(0x1e..0x1e + 8 * cx).ok_or("pixel_header")?.to_vec();
    let value = |id: u32| {
        let mut found = pairs.chunks_exact(8).filter(|p| u32::from_le_bytes(p[..4].try_into().unwrap()) == id)
            .map(|p| u32::from_le_bytes(p[4..].try_into().unwrap()));
        (found.next(), found.next())
    };
    // The registers are what the draw ran with. The header's word may differ in the interpolant count only
    // (the game sets the count from the two stages' semantics); any other bit differing is refused.
    let declared = ctx(SPI_PS_IN_CONTROL);
    let header_word = match value(SPI_PS_IN_CONTROL) {
        (Some(word), None) => word,
        _ => return Err("pixel_header"),
    };
    // LATE_PC_DEALLOC only paces the wave's parameter-cache release (native_frame::stagedecode, `Rule::Counted`): a record does not depend on it.
    if (header_word ^ declared) & !0x3f & !PS_IN_CONTROL_NO_EFFECT != 0 {
        return Err("ps_in_control_differs");
    }
    let count = declared & 0x3f;
    if count > 32 {
        return Err("ps_in_control_count");
    }
    let mut added = Vec::new();
    for index in 0..count {
        // The bits the decode takes without reading (ROTATE_PC_PTR and the second-attribute block) are not part of a record.
        // DUP of a 32-bit input is inert too (`pixel_input_dup_inert`).
        let no_effect = PS_INPUT_CNTL_NO_EFFECT | crate::gpu::native_frame::stagedecode::pixel_input_dup_inert(ctx(SPI_PS_INPUT_CNTL_0 + index));
        let reg = ctx(SPI_PS_INPUT_CNTL_0 + index) & !no_effect;
        match value(SPI_PS_INPUT_CNTL_0 + index) {
            (Some(registered), None) if registered & !no_effect == reg => {}
            (Some(_), _) => return Err("ps_input_control_differs"),
            (None, _) => {
                if reg & !0x73f != 0 {
                    return Err("ps_input_control_bits");
                }
                // ROTATE_PC_PTR, which a record drops (`PS_INPUT_CNTL_NO_EFFECT`), orders the vertices of a passthrough input: no record holds one.
                if crate::gpu::native_frame::stagedecode::pixel_input_passthrough(ctx(SPI_PS_INPUT_CNTL_0 + index)) != 0 {
                    return Err("ps_input_passthrough_unrecorded");
                }
                added.extend_from_slice(&(SPI_PS_INPUT_CNTL_0 + index).to_le_bytes());
                added.extend_from_slice(&reg.to_le_bytes());
            }
        }
    }
    let n = added.len() / 8;
    let at = 0x1e + 8 * cx;
    header.splice(at..at, added);
    header[0x1b] = (cx + n) as u8;
    // The interpolant count the draw ran with.
    if let Some(slot) = (0..cx).map(|i| 0x1e + 8 * i).find(|&at| u32::from_le_bytes(header[at..at + 4].try_into().unwrap()) == SPI_PS_IN_CONTROL) {
        header[slot + 4..slot + 8].copy_from_slice(&(declared & !PS_IN_CONTROL_NO_EFFECT | header_word & PS_IN_CONTROL_NO_EFFECT).to_le_bytes());
    }
    Ok(n)
}

/// What the build will find in the record: it is made canonical, then each stage is translated from its
/// canonical spec, as `Sources::check` does, and the recipe's mode clauses are asked of the translation.
type BuildFacts = (Option<&'static str>, Option<&'static str>, Option<String>, Vec<&'static str>, Option<u64>);

fn spec_differs(old: &rdna::translate::Spec, new: &StageRecord, pixel: bool) -> Vec<&'static str> {
    let Ok(new) = new.key_spec() else { return vec!["spec_unreadable"] };
    let mut out = Vec::new();
    if old.wave64 != new.wave64 { out.push("wave64"); }
    if old.base_instance_sgpr != new.base_instance_sgpr { out.push("base_instance_sgpr"); }
    if pixel {
        if old.ps_input_addr != new.ps_input_addr { out.push("ps_input_addr"); }
        if old.ps_inputs != new.ps_inputs { out.push("ps_inputs"); }
        if old.ps_words != new.ps_words { out.push("ps_words"); }
        if old.early_tests != new.early_tests { out.push("early_tests"); }
        if old.mrt.iter().zip(&new.mrt).any(|(a, b)| a.export_format != b.export_format) { out.push("mrt_export_format"); }
        if old.mrt.iter().zip(&new.mrt).any(|(a, b)| a.class != b.class) { out.push("mrt_class"); }
    }
    out
}

fn build_facts(program: &Program, old_vs: &rdna::translate::Spec, old_ps: Option<&rdna::translate::Spec>) -> BuildFacts {
    let canonical = match super::tool::canonical_program(program.clone()) {
        Ok(canonical) => canonical,
        Err(e) => return (None, None, Some(e), Vec::new(), None),
    };
    let mut differs = spec_differs(old_vs, &canonical.vs, false);
    if let Some((old, new)) = old_ps.zip(canonical.ps.as_ref()) {
        differs.extend(spec_differs(old, new, true));
    }
    let clause = |stage: &StageRecord| -> Result<Option<&'static str>, String> {
        let translated = crate::gpu::shaders::translate_native_code_unkept(&stage.code, stage.code_hash, stage.key_spec()?)?;
        Ok(super::recipe::mode_clause(&translated))
    };
    match (clause(&canonical.vs), canonical.ps.as_ref().map(clause).transpose()) {
        (Ok(vs), Ok(ps)) => (vs, ps.flatten(), None, differs, Some(canonical.id())),
        (Err(e), _) | (_, Err(e)) => (None, None, Some(format!("translate: {e}")), differs, Some(canonical.id())),
    }
}

/// The recipe's mode-check clause each stage of a (canonical) record fails, if any: why a pair the build refused
/// as `recipe_unsupported_mode` was refused. A stage that does not translate gives none.
pub(super) fn mode_clauses(program: &Program) -> (Option<&'static str>, Option<&'static str>) {
    let clause = |stage: &StageRecord| -> Option<&'static str> {
        let translated = crate::gpu::shaders::translate_native_code_unkept(&stage.code, stage.code_hash, stage.key_spec().ok()?).ok()?;
        super::recipe::mode_clause(&translated)
    };
    (clause(&program.vs), program.ps.as_ref().and_then(clause))
}

/// Whether a stage of the program has a loop-watchdog binding: a store built before graphics stages named it in a recipe
/// row refused the pair as `recipe_unsupported_mode:binding_watchdog`; the same code admits it.
pub(super) fn has_watchdog(program: &Program) -> bool {
    let has = |stage: &StageRecord| -> bool {
        stage.key_spec().ok()
            .and_then(|spec| crate::gpu::shaders::translate_native_code_unkept(&stage.code, stage.code_hash, spec).ok())
            .is_some_and(|t| t.out.bindings.iter().any(|b| b.kind == rdna::translate::BindingKind::Watchdog))
    };
    has(&program.vs) || program.ps.as_ref().is_some_and(has)
}

impl SavedInput {
    /// Adds the draw of the packet at `at` (a family of its own, one draw). `prim` is VGT_PRIMITIVE_TYPE.
    /// `instance_slot` is the user-data slot the draw's start instance goes in, for an indirect draw whose vertex
    /// stage names one (None: the plain form); the vertex stage must have been prepared in that form.
    /// Err: the pair has no native form the capture can carry, by name.
    pub(crate) fn add(&mut self, at: u64, prim: u32, vs: Stage, ps: Option<Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>) -> Result<Made, &'static str> {
        self.add_with(crate::gpu::exec::push_fits_out, at, prim, vs, ps, ctx, instance_slot)
    }

    /// `add`, with whether the stages' descriptors fit a push layout asked of `push_fits` (the device's limit).
    fn add_with(&mut self, push_fits: PushFits, at: u64, prim: u32, vs: Stage, ps: Option<Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>) -> Result<Made, &'static str> {
        self.add_family(push_fits, Family(at, 0), prim, vs, ps, ctx, instance_slot)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_family(&mut self, push_fits: PushFits, family: Family, prim: u32, vs: Stage, ps: Option<Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>) -> Result<Made, &'static str> {
        let (program, vs_header, ps_header, controls, push) = record_of(push_fits, prim, &vs, ps.as_ref(), ctx, instance_slot, &capture::saved_header)?;
        let id = program.id();
        let row = PairRow {
            id, vs: program.vs.id(), ps: program.ps.as_ref().map(StageRecord::id), draws: 1, store_ids: program.store_ids.clone(),
        };
        self.rows.entry(family).or_default().push(row);
        self.counts.insert(family, Counts { draws: 1, recorded: 1, dropped: 0, busy: 0, cap: 0, unreadable: 0, missing: 0 });
        let made = Made {
            id, vs_code_hash: program.vs.code_hash, ps_code_hash: program.ps.as_ref().map(|ps| ps.code_hash),
            vs_header, ps_header, push, instance_slot,
            vs_mode: None, ps_mode: None, canonical: None, spec_differs: Vec::new(),
            controls_from_registers: controls, built_id: None,
        };
        let (vs_mode, ps_mode, canonical, spec_differs, built_id) = self.modes.entry(id)
            .or_insert_with(|| build_facts(&program, vs.prepared.spec(), ps.as_ref().map(|ps| ps.prepared.spec()))).clone();
        let made = Made { vs_mode, ps_mode, canonical, spec_differs, built_id, ..made };
        self.programs.entry(id).or_insert(program);
        Ok(made)
    }

    /// Writes `manifest.txt` and `programs/<id>.a7p` into `dir` (a new folder; nothing else is written).
    pub(crate) fn write(&self, dir: &Path) -> Result<(), String> {
        if self.programs.is_empty() {
            return Err("no_pairs".into());
        }
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for program in self.programs.values() {
            program.clone().write(dir)?;
        }
        Manifest { pairs: self.rows.clone(), counts: self.counts.clone(), caps: None, probes: None }.write(dir, false)
    }

    pub(crate) fn pair_count(&self) -> usize {
        self.programs.len()
    }
}

/// The translator's user SGPR that takes the start instance for header slot `slot` (`Spec::base_instance_sgpr`):
/// the user data starts at s8.
pub(crate) fn instance_sgpr(slot: u8) -> u16 {
    8 + u16::from(slot)
}

/// The compute shapes of a saved frame (lane F2): one per (registered program, wave size, resource facts)
/// its dispatches ran with, written as `compute/<id>.a7cd` beside the graphics input. The lowering and the
/// device build are `store::compute` and `store::computevk`; nothing is lowered here.
#[derive(Default)]
pub(crate) struct SavedCompute {
    shapes: BTreeMap<u64, super::compute::ComputeShape>,
}

impl SavedCompute {
    /// Adds a shape; its id.
    pub(crate) fn add(&mut self, shape: super::compute::ComputeShape) -> u64 {
        let id = shape.id();
        self.shapes.entry(id).or_insert(shape);
        id
    }

    pub(crate) fn remove(&mut self, id: u64) {
        self.shapes.remove(&id);
    }

    pub(crate) fn len(&self) -> usize {
        self.shapes.len()
    }

    pub(crate) fn write(&self, dir: &Path) -> Result<(), String> {
        for shape in self.shapes.values() {
            shape.write(dir)?;
        }
        Ok(())
    }
}

/// The record a draw's stages make (what `SavedInput::add` keeps): the program, whether each stage's header was read,
/// how many pixel input controls came from the draw's registers, and whether the descriptors fit a push layout.
/// Nothing is kept here. Err: the draw has no native record, by name.
fn record_of(
    push_fits: PushFits, prim: u32, vs: &Stage, ps: Option<&Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>, header_of: HeaderRecords,
) -> Result<(Program, bool, bool, usize, bool), &'static str> {
    if prim & 0x3F == RECT_LIST {
        return Err("rect_list_gs");
    }
    if vs.prepared.spec().base_instance_sgpr != instance_slot.map(instance_sgpr) {
        return Err("instance_form_differs");
    }
    if ps.is_some_and(|ps| ps.prepared.output().bary_gs.is_some()) {
        return Err("bary_gs");
    }
    let (vs_record, vs_header) = stage_record(vs, NGG_PGM_LO, header_of)?;
    let (mut ps_record, ps_header) = match ps {
        Some(ps) => {
            let (record, read) = stage_record(ps, PS_PGM_LO, header_of)?;
            (Some(record), read)
        }
        None => (None, false),
    };
    let mut controls = 0;
    if let Some(record) = ps_record.as_mut().filter(|_| !vs_header && ps_header) {
        controls = controls_from_registers(record, ctx)?;
    }
    let push = push_fits(&[vs.prepared.output()].into_iter().chain(ps.map(|ps| ps.prepared.output())).collect::<Vec<_>>());
    let (flags, sgpr_pc, bindings) = super::layout::layout_out((vs.prepared.output(), vs.prepared.spec().bindless), ps.map(|ps| (ps.prepared.output(), ps.prepared.spec().bindless)), push);
    let program = Program {
        vs: vs_record, ps: ps_record, push, sgpr_pc, flags, bindings,
        store_ids: NativeTags::from([NativeTag::Unformed(Unformed::SavedFrame)]),
    };
    // The record must encode (its own validation) before it is offered to the builder.
    program.encode().map_err(|_| "program_record_invalid")?;
    Ok((program, vs_header, ps_header, controls, push))
}

/// The presence word of a draw's pair (`rdna::translate::semantic::presence`, written at `presence_info_offset` of the pixel
/// stage's data): bit `i` is set when the vertex stage's output words have the semantic of pixel input `i`. Read from the two
/// shader objects' saved headers (the same words the canonical program's semantic interface is made from). All ones when either
/// stage has no header or no semantic arrays: the registers' interface then holds no input chosen by presence.
pub(crate) fn semantic_presence(vs_header: Option<u64>, ps_header: Option<u64>) -> u32 {
    semantic_presence_with(vs_header, ps_header, &capture::saved_header)
}

/// `semantic_presence`, with the header records read by `header_of` (a saved frame's own memory, or the mapped frame).
pub(crate) fn semantic_presence_with(vs_header: Option<u64>, ps_header: Option<u64>, header_of: HeaderRecords) -> u32 {
    let (Some(vs), Some(ps)) = (vs_header, ps_header) else { return u32::MAX };
    let (Some(vs), Some(ps)) = (header_of(vs, NGG_PGM_LO), header_of(ps, PS_PGM_LO)) else { return u32::MAX };
    match (super::super::store_id::recorded_semantics(&vs), super::super::store_id::recorded_semantics(&ps)) {
        (Some(outputs), Some(inputs)) => rdna::translate::semantic::presence(&outputs, &inputs),
        _ => u32::MAX,
    }
}

/// The shared store's key of the pair a draw's stages make (`shared::SharedKey`), for a lookup: the record `add`
/// makes, made canonical as the build makes it, without keeping anything. Err is the name the lookup answers: a pair
/// with no record is `store_miss` (as in a store built from the saved frame), a record the build cannot make
/// canonical is refused by the name `startup` gives it.
pub(crate) fn shared_key(prim: u32, vs: Stage, ps: Option<Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>) -> Result<u64, &'static str> {
    shared_key_with(crate::gpu::exec::push_fits_out, prim, &vs, ps.as_ref(), ctx, instance_slot)
}

/// `shared_key`, with whether the descriptors fit a push layout asked of `push_fits` (the native lane asks its own device).
pub(crate) fn shared_key_with(
    push_fits: PushFits, prim: u32, vs: &Stage, ps: Option<&Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>,
) -> Result<u64, &'static str> {
    shared_key_origin(push_fits, prim, vs, ps, ctx, instance_slot, false)
}

/// `shared_key_with`, for the whole-game set (`game_file`: the origin byte `Origin::GameFile` has) or a saved frame's store.
pub(crate) fn shared_key_origin(
    push_fits: PushFits, prim: u32, vs: &Stage, ps: Option<&Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>, game_file: bool,
) -> Result<u64, &'static str> {
    shared_key_origin_with(push_fits, prim, vs, ps, ctx, instance_slot, game_file, &capture::saved_header)
}

/// `shared_key_origin`, with the stages' header records read by `header_of`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shared_key_origin_with(
    push_fits: PushFits, prim: u32, vs: &Stage, ps: Option<&Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>, game_file: bool,
    header_of: HeaderRecords,
) -> Result<u64, &'static str> {
    let (program, ..) = record_of(push_fits, prim, vs, ps, ctx, instance_slot, header_of).map_err(|_| "store_miss")?;
    let canon = super::tool::canonical_program(program).map_err(super::tool::canonical_refusal)?;
    let origin = if game_file { super::shared::Origin::GameFile } else { super::shared::Origin::of(&canon) };
    // A bindless program's layout is the one fixed layout (`layout::native_layout`), whatever the stages the draw prepared hold.
    let mut canon = canon;
    if canon.vs.key_spec().is_ok_and(|s| s.bindless) {
        (canon.flags, canon.sgpr_pc, canon.bindings) = super::layout::native_layout();
        canon.push = true;
    }
    super::shared::SharedKey::of_origin(&canon, origin).map(|key| key.0).map_err(|_| "shader_control_differs")
}

/// The pair record id of two stages the way a draw would give it, for a lookup: the same record
/// `add` makes, without keeping it. `None` when the pair has no record (`add`'s refusals).
pub(crate) fn pair_id(prim: u32, vs: Stage, ps: Option<Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>) -> Option<u64> {
    SavedInput::default().add(0, prim, vs, ps, ctx, instance_slot).ok().map(|made| made.id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{Temp, sample};
    use super::super::super::store_id::{recorded_ps_input_controls, recorded_ps_input_raw_controls};

    /// A pixel header: the 0x1e prefix, then context pairs (SPI_PS_IN_CONTROL = `control`, DB_SHADER_CONTROL).
    fn pixel_stage(control: u32, extra: &[(u32, u32)]) -> StageRecord {
        let mut stage = sample().vs;
        stage.header[0x1a] = 1;
        let pairs: Vec<(u32, u32)> = [(SPI_PS_IN_CONTROL, control), (0x203, 0x10)].into_iter().chain(extra.iter().copied()).collect();
        stage.header[0x1b] = pairs.len() as u8;
        for (reg, value) in pairs {
            stage.header.extend_from_slice(&reg.to_le_bytes());
            stage.header.extend_from_slice(&value.to_le_bytes());
        }
        stage
    }

    fn registers(values: &[(u32, u32)]) -> impl Fn(u32) -> u32 + '_ {
        move |index| values.iter().find(|(reg, _)| *reg == index).map_or(0, |(_, value)| *value)
    }

    /// Without a device there is no push-descriptor limit: the descriptors do not fit.
    const NO_PUSH: PushFits = |_| false;

    /// A vertex stage that is only `s_endpgm`, translated in the plain form or with the start instance in user
    /// SGPR `base` (what `shaders::with_base_instance` makes of a real draw's stage).
    fn vertex(base: Option<u16>) -> Prepared {
        use crate::gpu::shaders::{Found, Local};
        let program = sample();
        let mut spec = program.vs.key_spec().unwrap();
        spec.user_base = 8;
        spec.base_instance_sgpr = base;
        let translated = crate::gpu::shaders::translate_code_unkept(&program.vs.code, program.vs.code_hash, spec).unwrap();
        let insts = std::sync::Arc::new(Local(std::sync::Arc::new(rdna::decode_program(&program.vs.code).unwrap())));
        let found = std::sync::Arc::new(Found {
            insts, tr: std::sync::Arc::new(Local(std::sync::Arc::new(translated))), resources: Vec::new(), res_addrs: Vec::new(),
            reads: Vec::new(), words: Vec::new(), unread: Vec::new(), data_loads: Vec::new(),
        });
        Prepared {
            stage: rdna::translate::Stage::Vertex, addr: 0x1000, found: found.into(), sgpr_data: Vec::new(),
            user: crate::gpu::shaders::UserData::new(&[]), map_gen: 0, images_gen: 0, cmp_images: 0, cmp_depth: 0,
            code_hash: program.vs.code_hash, ahead: 0,
        }
    }

    #[test]
    fn a_pair_in_the_base_instance_form_is_an_entry_of_its_own() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let (plain, based) = (vertex(None), vertex(Some(instance_sgpr(2))));
        let stage = |prepared| Stage { prepared, header: None };
        let ctx = |_: u32| 0;
        let mut input = SavedInput::default();
        let a = input.add_with(NO_PUSH, 0x10, 4, stage(&plain), None, &ctx, None).unwrap();
        let b = input.add_with(NO_PUSH, 0x20, 4, stage(&based), None, &ctx, Some(2)).unwrap();
        // Same code, same registers: two records, told apart by the form their spec records.
        assert_ne!(a.id, b.id);
        assert_eq!((a.instance_slot, b.instance_slot), (None, Some(2)));
        assert_eq!(input.pair_count(), 2);
        assert_eq!(input.programs[&a.id].vs.key_spec().unwrap().base_instance_sgpr, None);
        assert_eq!(input.programs[&b.id].vs.key_spec().unwrap().base_instance_sgpr, Some(10));
        // The same draw again gives the same pair, in either form.
        assert_eq!(input.add_with(NO_PUSH, 0x30, 4, stage(&plain), None, &ctx, None).unwrap().id, a.id);
        assert_eq!(input.add_with(NO_PUSH, 0x40, 4, stage(&based), None, &ctx, Some(2)).unwrap().id, b.id);
        assert_eq!(input.pair_count(), 2);
        assert_eq!(input.add_with(NO_PUSH, 0, 4, stage(&plain), None, &ctx, None).map(|made| made.id), Ok(a.id));
    }

    #[test]
    fn the_plain_form_record_is_what_the_stage_was_prepared_as() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // Where it must change nothing: a plain draw's record is made of the stage's own spec, as before.
        let plain = vertex(None);
        let mut input = SavedInput::default();
        let made = input.add_with(NO_PUSH, 0x10, 4, Stage { prepared: &plain, header: None }, None, &|_| 0, None).unwrap();
        assert_eq!(input.programs[&made.id].vs.spec, plain.tr.spec.to_words());
        assert_eq!(made.instance_slot, None);
    }

    #[test]
    fn the_form_asked_for_must_be_the_form_prepared() {
        let (plain, based) = (vertex(None), vertex(Some(instance_sgpr(2))));
        let mut input = SavedInput::default();
        let ctx = |_: u32| 0;
        assert_eq!(input.add_with(NO_PUSH, 0x10, 4, Stage { prepared: &plain, header: None }, None, &ctx, Some(2)).err(), Some("instance_form_differs"));
        assert_eq!(input.add_with(NO_PUSH, 0x10, 4, Stage { prepared: &based, header: None }, None, &ctx, None).err(), Some("instance_form_differs"));
        assert_eq!(input.add_with(NO_PUSH, 0x10, 4, Stage { prepared: &based, header: None }, None, &ctx, Some(3)).err(), Some("instance_form_differs"));
        assert_eq!(input.pair_count(), 0);
    }

    #[test]
    fn controls_missing_from_the_header_come_from_the_draws_registers() {
        let mut ps = pixel_stage(1, &[]);
        let regs = registers(&[(SPI_PS_IN_CONTROL, 2), (SPI_PS_INPUT_CNTL_0, 3 | 1 << 10), (SPI_PS_INPUT_CNTL_0 + 1, 1)]);
        assert_eq!(controls_from_registers(&mut ps, &regs), Ok(2));
        assert_eq!(ps.header[0x1b], 4);
        let inputs = recorded_ps_input_controls(&ps.header).unwrap();
        assert_eq!(inputs.len(), 2);
        assert_eq!((inputs[0].param, inputs[0].flat), (3, true));
        assert_eq!((inputs[1].param, inputs[1].flat), (1, false));
    }

    #[test]
    fn a_register_count_of_zero_declares_no_inputs() {
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[])), Ok(0));
        assert_eq!(recorded_ps_input_controls(&ps.header).unwrap().len(), 0);
    }

    #[test]
    fn other_differences_between_header_and_registers_refuse_by_name() {
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1 | 1 << 15)])), Err("ps_in_control_differs"));
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 1 << 19)])), Err("ps_input_control_bits"), "FP16_INTERP_MODE has no form");
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 1 << 25)])), Err("ps_input_control_bits"), "ATTR1_VALID has no form");
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 2)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 3)])), Err("ps_input_control_differs"));
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 2)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 2)])), Ok(0));
    }

    #[test]
    fn the_bits_the_decode_takes_without_reading_are_not_part_of_a_record() {
        // ROTATE_PC_PTR, the second-attribute block and LATE_PC_DEALLOC (stagedecode `Rule::Counted`): the draw's registers carry them, the record
        // does not, and a header pair that differs only in them is the same pair. Where it must change nothing: FP16 and ATTR1_VALID still refuse.
        let noise = PS_INPUT_CNTL_NO_EFFECT;
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1 | PS_IN_CONTROL_NO_EFFECT), (SPI_PS_INPUT_CNTL_0, 3 | 1 << 10 | noise)])), Ok(1));
        let mut clean = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut clean, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 3 | 1 << 10)])), Ok(1));
        assert_eq!(recorded_ps_input_raw_controls(&ps.header), recorded_ps_input_raw_controls(&clean.header), "the pair holds no no-effect bit");
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 2)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 2 | noise)])), Ok(0));
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 2 | noise)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 2)])), Ok(0));
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 2)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 3 | noise)])), Err("ps_input_control_differs"));
        // A passthrough input (OFFSET bit 5 with a parameter) depends on ROTATE_PC_PTR, which a record drops: refused by name, with or without it.
        for word in [0x21 | 1 << 10, 0x21 | 1 << 10 | 1 << 11, 0x3f, 0x20 | 1 << 10] {
            let mut ps = pixel_stage(1, &[]);
            assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, word)])), Err("ps_input_passthrough_unrecorded"), "{word:#x}");
        }
    }

    #[test]
    fn the_input_folder_reads_back_through_the_builders_own_readers() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut input = SavedInput::default();
        let mut program = sample();
        program.store_ids = NativeTags::from([NativeTag::Unformed(Unformed::SavedFrame)]);
        let (id, family) = (program.id(), Family(0x1000, 0));
        input.rows.entry(family).or_default().push(PairRow { id, vs: program.vs.id(), ps: None, draws: 1, store_ids: program.store_ids.clone() });
        input.counts.insert(family, Counts { draws: 1, recorded: 1, dropped: 0, busy: 0, cap: 0, unreadable: 0, missing: 0 });
        input.programs.insert(id, program.clone());
        let dir = Temp::new();
        let out = dir.0.join("input");
        input.write(&out).unwrap();
        let manifest = Manifest::read(&out).unwrap();
        let row = &manifest.complete(family).unwrap()[0];
        assert_eq!(super::super::tool::read_program(&out, row).unwrap().store_ids, program.store_ids);
        assert_eq!(SavedInput::default().write(&dir.0.join("empty")), Err("no_pairs".to_string()));
        assert_eq!(format!("{}", NativeTag::Unformed(Unformed::SavedFrame)), "unformed:saved_frame");
    }
}
