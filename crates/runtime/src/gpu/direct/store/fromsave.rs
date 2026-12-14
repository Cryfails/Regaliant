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
//!   prefix with no stage kind or semantic words. A native draw key can carry a proven vertex output layout
//!   in that record. With the vertex kind absent the pixel inputs still come from the pixel stage's
//!   registered controls alone (`pixel_input_controls`).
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
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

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

/// What a draw's own registers prove of a vertex stage with no shader object (the eboot's own): the command-proven vertex output layout
/// (PA_CL_VS_OUT_CNTL, the one the stage's prepared spec carries) and that the stage exports no parameter (`no_params`). The live
/// key (`stagedecode::Book::shared_key`) records both, so a saved-frame record of the same draw has to as well: without the layout
/// the record of a stage that exports POS1 is refused `vs_out_layout_unrecorded` and the store build could never hold the variant
/// the draw looks up. The default proves nothing (the record then has neither).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeaderlessProof {
    pub vs_out: Option<u32>,
    pub no_params: bool,
}

impl HeaderlessProof {
    /// The proofs the command's registers give for `vs` (none for a stage with a shader object, whose header says it all). A register
    /// counts only when the command wrote it. `has_ps`: the draw has a pixel stage (its inputs are what `no_params` is about).
    pub(crate) fn of(regs: &crate::gpu::native_frame::regs::Regs, vs: &Stage, has_ps: bool) -> Self {
        if vs.header.is_some() {
            return Self::default();
        }
        let written = |addr: u32| regs.proven_addr(addr).then(|| regs.by_addr(addr));
        // PA_CL_VS_OUT_CNTL, SPI_VS_OUT_CONFIG, SPI_PS_IN_CONTROL and SPI_PS_INPUT_CNTL_0 by byte address.
        let vs_out = vs.prepared.spec().vs_out
            .filter(|&word| written(0x2881c).is_some_and(|raw| word == raw & rdna::translate::posexport::MASK));
        let no_params = has_ps
            && written(0x286c4).is_some_and(|raw| raw & 0x80 != 0)
            && crate::gpu::native_frame::stagedecode::exports_no_parameter(vs.prepared.insts())
            && written(0x286d8).is_some_and(|control| (0..pixel_input_total(control).min(32)).all(|i| written(0x28644 + 4 * i).is_some()));
        Self { vs_out, no_params }
    }
}

/// What a stage's record needs of a prepared stage: its decoded code, its translation's spec and output, and the plan
/// it was translated under. Implemented by the old core's `Prepared` (the store tool) and by the native lane's own
/// stage decode (`native_frame::stagedecode`).
pub(crate) trait StageView {
    fn insts(&self) -> &[rdna::Inst];
    /// Exact source words retained by the native reader. The reference capture
    /// can still reconstruct and validate the encoding when it has only IR.
    fn code_words(&self) -> Option<&[u32]> { None }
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

/// A stage without a shader object has no semantic arrays. The native draw can record its
/// proven PA_CL_VS_OUT_CNTL without claiming the stage has an object header.
fn absent_header(draw_vs_out: Option<u32>) -> Vec<u8> {
    let mut header = vec![0; 0x1e + 8 * usize::from(draw_vs_out.is_some())];
    if let Some(word) = draw_vs_out {
        header[0x1b] = 1;
        header[0x1e..0x22].copy_from_slice(&PA_CL_VS_OUT_CNTL_PAIR.to_le_bytes());
        header[0x22..0x26].copy_from_slice(&word.to_le_bytes());
    }
    header
}

/// A stage with no shader object (the eboot's own) that its draw proves exports no parameter has what the header of such a stage
/// records: an empty semantic output array (no exported word names a semantic). The vertex kind and a zero count are all it takes.
fn mark_exports_none(vs: &mut StageRecord) {
    vs.header[0x1a] = 2;
    vs.header[0x16..0x18].copy_from_slice(&0u16.to_le_bytes());
}

/// Whether the pixel stage's per-vertex inputs are the ones the game's own mapping gives a vertex stage that exports nothing: the
/// header's semantic words and `SPI_PS_IN_CONTROL` agree on the count, the draw declares at least that many interpolants (an extra
/// one is never read) with every other field of the control equal. Each draw control must actually select the
/// default specified by the semantic word, including interpolation and half-width fields. No output slot can supply it.
fn pixel_inputs_unproduced(ps: &StageRecord, ctx: &dyn Fn(u32) -> u32) -> bool {
    use super::super::store_id::{recorded_ps_in_control, recorded_semantics};
    let (Some(words), Some(header)) = (recorded_semantics(&ps.header), recorded_ps_in_control(&ps.header)) else { return false };
    let declared = ctx(SPI_PS_IN_CONTROL);
    if pixel_primitive_input_count(declared) != 0 || pixel_primitive_input_count(header) != 0 {
        return false;
    }
    let count = (header & PS_VERTEX_INPUT_COUNT_MASK) as usize;
    (header ^ declared) & !PS_VERTEX_INPUT_COUNT_MASK & !PS_IN_CONTROL_NO_EFFECT == 0
        && words.len() == count
        && (declared & PS_VERTEX_INPUT_COUNT_MASK) as usize >= count
        && words.iter().enumerate().all(|(i, word)| {
            let control = ctx(SPI_PS_INPUT_CNTL_0 + i as u32);
            control == crate::hle::libs::agc::ps_input_cntl(*word, None)
        })
}

/// `pixel_inputs_unproduced`, or the same interface where a draw control reads a parameter slot the vertex stage never writes (OFFSET
/// below 0x20 under NO_PC_EXPORT, as the live overlay pair's controls 0 and 1): admitted only when the pixel code provably reads no such
/// attribute (`read`, `stagedecode::pixel_attributes_read`; None is no proof). No instruction then sees the empty slot, and the program's
/// result is the one the game's mapping gives (each input its DEFAULT_VAL). An attribute the code reads must still select its default
/// exactly; an unread control may only name a slot, a default and flat shading (any other form stays refused), and the header checks are
/// those of `pixel_inputs_unproduced`. Nothing here selects a default the draw did not ask for in an input the program consumes.
fn pixel_inputs_unproduced_or_unread(ps: &StageRecord, ctx: &dyn Fn(u32) -> u32, read: Option<&BTreeSet<u32>>) -> bool {
    pixel_inputs_unread_refusal(ps, ctx, read).is_none()
}

/// `pixel_inputs_unproduced_or_unread` as the name of the first clause that refuses the draw's pixel interface (None: admitted). The
/// verdict is the same; the name says which proof the draw lacks, so a draw that keeps its registers' interface (and so a key that
/// no default-form store entry holds) is told apart by cause: a header with no semantic words, an attribute the pixel code reads from
/// a slot nothing writes, reads that cannot be proved, or a control or count the header does not agree with.
fn pixel_inputs_unread_refusal(ps: &StageRecord, ctx: &dyn Fn(u32) -> u32, read: Option<&BTreeSet<u32>>) -> Option<&'static str> {
    use super::super::store_id::{recorded_ps_in_control, recorded_semantics};
    let (Some(words), Some(header)) = (recorded_semantics(&ps.header), recorded_ps_in_control(&ps.header)) else { return Some("ps_header_no_semantics") };
    let declared = ctx(SPI_PS_IN_CONTROL);
    // The exact-default shortcut proves only the semantic words present in the header.
    // Even if that prefix matches, no consumed attribute may fall outside it. Extra
    // controls need positive evidence that the program leaves them unused.
    let supplied = (declared & PS_VERTEX_INPUT_COUNT_MASK) as usize;
    if supplied > 32 {
        return Some("ps_in_control_count_over_32");
    }
    if read.is_some_and(|attrs| attrs.iter().any(|&i| i as usize >= words.len())) {
        return Some("attribute_read_beyond_header");
    }
    if supplied == words.len() && pixel_inputs_unproduced(ps, ctx) {
        return None;
    }
    let Some(read) = read else { return Some("attribute_reads_unproven") };
    if pixel_primitive_input_count(declared) != 0 || pixel_primitive_input_count(header) != 0 {
        return Some("primitive_inputs");
    }
    let count = (header & PS_VERTEX_INPUT_COUNT_MASK) as usize;
    if (header ^ declared) & !PS_VERTEX_INPUT_COUNT_MASK & !PS_IN_CONTROL_NO_EFFECT != 0 || words.len() != count || supplied < count {
        return Some("ps_in_control_differs");
    }
    for i in 0..supplied {
        let control = ctx(SPI_PS_INPUT_CNTL_0 + i as u32);
        if read.contains(&(i as u32)) {
            if !words.get(i).is_some_and(|word| control == crate::hle::libs::agc::ps_input_cntl(*word, None)) {
                return Some("read_attribute_not_default");
            }
        } else if control & !0x73f != 0 {
            return Some("unread_control_form");
        }
    }
    None
}

/// Reads the header record of the shader object at an address for a stage whose program register is `program_lo`
/// (`capture::saved_header`'s record): from the process's mapped frame, or from a saved frame's own memory.
pub(crate) type HeaderRecords<'a> = &'a dyn Fn(u64, u32) -> Option<Vec<u8>>;

fn stage_record(stage: &Stage, program_lo: u32, header_of: HeaderRecords, draw_vs_out: Option<u32>) -> Result<(StageRecord, bool), &'static str> {
    let p = stage.prepared;
    let code = match p.code_words() {
        Some(words) if !words.is_empty() && crate::gpu::native_frame::compute::content_hash(words) == p.code_hash() => words.to_vec(),
        Some(_) => return Err("code_words_unread"),
        None => capture::code_words(p.insts(), p.code_hash()).ok_or("code_words_unread")?,
    };
    let spec = p.spec();
    if spec.code_base != 0 {
        return Err("spec_code_base");
    }
    let (header, read) = match stage.header {
        Some(h) => (header_of(h, program_lo).ok_or("header_unreadable")?, true),
        None => (absent_header(draw_vs_out), false),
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

use crate::gpu::native_frame::stagedecode::{
    native_ps_input_control_valid, pixel_fp16, pixel_input_dup_inert, pixel_input_passthrough, pixel_input_total, pixel_primitive_input_count,
    pixel_input_valid_inert, primitive_export_count, primitive_input_default, PRIM_INTERP_CONTROL_UNRECORDED, PRIM_INTERP_PRODUCER_UNSUPPORTED,
    PS_INPUT_CNTL_NO_EFFECT, PS_IN_CONTROL_COUNT, PS_IN_CONTROL_NO_EFFECT, PS_PRIMITIVE_INPUT_COUNT_MASK, PS_VERTEX_INPUT_COUNT_MASK,
};
/// Context register dword indices from 0x28000.
const SPI_PS_IN_CONTROL: u32 = 0x1b6;
const SPI_PS_INPUT_CNTL_0: u32 = 0x191;
const SPI_VS_OUT_CONFIG: u32 = 0x1b1;
const PA_CL_VS_OUT_CNTL_PAIR: u32 = 0x207;

/// The bits of an SPI_PS_INPUT_CNTL_n word that a record of a registered pair holds (L13f, L13g). Dropped: the bits the decode takes without reading
/// (`PS_INPUT_CNTL_NO_EFFECT`: ROTATE_PC_PTR, the second-attribute block), DUP of a 32-bit input (`pixel_input_dup_inert`), and ATTR0_VALID and ATTR1_VALID of a
/// 32-bit input (FP16_INTERP_MODE clear). The sources set the two valid bits only with FP16_INTERP_MODE (Mesa `radv_ps_input_type_bits` and radeonsi
/// `si_emit_spi_map`: "this must be set if FP16_INTERP_MODE is set", "must be set even if only the high 16 bits are used"), so for a 32-bit input they are no
/// source's way to say anything; this is the best evidence, not a definition (an interpolant of a 32-bit input is the parameter's 32-bit value, which is
/// what the PC way computes, `rdna::translate` widens a half exactly and interpolates in f32). Kept: for a 16-bit input (FP16_INTERP_MODE) the whole second-attribute
/// block, which names its second half, and ROTATE_PC_PTR of a passthrough input (the strict vertex order).
fn record_control(raw: u32) -> u32 {
    let mut inert = PS_INPUT_CNTL_NO_EFFECT | pixel_input_dup_inert(raw) | pixel_input_valid_inert(raw);
    if pixel_fp16(raw) != 0 {
        inert &= !(0xf << 20);
    }
    if pixel_input_passthrough(raw) != 0 {
        inert &= !(1 << 11);
    }
    raw & !inert
}

/// Whether a record can hold the word `reg` (`record_control` of a register): a word the decode makes a form of (`native_ps_input_control_valid`: every
/// combination of FP16_INTERP_MODE, ATTR0_VALID and ATTR1_VALID, the 16-bit form beside the passthrough form or a CYL_WRAP channel, OFFSET 0x20 with FLAT_SHADE and a
/// DEFAULT_VAL of 1 to 3 as the DEFAULT_VAL constant; DUP with the 16-bit form and the reserved bits 6, 7, 12 and 26 to 31 are the words no source defines),
/// with the fields a record carries. The record carries a wrapped channel (CYL_WRAP, bits 13 to 16) and a point sprite word (PT_SPRITE_TEX, bit 17, and
/// PT_SPRITE_TEX_ATTR1 of a 16-bit input) as the word: the stage's own spec words (`PsWords::cyl_wrap`, `PsWords::sprite`) come from the draw that made the
/// record (`StageView::spec`), which refused the draw by name when the primitive was not a point list or the sprite state was off
/// (`stagedecode::pixel_sprites`), and a device without per-vertex values refuses the wrapped channel in the translation (`cyl_wrap_unoffered`). A per-vertex
/// record (`primitive`: the draw has per-primitive inputs) takes the decode's validity alone; the others also name the fields they carry. Cost: a few bit tests.
fn record_control_valid(reg: u32, primitive: bool) -> bool {
    const CARRIED: u32 = 0x73f | 1 << 11 | 0xf << 13 | 1 << 17 | 1 << 19 | 0xf << 20 | 3 << 24;
    if !primitive && reg & !CARRIED != 0 {
        return false;
    }
    native_ps_input_control_valid(reg)
}

/// Keep the draw's controls for a headerless vertex stage or for an explicit per-primitive
/// default. Append each missing SPI_PS_INPUT_CNTL_<i> to the pixel header from the draw's
/// registers. The primitive tail must be present as raw words even with both semantic arrays.
/// Returns how many pairs were added.
///
/// `cover`: the number of interpolants the record must hold for the pixel code (0: the draw's own count, as every record before the
/// registers' interface of `register_interface`). An interpolant the pixel code reads past the draw's NUM_INTERP is never set up by the
/// hardware (nothing writes it); the record gives it the constant of its own SPI_PS_INPUT_CNTL_n DEFAULT_VAL (OFFSET 0x20, the
/// register's DEFAULT_VAL bits 9:8, the register as the draw's state holds it), and its NUM_INTERP counts it.
fn controls_from_registers(ps: &mut StageRecord, ctx: &dyn Fn(u32) -> u32, cover: u32) -> Result<usize, &'static str> {
    controls_from_registers_with(ps, ctx, cover, false)
}

/// `controls_from_registers` where the pair has a producer for the per-primitive tail (`tail_producer`: N22-PS4, `record_primitive_producer_with`): the tail
/// words are then the producer's controls (OFFSET names its primitive parameter, FLAT_SHADE set) and are recorded as they are, the same bit rules
/// as a vertex input's word (`record_control_valid`); with none the tail must be RADV's constant default form.
fn controls_from_registers_with(ps: &mut StageRecord, ctx: &dyn Fn(u32) -> u32, cover: u32, tail_producer: bool) -> Result<usize, &'static str> {
    let header = &mut ps.header;
    let cx = usize::from(*header.get(0x1b).ok_or("pixel_header")?);
    let pairs = header.get(0x1e..0x1e + 8 * cx).ok_or("pixel_header")?.to_vec();
    let value = |id: u32| {
        let mut found = pairs.chunks_exact(8).filter(|p| u32::from_le_bytes(p[..4].try_into().unwrap()) == id)
            .map(|p| u32::from_le_bytes(p[4..].try_into().unwrap()));
        (found.next(), found.next())
    };
    // The registers are what the draw ran with. Counts can be set by the draw's interface
    // (RADV emits NUM_PRIM_INTERP here on GFX10.3); unrelated bits must agree with the header.
    let mut declared = ctx(SPI_PS_IN_CONTROL);
    let primitive_count = pixel_primitive_input_count(declared);
    let header_word = match value(SPI_PS_IN_CONTROL) {
        (Some(word), None) => word,
        _ => return Err("pixel_header"),
    };
    // LATE_PC_DEALLOC only paces the wave's parameter-cache release (native_frame::stagedecode, `Rule::Counted`): a record does not depend on it.
    let mut count_bits = PS_VERTEX_INPUT_COUNT_MASK;
    if primitive_count != 0 {
        count_bits |= PS_PRIMITIVE_INPUT_COUNT_MASK;
    }
    if (header_word ^ declared) & !count_bits & !PS_IN_CONTROL_NO_EFFECT != 0 {
        return Err("ps_in_control_differs");
    }
    let vertex_count = declared & PS_VERTEX_INPUT_COUNT_MASK;
    let count = pixel_input_total(declared);
    if count > 32 {
        return Err(PS_IN_CONTROL_COUNT);
    }
    let mut added = Vec::new();
    for index in 0..count {
        let raw = ctx(SPI_PS_INPUT_CNTL_0 + index);
        if index >= vertex_count && !tail_producer && !primitive_input_default(raw) {
            return Err(PRIM_INTERP_PRODUCER_UNSUPPORTED);
        }
        // The word a record holds (`record_control`): the bits the decode takes without reading are not part of it.
        let reg = record_control(raw);
        match value(SPI_PS_INPUT_CNTL_0 + index) {
            (Some(registered), None) if record_control(registered) == reg => {}
            (Some(_), _) => return Err("ps_input_control_differs"),
            (None, _) => {
                if !record_control_valid(reg, primitive_count != 0) {
                    return Err("ps_input_control_bits");
                }
                added.extend_from_slice(&(SPI_PS_INPUT_CNTL_0 + index).to_le_bytes());
                added.extend_from_slice(&reg.to_le_bytes());
            }
        }
    }
    // The interpolants the pixel code reads past the draw's count (`cover`): each is the constant of its register's DEFAULT_VAL. With
    // per-primitive inputs the vertex inputs and the tail are two arrays and none is added (the caller keeps its refusal).
    if primitive_count == 0 && cover > count {
        if cover > 32 {
            return Err(PS_IN_CONTROL_COUNT);
        }
        for index in count..cover {
            let reg = 0x20 | ctx(SPI_PS_INPUT_CNTL_0 + index) & (3 << 8);
            match value(SPI_PS_INPUT_CNTL_0 + index) {
                (Some(registered), None) if registered == reg => {}
                (Some(_), _) => return Err("ps_input_control_differs"),
                (None, _) => {
                    added.extend_from_slice(&(SPI_PS_INPUT_CNTL_0 + index).to_le_bytes());
                    added.extend_from_slice(&reg.to_le_bytes());
                }
            }
        }
        declared = declared & !PS_VERTEX_INPUT_COUNT_MASK | cover;
    }
    let n = added.len() / 8;
    let new_count = u8::try_from(cx + n).map_err(|_| "pixel_header")?;
    let at = 0x1e + 8 * cx;
    header.splice(at..at, added);
    header[0x1b] = new_count;
    // The interpolant count the draw ran with.
    if let Some(slot) = (0..cx).map(|i| 0x1e + 8 * i).find(|&at| u32::from_le_bytes(header[at..at + 4].try_into().unwrap()) == SPI_PS_IN_CONTROL) {
        header[slot + 4..slot + 8].copy_from_slice(&(declared & !PS_IN_CONTROL_NO_EFFECT | header_word & PS_IN_CONTROL_NO_EFFECT).to_le_bytes());
    }
    Ok(n)
}

/// Whether a refusal of the game's mapping is one the registers' interface answers (L13f): the two names of a pixel input the mapping cannot
/// supply, `ps_input_semantic_absent` and `pixel_input_control`. Every other name (`pixel_input_differs` among them: a producer the vertex
/// stage has and the draw's control reads differently) stays a refusal.
pub(super) fn register_interface_reason(name: &str) -> bool {
    name == rdna::translate::semantic::ABSENT || name == super::tool::PIXEL_INPUT_CONTROL
}

/// A vertex header without its semantic arrays: the stage kind byte is 0 (no arrays, as the header of a stage with no shader object has)
/// and the output words are gone, so the pair is made from the draw's own SPI_PS_INPUT_CNTL registers (`declared_pixel_controls` has no
/// outputs and the pixel header's registered pairs decide). Every register pair of the header stays. Only the vertex kind has the form.
fn drop_vertex_semantics(header: &mut Vec<u8>) -> Result<(), &'static str> {
    if header.get(0x1a) != Some(&2) {
        return Err("vertex_header");
    }
    let pairs = usize::from(header[0x1b]) + usize::from(*header.get(0x1c).ok_or("vertex_header")?);
    let end = 0x1e + 8 * pairs;
    if header.len() < end {
        return Err("vertex_header");
    }
    header.truncate(end);
    header[0x1a] = 0;
    header[0x16] = 0;
    header[0x17] = 0;
    Ok(())
}

/// The registers' interface of a draw the game's own mapping cannot explain (L13f). SPI_PS_INPUT_CNTL_n is what the hardware ran with, and
/// a pixel input whose parameter no vertex export writes has no value the game's vertex stage gave: the pair gives it the constant of that
/// register's DEFAULT_VAL (0 to 3: 0,0,0,0 / 0,0,0,1 / 1,1,1,0 / 1,1,1,1; RDNA 2 register reference, SPI_PS_INPUT_CNTL_n), which is what
/// `tool::linked_pixel_controls` does for every input of a vertex stage with no semantic arrays (`semantic::linked_inputs` and its raw
/// branch). The vertex stage's semantic arrays are dropped (`drop_vertex_semantics`) so that branch decides; the pixel stage's header gets
/// the draw's controls as raw pairs (`controls_from_registers`), and every interpolant the pixel code reads past the draw's count a constant
/// pair of its own register's DEFAULT_VAL (the code's own reads decide how many: `pixel_attributes_read`; without that proof the pixel
/// header's declared words do). Returns how many pairs were added.
///
/// What it takes only where the game's mapping refused (`register_interface_reason`): a draw the mapping accepts keeps its key. The pair
/// is a new key: a store built before this has no entry for it (the whole-game store is rebuilt, or the entry is made on the first draw).
/// Refused still, with the name the mapping gave: a control of a form the translator has no input for (`ps_input_of`: OFFSET 0x20 with
/// FLAT_SHADE and a DEFAULT_VAL of 1 to 3, a word no source defines), a passthrough input whose parameter nothing writes (the per-vertex raw
/// value of an unwritten slot has no DEFAULT_VAL form), an input the draw's FP16 bits or per-primitive tail change, and a pair whose own
/// header registers differ from the draw's.
pub(super) fn register_interface(
    vs: &mut StageRecord, ps: &mut StageRecord, ctx: &dyn Fn(u32) -> u32, read: Option<&BTreeSet<u32>>,
) -> Result<usize, &'static str> {
    use super::super::store_id::recorded_semantics;
    let words = recorded_semantics(&ps.header).map_or(0, |words| words.len());
    let cover = read.map_or(words, |attrs| attrs.last().map_or(0, |&last| last as usize + 1));
    let cover = u32::try_from(cover).map_err(|_| PS_IN_CONTROL_COUNT)?;
    let added = controls_from_registers(ps, ctx, cover)?;
    drop_vertex_semantics(&mut vs.header)?;
    Ok(added)
}

/// Record the proven draw-time zero primitive export count when the vertex header lacks the
/// register. Preserve a matching source pair and refuse an ambiguous or nonzero producer.
fn record_primitive_producer(vs: &mut StageRecord, out_config: u32) -> Result<(), &'static str> {
    record_primitive_producer_with(vs, out_config, false)
}

/// `record_primitive_producer` where a nonzero primitive export count has a producer (`producer`: the vertex stage is the mesh form and the device offers the
/// mesh stage, `stagedecode::primitive_inputs_have_producer`): the count is then kept as the draw has it, and the header's own register must agree.
fn record_primitive_producer_with(vs: &mut StageRecord, out_config: u32, producer: bool) -> Result<(), &'static str> {
    if primitive_export_count(out_config) != 0 && !producer {
        return Err(PRIM_INTERP_PRODUCER_UNSUPPORTED);
    }
    let header = &mut vs.header;
    let cx = usize::from(*header.get(0x1b).ok_or("vertex_header")?);
    let at = 0x1e + 8 * cx;
    let pairs = header.get(0x1e..at).ok_or("vertex_header")?;
    let mut matching = pairs.chunks_exact(8).filter(|p| u32::from_le_bytes(p[..4].try_into().unwrap()) == SPI_VS_OUT_CONFIG);
    if let Some(pair) = matching.next() {
        let recorded = u32::from_le_bytes(pair[4..].try_into().unwrap());
        if (primitive_export_count(recorded) != 0 && !producer) || matching.next().is_some()
            || (producer && primitive_export_count(recorded) != primitive_export_count(out_config))
        {
            return Err(PRIM_INTERP_PRODUCER_UNSUPPORTED);
        }
        return Ok(());
    }
    header[0x1b] = u8::try_from(cx + 1).map_err(|_| "vertex_header")?;
    header.splice(at..at, SPI_VS_OUT_CONFIG.to_le_bytes().into_iter().chain(out_config.to_le_bytes()));
    Ok(())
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
        self.add_with(crate::gpu::native_frame::stagedecode::push_fits, at, prim, vs, ps, ctx, instance_slot, HeaderlessProof::default())
    }

    /// `add`, for a draw whose registers prove what its headerless vertex stage exports (`HeaderlessProof::of`): the record is the one
    /// the live key makes of the same draw, so the build holds the entry the draw looks up.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_proven(&mut self, at: u64, prim: u32, vs: Stage, ps: Option<Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>, proof: HeaderlessProof) -> Result<Made, &'static str> {
        // This is storecap's native path. Use the same portable layout rule
        // as live stage decoding and whole-store relayout, even on an
        // adapter that can push more descriptors than the portable limit.
        self.add_with(crate::gpu::native_frame::stagedecode::push_fits, at, prim, vs, ps, ctx, instance_slot, proof)
    }

    /// `add_proven`, with the stages' header records read by `header_of`: a stage whose header is the object the game's executable places
    /// for its code (`PlacedObjects`) takes that object's record, as the live key (`stagedecode::Book::shared_key`) and the whole-game set do.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_proven_with(
        &mut self, at: u64, prim: u32, vs: Stage, ps: Option<Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>, proof: HeaderlessProof,
        header_of: HeaderRecords,
    ) -> Result<Made, &'static str> {
        self.add_family(crate::gpu::native_frame::stagedecode::push_fits, Family(at, 0), prim, vs, ps, ctx, instance_slot, proof, header_of)
    }

    /// `add_proven`, with whether the stages' descriptors fit a push layout asked of `push_fits` (the device's limit).
    #[allow(clippy::too_many_arguments)]
    fn add_with(&mut self, push_fits: PushFits, at: u64, prim: u32, vs: Stage, ps: Option<Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>, proof: HeaderlessProof) -> Result<Made, &'static str> {
        self.add_family(push_fits, Family(at, 0), prim, vs, ps, ctx, instance_slot, proof, &capture::saved_header)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_family(
        &mut self, push_fits: PushFits, family: Family, prim: u32, vs: Stage, ps: Option<Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>,
        proof: HeaderlessProof, header_of: HeaderRecords,
    ) -> Result<Made, &'static str> {
        let (program, vs_header, ps_header, controls, push) = record_of(push_fits, prim, &vs, ps.as_ref(), ctx, instance_slot, header_of, proof.vs_out, proof.no_params)?;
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
#[allow(clippy::too_many_arguments)]
fn record_of(
    push_fits: PushFits, prim: u32, vs: &Stage, ps: Option<&Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>, header_of: HeaderRecords,
    draw_vs_out: Option<u32>, no_params: bool,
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
    let (mut vs_record, vs_header) = stage_record(vs, NGG_PGM_LO, header_of, draw_vs_out)?;
    let (mut ps_record, ps_header) = match ps {
        Some(ps) => {
            let (record, read) = stage_record(ps, PS_PGM_LO, header_of, None)?;
            (Some(record), read)
        }
        None => (None, false),
    };
    let mut controls = 0;
    let has_primitive_inputs = ps.is_some() && pixel_primitive_input_count(ctx(SPI_PS_IN_CONTROL)) != 0;
    if !has_primitive_inputs && ps_record.as_ref().is_some_and(|record| {
        super::super::store_id::recorded_ps_in_control(&record.header).is_some_and(|value| pixel_primitive_input_count(value) != 0)
    }) {
        return Err("ps_in_control_differs");
    }
    // A stage with no shader object that the draw proves exports no parameter (`Book::shared_key`) has the empty semantic output array of
    // such a header; where the pixel stage's own semantic words and the draw's registers agree with the game's mapping for it (an input
    // no vertex word has takes DEFAULT_VAL), that mapping decides the interface, as it does for a registered pair. A control that reads
    // the never-written slot instead is admitted only for an attribute the pixel code provably never reads (`pixel_attributes_read`).
    let unproduced = no_params && !vs_header && ps_header && !has_primitive_inputs
        && ps_record.as_ref().is_some_and(|record| {
            let read = ps.and_then(|ps| crate::gpu::native_frame::stagedecode::pixel_attributes_read(ps.prepared.insts()));
            let refusal = pixel_inputs_unread_refusal(record, ctx, read.as_ref());
            // The draw keeps its registers' interface: its key is then one no default-form entry holds. Say which proof it lacks.
            if let Some(cause) = refusal && trace_key_refusal() {
                let in_control = ctx(SPI_PS_IN_CONTROL);
                let controls = (0..pixel_input_total(in_control).min(32)).map(|i| ctx(SPI_PS_INPUT_CNTL_0 + i)).collect::<Vec<_>>();
                crate::info!(
                    "NFRAME LIVE GRAPHICS_INTERFACE_KEPT cause={cause} vs={:016x} ps={:016x?} in_control={in_control:08x} controls={controls:08x?} reads={read:?}",
                    vs.prepared.code_hash(), ps.map(|stage| stage.prepared.code_hash()),
                );
            }
            refusal.is_none()
        });
    if unproduced {
        mark_exports_none(&mut vs_record);
    }
    if let Some(record) = ps_record.as_mut().filter(|_| has_primitive_inputs || !vs_header && ps_header && !unproduced) {
        if has_primitive_inputs {
            if !ps_header {
                return Err(PRIM_INTERP_CONTROL_UNRECORDED);
            }
            // The producer of the tail: the vertex stage is the mesh form (a geometry set's stage) and the device offers the mesh stage.
            let producer = matches!(vs.prepared.spec().stage, rdna::translate::Stage::MeshGs(_))
                && crate::gpu::native_frame::stagedecode::primitive_inputs_have_producer(
                    crate::gpu::offer_mesh::is_enabled(), primitive_export_count(ctx(SPI_VS_OUT_CONFIG)), false);
            record_primitive_producer_with(&mut vs_record, ctx(SPI_VS_OUT_CONFIG), producer)?;
            controls = controls_from_registers_with(record, ctx, 0, producer)?;
        } else {
            controls = controls_from_registers(record, ctx, 0)?;
        }
    }
    if let (Some(stage), Some(record)) = (ps, ps_record.as_mut()) {
        let read = crate::gpu::native_frame::stagedecode::pixel_attributes_read(stage.prepared.insts());
        let checked = super::tool::check_draw_interface(&vs_record.header, &record.header, read.as_ref(),
            pixel_input_total(ctx(SPI_PS_IN_CONTROL)), |i| ctx(SPI_PS_INPUT_CNTL_0 + i));
        if let Err(name) = checked {
            // L13f: the game's mapping cannot give this draw's inputs (they have no producer in the vertex stage's words, or the pixel code
            // reads one past the draw's count). The draw is built on its own registers: each input the vertex stage does not write is the
            // constant of the register's DEFAULT_VAL (`register_interface`). Every other refusal keeps its name.
            if has_primitive_inputs || !register_interface_reason(name) {
                return Err(name);
            }
            controls = register_interface(&mut vs_record, record, ctx, read.as_ref()).map_err(|_| name)?;
        }
    }
    let push = push_fits(&[vs.prepared.output()].into_iter().chain(ps.map(|ps| ps.prepared.output())).collect::<Vec<_>>());
    let (flags, sgpr_pc, bindings) = super::layout::layout_out_for(vs.prepared.spec().stage, (vs.prepared.output(), vs.prepared.spec().bindless), ps.map(|ps| (ps.prepared.output(), ps.prepared.spec().bindless)), push);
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

/// A shader object of the game's executable that the game's own data places for code at a guest address (`ebootset`): where the
/// object is, its stage byte (1 pixel, 2 vertex, 6 geometry), the hash of the code words a draw decodes (`wholeset::Stage::code_hash`),
/// the object's header record (`wholeset::file_header`: the record the whole-game set builds the pair from) and the start-instance
/// slot it names. Every field is read from the executable's file; nothing is made up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlacedObject {
    pub at: u64,
    pub kind: u8,
    pub code_hash: u64,
    pub record: Vec<u8>,
    pub instance_slot: Option<u8>,
}

/// The executable's built-in graphics objects by the guest address of their code (the image's address plus the base it is loaded
/// at). Such a stage has no object beside its code, so the draw finds none there; the whole-game set holds its pair under the object's
/// record. A code address two objects claim answers `eboot_object_unresolved`, one whose object does not read its stage's own name.
#[derive(Debug, Default)]
pub(crate) struct PlacedObjects {
    by_code: BTreeMap<u64, Result<PlacedObject, &'static str>>,
    /// Why there are none: the executable was not read (`ebootset::EbootSet::unread`) or the live process names no game folder.
    pub unread: Option<&'static str>,
}

impl PlacedObjects {
    /// The graphics objects of `<game>/eboot.bin` (read as the whole-game set reads it), at the guest `base` its image is loaded at.
    pub(crate) fn of_game(game: &Path, base: u64) -> Self {
        Self::of_set(&super::ebootset::read(game), base)
    }

    fn of_set(set: &super::ebootset::EbootSet, base: u64) -> Self {
        let mut by_code: BTreeMap<u64, Result<PlacedObject, &'static str>> = BTreeMap::new();
        for g in &set.graphics {
            let Some(code) = base.checked_add(g.code_at) else { continue };
            let made = placed_object(g, base);
            match by_code.get(&code) {
                None => {
                    by_code.insert(code, made);
                }
                Some(Ok(old)) if made.as_ref().is_ok_and(|new| new == old) => {}
                Some(_) => {
                    by_code.insert(code, Err(super::ebootset::UNRESOLVED));
                }
            }
        }
        Self { by_code, unread: set.unread }
    }

    /// Test fixtures: the objects by code address as given.
    #[cfg(test)]
    pub(crate) fn of_entries(entries: impl IntoIterator<Item = (u64, Result<PlacedObject, &'static str>)>) -> Self {
        Self { by_code: entries.into_iter().collect(), unread: None }
    }

    /// The object placed for the code at guest address `code`, or the name of why the placement does not hold; None: none is placed.
    pub(crate) fn get(&self, code: u64) -> Option<Result<&PlacedObject, &'static str>> {
        self.by_code.get(&code).map(|found| found.as_ref().map_err(|name| *name))
    }

    pub(crate) fn len(&self) -> usize {
        self.by_code.len()
    }
}

fn placed_object(g: &super::ebootset::EbootProgram, base: u64) -> Result<PlacedObject, &'static str> {
    let stage = super::wholeset::Stage::from_raw(&g.raw)?;
    Ok(PlacedObject {
        at: base.checked_add(g.object_at).ok_or(super::ebootset::UNRESOLVED)?,
        kind: g.raw.object[0x5a],
        code_hash: stage.code_hash,
        record: stage.view.header.clone(),
        instance_slot: placed_form(&stage),
    })
}

/// The start-instance slot of the one form the whole-game set builds an object's stage in (`wholeset::Entry::of`): the slot a vertex
/// object names, None for the plain form (a pixel object, a domain program, or a vertex object that names no slot).
fn placed_form(stage: &super::wholeset::Stage) -> Option<u8> {
    stage.view.vertex().and_then(|v| v.instance_location).filter(|_| stage.kind == super::wholeset::BUNDLE_VERTEX && !stage.view.domain)
}

/// The live process's placed objects: the executable the game was loaded from (`/app0/eboot.bin` on the game folder's mount) at the
/// main module's base, read once. A game on its archive, or no main module, leaves none, by name (the draw keeps its headerless key).
pub(crate) fn live_placed_objects() -> std::sync::Arc<PlacedObjects> {
    static LIVE: OnceLock<std::sync::Arc<PlacedObjects>> = OnceLock::new();
    LIVE.get_or_init(|| {
        let none = |why: &'static str| PlacedObjects { unread: Some(why), ..Default::default() };
        let placed = match (crate::loader::main_module().map(|m| m.base), crate::hle::kernel::fs::resolve("/app0/eboot.bin")) {
            (None, _) => none("eboot_module_unloaded"),
            (_, None) => none("eboot_unmounted"),
            (_, Some(found)) if found.zar.is_some() => none("eboot_on_archive"),
            (Some(base), Some(found)) => match found.candidates.iter().find(|p| p.is_file()).and_then(|p| p.parent()) {
                Some(game) => PlacedObjects::of_game(game, base),
                None => none("eboot_missing"),
            },
        };
        crate::info!("NFRAME LIVE placed_objects graphics={} unread={:?}", placed.len(), placed.unread);
        std::sync::Arc::new(placed)
    }).clone()
}

/// The shared store's key of the pair a draw's stages make (`shared::SharedKey`), for a lookup: the record `add`
/// makes, made canonical as the build makes it, without keeping anything. Err is the name the lookup answers: a pair
/// with no record is `store_miss` (as in a store built from the saved frame), a record the build cannot make
/// canonical is refused by the name `startup` gives it.
pub(crate) fn shared_key(prim: u32, vs: Stage, ps: Option<Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>) -> Result<u64, &'static str> {
    shared_key_with(crate::gpu::native_frame::stagedecode::push_fits, prim, &vs, ps.as_ref(), ctx, instance_slot)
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
    shared_key_origin_with(push_fits, prim, vs, ps, ctx, instance_slot, game_file, &capture::saved_header, None, false)
}

/// `shared_key_origin`, with the stages' header records read by `header_of`. `draw_vs_out` is a
/// command-proven layout for the prepared, headerless native vertex stage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shared_key_origin_with(
    push_fits: PushFits, prim: u32, vs: &Stage, ps: Option<&Stage>, ctx: &dyn Fn(u32) -> u32, instance_slot: Option<u8>, game_file: bool,
    header_of: HeaderRecords, draw_vs_out: Option<u32>, no_params: bool,
) -> Result<u64, &'static str> {
    let trace = |reason: &str| {
        if trace_key_refusal() {
            let in_control = ps.map(|_| ctx(SPI_PS_IN_CONTROL));
            let controls = (0..in_control.map_or(0, pixel_input_total).min(32))
                .map(|i| ctx(SPI_PS_INPUT_CNTL_0 + i))
                .collect::<Vec<_>>();
            crate::info!(
                "NFRAME LIVE GRAPHICS_KEY_REFUSED cause={reason:?} vs={:016x} ps={:016x?} vs_header={:x?} ps_header={:x?} instance_slot={instance_slot:?} game_file={game_file} in_control={in_control:08x?} controls={controls:08x?}",
                vs.prepared.code_hash(),
                ps.map(|stage| stage.prepared.code_hash()),
                vs.header,
                ps.and_then(|stage| stage.header),
            );
        }
    };
    let (program, ..) = record_of(push_fits, prim, vs, ps, ctx, instance_slot, header_of, draw_vs_out, no_params).map_err(|name| {
        trace(name);
        match name {
            PRIM_INTERP_CONTROL_UNRECORDED | PRIM_INTERP_PRODUCER_UNSUPPORTED
                | super::tool::PIXEL_INPUT_CONTROL | super::tool::PIXEL_INPUT_DIFFERS
                | rdna::translate::semantic::ABSENT | "code_words_unread" => name,
            _ => "store_miss",
        }
    })?;
    let canon = super::tool::canonical_program(program).map_err(|reason| {
        trace(&reason);
        draw_canonical_refusal(reason)
    })?;
    let origin = if game_file { super::shared::Origin::GameFile } else { super::shared::Origin::of(&canon) };
    // A bindless program's layout is the one fixed layout (`layout::native_layout`), whatever the stages the draw prepared hold.
    let mut canon = canon;
    if canon.vs.key_spec().is_ok_and(|s| s.bindless) {
        (canon.flags, canon.sgpr_pc, canon.bindings) = super::layout::native_layout();
        canon.push = true;
    }
    super::shared::SharedKey::of_origin(&canon, origin).map(|key| key.0).map_err(|_| "shader_control_differs")
}

/// Keep named draw-key failures distinct in the refusal census. The remaining validator
/// errors can carry variable details, which belong in the bounded witness.
fn draw_canonical_refusal(reason: String) -> &'static str {
    match reason.as_str() {
        super::tool::PIXEL_INPUT_DIFFERS => super::tool::PIXEL_INPUT_DIFFERS,
        "image_type_not_dim" => "image_type_not_dim",
        "plan_errors" => "plan_errors",
        "vs_out_layout_unrecorded" => "vs_out_layout_unrecorded",
        _ => super::tool::canonical_refusal(reason),
    }
}

/// The stage book caches failed keys, so this runs on distinct failed inputs only.
fn trace_key_refusal() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    static ROWS: AtomicU32 = AtomicU32::new(0);
    if !*ENABLED.get_or_init(|| std::env::var("DS_LIVE_REFUSAL_CENSUS").as_deref() == Ok("1")) {
        return false;
    }
    ROWS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |rows| (rows < 64).then_some(rows + 1)).is_ok()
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

    #[test]
    fn live_graphics_key_preserves_pixel_control_disagreement() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut program = sample();
        program.vs.header[0x1a] = 2;
        program.vs.header[0x16..0x18].copy_from_slice(&1u16.to_le_bytes());
        program.vs.header.extend_from_slice(&0x0000_000cu32.to_le_bytes());
        let build = |control| {
            let mut record = program.clone();
            let mut ps = pixel_stage(1, &[(0x1b4, 0), (0x1c4, 0), (0x1c5, 0), (SPI_PS_INPUT_CNTL_0, control)]);
            ps.spec = ps.spec.replacen("s2 v ", "s2 f ", 1);
            ps.header[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
            ps.header.extend_from_slice(&0x0040_000cu32.to_le_bytes());
            record.ps = Some(ps);
            super::super::tool::canonical_program(record).map_err(draw_canonical_refusal)
        };
        assert!(build(0x400).is_ok());
        assert_eq!(build(0x401).unwrap_err(), super::super::tool::PIXEL_INPUT_DIFFERS);
        assert_eq!(draw_canonical_refusal("pixel_header".into()), "pixel_header");
        assert_eq!(draw_canonical_refusal("decode stored code: example".into()), "annotation_differs");
        check_reused_header_key();
    }

    fn check_reused_header_key() {
        use crate::gpu::native_frame::{regs::Regs, stagedecode::{Book, MappedObjects}};
        let layout = 1 << 21;
        let vs = vertex_with_code(&[0xf800_00cf, 0x0302_0100, 0xf800_08df, 0x0302_0100, 0xbf81_0000], None, Some(layout));
        let regs = Regs::new();
        let objects = MappedObjects::default();
        let mut book = Book::default();
        let at = 0x2000;
        let key = |book: &mut Book| book.shared_key(&objects, NO_PUSH, &regs, &vs, None, Some((at, 2)), None, None, true);
        book.place(at, NGG_PGM_LO, absent_header(Some(layout)));
        let first = key(&mut book).unwrap();
        book.place(at, NGG_PGM_LO, absent_header(None));
        assert_eq!(key(&mut book), Err("vs_out_layout_unrecorded"));
        book.place(at, NGG_PGM_LO, absent_header(Some(layout)));
        assert_eq!(key(&mut book), Ok(first));
    }

    /// N22-PS4: where the tail has a producer (the mesh form on a device with the mesh stage) a nonzero primitive export count is recorded as the draw has it and
    /// a tail word that is not the constant default form is recorded as it is; without one both keep the named stop. A header whose register has another count
    /// than the draw is refused either way.
    #[test]
    fn n22ps4_a_producer_keeps_the_primitive_export_count_and_the_tail_words() {
        let mut vs = sample().vs;
        assert_eq!(record_primitive_producer_with(&mut vs, 1 << 8, true), Ok(()));
        let captured = vs.header.clone();
        assert_eq!(record_primitive_producer_with(&mut vs, 1 << 8, true), Ok(()), "the register is there and agrees");
        assert_eq!(vs.header, captured);
        assert_eq!(record_primitive_producer_with(&mut vs, 2 << 8, true), Err(PRIM_INTERP_PRODUCER_UNSUPPORTED), "the register has another count");
        assert_eq!(record_primitive_producer_with(&mut vs, 1 << 8, false), Err(PRIM_INTERP_PRODUCER_UNSUPPORTED), "no producer");

        let count = 1 | 1 << 9;
        let regs = [(SPI_PS_IN_CONTROL, count), (SPI_PS_INPUT_CNTL_0, 7), (SPI_PS_INPUT_CNTL_0 + 1, 3 | 1 << 10)];
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 7)]);
        assert_eq!(controls_from_registers_with(&mut ps, &registers(&regs), 0, false), Err(PRIM_INTERP_PRODUCER_UNSUPPORTED));
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 7)]);
        assert_eq!(controls_from_registers_with(&mut ps, &registers(&regs), 0, true), Ok(1));
        assert_eq!(recorded_ps_input_raw_controls(&ps.header), Ok(Some(vec![Some(7), Some(3 | 1 << 10)])));
    }

    #[test]
    fn covspips6_saved_inputs_record_the_proven_tail_and_producer() {
        let count = 1 | 1 << 9;
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 7)]);
        let regs = [(SPI_PS_IN_CONTROL, count), (SPI_PS_INPUT_CNTL_0, 7), (SPI_PS_INPUT_CNTL_0 + 1, 0x220)];
        assert_eq!(controls_from_registers(&mut ps, &registers(&regs), 0), Ok(1));
        assert_eq!(recorded_ps_input_raw_controls(&ps.header), Ok(Some(vec![Some(7), Some(0x220)])));
        assert_eq!(recorded_ps_input_controls(&ps.header).unwrap()[1].default, Some(2));

        let mut vs = sample().vs;
        assert_eq!(record_primitive_producer(&mut vs, 4), Ok(()));
        let captured = vs.header.clone();
        assert_eq!(record_primitive_producer(&mut vs, 0), Ok(()));
        assert_eq!(vs.header, captured);
        assert_eq!(record_primitive_producer(&mut vs, 1 << 8), Err(PRIM_INTERP_PRODUCER_UNSUPPORTED));

        let mut ps = pixel_stage(count, &[]);
        let original = ps.header.clone();
        let regs = [(SPI_PS_IN_CONTROL, count), (SPI_PS_INPUT_CNTL_0 + 1, 3)];
        assert_eq!(controls_from_registers(&mut ps, &registers(&regs), 0), Err(PRIM_INTERP_PRODUCER_UNSUPPORTED));
        assert_eq!(ps.header, original);
        let regs = [(SPI_PS_IN_CONTROL, 2 | 31 << 9)];
        assert_eq!(controls_from_registers(&mut ps, &registers(&regs), 0), Err(PS_IN_CONTROL_COUNT));
    }

    fn registers(values: &[(u32, u32)]) -> impl Fn(u32) -> u32 + '_ {
        move |index| values.iter().find(|(reg, _)| *reg == index).map_or(0, |(_, value)| *value)
    }

    /// Without a device there is no push-descriptor limit: the descriptors do not fit.
    const NO_PUSH: PushFits = |_| false;

    /// A vertex stage that is only `s_endpgm`, translated in the plain form or with the start instance in user
    /// SGPR `base` (what `shaders::with_base_instance` makes of a real draw's stage).
    fn vertex(base: Option<u16>) -> Prepared {
        let program = sample();
        vertex_with_code(&program.vs.code, base, None)
    }

    fn vertex_with_code(code: &[u32], base: Option<u16>, vs_out: Option<u32>) -> Prepared {
        use crate::gpu::shaders::{Found, Local};
        let mut spec = sample().vs.key_spec().unwrap();
        spec.user_base = 8;
        spec.base_instance_sgpr = base;
        spec.vs_out = vs_out;
        let code_hash = super::super::hash_words(code);
        let translated = crate::gpu::shaders::translate_code_unkept(code, code_hash, spec).unwrap();
        let insts = std::sync::Arc::new(Local(std::sync::Arc::new(rdna::decode_program(code).unwrap())));
        let found = std::sync::Arc::new(Found {
            insts, tr: std::sync::Arc::new(Local(std::sync::Arc::new(translated))), resources: Vec::new(), res_addrs: Vec::new(),
            reads: Vec::new(), words: Vec::new(), unread: Vec::new(), data_loads: Vec::new(),
        });
        Prepared {
            stage: rdna::translate::Stage::Vertex, addr: 0x1000, found: found.into(), sgpr_data: Vec::new(),
            user: crate::gpu::shaders::UserData::new(&[]), map_gen: 0, images_gen: 0, cmp_images: 0, cmp_depth: 0,
            code_hash, ahead: 0,
        }
    }

    #[test]
    fn a_headerless_draw_key_requires_a_proven_vertex_layout() {
        use crate::gpu::native_frame::{regs::Regs, stagedecode::{Book, MappedObjects}};
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let layout = 1 << 21;
        // POS0, POS1 (misc vector), s_endpgm.
        let vs = vertex_with_code(&[0xf800_00cf, 0x0302_0100, 0xf800_08df, 0x0302_0100, 0xbf81_0000], None, Some(layout));
        let registered = Stage { prepared: &vs, header: Some(0x2000) };
        let mut unknown = Regs::unwritten();
        let mut proven = Regs::new();
        let index = PA_CL_VS_OUT_CNTL_PAIR as usize;
        unknown.ctx[index] = layout;
        proven.ctx[index] = layout | (1 << 27); // An unrelated bit is outside the recorded layout.
        let objects = MappedObjects::default();
        let mut book = Book::default();
        for game_file in [false, true] {
            let mut key = |regs| book.shared_key(&objects, NO_PUSH, regs, &vs, None, None, None, None, game_file);
            assert_eq!(key(&unknown), Err("vs_out_layout_unrecorded"));
            let recorded = |header: Option<Vec<u8>>| shared_key_origin_with(
                NO_PUSH, 0, &registered, None, &|_| 0, None, game_file, &|_, _| header.clone(), Some(layout), false,
            );
            // The proof-bearing draw has the same canonical key as explicitly recorded metadata.
            let expected = recorded(Some(absent_header(Some(layout)))).unwrap();
            assert_eq!(key(&proven), Ok(expected));
            // The earlier success (same shader and prepared layout) cannot lend proof to another draw.
            assert_eq!(key(&unknown), Err("vs_out_layout_unrecorded"));
            assert_eq!(recorded(Some(absent_header(None))), Err("vs_out_layout_unrecorded"));
            assert_eq!(recorded(None), Err("store_miss"));
        }
        proven.ctx[index] = 1 << 22;
        assert_eq!(
            book.shared_key(&objects, NO_PUSH, &proven, &vs, None, None, None, None, true),
            Err("vs_out_layout_unrecorded"),
        );
        let plain = vertex(None);
        let plain_key = book.shared_key(&objects, NO_PUSH, &proven, &plain, None, None, None, None, true).unwrap();
        assert_eq!(
            book.shared_key(&objects, NO_PUSH, &unknown, &plain, None, None, None, None, true),
            Ok(plain_key),
        );
    }

    #[test]
    fn a_saved_draw_records_what_its_registers_prove_of_a_headerless_vertex_stage() {
        use crate::gpu::native_frame::regs::Regs;
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let layout = 1 << 21;
        // POS0, POS1, s_endpgm: the headerless vertex stage of the live overlay pair.
        let vs = vertex_with_code(&[0xf800_00cf, 0x0302_0100, 0xf800_08df, 0x0302_0100, 0xbf81_0000], None, Some(layout));
        let stage = || Stage { prepared: &vs, header: None };
        let mut regs = Regs::new();
        regs.ctx[PA_CL_VS_OUT_CNTL_PAIR as usize] = layout;
        regs.ctx[SPI_VS_OUT_CONFIG as usize] = 0x80;
        let proof = HeaderlessProof::of(&regs, &stage(), true);
        assert_eq!(proof, HeaderlessProof { vs_out: Some(layout), no_params: true });
        // No pixel stage: nothing reads the exports. NO_PC_EXPORT clear, another layout than the prepared one, a stage with a shader
        // object and registers the command never wrote prove nothing.
        assert!(!HeaderlessProof::of(&regs, &stage(), false).no_params);
        regs.ctx[SPI_VS_OUT_CONFIG as usize] = 0;
        assert_eq!(HeaderlessProof::of(&regs, &stage(), true), HeaderlessProof { vs_out: Some(layout), no_params: false });
        regs.ctx[PA_CL_VS_OUT_CNTL_PAIR as usize] = 1 << 22;
        assert_eq!(HeaderlessProof::of(&regs, &stage(), true).vs_out, None);
        assert_eq!(HeaderlessProof::of(&Regs::unwritten(), &stage(), true), HeaderlessProof::default());
        assert_eq!(HeaderlessProof::of(&regs, &Stage { prepared: &vs, header: Some(0x2000) }, true), HeaderlessProof::default());
        // The record: without the proven layout the headerless stage that exports POS1 has no canonical form (the saved-frame build
        // could not hold the draw's variant); with it, it has the canonical form the live key makes.
        let mut saved = SavedInput::default();
        let add = |saved: &mut SavedInput, at, proof| saved.add_with(NO_PUSH, at, 0, stage(), None, &|_| 0, None, proof).unwrap();
        let refused = add(&mut saved, 1, HeaderlessProof::default());
        assert_eq!((refused.canonical.as_deref(), refused.built_id), (Some("vs_out_layout_unrecorded"), None));
        let made = add(&mut saved, 2, proof);
        assert_ne!(made.canonical.as_deref(), Some("vs_out_layout_unrecorded"));
        assert!(made.built_id.is_some());
        assert_ne!(made.id, refused.id, "the proven layout is part of the record");
    }

    #[test]
    fn a_stage_exports_no_parameter_only_when_its_code_has_none() {
        use crate::gpu::native_frame::stagedecode::exports_no_parameter;
        // POS0, POS1, s_endpgm: the headerless vertex stage of the live pair.
        let pos = rdna::decode_native_program(&[0xf800_00cf, 0x0302_0100, 0xf800_08df, 0x0302_0100, 0xbf81_0000]).unwrap();
        assert!(exports_no_parameter(&pos));
        // PARAM0 (target 32) after POS0.
        let param = rdna::decode_native_program(&[0xf800_00cf, 0x0302_0100, 0xf800_020f, 0x0302_0100, 0xbf81_0000]).unwrap();
        assert!(!exports_no_parameter(&param));
    }

    #[test]
    fn the_pixel_inputs_of_a_stage_that_exports_nothing_are_the_mappings_defaults() {
        use super::super::super::store_id::recorded_semantics;
        // One per-vertex input of semantic 15 (DEFAULT_VAL 0), as the game-file header of the live pixel program.
        let mut ps = pixel_stage(1, &[]);
        ps.header[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
        ps.header.extend_from_slice(&0x0000_000fu32.to_le_bytes());
        let draw = |count: u32, control: u32| move |reg: u32| match reg { SPI_PS_IN_CONTROL => count, SPI_PS_INPUT_CNTL_0 => control, _ => 0 };
        assert!(pixel_inputs_unproduced(&ps, &draw(1, 0x20)));
        // An extra unused interpolant is fine. Reading an unexported slot,
        // even when its default field happens to match, is never a default.
        assert!(pixel_inputs_unproduced(&ps, &draw(2, 0x20)));
        assert!(!pixel_inputs_unproduced(&ps, &draw(1, 0)));
        assert!(!pixel_inputs_unproduced(&ps, &draw(2, 0)));
        assert!(!pixel_inputs_unproduced(&ps, &draw(1, 0x20 | 1 << 8)));
        assert!(!pixel_inputs_unproduced(&ps, &draw(1, 0x20 | 1 << 10)));
        assert!(!pixel_inputs_unproduced(&ps, &draw(1 | 1 << 9, 0x20)));
        // Fewer than the program reads, another DEFAULT_VAL than the semantic word's, a primitive input, a header with no semantic word.
        assert!(!pixel_inputs_unproduced(&ps, &draw(0, 0)));
        assert!(!pixel_inputs_unproduced(&ps, &draw(1, 1 << 8)));
        assert!(!pixel_inputs_unproduced(&ps, &draw(1 | 1 << 9, 0)));
        assert!(!pixel_inputs_unproduced(&pixel_stage(1, &[]), &draw(1, 0)));
        // The vertex record takes the empty array only by `mark_exports_none`.
        let mut vs = sample().vs;
        vs.header = absent_header(Some(1 << 21));
        assert_eq!(recorded_semantics(&vs.header), None);
        mark_exports_none(&mut vs);
        assert_eq!(recorded_semantics(&vs.header), Some(Vec::new()));
    }

    #[test]
    fn the_pixel_code_names_every_attribute_it_reads() {
        use crate::gpu::native_frame::stagedecode::pixel_attributes_read;
        const END: u32 = 0xbf81_0000;
        // v_interp_p1_f32 v2, v0, attr1.x; v_interp_mov_f32 v3, p0, attr0.y; v_interp_p2_f16 v4, v0, attr2, v1.
        let p1 = 0xc808_0400;
        let mov = 0xc80e_0102;
        let p2_f16 = [0xd75a_0004, 0x0406_0002];
        let read = |code: &[u32]| pixel_attributes_read(&rdna::decode_native_program(code).unwrap());
        assert_eq!(read(&[END]), Some(BTreeSet::new()));
        assert_eq!(read(&[p1, END]), Some(BTreeSet::from([1])));
        assert_eq!(read(&[p1, mov, p2_f16[0], p2_f16[1], END]), Some(BTreeSet::from([0, 1, 2])));
        // v_mov_b32 v1, lds_direct reads LDS (the parameters) without naming an attribute: no proof.
        assert_eq!(read(&[0x7e02_02fe, END]), None);
        assert_eq!(read(&[p1, 0x7e02_02fe, END]), None);
    }

    #[test]
    fn a_slot_control_of_a_stage_that_exports_nothing_needs_an_attribute_the_code_never_reads() {
        // The live overlay pixel program's header: one per-vertex input of semantic 15 (DEFAULT_VAL 0).
        let mut ps = pixel_stage(1, &[]);
        ps.header[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
        ps.header.extend_from_slice(&0x0000_000fu32.to_le_bytes());
        let draw = |count: u32, controls: &'static [u32]| move |reg: u32| match reg {
            SPI_PS_IN_CONTROL => count,
            r if (SPI_PS_INPUT_CNTL_0..SPI_PS_INPUT_CNTL_0 + 32).contains(&r) => controls.get((r - SPI_PS_INPUT_CNTL_0) as usize).copied().unwrap_or(0),
            _ => 0,
        };
        let none = BTreeSet::new();
        let reads = |attrs: &[u32]| attrs.iter().copied().collect::<BTreeSet<u32>>();
        // The two live variants (SPI_PS_IN_CONTROL 2 with controls [0, 1], 1 with [0]) under a program that reads no attribute.
        assert!(pixel_inputs_unproduced_or_unread(&ps, &draw(2, &[0, 1]), Some(&none)));
        assert!(pixel_inputs_unproduced_or_unread(&ps, &draw(1, &[0]), Some(&none)));
        // The same controls are still not a selected default by themselves.
        assert!(!pixel_inputs_unproduced(&ps, &draw(2, &[0, 1])));
        assert!(!pixel_inputs_unproduced(&ps, &draw(1, &[0])));
        // A read attribute that names the empty slot, the extra declared one included, has no producer: refused.
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(2, &[0, 1]), Some(&reads(&[0]))));
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(2, &[0x20, 1]), Some(&reads(&[1]))));
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(2, &[0x20, 1]), None));
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(1, &[0x20]), Some(&reads(&[2]))));
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(2, &[0, 1]), Some(&reads(&[2]))));
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(33, &[0x20]), Some(&none)));
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(1, &[0]), Some(&reads(&[0]))));
        // A read attribute that selects its default exactly is the mapping's own interface.
        assert!(pixel_inputs_unproduced_or_unread(&ps, &draw(2, &[0x20, 1]), Some(&reads(&[0]))));
        assert!(pixel_inputs_unproduced_or_unread(&ps, &draw(1, &[0x20]), None));
        // No proof of the reads, an unread control in another form, fewer declared than the header, a primitive input.
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(2, &[0, 1]), None));
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(1, &[1 << 17]), Some(&none)));
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(1, &[1 << 19 | 1 << 24]), Some(&none)));
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(0, &[]), Some(&none)));
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(1 | 1 << 9, &[0]), Some(&none)));
        // Another SPI_PS_IN_CONTROL field than the header's (PS_W32_EN), and a header with no semantic word.
        assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(1 | 1 << 15, &[0]), Some(&none)));
        assert!(!pixel_inputs_unproduced_or_unread(&pixel_stage(1, &[]), &draw(1, &[0]), Some(&none)));
    }

    #[test]
    fn the_refused_pixel_interface_names_the_proof_it_lacks() {
        let mut ps = pixel_stage(1, &[]);
        ps.header[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
        ps.header.extend_from_slice(&0x0000_000fu32.to_le_bytes());
        let draw = |count: u32, controls: &'static [u32]| move |reg: u32| match reg {
            SPI_PS_IN_CONTROL => count,
            r if (SPI_PS_INPUT_CNTL_0..SPI_PS_INPUT_CNTL_0 + 32).contains(&r) => controls.get((r - SPI_PS_INPUT_CNTL_0) as usize).copied().unwrap_or(0),
            _ => 0,
        };
        let (none, read0, read1) = (BTreeSet::new(), BTreeSet::from([0u32]), BTreeSet::from([1u32]));
        // Positive: the live variants under a program that reads no attribute, and a read attribute that selects its default.
        assert_eq!(pixel_inputs_unread_refusal(&ps, &draw(2, &[0, 1]), Some(&none)), None);
        assert_eq!(pixel_inputs_unread_refusal(&ps, &draw(2, &[0x20, 1]), Some(&read0)), None);
        // Negative: each clause names itself, and none of them is admitted by `pixel_inputs_unproduced_or_unread`.
        let cases: [(u32, &'static [u32], Option<&BTreeSet<u32>>, &str); 7] = [
            (1, &[0], Some(&read0), "read_attribute_not_default"),
            (2, &[0, 1], Some(&read1), "attribute_read_beyond_header"),
            (2, &[0, 1], None, "attribute_reads_unproven"),
            (33, &[0], Some(&none), "ps_in_control_count_over_32"),
            (1 | 1 << 15, &[0], Some(&none), "ps_in_control_differs"),
            (1, &[1 << 17], Some(&none), "unread_control_form"),
            (1 | 1 << 9, &[0], Some(&none), "primitive_inputs"),
        ];
        for (count, controls, read, name) in cases {
            assert_eq!(pixel_inputs_unread_refusal(&ps, &draw(count, controls), read), Some(name), "{name}");
            assert!(!pixel_inputs_unproduced_or_unread(&ps, &draw(count, controls), read), "{name}");
        }
        // A header with no semantic word for the declared interpolant has fewer words than its count.
        assert_eq!(pixel_inputs_unread_refusal(&pixel_stage(1, &[]), &draw(1, &[0]), Some(&none)), Some("ps_in_control_differs"));
    }

    #[test]
    fn a_pair_in_the_base_instance_form_is_an_entry_of_its_own() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let (plain, based) = (vertex(None), vertex(Some(instance_sgpr(2))));
        let stage = |prepared| Stage { prepared, header: None };
        let ctx = |_: u32| 0;
        let mut input = SavedInput::default();
        let a = input.add_with(NO_PUSH, 0x10, 4, stage(&plain), None, &ctx, None, HeaderlessProof::default()).unwrap();
        let b = input.add_with(NO_PUSH, 0x20, 4, stage(&based), None, &ctx, Some(2), HeaderlessProof::default()).unwrap();
        // Same code, same registers: two records, told apart by the form their spec records.
        assert_ne!(a.id, b.id);
        assert_eq!((a.instance_slot, b.instance_slot), (None, Some(2)));
        assert_eq!(input.pair_count(), 2);
        assert_eq!(input.programs[&a.id].vs.key_spec().unwrap().base_instance_sgpr, None);
        assert_eq!(input.programs[&b.id].vs.key_spec().unwrap().base_instance_sgpr, Some(10));
        // The same draw again gives the same pair, in either form.
        assert_eq!(input.add_with(NO_PUSH, 0x30, 4, stage(&plain), None, &ctx, None, HeaderlessProof::default()).unwrap().id, a.id);
        assert_eq!(input.add_with(NO_PUSH, 0x40, 4, stage(&based), None, &ctx, Some(2), HeaderlessProof::default()).unwrap().id, b.id);
        assert_eq!(input.pair_count(), 2);
        assert_eq!(input.add_with(NO_PUSH, 0, 4, stage(&plain), None, &ctx, None, HeaderlessProof::default()).map(|made| made.id), Ok(a.id));
    }

    #[test]
    fn native_store_capture_and_live_decoding_choose_the_same_descriptor_layout() {
        use crate::gpu::native_frame::stagedecode;
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let plain = vertex(None);
        let stage = || Stage { prepared: &plain, header: None };
        let mut input = SavedInput::default();
        let made = input.add_proven(0x10, 4, stage(), None, &|_| 0, None, HeaderlessProof::default()).unwrap();
        let (program, ..) = record_of(stagedecode::push_fits, 4, &stage(), None, &|_| 0, None, &capture::saved_header, None, false).unwrap();
        assert_eq!(made.push, stagedecode::push_fits(&[stage().prepared.output()]));
        assert_eq!(made.id, program.id());
        // An explicit no-push layout still differs for this ordinary stage.
        let off = input.add_with(NO_PUSH, 0x20, 4, stage(), None, &|_| 0, None, HeaderlessProof::default()).unwrap();
        assert!(!off.push);
        assert_eq!(made.id != off.id, made.push);
    }

    #[test]
    fn the_plain_form_record_is_what_the_stage_was_prepared_as() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // Where it must change nothing: a plain draw's record is made of the stage's own spec, as before.
        let plain = vertex(None);
        let mut input = SavedInput::default();
        let made = input.add_with(NO_PUSH, 0x10, 4, Stage { prepared: &plain, header: None }, None, &|_| 0, None, HeaderlessProof::default()).unwrap();
        assert_eq!(input.programs[&made.id].vs.spec, plain.tr.spec.to_words());
        assert_eq!(made.instance_slot, None);
    }

    #[test]
    fn the_form_asked_for_must_be_the_form_prepared() {
        let (plain, based) = (vertex(None), vertex(Some(instance_sgpr(2))));
        let mut input = SavedInput::default();
        let ctx = |_: u32| 0;
        assert_eq!(input.add_with(NO_PUSH, 0x10, 4, Stage { prepared: &plain, header: None }, None, &ctx, Some(2), HeaderlessProof::default()).err(), Some("instance_form_differs"));
        assert_eq!(input.add_with(NO_PUSH, 0x10, 4, Stage { prepared: &based, header: None }, None, &ctx, None, HeaderlessProof::default()).err(), Some("instance_form_differs"));
        assert_eq!(input.add_with(NO_PUSH, 0x10, 4, Stage { prepared: &based, header: None }, None, &ctx, Some(3), HeaderlessProof::default()).err(), Some("instance_form_differs"));
        assert_eq!(input.pair_count(), 0);
    }

    #[test]
    fn controls_missing_from_the_header_come_from_the_draws_registers() {
        let mut ps = pixel_stage(1, &[]);
        let regs = registers(&[(SPI_PS_IN_CONTROL, 2), (SPI_PS_INPUT_CNTL_0, 3 | 1 << 10), (SPI_PS_INPUT_CNTL_0 + 1, 1)]);
        assert_eq!(controls_from_registers(&mut ps, &regs, 0), Ok(2));
        assert_eq!(ps.header[0x1b], 4);
        let inputs = recorded_ps_input_controls(&ps.header).unwrap();
        assert_eq!(inputs.len(), 2);
        assert_eq!((inputs[0].param, inputs[0].flat), (3, true));
        assert_eq!((inputs[1].param, inputs[1].flat), (1, false));
    }

    #[test]
    fn a_register_count_of_zero_declares_no_inputs() {
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[]), 0), Ok(0));
        assert_eq!(recorded_ps_input_controls(&ps.header).unwrap().len(), 0);
    }

    #[test]
    fn other_differences_between_header_and_registers_refuse_by_name() {
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1 | 1 << 15)]), 0), Err("ps_in_control_differs"));
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 1 << 19 | 1 << 18)]), 0), Err("ps_input_control_bits"), "DUP with the 16-bit form has no definition");
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 1 << 19)]), 0), Ok(1), "FP16_INTERP_MODE with no valid half is a form");
        // ATTR1_VALID of a 32-bit input is inert (`record_control`): the record is the word without it. With FP16_INTERP_MODE it is the high half.
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 1 << 25)]), 0), Ok(1), "ATTR1_VALID of a 32-bit input");
        assert_eq!(recorded_ps_input_raw_controls(&ps.header), Ok(Some(vec![Some(0)])));
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 2)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 3)]), 0), Err("ps_input_control_differs"));
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 2)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 2)]), 0), Ok(0));
    }

    #[test]
    fn the_bits_the_decode_takes_without_reading_are_not_part_of_a_record() {
        // ROTATE_PC_PTR, the second-attribute block and LATE_PC_DEALLOC (stagedecode `Rule::Counted`): the draw's registers carry them, the record
        // does not, and a header pair that differs only in them is the same pair. (ATTR0_VALID and ATTR1_VALID of a 32-bit input are inert too, L13g.)
        let noise = PS_INPUT_CNTL_NO_EFFECT;
        let mut ps = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1 | PS_IN_CONTROL_NO_EFFECT), (SPI_PS_INPUT_CNTL_0, 3 | 1 << 10 | noise)]), 0), Ok(1));
        let mut clean = pixel_stage(1, &[]);
        assert_eq!(controls_from_registers(&mut clean, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 3 | 1 << 10)]), 0), Ok(1));
        assert_eq!(recorded_ps_input_raw_controls(&ps.header), recorded_ps_input_raw_controls(&clean.header), "the pair holds no no-effect bit");
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 2)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 2 | noise)]), 0), Ok(0));
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 2 | noise)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 2)]), 0), Ok(0));
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 2)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 3 | noise)]), 0), Err("ps_input_control_differs"));
        // A passthrough input (OFFSET bit 5 with a parameter) depends on ROTATE_PC_PTR: the record keeps the word whole, with or without it (L13g).
        for word in [0x21 | 1 << 10, 0x21 | 1 << 10 | 1 << 11, 0x3f, 0x20 | 1 << 10, 0x3f | 1 << 11] {
            let mut ps = pixel_stage(1, &[]);
            assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, word)]), 0), Ok(1), "{word:#x}");
            assert_eq!(recorded_ps_input_raw_controls(&ps.header), Ok(Some(vec![Some(word)])), "{word:#x}");
            // A header pair that differs only in ROTATE_PC_PTR is another word for a passthrough input.
            let mut other = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, word ^ 1 << 11)]);
            assert_eq!(controls_from_registers(&mut other, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, word)]), 0), Err("ps_input_control_differs"), "{word:#x}");
        }
    }
    }

    /// L13g, `record_control`: every bit of the word, for a 32-bit input and for a 16-bit one (FP16_INTERP_MODE with ATTR0_VALID). Dropped from a 32-bit input:
    /// ROTATE_PC_PTR (11) of a non-passthrough input, DUP (18), the second-attribute block (20 to 23), ATTR0_VALID and ATTR1_VALID (24, 25); kept: every other bit.
    /// From a 16-bit input only ROTATE_PC_PTR of a non-passthrough input is dropped. Must change nothing: a word with none of those bits is its own record.
    #[test]
    fn a_record_holds_the_bits_of_a_word_that_mean_something_for_its_input() {
        const DROPPED_32: [u32; 8] = [11, 18, 20, 21, 22, 23, 24, 25];
        for bit in 6..32u32 {
            let word = 3 | 1 << bit;
            let expected = if DROPPED_32.contains(&bit) { 3 } else { word };
            assert_eq!(record_control(word), expected, "32-bit input, bit {bit}");
        }
        // Passthrough keeps ROTATE_PC_PTR, any offset 0x21 to 0x3f; offset 0x20 with FLAT_SHADE and DEFAULT_VAL 0 too.
        for word in [0x21u32, 0x3f, 0x20 | 1 << 10] {
            assert_eq!(record_control(word | 1 << 11), word | 1 << 11);
            assert_eq!(record_control(word), word);
        }
        // A constant (OFFSET 0x20, no FLAT_SHADE) is not a passthrough: ROTATE_PC_PTR is dropped.
        assert_eq!(record_control(0x20 | 2 << 8 | 1 << 11), 0x20 | 2 << 8);
        // A 16-bit input keeps its second-attribute block and both valid bits; DUP stays (and the word is refused, below).
        let fp16 = 3 | 1 << 19 | 1 << 24;
        for bit in 6..32u32 {
            let word = fp16 | 1 << bit;
            let expected = if bit == 11 { fp16 } else { word };
            assert_eq!(record_control(word), expected, "16-bit input, bit {bit}");
        }
        assert_eq!(record_control(0), 0);
        assert_eq!(record_control(3 | 1 << 10 | 2 << 8), 3 | 1 << 10 | 2 << 8);
    }

    /// L13g, items 1 and 2 of the pixel input forms: the 16-bit interpolation modes and the valid bits record as the word (the translator widens a half
    /// exactly and interpolates in f32), ATTR0_VALID and ATTR1_VALID of a 32-bit input are inert, OFFSET 0x20 with FLAT_SHADE and a DEFAULT_VAL of 1 to 3 records,
    /// and (N22-PS3) every other combination records as the word too: FP16 without ATTR0_VALID, ATTR1_VALID of a 16-bit input without ATTR0_VALID, a passthrough
    /// or a wrapped channel in 16 bits, a wrapped channel or a point sprite channel of either width. Only DUP with the 16-bit form (no source defines it) and the
    /// reserved bits stay refused by name. Must change nothing: the words the record took before.
    #[test]
    fn a_record_takes_the_16_bit_modes_and_the_flat_constant_and_refuses_what_no_source_defines() {
        const FP16: u32 = 1 << 19;
        const A0: u32 = 1 << 24;
        const A1: u32 = 1 << 25;
        let add = |word: u32| {
            let mut ps = pixel_stage(1, &[]);
            let result = controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, word)]), 0);
            (result, recorded_ps_input_raw_controls(&ps.header))
        };
        // The 16-bit forms: the low half, the high half, both, with the second half's own constant, flat, every parameter and DEFAULT_VAL.
        for word in [
            3 | FP16 | A0, 3 | FP16 | A0 | A1, 3 | FP16 | A0 | A1 | 1 << 20 | 2 << 21, 3 | FP16 | A0 | A1 | 3 << 21 | 1 << 20, 3 | 1 << 10 | FP16 | A0,
            31 | FP16 | A0, FP16 | A0 | 3 << 8, 0x20 | FP16 | A0 | 1 << 8, 0x20 | 2 << 8 | FP16 | A0 | A1,
        ] {
            assert_eq!(add(word), (Ok(1), Ok(Some(vec![Some(word)]))), "{word:#x}");
        }
        // ATTR0_VALID and ATTR1_VALID of a 32-bit input: the word without them, and a header pair that has them is the draw's pair without them.
        for bits in [A0, A1, A0 | A1] {
            assert_eq!(add(3 | bits), (Ok(1), Ok(Some(vec![Some(3)]))), "{bits:#x}");
            let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 3 | bits)]);
            assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 3)]), 0), Ok(0));
            let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 3)]);
            assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 3 | bits)]), 0), Ok(0));
        }
        // A 16-bit pair is not a 32-bit one: the pair of the same register without FP16_INTERP_MODE differs.
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 3 | FP16 | A0)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 3)]), 0), Err("ps_input_control_differs"));
        let mut ps = pixel_stage(1, &[(SPI_PS_INPUT_CNTL_0, 3 | FP16 | A0)]);
        assert_eq!(controls_from_registers(&mut ps, &registers(&[(SPI_PS_IN_CONTROL, 1), (SPI_PS_INPUT_CNTL_0, 3 | FP16 | A0 | A1)]), 0), Err("ps_input_control_differs"));
        // OFFSET 0x20 with FLAT_SHADE and DEFAULT_VAL 1, 2, 3: the constant (the record keeps the word); DEFAULT_VAL 0 is the passthrough of parameter 0.
        for default in 0..4u32 {
            let word = 0x20 | 1 << 10 | default << 8;
            assert_eq!(add(word), (Ok(1), Ok(Some(vec![Some(word)]))), "{word:#x}");
            // Without FLAT_SHADE: the constant, as before.
            let word = 0x20 | default << 8;
            assert_eq!(add(word), (Ok(1), Ok(Some(vec![Some(word)]))), "{word:#x}");
        }
        // The combinations of the 16-bit form that were refused before (N22-PS3): each is the word, whole.
        for word in [
            3 | FP16,                       // FP16_INTERP_MODE without ATTR0_VALID
            3 | FP16 | A1,                  // the high half without the low
            FP16,                           // neither half marked valid
            0x21 | FP16 | A0,               // a passthrough input in 16 bits
            0x21 | FP16 | A0 | 1 << 11,     // with the strict vertex order
            0x20 | 1 << 10 | FP16 | A0,     // the passthrough of parameter 0 in 16 bits
            3 | FP16 | A0 | 1 << 13,        // a wrapped channel in 16 bits
            3 | FP16 | A0 | 0xf << 13,
            3 | FP16 | A0 | 1 << 17,        // a point sprite channel of the low half
            3 | FP16 | A0 | A1 | 1 << 23,   // a point sprite channel of the high half
            3 | 1 << 17,                    // a point sprite channel of a 32-bit input
            0x20 | 1 << 17,                 // a point sprite constant
            3 | 1 << 13, 3 | 0xf << 13,     // wrapped channels of a 32-bit input
        ] {
            assert_eq!(add(word), (Ok(1), Ok(Some(vec![Some(word)]))), "{word:#x}");
        }
        // What no source defines: DUP of the 16-bit form (no AMD register guide for this generation gives it a meaning: `stagedecode::src::DUP`) and the reserved bits.
        for word in [
            3 | FP16 | A0 | 1 << 18,        // DUP of a 16-bit input
            3 | FP16 | 1 << 18,
            3 | 1 << 6, 3 | 1 << 7, 3 | 1 << 12, 3 | 1 << 26, 3 | 1 << 31, // reserved bits
        ] {
            assert_eq!(add(word).0, Err("ps_input_control_bits"), "{word:#x}");
        }
        // Must change nothing: the words that were recorded before are recorded as they were.
        for word in [0u32, 3, 3 | 1 << 10, 31 | 3 << 8, 0x20 | 3 << 8, 5 | 1 << 8 | 1 << 10] {
            assert_eq!(add(word), (Ok(1), Ok(Some(vec![Some(word)]))), "{word:#x}");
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

    /// A minimal vertex (NGG) object as the files lay it out (`wholeset`'s own test object): the registration prefix, the SH pairs of
    /// the program address, RSRC1 and RSRC2 at 0x60, and the specials block at 0x80.
    fn placed_vertex_object(code_bytes: u32) -> Vec<u8> {
        let mut o = vec![0u8; 0xb0];
        o[0..4].copy_from_slice(&0x3433_3231u32.to_le_bytes());
        o[4..8].copy_from_slice(&0x18u32.to_le_bytes());
        let len = o.len() as u32;
        o[0x40..0x44].copy_from_slice(&len.to_le_bytes());
        o[0x44..0x48].copy_from_slice(&code_bytes.to_le_bytes());
        o[0x58] = 0x30;
        o[0x5a] = 2;
        o[0x5c] = 4;
        o[0x20..0x28].copy_from_slice(&0x40u64.to_le_bytes());
        o[0x28..0x30].copy_from_slice(&0x58u64.to_le_bytes());
        for (i, (reg, value)) in [(NGG_PGM_LO, 0u32), (NGG_PGM_LO + 1, 0), (0x8a, 0x402c_0000), (0x8b, 0x1234)].into_iter().enumerate() {
            o[0x60 + 8 * i..0x64 + 8 * i].copy_from_slice(&reg.to_le_bytes());
            o[0x64 + 8 * i..0x68 + 8 * i].copy_from_slice(&value.to_le_bytes());
        }
        o[0x88..0x8c].copy_from_slice(&0x2d5u32.to_le_bytes());
        o
    }

    /// The executable's built-in objects by the loaded address of their code: the record is the whole-game set's own
    /// (`wholeset::Stage::from_raw`). The image address without the base, and a code address two objects claim, are never an object.
    #[test]
    fn a_placed_object_is_found_by_its_loaded_code_address_and_an_unplaced_or_twice_claimed_one_is_not() {
        use super::super::ebootset::{EbootProgram, EbootSet, Proof, UNRESOLVED};
        use super::super::wholeset::{BUNDLE_VERTEX, RawStage};
        let code = |first: u32| [first, 0xBF81_0000u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let program = |object_at: u64, code_at: u64, first: u32| EbootProgram {
            object_at, code_at, raw: RawStage { kind: BUNDLE_VERTEX, code: code(first), object: placed_vertex_object(8) }, proof: Proof::Slot,
        };
        let base = 0x8_0000_0000;
        let set = EbootSet {
            graphics: vec![program(0x1000, 0x9000, 0xBF80_0002), program(0x2000, 0xA000, 0xBF80_0003), program(0x3000, 0xA000, 0xBF80_0004)],
            ..Default::default()
        };
        let placed = PlacedObjects::of_set(&set, base);
        let stage = super::super::wholeset::Stage::from_raw(&set.graphics[0].raw).unwrap();
        let found = placed.get(base + 0x9000).unwrap().unwrap();
        assert_eq!((found.at, found.kind, found.code_hash, found.instance_slot), (base + 0x1000, 2, stage.code_hash, None));
        assert_eq!(found.record, stage.view.header);
        assert!(placed.get(0x9000).is_none());
        assert_eq!(placed.get(base + 0xA000), Some(Err(UNRESOLVED)));
        assert_eq!(PlacedObjects::of_set(&EbootSet { unread: Some("eboot_missing"), ..Default::default() }, base).unread, Some("eboot_missing"));
    }

    /// A stage with no object beside its code is keyed with the record placed for it (`Book::place`), exactly as that record keys it,
    /// and not as the headerless stage; a record placed for the other program register is not the vertex stage's.
    #[test]
    fn a_placed_record_keys_a_headerless_stage_as_the_record_does_and_not_as_headerless() {
        use crate::gpu::native_frame::{regs::Regs, stagedecode::{Book, MappedObjects}};
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // The sample vertex shader has no layout. Its blank record equals absent_header(None).
        // Prove a meaningful distinction using a second position export whose layout must be known.
        let layout = 1 << 21;
        let plain = vertex_with_code(&[0xf800_00cf, 0x0302_0100, 0xf800_08df, 0x0302_0100, 0xbf81_0000], None, Some(layout));
        let mut record = absent_header(Some(layout));
        record[0x1a] = 2;
        let at = 0x8_0000_1000;
        let objects = MappedObjects::default();
        let regs = Regs::new();
        let mut book = Book::default();
        let headerless = book.shared_key(&objects, NO_PUSH, &regs, &plain, None, None, None, None, true);
        assert_eq!(headerless, Err("vs_out_layout_unrecorded"));
        book.place(at, PS_PGM_LO, record.clone());
        assert!(book.placed_record(at, NGG_PGM_LO).is_none());
        book.place(at, NGG_PGM_LO, record.clone());
        let placed = book.shared_key(&objects, NO_PUSH, &regs, &plain, None, Some((at, 2)), None, None, true);
        let expected = shared_key_origin_with(
            NO_PUSH, 0, &Stage { prepared: &plain, header: Some(at) }, None, &|_| 0, None, true,
            &|h, lo| (h == at && lo == NGG_PGM_LO).then(|| record.clone()), None, false,
        );
        assert!(placed.is_ok(), "{placed:?}");
        assert_eq!(placed, expected);
        assert_ne!(placed, headerless);
        // A register proof supplies the layout, but no semantic array. Alone, a vertex stage is keyed by its code and its layout:
        // the semantic array only links a pair (27e546d41), so the record's known empty array and the registers' layout give the one
        // program (one module for a program, no variants).
        use super::super::super::store_id::recorded_semantics;
        let layout_only = absent_header(Some(layout));
        assert_eq!(recorded_semantics(&record), Some(Vec::new()));
        assert_eq!(recorded_semantics(&layout_only), None);
        let mut proven = Regs::new();
        proven.ctx[PA_CL_VS_OUT_CNTL_PAIR as usize] = layout;
        let by_regs = book.shared_key(&objects, NO_PUSH, &proven, &plain, None, None, None, None, true);
        let layout_key = shared_key_origin_with(
            NO_PUSH, 0, &Stage { prepared: &plain, header: None }, None, &|_| 0, None, true,
            &|_, _| None, Some(layout), false,
        ).unwrap();
        assert_eq!(by_regs, Ok(layout_key));
        assert_eq!(placed, by_regs);
        assert_eq!(book.shared_key(&objects, NO_PUSH, &regs, &plain, None, None, None, None, true), headerless);
    }

    /// A placed vertex object's form is the one the whole-game set builds its stage in (`wholeset::Entry::of`): the start-instance slot its
    /// specials' draw modifier names (the title's decode: bit 2 set, bit 4 clear, slot in bits 19..24), and the plain form for a modifier
    /// that names none.
    #[test]
    fn a_placed_vertex_object_has_the_start_instance_form_the_whole_game_set_builds() {
        use super::super::ebootset::{EbootProgram, EbootSet, Proof};
        use super::super::wholeset::{BUNDLE_VERTEX, Entry, RawStage, Stage as FileStage};
        let code = [0xBF80_0002u32, 0xBF81_0000].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let with_modifier = |modifier: u64| {
            let mut object = placed_vertex_object(8);
            object[0x98..0xa0].copy_from_slice(&modifier.to_le_bytes());
            EbootProgram { object_at: 0x1000, code_at: 0x9000, raw: RawStage { kind: BUNDLE_VERTEX, code: code.clone(), object }, proof: Proof::Slot }
        };
        let base = 0x8_0000_0000;
        for (modifier, form) in [(4 | 5 << 19, Some(5)), (0x14 | 5 << 19, None), (0, None)] {
            let program = with_modifier(modifier);
            let file = std::sync::Arc::new(FileStage::from_raw(&program.raw).unwrap());
            let built = Entry::of(file).forms;
            let placed = PlacedObjects::of_set(&EbootSet { graphics: vec![program], ..Default::default() }, base);
            let found = placed.get(base + 0x9000).unwrap().unwrap();
            assert_eq!(found.instance_slot, form, "modifier {modifier:#x}");
            assert_eq!(built, vec![form], "modifier {modifier:#x}");
        }
    }

    /// The capture takes a placed object's header from the record reader it is given (the executable's record), and a header no reader
    /// holds is never recorded as headerless.
    #[test]
    fn a_saved_pair_reads_a_placed_header_from_the_given_records_and_refuses_an_unread_one() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use super::super::wholeset::{BUNDLE_VERTEX, RawStage, Stage as FileStage};
        // sample() has the exact blank header of a stage without an object. Use the parsed vertex
        // record of the same program so that the saved pair can distinguish the two cases.
        let plain = vertex(None);
        let code = sample().vs.code.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        let object = placed_vertex_object(code.len() as u32);
        let file = FileStage::from_raw(&RawStage { kind: BUNDLE_VERTEX, code, object }).unwrap();
        assert_eq!(file.code_hash, plain.code_hash);
        let record = file.view.header;
        assert_ne!(record, absent_header(None));
        let at = 0x8_0000_1000;
        let mut input = SavedInput::default();
        let made = input.add_proven_with(
            0x40, 0, Stage { prepared: &plain, header: Some(at) }, None, &|_| 0, None, HeaderlessProof::default(),
            &|h, lo| (h == at && lo == NGG_PGM_LO).then(|| record.clone()),
        ).unwrap();
        assert!(made.vs_header);
        assert_eq!(input.programs[&made.id].vs.header, record);
        let headerless = SavedInput::default().add_proven(0x40, 0, Stage { prepared: &plain, header: None }, None, &|_| 0, None, HeaderlessProof::default());
        let headerless = headerless.unwrap();
        assert!(!headerless.vs_header);
        assert_ne!(headerless.id, made.id);
        assert_eq!(
            SavedInput::default().add_proven_with(0x40, 0, Stage { prepared: &plain, header: Some(at) }, None, &|_| 0, None, HeaderlessProof::default(), &|_, _| None).err(),
            Some("header_unreadable"),
        );
    }
}
