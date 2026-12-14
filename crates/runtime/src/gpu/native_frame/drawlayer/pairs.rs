//! The `{register, value}` pairs the title's own setters send for a draw, rebuilt from the draw's record (owner G488, G398, unit FW2).
//!
//! Every context register the draw layer's setters touch reaches the GPU the same way (`l19/fw2-diag.md` section 1): the title copies a
//! registry template (a static array of `{register index, value}` pairs the loader filled from `sceAgcGetRegisterDefaults2`, which this port
//! serves itself, `hle/libs/agc_defaults.rs`), puts its values in, and appends the pairs to a LOAD_CONTEXT_REG_INDEX batch in the command
//! buffer. So the owner-to-register map is three proven facts: the setter's code (which template it copies and what it puts in it), the
//! loader's registry id for that template, and the port's own table for that id. This file is those three facts, in code. Each section below
//! names the title's setter and its addresses, so every value follows the title's own arithmetic for every value of its inputs.
//!
//! The stream is the exact source of a register (the pair table is game memory). The record is the second source, used only where the stream
//! left the register unproven (`answer`), and never over a register the stream proved. Nothing here reads memory: the hooks read the title and
//! the record holds raw values, so every rule is a unit test (`pairs_tests`).
//!
//! Coverage (owner G398, every register this file writes, each value its inputs can hold):
//!
//! | registers | setter and template | inputs | status |
//! |---|---|---|---|
//! | `PA_CL_VPORT_XSCALE`, `YSCALE`, `ZSCALE`, `XOFFSET`, `YOFFSET`, `ZOFFSET`, `PA_SC_VPORT_SCISSOR_0_TL/BR`, `PA_SC_VPORT_ZMIN_0/ZMAX_0` | `+1d1f480`, registry 0x7690AF6F | rectangle (4 x i32, wrapping), Z pair, template top bits | handled for every i32 |
//! | `PA_CL_VTE_CNTL` | `+1d1f480`, registry 0x09AFDDAF | none: sent as stored | handled |
//! | `PA_CL_GB_VERT_CLIP_ADJ`, `HORZ_CLIP_ADJ` (the two `DISC_ADJ` as stored) | `+1d1f541..+1d1f678`, registry 0x95F0E7AC | rectangle | handled, every i32 |
//! | `PA_SU_HARDWARE_SCREEN_OFFSET` | `+1d1f541..+1d1f5fb`, registry 0xCE831B94 | rectangle | handled, every i32 |
//! | `PA_SC_GENERIC_SCISSOR_TL/BR` | four writers, registry 0x918106BB | `view.scissor` | handled |
//! | `CB_COLORn_*` (16 fields of 8 slots) | `+9126d0`, registry 0x38E92C91 | the owner's own block | handled (a slot whose block was not read: stated by nobody) |
//! | `CB_COLORn_PITCH`, `CB_COLORn_SLICE` | none | none | the title never sends them |
//! | `DB_Z_INFO` and the 16 pairs after it | `+91254a`, registry 0x67096014 | the owner's own block | handled |
//! | `PA_SU_POLY_OFFSET_DB_FMT_CNTL` | `+9125a3..+912650`, registry 0x2E418B83 | the owner's format code | handled for codes 1 and 3; codes 0 and 2 OR in an uninitialised stack dword: stream only |
//! | `CB_BLENDn_CONTROL`, `CB_TARGET_MASK` | `+9113a0`, `+9116d0`, registries 0xEF550356, 0x9E5AD592 | each control word's high dword, the mask | handled |
//! | `PA_SU_SC_MODE_CNTL` | `+911900` | the prepared word's pair | handled |
//! | `PA_SU_POLY_OFFSET_FRONT_*`, `BACK_*` | `+911900`, registries 0x05BB3BC6, 0xB48CBAB2 | the two bias floats | handled |
//! | `DB_DEPTH_CONTROL`, `DB_STENCIL_CONTROL`, `DB_STENCILREFMASK`, `_BF` | `+911ab0`, `+a579f0` | four prepared pairs, the reference, the override | handled |
//! | `VGT_INDEX_TYPE` | `+1d0b1e0` (seven callers) | the register word the import wrote | handled (per command buffer, queue order) |

use super::state::{Blend, DepthSlot, DepthState, DrawRecord, ColorSlot, Raster, State, Targets, BLEND, DEPTH, RASTER, TARGETS, VIEWPORT};
use crate::hle::libs::agc_defaults::PUBLIC;

/// The context file's base address and size in registers.
pub(crate) const CTX_BASE: u32 = 0x28000;
const CTX_REGISTERS: u32 = 0x2000;
/// VGT_INDEX_TYPE's byte address (UCONFIG register 0x243, `hle::libs::agc_cmd::REG_VGT_INDEX_TYPE`).
pub(crate) const VGT_INDEX_TYPE: u32 = 0x3090c;

/// The context byte address of register `index`.
pub(crate) const fn ctx(index: u32) -> u32 {
    CTX_BASE + 4 * index
}

/// The registry ids the setters' templates are filled from (the loader's lookups at `+1d064b0` and `+1d09690`).
pub(crate) mod id {
    /// The viewport builder's template (`eboot+0x2783640`, loader `+1d094c0`): 16 viewports of 10 pairs; the builder copies the first 10.
    pub const VIEWPORT: u32 = 0x7690_AF6F;
    pub const VTE_CNTL: u32 = 0x09AF_DDAF;
    pub const GB_ADJUST: u32 = 0x95F0_E7AC;
    pub const SCREEN_OFFSET: u32 = 0xCE83_1B94;
    pub const GENERIC_SCISSOR: u32 = 0x9181_06BB;
    /// The colour null template (`eboot+0x2783510`): 8 slots of 16 pairs.
    pub const COLOR_NULL: u32 = 0x38E9_2C91;
    /// The depth null template (`eboot+0x2783330`).
    pub const DEPTH_NULL: u32 = 0x6709_6014;
    pub const DEPTH_FORMAT: u32 = 0x2E41_8B83;
    pub const BLEND: u32 = 0xEF55_0356;
    pub const TARGET_MASK: u32 = 0x9E5A_D592;
    pub const POLY_FRONT: u32 = 0x05BB_3BC6;
    pub const POLY_BACK: u32 = 0xB48C_BAB2;
}

/// The `{register index, value}` run the port serves for registry id `id` (empty when it serves none).
pub(crate) fn registry(id: u32) -> &'static [(u32, u32)] {
    PUBLIC.iter().find(|def| def.id == id).map_or(&[], |def| def.regs)
}

/// The value the registry gives register `index` of `id`.
fn registry_value(id: u32, index: u32) -> Option<u32> {
    registry(id).iter().find(|pair| pair.0 == index).map(|pair| pair.1)
}

/// The first register index of registry `id`.
fn first_index(id: u32) -> Option<u32> {
    registry(id).first().map(|pair| pair.0)
}

// ------------------------------------------------------------------------------------------------------ the viewport block

/// The ten viewport values `+1d1f480` builds, in the template's order: XSCALE, YSCALE, ZSCALE, XOFFSET, YOFFSET, ZOFFSET, VPORT_SCISSOR_0_TL,
/// VPORT_SCISSOR_0_BR, ZMIN, ZMAX. `rect` is `x0, y0, x1, y1` as the title passed them (32-bit registers), `z` the two Z floats (`xmm0`, `xmm1`
/// of the call: 1.0 and 0.0 for the rectangle setter, 0.5 and 0.5 for the alternate viewport), `flags` the top bits of template entries 6 and 7.
///
/// The title's arithmetic, for every value of its integers: the extent `x1 - x0`, `y1 - y0` is a 32-bit wrapping subtraction converted as a
/// signed integer (`+1d1f4bf vpsubd`, `+1d1f541 vcvtdq2ps`); the origin is converted as an UNSIGNED 32-bit integer (`+1d1f4c3 vpmovzxdq` and the
/// 2^52 trick at `+1d1f4db`, then `vcvtpd2ps`); XSCALE is `w * 0.5`, YSCALE `h * -0.5` (the title's constant `(-0.5, 0.5)` at `0x24f42c0`: the
/// sign is the builder's, always negative), each offset one fused multiply-add `0.5 * extent + origin` (`+1d1f556 vfmadd231ps`); the scissor
/// words are the rectangle cut to 15 bits at bits 0 and 16, the template's top bits ORed in (`+1d1f507..+1d1f525`); ZMIN is 0.0 and ZMAX 1.0
/// (`+1d1f529`, `+1d1f530`).
pub(crate) fn viewport_values(rect: [i32; 4], z: [u32; 2], flags: [u32; 2]) -> [u32; 10] {
    let [x0, y0, x1, y1] = rect.map(|v| v as u32);
    let (w, h) = extent(x0, y0, x1, y1);
    let (ox, oy) = origin(x0, y0);
    let word = |x: u32, y: u32, flag: u32| (x & 0x7fff) | ((y << 16) & 0x7fff_0000) | flag;
    [
        (w * 0.5).to_bits(),
        (h * -0.5).to_bits(),
        z[0],
        0.5f32.mul_add(w, ox).to_bits(),
        0.5f32.mul_add(h, oy).to_bits(),
        z[1],
        word(x0, y0, flags[0]),
        word(x1, y1, flags[1]),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
    ]
}

/// The extent as the builder converts it: the wrapping 32-bit difference, as a signed integer, to f32.
fn extent(x0: u32, y0: u32, x1: u32, y1: u32) -> (f32, f32) {
    (x1.wrapping_sub(x0) as i32 as f32, y1.wrapping_sub(y0) as i32 as f32)
}

/// The origin as the builder converts it: an unsigned 32-bit integer to f64 (exact) and then to f32 (`vcvtpd2ps`, round to nearest even).
fn origin(x0: u32, y0: u32) -> (f32, f32) {
    (f64::from(x0) as f32, f64::from(y0) as f32)
}

/// The ten viewport pairs, at the registers the registry names for them. Without the template's top bits (`flags` `None`: the template could
/// not be read) the two scissor words, which carry them, are left out and the other eight are stated.
pub(crate) fn viewport_pairs(rect: [i32; 4], z: [u32; 2], flags: Option<[u32; 2]>) -> Vec<(u32, u32)> {
    let values = viewport_values(rect, z, flags.unwrap_or([0, 0]));
    registry(id::VIEWPORT)
        .iter()
        .take(10)
        .zip(values)
        .enumerate()
        .filter(|(position, _)| flags.is_some() || !matches!(*position, 6 | 7))
        .map(|(_, (pair, value))| (ctx(pair.0), value))
        .collect()
}

/// `vcvttps2dq`: truncation toward zero, and the integer indefinite value (`i32::MIN`) for NaN and out of range.
fn cvtt(value: f32) -> i32 {
    if value >= -2_147_483_648.0 && value < 2_147_483_648.0 { value as i32 } else { i32::MIN }
}

/// `PA_SU_HARDWARE_SCREEN_OFFSET`'s value (`+1d1f541..+1d1f5fb`) and the two floats the guard band math below uses (`+1d1f5d7`): the screen
/// offset in units of 16 pixels, rounded down after adding one half (`vroundps 9`, then truncation), each cut to at most 0x1fc, X in bits 2..8
/// and Y in bits 18..24, the template's other bits (`& 0xfe03fe03`) kept.
fn screen_offset(off: (f32, f32), template: u32) -> (u32, (f32, f32)) {
    let granule = |v: f32| cvtt((v * 0.0625 + 0.5).floor()).min(0x1fc);
    let (yi, xi) = (granule(off.1), granule(off.0));
    let word = (((yi as u32) << 16) & 0x01fc_0000) | (xi as u32 & 0x1fc) | (template & 0xfe03_fe03);
    // The two floats the guard band math subtracts: the same integers times 16 with the low six bits cleared (`vpslld 4`, `vpand 0xffffffc0`).
    let scaled = |v: i32| ((v as u32) << 4 & 0xffff_ffc0) as i32 as f32;
    (word, (scaled(xi), scaled(yi)))
}

/// The guard band adjusts (`+1d1f5f0..+1d1f678`), `(PA_CL_GB_VERT_CLIP_ADJ, PA_CL_GB_HORZ_CLIP_ADJ)`, for the scale pair `scale` (`xmm2`:
/// 1.0 and 1.0 for both callers of the builder, `+911ef6` and `+9140a5`).
fn guard_band(half: (f32, f32), off: (f32, f32), snapped: (f32, f32), scale: (f32, f32)) -> (f32, f32) {
    let c = f32::from_bits(0x46ff_fffe); // 32767.99609375, `0x237e1a0`
    let top = 32768.0f32; // `0x237f050`
    // Per axis (x is lane 1 and y lane 0 of the title's vectors): A = (c - half - off) + snapped, B = (off - half - snapped) + 32768, and the
    // smaller of the two (`vcmpltps B, A`: B when B < A, else A; NaN gives A).
    let pick = |half: f32, off: f32, snapped: f32| {
        let a = ((c - half) - off) + snapped;
        let b = ((off - half) - snapped) + top;
        if b < a { b } else { a }
    };
    let vert = pick(half.1, off.1, snapped.1) / (half.1 * scale.1);
    let horz = pick(half.0, off.0, snapped.0) / (half.0 * scale.0);
    (vert, horz)
}

/// The rest of the 16 pair block `+1d1f480` returns, from the rectangle alone: `PA_CL_VTE_CNTL` (sent as the registry gives it),
/// `PA_CL_GB_VERT_CLIP_ADJ` and `PA_CL_GB_HORZ_CLIP_ADJ` (computed), the two `DISC_ADJ` (as the registry gives them) and
/// `PA_SU_HARDWARE_SCREEN_OFFSET` (computed, the registry's other bits kept).
pub(crate) fn viewport_extra_pairs(rect: [i32; 4]) -> Vec<(u32, u32)> {
    let [x0, y0, x1, y1] = rect.map(|v| v as u32);
    let (w, h) = extent(x0, y0, x1, y1);
    let (ox, oy) = origin(x0, y0);
    // `xmm0`: (h * -0.5, w * 0.5) and its absolute value, the two half extents.
    let half = ((w * 0.5).abs(), (h * -0.5).abs());
    let off = (0.5f32.mul_add(w, ox), 0.5f32.mul_add(h, oy));
    let mut out = Vec::new();
    if let Some(&(index, value)) = registry(id::VTE_CNTL).first() {
        out.push((ctx(index), value));
    }
    if let Some(&(index, template)) = registry(id::SCREEN_OFFSET).first() {
        let (word, snapped) = screen_offset(off, template);
        out.push((ctx(index), word));
        let gb = registry(id::GB_ADJUST);
        if gb.len() >= 4 {
            let (vert, horz) = guard_band(half, off, snapped, (1.0, 1.0));
            // The template's own four pairs, with the first (vertical clip) and third (horizontal clip) values replaced (`+1d1f66e..+1d1f678`).
            let values = [vert.to_bits(), gb[1].1, horz.to_bits(), gb[3].1];
            out.extend(gb.iter().take(4).zip(values).map(|(pair, value)| (ctx(pair.0), value)));
        }
    }
    out
}

/// `PA_SC_GENERIC_SCISSOR_TL/BR` from the scissor the record holds: x and y at bits 0 and 16 (15 bits each), the template's top bits ORed
/// in. Four writers (the viewport setter's second block, the override, the clip push and pop) share one cache, so the record's last is the GPU's.
pub(crate) fn generic_scissor_words(state: &State) -> Result<(u32, u32), &'static str> {
    use super::state::ScissorWriter;
    let scissor = &state.view.scissor;
    if scissor.writer == ScissorWriter::None {
        return Err(reason::NO_SCISSOR);
    }
    if !scissor.flags_read {
        return Err(reason::SCISSOR_TEMPLATE_UNREAD);
    }
    let [x0, y0, x1, y1] = scissor.rect;
    Ok(((x0 & 0x7fff) | ((y0 & 0x7fff) << 16) | scissor.flags[0], (x1 & 0x7fff) | ((y1 & 0x7fff) << 16) | scissor.flags[1]))
}

fn generic_scissor_pairs(state: &State) -> Vec<(u32, u32)> {
    let Ok((tl, br)) = generic_scissor_words(state) else { return Vec::new() };
    registry(id::GENERIC_SCISSOR).iter().take(2).zip([tl, br]).map(|(pair, value)| (ctx(pair.0), value)).collect()
}

// ------------------------------------------------------------------------------------------------------------------ targets

/// The 16 colour pairs of every slot (`+9126d0`). The port's registry id 0x38E92C91 holds all eight slots (128 pairs, 16 a slot: the first ten
/// registers of slot `n` are the first slot's plus `15 * n`, the last six plus `n`, which is how the title rewrites every index,
/// `+912751..+912817`), so slot `n`'s registers are its own 16 entries. A bound slot sends the owner's block values there. A slot the setter
/// passes 0 for sends the registry's own values. A slot whose owner or block was not read states nothing.
fn color_pairs(targets: &Targets) -> Vec<(u32, u32)> {
    let null = registry(id::COLOR_NULL);
    let mut out = Vec::with_capacity(128);
    for slot in 0..8usize {
        let Some(run) = null.get(16 * slot..16 * slot + 16) else { break };
        match targets.color_slot(slot) {
            ColorSlot::Bound(block) => out.extend(run.iter().zip(block).map(|(pair, word)| (ctx(pair.0), (word >> 32) as u32))),
            ColorSlot::Null => out.extend(run.iter().map(|pair| (ctx(pair.0), pair.1))),
            ColorSlot::Unread => {}
        }
    }
    out
}

/// `PA_SU_POLY_OFFSET_DB_FMT_CNTL` for the depth owner's format code (`owner+0x1e0 & 3`, `+9125a3..+912650`): the registry value with the
/// bits `0xfffffe06` kept, ORed with what `+1d1dc80` returns for the code: 0xf0 for 1 and 0x1e9 for 3. For 0 and 2 that function fails and
/// writes nothing, so the setter ORs an uninitialised stack dword and no value but the stream's own is exact: `None`.
pub(crate) fn depth_format_control(code: u32) -> Option<u32> {
    let index = first_index(id::DEPTH_FORMAT)?;
    let template = registry_value(id::DEPTH_FORMAT, index)?;
    let function = match code & 3 {
        1 => 0xf0,
        3 => 0x1e9,
        _ => return None,
    };
    Some((template & 0xffff_fe06) | function)
}

/// The depth owner's pairs (`+91254a..+91259e`): the 17 pairs of its block, each at the register its own low dword names (the title does not
/// rewrite them), then the format control pair; with no owner the 17 pairs of the null template (no format pair).
fn depth_target_pairs(targets: &Targets) -> Vec<(u32, u32)> {
    match targets.depth_slot() {
        DepthSlot::Unread => Vec::new(),
        DepthSlot::Null => registry(id::DEPTH_NULL).iter().map(|&(index, value)| (ctx(index), value)).collect(),
        DepthSlot::Block(block) => {
            let mut out: Vec<(u32, u32)> = block
                .iter()
                .filter(|&&pair| (pair as u32) < CTX_REGISTERS)
                .map(|&pair| (ctx(pair as u32), (pair >> 32) as u32))
                .collect();
            if let (Some(index), Some(value)) = (first_index(id::DEPTH_FORMAT), targets.depth_format().and_then(depth_format_control)) {
                out.push((ctx(index), value));
            }
            out
        }
    }
}

// --------------------------------------------------------------------------------------------- blend, raster, depth control

/// `CB_BLENDn_CONTROL` and `CB_TARGET_MASK` (`+9113a0`, `+9116d0`): the title's qword for slot `n` has its LOW dword replaced by the register
/// index (`[eboot+0x27832d0] + n`), so the register is the qword's HIGH dword; the mask register is the request's mask dword whole.
fn blend_pairs(blend: &Blend) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    if let Some(base) = first_index(id::BLEND) {
        for slot in 0..8usize {
            if blend.seen & (1 << slot) != 0 {
                out.push((ctx(base + slot as u32), (blend.controls[slot] >> 32) as u32));
            }
        }
    }
    if blend.mask_seen
        && let Some(index) = first_index(id::TARGET_MASK)
    {
        out.push((ctx(index), blend.write_mask));
    }
    out
}

/// The 16.0 constant the polygon offset scale uses (`0x237e4e4`).
const OFFSET_SCALE_FACTOR: f32 = 16.0;

/// `PA_SU_SC_MODE_CNTL` (`+911900` sends the preset's qword unchanged: low dword the register index, high dword the value) and the polygon
/// offsets: front `(16 * bias[1], bias[0])` (`+9119a9..+9119e9`), back `(16 * bias[0], bias[0])` (`+911a39..+911a75`: the back scale uses the
/// first bias, as the title's code does).
fn raster_pairs(raster: &Raster) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let index = raster.word as u32;
    if index < CTX_REGISTERS {
        out.push((ctx(index), (raster.word >> 32) as u32));
    }
    let scale = |bits: u32| (f32::from_bits(bits) * OFFSET_SCALE_FACTOR).to_bits();
    let [first, second] = raster.bias;
    for (template, values) in [(id::POLY_FRONT, [scale(second), first]), (id::POLY_BACK, [scale(first), first])] {
        out.extend(registry(template).iter().take(2).zip(values).map(|(pair, value)| (ctx(pair.0), value)));
    }
    out
}

/// The depth setter's four pairs (`+911ab0`): pairs 0 and 1 are the preset's qwords as they are (low dword the register, high dword the value),
/// pairs 2 and 3 (the two stencil reference and mask registers) have their high dword rebuilt as `(high & 0x00ffff00) + reference +
/// 0x01000000` (`+911b81..+911bc9`). The reference is the stencil override's when it ran after the newest depth request (`+a57a96`, `+a57aaa`
/// build the same form), else the request's own (`dl`).
fn depth_control_pairs(depth: &DepthState, stencil_override: Option<u8>) -> Vec<(u32, u32)> {
    let reference = u32::from(stencil_override.unwrap_or(depth.reference));
    let mut out = Vec::new();
    for (position, &word) in depth.words.iter().enumerate() {
        let index = word as u32;
        let mut value = (word >> 32) as u32;
        if position >= 2 {
            value = (value & 0x00ff_ff00).wrapping_add(reference).wrapping_add(0x0100_0000);
        }
        if index < CTX_REGISTERS {
            out.push((ctx(index), value));
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------- the record

/// Why a record does not state a register (printed in the `unanswered` counts, never a refusal name a draw is booked with).
pub(crate) mod reason {
    pub const NO_VIEWPORT: &str = "record_states_no_viewport";
    pub const NO_SCISSOR: &str = "record_states_no_scissor";
    pub const SCISSOR_TEMPLATE_UNREAD: &str = "scissor_template_unread";
    pub const VIEWPORT_TEMPLATE_UNREAD: &str = "viewport_template_unread";
    pub const NO_TARGETS: &str = "record_states_no_targets";
    pub const NO_DEPTH_OWNER: &str = "record_has_no_depth_owner";
    pub const OWNER_UNREAD: &str = "owner_block_unread";
    pub const NEVER_SENT: &str = "title_never_writes_this_register";
    pub const STACK_GARBAGE: &str = "title_value_is_uninitialised_stack";
    pub const NO_BLEND_SLOT: &str = "record_states_no_blend_slot";
    pub const NO_RASTER: &str = "record_states_no_raster";
    pub const NO_DEPTH: &str = "record_states_no_depth";
    pub const NO_INDEX_TYPE: &str = "record_states_no_index_type";
    pub const USER_DATA: &str = "user_data_only_in_stream";
    pub const NO_FIELD: &str = "no_record_field";
}

/// Every register pair the record states (`(byte address, value)`), the title's own words for the draw, in no particular order. A register
/// the record cannot state is simply absent (`why_unstated` says why).
pub(crate) fn record_pairs(record: &DrawRecord) -> Vec<(u32, u32)> {
    let state = &record.state;
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(224);
    if state.have & VIEWPORT != 0 {
        let viewport = &state.viewport;
        out.extend(viewport_pairs(viewport.rect, viewport.z, viewport.flags));
        out.extend(viewport_extra_pairs(viewport.rect));
    }
    out.extend(generic_scissor_pairs(state));
    if state.have & TARGETS != 0 {
        out.extend(color_pairs(&state.targets));
        out.extend(depth_target_pairs(&state.targets));
    }
    if state.have & BLEND != 0 {
        out.extend(blend_pairs(&state.blend));
    }
    if state.have & RASTER != 0 {
        out.extend(raster_pairs(&state.raster));
    }
    if state.have & DEPTH != 0 {
        out.extend(depth_control_pairs(&state.depth, state.view.stencil_override));
    }
    if let Some(value) = record.index_type {
        out.push((VGT_INDEX_TYPE, value));
    }
    out
}

/// The value of the register at `address` among `pairs`.
pub(crate) fn value_at(pairs: &[(u32, u32)], address: u32) -> Option<u32> {
    pairs.iter().find(|pair| pair.0 == address).map(|pair| pair.1)
}

/// Why the record does not state the register at `address`, named by `name` (its refusal name's tail, e.g. `CB_COLOR3_ATTRIB`). Only
/// asked for a register `record_pairs` did not return.
pub(crate) fn why_unstated(record: &DrawRecord, address: u32, name: &str) -> &'static str {
    let state = &record.state;
    let in_registry = |id: u32, count: usize| registry(id).iter().take(count).any(|pair| ctx(pair.0) == address);
    if name.starts_with("SPI_SHADER_USER_DATA") || name.starts_with("COMPUTE_USER_DATA") {
        reason::USER_DATA
    } else if name == "VGT_INDEX_TYPE" {
        reason::NO_INDEX_TYPE
    } else if in_registry(id::VIEWPORT, 10) {
        if state.have & VIEWPORT == 0 {
            reason::NO_VIEWPORT
        } else {
            reason::VIEWPORT_TEMPLATE_UNREAD
        }
    } else if in_registry(id::VTE_CNTL, 1) || in_registry(id::GB_ADJUST, 4) || in_registry(id::SCREEN_OFFSET, 1) {
        reason::NO_VIEWPORT
    } else if in_registry(id::GENERIC_SCISSOR, 2) {
        generic_scissor_words(state).err().unwrap_or(reason::NO_FIELD)
    } else if name.starts_with("CB_COLOR") {
        if state.have & TARGETS == 0 {
            reason::NO_TARGETS
        } else if name.ends_with("_PITCH") || name.ends_with("_SLICE") {
            reason::NEVER_SENT
        } else {
            reason::OWNER_UNREAD
        }
    } else if name == "PA_SU_POLY_OFFSET_DB_FMT_CNTL" {
        if state.have & TARGETS == 0 {
            reason::NO_TARGETS
        } else if matches!(state.targets.depth_format(), Some(0 | 2)) {
            reason::STACK_GARBAGE
        } else if state.targets.depth.address == 0 {
            reason::NO_DEPTH_OWNER
        } else {
            reason::OWNER_UNREAD
        }
    } else if name.starts_with("DB_Z_") || name == "DB_STENCIL_INFO" || in_registry(id::DEPTH_NULL, 17) {
        if state.have & TARGETS == 0 { reason::NO_TARGETS } else { reason::OWNER_UNREAD }
    } else if name.starts_with("CB_BLEND") || name == "CB_TARGET_MASK" {
        reason::NO_BLEND_SLOT
    } else if name == "PA_SU_SC_MODE_CNTL" || name.starts_with("PA_SU_POLY_OFFSET") {
        reason::NO_RASTER
    } else if matches!(name, "DB_DEPTH_CONTROL" | "DB_STENCIL_CONTROL" | "DB_STENCILREFMASK" | "DB_STENCILREFMASK_BF") {
        reason::NO_DEPTH
    } else {
        reason::NO_FIELD
    }
}
