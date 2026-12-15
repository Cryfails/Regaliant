//! The native renderer's binding model for translated programs (the native
//! line, docs/NATIVE-DESIGN.md part N3; built on this translator so that its
//! semantics and their fixes are shared with the translated renderer).
//!
//! [`translate_native`] translates a program as [`super::translate`] does
//! with one difference: images and samplers are not descriptor bindings of
//! their own but entries of one bindless heap (descriptor set [`HEAP_SET`]),
//! picked by handles the command's SGPR data carries after the translated
//! layout ([`Layout`]). So one module serves every command of its program,
//! whatever textures they bind, and a command binds nothing: its executor
//! writes the view and sampler indices into the SGPR data it writes anyway.
//! Buffers are read through their device addresses (`Spec::addresses`,
//! required), with formats as the spec gives them (`FORMAT_RT` for run-time
//! formats).
//!
//! The heap: binding [`HEAP_SAMPLED`] sampled image views, [`HEAP_STORAGE`]
//! storage image views, [`HEAP_SAMPLERS`] samplers, each a runtime array
//! (descriptor indexing). Every image type a module uses is its own array
//! variable aliasing the binding, so an index must name a view of the type
//! [`HandleKind`] gives for that handle.

use super::{e, ImageDim, ImageRes, NumClass, Output, ResSpec, Spec, R, T};
use crate::analysis::{Plan, ResKind};
use crate::Inst;
use rspirv::spirv::{self, Capability, Decoration, GlslStd450Op as GLOp, StorageClass, Word};
use std::collections::BTreeSet;

fn exec_consts_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("DS_EXEC_CONSTS").ok().as_deref() == Some("0"))
}

/// The constant [`exec_constant_slice`] slices at each lane, if `ins` is a
/// move of one into EXEC: (low, high dword, 64-bit move). 0 and all lanes
/// are the same in every lane and are left to the plain move.
fn sliced_constant(ins: &Inst) -> Option<(u32, u32, bool)> {
    if exec_consts_off() || ins.enc != crate::Enc::Sop1 {
        return None;
    }
    let name = ins.name()?;
    if !matches!(name, "s_mov_b64" | "s_mov_b32") || !matches!(ins.sdst(), crate::OP_EXEC_LO | crate::OP_EXEC_HI) {
        return None;
    }
    let s = ins.ssrc0();
    // (As the translator widens 64-bit operands: inline integers sign-extended, literals zero-extended.)
    let (lo, hi): (u32, u32) = match s {
        129..=192 => ((s - 128) as u32, 0),
        193..=208 => ((-((s - 192) as i32)) as u32, u32::MAX),
        crate::OP_LITERAL => (ins.lit?, 0),
        _ => return None,
    };
    let wide = name == "s_mov_b64";
    if (wide && ((lo == 0 && hi == 0) || (lo == u32::MAX && hi == u32::MAX))) || (!wide && (lo == 0 || lo == u32::MAX)) {
        return None;
    }
    Some((lo, hi, wide))
}

fn mask_consts_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("DS_MASK_CONSTS").ok().as_deref() == Some("0"))
}

/// The bitwise ops of lane masks whose constant operands a per-lane translation slices at each
/// lane ([`mask_constant_slices`]), by pc: each operand's hardware-layout value (low, high dword)
/// where it is a constant, an inline integer or literal or an SGPR (pair) that a constant move or
/// bitfield mask (s_mov, s_movk, s_bfm) set earlier in its block. The ops: the 64-bit and, or,
/// xor, andn2, orn2, nand, nor and xnor that read or write VCC or EXEC (wave32: the 32-bit ones
/// that read or write EXEC). Constants of 0 and all lanes are the same in every lane and left
/// out. `s_and_b64 vcc, 1, vcc` is lane 0 alone after a wave's reduction: the GI tree's marking
/// passes add their wave's count so, and per lane the constant's bit 0 stood for every lane, each
/// adding the count; `s_bfm_b64 vcc, 1, 63` then `s_or_b64 exec, 1, vcc` run lanes 0 and 63 of
/// a particle program (NATIVE-FINDINGS.md 2026-12-08). (`DS_MASK_CONSTS=0`: off, as before.)
pub fn mask_constants(code: &[Inst], wave64: bool) -> crate::HashMap<u32, [Option<(u32, u32)>; 2]> {
    let mut out = crate::HashMap::default();
    if exec_consts_off() || mask_consts_off() {
        return out;
    }
    use crate::{OP_EXEC_LO, OP_LITERAL, OP_VCC_HI, OP_VCC_LO};
    let starts = super::block_starts(code);
    let mut known: [Option<u32>; 128] = [None; 128];
    for ins in code {
        if starts.contains(&ins.pc) {
            known = [None; 128];
        }
        let name = ins.name().unwrap_or("");
        // An operand's value: inline integers sign-extended, literals zero-extended (as the
        // translator widens 64-bit operands), an SGPR (pair) set to a constant.
        let value = |s: u16, wide: bool, known: &[Option<u32>; 128]| -> Option<(u32, u32)> {
            match s {
                129..=192 => Some(((s - 128) as u32, 0)),
                193..=208 => Some(((-((s - 192) as i32)) as u32, if wide { u32::MAX } else { 0 })),
                OP_LITERAL => Some((ins.lit?, 0)),
                0..=105 | OP_VCC_LO | OP_VCC_HI => {
                    let lo = known[s as usize]?;
                    let hi = if wide { known.get(s as usize + 1).copied().flatten()? } else { 0 };
                    Some((lo, hi))
                }
                _ => None,
            }
        };
        if ins.enc == crate::Enc::Sop2 {
            let stem = name.strip_prefix("s_").unwrap_or("");
            let (stem, wide) = match (stem.strip_suffix("_b64"), stem.strip_suffix("_b32")) {
                (Some(x), _) => (x, true),
                (_, Some(x)) => (x, false),
                _ => ("", false),
            };
            let (s0, s1, d) = (ins.ssrc0(), ins.ssrc1(), ins.sdst());
            let mask = |r: u16| r == OP_EXEC_LO || (wave64 && r == OP_VCC_LO);
            if wide == wave64 && matches!(stem, "and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor") && (mask(d) || mask(s0) || mask(s1)) {
                let trivial = |(lo, hi): (u32, u32)| if wide { (lo == 0 && hi == 0) || (lo == u32::MAX && hi == u32::MAX) } else { lo == 0 || lo == u32::MAX };
                let c = [s0, s1].map(|x| value(x, wide, &known).filter(|&v| !trivial(v)));
                if c.iter().any(Option::is_some) {
                    out.insert(ins.pc, c);
                }
            }
        }
        // What it leaves in the SGPRs: a constant, or not known.
        let d = ins.sdst() as usize;
        let tracked = |d: usize| d < 106 || d == OP_VCC_LO as usize || d == OP_VCC_HI as usize;
        let set: Option<Vec<(usize, Option<u32>)>> = match (ins.enc, name) {
            (crate::Enc::Sop1, "s_mov_b32") if tracked(d) => Some(vec![(d, value(ins.ssrc0(), false, &known).map(|v| v.0))]),
            (crate::Enc::Sop1, "s_mov_b64") if tracked(d) && tracked(d + 1) => {
                let v = value(ins.ssrc0(), true, &known);
                Some(vec![(d, v.map(|v| v.0)), (d + 1, v.map(|v| v.1))])
            }
            (crate::Enc::Sopk, "s_movk_i32") if tracked(d) => Some(vec![(d, Some(ins.simm16() as i16 as i32 as u32))]),
            (crate::Enc::Sop2, "s_bfm_b64") if tracked(d) && tracked(d + 1) => {
                let v = value(ins.ssrc0(), false, &known).zip(value(ins.ssrc1(), false, &known)).map(|((a, _), (b, _))| (1u64 << (a & 63)).wrapping_sub(1) << (b & 63));
                Some(vec![(d, v.map(|v| v as u32)), (d + 1, v.map(|v| (v >> 32) as u32))])
            }
            (crate::Enc::Sop2, "s_bfm_b32") if tracked(d) => {
                let v = value(ins.ssrc0(), false, &known).zip(value(ins.ssrc1(), false, &known)).map(|((a, _), (b, _))| (1u32 << (a & 31)).wrapping_sub(1) << (b & 31));
                Some(vec![(d, v)])
            }
            _ => None,
        };
        if name.starts_with("s_movrel") {
            known = [None; 128];
        } else if let Some(set) = set {
            for (r, v) in set {
                known[r] = v;
            }
        } else {
            for (r, k) in known.iter_mut().enumerate() {
                if k.is_some() && super::writes_sgpr(ins, r as u16) {
                    *k = None;
                }
            }
        }
    }
    out
}

/// Per lane (EXEC holding this lane's bit in bit 0, outside wave-mask mode), the constant operands
/// [`mask_constants`] found for `ins` as this lane's bit of each (bit L of the hardware-layout
/// constant for lane L) in bit 0: each operand's low and high dword, or None.
pub(crate) fn mask_constant_slices(tr: &mut T, ins: &Inst) -> R<[Option<(Word, Word)>; 2]> {
    let mut out = [None, None];
    if tr.own_bit.is_some() || tr.w2 {
        return Ok(out);
    }
    let Some(&c) = tr.mask_consts.get(&ins.pc) else { return Ok(out) };
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    for (k, v) in c.iter().enumerate() {
        let Some((lo, hi)) = *v else { continue };
        let lane = tr.lane()?;
        let (k32, k31, one) = (tr.u(32), tr.u(31), tr.u(1));
        let sh = e(tr.b.bitwise_and(u, None, lane, k31))?;
        let wl = tr.u(lo);
        let bl = e(tr.b.shift_right_logical(u, None, wl, sh))?;
        let w = if tr.spec.wave64 {
            let wh = tr.u(hi);
            let bh = e(tr.b.shift_right_logical(u, None, wh, sh))?;
            let in_hi = e(tr.b.u_greater_than_equal(bt, None, lane, k32))?;
            e(tr.b.select(u, None, in_hi, bh, bl))?
        } else {
            bl
        };
        let bit = e(tr.b.bitwise_and(u, None, w, one))?;
        let z = tr.u(0);
        out[k] = Some((bit, z));
    }
    Ok(out)
}

/// For the per-invocation analyses (`active::known_active`): `ins` moves a
/// constant into EXEC that [`exec_constant_slice`] slices, so this lane's
/// bit is not known after it.
pub(crate) fn slices_exec_constant(ins: &Inst) -> bool {
    sliced_constant(ins).is_some()
}

/// Per lane (EXEC holding this lane's bit in bit 0, outside wave-mask mode),
/// `s_mov_b64 exec, <constant>` gives each lane its own bit of the
/// hardware-layout constant (bit L for lane L) and `s_mov_b32 exec_lo|hi,
/// <constant>` the lanes of that half theirs, the other half keeping its
/// own: the lanes the constant leaves out stop executing, as on the
/// hardware. Before, the constant's bit 0 stood for every lane (the
/// instance counter added its wave's sum 64 times, NATIVE-FINDINGS.md
/// 2026-11-26 night). True when it translated the instruction.
/// (`DS_EXEC_CONSTS=0`: off, as before.)
pub(crate) fn exec_constant_slice(tr: &mut T, ins: &Inst, _name: &str) -> R<bool> {
    if tr.own_bit.is_some() {
        return Ok(false);
    }
    let Some((lo, hi, wide)) = sliced_constant(ins) else { return Ok(false) };
    let d = ins.sdst();
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let lane = tr.lane()?;
    let (k32, k31, one) = (tr.u(32), tr.u(31), tr.u(1));
    let in_hi = e(tr.b.u_greater_than_equal(bt, None, lane, k32))?;
    let sh = e(tr.b.bitwise_and(u, None, lane, k31))?;
    let bit_of = |tr: &mut T, word: u32| -> R<Word> {
        let w = tr.u(word);
        let x = e(tr.b.shift_right_logical(u, None, w, sh))?;
        e(tr.b.bitwise_and(u, None, x, one))
    };
    let new_bit = if wide {
        let bl = bit_of(tr, lo)?;
        let bh = bit_of(tr, hi)?;
        e(tr.b.select(u, None, in_hi, bh, bl))?
    } else {
        let b = bit_of(tr, lo)?;
        let old = tr.sreg(crate::OP_EXEC_LO as u32)?;
        let old_bit = e(tr.b.bitwise_and(u, None, old, one))?;
        let mine = if d == crate::OP_EXEC_LO { e(tr.b.logical_not(bt, None, in_hi))? } else { in_hi };
        e(tr.b.select(u, None, mine, b, old_bit))?
    };
    tr.set_sreg(crate::OP_EXEC_LO as u32, new_bit)?;
    let z = tr.u(0);
    tr.set_sreg(crate::OP_EXEC_HI as u32, z)?;
    Ok(true)
}

/// Whether a program writes into EXEC a constant other than 0 and all lanes
/// (`s_mov_b64 exec, 1`: lane 0 alone after a wave's reduction): the
/// programs [`exec_constant_slice`] changes per lane (12 of the engine's
/// compute programs, 7 of them translated per lane; the survey's and the
/// inspection's name for the pattern). Forcing such single waves into
/// lockstep and wave-mask mode instead was tried and hung the translated
/// renderer's queues (NATIVE-TRIED.md 2026-11-26 night).
pub fn writes_exec_constant(code: &[Inst]) -> bool {
    code.iter().any(|i| {
        i.enc == crate::Enc::Sop1
            && matches!(i.name(), Some("s_mov_b64" | "s_mov_b32"))
            && matches!(i.sdst(), crate::OP_EXEC_LO | crate::OP_EXEC_HI)
            && (matches!(i.ssrc0(), 129..=192 | 194..=208) || (i.ssrc0() == crate::OP_LITERAL && i.lit.is_some_and(|l| l != 0 && l != u32::MAX)))
    })
}

/// The heap's descriptor set.
pub const HEAP_SET: u32 = 1;
/// Its bindings.
pub const HEAP_SAMPLED: u32 = 0;
pub const HEAP_STORAGE: u32 = 1;
pub const HEAP_SAMPLERS: u32 = 2;

/// The entries a native module's image table spans (main's binding takes
/// [`super::IMAGE_TABLE_LEN`]): the specular IBL's probe cubes are a 256-entry
/// table, and in 4-2 20 cubes sat past the 64th. The record writer fills
/// the slots past main's 64 with entry 63, as main's clamp reads, unless
/// `DS_NATIVE_TABLE_LONG=1`.
pub const NATIVE_TABLE_LEN: u32 = 256;

/// The heaps' parts by class (NATIVE-DESIGN.md 9): float views below `SAMPLED_FLOAT` and
/// `STORAGE_FLOAT`, then signed and then unsigned integer views, `SAMPLED_INT` and `STORAGE_INT`
/// indices each. The runtime gives every view an index in its class's part, so a program's
/// dynamic form (`Spec::dyn_classes`) tells an image's class from its view's index.
pub const SAMPLED_FLOAT: u32 = 1 << 16;
pub const SAMPLED_INT: u32 = 4096;
pub const STORAGE_FLOAT: u32 = 1 << 14;
pub const STORAGE_INT: u32 = 2048;

/// The first index and the length of a heap's (`storage`) part for views of `class`.
pub fn class_part(storage: bool, class: NumClass) -> (u32, u32) {
    let (fl, int) = if storage { (STORAGE_FLOAT, STORAGE_INT) } else { (SAMPLED_FLOAT, SAMPLED_INT) };
    match class {
        NumClass::Float => (0, fl),
        NumClass::Sint => (fl, int),
        NumClass::Uint => (fl + int, int),
    }
}

/// The images a program's dynamic form types by their views' indices (`Spec::dyn_classes`), as a
/// mask of resources below 64: images of one view (sampled without depth comparison, storage,
/// storage per level) that no instruction samples (image_sample, image_gather4, image_get_lod),
/// where a view's class is all the module's type depends on, and read-only 3D-or-2D images (both
/// views of the image's own class: the 3D view's index tells it). In the library 191 of 8,921
/// compute and 562 of 7,074 pixel programs have one, no vertex program, before the 3D-or-2D ones
/// (native-survey --unsampled, 2026-12-06): the check's kept variants still without a dynamic form
/// then were nearly all on 3D-or-2D images (158 of 162 compute images, 98 of 103 pixel).
/// `RDNA_DYN_SAMPLED=1` (a test, 2026-12-15): sampled images typed by their views in every
/// program's dynamic form (`Spec::dyn_sampled` asks it for one). For all, 3,596 compute programs
/// had a dynamic form (191 without), and the preparation, which makes each, went from ~640 s to
/// past 1,100 s for its first 800 programs: by default the executable's own programs alone.
pub fn sampled_dynamic() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RDNA_DYN_SAMPLED").ok().as_deref() == Some("1"))
}

pub fn dynamic_images(code: &[Inst], plan: &Plan, layout: &Layout, sampled_too: bool) -> u64 {
    // (`sampled_dynamic`: sampled and gathered images typed by their views too, so a program
    // sampling an integer image has a form to serve it while its variant is made (the studio
    // logo's ~2 s wait at a new player's first start). `image_get_lod` has no integer form.)
    let too = sampled_too || sampled_dynamic();
    let (mut sampled, mut lod) = (0u64, 0u64);
    for i in code {
        let n = i.name().unwrap_or("");
        let bit = plan.inst_res.get(&i.pc).map(|&(ri, _)| ri).filter(|&ri| ri < 64).map_or(0, |ri| 1u64 << ri);
        if n.starts_with("image_sample") || n.starts_with("image_gather") {
            sampled |= bit;
        } else if n == "image_get_lod" {
            lod |= bit;
        }
    }
    // (No multisampled image, sampled or storage: the dynamic form's variables of one need
    // `StorageImageMultisample`, which that path does not declare: 4 of the executable's
    // programs' forms were invalid, storage ones among them, before sampled images came in.)
    let msaa = |h: &&Handle| matches!(h.kind, HandleKind::Sampled { dim: ImageDim::D2Msaa | ImageDim::D2MsaaArray, .. } | HandleKind::Storage { dim: ImageDim::D2Msaa | ImageDim::D2MsaaArray, .. });
    layout
        .handles
        .iter()
        .filter(|h| h.resource < 64 && lod >> h.resource & 1 == 0 && !msaa(h) && (sampled >> h.resource & 1 == 0 || too))
        .filter(|h| plan.resources.get(h.resource).is_some_and(|r| r.kind == ResKind::Image))
        .filter(|h| matches!(h.kind, HandleKind::Sampled { depth: false, .. } | HandleKind::Sampled3dOr2d { depth: false, .. } | HandleKind::Storage { .. } | HandleKind::StorageMips { .. }))
        .fold(0, |m, h| m | 1 << h.resource)
}

/// What a handle names (the view or sampler its index must be).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleKind {
    /// One sampled view of the dimension the host binds (1D as 2D), class
    /// and kind (`depth`: a depth/stencil view, for depth comparisons).
    Sampled { dim: ImageDim, class: NumClass, depth: bool },
    /// An `ImageDim::D3OrD2` resource (`cube`: `ImageDim::CubeOr2D`): two indices, its 3D (cube
    /// array) view, then its 2D view (the module picks by the T#'s type). (A cube as a cube array,
    /// one cube or more: the hardware's face coordinate is the cube's index times 8 plus the
    /// face. Declared and bound as one cube, the lights' cube patterns, 32 cubes in one T#, all
    /// read the first cube's -Z face, NATIVE-FINDINGS.md 2026-12-09.)
    Sampled3dOr2d { class: NumClass, depth: bool, cube: bool },
    /// One storage view.
    Storage { dim: ImageDim, class: NumClass },
    /// [`super::MIP_VIEWS`] storage views, one per mip level from the T#'s
    /// base level, consecutive in the heap from the handle's index.
    StorageMips { dim: ImageDim, class: NumClass },
    /// [`NATIVE_TABLE_LEN`] sampled views, one index each: the entries of a
    /// T# table the program indexes at run time.
    Table { dim: ImageDim, class: NumClass },
    /// Two sampler indices: the S# as it is, then the same S# with depth
    /// comparison enabled (for depth-compare instructions).
    Sampler,
}

/// One resource's handle in the SGPR data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handle {
    /// The plan's resource index.
    pub resource: usize,
    /// Its first dword in the SGPR data.
    pub at: u32,
    pub dwords: u32,
    pub kind: HandleKind,
    /// A sampler only the program's explicit-level samples use (`image_sample_l`, `_lz` and
    /// their kin, `lod_samplers`): given without the upscalers' texture bias, which would move
    /// the level the program chose (the title blurs by level: the character creator's
    /// background, sharp under the upscalers until 2026-12-11). A sampler its other samples use
    /// too has three dwords, the third the same S# without the bias for its explicit-level
    /// samples (`sampler_placeholder_unbiased`).
    pub unbiased: bool,
}

/// Where the handles are: after the translated layout's dwords
/// ([`super::sgpr_data_dwords`]), in plan order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub handles: Vec<Handle>,
    /// The SGPR data's dwords with the handles.
    pub dwords: u32,
}

/// Whether a sampling instruction selects its level itself (its name's parts hold `l` or `lz`:
/// `image_sample_l`, `image_sample_c_lz_o`, `image_gather4_lz`).
pub(crate) fn explicit_lod(name: &str) -> bool {
    (name.starts_with("image_sample") || name.starts_with("image_gather")) && name.split('_').any(|p| p == "l" || p == "lz")
}

/// `DS_NATIVE_LOD_SPLIT=0` (a test, with a cache folder of its own, `DS_NATIVE_CACHE_DIR`: the
/// translations differ): explicit-level samples given the program's sampler with the upscalers'
/// texture bias like its other samples (`lod_samplers`, `sampler_placeholder_unbiased`; as
/// before 2026-12-11).
pub(crate) fn lod_split() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("DS_NATIVE_LOD_SPLIT").ok().as_deref() != Some("0"))
}

/// The samplers the program's explicit-level samples use (`explicit_lod`) and those its other
/// samples use (`image_get_lod` among them), as the translator finds them.
fn lod_samplers(code: &[Inst], plan: &Plan) -> (BTreeSet<usize>, BTreeSet<usize>) {
    let (mut explicit, mut other) = (BTreeSet::new(), BTreeSet::new());
    if !lod_split() {
        return (explicit, other);
    }
    for i in code {
        let Some(n) = i.name() else { continue };
        if !(n.starts_with("image_sample") || n.starts_with("image_gather") || n == "image_get_lod") {
            continue;
        }
        let Some(&(_, Some(s))) = plan.inst_res.get(&i.pc) else { continue };
        if explicit_lod(n) {
            explicit.insert(s);
        } else {
            other.insert(s);
        }
    }
    (explicit, other)
}

/// Images whose instructions select a mip level (as the translator finds them).
fn mip_resources(code: &[Inst], plan: &Plan) -> BTreeSet<usize> {
    code.iter().filter(|i| matches!(i.name(), Some("image_store_mip" | "image_load_mip"))).filter_map(|i| plan.inst_res.get(&i.pc).map(|&(ri, _)| ri)).collect()
}

/// The handle layout of a program translated with `spec` (its executor's
/// guide to what to write where).
pub fn layout(code: &[Inst], plan: &Plan, spec: &Spec) -> R<Layout> {
    let mips = mip_resources(code, plan);
    let (explicit, other) = lod_samplers(code, plan);
    let mut at = super::sgpr_data_dwords(plan);
    let mut handles = Vec::new();
    for (i, r) in plan.resources.iter().enumerate() {
        let kind = match (r.kind, spec.resources.get(i)) {
            (ResKind::Buffer | ResKind::Global, _) => continue,
            (ResKind::Image, Some(ResSpec::Image { dim: d @ (ImageDim::D3OrD2 | ImageDim::CubeOr2D), class, depth })) if !r.written => HandleKind::Sampled3dOr2d { class: *class, depth: *depth, cube: *d == ImageDim::CubeOr2D },
            (ResKind::Image, Some(ResSpec::Image { dim, class, depth })) => {
                if r.written {
                    if spec.mip_views && mips.contains(&i) {
                        HandleKind::StorageMips { dim: *dim, class: *class }
                    } else {
                        HandleKind::Storage { dim: *dim, class: *class }
                    }
                } else {
                    HandleKind::Sampled { dim: *dim, class: *class, depth: *depth }
                }
            }
            (ResKind::Sampler, _) => HandleKind::Sampler,
            (ResKind::ImageTable, Some(ResSpec::Image { dim, class, .. })) => {
                if r.written {
                    return Err(format!("image table {i} is written (storage tables unsupported)"));
                }
                HandleKind::Table { dim: *dim, class: *class }
            }
            (ResKind::Image | ResKind::ImageTable, _) => return Err(format!("image resource {i} has no specialization")),
        };
        let both = kind == HandleKind::Sampler && explicit.contains(&i) && other.contains(&i);
        let dwords = match kind {
            HandleKind::Sampler if both => 3,
            HandleKind::Sampled3dOr2d { .. } | HandleKind::Sampler => 2,
            HandleKind::Table { .. } => NATIVE_TABLE_LEN,
            _ => 1,
        };
        handles.push(Handle { resource: i, at, dwords, kind, unbiased: kind == HandleKind::Sampler && explicit.contains(&i) && !both });
        at += dwords;
    }
    Ok(Layout { handles, dwords: at })
}

/// The native binding model's LOD statistics (`Spec::lod_stats`): their dwords (as
/// `LOD_STATS_DWORDS`) this many bytes past the zero page, whose device address the address
/// block's header holds; the executor keeps them there (the zero page's buffer is that much
/// larger), copies them out at the title's GetLodStats and starts them again.
pub const NATIVE_LOD_STATS_AT: u32 = 64 << 10;

/// `Spec::exec_counts` (diagnosis): the execution counts past the LOD statistics, four dwords a
/// slot (the subgroup's executions of a block and their lanes, each a 64-bit sum, low dword
/// first), in `COUNT_REGIONS` regions of `REGION_SLOTS`: a translation's region by its spec
/// (`count_region`), its blocks' slots by their place in the entry point's function.
pub const NATIVE_COUNTS_AT: u32 = NATIVE_LOD_STATS_AT + super::LOD_STATS_DWORDS * 4;
pub const COUNT_REGIONS: u32 = 8;
/// Blocks past a region's slots are not counted.
pub const REGION_SLOTS: u32 = 4096;
pub const COUNT_SLOTS: u32 = COUNT_REGIONS * REGION_SLOTS;

/// The count region of a translation with `spec` (`Spec::exec_counts`): by its words, so that
/// the runtime finds each counted spec's region (two specs in one region add to the same slots:
/// the runtime warns).
pub fn count_region(spec: &super::Spec) -> u32 {
    use std::hash::{Hash, Hasher};
    let mut s = spec.clone();
    s.exec_counts = true;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.to_words().hash(&mut h);
    (h.finish() % COUNT_REGIONS as u64) as u32
}

/// Native translations of programs that sample with `Spec::lod_stats`: [measuring, pixel stages
/// left without the statistics as their tests run after them] (diagnosis).
pub static LOD_TRANSLATIONS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Translates a program for the native binding model: the module, and the
/// handle layout its executor fills.
pub fn translate_native(code: &[Inst], plan: &Plan, spec: &Spec) -> R<(Output, Layout)> {
    if !spec.addresses {
        return Err("the native binding model reads buffers through device addresses (`Spec::addresses`)".into());
    }
    let lay = layout(code, plan, spec)?;
    let dyn_mask = if spec.dyn_classes { dynamic_images(code, plan, &lay, spec.dyn_sampled) } else { 0 };
    let out = super::translate_mode(code, plan, spec, Some(Heap::new(lay.clone(), dyn_mask)))?;
    Ok((out, lay))
}

/// The heap's variables of one module, and the resources' placeholders.
pub(crate) struct Heap {
    #[cfg(test)]
    pub(super) full_watchdog: bool,
    layout: Layout,
    /// Runtime-array variables by (image type, storage).
    arrays: crate::HashMap<(Word, bool), Word>,
    samplers: Option<Word>,
    /// An image resource's placeholder variable -> (its heap array, its
    /// handle's dword).
    images: crate::HashMap<Word, (Word, u32)>,
    /// A sampler's placeholder -> its handle's dword (plain or compare).
    sampler_handles: crate::HashMap<Word, u32>,
    /// `Spec::dyn_classes`: the images typed by their views' indices (`dynamic_images`).
    dyn_mask: u64,
}

impl Heap {
    pub(crate) fn new(layout: Layout, dyn_mask: u64) -> Heap {
        Heap {
            #[cfg(test)]
            full_watchdog: false,
            layout, arrays: Default::default(), samplers: None, images: Default::default(), sampler_handles: Default::default(), dyn_mask,
        }
    }
    fn handle(&self, r: usize) -> R<Handle> {
        self.layout.handles.iter().find(|h| h.resource == r).copied().ok_or_else(|| format!("resource {r} has no handle"))
    }
}

fn heap<'a>(tr: &'a mut T) -> R<&'a mut Heap> {
    tr.native.as_mut().ok_or_else(|| "not translating for the native binding model".to_string())
}

/// The heap array variable for images of `img_ty` (declared at first use).
fn array_var(tr: &mut T, img_ty: Word, storage: bool) -> R<Word> {
    if let Some(&v) = heap(tr)?.arrays.get(&(img_ty, storage)) {
        return Ok(v);
    }
    tr.b.extension("SPV_EXT_descriptor_indexing");
    tr.b.capability(Capability::RuntimeDescriptorArray);
    let rta = tr.b.type_runtime_array(img_ty);
    let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, rta);
    let v = tr.global_var(pt, StorageClass::UniformConstant);
    tr.b.decorate(v, Decoration::DescriptorSet, [rspirv::dr::Operand::LiteralBit32(HEAP_SET)]);
    tr.b.decorate(v, Decoration::Binding, [rspirv::dr::Operand::LiteralBit32(if storage { HEAP_STORAGE } else { HEAP_SAMPLED })]);
    heap(tr)?.arrays.insert((img_ty, storage), v);
    Ok(v)
}

/// The image type the translator declares for a resource of this kind.
fn image_type(tr: &mut T, dim: ImageDim, class: NumClass, storage: bool) -> Word {
    let sampled_ty = match class {
        NumClass::Float => tr.t.f32,
        NumClass::Sint => tr.t.i32,
        NumClass::Uint => tr.t.u32,
    };
    let (sd, arrayed, ms) = match dim {
        ImageDim::D1 | ImageDim::D2 => (spirv::Dim::Dim2D, 0, 0),
        ImageDim::D3 | ImageDim::D3OrD2 => (spirv::Dim::Dim3D, 0, 0),
        ImageDim::Cube | ImageDim::CubeOr2D => (spirv::Dim::DimCube, 0, 0),
        ImageDim::CubeArray => (spirv::Dim::DimCube, 1, 0),
        ImageDim::D1Array | ImageDim::D2Array => (spirv::Dim::Dim2D, 1, 0),
        ImageDim::D2Msaa => (spirv::Dim::Dim2D, 0, 1),
        ImageDim::D2MsaaArray => (spirv::Dim::Dim2D, 1, 1),
    };
    tr.b.type_image(sampled_ty, sd, 0, arrayed, ms, if storage { 2 } else { 1 }, spirv::ImageFormat::Unknown, None)
}

/// A placeholder for an image resource's variable, recorded with its heap
/// array and handle dword.
fn placeholder(tr: &mut T, img_ty: Word, storage: bool, at: u32) -> R<Word> {
    let arr = array_var(tr, img_ty, storage)?;
    let ph = tr.b.id();
    heap(tr)?.images.insert(ph, (arr, at));
    Ok(ph)
}

/// Declares resource `i` for the native binding model in the translator's
/// resource loop. Returns false for resources it leaves to that loop
/// (buffers: device addresses).
pub(crate) fn declare_resource(tr: &mut T, i: usize, kind: ResKind) -> R<bool> {
    if matches!(kind, ResKind::Buffer | ResKind::Global) {
        return Ok(false);
    }
    let h = heap(tr)?.handle(i)?;
    match h.kind {
        HandleKind::Sampled3dOr2d { depth: false, cube, .. } if dynamic(tr, i)? => declare_dynamic_3d(tr, i, h.at, cube)?,
        HandleKind::Sampled3dOr2d { class, depth, cube } => {
            for (alt, dim) in [(false, if cube { ImageDim::CubeArray } else { ImageDim::D3 }), (true, ImageDim::D2)] {
                let img_ty = image_type(tr, dim, class, false);
                let ph = placeholder(tr, img_ty, false, h.at + alt as u32)?;
                let res = ImageRes { var: ph, img_ty, dim, class, storage: false, depth, mips: false };
                if alt {
                    tr.image_alts.insert(i, res);
                } else {
                    tr.images.insert(i, res);
                }
            }
        }
        HandleKind::Sampled { dim, depth: false, .. } if dynamic(tr, i)? => declare_dynamic(tr, i, h.at, dim, false, false)?,
        HandleKind::Sampled { dim, class, depth } => {
            let img_ty = image_type(tr, dim, class, false);
            let ph = placeholder(tr, img_ty, false, h.at)?;
            tr.images.insert(i, ImageRes { var: ph, img_ty, dim, class, storage: false, depth, mips: false });
        }
        HandleKind::Storage { dim, class } | HandleKind::StorageMips { dim, class } => {
            let mips = matches!(h.kind, HandleKind::StorageMips { .. });
            if mips {
                tr.b.extension("SPV_EXT_descriptor_indexing");
                tr.b.capability(Capability::ShaderNonUniform);
                tr.b.capability(Capability::StorageImageArrayNonUniformIndexing);
            }
            if dynamic(tr, i)? {
                declare_dynamic(tr, i, h.at, dim, true, mips)?;
            } else {
                let img_ty = image_type(tr, dim, class, true);
                let ph = placeholder(tr, img_ty, true, h.at)?;
                tr.images.insert(i, ImageRes { var: ph, img_ty, dim, class, storage: true, depth: false, mips });
            }
        }
        HandleKind::Table { dim, class } => {
            tr.b.extension("SPV_EXT_descriptor_indexing");
            tr.b.capability(Capability::ShaderNonUniform);
            tr.b.capability(Capability::SampledImageArrayNonUniformIndexing);
            let td = match dim {
                ImageDim::D2Msaa => ImageDim::D2,
                ImageDim::D2MsaaArray => ImageDim::D2Array,
                d => d,
            };
            let img_ty = image_type(tr, td, class, false);
            let ph = placeholder(tr, img_ty, false, h.at)?;
            tr.images.insert(i, ImageRes { var: ph, img_ty, dim, class, storage: false, depth: false, mips: false });
            let pc = tr.plan.resources[i].table.ok_or("image table without its load")?;
            tr.image_tables.insert(i, pc);
        }
        HandleKind::Sampler => {
            tr.sampler_res.insert(i);
        }
    }
    Ok(true)
}

/// Whether resource `i` is typed by its view's index (`Spec::dyn_classes`, `dynamic_images`).
fn dynamic(tr: &mut T, i: usize) -> R<bool> {
    Ok(i < 64 && heap(tr)?.dyn_mask >> i & 1 != 0)
}

/// An image of `Spec::dyn_classes`: its float, signed and unsigned variables on one handle
/// (`T::image_dyn`; `images` holds the float one).
fn declare_dynamic(tr: &mut T, i: usize, at: u32, dim: ImageDim, storage: bool, mips: bool) -> R<()> {
    let mut v = Vec::with_capacity(3);
    for class in [NumClass::Float, NumClass::Sint, NumClass::Uint] {
        let img_ty = image_type(tr, dim, class, storage);
        let ph = placeholder(tr, img_ty, storage, at)?;
        v.push(ImageRes { var: ph, img_ty, dim, class, storage, depth: false, mips });
    }
    tr.images.insert(i, v[0]);
    tr.image_dyn.insert(i, [v[0], v[1], v[2]]);
    Ok(())
}

/// A 3D-or-2D image of `Spec::dyn_classes`: its 3D (cube) and 2D variables of each class
/// (`T::image_dyn`, `T::image_dyn_alt`; `images` and `image_alts` hold the float ones). Both views
/// are of the image's own class, so the 3D view's index tells the class (`dyn_class`).
fn declare_dynamic_3d(tr: &mut T, i: usize, at: u32, cube: bool) -> R<()> {
    let (mut v, mut a) = (Vec::with_capacity(3), Vec::with_capacity(3));
    for class in [NumClass::Float, NumClass::Sint, NumClass::Uint] {
        for (alt, dim) in [(false, if cube { ImageDim::CubeArray } else { ImageDim::D3 }), (true, ImageDim::D2)] {
            let img_ty = image_type(tr, dim, class, false);
            let ph = placeholder(tr, img_ty, false, at + alt as u32)?;
            let res = ImageRes { var: ph, img_ty, dim, class, storage: false, depth: false, mips: false };
            if alt {
                a.push(res);
            } else {
                v.push(res);
            }
        }
    }
    tr.images.insert(i, v[0]);
    tr.image_alts.insert(i, a[0]);
    tr.image_dyn.insert(i, [v[0], v[1], v[2]]);
    tr.image_dyn_alt.insert(i, [a[0], a[1], a[2]]);
    Ok(())
}

/// `Spec::dyn_classes`: the class the view of a placeholder's handle has, from its index's part
/// of the heap (`class_part`): whether it is an integer view, and whether an unsigned one.
pub(crate) fn dyn_class(tr: &mut T, ph: Word, storage: bool) -> R<(Word, Word)> {
    let at = heap(tr)?.images.get(&ph).ok_or("image without its heap placeholder")?.1;
    let idx = tr.sgpr_data(at)?;
    let (bt, ks, ku) = (tr.t.bool_, tr.u(class_part(storage, NumClass::Sint).0), tr.u(class_part(storage, NumClass::Uint).0));
    let int = e(tr.b.u_greater_than_equal(bt, None, idx, ks))?;
    let uns = e(tr.b.u_greater_than_equal(bt, None, idx, ku))?;
    Ok((int, uns))
}

/// The image a resource's handle names: `entry` selects a table's entry
/// (per invocation), `mip` a storage image's level view (per invocation).
fn heap_image(tr: &mut T, ph: Word, img_ty: Word, entry: Option<Word>, mip: Option<Word>) -> R<Word> {
    let (arr, at) = *heap(tr)?.images.get(&ph).ok_or("image without its heap placeholder")?;
    let u = tr.t.u32;
    let idx = match entry {
        Some(k) => {
            let base = tr.u(at);
            let i = e(tr.b.i_add(u, None, base, k))?;
            let i = tr.sgpr_index(i)?;
            tr.sgpr_raw(i)?
        }
        None => tr.sgpr_data(at)?,
    };
    let non_uniform = entry.is_some() || mip.is_some();
    let idx = match mip {
        Some(l) => e(tr.b.i_add(u, None, idx, l))?,
        None => idx,
    };
    if non_uniform {
        tr.b.decorate(idx, Decoration::NonUniform, []);
    }
    let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
    let p = e(tr.b.access_chain(pt, None, arr, [idx]))?;
    if non_uniform {
        tr.b.decorate(p, Decoration::NonUniform, []);
    }
    let img = e(tr.b.load(img_ty, None, p, None, []))?;
    if non_uniform {
        tr.b.decorate(img, Decoration::NonUniform, []);
    }
    Ok(img)
}

/// `mem::image_with`'s image: the resource's view (a table's entry).
pub(crate) fn load_image(tr: &mut T, ph: Word, img_ty: Word, table_entry: Option<Word>) -> R<Word> {
    heap_image(tr, ph, img_ty, table_entry, None)
}

/// `mem::mip_view`: level `lod` (clamped to the views made) of a storage
/// image's per-level views.
pub(crate) fn mip_view(tr: &mut T, ph: Word, img_ty: Word, lod: Word) -> R<Word> {
    let u = tr.t.u32;
    let max = tr.u(super::MIP_VIEWS - 1);
    let l = tr.glsl2(u, GLOp::UMin, lod, max)?;
    heap_image(tr, ph, img_ty, None, Some(l))
}

/// `T::sampler_var` in native mode: a placeholder naming the handle's
/// plain or compare index.
pub(crate) fn sampler_placeholder(tr: &mut T, i: usize, compare: bool) -> R<Word> {
    let known = if compare { tr.compare_sampler_vars.get(&i) } else { tr.samplers.get(&i) };
    if let Some(&v) = known {
        return Ok(v);
    }
    if !tr.sampler_res.contains(&i) {
        return Err(format!("resource {i} is not a sampler"));
    }
    let h = heap(tr)?.handle(i)?;
    let ph = tr.b.id();
    heap(tr)?.sampler_handles.insert(ph, h.at + compare as u32);
    if compare {
        tr.compare_sampler_vars.insert(i, ph);
    } else {
        tr.samplers.insert(i, ph);
    }
    Ok(ph)
}

/// The placeholder of sampler resource `i` for an explicit-level sample (`explicit_lod`): its
/// handle's third dword when the program's other samples use it too (`Handle::unbiased`), else
/// its plain one.
pub(crate) fn sampler_placeholder_unbiased(tr: &mut T, i: usize) -> R<Word> {
    let h = heap(tr)?.handle(i)?;
    if h.dwords < 3 {
        return sampler_placeholder(tr, i, false);
    }
    if let Some(&v) = tr.unbiased_sampler_vars.get(&i) {
        return Ok(v);
    }
    let ph = tr.b.id();
    heap(tr)?.sampler_handles.insert(ph, h.at + 2);
    tr.unbiased_sampler_vars.insert(i, ph);
    Ok(ph)
}

/// The sampler a placeholder from [`sampler_placeholder`] names.
pub(crate) fn load_sampler(tr: &mut T, ph: Word) -> R<Word> {
    let at = *heap(tr)?.sampler_handles.get(&ph).ok_or("sampler without its heap placeholder")?;
    let arr = match heap(tr)?.samplers {
        Some(v) => v,
        None => {
            tr.b.extension("SPV_EXT_descriptor_indexing");
            tr.b.capability(Capability::RuntimeDescriptorArray);
            let st = tr.sampler_ty;
            let rta = tr.b.type_runtime_array(st);
            let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, rta);
            let v = tr.global_var(pt, StorageClass::UniformConstant);
            tr.b.decorate(v, Decoration::DescriptorSet, [rspirv::dr::Operand::LiteralBit32(HEAP_SET)]);
            tr.b.decorate(v, Decoration::Binding, [rspirv::dr::Operand::LiteralBit32(HEAP_SAMPLERS)]);
            heap(tr)?.samplers = Some(v);
            v
        }
    };
    let idx = tr.sgpr_data(at)?;
    let st = tr.sampler_ty;
    let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, st);
    let p = e(tr.b.access_chain(pt, None, arr, [idx]))?;
    e(tr.b.load(st, None, p, None, []))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Constant lane masks in bitwise ops of masks: literals, a mask a bitfield op left in VCC,
    /// and VCC once a compare has written it.
    #[test]
    fn mask_constants_found() {
        let words = [
            0x92EA_BF81, // 0x00 s_bfm_b64 vcc, 1, 63       (lane 63)
            0x88FE_6A81, // 0x04 s_or_b64 exec, 1, vcc      (lanes 0 and 63)
            0x7D84_0080, // 0x08 v_cmp_eq_u32 vcc, 0, v0    (vcc a mask)
            0x87EA_6A81, // 0x0c s_and_b64 vcc, 1, vcc      (lane 0 of the mask)
            0x87EA_6A80, // 0x10 s_and_b64 vcc, 0, vcc      (0: the same in every lane)
            0xBF81_0000, // 0x14 s_endpgm
        ];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(names, ["s_bfm_b64", "s_or_b64", "v_cmp_eq_u32", "s_and_b64", "s_and_b64", "s_endpgm"]);
        let m = mask_constants(&code, true);
        assert_eq!(m.get(&0x04), Some(&[Some((1, 0)), Some((0, 0x8000_0000))]));
        assert_eq!(m.get(&0x0c), Some(&[Some((1, 0)), None]));
        assert_eq!(m.len(), 2);
        // Wave32: 32-bit ops, and only with EXEC.
        assert!(mask_constants(&code, false).is_empty());
    }
}
