//! A proof, at record time, of the pixels a draw is certain to cover: the target rectangle the game's own draw rasterizes.
//!
//! The write ledger and `reads::Wrote` hold only what a recorded draw is proven to have overwritten. A draw overwrites a
//! rectangle of its target when every pixel of it is covered by the draw's primitives and no later stage can drop the pixel.
//! Shader proofs are cached per program and geometry is checked per candidate draw. Strict replay
//! can use saved vertex bytes. Rasterization and blending run on the Vulkan device.
//!
//! * [`prove_vertex`] (once per vertex program): a walk over the decoded program in address order, like `storeproof::prove`,
//!   that follows what each register holds as a node of a small expression DAG over the vertex id (VGPR 5 of the NGG vertex
//!   stage, `rdna/src/translate/mem.rs::stage_inputs`), inline constants and the user SGPRs (SGPR `user_base + n`, the NGG
//!   stage's user data starts after the eight system SGPRs: RDNA 2 ISA "SGPR Initialization"). The scalar prologue of the NGG stage
//!   (`s3` is the merged wave info, `NGG_WAVE_INFO`) is evaluated as constants: EXEC must be every lane when the position is
//!   exported (and for every vector write the position depends on), else `cover_vs_exec`. The output is the DAG of the four
//!   components of `exp pos0` (at most [`MAX_NODES`] nodes). A value of an op the walk has no rule for is unknown, and a position
//!   that depends on one is refused by name: `cover_vs_op:<name>`, `cover_vs_load` (a memory or scalar-memory load),
//!   `cover_vs_instance` (the instance id), `cover_vs_modifier` (omod, clamp, opsel), `cover_vs_branch` (a branch the walk
//!   cannot show is not taken, a call or a jump), `cover_vs_export` (a second or a partial position export).
//!   One class of memory loads is followed: a typed buffer fetch (`buffer_load_format_*`, `tbuffer_load_format_*`)
//!   by the vertex id (plus or minus a constant) through a V# the user data gives (see [`Fetch`]). [`FetchMem`] supplies saved
//!   bytes or current CPU-owned bytes of a live binding. Other index forms, scalar loads and the D16, TFE and LDS forms stay
//!   `cover_vs_load`; a data or number format the fetch does not define in the ISA text is `cover_vs_load_format:<format>`.
//! * [`prove_pixel`] (once per pixel program): every export runs on every live lane. EXEC can expand to whole quads and
//!   return to a saved mask. A compare may narrow EXEC only inside [`restored_skip`], where a forward `s_cbranch_execz`
//!   skips straight to the restore and neither path exports. Elsewhere a forward EXECZ skips nothing a live lane exports.
//!   `s_endpgm` ends the program. Vulkan leaves an output a shader invocation does not write undefined, so a skipped export is
//!   not an overwrite. `cover_ps_exec`, `cover_ps_branch`. The draw also needs DB_SHADER_CONTROL.KILL_ENABLE clear: without it
//!   a valid-mask export drops no colour (`translate/mod.rs`), with it the kill may drop pixels (`cover_ps_kill_enable`).
//! * [`must_rect`] (per draw): the rectangle of pixels every sample of which is inside the draw's primitives, by Vulkan's
//!   polygon rasterization (point sampling). "Fragments are produced for any fragment area groups of pixels for which any
//!   sample points lie inside of this polygon." A pixel whose whole area lies inside a triangle has every sample point inside
//!   it, and a convex region lies inside a triangle when its corners do. "If two polygons lie on either side of a common edge
//!   (with identical endpoints) on which a sample point lies, then exactly one of the polygons must result in a covered
//!   sample" (Vulkan, Rasterization, Basic Polygon Rasterization), so the two halves of a quad cover its diagonal.
//!
//! "Exact" is what lets a triangle's edge pass through the region's corner and what lets a quad's fractional edges be
//! rounded to whole pixels: every vertex has `w` 1.0, every operation's result is exactly representable in f32 (the f64 result
//! equals the f32 one) and the framebuffer coordinates are multiples of 1/16 below 2^20, so no division or snapping error
//! (`subPixelPrecisionBits` is at least 4) exists. Otherwise a triangle's edges must clear the region by 1 pixel and the rounding
//! error of the evaluation (tracked per node). The convex quad two such triangles make must clear the region the same way (`inexact_quad`: the
//! four turns of its outline sure and alike, every corner of the region inside every outline edge by the margin, or on an edge that is one exact line: `edge_need`); it is refused
//! (`cover_quad_inexact`) when the two triangles are not proved to share the endpoints of their diagonal. A refusal of a draw whose position is
//! fetched from memory writes the vertices it saw in one bounded line (`report_coords`).
//!
//! Cost: per program, one pass over its code; per replayed draw of at most six vertices, at most six evaluations of at most
//! 64 nodes and a few f64 operations, with no GPU work. Typed position fetches use [`Draw::mem`] (at most four per vertex).

use super::storeproof::{smem_width, vgprs_written};
use crate::gpu::native_pass::direct::part::EmitState;
use ash::vk;
use rdna::{Enc, Ext, Inst};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// A pixel rectangle: x0, y0, x1, y1 (the far edges are outside), as `reads::Rect`.
pub type Rect = (i64, i64, i64, i64);

mod covpairs;
pub use covpairs::Pixel;

/// The most nodes a position's DAG may have.
pub const MAX_NODES: usize = 64;
/// The most nodes the walk builds before it keeps only what the position uses.
const BUILD_LIMIT: usize = 512;

/// The outcome names (the replay summary counts each).
pub mod name {
    pub const PROVED: &str = "cover_proved";
    pub const VS_LOAD: &str = "cover_vs_load";
    /// The fetch's bytes lie where recorded device work wrote (finished or not): the live arena's CPU view of them is the device's, never read (ALIAS-07c).
    pub const VS_LOAD_DEVICE_WROTE: &str = "cover_vs_load_device_wrote";
    /// A draw's proved rectangle does not reach every texel of its target (ALIAS-09-tiled: an in-place decompress draw that covers part of its target).
    pub const PARTIAL: &str = "cover_partial";
    pub const VS_INSTANCE: &str = "cover_vs_instance";
    pub const VS_EXEC: &str = "cover_vs_exec";
    pub const VS_BRANCH: &str = "cover_vs_branch";
    pub const VS_EXPORT: &str = "cover_vs_export";
    pub const VS_NO_POS: &str = "cover_vs_no_pos";
    pub const VS_MODIFIER: &str = "cover_vs_modifier";
    pub const VS_NODES: &str = "cover_vs_nodes";
    pub const VS_INPUT: &str = "cover_vs_input";
    pub const VS_OPERAND: &str = "cover_vs_operand";
    pub const VS_VALUE: &str = "cover_vs_value";
    /// The prefix of a refused fetch format: `cover_vs_load_format:<format name>` (`fetch_format`).
    pub const VS_FORMAT: &str = "cover_vs_load_format:";
    pub const PS_EXEC: &str = "cover_ps_exec";
    pub const PS_BRANCH: &str = "cover_ps_branch";
    pub const PS_KILL: &str = "cover_ps_kill_enable";
    pub const DRAW_KIND: &str = "cover_draw_kind";
    pub const DEFERRED: &str = "cover_stage_deferred";
    pub const DEPTH_CLEAR: &str = "cover_depth_clear";
    pub const STATE: &str = "cover_state";
    pub const SAMPLE_EDGE: &str = "cover_sample_on_pixel_edge";
    pub const W: &str = "cover_w";
    pub const CLIP_Z: &str = "cover_clip_z";
    pub const CULL: &str = "cover_cull";
    pub const PRIMS: &str = "cover_prims";
    pub const SHAPE: &str = "cover_shape";
    pub const QUAD_INEXACT: &str = "cover_quad_inexact";
    pub const INEXACT: &str = "cover_inexact";
}

/// What a prepared stage carries of the cover proof (`StageIo::cover`).
#[derive(Clone, Debug, Default)]
pub enum StageCover {
    /// Not made: a stage known only by its analysis, or a test stage (`cover_stage_deferred`).
    #[default]
    Deferred,
    Vertex(Result<Arc<VsPos>, &'static str>),
    Pixel(Result<Pixel, &'static str>),
}

// ---------------------------------------------------------------------------------------------
// The position DAG
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl Cmp {
    fn test(self, o: std::cmp::Ordering) -> bool {
        use std::cmp::Ordering::*;
        match self {
            Cmp::Lt => o == Less,
            Cmp::Le => o != Greater,
            Cmp::Gt => o == Greater,
            Cmp::Ge => o != Less,
            Cmp::Eq => o == Equal,
            Cmp::Ne => o != Equal,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    CvtFU,
    CvtFI,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    BfeU,
    BfeI,
    Add,
    Sub,
    MulU24,
    MulLo,
    FAdd,
    FSub,
    FMul,
    Fma,
    FNeg,
    FAbs,
    CmpU(Cmp),
    CmpI(Cmp),
    CmpF(Cmp),
    /// `[mask, if clear, if set]`.
    Select,
}

fn is_int(op: Op) -> bool {
    matches!(op, Op::And | Op::Or | Op::Xor | Op::Shl | Op::Shr | Op::Sar | Op::BfeU | Op::BfeI | Op::Add | Op::Sub | Op::MulU24 | Op::MulLo | Op::CmpU(_) | Op::CmpI(_))
}

/// An unused operand of a node repeats the first, so every operand index names a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Node {
    Const(u32),
    Vid,
    /// User data word `n`.
    User(u8),
    Op(Op, [u16; 3]),
    /// A typed buffer fetch (its record of up to four values: [`Fetch`]).
    Fetch(Fetch),
    /// Component `k` of the record of the `Fetch` node `n`.
    Comp(u16, u8),
}

/// The most typed fetches a position's DAG may hold.
pub const MAX_FETCH: usize = 4;
/// `Fetch::format` of a MUBUF fetch: the format is the V#'s (RDNA 2 ISA 8.1.4, Table 31: BUFFER_LOAD_FORMAT_* takes it from the resource).
const FORMAT_FROM_V: u8 = 0xFF;

/// A typed buffer fetch of the position: `buffer_load_format_{x,xy,xyz,xyzw}` (MUBUF: the data format and the destination selects are
/// the V#'s) or `tbuffer_load_format_{x,xy,xyz,xyzw}` (MTBUF: the format is the instruction's, the destination selects are the
/// identity), with the index from VGPR `VADDR` (`IDXEN`), an optional constant VGPR offset (`OFFEN`), the SGPR offset and the
/// instruction's `OFFSET` (RDNA 2 ISA 8.1.3, Table 30). Every operand is a node of the DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fetch {
    /// The four words of the V#.
    rsrc: [u16; 4],
    /// The index: the vertex id plus or minus a constant.
    index: u16,
    /// The VGPR offset (a constant node; 0 without `OFFEN`) and the SGPR offset (a constant or a user data word).
    voff: u16,
    soff: u16,
    format: u8,
    /// The components the opcode loads (1 to 4).
    comps: u8,
    /// The instruction's 12-bit `OFFSET`.
    offset: u16,
}

/// The four components of a vertex program's `exp pos0` as a DAG of at most [`MAX_NODES`] nodes, each after its operands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VsPos {
    nodes: Vec<Node>,
    pos: [u16; 4],
}

/// A value of the DAG: its bits and, when it is a float the evaluation rounded, a bound of how far the card's result may be from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Val {
    pub bits: u32,
    pub err: f64,
}

fn int_op(op: Op, a: u32, b: u32, c: u32) -> Option<u32> {
    Some(match op {
        Op::And => a & b,
        Op::Or => a | b,
        Op::Xor => a ^ b,
        Op::Shl => a << (b & 31),
        Op::Shr => a >> (b & 31),
        Op::Sar => ((a as i32) >> (b & 31)) as u32,
        // RDNA 2 ISA, V_BFE_U32: (S0 >> S1[4:0]) & ((1 << S2[4:0]) - 1); V_BFE_I32 sign extends the field.
        Op::BfeU => {
            let w = c & 31;
            (a >> (b & 31)) & (((1u64 << w) - 1) as u32)
        }
        Op::BfeI => {
            let w = c & 31;
            if w == 0 {
                0
            } else {
                let v = (a >> (b & 31)) & (((1u64 << w) - 1) as u32);
                let s = 32 - w;
                (((v << s) as i32) >> s) as u32
            }
        }
        Op::Add => a.wrapping_add(b),
        Op::Sub => a.wrapping_sub(b),
        Op::MulU24 => ((u64::from(a & 0xFF_FFFF)) * u64::from(b & 0xFF_FFFF)) as u32,
        Op::MulLo => a.wrapping_mul(b),
        Op::CmpU(k) => u32::from(k.test(a.cmp(&b))),
        Op::CmpI(k) => u32::from(k.test((a as i32).cmp(&(b as i32)))),
        _ => return None,
    })
}

/// A float input: finite and not subnormal (a subnormal may be flushed by the card).
fn fl(v: Val) -> Result<f32, &'static str> {
    let f = f32::from_bits(v.bits);
    if !f.is_finite() || (f != 0.0 && f.abs() < f32::MIN_POSITIVE) {
        return Err(name::VS_VALUE);
    }
    Ok(f)
}

/// The rounding error allowed for a float result of magnitude `x` (generous: the card may fuse or reorder).
fn rnd(x: f64) -> f64 {
    x.abs() * 2f64.powi(-20)
}

/// `p + q` in f64 and whether it is exact (the error-free transformation TwoSum).
fn sum_exact(p: f64, q: f64) -> (f64, bool) {
    let s = p + q;
    let bb = s - p;
    let e = (p - (s - bb)) + (q - bb);
    (s, e == 0.0)
}

fn eval_op(op: Op, a: Val, b: Val, c: Val) -> Result<Val, &'static str> {
    let ok = |bits: u32, err: f64| Val { bits, err };
    if is_int(op) {
        if a.err != 0.0 || b.err != 0.0 || c.err != 0.0 {
            return Err(name::VS_VALUE);
        }
        return int_op(op, a.bits, b.bits, c.bits).map(|v| ok(v, 0.0)).ok_or(name::VS_VALUE);
    }
    match op {
        Op::Select => {
            if a.err != 0.0 {
                return Err(name::VS_VALUE);
            }
            Ok(if a.bits & 1 != 0 { c } else { b })
        }
        Op::CvtFU | Op::CvtFI => {
            if a.err != 0.0 {
                return Err(name::VS_VALUE);
            }
            let (r, x) = if op == Op::CvtFU { (a.bits as f32, f64::from(a.bits)) } else { (a.bits as i32 as f32, f64::from(a.bits as i32)) };
            let r = fin(r)?;
            Ok(ok(r.to_bits(), if f64::from(r) == x { 0.0 } else { rnd(f64::from(r)) }))
        }
        Op::FNeg => Ok(ok(a.bits ^ 0x8000_0000, a.err)),
        Op::FAbs => Ok(ok(a.bits & 0x7FFF_FFFF, a.err)),
        Op::FAdd | Op::FSub => {
            let (x, mut y) = (fl(a)?, fl(b)?);
            if op == Op::FSub {
                y = -y;
            }
            let r = fin(x + y)?;
            let (s, ex) = sum_exact(f64::from(x), f64::from(y));
            let exact = ex && s == f64::from(r) && a.err == 0.0 && b.err == 0.0;
            let err = if exact { 0.0 } else { a.err + b.err + rnd(f64::from(r)) + rnd(f64::from(x.abs() + y.abs())) };
            Ok(ok(r.to_bits(), err))
        }
        Op::FMul => {
            let (x, y) = (fl(a)?, fl(b)?);
            let r = fin(x * y)?;
            let p = f64::from(x) * f64::from(y);
            let exact = p == f64::from(r) && a.err == 0.0 && b.err == 0.0;
            let err = if exact { 0.0 } else { f64::from(x.abs()) * b.err + f64::from(y.abs()) * a.err + a.err * b.err + 2.0 * rnd(f64::from(r)) };
            Ok(ok(r.to_bits(), err))
        }
        Op::Fma => {
            let (x, y, z) = (fl(a)?, fl(b)?, fl(c)?);
            let r = fin(x.mul_add(y, z))?;
            let p = f64::from(x) * f64::from(y);
            let (s, ex) = sum_exact(p, f64::from(z));
            let exact = ex && s == f64::from(r) && a.err == 0.0 && b.err == 0.0 && c.err == 0.0;
            let err = if exact {
                0.0
            } else {
                f64::from(x.abs()) * b.err + f64::from(y.abs()) * a.err + a.err * b.err + c.err + 2.0 * rnd(p.abs() + f64::from(z.abs())) + rnd(f64::from(r))
            };
            Ok(ok(r.to_bits(), err))
        }
        Op::CmpF(k) => {
            if a.err != 0.0 || b.err != 0.0 {
                return Err(name::VS_VALUE);
            }
            let (x, y) = (fl(a)?, fl(b)?);
            let o = x.partial_cmp(&y).ok_or(name::VS_VALUE)?;
            Ok(ok(u32::from(k.test(o)), 0.0))
        }
        _ => Err(name::VS_VALUE),
    }
}

/// A float result: finite and not subnormal (zero is fine).
fn fin(r: f32) -> Result<f32, &'static str> {
    if !r.is_finite() || (r != 0.0 && r.abs() < f32::MIN_POSITIVE) {
        Err(name::VS_VALUE)
    } else {
        Ok(r)
    }
}

impl VsPos {
    /// The four components of vertex `vid`'s position for the draw's user data. Pure; at most [`MAX_NODES`] operations. A fetch of
    /// memory is refused (`cover_vs_load`): see [`VsPos::eval_with`].
    pub fn eval(&self, vid: u32, user: &[u32]) -> Result<[Val; 4], &'static str> {
        self.eval_with(vid, user, None)
    }

    /// [`VsPos::eval`] with the memory a typed fetch reads (`mem`; None: a fetch is `cover_vs_load`). A fetch is read once for its
    /// four components.
    pub fn eval_with(&self, vid: u32, user: &[u32], mem: Option<&dyn FetchMem>) -> Result<[Val; 4], &'static str> {
        let mut vals = [Val { bits: 0, err: 0.0 }; MAX_NODES];
        // The records of the fetches met so far; a fetch node's value is the number of its record.
        let mut recs = [[Val { bits: 0, err: 0.0 }; 4]; MAX_FETCH];
        let mut made = 0usize;
        for (k, n) in self.nodes.iter().enumerate() {
            vals[k] = match *n {
                Node::Const(c) => Val { bits: c, err: 0.0 },
                Node::Vid => Val { bits: vid, err: 0.0 },
                Node::User(n) => Val { bits: *user.get(usize::from(n)).ok_or(name::VS_INPUT)?, err: 0.0 },
                Node::Op(op, [a, b, c]) => eval_op(op, vals[usize::from(a)], vals[usize::from(b)], vals[usize::from(c)])?,
                Node::Fetch(f) => {
                    if made >= MAX_FETCH {
                        return Err(name::VS_NODES);
                    }
                    recs[made] = fetch_eval(&f, &vals, mem)?;
                    made += 1;
                    Val { bits: (made - 1) as u32, err: 0.0 }
                }
                Node::Comp(n, c) => recs[vals[usize::from(n)].bits as usize][usize::from(c) & 3],
            };
        }
        Ok(self.pos.map(|p| vals[usize::from(p)]))
    }

    /// Keeps the nodes the position reaches, in order; refuses a DAG over [`MAX_NODES`].
    fn compact(nodes: &[Node], pos: [u16; 4]) -> Result<VsPos, &'static str> {
        let mut keep = vec![false; nodes.len()];
        let mut stack: Vec<u16> = pos.to_vec();
        while let Some(n) = stack.pop() {
            if std::mem::replace(&mut keep[usize::from(n)], true) {
                continue;
            }
            match nodes[usize::from(n)] {
                Node::Op(_, args) => stack.extend_from_slice(&args),
                Node::Fetch(f) => {
                    stack.extend_from_slice(&f.rsrc);
                    stack.extend_from_slice(&[f.index, f.voff, f.soff]);
                }
                Node::Comp(f, _) => stack.push(f),
                Node::Const(_) | Node::Vid | Node::User(_) => {}
            }
        }
        let mut new_at = vec![0u16; nodes.len()];
        let mut out: Vec<Node> = Vec::new();
        for (k, n) in nodes.iter().enumerate() {
            if !keep[k] {
                continue;
            }
            new_at[k] = out.len() as u16;
            let at = |x: u16| new_at[usize::from(x)];
            out.push(match *n {
                Node::Op(op, [a, b, c]) => Node::Op(op, [at(a), at(b), at(c)]),
                Node::Fetch(f) => Node::Fetch(Fetch { rsrc: f.rsrc.map(at), index: at(f.index), voff: at(f.voff), soff: at(f.soff), ..f }),
                Node::Comp(f, c) => Node::Comp(at(f), c),
                other => other,
            });
        }
        let fetches = out.iter().filter(|n| matches!(n, Node::Fetch(_))).count();
        if out.len() > MAX_NODES || fetches > MAX_FETCH {
            return Err(name::VS_NODES);
        }
        Ok(VsPos { nodes: out, pos: pos.map(|p| new_at[usize::from(p)]) })
    }
}

// ---------------------------------------------------------------------------------------------
// The typed buffer fetch
// ---------------------------------------------------------------------------------------------

/// The memory a typed fetch reads. The implementation must establish that these are the bytes used by the same draw.
/// [`SaveBytes`] rejects bytes that may have been written by the device or a skipped command.
pub trait FetchMem {
    /// `out.len()` bytes at guest address `addr`, or the refusal (`cover_vs_load`: the save does not hold them as the game had them).
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), &'static str>;
}

/// The save's bytes for a fetch: the arena's CPU view of a range that is none of: a save hole (the save does not prove the bytes), written
/// by recorded device work (`Arena::gpu_written`: the CPU view does not hold what the device holds), possibly written by a skipped
/// command (`unrun`), or newer in an image whose guest memory meets it (`image_newer`).
pub struct SaveBytes<'a> {
    pub arena: &'a dyn super::issue::seam::Arena,
    /// Whether a skipped command may have written the range (`UnrunBook::covers`: an unknown writer counts).
    pub unrun: &'a dyn Fn(super::compute::GuestRange) -> bool,
    /// Whether an image holds newer bytes of the range than the arena (`ImageStore::guest_sync_owed`).
    pub image_newer: &'a dyn Fn(super::compute::GuestRange) -> bool,
}

impl FetchMem for SaveBytes<'_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), &'static str> {
        let r = super::compute::GuestRange { base: addr, len: out.len() as u64 };
        if self.arena.save_hole(r).is_some() || self.arena.gpu_written(r) {
            return Err(name::VS_LOAD);
        }
        // ALIAS-07c (live): a range recorded device work wrote that is finished still reads as the device's bytes on the CPU (Vulkan "Host Access",
        // HOST_COHERENT); a PC engine reads on the CPU only vertex data its CPU owns. Strict: `device_wrote` is `gpu_written`, already refused above.
        if self.arena.device_wrote(r) {
            return Err(name::VS_LOAD_DEVICE_WROTE);
        }
        // The overwrite evaluator supplies the ordered writer check. Reach it
        // only when the saved bytes have survived both preceding gates.
        if (self.unrun)(r) || (self.image_newer)(r) {
            return Err(name::VS_LOAD);
        }
        self.arena.read(r, out).map_err(|_| name::VS_LOAD)
    }
}

/// `cover_vs_load_format:<name>`.
fn format_refusal(what: &str) -> &'static str {
    intern(&format!("{}{what}", name::VS_FORMAT))
}

/// The gfx10 format `id` as a fetch decodes it, or `cover_vs_load_format:<name>`. A format is followed when every component is a whole
/// number of bytes of 8, 16 or 32 bits and its number format is one RDNA 2 ISA 8.1.3 ("Read Data Format") gives a register value for:
/// "Float or normalized data is returned as floats; integer formats are returned as integers (signed or unsigned, same type as the
/// memory storage format)": FLOAT (16 or 32 bits), UNORM and SNORM (8 or 16), UINT and SINT (8, 16 or 32). The ISA text does not say
/// what a scaled (USCALED, SSCALED) or an sRGB format returns, and a component of another width (the packed formats) has no layout in
/// it: those are refused by name, with the block-compressed and special formats.
fn fetch_format(id: u16) -> Result<rdna::format::Format, &'static str> {
    use rdna::format::Num;
    let Some(f) = rdna::format::gfx10(id) else { return Err(format_refusal(&format!("id{id}"))) };
    let n = f.components();
    let ok = !f.block
        && n > 0
        && f.bits[..n].iter().all(|&w| match f.num {
            Num::Unorm | Num::Snorm => w == 8 || w == 16,
            Num::Uint | Num::Sint => matches!(w, 8 | 16 | 32),
            Num::Float => w == 16 || w == 32,
            _ => false,
        })
        && f.bits[n..].iter().all(|&w| w == 0);
    if ok { Ok(f) } else { Err(format_refusal(f.name)) }
}

/// The 32-bit float of an IEEE 754 half (binary16: sign, 5 bit exponent biased by 15, 10 bit fraction), exact. A subnormal half, an
/// infinity and a NaN are not followed (`cover_vs_value`): the ISA text does not say whether the fetch flushes a subnormal.
fn half(h: u32) -> Result<u32, &'static str> {
    let (sign, exp, frac) = ((h >> 15) & 1, (h >> 10) & 0x1F, h & 0x3FF);
    match (exp, frac) {
        (0, 0) => Ok(sign << 31),
        (0, _) | (0x1F, _) => Err(name::VS_VALUE),
        _ => Ok(sign << 31 | (exp + 112) << 23 | frac << 13),
    }
}

/// Component `k` of the record `raw` of format `f` (x at the lowest address, little endian). UNORM: `c / (2^b - 1)`; SNORM:
/// `max(c / (2^(b-1) - 1), -1)` (Vulkan, Conversion from Normalized Fixed-Point to Floating-Point: "f = c / (2^b - 1)" and "f = max(c /
/// (2^(b-1) - 1), -1.0)"). The quotient is exact only at 0 and the extremes; any other value carries the module's rounding bound.
fn component(f: &rdna::format::Format, raw: &[u8], k: usize) -> Result<Val, &'static str> {
    use rdna::format::Num;
    let w = u32::from(f.bits[k]);
    let at: usize = f.bits[..k].iter().map(|&b| usize::from(b) / 8).sum();
    let c = (0..w as usize / 8).fold(0u32, |a, j| a | u32::from(raw[at + j]) << (8 * j));
    let signed = if w == 32 { c as i32 } else { ((c << (32 - w)) as i32) >> (32 - w) };
    let exact = |bits: u32| Val { bits, err: 0.0 };
    match f.num {
        Num::Uint => Ok(exact(c)),
        Num::Sint => Ok(exact(signed as u32)),
        Num::Float if w == 32 => Ok(exact(c)),
        Num::Float => half(c).map(exact),
        Num::Unorm => {
            let m = (1u64 << w) - 1;
            let r = (f64::from(c) / m as f64) as f32;
            Ok(Val { bits: r.to_bits(), err: if u64::from(c) == 0 || u64::from(c) == m { 0.0 } else { rnd(f64::from(r)) } })
        }
        Num::Snorm => {
            let m = (1i64 << (w - 1)) - 1;
            let q = (f64::from(signed) / m as f64).max(-1.0);
            let r = q as f32;
            Ok(Val { bits: r.to_bits(), err: if signed == 0 || i64::from(signed).abs() >= m { 0.0 } else { rnd(f64::from(r)) } })
        }
        _ => Err(format_refusal(f.name)),
    }
}

/// One typed fetch for one vertex: the four values the destination VGPRs hold.
///
/// The V# is the four words (RDNA 2 ISA 8.1.8, Table 37) of the user data; one that adds the thread id (`ADD_TID_ENABLE`) and one whose TYPE or
/// reserved bits are set are `cover_vs_load`; a swizzled one (`SWIZZLE_ENABLE`) is followed by its own address (below). The address is the linear one (8.1.5, "Address
/// Calculation for a Linear Buffer"): base + stride * index + the VGPR offset + the instruction's OFFSET + the SGPR offset. The access is
/// proved in range under every reading of the range checks (Table 35 and 33): the V# has records, the index is below `NUM_RECORDS` and
/// the record's offset and the bytes moved fit the stride when there is one, and the whole access ends inside the descriptor's extent
/// (`Vsharp::extent`); an access that is out of range under any reading returns zeros on the card and is `cover_vs_load` here. The bytes
/// moved are the format's element (the dwords the opcode loads are the destination registers, not memory), rounded up to dwords, which
/// is the largest "payload" Table 35 can mean. The address must be dword aligned ("Formatted ops such
/// as BUFFER_LOAD_FORMAT_* must always be aligned to element_size", the element being 4 bytes).
///
/// MTBUF: the destination selects are the identity (Table 31: "X000, XY00, XYZ0, or XYZW" by the format's components), so a component the
/// format does not have is 0. MUBUF: the V#'s `DST_SEL` per loaded component (Table 37: 0 is 0, 1 is 1, 4 to 7 are R, G, B, A); another
/// select, or a channel the format does not have, is `cover_vs_load`.
fn fetch_eval(f: &Fetch, vals: &[Val], mem: Option<&dyn FetchMem>) -> Result<[Val; 4], &'static str> {
    let mem = mem.ok_or(name::VS_LOAD)?;
    let word = |n: u16| {
        let v = vals[usize::from(n)];
        if v.err == 0.0 { Ok(v.bits) } else { Err(name::VS_VALUE) }
    };
    let v = crate::gpu::desc::Vsharp::decode(&[word(f.rsrc[0])?, word(f.rsrc[1])?, word(f.rsrc[2])?, word(f.rsrc[3])?]);
    // (ADD_TID adds the lane's thread id to the index (8.1.5): a vertex of this walk has no lane the hardware gave it, so that fetch is not followed.)
    if v.unmapped_field().is_some() || v.add_tid {
        return Err(name::VS_LOAD);
    }
    if v.num_records == 0 {
        return Err(name::VS_LOAD);
    }
    let id = if f.format == FORMAT_FROM_V { u16::from(v.format) } else { u16::from(f.format) };
    let fmt = fetch_format(id)?;
    let (index, stride) = (u64::from(word(f.index)?), u64::from(v.stride));
    let offset = u64::from(word(f.voff)?) + u64::from(f.offset);
    let bytes = u64::from(fmt.bytes());
    let payload = bytes.div_ceil(4) * 4;
    let soff = u64::from(word(f.soff)?);
    let mut raw = [0u8; 16];
    if v.swizzle_en() {
        // SWIZZLE_ENABLE (covdesc2v2, COVDESC-0034, ISA 8.1.5 "Swizzled Buffer Addressing", the formula `fmtbuf::swz_byte_offset`): dword `j` of the
        // element is at `base + sgpr_offset + swz(index, offset + 4 j)`; proved in range under every reading of Table 35: the V# has records, the
        // index is below NumRecords and `offset + payload` fits the stride (a stride of 0 is `cover_vs_load`: the readings differ), the offset
        // is dword aligned ("Swizzled addressing also requires Dword-aligned accesses") and so is the address.
        let is = 8u64 << ((v.raw[3] >> 21) & 3);
        if stride == 0 || index >= u64::from(v.num_records) || offset + payload > stride || offset % 4 != 0 || (v.base + soff) % 4 != 0 {
            return Err(name::VS_LOAD);
        }
        for j in 0..payload / 4 {
            let at = v.base + soff + super::fmtbuf::swz_byte_offset(index, offset + 4 * j, stride, is, true);
            mem.read(at, &mut raw[4 * j as usize..4 * j as usize + 4])?;
        }
    } else {
        let end = index * stride + offset + soff + payload;
        if (stride != 0 && (index >= u64::from(v.num_records) || offset + payload > stride)) || end > v.extent() {
            return Err(name::VS_LOAD);
        }
        let addr = v.base + index * stride + offset + soff;
        if addr % 4 != 0 {
            return Err(name::VS_LOAD);
        }
        mem.read(addr, &mut raw[..bytes as usize])?;
    }
    let n = fmt.components();
    let have = |k: usize| component(&fmt, &raw, k);
    let zero = Val { bits: 0, err: 0.0 };
    let mut out = [zero; 4];
    for k in 0..usize::from(f.comps) {
        out[k] = if f.format != FORMAT_FROM_V {
            if k < n { have(k)? } else { zero }
        } else {
            match (v.dst_sel >> (3 * k)) & 7 {
                0 => zero,
                1 => Val { bits: if fmt.num.is_float() { 0x3F80_0000 } else { 1 }, err: 0.0 },
                s @ 4..=7 if usize::from(s) - 4 < n => have(usize::from(s) - 4)?,
                _ => return Err(name::VS_LOAD),
            }
        };
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// The vertex program walk
// ---------------------------------------------------------------------------------------------

/// What a register holds in the walk.
#[derive(Clone, Copy, Debug)]
enum V {
    /// A value: the node.
    K(u16),
    /// A lane mask of a compare (this lane's bit is the node's 0 or 1): only a select reads it.
    M(u16),
    /// Not known, with the refusal it makes of a position that depends on it.
    U(&'static str),
}

fn num(v: V) -> Result<u16, &'static str> {
    match v {
        V::K(n) => Ok(n),
        V::M(_) => Err(name::VS_OPERAND),
        V::U(r) => Err(r),
    }
}

struct Builder {
    nodes: Vec<Node>,
    /// SGPRs 0..105, VCC (106, 107), M0 (124) and EXEC (126, 127).
    sgpr: [V; 128],
    vgpr: [V; 256],
}

fn intern(name: &str) -> &'static str {
    super::savedstore::intern(name)
}

/// The refusal an op the walk has no rule for gives a position that depends on it.
fn op_refusal(name: &str) -> &'static str {
    intern(&format!("cover_vs_op:{}", if name.is_empty() { "?" } else { name }))
}

/// A VOP3 with no modifier at all (integer ops).
fn plain(i: &Inst) -> bool {
    i.ext == Ext::None && (i.enc != Enc::Vop3 || (i.vop3_abs() == 0 && i.vop3_neg() == 0 && !i.vop3_clamp() && i.vop3_omod() == 0 && i.vop3_opsel() == 0))
}

/// A VOP3 whose only modifiers are the operand negate and absolute value (float ops).
fn float_mods(i: &Inst) -> bool {
    i.ext == Ext::None && (i.enc != Enc::Vop3 || (!i.vop3_clamp() && i.vop3_omod() == 0 && i.vop3_opsel() == 0))
}

fn cmp_of(name: &str) -> Option<Op> {
    let rest = name.strip_prefix("v_cmp_")?;
    let (k, t) = rest.split_once('_')?;
    let k = match k {
        "lt" => Cmp::Lt,
        "le" => Cmp::Le,
        "gt" => Cmp::Gt,
        "ge" => Cmp::Ge,
        "eq" => Cmp::Eq,
        // (The opcode tables name the integer not-equal `lg`, and the float ordered not-equal `lg`: less or greater.)
        "ne" | "lg" => Cmp::Ne,
        _ => return None,
    };
    Some(match t {
        "u32" => Op::CmpU(k),
        "i32" => Op::CmpI(k),
        "f32" => Op::CmpF(k),
        _ => return None,
    })
}

impl Builder {
    fn new(user_sgprs: u16, user_base: u16) -> Builder {
        let mut b = Builder { nodes: vec![Node::Vid], sgpr: [V::U(name::VS_INPUT); 128], vgpr: [V::U(name::VS_INPUT); 256] };
        // The NGG stage starts with the vertex id in VGPR 5 and the instance id in VGPR 8 (`mem::stage_inputs`).
        b.vgpr[5] = V::K(0);
        b.vgpr[8] = V::U(name::VS_INSTANCE);
        let wave_info = b.k(rdna::translate::NGG_WAVE_INFO);
        b.sgpr[3] = wave_info;
        b.sgpr[126] = V::U(name::VS_EXEC);
        b.sgpr[127] = V::U(name::VS_EXEC);
        for n in 0..user_sgprs.min(32) {
            let at = usize::from(user_base) + usize::from(n);
            if at < 106 {
                b.nodes.push(Node::User(n as u8));
                b.sgpr[at] = V::K((b.nodes.len() - 1) as u16);
            }
        }
        b
    }

    fn konst(&mut self, c: u32) -> Result<u16, &'static str> {
        if let Some(p) = self.nodes.iter().position(|n| *n == Node::Const(c)) {
            return Ok(p as u16);
        }
        if self.nodes.len() >= BUILD_LIMIT {
            return Err(name::VS_NODES);
        }
        self.nodes.push(Node::Const(c));
        Ok((self.nodes.len() - 1) as u16)
    }

    fn k(&mut self, c: u32) -> V {
        match self.konst(c) {
            Ok(n) => V::K(n),
            Err(r) => V::U(r),
        }
    }

    /// The node of `op` over operands (folded when every operand is a constant and the op is an integer one; a select of a
    /// constant mask is its operand).
    fn mk(&mut self, op: Op, a: u16, b: u16, c: u16) -> Result<u16, &'static str> {
        if op == Op::Select {
            if let Node::Const(m) = self.nodes[usize::from(a)] {
                return Ok(if m & 1 != 0 { c } else { b });
            }
        }
        if is_int(op) {
            if let (Node::Const(x), Node::Const(y), Node::Const(z)) = (self.nodes[usize::from(a)], self.nodes[usize::from(b)], self.nodes[usize::from(c)]) {
                if let Some(v) = int_op(op, x, y, z) {
                    return self.konst(v);
                }
            }
        }
        if self.nodes.len() >= BUILD_LIMIT {
            return Err(name::VS_NODES);
        }
        self.nodes.push(Node::Op(op, [a, b, c]));
        Ok((self.nodes.len() - 1) as u16)
    }

    fn bin(&mut self, op: Op, a: V, b: V) -> Result<V, &'static str> {
        let (a, b) = (num(a)?, num(b)?);
        Ok(V::K(self.mk(op, a, b, a)?))
    }

    fn tri(&mut self, op: Op, a: V, b: V, c: V) -> Result<V, &'static str> {
        let (a, b, c) = (num(a)?, num(b)?, num(c)?);
        Ok(V::K(self.mk(op, a, b, c)?))
    }

    fn un(&mut self, op: Op, a: V) -> Result<V, &'static str> {
        let a = num(a)?;
        Ok(V::K(self.mk(op, a, a, a)?))
    }

    /// A source operand of an instruction.
    fn rd(&mut self, i: &Inst, code: u16) -> V {
        match code {
            0..=107 | 124 | 126 | 127 => self.sgpr[usize::from(code)],
            128..=192 => self.k(u32::from(code) - 128),
            193..=208 => self.k((-(i32::from(code) - 192)) as u32),
            // The inline float constants 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0 and 1/(2 pi) (RDNA 2 ISA, source operand table).
            240..=247 => self.k([0x3F00_0000, 0xBF00_0000, 0x3F80_0000, 0xBF80_0000, 0x4000_0000, 0xC000_0000, 0x4080_0000, 0xC080_0000][usize::from(code) - 240]),
            248 => self.k(0x3E22_F983),
            255 => match i.lit {
                Some(l) => self.k(l),
                None => V::U(name::VS_OPERAND),
            },
            256..=511 => self.vgpr[usize::from(code) - 256],
            _ => V::U(name::VS_INPUT),
        }
    }

    /// A float source operand: an inline integer constant is a denormal there, which is not followed. A VOP3's absolute value and
    /// negate apply, in that order.
    fn fsrc(&mut self, i: &Inst, k: u32, code: u16) -> Result<V, &'static str> {
        if (129..=208).contains(&code) {
            return Err(name::VS_OPERAND);
        }
        let mut n = num(self.rd(i, code))?;
        if i.enc == Enc::Vop3 {
            if (i.vop3_abs() >> k) & 1 != 0 {
                n = self.mk(Op::FAbs, n, n, n)?;
            }
            if (i.vop3_neg() >> k) & 1 != 0 {
                n = self.mk(Op::FNeg, n, n, n)?;
            }
        }
        Ok(V::K(n))
    }

    /// A 64-bit scalar source: a register pair, an inline constant (sign extended) or a literal (zero extended).
    fn rd64(&mut self, i: &Inst, code: u16) -> (V, V) {
        match code {
            0..=105 | 106 | 126 if code % 2 == 0 => (self.sgpr[usize::from(code)], self.sgpr[usize::from(code) + 1]),
            128..=192 => (self.k(u32::from(code) - 128), self.k(0)),
            193..=208 => (self.k((-(i32::from(code) - 192)) as u32), self.k(u32::MAX)),
            255 => match i.lit {
                Some(l) => (self.k(l), self.k(0)),
                None => (V::U(name::VS_OPERAND), V::U(name::VS_OPERAND)),
            },
            _ => (V::U(name::VS_OPERAND), V::U(name::VS_OPERAND)),
        }
    }

    fn set_s(&mut self, d: u16, v: V) {
        if d < 128 && d != 125 {
            self.sgpr[usize::from(d)] = v;
        }
    }

    fn const_of(&self, v: V) -> Option<u32> {
        match v {
            V::K(n) => match self.nodes[usize::from(n)] {
                Node::Const(c) => Some(c),
                _ => None,
            },
            _ => None,
        }
    }

    /// EXEC as a 64-bit constant, when the walk holds both halves as constants.
    fn exec_value(&self) -> Option<u64> {
        Some(u64::from(self.const_of(self.sgpr[126])?) | u64::from(self.const_of(self.sgpr[127])?) << 32)
    }

    /// The walk's EXEC is every lane: a vector write reaches the lane of every vertex.
    fn all_lanes(&self) -> bool {
        self.exec_value() == Some(u64::MAX)
    }

    fn two(&mut self, d: u16, lo: V, hi: V) {
        self.set_s(d, lo);
        self.set_s(d + 1, hi);
    }

    /// The scalar ops the walk follows. True when `i` is one of them (its destination is set).
    fn scalar(&mut self, i: &Inst, name: &str) -> bool {
        let d = i.sdst();
        let (s0, s1) = (i.ssrc0(), i.ssrc1());
        match (i.enc, name) {
            (Enc::Sop1, "s_mov_b32") => {
                let a = self.rd(i, s0);
                self.set_s(d, a);
            }
            (Enc::Sop1, "s_mov_b64") => {
                let (lo, hi) = self.rd64(i, s0);
                self.two(d, lo, hi);
            }
            (Enc::Sop1, "s_not_b32") => {
                let a = self.rd(i, s0);
                let m = self.k(u32::MAX);
                let r = self.bin(Op::Xor, a, m).unwrap_or_else(V::U);
                self.set_s(d, r);
            }
            (Enc::Sopk, "s_movk_i32") => {
                let v = self.k(i32::from(i.simm16() as i16) as u32);
                self.set_s(d, v);
            }
            (Enc::Sop2, "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" | "s_mul_i32") => {
                let op = match name {
                    "s_and_b32" => Op::And,
                    "s_or_b32" => Op::Or,
                    "s_xor_b32" => Op::Xor,
                    "s_lshl_b32" => Op::Shl,
                    "s_lshr_b32" => Op::Shr,
                    "s_ashr_i32" => Op::Sar,
                    "s_add_u32" | "s_add_i32" => Op::Add,
                    "s_sub_u32" | "s_sub_i32" => Op::Sub,
                    _ => Op::MulLo,
                };
                let (a, b) = (self.rd(i, s0), self.rd(i, s1));
                let r = self.bin(op, a, b).unwrap_or_else(V::U);
                self.set_s(d, r);
            }
            // RDNA 2 ISA, S_BFE_U32: S1[4:0] is the offset and S1[22:16] the width (a width of 32 or more is the rest of the word).
            (Enc::Sop2, "s_bfe_u32") => {
                let (a, f) = (self.rd(i, s0), self.rd(i, s1));
                let r = match self.const_of(f) {
                    Some(f) => {
                        let (off, w) = (f & 31, (f >> 16) & 0x7F);
                        let (ko, kw) = (self.k(off), self.k(w));
                        if w >= 32 { self.bin(Op::Shr, a, ko) } else { self.tri(Op::BfeU, a, ko, kw) }
                    }
                    None => Err(op_refusal(name)),
                };
                self.set_s(d, r.unwrap_or_else(V::U));
            }
            (Enc::Sop2, "s_and_b64" | "s_or_b64" | "s_xor_b64") => {
                let op = match name {
                    "s_and_b64" => Op::And,
                    "s_or_b64" => Op::Or,
                    _ => Op::Xor,
                };
                let (alo, ahi) = self.rd64(i, s0);
                let (blo, bhi) = self.rd64(i, s1);
                let lo = self.bin(op, alo, blo).unwrap_or_else(V::U);
                let hi = self.bin(op, ahi, bhi).unwrap_or_else(V::U);
                self.two(d, lo, hi);
            }
            // The 64-bit shifts of constants (the NGG prologue: `s_lshr_b64 exec, -1, <64 - threads>`).
            (Enc::Sop2, "s_lshr_b64" | "s_lshl_b64") => {
                let (lo, hi) = self.rd64(i, s0);
                let amount = self.rd(i, s1);
                let (lo, hi, amount) = (self.const_of(lo), self.const_of(hi), self.const_of(amount));
                match (lo, hi, amount) {
                    (Some(lo), Some(hi), Some(amount)) => {
                        let x = u64::from(lo) | u64::from(hi) << 32;
                        let r = if name == "s_lshr_b64" { x >> (amount & 63) } else { x << (amount & 63) };
                        let (rl, rh) = (self.k(r as u32), self.k((r >> 32) as u32));
                        self.two(d, rl, rh);
                    }
                    _ => {
                        let u = V::U(op_refusal(name));
                        self.two(d, u, u);
                    }
                }
            }
            _ => return false,
        }
        true
    }

    /// The vector ops that make a VGPR value: None when the walk has no rule for `i`, Some(Err) when it has one and an input is
    /// unknown.
    fn vector(&mut self, i: &Inst, name: &str) -> Option<Result<V, &'static str>> {
        use Op::*;
        if !matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) {
            return None;
        }
        let (s0, s1, s2) = (i.src(0), i.src(1), i.src(2));
        let int2 = |op: Op| Some((op, false));
        let bin_rule: Option<(Op, bool)> = match name {
            "v_and_b32" => int2(And),
            "v_or_b32" => int2(Or),
            "v_xor_b32" => int2(Xor),
            "v_add_u32" | "v_add_nc_u32" => int2(Add),
            "v_mul_u32_u24" => int2(MulU24),
            "v_mul_lo_u32" => int2(MulLo),
            "v_sub_u32" | "v_sub_nc_u32" => int2(Sub),
            // The reversed forms: the second operand is the left one.
            "v_subrev_u32" | "v_subrev_nc_u32" => Some((Sub, true)),
            "v_lshlrev_b32" => Some((Shl, true)),
            "v_lshrrev_b32" => Some((Shr, true)),
            "v_ashrrev_i32" => Some((Sar, true)),
            _ => None,
        };
        if let Some((op, rev)) = bin_rule {
            if !plain(i) {
                return Some(Err(name::VS_MODIFIER));
            }
            let (a, b) = (self.rd(i, s0), self.rd(i, s1));
            return Some(if rev { self.bin(op, b, a) } else { self.bin(op, a, b) });
        }
        let chain: Option<(Op, Op)> = match name {
            "v_add3_u32" => Some((Add, Add)),
            "v_lshl_add_u32" => Some((Shl, Add)),
            "v_add_lshl_u32" => Some((Add, Shl)),
            "v_mad_u32_u24" => Some((MulU24, Add)),
            "v_lshl_or_b32" => Some((Shl, Or)),
            "v_and_or_b32" => Some((And, Or)),
            _ => None,
        };
        if let Some((first, second)) = chain {
            if !plain(i) {
                return Some(Err(name::VS_MODIFIER));
            }
            let (a, b, c) = (self.rd(i, s0), self.rd(i, s1), self.rd(i, s2));
            let r = self.bin(first, a, b).and_then(|r| self.bin(second, r, c));
            return Some(r);
        }
        match name {
            "v_mov_b32" => {
                if !plain(i) {
                    return Some(Err(name::VS_MODIFIER));
                }
                let a = self.rd(i, s0);
                Some(num(a).map(V::K))
            }
            "v_bfe_u32" | "v_bfe_i32" if i.enc == Enc::Vop3 => {
                if !plain(i) {
                    return Some(Err(name::VS_MODIFIER));
                }
                let (a, b, c) = (self.rd(i, s0), self.rd(i, s1), self.rd(i, s2));
                Some(self.tri(if name == "v_bfe_u32" { BfeU } else { BfeI }, a, b, c))
            }
            "v_cvt_f32_u32" | "v_cvt_f32_i32" => {
                if !plain(i) {
                    return Some(Err(name::VS_MODIFIER));
                }
                let a = self.rd(i, s0);
                Some(self.un(if name == "v_cvt_f32_u32" { CvtFU } else { CvtFI }, a))
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" => {
                if !float_mods(i) {
                    return Some(Err(name::VS_MODIFIER));
                }
                let r = (|| {
                    let (a, b) = (self.fsrc(i, 0, s0)?, self.fsrc(i, 1, s1)?);
                    match name {
                        "v_add_f32" => self.bin(FAdd, a, b),
                        "v_sub_f32" => self.bin(FSub, a, b),
                        "v_subrev_f32" => self.bin(FSub, b, a),
                        _ => self.bin(FMul, a, b),
                    }
                })();
                Some(r)
            }
            "v_fma_f32" if i.enc == Enc::Vop3 => {
                if !float_mods(i) {
                    return Some(Err(name::VS_MODIFIER));
                }
                let r = (|| {
                    let (a, b, c) = (self.fsrc(i, 0, s0)?, self.fsrc(i, 1, s1)?, self.fsrc(i, 2, s2)?);
                    self.tri(Fma, a, b, c)
                })();
                Some(r)
            }
            // D = S0 * S1 + D (RDNA 2 ISA, V_FMAC_F32).
            "v_fmac_f32" => {
                if !float_mods(i) {
                    return Some(Err(name::VS_MODIFIER));
                }
                let r = (|| {
                    let (a, b) = (self.fsrc(i, 0, s0)?, self.fsrc(i, 1, s1)?);
                    let d = self.vgpr[usize::from(i.vdst()) & 255];
                    self.tri(Fma, a, b, d)
                })();
                Some(r)
            }
            // D = mask bit ? S1 : S0; the mask is VCC (VOP2) or the SGPR pair of src2 (VOP3).
            "v_cndmask_b32" => {
                if !plain(i) {
                    return Some(Err(name::VS_MODIFIER));
                }
                let (a, b) = (self.rd(i, s0), self.rd(i, s1));
                let m = if i.enc == Enc::Vop3 { self.rd(i, s2) } else { self.sgpr[106] };
                let r = (|| {
                    let (a, b) = (num(a)?, num(b)?);
                    match m {
                        V::M(n) => Ok(V::K(self.mk(Select, n, a, b)?)),
                        V::K(n) => match self.nodes[usize::from(n)] {
                            Node::Const(c) => Ok(V::K(if c & 1 != 0 { b } else { a })),
                            _ => Err(name::VS_OPERAND),
                        },
                        V::U(r) => Err(r),
                    }
                })();
                Some(r)
            }
            _ => None,
        }
    }

    /// `v_cmp_*` of the supported types: the mask node, written to VCC (VOPC) or the SGPR pair of a VOP3. None: not one the walk
    /// follows.
    fn compare(&mut self, i: &Inst, name: &str) -> Option<()> {
        let op = cmp_of(name)?;
        if !matches!(i.enc, Enc::Vopc | Enc::Vop3) {
            return None;
        }
        let dest = if i.enc == Enc::Vop3 { i.vdst() } else { rdna::OP_VCC_LO };
        let float = matches!(op, Op::CmpF(_));
        let r: Result<V, &'static str> = (|| {
            if i.ext != Ext::None || (i.enc == Enc::Vop3 && (i.vop3_clamp() || i.vop3_omod() != 0 || i.vop3_opsel() != 0)) {
                return Err(name::VS_MODIFIER);
            }
            if !self.all_lanes() {
                return Err(name::VS_EXEC);
            }
            let (a, b) = if float {
                (self.fsrc(i, 0, i.src(0))?, self.fsrc(i, 1, i.src(1))?)
            } else {
                if i.enc == Enc::Vop3 && (i.vop3_abs() != 0 || i.vop3_neg() != 0) {
                    return Err(name::VS_MODIFIER);
                }
                (self.rd(i, i.src(0)), self.rd(i, i.src(1)))
            };
            let (a, b) = (num(a)?, num(b)?);
            Ok(V::M(self.mk(op, a, b, a)?))
        })();
        let zero = self.k(0);
        match r {
            Ok(m) => self.two(dest, m, zero),
            Err(e) => self.two(dest, V::U(e), V::U(e)),
        }
        Some(())
    }

    /// An instruction the walk has no rule for: what it may write is unknown, each with the refusal it gives a position that
    /// depends on it.
    fn forget(&mut self, i: &Inst, name: &str) {
        let reason = op_refusal(name);
        match i.enc {
            Enc::Sopp | Enc::Sopc | Enc::Exp => {}
            Enc::Sop1 | Enc::Sop2 | Enc::Sopk => {
                let d = i.sdst();
                self.set_s(d, V::U(reason));
                self.set_s(d.wrapping_add(1), V::U(reason));
                if name.contains("exec") {
                    self.sgpr[126] = V::U(name::VS_EXEC);
                    self.sgpr[127] = V::U(name::VS_EXEC);
                }
            }
            Enc::Smem => {
                let (d, n) = (i.sdst(), smem_width(name) as u16);
                for k in 0..n {
                    self.set_s(d.wrapping_add(k), V::U(name::VS_LOAD));
                }
            }
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc | Enc::Vop3p => {
                if name == "v_nop" {
                    return;
                }
                if name.contains("cmpx") {
                    self.sgpr[126] = V::U(name::VS_EXEC);
                    self.sgpr[127] = V::U(name::VS_EXEC);
                }
                // A scalar destination of a vector op: the carry (VCC), a compare's mask, a lane read.
                self.set_s(rdna::OP_VCC_LO, V::U(reason));
                self.set_s(rdna::OP_VCC_HI, V::U(reason));
                if i.enc == Enc::Vop3 {
                    let d = if name.starts_with("v_cmp") { i.vdst() } else { i.vop3_sdst() };
                    if name.starts_with("v_cmp") || i.is_vop3b() {
                        self.set_s(d, V::U(reason));
                        self.set_s(d.wrapping_add(1), V::U(reason));
                    }
                }
                if let Some(d) = i.sdwa_sdst() {
                    self.set_s(d, V::U(reason));
                    self.set_s(d.wrapping_add(1), V::U(reason));
                }
                if name.contains("readlane") || name.contains("readfirstlane") {
                    self.set_s(i.vdst(), V::U(reason));
                }
                let n = vgprs_written(i, name);
                for r in usize::from(i.vdst())..(usize::from(i.vdst()) + n).min(256) {
                    self.vgpr[r] = V::U(reason);
                }
            }
            _ => {
                // Memory instructions: what they load is a load.
                let n = vgprs_written(i, name);
                for r in usize::from(i.vdst())..(usize::from(i.vdst()) + n).min(256) {
                    self.vgpr[r] = V::U(name::VS_LOAD);
                }
            }
        }
    }

    /// A branch the walk can show is not taken (a conditional on EXEC with EXEC known) falls through; any other leaves the
    /// straight line the walk follows.
    fn branch(&self, name: &str) -> Result<(), &'static str> {
        match (name, self.exec_value()) {
            ("s_cbranch_execz", Some(e)) if e != 0 => Ok(()),
            ("s_cbranch_execnz", Some(0)) => Ok(()),
            _ => Err(name::VS_BRANCH),
        }
    }

    /// A typed buffer fetch the walk follows (see [`Fetch`]): true when `i` is one and its destination VGPRs are set (to the fetch's
    /// components, or to the refusal of its format). False: not one of the forms (a D16, TFE or LDS form, an index that is not the
    /// vertex id plus or minus a constant, a V# that is not user data or constants, an EXEC that is not every lane): the caller forgets
    /// it as any load (`cover_vs_load`).
    fn fetch(&mut self, i: &Inst, name: &str) -> bool {
        let (typed, rest) = if let Some(r) = name.strip_prefix("tbuffer_load_format_") {
            (true, r)
        } else if let Some(r) = name.strip_prefix("buffer_load_format_") {
            (false, r)
        } else {
            return false;
        };
        let comps: u8 = match rest {
            "x" => 1,
            "xy" => 2,
            "xyz" => 3,
            "xyzw" => 4,
            _ => return false,
        };
        // TFE (word 1 bit 23) adds a status dword and LDS (MUBUF word 0 bit 16) sends the data to LDS; EXEC every lane.
        if (i.w1 >> 23) & 1 != 0 || (!typed && (i.w0 >> 16) & 1 != 0) || !self.all_lanes() || !i.buf_idxen() {
            return false;
        }
        let user_or_const = |b: &Builder, v: V| match v {
            V::K(n) if matches!(b.nodes[usize::from(n)], Node::User(_) | Node::Const(_)) => Some(n),
            _ => None,
        };
        let s = usize::from(i.buf_srsrc());
        if s + 3 >= 106 {
            return false;
        }
        let words = [self.sgpr[s], self.sgpr[s + 1], self.sgpr[s + 2], self.sgpr[s + 3]];
        let rsrc: Vec<u16> = words.iter().filter_map(|&w| user_or_const(self, w)).collect();
        let va = usize::from(i.buf_vaddr());
        let soff_v = match i.buf_soffset() {
            c if c == rdna::OP_NULL => self.k(0),
            c => self.rd(i, c),
        };
        let (Some(soff), V::K(index)) = (user_or_const(self, soff_v), self.vgpr[va & 255]) else { return false };
        let voff = if i.buf_offen() {
            match self.vgpr[(va + 1) & 255] {
                V::K(n) if matches!(self.nodes[usize::from(n)], Node::Const(_)) => n,
                _ => return false,
            }
        } else {
            match self.konst(0) {
                Ok(n) => n,
                Err(_) => return false,
            }
        };
        if rsrc.len() != 4 || !self.vertex_id_plus_constant(index) || self.nodes.len() + 1 + usize::from(comps) > BUILD_LIMIT {
            return false;
        }
        if self.nodes.iter().filter(|n| matches!(n, Node::Fetch(_))).count() >= MAX_FETCH {
            return false;
        }
        let d = usize::from(i.vdst());
        // An MTBUF format is the instruction's, known now: one the fetch does not define refuses a position that depends on it.
        let format = if typed {
            match fetch_format(i.mtbuf_format() as u16) {
                Ok(_) => i.mtbuf_format() as u8,
                Err(e) => {
                    for r in d..(d + usize::from(comps)).min(256) {
                        self.vgpr[r] = V::U(e);
                    }
                    return true;
                }
            }
        } else {
            FORMAT_FROM_V
        };
        let fetch = Fetch { rsrc: [rsrc[0], rsrc[1], rsrc[2], rsrc[3]], index, voff, soff, format, comps, offset: i.buf_offset() as u16 };
        self.nodes.push(Node::Fetch(fetch));
        let at = (self.nodes.len() - 1) as u16;
        for k in 0..comps {
            self.nodes.push(Node::Comp(at, k));
            if let Some(slot) = self.vgpr.get_mut(d + usize::from(k)) {
                *slot = V::K((self.nodes.len() - 1) as u16);
            }
        }
        true
    }

    /// Whether node `n` is the vertex id, or the vertex id plus a constant (either order) or minus one: the index forms a fetch follows.
    fn vertex_id_plus_constant(&self, n: u16) -> bool {
        let is_const = |x: u16| matches!(self.nodes[usize::from(x)], Node::Const(_));
        match self.nodes[usize::from(n)] {
            Node::Vid => true,
            Node::Op(Op::Add, [a, b, _]) => (a == 0 && is_const(b)) || (b == 0 && is_const(a)),
            Node::Op(Op::Sub, [a, b, _]) => a == 0 && is_const(b),
            _ => false,
        }
    }

    fn export(&mut self, i: &Inst, pos: &mut Option<[u16; 4]>) -> Result<(), &'static str> {
        // Position 0 only: the others (the layer, the viewport index, the clip and cull distances) are outputs of the stage the draw's own
        // registers name. A draw whose primitives pick a layer or a viewport index proves no cover (the draw takes `Overwrites::default()`
        // for it, `draw::record`); the distances only clip or cull inside the rectangle this walk bounds, never outside it.
        if i.exp_target() != 12 {
            return Ok(());
        }
        if pos.is_some() || i.exp_en() != 0xF || i.exp_compr() {
            return Err(name::VS_EXPORT);
        }
        if !self.all_lanes() {
            return Err(name::VS_EXEC);
        }
        let mut out = [0u16; 4];
        for (k, o) in out.iter_mut().enumerate() {
            *o = num(self.vgpr[usize::from(i.exp_src(k)) & 255])?;
        }
        *pos = Some(out);
        Ok(())
    }
}

/// The position of a vertex program as a DAG of the vertex id, constants and the user data words, or the name of why the walk
/// cannot show it. `user_sgprs` user data words start at SGPR `user_base`.
pub fn prove_vertex(insts: &[Inst], user_sgprs: u16, user_base: u16) -> Result<VsPos, &'static str> {
    let mut b = Builder::new(user_sgprs, user_base);
    let mut pos: Option<[u16; 4]> = None;
    for i in insts {
        if i.is_endpgm() {
            break;
        }
        let name = i.base_name().unwrap_or("");
        if matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64") {
            return Err(name::VS_BRANCH);
        }
        if i.branch_target().is_some() {
            b.branch(name)?;
            continue;
        }
        if i.enc == Enc::Exp {
            b.export(i, &mut pos)?;
            continue;
        }
        if matches!(i.enc, Enc::Sopp | Enc::Sopc) || b.scalar(i, name) {
            continue;
        }
        // A vector write reaches the lane of every vertex only under an EXEC that is every lane.
        if matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) {
            if let Some(r) = b.vector(i, name) {
                let r = if b.all_lanes() { r } else { Err(name::VS_EXEC) };
                b.vgpr[usize::from(i.vdst()) & 255] = r.unwrap_or_else(V::U);
                continue;
            }
        }
        if b.compare(i, name).is_some() {
            continue;
        }
        if matches!(i.enc, Enc::Mubuf | Enc::Mtbuf) && b.fetch(i, name) {
            continue;
        }
        b.forget(i, name);
    }
    let pos = pos.ok_or(name::VS_NO_POS)?;
    VsPos::compact(&b.nodes, pos)
}

// ---------------------------------------------------------------------------------------------
// The pixel program
// ---------------------------------------------------------------------------------------------

/// Whether `i` may write EXEC: a scalar op whose destination pair holds it, a compare that writes it (`cmpx`, or a destination
/// that is EXEC), a lane read into it, a scalar load over it.
fn writes_exec(i: &Inst, name: &str) -> bool {
    let hits = |d: u16, n: u16| d <= 127 && u32::from(d) + u32::from(n) > 126;
    match i.enc {
        Enc::Sopp | Enc::Sopc | Enc::Exp => false,
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => name.contains("exec") || hits(i.sdst(), 2),
        Enc::Smem => hits(i.sdst(), 16),
        Enc::Vopc => name.contains("cmpx") || i.sdwa_sdst().is_some_and(|d| hits(d, 2)),
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => {
            name.contains("cmpx")
                || (i.enc == Enc::Vop3 && (name.starts_with("v_cmp") && hits(i.vdst(), 2) || i.is_vop3b() && hits(i.vop3_sdst(), 2)))
                || ((name.contains("readlane") || name.contains("readfirstlane")) && hits(i.vdst(), 1))
        }
        Enc::Vintrp | Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch => false,
    }
}

/// The scalar registers `i` may write, as (first, count): what a saved copy of EXEC must not be overwritten by.
fn scalar_dest(i: &Inst, name: &str) -> Option<(u16, u16)> {
    match i.enc {
        Enc::Sop1 if name == "s_mov_b32" => Some((i.sdst(), 1)),
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => Some((i.sdst(), 2)),
        Enc::Smem => Some((i.sdst(), smem_width(name) as u16)),
        Enc::Vopc => Some((i.sdwa_sdst().unwrap_or(rdna::OP_VCC_LO), 2)),
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => {
            if name.contains("readlane") || name.contains("readfirstlane") {
                Some((i.vdst(), 1))
            } else if i.enc == Enc::Vop3 && name.starts_with("v_cmp") {
                Some((i.vdst(), 2))
            } else if i.enc == Enc::Vop3 && i.is_vop3b() {
                Some((i.vop3_sdst(), 2))
            } else {
                Some((rdna::OP_VCC_LO, 2))
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExecIs {
    /// The lanes the wave started with.
    Live,
    /// Their whole quads (`s_wqm_b64`): the live lanes and the helper lanes of their quads.
    Quads,
}

type SavedExec = [Option<ExecIs>; 128];

fn forget_copies(saved: &mut SavedExec, i: &Inst, name: &str) {
    if let Some((d, n)) = scalar_dest(i, name) {
        // A pair starting one register below the destination loses its high half.
        for r in usize::from(d).saturating_sub(1)..(usize::from(d) + usize::from(n)).min(saved.len()) {
            saved[r] = None;
        }
    }
}

/// After a plain VOPC CMPX (gfx10 writes EXEC only), require EXECZ straight to a full restore.
/// The fallthrough may destroy old copies but cannot establish a new one on both paths. Consume
/// only straight-line calculations and reads here, never an export, kill, second branch or EXEC write.
fn restored_skip(code: &mut std::slice::Iter<'_, Inst>, saved: &mut SavedExec) -> Result<ExecIs, &'static str> {
    let branch = code.next().ok_or(name::PS_EXEC)?;
    let target = branch.branch_target().ok_or(name::PS_EXEC)?;
    if branch.name() != Some("s_cbranch_execz") || target <= branch.pc {
        return Err(name::PS_EXEC);
    }
    // Only ordinary SGPR pairs survive as evidence across this region.
    saved[usize::from(rdna::OP_VCC_LO)..].fill(None);
    for i in code {
        let name = i.base_name().ok_or(name::PS_EXEC)?;
        if i.pc >= target {
            let src = i.ssrc0();
            if i.pc != target || i.enc != Enc::Sop1 || name != "s_mov_b64" || i.sdst() != rdna::OP_EXEC_LO || src >= rdna::OP_VCC_LO || src % 2 != 0 {
                return Err(name::PS_EXEC);
            }
            return saved[usize::from(src)].ok_or(name::PS_EXEC);
        }
        let allowed = match i.enc {
            Enc::Sopp => matches!(name, "s_nop" | "s_waitcnt" | "s_waitcnt_depctr" | "s_clause"),
            Enc::Sop1 => matches!(name, "s_mov_b32" | "s_mov_b64"),
            Enc::Smem => name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword"),
            Enc::Mimg => name.starts_with("image_sample") || name.starts_with("image_load"),
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc | Enc::Sop2 | Enc::Sopc => true,
            _ => false,
        };
        if !allowed || writes_exec(i, name) {
            return Err(name::PS_EXEC);
        }
        forget_copies(saved, i, name);
    }
    Err(name::PS_EXEC)
}

/// Whether the pixel program's exports run on every live lane: see the module documentation.
pub fn prove_pixel(insts: &[Inst]) -> Result<Pixel, &'static str> {
    let mut exec = ExecIs::Live;
    let mut pixel = Pixel::default();
    // The pairs that hold a copy of EXEC, and what it was then.
    let mut saved: SavedExec = [None; 128];
    let mut ended = false;
    let mut code = insts.iter();
    while let Some(i) = code.next() {
        if ended {
            // After the program's end only padding (no instruction a lane could reach).
            if i.enc != Enc::Sopp || i.branch_target().is_some() {
                return Err(name::PS_BRANCH);
            }
            continue;
        }
        let name = i.base_name().ok_or(name::PS_BRANCH)?;
        if matches!(
            name,
            "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64" | "s_subvector_loop_begin" | "s_subvector_loop_end"
                | "s_setkill" | "s_sethalt" | "s_sendmsghalt" | "s_trap" | "s_endpgm_saved" | "s_code_end"
        ) {
            return Err(name::PS_BRANCH);
        }
        if matches!(name, "s_movreld_b32" | "s_movreld_b64" | "s_movrelsd_2_b32") {
            // M0 can redirect the destination over EXEC or a saved pair.
            return Err(name::PS_EXEC);
        }
        if let Some(t) = i.branch_target() {
            // A forward branch taken only when no lane is live skips nothing a live lane exports.
            if name != "s_cbranch_execz" || t <= i.pc {
                return Err(name::PS_BRANCH);
            }
            continue;
        }
        if i.is_endpgm() {
            ended = true;
            continue;
        }
        if writes_exec(i, name) {
            let (d, s0, s1) = (i.sdst(), i.ssrc0(), i.ssrc1());
            let copy = |r: u16| if r < 126 && r % 2 == 0 { saved[usize::from(r)] } else { None };
            match (i.enc, name) {
                (Enc::Vopc, n) if i.ext == Ext::None && n.starts_with("v_cmpx_") => exec = restored_skip(&mut code, &mut saved)?,
                (Enc::Sop1, "s_wqm_b64") if d == rdna::OP_EXEC_LO && s0 == rdna::OP_EXEC_LO => exec = ExecIs::Quads,
                (Enc::Sop1, "s_mov_b64") if d == rdna::OP_EXEC_LO && copy(s0).is_some() => exec = copy(s0).unwrap_or(exec),
                (Enc::Sop2, "s_and_b64") if d == rdna::OP_EXEC_LO && (s0 == rdna::OP_EXEC_LO && copy(s1).is_some() || s1 == rdna::OP_EXEC_LO && copy(s0).is_some()) => {
                    // EXEC & the copy: the copy's lanes when the copy is the live lanes (EXEC holds at least those).
                    let c = if s0 == rdna::OP_EXEC_LO { copy(s1) } else { copy(s0) };
                    if c == Some(ExecIs::Live) {
                        exec = ExecIs::Live;
                    }
                }
                _ => return Err(name::PS_EXEC),
            }
            continue;
        }
        pixel.export(i);
        // A copy of EXEC into a scalar pair.
        if i.enc == Enc::Sop1 && name == "s_mov_b64" && s0_is_exec(i) && i.sdst() <= rdna::OP_VCC_LO && i.sdst() % 2 == 0 {
            saved[usize::from(i.sdst())] = Some(exec);
            continue;
        }
        forget_copies(&mut saved, i, name);
    }
    if !ended {
        return Err(name::PS_BRANCH);
    }
    Ok(pixel)
}

fn s0_is_exec(i: &Inst) -> bool {
    i.ssrc0() == rdna::OP_EXEC_LO
}

// ---------------------------------------------------------------------------------------------
// The draw
// ---------------------------------------------------------------------------------------------

/// The rasterization state of a draw that decides what its primitives cover (from `EmitState`, the Vulkan state the draw sets).
#[derive(Clone, Debug)]
pub struct Raster {
    pub topology: vk::PrimitiveTopology,
    pub polygon: vk::PolygonMode,
    pub cull: vk::CullModeFlags,
    pub front: vk::FrontFace,
    pub discard: bool,
    pub alpha_to_coverage: bool,
    pub logic: bool,
    pub samples: vk::SampleCountFlags,
    pub sample_mask: [u32; 2],
    /// The clip volume is -w <= z <= w, not 0 <= z <= w.
    pub negative_one: bool,
    /// The viewport: x, y, width, height.
    pub viewport: [f32; 4],
    /// The scissor, as a pixel rectangle.
    pub scissor: Rect,
    /// The render area (the smallest attachment).
    pub target: (u32, u32),
}

impl Raster {
    pub fn of(state: &EmitState, target: (u32, u32)) -> Raster {
        let vp = state.viewport.0.map(f32::from_bits);
        let s = state.scissor;
        let (x0, y0) = (i64::from(s.offset.x.max(0)), i64::from(s.offset.y.max(0)));
        Raster {
            topology: state.topology,
            polygon: state.polygon_mode,
            cull: state.cull,
            front: state.front,
            discard: state.rasterizer_discard,
            alpha_to_coverage: state.alpha_to_coverage,
            logic: state.logic_enable,
            samples: state.samples,
            sample_mask: state.sample_mask,
            negative_one: state.clip_negative_one,
            viewport: [vp[0], vp[1], vp[2], vp[3]],
            scissor: (x0, y0, x0 + i64::from(s.extent.width), y0 + i64::from(s.extent.height)),
            target,
        }
    }
}

/// What `must_rect` is asked about: one draw.
pub struct Draw<'a> {
    pub vs: &'a VsPos,
    /// The vertex stage's user data words (`stagedecode::vertex_user`).
    pub user: &'a [u32],
    /// The initial Vulkan VertexIndex for an automatic draw.
    pub first_vertex: u32,
    pub vertices: u32,
    pub instances: u32,
    pub raster: &'a Raster,
    /// DB_SHADER_CONTROL.KILL_ENABLE (bit 6).
    pub kill_enable: bool,
    /// The memory a typed position fetch reads. None yields `cover_vs_load`.
    pub mem: Option<&'a dyn FetchMem>,
}

/// The scissor, the viewport's rectangle and the render area intersected, in whole pixels: the clip volume bounds x and y, so
/// nothing is drawn outside the viewport.
fn region(r: &Raster) -> Option<Rect> {
    let [vx, vy, vw, vh] = r.viewport.map(f64::from);
    let (x0, x1) = (vx.min(vx + vw), vx.max(vx + vw));
    let (y0, y1) = (vy.min(vy + vh), vy.max(vy + vh));
    let out = (
        r.scissor.0.max(x0.ceil() as i64).max(0),
        r.scissor.1.max(y0.ceil() as i64).max(0),
        r.scissor.2.min(x1.floor() as i64).min(i64::from(r.target.0)),
        r.scissor.3.min(y1.floor() as i64).min(i64::from(r.target.1)),
    );
    (out.0 < out.2 && out.1 < out.3).then_some(out)
}

/// Every pixel a draw can touch whatever its geometry: the scissor, the render area and the viewport's rectangle (Vulkan clips to the
/// clip volume, w being 1 where this is used), each partly covered pixel counted. `region` is the same rectangle shrunk to whole pixels.
fn clip_reach(r: &Raster) -> Rect {
    let [vx, vy, vw, vh] = r.viewport.map(f64::from);
    let (x0, x1) = (vx.min(vx + vw), vx.max(vx + vw));
    let (y0, y1) = (vy.min(vy + vh), vy.max(vy + vh));
    (
        r.scissor.0.max(x0.floor() as i64).max(0),
        r.scissor.1.max(y0.floor() as i64).max(0),
        r.scissor.2.min(x1.ceil() as i64).min(i64::from(r.target.0)),
        r.scissor.3.min(y1.ceil() as i64).min(i64::from(r.target.1)),
    )
}

#[derive(Clone, Copy)]
struct Fb {
    x: f64,
    y: f64,
    /// A bound of how far the card's framebuffer coordinates may be from these (0 when exact).
    err: f64,
    /// The same bound for x and for y alone: 0 for an axis that is exact (every step exact, on the 1/16 grid below 2^20).
    axes: [f64; 2],
    exact: bool,
    /// The bits of the vertex's x and y when the card's values for them are exactly these (no error bound): two invocations that
    /// have the same bits here compute the same position, so they are the same corner of a shared edge.
    same: Option<[u32; 2]>,
}

/// One axis of the viewport transform, Vulkan: `(size / 2) * ndc + (origin + size / 2)`. The value, its error bound and whether
/// every step was exact in f64 and the result is a multiple of 1/16 below 2^20.
fn axis(origin: f64, size: f64, ndc: Val) -> (f64, f64, bool) {
    let half = size / 2.0;
    let (centre, ce) = sum_exact(origin, half);
    let n = f64::from(f32::from_bits(ndc.bits));
    let p = half * n;
    let pe = half.mul_add(n, -p);
    let (s, se) = sum_exact(p, centre);
    let on_grid = (s * 16.0).fract() == 0.0 && s.abs() < 1_048_576.0;
    let exact = ce && pe == 0.0 && se && ndc.err == 0.0 && on_grid;
    let err = if exact { 0.0 } else { half.abs() * ndc.err + s.abs() * 2f64.powi(-20) + 0.0625 };
    (s, err, exact)
}

fn mix(a: f64, b: f64) -> f64 {
    a.max(b)
}

/// The signed double area of the triangle (a, b, c) in framebuffer coordinates, the cross product of (b - a) and (c - a).
fn cross(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt()
}

/// The rectangle of pixels the draw is proved to cover, or the name of why it is not. A refusal of a draw whose position is fetched
/// from memory leaves the vertices the proof saw in one bounded line (`report_coords`).
pub fn must_rect(d: &Draw<'_>) -> Result<Rect, &'static str> {
    must_rect_reach(d).map(|(rect, _)| rect)
}

/// `must_rect`, and whether the draw can cover no sample outside the rectangle (then the rectangle is exactly the pixels it writes).
/// Proved for the axis-aligned rectangle of two triangles only, for a caller whose samples lie strictly inside their pixels
/// (`draw.rs::overwrite_samples_interior`): a pixel whose square misses the rectangle's interior has no covered sample, and a
/// covered pixel is inside the scissor and the render area (the viewport only removes more). Any other shape answers false.
pub fn must_rect_reach(d: &Draw<'_>) -> Result<(Rect, bool), &'static str> {
    let (mut rows, mut seen, mut reach) = ([NO_ROW; 6], 0usize, None);
    let proved = prove_rect_reach(d, &mut rows, &mut seen, &mut reach);
    if let Err(why) = proved
        && d.mem.is_some()
        && seen > 0
        && matches!(why, name::W | name::CLIP_Z | name::INEXACT | name::QUAD_INEXACT | name::SHAPE | name::CULL)
    {
        report_coords(why, d, &rows[..seen]);
    }
    proved.map(|rect| (rect, reach.is_some_and(|b: Rect| rect.0 <= b.0 && rect.1 <= b.1 && b.2 <= rect.2 && b.3 <= rect.3)))
}

#[cfg(test)]
fn prove_rect(d: &Draw<'_>, rows: &mut [Row; 6], seen: &mut usize) -> Result<Rect, &'static str> {
    prove_rect_reach(d, rows, seen, &mut None)
}

/// `prove_rect`, with `reach` set to a bound of every pixel the draw can cover where its shape gives one.
fn prove_rect_reach(d: &Draw<'_>, rows: &mut [Row; 6], seen: &mut usize, reach: &mut Option<Rect>) -> Result<Rect, &'static str> {
    let r = d.raster;
    if d.kill_enable {
        return Err(name::PS_KILL);
    }
    if d.instances == 0 || !(3..=6).contains(&d.vertices) {
        return Err(name::DRAW_KIND);
    }
    // Vulkan Fragment Operations, Sample Mask: each bit selects one sample. An unrecognised
    // rasterization sample count has no mask proof.
    let need = match r.samples.as_raw() {
        64 => [u32::MAX, u32::MAX],
        32 => [u32::MAX, 0],
        samples @ (1 | 2 | 4 | 8 | 16) => [(1u32 << samples) - 1, 0],
        _ => return Err(name::STATE),
    };
    if r.discard
        || r.alpha_to_coverage
        || r.logic
        || r.polygon != vk::PolygonMode::FILL
        || r.sample_mask[0] & need[0] != need[0]
        || r.sample_mask[1] & need[1] != need[1]
        || !matches!(r.topology, vk::PrimitiveTopology::TRIANGLE_LIST | vk::PrimitiveTopology::TRIANGLE_STRIP | vk::PrimitiveTopology::TRIANGLE_FAN)
    {
        return Err(name::STATE);
    }
    let region = region(r).ok_or(name::SHAPE)?;
    // The vertices: w is 1, z is inside the clip volume (so nothing is clipped), x and y are framebuffer coordinates.
    let [vx, vy, vw, vh] = r.viewport.map(f64::from);
    let (z_lo, z_hi) = if r.negative_one { (-1.0, 1.0) } else { (0.0, 1.0) };
    let mut fb = [Fb { x: 0.0, y: 0.0, err: 0.0, axes: [0.0; 2], exact: true, same: None }; 6];
    for v in 0..d.vertices {
        let vid = d.first_vertex.wrapping_add(v);
        let p = d.vs.eval_with(vid, d.user, d.mem)?;
        rows[v as usize] = Row { vid, ndc: p.map(|c| c.bits), err: [p[0].err, p[1].err], fb: [f64::NAN; 3] };
        *seen = v as usize + 1;
        if p[3].bits != 0x3F80_0000 || p[3].err != 0.0 {
            return Err(name::W);
        }
        let z = f64::from(fl(p[2])?);
        if z - p[2].err < z_lo || z + p[2].err > z_hi {
            return Err(name::CLIP_Z);
        }
        fl(p[0])?;
        fl(p[1])?;
        let (x, ex, xe) = axis(vx, vw, p[0]);
        let (y, ey, ye) = axis(vy, vh, p[1]);
        fb[v as usize] = Fb { x, y, err: mix(ex, ey), axes: [ex, ey], exact: xe && ye, same: (p[0].err == 0.0 && p[1].err == 0.0).then_some([p[0].bits, p[1].bits]) };
        rows[v as usize].fb = [x, y, mix(ex, ey)];
    }
    let n = d.vertices as usize;
    let exact = fb[..n].iter().all(|f| f.exact);
    let err = fb[..n].iter().fold(0.0, |m: f64, f| m.max(f.err));
    if !exact && err > 0.25 {
        return Err(name::INEXACT);
    }
    // The triangles, as Vulkan decomposes the topology (Primitive Topologies): the strip's odd triangles swap their first two
    // vertices and the fan's triangle i is (i + 1, i + 2, 0).
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(4);
    match r.topology {
        vk::PrimitiveTopology::TRIANGLE_LIST => (0..n / 3).for_each(|t| tris.push([3 * t, 3 * t + 1, 3 * t + 2])),
        vk::PrimitiveTopology::TRIANGLE_STRIP => (0..n - 2).for_each(|t| tris.push(if t % 2 == 0 { [t, t + 1, t + 2] } else { [t + 1, t, t + 2] })),
        _ => (0..n - 2).for_each(|t| tris.push([t + 1, t + 2, 0])),
    }
    if tris.len() > 2 {
        return Err(name::PRIMS);
    }
    // The facing from the sign of the area (Vulkan: a = -1/2 sum of x_i y_i+1 - x_i+1 y_i, which is -cross / 2), and the cull.
    let eps = err * std::f64::consts::SQRT_2;
    for t in &tris {
        let [a, b, c] = t.map(|k| (fb[k].x, fb[k].y));
        let cr = cross(a, b, c);
        let sure = if exact { cr != 0.0 } else { cr.abs() > eps * (2.0 * dist(a, c) + dist(a, b)) + 2.0 * eps * eps };
        if !sure {
            return Err(name::SHAPE);
        }
        let front = match r.front {
            vk::FrontFace::CLOCKWISE => cr > 0.0,
            _ => cr < 0.0,
        };
        if (front && r.cull.contains(vk::CullModeFlags::FRONT)) || (!front && r.cull.contains(vk::CullModeFlags::BACK)) {
            return Err(name::CULL);
        }
    }
    let corners = [(region.0 as f64, region.1 as f64), (region.2 as f64, region.1 as f64), (region.0 as f64, region.3 as f64), (region.2 as f64, region.3 as f64)];
    if tris.len() == 1 {
        let [a, b, c] = tris[0].map(|k| (fb[k].x, fb[k].y));
        let s = cross(a, b, c).signum();
        for (p, q) in [(a, b), (b, c), (c, a)] {
            let len = dist(p, q);
            for &o in &corners {
                let e = s * cross(p, q, o);
                // Exact: the closed corner is inside (>= 0). Otherwise 1 pixel inside, and the error of the vertices' positions
                // (each moves by at most `eps`) moves the edge at the corner by at most eps * (2 |o - p| + len) + 2 eps^2.
                let need = if exact { 0.0 } else { len + eps * (2.0 * dist(p, o) + len) + 2.0 * eps * eps };
                if e < need {
                    return Err(name::SHAPE);
                }
            }
        }
        return Ok(region);
    }
    let centered = !exact && r.samples == vk::SampleCountFlags::TYPE_1 && centered_edges(&fb[..n]);
    if !exact && !centered {
        // The quad holds every corner of the region, so the draw covers the region whole; nothing the card rasterizes lies outside the
        // scissor, the target or the clip volume (the viewport), whatever the vertex error is: those bound the reach, not the corners.
        return inexact_quad(&fb[..n], [tris[0], tris[1]], eps, &corners).map(|()| {
            *reach = Some(clip_reach(r));
            region
        });
    }
    // Two triangles: an axis-aligned rectangle split on a diagonal.
    let pt = |k: usize| {
        let p = fb[k];
        if centered { (p.x.round(), p.y.round()) } else { (p.x, p.y) }
    };
    let mut distinct: Vec<(f64, f64)> = Vec::with_capacity(4);
    for t in &tris {
        for &k in t {
            if !distinct.contains(&pt(k)) {
                distinct.push(pt(k));
            }
        }
    }
    if distinct.len() != 4 {
        return Err(name::SHAPE);
    }
    let (minx, maxx) = distinct.iter().fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p.0), m.1.max(p.0)));
    let (miny, maxy) = distinct.iter().fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p.1), m.1.max(p.1)));
    let is_rect = minx < maxx && miny < maxy && [(minx, miny), (maxx, miny), (minx, maxy), (maxx, maxy)].iter().all(|c| distinct.contains(c));
    // The shared edge: the two points both triangles have, which must be opposite corners (a diagonal).
    let shared: Vec<(f64, f64)> = tris[0].iter().map(|&k| pt(k)).filter(|p| tris[1].iter().any(|&k| pt(k) == *p)).collect();
    if !is_rect || shared.len() != 2 || shared[0].0 == shared[1].0 || shared[0].1 == shared[1].1 {
        return Err(name::SHAPE);
    }
    let out = (region.0.max(minx.ceil() as i64), region.1.max(miny.ceil() as i64), region.2.min(maxx.floor() as i64), region.3.min(maxy.floor() as i64));
    // Every pixel the rectangle can reach: a covered (interior) sample is inside the rectangle, the scissor and the render area.
    let s = r.scissor;
    *reach = Some((s.0.max(0).max(minx.floor() as i64), s.1.max(0).max(miny.floor() as i64),
        s.2.min(i64::from(r.target.0)).min(maxx.ceil() as i64), s.3.min(i64::from(r.target.1)).min(maxy.ceil() as i64)));
    if out.0 < out.2 && out.1 < out.3 { Ok(out) } else { Err(name::SHAPE) }
}

/// What `turn * cross(p, q, o)` must reach for the region corner `o` to be inside the outline edge from `a` to `b`. An end's `axes` bound is 0 on
/// an exact axis (the card's value is this value). An edge whose ends have the same exact x (or the same exact y) is that line on the card whatever
/// the other axis does, so the closed corner is inside as for the exact rectangle (0), provided the other axis' length exceeds its bound (its
/// direction cannot flip). With a bound on every axis of both ends the margin is the triangle's. Otherwise it is 1 pixel and the bound of the cross
/// product's change when each end moves by its own per-axis bound: with d = q - p, b = o - p and E the sums of both ends' bounds, at most
/// |dx| ey_a + Ex |by| + Ex ey_a + |dy| ex_a + Ey |bx| + Ey ex_a (the expansion of (d + u)(b_y - w_a) - (d_y + w)(b_x - u_a), all terms kept).
fn edge_need(a: &Fb, b: &Fb, o: (f64, f64), eps: f64) -> f64 {
    let (p, q) = ((a.x, a.y), (b.x, b.y));
    let (d, r) = ((q.0 - p.0, q.1 - p.1), (o.0 - p.0, o.1 - p.1));
    let (sx, sy) = (a.axes[0] + b.axes[0], a.axes[1] + b.axes[1]);
    if (d.0 == 0.0 && sx == 0.0 && d.1.abs() > sy) || (d.1 == 0.0 && sy == 0.0 && d.0.abs() > sx) {
        return 0.0;
    }
    let len = dist(p, q);
    if a.axes.iter().chain(&b.axes).all(|&e| e > 0.0) {
        return len + eps * (2.0 * dist(p, o) + len) + 2.0 * eps * eps;
    }
    len + d.0.abs() * a.axes[1] + sx * r.1.abs() + sx * a.axes[1] + d.1.abs() * a.axes[0] + sy * r.0.abs() + sy * a.axes[0]
}

/// The standard one-sample position is the pixel center. Its validated
/// raster state cannot have a custom pattern. For axis-aligned rectangles
/// the viewport may land a few ulps either side of an integer. Accept an
/// endpoint only in that integer's inner half of a 1/16 subpixel step and
/// only if the full error interval stays well inside a half pixel. Every
/// sample is then on the same side as for the integer rectangle. Never
/// coalesce distinct NDC endpoints, even one ulp apart, on a shared edge.
/// The caller still proves facing, all four corners and the true diagonal.
fn centered_edges(fb: &[Fb]) -> bool {
    for (i, p) in fb.iter().enumerate() {
        let Some(bits) = p.same else { return false };
        for (axis, x) in [p.x, p.y].into_iter().enumerate() {
            let d = (x - x.round()).abs();
            if !x.is_finite() || x.abs() >= 1_048_576.0 || d >= 1.0 / 32.0 || d + p.axes[axis] >= 0.25 {
                return false;
            }
            for q in &fb[..i] {
                if [q.x, q.y][axis].round() == x.round() && q.same.map(|v| v[axis]) != Some(bits[axis]) {
                    return false;
                }
            }
        }
    }
    true
}

/// Whether the convex quad of two triangles (`t`, indices of `fb`) holds the four corners of the region, with the margin of the single
/// triangle (1 pixel and the displacement `eps` every vertex may have). The triangles make one quad only when they share the two
/// endpoints of a diagonal: a vertex both have (one invocation), or two invocations whose x and y the card computes exactly and with the
/// same bits (`Fb::same`); then the card gives both triangles the same snapped endpoints, and Vulkan (Basic Polygon Rasterization) covers
/// each sample on the diagonal exactly once. The outline is the other corner of the first triangle, a diagonal end, the other corner of
/// the second, the other diagonal end. A convex outline has every turn the same way, and each turn must be sure under `eps` (the
/// refusal of a triangle's own area): the other corners lie on opposite sides of the diagonal and the union of the triangles is the quad.
/// A convex quad holds the region when its corners are inside every outline edge, each by `edge_need` (as for a triangle, or nothing on a line of one exact axis). `cover_quad_inexact`:
/// the triangles are about the same edge but not proved identical; `cover_shape`: no quad, or the region is not inside it.
fn inexact_quad(fb: &[Fb], t: [[usize; 3]; 2], eps: f64, corners: &[(f64, f64); 4]) -> Result<(), &'static str> {
    let pt = |k: usize| (fb[k].x, fb[k].y);
    let same = |a: usize, b: usize| a == b || (fb[a].same.is_some() && fb[a].same == fb[b].same);
    let near = |a: usize, b: usize| a == b || dist(pt(a), pt(b)) <= 2.0 * eps;
    let shared: Vec<usize> = t[0].iter().copied().filter(|&a| t[1].iter().any(|&b| same(a, b))).collect();
    let rest: Vec<usize> = t[1].iter().copied().filter(|&b| !shared.iter().any(|&a| same(a, b))).collect();
    if shared.len() != 2 || rest.len() != 1 {
        let close = t[0].iter().filter(|&&a| t[1].iter().any(|&b| near(a, b))).count();
        return Err(if close >= 2 { name::QUAD_INEXACT } else { name::SHAPE });
    }
    let other = t[0].iter().copied().find(|k| !shared.contains(k)).ok_or(name::SHAPE)?;
    let outline = [other, shared[0], rest[0], shared[1]];
    let mut turn = 0.0f64;
    for i in 0..4 {
        let [a, b, c] = [0, 1, 2].map(|j| pt(outline[(i + j) % 4]));
        let cr = cross(a, b, c);
        if cr.abs() <= eps * (2.0 * dist(a, c) + dist(a, b)) + 2.0 * eps * eps || (turn != 0.0 && turn != cr.signum()) {
            return Err(name::SHAPE);
        }
        turn = cr.signum();
    }
    for i in 0..4 {
        let (p, q) = (pt(outline[i]), pt(outline[(i + 1) % 4]));
        let (a, b) = (&fb[outline[i]], &fb[outline[(i + 1) % 4]]);
        for &o in corners {
            if turn * cross(p, q, o) < edge_need(a, b, o, eps) {
                return Err(name::SHAPE);
            }
        }
    }
    Ok(())
}

/// One vertex as the proof saw it, for the line a refusal leaves ([`coords_line`]).
#[derive(Clone, Copy)]
struct Row {
    vid: u32,
    /// The bits of x, y, z and w as the evaluation gave them.
    ndc: [u32; 4],
    /// The error bounds of x and y.
    err: [f64; 2],
    /// The framebuffer x, y and their bound (NaN until the viewport transform ran).
    fb: [f64; 3],
}

const NO_ROW: Row = Row { vid: 0, ndc: [0; 4], err: [0.0; 2], fb: [f64::NAN; 3] };

/// The most coordinate lines a process writes; a draw whose vertices repeat the last line's is not written again.
const COORD_LINES: usize = 24;
static COORDS_SEEN: AtomicUsize = AtomicUsize::new(0);
static COORDS_LAST: AtomicU64 = AtomicU64::new(0);

/// Whether the line with `key` is written: not a repeat of the last one and within `limit`.
fn admit(count: &AtomicUsize, last: &AtomicU64, key: u64, limit: usize) -> bool {
    last.swap(key, Relaxed) != key && count.fetch_add(1, Relaxed) < limit
}

fn coords_key(why: &str, d: &Draw<'_>, rows: &[Row]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    why.hash(&mut h);
    (d.first_vertex, d.vertices, d.raster.viewport.map(f32::to_bits), d.raster.scissor, d.raster.target).hash(&mut h);
    for r in rows {
        (r.vid, r.ndc).hash(&mut h);
    }
    h.finish() | 1
}

/// The refusal, the draw's shape and, for each of at most six vertices, the position the shader gave and the framebuffer position and
/// error bound the proof made of it.
fn coords_line(why: &str, d: &Draw<'_>, rows: &[Row]) -> String {
    use std::fmt::Write;
    let r = d.raster;
    let mut s = format!("why={why} topology={:?} first_vertex={} vertices={} viewport={:?} scissor={:?} target={:?}", r.topology, d.first_vertex, d.vertices, r.viewport, r.scissor, r.target);
    for (k, v) in rows.iter().enumerate() {
        let [x, y, z, w] = v.ndc.map(f32::from_bits);
        let _ = write!(s, " v{k}[id={} ndc=({x:?},{y:?},{z:?},{w:?}) bits=({:08x},{:08x}) err=({:e},{:e}) fb=({:?},{:?}) fb_err={:?}]", v.vid, v.ndc[0], v.ndc[1], v.err[0], v.err[1], v.fb[0], v.fb[1], v.fb[2]);
    }
    s
}

fn report_coords(why: &'static str, d: &Draw<'_>, rows: &[Row]) {
    if COORDS_SEEN.load(Relaxed) < COORD_LINES && admit(&COORDS_SEEN, &COORDS_LAST, coords_key(why, d, rows), COORD_LINES) {
        crate::info!("NFRAME LIVE cover_coords {}", coords_line(why, d, rows));
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) mod tests;
