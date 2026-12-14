//! A proof, once per program, of which texels of a storage image its `image_store`s overwrite, as a rectangle of the launch.
//!
//! The write ledger proves a (level, layer) only for the texels recorded writes overwrote (`images/cover.rs`). A dispatch
//! overwrites a rectangle of a storage image when a store's coordinate is the thread's own grid position and nothing narrows
//! the threads that reach it but a bound the program names. The proof is a walk over the decoded program in address order that
//! follows the value of each register it has a rule for and forgets what an instruction it has no rule for may have written
//! (exactly the registers the instruction names as its destination, by its width, and the scalar registers it names):
//!
//! - a value is `tgid * a + tid * b + c` (an affine form of one axis's workgroup id and thread id and a constant) or a user SGPR;
//!   the rules are the adds, shifts and multiplies of it by a constant (`v_add_u32`, `v_add3_u32`, `v_lshlrev_b32`,
//!   `v_lshl_add_u32`, `v_add_lshl_u32`, `v_mul_u32_u24`, `v_mad_u32_u24`, `v_mul_lo_u32`, `s_add_u32`, `s_lshl_b32`, `s_mul_i32`,
//!   the moves); every step is checked, an overflow is unknown. The coordinate of an axis is `(workgroup id << k) + thread id`
//!   of one axis. The initial state is the AMD RDNA2 ISA's (user SGPRs first, then the workgroup ids
//!   `COMPUTE_PGM_RSRC2.tgid_x_en` and the following enables name, in order; VGPR0, 1, 2 are the thread id in the group, X, Y, Z:
//!   "Initial Wave State"), which is also how the translator numbers them (`rdna/src/translate/mem.rs`);
//! - EXEC is a lower bound of the threads that are active: the threads whose coordinates meet a list of bounds (`Some(guards)`;
//!   the empty list is every thread) or nothing known (`None`). It is narrowed by `v_cmp_lt_u32` / `v_cmp_gt_u32` of a coordinate
//!   against an inline constant or a user SGPR (compare, then `s_and_saveexec_b64` or `s_and_b64` into EXEC, or `v_cmpx_lt_u32` /
//!   `v_cmpx_gt_u32` itself: "The EXEC mask determines which threads execute an instruction", ISA 3.x, and VOPC `cmpx` writes its
//!   result to EXEC), by any other `cmpx` (nothing known after it), and set again by `s_mov_b64 exec, -1` (every thread: the
//!   64-bit inline constant -1 is sign extended to all ones), by `s_mov_b64 exec, <a mask the walk holds>` and by the restore of a
//!   `s_and_saveexec_b64` (`s_or_b64 exec, exec, <the saved EXEC>`); any other write of EXEC ends the proof (nothing known after it);
//! - the aligned subset of an axis: `v_cmpx_eq_u32 0, (grid & (2^k - 1))` followed by a store at `grid >> k`
//!   writes every output coordinate through `(launch_extent - 1) >> k`. A mask and quotient must agree on axis, group
//!   scale and k. A permutation of data lanes changes only its destination VGPR. A lane read into an SGPR or VCC
//!   changes only its scalar destination. Neither changes EXEC;
//! - a 2D store at two workgroup IDs can cover one texel per group. Its EXEC mask must select the unique local
//!   origin of each group. The walk can prove this from the complemented comparison of a packed local index with zero;
//! - a VGPR written while a thread was not known to be active holds the written value only for the threads that were active. Such
//!   a register is marked, and every write of EXEC that is not a narrowing makes it unknown again (a thread active at a later store
//!   may not have been active at the write);
//! - the only branch is a forward `s_cbranch_execz`: it skips code only when no thread is active, which writes nothing. The state at
//!   its target is the join of the state the code before it falls through with and the state at each branch to it: a register
//!   keeps its value when every path agrees, else it is unknown; EXEC keeps the bounds of the path that falls through only when
//!   they include every bound at the branch (a thread that meets them all cannot be in a wave that took the branch), else nothing
//!   is known. A store inside the skipped region must itself imply every outstanding branch's bounds. No store after a
//!   reachable `s_endpgm` is guaranteed;
//! - a store of dimension 2D, 1D or 2D array, no packed address: it writes the whole texel (ISA, MIMG: for a write, "missing
//!   components get 0"), so its DMASK narrows nothing of the cover. `image_store_mip` names its level after the coordinates
//!   (ISA, MIMG: "2D x y lod"); a store whose level is a constant or a user SGPR proves the rectangle of that level.
//!   A 2D array store whose slice is `(workgroup id << k) + thread id` of a third axis (`Slice::Grid`) covers the layers 0..the
//!   extent of that axis, and the bounds the program names narrow it as they do a coordinate. A thread id alone or two axes
//!   mixed proves nothing.
//!
//! A store that does not meet all of these proves nothing: it is still a write (the ledger records it), and a read of the
//! texels it covers keeps the name it had. Nothing is guessed: a value the walk cannot name is unknown.
//!
//! [`dispatch_rects`] then answers, for one dispatch of a proved program, the rectangle of each layer and level its stores
//! overwrite. Cost: one analysis pass, a state of 128 + 256 registers copied at each branch and joined at its target,
//! with outstanding branch guards checked at candidate stores. Per dispatch a few integer operations per proven store.

use super::mipproof::{effect, Effect};
use rdna::analysis::Plan;
use rdna::{Enc, Ext, Inst};
use std::collections::BTreeMap;

pub const BRANCH: &str = "store_proof_branch";
pub const INDIRECT_JUMP: &str = "store_proof_indirect_jump";

pub(super) fn rects_cover(
    mut rects: impl Iterator<Item = super::images::CoverRect>,
    width: u32,
    height: u32,
) -> bool {
    let Some(first) = rects.next() else { return false };
    let covers = |(x, y, right, bottom)| x == 0 && y == 0 && right >= width && bottom >= height;
    if covers(first) { return true; }
    let Some(second) = rects.next() else { return false };
    let mut pieces: Vec<_> = [first, second].into_iter().chain(rects)
        .filter(|&(x, y, right, bottom)| x < right && y < bottom && x < width && y < height)
        .collect();
    pieces.sort_unstable_by_key(|&(x, _, _, _)| x);
    let mut rows = vec![0];
    for &(_, y, _, bottom) in &pieces {
        rows.push(y);
        if bottom < height { rows.push(bottom); }
    }
    rows.sort_unstable();
    rows.dedup();
    rows.into_iter().all(|row| {
        let mut edge = 0;
        for &(x, _, right, _) in pieces.iter().filter(|&&(_, y, _, bottom)| y <= row && row < bottom) {
            if x > edge { return false; }
            edge = edge.max(right);
            if edge >= width { return true; }
        }
        false
    })
}

/// Byte addressing relative to the bound buffer. None means that some
/// instruction of this access kind needs the full descriptor reach.
#[derive(Default)]
pub(super) struct BufferAccess {
    pub reads: Option<Vec<(u32, u32)>>,
    pub writes: Option<Vec<(u32, u32, bool)>>,
    pub grids: Vec<BufferGrid>,
    pub group_grids: Vec<BufferGroupGrid>,
}

#[derive(Clone, Copy)]
pub(super) struct BufferGrid {
    grid: StoreShape,
    formatted: bool,
}

impl BufferGrid {
    #[cfg(test)]
    pub(super) fn initializes(
        self, descriptor: crate::gpu::desc::Vsharp, byte_len: u64,
        user: &[u32], groups: [u32; 3], local: [u32; 3], whole: bool,
    ) -> bool {
        self.initialized_prefix(descriptor, byte_len, user, groups, local, whole) == Some(byte_len)
    }

    pub(super) fn initialized_prefix(
        self, descriptor: crate::gpu::desc::Vsharp, byte_len: u64,
        user: &[u32], groups: [u32; 3], local: [u32; 3], whole: bool,
    ) -> Option<u64> {
        let axis = usize::from(self.grid.x.axis);
        let format_ok = !self.formatted || rdna::format::gfx10(u16::from(descriptor.format))
            .is_some_and(|format| !format.block && format.components() == 1 && format.bytes() == 4);
        if !format_ok || descriptor.stride != 4 || descriptor.extent() < byte_len
            || !(0..3).all(|dim| dim == axis || (groups[dim] == 1 && local[dim] == 1))
        {
            return None;
        }
        let rects = dispatch_rects(&[self.grid], user, groups, local, whole, (0, 1));
        let [(_, _, (0, _, hi, _))] = rects.as_slice() else { return None };
        let bytes = u64::from((*hi).min(descriptor.index_limit())) * 4;
        (bytes != 0 && bytes <= byte_len).then_some(bytes)
    }
}

/// One store per workgroup at x + pitch * y + bias. The scalar loads
/// supplying pitch and bias are evaluated from the same block as the shader.
#[derive(Clone, Copy)]
pub(super) struct BufferGroupGrid {
    groups: GroupStoreShape,
    pitch: u32,
    bias: u32,
    formatted: bool,
}

impl BufferGroupGrid {
    pub(super) fn initializes(
        self, descriptor: crate::gpu::desc::Vsharp, byte_len: u64, block: &[u32],
        groups: [u32; 3], local: [u32; 3], wave64: bool, whole: bool,
    ) -> bool {
        let Some((_, _, width, height)) = self.groups.rect(groups, local, wave64, whole) else { return false };
        let format_ok = !self.formatted || rdna::format::gfx10(u16::from(descriptor.format))
            .is_some_and(|format| !format.block && format.components() == 1 && format.bytes() == 4);
        format_ok && descriptor.stride == 4 && descriptor.extent() >= byte_len
            && u64::from(descriptor.index_limit()) * 4 >= byte_len
            && block.get(self.bias as usize) == Some(&0)
            && block.get(self.pitch as usize) == Some(&width)
            && width.checked_mul(height).is_some_and(|words| u64::from(words) * 4 == byte_len)
    }
}

/// Check the counter reservation and the separate observations of stores
/// and reads. The counter proves the bounds of this append, not that each
/// of the reservations was actually filled.
pub(super) fn append_read_clips(
    list: super::compute::GuestRange, descriptor: crate::gpu::desc::Vsharp,
    begin: u32, end: u32, initialized: &[(u32, u32)], reachable: &[(u32, u32)],
) -> Option<Vec<super::compute::GuestRange>> {
    use super::ranges::{buffer_clips, record_clip};
    if descriptor.stride != 4 || begin > end || end > descriptor.index_limit()
        || u64::from(end) * 4 > list.len || list.base.checked_add(list.len).is_none()
    {
        return None;
    }
    let mut spans = Vec::new();
    for (&(first, last), store) in initialized.iter().map(|range| (range, true))
        .chain(reachable.iter().map(|range| (range, false)))
    {
        if first < begin || last > end { return None; }
        let bytes = record_clip(list, 4, descriptor.index_limit(), first, last)?;
        spans.push((bytes.base - list.base, bytes.len, store));
    }
    let initialized = buffer_clips(list, spans.iter().copied().filter(|&(_, _, store)| store))?;
    let reads = buffer_clips(list, spans.into_iter().filter(|&(_, _, store)| !store))?;
    let mut writer = 0;
    reads.into_iter().map(|(bytes, _)| {
        while let Some((available, _)) = initialized.get(writer)
            && available.base + available.len <= bytes.base
        {
            writer += 1;
        }
        let &(available, _) = initialized.get(writer)?;
        (available.base <= bytes.base && bytes.base + bytes.len <= available.base + available.len).then_some(bytes)
    }).collect()
}

/// Fixed raw accesses are independent of the values the shader processes.
/// A store can also initialize its bytes when it postdominates entry and
/// at least one lane stays live on every path to it.
pub(super) fn buffer_accesses(code: &[Inst], plan: &Plan, rsrc2: u32) -> Vec<BufferAccess> {
    let mut facts: Vec<_> = plan.resources.iter().map(|res| BufferAccess {
        reads: (res.kind == rdna::analysis::ResKind::Buffer && !res.atomic && !res.formatted && !res.scalar).then(Vec::new),
        writes: (res.kind == rdna::analysis::ResKind::Buffer && !res.atomic && !res.formatted).then(Vec::new),
        grids: Vec::new(),
        group_grids: Vec::new(),
    }).collect();
    for (index, ins) in code.iter().enumerate() {
        let Some(&(resource, _)) = plan.inst_res.get(&ins.pc) else { continue };
        let access = &mut facts[resource];
        let name = ins.base_name().unwrap_or("");
        let fixed = |width: &str| {
            let bytes = match width {
                "" => 4,
                "x2" => 8,
                "x3" => 12,
                "x4" => 16,
                _ => return None,
            };
            if ins.enc != Enc::Mubuf || ins.buf_idxen() || ins.buf_offen() || ins.buf_soffset() != 128 {
                return None;
            }
            Some((ins.buf_offset(), bytes))
        };
        if let Some(kind) = name.strip_prefix("buffer_load_dword")
            && let Some(span) = fixed(kind)
        {
            if let Some(reads) = &mut access.reads { reads.push(span); }
        } else if name.contains("load") || name.contains("atomic") || name.is_empty() {
            access.reads = None;
        }
        if let Some(kind) = name.strip_prefix("buffer_store_dword")
            && let Some((offset, len)) = fixed(kind)
        {
            if let Some(writes) = &mut access.writes {
                writes.push((offset, len, live_store_on_every_path(code, index)));
            }
        } else if name.contains("store") || name.contains("atomic") || name.is_empty() {
            access.writes = None;
        }
    }
    if code.iter().any(|ins| buffer_grid_store(ins).is_some()) {
        let group_loads = may_select_local_origin(code).then(|| rdna::translate::load_offsets(plan));
        let _ = walk_store_states(code, rsrc2, group_loads.is_some(), group_loads.as_deref().map(|loads| (plan, loads)), |ins, st, guards| {
            let Some(formatted) = buffer_grid_store(ins) else { return };
            let Some(&(res, None)) = plan.inst_res.get(&ins.pc) else { return };
            if plan.resources[res].atomic { return; }
            let index = st.vgpr[usize::from(ins.buf_vaddr())];
            if let (Sym::GroupIndex { x, y, bias, pitch }, [Guard::LocalOrigin(origin)]) = (index, guards)
                && x != y && st.exact_origin == Some(*origin)
            {
                facts[res].group_grids.push(BufferGroupGrid { groups: GroupStoreShape { x, y, origin: *origin }, pitch, bias, formatted });
            }
            let Sym::Aff(address) = index else { return };
            let Some((axis, shift)) = address.grid() else { return };
            let grid = StoreShape { x: Grid { axis, shift, bound: None }, y: None, slice: Slice::Plane, level: Level::Base };
            if let Some(grid) = narrowed(grid, guards) {
                facts[res].grids.push(BufferGrid { grid, formatted });
            }
        });
    }
    facts
}

fn buffer_grid_store(ins: &Inst) -> Option<bool> {
    if ins.enc != Enc::Mubuf || !ins.buf_idxen() || ins.buf_offen() || ins.buf_offset() != 0 || ins.buf_soffset() != 128 {
        return None;
    }
    match ins.base_name()? {
        "buffer_store_dword" => Some(false),
        "buffer_store_format_x" => Some(true),
        _ => None,
    }
}

fn live_store_on_every_path(code: &[Inst], store: usize) -> bool {
    // Only walk the prefix. A path that jumps past the store or back to
    // an earlier block cannot establish this particular overwrite.
    let mut reaches = vec![false; store + 1];
    reaches[store] = true;
    for (index, ins) in code[..store].iter().enumerate().rev() {
        let Some(name) = ins.name() else { continue };
        reaches[index] = if let Some(target) = ins.branch_target() {
            let taken = code[..=store].binary_search_by_key(&target, |ins| ins.pc).is_ok_and(|next| {
                next > index && reaches[next]
            });
            taken && (name == "s_branch" || reaches[index + 1])
        } else {
            let keeps_exec = match ins.enc {
                Enc::Smem if name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword") =>
                    usize::from(ins.sdst()) + smem_width(name) <= 126,
                Enc::Vop1 if name == "v_readfirstlane_b32" => ins.vdst() < rdna::OP_EXEC_LO,
                _ => !matches!(effect(ins), Effect::All),
            };
            keeps_exec && !ins.is_endpgm() && !matches!(name,
                "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64" | "s_trap" | "s_endpgm_saved" | "s_sethalt")
                && !name.contains("branch")
                && reaches[index + 1]
        };
    }
    reaches[0]
}

/// A limit on the threads representing consecutive output coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    Const(u32),
    /// User SGPR `n` (the dispatch's user data word `n`).
    User(u16),
    /// Only multiples of 2^k, stored at the coordinate divided by 2^k.
    Aligned(u32),
}

/// The coordinate `(workgroup id of `axis` << shift) + thread id of `axis`` of one image axis, and the bound that narrows its
/// threads (an exclusive upper bound or an aligned subset), if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub axis: u8,
    pub shift: u32,
    pub bound: Option<Bound>,
}

/// The slice a store writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slice {
    /// A plain 2D or 1D store: the view's one layer.
    Plane,
    /// An array store at this slice of the view.
    Const(u32),
    User(u16),
    /// The workgroup id of this axis (an array store whose slice is the group's own): layer `g` for every group `g` of the launch.
    Group(u8),
    /// The grid position `(workgroup id << shift) + thread id` of an axis the coordinates do not use: layer `j` for every `j` of
    /// its extent. Its bound narrows the layers as a coordinate's does.
    Grid(Grid),
}

/// The mip level a store writes, counted from the T#'s base level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// `image_store`: the base level.
    Base,
    /// `image_store_mip` at a constant level.
    Const(u32),
    /// `image_store_mip` at a level in user SGPR `n`.
    User(u16),
}

/// One store proved to overwrite the rectangle its grids name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreShape {
    pub x: Grid,
    /// None: a 1D store (one row).
    pub y: Option<Grid>,
    pub slice: Slice,
    pub level: Level,
}

/// A plain 2D store at two workgroup IDs by the unique local origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GroupStoreShape {
    x: u8,
    y: u8,
    origin: LocalIndex,
}

impl GroupStoreShape {
    pub(super) fn rect(
        self, groups: [u32; 3], local: [u32; 3], wave64: bool, whole_groups: bool,
    ) -> Option<(u32, u32, u32, u32)> {
        let (x, y) = (usize::from(self.x), usize::from(self.y));
        let unused = 3 - x - y;
        if !whole_groups || !wave64 || local.into_iter().try_fold(1u32, u32::checked_mul) != Some(64)
            || groups.contains(&0) || groups[unused] != 1 || !self.origin.valid(local)
        {
            return None;
        }
        Some((0, 0, groups[x], groups[y]))
    }
}

/// `tg * tg_mul + tid * tid_mul + add` of one axis's workgroup id and thread id (an absent term has a zero multiplier).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Aff {
    tg: Option<u8>,
    tg_mul: u32,
    tid: Option<u8>,
    tid_mul: u32,
    add: u32,
}

impl Aff {
    fn konst(add: u32) -> Aff {
        Aff { tg: None, tg_mul: 0, tid: None, tid_mul: 0, add }
    }
    fn tgid(axis: u8) -> Aff {
        Aff { tg: Some(axis), tg_mul: 1, ..Aff::konst(0) }
    }
    fn tid(axis: u8) -> Aff {
        Aff { tid: Some(axis), tid_mul: 1, ..Aff::konst(0) }
    }
    fn as_const(&self) -> Option<u32> {
        (self.tg.is_none() && self.tid.is_none()).then_some(self.add)
    }
    fn plus(self, o: Aff) -> Option<Aff> {
        let term = |a: Option<u8>, am: u32, b: Option<u8>, bm: u32| -> Option<(Option<u8>, u32)> {
            match (a, b) {
                (None, None) => Some((None, 0)),
                (Some(x), None) => Some((Some(x), am)),
                (None, Some(y)) => Some((Some(y), bm)),
                (Some(x), Some(y)) if x == y => Some((Some(x), am.checked_add(bm)?)),
                _ => None,
            }
        };
        let (tg, tg_mul) = term(self.tg, self.tg_mul, o.tg, o.tg_mul)?;
        let (tid, tid_mul) = term(self.tid, self.tid_mul, o.tid, o.tid_mul)?;
        Some(Aff { tg, tg_mul, tid, tid_mul, add: self.add.checked_add(o.add)? })
    }
    fn times(self, c: u32) -> Option<Aff> {
        if c == 0 {
            return Some(Aff::konst(0));
        }
        Some(Aff {
            tg: self.tg,
            tg_mul: self.tg_mul.checked_mul(c)?,
            tid: self.tid,
            tid_mul: self.tid_mul.checked_mul(c)?,
            add: self.add.checked_mul(c)?,
        })
    }
    fn shl(self, k: u32) -> Option<Aff> {
        if k >= 32 { None } else { self.times(1u32 << k) }
    }
    /// The coordinate `(tgid << shift) + tid` of one axis.
    fn grid(&self) -> Option<(u8, u32)> {
        match (self.tg, self.tid) {
            (Some(a), Some(b)) if a == b && self.tid_mul == 1 && self.add == 0 && self.tg_mul.is_power_of_two() => Some((a, self.tg_mul.trailing_zeros())),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sym {
    Unknown,
    User(u16),
    Aff(Aff),
    LocalIndex(LocalIndex),
    /// Low k bits of the exact (axis, group shift) grid.
    Masked(u8, u32, u32),
    /// Logical right shift of the same kind of grid.
    Quotient(u8, u32, u32),
    LoadWord(u32),
    GroupWithBias(u8, u32),
    GroupWithPitch(u8, u32),
    GroupIndex { x: u8, y: u8, bias: u32, pitch: u32 },
}

/// (local_id[outer] << shift) + local_id[inner], before any mutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LocalIndex {
    inner: u8,
    outer: u8,
    shift: u32,
}

impl LocalIndex {
    fn valid(self, local: [u32; 3]) -> bool {
        let (inner, outer) = (usize::from(self.inner), usize::from(self.outer));
        // A complete packed 2D grid in one logical wave. Its only zero is the local origin.
        local[3 - inner - outer] == 1 && 1u32.checked_shl(self.shift) == Some(local[inner])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guard {
    Grid(u8, u32, Bound),
    LocalOrigin(LocalIndex),
}

/// The threads known to be active: those whose coordinates meet every bound of `Some(guards)` (the empty list: every thread), or
/// None when no thread is known to be.
type Exec = Option<Vec<Guard>>;

/// What a scalar register pair (named by its first register) holds that the walk follows.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Pair {
    /// A compare's result: the threads active when it was made that met its bound (these bounds, with those of EXEC then).
    Mask(Vec<Guard>),
    /// The EXEC an `s_and_saveexec_b64` saved.
    Saved(Exec),
    NonOrigin(LocalIndex),
    Origin(LocalIndex),
}

fn constant(i: &Inst, code: u16) -> Option<u32> {
    match code {
        128..=192 => Some(u32::from(code - 128)),
        193..=208 => Some((-i32::from(code - 192)) as u32),
        rdna::OP_LITERAL => i.lit,
        _ => None,
    }
}

/// The address VGPR `k` of an image instruction (`Inst::mimg_addr_vgpr`).
fn addr(i: &Inst, k: u32) -> usize {
    i.mimg_addr_vgpr(k) as usize
}

fn union(a: &[Guard], b: &[Guard]) -> Vec<Guard> {
    let mut out = a.to_vec();
    for g in b {
        if !out.contains(g) {
            out.push(*g);
        }
    }
    out
}

#[derive(Clone)]
struct State {
    sgpr: Vec<Sym>,
    vgpr: Vec<Sym>,
    pairs: Vec<Option<Pair>>,
    /// A VGPR written while EXEC was not known to be every thread: it holds the value only for the threads that were active.
    dirty: Vec<bool>,
    exec: Exec,
    exact_origin: Option<LocalIndex>,
}

impl State {
    fn initial(rsrc2: u32) -> State {
        let user = (rsrc2 >> 1) & 0x1F;
        let mut sgpr = vec![Sym::Unknown; 128];
        for n in 0..user.min(106) {
            sgpr[n as usize] = Sym::User(n as u16);
        }
        let mut at = user as usize;
        for k in 0..3u8 {
            if rsrc2 & (1 << (7 + k)) != 0 {
                if at < 106 {
                    sgpr[at] = Sym::Aff(Aff::tgid(k));
                }
                at += 1;
            }
        }
        let mut vgpr = vec![Sym::Unknown; 256];
        for k in 0..=((rsrc2 >> 11) & 3).min(2) {
            vgpr[k as usize] = Sym::Aff(Aff::tid(k as u8));
        }
        State { sgpr, vgpr, pairs: vec![None; 128], dirty: vec![false; 256], exec: Some(Vec::new()), exact_origin: None }
    }

    fn forget_all(&mut self) {
        self.sgpr.iter_mut().for_each(|s| *s = Sym::Unknown);
        self.vgpr.iter_mut().for_each(|s| *s = Sym::Unknown);
        self.pairs.iter_mut().for_each(|m| *m = None);
        self.dirty.iter_mut().for_each(|d| *d = false);
        self.exec = None;
        self.exact_origin = None;
    }

    fn forget_sgprs(&mut self, lo: usize, n: usize) {
        for r in lo.saturating_sub(1)..(lo + n).min(128) {
            if r >= lo {
                self.sgpr[r] = Sym::Unknown;
            }
            self.pairs[r] = None;
        }
    }

    fn forget_vgprs(&mut self, lo: usize, n: usize) {
        for r in lo..(lo + n).min(256) {
            self.vgpr[r] = Sym::Unknown;
            self.dirty[r] = false;
        }
    }

    fn set_vgpr(&mut self, r: usize, v: Sym) {
        if r < 256 {
            self.vgpr[r] = v;
            self.dirty[r] = self.exec.as_ref().map_or(true, |g| !g.is_empty());
        }
    }

    /// EXEC is written to something that is not a narrowing of what it was: a thread active after may not have been active at
    /// the write of a register that was written while EXEC was narrower.
    fn set_exec(&mut self, exec: Exec) {
        for r in 0..256 {
            if self.dirty[r] {
                self.vgpr[r] = Sym::Unknown;
                self.dirty[r] = false;
            }
        }
        self.exec = exec;
        self.exact_origin = None;
    }

    /// EXEC is narrowed by a mask whose bounds are `with` (None: by something not known).
    fn narrow(&mut self, with: Option<&[Guard]>) {
        self.exact_origin = None;
        self.exec = match (self.exec.take(), with) {
            (Some(now), Some(w)) => Some(union(&now, w)),
            _ => None,
        };
    }

    fn value(&self, i: &Inst, code: u16) -> Sym {
        match code {
            0..=105 => self.sgpr[code as usize],
            128..=192 | 193..=208 | rdna::OP_LITERAL => constant(i, code).map_or(Sym::Unknown, |c| Sym::Aff(Aff::konst(c))),
            c if c >= rdna::OP_VGPR0 => self.vgpr.get((c - rdna::OP_VGPR0) as usize).copied().unwrap_or(Sym::Unknown),
            _ => Sym::Unknown,
        }
    }

    fn aff(&self, i: &Inst, code: u16) -> Option<Aff> {
        match self.value(i, code) {
            Sym::Aff(a) => Some(a),
            _ => None,
        }
    }

    /// The join of the state a path falls through with (`self`) and the state at a branch to the same place (`taken`).
    fn join(&mut self, taken: &State) {
        self.join_regs(taken);
        self.exact_origin = None;
        // A wave takes the branch only when no thread is active at it, so no thread that meets every bound there is in it; the
        // threads known active after the fall-through meet them all (and so are not in a wave that took it) only when the bounds
        // there include the bounds at the branch.
        self.exec = match (self.exec.take(), &taken.exec) {
            (Some(f), Some(b)) if b.iter().all(|g| f.contains(g)) => Some(f),
            _ => None,
        };
    }

    /// The join of the states at two branches to the same place: a thread that meets the bounds of both is in no wave that took
    /// either.
    fn join_branches(&mut self, other: &State) {
        self.join_regs(other);
        self.exact_origin = None;
        self.exec = match (self.exec.take(), &other.exec) {
            (Some(a), Some(b)) => Some(union(&a, b)),
            _ => None,
        };
    }

    fn join_regs(&mut self, taken: &State) {
        for r in 0..self.sgpr.len() {
            if self.sgpr[r] != taken.sgpr[r] {
                self.sgpr[r] = Sym::Unknown;
            }
            if self.pairs[r] != taken.pairs[r] {
                self.pairs[r] = None;
            }
        }
        for r in 0..self.vgpr.len() {
            if self.vgpr[r] != taken.vgpr[r] {
                self.vgpr[r] = Sym::Unknown;
            }
            self.dirty[r] |= taken.dirty[r];
        }
    }
}

fn plain_vop3(i: &Inst) -> bool {
    i.enc != Enc::Vop3 || (i.vop3_abs() == 0 && i.vop3_neg() == 0 && !i.vop3_clamp() && i.vop3_omod() == 0 && i.vop3_opsel() == 0)
}

fn bound_of(s: Sym) -> Option<Bound> {
    match s {
        Sym::Aff(a) => a.as_const().map(Bound::Const),
        Sym::User(n) => Some(Bound::User(n)),
        Sym::Unknown | Sym::LocalIndex(_) | Sym::Masked(..) | Sym::Quotient(..)
        | Sym::LoadWord(_) | Sym::GroupWithBias(..) | Sym::GroupWithPitch(..) | Sym::GroupIndex { .. } => None,
    }
}

/// How many VGPRs an instruction writes from its destination: what the walk must forget of it. A conservative count where the
/// instruction's result width is not by its name (a name not read is as wide as the widest).
pub(super) fn vgprs_written(i: &Inst, name: &str) -> usize {
    match i.enc {
        Enc::Sopp | Enc::Sopc | Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Smem | Enc::Vopc => 0,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => {
            // A compare writes scalar registers only.
            if name.starts_with("v_cmp") {
                0
            } else if name.contains("qsad") {
                4
            } else if name.contains("64") {
                2
            } else {
                1
            }
        }
        Enc::Ds => {
            // The loads and the atomics that return (ISA, DS): one dword by their size, two for the paired forms and 64 bit,
            // three and four for the wide forms. Stores write none.
            if name.starts_with("ds_write") || name.starts_with("ds_store") {
                return 0;
            }
            let wide = if name.contains("b128") {
                4
            } else if name.contains("b96") {
                3
            } else if name.contains("64") {
                2
            } else if name.contains("32") || name.contains("16") || name.contains("u8") || name.contains("i8") || name.contains("b8") {
                1
            } else {
                return 8;
            };
            let pair = name.contains("read2") || name.contains("ld2") || name.contains("wrxchg2");
            if pair { 2 * wide } else { wide }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            if name.contains("_store") {
                return 0;
            }
            let comps = if name.ends_with("xyzw") || name.ends_with("x4") {
                4
            } else if name.ends_with("xyz") || name.ends_with("x3") {
                3
            } else if name.ends_with("xy") || name.ends_with("x2") {
                2
            } else {
                1
            };
            // The status dword of tfe (word 1 bit 23, "TFE [55]").
            comps + rdna::bits(i.w1, 23, 1) as usize
        }
        Enc::Mimg => {
            if name.starts_with("image_store") {
                return 0;
            }
            let comps = if name.starts_with("image_gather4") { 4 } else { (i.mimg_dmask().count_ones() as usize).max(1) };
            // Plus the status dwords of tfe and lwe (word 0 bits 16 and 17, "TFE [16]", "LWE [17]").
            comps + rdna::bits(i.w0, 16, 2).count_ones() as usize
        }
        Enc::Flat | Enc::Global | Enc::Scratch => {
            if name.contains("_store") {
                0
            } else if name.ends_with("x4") {
                4
            } else if name.ends_with("x3") {
                3
            } else if name.ends_with("x2") {
                2
            } else {
                1
            }
        }
        _ => 8,
    }
}

/// The stores of `insts` to image resource `res` of `plan` that overwrite a rectangle of the launch, for a program run with
/// COMPUTE_PGM_RSRC2 `rsrc2`; an error when the code's control flow is not one the walk can follow at all.
pub fn prove(insts: &[Inst], plan: &Plan, res: usize, rsrc2: u32) -> Result<Vec<StoreShape>, &'static str> {
    prove_with_groups(insts, plan, res, rsrc2, None)
}

/// A guarded 3D store whose two EXEC masks partition the in-bounds lanes.
/// Scalar bounds refer to words in the actual dispatch block.
#[derive(Debug)]
pub(super) struct BoundedVolume {
    pub resource: usize,
    local: [u32; 3],
    bounds: [usize; 3],
    iterations: Option<(usize, usize, usize)>,
}

impl BoundedVolume {
    pub(super) fn covers(&self, block: &[u32], groups: [u32; 3], local: [u32; 3], extent: [u32; 3]) -> bool {
        self.local == local && !extent.contains(&0)
            && (0..3).all(|axis| {
                block.get(self.bounds[axis]) == Some(&extent[axis])
                    && groups[axis].checked_mul(local[axis]).is_some_and(|launched| launched >= extent[axis])
            })
            && self.iterations.is_none_or(|(word, setup, body)| {
                // Leave room for the straight-line prefix and the compare on
                // loop exit even in a build with the translator watchdog.
                block.get(word).and_then(|&count| (count as usize).checked_mul(body))
                    .and_then(|cost| setup.checked_add(cost))
                    .is_some_and(|cost| cost < rdna::translate::loop_limit() as usize)
            })
    }
}

/// Prove this structured form by instruction effects. The bounds clamp the
/// grid before either arm, so excess groups (including Z) add no stores.
/// A single unsigned counted loop may precede the partition. Its limit is
/// the uploaded scalar word, and its body preserves both EXEC and the grid.
pub(super) fn prove_bounded_volume(code: &[Inst], plan: &Plan, rsrc2: u32) -> Option<BoundedVolume> {
    let user = ((rsrc2 >> 1) & 31) as u16;
    if rsrc2 >> 7 & 7 != 7 || rsrc2 >> 11 & 3 < 1 || code.len() >= rdna::translate::loop_limit() as usize {
        return None;
    }
    let source_word = |i: &Inst, word: u32| {
        let k = *plan.inst_load.get(&i.pc)?;
        let load = plan.loads.get(k)?;
        (word < load.dwords).then(|| (rdna::translate::load_offsets(plan)[k] + word) as usize)
    };
    let first = code.iter().take_while(|i| i.name() == Some("s_inst_prefetch")).count();
    let mut grid = [0u16; 3];
    let mut local = [1; 3];
    let state = State::initial(rsrc2);
    for i in code.get(first..first + 2)? {
        if i.enc != Enc::Vop3 || i.name()? != "v_lshl_add_u32" || !plain_vop3(i) {
            return None;
        }
        let axis = usize::from(i.src(0).checked_sub(user)?);
        if axis >= 2 || local[axis] != 1 || i.src(2) != rdna::OP_VGPR0 + axis as u16
            || i.vdst() != axis as u16 || i.src(1) == 128 || !matches!(state.value(i, i.src(0)), Sym::Aff(_))
        {
            return None;
        }
        local[axis] = 1u32.checked_shl(constant(i, i.src(1))?)?;
        grid[axis] = i.vdst();
    }
    if local[..2].contains(&1) || grid[0] == grid[1] || grid[..2].contains(&2) {
        return None;
    }
    grid[2] = 2;
    let z = user + 2;
    let prefix = code.get(first + 2..first + 14)?;
    let [ptr, wait1, xy, depth, wait2, cmp_z, cmp_y, cmp_x, select, or, nor, mask] = prefix else { return None };
    let exec = rdna::OP_EXEC_LO;
    let vcc = rdna::OP_VCC_LO;
    let scalar = |i: &Inst, name, dst, a, b| {
        i.name() == Some(name) && i.sdst() == dst && i.ssrc0() == a && i.ssrc1() == b
    };
    if ptr.name()? != "s_load_dwordx2" || !matches!(wait1.name()?, "s_waitcnt")
        || xy.name()? != "s_load_dwordx2" || depth.name()? != "s_load_dword"
        || xy.smem_sbase() != ptr.sdst() || depth.smem_sbase() != ptr.sdst()
        || wait2.name()? != "s_waitcnt" || [ptr, xy, depth].iter().any(|i| {
            (i.sdst()..i.sdst() + smem_width(i.name().unwrap_or("")) as u16).contains(&z)
        })
        || xy.sdst() % 2 != 0 || xy.sdst() + 1 >= vcc || depth.sdst() != vcc
        || cmp_z.name()? != "s_cmp_ge_u32" || cmp_z.ssrc0() != z || cmp_z.ssrc1() != vcc
        || cmp_y.name()? != "v_cmp_le_u32" || cmp_y.ext != Ext::None
        || cmp_y.src(0) != xy.sdst() + 1 || cmp_y.src(1) != rdna::OP_VGPR0 + grid[1]
        || cmp_x.name()? != "v_cmp_le_u32"
        || cmp_x.src(1) != rdna::OP_VGPR0 + grid[0] || cmp_x.sdwa_sdst() != Some(xy.sdst())
        // Full unsigned dword sources, with an explicit scalar mask target.
        || !matches!(cmp_x.ext, Ext::Sdwa(w) if w & 0xff == u32::from(xy.sdst()) && w & !0x7fff == 0x06868000)
        || !scalar(select, "s_cselect_b64", select.sdst(), exec, 128)
        || select.sdst() % 2 != 0 || select.sdst() + 1 >= vcc
        || [z, xy.sdst(), xy.sdst() + 1].iter().any(|&s| (select.sdst()..select.sdst() + 2).contains(&s))
        || !scalar(or, "s_or_b64", vcc, vcc, select.sdst())
        || !scalar(nor, "s_nor_b64", vcc, xy.sdst(), vcc)
        || mask.name()? != "s_mov_b64" || mask.sdst() != exec || mask.ssrc0() != vcc
    {
        return None;
    }
    let guard = code.get(first + 14)?;
    let exit = code.last()?;
    if guard.name()? != "s_cbranch_execz" || guard.branch_target()? != exit.pc || !exit.is_endpgm() {
        return None;
    }
    let bounds = [source_word(xy, 0)?, source_word(xy, 1)?, source_word(depth, 0)?];
    let body = code.get(first + 15..)?;
    let store = body.iter().position(|i| i.name() == Some("image_store") && i.mimg_dim() == 2)?;
    let [split, skip_first, paint, a, complement, skip_second, b] = body.get(store.checked_sub(3)?..store + 4)? else { return None };
    let r = plan.inst_res.get(&a.pc)?.0;
    let resource = plan.resources.get(r)?;
    let saved = complement.ssrc0();
    // A size or LOD query on the image is no read of its texels (`reads_texels_of`): a generator that asks its own size is still a store-only volume.
    let uses = super::images::image_uses(code, plan).get(r).copied().unwrap_or_default();
    if resource.kind != rdna::analysis::ResKind::Image || !resource.written
        || super::compute::dispatch_seal::reads_texels_of(resource, &uses)
        || !matches!(split.enc, Enc::Vopc) || split.name()? != "v_cmpx_lt_u32" || split.ext != Ext::None
        || skip_first.name()? != "s_cbranch_execz" || skip_first.branch_target()? != complement.pc
        || !scalar(complement, "s_andn2_b64", exec, saved, exec) || saved != vcc
        || skip_second.name()? != "s_cbranch_execz" || skip_second.branch_target()? != exit.pc
        || a.mimg_srsrc() != b.mimg_srsrc() || a.mimg_srsrc() + 8 > vcc
        || [a, b].iter().any(|i| {
            i.name() != Some("image_store") || i.mimg_dim() != 2 || i.mimg_a16()
                || i.mimg_dmask() != 1 || i.w0 & (3 << 16) != 0
                || plan.inst_res.get(&i.pc).copied() != Some((r, None))
                || (0..3).any(|axis| i.mimg_addr_vgpr(axis) != u32::from(grid[axis as usize]))
        })
    {
        return None;
    }
    let before_split = &body[..store - 3];
    let save = before_split.iter().rposition(|i|
        i.name() == Some("s_mov_b64") && i.sdst() == saved && i.ssrc0() == exec)?;
    let z_move = before_split.get(save.checked_sub(1)?)?;
    if z_move.name()? != "v_mov_b32" || z_move.ext != Ext::None
        || z_move.vdst() != grid[2] || z_move.src(0) != z
    {
        return None;
    }
    let safe = |i: &Inst, protected: &[u16], z_live: bool| {
        volume_instruction_preserves(i, protected, if z_live { Some(z) } else { None })
    };
    if paint.name()? != "v_mov_b32" || !safe(paint, &grid, false) || !before_split[save + 1..].iter().all(|i| safe(i, &grid, false)
        && i.enc != Enc::Vopc && i.enc != Enc::Sop1 && i.enc != Enc::Sop2 && i.enc != Enc::Smem
        && !i.is_vop3b())
    {
        return None;
    }
    let setup = &before_split[..save - 1];
    let mut iterations = None;
    if let Some(back) = setup.iter().position(|i| i.name() == Some("s_branch")) {
        let target = setup[back].branch_target()?;
        let start = setup[..back].binary_search_by_key(&target, |i| i.pc).ok()?;
        let cmp = start + setup[start..back].iter().take_while(|i| i.name() == Some("s_waitcnt")).count();
        let test = setup.get(cmp)?;
        let leave = setup.get(cmp + 1)?;
        let after = before_split.get(back + 1)?;
        let (counter, limit) = (test.ssrc0(), test.ssrc1());
        if start >= back || cmp + 1 >= back || counter == limit || counter == z || limit == z
            || test.name()? != "s_cmp_lt_u32" || leave.name()? != "s_cbranch_scc0"
            || leave.branch_target()? != after.pc || counter >= vcc || limit >= vcc
        {
            return None;
        }
        let load = setup[..start].iter().rposition(|i| i.name() == Some("s_load_dword") && i.sdst() == limit)?;
        let zero = setup[..start].iter().rposition(|i| i.name() == Some("s_mov_b32") && i.sdst() == counter && i.ssrc0() == 128)?;
        for (at, i) in setup.iter().enumerate() {
            if at == cmp + 1 || at == back {
                continue;
            }
            if !safe(i, &grid[..2], true)
                || (at > zero && scalar_destination(i).is_some_and(|(lo, hi)| lo <= counter && counter < hi)
                    && !(at > cmp + 1 && at < back && scalar(i, "s_add_i32", counter, counter, 129)))
                || (at > load && scalar_destination(i).is_some_and(|(lo, hi)| lo <= limit && limit < hi))
            {
                return None;
            }
        }
        if setup[cmp + 2..back].iter().filter(|i| scalar(i, "s_add_i32", counter, counter, 129)).count() != 1 {
            return None;
        }
        iterations = Some((source_word(&setup[load], 0)?, first + 15 + store + 4, back - start + 1));
    } else if !setup.iter().all(|i| safe(i, &grid[..2], true)) {
        return None;
    }
    Some(BoundedVolume { resource: r, local, bounds, iterations })
}

fn scalar_destination(i: &Inst) -> Option<(u16, u16)> {
    let name = i.base_name()?;
    let (lo, width) = match i.enc {
        Enc::Smem => (i.sdst(), smem_width(name) as u16),
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => (i.sdst(), if name.ends_with("_b64") { 2 } else { 1 }),
        Enc::Vopc => (i.sdwa_sdst().unwrap_or(rdna::OP_VCC_LO), 2),
        Enc::Vop3 if name.starts_with("v_cmp") => (i.vdst(), 2),
        Enc::Vop3 if i.is_vop3b() => (i.vop3_sdst(), 2),
        _ => return None,
    };
    Some((lo, lo + width))
}

fn volume_instruction_preserves(i: &Inst, grid: &[u16], z: Option<u16>) -> bool {
    let Some(name) = i.base_name() else { return false };
    let known = match i.enc {
        Enc::Sopp => matches!(name, "s_waitcnt" | "s_nop"),
        Enc::Sopc => matches!(name, "s_cmp_lt_u32"),
        Enc::Sop1 => name == "s_mov_b32",
        Enc::Sop2 => matches!(name, "s_lshl_b32" | "s_add_i32" | "s_mul_i32" | "s_and_b64" | "s_or_b64"),
        Enc::Smem => name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword"),
        Enc::Vopc | Enc::Vop3 if name.starts_with("v_cmp") => !name.starts_with("v_cmpx"),
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 => !i.is_vop3b() && matches!(name,
            "v_mov_b32" | "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_log_f32" | "v_exp_f32" | "v_rcp_f32"
            | "v_mad_f32" | "v_mac_f32" | "v_add_f32" | "v_mul_f32" | "v_sub_f32" | "v_subrev_f32"
            | "v_min_f32" | "v_max_f32" | "v_min3_f32" | "v_max3_f32" | "v_cndmask_b32"
            | "v_and_b32" | "v_xor_b32" | "v_or_b32" | "v_add_u32" | "v_add_nc_u32"),
        Enc::Mubuf => name == "buffer_atomic_add",
        _ => false,
    };
    known && !scalar_destination(i).is_some_and(|(lo, hi)| {
        hi > rdna::OP_EXEC_LO || z.is_some_and(|z| lo <= z && z < hi)
    }) && !grid.iter().any(|&r| {
        let dst = i.vdst();
        dst <= r && usize::from(r - dst) < vgprs_written(i, name)
    })
}

pub(super) fn may_select_local_origin(insts: &[Inst]) -> bool {
    insts.iter().any(|i| i.enc == Enc::Vopc && origin_compare(i).is_some()
        && i.base_name() == Some("v_cmp_lg_u32"))
}

pub(super) fn prove_with_groups(
    insts: &[Inst], plan: &Plan, res: usize, rsrc2: u32, mut group_shapes: Option<&mut Vec<GroupStoreShape>>,
) -> Result<Vec<StoreShape>, &'static str> {
    let mut shapes = Vec::new();
    walk_store_states(insts, rsrc2, group_shapes.is_some(), None, |i, st, guards| {
        let name = i.base_name().unwrap_or("");
        if i.enc == Enc::Mimg && matches!(name, "image_store" | "image_store_mip")
            && plan.inst_res.get(&i.pc).is_some_and(|&(r, _)| r == res)
        {
            if let Some(shape) = store_shape(i, name, st).and_then(|shape| narrowed(shape, guards)) {
                shapes.push(shape);
            }
            if name == "image_store" && let Some(group_shapes) = group_shapes.as_deref_mut()
                && let Some(shape) = group_store_shape(i, st, guards)
            {
                group_shapes.push(shape);
            }
        }
    })?;
    Ok(shapes)
}

fn walk_store_states(
    insts: &[Inst], rsrc2: u32, groups: bool, group_loads: Option<(&Plan, &[u32])>,
    mut visit: impl FnMut(&Inst, &State, &[Guard]),
) -> Result<(), &'static str> {
    for i in insts {
        let name = i.name().unwrap_or("");
        if matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64") {
            return Err(INDIRECT_JUMP);
        }
        if let Some(t) = i.branch_target() {
            if name != "s_cbranch_execz" || t <= i.pc {
                return Err(BRANCH);
            }
        }
    }
    let mut st = State::initial(rsrc2);
    // The states at the branches to each forward target, joined.
    let mut pending: BTreeMap<u32, State> = BTreeMap::new();
    for i in insts {
        if let Some(taken) = pending.remove(&i.pc) {
            st.join(&taken);
        }
        let name = i.base_name().unwrap_or("");
        if i.is_endpgm() {
            // A wave that fell through to this exit cannot reach a later restore.
            break;
        }
        if let Some(t) = i.branch_target() {
            // The forward `s_cbranch_execz`: skips code only when no thread is active.
            match pending.get_mut(&t) {
                Some(p) => p.join_branches(&st),
                None => {
                    pending.insert(t, st.clone());
                }
            }
            continue;
        }
        if group_loads.is_some_and(|(plan, slots)| group_buffer_rule(i, name, &mut st, plan, slots))
            || (groups && group_rule(i, name, &mut st))
            || scalar_or_vector_rule(i, name, &mut st)
        {
            continue;
        }
        if matches!(i.enc, Enc::Mimg | Enc::Mubuf)
            && let Some(guards) = st.exec.as_deref()
        {
            // A restore inside a skipped region cannot reactivate a wave that jumped over the store.
            // Each witness lane must have been active at every branch still spanning this store.
            let reached = pending.values().all(|branch| {
                branch.exec.as_ref().is_some_and(|bounds| bounds.iter().all(|g| guards.contains(g)))
            });
            if reached {
                visit(i, &st, guards);
            }
        }
        // What the instruction may have written.
        let hits_exec = if i.enc == Enc::Smem { name.is_empty() || (i.sdst() <= 127 && usize::from(i.sdst()) + smem_width(name) > 126) } else { effect(i) == Effect::All };
        if hits_exec {
            st.forget_all();
        } else {
            let n = vgprs_written(i, name);
            st.forget_vgprs(i.vdst() as usize, n);
        }
        match i.enc {
            Enc::Sop1 | Enc::Sop2 | Enc::Sopk => st.forget_sgprs(i.sdst() as usize, 2),
            Enc::Smem => st.forget_sgprs(i.sdst() as usize, smem_width(name)),
            Enc::Vopc => {
                st.forget_sgprs(rdna::OP_VCC_LO as usize, 2);
                if let Some(d) = i.sdwa_sdst() {
                    st.forget_sgprs(d as usize, 2);
                }
            }
            Enc::Vop3 if name.starts_with("v_cmp") => st.forget_sgprs(i.vdst() as usize, 2),
            Enc::Vop3 if i.is_vop3b() => st.forget_sgprs(i.vop3_sdst() as usize, 2),
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => st.forget_sgprs(rdna::OP_VCC_LO as usize, 2),
            _ => {}
        }
        if name.starts_with("v_swap") || name.contains("movrel") || name.contains("lane") {
            st.forget_all();
        }
    }
    Ok(())
}

fn group_buffer_rule(i: &Inst, name: &str, st: &mut State, plan: &Plan, slots: &[u32]) -> bool {
    match (i.enc, name) {
        (Enc::Smem, "s_load_dword" | "s_load_dwordx2") => {
            let Some(&load) = plan.inst_load.get(&i.pc) else { return false };
            let dest = usize::from(i.sdst());
            let count = smem_width(name);
            if dest + count > usize::from(rdna::OP_VCC_HI) + 1 || plan.loads[load].dwords != count as u32 {
                return false;
            }
            st.forget_sgprs(dest, count);
            for word in 0..count {
                st.sgpr[dest + word] = Sym::LoadWord(slots[load] + word as u32);
            }
        }
        (Enc::Sop2, "s_add_i32" | "s_add_u32" | "s_mul_i32") if i.sdst() <= rdna::OP_VCC_HI => {
            let src = |operand: u16| st.sgpr.get(usize::from(operand)).copied().unwrap_or(Sym::Unknown);
            let (a, b) = (src(i.ssrc0()), src(i.ssrc1()));
            let (Sym::Aff(group), Sym::LoadWord(slot)) =
                (if matches!(a, Sym::LoadWord(_)) { (b, a) } else { (a, b) }) else { return false };
            let Aff { tg: Some(axis), tg_mul: 1, tid: None, add: 0, .. } = group else { return false };
            let dest = usize::from(i.sdst());
            st.forget_sgprs(dest, 1);
            st.sgpr[dest] = if name == "s_mul_i32" { Sym::GroupWithPitch(axis, slot) } else { Sym::GroupWithBias(axis, slot) };
        }
        (Enc::Vop3, "v_bcnt_u32_b32") if !i.is_vop3b() => {
            // The bit count writes only its VGPR. It cannot change the
            // scalar halves that carry the group coordinates.
            st.forget_vgprs(usize::from(i.vdst()), 1);
        }
        (Enc::Vop2, "v_add_u32" | "v_add_nc_u32") => {
            let Ext::Sdwa(ext) = i.ext else { return false };
            // Two scalar sources and a full unmodified dword in each field.
            if ext >> 8 != 0x86_86_06 {
                return false;
            }
            let a = st.sgpr.get((ext & 0xff) as usize).copied().unwrap_or(Sym::Unknown);
            let b = st.sgpr.get(rdna::bits(i.w0, 9, 8) as usize).copied().unwrap_or(Sym::Unknown);
            let (Sym::GroupWithBias(x, bias), Sym::GroupWithPitch(y, pitch)) =
                (if matches!(a, Sym::GroupWithPitch(..)) { (b, a) } else { (a, b) }) else { return false };
            st.set_vgpr(usize::from(i.vdst()), Sym::GroupIndex { x, y, bias, pitch });
        }
        _ => return false,
    }
    true
}

/// The registers a scalar memory load writes (ISA, SMEM: `s_load_dword`, `x2`, `x4`, `x8`, `x16` dwords); a name not read is as
/// wide as the widest.
pub(super) fn smem_width(name: &str) -> usize {
    if name.ends_with("dwordx16") {
        16
    } else if name.ends_with("dwordx8") {
        8
    } else if name.ends_with("dwordx4") {
        4
    } else if name.ends_with("dwordx2") {
        2
    } else if name.ends_with("dword") {
        1
    } else {
        16
    }
}

/// Follow the local index and exact mask of a group-coordinate store.
fn group_rule(i: &Inst, name: &str, st: &mut State) -> bool {
    let d = usize::from(i.sdst());
    let s = usize::from(i.ssrc0());
    match (i.enc, name) {
        (Enc::Vop3, "v_lshl_add_u32") if plain_vop3(i) => {
            let local = |code| match st.aff(i, code)? {
                Aff { tg: None, tid: Some(axis), tid_mul: 1, add: 0, .. } => Some(axis),
                _ => None,
            };
            let (Some(outer), Some(inner), Some(shift)) = (
                local(i.src(0)), local(i.src(2)), st.aff(i, i.src(1)).and_then(|a| a.as_const()),
            ) else { return false };
            if inner == outer || shift >= 32 {
                return false;
            }
            st.set_vgpr(usize::from(i.vdst()), Sym::LocalIndex(LocalIndex { inner, outer, shift }));
        }
        (Enc::Vopc, "v_cmp_lg_u32") => {
            let Some(dst) = origin_compare(i) else { return false };
            if !st.exec.as_ref().is_some_and(Vec::is_empty) {
                return false;
            }
            let Sym::LocalIndex(index) = st.value(i, i.src(1)) else { return false };
            st.forget_sgprs(dst, 2);
            st.pairs[dst] = Some(Pair::NonOrigin(index));
        }
        (Enc::Sop1, "s_not_b64") if d < 126 && d % 2 == 0 && s < 126 => {
            let Some(Pair::NonOrigin(index)) = st.pairs[s] else { return false };
            st.forget_sgprs(d, 2);
            st.pairs[d] = Some(Pair::Origin(index));
        }
        (Enc::Sop1, "s_orn2_saveexec_b64") if s == usize::from(rdna::OP_EXEC_LO) && d < 126 && d % 2 == 0 => {
            let saved = st.exec.clone();
            st.forget_sgprs(d, 2);
            st.pairs[d] = Some(Pair::Saved(saved));
            // EXEC | !EXEC. Discard values written under a narrower mask.
            st.set_exec(Some(Vec::new()));
        }
        (Enc::Vop2, "v_max_f32" | "v_cndmask_b32") => {
            st.forget_vgprs(usize::from(i.vdst()), 1);
        }
        _ => return false,
    }
    true
}

/// Whole dword sources without value modifiers: scalar inline zero and an unmodified VGPR.
fn origin_compare(i: &Inst) -> Option<usize> {
    let (Ext::Sdwa(modifier), Some(dst)) = (i.ext, i.sdwa_sdst()) else { return None };
    (modifier & 0xffff_00ff == 0x0686_0080 && dst < 126 && dst % 2 == 0).then_some(usize::from(dst))
}

fn group_store_shape(i: &Inst, st: &State, guards: &[Guard]) -> Option<GroupStoreShape> {
    let [Guard::LocalOrigin(origin)] = guards else { return None };
    if st.exact_origin != Some(*origin) || i.mimg_dim() != 1 || i.mimg_a16() || i.mimg_d16()
        || i.mimg_dmask() == 0 || rdna::bits(i.w0, 16, 2) != 0
    {
        return None;
    }
    let group = |k| match st.vgpr.get(addr(i, k))? {
        Sym::Aff(a) if a.tid.is_none() && a.tg_mul == 1 && a.add == 0 => a.tg,
        _ => None,
    };
    let (x, y) = (group(0)?, group(1)?);
    (x != y).then_some(GroupStoreShape { x, y, origin: *origin })
}

/// The instructions the walk has a rule for (values, compares, EXEC). Returns whether it handled `i` (nothing more to forget).
fn scalar_or_vector_rule(i: &Inst, name: &str, st: &mut State) -> bool {
    let vdst = i.vdst() as usize;
    let vop = |e: Enc| matches!(e, Enc::Vop2 | Enc::Vop3);
    match (i.enc, name) {
        (Enc::Vop1 | Enc::Vop3, "v_mov_b32") if plain_vop3(i) && i.ext == Ext::None => {
            let v = st.value(i, i.src(0));
            st.set_vgpr(vdst, v);
            true
        }
        (e, "v_add_u32" | "v_add_nc_u32") if vop(e) && plain_vop3(i) && i.ext == Ext::None => {
            let v = st.aff(i, i.src(0)).zip(st.aff(i, i.src(1))).and_then(|(a, b)| a.plus(b));
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Vop3, "v_add3_u32") if plain_vop3(i) => {
            let v = (|| st.aff(i, i.src(0))?.plus(st.aff(i, i.src(1))?)?.plus(st.aff(i, i.src(2))?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        // Use only unmodified lanes and a constant first operand. Track the grid,
        // never the register number, so a clobber or disagreement at a join loses it.
        (Enc::Vop2, "v_and_b32" | "v_lshrrev_b32") if i.ext == Ext::None => {
            let v = (|| {
                let (axis, shift) = st.aff(i, i.src(1))?.grid()?;
                let c = constant(i, i.src(0))?;
                match name {
                    "v_and_b32" if c != 0 && c.checked_add(1)?.is_power_of_two() => Some(Sym::Masked(axis, shift, c.trailing_ones())),
                    "v_lshrrev_b32" if (1..32).contains(&c) => Some(Sym::Quotient(axis, shift, c)),
                    _ => None,
                }
            })();
            st.set_vgpr(vdst, v.unwrap_or(Sym::Unknown));
            true
        }
        // Both lane permutes have a single VGPR destination and no scalar result.
        // Its data is unknown. Preserve unrelated coordinates and the active mask.
        (Enc::Vop3, "v_permlane16_b32" | "v_permlanex16_b32") => {
            st.forget_vgprs(vdst, 1);
            true
        }
        (Enc::Vop3, "v_readlane_b32") if i.vdst() <= rdna::OP_VCC_HI => {
            // The scalar destination may be either half of a tracked mask.
            st.forget_sgprs(vdst, 1);
            true
        }
        (e, "v_lshlrev_b32") if vop(e) && plain_vop3(i) && i.ext == Ext::None => {
            let v = (|| st.aff(i, i.src(1))?.shl(st.aff(i, i.src(0))?.as_const()?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Vop3, "v_lshl_add_u32") if plain_vop3(i) => {
            let v = (|| st.aff(i, i.src(0))?.shl(st.aff(i, i.src(1))?.as_const()?)?.plus(st.aff(i, i.src(2))?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Vop3, "v_add_lshl_u32") if plain_vop3(i) => {
            let v = (|| st.aff(i, i.src(0))?.plus(st.aff(i, i.src(1))?)?.shl(st.aff(i, i.src(2))?.as_const()?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        // The 24-bit multiplies are exact when both operands are below 2^24; a launch that names a coordinate that large proves
        // nothing (`dispatch_rects`).
        (e, "v_mul_u32_u24") if vop(e) && plain_vop3(i) && i.ext == Ext::None => {
            let v = (|| mul_const(st.aff(i, i.src(0))?, st.aff(i, i.src(1))?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Vop3, "v_mul_lo_u32") if plain_vop3(i) => {
            let v = (|| mul_const(st.aff(i, i.src(0))?, st.aff(i, i.src(1))?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Vop3, "v_mad_u32_u24") if plain_vop3(i) => {
            let v = (|| mul_const(st.aff(i, i.src(0))?, st.aff(i, i.src(1))?)?.plus(st.aff(i, i.src(2))?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        // A scalar value: one register.
        (Enc::Sop1, "s_mov_b32") => {
            let v = st.value(i, i.ssrc0());
            scalar_set(st, i.sdst() as usize, v);
            true
        }
        (Enc::Sop2, "s_lshl_b32") => {
            let v = (|| st.aff(i, i.ssrc0())?.shl(st.aff(i, i.ssrc1())?.as_const()?))();
            scalar_set(st, i.sdst() as usize, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Sop2, "s_add_u32" | "s_add_i32") => {
            let v = st.aff(i, i.ssrc0()).zip(st.aff(i, i.ssrc1())).and_then(|(a, b)| a.plus(b));
            scalar_set(st, i.sdst() as usize, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Sop2, "s_mul_i32") => {
            let v = (|| mul_const(st.aff(i, i.ssrc0())?, st.aff(i, i.ssrc1())?))();
            scalar_set(st, i.sdst() as usize, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        // A compare of a coordinate against a bound: a mask of the threads that meet it, made under the EXEC it is made under.
        (Enc::Vopc | Enc::Vop3, "v_cmp_lt_u32" | "v_cmp_gt_u32") if plain_vop3(i) && i.ext == Ext::None => {
            let g = guard_of(i, name, st);
            let dst = if i.enc == Enc::Vopc { usize::from(rdna::OP_VCC_LO) } else { i.vdst() as usize };
            st.forget_sgprs(dst, 2);
            if dst + 1 >= rdna::OP_EXEC_LO as usize {
                st.set_exec(None);
            } else if let (Some(g), Some(now)) = (g, st.exec.clone()) {
                st.pairs[dst] = Some(Pair::Mask(union(&now, &[g])));
            }
            true
        }
        // The same compare, written to EXEC: it narrows what EXEC was by that mask. (`cmpx` writes EXEC, not the destination
        // of the compare: ISA, VOPC.) Any other `cmpx` narrows by something not known.
        (Enc::Vopc, "v_cmpx_eq_u32") if i.ext == Ext::None && i.src(0) == 128 => {
            match st.value(i, i.src(1)) {
                Sym::Masked(axis, shift, bits) => st.narrow(Some(&[Guard::Grid(axis, shift, Bound::Aligned(bits))])),
                _ => st.narrow(None),
            }
            true
        }
        (Enc::Vopc | Enc::Vop3, n) if n.starts_with("v_cmpx_") => {
            let g = if matches!(n, "v_cmpx_lt_u32" | "v_cmpx_gt_u32") && plain_vop3(i) && i.ext == Ext::None { guard_of(i, n.replace("cmpx", "cmp").as_str(), st) } else { None };
            st.narrow(g.as_ref().map(std::slice::from_ref));
            true
        }
        (Enc::Sop1, "s_and_saveexec_b64") => {
            // EXEC = EXEC & mask; the old EXEC goes to the destination pair.
            let (d, s) = (i.sdst(), i.ssrc0());
            let old = st.exec.clone();
            let mask = if s < 126 { st.pairs[s as usize].clone() } else { None };
            if d >= 126 || (d as usize) < 128 && d % 2 != 0 {
                st.forget_all();
                return true;
            }
            st.forget_sgprs(d as usize, 2);
            match mask {
                Some(Pair::Mask(m)) => st.narrow(Some(&m)),
                _ => st.narrow(None),
            }
            st.pairs[d as usize] = Some(Pair::Saved(old));
            true
        }
        (Enc::Sop2, "s_and_b64") if i.sdst() == rdna::OP_EXEC_LO => {
            let (a, b) = (i.ssrc0(), i.ssrc1());
            let other = if a == rdna::OP_EXEC_LO { Some(b) } else if b == rdna::OP_EXEC_LO { Some(a) } else { None };
            match other.filter(|&m| m < 126) {
                Some(m) => match st.pairs[m as usize].clone() {
                    Some(Pair::Mask(g)) => st.narrow(Some(&g)),
                    _ => st.narrow(None),
                },
                None => st.forget_all(),
            }
            true
        }
        (Enc::Sop1, "s_not_b64") if i.sdst() == rdna::OP_EXEC_LO && i.ssrc0() == rdna::OP_EXEC_LO => {
            // Inverting EXEC writes only EXEC and SCC. The complement of a lower bound gives no
            // guaranteed lanes. Drop predicated values but keep coordinates computed for every lane.
            st.forget_sgprs(rdna::OP_EXEC_LO as usize, 2);
            st.set_exec(None);
            true
        }
        (Enc::Sop1, "s_mov_b64") if i.sdst() == rdna::OP_EXEC_LO => {
            let s = i.ssrc0();
            // An inclusive lower bound from an OR or a merge is insufficient for a single-writer store.
            if s < 126 && let Some(Pair::Origin(index)) = st.pairs[s as usize] {
                st.set_exec(Some(vec![Guard::LocalOrigin(index)]));
                st.exact_origin = Some(index);
                return true;
            }
            let exec = if s == 193 {
                // The 64-bit inline constant -1 is all ones: every thread.
                Some(Vec::new())
            } else if s < 126 {
                match st.pairs[s as usize].clone() {
                    Some(Pair::Mask(g)) => Some(g),
                    Some(Pair::Saved(e)) => e,
                    _ => None,
                }
            } else {
                None
            };
            st.set_exec(exec);
            true
        }
        // EXEC saved in a scalar pair (a plain copy): the restore of it later is `s_mov_b64 exec, <that pair>`.
        (Enc::Sop1, "s_mov_b64") if i.ssrc0() == rdna::OP_EXEC_LO && i.sdst() < 126 && i.sdst() % 2 == 0 => {
            let d = i.sdst() as usize;
            st.forget_sgprs(d, 2);
            st.pairs[d] = Some(Pair::Saved(st.exec.clone()));
            true
        }
        (Enc::Sop2, "s_or_b64") if i.sdst() == rdna::OP_EXEC_LO => {
            // The restore after a saveexec: EXEC | the EXEC it saved holds at least the threads the saved EXEC knew.
            let (a, b) = (i.ssrc0(), i.ssrc1());
            let other = if a == rdna::OP_EXEC_LO { Some(b) } else if b == rdna::OP_EXEC_LO { Some(a) } else { None };
            let exec = match other.filter(|&m| m < 126).and_then(|m| st.pairs[m as usize].clone()) {
                Some(Pair::Saved(e)) => e,
                _ => None,
            };
            st.set_exec(exec);
            true
        }
        _ => false,
    }
}

fn scalar_set(st: &mut State, d: usize, v: Sym) {
    st.forget_sgprs(d, 1);
    if d < 106 {
        st.sgpr[d] = v;
    } else if d >= rdna::OP_EXEC_LO as usize {
        // A write of just one half cannot certify either wave size.
        st.set_exec(None);
    }
}

/// `a * b` when one of them is a constant.
fn mul_const(a: Aff, b: Aff) -> Option<Aff> {
    match (a.as_const(), b.as_const()) {
        (Some(c), _) => b.times(c),
        (_, Some(c)) => a.times(c),
        _ => None,
    }
}

/// The bound a `v_cmp_lt_u32` / `v_cmp_gt_u32` (`name`) puts on a coordinate: `coordinate < bound`.
fn guard_of(i: &Inst, name: &str, st: &State) -> Option<Guard> {
    let (a, b) = (st.value(i, i.src(0)), st.value(i, i.src(1)));
    let (coord, bound) = if name == "v_cmp_lt_u32" { (a, b) } else { (b, a) };
    match (coord, bound_of(bound)) {
        (Sym::Aff(c), Some(bound)) => c.grid().map(|(axis, shift)| Guard::Grid(axis, shift, bound)),
        _ => None,
    }
}

/// The grids, slice and level of a store (`image_store` or `image_store_mip`, no packed address), from the coordinates the walk
/// holds.
fn store_shape(i: &Inst, name: &str, st: &State) -> Option<StoreShape> {
    if i.mimg_a16() {
        return None;
    }
    let sym = |k: u32| st.vgpr.get(addr(i, k)).copied();
    let lin = |k: u32| match sym(k) {
        Some(Sym::Aff(a)) => a.grid().map(|(axis, shift)| Grid { axis, shift, bound: None }),
        Some(Sym::Quotient(axis, shift, k)) => Some(Grid { axis, shift, bound: Some(Bound::Aligned(k)) }),
        _ => None,
    };
    let slice_of = |k: u32| match sym(k) {
        Some(Sym::Aff(a)) if a.tg.is_some() && a.tid.is_none() && a.tg_mul == 1 && a.add == 0 => a.tg.map(Slice::Group),
        Some(Sym::Aff(a)) if a.tg.is_some() && a.tid.is_some() => a.grid().map(|(axis, shift)| Slice::Grid(Grid { axis, shift, bound: None })),
        Some(Sym::Aff(a)) => a.as_const().map(Slice::Const),
        Some(Sym::User(n)) => Some(Slice::User(n)),
        _ => None,
    };
    // The coordinates, then (a mip store) its level.
    let mip = name == "image_store_mip";
    let level_of = |k: u32| -> Option<Level> {
        if !mip {
            return Some(Level::Base);
        }
        match sym(k) {
            Some(Sym::Aff(a)) => a.as_const().map(Level::Const),
            Some(Sym::User(n)) => Some(Level::User(n)),
            _ => None,
        }
    };
    match i.mimg_dim() {
        // 1D
        0 => Some(StoreShape { x: lin(0)?, y: None, slice: Slice::Plane, level: level_of(1)? }),
        // 2D
        1 => {
            let (x, y) = (lin(0)?, lin(1)?);
            (x.axis != y.axis).then(|| level_of(2)).flatten().map(|level| StoreShape { x, y: Some(y), slice: Slice::Plane, level })
        }
        // 2D array
        5 => {
            let (x, y, slice) = (lin(0)?, lin(1)?, slice_of(2)?);
            // A slice that is a group id of an axis the coordinates use is not independent of them.
            let apart = match slice {
                Slice::Group(a) | Slice::Grid(Grid { axis: a, .. }) => a != x.axis && a != y.axis,
                _ => true,
            };
            (x.axis != y.axis && apart).then(|| level_of(3)).flatten().map(|level| StoreShape { x, y: Some(y), slice, level })
        }
        _ => None,
    }
}

/// The shape with the bounds the compares since the program began put on its coordinates, or None when a compare narrows the
/// threads by something the store's coordinates are not (the narrowing is then not known to leave the rectangle).
fn narrowed(mut shape: StoreShape, guards: &[Guard]) -> Option<StoreShape> {
    let mut used = vec![false; guards.len()];
    let mut bound_of = |g: &mut Grid| -> Option<()> {
        // A mask alone skips output coordinates. A quotient alone permits
        // duplicate writers. Require exactly the corresponding pair.
        if let Some(b @ Bound::Aligned(_)) = g.bound {
            let k = guards.iter().position(|&guard| guard == Guard::Grid(g.axis, g.shift, b))?;
            used[k] = true;
            return Some(());
        }
        for (k, &guard) in guards.iter().enumerate() {
            let Guard::Grid(axis, shift, b) = guard else { continue };
            if (axis, shift) != (g.axis, g.shift) {
                continue;
            }
            used[k] = true;
            g.bound = match (g.bound, b) {
                (_, Bound::Aligned(_)) => return None,
                (None, b) => Some(b),
                (Some(Bound::Const(a)), Bound::Const(c)) => Some(Bound::Const(a.min(c))),
                // Two bounds the program names, one of them a user word: not ordered here.
                _ => return None,
            };
        }
        Some(())
    };
    bound_of(&mut shape.x)?;
    if let Some(y) = shape.y.as_mut() {
        bound_of(y)?;
    }
    if let Slice::Grid(layer) = &mut shape.slice {
        bound_of(layer)?;
    }
    used.iter().all(|&u| u).then_some(shape)
}

/// The rectangle of each layer and level one dispatch of a proved program overwrites, as (layer, level, (x0, y0, x1, y1)) in
/// texels of that level (counted from the T#'s base level). `user`: the dispatch's user data; `groups` and `local`: the launch
/// (direct, no start offset: `whole_groups`); `layers`: the view's (first layer, count). A store whose grid, bound, slice or
/// level the launch does not name proves nothing.
pub fn dispatch_rects(shapes: &[StoreShape], user: &[u32], groups: [u32; 3], local: [u32; 3], whole_groups: bool, layers: (u32, u32)) -> Vec<(u32, u32, (u32, u32, u32, u32))> {
    dispatch_rects_with::<false, _>(shapes, user, groups, local, whole_groups, layers, |_, _| {})
}

pub(super) fn dispatch_rects_with<const OBSERVE: bool, F: FnMut(&'static str, bool)>(
    shapes: &[StoreShape], user: &[u32], groups: [u32; 3], local: [u32; 3], whole_groups: bool, layers: (u32, u32),
    mut decide: F,
) -> Vec<(u32, u32, (u32, u32, u32, u32))> {
    let mut out = Vec::new();
    if !whole_groups {
        if OBSERVE { decide("rect_launch_not_whole", false); }
        return out;
    }
    let extent_of = |g: &Grid, decide: &mut F| -> Option<u32> {
        let axis = g.axis as usize;
        let l = local[axis].max(1);
        // The coordinate of the group is (group << shift) + thread. Consecutive
        // groups cover the axis only when their width matches the shift.
        if !l.is_power_of_two() {
            if OBSERVE { decide("rect_grid_local_not_power_of_two", false); }
            return None;
        }
        if l.trailing_zeros() != g.shift {
            if OBSERVE { decide("rect_grid_shift_mismatch", false); }
            return None;
        }
        if groups[axis] == 0 {
            if OBSERVE { decide("rect_grid_no_groups", false); }
            return None;
        }
        let launch_extent = u64::from(groups[axis]) * u64::from(l);
        let bound = match g.bound {
            None | Some(Bound::Aligned(_)) => launch_extent,
            Some(Bound::Const(c)) => u64::from(c),
            Some(Bound::User(k)) => {
                let Some(&count) = user.get(k as usize) else {
                    if OBSERVE { decide("rect_grid_bound_word_missing", false); }
                    return None;
                };
                u64::from(count)
            }
        };
        let n = launch_extent.min(bound);
        if n == 0 {
            if OBSERVE { decide("rect_grid_zero_extent", false); }
            return None;
        }
        // The 24-bit multiplies of the walk are exact through this endpoint.
        if n > 1 << 24 {
            if OBSERVE { decide("rect_grid_outside_exact_extent", false); }
            return None;
        }
        if OBSERVE {
            decide(if bound < launch_extent { "rect_grid_clamped" } else { "rect_grid_unclamped" }, true);
        }
        // Check the input extent above before shrinking it. Each output j
        // has the active witness j << k, including an incomplete last block.
        match g.bound {
            Some(Bound::Aligned(k)) => Some(((n as u32 - 1).checked_shr(k)?) + 1),
            _ => Some(n as u32),
        }
    };
    let level_of = |level, decide: &mut F| match level {
        Level::Base => {
            if OBSERVE { decide("rect_mip_base", true); }
            Some(0)
        }
        Level::Const(level) => {
            if OBSERVE { decide("rect_mip_constant", true); }
            Some(level)
        }
        Level::User(k) => match user.get(k as usize) {
            Some(&level) => {
                if OBSERVE { decide("rect_mip_user_in_register", true); }
                Some(level)
            }
            None => {
                if OBSERVE { decide("rect_mip_word_missing", false); }
                None
            }
        },
    };
    let count = layers.1.max(1);
    for s in shapes {
        let Some(nx) = extent_of(&s.x, &mut decide) else { continue };
        let ny = match &s.y {
            Some(y) => match extent_of(y, &mut decide) {
                Some(n) => n,
                None => continue,
            },
            None => u32::MAX,
        };
        // A group slice uses the groups of its independent axis, clipped to
        // the layer count of the view. A constant or user slice names one layer.
        let slices = match s.slice {
            Slice::Group(a) => {
                let groups = groups[a as usize];
                if groups == 0 {
                    if OBSERVE { decide("rect_slice_group_empty", false); }
                    continue;
                }
                if OBSERVE {
                    decide(if groups > count { "rect_slice_group_clamped" } else { "rect_slice_group_in_range" }, true);
                }
                0..groups.min(count)
            }
            Slice::Grid(g) => {
                // An aligned bound is a coordinate's form; a slice never carries one.
                if matches!(g.bound, Some(Bound::Aligned(_))) {
                    if OBSERVE { decide("rect_slice_grid_aligned", false); }
                    continue;
                }
                let Some(n) = extent_of(&g, &mut decide) else { continue };
                if OBSERVE {
                    decide(if n > count { "rect_slice_grid_clamped" } else { "rect_slice_grid_in_range" }, true);
                }
                0..n.min(count)
            }
            Slice::Plane if layers.1 <= 1 => {
                if OBSERVE { decide("rect_slice_plane", true); }
                0..1
            }
            Slice::Plane => {
                if OBSERVE { decide("rect_slice_plane_on_array", false); }
                continue;
            }
            Slice::Const(slice) if slice < count => {
                if OBSERVE { decide("rect_slice_constant_in_range", true); }
                slice..slice + 1
            }
            Slice::Const(_) => {
                if OBSERVE { decide("rect_slice_constant_outside_view", false); }
                continue;
            }
            Slice::User(k) => match user.get(k as usize) {
                Some(&slice) if slice < count => {
                    if OBSERVE { decide("rect_slice_user_in_range", true); }
                    slice..slice + 1
                }
                Some(_) => {
                    if OBSERVE { decide("rect_slice_user_outside_view", false); }
                    continue;
                }
                None => {
                    if OBSERVE { decide("rect_slice_word_missing", false); }
                    continue;
                }
            },
        };
        let Some(level) = level_of(s.level, &mut decide) else { continue };
        for layer in slices {
            out.push((layers.0 + layer, level, (0, 0, nx, ny)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n16e_fog_append_covers_only_the_consumer_indices() {
        use crate::gpu::desc::Vsharp;
        use super::super::compute::GuestRange;
        let list = GuestRange { base: 0x4000, len: 32 };
        let descriptor = Vsharp::decode(&[0x4000, 4 << 16, 8, 0]);
        let stored = [(1, 3), (4, 6)];
        assert_eq!(append_read_clips(list, descriptor, 1, 6, &stored, &[(5, 6), (1, 2), (2, 3)]),
            Some(vec![GuestRange { base: 0x4004, len: 8 }, GuestRange { base: 0x4014, len: 4 }]));
        assert_eq!(append_read_clips(list, descriptor, 1, 6, &stored, &[(2, 5)]), None);
        assert_eq!(append_read_clips(list, descriptor, 1, 6, &stored, &[(6, 7)]), None);
        assert_eq!(append_read_clips(list, descriptor, 2, 6, &stored, &[]), None);
        assert_eq!(append_read_clips(list, descriptor, 0, 9, &[], &[]), None);
        assert_eq!(append_read_clips(list, descriptor, 5, 4, &[], &[]), None);
        assert_eq!(append_read_clips(list, descriptor, 1, 6, &[], &[(1, 2)]), None);
        assert_eq!(append_read_clips(list, descriptor, 1, 1, &[], &[]), Some(Vec::new()));
    }

    #[test]
    fn n16e_indexed_grid_proves_only_the_launched_prefix() {
        let descriptor = crate::gpu::desc::Vsharp::decode(&[0x4000, 4 << 16, 16, 0]);
        let grid = BufferGrid { grid: StoreShape { x: Grid { axis: 0, shift: 2, bound: None },
            y: None, slice: Slice::Plane, level: Level::Base }, formatted: false };
        assert_eq!(grid.initialized_prefix(descriptor, 64, &[], [3, 1, 1], [4, 1, 1], true), Some(48));
        assert!(!grid.initializes(descriptor, 64, &[], [3, 1, 1], [4, 1, 1], true));
        assert!(grid.initializes(descriptor, 64, &[], [4, 1, 1], [4, 1, 1], true));
        assert_eq!(grid.initialized_prefix(descriptor, 64, &[], [4, 1, 1], [4, 1, 1], false), None);
        assert_eq!(grid.initialized_prefix(descriptor, 64, &[], [4, 2, 1], [4, 1, 1], true), None);
    }

    #[test]
    fn group_origin_requires_one_whole_logical_wave_and_two_group_axes() {
        let shape = GroupStoreShape { x: 0, y: 1, origin: LocalIndex { inner: 0, outer: 1, shift: 3 } };
        let groups = [480, 270, 1];
        let local = [8, 8, 1];
        assert_eq!(shape.rect(groups, local, true, true), Some((0, 0, 480, 270)));
        assert_eq!(shape.rect(groups, local, false, true), None);
        assert_eq!(shape.rect(groups, local, true, false), None);
        assert_eq!(shape.rect(groups, [4, 16, 1], true, true), None);
        assert_eq!(shape.rect(groups, [8, 4, 2], true, true), None);
        assert_eq!(shape.rect([480, 270, 2], local, true, true), None);
    }
    use rdna::tables::*;

    fn op(t: &[(u16, &str)], n: &str) -> u32 {
        t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32
    }

    /// v_lshl_add_u32 vdst, a, b, c (VOP3).
    fn lshl_add(vdst: u32, a: u32, b: u32, c: u32) -> Vec<u32> {
        vec![0xD400_0000 | (op(VOP3, "v_lshl_add_u32") << 16) | vdst, a | (b << 9) | (c << 18)]
    }

    /// v_mad_u32_u24 vdst, a, b, c (VOP3).
    fn mad24(vdst: u32, a: u32, b: u32, c: u32) -> Vec<u32> {
        vec![0xD400_0000 | (op(VOP3, "v_mad_u32_u24") << 16) | vdst, a | (b << 9) | (c << 18)]
    }

    /// VOPC e32 `name src0, vsrc1` (writes VCC); `src0` is a 9-bit source (SGPR 0..105, 128.. inline, 256.. VGPR), `vsrc1` a VGPR.
    fn vopc(name: &str, src0: u32, vsrc1: u32) -> Vec<u32> {
        vec![(0x3E << 25) | (op(VOPC, name) << 17) | (vsrc1 << 9) | src0]
    }

    /// s_and_saveexec_b64 sdst, ssrc0.
    fn saveexec(sdst: u32, ssrc0: u32) -> Vec<u32> {
        vec![0xBE80_0000 | (sdst << 16) | (op(SOP1, "s_and_saveexec_b64") << 8) | ssrc0]
    }

    /// s_cbranch_execz with `words` forward.
    fn execz(words: u32) -> Vec<u32> {
        vec![0xBF80_0000 | (op(SOPP, "s_cbranch_execz") << 16) | words]
    }

    /// `image_store` of data v8 at address VGPRs from `vaddr`, dimension `dim`, through the T# at s[0:7].
    fn store(dim: u32, vaddr: u32) -> Vec<u32> {
        vec![0xF000_0000 | (op(MIMG, "image_store") << 18) | (dim << 3) | (0xF << 8), vaddr | (8 << 8)]
    }

    const ENDPGM: u32 = 0xBF81_0000;
    /// COMPUTE_PGM_RSRC2: 8 user SGPRs (the T# in s[0:7]), tgid x and y enabled, thread ids x and y (TIDIG_COMP_CNT 1).
    const RSRC2: u32 = (8 << 1) | (1 << 7) | (1 << 8) | (1 << 11);
    const TGX: u32 = 8;
    const TGY: u32 = 9;
    const TIDX: u32 = 256;
    const TIDY: u32 = 257;

    fn prove_words(code: &[u32]) -> Result<Vec<StoreShape>, &'static str> {
        let insts = rdna::decode_program(code).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        // (A store no path reaches is not in the plan: any index then names no store.)
        let res = plan.resources.iter().position(|r| r.written).unwrap_or(0);
        prove(&insts, &plan, res, RSRC2)
    }

    /// x = (tgid x << 3) + tid x in v4, y = (tgid y << 3) + tid y in v5; the store reads v[4:5].
    fn coords() -> Vec<u32> {
        let mut w = lshl_add(4, TGX, 128 + 3, TIDX);
        w.extend(lshl_add(5, TGY, 128 + 3, TIDY));
        w
    }

    fn grid(axis: u8, bound: Option<Bound>) -> Grid {
        Grid { axis, shift: 3, bound }
    }

    #[test]
    fn a_store_at_the_grid_position_covers_the_launch() {
        let mut w = coords();
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]));
    }

    #[test]
    fn the_mad_form_and_the_shift_then_add_form_give_the_same_coordinate() {
        // v4 = tgid x * 8 + tid x (v_mad_u32_u24).
        let mut w = mad24(4, TGX, 128 + 8, TIDX);
        // v5 = tgid y << 3 (v_lshlrev_b32 as VOP3: src0 the shift count, src1 the value), then v5 = tid y + v5 (v_add_u32, VOP2).
        w.extend(vec![0xD400_0000 | ((0x100 + op(VOP2, "v_lshlrev_b32")) << 16) | 5, (128 + 3) | (TGY << 9)]);
        w.push((op(VOP2, "v_add_u32") << 25) | (5 << 17) | (5 << 9) | TIDY);
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w);
        assert_eq!(got, Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]), "{got:?}");
    }

    #[test]
    fn a_coordinate_that_is_not_the_grid_position_proves_nothing() {
        // x = (tgid x << 3) + tid y: the thread id of the other axis.
        let mut w = lshl_add(4, TGX, 128 + 3, TIDY);
        w.extend(lshl_add(5, TGY, 128 + 3, TIDY));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
        // x and y both from the x axis.
        let mut w = lshl_add(4, TGX, 128 + 3, TIDX);
        w.extend(lshl_add(5, TGX, 128 + 3, TIDX));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_coordinate_overwritten_before_the_store_proves_nothing() {
        let mut w = coords();
        // v_mov_b32 v4, 0 (VOP1 with the inline constant 0).
        w.push(0x7E00_0000 | (4 << 17) | (op(VOP1, "v_mov_b32") << 9) | 128);
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_compare_guard_on_the_coordinate_gives_its_bound() {
        // vcc = (v4 < 100): v_cmp_gt_u32 vcc, 100 (literal is awkward: use the inline constant 40), v4.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(execz(2));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w);
        assert_eq!(got, Ok(vec![StoreShape { x: grid(0, Some(Bound::Const(40))), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]), "{got:?}");
    }

    #[test]
    fn a_user_bound_is_a_user_word_and_a_compare_of_something_else_proves_nothing() {
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 2, 5));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, Some(Bound::User(2)))), slice: Slice::Plane, level: Level::Base }]));
        // The compare is of the thread id alone: EXEC is narrowed by something that is not the coordinate.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 4, 0));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_compare_of_a_coordinate_the_store_does_not_use_proves_nothing() {
        let mut w = coords();
        w.extend(lshl_add(6, TGX, 128 + 4, TIDX));
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 6));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_branch_other_than_a_forward_execz_refuses_the_proof() {
        let mut w = coords();
        // s_branch +1
        w.push(0xBF80_0000 | (op(SOPP, "s_branch") << 16) | 1);
        w.push(0xBF80_0000);
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Err(BRANCH));
    }

    #[test]
    fn a_store_after_a_branch_target_agreed_on_is_proven_and_one_after_the_end_of_the_program_is_not() {
        // execz skips the store and lands on a second store: nothing is known at the target.
        let mut w = coords();
        w.extend(execz(2));
        w.extend(store(1, 4));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        // The target is reached by the fall-through and by the branch (taken only by a wave with no thread active at it): both agree on
        // the coordinates and on EXEC, so the second store is proven too.
        let got = prove_words(&w).unwrap();
        assert_eq!(got.len(), 2, "both stores: {got:?}");
        // A store after s_endpgm is never reached.
        let mut w = coords();
        w.push(ENDPGM);
        w.extend(store(1, 4));
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn an_exec_write_before_the_store_proves_nothing() {
        // s_mov_b64 exec, 0 (SOP1)
        let mut w = coords();
        w.push(0xBE80_0000 | (126 << 16) | (op(SOP1, "s_mov_b64") << 8) | 128);
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_launch_names_the_rectangle_each_shape_covers() {
        let s = StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base };
        // 240 x 135 groups of 8 x 8: 1920 x 1080 texels.
        let r = dispatch_rects(&[s], &[], [240, 135, 1], [8, 8, 1], true, (0, 1));
        assert_eq!(r, vec![(0, 0, (0, 0, 1920, 1080))]);
        // A launch that is not whole groups proves nothing.
        assert!(dispatch_rects(&[s], &[], [240, 135, 1], [8, 8, 1], false, (0, 1)).is_empty());
        // A group size that is not the shift's power of two proves nothing.
        assert!(dispatch_rects(&[s], &[], [240, 135, 1], [16, 4, 1], true, (0, 1)).is_empty());
        // A plain store to a view of several layers proves nothing.
        assert!(dispatch_rects(&[s], &[], [240, 135, 1], [8, 8, 1], true, (0, 6)).is_empty());
    }

    #[test]
    fn a_bound_narrows_the_rectangle_and_a_user_bound_is_read_from_the_user_data() {
        let s = StoreShape { x: grid(0, Some(Bound::Const(100))), y: Some(grid(1, Some(Bound::User(2)))), slice: Slice::Plane, level: Level::Base };
        let r = dispatch_rects(&[s], &[0, 0, 70, 0], [240, 135, 1], [8, 8, 1], true, (3, 1));
        assert_eq!(r, vec![(3, 0, (0, 0, 100, 70))]);
        // A user word the dispatch does not hold proves nothing.
        assert!(dispatch_rects(&[s], &[0], [240, 135, 1], [8, 8, 1], true, (0, 1)).is_empty());
        // A zero bound covers no texel.
        assert!(dispatch_rects(&[s], &[0, 0, 0, 0], [240, 135, 1], [8, 8, 1], true, (0, 1)).is_empty());
    }

    #[test]
    fn a_slice_names_a_layer_of_the_view() {
        let s = StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Const(2), level: Level::Base };
        assert_eq!(dispatch_rects(&[s], &[], [2, 2, 1], [8, 8, 1], true, (1, 4)), vec![(3, 0, (0, 0, 16, 16))]);
        assert!(dispatch_rects(&[s], &[], [2, 2, 1], [8, 8, 1], true, (1, 2)).is_empty(), "slice 2 is past a view of 2 layers");
        let u = StoreShape { slice: Slice::User(1), ..s };
        assert_eq!(dispatch_rects(&[u], &[0, 3], [2, 2, 1], [8, 8, 1], true, (0, 4)), vec![(3, 0, (0, 0, 16, 16))]);
    }

    /// SOP2 `name sdst, ssrc0, ssrc1`.
    fn sop2(name: &str, sdst: u32, ssrc0: u32, ssrc1: u32) -> Vec<u32> {
        vec![0x8000_0000 | (op(SOP2, name) << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0]
    }

    /// `s_mov_b64 exec, ssrc0`.
    fn exec_from(ssrc0: u32) -> Vec<u32> {
        vec![0xBE80_0000 | (126 << 16) | (op(SOP1, "s_mov_b64") << 8) | ssrc0]
    }

    /// VOP2 `name vdst, src0, vsrc1`.
    fn vop2(name: &str, vdst: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
        vec![(op(VOP2, name) << 25) | (vdst << 17) | (vsrc1 << 9) | src0]
    }

    /// `v_mov_b32 vdst, src0` (VOP1).
    fn vmov(vdst: u32, src0: u32) -> Vec<u32> {
        vec![0x7E00_0000 | (vdst << 17) | (op(VOP1, "v_mov_b32") << 9) | src0]
    }

    const FULL: u32 = 193; // the inline constant -1

    #[test]
    fn a_scalar_shift_of_the_group_id_then_a_vector_add_of_the_thread_id_is_the_coordinate() {
        // s10 = tgid x << 3, s11 = tgid y << 3 (s_lshl_b32); v4 = s10 + tid x, v5 = s11 + tid y (v_add_u32 with an SGPR source).
        let mut w = sop2("s_lshl_b32", 10, TGX, 128 + 3);
        w.extend(sop2("s_lshl_b32", 11, TGY, 128 + 3));
        w.extend(vop2("v_add_u32", 4, 10, 0));
        w.extend(vop2("v_add_u32", 5, 11, 1));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]));
        // The shift of a thread id (not of a group id) is not a group position.
        let mut w = sop2("s_lshl_b32", 10, TGX, 128 + 2);
        w.extend(sop2("s_lshl_b32", 11, TGY, 128 + 3));
        w.extend(vop2("v_add_u32", 4, 10, 0));
        w.extend(vop2("v_add_u32", 5, 11, 1));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w).unwrap();
        assert_eq!(got.len(), 1, "a shift of 2 is still a coordinate (the launch decides whether the groups tile it): {got:?}");
        assert_eq!(got[0].x.shift, 2);
    }

    #[test]
    fn exec_narrowed_by_a_cmpx_and_set_to_every_thread_again_keeps_what_was_computed_before() {
        // The shape of a program that narrows EXEC to some threads for a part, skips the part when none is active, and sets EXEC back to
        // every thread: v_cmpx of something that is not the coordinate (v8), s_cbranch_execz over a write of v9, s_mov_b64 exec, -1.
        let mut w = coords();
        w.extend(vopc("v_cmpx_gt_u32", 128 + 36, 8));
        w.extend(execz(1));
        w.extend(vop2("v_mul_f32", 9, 9, 9));
        w.extend(exec_from(FULL));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w);
        assert_eq!(got, Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]), "{got:?}");
        // The same with EXEC set from a compare mask the walk does not know (`s_mov_b64 exec, vcc` after a compare of something else), as
        // a second narrowing and a second restore.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 36, 8));
        w.extend(exec_from(rdna::OP_VCC_LO as u32));
        w.extend(execz(1));
        w.extend(vop2("v_mul_f32", 9, 9, 9));
        w.extend(exec_from(FULL));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w).map(|s| s.len()), Ok(1));
    }

    #[test]
    fn two_unknown_narrowings_each_restored_before_a_two_channel_store_cover_the_whole_launch() {
        // Coordinates computed in place (v0, v1) before any narrowing; EXEC from the complement of a float compare (`s_not_b64 vcc, vcc`,
        // `s_mov_b64 exec, vcc`), skipped when empty, set to every thread; a float `cmpx`, skipped when empty, set to every thread; then a
        // two-channel 2D store at v[0:1].
        let program = |clobber: u32, second_restore: bool| {
            let mut w = lshl_add(1, TGY, 128 + 3, TIDY);
            w.extend(lshl_add(0, TGX, 128 + 3, TIDX));
            w.extend(vopc("v_cmp_ge_f32", 128, 7));
            let vcc = rdna::OP_VCC_LO as u32;
            w.push(0xBE80_0000 | (vcc << 16) | (op(SOP1, "s_not_b64") << 8) | vcc);
            w.extend(exec_from(vcc));
            w.extend(execz(1));
            w.extend(vop2("v_mul_f32", clobber, 9, 9));
            w.extend(exec_from(FULL));
            w.extend(vopc("v_cmpx_gt_f32", 242, 7));
            w.extend(execz(1));
            w.extend(vop2("v_mul_f32", 2, 9, 2));
            if second_restore {
                w.extend(exec_from(FULL));
            }
            let mut s = store(1, 0);
            s[0] = (s[0] & !(0xF << 8)) | (0x3 << 8);
            w.extend(s);
            w.push(ENDPGM);
            w
        };
        let got = prove_words(&program(9, true)).unwrap();
        assert_eq!(got, vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]);
        // 160 x 90 groups of 8 x 8: every texel of a 1280 x 720 level.
        assert_eq!(dispatch_rects(&got, &[], [160, 90, 1], [8, 8, 1], true, (0, 1)), [(0, 0, (0, 0, 1280, 720))]);
        assert!(dispatch_rects(&got, &[], [160, 90, 1], [8, 8, 1], false, (0, 1)).is_empty());
        assert!(dispatch_rects(&got, &[], [320, 90, 1], [4, 8, 1], true, (0, 1)).is_empty());
        // A coordinate written under the unknown mask, or a store still under the float cmpx: nothing.
        assert_eq!(prove_words(&program(0, true)), Ok(Vec::new()));
        assert_eq!(prove_words(&program(9, false)), Ok(Vec::new()));
    }

    #[test]
    fn inverted_exec_preserves_only_unconditional_grid_coordinates() {
        let program = |dst, skip, restore| {
            let mut w = coords();
            w.extend(vopc("v_cmpx_gt_u32", 128 + 8, 5));
            w.extend(execz(1));
            w.extend(vmov(9, 128));
            let exec = u32::from(rdna::OP_EXEC_LO);
            w.push(0xBE80_0000 | (exec << 16) | (op(SOP1, "s_not_b64") << 8) | exec);
            w.extend(execz(skip));
            w.extend(vmov(dst, 128));
            w.extend(exec_from(restore));
            w.extend(store(1, 4));
            w.push(ENDPGM);
            w
        };
        let code = program(9, 1, FULL);
        let insts = rdna::decode_native_program(&code).unwrap();
        let local = [8, 8, 1];
        let seeds = rdna::analysis::Seeds::of_launch(local, RSRC2);
        let plan = rdna::analysis::analyze_native(&insts, 8, 0, &seeds);
        assert!(plan.errors.is_empty());
        let res = plan.resources.iter().position(|r| r.written).unwrap();
        let shapes = prove(&insts, &plan, res, RSRC2).unwrap();
        assert_eq!(shapes, [StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]);
        assert!(prove(&insts, &plan, res + 1, RSRC2).unwrap().is_empty());
        let rects = |whole| dispatch_rects(&shapes, &[], [5, 3, 1], local, whole, (0, 1));
        assert_eq!(rects(true), [(0, 0, (0, 0, 40, 24))]);
        assert!(rects(false).is_empty());

        for w in [
            program(4, 1, FULL), // conditional clobber of X
            program(9, 1, 129),  // lane zero only
            program(9, 2, FULL), // jump straight to the store without restoring
            program(9, 4, FULL), // jump past the store
        ] {
            assert!(prove_words(&w).unwrap().is_empty());
        }
        for half in [rdna::OP_EXEC_LO, rdna::OP_EXEC_HI] {
            let mut w = code.clone();
            w.insert(w.len() - 3, 0xBE80_0000 | (u32::from(half) << 16) | (op(SOP1, "s_mov_b32") << 8) | 128);
            assert!(prove_words(&w).unwrap().is_empty());
        }
    }

    #[test]
    fn a_store_under_exec_nothing_is_known_of_proves_nothing() {
        // v_cmpx of something that is not a coordinate, then the store with no restore.
        let mut w = coords();
        w.extend(vopc("v_cmpx_gt_u32", 128 + 36, 8));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
        // EXEC from a mask the walk does not know, with no restore.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 36, 8));
        w.extend(exec_from(rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
        // Any other write of EXEC (`s_mov_b64 exec, 0`), then the restore: the restore is a write the walk follows, and the store after
        // it is proven only by what was computed before.
        let mut w = coords();
        w.extend(exec_from(128));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_register_written_while_exec_was_narrowed_is_unknown_once_exec_is_every_thread_again() {
        // v4 is computed under a v_cmpx of something else: only the threads that were active hold it.
        let mut w = lshl_add(5, TGY, 128 + 3, TIDY);
        w.extend(vopc("v_cmpx_gt_u32", 128 + 36, 8));
        w.extend(lshl_add(4, TGX, 128 + 3, TIDX));
        w.extend(exec_from(FULL));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
        // Computed under a compare that is the coordinate's own bound, still narrowed at the store: the threads that store are the ones
        // that computed it.
        let mut w = coords();
        w.extend(vopc("v_cmpx_gt_u32", 128 + 40, 4));
        w.extend(lshl_add(5, TGY, 128 + 3, TIDY));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(vec![StoreShape { x: grid(0, Some(Bound::Const(40))), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]));
    }

    #[test]
    fn a_register_the_skipped_code_changes_is_unknown_at_the_target() {
        // execz over `v_mov_b32 v4, 0` (EXEC is every thread, so the branch is never taken, but the join does not know that it is not a
        // join of two values): the coordinate is not proven after the target.
        let mut w = coords();
        w.extend(execz(1));
        w.extend(vmov(4, 128));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn the_saved_exec_of_a_saveexec_is_every_thread_again_at_the_restore() {
        // v_cmp (coordinate x < 40), s_and_saveexec_b64 s[10:11], vcc; store (the bound is the compare's); s_or_b64 exec, exec, s[10:11]; store
        // again: the second store has no bound.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.extend(sop2("s_or_b64", 126, 126, 10));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w).unwrap();
        assert_eq!(got.len(), 2, "{got:?}");
        assert_eq!(got[0].x.bound, Some(Bound::Const(40)));
        assert_eq!(got[1].x.bound, None);
        // A restore from a register that is not the saved EXEC (here s[12:13]) leaves nothing known.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(sop2("s_or_b64", 126, 126, 12));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_target_after_a_narrowing_keeps_the_bounds_only_when_the_fall_through_has_the_branch_ones() {
        // The branch is made under the bound (x < 40); the fall-through has it still: the store at the target has it.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(execz(1));
        w.extend(vop2("v_mul_f32", 9, 9, 9));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w).map(|s| s.iter().map(|x| x.x.bound).collect::<Vec<_>>()), Ok(vec![Some(Bound::Const(40))]));
        // The fall-through sets EXEC to every thread before the target: a wave that took the branch has no thread active, so the store at
        // the target would not be reached by the threads it names. Nothing is known there.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(execz(2));
        w.extend(vop2("v_mul_f32", 9, 9, 9));
        w.extend(exec_from(FULL));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    /// `image_store_mip` of data v8 at v[vaddr..], dimension `dim`, through the T# at s[0:7].
    fn store_mip(dim: u32, vaddr: u32) -> Vec<u32> {
        vec![0xF000_0000 | (op(MIMG, "image_store_mip") << 18) | (dim << 3) | (0xF << 8), vaddr | (8 << 8)]
    }

    // Construct a small two-stage reduction following a normal grid store.
    // The first branch skips five words to the EXEC restore. The second
    // comparison uses the original grid after a data lane permutation.
    fn reduced_stores(x_mask: u32, permute_dst: u32) -> Vec<StoreShape> {
        let mut w = coords();
        w.extend(store(1, 4));
        for k in [1, 2] {
            let mask = (1 << k) - 1;
            w.extend(vop2("v_and_b32", 6, 128 + if k == 1 { x_mask } else { mask }, 4));
            w.extend(vop2("v_and_b32", 7, 128 + mask, 5));
            if k == 2 {
                w.extend([0xD400_1000 | (op(VOP3, "v_permlanex16_b32") << 16) | permute_dst,
                    264 | (128 << 9) | (128 << 18)]);
            }
            w.extend(vopc("v_cmpx_eq_u32", 128, 6));
            w.extend(vopc("v_cmpx_eq_u32", 128, 7));
            w.extend(execz(5));
            w.extend(vop2("v_lshrrev_b32", 12, 128 + k, 4));
            w.extend(vop2("v_lshrrev_b32", 13, 128 + k, 5));
            w.extend(vmov(14, 128 + k));
            w.extend(store_mip(1, 12));
            w.extend(exec_from(FULL));
        }
        w.push(ENDPGM);
        prove_words(&w).unwrap()
    }

    #[test]
    fn aligned_mip_stores_cover_only_the_launched_texels() {
        use crate::gpu::native_frame::images::covered_layers_of;
        let shapes = reduced_stores(1, 8);
        let rects = |groups| dispatch_rects(&shapes, &[], groups, [8, 8, 1], true, (0, 1));
        let full = rects([120, 68, 1]);
        assert_eq!(full, [(0, 0, (0, 0, 960, 544)), (0, 1, (0, 0, 480, 272)), (0, 2, (0, 0, 240, 136))]);
        let short = rects([120, 67, 1]);
        for (i, extent) in [(960, 540), (480, 270), (240, 135)].into_iter().enumerate() {
            assert_eq!(covered_layers_of(extent, &[(0, full[i].2)]), [0]);
            assert!(covered_layers_of(extent, &[(0, short[i].2)]).is_empty());
        }
        assert!(dispatch_rects(&shapes, &[], [120, 68, 1], [8, 8, 1], false, (0, 1)).is_empty());
    }

    #[test]
    fn aligned_mip_stores_reject_holes_and_clobbered_coordinates() {
        // x % 4 == 0 with x >> 1 misses every odd column. Other levels survive.
        let levels = |mask, dst| reduced_stores(mask, dst).into_iter().map(|s| s.level).collect::<Vec<_>>();
        assert_eq!(levels(3, 8), [Level::Base, Level::Const(2)]);
        // A lane permutation into x itself invalidates the last store.
        assert_eq!(levels(1, 4), [Level::Base, Level::Const(1)]);
    }

    #[test]
    fn a_lane_read_preserves_grid_witnesses_and_invalidates_its_scalar_destination() {
        let readlane = |dst: u16| [
            0xD400_0000 | (op(VOP3, "v_readlane_b32_e64") << 16) | u32::from(dst),
            (160 << 9) | 264,
        ];
        let reduced = |dst| {
            let mut w = coords();
            w.extend(vop2("v_and_b32", 6, 135, 4));
            w.extend(vop2("v_and_b32", 7, 135, 5));
            w.extend(vopc("v_cmpx_eq_u32", 128, 6));
            w.extend(readlane(dst));
            w.extend(vopc("v_cmpx_eq_u32", 128, 7));
            w.extend(execz(5));
            w.extend(vop2("v_lshrrev_b32", 12, 131, 4));
            w.extend(vop2("v_lshrrev_b32", 13, 131, 5));
            w.extend(vmov(14, 131));
            w.extend(store_mip(1, 12));
            w.push(ENDPGM);
            prove_words(&w).unwrap()
        };
        for dst in [4, rdna::OP_VCC_LO, rdna::OP_VCC_HI] {
            let shapes = reduced(dst);
            let rects = dispatch_rects(&shapes, &[], [80, 45, 1], [8, 8, 1], true, (0, 1));
            assert_eq!(rects, [(0, 3, (0, 0, 80, 45))]);
        }
        for dst in [rdna::OP_EXEC_LO, rdna::OP_EXEC_HI] {
            assert!(reduced(dst).is_empty());
        }

        let saved_mask = |dst| {
            let mut w = coords();
            w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
            w.extend(readlane(dst));
            w.extend(saveexec(10, u32::from(rdna::OP_VCC_LO)));
            w.extend(store(1, 4));
            w.push(ENDPGM);
            prove_words(&w).unwrap()
        };
        assert_eq!(saved_mask(12)[0].x.bound, Some(Bound::Const(40)));
        for dst in [rdna::OP_VCC_LO, rdna::OP_VCC_HI] {
            assert!(saved_mask(dst).is_empty());
        }
    }

    #[test]
    fn a_mip_store_at_a_constant_level_proves_the_rectangle_of_that_level() {
        let mut w = coords();
        w.extend(vmov(6, 128 + 2));
        w.extend(store_mip(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w);
        assert_eq!(got, Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Const(2) }]), "{got:?}");
        // A level the walk does not hold (v6 never written): nothing.
        let mut w = coords();
        w.extend(store_mip(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
        // A level in a user SGPR (s3) comes from the dispatch's user data.
        let mut w = coords();
        w.extend(vmov(6, 3));
        w.extend(store_mip(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w).unwrap();
        assert_eq!(got[0].level, Level::User(3));
        let r = dispatch_rects(&got, &[0, 0, 0, 1], [2, 2, 1], [8, 8, 1], true, (0, 1));
        assert_eq!(r, vec![(0, 1, (0, 0, 16, 16))]);
        let r = dispatch_rects(&got, &[0, 0, 0], [2, 2, 1], [8, 8, 1], true, (0, 1));
        assert!(r.is_empty(), "a user word the dispatch does not hold proves nothing");
    }

    #[test]
    fn a_load_a_sample_and_a_ds_read_forget_exactly_the_registers_they_write() {
        // image_load v8 with dmask 3 (v8, v9): the coordinates in v4 and v5 are kept, and v4 itself, as the destination, is not.
        // `image_load v4` (dmask 0x3, dim 2D, address v4) writes v4 and v5.
        let load = |vdst: u32| vec![0xF000_0000 | (op(MIMG, "image_load") << 18) | (1 << 3) | (0x3 << 8), 4 | (vdst << 8)];
        let mut w = coords();
        w.extend(load(8));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w).map(|s| s.len()), Ok(1), "the load of v8, v9 leaves v4, v5");
        let mut w = coords();
        w.extend(load(4));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()), "the load of v4, v5 does not");
        // A vector multiply of v6 leaves v7, and one of v4 does not leave v4.
        let mut w = coords();
        w.extend(vop2("v_mul_f32", 6, 6, 6));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w).map(|s| s.len()), Ok(1));
        let mut w = coords();
        w.extend(vop2("v_mul_f32", 5, 5, 5));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    /// `s_mov_b64 sdst, ssrc0` (SOP1).
    fn mov64(sdst: u32, ssrc0: u32) -> Vec<u32> {
        vec![0xBE80_0000 | (sdst << 16) | (op(SOP1, "s_mov_b64") << 8) | ssrc0]
    }

    #[test]
    fn exec_copied_to_a_pair_is_what_a_move_back_restores() {
        let mut w = coords();
        w.extend(mov64(12, rdna::OP_EXEC_LO as u32));
        w.extend(vopc("v_cmpx_gt_u32", 128 + 40, 4));
        w.extend(store(1, 4));
        w.extend(exec_from(12));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w).unwrap();
        assert_eq!(got.len(), 2, "{got:?}");
        assert_eq!((got[0].x.bound, got[1].x.bound), (Some(Bound::Const(40)), None));
        // The pair overwritten before the move back: nothing known after it.
        let mut w = coords();
        w.extend(mov64(12, rdna::OP_EXEC_LO as u32));
        w.extend(vopc("v_cmpx_gt_u32", 128 + 40, 4));
        w.extend(vec![0xBE80_0000 | (12 << 16) | (op(SOP1, "s_mov_b32") << 8) | 128]);
        w.extend(exec_from(12));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    /// COMPUTE_PGM_RSRC2 of `RSRC2` with the workgroup id z enabled too (s10).
    const RSRC2_Z: u32 = RSRC2 | (1 << 9);

    #[test]
    fn an_array_store_at_the_workgroup_id_z_covers_one_layer_per_group() {
        let insts_of = |w: &[u32]| {
            let insts = rdna::decode_program(w).unwrap();
            let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
            let res = plan.resources.iter().position(|r| r.written).unwrap_or(0);
            prove(&insts, &plan, res, RSRC2_Z)
        };
        // x, y at the grid, the slice (v6) the group id z (s10); a 2D array store (dim 5).
        let mut w = coords();
        w.extend(vmov(6, 10));
        w.extend(store(5, 4));
        w.push(ENDPGM);
        let got = insts_of(&w).unwrap();
        assert_eq!(got, vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Group(2), level: Level::Base }]);
        // 2 x 2 groups of 8 x 8 and 3 groups in z: layers 0, 1, 2 of a view of 4 layers; a view of 2 layers has two.
        assert_eq!(dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 1], true, (0, 4)), vec![(0, 0, (0, 0, 16, 16)), (1, 0, (0, 0, 16, 16)), (2, 0, (0, 0, 16, 16))]);
        assert_eq!(dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 1], true, (5, 2)).len(), 2);
        assert_eq!(dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 1], true, (5, 2))[1].0, 6);
        // The slice is the group id of an axis the x coordinate uses: not a layer of its own.
        let mut w = coords();
        w.extend(vmov(6, TGX));
        w.extend(store(5, 4));
        w.push(ENDPGM);
        assert_eq!(insts_of(&w), Ok(Vec::new()));
    }

    /// COMPUTE_PGM_RSRC2 of `RSRC2_Z` with the thread id z too (VGPR2, TIDIG_COMP_CNT 2).
    const RSRC2_ZT: u32 = (RSRC2_Z & !(3 << 11)) | (2 << 11);
    const TGZ: u32 = 10;
    const TIDZ: u32 = 258;

    fn prove_z(code: &[u32]) -> Result<Vec<StoreShape>, &'static str> {
        let insts = rdna::decode_program(code).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        let res = plan.resources.iter().position(|r| r.written).unwrap_or(0);
        prove(&insts, &plan, res, RSRC2_ZT)
    }

    fn z_grid(bound: Option<Bound>) -> Grid {
        Grid { axis: 2, shift: 2, bound }
    }

    /// x, y at the grid; the slice v6 = (tgid z << 2) + tid z; a 2D array store (dim 5) at v[4:6].
    fn z_slice_words() -> Vec<u32> {
        let mut w = coords();
        w.extend(lshl_add(6, TGZ, 128 + 2, TIDZ));
        w
    }

    #[test]
    fn an_array_store_at_the_thread_grid_z_covers_every_layer_of_the_launch() {
        let mut w = z_slice_words();
        w.extend(store(5, 4));
        w.push(ENDPGM);
        let got = prove_z(&w).unwrap();
        assert_eq!(got, vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Grid(z_grid(None)), level: Level::Base }]);
        // 2 x 2 x 3 groups of 8 x 8 x 4: 12 layers of 16 x 16.
        let all: Vec<_> = (0..12).map(|l| (l, 0, (0, 0, 16, 16))).collect();
        assert_eq!(dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 4], true, (0, 16)), all);
        // A view of 8 layers from layer 5 holds the first 8.
        let clipped = dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 4], true, (5, 8));
        assert_eq!(clipped.iter().map(|r| r.0).collect::<Vec<_>>(), (5..13).collect::<Vec<_>>());
        // Not whole groups, a group depth that is not the shift's power of two, or an aligned slice bound: nothing.
        assert!(dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 4], false, (0, 16)).is_empty());
        assert!(dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 2], true, (0, 16)).is_empty());
        assert!(dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 1], true, (0, 16)).is_empty());
        let aligned = StoreShape { slice: Slice::Grid(z_grid(Some(Bound::Aligned(1)))), ..got[0] };
        assert!(dispatch_rects(&[aligned], &[], [2, 2, 3], [8, 8, 4], true, (0, 16)).is_empty());
    }

    #[test]
    fn a_bound_on_the_slice_grid_narrows_its_layers() {
        // vcc = (v6 < 9): v_cmp_gt_u32 vcc, 9, v6; EXEC &= vcc.
        let mut w = z_slice_words();
        w.extend(vopc("v_cmp_gt_u32", 128 + 9, 6));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(execz(2));
        w.extend(store(5, 4));
        w.push(ENDPGM);
        let got = prove_z(&w).unwrap();
        assert_eq!(got, vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Grid(z_grid(Some(Bound::Const(9)))), level: Level::Base }]);
        let rects = dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 4], true, (0, 16));
        assert_eq!(rects.iter().map(|r| r.0).collect::<Vec<_>>(), (0..9).collect::<Vec<_>>());
        // A bound the launch exceeds changes nothing: 12 layers under a bound of 100.
        let wide = StoreShape { slice: Slice::Grid(z_grid(Some(Bound::Const(100)))), ..got[0] };
        assert_eq!(dispatch_rects(&[wide], &[], [2, 2, 3], [8, 8, 4], true, (0, 16)).len(), 12);
    }

    #[test]
    fn a_slice_that_is_not_the_grid_of_a_third_axis_proves_nothing() {
        let none = |slice: Vec<u32>, rsrc2: u32| {
            let mut w = coords();
            w.extend(slice);
            w.extend(store(5, 4));
            w.push(ENDPGM);
            let insts = rdna::decode_program(&w).unwrap();
            let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
            let res = plan.resources.iter().position(|r| r.written).unwrap_or(0);
            prove(&insts, &plan, res, rsrc2)
        };
        // The thread id alone: every group would write the same layers.
        assert_eq!(none(vmov(6, TIDZ), RSRC2_ZT), Ok(Vec::new()));
        // Two axes mixed.
        assert_eq!(none(lshl_add(6, TGX, 128 + 3, TIDZ), RSRC2_ZT), Ok(Vec::new()));
        // The grid of an axis the x coordinate already uses.
        assert_eq!(none(lshl_add(6, TGX, 128 + 3, TIDX), RSRC2_ZT), Ok(Vec::new()));
        // The thread id z is not enabled: VGPR2 holds nothing known.
        assert_eq!(none(lshl_add(6, TGZ, 128 + 2, TIDZ), RSRC2_Z), Ok(Vec::new()));
    }
}
