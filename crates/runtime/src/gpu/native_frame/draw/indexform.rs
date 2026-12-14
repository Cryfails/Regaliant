//! The index forms of a draw (the `covvgt2a` piece, completed by `covvgt3a`): what a draw's indices must become before Vulkan can draw them.
//!
//! * A custom reset index (GE_MULTI_PRIM_IB_RESET_EN.RESET_EN with VGT_MULTI_PRIM_IB_RESET_INDX naming an index that is not all ones of the index
//!   width). Vulkan has one restart value, all ones of the index type ("the restart index is 0xFFFFFFFF, 0xFFFF or 0xFF", Vulkan, Fixed-Function
//!   Vertex Processing, Primitive Restart). The compare (Mesa `radv_emit_primitive_restart`, the comment above R_02840C_VGT_MULTI_PRIM_IB_RESET_INDX:
//!   "GFX9+: Default is same as GFX8 [only index type bits are compared], MATCH_ALL_BITS=1 selects GFX6-7 behavior"; AMD gfx103.json
//!   `MATCH_ALL_BITS`): MATCH_ALL_BITS clear compares the low `width` bytes of the word with the index; set compares the whole word with the zero
//!   extended index. The range is made into a 32-bit one on the device (the args job's index form, `rdna::kernels::ARGS_FORM_INDEX`): the element equal
//!   to the compare value becomes 0xFFFFFFFF; at 8 and 16 bits every other element is zero extended, which can never be 0xFFFFFFFF.
//!   At 32 bits an element 0xFFFFFFFF that is not the compare value `C` is a vertex on the console and a restart in Vulkan, so the range is rebased: every
//!   element but the compare value is written as `element - (C + 1)` (wrapping, 32 bits), which is 0xFFFFFFFF for the element `C` alone, and the draw adds
//!   `C + 1` back with its `vertexOffset` (Vulkan: "the value added to the vertex index before indexing into the vertex buffer"). The vertex index the
//!   shader sees is the element for every element. The same sum is made in the record of an indirect draw (`rdna::kernels::ARGS_ADD_VERTEX`).
//! * A line loop (VGT_PRIMITIVE_TYPE 18, DI_PT_LINELOOP): the lines i0-i1, i1-i2, .. i(n-1)-i0. Vulkan has no line loop; the line strip over the indices
//!   followed by the first one again draws the same lines. Best evidence (G391): the enum value is AMD's (`gfx103.json` DI_PT_LINELOOP 18, PAL
//!   `gfx9_plus_merged_enum.h`), radv counts it as a primitive of two vertices advancing by one (`radv_cmd_buffer.c` primitive vertex table `{2, 1}`, the
//!   line strip's own row), and the loop is the OpenGL line loop (the closing line joins the last vertex to the first); fewer than two vertices draw nothing.
//!   * A draw that is not indexed (DRAW_INDEX_AUTO) has its indices generated on the device (`ARGS_INDEX_GENERATE`): 0 .. n-1 and 0 again, as an indexed
//!     draw whose `vertexOffset` is GE_INDX_OFFSET (the vertex number the hardware counts from).
//!   * With the primitive restart on, each restart-delimited segment closes on its own first index (the strip rules: a restart ends the strip, the
//!     closing line is part of the loop it closes): the walking form (`ARGS_INDEX_WALK_LOOP`) writes `first` after each segment of two or more elements
//!     and a restart after it; a segment of one element has no line.
//! * A rectangle list (types 7 and 17) with the primitive restart on: a restart ends the current rectangle (a primitive of a strip is ended by a restart,
//!   Vulkan Primitive Restart), so only the complete groups of three elements of a segment are rectangles. The walking form (`ARGS_INDEX_WALK_RECT`)
//!   writes those groups compacted and pads the rest with groups of three zeros (a rectangle with three equal corners has no area); the draw then has no
//!   restart in its indices and its state has none.
//!
//! * A restart line loop or restart rectangle list over more than [`MAX_WALK_ELEMS`] elements, and every one of an indirect draw (the records' ranges are
//!   written by the GPU): the scanning form (`rdna::kernels::ARGS_FORM_SCAN`), a prefix sum over the restarts made by many jobs in two phases (the second
//!   phase is a resolver batch of its own, after the first's barrier). An indirect draw's records get one range each: the rewritten indices of record `r`
//!   are the slots `r * cap ..` of the rewritten buffer, and the device writes the record's index count and first index (never a CPU read of GPU memory).
//!
//! Cost per draw: only the draws that need a form (none of the saved frames): a parallel form is `ceil(n / per_job)` jobs in the resolver batch the draw
//! already joins (no new dispatch, no new barrier: the batch's closing barrier makes every write visible to index reads; a job makes 256 outputs, more
//! when the draw is so long that 1024 jobs would not do), a walking form is one job of `n` serial steps (at most [`MAX_WALK_ELEMS`] elements), a scanning
//! form is two dispatches (the second a batch of its own: two barriers and one more job table) of at most [`MAX_JOBS`] jobs each, every job reading
//! about `n / jobs` elements twice (the summaries, then the block) and the `B` summaries of its record, 16 bytes of the args ring per cell, 4 bytes of
//! the args ring per output index (a range the ring cannot hold gets a buffer of its own, freed with the frame), one range bound as `UINT32`. Every
//! other draw pays one comparison of the register words.

use super::*;

/// The most jobs of one parallel rewrite: the jobs of a longer range make more than [`rdna::kernels::ARGS_INDEX_PER_JOB`] outputs each (a job is one
/// invocation that loops over its outputs, so any count is exact), and the draw's job count stays within what the resolver batch holds.
pub(super) const MAX_JOBS: u32 = 1024;

/// The most source elements of the serial walking form (one invocation reads them in order): 65536 serial steps. A longer range is the scanning form's
/// (many jobs), never cut and never refused for its length.
pub(super) const MAX_WALK_ELEMS: u32 = 1 << 16;

/// The elements of one block of the scanning form at least (a job reads a block twice): ranges shorter than this are one block.
pub(super) const SCAN_BLOCK_ELEMS: u32 = 256;

/// The most output indices of a scanning form's rewritten buffer (all records together): 2^28 indices, 1 GiB of the args ring. Over it the draw stops by
/// name (`index_scan_over_budget`): the device memory an indirect draw's per-record output regions (the records' index counts are written by the GPU, so
/// each record gets the room its longest possible range needs) or a direct draw's output needs; no length of one range is a cap.
pub(super) const MAX_SCAN_OUT_ELEMS: u64 = 1 << 28;

/// How the device makes the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shape {
    /// One output per source element (and the closing one): `ceil(n / per_job)` independent jobs.
    Parallel,
    /// A line loop of a draw that is not indexed: the outputs are the ordinals 0 .. n-1 and 0 again (no source).
    Generated,
    /// A line loop with the primitive restart: one walking job, each segment closed by its first element.
    WalkLoop,
    /// A rectangle list with the primitive restart: one walking job, the complete groups of three of each segment.
    WalkRect,
    /// The walking forms by scan (`rdna::kernels::ARGS_FORM_SCAN`): many jobs in two phases. `lines`: a line loop, else a rectangle list. `records`: the
    /// records of an indirect draw, each its own range with its own output region (0: the one range of a direct draw).
    Scan { lines: bool, records: u32 },
}

/// What the draw's index range becomes on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IndexRewrite {
    /// Elements of the source range (the draw's index count; an indirect draw's whole bound range; a generated range's vertex count).
    pub elems: u32,
    /// Bytes of one source element (1, 2 or 4).
    pub width: u64,
    /// The compare value of a restart: the element equal to it becomes the 32-bit restart index (walking forms: the element that ends a segment).
    pub reset: Option<u32>,
    /// The first element comes again after the last (a line loop without a restart).
    pub append_first: bool,
    /// Every element that is not the restart index is written as `element - delta` and the draw adds `delta` to its vertex offset (a 32-bit custom compare).
    pub delta: u32,
    pub shape: Shape,
}

impl IndexRewrite {
    /// A rewrite of `elems` elements of `width` bytes in the parallel shape.
    pub fn parallel(elems: u32, width: u64, reset: Option<u32>, append_first: bool, delta: u32) -> IndexRewrite {
        IndexRewrite { elems, width, reset, append_first, delta, shape: Shape::Parallel }
    }

    /// Whether one walking job makes the output.
    pub fn walks(&self) -> bool {
        matches!(self.shape, Shape::WalkLoop | Shape::WalkRect)
    }

    /// Whether the scanning form makes the output (two phases of jobs).
    pub fn scans(&self) -> bool {
        matches!(self.shape, Shape::Scan { .. })
    }

    /// Whether the walking forms' output is by scan over the records of an indirect draw.
    pub fn is_record_scan(&self) -> bool {
        matches!(self.shape, Shape::Scan { records, .. } if records > 0)
    }

    /// The walking form of this rewrite made a scan: a range over [`MAX_WALK_ELEMS`] elements, or the ranges of the `records` of an indirect draw (0: a
    /// direct draw). Every other form is as it was.
    pub fn scanned(self, records: u32) -> IndexRewrite {
        match self.shape {
            Shape::WalkLoop => IndexRewrite { shape: Shape::Scan { lines: true, records }, ..self },
            Shape::WalkRect => IndexRewrite { shape: Shape::Scan { lines: false, records }, ..self },
            Shape::Scan { lines, .. } => IndexRewrite { shape: Shape::Scan { lines, records }, ..self },
            _ => self,
        }
    }

    /// Output indices of one range of the walking forms (every one is written, the padding included): every restart element writes at most itself and a
    /// closing index, every other element itself: at most one more for every two elements (a closing index needs a segment of two, and the last segment
    /// needs none after it); a rectangle list's complete groups of three.
    fn region_elems(&self, lines: bool) -> u64 {
        let n = u64::from(self.elems);
        if lines { n + n / 2 } else { n / 3 * 3 }
    }

    /// Output indices (32 bits each; every one is written, the padding included). A scan's are those of every record's region.
    pub fn out_elems(&self) -> u32 {
        match self.shape {
            Shape::Parallel | Shape::Generated => self.elems + u32::from(self.append_first),
            Shape::WalkLoop => self.region_elems(true) as u32,
            Shape::WalkRect => self.region_elems(false) as u32,
            Shape::Scan { lines, records } => (self.region_elems(lines) * u64::from(records.max(1))).min(u64::from(u32::MAX)) as u32,
        }
    }

    /// The same count without the clamp.
    pub fn out_elems_wide(&self) -> u64 {
        match self.shape {
            Shape::Scan { lines, records } => self.region_elems(lines) * u64::from(records.max(1)),
            _ => u64::from(self.out_elems()),
        }
    }

    /// The output indices of one record's region (the scan's `cap`; the whole output of everything else).
    pub fn region(&self) -> u32 {
        match self.shape {
            Shape::Scan { lines, .. } => self.region_elems(lines).min(u64::from(u32::MAX)) as u32,
            _ => self.out_elems(),
        }
    }

    /// The records of an indirect draw's scan, or 1 (a direct draw's one range).
    fn scan_records(&self) -> u32 {
        match self.shape {
            Shape::Scan { records, .. } => records.max(1),
            _ => 1,
        }
    }

    /// Blocks of one range of the scan: a direct draw's range in blocks of [`SCAN_BLOCK_ELEMS`] (at most [`MAX_JOBS`]); an indirect draw's records share the
    /// jobs, so `MAX_JOBS / records` blocks of each (at least 1: a record is then one serial walk, the records in parallel), never more than its longest
    /// possible range needs.
    pub fn scan_blocks(&self) -> u32 {
        let by_length = self.elems.div_ceil(SCAN_BLOCK_ELEMS).clamp(1, MAX_JOBS);
        by_length.min((MAX_JOBS / self.scan_records()).max(1))
    }

    /// Cells of the scan (record, block): what the jobs share.
    pub fn scan_cells(&self) -> u64 {
        u64::from(self.scan_records()) * u64::from(self.scan_blocks())
    }

    /// Jobs of each phase of the scan: one per cell up to [`MAX_JOBS`], then each job takes cells in turn.
    pub fn scan_jobs(&self) -> u32 {
        self.scan_cells().min(u64::from(MAX_JOBS)) as u32
    }

    /// Bytes of the scan's block summaries (16 a cell).
    pub fn scan_summary_bytes(&self) -> u64 {
        16 * self.scan_cells()
    }

    /// Whether the scan's output is within [`MAX_SCAN_OUT_ELEMS`] (the draw stops by name over it).
    pub fn scan_fits(&self) -> bool {
        self.out_elems_wide() <= MAX_SCAN_OUT_ELEMS
    }

    /// Outputs of one parallel job.
    pub fn per_job(&self) -> u32 {
        rdna::kernels::ARGS_INDEX_PER_JOB.max(self.out_elems().div_ceil(MAX_JOBS))
    }

    /// Jobs of the resolver batch it needs (a scan's first phase: the second phase is another batch, [`IndexRewrite::second_phase_jobs`]).
    pub fn jobs(&self) -> usize {
        if self.scans() {
            self.scan_jobs() as usize
        } else if self.walks() {
            1
        } else {
            self.out_elems().div_ceil(self.per_job()) as usize
        }
    }

    /// Jobs of the scan's second phase (a batch of its own, after the first's barrier); 0 for every other form.
    pub fn second_phase_jobs(&self) -> usize {
        if self.scans() { self.scan_jobs() as usize } else { 0 }
    }

    /// Args ring bytes it needs (4 per output index).
    pub fn ring_bytes(&self) -> u64 {
        4 * u64::from(self.out_elems())
    }

    /// The vertex offset the draw adds for the rewrite (`delta`, as the two's complement `i32` the draw call takes).
    pub fn vertex_offset(&self) -> i32 {
        self.delta as i32
    }

    /// The job flags for every job of the rewrite.
    pub fn flags(&self) -> u32 {
        (if self.reset.is_some() { rdna::kernels::ARGS_INDEX_RESTART } else { 0 })
            | (if self.append_first { rdna::kernels::ARGS_INDEX_APPEND_FIRST } else { 0 })
            | match self.shape {
                Shape::Parallel => 0,
                Shape::Generated => rdna::kernels::ARGS_INDEX_GENERATE,
                Shape::WalkLoop => rdna::kernels::ARGS_INDEX_WALK_LOOP,
                Shape::WalkRect => rdna::kernels::ARGS_INDEX_WALK_RECT,
                Shape::Scan { lines: true, .. } => rdna::kernels::ARGS_INDEX_WALK_LOOP,
                Shape::Scan { lines: false, .. } => rdna::kernels::ARGS_INDEX_WALK_RECT,
            }
    }
}

/// What a draw's indices need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IndexForm {
    /// The indices as they are (every draw today).
    Plain,
    /// A device rewrite of the range.
    Rewrite(IndexRewrite),
    /// Nothing is drawn (a line loop of fewer than two vertices, a rectangle list of fewer than three).
    Nothing,
}

/// Whether the primitive type is a line loop (DI_PT_LINELOOP).
#[inline]
pub(super) fn is_line_loop(regs: &Regs) -> bool {
    regs.get(Space::Uc, 0x242) & 0x3F == 18
}

/// The compare value of a custom reset index of an index of `width` bytes: MATCH_ALL_BITS clear compares the low `width` bytes of the word, set the whole
/// word (`drawstate::restart_mode` tells which of the two is custom).
#[inline]
pub(super) fn compare_value(reset_en: u32, word: u32, width: u64) -> u32 {
    if reset_en & 2 != 0 { word } else { word & super::super::drawstate::index_ones(width) }
}

/// The rebase of a range: 0, except a 32-bit range whose compare value is some other index than all ones (`compare + 1`, wrapping).
#[inline]
fn rebase(mode: super::super::drawstate::Restart, width: u64, compare: u32) -> u32 {
    if width == 4 && mode == super::super::drawstate::Restart::Custom { compare.wrapping_add(1) } else { 0 }
}

/// The form of an indexed draw of `elems` indices of `width` bytes under the registers. A draw that needs no rewrite is `Plain`.
pub(super) fn index_form(regs: &Regs, width: u64, elems: u32) -> Result<IndexForm, &'static str> {
    use super::super::drawstate as ds;
    let reset_en = targets::ctx(regs, 0x28A94);
    let word = targets::ctx(regs, 0x2840C);
    let mode = ds::restart_mode(reset_en, word, width);
    let compare = compare_value(reset_en, word, width);
    let delta = rebase(mode, width, compare);
    let prim = regs.get(Space::Uc, 0x242) & 0x3F;
    if prim == 18 {
        if mode != ds::Restart::Off {
            // Each restart-delimited segment closes on its own first element; a segment needs two elements to have a line.
            if elems < 2 {
                return Ok(IndexForm::Nothing);
            }
            return Ok(IndexForm::Rewrite(IndexRewrite { elems, width, reset: Some(compare), append_first: false, delta, shape: Shape::WalkLoop }));
        }
        if elems < 2 {
            return Ok(IndexForm::Nothing);
        }
        return Ok(IndexForm::Rewrite(IndexRewrite::parallel(elems, width, None, true, 0)));
    }
    if matches!(prim, 7 | 17) {
        if mode == ds::Restart::Off {
            return Ok(IndexForm::Plain);
        }
        if elems < 3 {
            return Ok(IndexForm::Nothing);
        }
        return Ok(IndexForm::Rewrite(IndexRewrite { elems, width, reset: Some(compare), append_first: false, delta, shape: Shape::WalkRect }));
    }
    if mode == ds::Restart::Custom && (1..=6).contains(&prim) {
        return Ok(IndexForm::Rewrite(IndexRewrite::parallel(elems, width, Some(compare), false, delta)));
    }
    Ok(IndexForm::Plain)
}

/// The plan of a draw's index range: `None` nothing to draw (a line loop of fewer than two vertices), `Some(None)` the range as it is, `Some(Some(r))` the
/// rewrite. A walking form over [`MAX_WALK_ELEMS`] elements is the scanning form (many jobs: no length is a cap); a rewrite under WhatIf (`what_if`) and a
/// scan over the output budget ([`MAX_SCAN_OUT_ELEMS`]) stop by name.
pub(super) fn plan(regs: &Regs, width: u64, elems: u32, what_if: bool) -> Result<Option<Option<IndexRewrite>>, &'static str> {
    match index_form(regs, width, elems)? {
        IndexForm::Plain => Ok(Some(None)),
        IndexForm::Nothing => Ok(None),
        IndexForm::Rewrite(r) => {
            if what_if {
                return Err(refusal::INDEX_REWRITE_WHAT_IF);
            }
            let r = if r.walks() && r.elems > MAX_WALK_ELEMS { r.scanned(0) } else { r };
            if r.scans() && !r.scan_fits() {
                return Err(refusal::INDEX_SCAN_OVER_BUDGET);
            }
            Ok(Some(Some(r)))
        }
    }
}

/// The plan of an indirect draw's index range of `elems` elements and `records` records (the packet's count): every record's range is the ranges the GPU
/// wrote, so the walking forms are the scanning form over the records, each with an output region of its longest possible range; the parallel rewrite of a
/// custom reset index and the plain range are as for a direct draw. A line loop and a rectangle list without the restart are not rewritten here.
pub(super) fn plan_indirect(regs: &Regs, width: u64, elems: u32, records: u32, what_if: bool) -> Result<Option<IndexRewrite>, &'static str> {
    match plan(regs, width, elems, what_if)? {
        None | Some(None) => Ok(None),
        Some(Some(r)) if r.walks() || r.scans() => {
            let r = r.scanned(records);
            if !r.scan_fits() {
                return Err(refusal::INDEX_SCAN_OVER_BUDGET);
            }
            Ok(Some(r))
        }
        Some(Some(r)) => Ok(Some(r)),
    }
}

/// Reuse the ordered GPU index conversion when the source is UINT8 and
/// Vulkan only accepts wider indices. Existing loop/rectangle plans already
/// convert the data. Otherwise keep ordinals and translate the restart value.
pub(super) fn widen_if_needed(
    regs: &Regs, width: u64, elems: u32, index8: bool, existing: Option<IndexRewrite>,
) -> Option<IndexRewrite> {
    if existing.is_some() || width != 1 || elems == 0 || index8 {
        return existing;
    }
    use super::super::drawstate as ds;
    let enable = targets::ctx(regs, 0x28A94);
    let word = targets::ctx(regs, 0x2840C);
    let restart = (ds::restart_mode(enable, word, width) != ds::Restart::Off)
        .then(|| compare_value(enable, word, width));
    Some(IndexRewrite::parallel(elems, width, restart, false, 0))
}

/// The plan of a line loop's generated indices (DRAW_INDEX_AUTO of type 18) of `vertices` vertices: `None` for fewer than two (nothing is drawn).
pub(super) fn auto_plan(vertices: u32, what_if: bool) -> Result<Option<IndexRewrite>, &'static str> {
    if vertices < 2 {
        return Ok(None);
    }
    if what_if {
        return Err(refusal::INDEX_REWRITE_WHAT_IF);
    }
    Ok(Some(IndexRewrite { elems: vertices, width: 4, reset: None, append_first: true, delta: 0, shape: Shape::Generated }))
}

/// The jobs of one rewrite: `src` is the device address of the source range's first element (0 for a generated range), `dst` the ring place the output
/// starts at (`block` of each parallel job is its own slice of it), `guest` the source range's guest address (for the report).
pub(super) fn jobs(r: &IndexRewrite, src: u64, guest: u64, dst: (vk::Buffer, u64)) -> Vec<Job> {
    let job = |first: u32, count: u32, at: u64| {
        let a = resolve::ArgsJob {
            src: if r.shape == Shape::Generated { 0 } else { src + u64::from(first) * r.width },
            guest,
            form: rdna::kernels::ARGS_FORM_INDEX,
            count,
            flags: r.flags(),
            src_stride: r.width as u32,
            dst_stride: 4,
            // The rebase (`rdna::kernels::ARGS_INDEX_DELTA`).
            index_elems: r.delta,
            count_src: 0,
            count_dst: 0, tail_dst: 0, empty_last: 0,
            limits: [r.reset.unwrap_or(0), r.elems, first],
            local: [1; 3],
        };
        Job::args(a, (dst.0, at))
    };
    if r.walks() {
        return vec![job(0, r.out_elems(), dst.1)];
    }
    let per = r.per_job();
    (0..r.jobs() as u32)
        .map(|k| {
            let first = k * per;
            job(first, (r.out_elems() - first).min(per), dst.1 + 4 * u64::from(first))
        })
        .collect()
}

/// Where a scanning rewrite's data is, on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ScanPlace {
    /// The device address of the bound index range's first element, and its guest address (for the report).
    pub src: u64,
    pub guest: u64,
    /// The block summaries (device address, [`IndexRewrite::scan_summary_bytes`] bytes) and the rewritten indices (the ring place `out` and its address).
    pub summary: u64,
    pub out: (vk::Buffer, u64),
    pub out_addr: u64,
    /// An indirect draw's records: the GPU-written source records (device address, stride), the output records the copy made (device address, stride), the
    /// count word (device address, 0 if none), the elements of the bound range the records are checked against, and the flags of the record checks
    /// (`ARGS_ZERO_VERTEX`, `ARGS_ZERO_INSTANCE`, `ARGS_COUNT_WORD`). `None`: a direct draw's one range.
    pub records: Option<ScanRecords>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ScanRecords {
    pub src: u64,
    pub src_stride: u32,
    pub dst: u64,
    pub dst_stride: u32,
    pub count_word: u64,
    pub bound_elems: u32,
    pub flags: u32,
}

/// The jobs of one phase of a scanning rewrite: phase A (`second` false: the block summaries) or phase B (the fold and the output). Each job takes the cells
/// `job, job + jobs, ..` of the (record, block) grid; the second phase is recorded as a batch of its own (`Resolver::close_batch`).
pub(super) fn scan_jobs(r: &IndexRewrite, place: &ScanPlace, second: bool) -> Vec<Job> {
    let jobs = r.scan_jobs();
    let records = r.scan_records();
    (0..jobs)
        .map(|job| {
            let rec = place.records;
            let flags = r.flags()
                | if second { rdna::kernels::ARGS_SCAN_WRITE } else { rdna::kernels::ARGS_SCAN_COUNT }
                | rec.map_or(0, |x| x.flags | rdna::kernels::ARGS_SCAN_RECORDS);
            let a = resolve::ArgsJob {
                src: place.src,
                guest: place.guest,
                form: rdna::kernels::ARGS_FORM_SCAN,
                count: records,
                flags,
                src_stride: r.width as u32,
                dst_stride: rec.map_or(0, |x| x.dst_stride),
                // The rebase (`rdna::kernels::ARGS_INDEX_DELTA`).
                index_elems: r.delta,
                count_src: rec.map_or(0, |x| x.count_word),
                count_dst: 0,
                tail_dst: 0,
                empty_last: 0,
                limits: [r.reset.unwrap_or(0), r.elems, 0],
                local: [1; 3],
            };
            let words = scan_words(r, place, job, jobs);
            Job::args_scan(a, &words, place.out)
        })
        .collect()
}

/// The scan words of job `job` of `jobs` (`rdna::kernels::ARGS_SCAN` onward).
fn scan_words(r: &IndexRewrite, place: &ScanPlace, job: u32, jobs: u32) -> [u32; 15] {
    let rec = place.records;
    let (src, dst) = rec.map_or((0, 0), |x| (x.src, x.dst));
    [
        job,
        jobs,
        r.scan_cells() as u32,
        r.scan_blocks(),
        place.summary as u32,
        (place.summary >> 32) as u32,
        place.out_addr as u32,
        (place.out_addr >> 32) as u32,
        r.region(),
        src as u32,
        (src >> 32) as u32,
        rec.map_or(0, |x| x.src_stride),
        dst as u32,
        (dst >> 32) as u32,
        rec.map_or(0, |x| x.bound_elems),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::drawstate::index_ones;

    fn regs(prim: u32, index_type: u32, reset_en: u32, word: u32) -> Regs {
        let mut r = Regs::new();
        r.set(Space::Uc, 0x242, prim);
        r.set(Space::Uc, 0x243, index_type);
        r.set(Space::Ctx, (0x28A94 - 0x28000) / 4, reset_en);
        r.set(Space::Ctx, (0x2840C - 0x28000) / 4, word);
        r
    }

    const WIDTHS: [(u32, u64); 3] = [(2, 1), (0, 2), (1, 4)];
    const WORDS: [u32; 13] = [0, 1, 0x1234, 0xFE, 0xFF, 0x100, 0xFFFE, 0xFFFF, 0x1_0000, 0x1234_FFFF, 0xFFFF_0000, 0xFFFF_FFFE, u32::MAX];

    /// Every width and compare: a custom reset index at 8, 16 and 32 bits is a parallel rewrite whose compare value is the word under MATCH_ALL_BITS, the
    /// 32-bit one rebased by the compare plus one; all ones and a word above all ones change nothing; a clear RESET_EN is plain whatever the word.
    #[test]
    fn custom_reset_index_is_rewritten_to_all_ones_at_every_width() {
        for (index_type, width) in WIDTHS {
            let ones = index_ones(width);
            for reset_en in [0u32, 1, 2, 3] {
                for word in WORDS {
                    for prim in [1u32, 2, 3, 4, 5, 6] {
                        let got = index_form(&regs(prim, index_type, reset_en, word), width, 10);
                        let active = reset_en & 1 != 0;
                        let custom = if reset_en & 2 != 0 { word < ones } else { word & ones != ones };
                        let compare = if reset_en & 2 != 0 { word } else { word & ones };
                        let want = if !active || !custom {
                            IndexForm::Plain
                        } else {
                            let delta = if width == 4 { compare.wrapping_add(1) } else { 0 };
                            IndexForm::Rewrite(IndexRewrite::parallel(10, width, Some(compare), false, delta))
                        };
                        assert_eq!(got, Ok(want), "width {width} reset_en {reset_en} word {word:#x} prim {prim}");
                    }
                }
            }
        }
        // A primitive without a restart (a point list is 1, but the other types are not 1 to 6) is plain here.
        assert_eq!(index_form(&regs(0x15, 0, 1, 0x1234), 2, 10), Ok(IndexForm::Plain));
    }

    /// A line loop without the restart is the line strip over its indices and the first one again (every count), nothing for fewer than two.
    #[test]
    fn line_loop_is_a_strip_closed_by_its_first_index() {
        for (index_type, width) in WIDTHS {
            for n in [0u32, 1, 2, 3, 5, 256, 257, 1 << 20, (1 << 20) + 1] {
                let got = index_form(&regs(18, index_type, 0, 0), width, n);
                if n < 2 {
                    assert_eq!(got, Ok(IndexForm::Nothing), "n {n}");
                } else {
                    let want = IndexRewrite::parallel(n, width, None, true, 0);
                    assert_eq!(got, Ok(IndexForm::Rewrite(want)), "n {n}");
                    assert_eq!(want.out_elems(), n + 1);
                    assert_eq!(want.jobs() as u32, (n + 1).div_ceil(want.per_job()));
                }
            }
        }
    }

    /// A line loop with the restart on closes each restart-delimited segment on its own first index: one walking job, a restart element ends the segment, at
    /// every width and for both compare forms (all ones and a custom value).
    #[test]
    fn line_loop_with_a_restart_walks_and_closes_every_segment() {
        for (index_type, width) in WIDTHS {
            let ones = index_ones(width);
            for (reset_en, word, compare) in [(1u32, u32::MAX, ones), (1, 0x1234 & ones, 0x1234 & ones), (3, 0x12, 0x12)] {
                let got = index_form(&regs(18, index_type, reset_en, word), width, 9).unwrap();
                let delta = if width == 4 && compare != ones { compare.wrapping_add(1) } else { 0 };
                let want = IndexRewrite { elems: 9, width, reset: Some(compare), append_first: false, delta, shape: Shape::WalkLoop };
                assert_eq!(got, IndexForm::Rewrite(want), "width {width} word {word:#x}");
                assert!(want.walks());
                assert_eq!(want.out_elems(), 13);
                assert_eq!(want.jobs(), 1);
                assert_eq!(want.flags(), rdna::kernels::ARGS_INDEX_RESTART | rdna::kernels::ARGS_INDEX_WALK_LOOP);
            }
            // The restart that no index can match (a word above all ones under MATCH_ALL_BITS) is the loop without one.
            if width < 4 {
                assert_eq!(index_form(&regs(18, index_type, 3, ones + 1), width, 9), Ok(IndexForm::Rewrite(IndexRewrite::parallel(9, width, None, true, 0))));
            }
            assert_eq!(index_form(&regs(18, index_type, 1, 5), width, 1), Ok(IndexForm::Nothing));
        }
    }

    /// A rectangle list is plain without the restart; with it a restart ends the current rectangle (the walking form), nothing under three elements.
    #[test]
    fn rect_list_with_a_restart_walks_and_drops_the_incomplete_rectangle() {
        for prim in [7u32, 17] {
            for (index_type, width) in WIDTHS {
                assert_eq!(index_form(&regs(prim, index_type, 0, 0), width, 9), Ok(IndexForm::Plain));
                let got = index_form(&regs(prim, index_type, 1, u32::MAX), width, 10).unwrap();
                let want = IndexRewrite { elems: 10, width, reset: Some(index_ones(width)), append_first: false, delta: 0, shape: Shape::WalkRect };
                assert_eq!(got, IndexForm::Rewrite(want));
                assert_eq!(want.out_elems(), 9);
                assert_eq!(want.flags(), rdna::kernels::ARGS_INDEX_RESTART | rdna::kernels::ARGS_INDEX_WALK_RECT);
                assert_eq!(index_form(&regs(prim, index_type, 1, u32::MAX), width, 2), Ok(IndexForm::Nothing));
            }
        }
    }

    /// The plan makes a walking form over [`MAX_WALK_ELEMS`] elements the scanning form (no length is a cap), stops a scan over the output budget by name,
    /// and every rewrite under WhatIf by name; a parallel rewrite has no cap.
    #[test]
    fn the_walk_over_65536_is_a_scan_and_whatif_and_the_budget_name_what_they_stop() {
        let walk = regs(18, 0, 1, u32::MAX);
        let at_cap = plan(&walk, 2, MAX_WALK_ELEMS, false).unwrap().unwrap().unwrap();
        assert!(at_cap.walks() && !at_cap.scans(), "up to the cap the one serial job");
        let over = plan(&walk, 2, MAX_WALK_ELEMS + 1, false).unwrap().unwrap().unwrap();
        assert_eq!(over.shape, Shape::Scan { lines: true, records: 0 });
        assert!(!over.walks() && over.scans() && !over.is_record_scan());
        assert_eq!(over.out_elems(), MAX_WALK_ELEMS + 1 + (MAX_WALK_ELEMS + 1) / 2);
        assert_eq!(over.flags(), rdna::kernels::ARGS_INDEX_RESTART | rdna::kernels::ARGS_INDEX_WALK_LOOP);
        let rect = regs(7, 0, 1, u32::MAX);
        let rect_over = plan(&rect, 2, 1_000_000, false).unwrap().unwrap().unwrap();
        assert_eq!(rect_over.shape, Shape::Scan { lines: false, records: 0 });
        assert_eq!(rect_over.out_elems(), 999_999);
        // The budget: 2^28 output indices.
        assert_eq!(plan(&walk, 2, 200_000_000, false), Err(refusal::INDEX_SCAN_OVER_BUDGET));
        assert!(plan(&walk, 2, 150_000_000, false).unwrap().unwrap().is_some());
        assert_eq!(plan(&walk, 2, 10, true), Err(refusal::INDEX_REWRITE_WHAT_IF));
        let big = regs(18, 0, 0, 0);
        let r = plan(&big, 2, 5_000_000, false).unwrap().unwrap().unwrap();
        assert_eq!(r.out_elems(), 5_000_001);
        assert!(r.jobs() as u32 <= MAX_JOBS);
        assert!(r.per_job() > rdna::kernels::ARGS_INDEX_PER_JOB);
        // Must change nothing: a plain draw plans plain, whatever WhatIf says.
        assert_eq!(plan(&regs(4, 0, 0, 0), 2, 10, true), Ok(Some(None)));
        assert_eq!(auto_plan(1, false), Ok(None));
        assert_eq!(auto_plan(5, true), Err(refusal::INDEX_REWRITE_WHAT_IF));
        assert_eq!(auto_plan(5, false).unwrap().unwrap().out_elems(), 6);
    }

    /// An indirect draw's records are ranges the GPU wrote: the walking forms are the scanning form over the records, each with an output region of the
    /// bound range's longest possible walk; the parallel rewrite and the plain range are as for a direct draw, and a draw with no restart is not rewritten
    /// here (its closing lines are the args job's).
    #[test]
    fn an_indirect_restart_line_loop_and_rect_list_are_scans_over_the_records() {
        let walk = regs(18, 0, 1, u32::MAX);
        let r = plan_indirect(&walk, 2, 100, 3, false).unwrap().unwrap();
        assert_eq!(r.shape, Shape::Scan { lines: true, records: 3 });
        assert!(r.is_record_scan() && r.scans());
        assert_eq!((r.region(), r.out_elems()), (150, 450));
        let rect = plan_indirect(&regs(17, 0, 1, u32::MAX), 2, 100, 4, false).unwrap().unwrap();
        assert_eq!(rect.shape, Shape::Scan { lines: false, records: 4 });
        assert_eq!((rect.region(), rect.out_elems()), (99, 396));
        // The jobs share the cells: at most 1024 jobs of each phase, a job takes cells in turn, at least one block of each record.
        for (elems, records) in [(100u32, 1u32), (100, 3), (1_000_000, 1), (1_000_000, 7), (1_000_000, 5000), (10, 100_000)] {
            let r = IndexRewrite { elems, width: 2, reset: Some(0xFFFF), append_first: false, delta: 0, shape: Shape::Scan { lines: true, records } };
            assert!(r.scan_blocks() >= 1 && r.scan_blocks() <= MAX_JOBS);
            assert_eq!(r.scan_cells(), u64::from(records) * u64::from(r.scan_blocks()));
            assert!(r.scan_jobs() >= 1 && r.scan_jobs() <= MAX_JOBS && u64::from(r.scan_jobs()) <= r.scan_cells());
            assert_eq!((r.jobs(), r.second_phase_jobs()), (r.scan_jobs() as usize, r.scan_jobs() as usize));
            assert_eq!(r.scan_summary_bytes(), 16 * r.scan_cells());
            assert!(u64::from(r.scan_blocks()) * u64::from(SCAN_BLOCK_ELEMS) < u64::from(elems) + u64::from(SCAN_BLOCK_ELEMS), "no block is empty for want of elements");
        }
        // A direct 1 000 000 range: 3907 blocks wanted, 1024 taken (blocks of 977 elements).
        let direct = IndexRewrite { elems: 1_000_000, width: 4, reset: Some(1), append_first: false, delta: 0, shape: Shape::Scan { lines: true, records: 0 } };
        assert_eq!((direct.scan_blocks(), direct.scan_jobs(), direct.scan_cells()), (1024, 1024, 1024));
        // The output over the budget stops by name: 2^28 indices in all.
        assert_eq!(plan_indirect(&walk, 2, 65_000, 5000, false), Err(refusal::INDEX_SCAN_OVER_BUDGET));
        assert!(plan_indirect(&walk, 2, 65_000, 1000, false).unwrap().unwrap().scan_fits());
        // Under WhatIf, by name; a parallel rewrite (a custom reset index of a list) stays parallel; a plain range and a loop without the restart are not
        // rewritten by the plan of the range (the closing lines are the args job's).
        assert_eq!(plan_indirect(&walk, 2, 100, 3, true), Err(refusal::INDEX_REWRITE_WHAT_IF));
        let custom = plan_indirect(&regs(4, 0, 1, 0x1234), 2, 100, 3, false).unwrap().unwrap();
        assert_eq!(custom, IndexRewrite::parallel(100, 2, Some(0x1234), false, 0));
        assert_eq!(plan_indirect(&regs(4, 0, 0, 0), 2, 100, 3, false), Ok(None));
        assert!(plan_indirect(&regs(18, 0, 0, 0), 2, 100, 3, false).unwrap().is_some_and(|r| !r.scans()), "a loop without the restart is the generated-first parallel form");
        assert_eq!(plan_indirect(&regs(7, 0, 0, 0), 2, 100, 3, false), Ok(None));
    }

    /// The scan jobs of both phases: every cell has a job (`job, job + jobs, ..`), the flags tell the phase and the records, the words say where the summaries,
    /// the output and the records are.
    #[test]
    fn scan_jobs_carry_the_phase_the_cells_and_the_places() {
        let r = IndexRewrite { elems: 1000, width: 2, reset: Some(0xFFFF), append_first: false, delta: 0, shape: Shape::Scan { lines: true, records: 3 } };
        let place = ScanPlace {
            src: 0x1000, guest: 0x4000, summary: 0x9_0000_0100, out: (vk::Buffer::null(), 0x40), out_addr: 0x7_0000_0040,
            records: Some(ScanRecords { src: 0x2000, src_stride: 20, dst: 0x3000_0010, dst_stride: 20, count_word: 0x2F00, bound_elems: 1000, flags: rdna::kernels::ARGS_ZERO_VERTEX | rdna::kernels::ARGS_COUNT_WORD }),
        };
        for second in [false, true] {
            let jobs = scan_jobs(&r, &place, second);
            assert_eq!(jobs.len(), r.scan_jobs() as usize);
            let mut cells = std::collections::BTreeSet::new();
            for (k, j) in jobs.iter().enumerate() {
                let a = j.args.as_ref().unwrap();
                assert_eq!(a.form, rdna::kernels::ARGS_FORM_SCAN);
                let phase = if second { rdna::kernels::ARGS_SCAN_WRITE } else { rdna::kernels::ARGS_SCAN_COUNT };
                assert_eq!(a.flags, rdna::kernels::ARGS_INDEX_RESTART | rdna::kernels::ARGS_INDEX_WALK_LOOP | phase | rdna::kernels::ARGS_SCAN_RECORDS | rdna::kernels::ARGS_ZERO_VERTEX | rdna::kernels::ARGS_COUNT_WORD);
                assert_eq!((a.src, a.count, a.src_stride, a.dst_stride, a.count_src, a.limits[0]), (0x1000, 3, 2, 20, 0x2F00, 0xFFFF));
                let w = &j.scan;
                assert_eq!(w.len(), rdna::kernels::ARGS_SCAN_WORDS as usize);
                assert_eq!((w[0], w[1], u64::from(w[2]), w[3]), (k as u32, r.scan_jobs(), r.scan_cells(), r.scan_blocks()));
                assert_eq!(u64::from(w[4]) | u64::from(w[5]) << 32, 0x9_0000_0100);
                assert_eq!(u64::from(w[6]) | u64::from(w[7]) << 32, 0x7_0000_0040);
                assert_eq!((w[8], w[11], w[14]), (1500, 20, 1000));
                assert_eq!(u64::from(w[9]) | u64::from(w[10]) << 32, 0x2000);
                assert_eq!(u64::from(w[12]) | u64::from(w[13]) << 32, 0x3000_0010);
                let mut cell = k as u32;
                while u64::from(cell) < r.scan_cells() {
                    assert!(cells.insert(cell), "cell {cell} twice");
                    cell += r.scan_jobs();
                }
            }
            assert_eq!(cells.len() as u64, r.scan_cells(), "every cell once");
        }
        // A direct draw's range: no records, the one range of the job.
        let direct = IndexRewrite { elems: 70_000, width: 4, reset: Some(7), append_first: false, delta: 8, shape: Shape::Scan { lines: false, records: 0 } };
        let place = ScanPlace { records: None, ..place };
        let jobs = scan_jobs(&direct, &place, true);
        let a = jobs[0].args.as_ref().unwrap();
        assert_eq!((a.flags, a.count, a.index_elems, a.limits), (rdna::kernels::ARGS_INDEX_RESTART | rdna::kernels::ARGS_INDEX_WALK_RECT | rdna::kernels::ARGS_SCAN_WRITE, 1, 8, [7, 70_000, 0]));
        assert_eq!((jobs[0].scan[8], jobs[0].scan[14]), (69_999, 0));
    }

    /// The jobs cover every output once, `per_job` at a time, each at its own slice of the ring, the compare, the rebase and the counts in the job words;
    /// a walking form is one job over all its slots, a generated form has no source.
    #[test]
    fn rewrite_jobs_cover_every_output_once() {
        for (elems, append) in [(1u32, false), (255, false), (256, false), (257, false), (256, true), (1000, true), (300_000, true), (2_000_000, false)] {
            let r = IndexRewrite::parallel(elems, 2, Some(0x1234), append, 7);
            let jobs = jobs(&r, 0x10_0000, 0x4000, (vk::Buffer::null(), 0x100));
            assert_eq!(jobs.len(), r.jobs());
            let mut covered = 0u32;
            for (k, j) in jobs.iter().enumerate() {
                let a = j.args.as_ref().unwrap();
                assert_eq!(a.form, rdna::kernels::ARGS_FORM_INDEX);
                assert_eq!(a.limits, [0x1234, elems, covered]);
                assert_eq!(a.index_elems, 7);
                assert_eq!(a.src, 0x10_0000 + 2 * u64::from(covered));
                assert_eq!(j.block.1, 0x100 + 4 * u64::from(covered));
                assert!(a.count >= 1 && a.count <= r.per_job(), "job {k}");
                covered += a.count;
            }
            assert_eq!(covered, r.out_elems());
        }
        let walk = IndexRewrite { elems: 9, width: 2, reset: Some(0xFFFF), append_first: false, delta: 0, shape: Shape::WalkLoop };
        let one = jobs(&walk, 0x2000, 0x4000, (vk::Buffer::null(), 0x40));
        assert_eq!(one.len(), 1);
        let a = one[0].args.as_ref().unwrap();
        assert_eq!((a.count, a.src, a.limits, one[0].block.1), (13, 0x2000, [0xFFFF, 9, 0], 0x40));
        let generated = auto_plan(5, false).unwrap().unwrap();
        let one = jobs(&generated, 0, 0, (vk::Buffer::null(), 0x80));
        let a = one[0].args.as_ref().unwrap();
        assert_eq!((a.src, a.count, a.flags), (0, 6, rdna::kernels::ARGS_INDEX_GENERATE | rdna::kernels::ARGS_INDEX_APPEND_FIRST));
    }
}
