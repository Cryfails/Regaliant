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
//! Cost per draw: only the draws that need a form (none of the saved frames): a parallel form is `ceil(n / per_job)` jobs in the resolver batch the draw
//! already joins (no new dispatch, no new barrier: the batch's closing barrier makes every write visible to index reads; a job makes 256 outputs, more
//! when the draw is so long that 1024 jobs would not do), a walking form is one job of `n` serial steps (at most [`MAX_WALK_ELEMS`] elements; a longer one
//! stops by name), 4 bytes of the args ring per output index (a range the ring cannot hold gets a buffer of its own, freed with the frame), one range
//! bound as `UINT32`. Every other draw pays one comparison of the register words.

use super::*;

/// The most jobs of one parallel rewrite: the jobs of a longer range make more than [`rdna::kernels::ARGS_INDEX_PER_JOB`] outputs each (a job is one
/// invocation that loops over its outputs, so any count is exact), and the draw's job count stays within what the resolver batch holds.
pub(super) const MAX_JOBS: u32 = 1024;

/// The most source elements of a walking form (one invocation reads them in order): 65536 serial steps. A longer range stops by name
/// (`index_walk_over_cap`), never cut.
pub(super) const MAX_WALK_ELEMS: u32 = 1 << 16;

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

    /// Output indices (32 bits each; every one is written, the padding included).
    pub fn out_elems(&self) -> u32 {
        match self.shape {
            Shape::Parallel | Shape::Generated => self.elems + u32::from(self.append_first),
            // Every restart element writes at most itself and a closing index, every other element itself: at most one more for every two elements
            // (a closing index needs a segment of two, and the last segment needs none after it).
            Shape::WalkLoop => self.elems + self.elems / 2,
            Shape::WalkRect => self.elems / 3 * 3,
        }
    }

    /// Outputs of one parallel job.
    pub fn per_job(&self) -> u32 {
        rdna::kernels::ARGS_INDEX_PER_JOB.max(self.out_elems().div_ceil(MAX_JOBS))
    }

    /// Jobs of the resolver batch it needs.
    pub fn jobs(&self) -> usize {
        if self.walks() { 1 } else { self.out_elems().div_ceil(self.per_job()) as usize }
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

/// The walking forms read their source one element at a time on one invocation: a range longer than [`MAX_WALK_ELEMS`] stops by name.
pub(super) fn within_walk(r: &IndexRewrite) -> Result<(), &'static str> {
    if r.walks() && r.elems > MAX_WALK_ELEMS { Err(refusal::INDEX_WALK_OVER_CAP) } else { Ok(()) }
}

/// The plan of a draw's index range: `None` nothing to draw (a line loop of fewer than two vertices), `Some(None)` the range as it is, `Some(Some(r))` the
/// rewrite. A rewrite under WhatIf (`what_if`) and a walking one over its cap stop by name.
pub(super) fn plan(regs: &Regs, width: u64, elems: u32, what_if: bool) -> Result<Option<Option<IndexRewrite>>, &'static str> {
    match index_form(regs, width, elems)? {
        IndexForm::Plain => Ok(Some(None)),
        IndexForm::Nothing => Ok(None),
        IndexForm::Rewrite(r) => {
            if what_if {
                return Err(refusal::INDEX_REWRITE_WHAT_IF);
            }
            within_walk(&r)?;
            Ok(Some(Some(r)))
        }
    }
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

    /// The plan stops a walking form over its cap by name, and under WhatIf every rewrite by name; a parallel rewrite has no cap.
    #[test]
    fn the_walk_cap_and_whatif_name_what_they_stop() {
        let walk = regs(18, 0, 1, u32::MAX);
        assert!(plan(&walk, 2, MAX_WALK_ELEMS, false).unwrap().unwrap().is_some());
        assert_eq!(plan(&walk, 2, MAX_WALK_ELEMS + 1, false), Err(refusal::INDEX_WALK_OVER_CAP));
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
