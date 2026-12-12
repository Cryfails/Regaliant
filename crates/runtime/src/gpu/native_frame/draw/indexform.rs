//! The index forms of a draw (the `covvgt2a` piece): what a draw's indices must become before Vulkan can draw them.
//!
//! * A custom reset index (GE_MULTI_PRIM_IB_RESET_EN.RESET_EN with VGT_MULTI_PRIM_IB_RESET_INDX naming an index that is not all ones of the index
//!   width). Vulkan has one restart value, all ones of the index type ("the restart index is 0xFFFFFFFF, 0xFFFF or 0xFF", Vulkan, Fixed-Function
//!   Vertex Processing, Primitive Restart). The compare (Mesa `radv_emit_primitive_restart`, the comment above R_02840C_VGT_MULTI_PRIM_IB_RESET_INDX:
//!   "GFX9+: Default is same as GFX8 [only index type bits are compared], MATCH_ALL_BITS=1 selects GFX6-7 behavior"; AMD gfx103.json
//!   `MATCH_ALL_BITS`): MATCH_ALL_BITS clear compares the low `width` bytes of the word with the index; set compares the whole word with the zero
//!   extended index. A 1 or 2-byte index range is made into a 32-bit one on the device (the args job's index form, `rdna::kernels::ARGS_FORM_INDEX`):
//!   the element equal to the compare value becomes 0xFFFFFFFF, every other element is zero extended, which can never be 0xFFFFFFFF. The result is exact
//!   for every index. A 32-bit range cannot be done so: an element 0xFFFFFFFF that is not the compare value is a vertex on the console and a restart in
//!   Vulkan, and no CPU read of the indices may tell them apart (`restart_index_custom_32bit`, a named stop).
//! * A line loop (VGT_PRIMITIVE_TYPE 18, DI_PT_LINELOOP): the lines i0-i1, i1-i2, .. i(n-1)-i0. Vulkan has no line loop; the line strip over the indices
//!   followed by the first one again draws the same lines. Best evidence (G391): the enum value is AMD's (`gfx103.json` DI_PT_LINELOOP 18, PAL
//!   `gfx9_plus_merged_enum.h`), radv counts it as a primitive of two vertices advancing by one (`radv_cmd_buffer.c` primitive vertex table `{2, 1}`, the
//!   line strip's own row), and the loop is the OpenGL line loop (the closing line joins the last vertex to the first); fewer than two vertices draw nothing.
//!
//! Cost per draw: only the draws that need a form (none of the saved frames): `ceil(n / 256)` jobs in the resolver batch the draw already
//! joins (no new dispatch, no new barrier: the batch's closing barrier makes every write visible to index reads), 4 bytes of the args ring per
//! output index, one range of the ring bound as `UINT32`. Every other draw pays one comparison of the register words.

use super::*;

/// The most output indices of one draw (the ring holds 8 MiB for a frame, and a job makes at most [`rdna::kernels::ARGS_INDEX_PER_JOB`] of them):
/// above it the draw stops by name (`index_rewrite_over_cap`), never cut.
pub(super) const MAX_OUT_ELEMS: u64 = 1 << 20;

/// What the draw's index range becomes on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IndexRewrite {
    /// Elements of the source range (the draw's index count; an indirect draw's whole bound range).
    pub elems: u32,
    /// Bytes of one source element (1, 2 or 4).
    pub width: u64,
    /// The compare value of a custom reset index: the element equal to it becomes the 32-bit restart index.
    pub reset: Option<u32>,
    /// The first element comes again after the last (a line loop).
    pub append_first: bool,
}

impl IndexRewrite {
    /// Output indices (32 bits each).
    pub fn out_elems(&self) -> u32 {
        self.elems + u32::from(self.append_first)
    }

    /// Jobs of the resolver batch it needs.
    pub fn jobs(&self) -> usize {
        self.out_elems().div_ceil(rdna::kernels::ARGS_INDEX_PER_JOB) as usize
    }

    /// Args ring bytes it needs (4 per output index).
    pub fn ring_bytes(&self) -> u64 {
        4 * u64::from(self.out_elems())
    }

    /// The job flags for every job of the rewrite.
    pub fn flags(&self) -> u32 {
        (if self.reset.is_some() { rdna::kernels::ARGS_INDEX_RESTART } else { 0 }) | (if self.append_first { rdna::kernels::ARGS_INDEX_APPEND_FIRST } else { 0 })
    }
}

/// What a draw's indices need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IndexForm {
    /// The indices as they are (every draw today).
    Plain,
    /// A device rewrite of the range.
    Rewrite(IndexRewrite),
    /// A line loop of fewer than two vertices: nothing is drawn.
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

/// The form of an indexed draw of `elems` indices of `width` bytes under the registers. The restart and line loop stops that come before any form are
/// named here; a draw with neither is `Plain`.
pub(super) fn index_form(regs: &Regs, width: u64, elems: u32) -> Result<IndexForm, &'static str> {
    use super::super::drawstate as ds;
    let reset_en = targets::ctx(regs, 0x28A94);
    let word = targets::ctx(regs, 0x2840C);
    let mode = ds::restart_mode(reset_en, word, width);
    if is_line_loop(regs) {
        // A reset index would split the loop: no source says where a line loop's closing line goes then.
        if mode != ds::Restart::Off {
            return Err(refusal::LINE_LOOP_RESTART);
        }
        if elems < 2 {
            return Ok(IndexForm::Nothing);
        }
        return Ok(IndexForm::Rewrite(IndexRewrite { elems, width, reset: None, append_first: true }));
    }
    let prim = regs.get(Space::Uc, 0x242) & 0x3F;
    if mode == ds::Restart::Custom && (1..=6).contains(&prim) {
        if width == 4 {
            return Err(refusal::RESTART_INDEX_CUSTOM_32BIT);
        }
        return Ok(IndexForm::Rewrite(IndexRewrite { elems, width, reset: Some(compare_value(reset_en, word, width)), append_first: false }));
    }
    Ok(IndexForm::Plain)
}

/// The over-cap stop: more output indices than [`MAX_OUT_ELEMS`].
pub(super) fn within_cap(r: &IndexRewrite) -> Result<(), &'static str> {
    if u64::from(r.out_elems()) > MAX_OUT_ELEMS { Err(refusal::INDEX_REWRITE_OVER_CAP) } else { Ok(()) }
}

/// The plan of a draw's index range: `None` nothing to draw (a line loop of fewer than two vertices), `Some(None)` the range as it is, `Some(Some(r))` the
/// rewrite. A rewrite under WhatIf (`what_if`) and one over the cap stop by name.
pub(super) fn plan(regs: &Regs, width: u64, elems: u32, what_if: bool) -> Result<Option<Option<IndexRewrite>>, &'static str> {
    match index_form(regs, width, elems)? {
        IndexForm::Plain => Ok(Some(None)),
        IndexForm::Nothing => Ok(None),
        IndexForm::Rewrite(r) => {
            if what_if {
                return Err(refusal::INDEX_REWRITE_WHAT_IF);
            }
            within_cap(&r)?;
            Ok(Some(Some(r)))
        }
    }
}

/// The jobs of one rewrite: `src` is the device address of the source range's first element, `dst` the ring place the output starts at (`block` of
/// each job is its own 256-index slice of it), `guest` the source range's guest address (for the report).
pub(super) fn jobs(r: &IndexRewrite, src: u64, guest: u64, dst: (vk::Buffer, u64)) -> Vec<Job> {
    let per = rdna::kernels::ARGS_INDEX_PER_JOB;
    (0..r.jobs() as u32)
        .map(|k| {
            let first = k * per;
            let count = (r.out_elems() - first).min(per);
            let a = resolve::ArgsJob {
                src: src + u64::from(first) * r.width,
                guest,
                form: rdna::kernels::ARGS_FORM_INDEX,
                count,
                flags: r.flags(),
                src_stride: r.width as u32,
                dst_stride: 4,
                index_elems: 0,
                count_src: 0,
                count_dst: 0,
                limits: [r.reset.unwrap_or(0), r.elems, first],
                local: [1; 3],
            };
            Job::args(a, (dst.0, dst.1 + 4 * u64::from(first)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regs(prim: u32, index_type: u32, reset_en: u32, word: u32) -> Regs {
        let mut r = Regs::new();
        r.set(Space::Uc, 0x242, prim);
        r.set(Space::Uc, 0x243, index_type);
        r.set(Space::Ctx, (0x28A94 - 0x28000) / 4, reset_en);
        r.set(Space::Ctx, (0x2840C - 0x28000) / 4, word);
        r
    }

    /// Every width and compare: a custom reset index at 8 and 16 bits is a rewrite whose compare value is the word under MATCH_ALL_BITS, all ones and a word
    /// above all ones change nothing, 32-bit custom stops by name, and a clear RESET_EN is plain whatever the word.
    #[test]
    fn custom_reset_index_is_rewritten_to_all_ones_at_8_and_16_bit_and_32_bit_stops_by_name() {
        for (index_type, width) in [(2u32, 1u64), (0, 2), (1, 4)] {
            let ones = super::super::super::drawstate::index_ones(width);
            for reset_en in [0u32, 1, 2, 3] {
                for word in [0u32, 1, 0x1234, 0xFE, 0xFF, 0x100, 0xFFFE, 0xFFFF, 0x1_0000, 0x1234_FFFF, 0xFFFF_0000, 0xFFFF_FFFE, u32::MAX] {
                    for prim in [1u32, 2, 3, 4, 5, 6] {
                        let got = index_form(&regs(prim, index_type, reset_en, word), width, 10);
                        let active = reset_en & 1 != 0;
                        let custom = if reset_en & 2 != 0 { word < ones } else { word & ones != ones };
                        let want = if !active || !custom { Ok(IndexForm::Plain) }
                            else if width == 4 { Err(refusal::RESTART_INDEX_CUSTOM_32BIT) }
                            else { Ok(IndexForm::Rewrite(IndexRewrite { elems: 10, width, reset: Some(if reset_en & 2 != 0 { word } else { word & ones }), append_first: false })) };
                        assert_eq!(got, want, "width {width} reset_en {reset_en} word {word:#x} prim {prim}");
                    }
                }
            }
        }
        // A primitive without a restart (a point list is 1, but the rectangle types 7 and 17 and the other types are not 1 to 6) is plain here.
        assert_eq!(index_form(&regs(17, 0, 1, 0x1234), 2, 10), Ok(IndexForm::Plain));
    }

    /// A line loop is the line strip over its indices and the first one again (every count), nothing for fewer than two, and a restart stops it by name.
    #[test]
    fn line_loop_is_a_strip_closed_by_its_first_index() {
        for width in [1u64, 2, 4] {
            let index_type = match width { 1 => 2, 2 => 0, _ => 1 };
            for n in [0u32, 1, 2, 3, 5, 256, 257] {
                let got = index_form(&regs(18, index_type, 0, 0), width, n);
                if n < 2 {
                    assert_eq!(got, Ok(IndexForm::Nothing), "n {n}");
                } else {
                    let want = IndexRewrite { elems: n, width, reset: None, append_first: true };
                    assert_eq!(got, Ok(IndexForm::Rewrite(want)), "n {n}");
                    assert_eq!(want.out_elems(), n + 1);
                    assert_eq!(want.jobs() as u32, (n + 1).div_ceil(256));
                }
            }
            // The restart on a line loop (RESET_EN with any compare value that is not one no index matches) is named, never split.
            assert_eq!(index_form(&regs(18, index_type, 1, 0x1234), width, 4), Err(refusal::LINE_LOOP_RESTART));
            assert_eq!(index_form(&regs(18, index_type, 1, u32::MAX), width, 4), Err(refusal::LINE_LOOP_RESTART));
        }
    }

    /// The jobs cover every output once, 256 at a time, each at its own slice of the ring, the compare and counts in the job words.
    #[test]
    fn rewrite_jobs_cover_every_output_once() {
        for (elems, append) in [(1u32, false), (255, false), (256, false), (257, false), (256, true), (1000, true)] {
            let r = IndexRewrite { elems, width: 2, reset: Some(0x1234), append_first: append };
            let jobs = jobs(&r, 0x10_0000, 0x4000, (vk::Buffer::null(), 0x100));
            assert_eq!(jobs.len(), r.jobs());
            let mut covered = 0u32;
            for (k, j) in jobs.iter().enumerate() {
                let a = j.args.as_ref().unwrap();
                assert_eq!(a.form, rdna::kernels::ARGS_FORM_INDEX);
                assert_eq!(a.limits, [0x1234, elems, covered]);
                assert_eq!(a.src, 0x10_0000 + 2 * u64::from(covered));
                assert_eq!(j.block.1, 0x100 + 4 * u64::from(covered));
                assert!(a.count >= 1 && a.count <= 256, "job {k}");
                covered += a.count;
            }
            assert_eq!(covered, r.out_elems());
        }
    }

    #[test]
    fn the_cap_names_what_it_stops() {
        let r = |elems| IndexRewrite { elems, width: 2, reset: Some(1), append_first: true };
        assert_eq!(within_cap(&r(1 << 19)), Ok(()));
        assert_eq!(within_cap(&r((1 << 20) - 1)), Ok(()));
        assert_eq!(within_cap(&r(1 << 20)), Err(refusal::INDEX_REWRITE_OVER_CAP));
    }
}
