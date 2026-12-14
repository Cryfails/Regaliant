//! Lane L2W turn 2: the viewport the spot and cascade pass family sets, as a WITNESS EXPECTATION
//! only (planner decision 20.3). Nothing consumes it as a source. The old core draws everything.
//! `typed_viewport` and `typed_scissor` convert the view reader's own values for the native record
//! and refuse until every input, the helper's Y scale and the final scissor included, is observed.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

use super::game::TraceId;
use super::readers::Value;

/// The traced constants of the spot and cascade pass viewport call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PassViewport { pub x0: u32, pub y0: u32, pub z_scale: f32, pub z_offset: f32 }

/// Traced constants for the spot and cascade pass family (TRACE-VIEWPORT section 1): x0 = y0 = 0
/// from the xor pair at +0x91247a/+0x91247c, Z scale 1.0 and Z offset 0.0 from `0x237e124`.
pub(super) const PASS_VIEWPORT: PassViewport = PassViewport { x0: 0, y0: 0, z_scale: 1.0, z_offset: 0.0 };

/// The guest masks each viewport corner with 0x7fff (+0x1d1f4a6): larger extents do not fit.
pub(super) const MAX_EXTENT: u32 = 0x7fff;

/// Whether an extent can come from the traced call (non zero, within the guest's 0x7fff mask).
pub(super) fn extent_in_range(extent: [u32; 2]) -> bool {
    extent.iter().all(|&side| side != 0 && side <= MAX_EXTENT)
}

/// The old core's order for the six words: x, y, width, height, min depth, max depth (f32 bits).
/// Y is flipped with a negative height (TRACE-VIEWPORT section 1: the Y scale is -(y1-y0)/2).
pub(super) fn viewport_from_pass(extent: vk::Extent2D, traced: PassViewport) -> [u32; 6] {
    let w = extent.width as f32;
    let h = extent.height as f32;
    [
        (traced.x0 as f32).to_bits(),
        (traced.y0 as f32 + h).to_bits(),
        w.to_bits(),
        (-h).to_bits(),
        traced.z_offset.clamp(0.0, 1.0).to_bits(),
        (traced.z_offset + traced.z_scale).clamp(0.0, 1.0).to_bits(),
    ]
}

/// The six console register words of the same call (0x2843C xs, 0x28440 xo, 0x28444 ys, 0x28448 yo,
/// 0x2844C zs, 0x28450 zo), f32 bits, from the corner pairs (x0, y0, x1, y1) = (x0, y0, x0 + w, y0 + h)
/// as `+0x1d1f480` stores them. Written apart from `viewport_from_pass`: the two sides share no mapping.
pub(super) fn console_words(extent: vk::Extent2D, traced: PassViewport) -> [u32; 6] {
    let half_w = extent.width as f32 / 2.0;
    let half_h = extent.height as f32 / 2.0;
    [
        half_w.to_bits(),
        (traced.x0 as f32 + half_w).to_bits(),
        (-half_h).to_bits(),
        (traced.y0 as f32 + half_h).to_bits(),
        traced.z_scale.to_bits(),
        traced.z_offset.to_bits(),
    ]
}

pub(super) const CONSOLE_WORDS: [&str; 6] = ["xs", "xo", "ys", "yo", "zs", "zo"];

/// The first of the six words (register order) that differs, as an index into `CONSOLE_WORDS`.
pub(super) fn first_console_difference(expected: [u32; 6], actual: [u32; 6]) -> Option<usize> {
    (0..6).find(|&k| expected[k] != actual[k])
}

/// PA_SU_POLY_OFFSET_CLAMP (0x28B7C, register 0x2DF) reset value. The AGC defaults table entry for
/// AGC id 0x69441268 (agc_defaults.rs, a public research table, not a console capture).
pub(super) const BIAS_CLAMP_REGISTER: u32 = 0x2df;
pub(super) const BIAS_CLAMP_RESET: u32 = bias_clamp_reset_value();

const fn bias_clamp_reset_value() -> u32 {
    let table = crate::hle::libs::agc_defaults::PUBLIC;
    let mut i = 0;
    while i < table.len() {
        if table[i].id == 0x6944_1268 {
            let regs = table[i].regs;
            let mut j = 0;
            while j < regs.len() {
                if regs[j].0 == BIAS_CLAMP_REGISTER { return regs[j].1; }
                j += 1;
            }
        }
        i += 1;
    }
    panic!("agc_defaults has no PA_SU_POLY_OFFSET_CLAMP entry");
}

const SETTER: u32 = 0x911e70;
const HELPER: u32 = 0x1d1f480;
const CORNER_RANGE: TraceId = TraceId { reason: "viewport_corner_out_of_range", next_rva: SETTER };
const VIEWPORT_EMPTY: TraceId = TraceId { reason: "viewport_corners_empty", next_rva: SETTER };
const Y_SCALE_MISMATCH: TraceId = TraceId { reason: "viewport_y_scale_not_half_height", next_rva: HELPER };
const DEPTH_OUTSIDE_UNIT: TraceId = TraceId { reason: "viewport_depth_outside_unit", next_rva: SETTER };
const DEPTH_INEXACT: TraceId = TraceId { reason: "viewport_depth_range_inexact", next_rva: SETTER };
const SCISSOR_INVERTED: TraceId = TraceId { reason: "scissor_edges_inverted", next_rva: SETTER };
const SCISSOR_RANGE: TraceId = TraceId { reason: "scissor_edge_out_of_range", next_rva: SETTER };

/// The view reader's names (`readers/view_clear.rs`), in the order their refusal is reported.
pub(super) const VIEWPORT_CORNERS: [&str; 4] = [
    "dynamic.state.viewport.x0", "dynamic.state.viewport.y0",
    "dynamic.state.viewport.x1", "dynamic.state.viewport.y1",
];
pub(super) const VIEWPORT_Z: [&str; 2] = ["dynamic.state.viewport.z_scale", "dynamic.state.viewport.z_offset"];
pub(super) const VIEWPORT_ORIENTATION: &str = "dynamic.state.viewport.orientation";
pub(super) const SCISSOR_FINAL: &str = "dynamic.state.draw_rect";
pub(super) const SCISSOR_EDGES: [&str; 4] = [
    "dynamic.state.scissor.x0", "dynamic.state.scissor.y0",
    "dynamic.state.scissor.x1", "dynamic.state.scissor.y1",
];

/// The title's viewport as the record's six words: x, y, width, height, min and max depth (f32 bits).
///
/// `+911e70` stores the corners and the Z scale and offset; `+1d1f480` forms the console transform
/// `x = xo + xs * ndc`, `y = yo + ys * ndc`, `z = zo + zs * ndc`, with `xs`, `xo` and `yo` from the
/// corners (TRACE-VIEWPORT section 1) and a signed `ys` that only its output shows. A Vulkan
/// viewport applies the same transform with `x = xo - xs`, `w = 2 * xs`, `y = yo - ys`, `h = 2 * ys`
/// (a negative `ys` is a negative height, Vulkan 1.1), `min = zo` and `max = zo + zs`.
///
/// `y_scale` is the helper's own word. Its magnitude must be exactly half the corner height; no sign
/// is taken from anywhere else. Depths outside [0, 1], or a scale `max - min` does not give back,
/// are refused, never clamped.
pub(super) fn title_viewport(corners: [i32; 4], z: [u32; 2], y_scale: u32) -> Result<[u32; 6], TraceId> {
    let [x0, y0, x1, y1] = corners;
    if !corners.iter().all(|&v| (0..=MAX_EXTENT as i32).contains(&v)) { return Err(CORNER_RANGE); }
    if x1 <= x0 || y1 <= y0 { return Err(VIEWPORT_EMPTY); }
    let (w, h) = ((x1 - x0) as f32, (y1 - y0) as f32);
    let ys = f32::from_bits(y_scale);
    // NaN compares unequal and is refused here too.
    if ys.abs() != h / 2.0 { return Err(Y_SCALE_MISMATCH); }
    let (zs, zo) = (f32::from_bits(z[0]), f32::from_bits(z[1]));
    let max = zo + zs;
    let unit = |depth: f32| (0.0..=1.0).contains(&depth);
    if !unit(zo) || !unit(max) { return Err(DEPTH_OUTSIDE_UNIT); }
    if max - zo != zs { return Err(DEPTH_INEXACT); }
    let yo = y0 as f32 + h / 2.0;
    Ok([x0 as f32, yo - ys, w, 2.0 * ys, zo, max].map(f32::to_bits))
}

/// `title_viewport` from the members' agreed reader values. `value` is the caller's agreed lookup
/// under the members' receipt; a refusal keeps the first blocking input's trace, and a value of
/// another form is `unconverted`. The orientation must read as the helper's Y scale float bits.
#[allow(dead_code)] // Taken by direct/members/state.rs when the lead wires the viewport.
pub(super) fn typed_viewport(
    mut value: impl FnMut(&'static str) -> Result<Value, TraceId>, unconverted: TraceId,
) -> Result<[u32; 6], TraceId> {
    let mut corners = [0; 4];
    for (out, name) in corners.iter_mut().zip(VIEWPORT_CORNERS) {
        let Value::I32(corner) = value(name)? else { return Err(unconverted) };
        *out = corner;
    }
    let mut z = [0; 2];
    for (out, name) in z.iter_mut().zip(VIEWPORT_Z) {
        let Value::FloatBits(word) = value(name)? else { return Err(unconverted) };
        *out = word;
    }
    let Value::FloatBits(y_scale) = value(VIEWPORT_ORIENTATION)? else { return Err(unconverted) };
    title_viewport(corners, z, y_scale)
}

/// The local scissor (x0, y0, x1, y1, high edges exclusive) as a Vulkan rectangle.
pub(super) fn scissor_rect(edges: [u32; 4]) -> Result<vk::Rect2D, TraceId> {
    let [x0, y0, x1, y1] = edges;
    if x1 < x0 || y1 < y0 { return Err(SCISSOR_INVERTED); }
    if x1 > i32::MAX as u32 || y1 > i32::MAX as u32 { return Err(SCISSOR_RANGE); }
    Ok(vk::Rect2D {
        offset: vk::Offset2D { x: x0 as i32, y: y0 as i32 },
        extent: vk::Extent2D { width: x1 - x0, height: y1 - y0 },
    })
}

/// The walk's scissor. Only a final rectangle counts: `dynamic.state.draw_rect` must read
/// `Bool(true)`, the view reader's proof that the local scissor is the intersection of every
/// scissor at the draw. Until it does, its own refusal is returned and the edges are not taken.
#[allow(dead_code)] // Taken by direct/members/state.rs when the lead wires the scissor.
pub(super) fn typed_scissor(
    mut value: impl FnMut(&'static str) -> Result<Value, TraceId>, unconverted: TraceId,
) -> Result<vk::Rect2D, TraceId> {
    let Value::Bool(true) = value(SCISSOR_FINAL)? else { return Err(unconverted) };
    let mut edges = [0; 4];
    for (out, name) in edges.iter_mut().zip(SCISSOR_EDGES) {
        let Value::U32(edge) = value(name)? else { return Err(unconverted) };
        *out = edge;
    }
    scissor_rect(edges)
}

pub(super) const EXPECTATION_NOTE: &str = "viewport_from_pass_witness_expectation_only";
pub(super) const CLAMP_NOTE: &str = "public_table_not_a_console_capture";
pub(super) const CLIP_NOTE: &str = "game_immediate_closed_window";
pub(super) const HOST_NOTE: &str = "host_mapping";
const CONSOLE_NOTE: &str = "command_word_check_awaiting_his_word";

/// The Z scale and offset words the old core holds for a member: (1.0, 0.0), (0.5, 0.5), other.
pub(super) fn z_pair_class(words: [u32; 2]) -> usize {
    match words {
        [0x3f80_0000, 0] => 0,
        [0x3f00_0000, 0x3f00_0000] => 1,
        _ => 2,
    }
}

/// witness_b counters of the viewport rows (check only, printed at zero). Fixed size: 15 words.
pub(super) struct ViewRows {
    z_pairs: [AtomicU64; 3],
    z_unread: AtomicU64,
    console_walks: AtomicU64,
    console_differs: AtomicU64,
    console_first: [AtomicU64; 6],
    console_unread: AtomicU64,
    host_members: AtomicU64,
    host_clamp_on: AtomicU64,
}

impl ViewRows {
    pub(super) const fn new() -> Self {
        Self {
            z_pairs: [const { AtomicU64::new(0) }; 3], z_unread: AtomicU64::new(0),
            console_walks: AtomicU64::new(0), console_differs: AtomicU64::new(0),
            console_first: [const { AtomicU64::new(0) }; 6], console_unread: AtomicU64::new(0),
            host_members: AtomicU64::new(0), host_clamp_on: AtomicU64::new(0),
        }
    }

    pub(super) fn reset(&self) {
        for count in self.z_pairs.iter().chain(&self.console_first).chain([
            &self.z_unread, &self.console_walks, &self.console_differs, &self.console_unread,
            &self.host_members, &self.host_clamp_on,
        ]) {
            count.store(0, Relaxed);
        }
    }

    /// One member's old-core Z scale and offset words (None: an inherited member, nothing read).
    pub(super) fn note_z(&self, words: Option<[u32; 2]>) {
        match words {
            Some(words) => { self.z_pairs[z_pair_class(words)].fetch_add(1, Relaxed); }
            None => { self.z_unread.fetch_add(1, Relaxed); }
        }
    }

    /// One walk's first member: the console words against the old core's six registers.
    /// `unread`: no expected words (extent out of range) or no old-core words.
    pub(super) fn note_console(&self, words: Option<([u32; 6], [u32; 6])>) {
        let Some((expected, actual)) = words else {
            self.console_unread.fetch_add(1, Relaxed);
            return;
        };
        self.console_walks.fetch_add(1, Relaxed);
        if let Some(word) = first_console_difference(expected, actual) {
            self.console_differs.fetch_add(1, Relaxed);
            self.console_first[word].fetch_add(1, Relaxed);
        }
    }

    /// One member's clip word under the host mapping (exec/draw.rs: depth clamp on, clip off when
    /// either of bits 26 and 27 is set).
    pub(super) fn note_host_mapping(&self, clip: u32) {
        self.host_members.fetch_add(1, Relaxed);
        if clip & (3 << 26) != 0 { self.host_clamp_on.fetch_add(1, Relaxed); }
    }

    pub(super) fn render(&self, out: &mut String, label: &str) {
        use std::fmt::Write as _;
        let load = |count: &AtomicU64| count.load(Relaxed);
        let [one_zero, half, other] = [0, 1, 2].map(|k| load(&self.z_pairs[k]));
        let [xs, xo, ys, yo, zs, zo] = [0, 1, 2, 3, 4, 5].map(|k| load(&self.console_first[k]));
        let _ = writeln!(out, "NPASS PACKET_VIEWPORT label={label} viewport_z_half={half} z_pair_1_0={one_zero} z_pair_half_half={half} z_pair_other={other} z_unread={} viewport_console_differs={} console_walks={} console_unread={} first_differs_xs={xs} first_differs_xo={xo} first_differs_ys={ys} first_differs_yo={yo} first_differs_zs={zs} first_differs_zo={zo} label_note={CONSOLE_NOTE} expectation_note={EXPECTATION_NOTE}",
            load(&self.z_unread), load(&self.console_differs), load(&self.console_walks), load(&self.console_unread));
        let _ = writeln!(out, "NPASS PACKET_HOST_MAPPING label={label} field=raster.depth_clip label_note={HOST_NOTE} members={} clamp_on_clip_off={}",
            load(&self.host_members), load(&self.host_clamp_on));
    }

    pub(super) fn viewport_counts(&self) -> (u64, u64) {
        (self.console_differs.load(Relaxed), self.z_pairs[1].load(Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(words: [f32; 6]) -> [u32; 6] { words.map(f32::to_bits) }

    #[test]
    fn viewport_from_pass_square_extent_flips_y() {
        let words = viewport_from_pass(vk::Extent2D { width: 1024, height: 1024 }, PASS_VIEWPORT);
        assert_eq!(words, bits([0.0, 1024.0, 1024.0, -1024.0, 0.0, 1.0]));
        // The same words exec/draw.rs makes from xs 512, xo 512, ys -512, yo 512, zs 1, zo 0.
        let (xs, xo, ys, yo, zs, zo) = (512.0f32, 512.0f32, -512.0f32, 512.0f32, 1.0f32, 0.0f32);
        assert_eq!(words, bits([xo - xs, yo - ys, 2.0 * xs, 2.0 * ys, zo.clamp(0.0, 1.0), (zo + zs).clamp(0.0, 1.0)]));
    }

    #[test]
    fn viewport_from_pass_keeps_width_and_height_apart() {
        let words = viewport_from_pass(vk::Extent2D { width: 2048, height: 512 }, PASS_VIEWPORT);
        assert_eq!(words, bits([0.0, 512.0, 2048.0, -512.0, 0.0, 1.0]));
    }

    #[test]
    fn viewport_from_pass_clamps_depth_and_zero_width_is_zero() {
        let traced = PassViewport { z_scale: 2.0, z_offset: -0.5, ..PASS_VIEWPORT };
        let words = viewport_from_pass(vk::Extent2D { width: 256, height: 256 }, traced);
        assert_eq!((words[4], words[5]), (0.0f32.to_bits(), 1.0f32.to_bits()));
        let words = viewport_from_pass(vk::Extent2D { width: 0, height: 256 }, PASS_VIEWPORT);
        assert_eq!(words[2], 0);
        // The witness never guesses: zero and oversize extents are out of range.
        assert!(!extent_in_range([0, 256]) && !extent_in_range([256, 0]) && !extent_in_range([32768, 256]));
        assert!(extent_in_range([32767, 1]) && extent_in_range([1024, 1024]));
    }

    #[test]
    fn console_words_match_the_old_core_registers() {
        let words = console_words(vk::Extent2D { width: 1024, height: 1024 }, PASS_VIEWPORT);
        assert_eq!(words, bits([512.0, 512.0, -512.0, 512.0, 1.0, 0.0]));
        assert_eq!(first_console_difference(words, words), None);
        let mut flipped = words;
        flipped[4] = 0.5f32.to_bits();
        flipped[5] = 0.5f32.to_bits();
        assert_eq!(first_console_difference(words, flipped), Some(4));
        let rows = ViewRows::new();
        rows.note_console(Some((words, words)));
        rows.note_console(Some((words, flipped)));
        rows.note_console(None);
        let mut text = String::new();
        rows.render(&mut text, "T");
        assert!(text.contains("viewport_console_differs=1 console_walks=2 console_unread=1 first_differs_xs=0 first_differs_xo=0 first_differs_ys=0 first_differs_yo=0 first_differs_zs=1 first_differs_zo=0"), "{text}");
    }

    const UNCONVERTED: TraceId = TraceId { reason: "reader_value_unconverted", next_rva: 0 };
    const UNOBSERVED: TraceId = TraceId { reason: "viewport_helper_output_unobserved", next_rva: HELPER };

    fn lookup<'a>(rows: &'a [(&'static str, Result<Value, TraceId>)]) -> impl FnMut(&'static str) -> Result<Value, TraceId> + 'a {
        move |name| rows.iter().find(|(n, _)| *n == name).map_or(Err(UNCONVERTED), |(_, v)| *v)
    }

    fn viewport_rows(corners: [i32; 4], z: [f32; 2], y_scale: Result<Value, TraceId>) -> Vec<(&'static str, Result<Value, TraceId>)> {
        let mut rows: Vec<_> = VIEWPORT_CORNERS.into_iter().zip(corners).map(|(n, c)| (n, Ok(Value::I32(c)))).collect();
        rows.extend(VIEWPORT_Z.into_iter().zip(z).map(|(n, v)| (n, Ok(Value::FloatBits(v.to_bits())))));
        rows.push((VIEWPORT_ORIENTATION, y_scale));
        rows
    }

    #[test]
    fn title_viewport_reproduces_the_console_transform_for_either_observed_sign() {
        let extent = vk::Extent2D { width: 1024, height: 512 };
        let flipped = title_viewport([0, 0, 1024, 512], [1.0f32.to_bits(), 0], (-256.0f32).to_bits()).unwrap();
        assert_eq!(flipped, viewport_from_pass(extent, PASS_VIEWPORT));
        let upright = title_viewport([16, 8, 80, 72], [0.5f32.to_bits(), 0.5f32.to_bits()], 32.0f32.to_bits()).unwrap();
        assert_eq!(upright, bits([16.0, 8.0, 64.0, 64.0, 0.5, 1.0]));
        // The same affine map: yo + ys * ndc at ndc -1 and 1 equals y and y + h.
        let [_, y, _, h, ..] = flipped.map(f32::from_bits);
        assert_eq!((y, y + h), (256.0 + 256.0, 256.0 - 256.0));
        let rows = viewport_rows([0, 0, 1024, 512], [1.0, 0.0], Ok(Value::FloatBits((-256.0f32).to_bits())));
        assert_eq!(typed_viewport(lookup(&rows), UNCONVERTED), Ok(flipped));
    }

    #[test]
    fn title_viewport_never_supplies_a_sign_or_clamps() {
        let one = [1.0f32.to_bits(), 0];
        // The helper output is still unobserved: its own trace, never a default orientation.
        let rows = viewport_rows([0, 0, 64, 64], [1.0, 0.0], Err(UNOBSERVED));
        assert_eq!(typed_viewport(lookup(&rows), UNCONVERTED), Err(UNOBSERVED));
        let rows = viewport_rows([0, 0, 64, 64], [1.0, 0.0], Ok(Value::U32(1)));
        assert_eq!(typed_viewport(lookup(&rows), UNCONVERTED), Err(UNCONVERTED));
        assert_eq!(title_viewport([0, 0, 64, 64], one, 31.0f32.to_bits()), Err(Y_SCALE_MISMATCH));
        assert_eq!(title_viewport([0, 0, 64, 64], one, f32::NAN.to_bits()), Err(Y_SCALE_MISMATCH));
        assert_eq!(title_viewport([0, 0, 0, 64], one, 32.0f32.to_bits()), Err(VIEWPORT_EMPTY));
        assert_eq!(title_viewport([-1, 0, 64, 64], one, 32.0f32.to_bits()), Err(CORNER_RANGE));
        assert_eq!(title_viewport([0, 0, 0x8000, 64], one, 32.0f32.to_bits()), Err(CORNER_RANGE));
        let wide = [2.0f32.to_bits(), (-0.5f32).to_bits()];
        assert_eq!(title_viewport([0, 0, 64, 64], wide, 32.0f32.to_bits()), Err(DEPTH_OUTSIDE_UNIT));
        let fine = [1.0e-8f32.to_bits(), 0.75f32.to_bits()];
        assert_eq!(title_viewport([0, 0, 64, 64], fine, 32.0f32.to_bits()), Err(DEPTH_INEXACT));
    }

    #[test]
    fn typed_scissor_takes_edges_only_after_a_final_rectangle() {
        let edges = SCISSOR_EDGES.into_iter().zip([8, 4, 72, 36]).map(|(n, e)| (n, Ok(Value::U32(e))));
        let unproved = TraceId { reason: "final_intersection_unproved", next_rva: 0 };
        let mut rows: Vec<_> = vec![(SCISSOR_FINAL, Err(unproved))];
        rows.extend(edges);
        assert_eq!(typed_scissor(lookup(&rows), UNCONVERTED), Err(unproved));
        rows[0].1 = Ok(Value::Bool(false));
        assert_eq!(typed_scissor(lookup(&rows), UNCONVERTED), Err(UNCONVERTED));
        rows[0].1 = Ok(Value::Bool(true));
        assert_eq!(typed_scissor(lookup(&rows), UNCONVERTED), Ok(vk::Rect2D {
            offset: vk::Offset2D { x: 8, y: 4 }, extent: vk::Extent2D { width: 64, height: 32 },
        }));
        assert_eq!(scissor_rect([0, 0, 0x4000, 0x4000]).map(|r| r.extent), Ok(vk::Extent2D { width: 0x4000, height: 0x4000 }));
        assert_eq!(scissor_rect([9, 0, 8, 4]), Err(SCISSOR_INVERTED));
        assert_eq!(scissor_rect([0, 0, u32::MAX, 4]), Err(SCISSOR_RANGE));
    }

    #[test]
    fn z_pairs_and_the_bias_clamp_reset_value() {
        assert_eq!(z_pair_class([1.0f32.to_bits(), 0]), 0);
        assert_eq!(z_pair_class([0.5f32.to_bits(), 0.5f32.to_bits()]), 1);
        assert_eq!(z_pair_class([0.5f32.to_bits(), 0]), 2);
        assert_eq!(BIAS_CLAMP_RESET, 0);
    }
}
