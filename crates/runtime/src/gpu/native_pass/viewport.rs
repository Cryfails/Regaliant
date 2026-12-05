//! Lane L2W turn 2: the viewport the spot and cascade pass family sets, as a WITNESS EXPECTATION
//! only (planner decision 20.3). Nothing consumes it as a source. The old core draws everything.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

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

    #[test]
    fn z_pairs_and_the_bias_clamp_reset_value() {
        assert_eq!(z_pair_class([1.0f32.to_bits(), 0]), 0);
        assert_eq!(z_pair_class([0.5f32.to_bits(), 0.5f32.to_bits()]), 1);
        assert_eq!(z_pair_class([0.5f32.to_bits(), 0]), 2);
        assert_eq!(BIAS_CLAMP_RESET, 0);
    }
}
