//! Strict replay projection counts from the display's existing fenced readback.

use super::{Decision, DisplayLayout, to8};
use crate::gpu::native_frame::{file_host::Display, replay_cli::Picture};

pub(in crate::gpu::native_frame) struct Readback {
    layout: DisplayLayout,
    width: u32,
    height: u32,
    raw: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct ExactMatches {
    pub pixels: usize,
    pub truncate: usize,
    pub round: usize,
    pub both: usize,
}

impl Readback {
    pub fn from_display(display: Display, dec: Decision, raw: Vec<u8>) -> Option<Self> {
        if dec.encode_srgb || dec.swap_rb || !matches!(dec.layout, DisplayLayout::A2B10G10R10 | DisplayLayout::A2R10G10B10) {
            return None;
        }
        Some(Self { layout: dec.layout, width: display.width, height: display.height, raw })
    }

    pub fn exact_matches(&self, reference: &Picture) -> Option<ExactMatches> {
        let pixels = (self.width as usize).checked_mul(self.height as usize)?;
        let bytes = pixels.checked_mul(4)?;
        if pixels == 0 || (self.width, self.height) != (reference.width, reference.height)
            || self.raw.len() != bytes || reference.rgba.len() != bytes
        {
            return None;
        }
        let high_is_red = self.layout == DisplayLayout::A2R10G10B10;
        let mut counts = ExactMatches { pixels, truncate: 0, round: 0, both: 0 };
        for (raw, saved) in self.raw.chunks_exact(4).zip(reference.rgba.chunks_exact(4)) {
            let packed = u32::from_le_bytes(raw.try_into().unwrap());
            let (low, green, high) = (packed & 1023, (packed >> 10) & 1023, (packed >> 20) & 1023);
            let rgb = if high_is_red { [high, green, low] } else { [low, green, high] };
            let truncate = rgb.map(|v| (v >> 2) as u8) == saved[..3];
            let round = rgb.map(to8) == saved[..3];
            counts.truncate += usize::from(truncate);
            counts.round += usize::from(round);
            counts.both += usize::from(truncate && round);
        }
        Some(counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_rgb10_matches_both_projections_without_alpha() {
        let reference = Picture {
            width: 4, height: 1, rgba: vec![
                0, 128, 255, 0, // truncate only
                1, 128, 254, 0, // round only
                1, 128, 255, 0, // both
                0, 0, 0, 0, // neither
            ],
        };
        for layout in [DisplayLayout::A2B10G10R10, DisplayLayout::A2R10G10B10] {
            let raw = [[3, 512, 1020], [3, 512, 1020], [4, 512, 1023], [4, 512, 1023]]
                .into_iter().flat_map(|[r, g, b]| {
                    let (lo, hi) = if layout == DisplayLayout::A2B10G10R10 { (r, b) } else { (b, r) };
                    (lo | (g << 10) | (hi << 20) | (3u32 << 30)).to_le_bytes()
                }).collect();
            let mut readback = Readback { layout, width: 4, height: 1, raw };
            assert_eq!(readback.exact_matches(&reference), Some(ExactMatches { pixels: 4, truncate: 2, round: 2, both: 1 }));
            readback.width = 2;
            readback.height = 2;
            assert_eq!(readback.exact_matches(&reference), None);
        }
    }
}
