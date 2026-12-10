//! Letter the reference image itself so its provenance stays attached to a downloaded PNG.
use super::{ReferenceTiming, Sheet};

#[derive(Clone, Copy)]
pub(super) struct ReferenceNotes {
    pub timing: ReferenceTiming,
    pub missing: bool,
}

impl ReferenceNotes {
    pub fn text(self) -> &'static str {
        match (self.timing, self.missing) {
            (ReferenceTiming::FrameStart, false) => "available",
            (ReferenceTiming::FrameStart, true) => "Saved bytes missing",
            (ReferenceTiming::BeforeWrite, false) => "Saved before frame write",
            (ReferenceTiming::BeforeWrite, true) => "Saved before frame write. Saved bytes missing",
            (ReferenceTiming::Unproven, false) => "Saved timing unproven",
            (ReferenceTiming::Unproven, true) => "Saved timing unproven. Saved bytes missing",
        }
    }
}

pub(super) fn mark(native: &mut Sheet, old: &mut Sheet, notes: ReferenceNotes) {
    let labels: Vec<_> = [
        match notes.timing {
            ReferenceTiming::FrameStart => None,
            ReferenceTiming::BeforeWrite => Some("SAVED BEFORE FRAME WRITE"),
            ReferenceTiming::Unproven => Some("SAVED TIMING UNPROVEN"),
        },
        notes.missing.then_some("SAVED BYTES MISSING"),
    ]
    .into_iter()
    .flatten()
    .collect();
    let Some(longest) = labels.iter().map(|s| s.len()).max() else {
        return;
    };
    let width = native.dims[0].max(longest as u32 * 8 + 12);
    let band = 4 + labels.len() as u32 * 15;
    pad(native, width, band);
    pad(old, width, band);
    for (line, label) in labels.iter().enumerate() {
        draw(old, 6, 4 + line as u32 * 15, label);
    }
}

fn pad(sheet: &mut Sheet, width: u32, band: u32) {
    let [w, h] = sheet.dims;
    let stride = width as usize * 4;
    let mut rgba = vec![0; stride * (band + h) as usize];
    for pixel in rgba[..stride * band as usize].chunks_exact_mut(4) {
        pixel.copy_from_slice(&[35, 27, 38, 255]);
    }
    for (row, pixels) in sheet.rgba.chunks_exact(w as usize * 4).enumerate() {
        let start = (band as usize + row) * stride;
        rgba[start..start + pixels.len()].copy_from_slice(pixels);
    }
    sheet.rgba = rgba;
    sheet.dims = [width, h + band];
}

fn draw(sheet: &mut Sheet, x: u32, y: u32, text: &str) {
    // 3x5 glyphs, scaled 2x. The fixed captions use only these letters.
    const GLYPHS: &[(char, [u8; 5])] = &[
        ('A', [2, 5, 7, 5, 5]),
        ('B', [6, 5, 6, 5, 6]),
        ('D', [6, 5, 5, 5, 6]),
        ('E', [7, 4, 6, 4, 7]),
        ('F', [7, 4, 6, 4, 4]),
        ('G', [7, 4, 5, 5, 7]),
        ('I', [7, 2, 2, 2, 7]),
        ('M', [5, 7, 7, 5, 5]),
        ('N', [5, 7, 7, 7, 5]),
        ('O', [7, 5, 5, 5, 7]),
        ('P', [7, 5, 7, 4, 4]),
        ('R', [6, 5, 6, 5, 5]),
        ('S', [7, 4, 7, 1, 7]),
        ('T', [7, 2, 2, 2, 2]),
        ('U', [5, 5, 5, 5, 7]),
        ('V', [5, 5, 5, 5, 2]),
        ('W', [5, 5, 7, 7, 5]),
        ('Y', [5, 5, 2, 2, 2]),
        (' ', [0; 5]),
    ];
    for (col, ch) in text.chars().enumerate() {
        let (_, rows) = GLYPHS
            .iter()
            .find(|(c, _)| *c == ch)
            .expect("fixed caption glyph");
        for (row, bits) in rows.iter().enumerate() {
            for bit in 0..3 {
                if bits & (4 >> bit) != 0 {
                    let px = x + col as u32 * 8 + bit * 2;
                    let py = y + row as u32 * 2;
                    for dy in 0..2 {
                        let offset = ((py + dy) * sheet.dims[0] + px) as usize * 4;
                        sheet.rgba[offset..offset + 8].fill(255);
                    }
                }
            }
        }
    }
}
