use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) const CLOSED_WORD: u32 = 0x0400_0000;
const CLIP_MASK: u32 = 0x0c00_0000;
pub(super) const IMAGE_MISMATCH: &str = "depth_clip_image_mismatch";
pub(super) const WITNESS_DIFFERS: &str = "depth_clip_witness_differs";

pub(super) fn image_matches(image: &[u8]) -> bool {
    let read = |at: usize, len| image.get(at..at + len);
    let or_word = CLOSED_WORD.to_le_bytes();
    let and_word = (!CLIP_MASK).to_le_bytes();
    [0x903857, 0x994f22].into_iter().all(|at| read(at, 4) == Some(&or_word))
        && [0x903845, 0x994afe, 0x994f0c].into_iter().all(|at| read(at, 4) == Some(&and_word))
        && [
            (0x903844, &b"\x25\xff\xff\xff\xf3\xbf\xf8\x01\x00\x00\x4c\x89\xf6\xba\x01\x00\x00\x00\x0d\x00\x00\x00\x04\x48\x81\xc6\xf8\x00\x00\x00\x41\x89\x86\xfc\x00\x00\x00\x49\x03\x3e\xe8\x7f\x4a\x41\x01\x41\x80\x66\x0e\xfe"[..]),
            (0x994afd, &b"\x25\xff\xff\xff\xf3\xbf\xf8\x01\x00\x00\x49\x8d\xb6\xf8\x00\x00\x00\xba\x01\x00\x00\x00\x41\x89\x86\xfc\x00\x00\x00\x49\x03\x3e\xe8\xce\x37\x38\x01\x41\x80\x66\x0e\xfe"[..]),
            (0x994f0b, &b"\x25\xff\xff\xff\xf3\xbf\xf8\x01\x00\x00\x49\x8d\xb6\xf8\x00\x00\x00\xba\x01\x00\x00\x00\x0d\x00\x00\x00\x04\x41\x89\x86\xfc\x00\x00\x00\x49\x03\x3e\xe8\xbb\x33\x38\x01\x41\x80\x66\x0e\xfe"[..]),
            (0x1d182f0, &b"\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x83\xec\x18"[..]),
        ].into_iter().all(|(at, bytes)| read(at, bytes.len()) == Some(bytes))
}

#[derive(Default)]
pub(super) struct Checks {
    pub(super) walks: AtomicU64,
    pub(super) image_mismatch: AtomicU64,
    witness_differs: AtomicU64,
}

impl Checks {
    pub(super) fn reset(&self) {
        for count in [&self.walks, &self.image_mismatch, &self.witness_differs] {
            count.store(0, Relaxed);
        }
    }

    pub(super) fn check_witness(&self, word: u32) -> Result<(), &'static str> {
        if word & CLIP_MASK == CLOSED_WORD { return Ok(()); }
        self.witness_differs.fetch_add(1, Relaxed);
        Err(WITNESS_DIFFERS)
    }

    pub(super) fn render(&self, out: &mut String, label: &str, view: &str) {
        let walks = self.walks.load(Relaxed);
        let witness_differs = self.witness_differs.load(Relaxed);
        let image_mismatch = self.image_mismatch.load(Relaxed);
        // The image and live-word checks have their own arm. The five-byte
        // clip hook sites await a placement ruling, so they cannot add coverage.
        let _ = writeln!(out, "NPASS PACKET_CLIP label={label} view={view} reset_emits=0 opens=0 closes=0 close_unmatched=0 window_nested=0 window_open_at_walk=0 changed_in_walk=0 witness_differs={witness_differs} image_mismatch={image_mismatch} walks={walks} candidate_route_covered=0 words_01=0 words_00=0 words_other=0 bit22=0");
        super::packet::render_refusal(out, label, WITNESS_DIFFERS, witness_differs);
        super::packet::render_refusal(out, label, IMAGE_MISMATCH, image_mismatch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_member_clip_checks_the_two_disable_bits() {
        let checks = Checks::default();
        assert_eq!(checks.check_witness(CLOSED_WORD), Ok(()));
        assert_eq!(checks.check_witness(CLOSED_WORD | 0x80000), Ok(()));
        assert_eq!(checks.check_witness(0), Err(WITNESS_DIFFERS));
        assert_eq!(checks.check_witness(CLIP_MASK), Err(WITNESS_DIFFERS));
        assert_eq!(checks.witness_differs.load(Relaxed), 2);
    }
}
