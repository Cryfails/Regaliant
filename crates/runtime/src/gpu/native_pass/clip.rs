use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire, Relaxed}};

pub(super) mod indirect;
pub(crate) mod stamp;

pub(super) const GROUP: &str = "packet_depth_clip";
pub(super) const RESET: u64 = 0x903871;
pub(super) const OPEN: u64 = 0x994b22;
pub(super) const CLOSE: u64 = 0x994f35;
pub(super) const SITES: [u64; 3] = [RESET, OPEN, CLOSE];
pub(super) const ORIGINAL: [u8; 5] = [0x41, 0x80, 0x66, 0x0e, 0xfe];
pub(super) const CLOSED_WORD: u32 = 0x0400_0000;
const CLIP_MASK: u32 = 0x0c00_0000;
pub(super) const IMAGE_MISMATCH: &str = "depth_clip_image_mismatch";
pub(super) const WITNESS_DIFFERS: &str = "depth_clip_witness_differs";
pub(super) const CHANGED: &str = "depth_clip_changed_in_walk";
pub(super) const WINDOW_OPEN: &str = "window_open_at_walk";
pub(super) const WINDOW_UNKNOWN: &str = "depth_clip_window_unknown";
pub(super) const NO_LOCAL_EVENT: &str = "clip_no_local_event";
const PRODUCER_MISSING: &str = "slot_producer_missing";
const WORD_UNREAD: &str = "depth_clip_word_unread";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Event { Reset, Open, Close }

impl Event {
    pub(super) fn at(site: u64) -> Option<Self> {
        match site {
            RESET => Some(Self::Reset),
            OPEN => Some(Self::Open),
            CLOSE => Some(Self::Close),
            _ => None,
        }
    }

    fn expected(self) -> u32 {
        if self == Self::Open { 0 } else { CLOSED_WORD }
    }
}

pub(super) fn word_matches(event: Event, word: Option<u32>) -> bool {
    word.is_some_and(|word| word & (CLIP_MASK | (1 << 22)) == event.expected())
}

#[derive(Clone, Copy, Default)]
enum Window {
    #[default]
    Unseen,
    Closed,
    Open(u64),
    Uncertain,
}

#[derive(Default)]
pub(super) struct ClipSlot {
    epoch: u64,
    window: Window,
}

impl ClipSlot {
    fn observe(&mut self, event: Event, encoder: u64, word: Option<u32>, epoch: u64, counts: &Checks) {
        if self.epoch != epoch { *self = Self { epoch, ..Self::default() }; }
        let nested = event == Event::Open && matches!(self.window, Window::Open(_));
        let matched = matches!(self.window, Window::Open(open) if open == encoder);
        if nested { counts.window_nested.fetch_add(1, Relaxed); }
        if event == Event::Close && !matched { counts.close_unmatched.fetch_add(1, Relaxed); }
        let valid = counts.note_word(event, word);
        // An ambiguous sequence may have more than one live encoder. A
        // later event on just one encoder cannot reconstruct that window.
        if !valid || nested || matches!(self.window, Window::Uncertain) {
            self.window = Window::Uncertain;
            return;
        }
        self.window = match event {
            Event::Reset => match self.window {
                Window::Open(open) if open != encoder => self.window,
                _ => Window::Closed,
            },
            Event::Open => Window::Open(encoder),
            Event::Close if matched => Window::Closed,
            Event::Close => match self.window {
                Window::Open(_) => Window::Uncertain,
                _ => Window::Unseen,
            },
        };
    }

    fn check(&self, encoder: u64) -> Result<(), &'static str> {
        match self.window {
            Window::Open(open) if open == encoder => Err(WINDOW_OPEN),
            Window::Closed | Window::Open(_) => Ok(()),
            Window::Unseen | Window::Uncertain => Err(WINDOW_UNKNOWN),
        }
    }
}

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

pub(super) fn original_matches(image: &[u8]) -> bool {
    SITES.into_iter().all(|site| {
        let at = site as usize;
        image.get(at..at + ORIGINAL.len()) == Some(&ORIGINAL)
    })
}

pub(super) fn verify_readback(image: &mut [u8], base: u64, targets: [u64; SITES.len()]) -> Result<(), u64> {
    for (site, target) in SITES.into_iter().zip(targets) {
        let at = site as usize;
        let expected = crate::patch::enc_jmp(base + site, target);
        if expected.is_none() || image.get(at..at + ORIGINAL.len()) != expected.as_ref().map(|jump| &jump[..]) {
            restore_originals(image);
            return Err(site);
        }
    }
    Ok(())
}

pub(super) fn restore_originals(image: &mut [u8]) {
    for site in SITES {
        let at = site as usize;
        image[at..at + ORIGINAL.len()].copy_from_slice(&ORIGINAL);
    }
    assert!(original_matches(image), "restoring the depth clip hook bytes failed");
}

#[derive(Default)]
pub(super) struct Checks {
    pub(super) walks: AtomicU64,
    pub(super) image_mismatch: AtomicU64,
    pub(super) candidate_route_covered: AtomicU64,
    // 7B.54: Closed walks that reach the witness compare, and those the compare refuses. covered == closed - refused.
    pub(super) candidate_route_closed: AtomicU64,
    pub(super) candidate_route_closed_refused: AtomicU64,
    witness_differs: AtomicU64,
    reset_emits: AtomicU64,
    opens: AtomicU64,
    closes: AtomicU64,
    close_unmatched: AtomicU64,
    window_nested: AtomicU64,
    window_open_at_walk: AtomicU64,
    window_unknown: AtomicU64,
    no_local_event_walks: AtomicU64,
    no_local_event_witness_equal: AtomicU64,
    no_local_event_witness_differs: AtomicU64,
    changed_in_walk: AtomicU64,
    slot_producer_missing: AtomicU64,
    lost_epoch: AtomicU64,
    word_unread: AtomicU64,
    words_01: AtomicU64,
    words_00: AtomicU64,
    words_other: AtomicU64,
    bit22: AtomicU64,
}

impl Checks {
    pub(super) fn reset(&self) {
        for count in [&self.walks, &self.image_mismatch, &self.witness_differs, &self.candidate_route_covered,
            &self.candidate_route_closed, &self.candidate_route_closed_refused,
            &self.reset_emits, &self.opens, &self.closes, &self.close_unmatched, &self.window_nested,
            &self.window_open_at_walk, &self.window_unknown, &self.changed_in_walk,
            &self.no_local_event_walks, &self.no_local_event_witness_equal, &self.no_local_event_witness_differs,
            &self.slot_producer_missing, &self.word_unread, &self.words_01, &self.words_00,
            &self.words_other, &self.bit22] {
            count.store(0, Relaxed);
        }
    }

    fn note_word(&self, event: Event, word: Option<u32>) -> bool {
        let (hit, good) = match event {
            Event::Reset => (&self.reset_emits, &self.words_01),
            Event::Open => (&self.opens, &self.words_00),
            Event::Close => (&self.closes, &self.words_01),
        };
        hit.fetch_add(1, Relaxed);
        let Some(word) = word else {
            self.word_unread.fetch_add(1, Relaxed);
            return false;
        };
        let correct_bits = word & CLIP_MASK == event.expected();
        let counter = if correct_bits { good } else { &self.words_other };
        counter.fetch_add(1, Relaxed);
        let discard = word & (1 << 22) != 0;
        if discard { self.bit22.fetch_add(1, Relaxed); }
        correct_bits && !discard
    }

    pub(super) fn observe(&self, slot: &mut ClipSlot, event: Event, encoder: u64, word: Option<u32>, epoch: u64) {
        slot.observe(event, encoder, word, epoch, self);
    }

    pub(super) fn missing_producer(&self, event: Event, word: Option<u32>, epoch: u64) {
        self.lost_epoch.fetch_max(epoch, AcqRel);
        self.note_word(event, word);
        self.slot_producer_missing.fetch_add(1, Relaxed);
    }

    pub(super) fn check_open(&self, slot: &ClipSlot, encoder: u64, epoch: u64, image_ok: bool) -> Result<(), &'static str> {
        self.walks.fetch_add(1, Relaxed);
        let result = if !image_ok {
            Err(IMAGE_MISMATCH)
        } else if slot.epoch != epoch {
            Err(NO_LOCAL_EVENT)
        } else if self.lost_epoch.load(Acquire) == epoch {
            Err(WINDOW_UNKNOWN)
        } else {
            slot.check(encoder)
        };
        if result == Err(NO_LOCAL_EVENT) { self.no_local_event_walks.fetch_add(1, Relaxed); }
        match result {
            Err(IMAGE_MISMATCH) => self.image_mismatch.fetch_add(1, Relaxed),
            Err(WINDOW_OPEN) => self.window_open_at_walk.fetch_add(1, Relaxed),
            Err(_) => self.window_unknown.fetch_add(1, Relaxed),
            Ok(()) => 0,
        };
        result
    }

    pub(super) fn check_sealed(&self, changed: bool, epoch: u64) -> Result<(), &'static str> {
        if changed {
            self.changed_in_walk.fetch_add(1, Relaxed);
            return Err(CHANGED);
        }
        if self.lost_epoch.load(Acquire) == epoch {
            self.window_unknown.fetch_add(1, Relaxed);
            return Err(WINDOW_UNKNOWN);
        }
        Ok(())
    }

    pub(super) fn check_witness(&self, word: u32) -> Result<(), &'static str> {
        if word & CLIP_MASK == CLOSED_WORD { return Ok(()); }
        self.witness_differs.fetch_add(1, Relaxed);
        Err(WITNESS_DIFFERS)
    }

    pub(super) fn note_no_local_event_witness(&self, word: u32) {
        let counter = if word & CLIP_MASK == CLOSED_WORD {
            &self.no_local_event_witness_equal
        } else {
            &self.no_local_event_witness_differs
        };
        counter.fetch_add(1, Relaxed);
    }

    pub(super) fn render(&self, out: &mut String, label: &str, view: &str, hooks: bool) {
        let walks = self.walks.load(Relaxed);
        let witness_differs = self.witness_differs.load(Relaxed);
        let image_mismatch = self.image_mismatch.load(Relaxed);
        let load = |counter: &AtomicU64| counter.load(Relaxed);
        let reset_emits = load(&self.reset_emits);
        let opens = load(&self.opens);
        let closes = load(&self.closes);
        let close_unmatched = load(&self.close_unmatched);
        let window_nested = load(&self.window_nested);
        let window_open_at_walk = load(&self.window_open_at_walk);
        let changed_in_walk = load(&self.changed_in_walk);
        let candidate_route_covered = load(&self.candidate_route_covered);
        let words_01 = load(&self.words_01);
        let words_00 = load(&self.words_00);
        let words_other = load(&self.words_other);
        let bit22 = load(&self.bit22);
        let _ = write!(out, "NPASS PACKET_CLIP label={label} view={view} reset_emits={reset_emits} opens={opens} closes={closes} close_unmatched={close_unmatched} window_nested={window_nested} window_open_at_walk={window_open_at_walk} changed_in_walk={changed_in_walk} witness_differs={witness_differs} image_mismatch={image_mismatch} walks={walks} candidate_route_covered={candidate_route_covered} words_01={words_01} words_00={words_00} words_other={words_other} bit22={bit22}");
        if hooks {
            let walks = load(&self.no_local_event_walks);
            let equal = load(&self.no_local_event_witness_equal);
            let differs = load(&self.no_local_event_witness_differs);
            let unobserved = walks.saturating_sub(equal + differs);
            let _ = write!(out, " clip_no_local_event_walks={walks} clip_no_local_event_witness_equal={equal} clip_no_local_event_witness_differs={differs} clip_no_local_event_witness_unobserved={unobserved}");
            // Closed proofs only exist with the hooks, so these keys ride the hooks suffix (the hook-free row is unchanged).
            let closed = load(&self.candidate_route_closed);
            let closed_refused = load(&self.candidate_route_closed_refused);
            let _ = write!(out, " candidate_route_closed={closed} candidate_route_closed_refused={closed_refused}");
        }
        out.push('\n');
        super::packet::render_refusal(out, label, WITNESS_DIFFERS, witness_differs);
        super::packet::render_refusal(out, label, IMAGE_MISMATCH, image_mismatch);
    }

    pub(super) fn render_hooks(&self, out: &mut String, label: &str) {
        for (reason, counter) in [
            (WINDOW_OPEN, &self.window_open_at_walk), ("window_nested", &self.window_nested),
            ("close_unmatched", &self.close_unmatched), (CHANGED, &self.changed_in_walk),
            (WINDOW_UNKNOWN, &self.window_unknown), (PRODUCER_MISSING, &self.slot_producer_missing),
            (NO_LOCAL_EVENT, &self.no_local_event_walks),
            (WORD_UNREAD, &self.word_unread),
        ] {
            super::packet::render_refusal(out, label, reason, counter.load(Relaxed));
        }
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
