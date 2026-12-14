use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::gpu::flightrec::MeasurementSlot;

use super::sites::{Abi, Fingerprint, Handler, Site, Sites};

pub(in crate::gpu::native_pass) const EMIT: u64 = 0x911f44;
pub(in crate::gpu::native_pass) const BOUND: u64 = 0x912486;
pub(super) const GROUP: &str = "packet_viewport_bind";
pub(in crate::gpu::native_pass) const IMAGE_MISMATCH: &str = "viewport_image_mismatch";
pub(in crate::gpu::native_pass) const BIND_SKIPPED: &str = "viewport_bind_skipped";
pub(in crate::gpu::native_pass) const BIND_UNSEEN: &str = "viewport_bind_unseen";
pub(in crate::gpu::native_pass) const PASS_ENCODER_MISMATCH: &str = "viewport_pass_encoder_mismatch";
pub(in crate::gpu::native_pass) const PASS_UNREAD: &str = "viewport_pass_unread";
pub(in crate::gpu::native_pass) const BIND_OUTSIDE_FAMILY: &str = "viewport_bind_outside_family";

const NO_VECTORS: Abi = Abi { xmm: 0, prologue_stack_bytes: 0 };

const fn site(rva: u64, len: usize, hash: u64, abi: Abi, handler: Handler) -> Site {
    Site { code: Fingerprint { rva, len, hash }, abi, handler, optional: false }
}

pub(super) fn sites() -> Sites {
    Sites {
        name: GROUP,
        hooks: vec![
            site(EMIT, 7, 0x1281de3e55f1bb87, NO_VECTORS, Handler::Packet),
            site(BOUND, 7, 0x854bb3db0499b320, NO_VECTORS, Handler::Packet),
        ],
        callers: &[],
    }
}

pub(in crate::gpu::native_pass) fn image_matches(image: &[u8]) -> bool {
    // Decision 18.1 and WD-VIEWPORT-SKIP. Include the bind call, the
    // viewport packet calls, and the constants used by those instructions.
    [
        (0x91247a, &b"\x31\xf6\x31\xd2\x4c\x89\xf7\xe8\xea\xf9\xff\xff\x48\x8b\x95\x28\xff\xff\xff"[..]),
        (0x911ef6, &b"\xc4\xe2\x79\x18\x15\x25\xc2\xa6\x01\xc5\xfa\x10\x05\x1d\xc2\xa6\x01"[..]),
        (0x911f1a, &b"\xc5\xf0\x57\xc9\xe8\x5d\xd5\x40\x01"[..]),
        (0x911f37, &b"\xe8\xb4\x63\x40\x01"[..]),
        (EMIT as usize, &b"\x44\x89\xab\xa8\x00\x00\x00"[..]),
        (0x1d1f529, &b"\xc7\x40\x44\x00\x00\x00\x00\xc7\x40\x4c\x00\x00\x80\x3f"[..]),
        (0x1d1f54e, &b"\xc5\xf0\x59\x05\x6a\x4d\x7d\x00"[..]),
        (0x237e124, &b"\x00\x00\x80\x3f"[..]),
        (0x24f42c0, &b"\x00\x00\x00\xbf\x00\x00\x00\x3f"[..]),
    ].into_iter().all(|(at, bytes)| image.get(at..at + bytes.len()) == Some(bytes))
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(in crate::gpu::native_pass) enum Outcome {
    #[default]
    Unseen,
    Emitted,
    Skipped,
}

pub(in crate::gpu::native_pass) enum WalkBind {
    Reaching(Outcome),
    OutsideFamily,
    EncoderMismatch,
    PassUnread,
}

/// Whether the walk's own pass emitted the viewport its draws use, for the typed record. Unlike
/// `Counts::check_walk` this counts nothing and admits only a bind that reached `EMIT` in the
/// walk's pass on a matching image. A skipped emit (the title's cache hit) points at an earlier
/// writer and stays a lead, and a walk outside the spot and cascade family has no bind to prove.
#[allow(dead_code)] // Taken by direct/members/state.rs when the lead wires the viewport.
pub(in crate::gpu::native_pass) fn in_force(image_matches: bool, bind: &WalkBind) -> Result<(), &'static str> {
    if !image_matches { return Err(IMAGE_MISMATCH); }
    match bind {
        WalkBind::Reaching(Outcome::Emitted) => Ok(()),
        WalkBind::Reaching(Outcome::Skipped) => Err(BIND_SKIPPED),
        WalkBind::Reaching(Outcome::Unseen) => Err(BIND_UNSEEN),
        WalkBind::EncoderMismatch => Err(PASS_ENCODER_MISMATCH),
        WalkBind::PassUnread => Err(PASS_UNREAD),
        WalkBind::OutsideFamily => Err(BIND_OUTSIDE_FAMILY),
    }
}

const EVENT_FIELDS: usize = 12;
type EventCounts = [u64; EVENT_FIELDS];
// Key both acceptance cuts by arm epoch so a partial window cannot reuse an old edge.
static EVENT_CUTS: OnceLock<[MeasurementSlot<EVENT_FIELDS>; 2]> = OnceLock::new();

pub(in crate::gpu::native_pass) fn window_events(epoch: u64) -> EventCounts {
    EVENT_CUTS.get()
        .and_then(|[first, last]| first.read(epoch).zip(last.read(epoch)))
        .map_or_else(EventCounts::default, |(first, last)| {
            std::array::from_fn(|i| last[i].saturating_sub(first[i]))
        })
}

#[derive(Default)]
pub(in crate::gpu::native_pass) struct Counts {
    pub(in crate::gpu::native_pass) binds: AtomicU64,
    // One emitted/skipped pair each for spot, cascade, prologue and other.
    outcomes: [[AtomicU64; 2]; 4],
    emit_hits: AtomicU64,
    emit_other_caller: AtomicU64,
    emit_unmatched: AtomicU64,
    walks: AtomicU64,
    walks_skipped: AtomicU64,
    members: AtomicU64,
    members_skipped: AtomicU64,
    bind_unseen: AtomicU64,
    pass_encoder_mismatch: AtomicU64,
    pass_unread: AtomicU64,
    image_mismatch: AtomicU64,
}

impl Counts {
    pub(in crate::gpu::native_pass) fn reset(&self) {
        EVENT_CUTS.get_or_init(|| std::array::from_fn(|_| MeasurementSlot::new()));
        for count in self.outcomes.iter().flatten().chain([
            &self.binds, &self.emit_hits, &self.emit_other_caller, &self.emit_unmatched,
            &self.walks, &self.walks_skipped, &self.members, &self.members_skipped,
            &self.bind_unseen, &self.pass_encoder_mismatch, &self.pass_unread, &self.image_mismatch,
        ]) {
            count.store(0, Relaxed);
        }
    }

    pub(in crate::gpu::native_pass) fn capture_cut(&self, epoch: u64, last: bool) {
        if let Some(cuts) = EVENT_CUTS.get() {
            cuts[usize::from(last)].write(epoch, self.event_counts());
        }
    }

    pub(in crate::gpu::native_pass) fn event_counts(&self) -> EventCounts {
        let mut counts = [0; EVENT_FIELDS];
        counts[..4].copy_from_slice(&[
            self.binds.load(Relaxed), self.emit_hits.load(Relaxed),
            self.emit_other_caller.load(Relaxed), self.emit_unmatched.load(Relaxed),
        ]);
        for (sample, count) in counts[4..].iter_mut().zip(self.outcomes.iter().flatten()) {
            *sample = count.load(Relaxed);
        }
        counts
    }

    pub(in crate::gpu::native_pass) fn from_bind(&self, caller: Option<u64>) -> bool {
        self.emit_hits.fetch_add(1, Relaxed);
        if caller == Some(BOUND) { return true; }
        self.emit_other_caller.fetch_add(1, Relaxed);
        false
    }

    pub(in crate::gpu::native_pass) fn emit(&self, outcome: Option<&mut Outcome>) {
        if let Some(outcome) = outcome {
            *outcome = Outcome::Emitted;
        } else {
            self.emit_unmatched.fetch_add(1, Relaxed);
        }
    }

    pub(in crate::gpu::native_pass) fn bound(&self, outcome: &mut Outcome, caller: u32) {
        if *outcome == Outcome::Unseen { *outcome = Outcome::Skipped; }
        let group = match caller {
            0xa12ed6 => 0,
            0xa136ed | 0xa137fb => 1,
            0xa112d9 => 2,
            _ => 3,
        };
        self.outcomes[group][usize::from(*outcome == Outcome::Skipped)].fetch_add(1, Relaxed);
    }

    pub(in crate::gpu::native_pass) fn check_walk(
        &self, image_matches: bool, bind: WalkBind, count: usize,
    ) -> Result<(), &'static str> {
        self.walks.fetch_add(1, Relaxed);
        self.members.fetch_add(count as u64, Relaxed);
        if !image_matches {
            self.image_mismatch.fetch_add(1, Relaxed);
            return Err(IMAGE_MISMATCH);
        }
        match bind {
            WalkBind::Reaching(Outcome::Skipped) => {
                self.walks_skipped.fetch_add(1, Relaxed);
                self.members_skipped.fetch_add(count as u64, Relaxed);
                Err(BIND_SKIPPED)
            }
            WalkBind::Reaching(Outcome::Unseen) => {
                self.bind_unseen.fetch_add(1, Relaxed);
                Err(BIND_UNSEEN)
            }
            WalkBind::EncoderMismatch => {
                self.pass_encoder_mismatch.fetch_add(1, Relaxed);
                Err(PASS_ENCODER_MISMATCH)
            }
            WalkBind::PassUnread => {
                self.pass_unread.fetch_add(1, Relaxed);
                Err(PASS_UNREAD)
            }
            WalkBind::Reaching(Outcome::Emitted) | WalkBind::OutsideFamily => Ok(()),
        }
    }

    pub(in crate::gpu::native_pass) fn render(
        &self, out: &mut String, label: &str, view: &str, witness: Option<(u64, u64)>, events: EventCounts,
    ) {
        let load = |count: &AtomicU64| count.load(Relaxed);
        let [binds, emit_hits, emit_other_caller, emit_unmatched, spot_emitted, spot_skipped,
            cascade_emitted, cascade_skipped, prologue_emitted, prologue_skipped, other_emitted,
            other_skipped] = events;
        let emitted = spot_emitted + cascade_emitted + prologue_emitted + other_emitted;
        let skipped = spot_skipped + cascade_skipped + prologue_skipped + other_skipped;
        let unseen = binds.saturating_sub(emitted + skipped);
        let walks = load(&self.walks);
        let walks_skipped = load(&self.walks_skipped);
        let members = load(&self.members);
        let members_skipped = load(&self.members_skipped);
        let skipped_share = if members == 0 { 0.0 } else { members_skipped as f64 / members as f64 };
        let bind_unseen = load(&self.bind_unseen);
        let image_mismatch = load(&self.image_mismatch);
        let [witness_differs, z_half] = witness.map_or_else(
            || ["unavailable".into(), "unavailable".into()],
            |(differs, half)| [differs.to_string(), half.to_string()],
        );
        let _ = writeln!(out, "NPASS PACKET_VIEWPORT label={label} view={view} binds={binds} emitted={emitted} skipped={skipped} unseen={unseen} spot_emitted={spot_emitted} spot_skipped={spot_skipped} cascade_emitted={cascade_emitted} cascade_skipped={cascade_skipped} prologue_emitted={prologue_emitted} prologue_skipped={prologue_skipped} other_emitted={other_emitted} other_skipped={other_skipped} emit_hits={emit_hits} emit_other_caller={emit_other_caller} emit_unmatched={emit_unmatched} walks={walks} walks_skipped={walks_skipped} members={members} members_skipped={members_skipped} skipped_share={skipped_share:.6} bind_skipped={walks_skipped} bind_unseen={bind_unseen} witness_differs={witness_differs} image_mismatch={image_mismatch} z_half={z_half}");
        use crate::gpu::native_pass::packet::render_refusal;
        render_refusal(out, label, "viewport_witness_differs", witness_differs);
        for (reason, count) in [
            (BIND_SKIPPED, walks_skipped), (BIND_UNSEEN, bind_unseen),
            (PASS_ENCODER_MISMATCH, load(&self.pass_encoder_mismatch)),
            (PASS_UNREAD, load(&self.pass_unread)), (IMAGE_MISMATCH, image_mismatch),
            ("viewport_emit_unmatched", load(&self.emit_unmatched)),
        ] {
            render_refusal(out, label, reason, count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_emitted_bind_on_a_matching_image_is_in_force() {
        assert_eq!(in_force(true, &WalkBind::Reaching(Outcome::Emitted)), Ok(()));
        assert_eq!(in_force(false, &WalkBind::Reaching(Outcome::Emitted)), Err(IMAGE_MISMATCH));
        for (bind, reason) in [
            (WalkBind::Reaching(Outcome::Skipped), BIND_SKIPPED),
            (WalkBind::Reaching(Outcome::Unseen), BIND_UNSEEN),
            (WalkBind::EncoderMismatch, PASS_ENCODER_MISMATCH),
            (WalkBind::PassUnread, PASS_UNREAD),
            (WalkBind::OutsideFamily, BIND_OUTSIDE_FAMILY),
        ] {
            assert_eq!(in_force(true, &bind), Err(reason));
        }
        // The census check still admits a walk outside the family; the typed proof does not.
        let counts = Counts::default();
        assert_eq!(counts.check_walk(true, WalkBind::OutsideFamily, 1), Ok(()));
    }
}
