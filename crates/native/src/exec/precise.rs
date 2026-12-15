//! Scope the source of a coalesced guest dependency. Unknown consumers may
//! include indirect arguments, attachment loads, shader reads and transfers.
//! Never consume a write with visibility only for the very next command.
use super::{Exec, defer::Cmds};
use crate::pm4::op;
use ash::vk::{self, AccessFlags as A, PipelineStageFlags as S};
use std::sync::{Once, atomic::{AtomicBool, Ordering::Relaxed}};

static BR_PRECISE: AtomicBool = AtomicBool::new(false);

pub(super) fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| BR_PRECISE.store(
        std::env::var("DS_NATIVE_BR_PRECISE").as_deref() == Ok("1"), Relaxed,
    ));
}

pub fn set_br_precise(on: bool) {
    init();
    BR_PRECISE.store(on, Relaxed);
}

pub fn br_precise() -> bool {
    BR_PRECISE.load(Relaxed)
}

/// Retain the actual controls through both queues. Extra is DW7 for
/// ACQUIRE_MEM and DW2 for RELEASE_MEM. No addresses are decoded here.
#[derive(Clone, Copy, Debug)]
pub struct GuestSync {
    pub opcode: u32,
    pub control: u32,
    pub extra: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Scope {
    // A known global request can exclude stages proven empty since the
    // last complete boundary. Unknown controls cannot use this shortcut.
    Global,
    Sources(S, A),
    ShaderInvalidate,
}

use Scope::{Global, Sources};

fn depth() -> Scope {
    Sources(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS, A::DEPTH_STENCIL_ATTACHMENT_WRITE)
}

fn color() -> Scope {
    Sources(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE)
}

impl Scope {
    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Sources(s, a), Sources(t, b)) => Sources(s | t, a | b),
            (Self::ShaderInvalidate, Self::ShaderInvalidate) => Self::ShaderInvalidate,
            _ => Global,
        }
    }

    // gfx10 PAL gfx9CmdUtil.cpp VgtEventIndex, Gfx10AcquireMemGcrCntl
    // and BuildAcquireMem. A shader invalidate does not identify the
    // producer. It could be a render target, DMA or a shader store.
    fn acquire(control: u32, gcr: u32) -> Option<Self> {
        const CB: u32 = 0x0200_3fc0;
        const DB: u32 = 0x0400_4001;
        const OTHER: u32 = 0x0028_0002;
        let coher = control & 0x7fff_ffff;
        if coher & !(CB | DB | OTHER) != 0 || gcr & !0x3ffff != 0 {
            return None;
        }
        // GLI/GLK/GLV/GL1/GLM/GL2 actions, range, discard and sequence.
        // No cache range can by itself exclude any producer stage.
        // Isolated GLI/GLK/GLV/GL1 invalidation. No L2, metadata,
        // writeback, destination-base waits or other cache domains.
        if coher == 0 && gcr != 0 && gcr & !0x383 == 0 {
            return Some(Self::ShaderInvalidate);
        }
        if gcr != 0 || coher & OTHER != 0 {
            return Some(Global);
        }
        Some(match (coher & CB != 0, coher & DB != 0) {
            (true, true) => color().union(depth()),
            (true, false) => color(),
            (false, true) => depth(),
            (false, false) => Global,
        })
    }

    fn event(control: u32) -> Option<Self> {
        // Match index as well as type. Unexpected qualifiers stay full.
        Some(match control {
            0x407 => Sources(S::COMPUTE_SHADER, A::SHADER_WRITE),
            0x40f => Sources(S::VERTEX_SHADER, A::SHADER_WRITE),
            0x410 => Sources(S::FRAGMENT_SHADER, A::SHADER_WRITE),
            0x2a | 0x2c => depth(),
            0x2e | 0x31 => color(),
            0x06 | 0x16 => Global,
            _ => return None,
        })
    }

    fn release(control: u32, graphics: bool) -> Option<Self> {
        // PAL BuildReleaseMemInternal. ACE treats CS_DONE as EOP.
        // EOS on the graphics ring has no GCR actions. Cache policy
        // selects placement, never a synchronization scope.
        let event = control & !0x0600_0000;
        Some(match event {
            0x62f if graphics => Sources(S::COMPUTE_SHADER, A::SHADER_WRITE),
            0x630 if graphics => Sources(S::FRAGMENT_SHADER, A::SHADER_WRITE),
            0x62f => Global,
            _ if matches!(event & !0x00ff_f000, 0x504 | 0x514 | 0x528 | 0x529 | 0x52b | 0x52d) => Global,
            _ => return None,
        })
    }

    fn decode(p: GuestSync, graphics: bool) -> Option<Self> {
        match p.opcode {
            // MEC offload_enable is bit 31 on CS_PARTIAL_FLUSH.
            op::EVENT_WRITE if !graphics && p.control == 0x8000_0407 => Self::event(0x407),
            op::EVENT_WRITE => Self::event(p.control),
            op::ACQUIRE_MEM => Self::acquire(p.control, p.extra),
            op::RELEASE_MEM => Self::release(p.control, graphics),
            // Legacy EOP has different cache bits. All actions retire
            // at end of pipe. Do not interpret these as gfx10 GCR.
            op::EVENT_WRITE_EOP => Some(Global),
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => Some(Global),
            _ => None,
        }
    }

    fn resolve(self, compute_only: bool, markers: bool, compute_lane: bool) -> Option<(S, A)> {
        // An AMD marker is a transfer write performed at its requested
        // stage or TRANSFER. Never omit either, or claim that a BOTTOM
        // dependency permits overlap with preceding graphics.
        if compute_only && (!matches!(self, Sources(..)) || markers) {
            let mut stages = S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::TRANSFER;
            if markers {
                stages |= S::BOTTOM_OF_PIPE;
            }
            return Some((stages, A::SHADER_WRITE | A::TRANSFER_WRITE));
        }
        match self {
            Self::ShaderInvalidate if !markers => Some((S::ALL_COMMANDS, A::MEMORY_WRITE)),
            Sources(s, a) if !markers && (!compute_lane || s == S::COMPUTE_SHADER) => Some((s, a)),
            _ => None,
        }
    }

    fn destination(self, markers: bool, compute_lane: bool) -> (S, A) {
        if self == Self::ShaderInvalidate && !markers {
            // Stage records can also be copied to the ring by transfer.
            let mut stages = S::COMPUTE_SHADER | S::TRANSFER;
            if !compute_lane {
                stages |= S::VERTEX_SHADER | S::FRAGMENT_SHADER;
            }
            (stages, A::SHADER_READ | A::UNIFORM_READ | A::TRANSFER_READ)
        } else {
            (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE)
        }
    }
}

#[derive(Default)]
pub(super) struct State {
    pub(super) pending: Option<Scope>,
    // Set only by the dispatch entry points. Every opaque cb_in resets
    // this, even on a clean buffer. Carried with the lane across switches.
    pub(super) compute_only: bool,
}

impl Exec {
    /// Both words can be written separately. Always wait for the newest
    /// remote submission. Only a wholly remote label replaces local order.
    pub fn label_dependency(
        here: usize, lo: Option<(u8, u64)>, hi: Option<(u8, u64)>, wide: bool,
    ) -> (u64, bool) {
        let remote = |word: Option<(u8, u64)>| {
            word.filter(|&(lane, _)| lane as usize != here).map_or(0, |(_, v)| v)
        };
        let first = remote(lo);
        let last = if wide { remote(hi) } else { first };
        (first.max(last), first != 0 && last != 0)
    }

    pub fn marker_order_pending(&self) -> bool {
        // Unlike other full_pending callers the marker itself upgrades
        // the pending dependency when it is recorded.
        self.dirty && !self.dirty_light
    }

    pub fn profile_packet(&mut self, p: GuestSync) {
        if self.gprof.is_some() {
            self.gsync(p.opcode as u8, u64::from(p.control) | (u64::from(p.extra) << 32));
        }
    }

    #[track_caller]
    pub fn guest_order(&mut self, p: GuestSync, reason: usize, graphics: bool) {
        self.profile_packet(p);
        if !br_precise() {
            self.order_why(reason);
            return;
        }
        let mut scope = Scope::decode(p, graphics);
        if reason == 0 {
            // A real CP transfer must also wait for any earlier user of
            // the label bytes, even for an end-of-shader release.
            scope = scope.map(|_| Global);
        }
        if self.dirty {
            scope = self.precise.pending.zip(scope).map(|(old, new)| old.union(new));
        }
        self.order_why(reason);
        // A precise request may not be consumed as a soft hazard edge.
        self.hazards.soft = false;
        self.precise.pending = scope;
    }

    /// Called after lane_wait. A host observation of a completed timeline
    /// value alone is not a Vulkan memory dependency.
    pub fn ordered_by_lane(&self, other: usize, value: u64) -> bool {
        if !self.lanes_active() || other != 1 - self.lane || value == 0 {
            return false;
        }
        let sem = if other == 0 { self.timeline } else { self.l1_timeline };
        self.waited_sub[self.lane] >= value
            || self.waits[self.lane].is_some_and(|(s, v)| s == sem && v >= value)
    }

    pub(super) fn precise_barrier(&mut self, cb: vk::CommandBuffer) -> bool {
        let Some(scope) = self.precise.pending.take() else { return false };
        let Some((src, writes)) = scope.resolve(
            self.precise.compute_only, !self.marks_open.is_empty(), self.lane != 0,
        ) else { return false };
        let (dst, reads) = scope.destination(!self.marks_open.is_empty(), self.lane != 0);
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(writes)
            .dst_access_mask(reads)];
        unsafe {
            self.rc.cmd_pipeline_barrier(cb, src, dst, vk::DependencyFlags::empty(), &mb, &[], &[])
        };
        self.stats.scoped_barriers += 1;
        if self.gprof.is_some() {
            self.gsync(4, u64::from(src.as_raw()) | (u64::from(dst.as_raw()) << 32));
            self.dirty_site = 2_000_000 + src.as_raw();
        }
        true
    }
}

#[cfg(test)]
mod br_precise_cpu {
    use super::*;

    fn packet(opcode: u32, control: u32, extra: u32) -> GuestSync {
        GuestSync { opcode, control, extra }
    }

    #[test]
    fn partial_flush_sources_and_cache_events() {
        for (control, stage) in [(0x407, S::COMPUTE_SHADER), (0x40f, S::VERTEX_SHADER), (0x410, S::FRAGMENT_SHADER)] {
            let scope = Scope::decode(packet(op::EVENT_WRITE, control, 0), true).unwrap();
            assert!(scope == Sources(stage, A::SHADER_WRITE));
            assert!(scope.resolve(false, false, false) == Some((stage, A::SHADER_WRITE)));
        }
        for c in [0x2a, 0x2c] {
            assert!(Scope::event(c) == Some(depth()));
        }
        for c in [0x2e, 0x31] {
            assert!(Scope::event(c) == Some(color()));
        }
        for index in 0..16 {
            for event in 0..64 {
                let c = (index << 8) | event;
                let known = matches!(c, 0x407 | 0x40f | 0x410 | 0x2a | 0x2c | 0x2e | 0x31 | 6 | 0x16);
                assert_eq!(Scope::event(c).is_some(), known);
            }
        }
        assert!(Scope::event(0x8000_0407).is_none());
        assert!(Scope::decode(packet(op::EVENT_WRITE, 0x8000_0407, 0), false) == Scope::event(0x407));
    }

    #[test]
    fn acquire_domains_and_gcr() {
        for engine in [0, 1 << 31] {
            for bit in 0..31 {
                let c = 1u32 << bit;
                let expected = match bit {
                    6..=13 | 25 => Some(color()),
                    0 | 14 | 26 => Some(depth()),
                    1 | 19 | 21 => Some(Global),
                    _ => None,
                };
                assert!(Scope::decode(packet(op::ACQUIRE_MEM, engine | c, 0), true) == expected);
            }
        }
        assert!(Scope::acquire(0x0600_0000, 0) == Some(color().union(depth())));
        for bits in 0..=0x7ffff {
            let expected = if bits > 0x3ffff {
                None
            } else if bits != 0 && bits & !0x383 == 0 {
                Some(Scope::ShaderInvalidate)
            } else {
                Some(Global)
            };
            assert!(Scope::acquire(0, bits) == expected);
        }
        assert!(Scope::acquire(0x4000, 0x100) == Some(Global));
        let (stages, access) = Scope::ShaderInvalidate.destination(false, true);
        assert!(stages == (S::COMPUTE_SHADER | S::TRANSFER));
        assert!(access.contains(A::SHADER_READ | A::TRANSFER_READ));
        assert!(Scope::ShaderInvalidate.destination(false, false).0.contains(S::FRAGMENT_SHADER | S::VERTEX_SHADER));
    }

    #[test]
    fn release_eos_eop_and_cache_policy() {
        for policy in 0..4 {
            let flags = policy << 25;
            assert!(Scope::release(flags | 0x62f, true) == Scope::event(0x407));
            assert!(Scope::release(flags | 0x630, true) == Scope::event(0x410));
            assert!(Scope::release(flags | 0x62f, false) == Some(Global));
            assert!(Scope::release(flags | 0x630, false).is_none());
            for gcr in 0..4096 {
                let control = flags | (gcr << 12);
                for event in [0x504, 0x514, 0x528, 0x529, 0x52b, 0x52d] {
                    assert!(Scope::decode(packet(op::RELEASE_MEM, control | event, 0), true) == Some(Global));
                }
                if gcr != 0 {
                    assert!(Scope::release(control | 0x62f, true).is_none());
                }
            }
        }
        assert!(Scope::decode(packet(op::EVENT_WRITE_EOP, 0x38514, 0), true) == Some(Global));
        assert!(Scope::release(0x52f, true).is_none());
    }

    #[test]
    fn split_release_and_local_words() {
        let local = Some((0, 9));
        let early = Some((1, 2));
        let late = Some((1, 7));
        assert_eq!(Exec::label_dependency(0, early, late, true), (7, true));
        assert_eq!(Exec::label_dependency(0, late, early, true), (7, true));
        assert_eq!(Exec::label_dependency(0, local, late, true), (7, false));
        assert_eq!(Exec::label_dependency(0, early, None, true), (2, false));
        assert_eq!(Exec::label_dependency(0, None, late, true), (7, false));
        assert_eq!(Exec::label_dependency(0, early, late, false), (2, true));
        assert_eq!(Exec::label_dependency(1, early, late, true), (0, false));
    }

    #[test]
    fn label_wait_and_marker_visibility() {
        for op in [op::WAIT_REG_MEM, op::WAIT_REG_MEM64] {
            for func in 0..8 {
                let wait = Scope::decode(packet(op, 0x10 | func, 0), true).unwrap();
                assert!(wait.resolve(false, false, false).is_none());
                let (src, a) = wait.resolve(true, true, false).unwrap();
                assert!(src.contains(S::BOTTOM_OF_PIPE | S::TRANSFER | S::COMPUTE_SHADER | S::DRAW_INDIRECT));
                assert!(a.contains(A::TRANSFER_WRITE | A::SHADER_WRITE));
                assert!(!wait.resolve(true, false, false).unwrap().0.contains(S::BOTTOM_OF_PIPE));
                assert!(wait.destination(true, false).0 == S::ALL_COMMANDS);
            }
        }
    }

    #[test]
    fn mixed_requests_and_fallback() {
        let cs = Scope::event(0x407).unwrap();
        let both = cs.union(depth());
        assert!(both == Sources(S::COMPUTE_SHADER | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::SHADER_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE));
        assert!(both.resolve(false, false, true).is_none());
        assert!(both.resolve(false, true, false).is_none());
        assert!(cs.union(Global) == Global);
        assert!(cs.union(Scope::ShaderInvalidate) == Global);
        assert!(Scope::decode(packet(0xff, 0, 0), true).is_none());
        assert!(Scope::decode(packet(op::WRITE_DATA, 0, 0), true).is_none());
        assert!(Scope::acquire(u32::MAX, u32::MAX).is_none());
    }
}
