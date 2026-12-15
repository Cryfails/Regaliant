//! Dependencies between the title's compute groups. The title can submit
//! parallel work inside one group (including many contributors to one
//! atomic counter). Only an ordering point separates producer and consumer
//! groups. Keep older groups live until their dependencies are satisfied.
//! A non-compute command consumes the original full request, including
//! any visibility that a compute-only dependency could not provide.
use super::{Exec, GK_BARRIER, Groups, Pipe, Writer, defer::Cmds};
use ash::vk::{self, AccessFlags as A, PipelineStageFlags as S};
use rdna::{
    analysis::{Plan, ResKind},
    translate::native::{HandleKind as H, Layout},
};

use std::sync::{
    Once,
    atomic::{AtomicBool, Ordering::Relaxed},
};

static BR_HAZARDS: AtomicBool = AtomicBool::new(false);
static BR_CLEARS: AtomicBool = AtomicBool::new(false);
static INIT: Once = Once::new();

pub(super) fn init() {
    INIT.call_once(|| {
        BR_CLEARS.store(
            std::env::var("DS_NATIVE_BR_CLEARS").as_deref() == Ok("1"),
            Relaxed,
        );
        BR_HAZARDS.store(
            std::env::var("DS_NATIVE_BR_HAZARDS").as_deref() == Ok("1"),
            Relaxed,
        )
    });
}

/// The full request stays pending until consumed, including across a live toggle.
pub fn set_br_hazards(on: bool) {
    init();
    BR_HAZARDS.store(on, Relaxed);
}

pub fn br_hazards_enabled() -> bool {
    init();
    BR_HAZARDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The final full dependency of a clear batch is always pending.
pub fn set_br_clears(on: bool) {
    init();
    BR_CLEARS.store(on, Relaxed);
}

pub fn br_clears_enabled() -> bool {
    init();
    BR_CLEARS.load(std::sync::atomic::Ordering::Relaxed)
}

#[derive(Clone, Copy)]
pub(super) struct Clear {
    image: vk::Image,
    first: u32,
    end: u32,
}

impl Clear {
    pub(super) fn new(image: vk::Image, first: u32, count: u32) -> Self {
        Self {
            image,
            first,
            end: first.saturating_add(count),
        }
    }

    // All levels. Treat depth and stencil as one even when only depth is cleared.
    fn overlaps(self, other: Self) -> bool {
        self.image == other.image && self.first < other.end && other.first < self.end
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Resource {
    Mirror,
    Image(vk::Image),
    Counters,
}

#[derive(Clone, Copy)]
struct Use {
    resource: Resource,
    lo: u64,
    hi: u64,
    write: bool,
    copy: bool,
    // Global compute dependency already covered this access. A later
    // transfer read still needs its own visibility.
    read_done: bool,
    compute_done: bool,
    copy_done: bool,
}

impl Use {
    fn buffer(lo: u64, len: u64, write: bool) -> Self {
        Self {
            resource: Resource::Mirror,
            lo,
            hi: lo.saturating_add(len),
            write,
            copy: false,
            read_done: false,
            compute_done: false,
            copy_done: false,
        }
    }

    fn object(resource: Resource, write: bool) -> Self {
        Self {
            resource,
            ..Self::buffer(0, 1, write)
        }
    }

    fn conflicts(self, next: Self) -> bool {
        (self.write || next.write)
            && !(if next.copy {
                self.copy_done
            } else {
                self.compute_done || (!next.write && self.read_done)
            })
            && self.resource == next.resource
            && self.lo < next.hi
            && next.lo < self.hi
    }
}

#[derive(Default)]
struct Edge {
    src: S,
    dst: S,
    access: A,
}

impl Edge {
    fn between(earlier: &[Use], next: &[Use]) -> Self {
        let mut edge = Self::default();
        for &a in earlier {
            for &b in next {
                if !a.conflicts(b) {
                    continue;
                }
                edge.src |= if a.copy {
                    S::TRANSFER
                } else {
                    S::COMPUTE_SHADER
                };
                edge.dst |= if b.copy {
                    S::TRANSFER
                } else {
                    S::COMPUTE_SHADER
                };
                if a.write {
                    // Storage writes can be read-modify-writes (including atomics).
                    edge.access |= if b.copy {
                        A::TRANSFER_READ
                    } else if b.write {
                        A::SHADER_READ | A::SHADER_WRITE
                    } else {
                        A::SHADER_READ
                    };
                }
            }
        }
        edge
    }

    fn apply(&self, earlier: &mut [Use]) {
        for a in earlier {
            if a.write {
                a.copy_done |= self.access.contains(A::TRANSFER_READ);
                a.read_done |= self.access.contains(A::SHADER_READ);
                a.compute_done |= self.access.contains(A::SHADER_READ | A::SHADER_WRITE);
            } else {
                let src = if a.copy {
                    S::TRANSFER
                } else {
                    S::COMPUTE_SHADER
                };
                a.compute_done |= self.src.contains(src) && self.dst.contains(S::COMPUTE_SHADER);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Tracker {
    pub(super) boundary: bool,
    pub(super) known: bool,
    pub(super) soft: bool,
    ordered: usize,
    clears: Vec<Clear>,
    history: Vec<Use>,
    next: Vec<Use>,
}

impl Tracker {
    pub(super) fn end_clear_batch(&mut self) {
        self.clears.clear();
    }

    pub(super) fn invalidate(&mut self) {
        self.end_clear_batch();
        self.known = false;
        self.soft = false;
        self.ordered = 0;
        self.history.clear();
    }

    pub(super) fn order(&mut self) {
        self.soft = true;
        self.ordered = self.history.len();
    }

    fn inputs(
        &mut self,
        ex: &Exec,
        pipe: &Pipe,
        rec: &[u32],
        groups: Groups,
        w: &Writer,
        plan: &Plan,
        layout: &Layout,
        image: impl Fn(u32, bool) -> Option<vk::Image>,
    ) -> Option<()> {
        let next = &mut self.next;
        next.clear();
        if ex.when.is_some() || ex.serial || ex.serial_dispatches {
            return None;
        }
        // The indirect arguments are read by the compute guard. The
        // guard's private output already has its DRAW_INDIRECT edge.
        if let Groups::Indirect(at) = groups {
            next.push(Use::buffer(at, 12, false));
        }
        for &(_, base, words) in &ex.rec_loads[0] {
            if words != 0 {
                next.push(Use {
                    copy: true,
                    ..Use::buffer(base, 4 * u64::from(words), false)
                });
            }
        }
        // Shader-private diagnostics and the shared GDS are not mirror ranges.
        if pipe
            .binds
            .iter()
            .any(|b| b.2 == ex.gds.buffer || b.2 == ex.watch.buffer || b.2 == ex.debug.buffer)
        {
            next.push(Use::object(Resource::Counters, true));
        }
        // Pointers that are resolved only on the GPU can alias any
        // mirror byte. Do not consult a potentially stale CPU snapshot.
        let mut whole_read = w.n_gpu() != 0;
        let mut whole_write = false;
        for (i, res) in plan.resources.iter().enumerate() {
            if !matches!(res.kind, ResKind::Buffer | ResKind::Global) {
                continue;
            }
            let write = res.written || res.atomic;
            if w.gpu_resolved(i) {
                whole_write |= write;
                whole_read = true;
                continue;
            }
            let at = w.address_entry(i);
            let entry = rec.get(at..at + 3)?;
            let addr = u64::from(entry[0]) | (u64::from(entry[1]) << 32);
            let offset = addr.checked_sub(ex.mirror.address)?;
            let len = u64::from(entry[2]).max(4).next_multiple_of(4);
            if offset.checked_add(len)? > ex.mirror.size {
                return None;
            }
            next.push(Use::buffer(ex.mirror.base + offset, len, write));
        }
        if whole_read {
            next.push(Use::buffer(ex.mirror.base, ex.mirror.size, whole_write));
        }
        for h in &layout.handles {
            let (storage, count) = match h.kind {
                H::Sampler => continue,
                H::Sampled { .. } => (false, 1),
                H::Sampled3dOr2d { .. } => (false, 2),
                H::Table { .. } => (false, crate::record::TABLE_LEN as usize),
                // A mip chain's consecutive views all name the same image.
                H::Storage { .. } | H::StorageMips { .. } => (true, 1),
            };
            let at = h.at as usize;
            for &index in rec.get(at..at + count)? {
                if index == 0 {
                    return None;
                }
                let img = image(index, storage)?;
                next.push(Use::object(Resource::Image(img), storage));
            }
        }
        Some(())
    }
}

impl Exec {
    /// A clear batch is bracketed by the original full dependencies.
    /// Only another clear on this lane may use the open batch. Any
    /// intervening cb_in, marker, order or flush terminates it.
    #[track_caller]
    pub(super) fn clear_commands(
        &mut self,
        clear: Clear,
    ) -> Result<(vk::CommandBuffer, bool), String> {
        let track = BR_CLEARS.load(Relaxed) && !self.serial;
        if track
            && self.full_pending()
            && !self.hazards.clears.is_empty()
            && self.hazards.clears.len() < 64
        {
            if let Some(cb) = self.cb {
                if self.hazards.clears.iter().any(|c| c.overlaps(clear)) {
                    let writes = [vk::MemoryBarrier::default()
                        .src_access_mask(A::TRANSFER_WRITE)
                        .dst_access_mask(A::TRANSFER_WRITE)];
                    unsafe {
                        self.rc.cmd_pipeline_barrier(
                            cb,
                            S::TRANSFER,
                            S::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &writes,
                            &[],
                            &[],
                        )
                    };
                    self.stats.scoped_barriers += 1;
                    if self.gprof.is_some() {
                        let site = self.dirty_site;
                        self.dirty_site = 2_000_000 + A::TRANSFER_WRITE.as_raw();
                        self.gmark(cb, GK_BARRIER, 0);
                        self.dirty_site = site;
                    }
                    // The global transfer dependency orders all earlier clears.
                    self.hazards.end_clear_batch();
                }
                return Ok((cb, true));
            }
        }
        self.need_full();
        Ok((self.cb()?, track))
    }

    #[track_caller]
    pub(super) fn after_clear(&mut self, clear: Clear, track: bool) {
        if !self.full_pending() {
            self.need_full();
        }
        if track {
            self.hazards.clears.push(clear);
        }
    }

    /// Schedule one placed record from the lister. The normal dispatch
    /// path remains responsible for all ring, guard and batch lifetimes.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_bound(
        &mut self,
        pipe: &Pipe,
        rec: &[u32],
        groups: Groups,
        w: &Writer,
        plan: &Plan,
        layout: &Layout,
        image: impl Fn(u32, bool) -> Option<vk::Image>,
    ) -> Result<(), String> {
        if !BR_HAZARDS.load(Relaxed) {
            return self.dispatch(pipe, rec, groups);
        }
        // Only a full cb_in boundary can start a new known sequence.
        if !self.hazards.known && self.cb.is_some() && !self.full_pending() {
            return self.dispatch(pipe, rec, groups);
        }
        let mut t = std::mem::take(&mut self.hazards);
        let valid = t
            .inputs(self, pipe, rec, groups, w, plan, layout, image)
            .is_some();
        let pending = valid
            && t.history.len() + t.next.len() <= 256
            && t.soft
            && self.dirty
            && self.cb.is_some();
        let site = self.dirty_site;
        if pending {
            let edge = Edge::between(&t.history[..t.ordered], &t.next);
            if !edge.src.is_empty() {
                let cb = self.cb.unwrap();
                self.end_pass(cb);
                // A tracked compute sequence never has a graphics batch.
                let cb = self.cb.ok_or("missing compute command buffer")?;
                let mb = [vk::MemoryBarrier::default()
                    .src_access_mask(A::SHADER_WRITE)
                    .dst_access_mask(edge.access)];
                let memory = if edge.access.is_empty() {
                    &mb[..0]
                } else {
                    &mb[..]
                };
                unsafe {
                    self.rc.cmd_pipeline_barrier(
                        cb,
                        edge.src,
                        edge.dst,
                        vk::DependencyFlags::empty(),
                        memory,
                        &[],
                        &[],
                    )
                };
                self.stats.scoped_barriers += 1;
                if self.gprof.is_some() {
                    self.dirty_site = 2_000_000 + edge.access.as_raw();
                    self.gmark(cb, GK_BARRIER, 0);
                }
                edge.apply(&mut t.history[..t.ordered]);
            }
            self.dirty = false;
        }
        // While the tracker is taken, cb_in records whether it actually
        // ordered the previous group. Inline barriers inside record_run
        // precede its dispatch and cannot retire that producer.
        let result = self.dispatch_inner(pipe, rec, groups);
        let reset = self.hazards.boundary;
        if reset {
            t.invalidate();
        }
        if pending && !reset && !self.dirty {
            // Retain the original request until a full consumer or the
            // next command buffer. An intervening hard request overrides it.
            self.dirty = true;
            self.dirty_site = site;
        } else {
            t.soft = false;
        }
        if valid && result.is_ok() && (reset || t.known) && t.history.len() + t.next.len() <= 256 {
            t.known = true;
            t.history.append(&mut t.next);
        } else {
            // Bound CPU work in long runs. Keep any pending full request.
            t.invalidate();
        }
        self.hazards = t;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_layers_and_boundaries() {
        use ash::vk::Handle;
        let a = vk::Image::from_raw(1);
        let all = Clear::new(a, 1, vk::REMAINING_ARRAY_LAYERS);
        assert!(all.overlaps(Clear::new(a, 8, 2)));
        assert!(!all.overlaps(Clear::new(a, 0, 1)));
        assert!(!all.overlaps(Clear::new(vk::Image::from_raw(2), 1, 1)));
        let mut t = Tracker::default();
        t.clears.push(all);
        t.invalidate();
        assert!(t.clears.is_empty());
    }

    #[test]
    fn alias_and_adjacent_ranges() {
        let store = Use::buffer(4096, 128, true);
        let read = Use::buffer(4220, 8, false);
        assert!(store.conflicts(read));
        assert!(read.conflicts(store));
        assert!(!read.conflicts(read));
        assert!(store.conflicts(store));
        assert!(!store.conflicts(Use::buffer(4224, 4, true)));
        assert!(Use::buffer(0, 8192, true).conflicts(read));
        assert!(!Use::buffer(u64::MAX - 5, 32, true).conflicts(read));
    }

    #[test]
    fn indirect_and_transfer_destinations() {
        let mut history = [Use::buffer(108, 4, true)];
        let args = Use::buffer(100, 12, false);
        let copy = Use { copy: true, ..args };
        let edge = Edge::between(&history, &[args, copy]);
        assert_eq!(edge.dst, S::COMPUTE_SHADER | S::TRANSFER);
        assert_eq!(edge.access, A::SHADER_READ | A::TRANSFER_READ);
        edge.apply(&mut history);
        assert!(!history[0].conflicts(copy));
        assert!(!history[0].conflicts(args));
        assert!(history[0].conflicts(Use::buffer(108, 4, true)));
        let war = Edge::between(&[copy], &[Use::buffer(104, 8, true)]);
        assert_eq!(war.src, S::TRANSFER);
        assert_eq!(war.dst, S::COMPUTE_SHADER);
        assert!(war.access.is_empty());
    }

    #[test]
    fn atomic_and_shared_counters() {
        let atomic = Use::buffer(20, 4, true);
        let counters = Use::object(Resource::Counters, true);
        assert!(atomic.conflicts(Use::buffer(18, 8, true)));
        assert!(!atomic.conflicts(counters));
        let e = Edge::between(&[counters], &[counters]);
        assert_eq!(e.access, A::SHADER_READ | A::SHADER_WRITE);
    }

    #[test]
    fn sampled_and_storage_views() {
        use ash::vk::Handle;
        let img = |id, write| Use::object(Resource::Image(vk::Image::from_raw(id)), write);
        assert!(img(4, true).conflicts(img(4, false)));
        assert!(img(4, false).conflicts(img(4, true)));
        assert!(!img(4, false).conflicts(img(4, false)));
        assert!(!img(4, true).conflicts(img(5, true)));
    }

    #[test]
    fn read_visibility_does_not_pay_for_transfer_or_atomic() {
        let mut history = [Use::buffer(20, 4, true)];
        let read = Use::buffer(20, 4, false);
        let edge = Edge::between(&history, &[read]);
        assert_eq!(
            (edge.src, edge.dst, edge.access),
            (S::COMPUTE_SHADER, S::COMPUTE_SHADER, A::SHADER_READ)
        );
        edge.apply(&mut history);
        assert!(!history[0].conflicts(read));
        assert!(history[0].conflicts(Use { copy: true, ..read }));
        assert!(history[0].conflicts(Use {
            write: true,
            ..read
        }));
    }

    #[test]
    fn repeated_requests_and_delayed_reader() {
        let mut t = Tracker::default();
        t.history.push(Use::buffer(100, 32, true));
        t.order();
        t.order();
        let other = Use::buffer(132, 4, false);
        assert!(
            Edge::between(&t.history[..t.ordered], &[other])
                .src
                .is_empty()
        );
        t.history.push(other);
        assert_eq!(t.ordered, 1);
        assert_eq!(
            Edge::between(&t.history[..t.ordered], &[Use::buffer(128, 12, false)]).src,
            S::COMPUTE_SHADER
        );
        t.invalidate();
        assert!(!t.soft && t.history.is_empty());
    }
}
