//! Keep compute descriptors across changes of program when both sets still match.

use super::{Cmds, Exec};
use ash::vk;
use std::collections::HashMap;
use std::sync::{Mutex, Once, atomic::{AtomicBool, Ordering::Relaxed}};

static LC_SETS: AtomicBool = AtomicBool::new(false);

pub(super) fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| LC_SETS.store(std::env::var("DS_NATIVE_LC_SETS").as_deref() == Ok("1"), Relaxed));
}

pub fn set_lc_sets(on: bool) {
    init();
    LC_SETS.store(on, Relaxed);
}

pub fn lc_sets_enabled() -> bool {
    init();
    LC_SETS.load(Relaxed)
}

// build_compute uses count 1, all stages, no immutable samplers or layout flags,
// one common heap layout and identical push ranges. buffer_set uses offset zero.
// Thus these actual writes also identify the complete layout for sets 0 and 1.
// Include the actual marks buffer, which can differ between lanes.
type Write = (u32, vk::DescriptorType, vk::Buffer, u64);

#[derive(Default)]
pub(super) struct Classes(Mutex<HashMap<Vec<Write>, usize>>);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Set {
    raw: vk::DescriptorSet,
    class: usize,
}

impl Classes {
    // Only at descriptor creation, even for pipelines created while off.
    // Equality is checked on the entire key, never on its hash alone.
    pub(super) fn identify(&self, raw: vk::DescriptorSet, writes: &[Write]) -> Set {
        let mut keys = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let class = match keys.get(writes) {
            Some(&id) => id,
            None => {
                let id = keys.len();
                keys.insert(writes.to_vec(), id);
                id
            }
        };
        Set { raw, class }
    }
}

pub(super) type Bound = (u64, vk::Pipeline, Set);

#[derive(Debug, PartialEq, Eq)]
enum Bind {
    None,
    Pipeline,
    Both,
}

#[inline]
fn plan(bound: Option<Bound>, next: Bound, reuse: bool) -> Bind {
    match bound {
        Some(old) if old == next => Bind::None,
        Some((serial, _, set)) if reuse && serial == next.0 && set.class == next.2.class => Bind::Pipeline,
        _ => Bind::Both,
    }
}

impl Exec {
    #[inline]
    pub(super) fn bind_compute(&mut self, cb: vk::CommandBuffer, pipeline: vk::Pipeline, layout: vk::PipelineLayout, set: Set) {
        let next = (self.cb_serial, pipeline, set);
        let bind = plan(self.cbind, next, LC_SETS.load(Relaxed));
        if bind == Bind::None {
            return;
        }
        unsafe {
            self.rc.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            if bind == Bind::Both {
                self.rc.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set.raw, self.gpu.heap_set], &[]);
            }
        }
        // Cache the logical binding. A retained set has identical contents and
        // compatibility, including if the switch flips before the next command.
        self.cbind = Some(next);
    }
}

#[cfg(test)]
mod lc_sets_cpu {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn exact_writes_including_lane_and_range() {
        let keys = Classes::default();
        let raw = vk::DescriptorSet::null();
        let base = (0, vk::DescriptorType::STORAGE_BUFFER, vk::Buffer::from_raw(1), 4096);
        let other = (1, base.1, vk::Buffer::from_raw(2), 128);
        let a = keys.identify(raw, &[base, other]);
        assert_eq!(a.class, keys.identify(vk::DescriptorSet::from_raw(9), &[base, other]).class);
        for different in [
            (2, other.1, other.2, other.3),
            (1, vk::DescriptorType::UNIFORM_BUFFER, other.2, other.3),
            (1, other.1, vk::Buffer::from_raw(3), other.3),
            (1, other.1, other.2, 64),
        ] {
            assert_ne!(a.class, keys.identify(raw, &[base, different]).class);
        }
        assert_ne!(a.class, keys.identify(raw, &[base]).class);
    }

    #[test]
    fn switches_and_command_buffer_boundaries() {
        let a = (7, vk::Pipeline::from_raw(1), Set { raw: vk::DescriptorSet::from_raw(2), class: 0 });
        let b = (7, vk::Pipeline::from_raw(3), Set { raw: vk::DescriptorSet::from_raw(4), class: 0 });
        assert_eq!(plan(Some(a), b, false), Bind::Both);
        assert_eq!(plan(Some(a), b, true), Bind::Pipeline);
        for on in [false, true] {
            assert_eq!(plan(Some(b), b, on), Bind::None);
            assert_eq!(plan(None, b, on), Bind::Both);
            assert_eq!(plan(Some(a), (8, b.1, b.2), on), Bind::Both);
            assert_eq!(plan(Some(a), (7, b.1, Set { class: 1, ..b.2 }), on), Bind::Both);
        }
        assert_eq!(plan(Some(b), a, false), Bind::Both);
    }
}
