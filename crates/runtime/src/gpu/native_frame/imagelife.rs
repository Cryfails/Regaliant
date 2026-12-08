//! Images across queues (L3 of the live plan). The live engine records each game queue into its own command buffers, and the order in
//! which two queues record is not the order in which the device runs them. A layout kept per queue is then wrong whenever two queues
//! touch one image: the second queue would take the image for new (`UNDEFINED`, its contents dropped) or in the layout the first queue
//! left it in at record time, not at run time. The rule here is the one a PC engine uses for an image shared by queues of one family
//! (Vulkan: `VK_SHARING_MODE_EXCLUSIVE` is enough inside one queue family, no ownership transfer):
//!
//! * Every image has a HOME layout (`HOME`, `GENERAL`: the one layout every use of an image can name). Outside a batch's own commands an
//!   image is in it: a batch's first use of an image starts from HOME, and every batch returns the images it used to HOME before it closes
//!   (`close_batch`, called by the spine for the batch's command buffer), in ONE `vkCmdPipelineBarrier2` per batch.
//! * An image is new only at its first use anywhere (`born`): a second queue's first use is not a use of a new image.
//! * A queue's first use of an image that another queue used last waits for that queue's batch (a GPU-side timeline wait recorded in the
//!   batch's submit, `Spine::gpu_wait`): the same-queue order of the two batches is the device's order, so HOME is true when the wait
//!   passes, and the semaphore wait is the memory dependency that makes the writes visible.
//! * A retired image (`retire`: its range decommitted or a different description made at its base) is forgotten here and names the
//!   batch value of every queue's last use of it: it, and its bindless slot, are freed once every queue has passed those values.
//!
//! Cost per image use: one lock of this table (a leaf lock: nothing in it calls the spine or the device while held, except the one
//! barrier call of `close_batch` after the lock is dropped) and two hash operations; per batch: one barrier call for all the images the
//! batch left in another layout. A queue's repeated use of an image inside one batch costs no device work beyond `image_step`'s own.

use super::issue::barrier::{ImgState, ImgStep, image_step};
use super::issue::seam::Use;
use super::live::CmdOps;
use super::submit::MAX_QUEUES;
use ash::vk;
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// The layout an image rests in between batches.
pub const HOME: vk::ImageLayout = vk::ImageLayout::GENERAL;

struct Held {
    state: ImgState,
    aspect: vk::ImageAspectFlags,
}

#[derive(Default)]
struct State {
    /// Images some queue has used: their contents are defined and, between batches, in `HOME`.
    born: HashSet<vk::Image>,
    /// The batch value of each queue's newest use of the image (0: none).
    last: HashMap<vk::Image, [u64; MAX_QUEUES]>,
    /// Per queue: the images its open batch has used, with their state in that batch.
    held: Vec<HashMap<vk::Image, Held>>,
    ops: Vec<Option<Arc<dyn CmdOps>>>,
}

pub struct ImageLife {
    st: Mutex<State>,
}

impl Default for ImageLife {
    fn default() -> ImageLife {
        ImageLife::new()
    }
}

impl ImageLife {
    pub fn new() -> ImageLife {
        let st = State { held: (0..MAX_QUEUES).map(|_| HashMap::new()).collect(), ops: (0..MAX_QUEUES).map(|_| None).collect(), ..State::default() };
        ImageLife { st: Mutex::new(st) }
    }

    /// The device calls queue `slot`'s batches are recorded with (the home return at a batch's end uses them).
    pub fn attach(&self, slot: usize, ops: Arc<dyn CmdOps>) {
        if let Some(o) = self.st.lock().ops.get_mut(slot) {
            *o = Some(ops);
        }
    }

    /// The (queue, batch value) of every OTHER queue's newest use of `image`: what a use by `slot` has to wait for.
    pub fn others_last(&self, slot: usize, image: vk::Image) -> Vec<(usize, u64)> {
        let st = self.st.lock();
        match st.last.get(&image) {
            Some(l) => l.iter().enumerate().filter(|&(s, &v)| s != slot && v != 0).map(|(s, &v)| (s, v)).collect(),
            None => Vec::new(),
        }
    }

    /// Queue `slot`'s open batch (it signals `value` when it closes) uses `image` as `u`: the barrier the use needs before it, if any.
    pub fn enter(&self, slot: usize, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use, value: u64) -> Option<ImgStep> {
        let mut st = self.st.lock();
        let prior = match st.held[slot].get(&image) {
            Some(h) => Some(h.state),
            None if st.born.contains(&image) => Some(ImgState { layout: HOME, last: None }),
            None => None,
        };
        let (step, after) = image_step(prior, u, aspect);
        st.held[slot].insert(image, Held { state: after, aspect });
        st.born.insert(image);
        st.last.entry(image).or_insert([0; MAX_QUEUES])[slot] = value;
        step
    }

    /// Queue `slot`'s batch is closing with command buffer `cb`: every image it left in another layout goes home, in one barrier call.
    /// Returns how many images went.
    pub fn close_batch(&self, slot: usize, cb: vk::CommandBuffer) -> usize {
        let (mut list, ops) = {
            let mut st = self.st.lock();
            let held = std::mem::take(&mut st.held[slot]);
            let list: Vec<(vk::Image, vk::ImageAspectFlags, ImgStep)> = held
                .into_iter()
                .filter(|(_, h)| h.state.layout != HOME)
                .map(|(image, h)| (image, h.aspect, ImgStep { old: h.state.layout, new: HOME, after_write: true }))
                .collect();
            (list, st.ops[slot].clone())
        };
        if list.is_empty() {
            return 0;
        }
        list.sort_by_key(|(image, ..)| ash::vk::Handle::as_raw(*image));
        if let Some(ops) = ops {
            ops.images_home(cb, &list);
        }
        list.len()
    }

    /// `image` is retired (its range decommitted, or a different description made at its base): forgotten here, so a new image of the
    /// same handle is new. Returns the batch value of each queue's last use of it: free it once `all_passed`.
    pub fn retire(&self, image: vk::Image) -> [u64; MAX_QUEUES] {
        let mut st = self.st.lock();
        st.born.remove(&image);
        st.last.remove(&image).unwrap_or([0; MAX_QUEUES])
    }

    /// The batch value of each queue's newest use of `image` without forgetting it (all zero: no queue used it).
    pub fn last_of(&self, image: vk::Image) -> [u64; MAX_QUEUES] {
        self.st.lock().last.get(&image).copied().unwrap_or([0; MAX_QUEUES])
    }

    /// Every queue's done value has reached the last use of a retired image.
    pub fn all_passed(last: &[u64; MAX_QUEUES], done: &dyn Fn(usize) -> u64) -> bool {
        last.iter().enumerate().all(|(s, &v)| v == 0 || done(s) >= v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    struct Log(Mutex<Vec<(u64, usize)>>);

    impl CmdOps for Log {
        fn barrier_all(&self, _cb: vk::CommandBuffer) {}
        fn barrier_cp(&self, _cb: vk::CommandBuffer) {}
        fn image_barrier(&self, _cb: vk::CommandBuffer, _i: vk::Image, _a: vk::ImageAspectFlags, _s: ImgStep) {}
        fn images_home(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
            assert!(images.iter().all(|(_, _, s)| s.new == HOME && s.old != HOME));
            self.0.lock().push((cb.as_raw(), images.len()));
        }
        fn update_buffer(&self, _cb: vk::CommandBuffer, _b: vk::Buffer, _o: u64, _d: &[u8]) {}
        fn copy_buffer(&self, _cb: vk::CommandBuffer, _s: vk::Buffer, _d: vk::Buffer, _so: u64, _do: u64, _n: u64) {}
        fn fill_buffer(&self, _cb: vk::CommandBuffer, _b: vk::Buffer, _o: u64, _s: u64, _v: u32) {}
    }

    const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;

    fn img(n: u64) -> vk::Image {
        vk::Image::from_raw(n)
    }

    #[test]
    fn a_first_use_anywhere_is_new_and_a_second_queues_first_use_is_not() {
        let life = ImageLife::new();
        let a = img(1);
        // Queue 0 makes the image: from UNDEFINED.
        let s = life.enter(0, a, COLOR, Use::Write, 1).unwrap();
        assert_eq!((s.old, s.new), (vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL));
        // Queue 1's first use: the image has contents; it starts from the home layout, never UNDEFINED.
        let s = life.enter(1, a, COLOR, Use::Read, 1).unwrap();
        assert_eq!((s.old, s.new), (HOME, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL));
    }

    #[test]
    fn a_batch_returns_what_it_moved_to_home_in_one_call_and_the_next_batch_starts_from_home() {
        let life = ImageLife::new();
        let log = Arc::new(Log(Mutex::new(Vec::new())));
        life.attach(0, log.clone());
        let (a, b, c) = (img(1), img(2), img(3));
        life.enter(0, a, COLOR, Use::Color, 1);
        life.enter(0, b, COLOR, Use::Read, 1);
        life.enter(0, c, COLOR, Use::Write, 1); // GENERAL is home already
        // A second use inside the batch is the recorder's own step (the batch holds the state).
        assert!(life.enter(0, b, COLOR, Use::Read, 1).is_none());
        assert_eq!(life.close_batch(0, vk::CommandBuffer::from_raw(77)), 2, "a and b left home, c did not");
        assert_eq!(log.0.lock().as_slice(), &[(77, 2)], "one call for the batch");
        // The next batch of the queue starts from home: a read of b needs the change again, a use of c none.
        let s = life.enter(0, b, COLOR, Use::Read, 2).unwrap();
        assert_eq!(s.old, HOME);
        assert!(life.enter(0, c, COLOR, Use::Write, 2).is_none());
        // A batch that moved nothing home calls nothing.
        assert_eq!(life.close_batch(1, vk::CommandBuffer::from_raw(78)), 0);
        assert_eq!(log.0.lock().len(), 1);
    }

    #[test]
    fn another_queues_last_use_is_what_a_use_waits_for() {
        let life = ImageLife::new();
        let a = img(5);
        assert!(life.others_last(1, a).is_empty(), "an image no queue used");
        life.enter(0, a, COLOR, Use::Write, 4);
        assert_eq!(life.others_last(1, a), vec![(0, 4)]);
        assert!(life.others_last(0, a).is_empty(), "a queue never waits for itself");
        life.enter(1, a, COLOR, Use::Read, 9);
        assert_eq!(life.others_last(0, a), vec![(1, 9)]);
        assert_eq!(life.others_last(1, a), vec![(0, 4)]);
    }

    #[test]
    fn a_retired_image_names_every_queues_last_use_and_is_new_again() {
        let life = ImageLife::new();
        let a = img(6);
        life.enter(0, a, COLOR, Use::Write, 3);
        life.enter(2, a, COLOR, Use::Read, 8);
        let last = life.retire(a);
        assert_eq!((last[0], last[1], last[2]), (3, 0, 8));
        assert!(!ImageLife::all_passed(&last, &|s| [3, 0, 7][s]), "queue 2 has not reached 8");
        assert!(ImageLife::all_passed(&last, &|s| [3, 0, 8][s]));
        // A new image of the same handle starts from UNDEFINED, and nothing waits for the old one.
        assert!(life.others_last(1, a).is_empty());
        life.close_batch(0, vk::CommandBuffer::from_raw(1));
        life.close_batch(2, vk::CommandBuffer::from_raw(1));
        let s = life.enter(1, a, COLOR, Use::Write, 1).unwrap();
        assert_eq!(s.old, vk::ImageLayout::UNDEFINED);
    }
}
