//! Graphics side batches of a game queue: work the queue's own Vulkan family cannot record, run on a graphics-family queue between two of the
//! queue's batches (device free; the device side is `device::VkBackend::side_submit`).
//!
//! Why. A game compute queue runs on the compute family on a device that has one. Vulkan, VUID-vkCmdCopyBufferToImage-commandBuffer-07739: a copy
//! from a buffer into an image whose `aspectMask` holds DEPTH or STENCIL needs a command pool whose family has GRAPHICS (without the maintenance10
//! feature). The PS5 has no such split: GPU memory is the game's, and a map change makes the new arena bytes visible to every queue at once. The PC
//! way is the same two-queue handoff every engine uses for a transfer only another family can do: record it in a command buffer of that family and
//! order it with semaphores, no ownership transfer (the engine's images are CONCURRENT over the families in use: `imagelife`).
//!
//! The second pass (piece fixlive8b) sends the other graphics-only work of a compute queue the same way (`Recorder::graphics_work`, one scope each,
//! `issue::seam::graphics_scoped`): a depth or stencil clear (VUID-vkCmdClearDepthStencilImage-commandBuffer-cmdpool: the pool "must support
//! VK_QUEUE_GRAPHICS_BIT operations": the HTILE clear, the stencil plane clear, the hole pattern clear, the depth stand-in clear: `image_depth_clear_queue`
//! and the stencil clear names), a copy of a multisample depth or stencil image (VUID-vkCmdCopyImage-commandBuffer-12449: the grown image copy, the plane
//! copy, and the plane render pass, VUID-vkCmdBeginRendering-commandBuffer-cmdpool: `image_msaa_copy_unserved`), and the depth restore's clears and draws
//! (VUID-vkCmdClearAttachments-commandBuffer-cmdpool, VUID-vkCmdBeginRendering-commandBuffer-cmdpool: `image_depth_restore_graphics_queue`). Each asks
//! `graphics_work_offered` (the old refusal where the device offers none) and opens the batch right before it records.
//!
//! Order (all edges point to earlier work, so the spine's deadlock rule holds):
//!
//! ```text
//!   slot batch v (work before, closed now)  --timeline slot >= v-->  side batch S (graphics family, signals the slot's side timeline u)
//!   S  --side timeline >= u-->  slot batch v+1 (the work after)
//! ```
//!
//! `side_split` closes the open batch (its value is `after`; its end puts the images it used back to their home layout), `side_cmd` takes a command
//! buffer of the side ring, the recorder records into it, and `queue_side` queues it: S waits `after`, every wait the open batch took while S was
//! recorded (a use of an image another queue left uncovered) and the sparse bind of the open batch; the open batch then waits S and counts as work
//! (`Batch::side_wait`) so it is closed and signalled even if nothing else is recorded in it: the staging S reads is released through its value.
//! `submit_closed` submits S once the batch it follows, its waits and its bind are submitted, and a batch that waits S once S is submitted.
//!
//! Cost. A queue that records no depth or stencil map work pays nothing (a `None` per batch). Per use: one early batch close (its end barrier
//! and signal), one command buffer begin and end on a graphics pool, one `vkQueueSubmit2` on the graphics family's second queue, and two GPU
//! semaphore waits. No CPU wait unless the side ring (`RING` pools per queue) is full: then up to `cfg.ring_full`, named `ring_full_timeout`.

use super::*;

impl Spine {
    /// Whether `slot` has graphics side batches (the device report; a replay or a backend with none: false).
    pub fn side_offered(&self, slot: usize) -> bool {
        self.backend.side_offered(slot)
    }

    /// Closes the open batch of `slot` if it holds work (its end returns the images to their home layout) and returns the value the side batch
    /// follows: that batch's value, or the queue's newest value when the open batch holds none (0: nothing to wait).
    pub fn side_split(&self, slot: usize) -> Result<u64, Stop> {
        let mut q = self.q(slot);
        self.check(&q)?;
        if q.open.has_work() {
            let v = self.close_open(slot, &mut q);
            q.stats.side_splits += 1;
            Ok(v)
        } else {
            Ok(q.last_value)
        }
    }

    /// A command buffer of the side ring, begun, and its pool. With the ring full it submits what is closed and waits for a pool whose last side
    /// batch has completed, then refuses `ring_full_timeout` after `cfg.ring_full`.
    pub fn side_cmd(&self, slot: usize) -> Result<(CmdId, usize), Stop> {
        let start = Instant::now();
        let mut flushed = false;
        loop {
            let mut q = self.q(slot);
            self.check(&q)?;
            let fail_recording = |e, what| {
                self.fail_stop(
                    e,
                    what,
                    format_args!(
                        " slot={slot} timeline=side prior_accepted={} game_prior_accepted={} game_prior_done={}",
                        q.side_submitted, q.submitted, q.done,
                    ),
                )
            };
            let done = self.backend.side_value(slot).map_err(|e| fail_recording(e, "vkGetSemaphoreCounterValue (side)"))?;
            if let Some(p) = (0..RING).find(|&p| !q.side_ring[p].held && q.side_ring[p].last_value <= done) {
                if q.side_ring[p].used {
                    self.backend.side_reset_pool(slot, p).map_err(|e| fail_recording(e, "vkResetCommandPool (side)"))?;
                }
                let c = self.backend.side_begin_cmd(slot, p).map_err(|e| fail_recording(e, "begin side command buffer backend"))?;
                q.side_ring[p] = RingSlot { used: true, held: true, last_value: 0 };
                return Ok((c, p));
            }
            if !flushed {
                // Queued side batches hold pools until they are submitted and done: submit what is ready first.
                self.submit_closed(slot, &mut q)?;
                flushed = true;
                drop(q);
                self.retry_closed();
                continue;
            }
            if start.elapsed() >= self.cfg.ring_full {
                q.stats.t_ring_full += 1;
                return Err(Stop(name::RING_FULL_TIMEOUT));
            }
            drop(q);
            self.wait_wake(SITE_RING_FULL, super::super::flipstats::SITE_RING_FULL, Duration::from_millis(1));
        }
    }

    /// Queues the recorded side batch: it follows batch `after` of the slot, waits the open batch's waits and bind, and the open batch from now on
    /// waits it. Returns its value on the slot's side timeline. Submits what is ready.
    pub fn queue_side(&self, slot: usize, cmd: CmdId, pool: usize, after: u64) -> Result<u64, Stop> {
        let mut q = self.q(slot);
        self.check(&q)?;
        let receipt = self.reserve_copy_dependency();
        q.side_last += 1;
        let value = q.side_last;
        let side = Side { cmd, pool, value, after, waits: q.open.waits, bind_wait: q.open.bind_wait };
        q.side_ring[pool].held = false;
        q.side_ring[pool].last_value = value;
        q.sides.push_back(side);
        q.open.side_wait = Some(value);
        if let Some(receipt) = receipt {
            receipt.finish(super::DepEvent::QueueSide { slot, side });
        }
        self.submit_closed(slot, &mut q)?;
        drop(q);
        self.retry_closed();
        Ok(value)
    }

    /// The front side batches that are ready, each in its own device call. Returns whether it submitted any.
    pub(super) fn submit_sides(&self, slot: usize, q: &mut Q) -> Result<bool, Stop> {
        let mut progress = false;
        while let Some(side) = q.sides.front().copied() {
            if side.bind_wait.is_some_and(|need| self.bind_submitted_a.load(Ordering::SeqCst) < need) {
                self.seal_binds()?;
            }
            let ready = |s: &Side, submitted: u64| {
                s.after <= submitted
                    && q.publication.as_ref().is_none_or(|p| s.value <= p.side_after || p.ready(self))
                    && s.bind_wait.is_none_or(|v| self.bind_submitted_a.load(Ordering::SeqCst) >= v)
                    && s.waits.iter().enumerate().all(|(w, &v)| v == 0 || self.submitted_a[w].load(Ordering::SeqCst) >= v)
            };
            if !ready(&side, q.submitted) {
                // Mark, then look again (the rule of `submit_batches`).
                self.blocked.fetch_or(1 << slot, Ordering::SeqCst);
                if !ready(&side, q.submitted) {
                    return Ok(progress);
                }
            }
            if let Err(e) = self.backend.side_submit(slot, &side) {
                let s = self.fail_stop(
                    e,
                    "side submit backend",
                    format_args!(
                        " slot={slot} timeline=side first_attempted={v} last_attempted={v} prior_accepted={} game_prior_accepted={} game_prior_done={}",
                        q.side_submitted, q.submitted, q.done, v = side.value,
                    ),
                );
                q.dead = Some(s.0);
                return Err(s);
            }
            q.side_submitted = side.value;
            q.sides.pop_front();
            q.stats.side_batches += 1;
            progress = true;
        }
        if q.closed.is_empty() {
            self.blocked.fetch_and(!(1 << slot), Ordering::SeqCst);
        }
        Ok(progress)
    }
}
