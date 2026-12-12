//! The NFRAME rows of lane S: counters per game queue, windows as differences of two snapshots.
//!
//! ```text
//! NFRAME SUBMIT queue=<q> batches= empty_batches= vk_submits= request_flushes= batches_per_flip= vk_submits_per_flip=
//! NFRAME LABEL queue=<q> label_writes= eop= timestamps= label_before_complete= label_value_backstep= data_at_once= data_deferred= copy_past_effect= history_full= latency_us_p50= latency_us_p95=
//! NFRAME COMPLETE queue=<q> read= submitted= complete_through= complete_writes= lag= refused=
//! NFRAME WAIT queue=<q> met_now= met_poll= wait_ms= wait_native_label= wait_never_signalled= wait_unknown_writer= wait_cycle= wait_value_passed= ring_full_timeout= gpu_stall= timeouts= wait_writer_refused= wait_writer_unknown= wait_word_unproven= wait_compare_unsatisfiable=
//! NFRAME CPU_READ_WAIT queue=<q> count=
//! NFRAME SUBMITS_PER_FRAME frames= vk_submits= submits_per_frame=
//! ```
//! Token order is append-only. Counts are window totals; `complete_through`, `complete_writes` and `refused` are
//! the values at the window's end (gauges).

pub const LAT_BUCKETS: usize = 24;

macro_rules! stats {
    ($($(#[$m:meta])* $f:ident),* $(,)?) => {
        /// What the spine counted for one queue (cumulative; a window is the difference of two).
        #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
        pub struct QStats {
            $($(#[$m])* pub $f: u64,)*
            /// Label-write latency, timeline pass seen to write done: bucket i counts latencies below 2^i microseconds.
            pub lat: [u64; LAT_BUCKETS],
        }
        impl QStats {
            pub fn since(&self, base: &QStats) -> QStats {
                let mut o = QStats::default();
                $(o.$f = self.$f.saturating_sub(base.$f);)*
                for i in 0..LAT_BUCKETS { o.lat[i] = self.lat[i].saturating_sub(base.lat[i]); }
                o
            }
            pub fn add(&mut self, other: &QStats) {
                $(self.$f += other.$f;)*
                for i in 0..LAT_BUCKETS { self.lat[i] += other.lat[i]; }
            }
        }
    };
}

stats! {
    /// Batches closed.
    batches,
    /// Of them: with no recorded commands.
    empty_batches,
    /// Graphics-family side batches of this queue (`side`): depth/stencil map work the queue's family cannot record, submitted between two of its batches.
    side_batches,
    /// Batches closed early to open a side batch (a split the side needed).
    side_splits,
    /// vkQueueSubmit2 calls (one per flush that held closed batches).
    vk_submits,
    /// Flushes a waiter on another queue asked for.
    request_flushes,
    label_writes,
    eop,
    timestamps,
    /// End-of-pipe writes whose queue timeline was below their batch value when written. Must be 0.
    label_before_complete,
    /// Label writes whose value was lower than the address's previous native value (INFO).
    label_value_backstep,
    /// Addresses not added to the write history (the table is full).
    history_full,
    /// WRITE_DATA words written at once (no effect pending ahead of them).
    data_at_once,
    /// WRITE_DATA words that joined a batch's effect list.
    data_deferred,
    /// COPY_DATA and DMA_DATA run at once while an effect of the queue was pending (INFO: the reader still runs them in step 1's way).
    copy_past_effect,
    /// Game submissions the reader finished reading.
    subs_read,
    /// Of them: all their batches submitted to the device.
    subs_submitted,
    met_now,
    met_poll,
    cpu_read_waits,
    wait_ns,
    t_native_label,
    t_never_signalled,
    t_unknown_writer,
    t_cycle,
    t_value_passed,
    t_ring_full,
    gpu_stall,
    /// Waits ended at once because a refused or skipped writer is newer than the word's newest native write.
    t_writer_refused,
    /// Waits ended at once because an unknown writer was raised after the word's newest native write.
    t_writer_unknown,
    /// Waits whose word met at the first read with a newer refused or unknown writer on the book.
    t_word_unproven,
    /// Waits whose compare no value can meet.
    t_compare,
}

impl QStats {
    /// All named wait timeouts (and ring-full ones).
    pub fn timeouts(&self) -> u64 {
        self.t_native_label
            + self.t_never_signalled
            + self.t_unknown_writer
            + self.t_cycle
            + self.t_value_passed
            + self.t_ring_full
            + self.t_writer_refused
            + self.t_writer_unknown
            + self.t_word_unproven
            + self.t_compare
    }

    /// The latency percentile (0..=100) as the bucket's upper bound in microseconds; 0 with no samples.
    pub fn latency_us(&self, pct: u64) -> u64 {
        let total: u64 = self.lat.iter().sum();
        if total == 0 {
            return 0;
        }
        let need = (total * pct).div_ceil(100).max(1);
        let mut run = 0;
        for (i, c) in self.lat.iter().enumerate() {
            run += c;
            if run >= need {
                return 1u64 << i;
            }
        }
        1u64 << (LAT_BUCKETS - 1)
    }
}

/// The bucket a latency of `us` microseconds is counted in.
pub fn lat_bucket(us: u64) -> usize {
    ((64 - us.leading_zeros()) as usize).min(LAT_BUCKETS - 1)
}

/// Values at a moment, not counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gauges {
    pub complete_through: u64,
    pub complete_writes: u64,
    /// Why complete_through is refused ("none" when it is not).
    pub refused: &'static str,
}

/// One queue as the spine reports it.
#[derive(Clone, Debug)]
pub struct QueueSnapshot {
    pub queue: String,
    pub stats: QStats,
    pub gauges: Gauges,
}

/// The rows of one window: `base` and `now` are snapshots taken at its two ends, `flips` the graphics queue's flips
/// over it. Graphics first, then by name.
pub fn render(base: &[QueueSnapshot], now: &[QueueSnapshot], flips: u64) -> Vec<String> {
    let mut qs: Vec<&QueueSnapshot> = now.iter().collect();
    qs.sort_by_key(|q| (q.queue != "gfx", q.queue.clone()));
    let mut out = Vec::new();
    let per = |n: u64| if flips == 0 { 0.0 } else { n as f64 / flips as f64 };
    let mut submits = 0;
    for q in qs {
        let b = base.iter().find(|b| b.queue == q.queue).map(|b| b.stats).unwrap_or_default();
        let s = q.stats.since(&b);
        let g = q.gauges;
        submits += s.vk_submits;
        out.push(format!(
            "NFRAME SUBMIT queue={} batches={} empty_batches={} vk_submits={} request_flushes={} batches_per_flip={:.2} vk_submits_per_flip={:.2} side_batches={} side_splits={}",
            q.queue, s.batches, s.empty_batches, s.vk_submits, s.request_flushes, per(s.batches), per(s.vk_submits), s.side_batches, s.side_splits
        ));
        out.push(format!(
            "NFRAME LABEL queue={} label_writes={} eop={} timestamps={} label_before_complete={} label_value_backstep={} data_at_once={} data_deferred={} copy_past_effect={} history_full={} latency_us_p50={} latency_us_p95={}",
            q.queue, s.label_writes, s.eop, s.timestamps, s.label_before_complete, s.label_value_backstep, s.data_at_once, s.data_deferred, s.copy_past_effect, s.history_full,
            s.latency_us(50), s.latency_us(95)
        ));
        out.push(format!(
            "NFRAME COMPLETE queue={} read={} submitted={} complete_through={} complete_writes={} lag={} refused={}",
            q.queue, s.subs_read, s.subs_submitted, g.complete_through, g.complete_writes, q.stats.subs_submitted.saturating_sub(g.complete_through), g.refused
        ));
        out.push(format!(
            "NFRAME WAIT queue={} met_now={} met_poll={} wait_ms={:.3} wait_native_label={} wait_never_signalled={} wait_unknown_writer={} wait_cycle={} wait_value_passed={} ring_full_timeout={} gpu_stall={} timeouts={} wait_writer_refused={} wait_writer_unknown={} wait_word_unproven={} wait_compare_unsatisfiable={}",
            q.queue, s.met_now, s.met_poll, s.wait_ns as f64 / 1e6, s.t_native_label, s.t_never_signalled, s.t_unknown_writer, s.t_cycle, s.t_value_passed, s.t_ring_full, s.gpu_stall,
            s.timeouts(), s.t_writer_refused, s.t_writer_unknown, s.t_word_unproven, s.t_compare
        ));
        out.push(format!("NFRAME CPU_READ_WAIT queue={} count={}", q.queue, s.cpu_read_waits));
    }
    out.push(format!("NFRAME SUBMITS_PER_FRAME frames={flips} vk_submits={submits} submits_per_frame={:.2}", per(submits)));
    out
}
