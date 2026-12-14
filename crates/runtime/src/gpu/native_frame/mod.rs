//! Stage 2, step 1: the native reader owns the frame (no GPU work).
//!
//! A copy of the old command processor's decode core (`gpu/cp.rs`), stripped of everything that
//! executes on the old executor or plans parallel runs (the planner, scout, held runs, past-wait
//! stretches and core2 are not carried: owner decision Q2, 2026-12-05). One reader walks each game
//! queue's command buffers (the graphics queue and the compute queues): packets, indirect-buffer
//! chains, the register file, and the CPU-side effects the game depends on (labels, WRITE_DATA,
//! RELEASE_MEM and its end-of-pipe interrupt, WAIT_REG_MEM against guest memory, copies, fills,
//! flips). Draws and dispatches are decoded and counted, not run.
//!
//! Selector: `DS_NATIVE_FRAME=1` makes `gpu::queue` start `worker` in place of the old
//! command processor's worker. Unset, nothing here runs.
//!
//! Refusals (owner decision Q5): an item the reader cannot prove is skipped and counted by name,
//! and the frame goes on. The reader stops by name only when the command stream itself cannot be
//! read (a header with no known length, a packet or indirect buffer outside readable memory, a
//! broken indirect-buffer chain).
//!
//! Rows (the NFRAME rows, once per armed NPASS window, token order append-only, lane T scores
//! them): see `render_rows`.

pub mod boot;
pub(crate) mod detile;
pub(crate) mod dccextent;
pub(crate) mod psfillproof;
pub mod bindless;
pub mod readinplace;
pub mod census;
#[cfg(test)]
mod cmdscan;
#[cfg(test)]
mod fold_scan;
pub mod draw;
pub(crate) mod drawlayer;
mod pm4_min;
pub mod fmtbuf;
pub mod hull;
pub mod vtxin;
pub mod drawstate;
pub mod pastate;
#[cfg(test)]
mod pastate_tests;
mod viewport_clamp;
pub mod dump;
mod prtpics;
#[cfg(test)]
pub(crate) use prtpics::fiximgc_descriptor_witnesses;
pub mod gimgcmp;
pub mod compute;
pub mod effects;
pub mod file_host;
pub mod copyfresh;
pub mod streamnote;
pub mod copyproof;
pub mod fillproof;
pub mod fillproof_image;
pub(crate) mod fixcompc;
mod guest;
mod bordertable;
mod ranges;
pub mod ptrext;
pub mod hostlife;
pub mod faultnames;
pub mod imagelife;
pub mod flipstats;
pub mod gamestamp;
pub mod gputime;
pub mod lockstat;
pub mod images;
pub mod gpudetile;
pub mod gpuword;
pub mod issue;
pub mod live;
pub mod live_draw;
pub mod live_ring;
pub mod lodfeed;
pub(crate) mod livepresent;
pub(crate) mod lr;
pub(crate) mod importrule;
pub mod memstat;
pub mod metaclear;
pub mod metapattern;
pub mod mipproof;
pub mod coverproof;
pub mod storeproof;
pub(crate) mod offscreen;
pub mod reader;
pub mod regs;
mod rejection_keys;
pub mod resolve;
pub(crate) mod resource;
// Stage 1b. Keep a single owner for module registration. The two path
// modules leave the startup and observer parents free for N and P.
pub(crate) mod runtime_host;
pub(crate) mod cpu_writes;
#[path = "../native_pass/diagnostic_host.rs"]
pub(crate) mod diagnostic_host;
#[path = "../native_shader.rs"]
pub(crate) mod native_shader;
pub(crate) mod native_device;
pub(crate) mod native_pipeline;
pub(crate) mod resource_bindings;
pub(crate) mod output_settings;
pub(crate) mod scheduling;
#[cfg(test)]
pub(crate) mod native_boundary_tests;
#[cfg(test)]
pub(crate) mod native_alternative_tests;
#[cfg(test)]
pub(crate) mod native_capability_tests;
#[cfg(test)]
pub(crate) mod native_cost_tests;
pub mod ring;
pub(crate) mod saved_mem;
pub mod replay_cli;
pub(crate) mod present;
pub mod save;
pub mod forms;
mod rectgs;
pub mod forms_copy;
pub mod stagedecode;
mod probe_seal;
pub mod savedstore;
mod receipt_selection;
pub mod setpool;
pub mod sgprring;
pub mod savefmt;
pub mod storecap;
pub mod submit;
pub mod wordbook;
pub mod targets;
pub mod msaa;
pub(crate) mod shading_rate;
pub mod targetstate;
pub mod trace;
pub(crate) mod worker;
pub mod wwprobe;
#[cfg(feature = "live5-timing")]
pub mod live5time;

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

pub use effects::{FlipInfo, Host, LabelBook, LiveHost, SparseHost};
pub use reader::{Flow, Reader};

// ---------------------------------------------------------------------------------------------
// Selector
// ---------------------------------------------------------------------------------------------

/// `DS_NATIVE_FRAME=1`: the native reader replaces the old command processor (read once). A player install's unset value
/// follows `hostlife::native_wanted` (native by default once the owner's cutover word is given; `DS_NATIVE_FRAME=0` the old core).
pub fn selected() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let setting = std::env::var("DS_NATIVE_FRAME").ok();
        let explicit = setting.is_some();
        let default = boot::noted_default_native(explicit);
        let on = hostlife::native_wanted(setting.as_deref(), default);
        if on {
            crate::info!("native_frame: the native reader replaces the old command processor (DS_NATIVE_FRAME or a player install's default)");
        }
        on
    })
}

/// What an unset `DS_NATIVE_FRAME` means (`hostlife::default_native`). `player_install` is asked only when the variable is not
/// set (`explicit` false). An explicit value decides alone.
pub fn unset_default_by(explicit: bool, player_install: impl FnOnce() -> bool) -> bool {
    !explicit && hostlife::default_native(player_install())
}

/// The selector's rule: only the value `1` selects the native reader.
pub fn enabled_by(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Whether the Vulkan device is made with the shader-object features for the live native frame: the native reader is
/// selected (`DS_NATIVE_FRAME=1`) and live consumers are asked for (`DS_NATIVE_STORE` set to a non-empty value, as
/// `live::install` reads it). Nothing else decides it: not the old native_pass level, not its hooks. Pure on its inputs.
pub fn live_device_wanted_by(frame: Option<&str>, store: Option<&str>) -> bool {
    enabled_by(frame) && live::store_path_from(store).is_some()
}

/// `live_device_wanted_by` on the process environment: asked by `vk::init` before the device is made (the window's
/// startup calls it ahead of `exec::enabled`, so `live::before_device` there comes too late).
pub fn live_device_wanted() -> bool {
    selected() && live::store_path_from(std::env::var("DS_NATIVE_STORE").ok().as_deref()).is_some()
}

/// The one boot line of the live native frame (the first queue worker's install result decides it): whether the
/// shader-object device is up, whether the live consumers are installed and the store loaded, or the named reason not.
/// `took` is that worker's install time (the store load is in it; the other queues wait on the same load).
fn boot_line(result: &Result<bool, String>, took: std::time::Duration) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let device = if crate::gpu::vk::try_ctx().is_some_and(|c| c.direct.is_some()) { "shader_object" } else { "none" };
        let ms = took.as_millis();
        match result {
            Ok(true) => crate::info!("NFRAME LIVE boot: device={device} consumers=installed store=loaded install_ms={ms}"),
            Ok(false) => {
                let why = if live::store_path_from(std::env::var("DS_NATIVE_STORE").ok().as_deref()).is_none() { "DS_NATIVE_STORE is not set" } else { "the reader has no spine slot or compute book" };
                crate::info!("NFRAME LIVE boot: device={device} consumers=not installed store=not loaded reason={why}");
            }
            Err(e) => crate::info!("NFRAME LIVE boot: device={device} consumers=not installed store=not loaded reason={e} install_ms={ms}"),
        }
    });
}

// ---------------------------------------------------------------------------------------------
// Present hook (lane P)
// ---------------------------------------------------------------------------------------------

/// What lane P implements (its `present::FlipSink` has this exact shape; at the merge P's `present.rs`
/// copy of the trait is deleted and this one stays). Called by the reader, on the queue's thread, at each
/// flip the video-out port accepted: `ordinal` counts flips (`gpu::FRAMES` after this flip: 1 for the
/// first), `address`, `width` and `height` are the display buffer the flip names, `format` its video-out
/// pixel format code. It must return at once (the reader never waits for the display).
pub trait FlipSink: Send + Sync {
    fn flip(&self, ordinal: u64, address: u64, width: u32, height: u32, format: u32);
    /// `flip`, with the native present image the live engine copied the display buffer into (L4: `livepresent`); None: no picture was
    /// made for this flip. A sink that does not show native images ignores the ticket.
    fn flip_with(&self, ordinal: u64, address: u64, width: u32, height: u32, format: u32, _ticket: Option<livepresent::Ticket>) {
        self.flip(ordinal, address, width, height, format);
    }
}

struct NoSink;
impl FlipSink for NoSink {
    fn flip(&self, _ordinal: u64, _address: u64, _width: u32, _height: u32, _format: u32) {}
}

static SINK: parking_lot::RwLock<Option<Arc<dyn FlipSink>>> = parking_lot::RwLock::new(None);

/// Registers the consumer of flips (lane P); replaces any earlier one.
pub fn set_flip_sink(sink: Arc<dyn FlipSink>) {
    *SINK.write() = Some(sink);
}

/// Back to the no-op sink.
pub fn clear_flip_sink() {
    *SINK.write() = None;
}

pub(crate) fn current_sink() -> Arc<dyn FlipSink> {
    SINK.read().clone().unwrap_or_else(|| Arc::new(NoSink))
}

/// Flips handed to the sink since the boot began (every `FlipSink::flip` call).
static FLIPS_SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts one flip handed to the sink; the reader calls it just before the sink's `flip`.
pub(crate) fn note_flip_call() {
    FLIPS_SEEN.fetch_add(1, Ordering::Relaxed);
}

/// Cumulative present totals from the boot's start: (presented, dropped). Only the present worker knows them (the sink
/// returns at once, so the reader cannot tell a presented flip from a dropped one).
pub type PresentTotals = Arc<dyn Fn() -> (u64, u64) + Send + Sync>;

static PRESENT_TOTALS: parking_lot::RwLock<Option<PresentTotals>> = parking_lot::RwLock::new(None);

/// Lane P's worker registers its cumulative (presented, dropped) here when it starts. Until it does, the status rows
/// print no `NFRAME PRESENT` row (a missing row is a gap, never a made-up number).
pub fn set_present_totals(f: PresentTotals) {
    *PRESENT_TOTALS.write() = Some(f);
}

/// Keeps lane P's worker alive for the process (the worker's drop ends its thread).
static PRESENT_WORKER: parking_lot::Mutex<Option<worker::Worker>> = parking_lot::Mutex::new(None);

/// The selector path's present start, called once when the first native reader starts. `worker::start` returns the
/// present worker with its flip sink; the worker is kept in `PRESENT_WORKER` for the process, the sink goes to the
/// reader's hook and the worker's cumulative (presented, dropped) to the status rows. When the worker refuses (no
/// Vulkan, no presentation window, no thread) it has said why by name and flips go to the no-op sink; the status rows
/// then print `NFRAME NOTE present_totals=unwired`.
fn start_present() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if let Some((worker, sink)) = worker::start() {
            set_present_totals(present::totals());
            *PRESENT_WORKER.lock() = Some(worker);
            set_flip_sink(sink);
        }
    });
}

pub(crate) fn install_game_services() -> Result<(), &'static str> {
    runtime_host::services::install(runtime_host::services::GameServices {
        select: |_| {
            let device = native_device::RuntimeDevice::select(output_settings::Output::instance_extensions)?;
            let (instance, adapter) = device.selected_adapter().ok_or("native_device_unavailable")?;
            let output = output_settings::Output::probe(instance, adapter);
            Ok((Box::new(device), Box::new(output)))
        },
        open_store: live::open_game_store,
        join_service_workers: || {
            clear_flip_sink();
            let presenter = PRESENT_WORKER.lock().take();
            drop(presenter);
            submit::join_completion()
        },
    })
}

// ---------------------------------------------------------------------------------------------
// Counts and refusals
// ---------------------------------------------------------------------------------------------

macro_rules! counts {
    ($($(#[$m:meta])* $f:ident),* $(,)?) => {
        /// What one reader counted (cumulative; a window is the difference of two).
        #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
        pub struct Counts { $($(#[$m])* pub $f: u64),* }
        impl Counts {
            pub fn since(&self, base: &Counts) -> Counts { Counts { $($f: self.$f.saturating_sub(base.$f)),* } }
            pub fn add(&mut self, other: &Counts) { $(self.$f += other.$f;)* }
        }
    };
}

counts! {
    /// Type-3 packets walked (indirect-buffer packets and private packets included).
    packets,
    /// Draw packets of every form (the by-form counts below add up to it).
    draws,
    dispatches,
    /// Of the draws: the indirect forms (DRAW_INDIRECT, DRAW_INDEX_INDIRECT and their multi forms).
    indirect_draws,
    indirect_dispatches,
    /// COPY_DATA packets and the copying DMA_DATA packets.
    copies,
    /// DMA_DATA packets that fill memory with their immediate dword.
    fills,
    /// Label writes: RELEASE_MEM data writes (1 and 2) and WRITE_DATA writes of one or two dwords.
    labels,
    /// WAIT_REG_MEM and WAIT_REG_MEM64 packets.
    waits,
    flips,
    /// Title submissions this reader took.
    submits,
    // Appended tokens (the row's order is append-only).
    busy_ns,
    wait_ns,
    draw_index_2,
    draw_index_auto,
    draw_index_offset_2,
    draw_multi_auto,
    draw_indirect,
    draw_index_indirect,
    draw_indirect_multi,
    draw_index_indirect_multi,
    draw_multi_instanced,
    release_mem,
    eop_interrupts,
    timestamps,
    write_data,
    copy_data,
    dma_data,
    events,
    display_waits,
    /// Counted labels (not refusals) of the game's GPU clock stamps, all four forms (RELEASE_MEM data_sel 3 and 4, COPY_DATA src_sel 9 and 10): one 100 MHz
    /// device counter in the game's 10 ns ticks (`gamestamp`). A stamp the device cannot measure is also named by its `gpu_stamp_*` refusal.
    gpu_clock_refclk_100mhz,
    /// Of those: RELEASE_MEM data_sel 4 (PAL `send_system_clock_counter`), written as the device stamp of data_sel 3.
    release_mem_system_clock_as_device_stamp,
    /// Of those: COPY_DATA src_sel 10 (PAL `system_clock_count`), written as the device stamp of src_sel 9.
    copy_data_system_clock_as_device_stamp,
}

/// The detail of a refusal name that has none.
pub const NO_DETAIL: u32 = u32::MAX;

/// Refusals by name (and a detail: the opcode or selector the name refers to), with counts.
#[derive(Clone, Default, Debug)]
pub struct Skips {
    map: HashMap<(&'static str, u32), u64>,
    /// Census notes (`note_once`): a value the game sent that no rule refuses and nothing reads, on record once per distinct (name, value).
    /// Not refusals: they are in no count, no `is_empty`, no `NFRAME WINDOW skips=` total.
    notes: Vec<(&'static str, u32)>,
}

impl Skips {
    pub fn note(&mut self, name: &'static str) {
        self.note_detail(name, NO_DETAIL);
    }

    pub fn note_detail(&mut self, name: &'static str, detail: u32) {
        let count = self.map.entry((name, detail)).or_insert(0);
        if *count == 0 {
            rejection_keys::observe("reader", name, detail);
        }
        *count += 1;
    }

    /// A census note, once per distinct (name, detail); true when it is new. One scan of a list that holds a few entries.
    pub fn note_once(&mut self, name: &'static str, detail: u32) -> bool {
        if self.notes.contains(&(name, detail)) {
            return false;
        }
        self.notes.push((name, detail));
        true
    }

    /// The census notes first made since `base`, rendered `name:detail`, into `out`.
    pub fn notes_since_into(&self, base: &Skips, out: &mut std::collections::BTreeSet<String>) {
        for (n, d) in self.notes.iter().filter(|k| !base.notes.contains(k)) {
            out.insert(format!("{n}:{d}"));
        }
    }

    /// The census notes of `name`, as details.
    pub fn notes_of(&self, name: &str) -> Vec<u32> {
        self.notes.iter().filter(|(n, _)| *n == name).map(|(_, d)| *d).collect()
    }

    /// `n` refusals of `name` at once (the live consumers' holes, counted by name between two submissions).
    pub fn note_count(&mut self, name: &'static str, n: u64) {
        if n > 0 {
            let count = self.map.entry((name, NO_DETAIL)).or_insert(0);
            if *count == 0 {
                rejection_keys::observe("aggregate", name, NO_DETAIL);
            }
            *count += n;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// The count of one name (any detail).
    pub fn count(&self, name: &str) -> u64 {
        self.map.iter().filter(|((n, _), _)| *n == name).map(|(_, c)| *c).sum()
    }

    /// Unknown opcodes and unknown private operations (length known from the header) refused: the window row's `unknown_ops`.
    pub fn unknown_ops(&self) -> u64 {
        self.count(name::UNKNOWN_OP_PREFIX) + self.count(name::UNKNOWN_PRIVATE_PREFIX)
    }

    pub fn since(&self, base: &Skips) -> Skips {
        let mut out = Skips::default();
        out.notes = self.notes.iter().filter(|k| !base.notes.contains(k)).copied().collect();
        for (k, c) in &self.map {
            let d = c.saturating_sub(base.map.get(k).copied().unwrap_or(0));
            if d > 0 {
                out.map.insert(*k, d);
            }
        }
        out
    }

    pub fn add_into(&self, out: &mut BTreeMap<String, u64>) {
        for ((n, d), c) in &self.map {
            *out.entry(render_name(n, *d)).or_insert(0) += *c;
        }
    }
}

fn render_name(n: &str, detail: u32) -> String {
    match detail {
        NO_DETAIL => n.to_string(),
        d if n == name::UNKNOWN_OP_PREFIX => format!("{n}{d:#04x}"),
        d if n == name::OCCLUSION_EVENT_UNMODELLED
            || n == name::OCCLUSION_EVENT_NO_ADDRESS
            || n == name::EVENT_WRITE_ADDRESS_RESERVED_BITS
            || n == name::EVENT_ADDRESS_HIGH_BITS
            || n == name::STREAMOUT_STAT_EVENT_UNMODELLED
            || n == name::CP_ENGINE_SEL_UNDEFINED
            || n == name::PACKET_PAST_RANGE_END
            || n == name::PACKET_PAYLOAD_SHORT
            || n == name::PREDICATED_PACKET_UNMODELLED => format!("{n}:{d:#04x}"),
        d if n == name::PREDICATION_FIELD_UNMODELLED
            || n == name::EVENT_INDEX_UNMODELLED
            || n == name::CLEAR_STATE_CMD_UNKNOWN
            || n == name::INDIRECT_BUFFER_FIELD_UNMODELLED
            || n == name::RELEASE_MEM_INT_SEL_UNMODELLED
            || n == name::RELEASE_MEM_DST_SEL_UNMODELLED
            || n == name::RELEASE_MEM_EVENT_INDEX_UNMODELLED
            || n == name::REG_INDEX_UNMODELLED
            || n == name::PRIVATE_FIELD_UNMODELLED
            || n == name::LOAD_PACKET_LAYOUT_UNMODELLED
            || n == name::LOAD_PACKET_INDEX_UNMODELLED
            || n == name::DRAW_MULTI_INSTANCED_LAYOUT
            || n == name::REG_BEYOND_FILE => format!("{n}:{d}"),
        d => format!("{n}{d}"),
    }
}

/// Refusal and stop names. Stable: lane T's scorer matches them.
pub mod name {
    /// An opcode the reader does not know; its length is known from the header; the name carries the opcode (`unknown_op_0x45`).
    pub const UNKNOWN_OP_PREFIX: &str = "unknown_op_";
    pub const UNKNOWN_PRIVATE_PREFIX: &str = "unknown_private_op_";
    /// A SET_BASE the reader does not decode (a base index other than 1, or a reserved address bit set); the detail is
    /// `base index | shader type << 4`.
    pub const SET_BASE_UNKNOWN: &str = "set_base_unknown";
    pub const TYPE0_PACKET: &str = "type0_packet";
    pub const SET_CONFIG_REG: &str = "set_config_reg";
    /// An EVENT_WRITE of an event that counts or dumps occlusion samples or the pixel pipe's statistics (`reader::occlusion_event`): the
    /// counts are not modelled for any draw; the detail is the event type (`occlusion_event_unmodelled:0x15`).
    pub const OCCLUSION_EVENT_UNMODELLED: &str = "occlusion_event_unmodelled";
    /// An EVENT_WRITE of a type that carries an address (`reader::event_address_index`: ZPASS_DONE, PIXEL_PIPE_STAT_DUMP,
    /// SAMPLE_PIPELINESTAT, the SAMPLE_STREAMOUTSTATS events) with the event index that carries it and fewer than 3 payload dwords: no
    /// address to write the count to; the detail is the event type (`occlusion_event_no_address:0x15`).
    pub const OCCLUSION_EVENT_NO_ADDRESS: &str = "occlusion_event_no_address";
    /// The same events with their address words and a high dword past bit 47; the detail is the event type.
    pub const EVENT_ADDRESS_HIGH_BITS: &str = "event_address_high_bits";
    /// An EVENT_WRITE SAMPLE_STREAMOUTSTATS (0x20) or SAMPLE_STREAMOUTSTATS1 to 3 (0x01 to 0x03): the streamout statistics are not modelled;
    /// the detail is the event type.
    pub const STREAMOUT_STAT_EVENT_UNMODELLED: &str = "streamout_stat_event_unmodelled";
    /// An EVENT_WRITE SAMPLE_PIPELINESTAT (0x1e): the pipeline statistics are not modelled.
    pub const PIPELINE_STAT_EVENT_UNMODELLED: &str = "pipeline_stat_event_unmodelled";
    /// A packet other than a draw or a dispatch with the predicate bit under a SET_PREDICATION: the reader tests the bit for draws and
    /// dispatches only; the detail is the opcode (`predicated_packet_unmodelled:0x37`).
    pub const PREDICATED_PACKET_UNMODELLED: &str = "predicated_packet_unmodelled";
    /// A SET_PREDICATION field value with no rule; the detail is the field (`PRED_FIELD_*` of the reader: 1 control bits, 2 operation,
    /// 3 no address, 4 address alignment, 5 address high dword past bit 47).
    pub const PREDICATION_FIELD_UNMODELLED: &str = "predication_field_unmodelled";
    pub const SET_SH_REG_OFFSET: &str = "set_sh_reg_offset";
    pub const PREDICATION_NOT_APPLIED: &str = "predication_not_applied";
    pub const COND_EXEC_UNREADABLE: &str = "cond_exec_unreadable";
    pub const LOAD_PAIRS_UNREADABLE: &str = "load_pairs_unreadable";
    /// A LOAD_CONTEXT_REG_INDEX, LOAD_SH_REG_INDEX or LOAD_UCONFIG_REG whose payload is not the three dwords the title's library emits (address low, address
    /// high, pair count; `agc_cmd.rs set_regs_indirect`): PAL's layout of these packets has four payload dwords (index, address, reg_offset and data_format,
    /// num_dwords) and is not decoded, nothing is loaded. The detail is the payload dword count.
    pub const LOAD_PACKET_LAYOUT_UNMODELLED: &str = "load_packet_layout_unmodelled";
    /// A LOAD packet whose address word has a nonzero PAL `index` (bits 1:0 of dword 1: 1 offset, 2 indirect_addr): the address is not a direct one, nothing is
    /// loaded. The detail is the index.
    pub const LOAD_PACKET_INDEX_UNMODELLED: &str = "load_packet_index_unmodelled";
    pub const WRITE_DATA_ZERO_TRANSFER_UNPROVEN: &str = "write_data_zero_transfer_unproven";
    pub const WRITE_DATA_OUTSIDE_MEMORY: &str = "write_data_outside_memory";
    pub const WRITE_DATA_DST_UNSUPPORTED: &str = "write_data_dst_";
    pub const COPY_DATA_SRC_UNREADABLE: &str = "copy_data_src_unreadable";
    pub const COPY_DATA_SRC_UNSUPPORTED: &str = "copy_data_src_";
    pub const COPY_DATA_DST_OUTSIDE_MEMORY: &str = "copy_data_dst_outside_memory";
    pub const COPY_DATA_DST_UNSUPPORTED: &str = "copy_data_dst_";
    pub const DMA_DATA_DST_REGISTER_OR_GDS: &str = "dma_data_dst_register_or_gds";
    pub const DMA_DATA_DST_OUTSIDE_MEMORY: &str = "dma_data_dst_outside_memory";
    pub const DMA_DATA_SRC_OUTSIDE_MEMORY: &str = "dma_data_src_outside_memory";
    pub const DMA_DATA_SRC_REGISTER_OR_GDS: &str = "dma_data_src_register_or_gds";
    pub const RELEASE_MEM_GDS_DATA: &str = "release_mem_gds_data";
    pub const RELEASE_MEM_OUTSIDE_MEMORY: &str = "release_mem_outside_memory";
    pub const WAIT_REG_UNMATCHED: &str = "wait_reg_unmatched";
    /// A WAIT_REG_MEM whose memory-space field (control bits 5:4) is neither register (0) nor memory (1): the packet is not
    /// carried out and the walk goes on. The values 2 and 3 are not defined by a source the port holds.
    pub const WAIT_SPACE_UNKNOWN: &str = "wait_space_unknown";
    /// A WAIT_REG_MEM whose operation field (control bits 7:6) is 1 (`wr_wait_wr_reg`, PAL: prefetch parser and compute engine; Linux
    /// `gfx_v10_0_ring_emit_reg_write_reg_wait`) in memory space: dwords 2 and 3 are register addresses, so no memory-space form has a layout. The
    /// packet is refused and the walk goes on. (The register form is carried out: `wait_op_write_reg_as_write_wait`.)
    pub const WAIT_OP_WRITE_REG_MEMORY_SPACE: &str = "wait_op_write_reg_memory_space";
    /// Operation 1 on the graphics ring with engine select 0 (the micro engine): PAL's `ME_WAIT_REG_MEM_operation_enum` has no operation 1 (only the
    /// prefetch parser and the compute engine define it). Refused, the walk goes on.
    pub const WAIT_OP_WRITE_REG_NOT_PFP_MEC: &str = "wait_op_write_reg_not_pfp_mec";
    /// Operation 1 in a 64-bit packet whose reference has bits above 31: the reference is written to a 32-bit register, so there is no value to write.
    pub const WAIT_OP_WRITE_REG_WIDE_REFERENCE: &str = "wait_op_write_reg_wide_reference";
    /// Operation 1, register space: the reference was written to `reg_write_addr1` and the wait ran on `reg_write_addr2` (a count, not a refusal).
    pub const WAIT_OP_WRITE_REG_AS_WRITE_WAIT: &str = "wait_op_write_reg_as_write_wait";
    /// Operation 2 (`wait_reg_mem_cond`) outside the micro engine (a compute queue, or engine select 1 or above): PAL's `MEC_` and `PFP_` operation enums
    /// do not define it. Refused, the walk goes on.
    pub const WAIT_OP_COND_NOT_ME: &str = "wait_op_cond_not_me";
    /// Operation 2 on the micro engine: PAL gives it the layout of operation 0, so it ran as that wait (a count, not a refusal).
    pub const WAIT_OP_COND_AS_WAIT: &str = "wait_op_cond_as_wait";
    /// A WAIT_REG_MEM whose engine field (control bits 9:8) is not defined for the queue: 2 and 3 are defined by no engine,
    /// 1 (prefetch parser) is defined for the graphics ring only. The packet is refused and the walk goes on.
    pub const WAIT_ENGINE_UNKNOWN: &str = "wait_engine_unknown";
    pub const WAIT_LABEL_UNREADABLE: &str = "wait_label_unreadable";
    /// A wait that timed out on a word some reader queue wrote earlier (another queue is late, or the value never comes).
    pub const WAIT_TIMEOUT: &str = "wait_timeout";
    /// A wait that timed out on a word no reader queue ever wrote: only the CPU or shader work can write it.
    pub const WAIT_WORD_NO_WRITER: &str = "wait_word_no_writer";
    pub const WAIT_WORD_SHADER_WRITTEN: &str = "wait_word_shader_written";
    /// A wait on a word whose page the CPU wrote during the frame and that nothing the walk wrote since set: the frame-start
    /// value is the one before the CPU's write (a label the CPU resets before the GPU signals it), so the wait cannot pass on
    /// it and no write of the frame's own came.
    pub const WAIT_WORD_CPU_REWRITTEN: &str = "wait_word_cpu_rewritten";
    pub const CPU_READ_SHADER_WRITTEN: &str = "cpu_read_shader_written";
    pub const DISPLAY_BUFFER_WAIT_TIMEOUT: &str = "display_buffer_wait_timeout";
    pub const FLIP_FAILED: &str = "flip_failed";
    pub const FLIP_QUEUE_FULL_TIMEOUT: &str = "flip_queue_full_timeout";
    pub const LOD_STATS_NOT_WRITTEN: &str = "lod_stats_not_written";
    /// An EVENT_WRITE whose event index is not 0 (other) or 4 (cs_vs_ps_partial_flush) and is not the index the event type's own
    /// address-carrying form uses (PAL `ME_EVENT_WRITE_event_index_enum`: 1 pixel_pipe_stat_control_or_dump, 2 sample_pipelinestat, 3
    /// sample_streamoutstats; 5 to 7 and 12 to 15 undefined, 8 to 11 GFX11): no layout of the packet is defined for it. The detail is the index.
    pub const EVENT_INDEX_UNMODELLED: &str = "event_index_unmodelled";
    /// A CLEAR_STATE whose cmd field (dword 1 bits 3:0) is above 3 (PAL `PFP_CLEAR_STATE_cmd_enum` defines 0 to 3). The detail is the value.
    pub const CLEAR_STATE_CMD_UNKNOWN: &str = "clear_state_cmd_unknown";
    /// An INDIRECT_BUFFER with a field the walk does not carry out: the detail is 1 for a nonzero vmid (another address space), 2 for
    /// pre_resume (a buffer resumed after a preemption). The buffer is not followed.
    pub const INDIRECT_BUFFER_FIELD_UNMODELLED: &str = "indirect_buffer_field_unmodelled";
    /// A private DRAW_INDEX_MULTI_INSTANCED packet whose argument count is not the seven the title's library writes (count, index address
    /// low and high, ids address low and high, instances, draw initiator): no field of another layout is defined, so the packet is counted
    /// as a draw and handed to no consumer. The detail is the argument count.
    pub const DRAW_MULTI_INSTANCED_LAYOUT: &str = "draw_multi_instanced_layout";
    /// A RELEASE_MEM int_sel of 5 or 6 (a conditional interrupt on a compare) or 7 (undefined): the interrupt is not sent. The detail is int_sel.
    pub const RELEASE_MEM_INT_SEL_UNMODELLED: &str = "release_mem_int_sel_unmodelled";
    /// A RELEASE_MEM whose event_index (dword 1 bits 11:8) is neither 5 (end_of_pipe) nor 6 (shader_done), the two PAL `ME_RELEASE_MEM_event_index_enum`
    /// defines: the packet is not carried out. The detail is the index.
    pub const RELEASE_MEM_EVENT_INDEX_UNMODELLED: &str = "release_mem_event_index_unmodelled";
    /// A SET_SH_REG, SET_SH_REG_INDEX or SET_UCONFIG_REG_INDEX with an index or vmid_shift field the walk does not carry out (PAL: SH `index` 1 insert_vmid,
    /// 3 apply_kmd_cu_and_mask, `vmid_shift` bits 27:23; UCONFIG index other than 0, 2, 3): not written. The detail is the field (SH: dword 1 bits 31:23).
    pub const REG_INDEX_UNMODELLED: &str = "reg_index_unmodelled";
    /// A CONTEXT_CONTROL with a load, shadow or update enable bit set: the loads and shadows of register state across a context switch are not modelled.
    pub const CONTEXT_CONTROL_BITS_UNMODELLED: &str = "context_control_bits_unmodelled";
    /// A RELEASE_MEM dst_sel of 2 or 3 (GFX11 queue write pointer forms, undefined on this console's GPU): nothing is written. The detail is dst_sel.
    pub const RELEASE_MEM_DST_SEL_UNMODELLED: &str = "release_mem_dst_sel_unmodelled";
    /// A WAIT_REG_MEM function of 7 (PAL defines 0 to 6): the packet is not carried out, no wait is spent.
    pub const WAIT_FUNCTION_UNDEFINED: &str = "wait_function_undefined";
    /// A register address a WRITE_DATA, COPY_DATA or SET_* packet names outside the three register windows or past the register file: the write
    /// is not done and a read gives no value. The detail is 1 for a SET_* index past the file, 2 for a WRITE_DATA or COPY_DATA register write, 3
    /// for a register read.
    pub const REG_BEYOND_FILE: &str = "reg_beyond_file";
    /// A read of a hardware occlusion counter register (DB_OCCLUSION_COUNTn_LOW/HI, DB_ZPASS_COUNT_LOW/HI): the counts are not measured.
    pub const OCCLUSION_COUNTER_NOT_MEASURED: &str = "occlusion_counter_not_measured";
    /// A WRITE_DATA or COPY_DATA whose engine_sel is neither 0 (micro engine) nor 1 (prefetch parser). The detail is the opcode.
    pub const CP_ENGINE_SEL_UNDEFINED: &str = "cp_engine_sel_undefined";
    /// A DMA_DATA with src_indirect (dword 1 bit 1) or dst_indirect (bit 2) whose address is taken from SET_BASE base_index 5 (PAL
    /// `PFP_SET_BASE_base_index_enum` 5 `indirect_data_base`): the address is that base plus the packet's address field (a count, not a refusal).
    pub const DMA_DATA_INDIRECT_FROM_BASE5: &str = "dma_data_indirect_from_base5";
    /// A DMA_DATA with an indirect address while no SET_BASE base_index 5 of the packet's shader type has set a base: no address exists. Refused.
    pub const DMA_DATA_INDIRECT_NO_BASE: &str = "dma_data_indirect_no_base";
    /// A DMA_DATA with an indirect address while the walk's starting state (`RegSeed::indirect`) did not record the queue's SET_BASE base_index 5 bases (a
    /// `regs-<i>.bin` of version 1, or a snapshot taken by a source that does not track them) and no SET_BASE base_index 5 of the packet's shader type has set
    /// one in the walk: whether the queue held a base is not known. Refused, under its own name so a missing field is told from a base that does not exist.
    pub const DMA_DATA_INDIRECT_BASE_NOT_IN_SEED: &str = "dma_data_indirect_base_not_in_seed";
    /// A DMA_DATA with src_indirect whose source is not an address (`src_sel` 1 gds, 2 data, or 0 with `sas` register): nothing to add the base to. Refused.
    pub const DMA_DATA_INDIRECT_NOT_ADDRESS: &str = "dma_data_indirect_not_address";
    /// A private BRANCH with mode 1 (`ctl & 3`; the same library's `sceAgcDcbJump` mode 1 is the INDIRECT_BUFFER chain bit): the chosen buffer is continued in and
    /// the packets after the branch never run (`branch_mode_chain:1`; a count, not a refusal).
    pub const BRANCH_MODE_CHAIN: &str = "branch_mode_chain:";
    /// A private BRANCH with mode 2 or 3 (`ctl & 3`): the library has no meaning for it (`sceAgcDcbJump` takes a chain flag of one bit). Refused, nothing read or run
    /// (`branch_mode_undefined:<mode>`).
    pub const BRANCH_MODE_UNDEFINED: &str = "branch_mode_undefined:";
    /// A mode 1 (chain) private BRANCH whose chosen buffer is empty (no address or no size): a chain has no return, so this buffer ends there and the packets
    /// after the branch do not run.
    pub const BRANCH_CHAIN_NO_TARGET: &str = "branch_chain_no_target";
    /// A COPY_DATA with pq_exe_status (bit 29, the compute engine's phase update): not carried out.
    pub const COPY_DATA_PQ_EXE_STATUS: &str = "copy_data_pq_exe_status_unmodelled";
    /// A COPY_DATA with count_sel 1 (64 bits of data, PAL `ME_COPY_DATA_count_sel_enum`) and dst_sel 0 (a memory mapped register,
    /// `ME_COPY_DATA_dst_sel_enum`): PAL defines no register-pair form, so what the second dword is written to is undefined. Nothing is written.
    pub const COPY_DATA_WIDE_REGISTER: &str = "copy_data_wide_register";
    /// Census note (not a refusal): the mode word of a FLIP private packet. Nothing reads it (the flip's handle, index and argument are read; the
    /// video-out submit-flip ignores its mode too) and no source defines its values; one note per distinct value, detail the value
    /// (`flip_mode_unread:<n>`).
    pub const FLIP_MODE_UNREAD: &str = "flip_mode_unread";
    /// A WRITE_DATA to memory (dst_sel 1, 2, 5) whose address low dword has a reserved bit set (PAL `PM4_ME_WRITE_DATA` ordinal3 `reserved3 : 2` below
    /// `dst_mem_addr_lo : 30`): nothing is written.
    pub const WRITE_DATA_ADDRESS_RESERVED_BITS: &str = "write_data_address_reserved_bits";
    /// A register WRITE_DATA in the former context/UCONFIG byte-address form has no sourced encoding.
    pub const WRITE_DATA_REGISTER_ADDRESS_FORM_UNPROVEN: &str = "write_data_register_address_form_unproven";
    /// A COPY_DATA memory address word (source for src_sel 1 or 2, destination for dst_sel 1, 2 or 5) with a reserved low bit set (PAL `PM4_ME_COPY_DATA`:
    /// `src_32b_addr_lo` / `dst_32b_addr_lo` reserve bits 1:0, `src_64b_addr_lo` / `dst_64b_addr_lo` bits 2:0; count_sel 32 or 64 bits picks the form): not carried out.
    pub const COPY_DATA_ADDRESS_RESERVED_BITS: &str = "copy_data_address_reserved_bits";
    /// A RELEASE_MEM that writes (data_sel 1, 2, 3) with a reserved low bit set in its address word (PAL `PM4_ME_RELEASE_MEM` ordinal4: `address_lo_32b`
    /// reserves bits 1:0, `address_lo_64b` bits 2:0): the word is not written; an interrupt the packet asks for is still sent.
    pub const RELEASE_MEM_ADDRESS_RESERVED_BITS: &str = "release_mem_address_reserved_bits";
    /// An address-carrying EVENT_WRITE whose address low dword has a reserved bit set (PAL `PM4_ME_EVENT_WRITE` ordinal3 `reserved1 : 3` below `address_lo : 29`).
    /// The detail is the event type.
    pub const EVENT_WRITE_ADDRESS_RESERVED_BITS: &str = "event_write_address_reserved_bits";
    /// A WAIT_REG_MEM or WAIT_REG_MEM64 on memory whose poll address low dword has a reserved bit set (PAL `mem_poll_addr_lo`: bits 1:0 reserved in
    /// WAIT_REG_MEM, bits 2:0 in WAIT_REG_MEM64): no wait is spent.
    pub const WAIT_REG_MEM_ADDRESS_RESERVED_BITS: &str = "wait_reg_mem_address_reserved_bits";
    pub const CONTEXT_POP_EMPTY: &str = "context_state_pop_empty";
    pub const CONTEXT_OP_UNKNOWN: &str = "context_state_op_";
    pub const BRANCH_CONDITION_UNREADABLE: &str = "branch_condition_unreadable";
    /// A packet whose payload passes the end of its range (its submission's buffer, an indirect buffer, a chained buffer): not run, the buffer's
    /// walk ends. The detail is the opcode. (A packet that also leaves guest memory is the stop `packet_overruns_its_buffer`.)
    pub const PACKET_PAST_RANGE_END: &str = "packet_past_range_end";
    /// A packet with fewer payload dwords than its opcode's minimum (PAL's packet sizes, `pm4_min::PAYLOAD_MIN`), or a private NOP operation with
    /// fewer arguments than the library writes for it: not run. The detail is the opcode, or `0x100 | operation` for a private operation.
    pub const PACKET_PAYLOAD_SHORT: &str = "packet_payload_short";
    /// A private NOP operation (BRANCH) with a bit set in a word no source defines (`pm4_min::branch_field_unmodelled`): not run. The detail is the operation.
    pub const PRIVATE_FIELD_UNMODELLED: &str = "private_field_unmodelled";
    /// A wait that timed out on a word no label book entry names while a DMA_DATA or COPY_DATA has written memory in this run: the copy or fill may have
    /// written the word, and no label history book of the DMA's writes is kept (they are run at walk time, behind the queue's pending effects), so the
    /// word cannot be called one no reader queue wrote. Replaces `wait_word_no_writer` for such a wait.
    pub const DMA_LABEL_BOOK_NOT_REACHED: &str = "dma_label_book_not_reached";

    // Stops: the command stream itself cannot be read.
    pub const STOP_BAD_HEADER: &str = "bad_packet_header";
    pub const STOP_POINTER_OUTSIDE_MEMORY: &str = "command_pointer_outside_guest_memory";
    pub const STOP_PACKET_OVERRUN: &str = "packet_overruns_its_buffer";
    pub const STOP_BUFFER_UNREADABLE: &str = "command_buffer_unreadable";
    pub const STOP_INDIRECT_UNREADABLE: &str = "indirect_buffer_unreadable";
    pub const STOP_INDIRECT_DEPTH: &str = "indirect_buffer_nesting_too_deep";
    pub const STOP_REWIND_NEVER_VALID: &str = "rewind_never_valid";
}

// ---------------------------------------------------------------------------------------------
// The rows
// ---------------------------------------------------------------------------------------------

/// One queue's difference over a window, for `render_rows`.
#[derive(Clone, Debug)]
pub struct QueueWindow {
    /// The queue's name without the `gpu-` prefix (`gfx`, `acb0x50`).
    pub queue: String,
    pub counts: Counts,
    pub skips: Skips,
    /// Dispatch counts by program, cumulative since the readers started.
    pub cs: compute::CsCounts,
}

/// What a window closed with.
#[derive(Clone, Debug, Default)]
pub struct WindowEnd {
    pub label: String,
    pub epoch: u64,
    pub intervals: usize,
    /// The graphics queue's flips over the window.
    pub flips: u64,
    pub queues: Vec<QueueWindow>,
    /// Stops met in the window: (queue, name).
    pub stops: Vec<(String, String)>,
}

/// The NFRAME rows of a window, in order: READ per queue (graphics first), SKIP per name, STOP per
/// stop, WINDOW. Append-only token order:
///
/// `NFRAME READ queue=<name> packets= draws= dispatches= indirect_draws= indirect_dispatches=
/// copies= fills= labels= waits= flips= submits= ms_per_flip=` then the appended tokens
/// `wait_ms= draw_index_2= draw_index_auto= draw_index_offset_2= draw_multi_auto= draw_indirect=
/// draw_index_indirect= draw_indirect_multi= draw_index_indirect_multi= draw_multi_instanced=
/// release_mem= eop_interrupts= timestamps= write_data= copy_data= dma_data= events= display_waits= gpu_clock_refclk_100mhz=
/// release_mem_system_clock_as_device_stamp= copy_data_system_clock_as_device_stamp=`
///
/// `NFRAME SKIP name=<refusal> count=` (one row per name, CUMULATIVE since the readers started, all
/// queues added), `NFRAME STOP name=<name> queue=<queue>` (only an unreadable stream),
/// `NFRAME CS ...` and `NFRAME SKIP class=dispatch ...` (dispatch counts by program, CUMULATIVE like SKIP,
/// all queues added; see `compute::CsCounts::rows`; none when no dispatch was counted),
/// `NFRAME WINDOW flips= unknown_ops=` (exactly one, at window close; `unknown_ops` is cumulative, the
/// sum of the `unknown_op_*` and `unknown_private_op_*` SKIP counts) then the appended
/// `skips= stops= label= epoch= intervals=`. The READ counts are WINDOW totals.
///
/// `ms_per_flip`: the queue's reader CPU time over the window (the walk without the time spent
/// waiting), in ms, divided by the graphics queue's flips of the window.
pub fn render_rows(end: &WindowEnd) -> Vec<String> {
    let mut rows = Vec::new();
    let mut queues: Vec<&QueueWindow> = end.queues.iter().collect();
    queues.sort_by_key(|q| (q.queue != "gfx", q.queue.clone()));
    let mut skips: BTreeMap<String, u64> = BTreeMap::new();
    let mut notes: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut unknown_ops = 0;
    let mut cs = compute::CsCounts::default();
    for q in &queues {
        let c = &q.counts;
        let busy = c.busy_ns as f64 / 1e6;
        let ms_per_flip = if end.flips == 0 { 0.0 } else { busy / end.flips as f64 };
        rows.push(format!(
            "NFRAME READ queue={} packets={} draws={} dispatches={} indirect_draws={} indirect_dispatches={} copies={} fills={} labels={} waits={} flips={} submits={} ms_per_flip={:.3} wait_ms={:.3} draw_index_2={} draw_index_auto={} draw_index_offset_2={} draw_multi_auto={} draw_indirect={} draw_index_indirect={} draw_indirect_multi={} draw_index_indirect_multi={} draw_multi_instanced={} release_mem={} eop_interrupts={} timestamps={} write_data={} copy_data={} dma_data={} events={} display_waits={} gpu_clock_refclk_100mhz={} release_mem_system_clock_as_device_stamp={} copy_data_system_clock_as_device_stamp={}",
            q.queue, c.packets, c.draws, c.dispatches, c.indirect_draws, c.indirect_dispatches, c.copies, c.fills, c.labels, c.waits, c.flips, c.submits,
            ms_per_flip, c.wait_ns as f64 / 1e6, c.draw_index_2, c.draw_index_auto, c.draw_index_offset_2, c.draw_multi_auto, c.draw_indirect, c.draw_index_indirect,
            c.draw_indirect_multi, c.draw_index_indirect_multi, c.draw_multi_instanced, c.release_mem, c.eop_interrupts, c.timestamps, c.write_data, c.copy_data, c.dma_data,
            c.events, c.display_waits, c.gpu_clock_refclk_100mhz, c.release_mem_system_clock_as_device_stamp, c.copy_data_system_clock_as_device_stamp,
        ));
        q.skips.add_into(&mut skips);
        q.skips.notes_since_into(&Skips::default(), &mut notes);
        cs.add(&q.cs);
        unknown_ops += q.skips.unknown_ops();
    }
    for (n, c) in &skips {
        rows.push(format!("NFRAME SKIP name={n} count={c}"));
    }
    for n in &notes {
        rows.push(format!("NFRAME NOTE name={n}"));
    }
    rows.extend(cs.rows());
    for (queue, n) in &end.stops {
        rows.push(format!("NFRAME STOP name={n} queue={queue}"));
    }
    rows.push(format!(
        "NFRAME WINDOW flips={} unknown_ops={} skips={} stops={} label={} epoch={} intervals={}",
        end.flips, unknown_ops, skips.values().sum::<u64>(), end.stops.len(), end.label, end.epoch, end.intervals
    ));
    rows
}

// ---------------------------------------------------------------------------------------------
// The registry: what each reader published, and the armed window (reuses the NPASS arm)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Default)]
struct Slot {
    name: String,
    counts: Counts,
    skips: Skips,
    /// Dispatch counts by program, cumulative (the reader publishes what it counted since the last step).
    cs: compute::CsCounts,
}

struct OpenWindow {
    epoch: u64,
    label: &'static str,
    intervals: usize,
    base: Vec<Slot>,
    stops: Vec<(String, String)>,
    /// Lane S's counters when the window opened (empty when S is not running).
    spine_base: Vec<submit::rows::QueueSnapshot>,
}

#[derive(Default)]
struct Registry {
    slots: Vec<Slot>,
    window: Option<OpenWindow>,
    /// The last epoch a window was reported for (an armed window reports once).
    reported: u64,
    /// Every stop met since the readers started: (queue, name).
    stops: Vec<(String, String)>,
}

static REGISTRY: parking_lot::Mutex<Registry> = parking_lot::Mutex::new(Registry { slots: Vec::new(), window: None, reported: 0, stops: Vec::new() });

/// The armed NPASS window, if any: its epoch, label and length in flips. The NPASS machinery is
/// reused as it is (`npass arm <label> <8|32|128>` in the area config); this module counts its own
/// flips, as the old command processor's flip accounting does not run here.
fn armed() -> Option<(u64, &'static str, usize)> {
    super::native_pass::report::armed_window()
}

fn short(name: &str) -> &str {
    name.strip_prefix("gpu-").unwrap_or(name)
}

fn slot_of<'a>(slots: &'a mut Vec<Slot>, name: &str) -> &'a mut Slot {
    if let Some(i) = slots.iter().position(|s| s.name == name) {
        return &mut slots[i];
    }
    slots.push(Slot { name: name.to_string(), ..Default::default() });
    slots.last_mut().unwrap()
}

/// Publishes a reader's totals and drains its stops; opens or closes the armed window around it.
/// `begin`: called before a submission runs (a window armed since opens at this boundary, with the
/// reader's counts as they are now); else after it (a window that reached its flips, or ended, is
/// reported).
fn window_step(reader: &mut Reader, begin: bool) {
    let armed = super::native_pass::report::armed_epoch();
    let info = (armed != 0).then(|| armed_window_info(armed)).flatten();
    let (rows, stop_rows) = window_rows(reader, begin, armed, info);
    for row in rows {
        crate::info!("{row}");
    }
    for row in stop_rows {
        crate::error!("{row}");
    }
}

/// The window machine behind `window_step`, with the armed window passed in: (the window's closing rows,
/// STOP rows met outside a window). `armed` is the armed epoch (0 none), `info` its epoch, label and length.
fn window_rows(reader: &mut Reader, begin: bool, armed: u64, info: Option<(u64, &'static str, usize)>) -> (Vec<String>, Vec<String>) {
    let mut stop_rows = Vec::new();
    let mut ended: Option<WindowEnd> = None;
    let mut spine_base = Vec::new();
    {
        let mut g = REGISTRY.lock();
        let reg = &mut *g;
        {
            let s = slot_of(&mut reg.slots, short(&reader.name));
            s.counts = reader.counts;
            s.skips = reader.skips.clone();
            if let Some(cs) = reader.cs.as_mut() {
                s.cs.add(&cs.take_pending());
            }
        }
        for stop in reader.stops.drain(..) {
            let q = short(&reader.name).to_string();
            reg.stops.push((q.clone(), stop.to_string()));
            match reg.window.as_mut() {
                Some(w) => w.stops.push((q, stop.to_string())),
                None => stop_rows.push(format!("NFRAME STOP name={stop} queue={q}")),
            }
        }
        if begin && armed != 0 && reg.window.is_none() && reg.reported != armed {
            if let Some((epoch, label, intervals)) = info {
                let base = reg.slots.clone();
                trace::arm(true);
                reg.window = Some(OpenWindow { epoch, label, intervals, base, stops: Vec::new(), spine_base: submit::snapshot().unwrap_or_default() });
            }
        }
        let close = reg.window.as_ref().is_some_and(|w| {
            // A stop closes the window at once: the stream is not readable and the boot may never reach its flips.
            !w.stops.is_empty() || armed != w.epoch || (!begin && window_flips(&reg.slots, &w.base) >= w.intervals as u64)
        });
        if close {
            if let Some(mut w) = reg.window.take() {
                reg.reported = w.epoch;
                trace::arm(false);
                spine_base = std::mem::take(&mut w.spine_base);
                ended = Some(close_window(&reg.slots, w));
            }
        }
    }
    let rows = ended.map(|end| {
        let flips = end.flips;
        let mut rows = render_rows(&end);
        // Lane S's rows (SUBMIT, LABEL, COMPLETE, WAIT per queue) go before the closing WINDOW row.
        if let Some(now) = submit::snapshot() {
            let closing = rows.pop();
            rows.extend(submit::rows::render(&spine_base, &now, flips));
            rows.extend(closing);
        }
        rows
    });
    (rows.unwrap_or_default(), stop_rows)
}

fn armed_window_info(armed_epoch: u64) -> Option<(u64, &'static str, usize)> {
    armed().filter(|w| w.0 == armed_epoch)
}

fn window_flips(slots: &[Slot], base: &[Slot]) -> u64 {
    let now = slots.iter().find(|s| s.name == "gfx").map_or(0, |s| s.counts.flips);
    let then = base.iter().find(|s| s.name == "gfx").map_or(0, |s| s.counts.flips);
    now.saturating_sub(then)
}

fn close_window(slots: &[Slot], w: OpenWindow) -> WindowEnd {
    let flips = window_flips(slots, &w.base);
    let queues = slots
        .iter()
        .map(|s| {
            let b = w.base.iter().find(|b| b.name == s.name);
            QueueWindow {
                queue: s.name.clone(),
                counts: s.counts.since(&b.map(|b| b.counts).unwrap_or_default()),
                // Cumulative since the reader started: the counted list is the whole boot's.
                skips: s.skips.clone(),
                cs: s.cs.clone(),
            }
        })
        .collect();
    WindowEnd { label: w.label.to_string(), epoch: w.epoch, intervals: w.intervals, flips, queues, stops: w.stops }
}

/// The cumulative rows for the control command `status` (the pass line of step 1 is judged on whole-boot totals, from
/// the title to the game's load-done note): `NFRAME READ` per queue with counts since the readers started, `NFRAME SKIP`
/// per name, `NFRAME STOP` per stop, one `NFRAME WINDOW flips= unknown_ops=` (flips: the graphics queue's flips since the
/// boot), and `NFRAME PRESENT flips_seen= presented= dropped=` when the present worker has registered its totals
/// (`set_present_totals`). `flips_seen` is the count of `FlipSink::flip` calls. Counts are those the readers published
/// at the end of their last submission. The windowed rows are separate and unchanged.
pub fn status_rows() -> Vec<String> {
    let mut rows = {
        let g = REGISTRY.lock();
        let flips = g.slots.iter().find(|s| s.name == "gfx").map_or(0, |s| s.counts.flips);
        let end = WindowEnd {
            label: "boot".into(),
            epoch: 0,
            intervals: 0,
            flips,
            queues: g.slots.iter().map(|s| QueueWindow { queue: s.name.clone(), counts: s.counts, skips: s.skips.clone(), cs: s.cs.clone() }).collect(),
            stops: g.stops.clone(),
        };
        render_rows(&end)
    };
    if let Some(r) = live::row() {
        rows.push(r);
    }
    rows.extend(live::refusal_census_rows());
    rows.extend(lr::count::observation_rows("status", false));
    if let Some(r) = live::locks_row() {
        rows.push(r);
    }
    let seen = FLIPS_SEEN.load(Ordering::Relaxed);
    match PRESENT_TOTALS.read().as_ref() {
        Some(totals) => {
            let (presented, dropped) = totals();
            rows.push(format!("NFRAME PRESENT flips_seen={seen} presented={presented} dropped={dropped}"));
        }
        None => rows.push(format!("NFRAME NOTE present_totals=unwired flips_seen={seen}")),
    }
    rows
}

/// Test hook: forget every published queue and window.
#[cfg(test)]
pub(crate) fn reset_registry() {
    *REGISTRY.lock() = Registry::default();
}

// ---------------------------------------------------------------------------------------------
// The worker (the selector's one call site in gpu/mod.rs)
// ---------------------------------------------------------------------------------------------

static LABELS: OnceLock<Arc<LabelBook>> = OnceLock::new();
static WORKERS: AtomicBool = AtomicBool::new(false);

/// True once any native reader worker started in this process.
pub fn workers_started() -> bool {
    WORKERS.load(Ordering::Relaxed)
}

/// The title's submission, native: the whole intake of `gpu::submit` in a native boot. Numbers the
/// submission, queues it for the queue's reader and wakes it. No old-core preparation, no backpressure
/// (the old `DS_SUBMIT_THROTTLE` is a diagnostic that is off by default), no observer records.
pub(super) fn intake(queue_id: u32, buffers: Vec<(u64, u32)>) {
    if buffers.is_empty() {
        return;
    }
    enqueue(super::queue(queue_id), buffers);
}

/// Submissions the title has made in this process, all queues (one relaxed add each): what a live hook's cached verdict is keyed by
/// (`live::Hooks`), so a verdict is not reused once the title has submitted work its readers have not yet taken.
pub(crate) static SUBMIT_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Numbers and queues one submission; None for an empty one.
fn enqueue(q: &super::Queue, buffers: Vec<(u64, u32)>) -> Option<u64> {
    if buffers.is_empty() {
        return None;
    }
    SUBMIT_TOTAL.fetch_add(1, Ordering::Release);
    let mut g = q.pending.lock();
    let index = q.submitted.fetch_add(1, Ordering::SeqCst) + 1;
    g.push_back(super::Submission {
        bufs: buffers,
        hashes: Vec::new(),
        copies: Vec::new(),
        at: std::time::Instant::now(),
        ctl: None,
        index,
        observed: None,
        native: None,
        packet: Default::default(),
        snap: None,
    });
    drop(g);
    q.cv.notify_one();
    Some(index)
}

/// The queue's command processor, native: takes the title's submissions in order and walks them.
pub(super) fn worker(q: &'static super::Queue, name: &str) {
    crate::log::set_thread_name(name);
    start_present();
    q.tid.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
    crate::exception::arm_watch_current_thread(false);
    WORKERS.store(true, Ordering::Relaxed);
    if q.id == super::GFX {
        super::prio::set_main();
    } else {
        super::prio::set_compute(q.id);
    }
    // (The game's host, or the one a no-game run installed; the register state the run starts the queue from, if it set one.)
    let mut reader = Reader::new(name, q.id, q.id != super::GFX, live::host(), LABELS.get_or_init(Default::default).clone());
    live::seed_start(&mut reader, q.id);
    reader.wait_flag = Some(&q.cp_waiting);
    reader.trace = trace::global();
    // Lane S: this queue's labels, interrupts and waits go through its native timeline. This worker only runs when
    // `native_frame::selected()` is on (the one switch), so with it off the spine is never built.
    match submit::global() {
        Ok(spine) => reader.attach_spine(spine),
        Err(n) => reader.spine_error = Some(n),
    }
    // The reader is an engine thread of its queue: its blocked time and its CPU time are booked to the queue (`flipstats`).
    if let Some((_, slot)) = &reader.spine {
        flipstats::register_thread(flipstats::reader_role(*slot));
    }
    let mut cs = compute::ComputeBook::live();
    cs.spine = reader.spine.clone();
    reader.cs = Some(cs);
    // M3: with DS_NATIVE_STORE set, the readback compute runs live (a draw is named, not run); unset, nothing is installed.
    let installing = std::time::Instant::now();
    let installed = live::install(&mut reader);
    boot_line(&installed, installing.elapsed());
    match installed {
        Ok(true) => crate::info!("native_frame[{name}]: live consumers installed"),
        Ok(false) => {}
        Err(e) => {
            crate::error!("native_frame[{name}]: live consumers not installed: {e}");
            // (A game's boot with no engine would skip every command and end in the game's own heap fault minutes later: it ends here, named.)
            if boot::install_failure_stops(live::game_host()) {
                boot::stop_boot(&e);
            }
        }
    }
    loop {
        super::prio::apply();
        let batch = {
            let mut g = q.pending.lock();
            loop {
                if super::shutting_down() {
                    return;
                }
                if let Some(b) = g.pop_front() {
                    break b;
                }
                // (The reader has nothing to take: idle, booked by site and queue.)
                let idle = std::time::Instant::now();
                q.cv.wait(&mut g);
                flipstats::blocked_since(flipstats::SITE_FEED_IDLE, idle);
            }
        };
        if batch.ctl.is_none() {
            window_step(&mut reader, true);
            #[cfg(test)]
            let recorded_commands = resource::fixtures::joined::commands::begin(q.id, batch.index);
            reader.run_submission(&batch.bufs);
            #[cfg(test)]
            drop(recorded_commands);
            if let Some(l) = reader.live.clone() {
                l.end_submission(&mut reader.skips);
            }
            window_step(&mut reader, false);
        }
        // (A replay control entry has nothing to do here: no GPU work to complete, no state to keep.)
        drop(batch);
        let _g = q.pending.lock();
        q.done.fetch_add(1, Ordering::SeqCst);
        q.done_cv.notify_all();
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod cp_rules_tests;
#[cfg(test)]
mod compute_tests;
#[cfg(test)]
mod cp4_tests;
#[cfg(test)]
mod hostlife_tests;
#[cfg(test)]
mod faultnames_tests;
#[cfg(test)]
mod pm4_min_tests;
#[cfg(test)]
mod source_wall;
#[cfg(test)]
mod fmtbuf_device_tests;
#[cfg(test)]
mod forms_copy_device_tests;
#[cfg(test)]
mod hull_device_tests;
#[cfg(test)]
pub(crate) mod tess_draw_device_tests;
#[cfg(test)]
mod cp4refuse_tests;
#[cfg(test)]
mod pops_validation_tests;
#[cfg(test)]
mod live_host_tests;
#[cfg(test)]
mod args_zero_record_tests;
#[cfg(test)]
mod index_form_device_tests;
#[cfg(test)]
mod rect_point_size_device_tests;
#[cfg(test)]
mod live_window_tests;
#[cfg(test)]
mod fixedbuf_tests;
