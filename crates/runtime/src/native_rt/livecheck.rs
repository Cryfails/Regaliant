//! `DS_NATIVE_LIVECHECK=1` (with the shadow, `DS_NATIVE_SHADOW=1`): the
//! execution check on the game's own data (NATIVE-DESIGN.md 7a, the
//! reference for the executor's first stage). At the first dispatches of
//! each compute program that binds buffers only, the shadow copies the
//! command's inputs from guest memory (the pages its record read, the
//! buffer ranges it binds, up to `RANGE_MAX` bytes each); a thread of its
//! own then runs workgroup 0 of the dispatch on those copies twice: on the
//! native device through the program's native module and the record
//! (`native::check::live_check`), and in the reference interpreter; the
//! ranges after both are compared. Nothing reaches the title: the copies
//! are the checker's.
//!
//! A line per check (`native livecheck:`), and every 25 checks a summary.

use ::native::check::{LiveInputs, LivePipeline};
use std::collections::HashMap;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::OnceLock;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LIVECHECK").ok().as_deref() == Some("1"))
}

/// Checks of each program (its first dispatches).
pub const PER_PROGRAM: u32 = 2;
/// A bound range larger than this leaves the dispatch out.
pub const RANGE_MAX: u64 = 8 << 20;
/// For the programs `DS_NATIVE_LIVECHECK_PROGS` chooses.
pub const RANGE_MAX_CHOSEN: u64 = 64 << 20;

/// One check's job: the program and its inputs.
pub struct Job {
    pub addr: u64,
    /// The program's hash over its words (`native::shaderlib::hash_words`: the survey's names).
    pub hash: u64,
    /// The walk's flip count at the dispatch.
    pub flip: u64,
    pub insts: &'static [rdna::Inst],
    pub plan: &'static rdna::analysis::Plan,
    pub spec: rdna::translate::Spec,
    /// The layout of `spec` (the check's own: no loads or buffers resolved on the GPU).
    pub layout: rdna::translate::native::Layout,
    pub inputs: LiveInputs,
}

fn sender() -> &'static SyncSender<Job> {
    static TX: OnceLock<SyncSender<Job>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = sync_channel::<Job>(4);
        std::thread::Builder::new().name("native-livecheck".into()).spawn(move || run(rx)).expect("live check thread");
        tx
    })
}

/// Hands a job to the checker; false when it is busy (the job is dropped).
pub fn submit(job: Job) -> bool {
    sender().try_send(job).is_ok()
}

/// Copies the 4 KiB pages of [addr, addr + n) that are readable.
pub fn copy_pages(pages: &mut HashMap<u64, Vec<u8>>, addr: u64, n: u64) {
    let (first, last) = (addr >> 12, (addr + n.max(1) - 1) >> 12);
    for p in first..=last {
        if pages.contains_key(&p) {
            continue;
        }
        let a = p << 12;
        if crate::gpu::cp::guest_readable(a, 4096) {
            let mut v = vec![0u8; 4096];
            unsafe { std::ptr::copy_nonoverlapping(a as *const u8, v.as_mut_ptr(), 4096) };
            pages.insert(p, v);
        }
    }
}

fn run(rx: Receiver<Job>) {
    // The native device only after the translated renderer's: its start picks the driver
    // (a native one before a translation layer), and an instance made before it found none
    // (ERROR_INCOMPATIBLE_DRIVER, -215509). On its own (alone mode) there is none.
    let t0 = std::time::Instant::now();
    while !super::own() && crate::gpu::vk::try_ctx().is_none() && t0.elapsed() < std::time::Duration::from_secs(120) {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let gpu = match ::native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            crate::error!("native livecheck: no native device: {e}");
            return;
        }
    };
    crate::info!("native livecheck: on ({}): workgroup 0 of each compute program's first {PER_PROGRAM} dispatches, on copies of their inputs, native module against the interpreter", gpu.name);
    let mut pipes: HashMap<(u64, [u32; 3], u32), Result<LivePipeline, String>> = HashMap::new();
    let (mut equal, mut close, mut differ, mut failed) = (0u32, 0u32, 0u32, 0u32);
    let mut n = 0u32;
    while let Ok(job) = rx.recv() {
        n += 1;
        let key = (job.addr, job.inputs.local, job.inputs.rsrc2);
        let pipe = pipes.entry(key).or_insert_with(|| ::native::check::live_pipeline(&gpu, job.insts, job.plan, &job.spec));
        let res = match pipe {
            Ok(p) => {
                let w = ::native::record::Writer::new(job.plan, &job.spec, &job.layout);
                ::native::check::live_check(&gpu, p, job.insts, &w, &job.inputs)
            }
            Err(e) => Err(format!("pipeline: {e}")),
        };
        let line = match res {
            Ok((d, _)) if d.dwords == 0 => {
                equal += 1;
                "equal".to_string()
            }
            Ok((d, _)) if d.float_close == d.dwords => {
                close += 1;
                format!("{} dwords within float tolerance", d.dwords)
            }
            Ok((d, detail)) => {
                differ += 1;
                format!("{} dwords differ ({} float-close): {detail}", d.dwords, d.float_close)
            }
            Err(e) => {
                failed += 1;
                format!("not run: {e}")
            }
        };
        let bytes: u64 = job.inputs.ranges.iter().map(|r| r.2).sum();
        crate::info!("native livecheck: cs {:#x} (program {:016x}, {} instructions, group {:?}, {} ranges of {} KiB, flip {}): {line}", job.addr, job.hash, job.insts.len(), job.inputs.local, job.inputs.ranges.len(), bytes >> 10, job.flip);
        if n % 25 == 0 {
            crate::info!("native livecheck: {n} checks: {equal} equal, {close} within float tolerance, {differ} different, {failed} not run");
        }
    }
    for (_, p) in pipes.drain() {
        if let Ok(p) = p {
            unsafe {
                gpu.device.destroy_pipeline(p.pipeline, None);
                gpu.device.destroy_pipeline_layout(p.layout, None);
                gpu.device.destroy_descriptor_set_layout(p.set_layout, None);
            }
        }
    }
}
