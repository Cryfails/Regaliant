//! The zero page in the recorded stream (a fake device and recorder: no Vulkan). A program that reads its buffers by address has the page's
//! address in the address block's header (`rdna::translate::ADDR_HEADER_DWORDS`), so the page must be made, filled and ordered before the
//! command that reads it is recorded: `CsGpu::zero_page` is asked before the block is uploaded, before any descriptor resolve and before the
//! dispatch, in the same recording that holds them. The device side (`VkGpu::zero_page`) fills the page in a submission of its own that has
//! finished when it returns (Vulkan, `vkCmdFillBuffer` then a synchronization2 `VkMemoryBarrier2` TRANSFER_WRITE to MEMORY_READ), so a
//! return of `zero_page` is the point after which every read, on any queue, finds zeros; the device tests in `fixedbuf_tests` read the page.
//! A program that reads nothing by address never asks for it (the page is made only by a stage that needs it).

use super::*;

type Events = Arc<Mutex<Vec<&'static str>>>;

/// `FakeGpu` with the order of its calls kept.
struct OrderGpu {
    inner: FakeGpu,
    events: Events,
}

impl CsGpu for OrderGpu {
    fn storage_align(&self) -> u64 {
        self.inner.storage_align()
    }
    fn max_range(&self) -> u64 {
        self.inner.max_range()
    }
    fn upload(&mut self, cb: vk::CommandBuffer, words: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
        self.events.lock().push("upload");
        self.inner.upload(cb, words)
    }
    fn dispatch(&mut self, cb: vk::CommandBuffer, object: &ComputeObject, descs: &[Desc], launch: Launch) -> Result<(), &'static str> {
        self.events.lock().push("dispatch");
        self.inner.dispatch(cb, object, descs, launch)
    }
    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        self.inner.watchdog()
    }
    fn reset(&mut self) {}
    fn bind_table(&mut self, cb: vk::CommandBuffer, object: &ComputeObject, recording: u64) {
        self.inner.bind_table(cb, object, recording)
    }
    fn push_fixed(&mut self, cb: vk::CommandBuffer, object: &ComputeObject, seq: u32, queue: u32, ring: u64, gate: u64, sgpr: u64) {
        self.inner.push_fixed(cb, object, seq, queue, ring, gate, sgpr)
    }
    fn address_of(&mut self, buffer: vk::Buffer) -> Result<u64, &'static str> {
        self.inner.address_of(buffer)
    }
    fn args_alloc(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.inner.args_alloc(bytes)
    }
    fn max_group_count(&self) -> [u32; 3] {
        self.inner.max_group_count()
    }
    fn zero_page(&mut self, cb: vk::CommandBuffer) -> Result<u64, &'static str> {
        self.events.lock().push("zero_page");
        self.inner.zero_page(cb)
    }
    fn resolve(&mut self, cb: vk::CommandBuffer, jobs: &[crate::gpu::native_frame::resolve::Job], stamp: crate::gpu::native_frame::resolve::Stamp, seq: u32, queue: u32, ring: u64, runs: &crate::gpu::native_frame::issue::arena::DeviceRuns, uses: bool) -> Result<bool, &'static str> {
        self.events.lock().push("resolve");
        self.inner.resolve(cb, jobs, stamp, seq, queue, ring, runs, uses)
    }
    fn slot_sampled(&mut self, view: vk::ImageView, layout: vk::ImageLayout, binding: u32, key: crate::gpu::native_frame::bindless::Key) -> Result<crate::gpu::native_frame::bindless::Slot, &'static str> {
        self.inner.slot_sampled(view, layout, binding, key)
    }
    fn slot_storage(&mut self, view: vk::ImageView, binding: u32, key: crate::gpu::native_frame::bindless::Key) -> Result<crate::gpu::native_frame::bindless::Slot, &'static str> {
        self.inner.slot_storage(view, binding, key)
    }
    fn slot_sampler(&mut self, sampler: vk::Sampler, key: crate::gpu::native_frame::bindless::Key) -> Result<crate::gpu::native_frame::bindless::Slot, &'static str> {
        self.inner.slot_sampler(sampler, key)
    }
}

/// The rig of `make_dyn` (the reader reads its buffer by address, the writer does not) over `OrderGpu`, with the refusal ring present.
fn ordered_rig(events: &Events) -> Rig {
    let mut t = rig(vec![]);
    let p = hash_of(&READER);
    let mut prog = program(vec![buffer(0, false)]);
    prog.object.addresses = true;
    t.store.0.insert(p, prog);
    let mut s = Slots::default();
    s.0.insert(p, ComputeSlots { sgpr: 0, res: vec![ResSlot { res: 0, binding: 1, spec: raw_buffer(), unsupported: None, mips: false, address: true }], watchdog: None, bindings: 1 });
    s.0.insert(hash_of(&WRITER), ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: None, bindings: 2 });
    t.c = SeamCompute::with_census(Arc::new(s), Box::new(OrderGpu { inner: FakeGpu(t.gpu.clone()), events: events.clone() }));
    t.ring = 0x9000;
    t
}

fn take(events: &Events) -> Vec<&'static str> {
    std::mem::take(&mut *events.lock())
}

#[test]
fn a_dispatch_that_reads_by_address_asks_for_the_page_before_it_uploads_resolves_or_runs() {
    let events: Events = Default::default();
    let mut t = ordered_rig(&events);
    // The writer (a program that reads nothing by address) first: it never asks for the page (the case that must change nothing).
    let v = t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800));
    assert_eq!(v, Verdict::Done, "{:?}", t.holes.0);
    let writer = take(&events);
    assert!(writer.contains(&"dispatch"), "{writer:?}");
    assert!(!writer.contains(&"zero_page"), "a program with no address-mode read made the page: {writer:?}");
    // The reader: the page is asked for once, ahead of everything the dispatch records.
    let v = t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
    assert_eq!(v, Verdict::Done, "{:?}", t.holes.0);
    let reader = take(&events);
    let at = |name: &str| reader.iter().position(|e| *e == name);
    let zero = at("zero_page").unwrap_or_else(|| panic!("no zero page asked for: {reader:?}"));
    assert_eq!(reader.iter().filter(|e| **e == "zero_page").count(), 1, "{reader:?}");
    for later in ["upload", "resolve", "dispatch"] {
        assert!(zero < at(later).unwrap_or_else(|| panic!("no {later}: {reader:?}")), "the page was asked for after the {later}: {reader:?}");
    }
    // The block the dispatch reads carries the page's address (the fake's 0x7000) in its address header: an uploaded block holds it.
    assert!(t.gpu.lock().blocks.iter().any(|b| b.windows(2).any(|w| w == [0x7000, 0])), "no uploaded block carries the page's address");
}

#[test]
fn every_dispatch_that_reads_by_address_asks_for_the_page_before_it_runs() {
    let events: Events = Default::default();
    let mut t = ordered_rig(&events);
    assert_eq!(t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800)), Verdict::Done);
    take(&events);
    for round in 0..3 {
        let v = t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Done, "round {round}: {:?}", t.holes.0);
        let e = take(&events);
        // Each dispatch is preceded, in its own recording, by the ask (the device returns the page it kept, recording nothing after the first).
        let (z, d) = (e.iter().position(|x| *x == "zero_page"), e.iter().position(|x| *x == "dispatch"));
        assert!(z.is_some() && z < d, "round {round}: {e:?}");
    }
}
