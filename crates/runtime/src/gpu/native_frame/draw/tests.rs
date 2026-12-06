//! Tests of the draw lane: fakes of the seam's traits, of the device and of the stage preparation.
//! Nothing here runs on a card.

use super::*;
use crate::gpu::desc::{Tsharp, Vsharp};
use crate::gpu::native_frame::compute::{ComputeId, ComputeStore, CsBinding, CsProgram, NoComputeStore, refusal as cs_refusal};
use crate::gpu::native_frame::issue::seam::fakes::{HoleList, OneRun};
use crate::gpu::native_frame::issue::seam::{self, HoleSink, Io, Recorder, ShaderStore, hole};
use crate::gpu::native_frame::regs::Space;
use ash::vk::Handle;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

type Log = Rc<RefCell<Vec<String>>>;

// ---------------------------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------------------------

/// A device that writes down what it is asked.
struct FakeDev {
    log: Log,
    uploads: Rc<RefCell<Vec<Vec<u32>>>>,
    storage_align: u64,
}

impl DrawDevice for FakeDev {
    fn caps(&self) -> Capabilities {
        Capabilities { depth_clamp: true, depth_clip: true, depth_bounds: true, depth_bias_clamp: true, ..Default::default() }
    }
    fn min_storage_alignment(&self) -> u64 {
        self.storage_align
    }
    fn min_uniform_alignment(&self) -> u64 {
        64
    }
    fn upload(&mut self, words: &[u32], _align: u64) -> Result<BufRef, &'static str> {
        self.uploads.borrow_mut().push(words.to_vec());
        let n = self.uploads.borrow().len() as u64;
        Ok(BufRef { buffer: vk::Buffer::from_raw(900 + n), offset: 0, len: 4 * words.len() as u64 })
    }
    fn begin_rendering(&mut self, cb: vk::CommandBuffer, v: &PassViews) {
        let colors: Vec<String> = v.colors.iter().map(|c| c.map_or("-".into(), |c| c.as_raw().to_string())).collect();
        self.log.borrow_mut().push(format!("begin cb{} {}x{} colors[{}] depth {:?}", cb.as_raw(), v.area.0, v.area.1, colors.join(","), v.depth.map(|d| d.0.as_raw())));
    }
    fn end_rendering(&mut self, cb: vk::CommandBuffer) {
        self.log.borrow_mut().push(format!("end cb{}", cb.as_raw()));
    }
    fn set_state(&mut self, cb: vk::CommandBuffer, old: Option<&EmitState>, new: &EmitState) {
        self.log.borrow_mut().push(format!("state cb{} old {} colors {}", cb.as_raw(), old.is_some(), new.color_count));
    }
    fn bind_shaders(&mut self, _cb: vk::CommandBuffer, vertex: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>) {
        self.log.borrow_mut().push(format!("shaders {} {:?}", vertex.as_raw(), pixel.map(|p| p.as_raw())));
    }
    fn push_descriptors(&mut self, _cb: vk::CommandBuffer, _layout: vk::PipelineLayout, writes: &[DescWrite]) {
        self.log.borrow_mut().push(format!("desc {writes:?}"));
    }
    fn push_sgpr_bases(&mut self, _cb: vk::CommandBuffer, _layout: vk::PipelineLayout, bases: [u32; 2]) {
        self.log.borrow_mut().push(format!("sgpr_pc {bases:?}"));
    }
    fn draw(&mut self, cb: vk::CommandBuffer, vertices: u32) {
        self.log.borrow_mut().push(format!("draw cb{} {vertices}", cb.as_raw()));
    }
}

/// Stages scripted by the test.
struct FakeStages(Rc<RefCell<Option<Result<(StageIo, Option<StageIo>), &'static str>>>>);

impl Stages for FakeStages {
    fn prepare(&mut self, _regs: &Regs) -> Result<StagePair, &'static str> {
        match self.0.borrow().clone().expect("a stage script") {
            Ok((vertex, pixel)) => Ok(StagePair { vertex, pixel }),
            Err(e) => Err(e),
        }
    }
}

/// A recorder whose command buffer the test can change, noting every use.
struct Rec {
    cb: Rc<RefCell<u64>>,
    log: Log,
}

impl Recorder for Rec {
    fn cmd(&mut self) -> vk::CommandBuffer {
        vk::CommandBuffer::from_raw(*self.cb.borrow())
    }
    fn buffer_use(&mut self, b: BufRef, u: Use) {
        self.log.borrow_mut().push(format!("use buffer {:#x}+{:#x} {u:?}", b.offset, b.len));
    }
    fn image_use(&mut self, image: vk::Image, _aspect: vk::ImageAspectFlags, u: Use) {
        self.log.borrow_mut().push(format!("use image {} {u:?}", image.as_raw()));
    }
    fn cp_write(&mut self, _dst: BufRef, _words: &[u32]) -> Result<(), &'static str> {
        Ok(())
    }
    fn cp_copy(&mut self, _src: BufRef, _dst: BufRef) -> Result<(), &'static str> {
        Ok(())
    }
    fn cp_fill(&mut self, _dst: BufRef, _value: u32) -> Result<(), &'static str> {
        Ok(())
    }
    fn read_back(&mut self, _src: BufRef, _out: &mut [u8]) -> Result<(), &'static str> {
        Err("no_device")
    }
}

/// Surfaces named by their base: image and view are the base's low bits.
struct Imgs {
    log: Log,
    /// Textures that fail by this name.
    fail_texture: Option<&'static str>,
    /// What the lane told the store about writes: ("written" | "refused", base).
    writes: Vec<(&'static str, u64)>,
    /// The frame-start holes of targets: (base, name).
    start: Vec<(u64, &'static str)>,
}

fn surface(base: u64, format: vk::Format, aspect: vk::ImageAspectFlags) -> Surface {
    Surface {
        base,
        image: vk::Image::from_raw(base >> 8),
        view: vk::ImageView::from_raw(base >> 8),
        format,
        extent: vk::Extent3D { width: 4, height: 4, depth: 1 },
        aspect,
    }
}

impl seam::ImageStore for Imgs {
    fn texture(&mut self, _io: &mut Io<'_>, t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
        self.log.borrow_mut().push(format!("texture {:#x}", t[0]));
        if let Some(n) = self.fail_texture {
            return Err(n);
        }
        Ok(surface((t[0] as u64) << 8, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR))
    }
    fn color_target(&mut self, _io: &mut Io<'_>, regs: &Regs, slot: u32) -> Result<Surface, &'static str> {
        let base = ((targets::ctx(regs, 0x28C60 + 0x3C * slot) as u64) << 8) | ((targets::ctx(regs, 0x28E40 + 4 * slot) as u64 & 0xFF) << 40);
        self.log.borrow_mut().push(format!("color_target {slot} {base:#x}"));
        Ok(surface(base, vk::Format::R16G16_SFLOAT, vk::ImageAspectFlags::COLOR))
    }
    fn depth_target(&mut self, _io: &mut Io<'_>, regs: &Regs) -> Result<Surface, &'static str> {
        let base = ((targets::ctx(regs, 0x28048) as u64) << 8) | ((targets::ctx(regs, 0x28068) as u64 & 0xFF) << 40);
        self.log.borrow_mut().push(format!("depth_target {base:#x}"));
        Ok(surface(base, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH))
    }
    fn sampler(&mut self, s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
        Ok(vk::Sampler::from_raw(7000 + s[0] as u64))
    }
    /// A different handle when the draw proved a plain 2D use, so a test sees the flag arrive.
    fn sampler_used(&mut self, s: &[u32; 4], uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        Ok(vk::Sampler::from_raw(if uses.plain_2d_only { 8000 } else { 7000 } + s[0] as u64))
    }
    fn written(&self, _base: u64) -> Option<Surface> {
        None
    }
    fn mark_written(&mut self, base: u64) {
        self.writes.push(("written", base));
    }
    fn refused_write(&mut self, base: u64) {
        self.writes.push(("refused", base));
    }
    fn start_holes(&self, base: u64) -> Vec<Hole> {
        let area = Some(Area { surface: base, x: 0, y: 0, w: 3840, h: 2160 });
        self.start.iter().filter(|(b, _)| *b == base).map(|(b, n)| Hole { name: n.to_string(), addr: *b, at: None, area }).collect()
    }
}

struct Store(Result<Arc<GraphicsProgram>, &'static str>);

impl ComputeStore for Store {
    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
        NoComputeStore.compute(id)
    }
}

impl ShaderStore for Store {
    fn graphics(&self, _key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        self.0.clone()
    }
}

fn program(bindings: Vec<(GfxStage, CsBinding)>, pixel: bool) -> Arc<GraphicsProgram> {
    Arc::new(GraphicsProgram {
        vertex: vk::ShaderEXT::from_raw(11),
        pixel: pixel.then(|| vk::ShaderEXT::from_raw(12)),
        set_layout: vk::DescriptorSetLayout::null(),
        pipeline_layout: vk::PipelineLayout::from_raw(5),
        bindings,
        mrt: [None; 8],
    })
}

// ---------------------------------------------------------------------------------------------
// A frame of the lane
// ---------------------------------------------------------------------------------------------

struct Rig {
    lane: DrawLane,
    log: Log,
    uploads: Rc<RefCell<Vec<Vec<u32>>>>,
    script: Rc<RefCell<Option<Result<(StageIo, Option<StageIo>), &'static str>>>>,
    cb: Rc<RefCell<u64>>,
    arena: OneRun,
    rec: Rec,
    holes: HoleList,
    imgs: Imgs,
    store: Store,
}

fn rig() -> Rig {
    let log: Log = Default::default();
    let uploads: Rc<RefCell<Vec<Vec<u32>>>> = Default::default();
    let script = Rc::new(RefCell::new(None));
    let cb = Rc::new(RefCell::new(1u64));
    Rig {
        lane: DrawLane::new(Box::new(FakeDev { log: log.clone(), uploads: uploads.clone(), storage_align: 256 }), Box::new(FakeStages(script.clone()))),
        log: log.clone(),
        uploads,
        script,
        cb: cb.clone(),
        arena: OneRun { base: 0x10_0000, bytes: vec![0; 0x4000], save_holes: Vec::new() },
        rec: Rec { cb, log: log.clone() },
        holes: HoleList::default(),
        imgs: Imgs { log, fail_texture: None, writes: Vec::new(), start: Vec::new() },
        store: Store(Ok(program(vec![], true))),
    }
}

impl Rig {
    fn draw(&mut self, regs: &Regs, opcode: u32, payload: &[u32], instances: u32, predicated: bool) -> Verdict {
        let at = At { queue: 0, submit: 1, packet: 0x2000, seq: 3 };
        let c = CommandCtx {
            queue: at.queue,
            submit: at.submit,
            seq: at.seq,
            opcode,
            at: 0x2000,
            payload,
            regs,
            index_base: 0,
            index_count: 0,
            draw_indirect_base: 0,
            dispatch_indirect_base: 0,
            num_instances: instances,
            predicated,
        };
        let mut cx = Ctx { io: Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes }, images: &mut self.imgs, shaders: &self.store };
        self.lane.draw(&at, &c, &mut cx)
    }

    fn auto(&mut self, regs: &Regs) -> Verdict {
        self.draw(regs, op::DRAW_INDEX_AUTO, &[3, 2], 1, false)
    }

    fn close(&mut self) {
        let mut cx = Ctx { io: Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes }, images: &mut self.imgs, shaders: &self.store };
        self.lane.close(&mut cx);
    }

    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.log.borrow_mut())
    }
}

fn set(r: &mut Regs, a: u32, v: u32) {
    r.set(Space::Ctx, (a - 0x28000) / 4, v);
}

/// The registers of a plain UI-like draw: triangle list, 3840x2160 viewport, RG16F colour 0 at `base`.
fn regs_with(base: u64) -> Regs {
    let mut r = Regs::new();
    r.set(Space::Uc, 0x242, 4);
    set(&mut r, 0x2840C, 0x3F);
    for (a, v) in [(0x2843C, 1920.0f32), (0x28440, 1920.0), (0x28444, 1080.0), (0x28448, 1080.0), (0x2844C, 1.0), (0x28450, 0.0)] {
        set(&mut r, a, v.to_bits());
    }
    set(&mut r, 0x28C38, !0);
    set(&mut r, 0x28C3C, !0);
    set(&mut r, 0x28808, 0x00CC0010);
    set(&mut r, 0x28238, 0xF);
    set(&mut r, 0x2823C, 0xF);
    set(&mut r, 0x28714, 0x4);
    set(&mut r, 0x28C60, (base >> 8) as u32);
    set(&mut r, 0x28E40, (base >> 40) as u32);
    set(&mut r, 0x28C70, (5 << 2) | (7 << 8));
    set(&mut r, 0x28EC0, ((3840 - 1) << 14) | (2160 - 1));
    set(&mut r, 0x28EE0, 27 << 14);
    r
}

fn vsharp(base: u64, bytes: u32) -> Resolved {
    Resolved::Buffer(Vsharp { base, stride: 4, num_records: bytes / 4, dst_sel: 0, format: 0, add_tid: false, oob_select: 3, raw: [0; 4] })
}

fn tsharp(word0: u32) -> Resolved {
    Resolved::Image(Tsharp::decode(&[word0, 0, 0, 9 << 28, 0, 0, 0, 0]))
}

fn bind(binding: u32, kind: BindingKind) -> tr::Binding {
    tr::Binding { binding, kind }
}

fn io(code_hash: u64, bindings: Vec<tr::Binding>, resources: Vec<Resolved>) -> StageIo {
    let n = resources.len();
    StageIo {
        code_hash,
        bindings,
        resources,
        written: vec![false; n],
        sgpr_data: vec![0; 64],
        res_info: 32,
        sgpr_pc: None,
        hw_bounds: false,
        unchecked_res: 0,
        mrt_mask: 1,
        address_mode: false,
        batched: false,
        sample_uses: Vec::new(),
    }
}

fn named(stage: GfxStage, res: u32, kind: BindKind) -> (GfxStage, CsBinding) {
    (stage, CsBinding { res, kind, writes: false })
}

/// A vertex stage with an SGPR block and one buffer, a pixel stage with a texture and a sampler.
fn textured(texture_word: u32, buffer_at: u64) -> (StageIo, Option<StageIo>, Vec<(GfxStage, CsBinding)>) {
    let mut vs = io(0xaa, vec![bind(0, BindingKind::SgprData), bind(1, BindingKind::Buffer(0))], vec![vsharp(buffer_at, 64)]);
    vs.sgpr_pc = Some(0);
    let ps = io(0xbb, vec![bind(2, BindingKind::SgprData), bind(3, BindingKind::Image(0)), bind(4, BindingKind::Sampler(1))], vec![tsharp(texture_word), Resolved::Sampler([5, 0, 0, 0])]);
    let named = vec![named(GfxStage::Vertex, 0, BindKind::Buffer), named(GfxStage::Pixel, 0, BindKind::Image), named(GfxStage::Pixel, 1, BindKind::Sampler)];
    (vs, Some(ps), named)
}

fn script_textured(r: &mut Rig, texture_word: u32, buffer_at: u64) {
    let (vs, ps, named) = textured(texture_word, buffer_at);
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
}

fn count(log: &[String], prefix: &str) -> usize {
    log.iter().filter(|l| l.starts_with(prefix)).count()
}

// ---------------------------------------------------------------------------------------------
// The draw
// ---------------------------------------------------------------------------------------------

#[test]
fn a_store_miss_skips_the_draw_and_names_its_hole_with_the_screen_area() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.store = Store(Err(hole::STORE_MISS));
    let v = r.auto(&regs_with(0x10d0980000));
    assert_eq!(v, Verdict::Skip(hole::STORE_MISS));
    assert_eq!(r.holes.0.len(), 1);
    // The draw's packet address, its command, nothing recorded.
    assert_eq!(r.holes.0[0].to_string(), "hole store_miss 0x2000 q0 #3");
    assert!(r.take().is_empty() && !r.lane.is_open());
}

#[test]
fn a_hole_after_a_store_hit_carries_the_targets_base_and_scissor() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.fail_texture = Some("texture_unmapped");
    let mut regs = regs_with(0x10d0980000);
    // A scissor: x 100..300, y 50..90.
    set(&mut regs, 0x28204, (50 << 16) | 100);
    set(&mut regs, 0x28208, (90 << 16) | 300);
    assert_eq!(r.auto(&regs), Verdict::Skip("texture_unmapped"));
    let h = &r.holes.0[0];
    assert_eq!(h.name, "texture_unmapped");
    assert_eq!(h.area, Some(Area { surface: 0x10d0980000, x: 100, y: 50, w: 200, h: 40 }));
    // Nothing is left open by a draw that failed before its rendering began.
    assert!(!r.lane.is_open());
}

#[test]
fn consecutive_draws_with_the_same_targets_share_one_rendering_instance() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.lane.is_open());
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (1, 1, 2), "{log:#?}");
    // The first draw sets all state, the second the changes from it; shaders and descriptors each draw.
    assert_eq!(count(&log, "state cb1 old false"), 1);
    assert_eq!(count(&log, "state cb1 old true"), 1);
    assert_eq!((count(&log, "shaders"), count(&log, "desc")), (2, 2));
    // The uses were declared once, before the rendering began.
    let begin = log.iter().position(|l| l.starts_with("begin")).unwrap();
    let uses: Vec<usize> = log.iter().enumerate().filter(|(_, l)| l.starts_with("use ")).map(|(i, _)| i).collect();
    assert_eq!(uses.len(), 3, "buffer, texture, colour target: {log:#?}");
    assert!(uses.iter().all(|&i| i < begin));
    assert!(log.iter().any(|l| l == "use image 282105856 Color"), "{log:#?}");
}

#[test]
fn a_draw_with_other_targets_ends_the_instance_and_begins_another() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    assert_eq!(r.auto(&regs_with(0x10bf900000)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (2, 2, 2), "{log:#?}");
    let end0 = log.iter().position(|l| l.starts_with("end")).unwrap();
    let begin1 = log.iter().rposition(|l| l.starts_with("begin")).unwrap();
    assert!(end0 < begin1);
}

#[test]
fn a_texture_the_instance_has_not_declared_splits_it() {
    let mut r = rig();
    let regs = regs_with(0x10d0980000);
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    // The same texture again goes on; another one cannot be declared inside a rendering instance.
    assert_eq!(r.auto(&regs), Verdict::Done);
    script_textured(&mut r, 0x2000, 0x10_0100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (2, 2, 3), "{log:#?}");
    assert_eq!(count(&log, "texture"), 2, "a texture is resolved once per instance: {log:#?}");
}

#[test]
fn close_ends_the_instance_and_the_next_draw_begins_again() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    r.auto(&regs);
    r.close();
    r.close();
    assert!(!r.lane.is_open());
    r.auto(&regs);
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end")), (2, 1), "{log:#?}");
}

#[test]
fn a_new_command_buffer_starts_the_state_from_nothing() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    r.auto(&regs);
    r.close();
    // A read back made a new command buffer: nothing is known to be set in it.
    *r.cb.borrow_mut() = 2;
    r.auto(&regs);
    let log = r.take();
    assert_eq!(count(&log, "state cb1 old false"), 1);
    assert_eq!(count(&log, "state cb2 old false"), 1, "{log:#?}");
    assert!(log.iter().any(|l| l.starts_with("begin cb2")));
}

#[test]
fn close_forgets_the_emitted_state() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    r.auto(&regs);
    r.close();
    // The same command buffer handle, but recording was begun again after a submit: its state is undefined (Vulkan spec),
    // so the next draw sets all state from nothing.
    r.auto(&regs);
    r.close();
    let log = r.take();
    assert_eq!(count(&log, "state cb1 old false"), 2, "{log:#?}");
    assert_eq!(count(&log, "state cb1 old true"), 0, "{log:#?}");
}

#[test]
fn a_stage_whose_code_changed_in_a_later_frame_is_refused() {
    use super::code_changed;
    assert!(!code_changed(None, 7, 0), "first sight");
    assert!(!code_changed(Some((7, 0)), 9, 0), "another hash in the same frame is what a one-frame run always allowed");
    assert!(!code_changed(Some((7, 0)), 7, 3), "the same code in a later frame");
    assert!(code_changed(Some((7, 0)), 9, 3), "other code in a later frame");
}

#[test]
fn buffers_are_aligned_down_and_their_info_block_holds_the_bias() {
    let mut r = rig();
    // The V# at guest 0x100110: arena offset 0x110, device alignment 256: bound at 0x100 with bias 0x10.
    script_textured(&mut r, 0x1000, 0x10_0110);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    let log = r.take();
    let desc = log.iter().find(|l| l.starts_with("desc")).unwrap();
    assert!(desc.contains("binding: 1") && desc.contains("offset: 256") && desc.contains("range: 80"), "{desc}");
    // The vertex stage's SGPR block: 32 user dwords, then block of resource 0 = [bias, stride, size, limit].
    let up = r.uploads.borrow()[0].clone();
    assert_eq!(&up[32..36], &[0x10, 4, 64, u32::MAX], "{up:?}");
    assert!(log.iter().any(|l| l == "sgpr_pc [0, 0]"), "{log:#?}");
    // The sampler and the view reach their bindings.
    assert!(desc.contains("Sampler { binding: 4, sampler: 0x1b5d }"), "{desc}");
    assert!(desc.contains("Image { binding: 3"), "{desc}");
}

/// A stage with one image (res 0, type 9 unless `ty` says otherwise) and one sampler (res 1), and these sampling uses.
fn uses_io(ty: u32, uses: Vec<(usize, usize, bool, u32)>) -> StageIo {
    let t = Resolved::Image(Tsharp::decode(&[0x1000, 0, 0, ty << 28, 0, 0, 0, 0]));
    let mut s = io(0xbb, vec![], vec![t, Resolved::Sampler([5, 0, 0, 0])]);
    s.sample_uses = uses;
    s
}

#[test]
fn sampler_uses_prove_plain_2d_only_when_every_use_is() {
    let plain = |s: &StageIo| s.uses_of(1).plain_2d_only;
    assert!(plain(&uses_io(9, vec![(0, 1, true, 1)])));
    assert!(plain(&uses_io(9, vec![(0, 1, true, 1), (0, 1, true, 1)])));
    // A gather4 (not a plain image_sample), a dim other than 2D, a T# type other than 2D, and no use at all: no proof.
    assert!(!plain(&uses_io(9, vec![(0, 1, false, 1)])));
    assert!(!plain(&uses_io(9, vec![(0, 1, true, 1), (0, 1, false, 1)])));
    assert!(!plain(&uses_io(9, vec![(0, 1, true, 5)])));
    assert!(!plain(&uses_io(13, vec![(0, 1, true, 1)])));
    assert!(!plain(&uses_io(9, vec![])));
    // A use that is not in the stage's table (an instruction the plan could not place) gives no proof either.
    assert!(!plain(&uses_io(9, vec![(0, 1, true, u32::MAX)])));
    // Another sampler's uses do not count for this one.
    assert!(!plain(&uses_io(9, vec![(0, 0, true, 1)])));
    // The image resource is not a T# at all.
    assert!(!plain(&uses_io(9, vec![(1, 1, true, 1)])));
}

#[test]
fn the_sampler_store_sees_the_draws_proof() {
    for (proved, want) in [(true, "Sampler { binding: 4, sampler: 0x1f45 }"), (false, "Sampler { binding: 4, sampler: 0x1b5d }")] {
        let mut r = rig();
        let (vs, mut ps, named) = textured(0x1000, 0x10_0100);
        if proved {
            ps.as_mut().unwrap().sample_uses = vec![(0, 1, true, 1)];
        }
        *r.script.borrow_mut() = Some(Ok((vs, ps)));
        r.store = Store(Ok(program(named, true)));
        assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
        let log = r.take();
        let desc = log.iter().find(|l| l.starts_with("desc")).unwrap();
        assert!(desc.contains(want), "{desc}");
    }
}

#[test]
fn hw_bounds_ends_an_unchecked_buffer_where_its_checks_did() {
    let mut r = rig();
    let (mut vs, ps, named) = textured(0x1000, 0x10_0110);
    vs.hw_bounds = true;
    vs.unchecked_res = 1;
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    let log = r.take();
    let desc = log.iter().find(|l| l.starts_with("desc")).unwrap();
    // bias 0x10: range (0x10 + 64) = 80, exact = (0x10 & !3) + 64 = 80.
    assert!(desc.contains("range: 80"), "{desc}");
}

#[test]
fn only_draw_index_auto_with_one_instance_and_no_predicate_is_drawn() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_2, &[3, 0], 1, false), Verdict::SkipDetail(refusal::DRAW_OPCODE_UNSUPPORTED, op::DRAW_INDEX_2));
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2], 1, true), Verdict::Skip(refusal::DRAW_PREDICATED));
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2], 2, false), Verdict::SkipDetail(refusal::DRAW_INSTANCES, 2));
    assert_eq!(r.holes.0.len(), 3);
    // A draw of no vertices records nothing and is no hole.
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[0, 2], 1, false), Verdict::Done);
    assert_eq!(r.holes.0.len(), 3);
    assert!(r.take().is_empty());
}

#[test]
fn a_stage_that_does_not_prepare_is_named() {
    let mut r = rig();
    *r.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::STAGE_PREPARE_FAILED));
}

#[test]
fn bindings_this_lane_does_not_bind_refuse_by_name() {
    for (kind, name) in [(BindingKind::Gds, refusal::BINDING_KIND), (BindingKind::CompareSampler(0), refusal::COMPARE_SAMPLER), (BindingKind::ImageArray(0), refusal::BINDING_KIND)] {
        let mut r = rig();
        let vs = io(0xaa, vec![bind(0, kind)], vec![]);
        *r.script.borrow_mut() = Some(Ok((vs, Some(io(0xbb, vec![], vec![])))));
        assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(name), "{kind:?}");
    }
    let mut r = rig();
    let mut vs = io(0xaa, vec![], vec![]);
    vs.address_mode = true;
    *r.script.borrow_mut() = Some(Ok((vs, Some(io(0xbb, vec![], vec![])))));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::ADDRESS_MODE));
}

#[test]
fn the_store_must_name_every_resource_the_translation_binds() {
    let mut r = rig();
    let (vs, ps, mut named) = textured(0x1000, 0x10_0100);
    named.retain(|(s, _)| *s == GfxStage::Vertex);
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::STORE_BINDINGS_DIFFER));
    // A store pair with no pixel stage for a draw that has one.
    let (vs, ps, named) = textured(0x1000, 0x10_0100);
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, false)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::STORE_BINDINGS_DIFFER));
}

#[test]
fn an_arena_gap_names_the_hole_and_unbounded_buffers_refuse() {
    let mut r = rig();
    // Outside the arena run.
    script_textured(&mut r, 0x1000, 0x20_0000);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(hole::ARENA_GAP));
    assert!(!r.lane.is_open());
    // A V# with no range check.
    let vs = io(0xaa, vec![bind(1, BindingKind::Buffer(0))], vec![Resolved::Global(0x10_0100, None)]);
    *r.script.borrow_mut() = Some(Ok((vs, Some(io(0xbb, vec![], vec![])))));
    r.store = Store(Ok(program(vec![named(GfxStage::Vertex, 0, BindKind::Buffer)], true)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::BUFFER_UNBOUNDED));
}

#[test]
fn a_texture_that_is_the_draws_own_target_refuses() {
    let mut r = rig();
    // The texture's image is the colour target's: base 0x10d0980000 >> 8.
    script_textured(&mut r, 0x10d09800, 0x10_0100);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::TEXTURE_IS_TARGET));
}

#[test]
fn a_depth_only_draw_has_no_colour_attachment_and_no_pixel_stage() {
    let mut r = rig();
    let vs = io(0xaa, vec![bind(1, BindingKind::SgprData)], vec![]);
    *r.script.borrow_mut() = Some(Ok((vs, None)));
    r.store = Store(Ok(program(vec![], false)));
    let mut regs = regs_with(0x10d0980000);
    // No colour; D32 + depth test and write at 0x1102590000, 1024x512.
    set(&mut regs, 0x28238, 0);
    set(&mut regs, 0x28040, 3);
    set(&mut regs, 0x28800, 2 | 4 | (1 << 4));
    set(&mut regs, 0x2801C, (511 << 16) | 1023);
    set(&mut regs, 0x28048, (0x1102590000u64 >> 8) as u32);
    set(&mut regs, 0x28068, (0x1102590000u64 >> 40) as u32);
    set(&mut regs, 0x2840C, 0x3F);
    for (a, v) in [(0x2843C, 512.0f32), (0x28440, 512.0), (0x28444, 256.0), (0x28448, 256.0)] {
        set(&mut regs, a, v.to_bits());
    }
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    assert!(log.iter().any(|l| l.starts_with("begin cb1 1024x512 colors[] depth Some(")), "{log:#?}");
    assert!(log.iter().any(|l| l == "use image 285366528 Depth { write: true }"), "{log:#?}");
    assert!(log.iter().any(|l| l == "shaders 11 None"), "{log:#?}");
}

// ---------------------------------------------------------------------------------------------
// State from the registers
// ---------------------------------------------------------------------------------------------

fn state(regs: &Regs, pixel_mrt: u32) -> Result<EmitState, &'static str> {
    let sel = ColorSelect::of(regs, pixel_mrt);
    let (t, facts) = targets::decode(regs, sel)?;
    state_of(regs, &t, &facts, sel)
}

#[test]
fn the_viewport_is_the_transform_and_the_scissor_the_intersection() {
    let regs = regs_with(0x10d0980000);
    let s = state(&regs, 1).unwrap();
    let v = vk::Viewport::from(s.viewport);
    assert_eq!((v.x, v.y, v.width, v.height, v.min_depth, v.max_depth), (0.0, 0.0, 3840.0, 2160.0, 0.0, 1.0));
    assert_eq!((s.scissor.offset.x, s.scissor.offset.y, s.scissor.extent.width, s.scissor.extent.height), (0, 0, 3840, 2160));
    assert_eq!(s.topology, vk::PrimitiveTopology::TRIANGLE_LIST);
    assert_eq!(s.color_count, 1);
    assert_eq!(s.colors[0].write_mask, vk::ColorComponentFlags::from_raw(0xF));
    assert!(!s.colors[0].enable && !s.depth_test && !s.rasterizer_discard);
    assert_eq!(s.blend_constants, Some([0; 4]));
}

#[test]
fn blend_comes_from_the_blend_control_through_the_native_table() {
    let mut regs = regs_with(0x10d0980000);
    // Enable, src alpha / one minus src alpha, add; separate alpha: one / zero.
    let control = (1 << 30) | (1 << 29) | 4 | (5 << 8) | (1 << 16) | (0 << 24);
    set(&mut regs, 0x28780, control);
    let s = state(&regs, 1).unwrap();
    let b = s.colors[0];
    assert!(b.enable);
    assert_eq!(b.color, (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendOp::ADD));
    assert_eq!(b.alpha, (vk::BlendFactor::ONE, vk::BlendFactor::ZERO, vk::BlendOp::ADD));
    // BOTH_SRC_ALPHA has no Vulkan factor.
    set(&mut regs, 0x28780, (1 << 30) | 11);
    assert_eq!(state(&regs, 1), Err(refusal::BLEND_UNSUPPORTED).map(|_: ()| unreachable!()));
}

#[test]
fn what_the_registers_cannot_prove_refuses_by_name() {
    let base = regs_with(0x10d0980000);
    let expect = |f: &dyn Fn(&mut Regs), name: &'static str| {
        let mut r = base.clone();
        f(&mut r);
        assert_eq!(state(&r, 1).err(), Some(name));
    };
    expect(&|r| { r.set(Space::Uc, 0x242, 7); }, refusal::RECT_LIST);
    expect(&|r| { r.set(Space::Uc, 0x242, 0x11); }, refusal::RECT_LIST);
    expect(&|r| { r.set(Space::Uc, 0x242, 20); }, refusal::PRIMITIVE_UNSUPPORTED);
    // The transform is off: the old core falls back to the render area; native names it.
    expect(&|r| set(r, 0x2840C, 0), refusal::VIEWPORT_TRANSFORM_OFF);
    expect(&|r| set(r, 0x28814, 1 << 3), refusal::POLYGON_MODE);
    // The dual mode with a back type of lines is not the fill the pipeline draws.
    expect(&|r| set(r, 0x28814, (1 << 3) | (2 << 5) | (1 << 8)), refusal::POLYGON_MODE);
    // The dual mode with triangles for both faces (the title frame's 0x1000248) is the fill.
    let mut dual = base.clone();
    set(&mut dual, 0x28814, (1 << 3) | (2 << 5) | (2 << 8));
    assert!(state(&dual, 1).is_ok());
    expect(&|r| set(r, 0x28C38, 0xFFFF), refusal::SAMPLE_MASK);
    // A raster op other than COPY (0xCC).
    expect(&|r| set(r, 0x28808, 0x00880010), refusal::LOGIC_OP);
}

#[test]
fn raster_kill_discards_and_depth_tests_follow_the_registers() {
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28810, 1 << 22);
    assert!(state(&regs, 1).unwrap().rasterizer_discard);
    set(&mut regs, 0x28810, 0);
    // Depth: D16, test + write, GREATER_OR_EQUAL (6), reversed Z.
    set(&mut regs, 0x28040, 1);
    set(&mut regs, 0x2801C, (2159 << 16) | 3839);
    set(&mut regs, 0x28800, 2 | 4 | (6 << 4));
    let s = state(&regs, 1).unwrap();
    assert!(s.depth_test && s.depth_write);
    assert_eq!(s.depth_compare, vk::CompareOp::GREATER_OR_EQUAL);
    // Culling: back faces, clockwise front.
    set(&mut regs, 0x28814, 2 | 4);
    let s = state(&regs, 1).unwrap();
    assert_eq!((s.cull, s.front), (vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE));
}

#[test]
fn the_scissor_outside_the_target_draws_no_pixel() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28204, (500 << 16) | 500);
    set(&mut regs, 0x28208, (500 << 16) | 500);
    // An empty rectangle is unprogrammed (ignored): the whole target.
    assert_eq!(state(&regs, 1).unwrap().scissor.extent.width, 3840);
    // A scissor wholly right of the target: nothing to draw, nothing recorded, no hole.
    set(&mut regs, 0x28204, (10 << 16) | 5000);
    set(&mut regs, 0x28208, (20 << 16) | 6000);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.take().is_empty() && r.holes.0.is_empty());
}

/// The registers of the title's HTILE decompress draws: DB_RENDER_CONTROL 0x60, no depth test, no colour, no export.
fn decompress_regs() -> Regs {
    let mut r = regs_with(0x10d0980000);
    set(&mut r, 0x28000, 0x60);
    set(&mut r, 0x28800, 0);
    set(&mut r, 0x28808, 0x00CC0000);
    set(&mut r, 0x28238, 0);
    set(&mut r, 0x28714, 0);
    r
}

/// The title's resummarize draw: DB_RENDER_CONTROL 0x10, depth test ALWAYS with the write off, a depth plane and no stencil plane.
fn resummarize_regs() -> Regs {
    let mut r = regs_with(0x10d0980000);
    set(&mut r, 0x28000, 0x10);
    set(&mut r, 0x28040, 3);
    set(&mut r, 0x28044, 0);
    set(&mut r, 0x28800, 0x7007f3);
    set(&mut r, 0x28714, 0);
    r
}

#[test]
fn a_draw_that_writes_nothing_is_inert_and_draws_no_pixel_and_asks_no_store() {
    for regs in [decompress_regs(), resummarize_regs()] {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.store = Store(Err(hole::STORE_MISS));
        assert_eq!(r.auto(&regs), Verdict::Done);
        assert!(r.take().is_empty() && r.holes.0.is_empty());
        let (vs, ps, _) = textured(0x1000, 0x10_0100);
        assert!(inert(&regs, &[&vs, ps.as_ref().unwrap()]));
        assert!(inert(&regs, &[&vs]));
    }
}

#[test]
fn a_draw_with_any_effect_is_not_inert() {
    let (vs, ps, _) = textured(0x1000, 0x10_0100);
    let ps = ps.unwrap();
    let base = decompress_regs();
    assert!(inert(&base, &[&vs, &ps]));
    // A stage that stores to a resource, or reads through the page table.
    let mut writes = ps.clone();
    writes.written[0] = true;
    assert!(!inert(&base, &[&vs, &writes]));
    let mut marks = ps.clone();
    marks.address_mode = true;
    assert!(!inert(&base, &[&vs, &marks]));
    // DB_RENDER_CONTROL bits outside 4 to 6: a clear (0, 1), a copy, DECOMPRESS_ENABLE (12).
    for bit in [0x1, 0x2, 0x4, 0x8, 0x1000, 0x80] {
        let mut regs = decompress_regs();
        set(&mut regs, 0x28000, 0x60 | bit);
        assert!(!inert(&regs, &[&vs, &ps]), "DB_RENDER_CONTROL {bit:#x}");
    }
    // A colour channel: the ordinary draw (CB_NORMAL, masks 0xF, col_format 4), and CB modes other than 0 and 1.
    assert!(!inert(&regs_with(0x10d0980000), &[&vs, &ps]));
    let mut regs = decompress_regs();
    set(&mut regs, 0x28808, 0x00CC0000 | (2 << 4));
    assert!(!inert(&regs, &[&vs, &ps]));
    // CB_NORMAL with a slot written, and with none written.
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28238, 0);
    assert!(inert(&regs, &[&vs, &ps]));
    set(&mut regs, 0x28238, 0x10);
    set(&mut regs, 0x2823C, 0x10);
    set(&mut regs, 0x28714, 0x40);
    assert!(!inert(&regs, &[&vs, &ps]));
    // A depth write, a stencil write, streamout.
    let mut regs = resummarize_regs();
    set(&mut regs, 0x28800, 0x7007f3 | 4);
    assert!(!inert(&regs, &[&vs, &ps]));
    let mut regs = resummarize_regs();
    set(&mut regs, 0x28044, 1);
    set(&mut regs, 0x2842C, 0x00_0000_07);
    set(&mut regs, 0x28430, 0x00FF_0000);
    assert!(!inert(&regs, &[&vs, &ps]));
    let mut regs = decompress_regs();
    set(&mut regs, 0x28B94, 1);
    assert!(!inert(&regs, &[&vs, &ps]));
}

#[test]
fn compare_samples_are_not_plain() {
    // AMD's driver sets trunc_coord only when the compare function is Never: a compare use proves nothing for it.
    for n in ["image_sample", "image_sample_l", "image_sample_lz", "image_sample_b", "image_sample_d", "image_sample_cl", "image_sample_cd", "image_sample_cd_cl", "image_sample_b_o", "image_sample_cl_o", "image_sample_d_g16"] {
        assert!(is_plain_sample(n), "{n}");
    }
    for n in ["image_sample_c", "image_sample_c_l", "image_sample_c_lz", "image_sample_c_cl", "image_sample_c_d", "image_sample_c_b_o", "image_sample_c_cd", "image_sample_c_lz_o", "image_sample_c_d_g16"] {
        assert!(!is_plain_sample(n), "{n}");
    }
    for n in ["image_gather4", "image_load", "image_get_lod", "image_store"] {
        assert!(!is_plain_sample(n), "{n}");
    }
}

#[test]
fn a_target_counts_as_written_only_when_its_draw_was_recorded() {
    let base = 0x10d0980000;
    // Recorded: the colour target is written.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with(base)), Verdict::Done);
    assert_eq!(r.imgs.writes, [("written", base)]);
    // Refused after its target was made (the texture is the target itself): nothing recorded, so nothing written, and
    // the surface is named to the store as a refused write.
    let mut r = rig();
    script_textured(&mut r, 0x10d09800, 0x10_0100);
    assert_eq!(r.auto(&regs_with(base)), Verdict::Skip(refusal::TEXTURE_IS_TARGET));
    assert!(r.take().iter().any(|l| l.starts_with("color_target")));
    assert_eq!(r.imgs.writes, [("refused", base)]);
    // Refused before any target was made (a store miss): still named as a refused write.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.store = Store(Err("store_miss"));
    assert_eq!(r.auto(&regs_with(base)), Verdict::Skip("store_miss"));
    assert_eq!(r.imgs.writes, [("refused", base)]);
    // Not drawn at all (an inert draw or an empty scissor): no write and no refusal.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&decompress_regs()), Verdict::Done);
    assert!(r.imgs.writes.is_empty());
}

#[test]
fn a_colour_slot_with_no_channel_written_is_not_a_write() {
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(base);
    set(&mut regs, 0x28238, 0);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.imgs.writes.is_empty(), "{:?}", r.imgs.writes);
}

#[test]
fn an_ordinary_colour_draw_is_still_drawn() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    assert_eq!(count(&r.take(), "draw"), 1);
}

#[test]
fn an_export_class_the_target_does_not_have_is_refused_by_name() {
    use crate::gpu::native_pass::direct::store_id::MrtClass;
    let uint_program = |r: &mut Rig| {
        script_textured(r, 0x1000, 0x10_0100);
        let (_, _, named) = textured(0x1000, 0x10_0100);
        let mut p = (*program(named, true)).clone();
        p.mrt[0] = Some(MrtClass::Uint);
        r.store = Store(Ok(Arc::new(p)));
    };
    // Slot 0 is R16G16_SFLOAT in `regs_with`: a uint export does not fit it.
    let mut r = rig();
    uint_program(&mut r);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip("mrt_class_mismatch"));
    assert!(!r.lane.is_open());
    // COLOR_32 (format 4) with NUMBER_TYPE 4 (UINT) is R32_UINT: it fits.
    let mut r = rig();
    uint_program(&mut r);
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28C70, (4 << 2) | (4 << 8));
    assert_eq!(r.auto(&regs), Verdict::Done);
    // A slot the store does not export is not checked.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
}

#[allow(dead_code)]
fn _uses(_: &dyn HoleSink, _: &dyn Fn(&str) -> &'static str) {
    let _ = cs_refusal::STORE_MISS;
}

// ---------------------------------------------------------------------------------------------
// Frame-start holes of a target: named when a draw reads the target's old contents
// ---------------------------------------------------------------------------------------------

/// Colour 0 blends with the usual alpha equation.
fn blend_on(r: &mut Regs) {
    // COLOR_SRCBLEND 4 (src alpha), COLOR_COMB_FCN 0 (add), COLOR_DESTBLEND 5 (one minus src alpha); bit 30 enables.
    set(r, 0x28780, 4 | (5 << 8) | (1 << 30));
}

fn start_names(r: &Rig, base: u64) -> Vec<String> {
    r.holes.0.iter().filter(|h| h.addr == base && h.at.is_none()).map(|h| h.name.clone()).collect()
}

#[test]
fn a_blending_draw_names_the_start_holes_of_its_target_and_is_refused() {
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write"), (base, "target_dcc")];
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
    // Each start hole is named with the surface's whole area, and the draw's own hole is there too.
    assert_eq!(start_names(&r, base), ["read_before_write", "target_dcc"]);
    assert!(r.holes.0.iter().any(|h| h.name == hole::READ_BEFORE_WRITE && h.at.is_some()));
    assert_eq!(r.holes.0.iter().find(|h| h.name == "target_dcc").unwrap().area, Some(Area { surface: base, x: 0, y: 0, w: 3840, h: 2160 }));
    // Nothing was recorded for it, and the target is named as a refused write.
    assert_eq!(r.imgs.writes, [("refused", base)]);
    assert_eq!(count(&r.take(), "draw "), 0);
}

#[test]
fn a_draw_that_overwrites_its_target_names_nothing_and_a_partial_write_mask_reads() {
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write")];
    // Blend off, every channel of RG16F written: the old contents are not read.
    assert_eq!(r.auto(&regs_with(base)), Verdict::Done);
    assert!(r.holes.0.is_empty());
    // Only red written: green keeps the old value, which is read.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write")];
    let mut regs = regs_with(base);
    set(&mut regs, 0x28238, 0x1);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
    assert_eq!(start_names(&r, base), ["read_before_write"]);
    // A target with no start holes (proven contents): a reading draw is not refused.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.holes.0.is_empty());
}

#[test]
fn a_reading_draw_inside_what_an_earlier_draw_overwrote_is_not_refused() {
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write")];
    // The first draw overwrites the whole target (scissor: the viewport), the second blends inside it.
    assert_eq!(r.auto(&regs_with(base)), Verdict::Done);
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    set(&mut regs, 0x28204, (50 << 16) | 100);
    set(&mut regs, 0x28208, (90 << 16) | 300);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.holes.0.is_empty());
    // Another slice of the surface (the view word differs) was not overwritten: refused.
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    set(&mut regs, 0x28C6C, 1 << 13 | 1);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
}

#[test]
fn an_earlier_overwrite_of_a_smaller_scissor_does_not_cover() {
    let base = 0x10d0980000;
    // The first draw overwrote x 0..100, y 0..100 only: a blend over the whole target is refused.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write")];
    let mut regs = regs_with(base);
    set(&mut regs, 0x28204, 0);
    set(&mut regs, 0x28208, (100 << 16) | 100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
    // The same blend inside that scissor is covered.
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    set(&mut regs, 0x28204, (10 << 16) | 10);
    set(&mut regs, 0x28208, (20 << 16) | 20);
    assert_eq!(r.auto(&regs), Verdict::Done);
}

#[test]
fn the_frame_start_clears_what_was_overwritten_and_named() {
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write")];
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
    // The surface's start hole is named once in the frame, though two draws were refused.
    assert_eq!(start_names(&r, base), ["read_before_write"]);
    r.lane.begin_frame();
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
    assert_eq!(start_names(&r, base), ["read_before_write", "read_before_write"]);
    // An overwrite recorded before the frame start no longer covers.
    r.lane.begin_frame();
    r.holes.0.clear();
    assert_eq!(r.auto(&regs_with(base)), Verdict::Done);
    r.lane.begin_frame();
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
}

/// D32 at 0x1102590000 (with the stencil plane bound when `stencil`), 3840x2160, over the colour draw of `regs_with`.
fn depth_regs(base: u64, stencil: bool) -> Regs {
    let mut r = regs_with(0x10d0980000);
    set(&mut r, 0x28040, 3);
    set(&mut r, 0x28044, stencil as u32);
    set(&mut r, 0x2801C, ((2160 - 1) << 16) | (3840 - 1));
    set(&mut r, 0x28048, (base >> 8) as u32);
    set(&mut r, 0x28068, (base >> 40) as u32);
    r
}

/// DB_DEPTH_CONTROL: depth test and write (bits 1 and 2) with compare `zfunc` (bits 4 to 6).
fn zctl(zfunc: u32) -> u32 {
    2 | 4 | (zfunc << 4)
}

#[test]
fn a_depth_test_reads_the_depth_plane_and_names_its_holes_but_not_the_stencil_plane() {
    let (cbase, dbase) = (0x10d0980000, 0x1102590000);
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(dbase, "target_depth"), (dbase, "target_htile"), (dbase, "target_stencil")];
    let mut regs = depth_regs(dbase, true);
    set(&mut regs, 0x28800, zctl(1));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
    assert_eq!(start_names(&r, dbase), ["target_depth", "target_htile"]);
    // The colour target has no holes: it names nothing.
    assert!(start_names(&r, cbase).is_empty());
}

#[test]
fn a_depth_write_under_always_overwrites_the_depth_plane_and_covers_a_later_test() {
    let dbase = 0x1102590000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(dbase, "target_depth"), (dbase, "target_htile")];
    // ALWAYS passes whatever the buffer holds: no read, nothing named.
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(7));
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.holes.0.is_empty());
    // A LESS test over the plane it overwrote is not refused; a depth bounds test is a read of the same plane.
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(1));
    assert_eq!(r.auto(&regs), Verdict::Done);
    // Another view (slice) of the depth surface: refused.
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(1));
    set(&mut regs, 0x28008, (1 << 13) | 1);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
    // Depth bounds on with ALWAYS: the stored depth is compared, a read, on a surface nothing overwrote.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(dbase, "target_depth")];
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(7) | (1 << 3));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
}

#[test]
fn a_stencil_test_reads_the_stencil_plane_unless_every_operation_writes_a_value_of_its_own() {
    let dbase = 0x1102590000;
    // Stencil on (bit 0), depth off, compare ALWAYS (STENCILFUNC bits 8 to 10), write mask 0xFF (STENCILREFMASK 23:16).
    let regs_of = |ops: u32, mask: u32| {
        let mut regs = depth_regs(dbase, true);
        set(&mut regs, 0x28800, 1 | (7 << 8));
        set(&mut regs, 0x2842C, ops);
        set(&mut regs, 0x28430, mask << 16);
        regs
    };
    let start = vec![(dbase, "target_stencil"), (dbase, "target_depth"), (dbase, "target_htile")];
    // REPLACE (3) on fail, pass and depth fail: the old stencil is not read.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = start.clone();
    assert_eq!(r.auto(&regs_of(0x333, 0xFF)), Verdict::Done);
    assert!(r.holes.0.is_empty());
    // A write mask of less than eight bits keeps old bits: read; the depth plane is not.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = start.clone();
    assert_eq!(r.auto(&regs_of(0x333, 0x0F)), Verdict::Skip(refusal::TARGET_READ));
    assert_eq!(start_names(&r, dbase), ["target_stencil", "target_htile"]);
    // INVERT (7) on pass reads the old value, whatever the mask.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = start.clone();
    assert_eq!(r.auto(&regs_of(0x373, 0xFF)), Verdict::Skip(refusal::TARGET_READ));
}

#[test]
fn a_surface_without_start_holes_is_never_refused() {
    let dbase = 0x1102590000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(1));
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.holes.0.is_empty());
}

// The pure decision.

#[test]
fn the_channels_of_a_colour_format() {
    use reads::format_channels as ch;
    assert_eq!((ch(vk::Format::R8_UNORM), ch(vk::Format::R32_SFLOAT)), (1, 1));
    assert_eq!((ch(vk::Format::R16G16_SFLOAT), ch(vk::Format::R8G8_UNORM)), (3, 3));
    assert_eq!((ch(vk::Format::B10G11R11_UFLOAT_PACK32), ch(vk::Format::B5G6R5_UNORM_PACK16)), (7, 7));
    assert_eq!((ch(vk::Format::R8G8B8A8_UNORM), ch(vk::Format::B8G8R8A8_SRGB), ch(vk::Format::A2B10G10R10_UNORM_PACK32)), (15, 15, 15));
}

#[test]
fn plane_names_split_the_two_planes_of_a_depth_surface() {
    let all = || ["target_depth", "target_stencil", "target_htile", "read_before_write"].map(String::from);
    assert_eq!(reads::plane_names(all(), false), ["target_depth", "target_htile", "read_before_write"]);
    assert_eq!(reads::plane_names(all(), true), ["target_stencil", "target_htile", "read_before_write"]);
}

#[test]
fn what_an_earlier_overwrite_covers() {
    use reads::{Plane, Wrote};
    let mut w = Wrote::default();
    w.add(0x100, Plane::Color, 0, (0, 0, 100, 50));
    assert!(w.covers(0x100, Plane::Color, 0, (10, 10, 100, 50)));
    assert!(!w.covers(0x100, Plane::Color, 0, (10, 10, 101, 50)));
    // Another surface, plane or view is not covered; an empty rectangle is.
    assert!(!w.covers(0x200, Plane::Color, 0, (0, 0, 1, 1)));
    assert!(!w.covers(0x100, Plane::Depth, 0, (0, 0, 1, 1)));
    assert!(!w.covers(0x100, Plane::Color, 7, (0, 0, 1, 1)));
    assert!(w.covers(0x300, Plane::Color, 0, (5, 5, 5, 9)));
    // Two halves do not make a whole: one rectangle must hold it all.
    w.add(0x100, Plane::Color, 0, (100, 0, 200, 50));
    assert!(!w.covers(0x100, Plane::Color, 0, (0, 0, 200, 50)));
    w.clear();
    assert!(!w.covers(0x100, Plane::Color, 0, (0, 0, 1, 1)));
}

#[test]
fn a_draw_whose_test_can_discard_pixels_overwrites_nothing() {
    let (cbase, dbase) = (0x10d0980000, 0x1102590000);
    // Colour written whole under a depth test of LESS: pixels failing the test keep their old colour, so it covers nothing.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(cbase, "read_before_write")];
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(1));
    assert_eq!(r.auto(&regs), Verdict::Done);
    let mut blend = regs_with(cbase);
    blend_on(&mut blend);
    assert_eq!(r.auto(&blend), Verdict::Skip(refusal::TARGET_READ));
    // The same draw under ALWAYS discards nothing: it overwrites, and the blend after it is covered.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(cbase, "read_before_write")];
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(7));
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(r.auto(&blend), Verdict::Done);
}
