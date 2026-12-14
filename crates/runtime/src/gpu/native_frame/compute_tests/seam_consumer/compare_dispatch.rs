//! Dispatch-level tests of the comparing sampler of a compute dispatch (`compute/compare.rs`), through the fake rig of
//! `seam_consumer` (a real program decoded and analysed, a made-up store of the lowering's rows, fake image store and device): the
//! whole `SeamCompute::dispatch` of a program that samples with a depth comparison, in each layout the sampler can be bound in (a fixed
//! descriptor slot, a bindless bind row, a pair row of an image pair, a pair row of an image table), and the named refusals, each also
//! for an image table whose entries a shader of the frame wrote (`TableRead::Device`: every entry is a job of the resolver, no T# is
//! bound by the CPU).
//!
//! Rules the tests state (primary sources):
//! * RDNA2 ISA 8.2.7, Table 46 (S# DEPTH_COMPARE_FUNC, word 0 bits 14:12): 0 never, 1 less, 2 equal, 3 less or equal, 4 greater, 5 not
//!   equal, 6 greater or equal, 7 always; the sampler of the comparing row is made with Vulkan `compareEnable` and that `compareOp`.
//! * Vulkan, textures chapter, "Depth Compare Operation" and VUID-vkCmdDispatch-None-06479: a sampler with `compareEnable` is used
//!   with a view whose format has `SAMPLED_IMAGE_DEPTH_COMPARISON`, so a view the CPU cannot see (a T# a shader of the frame wrote),
//!   or one the dispatch also stores to, is refused by name.
//!
//! Per-dispatch cost of what is tested: one cached sampler lookup per comparing row and a few compares per compare pair (`compare.rs`);
//! the device does no work beyond the comparison sample.

use super::*;
use crate::gpu::native_frame::bindless::Purpose;
use crate::gpu::native_frame::draw::refusal as dref;
use crate::gpu::native_frame::issue::seam::ImageUses;
use crate::gpu::native_frame::resolve::Kind;
use crate::gpu::native_frame::ring::Notes;
use crate::gpu::native_pass::rres_sampler as rs;
use rdna::analysis::ResKind;
use rdna::translate as tr;

const CAPS: rs::SamplerCaps = rs::SamplerCaps { mirror_once: true, max_lod_bias: 15.0, max_anisotropy: 16.0, anisotropy: true, non_seamless: false };

/// RDNA2 ISA 8.2.7 Table 46, by DEPTH_COMPARE_FUNC value.
const OPS: [vk::CompareOp; 8] = [
    vk::CompareOp::NEVER,
    vk::CompareOp::LESS,
    vk::CompareOp::EQUAL,
    vk::CompareOp::LESS_OR_EQUAL,
    vk::CompareOp::GREATER,
    vk::CompareOp::NOT_EQUAL,
    vk::CompareOp::GREATER_OR_EQUAL,
    vk::CompareOp::ALWAYS,
];

/// The descriptors of the dispatch, in the arena: the T#s (32 bytes each) from here, the S# at +0x40, the V# at +0x50, the entries of an
/// image table at +0x100.
const DESC: u64 = TABLE + 0x400;
/// The lowering's name of the comparing row of a sampler (`recipe::dispatch_slots`).
const COMPARE_ROW: &str = "compare_sampler";
const GPU_RESOLVED: &str = "compare_sampler_gpu_resolved";
const VIEW_UNRESOLVED: &str = "compare_sampler_view_unresolved";
const IMAGE_WRITTEN: &str = "compare_sampler_image_written";

/// An S# of trilinear wrap sampling with DEPTH_COMPARE_FUNC `func` (word 0 bits 14:12).
fn ssharp(func: u32) -> [u32; 4] {
    [func << 12, 2048 << 12, (2 << 26) | (1 << 22) | (1 << 20), 0]
}

/// A T# of image `k`: 2D (9), R32_SFLOAT (22), DST_SEL_X R (4), a base of its own.
fn tsharp(k: u32) -> [u32; 8] {
    [0x1000 + k, 22 << 20, 0, (9 << 28) | 4, 0, 0, 0, 0]
}

/// A T# of entry `k` of an image table with the R8_UNORM format.
fn entry(k: u32) -> [u32; 8] {
    [0x1000 + k, 1 << 20, 0, (9 << 28) | 4, 0, 0, 0, 0]
}

/// What the fake image store was asked to make a sampler of.
#[derive(Clone, Debug, PartialEq)]
enum Made {
    /// `ImageStore::sampler`: the plain form, as the lane always made it.
    Plain([u32; 4]),
    /// `ImageStore::sampler_compare`: the S# words, the compare flag, the border colour mapping.
    Compare([u32; 4], bool, Option<(u16, bool)>),
}

/// An image store of a made-up device that depth-compares D32 and gives every T# a depth view of its own. A sampler asked for twice with
/// the same arguments is the same object (the real store caches).
#[derive(Default)]
struct CmpStore {
    depth_formats: Vec<vk::Format>,
    sampled_plane: Option<(vk::Format, vk::ImageAspectFlags)>,
    made: Vec<Made>,
    /// The whole `SampleUses` of each `sampler_compare` call, in order.
    uses: Vec<rs::SampleUses>,
    /// The T# of each image read and whether the program compares through it (`ImageUses::compared`).
    reads: Vec<([u32; 8], bool)>,
}

impl CmpStore {
    fn device() -> CmpStore {
        CmpStore { depth_formats: vec![vk::Format::D32_SFLOAT], ..Default::default() }
    }

    fn make(&mut self, m: Made) -> vk::Sampler {
        let k = match self.made.iter().position(|x| *x == m) {
            Some(k) => k,
            None => {
                self.made.push(m);
                self.made.len() - 1
            }
        };
        vk::Sampler::from_raw(300 + k as u64)
    }

    fn made_as(&self, s: vk::Sampler) -> &Made {
        &self.made[(s.as_raw() - 300) as usize]
    }

    /// The Vulkan `compareOp` of a sampler this store made, when it has `compareEnable` (made by `rres_sampler::create_info`, as the real store does).
    fn compare_op(&self, s: vk::Sampler) -> Option<vk::CompareOp> {
        match self.made_as(s) {
            Made::Compare(words, true, _) => {
                let ci = rs::create_info(&rs::decode(*words, true, CAPS).unwrap());
                assert_eq!(ci.compare_enable, vk::TRUE);
                Some(ci.compare_op)
            }
            _ => None,
        }
    }

    fn plain_handles(&self) -> Vec<vk::Sampler> {
        (0..self.made.len()).filter(|&k| matches!(self.made[k], Made::Plain(_))).map(|k| vk::Sampler::from_raw(300 + k as u64)).collect()
    }

    fn compare_handles(&self) -> Vec<vk::Sampler> {
        (0..self.made.len()).filter(|&k| matches!(self.made[k], Made::Compare(_, true, _))).map(|k| vk::Sampler::from_raw(300 + k as u64)).collect()
    }
}

impl ImageStore for CmpStore {
    fn texture(&mut self, _io: &mut Io<'_>, t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
        let (format, aspect) = self.sampled_plane.unwrap_or((vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH));
        Ok(Surface {
            base: u64::from(t[0]) << 8,
            image: vk::Image::from_raw(u64::from(t[0])),
            view: vk::ImageView::from_raw(u64::from(t[0]) + 0x100),
            format,
            extent: vk::Extent3D { width: 4, height: 4, depth: 1 },
            aspect,
            image_aspect: aspect,
        })
    }
    fn texture_used(&mut self, io: &mut Io<'_>, t: &[u32; 8], write: bool, uses: ImageUses) -> Result<Surface, &'static str> {
        self.reads.push((*t, uses.compared));
        self.texture(io, t, write)
    }
    fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn sampler(&mut self, s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
        Ok(self.make(Made::Plain(*s)))
    }
    fn sampler_compare(&mut self, s: &[u32; 4], compare: bool, uses: rs::SampleUses) -> Result<vk::Sampler, &'static str> {
        self.uses.push(uses);
        Ok(self.make(Made::Compare(*s, compare, uses.border_dst_sel)))
    }
    fn depth_compare_format(&mut self, format: vk::Format) -> bool {
        self.depth_formats.contains(&format)
    }
    fn written(&self, _base: u64) -> Option<Surface> {
        None
    }
}

// ---- programs --------------------------------------------------------------------------------------------------------------

fn op(table: &[(u16, &str)], n: &str) -> u32 {
    table.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap_or_else(|| panic!("{n}")).0 as u32
}

/// An SMEM load of `dwords` (1, 2, 4, 8) into s[`sdst`..] from the pointer in s[`sbase`..] plus the immediate `offset`.
fn smem(dwords: u32, sdst: u32, sbase: u32, offset: u32) -> [u32; 2] {
    let o = match dwords {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        _ => panic!("{dwords}"),
    };
    [0xf400_0000 | (o << 18) | (sdst << 6) | (sbase / 2), 0xfa00_0000 | offset]
}

/// `image_sample`, `image_sample_c` or `image_store`: 2D, dmask 1, address v[0:2], data v`vdata`, T# s[`rsrc`..], S# s[`samp`..].
fn mimg(name: &str, vdata: u32, rsrc: u32, samp: u32) -> [u32; 2] {
    use rdna::tables::MIMG;
    [(0x3C << 26) | (op(MIMG, name) << 18) | (1 << 8) | (1 << 3), (vdata << 8) | ((rsrc / 4) << 16) | ((samp / 4) << 21)]
}

/// `buffer_store_dword v4, v0, s[`rsrc`..]` (the program's one output).
fn store_dword(rsrc: u32) -> [u32; 2] {
    use rdna::tables::MUBUF;
    [(0x38 << 26) | (op(MUBUF, "buffer_store_dword") << 18) | (1 << 13), (4 << 8) | ((rsrc / 4) << 16) | (0x80 << 24)]
}

const WAIT: u32 = 0xbf8c_c07f;
const END: u32 = 0xBF81_0000;

struct Prog {
    words: Vec<u32>,
    p: u64,
    rsrc2: u32,
    user_sgprs: u16,
    /// Each sample instruction: the image number of its T# (0, 1) and whether it compares.
    samples: Vec<(usize, bool)>,
    /// The image-table form: the T# is an entry of a table, not an image of its own.
    table: bool,
}

/// Loads the T# of each image (image k from memory at DESC + 0x20 k), the S# (DESC + 0x40) and the V# (DESC + 0x50) through the pointer in
/// s[0:1], then the samples, then (when `store`) an `image_store` through image 0, then the output.
fn make(samples: &[(usize, bool)], store: bool) -> Prog {
    let nimg = samples.iter().map(|s| s.0).max().unwrap() as u32 + 1;
    let (smp, vs) = (8 + 8 * nimg, 12 + 8 * nimg);
    let mut w: Vec<u32> = Vec::new();
    for k in 0..nimg {
        w.extend(smem(8, 8 + 8 * k, 0, 0x20 * k));
    }
    w.extend(smem(4, smp, 0, 0x40));
    w.extend(smem(4, vs, 0, 0x50));
    w.push(WAIT);
    for (j, &(img, compare)) in samples.iter().enumerate() {
        w.extend(mimg(if compare { "image_sample_c" } else { "image_sample" }, 4 + j as u32, 8 + 8 * img as u32, smp));
    }
    if store {
        w.extend(mimg("image_store", 4, 8, 0));
    }
    w.extend(store_dword(vs));
    w.push(END);
    prog_of(w, samples, false, RSRC2)
}

fn build(samples: &[(usize, bool)]) -> Prog {
    make(samples, false)
}

/// The same with an `image_store` through image 0.
fn build_stored(samples: &[(usize, bool)]) -> Prog {
    make(samples, true)
}

/// The image-table form (`table_program`): the entry is picked at run time among four of the table the pointer s[0:1] holds, the S# and
/// V# come through the pointer in s[4:5]; every sample is of the table's entry, each with the compare flag of `compares`.
fn build_table(compares: &[bool]) -> Prog {
    let t = table_program();
    let mut w: Vec<u32> = t[..2].to_vec();
    // s_load_dwordx8 s[16:23], s[0:1], s2 (the register offset of `table_program`'s load, into another place).
    w.extend([0xf40c_0400, 0x0400_0000]);
    w.extend(smem(4, 8, 4, 0x40));
    w.extend(smem(4, 12, 4, 0x50));
    w.push(WAIT);
    for (j, &compare) in compares.iter().enumerate() {
        w.extend(mimg(if compare { "image_sample_c" } else { "image_sample" }, 4 + j as u32, 16, 8));
    }
    w.extend(store_dword(12));
    w.push(END);
    prog_of(w, &compares.iter().map(|&c| (0, c)).collect::<Vec<_>>(), true, (6 << 1) | (1 << 7))
}

fn prog_of(words: Vec<u32>, samples: &[(usize, bool)], table: bool, rsrc2: u32) -> Prog {
    Prog { p: hash_of(&words), words, rsrc2, user_sgprs: ((rsrc2 >> 1) & 0x1F) as u16, samples: samples.to_vec(), table }
}

impl Prog {
    fn plan(&self) -> (Vec<rdna::Inst>, rdna::analysis::Plan) {
        let insts = rdna::decode_program(&self.words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, self.user_sgprs, 0, false);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        (insts, plan)
    }

    /// The plan's resource of image `k` (an image table: the table), and of the sampler, from the plan's own pairing of each sample instruction.
    fn resources(&self) -> (Vec<usize>, usize) {
        let (insts, plan) = self.plan();
        let mut imgs: Vec<usize> = Vec::new();
        let mut smp = None;
        let mut order: Vec<usize> = Vec::new();
        for i in insts.iter().filter(|i| i.name().is_some_and(|n| n.starts_with("image_sample"))) {
            let (img, s) = plan.inst_res[&i.pc];
            order.push(img);
            smp = s;
        }
        assert_eq!(order.len(), self.samples.len());
        for (j, &(k, _)) in self.samples.iter().enumerate() {
            if imgs.len() <= k {
                imgs.resize(k + 1, usize::MAX);
            }
            imgs[k] = order[j];
        }
        (imgs, smp.expect("a sampler"))
    }

    fn compared(&self) -> bool {
        self.samples.iter().any(|s| s.1)
    }

    fn plain(&self) -> bool {
        self.samples.iter().any(|s| !s.1)
    }

    fn images(&self) -> u32 {
        self.samples.iter().map(|s| s.0).max().unwrap() as u32 + 1
    }
}

/// The lowering's rows for a program: the bindings, the slots, the binding count of the layout, and the sampler's rows
/// (binding, comparing). A comparing row carries the lowering's name `compare_sampler`.
struct Rows {
    bindings: Vec<CsBinding>,
    res: Vec<ResSlot>,
    count: u32,
    smp: Vec<(u32, bool)>,
}

fn class() -> NumClass {
    match rdna::format::gfx10(0).map(|f| f.num) {
        Some(rdna::format::Num::Uint) => NumClass::Uint,
        Some(rdna::format::Num::Sint) => NumClass::Sint,
        _ => NumClass::Float,
    }
}

fn rows(prog: &Prog, bindless: bool) -> Rows {
    let (_, plan) = prog.plan();
    let (imgs, smp) = prog.resources();
    let compared: Vec<usize> = prog.samples.iter().filter(|s| s.1).map(|s| imgs[s.0]).collect();
    let mut out = Rows { bindings: Vec::new(), res: Vec::new(), count: 1, smp: Vec::new() };
    // The fixed layout: binding 0 is the SGPR block, then one binding for each row in the order of the resources.
    let mut next = 1;
    let mut bind = |bindless_binding: u32, out: &mut Rows| {
        let b = if bindless { bindless_binding } else { next };
        next += 1;
        out.count += 1;
        b
    };
    for (i, r) in plan.resources.iter().enumerate() {
        let cls = if prog.table { NumClass::Float } else { class() };
        let spec = ResSpec::Image { dim: ImageDim::D2, class: cls, depth: compared.contains(&i) && !r.written };
        match r.kind {
            ResKind::Buffer => {
                let b = bind(2, &mut out);
                out.bindings.push(buffer(i as u32, r.written));
                out.res.push(slot(i as u32, b, raw_buffer()));
            }
            ResKind::Global => {
                out.bindings.push(buffer(i as u32, false));
                out.res.push(slot(i as u32, 3, ResSpec::Global));
            }
            ResKind::Image | ResKind::ImageTable => {
                let array = if r.written { tr::bindless_storage_binding(0, cls) } else { tr::bindless_sampled_binding(0, cls) };
                let b = bind(array, &mut out);
                let kind = if r.kind == ResKind::Image { BindKind::Image } else { BindKind::ImageTable };
                out.bindings.push(CsBinding { res: i as u32, kind, writes: r.written });
                out.res.push(slot(i as u32, b, spec));
            }
            ResKind::Sampler => {
                assert_eq!(i, smp);
                out.bindings.push(CsBinding { res: i as u32, kind: BindKind::Sampler, writes: false });
                for compare in [false, true] {
                    if (compare && !prog.compared()) || (!compare && !prog.plain()) {
                        continue;
                    }
                    let b = bind(tr::BINDLESS_SAMPLERS, &mut out);
                    let mut row = slot(i as u32, b, ResSpec::Buffer { format: 0, dst_sel: 0 });
                    row.unsupported = compare.then_some(COMPARE_ROW);
                    out.res.push(row);
                    out.smp.push((b, compare));
                }
            }
            _ => panic!("{:?}", r.kind),
        }
    }
    out
}

fn rig_for(prog: &Prog, bindless: bool) -> Rig {
    let mut t = rig(vec![]);
    put_program(&mut t.arena, 0x800, &prog.words);
    let r = rows(prog, bindless);
    let mut cs = program(r.bindings);
    cs.rsrc2 = prog.rsrc2;
    if bindless {
        cs.object.bindless = true;
        cs.object.addresses = true;
    }
    t.store.0.insert(prog.p, cs);
    let mut s = Slots::default();
    s.0.insert(prog.p, ComputeSlots { sgpr: 0, res: r.res, watchdog: None, bindings: if bindless { 0 } else { r.count } });
    t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
    if prog.table {
        t.ring = 0xA000_0000;
        t.notes = Some(Notes::default());
    }
    t
}

/// A rig for `prog` with its descriptors in the arena: the T# of each image `k` is `tsharp(k)`, the S# is `s`; an image table has the T#s
/// of entries 0 and 1 and nothing for 2 and 3.
fn setup(prog: &Prog, bindless: bool, s: [u32; 4]) -> (Rig, Regs) {
    let mut t = rig_for(prog, bindless);
    if !prog.table {
        for k in 0..prog.images() {
            put(&mut t.arena.bytes, DESC + 0x20 * u64::from(k), &tsharp(k));
        }
    }
    put(&mut t.arena.bytes, DESC + 0x40, &s);
    put(&mut t.arena.bytes, DESC + 0x50, &vsharp(BUFFER, 256));
    let mut r;
    if prog.table {
        put(&mut t.arena.bytes, DESC + 0x100, &entry(0));
        put(&mut t.arena.bytes, DESC + 0x120, &entry(1));
        r = regs_for(MEM + 0x800, DESC + 0x100);
        r.set(Space::Sh, REG_USER_DATA + 2, 0);
        r.set(Space::Sh, REG_USER_DATA + 4, DESC as u32);
        r.set(Space::Sh, REG_USER_DATA + 5, (DESC >> 32) as u32);
    } else {
        r = regs_for(MEM + 0x800, DESC);
    }
    r.set(Space::Sh, REG_RSRC2, prog.rsrc2);
    (t, r)
}

/// One dispatch through the replay context. `stale`: bytes of the arena a shader of the frame wrote (the walk follows them on the device).
fn go(t: &mut Rig, st: &mut CmpStore, p: u64, regs: &Regs, stale: Option<GuestRange>) -> Verdict {
    let d = direct_packet([2, 1, 1], 0);
    match stale {
        None => {
            let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, st, &t.store, &mut t.unrun);
            cx.ring = t.ring;
            cx.notes = t.notes.clone();
            t.c.dispatch(&at(), &d, p, regs, &mut cx)
        }
        Some(range) => {
            if t.ring == 0 {
                t.ring = 0x9000;
            }
            let run = std::mem::replace(&mut t.arena, memory(vec![]));
            let arena = StaleArena { run, stale: range };
            let mut cx = Ctx::replay(Io { arena: &arena, rec: &mut t.rec, holes: &mut t.holes }, st, &t.store, &mut t.unrun);
            cx.ring = t.ring;
            cx.notes = t.notes.clone();
            t.c.dispatch(&at(), &d, p, regs, &mut cx)
        }
    }
}

/// The samplers a fixed-layout dispatch pushed: (binding, how the store made it, its compareOp when it compares).
fn pushed_samplers(t: &Rig, st: &CmpStore) -> Vec<(u32, Made, Option<vk::CompareOp>)> {
    let g = t.gpu.lock();
    let (descs, _) = &g.runs[0];
    descs
        .iter()
        .filter_map(|d| match d {
            Desc::Sampler { binding, sampler } => Some((*binding, st.made_as(*sampler).clone(), st.compare_op(*sampler))),
            _ => None,
        })
        .collect()
}

/// The index the bindless table gave a sampler.
fn slot_of(t: &Rig, s: vk::Sampler) -> u32 {
    t.gpu.lock().slots[&(s.as_raw(), -1, 0)]
}

/// The name of the last hole a refused dispatch noted.
fn refused(t: &Rig) -> Option<String> {
    t.holes.0.last().map(|h| h.name.clone())
}

// ---- fixed slot ---------------------------------------------------------------------------------------------------------

#[test]
fn a_comparing_dispatch_with_fixed_slots_binds_the_comparing_sampler_with_the_compare_op_of_its_s_number() {
    let prog = build(&[(0, true)]);
    let rows = rows(&prog, false);
    assert_eq!(rows.smp.iter().map(|r| r.1).collect::<Vec<_>>(), vec![true]);
    for func in 0..8u32 {
        let words = ssharp(func);
        let (mut t, r) = setup(&prog, false, words);
        let mut st = CmpStore::device();
        let v = go(&mut t, &mut st, prog.p, &r, None);
        assert_eq!(v, Verdict::Done, "func {func}: {:?}", t.holes.0);
        // The sampler is made from the whole S# with the comparison on, and nothing else: no plain form.
        assert_eq!(st.made, vec![Made::Compare(words, true, None)], "func {func}");
        // It is the one sampler descriptor of the dispatch, at the comparing row's binding, with this function's compareOp.
        assert_eq!(pushed_samplers(&t, &st), vec![(rows.smp[0].0, Made::Compare(words, true, None), Some(OPS[func as usize]))], "func {func}");
        // The image is read as a compared use, through a depth view, in the layout of a depth read.
        assert_eq!(st.reads, vec![(tsharp(0), true)]);
        let g = t.gpu.lock();
        assert!(g.runs[0].0.iter().any(|d| matches!(d, Desc::Sampled { layout, .. } if *layout == LAYOUT_DEPTH_READ)), "{:?}", g.runs[0].0);
    }
}

#[test]
fn a_program_that_samples_with_and_without_comparison_binds_both_forms_of_its_s_number_at_their_rows() {
    let prog = build(&[(0, false), (0, true)]);
    let rows = rows(&prog, false);
    assert_eq!(rows.smp.iter().map(|r| r.1).collect::<Vec<_>>(), vec![false, true]);
    for func in 0..8u32 {
        let words = ssharp(func);
        let (mut t, r) = setup(&prog, false, words);
        let mut st = CmpStore::device();
        assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "func {func}: {:?}", t.holes.0);
        // The plain form as the lane always made it, and the comparing form with this function's compareOp.
        assert_eq!(
            pushed_samplers(&t, &st),
            vec![(rows.smp[0].0, Made::Plain(words), None), (rows.smp[1].0, Made::Compare(words, true, None), Some(OPS[func as usize]))],
            "func {func}"
        );
    }
}

#[test]
fn a_plain_sampling_dispatch_with_fixed_slots_binds_the_same_descriptors_as_before() {
    // The must-change-nothing case: no depth comparison in the code, so the plain sampler of the S#, through `ImageStore::sampler`, at the
    // plain row, and no comparing sampler asked for; the image is not a compared use.
    let prog = build(&[(0, false)]);
    let rows = rows(&prog, false);
    assert_eq!(rows.smp.iter().map(|r| r.1).collect::<Vec<_>>(), vec![false]);
    for func in [0u32, 3, 7] {
        let words = ssharp(func);
        let (mut t, r) = setup(&prog, false, words);
        let mut st = CmpStore::device();
        assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
        assert_eq!(st.made, vec![Made::Plain(words)]);
        assert_eq!(pushed_samplers(&t, &st), vec![(rows.smp[0].0, Made::Plain(words), None)]);
        assert_eq!(st.reads, vec![(tsharp(0), false)]);
    }
}

/// A z filter that is not the xy request, or a secondary LOD bias, makes the decode read what the dispatch proves of its images
/// (`rres_sampler::reads_uses`): the sampler is made after every image is bound, through the used-sampler path, with the proof that no view is
/// a volume (the z filter is then inert, `sampler_z_filter_inert`; without it `sampler_z_filter_as_xy`: the same sampler) and the perf_mod
/// of the T#; an S# that reads neither is made as before (the test above). In both layouts, one sampler object per row.
#[test]
fn a_z_filter_apart_from_the_xy_request_or_a_secondary_bias_is_made_after_the_images_with_their_proof() {
    // Linear xy and mip filters; z 1 (point) is not the xy request.
    let z = [0, 2048 << 12, (2 << 26) | (1 << 24) | (1 << 22) | (1 << 20), 0];
    // The same filters with a secondary LOD bias of +1.0 (16 sixteenths), no z filter.
    let sec = [0, 2048 << 12, (2 << 26) | (16 << 14) | (1 << 22) | (1 << 20), 0];
    for bindless in [false, true] {
        let prog = build(&[(0, false)]);
        for (words, perf_mod_of_t, want) in [(z, 0u32, None), (sec, 5, Some(5u8)), (sec, 0, Some(0)), (z, 7, None)] {
            let (mut t, r) = setup(&prog, bindless, words);
            let mut tt = tsharp(0);
            tt[5] = perf_mod_of_t << 20;
            put(&mut t.arena.bytes, DESC, &tt);
            let mut st = CmpStore::device();
            assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "bindless {bindless}: {:?}", t.holes.0);
            // One call, through the used path with the proof; the plain `sampler` of the store was not asked.
            assert_eq!(st.uses, vec![rs::SampleUses { non_volume: true, perf_mod: want, ..Default::default() }], "bindless {bindless}");
            assert!(st.plain_handles().is_empty(), "bindless {bindless}");
            if !bindless {
                let rows = rows(&prog, false);
                assert_eq!(pushed_samplers(&t, &st), vec![(rows.smp[0].0, Made::Compare(words, false, None), None)]);
            }
        }
    }
}

#[test]
fn the_view_of_a_comparing_dispatch_is_checked_by_the_draw_lanes_rules() {
    let prog = build(&[(0, true)]);
    // A device that cannot depth-compare the view's format: refused by name, nothing launched.
    let (mut t, r) = setup(&prog, false, ssharp(1));
    let mut st = CmpStore::default();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Skip(dref::COMPARE_SAMPLER_FORMAT));
    assert!(t.gpu.lock().runs.is_empty());
    // A T# whose DST_SEL_X is not R: refused by name.
    let (mut t, r) = setup(&prog, false, ssharp(1));
    let mut bad = tsharp(0);
    bad[3] = (9 << 28) | 5;
    put(&mut t.arena.bytes, DESC, &bad);
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Skip(dref::COMPARE_SAMPLER_SWIZZLE));
    assert!(t.gpu.lock().runs.is_empty());
}

// ---- bindless bind row ----------------------------------------------------------------------------------------------------

#[test]
fn a_comparing_bindless_dispatch_writes_the_comparing_samplers_index_in_the_second_dword_of_its_bind_row() {
    let prog = build(&[(0, true)]);
    let (_, plan) = prog.plan();
    let (_, smp) = prog.resources();
    let row = tr::bind_info_offset(&plan) as usize + tr::BIND_INFO_DWORDS as usize * smp;
    for func in 0..8u32 {
        let words = ssharp(func);
        let (mut t, r) = setup(&prog, true, words);
        let mut st = CmpStore::device();
        assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "func {func}: {:?}", t.holes.0);
        assert_eq!(st.made, vec![Made::Compare(words, true, None)], "func {func}");
        let handle = st.compare_handles()[0];
        assert_eq!(st.compare_op(handle), Some(OPS[func as usize]), "func {func}");
        let g = t.gpu.lock();
        // No descriptor of the program's own set for the sampler; the index is the bind row's second dword, the first (the plain form) is 0.
        assert!(g.runs[0].0.is_empty(), "{:?}", g.runs[0].0);
        let idx = g.slots[&(handle.as_raw(), -1, 0)];
        assert_ne!(idx, 0);
        assert_eq!((g.blocks[0][row], g.blocks[0][row + 1]), (0, idx), "func {func}");
        // The table was asked for the comparing form, once, under the comparing purpose.
        let asked: Vec<_> = g.requests.iter().filter(|q| matches!(q.2, Purpose::Sampler | Purpose::CompareSampler)).collect();
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0].2, Purpose::CompareSampler);
        assert_eq!(st.reads, vec![(tsharp(0), true)]);
    }
}

#[test]
fn bindless_r16_uses_the_layout_of_the_bound_image_plane() {
    let source: [u32; 8] = [0x10092600, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 0, 0];
    let view = u64::from(source[0]) + 0x100;
    for (compared, format, aspect, layout, purpose) in [
        (true, vk::Format::D16_UNORM, vk::ImageAspectFlags::DEPTH, LAYOUT_DEPTH_READ, Purpose::DepthRead),
        (false, vk::Format::R16_UNORM, vk::ImageAspectFlags::COLOR, LAYOUT_READ, Purpose::SampledReadOnly),
    ] {
        let prog = build(&[(0, compared)]);
        let (mut t, r) = setup(&prog, true, ssharp(4));
        put(&mut t.arena.bytes, DESC, &source);
        let mut st = CmpStore {
            depth_formats: vec![vk::Format::D16_UNORM],
            sampled_plane: Some((format, aspect)),
            ..Default::default()
        };
        assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
        assert_eq!(st.reads, vec![(source, compared)]);
        let g = t.gpu.lock();
        let binding = tr::bindless_sampled_binding(0, class());
        assert!(g.slots.contains_key(&(view, layout.as_raw(), binding)));
        assert!(g.requests.contains(&(binding, layout.as_raw(), purpose)));
    }
}

#[test]
fn a_bindless_program_with_both_forms_fills_both_dwords_of_the_bind_row_and_a_plain_one_only_the_first() {
    let words = ssharp(4);
    let prog = build(&[(0, false), (0, true)]);
    let (_, plan) = prog.plan();
    let (_, smp) = prog.resources();
    let row = tr::bind_info_offset(&plan) as usize + tr::BIND_INFO_DWORDS as usize * smp;
    let (mut t, r) = setup(&prog, true, words);
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
    let (plain, cmp) = (st.plain_handles()[0], st.compare_handles()[0]);
    assert_eq!(st.compare_op(cmp), Some(vk::CompareOp::GREATER));
    assert_eq!(st.compare_op(plain), None);
    {
        let g = t.gpu.lock();
        assert_eq!((g.blocks[0][row], g.blocks[0][row + 1]), (g.slots[&(plain.as_raw(), -1, 0)], g.slots[&(cmp.as_raw(), -1, 0)]));
        assert_ne!(g.blocks[0][row], g.blocks[0][row + 1]);
    }
    // The must-change-nothing case: the plain program fills the first dword only, through the plain form and the plain purpose.
    let prog = build(&[(0, false)]);
    let (_, plan) = prog.plan();
    let (_, smp) = prog.resources();
    let row = tr::bind_info_offset(&plan) as usize + tr::BIND_INFO_DWORDS as usize * smp;
    let (mut t, r) = setup(&prog, true, words);
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
    assert_eq!(st.made, vec![Made::Plain(words)]);
    let g = t.gpu.lock();
    assert_ne!(g.blocks[0][row], 0);
    assert_eq!(g.blocks[0][row + 1], 0);
    assert!(g.requests.iter().all(|q| q.2 != Purpose::CompareSampler));
    assert!(g.runs[0].0.is_empty());
}

// ---- image pair -----------------------------------------------------------------------------------------------------------

#[test]
fn an_image_pair_row_takes_the_comparing_sampler_in_its_second_dword_only_where_the_pair_compares() {
    // One S# with two images: the sampler's index is held per pair (`sampler_pairs`). Image 0 is sampled with a comparison, image 1 plain.
    let prog = build(&[(0, true), (1, false)]);
    let (_, plan) = prog.plan();
    let (imgs, smp) = prog.resources();
    let pairs = tr::sampler_pairs(&plan);
    assert_eq!(pairs.len(), 2, "{pairs:?}");
    let at_of = |img: usize| tr::pair_row_offset(&plan, &pairs, pairs.iter().position(|p| *p == (img, smp)).unwrap()) as usize;
    for func in 0..8u32 {
        let words = ssharp(func);
        let (mut t, r) = setup(&prog, true, words);
        let mut st = CmpStore::device();
        assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "func {func}: {:?}", t.holes.0);
        // One object for each form of the S#, each made once.
        assert_eq!(st.made.len(), 2, "func {func}: {:?}", st.made);
        assert!(st.made.contains(&Made::Plain(words)) && st.made.contains(&Made::Compare(words, true, None)), "func {func}: {:?}", st.made);
        let (plain, cmp) = (st.plain_handles()[0], st.compare_handles()[0]);
        assert_eq!(st.compare_op(cmp), Some(OPS[func as usize]));
        let (pi, ci) = (slot_of(&t, plain), slot_of(&t, cmp));
        let g = t.gpu.lock();
        let b = &g.blocks[0];
        // The comparing pair: both forms. The plain pair: the plain form, and no comparing dword (a pair no depth-comparing sample uses has none).
        assert_eq!((b[at_of(imgs[0])], b[at_of(imgs[0]) + 1]), (pi, ci), "func {func}");
        assert_eq!((b[at_of(imgs[1])], b[at_of(imgs[1]) + 1]), (pi, 0), "func {func}");
        assert!(g.runs[0].0.is_empty());
        let mut reads = st.reads.clone();
        reads.sort();
        assert_eq!(reads, vec![(tsharp(0), true), (tsharp(1), false)]);
    }
    // Both images compared, no plain sample: only the comparing dwords are filled.
    let prog = build(&[(0, true), (1, true)]);
    let (_, plan) = prog.plan();
    let (imgs, smp) = prog.resources();
    let pairs = tr::sampler_pairs(&plan);
    let words = ssharp(6);
    let (mut t, r) = setup(&prog, true, words);
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
    assert_eq!(st.made, vec![Made::Compare(words, true, None)]);
    let ci = slot_of(&t, st.compare_handles()[0]);
    let g = t.gpu.lock();
    for img in imgs {
        let row = tr::pair_row_offset(&plan, &pairs, pairs.iter().position(|p| *p == (img, smp)).unwrap()) as usize;
        assert_eq!((g.blocks[0][row], g.blocks[0][row + 1]), (0, ci));
    }
}

#[test]
fn a_plain_image_pair_fills_the_plain_dwords_as_before() {
    // The must-change-nothing case: two images, one S#, no comparison.
    let prog = build(&[(0, false), (1, false)]);
    let (_, plan) = prog.plan();
    let (imgs, smp) = prog.resources();
    let pairs = tr::sampler_pairs(&plan);
    let words = ssharp(2);
    let (mut t, r) = setup(&prog, true, words);
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
    assert_eq!(st.made, vec![Made::Plain(words)]);
    let pi = slot_of(&t, st.plain_handles()[0]);
    let g = t.gpu.lock();
    for img in imgs {
        let row = tr::pair_row_offset(&plan, &pairs, pairs.iter().position(|p| *p == (img, smp)).unwrap()) as usize;
        assert_eq!((g.blocks[0][row], g.blocks[0][row + 1]), (pi, 0));
    }
    assert!(g.requests.iter().all(|q| q.2 != Purpose::CompareSampler));
}

// ---- image-table pair -----------------------------------------------------------------------------------------------------

#[test]
fn an_image_table_pair_row_has_the_comparing_sampler_in_the_second_half_for_each_entry() {
    let prog = build_table(&[true]);
    let (_, plan) = prog.plan();
    let (imgs, smp) = prog.resources();
    let pairs = tr::sampler_pairs(&plan);
    assert_eq!(pairs, vec![(imgs[0], smp)]);
    let row = tr::pair_row_offset(&plan, &pairs, 0) as usize;
    let table_row = tr::bind_info_offset(&plan) as usize + tr::BIND_INFO_DWORDS as usize * imgs[0];
    let half = tr::IMAGE_TABLE_LEN as usize;
    for func in 0..8u32 {
        let words = ssharp(func);
        let (mut t, r) = setup(&prog, true, words);
        let mut st = CmpStore::device();
        assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "func {func}: {:?}", t.holes.0);
        assert_eq!(st.made, vec![Made::Compare(words, true, None)], "func {func}");
        let cmp = st.compare_handles()[0];
        assert_eq!(st.compare_op(cmp), Some(OPS[func as usize]));
        let ci = slot_of(&t, cmp);
        let g = t.gpu.lock();
        let b = &g.blocks[0];
        let n = b[table_row + tr::TABLE_ROW_LEN as usize] as usize;
        assert!((2..=half).contains(&n), "{n}");
        // Every entry of the table has the comparing sampler (an entry with no T# has the null image, the same sampler); the plain half
        // has none (the program has no plain sample), and the dwords past the table's length are untouched.
        assert!(b[row + half..row + half + n].iter().all(|&w| w == ci), "{:?}", &b[row + half..row + half + n]);
        assert!(b[row + half + n..row + 2 * half].iter().all(|&w| w == 0));
        assert!(b[row..row + half].iter().all(|&w| w == 0));
        // Both bound entries were read as compared uses.
        let mut reads = st.reads.clone();
        reads.sort();
        assert_eq!(reads, vec![(entry(0), true), (entry(1), true)]);
        let binding = tr::bindless_sampled_binding(0, NumClass::Float);
        for k in 0..2 {
            let view = u64::from(entry(k)[0]) + 0x100;
            assert!(g.slots.contains_key(&(view, LAYOUT_DEPTH_READ.as_raw(), binding)));
        }
        assert!(g.requests.contains(&(binding, LAYOUT_DEPTH_READ.as_raw(), Purpose::DepthRead)));
        assert!(g.requests.iter().any(|q| q.2 == Purpose::CompareSampler));
    }
    // Both forms through the one table: each half has its own sampler.
    let prog = build_table(&[false, true]);
    let (_, plan) = prog.plan();
    let (imgs, smp) = prog.resources();
    let pairs = tr::sampler_pairs(&plan);
    assert_eq!(pairs, vec![(imgs[0], smp)]);
    let row = tr::pair_row_offset(&plan, &pairs, 0) as usize;
    let table_row = tr::bind_info_offset(&plan) as usize + tr::BIND_INFO_DWORDS as usize * imgs[0];
    let words = ssharp(5);
    let (mut t, r) = setup(&prog, true, words);
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
    let (pi, ci) = (slot_of(&t, st.plain_handles()[0]), slot_of(&t, st.compare_handles()[0]));
    let g = t.gpu.lock();
    let n = g.blocks[0][table_row + tr::TABLE_ROW_LEN as usize] as usize;
    assert!(g.blocks[0][row..row + n].iter().all(|&w| w == pi));
    assert!(g.blocks[0][row + half..row + half + n].iter().all(|&w| w == ci));
    assert_ne!(pi, ci);
}

#[test]
fn a_plain_image_table_pair_fills_only_the_plain_half_as_before() {
    // The must-change-nothing case.
    let prog = build_table(&[false]);
    let (_, plan) = prog.plan();
    let (imgs, smp) = prog.resources();
    let pairs = tr::sampler_pairs(&plan);
    assert_eq!(pairs, vec![(imgs[0], smp)]);
    let row = tr::pair_row_offset(&plan, &pairs, 0) as usize;
    let half = tr::IMAGE_TABLE_LEN as usize;
    let words = ssharp(5);
    let (mut t, r) = setup(&prog, true, words);
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
    assert_eq!(st.made, vec![Made::Plain(words)]);
    let pi = slot_of(&t, st.plain_handles()[0]);
    let g = t.gpu.lock();
    assert!(g.blocks[0][row..row + 4].iter().all(|&w| w == pi));
    assert!(g.blocks[0][row + half..row + 2 * half].iter().all(|&w| w == 0));
    assert!(g.requests.iter().all(|q| q.2 != Purpose::CompareSampler));
    let mut reads = st.reads.clone();
    reads.sort();
    assert_eq!(reads, vec![(entry(0), false), (entry(1), false)]);
}

// ---- named refusals -------------------------------------------------------------------------------------------------------

#[test]
fn a_comparing_row_of_a_sampler_a_shader_wrote_is_refused_by_name_in_every_layout_and_a_plain_one_is_resolved_on_the_device() {
    let s_words = GuestRange { base: DESC + 0x40, len: 16 };
    for (label, prog, bindless) in [
        ("fixed slot", build(&[(0, true)]), false),
        ("bind row", build(&[(0, true)]), true),
        ("image pair", build(&[(0, true), (1, false)]), true),
        ("image pair, compared both", build(&[(0, true), (1, true)]), true),
    ] {
        let (mut t, r) = setup(&prog, bindless, ssharp(3));
        let mut st = CmpStore::device();
        let v = go(&mut t, &mut st, prog.p, &r, Some(s_words));
        assert_eq!(v, Verdict::Skip(refusal::BINDING_UNSUPPORTED), "{label}");
        assert_eq!(refused(&t).as_deref(), Some(GPU_RESOLVED), "{label}");
        // Nothing was launched, no sampler of either form was made, nothing was left for the device to resolve.
        let g = t.gpu.lock();
        assert!(g.runs.is_empty() && g.blocks.is_empty() && g.resolved.is_empty(), "{label}");
        assert!(st.made.is_empty(), "{label}: {:?}", st.made);
    }
    // The must-change-nothing case: the same stale S# of a program that only samples plainly is the resolver's job as before: the dispatch
    // runs, and the device is given the sampler's job.
    for (label, prog) in [("bind row", build(&[(0, false)])), ("image pair", build(&[(0, false), (1, false)]))] {
        let (mut t, r) = setup(&prog, true, ssharp(3));
        let mut st = CmpStore::device();
        assert_eq!(go(&mut t, &mut st, prog.p, &r, Some(s_words)), Verdict::Done, "{label}: {:?}", t.holes.0);
        let g = t.gpu.lock();
        assert_eq!(g.runs.len(), 1, "{label}");
        assert!(g.resolved[0].iter().any(|j| j.kind == Kind::Sampler), "{label}");
        assert!(st.made.iter().all(|m| matches!(m, Made::Plain(_))), "{label}: {:?}", st.made);
    }
}

#[test]
fn a_compare_pair_whose_image_a_shader_wrote_is_refused_by_name_and_a_plain_pair_is_resolved_on_the_device() {
    let t_words = GuestRange { base: DESC, len: 32 };
    for (label, prog) in [("bind row", build(&[(0, true)])), ("image pair", build(&[(0, true), (1, false)]))] {
        let (mut t, r) = setup(&prog, true, ssharp(3));
        let mut st = CmpStore::device();
        let v = go(&mut t, &mut st, prog.p, &r, Some(t_words));
        assert_eq!(v, Verdict::Skip(VIEW_UNRESOLVED), "{label}");
        let g = t.gpu.lock();
        assert!(g.runs.is_empty() && g.blocks.is_empty() && g.resolved.is_empty(), "{label}");
    }
    // The must-change-nothing case: the same stale T# of a plain sample is an image the device resolves; the dispatch runs.
    let prog = build(&[(0, false)]);
    let (mut t, r) = setup(&prog, true, ssharp(3));
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, Some(t_words)), Verdict::Done, "{:?}", t.holes.0);
    let g = t.gpu.lock();
    assert_eq!(g.runs.len(), 1);
    assert!(g.resolved[0].iter().any(|j| j.kind == Kind::Image));
    assert!(st.made.iter().all(|m| matches!(m, Made::Plain(_))));
}

#[test]
fn an_image_the_dispatch_also_stores_to_is_no_depth_compare_view_and_is_refused_by_name() {
    // image_sample_c and image_store through the one T#.
    let stored = build_stored(&[(0, true)]);
    let (mut t, r) = setup(&stored, true, ssharp(1));
    let mut st = CmpStore::device();
    let v = go(&mut t, &mut st, stored.p, &r, None);
    assert_eq!(v, Verdict::Skip(IMAGE_WRITTEN), "{:?}", t.holes.0);
    {
        let g = t.gpu.lock();
        assert!(g.runs.is_empty() && g.blocks.is_empty());
    }
    // The must-change-nothing case: the same program with no store is the comparing dispatch of the other tests.
    let plain = build(&[(0, true)]);
    let (mut t, r) = setup(&plain, true, ssharp(1));
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, plain.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
}

// ---- device-resolved image table ------------------------------------------------------------------------------------------

/// The table's entries from `DESC + 0x100` (32 bytes each, four of them: the proven extent of `build_table`'s program).
const TABLE_AT: u64 = DESC + 0x100;
const TABLE_BYTES: u64 = 4 * 32;

#[test]
fn a_compare_pair_whose_image_table_a_shader_wrote_is_refused_by_name_whichever_bytes_of_it_were_written() {
    // The table is resolved on the device as soon as any byte of its proven extent (`read_table`: `gpu_written(base, 32 * entries)`) was
    // written by a shader: the whole table, one entry the CPU knows words of, a single word of an entry, or the last entry. The CPU then
    // bound no T#, so there is no format to check for the comparing form: refused by name, in each form of the program's samples.
    let stale = [
        ("whole table", GuestRange { base: TABLE_AT, len: TABLE_BYTES }),
        ("entry 1", GuestRange { base: TABLE_AT + 32, len: 32 }),
        ("one word of entry 0", GuestRange { base: TABLE_AT + 12, len: 4 }),
        ("last entry", GuestRange { base: TABLE_AT + 3 * 32, len: 32 }),
        ("last word of the extent", GuestRange { base: TABLE_AT + TABLE_BYTES - 4, len: 4 }),
    ];
    for (form, compares) in [("compare only", vec![true]), ("plain and compare", vec![false, true])] {
        let prog = build_table(&compares);
        for (label, range) in stale {
            for func in [0u32, 3, 7] {
                let (mut t, r) = setup(&prog, true, ssharp(func));
                let mut st = CmpStore::device();
                let v = go(&mut t, &mut st, prog.p, &r, Some(range));
                assert_eq!(v, Verdict::Skip(VIEW_UNRESOLVED), "{form}, {label}, func {func}: {:?}", t.holes.0);
                // Nothing was launched or written to the command's blocks, and no entry was left for the resolver.
                let g = t.gpu.lock();
                assert!(g.runs.is_empty() && g.blocks.is_empty() && g.resolved.is_empty(), "{form}, {label}, func {func}");
            }
        }
    }
}

#[test]
fn a_comparing_image_table_sampler_a_shader_wrote_is_refused_by_name() {
    // The S# of the table's pair, not its entries, is the stale part: the resolver has no job for the comparing form of an S#.
    let s_words = GuestRange { base: DESC + 0x40, len: 16 };
    for (form, compares) in [("compare only", vec![true]), ("plain and compare", vec![false, true])] {
        let prog = build_table(&compares);
        let (mut t, r) = setup(&prog, true, ssharp(3));
        let mut st = CmpStore::device();
        assert_eq!(go(&mut t, &mut st, prog.p, &r, Some(s_words)), Verdict::Skip(refusal::BINDING_UNSUPPORTED), "{form}");
        assert_eq!(refused(&t).as_deref(), Some(GPU_RESOLVED), "{form}");
        let g = t.gpu.lock();
        assert!(g.runs.is_empty() && g.blocks.is_empty() && g.resolved.is_empty(), "{form}");
    }
}

#[test]
fn a_device_resolved_plain_image_table_and_bytes_past_a_comparing_table_change_nothing() {
    // The must-change-nothing cases. (1) The same written table of a program with no depth comparison is the resolver's job as before:
    // the dispatch runs, one resolver job for each of the four entries, and only the plain form of the S# is made.
    let prog = build_table(&[false]);
    for (label, range) in [("whole table", GuestRange { base: TABLE_AT, len: TABLE_BYTES }), ("entry 1", GuestRange { base: TABLE_AT + 32, len: 32 })] {
        let words = ssharp(5);
        let (mut t, r) = setup(&prog, true, words);
        let mut st = CmpStore::device();
        assert_eq!(go(&mut t, &mut st, prog.p, &r, Some(range)), Verdict::Done, "{label}: {:?}", t.holes.0);
        assert_eq!(st.made, vec![Made::Plain(words)], "{label}");
        assert!(st.reads.is_empty(), "{label}: the CPU binds no entry of a table the device resolves: {:?}", st.reads);
        let g = t.gpu.lock();
        assert_eq!(g.runs.len(), 1, "{label}");
        assert_eq!(g.resolved.len(), 1, "{label}");
        let entries = g.resolved[0].iter().filter(|j| j.flags & rdna::kernels::JOB_FLAG_TABLE_ENTRY != 0).count();
        assert_eq!(entries, 4, "{label}");
        assert!(g.requests.iter().all(|q| q.2 != Purpose::CompareSampler), "{label}");
    }
    // (2) The comparing table with bytes written just past its proven extent, and just before it (the V#), is no device-resolved table:
    // the CPU binds both entries as compared uses, the comparing sampler is made, and the resolver has nothing to do.
    let prog = build_table(&[true]);
    let (_, plan) = prog.plan();
    let (imgs, _) = prog.resources();
    let table_row = tr::bind_info_offset(&plan) as usize + tr::BIND_INFO_DWORDS as usize * imgs[0];
    for (label, range) in [("past the extent", GuestRange { base: TABLE_AT + TABLE_BYTES, len: 32 }), ("before the table", GuestRange { base: DESC + 0x50, len: 16 })] {
        let words = ssharp(4);
        let (mut t, r) = setup(&prog, true, words);
        let mut st = CmpStore::device();
        assert_eq!(go(&mut t, &mut st, prog.p, &r, Some(range)), Verdict::Done, "{label}: {:?}", t.holes.0);
        assert_eq!(st.made, vec![Made::Compare(words, true, None)], "{label}");
        let mut reads = st.reads.clone();
        reads.sort();
        assert_eq!(reads, vec![(entry(0), true), (entry(1), true)], "{label}");
        let g = t.gpu.lock();
        assert_eq!(g.runs.len(), 1, "{label}");
        assert!(g.resolved.iter().all(|j| j.iter().all(|j| j.flags & rdna::kernels::JOB_FLAG_TABLE_ENTRY == 0)), "{label}");
        assert!(g.blocks[0][table_row + tr::TABLE_ROW_LEN as usize] >= 2, "{label}");
    }
}

// ---- the T# MIN_LOD clamp (covdesc2t6 R1) ---------------------------------------------------------------------------------

/// A T# of image `k` that is a 61 texel wide 2D image viewed as levels 0..=3 (LAST_LEVEL 3, MAX_MIP 3) with MIN_LOD `lod` (4.8 fixed point).
fn tsharp_lod(k: u32, lod: u32) -> [u32; 8] {
    let mut t = tsharp(k);
    t[1] |= lod << 8;
    t[2] = 15;
    t[3] |= 3 << 16;
    t[5] = 3 << 4;
    t
}

/// A T# MIN_LOD past a multi-level view is the sampler's clamp (`images::sampler_lod_floor`: `minLod` and `maxLod` the view's last level, `SampleUses::lod_floor`): the S# of a
/// dispatch with one image takes it, in both layouts; a MIN_LOD within the view takes none and the sampler is made as it always was (the must-change-nothing case).
#[test]
fn a_t_min_lod_past_the_view_is_the_samplers_clamp_and_one_within_it_changes_nothing() {
    let words = ssharp(2);
    for bindless in [false, true] {
        let prog = build(&[(0, false)]);
        let (mut t, r) = setup(&prog, bindless, words);
        put(&mut t.arena.bytes, DESC, &tsharp_lod(0, 0xfff));
        let mut st = CmpStore::device();
        assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "bindless {bindless}: {:?}", t.holes.0);
        assert_eq!(st.uses, vec![rs::SampleUses { lod_floor: 3 * 256, ..Default::default() }], "bindless {bindless}");
        if !bindless {
            let rows = rows(&prog, false);
            assert_eq!(pushed_samplers(&t, &st), vec![(rows.smp[0].0, Made::Compare(words, false, None), None)]);
        }
        // Within the view (at its last level): no floor, the plain sampler of the S# as before.
        for lod in [0u32, 0x180, 3 * 256] {
            let (mut t, r) = setup(&prog, bindless, words);
            put(&mut t.arena.bytes, DESC, &tsharp_lod(0, lod));
            let mut st = CmpStore::device();
            assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "bindless {bindless} lod {lod:#x}: {:?}", t.holes.0);
            assert!(st.uses.is_empty(), "bindless {bindless} lod {lod:#x}: {:?}", st.uses);
            assert_eq!(st.made, vec![Made::Plain(words)]);
        }
    }
}

/// One S# with two images (a sampler held per pair in the bindless layout): each pair has the sampler object of its own image's clamp; the image within its view has the plain
/// sampler of the S#. In the fixed layout (no pair rows, one object for the binding) images that need different clamps are the named refusal `sampler_min_lod_fixed_layout`, and
/// images that agree take the one clamp.
#[test]
fn an_image_pair_takes_the_min_lod_clamp_of_each_image_and_a_fixed_layout_refuses_two() {
    let words = ssharp(2);
    let prog = build(&[(0, false), (1, false)]);
    let (_, plan) = prog.plan();
    let (imgs, smp) = prog.resources();
    let pairs = tr::sampler_pairs(&plan);
    let (mut t, r) = setup(&prog, true, words);
    put(&mut t.arena.bytes, DESC, &tsharp_lod(0, 0x180));
    put(&mut t.arena.bytes, DESC + 0x20, &tsharp_lod(1, 0xfff));
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
    // Image 0 (within its view): the plain sampler of the S#; image 1: the sampler of its floor, through the used path.
    assert_eq!(st.uses, vec![rs::SampleUses { lod_floor: 3 * 256, ..Default::default() }]);
    assert_eq!(st.made, vec![Made::Plain(words), Made::Compare(words, false, None)]);
    let (plain, floored) = (vk::Sampler::from_raw(300), vk::Sampler::from_raw(301));
    let (pi, fi) = (slot_of(&t, plain), slot_of(&t, floored));
    assert_ne!(pi, fi);
    let g = t.gpu.lock();
    let row = |img: usize| tr::pair_row_offset(&plan, &pairs, pairs.iter().position(|p| *p == (img, smp)).unwrap()) as usize;
    assert_eq!((g.blocks[0][row(imgs[0])], g.blocks[0][row(imgs[0]) + 1]), (pi, 0));
    assert_eq!((g.blocks[0][row(imgs[1])], g.blocks[0][row(imgs[1]) + 1]), (fi, 0));
    drop(g);
    // The fixed layout: two clamps of one S# refuse by name; two that agree take the one, and so do two within their views (nothing changes).
    let (mut t, r) = setup(&prog, false, words);
    put(&mut t.arena.bytes, DESC, &tsharp_lod(0, 0x180));
    put(&mut t.arena.bytes, DESC + 0x20, &tsharp_lod(1, 0xfff));
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Skip(dref::SAMPLER_MIN_LOD_FIXED_LAYOUT));
    let (mut t, r) = setup(&prog, false, words);
    put(&mut t.arena.bytes, DESC, &tsharp_lod(0, 0x500));
    put(&mut t.arena.bytes, DESC + 0x20, &tsharp_lod(1, 0xfff));
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
    assert_eq!(st.uses, vec![rs::SampleUses { lod_floor: 3 * 256, ..Default::default() }]);
    let (mut t, r) = setup(&prog, false, words);
    let mut st = CmpStore::device();
    assert_eq!(go(&mut t, &mut st, prog.p, &r, None), Verdict::Done, "{:?}", t.holes.0);
    assert!(st.uses.is_empty());
}
