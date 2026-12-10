//! Execution checks of native modules (N3 and N4's record writer, docs/
//! NATIVE-DESIGN.md section 5): a title compute program run on synthetic
//! guest memory by crates/rdna's reference interpreter (`rdna::emu`,
//! hardware semantics, independent of the translator) and on the GPU through
//! its native module with the record [`crate::record::Writer`] writes, the
//! memory compared afterwards.
//!
//! The synthetic memory fits the program's plan: every pointer chain the
//! plan follows gets a table, every V# and global base a buffer region,
//! data words small random values (indices and counts stay small). Programs
//! with images, samplers or program-relative data are left out here (images
//! need the registry's views: a later check).

use crate::record::{Memory, Registry, View, Writer};
use rdna::analysis::{Plan, Prov, Ptr, ResKind};
use std::collections::HashMap;

/// The synthetic span's guest base (front end 2's mirror base) and size.
pub const SPAN_BASE: u64 = 0x10_0000_0000;
pub const SPAN_BYTES: u64 = 32 << 20;
const TABLE_BYTES: u64 = 4096;
const BUFFER_BYTES: u64 = 64 << 10;

/// A small xorshift generator (deterministic per program).
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Synthetic guest memory over the span.
pub struct Synth {
    pub mem: Vec<u8>,
    next: u64,
    tables: HashMap<String, u64>,
    pub user: Vec<u32>,
    pub rng: Rng,
    /// Buffer regions given out: (guest base, bytes).
    pub regions: Vec<(u64, u64)>,
}

impl Synth {
    pub fn new(user_sgprs: u16, seed: u64) -> Synth {
        let mut rng = Rng::new(seed);
        let user = (0..user_sgprs).map(|_| (rng.next() & 0xFF) as u32).collect();
        Synth { mem: vec![0; SPAN_BYTES as usize], next: SPAN_BASE + 0x1000, tables: HashMap::new(), user, rng, regions: Vec::new() }
    }
    fn alloc(&mut self, bytes: u64) -> Option<u64> {
        let a = self.next;
        if a + bytes > SPAN_BASE + SPAN_BYTES {
            return None;
        }
        self.next = (a + bytes).next_multiple_of(256);
        Some(a)
    }
    pub fn w32(&mut self, addr: u64, v: u32) {
        if addr >= SPAN_BASE && addr + 4 <= SPAN_BASE + SPAN_BYTES {
            let o = (addr - SPAN_BASE) as usize;
            self.mem[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    pub fn r32(&self, addr: u64) -> Option<u32> {
        (addr >= SPAN_BASE && addr + 4 <= SPAN_BASE + SPAN_BYTES).then(|| {
            let o = (addr - SPAN_BASE) as usize;
            u32::from_le_bytes([self.mem[o], self.mem[o + 1], self.mem[o + 2], self.mem[o + 3]])
        })
    }
    /// The table a pointer chain names (made, and linked into its parent, at
    /// first use). None for program-relative pointers.
    fn table(&mut self, p: &Ptr) -> Option<u64> {
        let key = format!("{p:?}");
        if let Some(&t) = self.tables.get(&key) {
            return Some(t);
        }
        let t = self.alloc(TABLE_BYTES)?;
        // Small random data words in the table first (descriptors and
        // pointers written later overwrite theirs).
        for k in 0..TABLE_BYTES / 4 {
            let v = (self.rng.next() & 0xFF) as u32;
            self.w32(t + 4 * k, v);
        }
        match p {
            Ptr::User(i) => {
                let i = *i as usize;
                if i + 1 >= self.user.len() {
                    return None;
                }
                self.user[i] = t as u32;
                self.user[i + 1] = (t >> 32) as u32;
            }
            Ptr::Mem(inner, off) => {
                let parent = self.table(inner)?;
                self.w32(parent + *off as u64, t as u32);
                self.w32(parent + *off as u64 + 4, (t >> 32) as u32);
            }
            Ptr::Pc(_) => return None,
        }
        self.tables.insert(key, t);
        Some(t)
    }
    /// Where a dword of this provenance lives, so a value can be put there.
    fn put(&mut self, p: &Prov, v: u32) -> Option<()> {
        match p {
            Prov::User(i) => {
                *self.user.get_mut(*i as usize)? = v;
                Some(())
            }
            Prov::Mem(ptr, off) => {
                let t = self.table(ptr)?;
                self.w32(t + *off as u64, v);
                Some(())
            }
            Prov::Const(c) => (*c == v).then_some(()),
            _ => None,
        }
    }
}

/// Builds memory that fits the plan: the tables, a buffer region for each
/// V# and global base. None when the plan has what this check leaves out.
pub fn synthesize(plan: &Plan, user_sgprs: u16, seed: u64) -> Option<Synth> {
    synthesize_with(plan, None, user_sgprs, seed)
}

/// The synthetic texture side: 2D images of this size, 8_8_8_8 UNORM,
/// linear rows (the reference reads them so, the GPU gets them uploaded).
pub const TEX_W: u32 = 16;
pub const TEX_H: u32 = 16;
pub const TEX_FORMAT: u16 = 56;

/// A T# of a linear 2D image at `base` (256-byte aligned).
pub fn tsharp_2d(base: u64) -> [u32; 8] {
    let (w, h) = (TEX_W - 1, TEX_H - 1);
    [(base >> 8) as u32, ((base >> 40) as u32 & 0xFF) | ((TEX_FORMAT as u32) << 20) | ((w & 3) << 30), (w >> 2) | (h << 14), 0xFAC | (9 << 28), 0, 0, 0, 0]
}

/// An S#: clamped, point-sampled, every LOD.
pub const SSHARP: [u32; 4] = [2 | (2 << 3) | (2 << 6), 0xFFF << 12, 0, 0];

/// [`synthesize`] that also lays out sampled 2D float images and samplers
/// when `resources` (the spec's) says what each image is.
pub fn synthesize_with(plan: &Plan, resources: Option<&[rdna::translate::ResSpec]>, user_sgprs: u16, seed: u64) -> Option<Synth> {
    let mut s = Synth::new(user_sgprs, seed);
    let walk = |p: &Ptr, s: &mut Synth| -> Option<()> { s.table(p).map(|_| ()) };
    for l in &plan.loads {
        walk(&l.ptr, &mut s)?;
    }
    // Every descriptor's chain too, before any region is given out (a
    // global base that is also a pointer root must find its table).
    for r in &plan.resources {
        for p in &r.dwords {
            if let Prov::Mem(ptr, _) = p {
                walk(ptr, &mut s)?;
            }
        }
    }
    for r in &plan.resources {
        match r.kind {
            ResKind::Buffer => {
                let base = s.alloc(BUFFER_BYTES)?;
                for k in 0..BUFFER_BYTES / 4 {
                    let v = (s.rng.next() & 0xFFFF) as u32;
                    s.w32(base + 4 * k, v);
                }
                s.regions.push((base, BUFFER_BYTES));
                // Raw (stride 0, records in bytes, range-checked by offset),
                // format 32_32_32_32 UINT for typed accesses' run-time decoding.
                let v = [base as u32, (base >> 32) as u32 & 0xFFFF, BUFFER_BYTES as u32, (3 << 28) | (77 << 12) | 0xFAC];
                for (k, p) in r.dwords.iter().take(4).enumerate() {
                    s.put(p, v[k])?;
                }
            }
            ResKind::Global => {
                // A base that is also a pointer the loads follow (the same
                // user-data pair, or the same table slot) keeps that table:
                // the program reads its data through both.
                let pinned = match (r.dwords.first(), r.dwords.get(1)) {
                    (Some(Prov::User(a)), Some(Prov::User(b))) if *b == a + 1 => s.tables.get(&format!("{:?}", Ptr::User(*a))).copied(),
                    (Some(Prov::Mem(p, o)), Some(Prov::Mem(q, o2))) if p == q && *o2 == o + 4 => s.tables.get(&format!("{:?}", Ptr::Mem(Box::new(p.clone()), *o))).copied(),
                    _ => None,
                };
                if let Some(t) = pinned {
                    s.regions.push((t, TABLE_BYTES));
                    continue;
                }
                let base = s.alloc(BUFFER_BYTES)?;
                s.regions.push((base, BUFFER_BYTES));
                let w = [base as u32, (base >> 32) as u32];
                for (k, p) in r.dwords.iter().take(2).enumerate() {
                    s.put(p, w[k])?;
                }
            }
            ResKind::Image if !r.written => {
                let i = plan.resources.iter().position(|x| std::ptr::eq(x, r))?;
                match resources?.get(i)? {
                    rdna::translate::ResSpec::Image { dim: rdna::translate::ImageDim::D2, class: rdna::translate::NumClass::Float, depth: false } => {}
                    _ => return None,
                }
                let base = s.alloc((4 * TEX_W * TEX_H) as u64)?;
                for k in 0..(TEX_W * TEX_H) as u64 {
                    let v = s.rng.next() as u32;
                    s.w32(base + 4 * k, v);
                }
                s.regions.push((base, (4 * TEX_W * TEX_H) as u64));
                let t = tsharp_2d(base);
                for (k, p) in r.dwords.iter().take(8).enumerate() {
                    s.put(p, t[k])?;
                }
            }
            ResKind::Sampler if resources.is_some() => {
                for (k, p) in r.dwords.iter().take(4).enumerate() {
                    s.put(p, SSHARP[k])?;
                }
            }
            _ => return None,
        }
    }
    Some(s)
}

/// The interpreter's view of the synthetic memory.
pub struct EmuEnv<'a>(pub &'a mut Synth);
impl rdna::emu::Env for EmuEnv<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
        if addr >= SPAN_BASE && addr + out.len() as u64 <= SPAN_BASE + SPAN_BYTES {
            let o = (addr - SPAN_BASE) as usize;
            out.copy_from_slice(&self.0.mem[o..o + out.len()]);
            true
        } else {
            out.fill(0);
            false
        }
    }
    fn write(&mut self, addr: u64, data: &[u8]) {
        if addr >= SPAN_BASE && addr + data.len() as u64 <= SPAN_BASE + SPAN_BYTES {
            let o = (addr - SPAN_BASE) as usize;
            self.0.mem[o..o + data.len()].copy_from_slice(data);
        }
    }
    fn texel(&mut self, t: &[u32; 8], x: u32, y: u32, _z: u32, level: u32) -> Option<[u32; 4]> {
        // The synthetic images: linear rows of 4-byte texels, one level.
        let base = ((t[0] as u64) << 8) | (((t[1] & 0xFF) as u64) << 40);
        let w = ((t[1] >> 30) & 3 | ((t[2] & 0xFFF) << 2)) + 1;
        let h = ((t[2] >> 14) & 0x3FFF) + 1;
        if level != 0 || x >= w || y >= h {
            return None;
        }
        self.0.r32(base + 4 * (y as u64 * w as u64 + x as u64)).map(|v| [v, 0, 0, 0])
    }
    fn store_texel(&mut self, _t: &[u32; 8], _x: u32, _y: u32, _z: u32, _level: u32, _raw: [u32; 4]) {}
}

/// The record writer's view of the same memory.
pub struct SynthMemory<'a>(pub &'a Synth);
impl Memory for SynthMemory<'_> {
    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
        for (k, o) in out.iter_mut().enumerate() {
            match self.0.r32(addr + 4 * k as u64) {
                Some(v) => *o = v,
                None => return false,
            }
        }
        true
    }
}

/// Guest addresses in the span map linearly onto a device buffer.
pub struct SpanRegistry {
    pub device_base: u64,
    pub zero: u64,
}
impl Registry for SpanRegistry {
    fn image(&mut self, _t: &[u32; 8], _view: View) -> Result<u32, String> {
        Err("images are not part of this check".into())
    }
    fn sampler(&mut self, _s: &[u32; 4], _compare: bool) -> Result<u32, String> {
        Err("samplers are not part of this check".into())
    }
    fn address(&mut self, addr: u64, _size: u64) -> Option<(u64, u64)> {
        (addr >= SPAN_BASE && addr < SPAN_BASE + SPAN_BYTES).then(|| (self.device_base + (addr - SPAN_BASE), SPAN_BASE + SPAN_BYTES - addr))
    }
    fn zero_page(&self) -> u64 {
        self.zero
    }
}

/// The GPU run's registry: the span's addresses, and for each T# and S#
/// a real image (its texels uploaded from the synthetic memory), view and
/// sampler in the heap. Freed when dropped.
pub struct HeapRegistry<'g> {
    pub gpu: &'g crate::gpu::Gpu,
    pub synth: &'g Synth,
    pub span: SpanRegistry,
    images: Vec<(crate::gpu::Image, ash::vk::ImageView)>,
    by_base: HashMap<u64, u32>,
    samplers: Vec<ash::vk::Sampler>,
    sampler_ix: HashMap<([u32; 4], bool), u32>,
}

impl<'g> HeapRegistry<'g> {
    pub fn new(gpu: &'g crate::gpu::Gpu, synth: &'g Synth, span: SpanRegistry) -> HeapRegistry<'g> {
        HeapRegistry { gpu, synth, span, images: Vec::new(), by_base: HashMap::new(), samplers: Vec::new(), sampler_ix: HashMap::new() }
    }
}

impl Drop for HeapRegistry<'_> {
    fn drop(&mut self) {
        unsafe {
            for (img, v) in self.images.drain(..) {
                self.gpu.device.destroy_image_view(v, None);
                self.gpu.device.destroy_image(img.image, None);
                self.gpu.device.free_memory(img.memory, None);
            }
            for smp in self.samplers.drain(..) {
                self.gpu.device.destroy_sampler(smp, None);
            }
        }
    }
}

impl Registry for HeapRegistry<'_> {
    fn image(&mut self, t: &[u32; 8], view: View) -> Result<u32, String> {
        if view.storage || view.mips || view.dim != rdna::translate::ImageDim::D2 || view.depth {
            return Err(format!("view {view:?} is not part of this check"));
        }
        let base = ((t[0] as u64) << 8) | (((t[1] & 0xFF) as u64) << 40);
        if let Some(&i) = self.by_base.get(&base) {
            return Ok(i);
        }
        let fid = ((t[1] >> 20) & 0x1FF) as u16;
        let fmt = crate::gpu::vk_format(fid).ok_or_else(|| format!("format {fid} is not part of this check"))?;
        let w = ((t[1] >> 30) & 3 | ((t[2] & 0xFFF) << 2)) + 1;
        let h = ((t[2] >> 14) & 0x3FFF) + 1;
        let n = (4 * w * h) as usize;
        let o = base.checked_sub(SPAN_BASE).ok_or("image outside the span")? as usize;
        let bytes = self.synth.mem.get(o..o + n).ok_or("image outside the span")?;
        let img = self.gpu.image_2d(w, h, fmt, false)?;
        self.gpu.upload_image(&img, bytes, ash::vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        let v = self.gpu.view_2d(&img, fmt, ash::vk::ComponentMapping::default(), false)?;
        let i = self.images.len() as u32;
        self.gpu.heap_put(rdna::translate::native::HEAP_SAMPLED, i, v, ash::vk::Sampler::null());
        self.images.push((img, v));
        self.by_base.insert(base, i);
        Ok(i)
    }
    fn sampler(&mut self, s: &[u32; 4], compare: bool) -> Result<u32, String> {
        if let Some(&i) = self.sampler_ix.get(&(*s, compare)) {
            return Ok(i);
        }
        let smp = self.gpu.sampler_from(s, compare, 0, 0)?;
        let i = self.samplers.len() as u32;
        self.gpu.heap_put(rdna::translate::native::HEAP_SAMPLERS, i, ash::vk::ImageView::null(), smp);
        self.samplers.push(smp);
        self.sampler_ix.insert((*s, compare), i);
        Ok(i)
    }
    fn address(&mut self, addr: u64, size: u64) -> Option<(u64, u64)> {
        self.span.address(addr, size)
    }
    fn zero_page(&self) -> u64 {
        self.span.zero
    }
}

/// Whether a compute program's float mode flushes 32-bit denormals
/// (COMPUTE_PGM_RSRC1, SH 0x212: FLOAT_MODE [19:12], its FP32 denormal
/// mode [5:4] 0), as the hardware then does: the reference follows it.
pub fn flushes_f32(o: &crate::shaderlib::Object) -> bool {
    o.sh(0x212).is_some_and(|r| (r >> 12) & 0x30 == 0)
}

/// How two memories after the program compare.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Diff {
    pub dwords: u64,
    /// Differing dwords that are both finite floats within 16 ulps.
    pub float_close: u64,
    pub first: Option<u64>,
}

pub fn compare(a: &[u8], b: &[u8]) -> Diff {
    let mut d = Diff::default();
    for (k, (x, y)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
        if x != y {
            let (u, v) = (u32::from_le_bytes([x[0], x[1], x[2], x[3]]), u32::from_le_bytes([y[0], y[1], y[2], y[3]]));
            d.dwords += 1;
            d.first.get_or_insert(SPAN_BASE + 4 * k as u64);
            let (fu, fv) = (f32::from_bits(u), f32::from_bits(v));
            // (NaN against NaN: implementations write different payloads.)
            if (fu.is_nan() && fv.is_nan()) || (fu.is_finite() && fv.is_finite() && (fu.is_sign_negative() == fv.is_sign_negative()) && (u as i64 - v as i64).abs() <= 16) {
                d.float_close += 1;
            }
        }
    }
    d
}

/// Writes the program's record for the synthetic memory.
pub fn record(w: &Writer, s: &Synth, reg: &mut dyn Registry, code_base: u64) -> Result<Vec<u32>, String> {
    let mut out = vec![0u32; w.dwords()];
    let mut mem = SynthMemory(s);
    let o = w.write(&s.user, code_base, &mut mem, reg, &mut out)?;
    if o.unresolved > 0 || o.unplaced > 0 {
        return Err(format!("record: {o:?}"));
    }
    Ok(out)
}

/// A command's inputs copied from live guest memory (the game's) for a live
/// check: its user data and record, the guest pages its record read, and
/// the buffer ranges it binds with their bytes.
pub struct LiveInputs {
    pub user: Vec<u32>,
    pub record: Vec<u32>,
    /// Guest pages (4 KiB) as they were, for the interpreter.
    pub pages: HashMap<u64, Vec<u8>>,
    /// (resource, base, bytes) the record binds.
    pub ranges: Vec<(usize, u64, u64)>,
    pub code_base: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub local: [u32; 3],
    pub lds_bytes: u32,
    pub wave64: bool,
}

impl LiveInputs {
    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        let mut ok = true;
        for (k, b) in out.iter_mut().enumerate() {
            let a = addr + k as u64;
            match self.pages.get(&(a >> 12)) {
                Some(p) => *b = p[(a & 0xFFF) as usize],
                None => {
                    *b = 0;
                    ok = false;
                }
            }
        }
        ok
    }
}

/// The interpreter's memory for a live check: the copied pages, written in
/// place (a page not copied reads zero and takes no write).
pub struct PageEnv<'a>(pub &'a mut HashMap<u64, Vec<u8>>);
impl rdna::emu::Env for PageEnv<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
        let mut ok = true;
        for (k, b) in out.iter_mut().enumerate() {
            let a = addr + k as u64;
            match self.0.get(&(a >> 12)) {
                Some(p) => *b = p[(a & 0xFFF) as usize],
                None => {
                    *b = 0;
                    ok = false;
                }
            }
        }
        ok
    }
    fn write(&mut self, addr: u64, data: &[u8]) {
        for (k, &b) in data.iter().enumerate() {
            let a = addr + k as u64;
            if let Some(p) = self.0.get_mut(&(a >> 12)) {
                p[(a & 0xFFF) as usize] = b;
            }
        }
    }
    fn texel(&mut self, _t: &[u32; 8], _x: u32, _y: u32, _z: u32, _level: u32) -> Option<[u32; 4]> {
        None
    }
    fn store_texel(&mut self, _t: &[u32; 8], _x: u32, _y: u32, _z: u32, _level: u32, _raw: [u32; 4]) {}
}

/// A native compute module's pipeline for live checks (made once per program).
pub struct LivePipeline {
    pub pipeline: ash::vk::Pipeline,
    pub layout: ash::vk::PipelineLayout,
    pub set_layout: ash::vk::DescriptorSetLayout,
    pub bindings: Vec<rdna::translate::Binding>,
}

/// Makes a program's live-check pipeline: its native module for the
/// dispatch's group size and RSRC2.
pub fn live_pipeline(gpu: &crate::gpu::Gpu, insts: &[rdna::Inst], plan: &Plan, spec: &rdna::translate::Spec) -> Result<LivePipeline, String> {
    let (out, _) = rdna::translate::native::translate_native(insts, plan, spec)?;
    let (set_layout, layout) = gpu.module_layout(&out.bindings)?;
    let (pipeline, _) = gpu.compute_pipeline(&out.spirv, layout)?;
    Ok(LivePipeline { pipeline, layout, set_layout, bindings: out.bindings })
}

/// Runs workgroup 0 of a dispatch both ways on copies of its live inputs:
/// the interpreter over the copied pages, the GPU over per-range copies
/// (the record's address entries pointed at them), and compares the ranges.
pub fn live_check(gpu: &crate::gpu::Gpu, pipe: &LivePipeline, insts: &[rdna::Inst], w: &Writer, inp: &LiveInputs) -> Result<(Diff, String), String> {
    use ash::vk;
    // The interpreter.
    let mut pages = inp.pages.clone();
    rdna::emu::set_flush_f32_denormals((inp.rsrc1 >> 12) & 0x30 == 0);
    let launch = rdna::emu::Launch { wave64: inp.wave64, local_size: inp.local, rsrc2: inp.rsrc2, user: inp.user.clone(), group: [0, 0, 0], lds_bytes: inp.lds_bytes, code_base: inp.code_base, probe: None };
    {
        let mut env = PageEnv(&mut pages);
        let mut g = rdna::emu::Group::new(insts, &mut env, launch);
        g.run(4_000_000).map_err(|e| format!("interpreter: {e}"))?;
    }
    // The GPU: each range copied into one scratch buffer.
    let mut offs = Vec::new();
    let mut total = 0u64;
    for &(_, _, n) in &inp.ranges {
        offs.push(total);
        total = (total + n).next_multiple_of(256);
    }
    let scratch = gpu.buffer(total.max(256), true)?;
    for (k, &(_, base, n)) in inp.ranges.iter().enumerate() {
        let dst = unsafe { std::slice::from_raw_parts_mut(scratch.ptr.add(offs[k] as usize), n as usize) };
        inp.read(base, dst);
    }
    let zero = gpu.buffer(4096, true)?;
    unsafe { std::ptr::write_bytes(zero.ptr, 0, 4096) };
    let mut rec = inp.record.clone();
    // The record's zero page, and each range's address entry.
    let at = w.address_entry(0) - rdna::translate::ADDR_HEADER_DWORDS as usize;
    rec[at] = zero.address as u32;
    rec[at + 1] = (zero.address >> 32) as u32;
    for (k, &(r, _, n)) in inp.ranges.iter().enumerate() {
        let e = w.address_entry(r);
        let va = scratch.address + offs[k];
        rec[e] = va as u32;
        rec[e + 1] = (va >> 32) as u32;
        rec[e + 2] = rec[e + 2].min(n as u32);
    }
    let recbuf = gpu.buffer(4 * rec.len() as u64, true)?;
    unsafe { std::ptr::copy_nonoverlapping(rec.as_ptr() as *const u8, recbuf.ptr, 4 * rec.len()) };
    let gds = gpu.buffer(rdna::translate::GDS_BYTES as u64, true)?;
    let watch = gpu.buffer(4 * rdna::translate::WATCHDOG_DWORDS as u64, true)?;
    let debug = gpu.buffer(4096, true)?;
    unsafe {
        std::ptr::write_bytes(gds.ptr, 0, rdna::translate::GDS_BYTES as usize);
        std::ptr::write_bytes(watch.ptr, 0, 4 * rdna::translate::WATCHDOG_DWORDS as usize);
    }
    let mut binds = Vec::new();
    for b in &pipe.bindings {
        use rdna::translate::BindingKind as K;
        match b.kind {
            K::SgprData => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, recbuf.buffer, recbuf.size)),
            K::Gds => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, gds.buffer, gds.size)),
            K::Watchdog => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, watch.buffer, watch.size)),
            K::Debug => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, debug.buffer, debug.size)),
            _ => {}
        }
    }
    let (pool, set0) = gpu.buffer_set(pipe.set_layout, &binds)?;
    let heap = gpu.heap_set;
    let r = gpu.run(|d, cb| unsafe {
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &[set0, heap], &[]);
        d.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::ALL, 0, &[0u8; 16]);
        d.cmd_dispatch(cb, 1, 1, 1);
    });
    let fired = unsafe { *(watch.ptr as *const u32) } != 0;
    // Compare each range: the GPU's copy against the interpreter's pages.
    let mut d = Diff::default();
    let mut detail = Vec::new();
    if r.is_ok() && !fired {
        for (k, &(_, base, n)) in inp.ranges.iter().enumerate() {
            let g = unsafe { std::slice::from_raw_parts(scratch.ptr.add(offs[k] as usize), n as usize) };
            let mut e = vec![0u8; n as usize];
            let probe = LiveInputs { pages: pages.clone(), user: Vec::new(), record: Vec::new(), ranges: Vec::new(), code_base: 0, rsrc1: 0, rsrc2: 0, local: [1; 3], lds_bytes: 0, wave64: true };
            probe.read(base, &mut e);
            let x = compare(g, &e);
            d.dwords += x.dwords;
            d.float_close += x.float_close;
            if d.first.is_none() {
                d.first = x.first.map(|a| a - SPAN_BASE + base);
            }
            if x.dwords > 0 && detail.len() < 3 {
                let mut was = vec![0u8; n as usize];
                inp.read(base, &mut was);
                let rd = |b: &[u8], k: usize| u32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]);
                for k in 0..(n as usize / 4) {
                    if rd(g, k) != rd(&e, k) && detail.len() < 3 {
                        detail.push(format!("{:#x}: was {:#x}, GPU {:#x}, interpreter {:#x}", base + 4 * k as u64, rd(&was, k), rd(g, k), rd(&e, k)));
                    }
                }
            }
        }
    }
    unsafe { gpu.device.destroy_descriptor_pool(pool, None) };
    for b in [scratch, zero, recbuf, gds, watch, debug] {
        gpu.free_buffer(b);
    }
    r?;
    if fired {
        return Err("the loop watchdog fired".into());
    }
    Ok((d, detail.join("; ")))
}

/// A job file of the runtime's `native replay` (its `replay_job_file`): one dispatch, its spec as
/// the executor made it, its memory before it ran and the game's GPU's bytes after.
struct ReplayJobFile {
    hash: u64,
    flip: u64,
    wave64: bool,
    local: [u32; 3],
    rsrc2: u32,
    groups: [u32; 3],
    code: u64,
    spec: String,
    user: Vec<u32>,
    ranges: Vec<(usize, u64, u64)>,
    /// The record's guest pages (page number, 4 KiB).
    pages: HashMap<u64, Vec<u8>>,
    /// The merged regions: base, the bytes before, the game's GPU's bytes after.
    regions: Vec<(u64, Vec<u8>, Vec<u8>)>,
}

fn read_replay_job(path: &std::path::Path) -> Result<ReplayJobFile, String> {
    struct Rd<'a>(&'a [u8], usize);
    impl Rd<'_> {
        fn bytes(&mut self, n: usize) -> Result<&[u8], String> {
            let s = self.0.get(self.1..self.1 + n).ok_or("the job file ends early")?;
            self.1 += n;
            Ok(s)
        }
        fn u32(&mut self) -> Result<u32, String> {
            Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
        }
        fn u64(&mut self) -> Result<u64, String> {
            Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
        }
        fn words(&mut self) -> Result<Vec<u32>, String> {
            let n = self.u32()? as usize;
            (0..n).map(|_| self.u32()).collect()
        }
    }
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut r = Rd(&b, 0);
    if r.bytes(4)? != b"RPJ1" {
        return Err("not a replay job file".into());
    }
    let (hash, flip) = (r.u64()?, r.u64()?);
    let wave64 = r.u32()? != 0;
    let local = [r.u32()?, r.u32()?, r.u32()?];
    let rsrc2 = r.u32()?;
    let groups = [r.u32()?, r.u32()?, r.u32()?];
    let _cond = (r.u32()?, r.u32()?);
    let code = r.u64()?;
    let n = r.u32()? as usize;
    let spec = String::from_utf8_lossy(r.bytes(n)?).into_owned();
    let user = r.words()?;
    let _record = r.words()?;
    let n = r.u32()? as usize;
    let mut ranges = Vec::new();
    for _ in 0..n {
        ranges.push((r.u32()? as usize, r.u64()?, r.u64()?));
    }
    let n = r.u32()? as usize;
    let mut pages = HashMap::new();
    for _ in 0..n {
        let p = r.u64()?;
        let len = r.u32()? as usize;
        pages.insert(p, r.bytes(len)?.to_vec());
    }
    let n = r.u32()? as usize;
    let mut regions = Vec::new();
    for _ in 0..n {
        let a = r.u64()?;
        let len = r.u64()? as usize;
        let before = r.bytes(len)?.to_vec();
        let after = r.bytes(len)?.to_vec();
        regions.push((a, before, after));
    }
    Ok(ReplayJobFile { hash, flip, wave64, local, rsrc2, groups, code, spec, user, ranges, pages, regions })
}

/// Guest memory as a replay's pages (page number, 4 KiB): the record writer's view.
struct PagesMemory<'a>(&'a HashMap<u64, Vec<u8>>);
impl Memory for PagesMemory<'_> {
    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
        for (k, o) in out.iter_mut().enumerate() {
            let a = addr + 4 * k as u64;
            let Some(p) = self.0.get(&(a >> 12)) else { return false };
            let i = (a & 0xFFF) as usize;
            *o = u32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
        }
        true
    }
}

/// Every guest address its own (a replay's record: its address entries pointed at the copies of
/// the ranges afterwards).
struct AnyAddress;
impl Registry for AnyAddress {
    fn image(&mut self, _t: &[u32; 8], _view: View) -> Result<u32, String> {
        Err("images are not part of a replay check".into())
    }
    fn sampler(&mut self, _s: &[u32; 4], _compare: bool) -> Result<u32, String> {
        Err("samplers are not part of a replay check".into())
    }
    fn address(&mut self, addr: u64, size: u64) -> Option<(u64, u64)> {
        Some((addr, size.max(4)))
    }
    fn zero_page(&self) -> u64 {
        0
    }
}

fn page_bytes(pages: &HashMap<u64, Vec<u8>>, addr: u64, n: usize) -> Vec<u8> {
    (0..n as u64).map(|k| pages.get(&((addr + k) >> 12)).map_or(0, |p| p[((addr + k) & 0xFFF) as usize])).collect()
}

fn page_write(pages: &mut HashMap<u64, Vec<u8>>, addr: u64, data: &[u8]) {
    for (k, &b) in data.iter().enumerate() {
        let a = addr + k as u64;
        pages.entry(a >> 12).or_insert_with(|| vec![0u8; 4096])[(a & 0xFFF) as usize] = b;
    }
}

/// `native-gpu replay-check <job file> [<game folder>]` (diagnosis): a dispatch the runtime's
/// `native replay` wrote as a job file run again here, every workgroup, from its memory before the
/// game's dispatch (the record's pages and the ranges' bytes): on the GPU through the program's
/// native module with the spec the executor made for it, without its store marks and counts
/// (`NATIVE_REPLAY_SPEC=<field>=0|1,...` changes its switches: wave_sg, lean_loads, smem_groups,
/// dom_nest, lockstep_off, per_lane, sg_waves, smem_wide, lane_guards, reg_vars, known_active,
/// hw_bounds, lane_votes, sg_appends), and in the interpreter. Each range compared: here against
/// the interpreter, here against the game's GPU, the game's GPU against the interpreter; here's
/// bytes written beside the job file (`-here.bin`).
pub fn replay_check(args: Vec<String>, cwd: &std::path::Path) {
    use crate::shaderlib;
    use ash::vk;
    let mut it = args.into_iter();
    let Some(job_path) = it.next().map(std::path::PathBuf::from) else {
        eprintln!("usage: native-gpu replay-check <job file> [<game folder>]");
        std::process::exit(2);
    };
    let Some(root) = it.next().map(std::path::PathBuf::from).or_else(|| crate::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    fn fail(e: impl std::fmt::Display) -> ! {
        eprintln!("replay-check: {e}");
        std::process::exit(1)
    }
    let job = read_replay_job(&job_path).unwrap_or_else(|e| fail(e));
    let (bundles, _) = shaderlib::read_game(&root);
    let mut found = None;
    'find: for b in &bundles {
        for p in &b.programs {
            let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
            if o.kind() != shaderlib::Kind::Compute {
                continue;
            }
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let code = p.code.get(start..).unwrap_or(&[]);
            let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
            if shaderlib::hash_words(&code[..end]) == job.hash {
                found = Some(p);
                break 'find;
            }
        }
    }
    let Some(p) = found else { fail(format!("program {:016x} not in the game's library", job.hash)) };
    let pp = crate::compile::prepare(p).unwrap_or_else(|e| fail(format!("prepare: {e}")));
    let obj = shaderlib::Object::parse(&p.object).unwrap();
    let mut spec = rdna::translate::Spec::from_words(&job.spec).unwrap_or_else(|| fail("the job's spec line"));
    // (The live check's harness binds no store marks or counts.)
    spec.write_marks = false;
    spec.marks_held = false;
    spec.touch_test = false;
    spec.marks_part = false;
    spec.mark_twice = false;
    spec.marks_call = false;
    spec.exec_counts = false;
    // (Loads and buffers the shader resolves itself read guest memory through the game's page
    // table or mirror, which this check does not have: their addresses would be wild ones (a
    // device loss, the first try). Here the record writer resolves them from the job's pages.)
    if spec.gpu_loads != 0 || spec.gpu_res != 0 {
        println!("the game's spec resolves loads {:#x} and buffers {:#x} on the GPU: here on the CPU from the job's pages", spec.gpu_loads, spec.gpu_res);
        spec.gpu_loads = 0;
        spec.gpu_res = 0;
    }
    let changes = std::env::var("NATIVE_REPLAY_SPEC").unwrap_or_default();
    for c in changes.split(',').map(str::trim).filter(|c| !c.is_empty()) {
        let Some((k, v)) = c.split_once('=') else { fail(format!("NATIVE_REPLAY_SPEC: {c}")) };
        let v = v == "1";
        let f: &mut bool = match k {
            "wave_sg" => &mut spec.wave_sg,
            "lean_loads" => &mut spec.lean_loads,
            "smem_groups" => &mut spec.smem_groups,
            "dom_nest" => &mut spec.dom_nest,
            "lockstep_off" => &mut spec.lockstep_off,
            "per_lane" => &mut spec.per_lane,
            "sg_waves" => &mut spec.sg_waves,
            "smem_wide" => &mut spec.smem_wide,
            "lane_guards" => &mut spec.lane_guards,
            "reg_vars" => &mut spec.reg_vars,
            "known_active" => &mut spec.known_active,
            "hw_bounds" => &mut spec.hw_bounds,
            "lane_votes" => &mut spec.lane_votes,
            "sg_appends" => &mut spec.sg_appends,
            _ => fail(format!("NATIVE_REPLAY_SPEC: no switch {k}")),
        };
        *f = v;
    }
    // (`NATIVE_REPLAY_DUMP=<pc>:<workgroup x>`: the registers of that workgroup's invocations after
    // the instruction at pc, as `Spec::dump` writes them, printed after the run: EXEC, VCC, s4-s5,
    // s16, SCC, v6 and v7 of each invocation (with the wave as one subgroup, its low half's).)
    // (A third field names the registers to print: `v5+s8+exec+vcc+scc`.)
    let dump_regs: Vec<String> = std::env::var("NATIVE_REPLAY_DUMP").ok().and_then(|d| d.splitn(3, ':').nth(2).map(|r| r.split('+').map(str::to_string).collect())).unwrap_or_default();
    let dump = std::env::var("NATIVE_REPLAY_DUMP").ok().and_then(|d| {
        let mut f = d.splitn(3, ':');
        let (pc, g) = (f.next()?, f.next()?);
        Some((u32::from_str_radix(pc.trim_start_matches("0x"), 16).ok()?, g.parse::<u32>().ok()?))
    });
    if let Some((pc, g)) = dump {
        spec.dump = Some((pc, [g, 0, 0]));
    }
    // Memory before the dispatch: the record's pages, the regions' bytes over them.
    let mut pages = job.pages.clone();
    for (a, before, _) in &job.regions {
        page_write(&mut pages, *a, before);
    }
    let layout = rdna::translate::native::layout(&pp.insts, &pp.plan, &spec).unwrap_or_else(|e| fail(format!("layout: {e}")));
    let w = Writer::new(&pp.plan, &spec, &layout);
    let mut rec = vec![0u32; w.dwords()];
    let o = w.write(&job.user, job.code, &mut PagesMemory(&pages), &mut AnyAddress, &mut rec).unwrap_or_else(|e| fail(format!("record: {e}")));
    if o.unresolved > 0 || o.unplaced > 0 {
        fail(format!("record: {o:?}"));
    }
    let ranges = w.buffer_ranges(&job.user, job.code, &mut PagesMemory(&pages));
    if ranges != job.ranges {
        println!("the ranges here differ from the game's: here {ranges:x?}, the game's {:x?}", job.ranges);
    }
    let gpu = crate::gpu::Gpu::new().unwrap_or_else(|e| fail(e));
    let pipe = live_pipeline(&gpu, &pp.insts, &pp.plan, &spec).unwrap_or_else(|e| fail(format!("pipeline: {e}")));
    let t = rdna::translate::native::translate_native(&pp.insts, &pp.plan, &spec).map(|(o, _)| format!("lockstep {}, wave masks {}, subgroup waves {}, the wave as one subgroup {}, subgroup appends {}", o.lockstep, o.wave_masks, o.sg_waves, o.wave_sg, o.sg_appends)).unwrap_or_default();
    println!("program {:016x} at the game's flip {}: {} instructions, group {:?}, {:?} workgroups; modes: {t}", job.hash, job.flip, pp.insts.len(), job.local, job.groups);
    // The GPU: the merged regions copied into one buffer (each at its base's offset modulo 256),
    // each range's address entry pointed into its region.
    let mut offs = Vec::new();
    let mut total = 0u64;
    for (a, before, _) in &job.regions {
        let off = total.next_multiple_of(256) + (a & 255);
        offs.push(off);
        total = off + before.len() as u64;
    }
    let scratch = gpu.buffer(total.max(256), true).unwrap_or_else(|e| fail(e));
    for (k, (_, before, _)) in job.regions.iter().enumerate() {
        unsafe { std::ptr::copy_nonoverlapping(before.as_ptr(), scratch.ptr.add(offs[k] as usize), before.len()) };
    }
    let region_of = |base: u64, n: u64| job.regions.iter().position(|(a, b, _)| base >= *a && base + n <= *a + b.len() as u64);
    let zero = gpu.buffer(4096, true).unwrap_or_else(|e| fail(e));
    unsafe { std::ptr::write_bytes(zero.ptr, 0, 4096) };
    let at = w.address_entry(0) - rdna::translate::ADDR_HEADER_DWORDS as usize;
    rec[at] = zero.address as u32;
    rec[at + 1] = (zero.address >> 32) as u32;
    for &(r, base, n) in &ranges {
        let Some(k) = region_of(base, n) else { fail(format!("range {base:#x}+{n:#x} in no region")) };
        let e = w.address_entry(r);
        let va = scratch.address + offs[k] + (base - job.regions[k].0);
        rec[e] = va as u32;
        rec[e + 1] = (va >> 32) as u32;
        rec[e + 2] = rec[e + 2].min(n as u32);
    }
    // (Every buffer the program addresses bound to this check's memory, or no dispatch: a guest
    // address left in an entry is a wild device address.)
    for (i, r) in pp.plan.resources.iter().enumerate() {
        if matches!(r.kind, ResKind::Buffer | ResKind::Global) && !ranges.iter().any(|&(x, _, _)| x == i) {
            fail(format!("resource {i} ({:?}) has no range bound here", r.kind));
        }
    }
    let recbuf = gpu.buffer(4 * rec.len() as u64, true).unwrap_or_else(|e| fail(e));
    unsafe { std::ptr::copy_nonoverlapping(rec.as_ptr() as *const u8, recbuf.ptr, 4 * rec.len()) };
    let gds = gpu.buffer(rdna::translate::GDS_BYTES as u64, true).unwrap_or_else(|e| fail(e));
    let watch = gpu.buffer(4 * rdna::translate::WATCHDOG_DWORDS as u64, true).unwrap_or_else(|e| fail(e));
    let dump_bytes = 4 * 64 * rdna::translate::DUMP_STRIDE as u64;
    let debug = gpu.buffer(dump_bytes, true).unwrap_or_else(|e| fail(e));
    unsafe { std::ptr::write_bytes(debug.ptr, 0, dump_bytes as usize) };
    unsafe {
        std::ptr::write_bytes(gds.ptr, 0, rdna::translate::GDS_BYTES as usize);
        std::ptr::write_bytes(watch.ptr, 0, 4 * rdna::translate::WATCHDOG_DWORDS as usize);
    }
    let mut binds = Vec::new();
    for b in &pipe.bindings {
        use rdna::translate::BindingKind as K;
        match b.kind {
            K::SgprData => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, recbuf.buffer, recbuf.size)),
            K::Gds => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, gds.buffer, gds.size)),
            K::Watchdog => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, watch.buffer, watch.size)),
            K::Debug => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, debug.buffer, debug.size)),
            K::Address(_) => {}
            ref k => fail(format!("binding {k:?} not part of a replay check")),
        }
    }
    let (pool, set0) = gpu.buffer_set(pipe.set_layout, &binds).unwrap_or_else(|e| fail(e));
    let heap = gpu.heap_set;
    let g = job.groups;
    gpu.run(|d, cb| unsafe {
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &[set0, heap], &[]);
        d.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::ALL, 0, &[0u8; 16]);
        d.cmd_dispatch(cb, g[0], g[1], g[2]);
    })
    .unwrap_or_else(|e| fail(format!("GPU: {e}")));
    if unsafe { *(watch.ptr as *const u32) } != 0 {
        println!("the loop watchdog fired");
    }
    if let Some((pc, g)) = dump {
        let d = unsafe { std::slice::from_raw_parts(debug.ptr as *const u32, dump_bytes as usize / 4) };
        println!("registers after {pc:#x} in workgroup {g} (invocation: times, EXEC, VCC, s4-s5, s16, SCC, v6, v7):");
        for li in 0..64usize {
            let r = &d[li * rdna::translate::DUMP_STRIDE as usize..];
            if r[385] == 0 {
                continue;
            }
            if dump_regs.is_empty() {
                println!("  {li:2}: {} exec {:08x}:{:08x} vcc {:08x}:{:08x} s4 {:08x}:{:08x} s16 {:08x} scc {} v6 {:x} v7 {:x}", r[385], r[256 + 127], r[256 + 126], r[256 + 107], r[256 + 106], r[256 + 5], r[256 + 4], r[256 + 16], r[384], r[6], r[7]);
                continue;
            }
            let mut line = format!("  {li:2}: {}", r[385]);
            for n in &dump_regs {
                let v = match n.as_str() {
                    "exec" => format!("{:08x}:{:08x}", r[256 + 127], r[256 + 126]),
                    "vcc" => format!("{:08x}:{:08x}", r[256 + 107], r[256 + 106]),
                    "scc" => format!("{}", r[384]),
                    x if x.starts_with('s') => x[1..].parse::<usize>().map(|k| format!("{:08x}", r[256 + k])).unwrap_or_default(),
                    x if x.starts_with('v') => x[1..].parse::<usize>().map(|k| format!("{:08x}", r[k])).unwrap_or_default(),
                    _ => String::new(),
                };
                line.push_str(&format!(" {n} {v}"));
            }
            println!("{line}");
        }
    }
    // The interpreter, every workgroup.
    rdna::emu::set_flush_f32_denormals(flushes_f32(&obj));
    let mut epages = pages.clone();
    let t0 = std::time::Instant::now();
    {
        let mut env = PageEnv(&mut epages);
        for z in 0..g[2] {
            for y in 0..g[1] {
                for x in 0..g[0] {
                    let launch = rdna::emu::Launch { wave64: job.wave64, local_size: job.local, rsrc2: job.rsrc2, user: job.user.clone(), group: [x, y, z], lds_bytes: ((job.rsrc2 >> 15) & 0x1FF) * 512, code_base: job.code, probe: None };
                    let mut grp = rdna::emu::Group::new(&pp.insts, &mut env, launch);
                    if let Err(e) = grp.run(4_000_000) {
                        fail(format!("interpreter, workgroup [{x}, {y}, {z}]: {e}"));
                    }
                }
            }
        }
    }
    println!("the interpreter: {} workgroups in {:.1} s", g.iter().map(|&x| x as u64).product::<u64>(), t0.elapsed().as_secs_f64());
    let rd = |b: &[u8], i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
    let mut all = [0u64; 3];
    for (k, (a, before, game)) in job.regions.iter().enumerate() {
        let n = before.len();
        let here = unsafe { std::slice::from_raw_parts(scratch.ptr.add(offs[k] as usize), n) }.to_vec();
        let emu = page_bytes(&epages, *a, n);
        let (mut here_emu, mut here_game, mut game_emu, mut ch) = (0u64, 0u64, 0u64, [0u64; 3]);
        let mut first = Vec::new();
        for i in 0..n / 4 {
            let (b, h, gm, e) = (rd(before, i), rd(&here, i), rd(game, i), rd(&emu, i));
            ch[0] += (h != b) as u64;
            ch[1] += (gm != b) as u64;
            ch[2] += (e != b) as u64;
            here_emu += (h != e) as u64;
            here_game += (h != gm) as u64;
            game_emu += (gm != e) as u64;
            if h != e && first.len() < 4 {
                first.push(format!("+{:#x}: before {b:#x}, here {h:#x}, the game's GPU {gm:#x}, interpreter {e:#x}", 4 * i));
            }
        }
        all[0] += here_emu;
        all[1] += here_game;
        all[2] += game_emu;
        println!("[{a:#x}, +{n:#x}): changed here {}, by the game's GPU {}, by the interpreter {}; unlike: here and the interpreter {here_emu}, here and the game's GPU {here_game}, the game's GPU and the interpreter {game_emu}{}{}", ch[0], ch[1], ch[2], if first.is_empty() { "" } else { ": " }, first.join("; "));
        let f = job_path.with_file_name(format!("replay-{:016x}-{a:x}-f{}-here.bin", job.hash, job.flip));
        let _ = std::fs::write(f, &here);
    }
    println!("in all: here and the interpreter {} dwords unlike, here and the game's GPU {}, the game's GPU and the interpreter {}", all[0], all[1], all[2]);
    unsafe { gpu.device.destroy_descriptor_pool(pool, None) };
    for b in [scratch, zero, recbuf, gds, watch, debug] {
        gpu.free_buffer(b);
    }
}

/// `native-gpu emu-check`: the CPU half of [`exec_check`] alone (no GPU):
/// synthetic memory for each program, the interpreter's run and the record
/// writer's record, counted. A check of the harness itself.
pub fn emu_check(args: Vec<String>, cwd: &std::path::Path) {
    use crate::shaderlib;
    let (mut every, mut root) = (40usize, None);
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--every" => every = it.next().and_then(|v| v.parse().ok()).unwrap_or(40).max(1),
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(root) = root.or_else(|| crate::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    let (bundles, _) = shaderlib::read_game(&root);
    let mut seen = std::collections::HashSet::new();
    let mut tally = std::collections::BTreeMap::<String, u32>::new();
    let mut n = 0usize;
    let mut steps = Vec::new();
    for b in &bundles {
        for p in &b.programs {
            let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
            if o.kind() != shaderlib::Kind::Compute {
                continue;
            }
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let code = p.code.get(start..).unwrap_or(&[]);
            let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
            let h = shaderlib::hash_words(&code[..end]);
            if !seen.insert(h) {
                continue;
            }
            n += 1;
            if n % every != 0 {
                continue;
            }
            let mut count = |k: String| *tally.entry(k).or_insert(0) += 1;
            let Ok(pp) = crate::compile::prepare(p) else {
                count("prepare".into());
                continue;
            };
            if !pp.plan.errors.is_empty() || pp.plan.resources.iter().any(|r| !matches!(r.kind, ResKind::Buffer | ResKind::Global)) {
                count("images, samplers or plan errors".into());
                continue;
            }
            let Some(synth) = synthesize(&pp.plan, pp.spec.user_sgprs, h) else {
                count("memory that fits the plan".into());
                continue;
            };
            let layout = rdna::translate::native::layout(&pp.insts, &pp.plan, &pp.spec).expect("layout");
            let w = Writer::new(&pp.plan, &pp.spec, &layout);
            let mut reg = SpanRegistry { device_base: 0xD000_0000_0000, zero: 0xD100_0000_0000 };
            if let Err(e) = record(&w, &synth, &mut reg, 0x10_0880_0000) {
                if tally.get("record").copied().unwrap_or(0) < 3 {
                    println!("record failed for {h:016x}: {e}");
                }
                *tally.entry("record".into()).or_insert(0) += 1;
                continue;
            }
            let mut ref_mem = Synth { mem: synth.mem.clone(), ..Synth::new(0, 1) };
            rdna::emu::set_flush_f32_denormals(flushes_f32(&o));
            let launch = rdna::emu::Launch { wave64: pp.spec.wave64, local_size: pp.spec.cs_local_size, rsrc2: pp.spec.cs_rsrc2, user: synth.user.clone(), group: [0, 0, 0], lds_bytes: o.lds_bytes(), code_base: 0x10_0880_0000, probe: None };
            let ran = {
                let mut env = EmuEnv(&mut ref_mem);
                let mut g = rdna::emu::Group::new(&pp.insts, &mut env, launch);
                g.run(4_000_000).map(|()| g.steps)
            };
            match ran {
                Ok(s) => {
                    steps.push(s);
                    let changed = compare(&synth.mem, &ref_mem.mem).dwords;
                    count(if changed > 0 { "ran, wrote memory".into() } else { "ran, wrote nothing".into() });
                }
                Err(e) => count(format!("interpreter: {}", e.chars().take(60).collect::<String>())),
            }
        }
    }
    steps.sort_unstable();
    let med = steps.get(steps.len() / 2).copied().unwrap_or(0);
    println!("emu-check: every {every}th of {n} compute programs: {}; interpreter steps p50 {med}", tally.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
}

/// `native-gpu exec-check`: every `--every`th distinct compute program of
/// the library that binds buffers only, run on synthetic memory by the
/// interpreter and on the GPU (one workgroup each), the memories compared.
pub fn exec_check(args: Vec<String>, cwd: &std::path::Path) {
    use crate::shaderlib;
    use ash::vk;
    let (mut every, mut max, mut root, mut images) = (40usize, usize::MAX, None, false);
    let mut only: Vec<u64> = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--every" => every = it.next().and_then(|v| v.parse().ok()).unwrap_or(40).max(1),
            "--max" => max = it.next().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            "--images" => images = true,
            // `--hash <h>[,<h>...]`: these programs alone (every one of them).
            "--hash" => only = it.next().unwrap_or_default().split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect(),
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(root) = root.or_else(|| crate::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    let gpu = match crate::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    println!("device: {}", gpu.name);
    let (bundles, _) = shaderlib::read_game(&root);
    let mut seen = std::collections::HashSet::new();
    let mut progs = Vec::new();
    for b in &bundles {
        for p in &b.programs {
            let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
            if o.kind() != shaderlib::Kind::Compute {
                continue;
            }
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let code = p.code.get(start..).unwrap_or(&[]);
            let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
            let h = shaderlib::hash_words(&code[..end]);
            if seen.insert(h) {
                progs.push((b.origin.name(), h, p));
            }
        }
    }
    let mirror = gpu.buffer(SPAN_BYTES, true).expect("mirror");
    let zero = gpu.buffer(4096, true).expect("zero page");
    unsafe { std::ptr::write_bytes(zero.ptr, 0, 4096) };
    let gds = gpu.buffer(rdna::translate::GDS_BYTES as u64, true).expect("gds");
    let watch = gpu.buffer(4 * rdna::translate::WATCHDOG_DWORDS as u64, true).expect("watchdog");
    let debug = gpu.buffer(4096, true).expect("debug");
    let code_base = 0x10_0880_0000u64;
    let mut lines = Vec::new();
    let (mut exact, mut close, mut differ, mut tried) = (0u32, 0u32, 0u32, 0usize);
    let mut skipped = std::collections::BTreeMap::<String, u32>::new();
    let mut skip = |why: &str| *skipped.entry(why.to_string()).or_insert(0) += 1;
    for (n, &(origin, h, p)) in progs.iter().enumerate() {
        if (only.is_empty() && n % every != 0) || (!only.is_empty() && !only.contains(&h)) || tried >= max {
            continue;
        }
        let Ok(mut pp) = crate::compile::prepare(p) else {
            skip("prepare");
            continue;
        };
        // (`NATIVE_CHECK_DOM_NEST=1`: the translation with each block nested in its dominator's
        // region, `Spec::dom_nest`, as the runtime's programs have it.)
        pp.spec.dom_nest = std::env::var("NATIVE_CHECK_DOM_NEST").ok().as_deref() == Some("1");
        // (`NATIVE_CHECK_RUNTIME=1`: the forms the runtime gives its compute programs by default,
        // the wave as one subgroup where lockstep mode takes the program (`Spec::wave_sg`), the
        // lean loads and the scalar loads in groups.)
        if std::env::var("NATIVE_CHECK_RUNTIME").ok().as_deref() == Some("1") {
            pp.spec.wave_sg = true;
            pp.spec.lean_loads = true;
            pp.spec.smem_groups = true;
        }
        if !pp.plan.errors.is_empty() || pp.plan.resources.iter().any(|r| !matches!(r.kind, ResKind::Buffer | ResKind::Global | ResKind::Image | ResKind::Sampler)) {
            skip("image tables or plan errors");
            continue;
        }
        let threads: u32 = pp.spec.cs_local_size.iter().product();
        if threads == 0 || threads > 1024 || pp.spec.user_sgprs > 16 {
            skip("group size or user data");
            continue;
        }
        let with_images = pp.plan.resources.iter().any(|r| matches!(r.kind, ResKind::Image | ResKind::Sampler));
        if with_images && !images {
            skip("images or samplers (--images to include them)");
            continue;
        }
        let Some(synth) = synthesize_with(&pp.plan, Some(&pp.spec.resources), pp.spec.user_sgprs, h) else {
            skip(if with_images { "images other than sampled 2D float, or memory that fits the plan" } else { "memory that fits the plan" });
            continue;
        };
        tried += 1;
        // The reference.
        let obj = shaderlib::Object::parse(&p.object).unwrap();
        let mut ref_mem = Synth { mem: synth.mem.clone(), ..Synth::new(0, 1) };
        rdna::emu::set_flush_f32_denormals(flushes_f32(&obj));
        let launch = rdna::emu::Launch { wave64: pp.spec.wave64, local_size: pp.spec.cs_local_size, rsrc2: pp.spec.cs_rsrc2, user: synth.user.clone(), group: [0, 0, 0], lds_bytes: obj.lds_bytes(), code_base, probe: None };
        let emu = {
            let mut env = EmuEnv(&mut ref_mem);
            let mut g = rdna::emu::Group::new(&pp.insts, &mut env, launch);
            g.run(4_000_000)
        };
        if let Err(e) = emu {
            skip(&format!("interpreter: {}", e.chars().take(48).collect::<String>()));
            continue;
        }
        // The native module.
        let (out, layout) = match crate::compile::compile(&pp) {
            Ok(x) => x,
            Err(e) => {
                skip(&format!("compile: {e}"));
                continue;
            }
        };
        let w = Writer::new(&pp.plan, &pp.spec, &layout);
        let mut reg = HeapRegistry::new(&gpu, &synth, SpanRegistry { device_base: mirror.address, zero: zero.address });
        let rec = match record(&w, &synth, &mut reg, code_base) {
            Ok(r) => r,
            Err(e) => {
                skip(&e);
                continue;
            }
        };
        let recbuf = gpu.buffer(4 * rec.len() as u64, true).expect("record");
        unsafe {
            std::ptr::copy_nonoverlapping(rec.as_ptr() as *const u8, recbuf.ptr, 4 * rec.len());
            std::ptr::copy_nonoverlapping(synth.mem.as_ptr(), mirror.ptr, synth.mem.len());
            std::ptr::write_bytes(gds.ptr, 0, rdna::translate::GDS_BYTES as usize);
            std::ptr::write_bytes(watch.ptr, 0, 4 * rdna::translate::WATCHDOG_DWORDS as usize);
        }
        let (set0l, playout) = match gpu.module_layout(&out.bindings) {
            Ok(x) => x,
            Err(e) => {
                skip(&e);
                gpu.free_buffer(recbuf);
                continue;
            }
        };
        let mut binds = Vec::new();
        let mut bad = None;
        for b in &out.bindings {
            use rdna::translate::BindingKind as K;
            match b.kind {
                K::SgprData => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, recbuf.buffer, recbuf.size)),
                K::Gds => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, gds.buffer, gds.size)),
                K::Watchdog => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, watch.buffer, watch.size)),
                K::Debug => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, debug.buffer, debug.size)),
                K::Address(_) => {}
                ref k => bad = Some(format!("binding {k:?}")),
            }
        }
        if let Some(e) = bad {
            skip(&e);
            gpu.free_buffer(recbuf);
            unsafe {
                gpu.device.destroy_pipeline_layout(playout, None);
                gpu.device.destroy_descriptor_set_layout(set0l, None);
            }
            continue;
        }
        let (pool, set0) = gpu.buffer_set(set0l, &binds).expect("set 0");
        let pipe = match gpu.compute_pipeline(&out.spirv, playout) {
            Ok((p, _)) => p,
            Err(e) => {
                skip(&e);
                gpu.free_buffer(recbuf);
                continue;
            }
        };
        let heap = gpu.heap_set;
        let r = gpu.run(|d, cb| unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, playout, 0, &[set0, heap], &[]);
            d.cmd_push_constants(cb, playout, vk::ShaderStageFlags::ALL, 0, &[0u8; 16]);
            d.cmd_dispatch(cb, 1, 1, 1);
        });
        unsafe {
            gpu.device.destroy_pipeline(pipe, None);
            gpu.device.destroy_pipeline_layout(playout, None);
            gpu.device.destroy_descriptor_pool(pool, None);
            gpu.device.destroy_descriptor_set_layout(set0l, None);
        }
        gpu.free_buffer(recbuf);
        if let Err(e) = r {
            println!("{origin} {h:016x}: GPU: {e}");
            skip("GPU error (stopped)");
            break;
        }
        let wd = unsafe { *(watch.ptr as *const u32) };
        if wd != 0 {
            skip("the loop watchdog fired");
            continue;
        }
        let gpu_mem = unsafe { std::slice::from_raw_parts(mirror.ptr, SPAN_BYTES as usize) };
        let d = compare(gpu_mem, &ref_mem.mem);
        let line = if d.dwords == 0 {
            exact += 1;
            format!("{origin} {h:016x}: {} instructions: equal", pp.insts.len())
        } else if d.float_close == d.dwords {
            close += 1;
            format!("{origin} {h:016x}: {} instructions: {} dwords differ, all floats within 16 ulps", pp.insts.len(), d.dwords)
        } else {
            differ += 1;
            let mut shown = Vec::new();
            for (k, (x, y)) in gpu_mem.chunks_exact(4).zip(ref_mem.mem.chunks_exact(4)).enumerate() {
                if x != y && shown.len() < 3 {
                    let a = SPAN_BASE + 4 * k as u64;
                    let rd = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    shown.push(format!("{a:#x}: was {:#x}, GPU {:#x}, interpreter {:#x}", synth.r32(a).unwrap_or(0), rd(x), rd(y)));
                }
            }
            format!("{origin} {h:016x}: {} instructions: {} dwords differ ({} float-close): {}", pp.insts.len(), d.dwords, d.float_close, shown.join("; "))
        };
        println!("{line}");
        lines.push(line);
    }
    let summary = format!(
        "exec-check on {}: {} programs run both ways: {exact} equal, {close} within float tolerance, {differ} different; left out: {}",
        gpu.name,
        exact + close + differ,
        skipped.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ")
    );
    println!("{summary}");
    let out = cwd.join("local-data").join("native");
    if std::fs::create_dir_all(&out).is_ok() {
        let _ = std::fs::write(out.join("exec-check.txt"), format!("{summary}\n{}\n", lines.join("\n")));
    }
    for b in [mirror, zero, gds, watch, debug] {
        gpu.free_buffer(b);
    }
}

/// Guest addresses as they are (the in-game records' form, which the
/// executor's `place` points at its mirror): the synthetic span's.
struct GuestSpan;
impl Registry for GuestSpan {
    fn image(&mut self, _t: &[u32; 8], _view: View) -> Result<u32, String> {
        Err("images are not part of this test".into())
    }
    fn sampler(&mut self, _s: &[u32; 4], _compare: bool) -> Result<u32, String> {
        Err("samplers are not part of this test".into())
    }
    fn address(&mut self, addr: u64, _size: u64) -> Option<(u64, u64)> {
        (addr >= SPAN_BASE && addr < SPAN_BASE + SPAN_BYTES).then(|| (addr, SPAN_BASE + SPAN_BYTES - addr))
    }
    fn zero_page(&self) -> u64 {
        0
    }
}

/// `native-gpu exec-test`: the executor's GPU side (`exec::Exec`) on
/// synthetic memory. For sampled compute programs that bind buffers only:
/// the synthetic memory uploaded into the executor's mirror, the record
/// written with guest addresses and placed (`Exec::place`), dispatched
/// through the record ring, the span read back and compared with the
/// interpreter's; then again from the same memory as an indirect dispatch
/// whose arguments a CP write put into the mirror (it must equal the direct
/// one). Checks the mirror's addressing, the ring's offsets, placing,
/// uploads, CP writes, indirect dispatch and readback.
pub fn exec_test(args: Vec<String>, cwd: &std::path::Path) {
    use crate::exec::{Exec, Groups};
    use crate::shaderlib;
    let (mut every, mut max, mut root) = (40usize, usize::MAX, None);
    let mut only: Vec<u64> = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--every" => every = it.next().and_then(|v| v.parse().ok()).unwrap_or(40).max(1),
            "--max" => max = it.next().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            "--hash" => only = it.next().unwrap_or_default().split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect(),
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(root) = root.or_else(|| crate::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    let gpu = match crate::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    let name = gpu.name.clone();
    let mut ex = match Exec::new(gpu, SPAN_BASE, 32 << 30) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("native-gpu: the executor: {e}");
            std::process::exit(1);
        }
    };
    println!("executor on {name}: mirror of 32 GiB at device address {:#x}, sparse pages of {} KiB", ex.mirror.address, ex.mirror.page >> 10);
    let (bundles, _) = shaderlib::read_game(&root);
    let mut seen = std::collections::HashSet::new();
    let mut progs = Vec::new();
    for b in &bundles {
        for p in &b.programs {
            let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
            if o.kind() != shaderlib::Kind::Compute {
                continue;
            }
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let code = p.code.get(start..).unwrap_or(&[]);
            let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
            let h = shaderlib::hash_words(&code[..end]);
            if seen.insert(h) {
                progs.push((b.origin.name(), h, p));
            }
        }
    }
    let code_base = 0x10_0880_0000u64;
    let args_at = SPAN_BASE + SPAN_BYTES + 0x1000;
    let (mut exact, mut close, mut differ, mut indirect_same, mut indirect_differ, mut tried) = (0u32, 0u32, 0u32, 0u32, 0u32, 0usize);
    let mut skipped = std::collections::BTreeMap::<String, u32>::new();
    let mut skip = |why: &str| *skipped.entry(why.to_string()).or_insert(0) += 1;
    let mut back = vec![0u8; SPAN_BYTES as usize];
    let mut back2 = vec![0u8; SPAN_BYTES as usize];
    for (n, &(origin, h, p)) in progs.iter().enumerate() {
        if (only.is_empty() && n % every != 0) || (!only.is_empty() && !only.contains(&h)) || tried >= max {
            continue;
        }
        let Ok(pp) = crate::compile::prepare(p) else {
            skip("prepare");
            continue;
        };
        if !pp.plan.errors.is_empty() || pp.plan.resources.iter().any(|r| !matches!(r.kind, ResKind::Buffer | ResKind::Global)) {
            skip("images, samplers, tables or plan errors");
            continue;
        }
        let threads: u32 = pp.spec.cs_local_size.iter().product();
        if threads == 0 || threads > 1024 || pp.spec.user_sgprs > 16 {
            skip("group size or user data");
            continue;
        }
        let Some(synth) = synthesize_with(&pp.plan, Some(&pp.spec.resources), pp.spec.user_sgprs, h) else {
            skip("memory that fits the plan");
            continue;
        };
        tried += 1;
        let obj = shaderlib::Object::parse(&p.object).unwrap();
        let mut ref_mem = Synth { mem: synth.mem.clone(), ..Synth::new(0, 1) };
        rdna::emu::set_flush_f32_denormals(flushes_f32(&obj));
        let launch = rdna::emu::Launch { wave64: pp.spec.wave64, local_size: pp.spec.cs_local_size, rsrc2: pp.spec.cs_rsrc2, user: synth.user.clone(), group: [0, 0, 0], lds_bytes: obj.lds_bytes(), code_base, probe: None };
        let emu = {
            let mut env = EmuEnv(&mut ref_mem);
            let mut g = rdna::emu::Group::new(&pp.insts, &mut env, launch);
            g.run(4_000_000)
        };
        if let Err(e) = emu {
            skip(&format!("interpreter: {}", e.chars().take(48).collect::<String>()));
            continue;
        }
        let layout = match rdna::translate::native::layout(&pp.insts, &pp.plan, &pp.spec) {
            Ok(l) => l,
            Err(e) => {
                skip(&format!("layout: {e}"));
                continue;
            }
        };
        let w = Writer::new(&pp.plan, &pp.spec, &layout);
        let mut rec = match record(&w, &synth, &mut GuestSpan, code_base) {
            Ok(r) => r,
            Err(e) => {
                skip(&e);
                continue;
            }
        };
        let pipe = match ex.pipe(h, &pp.insts, &pp.plan, &pp.spec) {
            Ok(p) => p,
            Err(e) => {
                skip(&format!("pipeline: {}", e.chars().take(60).collect::<String>()));
                continue;
            }
        };
        let run = |ex: &mut Exec, rec: &[u32], groups: Groups, out: &mut [u8]| -> Result<bool, String> {
            ex.clear_watchdog();
            ex.upload_many(&[(SPAN_BASE, &synth.mem)])?;
            if let Groups::Indirect(a) = groups {
                ex.write(a, &[1, 1, 1])?;
            }
            ex.dispatch(&pipe, rec, groups)?;
            ex.read(SPAN_BASE, out)?;
            Ok(ex.watchdog_fired())
        };
        let r = ex.place(&w, &pp.plan, &mut rec).and_then(|_| run(&mut ex, &rec, Groups::Direct([1, 1, 1]), &mut back));
        match r {
            Err(e) => {
                println!("{origin} {h:016x}: executor: {e}");
                skip("executor error (stopped)");
                ex.free_pipe(pipe);
                break;
            }
            Ok(true) => {
                skip("the loop watchdog fired");
                ex.free_pipe(pipe);
                continue;
            }
            Ok(false) => {}
        }
        let d = compare(&back, &ref_mem.mem);
        let mut line = if d.dwords == 0 {
            exact += 1;
            format!("{origin} {h:016x}: {} instructions: equal", pp.insts.len())
        } else if d.float_close == d.dwords {
            close += 1;
            format!("{origin} {h:016x}: {} instructions: {} dwords within float tolerance", pp.insts.len(), d.dwords)
        } else {
            differ += 1;
            format!("{origin} {h:016x}: {} instructions: {} dwords differ ({} float-close), the first at {:#x}", pp.insts.len(), d.dwords, d.float_close, d.first.unwrap_or(0))
        };
        match run(&mut ex, &rec, Groups::Indirect(args_at), &mut back2) {
            Ok(false) if back2 == back => {
                indirect_same += 1;
                line.push_str("; indirect the same");
            }
            Ok(false) => {
                indirect_differ += 1;
                let dd = compare(&back2, &back);
                line.push_str(&format!("; indirect differs from direct in {} dwords", dd.dwords));
            }
            Ok(true) => line.push_str("; indirect: the loop watchdog fired"),
            Err(e) => line.push_str(&format!("; indirect: {e}")),
        }
        ex.free_pipe(pipe);
        println!("{line}");
    }
    let s = ex.stats;
    println!(
        "exec-test on {name}: {} programs: {exact} equal, {close} within float tolerance, {differ} different; indirect the same as direct {indirect_same}, different {indirect_differ}; {} dispatches ({} indirect), {} submissions, {} ring waits, {} MiB uploaded, {} MiB read back, {} mirror pages bound; left out: {}",
        exact + close + differ,
        s.dispatches,
        s.indirect,
        s.submits,
        s.ring_waits,
        s.upload_bytes >> 20,
        s.readback_bytes >> 20,
        ex.mirror.pages,
        skipped.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ")
    );
}

/// `native-gpu image-test`: the executor's images (`Exec::make_image`):
/// for several formats, levels, layers and a 3D image, each level written
/// with a pattern through the staging ring and read back equal; and a view
/// of each put into the heap.
pub fn image_test() {
    use crate::exec::{Exec, ImageDesc};
    use ash::vk;
    let gpu = match crate::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    let name = gpu.name.clone();
    let mut ex = match Exec::new(gpu, SPAN_BASE, 1 << 30) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("native-gpu: the executor: {e}");
            std::process::exit(1);
        }
    };
    // (format, texel bytes, width, height, layers, levels, 3D, cube)
    let cases: &[(vk::Format, u32, u32, u32, u32, u32, bool, bool)] = &[
        (vk::Format::R8G8B8A8_UNORM, 4, 64, 48, 1, 4, false, false),
        (vk::Format::R32_SFLOAT, 4, 37, 19, 3, 2, false, false),
        (vk::Format::R16G16B16A16_SFLOAT, 8, 32, 32, 6, 3, false, true),
        (vk::Format::BC1_RGBA_UNORM_BLOCK, 0, 64, 64, 1, 3, false, false),
        (vk::Format::BC7_UNORM_BLOCK, 0, 40, 24, 2, 2, false, false),
        (vk::Format::R8_UNORM, 1, 16, 16, 8, 2, true, false),
        (vk::Format::D32_SFLOAT, 4, 64, 32, 1, 1, false, false),
    ];
    let (mut ok, mut bad) = (0u32, 0u32);
    let mut imgs = Vec::new();
    for (k, &(format, tb, w, h, layers, levels, ty3d, cube)) in cases.iter().enumerate() {
        let d = ImageDesc { format, width: w, height: h, layers, levels, ty3d, cube };
        let img = match ex.make_image(&d) {
            Ok(i) => i,
            Err(e) => {
                println!("{format:?}: not made: {e}");
                bad += 1;
                continue;
            }
        };
        let mut line = format!("{format:?} {w}x{h}x{layers} {levels} levels{}{}, storage {}:", if ty3d { " 3D" } else { "" }, if cube { " cube" } else { "" }, img.storage);
        let count = if ty3d { 1 } else { layers };
        let mut all = true;
        for level in 0..levels {
            let n = Exec::level_bytes(&img, level, count, tb);
            let mut bytes = vec![0u8; n as usize];
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = (i as u32).wrapping_mul(2654435761).wrapping_add((k as u32) << 8 | level) as u8;
            }
            // (Depth: floats in [0, 1]: a D32 copy keeps them as they are.)
            if format == vk::Format::D32_SFLOAT {
                for (i, c) in bytes.chunks_exact_mut(4).enumerate() {
                    c.copy_from_slice(&((i % 1000) as f32 / 1000.0).to_le_bytes());
                }
            }
            let back = ex.upload_level(&img, level, 0, count, &bytes).and_then(|_| ex.read_level(&img, level, 0, count, n));
            match back {
                Ok(b) if b == bytes => line.push_str(&format!(" level {level} ({n} bytes) equal;")),
                Ok(b) => {
                    all = false;
                    let first = b.iter().zip(&bytes).position(|(x, y)| x != y).unwrap_or(0);
                    line.push_str(&format!(" level {level} differs from byte {first};"));
                }
                Err(e) => {
                    all = false;
                    line.push_str(&format!(" level {level}: {e};"));
                }
            }
        }
        // A view of it in the heap (sampled; storage where it is).
        let vt = if ty3d { vk::ImageViewType::TYPE_3D } else if cube { vk::ImageViewType::CUBE } else if layers > 1 { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let vfmt = if crate::exec::block_of(format).is_some() || format == vk::Format::D32_SFLOAT { format } else { format };
        match ex.image_view(&img, vt, vfmt, vk::ComponentMapping::default(), 0, levels, 0, if ty3d { 1 } else { layers }, false) {
            Ok(v) => {
                ex.heap_put(rdna::translate::native::HEAP_SAMPLED, 1 + k as u32, v, vk::Sampler::null());
                line.push_str(" sampled view in the heap;");
            }
            Err(e) => {
                all = false;
                line.push_str(&format!(" view: {e};"));
            }
        }
        if all {
            ok += 1;
        } else {
            bad += 1;
        }
        println!("{line}");
        imgs.push(img);
    }
    // A depth-stencil image: cleared to known depth and stencil, read back by aspect.
    let d = ImageDesc { format: vk::Format::D32_SFLOAT_S8_UINT, width: 64, height: 32, layers: 1, levels: 1, ty3d: false, cube: false };
    match ex.make_image(&d) {
        Ok(img) => {
            let r = ex.clear_image(&img, Some((0.25, 0x44)), None, 0, 1).and_then(|_| {
                let s = ex.read_stencil(&img, 0, 0)?;
                let z = ex.read_level(&img, 0, 0, 1, Exec::level_bytes(&img, 0, 1, 4))?;
                Ok((s, z))
            });
            match r {
                Ok((s, z)) => {
                    let s_ok = s.len() == 64 * 32 && s.iter().all(|&b| b == 0x44);
                    let z_ok = z.chunks_exact(4).all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 0.25);
                    println!("D32_SFLOAT_S8_UINT 64x32 cleared to 0.25 and 0x44: stencil read back {} ({} bytes, first {:?}), depth {}", if s_ok { "equal" } else { "differs" }, s.len(), &s[..4.min(s.len())], if z_ok { "equal" } else { "differs" });
                    if s_ok && z_ok {
                        ok += 1;
                    } else {
                        bad += 1;
                    }
                }
                Err(e) => {
                    println!("D32_SFLOAT_S8_UINT: {e}");
                    bad += 1;
                }
            }
            imgs.push(img);
        }
        Err(e) => {
            println!("D32_SFLOAT_S8_UINT: not made: {e}");
            bad += 1;
        }
    }
    let _ = ex.wait_idle();
    for i in imgs {
        unsafe { ex.gpu.device.destroy_image(i.image, None) };
    }
    println!("image-test on {name}: {ok} images round-tripped equal, {bad} not; {} MiB of image memory", ex.images.bytes >> 20);
}
