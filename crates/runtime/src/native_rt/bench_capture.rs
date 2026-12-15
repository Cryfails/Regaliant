//! Test-only snapshots for native-bench. The tool includes this module by path to
//! share the codec without adding runtime dependencies to native. Files contain
//! game data. Keep them private. Only replay captures from a trusted local run.
use std::io::{self, Read, Write};

// Little endian, lengths in elements. No Rust layouts, handles, device pointers,
// driver blobs or translated modules persist across runs.
const MAGIC: &[u8; 8] = b"NBENCH01";
pub const MAX_BYTES: u64 = 2 << 30;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid or incompatible bench capture")
}

trait Wire: Sized {
    fn put(&self, w: &mut impl Write) -> io::Result<()>;
    fn get(r: &mut impl Read) -> io::Result<Self>;
}
macro_rules! integer {
    ($t:ty) => {
        impl Wire for $t {
            fn put(&self, w: &mut impl Write) -> io::Result<()> {
                w.write_all(&self.to_le_bytes())
            }
            fn get(r: &mut impl Read) -> io::Result<Self> {
                let mut bytes = [0; size_of::<Self>()];
                r.read_exact(&mut bytes)?;
                Ok(Self::from_le_bytes(bytes))
            }
        }
    };
}
integer!(u32);
integer!(i32);
integer!(u64);

impl Wire for bool {
    fn put(&self, w: &mut impl Write) -> io::Result<()> {
        (*self as u32).put(w)
    }
    fn get(r: &mut impl Read) -> io::Result<Self> {
        match u32::get(r)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid()),
        }
    }
}
impl<const N: usize> Wire for [u32; N] {
    fn put(&self, w: &mut impl Write) -> io::Result<()> {
        for v in self {
            v.put(w)?;
        }
        Ok(())
    }
    fn get(r: &mut impl Read) -> io::Result<Self> {
        let mut v = [0; N];
        for x in &mut v {
            *x = u32::get(r)?;
        }
        Ok(v)
    }
}
impl<T: Wire> Wire for Vec<T> {
    fn put(&self, w: &mut impl Write) -> io::Result<()> {
        u32::try_from(self.len()).map_err(|_| invalid())?.put(w)?;
        for v in self {
            v.put(w)?;
        }
        Ok(())
    }
    fn get(r: &mut impl Read) -> io::Result<Self> {
        let n = u32::get(r)?;
        if n > 16 << 20 {
            return Err(invalid());
        }
        (0..n).map(|_| T::get(r)).collect()
    }
}

#[derive(Default, Debug, PartialEq)]
pub struct Bytes(pub Vec<u8>);
impl Wire for Bytes {
    fn put(&self, w: &mut impl Write) -> io::Result<()> {
        (self.0.len() as u64).put(w)?;
        w.write_all(&self.0)
    }
    fn get(r: &mut impl Read) -> io::Result<Self> {
        let len = u64::get(r)?;
        if len > MAX_BYTES {
            return Err(invalid());
        }
        let mut bytes = Vec::new();
        if r.take(len).read_to_end(&mut bytes)? as u64 != len {
            return Err(invalid());
        }
        Ok(Self(bytes))
    }
}

macro_rules! record {
    ($name:ident { $($field:ident: $ty:ty),* $(,)? }) => {
        #[derive(Debug, Default, PartialEq)]
        pub struct $name { $(pub $field: $ty,)* }
        impl Wire for $name {
            fn put(&self, w: &mut impl Write) -> io::Result<()> {
                $(self.$field.put(w)?;)*
                Ok(())
            }
            fn get(r: &mut impl Read) -> io::Result<Self> {
                Ok(Self { $($field: <$ty>::get(r)?,)* })
            }
        }
    };
}

record!(Capture {
    hash: u64, flip: u64, code: u64, words: Vec<u32>, user: Vec<u32>,
    rsrc1: Vec<u32>, rsrc2: u32, wave64: bool, local: [u32; 3], groups: [u32; 3], spec: Bytes, gds: Bytes,
    base: u64, size: u64, marks_base: u64, record: Vec<u32>,
    ranges: Vec<Range>, memory: Vec<Region>, images: Vec<Image>,
    views: Vec<View>, samplers: Vec<Sampler>,
});
// Aliasing ranges share one copy of their bytes. Views share an image by index.
record!(Range {
    resource: u32,
    addr: u64,
    len: u64,
    written: bool
});
record!(Region { addr: u64, bytes: Bytes });
record!(Image {
    format: i32, width: u32, height: u32, layers: u32, levels: u32,
    ty3d: bool, cube: bool, texel: u32, parts: Vec<Part>,
});
record!(Part {
    level: u32,
    layer: u32,
    stencil: bool,
    bytes: Bytes
});
record!(View {
    index: u32,
    image: u32,
    storage: bool,
    min_lod: bool,
    stencil: bool,
    ty: i32,
    format: i32,
    components: [u32; 4],
    level: u32,
    levels: u32,
    layer: u32,
    layers: u32,
});
record!(Sampler {
    index: u32,
    words: [u32; 4],
    compare: bool,
    aniso: u32,
    bias16: i32,
});

// Optional access on branches where Exec exposes its mapped GDS. The
// inherent accessor takes precedence when available. Never assume zero.
#[allow(dead_code)]
trait PrivateGds {
    fn bench_gds(&self) -> Option<&::native::gpu::Buffer> {
        None
    }
}
impl PrivateGds for ::native::exec::Exec {}
pub fn gds(ex: &::native::exec::Exec) -> Result<&::native::gpu::Buffer, String> {
    ex.bench_gds()
        .filter(|b| !b.ptr.is_null() && b.size == rdna::translate::GDS_BYTES as u64)
        .ok_or_else(|| "live GDS is private to native::exec".to_string())
}

impl Capture {
    pub fn write(&self, mut w: impl Write) -> io::Result<()> {
        w.write_all(MAGIC)?;
        self.put(&mut w)?;
        w.write_all(b"DONE")?;
        w.flush()
    }
    pub fn read(mut r: impl Read) -> io::Result<Self> {
        let mut magic = [0; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(invalid());
        }
        let cap = Self::get(&mut r)?;
        let mut end = [0; 4];
        r.read_exact(&mut end)?;
        if &end != b"DONE" || r.read(&mut [0])? != 0 {
            return Err(invalid());
        }
        Ok(cap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trip_and_reject_partial_or_wrong_version() {
        let mut spec = ::native::compile::native_spec_plain(rdna::translate::Stage::Compute);
        spec.lean_loads = true;
        spec.smem_groups = true;
        spec.gpu_loads = 0x8000_0000_0000_0001;
        let cap = Capture {
            hash: u64::MAX,
            rsrc1: vec![7],
            gds: Bytes(vec![4, 5, 6]),
            groups: [3, 2, 1],
            wave64: true,
            spec: Bytes(spec.to_words().into_bytes()),
            words: vec![0xdeadbeef],
            memory: vec![Region {
                addr: 1 << 36,
                bytes: Bytes(vec![0, 255, 3]),
            }],
            ranges: vec![Range {
                written: true,
                len: 3,
                ..Range::default()
            }],
            images: vec![Image {
                parts: vec![Part {
                    level: 2,
                    layer: 4,
                    stencil: false,
                    bytes: Bytes(vec![42]),
                }],
                ..Image::default()
            }],
            views: vec![View {
                components: [3, 2, 1, 0],
                storage: true,
                ..View::default()
            }],
            samplers: vec![Sampler {
                bias16: -21,
                words: [7; 4],
                ..Sampler::default()
            }],
            ..Capture::default()
        };
        let mut b = vec![];
        cap.write(&mut b).unwrap();
        let decoded = Capture::read(&b[..]).unwrap();
        assert_eq!(decoded, cap);
        let restored = rdna::translate::Spec::from_words(std::str::from_utf8(&decoded.spec.0).unwrap()).unwrap();
        assert_eq!(restored.to_words(), spec.to_words());
        assert!(Capture::read(&b[..b.len() - 1]).is_err());
        b[7] ^= 1;
        assert!(Capture::read(&b[..]).is_err());
    }
}

runtime_only! {
use super::{Disp, Exec, Groups, Lister, Pipe};
use crate::gpu::images::{Images, is_depth, texel_bytes};
use crate::native_rt::images::Reg;
use ash::vk;
use rdna::translate::{ImageDim, MIP_VIEWS, NumClass, native::HandleKind};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{Mutex, OnceLock},
};

struct Config {
    dir: PathBuf,
    flip: u64,
    wanted: Mutex<HashSet<u64>>,
    settings: Mutex<(u32, i32)>,
    stencil: Mutex<HashMap<u64, crate::gpu::images::ImageKey>>,
    samplers: Mutex<HashMap<u32, ([u32; 4], u8)>>,
}

// One OnceLock load on the disabled path. No environment access after initialization.
#[inline]
fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let dir = std::env::var_os("DS_NATIVE_BENCH_CAPTURE").filter(|s| !s.is_empty())?;
            let programs = std::env::var("DS_NATIVE_BENCH_PROGRAMS").ok()?;
            let parse = || -> Option<Config> {
                let wanted = programs
                    .split(',')
                    .map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
                    .collect::<Option<HashSet<_>>>()?;
                let flip = std::env::var("DS_NATIVE_BENCH_FLIP").map_or(Some(4600), |s| s.trim().parse().ok())?;
                Some(Config {
                    dir: dir.into(),
                    flip,
                    wanted: Mutex::new(wanted),
                    settings: Mutex::default(),
                    stencil: Mutex::default(),
                    samplers: Mutex::default(),
                })
            };
            let cfg = parse();
            if cfg.is_none() {
                crate::warn!("native bench: invalid program list or flip");
            }
            cfg
        })
        .as_ref()
}

// Reg keeps sampler words private. Mirror just the registrations, on the same
// executor thread in the same order, and only for a capture boot.
pub(super) fn register(batch: &[(u32, [u32; 4], u8)]) {
    if !batch.is_empty() {
        if let Some(c) = config() {
            let mut table = c.samplers.lock().unwrap_or_else(|e| e.into_inner());
            table.extend(batch.iter().map(|&(i, words, kind)| (i, (words, kind))));
        }
    }
}

// The upstream walker only forwards RSRC2. Also accept the full register
// pair without making up a value for captures from the single-word API.
#[derive(Clone, Copy)]
pub(in crate::native_rt) struct Registers(pub(super) Option<u32>, pub(super) u32);
impl From<u32> for Registers {
    fn from(r2: u32) -> Self {
        Self(None, r2)
    }
}
impl From<(u32, u32)> for Registers {
    fn from((r1, r2): (u32, u32)) -> Self {
        Self(Some(r1), r2)
    }
}

pub(super) struct Ticket {
    dir: PathBuf,
    prog: &'static super::Prog,
    writer: &'static ::native::record::Writer<'static>,
    spec: rdna::translate::Spec,
    sources: ::native::record::Sources,
    cap: Capture,
}

#[inline]
pub(super) fn select(l: &Lister, d: &Disp, pipe: &Pipe, batched: bool, nolock: bool, form: u8) -> Option<Box<Ticket>> {
    let c = config()?;
    if l.flips != c.flip {
        return None;
    }
    selected(c, l, d, pipe, batched, nolock, form)
}

#[cold]
#[inline(never)]
fn selected(c: &Config, l: &Lister, d: &Disp, pipe: &Pipe, batched: bool, nolock: bool, form: u8) -> Option<Box<Ticket>> {
    if !c.wanted.lock().unwrap_or_else(|e| e.into_inner()).remove(&d.prog.hash) {
        return None;
    }
    let mut spec = l.pipe_spec(d, &l.cls_bufs[2], batched);
    spec.lockstep_off |= nolock;
    if form != 0 {
        super::apply_form(&mut spec, form);
    }
    if pipe.heavy != 0 {
        spec = ::native::exec::unmarked(&spec);
    }
    Some(Box::new(Ticket {
        dir: c.dir.clone(),
        prog: d.prog,
        writer: d.w,
        spec,
        sources: d.rec.srcs().clone(),
        cap: Capture {
            hash: d.prog.hash,
            flip: c.flip,
            code: d.rec.code(),
            user: d.rec.user().to_vec(),
            local: d.local,
            rsrc1: d.rsrc1.into_iter().collect(),
            rsrc2: d.rsrc2,
            wave64: d.wave64,
            base: l.ex.mirror.base,
            size: l.ex.mirror.size,
            marks_base: super::MARKS_BASE,
            // Before Exec::place substitutes this device's addresses.
            record: d.rec.words().to_vec(),
            ..Capture::default()
        },
    }))
}

type R<T> = Result<T, String>;
fn read_words(ex: &mut Exec, addr: u64, dst: &mut [u32]) -> R<()> {
    let mut bytes = vec![0; dst.len() * 4];
    ex.read(addr, &mut bytes)?;
    for (word, b) in dst.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes(b.try_into().unwrap());
    }
    Ok(())
}

struct MirrorRead<'a>(&'a mut Exec, Option<String>);
impl ::native::record::Memory for MirrorRead<'_> {
    fn read(&mut self, addr: u64, dst: &mut [u32]) -> bool {
        if !self.0.mirror.contains(addr, dst.len() as u64 * 4) {
            return false;
        }
        if let Err(e) = read_words(self.0, addr, dst) {
            self.1 = Some(e);
            return false;
        }
        true
    }
}

fn charge(left: &mut u64, n: u64) -> R<()> {
    *left = left.checked_sub(n).ok_or("capture exceeds the per-dispatch byte budget")?;
    Ok(())
}

impl Ticket {
    pub(super) fn save(
        mut self: Box<Self>,
        ex: &mut Exec,
        reg: &Reg,
        groups: Groups,
        cond: Option<u64>,
        loads: &[(u32, u64, u32)],
    ) {
        let lane = ex.cur_lane();
        let hash = self.cap.hash;
        let result = self.snapshot(ex, reg, groups, cond, loads);
        if lane != ex.cur_lane() {
            if let Err(e) = ex.set_lane(lane) {
                crate::warn!("native bench: restoring lane {lane}: {e}");
            }
        }
        if let Err(e) = result {
            crate::warn!("native bench: {hash:016x} capture failed: {e}");
        }
    }

    fn snapshot(&mut self, ex: &mut Exec, reg: &Reg, groups: Groups, cond: Option<u64>, loads: &[(u32, u64, u32)]) -> R<()> {
        let h = self.cap.hash;
        let path = self.dir.join(format!("{h:016x}-f{}.nb", self.cap.flip));
        std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        if path.exists() {
            return Err("capture exists, choose an empty directory".into());
        }
        let (words, _) = crate::gpu::shaders::program_code(self.cap.code)?;
        if ::native::shaderlib::hash_words(&words) != h {
            return Err("program changed since translation".into());
        }
        self.cap.words = words;
        self.cap.spec = Bytes(self.spec.to_words().into_bytes());
        // Drain preceding work before reading even a GPU-generated descriptor.
        ex.wait_idle()?;
        if self.prog.insts.iter().any(|i| i.enc == rdna::Enc::Ds && i.ds_gds()) {
            let b = gds(ex)?;
            // Exec::new uses a coherent mapped buffer. The queue is idle.
            self.cap.gds = Bytes(unsafe { std::slice::from_raw_parts(b.ptr, b.size as usize) }.to_vec());
        }
        if let Some(a) = cond.filter(|a| ex.gpu.cond.is_some() && a & 3 == 0 && ex.mirror.contains(*a, 4)) {
            let mut v = [0];
            read_words(ex, a, &mut v)?;
            if v[0] == 0 {
                return Err("conditional execution disabled this dispatch".into());
            }
        }
        self.cap.groups = match groups {
            Groups::Direct(g) => g,
            Groups::Indirect(a) => {
                let mut g = [0; 3];
                read_words(ex, a, &mut g)?;
                if g.into_iter().fold(1u64, |n, x| n.saturating_mul(x as u64)) > 1 << 24 {
                    return Err("indirect dispatch exceeds the executor guard".into());
                }
                g
            }
        };
        if self.cap.groups.contains(&0) {
            return Err("empty dispatch".into());
        }
        // Same filtering as Exec::copy_rec_loads. Do not touch the live record.
        for &(at, a, n) in loads {
            if n != 0 && a & 3 == 0 && ex.mirror.contains(a, 4 * n as u64) {
                let dst = self
                    .cap
                    .record
                    .get_mut(at as usize..at as usize + n as usize)
                    .ok_or("record load out of bounds")?;
                read_words(ex, a, dst)?;
            }
        }
        let mut left = MAX_BYTES;
        self.buffers(ex, &mut left)?;
        self.images(ex, reg, &mut left)?;
        let file = std::fs::File::create_new(path).map_err(|e| e.to_string())?;
        self.cap.write(io::BufWriter::new(file)).map_err(|e| e.to_string())?;
        crate::info!(
            "native bench: {h:016x} saved at flip {}, {} bytes, {} images, {} samplers",
            self.cap.flip,
            MAX_BYTES - left,
            self.cap.images.len(),
            self.cap.samplers.len()
        );
        Ok(())
    }

    fn buffers(&mut self, ex: &mut Exec, left: &mut u64) -> R<()> {
        use rdna::analysis::ResKind;
        let c = &mut self.cap;
        let w = self.writer;
        let mut spans = vec![];
        // Follow GPU-resolved chains against the mirror, not today's CPU memory.
        // Keep both sets of load addresses when their chain roots changed.
        let dynamic = if self.spec.gpu_res != 0 || !self.sources.gpu.is_empty() || self.spec.gpu_loads != 0 {
            let mut mem = MirrorRead(ex, None);
            let src = w.sources(&c.user, c.code, &mut mem);
            if let Some(e) = mem.1 {
                return Err(e);
            }
            src
        } else {
            Default::default()
        };
        for &(a, n) in self.sources.gpu.iter().chain(&dynamic.gpu) {
            let a = a & !3;
            if n != 0 && ex.mirror.contains(a, 4 * n as u64) {
                spans.push((a, a + 4 * n as u64));
            }
        }
        for (i, res) in self.prog.plan.resources.iter().enumerate() {
            if !matches!(res.kind, ResKind::Buffer | ResKind::Global) {
                continue;
            }
            let p = w.address_entry(i);
            let e = c.record.get(p..p + 3).ok_or("missing address entry")?;
            let (a, n) = if w.gpu_resolved(i) {
                let &(_, a, n) = dynamic
                    .ranges
                    .iter()
                    .find(|x| x.0 == i)
                    .ok_or_else(|| format!("unresolved GPU range {i}"))?;
                (a, n)
            } else {
                (e[0] as u64 | ((e[1] as u64) << 32), e[2] as u64)
            };
            if n == 0 || a == 0 {
                continue;
            }
            if !ex.mirror.contains(a, n) {
                if w.gpu_resolved(i) {
                    return Err(format!("GPU range {i} outside mirror"));
                }
                continue; // Exec::place_one binds the zero page.
            }
            c.ranges.push(Range {
                resource: i as u32,
                addr: a,
                len: n,
                written: res.written,
            });
            spans.push((a & !3, (a + n).next_multiple_of(4)));
        }
        spans.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (a, end) in spans {
            match merged.last_mut() {
                Some(t) if t.1 >= a => t.1 = t.1.max(end),
                _ => merged.push((a, end)),
            }
        }
        for (a, end) in merged {
            charge(left, end - a)?;
            let mut bytes = vec![0; (end - a) as usize];
            ex.read(a, &mut bytes)?;
            c.memory.push(Region {
                addr: a,
                bytes: Bytes(bytes),
            });
        }
        Ok(())
    }

    fn images(&mut self, ex: &mut Exec, reg: &Reg, left: &mut u64) -> R<()> {
        let c = &mut self.cap;
        let mut seen = HashSet::new();
        let mut owners = HashMap::new();
        let mut dummies = HashMap::new();
        let mut parts = HashSet::new();
        // Match Reg::prepare, including all entries in image tables and all
        // consecutive storage mip views. Sampler index zero is a real sampler.
        for h in &self.prog.layout.handles {
            let (kind, count) = match h.kind {
                HandleKind::Sampled { .. } => (0, 1),
                HandleKind::Sampled3dOr2d { .. } => (0, 2),
                HandleKind::Table { .. } => (0, ::native::record::TABLE_LEN),
                HandleKind::Storage { .. } | HandleKind::StorageMips { .. } => (1, 1),
                HandleKind::Sampler => (2, h.dwords.min(3) as u32),
            };
            for j in 0..count {
                let i = *c.record.get(h.at as usize + j as usize).ok_or("missing handle")?;
                if !seen.insert((kind, i)) {
                    continue;
                }
                if kind == 2 {
                    let cfg = config().ok_or("capture disabled")?;
                    let (words, k) = cfg
                        .samplers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&i)
                        .copied()
                        .ok_or_else(|| format!("missing sampler {i}"))?;
                    let (aniso, bias) = *cfg.settings.lock().unwrap_or_else(|e| e.into_inner());
                    c.samplers.push(Sampler {
                        index: i,
                        words,
                        compare: k == 1,
                        aniso,
                        bias16: if k == 2 { 0 } else { bias },
                    });
                    continue;
                }
                if i == 0 {
                    continue;
                }
                let storage = kind == 1;
                let (raw, view) = reg.registered(i, storage).ok_or_else(|| format!("missing view {i}"))?;
                let t = crate::gpu::desc::Tsharp::decode(&raw);
                let mut key = reg.view_owner_of(i, storage);
                let mut stencil = false;
                if key.is_none() && !storage && Images::key_of(&t).is_some_and(|k| k.format == vk::Format::R8_UINT) {
                    key = config()
                        .ok_or("capture disabled")?
                        .stencil
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&t.base)
                        .copied()
                        .filter(|k| reg.images.contains_key(k));
                    stencil = key.is_some();
                }
                let ty = match view.dim {
                    ImageDim::D3 => vk::ImageViewType::TYPE_3D,
                    ImageDim::Cube if !storage => vk::ImageViewType::CUBE,
                    ImageDim::CubeArray if !storage => vk::ImageViewType::CUBE_ARRAY,
                    ImageDim::Cube | ImageDim::CubeArray | ImageDim::D2Array | ImageDim::D1Array => {
                        vk::ImageViewType::TYPE_2D_ARRAY
                    }
                    _ => vk::ImageViewType::TYPE_2D,
                };
                let mips = if view.mips { MIP_VIEWS } else { 1 };
                let Some(key) = key else {
                    dummy(c, ex, reg, &mut dummies, i, ty, storage, view.class, mips)?;
                    continue;
                };
                let n = &reg.images.get(&key).ok_or("view owner retired")?.n;
                let d = &n.desc;
                let (layer, layers) = match ty {
                    vk::ImageViewType::TYPE_2D_ARRAY if stencil => (0, d.layers.max(1)),
                    vk::ImageViewType::TYPE_3D => (0, 1),
                    vk::ImageViewType::CUBE => (0, 6),
                    vk::ImageViewType::CUBE_ARRAY => (0, (t.depth / 6 * 6).max(6)),
                    vk::ImageViewType::TYPE_2D_ARRAY => {
                        let a = if matches!(view.dim, ImageDim::Cube | ImageDim::CubeArray) {
                            0
                        } else {
                            t.base_array
                        };
                        (a, d.layers.saturating_sub(a).max(1))
                    }
                    _ => (t.base_array.min(d.layers.saturating_sub(1)), 1),
                };
                let fits = match ty {
                    vk::ImageViewType::TYPE_3D => d.ty3d,
                    vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => !d.ty3d && d.cube && layers <= d.layers,
                    _ => !d.ty3d && layer + layers <= d.layers,
                };
                if !fits || (storage && !n.storage) {
                    dummy(c, ex, reg, &mut dummies, i, ty, storage, view.class, mips)?;
                    continue;
                }
                let texel = match d.format {
                    vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => 2,
                    vk::Format::S8_UINT => 1,
                    f if is_depth(f) => 4,
                    f => texel_bytes(f),
                };
                if texel == 0 && ::native::exec::block_of(d.format).is_none() {
                    return Err(format!("unknown transfer size for {:?}", d.format));
                }
                let image = *owners.entry(key).or_insert_with(|| {
                    let index = c.images.len() as u32;
                    c.images.push(Image {
                        format: d.format.as_raw(),
                        width: d.width,
                        height: d.height,
                        levels: d.levels.max(1),
                        layers: d.layers,
                        ty3d: d.ty3d,
                        cube: d.cube,
                        texel,
                        parts: vec![],
                    });
                    index
                });
                let format = if !storage && is_depth(d.format) {
                    d.format
                } else {
                    let f = Images::key_of(&t).ok_or("missing image format")?.format;
                    class_format(if storage { storage_format(f) } else { f }, view.class)
                };
                let components = [0, 3, 6, 9].map(|shift| {
                    use vk::ComponentSwizzle as S;
                    let swizzle = match (t.dst_sel >> shift) & 7u16 {
                        0 => S::ZERO,
                        1 => S::ONE,
                        4 => S::R,
                        5 => S::G,
                        6 => S::B,
                        _ => S::A,
                    };
                    swizzle.as_raw() as u32
                });
                let available = d.levels.max(1);
                let base = t.base_level.min(available - 1);
                for k in 0..mips {
                    let mut level = if stencil { 0 } else { (base + k).min(available - 1) };
                    let levels = if storage || stencil {
                        1
                    } else {
                        (t.last_level + 1).clamp(base + 1, available) - base
                    };
                    // Exec::view_make when streaming left the top mip unbound.
                    let top_left = ex.gpu.min_lod && n.top_left() && available >= 2;
                    if top_left && level == 0 && levels == 1 {
                        level = 1;
                    }
                    c.views.push(View {
                        index: i + k,
                        image,
                        storage,
                        min_lod: top_left && level == 0,
                        stencil,
                        ty: ty.as_raw(),
                        format: format.as_raw(),
                        components,
                        level,
                        levels,
                        layer,
                        layers,
                    });
                    for level in level..level + levels {
                        for layer in layer..layer + layers {
                            if !parts.insert((image, level, layer, stencil)) {
                                continue;
                            }
                            let len = Exec::level_bytes(n, level, 1, if stencil { 1 } else { texel });
                            charge(left, len)?;
                            let bytes = Bytes(if stencil {
                                ex.read_stencil(n, level, layer)?
                            } else {
                                ex.read_level(n, level, layer, 1, len)?
                            });
                            c.images[image as usize].parts.push(Part {
                                level,
                                layer,
                                stencil,
                                bytes,
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

// Reg::dummy's sampled fallback is a cleared R32 image. A storage fallback
// can have been written earlier, so its contents cannot be inferred here.
#[allow(dead_code)]
trait PrivateDummy {
    fn bench_dummy(&self, _ty: i32, _class: u8) -> Option<&::native::exec::NImage> {
        None
    }
}
impl PrivateDummy for Reg {}
fn dummy(
    c: &mut Capture,
    ex: &mut Exec,
    reg: &Reg,
    dummies: &mut HashMap<(i32, bool, i32), u32>,
    i: u32,
    ty: vk::ImageViewType,
    storage: bool,
    class: NumClass,
    mips: u32,
) -> R<()> {
    let format = match class {
        NumClass::Float => vk::Format::R32_SFLOAT,
        NumClass::Uint => vk::Format::R32_UINT,
        NumClass::Sint => vk::Format::R32_SINT,
    }
    .as_raw();
    let cube = matches!(ty, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY);
    let layers = if cube { 6 } else { 1 };
    // The registry shares one allocation across all fallback slots of a kind.
    let image = *dummies.entry((ty.as_raw(), storage, format)).or_insert(c.images.len() as u32);
    if image as usize == c.images.len() {
        let mut parts = Vec::new();
        for layer in 0..layers {
            let bytes = if storage {
                let k = match class {
                    NumClass::Float => 0,
                    NumClass::Uint => 1,
                    NumClass::Sint => 2,
                };
                let n = reg
                    .bench_dummy(ty.as_raw(), k)
                    .ok_or_else(|| format!("private storage fallback at {i}"))?;
                ex.read_level(n, 0, layer, 1, 4)?
            } else {
                vec![0; 4]
            };
            parts.push(Part {
                level: 0,
                layer,
                stencil: false,
                bytes: Bytes(bytes),
            });
        }
        c.images.push(Image {
            format,
            width: 1,
            height: 1,
            layers,
            levels: 1,
            ty3d: ty == vk::ImageViewType::TYPE_3D,
            cube,
            texel: 4,
            parts,
        });
    }
    for k in 0..mips {
        c.views.push(View {
            index: i + k,
            image,
            storage,
            min_lod: false,
            stencil: false,
            ty: ty.as_raw(),
            format,
            components: [0; 4],
            level: 0,
            levels: 1,
            layer: 0,
            layers,
        });
    }
    Ok(())
}

pub(super) fn stencil(reg: &Reg, plane: u64, key: &crate::gpu::images::ImageKey) {
    if let Some(cfg) = config().filter(|_| plane != 0) {
        cfg.stencil
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(plane, reg.resolved(key));
    }
}

pub(super) fn settings() {
    if let Some(cfg) = config() {
        *cfg.settings.lock().unwrap_or_else(|e| e.into_inner()) = (
            crate::gpu::images::ANISO.load(std::sync::atomic::Ordering::Relaxed) as u32,
            crate::native_rt::upscale::mip_bias16(),
        );
    }
}

// Match the private Reg::make_view format conversions in images.rs.
fn class_format(f: vk::Format, class: NumClass) -> vk::Format {
    use vk::Format as F;
    let is_uint = |f: F| {
        matches!(
            f,
            F::R8_UINT
                | F::R8G8_UINT
                | F::R8G8B8A8_UINT
                | F::R16_UINT
                | F::R16G16_UINT
                | F::R16G16B16A16_UINT
                | F::R32_UINT
                | F::R32G32_UINT
                | F::R32G32B32A32_UINT
                | F::A2B10G10R10_UINT_PACK32
        )
    };
    let is_sint = |f: F| {
        matches!(
            f,
            F::R8_SINT
                | F::R8G8_SINT
                | F::R8G8B8A8_SINT
                | F::R16_SINT
                | F::R16G16_SINT
                | F::R16G16B16A16_SINT
                | F::R32_SINT
                | F::R32G32_SINT
                | F::R32G32B32A32_SINT
        )
    };
    let have = if is_uint(f) {
        NumClass::Uint
    } else if is_sint(f) {
        NumClass::Sint
    } else {
        NumClass::Float
    };
    if std::mem::discriminant(&have) == std::mem::discriminant(&class) {
        return f;
    }
    // (Each layout's three: float, uint, sint.)
    let fam: [(F, F, F); 11] = [
        (F::R8_UNORM, F::R8_UINT, F::R8_SINT),
        (F::R8G8_UNORM, F::R8G8_UINT, F::R8G8_SINT),
        (F::R8G8B8A8_UNORM, F::R8G8B8A8_UINT, F::R8G8B8A8_SINT),
        (F::R16_SFLOAT, F::R16_UINT, F::R16_SINT),
        (F::R16G16_SFLOAT, F::R16G16_UINT, F::R16G16_SINT),
        (F::R16G16B16A16_SFLOAT, F::R16G16B16A16_UINT, F::R16G16B16A16_SINT),
        (F::R32_SFLOAT, F::R32_UINT, F::R32_SINT),
        (F::R32G32_SFLOAT, F::R32G32_UINT, F::R32G32_SINT),
        (F::R32G32B32A32_SFLOAT, F::R32G32B32A32_UINT, F::R32G32B32A32_SINT),
        (F::A2B10G10R10_UNORM_PACK32, F::A2B10G10R10_UINT_PACK32, F::R32_SINT),
        (F::B10G11R11_UFLOAT_PACK32, F::R32_UINT, F::R32_SINT),
    ];
    let float_of = |f: F| match f {
        F::R8_SRGB | F::R8_SNORM => F::R8_UNORM,
        F::R8G8_SRGB | F::R8G8_SNORM => F::R8G8_UNORM,
        F::R8G8B8A8_SRGB | F::R8G8B8A8_SNORM | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => F::R8G8B8A8_UNORM,
        F::R16_UNORM | F::R16_SNORM => F::R16_SFLOAT,
        F::R16G16_UNORM | F::R16G16_SNORM => F::R16G16_SFLOAT,
        F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM => F::R16G16B16A16_SFLOAT,
        x => x,
    };
    let g = float_of(f);
    for (fl, u, s) in fam {
        if g == fl || f == u || f == s {
            return match class {
                NumClass::Float => fl,
                NumClass::Uint => u,
                NumClass::Sint => s,
            };
        }
    }
    f
}

fn storage_format(f: vk::Format) -> vk::Format {
    match f {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::R8G8_SRGB => vk::Format::R8G8_UNORM,
        vk::Format::R8_SRGB => vk::Format::R8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        x => x,
    }
}
}
