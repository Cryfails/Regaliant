//! The game's shader library: Bluepoint's `.csdr` bundles.
//!
//! A bundle is a small header, a table of programs and, per program, its
//! RDNA2 code followed by its Agc shader object (the registers and tables
//! `sceAgcCreateShader` reads). Layout as the port reads it (main's
//! `gpu::particles::bundle_programs` and `hle::libs::agc::shader`; the facts
//! are the port's own findings, FINDINGS-ARCHIVE.md 2026-10-17):
//! - u32 at 0: varies by bundle; u32 at 4: the program count n (1..=64);
//! - n entries of 20 bytes from offset 8: stage, flag, code size, object
//!   size, and a self-relative offset (from the entry's +16) to the code;
//!   the object follows the code.
//!
//! The Agc shader object (version 0x18): u32 magic "1234", u32 version, then
//! self-relative u64 pointers (until `sceAgcCreateShader` relocates them):
//! user data +0x08, code +0x10 (0 in the file), CX registers +0x18, SH
//! registers +0x20, specials +0x28, input semantics +0x30, output semantics
//! +0x38; u32 header size +0x40, shader size +0x44, ECB size +0x48, target
//! +0x4c, input semantic count +0x50; u16 scratch +0x54, output semantic
//! count +0x56, special sizes +0x58; u8 type +0x5a, CX count +0x5b, SH count
//! +0x5c. Registers are (index, value) u32 pairs.

use std::collections::HashMap;

/// The `.csdr` folders of the game, relative to its root, and what they hold.
pub const ROOTS: [(&str, Origin); 3] = [
    ("coredata/enginesupport/shaders/_ps5", Origin::Engine),
    ("materials/!cookedshaders", Origin::Material),
    ("particles/!cookedparticleshaders", Origin::Particle),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Origin {
    Engine,
    Material,
    Particle,
    /// The executable's own shaders (`read_executable`).
    Executable,
}

impl Origin {
    pub fn name(self) -> &'static str {
        match self {
            Origin::Engine => "engine",
            Origin::Material => "material",
            Origin::Particle => "particle",
            Origin::Executable => "executable",
        }
    }
}

/// One program of a bundle.
#[derive(Clone, Debug)]
pub struct Program {
    /// The bundle entry's stage word.
    pub stage: u32,
    /// The bundle entry's second word.
    pub flag: u32,
    /// The code as stored (the program may start after data: [`Object::program_offset`]).
    pub code: Vec<u32>,
    /// The Agc shader object (self-relative pointers as stored).
    pub object: Vec<u8>,
}

fn rd32(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at.checked_add(4)?).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
}

fn rd64(b: &[u8], at: usize) -> Option<u64> {
    b.get(at..at.checked_add(8)?).map(|x| u64::from_le_bytes([x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]]))
}

fn rd16(b: &[u8], at: usize) -> Option<u16> {
    b.get(at..at.checked_add(2)?).map(|x| u16::from_le_bytes([x[0], x[1]]))
}

/// Reads a bundle's programs. Errors name what did not fit.
pub fn read_bundle(b: &[u8]) -> Result<Vec<Program>, String> {
    let n = rd32(b, 4).ok_or("shorter than its header")?;
    if n == 0 || n > 64 {
        return Err(format!("program count {n}"));
    }
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n as usize {
        let e = 8 + 20 * i;
        let (Some(stage), Some(flag), Some(size), Some(meta), Some(off)) = (rd32(b, e), rd32(b, e + 4), rd32(b, e + 8), rd32(b, e + 12), rd32(b, e + 16)) else {
            return Err(format!("entry {i} past the end"));
        };
        let at = e + 16 + off as usize;
        let code = b.get(at..at + size as usize).ok_or_else(|| format!("entry {i}: code {at:#x}+{size:#x} past the end ({:#x})", b.len()))?;
        if size % 4 != 0 {
            return Err(format!("entry {i}: code size {size:#x}"));
        }
        let oat = at + size as usize;
        let object = b.get(oat..oat + meta as usize).ok_or_else(|| format!("entry {i}: object {oat:#x}+{meta:#x} past the end"))?.to_vec();
        let code = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        out.push(Program { stage, flag, code, object });
    }
    Ok(out)
}

pub const OBJECT_MAGIC: u32 = 0x3433_3231;
pub const OBJECT_VERSION: u32 = 0x18;

/// Field offsets of the shader object.
pub mod field {
    pub const USER_DATA: usize = 0x08;
    pub const CODE: usize = 0x10;
    pub const CX_REGS: usize = 0x18;
    pub const SH_REGS: usize = 0x20;
    pub const SPECIALS: usize = 0x28;
    pub const INPUT_SEMANTICS: usize = 0x30;
    pub const OUTPUT_SEMANTICS: usize = 0x38;
    pub const HEADER_SIZE: usize = 0x40;
    pub const SHADER_SIZE: usize = 0x44;
    pub const NUM_INPUT_SEMANTICS: usize = 0x50;
    pub const SCRATCH_DW: usize = 0x54;
    pub const NUM_OUTPUT_SEMANTICS: usize = 0x56;
    pub const TYPE: usize = 0x5A;
    pub const NUM_CX: usize = 0x5B;
    pub const NUM_SH: usize = 0x5C;
}

/// The object's type byte (`TYPE`): the stage it programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Compute,
    Pixel,
    /// NGG primitive shader (ES/GS merged): the title's vertex stage.
    Ngg,
    LsHs,
    Gs,
    Hs,
    Other(u8),
}

impl Kind {
    pub fn from_type(t: u8) -> Kind {
        match t {
            0 => Kind::Compute,
            1 => Kind::Pixel,
            2 => Kind::Ngg,
            3 => Kind::LsHs,
            6 => Kind::Gs,
            7 => Kind::Hs,
            o => Kind::Other(o),
        }
    }
    pub fn name(self) -> String {
        match self {
            Kind::Compute => "cs".into(),
            Kind::Pixel => "ps".into(),
            Kind::Ngg => "ngg".into(),
            Kind::LsHs => "lshs".into(),
            Kind::Gs => "gs".into(),
            Kind::Hs => "hs".into(),
            Kind::Other(o) => format!("type{o}"),
        }
    }
    /// SH register (dword index from 0xB000) of the stage's program address.
    pub fn program_register(self) -> Option<u32> {
        Some(match self {
            Kind::Compute => 0x20C,
            Kind::Pixel => 0x008,
            Kind::Ngg => 0x0C8,
            Kind::LsHs => 0x148,
            Kind::Gs => 0x088,
            Kind::Hs => 0x108,
            Kind::Other(_) => return None,
        })
    }
    /// SH register of the stage's RSRC2 (user SGPR count, LDS, ...).
    pub fn rsrc2_register(self) -> Option<u32> {
        Some(match self {
            Kind::Compute => 0x213,
            Kind::Pixel => 0x00B,
            Kind::Ngg | Kind::Gs => 0x08B,
            Kind::LsHs | Kind::Hs => 0x14B,
            Kind::Other(_) => return None,
        })
    }
    /// SH register of the stage's first user-data dword.
    pub fn user_data_register(self) -> Option<u32> {
        Some(match self {
            Kind::Compute => 0x240,
            Kind::Pixel => 0x00C,
            Kind::Ngg | Kind::Gs => 0x08C,
            Kind::LsHs | Kind::Hs => 0x14C,
            Kind::Other(_) => return None,
        })
    }
    /// The SGPR that receives user-data dword 0 (merged and NGG stages put
    /// their system values first).
    pub fn user_base(self) -> u16 {
        match self {
            Kind::Ngg | Kind::LsHs | Kind::Gs | Kind::Hs => 8,
            _ => 0,
        }
    }
}

/// A shader object read in place (pointers resolved against its own bytes).
#[derive(Clone, Copy)]
pub struct Object<'a> {
    pub bytes: &'a [u8],
}

impl<'a> Object<'a> {
    pub fn parse(bytes: &'a [u8]) -> Option<Object<'a>> {
        (rd32(bytes, 0)? == OBJECT_MAGIC && rd32(bytes, 4)? == OBJECT_VERSION && bytes.len() >= 0x60).then_some(Object { bytes })
    }
    pub fn u8_at(&self, at: usize) -> Option<u8> {
        self.bytes.get(at).copied()
    }
    pub fn u16_at(&self, at: usize) -> Option<u16> {
        rd16(self.bytes, at)
    }
    pub fn u32_at(&self, at: usize) -> Option<u32> {
        rd32(self.bytes, at)
    }
    pub fn u64_at(&self, at: usize) -> Option<u64> {
        rd64(self.bytes, at)
    }
    /// The offset a self-relative pointer field at `at` names, if set.
    pub fn ptr(&self, at: usize) -> Option<usize> {
        let v = rd64(self.bytes, at)?;
        if v == 0 {
            return None;
        }
        let t = (at as u64).checked_add(v)?;
        (t < self.bytes.len() as u64).then_some(t as usize)
    }
    pub fn kind(&self) -> Kind {
        Kind::from_type(self.u8_at(field::TYPE).unwrap_or(0xFF))
    }
    fn regs(&self, ptr_field: usize, count_field: usize) -> Vec<(u32, u32)> {
        let (Some(at), Some(n)) = (self.ptr(ptr_field), self.u8_at(count_field)) else { return Vec::new() };
        (0..n as usize).filter_map(|i| Some((rd32(self.bytes, at + 8 * i)?, rd32(self.bytes, at + 8 * i + 4)?))).collect()
    }
    /// SH registers (dword index from 0xB000, value).
    pub fn sh_regs(&self) -> Vec<(u32, u32)> {
        self.regs(field::SH_REGS, field::NUM_SH)
    }
    /// Context registers (dword index from 0xA000, value).
    pub fn cx_regs(&self) -> Vec<(u32, u32)> {
        self.regs(field::CX_REGS, field::NUM_CX)
    }
    pub fn sh(&self, reg: u32) -> Option<u32> {
        self.sh_regs().into_iter().find(|&(r, _)| r == reg).map(|(_, v)| v)
    }
    /// A context register as the object sets it (dword index from 0xA000).
    pub fn cx(&self, reg: u32) -> Option<u32> {
        self.cx_regs().into_iter().find(|&(r, _)| r == reg).map(|(_, v)| v)
    }
    /// The pixel stage's input semantics, a word each (semantic[7:0], hardware mapping[15:8],
    /// f16 halves[21:20], flat[22], linear[23], custom[24], default value[29:28]), as the port's
    /// `sceAgc` linking reads them.
    pub fn input_semantic_words(&self) -> Vec<u32> {
        let (Some(at), Some(n)) = (self.ptr(field::INPUT_SEMANTICS), self.u32_at(field::NUM_INPUT_SEMANTICS)) else { return Vec::new() };
        (0..n.min(64) as usize).filter_map(|i| self.u32_at(at + 4 * i)).collect()
    }
    /// The vertex stage's output semantics, a word each (as `input_semantic_words`; the hardware
    /// mapping is the parameter the stage exports it to).
    pub fn output_semantic_words(&self) -> Vec<u32> {
        let (Some(at), Some(n)) = (self.ptr(field::OUTPUT_SEMANTICS), self.u16_at(field::NUM_OUTPUT_SEMANTICS)) else { return Vec::new() };
        (0..n.min(64) as usize).filter_map(|i| self.u32_at(at + 4 * i)).collect()
    }
    pub fn rsrc2(&self) -> Option<u32> {
        self.sh(self.kind().rsrc2_register()?)
    }
    /// The program's byte offset in the stored code (its address register
    /// pair, relative to the code until creation relocates it).
    pub fn program_offset(&self) -> Option<u64> {
        let lo_reg = self.kind().program_register()?;
        let lo = self.sh(lo_reg)? as u64;
        let hi = self.sh(lo_reg + 1).unwrap_or(0) as u64;
        Some((lo << 8) | ((hi & 0xFF) << 40))
    }
    /// User-data dwords the stage receives (RSRC2 USER_SGPR, with the MSB of
    /// graphics stages).
    pub fn user_sgprs(&self) -> u16 {
        let Some(r) = self.rsrc2() else { return 0 };
        match self.kind() {
            Kind::Compute => ((r >> 1) & 0x1F).min(16) as u16,
            _ => (((r >> 1) & 0x1F) | (((r >> 27) & 1) << 5)).min(32) as u16,
        }
    }
    /// Compute: the thread-group size (COMPUTE_NUM_THREAD_X/Y/Z).
    pub fn threads(&self) -> [u32; 3] {
        [0x207, 0x208, 0x209].map(|r| self.sh(r).map(|v| (v & 0xFFFF).max(1)).unwrap_or(1))
    }
    /// LDS bytes a compute workgroup allocates (RSRC2 LDS_SIZE, 128-dword units on gfx10).
    pub fn lds_bytes(&self) -> u32 {
        match (self.kind(), self.rsrc2()) {
            (Kind::Compute, Some(r)) => ((r >> 15) & 0x1FF) * 512,
            _ => 0,
        }
    }
    pub fn scratch_dwords(&self) -> u16 {
        self.u16_at(field::SCRATCH_DW).unwrap_or(0)
    }
    pub fn input_semantics(&self) -> u32 {
        self.u32_at(field::NUM_INPUT_SEMANTICS).unwrap_or(0)
    }
    pub fn output_semantics(&self) -> u16 {
        self.u16_at(field::NUM_OUTPUT_SEMANTICS).unwrap_or(0)
    }
    /// The user-data description's offset (ShaderUserData), if any.
    pub fn user_data(&self) -> Option<usize> {
        self.ptr(field::USER_DATA)
    }
    /// Compute: the dispatch modifier its specials give (ShaderSpecialRegs +0x10), the bits the
    /// title's dispatches add to DISPATCH_INITIATOR (CS_W32_EN, bit 15: a wave of 32).
    pub fn dispatch_modifier(&self) -> Option<u32> {
        self.u32_at(self.ptr(field::SPECIALS)? + 0x10)
    }
}

/// One `.csdr` file's programs, with where it came from.
pub struct Bundle {
    /// Its path relative to the game's root, with '/' separators.
    pub path: String,
    pub origin: Origin,
    pub programs: Vec<Program>,
}

/// [`read_game`] through another reader of the game's files than a folder (the runtime's game: a
/// folder or the player's archive): `list(dir)` a folder's entries (name, whether a folder),
/// `read(path)` a file, paths relative to the game's root with '/' between.
pub fn read_game_with(list: &dyn Fn(&str) -> Vec<(String, bool)>, read: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> (Vec<Bundle>, Vec<(String, String)>) {
    fn walk_with(list: &dyn Fn(&str) -> Vec<(String, bool)>, dir: &str, out: &mut Vec<String>) {
        for (name, is_dir) in list(dir) {
            let p = format!("{dir}/{name}");
            if is_dir {
                walk_with(list, &p, out);
            } else {
                out.push(p);
            }
        }
    }
    let mut out = Vec::new();
    let mut bad = Vec::new();
    for (rel, origin) in ROOTS {
        let mut files = Vec::new();
        walk_with(list, rel, &mut files);
        files.sort();
        for path in files {
            let name = path.rsplit('/').next().unwrap_or("");
            if !name.to_ascii_lowercase().ends_with(".csdr") || name.contains("_trinity") {
                continue;
            }
            match read(&path).and_then(|b| read_bundle(&b)) {
                Ok(programs) => out.push(Bundle { path, origin, programs }),
                Err(e) => bad.push((path, e)),
            }
        }
    }
    (out, bad)
}

/// Every `.csdr` file under the game's shader roots, `_trinity` (PS5 Pro)
/// copies left out, in a stable order. Files that do not read are returned
/// as (path, error).
pub fn read_game(root: &std::path::Path) -> (Vec<Bundle>, Vec<(String, String)>) {
    let mut out = Vec::new();
    let mut bad = Vec::new();
    for (rel, origin) in ROOTS {
        let mut files = Vec::new();
        walk(&root.join(rel), &mut files);
        files.sort();
        for f in files {
            let name = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !name.to_ascii_lowercase().ends_with(".csdr") || name.contains("_trinity") {
                continue;
            }
            let path = f.strip_prefix(root).unwrap_or(&f).to_string_lossy().replace('\\', "/");
            match std::fs::read(&f).map_err(|e| e.to_string()).and_then(|b| read_bundle(&b)) {
                Ok(programs) => out.push(Bundle { path, origin, programs }),
                Err(e) => bad.push((path, e)),
            }
        }
    }
    (out, bad)
}

/// The executable's own shaders, as one bundle (NATIVE-FINDINGS.md 2026-12-05 night: 84 in the
/// 1.07 executable, 66 compute, 16 pixel and 2 vertex programs; ten of the eleven programs play met
/// outside the shader library are among them). Its Agc objects lie back to back in its data, each
/// the next's start at its header size, and their code after them in the same order, each program
/// at the 256-byte boundary after the one before (the object's shader size). Where the code starts
/// comes from the executable's relocations: the pointer pairs it relocates for its shader
/// creations, an object's address and then its code's (eleven, every one at the place this order
/// gives). The plain executable is `decrypted/eboot.bin` (else `eboot.bin` when it is plain ELF).
pub fn read_executable(root: &std::path::Path) -> Result<Bundle, String> {
    let (path, b) = ["decrypted/eboot.bin", "eboot.bin"]
        .iter()
        .find_map(|rel| {
            let b = std::fs::read(root.join(rel)).ok()?;
            (b.get(..4) == Some(b"\x7fELF".as_slice())).then(|| (rel.to_string(), b))
        })
        .ok_or("no plain executable (decrypted/eboot.bin)")?;
    executable_bundle(&path, &b)
}

/// [`read_executable`] for an executable already read (`path` its name in the game's files):
/// a plain ELF.
pub fn executable_bundle(path: &str, b: &[u8]) -> Result<Bundle, String> {
    let path = path.to_string();
    let bad = |what: &str| format!("{path}: {what}");
    // The loaded segments (file offset, address, file size) and the dynamic table.
    let phoff = rd64(&b, 0x20).ok_or_else(|| bad("no program headers"))? as usize;
    let (phent, phnum) = (rd16(&b, 0x36).unwrap_or(0) as usize, rd16(&b, 0x38).unwrap_or(0) as usize);
    let mut loads: Vec<(u64, u64, u64)> = Vec::new();
    let mut dynamic = None;
    for i in 0..phnum {
        let h = phoff + i * phent;
        let (Some(t), Some(off), Some(va), Some(fs)) = (rd32(&b, h), rd64(&b, h + 8), rd64(&b, h + 16), rd64(&b, h + 32)) else {
            return Err(bad("a program header past the end"));
        };
        match t {
            1 => loads.push((off, va, fs)),
            2 => dynamic = Some((off, fs)),
            _ => {}
        }
    }
    let to_va = |o: u64| loads.iter().find(|&&(off, _, fs)| (off..off + fs).contains(&o)).map(|&(off, va, _)| va + (o - off));
    let to_off = |v: u64| loads.iter().find(|&&(_, va, fs)| (va..va + fs).contains(&v)).map(|&(off, va, _)| off + (v - va));
    // The objects (8-byte aligned), in one run.
    let mut objs: Vec<(usize, usize)> = Vec::new();
    let mut o = 0usize;
    while o + 0x60 <= b.len() {
        if rd32(&b, o) == Some(OBJECT_MAGIC) && rd32(&b, o + 4) == Some(OBJECT_VERSION) {
            let size = rd32(&b, o + field::HEADER_SIZE).unwrap_or(0) as usize;
            if size >= 0x60 && o + size <= b.len() {
                objs.push((o, size));
            }
        }
        o += 8;
    }
    if objs.is_empty() {
        return Err(bad("no shader objects"));
    }
    if objs.windows(2).any(|w| w[0].0 + w[0].1 != w[1].0) {
        return Err(bad("its shader objects are not one run"));
    }
    let sizes: Vec<u64> = objs.iter().map(|&(o, _)| rd32(&b, o + field::SHADER_SIZE).unwrap_or(0) as u64).collect();
    let vas: Vec<u64> = objs.iter().map(|&(o, _)| to_va(o as u64)).collect::<Option<_>>().ok_or_else(|| bad("an object outside the loaded segments"))?;
    // The relocated pointer pairs (R_X86_64_RELATIVE: where, what) naming an object, then its code.
    let (doff, dsize) = dynamic.ok_or_else(|| bad("no dynamic table"))?;
    let (mut rela, mut relasz) = (0u64, 0u64);
    for i in 0..(dsize / 16) as usize {
        let e = doff as usize + 16 * i;
        match (rd64(&b, e), rd64(&b, e + 8)) {
            (Some(0), _) | (None, _) => break,
            (Some(7), Some(v)) => rela = v,
            (Some(8), Some(v)) => relasz = v,
            _ => {}
        }
    }
    let ro = to_off(rela).ok_or_else(|| bad("no relocation table"))? as usize;
    let mut rel: HashMap<u64, u64> = HashMap::new();
    for i in 0..(relasz / 24) as usize {
        let e = ro + 24 * i;
        if let (Some(at), Some(info), Some(add)) = (rd64(&b, e), rd64(&b, e + 8), rd64(&b, e + 16)) {
            if info & 0xFFFF_FFFF == 8 {
                rel.insert(at, add);
            }
        }
    }
    let index: HashMap<u64, usize> = vas.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut anchors: Vec<(usize, u64)> = rel.iter().filter_map(|(&at, &add)| Some((*index.get(&add)?, *rel.get(&(at + 8))?))).filter(|&(_, c)| !index.contains_key(&c)).collect();
    anchors.sort_unstable();
    anchors.dedup();
    let &(k, c) = anchors.first().ok_or_else(|| bad("no relocated pointer to a shader's code"))?;
    // Each program at the next 256-byte boundary: the code's addresses from the first anchor.
    let step = |i: usize| (sizes[i] + 0xFF) & !0xFF;
    let mut code = vec![0u64; objs.len()];
    code[k] = c;
    for i in k + 1..objs.len() {
        code[i] = code[i - 1] + step(i - 1);
    }
    for i in (0..k).rev() {
        code[i] = code[i + 1].checked_sub(step(i)).ok_or_else(|| bad("the code before its start"))?;
    }
    if let Some(&(i, c)) = anchors.iter().find(|&&(i, c)| code[i] != c) {
        return Err(bad(&format!("object {i}'s code at {c:#x}, not at {:#x} as the order gives", code[i])));
    }
    let mut programs = Vec::with_capacity(objs.len());
    for (i, &(o, size)) in objs.iter().enumerate() {
        let at = to_off(code[i]).ok_or_else(|| bad(&format!("object {i}'s code outside the file")))? as usize;
        let words = b.get(at..at + sizes[i] as usize).ok_or_else(|| bad(&format!("object {i}'s code past the end")))?;
        programs.push(Program { stage: b[o + field::TYPE] as u32, flag: 0, code: words.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(), object: b[o..o + size].to_vec() });
    }
    Ok(Bundle { path, origin: Origin::Executable, programs })
}

fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        match e.file_type() {
            Ok(t) if t.is_dir() => walk(&p, out),
            Ok(_) => out.push(p),
            Err(_) => {}
        }
    }
}

/// FNV-1a over a program's words (the port's code hashes are its own; this
/// one only names programs within the survey).
pub fn hash_words(w: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in w {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bundle of one program built by hand: the header, one entry, code,
    /// and an object with two SH registers.
    fn sample() -> Vec<u8> {
        let mut b = vec![0u8; 8 + 20];
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
        let code: [u32; 2] = [0xBF81_0000, 0]; // s_endpgm, padding
        let e = 8;
        let code_at = b.len();
        b[e..e + 4].copy_from_slice(&0u32.to_le_bytes());
        b[e + 8..e + 12].copy_from_slice(&8u32.to_le_bytes());
        let mut obj = vec![0u8; 0x60];
        obj[0..4].copy_from_slice(&OBJECT_MAGIC.to_le_bytes());
        obj[4..8].copy_from_slice(&OBJECT_VERSION.to_le_bytes());
        obj[field::TYPE] = 0;
        obj[field::NUM_SH] = 2;
        let regs_at = obj.len();
        obj.extend_from_slice(&0x213u32.to_le_bytes());
        obj.extend_from_slice(&((3u32 << 1) | (2 << 15)).to_le_bytes());
        obj.extend_from_slice(&0x207u32.to_le_bytes());
        obj.extend_from_slice(&64u32.to_le_bytes());
        let rel = (regs_at - field::SH_REGS) as u64;
        obj[field::SH_REGS..field::SH_REGS + 8].copy_from_slice(&rel.to_le_bytes());
        b[e + 12..e + 16].copy_from_slice(&(obj.len() as u32).to_le_bytes());
        b[e + 16..e + 20].copy_from_slice(&((code_at - (e + 16)) as u32).to_le_bytes());
        for w in code {
            b.extend_from_slice(&w.to_le_bytes());
        }
        b.extend_from_slice(&obj);
        b
    }

    #[test]
    fn reads_a_bundle_and_its_object() {
        let b = sample();
        let p = read_bundle(&b).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].code, vec![0xBF81_0000, 0]);
        let o = Object::parse(&p[0].object).unwrap();
        assert_eq!(o.kind(), Kind::Compute);
        assert_eq!(o.user_sgprs(), 3);
        assert_eq!(o.threads(), [64, 1, 1]);
        assert_eq!(o.lds_bytes(), 1024);
    }

    #[test]
    fn refuses_what_does_not_fit() {
        let mut b = sample();
        b[4..8].copy_from_slice(&65u32.to_le_bytes());
        assert!(read_bundle(&b).is_err());
        let b = sample();
        assert!(read_bundle(&b[..b.len() - 1]).is_err());
    }
    /// An executable of one segment (loaded 0x10000 above its file offsets) holding two shader
    /// objects, their code at 256-byte boundaries after them, and a relocated pointer pair for each
    /// (the object, then its code).
    fn executable() -> Vec<u8> {
        const VA: u64 = 0x10000;
        let mut b = vec![0u8; 0x1000];
        b[..4].copy_from_slice(b"ELF");
        b[4] = 2;
        b[5] = 1;
        b[0x20..0x28].copy_from_slice(&0x40u64.to_le_bytes());
        b[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        b[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
        let ph = |b: &mut Vec<u8>, at: usize, t: u32, off: u64, size: u64| {
            b[at..at + 4].copy_from_slice(&t.to_le_bytes());
            b[at + 8..at + 16].copy_from_slice(&off.to_le_bytes());
            b[at + 16..at + 24].copy_from_slice(&(off + VA).to_le_bytes());
            b[at + 32..at + 40].copy_from_slice(&size.to_le_bytes());
        };
        ph(&mut b, 0x40, 1, 0, 0x1000);
        ph(&mut b, 0x78, 2, 0x100, 0x30);
        // The dynamic table: the relocations at 0x140, two of 24 bytes.
        let put = |b: &mut Vec<u8>, at: usize, v: u64| b[at..at + 8].copy_from_slice(&v.to_le_bytes());
        put(&mut b, 0x100, 7);
        put(&mut b, 0x108, 0x140 + VA);
        put(&mut b, 0x110, 8);
        put(&mut b, 0x118, 96);
        // The objects at 0x200 and 0x260 (0x60 bytes each), the code at 0x300 and 0x400.
        for (o, size, kind) in [(0x200usize, 8u32, 0u8), (0x260, 0x104, 1)] {
            b[o..o + 4].copy_from_slice(&OBJECT_MAGIC.to_le_bytes());
            b[o + 4..o + 8].copy_from_slice(&OBJECT_VERSION.to_le_bytes());
            b[o + field::HEADER_SIZE..o + field::HEADER_SIZE + 4].copy_from_slice(&0x60u32.to_le_bytes());
            b[o + field::SHADER_SIZE..o + field::SHADER_SIZE + 4].copy_from_slice(&size.to_le_bytes());
            b[o + field::TYPE] = kind;
        }
        b[0x300..0x304].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
        b[0x400..0x404].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        b[0x500..0x504].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
        // The pairs: the second object's address at 0x800, its code's at 0x808; the first's at
        // 0x810 and 0x818.
        for (k, (at, to)) in [(0x800u64, 0x260u64), (0x808, 0x400), (0x810, 0x200), (0x818, 0x300)].into_iter().enumerate() {
            let r = 0x140 + 24 * k;
            put(&mut b, r, at + VA);
            put(&mut b, r + 8, 8);
            put(&mut b, r + 16, to + VA);
        }
        b
    }

    #[test]
    fn reads_the_executables_shaders() {
        let d = std::env::temp_dir().join(format!("shaderlib-exe-{}", std::process::id()));
        std::fs::create_dir_all(d.join("decrypted")).unwrap();
        std::fs::write(d.join("decrypted").join("eboot.bin"), executable()).unwrap();
        let r = read_executable(&d);
        let _ = std::fs::remove_dir_all(&d);
        let b = r.unwrap();
        assert_eq!(b.origin, Origin::Executable);
        assert_eq!(b.programs.len(), 2);
        assert_eq!(b.programs[0].code, vec![0xBF81_0000, 0]);
        assert_eq!(b.programs[1].code.len(), 0x41);
        assert_eq!(b.programs[1].code[0], 0x1234_5678);
        assert_eq!(b.programs[1].code[0x40], 0xBF81_0000);
        assert_eq!(Object::parse(&b.programs[1].object).unwrap().kind(), Kind::Pixel);
    }

    #[test]
    fn refuses_an_executable_whose_pairs_disagree() {
        let mut b = executable();
        // (The second object's code named one boundary later than the order gives.)
        b[0x140 + 24 + 16..0x140 + 24 + 24].copy_from_slice(&(0x500u64 + 0x10000).to_le_bytes());
        let d = std::env::temp_dir().join(format!("shaderlib-exe2-{}", std::process::id()));
        std::fs::create_dir_all(d.join("decrypted")).unwrap();
        std::fs::write(d.join("decrypted").join("eboot.bin"), b).unwrap();
        let r = read_executable(&d);
        let _ = std::fs::remove_dir_all(&d);
        assert!(r.is_err());
    }
}
