//! On-disk records used by A7 and the native shader-object store.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use super::bindings::ResourceWriteBits;
use super::store_id::Fnv;
use crate::gpu::shaders::hash_words;
use rdna::translate::{Spec, Stage};

pub(crate) mod compute;
#[cfg(test)]
mod covscan;
#[cfg(test)]
mod covscan3;
pub(crate) mod computevk;
mod ebootset;
pub(crate) mod fromsave;
pub(in crate::gpu::native_pass) mod kinds;
mod lanes;
pub(crate) mod lax;
pub(crate) mod layout;
mod native;
pub(crate) mod census;
mod floatcensus;
mod lanescensus;
pub(in crate::gpu) mod receipts;
pub(in crate::gpu::native_pass) mod recipe;
pub(crate) mod ready;
pub(crate) mod shared;
pub(crate) mod wholecover;
pub(crate) mod wholeset;
pub(crate) mod wholetool;
pub(crate) mod reuse;
mod sharedtool;
mod timer;
pub(crate) mod startup;
pub(crate) mod tool;
pub(in crate::gpu::native_pass::direct) mod vulkan;

pub(crate) use vulkan::PreparedObjects;

pub(super) use native::{NativeTag, NativeTags};

#[cfg(test)]
pub(super) mod tests;

// P004 (owner approval 2026-12-05, RPERF-D141): a stage header may end with the
// stage's saved semantic words (store_id::recorded_semantics). The layout is P003's.
const PROGRAM_MAGIC: &[u8; 8] = b"DSA7P004";
const PROGRAM_MAGIC_V3: &[u8; 8] = b"DSA7P003";
const PROGRAM_MAGIC_V2: &[u8; 8] = b"DSA7P002";
const PROGRAM_MAGIC_V1: &[u8; 8] = b"DSA7P001";
const BINARY_MAGIC: &[u8; 8] = b"DSA7B005";
const BINARY_MAGIC_V4: &[u8; 8] = b"DSA7B004";
const BINARY_MAGIC_V3: &[u8; 8] = b"DSA7B003";
const BINARY_MAGIC_V1: &[u8; 8] = b"DSA7B001";
const BINARY_MAGIC_V2: &[u8; 8] = b"DSA7B002";
pub(super) const MAX_CODE_WORDS: usize = 65_536;
/// The most semantic words a stage header may carry (PS inputs are at most 32).
pub(super) const MAX_SEMANTICS: usize = 64;
pub(super) const MAX_HEADER_BYTES: usize = 0x1e + 2 * 255 * 8 + 4 * MAX_SEMANTICS;
const MAX_SPEC_BYTES: usize = 256 * 1024;
pub(super) const MAX_BINDINGS: usize = 512;
// The final analysis visits each instruction once and records at most
// an image and its sampler. There is at least one word per instruction.
const MAX_PROGRAM_BYTES: usize = 2 * (6 * MAX_CODE_WORDS + MAX_HEADER_BYTES + MAX_SPEC_BYTES) + 16 * MAX_BINDINGS + native::MAX_NATIVE_BYTES + 1024;
pub(super) const MAX_BINARY_BYTES: usize = 64 * 1024 * 1024;

pub(super) fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = Fnv::new();
    hash.bytes(bytes);
    hash.finish()
}

pub(in crate::gpu) fn words_hash(words: &[u32]) -> u64 {
    let mut hash = Fnv::new();
    for &word in words {
        hash.u32(word);
    }
    hash.finish()
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct Family(pub u64, pub i32);

impl fmt::Display for Family {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#x}:{}", self.0, self.1)
    }
}

impl std::str::FromStr for Family {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (address, draw) = text.split_once(':').ok_or("expected a family as <hex-address>:<draw-index>")?;
        Ok(Self(
            u64::from_str_radix(address.trim_start_matches("0x"), 16).map_err(|_| "invalid family address")?,
            draw.parse().map_err(|_| "invalid family draw index")?,
        ))
    }
}

/// H+0x40 through H+0x5d inclusive, followed by the CX and SH register pairs.
/// The caller supplies the address register for this shader's AGC stage.
pub(super) fn normalize_header(bytes: &mut [u8], cx_count: usize, program_lo: u32) -> Option<()> {
    let sh = bytes.get_mut(0x1e + cx_count * 8..)?;
    let index = sh.chunks_exact(8).zip(sh.chunks_exact(8).skip(1)).position(|(lo, hi)| {
        lo[..4] == program_lo.to_le_bytes() && hi[..4] == (program_lo + 1).to_le_bytes()
    })?;
    let at = index * 8;
    sh[at + 4..at + 8].fill(0);
    sh[at + 12] = 0;
    Some(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) struct Binding {
    pub slot: u32,
    pub kind: u32,
    pub count: u32,
    pub stages: u32,
}

impl Binding {
    fn words(self) -> [u32; 4] {
        [self.slot, self.kind, self.count, self.stages]
    }
}

pub(super) fn bindings_hash(flags: u32, bindings: &[Binding]) -> u64 {
    let mut hash = Fnv::new();
    hash.u32(flags);
    hash.u32(bindings.len() as u32);
    for binding in bindings {
        for word in binding.words() {
            hash.u32(word);
        }
    }
    hash.finish()
}

/// The error of spec words that do not read: when they start with another version token (`rdna::translate::words_other_token`: the words of a
/// build before the current grammar, `s1`), the named skip `spec_words_old_token` (see `is_old_token`), else `other`. The words are never
/// read by the current grammar; a record or shape of the old token is made again under the current one, not an error of the build.
pub(super) fn undecodable_words(words: &str, other: &str) -> String {
    match rdna::translate::words_other_token(words) {
        Some(token) => format!("{}: the words are of token {token}, this build reads {}", rdna::translate::OLD_TOKEN_NAME, rdna::translate::WORDS_TOKEN),
        None => other.to_string(),
    }
}

/// An error made by `undecodable_words` for an old token.
pub(super) fn is_old_token(error: &str) -> bool {
    error.starts_with(rdna::translate::OLD_TOKEN_NAME)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct StageRecord {
    pub header: Vec<u8>,
    pub code: Vec<u32>,
    pub code_hash: u64,
    pub spec: String,
    pub spirv_hash: u64,
    /// Original capture specs and hashes, retained in memory during a B005 build.
    pub original_modules: Vec<(String, u64)>,
    pub write_bits: Option<Vec<ResourceWriteBits>>,
}

impl StageRecord {
    pub(super) fn id(&self) -> u64 {
        let mut hash = Fnv::new();
        hash.u32(self.header.len() as u32);
        hash.bytes(&self.header);
        hash.u32(self.code.len() as u32);
        for &word in &self.code {
            hash.u32(word);
        }
        hash.bytes(self.spec.as_bytes());
        hash.finish()
    }

    pub(super) fn key_spec(&self) -> Result<Spec, String> {
        let key = Spec::from_words(&self.spec).ok_or_else(|| undecodable_words(&self.spec, "can't decode spec"))?;
        if key.code_base != 0 || key.to_words() != self.spec {
            return Err("spec is not in canonical key form".into());
        }
        Ok(key)
    }

    fn validate(&self, expected: impl Fn(Stage) -> bool) -> Result<(), String> {
        if !(0x1e..=MAX_HEADER_BYTES).contains(&self.header.len())
            || self.code.is_empty() || self.code.len() > MAX_CODE_WORDS
            || self.spec.len() > MAX_SPEC_BYTES
            || self.write_bits.as_ref().is_some_and(|bits| bits.len() > 2 * self.code.len())
        {
            return Err("stage lengths are out of bounds".into());
        }
        if hash_words(&self.code) != self.code_hash {
            return Err("stored code does not match its hash".into());
        }
        if !expected(self.key_spec()?.stage) {
            return Err("wrong shader stage".into());
        }
        Ok(())
    }

    fn encode(&self, out: &mut Vec<u8>) {
        put_bytes(out, &self.header);
        put_u32(out, self.code.len() as u32);
        for &word in &self.code {
            put_u32(out, word);
        }
        put_u64(out, self.code_hash);
        put_bytes(out, self.spec.as_bytes());
        put_u64(out, self.spirv_hash);
    }

    fn decode(input: &mut Bytes<'_>) -> Result<Self, String> {
        let header = input.bytes(MAX_HEADER_BYTES)?.into();
        let words = input.len(MAX_CODE_WORDS)?;
        let code = input.take(words * 4)?.chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
        let code_hash = input.u64()?;
        let spec = std::str::from_utf8(input.bytes(MAX_SPEC_BYTES)?).map_err(|_| "invalid spec text")?.into();
        let spirv_hash = input.u64()?;
        Ok(Self { header, code, code_hash, spec, spirv_hash, original_modules: Vec::new(), write_bits: None })
    }

    fn encode_write_bits(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.write_bits.is_some()));
        if let Some(bits) = &self.write_bits {
            put_u32(out, bits.len() as u32);
            out.extend(bits.iter().map(|bit| u8::from(bit.written) | match bit.global {
                None => 0,
                Some(false) => 2,
                Some(true) => 4,
            }));
        }
    }

    fn decode_write_bits(&mut self, input: &mut Bytes<'_>) -> Result<(), String> {
        if input.boolean()? {
            let count = input.len(2 * self.code.len())?;
            let bits = input.take(count)?.iter().map(|&byte| {
                let global = match byte & !1 {
                    0 => None,
                    2 => Some(false),
                    4 => Some(true),
                    _ => return Err("invalid resource write bits"),
                };
                Ok(ResourceWriteBits { written: byte & 1 != 0, global })
            }).collect::<Result<Vec<_>, _>>()?;
            self.write_bits = Some(bits);
        }
        Ok(())
    }

    fn merge_write_bits(&mut self, mut old: Self) -> Result<(), String> {
        let current = self.write_bits.take();
        let saved = old.write_bits.take();
        if *self != old || matches!((&current, &saved), (Some(a), Some(b)) if a != b) {
            return Err("different program data for the same pair ID".into());
        }
        self.write_bits = current.or(saved);
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Program {
    pub vs: StageRecord,
    pub ps: Option<StageRecord>,
    pub push: bool,
    pub sgpr_pc: bool,
    pub flags: u32,
    pub bindings: Vec<Binding>,
    pub store_ids: NativeTags,
}

impl Program {
    /// The record was made from a saved frame's own registers (`fromsave`): its store ids are exactly
    /// `unformed:saved_frame`. Its spec words (the render target classes of the exports) came from the draw's
    /// CB_COLORn_INFO, which a formed store id or a legacy record does not carry.
    pub(super) fn from_saved_frame(&self) -> bool {
        use super::store_id::Unformed;
        self.store_ids.len() == 1 && self.store_ids.contains(&native::NativeTag::Unformed(Unformed::SavedFrame))
    }

    /// The record was made from the game's shader files (`wholeset`): its store ids include `unformed:game_file`.
    pub(super) fn from_game_file(&self) -> bool {
        use super::store_id::Unformed;
        self.store_ids.contains(&native::NativeTag::Unformed(Unformed::GameFile))
    }

    /// The spec's render target classes are explicit: a saved frame's (read from the draw's own CB_COLORn_INFO) or a
    /// game file's (enumerated, one record for each class of an export the format leaves untyped). A formed store
    /// id alone or a legacy record carries none (`MrtClass::of_slot`).
    pub(super) fn classes_explicit(&self) -> bool {
        self.from_saved_frame() || self.from_game_file()
    }

    pub(super) fn id(&self) -> u64 {
        let mut hash = Fnv::new();
        hash.u64(self.vs.id());
        hash.u64(self.ps.as_ref().map_or(0, StageRecord::id));
        hash.bytes(&[u8::from(self.push), u8::from(self.sgpr_pc)]);
        hash.u32(self.bindings.len() as u32);
        for binding in &self.bindings {
            for word in binding.words() {
                hash.u32(word);
            }
        }
        hash.finish()
    }

    /// The program's images and samplers are in the bindless set (`Spec::bindless` of its stages).
    pub(super) fn bindless(&self) -> bool {
        self.vs.key_spec().is_ok_and(|s| s.bindless)
    }

    fn validate(&self) -> Result<(), String> {
        // The first stage is the vertex, mesh, or tessellation evaluation stage.
        self.vs.validate(|stage| matches!(stage, Stage::Vertex | Stage::MeshGs(_) | Stage::TessEval))?;
        if let Some(ps) = &self.ps {
            ps.validate(|stage| stage == Stage::Fragment)?;
        }
        let push = ash::vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR.as_raw();
        if self.flags != if self.push { push } else { 0 } || self.bindings.len() > MAX_BINDINGS {
            return Err("invalid layout flags or binding count".into());
        }
        if self.store_ids.is_empty() || self.store_ids.len() > native::MAX_NATIVE_TAGS
            || self.store_ids.iter().any(|tag| tag.formed().is_some_and(|id| id.ps.is_some() != self.ps.is_some()))
        {
            return Err("invalid shader store id annotations".into());
        }
        Ok(())
    }

    pub(super) fn encode(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let mut out = PROGRAM_MAGIC.to_vec();
        put_bytes(&mut out, rdna::SOURCE_HASH.as_bytes());
        put_u64(&mut out, self.id());
        out.extend_from_slice(&[u8::from(self.ps.is_some()), u8::from(self.push), u8::from(self.sgpr_pc)]);
        put_u32(&mut out, self.flags);
        put_u32(&mut out, self.bindings.len() as u32);
        for binding in &self.bindings {
            for word in binding.words() {
                put_u32(&mut out, word);
            }
        }
        self.vs.encode(&mut out);
        if let Some(ps) = &self.ps {
            ps.encode(&mut out);
        }
        put_bytes(&mut out, native::encode(&self.store_ids).as_bytes());
        self.vs.encode_write_bits(&mut out);
        if let Some(ps) = &self.ps {
            ps.encode_write_bits(&mut out);
        }
        seal(&mut out);
        Ok(out)
    }

    fn decode(bytes: &[u8]) -> Result<Self, String> {
        let magic = if bytes.starts_with(PROGRAM_MAGIC) {
            PROGRAM_MAGIC
        } else if bytes.starts_with(PROGRAM_MAGIC_V3) {
            PROGRAM_MAGIC_V3
        } else if bytes.starts_with(PROGRAM_MAGIC_V2) {
            PROGRAM_MAGIC_V2
        } else {
            PROGRAM_MAGIC_V1
        };
        let mut input = Bytes::checked(bytes, magic)?;
        if input.bytes(128)? != rdna::SOURCE_HASH.as_bytes() {
            return Err("translator source hash differs".into());
        }
        let id = input.u64()?;
        let has_ps = input.boolean()?;
        let push = input.boolean()?;
        let sgpr_pc = input.boolean()?;
        let flags = input.u32()?;
        let count = input.len(MAX_BINDINGS)?;
        let mut bindings = Vec::with_capacity(count);
        for _ in 0..count {
            bindings.push(Binding { slot: input.u32()?, kind: input.u32()?, count: input.u32()?, stages: input.u32()? });
        }
        let mut vs = StageRecord::decode(&mut input)?;
        let mut ps = has_ps.then(|| StageRecord::decode(&mut input)).transpose()?;
        let store_ids = if magic != PROGRAM_MAGIC_V1 {
            let text = std::str::from_utf8(input.bytes(native::MAX_NATIVE_BYTES)?).map_err(|_| "invalid shader store id text")?;
            native::decode(text)?
        } else {
            native::legacy()
        };
        if magic == PROGRAM_MAGIC || magic == PROGRAM_MAGIC_V3 {
            vs.decode_write_bits(&mut input)?;
            if let Some(ps) = &mut ps {
                ps.decode_write_bits(&mut input)?;
            }
        }
        input.end()?;
        let program = Self { vs, ps, push, sgpr_pc, flags, bindings, store_ids };
        program.validate()?;
        if program.id() != id {
            return Err("pair ID differs".into());
        }
        Ok(program)
    }

    /// The registered code hashes of a stored pair (vertex, pixel), read for a report and nothing else (the cover verb): the sealed
    /// file's two stage records with no check of the translator that made it. Never a store lookup: the loader reads `decode`.
    pub(super) fn peek_code_hashes(bytes: &[u8]) -> Result<(u64, Option<u64>), String> {
        let magic = [PROGRAM_MAGIC, PROGRAM_MAGIC_V3, PROGRAM_MAGIC_V2, PROGRAM_MAGIC_V1].into_iter()
            .find(|m| bytes.starts_with(&m[..])).ok_or("no program magic")?;
        let mut input = Bytes::checked(bytes, magic)?;
        input.bytes(128)?;
        input.u64()?;
        let has_ps = input.boolean()?;
        input.boolean()?;
        input.boolean()?;
        input.u32()?;
        let count = input.len(MAX_BINDINGS)?;
        input.take(count * 16)?;
        let vs = StageRecord::decode(&mut input)?;
        let ps = has_ps.then(|| StageRecord::decode(&mut input)).transpose()?;
        Ok((vs.code_hash, ps.map(|p| p.code_hash)))
    }

    pub(super) fn read(input: &Path, id: u64) -> Result<Self, String> {
        let path = child(input, Path::new("programs").join(format!("{id:016x}.a7p")))?;
        let bytes = read_limited(&path, MAX_PROGRAM_BYTES).map_err(|e| format!("{id:016x}: {e}"))?;
        let program = Self::decode(&bytes)?;
        if program.id() != id {
            return Err("record does not match its filename".into());
        }
        Ok(program)
    }

    pub(super) fn write(mut self, input: &Path) -> Result<(), String> {
        let dir = child(input, "programs")?;
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = child(&dir, format!("{:016x}.a7p", self.id()))?;
        match read_limited(&path, MAX_PROGRAM_BYTES) {
            Ok(bytes) => {
                let old = Self::decode(&bytes)?;
                if (old.ps.is_some(), old.push, old.sgpr_pc, old.flags, &old.bindings)
                    != (self.ps.is_some(), self.push, self.sgpr_pc, self.flags, &self.bindings)
                {
                    return Err("different program data for the same pair ID".into());
                }
                self.vs.merge_write_bits(old.vs)?;
                if let Some((stage, saved)) = self.ps.as_mut().zip(old.ps) {
                    stage.merge_write_bits(saved)?;
                }
                self.store_ids.extend(old.store_ids);
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.to_string()),
        }
        atomic_write(&path, &self.encode()?).map_err(|e| e.to_string())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BinaryHeader {
    pub stage: u32,
    pub next_stage: u32,
    pub spirv_hash: u64,
    pub bindings_hash: u64,
    pub subgroup_size: u32,
    pub ps_facts: PsFacts,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct PsFacts {
    pub writes_memory: bool,
    pub lod_atomics: bool,
    pub(super) mrt_mask: u8,
}

impl PsFacts {
    fn word(self) -> u32 {
        u32::from(self.mrt_mask) | (u32::from(self.writes_memory) << 8) | (u32::from(self.lod_atomics) << 9)
    }

    fn from_word(word: u32) -> Option<Self> {
        (word < 1 << 10).then_some(Self {
            mrt_mask: word as u8,
            writes_memory: word & (1 << 8) != 0,
            lod_atomics: word & (1 << 9) != 0,
        })
    }
}

pub(super) fn write_binary(
    path: &Path, identity: &str, header: BinaryHeader, program: u64, rows: &[recipe::RecipeRow], binary: &[u8],
) -> Result<(), String> {
    if binary.is_empty() || binary.len() > MAX_BINARY_BYTES {
        return Err("shader binary size is out of bounds".into());
    }
    let mut out = BINARY_MAGIC.to_vec();
    put_bytes(&mut out, identity.as_bytes());
    put_u32(&mut out, header.stage);
    put_u32(&mut out, header.next_stage);
    put_u64(&mut out, header.spirv_hash);
    put_u64(&mut out, header.bindings_hash);
    put_u32(&mut out, header.subgroup_size);
    put_u32(&mut out, header.ps_facts.word());
    put_u64(&mut out, program);
    recipe::write(&mut out, rows)?;
    put_bytes(&mut out, binary);
    seal(&mut out);
    atomic_write(path, &out).map_err(|e| e.to_string())
}

const MAX_BINARY_FILE_BYTES: usize = MAX_BINARY_BYTES + 8 * 1024 + 80 + 16 * recipe::MAX_ROWS;

pub(super) enum BinaryReadError {
    Missing(String),
    Version(&'static str),
    Record(String),
}

impl From<String> for BinaryReadError {
    fn from(reason: String) -> Self { Self::Record(reason) }
}

impl From<&str> for BinaryReadError {
    fn from(reason: &str) -> Self { Self::Record(reason.into()) }
}

pub(super) fn read_binary(
    path: &Path, identity: &str, expected: BinaryHeader, program: u64,
) -> Result<(Vec<recipe::RecipeRow>, Vec<u8>), BinaryReadError> {
    let bytes = read_limited(path, MAX_BINARY_FILE_BYTES).map_err(|e| e.to_string())?;
    decode_binary(bytes, identity, expected, program)
}

fn read_store_binary(
    dir: &Path, leaf: &str, identity: &str, expected: BinaryHeader, program: u64,
) -> Result<(Vec<recipe::RecipeRow>, Vec<u8>), BinaryReadError> {
    let bytes = read_store_leaf(dir, leaf, MAX_BINARY_FILE_BYTES).map_err(|e| match e.kind() {
        io::ErrorKind::NotFound => BinaryReadError::Missing(e.to_string()),
        _ => BinaryReadError::Record(e.to_string()),
    })?;
    decode_binary(bytes, identity, expected, program)
}

/// Checks the whole file (magic, seal, identity, header, program, recipe, end) and returns its rows and driver payload. The payload is
/// the file's own allocation with the envelope in front of it removed, not a second copy beside the file: a start reads every
/// key's binaries on up to 16 threads, so the copy was a second allocation and fill per stage while the file was still held.
fn decode_binary(
    mut bytes: Vec<u8>, identity: &str, expected: BinaryHeader, program: u64,
) -> Result<(Vec<recipe::RecipeRow>, Vec<u8>), BinaryReadError> {
    let (rows, payload) = parse_binary(&bytes, identity, expected, program)?;
    bytes.truncate(payload.end);
    bytes.drain(..payload.start);
    Ok((rows, bytes))
}

/// Every check of `decode_binary`, borrowing the file: the recipe rows and where in `bytes` the driver payload lies.
fn parse_binary(
    bytes: &[u8], identity: &str, expected: BinaryHeader, program: u64,
) -> Result<(Vec<recipe::RecipeRow>, std::ops::Range<usize>), BinaryReadError> {
    if let Some(version) = older_magic_name(bytes) {
        return Err(BinaryReadError::Version(version));
    }
    let mut input = Bytes::checked(bytes, BINARY_MAGIC)?;
    if input.bytes(8 * 1024)? != identity.as_bytes() {
        return Err("shader binary driver identity differs".into());
    }
    let header = BinaryHeader {
        stage: input.u32()?,
        next_stage: input.u32()?,
        spirv_hash: input.u64()?,
        bindings_hash: input.u64()?,
        subgroup_size: input.u32()?,
        ps_facts: PsFacts::from_word(input.u32()?).ok_or("invalid pixel shader facts")?,
    };
    if input.u64()? != program {
        return Err("recipe_program_differs".into());
    }
    let rows = recipe::read(&mut input)?;
    let binary = input.bytes(MAX_BINARY_BYTES)?;
    input.end()?;
    if header != expected || binary.is_empty() {
        return Err("shader binary header differs or payload is empty".into());
    }
    // `binary` is a sub-slice of `bytes` (`Bytes` only splits), so its offset is the distance between their starts.
    let start = binary.as_ptr() as usize - bytes.as_ptr() as usize;
    Ok((rows, start..start + binary.len()))
}

/// The driver payload of a saved binary of this envelope (`DSA7B005`), read for a reuse (`reuse`): the magic and the seal checked,
/// the driver identity text, the header and the recipe skipped (the reusing build writes its own), the payload non-empty and the
/// file to its end. A file of an older envelope or one that does not read is an error.
pub(super) fn read_payload(path: &Path) -> Result<Vec<u8>, String> {
    let bytes = read_limited(path, MAX_BINARY_BYTES + 8 * 1024 + 80 + 16 * recipe::MAX_ROWS).map_err(|e| e.to_string())?;
    let mut input = Bytes::checked(&bytes, BINARY_MAGIC)?;
    input.bytes(8 * 1024)?;
    let _ = (input.u32()?, input.u32()?, input.u64()?, input.u64()?, input.u32()?, input.u32()?, input.u64()?);
    recipe::read(&mut input)?;
    let binary = input.bytes(MAX_BINARY_BYTES)?;
    input.end()?;
    if binary.is_empty() {
        return Err("shader binary payload is empty".into());
    }
    Ok(binary.into())
}

/// The recipe rows of a saved binary, from its bytes, as the loader reads them but without checking
/// the driver identity, the header or the program id: a test fixture's rows (`bindings` tests).
#[cfg(test)]
pub(super) fn saved_rows(bytes: &[u8]) -> Result<Vec<recipe::RecipeRow>, String> {
    let mut input = Bytes::checked(bytes, BINARY_MAGIC)?;
    input.bytes(8 * 1024)?;
    // The header: stage, next stage, two hashes, subgroup size, pixel facts, program.
    let _ = (input.u32()?, input.u32()?, input.u64()?, input.u64()?, input.u32()?, input.u32()?, input.u64()?);
    recipe::read(&mut input)
}

/// The name of the older envelope a file `read_binary` refused as `Version` was written in, from its
/// first eight bytes. "unknown" for a file that is not one of them (or unreadable).
pub(super) fn older_magic(path: &Path) -> &'static str {
    let mut head = [0u8; 8];
    let read = fs::File::open(path).and_then(|mut file| file.read_exact(&mut head));
    read.ok().and_then(|()| older_magic_name(&head)).unwrap_or("unknown")
}

fn older_magic_name(bytes: &[u8]) -> Option<&'static str> {
    match bytes.get(..8)? {
        head if head == BINARY_MAGIC_V1 => Some("DSA7B001"),
        head if head == BINARY_MAGIC_V2 => Some("DSA7B002"),
        head if head == BINARY_MAGIC_V3 => Some("DSA7B003"),
        head if head == BINARY_MAGIC_V4 => Some("DSA7B004"),
        _ => None,
    }
}

/// The envelope this build writes and reads, for the version warnings.
pub(super) fn binary_magic_name() -> &'static str {
    std::str::from_utf8(BINARY_MAGIC).unwrap_or("unknown")
}

#[cfg(test)]
mod binary_payload_tests {
    use super::*;

    fn header() -> BinaryHeader {
        BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 0x11, bindings_hash: 0x22, subgroup_size: 32, ps_facts: PsFacts::default() }
    }

    fn recipe_rows() -> [recipe::RecipeRow; 3] {
        use recipe::{RecipeOp, RecipeRow};
        [
            RecipeRow { op: RecipeOp::Stage, flags: 1, a: 0, b: 0, c: 0 },
            RecipeRow { op: RecipeOp::Sgpr, flags: 0, a: 0, b: u32::MAX, c: 0 },
            RecipeRow { op: RecipeOp::Stores, flags: 0, a: 0, b: 1, c: kinds::VERSION },
        ]
    }

    fn written(tag: &str, payload: &[u8]) -> (PathBuf, Vec<u8>) {
        let dir = std::env::temp_dir().join(format!("ds-binary-payload-{}-{tag}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("pair.bin");
        write_binary(&path, "driver identity", header(), 7, &recipe_rows(), payload).unwrap();
        let bytes = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap(); fs::remove_dir(&dir).unwrap();
        (path, bytes)
    }

    #[test]
    fn decode_binary_returns_the_payload_in_the_files_own_allocation() {
        let payload: Vec<u8> = (0..4099u32).map(|i| (i * 7 + 3) as u8).collect();
        let (_, bytes) = written("positive", &payload);
        let (file_ptr, file_capacity) = (bytes.as_ptr(), bytes.capacity());
        let Ok((rows, out)) = decode_binary(bytes, "driver identity", header(), 7) else { panic!("a valid binary must decode") };
        assert_eq!(rows.as_slice(), &recipe_rows());
        assert_eq!(out, payload);
        assert_eq!((out.as_ptr(), out.capacity()), (file_ptr, file_capacity), "no second allocation");
    }

    #[test]
    fn decode_binary_keeps_every_check() {
        let payload = vec![0xA5u8; 256];
        let (_, good) = written("negative", &payload);
        let refused = |bytes: Vec<u8>, identity: &str, header: BinaryHeader, program: u64| {
            match decode_binary(bytes, identity, header, program) {
                Ok(_) => None,
                Err(BinaryReadError::Record(reason)) => Some(reason),
                Err(_) => Some("version".to_string()),
            }
        };
        assert_eq!(refused(good.clone(), "driver identity", header(), 8).as_deref(), Some("recipe_program_differs"));
        assert!(refused(good.clone(), "other identity", header(), 7).is_some());
        assert!(refused(good.clone(), "driver identity", BinaryHeader { spirv_hash: 0x12, ..header() }, 7).is_some());
        let mut flipped = good.clone();
        let middle = flipped.len() / 2;
        flipped[middle] ^= 1;
        assert_eq!(refused(flipped, "driver identity", header(), 7).as_deref(), Some("bad checksum"));
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(refused(trailing, "driver identity", header(), 7).is_some());
        assert!(refused(good, "driver identity", header(), 7).is_none());
    }

    #[test]
    fn read_limited_sizes_its_buffer_from_the_file_and_keeps_the_cap() {
        let (path, bytes) = written("limited", &[9u8; 1000]);
        let dir = std::env::temp_dir().join(format!("ds-binary-payload-{}-cap", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let file = dir.join("file.bin");
        fs::write(&file, &bytes).unwrap();
        let read = read_limited(&file, bytes.len()).unwrap();
        assert_eq!((read.len(), read.capacity()), (bytes.len(), bytes.len() + 1), "one exact allocation");
        assert_eq!(read, bytes);
        let too_small = read_limited(&file, bytes.len() - 1).unwrap_err();
        assert_eq!(too_small.kind(), io::ErrorKind::InvalidData);
        assert!(read_limited(&dir.join("missing.bin"), 16).is_err());
        fs::remove_file(&file).unwrap(); fs::remove_dir(&dir).unwrap();
        let _ = path;
    }
}

/// A manifest keeps counts separate from records so an incomplete capture is
/// distinguishable from files lost or damaged after capture.
#[derive(Clone, Debug)]
pub(super) struct PairRow {
    pub id: u64,
    pub vs: u64,
    pub ps: Option<u64>,
    pub draws: u64,
    pub store_ids: NativeTags,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Counts {
    pub draws: u64,
    pub recorded: u64,
    pub dropped: u64,
    pub busy: u64,
    pub cap: u64,
    pub unreadable: u64,
    pub missing: u64,
}

#[derive(Default)]
pub(super) struct Manifest {
    pub pairs: BTreeMap<Family, Vec<PairRow>>,
    pub counts: BTreeMap<Family, Counts>,
    // Informational rows from this capture session. Family validation uses counts and pairs.
    pub caps: Option<String>,
    pub probes: Option<String>,
}

impl Manifest {
    pub(super) fn parse(text: &str) -> Result<Self, String> {
        let mut result = Self::default();
        let mut seen = BTreeSet::new();
        for line in text.lines() {
            let mut columns = line.split_whitespace();
            match columns.next() {
                Some("pair") => {
                    let family = field(&mut columns)?.parse()?;
                    let id = parse_id(field(&mut columns)?)?;
                    let vs = parse_id(prefixed(&mut columns, "vs=")?)?;
                    let ps = match prefixed(&mut columns, "ps=")? {
                        "-" => None,
                        id => Some(parse_id(id)?),
                    };
                    let draws = number(prefixed(&mut columns, "draws=")?)?;
                    if draws == 0 || !seen.insert((family, id)) {
                        return Err("zero draws or duplicate pair".into());
                    }
                    let store_ids = match columns.next() {
                        None => native::legacy(),
                        Some(field) => {
                            let ids = field.strip_prefix("store_ids=")
                                .or_else(|| field.strip_prefix("native=")) // Boot 4 manifest.
                                .ok_or("expected shader store ids")?;
                            native::decode(ids)?
                        }
                    };
                    result.pairs.entry(family).or_default().push(PairRow { id, vs, ps, draws, store_ids });
                }
                Some("counts") => {
                    let family = prefixed(&mut columns, "family=")?.parse()?;
                    let draws = number(prefixed(&mut columns, "draws=")?)?;
                    let recorded = number(prefixed(&mut columns, "recorded=")?)?;
                    let dropped = number(prefixed(&mut columns, "dropped=")?)?;
                    let mut reasons = prefixed(&mut columns, "reasons=")?.split(',');
                    let busy = number(field(&mut reasons)?)?;
                    let cap = number(field(&mut reasons)?)?;
                    let unreadable = number(field(&mut reasons)?)?;
                    let missing = reasons.next().map(number).transpose()?.unwrap_or(0);
                    let drops = [busy, cap, unreadable, missing].into_iter().try_fold(0u64, u64::checked_add);
                    if reasons.next().is_some() || recorded.checked_add(dropped) != Some(draws)
                        || drops != Some(dropped)
                        || result.counts.insert(family, Counts { draws, recorded, dropped, busy, cap, unreadable, missing }).is_some()
                    {
                        return Err("invalid or duplicate family counts".into());
                    }
                }
                Some(kind @ ("caps" | "probes")) => {
                    let row = if kind == "caps" { &mut result.caps } else { &mut result.probes };
                    if row.replace(line.into()).is_some() {
                        return Err(format!("duplicate {kind} line"));
                    }
                    continue;
                }
                None => continue,
                Some(_) => return Err("unknown manifest line".into()),
            }
            if columns.next().is_some() {
                return Err("extra manifest fields".into());
            }
        }
        Ok(result)
    }

    pub(super) fn read(input: &Path) -> Result<Self, String> {
        Self::read_file(&child(input, "manifest.txt")?)
    }

    pub(super) fn read_misses(input: &Path) -> Result<Self, String> {
        let path = child(input, "misses.txt")?;
        match fs::symlink_metadata(&path) {
            Ok(_) => Self::read_file(&path),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e.to_string()),
        }
    }

    fn read_file(path: &Path) -> Result<Self, String> {
        let bytes = read_limited(path, 16 * 1024 * 1024).map_err(|e| e.to_string())?;
        Self::parse(std::str::from_utf8(&bytes).map_err(|_| "invalid manifest text")?)
    }

    pub(super) fn complete(&self, family: Family) -> Result<&[PairRow], String> {
        let counts = self.counts.get(&family).ok_or("family has no counts")?;
        let pairs = self.pairs.get(&family).ok_or("family has no pairs")?;
        let total = pairs.iter().try_fold(0u64, |sum, row| sum.checked_add(row.draws));
        if counts.recorded == 0 || counts.recorded != counts.draws || counts.dropped != 0 || total != Some(counts.recorded) {
            return Err(format!("family {family} needs recorded == draws > 0, dropped=0 and matching pair counts"));
        }
        Ok(pairs)
    }

    pub(super) fn write(&self, input: &Path, misses_only: bool) -> Result<(), String> {
        use fmt::Write as _;
        let mut text = String::new();
        for (family, pairs) in &self.pairs {
            for row in pairs {
                let ps = row.ps.map_or_else(|| "-".into(), |id| format!("{id:016x}"));
                writeln!(text, "pair {family} {:016x} vs={:016x} ps={ps} draws={} store_ids={}",
                    row.id, row.vs, row.draws, native::encode(&row.store_ids)).unwrap();
            }
        }
        for (family, row) in &self.counts {
            writeln!(text, "counts family={family} draws={} recorded={} dropped={} reasons={},{},{},{}",
                row.draws, row.recorded, row.dropped, row.busy, row.cap, row.unreadable, row.missing).unwrap();
        }
        for line in [&self.caps, &self.probes].into_iter().flatten() {
            writeln!(text, "{line}").unwrap();
        }
        let file = if misses_only { "misses.txt" } else { "manifest.txt" };
        atomic_write(&child(input, file)?, text.as_bytes()).map_err(|e| e.to_string())
    }
}

fn field<'a>(columns: &mut impl Iterator<Item = &'a str>) -> Result<&'a str, String> {
    columns.next().ok_or_else(|| "missing manifest field".into())
}

fn prefixed<'a>(columns: &mut impl Iterator<Item = &'a str>, prefix: &str) -> Result<&'a str, String> {
    field(columns)?.strip_prefix(prefix).ok_or_else(|| format!("expected {prefix}"))
}

fn number(text: &str) -> Result<u64, String> {
    text.parse().map_err(|_| "invalid manifest count".into())
}

fn parse_id(text: &str) -> Result<u64, String> {
    if text.len() != 16 {
        return Err("expected a 16-digit hex ID".into());
    }
    u64::from_str_radix(text, 16).map_err(|_| "invalid hex ID".into())
}

struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn checked(bytes: &'a [u8], magic: &[u8; 8]) -> Result<Self, String> {
        if bytes.len() < 16 || !bytes.starts_with(magic) {
            return Err("wrong file magic".into());
        }
        let (body, suffix) = bytes.split_at(bytes.len() - 8);
        if checksum(body) != u64::from_le_bytes(suffix.try_into().unwrap()) {
            return Err("bad checksum".into());
        }
        Ok(Self(&body[8..]))
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        if len > self.0.len() {
            return Err("truncated file".into());
        }
        let (front, rest) = self.0.split_at(len);
        self.0 = rest;
        Ok(front)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn boolean(&mut self) -> Result<bool, String> {
        match self.take(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("invalid boolean".into()),
        }
    }

    fn len(&mut self, max: usize) -> Result<usize, String> {
        let len = self.u32()? as usize;
        if len > max {
            return Err("field length is out of bounds".into());
        }
        Ok(len)
    }

    fn bytes(&mut self, max: usize) -> Result<&'a [u8], String> {
        let len = self.len(max)?;
        self.take(len)
    }

    fn end(self) -> Result<(), String> {
        if !self.0.is_empty() {
            return Err("trailing bytes".into());
        }
        Ok(())
    }
}

fn put_u32(out: &mut Vec<u8>, word: u32) {
    out.extend_from_slice(&word.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, word: u64) {
    out.extend_from_slice(&word.to_le_bytes());
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_u32(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
}

fn seal(out: &mut Vec<u8>) {
    let hash = checksum(out);
    put_u64(out, hash);
}

pub(super) fn read_limited(path: &Path, max: usize) -> io::Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    // `Take` gives `read_to_end` no size hint, so an unsized buffer grows by doubling (copies, and up to twice the file held).
    // Size it from the file's length, capped at the limit: a file that grows or lies still reads to the cap and fails as before.
    let mut out = Vec::new();
    if let Ok(meta) = file.metadata() {
        let _ = out.try_reserve_exact((meta.len().min(max as u64) as usize).saturating_add(1));
    }
    read_limited_file(file, max, out)
}

/// The caller checks the store directory. Check its final component on the same handle read.
fn read_store_leaf(dir: &Path, leaf: &str, max: usize) -> io::Result<Vec<u8>> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::path::Component;
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;

    let mut parts = Path::new(leaf).components();
    let (Some(Component::Normal(name)), None) = (parts.next(), parts.next()) else {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid A7 child path"));
    };
    let path = dir.join(name);
    let file = fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(&path)?;
    let meta = file.metadata()?;
    if reparse(&meta) || !meta.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("invalid A7 store file: {}", path.display())));
    }
    if meta.len() > max as u64 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "file too large"));
    }
    // Take retains the hard cap and still reads to EOF if the length changes.
    let mut out = Vec::new();
    out.try_reserve_exact(meta.len() as usize + 1).map_err(io::Error::other)?;
    read_limited_file(file, max, out)
}

fn read_limited_file(file: fs::File, max: usize, mut out: Vec<u8>) -> io::Result<Vec<u8>> {
    file.take(max as u64 + 1).read_to_end(&mut out)?;
    if out.len() > max {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "file too large"));
    }
    Ok(out)
}

pub(super) fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("a7-tmp-{}-{seq}", std::process::id()));
    let mut file = fs::OpenOptions::new().create_new(true).write(true).open(&tmp)?;
    let written = file.write_all(bytes);
    drop(file);
    let result = written.and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

pub(super) fn reparse(metadata: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    metadata.file_attributes() & 0x400 != 0
}

fn path_parts(path: &Path) -> Vec<String> {
    path.components().map(|part| part.as_os_str().to_string_lossy().to_lowercase()).collect()
}

pub(super) fn independent_path(candidate: &Path, existing: &Path) -> Result<PathBuf, String> {
    let candidate = resolved(candidate)?;
    let existing = resolved(existing)?;
    let new_parts = path_parts(&candidate);
    let old_parts = path_parts(&existing);
    if new_parts.starts_with(&old_parts) || old_parts.starts_with(&new_parts) {
        return Err("A7 path overlaps a protected path".into());
    }
    Ok(candidate)
}

fn resolved(path: &Path) -> Result<PathBuf, String> {
    let absolute = std::path::absolute(path).map_err(|e| e.to_string())?;
    let mut parent = absolute.as_path();
    let mut tail = Vec::new();
    loop {
        match fs::canonicalize(parent) {
            Ok(mut existing) => {
                for name in tail.into_iter().rev() {
                    existing.push(name);
                }
                return Ok(existing);
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                tail.push(parent.file_name().ok_or_else(|| err.to_string())?);
                parent = parent.parent().ok_or_else(|| err.to_string())?;
            }
            Err(err) => return Err(err.to_string()),
        }
    }
}

pub(super) fn child(base: &Path, relative: impl AsRef<Path>) -> Result<PathBuf, String> {
    let mut path = base.to_owned();
    for part in relative.as_ref().components() {
        let std::path::Component::Normal(name) = part else {
            return Err("invalid A7 child path".into());
        };
        path.push(name);
        match fs::symlink_metadata(&path) {
            Ok(meta) if reparse(&meta) => return Err(format!("A7 path is a reparse point: {}", path.display())),
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.to_string()),
        }
    }
    Ok(path)
}
