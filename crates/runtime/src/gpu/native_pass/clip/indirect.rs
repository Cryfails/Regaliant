//! The checked read of one LOAD_CONTEXT_REG_INDEX (0x9F) block: a header
//! `[hdr(0x9F, 3), table lo, table hi, count]` and the `count` `{offset, value}`
//! pairs it points at. Reads go through `copy_checked_walk` at one `MAP_GEN`, so
//! they take no lock. A block is hashed when read and can be re-read later.

use std::ops::Range;
use std::sync::atomic::Ordering::Acquire;

use crate::hle::libs::{agc::pm4_hdr, agc_cmd::op};
use crate::mem::{GuestCopyError, MAP_GEN, copy_checked_walk};

/// PA_CL_CLIP_CNTL, as a context register offset.
pub(in crate::gpu::native_pass) const CLIP_REGISTER: u16 = 0x204;
const MAX_PAIRS: u32 = 4096;
const HEADER_BYTES: usize = 16;
const CHUNK_PAIRS: usize = 256;
const RETRIES: usize = 3;

/// The `BlockRefusal::code` of a refused register, the one code whose refusal carries a register.
pub(in crate::gpu::native_pass) const REGISTER_CODE: u8 = 8;
/// The `BlockRefusal::code` of a pair whose offset word has bits above the register index.
const OFFSET_CODE: u8 = 9;

/// The `BlockRefusal::name` of a `code`.
pub(in crate::gpu::native_pass) fn code_name(code: u8) -> &'static str {
    const NAMES: [&str; 9] = ["unreadable", "header", "predicated", "count", "table_in_span", "mapping", "changed", "register", "offset"];
    usize::from(code).checked_sub(1).and_then(|index| NAMES.get(index)).copied().unwrap_or("unknown")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum BlockRefusal {
    Unreadable, Header, Predicated, Count, TableInSpan, Mapping, Changed, Register(u16), Offset,
}

impl BlockRefusal {
    pub(in crate::gpu::native_pass) fn name(self) -> &'static str {
        match self {
            Self::Unreadable => "unreadable",
            Self::Header => "header",
            Self::Predicated => "predicated",
            Self::Count => "count",
            Self::TableInSpan => "table_in_span",
            Self::Mapping => "mapping",
            Self::Changed => "changed",
            Self::Register(_) => "register",
            Self::Offset => "offset",
        }
    }

    pub(in crate::gpu::native_pass) fn code(self) -> u8 {
        match self {
            Self::Unreadable => 1,
            Self::Header => 2,
            Self::Predicated => 3,
            Self::Count => 4,
            Self::TableInSpan => 5,
            Self::Mapping => 6,
            Self::Changed => 7,
            Self::Register(_) => REGISTER_CODE,
            Self::Offset => OFFSET_CODE,
        }
    }

    /// The register of a `Register` refusal.
    pub(in crate::gpu::native_pass) fn register(self) -> Option<u16> {
        match self {
            Self::Register(register) => Some(register),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct PairBlock {
    pub packet: u64,
    pub table: u64,
    pub count: u32,
    hash: u64,
    map_gen: u64,
}

fn read_error(error: GuestCopyError) -> BlockRefusal {
    if error == GuestCopyError::Generation { BlockRefusal::Mapping } else { BlockRefusal::Unreadable }
}

fn fnv(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

fn header_bytes(words: [u32; 4]) -> [u8; HEADER_BYTES] {
    let mut bytes = [0; HEADER_BYTES];
    for (out, word) in bytes.chunks_exact_mut(4).zip(words) { out.copy_from_slice(&word.to_le_bytes()); }
    bytes
}

/// Reads the table at `table` in chunks at `map_gen`, hashing it after `hash`.
/// `sink` sees each pair and can stop the read by returning an error.
fn walk_pairs(
    table: u64, count: u32, map_gen: u64, mut hash: u64,
    mut sink: impl FnMut(u16, u32) -> Result<(), BlockRefusal>,
) -> Result<u64, BlockRefusal> {
    let mut staging = [0u8; CHUNK_PAIRS * 8];
    let mut done = 0u32;
    while done < count {
        let n = ((count - done) as usize).min(CHUNK_PAIRS);
        let bytes = &mut staging[..n * 8];
        copy_checked_walk(table + u64::from(done) * 8, bytes, map_gen).map_err(read_error)?;
        hash = fnv(hash, bytes);
        for pair in bytes.chunks_exact(8) {
            let offset = u32::from_le_bytes(pair[..4].try_into().unwrap());
            let value = u32::from_le_bytes(pair[4..].try_into().unwrap());
            // The 16-bit mask the old core applies to a pair's offset word (cp.rs) is not given by the public PM4
            // definition of IT_LOAD_CONTEXT_REG_INDEX, so it is not trusted here: a word with a bit set above the
            // 16-bit register offset is refused rather than masked to a register it may not name.
            if offset >> 16 != 0 { return Err(BlockRefusal::Offset); }
            sink(offset as u16, value)?;
        }
        done += n as u32;
    }
    Ok(hash)
}

/// The refusals that depend on the four words only.
fn check_header(words: [u32; 4], span: &Range<u64>, window: Option<&Range<u64>>) -> Result<(u64, u32), BlockRefusal> {
    let header = pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false);
    if words[0] == header | 1 { return Err(BlockRefusal::Predicated); }
    if words[0] != header { return Err(BlockRefusal::Header); }
    let count = words[3];
    if count > MAX_PAIRS { return Err(BlockRefusal::Count); }
    let table = u64::from(words[1]) | u64::from(words[2]) << 32;
    let bytes = u64::from(count) * 8;
    let Some(end) = table.checked_add(bytes) else { return Err(BlockRefusal::Unreadable); };
    if count != 0 && table < span.end && span.start < end { return Err(BlockRefusal::TableInSpan); }
    if let Some(window) = window && count != 0 && (table < window.start || end > window.end) {
        return Err(BlockRefusal::Unreadable);
    }
    Ok((table, count))
}

fn read_with(
    packet: u64, words: [u32; 4], span: &Range<u64>, window: Option<&Range<u64>>,
    sink: &mut impl FnMut(u16, u32) -> Result<(), BlockRefusal>,
) -> Result<PairBlock, BlockRefusal> {
    let (table, count) = check_header(words, span, window)?;
    let map_gen = MAP_GEN.load(Acquire);
    let hash = walk_pairs(table, count, map_gen, fnv(FNV_BASIS, &header_bytes(words)), &mut *sink)?;
    Ok(PairBlock { packet, table, count, hash, map_gen })
}

/// Reads one block. `words` are the packet's four words as the caller read
/// them; `span` is the range the table must stay out of. The table must also
/// lie inside `window` when one is given (the DCB data window).
pub(in crate::gpu::native_pass) fn read_block_in(
    packet: u64, words: [u32; 4], span: Range<u64>, window: Option<Range<u64>>, out: &mut Vec<(u16, u32)>,
) -> Result<PairBlock, BlockRefusal> {
    let start = out.len();
    for attempt in 0..RETRIES {
        out.truncate(start);
        match read_with(packet, words, &span, window.as_ref(), &mut |offset, value| { out.push((offset, value)); Ok(()) }) {
            Err(BlockRefusal::Mapping) if attempt + 1 != RETRIES => continue,
            result => return result,
        }
    }
    unreachable!("the last attempt returns")
}

pub(in crate::gpu::native_pass) fn read_block(
    packet: u64, words: [u32; 4], span: Range<u64>, out: &mut Vec<(u16, u32)>,
) -> Result<PairBlock, BlockRefusal> {
    read_block_in(packet, words, span, None, out)
}

/// Reads one block and refuses any register but the clip register and the
/// registers in `compared`.
pub(in crate::gpu::native_pass) fn census_block(
    packet: u64, words: [u32; 4], span: Range<u64>, compared: &[u16],
) -> Result<PairBlock, BlockRefusal> {
    for attempt in 0..RETRIES {
        let mut sink = |offset: u16, _value: u32| {
            if offset == CLIP_REGISTER || compared.contains(&offset) { Ok(()) } else { Err(BlockRefusal::Register(offset)) }
        };
        match read_with(packet, words, &span, None, &mut sink) {
            Err(BlockRefusal::Mapping) if attempt + 1 != RETRIES => continue,
            result => return result,
        }
    }
    unreachable!("the last attempt returns")
}

/// Re-reads the header and the table. Anything but the same bytes refuses.
pub(in crate::gpu::native_pass) fn recheck(block: &PairBlock) -> Result<(), BlockRefusal> {
    for attempt in 0..RETRIES {
        let map_gen = MAP_GEN.load(Acquire);
        let mut header = [0u8; HEADER_BYTES];
        let result = copy_checked_walk(block.packet, &mut header, map_gen).map_err(read_error).and_then(|()| {
            walk_pairs(block.table, block.count, map_gen, fnv(FNV_BASIS, &header), |_, _| Ok(()))
        });
        match result {
            Err(BlockRefusal::Mapping) if attempt + 1 != RETRIES => continue,
            Ok(hash) if hash == block.hash => return Ok(()),
            Ok(_) => return Err(BlockRefusal::Changed),
            Err(error) => return Err(error),
        }
    }
    unreachable!("the last attempt returns")
}

impl PairBlock {
    /// The mapping generation the block was read at.
    pub(in crate::gpu::native_pass) fn read_at(&self) -> u64 { self.map_gen }
}
