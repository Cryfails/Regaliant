//! Replay discovery of AGC compute objects stored separately from their code.

use super::{FileHost, GuestRange, HeaderBytes, registered_size};
use crate::hle::libs::agc::shader::{CODE, MAGIC, NUM_SH, SH_REGS, SHADER_SIZE, TYPE, VERSION, program_register};
use std::collections::HashMap;

const UNREAD: &str = "probe_detached_compute_header_bytes_unproved";
const NOT_INDEXED: &str = "probe_detached_compute_header_not_indexed";
const PAIR: &str = "probe_detached_compute_program_pair_unproved";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_frame) struct HeldCompute {
    pub header: u64,
    pub base: u64,
    pub size: usize,
}

#[derive(Default)]
pub(in crate::gpu::native_frame) struct HeldComputeHeaders {
    by_program: HashMap<u64, Vec<HeldCompute>>,
    incomplete: bool,
}

fn inspect(header: u64, view: &impl HeaderBytes) -> Result<Option<(u64, HeldCompute)>, &'static str> {
    let word = |offset| view.rd32(header + offset).ok_or(UNREAD);
    if word(0)? != MAGIC || word(4)? != VERSION || view.rd8(header + TYPE).ok_or(UNREAD)? != 0 {
        return Ok(None);
    }
    // sceAgcCreateShader writes CODE before rebasing the adjacent COMPUTE_PGM
    // pair. Its registration size is CODE + SHADER_SIZE minus the entry.
    // No relationship between the object's location and CODE is required.
    let base = view.rd64(header + CODE).filter(|&base| base != 0).ok_or(UNREAD)?;
    let end = base.checked_add(u64::from(word(SHADER_SIZE)?)).ok_or("probe_detached_compute_extent_overflow")?;
    let regs = view.rd64(header + SH_REGS).filter(|&regs| regs != 0).ok_or(UNREAD)?;
    let count = u64::from(view.rd8(header + NUM_SH).ok_or(UNREAD)?);
    if regs.checked_add(8 * count).is_none() {
        return Err("probe_detached_compute_register_extent_overflow");
    }
    let pgm_lo = program_register(0).expect("AGC compute program register");
    for n in 0..count.saturating_sub(1) {
        let reg = regs + 8 * n;
        if view.rd32(reg).ok_or(UNREAD)? != pgm_lo || view.rd32(reg + 8).ok_or(UNREAD)? != pgm_lo + 1 {
            continue;
        }
        let lo = u64::from(view.rd32(reg + 4).ok_or(UNREAD)?);
        let hi = u64::from(view.rd32(reg + 12).ok_or(UNREAD)? & 0xff);
        let entry = lo << 8 | hi << 40;
        if entry < base {
            return Err("probe_detached_compute_entry_before_base");
        }
        let size = registered_size(end.saturating_sub(entry))?;
        return Ok(Some((entry, HeldCompute { header, base, size })));
    }
    Err(PAIR)
}

impl HeldComputeHeaders {
    /// One streaming scan of captured blocks per diagnostic frame where an
    /// unregistered compute address is encountered. Only candidate metadata
    /// survives; neither block contents nor native registry entries are kept.
    pub(in crate::gpu::native_frame) fn scan(host: &FileHost) -> Result<Self, &'static str> {
        let save = host.save();
        let blocks = save.frame_blocks(host.frame()).map_err(|_| "probe_detached_compute_block_index_unavailable")?;
        let mut index = Self::default();
        let read = |addr, out: &mut [u8]| host.what_if_metadata(addr, out);
        for (&base, &hash) in blocks.iter() {
            let Ok(bytes) = save.inflate_block(hash) else {
                index.incomplete = true;
                continue;
            };
            // The game's AGC object layout stores aligned u32 magic and
            // version words (the executable's ebootset object walk uses
            // the same alignment). Recheck candidates with the held reader.
            for (word, bytes) in bytes.chunks_exact(4).enumerate() {
                if bytes == MAGIC.to_le_bytes() {
                    index.add(base + 4 * word as u64, &read);
                }
            }
        }
        Ok(index)
    }

    fn add(&mut self, header: u64, view: &impl HeaderBytes) {
        match inspect(header, view) {
            Ok(Some((entry, candidate))) => self.by_program.entry(entry).or_default().push(candidate),
            Ok(None) => {}
            Err(_) => self.incomplete = true,
        }
    }

    pub(in crate::gpu::native_frame) fn resolve(
        &self, entry: u64, read: impl Fn(u64, &mut [u8]) -> Option<()>,
    ) -> Result<HeldCompute, &'static str> {
        let mut resolved = None;
        for candidate in self.by_program.get(&entry).into_iter().flatten() {
            let Some((current, found)) = inspect(candidate.header, &read)? else {
                return Err("probe_detached_compute_header_changed");
            };
            if current != entry || found != *candidate {
                return Err("probe_detached_compute_header_changed");
            }
            if resolved.replace(found).is_some() {
                return Err("probe_detached_compute_header_ambiguous");
            }
        }
        resolved.ok_or(if self.incomplete { UNREAD } else { NOT_INDEXED })
    }
}

/// Read command-time CPU bytes only. GPU-produced or unrun writes are
/// present but unresolved here; they must not be called absent.
pub(super) fn read_versioned(cx: &super::Ctx<'_>, at: super::At, addr: u64, bytes: &mut [u8]) -> Option<()> {
    let range = GuestRange { base: addr, len: bytes.len() as u64 };
    let arena = cx.io.arena;
    if arena.gpu_written(range) || arena.gpu_image_dirty(range) || cx.images.guest_sync_owed(arena, range)
        || cx.unrun.book().is_some_and(|book| book.covers(range))
    {
        return None;
    }
    let mut remaining = bytes;
    let mut addr = addr;
    while !remaining.is_empty() {
        let aligned = addr & !3;
        let offset = (addr - aligned) as usize;
        let count = remaining.len().min(4 - offset);
        let word = GuestRange { base: aligned, len: 4 };
        if let Some(version) = arena.save_hole(word).and_then(|why| {
            let sub = arena.submission(at.queue, at.submit);
            super::super::super::guest::rewrote_version(arena, sub, word, why)
        }) {
            remaining[..count].copy_from_slice(&version.to_le_bytes()[offset..offset + count]);
        } else {
            arena.read_for_what_if(GuestRange { base: addr, len: count as u64 }, &mut remaining[..count]).ok()?;
        }
        addr = addr.checked_add(count as u64)?;
        remaining = &mut remaining[count..];
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn replay_header_index_resolves_the_detached_compute_object_and_rechecks_its_pair() {
        let header = 0x800;
        let base = 0xab00_0000_4000u64;
        let entry = base + 0x200;
        let regs = 0x900u64;
        let mut bytes = [0; 0x400];
        let put = |bytes: &mut [u8], at: u64, word: &[u8]| {
            let i = (at - header) as usize;
            bytes[i..i + word.len()].copy_from_slice(word);
        };
        put(&mut bytes, header, &MAGIC.to_le_bytes());
        put(&mut bytes, header + 4, &VERSION.to_le_bytes());
        put(&mut bytes, header + CODE, &base.to_le_bytes());
        put(&mut bytes, header + SH_REGS, &regs.to_le_bytes());
        put(&mut bytes, header + SHADER_SIZE, &0x241u32.to_le_bytes());
        put(&mut bytes, header + NUM_SH, &[3]);
        put(&mut bytes, regs + 8, &program_register(0).unwrap().to_le_bytes());
        put(&mut bytes, regs + 12, &((entry >> 8) as u32).to_le_bytes());
        put(&mut bytes, regs + 16, &(program_register(0).unwrap() + 1).to_le_bytes());
        put(&mut bytes, regs + 20, &0xdead_beabu32.to_le_bytes());
        let missing = Cell::new(None);
        let read = |addr: u64, out: &mut [u8]| {
            if missing.get() == Some(addr) { return None; }
            let i = usize::try_from(addr.checked_sub(header)?).ok()?;
            out.copy_from_slice(bytes.get(i..i + out.len())?);
            Some(())
        };
        let mut index = HeldComputeHeaders::default();
        index.add(header, &read);
        assert_eq!(index.resolve(entry, read), Ok(HeldCompute { header, base, size: 0x41 }));
        assert_eq!(index.resolve(base, read), Err(NOT_INDEXED));
        missing.set(Some(regs + 20));
        assert_eq!(index.resolve(entry, read), Err(UNREAD));
        missing.set(None);
        let changed = |addr, out: &mut [u8]| {
            read(addr, out)?;
            if addr == regs + 12 { out[0] -= 1; }
            Some(())
        };
        assert_eq!(index.resolve(entry, changed), Err("probe_detached_compute_header_changed"));
        let beyond_code = |addr, out: &mut [u8]| {
            read(addr, out)?;
            if addr == regs + 20 { out[0] = 0xac; }
            Some(())
        };
        assert_eq!(index.resolve(entry, beyond_code), Err("shader_program_size_out_of_range"));
        index.add(header, &read);
        assert_eq!(index.resolve(entry, read), Err("probe_detached_compute_header_ambiguous"));
    }
}
