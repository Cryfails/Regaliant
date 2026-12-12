//! fixlive5: the DCC keys of a texture the game's own memory holds (live engine only), and the engine's record of what GPU work wrote.
//!
//! A texture whose T# says `Compression Enable` (RDNA2 ISA Table 45, word 6 bit 21) is read by the PS5 through its metadata: every block's key
//! says whether the block's data bytes are texels, or the block is fast cleared and the data is not read. The saved-frame runs know the memory
//! of the frame start; the live game has no save, and a first read of such a texture with no fill of its metadata proven in this engine was a
//! hole (`texture_dcc`) whose reads were then refused (`image_contents_unproven`). The keys of a texture the game initialised from the CPU
//! (or the memory the game never wrote: zeros) are in the game's own memory, and a read of them when the image is made is what an upload is
//! (the texels are read from the game's memory once; nothing is read per draw).
//!
//! What the keys mean (the sources the tree already cites for fills: Mesa 23.0.0 `si_pipe.h` `DCC_CODE`, `si_clear.c`
//! `vi_get_fast_clear_parameters`, PAL `gfx9MaskRam.h` `Gfx9DccClearColor`; `metaclear.rs`):
//! * every key 0xFF (`DCC_UNCOMPRESSED`): every block is uncompressed; DCC is lossless and keeps the data where it is
//!   (Mesa `ac_set_mutable_tex_desc_fields`: `va + surf_offset`, the metadata at `meta_offset`), so the data bytes are the texels in the T#'s own
//!   layout: the texture is made plain from them (the `texture_dcc_plain` rule);
//! * every key one clear code 0x00, 0x40, 0x80, 0xC0: the image is the code's colour in the T#'s format (the `texture_dcc_clear` rule, the same
//!   helper, `planes::dcc_code_value`); 0x20 (the colour is in the writer's clear registers) and 0x10 (comp to single) stay the named refusals
//!   `metaclear::dcc_clear_view` and `metaclear::dcc_code` give them;
//! * keys that differ, or a byte that is no code and not 0xFF (a compressed block): the encoding is in no public source (Mesa, addrlib and PAL give
//!   the metadata place, size and clear codes, and decompress with a hardware pass), so the contents stay a named refusal, printed once.
//!
//! No CPU read of GPU-written memory: the engine keeps the game's memory as the game's CPU wrote it, never the bytes a GPU command wrote (they are
//! on the device), and keeps images plain (it never writes keys). So the keys are read only when no GPU command wrote, or would have written
//! (a refused or skipped one), any byte of the metadata since boot, and no command of unknown extent ever ran (`MetaWrites`). The arena's own
//! read still refuses a word a pending GPU write covers.
//!
//! Cost: per DCC texture made with no other proof (once, never per draw): one range query, one read of the metadata extent (64x64 RGBA8: one block;
//! 3840x2160 RGBA16F: 0x48000 bytes), one byte scan, then the existing clear or upload. The record: live only, one `RangeSet` insert (merged runs) per
//! GPU write the hooks name (about one per buffer-writing command); a replay run pays one bool test. Printed lines: refusals only, 64 a session at most.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::images::refill::metastate::MetaState;

/// The reasons this rule leaves a texture's start hole, in the line `NFRAME LIVE dcc keys`.
pub(in crate::gpu::native_frame::images) mod why {
    /// A GPU command wrote (or was booked to write) a byte of the metadata since boot.
    pub const DEVICE_WRITTEN: &str = "texture_dcc_meta_device_written";
    /// A command of unknown extent ran since boot: any byte may have been written.
    pub const WRITER_UNKNOWN: &str = "texture_dcc_meta_writer_unknown";
    /// Blocks in different states (codes and uncompressed keys together): the per-block compose is not built.
    pub const KEYS_MIXED: &str = "texture_dcc_keys_mixed";
    /// A key that is no clear code and not uncompressed: a compressed block, whose encoding no public source gives.
    pub const BLOCK_ENCODED: &str = "texture_dcc_block_encoded";
}

/// The most lines this rule prints in a session.
pub(in crate::gpu::native_frame::images) const LINE_CAP: u32 = 64;

/// Guest ranges GPU commands wrote since boot (live only, never reset by a frame), and whether a write of unknown extent ran.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct MetaWrites {
    touched: RangeSet,
    unknown: u32,
    first_unknown_frame: Option<u64>,
    /// The (texture base, reason) pairs a line was printed for.
    pub(in crate::gpu::native_frame::images) said: BTreeSet<(u64, &'static str)>,
    lines: u32,
}

impl MetaWrites {
    /// Whether nothing is recorded (what a replay run must keep).
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.touched.len() == 0 && self.unknown == 0 && self.said.is_empty() && self.lines == 0
    }
}

/// What the keys say.
pub(in crate::gpu::native_frame::images) enum KeysMade {
    /// Every key uncompressed: the data bytes are the texels.
    Plain,
    /// Every key one clear code: the image is this value (in the image's own channel order).
    Clear(vk::ClearColorValue),
    /// No proof; the hole stays (the reason was printed).
    Hole,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The frame starts (`begin_frame`): the proven metadata fills a target has not bound yet. A clear still pending at a frame's end carries over to
    /// the next frame (`RefillState::meta`), as a live game's fill of an earlier frame is the metadata the PS5 holds when a later frame reads it
    /// (Vulkan has no notion of a frame for memory's contents). Every void stays: a write over the bytes (`void_memory`), a write of unknown
    /// extent, a shader store through a DCC T#, a refused or skipped target or texture write, a bind that takes it. A saved-frame run starts each
    /// frame from its save, which already holds the fill's bytes, so it drops them (as before: its frame start is the save's). Named limit: a CPU
    /// store over carried metadata between frames is not seen (the live host keeps no watch); AMD's drivers write DCC metadata only on the GPU (Mesa
    /// radv initialises DCC with a GPU fill, radeonsi with a clear dispatch), so a game's CPU does not write keys after a GPU fill (owner G391, best
    /// evidence). Cost: one bool test per frame; a carried fill costs what a fill costs (a pass over the fills held when a write voids).
    pub(in crate::gpu::native_frame::images) fn frame_start_meta(&mut self) {
        if !self.retirement.live_retire {
            self.refills.meta = metaclear::Pending::default();
        }
    }

    /// A GPU command wrote, or was booked to write (refused or skipped), the guest range `[lo, hi)`. Live engine only: a replay run keeps nothing.
    pub(in crate::gpu::native_frame::images) fn meta_writes_note(&mut self, lo: u64, hi: u64) {
        if self.retirement.live_retire {
            self.refills.meta_writes.touched.add(lo, hi);
        }
    }

    /// A GPU command of unknown extent ran (it may have written anywhere). Live engine only.
    pub(in crate::gpu::native_frame::images) fn meta_writes_unknown(&mut self) {
        if self.retirement.live_retire {
            let frame = self.contents.frame_no;
            let w = &mut self.refills.meta_writes;
            w.unknown = w.unknown.saturating_add(1);
            w.first_unknown_frame.get_or_insert(frame);
        }
    }

    /// One line per (texture, reason), 64 a session, then one line naming the cap (nothing is dropped silently).
    fn keys_line(&mut self, s: &TextureSpec, meta: Option<(u64, u64)>, reason: &'static str, detail: String) {
        let w = &mut self.refills.meta_writes;
        if !w.said.insert((s.t.base, reason)) {
            return;
        }
        if w.lines >= LINE_CAP {
            if w.lines == LINE_CAP {
                w.lines += 1;
                crate::info!("NFRAME LIVE dcc keys: {LINE_CAP} lines printed, later ones are not (cap)");
            }
            return;
        }
        w.lines += 1;
        let at = meta.map_or(String::new(), |(lo, size)| format!(" meta {lo:#x}+{size:#x}"));
        crate::info!("NFRAME LIVE dcc keys {:#x} {:?} {}x{} lv{} sw {}{at}: {reason}{detail}", s.t.base, s.format, s.t.width, s.t.height, s.levels, s.t.sw_mode);
    }

    /// The contents of the DCC texture `s` (a T# with `Compression Enable` that no fill of this engine proved) from the keys the game's memory holds
    /// (module text). The caller asks only for a live engine, a texture with no image held, and a T# whose metadata nothing proved; the answer is
    /// `Plain` or `Clear` (and the caller makes the image that way, then calls `texture_dcc_keys_made`), or `Hole` (the start hole stays).
    pub(in crate::gpu::native_frame::images) fn texture_dcc_from_keys(&mut self, arena: &dyn Arena, s: &TextureSpec) -> KeysMade {
        if !self.retirement.live_retire {
            return KeysMade::Hole;
        }
        let (lo, size) = match texture_dcc_meta(s) {
            Ok(m) => m,
            Err(extent) => {
                self.keys_line(s, None, extent, String::new());
                return KeysMade::Hole;
            }
        };
        let hi = lo.saturating_add(size);
        let meta = Some((lo, size));
        if self.refills.meta_writes.unknown > 0 {
            let frame = self.refills.meta_writes.first_unknown_frame.unwrap_or(0);
            self.keys_line(s, meta, why::WRITER_UNKNOWN, format!(" (first at frame {frame})"));
            return KeysMade::Hole;
        }
        if self.refills.meta_writes.touched.overlaps(lo, hi) {
            self.keys_line(s, meta, why::DEVICE_WRITTEN, String::new());
            return KeysMade::Hole;
        }
        let Ok(len) = usize::try_from(size) else { return KeysMade::Hole };
        let mut keys = vec![0u8; len];
        if let Err(read) = arena.read(GuestRange { base: lo, len: size }, &mut keys) {
            self.keys_line(s, meta, read, String::new());
            return KeysMade::Hole;
        }
        let Some(&first) = keys.first() else { return KeysMade::Hole };
        let made = if keys.iter().all(|&b| b == first) {
            match metaclear::dcc_code(u32::from_ne_bytes([first; 4])) {
                Err(refusal) if refusal == metaclear::name::DCC_UNCOMPRESSED => return KeysMade::Plain,
                Err(refusal) => Err((refusal, if refusal == metaclear::name::DCC_CODE_UNKNOWN { format!(" (key {first:#04x})") } else { String::new() })),
                Ok(code) => planes::dcc_code_value(s, code).map_err(|refusal| (refusal, String::new())),
            }
        } else if let Some(at) = keys.iter().position(|&b| b != 0xFF && !matches!(b, 0x00 | 0x40 | 0x80 | 0xC0 | 0x20 | 0x10)) {
            Err((why::BLOCK_ENCODED, format!(" (key {:#04x} at +{at:#x})", keys[at])))
        } else {
            let mut seen = [false; 256];
            keys.iter().for_each(|&b| seen[b as usize] = true);
            Err((why::KEYS_MIXED, format!(" ({} distinct keys)", seen.iter().filter(|&&x| x).count())))
        };
        match made {
            Ok(value) => KeysMade::Clear(value),
            Err((refusal, detail)) => {
                self.keys_line(s, meta, refusal, detail);
                KeysMade::Hole
            }
        }
    }

    /// The image of the texture `s` was made from its keys (`texture_dcc_from_keys`): the engine now knows its metadata state, so a buffer write over
    /// its data is judged by it (`metastate.rs`, ALIAS-12): uncompressed keys make the bytes plain texels, a fast clear owes nothing to a write.
    pub(in crate::gpu::native_frame::images) fn texture_dcc_keys_made(&mut self, s: &TextureSpec, made: &KeysMade) {
        let state = match made {
            KeysMade::Plain => MetaState::Plain,
            KeysMade::Clear(_) => MetaState::Cleared,
            KeysMade::Hole => return,
        };
        let Ok((lo, size)) = texture_dcc_meta(s) else { return };
        self.note_compression(s.t.base, true);
        self.meta_set_state(s.t.base, lo, lo.saturating_add(size), state);
    }
}
