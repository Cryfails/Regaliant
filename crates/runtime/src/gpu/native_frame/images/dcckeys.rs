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
//!   helper, `planes::dcc_code_value`);
//! * fixlive5b, keys that differ (`dcckeymap.rs`, addrlib's `HwlComputeDccAddrFromCoord`): the key of every tile of the image is found at its place and
//!   classed. 0xFF tiles keep the data bytes, a clear code's tiles are written as the code's colour, 0x10 (comp to single) tiles take the colour of the
//!   first texel of the 256 byte block they lie in (fixlive5c, every texel size: Mesa radv `radv_meta_clear.c` stores the clear value at the first texel of
//!   every block of addrlib's `Block256_2d`, `dcckeymap::block_dims`), all in the PC way: the plain upload
//!   first, then for 0x10 a gather and doubling of copies through one scratch image, then `vkCmdClearColorImage` of a small patch image and one
//!   `vkCmdCopyImage` of every clear rectangle (`dcccompose.rs`). No per-texel CPU loop: the CPU walks tiles (8x8, 8x4 or 4x4 texels), never texels;
//! * fixlive5c, 0x20 (the colour is in the writer's `CB_COLORn_CLEAR_WORD0/1`): a T# has no clear colour field (RDNA2 ISA Table 45), so the colour
//!   is the registers' the writer set. The engine records them with the writer's format and swap when it applies a register clear to a target
//!   (`ActiveImages::register_clear_words`, by the target's base); the 0x20 tiles of a texture at that base are cleared to the colour those words make
//!   (`register_value`: the target's own `metaclear::dcc_clear`, bit for bit through Vulkan), best evidence named (the fast clear eliminate pass expands such
//!   a block with those registers, `radv_cmd_buffer.c`; no source gives a T# read of an uneliminated block any other value). A texture with no writer
//!   recorded stays `texture_dcc_register_clear_unread`; a writer of another format `texture_dcc_register_writer_format`; the target bind
//!   (`partclear.rs`) is unchanged;
//! * a byte that is no code and not 0xFF (a compressed block): `texture_dcc_block_encoded`. Checked against the local texts of Mesa (`mesa-addrlib`,
//!   `mesa-addrlib-mem`, `mesa-rsrc`, `mesa-registers`, `mesa-sid`, `mesa-shadow`, `r6c`, `r8m`) and PAL (`pal-gfx10`, `pal-gfx9-pm4`): they give the place, size,
//!   clear codes and init values of DCC, and decompress with the hardware's own pass (`radv_decompress_dcc`); no text gives the bits of a compressed block.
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
use crate::gpu::native_frame::images::refill::dcckeymap::{self, Rect};

/// The reasons this rule leaves a texture's start hole, in the line `NFRAME LIVE dcc keys`.
pub(in crate::gpu::native_frame::images) mod why {
    /// A GPU command wrote (or was booked to write) a byte of the metadata since boot.
    pub const DEVICE_WRITTEN: &str = "texture_dcc_meta_device_written";
    /// A command of unknown extent ran since boot: any byte may have been written.
    pub const WRITER_UNKNOWN: &str = "texture_dcc_meta_writer_unknown";
    /// Blocks in different states that the compose cannot take (fixlive5b composes data, clear codes and single keys; this stays for a layout whose keys cannot be
    /// addressed and are not one byte throughout).
    pub const KEYS_MIXED: &str = "texture_dcc_keys_mixed";
    /// The device does not offer the copies the compose needs for the texture's format (`TRANSFER_SRC` and `TRANSFER_DST`).
    pub const COMPOSE_UNOFFERED: &str = "texture_dcc_keys_compose_unoffered";
    /// A key that is no clear code and not uncompressed: a compressed block, whose encoding no public source gives.
    pub const BLOCK_ENCODED: &str = "texture_dcc_block_encoded";
    /// 0x20 keys whose writer's registers were recorded for another format than the texture's image (the words are packed for the writer's format).
    pub const REGISTER_WRITER_FORMAT: &str = "texture_dcc_register_writer_format";
}

/// The most lines this rule prints in a session.
pub(in crate::gpu::native_frame::images) const LINE_CAP: u32 = 64;

/// The most carried fills tracked between two flips (a fill is one entry; a game's metadata clear is a handful a frame). Over it, at the flip, every fill
/// the engine holds is dropped, as a replay frame start drops them (named in a line and `carried_dropped.1`): never a fill carried with no record.
pub(in crate::gpu::native_frame::images) const CARRIED_CAP: usize = 1 << 12;

/// Guest ranges GPU commands wrote since boot (live only, never reset by a frame), and whether a write of unknown extent ran.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct MetaWrites {
    touched: RangeSet,
    unknown: u32,
    first_unknown_frame: Option<u64>,
    /// The (texture base, reason) pairs a line was printed for.
    pub(in crate::gpu::native_frame::images) said: BTreeSet<(u64, &'static str)>,
    lines: u32,
    /// The metadata fills the engine holds (`refills.meta`) and the held-copy table's event number when each was noted (`meta_carry_note`): live only.
    /// A fill carried across frames is dropped when an event of that table (the port's own CP write, a map change, the title's stream chunk) names its
    /// range after its number (`meta_carried_flip`). Entries are (lo, hi, event number).
    pub(in crate::gpu::native_frame::images) carried: Vec<(u64, u64, u64)>,
    /// Carried fills dropped by an event, and by the cap, since boot (a status count; nothing is dropped unnamed).
    pub(in crate::gpu::native_frame::images) carried_dropped: (u64, u64),
}

impl MetaWrites {
    /// Whether nothing is recorded (what a replay run must keep).
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.touched.len() == 0 && self.unknown == 0 && self.said.is_empty() && self.lines == 0 && self.carried.is_empty() && self.carried_dropped == (0, 0)
    }
}

/// What the keys say.
pub(in crate::gpu::native_frame::images) enum KeysMade {
    /// Every key uncompressed: the data bytes are the texels.
    Plain,
    /// Every key one clear code: the image is this value (in the image's own channel order).
    Clear(vk::ClearColorValue),
    /// Keys of different kinds, each tile with its own: the plain upload, then the tiles of the clear codes and of comp to single composed over it
    /// (`dcccompose.rs`). Boxed: the common answers are small.
    Compose(Box<Compose>),
    /// No proof; the hole stays (the reason was printed).
    Hole,
}

/// The tiles the compose writes over the plain upload.
pub(in crate::gpu::native_frame::images) struct Compose {
    /// A clear colour (the code's, in the image's channel order) and the rectangles of its tiles.
    pub clears: Vec<(vk::ClearColorValue, Vec<Rect>)>,
    /// The tiles of comp to single keys, each a rectangle of one tile of `tile` texels.
    pub singles: Vec<Rect>,
    /// The first texel of the 256 byte block each of `singles` lies in (`dcckeymap::block_origin`), in the texel's own level and layer: where the colour is.
    pub origins: Vec<(u32, u32)>,
    /// The tile size in texels.
    pub tile: (u32, u32),
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The frame starts (`begin_frame`): the proven metadata fills a target has not bound yet. A clear still pending at a frame's end carries over to
    /// the next frame (`RefillState::meta`), as a live game's fill of an earlier frame is the metadata the PS5 holds when a later frame reads it
    /// (Vulkan has no notion of a frame for memory's contents). Every void stays: a write over the bytes (`void_memory`), a write of unknown
    /// extent, a shader store through a DCC T#, a refused or skipped target or texture write, a bind that takes it. A saved-frame run starts each
    /// frame from its save, which already holds the fill's bytes, so it drops them (as before: its frame start is the save's). A CPU store over carried
    /// metadata between frames (fixlive5c): the game's CPU writes are seen where the engine already sees them, as events of the held-copy table
    /// (`copyfresh.rs`: the CP executor's bulk writes, the port's reads into the guest, the memory manager's map changes, the title's stream chunks),
    /// not by a watch of pages; `meta_carry_note` stamps each fill and `meta_carried_flip` (at the flip, `fresh_flip`) drops a fill an event named after
    /// its stamp. A plain CPU store the game makes with none of those events is not seen (the same limit every held copy of the engine has,
    /// `copyfresh::UNPROVEN`); AMD's drivers write DCC metadata only on the GPU (Mesa radv initialises DCC with a GPU fill, radeonsi with a clear dispatch,
    /// `radv_cmd_buffer.c`), so that is not where a game's keys come from (owner G391, best evidence). No CPU read of GPU memory. Cost: one bool test per
    /// frame; a carried fill costs a stamp when taken (one atomic load) and one lookup per flip.
    pub(in crate::gpu::native_frame::images) fn frame_start_meta(&mut self) {
        if !self.retirement.live_retire {
            self.refills.meta = metaclear::Pending::default();
        }
    }

    /// A proven metadata fill of `[lo, hi)` was taken (live only): the held-copy table's event number now is its stamp. The table's events are the points where
    /// the game's CPU writes into guest memory are already seen without any watch (`copyfresh.rs`: the CP executor's own bulk writes, the port's reads into
    /// the guest, the memory manager's map changes, the title's stream chunks), the same record the held images are retired by (`fresh.rs`). A fill made
    /// later over the same range replaces the older entry. Cost: one atomic load and a push per fill.
    pub(in crate::gpu::native_frame::images) fn meta_carry_note(&mut self, lo: u64, hi: u64) {
        if !self.retirement.live_retire || hi <= lo {
            return;
        }
        // (The store is a holder of the table before the stamp is taken, as for a copy: `fresh_use`.)
        self.freshness.fresh.hold();
        let stamp = self.freshness.fresh.stamp();
        let carried = &mut self.refills.meta_writes.carried;
        carried.retain(|&(a, b, _)| !(lo <= a && b <= hi));
        carried.push((lo, hi, stamp));
    }

    /// The flip (`fresh_flip`, `now` the table's event number read before the judgement): a carried fill whose range an event named after its stamp is dropped
    /// (the game's CPU may have written over the metadata: its bytes are no longer what the fill says), with the state it gave the surface
    /// (`meta_reset_over`); a fill no event named is as fresh as of `now`, so its stamp becomes `now` (the table's prune waits for the oldest stamp a holder
    /// has: `flip_prune`). Entries whose fill is gone (taken by a target, voided by a write) go. Over `CARRIED_CAP` entries every fill is dropped and a line says so.
    /// Returns the number of fills dropped. Cost: one pass over the entries (tens); each is one fill lookup and, when an event came since its stamp, one range
    /// lookup in the table.
    pub(in crate::gpu::native_frame::images) fn meta_carried_flip(&mut self, now: u64) -> u64 {
        if self.refills.meta_writes.carried.is_empty() {
            return 0;
        }
        let carried = std::mem::take(&mut self.refills.meta_writes.carried);
        if carried.len() > CARRIED_CAP {
            for &(lo, hi, _) in &carried {
                self.refills.meta.subtract(lo, hi);
                self.meta_reset_over(lo, hi);
            }
            self.refills.meta_writes.carried_dropped.1 += carried.len() as u64;
            crate::info!("NFRAME LIVE dcc fills: {} carried fills are over the {CARRIED_CAP} cap, all dropped", carried.len());
            return carried.len() as u64;
        }
        let (mut kept, mut dropped) = (Vec::with_capacity(carried.len()), 0u64);
        for (lo, hi, stamp) in carried {
            if matches!(self.refills.meta.find(lo, hi), metaclear::Found::None) {
                continue;
            }
            if self.freshness.fresh.changed_since(&[(lo, hi - lo)], stamp) {
                self.refills.meta.subtract(lo, hi);
                self.meta_reset_over(lo, hi);
                dropped += 1;
            } else {
                kept.push((lo, hi, stamp.max(now)));
            }
        }
        self.refills.meta_writes.carried = kept;
        self.refills.meta_writes.carried_dropped.0 += dropped;
        dropped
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

    /// A write of unknown extent (`ImageStore::memory_write_unknown`), or, with `reach`, of commands that could have written only those spans
    /// (`memory_write_unknown_reach`: every unknown cause of the call had a bounded reach, `Unrun::unbounded` is 0). Every void is the old one; what differs
    /// is the record the keys read by: a bounded reach puts its spans in the written ranges, so only a texture whose keys lie in them loses its read;
    /// an unbounded one turns key reads off for the session (`WRITER_UNKNOWN`). Cost: the spans' inserts (a live engine), nothing for a replay.
    pub(in crate::gpu::native_frame::images) fn void_unknown_writes(&mut self, reach: Option<&RangeSet>) {
        for e in self.active.surfaces.values_mut() {
            e.stencil_absorbed = false;
        }
        self.refills.fills.clear();
        self.refills.meta = metaclear::Pending::default();
        self.meta_reset_all();
        match reach {
            Some(spans) => spans.spans().for_each(|(lo, hi)| self.meta_writes_note(lo, hi)),
            None => self.meta_writes_unknown(),
        }
        self.invalidate_unknown_depth_writes();
        self.invalidate_unknown_color_writes();
        self.drop_all_lends();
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
    /// `Plain`, `Clear` or `Compose` (and the caller makes the image that way, then calls `texture_dcc_keys_made`), or `Hole` (the start hole stays).
    /// Cost: once per texture made: one read of the metadata, one pass over its tiles (`dcckeymap::walk`), nothing per draw.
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
        // The allocation starts at the 4 KiB block the address names; the tile swizzle in bits 8 to 11 is the pipe xor of the keys' places (`dcckeymap::pipe_xor`).
        let base = dcckeymap::aligned_base(lo).min(lo);
        let hi = lo.saturating_add(size);
        let meta = Some((lo, size));
        if self.refills.meta_writes.unknown > 0 {
            let frame = self.refills.meta_writes.first_unknown_frame.unwrap_or(0);
            self.keys_line(s, meta, why::WRITER_UNKNOWN, format!(" (first at frame {frame})"));
            return KeysMade::Hole;
        }
        if self.refills.meta_writes.touched.overlaps(base, hi) {
            self.keys_line(s, meta, why::DEVICE_WRITTEN, String::new());
            return KeysMade::Hole;
        }
        let Ok(len) = usize::try_from(hi - base) else { return KeysMade::Hole };
        let mut keys = vec![0u8; len];
        if let Err(read) = arena.read(GuestRange { base, len: hi - base }, &mut keys) {
            self.keys_line(s, meta, read, String::new());
            return KeysMade::Hole;
        }
        let register = self.register_value(s);
        let made = match dcc_shape(s) {
            Some(shape) => match dcckeymap::walk(&shape, &keys, dcckeymap::pipe_xor(lo)) {
                Ok(walked) => keys_decide(s, &shape, &walked, &register),
                // The layout of this mode has no table: keys that are one byte throughout are read as before; others are the named refusal.
                Err(dcckeymap::MODE_UNADDRESSED) => match keys.first() {
                    Some(&first) if keys.iter().all(|&b| b == first) => uniform_rule(s, first, &register),
                    _ => Err((dcckeymap::MODE_UNADDRESSED, String::new())),
                },
                Err(refusal) => Err((refusal, String::new())),
            },
            // The texel layout is not proven: only keys that are one byte throughout say anything.
            None => match keys.first() {
                Some(&first) if keys.iter().all(|&b| b == first) => uniform_rule(s, first, &register),
                Some(_) => Err((dcckeymap::MODE_UNADDRESSED, String::new())),
                None => return KeysMade::Hole,
            },
        };
        match made {
            Ok(made) => made,
            Err((refusal, detail)) => {
                self.keys_line(s, meta, refusal, detail);
                KeysMade::Hole
            }
        }
    }

    /// The colour of a texture's 0x20 keys (DCC code `Register`: the colour is in the writer's `CB_COLORn_CLEAR_WORD0/1`, which the metadata does not hold), from
    /// the engine's record of the register clear it applied to the target at this base (`ActiveImages::register_clear_words`, `complete_color_clear`).
    /// Best evidence, named (owner G391, no PS5): the PS5 returns the writer's clear colour for a texel whose key says the colour is in the registers (the
    /// fast clear eliminate pass of Mesa `si_clear.c`/`radv_cmd_buffer.c` expands such a block with those registers, so the colour a read sees is theirs; no source
    /// gives a T# read of an uneliminated block any other value), the value `metaclear::dcc_clear(Register)` makes of the words with the writer's format and
    /// swap, bit for bit through Vulkan's conversion. Refusals, each named: no register clear of this base was applied here
    /// (`texture_dcc_register_clear_unread`: no writer is recorded, so there are no words), the writer's format is not the texture's image format
    /// (`texture_dcc_register_writer_format`: the words' packing is the writer's, the image is read in another), and whatever `dcc_clear` refuses for the
    /// words (`target_clear_word_unproven`, `target_clear_inexact`). Cost: one map lookup and a few shifts, once per texture made from keys.
    fn register_value(&self, s: &TextureSpec) -> Result<vk::ClearColorValue, &'static str> {
        let rec = self.active.register_clear_words.get(&s.t.base).ok_or(metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD)?;
        if rec.format != s.format {
            return Err(why::REGISTER_WRITER_FORMAT);
        }
        metaclear::dcc_clear(metaclear::DccCode::Register, rec.format, rec.comp_swap, Some(rec.words))
    }

    /// Before the image of a texture whose keys compose is made: the scratch images the compose needs (`dcccompose.rs`). A device that does not offer the copies, or a full
    /// scratch budget, is a named line and the texture stays a hole with nothing made (`Hole` is returned in place of the compose).
    pub(in crate::gpu::native_frame::images) fn texture_dcc_compose_prepare(&mut self, s: &TextureSpec, keys: KeysMade) -> (KeysMade, Option<super::dcccompose::Scratches>) {
        let KeysMade::Compose(c) = &keys else { return (keys, None) };
        match self.dcc_compose_prepare(s, c) {
            Ok(scratches) => (keys, Some(scratches)),
            Err(refusal) => {
                let meta = texture_dcc_meta(s).ok();
                self.keys_line(s, meta, refusal, String::new());
                (KeysMade::Hole, None)
            }
        }
    }

    /// After the image was made from the plain bytes: records the compose over it. A failure leaves the image a hole (the plain bytes alone are wrong where a key
    /// says clear), named by `texture_dcc`, and is the caller's refusal.
    pub(in crate::gpu::native_frame::images) fn texture_dcc_compose_apply(&mut self, io: &mut Io<'_>, base: u64, keys: &KeysMade, scratches: Option<super::dcccompose::Scratches>) -> Result<(), &'static str> {
        let (KeysMade::Compose(c), Some(scratches)) = (keys, scratches) else { return Ok(()) };
        let done = self.dcc_compose_record(io, base, c, scratches);
        if done.is_err() {
            if let Some(e) = self.active.surfaces.get_mut(&base) {
                e.pending.push(name::TEXTURE_DCC.to_string());
                e.created_holes = true;
            }
        }
        done
    }

    /// The image of the texture `s` was made from its keys (`texture_dcc_from_keys`): the engine now knows its metadata state, so a buffer write over
    /// its data is judged by it (`metastate.rs`, ALIAS-12): uncompressed keys make the bytes plain texels, a fast clear owes nothing to a write.
    pub(in crate::gpu::native_frame::images) fn texture_dcc_keys_made(&mut self, s: &TextureSpec, made: &KeysMade) {
        let state = match made {
            KeysMade::Plain => MetaState::Plain,
            KeysMade::Clear(_) => MetaState::Cleared,
            // Tiles of different states: the engine keeps no per-tile state (`metastate.rs` knows one state a surface), so a later buffer write over the data
            // stays the named refusal it was (`image_guest_bytes_compressed`); only the fact that the surface is compressed is noted.
            KeysMade::Compose(_) => {
                self.note_compression(s.t.base, true);
                return;
            }
            KeysMade::Hole => return,
        };
        let Ok((lo, size)) = texture_dcc_meta(s) else { return };
        self.note_compression(s.t.base, true);
        self.meta_set_state(s.t.base, lo, lo.saturating_add(size), state);
    }
}

/// What `dcckeymap::walk` needs of a texture: its texel layout's levels and tail, the element size, mode and pipe alignment. None: the layout is not proven.
fn dcc_shape(s: &TextureSpec) -> Option<dcckeymap::Shape> {
    let layout = s.layout.as_ref().ok()?;
    let levels = layout.mips.len() as u32;
    if levels != s.levels {
        return None;
    }
    let first_tail = if levels > 1 { layout.mips.iter().position(|m| m.tail.is_some()).map_or(levels, |i| i as u32) } else { 1 };
    Some(dcckeymap::Shape {
        width: s.t.width,
        height: s.t.height,
        layers: s.layers,
        levels,
        bytes: format_table::aspect_bytes(s.format, vk::ImageAspectFlags::COLOR)?,
        sw_mode: s.t.sw_mode,
        samples: s.samples,
        pipe_aligned: s.t.raw[6] & DCC_PIPE_ALIGNED != 0,
        first_tail,
        mips: layout.mips.iter().map(|m| (m.texel_w.max(1), m.texel_h.max(1))).collect(),
    })
}

/// Every key one byte (the rule of fixlive5): 0xFF is plain, a clear code is its colour, any other is the refusal `metaclear::dcc_code` names (key printed
/// for an unknown byte).
fn uniform_rule(s: &TextureSpec, first: u8, register: &Result<vk::ClearColorValue, &'static str>) -> Result<KeysMade, (&'static str, String)> {
    match metaclear::dcc_code(u32::from_ne_bytes([first; 4])) {
        Err(refusal) if refusal == metaclear::name::DCC_UNCOMPRESSED => Ok(KeysMade::Plain),
        Err(refusal) => Err((refusal, if refusal == metaclear::name::DCC_CODE_UNKNOWN { format!(" (key {first:#04x})") } else { String::new() })),
        Ok(metaclear::DccCode::Register) => register.map(KeysMade::Clear).map_err(|refusal| (refusal, String::new())),
        Ok(code) => planes::dcc_code_value(s, code).map(KeysMade::Clear).map_err(|refusal| (refusal, String::new())),
    }
}

/// The answer for the keys of every tile of the image (`dcckeymap::Walked`).
fn keys_decide(s: &TextureSpec, shape: &dcckeymap::Shape, w: &dcckeymap::Walked, register: &Result<vk::ClearColorValue, &'static str>) -> Result<KeysMade, (&'static str, String)> {
    let distinct: Vec<u8> = (0..=255u8).filter(|&b| w.seen[b as usize]).collect();
    let Some(&first) = distinct.first() else { return Err((metaclear::name::EXTENT_UNPROVEN, String::new())) };
    // Tiles of one key that is not comp to single: the rule of fixlive5 on that key (padding keys no tile reads do not count).
    if distinct.len() == 1 && first != 0x10 {
        return uniform_rule(s, first, register);
    }
    if let Some((key, at)) = w.first_bad {
        return Err((why::BLOCK_ENCODED, format!(" (key {key:#04x} at +{at:#x})")));
    }
    let (tw, th) = w.tile;
    let elem_log2 = shape.bytes.trailing_zeros();
    let (mut singles, mut origins) = (Vec::new(), Vec::new());
    if w.seen[0x10] {
        for r in w.rects.get(&0x10).map(Vec::as_slice).unwrap_or_default() {
            if r.level >= shape.first_tail {
                return Err((dcckeymap::TAIL_UNADDRESSED, " (comp to single in a mip tail level)".to_string()));
            }
            let mut x = r.x;
            while x < r.x + r.w {
                // The colour is in the first texel of the 256 byte block the tile lies in (`dcckeymap::block_origin`): the tile itself for 4, 8 and 16 byte
                // texels, the block's corner for 1 and 2 byte texels (their tiles are parts of a block).
                origins.push(dcckeymap::block_origin(elem_log2, x, r.y).ok_or((metaclear::name::EXTENT_UNPROVEN, String::new()))?);
                singles.push(Rect { x, w: tw.min(r.x + r.w - x), ..*r });
                x += tw;
            }
        }
    }
    let mut clears = Vec::new();
    for key in [0x00u8, 0x40, 0x80, 0xC0] {
        if !w.seen[key as usize] {
            continue;
        }
        let code = metaclear::dcc_code(u32::from_ne_bytes([key; 4])).map_err(|refusal| (refusal, String::new()))?;
        let value = planes::dcc_code_value(s, code).map_err(|refusal| (refusal, String::new()))?;
        clears.push((value, w.rects.get(&key).cloned().unwrap_or_default()));
    }
    if w.seen[0x20] {
        // The colour is the writer's clear registers' (`register_value`): the tiles are written as it, as a clear code's are.
        let value = register.map_err(|refusal| (refusal, String::new()))?;
        clears.push((value, w.rects.get(&0x20).cloned().unwrap_or_default()));
    }
    Ok(KeysMade::Compose(Box::new(Compose { clears, singles, origins, tile: (tw, th) })))
}
