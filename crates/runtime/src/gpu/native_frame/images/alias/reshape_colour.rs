//! ALIAS-14 e, colour reads: what a read of another colour shape of a written image's memory needs before the PC engine may move the bytes.
//!
//! pm11zi first L2172 (gfx#3511): a 1280x720 RGBA16F texture read at 0x10cf700000, where a compressed, fully written 1280x720 RGBA8 image holds the
//! base (range 0x3c0000, written by q56#126) and nothing is parked (`parked_count=0`). Vulkan, "Memory Aliasing": another image's bytes are defined
//! only where written in consistent ways, so nothing here converts RGBA8 texels to half floats: the two images are two views of the same memory,
//! and the only true sources of the new image's bytes are
//! * the actual previous target of that shape, parked at the base, when no writer of another shape shadowed it (`Reshape::Restore`, decided by
//!   `reshape_of` and already made by the store: `Route::Parked`), or
//! * the memory itself, written back from the held image's plain texels into the arena and read again through the new layout (`reshape_sync`,
//!   the creation fill: `Route::Reimport`). That moves the bytes of the held range only. It needs the held bytes to be texels (a compressed image
//!   holds the console's compressed bytes: no texel to write back), every writer to have run, and every byte of the asked image past the held range
//!   to be one the arena holds (`tail_in_arena`: no other home, no other surface's write there).
//!
//! `route` decides which of these a read has, or the first fact it lacks; `note_colour_reshape` puts that decision and the facts under it in the
//! live log once per base and pair of formats. The read is still refused (`read_reshape_served_for` admits no colour pair): the existing
//! tests keep a colour read refused, and the act of a colour reimport needs the live facts this note names first.
//!
//! Cost: a few comparisons per refused colour read when not live; live, one reshape-fact collection, one homes walk over the tail and one pass over
//! the surfaces per base and format pair, at most 16 lines. Never GPU work.

use crate::gpu::native_frame::images::*;
use super::super::ledger::{family_of, reshape_of, AskedShape, Reshape};
use crate::gpu::native_frame::resource as history;

pub(super) fn byte_form(layout: &history::ImageLayout, content: history::Content) -> Result<history::ByteForm, &'static str> {
    use history::{ByteForm, Content};
    let format = format_table::color(layout.format).ok_or(name::SURFACE_ALIAS)?;
    if layout.layout.repack {
        return Err(name::IMAGE_REPACK_TRANSFER);
    }
    if layout.layout.linear && content == Content::Plain && !format.compressed() && layout.metadata.is_empty() {
        Ok(ByteForm::PlainLinear)
    } else {
        // This describes native texels. It does not authorize a raw read of
        // metadata, memory padding, or the contents of a tiled allocation.
        Ok(ByteForm::Tiled(format.block))
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(in crate::gpu::native_frame) fn plan_reshape(
        transfers: &dyn history::TransferPlanner,
        arena: &dyn Arena,
        op: history::Operation,
        requested: &history::ImageLayout,
        region: history::Region,
    ) -> Result<Vec<history::TransferPiece>, &'static str> {
        use history::{ByteForm, Resource, ViewDecision, checked_end};
        Self::check_resource_layout(requested)?;
        // A raw join is allowed for an entire proved plain allocation. A
        // typed native image copy is planned as a set of subresource copies.
        if region.bytes != requested.plane || region.rect.is_some() || region.samples.is_some()
            || region.z.is_some() || !matches!(region.resource, Resource::Buffer(_))
            || byte_form(requested, history::Content::Plain)? != ByteForm::PlainLinear
            || requested.samples != 1
        {
            return Err(name::SURFACE_ALIAS);
        }
        let end = checked_end(requested.plane)?;
        let mut plan = Vec::new();
        transfers.plan(arena, region, history::Access::Gpu { op, usage: Use::TransferSrc }, &mut plan)?;
        // Every byte must be assigned exactly once, including alignment,
        // the final row's padding and the last mip/layer's allocation tail.
        plan.sort_unstable_by_key(|p| p.to.bytes.base);
        let mut next = requested.plane.base;
        for piece in &plan {
            if piece.to.bytes.base != next || piece.from.bytes.len != piece.to.bytes.len
                || piece.to.resource != region.resource || piece.to.rect.is_some()
                || piece.to.z.is_some() || piece.to.samples.is_some()
                || !matches!(piece.from.resource, Resource::Host | Resource::Buffer(_))
                || piece.from.rect.is_some() || piece.from.z.is_some() || piece.from.samples.is_some()
                || !matches!(piece.decision, ViewDecision::Reinterpret { from: ByteForm::PlainLinear, to: ByteForm::PlainLinear })
            {
                return Err(name::IMAGE_TWO_HOMES);
            }
            checked_end(piece.from.bytes)?;
            next = checked_end(piece.to.bytes)?;
        }
        if next != end {
            return Err(name::IMAGE_TWO_HOMES);
        }
        Ok(plan)
    }
}

/// The bytes of one texel of a colour format the engine reads as texels; None for a block-compressed or unlisted format (no size is guessed).
pub(super) fn texel_bytes(format: vk::Format) -> Option<u64> {
    use vk::Format as F;
    Some(match format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT => 1,
        F::R8G8_UNORM | F::R8G8_SNORM | F::R8G8_UINT | F::R8G8_SINT | F::R16_UNORM | F::R16_SNORM | F::R16_UINT | F::R16_SINT | F::R16_SFLOAT => 2,
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SNORM | F::R8G8B8A8_UINT | F::R8G8B8A8_SINT | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB | F::A2B10G10R10_UNORM_PACK32 | F::A2B10G10R10_UINT_PACK32 | F::B10G11R11_UFLOAT_PACK32
        | F::R16G16_UNORM | F::R16G16_SNORM | F::R16G16_UINT | F::R16G16_SINT | F::R16G16_SFLOAT | F::R32_UINT | F::R32_SINT | F::R32_SFLOAT => 4,
        F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM | F::R16G16B16A16_UINT | F::R16G16B16A16_SINT | F::R16G16B16A16_SFLOAT
        | F::R32G32_UINT | F::R32G32_SINT | F::R32G32_SFLOAT => 8,
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => 16,
        _ => return None,
    })
}

/// A lower bound of the bytes a single image of the shape holds: its first level and layer, untiled. Tiling, further levels and layers only add, so a
/// bound past the held range proves memory the held image does not hold. None for a volume, a multisampled shape or a format with no listed size.
pub(super) fn asked_min_len(f: &Family) -> Option<u64> {
    if f.volume_depth.is_some() || f.samples != 1 {
        return None;
    }
    texel_bytes(f.format)?.checked_mul(f.width as u64)?.checked_mul(f.height as u64)
}

/// What a same-base colour read of another shape has to be made from (`route`).
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Route {
    /// The parked image of the asked shape comes back as itself (`Reshape::Restore(i)`): its bytes are the memory's.
    Parked(usize),
    /// The held image's plain texels are written back to the arena and the new image reads the memory through its own layout.
    Reimport,
    /// The first fact that is missing.
    Refuse(&'static str),
}

/// The facts of one read (`route`), each from the store: none is defaulted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Facts {
    /// `reshape_of` said `Restore(i)`.
    pub restore: Option<usize>,
    /// The held image's bytes are the console's compressed bytes (`Entry::compressed`).
    pub compressed: bool,
    /// Every writer of the held image ran (`HeldShape::recorded`).
    pub recorded: bool,
    /// No created hole, no earlier shape's writer under it, not incomplete, not stale.
    pub clean: bool,
    pub held_len: u64,
    /// `asked_min_len` of the asked shape.
    pub asked_min: Option<u64>,
    /// Every byte of the asked image past the held range is one the arena holds (no home but the arena's, no other written surface or parked image).
    pub tail_in_arena: bool,
}

/// The route a read has, in the order the facts decide it. Pure.
pub(super) fn route(f: &Facts) -> Route {
    if let Some(i) = f.restore {
        return Route::Parked(i);
    }
    if f.compressed {
        return Route::Refuse("held_compressed");
    }
    if !f.recorded {
        return Route::Refuse("held_unrecorded");
    }
    if !f.clean {
        return Route::Refuse("held_unproven");
    }
    match f.asked_min {
        None => Route::Refuse("asked_size_unknown"),
        Some(n) if n > f.held_len && !f.tail_in_arena => Route::Refuse("tail_beyond_held"),
        Some(_) => Route::Reimport,
    }
}

/// G487 carry (unit N2b): the first fact `route` would refuse a read for, once the held image's compression is not a fact (its plain texels are written
/// back, see `carry_colour_reimport`); None where `route` gives `Parked` or `Reimport`. A carried read goes without the fact and is counted by its name
/// (`colour_reimport_<fact>_owed`). The facts are the ones `route` tests, in its order: `held_unrecorded` (a writer of the held image was refused or
/// skipped: the engine's image holds what the writers that ran left), `held_unproven` (a created hole, an earlier shape's writer, an incomplete or stale
/// image: the image holds what it holds), `asked_size_unknown` (no lower bound of the asked image is known: its bytes are read from the memory whole),
/// `tail_beyond_held` (a tail another image holds: the memory is read as it stands after the write-back). Pure.
pub(super) fn carry_missing(f: &Facts) -> Option<&'static str> {
    if f.restore.is_some() {
        return None;
    }
    if !f.recorded {
        return Some("held_unrecorded");
    }
    if !f.clean {
        return Some("held_unproven");
    }
    match f.asked_min {
        None => Some("asked_size_unknown"),
        Some(n) if n > f.held_len && !f.tail_in_arena => Some("tail_beyond_held"),
        Some(_) => None,
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The facts of a refused colour read of `ask` at `base`, with the tail of the asked image past the held range (empty when it fits). None where
    /// there is no held image with a range.
    fn colour_reshape_facts(&self, base: u64, ask: &AskedShape) -> Option<(Facts, (u64, u64), Vec<(u64, u64, Home)>, usize)> {
        let e = self.active.surfaces.get(&base)?;
        let (lo, len) = e.range?;
        let (held, parked) = self.reshape_facts(base)?;
        let restore = match reshape_of(&held, ask, &parked) {
            Reshape::Restore(i) => Some(i),
            _ => None,
        };
        let asked_min = asked_min_len(&ask.family);
        let held_end = lo.checked_add(len)?;
        let tail = match asked_min.and_then(|n| lo.checked_add(n)) {
            Some(end) if end > held_end => (held_end, end),
            _ => (held_end, held_end),
        };
        let meets = |(b, l): (u64, u64)| b < tail.1 && tail.0 < b.saturating_add(l);
        let homes: Vec<(u64, u64, Home)> = if tail.0 < tail.1 {
            self.contents.ledger.homes.pieces(tail.0, tail.1).into_iter().map(|p| (p.0, p.1, p.2)).collect()
        } else {
            Vec::new()
        };
        let session = |b: u64| self.contents.session_written.contains(&b);
        let holders = self.active.surfaces.iter().filter(|&(&b, o)| b != base && o.backing_ranges().any(meets) && (self.wrote(b, o) || session(b))).count()
            + self.contents.parked.iter().filter(|&(&b, l)| l.iter().any(|q| q.e.backing_ranges().any(meets) && (b != base || family_of(&q.e) != ask.family))).count();
        let tail_in_arena = tail.0 >= tail.1 || (holders == 0 && homes.iter().all(|h| matches!(h.2, Home::Arena)));
        let facts = Facts {
            restore,
            compressed: e.compressed(),
            recorded: held.recorded,
            clean: !e.any_created_holes() && !e.prior_shape_wrote && !e.incomplete && !e.stale,
            held_len: len,
            asked_min,
            tail_in_arena,
        };
        Some((facts, tail, homes, holders))
    }

    /// G487 carry (live): whether a colour read of another shape of the written image at `base` is served, as the memory itself is the transfer:
    /// whatever plain texels the held image holds are written back to the arena (`reshape_sync_for`), the held image is parked and the new image reads
    /// the memory through its own layout (the creation fill). Served for every read the store can place (a held image with a range and its reshape
    /// facts): the held image's compression is not a fact (the engine keeps no DCC or HTILE, its image holds the surface's plain texels, and the write-back
    /// gives them as a raw reader of the memory means to see them: `guestsync`, best evidence G391, PAL and Mesa decompress before any raw access; the
    /// console's compressed bytes are not public, so none are made), and neither is any other fact of `route` (unit N2b, owner G487: a command is never
    /// skipped for a missing proof). An unrecorded or unclean held image gives the texels the writers that ran left, the memory then holds the rest as it
    /// is; a shape of unknown size reads the memory whole; a tail another image holds is the memory after the write-back. Each missing fact is counted by
    /// name (`carry_colour_missing`). False with carry off, for a write, a plane or a stencil read, for a read of the held shape itself, and where there
    /// is no held range to place. Cost: one fact collection (`colour_reshape_facts`), only for a colour read of another shape.
    pub(super) fn carry_colour_reimport(&self, base: u64, ask: &AskedShape) -> bool {
        if !self.carrying() || ask.write || ask.plane_of_held || ask.stencil {
            return false;
        }
        let Some(e) = self.active.surfaces.get(&base) else { return false };
        if family_of(e) == ask.family {
            return false;
        }
        // A parked image of the asked shape comes back as itself (`Route::Parked`): that read is not carried here.
        self.colour_reshape_facts(base, ask).is_some_and(|(facts, ..)| facts.restore.is_none())
    }

    /// The first fact (`carry_missing`) a carried colour read goes without, for its count. None: every fact held, or no read to carry.
    pub(super) fn carry_colour_missing(&self, base: u64, ask: &AskedShape) -> Option<&'static str> {
        self.colour_reshape_facts(base, ask).and_then(|(facts, ..)| carry_missing(&facts))
    }

    /// The live note of a colour read of another shape that the store refuses (`read_reshape_served_for` returns false for it, `reshape_of` said
    /// `Refuse`): the route the facts give (`route`) and the facts, so a `surface_alias_mismatch` over a colour pair says which proof is missing
    /// (the held bytes compressed, the held range short of the asked image, no parked target). One line per base and pair of formats, at most 16; a
    /// note, never GPU work, and no read is admitted on it. Cost: one comparison unless live.
    #[cold]
    pub(super) fn note_colour_reshape(&self, base: u64, ask: &AskedShape, made: vk::Format) {
        use std::sync::Mutex;
        static SEEN: Mutex<Vec<(u64, vk::Format, vk::Format)>> = Mutex::new(Vec::new());
        if !self.retirement.live_retire || ask.write || ask.plane_of_held || ask.stencil || matches!(made, vk::Format::D32_SFLOAT | vk::Format::D16_UNORM) {
            return;
        }
        let Some(e) = self.active.surfaces.get(&base) else { return };
        if family_of(e) == ask.family {
            return;
        }
        let Some((facts, tail, homes, holders)) = self.colour_reshape_facts(base, ask) else { return };
        let Some((held, parked)) = self.reshape_facts(base) else { return };
        if reshape_of(&held, ask, &parked) != Reshape::Refuse {
            return;
        }
        let Ok(mut seen) = SEEN.lock() else { return };
        let key = (base, e.format, ask.family.format);
        if seen.len() >= 16 || seen.contains(&key) {
            return;
        }
        seen.push(key);
        let first_homes: Vec<_> = homes.iter().take(4).collect();
        crate::info!("NFRAME LIVE colour_reshape_unserved cmd={} base={base:#x} route={:?} held={:?} held_range={:x?} ask={:?} asked_min={:x?} tail={tail:x?} tail_in_arena={} tail_homes={first_homes:x?} tail_holders={holders} compressed={} recorded={} clean={} parked={parked:?}",
            crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd), route(&facts), family_of(e), e.range, ask.family, facts.asked_min,
            facts.tail_in_arena, facts.compressed, facts.recorded, facts.clean);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HELD: u64 = 0x3c_0000;

    /// A plain, recorded, clean image whose range holds the asked image whole.
    fn facts() -> Facts {
        Facts { restore: None, compressed: false, recorded: true, clean: true, held_len: HELD, asked_min: Some(0x38_4000), tail_in_arena: true }
    }

    fn shape(format: vk::Format) -> Family {
        Family { format, width: 1280, height: 720, volume_depth: None, levels: 1, sw_mode: 27, repack: false, samples: 1 }
    }

    /// The sizes the #3511 read is decided on: the RGBA16F image of 1280x720 holds at least 0x708000 bytes, past the 0x3c0000 the RGBA8 image holds.
    #[test]
    fn the_asked_image_is_measured_without_a_guess() {
        assert_eq!(asked_min_len(&shape(vk::Format::R16G16B16A16_SFLOAT)), Some(0x70_8000));
        assert_eq!(asked_min_len(&shape(vk::Format::R8G8B8A8_UNORM)), Some(0x38_4000));
        assert!(asked_min_len(&shape(vk::Format::R16G16B16A16_SFLOAT)).unwrap() > HELD);
        assert!(asked_min_len(&shape(vk::Format::R8G8B8A8_UNORM)).unwrap() <= HELD);
        // Negative: no size is made up for a format, volume or multisampled shape the table does not list.
        assert_eq!(asked_min_len(&shape(vk::Format::BC7_UNORM_BLOCK)), None);
        assert_eq!(asked_min_len(&Family { volume_depth: Some(4), ..shape(vk::Format::R8G8B8A8_UNORM) }), None);
        assert_eq!(asked_min_len(&Family { samples: 4, ..shape(vk::Format::R8G8B8A8_UNORM) }), None);
    }

    /// Positive: a plain recorded image holding the whole asked image is reimported, and so is one whose tail the arena holds; a parked target
    /// comes back before anything else is asked.
    #[test]
    fn a_plain_recorded_image_is_reimported_and_a_parked_target_comes_back() {
        assert_eq!(route(&facts()), Route::Reimport);
        assert_eq!(route(&Facts { asked_min: Some(0x70_8000), tail_in_arena: true, ..facts() }), Route::Reimport);
        assert_eq!(route(&Facts { restore: Some(1), compressed: true, recorded: false, ..facts() }), Route::Parked(1));
    }

    /// G487 carry (unit N2b): each fact `route` refuses a read for is named by `carry_missing`, in the same order, with the compression left out; a parked
    /// target and a read whose facts all hold are named nothing.
    #[test]
    fn carry_missing_names_the_first_fact_a_carried_read_goes_without() {
        assert_eq!(carry_missing(&facts()), None, "a plain recorded image holding the asked image whole");
        assert_eq!(carry_missing(&Facts { compressed: true, ..facts() }), None, "compression is not a fact of the carry");
        assert_eq!(carry_missing(&Facts { restore: Some(0), recorded: false, clean: false, asked_min: None, ..facts() }), None, "a parked target comes back first");
        assert_eq!(carry_missing(&Facts { recorded: false, clean: false, asked_min: None, ..facts() }), Some("held_unrecorded"));
        assert_eq!(carry_missing(&Facts { clean: false, asked_min: None, ..facts() }), Some("held_unproven"));
        assert_eq!(carry_missing(&Facts { asked_min: None, tail_in_arena: false, ..facts() }), Some("asked_size_unknown"));
        assert_eq!(carry_missing(&Facts { asked_min: Some(0x70_8000), tail_in_arena: false, ..facts() }), Some("tail_beyond_held"));
        assert_eq!(carry_missing(&Facts { asked_min: Some(0x70_8000), tail_in_arena: true, ..facts() }), None);
        // The order is `route`'s own: wherever route refuses, carry_missing names a fact; wherever it does not, none.
        for compressed in [false, true] {
            for recorded in [false, true] {
                for clean in [false, true] {
                    for asked_min in [None, Some(0x38_4000), Some(0x70_8000)] {
                        for tail_in_arena in [false, true] {
                            let f = Facts { restore: None, compressed, recorded, clean, held_len: HELD, asked_min, tail_in_arena };
                            let strict = route(&Facts { compressed: false, ..f });
                            assert_eq!(carry_missing(&f).is_some(), matches!(strict, Route::Refuse(_)), "{f:?}");
                            if let (Some(c), Route::Refuse(r)) = (carry_missing(&f), strict) {
                                assert_eq!(c, r, "{f:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Negative: the #3511 facts (compressed RGBA8 of 0x3c0000 under a 0x708000 RGBA16F ask, nothing parked) name the compressed bytes first, and
    /// each other missing fact refuses by its own name: no fact is invented to admit a read.
    #[test]
    fn each_missing_fact_refuses_by_its_name() {
        let live = Facts { compressed: true, asked_min: Some(0x70_8000), tail_in_arena: false, ..facts() };
        assert_eq!(route(&live), Route::Refuse("held_compressed"));
        assert_eq!(route(&Facts { compressed: false, ..live }), Route::Refuse("tail_beyond_held"));
        assert_eq!(route(&Facts { recorded: false, ..facts() }), Route::Refuse("held_unrecorded"));
        assert_eq!(route(&Facts { clean: false, ..facts() }), Route::Refuse("held_unproven"));
        assert_eq!(route(&Facts { asked_min: None, ..facts() }), Route::Refuse("asked_size_unknown"));
    }
}
