//! Cells of an image the arena holds newer bytes of: marked at the write, refilled at the next read or write of the cell
//! (R18 step 2; COVERAGE mem-0018, mem-0019, mem-0046 to mem-0049, ex7 rows 0003, 0005, 0160, 0161; a surface with DCC or HTILE is marked
//! too and its use is refused, `image_guest_bytes_compressed`, see `refill_mark`).
//!
//! A `VkImage` in optimal tiling is its own allocation: a buffer, CP, DMA or fill write over the guest memory it was made from
//! is not in the image (Vulkan, "Memory Aliasing": two aliases of one memory interpret its contents consistently only when both are
//! host-accessible, or both are images created with identical parameters; a buffer and an optimal-tiling image are neither). A
//! native engine therefore copies explicitly: `vkCmdCopyBufferToImage` after the bytes changed (Vulkan, "Copying Data Between Buffers
//! and Images"), here through the engine's own detile kernel (`gpudetile.rs`, the same one an image made over written memory takes
//! its first contents by), so the bytes move in the image's order and nothing is converted: exact for every format, and a fill is a
//! write like any other (its value rule does not matter).
//!
//! The marks are the engine's own bookkeeping of its own writes (`ImageStore::memory_written`): per write one sorted lookup in an
//! index of the surfaces' guest ranges (rebuilt only when a surface comes, goes or grows) and, for each surface it meets, the (level,
//! layer) cells whose bytes the write reached (`Entry::cells_meeting`). Nothing reads GPU memory, nothing is watched per frame.
//!
//! A cell is served before the first command that reads or writes it (a texture or storage T#, a colour or depth target): the draw's
//! rendering instance has not begun when its resources are resolved, so the transfers are recorded outside it, in command order.
//! Which bytes are newest is decided by the stamps the engine already keeps (`guestsync.rs`): where the arena's writes cover the
//! whole cell and are newer than the image's own last write of its layer, the arena holds every byte of the cell (one detile
//! dispatch and one buffer-to-image copy); where they cover it only in part, the image's own newer bytes go to the arena first
//! (`sync_to_arena_of`, the existing path, which refuses by name what it cannot give) and the whole cell is then refilled.
//!
//! Where the refill cannot be done the read or write is refused by the reason's name, never silent: a layer the kernel cannot take, a
//! depth cell on a device without `VK_EXT_depth_range_unrestricted` (`image_refill_depth_range`), a depth packing no buffer copy defines
//! (`image_refill_depth_packing`), a cell whose guest bytes the layout does not give (`image_memory_write_not_applied`), a cell of a
//! surface whose data is DCC or HTILE compressed (`image_guest_bytes_compressed`: the bytes are the console's compressor's, and a native
//! engine does not decode hardware compression).
//!
//! Cost. Per recorded buffer, CP, DMA or fill write: one binary search and, for each surface it meets, one pass over that surface's
//! cells inside the write's reach. Per texture or target use: one hash-map emptiness test while nothing is marked, one lookup of the
//! image's base otherwise. Per cell served: GPU about 3 times the cell's bytes (one dispatch reads them, writes them tightly packed,
//! the copy reads them again), one barrier pair around the dispatches and one image layout use per image served, and the sync of the
//! layer first when the write was partial. Batched per image used: every cell of the T# view or target is in the same dispatch list
//! and the same copy. A draw whose images have no marked cell pays nothing more.

use crate::gpu::native_frame::issue::allwhy::writer_log::{Home, ImageVersion, ReadVersion, Resource};
use super::*;
use super::alias::Marks;
use super::super::issue::allwhy::what_if::wifimg as w;
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff};
use super::super::issue::allwhy::what_if::wifdraw::DrawRule;
use super::super::resource::{Coverage, Resource as NativeResource, WriteDeclaration};

/// G487 carry census name (unit N21-DC, L5): the owed cells of a compressed image the plan could not give were kept as the image holds them
/// (`refill_keep_compressed`). Noted as `stand_in:image_guest_bytes_compressed_owed` beside the refusal it covers.
pub(super) const COMPRESSED_OWED: &str = "image_guest_bytes_compressed_owed";

const REFILL_PREFLIGHT: DrawRule = DrawRule::new("draw.target.refill_plan", "-", "Vulkan copy and image usage; ordered refill and overwrite ledger");

use super::super::issue::allwhy::{Evidence, ImageCheck, ImageRegion, ImageResult, ImageStage, ImageWork};
use ash::vk::Handle;
use super::super::issue::allwhy::what_if::wifdraw::Visit;

const TARGET_PLAN_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "images/refill.rs::observe_refill_view_with",
    check: "draw.target.refill_plan", part: "color slot or depth plane",
    prerequisite: "applicable target bind descendant",
};

#[path = "refill_overwrite.rs"]
pub(super) mod refill_overwrite;
#[path = "refill_slots.rs"]
pub(super) mod refill_slots;
#[path = "dccflag.rs"]
pub(super) mod dccflag;
#[path = "metastate.rs"]
pub(super) mod metastate;
#[cfg(test)]
#[path = "tests/held_dcc_clear.rs"]
mod held_dcc_clear;
#[path = "dcckeys.rs"]
pub(super) mod dcckeys;
#[path = "dcckeymap.rs"]
pub(super) mod dcckeymap;
#[path = "dcccompose.rs"]
pub(super) mod dcccompose;
#[path = "refill_msaa.rs"]
mod refill_msaa;
#[path = "heldlevels.rs"]
pub(super) mod heldlevels;
#[path = "heldstencil.rs"]
pub(super) mod heldstencil;
pub(super) use refill_msaa::msaa_window;

#[derive(Default)]
pub(super) struct RefillState {
    /// Guest memory a recorded buffer write wrote and a skipped command wrote after it (`ImageStore::skipped_wrote`): its bytes
    /// are the skipped command's, so an image made over it is named by that writer (`read_before_write`) and not read from the
    /// arena. Reset with the frame.
    pub(super) voided: RangeSet,
    /// Guest ranges (start, end, byte) a recorded dispatch proved filled with one byte this frame, with no later write
    /// recorded over them: a surface made from such memory is cleared, not uploaded.
    pub(super) fills: Vec<(u64, u64, u8)>,
    /// Metadata (DCC, HTILE) ranges a proven fill wrote that no target has bound yet (`metaclear.rs`). A clear still
    /// pending at a frame's end carries over to the next frame.
    pub(super) meta: metaclear::Pending,
    /// What the engine knows of its compressed surfaces' metadata: plain or fast-cleared (`images/metastate.rs`, ALIAS-12).
    pub(super) meta_states: metastate::MetaStates,
    /// Every guest range a GPU command wrote since boot, or would have written (live only; never reset by a frame): the proof that the
    /// game's own memory still holds the DCC keys the game wrote (`images/dcckeys.rs`).
    pub(super) meta_writes: dcckeys::MetaWrites,
    /// What the device offers the transfers between images (`TransferCaps`); None: asked of the device at the first decision. Set by tests
    /// with a made-up device report.
    pub(super) transfer_caps: Option<TransferCaps>,
    /// What the device offers the multisample plane move (`plane_msaa.rs`); None: asked of the device's report. Set by tests with a made-up report.
    pub(super) plane_msaa: Option<plane_msaa::PlaneMsaaOffer>,
    /// The (level, layer) cells a buffer, CP, DMA or fill write left the arena newer bytes of, and the refill that serves them (`images/refill.rs`).
    pub(super) refill: Refill,
}

/// The cells of one image whose newest bytes are the arena's.
#[derive(Debug)]
pub(super) struct Record {
    /// The image when the cells were marked (`vk::Image` raw handle) and the store's `grown` count then: an image made again since
    /// from the arena holds the bytes already (no cell is owed); one grown since carried its old layers (the cells are kept).
    image: u64,
    grown: u64,
    /// Every cell (a write whose cells the layout does not give).
    pub(super) all: bool,
    pub(super) cells: BTreeSet<(u32, u32)>,
    /// The guest spans `(start, end, writer base)` whose newest bytes are another surface's image's, not the arena's: a write of
    /// that surface reached them after this image held its own (`alias_handoff`). Sorted, disjoint. A cell that meets a span is
    /// served only after the writer's bytes were written back to the arena (`sync_to_arena_of`, `images/alias/handoff.rs`).
    pub(super) alias: Vec<(u64, u64, u64)>,
    /// The cells in `cells` that are owed only because of `alias` (no buffer, CP, DMA or fill write marked them).
    pub(super) alias_only: BTreeSet<(u32, u32)>,
    /// The cells in `cells` that are owed because no write ever put the image's texels there (`heldlevels.rs`, a never-held level: the arena's bytes are
    /// the memory's). A volume's levels past the base are served by the refill only for these (`volume_whole`).
    pub(super) never: BTreeSet<(u32, u32)>,
    /// The layers of a multisampled depth-stencil image's stencil plane that are owed the bytes another surface's write left over them, whole layers only
    /// (`images/alias/stencil.rs`, fixm6alias5m): served at the next use of the image as a draw target; the writer's spans over them are in `alias`.
    pub(super) stencil: BTreeSet<u32>,
    /// The cells `refill_mark_cells` owed the arena's bytes whole (the arena held the newest bytes of every byte of the cell when marked: an image
    /// made from them, or a parked image restored after its read wrote back the held image's range and the image's own tail, `owe_held_tail`),
    /// with the frame and the layer's write stamp then (`Ledger::latest_layer`). While the cell is still owed and neither changed, the image's own
    /// copy is older at every byte, so the layer sync never writes it back over the arena (`arena_holds_layer`).
    pub(super) arena_whole: BTreeMap<(u32, u32), (u64, u64)>,
}

impl Record {
    pub(super) fn new(image: u64, grown: u64) -> Record {
        Record { image, grown, all: false, cells: BTreeSet::new(), alias: Vec::new(), alias_only: BTreeSet::new(), never: BTreeSet::new(), stencil: BTreeSet::new(),
            arena_whole: BTreeMap::new() }
    }

    /// Whether the volume rule of the stride check (`decide_stride`: a volume's refill takes level 0 only) stands for `want`: it does unless every
    /// cell wanted is owed only as a never-held level (`never`), which the refill gives through the thick layout's own detile (`device_layer`,
    /// `Layout::device_words` with the mip's depth, the route the image's creation upload takes for every level of a volume). Pure.
    pub(super) fn volume_strict(&self, volume: bool, want: &[(u32, u32)]) -> bool {
        volume && !(!self.all && !want.is_empty() && want.iter().all(|c| self.never.contains(c)))
    }

    /// The alias spans every byte of `[a, b)` is cut out of (the bytes are another home's now, or the arena's).
    pub(super) fn alias_subtract(&mut self, a: u64, b: u64) {
        if self.alias.is_empty() || a >= b {
            return;
        }
        let mut out = Vec::with_capacity(self.alias.len() + 1);
        for &(s, e, w) in &self.alias {
            if e <= a || s >= b {
                out.push((s, e, w));
                continue;
            }
            if s < a {
                out.push((s, a, w));
            }
            if e > b {
                out.push((b, e, w));
            }
        }
        self.alias = out;
    }

    /// `[a, b)` is `writer`'s: it takes the bytes from every other span and is kept sorted and disjoint.
    pub(super) fn alias_put(&mut self, a: u64, b: u64, writer: u64) {
        if a >= b {
            return;
        }
        self.alias_subtract(a, b);
        let at = self.alias.partition_point(|s| s.0 < a);
        self.alias.insert(at, (a, b, writer));
        // The spans of one writer that touch are one span.
        if at + 1 < self.alias.len() && self.alias[at + 1].2 == writer && self.alias[at + 1].0 == b {
            self.alias[at].1 = self.alias[at + 1].1;
            self.alias.remove(at + 1);
        }
        if at > 0 && self.alias[at - 1].2 == writer && self.alias[at - 1].1 == a {
            self.alias[at - 1].1 = self.alias[at].1;
            self.alias.remove(at);
        }
    }

    /// Whether every cell of `want` (a non-empty list) is owed by an alias debt alone: no buffer, CP, DMA or fill write marked it, so its bytes
    /// are the writer's plain image written back and the partner's own plain image, never compressed words (ALIAS-12, `decide_guest_compression`).
    pub(super) fn alias_plain(&self, want: &[(u32, u32)]) -> bool {
        !self.all && !want.is_empty() && want.iter().all(|c| self.alias_only.contains(c))
    }

    /// Whether the record owes every cell of the image (a write whose cells the layout does not give).
    pub(super) fn owes_every_cell(&self) -> bool {
        self.all
    }

    #[cfg(test)]
    pub(super) fn all_for_test(&mut self) {
        self.all = true;
    }

    /// Whether an alias span meets `[a, b)`.
    pub(super) fn alias_meets_span(&self, a: u64, b: u64) -> bool {
        let i = self.alias.partition_point(|s| s.1 <= a);
        self.alias.get(i).is_some_and(|s| s.0 < b)
    }

    /// Whether an alias span meets the bytes of (level, layer) of `e`; a cell whose bytes are not known meets every span.
    pub(super) fn alias_meets(&self, e: &Entry, level: u32, layer: u32) -> bool {
        if self.alias.is_empty() {
            return false;
        }
        e.cell_span(level, layer).is_none_or(|(a, b)| self.alias_meets_span(a, b))
    }

    /// Whether an alias span lies on the stencil plane `plane` (the record's own image's: bytes a write of another surface left there, owed
    /// through the stencil aspect handoff, `alias/stencil.rs`): such a span is a debt with no cell.
    pub(super) fn owes_stencil(&self, plane: Option<GuestRange>) -> bool {
        plane.is_some_and(|r| self.alias.iter().any(|&(a, z, _)| a >= r.base && z <= r.base + r.len))
    }

    #[cfg(test)]
    pub(super) fn cells(&self) -> &BTreeSet<(u32, u32)> {
        &self.cells
    }

    #[cfg(test)]
    pub(super) fn all(&self) -> bool {
        self.all
    }

    #[cfg(test)]
    pub(super) fn alias_only(&self) -> &BTreeSet<(u32, u32)> {
        &self.alias_only
    }

    #[cfg(test)]
    pub(super) fn alias(&self) -> &[(u64, u64, u64)] {
        &self.alias
    }
}

/// The sorted index of the surfaces' guest ranges (the same facts `guestsync::Homes` indexes for buffer readers; kept here so the
/// two do not share a lock on the write path).
#[derive(Default)]
struct Index {
    epoch: Option<u64>,
    /// (first byte, end, base), sorted.
    spans: Vec<(u64, u64, u64)>,
    /// The greatest end among `spans[..=i]`.
    reach: Vec<u64>,
}

/// Direct writes over a stencil plane. Mark every write, even if the plane
/// was already dirty. The sequence survives removal and reuse of a plane base.
#[derive(Default)]
pub(super) struct StencilDebt {
    revision: u64,
    dirty: BTreeMap<u64, u64>,
}

#[derive(Clone, Copy)]
pub(super) struct StencilDebtToken {
    plane: u64,
    revision: u64,
}

impl StencilDebt {
    pub(super) fn insert(&mut self, plane: u64) {
        self.revision = self.revision.checked_add(1).expect("stencil debt revision exhausted");
        self.dirty.insert(plane, self.revision);
    }

    pub(super) fn contains(&self, plane: &u64) -> bool {
        self.dirty.contains_key(plane)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.dirty.is_empty()
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(&u64) -> bool) {
        self.dirty.retain(|plane, _| keep(plane));
    }

    /// Locked producers that own the whole plane and publish immediately.
    pub(super) fn remove(&mut self, plane: &u64) {
        self.dirty.remove(plane);
    }

    pub(super) fn token(&self, plane: u64) -> Option<StencilDebtToken> {
        self.dirty.get(&plane).map(|&revision| StencilDebtToken { plane, revision })
    }

    pub(super) fn retire(&mut self, token: StencilDebtToken) {
        if self.dirty.get(&token.plane) == Some(&token.revision) {
            self.dirty.remove(&token.plane);
        }
    }
}

#[cfg(test)]
mod stencil_debt_tests {
    use super::StencilDebt;

    #[test]
    fn n23sp1c_stencil_remark_survives_older_copy_and_disjoint_retirement() {
        let mut debt = StencilDebt::default();
        debt.insert(1);
        debt.insert(2);
        let first = debt.token(1).unwrap();
        let disjoint = debt.token(2).unwrap();

        debt.insert(1);
        debt.retire(first);
        debt.retire(disjoint);
        assert!(debt.contains(&1));
        assert!(!debt.contains(&2));
    }

    #[test]
    fn n23sp1c_stencil_reused_plane_survives_older_copy() {
        let mut debt = StencilDebt::default();
        debt.insert(1);
        let first = debt.token(1).unwrap();
        debt.remove(&1);
        debt.insert(1);

        debt.retire(first);
        assert!(debt.contains(&1));
        debt.retire(debt.token(1).unwrap());
        assert!(debt.is_empty());
    }
}

/// The store's refill state.
#[derive(Default)]
pub(super) struct Refill {
    pub(super) stale: HashMap<u64, Record>,
    index: Index,
    /// This frame's counts: cells marked, cells refilled, bytes refilled (the regions' bytes), layers synced first, and (a part of the
    /// first) cells marked over a surface with DCC or HTILE, which a use refuses by name.
    pub(super) counts: [u64; 5],
    /// This frame's alias handoffs (`images/alias/handoff.rs`): cells owed the bytes another surface's write left, cells served from the
    /// writer's bytes, cells that kept today's mark (unproven) instead because the writer or the image changed first.
    pub(super) alias_counts: [u64; 3],
    /// This frame's writes of part of a cell that kept today's mark (`alias_part_write_over_unproven`, ALIAS-11): a cell of the writer did not
    /// hold the memory's newest bytes before the write, so the partner cannot be given the cell whole.
    pub(super) alias_part_unproven: u64,
    /// This frame's cells of a DCC or HTILE partner owed the writer's plain bytes (`alias_compressed_partner_as_plain`, ALIAS-12: the engine keeps
    /// no compression, so the plain bytes are the best-evidence answer, G391), and partners whose layout, range or layer stride is not known so
    /// that today's mark stays (`alias_partner_layout_refused`, ALIAS-10).
    pub(super) alias_compressed_plain: u64,
    pub(super) alias_layout_refused: u64,
    /// This frame's same-base reshapes of a written image (`images/alias/creation.rs`, ALIAS-14 e): shapes whose old layers were written back to the
    /// arena so the new image is made from them (`alias_reshape_synced`), and those whose write-back refused so the new image is unproven as before
    /// (`alias_reshape_unsynced`).
    pub(super) alias_reshape: [u64; 2],
    /// The base whose old shape `reshape_sync` just wrote back whole: the creation that follows takes no unproven mark (taken by it).
    pub(super) reshape_synced: Option<u64>,
    /// The refusal name of the last write-back a reshape could not make (`alias_reshape_unsynced`).
    pub(super) reshape_why: Option<&'static str>,
    /// This frame's counts of the third pass of shared-memory handoffs (`images/alias/meta.rs`): the metadata bytes a write meets.
    pub(super) alias3: Alias3,
    /// The image whose refill the layer syncs of `refill_run` serve (set around them): the sync writes back only the bytes of the other surfaces
    /// that this image is owed from them (`alias_spans_into`).
    pub(super) sync_for: Option<u64>,
    /// Layer sync context for the refill plan. Stencil write-backs use `sync_for` separately.
    pub(super) refill_sync: Option<guestsync::RefillSync>,
    /// While the owed stencil layers of a partner are served (`images/alias/stencil.rs`): the memory of that image's stencil plane (first byte, end), which the
    /// buffer readers' check of auxiliary ranges (`guestsync::auxiliary_meeting`) does not name, because the write back of the writer's layers is what gives the plane its bytes.
    pub(super) aux_exempt: Option<(u64, u64)>,
    /// The image uses a group's resolve asked for while the draw lane watches (`ImageStore::refill_watch_begin`); None: not watching.
    pub(super) watch: Option<Vec<RefillUse>>,
    /// The stencil planes (the plane's own T# base) a recorded write reached since a resolve last asked for the plane: a plane is no cell
    /// (the image's stencil aspect is not refilled from a buffer; `refill_slots.rs`), so a group that reads it ends when a write may have
    /// changed what its resolve proved, and the resolve decides again (`image_plane_buffer_write` or served).
    pub(super) stencil: StencilDebt,
    /// Counts the writes that marked a cell or a plane.
    pub(super) epoch: u64,
    /// The last answer of the walk over the bindless table's slots, and the epoch it was made at.
    pub(super) slots: std::cell::Cell<Option<(u64, bool)>>,
    /// The (base, level, layer) cells a dispatch about to be bound is proven to overwrite whole (`refill_overwrite.rs`, `ImageStore::refill_overwrite`): taken by
    /// the bind of that dispatch's storage view, which is the next `refill_for_texture`.
    pub(super) armed: Vec<(u64, u32, u32)>,
    /// Exact descriptor of a write-only volume whose entire base mip is overwritten.
    pub(super) armed_volume: Option<[u32; 8]>,
    /// The cells `refill_plan` leaves unserved and unrefused: `armed` while that bind runs, empty otherwise.
    pub(super) skip: Vec<(u64, u32, u32)>,
}

/// The counted lines of the third pass of shared-memory handoffs, none silent (`images/alias/meta.rs`): a write that meets the metadata
/// bytes (HTILE words, DCC words) or the stencil plane of another surface. Each is a named line of the frame's census, 0 when nothing met.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Alias3 {
    /// `alias_htile_words_by_db`: a depth target's own write (its clear or draw) reached HTILE words of a colour or depth partner (ALIAS-13).
    pub(super) htile_by_db: u64,
    /// `alias_htile_words_varying`: a write of another surface met HTILE words of a depth partner, so its layer is unproven (ALIAS-07).
    pub(super) htile_varying: u64,
    /// `alias_dcc_bytes_over_partner`: a colour target's DCC range met a partner's bytes (ALIAS-08).
    pub(super) dcc_over_partner: u64,
    /// `alias_dcc_extent_unproven`: a colour target with DCC whose DCC range is not proven (ALIAS-08).
    pub(super) dcc_extent_unproven: u64,
    /// `alias_dcc_extent_unproven_<field>`: the same count by the field the registers leave unproven (`dccextent::DccField`, ALIAS-08c).
    pub(super) dcc_extent_by_field: [u64; crate::gpu::native_frame::dccextent::DccField::COUNT],
    /// `alias_metadata_written`: an image write reached a colour target's DCC words (ALIAS-08).
    pub(super) metadata_written: u64,
    /// `alias_dcc_buffer_write`: a buffer write reached a colour target's DCC words (ALIAS-08).
    pub(super) dcc_buffer_write: u64,
    /// `alias_dcc_skipped_write`: a skipped command would have written a colour target's DCC words (ALIAS-08b).
    pub(super) dcc_skipped_write: u64,
    /// `alias_dcc_unknown_write`: a write of unknown extent unproved a colour target that holds DCC words (ALIAS-08b).
    pub(super) dcc_unknown_write: u64,
    /// `alias_stencil_plane_kept`: a write of another surface met the stencil plane of a depth partner; the layer keeps today's mark (the stencil
    /// aspect handoff, `vkCmdCopyImageToBuffer` and `vkCmdCopyBufferToImage` with aspect STENCIL, is not built: ALIAS-09).
    pub(super) stencil_plane_kept: u64,
    /// `alias_stencil_owed`: a stencil write or a write over a plain stencil plane left bytes owed through the stencil aspect handoff (ALIAS-09).
    pub(super) stencil_owed: u64,
    /// `alias_stencil_written_back`: layers of a stencil aspect written to the arena (`vkCmdCopyImageToBuffer`, aspect STENCIL, ALIAS-09a).
    pub(super) stencil_written_back: u64,
    /// `alias_stencil_filled`: layers of a stencil aspect filled from the arena (`vkCmdCopyBufferToImage`, aspect STENCIL, ALIAS-09b).
    pub(super) stencil_filled: u64,
    /// `alias_stencil_part_layer`: a write covered part of a plain stencil layer only; the layer keeps today's mark (ALIAS-09b).
    pub(super) stencil_part_layer: u64,
    /// `alias_htile_word_lifted`: an uncompressed word over a layer only the words had marked left its plane standing (ALIAS-07b).
    pub(super) htile_plain_lifted: u64,
    /// `alias_htile_word_part_cleared`: a word that is the clear word for one aspect only cleared that aspect (ALIAS-07b).
    pub(super) htile_part_cleared: u64,
    /// `alias_htile_word_owed`: a write left a known constant word over HTILE words (a colour draw's, `psfillproof`; a CP or DMA fill's).
    pub(super) htile_word_owed: u64,
    /// `alias_htile_word_other`: an HTILE word no rule reads, by value: the first 8 distinct values and their counts, and the count of the rest.
    pub(super) htile_other: [(u32, u64); 8],
    pub(super) htile_other_more: u64,
    /// `alias_htile_word_not_proven_<why>`: a colour draw's constant word was not armed (`alias/psword.rs::REFUSALS`).
    pub(super) ps_word_refused: [u64; 8],
    /// `alias_htile_partial_rects`: rectangles of tiles cleared where a fill reached part of each layer's HTILE words (ALIAS-07b, `alias/htile_part.rs`).
    pub(super) htile_partial_rects: u64,
    /// `alias_htile_partial_<why>`: a partial HTILE fill that kept `fill_partial`, by the reason (`alias/htile_part.rs::REFUSALS`).
    pub(super) htile_partial_refused: [u64; 8],
    /// `alias_htile_word_cover_unproven <name>`: the coverproof refusal behind a `cover_unproven` count: the first 8 distinct names and their counts,
    /// and the count of the rest (ALIAS-07c).
    pub(super) ps_cover_why: Named8,
    /// `alias_image_fill_refused <name>`: a compute dispatch's constant image store over HTILE words that `fillproof_image` did not prove, by
    /// the refusal name (ALIAS-07c-image).
    pub(super) image_fill_why: Named8,
    /// `alias_htile_word_compressed`: an HTILE word with zmask 1 to 0xE or smem 1 or 2 (compressed planes no held source defines), also counted by
    /// value in `alias_htile_word_other` (ALIAS-07b-expanded).
    pub(super) htile_word_compressed: u64,
    /// `alias_htile_zrange_narrow`: an uncompressed word whose Z range is not [0, 1] was read as the plane's own bytes (ALIAS-07b-expanded).
    pub(super) htile_zrange_narrow: u64,
    /// `alias_htile_pretest_set`: an uncompressed stencil word whose SR0/SR1 pretest bits are not 3 was read as the plane's own bytes.
    pub(super) htile_pretest_set: u64,
    /// `alias_stencil_htile_state`: a write met a stencil plane that has HTILE whose layers are not known expanded (a clear, compressed or unread state): the
    /// layer keeps today's mark (ALIAS-09-tiled).
    pub(super) stencil_htile_state: u64,
    /// `alias_stencil_part_served`: layers a write covered in part only, owed the write's bytes beside the depth's own (ALIAS-09-part).
    pub(super) stencil_part_served: u64,
    /// `alias_stencil_part_filled`: of those, layers filled at a use (the depth's own bytes to the arena beside the part first).
    pub(super) stencil_part_filled: u64,
    /// `alias_stencil_expand_cover <name>`: an in-place stencil decompress draw (STENCIL_COMPRESS_DISABLE, no write) over a tracked stencil plane whose
    /// cover was not proven, by the `coverproof` name; the layers stay unknown (ALIAS-09-tiled).
    pub(super) stencil_expand_why: Named8,
}

/// Counts by name: the first 8 distinct names and their counts, and the count of the rest (never a silent drop).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Named8 {
    slots: [(&'static str, u64); 8],
    more: u64,
}

impl Named8 {
    pub(super) fn note(&mut self, name: &'static str) {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.1 != 0 && s.0 == name) {
            slot.1 += 1;
        } else if let Some(slot) = self.slots.iter_mut().find(|s| s.1 == 0) {
            *slot = (name, 1);
        } else {
            self.more += 1;
        }
    }

    fn push(&self, line: &mut String, label: &str) {
        for (name, n) in self.slots.iter().filter(|s| s.1 != 0) {
            line.push_str(&format!("; {label} {name}: {n}"));
        }
        if self.more != 0 {
            line.push_str(&format!("; {label} +{} more", self.more));
        }
    }

    #[cfg(test)]
    pub(super) fn get(&self, name: &str) -> u64 {
        self.slots.iter().find(|s| s.1 != 0 && s.0 == name).map_or(0, |s| s.1)
    }

    #[cfg(test)]
    pub(super) fn total(&self) -> u64 {
        self.slots.iter().map(|s| s.1).sum::<u64>() + self.more
    }
}

impl Alias3 {
    /// One HTILE word no rule reads (ALIAS-07b): counted by value.
    pub(super) fn note_other_word(&mut self, word: u32) {
        if let Some(slot) = self.htile_other.iter_mut().find(|s| s.1 != 0 && s.0 == word) {
            slot.1 += 1;
        } else if let Some(slot) = self.htile_other.iter_mut().find(|s| s.1 == 0) {
            *slot = (word, 1);
        } else {
            self.htile_other_more += 1;
        }
    }

    pub(super) fn push_line(&self, line: &mut String) {
        for (name, n) in [
            ("alias_htile_words_by_db", self.htile_by_db), ("alias_htile_words_varying", self.htile_varying),
            ("alias_dcc_bytes_over_partner", self.dcc_over_partner), ("alias_dcc_extent_unproven", self.dcc_extent_unproven),
            ("alias_metadata_written", self.metadata_written), ("alias_dcc_buffer_write", self.dcc_buffer_write),
            ("alias_dcc_skipped_write", self.dcc_skipped_write), ("alias_dcc_unknown_write", self.dcc_unknown_write),
            ("alias_stencil_plane_kept", self.stencil_plane_kept), ("alias_stencil_owed", self.stencil_owed),
            ("alias_stencil_written_back", self.stencil_written_back), ("alias_stencil_filled", self.stencil_filled),
            ("alias_stencil_part_layer", self.stencil_part_layer),
            ("alias_htile_word_lifted", self.htile_plain_lifted), ("alias_htile_word_part_cleared", self.htile_part_cleared),
            ("alias_htile_word_owed", self.htile_word_owed),
            ("alias_htile_word_compressed", self.htile_word_compressed), ("alias_htile_zrange_narrow", self.htile_zrange_narrow),
            ("alias_htile_pretest_set", self.htile_pretest_set), ("alias_stencil_htile_state", self.stencil_htile_state),
            ("alias_stencil_part_served", self.stencil_part_served), ("alias_stencil_part_filled", self.stencil_part_filled),
        ] {
            if n != 0 {
                line.push_str(&format!("; {name}: {n}"));
            }
        }
        for (word, n) in self.htile_other.iter().filter(|s| s.1 != 0) {
            line.push_str(&format!("; alias_htile_word_other {word:#010x}: {n}"));
        }
        for (why, n) in super::alias::ps_word_refusals().iter().zip(self.ps_word_refused) {
            if n != 0 {
                line.push_str(&format!("; alias_htile_word_not_proven_{why}: {n}"));
            }
        }
        self.ps_cover_why.push(line, "alias_htile_word_cover_unproven");
        self.image_fill_why.push(line, "alias_image_fill_refused");
        self.stencil_expand_why.push(line, "alias_stencil_expand_cover");
        for (why, n) in super::alias::htile_partial_refusals().iter().zip(self.htile_partial_refused) {
            if n != 0 {
                line.push_str(&format!("; alias_htile_partial_{why}: {n}"));
            }
        }
        if self.htile_partial_rects != 0 {
            line.push_str(&format!("; alias_htile_partial_rects: {}", self.htile_partial_rects));
        }
        if self.htile_other_more != 0 {
            line.push_str(&format!("; alias_htile_word_other +{} more", self.htile_other_more));
        }
        for f in crate::gpu::native_frame::dccextent::DccField::ALL {
            let n = self.dcc_extent_by_field[f as usize];
            if n != 0 {
                line.push_str(&format!("; alias_dcc_extent_unproven_{}: {n}", f.name()));
            }
        }
    }
}

impl Refill {
    #[cfg(test)]
    pub(super) fn assert_cold(&self) {
        let Self { stale, index: Index { epoch: index_epoch, spans, reach },
            counts, alias_counts, alias_part_unproven, alias_compressed_plain, alias_layout_refused, aux_exempt, alias_reshape, reshape_synced, reshape_why, alias3, sync_for, refill_sync, watch, stencil, epoch, slots, armed, armed_volume, skip } = self;
        assert_eq!(*alias_counts, [0; 3]);
        assert_eq!(*alias_part_unproven, 0);
        assert_eq!((*alias_compressed_plain, *alias_layout_refused), (0, 0));
        assert_eq!(*alias3, Alias3::default());
        assert!(sync_for.is_none() && refill_sync.is_none() && reshape_synced.is_none() && aux_exempt.is_none());
        assert_eq!(*alias_reshape, [0; 2]);
        assert_eq!((stale.capacity(), spans.capacity(), reach.capacity()), (0, 0, 0));
        assert_eq!(*counts, [0; 5]);
        assert!(index_epoch.is_none() && watch.is_none() && slots.get().is_none() && stencil.is_empty());
        assert_eq!((*epoch, armed.capacity(), skip.capacity()), (0, 0, 0));
        assert!(armed_volume.is_none());
    }

    pub(super) fn is_idle(&self) -> bool {
        self.stale.is_empty() && self.stencil.is_empty()
    }

    #[cfg(test)]
    pub(super) fn record(&self, base: u64) -> Option<&Record> {
        self.stale.get(&base)
    }

    /// A new frame: the counts start again. The marks stay: the arena holds the bytes of a write until a cell is refilled, wholly cleared,
    /// or its image replaced or destroyed (`NativeImages::refill_prune`), whichever frame reads it next. (A frame that has changed the
    /// memory under an image makes the image stale and the store makes it again from the arena, which drops its marks.)
    pub(super) fn new_frame(&mut self) {
        self.counts = [0; 5];
        self.alias_counts = [0; 3];
        self.alias_part_unproven = 0;
        self.alias_compressed_plain = 0;
        self.alias_layout_refused = 0;
        self.alias_reshape = [0; 2];
        self.reshape_why = None;
        self.alias3 = Alias3::default();
        self.watch = None;
    }

    /// The frame's census line, for the census tool.
    pub(super) fn line(&self) -> String {
        let mut line = format!(
            "image_refills: {} cells marked ({} of compressed surfaces, refused where used), {} cells refilled ({} bytes), {} layers synced first",
            self.counts[0], self.counts[4], self.counts[1], self.counts[2], self.counts[3]
        );
        if self.alias_counts != [0; 3] {
            line.push_str(&format!("; alias handoffs: {} cells owed, {} served from the writer's bytes, {} kept as unproven", self.alias_counts[0], self.alias_counts[1], self.alias_counts[2]));
        }
        if self.alias_part_unproven != 0 {
            line.push_str(&format!("; alias_part_write_over_unproven: {}", self.alias_part_unproven));
        }
        if self.alias_compressed_plain != 0 {
            line.push_str(&format!("; alias_compressed_partner_as_plain: {}", self.alias_compressed_plain));
        }
        if self.alias_layout_refused != 0 {
            line.push_str(&format!("; alias_partner_layout_refused: {}", self.alias_layout_refused));
        }
        if self.alias_reshape != [0; 2] {
            line.push_str(&format!("; alias_reshape_synced: {}; alias_reshape_unsynced: {} ({})", self.alias_reshape[0], self.alias_reshape[1], self.reshape_why.unwrap_or("-")));
        }
        self.alias3.push_line(&mut line);
        line
    }
}

/// What a texture or storage use asks of the store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TextureUse {
    /// The cells of a view: base, levels (first, last), layers (first, count).
    Cells(u64, (u32, u32), (u32, u32)),
    /// The stencil plane of a depth image, by the plane's own T# base.
    Plane(u64),
}

/// How one cell's bytes reach the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    /// The arena's device copy holds them (recorded device work wrote them): the detile kernel, then a buffer-to-image copy.
    Device,
    /// The CPU view holds them (the frame-start bytes and the CP writes walked): the CPU detile, then a buffer-to-image copy.
    Cpu,
}

/// One cell to serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cell {
    pub(super) level: u32,
    pub(super) layer: u32,
    /// The cell's bytes inside its layer: `[lo, hi)`.
    pub(super) window: (u64, u64),
    pub(super) route: Route,
}

/// What a use of an image view owes: the layers whose own newer bytes go to the arena first, and the cells to refill.
#[derive(Debug, Default)]
pub(super) struct Plan {
    alias_only_sync: bool,
    ordered_alias: Option<Box<super::alias::OrderedAliasTransfer>>,
    fill_image: Option<vk::Image>,
    pub(super) sync: Vec<GuestRange>,
    pub(super) cells: Vec<Cell>,
}

pub(super) const REFILL_NEWER_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.gpu_written_newer",
    part: "0|1", prerequisite: "cell range and write stamp", ..w::HOST_STAGING_ROW
};

pub(super) const REFILL_HOME_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.refill.cpu_or_gpu_route", part: "0", prerequisite: "cell range", ..REFILL_NEWER_ROW
};

#[inline(always)]
fn decide_newer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, range: GuestRange, stamp: u64,
) -> bool {
    if arena.gpu_written_newer(range, stamp) {
        rdna::decide!(P, evaluation, "image.refill.newer.arena", true)
    } else {
        rdna::decide!(P, evaluation, "image.refill.newer.needs_sync_check", false)
    }
}

#[inline(always)]
fn take_newer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, range: GuestRange, stamp: u64,
) -> bool {
    let newer = decide_newer(evaluation, arena, range, stamp);
    rdna::consume_decision!(P, evaluation, "image.refill.newer.consume", newer)
}

#[inline(always)]
fn decide_refill_home<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, range: GuestRange,
) -> Route {
    if arena.gpu_written(range) {
        rdna::decide!(P, evaluation, "image.refill.home.device", Route::Device)
    } else {
        rdna::decide!(P, evaluation, "image.refill.home.cpu", Route::Cpu)
    }
}

#[inline(always)]
fn take_refill_home<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, range: GuestRange,
) -> Route {
    let route = decide_refill_home(evaluation, arena, range);
    rdna::consume_decision!(P, evaluation, "image.refill.home.consume", route)
}

/// The aspect the held image's writes are recorded under: depth when it has a depth plane, else the held aspect.
fn held_aspect(e: &Entry) -> vk::ImageAspectFlags {
    if e.aspect.contains(vk::ImageAspectFlags::DEPTH) { vk::ImageAspectFlags::DEPTH } else { e.aspect }
}

/// Every kind of resource the bytes of one refill cell can come from, as read positions for the one executed-write log:
/// the arena buffer, and the held image's own resident version of this (level, layer) cell. Replay only; live asks nothing.
fn cell_sources(e: &Entry, level: u32, layer: u32) -> [ReadVersion; 2] {
    let image = ImageVersion { incarnation: e.image.as_raw(), aspect: held_aspect(e).as_raw(), mip: level, layer, home: Home::Resident };
    [ReadVersion::Ordered(Resource::Buffer), ReadVersion::Ordered(Resource::Image(image))]
}

pub(super) const REFILL_SYNC_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.refill.sync_requirement", part: "0|1",
    prerequisite: "newer held image can own bytes", ..REFILL_NEWER_ROW
};

pub(super) const REFILL_CURRENT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::observe_refill_view", check: "image.refill.route",
    part: "0", prerequisite: "matching refill debt and image", ..w::HOST_STAGING_ROW
};

#[derive(Clone, Copy)]
enum CurrentDebt {
    Missing,
    Held,
    Retire,
    Retarget(u64),
}

#[inline(always)]
fn decide_current_debt<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, record: Option<&Record>,
    surface: impl FnOnce() -> Option<&'a Entry>, grown: u64,
) -> CurrentDebt {
    let Some((record, surface)) = record.and_then(|record| surface().map(|surface| (record, surface))) else {
        return rdna::decide!(P, evaluation, "image.seal.refill.current.debt.missing", CurrentDebt::Missing);
    };
    let image = surface.image.as_raw();
    if record.image == image {
        return rdna::decide!(P, evaluation, "image.seal.refill.current.debt.current", CurrentDebt::Held);
    }
    if record.grown == grown || surface.aspect.contains(vk::ImageAspectFlags::DEPTH) {
        return rdna::decide!(P, evaluation, "image.seal.refill.current.debt.stale", CurrentDebt::Retire);
    }
    rdna::decide!(P, evaluation, "image.seal.refill.current.debt.retarget", CurrentDebt::Retarget(image))
}

#[inline(always)]
fn take_current_debt<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, record: Option<&Record>,
    surface: impl FnOnce() -> Option<&'a Entry>, grown: u64,
) -> CurrentDebt {
    let result = decide_current_debt(evaluation, record, surface, grown);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.current.debt.consume", result)
}

pub(super) const REFILL_SAMPLE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::observe_refill_view", check: "image.refill.route",
    part: "1", prerequisite: "write view may owe a refill", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_copy_samples<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, samples: u32, storage: bool) -> bool {
    if samples <= 1 {
        rdna::decide!(P, evaluation, "image.seal.refill.copy.samples.single", true)
    } else if storage {
        // Vulkan, `vkCmdCopyBufferToImage`: the image must have one sample, so the fragment planes of a multisampled colour image are stored by the
        // engine's own kernel (`msaa_image_store`, `OpImageWrite` with the `Sample` operand) into the image's storage view, which the image has
        // where the device offers `shaderStorageImageMultisample` (VUID-VkImageCreateInfo-usage-00968) and the kernels were made
        // (`refill_msaa.rs`).
        rdna::decide!(P, evaluation, "image.seal.refill.copy.samples.multisample_storage", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.refill.copy.samples.multisample", false)
    }
}

#[inline(always)]
pub(super) fn take_copy_samples<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, samples: u32, storage: bool) -> bool {
    let result = decide_copy_samples(evaluation, samples, storage);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.copy.samples.consume", result)
}

/// Whether a refill of the multisampled image of `e` is given by the multisample store kernel for a device that offers `caps`: the image was
/// made with a storage use and the kernels exist (`msaaimg::store_refusal_of`: a depth image has no storage format and a colour image
/// without the use has no kernel route, each named there). False for a one-sample image (its plan is the buffer-to-image copy).
pub(super) fn msaa_refill_served(e: &Entry, caps: TransferCaps) -> bool {
    e.samples > 1 && msaaroute::refusal(e, caps, msaaroute::Move::ToImage).is_none()
}

/// The name a refused multisample refill of `e` stops at: the device fact that refuses a D32 plane (`image_refill_depth_range`, `msaaroute`), else the plan's
/// `image_msaa_copy_unserved` as before.
pub(super) fn msaa_copy_refusal(e: Option<&Entry>, caps: TransferCaps) -> &'static str {
    match e.and_then(|e| msaaroute::refusal(e, caps, msaaroute::Move::ToImage)) {
        Some(why) if why == IMAGE_REFILL_DEPTH_RANGE => why,
        _ => name::IMAGE_MSAA_COPY,
    }
}

pub(super) const CELL_SAMPLE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "2", prerequisite: "owed cells", ..w::HOST_STAGING_ROW
};

pub(super) const REFILL_OVERWRITE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::observe_refill_view", check: "image.refill.route",
    part: "2", prerequisite: "overwrite proof for the cell", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_overwrite<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, skip: &[(u64, u32, u32)], cell: (u64, u32, u32)) -> bool {
    if skip.contains(&cell) {
        rdna::decide!(P, evaluation, "image.seal.refill.overwrite.covered", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.refill.overwrite.uncovered", false)
    }
}

#[inline(always)]
pub(super) fn take_overwrite<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, skip: &[(u64, u32, u32)], cell: (u64, u32, u32)) -> bool {
    let result = decide_overwrite(evaluation, skip, cell);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.overwrite.consume", result)
}

pub(super) const REFILL_PLAN_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::observe_refill_view", check: "image.refill.route",
    part: "3", prerequisite: "view and refill-plan route", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_plan_route<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, plan: Result<Option<Plan>, &'static str>) -> Result<Option<Plan>, &'static str> {
    match plan {
        Ok(Some(plan)) => rdna::decide!(P, evaluation, "image.seal.refill.plan.route.planned", Ok(Some(plan))),
        Ok(None) => rdna::decide!(P, evaluation, "image.seal.refill.plan.route.empty", Ok(None)),
        Err(why) => rdna::decide!(P, evaluation, "image.seal.refill.plan.route.refused", Err(why)),
    }
}

#[inline(always)]
fn take_plan_route<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, plan: Result<Option<Plan>, &'static str>) -> Result<Option<Plan>, &'static str> {
    let result = decide_plan_route(evaluation, plan);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.plan.route.consume", result)
}

#[inline(always)]
fn with_refill_evaluation<const SEAL: bool, D: ImageDiagnostics, T>(
    diagnostics: &D, row: rdna::seal::RowKey<'static>, premise: &'static str,
    on: impl FnOnce(&mut Evaluation<'_, rdna::seal::On>) -> T, off: impl FnOnce() -> T,
) -> T {
    if SEAL {
        w::with_image_evaluation(diagnostics, row, premise, on, off)
    } else {
        off()
    }
}

pub(super) const CELL_LEDGER_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "0", prerequisite: "live refill row and surface", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_ledger<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, record: Option<&'a Record>, surface: Option<&'a Entry>) -> Option<(&'a Record, &'a Entry)> {
    match (record, surface) {
        (Some(record), Some(surface)) => rdna::decide!(P, evaluation, "image.seal.refill.ledger.ready", Some((record, surface))),
        _ => rdna::decide!(P, evaluation, "image.seal.refill.ledger.missing", None),
    }
}

#[inline(always)]
pub(super) fn take_ledger<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, record: Option<&'a Record>, surface: Option<&'a Entry>) -> Option<(&'a Record, &'a Entry)> {
    let result = decide_ledger(evaluation, record, surface);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.ledger.consume", result)
}

pub(super) const CELL_INTERSECT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "1", prerequisite: "intersection with requested mips and layers", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_intersect<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, record: &Record, surface: &Entry, levels: (u32, u32), layers: (u32, u32)) -> Option<Vec<(u32, u32)>> {
    let (layer_count, level_count) = (if surface.volume { 1 } else { surface.layers.max(1) }, surface.levels.max(1));
    let (l_lo, l_hi) = (levels.0.min(level_count - 1), levels.1.min(level_count - 1).max(levels.0.min(level_count - 1)));
    let (y_lo, y_hi) = (layers.0.min(layer_count - 1), layers.0.saturating_add(layers.1.max(1)).min(layer_count));
    let mut want = Vec::new();
    for y in y_lo..y_hi {
        for l in l_lo..=l_hi {
            if record.all || record.cells.contains(&(l, y)) {
                want.push((l, y));
            }
        }
    }
    if want.is_empty() {
        rdna::decide!(P, evaluation, "image.seal.refill.intersect.clear", None)
    } else {
        rdna::decide!(P, evaluation, "image.seal.refill.intersect.owed", Some(want))
    }
}

#[inline(always)]
pub(super) fn take_intersect<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, record: &Record, surface: &Entry, levels: (u32, u32), layers: (u32, u32)) -> Option<Vec<(u32, u32)>> {
    let result = decide_intersect(evaluation, record, surface, levels, layers);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.intersect.consume", result)
}

pub(super) const CELL_OWED_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "3", prerequisite: "per-cell overwrite proof", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_after_overwrite<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, want: &[(u32, u32)]) -> bool {
    if !want.is_empty() {
        rdna::decide!(P, evaluation, "image.seal.refill.after.overwrite.still_owed", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.refill.after.overwrite.all_covered", false)
    }
}

#[inline(always)]
pub(super) fn take_after_overwrite<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, want: &[(u32, u32)]) -> bool {
    let result = decide_after_overwrite(evaluation, want);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.after.overwrite.consume", result)
}

pub(super) const CELL_PLANE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "4", prerequisite: "required depth plane identity", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_depth_plane<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, surface: &Entry, levels: (u32, u32), layers: (u32, u32)) -> Result<depth_layout::PlaneLayout, &'static str> {
    let proof = levels.1.checked_sub(levels.0).and_then(|d| d.checked_add(1)).ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED)
        .and_then(|count| surface.checked_plane(DsPlane::Depth, surface.image, (levels.0, count), layers));
    match proof {
        Ok(plane) => rdna::decide!(P, evaluation, "image.seal.refill.depth.plane.matched", Ok(plane)),
        Err(why) => rdna::decide!(P, evaluation, "image.seal.refill.depth.plane.refused", Err(why)),
    }
}

#[inline(always)]
pub(super) fn take_depth_plane<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, surface: &Entry, levels: (u32, u32), layers: (u32, u32)) -> Result<depth_layout::PlaneLayout, &'static str> {
    let result = decide_depth_plane(evaluation, surface, levels, layers);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.depth.plane.consume", result)
}

pub(super) const CELL_COMPRESSION_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "5", prerequisite: "surface guest compression state", ..w::HOST_STAGING_ROW
};

/// A compressed surface (DCC or HTILE, `Entry::compressed`) is refilled only when every cell wanted is owed by an alias debt alone
/// (`alias_plain`, ALIAS-12). An alias debt is not game bytes: the bytes it owes are the writer's plain image written back to the arena
/// (`sync_to_arena_of`) and the partner's own plain image outside the writer's spans (`guestsync.rs`, the compressed-as-plain rule), so there
/// is no compressed word of unknown provenance in them. Vulkan, "Memory Aliasing" (resources, `VK_IMAGE_LAYOUT_UNDEFINED` after a write
/// through another alias): the contents of the other alias are undefined, so no result is defined that keeps the surface's compressed state;
/// RADV puts DCC to DCC_UNCOMPRESSED (or a clear code) on that transition (`radv_cmd_buffer.c`, "Fully expanded mode"). The engine keeps no
/// compression, so the plain bytes are the best-evidence answer (G391), counted `alias_compressed_partner_as_plain`. A compressed cell the
/// arena also owes from a buffer, CP, DMA or fill write may hold compressed words and stays refused.
#[inline(always)]
fn decide_guest_compression<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, surface: &Entry, alias_plain: bool) -> bool {
    if !surface.compressed() {
        rdna::decide!(P, evaluation, "image.seal.refill.guest.compression.plain", true)
    } else if alias_plain {
        rdna::decide!(P, evaluation, "image.seal.refill.guest.compression.alias_plain", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.refill.guest.compression.compressed", false)
    }
}

#[inline(always)]
pub(super) fn take_guest_compression<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, surface: &Entry, alias_plain: bool) -> bool {
    let result = decide_guest_compression(evaluation, surface, alias_plain);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.guest.compression.consume", result)
}

pub(super) const CELL_LAYOUT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "6", prerequisite: "layout, range and slice known", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_layout<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, surface: &'a Entry) -> Option<(&'a NativeLayout, u64, u64)> {
    match (&surface.layout, surface.range, surface.slice) {
        (Ok(layout), Some((lo, _)), Some(slice)) => rdna::decide!(P, evaluation, "image.seal.refill.layout.ready", Some((layout, lo, slice))),
        _ => rdna::decide!(P, evaluation, "image.seal.refill.layout.missing", None),
    }
}

#[inline(always)]
pub(super) fn take_layout<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, surface: &'a Entry) -> Option<(&'a NativeLayout, u64, u64)> {
    let result = decide_layout(evaluation, surface);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.layout.consume", result)
}

pub(super) const CELL_STRIDE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "7", prerequisite: "slice stride and volume mip", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_stride<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, slice: u64, layout: &NativeLayout, volume: bool, want: &[(u32, u32)]) -> bool {
    if slice != 0 && slice == layout.slice_size && (!volume || want.iter().all(|&(l, _)| l == 0)) {
        rdna::decide!(P, evaluation, "image.seal.refill.stride.supported", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.refill.stride.refused", false)
    }
}

#[inline(always)]
pub(super) fn take_stride<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, slice: u64, layout: &NativeLayout, volume: bool, want: &[(u32, u32)]) -> bool {
    let result = decide_stride(evaluation, slice, layout, volume, want);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.stride.consume", result)
}

pub(super) const CELL_DEPTH_FORMAT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "8", prerequisite: "depth format and transfer offer", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_depth_format<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, format: vk::Format, elem_log2: u32, caps: TransferCaps) -> Option<&'static str> {
    if !vkformat::is_depth_stencil(format) {
        return rdna::decide!(P, evaluation, "image.seal.refill.depth.format.color", None);
    }
    match depth_aspect_texel(format) {
        None => rdna::decide!(P, evaluation, "image.seal.refill.depth.format.packing", Some(IMAGE_REFILL_DEPTH_PACKING)),
        Some(t) if t != 1 << elem_log2 => rdna::decide!(P, evaluation, "image.seal.refill.depth.format.mismatch", Some(IMAGE_REFILL_DEPTH_PACKING)),
        Some(4) if !caps.depth_range_unrestricted => rdna::decide!(P, evaluation, "image.seal.refill.depth.format.range", Some(IMAGE_REFILL_DEPTH_RANGE)),
        Some(_) => rdna::decide!(P, evaluation, "image.seal.refill.depth.format.depth", None),
    }
}

#[inline(always)]
pub(super) fn take_depth_format<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, format: vk::Format, elem_log2: u32, caps: TransferCaps) -> Option<&'static str> {
    let result = decide_depth_format(evaluation, format, elem_log2, caps);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.depth.format.consume", result)
}

pub(super) const CELL_COLOR_FORMAT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "9", prerequisite: "colour format texel size", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_color_format<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, format: vk::Format, elem_log2: u32) -> bool {
    if vkformat::is_depth_stencil(format)
        || format_table::aspect_bytes(format, vk::ImageAspectFlags::COLOR).map(u64::from) == Some(1u64 << elem_log2) {
        rdna::decide!(P, evaluation, "image.seal.refill.color.format.supported", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.refill.color.format.refused", false)
    }
}

#[inline(always)]
pub(super) fn take_color_format<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, format: vk::Format, elem_log2: u32) -> bool {
    let result = decide_color_format(evaluation, format, elem_log2);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.color.format.consume", result)
}

pub(super) const CELL_REACH_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "10", prerequisite: "one level and layer", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_reach<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, surface: &Entry, level: u32, layer: u32, layer_base: u64, slice: u64) -> Option<(u64, u64)> {
    match surface.reach(Some((level, level, (layer, 1)))) {
        Reach::Spans(s) if s.len() == 1 && s[0].0 >= layer_base && s[0].1 <= layer_base + slice && s[0].0 < s[0].1 => {
            rdna::decide!(P, evaluation, "image.seal.refill.reach.window", Some((s[0].0 - layer_base, s[0].1 - layer_base)))
        }
        _ => None,
    }
}

#[inline(always)]
pub(super) fn take_reach<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, surface: &Entry, level: u32, layer: u32, layer_base: u64, slice: u64) -> Option<(u64, u64)> {
    let result = decide_reach(evaluation, surface, level, layer, layer_base, slice);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.reach.consume", result)
}

pub(super) const CELL_DETILE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/refill.rs::refill_plan_with", check: "image.refill.cell",
    part: "11", prerequisite: "device-written source", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_detile_offer<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, available: &dyn Fn() -> bool) -> bool {
    if available() {
        rdna::decide!(P, evaluation, "image.seal.refill.detile.offer.offered", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.refill.detile.offer.unavailable", false)
    }
}

#[inline(always)]
pub(super) fn take_detile_offer<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, available: &dyn Fn() -> bool) -> bool {
    let result = decide_detile_offer(evaluation, available);
    rdna::consume_decision!(P, evaluation, "image.seal.refill.detile.offer.consume", result)
}

// The rules of the refill plan in the order `refill_plan_with` asks them (run-all report names, not seal branch ids).
const RULE_MULTISAMPLE: &str = "refill:multisample";
const RULE_DEPTH_LAYOUT: &str = "refill:depth_plane";
const RULE_COMPRESSED: &str = "refill:guest_compression";
const RULE_LAYOUT: &str = "refill:layout";
const RULE_STRIDE: &str = "refill:slice_stride";
const RULE_DEPTH_FORMAT: &str = "refill:depth_format";
const RULE_COLOR_FORMAT: &str = "refill:colour_format";
const RULE_REACH: &str = "refill:cell_reach";
const RULE_ROUTE: &str = "refill:cell_route";
const RULE_DETILE: &str = "refill:device_detile";
const RULE_SYNC: &str = "refill:layer_sync";
const RULES: [&str; 11] = [RULE_MULTISAMPLE, RULE_DEPTH_LAYOUT, RULE_COMPRESSED, RULE_LAYOUT, RULE_STRIDE, RULE_DEPTH_FORMAT,
    RULE_COLOR_FORMAT, RULE_REACH, RULE_ROUTE, RULE_DETILE, RULE_SYNC];

/// Where the plan stopped: a rule of the whole view, of one cell (level, layer), or of one layer's sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StopAt {
    Plan,
    Cell(u32, u32),
    Layer(u32),
}

/// The native stop of a refill plan: its rule and where.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stop {
    pub(super) rule: &'static str,
    pub(super) at: StopAt,
}

/// What the one refill plan asks outside the store: the device detile offer and a layer's sync requirement, and where it stopped.
/// `NativeAsk` (live and strict) asks the device and keeps nothing (zero-sized, every method inlines away); `ObservedAsk` (run-all)
/// answers from what was observed, does no device work and keeps the stop for the research pass.
pub(super) trait RefillAsk {
    /// Whether the device detile kernel can run (`native`: the device's own answer).
    fn detile(&self, native: &dyn Fn() -> bool) -> bool;
    /// Run-all's evidence when a layer's sync is observed instead of planned on the device.
    fn observed_sync(&mut self) -> Option<&mut Evidence>;
    /// The plan stops at `rule` (called just before the refusal returns).
    fn stopped(&mut self, rule: &'static str, at: StopAt);
}

pub(super) struct NativeAsk;

impl RefillAsk for NativeAsk {
    #[inline(always)]
    fn detile(&self, native: &dyn Fn() -> bool) -> bool {
        native()
    }

    #[inline(always)]
    fn observed_sync(&mut self) -> Option<&mut Evidence> {
        None
    }

    #[inline(always)]
    fn stopped(&mut self, _: &'static str, _: StopAt) {}
}

/// Run-all's answers: the detile offer the real recording already obtained (`gpudetile::observed_available`; unknown: the plan stops and
/// the cell waits for the recording, never guessed) and the guest sync observer for a layer.
pub(super) struct ObservedAsk<'e> {
    pub(super) evidence: &'e mut Evidence,
    /// Asked only when a cell's route needs the device (`gpudetile::observed_available`).
    pub(super) offer: std::cell::OnceCell<Option<bool>>,
    pub(super) stop: Option<Stop>,
    pub(super) pending: bool,
}

impl RefillAsk for ObservedAsk<'_> {
    fn detile(&self, _: &dyn Fn() -> bool) -> bool {
        *self.offer.get_or_init(super::gpudetile::observed_available) == Some(true)
    }

    fn observed_sync(&mut self) -> Option<&mut Evidence> {
        Some(self.evidence)
    }

    fn stopped(&mut self, rule: &'static str, at: StopAt) {
        self.pending = rule == RULE_DETILE && self.offer.get().copied().flatten().is_none();
        self.stop = Some(Stop { rule, at });
    }
}

/// The refusal of a refill of an image the device holds in another format than the guest's depth (`DepthLayout::conv`): the packing refusal where the
/// word-map kernel is wanted and absent (`depth_formats::transfer_refusal`).
fn held_refusal(e: &Entry) -> Option<&'static str> {
    e.depth_layout.and_then(|d| depth_formats::transfer_refusal(d.conv, false))
}

/// The transfer caps a refill of `e` is planned with. An image held as a float from the guest's 24-bit or 16-bit words (covdbz4, covdbz5) is given
/// floats in [0, 1] by the conversion, so the copy needs no `VK_EXT_depth_range_unrestricted`.
fn plan_caps(e: &Entry, caps: TransferCaps) -> TransferCaps {
    if e.depth_layout.is_some_and(|d| d.conv.word_mapped()) { TransferCaps { depth_range_unrestricted: true, ..caps } } else { caps }
}

/// The format a refill of `e` is planned against: its own, or the guest's where the held texels are wider than the guest's (`depth_formats::plan_format`).
fn plan_format(e: &Entry) -> vk::Format {
    depth_formats::plan_format(e.format, e.depth_layout.map_or(DepthConv::Exact, |d| d.conv))
}

/// The refusal for refilling a cell of an image of `format`, whose layout's element is `1 << elem_log2` bytes, on a device that
/// offers `caps`: Vulkan, "Copying Data Between Buffers and Images": "If any region accesses a depth aspect in dstImage and the
/// VK_EXT_depth_range_unrestricted extension is not enabled, values copied from srcBuffer outside of the range [0,1] will be written as
/// poison". 16-bit unorm depth lies in [0, 1] whatever the bits. A packing `depth_aspect_texel` does not give (24 bit) or one whose
/// texel is not the layout's element has no buffer copy of its plane. None: the cell can be refilled.
pub(super) fn depth_refusal(format: vk::Format, elem_log2: u32, caps: TransferCaps) -> Option<&'static str> {
    take_depth_format(&mut Evaluation::<SealOff>::off(), format, elem_log2, caps)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The surfaces (by base) whose guest range meets `[a, b)`, from the index built again when a surface came, went or grew.
    pub(super) fn refill_over(&mut self, a: u64, b: u64) -> Vec<u64> {
        let epoch = self.guest_reads.surf_epoch.wrapping_add(self.contents.grown.wrapping_mul(1 << 32));
        if self.refills.refill.index.epoch != Some(epoch) {
            let mut spans: Vec<(u64, u64, u64)> = self.active.surfaces.iter().flat_map(|(base, e)| {
                e.range.into_iter().chain(e.metadata_range()).map(|(lo, len)| (lo, lo.saturating_add(len), *base))
            }).collect();
            spans.sort_unstable();
            let mut m = 0u64;
            let reach: Vec<u64> = spans.iter().map(|s| {
                m = m.max(s.1);
                m
            }).collect();
            self.refills.refill.index = Index { epoch: Some(epoch), spans, reach };
        }
        let h = &self.refills.refill.index;
        let mut out = Vec::new();
        let mut i = h.spans.partition_point(|s| s.0 < b);
        while i > 0 && h.reach[i - 1] > a {
            i -= 1;
            if h.spans[i].1 > a {
                out.push(h.spans[i].2);
            }
        }
        out
    }

    /// A recorded buffer, CP, DMA or fill write of `r` (`ImageStore::memory_written`): the (level, layer) cells of every surface it
    /// meets hold older bytes than the arena. A surface whose cells its layout does not give is marked whole. A surface with DCC or
    /// HTILE (`Entry::metadata`) is marked like any other: its data bytes are not its texels (the console's compressor made them, and a
    /// native engine does not decode it; mem-0051, mem-0052), so a use of a marked cell cannot be served and is refused by
    /// `image_guest_bytes_compressed` (`refill_plan`), and the draw lane's group that holds the surface ends at its next joining draw
    /// (`refill_owed`) so the resolve decides again. Before this mark a write over such a surface after its group began was neither
    /// refilled nor refused. A write over memory no surface holds marks nothing. Cost: see the module text; a compressed surface costs
    /// the same as any other (one lookup, one pass over its cells inside the write's reach).
    pub(super) fn refill_mark(&mut self, r: GuestRange) {
        if r.len == 0 {
            return;
        }
        let end = r.base.saturating_add(r.len);
        let grown = self.contents.grown;
        // A recorded write of unknown extent over a stencil layer another surface's write owes the image: the layer is no longer proven to be that surface's bytes,
        // so the debt is given up and the layer keeps today's mark (`images/alias/stencil.rs`). Nothing while no layer is owed.
        if !self.refills.refill.stale.is_empty() {
            let owing: Vec<u64> = self.refills.refill.stale.iter().filter(|(_, rec)| !rec.stencil.is_empty()).map(|(b, _)| *b).collect();
            for b in owing {
                let hit = self.stencil_owed_spans_meeting(b, &[(r.base, end)]);
                if !hit.is_empty() {
                    self.alias_forfeit(b, &hit);
                }
            }
        }
        let mut marked = self.refill_mark_stencil(r);
        let mut bases = self.refill_over(r.base, end);
        if bases.len() > 1 {
            bases.sort_unstable();
            bases.dedup();
        }
        let mut forfeits: Vec<(u64, Vec<(u64, u64)>)> = Vec::new();
        for base in bases {
            let Some(e) = self.active.surfaces.get(&base) else { continue };
            let compressed = e.compressed();
            // A fast-cleared surface shows its clear whatever its data bytes hold: the write is not owed to it (`metastate.rs`, ALIAS-12).
            if compressed && self.meta_cleared(base) {
                continue;
            }
            let cells = e.cells_meeting(&[(r.base, end)]);
            if cells.as_ref().is_some_and(|c| c.is_empty()) {
                continue;
            }
            let image = e.image.as_raw();
            let rec = self.refills.refill.stale.entry(base).or_insert_with(|| Record::new(image, grown));
            if rec.image != image {
                if rec.grown == grown || e.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                    // The image was made again from the arena: it holds the arena's bytes, not the bytes another surface's write left
                    // that the arena never got (those cells keep today's mark, `alias_forfeit`).
                    let old = std::mem::replace(rec, Record::new(image, grown));
                    if !old.alias.is_empty() {
                        forfeits.push((base, old.alias.iter().map(|s| (s.0, s.1)).collect()));
                    }
                } else {
                    rec.image = image;
                    rec.grown = grown;
                }
            }
            marked = true;
            match cells {
                Some(c) => {
                    self.refills.refill.counts[0] += c.len() as u64;
                    self.refills.refill.counts[4] += if compressed { c.len() as u64 } else { 0 };
                    // A cell the arena now holds newer bytes of is owed by that write too.
                    if !rec.alias_only.is_empty() {
                        rec.alias_only.retain(|k| !c.contains(k));
                    }
                    rec.cells.extend(c);
                }
                None => {
                    rec.all = true;
                    rec.alias_only.clear();
                    self.refills.refill.counts[4] += u64::from(compressed);
                }
            }
        }
        for (base, spans) in forfeits {
            self.alias_forfeit(base, &spans);
        }
        self.refills.refill.epoch += u64::from(marked);
    }

    /// Every cell of the surface at `base` (levels, layers).
    fn refill_all_cells(&self, base: u64) -> BTreeSet<(u32, u32)> {
        let Some(e) = self.active.surfaces.get(&base) else { return BTreeSet::new() };
        let layers = if e.volume { 1 } else { e.layers.max(1) };
        (0..layers).flat_map(|y| (0..e.levels.max(1)).map(move |l| (l, y))).collect()
    }

    /// The image at `base` was written whole in the levels `lo..=hi` and `layers` (a clear or a fill of exactly them): those cells
    /// hold the image's bytes, the arena's older ones are not owed.
    pub(super) fn refill_cleared(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        if !self.refills.refill.stale.contains_key(&base) {
            return;
        }
        if self.refills.refill.stale.get(&base).is_some_and(|r| r.all) {
            let all = self.refill_all_cells(base);
            if let Some(r) = self.refills.refill.stale.get_mut(&base) {
                r.all = false;
                r.cells = all;
            }
        }
        let spans: Vec<(u64, u64)> = match self.active.surfaces.get(&base) {
            Some(e) if self.refills.refill.stale.get(&base).is_some_and(|r| !r.alias.is_empty()) => {
                (layers.0..layers.0.saturating_add(layers.1.max(1))).flat_map(|y| (lo..=hi).filter_map(move |l| e.cell_span(l, y))).collect()
            }
            _ => Vec::new(),
        };
        let plane = self.own_stencil_plane(base);
        let Some(rec) = self.refills.refill.stale.get_mut(&base) else { return };
        rec.cells.retain(|&(l, y)| !(l >= lo && l <= hi && y >= layers.0 && y < layers.0.saturating_add(layers.1.max(1))));
        rec.alias_only.retain(|c| rec.cells.contains(c));
        for (a, b) in spans {
            rec.alias_subtract(a, b);
        }
        if rec.cells.is_empty() && rec.stencil.is_empty() && !rec.owes_stencil(plane) {
            self.refills.refill.stale.remove(&base);
        }
    }

    /// A writer of the levels `lo..=hi` and `layers` of the colour surface at `base` was refused or skipped (`refuse_view`). It is newer
    /// than any bytes a buffer, CP, DMA or fill write left the arena over those cells, so the arena no longer owes them: a refill would give
    /// texels from before that writer, and `refill_served` would clear the refused row the read is named by. For a DCC surface the refill
    /// was refused `image_guest_bytes_compressed`, naming the bytes instead of the writer (pm11gi-meta77 L2378, L2383). The refused row
    /// names the read (`read_before_write`) until recorded writes prove the texels again; a later buffer write owes the cells again
    /// (`refill_mark`). A depth or stencil plane keeps its debt (its raw reads and stencil rows are the plane rules'). Cost: one lookup.
    pub(super) fn refill_refused(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        if !self.refills.refill.stale.contains_key(&base)
            || self.active.surfaces.get(&base).is_none_or(|e| e.aspect != vk::ImageAspectFlags::COLOR) {
            return;
        }
        self.refill_cleared(base, lo, hi, layers);
    }

    /// The whole image at `base` was cleared: nothing is owed it.
    pub(super) fn refill_dropped(&mut self, base: u64) {
        self.refills.refill.stale.remove(&base);
    }

    /// The frame's start: a record of an image the store no longer holds is dropped (the image was replaced by one made again from the
    /// arena, which holds the write, or retired and destroyed), and a record of an image grown since is moved to the grown image (its
    /// old layers were carried over). A parked image keeps its record (it comes back as it was). Cost: one pass over the records, none
    /// while nothing is marked.
    pub(super) fn refill_prune(&mut self) {
        // (A plane of a depth image the store no longer holds a stencil plane of is not asked for again.)
        let planes = &self.depth_bindings.stencil_of;
        self.refills.refill.stencil.retain(|p| planes.contains_key(p));
        if self.refills.refill.stale.is_empty() {
            return;
        }
        let grown = self.contents.grown;
        let (surfaces, parked) = (&self.active.surfaces, &self.contents.parked);
        let mut forfeits: Vec<(u64, Vec<(u64, u64)>)> = Vec::new();
        self.refills.refill.stale.retain(|base, rec| match surfaces.get(base) {
            Some(e) => {
                let raw = e.image.as_raw();
                if rec.image == raw {
                    rec.grown = grown;
                    true
                } else if rec.grown == grown {
                    // Made again from the arena, which never held the bytes another surface's write left: those cells keep today's mark.
                    if !rec.alias.is_empty() {
                        forfeits.push((*base, rec.alias.iter().map(|s| (s.0, s.1)).collect()));
                    }
                    false
                } else {
                    rec.image = raw;
                    rec.grown = grown;
                    true
                }
            }
            None => parked.get(base).is_some_and(|list| list.iter().any(|p| p.e.image.as_raw() == rec.image)),
        });
        for (base, spans) in forfeits {
            self.alias_forfeit(base, &spans);
        }
    }

    /// G487 carry (unit N21-DC, fixlist L5): the cells of the view `levels` and `layers` (first, count) of the compressed image at `base` are owed bytes the
    /// plan cannot give (`image_guest_bytes_compressed`: the memory over the image holds what a buffer, CP, DMA or fill write or another resource's image
    /// left, and no public source decodes DCC data bytes into this image's texels). The image keeps what it holds, as a Vulkan image does after another alias
    /// wrote its memory (Vulkan, "Memory Aliasing": the contents are undefined until the image is written again, which the game does before it reads the image).
    /// The debt of those cells is dropped (`refill_cleared`, so the next use does not ask again), the cells are counted as an owed read
    /// (`stand_in:image_guest_bytes_compressed_owed` beside `image_guest_bytes_compressed`, the writers as roots: `note_stand_ins`), and the plan's own capped line
    /// (`note_guest_compressed`) has named the first of them. Nothing is recorded and nothing is read from the arena. Only a live carry store asks it (`carrying()`); a
    /// strict replay, the run-all stand-ins and every other use keep the refusal. Cost: one record lookup and one pass over the cells of the view.
    pub(super) fn refill_keep_compressed(&mut self, base: u64, levels: (u32, u32), layers: (u32, u32)) {
        if !self.refills.refill.stale.contains_key(&base) {
            return;
        }
        self.refill_cleared(base, levels.0, levels.1, layers);
        self.stand_note(COMPRESSED_OWED, base, name::IMAGE_GUEST_BYTES_COMPRESSED);
    }

    /// Whether a record of `base` is still of the image the store holds there. An image made again since the marks (retired, replaced,
    /// parked and made anew) was made from the arena's bytes, which hold the write: its record is dropped. An image grown since carried
    /// its old layers over: the record is kept for the new image.
    pub(super) fn refill_will_serve(&self, base: u64) -> bool {
        matches!(take_current_debt(&mut Evaluation::<SealOff>::off(), self.refills.refill.stale.get(&base),
            || self.active.surfaces.get(&base), self.contents.grown), CurrentDebt::Held | CurrentDebt::Retarget(_))
    }

    pub(super) fn refill_carry_growth(&mut self, base: u64, old: vk::Image, new: vk::Image) {
        if let Some(mark) = self.refills.refill.stale.get_mut(&base).filter(|mark| mark.image == old.as_raw()) {
            mark.image = new.as_raw();
            mark.grown = self.contents.grown;
        }
    }

    pub(super) fn refill_current(&mut self, base: u64) -> bool {
        let record = self.refills.refill.stale.get(&base);
        let surface = || self.active.surfaces.get(&base);
        match w::with_image_evaluation(&self.contents.ledger.diagnostics, REFILL_CURRENT_ROW, REFILL_CURRENT_ROW.prerequisite,
            |evaluation| take_current_debt(evaluation, record, surface, self.contents.grown),
            || take_current_debt(&mut Evaluation::<SealOff>::off(), record, surface, self.contents.grown)) {
            CurrentDebt::Missing => false,
            CurrentDebt::Held => true,
            CurrentDebt::Retire => {
                let old = self.refills.refill.stale.remove(&base);
                if let Some(old) = old.filter(|r| !r.alias.is_empty()) {
                    let spans: Vec<(u64, u64)> = old.alias.iter().map(|s| (s.0, s.1)).collect();
                    self.alias_forfeit(base, &spans);
                }
                false
            }
            CurrentDebt::Retarget(image) => {
                if let Some(record) = self.refills.refill.stale.get_mut(&base) {
                    record.image = image;
                    record.grown = self.contents.grown;
                }
                true
            }
        }
    }

    /// The use of the levels `levels.0..=levels.1` and layers `layers.0..layers.0 + layers.1` of the image at `base` (a texture or a storage view
    /// the command reads or writes, a target it renders into): the cells the arena holds newer bytes of are refilled first, recorded
    /// outside any rendering instance. Err: the use is refused by the name of what cannot be given. Cost: see the module text.
    pub(super) fn refill_view(&mut self, io: &mut Io<'_>, base: u64, levels: (u32, u32), layers: (u32, u32)) -> Result<(), &'static str> {
        self.refill_view_for_use(io, base, levels, layers, false)
    }

    #[inline(always)]
    fn refill_view_for_use(&mut self, io: &mut Io<'_>, base: u64, levels: (u32, u32), layers: (u32, u32), write: bool) -> Result<(), &'static str> {
        if self.refills.refill.is_idle() || !self.refill_current(base) {
            return Ok(());
        }
        // The stencil layers other surfaces' writes left (ALIAS-09b) are filled before the image is used.
        self.stencil_refill(io, base)?;
        let caps = self.transfer_caps();
        let planned = match self.refill_plan_at(io.arena, base, levels, layers, caps, &super::gpudetile::available, write, Some(&*io.rec)) {
            // G487 carry (unit N21-DC, L5): the owed cells of a compressed image are not refilled (`refill_keep_compressed`).
            Err(why) if why == name::IMAGE_GUEST_BYTES_COMPRESSED && self.carrying() => {
                self.refill_keep_compressed(base, levels, layers);
                return Ok(());
            }
            other => other?,
        };
        let Some(plan) = planned else { return Ok(()) };
        self.refill_run(io, base, plan)
    }

    #[inline(always)]
    fn refill_view_for_draw<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>,
        io: &mut Io<'_>, base: u64, levels: (u32, u32), layers: (u32, u32), target: Option<(u8, &mut Visit<'_>)>,
    ) -> Result<(), &'static str> {
        if self.refills.refill.is_idle() || !self.refill_current(base) {
            return rdna::decide!(P, evaluation, "draw.target.refill_result.current", Ok(()));
        }
        // The stencil layers other surfaces' writes left (ALIAS-09b) are filled before the target is used; a refusal is the plan's.
        let stencil = self.stencil_refill(io, base);
        let caps = self.transfer_caps();
        let plan = if let Err(why) = stencil {
            Err(why)
        } else if let Some((part, visit)) = target {
            let generation = self.active.surfaces.get(&base).map_or(0, |entry| entry.image.as_raw());
            if let Some(mut plan_evaluation) = visit.resource_evaluation(
                TARGET_PLAN_ROW, "adopted_target_refill", super::target_spec::target_slot(part),
                rdna::seal::Provenance::Exact { facts: "held target, requested subresources, refill ledger and command-time arena" },
                generation, u64::from(caps.depth_range_unrestricted), "draw_target_refill",
            ) {
                self.admit_refill_plan(&mut plan_evaluation, io.arena, base, levels, layers, caps, &super::gpudetile::available, Some(&*io.rec))
            } else {
                self.refill_plan_at(io.arena, base, levels, layers, caps, &super::gpudetile::available, false, Some(&*io.rec))
            }
        } else {
            self.refill_plan_at(io.arena, base, levels, layers, caps, &super::gpudetile::available, false, Some(&*io.rec))
        };
        let plan = match plan {
            Ok(Some(plan)) => plan,
            Ok(None) => return rdna::decide!(P, evaluation, "draw.target.refill_result.no_plan", Ok(())),
            // G487 carry (unit N21-DC, L5): a target whose owed cells are compressed binds as it is, the cells counted (`refill_keep_compressed`).
            Err(why) if why == name::IMAGE_GUEST_BYTES_COMPRESSED && self.carrying() => {
                // (A live carry store keeps no seal evaluation: no decision id is spent on this arm.)
                self.refill_keep_compressed(base, levels, layers);
                return Ok(());
            }
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.refill_result.plan_refused", Err(why)),
        };
        match self.refill_run(io, base, plan) {
            Ok(()) => rdna::decide!(P, evaluation, "draw.target.refill_result.recorded", Ok(())),
            Err(why) => rdna::decide!(P, evaluation, "draw.target.refill_result.recording_refused", Err(why)),
        }
    }

    /// What the use of the view owes (pure: nothing is recorded, nothing is changed). None: no cell of the view is marked. `detile_ok`:
    /// whether the device kernel can run (asked only when a cell needs it).
    pub(super) fn refill_plan(&self, arena: &dyn Arena, base: u64, levels: (u32, u32), layers: (u32, u32), caps: TransferCaps, detile_ok: &dyn Fn() -> bool) -> Result<Option<Plan>, &'static str> {
        self.refill_plan_for_use(arena, base, levels, layers, caps, detile_ok, false)
    }

    #[inline(always)]
    pub(super) fn refill_plan_for_use(
        &self, arena: &dyn Arena, base: u64, levels: (u32, u32), layers: (u32, u32), caps: TransferCaps,
        detile_ok: &dyn Fn() -> bool, write: bool,
    ) -> Result<Option<Plan>, &'static str> {
        self.refill_plan_at(arena, base, levels, layers, caps, detile_ok, write, None)
    }

    #[inline(always)]
    pub(super) fn refill_plan_at(
        &self, arena: &dyn Arena, base: u64, levels: (u32, u32), layers: (u32, u32), caps: TransferCaps,
        detile_ok: &dyn Fn() -> bool, write: bool, recorder: Option<&dyn Recorder>,
    ) -> Result<Option<Plan>, &'static str> {
        let plan = self.refill_plan_with::<true, SealOff, _>(&mut Evaluation::off(), arena, base, levels, layers, caps, detile_ok, &mut NativeAsk, write, recorder, None);
        self.adopt_image_refill_plan(plan)
    }

    #[inline(always)]
    fn adopt_image_refill_plan(&self, plan: Result<Option<Plan>, &'static str>) -> Result<Option<Plan>, &'static str> {
        if !D::WHAT_IF {
            return plan;
        }
        let mut plan = Some(plan);
        let mut adopted = None;
        self.contents.ledger.diagnostics.what_if(|visits| {
            if let Some(mut evaluation) = visits.image_evaluation(REFILL_PLAN_ROW, REFILL_PLAN_ROW.prerequisite) {
                adopted = Some(take_plan_route(&mut evaluation, plan.take().expect("refill plan")));
            }
        });
        adopted.unwrap_or_else(|| plan.expect("unobserved refill plan"))
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame::images) fn admit_refill_plan<P: rdna::seal::EvaluationPolicy>(&self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        arena: &dyn Arena, base: u64, levels: (u32, u32), layers: (u32, u32), caps: TransferCaps, detile_ok: &dyn Fn() -> bool,
        recorder: Option<&dyn Recorder>,
    ) -> Result<Option<Plan>, &'static str> {
        let plan = self.refill_plan_with::<true, P, _>(evaluation, arena, base, levels, layers, caps, detile_ok, &mut NativeAsk, false, recorder, None);
        let plan = rdna::consume_decision!(P, evaluation, "draw.target.refill_plan.admission", plan);
        self.adopt_image_refill_plan(plan)
    }

    pub(super) fn observe_refill_view(&self, arena: &dyn Arena, base: u64, levels: (u32, u32), layers: (u32, u32), write: bool, evidence: &mut Evidence) {
        self.observe_refill_view_with(arena, base, levels, layers, write, evidence, None)
    }

    pub(super) fn observe_refill_view_with(&self, arena: &dyn Arena, base: u64, levels: (u32, u32), layers: (u32, u32), write: bool, evidence: &mut Evidence,
        shadow: Option<(&mut super::super::issue::allwhy::what_if::wifdraw::Visit<'_>, u8)>) {
        use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifimg as w};
        let serve = self.refill_will_serve(base);
        self.contents.ledger.diagnostics.what_if(|v| v.image_shadow(w::REFILL_ROUTE, 0,
            Outcome::Selector { taken: serve, route: "current_refill_debt" }, Some(base), None));
        if !serve {
            if let Some((visit, part)) = shadow {
                visit.check(REFILL_PREFLIGHT, part, Outcome::NotApplicable("no_pending_refill"), Some(base));
            }
            return;
        }
        let caps = self.transfer_caps();
        if write && self.refill_view_owed(base, levels, layers) {
            // The store proof that arms the overwrite exceptions may not have run for this binding.
            // The multisample gate precedes the exception, so it is still decidable.
            let (samples, storage) = self.active.surfaces.get(&base).map_or((1, false), |entry| (entry.samples, msaa_refill_served(entry, caps)));
            if !take_copy_samples(&mut Evaluation::<SealOff>::off(), samples, storage) {
                evidence.failure(msaa_copy_refusal(self.active.surfaces.get(&base), caps));
            }
            return;
        }
        // The one native plan (it stops at its first refusal, as live does); the device offer and the layer syncs are its observed answers
        // (no device work). The rules after a stop are the research pass's (`refill_research`): no effect on the result.
        let mut ask = ObservedAsk { evidence, offer: std::cell::OnceCell::new(), stop: None, pending: false };
        let result = self.refill_plan_with::<false, SealOff, _>(&mut Evaluation::off(), arena, base, levels, layers,
            caps, &|| false, &mut ask, write, None, None);
        let ObservedAsk { evidence, stop, pending, .. } = ask;
        if let Some((visit, part)) = shadow {
            visit.check(REFILL_PREFLIGHT, part, Outcome::Unresolved("target_refill_requires_recording"), Some(base));
        }
        match result {
            Err(name) => {
                let stop = stop.expect("every refill plan refusal names its stop");
                match (pending, stop.at) {
                    // The device offer is not known before the recording obtains it: the cell waits for it, never guessed.
                    (true, StopAt::Cell(level, layer)) => evidence.image_pending(ImageWork::Refill(base, level, layer), ImageCheck::RefillDeviceDetile),
                    _ => evidence.failure(name),
                }
                self.refill_research(base, levels, layers, caps, stop, evidence);
            }
            Ok(Some(plan)) => {
                for cell in &plan.cells {
                    let work = ImageWork::Refill(base, cell.level, cell.layer);
                    evidence.image_pending(work, ImageCheck::RefillSource);
                    evidence.image_pending(work, ImageCheck::RefillStaging);
                    evidence.image_pending(work, ImageCheck::RefillUpload);
                }
            }
            _ => {}
        }
    }

    pub(super) fn observe_texture_refill(&self, arena: &dyn Arena, s: &TextureSpec, write: bool, evidence: &mut Evidence) {
        match self.refill_use_of_spec(s, write) {
            TextureUse::Cells(_, _, _) if self.retirement.live_retire && s.dcc
                && !self.refills.meta.is_empty() && self.refill_will_serve(s.t.base)
                && storage_view_refusal(s, write).is_none() && self.held_dcc_clear(s).is_ok() => {}
            TextureUse::Cells(base, levels, layers) => self.observe_refill_view(arena, base, levels, layers, write, evidence),
            TextureUse::Plane(base) => {
                if self.refills.refill.is_idle() {
                    return;
                }
                let result = self.depth_bindings.stencil_of.get(&base).and_then(|depth| self.active.surfaces.get(depth)).ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)
                    .and_then(|e| e.check_stencil_read(arena, e.image, (0, 1), (0, 1)));
                // The act copies a never-held plane's bytes in first (`serve_never_held_stencil`): the survey agrees (`serves_never_held_stencil`).
                let served = result == Err(name::IMAGE_PLANE_BUFFER_WRITE)
                    && self.depth_bindings.stencil_of.get(&base).is_some_and(|depth| self.serves_never_held_stencil(arena, *depth));
                if let Err(name) = result {
                    if !served {
                        evidence.failure(name);
                    }
                }
            }
        }
    }

    /// Research, run-all only: after the plan's native stop, each later rule's own predicate (the production `take_*` functions, seal off)
    /// over the inputs the plan had read: the held entry, its layout and the transfer offer. A failing rule is a research line (`Evidence::research`,
    /// "<rule name>: after native stop at <rule>"), never a failing rule of the command; a rule whose input exists only past the stop (a cell's arena bytes and so its route,
    /// the device offer that route asks, a layer's sync) is reported "not evaluated: after native stop at <rule>", never guessed. No device
    /// work, no receipts, no witnesses, no effect on the plan. Cost: once per refused run-all refill view, a few comparisons per owed cell.
    fn refill_research(&self, base: u64, levels: (u32, u32), layers: (u32, u32), caps: TransferCaps, stop: Stop, evidence: &mut Evidence) {
        let off = || Evaluation::<SealOff>::off();
        // A research line only: never a failing rule of the command, never a root, never sealed (`Evidence::research`).
        let research = |evidence: &mut Evidence, name: &'static str, cell: Option<(u32, u32)>| {
            let at = cell.map_or_else(String::new, |(level, layer)| format!("mip:{level}:layer:{layer} "));
            evidence.research(format!("{name}: {at}after native stop at {}", stop.rule));
        };
        let unevaluated = |evidence: &mut Evidence, rule: &str| evidence.unevaluated(format!("{rule}: not evaluated: after native stop at {}", stop.rule));
        let index = |rule: &str| RULES.iter().position(|r| *r == rule).expect("refill rule");
        let after = |rule: &str| index(rule) > index(stop.rule);
        let Some((rec, e)) = take_ledger(&mut off(), self.refills.refill.stale.get(&base), self.active.surfaces.get(&base)) else { return };
        let Some(mut want) = take_intersect(&mut off(), rec, e, levels, layers) else { return };
        let skip = &self.refills.refill.skip;
        if !skip.is_empty() {
            want.retain(|&(level, layer)| !take_overwrite(&mut off(), skip, (base, level, layer)));
        }
        // The cells the plan had not reached at its stop.
        let cells: &[(u32, u32)] = match stop.at {
            StopAt::Plan => &want,
            StopAt::Cell(level, layer) => want.iter().position(|&c| c == (level, layer)).map_or(&[][..], |at| &want[at + 1..]),
            StopAt::Layer(_) => &[],
        };
        if after(RULE_DEPTH_LAYOUT) && e.aspect.contains(vk::ImageAspectFlags::DEPTH) {
            if let Err(name) = take_depth_plane(&mut off(), e, levels, layers) {
                research(evidence, name, None);
            }
        }
        if after(RULE_COMPRESSED) && !take_guest_compression(&mut off(), e, e.compressed() && (rec.alias_plain(&want) || self.meta_plain_of(base, e))) {
            self.note_guest_compressed("refill_research_after_stop", base, None);
            research(evidence, name::IMAGE_GUEST_BYTES_COMPRESSED, None);
        }
        let layout = take_layout(&mut off(), e);
        if after(RULE_LAYOUT) && layout.is_none() {
            research(evidence, name::IMAGE_MEMORY_WRITE_NOT_APPLIED, None);
        }
        let mut sliced = None;
        if let Some((layout, lo, slice)) = layout {
            let stride = take_stride(&mut off(), slice, layout, rec.volume_strict(e.volume, &want), &want);
            if after(RULE_STRIDE) && !stride {
                research(evidence, name::IMAGE_MEMORY_WRITE_NOT_APPLIED, None);
            }
            if after(RULE_DEPTH_FORMAT) && let Some(name) = take_depth_format(&mut off(), plan_format(e), layout.elem_log2, plan_caps(e, caps)).or_else(|| held_refusal(e)) {
                research(evidence, name, None);
            }
            if after(RULE_COLOR_FORMAT) && !take_color_format(&mut off(), e.format, layout.elem_log2) {
                research(evidence, name::IMAGE_GUEST_FORMAT, None);
            }
            sliced = stride.then_some((lo, slice));
        } else {
            for rule in [RULE_STRIDE, RULE_DEPTH_FORMAT, RULE_COLOR_FORMAT] {
                if after(rule) { unevaluated(evidence, rule); }
            }
        }
        if !cells.is_empty() {
            match sliced {
                Some((lo, slice)) => for &(level, layer) in cells {
                    if take_reach(&mut off(), e, level, layer, lo + u64::from(layer) * slice, slice).is_none() {
                        research(evidence, name::IMAGE_MEMORY_WRITE_NOT_APPLIED, Some((level, layer)));
                    }
                },
                None => unevaluated(evidence, RULE_REACH),
            }
            unevaluated(evidence, RULE_ROUTE);
            unevaluated(evidence, RULE_DETILE);
        }
        if !matches!(stop.at, StopAt::Layer(_)) && !want.is_empty() || stop.rule == RULE_SYNC {
            unevaluated(evidence, RULE_SYNC);
        }
    }

    /// The refill plan: one code path for live, strict and run-all. It stops at its first refusal; `ask` gives the device offer and the
    /// layer syncs (`NativeAsk`: the device; `ObservedAsk`: what run-all observed) and learns where the plan stopped.
    fn refill_plan_with<const SEAL: bool, P: rdna::seal::EvaluationPolicy, A: RefillAsk>(&self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        arena: &dyn Arena, base: u64, levels: (u32, u32), layers: (u32, u32), caps: TransferCaps,
        detile_ok: &dyn Fn() -> bool, ask: &mut A, write: bool, recorder: Option<&dyn Recorder>, composing: Option<&dcckeys::Compose>) -> Result<Option<Plan>, &'static str> {
        use crate::gpu::native_frame::issue::allwhy::what_if::wifimg as w;
        let Some((rec, e)) = with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_LEDGER_ROW, CELL_LEDGER_ROW.prerequisite,
            |evaluation| take_ledger(evaluation, self.refills.refill.stale.get(&base), self.active.surfaces.get(&base)),
            || take_ledger(&mut Evaluation::<SealOff>::off(), self.refills.refill.stale.get(&base), self.active.surfaces.get(&base))) else {
            return rdna::decide!(P, evaluation, "draw.target.refill_plan.no_record", Ok(None));
        };
        let Some(mut want) = with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_INTERSECT_ROW, CELL_INTERSECT_ROW.prerequisite,
            |evaluation| take_intersect(evaluation, rec, e, levels, layers),
            || take_intersect(&mut Evaluation::<SealOff>::off(), rec, e, levels, layers)) else {
            return rdna::decide!(P, evaluation, "draw.target.refill_plan.no_requested_cell", Ok(None));
        };
        // Vulkan vkCmdCopyBufferToImage requires a one-sample image.
        let sample_row = if SEAL && D::WHAT_IF && write { REFILL_SAMPLE_ROW } else { CELL_SAMPLE_ROW };
        if !with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, sample_row, sample_row.prerequisite,
            |evaluation| take_copy_samples(evaluation, e.samples, msaa_refill_served(e, caps)),
            || take_copy_samples(&mut Evaluation::<SealOff>::off(), e.samples, msaa_refill_served(e, caps))) {
            ask.stopped(RULE_MULTISAMPLE, StopAt::Plan);
            return rdna::decide!(P, evaluation, "draw.target.refill_plan.multisample", Err(msaa_copy_refusal(Some(e), caps)));
        }
        // The cells a dispatch is proven to overwrite whole need no bytes of the arena (`refill_overwrite.rs`).
        if !self.refills.refill.skip.is_empty() {
            let skip = &self.refills.refill.skip;
            want.retain(|&(level, layer)| !with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, REFILL_OVERWRITE_ROW, REFILL_OVERWRITE_ROW.prerequisite,
            |evaluation| take_overwrite(evaluation, skip, (base, level, layer)),
            || take_overwrite(&mut Evaluation::<SealOff>::off(), skip, (base, level, layer))));
            if !with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_OWED_ROW, CELL_OWED_ROW.prerequisite,
            |evaluation| take_after_overwrite(evaluation, &want),
            || take_after_overwrite(&mut Evaluation::<SealOff>::off(), &want)) {
                return rdna::decide!(P, evaluation, "draw.target.refill_plan.overwritten", Ok(None));
            }
        }
        if e.aspect.contains(vk::ImageAspectFlags::DEPTH) {
            let proof = with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_PLANE_ROW, CELL_PLANE_ROW.prerequisite,
            |evaluation| take_depth_plane(evaluation, e, levels, layers),
            || take_depth_plane(&mut Evaluation::<SealOff>::off(), e, levels, layers));
            if let Err(name) = proof {
                ask.stopped(RULE_DEPTH_LAYOUT, StopAt::Plan);
                return rdna::decide!(P, evaluation, "draw.target.refill_plan.depth_layout", Err(name));
            }
        }
        // What the cell's bytes are and where they lie: a layout and a layer stride, or the write cannot be applied. A surface whose compression is on (the
        // frame-start hole `metadata`, or `dcc`, which a proven or saved start does not clear) holds the console's compressed bytes, not texels.
        // This is the write direction (the game's bytes into the image), which stays refused by name: bytes the game wrote over compressed memory
        // are of unknown provenance and the DCC encoding is not public. The read direction (the image's bytes to a buffer reader) is given as plain
        // bytes (`guestsync.rs`, `image_guest_bytes_compressed_as_plain`).
        if composing.is_none() && !with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_COMPRESSION_ROW, CELL_COMPRESSION_ROW.prerequisite,
            |evaluation| take_guest_compression(evaluation, e, e.compressed() && (rec.alias_plain(&want) || self.meta_plain_of(base, e))),
            || take_guest_compression(&mut Evaluation::<SealOff>::off(), e, e.compressed() && (rec.alias_plain(&want) || self.meta_plain_of(base, e)))) {
            self.probe_compressed(arena, base, e, rec, &want, write);
            let cell = want.first().and_then(|&(level, layer)| e.cell_span(level, layer)).map(|(a, z)| GuestRange { base: a, len: z.saturating_sub(a) });
            self.note_guest_compressed("refill_plan_compressed_cell", base, cell);
            ask.stopped(RULE_COMPRESSED, StopAt::Plan);
            return rdna::decide!(P, evaluation, "draw.target.refill_plan.compressed", Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
        }
        let Some((layout, lo, slice)) = with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_LAYOUT_ROW, CELL_LAYOUT_ROW.prerequisite,
            |evaluation| take_layout(evaluation, e),
            || take_layout(&mut Evaluation::<SealOff>::off(), e)) else {
            ask.stopped(RULE_LAYOUT, StopAt::Plan);
            return rdna::decide!(P, evaluation, "draw.target.refill_plan.layout_missing", Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED));
        };
        if !with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_STRIDE_ROW, CELL_STRIDE_ROW.prerequisite,
            |evaluation| take_stride(evaluation, slice, layout, rec.volume_strict(e.volume, &want), &want),
            || take_stride(&mut Evaluation::<SealOff>::off(), slice, layout, rec.volume_strict(e.volume, &want), &want)) {
            ask.stopped(RULE_STRIDE, StopAt::Plan);
            return rdna::decide!(P, evaluation, "draw.target.refill_plan.slice_invalid", Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED));
        }
        let depth_check = with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_DEPTH_FORMAT_ROW, CELL_DEPTH_FORMAT_ROW.prerequisite,
            |evaluation| take_depth_format(evaluation, plan_format(e), layout.elem_log2, plan_caps(e, caps)),
            || take_depth_format(&mut Evaluation::<SealOff>::off(), plan_format(e), layout.elem_log2, plan_caps(e, caps)));
        // An image held in a format other than the guest's has no guest bytes to copy in as they are: the unorm guest held as a float or another unorm
        // is converted in the staging (host bytes, or the word-map kernel on the device); a device without the kernel is the packing refusal a 24 bit guest
        // has always had (`depth_formats::transfer_refusal`).
        let depth_check = depth_check.or_else(|| held_refusal(e));
        if let Some(n) = depth_check {
            ask.stopped(RULE_DEPTH_FORMAT, StopAt::Plan);
            return rdna::decide!(P, evaluation, "draw.target.refill_plan.depth_range", Err(n));
        }
        if !with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_COLOR_FORMAT_ROW, CELL_COLOR_FORMAT_ROW.prerequisite,
            |evaluation| take_color_format(evaluation, e.format, layout.elem_log2),
            || take_color_format(&mut Evaluation::<SealOff>::off(), e.format, layout.elem_log2)) {
            ask.stopped(RULE_COLOR_FORMAT, StopAt::Plan);
            return rdna::decide!(P, evaluation, "draw.target.refill_plan.format", Err(name::IMAGE_GUEST_FORMAT));
        }
        // Only an alias-only refill may narrow the ordinary write-back's writer list.
        let alias_only_sync = !rec.alias.is_empty() && rec.alias_plain(&want);
        let mut plan = Plan { alias_only_sync, ..Plan::default() };
        if composing.is_none() && self.retirement.live_retire && !D::SAVED_REPLAY
            && (e.format == vk::Format::R32_UINT
                || (self.initialization_at.is_some() && e.format == vk::Format::R16G16B16A16_SFLOAT))
            && e.aspect == vk::ImageAspectFlags::COLOR
            && e.samples == 1 && !e.compressed() && !e.volume && !e.stale
            && e.image != vk::Image::null()
            && !layout.repack && !want.is_empty()
        {
            for &(level, layer) in &want {
                let Some(window) = take_reach(&mut Evaluation::<SealOff>::off(), e, level, layer,
                    lo + u64::from(layer) * slice, slice) else { break };
                let cell = Cell { level, layer, window, route: Route::Device };
                if self.refill_native_word(arena, e, &cell).is_none() { break; }
                plan.cells.push(cell);
            }
            if plan.cells.len() == want.len() {
                plan.fill_image = Some(e.image);
                want.clear();
            } else {
                plan.cells.clear();
            }
        }
        let refill = guestsync::RefillSync { target: base, alias_only: alias_only_sync };
        let mut sync_layers: BTreeSet<u32> = BTreeSet::new();
        for (level, layer) in want {
            let layer_base = lo + u64::from(layer) * slice;
            // The cell's bytes inside the layer, from the same reach the write marks were made with (`Entry::reach`).
            let Some(window) = with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_REACH_ROW, CELL_REACH_ROW.prerequisite,
            |evaluation| take_reach(evaluation, e, level, layer, layer_base, slice),
            || take_reach(&mut Evaluation::<SealOff>::off(), e, level, layer, layer_base, slice)) else {
                // The eligible target has a positive, proved held slice.
                // CELL_REACH_ROW proves the clamped single-cell domain.
                ask.stopped(RULE_REACH, StopAt::Cell(level, layer));
                return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
            };
            let abs = GuestRange { base: layer_base + window.0, len: window.1 - window.0 };
            // The arena holds every byte of the cell when its writes cover it whole and are newer than the image's own last write of
            // the layer; else the image may hold bytes the arena lacks: the layer's own newer bytes go to the arena first.
            let stamp = (if e.volume { self.contents.ledger.latest.get(&base) } else { self.contents.ledger.latest_layer.get(&(base, layer)) }).copied().unwrap_or(0);
            let diag = &self.contents.ledger.diagnostics;
            let newer = if SEAL && recorder.is_some() {
                w::with_image_writers(diag, recorder, REFILL_NEWER_ROW, abs, &cell_sources(e, level, layer),
                    |evaluation| match evaluation {
                        Some(evaluation) => take_newer(evaluation, arena, abs, stamp),
                        None => take_newer(&mut Evaluation::<SealOff>::off(), arena, abs, stamp),
                    })
            } else {
                take_newer(&mut Evaluation::<SealOff>::off(), arena, abs, stamp)
            };
            // A cell over bytes another surface's write left holds its newest bytes in that surface's image, not in the arena
            // (`images/alias/handoff.rs`): the layer is synced first whatever the arena's stamps say, so the writer's bytes are written back.
            // (A span on a depth image's stencil plane is not synced: the plane is written to the arena by the stencil aspect copy at the start of
            // `refill_run`, `alias/stencil.rs`, ALIAS-09a.)
            if !newer || self.alias_meets_syncable(rec, e, level, layer) {
                sync_layers.insert(layer);
            }
            let route = if SEAL && recorder.is_some() {
                w::with_image_writers(diag, recorder, REFILL_HOME_ROW, abs, &cell_sources(e, level, layer),
                    |evaluation| match evaluation {
                        Some(evaluation) => take_refill_home(evaluation, arena, abs),
                        None => take_refill_home(&mut Evaluation::<SealOff>::off(), arena, abs),
                    })
            } else {
                take_refill_home(&mut Evaluation::<SealOff>::off(), arena, abs)
            };
            if route == Route::Device {
                let offered = || ask.detile(detile_ok);
                if !with_refill_evaluation::<SEAL, _, _>(&self.contents.ledger.diagnostics, CELL_DETILE_ROW, CELL_DETILE_ROW.prerequisite,
            |evaluation| take_detile_offer(evaluation, &offered),
            || take_detile_offer(&mut Evaluation::<SealOff>::off(), &offered)) {
                    ask.stopped(RULE_DETILE, StopAt::Cell(level, layer));
                    return rdna::decide!(P, evaluation, "draw.target.refill_plan.detile_unoffered", Err(name::IMAGE_GPU_DETILE_UNAVAILABLE));
                }
            }
            plan.cells.push(Cell { level, layer, window, route });
        }
        for layer in sync_layers {
            let r = GuestRange { base: lo + u64::from(layer) * slice, len: slice };
            let sync = if let Some(evidence) = ask.observed_sync() {
                // Run-all: the guest sync observer records the layer's reasons (no device work); the plan stops at the first layer it refuses.
                self.observe_guest_sync_with::<true>(arena, r, evidence, Some(refill)).map_or(Ok(None), Err)
            } else if SEAL && D::WHAT_IF && recorder.is_some() && e.levels == 1 {
                let image = ImageVersion { incarnation: e.image.as_raw(), aspect: held_aspect(e).as_raw(), mip: 0, layer, home: Home::Resident };
                w::with_image_writer(&self.contents.ledger.diagnostics, recorder, REFILL_SYNC_ROW, r,
                    ReadVersion::Ordered(Resource::Image(image)), |evaluation| match evaluation {
                        Some(evaluation) => self.take_sync_requirement(evaluation, arena, r, refill),
                        None => self.take_sync_requirement(&mut Evaluation::<SealOff>::off(), arena, r, refill),
                    })
            } else {
                self.take_sync_requirement(&mut Evaluation::<SealOff>::off(), arena, r, refill)
            };
            match sync {
                Ok(Some(range)) => plan.sync.push(range),
                Ok(None) => {}
                Err(why) => {
                    if why == name::IMAGE_TWO_HOMES && SEAL && composing.is_none() && !rec.alias.is_empty()
                        && let Some(ordered) = self.plan_ordered_alias_refill(arena, base, &plan.cells, caps)
                    {
                        plan.sync.clear();
                        plan.ordered_alias = Some(Box::new(ordered));
                        break;
                    }
                    if why == name::IMAGE_TWO_HOMES && self.contents.ledger.home_trace_active() {
                        self.probe_unordered_plan(base, e, rec, &plan, layer, lo, slice);
                    }
                    // G487 carry (unit N2c): the layer's bytes have two homes and no order between them is proven. The refill goes on with the layer's sync
                    // owed (`refill_run` writes back what the store can give and reads the arena as it then stands, the game's own bytes in queue order),
                    // counted `stand_in:two_homes_owed` beside `image_two_homes`. Strict, run-all stand-ins and replays keep the refusal.
                    if why == name::IMAGE_TWO_HOMES && self.carrying() {
                        self.owe_read(super::create::TWO_HOMES_OWED, r.base);
                        plan.sync.push(r);
                        continue;
                    }
                    ask.stopped(RULE_SYNC, StopAt::Layer(layer));
                    return rdna::decide!(P, evaluation, "draw.target.refill_plan.sync_refused", Err(why));
                }
            }
        }
        rdna::decide!(P, evaluation, "draw.target.refill_plan.planned", Ok(Some(plan)))
    }

    #[inline(always)]
    fn decide_sync_requirement<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        arena: &dyn Arena, range: GuestRange, refill: guestsync::RefillSync,
    ) -> Result<Option<GuestRange>, &'static str> {
        if let Some(why) = self.guest_sync_refusal_for(arena, range, Some(refill)) {
            return rdna::decide!(P, evaluation, "image.refill.sync_requirement.refused", Err(why));
        }
        if self.guest_sync_owed_for(arena, range, Some(refill)) {
            rdna::decide!(P, evaluation, "image.refill.sync_requirement.owed", Ok(Some(range)))
        } else {
            rdna::decide!(P, evaluation, "image.refill.sync_requirement.current", Ok(None))
        }
    }

    #[inline(always)]
    fn take_sync_requirement<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        arena: &dyn Arena, range: GuestRange, refill: guestsync::RefillSync,
    ) -> Result<Option<GuestRange>, &'static str> {
        let sync = self.decide_sync_requirement(evaluation, arena, range, refill);
        rdna::consume_decision!(P, evaluation, "image.refill.sync_requirement.consume", sync)
    }

    /// Records a plan: the owed syncs, the detile dispatches of the cells the device holds (one list, one barrier pair), the CPU detile
    /// of the others, one layout use of the image and one buffer-to-image copy per source buffer. Nothing is recorded before every cell's
    /// source is known to be readable, so a refusal leaves no half-served image.
    pub(super) fn refill_run(&mut self, io: &mut Io<'_>, base: u64, mut plan: Plan) -> Result<(), &'static str> {
        if let Some(image) = plan.fill_image {
            match self.refill_fill_image(io, base, image, &plan.cells) {
                Ok(()) => return self.refill_served(io, base, plan, 0),
                // G487 carry (unit N2c): the fill's proof failed in the real recording (the image changed, or a later or unordered write is not the fill the
                // plan saw): the cells are not given the fill's value. They are read from the memory as it stands, by the ordinary route below, counted
                // `stand_in:two_homes_owed`. Strict, run-all stand-ins and replays keep the refusal.
                Err(why) if why == name::IMAGE_TWO_HOMES && self.carrying() => {
                    self.owe_read(super::create::TWO_HOMES_OWED, base);
                    plan.fill_image = None;
                }
                Err(why) => return Err(why),
            }
        }
        if let Some(work) = plan.ordered_alias.take() {
            let bytes = self.record_ordered_alias_refill(io, *work)?;
            return self.refill_served(io, base, plan, bytes);
        }
        // The stencil planes whose bytes the cells are owed are written to the arena first (ALIAS-09a, `alias/stencil.rs`).
        if self.refills.refill.stale.get(&base).is_some_and(|r| !r.alias.is_empty()) {
            let spans: Vec<(u64, u64)> = self.active.surfaces.get(&base).map(|e| plan.cells.iter().filter_map(|c| e.cell_span(c.level, c.layer)).collect()).unwrap_or_default();
            self.stencil_serve_sources(io, base, &spans)?;
        }
        for r in &plan.sync {
            self.refills.refill.sync_for = Some(base);
            self.refills.refill.refill_sync = Some(guestsync::RefillSync { target: base, alias_only: plan.alias_only_sync });
            let synced = self.sync_to_arena_of(io, *r);
            self.refills.refill.refill_sync = None;
            self.refills.refill.sync_for = None;
            self.observe_image_result(ImageStage::RefillSync, &synced, || None);
            // G487 carry (unit N2c): a layer whose bytes have two homes no order is proven between (`image_two_homes`, raised before anything was
            // recorded) is not written back; the cells read the memory as it stands, the game's own bytes, counted `stand_in:two_homes_owed`
            // (`two_homes_unsynced_owed`: the write-back was not given). Every other refusal of the sync stays.
            if synced == Err(name::IMAGE_TWO_HOMES) && self.carrying() {
                self.stand_note(super::create::TWO_HOMES_OWED, r.base, name::IMAGE_TWO_HOMES);
                self.stand_note(super::create::TWO_HOMES_UNSYNCED_OWED, r.base, name::IMAGE_TWO_HOMES);
                continue;
            }
            synced?;
            self.refills.refill.counts[3] += 1;
        }
        // A multisampled colour image: its fragment planes are stored by the multisample kernel, not copied (`refill_msaa.rs`).
        if self.active.surfaces.get(&base).is_some_and(|e| e.samples > 1) {
            let bytes = self.refill_msaa_sources(io, base, &plan)?;
            return self.refill_served(io, base, plan, bytes);
        }
        // The sources, as the arena stands now (a sync may have made a cell device-written).
        let mut device: Vec<DeviceLayer> = Vec::new();
        let (mut staging, mut cpu_regions): (Vec<u8>, Vec<Region>) = (Vec::new(), Vec::new());
        let conv;
        let (image, aspect, copy_aspect) = {
            let Some(e) = self.active.surfaces.get(&base) else { return Ok(()) };
            let Ok(layout) = &e.layout else { return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED) };
            conv = e.depth_layout.map_or(DepthConv::Exact, |d| d.conv);
            let Some((lo, _)) = e.range else { return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED) };
            let copy_aspect = if e.aspect.contains(vk::ImageAspectFlags::DEPTH) { vk::ImageAspectFlags::DEPTH } else { e.aspect };
            for c in &plan.cells {
                let view = ViewFill { lo: c.window.0, hi: c.window.1, base_level: c.level, last_level: c.level };
                let abs = GuestRange { base: lo + u64::from(c.layer) * layout.slice_size + c.window.0, len: c.window.1 - c.window.0 };
                let region = || ImageRegion { base, image: e.image, aspect: copy_aspect.as_raw(), levels: (c.level, 1),
                    layers: (c.layer, 1), rect: None, samples: None };
                if io.arena.gpu_written(abs) {
                    if let Some(why) = depth_formats::transfer_refusal(conv, true) {
                        return Err(why);
                    }
                    if !super::gpudetile::available() {
                        self.contents.ledger.diagnostics.record(|out| out.image_finding(ImageStage::RefillDetile, Some(region()), ImageResult::Failed(name::IMAGE_GPU_DETILE_UNAVAILABLE)));
                        return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
                    }
                    let source = device_layer(io.arena, base, layout, Some(&view), c.layer);
                    self.contents.ledger.diagnostics.record(|out| {
                        if let Err(why) = source.as_ref() {
                            out.image_finding(ImageStage::RefillSource, Some(region()), ImageResult::Failed(why));
                        }
                    });
                    device.push(source?);
                } else {
                    let mut names = BTreeSet::new();
                    let done = upload_layers_from(c.layer, base, c.layer + 1, layout, Some(&view), io.arena, &mut names, &mut staging, &mut cpu_regions);
                    if !done.contains(&c.layer) {
                        self.contents.ledger.diagnostics.record(|out| {
                            out.image_finding(ImageStage::RefillSource, Some(region()), ImageResult::Failed(name::IMAGE_MEMORY_WRITE_NOT_APPLIED));
                        });
                        // The reasons the bytes could not be read are the holes of this use.
                        for n in names {
                            io.holes.hole(Hole { name: n, addr: base, at: None, area: None, detail: None, span: None });
                        }
                        return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
                    }
                }
            }
            (e.image, e.aspect, copy_aspect)
        };
        let bytes = self.refill_record(io, base, image, aspect, copy_aspect, conv, device, staging, cpu_regions)?;
        self.refill_served(io, base, plan, bytes)
    }

    /// The fill route of a refill (`Plan::fill_image`): every cell of the plan is given the value of the game's own fill over it, by a Vulkan clear of the
    /// cell (an RGBA16F image takes its initializer instead). Every fill is checked again in the actual recording before any clear is issued. Err
    /// `image_two_homes`: the image is not the planned one, or a cell's fill is no longer proven (the one named refusal of this route; `refill_run` carries it).
    fn refill_fill_image(&mut self, io: &mut Io<'_>, base: u64, image: vk::Image, cells: &[Cell]) -> Result<(), &'static str> {
        let entry = self.active.surfaces.get(&base).filter(|e| e.image == image)
            .ok_or(name::IMAGE_TWO_HOMES)?;
        if entry.format == vk::Format::R16G16B16A16_SFLOAT {
            return self.record_color_fill_initializer(io, base, image, cells);
        }
        io.rec.image_use(image, entry.aspect, Use::TransferDst);
        let cmd = io.rec.cmd();
        if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MEMORY_WRITE_NOT_APPLIED)) {
            return Err(why);
        }
        // Acquiring a recording can split the batch. Check every fill
        // in the actual recording before issuing any of the clears.
        let mut clears: Vec<(vk::ImageSubresourceRange, u32)> = Vec::new();
        for cell in cells {
            let word = self.refill_native_word(io.arena, entry, cell).ok_or(name::IMAGE_TWO_HOMES)?;
            if let Some((previous, value)) = clears.last_mut()
                && *value == word && previous.base_mip_level == cell.level
                && previous.base_array_layer + previous.layer_count == cell.layer
            {
                previous.layer_count += 1;
            } else {
                clears.push((vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: cell.level, level_count: 1,
                    base_array_layer: cell.layer, layer_count: 1,
                }, word));
            }
        }
        for (range, word) in clears {
            io.rec.clear_color_image(cmd, image, range, vk::ClearColorValue { uint32: [word, 0, 0, 0] });
        }
        if let Some(why) = io.rec.failed() { return Err(why); }
        Ok(())
    }

    fn refill_native_word(&self, arena: &dyn Arena, entry: &Entry, cell: &Cell) -> Option<u32> {
        let (base, _) = entry.range?;
        let layout = entry.layout.as_ref().ok()?;
        if entry.aspect != vk::ImageAspectFlags::COLOR
            || entry.samples != 1 || entry.compressed() || entry.volume || entry.stale
            || entry.image == vk::Image::null() || layout.repack
        {
            return None;
        }
        let start = base.checked_add(u64::from(cell.layer).checked_mul(layout.slice_size)?)?;
        let (lo, hi) = entry.cell_span(cell.level, cell.layer)?;
        if (lo, hi) != (start.checked_add(cell.window.0)?, start.checked_add(cell.window.1)?) {
            return None;
        }
        let mip = layout.mips.get(cell.level as usize)?;
        if mip.tail.is_some() || mip.texel_w != mip.width || mip.texel_h != mip.height {
            return None;
        }
        let bytes = GuestRange { base: lo, len: hi.checked_sub(lo)? };
        if entry.sparse.is_some() || entry.dense.is_some() {
            // The shared residency proof covers a full layer at mip zero.
            // A sparse clear cannot establish contents for unbound units.
            if cell.level != 0 || self.mapped_cell_epoch(arena, entry, base, cell.layer, bytes, None).ok().flatten().is_none() {
                return None;
            }
        }
        let word = self.refill_clear_word(arena, bytes)?;
        match (entry.format, layout.elem_log2, word) {
            (vk::Format::R32_UINT, 2, _) | (vk::Format::R16G16B16A16_SFLOAT, 3, 0) => Some(word),
            _ => None,
        }
    }

    fn record_color_fill_initializer(
        &mut self, io: &mut Io<'_>, base: u64, image: vk::Image, cells: &[Cell],
    ) -> Result<(), &'static str> {
        use super::depth_layout::planes::record_image_initializations;
        use crate::gpu::native_frame::resource::{Access, ClearValue, Content};
        let at = self.initialization_at.ok_or("resource_initialization_order_unavailable")?;
        let ordinal = io.rec.begin_texture_lifetime(at)?;
        let mut writes = Vec::new();
        let result = (|| {
            let op = io.rec.write_claims()?.operation(at, ordinal)?;
            let access = Access::Gpu { op, usage: Use::TransferSrc };
            let (id, surface) = self.contents.ledger.history.registered_surface(image, vk::ImageAspectFlags::COLOR)
                .ok_or("resource_image_identity_changed")?;
            let layout = self.image_content_history().layout(id, surface.aspect)?;
            let entry = &self.active.surfaces[&base];
            let mut jobs = Vec::with_capacity(cells.len());
            let mut ranges = Vec::with_capacity(cells.len());
            for cell in cells {
                // Validate again in the real recording. A later or unordered
                // fill must never stand in for another part of the cell.
                if self.refill_native_word(io.arena, entry, cell) != Some(0) {
                    return Err(name::IMAGE_TWO_HOMES);
                }
                let reach = crate::gpu::native_frame::ranges::image_cell(id, layout, surface, cell.level, cell.layer)?;
                let content = Content::Clear(ClearValue::Color { format: surface.format, words: [0; 4] });
                // The bound runs of the cell and the device ranges of its unbound blocks (nothing is held over the device's value, so no store
                // is made there): one job for each run of bound bytes, over the versions of the fill that wrote them.
                let backed = self.resource_backing_parts(io.arena, reach)?;
                jobs.extend(super::reachbacking::zero_fill_parts(self.image_content_history(), reach, &backed, access, content)?);
                ranges.push(vk::ImageSubresourceRange {
                    aspect_mask: surface.aspect, base_mip_level: cell.level, level_count: 1,
                    base_array_layer: cell.layer, layer_count: 1,
                });
            }
            if let [job] = jobs.as_slice()
                && let [backing] = job.backing.as_slice()
                && let [store] = job.stores.as_slice()
                && store.region == job.reach
            {
                return self.record_initial_fill_transfer(io, op, job.reach, *backing, &mut writes);
            }
            record_image_initializations(io, op, &jobs, &mut writes, |io, cb| {
                io.rec.image_use(image, surface.aspect, Use::TransferDst);
                if let Some(why) = io.rec.failed() { return Err(why); }
                if io.rec.cmd() != cb { return Err("resource_transfer_recording_changed"); }
                for range in ranges {
                    io.rec.clear_color_image(cb, image, range, vk::ClearColorValue { float32: [0.0; 4] });
                }
                Ok(())
            })
        })();
        let ended = io.rec.finish_texture_lifetime(false);
        if !writes.is_empty() {
            self.initialization_writes.push(writes);
        }
        result.and(ended)
    }

    /// The recording half of a refill, shared by the cell refill (`refill_run`) and the stencil plane's (`heldstencil.rs`): the device detile
    /// dispatches of the layers the device holds (one list, one barrier pair), the host staging of the others, one layout use of the image and
    /// one buffer-to-image copy per source buffer, every copy of the aspect `copy_aspect`. Returns the staged bytes. Nothing but the recording
    /// is done here (the caller marks what was served).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn refill_record(&mut self, io: &mut Io<'_>, base: u64, image: vk::Image, aspect: vk::ImageAspectFlags, copy_aspect: vk::ImageAspectFlags,
        conv: DepthConv, mut device: Vec<DeviceLayer>, mut staging: Vec<u8>, mut cpu_regions: Vec<Region>,
    ) -> Result<u64, &'static str> {
        // The copies into a depth or stencil plane are graphics-only work (VUID-vkCmdCopyBufferToImage-commandBuffer-07739): the offer before anything is recorded,
        // the side batch right before the image is used.
        let graphics_only = depthcopy::is_plane(copy_aspect);
        if graphics_only {
            depthcopy::gate(&*io.rec)?;
        }
        let c = self.device();
        let (mut device_stage, mut bytes) = (None, 0u64);
        if !device.is_empty() {
            let mut at = 0u64;
            for l in &mut device {
                for (r, w) in &mut l.mips {
                    // (A held 16-bit depth has its held texels first, then the detiled guest texels: `depth_formats::guest_offset`.)
                    r.buffer_offset = at;
                    at += depth_formats::extra_bytes(conv, r) + super::gpudetile::slot_bytes(w[7]);
                }
            }
            // A buffer of the staging list (`images/stagingpool.rs`): the detile kernel's output and the copy's source, given back when the batch is done.
            let staged = super::stagingpool::take(c, at).map_err(|e| {
                crate::warn!("native images: refill staging {at} bytes: {e}");
                name::IMAGE_UPLOAD
            });
            self.observe_image_result(ImageStage::RefillStaging, &staged, || None);
            let pooled = staged?;
            let (buffer, addr) = (pooled.buffer, pooled.addr);
            self.hold_pooled(super::memstat::Kind::Upload, pooled);
            let mut jobs = Vec::new();
            let mut regions = Vec::new();
            for l in &device {
                io.rec.buffer_use(l.src, Use::Read);
                let src = c.buffer_address(l.src.buffer).wrapping_add(l.src.offset).wrapping_sub(l.lo);
                for (r, w) in &l.mips {
                    jobs.push(super::gpudetile::Job { src, dst: addr + depth_formats::guest_offset(conv, r), words: *w });
                    regions.push(*r);
                }
            }
            let recorded = super::gpudetile::record(io.rec.cmd(), &jobs)
                .and_then(|()| super::super::gpuword::record(io.rec.cmd(), &depth_formats::word_jobs(conv, depth_formats::Way::ToHeld, addr, &regions)));
            self.observe_image_result(ImageStage::RefillDetile, &recorded, || None);
            recorded?;
            self.contents.ledger.diagnostics.record(|out| {
                out.completed.extend(regions.iter().map(|r| (ImageWork::Refill(base, r.mip, r.layer), ImageCheck::RefillDeviceDetile)));
            });
            bytes += at;
            device_stage = Some((buffer, regions));
        }
        let mut host_stage = None;
        if !cpu_regions.is_empty() {
            // The guest's 24-bit words of a held depth become the held floats (covdbz4); other images are not touched.
            if !depth_formats::convert_regions(conv, depth_formats::Way::ToHeld, &mut staging, &mut cpu_regions) {
                return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
            }
            let staged = c.host_buffer(staging.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
                crate::warn!("native images: refill staging {} bytes: {e}", staging.len());
                name::IMAGE_UPLOAD
            });
            self.observe_image_result(ImageStage::RefillStaging, &staged, || None);
            let (buffer, memory, ptr) = staged?;
            unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), ptr, staging.len()) };
            self.hold(super::memstat::Kind::Upload, buffer, memory, staging.len() as u64);
            bytes += staging.len() as u64;
            host_stage = Some((buffer, cpu_regions));
        }
        // Both normal and stencil callers close any graphics side batch before marking the refill served.
        let record_copy = |io: &mut Io<'_>| {
            // The image is written by the copies below: one use, after the kernel's barrier (`super::gpudetile::record`).
            if graphics_only {
                depthcopy::open(&mut *io.rec)?;
            }
            io.rec.image_use(image, aspect, Use::TransferDst);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MEMORY_WRITE_NOT_APPLIED)) {
                self.contents.ledger.diagnostics.record(|out| out.image_finding(ImageStage::RefillRecord, None, ImageResult::Failed(why)));
                return Err(why);
            }
            for (buffer, regions) in device_stage.into_iter().chain(host_stage) {
                let copies: Vec<vk::BufferImageCopy> = regions
                    .iter()
                    .map(|r| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(r.buffer_offset)
                            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: copy_aspect, mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
                            .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
                    })
                    .collect();
                unsafe { c.device.cmd_copy_buffer_to_image(cmd, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
            }
            Ok(())
        };
        if graphics_only {
            depthcopy::scoped(io, record_copy)?;
        } else {
            record_copy(io)?;
        }
        Ok(bytes)
    }

    /// What follows a served plan, shared by every route (the copies, the multisample store): the cells are initialised and their producer is
    /// the transfer, the counts and the epoch move, and the cells (and the bytes another surface's write left in them) are no longer owed.
    /// `bytes`: the staged bytes of the copy route, counted in `counts[2]`.
    fn refill_served(&mut self, io: &mut Io<'_>, base: u64, plan: Plan, bytes: u64) -> Result<(), &'static str> {
        let aspect = self.active.surfaces.get(&base).map_or(vk::ImageAspectFlags::COLOR, |e| e.aspect);
        if aspect == vk::ImageAspectFlags::COLOR {
            for cell in &plan.cells {
                self.contents.ledger.initialize_cell((base, cell.level, cell.layer));
                self.contents.ledger.color_producer(base, (cell.level, cell.level), (cell.layer, 1), ColorStore::Transfer { recording: io.rec.recording() });
            }
        }
        self.refills.refill.counts[1] += plan.cells.len() as u64;
        if D::ENABLED {
            self.note_refill(base, || plan.cells.iter().map(|cell| (cell.level, cell.layer)));
        }
        self.refills.refill.counts[2] += bytes;
        self.stand.epoch += 1;
        // The cells are the arena's bytes now: nothing is owed them.
        let all = self.refills.refill.stale.get(&base).is_some_and(|r| r.all);
        let cells: BTreeSet<(u32, u32)> = if all { self.refill_all_cells(base) } else { BTreeSet::new() };
        // The bytes of the served cells another surface's write left are the image's now (S4): its alias spans over them go, and a repeat of
        // that writer's write is a new write of those bytes again.
        let served: Vec<(u64, u64)> = match (self.active.surfaces.get(&base), self.refills.refill.stale.get(&base)) {
            (Some(e), Some(rec)) if !rec.alias.is_empty() => plan.cells.iter().filter(|c| rec.alias_meets(e, c.level, c.layer))
                .filter_map(|c| e.cell_span(c.level, c.layer)).collect(),
            _ => Vec::new(),
        };
        let plane = self.own_stencil_plane(base);
        if let Some(rec) = self.refills.refill.stale.get_mut(&base) {
            if all {
                rec.all = false;
                rec.cells = cells;
            }
            for c in &plan.cells {
                rec.cells.remove(&(c.level, c.layer));
                rec.alias_only.remove(&(c.level, c.layer));
            }
            for &(a, b) in &served {
                rec.alias_subtract(a, b);
            }
            if rec.cells.is_empty() && rec.stencil.is_empty() && !rec.owes_stencil(plane) {
                self.refills.refill.stale.remove(&base);
            }
        }
        if !served.is_empty() {
            self.refills.refill.alias_counts[1] += served.len() as u64;
            self.contents.ledger.homes.forget_last();
        }
        Ok(())
    }

    /// What a texture or storage use reads or writes: the cells of a view (base, levels, layers), or a stencil plane (no cell: the resolver
    /// proves it or refuses it by `image_plane_buffer_write`). None: the T# does not decode; that is left to the resolver.
    pub(super) fn refill_texture_view(&self, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Option<TextureUse> {
        let uses = if write { ImageUses { store: true, ..uses } } else { uses };
        let s = texture_spec_view(tsharp, self.texture_decode.lax_unread, uses, write).ok()?;
        Some(self.refill_use_of_spec(&s, write))
    }

    fn refill_use_of_spec(&self, s: &TextureSpec, write: bool) -> TextureUse {
        if self.depth_bindings.stencil_of.contains_key(&s.t.base) {
            return TextureUse::Plane(s.t.base);
        }
        let last = if write { s.base_level } else { s.base_level.saturating_add(s.view_levels.max(1) - 1) };
        TextureUse::Cells(s.t.base, (s.base_level, last), (s.base_layer, s.view_layers))
    }

    /// The T# of a texture or storage use, before the surface is resolved: the cells of the view the arena holds newer bytes of are
    /// served first (a store through the view writes some texels of a cell, so a cell owed bytes is served before it too). A T# the
    /// decode refuses, a stencil plane (`image_plane_buffer_write` names it) and a base no image is held at are left to the resolver.
    /// The use is noted for the draw lane's group while it watches (`ImageStore::refill_watch_begin`).
    pub(super) fn refill_for_texture(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses, checked: Option<&TextureSpec>) -> Result<(), &'static str> {
        if let Some(w) = self.refills.refill.watch.as_mut() {
            w.push(RefillUse::Texture { tsharp: *tsharp, write, uses });
        }
        // The cells a dispatch is proven to overwrite whole, armed for this one bind of its storage view (`ImageStore::refill_overwrite`).
        let skip = std::mem::take(&mut self.refills.refill.armed);
        // A read that consults HTILE (T# compression on: the descriptor carries the HTILE address, RDNA2 ISA bit 213) of a depth image whose HTILE a
        // fill is pending over: the fill is the game's depth clear, taken before the read is bound (`take_sampled_depth_fill`), and before the idle
        // test: a fill alone owes the refill nothing. A raw read (compression off) does not consult HTILE and keeps the plane as the engine holds
        // it (`check_sampled_depth`). Cost: one `is_empty` per read.
        if !write && !self.refills.meta.is_empty() && tsharp::guest_compression_enabled(tsharp) {
            let requested = checked.map(|s| self.refill_use_of_spec(s, write)).or_else(|| self.refill_texture_view(tsharp, write, uses));
            if let Some(TextureUse::Cells(base, _, layers)) = requested {
                self.take_sampled_depth_fill(io, base, layers)?;
            }
        }
        if self.volume_overwrite_armed(tsharp, write, uses) || self.refills.refill.is_idle() {
            return Ok(());
        }
        if write {
            self.refills.refill.skip = skip;
        }
        let served = self.refill_for_texture_view(io, tsharp, write, uses, checked);
        self.refills.refill.skip.clear();
        served
    }

    // A read-only texture made from the arena has no competing image writer. Match the
    // actual held cells and their metadata before allowing raw data into the compose. No
    // target, alias handoff, saved image, stale writer or previously refused cell qualifies.
    // `levels` and `layers` are the view the bind reads (the same the refill plan is asked for): the cells this refresh uploads are the owed cells inside it
    // (`take_intersect`), and the compose writes those cells only (`dcckeys::single_compose_of_cells`), so a texture of any number of levels and layers composes.
    pub(super) fn held_single(&self, arena: &dyn Arena, s: &TextureSpec, levels: (u32, u32), layers: (u32, u32)) -> Option<Box<dcckeys::Compose>> {
        let base = s.t.base;
        let e = self.active.surfaces.get(&base)?;
        let rec = self.refills.refill.stale.get(&base)?;
        let (lo, size) = texture_dcc_meta(s).ok()?;
        let slice = s.layout.as_ref().ok()?.slice_size;
        if e.made != Made::Texture || !e.compressed() || e.aspect != vk::ImageAspectFlags::COLOR
            || family_of(e) != family_of_spec(s) || e.layers != s.layers || e.levels != s.levels || e.saved_gpu || e.native_made
            || e.stale || e.incomplete || e.any_created_holes() || self.contents.ledger.is_recorded(base)
            || rec.all
            || !rec.alias.is_empty() || !rec.alias_only.is_empty() || !rec.never.is_empty()
            || self.meta_span(base, e) != Some((lo, lo.checked_add(size)?))
            || e.range != Some((base, slice.checked_mul(u64::from(s.layers))?)) {
            return None;
        }
        let cells = take_intersect(&mut Evaluation::<SealOff>::off(), rec, e, levels, layers)?;
        if cells.iter().any(|&(level, layer)| self.contents.ledger.refused.contains(&(base, level, layer))) {
            return None;
        }
        self.pending_single(arena, s, Some(&cells))
    }

    fn refill_for_texture_view(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses, checked: Option<&TextureSpec>) -> Result<(), &'static str> {
        let requested = checked.map(|s| self.refill_use_of_spec(s, write)).or_else(|| self.refill_texture_view(tsharp, write, uses));
        match requested {
            Some(TextureUse::Cells(base, levels, mut layers)) => {
                // The caller proved both allocations before a growth; only
                // the existing prefix can owe a refill before it is copied.
                if let Some(e) = self.active.surfaces.get(&base).filter(|_| checked.is_some()) {
                    layers.1 = layers.1.min(e.layers.saturating_sub(layers.0));
                    if layers.1 == 0 {
                        return Ok(());
                    }
                }
                if self.retirement.live_retire && tsharp[6] & DCC_ENABLE != 0
                    && !self.refills.meta.is_empty() && self.refill_current(base) {
                    self.refresh_carried_meta();
                    let decoded;
                    let s = match checked {
                        Some(s) => s,
                        None => {
                            let uses = if write { ImageUses { store: true, ..uses } } else { uses };
                            decoded = texture_spec_view(tsharp, self.texture_decode.lax_unread, uses, write)?;
                            &decoded
                        }
                    };
                    // A storage view can leave texels untouched. An exact current clear
                    // supplies those texels too. The bind records it before discharging debt.
                    let clear = storage_view_refusal(s, write).map_or_else(|| self.held_dcc_clear(s), Err);
                    if self.refills.meta_writes.probing_dcc() {
                        self.probe_held_clear(base, Some(s), clear);
                    }
                    if clear.is_ok() {
                        return Ok(());
                    }
                    if !write && let Some(c) = self.held_single(io.arena, s, levels, layers) {
                        let caps = self.transfer_caps();
                        let Some(plan) = self.refill_plan_with::<true, SealOff, _>(&mut Evaluation::off(), io.arena,
                            base, levels, layers, caps, &super::gpudetile::available, &mut NativeAsk, false, Some(&*io.rec), Some(&c))?
                            else { return Ok(()) };
                        // Never write a competing image back into the block origins.
                        if !plan.sync.is_empty() {
                            self.note_guest_compressed("refill_dcc_compose_sync", base, None);
                            return Err(name::IMAGE_GUEST_BYTES_COMPRESSED);
                        }
                        let scratches = self.dcc_compose_prepare(s, &c)?;
                        if let Err(why) = self.refill_run(io, base, plan) {
                            self.dcc_compose_abandon(scratches);
                            return Err(why);
                        }
                        return self.texture_dcc_compose_apply(io, base, &dcckeys::KeysMade::Compose(c), Some(scratches));
                    }
                }
                // A raw depth read does not consult HTILE. Keep the mark for later compressed views.
                if !write && tsharp[6] & DCC_ENABLE == 0
                    && self.refills.refill.stale.contains_key(&base)
                    && self.active.surfaces.get(&base).is_some_and(|e| e.aspect.contains(vk::ImageAspectFlags::DEPTH))
                    && self.refill_view_owed(base, levels, layers) && self.raw_depth_meta_only(base, levels, layers) {
                    return Ok(());
                }
                let served = self.refill_view_for_use(io, base, levels, layers, write);
                if served == Err(name::IMAGE_TWO_HOMES) && self.contents.ledger.home_trace_active() {
                    self.probe_unordered_texture(base, tsharp, write, uses);
                }
                if served == Err(name::IMAGE_GUEST_BYTES_COMPRESSED) && !write
                    && tsharp[6] & DCC_ENABLE == 0 && self.refills.meta_writes.probing_dcc() {
                    self.probe_held_clear(base, None, Err("reader_dcc_disabled"));
                }
                served
            }
            Some(TextureUse::Plane(base)) => {
                let depth = *self.depth_bindings.stencil_of.get(&base).ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)?;
                self.stencil_refill(io, depth)?;
                let check = |me: &Self, arena: &dyn Arena| me.active.surfaces.get(&depth).ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)
                    .and_then(|e| e.check_stencil_read(arena, e.image, (0, 1), (0, 1)));
                // A buffer write over a stencil plane that nothing ever wrote is the arena's to give: copied into the aspect first (`heldstencil.rs`).
                if check(self, io.arena) == Err(name::IMAGE_PLANE_BUFFER_WRITE) {
                    self.serve_never_held_stencil(io, depth)?;
                }
                check(self, io.arena)?;
                self.refills.refill.stencil.remove(&base);
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// The target bound at `base` over `layers` (first slice, count) is used: noted for the draw lane's group while it watches, and its
    /// cells served first (`refill_view`).
    pub(super) fn refill_for_target(&mut self, io: &mut Io<'_>, base: u64, layers: (u32, u32)) -> Result<(), &'static str> {
        self.refill_for_draw_target(&mut Evaluation::off(), io, base, 0, layers, None)
    }

    #[inline(always)]
    pub(super) fn refill_for_draw_target<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>,
        io: &mut Io<'_>, base: u64, level: u32, layers: (u32, u32), target: Option<(u8, &mut Visit<'_>)>,
    ) -> Result<(), &'static str> {
        if let Some(w) = self.refills.refill.watch.as_mut() {
            w.push(RefillUse::Target { base, level, layers });
        }
        // The stencil layers another surface's write covered whole are given their bytes first (`images/alias/stencil.rs`; nothing while none is owed).
        self.refill_stencil_owed(io, base)?;
        let result = self.refill_view_for_draw(evaluation, io, base, (level, level), layers, target);
        rdna::consume_decision!(P, evaluation, "draw.target.refill_result.consume", result)
    }

    /// Bind-time only. The caller supplies the reserved, command-time color
    /// output after proving coverage and resolving the target's incarnation.
    /// Debt stays until the recorded store publishes its complete coverage.
    pub(super) fn refill_for_draw_target_with_overwrite<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>,
        io: &mut Io<'_>, base: u64, level: u32, layers: (u32, u32), target: Option<(u8, &mut Visit<'_>)>,
        output: Option<&WriteDeclaration>,
    ) -> Result<(), &'static str> {
        if let Some(output) = output.filter(|out| out.op.at.cmd() == self.contents.ledger.cmd && out.op.recording == io.rec.recording())
            && self.attachment_replaces_refill(base, level, layers, output)
        {
            if let Some(w) = self.refills.refill.watch.as_mut() {
                w.push(RefillUse::Target { base, level, layers });
            }
            return Ok(());
        }
        self.refill_for_draw_target(evaluation, io, base, level, layers, target)
    }

    fn attachment_replaces_refill(&self, base: u64, level: u32, layers: (u32, u32), output: &WriteDeclaration) -> bool {
        let Some(entry) = self.active.surfaces.get(&base) else { return false };
        let NativeResource::Image { surface, span, .. } = output.reach.resource else { return false };
        let Some(last) = layers.0.checked_add(layers.1).and_then(|end| end.checked_sub(1)) else { return false };
        if output.usage != Use::Color || output.load != Coverage::None || output.validate().is_err()
            || entry.volume || entry.aspect != vk::ImageAspectFlags::COLOR || level >= entry.levels
            || surface.image != entry.image || surface.format != entry.format || surface.base != base
            || (span.lo, span.hi, span.first, span.count) != (level, level, layers.0, layers.1)
            || layers.1 == 0 || last >= entry.layers
            || output.reach.z.is_some() || output.reach.samples.is_some()
        {
            return false;
        }
        let extent = ((entry.width >> level).max(1), (entry.height >> level).max(1));
        let rect = (0, 0, extent.0, extent.1);
        if (surface.extent.width, surface.extent.height, surface.extent.depth) != (extent.0, extent.1, 1)
            || output.reach.rect.is_some_and(|area| area != rect)
            || !matches!(output.overwrite, Coverage::Whole) && output.overwrite != (Coverage::Texels { rect, extent })
        {
            return false;
        }
        let Some((start, _)) = entry.cell_span(level, layers.0) else { return false };
        let Some((_, end)) = entry.cell_span(level, last) else { return false };
        output.reach.bytes.base == start && end.checked_sub(start) == Some(output.reach.bytes.len)
    }

    /// Use an actual attachment declaration for a compatible target whose
    /// coverage was established before asking for a refill.
    pub(crate) fn refill_color_declaration(
        &mut self, io: &mut Io<'_>, output: &WriteDeclaration,
    ) -> Result<(), &'static str> {
        use crate::gpu::native_frame::resource::ResourceHistory as _;
        let NativeResource::Image { id, surface, span } = output.reach.resource else {
            return Err(name::SURFACE_ALIAS);
        };
        if self.contents.ledger.history.identity(surface)? != id {
            return Err("resource_image_identity_changed");
        }
        self.refill_for_draw_target_with_overwrite(
            &mut Evaluation::off(), io, span.base, span.lo, (span.first, span.count), None, Some(output),
        )
    }

    /// Whether the cells of the view `levels`, `layers` of the image at `base` are owed (a pure test of what `refill_plan` would
    /// serve: a marked cell of the view, whatever route or refusal serving it meets). Cost: one lookup.
    pub(super) fn refill_view_owed(&self, base: u64, levels: (u32, u32), layers: (u32, u32)) -> bool {
        let (Some(rec), Some(e)) = (self.refills.refill.stale.get(&base), self.active.surfaces.get(&base)) else { return false };
        // A record of another image than the one held is dropped where it is next met (`refill_current`); it owes nothing to this one,
        // unless the image grew since (its old layers were carried over).
        if rec.image != e.image.as_raw() && rec.grown == self.contents.grown {
            return false;
        }
        if rec.all {
            return true;
        }
        let (layer_count, level_count) = (if e.volume { 1 } else { e.layers.max(1) }, e.levels.max(1));
        let (l_lo, l_hi) = (levels.0.min(level_count - 1), levels.1.min(level_count - 1).max(levels.0.min(level_count - 1)));
        let (y_lo, y_hi) = (layers.0.min(layer_count - 1), layers.0.saturating_add(layers.1.max(1)).min(layer_count));
        (y_lo..y_hi).any(|y| (l_lo..=l_hi).any(|l| rec.cells.contains(&(l, y))))
    }
}

/// Debts of bytes another surface's write left under an image (`images/alias/handoff.rs`): kept in the image's `Record`, served by the refill.
impl<D: ImageDiagnostics> NativeImages<D> {
    /// Whether an alias span that is not a stencil plane's meets the cell: the layer's writers must be written back to the arena first.
    pub(super) fn alias_meets_syncable(&self, rec: &Record, e: &Entry, level: u32, layer: u32) -> bool {
        if rec.alias.is_empty() {
            return false;
        }
        let Some((a, z)) = e.cell_span(level, layer) else { return true };
        rec.alias.iter().any(|&(s, t, w)| s < z && a < t && !self.is_stencil_span(w, s, t))
    }

    /// The guest range of the stencil plane of the depth image at `base` (None: no depth image or no stencil plane).
    pub(super) fn own_stencil_plane(&self, base: u64) -> Option<GuestRange> {
        self.active.surfaces.get(&base).and_then(|e| e.depth_layout).and_then(|d| d.stencil).map(|s| s.range())
    }

    /// The record of `base` is dropped when it owes nothing: no cell and no stencil layer of its own plane (`alias/stencil.rs`).
    pub(super) fn prune_record(&mut self, base: u64) {
        let plane = self.own_stencil_plane(base);
        if self.refills.refill.stale.get(&base).is_some_and(|r| r.cells.is_empty() && !r.all && r.stencil.is_empty() && !r.owes_stencil(plane)) {
            self.refills.refill.stale.remove(&base);
        }
    }

    /// The record of `base` when it is of the image the store holds there (the rule of `refill_view_owed`).
    pub(in crate::gpu::native_frame::images) fn alias_record(&self, base: u64) -> Option<&Record> {
        let (rec, e) = (self.refills.refill.stale.get(&base)?, self.active.surfaces.get(&base)?);
        (rec.image == e.image.as_raw() || rec.grown != self.contents.grown).then_some(rec)
    }

    /// Whether the cells `cells` of the partner at `b` would all be owed by an alias debt alone once owed (ALIAS-12): the partner has no record,
    /// or the record is not "every cell" and none of `cells` is already owed by a buffer, CP, DMA or fill write (a cell in `rec.cells` that is not
    /// `alias_only`). A cell the arena also owes may hold compressed words of unknown provenance. Cost: one lookup and one set test per cell.
    pub(super) fn alias_plain_cells(&self, b: u64, cells: &BTreeSet<(u32, u32)>) -> bool {
        // A surface whose metadata says uncompressed holds plain data bytes whatever else owes the cell (`metastate.rs`, ALIAS-12).
        if self.meta_plain(b) {
            return true;
        }
        match self.alias_record(b) {
            None => true,
            Some(rec) => !rec.all && cells.iter().all(|c| !rec.cells.contains(c) || rec.alias_only.contains(c)),
        }
    }

    /// The cells `cells` of the image at `base` (made just now over bytes the arena holds the newest of) are owed the arena's bytes, as the
    /// cells of any image are after a buffer, CP, DMA or fill write over them (`refill_mark`, for this image only): served at the next use, a
    /// compressed image only where its metadata says plain (`decide_guest_compression`). Cost: one record lookup.
    pub(super) fn refill_mark_cells(&mut self, base: u64, cells: &BTreeSet<(u32, u32)>) {
        let Some(e) = self.active.surfaces.get(&base) else { return };
        let (image, grown, volume) = (e.image.as_raw(), self.contents.grown, e.volume);
        let rec = self.refills.refill.stale.entry(base).or_insert_with(|| Record::new(image, grown));
        if rec.image != image {
            *rec = Record::new(image, grown);
        }
        self.refills.refill.counts[0] += cells.len() as u64;
        // A cell the arena holds newer bytes of is owed by that write too, not by an alias debt alone.
        rec.alias_only.retain(|k| !cells.contains(k));
        if !rec.all {
            rec.cells.extend(cells.iter().copied());
        }
        // The arena holds every byte of these cells newest now: the frame and the layer's write stamp pin that until the image is written again.
        // (A volume's layers share one stamp, `Ledger::latest`: not pinned, its sync keeps the stamp rules.)
        if !volume {
            let (frame, latest) = (self.contents.frame_no, &self.contents.ledger.latest_layer);
            for &(l, y) in cells {
                rec.arena_whole.insert((l, y), (frame, latest.get(&(base, y)).copied().unwrap_or(0)));
            }
        }
        self.refills.refill.epoch += 1;
    }

    /// Whether the arena holds the newest bytes of every byte of layer `layer` of the image `e` at `base` by the debt `refill_mark_cells` made
    /// (`Record::arena_whole`): every level's cell of the layer is still owed, pinned in this frame at the layer's current write stamp, and no
    /// writer of it since was refused, dropped, left a store pending or fetched a level for writing without recording any row of it (a skipped
    /// writer's bytes are in neither copy: the layer keeps its own refusal). The image's copy is then older at every byte, and the layer sync
    /// must not write it back over the arena (pm11si first q48#92: the restored D32 array's layers 0 and 1 hold older bytes than the held
    /// image's write-back and the array's own tail write-back gave the arena). Cost: one record lookup and a few set tests a level.
    pub(super) fn arena_holds_layer(&self, base: u64, e: &Entry, layer: u32) -> bool {
        let Some(rec) = self.alias_record(base) else { return false };
        let ledger = &self.contents.ledger;
        if rec.arena_whole.is_empty() || e.volume || e.levels == 0 || layer >= e.layers.max(1)
            || self.active.surfaces.get(&base).is_none_or(|held| held.image != e.image)
            || !e.pending.is_empty() || !e.deferred.is_empty()
            || e.bound_writer == Some((self.contents.frame_no, ledger.cmd))
        {
            return false;
        }
        let now = (self.contents.frame_no, ledger.latest_layer.get(&(base, layer)).copied().unwrap_or(0));
        (0..e.levels).all(|l| {
            let key = (base, l, layer);
            let unrun = ledger.attempted.contains(&(base, l)) && ledger.recorded.range((base, l, 0)..=(base, l, u32::MAX)).next().is_none();
            rec.cells.contains(&(l, layer)) && rec.arena_whole.get(&(l, layer)) == Some(&now)
                && !unrun && !ledger.refused.contains(&key) && !ledger.dropped.contains(&key) && !ledger.pending_color_store(key)
        })
    }

    /// The surface at `writer` wrote `spans` (cell by cell, whole cells) over the partner at `b`, whose `cells` meet them: those cells are
    /// owed the writer's bytes (R18 step 2: marked at the write, refilled at the next use). The cells keep their proof: the refill makes
    /// their bytes the writer's. An open draw group that holds the partner ends at its next joining draw (`refill_owed`).
    pub(super) fn alias_owe(&mut self, writer: u64, b: u64, spans: &[(u64, u64)], cells: BTreeSet<(u32, u32)>) {
        let Some(e) = self.active.surfaces.get(&b) else { return };
        let (image, grown) = (e.image.as_raw(), self.contents.grown);
        let rec = self.refills.refill.stale.entry(b).or_insert_with(|| Record::new(image, grown));
        let mut forfeit: Vec<(u64, u64)> = Vec::new();
        if rec.image != image {
            if rec.grown == grown || e.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                let old = std::mem::replace(rec, Record::new(image, grown));
                forfeit = old.alias.iter().map(|s| (s.0, s.1)).collect();
            } else {
                rec.image = image;
                rec.grown = grown;
            }
        }
        for &(a, z) in spans {
            rec.alias_put(a, z, writer);
        }
        self.refills.refill.alias_counts[0] += cells.len() as u64;
        if !rec.all {
            for &c in &cells {
                if rec.cells.insert(c) {
                    rec.alias_only.insert(c);
                }
            }
        }
        self.refills.refill.epoch += 1;
        if !forfeit.is_empty() {
            self.alias_forfeit(b, &forfeit);
        }
    }

    /// The bytes `spans` of the image at `base` are no longer owed from another surface's image (that image changed or left, or the
    /// image itself was written without the refill first): the cells over them keep today's mark, unproven until a write of their own, and
    /// are owed nothing from the arena that only the alias debt owed them. Cost: one pass over the cells the spans meet.
    pub(super) fn alias_forfeit(&mut self, base: u64, spans: &[(u64, u64)]) {
        if spans.is_empty() {
            return;
        }
        let cells = self.active.surfaces.get(&base).map(|e| e.cells_meeting(spans));
        let plane = self.own_stencil_plane(base);
        // The owed layers of the stencil plane whose bytes the spans meet are given up too (their cells are in `cells`: today's mark).
        let stencil = self.stencil_owed_meeting(base, spans);
        if let Some(rec) = self.refills.refill.stale.get_mut(&base) {
            for &(a, b) in spans {
                rec.alias_subtract(a, b);
            }
            for y in &stencil {
                rec.stencil.remove(y);
            }
            match &cells {
                Some(Some(c)) => {
                    for k in c {
                        if rec.alias_only.remove(k) {
                            rec.cells.remove(k);
                        }
                    }
                }
                _ => {
                    let only = std::mem::take(&mut rec.alias_only);
                    for k in only {
                        rec.cells.remove(&k);
                    }
                }
            }
            if rec.cells.is_empty() && !rec.all && rec.stencil.is_empty() && !rec.owes_stencil(plane) {
                self.refills.refill.stale.remove(&base);
            }
        }
        match cells {
            Some(c) => {
                self.refills.refill.alias_counts[2] += c.as_ref().map_or(1, |c| c.len() as u64);
                self.take_from_partner(base, c.map_or(Marks::Whole, Marks::Cells));
            }
            // A parked image over those bytes cannot come back by `Restore`: its record was made of a writer that is gone.
            None => {
                use ash::vk::Handle as _;
                let ledger::Contents { parked, parked_shadow, .. } = &mut self.contents;
                if let Some(list) = parked.get_mut(&base) {
                    for p in list.iter_mut() {
                        p.shadowed = true;
                        ledger::note_shadow(parked_shadow, (base, p.e.image.as_raw()), spans);
                    }
                }
            }
        }
        self.refills.refill.epoch += 1;
    }

    /// The image of the surface at `writer` left the store or was replaced by another image: the images owed bytes of it keep today's mark.
    /// Cost: one pass over the records, only while one holds alias spans.
    pub(super) fn alias_source_left(&mut self, writer: u64) {
        if self.refills.refill.stale.is_empty() || !self.refills.refill.stale.values().any(|r| r.alias.iter().any(|s| s.2 == writer)) {
            return;
        }
        let owed: Vec<(u64, Vec<(u64, u64)>)> = self.refills.refill.stale.iter()
            .map(|(b, r)| (*b, r.alias.iter().filter(|s| s.2 == writer).map(|s| (s.0, s.1)).collect::<Vec<_>>()))
            .filter(|(_, v)| !v.is_empty()).collect();
        for (b, spans) in owed {
            self.alias_forfeit(b, &spans);
        }
    }

    /// A write of the surface at `canon` that reached `reach` while it is owed bytes of other surfaces there. `whole`: the write overwrote every
    /// byte of the cells it reached (a clear, a whole cover): the debts over them are paid, nothing is owed them. Otherwise the refill before
    /// the write did not run (a route that skips it), so those debts are given up and the cells keep today's mark.
    pub(super) fn alias_own_debt(&mut self, canon: u64, reach: &Reach, whole: bool) {
        let Some(rec) = self.alias_record(canon) else { return };
        // A write of the image itself over its owed stencil layers: the write that reached them is not known to have overwritten them whole, the debts are given up.
        let own_stencil: Vec<(u64, u64)> = match (reach, self.active.surfaces.get(&canon).and_then(|e| e.depth_layout).and_then(|d| d.stencil)) {
            (Reach::Spans(w), Some(plane)) if !rec.stencil.is_empty() => rec.stencil.iter().filter_map(|&y| plane.layer_range(y)).map(|r| (r.base, r.base.saturating_add(r.len)))
                .filter(|&(a, z)| w.iter().any(|&(wa, wz)| wa < z && a < wz)).collect(),
            (Reach::Unknown, Some(plane)) => rec.stencil.iter().filter_map(|&y| plane.layer_range(y)).map(|r| (r.base, r.base.saturating_add(r.len))).collect(),
            _ => Vec::new(),
        };
        if !own_stencil.is_empty() {
            self.alias_forfeit(canon, &own_stencil);
        }
        let Some(rec) = self.alias_record(canon) else { return };
        let spans: Vec<(u64, u64)> = match reach {
            Reach::Unknown => rec.alias.iter().map(|s| (s.0, s.1)).collect(),
            // Only the bytes the write reached: the cells over them are the ones it may have written.
            Reach::Spans(w) => rec.alias.iter().flat_map(|s| w.iter().filter_map(move |&(a, z)| {
                let (a, z) = (a.max(s.0), z.min(s.1));
                (a < z).then_some((a, z))
            })).collect(),
        };
        if !whole {
            self.alias_forfeit(canon, &spans);
            return;
        }
        let cells = self.active.surfaces.get(&canon).and_then(|e| e.cells_meeting(&spans));
        let plane = self.own_stencil_plane(canon);
        if let Some(rec) = self.refills.refill.stale.get_mut(&canon) {
            for &(a, b) in &spans {
                rec.alias_subtract(a, b);
            }
            let only: Vec<(u32, u32)> = rec.alias_only.iter().copied().filter(|k| cells.as_ref().is_none_or(|c| c.contains(k))).collect();
            for k in only {
                rec.alias_only.remove(&k);
                rec.cells.remove(&k);
            }
            if rec.cells.is_empty() && !rec.all && rec.stencil.is_empty() && !rec.owes_stencil(plane) {
                self.refills.refill.stale.remove(&canon);
            }
        }
        self.refills.refill.epoch += 1;
    }

    /// The guest spans of the layer `range` of the surface at `base` that the layer sync must not write back (`sync_to_arena_of`), added to
    /// `theirs` (sorted and merged): while a refill of image P is served (`Refill::sync_for`), the bytes of another surface that P is not
    /// owed from it, and the bytes P is owed from others; otherwise the bytes `base` itself is owed from another surface's image (its own copy
    /// of them is older). Cost: one pass over the record's spans, none while nothing is owed.
    pub(super) fn alias_spans_into(&self, base: u64, range: GuestRange, mut theirs: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
        let end = range.base.saturating_add(range.len);
        let served = self.refills.refill.sync_for.filter(|p| *p != base).and_then(|p| self.alias_record(p)).filter(|r| !r.alias.is_empty());
        if let Some(rec) = served {
            // Only the writer's own bytes that the image is owed: everything else of this layer is the image's or the arena's.
            let mut at = range.base;
            for &(a, z, _) in rec.alias.iter().filter(|s| s.2 == base && s.1 > range.base && s.0 < end) {
                let (a, z) = (a.max(range.base), z.min(end));
                if a > at {
                    theirs.push((at, a));
                }
                at = at.max(z);
            }
            if at < end {
                theirs.push((at, end));
            }
        } else if let Some(rec) = self.alias_record(base).filter(|r| !r.alias.is_empty()) {
            theirs.extend(rec.alias.iter().filter(|s| s.1 > range.base && s.0 < end).map(|s| (s.0.max(range.base), s.1.min(end))));
        } else {
            return theirs;
        }
        theirs.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(theirs.len());
        for (a, z) in theirs {
            match merged.last_mut() {
                Some(l) if l.1 >= a => l.1 = l.1.max(z),
                _ => merged.push((a, z)),
            }
        }
        merged
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    #[inline(always)]
    pub(super) fn note_refill<I: Iterator<Item = (u32, u32)>>(&mut self, base: u64, copied: impl FnOnce() -> I) {
        self.contents.ledger.diagnostics.record(|out| {
            for (level, layer) in copied() {
                let work = ImageWork::Refill(base, level, layer);
                out.completed.extend([ImageCheck::RefillSource, ImageCheck::RefillStaging, ImageCheck::RefillUpload].map(|check| (work, check)));
            }
        });
    }

    /// See [`ImageStore::refill_watch_begin`].
    pub(super) fn refill_watch_begin(&mut self) {
        self.refills.refill.watch = Some(Vec::new());
    }

    /// See [`ImageStore::refill_watch_end`].
    pub(super) fn refill_watch_end(&mut self) -> Vec<RefillUse> {
        self.refills.refill.watch.take().unwrap_or_default()
    }

    /// See [`ImageStore::refill_owed`]. Cost: one emptiness test while nothing is marked; else, per use of the group, one T# decode and one
    /// lookup of the image's record.
    pub(super) fn refill_owed(&self, uses: &[RefillUse]) -> bool {
        let idle = self.refills.refill.is_idle();
        if idle && self.refills.meta.is_empty() {
            return false;
        }
        uses.iter().any(|u| match *u {
            RefillUse::ColorMeta { lo, hi } => self.refills.meta.find(lo, hi) != metaclear::Found::None,
            _ if idle => false,
            RefillUse::Texture { tsharp, write, uses } => match self.refill_texture_view(&tsharp, write, uses) {
                Some(TextureUse::Cells(base, levels, layers)) => self.refill_view_owed(base, levels, layers),
                Some(TextureUse::Plane(base)) => self.refills.refill.stencil.contains(&base),
                None => false,
            },
            RefillUse::Target { base, level, layers } => self.refill_view_owed(base, (level, level), layers) || self.stencil_owed(base)
                || self.active.surfaces.get(&base).and_then(|e| e.stencil).is_some_and(|(plane, _)| self.refills.refill.stencil.contains(&plane)),
            RefillUse::Slots { epoch } => self.refill_slots_owed(epoch),
        })
    }
}

/// Tests of the carry keep of a compressed image's owed cells (unit N21-DC, fixlist L5). Not run by the lane (G484).
#[cfg(test)]
pub(super) mod carry_compressed_tests {
    use super::*;
    use crate::gpu::native_frame::images::tests::refill::{entry, layout_of, Arn};
    use crate::gpu::native_frame::issue::seam::fakes::NoteRecorder;
    use crate::gpu::native_frame::issue::seam::HoleSink;

    pub(in crate::gpu::native_frame::images) const BASE: u64 = 0x10_0000;

    pub(in crate::gpu::native_frame::images) struct Quiet;
    impl HoleSink for Quiet {
        fn hole(&mut self, _h: Hole) {}
    }

    /// A store holding one RGBA8 surface at `BASE` (3 levels, 2 layers) whose cell (level 1, layer 0) a recorded buffer write left owed, and that became
    /// DCC afterwards (`metadata`), so the plan refuses it as compressed. `carry` is the store's live-carry switch.
    pub(in crate::gpu::native_frame::images) fn owed_compressed(carry: bool) -> (NativeImages, Arn) {
        let layout = layout_of(27, 56, 512, 512, 3, 2);
        let ss = layout.slice_size;
        let mut s = NativeImages::new();
        s.surf_insert(BASE, entry(BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Texture, 3, 2));
        s.refills.transfer_caps = Some(TransferCaps::default());
        let a = Arn::new(BASE, 4 * ss as usize);
        let (lo, hi) = match s.active.surfaces[&BASE].reach(Some((1, 1, (0, 1)))) {
            Reach::Spans(v) if v.len() == 1 => v[0],
            other => panic!("a cell gives one span, not {other:?}"),
        };
        let r = GuestRange { base: lo, len: hi - lo };
        a.record_device_write(r);
        ImageStore::memory_written(&mut s, r);
        s.active.surfaces.get_mut(&BASE).unwrap().metadata = true;
        s.stand.carry = carry;
        (s, a)
    }

    /// Strict (carry off): the owed compressed cell is refused by name, its debt stays, nothing is counted. Carry: the use is Ok, the cell's debt is dropped,
    /// nothing is recorded, and the cell is counted as `stand_in:image_guest_bytes_compressed_owed` beside the refusal's own name.
    #[test]
    fn carry_keeps_an_owed_compressed_cell_as_held_and_counts_it_while_strict_still_refuses() {
        let (mut s, a) = owed_compressed(false);
        let (mut sink, mut rec) = (Quiet, NoteRecorder::default());
        assert_eq!(s.refill_view_for_use(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (1, 1), (0, 1), false), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
        assert!(s.refills.refill.record(BASE).is_some(), "a refused use keeps the debt");
        assert!(s.take_stand_ins().is_empty(), "strict counts nothing");
        s.active.surfaces.clear();

        let (mut s, a) = owed_compressed(true);
        let (mut sink, mut rec) = (Quiet, NoteRecorder::default());
        assert_eq!(s.refill_view_for_use(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (1, 1), (0, 1), false), Ok(()));
        assert!(s.refills.refill.record(BASE).is_none(), "the owed cell is kept as held: its debt is dropped");
        assert!(rec.0.is_empty(), "{:?}", rec.0);
        let notes = s.take_stand_ins();
        assert!(notes.contains(&(format!("stand_in:{COMPRESSED_OWED}"), BASE)), "{notes:?}");
        assert!(notes.contains(&(name::IMAGE_GUEST_BYTES_COMPRESSED.to_string(), BASE)), "{notes:?}");
        s.active.surfaces.clear();
    }

    /// Fixlist L5 (unit N20-DC2): the owed compressed cell that another surface's write also owes (an alias span of the record covers its bytes, the cell is owed by a buffer
    /// write too, so it is not `alias_only` and the plan refuses it as compressed): carry keeps it as held, counts it, drops its debt and the alias span over its bytes
    /// (`refill_cleared`); a second owed cell over its own alias span, outside the asked view, keeps both its debt and its span. Strict refuses and keeps both debts.
    #[test]
    fn carry_keeps_an_owed_compressed_cell_an_alias_span_covers_and_leaves_the_other_cells_alias_alone() {
        for carry in [false, true] {
            let (mut s, a) = owed_compressed(carry);
            let spans = |s: &NativeImages| {
                let e = &s.active.surfaces[&BASE];
                (e.cell_span(1, 0).expect("cell (1, 0) has bytes"), e.cell_span(2, 0).expect("cell (2, 0) has bytes"))
            };
            let ((a1, z1), (a2, z2)) = spans(&s);
            {
                let rec = s.refills.refill.stale.get_mut(&BASE).expect("the owed cell has a record");
                rec.alias_put(a1, z1, 0x2000_0000);
                rec.alias_put(a2, z2, 0x3000_0000);
                rec.cells.insert((2, 0));
                rec.alias_only.insert((2, 0));
            }
            let (mut sink, mut rec) = (Quiet, NoteRecorder::default());
            let result = s.refill_view_for_use(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (1, 1), (0, 1), false);
            let record = s.refills.refill.record(BASE).expect("a record is left: the cell outside the view is still owed");
            assert!(record.alias_meets_span(a2, z2) && record.cells.contains(&(2, 0)), "carry {carry}: the cell outside the view keeps its debt and its span");
            if carry {
                assert_eq!(result, Ok(()));
                assert!(!record.cells.contains(&(1, 0)) && !record.alias_meets_span(a1, z1), "the kept cell lost its debt and its alias span");
                assert!(rec.0.is_empty(), "{:?}", rec.0);
                let notes = s.take_stand_ins();
                assert!(notes.contains(&(format!("stand_in:{COMPRESSED_OWED}"), BASE)), "{notes:?}");
            } else {
                assert_eq!(result, Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
                assert!(record.cells.contains(&(1, 0)) && record.alias_meets_span(a1, z1), "strict keeps the refused cell's debt and span");
                assert!(s.take_stand_ins().is_empty());
            }
            s.active.surfaces.clear();
        }
    }

    /// Where it must change nothing: a carry store with no owed cell does nothing and counts nothing, and a cell outside the asked view keeps its debt.
    #[test]
    fn carry_keep_changes_nothing_where_no_asked_cell_is_owed() {
        let (mut s, a) = owed_compressed(true);
        let (mut sink, mut rec) = (Quiet, NoteRecorder::default());
        // Level 2 holds no owed cell: the plan has nothing to refill and nothing is counted; the owed cell of level 1 keeps its debt.
        assert_eq!(s.refill_view_for_use(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE, (2, 2), (0, 1), false), Ok(()));
        assert!(s.take_stand_ins().is_empty());
        assert!(s.refills.refill.record(BASE).is_some());
        // A base the store does not hold has no debt at all.
        assert_eq!(s.refill_view_for_use(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE + 0x2000_0000, (0, 0), (0, 1), false), Ok(()));
        assert!(s.take_stand_ins().is_empty());
        assert!(rec.0.is_empty(), "{:?}", rec.0);
        s.active.surfaces.clear();
    }
}
