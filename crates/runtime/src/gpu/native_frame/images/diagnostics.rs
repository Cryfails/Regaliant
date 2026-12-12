//! Image history for the diagnostic replay selected at session setup.

use super::super::prtpics::policy::{Off, Policy};
use super::ledger::{Observed, ObservedRows};
use super::{Entry, ImageDiagnostics, targets};
use super::super::issue::allwhy::what_if::wifimg;
use std::collections::{BTreeSet, HashMap};

#[path = "sheet.rs"]
pub(super) mod sheet;
#[path = "standin.rs"]
pub(super) mod standin;
#[path = "tool_rgba8.rs"]
pub(super) mod tool_rgba8;

#[derive(Default)]
pub(super) struct FrameCensus {
    /// This frame's first touches of surfaces of earlier frames: kept, kept named, replaced; and of those, by whether
    /// native had written the surface.
    pub(super) touches: [u32; 3],
    pub(super) touches_native: [u32; 3],
    /// What the frame's fills did (for the frame's text), without repeats.
    pub(super) fill_lines: Vec<String>,
    /// Replay text of `--run-all` only: why a target with DCC or HTILE metadata kept its start hole (`target_meta_why`) and what a DCC
    /// storage view's program uses, one line each.
    pub(super) target_lines: Vec<String>,
    /// Saved planes uploaded with layout taken from the bind that requested them.
    pub(super) saved_layout_from_consumer: u64,
    /// The frame's census count of the T# uses the survey met, by RESOURCE_LEVEL (w2 bit 31): [0, all] (desc-0158; `census_names`). Kept only when
    /// the census tool asked (`counts.on()`): a store of the game adds nothing but that one flag test per use.
    pub(super) rl_uses: [std::cell::Cell<u64>; 2],
    /// The frame's census counts of the T# bits read and ignored (`tsharp::inert_notes`, covdesc2t; `census_names`): one count per use per row. Kept only when the
    /// census tool asked.
    pub(super) t_inert: [std::cell::Cell<u64>; 13],
    /// The commands (their `set_command` sequence numbers) of this frame with at least one RESOURCE_LEVEL 0 T# use, for the census text only.
    pub(super) rl_cmds: std::cell::RefCell<BTreeSet<u64>>,
    /// The shader objects (by handle) the frame's draws and dispatches ran whose f32 denormals the device decides (`ImageStore::note_float_module`):
    /// the census row `float_denorm32_device_choice`. Kept only when the census tool asked.
    pub(super) float_left: BTreeSet<u64>,
    /// The frame's census count of the DCC textures cleared by a nonzero code in the T#'s own format (`name::TEXTURE_DCC_CLEAR_VIEW_FORMAT`): counted only when the census tool asked.
    pub(super) dcc_view_clears: u64,
    /// The part of `dcc_view_clears` whose mixed code was read with the swap bit clear (`name::TEXTURE_DCC_CLEAR_REVERSED_SWAP`).
    pub(super) dcc_reversed_clears: u64,
    /// The frame's DCC textures whose metadata a fill covers in part only (`name::TEXTURE_DCC_FILL_PARTIAL`), by the first byte of the metadata range:
    /// the census count is the number of ranges, so a texture met by several draws counts once. Kept only when the census tool asked.
    pub(super) dcc_partial: BTreeSet<u64>,
    /// The bases of the surfaces the frame put in the store whose layout took the chip-wide pipe input without a game record
    /// (`surf_insert`): the census row `detile_pipes_chip_wide`. Kept only when the census tool asked.
    pub(super) pipes_wide: BTreeSet<u64>,
    /// The frame's count of the buffers its draws and dispatches bound by an arena run (`ImageStore::note_arena_runs`): the census row
    /// `buffer_unbounded_arena_run`. Kept only when the census tool asked.
    pub(super) arena_runs: u64,
    /// The T# bases of the frame's uses of a linear block-compressed T# with a custom pitch (`linearpitch::custom_bc_pitch`): the census row
    /// `texture_linear_bc_pitch_texels`. Kept only when the census tool asked.
    pub(super) bc_pitch_texels: std::cell::RefCell<BTreeSet<u64>>,
    /// The frame's census counts of the compute launch rows (`name::LAUNCH_ROWS`; `ImageStore::note_compute_launch`). Kept only when the census
    /// tool asked.
    pub(super) launch_counts: [u64; 11],
    /// The frame's census counts of the pixel order (`targets::ps_rows`, `ImageStore::note_ps_order`). Kept only when the census tool asked.
    pub(super) ps_order_rows: [u64; targets::ps_rows::COUNT],
}

impl FrameCensus {
    #[inline]
    pub(super) fn reset(&mut self, counts: &mut super::guestsync::Counts, predraw: &mut u64) {
        counts.new_frame();
        self.saved_layout_from_consumer = 0;
        self.rl_uses = Default::default();
        self.t_inert = Default::default();
        self.dcc_view_clears = 0;
        self.dcc_reversed_clears = 0;
        self.dcc_partial.clear();
        self.rl_cmds.get_mut().clear();
        self.float_left.clear();
        self.pipes_wide.clear();
        self.arena_runs = 0;
        self.bc_pitch_texels.get_mut().clear();
        *predraw = 0;
        self.launch_counts = [0; 11];
        self.ps_order_rows = [0; targets::ps_rows::COUNT];
    }
}

pub(super) struct RecorderState<D: ImageDiagnostics> {
    /// Pending statically resolved reads for the current saved-replay command.
    pub(super) prt_reads: <D::Pictures as Policy>::Reads,
    /// The frame's census counts of the buffer readers' queries (`guestsync::Counts`): kept only when the census tool asked, else untouched.
    pub(super) counts: super::guestsync::Counts,
}

impl<D: ImageDiagnostics> Default for RecorderState<D> {
    fn default() -> Self {
        Self {
            prt_reads: Default::default(),
            counts: super::guestsync::Counts::new(D::CENSUS),
        }
    }
}

#[derive(Default)]
pub(crate) struct WithoutAllWhy<const CENSUS: bool>;

pub(crate) type NoDiag = WithoutAllWhy<false>;
pub(crate) type ImageCensusOnly = WithoutAllWhy<true>;

mod sealed {
    pub trait Sealed {}
    impl<const CENSUS: bool> Sealed for super::WithoutAllWhy<CENSUS> {}
    impl Sealed for super::Observed {}
    #[cfg(test)]
    impl Sealed for super::WithoutCensus {}
    impl<D: super::Diagnostics, P: super::Policy> Sealed for super::WithPictures<D, P> {}
    impl<D: super::Diagnostics> Sealed for super::WithImageWhatIf<D> {}
}

pub(crate) struct RangeReplay {
    pub(super) capture: u64,
    pub(super) device_offer: u64,
    pub(super) batch: rdna::seal::WitnessBatch,
    pub(super) texture: Option<rdna::seal::Input>,
}

pub(crate) trait Diagnostics: sealed::Sealed + Default + 'static {
    const ENABLED: bool;
    const CENSUS: bool;
    const WHAT_IF: bool = false;
    const SAVED_REPLAY: bool = false;
    type Parked: Default;
    type Pictures: Policy;

    fn park_observed(&mut self, base: u64, _: &mut wifimg::Visits) -> Self::Parked { self.park(base) }
    fn restore_observed(&mut self, rows: Self::Parked, _: &mut wifimg::Visits) { self.restore(rows); }
    fn advance_parked_observed(
        &self, rows: &mut Self::Parked, base: u64, image: ash::vk::Image, _: &mut wifimg::Visits,
    ) {
        self.advance_parked(rows, base, image);
    }

    fn carry_frame_rows(&mut self, surfaces: &HashMap<u64, Entry>) {
        self.record(|out| out.next_frame(surfaces));
    }

    /// The producer's diagnostic-only operands are evaluated inside this closure.
    fn record(&mut self, event: impl FnOnce(&mut Observed));
    fn state(&self) -> Option<&Observed>;
    fn park(&mut self, base: u64) -> Self::Parked;
    fn restore(&mut self, rows: Self::Parked);
    fn advance_parked(&self, rows: &mut Self::Parked, base: u64, image: ash::vk::Image);

    #[inline(always)]
    fn what_if(&self, _: impl FnOnce(&mut wifimg::Visits)) {}

    fn what_if_visits(&mut self) -> Option<&mut wifimg::Visits> { None }

    #[inline(always)]
    fn begin_range_replay(&mut self, _: Option<(u64, u64)>) {}

    #[inline(always)]
    fn range_replay(&mut self) -> Option<&mut RangeReplay> { None }
}

#[derive(Default)]
pub(crate) struct WithImageWhatIf<D> {
    inner: D,
    visits: std::cell::RefCell<wifimg::Visits>,
    range_replay: Option<RangeReplay>,
}

impl<D: Diagnostics> Diagnostics for WithImageWhatIf<D> {
    const ENABLED: bool = D::ENABLED;
    const CENSUS: bool = D::CENSUS;
    const WHAT_IF: bool = true;
    type Parked = D::Parked;
    type Pictures = D::Pictures;

    fn record(&mut self, event: impl FnOnce(&mut Observed)) { self.inner.record(event) }
    fn state(&self) -> Option<&Observed> { self.inner.state() }
    fn park(&mut self, base: u64) -> Self::Parked {
        self.inner.park_observed(base, self.visits.get_mut())
    }

    fn restore(&mut self, rows: Self::Parked) {
        self.inner.restore_observed(rows, self.visits.get_mut());
    }

    fn advance_parked(&self, rows: &mut Self::Parked, base: u64, image: ash::vk::Image) {
        self.inner.advance_parked_observed(rows, base, image, &mut self.visits.borrow_mut());
    }

    fn carry_frame_rows(&mut self, surfaces: &HashMap<u64, Entry>) {
        let visits = self.visits.get_mut();
        self.inner.record(|out| out.next_frame_with::<true>(surfaces, Some(visits)));
    }

    fn what_if(&self, event: impl FnOnce(&mut wifimg::Visits)) { event(&mut self.visits.borrow_mut()); }
    fn what_if_visits(&mut self) -> Option<&mut wifimg::Visits> { Some(self.visits.get_mut()) }
    fn begin_range_replay(&mut self, identity: Option<(u64, u64)>) {
        self.range_replay = identity.map(|(capture, device_offer)| RangeReplay {
            capture, device_offer, batch: rdna::seal::WitnessBatch::default(), texture: None,
        });
    }
    fn range_replay(&mut self) -> Option<&mut RangeReplay> { self.range_replay.as_mut() }
}

impl<const CENSUS: bool> Diagnostics for WithoutAllWhy<CENSUS> {
    const ENABLED: bool = false;
    const CENSUS: bool = CENSUS;
    type Parked = ();
    type Pictures = Off;

    #[inline(always)]
    fn record(&mut self, _: impl FnOnce(&mut Observed)) {}

    #[inline(always)]
    fn state(&self) -> Option<&Observed> { None }

    #[inline(always)]
    fn park(&mut self, _: u64) -> Self::Parked {}

    #[inline(always)]
    fn restore(&mut self, _: Self::Parked) {}

    #[inline(always)]
    fn advance_parked(&self, _: &mut (), _: u64, _: ash::vk::Image) {}

}

impl Diagnostics for Observed {
    const ENABLED: bool = true;
    const CENSUS: bool = true;
    type Parked = ObservedRows;
    type Pictures = Off;

    #[inline(always)]
    fn record(&mut self, event: impl FnOnce(&mut Observed)) { event(self) }

    fn state(&self) -> Option<&Observed> { Some(self) }

    fn park(&mut self, base: u64) -> Self::Parked { self.take_rows(base) }

    fn restore(&mut self, rows: Self::Parked) { self.restore_rows(rows); }

    fn advance_parked(&self, rows: &mut Self::Parked, base: u64, image: ash::vk::Image) {
        rows.advance(self.frame, base, image);
    }

    fn park_observed(&mut self, base: u64, visits: &mut wifimg::Visits) -> Self::Parked {
        self.take_rows_with(base, visits)
    }

    fn restore_observed(&mut self, rows: Self::Parked, visits: &mut wifimg::Visits) {
        self.restore_rows_with(rows, visits);
    }

    fn advance_parked_observed(
        &self, rows: &mut Self::Parked, base: u64, image: ash::vk::Image, visits: &mut wifimg::Visits,
    ) {
        rows.advance_with::<true>(self.frame, base, image, Some(visits));
    }

}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct WithoutCensus(Observed);

#[cfg(test)]
impl Diagnostics for WithoutCensus {
    const ENABLED: bool = true;
    const CENSUS: bool = false;
    type Parked = ObservedRows;
    type Pictures = Off;

    fn record(&mut self, event: impl FnOnce(&mut Observed)) { self.0.record(event); }
    fn state(&self) -> Option<&Observed> { self.0.state() }
    fn park(&mut self, base: u64) -> Self::Parked { self.0.park(base) }
    fn restore(&mut self, rows: Self::Parked) { self.0.restore(rows); }
    fn advance_parked(&self, rows: &mut Self::Parked, base: u64, image: ash::vk::Image) {
        self.0.advance_parked(rows, base, image);
    }
}

/// Replay can select picture evidence independently of census and writer evidence.
pub(crate) struct WithPictures<D, P>(D, std::marker::PhantomData<P>);

impl<D: Diagnostics, P: Policy> Default for WithPictures<D, P> {
    fn default() -> Self { Self(D::default(), std::marker::PhantomData) }
}

impl<D: Diagnostics, P: Policy> Diagnostics for WithPictures<D, P> {
    const ENABLED: bool = D::ENABLED;
    const CENSUS: bool = D::CENSUS;
    const WHAT_IF: bool = D::WHAT_IF;
    const SAVED_REPLAY: bool = true;
    type Parked = D::Parked;
    type Pictures = P;

    #[inline(always)]
    fn record(&mut self, event: impl FnOnce(&mut Observed)) { self.0.record(event) }
    fn state(&self) -> Option<&Observed> { self.0.state() }
    fn park(&mut self, base: u64) -> Self::Parked { self.0.park(base) }
    fn restore(&mut self, rows: Self::Parked) { self.0.restore(rows); }
    #[inline(always)]
    fn what_if(&self, event: impl FnOnce(&mut wifimg::Visits)) { self.0.what_if(event); }
    fn what_if_visits(&mut self) -> Option<&mut wifimg::Visits> { self.0.what_if_visits() }
    fn carry_frame_rows(&mut self, surfaces: &HashMap<u64, Entry>) {
        self.0.carry_frame_rows(surfaces);
    }

    #[inline(always)]
    fn begin_range_replay(&mut self, identity: Option<(u64, u64)>) { self.0.begin_range_replay(identity); }
    #[inline(always)]
    fn range_replay(&mut self) -> Option<&mut RangeReplay> { self.0.range_replay() }
    fn advance_parked(&self, rows: &mut Self::Parked, base: u64, image: ash::vk::Image) {
        self.0.advance_parked(rows, base, image);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::images::{Ledger, NativeImages, Rows};
    use crate::gpu::native_frame::issue::allwhy::{Census, Collect, ImageWork, ReplayDiagnostics, StrictCensus};
    use std::mem::{size_of, size_of_val};

    #[test]
    fn ordinary_diagnostics_have_no_payload_and_do_not_evaluate_bind_or_copy_operands() {
        super::super::tests::store_defaults::assert_defaults();
        assert_eq!(size_of::<NoDiag>(), 0);
        assert_eq!(size_of::<<NoDiag as Diagnostics>::Parked>(), 0);
        assert_eq!(size_of::<<NoDiag as ReplayDiagnostics>::Frame>(), 0);
        assert_eq!(size_of::<<NoDiag as ReplayDiagnostics>::Totals>(), 0);
        assert_eq!(size_of::<<NoDiag as ReplayDiagnostics>::ReaderPacket>(), 0);
        let mut live = NativeImages::new();
        let strict = NativeImages::<<StrictCensus as ReplayDiagnostics>::Images>::with_diagnostics();
        assert_eq!(size_of_val(&live.contents.ledger.diagnostics), 0);
        assert_eq!(size_of_val(&strict.contents.ledger.diagnostics), 0);
        assert_eq!(size_of::<<<NoDiag as ReplayDiagnostics>::Census as Census>::Tables>(), 0);
        assert_eq!(size_of::<<<StrictCensus as ReplayDiagnostics>::Census as Census>::Tables>(), 4 * size_of::<u64>());
        assert!(!live.census_on() && strict.census_on());
        assert!(size_of::<Ledger<Observed>>() > size_of::<Ledger<NoDiag>>());
        assert!(size_of::<Rows<Observed>>() > size_of::<Rows<NoDiag>>());
        live.note_bind(0, || panic!("checked a diagnostic bind result"), || panic!("copied a diagnostic bind key"));
        live.note_refill::<std::iter::Empty<(u32, u32)>>(0, || panic!("walked diagnostic refill cells"));
        live.refuse_view(0x1000, 0, 0, (0, 1));

        let mut replay = NativeImages::<<Collect as ReplayDiagnostics>::Images>::with_diagnostics();
        replay.note_bind(0, || true, || ImageWork::Target(None));
        replay.note_refill(0, || [(1, 2)].into_iter());
        assert_eq!(replay.contents.ledger.diagnostics.completed.len(), 4);
    }
}
