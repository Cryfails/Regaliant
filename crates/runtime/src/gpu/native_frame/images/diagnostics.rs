//! Image history for the diagnostic replay selected at session setup.

use super::super::prtpics::policy::{Off, Policy};
use super::ledger::{Observed, ObservedRows};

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
}

pub(crate) trait Diagnostics: sealed::Sealed + Default + 'static {
    const ENABLED: bool;
    const CENSUS: bool;
    type Parked: Default;
    type Pictures: Policy;

    /// The producer's diagnostic-only operands are evaluated inside this closure.
    fn record(&mut self, event: impl FnOnce(&mut Observed));
    fn state(&self) -> Option<&Observed>;
    fn park(&mut self, base: u64) -> Self::Parked;
    fn restore(&mut self, rows: Self::Parked);
    fn advance_parked(&self, rows: &mut Self::Parked, base: u64, image: ash::vk::Image);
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
    type Parked = D::Parked;
    type Pictures = P;

    #[inline(always)]
    fn record(&mut self, event: impl FnOnce(&mut Observed)) { self.0.record(event) }
    fn state(&self) -> Option<&Observed> { self.0.state() }
    fn park(&mut self, base: u64) -> Self::Parked { self.0.park(base) }
    fn restore(&mut self, rows: Self::Parked) { self.0.restore(rows); }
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
        assert_eq!(size_of::<NoDiag>(), 0);
        assert_eq!(size_of::<<NoDiag as Diagnostics>::Parked>(), 0);
        assert_eq!(size_of::<<NoDiag as ReplayDiagnostics>::Frame>(), 0);
        assert_eq!(size_of::<<NoDiag as ReplayDiagnostics>::Totals>(), 0);
        assert_eq!(size_of::<<NoDiag as ReplayDiagnostics>::ReaderPacket>(), 0);
        let mut live = NativeImages::new();
        let strict = NativeImages::<<StrictCensus as ReplayDiagnostics>::Images>::with_diagnostics();
        assert_eq!(size_of_val(&live.ledger.diagnostics), 0);
        assert_eq!(size_of_val(&strict.ledger.diagnostics), 0);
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
        assert_eq!(replay.ledger.diagnostics.completed.len(), 4);
    }
}
