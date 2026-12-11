//! Picture evidence is selected once, before constructing the replay consumers.

use super::{FramePictures, Reads, descriptor::Ring};
use crate::gpu::native_frame::file_host::Save;
use std::{cell::RefCell, path::{Path, PathBuf}, sync::Arc};

pub(crate) struct Off;
pub(crate) struct Record;

#[derive(Default)]
pub(crate) struct DescriptorState {
    ring: Option<Ring>,
    issue: Option<String>,
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Off {}
    impl Sealed for super::Record {}
}

pub(crate) trait Policy: sealed::Sealed + 'static {
    const ENABLED: bool;
    type Reads: Default;
    type Ring: Default;
    type Output;
    type Frame;

    fn output(path: &Path) -> Self::Output;
    fn frame(output: &Self::Output, save: &Arc<Save>, index: usize) -> Result<Self::Frame, String>;
    fn finish(frame: Self::Frame, index: usize) -> Result<(), String>;
    fn note(reads: &Self::Reads, base: impl FnOnce() -> u64);
    fn take(reads: &mut Self::Reads) -> Reads;
    fn note_resolver(reads: &mut Self::Reads);
    fn reset_ring(ring: &mut Self::Ring, address: u64);
    fn note_setup(frame: &mut Self::Frame, ring: &Self::Ring);
    fn ring(ring: &Self::Ring) -> Option<&Ring>;
    fn ring_mut(ring: &mut Self::Ring) -> Option<&mut Ring>;
    fn drain(ring: &mut Self::Ring);
    fn collecting(frame: &mut Self::Frame) -> &mut FramePictures;
}

impl Policy for Off {
    const ENABLED: bool = false;
    type Reads = ();
    type Ring = ();
    type Output = ();
    type Frame = ();

    fn output(_: &Path) {}
    fn frame(_: &(), _: &Arc<Save>, _: usize) -> Result<(), String> { Ok(()) }
    fn finish(_: (), _: usize) -> Result<(), String> { Ok(()) }
    #[inline(always)]
    fn note(_: &(), _: impl FnOnce() -> u64) {}
    fn take(_: &mut ()) -> Reads { unreachable!("picture reads disabled") }
    fn note_resolver(_: &mut ()) {}
    fn reset_ring(_: &mut (), _: u64) {}
    fn note_setup(_: &mut (), _: &()) {}
    fn ring(_: &()) -> Option<&Ring> { None }
    fn ring_mut(_: &mut ()) -> Option<&mut Ring> { None }
    #[inline(always)]
    fn drain(_: &mut ()) {}
    fn collecting(_: &mut ()) -> &mut FramePictures { unreachable!("picture output disabled") }
}

impl Policy for Record {
    const ENABLED: bool = true;
    type Reads = RefCell<Reads>;
    type Ring = DescriptorState;
    type Output = PathBuf;
    type Frame = FramePictures;

    fn output(path: &Path) -> PathBuf { path.to_owned() }

    fn frame(output: &PathBuf, save: &Arc<Save>, index: usize) -> Result<FramePictures, String> {
        FramePictures::new(output, save.clone(), index)
    }

    fn finish(frame: FramePictures, index: usize) -> Result<(), String> {
        println!("frame {index}: PRT pictures: {}", frame.finish()?);
        Ok(())
    }

    fn note(reads: &Self::Reads, base: impl FnOnce() -> u64) {
        reads.borrow_mut().bases.insert(base());
    }

    fn take(reads: &mut Self::Reads) -> Reads { std::mem::take(reads.get_mut()) }

    fn note_resolver(reads: &mut Self::Reads) { reads.get_mut().resolver = true; }

    fn reset_ring(state: &mut DescriptorState, address: u64) {
        if let Some(ring) = &mut state.ring {
            ring.clear_frame();
        } else if state.issue.is_none() {
            match picture_ring(address) {
                Ok(ring) => state.ring = Some(ring),
                Err(reason) => state.issue = Some(reason),
            }
        }
    }

    fn note_setup(frame: &mut FramePictures, state: &DescriptorState) {
        if let Some(reason) = &state.issue {
            frame.setup_issue(reason);
        }
    }

    fn ring(state: &DescriptorState) -> Option<&Ring> { state.ring.as_ref() }
    fn ring_mut(state: &mut DescriptorState) -> Option<&mut Ring> { state.ring.as_mut() }
    fn drain(state: &mut DescriptorState) {
        if let Some(ring) = &mut state.ring {
            ring.drain_after_fence();
        }
    }

    fn collecting(frame: &mut FramePictures) -> &mut FramePictures { frame }
}

fn picture_ring(address: u64) -> Result<Ring, String> {
    if address == 0 {
        return Err("prt_picture_descriptor_ring_no_address".into());
    }
    super::super::resolve::picture_pipeline()?;
    Ring::new()
}

#[cfg(test)]
impl DescriptorState {
    pub fn install_test_ring(&mut self, ring: Ring) { self.ring = Some(ring); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_picture_operands_are_lazy_and_state_has_no_payload() {
        assert_eq!(std::mem::size_of::<(<Off as Policy>::Reads, <Off as Policy>::Ring,
            <Off as Policy>::Output, <Off as Policy>::Frame)>(), 0);
        Off::note(&(), || panic!("evaluated a picture operand"));
    }

    #[test]
    fn picture_reads_are_deduplicated_and_taken_per_command() {
        let mut reads = <Record as Policy>::Reads::default();
        for base in [13, 8, 13] {
            Record::note(&reads, || base);
        }
        Record::note_resolver(&mut reads);
        let first = Record::take(&mut reads);
        assert_eq!(first.bases.into_iter().collect::<Vec<_>>(), [8, 13]);
        assert!(first.resolver);
        let next = Record::take(&mut reads);
        assert!(next.bases.is_empty());
        assert!(!next.resolver);
    }
}
