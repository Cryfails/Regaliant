//! CP evidence belongs to the replay frame. Reader-owned batches avoid a
//! shared lock during packet execution, including repeated wait polls.
use super::LabelBook;
use parking_lot::Mutex;
use rdna::seal::{Evaluation, Input, On, WitnessBatch};
use std::collections::BTreeMap;
use std::sync::{Arc, Weak};

static CAPTURES: Mutex<BTreeMap<usize, Weak<FrameCapture>>> = Mutex::new(BTreeMap::new());

struct FrameCapture {
    id: u64,
    batches: Mutex<Vec<WitnessBatch>>,
}

/// The registration covers the queue walk. The existing shared label book
/// identifies the frame to each independently constructed queue reader.
pub(crate) struct Capture {
    book: Arc<LabelBook>,
    frame: Arc<FrameCapture>,
}

fn key(book: &Arc<LabelBook>) -> usize {
    Arc::as_ptr(book) as usize
}

impl Capture {
    pub(in crate::gpu::native_frame) fn start(book: &Arc<LabelBook>, id: u64) -> Self {
        let frame = Arc::new(FrameCapture { id, batches: Mutex::new(Vec::new()) });
        let prior = CAPTURES.lock().insert(key(book), Arc::downgrade(&frame));
        assert!(prior.is_none(), "duplicate CP seal frame registration");
        Self { book: book.clone(), frame }
    }

    pub(in crate::gpu::native_frame) fn finish(self) -> Vec<WitnessBatch> {
        std::mem::take(&mut *self.frame.batches.lock())
    }

    /// The frame's handle for its per-command fold (fixm4mem3).
    pub(in crate::gpu::native_frame) fn source(&self) -> Source {
        Source(self.frame.clone())
    }
}

/// The batches the queue readers handed over so far, taken by the frame's per-command fold.
pub(crate) struct Source(Arc<FrameCapture>);

impl Source {
    pub(in crate::gpu::native_frame) fn take(&self) -> Vec<WitnessBatch> {
        std::mem::take(&mut *self.0.batches.lock())
    }
}

/// A reader hands its committed evidence to the frame once it holds this many witnesses (fixm4mem3):
/// one lock per chunk, not per evaluation, and a reader's held batch stays bounded.
const HAND_OVER_EVENTS: usize = 4_096;

impl Drop for Capture {
    fn drop(&mut self) {
        CAPTURES.lock().remove(&key(&self.book));
    }
}

pub(crate) struct Queue {
    frame: Option<Arc<FrameCapture>>,
    batch: WitnessBatch,
}

impl Queue {
    pub(in crate::gpu::native_frame) fn attach(book: &Arc<LabelBook>) -> Self {
        let frame = CAPTURES.lock().get(&key(book)).and_then(Weak::upgrade);
        Self { frame, batch: WitnessBatch::default() }
    }

    pub(in crate::gpu::native_frame) fn begin(
        &mut self, input: impl FnOnce(u64) -> Input,
    ) -> Option<Evaluation<'_, On>> {
        let frame = self.frame.as_ref()?;
        let id = frame.id;
        // No evaluation is pending here (it would borrow the batch): the committed chunk moves whole,
        // each replay attempt with its own events.
        if self.batch.committed_len() >= HAND_OVER_EVENTS {
            frame.batches.lock().push(self.batch.take_committed());
        }
        Some(Evaluation::begin(&mut self.batch, || input(id)))
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        if let Some(frame) = &self.frame {
            frame.batches.lock().push(std::mem::take(&mut self.batch));
        }
    }
}
