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
}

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
        let id = self.frame.as_ref()?.id;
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
