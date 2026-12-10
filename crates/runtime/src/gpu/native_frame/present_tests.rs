//! The sink's flip identity, driven through the reader with a fake host (no Vulkan, no game): the flip number the sink gets is the video-out
//! receipt's `display_ordinal`, whatever another thread queued before it and however many tries a full flip queue took.

use super::tests::SERIAL;
use super::{Flip, Lost, Mailbox, PresentSink};
use crate::gpu::native_frame::effects::{ERR_FLIP_QUEUE_FULL, LabelBook, SparseHost};
use crate::gpu::native_frame::reader::Reader;
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use std::sync::Arc;

const BASE: u64 = 0x4_0000_0000;

/// A private FLIP packet (`handle`, `index`, no arg), as the title's command library writes it.
fn flip_packet(handle: u32, index: i32) -> Vec<u32> {
    let payload = [DS_MAGIC, pop::FLIP, handle, index as u32, 0, 0, 0];
    let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (op::NOP << 8)];
    v.extend_from_slice(&payload);
    v
}

struct Rig {
    host: Arc<SparseHost>,
    reader: Reader,
    mailbox: Arc<Mailbox>,
    at: u64,
}

impl Rig {
    fn new() -> Rig {
        let host = Arc::new(SparseHost::new());
        let mut reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
        let mailbox = Arc::new(Mailbox::new());
        reader.sink = Some(Arc::new(PresentSink::new(mailbox.clone())));
        Rig { host, reader, mailbox, at: BASE }
    }

    /// Runs one FLIP packet and returns the flip the sink posted (None: none was).
    fn flip(&mut self, index: i32) -> Option<Flip> {
        let words = flip_packet(1, index);
        self.host.put(self.at, &words);
        self.reader.run(self.at, words.len() as u32);
        self.at += 0x1000;
        self.mailbox.close();
        let got = self.mailbox.take();
        // (Reopen: `close` is final for `take`, so a fresh mailbox is the next flip's.)
        let mailbox = Arc::new(Mailbox::new());
        self.reader.sink = Some(Arc::new(PresentSink::new(mailbox.clone())));
        self.mailbox = mailbox;
        got
    }
}

#[test]
fn sink_gets_the_receipt_ordinal_after_a_foreign_enqueue_and_a_full_queue_retry() {
    let _g = SERIAL.lock();
    let mut rig = Rig::new();
    rig.host.set_wait_budget(std::time::Duration::from_secs(20));
    // Video-out's own numbering (`videoout.rs` receipt test): the first flip is number 501; a CPU flip another thread queued takes 502; the
    // next GPU flip after a queue that was full for two tries is number 503, and a try that failed took no number.
    rig.host.ordinals.lock().extend([501, 503, 504]);
    let first = rig.flip(2).expect("the sink got the flip");
    assert_eq!(first.ordinal, 501, "the receipt's number, not a count of the sink's own calls (1)");
    let full = ERR_FLIP_QUEUE_FULL;
    rig.host.fail_flips(&[full, full]);
    let retried = rig.flip(3).expect("the retried flip reached the sink");
    assert_eq!(retried.ordinal, 503, "the foreign flip's number 502 is skipped; the failed tries took none");
    assert_ne!(retried.ordinal, first.ordinal + 1, "not the previous flip plus one");
    let third = rig.flip(2).unwrap();
    assert_eq!(third.ordinal, 504);
    assert_eq!(rig.host.flip_log.lock().len(), 3, "three flips were accepted, the failed tries are not flips");
    // Must change nothing: with no foreign flip the receipt is the host's own count and the numbers are consecutive.
    let mut plain = Rig::new();
    let got: Vec<u64> = (0..3).map(|_| plain.flip(1).unwrap().ordinal).collect();
    assert_eq!(got, vec![1, 2, 3]);
}

#[test]
fn a_blank_flip_reaches_the_sink_with_its_receipt_ordinal_and_no_buffer() {
    let _g = SERIAL.lock();
    let mut rig = Rig::new();
    rig.host.ordinals.lock().extend([10, 12]);
    let blank = rig.flip(-1).expect("the sink got the blank flip");
    assert_eq!((blank.ordinal, blank.address, blank.width, blank.height), (10, 0, 0, 0));
    assert_eq!(blank.refusal(), Some(Lost::Blank), "named present_flip_blank by the worker, the last picture stays");
    // A flip of a buffer after it is sized and shown.
    let shown = rig.flip(2).unwrap();
    assert_eq!(shown.ordinal, 12);
    assert_eq!(shown.refusal(), None);
}
