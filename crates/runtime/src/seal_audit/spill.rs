//! The what-if report's spool: report text is moved to a buffered file once it
//! grows past one chunk, in the order it was written, so the frame's report is
//! never one String as large as the report (a run-all frame's seal events held
//! in one String grew past the commit limit).
use std::fmt::Write as _;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Text kept in memory before it is moved to the file.
pub(crate) const SPILL_CHUNK: usize = 1 << 20;

pub(crate) struct Spill {
    out: BufWriter<std::fs::File>,
    /// The first write error: kept, never dropped, and named by `finish`.
    error: Option<std::io::Error>,
    bytes: u64,
}

impl Spill {
    pub(crate) fn create(path: &Path) -> std::io::Result<Self> {
        Ok(Self { out: BufWriter::with_capacity(SPILL_CHUNK, std::fs::File::create(path)?), error: None, bytes: 0 })
    }

    /// Moves everything in `text` to the file, in order, and empties it (its capacity stays).
    pub(crate) fn drain(&mut self, text: &mut String) {
        if self.error.is_none()
            && let Err(error) = self.out.write_all(text.as_bytes())
        {
            self.error = Some(error);
        }
        self.bytes += text.len() as u64;
        text.clear();
    }

    /// Drains `text` once it holds a chunk.
    #[inline]
    pub(crate) fn drain_if_full(&mut self, text: &mut String) {
        if text.len() >= SPILL_CHUNK {
            self.drain(text);
        }
    }

    /// Flushes the file. A write error is the named line to put in the report instead.
    pub(crate) fn finish(mut self) -> Result<u64, String> {
        if let Some(error) = self.error.take() {
            return Err(format!("report_spill_failed={error}"));
        }
        match self.out.flush() {
            Ok(()) => Ok(self.bytes),
            Err(error) => {
                let mut line = String::new();
                let _ = write!(line, "report_spill_failed={error}");
                Err(line)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spool keeps the order of the text, moves a full chunk and not a smaller one, and leaves no text behind.
    #[test]
    fn spill_keeps_order_and_drains_only_a_full_chunk() {
        let path = std::env::temp_dir().join(format!("fixm4mem-spill-{}.txt", std::process::id()));
        let mut spill = Spill::create(&path).unwrap();
        let mut text = String::from("# head\n");
        spill.drain_if_full(&mut text);
        assert_eq!(text, "# head\n", "below a chunk the text stays in memory");
        let line = "seal_event=observed x\n";
        let mut want = text.clone();
        while text.len() < SPILL_CHUNK {
            text.push_str(line);
            want.push_str(line);
        }
        spill.drain_if_full(&mut text);
        assert!(text.is_empty());
        text.push_str("# tail\n");
        want.push_str("# tail\n");
        spill.drain(&mut text);
        assert_eq!(spill.finish(), Ok(want.len() as u64));
        let got = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(got == want);
    }
}
