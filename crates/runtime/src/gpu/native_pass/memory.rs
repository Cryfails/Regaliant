use std::fmt::Write as _;
use std::iter::Sum;

#[derive(Clone, Copy, Default)]
pub(super) struct Usage {
    entries: usize,
    bytes: usize,
}

impl Usage {
    pub(super) fn new(entries: usize, bytes: usize) -> Self {
        Self { entries, bytes }
    }

    pub(super) fn bytes(self) -> usize { self.bytes }
}

impl Sum for Usage {
    fn sum<I: Iterator<Item = Self>>(entries: I) -> Self {
        entries.fold(Self::default(), |total, usage| Self {
            entries: total.entries + usage.entries,
            bytes: total.bytes + usage.bytes,
        })
    }
}

pub(crate) fn private_bytes() -> usize {
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut counters = PROCESS_MEMORY_COUNTERS_EX::default();
    counters.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    let ok = unsafe {
        GetProcessMemoryInfo(GetCurrentProcess(),
            (&mut counters as *mut PROCESS_MEMORY_COUNTERS_EX).cast::<PROCESS_MEMORY_COUNTERS>(),
            counters.cb)
    };
    if ok == 0 { 0 } else { counters.PrivateUsage }
}

pub(crate) fn reserve(hooks: bool, allocate: impl FnOnce() -> usize) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let private_before = private_bytes();
        let bytes = if hooks { allocate() } else { 0 };
        let private_after = private_bytes();
        let hooks = u8::from(hooks);
        crate::info!("NPASS RESERVE hooks={hooks} bytes={bytes} private_before={private_before} private_after={private_after}");
    });
}

struct Snapshot {
    structures: [Usage; 8],
    private_bytes: usize,
    fiber_reinit_live: usize,
    projection_peak: usize,
    issues_peak: usize,
}

impl Snapshot {
    fn read() -> Self {
        use super::readers;
        let (book, versions) = readers::state_memory();
        let (projection, projection_peak, issues_peak) = readers::projection_memory();
        let (register, publications, a10_ring, receipts) = readers::receipt_memory();
        let receipts = [receipts, super::order::memory_usage(), super::witness::memory_usage(),
            super::span::fam2::memory_usage(), super::compare::memory_usage()].into_iter().sum();
        let (fiber_entries, fiber_bytes) = crate::hle::libs::fiber::host_stack_memory();
        Self {
            structures: [book, receipts, versions, projection, a10_ring,
                Usage::new(fiber_entries, fiber_bytes), register, publications],
            private_bytes: private_bytes(),
            fiber_reinit_live: crate::hle::libs::fiber::reinit_live(),
            projection_peak,
            issues_peak,
        }
    }

    fn line(&self, label: &str, epoch: u64) -> String {
        let mut out = format!("NPASS MEM label={label} epoch={epoch}");
        let keys = ["book", "receipts", "versions", "projection", "a10_ring", "fiber", "register", "publications"];
        for (key, usage) in keys.into_iter().zip(self.structures) {
            let Usage { entries, bytes } = usage;
            let _ = write!(out, " {key}_entries={entries} {key}_bytes={bytes}");
        }
        let Self { private_bytes, fiber_reinit_live, projection_peak, issues_peak, .. } = self;
        let _ = writeln!(out, " private_bytes={private_bytes} fiber_reinit_live={fiber_reinit_live} projection_peak={projection_peak} issues_peak={issues_peak}");
        out
    }
}

pub(super) fn report(label: &str, epoch: u64) -> String {
    Snapshot::read().line(label, epoch)
}

#[cfg(test)]
mod tests {
    #[test]
    fn np12_mem_edge() {
        use super::{Snapshot, Usage};
        for (label, epoch, fibers) in [("A", 1, 0), ("R", 2, 49), ("R", 3, 50), ("A4", 4, 0)] {
            let mut structures = [Usage::new(17, 1234); 8];
            structures[5] = Usage::new(fibers, fibers * (1 << 20));
            let line = Snapshot { structures, private_bytes: 31, fiber_reinit_live: 32,
                projection_peak: 33, issues_peak: 34 }.line(label, epoch);
            assert!(line.starts_with(&format!("NPASS MEM label={label} epoch={epoch} ")));
            assert!(line.contains(&format!(" a10_ring_bytes=1234 fiber_entries={fibers} fiber_bytes={} register_entries=17 ", fibers * (1 << 20))));
            assert!(line.ends_with(" private_bytes=31 fiber_reinit_live=32 projection_peak=33 issues_peak=34\n"));
        }
    }

    #[test]
    fn every_memory_counter_is_numeric() {
        let line = super::report("A", 7);
        let [prefix, name, label, rest] = line.trim_end().splitn(4, ' ').collect::<Vec<_>>()[..] else {
            panic!("{line}");
        };
        assert_eq!((prefix, name, label), ("NPASS", "MEM", "label=A"));
        let keys: Vec<_> = rest.split_whitespace().map(|word| {
            let (key, value) = word.split_once('=').unwrap();
            assert!(value.parse::<u64>().is_ok(), "{word}");
            key
        }).collect();
        assert_eq!(keys, [
            "epoch", "book_entries", "book_bytes", "receipts_entries", "receipts_bytes",
            "versions_entries", "versions_bytes", "projection_entries", "projection_bytes",
            "a10_ring_entries", "a10_ring_bytes", "fiber_entries", "fiber_bytes",
            "register_entries", "register_bytes", "publications_entries", "publications_bytes",
            "private_bytes", "fiber_reinit_live", "projection_peak", "issues_peak",
        ]);
    }
}
