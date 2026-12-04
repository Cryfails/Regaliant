//! Whole-range proof for dry prefix accounting. The caller supplies a stable
//! witness under its writer protocol, never an unlocked observation.
use crate::gpu::native_pass::rres_w2::route::ExtraRefusal as Reason;

#[cfg(test)]
const WORD_BYTES: u64 = 64 * crate::gpu::resident::PAGE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Interval { lo: u64, hi: u64 }

impl Interval {
    pub(in crate::gpu) fn covered(base: u64, bytes: u64, bias: u64, offset: u64, available: u64) -> Result<Self, Reason> {
        let need = bias.checked_add(bytes).ok_or(Reason::Full)?;
        let lo = base.checked_sub(bias).ok_or(Reason::Full)?;
        let hi = base.checked_add(bytes).ok_or(Reason::Full)?;
        if bytes == 0 || need > available || offset.checked_add(need).is_none() { return Err(Reason::Full); }
        Ok(Self { lo, hi })
    }

    #[cfg(test)]
    fn words(self) -> impl Iterator<Item = u64> + Clone {
        (self.lo / WORD_BYTES..=(self.hi - 1) / WORD_BYTES).map(|word| word * WORD_BYTES)
    }
}

// The live recorder supplies no exclusion token for its writers. Model the
// required contract only in the private recorder, where every writer below
// uses the same ledger and no operation can bypass it.
#[cfg(test)]
pub(in crate::gpu) mod dry {
    use super::Reason;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::gpu) struct Owner {
        pub thread: u64, pub batch: u64, pub slot: usize, pub command: u64, pub generation: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::gpu) struct Capacity(pub [usize; 5]); // ops, arena words, descriptors, SGPR bytes, indirect bytes

    impl Capacity {
        fn take(&mut self, used: Self) -> Result<(), Reason> {
            if !self.0.iter().zip(used.0).all(|(&free, need)| need <= free) {
                return Err(Reason::Capacity);
            }
            for (free, taken) in self.0.iter_mut().zip(used.0) { *free -= taken; }
            Ok(())
        }
    }

    pub(in crate::gpu) struct Ledger {
        owner: Owner,
        free: Capacity,
        remaining: Option<Capacity>,
        next: [usize; 2],
    }

    impl Ledger {
        pub fn new(owner: Owner, free: Capacity, next: [usize; 2]) -> Self {
            Self { owner, free, remaining: None, next }
        }

        pub fn hold(&mut self, owner: Owner, budget: Capacity) -> Result<(), Reason> {
            if self.owner != owner || self.remaining.is_some() { return Err(Reason::Capacity); }
            self.free.take(budget)?;
            self.remaining = Some(budget);
            Ok(())
        }

        pub fn issue(&mut self, owner: Owner, used: Capacity) -> Result<(), Reason> {
            if self.owner != owner { return Err(Reason::Capacity); }
            self.remaining.as_mut().ok_or(Reason::Capacity)?.take(used)
        }

        pub fn upload(&mut self, owner: Owner, bytes: [usize; 2]) -> Result<[usize; 2], Reason> {
            let [sgpr, indirect] = self.next;
            let sgpr_at = sgpr.checked_next_multiple_of(4).ok_or(Reason::Capacity)?;
            let ind_at = if bytes[1] == 0 { indirect } else { indirect.checked_next_multiple_of(4).ok_or(Reason::Capacity)? };
            let sgpr_end = sgpr_at.checked_add(bytes[0]).ok_or(Reason::Capacity)?;
            let ind_end = ind_at.checked_add(bytes[1]).ok_or(Reason::Capacity)?;
            self.issue(owner, Capacity([0, 0, 0, sgpr_end - sgpr, ind_end - indirect]))?;
            self.next = [sgpr_end, ind_end];
            Ok([sgpr_at, ind_at])
        }

        pub fn old(&mut self, owner: Owner, used: Capacity) -> Result<(), Reason> {
            if self.owner != owner { return Err(Reason::Capacity); }
            // The old uploader cannot allocate behind a live prefix. A
            // partially filled reservation can then return only its tail.
            if self.remaining.is_some() && (used.0[3] != 0 || used.0[4] != 0) {
                return Err(Reason::Capacity);
            }
            self.free.take(used)
        }

        pub fn close(&mut self, current: Owner, next: Owner) -> Result<Capacity, Reason> {
            if self.owner != current { return Err(Reason::Capacity); }
            if let Some(unused) = self.remaining.take() {
                for (free, returned) in self.free.0.iter_mut().zip(unused.0) { *free += returned; }
            }
            self.owner = next;
            Ok(self.free)
        }
    }
}

/// Validate prior answers after a later run. Slice length is exact: a
/// two-endpoint stamp cannot prove an interior generation word.
#[cfg(test)]
fn revalidate(
    interval: Interval, stamps: &[u32], mut current: impl FnMut(u64) -> u32,
    map_and_want_same: bool, backed: bool, writer_clear: bool, shadow_and_rendering_same: bool,
) -> Result<(), Reason> {
    if !shadow_and_rendering_same { return Err(Reason::Shadow); }
    let words = interval.words();
    if !map_and_want_same || !backed || !writer_clear || words.clone().count() != stamps.len()
        || !words.zip(stamps).all(|(address, stamp)| current(address) == *stamp)
    {
        return Err(Reason::Full);
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn rres_w2_whole_ranges_reject_short_memo_and_middle_word_change() {
    assert_eq!(Interval::covered(0x1000, 8192, 0, 0, 4096), Err(Reason::Full));
    assert_eq!(Interval::covered(0x1004, 4096, 4, 0, 4096), Err(Reason::Full));
    let range = Interval::covered(0, WORD_BYTES * 3, 0, 0, WORD_BYTES * 3).unwrap();
    let generation = |addr| if addr == WORD_BYTES { 3 } else { 2 };
    assert_eq!(revalidate(range, &[2, 2], generation, true, true, true, true), Err(Reason::Full));
    assert_eq!(revalidate(range, &[2, 2, 2], generation, true, true, true, true), Err(Reason::Full));
    for (mapping, backing, writer, shadow, expected) in [
        (false, true, true, true, Err(Reason::Full)), (true, false, true, true, Err(Reason::Full)),
        (true, true, false, true, Err(Reason::Full)), (true, true, true, false, Err(Reason::Shadow)),
        (true, true, true, true, Ok(())),
    ] {
        assert_eq!(revalidate(range, &[2, 3, 2], generation, mapping, backing, writer, shadow), expected);
    }
}
