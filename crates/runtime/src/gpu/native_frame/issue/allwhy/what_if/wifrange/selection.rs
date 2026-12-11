//! Selection of a table row in the replay's private view.

use super::{Outcome, RangeRule as R, Watch};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_frame) enum Slot {
    Null,
    // The row can supply a view. Registration can still leave the slot zero.
    Candidate,
    // The observed descriptor does not establish whether a view is possible.
    Unknown,
}

#[derive(Default)]
pub(in crate::gpu::native_frame) struct Domain {
    null: bool,
    bound: bool,
}

impl Domain {
    pub(in crate::gpu::native_frame) fn known(&mut self, entry: u32) {
        if rdna::translate::table_slot_is_bound(entry) {
            self.bound = true;
        } else {
            self.null = true;
        }
    }

    pub(in crate::gpu::native_frame) fn unproved(&mut self) {
        // table_entry compares the packed entry with slot 0. Every
        // allocated packed slot has a positive index, irrespective of
        // numeric class. These representatives exhaust that distinction.
        self.known(0);
        self.known(1);
    }

    pub(in crate::gpu::native_frame) fn outcome(self) -> Outcome {
        match (self.null, self.bound) {
            (false, false) => Outcome::NotApplicable("table_has_no_in_range_slot"),
            (true, false) => Outcome::Finite { encodings: 1, pass_bits: 0 },
            (false, true) => Outcome::Finite { encodings: 1, pass_bits: 1 },
            (true, true) => Outcome::Finite { encodings: 2, pass_bits: 2 },
        }
    }
}

/// rdna::translate::mem::table_entry takes u32(byte_offset) >> 5.
/// Its two guards are raw < len and the selected entry != 0.
/// Partition by index first, then by exactly the two classes of bound
/// descriptor indices. View/allocation results do not follow from the T#.
pub(in crate::gpu::native_frame) fn index_domain(entries: u64, watch: impl Watch) {
    let max = u64::from(u32::MAX >> 5);
    let index = Outcome::UnsignedWindow {
        lo: u64::from(entries == 0),
        hi: entries.saturating_sub(1),
        max,
    };
    watch.record(R::TableRowIndex, 0, index, Some(entries), None);
    // The out-of-range class has no slot to read, even if entry zero exists.
    if entries <= max {
        watch.record(
            R::TableSelection,
            1,
            index,
            Some(entries),
            Some("image_table_index_out_of_range"),
        );
    }
}

pub(in crate::gpu::native_frame) fn slot(index: u64, slot: Slot, watch: impl Watch) {
    // The caller visits every index < len, including overflow rows. Index 0
    // in this domain means a null *binding*, independent of the table index.
    let outcome = match slot {
        Slot::Null => Outcome::Finite {
            encodings: 2,
            pass_bits: 0,
        },
        Slot::Candidate | Slot::Unknown => Outcome::Finite {
            encodings: 2,
            pass_bits: 2,
        },
    };
    let reason = match slot {
        Slot::Null => "image_table_entry",
        Slot::Candidate => "table_slot_requires_nonzero_registered_view",
        Slot::Unknown => "table_slot_requires_usable_descriptor_and_nonzero_registered_view",
    };
    watch.record(R::TableSelection, 0, outcome, Some(index), Some(reason));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::Capture;
    use crate::gpu::native_frame::issue::allwhy::what_if::{At, Rule, Scope};
    use rdna::translate::{IMAGE_TABLE_LEN, IMAGE_TABLE_MAX};

    #[test]
    fn wifrange_table_selector_covers_fixed_overflow_null_and_outside() {
        let at = At {
            queue: 4,
            submit: 2,
            packet: 0x400,
            seq: 7,
        };
        let late_null = u64::from(IMAGE_TABLE_LEN + 3);
        for count in [0, 1, u64::from(IMAGE_TABLE_LEN), u64::from(IMAGE_TABLE_MAX)] {
            let mut scope = Scope::default();
            let capture = Capture::new(at, &mut scope, 1);
            index_domain(count, &capture);
            for index in 0..count {
                (&capture).row(index);
                slot(
                    index,
                    if index == late_null {
                        Slot::Null
                    } else {
                        Slot::Candidate
                    },
                    &capture,
                );
            }
            let checks = &scope.checks[&at];
            let index = checks
                .iter()
                .find(|c| c.rule == Rule::Range(R::TableRowIndex))
                .unwrap();
            let Outcome::UnsignedWindow { lo, hi, max } = index.outcome else {
                panic!("selector domain")
            };
            assert_eq!(max, u64::from(u32::MAX >> 5));
            for raw_offset in [
                0u64,
                31,
                32,
                late_null * 32 + 7,
                32 * count,
                u64::from(u32::MAX),
            ] {
                let i = raw_offset >> 5;
                assert_eq!((lo..=hi).contains(&i), i < count);
            }
            let slots: Vec<_> = checks
                .iter()
                .filter(|c| c.rule == Rule::Range(R::TableSelection) && c.part == 0)
                .collect();
            assert_eq!(slots.len() as u64, count);
            for (index, check) in slots.into_iter().enumerate() {
                let i = index as u64;
                assert_eq!(check.value, Some(i));
                assert_eq!(check.site.unwrap().row, Some(i));
                assert_eq!(
                    check.outcome,
                    Outcome::Finite {
                        encodings: 2,
                        pass_bits: if i == late_null { 0 } else { 2 }
                    }
                );
            }
        }
    }
}
