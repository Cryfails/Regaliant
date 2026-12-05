//! A price comparison joins logical members across different recorder cuts.
//! The actual native prefix determines the bucket and pays the whole opening.

use std::collections::BTreeMap;

use crate::gpu::native_pass::report::wholepass::{PassId, TimedMember};
#[cfg(test)]
use crate::gpu::native_pass::report::wholepass::{MemberId, MemberValue};

pub(super) struct NativePart<'a> {
    pub pass: PassId,
    pub open_ticks: u64,
    pub issued: &'a [TimedMember],
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Bucket {
    pub owned: u64,
    pub native: u64,
    pub old: [u64; 2],
    pub unmatched: [u64; 2],
    pub ambiguous: [u64; 2],
    pub duplicate_native: u64,
    pub unpriceable: u64,
}

impl Bucket {
    pub(super) fn proved(&self) -> bool {
        self.owned != 0 && self.unmatched == [0; 2] && self.ambiguous == [0; 2] && self.duplicate_native == 0 && self.unpriceable == 0
    }
}

fn bucket(size: usize) -> usize {
    match size { 0 | 1 => 0, 2..=4 => 1, 5..=16 => 2, 17..=64 => 3, _ => 4 }
}

pub(super) fn join(parts: &[NativePart<'_>], old: [&[TimedMember]; 2]) -> [Bucket; 5] {
    let old = old.map(|rows| {
        let mut ids = BTreeMap::new();
        for &row in rows {
            ids.entry(row.id).and_modify(|slot| *slot = None).or_insert(Some(row));
        }
        ids
    });
    let mut buckets: [Bucket; 5] = Default::default();
    let mut seen = BTreeMap::new();
    for part in parts.iter().filter(|part| !part.issued.is_empty()) {
        let index = bucket(part.issued.len());
        buckets[index].native += part.open_ticks;
        for member in part.issued {
            if let Some(previous) = seen.insert(member.id, index) {
                buckets[previous].duplicate_native += 1;
                if previous != index { buckets[index].duplicate_native += 1; }
            }
            let out = &mut buckets[index];
            out.owned += 1;
            if let Some((ticks, _)) = member.old_ticks().filter(|_| member.id.pass == part.pass) {
                out.native += ticks;
            } else {
                out.unpriceable += 1;
            }
            for (i, rows) in old.iter().enumerate() {
                match rows.get(&member.id) {
                    Some(Some(found)) if found.value == member.value => {
                        if let Some((ticks, _)) = found.old_ticks() {
                            out.old[i] += ticks;
                        } else {
                            out.unpriceable += 1;
                        }
                    }
                    Some(None) => out.ambiguous[i] += 1,
                    _ => out.unmatched[i] += 1,
                }
            }
        }
    }
    buckets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t13_price_joins_different_cuts_and_charges_the_shortened_prefix() {
        let members = std::array::from_fn::<_, 5, _>(|i| TimedMember {
            id: MemberId { pass: PassId::new(6, 1, 4, 2, 0).unwrap(), walk: 3, member: i as u32 },
            value: MemberValue { caller: 0xa136ed, run: 1, words: [9, 2, 4, 0, i as u32] }, ticks: 10, wait_ticks: 0,
        });
        // A crosses N's cut. A2 begins inside the same run and arrives reversed.
        let mut a = members.map(|m| TimedMember { ticks: 50, ..m });
        a.rotate_left(1);
        let mut a2 = members.map(|m| TimedMember { ticks: 60, ..m });
        a2.reverse();
        let n = [NativePart { pass: members[0].id.pass, open_ticks: 80, issued: &members[..2] }, NativePart { pass: members[0].id.pass, open_ticks: 20, issued: &members[2..3] }];
        let good = join(&n, [&a, &a2]);
        assert_eq!((good[1].native, good[1].old), (100, [100, 120]));
        assert_eq!((good[0].native, good[0].old), (30, [50, 60]));
        assert!(good[0].proved() && good[1].proved());
        assert!(!join(&n, [&a, &a2[..4]])[1].proved());
        let duplicate = a2[4];
        a2[0] = duplicate;
        assert_eq!(join(&n, [&a, &a2])[1].ambiguous, [0, 1]);
        a[0].value.words[0] ^= 1;
        assert_eq!(join(&n, [&a, &a2])[1].unmatched, [1, 0]);
    }
}
