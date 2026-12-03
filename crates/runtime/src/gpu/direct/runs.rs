//! Draw runs over consecutive indexed indirect records.

use super::derive::DerivedMember;
use super::record::RECORD_BYTES;

const _: () = assert!(std::mem::size_of::<ash::vk::DrawIndexedIndirectCommand>() == RECORD_BYTES);

/// The caller has already fenced the slice by state-run identity, so
/// program, resources and index binding are invariant for the slice.
pub(super) fn first_run(members: &[DerivedMember], limit: u32) -> u32 {
    let Some(first) = members.first() else { return 0 };
    let mut count = 1;
    for next in members.iter().take(limit as usize).skip(1) {
        if u32::from(next.bit) != u32::from(first.bit) + count {
            break;
        }
        count += 1;
    }
    count
}
