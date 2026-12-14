use std::{collections::BTreeMap, ops::Range};

use crate::gpu::native_frame::{
    file_host::Save,
    lr::{
        carry::GuestMem,
        maps::{self, MapCall, PlannedBlock},
        player::{self, SavedMem},
    },
};
use crate::mem::VmaKind;
use parking_lot::Mutex;

pub(super) fn load_first(save: &Save) {
    let plan = maps::plan(save, 0).expect("frame-start backing records");
    if !plan.from_table {
        player::load_blocks(save, &SavedMem, 0).expect("load recorded starting bytes");
        return;
    }
    // Check exact coverage before mapping or inflating. Each hash's worker uses
    // the same verified bytes for all of its virtual destinations.
    let groups = plan_copies(&plan.blocks, &plan.calls).expect("complete recorded backing");
    let shared = plan.apply_to_process().expect("recorded backing setup");
    let copies = Mutex::new(shared.then(BTreeMap::new));
    let faults = Mutex::new(Vec::new());
    let hashes: Vec<_> = groups.keys().copied().collect();
    let ordered: Vec<_> = groups.values().collect();
    let failed = save.inflate_each(&hashes, |k, bytes| {
        let result = ordered[k].copy(bytes, |slice, data| {
            // The worker borrows its one inflated block. Serialize guest copies
            // and temporary protections, including writes through shared views.
            let mut copies = copies.lock();
            let call = &plan.calls[slice.call];
            call.with_slice_writable(slice.addr, data.len() as u64, || {
                if let Some(written) = copies.as_mut().filter(|_| call.kind == VmaKind::Direct) {
                    let physical = call.phys + (slice.addr - call.start);
                    return copy_direct(
                        written,
                        physical,
                        slice.addr,
                        data,
                        |addr, bytes| {
                            if !crate::mem::readable(addr, bytes.len() as u64) {
                                return false;
                            }
                            // The earlier write covered these physical bytes.
                            // This shared view is readable and stable under the copy lock.
                            unsafe {
                                std::slice::from_raw_parts(addr as *const u8, bytes.len()) == bytes
                            }
                        },
                        |addr, bytes| SavedMem.write(addr, bytes),
                    );
                }
                write_slice(slice.addr, data, |addr, bytes| SavedMem.write(addr, bytes))
            })?
        });
        if let Err(why) = result {
            faults.lock().push((hashes[k], why));
        }
    });
    let faults = faults.into_inner();
    assert!(
        failed.is_empty() && faults.is_empty(),
        "recorded backing load failed: inflate={failed:?}, copy={faults:?}"
    );
}

struct CopySlice {
    call: usize,
    addr: u64,
    source: Range<usize>,
}

struct CopyGroup {
    len: usize,
    slices: Vec<CopySlice>,
}

impl CopyGroup {
    fn copy(
        &self,
        bytes: &[u8],
        mut write: impl FnMut(&CopySlice, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        if bytes.len() != self.len {
            return Err(format!(
                "recorded block {:#x} has the wrong length",
                self.slices[0].addr
            ));
        }
        for slice in &self.slices {
            write(slice, &bytes[slice.source.clone()])?;
        }
        Ok(())
    }
}

fn plan_copies(
    blocks: &[PlannedBlock],
    calls: &[MapCall],
) -> Result<BTreeMap<u64, CopyGroup>, String> {
    let mut previous_end = 0;
    for call in calls {
        if call.start < previous_end {
            return Err(format!(
                "mapping at {:#x} overlaps an earlier segment",
                call.start
            ));
        }
        previous_end = call
            .start
            .checked_add(call.size)
            .ok_or("mapping extent overflows")?;
    }
    let mut groups = BTreeMap::new();
    let mut index = 0;
    previous_end = 0;
    for block in blocks {
        let end = block
            .addr
            .checked_add(u64::from(block.len))
            .ok_or("block extent overflows")?;
        if block.addr < previous_end || block.addr == end {
            return Err(format!("invalid block extent at {:#x}", block.addr));
        }
        previous_end = end;
        let len = block.len as usize;
        let group = groups.entry(block.hash).or_insert_with(|| CopyGroup {
            len,
            slices: Vec::new(),
        });
        if len != group.len {
            return Err(format!(
                "recorded block {:#x} has the wrong length",
                block.addr
            ));
        }
        let mut at = block.addr;
        while at < end {
            while calls.get(index).is_some_and(|call| call.end() <= at) {
                index += 1;
            }
            let call = calls
                .get(index)
                .filter(|call| call.start <= at)
                .ok_or_else(|| {
                    format!(
                        "incomplete segment coverage for block {:#x} at {at:#x}",
                        block.addr
                    )
                })?;
            let hi = call.end().min(end);
            group.slices.push(CopySlice {
                call: index,
                addr: at,
                source: (at - block.addr) as usize..(hi - block.addr) as usize,
            });
            at = hi;
        }
    }
    Ok(groups)
}

fn write_slice(
    addr: u64,
    bytes: &[u8],
    write: impl FnOnce(u64, &[u8]) -> bool,
) -> Result<(), String> {
    if !write(addr, bytes) {
        return Err(format!(
            "captured bytes at {addr:#x}..{:#x} are not mapped",
            addr + bytes.len() as u64
        ));
    }
    Ok(())
}

/// Copy each physical byte once. Overlapping views must hold the same recorded
/// bytes, even when their saved block hashes or source offsets differ.
fn copy_direct(
    written: &mut BTreeMap<u64, u64>,
    physical: u64,
    guest: u64,
    bytes: &[u8],
    mut matches: impl FnMut(u64, &[u8]) -> bool,
    mut write: impl FnMut(u64, &[u8]) -> bool,
) -> Result<(), String> {
    let end = physical + bytes.len() as u64;
    let first = written
        .range(..=physical)
        .next_back()
        .filter(|(_, hi)| physical <= **hi)
        .map_or(physical, |(&lo, _)| lo);
    let mut at = physical;
    let mut merged_end = end;
    let mut merged = Vec::new();
    let mut pending = Vec::new();
    for (&lo, &hi) in written.range(first..=end) {
        let overlap_lo = lo.max(physical);
        let overlap_hi = hi.min(end);
        if overlap_lo < overlap_hi {
            let a = (overlap_lo - physical) as usize;
            let b = (overlap_hi - physical) as usize;
            if !matches(guest + a as u64, &bytes[a..b]) {
                return Err(format!(
                    "recorded_direct_alias_bytes at {overlap_lo:#x}..{overlap_hi:#x}"
                ));
            }
        }
        if at < lo {
            pending.push(at..lo);
        }
        at = at.max(hi);
        merged_end = merged_end.max(hi);
        merged.push(lo);
    }
    if at < end {
        pending.push(at..end);
    }
    for span in pending {
        let a = (span.start - physical) as usize;
        let b = (span.end - physical) as usize;
        write_slice(guest + a as u64, &bytes[a..b], &mut write)?;
    }
    // Merge touching coverage too. Remove only the entries touched by this slice.
    for lo in merged {
        written.remove(&lo);
    }
    written.insert(first, merged_end);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{file_host::BLOCK_BYTES, save::class_bytes};
    use crate::mem::{MapRec, VmaKind};

    fn mapping(start: u64, size: u64, prot: u32) -> MapRec {
        MapRec {
            start,
            size,
            phys: 0,
            prot,
            mtype: 0,
            kind: VmaKind::Module.code(),
            flags: 0,
        }
    }

    fn fixture_plan(base: u64, len: u32, table: &[MapRec]) -> maps::FramePlan {
        let list = [maps::ListedBlock {
            addr: base,
            hash: 1,
            len: Ok(len),
        }];
        maps::plan_from_table(
            &list,
            &class_bytes(&[(base, len)], table),
            table,
            true,
            &[],
            &[],
        )
        .unwrap()
    }

    fn check_block(block: PlannedBlock, calls: &[MapCall], original: &[u8], sizes: &[usize]) {
        let groups = plan_copies(&[block], calls).unwrap();
        assert_eq!(groups.len(), 1);
        let mut copied = Vec::new();
        let mut slices = Vec::new();
        groups[&block.hash]
            .copy(original, |slice, bytes| {
                let call = &calls[slice.call];
                assert_eq!(slice.addr, block.addr + copied.len() as u64);
                assert!(slice.addr >= call.start && slice.addr + bytes.len() as u64 <= call.end());
                copied.extend_from_slice(bytes);
                slices.push(bytes.len());
                Ok(())
            })
            .unwrap();
        assert_eq!(slices, sizes);
        assert_eq!(copied, original);
    }

    fn sample(len: u32) -> Vec<u8> {
        (0..len)
            .map(|i| (i.wrapping_mul(17) ^ (i >> 8)) as u8)
            .collect()
    }

    #[test]
    fn split_blocks_follow_each_module_protection() {
        let table = [
            mapping(0x8026dc000, 0x8000, 0x12),
            mapping(0x8026e4000, 0x40000, 0x11),
            mapping(0x802724000, 0xc50000, 0x03),
        ];
        for (addr, prot) in [(0x8026e0000, [0x12, 0x11]), (0x802720000, [0x11, 0x03])] {
            let plan = fixture_plan(addr, BLOCK_BYTES as u32, &table);
            assert!(plan.refused.is_empty());
            assert_eq!(
                plan.calls.iter().map(|call| call.prot).collect::<Vec<_>>(),
                prot
            );
            let block = plan.blocks[0];
            check_block(block, &plan.calls, &sample(block.len), &[0x4000, 0xc000]);
        }
    }

    #[test]
    fn captured_split_blocks_match_inflated_bytes() {
        // The small controls above run without captures. When the recorded saves
        // are supplied, also reconstruct the two blocks from the reported failure.
        let Some(saves) = std::env::var_os("RPERF_JOINED_SAVES") else {
            return;
        };
        let save = Save::open(&std::path::Path::new(&saves).join("1-1-v1-d7f2be2e")).unwrap();
        let plan = maps::plan(&save, 0).unwrap();
        assert!(plan.from_table);
        for addr in [0x8026e0000, 0x802720000] {
            let block = *plan.blocks.iter().find(|block| block.addr == addr).unwrap();
            let end = addr + u64::from(block.len);
            let calls: Vec<_> = plan
                .calls
                .iter()
                .filter(|call| call.start < end && addr < call.end())
                .cloned()
                .collect();
            let original = save.inflate_block(block.hash).unwrap();
            check_block(block, &calls, &original, &[0x4000, 0xc000]);
        }
    }

    #[test]
    fn block_across_three_segments_and_unsplit_control() {
        let base = 0x20000;
        let len = BLOCK_BYTES as u32;
        let split = fixture_plan(
            base,
            len,
            &[
                mapping(base, 0x4000, 1),
                mapping(base + 0x4000, 0x8000, 3),
                mapping(base + 0xc000, 0x4000, 1),
            ],
        );
        let original = sample(len);
        check_block(
            split.blocks[0],
            &split.calls,
            &original,
            &[0x4000, 0x8000, 0x4000],
        );
        let whole = fixture_plan(base, len, &[mapping(base, u64::from(len), 3)]);
        check_block(whole.blocks[0], &whole.calls, &original, &[len as usize]);
    }

    #[test]
    fn partly_unmapped_block_remains_refused() {
        let base = 0x20000;
        let plan = fixture_plan(
            base,
            0x10000,
            &[mapping(base, 0x4000, 1), mapping(base + 0x8000, 0x8000, 3)],
        );
        assert_eq!(plan.refusal_at(base), Some(maps::REFUSE_GAP));
        assert!(plan.calls.is_empty());
        assert!(plan.blocks.is_empty());
        assert!(plan_copies(&plan.blocks, &plan.calls).unwrap().is_empty());
        // Also reject a gap if a caller supplies a block with a partial plan.
        let full = fixture_plan(base, 0x10000, &[mapping(base, 0x10000, 1)]);
        let short = fixture_plan(base, 0x4000, &[mapping(base, 0x4000, 1)]);
        assert!(
            plan_copies(&full.blocks, &short.calls)
                .err()
                .unwrap()
                .contains("incomplete segment coverage")
        );
    }

    #[test]
    fn one_hash_supplies_each_exact_destination_slice() {
        let base = 0x20000;
        let len = BLOCK_BYTES as u32;
        let later = base + 2 * BLOCK_BYTES;
        let blocks = [
            PlannedBlock {
                addr: base,
                hash: 9,
                len,
            },
            PlannedBlock {
                addr: later,
                hash: 9,
                len,
            },
        ];
        let calls = [
            MapCall {
                start: base,
                size: BLOCK_BYTES,
                kind: VmaKind::Module,
                prot: 1,
                phys: 0,
                mtype: 0,
                name: maps::SAVED_NAME,
            },
            MapCall {
                start: later,
                size: 0xc000,
                kind: VmaKind::Module,
                prot: 3,
                phys: 0,
                mtype: 0,
                name: maps::SAVED_NAME,
            },
            MapCall {
                start: later + 0xc000,
                size: 0x4000,
                kind: VmaKind::Module,
                prot: 1,
                phys: 0,
                mtype: 0,
                name: maps::SAVED_NAME,
            },
        ];
        let groups = plan_copies(&blocks, &calls).unwrap();
        assert_eq!(groups.keys().copied().collect::<Vec<_>>(), [9]);
        let bytes = sample(len);
        let mut visited = Vec::new();
        groups[&9]
            .copy(&bytes, |slice, data| {
                let offset = if slice.addr < later {
                    slice.addr - base
                } else {
                    slice.addr - later
                } as usize;
                assert_eq!(data, &bytes[offset..offset + data.len()]);
                visited.push((slice.addr, data.len(), calls[slice.call].prot));
                Ok(())
            })
            .unwrap();
        assert_eq!(
            visited,
            [
                (base, len as usize, 1),
                (later, 0xc000, 3),
                (later + 0xc000, 0x4000, 1)
            ]
        );
        assert!(
            groups[&9]
                .copy(&bytes[..bytes.len() - 1], |_, _| panic!(
                    "truncated block was written"
                ))
                .is_err()
        );
    }

    #[test]
    fn physical_aliases_copy_once_and_disagreeing_recordings_are_refused() {
        let mut written = BTreeMap::new();
        let mut stores = Vec::new();
        copy_direct(
            &mut written,
            0x20,
            0x1000,
            &[1, 2, 3],
            |_, _| panic!("first write"),
            |addr, bytes| {
                stores.push((addr, bytes.to_vec()));
                true
            },
        )
        .unwrap();
        copy_direct(
            &mut written,
            0x21,
            0x2000,
            &[2, 3, 4],
            |addr, bytes| {
                assert_eq!((addr, bytes), (0x2000, &[2, 3][..]));
                true
            },
            |addr, bytes| {
                stores.push((addr, bytes.to_vec()));
                true
            },
        )
        .unwrap();
        assert_eq!(stores, [(0x1000, vec![1, 2, 3]), (0x2002, vec![4])]);
        assert_eq!(written, BTreeMap::from([(0x20, 0x24)]));
        let err = copy_direct(
            &mut written,
            0x22,
            0x3000,
            &[9],
            |_, observed| observed == [3],
            |_, _| panic!("conflicting alias was written"),
        )
        .unwrap_err();
        assert!(err.contains("recorded_direct_alias_bytes"));
    }
}
