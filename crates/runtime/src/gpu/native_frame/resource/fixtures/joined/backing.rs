use crate::gpu::native_frame::{
    file_host::Save,
    lr::{
        carry::GuestMem,
        maps::{self, MapCall, PlannedBlock},
        player::{self, SavedMem},
    },
};

pub(super) fn load_first(save: &Save) {
    let plan = maps::plan(save, 0).expect("frame-start backing records");
    if !plan.from_table {
        // Older captures keep the legacy mapping and its original backing checks.
        player::load_blocks(save, &SavedMem, 0).expect("load recorded starting bytes");
        return;
    }
    let mut load = Segments::new(&plan.blocks);
    let problems = plan.apply_to_process(|call| {
        call.with_host_writable(|| {
            load.copy(
                call,
                |hash| {
                    save.inflate_block(hash)
                        .map_err(|(why, detail)| format!("{why}: {detail}"))
                },
                |addr, bytes| SavedMem.write(addr, bytes),
            )
        })?
    });
    assert!(
        problems.is_empty(),
        "recorded backing setup failed: {problems:?}"
    );
    load.finish().expect("complete recorded backing");
}

// The map planner gives us disjoint blocks and calls in address order. Retain only
// the current inflated block, including while its next segment is being mapped.
struct Segments<'a> {
    remaining: &'a [PlannedBlock],
    bytes: Option<Vec<u8>>,
    copied: usize,
    previous_end: u64,
}

impl<'a> Segments<'a> {
    fn new(blocks: &'a [PlannedBlock]) -> Self {
        Self {
            remaining: blocks,
            bytes: None,
            copied: 0,
            previous_end: 0,
        }
    }

    fn copy(
        &mut self,
        call: &MapCall,
        mut inflate: impl FnMut(u64) -> Result<Vec<u8>, String>,
        mut write: impl FnMut(u64, &[u8]) -> bool,
    ) -> Result<(), String> {
        let end = call
            .start
            .checked_add(call.size)
            .ok_or("mapping extent overflows")?;
        if call.start < self.previous_end {
            return Err(format!(
                "mapping at {:#x} overlaps an earlier segment",
                call.start
            ));
        }
        self.previous_end = end;
        while let Some(block) = self.remaining.first().filter(|b| b.addr < end) {
            let block_end = block
                .addr
                .checked_add(u64::from(block.len))
                .ok_or("block extent overflows")?;
            let lo = call.start.max(block.addr);
            let hi = end.min(block_end);
            let offset = usize::try_from(
                lo.checked_sub(block.addr)
                    .ok_or("block offset underflows")?,
            )
            .map_err(|_| "block offset overflows")?;
            let limit =
                usize::try_from(hi.checked_sub(block.addr).ok_or("block limit underflows")?)
                    .map_err(|_| "block limit overflows")?;
            if offset != self.copied || hi <= lo {
                return Err(format!(
                    "incomplete segment coverage for block {:#x}",
                    block.addr
                ));
            }
            if self.bytes.is_none() {
                let bytes = inflate(block.hash)?;
                if bytes.len() != block.len as usize {
                    return Err(format!(
                        "recorded block {:#x} has the wrong length",
                        block.addr
                    ));
                }
                self.bytes = Some(bytes);
            }
            let bytes = self
                .bytes
                .as_ref()
                .and_then(|b| b.get(offset..limit))
                .ok_or("invalid block slice")?;
            if !write(lo, bytes) {
                return Err(format!("captured bytes at {lo:#x}..{hi:#x} are not mapped"));
            }
            self.copied = limit;
            if hi == block_end {
                self.remaining = &self.remaining[1..];
                self.copied = 0;
                self.bytes = None;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<(), String> {
        match self.remaining.first() {
            Some(block) => Err(format!(
                "recorded block {:#x} was only populated through {:#x}",
                block.addr, self.copied
            )),
            None => Ok(()),
        }
    }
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
        let mut loader = Segments::new(std::slice::from_ref(&block));
        let mut copied = Vec::new();
        let mut slices = Vec::new();
        let mut inflates = 0;
        for call in calls {
            loader
                .copy(
                    call,
                    |hash| {
                        assert_eq!(hash, block.hash);
                        inflates += 1;
                        Ok(original.to_vec())
                    },
                    |addr, bytes| {
                        assert_eq!(addr, block.addr + copied.len() as u64);
                        assert!(addr >= call.start && addr + bytes.len() as u64 <= call.end());
                        copied.extend_from_slice(bytes);
                        slices.push(bytes.len());
                        true
                    },
                )
                .unwrap();
        }
        loader.finish().unwrap();
        assert_eq!(inflates, 1);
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
        Segments::new(&plan.blocks).finish().unwrap();
    }
}
