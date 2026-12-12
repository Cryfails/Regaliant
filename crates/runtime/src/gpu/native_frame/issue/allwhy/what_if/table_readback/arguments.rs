use ash::vk;

/// Arguments that the recorded Vulkan command consumes. The resolver's
/// indirect allocations are disjoint and held through the replay fence.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) enum Arguments {
    Draw { vertices: u32, instances: u32 },
    Dispatch([u32; 3]),
    DrawIndirect { buffer: vk::Buffer, offset: u64, max_draws: u32, stride: u32, count_offset: Option<u64> },
    DispatchIndirect { buffer: vk::Buffer, offset: u64 },
}

impl From<crate::gpu::native_frame::compute::Launch> for Arguments {
    fn from(launch: crate::gpu::native_frame::compute::Launch) -> Self {
        use crate::gpu::native_frame::compute::Launch;
        match launch {
            Launch::Direct(count) | Launch::Base { count, .. } | Launch::Tail { count, .. } => Self::Dispatch(count),
            Launch::Indirect { buffer, offset, .. } => Self::DispatchIndirect { buffer, offset },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Work {
    Active,
    Zero(&'static str),
    NotEmitted,
}

impl Arguments {
    pub(in crate::gpu::native_frame) fn capacity(self) -> u32 {
        match self {
            Self::DrawIndirect { max_draws, .. } => max_draws,
            _ => 1,
        }
    }

    pub(super) fn bytes(self) -> u64 {
        match self {
            Self::DrawIndirect { max_draws, stride, count_offset, .. } if max_draws != 0 =>
                u64::from(max_draws) * u64::from(stride) + if count_offset.is_some() { 4 } else { 0 },
            Self::DispatchIndirect { .. } => 12,
            _ => 0,
        }
    }

    pub(super) fn copies(self, dst: u64, mut add: impl FnMut(vk::Buffer, vk::BufferCopy)) {
        let mut copy = |buffer, src, dst, bytes| {
            add(buffer, vk::BufferCopy::default().src_offset(src).dst_offset(dst).size(bytes));
        };
        match self {
            Self::DrawIndirect { buffer, offset, max_draws, stride, count_offset } if max_draws != 0 => {
                if let Some(count_offset) = count_offset {
                    copy(buffer, count_offset, dst, 4);
                }
                copy(buffer, offset, dst + if count_offset.is_some() { 4 } else { 0 },
                    u64::from(max_draws) * u64::from(stride));
            }
            Self::DispatchIndirect { buffer, offset } => copy(buffer, offset, dst, 12),
            _ => {}
        }
    }

    pub(super) fn empty_indirect(self, words: &[u32]) -> bool {
        match self {
            Self::DrawIndirect { max_draws: 0, .. } => true,
            Self::DrawIndirect { count_offset: Some(_), .. } => words[0] == 0,
            _ => false,
        }
    }

    pub(super) fn work(self, draw: u32, words: &[u32]) -> Work {
        use Work::*;
        match self {
            // Vulkan Drawing Commands: instanceCount is "the number of
            // instances to draw"; vertexCount and indexCount specify their sizes.
            Self::Draw { vertices: 0, .. } => Zero("vertex_or_index_count"),
            Self::Draw { instances: 0, .. } => Zero("instance_count"),
            Self::Draw { .. } => Active,
            // Vulkan Dispatching Commands: "a dispatching command causes work
            // to be performed by a compute shader in a set of workgroups".
            Self::Dispatch(count) if count.contains(&0) => Zero("group_count"),
            Self::DispatchIndirect { .. } if words[..3].contains(&0) => Zero("group_count"),
            Self::Dispatch(_) | Self::DispatchIndirect { .. } => Active,
            Self::DrawIndirect { max_draws: 0, .. } => NotEmitted,
            Self::DrawIndirect { max_draws, stride, count_offset, .. } => {
                // Vulkan vkCmdDraw*IndirectCount: "the minimum of the count
                // specified in countBuffer and maxDrawCount".
                let (count, records) = if count_offset.is_some() {
                    (words[0].min(max_draws), &words[1..])
                } else {
                    (max_draws, words)
                };
                if draw >= count {
                    return NotEmitted;
                }
                // Both Vulkan argument records start with vertex/index
                // count and instance count. Examine only this draw's record.
                let start = draw as usize * (stride as usize / 4);
                match (records[start], records[start + 1]) {
                    (0, _) => Zero("vertex_or_index_count"),
                    (_, 0) => Zero("instance_count"),
                    _ => Active,
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_uses_the_selected_record_and_its_count_bound() {
        use Work::*;
        for stride in [16, 20] {
            for count_offset in [None, Some(48)] {
                let args = Arguments::DrawIndirect {
                    buffer: vk::Buffer::null(), offset: 64, max_draws: 3, stride, count_offset,
                };
                let first = usize::from(count_offset.is_some());
                let step = stride as usize / 4;
                let mut words = vec![0; args.bytes() as usize / 4];
                words[0] = 2;
                words[first] = 0;
                words[first + 1] = 1;
                words[first + step] = 3;
                words[first + 2 * step] = 3;
                words[first + 2 * step + 1] = 1;
                assert_eq!(args.work(0, &words), Zero("vertex_or_index_count"));
                assert_eq!(args.work(1, &words), Zero("instance_count"));
                assert_eq!(args.work(2, &words), if first == 1 { NotEmitted } else { Active });
                if first == 1 {
                    words[0] = 0;
                    assert_eq!(args.work(0, &words), NotEmitted);
                    words[0] = u32::MAX;
                    assert_eq!(args.work(2, &words), Active);
                    assert_eq!(args.work(3, &words), NotEmitted);
                }
                let mut copies = Vec::new();
                args.copies(128, |_, copy| copies.push((copy.src_offset, copy.dst_offset, copy.size)));
                if first == 1 {
                    assert_eq!(copies.remove(0), (48, 128, 4));
                }
                assert_eq!(copies, [(64, 128 + first as u64 * 4, u64::from(stride) * 3)]);
            }
        }
        let empty = Arguments::DrawIndirect {
            buffer: vk::Buffer::null(), offset: 0, max_draws: 0, stride: 16, count_offset: None,
        };
        assert_eq!(empty.work(0, &[]), NotEmitted);
        assert_eq!(empty.bytes(), 0);
        for axis in 0..3 {
            let mut groups = [1; 3];
            groups[axis] = 0;
            assert_eq!(Arguments::Dispatch(groups).work(0, &[]), Zero("group_count"));
            assert_eq!(Arguments::DispatchIndirect { buffer: vk::Buffer::null(), offset: 0 }.work(0, &groups), Zero("group_count"));
        }
        assert_eq!(Arguments::Dispatch([1; 3]).work(0, &[]), Active);
        assert_eq!(Arguments::Draw { vertices: 0, instances: 1 }.work(0, &[]), Zero("vertex_or_index_count"));
        assert_eq!(Arguments::Draw { vertices: 1, instances: 0 }.work(0, &[]), Zero("instance_count"));
        assert_eq!(Arguments::Draw { vertices: 1, instances: 1 }.work(0, &[]), Active);
    }
}
