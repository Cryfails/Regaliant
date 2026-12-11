use ash::vk;

/// Arguments that the recorded Vulkan command consumes. The resolver's
/// indirect allocations are disjoint and held through the replay fence.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) enum Arguments {
    Draw { vertices: u32, instances: u32 },
    Dispatch([u32; 3]),
    DrawIndirect { buffer: vk::Buffer, offset: u64, max_draws: u32, stride: u32, counted: bool },
    DispatchIndirect { buffer: vk::Buffer, offset: u64 },
}

impl From<crate::gpu::native_frame::compute::Launch> for Arguments {
    fn from(launch: crate::gpu::native_frame::compute::Launch) -> Self {
        use crate::gpu::native_frame::compute::Launch;
        match launch {
            Launch::Direct(count) | Launch::Base { count, .. } => Self::Dispatch(count),
            Launch::Indirect { buffer, offset } => Self::DispatchIndirect { buffer, offset },
        }
    }
}

impl Arguments {
    pub(super) fn bytes(self) -> u64 {
        match self {
            Self::DrawIndirect { max_draws, stride, counted, .. } if max_draws != 0 =>
                u64::from(max_draws) * u64::from(stride) + if counted { 4 } else { 0 },
            Self::DispatchIndirect { .. } => 12,
            _ => 0,
        }
    }

    pub(super) fn copies(self, dst: u64, mut add: impl FnMut(vk::Buffer, vk::BufferCopy)) {
        let mut copy = |buffer, src, dst, bytes| {
            add(buffer, vk::BufferCopy::default().src_offset(src).dst_offset(dst).size(bytes));
        };
        match self {
            Self::DrawIndirect { buffer, offset, max_draws, stride, counted } if max_draws != 0 => {
                if counted {
                    copy(buffer, offset, dst, 4);
                }
                copy(buffer, offset + 16, dst + if counted { 4 } else { 0 }, u64::from(max_draws) * u64::from(stride));
            }
            Self::DispatchIndirect { buffer, offset } => copy(buffer, offset, dst, 12),
            _ => {}
        }
    }

    /// Returns the argument field that proves zero work, if any.
    pub(super) fn zero_work(self, words: &[u32]) -> Option<&'static str> {
        match self {
            // Vulkan Drawing Commands: instanceCount is "the number of
            // instances to draw"; vertexCount and indexCount specify their sizes.
            Self::Draw { vertices: 0, .. } => Some("vertex_or_index_count"),
            Self::Draw { instances: 0, .. } => Some("instance_count"),
            Self::Draw { .. } => None,
            // Vulkan Dispatching Commands: "a dispatching command causes work
            // to be performed by a compute shader in a set of workgroups".
            Self::Dispatch(count) => count.contains(&0).then_some("group_count"),
            Self::DispatchIndirect { .. } => words[..3].contains(&0).then_some("group_count"),
            // Vulkan vkCmdDraw*Indirect: drawCount "can be zero".
            Self::DrawIndirect { max_draws: 0, .. } => Some("draw_count"),
            Self::DrawIndirect { max_draws, stride, counted, .. } => {
                // Vulkan vkCmdDraw*IndirectCount: the actual draw count is
                // "the minimum of the count specified in countBuffer and maxDrawCount".
                let (count, records) = if counted {
                    (words[0].min(max_draws), &words[1..])
                } else {
                    (max_draws, words)
                };
                if count == 0 {
                    return Some("draw_count");
                }
                // Both VkDrawIndirectCommand and VkDrawIndexedIndirectCommand
                // start with vertex/index count and instance count.
                records.chunks_exact(stride as usize / 4).take(count as usize)
                    .all(|record| record[0] == 0 || record[1] == 0)
                    .then_some("draw_record_counts")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_work_uses_only_the_selected_record_counts() {
        for (stride, counted) in [(16, false), (16, true), (20, false), (20, true)] {
            let args = Arguments::DrawIndirect { buffer: vk::Buffer::null(), offset: 16, max_draws: 2, stride, counted };
            let first = usize::from(counted);
            let second = first + stride as usize / 4;
            let mut words = vec![0; args.bytes() as usize / 4];
            words[0] = if counted { 1 } else { 0 };
            words[first + 1] = 1;
            words[second] = 3;
            words[second + 1] = 0;
            assert_eq!(args.zero_work(&words), Some("draw_record_counts"));
            words[second + 1] = 1;
            assert_eq!(args.zero_work(&words), counted.then_some("draw_record_counts"));
            words[first] = 3;
            assert_eq!(args.zero_work(&words), None);
            if counted {
                words[0] = 0;
                assert_eq!(args.zero_work(&words), Some("draw_count"));
                words[0] = u32::MAX;
                assert_eq!(args.zero_work(&words), None);
            }
        }
        for axis in 0..3 {
            let mut groups = [1; 3];
            groups[axis] = 0;
            assert_eq!(Arguments::Dispatch(groups).zero_work(&[]), Some("group_count"));
            assert_eq!(Arguments::DispatchIndirect { buffer: vk::Buffer::null(), offset: 0 }.zero_work(&groups), Some("group_count"));
        }
        assert_eq!(Arguments::Dispatch([1; 3]).zero_work(&[]), None);
        assert_eq!(Arguments::Draw { vertices: 0, instances: 1 }.zero_work(&[]), Some("vertex_or_index_count"));
        assert_eq!(Arguments::Draw { vertices: 1, instances: 0 }.zero_work(&[]), Some("instance_count"));
        assert_eq!(Arguments::Draw { vertices: 1, instances: 1 }.zero_work(&[]), None);
    }
}
