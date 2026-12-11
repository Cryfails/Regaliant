//! An optional command-time copy of indirect argument words. The destination is
//! private to the report. It cannot supply an arena binding or resolver result.

use crate::gpu::{native_frame::issue::seam::BufRef, vk::ctx};
use crate::gpu::native_frame::hostlife::vk_lost;
use ash::vk;

pub(super) const MAX_SNAPSHOTS: usize = 256;
const PER_RECORDING: usize = 32;
const WORDS: usize = 5;
const SLOT_BYTES: usize = (WORDS + 1) * 4;
const MAX_ALLOCATION: u64 = 16 << 20;
const REQUIRED_HEADROOM: u64 = 64 << 20;
const READY: u32 = 0x5748_4946;

#[derive(Default)]
pub(super) struct Budget {
    recorded: usize,
    recording: Option<u64>,
    in_recording: usize,
    recordings: usize,
}

impl Budget {
    pub(super) fn reserve(&mut self, recording: u64) -> Result<usize, &'static str> {
        if self.recording != Some(recording) {
            self.recording = Some(recording);
            self.in_recording = 0;
        }
        if self.recorded == MAX_SNAPSHOTS {
            return Err("snapshot_frame_budget");
        }
        if self.in_recording == PER_RECORDING {
            return Err("snapshot_submission_budget");
        }
        Ok(self.recorded)
    }

    pub(super) fn recorded(&mut self) {
        if self.in_recording == 0 {
            self.recordings += 1;
        }
        self.recorded += 1;
        self.in_recording += 1;
    }

    pub(super) fn recorded_count(&self) -> usize { self.recorded }
    pub(super) fn recording_count(&self) -> usize { self.recordings }
}

pub(super) struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    pub(super) allocation: u64,
}

// The walk holds its World lock while recording. The report reads only after a
// successful final fence. The recorder is dropped before this allocation on abort.
unsafe impl Send for Buffer {}

impl Buffer {
    pub(super) fn new() -> Result<Self, &'static str> {
        let bytes = (MAX_SNAPSHOTS * SLOT_BYTES) as u64;
        Self::private(bytes, vk::BufferUsageFlags::TRANSFER_DST, MAX_ALLOCATION)
    }

    pub(super) fn private(bytes: u64, usage: vk::BufferUsageFlags, max_allocation: u64) -> Result<Self, &'static str> {
        let c = ctx();
        if !c.memory_budget {
            return Err("snapshot_heap_budget_unavailable");
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut offer = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { c.instance.get_physical_device_memory_properties2(c.pdev, &mut offer) };
        let props = offer.memory_properties;
        let info = vk::BufferCreateInfo::default().size(bytes).usage(usage);
        let buffer = unsafe { c.device.create_buffer(&info, None).map_err(vk_lost("vkCreateBuffer")) }
            .map_err(|_| "snapshot_buffer_create_failed")?;
        let mut result = Self { buffer, memory: vk::DeviceMemory::null(), mapped: std::ptr::null_mut(), allocation: 0 };
        let req = unsafe { c.device.get_buffer_memory_requirements(buffer) };
        if req.size > max_allocation {
            return Err("snapshot_allocation_budget");
        }
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = (0..props.memory_type_count).find(|&i| {
            let ty = props.memory_types[i as usize];
            let heap = ty.heap_index as usize;
            req.memory_type_bits & (1 << i) != 0 && ty.property_flags.contains(wanted)
                && !props.memory_heaps[heap].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                && budget.heap_budget[heap].saturating_sub(budget.heap_usage[heap]) >= REQUIRED_HEADROOM + req.size
        }).ok_or("snapshot_host_heap_headroom_unproved")?;
        // VUID-vkBindBufferMemory-buffer-01444: if a buffer "requires a
        // dedicated allocation", the dedicated allocation must name it.
        // This allocation holds only this buffer on every device.
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut dedicated);
        if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
            // VUID-vkBindBufferMemory-bufferDeviceAddress-03339.
            alloc = alloc.push_next(&mut flags);
        }
        result.memory = unsafe { c.device.allocate_memory(&alloc, None).map_err(vk_lost("vkAllocateMemory")) }
            .map_err(|_| "snapshot_allocation_failed")?;
        result.allocation = req.size;
        unsafe { c.device.bind_buffer_memory(buffer, result.memory, 0).map_err(vk_lost("vkBindBufferMemory")) }
            .map_err(|_| "snapshot_bind_failed")?;
        result.mapped = unsafe { c.device.map_memory(result.memory, 0, req.size, vk::MemoryMapFlags::empty()).map_err(vk_lost("vkMapMemory")) }
            .map_err(|_| "snapshot_map_failed")?.cast();
        // Initialize the readiness slots. A failed submission must never turn
        // untouched mapped memory into evidence.
        unsafe { result.mapped.write_bytes(0, bytes as usize) };
        Ok(result)
    }

    pub(super) fn handle(&self) -> vk::Buffer { self.buffer }

    pub(super) fn mapped(&self) -> *mut u8 { self.mapped }

    pub(super) fn record(&self, cmd: vk::CommandBuffer, src: BufRef, slot: usize) {
        debug_assert!(matches!(src.len, 4 | 12 | 16 | 20));
        let device = &ctx().device;
        let dst = slot as u64 * SLOT_BYTES as u64;
        let source = buffer_range(src.buffer, src.offset, src.len);
        let output = buffer_range(self.buffer, dst, SLOT_BYTES as u64);
        let gather = [source
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let copied = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)];
        let done = [
            source.src_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            output.src_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ),
        ];
        // VUID-vkCmdCopyBuffer-pRegions-00117: no overlapping source and
        // destination memory. The source is a replay arena buffer, the target
        // is a separate allocation. VUID-vkCmdFillBuffer-dstOffset-00025:
        // "dstOffset must be a multiple of 4", including the marker offset.
        unsafe {
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&gather));
            device.cmd_copy_buffer(cmd, src.buffer, self.buffer, &[vk::BufferCopy { src_offset: src.offset, dst_offset: dst, size: src.len }]);
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&copied));
            device.cmd_fill_buffer(cmd, self.buffer, dst + WORDS as u64 * 4, 4, READY);
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&done));
        }
    }

    pub(super) fn words_after_fence(&self, slot: usize) -> Option<[u32; 3]> {
        self.draw_words_after_fence(slot).map(|words| [words[0], words[1], words[2]])
    }

    pub(super) fn draw_words_after_fence(&self, slot: usize) -> Option<[u32; WORDS]> {
        // Host coherent mapping. The caller has waited on the final fence.
        let slot = unsafe { std::slice::from_raw_parts(self.mapped.add(slot * SLOT_BYTES), SLOT_BYTES) };
        completed(slot)
    }
}

fn buffer_range(buffer: vk::Buffer, offset: u64, size: u64) -> vk::BufferMemoryBarrier2<'static> {
    vk::BufferMemoryBarrier2::default().buffer(buffer).offset(offset).size(size)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
}

fn completed(bytes: &[u8]) -> Option<[u32; WORDS]> {
    let word = |i: usize| u32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap());
    (word(WORDS) == READY).then(|| std::array::from_fn(word))
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let device = &ctx().device;
        unsafe {
            if !self.mapped.is_null() {
                device.unmap_memory(self.memory);
            }
            device.destroy_buffer(self.buffer, None);
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_are_never_reused_across_recordings_or_past_the_frame_budget() {
        let mut budget = Budget::default();
        for slot in 0..MAX_SNAPSHOTS {
            let sequence = (slot / PER_RECORDING) as u64;
            assert_eq!(budget.reserve(sequence), Ok(slot));
            budget.recorded();
            if slot + 1 < MAX_SNAPSHOTS && slot % PER_RECORDING == PER_RECORDING - 1 {
                assert_eq!(budget.reserve(sequence), Err("snapshot_submission_budget"));
            }
        }
        assert_eq!(budget.reserve(u64::MAX), Err("snapshot_frame_budget"));
    }

    #[test]
    fn private_transfer_words_are_invisible_until_the_completion_marker() {
        let bytes = |marker| [3u32, 0, 9, 6, 4, marker].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        assert_eq!(completed(&bytes(0)), None);
        assert_eq!(completed(&bytes(READY)), Some([3, 0, 9, 6, 4]));
    }
}
