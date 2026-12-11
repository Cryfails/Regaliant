//! Small native Vulkan inputs shared by the image WhatIf witness fixtures.
use super::*;
use crate::gpu::native_frame::issue::{arena::Written, barrier::VkRecorder};
use std::sync::Arc;

pub(super) fn recorder() -> VkRecorder {
    VkRecorder::new(Vec::new(), Arc::new(Written::default())).expect("native witness recorder")
}

pub(super) struct DeviceBytes {
    range: GuestRange,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub(super) mapped: bool,
}

impl DeviceBytes {
    pub(super) fn filled(rec: &mut dyn Recorder, range: GuestRange, word: u32) -> Self {
        let c = ctx();
        let (buffer, memory, _) = c.device_buffer_addressed(range.len,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER)
            .expect("native witness source");
        rec.cp_fill(BufRef { buffer, offset: 0, len: range.len }, word).expect("device writer");
        Self { range, buffer, memory, mapped: true }
    }
}

impl Arena for DeviceBytes {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        let offset = r.base.checked_sub(self.range.base).ok_or(hole::ARENA_GAP)?;
        let end = offset.checked_add(r.len).ok_or(hole::ARENA_GAP)?;
        if !self.mapped || end > self.range.len {
            return Err(hole::ARENA_GAP);
        }
        Ok(BufRef { buffer: self.buffer, offset, len: r.len })
    }

    fn read(&self, _r: GuestRange, _bytes: &mut [u8]) -> Result<(), &'static str> {
        Err("desc_gpu_written_load")
    }

    fn save_hole(&self, _r: GuestRange) -> Option<&str> { None }

    fn gpu_written(&self, r: GuestRange) -> bool {
        self.range.base < r.base.saturating_add(r.len) && r.base < self.range.base + self.range.len
    }

    fn gpu_written_pieces(&self, r: GuestRange) -> Vec<(u64, u64)> {
        let start = self.range.base.max(r.base);
        let end = (self.range.base + self.range.len).min(r.base.saturating_add(r.len));
        if start < end { vec![(start, end)] } else { Vec::new() }
    }
}

impl Drop for DeviceBytes {
    fn drop(&mut self) {
        let c = ctx();
        unsafe {
            c.device.destroy_buffer(self.buffer, None);
            c.device.free_memory(self.memory, None);
        }
    }
}
