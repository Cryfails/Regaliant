//! Single-frame strict replay only. Keep the immutable ranges actually consumed
//! by the main indirect calls. No guest reads, render-pass splits or new waits.
//! These are resolved records, including any index rewrite or validation.
//! They cannot certify the original source, active shader inputs or pixels.

use super::{At, Recorder, record_bytes};
use crate::gpu::vk::ctx;
use ash::vk;
use std::io::Write;

const MAX_PACKETS: usize = 2048;
const MAX_BYTES: u64 = 128 * 1024;
const MAX_WINDOWS: usize = 8;

#[derive(Default)]
pub(super) struct Trace {
    windows: Vec<(u64, u64)>,
    packets: Vec<Packet>,
    bytes: u64,
    gap: Option<(u64, &'static str)>,
}

struct Packet {
    at: At,
    guest: u64,
    indexed: bool,
    count: u32,
    source: vk::Buffer,
    copy: vk::BufferCopy,
}

impl Trace {
    pub(super) fn parse(text: &str) -> Option<Box<Self>> {
        let mut trace = Self::default();
        for window in text.split(',') {
            let (start, end) = window.split_once("..")?;
            let (start, end) = (start.parse::<u64>().ok()?, end.parse::<u64>().ok()?);
            if start == 0
                || start > end
                || end >= (1u64 << super::super::compute::CMD_SEQ_BITS)
                || trace.windows.len() == MAX_WINDOWS
                || trace.windows.last().is_some_and(|&(_, prior)| prior >= start)
            {
                return None;
            }
            trace.windows.push((start, end));
        }
        Some(Box::new(trace))
    }

    pub(super) fn note(
        &mut self,
        at: At,
        guest: u64,
        indexed: bool,
        count: u32,
        source: vk::Buffer,
        offset: u64,
        dynamic: bool,
        closing: bool,
    ) {
        if self.gap.is_some()
            || at.queue != crate::gpu::GFX
            || !self.windows.iter().any(|&(lo, hi)| (lo..=hi).contains(&at.seq))
        {
            return;
        }
        let size = record_bytes(indexed) * u64::from(count);
        // A count word can leave a trailing range unwritten. Never copy that
        // range or the reserved count/padding before a fixed-count packet.
        let reason = if dynamic {
            "dynamic_count"
        } else if closing {
            "loop_closing_records"
        } else if size == 0 {
            "empty"
        } else if self.packets.len() == MAX_PACKETS {
            "packet_limit"
        } else if size > MAX_BYTES - self.bytes {
            "byte_limit"
        } else if self.packets.first().is_some_and(|first| first.source != source) {
            "multiple_buffers"
        } else {
            let copy = vk::BufferCopy::default()
                .src_offset(offset + 16)
                .dst_offset(self.bytes)
                .size(size);
            self.packets.push(Packet {
                at,
                guest,
                indexed,
                count,
                source,
                copy,
            });
            self.bytes += size;
            return;
        };
        self.gap = Some((at.seq, reason));
    }

    pub(super) fn record(self: Box<Self>, rec: &mut dyn Recorder) -> Option<Pending> {
        if let Some((seq, why)) = self.gap {
            println!("INDIRECT_GFX unsupported={why} seq={seq}");
            return None;
        }
        let Some(first) = self.packets.first() else {
            println!("INDIRECT_GFX unsupported=no_recorded_packets");
            return None;
        };
        let cb = rec.cmd();
        if cb == vk::CommandBuffer::null() || rec.failed().is_some() {
            println!("INDIRECT_GFX unsupported=recorder");
            return None;
        }
        let c = ctx();
        let Ok((buffer, memory, ptr)) = c.host_buffer(self.bytes, vk::BufferUsageFlags::TRANSFER_DST) else {
            println!("INDIRECT_GFX unsupported=host_allocation");
            return None;
        };
        let copies: Vec<_> = self.packets.iter().map(|p| p.copy).collect();
        let produced = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
        // Like the existing table readback. All ranges are in the draw
        // resolver's frame-owned TRANSFER_SRC ring. The destination is
        // separate coherent storage. VkRecorder's existing Ring::to_host
        // covers TRANSFER_WRITE -> HOST_READ before its final fence.
        unsafe {
            c.device
                .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[produced]));
            c.device.cmd_copy_buffer(cb, first.source, buffer, &copies);
        }
        Some(Pending {
            trace: self,
            buffer,
            memory,
            ptr,
        })
    }
}

// No Drop access to device memory on an unsuccessful submit or wait. The
// failed session cannot reuse the allocation and device teardown reclaims it.
pub struct Pending {
    trace: Box<Trace>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
}

impl Pending {
    /// # Safety
    /// Only after the successful final wait on the recorder used by record().
    pub(in crate::gpu::native_frame) unsafe fn after_fence(self, frame: usize) {
        let data = unsafe { std::slice::from_raw_parts(self.ptr, self.trace.bytes as usize) };
        let mut out = std::io::BufWriter::new(std::io::stdout().lock());
        let mut records = 0u64;
        for p in &self.trace.packets {
            let start = p.copy.dst_offset as usize;
            let bytes = &data[start..start + p.copy.size as usize];
            let _ = write!(
                out,
                "INDIRECT_GFX frame={frame} submit={} seq={} guest={:#x} indexed={} count={} resolved=",
                p.at.submit,
                p.at.seq,
                p.guest,
                u8::from(p.indexed),
                p.count
            );
            for word in bytes.chunks_exact(4) {
                let _ = write!(out, "{:08x}", u32::from_le_bytes(word.try_into().unwrap()));
            }
            let _ = writeln!(out);
            records += u64::from(p.count);
        }
        let _ = writeln!(
            out,
            "INDIRECT_GFX frame={frame} fenced=1 packets={} records={records} bytes={}",
            self.trace.packets.len(),
            self.trace.bytes
        );
        let c = ctx();
        unsafe {
            c.device.unmap_memory(self.memory);
            c.device.destroy_buffer(self.buffer, None);
            c.device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(seq: u64) -> At {
        At {
            queue: crate::gpu::GFX,
            seq,
            submit: 1,
            packet: 0,
        }
    }

    #[test]
    fn replay_indirect_windows_and_packed_regions() {
        for invalid in ["", "0..2", "3..2", "2..4,4..7", "1..1099511627776", "1..5,"] {
            assert!(Trace::parse(invalid).is_none());
        }
        let mut t = Trace::parse("2..4,7..7").unwrap();
        for seq in 1..=8 {
            t.note(at(seq), 0, seq == 7, 2, vk::Buffer::null(), seq * 80, false, false);
        }
        t.note(At { queue: 0, ..at(3) }, 0, false, 1, vk::Buffer::null(), 0, true, true);
        assert_eq!(t.gap, None);
        assert_eq!(t.packets.iter().map(|p| p.at.seq).collect::<Vec<_>>(), [2, 3, 4, 7]);
        assert_eq!(t.bytes, 136);
        let p = &t.packets[3].copy;
        assert_eq!((p.src_offset, p.dst_offset, p.size), (576, 96, 40));
    }

    #[test]
    fn replay_indirect_rejects_unwritten_or_excess_records() {
        for (count, dynamic, closing, why) in [
            (1, true, false, "dynamic_count"),
            (1, false, true, "loop_closing_records"),
            (u32::MAX, false, false, "byte_limit"),
        ] {
            let mut t = Trace::parse("2..2").unwrap();
            t.note(at(2), 0, true, count, vk::Buffer::null(), 0, dynamic, closing);
            assert_eq!(t.gap, Some((2, why)));
            assert!(t.packets.is_empty());
        }
    }
}
