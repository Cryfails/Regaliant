use ash::vk;

use super::derive::DerivedMember;
use super::record::{DrawWords, RECORD_BYTES};
use super::ring::Uploaded;
use super::runs::first_run;
use super::walk::Mode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Draw {
    Expanded(u32, u32, u32, i32, u32),
    Indirect {
        buffer: vk::Buffer,
        offset: u64,
        count: u32,
    },
}

impl Draw {
    pub unsafe fn record(self, cb: vk::CommandBuffer, device: &ash::Device) {
        unsafe {
            match self {
                Self::Expanded(indices, instances, first_index, vertex_offset, first_instance) => {
                    device.cmd_draw_indexed(cb, indices, instances, first_index, vertex_offset, first_instance)
                }
                Self::Indirect { buffer, offset, count } => {
                    device.cmd_draw_indexed_indirect(cb, buffer, offset, count, RECORD_BYTES as u32)
                }
            }
        }
    }
}

pub(super) fn draws(
    mut members: &[DerivedMember],
    mode: Mode,
    limit: u32,
    upload: Uploaded,
    mut emit: impl FnMut(Draw),
) -> u64 {
    let mut calls = 0;
    while let Some(member) = members.first() {
        let count = match mode {
            Mode::Expanded => {
                let (n, instances, first, vertex, instance) = DrawWords(member.words).expanded();
                emit(Draw::Expanded(n, instances, first, vertex, instance));
                1
            }
            Mode::CardRead | Mode::Runs => {
                let count = if mode == Mode::Runs {
                    first_run(members, limit)
                } else {
                    1
                };
                emit(Draw::Indirect {
                    buffer: upload.indirect,
                    offset: upload.indirect_base + u64::from(member.bit) * RECORD_BYTES as u64,
                    count,
                });
                count as usize
            }
        };
        calls += 1;
        members = &members[count..];
    }
    calls
}
