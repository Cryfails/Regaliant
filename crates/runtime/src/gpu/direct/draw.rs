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
                    device.cmd_draw_indexed(
                        cb,
                        indices,
                        instances,
                        first_index,
                        vertex_offset,
                        first_instance,
                    )
                }
                Self::Indirect {
                    buffer,
                    offset,
                    count,
                } => {
                    device.cmd_draw_indexed_indirect(cb, buffer, offset, count, RECORD_BYTES as u32)
                }
            }
        }
    }
}

/// Transform a private issue record. The old CPU member used firstIndex zero
/// at its retained offset. A union may use a different offset on that buffer.
#[allow(dead_code)] // W2 does not yet have the live ownership proof to issue.
fn w2_index_words(
    width: u32,
    group: vk::DescriptorBufferInfo,
    old: vk::DescriptorBufferInfo,
    mut words: [u32; 5],
) -> Option<[u32; 5]> {
    if !matches!(width, 2 | 4) || group.buffer == vk::Buffer::null() || group.buffer != old.buffer {
        return None;
    }
    let width = u64::from(width);
    let delta = old.offset.checked_sub(group.offset)?;
    let bytes = u64::from(words[0]) * width;
    if group.offset % width != 0
        || delta % width != 0
        || bytes == 0
        || bytes > old.range
        || delta.checked_add(bytes)? > group.range
    {
        return None;
    }
    old.offset.checked_add(bytes)?;
    words[2] = u32::try_from(delta / width).ok()?;
    Some(words)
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

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    #[test]
    fn rres_w2_rebases_actual_expanded_and_uploaded_card_arguments() {
        use super::super::ring::{pack_records, record_bytes};
        let buffer = vk::Buffer::from_raw(7);
        let mut original = [[0; 5]; 2];
        let mut rebased = [[0; 5]; 2];
        for i in 0..2 {
            let width = if i == 0 { 2 } else { 4 };
            let width_bytes = u64::from(width);
            let offset = (i as u64 + 1) * 64;
            let old = vk::DescriptorBufferInfo {
                buffer,
                offset: offset + 7 * width_bytes,
                range: 3 * width_bytes,
            };
            let group = vk::DescriptorBufferInfo {
                buffer,
                offset,
                range: 20 * width_bytes,
            };
            original[i] = [3, 2, 41 + i as u32, (-4_i32) as u32, 19];
            rebased[i] = w2_index_words(width, group, old, original[i]).unwrap();
            assert_eq!(
                group.offset + u64::from(rebased[i][2]) * width_bytes,
                old.offset
            );
            assert_eq!(w2_index_words(width, old, old, original[i]).unwrap()[2], 0);
            assert_eq!(
                w2_index_words(
                    width,
                    group,
                    vk::DescriptorBufferInfo {
                        offset: old.offset + 1,
                        ..old
                    },
                    original[i]
                ),
                None
            );
            assert_eq!(
                w2_index_words(
                    width,
                    vk::DescriptorBufferInfo {
                        range: 9 * width_bytes,
                        ..group
                    },
                    old,
                    original[i]
                ),
                None
            );
        }
        for (i, words) in rebased.into_iter().enumerate() {
            let members = [DerivedMember { bit: 0, words }];
            let mut expanded = None;
            assert_eq!(
                draws(&members, Mode::Expanded, 1, Uploaded::default(), |draw| {
                    expanded = Some(draw)
                }),
                1
            );
            assert_eq!(expanded, Some(Draw::Expanded(3, 2, 7, -4, 19)));
            let mut uploaded_words = [0; RECORD_BYTES];
            pack_records(&members, &mut uploaded_words);
            assert_eq!(uploaded_words, record_bytes([3, 2, 7, (-4_i32) as u32, 19]));
            let mut command = None;
            let upload = Uploaded {
                indirect: buffer,
                indirect_base: 256 + i as u64 * 64,
                ..Uploaded::default()
            };
            assert_eq!(
                draws(&members, Mode::Runs, 1, upload, |draw| command = Some(draw)),
                1
            );
            assert_eq!(
                command,
                Some(Draw::Indirect {
                    buffer,
                    offset: upload.indirect_base,
                    count: 1
                })
            );
        }
        assert_eq!(original[0][2], 41);
        assert_eq!(original[1][2], 42);
    }
}
