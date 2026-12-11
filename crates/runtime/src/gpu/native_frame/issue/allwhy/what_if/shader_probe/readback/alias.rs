//! Private buffer bindings which overlap in guest memory share a Vulkan buffer.

use super::*;

struct Member {
    index: usize,
    range: GuestRange,
    written: bool,
    texel: bool,
}

// Vulkan VkWriteDescriptorSet pBufferInfo-00328 and VkBufferViewCreateInfo
// offset-00925 constrain descriptor offsets, not guest addresses.
fn offset_offered(offset: u64, texel: bool, limits: &vk::PhysicalDeviceLimits) -> bool {
    let align = if texel { limits.min_texel_buffer_offset_alignment } else { limits.min_storage_buffer_offset_alignment };
    offset == 0 || align != 0 && offset % align == 0
}

pub(super) fn groups<'a>(
    entries: impl IntoIterator<Item = &'a Input>, limits: &vk::PhysicalDeviceLimits,
) -> Result<Vec<Vec<usize>>, &'static str> {
    let mut members = Vec::new();
    let mut images = Vec::new();
    for (index, entry) in entries.into_iter().enumerate() {
        match entry {
            Input::Buffer { range, written, texel, .. } => members.push(Member { index, range: *range, written: *written, texel: texel.is_some() }),
            Input::Image { range, spec, .. } => images.push((*range, spec.storage)),
            Input::Sampler(_) => {}
        }
    }
    let overlaps = crate::gpu::native_frame::guest::overlaps;
    // Vulkan Memory Aliasing: host-accessible buffers have addressable byte
    // layouts. An optimal image does not supply that interpretation.
    if members.iter().any(|member| images.iter().any(|&(image, written)| (written || member.written) && overlaps(member.range, image))) {
        return Err("probe_mixed_image_buffer_alias_layout_unproved");
    }
    members.sort_by_key(|member| member.range.base);
    let mut groups = Vec::new();
    let mut cursor = 0;
    while cursor < members.len() {
        let first = cursor;
        let mut end = members[first].range.base + members[first].range.len;
        cursor += 1;
        while cursor < members.len() && members[cursor].range.base < end {
            let range = members[cursor].range;
            end = end.max(range.base + range.len);
            cursor += 1;
        }
        let group = &members[first..cursor];
        if group.len() == 1 || !group.iter().any(|member| member.written) {
            continue;
        }
        let base = group[0].range.base;
        if group.iter().any(|member| !offset_offered(member.range.base - base, member.texel, limits)) {
            return Err("probe_buffer_alias_descriptor_alignment_unoffered");
        }
        groups.push(group.iter().map(|member| member.index).collect());
    }
    Ok(groups)
}


pub(super) fn share_images(entries: &mut [Input]) -> Result<(), &'static str> {
    let overlaps = crate::gpu::native_frame::guest::overlaps;
    for i in 0..entries.len() {
        let (earlier, rest) = entries.split_at_mut(i);
        let Input::Image { spec, tsharp, source, range } = &mut rest[0] else { continue; };
        for (owner, entry) in earlier.iter_mut().enumerate() {
            let Input::Image { spec: other, range: bytes, tsharp: other_tsharp, source: other_source } = entry else { continue; };
            if !(spec.storage || other.storage) || !overlaps(*range, *bytes) {
                continue;
            }
            // View-compatible equal T#s address the same texels. Other
            // optimal image layouts do not expose a portable byte overlap.
            if !spec.storage || !other.storage || spec.atomic != other.atomic
                || tsharp != other_tsharp || spec.format != other.format
            {
                return Err("probe_private_image_alias_layout_unproved");
            }
            let owner = match other_source {
                Source::SharedImage(owner) => *owner,
                _ => owner,
            };
            *source = Source::SharedImage(owner);
            other.storage_read |= spec.storage_read;
        }
    }
    Ok(())
}

type Binding = (Arc<Buffer>, Vsharp, GuestRange, Option<Texel>, bool, u64, u64);

pub(super) fn prepare(
    c: &'static device::Ctx, entries: &mut [Option<Input>],
) -> Result<HashMap<usize, Binding>, &'static str> {
    let groups = groups(entries.iter().map(|e| e.as_ref().expect("unprepared input")), &c.limits)?;
    let mut out = HashMap::new();
    for group in groups {
        let mut parts = Vec::with_capacity(group.len());
        let mut usage = vk::BufferUsageFlags::empty();
        for i in group {
            let Some(Input::Buffer { desc, range, source, texel, written }) = entries[i].take() else {
                unreachable!("alias planner only returns buffers")
            };
            usage |= buffer_usage(texel.as_ref());
            parts.push((i, desc, range, source, texel, written));
        }
        let base = parts[0].2.base;
        let end = parts.iter().map(|(_, _, range, ..)| range.base + range.len).max().unwrap();
        let backing = Arc::new(Buffer::private(end - base, usage, MAX_ALLOCATION)?);
        let mut covered = 0u64;
        for (i, desc, range, source, texel, written) in parts {
            let offset = range.base - base;
            let old = covered.saturating_sub(offset).min(range.len);
            let bytes = match &source {
                Source::Saved(bytes) => bytes.as_slice(),
                Source::Captured(buffer) => unsafe { std::slice::from_raw_parts(buffer.mapped(), range.len as usize) },
                _ => return Err("probe_command_time_resource_copy_unrecorded"),
            };
            let dest = unsafe { backing.mapped().add(offset as usize) };
            if unsafe { std::slice::from_raw_parts(dest, old as usize) } != &bytes[..old as usize] {
                return Err("probe_buffer_alias_input_versions_differ");
            }
            unsafe { dest.add(old as usize).copy_from_nonoverlapping(bytes[old as usize..].as_ptr(), (range.len - old) as usize); }
            let allocation = if covered == 0 { backing.allocation } else { 0 };
            covered = covered.max(offset + range.len);
            out.insert(i, (backing.clone(), desc, range, texel, written, offset, allocation));
        }
    }
    Ok(out)
}
