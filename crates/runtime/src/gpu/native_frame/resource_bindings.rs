//! Bind prepared material descriptors through an ordinary descriptor set.

use super::{compute::GuestRange, resource::BindingBackend, setpool::SetPool};
use ash::vk;

/// Check the host's reserved guest address window. This is only an address
/// check. The ordered arena still supplies mapping and access evidence.
pub(crate) fn guest_memory_range(base: u64, len: u64) -> Option<GuestRange> {
    let end = base.checked_add(len)?;
    (base >= crate::mem::GUEST_BASE && end <= crate::mem::GUEST_END)
        .then_some(GuestRange { base, len })
}

/// An indexed material requires the indexed program, and every other material
/// can use its own ordinary layout, even when indexed tables also exist.
pub(crate) fn backend(
    device: BindingBackend,
    indexed_program: bool,
) -> Result<BindingBackend, &'static str> {
    match (device, indexed_program) {
        (_, false) => Ok(BindingBackend::Sets),
        (BindingBackend::Indexed, true) => Ok(BindingBackend::Indexed),
        (BindingBackend::Sets, true) => Err("bindless_unavailable"),
    }
}

/// Allocate and write an ordinary set from the recorder's existing pool.
/// Use an ordinary layout from preparation, including for a small layout on
/// devices that cannot push descriptors. Do not reset while a batch uses it.
///
/// # Safety
/// The layout and writes must describe the complete prepared interface on this
/// device, and all referenced resources must outlive the GPU access.
pub(crate) unsafe fn material_set(
    pool: &mut SetPool,
    layout: vk::DescriptorSetLayout,
    writes: &mut [vk::WriteDescriptorSet<'_>],
) -> Result<vk::DescriptorSet, &'static str> {
    if layout == vk::DescriptorSetLayout::null() {
        return Err("resource_bindings_unavailable");
    }
    let set = pool.set_for(layout)?;
    for write in &mut *writes {
        write.dst_set = set;
    }
    if !writes.is_empty() {
        unsafe {
            crate::gpu::vk::ctx()
                .device
                .update_descriptor_sets(writes, &[])
        };
    }
    Ok(set)
}

/// A native buffer run returned by the ordered arena. The resolver must
/// establish readability or writability for the selected backing generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferRun {
    pub guest: GuestRange,
    pub buffer: vk::Buffer,
    pub offset: u64,
}

/// Find exactly the ordered slices of a binding that spans multiple native
/// allocations. A single valid run stays borrowed and allocates nothing.
/// `runs` comes sorted by guest base, with no overlaps, from the ordered arena.
/// Consumers either bind each slice or gather them in order into native storage.
pub(crate) fn buffer_runs(
    request: GuestRange,
    runs: &[BufferRun],
) -> Result<impl Iterator<Item = BufferRun> + '_, &'static str> {
    let start = request.base;
    let end = start
        .checked_add(request.len)
        .filter(|&end| end > start)
        .ok_or("arena_gap")?;
    let first = runs
        .partition_point(|run| run.guest.base <= start)
        .checked_sub(1)
        .ok_or("arena_gap")?;
    let mut covered = start;
    let mut count = 0;
    for run in &runs[first..] {
        let bound = run
            .guest
            .base
            .checked_add(run.guest.len)
            .ok_or("arena_gap")?;
        if covered < run.guest.base
            || covered >= bound
            || run.buffer == vk::Buffer::null()
            || count != 0 && run.guest.base != covered
        {
            return Err("arena_gap");
        }
        let len = end.min(bound) - run.guest.base;
        run.offset.checked_add(len).ok_or("arena_gap")?;
        covered = end.min(bound);
        count += 1;
        if covered == end {
            break;
        }
    }
    if covered != end {
        return Err("arena_gap");
    }
    Ok(runs[first..first + count].iter().map(move |run| {
        let base = start.max(run.guest.base);
        let len = end.min(run.guest.base + run.guest.len) - base;
        BufferRun {
            guest: GuestRange { base, len },
            buffer: run.buffer,
            offset: run.offset + (base - run.guest.base),
        }
    }))
}
