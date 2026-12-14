//! The joined replay's Contents from before the capture input. Its source
//! is always the selected save's first hold, even when a later hold has
//! a record at the same address.

use std::{path::Path, sync::Arc};

use crate::gpu::native_frame::{
    compute::GuestRange,
    file_host::{BLOCK_BYTES, Save},
    images::{CaptureImageCopy, capture_image_copy, name},
    issue::{arena::save_hole_of, seam::hole},
    lr::host::SaveFacts,
    resource::{
        Access, Backing, Blocker, Evidence, ImageLayout, Region, Resource, ResourceHistory,
        Storage, VersionId, checked_end,
    },
    savefmt::{GimgMeta, GimgRec, read_gimg},
};

pub(crate) const INPUT_NAME: &str = "Contents from before the capture";
const START: usize = 0;
const CLOSED: &str = "capture_initial_contents_closed";
const CHANGED: &str = "capture_initial_backing_changed";
const NEWER: &str = "capture_initial_contents_superseded";

pub(crate) struct ContentsBeforeCapture {
    save: Arc<Save>,
    sealed: bool,
}

/// A source record in the selected save. There is no game command or queue
/// stamp in this provenance. The image index is the first hold's index even
/// when that record stores its bytes in another file of the same save.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    Buffer,
    Image { record: usize, fnv: u64 },
}

pub(crate) enum Payload {
    Buffer(Vec<u8>),
    Image(CaptureImageCopy),
}

pub(crate) struct Input {
    save: Arc<Save>,
    source: Source,
    target: Region,
    backing: Vec<Backing>,
    layout: Option<ImageLayout>,
    payload: Payload,
}

impl Input {
    pub fn provenance(&self) -> (&Path, usize, Source) {
        (&self.save.dir, START, self.source)
    }

    pub fn payload(&self) -> &Payload {
        &self.payload
    }
}

impl ContentsBeforeCapture {
    pub(super) fn new(save: Arc<Save>) -> Self {
        Self {
            save,
            sealed: false,
        }
    }

    /// Close before the first game submission, after startup copies have
    /// completed. No later hold, retry, or address reuse reopens the input.
    pub fn seal(&mut self) {
        self.sealed = true;
    }

    /// The supplied runs come from the restored startup maps, before any
    /// command can change the mappings or contents.
    pub fn buffer(&self, target: Region, backing: &[Backing]) -> Result<Input, String> {
        self.open()?;
        if matches!(target.resource, Resource::Image { .. })
            || target.rect.is_some()
            || target.z.is_some()
            || target.samples.is_some()
        {
            return Err("capture_initial_buffer_expected".into());
        }
        let backing = complete_backing(target.bytes, backing)?;
        let facts = SaveFacts::of_meta(&self.save.meta, START)?;
        if let Some(why) = facts.save_hole(target.bytes) {
            return Err(why.into());
        }
        if facts.non_resident(target.bytes) {
            return Err(hole::ARENA_GAP.into());
        }
        let blocks = self.save.frame_blocks(START)?;
        let bytes = read_buffer(target.bytes, |base| {
            let hash = blocks.get(&base).ok_or(hole::ARENA_GAP)?;
            self.save
                .inflate_block(*hash)
                .map_err(|(why, detail)| format!("{why}: {detail}"))
        })?;
        Ok(Input {
            save: self.save.clone(),
            source: Source::Buffer,
            target,
            backing,
            layout: None,
            payload: Payload::Buffer(bytes),
        })
    }

    /// The caller must provide the captured image's proven initial binding
    /// and incarnation. A gimg record alone cannot prove a layout or that an
    /// image later bound at this address belongs to that incarnation.
    pub fn image(
        &self,
        target: Region,
        layout: &ImageLayout,
        backing: &[Backing],
    ) -> Result<Input, String> {
        self.open()?;
        let backing = complete_backing(target.bytes, backing)?;
        let facts = SaveFacts::of_meta(&self.save.meta, START)?;
        if facts.non_resident(target.bytes) {
            return Err(hole::ARENA_GAP.into());
        }
        let base = layout.plane.base;
        let allowed = if layout.aspect == ash::vk::ImageAspectFlags::COLOR {
            "target_contents"
        } else {
            "target_depth"
        };
        // A record can resolve its own GPU-image hole. Other holes, even a
        // second hole at that same base, stay in force.
        for entry in &self.save.meta.holes[START] {
            let (kind, addr) = entry;
            if *addr == base && (kind == "gpu_image_contents" || kind == allowed) {
                continue;
            }
            if let Some(why) = save_hole_of(std::slice::from_ref(entry), target.bytes)
                .or_else(|| save_hole_of(std::slice::from_ref(entry), GuestRange { base, len: 1 }))
            {
                return Err(why.into());
            }
        }
        let missing = facts.save_hole_at(base).unwrap_or(hole::READ_BEFORE_WRITE);
        let frame = self.save.meta.gimg[START].as_ref().ok_or(missing)?;
        let (record, picked) = image_record(frame, layout, missing)?;
        if let Some(file_frame) = picked.from {
            let matching = self
                .save
                .meta
                .gimg
                .get(file_frame as usize)
                .and_then(Option::as_ref)
                .is_some_and(|file| file.recs.iter().any(|r| stored_image_matches(*r, picked)));
            if !matching {
                return Err("capture_initial_image_reference_unproven".into());
            }
        }
        let mut read = read_gimg(
            &self.save.dir,
            START,
            &GimgMeta {
                bytes: frame.bytes,
                recs: vec![picked],
            },
        )?;
        let upload = capture_image_copy(read.pop().ok_or(missing)?, layout, target)?;
        Ok(Input {
            save: self.save.clone(),
            source: Source::Image {
                record,
                fnv: picked.fnv,
            },
            target,
            backing,
            layout: Some(layout.clone()),
            payload: Payload::Image(upload),
        })
    }

    /// Before issuing a startup upload, and again on publication, require the
    /// exact backing, lifetime and an empty history. A possible or skipped
    /// destination takes precedence over the capture as well.
    pub fn check_destination(
        &self,
        input: &Input,
        current: Region,
        runs: &[Backing],
        history: &dyn ResourceHistory,
    ) -> Result<(), &'static str> {
        self.open()?;
        same_destination(
            Arc::ptr_eq(&self.save, &input.save),
            input.target,
            &input.backing,
            current,
            runs,
        )?;
        if let Resource::Image { id, surface, .. } = current.resource {
            if history.identity(surface)? != id {
                return Err(CHANGED);
            }
            let registered = history.layout(id, surface.aspect)?;
            if !input
                .layout
                .as_ref()
                .is_some_and(|start| same_layout(start, registered))
            {
                return Err(CHANGED);
            }
        }
        let mut checked = false;
        history.inspect(
            current,
            runs,
            Access::CpuWrite { slot: None },
            &mut |_, evidence| {
                checked = true;
                require_empty(evidence)
            },
        )?;
        checked.then_some(()).ok_or(hole::ARENA_GAP)
    }

    /// Call after the bytes are installed or the startup image copy has
    /// completed. The insertion runs under the same history lock as the
    /// check, using the capture source rather than a game operation.
    pub fn publish(
        &self,
        input: &Input,
        current: Region,
        runs: &[Backing],
        history: &mut dyn ResourceHistory,
        insert: impl FnOnce(
            &mut dyn ResourceHistory,
            Region,
            &[Backing],
            (&Path, usize, Source),
        ) -> Result<Vec<VersionId>, &'static str>,
    ) -> Result<Vec<VersionId>, &'static str> {
        self.check_destination(input, current, runs, history)?;
        insert(history, current, &input.backing, input.provenance())
    }

    fn open(&self) -> Result<(), &'static str> {
        (!self.sealed).then_some(()).ok_or(CLOSED)
    }
}

fn same_destination(
    same_save: bool,
    captured: Region,
    backing: &[Backing],
    target: Region,
    runs: &[Backing],
) -> Result<(), &'static str> {
    if !same_save {
        return Err("capture_initial_source_changed");
    }
    if captured != target || backing != complete_backing(target.bytes, runs)? {
        return Err(CHANGED);
    }
    Ok(())
}

fn same_layout(start: &ImageLayout, current: &ImageLayout) -> bool {
    Arc::ptr_eq(&start.layout, &current.layout)
        && start.format == current.format
        && start.aspect == current.aspect
        && start.extent == current.extent
        && start.layers == current.layers
        && start.samples == current.samples
        && start.stride == current.stride
        && start.plane == current.plane
        && start.metadata == current.metadata
}

fn require_empty(evidence: Evidence<'_>) -> Result<(), &'static str> {
    match evidence {
        Evidence::Missing("read_before_write") => Ok(()),
        Evidence::Missing(why) => Err(why),
        Evidence::Blocked(Blocker::Skipped { why, .. }) => Err(*why),
        Evidence::Blocked(Blocker::Possible(store)) => Err(store.why),
        Evidence::Version(_) => Err(NEWER),
    }
}

fn complete_backing(bytes: GuestRange, runs: &[Backing]) -> Result<Vec<Backing>, &'static str> {
    let end = checked_end(bytes)?;
    let mut cursor = bytes.base;
    let mut clipped = Vec::<Backing>::with_capacity(runs.len());
    for &run in runs {
        let held = match run.storage {
            Storage::Direct(r) => GuestRange {
                base: r.guest,
                len: r.backing.len,
            },
            Storage::Owned { bytes, .. } => bytes,
        };
        let lo = bytes.base.max(held.base);
        let hi = end.min(checked_end(held)?);
        if lo >= hi {
            continue;
        }
        if lo != cursor {
            return Err(hole::ARENA_GAP);
        }
        let piece = run.clip(GuestRange {
            base: lo,
            len: hi - lo,
        })?;
        for prior in &clipped {
            if prior.overlaps(piece)? {
                return Err("resource_alias_unproven");
            }
        }
        clipped.push(piece);
        cursor = hi;
    }
    if cursor != end {
        return Err(hole::ARENA_GAP);
    }
    Ok(clipped)
}

fn read_buffer(
    bytes: GuestRange,
    mut block: impl FnMut(u64) -> Result<Vec<u8>, String>,
) -> Result<Vec<u8>, String> {
    let end = checked_end(bytes)?;
    let size = usize::try_from(bytes.len).map_err(|_| "capture_initial_buffer_too_large")?;
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|_| "capture_initial_buffer_too_large")?;
    let mut cursor = bytes.base;
    while cursor < end {
        let base = cursor & !(BLOCK_BYTES - 1);
        let start = (cursor - base) as usize;
        let count = (end - cursor).min(BLOCK_BYTES - start as u64) as usize;
        let raw = block(base)?;
        data.extend_from_slice(raw.get(start..start + count).ok_or(hole::ARENA_GAP)?);
        cursor += count as u64;
    }
    Ok(data)
}

fn image_record(
    frame: &GimgMeta,
    layout: &ImageLayout,
    missing: &'static str,
) -> Result<(usize, GimgRec), &'static str> {
    let mut at_base = frame
        .recs
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, r)| r.base == layout.plane.base)
        .peekable();
    if at_base.peek().is_none() {
        return Err(missing);
    }
    let mut matching = at_base.filter(|(_, r)| {
        r.vkformat == layout.format.as_raw()
            && (r.width, r.height, r.depth)
                == (
                    layout.extent.width,
                    layout.extent.height,
                    layout.extent.depth,
                )
            && r.layers == layout.layers
            && r.levels as usize == layout.layout.mips.len()
    });
    let picked = matching.next().ok_or(name::GPU_IMAGE_SAVED_SPEC_DIFFERS)?;
    if matching.next().is_some() {
        return Err("capture_initial_image_ambiguous");
    }
    Ok(picked)
}

fn stored_image_matches(stored: GimgRec, requested: GimgRec) -> bool {
    stored.from.is_none()
        && stored.identity() == requested.identity()
        && stored.offset == requested.offset
        && stored.bytes == requested.bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        detile,
        issue::seam::RangeMark,
        resource::{Content, Producer, ResourceVersion},
    };
    use ash::vk;

    fn range(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    fn owned(bytes: GuestRange, allocation: u64, lifetime: u64) -> Backing {
        Backing {
            allocation,
            storage: Storage::Owned {
                bytes,
                offset: 0,
                lifetime,
            },
            mark: RangeMark {
                touched: 0,
                image: 0,
                cp: 0,
                map: 4,
                copies: 0,
            },
            watch: 0,
        }
    }

    fn host(bytes: GuestRange) -> Region {
        Region {
            resource: Resource::Host,
            bytes,
            rect: None,
            z: None,
            samples: None,
        }
    }

    #[test]
    fn n16k_initial_buffer_requires_every_byte_and_keeps_actual_zeros() {
        let bytes = range(BLOCK_BYTES - 2, 5);
        let prefix = |last: [u8; 2]| {
            let mut block = vec![99; BLOCK_BYTES as usize];
            block[BLOCK_BYTES as usize - 2..].copy_from_slice(&last);
            block
        };
        let from_gameplay = read_buffer(bytes, |base| match base {
            0 => Ok(prefix([0, 5])),
            BLOCK_BYTES => Ok(vec![0, 17, 3, 99]),
            _ => panic!("unexpected block"),
        })
        .unwrap();
        assert_eq!(from_gameplay, [0, 5, 0, 17, 3]);
        let captured_zero = read_buffer(bytes, |base| {
            Ok(if base == 0 {
                prefix([0, 0])
            } else {
                vec![0; 3]
            })
        })
        .unwrap();
        assert_eq!(captured_zero, [0; 5]);
        let missing = read_buffer(bytes, |base| {
            Ok(if base == 0 {
                prefix([0, 0])
            } else {
                vec![0; 2]
            })
        });
        assert_eq!(missing.unwrap_err(), hole::ARENA_GAP);
    }

    #[test]
    fn n16k_initial_publication_refuses_foreign_replaced_and_newer_contents() {
        let target = host(range(0x100, 16));
        let start = owned(target.bytes, 5, 9);
        assert_eq!(
            same_destination(true, target, &[start], target, &[start]),
            Ok(())
        );
        assert_eq!(
            same_destination(false, target, &[start], target, &[start]),
            Err("capture_initial_source_changed")
        );
        let replaced = owned(target.bytes, 5, 10);
        assert_eq!(
            same_destination(true, target, &[start], target, &[replaced]),
            Err(CHANGED)
        );
        let remapped = Backing {
            mark: RangeMark {
                map: 5,
                ..start.mark
            },
            ..start
        };
        assert_eq!(
            same_destination(true, target, &[start], target, &[remapped]),
            Err(CHANGED)
        );
        assert_eq!(
            complete_backing(target.bytes, &[owned(range(0x100, 15), 5, 9)]),
            Err(hole::ARENA_GAP)
        );
        let alias = owned(range(0x108, 8), 5, 9);
        assert_eq!(
            complete_backing(target.bytes, &[owned(range(0x100, 8), 5, 9), alias]),
            Err("resource_alias_unproven")
        );
        assert_eq!(
            require_empty(Evidence::Missing("read_before_write")),
            Ok(())
        );
        assert_eq!(
            require_empty(Evidence::Missing("resource_resolve_pending")),
            Err("resource_resolve_pending")
        );
        let version = ResourceVersion {
            id: VersionId(1),
            region: target,
            backing: start,
            origin: None,
            content: Content::Plain,
            producer: Producer::Host { event: 1 },
        };
        assert_eq!(require_empty(Evidence::Version(&version)), Err(NEWER));
    }

    #[test]
    fn n16k_initial_image_selection_requires_the_exact_first_hold_record() {
        let base = 0x200;
        let native = detile::NativeLayout::for_game(&detile::SurfaceDesc {
            sw_mode: 0,
            format: 56,
            width: 4,
            height: 2,
            levels: 1,
            slices: 1,
            linear_pitch: Some(8),
        })
        .unwrap();
        let layout = ImageLayout {
            format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D {
                width: 4,
                height: 2,
                depth: 1,
            },
            layers: 1,
            samples: 1,
            stride: native.slice_size,
            plane: range(base, native.slice_size),
            layout: Arc::new(native),
            metadata: Arc::from([]),
        };
        assert!(same_layout(&layout, &layout.clone()));
        let other = ImageLayout {
            layout: Arc::new((*layout.layout).clone()),
            ..layout.clone()
        };
        assert!(!same_layout(&layout, &other));
        let real = GimgRec {
            base,
            vkformat: layout.format.as_raw(),
            width: 4,
            height: 2,
            layers: 1,
            depth: 1,
            levels: 1,
            offset: 0,
            bytes: 32,
            fnv: 1234,
            from: None,
            srcs: None,
            stencil_layout: None,
        };
        let missing = "gpu_image_contents";
        let candidates = |recs| GimgMeta { bytes: 32, recs };
        assert_eq!(
            image_record(&GimgMeta::default(), &layout, missing),
            Err(missing)
        );
        for wrong in [
            GimgRec {
                vkformat: vk::Format::R16G16B16A16_SFLOAT.as_raw(),
                ..real
            },
            GimgRec { width: 8, ..real },
            GimgRec { levels: 2, ..real },
            GimgRec { layers: 2, ..real },
        ] {
            assert_eq!(
                image_record(&candidates(vec![wrong]), &layout, missing),
                Err(name::GPU_IMAGE_SAVED_SPEC_DIFFERS)
            );
        }
        assert_eq!(
            image_record(&candidates(vec![real]), &layout, missing),
            Ok((0, real))
        );
        assert_eq!(
            image_record(&candidates(vec![real, real]), &layout, missing),
            Err("capture_initial_image_ambiguous")
        );
        assert!(stored_image_matches(
            real,
            GimgRec {
                from: Some(2),
                ..real
            }
        ));
        assert!(!stored_image_matches(GimgRec { fnv: 0, ..real }, real));
        assert!(!stored_image_matches(GimgRec { offset: 32, ..real }, real));
    }
}
