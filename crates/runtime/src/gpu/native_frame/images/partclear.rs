//! A fill of some of a colour target's metadata blocks (CMASK or DCC): the pixels of those blocks, cleared the PC way.
//!
//! A fill that holds the whole metadata of a target (or of the bound slices) is a clear of the whole image: `plan_color_clear`, applied as the pass's
//! load clear. A fill of part of the metadata changes the tiles it holds only. Metadata is cut into blocks, and a block is a rectangle of one slice
//! (addrlib gfx10, `HwlComputeCmaskAddrFromCoord` and `HwlComputeDccAddrFromCoord`: `xb = x / metaBlkWidth`, `yb = y / metaBlkHeight`,
//! `blkIndex = yb * pitchInBlock + xb`, `sliceSize * slice` bytes in; `metaclear::blocks_area`). The state each fill word means is the one the whole
//! fill uses (`metaclear::cmask_state`, `metaclear::dcc_code`): a clear to a value, or a state that leaves the colours as they are. The pixels of the
//! blocks a clearing piece holds are cleared as Vulkan clears a rectangle: `vkCmdClearAttachments` inside a dynamic rendering instance that loads and
//! stores the attachment ("clears all samples in the named rectangle"; the rest of the image is untouched). A piece that starts or ends inside a block, a
//! plane the registers cannot size, a state that has no value, or a fill that is no clear of this image is the named hole, whole, as before: nothing
//! is recorded unless every piece of the fill has its answer.
//!
//! A DCC fill that starts or ends inside a block is placed by the key byte map (`metaclear::dcc_cells_in`, `GFX10_DCC_64K_R_X_PATIDX` and `GFX10_DCC_64K_R_X_SW_PATTERN`): exactly the cells
//! of the bytes it holds are cleared. A plane whose base carries the surface's pipe xor is placed with it (`metaclear::plane_origin`). There is no cap on the rectangles.
//!
//! Cost: nothing unless a fill is pending over a bound target's metadata and it is partial. Then one pass over the fill's pieces and blocks (the rectangles are not capped:
//! `vkCmdClearAttachments` takes any `rectCount`), and one rendering instance with one clear call for each array slice the fill reaches.

use super::*;
use super::planes::SampleGather;
use crate::gpu::native_frame::issue::seam::graphics_scoped;
use super::target_spec::{COLOR_CLEAR_CHANGED, COLOR_CLEAR_QUEUE, MetaBind, target_fill_placement, MetaKind, TargetSpec, cmask_geometry_of, dcc_geometry_of, proven_clear_words};

/// G487 carry census name (unit N20-DC2): a partial fill whose memory has no buffer the clear can depend on (`target_fill_placement` refused) is recorded all the
/// same, and counted by `partial_meta_clear`. Noted as `stand_in:color_partial_fill_unplaced_owed` beside the placement's own refusal name.
pub(super) const PARTIAL_FILL_UNPLACED_OWED: &str = "color_partial_fill_unplaced_owed";

/// One piece of a partial fill, decided.
pub(super) struct PartialPiece {
    fill: metaclear::MetaFill,
    /// The clear its blocks ask for, or None when the piece leaves the colours as they are.
    clear: Option<PartialClear>,
    /// The tiles whose samples are gathered from sample 0 (CMASK "FMASK cleared to 0" with no clear of the colour beside it).
    gather: Vec<metaclear::AreaRect>,
}

pub(super) struct PartialClear {
    value: vk::ClearColorValue,
    rects: Vec<metaclear::AreaRect>,
    /// The colour came from the clear registers (DCC code 0x20 or CMASK state 0x0).
    register: bool,
}

impl PartialPiece {
    #[cfg(test)]
    pub(super) fn rects(&self) -> Option<&[metaclear::AreaRect]> {
        self.clear.as_ref().map(|c| c.rects.as_slice())
    }
}

/// What every piece of a partial fill over `m`'s plane asks for (the pure half of [`NativeImages::partial_meta_clear`]): each piece's state and, for a
/// clearing piece, its colour and pixel rectangles. `words` are CB_COLORn_CLEAR_WORD0/1 when the registers prove them.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_partial(pieces: &[metaclear::MetaFill], m: &MetaBind, geometry: &metaclear::MetaGeometry, t: &TargetSpec, words: Option<[u32; 2]>) -> Result<Vec<PartialPiece>, &'static str> {
    let mut plan = Vec::with_capacity(pieces.len());
    // The plane's blocks start at its origin, its pipe xor in the base's low bits (`metaclear::plane_origin`).
    // A base no xor makes is named where a piece is placed (so a fill that needs no placement keeps its own name first).
    let placed = metaclear::plane_origin(m.base, geometry, false);
    for &fill in pieces {
        let (code, comp_swap) = match m.kind {
            // Every nibble of the word is a tile's state, placed by addrlib's CMASK pattern table (`metaclear::cmask_plan`): the tiles in the registers' clear state are cleared to
            // their colour, the tiles whose FMASK reads sample 0 are gathered, the tiles in the colours-expanded states change nothing.
            MetaKind::Cmask { comp_swap, samples, .. } => {
                let (origin, xor_bytes) = placed?;
                let tiles = metaclear::cmask_plan(&Ok(*geometry), t.layers, t.width, t.height, samples, fill.lo - origin, fill.hi - origin, fill.word, false, xor_bytes)?;
                let clear = if tiles.clear.is_empty() {
                    None
                } else {
                    let value = metaclear::dcc_clear(metaclear::DccCode::Register, t.format, comp_swap, words)?;
                    Some(PartialClear { value, rects: tiles.clear, register: true })
                };
                plan.push(PartialPiece { fill, clear, gather: tiles.gather0 });
                continue;
            }
            MetaKind::Dcc { comp_swap, shared, .. } => {
                if shared {
                    return Err(metaclear::name::DCC_SHARED_UNRESOLVED);
                }
                (Some(metaclear::dcc_code(fill.word)?), comp_swap)
            }
            MetaKind::Htile { .. } => return Err(metaclear::name::FILL_PARTIAL),
        };
        let Some(code) = code else {
            plan.push(PartialPiece { fill, clear: None, gather: Vec::new() });
            continue;
        };
        let value = metaclear::dcc_clear(code, t.format, comp_swap, words)?;
        let (origin, xor_bytes) = placed?;
        let (lo, hi) = (fill.lo - origin, fill.hi - origin);
        let rects = if lo % geometry.block_bytes == 0 && hi % geometry.block_bytes == 0 {
            metaclear::blocks_area(geometry, t.layers, t.width, t.height, lo, hi)?
        } else if t.samples == 1 {
            // A fill inside a block: the key bytes it holds, each on the cells addrlib puts it on. Only a one sample 2D surface has DCC addresses (`HwlSupportComputeDccAddrFromCoord`).
            let Some(elem) = format_table::color(t.format).map(|c| c.block.bytes).filter(|b| b.is_power_of_two() && *b <= 16).map(|b| b.trailing_zeros()) else {
                return Err(metaclear::name::EXTENT_UNPROVEN);
            };
            metaclear::dcc_cells_in(geometry, t.layers, t.width, t.height, elem, m.pipe_aligned, lo, hi, xor_bytes)?
        } else {
            return Err(metaclear::name::FILL_PARTIAL);
        };
        plan.push(PartialPiece { fill, clear: Some(PartialClear { value, rects, register: code == metaclear::DccCode::Register }), gather: Vec::new() });
    }
    Ok(plan)
}

pub(super) enum PartialClearError {
    Unproved(&'static str),
    Recording(&'static str),
}

impl PartialClearError {
    pub(super) fn reason(self) -> &'static str {
        match self {
            Self::Unproved(why) | Self::Recording(why) => why,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PartialClearRoute {
    None,
    Attachment,
    Transfer,
    Storage,
}

fn partial_clear_route(clear: bool, graphics: bool, samples: u32) -> PartialClearRoute {
    match (clear, graphics, samples) {
        (false, _, _) => PartialClearRoute::None,
        (true, true, _) => PartialClearRoute::Attachment,
        (true, false, 0 | 1) => PartialClearRoute::Transfer,
        (true, false, _) => PartialClearRoute::Storage,
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A fill that holds part of a bound target's metadata (CMASK or DCC): the pixels of the blocks it holds are cleared, the states that leave the
    /// colours alone are taken as no change, and the caller takes the fill. `Err` names why the fill is no clear of this image (it is a hole, whole;
    /// nothing was recorded). See the module text.
    pub(super) fn partial_meta_clear(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, t: &TargetSpec, m: MetaBind) -> Result<(), PartialClearError> {
        let (geometry, words) = match m.kind {
            MetaKind::Cmask { words, .. } => (cmask_geometry_of(regs, slot, t).map_err(PartialClearError::Unproved)?, words),
            MetaKind::Dcc { words, .. } => (dcc_geometry_of(regs, slot, t).map_err(PartialClearError::Unproved)?, words),
            MetaKind::Htile { .. } => return Err(PartialClearError::Unproved(metaclear::name::FILL_PARTIAL)),
        };
        let size = m.size.map_err(PartialClearError::Unproved)?;
        if geometry.slice_bytes().checked_mul(t.layers.max(1) as u64) != Some(size) {
            return Err(PartialClearError::Unproved(metaclear::name::EXTENT_UNPROVEN));
        }
        let (lo, hi) = m.void_range();
        let pieces = self.refills.meta.runs(lo, hi);
        if pieces.is_empty() {
            return Ok(());
        }
        match self.active.surfaces.get(&t.base) {
            Some(e) if e.layers == t.layers && e.aspect.contains(vk::ImageAspectFlags::COLOR) => {}
            _ => return Err(PartialClearError::Unproved(metaclear::name::EXTENT_UNPROVEN)),
        }
        let plan = plan_partial(&pieces, &m, &geometry, t, proven_clear_words(regs, slot, t.format, words)).map_err(PartialClearError::Unproved)?;
        let word0 = 0x28C8C + 0x3C * slot;
        let needs_clear = plan.iter().any(|p| p.clear.is_some());
        // A render pass and vkCmdClearAttachments require a graphics pool. A live compute queue uses a graphics side batch. Where none is offered the rectangles are
        // written by buffer-to-image copies of the packed clear colour (`stage_clear_copies`, unit N20-DC3): `vkCmdCopyBufferToImage` runs on a compute or transfer queue.
        // Buffer copies require one sample. Use the storage view for multisample clears.
        let route = partial_clear_route(needs_clear, needs_clear && io.rec.graphics_work_offered(), self.active.surfaces[&t.base].samples);
        let off_graphics = matches!(route, PartialClearRoute::Transfer | PartialClearRoute::Storage);
        // The fill is a recorded guest buffer producer, as for the whole fill's clear: the recorder attaches its submission dependency before the clear.
        // G487 carry: the clear's value and rectangles come from the fill's words, which the engine holds, so a fill whose memory has no buffer to depend on
        // (`target_fill_placement` refused: nothing of it is resident) only loses that ordering edge. The clear is recorded and the missing placement is counted
        // (`stand_in:color_partial_fill_unplaced_owed` beside the placement's own name), never a refused bind. Strict and every non-carry bind keep the refusal.
        for piece in &plan {
            if piece.clear.is_some() {
                match target_fill_placement::<false>(io.arena, GuestRange { base: piece.fill.lo, len: piece.fill.hi - piece.fill.lo }, slot as u8, None) {
                    Ok(source) => io.rec.buffer_use(source, Use::Read),
                    Err(why) if self.carrying() => self.stand_note(PARTIAL_FILL_UNPLACED_OWED, t.base, why),
                    Err(why) => return Err(PartialClearError::Recording(why)),
                }
            }
        }
        // The views and the command first: nothing is changed unless every instance can be recorded.
        let mut views = Vec::new();
        let (image, aspect);
        {
            let e = self.active.surfaces.get_mut(&t.base).expect("held colour target");
            for piece in plan.iter().filter(|_| !off_graphics) {
                let Some(clear) = &piece.clear else { continue };
                let mut last = None;
                for r in &clear.rects {
                    if last == Some(r.layer) {
                        continue;
                    }
                    last = Some(r.layer);
                    let key = ViewKey { ty: vk::ImageViewType::TYPE_2D.as_raw(), format: e.format.as_raw(), aspect: vk::ImageAspectFlags::COLOR.as_raw(),
                        comps: [0; 4], levels: (0, 1), layers: (r.layer, 1), min_lod: 0, slices: (0, 0), purpose: Purpose::Color };
                    views.push((r.layer, Self::view_in(e, t.base, key).map_err(PartialClearError::Recording)?));
                }
            }
            (image, aspect) = (e.image, e.aspect);
        }
        let (width, height) = {
            let e = &self.active.surfaces[&t.base];
            (e.width, e.height)
        };
        if off_graphics {
            let format = self.active.surfaces[&t.base].format;
            let work = if route == PartialClearRoute::Storage {
                let prepared = self.prepare_msaa_clears(t.base, &plan).map_err(PartialClearError::Recording)?;
                OffGraphicsClear::Storage(prepared)
            } else {
                OffGraphicsClear::Copy(self.stage_clear_copies(format, &plan).map_err(PartialClearError::Recording)?)
            };
            if matches!(m.kind, MetaKind::Dcc { .. }) {
                self.refresh_carried_meta();
                self.stale_carried_meta(lo, hi).map_err(PartialClearError::Recording)?;
                self.stale_held_meta(t.base).map_err(PartialClearError::Recording)?;
            }
            match work {
                OffGraphicsClear::Storage(clear) => clear.record(io, image, aspect),
                OffGraphicsClear::Copy(jobs) => record_clear_copies(io, image, aspect, jobs),
            }.map_err(PartialClearError::Recording)?;
        } else if route == PartialClearRoute::Attachment {
            graphics_scoped(&mut *io.rec, |rec| {
                record_partial_clears(rec, image, aspect, (width, height), &plan, &views, || {
                    if matches!(m.kind, MetaKind::Dcc { .. }) {
                        self.refresh_carried_meta();
                        self.stale_carried_meta(lo, hi)?;
                        self.stale_held_meta(t.base)?;
                    }
                    Ok(())
                })
            }).map_err(PartialClearError::Recording)?;
        }
        // The tiles whose samples are gathered from sample 0 (`samplemap.rs`), recorded with the clears, before the pass that draws into the target.
        let samples = match m.kind {
            MetaKind::Cmask { samples, .. } => samples,
            _ => 1,
        };
        let gathers: Vec<SampleGather> = plan.iter().filter(|p| !p.gather.is_empty())
            .map(|p| SampleGather { fill: p.fill, plane: "cmask", map: metaclear::SampleMap::zero(samples), step: 1, rects: p.gather.clone() }).collect();
        // The ledger and the frame's text: each rectangle is written, each piece named.
        for piece in plan {
            let f = piece.fill;
            let Some(clear) = piece.clear else {
                if piece.gather.is_empty() {
                    self.fill_line(format!("meta fill #{} {:#x}+{:#x} word {:#010x}: target {:#x} {:?} unchanged (colours expanded)", f.index, f.lo, f.hi - f.lo, f.word, t.base, t.format));
                }
                continue;
            };
            if D::WHAT_IF && let Some(mut log) = io.rec.writer_log().and_then(|w| w.recorded(None)) {
                let origin = writer_spans::buffer_origin(&mut log, f.lo, f.hi);
                if let Some(e) = self.active.surfaces.get(&t.base) {
                    for r in &clear.rects {
                        let mut write = writer_spans::ImageWrite::new(vk::ImageAspectFlags::COLOR, 0, (r.layer, 1), issue::allwhy::writer_log::Strength::Definite);
                        write.area = Some((r.x, r.y, r.x + r.w, r.y + r.h));
                        writer_spans::resident(&mut log, e, write, origin);
                    }
                }
            }
            for r in &clear.rects {
                ImageStore::mark_written_cover(self, t.base, 0, 0, (r.layer, 1), Must::Rect { rect: (r.x, r.y, r.x + r.w, r.y + r.h), extent: (width, height) });
            }
            if clear.register {
                let comp_swap = match m.kind { MetaKind::Cmask { comp_swap, .. } | MetaKind::Dcc { comp_swap, .. } => comp_swap, MetaKind::Htile { .. } => 0 };
                self.active.register_clear_words.insert(t.base, create::RegisterClear { words: [ctx_reg(regs, word0), ctx_reg(regs, word0 + 4)], format: t.format, comp_swap });
            }
            let bits = unsafe { clear.value.uint32 };
            self.fill_line(format!("meta fill #{} {:#x}+{:#x} word {:#010x}: target {:#x} {:?} cleared to {bits:08x?} in {} rectangles of the blocks it holds",
                f.index, f.lo, f.hi - f.lo, f.word, t.base, t.format, clear.rects.len()));
        }
        self.record_sample_gathers(io, slot, t, gathers);
        Ok(())
    }
}

enum OffGraphicsClear<'a> {
    Storage(MsaaClear<'a>),
    Copy(ClearCopies),
}

#[derive(Clone, Copy)]
struct MsaaClearPipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

struct MsaaClear<'a> {
    pipe: MsaaClearPipe,
    view: vk::ImageView,
    samples: u32,
    pieces: Vec<([u32; 4], &'a [metaclear::AreaRect])>,
}

const MSAA_CLEAR_LOCAL: u32 = 8;

fn msaa_clear_offered(
    multisample_storage: bool,
    image_storage: bool,
    target: vk::FormatFeatureFlags,
    raw_view: vk::FormatFeatureFlags,
) -> Result<(), &'static str> {
    use vk::FormatFeatureFlags as F;
    if !multisample_storage || !image_storage || !target.contains(F::STORAGE_IMAGE) {
        return Err(target_spec::COLOR_CLEAR_MSAA_STORAGE_UNOFFERED);
    }
    if !raw_view.contains(F::STORAGE_IMAGE) {
        return Err(target_spec::COLOR_CLEAR_MSAA_VIEW_UNOFFERED);
    }
    Ok(())
}

/// The storage view names the exact UINT texel layout used by OpImageWrite.
fn msaa_clear_format(format: vk::Format) -> Result<(usize, rspirv::spirv::ImageFormat, usize), &'static str> {
    use rspirv::spirv::ImageFormat as I;
    use vk::Format as F;
    match format {
        F::R8_UINT => Ok((0, I::R8ui, 1)),
        F::R16_UINT => Ok((1, I::R16ui, 2)),
        F::R32_UINT => Ok((2, I::R32ui, 4)),
        F::R32G32_UINT => Ok((3, I::Rg32ui, 8)),
        F::R32G32B32A32_UINT => Ok((4, I::Rgba32ui, 16)),
        _ => Err(target_spec::COLOR_CLEAR_MSAA_VIEW_UNOFFERED),
    }
}

/// Split the packed texel into the components of the size-compatible UINT view.
fn msaa_clear_words(format: vk::Format, texel: &[u8]) -> Result<[u32; 4], &'static str> {
    let (_, _, texel_bytes) = msaa_clear_format(format)?;
    if texel.len() != texel_bytes {
        return Err(COLOR_CLEAR_UNPACKED);
    }
    let mut out = [0; 4];
    for (word, src) in out.iter_mut().zip(texel.chunks_exact(texel_bytes.min(4))) {
        let mut bytes = [0; 4];
        bytes[..src.len()].copy_from_slice(src);
        *word = u32::from_le_bytes(bytes);
    }
    Ok(out)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    fn prepare_msaa_clears<'a>(&mut self, base: u64, plan: &'a [PartialPiece]) -> Result<MsaaClear<'a>, &'static str> {
        let c = self.device();
        let e = &self.active.surfaces[&base];
        let samples = e.samples;
        let format = e.format;
        let key = msaaimg::storage_key(format, e.layers).map_err(|_| target_spec::COLOR_CLEAR_MSAA_VIEW_UNOFFERED)?;
        let raw = vk::Format::from_raw(key.format);
        msaa_clear_offered(c.storage_image_multisample, e.msaa_storage, vkformat::format_features(format), vkformat::format_features(raw))?;
        let pieces = plan.iter().filter_map(|piece| piece.clear.as_ref()).map(|clear| {
            let texel = pack_clear(format, &clear.value)?;
            Ok((msaa_clear_words(raw, &texel)?, clear.rects.as_slice()))
        }).collect::<Result<Vec<_>, _>>()?;
        Ok(MsaaClear { pipe: msaa_clear_pipe(c, raw)?, view: self.msaa_storage_view(base)?, samples, pieces })
    }
}

impl MsaaClear<'_> {
    fn record(self, io: &mut Io<'_>, image: vk::Image, aspect: vk::ImageAspectFlags) -> Result<(), &'static str> {
        let c = ctx();
        let bp = vk::PipelineBindPoint::COMPUTE;
        let info = [vk::DescriptorImageInfo::default().image_view(self.view).image_layout(vk::ImageLayout::GENERAL)];
        let writes = [vk::WriteDescriptorSet::default().dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&info)];
        // Separate metadata pieces can touch the same pixels. Order the pieces as
        // the recorder orders any other writes of this image.
        for (color, rects) in self.pieces {
            io.rec.image_use(image, aspect, Use::Write);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(COLOR_CLEAR_CHANGED)) {
                return Err(why);
            }
            unsafe {
                c.device.cmd_bind_pipeline(cmd, bp, self.pipe.pipeline);
                c.push_descriptors(cmd, bp, self.pipe.layout, 0, &writes);
                for r in rects {
                    let push = [r.x, r.y, r.w, r.h, r.layer, color[0], color[1], color[2], color[3]];
                    let bytes = push.map(u32::to_le_bytes);
                    c.device.cmd_push_constants(cmd, self.pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes.as_flattened());
                    c.device.cmd_dispatch(cmd, r.w.div_ceil(MSAA_CLEAR_LOCAL), r.h.div_ceil(MSAA_CLEAR_LOCAL), self.samples);
                }
            }
        }
        Ok(())
    }
}

fn msaa_clear_pipe(c: &crate::gpu::vk::Ctx, format: vk::Format) -> Result<MsaaClearPipe, &'static str> {
    use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
    use std::sync::OnceLock;
    static PIPES: [OnceLock<Result<MsaaClearPipe, &'static str>>; 5] = [const { OnceLock::new() }; 5];
    let (slot, format, _) = msaa_clear_format(format)?;
    *PIPES[slot].get_or_init(|| {
        let code = msaa_clear_module(format).map_err(|_| target_spec::COLOR_CLEAR_MSAA_PIPELINE)?;
        let bindings = [vk::DescriptorSetLayoutBinding::default().binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 36 }];
        let d = &c.device;
        let unavailable = |_| target_spec::COLOR_CLEAR_MSAA_PIPELINE;
        unsafe {
            let set = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&bindings), None).map_err(unavailable)?;
            let layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set]).push_constant_ranges(&ranges), None);
            d.destroy_descriptor_set_layout(set, None);
            let layout = layout.map_err(unavailable)?;
            let pipeline = (|| {
                let shader = d.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec)
                    .map_err(|_| target_spec::COLOR_CLEAR_MSAA_PIPELINE)?;
                let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
                let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
                let pipeline = d.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Exec);
                d.destroy_shader_module(shader, None);
                pipeline.map(|pipelines| pipelines[0]).map_err(|(partial, _)| {
                    for p in partial {
                        if p != vk::Pipeline::null() { d.destroy_pipeline(p, None); }
                    }
                    target_spec::COLOR_CLEAR_MSAA_PIPELINE
                })
            })();
            match pipeline {
                Ok(pipeline) => Ok(MsaaClearPipe { layout, pipeline }),
                Err(why) => {
                    d.destroy_pipeline_layout(layout, None);
                    Err(why)
                }
            }
        }
    })
}

/// One invocation writes one sample. X and Y are relative to the rectangle,
/// Z is the sample index. Rounded-up workgroups leave adjacent pixels alone.
fn msaa_clear_module(format: rspirv::spirv::ImageFormat) -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::{binary::Assemble, dr::{Builder, Operand}, spirv::*};
    let mut b = Builder::new();
    b.set_version(1, 3);
    for capability in [Capability::Shader, Capability::ImageMSArray, Capability::StorageImageMultisample] {
        b.capability(capability);
    }
    if matches!(format, ImageFormat::R8ui | ImageFormat::R16ui | ImageFormat::Rg32ui) {
        b.capability(Capability::StorageImageExtendedFormats);
    }
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let u = b.type_int(32, 0);
    let v3 = b.type_vector(u, 3);
    let v4 = b.type_vector(u, 4);
    let boolean = b.type_bool();
    let void = b.type_void();
    let img = b.type_image(u, Dim::Dim2D, 0, 1, 1, 2, format, None);
    let img_ptr = b.type_pointer(None, StorageClass::UniformConstant, img);
    let image = b.variable(img_ptr, None, StorageClass::UniformConstant, None);
    b.decorate(image, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
    b.decorate(image, Decoration::Binding, [Operand::LiteralBit32(0)]);
    b.decorate(image, Decoration::NonReadable, []);
    let input_ptr = b.type_pointer(None, StorageClass::Input, v3);
    let invocation = b.variable(input_ptr, None, StorageClass::Input, None);
    b.decorate(invocation, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pc = b.type_struct([u; 9]);
    b.decorate(pc, Decoration::Block, []);
    let pc_ptr = b.type_pointer(None, StorageClass::PushConstant, pc);
    let uint_ptr = b.type_pointer(None, StorageClass::PushConstant, u);
    let args = b.variable(pc_ptr, None, StorageClass::PushConstant, None);
    let indices = std::array::from_fn::<_, 9, _>(|i| {
        b.member_decorate(pc, i as u32, Decoration::Offset, [Operand::LiteralBit32(4 * i as u32)]);
        b.constant_bit32(u, i as u32)
    });
    let fn_type = b.type_function(void, []);
    let main = b.begin_function(void, None, FunctionControl::NONE, fn_type)?;
    b.begin_block(None)?;
    let mut words = [0; 9];
    for (word, idx) in words.iter_mut().zip(indices) {
        let ptr = b.access_chain(uint_ptr, None, args, [idx])?;
        *word = b.load(u, None, ptr, None, [])?;
    }
    let [x, y, width, height, layer, red, green, blue, alpha] = words;
    let gid = b.load(v3, None, invocation, None, [])?;
    let dx = b.composite_extract(u, None, gid, [0])?;
    let dy = b.composite_extract(u, None, gid, [1])?;
    let sample = b.composite_extract(u, None, gid, [2])?;
    let in_x = b.u_less_than(boolean, None, dx, width)?;
    let in_y = b.u_less_than(boolean, None, dy, height)?;
    let inside = b.logical_and(boolean, None, in_x, in_y)?;
    let (store, end) = (b.id(), b.id());
    b.selection_merge(end, SelectionControl::NONE)?;
    b.branch_conditional(inside, store, end, [])?;
    b.begin_block(Some(store))?;
    let x = b.i_add(u, None, x, dx)?;
    let y = b.i_add(u, None, y, dy)?;
    let coord = b.composite_construct(v3, None, [x, y, layer])?;
    let value = b.composite_construct(v4, None, [red, green, blue, alpha])?;
    let image_value = b.load(img, None, image, None, [])?;
    b.image_write(image_value, coord, value, Some(ImageOperands::SAMPLE), [Operand::IdRef(sample)])?;
    b.branch(end)?;
    b.begin_block(Some(end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, main, "main", [invocation]);
    b.execution_mode(main, ExecutionMode::LocalSize, [MSAA_CLEAR_LOCAL, MSAA_CLEAR_LOCAL, 1]);
    Ok(b.module().assemble())
}

/// The most bytes of one staging buffer of the clear copies: a rectangle larger than this is copied in bands of rows (`copy_bands`), every band reading the same colour pattern.
const CLEAR_STAGE_CAP: u64 = 1 << 20;

/// The bands a `w` by `h` rectangle of `texel`-byte texels is copied in so the pattern buffer stays within `cap` bytes: (first row, rows) for each, one row at least. Pure.
pub(in crate::gpu::native_frame::images) fn copy_bands(w: u32, h: u32, texel: u32, cap: u64) -> Vec<(u32, u32)> {
    if w == 0 || h == 0 || texel == 0 {
        return Vec::new();
    }
    let row = u64::from(w) * u64::from(texel);
    let rows = (cap / row).clamp(1, u64::from(h)) as u32;
    (0..h).step_by(rows as usize).map(|y| (y, rows.min(h - y))).collect()
}

/// The staged copies of a partial fill's clear: for each clearing piece one host buffer of its packed colour and the copy regions that write each rectangle from it.
pub(in crate::gpu::native_frame::images) type ClearCopies = Vec<(vk::Buffer, Vec<vk::BufferImageCopy>)>;

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Unit N20-DC3 (the COLOR_CLEAR_QUEUE route): packs each clearing piece's colour as the texels of `format` (`pack_clear`: the bytes a clear of that value leaves, Vulkan
    /// Fundamental Types, numeric conversions) into a host buffer filled with it, and builds the regions that copy it into each rectangle (one region for each band of rows,
    /// `copy_bands`). A format `pack_clear` has no layout for is refused by name; nothing is recorded here. Cost: one host buffer (at most 1 MiB, held until the frame's submit
    /// completes) for each clearing piece, one region for each rectangle band.
    fn stage_clear_copies(&mut self, format: vk::Format, plan: &[PartialPiece]) -> Result<ClearCopies, &'static str> {
        let c = self.device();
        let mut jobs: ClearCopies = Vec::new();
        for piece in plan {
            let Some(clear) = &piece.clear else { continue };
            let texel = pack_clear(format, &clear.value)?;
            let t = texel.len() as u64;
            let mut size = 0u64;
            let mut regions = Vec::new();
            for r in &clear.rects {
                for (y, rows) in copy_bands(r.w, r.h, texel.len() as u32, CLEAR_STAGE_CAP) {
                    size = size.max(u64::from(r.w) * u64::from(rows) * t);
                    regions.push(vk::BufferImageCopy::default().buffer_offset(0).buffer_row_length(0).buffer_image_height(0)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: r.layer, layer_count: 1 })
                        .image_offset(vk::Offset3D { x: r.x as i32, y: (r.y + y) as i32, z: 0 })
                        .image_extent(vk::Extent3D { width: r.w, height: rows, depth: 1 }));
                }
            }
            if size == 0 {
                continue;
            }
            let (buffer, memory, ptr) = c.host_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
                crate::warn!("native images: colour clear staging {size} bytes: {e}");
                name::IMAGE_UPLOAD
            })?;
            // SAFETY: the buffer is `size` bytes of mapped host memory just made, written once here before any copy reads it.
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, size as usize) };
            for chunk in bytes.chunks_exact_mut(texel.len()) {
                chunk.copy_from_slice(&texel);
            }
            self.hold(memstat::Kind::Upload, buffer, memory, size);
            jobs.push((buffer, regions));
        }
        Ok(jobs)
    }
}

/// Records the staged clear copies into the colour image: one `TransferDst` use of the image, then each piece's regions from its buffer (Vulkan, `vkCmdCopyBufferToImage`: a
/// graphics, compute or transfer queue; the rest of the image is untouched). The recorder's failure or a null command is `COLOR_CLEAR_CHANGED`.
pub(in crate::gpu::native_frame::images) fn record_clear_copies(io: &mut Io<'_>, image: vk::Image, aspect: vk::ImageAspectFlags, jobs: ClearCopies) -> Result<(), &'static str> {
    if jobs.is_empty() {
        return Ok(());
    }
    io.rec.image_use(image, aspect, Use::TransferDst);
    let cmd = io.rec.cmd();
    if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(COLOR_CLEAR_CHANGED)) {
        return Err(why);
    }
    let d = &ctx().device;
    for (buffer, regions) in &jobs {
        unsafe { d.cmd_copy_buffer_to_image(cmd, *buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, regions) };
    }
    Ok(())
}

/// How a channel of a clear colour is stored: its place in the clear value (R 0, G 1, B 2, A 3) and its width in bits.
type Field = (usize, u32);

/// The fields of a packed format, lowest bits first (Vulkan Formats: a packed format lists its components from the most significant bit down), or None for a format
/// stored as one field after another in memory order (`array_fields`).
fn packed_fields(format: vk::Format) -> Option<Vec<Field>> {
    use vk::Format as F;
    const R: usize = 0;
    const G: usize = 1;
    const B: usize = 2;
    const A: usize = 3;
    Some(match format {
        F::A2B10G10R10_UNORM_PACK32 | F::A2B10G10R10_SNORM_PACK32 | F::A2B10G10R10_UINT_PACK32 | F::A2B10G10R10_SINT_PACK32 => vec![(R, 10), (G, 10), (B, 10), (A, 2)],
        F::A2R10G10B10_UNORM_PACK32 | F::A2R10G10B10_SNORM_PACK32 | F::A2R10G10B10_UINT_PACK32 | F::A2R10G10B10_SINT_PACK32 => vec![(B, 10), (G, 10), (R, 10), (A, 2)],
        F::B10G11R11_UFLOAT_PACK32 => vec![(R, 11), (G, 11), (B, 10)],
        F::R5G6B5_UNORM_PACK16 => vec![(B, 5), (G, 6), (R, 5)],
        F::B5G6R5_UNORM_PACK16 => vec![(R, 5), (G, 6), (B, 5)],
        F::R5G5B5A1_UNORM_PACK16 => vec![(A, 1), (B, 5), (G, 5), (R, 5)],
        F::B5G5R5A1_UNORM_PACK16 => vec![(A, 1), (R, 5), (G, 5), (B, 5)],
        F::A1R5G5B5_UNORM_PACK16 => vec![(B, 5), (G, 5), (R, 5), (A, 1)],
        F::A1B5G5R5_UNORM_PACK16_KHR => vec![(R, 5), (G, 5), (B, 5), (A, 1)],
        F::A4B4G4R4_UNORM_PACK16 => vec![(R, 4), (G, 4), (B, 4), (A, 4)],
        F::A4R4G4B4_UNORM_PACK16 => vec![(B, 4), (G, 4), (R, 4), (A, 4)],
        F::R4G4B4A4_UNORM_PACK16 => vec![(A, 4), (B, 4), (G, 4), (R, 4)],
        F::B4G4R4A4_UNORM_PACK16 => vec![(A, 4), (R, 4), (G, 4), (B, 4)],
        F::R4G4_UNORM_PACK8 => vec![(G, 4), (R, 4)],
        _ => return None,
    })
}

/// The fields of a format stored channel after channel in memory order: `channels` fields of the texel's size divided by the channel count (8, 16 or 32 bits), R G B A, or
/// B G R A for the BGRA formats. None for a format that is no such array (compressed, a depth or planar format, or a packed one).
fn array_fields(format: vk::Format, channels: usize, bytes: u32) -> Option<Vec<Field>> {
    use vk::Format as F;
    if channels == 0 || channels > 4 || bytes == 0 || (bytes * 8) % channels as u32 != 0 {
        return None;
    }
    let bits = bytes * 8 / channels as u32;
    if !matches!(bits, 8 | 16 | 32) {
        return None;
    }
    let order: [usize; 4] = if matches!(format, F::B8G8R8A8_UNORM | F::B8G8R8A8_SNORM | F::B8G8R8A8_USCALED | F::B8G8R8A8_SSCALED | F::B8G8R8A8_UINT | F::B8G8R8A8_SINT | F::B8G8R8A8_SRGB) {
        [2, 1, 0, 3]
    } else {
        [0, 1, 2, 3]
    };
    Some(order[..channels].iter().map(|&c| (c, bits)).collect())
}

/// `v` as a float of a 5-bit exponent and `mant` mantissa bits (bias 15): a 16-bit half (`signed`, 10 bits) or the unsigned 11 and 10 bit floats of B10G11R11 (6 and 5 bits;
/// Vulkan Fundamental Types, "Unsigned 11-Bit Floating-Point Numbers"/"10-Bit"). Rounds to nearest even; a half overflows to infinity, the unsigned forms saturate at their
/// largest finite value; a negative value of an unsigned form is 0; a NaN is a quiet NaN. Pure.
fn small_float(v: f32, mant: u32, signed: bool) -> u32 {
    let sign = u32::from(signed && v.is_sign_negative());
    let sign_bit = sign << (mant + 5);
    if v.is_nan() {
        return sign_bit | (0x1F << mant) | (1 << (mant - 1));
    }
    if !signed && v.is_sign_negative() {
        return 0;
    }
    let a = v.abs();
    let max_finite = (0x1E << mant) | ((1 << mant) - 1);
    if a.is_infinite() {
        return if signed { sign_bit | (0x1F << mant) } else { max_finite };
    }
    // Below the smallest normal (2^-14): the subnormals, a multiple of 2^-(14 + mant).
    if a < 6.103_515_6e-5 {
        let m = (a * (1u64 << (14 + mant)) as f32).round_ties_even() as u32;
        return sign_bit | m;
    }
    let bits = a.to_bits();
    let mut e = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x7F_FFFF;
    let shift = 23 - mant;
    let mut m = frac >> shift;
    let rem = frac & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    if rem > half || (rem == half && m & 1 == 1) {
        m += 1;
    }
    if m == 1 << mant {
        m = 0;
        e += 1;
    }
    let exp = e + 15;
    if exp >= 31 {
        return if signed { sign_bit | (0x1F << mant) } else { max_finite };
    }
    sign_bit | ((exp as u32) << mant) | m
}

/// The sRGB encoding of a linear value (Vulkan Fundamental Types, "sRGB Transfer Functions"): the piecewise transfer function, on [0, 1].
fn srgb_encode(c: f32) -> f32 {
    let c = if c.is_nan() { 0.0 } else { c.clamp(0.0, 1.0) };
    if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// One field of a texel: the clear colour's component `c` stored in `bits` bits as the number kind `kind` of the format says (Vulkan Fundamental Types: unorm and snorm
/// round to nearest, an integer clamps into the field, a float is the format's float; `srgb`: the encoded colour channels, alpha stays linear unorm).
fn encode_field(kind: rdna::format::Num, srgb: bool, value: &vk::ClearColorValue, c: usize, bits: u32) -> Result<u64, &'static str> {
    use rdna::format::Num;
    let mask = if bits >= 32 { u64::from(u32::MAX) } else { (1u64 << bits) - 1 };
    // SAFETY: a `ClearColorValue` is four 32-bit values; each member reads the same bytes as that number kind.
    let (f, u, i) = unsafe { (value.float32[c], value.uint32[c], value.int32[c]) };
    Ok(match kind {
        Num::Unorm => (f64::from(if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) }) * mask as f64).round() as u64 & mask,
        Num::Srgb => {
            let v = if c == 3 { f } else { srgb_encode(f) };
            (f64::from(if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }) * mask as f64).round() as u64 & mask
        }
        Num::Snorm => {
            let top = ((1u64 << (bits - 1)) - 1) as f64;
            ((f64::from(if f.is_nan() { 0.0 } else { f.clamp(-1.0, 1.0) }) * top).round() as i64 as u64) & mask
        }
        Num::Uint => u64::from(u).min(mask),
        Num::Sint => {
            let (lo, hi) = (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1);
            (i64::from(i).clamp(lo, hi) as u64) & mask
        }
        Num::Float => match bits {
            32 => u64::from(f.to_bits()),
            16 => u64::from(small_float(f, 10, true)),
            11 => u64::from(small_float(f, 6, false)),
            10 => u64::from(small_float(f, 5, false)),
            _ => return Err(COLOR_CLEAR_UNPACKED),
        },
        Num::Uscaled | Num::Sscaled => return Err(COLOR_CLEAR_UNPACKED),
    } & mask)
}

/// E5B9G9R9 has three unsigned 9-bit mantissas and one shared 5-bit
/// exponent. Each component is mantissa * 2^(exponent - 24). Round the
/// largest mantissa first, since its carry increases the exponent for all three.
fn pack_shared_exponent(rgb: [f32; 3]) -> u32 {
    let rgb = rgb.map(|v| if v.is_nan() { 0.0 } else { f64::from(v.clamp(0.0, 65408.0)) });
    let largest = rgb[0].max(rgb[1]).max(rgb[2]);
    // Read the binary exponent directly. The encoded exponent starts at zero
    // even for zero and for components beyond the small end of this format.
    let binary_exponent = ((largest.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let mut exponent = (binary_exponent + 16).clamp(0, 31);
    let mut scale = f64::from(1u32 << (24 - exponent).max(0)) / f64::from(1u32 << (exponent - 24).max(0));
    if (largest * scale).round() == 512.0 {
        exponent += 1;
        scale *= 0.5;
    }
    let [r, g, b] = rgb.map(|v| (v * scale).round() as u32);
    ((exponent as u32) << 27) | (b << 18) | (g << 9) | r
}

/// The bytes of one texel of `format` that a clear to `value` leaves (the texel pattern the clear copies repeat). Every colour format of the engine's colour-target table
/// has a layout here (the array formats of 8, 16 and 32 bit channels, the BGRA formats, A2B10G10R10 and A2R10G10B10, B10G11R11, the 16 and 8 bit packed formats); a
/// format with none (a compressed or scaled format, a depth format) is `COLOR_CLEAR_UNPACKED`. Pure.
pub(in crate::gpu::native_frame::images) fn pack_clear(format: vk::Format, value: &vk::ClearColorValue) -> Result<Vec<u8>, &'static str> {
    if format == vk::Format::E5B9G9R9_UFLOAT_PACK32 {
        let [r, g, b, _] = unsafe { value.float32 };
        return Ok(pack_shared_exponent([r, g, b]).to_le_bytes().to_vec());
    }
    let color = format_table::color(format).filter(|c| !c.compressed()).ok_or(COLOR_CLEAR_UNPACKED)?;
    let srgb = color.kind == rdna::format::Num::Srgb;
    let bytes = color.block.bytes as usize;
    if let Some(fields) = packed_fields(format) {
        let mut word = 0u64;
        let mut at = 0;
        for (c, bits) in fields {
            word |= encode_field(color.kind, srgb, value, c, bits)? << at;
            at += bits;
        }
        return Ok(word.to_le_bytes()[..bytes].to_vec());
    }
    let fields = array_fields(format, usize::from(color.channels), color.block.bytes).ok_or(COLOR_CLEAR_UNPACKED)?;
    let mut out = Vec::with_capacity(bytes);
    for (c, bits) in fields {
        let v = encode_field(color.kind, srgb, value, c, bits)?;
        out.extend_from_slice(&v.to_le_bytes()[..(bits / 8) as usize]);
    }
    Ok(out)
}

/// The format has no packed-texel layout in `pack_clear`: the copy route cannot write its clear colour (the graphics route clears it by the device's own conversion).
pub(in crate::gpu::native_frame::images) const COLOR_CLEAR_UNPACKED: &str = "color_clear_format_unpacked";

/// The partial fill's clears of `plan`, recorded inside the caller's `graphics_scoped` scope: `graphics_work` opens the side batch of a live compute queue
/// before the image is used (nothing of the fill was recorded before it). A graphics queue and a replay recorder: the same calls, in the same order.
/// Cost: one rendering instance and one `vkCmdClearAttachments` per layer run of each clearing piece; on a live compute queue one batch split for the fill.
pub(in crate::gpu::native_frame::images) fn record_partial_clears(rec: &mut dyn Recorder, image: vk::Image, aspect: vk::ImageAspectFlags, (width, height): (u32, u32), plan: &[PartialPiece], views: &[(u32, vk::ImageView)],
    still_current: impl FnOnce() -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    if !rec.graphics_work() {
        return Err(rec.failed().unwrap_or(COLOR_CLEAR_QUEUE));
    }
    rec.image_use(image, aspect, Use::Color);
    let cmd = rec.graphics_utility_cmd();
    if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(COLOR_CLEAR_CHANGED)) {
        return Err(why);
    }
    still_current()?;
    let d = &ctx().device;
    for piece in plan {
        let Some(clear) = &piece.clear else { continue };
        let mut at = 0;
        while at < clear.rects.len() {
            let layer = clear.rects[at].layer;
            let end = clear.rects[at..].iter().position(|r| r.layer != layer).map_or(clear.rects.len(), |n| at + n);
            let view = views.iter().find(|(l, _)| *l == layer).map(|(_, v)| *v).expect("a view was made for each layer");
            let attachment = [vk::RenderingAttachmentInfo::default().image_view(view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
            let info = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width, height } })
                .layer_count(1).color_attachments(&attachment);
            let clear_attachment = [vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::COLOR, color_attachment: 0, clear_value: vk::ClearValue { color: clear.value } }];
            let rects: Vec<vk::ClearRect> = clear.rects[at..end].iter().map(|r| vk::ClearRect {
                rect: vk::Rect2D { offset: vk::Offset2D { x: r.x as i32, y: r.y as i32 }, extent: vk::Extent2D { width: r.w, height: r.h } },
                base_array_layer: 0, layer_count: 1 }).collect();
            // Vulkan Clear Commands: vkCmdClearAttachments clears all samples in the named rectangle; LOAD and STORE keep the rest of the image.
            unsafe {
                d.cmd_begin_rendering(cmd, &info);
                d.cmd_clear_attachments(cmd, &clear_attachment, &rects);
                d.cmd_end_rendering(cmd);
            }
            at = end;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclear::{AreaRect, MetaFill, name};

    const BASE: u64 = 0x10_0000_0000;

    fn target(width: u32, height: u32, layers: u32, samples: u32, sw_mode: u32) -> TargetSpec {
        TargetSpec { base: 0x2000, format: vk::Format::R8G8B8A8_UNORM, width, height, layers, slice: 0, slice_count: 1, sw_mode, compressed: true,
            stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples, mip: 0, levels: 1, form: super::target_spec::ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact }
    }

    fn cmask(size: u64, samples: u32) -> MetaBind {
        MetaBind { base: BASE, size: Ok(size), pipe_aligned: true, kind: MetaKind::Cmask { comp_swap: 0, words: [0x0403_0201, 0], samples } }
    }

    fn fill(lo: u64, hi: u64, word: u32) -> MetaFill {
        MetaFill { lo: BASE + lo, hi: BASE + hi, word, index: 0 }
    }

    /// The pixels in rectangles.
    fn pixels(rects: &[AreaRect]) -> u64 {
        rects.iter().map(|r| u64::from(r.w) * u64::from(r.h)).sum()
    }

    /// covcb2m3 (covcb2m4: inside a block, mixed nibbles): a partial CMASK fill, piece by piece: the clear registers' state clears the pixels of the blocks it holds
    /// (the colour is the registers'), the colours-expanded states change nothing, and every piece that has no answer (a code no source names, no proven clear
    /// words, a run that is no whole dwords or leaves the plane) refuses the whole fill with its own name. A piece that starts or ends inside a block clears exactly
    /// the tiles its bytes hold.
    #[test]
    fn covcb2m3_partial_cmask_fill_pieces() {
        let t = target(3840, 2160, 2, 4, 24);
        let g = metaclear::cmask_geometry(t.width, t.height, 24, true, 1, false).unwrap();
        let m = cmask(g.slice_bytes() * 2, 4);
        let words = Some([0x0403_0201, 0]);
        // Blocks 2..4 of slice 0 clear (the clear registers' word 0); blocks 6..8 are expanded; block 22 of the whole plane (slice 1, block 2) clears.
        let plan = plan_partial(&[fill(0x2000, 0x4000, 0), fill(0x6000, 0x8000, 0xEEEE_EEEE), fill(22 * 0x1000, 23 * 0x1000, 0)], &m, &g, &t, words).unwrap();
        assert_eq!(plan.len(), 3);
        assert_eq!(plan[0].rects(), Some(&[AreaRect { layer: 0, x: 2048, y: 0, w: 1792, h: 512 }][..]));
        assert_eq!(plan[1].rects(), None);
        assert_eq!(plan[2].rects(), Some(&[AreaRect { layer: 1, x: 2048, y: 0, w: 1024, h: 512 }][..]));
        let clear = plan[0].clear.as_ref().unwrap();
        assert!(clear.register);
        assert_eq!(unsafe { clear.value.float32 }, [1u32, 2, 3, 4].map(|v| v as f32 / 255.0), "the registers' bytes, as 8 bit unorm");
        let refused = |pieces: &[MetaFill], words| plan_partial(pieces, &m, &g, &t, words).err();
        // Every nibble other than the clear, the expanded codes and FMASK-zero is named; so is a word whose nibbles differ.
        assert!(plan_partial(&[fill(0, 0x1000, 0xCCCC_CCCC)], &m, &g, &t, words).unwrap()[0].clear.is_none(), "FMASK cleared to 0: a gather, no clear");
        assert_eq!(refused(&[fill(0, 0x1000, 0xDDDD_DDDD)], words), Some(name::CMASK_CODE_UNNAMED));
        assert_eq!(refused(&[fill(0, 0x1000, 0x4444_4444)], words), Some(name::CMASK_CODE_UNNAMED));
        // Tiles in different states are placed one by one: this word has the nibble 1 on some tiles, which no source names.
        assert_eq!(refused(&[fill(0, 0x1000, 0x0000_0001)], words), Some(name::CMASK_CODE_UNNAMED));
        // A piece that starts or ends inside a block clears the tiles of its bytes (half a block's bytes: half its 8192 tiles, a half of its pixels; one and a half blocks).
        let half = plan_partial(&[fill(0x800, 0x1000, 0)], &m, &g, &t, words).unwrap();
        assert_eq!(pixels(half[0].clear.as_ref().unwrap().rects.as_slice()), 1024 * 512 / 2);
        let one_and_half = plan_partial(&[fill(0, 0x1800, 0)], &m, &g, &t, words).unwrap();
        assert_eq!(pixels(one_and_half[0].clear.as_ref().unwrap().rects.as_slice()), 1024 * 512 * 3 / 2);
        // A run that is no whole dwords or runs past the plane stays named.
        assert_eq!(refused(&[fill(0x28000, 0x29000, 0)], words), Some(name::FILL_PARTIAL));
        assert_eq!(refused(&[fill(0x1, 0x1000, 0)], words), Some(name::FILL_PARTIAL));
        assert_eq!(refused(&[fill(0, 0x1002, 0)], words), Some(name::FILL_PARTIAL));
        // One good piece does not carry a bad one: nothing is recorded.
        assert_eq!(refused(&[fill(0, 0x1000, 0), fill(0x2000, 0x3000, 0xDDDD_DDDD)], words), Some(name::CMASK_CODE_UNNAMED));
        // The clear registers are not proven: the register clear has no value.
        assert_eq!(refused(&[fill(0, 0x1000, 0)], None), Some(name::CLEAR_WORD_UNPROVEN));
        // Colours expanded needs no words at all.
        assert!(plan_partial(&[fill(0, 0x1000, 0xEEEE_EEEE)], &m, &g, &t, None).is_ok());
    }

    /// covcb2m4 (CMASK-mixed-nibbles): a word whose nibbles differ puts the tiles of one block in different states, each on the tile addrlib's CMASK table gives
    /// its nibble: the nibbles in the clear state clear their tiles, the nibbles that read sample 0 are gathered, the colours-expanded nibbles change nothing, and
    /// the pieces tile the block's pixels exactly once. Every value of the first nibble of a dword.
    #[test]
    fn covcb2m4_a_mixed_cmask_word_clears_gathers_and_leaves_tiles() {
        let t = target(3840, 2160, 1, 4, 24);
        let g = metaclear::cmask_geometry(t.width, t.height, 24, true, 1, false).unwrap();
        let m = cmask(g.slice_bytes(), 4);
        let words = Some([0x0403_0201, 0]);
        let block = u64::from(g.block_w) * u64::from(g.block_h);
        // Nibbles 0, 2, 4, 6 clear (0x0) and 1, 3, 5, 7 read sample 0 (0xC): a half each.
        let plan = plan_partial(&[fill(0x2000, 0x3000, 0xC0C0_C0C0)], &m, &g, &t, words).unwrap();
        let (clear, gather) = (plan[0].clear.as_ref().unwrap(), &plan[0].gather);
        assert_eq!((pixels(&clear.rects), pixels(gather)), (block / 2, block / 2));
        assert!(clear.register);
        // The two sets are disjoint and are the block's rows together.
        let mut tiles = std::collections::BTreeSet::new();
        for r in clear.rects.iter().chain(gather.iter()) {
            for y in (r.y..r.y + r.h).step_by(8) {
                for x in (r.x..r.x + r.w).step_by(8) {
                    assert!(tiles.insert((r.layer, x, y)), "a tile in two sets");
                }
            }
        }
        assert_eq!(tiles.len() as u64, block / 64);
        // Clear and "uncompressed" (0xE for 4 samples): four of the eight nibbles clear, the others change nothing; the gather set is empty.
        let plan = plan_partial(&[fill(0, 0x1000, 0xEEEE_0000)], &m, &g, &t, words).unwrap();
        assert_eq!((pixels(&plan[0].clear.as_ref().unwrap().rects), plan[0].gather.len()), (block / 2, 0));
        // No clear nibble: the piece is no clear at all (the gather is the bind's).
        let plan = plan_partial(&[fill(0, 0x1000, 0xEEEE_CCCC)], &m, &g, &t, None).unwrap();
        assert!(plan[0].clear.is_none() && pixels(&plan[0].gather) == block / 2);
        // A nibble no source names on a tile of the picture is its name; the clear needs the registers' words.
        assert_eq!(plan_partial(&[fill(0, 0x1000, 0xEEEE_0001)], &m, &g, &t, words).err(), Some(name::CMASK_CODE_UNNAMED));
        assert_eq!(plan_partial(&[fill(0, 0x1000, 0xC0C0_C0C0)], &m, &g, &t, None).err(), Some(name::CLEAR_WORD_UNPROVEN));
        // Inside a block too, and the same tiles for the same bytes whichever piece they are in.
        let split = plan_partial(&[fill(0x2000, 0x2800, 0xC0C0_C0C0), fill(0x2800, 0x3000, 0xC0C0_C0C0)], &m, &g, &t, words).unwrap();
        let whole = plan_partial(&[fill(0x2000, 0x3000, 0xC0C0_C0C0)], &m, &g, &t, words).unwrap();
        assert_eq!(pixels(&split[0].gather) + pixels(&split[1].gather), pixels(&whole[0].gather));
        // Beside DCC (`cmask_plan` with the DCC clear beside it): the clear state is illegal; reads sample 0 and expanded change nothing, no gather.
        let beside = |word| metaclear::cmask_plan(&Ok(g), 1, t.width, t.height, 4, 0x2000, 0x3000, word, true, 0);
        assert_eq!(beside(0xC0C0_C0C0).err(), Some(name::CMASK_FMASK_FILL_UNMODELED));
        let plan = beside(0xCECE_CECE).unwrap();
        assert!(plan.clear.is_empty() && plan.gather0.is_empty() && plan.unchanged);
        // One sample: 0 clears, 0xF is expanded, anything else is named.
        let one = metaclear::cmask_plan(&Ok(g), 1, t.width, t.height, 1, 0, 0x1000, 0xFFFF_0000, false, 0).unwrap();
        assert_eq!(pixels(&one.clear), block / 2);
        assert_eq!(metaclear::cmask_plan(&Ok(g), 1, t.width, t.height, 1, 0, 0x1000, 0xFFFF_000C, false, 0).err(), Some(name::CMASK_CODE_UNNAMED));
        // No geometry: a piece that changes no tile still has its answer; one that does has the geometry's name.
        let none: Result<metaclear::MetaGeometry, &'static str> = Err(name::EXTENT_UNPROVEN);
        assert!(metaclear::cmask_plan(&none, 1, t.width, t.height, 4, 0, 0x1000, 0xEEEE_EEEE, false, 0).unwrap().unchanged);
        assert_eq!(metaclear::cmask_plan(&none, 1, t.width, t.height, 4, 0, 0x1000, 0xEEEE_EEE0, false, 0).err(), Some(name::EXTENT_UNPROVEN));
        assert_eq!(metaclear::cmask_plan(&none, 1, t.width, t.height, 4, 0, 0x1000, 0xEEEE_EEE1, false, 0).err(), Some(name::CMASK_CODE_UNNAMED));
    }

    /// covcb2m3: a partial DCC fill clears the pixels of its blocks with the code's value (the code table is the whole fill's: 0xFF uncompressed and a
    /// shared DCC keep their names).
    #[test]
    fn covcb2m3_partial_dcc_fill_pieces() {
        let t = target(1920, 1080, 1, 1, 27);
        let g = metaclear::dcc_geometry(t.width, t.height, 4, 27, true, 1, false).unwrap();
        let dcc = |shared| MetaBind { base: BASE, size: Ok(g.slice_bytes()), pipe_aligned: true, kind: MetaKind::Dcc { comp_swap: 0, words: [0, 0], shared } };
        let m = dcc(false);
        let word = |b: u8| u32::from_ne_bytes([b; 4]);
        let b = g.block_bytes;
        // The first block of the first row, cleared to 0000; the second to 1111.
        let plan = plan_partial(&[fill(0, b, word(0x00)), fill(b, 2 * b, word(0xC0))], &m, &g, &t, None).unwrap();
        let (w, h) = (g.block_w, g.block_h);
        assert_eq!(plan[0].rects(), Some(&[AreaRect { layer: 0, x: 0, y: 0, w, h }][..]));
        assert_eq!(plan[1].rects(), Some(&[AreaRect { layer: 0, x: w, y: 0, w, h }][..]));
        assert!(!plan[0].clear.as_ref().unwrap().register);
        assert_eq!(unsafe { plan[0].clear.as_ref().unwrap().value.float32 }, [0.0; 4]);
        assert_eq!(unsafe { plan[1].clear.as_ref().unwrap().value.float32 }, [1.0; 4]);
        assert_eq!(plan_partial(&[fill(0, b, word(0xFF))], &m, &g, &t, None).err(), Some(name::DCC_UNCOMPRESSED));
        assert_eq!(plan_partial(&[fill(0, b, word(0x10))], &m, &g, &t, None).err(), Some(name::DCC_COMP_TO_SINGLE));
        assert_eq!(plan_partial(&[fill(0, b, word(0x33))], &m, &g, &t, None).err(), Some(name::DCC_CODE_UNKNOWN));
        assert_eq!(plan_partial(&[fill(0, b, 0)], &dcc(true), &g, &t, None).err(), Some(name::DCC_SHARED_UNRESOLVED));
        // covcb2m5: half a block of keys (and an odd byte run) is placed: a key byte of 4 byte pixels is 64 pixels, so the pixels are 64 for each byte.
        let half = plan_partial(&[fill(0, b / 2, 0)], &m, &g, &t, None).unwrap();
        assert_eq!(pixels(&half[0].clear.as_ref().unwrap().rects), u64::from(w) * u64::from(h) / 2);
        let odd = plan_partial(&[fill(3, 8, 0)], &m, &g, &t, None).unwrap();
        assert_eq!(pixels(&odd[0].clear.as_ref().unwrap().rects), 5 * 64);
        // Only a one sample surface has DCC addresses (`HwlSupportComputeDccAddrFromCoord`): a fill inside a block of a multisampled target stays named.
        let t4 = target(1920, 1080, 1, 4, 27);
        assert_eq!(plan_partial(&[fill(0, b / 2, 0)], &m, &g, &t4, None).err(), Some(name::FILL_PARTIAL));
        // Past the plane is named.
        assert_eq!(plan_partial(&[fill(g.slice_bytes() - 2, g.slice_bytes() + 6, 0)], &m, &g, &t, None).err(), Some(name::FILL_PARTIAL));
        // The register clear code with proven words is the registers' colour.
        let plan = plan_partial(&[fill(0, b, word(0x20))], &m, &g, &t, Some([0x0403_0201, 0])).unwrap();
        assert!(plan[0].clear.as_ref().unwrap().register);
    }

    /// covcb2m5: a DCC fill that starts or ends inside a block clears exactly the pixels whose key bytes it holds: the run's pixels and a neighbouring run's are disjoint and together
    /// the block's, a run of whole blocks gives the block rectangles as before (must change nothing), and a plane whose base carries the pipe xor is placed from its block origin.
    #[test]
    fn covcb2m5_partial_dcc_fill_inside_a_block() {
        let t = target(1920, 1080, 1, 1, 27);
        let g = metaclear::dcc_geometry(t.width, t.height, 4, 27, true, 1, false).unwrap();
        let m = MetaBind { base: BASE, size: Ok(g.slice_bytes()), pipe_aligned: true, kind: MetaKind::Dcc { comp_swap: 0, words: [0, 0], shared: false } };
        let b = g.block_bytes;
        let cells = |p: &PartialPiece| -> std::collections::BTreeSet<(u32, u32, u32)> {
            let mut set = std::collections::BTreeSet::new();
            for r in p.clear.as_ref().unwrap().rects.iter() {
                for y in r.y..r.y + r.h {
                    for x in r.x..r.x + r.w {
                        assert!(set.insert((r.layer, x, y)), "a pixel cleared twice");
                    }
                }
            }
            set
        };
        // Three runs that partition the first block: their pixels are disjoint and together the block's rectangle.
        let plan = plan_partial(&[fill(0, 0x123, 0), fill(0x123, 0xC01, 0), fill(0xC01, b, 0)], &m, &g, &t, None).unwrap();
        let sets: Vec<_> = plan.iter().map(cells).collect();
        let mut all = std::collections::BTreeSet::new();
        for s in &sets {
            assert!(s.is_disjoint(&all));
            all.extend(s.iter().copied());
        }
        let whole = plan_partial(&[fill(0, b, 0)], &m, &g, &t, None).unwrap();
        assert_eq!(all, cells(&whole[0]));
        assert_eq!(sets.iter().map(|s| s.len() as u64).collect::<Vec<_>>(), vec![0x123 * 64, 0xC01 * 64 - 0x123 * 64, (b - 0xC01) * 64]);
        // Whole blocks are `blocks_area`'s rectangles, as before.
        assert_eq!(whole[0].rects(), Some(&[AreaRect { layer: 0, x: 0, y: 0, w: g.block_w, h: g.block_h }][..]));
        // A base carrying the pipe xor (0x500 here) has its blocks from the origin under it: the same pixels for the same bytes from the origin, whole blocks included.
        let mx = MetaBind { base: BASE + 0x500, ..m };
        let fx = |lo: u64, hi: u64| MetaFill { lo: BASE + lo, hi: BASE + hi, word: 0, index: 0 };
        let whole_x = plan_partial(&[fx(0, b)], &mx, &g, &t, None).unwrap();
        assert_eq!(whole_x[0].rects(), whole[0].rects());
        let inside = plan_partial(&[fx(0, 0x100)], &mx, &g, &t, None).unwrap();
        assert_eq!(cells(&inside[0]).len(), 0x100 * 64);
        // A base whose low bits are no pipe xor addrlib can make is named.
        let bad = MetaBind { base: BASE + 0x40, ..m };
        assert_eq!(plan_partial(&[fx(0, b)], &bad, &g, &t, None).err(), Some(name::FILL_PARTIAL));
    }

    /// covcb2m5: no cap: a mixed CMASK word over a 4K plane is more than the old 4096 rectangles, and its pixels are all there.
    #[test]
    fn covcb2m5_runs_over_the_old_cap_are_cleared() {
        let t = target(3840, 2048, 1, 4, 24);
        let g = metaclear::cmask_geometry(t.width, t.height, 24, true, 1, false).unwrap();
        let m = cmask(g.slice_bytes(), 4);
        let words = Some([0x0403_0201, 0]);
        // The four bytes of a dword differ (their tiles are 16 pixels apart in y and 64 in x: no neighbours merge): nibbles 0 (clear), 0xC (gathered) and 0xE (expanded, no change) over the
        // whole plane, so the pieces are far more than the old 4096 rectangles, and the three sets tile the plane's pixels exactly.
        let plan = plan_partial(&[fill(0, g.slice_bytes(), 0x0ECE_0CE0)], &m, &g, &t, words).unwrap();
        let (clear, gather) = (plan[0].clear.as_ref().unwrap(), &plan[0].gather);
        assert!(clear.rects.len() + gather.len() > 4096, "{} + {}", clear.rects.len(), gather.len());
        // The picture is whole blocks of 64 by 16 pixel lane cells, so each of the 8 nibbles has an eighth of the tiles: the bytes 0xE0 (0, E), 0x0C (C, 0), 0xCE (E, C), 0x0E (E, 0) clear 3 of 8
        // and gather 2 of 8; the other 3 change nothing.
        let tiles = u64::from(t.width / 8) * u64::from(t.height / 8);
        assert_eq!(pixels(&clear.rects) + pixels(gather), tiles * 5 / 8 * 64);
    }
}

/// Unit N20-DC3: the packed clear colour of the COLOR_CLEAR_QUEUE route, and its bands.
#[cfg(test)]
mod clear_copy_tests {
    use super::*;
    use vk::Format as F;

    fn float(v: [f32; 4]) -> vk::ClearColorValue {
        vk::ClearColorValue { float32: v }
    }
    fn uint(v: [u32; 4]) -> vk::ClearColorValue {
        vk::ClearColorValue { uint32: v }
    }
    fn sint(v: [i32; 4]) -> vk::ClearColorValue {
        vk::ClearColorValue { int32: v }
    }

    /// The array formats: unorm and snorm round to nearest, the BGRA formats store blue first, integers clamp into the field, 16 and 32 bit floats are the format's floats, an
    /// sRGB colour is encoded (alpha stays linear). Each is the bytes in memory order.
    #[test]
    fn the_array_formats_pack_in_memory_order() {
        assert_eq!(pack_clear(F::R8G8B8A8_UNORM, &float([1.0, 0.0, 0.5, 1.0])).unwrap()[..2], [255, 0]);
        let half = pack_clear(F::R8G8B8A8_UNORM, &float([1.0, 0.0, 0.5, 1.0])).unwrap()[2];
        assert!(half == 127 || half == 128, "0.5 rounds to a neighbour: {half}");
        assert_eq!(pack_clear(F::B8G8R8A8_UNORM, &float([1.0, 0.0, 0.0, 1.0])).unwrap(), vec![0, 0, 255, 255]);
        assert_eq!(pack_clear(F::R8_UNORM, &float([2.0, 0.0, 0.0, 0.0])).unwrap(), vec![255], "out of range clamps");
        assert_eq!(pack_clear(F::R8_UNORM, &float([f32::NAN, 0.0, 0.0, 0.0])).unwrap(), vec![0]);
        assert_eq!(pack_clear(F::R8G8_SNORM, &float([-1.0, 1.0, 0.0, 0.0])).unwrap(), vec![0x81, 0x7F]);
        assert_eq!(pack_clear(F::R16G16_UNORM, &float([1.0, 0.0, 0.0, 0.0])).unwrap(), vec![0xFF, 0xFF, 0, 0]);
        assert_eq!(pack_clear(F::R8G8B8A8_UINT, &uint([1, 300, 7, 255])).unwrap(), vec![1, 255, 7, 255], "an integer clamps into the field");
        assert_eq!(pack_clear(F::R8_SINT, &sint([-200, 0, 0, 0])).unwrap(), vec![0x80]);
        assert_eq!(pack_clear(F::R16_SINT, &sint([-2, 0, 0, 0])).unwrap(), vec![0xFE, 0xFF]);
        assert_eq!(pack_clear(F::R32_UINT, &uint([0xDEAD_BEEF, 0, 0, 0])).unwrap(), 0xDEAD_BEEFu32.to_le_bytes().to_vec());
        assert_eq!(pack_clear(F::R32_SFLOAT, &float([1.5, 0.0, 0.0, 0.0])).unwrap(), 1.5f32.to_le_bytes().to_vec());
        assert_eq!(pack_clear(F::R16_SFLOAT, &float([1.0, 0.0, 0.0, 0.0])).unwrap(), vec![0x00, 0x3C]);
        let wide = pack_clear(F::R32G32B32A32_SFLOAT, &float([1.0, 2.0, 3.0, 4.0])).unwrap();
        assert_eq!(wide.len(), 16);
        assert_eq!(&wide[12..], 4.0f32.to_le_bytes());
        // sRGB: linear 0.5 is 188 (0.735357 of 255), alpha 0.5 stays 127 or 128.
        let s = pack_clear(F::R8G8B8A8_SRGB, &float([0.5, 0.0, 1.0, 0.5])).unwrap();
        assert_eq!((s[0], s[1], s[2]), (188, 0, 255));
        assert!(s[3] == 127 || s[3] == 128);
        assert_eq!(pack_clear(F::B8G8R8A8_SRGB, &float([0.0, 0.0, 1.0, 1.0])).unwrap(), vec![255, 0, 0, 255]);
    }

    /// The packed formats list their fields from the lowest bit up in the order `packed_fields` gives, in one little-endian word of the texel's size.
    #[test]
    fn the_packed_formats_pack_fields_from_the_lowest_bit() {
        // A2B10G10R10: R is the low ten bits, A the top two.
        let w = |v: Vec<u8>| u32::from_le_bytes(v.try_into().unwrap());
        assert_eq!(w(pack_clear(F::A2B10G10R10_UNORM_PACK32, &float([1.0, 0.0, 0.0, 1.0])).unwrap()), 0xC000_03FF);
        assert_eq!(w(pack_clear(F::A2B10G10R10_UINT_PACK32, &uint([5, 6, 7, 9])).unwrap()), (3 << 30) | (7 << 20) | (6 << 10) | 5, "the alpha clamps to its two bits");
        assert_eq!(w(pack_clear(F::A2R10G10B10_UNORM_PACK32, &float([1.0, 0.0, 0.0, 0.0])).unwrap()), 0x3FF << 20);
        // B10G11R11 of (1, 1, 1): exponent 15, no mantissa (R and G: 15 << 6, B: 15 << 5).
        assert_eq!(w(pack_clear(F::B10G11R11_UFLOAT_PACK32, &float([1.0, 1.0, 1.0, 0.0])).unwrap()), (15 << 6) | ((15 << 6) << 11) | ((15 << 5) << 22));
        assert_eq!(w(pack_clear(F::B10G11R11_UFLOAT_PACK32, &float([-1.0, 0.0, 0.0, 0.0])).unwrap()), 0, "a negative unsigned float is 0");
        // 16 bit: R5G6B5 holds red in the top five bits; A4B4G4R4 holds alpha in the top four.
        let h = |v: Vec<u8>| u16::from_le_bytes(v.try_into().unwrap());
        assert_eq!(h(pack_clear(F::R5G6B5_UNORM_PACK16, &float([1.0, 0.0, 0.0, 0.0])).unwrap()), 0xF800);
        assert_eq!(h(pack_clear(F::B5G6R5_UNORM_PACK16, &float([1.0, 0.0, 0.0, 0.0])).unwrap()), 0x001F);
        assert_eq!(h(pack_clear(F::A4B4G4R4_UNORM_PACK16, &float([0.0, 0.0, 0.0, 1.0])).unwrap()), 0xF000);
        assert_eq!(h(pack_clear(F::R5G5B5A1_UNORM_PACK16, &float([0.0, 0.0, 0.0, 1.0])).unwrap()), 0x0001);
        assert_eq!(pack_clear(F::R4G4_UNORM_PACK8, &float([1.0, 0.0, 0.0, 0.0])).unwrap(), vec![0xF0], "R is the high nibble");
    }

    #[test]
    fn partial_clear_route_keeps_graphics_and_single_sample_paths() {
        use PartialClearRoute as R;
        for samples in [1, 2, 4, 8, 16, 32, 64] {
            assert_eq!(partial_clear_route(false, false, samples), R::None);
            assert_eq!(partial_clear_route(false, true, samples), R::None);
            assert_eq!(partial_clear_route(true, true, samples), R::Attachment);
            assert_eq!(partial_clear_route(true, false, samples), if samples == 1 { R::Transfer } else { R::Storage });
        }
    }

    #[test]
    fn msaa_clear_requires_the_target_and_raw_storage_view_offers() {
        use vk::FormatFeatureFlags as F;
        use target_spec::{COLOR_CLEAR_MSAA_STORAGE_UNOFFERED as IMAGE, COLOR_CLEAR_MSAA_VIEW_UNOFFERED as VIEW};
        let storage = F::STORAGE_IMAGE;
        assert_eq!(msaa_clear_offered(true, true, storage, storage), Ok(()));
        assert_eq!(msaa_clear_offered(false, true, storage, storage), Err(IMAGE));
        assert_eq!(msaa_clear_offered(true, false, storage, storage), Err(IMAGE));
        assert_eq!(msaa_clear_offered(true, true, F::COLOR_ATTACHMENT, storage), Err(IMAGE));
        assert_eq!(msaa_clear_offered(true, true, storage, F::SAMPLED_IMAGE), Err(VIEW));
    }

    #[test]
    fn msaa_clear_kernel_matches_every_raw_view_format() {
        use rspirv::spirv::{ImageFormat as I, Op};
        for (bytes, format) in [(1, I::R8ui), (2, I::R16ui), (4, I::R32ui), (8, I::Rg32ui), (16, I::Rgba32ui)] {
            let raw = msaaimg::uint_format(bytes).unwrap();
            let (_, chosen, texel_bytes) = msaa_clear_format(raw).unwrap();
            assert_eq!((chosen, texel_bytes), (format, bytes as usize));
            let module = msaa_clear_module(chosen).unwrap();
            let mut instructions = &module[5..];
            let mut found = false;
            while let Some(&header) = instructions.first() {
                let len = (header >> 16) as usize;
                if header & 0xffff == Op::TypeImage as u32 {
                    assert_eq!(&instructions[3..=8], &[1, 0, 1, 1, 2, format as u32]);
                    found = true;
                }
                instructions = &instructions[len..];
            }
            assert!(found);
        }
    }

    #[test]
    fn msaa_clear_uint_view_keeps_every_packed_bit() {
        assert_eq!(msaa_clear_words(F::R8_UINT, &[0xab]), Ok([0xab, 0, 0, 0]));
        assert_eq!(msaa_clear_words(F::R16_UINT, &[0x12, 0x34]), Ok([0x3412, 0, 0, 0]));
        let packed = pack_clear(F::E5B9G9R9_UFLOAT_PACK32, &float([1.0, 0.5, 0.25, 0.0])).unwrap();
        assert_eq!(msaa_clear_words(F::R32_UINT, &packed), Ok([(16 << 27) | (64 << 18) | (128 << 9) | 256, 0, 0, 0]));
        assert_eq!(msaa_clear_words(F::R32G32_UINT, &[1, 2, 3, 4, 5, 6, 7, 8]), Ok([0x0403_0201, 0x0807_0605, 0, 0]));
        let wide: Vec<_> = [1u32, 2, 3, 4].into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(msaa_clear_words(F::R32G32B32A32_UINT, &wide), Ok([1, 2, 3, 4]));
        assert_eq!(msaa_clear_words(F::R16_UINT, &[]), Err(COLOR_CLEAR_UNPACKED));
    }

    #[test]
    fn shared_exponent_clear_packs_carry_clamp_and_component_order() {
        let pack = |rgb: [f32; 3]| {
            let [r, g, b] = rgb;
            let value = float([r, g, b, f32::NAN]);
            let bytes = pack_clear(F::E5B9G9R9_UFLOAT_PACK32, &value).unwrap();
            u32::from_le_bytes(bytes.try_into().unwrap())
        };
        assert_eq!(pack([1.0, 0.5, 0.25]), (16 << 27) | (64 << 18) | (128 << 9) | 256);
        assert_eq!(pack([511.5 / 512.0, 0.5, 0.25]), pack([1.0, 0.5, 0.25]));
        assert_eq!(pack([1.5 / 16_777_216.0, 1.0 / 16_777_216.0, 0.0]), (1 << 9) | 2);
        assert_eq!(pack([-1.0, f32::NAN, f32::NEG_INFINITY]), 0);
        assert_eq!(pack([f32::INFINITY, 65408.0, 70000.0]), u32::MAX);
        assert_eq!(pack_clear(F::R8G8B8A8_UNORM, &float([1.0, 0.0, 1.0, 1.0])).unwrap(), [255, 0, 255, 255]);
    }

    /// The small floats: half precision values of the format's own table, rounding to nearest even, overflow to infinity for a half and saturation for the unsigned forms,
    /// the subnormals, signed zero.
    #[test]
    fn the_small_floats_convert_as_the_formats_define() {
        for (v, bits) in [(1.0f32, 0x3C00u32), (0.5, 0x3800), (-2.0, 0xC000), (65504.0, 0x7BFF), (65536.0, 0x7C00), (f32::INFINITY, 0x7C00), (f32::NEG_INFINITY, 0xFC00),
            (5.960_464_5e-8, 0x0001), (6.103_515_6e-5, 0x0400), (0.0, 0), (-0.0, 0x8000), (1.000_976_6, 0x3C01), (1.000_488_3, 0x3C00), (1.001_464_8, 0x3C02)] {
            assert_eq!(small_float(v, 10, true), bits, "{v}");
        }
        assert_eq!(small_float(f32::NAN, 10, true) & 0x7C00, 0x7C00);
        assert_ne!(small_float(f32::NAN, 10, true) & 0x3FF, 0);
        // Unsigned: R11 and B10.
        assert_eq!(small_float(1.0, 6, false), 15 << 6);
        assert_eq!(small_float(1.0, 5, false), 15 << 5);
        assert_eq!(small_float(-3.0, 6, false), 0);
        assert_eq!(small_float(1e30, 6, false), (0x1E << 6) | 0x3F, "saturates at the largest finite value");
        assert_eq!(small_float(f32::INFINITY, 5, false), (0x1E << 5) | 0x1F);
    }

    /// A format the packer has no layout for is named, never guessed: a compressed, a scaled and a depth format. Must change nothing for the colour-target
    /// table: every format `color_plan` can answer for a colour layout packs.
    #[test]
    fn a_format_without_a_layout_is_named_and_every_target_format_packs() {
        for f in [F::BC7_UNORM_BLOCK, F::R8_USCALED, F::D32_SFLOAT, F::UNDEFINED] {
            assert_eq!(pack_clear(f, &float([0.0; 4])), Err(COLOR_CLEAR_UNPACKED), "{f:?}");
        }
        let mut met = 0;
        for layout in 0..32u32 {
            for kind in 0..8u32 {
                for swap in 0..4u32 {
                    let Ok(plan) = format_table::color_plan(layout, kind, swap) else { continue };
                    met += 1;
                    let value = vk::ClearColorValue { uint32: [1, 2, 3, 1] };
                    let packed = pack_clear(plan.format, &value);
                    let size = format_table::color(plan.format).map(|c| c.block.bytes as usize);
                    assert_eq!(packed.as_ref().map(Vec::len).ok(), size, "{:?} (layout {layout} kind {kind} swap {swap})", plan.format);
                }
            }
        }
        assert!(met > 20, "the colour-target table is walked: {met}");
    }

    /// The bands of a rectangle: the rows are covered once, in order, no band is above the cap (a band is one row at least), and a rectangle that fits is one band. Must
    /// change nothing: an empty rectangle has no band.
    #[test]
    fn a_rectangle_is_copied_in_bands_within_the_cap() {
        assert_eq!(copy_bands(16, 16, 4, 1 << 20), vec![(0, 16)]);
        let bands = copy_bands(3840, 512, 8, 1 << 20);
        assert_eq!(bands.iter().map(|b| b.1).sum::<u32>(), 512);
        assert!(bands.iter().all(|&(_, rows)| u64::from(rows) * 3840 * 8 <= 1 << 20));
        let mut at = 0;
        for (y, rows) in bands {
            assert_eq!(y, at);
            at += rows;
        }
        // A row above the cap is a band of one row each.
        assert_eq!(copy_bands(1 << 20, 3, 4, 1 << 20), vec![(0, 1), (1, 1), (2, 1)]);
        assert!(copy_bands(0, 4, 4, 1 << 20).is_empty() && copy_bands(4, 0, 4, 1 << 20).is_empty() && copy_bands(4, 4, 0, 1 << 20).is_empty());
    }
}
