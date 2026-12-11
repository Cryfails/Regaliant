//! Colour load policy shared by raster and fixed-function resolve.

use super::{At, ColorLoad, Ctx, Hole, ImageUse, Surface, Targets, refusal};
use super::{DrawVisit, allwhy::what_if::{Outcome, wifdraw::DrawRule}, draw_check, draw_selector};
use crate::gpu::native_frame::images::CoverRect;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

const ATTACHMENT: &str = "Vulkan VkAttachmentLoadOp and VkRenderingInfo; ordered attachment contents ledger";
const AREA: DrawRule = DrawRule::new("draw.color_pass.preferred_area", "-", ATTACHMENT);
const LOAD: DrawRule = DrawRule::new("draw.color_pass.load_contents", refusal::COLOR_LOAD_UNPROVEN, ATTACHMENT);
const UNKNOWN_WRITER: DrawRule = DrawRule::new("draw.color_pass.unknown_writer", refusal::UNRUN_WRITER_READ, "command-entry Unrun book");
const HOLE_NAME: DrawRule = DrawRule::new("draw.color_pass.hole_dedup", "-", "draw lane named attachment hole set");
const DIAGNOSTIC: DrawRule = DrawRule::new("draw.color_pass.diagnostic_load", "-", ATTACHMENT);

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct Read {
    pub surface: Surface,
    pub layers: (u32, u32),
    pub samples: u32,
}

pub(super) fn attachment_uses<'a>(colors: &'a [Option<Surface>], targets: &'a Targets) -> impl Iterator<Item = ImageUse> + 'a {
    let layers = targets.layered.unwrap_or(1);
    colors.iter().zip(&targets.colors).filter_map(move |(surface, target)| attachment_use(surface.as_ref(), target.as_ref(), layers))
}

fn attachment_use(surface: Option<&Surface>, target: Option<&super::targets::ColorTarget>, layers: u32) -> Option<ImageUse> {
    Some(ImageUse::color(surface?.image, (target?.slices.0, layers)))
}

pub(super) fn what_if_attachment_uses(colors: &[Option<Surface>], targets: &Targets, visit: &mut DrawVisit<'_>) {
    const USE: DrawRule = DrawRule::new("draw.color_pass.attachment_use", "-", ATTACHMENT);
    let layers = targets.layered.unwrap_or(1);
    for (slot, (surface, target)) in colors.iter().zip(&targets.colors).enumerate() {
        let taken = attachment_use(surface.as_ref(), target.as_ref(), layers).is_some();
        draw_selector(visit, USE, slot as u8, taken, "declare_color_attachment_use", None);
    }
}

/// Signaled by the recorder that ends rendering, including an external live close.
pub(in crate::gpu::native_frame) struct End {
    pub first: At,
    pub recording: u64,
    ended: AtomicBool,
}

impl End {
    pub(in crate::gpu::native_frame) fn new(first: At, recording: u64) -> Self {
        Self { first, recording, ended: AtomicBool::new(false) }
    }

    pub(in crate::gpu::native_frame) fn finish(&self) {
        self.ended.store(true, Ordering::Release);
    }

    pub(in crate::gpu::native_frame) fn finished(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }
}

pub(super) struct Plan {
    pub area: CoverRect,
    pub colors: Vec<Option<(ash::vk::ImageView, ColorLoad)>>,
}

impl Plan {
    /// Preserve the full common area when every loaded slot has proof for it.
    /// A restricted render area is safe only if it contains every active scissor.
    pub(super) fn open<const OBSERVE: bool>(
        cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, reads: &[Option<Read>],
        clears: &[Option<[u32; 4]>], needed: CoverRect, preferred: CoverRect,
        mut evidence: Option<&mut super::allwhy::Evidence>,
        mut shadow: Option<&mut DrawVisit<'_>>,
    ) -> Result<Self, &'static str> {
        let loads: [Option<Read>; 8] = std::array::from_fn(|i| {
            reads.get(i).copied().flatten().filter(|_| clears[i].is_none())
        });
        let loads = &loads[..reads.len()];
        if reads.is_empty() {
            if OBSERVE && let Some(visit) = &mut shadow {
                visit.check(AREA, 0, Outcome::NotApplicable("no_color_attachments"), None);
            }
            return Ok(Self { area: needed, colors: Vec::new() });
        }
        let (area, holes) = if needed == preferred {
            (needed, cx.images.color_pass_holes(loads, needed))
        } else {
            let full = cx.images.color_pass_holes(loads, preferred);
            if full.iter().all(|holes| color_load_proved(holes)) {
                if OBSERVE && let Some(visit) = &mut shadow {
                    let narrow = cx.images.color_pass_holes(loads, needed);
                    visit.guarded("preferred_area_not_selected", |visit| what_if_loads(cx, loads, needed, &narrow, false, visit));
                }
                (preferred, full)
            } else {
                if OBSERVE && let Some(visit) = &mut shadow {
                    what_if_loads(cx, loads, preferred, &full, true, visit);
                }
                (needed, cx.images.color_pass_holes(loads, needed))
            }
        };
        let mut refused = false;
        let unknown = loads.iter().any(Option::is_some) && cx.unrun.unknown() != 0;
        if OBSERVE && let Some(visit) = &mut shadow {
            draw_selector(visit, AREA, 0, area == preferred, "preferred_color_area", None);
            let count = Some(cx.unrun.unknown());
            if loads.iter().any(Option::is_some) {
                draw_check(visit, UNKNOWN_WRITER, 0, !unknown, count);
            } else {
                visit.check(UNKNOWN_WRITER, 0, Outcome::NotApplicable("no_color_load"), count);
            }
            what_if_loads(cx, loads, area, &holes, area == preferred, visit);
        }
        let unknown_roots = if unknown && cx.unrun.run_all() { cx.unrun.unknown_roots() } else { Vec::new() };
        let mut colors = Vec::with_capacity(reads.len());
        for (slot, ((read, clear), holes)) in reads.iter().zip(clears).zip(holes).enumerate() {
            let Some(read) = read else {
                colors.push(None);
                continue;
            };
            if OBSERVE && clear.is_none() {
                let evidence = evidence.as_deref_mut().expect("run-all evidence");
                for layer in read.layers.0..read.layers.0.saturating_add(read.layers.1) {
                    cx.images.observe_attachment_history(&read.surface, layer, area, evidence);
                }
                if unknown {
                    evidence.dependency(refusal::UNRUN_WRITER_READ, cx.unrun.unknown_roots());
                }
                for hole in &holes {
                    evidence.attachment_hole(hole);
                    evidence.caused_by(refusal::COLOR_LOAD_UNPROVEN, &hole.name);
                }
            }
            let load = if let Some(bits) = clear {
                ColorLoad::Clear(*bits)
            } else if unknown || !color_load_proved(&holes) {
                if unknown {
                    let base = read.surface.base;
                    if cx.unrun.run_all() {
                        cx.unrun.taint_note(refusal::UNRUN_WRITER_READ, base, &unknown_roots);
                    }
                    if named.insert((base, refusal::UNRUN_WRITER_READ.into())) {
                        let mut hole = Hole::new(refusal::UNRUN_WRITER_READ, base);
                        hole.span = Some(super::super::issue::seam::Span {
                            base, lo: 0, hi: 0, first: read.layers.0, count: read.layers.1,
                        });
                        if OBSERVE {
                            evidence.as_deref_mut().expect("run-all evidence").emitted_attachment(&hole);
                        }
                        cx.io.holes.hole(hole);
                    }
                }
                if !color_load_proved(&holes) {
                    name_holes::<OBSERVE>(cx, named, *read, holes, evidence.as_deref_mut(), shadow.as_deref_mut().map(|visit| (visit, slot as u8)));
                }
                refused = true;
                ColorLoad::Diagnostic
            } else {
                ColorLoad::Load
            };
            if OBSERVE && let Some(visit) = &mut shadow {
                draw_selector(visit, DIAGNOSTIC, slot as u8, load == ColorLoad::Diagnostic, "color_load_diagnostic", Some(read.surface.base));
            }
            colors.push(Some((read.surface.view, load)));
        }
        if refused && !cx.unrun.run_all() {
            return Err(if unknown { refusal::UNRUN_WRITER_READ } else { refusal::COLOR_LOAD_UNPROVEN });
        }
        Ok(Self { area, colors })
    }
}

fn color_load_proved(holes: &[Hole]) -> bool { holes.is_empty() }

fn what_if_loads(cx: &Ctx<'_>, loads: &[Option<Read>], area: CoverRect, holes: &[Vec<Hole>], preferred: bool, visit: &mut DrawVisit<'_>) {
    // VkAttachmentLoadOp: "the previous contents of the image within the render area will be preserved".
    for (slot, (read, holes)) in loads.iter().zip(holes).enumerate() {
        let part = slot as u8 | (u8::from(preferred) << 3);
        let Some(read) = read else {
            visit.check(LOAD, part, Outcome::NotApplicable("attachment_clear_or_unbound"), None);
            continue;
        };
        cx.images.what_if_color_attachment(&read.surface, read.layers, area, part, visit);
        let proved = color_load_proved(holes);
        draw_check(visit, LOAD, part, proved, Some(read.surface.base));
        if !proved && holes.iter().all(|hole| matches!(hole.name.as_str(), super::hole::READ_BEFORE_WRITE | "color_attachment_store_pending")) {
            // The layer, rectangle and incarnation were supplied by the real load. The
            // temporary proposition changes only its ordered producer proof.
            visit.check(LOAD, part, Outcome::Assumed { pass: true, proof: "ordered_store_covers_same_attachment_cells" }, Some(read.surface.base));
        }
    }
}

fn name_holes<const OBSERVE: bool>(cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, read: Read, holes: Vec<Hole>, mut evidence: Option<&mut super::allwhy::Evidence>, mut shadow: Option<(&mut DrawVisit<'_>, u8)>) {
    if cx.unrun.run_all() {
        let roots = super::image_roots(cx, read.surface.base, None);
        cx.unrun.taint_note(refusal::COLOR_LOAD_UNPROVEN, read.surface.base, &roots);
    }
    for h in holes {
        let new = named.insert((h.addr, h.name.clone()));
        if OBSERVE && let Some((visit, slot)) = &mut shadow {
            draw_selector(visit, HOLE_NAME, *slot, new, "emit_attachment_hole", Some(h.addr));
        }
        if new {
            if OBSERVE {
                evidence.as_deref_mut().expect("run-all evidence").emitted_attachment(&h);
            }
            cx.io.holes.hole(h);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{self, Handle};

    #[test]
    fn colour_attachment_ops_encode_load_and_the_exact_clear_union() {
        let view = vk::ImageView::from_raw(7);
        let layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let load = ColorLoad::Load.attachment(view, layout, None);
        assert_eq!(load.load_op, vk::AttachmentLoadOp::LOAD);
        assert_eq!(load.store_op, vk::AttachmentStoreOp::STORE);
        for bits in [
            [0.5f32, -1.0, 0.25, 1.0].map(f32::to_bits),
            [-128, -1, 4, 127].map(|x| x as u32),
            [0, 1, 128, 255],
        ] {
            let clear = ColorLoad::Clear(bits).attachment(view, layout, None);
            assert_eq!(clear.load_op, vk::AttachmentLoadOp::CLEAR);
            assert_eq!(clear.store_op, vk::AttachmentStoreOp::STORE);
            assert_eq!(unsafe { clear.clear_value.color.uint32 }, bits);
        }
        let diagnostic = ColorLoad::Diagnostic.attachment(view, layout, None);
        assert_eq!(unsafe { diagnostic.clear_value.color.uint32 }, [0; 4]);
        assert_eq!(super::super::targets::attachment(None, layout).image_view, vk::ImageView::null());
    }
}
