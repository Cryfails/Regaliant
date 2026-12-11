//! Colour load policy shared by raster and fixed-function resolve.

use super::{At, ColorLoad, Ctx, Hole, ImageUse, Surface, Targets, refusal};
use super::{DrawVisit, allwhy::what_if::{Outcome, wifdraw::{DecisionForm, DrawRule, decide}}};
use crate::gpu::native_frame::images::CoverRect;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

const ATTACHMENT: &str = "Vulkan VkAttachmentLoadOp and VkRenderingInfo; ordered attachment contents ledger";
const AREA: DrawRule = DrawRule::new("draw.color_pass.preferred_area", "-", ATTACHMENT);
const LOAD: DrawRule = DrawRule::new("draw.color_pass.load_contents", refusal::COLOR_LOAD_UNPROVEN, ATTACHMENT);
const UNKNOWN_WRITER: DrawRule = DrawRule::new("draw.color_pass.unknown_writer", refusal::UNRUN_WRITER_READ, "command-entry Unrun book");
const HOLE_NAME: DrawRule = DrawRule::new("draw.color_pass.hole_dedup", "-", "draw lane named attachment hole set");
const USE: DrawRule = DrawRule::new("draw.color_pass.attachment_use", "-", ATTACHMENT);
const DIAGNOSTIC: DrawRule = DrawRule::new("draw.color_pass.diagnostic_load", "-", ATTACHMENT);

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct Read {
    pub surface: Surface,
    pub layers: (u32, u32),
    pub samples: u32,
}

pub(super) fn attachment_uses<'a>(colors: &'a [Option<Surface>], targets: &'a Targets) -> impl Iterator<Item = ImageUse> + 'a {
    let layers = targets.layered.unwrap_or(1);
    colors.iter().zip(&targets.colors).filter_map(move |(surface, target)| {
        attachment_use::<false>(surface.as_ref(), target.as_ref(), layers, 0, None)
    })
}

fn attachment_use<const REPORT: bool>(surface: Option<&Surface>, target: Option<&super::targets::ColorTarget>, layers: u32,
    slot: u8, visit: Option<&mut DrawVisit<'_>>,
) -> Option<ImageUse> {
    let bound = surface.zip(target);
    if !decide::<REPORT>(visit, USE, slot, bound.is_some(), None, None, DecisionForm::Selector("declare_color_attachment_use")) {
        return None;
    }
    let (surface, target) = bound?;
    Some(ImageUse::color(surface.image, (target.slices.0, layers)))
}

pub(super) fn what_if_attachment_uses(colors: &[Option<Surface>], targets: &Targets, visit: &mut DrawVisit<'_>) {
    let layers = targets.layered.unwrap_or(1);
    for (slot, (surface, target)) in colors.iter().zip(&targets.colors).enumerate() {
        attachment_use::<true>(surface.as_ref(), target.as_ref(), layers, slot as u8, Some(visit));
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
        let full = cx.images.color_pass_holes(loads, preferred);
        let (area, holes) = if prefer_area::<OBSERVE>(needed, preferred, &full, shadow.as_deref_mut()) {
            if OBSERVE && needed != preferred && let Some(visit) = &mut shadow {
                let narrow = cx.images.color_pass_holes(loads, needed);
                visit.guarded("preferred_area_not_selected", |visit| what_if_loads(cx, loads, needed, &narrow, false, visit));
            }
            (preferred, full)
        } else {
            if OBSERVE && let Some(visit) = &mut shadow {
                what_if_loads(cx, loads, preferred, &full, true, visit);
            }
            (needed, cx.images.color_pass_holes(loads, needed))
        };
        let mut refused = false;
        let unknown = if loads.iter().any(Option::is_some) {
            let writers = cx.unrun.unknown();
            !decide::<OBSERVE>(shadow.as_deref_mut(), UNKNOWN_WRITER, 0, writers == 0,
                Some(writers), None, DecisionForm::Exact)
        } else {
            if OBSERVE && let Some(visit) = &mut shadow {
                visit.check(UNKNOWN_WRITER, 0, Outcome::NotApplicable("no_color_load"), Some(cx.unrun.unknown()));
            }
            false
        };
        if OBSERVE && let Some(visit) = &mut shadow {
            what_if_loads(cx, loads, area, &holes, area == preferred, visit);
        }
        let unknown_roots = if unknown && cx.unrun.run_all() { cx.unrun.unknown_roots() } else { Vec::new() };
        let mut colors = Vec::with_capacity(reads.len());
        for (slot, ((read, clear), holes)) in reads.iter().zip(clears).zip(holes).enumerate() {
            let Some(read) = read else {
                colors.push(None);
                continue;
            };
            if OBSERVE && clear.is_none() && cx.unrun.run_all()
                && cx.images.replay_map_order_unproven(read.surface.base, Some(read.surface.image))
            {
                cx.unrun.taint_note(crate::gpu::native_frame::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN, read.surface.base, &[]);
            }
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
            let load = if diagnostic_load::<OBSERVE>(clear.is_some(), unknown, &holes, slot as u8,
                read.surface.base, shadow.as_deref_mut())
            {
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
                if !color_load_proved::<false>(&holes, 0, None, None) {
                    name_holes::<OBSERVE>(cx, named, *read, holes, evidence.as_deref_mut(), shadow.as_deref_mut().map(|visit| (visit, slot as u8)));
                }
                refused = true;
                ColorLoad::Diagnostic
            } else {
                clear.map_or(ColorLoad::Load, ColorLoad::Clear)
            };
            colors.push(Some((read.surface.view, load)));
        }
        if refused && !cx.unrun.run_all() {
            return Err(if unknown { refusal::UNRUN_WRITER_READ } else { refusal::COLOR_LOAD_UNPROVEN });
        }
        Ok(Self { area, colors })
    }
}

fn prefer_area<const REPORT: bool>(needed: CoverRect, preferred: CoverRect, holes: &[Vec<Hole>], visit: Option<&mut DrawVisit<'_>>) -> bool {
    let preserve = needed == preferred || holes.iter().all(|holes| color_load_proved::<false>(holes, 0, None, None));
    decide::<REPORT>(visit, AREA, 0, preserve, None, None, DecisionForm::Selector("preferred_color_area"))
}

fn diagnostic_load<const REPORT: bool>(clear: bool, unknown: bool, holes: &[Hole], slot: u8, base: u64, visit: Option<&mut DrawVisit<'_>>) -> bool {
    let unproven_load = !clear && (unknown || !color_load_proved::<false>(holes, 0, None, None));
    decide::<REPORT>(visit, DIAGNOSTIC, slot, unproven_load, Some(base), None,
        DecisionForm::Selector("color_load_diagnostic"))
}

fn color_load_proved<const REPORT: bool>(holes: &[Hole], part: u8, base: Option<u64>, visit: Option<&mut DrawVisit<'_>>) -> bool {
    decide::<REPORT>(visit, LOAD, part, holes.is_empty(), base, None, DecisionForm::Exact)
}

fn what_if_loads(cx: &Ctx<'_>, loads: &[Option<Read>], area: CoverRect, holes: &[Vec<Hole>], preferred: bool, visit: &mut DrawVisit<'_>) {
    // VkAttachmentLoadOp: "the previous contents of the image within the render area will be preserved".
    for (slot, (read, holes)) in loads.iter().zip(holes).enumerate() {
        let part = slot as u8 | (u8::from(preferred) << 3);
        let Some(read) = read else {
            visit.check(LOAD, part, Outcome::NotApplicable("attachment_clear_or_unbound"), None);
            continue;
        };
        cx.images.what_if_color_attachment(&read.surface, read.layers, area, part, visit);
        let proved = color_load_proved::<true>(holes, part, Some(read.surface.base), Some(visit));
        if !proved && holes.iter().all(|hole| matches!(hole.name.as_str(), super::hole::READ_BEFORE_WRITE | "color_attachment_store_pending")) {
            // The view, area and layers are fixed. Any writer output either
            // proves every uncovered cell or leaves at least one hole. The
            // load predicate only inspects emptiness, so these representatives
            // cover all writer outputs. The derived visits carry no branch mark.
            use super::allwhy::what_if::wifdraw;
            let evaluate = |uncovered| {
                color_load_proved::<false>(if uncovered == 0 { &[] } else { &holes[..1] }, 0, None, None)
            };
            visit.check(LOAD, part, Outcome::Assumed {
                pass: evaluate(0), proof: "ordered_store_covers_same_attachment_cells",
            }, Some(read.surface.base));
            let partition = wifdraw::field(None, 2, evaluate);
            visit.guarded("ordered_store_output_for_same_attachment_cells", |visit| {
                visit.check(LOAD, part, partition, Some(read.surface.base));
            });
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
        let (visit, slot) = if OBSERVE {
            shadow.as_mut().map_or((None, 0), |(visit, slot)| (Some(&mut **visit), *slot))
        } else { (None, 0) };
        if decide::<OBSERVE>(visit, HOLE_NAME, slot, new, Some(h.addr), None, DecisionForm::Selector("emit_attachment_hole")) {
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
