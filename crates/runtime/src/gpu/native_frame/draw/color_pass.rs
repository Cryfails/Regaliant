//! Colour load policy shared by raster and fixed-function resolve.

use super::{At, ColorLoad, Ctx, Hole, ImageUse, Surface, Targets, refusal};
use super::{DrawVisit, allwhy::what_if::{Outcome, wifdraw::DrawRule}};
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
        use_attachment(&mut rdna::seal::Evaluation::off(), surface.as_ref(), target.as_ref(), layers)
    })
}

#[inline]
fn attachment_use<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, surface: Option<&Surface>,
    target: Option<&super::targets::ColorTarget>, layers: u32,
) -> Option<ImageUse> {
    let (surface, target) = surface.zip(target)?;
    rdna::decide!(P, evaluation, "draw.color_pass.attachment_use.declared",
        Some(ImageUse::color(surface.image, (target.slices.0, layers))))
}

#[inline]
fn use_attachment<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, surface: Option<&Surface>,
    target: Option<&super::targets::ColorTarget>, layers: u32,
) -> Option<ImageUse> {
    let used = attachment_use(evaluation, surface, target, layers);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.attachment_use.consume", used)
}

pub(super) fn declare_attachment_uses(colors: &[Option<Surface>], targets: &Targets,
    uses: &mut Vec<ImageUse>, visit: &mut DrawVisit<'_>,
) {
    use rdna::seal::{Provenance, RowKey};
    const SLOTS: [&str; 8] = ["slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7"];
    const ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: "draw/color_pass.rs::attachment_uses",
        check: "draw.color_pass.attachment_use", part: "predicate part", prerequisite: "bound surface and target" };

    let layers = targets.layered.unwrap_or(1);
    for (slot, (surface, target)) in colors.iter().zip(&targets.colors).enumerate() {
        let (Some(surface), Some(target)) = (surface.as_ref(), target.as_ref()) else { continue };
        let used = if let Some(mut evaluation) = visit.evaluation(ROW, "bound_color_attachment", SLOTS[slot],
            Provenance::Premise { missing: "rendering will open with this prepared color attachment",
                preserved: "native bound image, target slice and prepared layer count" }, 0, "color_attachment_use")
        {
            use_attachment(&mut evaluation, Some(surface), Some(target), layers)
        } else {
            use_attachment(&mut rdna::seal::Evaluation::off(), Some(surface), Some(target), layers)
        };
        uses.extend(used);
    }
}

pub(super) fn what_if_attachment_uses(colors: &[Option<Surface>], targets: &Targets, visit: &mut DrawVisit<'_>) {
    let layers = targets.layered.unwrap_or(1);
    for (slot, (surface, target)) in colors.iter().zip(&targets.colors).enumerate() {
        let used = use_attachment(&mut rdna::seal::Evaluation::off(), surface.as_ref(), target.as_ref(), layers);
        visit.check(USE, slot as u8, Outcome::Selector {
            taken: used.is_some(), route: "declare_color_attachment_use",
        }, None);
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
        evidence: Option<&mut super::allwhy::Evidence>,
        shadow: Option<&mut DrawVisit<'_>>,
    ) -> Result<Self, &'static str> {
        Self::open_with::<OBSERVE, false>(cx, named, reads, clears, needed, preferred, evidence, shadow)
    }

    pub(super) fn open_resolve<const OBSERVE: bool>(
        cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, reads: &[Option<Read>],
        clears: &[Option<[u32; 4]>], needed: CoverRect, preferred: CoverRect,
        evidence: Option<&mut super::allwhy::Evidence>,
        shadow: Option<&mut DrawVisit<'_>>,
    ) -> Result<Self, &'static str> {
        Self::open_with::<OBSERVE, true>(cx, named, reads, clears, needed, preferred, evidence, shadow)
    }

    fn open_with<const OBSERVE: bool, const RESOLVE: bool>(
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
            let known_destinations = color_writer_admission(&mut rdna::seal::Evaluation::off(), writers);
            if OBSERVE && let Some(visit) = &mut shadow {
                visit.check(UNKNOWN_WRITER, 0, Outcome::Exact(known_destinations), Some(writers));
                if !known_destinations {
                    what_if_color_writer(writers, visit);
                }
            }
            !known_destinations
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
        let plan = Self { area, colors };
        if OBSERVE && RESOLVE && cx.unrun.run_all()
            && let Some(mut evaluation) = shadow.and_then(resolve_plan_evaluation)
        {
            return adopt_load_plan(&mut evaluation, plan, refused, || true, unknown);
        }
        adopt_load_plan(&mut rdna::seal::Evaluation::off(), plan, refused, || cx.unrun.run_all(), unknown)
    }
}

const RESOLVE_LOAD_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "draw.rs::resolve_cb", check: "draw.resolve.source_load_plan",
    part: "occurrence", prerequisite: "distinct bound source and destination",
};

fn resolve_plan_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    visit.evaluation(RESOLVE_LOAD_ROW, "run_all_bound_views", "source_plan",
        rdna::seal::Provenance::Exact { facts: "admitted distinct bound images and native source LOAD/clear plan" },
        0, "fixed_color_resolve")
}

#[inline]
fn finish_load_plan<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, plan: Plan, refused: bool, run_all: impl FnOnce() -> bool, unknown: bool,
) -> Result<Plan, &'static str> {
    if refused && !run_all() {
        return Err(if unknown { refusal::UNRUN_WRITER_READ } else { refusal::COLOR_LOAD_UNPROVEN });
    }
    rdna::decide!(P, evaluation, "draw.resolve.source_load_plan.accepted", Ok(plan))
}

#[inline]
fn adopt_load_plan<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, plan: Plan, refused: bool, run_all: impl FnOnce() -> bool, unknown: bool,
) -> Result<Plan, &'static str> {
    let selected = finish_load_plan(evaluation, plan, refused, run_all, unknown);
    rdna::consume_decision!(P, evaluation, "draw.resolve.source_load_plan.consume", selected)
}

#[inline]
fn preferred_area_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, needed: CoverRect, preferred: CoverRect, holes: &[Vec<Hole>],
) -> bool {
    if needed == preferred {
        return rdna::decide!(P, evaluation, "draw.color_pass.preferred_area.same_area", true);
    }
    if holes.iter().all(|holes| color_load_proved::<false>(holes, 0, None, None)) {
        rdna::decide!(P, evaluation, "draw.color_pass.preferred_area.full_area", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color_pass.preferred_area.required_area", false)
    }
}

#[inline]
fn choose_preferred_area<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, needed: CoverRect, preferred: CoverRect, holes: &[Vec<Hole>],
) -> bool {
    let chosen = preferred_area_predicate(evaluation, needed, preferred, holes);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.preferred_area.consume", chosen)
}

fn prefer_area<const REPORT: bool>(needed: CoverRect, preferred: CoverRect, holes: &[Vec<Hole>], visit: Option<&mut DrawVisit<'_>>) -> bool {
    if REPORT && let Some(visit) = visit {
        let class = if needed == preferred { "same_area" } else { "larger_area" };
        let preserve = if let Some(mut evaluation) = visit.exact_guard_evaluation(AREA.id(), 0, Some(class)) {
            choose_preferred_area(&mut evaluation, needed, preferred, holes)
        } else {
            choose_preferred_area(&mut rdna::seal::Evaluation::off(), needed, preferred, holes)
        };
        visit.check(AREA, 0, Outcome::Selector { taken: preserve, route: "preferred_color_area" }, None);
        return preserve;
    }
    choose_preferred_area(&mut rdna::seal::Evaluation::off(), needed, preferred, holes)
}

#[inline]
fn color_writer_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, unknown_writers: u64,
) -> bool {
    if unknown_writers == 0 {
        rdna::decide!(P, evaluation, "draw.color_pass.unknown_writer.bounded", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color_pass.unknown_writer.unbounded", false)
    }
}

#[inline]
fn color_writer_admission<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, unknown_writers: u64,
) -> bool {
    let known = color_writer_predicate(evaluation, unknown_writers);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.unknown_writer.consume", known)
}

fn what_if_color_writer(unknown_writers: u64, visit: &mut DrawVisit<'_>) {
    use rdna::seal::{Provenance, RowKey};
    let row = RowKey { family: "wifdraw", owner: "draw/color_pass.rs::Plan::open",
        check: "draw.color_pass.unknown_writer", part: "predicate part", prerequisite: "at least one LOAD slot" };
    // Only emptiness of the unresolved-writer set can change this guard.
    // Keep every LOAD slot fixed and vary whether a destination stays unknown.
    let mut probe = |class, count| {
        if let Some(mut evaluation) = visit.evaluation(row, "assume_writer_extents", class,
            Provenance::Premise { missing: "destination extents of command-entry unknown writers",
                preserved: "the current LOAD slots, their ranges and the command-entry writer prefix" },
            0, "color_load_writer")
        {
            color_writer_admission(&mut evaluation, count)
        } else {
            color_writer_admission(&mut rdna::seal::Evaluation::off(), count)
        }
    };
    let no_unknown_writers = probe("all_destinations_known", 0);
    let unknown_writer = probe("destination_still_unknown", unknown_writers);
    visit.guarded("preceding_writer_destination_extents", |visit| {
        visit.check(UNKNOWN_WRITER, 0, Outcome::Finite {
            encodings: 2, pass_bits: u64::from(no_unknown_writers) | (u64::from(unknown_writer) << 1),
        }, None);
    });
}

const DIAGNOSTIC_LOAD_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "draw/color_pass.rs::Plan::open", check: "draw.color_pass.diagnostic_load",
    part: "predicate part", prerequisite: "bound slot and strict LOAD result",
};
const DIAGNOSTIC_LOAD_SLOTS: [&str; 8] = [
    "slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7",
];

#[inline]
fn diagnostic_color_load<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clear: bool, unknown: bool, holes: &[Hole],
) -> bool {
    if clear {
        return rdna::decide!(P, evaluation, "draw.color_pass.diagnostic_load.clear", false);
    }
    if unknown || !color_load_proved::<false>(holes, 0, None, None) {
        rdna::decide!(P, evaluation, "draw.color_pass.diagnostic_load.diagnostic", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color_pass.diagnostic_load.proved", false)
    }
}

#[inline]
fn adopt_diagnostic_color_load<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clear: bool, unknown: bool, holes: &[Hole],
) -> bool {
    let diagnostic = diagnostic_color_load(evaluation, clear, unknown, holes);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.diagnostic_load.consume", diagnostic)
}

fn diagnostic_load<const REPORT: bool>(clear: bool, unknown: bool, holes: &[Hole], slot: u8, base: u64, visit: Option<&mut DrawVisit<'_>>) -> bool {
    if REPORT && let Some(visit) = visit {
        let diagnostic = if let Some(mut evaluation) = visit.evaluation(
            DIAGNOSTIC_LOAD_ROW, "observed_load_plan", DIAGNOSTIC_LOAD_SLOTS[slot as usize],
            rdna::seal::Provenance::Exact { facts: "bound slot, clear availability and current native LOAD proof" },
            0, "color_pass_load",
        ) {
            adopt_diagnostic_color_load(&mut evaluation, clear, unknown, holes)
        } else {
            adopt_diagnostic_color_load(&mut rdna::seal::Evaluation::off(), clear, unknown, holes)
        };
        visit.check(DIAGNOSTIC, slot, Outcome::Selector { taken: diagnostic, route: "color_load_diagnostic" }, Some(base));
        return diagnostic;
    }
    adopt_diagnostic_color_load(&mut rdna::seal::Evaluation::off(), clear, unknown, holes)
}

#[inline]
fn color_load_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, holes: &[Hole],
) -> bool {
    if holes.is_empty() {
        rdna::decide!(P, evaluation, "draw.color_pass.load.covered", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color_pass.load.uncovered", false)
    }
}

#[inline]
fn admit_color_load<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, holes: &[Hole],
) -> bool {
    let loaded = color_load_predicate(evaluation, holes);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.load.admission", loaded)
}

#[inline]
fn color_load_proved<const REPORT: bool>(holes: &[Hole], part: u8, base: Option<u64>, visit: Option<&mut DrawVisit<'_>>) -> bool {
    let proved = admit_color_load(&mut rdna::seal::Evaluation::off(), holes);
    if REPORT && let Some(visit) = visit {
        visit.check(LOAD, part, Outcome::Exact(proved), base);
    }
    proved
}

fn what_if_missing_color_writer(holes: &[Hole], part: u8, base: u64, visit: &mut DrawVisit<'_>) {
    // The writer output can cover every cell in the proved view, area and
    // layers, or can leave at least one hole. LOAD only inspects emptiness.
    // A pending store with known coverage is handled by the attachment ledger.
    let mut probe = |holes: &[Hole], class| {
        if let Some(mut evaluation) = visit.color_load_evaluation(part, class) {
            admit_color_load(&mut evaluation, holes)
        } else {
            color_load_proved::<false>(holes, 0, None, None)
        }
    };
    let covered = probe(&[], "all_cells_covered");
    let uncovered = probe(&holes[..1], "uncovered_cell");
    visit.check(LOAD, part, Outcome::Assumed {
        pass: covered, proof: "ordered_store_covers_same_attachment_cells",
    }, Some(base));
    visit.guarded("ordered_store_output_for_same_attachment_cells", |visit| {
        let pass_bits = u64::from(covered) | (u64::from(uncovered) << 1);
        visit.check(LOAD, part, Outcome::Finite { encodings: 2, pass_bits }, Some(base));
    });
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
        if !proved && holes.iter().all(|hole| hole.name == super::hole::READ_BEFORE_WRITE) {
            what_if_missing_color_writer(holes, part, read.surface.base, visit);
        }
    }
}

fn name_holes<const OBSERVE: bool>(cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, read: Read, holes: Vec<Hole>, mut evidence: Option<&mut super::allwhy::Evidence>, mut shadow: Option<(&mut DrawVisit<'_>, u8)>) {
    if cx.unrun.run_all() {
        let roots = super::image_roots(cx, read.surface.base, None);
        cx.unrun.taint_note(refusal::COLOR_LOAD_UNPROVEN, read.surface.base, &roots);
    }
    for h in holes {
        let reported = if OBSERVE {
            shadow.as_mut().map(|(visit, slot)| (&mut **visit, *slot))
        } else { None };
        let key = (h.addr, h.name.clone());
        let new = if let Some((visit, slot)) = reported {
            let new = if let Some(mut evaluation) = visit.color_hole_evaluation(slot) {
                admit_hole_name(&mut evaluation, named, key)
            } else {
                admit_hole_name(&mut rdna::seal::Evaluation::off(), named, key)
            };
            visit.check(HOLE_NAME, slot, Outcome::Selector { taken: new, route: "emit_attachment_hole" }, Some(h.addr));
            new
        } else {
            admit_hole_name(&mut rdna::seal::Evaluation::off(), named, key)
        };
        if new {
            if OBSERVE {
                evidence.as_deref_mut().expect("run-all evidence").emitted_attachment(&h);
            }
            cx.io.holes.hole(h);
        }
    }
}

#[inline]
fn first_hole_name<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    named: &mut BTreeSet<(u64, String)>, key: (u64, String),
) -> bool {
    if named.insert(key) {
        rdna::decide!(P, evaluation, "draw.color_pass.hole.first", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color_pass.hole.duplicate", false)
    }
}

#[inline]
fn admit_hole_name<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    named: &mut BTreeSet<(u64, String)>, key: (u64, String),
) -> bool {
    let first = first_hole_name(evaluation, named, key);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.hole.admission", first)
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn seal_color_load_fixtures() -> rdna::seal::WitnessBatch {
    use super::allwhy::what_if::Scope;
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut scope = Scope::seal_fixture();
    let mut visit = DrawVisit { at, scope: &mut scope };
    let read = [Hole::new(super::hole::READ_BEFORE_WRITE, 0x4000)];
    let needed = (0, 0, 4, 4);
    let preferred = (0, 0, 8, 8);
    assert!(prefer_area::<true>(needed, needed, &[read.to_vec()], Some(&mut visit)));
    assert!(prefer_area::<true>(needed, preferred, &[Vec::new(), Vec::new()], Some(&mut visit)));
    assert!(!prefer_area::<true>(needed, preferred, &[Vec::new(), read.to_vec()], Some(&mut visit)));
    for part in 0..16 {
        what_if_missing_color_writer(&read, part, read[0].addr, &mut visit);
    }
    for slot in 0..8 {
        let mut named = BTreeSet::new();
        for (addr, name, first) in [(0x4000, "coverage", true), (0x4000, "coverage", false),
            (0x5000, "coverage", true), (0x4000, "refill", true)] {
            let mut evaluation = visit.color_hole_evaluation(slot).unwrap();
            assert_eq!(admit_hole_name(&mut evaluation, &mut named, (addr, name.to_owned())), first);
        }
    }
    scope.take_sealed()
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
