//! Colour load policy shared by raster and fixed-function resolve.

use super::{At, ColorLoad, Ctx, Hole, ImageUse, Surface, Targets, color_cover::Overwrite, refusal};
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
    /// The level of the surface's image the draw renders to (CB_COLORn_VIEW.MIP_LEVEL): `surface.extent` is that level's.
    pub level: u32,
    pub layers: (u32, u32),
    pub samples: u32,
}

/// The colour attachment uses of an image the draw also samples or stores to on other cells (`Group::shared`) hold the image in GENERAL
/// (`ImageUse::shared`): the one use of that image in the batch, so its sampled view in GENERAL and its attachment agree.
///
/// `looped` are the images among them whose draws read the cell the attachment renders into on a device without `unifiedImageLayouts`
/// (`Capabilities::feedback_loop_optimal`): their one use holds the image in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT instead (`ImageUse::loop_optimal`).
pub(super) fn share(uses: &mut [ImageUse], shared: &[ash::vk::Image], looped: &[ash::vk::Image]) {
    if shared.is_empty() {
        return;
    }
    for u in uses.iter_mut().filter(|u| u.usage == super::Use::Color && shared.contains(&u.image)) {
        *u = if looped.contains(&u.image) { u.shared().loop_optimal() } else { u.shared() };
    }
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
        Some(ImageUse::color_level(surface.image, target.mip, (target.first_layer(), target.layers_of(layers)))))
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
        Self::open_with_load_check::<OBSERVE>(cx, named, reads, clears, needed, preferred, evidence, shadow,
            diagnostic_load::<OBSERVE>)
    }

    /// `open`, for a draw whose proof says which uncleared slots it overwrites whole (`color_cover::prove`): those take
    /// `ColorLoad::DontCare`. `Overwrite::NONE` is `open` exactly.
    pub(super) fn open_proved<const OBSERVE: bool>(
        cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, reads: &[Option<Read>],
        clears: &[Option<[u32; 4]>], needed: CoverRect, preferred: CoverRect, overwrite: Overwrite,
        evidence: Option<&mut super::allwhy::Evidence>,
        shadow: Option<&mut DrawVisit<'_>>,
    ) -> Result<Self, &'static str> {
        Self::open_with_overwrite::<OBSERVE>(cx, named, reads, clears, needed, preferred, overwrite, evidence, shadow,
            diagnostic_load::<OBSERVE>)
    }

    pub(super) fn open_with_load_check<const OBSERVE: bool>(
        cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, reads: &[Option<Read>],
        clears: &[Option<[u32; 4]>], needed: CoverRect, preferred: CoverRect,
        evidence: Option<&mut super::allwhy::Evidence>,
        shadow: Option<&mut DrawVisit<'_>>,
        check_load: impl FnMut(bool, bool, &[Hole], u8, u64, Option<&AttachmentRead>, Option<&mut DrawVisit<'_>>) -> bool,
    ) -> Result<Self, &'static str> {
        Self::open_with_overwrite::<OBSERVE>(cx, named, reads, clears, needed, preferred, Overwrite::NONE, evidence, shadow, check_load)
    }

    fn open_with_overwrite<const OBSERVE: bool>(
        cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, reads: &[Option<Read>],
        clears: &[Option<[u32; 4]>], needed: CoverRect, preferred: CoverRect, overwrite: Overwrite,
        mut evidence: Option<&mut super::allwhy::Evidence>,
        mut shadow: Option<&mut DrawVisit<'_>>,
        mut check_load: impl FnMut(bool, bool, &[Hole], u8, u64, Option<&AttachmentRead>, Option<&mut DrawVisit<'_>>) -> bool,
    ) -> Result<Self, &'static str> {
        // A slot the draw is proved to overwrite whole, with no game clear (a clear always wins), whose area lies inside the
        // proved cover: it reads nothing, so it has no load to prove. Any other slot keeps today's decision.
        // When the cover does not hold the preferred (wider) area and the slot's old contents are fully proved there, the load
        // stays: DONT_CARE would narrow the instance to the needed area and end the sharing of one pass between scissors.
        let candidate: [bool; 8] = std::array::from_fn(|i| {
            overwrite.has(i) && clears.get(i).is_some_and(Option::is_none) && reads.get(i).is_some_and(Option::is_some) && overwrite.holds(needed)
        });
        let dont_care: [bool; 8] = if candidate.contains(&true) {
            let all: [Option<Read>; 8] = std::array::from_fn(|i| {
                reads.get(i).copied().flatten().filter(|_| clears.get(i).is_some_and(Option::is_none))
            });
            let held = overwrite.holds(preferred);
            let proved_wide = if held { Vec::new() } else { cx.images.color_pass_holes(&all[..reads.len()], preferred) };
            std::array::from_fn(|i| candidate[i] && (held || proved_wide.get(i).is_some_and(|holes| !holes.is_empty())))
        } else {
            [false; 8]
        };
        // The area the loaded slots prefer may be wider than the cover: a DONT_CARE slot is proved for the needed area only.
        let preferred = if dont_care.iter().any(|&d| d) && !overwrite.holds(preferred) { needed } else { preferred };
        let loads: [Option<Read>; 8] = std::array::from_fn(|i| {
            reads.get(i).copied().flatten().filter(|_| clears[i].is_none() && !dont_care[i])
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
            !load_writers_known::<OBSERVE>(writers, shadow.as_deref_mut())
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
        // WhatIf: the command's executed-write view at its read position (absent in every other replay).
        let writers = if OBSERVE { shadow.as_deref().and_then(|visit| visit.scope.attachment_writers.clone()) } else { None };
        let mut colors = Vec::with_capacity(reads.len());
        for (slot, ((read, clear), holes)) in reads.iter().zip(clears).zip(holes).enumerate() {
            let Some(read) = read else {
                colors.push(None);
                continue;
            };
            if dont_care[slot] {
                if OBSERVE && let Some(visit) = shadow.as_deref_mut() {
                    report_diagnostic_load(visit, slot as u8, read.surface.base, false);
                }
                colors.push(Some((read.surface.view, ColorLoad::DontCare)));
                continue;
            }
            if OBSERVE && clear.is_none() && cx.unrun.run_all()
                && cx.images.replay_map_order_unproven(read.surface.base, Some(read.surface.image))
            {
                cx.unrun.taint_note(crate::gpu::native_frame::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN, read.surface.base, &[]);
            }
            if OBSERVE && clear.is_none() {
                let evidence = evidence.as_deref_mut().expect("run-all evidence");
                for layer in read.layers.0..read.layers.0.saturating_add(read.layers.1) {
                    cx.images.observe_attachment_history(&read.surface, read.level, layer, area, evidence);
                }
                if unknown {
                    evidence.dependency(refusal::UNRUN_WRITER_READ, cx.unrun.unknown_roots());
                }
                for hole in &holes {
                    evidence.attachment_hole(hole);
                    evidence.caused_by(refusal::COLOR_LOAD_UNPROVEN, &hole.name);
                }
            }
            // A LOAD reads the attachment's cells: ask the log for their producer. A CLEAR reads nothing.
            let mut game = super::allwhy::what_if::game_memory::Tally::default();
            let writer = writers.as_ref().filter(|_| OBSERVE && clear.is_none()).map(|view| {
                super::allwhy::what_if::wifdraw::attach_t::attachment_writer(view, &cx.images.attachment_cells(&read.surface, read.layers), &mut game)
            });
            // The LOAD's cells no executed command wrote are the game's own memory: one counted line of the command.
            if let Some(visit) = shadow.as_deref_mut() {
                visit.scope.game_memory.add(Some(visit.at), &game);
            }
            // fixm3b1b: the same answer is the T input of the command's clean-inputs decision.
            if let (Some(writer), Some(visit)) = (writer.as_ref(), shadow.as_deref_mut()) {
                visit.scope.command_load_writers.push(writer.clone());
            }
            let load = if check_load(clear.is_some(), unknown, &holes, slot as u8,
                read.surface.base, writer.as_ref(), shadow.as_deref_mut())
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

#[inline]
fn load_writers_known<const OBSERVE: bool>(writers: u64, visit: Option<&mut DrawVisit<'_>>) -> bool {
    use rdna::seal::{Provenance, RowKey};
    const ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: "draw/color_pass.rs::Plan::open",
        check: "draw.color_pass.unknown_writer", part: "predicate part", prerequisite: "at least one LOAD slot" };
    if OBSERVE && let Some(visit) = visit {
        let known = if let Some(mut evaluation) = visit.evaluation(ROW, "command_entry_writer_book", "load_writers",
            Provenance::Exact { facts: "unknown refused-writer count in the actual command-entry book" },
            0, "color_load_writer")
        {
            color_writer_admission(&mut evaluation, writers)
        } else {
            color_writer_admission(&mut rdna::seal::Evaluation::off(), writers)
        };
        visit.check(UNKNOWN_WRITER, 0, Outcome::Exact(known), Some(writers));
        return known;
    }
    color_writer_admission(&mut rdna::seal::Evaluation::off(), writers)
}

pub(super) const DIAGNOSTIC_LOAD_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "draw/color_pass.rs::Plan::open", check: "draw.color_pass.diagnostic_load",
    part: "predicate part", prerequisite: "bound slot and strict LOAD result",
};
const DIAGNOSTIC_LOAD_SLOTS: [&str; 8] = [
    "slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7",
];

#[inline]
fn diagnostic_color_load<P: rdna::seal::EvaluationPolicy, const RESOLVE: bool>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clear: bool, unknown: bool, holes: &[Hole],
) -> bool {
    // VkAttachmentLoadOp: LOAD preserves "the previous contents of the image
    // within the render area". CLEAR sets that area "to a uniform value".
    if clear {
        if RESOLVE {
            return rdna::decide!(P, evaluation, "draw.resolve.source_load_plan.game_clear", false);
        }
        return rdna::decide!(P, evaluation, "draw.color_pass.diagnostic_load.clear", false);
    }
    if unknown || !color_load_proved::<false>(holes, 0, None, None) {
        if RESOLVE {
            return rdna::decide!(P, evaluation, "draw.resolve.source_load_plan.diagnostic_clear", true);
        }
        rdna::decide!(P, evaluation, "draw.color_pass.diagnostic_load.diagnostic", true)
    } else {
        if RESOLVE {
            return rdna::decide!(P, evaluation, "draw.resolve.source_load_plan.load", false);
        }
        rdna::decide!(P, evaluation, "draw.color_pass.diagnostic_load.proved", false)
    }
}

#[inline]
fn adopt_diagnostic_color_load<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clear: bool, unknown: bool, holes: &[Hole],
) -> bool {
    let diagnostic = diagnostic_color_load::<P, false>(evaluation, clear, unknown, holes);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.diagnostic_load.consume", diagnostic)
}

#[inline]
pub(super) fn adopt_resolve_load<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clear: bool, unknown: bool, holes: &[Hole],
) -> bool {
    let diagnostic = diagnostic_color_load::<P, true>(evaluation, clear, unknown, holes);
    rdna::consume_decision!(P, evaluation, "draw.resolve.source_load_plan.consume", diagnostic)
}

/// A LOAD slot's producer in the executed-write log, or the named attribution refusal.
pub(super) type AttachmentRead = Result<super::allwhy::what_if::wifdraw::attach_t::AttachmentWriter, &'static str>;

/// The T evaluation of a load decision when its cells have one known producer; the refusal is reported.
pub(super) fn attachment_evaluation<'a>(
    visit: &'a mut DrawVisit<'_>, row: rdna::seal::RowKey<'static>, writer: Option<&AttachmentRead>, slot: u8, base: u64,
    specialization: &'static str,
) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    use super::allwhy::what_if::wifdraw::attach_t::{ATTACHMENT_CLASS, ATTACHMENT_SCENARIO};
    match writer? {
        Ok(writer) => visit.resource_evaluation(row, ATTACHMENT_SCENARIO, ATTACHMENT_CLASS, writer.provenance.clone(),
            writer.generation, 0, specialization),
        Err(why) => {
            visit.check(DIAGNOSTIC, slot, Outcome::Unresolved(why), Some(base));
            None
        }
    }
}

pub(super) fn report_diagnostic_load(visit: &mut DrawVisit<'_>, slot: u8, base: u64, diagnostic: bool) {
    visit.check(DIAGNOSTIC, slot, Outcome::Selector { taken: diagnostic, route: "color_load_diagnostic" }, Some(base));
}

fn diagnostic_load<const REPORT: bool>(clear: bool, unknown: bool, holes: &[Hole], slot: u8, base: u64,
    writer: Option<&AttachmentRead>, visit: Option<&mut DrawVisit<'_>>,
) -> bool {
    if REPORT && let Some(visit) = visit {
        let diagnostic = if let Some(mut evaluation) = attachment_evaluation(visit, DIAGNOSTIC_LOAD_ROW, writer, slot, base, "color_pass_load") {
            adopt_diagnostic_color_load(&mut evaluation, clear, unknown, holes)
        } else if let Some(mut evaluation) = visit.evaluation(
            DIAGNOSTIC_LOAD_ROW, "observed_load_plan", DIAGNOSTIC_LOAD_SLOTS[slot as usize],
            rdna::seal::Provenance::Exact { facts: "bound slot, clear availability and current native LOAD proof" },
            0, "color_pass_load",
        ) {
            adopt_diagnostic_color_load(&mut evaluation, clear, unknown, holes)
        } else {
            adopt_diagnostic_color_load(&mut rdna::seal::Evaluation::off(), clear, unknown, holes)
        };
        report_diagnostic_load(visit, slot, base, diagnostic);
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
        cx.images.what_if_color_attachment(&read.surface, read.level, read.layers, area, part, visit);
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
