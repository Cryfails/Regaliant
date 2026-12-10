//! Sample locations are part of a compatible depth subresource's layout.

use std::collections::HashMap;

use ash::vk;

use super::{Held, ImgStep};

pub const PATTERN_CHANGE: &str = "msaa_live_depth_pattern_change";

#[derive(Clone, Copy)]
pub enum ClearEvidence {
    Recorded,
    PendingFull,
    PendingUnproven,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Subresources {
    pub mip: u32,
    pub levels: u32,
    pub layer: u32,
    pub layers: u32,
}

impl Subresources {
    pub const WHOLE: Self = Self { mip: 0, levels: vk::REMAINING_MIP_LEVELS, layer: 0, layers: vk::REMAINING_ARRAY_LAYERS };

    pub fn of(range: vk::ImageSubresourceRange) -> Self {
        Self { mip: range.base_mip_level, levels: range.level_count, layer: range.base_array_layer, layers: range.layer_count }
    }

    pub fn vk(self, aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: self.mip, level_count: self.levels, base_array_layer: self.layer, layer_count: self.layers }
    }


}

/// A whole-aspect initialization that will be recorded before any reads of this range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Initialize {
    pub range: Subresources,
    pub aspects: vk::ImageAspectFlags,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Cell {
    locations: Option<Held>,
    live: vk::ImageAspectFlags,
    /// The last game clear of every depth sample, still available because no rendering has consumed it.
    depth_clear: Option<u32>,
}

#[derive(Clone, Copy)]
struct Layers {
    start: u32,
    end: u32,
    contents: Cell,
}

impl Layers {
    fn push(self, runs: &mut Vec<Self>) {
        if self.start == self.end {
            return;
        }
        if let Some(last) = runs.last_mut().filter(|r| r.end == self.start && r.contents == self.contents) {
            last.end = self.end;
        } else {
            runs.push(self);
        }
    }
}

struct Image {
    layers: u32,
    compatible: bool,
    /// The declared first pattern for a compatible image before it has had any depth writes.
    /// A full transfer clear in that state sets the same value in all samples.
    initial: Option<Held>,
    mips: Vec<Vec<Layers>>,
}

impl Image {
    fn normalize(&self, range: Subresources) -> Subresources {
        let levels = (self.mips.len() as u32).saturating_sub(range.mip).min(range.levels);
        let layers = self.layers.saturating_sub(range.layer).min(range.layers);
        Subresources { levels, layers, ..range }
    }

    fn runs(&self, range: Subresources) -> impl Iterator<Item = (u32, Layers)> + '_ {
        let range = self.normalize(range);
        (range.mip..range.mip + range.levels).flat_map(move |mip| {
            let runs = &self.mips[mip as usize];
            let first = runs.partition_point(|r| r.end <= range.layer);
            runs[first..].iter().take_while(move |r| r.start < range.layer + range.layers).map(move |r| {
                let start = r.start.max(range.layer);
                let end = r.end.min(range.layer + range.layers);
                (mip, Layers { start, end, ..*r })
            })
        })
    }

    fn change(&mut self, range: Subresources, mut apply: impl FnMut(&mut Cell)) {
        let range = self.normalize(range);
        if range.layers == 0 {
            return;
        }
        let end = range.layer + range.layers;
        for mip in range.mip..range.mip + range.levels {
            let runs = &mut self.mips[mip as usize];
            if runs.len() == 1 && range.layer == 0 && end == self.layers {
                apply(&mut runs[0].contents);
                continue;
            }
            let mut next = Vec::with_capacity(runs.len() + 2);
            for &r in runs.iter() {
                if r.end <= range.layer || end <= r.start {
                    r.push(&mut next);
                    continue;
                }
                let (lo, hi) = (r.start.max(range.layer), r.end.min(end));
                Layers { end: lo, ..r }.push(&mut next);
                let mut changed = Layers { start: lo, end: hi, ..r };
                apply(&mut changed.contents);
                changed.push(&mut next);
                Layers { start: hi, ..r }.push(&mut next);
            }
            *runs = next;
        }
    }
}

/// Both recorders move a whole image to a uniform actual layout, including both coupled aspects.
/// Keep content and sample history at subresource granularity and split that layout transition when necessary.
#[derive(Default)]
pub struct DepthLocations {
    images: HashMap<vk::Image, Image>,
}

impl DepthLocations {
    pub fn register(&mut self, image: vk::Image, range: Subresources, compatible: bool, initial: Option<Held>) {
        let layers = vec![Layers { start: 0, end: range.layers, contents: Cell::default() }];
        self.images.insert(image, Image { layers: range.layers, compatible, initial, mips: vec![layers; range.levels as usize] });
    }

    pub fn forget(&mut self, image: vk::Image) {
        self.images.remove(&image);
    }

    pub fn initial(&self, image: vk::Image) -> Option<Held> {
        self.images.get(&image)?.initial
    }

    pub fn copy_locations_offered(&self, image: vk::Image, caps: crate::gpu::native_pass::direct::device::Capabilities) -> bool {
        self.images.get(&image).is_none_or(|book| book.runs(Subresources::WHOLE).all(|(_, run)| {
            run.contents.live.is_empty() || run.contents.locations.is_none_or(|(count, grid, words)| {
                super::msaa::locations_offered(caps, count, grid, &words)
            })
        }))
    }

    /// VK_EXT_sample_locations: the depth aspect "must be cleared before rendering to it using different sample locations."
    /// A draw overwrite or DONT_CARE is no evidence of a depth clear. This query leaves the image and its history untouched.
    pub fn check(&self, image: vk::Image, range: Subresources, locations: Held, evidence: ClearEvidence) -> Result<Option<f32>, &'static str> {
        let Some(book) = self.images.get(&image) else { return Ok(None) };
        let mut clear = None;
        for (_, run) in book.runs(range) {
            let cell = run.contents;
            if !cell.live.contains(vk::ImageAspectFlags::DEPTH) || cell.locations == Some(locations) {
                continue;
            }
            let bits = match evidence {
                ClearEvidence::Recorded => cell.depth_clear.ok_or(PATTERN_CHANGE)?,
                ClearEvidence::PendingFull => continue,
                ClearEvidence::PendingUnproven => return Err(PATTERN_CHANGE),
            };
            if clear.is_some_and(|prior| prior != bits) {
                return Err(PATTERN_CHANGE);
            }
            clear = Some(bits);
        }
        Ok(clear.map(f32::from_bits))
    }

    /// Transfer/attachment clear or a proved copy has already been recorded when history is updated.
    pub fn cleared(&mut self, image: vk::Image, init: Initialize, depth: Option<f32>) {
        let Some(book) = self.images.get_mut(&image) else { return };
        let initial = book.initial;
        book.change(init.range, |cell| {
            cell.live |= init.aspects;
            if init.aspects.contains(vk::ImageAspectFlags::DEPTH) {
                cell.depth_clear = depth.map(f32::to_bits);
                cell.locations = cell.locations.or(initial);
            }
        });
    }

    pub fn rendered(&mut self, image: vk::Image, range: Subresources, locations: Held, written: vk::ImageAspectFlags) {
        let Some(book) = self.images.get_mut(&image) else { return };
        book.change(range, |cell| {
            cell.locations = Some(locations);
            cell.live |= written;
            cell.depth_clear = None;
        });
    }

    /// Full same-format Vulkan copies transfer every sample. The destination layout belongs to its own recorder state.
    pub fn copied(&mut self, src: vk::Image, dst: vk::Image, range: Subresources) {
        let Some(from) = self.images.get(&src) else { return };
        let runs: Vec<_> = from.runs(range).collect();
        let Some(to) = self.images.get_mut(&dst) else { return };
        for (mip, run) in runs {
            let range = Subresources { mip, levels: 1, layer: run.start, layers: run.end - run.start };
            to.change(range, |cell| {
                *cell = if run.contents.live.is_empty() { Cell::default() } else { run.contents };
            });
        }
    }

    /// Vulkan, Image Layout Transitions: "the transition preserves the contents of that range" with
    /// the actual old layout and the locations last used to render. A barrier applies to both aspects
    /// on a coupled image, so a live stencil plane prevents discarding a depth-only clear's range.
    pub fn steps(&self, image: vk::Image, aspect: vk::ImageAspectFlags, step: Option<ImgStep>, init: Option<Initialize>) -> Steps {
        let Some(step) = step else { return Steps::None };
        if self.images.is_empty() || !aspect.contains(vk::ImageAspectFlags::DEPTH) {
            return Steps::One(step);
        }
        let Some(book) = self.images.get(&image) else { return Steps::One(step) };
        if !book.compatible && init.is_none() {
            return Steps::One(step);
        }
        let mut out = Steps::None;
        for (mip, run) in book.runs(Subresources::WHOLE) {
            let mut push = |lo, hi, discard| {
                if lo == hi {
                    return;
                }
                let old = if discard { vk::ImageLayout::UNDEFINED } else { step.old };
                let locations = if book.compatible { run.contents.locations.or(book.initial) } else { None };
                out.push(ImgStep { old, locations, range: Subresources { mip, levels: 1, layer: lo, layers: hi - lo }, ..step });
            };
            let discard = init.filter(|i| i.aspects.contains(run.contents.live & aspect))
                .map(|i| book.normalize(i.range))
                .filter(|r| r.mip <= mip && mip < r.mip + r.levels);
            if let Some(r) = discard {
                let lo = r.layer.max(run.start);
                let hi = (r.layer + r.layers).min(run.end);
                if lo < hi {
                    push(run.start, lo, false);
                    push(lo, hi, true);
                    push(hi, run.end, false);
                    continue;
                }
            }
            push(run.start, run.end, false);
        }
        out
    }
}

/// No allocation for an ordinary barrier or a uniform depth range.
#[derive(Debug)]
pub enum Steps {
    None,
    One(ImgStep),
    Split(Vec<ImgStep>),
}

impl Steps {
    fn push(&mut self, step: ImgStep) {
        fn join(last: &mut ImgStep, step: ImgStep) -> bool {
            let r = last.range;
            if last.old != step.old || last.locations != step.locations {
                return false;
            }
            let next = step.range;
            if r.mip == next.mip && r.levels == next.levels && r.layer + r.layers == next.layer {
                last.range.layers += next.layers;
                true
            } else if r.mip + r.levels == next.mip && r.layer == next.layer && r.layers == next.layers {
                last.range.levels += next.levels;
                true
            } else {
                false
            }
        }
        match self {
            Self::None => *self = Self::One(step),
            Self::One(last) => {
                if !join(last, step) {
                    *self = Self::Split(vec![*last, step]);
                }
            }
            Self::Split(list) => {
                if !join(list.last_mut().expect("at least two steps"), step) {
                    list.push(step);
                }
            }
        }
    }

    pub fn append(self, out: &mut Vec<(vk::Image, vk::ImageAspectFlags, ImgStep)>, image: vk::Image, aspect: vk::ImageAspectFlags) {
        match self {
            Self::None => {}
            Self::One(s) => out.push((image, aspect, s)),
            Self::Split(list) => out.extend(list.into_iter().map(|s| (image, aspect, s))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;
    use vk::ImageLayout as Layout;

    const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
    const STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;
    const BOTH: vk::ImageAspectFlags = vk::ImageAspectFlags::from_raw(DEPTH.as_raw() | STENCIL.as_raw());

    fn range(mip: u32, levels: u32, layer: u32, layers: u32) -> Subresources {
        Subresources { mip, levels, layer, layers }
    }

    fn patterns() -> (Held, Held) {
        let standard = super::super::msaa::depth_pattern(4, &super::super::msaa::Locations::Standard).unwrap();
        let mut custom = standard;
        custom.2.swap(0, 1);
        (standard, custom)
    }

    fn step(old: Layout, new: Layout) -> ImgStep {
        ImgStep { old, new, after_write: true, locations: None, range: Subresources::WHOLE }
    }

    fn barriers(book: &DepthLocations, image: vk::Image, aspects: vk::ImageAspectFlags, step: ImgStep, init: Option<Initialize>) -> Vec<ImgStep> {
        let mut list = Vec::new();
        book.steps(image, aspects, Some(step), init).append(&mut list, image, aspects);
        list.into_iter().map(|(_, _, barrier)| barrier).collect()
    }

    #[test]
    fn a_depth_clear_orders_the_pass_and_keeps_live_stencil_in_both_pattern_orders() {
        use super::super::{ImageIntent, ImgState};
        use super::super::super::seam::Use;

        let (standard, custom) = patterns();
        let image = vk::Image::from_raw(101);
        let whole = range(0, 1, 0, 1);
        let attachment = Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        for (old, new) in [(standard, custom), (custom, standard)] {
            let mut book = DepthLocations::default();
            book.register(image, whole, true, Some(old));
            assert_eq!(book.check(image, whole, old, ClearEvidence::Recorded), Ok(None));
            book.rendered(image, whole, old, BOTH);
            assert_eq!(book.check(image, whole, new, ClearEvidence::Recorded), Err(PATTERN_CHANGE));
            assert_eq!(book.check(image, whole, new, ClearEvidence::PendingUnproven), Err(PATTERN_CHANGE));
            assert_eq!(book.check(image, whole, new, ClearEvidence::PendingFull), Ok(None));

            let use_depth = Use::Depth { write: true };
            let prior = ImgState { layout: attachment, last: Some(use_depth) };
            let (step, _) = ImageIntent::AttachmentClear.step(Some(prior), use_depth, BOTH);
            let init = Initialize { range: whole, aspects: DEPTH };
            let transition = step.unwrap();
            assert_eq!(barriers(&book, image, BOTH, transition, Some(init)), [ImgStep { locations: Some(old), range: whole, ..transition }]);

            book.cleared(image, init, Some(0.25));
            assert_eq!(book.check(image, whole, new, ClearEvidence::Recorded), Ok(Some(0.25)));
            assert_eq!(book.check(image, whole, new, ClearEvidence::PendingUnproven), Err(PATTERN_CHANGE));
            let read = ImgStep { new: Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, ..transition };
            assert_eq!(barriers(&book, image, BOTH, read, None), [ImgStep { locations: Some(old), range: whole, ..read }]);
            book.rendered(image, whole, new, DEPTH);
            assert_eq!(barriers(&book, image, BOTH, read, None), [ImgStep { locations: Some(new), range: whole, ..read }]);
            assert_eq!(book.check(image, whole, old, ClearEvidence::Recorded), Err(PATTERN_CHANGE));
        }
    }

    #[test]
    fn full_initialization_can_discard_and_a_full_overwrite_does_not_prove_a_pattern_change() {
        let (old, new) = patterns();
        let image = vk::Image::from_raw(102);
        let whole = range(0, 1, 0, 1);
        let mut book = DepthLocations::default();
        book.register(image, whole, true, Some(old));
        let fresh = step(Layout::UNDEFINED, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        assert_eq!(barriers(&book, image, DEPTH, fresh, None)[0].old, Layout::UNDEFINED);
        book.rendered(image, whole, old, DEPTH);
        let clear = step(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, Layout::TRANSFER_DST_OPTIMAL);
        let init = Initialize { range: whole, aspects: DEPTH };
        assert_eq!(barriers(&book, image, DEPTH, clear, Some(init))[0].old, Layout::UNDEFINED);
        book.cleared(image, init, None);
        assert_eq!(book.check(image, whole, old, ClearEvidence::Recorded), Ok(None));
        assert_eq!(book.check(image, whole, new, ClearEvidence::Recorded), Err(PATTERN_CHANGE));
        book.cleared(image, init, Some(0.75));
        assert_eq!(book.check(image, whole, new, ClearEvidence::Recorded), Ok(Some(0.75)));
    }

    #[test]
    fn mixed_mips_and_layers_batch_equal_ranges_and_only_discard_initialized_planes() {
        let (standard, custom) = patterns();
        let image = vk::Image::from_raw(103);
        let mut book = DepthLocations::default();
        book.register(image, range(0, 2, 0, 4), true, Some(standard));
        book.rendered(image, range(0, 1, 0, 2), standard, BOTH);
        book.rendered(image, range(0, 1, 2, 1), custom, DEPTH);
        book.rendered(image, range(1, 1, 0, 4), custom, BOTH);
        let move_image = step(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, Layout::TRANSFER_DST_OPTIMAL);
        let init = Initialize { range: range(0, 1, 1, 2), aspects: DEPTH };
        let actual: Vec<_> = barriers(&book, image, BOTH, move_image, Some(init)).into_iter().map(|s| (s.range, s.locations, s.old)).collect();
        assert_eq!(actual, [
            (range(0, 1, 0, 2), Some(standard), move_image.old),
            (range(0, 1, 2, 1), Some(custom), Layout::UNDEFINED),
            (range(0, 1, 3, 1), Some(standard), move_image.old),
            (range(1, 1, 0, 4), Some(custom), move_image.old),
        ]);
        book.cleared(image, init, Some(0.25));
        assert_eq!(book.check(image, range(0, 1, 1, 1), custom, ClearEvidence::Recorded), Ok(Some(0.25)));
        assert_eq!(book.check(image, range(0, 1, 0, 1), custom, ClearEvidence::Recorded), Err(PATTERN_CHANGE));
        assert_eq!(book.check(image, range(1, 1, 0, 4), standard, ClearEvidence::Recorded), Err(PATTERN_CHANGE));
        assert_eq!(book.check(image, range(0, 1, 3, 1), custom, ClearEvidence::Recorded), Ok(None));
    }

    #[test]
    fn a_replacement_keeps_only_copied_history_and_its_own_layout() {
        let (standard, custom) = patterns();
        let old = vk::Image::from_raw(104);
        let new = vk::Image::from_raw(105);
        let mut book = DepthLocations::default();
        let copied = range(0, 1, 0, 2);
        let grown = range(0, 1, 0, 3);
        book.register(old, copied, false, None);
        book.rendered(old, range(0, 1, 0, 1), standard, BOTH);
        book.register(new, grown, true, Some(custom));
        book.copied(old, new, copied);
        book.forget(old);
        let transition = step(Layout::TRANSFER_DST_OPTIMAL, Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        assert_eq!(barriers(&book, new, BOTH, transition, None), [
            ImgStep { locations: Some(standard), range: range(0, 1, 0, 1), ..transition },
            ImgStep { locations: Some(custom), range: range(0, 1, 1, 2), ..transition },
        ]);
        assert_eq!(book.check(new, range(0, 1, 0, 1), custom, ClearEvidence::Recorded), Err(PATTERN_CHANGE));
        assert_eq!(book.check(new, range(0, 1, 1, 2), custom, ClearEvidence::Recorded), Ok(None));
        assert_eq!(book.check(old, copied, custom, ClearEvidence::Recorded), Ok(None));
    }

    #[test]
    fn one_sample_depth_color_and_unflagged_standard_transitions_are_unchanged() {
        let (standard, _) = patterns();
        let flagged = vk::Image::from_raw(106);
        let plain = vk::Image::from_raw(107);
        let untracked = vk::Image::from_raw(108);
        let mut book = DepthLocations::default();
        book.register(flagged, range(0, 1, 0, 1), true, Some(standard));
        book.register(plain, range(0, 1, 0, 1), false, None);
        book.rendered(plain, range(0, 1, 0, 1), standard, DEPTH);
        let transition = step(Layout::TRANSFER_DST_OPTIMAL, Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        assert_eq!(barriers(&book, plain, DEPTH, transition, None), [transition]);
        assert_eq!(barriers(&book, untracked, DEPTH, transition, None), [transition]);
        let color = step(Layout::TRANSFER_DST_OPTIMAL, Layout::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(barriers(&book, untracked, vk::ImageAspectFlags::COLOR, color, None), [color]);
    }
}
