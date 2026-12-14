//! Depth-comparing samples in a compute dispatch: the comparing form of a sampler resource.
//!
//! A program that samples an image with a depth comparison (`image_sample_c*`, `image_gather4_c*`) has, for the S# it samples with, a
//! second binding of the lowering (`BindingKind::CompareSampler`, the recipe row `compare_sampler`; in the bindless form the second
//! dword of the sampler's bind row and the second half of each pair row). The dispatch binds there a sampler made with Vulkan
//! `compareEnable` and the S# DEPTH_COMPARE_FUNC as `compareOp` (`ImageStore::sampler_compare(S#, true, ..)`, the form `draw.rs` makes
//! with `StageIo::build`), next to a view that can be depth-compared (the draw lane's checks):
//!
//! * RDNA2 ISA 8.2.7, Table 46 (S# DEPTH_COMPARE_FUNC, word 0 bits 14:12) and Mesa `gfx10-rsrc.json` `SQ_IMG_SAMP_WORD0`: 0 never,
//!   1 less, 2 equal, 3 less or equal, 4 greater, 5 not equal, 6 greater or equal, 7 always; `rres_sampler::create_info` maps every
//!   value to its `VkCompareOp`, and the sampler is made with it whole (this file adds no mapping).
//! * Vulkan, textures chapter, "Depth Compare Operation": a sampler with `compareEnable` is used with `OpImage*Dref*`, and "Sampling
//!   and depth comparison": the image view's format features must contain `VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT`
//!   (VUID-vkCmdDispatch-None-06479); the Dref instructions "must not consume an image whose Dim is 3D"
//!   (VUID-StandaloneSpirv-OpImage-04777) and a multisampled image is no image of them (SPIR-V `OpImageSampleDref*Lod`): a T# TYPE
//!   other than 2D, cube and 2D array (RDNA2 ISA Table 45: 9, 11, 13) is no image of a comparison.
//! * The comparison result is one value: the T# DST_SEL_X must select R (`4`), as the draw lane requires.
//!
//! Cost: one pass over the plan's image instructions per program at analysis (cached with the analysis, `Analysed::compare_pairs`);
//! per dispatch one cached sampler lookup per row of a comparing S# (`ImageStore::sampler_compare`, a map hit after the first) and, for each
//! compare pair, a few compares on the T# word 3 and the surface, plus one cached format-property answer per format. The GPU does
//! nothing beyond the comparison sample.
//!
//! GPU-written descriptors need a versioned pair and an exact selected image.
//! The legacy single-slot resolver continues to refuse those dispatches.

use super::*;
use crate::gpu::native_frame::draw::{compare_view_type, refusal as draw_refusal};
use crate::gpu::native_pass::rres_sampler;
use super::super::images::minmax::SampleForms;
use super::super::resource::{
    Access, Backing, Blocker, ClearValue, Comparison, Content, DescriptorTables, Evidence, ImageId,
    Operation, Producer, Region, Resource, ResourceHistory, ResourceVersion, SamplerPair, TableChange,
    TableVersion,
};
pub(super) use crate::gpu::native_pass::rres_sampler::SampleUses;
use std::collections::HashMap;

/// The lowering's name of the comparing binding of a sampler (`recipe::dispatch_slots`).
pub(super) const SLOT: &str = "compare_sampler";
/// The S# of a comparing row is one a shader of the frame wrote: the resolver's jobs look up the plain form only.
pub(super) const GPU_RESOLVED: &str = "compare_sampler_gpu_resolved";
/// The image of a compare pair is one a shader of the frame wrote (or is not bound): its format cannot be checked on the CPU.
pub(super) const VIEW_UNRESOLVED: &str = "compare_sampler_view_unresolved";
/// The image of a compare pair is also stored to by the dispatch (a storage view is no depth-compare view).
pub(super) const IMAGE_WRITTEN: &str = "compare_sampler_image_written";

/// The (image, sampler) resource pairs of the depth-comparing samples of a plan, given each image instruction's name by its pc
/// (`images::is_compare_sample`: the modifier `c` of a sample or gather). Sorted, each pair once. A plain sample pairs nothing here.
pub(super) fn pairs_of<S>(inst_res: &HashMap<u32, (usize, Option<usize>), S>, name_of: impl Fn(u32) -> Option<&'static str>) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize)> = inst_res
        .iter()
        .filter_map(|(&pc, &(img, smp))| {
            let smp = smp?;
            name_of(pc).filter(|n| crate::gpu::native_frame::images::is_compare_sample(n)).map(|_| (img, smp))
        })
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

/// The instruction scan of a decoded program for the proofs of the S# bits: one entry per sampling instruction, (image res, sampler res, how it
/// uses the sampler `SampleForms`). Made once per program with the analysis; the same classification `draw::StageIo::build` makes.
pub(super) fn sample_forms(insts: &[rdna::Inst], plan: &Plan) -> Vec<(usize, usize, SampleForms)> {
    let mut out: Vec<_> = plan.inst_res.iter().filter_map(|(pc, &(img, smp))| {
        let smp = smp?;
        let ins = insts.binary_search_by_key(pc, |i| i.pc).ok().map(|k| &insts[k]);
        let mut forms = SampleForms::default();
        forms.add(ins.and_then(|i| i.name()), ins.map_or(u32::MAX, |i| i.mimg_dim()));
        Some((img, smp, forms))
    }).collect();
    out.sort_by_key(|&(img, smp, _)| (img, smp));
    out
}

/// [`pairs_of`] over a decoded program (the form `draw::StageIo::build` uses: the plan's `inst_res` and the instruction's name).
pub(in crate::gpu::native_frame) fn compare_pairs(insts: &[rdna::Inst], plan: &Plan) -> Vec<(usize, usize)> {
    pairs_of(&plan.inst_res, |pc| insts.binary_search_by_key(&pc, |i| i.pc).ok().and_then(|k| insts[k].name()))
}

fn is_compare_row(row: &ResSlot) -> bool {
    row.unsupported == Some(SLOT)
}

pub(super) fn has_compare_row(slots: &ComputeSlots, res: usize) -> bool {
    slots.res.iter().any(|s| s.res as usize == res && is_compare_row(s))
}

/// Why the dispatch cannot fill the rows of resource `res`, or None. The first row's own name stands as it did (`image_alt`, ...); a
/// comparing row of a sampler no compare pair names stays refused by its name (`compare_sampler`), the first row or a later one.
pub(super) fn unsupported(slots: &ComputeSlots, res: usize, pairs: &[(usize, usize)]) -> Option<&'static str> {
    let paired = pairs.iter().any(|&(_, smp)| smp == res);
    let mut rows = slots.res.iter().filter(|s| s.res as usize == res);
    let first = rows.next()?;
    match first.unsupported {
        Some(SLOT) if paired => {}
        Some(name) => return Some(name),
        None => {}
    }
    for row in rows {
        if !paired && is_compare_row(row) {
            return Some(SLOT);
        }
        // A stray alternate cannot turn a fixed declaration into a pair. Paired
        // programs validate both rows against the actual declarations in run().
        if row.unsupported == Some("image_alt") && first.spec != super::RUNTIME_IMAGE {
            return Some("image_alt");
        }
    }
    None
}

/// Why a sampler resource whose S# a shader of the frame wrote cannot be bound: it has a comparing row.
pub(super) fn gpu_refusal(slots: &ComputeSlots, res: usize) -> Option<&'static str> {
    has_compare_row(slots, res).then_some(GPU_RESOLVED)
}

/// Publish both forms in one table version. The caller supplies the ordered
/// owner operation and retains the resources until the version is retired.
#[allow(dead_code)] // I and T use this after reserving both slots.
pub(in crate::gpu::native_frame) fn publish_samplers(
    tables: &mut dyn DescriptorTables, owner: Operation, pair: SamplerPair,
) -> Result<TableVersion, &'static str> {
    pair.keys()?;
    tables.publish_changes(owner, &[TableChange::Samplers(pair)])
}

/// Resolve a row from a pinned publication. I supplies the image and sampler
/// proven by the GPU lookup. A sampler key match alone cannot establish which
/// view, swizzle or incarnation the comparison was prepared for.
#[allow(dead_code)] // I uses this with its guarded resolver.
pub(in crate::gpu::native_frame) fn selected_sampler(
    pair: &SamplerPair,
    selected_key: Key,
    image: ImageId,
    view: Surface,
    mapping: [vk::ComponentSwizzle; 4],
) -> Result<Comparison, &'static str> {
    let [ordinary, comparing] = pair.keys()?;
    if (image, view, mapping) != (pair.image, pair.view, pair.mapping) {
        return Err(VIEW_UNRESOLVED);
    }
    if selected_key == ordinary {
        return Ok(Comparison::Native(pair.ordinary));
    }
    if selected_key == comparing {
        return Ok(pair.comparison);
    }
    Err("desc_gpu_sampler_unregistered")
}

/// Collect the current depth producers for one whole mip of a reachable comparison view.
/// I supplies the view's complete layer range and backing and collects J's dependencies
/// before issue. If S cannot eliminate the image read from the prepared shader, this
/// check is required even when a saved dispatch with the same shader skipped the gather.
pub(in crate::gpu::native_frame) fn require_depth_contents(
    history: &dyn ResourceHistory,
    request: Region,
    runs: &[Backing],
    consumer: Operation,
    collect: &mut dyn FnMut(Region, &ResourceVersion) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    let Resource::Image { id, surface, span } = request.resource else {
        return Err(VIEW_UNRESOLVED);
    };
    if surface.aspect != vk::ImageAspectFlags::DEPTH
        || surface.image == vk::Image::null()
        || surface.view == vk::ImageView::null()
        || span.base != surface.base
        || span.lo != span.hi
        || span.count == 0
        || span.first.checked_add(span.count).is_none()
        || request.rect.is_some()
        || request.z.is_some()
        || request.samples.is_some()
        || history.identity(surface)? != id
    {
        return Err(VIEW_UNRESOLVED);
    }
    let layout = history.layout(id, surface.aspect)?;
    if span.first + span.count > layout.layers
        || span.lo as usize >= layout.layout.mips.len()
        || layout.samples != 1
    {
        return Err(VIEW_UNRESOLVED);
    }
    super::super::resource::checked_end(request.bytes)?;
    let mut seen = false;
    let access = Access::Gpu { op: consumer, usage: super::super::issue::seam::Use::Read };
    history.inspect(request, runs, access, &mut |piece, evidence| {
        let version = active_depth_version(id, surface, evidence)?;
        collect(piece, version)?;
        seen = true;
        Ok(())
    })?;
    if !seen {
        return Err(VIEW_UNRESOLVED);
    }
    Ok(())
}

/// Mark the actual comparison views after snapshot preparation. Plain
/// sampled views of the same depth allocation still use their own span.
pub(super) fn is_depth_read(resource: usize, surface: Surface, pairs: &[(usize, usize)]) -> bool {
    surface.aspect == vk::ImageAspectFlags::DEPTH && pairs.iter().any(|&(image, _)| image == resource)
}

pub(in crate::gpu::native_frame) fn active_depth_version(
    image: ImageId,
    view: Surface,
    evidence: Evidence<'_>,
) -> Result<&ResourceVersion, &'static str> {
    let version = match evidence {
        Evidence::Version(version) => version,
        Evidence::Missing(why) => return Err(why),
        Evidence::Blocked(Blocker::Skipped { why, .. }) => return Err(why),
        Evidence::Blocked(Blocker::Possible(blocker)) => return Err(blocker.why),
    };
    match version.content {
        Content::Unknown(why) => return Err(why),
        Content::Native | Content::Plain | Content::Clear(ClearValue::Depth(_)) => (),
        _ => return Err(VIEW_UNRESOLVED),
    }
    if matches!(version.producer, Producer::Gpu { .. })
        && matches!(version.region.resource, Resource::Image { id, surface, .. }
            if id == image && surface.image == view.image && surface.format == view.format
                && surface.aspect == vk::ImageAspectFlags::DEPTH)
    {
        return Ok(version);
    }
    Err(VIEW_UNRESOLVED)
}

/// One binding of a sampler resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Row {
    pub binding: u32,
    /// The comparing form of the S#.
    pub compare: bool,
}

/// The bindings of sampler resource `res`, in the store's order: one for the plain form, one for the comparing form, or both.
pub(super) fn sampler_rows(slots: &ComputeSlots, res: usize) -> Vec<Row> {
    slots.res.iter().filter(|s| s.res as usize == res).map(|s| Row { binding: s.binding, compare: is_compare_row(s) }).collect()
}

/// Whether the decode of the S# `words` reads what a dispatch proves of its images (`rres_sampler::reads_uses`: a z filter apart from the xy
/// request, a secondary LOD bias). Cost: a few word tests.
pub(super) fn reads_uses(words: [u32; 4]) -> bool {
    rres_sampler::reads_uses(words)
}

/// What a dispatch proves of the views the sampler resource `res` samples, for the decode of its S# (`SampleUses`; only the two
/// fields the decode reads of them, `non_volume` and `perf_mod`; the border mapping is the caller's). Every use of the sampler is an image
/// resource whose T#s the CPU holds (a bound image, or the entries of a bound table), none is a volume (T# type 10) and none of the image's
/// instructions names the 3D dimension (the MIMG dim of `analysed.mimg`, 2 is 3D): the same proof `draw.rs` `StageIo::uses_of` makes. The
/// perf_mod is asked only when the S# has a secondary LOD bias (`lod_bias_sec_raw`). Cost: a pass over the program's sample instructions
/// and the bound images once per dispatch, and only for an S# that `rres_sampler::reads_uses`.
pub(super) fn sampler_uses(
    plan: &Plan, mimg: &BTreeMap<usize, tr::MimgFacts>, forms: &[(usize, usize, SampleForms)], bound: &[Bound], res: usize, words: [u32; 4], empty_table: impl Fn(usize) -> bool,
) -> SampleUses {
    let mut imgs: Vec<usize> = plan.inst_res.values().filter(|(img, smp)| *smp == Some(res) && !empty_table(*img)).map(|(img, _)| *img).collect();
    imgs.sort_unstable();
    imgs.dedup();
    // The T#s of an image resource (None: a T# the CPU does not hold).
    let ts_of = |img: usize| -> Vec<Option<[u32; 8]>> {
        bound
            .iter()
            .find_map(|b| match b {
                Bound::Image { res: r, words, .. } | Bound::Mips { res: r, words, .. } if *r == img => Some(vec![Some(*words)]),
                Bound::Table { res: r, entries, .. } if *r == img => Some(entries.iter().map(|(_, t, _)| Some(*t)).collect()),
                _ => None,
            })
            .unwrap_or_else(|| vec![None])
    };
    let non_volume = !imgs.is_empty()
        && imgs.iter().all(|&img| {
            let dims_ok = mimg.get(&img).is_some_and(|m| !m.dims.is_empty() && !m.dims.contains(&2));
            let ts = ts_of(img);
            dims_ok && !ts.is_empty() && ts.iter().all(|t| t.is_some_and(|t| (t[3] >> 28) != 10))
        });
    let perf_mod = if rres_sampler::lod_bias_sec_raw(words) != 0 {
        let all: Vec<Option<[u32; 8]>> = imgs.iter().flat_map(|&img| ts_of(img)).collect();
        rres_sampler::common_perf_mod(all.iter().map(|t| t.as_ref()))
    } else {
        None
    };
    // A min or max FILTER_MODE and SKIP_DEGAMMA (RDNA2 ISA Table 46) are proved against the S#'s images as `draw.rs` `single_sampler_uses` does, only for an
    // S# with either. A dispatch does not know that every use is a plain `image_sample`, so a min or max reduction stays unproved here
    // (`filter_mode_views`) unless the device lacks the feature (`filter_mode_device`): a named follow-on, not a silent stand-in.
    let (minmax, no_srgb_views, unnorm) = if rres_sampler::filter_mode(words) != 0 || rres_sampler::skip_degamma(words) || rres_sampler::force_unnormalized(words) {
        let all: Vec<Option<[u32; 8]>> = imgs.iter().flat_map(|&img| ts_of(img)).collect();
        // How the program's instructions use the sampler: the translator's instruction scan (`sample_forms`), over the same image resources.
        let mut uses = SampleForms::default();
        for (_, _, f) in forms.iter().filter(|(img, smp, _)| *smp == res && !empty_table(*img)) {
            (uses.sample, uses.gather, uses.other, uses.offset, uses.dims) = (uses.sample | f.sample, uses.gather | f.gather, uses.other | f.other, uses.offset | f.offset, uses.dims | f.dims);
        }
        let minmax = match crate::gpu::vk::try_ctx().map(rres_sampler::native_caps) {
            Some(caps) => super::super::images::minmax::minmax_proof(words, caps, super::super::images::minmax::MinmaxDevice::of_process(), uses, all.iter().map(|t| t.as_ref())),
            None => Default::default(),
        };
        (minmax, super::super::images::minmax::no_srgb_proof(words, all.iter().map(|t| t.as_ref())), super::super::images::minmax::unnorm_proof(words, uses, all.iter().map(|t| t.as_ref())))
    } else {
        Default::default()
    };
    SampleUses { non_volume, perf_mod, minmax, no_srgb_views, unnorm, ..Default::default() }
}

/// The perf_mod an image's T# gives the secondary LOD bias of the S# `words` (`rres_sampler::perf_mod_of_use`). Cost: a few word tests.
pub(super) fn perf_mod_of_use(words: [u32; 4], t: Option<&[u32; 8]>) -> Option<u8> {
    rres_sampler::perf_mod_of_use(words, t)
}

/// The part of the proof that is the sampler's own bind row and its `force_degamma` bit: `base` with the perf_mod of the bind row of a sampler
/// held per pair (the program never reads that row; the pair rows hold the sampler of each image, with the perf_mod of the image's own T#,
/// `perf_mod_of_use`, so the row takes the perf_mod of the first T# the CPU holds when the images differ), and with `degamma_view` when the S#
/// has `force_degamma` (RDNA2 ISA Table 46: "force format to srgb if data_format allows") and every image resource it samples is viewed as the
/// sRGB twin of its format (`srgb`: `ImageUses::srgb_view` of each image resource); else that use is `texture_force_degamma_mixed_uses`. (The
/// T# formats are the image store's: `texture_force_degamma_no_srgb_pair`.) Cost: a pass over the program's sample instructions for a
/// force-degamma S# or a paired S# with a secondary bias, nothing for any other.
pub(super) fn sampler_row_proof(plan: &Plan, bound: &[Bound], srgb: &[bool], res: usize, words: [u32; 4], paired: bool, mut base: SampleUses, empty_table: impl Fn(usize) -> bool) -> Result<SampleUses, &'static str> {
    let imgs = || plan.inst_res.values().filter(|(img, smp)| *smp == Some(res) && !empty_table(*img)).map(|(img, _)| *img);
    if paired && base.perf_mod.is_none() && rres_sampler::lod_bias_sec_raw(words) != 0 {
        base.perf_mod = imgs().find_map(|img| {
            bound.iter().find_map(|b| match b {
                Bound::Image { res: r, words, .. } | Bound::Mips { res: r, words, .. } if *r == img => Some(rres_sampler::t_perf_mod(words)),
                Bound::Table { res: r, entries, .. } if *r == img => entries.first().map(|(_, t, _)| rres_sampler::t_perf_mod(t)),
                _ => None,
            })
        });
    }
    if rres_sampler::force_degamma(words) && !rres_sampler::skip_degamma(words) {
        if imgs().next().is_none() || !imgs().all(|i| srgb.get(i).copied().unwrap_or(false)) {
            return Err(crate::gpu::native_frame::images::name::TEXTURE_DEGAMMA_MIXED);
        }
        base.degamma_view = true;
    }
    Ok(base)
}

/// `proof` with `unorm_view` when the S# has `skip_degamma` (RDNA2 ISA Table 46: "disabled degamma (sRGBLinear) conversion") and every image resource it samples is
/// viewed as the UNORM couple of its format (`unorm`: `ImageUses::unorm_view` of each image resource); else the proof is unchanged (the bit then refuses
/// `skip_degamma` unless the images are not sRGB, `no_srgb_views`). Cost: a pass over the program's sample instructions for a skip-degamma S# only.
pub(super) fn with_unorm_proof(plan: &Plan, unorm: &[bool], res: usize, words: [u32; 4], mut proof: SampleUses, empty_table: impl Fn(usize) -> bool) -> SampleUses {
    if rres_sampler::skip_degamma(words) {
        let imgs = || plan.inst_res.values().filter(|(img, smp)| *smp == Some(res) && !empty_table(*img)).map(|(img, _)| *img);
        proof.unorm_view = imgs().next().is_some() && imgs().all(|i| unorm.get(i).copied().unwrap_or(false));
    }
    proof
}

/// Observe the native decision after its image operands are available.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(in crate::gpu::native_frame) fn sampler_row_proof_with<const WHAT_IF: bool>(
    plan: &Plan, bound: &[Bound], srgb: &[bool], res: usize, words: [u32; 4], paired: bool, base: SampleUses,
    empty_table: impl Fn(usize) -> bool, compare: bool, trace: &mut super::ShadowTrace<'_, WHAT_IF>,
) -> Result<SampleUses, &'static str> {
    let result = sampler_row_proof(plan, bound, srgb, res, words, paired, base, empty_table);
    trace.native_result(super::ShadowCheck::SamplerView, res as u64, u8::from(compare), &result);
    result
}

/// The sampler of an S# in its plain or comparing form, under what the dispatch proved of its uses (`SampleUses`: the border mapping its
/// image's view needs, `images::border_map`; the non-volume proof and the perf_mod of the views, `sampler_uses`). The
/// plain form with no mapping is `ImageStore::sampler`, as the lane always made it; the comparing form is made with `compareEnable` and the
/// S# DEPTH_COMPARE_FUNC (Table 46) as the `compareOp`.
pub(super) fn sampler_of(images: &mut dyn ImageStore, words: &[u32; 4], compare: bool, uses: SampleUses) -> Result<vk::Sampler, &'static str> {
    if compare || uses != SampleUses::default() {
        images.sampler_compare(words, compare, uses)
    } else {
        images.sampler(words)
    }
}

/// Where a pair's row of the pair block takes the form's dword: the plain form first, the comparing form after it (one dword for an image,
/// `IMAGE_TABLE_LEN` for an image table: `rdna::translate::pair_block_offset`).
pub(super) fn pair_row_shift(compare: bool, table: bool) -> usize {
    match (compare, table) {
        (false, _) => 0,
        (true, false) => 1,
        (true, true) => tr::IMAGE_TABLE_LEN as usize,
    }
}

fn probe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_LIVE_COMPARE_PROBE").as_deref() == Ok("1"))
}

// The live wrapper forwards synchronously, unless maps are waiting. Capture only the first
// failed store predicate, and print it after the image lock has been released. Never recheck
// gpu_written or other changing state to infer why the call returned None.
thread_local! {
    static SNAPSHOT_REASON: std::cell::Cell<Option<String>> = const { std::cell::Cell::new(None) };
}

pub(in crate::gpu::native_frame) fn snapshot_blocked(reason: impl FnOnce() -> String) {
    if let Some(current) = SNAPSHOT_REASON.take() {
        SNAPSHOT_REASON.set(Some(if current.is_empty() { reason() } else { current }));
    }
}

pub(super) fn with_snapshot_reason<T>(call: impl FnOnce() -> T) -> (T, String) {
    let previous = SNAPSHOT_REASON.replace(Some(String::new()));
    let result = call();
    (result, SNAPSHOT_REASON.replace(previous).unwrap_or_default())
}

/// Do not freeze a resource while this dispatch could write the same bytes.
/// Keep the first conflicting resource and its range or the original span error.
pub(super) fn snapshot_conflict(
    bound: &[Bound], images: &dyn ImageStore, range: GuestRange,
) -> Option<(usize, &'static str, Result<GuestRange, &'static str>)> {
    bound.iter().find_map(|b| {
        let (res, kind, span) = match b {
            Bound::Buffer { res, written: true, placed, .. } => (*res, "buffer", Ok(placed.range)),
            Bound::Image { res, written: true, words, .. } | Bound::Mips { res, words, .. } =>
                (*res, "image", super::super::images::texture_write_span(images, words)),
            _ => return None,
        };
        span.map_or(true, |other| super::super::guest::overlaps(range, other)).then_some((res, kind, span))
    })
}

/// Resolve only direct read-only comparison bindings that the device cannot sample in color.
/// The normal view proof still validates the resulting view, sampler row, type and component.
pub(super) fn prepare_snapshots(
    pairs: &[(usize, usize)], slots: &ComputeSlots, bound: &mut [Bound], images: &mut dyn ImageStore, io: &mut super::super::issue::seam::Io<'_>,
    mut live: Option<(&At, u64, Option<&mut super::pair_trace::Dispatch>)>,
) -> Result<Vec<vk::ImageView>, Why> {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static LEFT: AtomicU32 = AtomicU32::new(16);
    // Copies that worked have a budget of their own: the first 16 live attempts were all copies and used up the lines a later refused gate needs.
    static COPIED_LEFT: AtomicU32 = AtomicU32::new(4);
    let mut private = Vec::new();
    for &(img, smp) in pairs {
        if !has_compare_row(slots, smp) { continue; }
        let Some(i) = bound.iter().position(|b| matches!(b, Bound::Image { res, written: false, .. } if *res == img)) else { continue };
        let Bound::Image { surface, words, .. } = &bound[i] else { continue };
        if surface.is_null() || surface.aspect != vk::ImageAspectFlags::COLOR || surface.format != vk::Format::R16_UNORM
            || words[3] & 7 != 4 || images.depth_compare_format(surface.format)
        {
            continue;
        }
        let probe = live.as_ref().filter(|_| probe_enabled());
        let report = |copied: bool, detail: std::fmt::Arguments<'_>| {
            if let Some((at, program, _)) = probe
                && (if copied { &COPIED_LEFT } else { &LEFT }).fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok()
            {
                crate::info!("NFRAME LIVE compare_snapshot {} cs={program:016x} base={:#x} img={img} smp={smp} {detail}",
                    cmd_name(at.cmd()), surface.base);
            }
        };
        let range = match super::super::images::texture_span(images, words, false) {
            Ok(range) => range,
            Err(why) => {
                report(false, format_args!("gate=texture_span reason={why}"));
                continue;
            }
        };
        if let Some((res, kind, span)) = snapshot_conflict(bound, images, range) {
            report(false, format_args!("gate=dispatch_write src={range:x?} writer={res} kind={kind} span={span:x?}"));
            continue;
        }
        let mut take = || images.compare_snapshot(io, words, *surface);
        let result = if probe.is_some() {
            let (result, reason) = with_snapshot_reason(take);
            match &result {
                Ok(None) if reason.is_empty() => report(false, format_args!("gate=live_wrapper src={range:x?}")),
                Ok(None) => report(false, format_args!("gate={reason} src={range:x?}")),
                Ok(Some(copy)) => report(true, format_args!("gate=copy_recorded dst={:?} size={}x{}", copy.format, copy.extent.width, copy.extent.height)),
                Err(why) => report(false, format_args!("gate=copy_error reason={why}")),
            }
            result
        } else {
            take()
        };
        let Some(copy) = result.map_err(|why| Why::at(why, surface.base))? else { continue };
        if let Some(trace) = live.as_mut().and_then(|(_, _, trace)| trace.as_deref_mut()) {
            trace.compare_snapshot(img, surface, &copy);
        }
        if let Bound::Image { surface, .. } = &mut bound[i] {
            *surface = copy;
            private.push(copy.view);
        }
    }
    Ok(private)
}

/// The checks of one view a depth comparison reads (`draw.rs`, the compare pair checks of the draw): the T# type, the format
/// feature of the view's format (`depth_compare_format`: the device's own answer for `SAMPLED_IMAGE_DEPTH_COMPARISON`), the DST_SEL.
pub(super) fn check_view(t: &[u32; 8], surface: &Surface, images: &mut dyn ImageStore) -> Result<(), &'static str> {
    if !compare_view_type(t[3] >> 28) {
        return Err(draw_refusal::COMPARE_SAMPLER_NOT_DEPTH);
    }
    let supported = images.depth_compare_format(surface.format);
    if surface.aspect != vk::ImageAspectFlags::DEPTH {
        // A colour view: Vulkan makes a Dref invalid only on a depth/stencil view without the depth aspect; a colour format that has
        // SAMPLED_IMAGE_DEPTH_COMPARISON takes it, one that has not is the named hole.
        if !supported {
            return Err(draw_refusal::COMPARE_ON_COLOR_FORMAT);
        }
    } else if !supported {
        return Err(draw_refusal::COMPARE_SAMPLER_FORMAT);
    }
    // (The stand-in of an unbound resource has the constant 0 for every select by its own rule, so that the compare result is the zero the unbound read gives: covdesc2t3 R3b.)
    if (t[3] & 7) != 4 && !crate::gpu::native_frame::images::is_unbound_base(crate::gpu::desc::Tsharp::decode(t).base) {
        return Err(draw_refusal::COMPARE_SAMPLER_SWIZZLE);
    }
    Ok(())
}

/// The view checks of every compare pair whose sampler has a comparing row, against what the dispatch bound for the image (an image
/// resource, or each usable entry of an image table). An image that is not bound by the CPU's own T# is the named refusal.
pub(super) fn check_views(pairs: &[(usize, usize)], slots: &ComputeSlots, bound: &[Bound], images: &mut dyn ImageStore) -> Result<(), Why> {
    for &(img, smp) in pairs {
        if !has_compare_row(slots, smp) {
            continue;
        }
        let mut seen = false;
        for b in bound {
            match b {
                Bound::Image { res, surface, written, words, .. } if *res == img => {
                    seen = true;
                    if *written {
                        return Err(Why::at(IMAGE_WRITTEN, surface.base));
                    }
                    // (A NULL stand-in of an unbound resource has no view to check: its Dref reads the null descriptor, zero; covdesc2t4.)
                    if !surface.is_null() {
                        check_view(words, surface, images).map_err(|n| Why::at(n, surface.base))?;
                    }
                }
                Bound::Table { res, entries, .. } if *res == img => {
                    seen = true;
                    for (_, words, surface) in entries {
                        check_view(words, surface, images).map_err(|n| Why::at(n, surface.base))?;
                    }
                }
                _ => {}
            }
        }
        if !seen {
            return Err(Why::new(VIEW_UNRESOLVED));
        }
    }
    Ok(())
}

/// Observe only a refused live dispatch. Repeat the cached format check on same-base candidates in
/// check_views order, since even two entries of the same table can share a base and differ in format.
#[cold]
pub(super) fn probe_color(
    why: &Why, at: &At, program: u64, pairs: &[(usize, usize)], slots: &ComputeSlots, bound: &[Bound], images: &mut dyn ImageStore,
    run_all: bool, unrun_read: Option<(&'static str, u64, Option<u32>, Option<super::super::issue::seam::Span>)>,
) {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static LEFT: AtomicU32 = AtomicU32::new(16);
    if !probe_enabled()
        || LEFT.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_err()
    {
        return;
    }
    if let Some(detail) = color_detail(why, pairs, slots, bound, images) {
        crate::info!("NFRAME LIVE compare_probe {} cs={program:016x} {detail} run_all={run_all} unrun_read={unrun_read:x?}", cmd_name(at.cmd()));
    }
}

pub(super) fn color_detail(
    why: &Why, pairs: &[(usize, usize)], slots: &ComputeSlots, bound: &[Bound], images: &mut dyn ImageStore,
) -> Option<String> {
    let base = why.addr?;
    for &(img, smp) in pairs {
        if !has_compare_row(slots, smp) { continue; }
        let mut describe = |entry: Option<u32>, words: &[u32; 8], surface: &Surface| {
            if surface.base != base || check_view(words, surface, images) != Err(draw_refusal::COMPARE_ON_COLOR_FORMAT) {
                return None;
            }
            let recorded = images.written(base).is_some_and(|s| s.image == surface.image);
            Some(format!("base={base:#x} img={img} smp={smp} entry={entry:?} view={:?} aspect={:?} size={}x{} recorded={recorded} t={words:08x?}",
                surface.format, surface.aspect, surface.extent.width, surface.extent.height))
        };
        for b in bound {
            let detail = match b {
                Bound::Image { res, surface, words, written: false, .. } if *res == img && !surface.is_null() => describe(None, words, surface),
                Bound::Table { res, entries, .. } if *res == img => entries.iter().find_map(|(k, t, s)| describe(Some(*k), t, s)),
                _ => None,
            };
            if detail.is_some() { return detail; }
        }
    }
    None
}
