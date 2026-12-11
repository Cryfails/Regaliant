//! Diagnostic plane evidence from the hold, native packet reader and kernel map clock.

use super::{Plane, Span};
use crate::gpu::{
    GFX,
    desc::{Resolved, Tsharp},
    native_frame::{
        census::NoSurfaces,
        compute::{At, GuestRange},
        detile::SurfaceDesc,
        draw::StageMem,
        effects::LabelBook,
        file_host::{FileHost, Save},
        images::{self, depth_layout::SavedDbTarget, target_spec, vkformat},
        issue::{
            arena::{
                LiveTable, PageVersions, RangeSet, cpu_word_of, plan_runs, save_hole_besides_of,
                save_hole_of, submission_map,
            },
            sched::SavedRegistry,
            seam::{Arena, BufRef, ImageUses},
        },
        reader::{CommandCtx, CommandHook, CpuPages, Reader},
        regs::Regs,
        savefmt::{CpuVer, MapPlane, PlaneChange, RegSeed},
        stagedecode::{self, DeviceFacts, NativeStages, Refuse},
        trace::{KIND_INDIRECT_BUFFER, KIND_SUBMISSION_BUFFER, KIND_SUBMISSION_START},
    },
};
use crate::hle::libs::agc_cmd::op;
use ash::vk::ImageAspectFlags as Aspect;
use parking_lot::Mutex;
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PlaneSource {
    Chronology(usize),
    Replay,
    ColourSlot(u32),
    DepthTarget,
    PackedImage(usize),
    Metadata(usize),
    Command {
        queue: u32,
        seq: u64,
        ordinal: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SavedPlaneKey {
    pub generation: u64,
    pub source: PlaneSource,
    pub image: u64,
    pub aspect: u32,
    pub start: u64,
    pub end: Option<u64>,
}

impl SavedPlaneKey {
    fn new(generation: u64, source: PlaneSource, geometry: Geometry) -> Self {
        Self {
            generation,
            source,
            image: geometry.image,
            aspect: geometry.aspect.as_raw(),
            start: geometry.start,
            end: geometry.end,
        }
    }

    pub(super) fn replay(plane: Plane) -> Self {
        Self {
            generation: 0,
            source: PlaneSource::Replay,
            image: plane.image,
            aspect: plane.aspect,
            start: plane.start,
            end: Some(plane.end),
        }
    }

    pub(super) fn plane(self) -> Option<Plane> {
        Some(Plane {
            start: self.start,
            end: self.end?,
            image: self.image,
            aspect: self.aspect,
        })
    }

    pub(super) fn possibly_touches(self, (lo, hi): Span) -> bool {
        self.start < hi && self.end.is_none_or(|end| lo < end)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Residual {
    PackedLayout,
    MetadataLayout,
    CommandLayout(&'static str),
    ContextWord(u32),
    StageInput(&'static str, Option<u64>),
    Stream(&'static str),
    ClockJoin,
    PlaneIdentity,
    RetiredVariant,
    SparseUnits,
    MapOperation,
    Allocation,
}

impl Residual {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::PackedLayout => "saved_packed_guest_layout",
            Self::MetadataLayout => "saved_metadata_guest_layout",
            Self::CommandLayout(name) => name,
            Self::ContextWord(_) => "saved_target_context_word",
            Self::StageInput(name, _) | Self::Stream(name) => name,
            Self::ClockJoin => "saved_plane_registration_clock",
            Self::PlaneIdentity => "saved_native_plane_registration_generation",
            Self::RetiredVariant => "saved_native_plane_retired_variant",
            Self::SparseUnits => "saved_native_sparse_unit_geometry",
            Self::MapOperation => "saved_map_operation_operands",
            Self::Allocation => "saved_direct_allocation_lifetime",
        }
    }

    pub(super) fn evidence(self) -> String {
        match self {
            Self::PackedLayout => "guest swizzle, pitch, slice stride, sample count and allocation length absent from gimg records; no matching producer layout in gimg, hold CB/DB registers or command-time T#/CB/DB evidence".into(),
            Self::MetadataLayout => "DCC/HTILE layout and allocation byte count absent from metab base pairs; checked the T#, CB auxiliary and DB HTILE registers and explicit gimg provenance".into(),
            Self::CommandLayout(name) => format!("layout refused ({name}); checked the saved T# or CB/DB words with the native guest layout decoder"),
            Self::ContextWord(addr) => format!("4-byte context register {addr:#x} unproven after regs seed and executed command-stream register writes"),
            Self::StageInput(name, Some(addr)) => format!("stage input {name} at {addr:#x}; checked command-time SH registers, shader object/code and descriptor reads in saved blocks and submission page versions"),
            Self::StageInput(name, None) => format!("{name}; no descriptor address from the saved SH register and program decode; checked NFTRACE1, shader object/code, frame blocks and cpuv"),
            Self::Stream(name) => format!("{name}; checked regs seed, NFTRACE1 buffers and frame block index"),
            Self::ClockJoin => "queue/packet position at the map event or kernel generation at the plane registration absent; checked NFTRACE1 headers, regs seeds, mapchg and mapplane entries".into(),
            Self::RetiredVariant => "variant identity absent from a mapplane retire with several live records at the same base, aspect and extent; checked record order and durations".into(),
            Self::PlaneIdentity => "plane identity, guest span or registration/retirement entry absent for the event; checked gimg, metab, regs, NFTRACE1 and mapplane entries".into(),
            Self::SparseUnits => "registered unit-to-guest byte spans absent; checked replay-registered units, mapplane, PRT ranges and saved target/T# extents".into(),
            Self::MapOperation => "operation tag and result operands (map kind, protection and physical offset) absent; checked mapchg and later maps hold at the same generation".into(),
            Self::Allocation => "allocation lifetime and exposure identity absent; checked maps rows and typed mapchg operands".into(),
        }
    }
}

type Shape = (i32, u32, u32, u32, u32, u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Surface {
        desc: SurfaceDesc,
        samples: u32,
        volume: bool,
    },
    Dcc {
        swizzle: u32,
        pipe_aligned: bool,
    },
    Htile {
        swizzle: u32,
        pipe_aligned: bool,
        stencil_disabled: bool,
    },
    PackedDepth {
        swizzle: u32,
        pitch: Option<u32>,
    },
    PackedStencil {
        swizzle: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    image: u64,
    aspect: Aspect,
    start: u64,
    end: Option<u64>,
    shape: Option<Shape>,
    layout: Option<Layout>,
    missing: Option<Residual>,
}

impl Geometry {
    fn range(
        image: u64,
        aspect: Aspect,
        start: u64,
        bytes: Result<u64, &'static str>,
        layout: Option<Layout>,
    ) -> Self {
        let end = bytes.and_then(|len| {
            start
                .checked_add(len)
                .filter(|&end| end > start)
                .ok_or("guest_plane_extent_invalid")
        });
        Self {
            image,
            aspect,
            start,
            end: end.ok(),
            shape: None,
            layout,
            missing: end.err().map(Residual::CommandLayout),
        }
    }

    fn unknown(image: u64, aspect: Aspect, start: u64, why: Residual) -> Self {
        Self {
            image,
            aspect,
            start,
            end: None,
            shape: None,
            layout: None,
            missing: Some(why),
        }
    }

    fn shape(mut self, shape: Shape) -> Self {
        self.shape = Some(shape);
        self
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PlaneEvidence {
    pub key: SavedPlaneKey,
    pub missing: Option<Residual>,
}

#[derive(Default)]
pub(super) struct SavedPlaneIndex {
    pub planes: Vec<PlaneEvidence>,
    pub gaps: BTreeMap<Residual, usize>,
    // Geometry known at the hold can resolve a base-only hold declaration.
    hold: Vec<Geometry>,
}

impl SavedPlaneIndex {
    pub(super) fn read(save: &Arc<Save>, frame: usize, generation: u64) -> Self {
        let mut index = Self::default();
        let seeds = match save.regs(frame) {
            Ok(seeds) => seeds,
            Err(_) => {
                *index
                    .gaps
                    .entry(Residual::Stream("saved_regs_unreadable"))
                    .or_default() += 1;
                None
            }
        };
        let mut gfx = seeds.iter().flatten().filter(|(q, _)| *q == GFX);
        let gfx_seed = gfx
            .next()
            .filter(|_| gfx.next().is_none())
            .map(|(_, seed)| seed);
        if let Some(seed) = gfx_seed {
            let mut regs = Regs::fresh();
            regs.seed_words(&seed.ctx, &seed.sh, &seed.uc);
            for (role, geometries) in targets(&regs, &mut index.gaps) {
                let source = match role {
                    Role::Colour(slot) => PlaneSource::ColourSlot(slot),
                    _ => PlaneSource::DepthTarget,
                };
                for geometry in geometries {
                    index.at_hold(generation, source, geometry);
                }
            }
        }
        let db = gfx_seed.and_then(SavedDbTarget::from_seed);
        if let Some(gimg) = &save.meta.gimg[frame] {
            for (record, image) in gimg.recs.iter().enumerate() {
                let source = PlaneSource::PackedImage(record);
                let shape = (
                    image.vkformat,
                    image.width,
                    image.height,
                    image.layers,
                    image.depth,
                    image.levels,
                );
                // GimgRec::bytes are tightly packed Vulkan readback texels (savefmt).
                // Only explicit producer layout bytes prove a held guest extent.
                let layouts = save.meta.saved_plane_layouts(frame, record, db);
                if let Some(refusal) = layouts.producer_refusal {
                    index.at_hold(
                        generation,
                        source,
                        Geometry::unknown(
                            image.base,
                            Aspect::empty(),
                            image.base,
                            Residual::CommandLayout(refusal),
                        )
                        .shape(shape),
                    );
                } else if let Some(stencil) = layouts.stencil {
                    index.at_hold(
                        generation,
                        source,
                        Geometry::range(
                            image.base,
                            Aspect::STENCIL,
                            image.base,
                            Ok(stencil.bytes),
                            Some(Layout::PackedStencil {
                                swizzle: stencil.sw_mode,
                            }),
                        )
                        .shape(shape),
                    );
                    if let Some(h) = stencil.htile {
                        index.at_hold(
                            generation,
                            source,
                            Geometry::range(
                                image.base,
                                Aspect::METADATA,
                                h.base,
                                Ok(h.bytes),
                                Some(Layout::Htile {
                                    swizzle: h.depth_sw_mode,
                                    pipe_aligned: h.pipe_aligned,
                                    stencil_disabled: false,
                                }),
                            ),
                        );
                    }
                } else if let Some(depth) = layouts.depth {
                    index.at_hold(
                        generation,
                        source,
                        Geometry::range(
                            image.base,
                            Aspect::DEPTH,
                            image.base,
                            Ok(depth.bytes),
                            Some(Layout::PackedDepth {
                                swizzle: depth.sw_mode,
                                pitch: depth.linear_pitch,
                            }),
                        )
                        .shape(shape),
                    );
                    if let Some((h, stencil)) = depth.htile {
                        index.at_hold(
                            generation,
                            source,
                            Geometry::range(
                                image.base,
                                Aspect::METADATA,
                                h.base,
                                Ok(h.bytes),
                                Some(Layout::Htile {
                                    swizzle: h.depth_sw_mode,
                                    pipe_aligned: h.pipe_aligned,
                                    stencil_disabled: !stencil,
                                }),
                            ),
                        );
                    }
                } else {
                    index.at_hold(
                        generation,
                        source,
                        Geometry::unknown(
                            image.base,
                            Aspect::empty(),
                            image.base,
                            Residual::PackedLayout,
                        )
                        .shape(shape),
                    );
                }
            }
        }
        for (record, &(base, image, _)) in save.meta.metab[frame].iter().enumerate() {
            index.at_hold(
                generation,
                PlaneSource::Metadata(record),
                Geometry::unknown(image, Aspect::METADATA, base, Residual::MetadataLayout),
            );
        }
        match Scan::read(save, frame, seeds.as_deref().unwrap_or_default()) {
            Ok((scan, gaps)) => {
                for (gap, count) in gaps {
                    *index.gaps.entry(gap).or_default() += count;
                }
                for (at, geometries) in scan {
                    for (ordinal, geometry) in geometries.into_iter().enumerate() {
                        index.planes.push(PlaneEvidence {
                            key: SavedPlaneKey::new(
                                generation,
                                PlaneSource::Command {
                                    queue: at.queue,
                                    seq: at.seq,
                                    ordinal,
                                },
                                geometry,
                            ),
                            missing: geometry.missing,
                        });
                    }
                }
            }
            Err(name) => *index.gaps.entry(Residual::Stream(name)).or_default() += 1,
        }
        index
    }

    fn at_hold(&mut self, generation: u64, source: PlaneSource, geometry: Geometry) {
        self.hold.push(geometry);
        self.planes.push(PlaneEvidence {
            key: SavedPlaneKey::new(generation, source, geometry),
            missing: geometry.missing,
        });
    }

    pub(super) fn hold_plane(&self, observation: MapPlane) -> Option<Plane> {
        let mut matches = self.hold.iter().filter_map(|geometry| {
            let end = geometry.end?;
            (geometry.image == observation.image
                && geometry.aspect.as_raw() == observation.aspect
                && geometry.start == observation.start)
                .then_some(end)
        });
        let end = matches.next()?;
        matches.all(|other| other == end).then_some(Plane {
            image: observation.image,
            aspect: observation.aspect,
            start: observation.start,
            end,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Lifetime {
    pub key: SavedPlaneKey,
    last: Option<u64>,
    uncertain_after: Option<u64>,
}

impl Lifetime {
    // The writer stamps a register/retire with the last published generation
    // (gpu/replay.rs::note_map_plane). The event at that generation is earlier.
    pub(super) fn possibly_contains(self, generation: u64) -> bool {
        contains(self.key.generation, self.last, generation)
    }

    pub(super) fn contains(self, generation: u64) -> bool {
        self.possibly_contains(generation)
            && self.uncertain_after.is_none_or(|last| generation <= last)
    }
}

fn contains(first: u64, last: Option<u64>, generation: u64) -> bool {
    first < generation && last.is_none_or(|last| generation <= last)
}

/// Every placement of an unjoined register/retire puts the map change either
/// inside the lifetime or outside it. Evaluate both orders with the same
/// half-open lifetime predicate used for records on the kernel clock.
pub(super) fn clock_depends(generation: u64) -> bool {
    generation.checked_sub(1).is_some_and(|earlier| {
        contains(earlier, None, generation) && !contains(generation, None, generation)
    })
}

#[derive(Default)]
struct Registrations {
    records: Vec<usize>,
    live: usize,
}

/// Each register starts a lifetime. The capture writer (gpu/images.rs
/// map_insert, save_map_planes) can hold several variants at one address.
/// The stream records every retire, but its base/aspect/extent tuple cannot
/// tell which equal-sized cache variant retired. Keep each possible lifetime
/// and reserve exact membership for the prefix before an ambiguous retire.
pub(super) fn lifetimes(
    observations: &[MapPlane],
    resolve: impl Fn(MapPlane) -> Option<Plane>,
) -> Vec<Lifetime> {
    let mut active = BTreeMap::<_, Registrations>::new();
    let mut epochs: Vec<Lifetime> = Vec::new();
    for (ordinal, &observation) in observations.iter().enumerate() {
        let id = (
            observation.image,
            observation.aspect,
            observation.start,
            observation.end,
        );
        if observation.change == PlaneChange::Retire {
            let Some(group) = active.get_mut(&id) else {
                continue;
            };
            group.live -= 1;
            if group.live == 0 {
                for &i in &group.records {
                    epochs[i].last = Some(observation.generation);
                }
                active.remove(&id);
            } else {
                for &i in &group.records {
                    epochs[i]
                        .uncertain_after
                        .get_or_insert(observation.generation);
                }
            }
            continue;
        }

        let end = observation
            .end
            .or_else(|| resolve(observation).map(|plane| plane.end));
        let group = active.entry(id).or_default();
        group.live += 1;
        group.records.push(epochs.len());
        epochs.push(Lifetime {
            key: SavedPlaneKey {
                generation: observation.generation,
                source: PlaneSource::Chronology(ordinal),
                image: observation.image,
                aspect: observation.aspect,
                start: observation.start,
                end,
            },
            last: None,
            uncertain_after: None,
        });
    }
    epochs
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Role {
    Colour(u32),
    Depth,
    Texture {
        stage: u8,
        binding: usize,
        slot: usize,
    },
}

type TargetGeometries = Vec<(Role, Vec<Geometry>)>;

fn missing(regs: &Regs, required: impl IntoIterator<Item = u32>) -> Option<Residual> {
    required
        .into_iter()
        .find(|&addr| !regs.proven_addr(addr))
        .map(Residual::ContextWord)
}

fn note(gaps: &mut BTreeMap<Residual, usize>, gap: Residual) {
    *gaps.entry(gap).or_default() += 1;
}

fn surface_layout(
    desc: Result<SurfaceDesc, &'static str>,
    samples: u32,
    volume: bool,
) -> Option<Layout> {
    desc.ok().map(|desc| Layout::Surface {
        desc,
        samples,
        volume,
    })
}

fn target_geometry(t: &target_spec::TargetSpec, depth: bool) -> Geometry {
    let aspect = if depth { Aspect::DEPTH } else { Aspect::COLOR };
    Geometry::range(
        t.base,
        aspect,
        t.base,
        images::target_bytes(t, depth).map(|r| r.len),
        surface_layout(target_spec::target_desc(t, depth), t.samples, false),
    )
    .shape((t.format.as_raw(), t.width, t.height, t.layers, 1, 1))
}

fn base(regs: &Regs, low: u32, high: u32) -> u64 {
    (u64::from(regs.by_addr(low)) << 8) | (u64::from(regs.by_addr(high) & 0xff) << 40)
}

fn colour(regs: &Regs, slot: u32) -> Result<Vec<Geometry>, Residual> {
    // Mesa gfx103.json CB_COLORn_INFO.FORMAT, BASE and BASE_EXT. The
    // production spec shares the layer count across slots on the same base.
    let info_addr = target_spec::color_info_addr(slot);
    if let Some(gap) = missing(regs, [info_addr]) {
        return Err(gap);
    }
    let info = regs.by_addr(info_addr);
    if (info >> 2) & 0x1f == 0 {
        return Ok(Vec::new());
    }
    let offset = 0x3c * slot;
    let [low, high, view, attr3] = target_spec::color_view_inputs(slot);
    let cmask = (0x28c7c + offset, 0x28e60 + 4 * slot);
    let fmask = (0x28c84 + offset, 0x28e80 + 4 * slot);
    let regs_needed = [
        low,
        high,
        view,
        attr3,
        0x28ec0 + 4 * slot,
        0x28c74 + offset,
        cmask.0,
        cmask.1,
        fmask.0,
        fmask.1,
    ];
    let peers = (0..8)
        .flat_map(|other| {
            let info = target_spec::color_info_addr(other);
            let enabled = regs.proven_addr(info) && (regs.by_addr(info) >> 2) & 0x1f != 0;
            [Some(info)]
                .into_iter()
                .chain(target_spec::color_view_inputs(other).map(|addr| enabled.then_some(addr)))
        })
        .flatten();
    let dcc = (info & (1 << 28) != 0)
        .then(|| target_spec::color_dcc_inputs(slot))
        .into_iter()
        .flatten();
    if let Some(gap) = missing(regs, regs_needed.into_iter().chain(peers).chain(dcc)) {
        return Err(gap);
    }
    let t = images::color_target_spec(regs, slot).map_err(Residual::CommandLayout)?;
    let mut planes = vec![target_geometry(&t, false)];
    for (lo, hi) in [cmask, fmask] {
        let addr = base(regs, lo, hi);
        if addr != 0 {
            planes.push(Geometry::unknown(
                t.base,
                Aspect::METADATA,
                addr,
                Residual::MetadataLayout,
            ));
        }
    }
    if t.compressed {
        let bind = target_spec::dcc_bind(regs, slot, &t);
        planes.push(Geometry::range(
            t.base,
            Aspect::METADATA,
            bind.base,
            bind.size,
            Some(Layout::Dcc {
                swizzle: t.sw_mode,
                pipe_aligned: bind.pipe_aligned,
            }),
        ));
    }
    Ok(planes)
}

fn depth(regs: &Regs) -> Result<Vec<Geometry>, Residual> {
    // DB_Z_INFO.FORMAT, DB_STENCIL_INFO.FORMAT and their separate
    // SW_MODE, BASE and BASE_HI fields (Mesa gfx103.json).
    if let Some(gap) = missing(regs, [0x28040, 0x28044]) {
        return Err(gap);
    }
    let zinfo = regs.by_addr(0x28040);
    let sinfo = regs.by_addr(0x28044);
    if zinfo & 3 == 0 && sinfo & 1 == 0 {
        return Ok(Vec::new());
    }
    let depth = (zinfo & 3 != 0)
        .then_some([0x28048, 0x28068])
        .into_iter()
        .flatten();
    let stencil = (sinfo & 1 != 0)
        .then_some([0x2804c, 0x2806c])
        .into_iter()
        .flatten();
    let htile = images::target_spec::depth_htile_enabled(zinfo)
        .then_some([0x28014, 0x28078, 0x28abc])
        .into_iter()
        .flatten();
    if let Some(gap) = missing(
        regs,
        [0x28008, 0x2801c]
            .into_iter()
            .chain(depth)
            .chain(stencil)
            .chain(htile),
    ) {
        return Err(gap);
    }
    let t = images::depth_target_spec(regs).map_err(Residual::CommandLayout)?;
    let mut planes = Vec::new();
    if zinfo & 3 != 0 {
        planes.push(target_geometry(&t, true));
    }
    if t.stencil {
        planes.push(Geometry::range(
            t.base,
            Aspect::STENCIL,
            t.stencil_base,
            images::stencil_bytes(&t, sinfo, t.stencil_base).map(|r| r.len),
            surface_layout(Ok(target_spec::stencil_desc(&t)), t.samples, false),
        ));
    }
    if t.compressed {
        let bind = target_spec::htile_bind(regs, &t);
        let htile = target_spec::htile_layout(regs, sinfo);
        planes.push(Geometry::range(
            t.base,
            Aspect::METADATA,
            bind.base,
            bind.size,
            Some(Layout::Htile {
                swizzle: t.sw_mode,
                pipe_aligned: htile.pipe_aligned,
                stencil_disabled: htile.stencil_disabled,
            }),
        ));
    }
    Ok(planes)
}

fn targets(regs: &Regs, gaps: &mut BTreeMap<Residual, usize>) -> TargetGeometries {
    (0..8)
        .map(|slot| (Role::Colour(slot), colour(regs, slot)))
        .chain(std::iter::once_with(|| (Role::Depth, depth(regs))))
        .map(|(role, result)| {
            (
                role,
                result.unwrap_or_else(|gap| {
                    note(gaps, gap);
                    Vec::new()
                }),
            )
        })
        .collect()
}

fn texture(t: &Tsharp) -> Vec<Geometry> {
    if t.base == 0 {
        return Vec::new();
    }
    let s = match images::texture_spec_with(&t.raw, true, ImageUses::default()) {
        Ok(s) => s,
        Err(name) => {
            return vec![Geometry::unknown(
                t.base,
                Aspect::empty(),
                t.base,
                Residual::CommandLayout(name),
            )];
        }
    };
    let aspect = if vkformat::is_depth_stencil(s.format) {
        Aspect::DEPTH
    } else {
        Aspect::COLOR
    };
    let mut planes = vec![
        Geometry::range(
            t.base,
            aspect,
            t.base,
            images::texture_bytes(&t.raw).map(|r| r.len),
            surface_layout(Ok(s.desc), s.samples, s.dim == images::Dim::D3),
        )
        .shape((
            s.format.as_raw(),
            t.width,
            t.height,
            s.layers,
            s.depth,
            s.levels,
        )),
    ];
    if images::tsharp::guest_compression_enabled(&t.raw) {
        // AMD T# Meta Data Address, decoded by texture_dcc_write_void even
        // when the native DCC decoder cannot prove the length.
        if let Some((start, _)) = images::texture_dcc_write_void(&t.raw, Some(&s)) {
            let bytes = images::texture_dcc_meta(&s).map(|(_, bytes)| bytes);
            planes.push(Geometry::range(
                t.base,
                Aspect::METADATA,
                start,
                bytes,
                Some(Layout::Dcc {
                    swizzle: t.sw_mode,
                    pipe_aligned: t.raw[6] & images::DCC_PIPE_ALIGNED != 0,
                }),
            ));
        }
    }
    planes
}

struct SavedArena {
    host: Arc<FileHost>,
    changes: Arc<PageVersions>,
    holes: Vec<(String, u64)>,
    versions: Arc<Vec<CpuVer>>,
    subs: HashMap<(u32, u64), u32>,
    written: RangeSet,
}

impl Arena for SavedArena {
    fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> {
        Err("saved_plane_scan_has_no_device")
    }

    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.host.read_saved_exact(range.base, out)
    }

    fn save_hole(&self, range: GuestRange) -> Option<&str> {
        save_hole_of(&self.holes, range)
    }

    fn save_hole_besides(&self, range: GuestRange, kind: &str) -> Option<&str> {
        save_hole_besides_of(&self.holes, range, kind)
    }

    fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
        cpu_word_of(&self.versions, sub, addr)
    }

    // The FileHost's overlay already stamps every write, including command
    // buffers put into it. Use the stage decoder's normal range-based memo.
    fn content_stamp(&self) -> Option<u64> {
        Some(self.changes.stamp())
    }

    fn unchanged_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        self.changes.unchanged(ranges, stamp)
    }

    fn gpu_written(&self, range: GuestRange) -> bool {
        self.written
            .overlaps(range.base, range.base.saturating_add(range.len))
    }
}

type CommandPlanes = BTreeMap<At, Vec<Geometry>>;
type Gaps = BTreeMap<Residual, usize>;

struct Scan {
    arena: SavedArena,
    stages: NativeStages,
    planes: CommandPlanes,
    gaps: Gaps,
    last: BTreeMap<(u32, Role), Vec<Geometry>>,
    textures: HashMap<[u32; 8], Vec<Geometry>>,
}

impl Scan {
    fn read(
        save: &Arc<Save>,
        frame: usize,
        seeds: &[(u32, RegSeed)],
    ) -> Result<(CommandPlanes, Gaps), &'static str> {
        let host = Arc::new(
            FileHost::new(save.clone(), frame).map_err(|_| "saved_frame_block_index_unreadable")?,
        );
        let records = save
            .records(frame)
            .map_err(|_| "saved_command_trace_unreadable")?;
        let list = save
            .frame_blocks(frame)
            .map_err(|_| "saved_frame_block_index_unreadable")?;
        let mut blocks: Vec<_> = list
            .iter()
            .filter_map(|(&start, &hash)| {
                save.block_len(hash).ok().map(|len| (start, u64::from(len)))
            })
            .collect();
        blocks.sort_unstable();
        let mut live = RangeSet::default();
        for &(start, len) in &blocks {
            live.add(start, start + len);
        }
        let (runs, _) = plan_runs(&blocks, u64::MAX);
        let table = Arc::new(LiveTable::new(Arc::new(runs), live));
        let registry = Arc::new(SavedRegistry::new(host.clone(), table));
        let mut written = RangeSet::default();
        for (lo, hi) in save
            .gpu_writes(frame)
            .map_err(|_| "saved_gpu_write_ranges_unreadable")?
            .unwrap_or_default()
        {
            written.add(lo, hi);
        }
        let arena = SavedArena {
            host: host.clone(),
            changes: host.versions(),
            holes: save.meta.holes[frame].clone(),
            written,
            versions: Arc::new(
                save.cpu_versions(frame)
                    .map_err(|_| "saved_cpu_versions_unreadable")?
                    .unwrap_or_default(),
            ),
            subs: submission_map(&records),
        };
        let pages =
            CpuPages::new(arena.versions.clone(), &arena.holes, arena.subs.clone()).map(Arc::new);
        let scan = Arc::new(Mutex::new(Self {
            arena,
            stages: NativeStages::on_saved(false, DeviceFacts::default(), registry),
            planes: BTreeMap::new(),
            gaps: BTreeMap::new(),
            last: BTreeMap::new(),
            textures: HashMap::new(),
        }));
        let book = Arc::new(LabelBook::default());
        let mut readers = BTreeMap::new();
        for r in records {
            let reader = readers.entry(r.queue).or_insert_with(|| {
                let mut reader = Reader::new(
                    "saved_plane_scan",
                    r.queue,
                    r.queue != GFX,
                    host.clone(),
                    book.clone(),
                );
                reader.regs = Regs::fresh();
                if let Some((_, seed)) = seeds.iter().find(|(queue, _)| *queue == r.queue) {
                    reader.seed(seed);
                }
                reader.cpu_pages.clone_from(&pages);
                reader.hook = Some(Box::new(ScanHook(scan.clone())));
                reader
            });
            match r.kind {
                KIND_SUBMISSION_START => reader.counts.submits += 1,
                KIND_INDIRECT_BUFFER | KIND_SUBMISSION_BUFFER => {
                    host.put(r.base, &r.words);
                    if r.kind == KIND_SUBMISSION_BUFFER {
                        reader.run(r.base, r.words.len() as u32);
                    }
                }
                _ => note(
                    &mut scan.lock().gaps,
                    Residual::Stream("saved_trace_record_kind"),
                ),
            }
        }
        for reader in readers.values() {
            for _ in &reader.stops {
                note(
                    &mut scan.lock().gaps,
                    Residual::Stream("saved_trace_reader_stop"),
                );
            }
        }
        drop(readers);
        let scan = Arc::try_unwrap(scan)
            .ok()
            .expect("readers own the only scan hooks")
            .into_inner();
        Ok((scan.planes, scan.gaps))
    }

    fn observe(&mut self, at: At, role: Role, geometries: Vec<Geometry>) {
        let last = self.last.entry((at.queue, role)).or_default();
        if *last != geometries {
            last.clone_from(&geometries);
            let planes = self.planes.entry(at).or_default();
            for plane in geometries {
                if !planes.contains(&plane) {
                    planes.push(plane);
                }
            }
        }
    }

    fn resources(&mut self, at: At, stage: u8, resources: &[Resolved]) {
        for (binding, resource) in resources.iter().enumerate() {
            let mut add = |slot, t: &Tsharp| {
                let geometries = self
                    .textures
                    .entry(t.raw)
                    .or_insert_with(|| texture(t))
                    .clone();
                self.observe(
                    at,
                    Role::Texture {
                        stage,
                        binding,
                        slot,
                    },
                    geometries,
                );
            };
            match resource {
                Resolved::Image(t) => add(0, t),
                Resolved::ImageTable(entries) => {
                    for (slot, t) in entries.iter().enumerate() {
                        if let Some(t) = t {
                            add(slot, t);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn stage_failure(&mut self, refusal: Refuse) {
        note(
            &mut self.gaps,
            Residual::StageInput(refusal.name, refusal.addr),
        );
    }

    fn command(&mut self, c: &CommandCtx) {
        let at = At {
            queue: c.queue,
            submit: c.submit,
            packet: c.at,
            seq: c.seq,
        };
        let dispatch = matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT);
        if c.queue == GFX && !dispatch {
            for (role, geometries) in targets(c.regs, &mut self.gaps) {
                self.observe(at, role, geometries);
            }
        }
        let mem = StageMem {
            arena: &self.arena,
            images: &NoSurfaces,
            sub: self.arena.subs.get(&(c.queue, c.submit)).copied(),
            shaders: None,
        };
        if dispatch {
            match self.stages.dispatch_stage(c.regs, &mem) {
                Ok(stage) => self.resources(at, 0, &stage.resources),
                Err(gap) => self.stage_failure(gap),
            }
        } else {
            let vs = (stagedecode::vertex_addr(c.regs) != 0)
                .then(|| self.stages.vertex_stage(c.regs, &mem, None));
            let ps = self.stages.pixel_stage(c.regs, &mem).transpose();
            for (stage, result) in vs.into_iter().map(|v| (1, v)).chain(ps.map(|p| (2, p))) {
                match result {
                    Ok(stage_data) => self.resources(at, stage, &stage_data.resources),
                    Err(gap) => self.stage_failure(gap),
                }
            }
        }
    }
}

struct ScanHook(Arc<Mutex<Scan>>);

impl CommandHook for ScanHook {
    fn command(&mut self, command: &CommandCtx) {
        self.0.lock().command(command);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;

    const BASE: u64 = crate::mem::GUEST_BASE;

    fn set(regs: &mut Regs, addr: u32, value: u32) {
        assert!(regs.set(Space::Ctx, (addr - 0x28000) / 4, value));
    }

    #[test]
    fn saved_plane_registration_opens_a_new_lifetime_at_the_same_address_and_extent() {
        let record = |generation, change| MapPlane {
            generation,
            image: BASE,
            aspect: Aspect::COLOR.as_raw(),
            start: BASE,
            end: Some(BASE + 0x10000),
            change,
        };
        let epochs = lifetimes(
            &[
                record(1, PlaneChange::Hold),
                record(3, PlaneChange::Retire),
                record(3, PlaneChange::Register),
                record(3, PlaneChange::Retire),
                record(3, PlaneChange::Register),
                record(6, PlaneChange::Retire),
                record(7, PlaneChange::Register),
            ],
            |_| None,
        );
        assert_eq!(epochs.len(), 4);
        assert!(epochs[0].contains(2) && epochs[0].contains(3));
        assert!(!epochs[1].contains(3) && !epochs[1].contains(4));
        assert!(epochs[2].contains(4) && epochs[2].contains(6));
        assert!(!epochs.iter().any(|epoch| epoch.contains(7)));
        assert!(epochs[3].contains(8));
        assert_ne!(epochs[1].key, epochs[2].key);
        assert!(!epochs[3].key.possibly_touches((BASE - 0x10000, BASE)));
        assert!(
            !epochs[3]
                .key
                .possibly_touches((BASE + 0x10000, BASE + 0x20000))
        );
        assert!(clock_depends(3) && clock_depends(u64::MAX));
        assert!(!clock_depends(0));
    }

    #[test]
    fn saved_plane_variants_share_a_base_and_equal_extents_need_a_retire_identity() {
        let record = |generation, bytes, change| MapPlane {
            generation,
            image: BASE,
            aspect: Aspect::COLOR.as_raw(),
            start: BASE,
            end: Some(BASE + bytes),
            change,
        };
        let epochs = lifetimes(
            &[
                record(1, 0x10000, PlaneChange::Hold),
                record(1, 0x20000, PlaneChange::Hold),
                record(2, 0x10000, PlaneChange::Register),
                record(4, 0x10000, PlaneChange::Retire),
                record(6, 0x10000, PlaneChange::Retire),
            ],
            |_| None,
        );
        assert!(epochs.iter().all(|epoch| epoch.contains(4)));
        assert!(epochs[1].contains(5) && epochs[1].contains(7));
        for i in [0, 2] {
            assert!(!epochs[i].contains(5) && epochs[i].possibly_contains(5));
            assert!(!epochs[i].possibly_contains(7));
        }
    }

    #[test]
    fn saved_plane_target_and_texture_extents_use_layout_fields() {
        let mut regs = Regs::new();
        set(&mut regs, 0x28c60, (BASE >> 8) as u32);
        set(&mut regs, 0x28c70, (12 << 2) | (7 << 8));
        set(&mut regs, 0x28ec0, (15 << 14) | 15);
        set(&mut regs, 0x28ee0, (27 << 14) | (1 << 24));
        let cb = colour(&regs, 0).unwrap()[0];
        assert_eq!(cb.start, BASE);
        assert!(cb.end.is_some_and(|end| end > BASE + 16 * 16 * 8));
        assert!(matches!(
            cb.layout,
            Some(Layout::Surface {
                samples: 1,
                volume: false,
                ..
            })
        ));

        set(&mut regs, 0x28048, (BASE >> 8) as u32);
        set(&mut regs, 0x2801c, 1023 | (511 << 16));
        set(&mut regs, 0x28040, 0xa000_0183);
        set(&mut regs, 0x28014, ((BASE + 0x200000) >> 8) as u32);
        set(&mut regs, 0x28abc, 1 << 18);
        set(&mut regs, 0x28044, 1 << 29);
        let db = depth(&regs).unwrap();
        assert_eq!(
            db.iter().map(|geom| geom.aspect).collect::<Vec<_>>(),
            [Aspect::DEPTH, Aspect::METADATA]
        );
        assert_eq!(db[1].end, Some(BASE + 0x208000));
        // The packed header identifies the same DB producer without reading
        // its texels. A different packed size cannot borrow the producer.
        set(&mut regs, 0x28050, (BASE >> 8) as u32);
        let seed = RegSeed {
            ctx: regs.ctx.clone(),
            ..Default::default()
        };
        let producer = crate::gpu::native_frame::savefmt::SavedDbProducer::Depth;
        let mut record = crate::gpu::native_frame::savefmt::GimgRec {
            base: BASE,
            vkformat: ash::vk::Format::R32_SFLOAT.as_raw(),
            width: 1024,
            height: 512,
            layers: 1,
            depth: 1,
            levels: 1,
            offset: 0,
            bytes: 1024 * 512 * 4,
            fnv: 0,
            from: None,
            srcs: None,
            stencil_layout: None,
        };
        let saved_db = SavedDbTarget::from_seed(&seed);
        let evidence = images::depth_layout::saved_gimg_db_evidence(
            saved_db,
            &record,
            producer,
            Default::default(),
        );
        assert_eq!(
            evidence
                .depth
                .and_then(|layout| BASE.checked_add(layout.bytes)),
            db[0].end
        );
        assert!(evidence.producer_refusal.is_none());
        record.bytes -= 4;
        let evidence = images::depth_layout::saved_gimg_db_evidence(
            saved_db,
            &record,
            producer,
            Default::default(),
        );
        assert!(evidence.depth.is_none() && evidence.producer_refusal.is_some());
        regs.unprove_addr(0x28078);
        assert_eq!(depth(&regs), Err(Residual::ContextWord(0x28078)));

        // RDNA2 Table 45 T# size, type, swizzle and metadata fields, same
        // geometry as the production texture DCC extent fixture.
        let uses = 4 | (5 << 3) | (6 << 6) | (7 << 9);
        let raw = [
            0x0010_0000,
            (71 << 20) | ((3839 & 3) << 30),
            (3839 >> 2) | (2159 << 14),
            uses | (27 << 20) | (9 << 28),
            0,
            0,
            images::DCC_ENABLE | images::DCC_PIPE_ALIGNED | (0x80 << 24),
            0x0010_ea7f,
        ];
        let planes = texture(&Tsharp::decode(&raw));
        assert_eq!(planes.len(), 2);
        assert_eq!(planes[1].start, 0x10ea7f8000);
        assert_eq!(planes[1].end, Some(0x10ea840000));
        assert!(texture(&Tsharp::decode(&[0; 8])).is_empty());
    }
}
