//! Diagnostic plane evidence from the hold, native packet reader and kernel map clock.

use super::{BACKING_ROW, Plane, Span};
use crate::gpu::{
    GFX,
    desc::Tsharp,
    native_frame::{
        census::NoSurfaces,
        compute::{At, GuestRange},
        detile::{MsaaLayout, NativeLayout, SurfaceDesc},
        draw::StageMem,
        effects::LabelBook,
        file_host::{FileHost, Save},
        images::{self, depth_layout::SavedDbTarget, target_spec, tsharp},
        issue::{
            arena::{
                LiveTable, PageVersions, RangeSet, cpu_word_of, plan_runs, save_hole_besides_of,
                save_hole_of, submission_map,
            },
            sched::SavedRegistry,
            seam::{Arena, BufRef},
        },
        metaclear,
        reader::{CommandCtx, CommandHook, CpuPages, Reader},
        regs::Regs,
        savefmt::{CPUV_PAGE, CpuVer, MapPlane, PlaneChange, RegSeed},
        stagedecode::{SavedImageGap, SavedImages},
        trace::{KIND_INDIRECT_BUFFER, KIND_SUBMISSION_BUFFER, KIND_SUBMISSION_START},
    },
};
use crate::hle::libs::agc_cmd::op;
use crate::seal_audit::{AbsentInputProof, SearchResult, SearchSource};
use ash::vk::ImageAspectFlags as Aspect;
use rdna::seal::{Occurrence, Run};
use parking_lot::Mutex;
use rdna::translate::Stage;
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
    ShaderInput(SavedImageGap),
    Stream(&'static str),
    ClockJoin,
    RegistrationExtent,
    RegistrationExtentAndClock,
    RegistrationAbsent,
    RegistrationMismatch,
    RegistrationVariant,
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
            Self::ShaderInput(gap) => match gap {
                SavedImageGap::ShWord(_) => "saved_image_sh_word",
                SavedImageGap::StageSelect => "saved_image_stage_select_word",
                SavedImageGap::LegacyStages(_) => "saved_image_legacy_stage_registers",
                SavedImageGap::Program(_, name)
                | SavedImageGap::Table(_, name)
                | SavedImageGap::Word(_, _, name) => name,
                SavedImageGap::Plan(_) => "saved_image_descriptor_plan",
                SavedImageGap::ShortDescriptor(_) => "saved_tsharp_short_allocation_layout",
                SavedImageGap::TableBytes(..) => "saved_tsharp_table_bytes",
            },
            Self::Stream(name) => name,
            Self::ClockJoin => "saved_plane_registration_clock",
            Self::RegistrationExtent => "saved_mapplane_guest_end",
            Self::RegistrationExtentAndClock => "saved_mapplane_guest_end_and_command_clock",
            Self::RegistrationAbsent => "saved_mapplane_registration",
            Self::RegistrationMismatch => "saved_mapplane_matching_variant",
            Self::RegistrationVariant => "saved_mapplane_variant_identity",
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
            Self::CommandLayout(name) => match name {
                "saved_tsharp_volume_mip0_depth" => "T# word 4 DEPTH is a view endpoint for the saved 3D UAV (word 5 bit 0); missing mip-0 allocation depth".into(),
                "saved_tsharp_array_pitch_layout" => "T# word 5 ARRAY_PITCH is nonzero; missing the quilt's guest slice spans".into(),
                "saved_tsharp_1d_layout" => "T# word 3 TYPE selects a 1D resource; missing its proved row pitch and allocation extent".into(),
                "saved_cb_resource_type_layout" => "CB_COLORn_ATTRIB3.RESOURCE_TYPE has no proved guest surface extent here".into(),
                "saved_cb_view_mip" => "CB_COLORn_VIEW.MIP_LEVEL exceeds CB_COLORn_ATTRIB2.MAX_MIP".into(),
                "saved_db_view_mip" => "DB_DEPTH_VIEW.MIPID exceeds DB_Z_INFO.MAXMIP".into(),
                "saved_cb_view_slices" => "CB_COLORn_VIEW.SLICE_MAX precedes SLICE_START".into(),
                "saved_db_view_slices" => "DB_DEPTH_VIEW.SLICE_MAX precedes SLICE_START".into(),
                "saved_db_htile_mip_chain" => "DB_Z_INFO.MAXMIP requires a multi-level HTILE extent; the known metadata rule covers one mip".into(),
                "saved_cb_format_element_size" => "CB_COLORn_INFO.FORMAT has no proved stored element width".into(),
                "saved_cb_eqaa_plane_layout" => "CB_COLORn_ATTRIB.NUM_SAMPLES differs from NUM_FRAGMENTS; missing the EQAA colour and FMASK plane spans".into(),
                "saved_db_z24_layout" => "DB_Z_INFO.FORMAT selects Z_24; missing a proved guest depth-element layout".into(),
                metaclear::name::EXTENT_UNPROVEN => "DCC/HTILE byte length unproven from the T# or CB/DB extent, swizzle, mip and pipe-alignment fields".into(),
                "saved_surface_base_zero" | images::name::TEXTURE_BASE => "saved plane base is zero; missing a nonzero guest start address".into(),
                images::name::TARGET_VIEW => "saved CB/DB view lacks a proved allocation extent for its mip, resource dimension or slice interval".into(),
                _ => format!("guest allocation byte extent unproven ({name}); checked the saved T# or CB/DB layout fields"),
            },
            Self::ContextWord(addr) => format!("4-byte context register {addr:#x} unproven after regs seed and executed command-stream register writes"),
            Self::ShaderInput(gap) => match gap {
                SavedImageGap::ShWord(index) => format!("4-byte SH register {index:#x} missing from the register seed and packet writes"),
                SavedImageGap::StageSelect => "4-byte VGT_SHADER_STAGES_EN context register missing; cannot select the guest shader bank".into(),
                SavedImageGap::LegacyStages(stages) => format!("guest legacy-stage PGM/RSRC2/user SGPR layout not proved for VGT_SHADER_STAGES_EN={stages:#x}"),
                SavedImageGap::Program(addr, name) => format!("guest shader instruction range at {addr:#x} unproven ({name}); checked shader registration and saved code blocks"),
                SavedImageGap::Plan(addr) => format!("T# source words or scalar load addresses unproven in shader at {addr:#x}"),
                SavedImageGap::ShortDescriptor(addr) => format!("MIMG at {addr:#x} reads only T# bytes 0..16; extended allocation fields (pitch or slices, resource mips and DCC) in bytes 16..32 are unavailable"),
                SavedImageGap::Table(addr, name) => format!("T# table pointer, byte extent or 32-byte entry grid unproven ({name}, address evidence {addr:?})"),
                SavedImageGap::TableBytes(start, end) => format!("no complete saved T# slots in guest bytes {start:#x}..{end:#x}; checked frame blocks, submission pages and executed packet writes"),
                SavedImageGap::Word(word, addr, name) => format!("T# dword {word} (descriptor bytes {}..{}) unproven ({name}, address evidence {addr:?}); checked saved blocks and submission page versions", word * 4, (word + 1) * 4),
            },
            Self::Stream(name) => format!("{name}; checked regs seed, NFTRACE1 buffers and frame block index"),
            Self::ClockJoin => "8-byte kernel map generation at the NFTRACE1 command and queue/packet position at same-generation register/retire boundaries absent".into(),
            Self::RegistrationExtent => "8-byte guest end and layout variant of a base-only mapplane registration absent; command geometry alone does not identify that variant".into(),
            Self::RegistrationExtentAndClock => "base-only mapplane guest end and layout variant absent; NFTRACE1 also lacks the command's kernel generation and order within that generation".into(),
            Self::RegistrationAbsent => "mapplane image, aspect, guest start/end and registration generation for the command absent".into(),
            Self::RegistrationMismatch => "saved command span differs from the mapplane spans at that image, aspect and start; missing a matching registration entry or an explicit layout-variant association".into(),
            Self::RegistrationVariant => "mapplane variant identity joining the command's guest layout to one of several equal-address lifetimes absent; NFTRACE1 has no command generation or same-generation order to separate them".into(),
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
    pub clock: Option<Span>,
    pub run: Option<Run>,
    // Geometry known at the hold can resolve a base-only hold declaration.
    hold: Vec<Geometry>,
}

impl SavedPlaneIndex {
    pub(super) fn read(save: &Arc<Save>, frame: usize, generation: u64) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_SCAN: AtomicU64 = AtomicU64::new(1);
        let mut index = Self {
            // replay.rs takes both bounds around the recording. NFTRACE1
            // records queue and packet order, but no intermediate map clock.
            clock: save.meta.maps[frame].as_ref().map(|maps| (maps.gen0, maps.gen1)),
            run: Some(Run::Replay { capture: NEXT_SCAN.fetch_add(1, Ordering::Relaxed) }),
            ..Self::default()
        };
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
    held: bool,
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

    fn possibly_during(self, (first, last): Span) -> bool {
        self.key.generation <= last && self.last.is_none_or(|retire| first <= retire)
    }

    fn throughout(self, (first, last): Span) -> bool {
        // The start hold precedes all saved commands (gpu/replay.rs).
        // Other register/retire events with a boundary generation can occur
        // on either side of a command in that generation (NFTRACE1).
        (self.key.generation < first || (self.held && self.key.generation == first))
            && self.last.is_none_or(|retire| last < retire)
            && self.uncertain_after.is_none_or(|retire| last < retire)
    }
}

pub(super) type Address = (u64, u32, u64);

impl SavedPlaneKey {
    pub(super) fn address(self) -> Address {
        (self.image, self.aspect, self.start)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CommandJoin {
    Exact(SavedPlaneKey),
    Depends(Residual),
    Residual(Residual),
}

impl CommandJoin {
    pub(super) fn absence(self, evidence: PlaneEvidence, run: Run) -> Option<AbsentInputProof<'static>> {
        use SearchResult::Absent;
        use SearchSource::*;
        let reason = match self { Self::Depends(reason) => reason, _ => return None };
        let PlaneSource::Command { queue, seq, ordinal } = evidence.key.source else { return None };
        // These fields identify the *consumer* of the absent join operand.
        // `generation` here is the recorded hold generation on PlaneEvidence.
        // It supplies no intermediate clock value for the command itself.
        let command = At { queue, seq, submit: 0, packet: 0 }.cmd();
        let consumer = Occurrence { command, version: ordinal as u64, generation: evidence.key.generation };
        const CLOCK_SEARCH: &[(SearchSource, SearchResult<'static>)] = &[
            (CommandCapture, Absent("NFTRACE1 records queue, buffer and submission order without a per-command kernel map generation")),
            (HostMappings, Absent("MapsMeta.gen0/gen1 bracket the frame; a map operation's generation identifies that operation only")),
            (RunAllWriterVersions, Absent("the isolated scan cannot join writer versions to a kernel counter never serialized in NFTRACE1")),
            (StagingAliasPlaneLifetimes, Absent("mapplane registers and retires have map generations without command sequence numbers")),
            (GpuResources, Absent("the kernel map generation is host metadata outside shader and image bytes")),
        ];
        const VARIANT_SEARCH: &[(SearchSource, SearchResult<'static>)] = &[
            (CommandCapture, Absent("NFTRACE1 has no per-command image-registration variant ID")),
            (HostMappings, Absent("map records name guest and physical intervals, without image variants")),
            (RunAllWriterVersions, Absent("writer versions identify memory writes; they have no captured image-registration variant ID")),
            (StagingAliasPlaneLifetimes, Absent("mapplane entries can repeat image, aspect, start and end; the variant ID is absent")),
            (GpuResources, Absent("the captured variant is host registration metadata outside GPU plane bytes")),
        ];
        let (operand, writer, searched) = match reason {
            Residual::ClockJoin | Residual::RegistrationExtentAndClock => (
                "NFTRACE1 per-command kernel map generation (u64)", "NFTRACE1 command capture writer", CLOCK_SEARCH),
            Residual::RegistrationVariant => (
                "NFTRACE1 per-command image-registration variant ID", "NFTRACE1 command capture and mapplane registration writers", VARIANT_SEARCH),
            _ => return None,
        };
        Some(AbsentInputProof {
            row: BACKING_ROW, run, operand, bytes: None, consumer, writer: None,
            expected_writer: writer, searched, reference: "NFTRACE1 trace.rs and savefmt.rs MapPlane",
        })
    }
}

pub(super) fn join_command(
    evidence: PlaneEvidence,
    clock: Option<Span>,
    lifetimes: &[Lifetime],
) -> CommandJoin {
    let key = evidence.key;
    let Some(end) = key.end else {
        return CommandJoin::Residual(evidence.missing.unwrap_or(Residual::PlaneIdentity));
    };
    let mut at_address = lifetimes.iter()
        .filter(|lifetime| lifetime.key.address() == key.address())
        .filter(|lifetime| clock.is_none_or(|window| lifetime.possibly_during(window)))
        .peekable();
    if at_address.peek().is_none() {
        return CommandJoin::Residual(Residual::RegistrationAbsent);
    }
    let mut compatible = at_address.filter(|lifetime| lifetime.key.end.is_none_or(|other| other == end));
    let Some(first) = compatible.next() else {
        return CommandJoin::Residual(Residual::RegistrationMismatch);
    };
    if compatible.next().is_some() {
        return CommandJoin::Depends(Residual::RegistrationVariant);
    }
    let fixed = clock.is_some_and(|window| first.throughout(window));
    // MapPlane supplies the lifetime. The command supplies a layout, not a
    // registration event. The tuple is an exact join only when the complete
    // logged range agrees and one matching lifetime covers the command window.
    match (first.key.end, fixed) {
        (Some(_), true) => CommandJoin::Exact(first.key),
        (Some(_), false) => CommandJoin::Depends(Residual::ClockJoin),
        (None, true) => CommandJoin::Depends(Residual::RegistrationExtent),
        (None, false) => CommandJoin::Depends(Residual::RegistrationExtentAndClock),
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
            held: observation.change == PlaneChange::Hold,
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

fn surface(image: u64, aspect: Aspect, start: u64, desc: SurfaceDesc, samples: u32) -> Geometry {
    let bytes = if start == 0 {
        Err("saved_surface_base_zero")
    } else {
        target_spec::extent_bytes_with_samples(&desc, samples)
    };
    Geometry::range(image, aspect, start, bytes, surface_layout(Ok(desc), samples, false))
}

fn base(regs: &Regs, low: u32, high: u32) -> u64 {
    (u64::from(regs.by_addr(low)) << 8) | (u64::from(regs.by_addr(high) & 0xff) << 40)
}

fn cb_element_bytes(format: u32) -> Option<u32> {
    // AMD PAL gfx9_plus_merged_enum.h ColorFormat. The packed fields name
    // their widths; number type, endian and component swap do not add bytes.
    Some(match format {
        1 => 1,
        2 | 3 | 16..=19 => 2,
        4..=10 | 20 | 21 | 24 | 30 | 31 => 4,
        11 | 12 | 22 => 8,
        14 => 16,
        _ => return None,
    })
}

fn colour(regs: &Regs, slot: u32, gaps: &mut Gaps) -> Result<Vec<Geometry>, Residual> {
    // AMD gfx103.json CB_COLORn_INFO.FORMAT, BASE and BASE_EXT. The target
    // shape also includes the slices named by peers on the same base.
    let info_addr = target_spec::color_info_addr(slot);
    if let Some(gap) = missing(regs, [info_addr]) {
        return Err(gap);
    }
    let info = regs.by_addr(info_addr);
    let format = (info >> 2) & 0x1f;
    if format == 0 {
        return Ok(Vec::new());
    }
    let offset = 0x3c * slot;
    let [low, high, view, attr3] = target_spec::color_view_inputs(slot);
    let cmask = (0x28c7c + offset, 0x28e60 + 4 * slot);
    let fmask = (0x28c84 + offset, 0x28e80 + 4 * slot);
    let attr2 = 0x28ec0 + 4 * slot;
    let attrib = 0x28c74 + offset;
    if let Some(gap) = missing(regs, [low, high, view, attr2, attr3, attrib]) {
        return Err(gap);
    }
    let image = base(regs, low, high);
    let (view, a2, a3, attrib) = (regs.by_addr(view), regs.by_addr(attr2), regs.by_addr(attr3), regs.by_addr(attrib));
    let layout = (|| {
        // AMD PAL gfx9ColorTargetView.cpp InitCommonImageView: MAX_MIP is
        // the absolute last mip, and MIP0_WIDTH/HEIGHT are the base extent.
        // For a 2D image, InitImageView sets MIP0_DEPTH to arraySize - 1.
        let (first, last) = target_spec::color_view_slices(view);
        let max_mip = a2 >> 28;
        if (view >> 26) & 0xf > max_mip {
            return Err(Residual::CommandLayout("saved_cb_view_mip"));
        }
        if last < first {
            return Err(Residual::CommandLayout("saved_cb_view_slices"));
        }
        if (a3 >> 24) & 3 != 1 {
            return Err(Residual::CommandLayout("saved_cb_resource_type_layout"));
        }
        let mut layers = (last + 1).max((a3 & 0x1fff) + 1);
        for peer in (0..8).filter(|&peer| peer != slot) {
            let peer_info = target_spec::color_info_addr(peer);
            if let Some(gap) = missing(regs, [peer_info]) {
                return Err(gap);
            }
            if (regs.by_addr(peer_info) >> 2) & 0x1f == 0 {
                continue;
            }
            let [lo, hi, peer_view, peer_attr3] = target_spec::color_view_inputs(peer);
            if let Some(gap) = missing(regs, [lo, hi]) {
                return Err(gap);
            }
            if base(regs, lo, hi) == image {
                if let Some(gap) = missing(regs, [peer_view, peer_attr3]) {
                    return Err(gap);
                }
                layers = layers.max(target_spec::color_view_slices(regs.by_addr(peer_view)).1 + 1)
                    .max((regs.by_addr(peer_attr3) & 0x1fff) + 1);
            }
        }
        let bytes = cb_element_bytes(format).ok_or(Residual::CommandLayout("saved_cb_format_element_size"))?;
        let format = target_spec::layout_format(bytes).ok_or(Residual::CommandLayout("saved_cb_format_element_size"))?;
        let fragments = (attrib >> 15) & 3;
        if (attrib >> 12) & 7 != fragments {
            return Err(Residual::CommandLayout("saved_cb_eqaa_plane_layout"));
        }
        Ok((SurfaceDesc { sw_mode: (a3 >> 14) & 0x1f, format, width: ((a2 >> 14) & 0x3fff) + 1,
            height: (a2 & 0x3fff) + 1, levels: max_mip + 1, slices: layers, linear_pitch: None }, 1 << fragments, bytes))
    })();
    let mut planes = vec![match layout {
        Ok((desc, samples, _)) => surface(image, Aspect::COLOR, image, desc, samples),
        Err(reason) => Geometry::unknown(image, Aspect::COLOR, image, reason),
    }];
    for (lo, hi) in [cmask, fmask] {
        if let Some(gap) = missing(regs, [lo, hi]) {
            note(gaps, gap);
            continue;
        }
        let addr = base(regs, lo, hi);
        if addr != 0 {
            planes.push(Geometry::unknown(
                image,
                Aspect::METADATA,
                addr,
                Residual::MetadataLayout,
            ));
        }
    }
    if info & (1 << 28) != 0 {
        let [lo, hi] = target_spec::color_dcc_inputs(slot);
        if let Some(gap) = missing(regs, [lo, hi]) {
            note(gaps, gap);
        } else {
            let start = base(regs, lo, hi);
            let pipe_aligned = a3 & (1 << 30) != 0;
            let shortfall = metaclear::name::EXTENT_UNPROVEN;
            let bytes = layout.map_err(|_| shortfall).and_then(|(desc, samples, bytes)| {
                if start == 0 || samples != 1 { return Err(shortfall); }
                let tail = if desc.levels == 1 { 1 } else {
                    let layout = NativeLayout::for_game(&SurfaceDesc { slices: 1, ..desc })
                        .map_err(|why| why.name())?;
                    layout.mips.iter().position(|m| m.tail.is_some()).map_or(desc.levels, |m| m as u32)
                };
                metaclear::dcc_size_chain(desc.width, desc.height, desc.slices, bytes, desc.sw_mode,
                    pipe_aligned, (a3 >> 24) & 3, a3 & (1 << 13) != 0, desc.levels, tail)
            });
            planes.push(Geometry::range(image, Aspect::METADATA, start, bytes,
                Some(Layout::Dcc { swizzle: (a3 >> 14) & 0x1f, pipe_aligned })));
        }
    }
    Ok(planes)
}

fn depth(regs: &Regs, gaps: &mut Gaps) -> Result<Vec<Geometry>, Residual> {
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
    let zfmt = zinfo & 3;
    let depth_base = [0x28048, 0x28068];
    let stencil_base = [0x2804c, 0x2806c];
    let [lo, hi] = if zfmt != 0 { depth_base } else { stencil_base };
    if let Some(gap) = missing(regs, [lo, hi, 0x28008, 0x2801c]) {
        return Err(gap);
    }
    let image = base(regs, lo, hi);
    let size = regs.by_addr(0x2801c);
    let samples = 1 << ((zinfo >> 2) & 3);
    // AMD PAL gfx9DepthStencilView.cpp InitRegisters writes the base
    // subresource size and InitRegistersCommon sets MIPID and MAXMIP.
    let view = regs.by_addr(0x28008);
    let max_mip = (zinfo >> 16) & 0xf;
    let desc = |format, sw_mode, slices| SurfaceDesc { sw_mode, format, width: (size & 0x3fff) + 1,
        height: ((size >> 16) & 0x3fff) + 1, levels: max_mip + 1, slices, linear_pitch: None };
    let (first, last) = target_spec::depth_view_slices(view);
    let slices = if (view >> 26) & 0xf > max_mip {
        Err(Residual::CommandLayout("saved_db_view_mip"))
    } else if last < first {
        Err(Residual::CommandLayout("saved_db_view_slices"))
    } else {
        Ok(last + 1)
    };
    let mut planes = Vec::new();
    if zfmt != 0 {
        // AMD gfx103.json ZFormat, and AddrLib AddrDepthFormat. The 24-bit
        // DB format needs a proved guest storage layout of its own.
        let format = match zfmt {
            1 => Ok(14), // 2-byte layout element
            3 => Ok(56), // 4-byte layout element
            _ => Err(Residual::CommandLayout("saved_db_z24_layout")),
        };
        let plane = match format.and_then(|fmt| slices.map(|n| desc(fmt, (zinfo >> 4) & 0x1f, n))) {
            Ok(desc) => surface(image, Aspect::DEPTH, image, desc, samples),
            Err(reason) => Geometry::unknown(image, Aspect::DEPTH, image, reason),
        };
        planes.push(plane);
    }
    if sinfo & 1 != 0 {
        if let Some(gap) = missing(regs, stencil_base) {
            note(gaps, gap);
        } else {
            let start = base(regs, stencil_base[0], stencil_base[1]);
            planes.push(match slices {
                Ok(n) => surface(image, Aspect::STENCIL, start, desc(1, (sinfo >> 4) & 0x1f, n), samples),
                Err(reason) => Geometry::unknown(image, Aspect::STENCIL, start, reason),
            });
        }
    }
    if target_spec::depth_htile_enabled(zinfo) {
        if let Some(gap) = missing(regs, [0x28014, 0x28078, 0x28abc]) {
            note(gaps, gap);
        } else {
            let htile = target_spec::htile_layout(regs, sinfo);
            let swizzle = (zinfo >> 4) & 0x1f;
            let shortfall = metaclear::name::EXTENT_UNPROVEN;
            let bytes = slices.map_err(|_| shortfall).and_then(|n| {
                // Same extent as AddrLib HwlComputeHtileInfo, including its
                // fixed sample argument. VRS metadata has a separate encoding.
                if htile.base == 0 || htile.vrs_encoding != 0 { return Err(shortfall); }
                if max_mip != 0 { return Err("saved_db_htile_mip_chain"); }
                let desc = desc(1, swizzle, n);
                metaclear::htile_size(desc.width, desc.height, n, swizzle, htile.pipe_aligned)
            });
            planes.push(Geometry::range(image, Aspect::METADATA, htile.base, bytes, Some(Layout::Htile {
                swizzle, pipe_aligned: htile.pipe_aligned, stencil_disabled: htile.stencil_disabled,
            })));
        }
    }
    Ok(planes)
}

fn targets(regs: &Regs, gaps: &mut BTreeMap<Residual, usize>) -> TargetGeometries {
    let mut targets = Vec::with_capacity(9);
    let mut record = |role, result: Result<Vec<Geometry>, Residual>, gaps: &mut Gaps| match result {
        Ok(planes) => targets.push((role, planes)),
        Err(gap) => note(gaps, gap),
    };
    for slot in 0..8 {
        let result = colour(regs, slot, gaps);
        record(Role::Colour(slot), result, gaps);
    }
    let result = depth(regs, gaps);
    record(Role::Depth, result, gaps);
    targets
}

fn texture(t: &Tsharp) -> Vec<Geometry> {
    if t.raw == [0; 8] {
        return Vec::new();
    }
    // T# FORMAT names the stored element, not its attachment producer.
    // The guest texture uses COLOR unless an attachment supplies its own
    // depth/stencil aspect separately (DB or recorded producer evidence).
    let layout = tsharp::saved_texture_layout(t);
    let data = match layout {
        Ok((desc, samples)) => {
            let volume = t.ty == 10;
            let bytes = if volume {
                NativeLayout::for_game_3d(&desc)
                    .map(|layout| layout.slice_size).map_err(|reason| reason.name())
            } else if samples != 1 {
                MsaaLayout::for_game(&desc, samples)
                    .map(|layout| layout.slice_size * u64::from(desc.slices)).map_err(|reason| reason.name())
            } else {
                target_spec::extent_bytes_with_samples(&desc, samples)
            };
            Geometry::range(t.base, Aspect::COLOR, t.base, bytes, surface_layout(Ok(desc), samples, volume))
        }
        Err(name) => Geometry::unknown(t.base, Aspect::COLOR, t.base, Residual::CommandLayout(name)),
    };
    let mut planes = vec![data];
    // RDNA2 ISA Table 45: Compression Enable and Meta Data Address are
    // recorded even when the texel layout or the DCC size is unproven.
    if let Some((start, _)) = images::texture_dcc_write_void(&t.raw, None) {
        let bytes = layout.and_then(|(desc, samples)| tsharp::saved_texture_dcc(t, desc, samples));
        planes.push(Geometry::range(t.base, Aspect::METADATA, start, bytes, Some(Layout::Dcc {
            swizzle: t.sw_mode,
            pipe_aligned: t.raw[6] & images::DCC_PIPE_ALIGNED != 0,
        })));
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
    covered: RangeSet,
}

impl Arena for SavedArena {
    fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> {
        Err("saved_plane_scan_has_no_device")
    }

    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if self.gpu_written(range) {
            return Err("saved_guest_gpu_writer_bytes");
        }
        if self.save_hole(range).is_some() {
            return Err("saved_guest_range_unproven");
        }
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
    images: SavedImages,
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
        host.set_mirror(true);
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
        let table = Arc::new(LiveTable::new(Arc::new(runs), live.clone()));
        let registry = Arc::new(SavedRegistry::new(host.clone(), table));
        let mut written = RangeSet::default();
        for (lo, hi) in save
            .gpu_writes(frame)
            .map_err(|_| "saved_gpu_write_ranges_unreadable")?
            .unwrap_or_default()
        {
            written.add(lo, hi);
        }
        let versions = Arc::new(
            save.cpu_versions(frame)
                .map_err(|_| "saved_cpu_versions_unreadable")?
                .unwrap_or_default(),
        );
        for version in versions.iter() {
            live.add(version.page, version.page + CPUV_PAGE as u64);
        }
        let arena = SavedArena {
            host: host.clone(),
            changes: host.versions(),
            holes: save.meta.holes[frame].clone(),
            written,
            versions,
            covered: live,
            subs: submission_map(&records),
        };
        let pages =
            CpuPages::new(arena.versions.clone(), &arena.holes, arena.subs.clone()).map(Arc::new);
        let scan = Arc::new(Mutex::new(Self {
            arena,
            images: SavedImages::new(registry),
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
                // NFTRACE1 puts the captured per-queue submission number
                // in base. CPUV indexes this value through submission_map.
                KIND_SUBMISSION_START => reader.counts.submits = r.base,
                KIND_INDIRECT_BUFFER | KIND_SUBMISSION_BUFFER => {
                    let Some(end) = r.base.checked_add(4 * r.words.len() as u64) else {
                        note(&mut scan.lock().gaps, Residual::Stream("saved_trace_buffer_range"));
                        continue;
                    };
                    host.put(r.base, &r.words);
                    scan.lock().arena.covered.add(r.base, end);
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

    fn command(&mut self, c: &CommandCtx) {
        self.arena.covered.union_with(&self.arena.host.take_mirrored());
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
        let stages: &[Stage] = if dispatch {
            &[Stage::Compute]
        } else {
            &[Stage::Vertex, Stage::Fragment]
        };
        for &stage in stages {
            self.stage(at, stage, c.regs);
        }
    }

    fn stage(&mut self, at: At, stage: Stage, regs: &Regs) {
        let mem = StageMem {
            arena: &self.arena,
            images: &NoSurfaces,
            sub: self.arena.subs.get(&(at.queue, at.submit)).copied(),
            shaders: None,
        };
        let mut inputs = Vec::new();
        let result = self.images.read(stage, regs, &mem, &self.arena.covered, |binding, slot, input| {
            inputs.push((binding, slot, input));
        });
        for (binding, slot, input) in inputs {
            match input {
                Ok(t) => {
                    let geometries = self.textures.entry(t.raw).or_insert_with(|| texture(&t)).clone();
                    self.observe(at, Role::Texture { stage: stage.index(), binding, slot }, geometries);
                }
                Err(gap) => note(&mut self.gaps, Residual::ShaderInput(gap)),
            }
        }
        if let Err(gap) = result {
            note(&mut self.gaps, Residual::ShaderInput(gap));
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
    fn saved_plane_join_proves_the_exact_missing_command_field() {
        let held = MapPlane { generation: 1, image: BASE, aspect: Aspect::COLOR.as_raw(),
            start: BASE, end: Some(BASE + 0x10000), change: PlaneChange::Hold };
        let evidence = PlaneEvidence {
            key: SavedPlaneKey { generation: 1, source: PlaneSource::Command { queue: GFX, seq: 7, ordinal: 2 },
                image: held.image, aspect: held.aspect, start: held.start, end: held.end },
            missing: None,
        };
        let run = Run::Fixture;
        let exact = lifetimes(&[held], |_| None);
        assert!(matches!(join_command(evidence, Some((1, 4)), &exact), CommandJoin::Exact(_)));
        assert!(join_command(evidence, Some((1, 4)), &exact).absence(evidence, run).is_none());

        let retired = MapPlane { generation: 3, change: PlaneChange::Retire, ..held };
        let ambiguous_clock = lifetimes(&[held, retired], |_| None);
        let clock = join_command(evidence, Some((1, 4)), &ambiguous_clock).absence(evidence, run).unwrap();
        assert_eq!(clock.operand, "NFTRACE1 per-command kernel map generation (u64)");
        assert_eq!(clock.consumer.version, 2);
        assert_eq!(clock.searched.len(), 5);

        let registered = MapPlane { generation: 2, change: PlaneChange::Register, ..held };
        let ambiguous_variant = lifetimes(&[held, registered], |_| None);
        let variant = join_command(evidence, Some((1, 4)), &ambiguous_variant).absence(evidence, run).unwrap();
        assert_eq!(variant.operand, "NFTRACE1 per-command image-registration variant ID");
        assert_eq!(variant.consumer, clock.consumer);
        assert!(variant.searched.iter().all(|(_, found)| matches!(found, SearchResult::Absent(_))));
    }

    #[test]
    fn saved_plane_target_and_texture_extents_use_layout_fields() {
        let mut regs = Regs::new();
        set(&mut regs, 0x28c60, (BASE >> 8) as u32);
        set(&mut regs, 0x28c70, (12 << 2) | (7 << 8));
        set(&mut regs, 0x28ec0, (15 << 14) | 15);
        set(&mut regs, 0x28ee0, (27 << 14) | (1 << 24));
        let mut gaps = Gaps::new();
        let cb = colour(&regs, 0, &mut gaps).unwrap()[0];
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
        let db = depth(&regs, &mut gaps).unwrap();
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
        assert_eq!(depth(&regs, &mut gaps).unwrap(), db[..1]);
        assert_eq!(gaps, [(Residual::ContextWord(0x28078), 1)].into());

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

    #[test]
    fn saved_plane_cb_and_db_allocations_use_the_guest_mip_chain() {
        let mut regs = Regs::new();
        let mut gaps = Gaps::new();
        let cb_base = BASE;
        set(&mut regs, 0x28c60, (cb_base >> 8) as u32);
        set(&mut regs, 0x28c70, 10 << 2);
        set(&mut regs, 0x28ee0, (27 << 14) | (1 << 24));
        let cb_dimensions = (1023 << 14) | 511;
        set(&mut regs, 0x28ec0, 4 << 28 | cb_dimensions);
        let db_base = BASE + 0x400000;
        set(&mut regs, 0x28048, (db_base >> 8) as u32);
        set(&mut regs, 0x2801c, 1023 | (511 << 16));
        let zinfo = 3 | (24 << 4) | (4 << 16);
        set(&mut regs, 0x28040, zinfo);
        for mip in 0..16 {
            set(&mut regs, 0x28c6c, mip << 26);
            set(&mut regs, 0x28008, mip << 26);
            // The engine's own target decode takes a level inside the chain (covcb2t2m) and names one past it.
            assert_eq!(target_spec::color_target_view(mip << 26, 0, 4 << 28 | cb_dimensions, 1 << 24).is_ok(), mip <= 4);
            assert_eq!(target_spec::depth_target_view(mip << 26, zinfo, 1023 | (511 << 16)).is_ok(), mip <= 4);
            let cb = colour(&regs, 0, &mut gaps).unwrap()[0];
            let db = depth(&regs, &mut gaps).unwrap()[0];
            for (plane, start, swizzle, bad_lod) in [
                (cb, cb_base, 27, "saved_cb_view_mip"),
                (db, db_base, 24, "saved_db_view_mip"),
            ] {
                if mip <= 4 {
                    let desc = SurfaceDesc { sw_mode: swizzle, format: 56, width: 1024, height: 512,
                        levels: 5, slices: 1, linear_pitch: None };
                    let expected = NativeLayout::for_game(&desc).unwrap().slice_size;
                    assert_eq!(plane.end, Some(start + expected));
                    assert!(matches!(plane.layout, Some(Layout::Surface { desc: SurfaceDesc { levels: 5, .. }, .. })));
                } else {
                    assert_eq!(plane.missing, Some(Residual::CommandLayout(bad_lod)));
                }
            }
        }
        set(&mut regs, 0x28c6c, 1);
        set(&mut regs, 0x28008, 1);
        assert_eq!(colour(&regs, 0, &mut gaps).unwrap()[0].missing, Some(Residual::CommandLayout("saved_cb_view_slices")));
        assert_eq!(depth(&regs, &mut gaps).unwrap()[0].missing, Some(Residual::CommandLayout("saved_db_view_slices")));
    }

    #[test]
    fn saved_plane_layout_survives_refused_view_and_binding_states() {
        let cb_widths = [0, 1, 2, 2, 4, 4, 4, 4, 4, 4, 4, 8, 8, 0, 16, 0,
            2, 2, 2, 2, 4, 4, 8, 0, 4, 0, 0, 0, 0, 0, 4, 4];
        for (format, bytes) in cb_widths.into_iter().enumerate() {
            assert_eq!(cb_element_bytes(format as u32), (bytes != 0).then_some(bytes));
        }
        let mut regs = Regs::new();
        set(&mut regs, 0x28c60, (BASE >> 8) as u32);
        set(&mut regs, 0x28ec0, (15 << 14) | 15);
        set(&mut regs, 0x28ee0, (27 << 14) | (1 << 24));
        set(&mut regs, 0x28c70, (10 << 2) | 3); // CB endian swap is a bind refusal.
        assert!(images::color_target_spec(&regs, 0).is_err());
        let mut gaps = Gaps::new();
        let cb = colour(&regs, 0, &mut gaps).unwrap();
        assert!(cb[0].end.is_some());
        // CB storage size is unchanged by each endian, number type and swap.
        for bits in 0..4 {
            for kind in 0..8 {
                for swap in 0..4 {
                    set(&mut regs, 0x28c70, (10 << 2) | bits | (kind << 8) | (swap << 11));
                    assert_eq!(colour(&regs, 0, &mut gaps).unwrap(), cb);
                }
            }
        }

        set(&mut regs, 0x2804c, ((BASE + 0x40000) >> 8) as u32);
        set(&mut regs, 0x28048, (BASE >> 8) as u32);
        set(&mut regs, 0x2801c, 127 | (127 << 16));
        set(&mut regs, 0x28044, (1 << 29) | (24 << 4) | 1);
        for fmt in 0..4 {
            set(&mut regs, 0x28040, (24 << 4) | fmt);
            let db = depth(&regs, &mut gaps).unwrap();
            let stencil = db.last().unwrap();
            assert_eq!(stencil.aspect, Aspect::STENCIL);
            assert!(stencil.end.is_some());
            match fmt {
                0 => assert_eq!(db.len(), 1),
                2 => assert_eq!(db[0].missing, Some(Residual::CommandLayout("saved_db_z24_layout"))),
                _ => assert!(db[0].end.is_some()),
            }
            // (FORMAT 0 with stencil is the stencil alone since covdbz4: a target on every device report, held as the stencil alone or in a
            // combined format; FORMAT 1 with stencil maps to D16S8 since covdbz2 and is held as the process's device offers it, so its bind
            // depends on the device report this process has and is judged by `covdbz4_held_every_guest_with_made_up_offers`.)
            if fmt == 0 {
                assert!(images::depth_target_spec(&regs).is_ok(), "fmt {fmt}");
            }
        }

        let raw = [(BASE >> 8) as u32, (BASE >> 40) as u32 | (56 << 20), (15 >> 2) | (15 << 14),
            (9 << 28) | (27 << 20), 0, 0, 0, 0];
        let tex = texture(&Tsharp::decode(&raw));
        assert!(tex[0].end.is_some());
        for selector in 0..8 {
            let mut view = raw;
            view[3] |= selector << 6;
            assert_eq!(texture(&Tsharp::decode(&view)), tex);
        }
        let mut reserved = raw;
        reserved[3] |= 3; // RDNA2 Table 45 DST_SEL: selector 3 is SQ_SEL_RESERVED_1, read as ONE (covdesc2t2); 2 is N_BC_1, one (covdesc2t R5).
        assert!(images::texture_spec(&reserved).is_ok());
        assert_eq!(texture(&Tsharp::decode(&reserved)), tex);
        for ty in 0..16 {
            let mut descriptor = raw;
            descriptor[3] = (descriptor[3] & 0x0fff_ffff) | (ty << 28);
            let decoded = Tsharp::decode(&descriptor);
            let layout = tsharp::saved_texture_layout(&decoded);
            match ty {
                0..=7 => assert_eq!(layout, Err(images::name::TEXTURE_TYPE)),
                // (covdesc2t R6: a 1D T# in a mode of the 1D mask, 27 here, is the 2D layout of height 1.)
                8 | 12 => assert!(layout.is_ok(), "{ty}: {layout:?}"),
                14 | 15 => {
                    assert_eq!(layout, Err(images::name::TEXTURE_MSAA_RANGE));
                    for log_samples in 1..=3 {
                        descriptor[3] = (descriptor[3] & !(0xf << 16)) | (log_samples << 16);
                        descriptor[5] = log_samples << 4;
                        assert_eq!(tsharp::saved_texture_layout(&Tsharp::decode(&descriptor)).unwrap().1, 1 << log_samples);
                    }
                }
                _ => assert!(layout.is_ok(), "{ty}: {layout:?}"),
            }
        }
    }
}
