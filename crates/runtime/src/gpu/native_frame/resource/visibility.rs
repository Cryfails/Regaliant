//! I derives destinations from actual bindings and proven shader access.
//! B stores blockers in A's history, checks them through Visibility for both
//! CPU and GPU, and calls J for submission, waits and pending effects. No
//! consumer may bypass an unknown writer. Resolve descriptor words through
//! the device resolver before narrowing a GPU-produced address. Keep the
//! original refusal and dependencies until a new proof commits atomically.
//!
//! Disjoint virtual ranges alone do not exclude an alias. Pin every physical
//! run under one map generation. On any stale descriptor, map, alias set,
//! writer or CPU stamp, re-resolve or refuse. A partial replacement releases
//! only its intersecting pieces. A zero indirect count still needs real bytes.

use super::super::{
    compute::{At, GuestRange},
    issue::seam::{BufRef, RangeMark},
};
use super::{Access, Backing, Dependency, Operation, Region, VersionId};
use rdna::analysis::Resource;
use std::sync::Arc;

/// Descriptor identity at the failed command. Reuse shader resource kind,
/// table and per-word provenance. words is absent for register-only sources.
/// generation must change on reuse even at the same address. Retain actual
/// input words or their producer dependencies until the resolver can run.
#[derive(Clone, Debug)]
pub(crate) struct Descriptor {
    pub program: u64,
    pub binding: u32,
    pub source: Arc<Resource>,
    pub words: Option<GuestRange>,
    pub captured: Arc<[u32]>,
    pub generation: u64,
    pub mark: RangeMark,
}

/// One pending descriptor input. A producer may itself have failed to
/// record, so its command occurrence can be known before a batch exists.
#[derive(Clone, Debug)]
pub(crate) struct Input {
    pub producer: At,
    pub bytes: GuestRange,
    pub op: Option<Operation>,
    pub version: Option<VersionId>,
}

/// I pins every piece of the generated record once for one consumer.
/// Launch and shader reads may overlap, but both use the same versions.
/// Never substitute the final contents of a reused argument address.
#[derive(Clone, Debug)]
pub(crate) struct IndirectRecord {
    pub consumer: Operation,
    pub record: GuestRange,
    pub launch: GuestRange,
    pub shader_reads: Arc<[GuestRange]>,
    pub pieces: Arc<[(GuestRange, VersionId)]>,
}

/// I and J check the actual copy receipt for each read, including a
/// cross-queue descriptor table. Recording order cannot supply this edge.
/// B keeps unresolved writes in the word book across flips. Neither a
/// flip nor a lack of new writes can discharge a dependency.
pub(crate) trait GeneratedInputs {
    fn descriptor_copy(&self, version: VersionId, bytes: GuestRange, reader: Operation)
        -> Result<Dependency, &'static str>;
    /// Check both uses through Visibility and A before consuming any.
    /// Cover the complete record. Refuse gaps or a changed producer.
    fn arguments(&self, record: &IndirectRecord) -> Result<Dependency, &'static str>;
}

/// Conservative destination. Exact describes an address, never a guarantee
/// of overwrite. Allocation limits the possible reach. Backings cover the
/// entire bound and aliases include other virtual mappings. Incomplete maps
/// cannot establish disjointness. Unbounded remains globally protective.
#[derive(Clone, Debug)]
pub(crate) enum Destination {
    Exact {
        region: Region,
        runs: Arc<[Backing]>,
        aliases: Arc<[Backing]>,
    },
    Allocation {
        bounds: GuestRange,
        runs: Arc<[Backing]>,
        aliases: Arc<[Backing]>,
    },
    Unbounded,
}

/// Identifies a single failing output, independent of packet-address reuse.
/// None for descriptor means the origin itself is unknown. Never guess one.
#[derive(Clone, Debug)]
pub(crate) struct UnresolvedDestination {
    pub at: At,
    pub output: u32,
    pub descriptor: Option<Descriptor>,
    pub reach: Destination,
    pub inputs: Arc<[Input]>,
    pub why: &'static str,
}

/// I owns inference and device resolution. Keep the original descriptor
/// version tied to its producer, including across queue and batch changes.
pub(crate) trait DestinationResolver {
    /// Bound a store from the real descriptor and analysis. Use Unbounded
    /// when the allocation cannot be established, never an empty interval.
    fn classify(&self, at: At, descriptor: &Descriptor) -> Result<Destination, &'static str>;
    /// Resolve actual device data after ordering all input producers. A
    /// changed version cannot substitute for the original descriptor.
    fn resolve(&mut self, store: &UnresolvedDestination, reader: Access) -> Result<Destination, &'static str>;
}

/// B's one CPU/GPU gate. Integrate with LiveBook, UnrunBook and hooks.
/// B takes the store lock inside these methods, so callers never hold it.
/// Run the resolver and wait outside the store lock. J resolves timeline
/// dependencies. Retry requires an entirely fresh query.
pub(crate) trait Visibility {
    /// Inspect all physical aliases and unresolved destinations. Ready means
    /// every overlapping writer is ordered and the requested data is valid.
    fn check(&self, access: Access, request: Region, runs: &[Backing]) -> Result<Dependency, &'static str>;
    /// Recheck descriptor and map under lock, narrow just this output in A's
    /// index and preserve the blocker on the remaining possible destinations.
    fn narrow(&self, previous: &UnresolvedDestination, resolved: Destination) -> Result<(), &'static str>;
    /// I requests exact GPU argument bytes. Require Use::Indirect and full
    /// current ordered coverage, then issue the native storage-to-indirect
    /// dependency through Recorder::buffer_use before consuming this BufRef.
    fn indirect(&self, reader: Operation, request: GuestRange, runs: &[Backing]) -> Result<BufRef, &'static str>;
}
