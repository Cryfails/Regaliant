//! Native reader guards shared by the ordinary walk and replay evidence.

use super::*;
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, Off, On, Provenance, RowKey, Run, WitnessBatch};
use std::cmp::Ordering;

#[derive(Clone, Copy)]
enum Kind { Exact, Premise, Varied }

#[derive(Clone, Copy)]
struct RowSpec {
    key: RowKey<'static>,
    kind: Kind,
    source: &'static str,
}

impl RowSpec {
    fn input(self, at: At, run: Run, class: &'static str) -> Option<Input> {
        let (scenario, class, provenance) = match self.kind {
            Kind::Exact => ("reader_command", "native", Provenance::Exact { facts: self.source }),
            Kind::Premise if self.key.check == "reader.packet.skip" => (
                "reader_only_disposition", "native",
                Provenance::Premise { missing: "reader-only disposition reached", preserved: self.source },
            ),
            Kind::Premise if run == Run::Fixture => (
                "reader_fixture_premise", "native",
                Provenance::Premise { missing: "command-time CPU-read visibility", preserved: self.source },
            ),
            Kind::Varied if run == Run::Fixture => (
                "reader_field_partition", class,
                Provenance::Varied { domain: self.source, representative: class,
                    preserved: "reader packet form and preceding native checks" },
            ),
            // The production consumer can observe the actual operand. Keep
            // that receipt distinct from the fixture's premise or variation.
            Kind::Premise | Kind::Varied => (
                "reader_observed", "native", Provenance::Exact { facts: self.source },
            ),
        };
        Some(Input {
            row: self.key, scenario, class,
            occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
            run, provenance, device_offer: 0, specialization: "native reader replay",
        })
    }
}

fn compare_class(function: u32, ordering: Ordering) -> &'static str {
    const CLASSES: [[&str; 3]; 7] = [
        ["func_0_lt", "func_0_eq", "func_0_gt"],
        ["func_1_lt", "func_1_eq", "func_1_gt"],
        ["func_2_lt", "func_2_eq", "func_2_gt"],
        ["func_3_lt", "func_3_eq", "func_3_gt"],
        ["func_4_lt", "func_4_eq", "func_4_gt"],
        ["func_5_lt", "func_5_eq", "func_5_gt"],
        ["func_6_lt", "func_6_eq", "func_6_gt"],
    ];
    CLASSES[function as usize][match ordering { Ordering::Less => 0, Ordering::Equal => 1, Ordering::Greater => 2 }]
}

pub(super) enum Guard<'a> {
    WalkSize(u32),
    WalkMapped(&'a dyn Host, u64, u64),
    WalkRoot(u32),
    WalkTracing(Option<&'a TraceWriter>),
    WalkPrefetch(bool),
    WalkTraceCopy(bool),
    WalkDone(u64, u64, bool, &'a dyn Host),
    WalkHeaderValid(&'a dyn Host, u64),
    WalkHeaderProof(bool),
    WalkOverrunValid(&'a dyn Host, u64, u64),
    WalkPacketValid(&'a dyn Host, u64, u64),
    WalkPayloadProof(bool),
    WalkViewOffer(&'a [u32]),
    WalkViewRoute(&'a Option<super::super::effects::Words>),
    WalkFetchCount(&'a [u32]),
    WalkRewind(u32, bool),
    WalkChainMapped(&'a dyn Host, u64, u64),
    WalkChainTraceOut(&'a Option<Fetched>),
    WalkChainPrefetch(bool),
    WalkChainTraceIn(bool),
    WalkTraceOut(&'a Option<Fetched>),
    LoadLayout(u64),
    LoadIndex(u32),
    LoadCount(u32),
    LoadMapped(&'a dyn Host, u64, u64),
    LoadVisible(bool),
    LoadVersion(Option<&'a CpuPages>, u64, u64),
    LoadReserve(&'a mut Vec<(u32, u32)>, usize),
    LoadView(&'a Option<super::super::effects::Words>),
    LoadApply(&'a mut Regs, Space, &'a [(u32, u32)]),
    PrivateSize(u32, u64),
    PrivateLodSize(u64),
    PrivateLodBuffer(u64),
    PrivatePush(u32),
    BranchFields(bool),
    BranchReserved(u32, u32, u32),
    BranchMapped(&'a dyn Host, u64),
    BranchVisible(bool),
    BranchCompare(u32, u64, u64),
    BranchChain(u32),
    BranchChainTarget(u64, u32),
    BranchCallTarget(u64, u32),
    SkipHook(bool),
    WalkType0Policy(bool),
    WalkOverrunPolicy(bool),
    WalkTailPolicy(bool),
}

impl Guard<'_> {
    fn rows(&self) -> &'static [RowSpec] {
        match self {
            Self::WalkSize(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.0a5c72b8d3d3.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "Recorded submission length; AMD PAL PM4_PFP_INDIRECT_BUFFER ib_size" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.295595ccd686.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AMD PAL PM4 packet fields and captured command extent" }],
            Self::WalkMapped(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.99a204a6e4dc.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "Saved command buffer range and reader Host::mapped" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.295595ccd686.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkRoot(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.eaff0556ffc8.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkTracing(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.802309428f19.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }],
            Self::WalkPrefetch(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.52161127636f.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.295595ccd686.3", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkTraceCopy(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.cd9272d958b6.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }],
            Self::WalkDone(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.9418cd837bd6.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8281ea86ed55.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkHeaderValid(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.b66a07b5fa21.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AMD PAL PM4_PFP_TYPE_3_HEADER and saved address space" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8281ea86ed55.3", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkHeaderProof(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.22c5eb92e424.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Premise, source: "Saved command prefetch extent and reader Host CPU view" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8281ea86ed55.4", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Premise, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkOverrunValid(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.a7e99be4b37e.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AMD PAL PM4_PFP_TYPE_3_HEADER count; saved address space" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.4acc39b78b49.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkPacketValid(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.9ca433cf86bc.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AMD PAL PM4_PFP_TYPE_3_HEADER count; saved address space" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8281ea86ed55.7", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkPayloadProof(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.c0fe50f81252.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Premise, source: "Saved command prefetch extent and reader Host CPU view" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8281ea86ed55.8", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkViewOffer(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.76e29ee7f99b.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }],
            Self::WalkViewRoute(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.167ac8c8bdb0.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.4acc39b78b49.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }],
            Self::WalkFetchCount(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.c5868caeac66.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }],
            Self::WalkRewind(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.9af12de249a3.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AMD PAL PM4_PFP_REWIND and native reader state" }],
            Self::WalkChainMapped(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.23e8383160ad.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AMD PAL PM4_PFP_INDIRECT_BUFFER chain and ib_size; saved address space" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8281ea86ed55.9", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkChainTraceOut(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.bbdea3be1e30.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }],
            Self::WalkChainPrefetch(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.fb5ac9799d85.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8281ea86ed55.10", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" }],
            Self::WalkChainTraceIn(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.4add3531b08a.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }],
            Self::WalkTraceOut(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.bbdea3be1e30.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" }],
            Self::LoadLayout(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_packet", check: "site.2cc3b04fb07b.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_packet", check: "reader.load.layout", part: "0", prerequisite: "applicable stage or decoded packet" }, kind: Kind::Varied, source: "AGC set_regs_indirect; reader::load_packet" }],
            Self::LoadIndex(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_packet", check: "site.0cdeb791a85c.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_packet", check: "site.9b5600c50ccd.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC sceAgcDcbSetRegistersIndirect; AMD PAL LOAD_*_REG_INDEX" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_packet", check: "reader.load.index", part: "0", prerequisite: "layout has three dwords" }, kind: Kind::Varied, source: "AMD PAL PM4 LOAD_*_REG_INDEX; AGC set_regs_indirect" }],
            Self::LoadCount(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.0493c9891025.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.4491e01ff59a.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC register pair count" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_packet", check: "reader.load.count", part: "0", prerequisite: "zero low address flags" }, kind: Kind::Varied, source: "AGC set_regs_indirect offset/value pairs" }],
            Self::LoadMapped(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.ebaf688bb66b.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.4491e01ff59a.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC register pair table extent" }],
            Self::LoadVisible(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.0c697116a620.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Premise, source: "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.4491e01ff59a.3", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Premise, source: "AGC register pair table and saved CPU read proof" }],
            Self::LoadVersion(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.e54c329a7c26.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command-time CPU page versions" }],
            Self::LoadReserve(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.173aabbbd824.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC register pair count; actual scratch reservation result" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.4491e01ff59a.4", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC register pair count; actual scratch reservation result" }],
            Self::LoadView(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.c7462ec1c7c0.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC register pair table and command-time CPU page versions" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.fa8c81009230.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC register pair table and command-time CPU page versions" }],
            Self::LoadApply(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs", check: "site.1e7d4dac0af4.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Varied, source: "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX; reader register file" }],
            Self::PrivateSize(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.60488cb72cb5.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC private packet writers and their argument lists" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.d489c1d68286.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC private packet layout and the native reader return value" }],
            Self::PrivateLodSize(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.634af2c8dc9d.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcDcbGetLodStats emits four arguments" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.d489c1d68286.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC sceAgcDcbGetLodStats exact length" }],
            Self::PrivateLodBuffer(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.4ec83ea5d232.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcDcbGetLodStats buffer pointer" }],
            Self::PrivatePush(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.4e1424fd9951.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC color-marker private packet writers" }],
            Self::BranchFields(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.f04ab06be580.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.d489c1d68286.3", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC sceAgcCbBranch fields and AMD PAL compare function" }],
            Self::BranchReserved(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.ac8ce3db5643.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.d489c1d68286.4", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC sceAgcCbBranch fields" }],
            Self::BranchMapped(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.bf4db7b8f49b.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER" }],
            Self::BranchVisible(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.ad1253766e72.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Premise, source: "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.aa5a99fba932.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Premise, source: "AGC sceAgcCbBranch predicate and command-time CPU read proof" }],
            Self::BranchCompare(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.49ea92f407aa.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Varied, source: "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.70b2374d3990.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Varied, source: "AGC sceAgcCbBranch true and false operands" }],
            Self::BranchChain(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.929e7cd85859.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER" }],
            Self::BranchChainTarget(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.5859fb9f9bfb.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.c3050a3f9d62.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC sceAgcCbBranch and AMD PAL INDIRECT_BUFFER chain" }, RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.aa5a99fba932.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC sceAgcCbBranch target address and extent" }],
            Self::BranchCallTarget(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.5859fb9f9bfb.2", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER" }],
            Self::SkipHook(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::replay_reader_skip", check: "site.1c894d250d5a.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Replay diagnostics policy and identified packet" }],
            Self::WalkType0Policy(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.0f4aaf934536.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Replay diagnostics policy and identified packet" }],
            Self::WalkOverrunPolicy(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.0f4aaf934536.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Replay diagnostics policy and identified packet" }],
            Self::WalkTailPolicy(..) => &[RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.3254e6d4602d.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Replay diagnostics policy and identified packet" }],
        }
    }

    fn class(&self) -> &'static str {
        match *self {
            Self::LoadLayout(payload) => match payload { 0..=2 => "short", 3 => "three", _ => "long" },
            Self::LoadIndex(index) => ["index_0", "index_1", "index_2", "index_3"][index as usize],
            Self::LoadCount(count) => if count == 0 { "zero" } else { "nonzero" },
            Self::LoadApply(ref regs, space, pairs) => {
                let count = regs.register_count(space);
                if pairs.iter().all(|(index, _)| ((index & 0xffff) as usize) < count) {
                    "all_offsets_within_file"
                } else {
                    "offset_outside_file"
                }
            }
            Self::BranchCompare(function, word, reference) => compare_class(function, word.cmp(&reference)),
            _ => "native",
        }
    }
}

impl<D: ReplayDiagnostics> Reader<D> {
    #[inline(always)]
    pub(super) fn sealed_guard(&mut self, at: u64, guard: Guard<'_>) -> bool {
        let at = self.reader_at(at);
        Self::sealed_guard_at(&mut self.hook, at, guard)
    }

    #[inline(always)]
    pub(super) fn sealed_guard_at(hook: &mut Option<Box<dyn CommandHook>>, at: At, guard: Guard<'_>) -> bool {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            return observe_guard(hook.as_deref_mut(), at, guard);
        }
        adopt_guard(&mut Evaluation::<Off>::off(), guard)
    }
}

#[inline(never)]
fn observe_guard(hook: Option<&mut (dyn CommandHook + 'static)>, at: At, guard: Guard<'_>) -> bool {
    let mut guard = Some(guard);
    let mut observed = None;
    if let Some(hook) = hook {
        hook.with_what_if_reader_seal(&mut |batch, run| {
            let native = guard.take().expect("one replay evaluation");
            observed = Some(evaluate(batch, run, at, native));
        });
    }
    observed.unwrap_or_else(|| adopt_guard(&mut Evaluation::<Off>::off(), guard.unwrap()))
}

fn evaluate(batch: &mut WitnessBatch, run: Run, at: At, guard: Guard<'_>) -> bool {
    let class = if run == Run::Fixture { guard.class() } else { "native" };
    let mut inputs = guard.rows().iter().filter_map(|row| row.input(at, run, class));
    if let Some(first) = inputs.next() {
        let mut evaluation = Evaluation::<On>::begin(batch, || first).with_related_inputs(inputs.collect());
        adopt_guard(&mut evaluation, guard)
    } else {
        adopt_guard(&mut Evaluation::<Off>::off(), guard)
    }
}

// Keep the complete guard switch out of every call site in the unoptimized
// recursive reader. Optimized calls specialize to their one native guard.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn adopt_guard<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, guard: Guard<'_>) -> bool {
    let (result, guard) = decide_guard(evaluation, guard);
    match guard {
        Guard::WalkSize(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_size.consume", result),
        Guard::WalkMapped(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_mapped.consume", result),
        Guard::WalkRoot(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_root.consume", result),
        Guard::WalkTracing(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_tracing.consume", result),
        Guard::WalkPrefetch(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_prefetch.consume", result),
        Guard::WalkTraceCopy(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_trace_copy.consume", result),
        Guard::WalkDone(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_done.consume", result),
        Guard::WalkHeaderValid(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_header_valid.consume", result),
        Guard::WalkHeaderProof(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_header_proof.consume", result),
        Guard::WalkOverrunValid(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_overrun_valid.consume", result),
        Guard::WalkPacketValid(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_packet_valid.consume", result),
        Guard::WalkPayloadProof(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_payload_proof.consume", result),
        Guard::WalkViewOffer(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_view_offer.consume", result),
        Guard::WalkViewRoute(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_view_route.consume", result),
        Guard::WalkFetchCount(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_fetch_count.consume", result),
        Guard::WalkRewind(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_rewind.consume", result),
        Guard::WalkChainMapped(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_chain_mapped.consume", result),
        Guard::WalkChainTraceOut(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_chain_trace_out.consume", result),
        Guard::WalkChainPrefetch(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_chain_prefetch.consume", result),
        Guard::WalkChainTraceIn(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_chain_trace_in.consume", result),
        Guard::WalkTraceOut(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_trace_out.consume", result),
        Guard::LoadLayout(..) => rdna::consume_decision!(P, evaluation, "translation.reader.load_layout.consume", result),
        Guard::LoadIndex(..) => rdna::consume_decision!(P, evaluation, "translation.reader.load_index.consume", result),
        Guard::LoadCount(..) => rdna::consume_decision!(P, evaluation, "translation.reader.load_count.consume", result),
        Guard::LoadMapped(..) => rdna::consume_decision!(P, evaluation, "translation.reader.load_mapped.consume", result),
        Guard::LoadVisible(..) => rdna::consume_decision!(P, evaluation, "translation.reader.load_visible.consume", result),
        Guard::LoadVersion(..) => rdna::consume_decision!(P, evaluation, "translation.reader.load_version.consume", result),
        Guard::LoadReserve(..) => rdna::consume_decision!(P, evaluation, "translation.reader.load_reserve.consume", result),
        Guard::LoadView(..) => rdna::consume_decision!(P, evaluation, "translation.reader.load_view.consume", result),
        Guard::LoadApply(..) => rdna::consume_decision!(P, evaluation, "translation.reader.load_apply.consume", result),
        Guard::PrivateSize(..) => rdna::consume_decision!(P, evaluation, "translation.reader.private_size.consume", result),
        Guard::PrivateLodSize(..) => rdna::consume_decision!(P, evaluation, "translation.reader.private_lod_size.consume", result),
        Guard::PrivateLodBuffer(..) => rdna::consume_decision!(P, evaluation, "translation.reader.private_lod_buffer.consume", result),
        Guard::PrivatePush(..) => rdna::consume_decision!(P, evaluation, "translation.reader.private_push.consume", result),
        Guard::BranchFields(..) => rdna::consume_decision!(P, evaluation, "translation.reader.branch_fields.consume", result),
        Guard::BranchReserved(..) => rdna::consume_decision!(P, evaluation, "translation.reader.branch_reserved.consume", result),
        Guard::BranchMapped(..) => rdna::consume_decision!(P, evaluation, "translation.reader.branch_mapped.consume", result),
        Guard::BranchVisible(..) => rdna::consume_decision!(P, evaluation, "translation.reader.branch_visible.consume", result),
        Guard::BranchCompare(..) => rdna::consume_decision!(P, evaluation, "translation.reader.branch_compare.consume", result),
        Guard::BranchChain(..) => rdna::consume_decision!(P, evaluation, "translation.reader.branch_chain.consume", result),
        Guard::BranchChainTarget(..) => rdna::consume_decision!(P, evaluation, "translation.reader.branch_chain_target.consume", result),
        Guard::BranchCallTarget(..) => rdna::consume_decision!(P, evaluation, "translation.reader.branch_call_target.consume", result),
        Guard::SkipHook(..) => rdna::consume_decision!(P, evaluation, "translation.reader.skip_hook.consume", result),
        Guard::WalkType0Policy(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_type0_policy.consume", result),
        Guard::WalkOverrunPolicy(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_overrun_policy.consume", result),
        Guard::WalkTailPolicy(..) => rdna::consume_decision!(P, evaluation, "translation.reader.walk_tail_policy.consume", result),
    }
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn decide_guard<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, mut guard: Guard<'a>) -> (bool, Guard<'a>) {
    match guard {
        Guard::WalkSize(size) if size == 0 => {
            rdna::decide!(P, evaluation, "translation.reader.walk_size.pass", (true, guard))
        }
        Guard::WalkSize(..) => rdna::decide!(P, evaluation, "translation.reader.walk_size.fail", (false, guard)),
        Guard::WalkMapped(host, base, bytes) if host.mapped(base, bytes) => {
            rdna::decide!(P, evaluation, "translation.reader.walk_mapped.pass", (true, guard))
        }
        Guard::WalkMapped(..) => rdna::decide!(P, evaluation, "translation.reader.walk_mapped.fail", (false, guard)),
        Guard::WalkRoot(kind) if kind == 0 => {
            rdna::decide!(P, evaluation, "translation.reader.walk_root.pass", (true, guard))
        }
        Guard::WalkRoot(..) => rdna::decide!(P, evaluation, "translation.reader.walk_root.fail", (false, guard)),
        Guard::WalkTracing(trace) if trace.is_some_and(|trace| trace.active()) => {
            (true, guard)
        }
        Guard::WalkTracing(..) => rdna::decide!(P, evaluation, "translation.reader.walk_tracing.fail", (false, guard)),
        Guard::WalkPrefetch(readable) if readable => {
            rdna::decide!(P, evaluation, "translation.reader.walk_prefetch.pass", (true, guard))
        }
        Guard::WalkPrefetch(..) => rdna::decide!(P, evaluation, "translation.reader.walk_prefetch.fail", (false, guard)),
        Guard::WalkTraceCopy(tracing) if tracing => {
            (true, guard)
        }
        Guard::WalkTraceCopy(..) => rdna::decide!(P, evaluation, "translation.reader.walk_trace_copy.fail", (false, guard)),
        Guard::WalkDone(cursor, end, abandoned, host) if cursor >= end || abandoned || host.shutting_down() => {
            rdna::decide!(P, evaluation, "translation.reader.walk_done.pass", (true, guard))
        }
        Guard::WalkDone(..) => rdna::decide!(P, evaluation, "translation.reader.walk_done.fail", (false, guard)),
        Guard::WalkHeaderValid(host, cursor) if host.valid(cursor, 4) => {
            rdna::decide!(P, evaluation, "translation.reader.walk_header_valid.pass", (true, guard))
        }
        Guard::WalkHeaderValid(..) => (false, guard),
        Guard::WalkHeaderProof(readable) if readable => {
            rdna::decide!(P, evaluation, "translation.reader.walk_header_proof.pass", (true, guard))
        }
        Guard::WalkHeaderProof(..) => rdna::decide!(P, evaluation, "translation.reader.walk_header_proof.fail", (false, guard)),
        Guard::WalkOverrunValid(host, cursor, bytes) if host.valid(cursor, bytes) => {
            rdna::decide!(P, evaluation, "translation.reader.walk_overrun_valid.pass", (true, guard))
        }
        Guard::WalkOverrunValid(..) => rdna::decide!(P, evaluation, "translation.reader.walk_overrun_valid.fail", (false, guard)),
        Guard::WalkPacketValid(host, cursor, bytes) if host.valid(cursor, bytes) => {
            rdna::decide!(P, evaluation, "translation.reader.walk_packet_valid.pass", (true, guard))
        }
        Guard::WalkPacketValid(..) => (false, guard),
        Guard::WalkPayloadProof(readable) if readable => {
            rdna::decide!(P, evaluation, "translation.reader.walk_payload_proof.pass", (true, guard))
        }
        Guard::WalkPayloadProof(..) => rdna::decide!(P, evaluation, "translation.reader.walk_payload_proof.fail", (false, guard)),
        Guard::WalkViewOffer(words) if words.is_empty() => {
            rdna::decide!(P, evaluation, "translation.reader.walk_view_offer.pass", (true, guard))
        }
        Guard::WalkViewOffer(..) => rdna::decide!(P, evaluation, "translation.reader.walk_view_offer.fail", (false, guard)),
        Guard::WalkViewRoute(view) if view.is_some() => {
            rdna::decide!(P, evaluation, "translation.reader.walk_view_route.pass", (true, guard))
        }
        Guard::WalkViewRoute(..) => rdna::decide!(P, evaluation, "translation.reader.walk_view_route.fail", (false, guard)),
        Guard::WalkFetchCount(words) if words.is_empty() => {
            rdna::decide!(P, evaluation, "translation.reader.walk_fetch_count.pass", (true, guard))
        }
        Guard::WalkFetchCount(..) => rdna::decide!(P, evaluation, "translation.reader.walk_fetch_count.fail", (false, guard)),
        Guard::WalkRewind(opcode, abandoned) if opcode == op::REWIND && !abandoned => {
            rdna::decide!(P, evaluation, "translation.reader.walk_rewind.pass", (true, guard))
        }
        Guard::WalkRewind(..) => rdna::decide!(P, evaluation, "translation.reader.walk_rewind.fail", (false, guard)),
        Guard::WalkChainMapped(host, base, bytes) if host.mapped(base, bytes) => {
            rdna::decide!(P, evaluation, "translation.reader.walk_chain_mapped.pass", (true, guard))
        }
        Guard::WalkChainMapped(..) => rdna::decide!(P, evaluation, "translation.reader.walk_chain_mapped.fail", (false, guard)),
        Guard::WalkChainTraceOut(record) if record.is_some() => {
            (true, guard)
        }
        Guard::WalkChainTraceOut(..) => rdna::decide!(P, evaluation, "translation.reader.walk_chain_trace_out.fail", (false, guard)),
        Guard::WalkChainPrefetch(readable) if readable => {
            rdna::decide!(P, evaluation, "translation.reader.walk_chain_prefetch.pass", (true, guard))
        }
        Guard::WalkChainPrefetch(..) => rdna::decide!(P, evaluation, "translation.reader.walk_chain_prefetch.fail", (false, guard)),
        Guard::WalkChainTraceIn(tracing) if tracing => {
            (true, guard)
        }
        Guard::WalkChainTraceIn(..) => rdna::decide!(P, evaluation, "translation.reader.walk_chain_trace_in.fail", (false, guard)),
        Guard::WalkTraceOut(record) if record.is_some() => {
            (true, guard)
        }
        Guard::WalkTraceOut(..) => rdna::decide!(P, evaluation, "translation.reader.walk_trace_out.fail", (false, guard)),
        Guard::LoadLayout(payload) if payload == 3 => {
            rdna::decide!(P, evaluation, "translation.reader.load_layout.pass", (true, guard))
        }
        Guard::LoadLayout(..) => rdna::decide!(P, evaluation, "translation.reader.load_layout.fail", (false, guard)),
        Guard::LoadIndex(index) if index == 0 => {
            rdna::decide!(P, evaluation, "translation.reader.load_index.pass", (true, guard))
        }
        Guard::LoadIndex(..) => rdna::decide!(P, evaluation, "translation.reader.load_index.fail", (false, guard)),
        Guard::LoadCount(count) if count == 0 => {
            rdna::decide!(P, evaluation, "translation.reader.load_count.pass", (true, guard))
        }
        Guard::LoadCount(..) => rdna::decide!(P, evaluation, "translation.reader.load_count.fail", (false, guard)),
        Guard::LoadMapped(host, base, bytes) if host.mapped(base, bytes) => {
            rdna::decide!(P, evaluation, "translation.reader.load_mapped.pass", (true, guard))
        }
        Guard::LoadMapped(..) => rdna::decide!(P, evaluation, "translation.reader.load_mapped.fail", (false, guard)),
        Guard::LoadVisible(readable) if readable => {
            rdna::decide!(P, evaluation, "translation.reader.load_visible.pass", (true, guard))
        }
        Guard::LoadVisible(..) => rdna::decide!(P, evaluation, "translation.reader.load_visible.fail", (false, guard)),
        Guard::LoadVersion(pages, base, bytes) if pages.is_some_and(|pages| pages.touches(base, bytes)) => {
            rdna::decide!(P, evaluation, "translation.reader.load_version.pass", (true, guard))
        }
        Guard::LoadVersion(..) => rdna::decide!(P, evaluation, "translation.reader.load_version.fail", (false, guard)),
        Guard::LoadReserve(ref mut pairs, amount) => {
            if pairs.try_reserve(amount).is_ok() {
                return rdna::decide!(P, evaluation, "translation.reader.load_reserve.pass", (true, guard));
            }
            rdna::decide!(P, evaluation, "translation.reader.load_reserve.fail", (false, guard))
        }
        Guard::LoadView(view) if view.is_some() => {
            rdna::decide!(P, evaluation, "translation.reader.load_view.pass", (true, guard))
        }
        Guard::LoadView(..) => rdna::decide!(P, evaluation, "translation.reader.load_view.fail", (false, guard)),
        Guard::LoadApply(ref mut regs, space, pairs) => {
            if regs.apply_pairs(space, pairs) {
                return rdna::decide!(P, evaluation, "translation.reader.load_apply.pass", (true, guard));
            }
            rdna::decide!(P, evaluation, "translation.reader.load_apply.fail", (false, guard))
        }
        Guard::PrivateSize(operation, count) if pm4_min::private_args_min(operation).is_none_or(|min| count >= u64::from(min)) => {
            rdna::decide!(P, evaluation, "translation.reader.private_size.pass", (true, guard))
        }
        Guard::PrivateSize(..) => rdna::decide!(P, evaluation, "translation.reader.private_size.fail", (false, guard)),
        Guard::PrivateLodSize(count) if count == 4 => {
            rdna::decide!(P, evaluation, "translation.reader.private_lod_size.pass", (true, guard))
        }
        Guard::PrivateLodSize(..) => rdna::decide!(P, evaluation, "translation.reader.private_lod_size.fail", (false, guard)),
        Guard::PrivateLodBuffer(base) if base != 0 => {
            rdna::decide!(P, evaluation, "translation.reader.private_lod_buffer.pass", (true, guard))
        }
        Guard::PrivateLodBuffer(..) => rdna::decide!(P, evaluation, "translation.reader.private_lod_buffer.fail", (false, guard)),
        Guard::PrivatePush(operation) if operation == pop::PUSH_MARKER => {
            rdna::decide!(P, evaluation, "translation.reader.private_push.pass", (true, guard))
        }
        Guard::PrivatePush(..) => rdna::decide!(P, evaluation, "translation.reader.private_push.fail", (false, guard)),
        Guard::BranchFields(defined) if defined => {
            rdna::decide!(P, evaluation, "translation.reader.branch_fields.pass", (true, guard))
        }
        Guard::BranchFields(..) => rdna::decide!(P, evaluation, "translation.reader.branch_fields.fail", (false, guard)),
        Guard::BranchReserved(ctl, true_size, false_size) if !pm4_min::branch_field_unmodelled(ctl, true_size, false_size) => {
            rdna::decide!(P, evaluation, "translation.reader.branch_reserved.pass", (true, guard))
        }
        Guard::BranchReserved(..) => rdna::decide!(P, evaluation, "translation.reader.branch_reserved.fail", (false, guard)),
        Guard::BranchMapped(host, base) if host.mapped(base, 8) => {
            rdna::decide!(P, evaluation, "translation.reader.branch_mapped.pass", (true, guard))
        }
        Guard::BranchMapped(..) => rdna::decide!(P, evaluation, "translation.reader.branch_mapped.fail", (false, guard)),
        Guard::BranchVisible(readable) if readable => {
            rdna::decide!(P, evaluation, "translation.reader.branch_visible.pass", (true, guard))
        }
        Guard::BranchVisible(..) => rdna::decide!(P, evaluation, "translation.reader.branch_visible.fail", (false, guard)),
        Guard::BranchCompare(function, word, reference) if compare(function, word, reference) => {
            rdna::decide!(P, evaluation, "translation.reader.branch_compare.pass", (true, guard))
        }
        Guard::BranchCompare(..) => rdna::decide!(P, evaluation, "translation.reader.branch_compare.fail", (false, guard)),
        Guard::BranchChain(control) if control & 3 == 1 => {
            rdna::decide!(P, evaluation, "translation.reader.branch_chain.pass", (true, guard))
        }
        Guard::BranchChain(..) => rdna::decide!(P, evaluation, "translation.reader.branch_chain.fail", (false, guard)),
        Guard::BranchChainTarget(base, size) if branch_target_present(base, size) => {
            rdna::decide!(P, evaluation, "translation.reader.branch_chain_target.pass", (true, guard))
        }
        Guard::BranchChainTarget(..) => rdna::decide!(P, evaluation, "translation.reader.branch_chain_target.fail", (false, guard)),
        Guard::BranchCallTarget(base, size) if branch_target_present(base, size) => {
            rdna::decide!(P, evaluation, "translation.reader.branch_call_target.pass", (true, guard))
        }
        Guard::BranchCallTarget(..) => rdna::decide!(P, evaluation, "translation.reader.branch_call_target.fail", (false, guard)),
        Guard::SkipHook(present) if present => {
            rdna::decide!(P, evaluation, "translation.reader.skip_hook.pass", (true, guard))
        }
        Guard::SkipHook(..) => (false, guard),
        Guard::WalkType0Policy(enabled) if enabled => {
            rdna::decide!(P, evaluation, "translation.reader.walk_type0_policy.pass", (true, guard))
        }
        Guard::WalkType0Policy(..) => (false, guard),
        Guard::WalkOverrunPolicy(enabled) if enabled => {
            rdna::decide!(P, evaluation, "translation.reader.walk_overrun_policy.pass", (true, guard))
        }
        Guard::WalkOverrunPolicy(..) => (false, guard),
        Guard::WalkTailPolicy(enabled) if enabled => {
            rdna::decide!(P, evaluation, "translation.reader.walk_tail_policy.pass", (true, guard))
        }
        Guard::WalkTailPolicy(..) => (false, guard),
    }
}

impl<D: ReplayDiagnostics> Reader<D> {
    #[inline(always)]
    pub(super) fn sealed_header(&mut self, at: u64, input: u32) -> Header {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let at = self.reader_at(at);
            return observe(self.hook.as_deref_mut(), |batch, run| observe_header(batch, run, at, input))
                .unwrap_or_else(|| adopt_header(&mut Evaluation::<Off>::off(), input));
        }
        adopt_header(&mut Evaluation::<Off>::off(), input)
    }

    #[inline(always)]
    pub(super) fn sealed_private_op(&mut self, at: u64, input: u32) -> PrivateOperation {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let at = self.reader_at(at);
            return observe(self.hook.as_deref_mut(), |batch, run| observe_private_op(batch, run, at, input))
                .unwrap_or_else(|| adopt_private_op(&mut Evaluation::<Off>::off(), input));
        }
        adopt_private_op(&mut Evaluation::<Off>::off(), input)
    }

    #[inline(always)]
    pub(super) fn sealed_flow(&mut self, at: u64, input: Flow) -> Flow {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let at = self.reader_at(at);
            return observe(self.hook.as_deref_mut(), |batch, run| observe_flow(batch, run, at, input))
                .unwrap_or_else(|| adopt_flow(&mut Evaluation::<Off>::off(), input));
        }
        adopt_flow(&mut Evaluation::<Off>::off(), input)
    }
}

#[inline(never)]
fn observe<R>(
    hook: Option<&mut (dyn CommandHook + 'static)>,
    mut evaluate: impl FnMut(&mut WitnessBatch, Run) -> R,
) -> Option<R> {
    let mut observed = None;
    if let Some(hook) = hook {
        hook.with_what_if_reader_seal(&mut |batch, run| observed = Some(evaluate(batch, run)));
    }
    observed
}

fn observe_value<T, R>(
    batch: &mut WitnessBatch,
    run: Run,
    at: At,
    rows: impl Iterator<Item = RowSpec>,
    class: &'static str,
    operand: T,
    adopt: fn(&mut Evaluation<'_, On>, T) -> R,
) -> Option<R> {
    let mut inputs = rows.filter_map(|row| row.input(at, run, class));
    let first = inputs.next()?;
    let mut evaluation = Evaluation::<On>::begin(batch, || first).with_related_inputs(inputs.collect());
    Some(adopt(&mut evaluation, operand))
}

#[derive(Clone, Copy)]
pub(super) enum Header { Type0, Undefined, Filler, HeaderOnly, Counted }

fn observe_header(batch: &mut WitnessBatch, run: Run, at: At, h: u32) -> Header {
    const HEADER: &[RowSpec] = &[
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.f76c1609a363.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AMD PAL PM4_PFP_TYPE_3_HEADER; the captured PM4 stream for type 0 and type 2" },
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.6c3b73ffe761.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AMD PAL PM4 packet fields and captured command extent" },
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.6c3b73ffe761.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AMD PAL PM4 packet fields and captured command extent" },
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8281ea86ed55.5", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" },
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "reader.noop", part: "0", prerequisite: "readable packet header" }, kind: Kind::Varied, source: "AMD PAL PM4 packet headers; reader::walk" },
    ];
    const TYPE3: &[RowSpec] = &[
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8fc0c6de0c76.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" }, kind: Kind::Exact, source: "AMD PAL PM4_PFP_TYPE_3_HEADER; AMD PAL CmdUtil::BuildNop" },
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.6c3b73ffe761.3", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AMD PAL PM4 packet fields and captured command extent" },
    ];
    // Four TYPE encodings. TYPE 3 has a separate PAL COUNT sentinel
    // (CmdUtil::BuildNop); every other COUNT reaches the counted parser.
    let (extra, class) = match (h >> 30, (h >> 16) & 0x3fff) {
        (0, _) => (&[][..], "type_0"),
        (1, _) => (&[][..], "type_1"),
        (2, _) => (&[][..], "type_2"),
        (3, 0x3fff) => (TYPE3, "single_word_type_3"),
        _ => (TYPE3, "counted_type_3"),
    };
    observe_value(batch, run, at, HEADER.iter().chain(extra).copied(), class, h, adopt_header)
        .expect("header route always has an exact row")
}

#[inline(always)]
fn adopt_header<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, h: u32) -> Header {
    let result = decide_header(evaluation, h);
    rdna::consume_decision!(P, evaluation, "translation.reader.header.consume", result)
}

#[inline(always)]
fn decide_header<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, h: u32) -> Header {
    match h >> 30 {
        0 => rdna::decide!(P, evaluation, "translation.reader.header.type_0", Header::Type0),
        1 => rdna::decide!(P, evaluation, "translation.reader.header.type_1", Header::Undefined),
        2 => rdna::decide!(P, evaluation, "translation.reader.header.type_2", Header::Filler),
        3 if header_only_nop(h) => rdna::decide!(P, evaluation, "translation.reader.header.single_word_type_3", Header::HeaderOnly),
        _ => rdna::decide!(P, evaluation, "translation.reader.header.counted_type_3", Header::Counted),
    }
}

#[derive(Clone, Copy)]
pub(super) enum PrivateOperation {
    Flip,
    Wait,
    Workloads,
    Lod,
    Context,
    Reset,
    WriteMarker,
    PopMarker,
    Branch,
    MultiDraw,
    Unmodelled,
}

fn observe_private_op(batch: &mut WitnessBatch, run: Run, at: At, op: u32) -> PrivateOperation {
    const OPCODE: &[RowSpec] = &[
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.f5ac00129a44.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC private packet layout and the native reader return value" },
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private", check: "site.fd78aac4b571.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AGC sceAgcDcbWaitUntilSafeForRendering arguments" },
    ];
    observe_value(batch, run, at, OPCODE.iter().copied(), "native", op, adopt_private_op)
        .expect("private operation always has an exact row")
}

#[inline(always)]
fn adopt_private_op<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, op: u32) -> PrivateOperation {
    let result = decide_private_op(evaluation, op);
    rdna::consume_decision!(P, evaluation, "translation.reader.private_op.consume", result)
}

#[inline(always)]
fn decide_private_op<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, op: u32) -> PrivateOperation {
    match op {
        pop::FLIP => rdna::decide!(P, evaluation, "translation.reader.private_op.flip", PrivateOperation::Flip),
        pop::WAIT_SAFE_FOR_RENDERING => rdna::decide!(P, evaluation, "translation.reader.private_op.wait_safe_for_rendering", PrivateOperation::Wait),
        pop::WORKLOADS_ACTIVE | pop::WORKLOAD_COMPLETE => rdna::decide!(P, evaluation, "translation.reader.private_op.workload_marker", PrivateOperation::Workloads),
        pop::LOD_STATS => rdna::decide!(P, evaluation, "translation.reader.private_op.lod_stats", PrivateOperation::Lod),
        pop::CONTEXT_STATE => rdna::decide!(P, evaluation, "translation.reader.private_op.context_state", PrivateOperation::Context),
        pop::ACB_RESET => rdna::decide!(P, evaluation, "translation.reader.private_op.acb_reset", PrivateOperation::Reset),
        pop::PUSH_MARKER | pop::SET_MARKER => rdna::decide!(P, evaluation, "translation.reader.private_op.write_marker", PrivateOperation::WriteMarker),
        pop::POP_MARKER => rdna::decide!(P, evaluation, "translation.reader.private_op.pop_marker", PrivateOperation::PopMarker),
        pop::BRANCH => rdna::decide!(P, evaluation, "translation.reader.private_op.branch", PrivateOperation::Branch),
        pop::DRAW_INDEX_MULTI_INSTANCED => rdna::decide!(P, evaluation, "translation.reader.private_op.draw_index_multi_instanced", PrivateOperation::MultiDraw),
        _ => rdna::decide!(P, evaluation, "translation.reader.private_op.unmodelled", PrivateOperation::Unmodelled),
    }
}

fn observe_flow(batch: &mut WitnessBatch, run: Run, at: At, flow: Flow) -> Flow {
    const FLOW: &[RowSpec] = &[
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.57b23c0fdda4.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "AMD PAL PM4 packet fields and captured command extent" },
        RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.19be50c7c9bb.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command range; allwhy6-plan.md unreadable suffix" },
    ];
    observe_value(batch, run, at, FLOW.iter().copied(), "native", flow, adopt_flow)
        .expect("flow always has an exact row")
}

#[inline(always)]
fn adopt_flow<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, flow: Flow) -> Flow {
    let result = decide_flow(evaluation, flow);
    rdna::consume_decision!(P, evaluation, "translation.reader.flow.consume", result)
}

#[inline(always)]
fn decide_flow<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, flow: Flow) -> Flow {
    match flow {
        Flow::Next => rdna::decide!(P, evaluation, "translation.reader.flow.next_packet", flow),
        Flow::Skip(_) => rdna::decide!(P, evaluation, "translation.reader.flow.skip_dwords", flow),
        Flow::Chain(_, _) => rdna::decide!(P, evaluation, "translation.reader.flow.chain_buffer", flow),
        Flow::Stop => rdna::decide!(P, evaluation, "translation.reader.flow.stop_buffer", flow),
    }
}

pub(super) struct PayloadSeals {
    at: At,
    batch: Option<(Run, std::cell::RefCell<WitnessBatch>)>,
}

impl PayloadSeals {
    pub(super) fn new(hook: Option<&mut (dyn CommandHook + 'static)>, at: At) -> Self {
        let run = observe(hook, |_, run| run);
        Self { at, batch: run.map(|run| (run, Default::default())) }
    }

    pub(super) fn contains(&self, index: u64, limit: usize, view: bool) -> bool {
        let operand = (index, limit, view);
        if let Some((run, batch)) = &self.batch {
            return observe_payload_index(&mut batch.borrow_mut(), *run, self.at, operand);
        }
        adopt_payload_index(&mut Evaluation::<Off>::off(), operand)
    }

    pub(super) fn finish(self, hook: Option<&mut (dyn CommandHook + 'static)>) {
        if let Some((_, batch)) = self.batch {
            let mut batch = batch.into_inner();
            if let Some(hook) = hook {
                hook.with_what_if_reader_seal(&mut |collector, _| collector.append(std::mem::take(&mut batch)));
            }
        }
    }
}

#[inline(always)]
pub(super) fn payload_index_off(index: u64, limit: usize, view: bool) -> bool {
    adopt_payload_index(&mut Evaluation::<Off>::off(), (index, limit, view))
}

fn observe_payload_index(
    batch: &mut WitnessBatch, run: Run, at: At, operand: (u64, usize, bool),
) -> bool {
    const VIEW: RowSpec = RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.e36ca4c99627.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Varied, source: "Saved command prefetch extent and reader Host CPU view" };
    const FETCH: RowSpec = RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.e9512b98292a.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" }, kind: Kind::Exact, source: "Saved command prefetch extent and reader Host CPU view" };
    let (index, limit, view) = operand;
    let class = match (index as usize).cmp(&limit) {
        Ordering::Less => "within_payload",
        Ordering::Equal => "at_payload_end",
        Ordering::Greater => "beyond_payload_end",
    };
    observe_value(batch, run, at, [if view { VIEW } else { FETCH }].into_iter(), class, operand, adopt_payload_index)
        .unwrap_or_else(|| payload_index_off(index, limit, view))
}

#[inline(always)]
fn adopt_payload_index<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, operand: (u64, usize, bool)) -> bool {
    let result = decide_payload_index(evaluation, operand);
    rdna::consume_decision!(P, evaluation, "translation.reader.payload_index.consume", result)
}

#[inline(always)]
fn decide_payload_index<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, (index, limit, _): (u64, usize, bool)) -> bool {
    if (index as usize) < limit {
        return rdna::decide!(P, evaluation, "translation.reader.payload_index.in_range", true);
    }
    rdna::decide!(P, evaluation, "translation.reader.payload_index.fallback", false)
}

impl<D: ReplayDiagnostics> Reader<D> {
    #[inline(always)]
    pub(super) fn sealed_reader_reason(
        &mut self, packet: u64, reason: Option<(&'static str, u32)>,
    ) -> Option<(&'static str, u32)> {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let at = self.reader_at(packet);
            return observe(self.hook.as_deref_mut(), |batch, run| {
                const ROW: RowSpec = RowSpec { key: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::replay_reader_skip", check: "reader.packet.skip", part: "0", prerequisite: "reader-only draw" }, kind: Kind::Premise, source: "AMD PAL PM4 packet forms and AGC private packets; reader::replay_reader_skip" };
                observe_value(batch, run, at, [ROW].into_iter(), "native", reason, adopt_skip_reason)
                    .unwrap_or(reason)
            }).unwrap_or(reason);
        }
        adopt_skip_reason(&mut Evaluation::<Off>::off(), reason)
    }
}

#[inline(always)]
fn adopt_skip_reason<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, reason: Option<(&'static str, u32)>,
) -> Option<(&'static str, u32)> {
    let result = decide_skip_reason(evaluation, reason);
    rdna::consume_decision!(P, evaluation, "translation.reader.skip_reason.consume", result)
}

#[inline(always)]
fn decide_skip_reason<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, reason: Option<(&'static str, u32)>,
) -> Option<(&'static str, u32)> {
    match reason {
        None => rdna::decide!(P, evaluation, "translation.reader.skip_reason.pass", None),
        Some(_) => rdna::decide!(P, evaluation, "translation.reader.skip_reason.fail", reason),
    }
}

pub(crate) fn is_reader_shadow(check: TranslationCheck) -> bool {
    match check {
        TranslationCheck::ReaderNoop | TranslationCheck::ReaderSkip
        | TranslationCheck::ReaderLoadLayout | TranslationCheck::ReaderLoadIndex
        | TranslationCheck::ReaderLoadCount | TranslationCheck::StreamTail => true,
        TranslationCheck::Site(site) => matches!(site.id,
              "site.0a5c72b8d3d3.1"
            | "site.295595ccd686.1"
            | "site.99a204a6e4dc.1"
            | "site.eaff0556ffc8.1"
            | "site.295595ccd686.2"
            | "site.802309428f19.1"
            | "site.52161127636f.1"
            | "site.295595ccd686.3"
            | "site.cd9272d958b6.1"
            | "site.9418cd837bd6.1"
            | "site.8281ea86ed55.1"
            | "site.13f3f62bcea3.1"
            | "site.ecd73d46cce7.1"
            | "site.8281ea86ed55.2"
            | "site.b66a07b5fa21.1"
            | "site.8281ea86ed55.3"
            | "site.22c5eb92e424.1"
            | "site.8281ea86ed55.4"
            | "site.f76c1609a363.1"
            | "site.6c3b73ffe761.1"
            | "site.0f4aaf934536.1"
            | "site.6c3b73ffe761.2"
            | "site.8281ea86ed55.5"
            | "site.8fc0c6de0c76.1"
            | "site.6c3b73ffe761.3"
            | "site.7a3a3b84a51a.1"
            | "site.a7e99be4b37e.1"
            | "site.0f4aaf934536.2"
            | "site.3254e6d4602d.1"
            | "site.4acc39b78b49.1"
            | "site.8281ea86ed55.6"
            | "site.9ca433cf86bc.1"
            | "site.8281ea86ed55.7"
            | "site.c0fe50f81252.1"
            | "site.8281ea86ed55.8"
            | "site.76e29ee7f99b.1"
            | "site.167ac8c8bdb0.1"
            | "site.e36ca4c99627.1"
            | "site.4acc39b78b49.2"
            | "site.c5868caeac66.1"
            | "site.e9512b98292a.1"
            | "site.9af12de249a3.1"
            | "site.57b23c0fdda4.1"
            | "site.23e8383160ad.1"
            | "site.8281ea86ed55.9"
            | "site.bbdea3be1e30.1"
            | "site.fb5ac9799d85.1"
            | "site.8281ea86ed55.10"
            | "site.4add3531b08a.1"
            | "site.19be50c7c9bb.1"
            | "site.bbdea3be1e30.2"
            | "site.1c894d250d5a.1"
            | "site.2cc3b04fb07b.1"
            | "site.0cdeb791a85c.1"
            | "site.9b5600c50ccd.1"
            | "site.0493c9891025.1"
            | "site.4491e01ff59a.1"
            | "site.ebaf688bb66b.1"
            | "site.4491e01ff59a.2"
            | "site.0c697116a620.1"
            | "site.4491e01ff59a.3"
            | "site.e54c329a7c26.1"
            | "site.173aabbbd824.1"
            | "site.4491e01ff59a.4"
            | "site.c7462ec1c7c0.1"
            | "site.fa8c81009230.1"
            | "site.1e7d4dac0af4.1"
            | "site.b0dc05cb93d6.1"
            | "site.60488cb72cb5.1"
            | "site.d489c1d68286.1"
            | "site.f5ac00129a44.1"
            | "site.fd78aac4b571.1"
            | "site.634af2c8dc9d.1"
            | "site.ca416b50f30f.1"
            | "site.d489c1d68286.2"
            | "site.4ec83ea5d232.1"
            | "site.70ee72f235b5.1"
            | "site.c5ed6594f086.1"
            | "site.4e1424fd9951.1"
            | "site.f04ab06be580.1"
            | "site.d489c1d68286.3"
            | "site.ac8ce3db5643.1"
            | "site.d489c1d68286.4"
            | "site.bf4db7b8f49b.1"
            | "site.ad1253766e72.1"
            | "site.aa5a99fba932.1"
            | "site.49ea92f407aa.1"
            | "site.70b2374d3990.1"
            | "site.929e7cd85859.1"
            | "site.5859fb9f9bfb.1"
            | "site.c3050a3f9d62.1"
            | "site.aa5a99fba932.2"
            | "site.5859fb9f9bfb.2"
        ),
        _ => false,
    }
}
