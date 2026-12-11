//! Reader boundaries present only in the running game.

pub(crate) fn live_only_reader_proofs() -> [crate::seal_audit::LiveOnlyProof<'static>; 6] {
    use crate::seal_audit::LiveOnlyProof;
    use rdna::seal::{RowKey, registry::SiteOwner};

    [
        LiveOnlyProof {
            row: RowKey {
                family: "wiftrans",
                owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk",
                check: "site.13f3f62bcea3.1",
                part: "0",
                prerequisite: "reached reader or stage decision under the named prerequisites",
            },
            boundary: SiteOwner {
                file: "crates/runtime/src/gpu/native_frame/reader.rs",
                function: "Reader<D>::walk",
            },
            reason: "submission spine is installed by the live executor; the saved queue attaches only its replay hook",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
        LiveOnlyProof {
            row: RowKey {
                family: "wiftrans",
                owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk",
                check: "site.ecd73d46cce7.1",
                part: "0",
                prerequisite: "reached reader or stage decision under the named prerequisites",
            },
            boundary: SiteOwner {
                file: "crates/runtime/src/gpu/native_frame/reader.rs",
                function: "Reader<D>::walk",
            },
            reason: "submission spine is installed by the live executor; the saved queue attaches only its replay hook",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
        LiveOnlyProof {
            row: RowKey {
                family: "wiftrans",
                owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk",
                check: "site.8281ea86ed55.2",
                part: "0",
                prerequisite: "reached reader or stage decision under the named prerequisites",
            },
            boundary: SiteOwner {
                file: "crates/runtime/src/gpu/native_frame/reader.rs",
                function: "Reader<D>::walk",
            },
            reason: "submission spine is installed by the live executor; the saved queue attaches only its replay hook",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
        LiveOnlyProof {
            row: RowKey {
                family: "wiftrans",
                owner: "crates/runtime/src/gpu/native_frame/reader.rs::private",
                check: "site.ca416b50f30f.1",
                part: "0",
                prerequisite: "reached reader or stage decision under the named prerequisites",
            },
            boundary: SiteOwner {
                file: "crates/runtime/src/gpu/native_frame/reader.rs",
                function: "Reader<D>::private",
            },
            reason: "live LOD recorder owns the interval counters; the saved reader never installs that recorder",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
        LiveOnlyProof {
            row: RowKey {
                family: "wiftrans",
                owner: "crates/runtime/src/gpu/native_frame/reader.rs::private",
                check: "site.70ee72f235b5.1",
                part: "0",
                prerequisite: "reader or stage operands available, or the named proof/value domain",
            },
            boundary: SiteOwner {
                file: "crates/runtime/src/gpu/native_frame/reader.rs",
                function: "Reader<D>::private",
            },
            reason: "live LOD recorder owns the interval counters; the saved reader never installs that recorder",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
        LiveOnlyProof {
            row: RowKey {
                family: "wiftrans",
                owner: "crates/runtime/src/gpu/native_frame/reader.rs::private",
                check: "site.c5ed6594f086.1",
                part: "0",
                prerequisite: "reached reader or stage decision under the named prerequisites",
            },
            boundary: SiteOwner {
                file: "crates/runtime/src/gpu/native_frame/reader.rs",
                function: "Reader<D>::private",
            },
            reason: "live LOD recorder owns the interval counters; the saved reader never installs that recorder",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
    ]
}

pub(crate) fn live_only_proofs() -> [crate::seal_audit::LiveOnlyProof<'static>; 1] {
    use crate::seal_audit::LiveOnlyProof;
    use rdna::seal::{RowKey, registry::SiteOwner};
    [LiveOnlyProof {
        row: RowKey {
            family: "wiftrans",
            owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs",
            check: "site.b0dc05cb93d6.1",
            part: "0",
            prerequisite: "reached reader or stage decision under the named prerequisites",
        },
        boundary: SiteOwner {
            file: "crates/runtime/src/gpu/native_frame/reader.rs",
            function: "Reader<D>::load_pairs",
        },
        reason: "the probe samples game heap allocations after the title loader installs in-process hooks",
        reference: "loader::load, heapprobe::install_hooks and the no-game replay entry in main",
    }]
}

pub(crate) fn replay_live_only_proofs()
-> impl Iterator<Item = crate::seal_audit::LiveOnlyProof<'static>> {
    live_only_reader_proofs()
        .into_iter()
        .chain(live_only_proofs())
}
