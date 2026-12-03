//! Decide whether an existing mirror answer can survive the old bind's copy branches.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Decision {
    Mirror,
    /// The old rule attempts an early copy, so the resolver must refuse.
    Snapshot,
    Unknown(&'static str),
}

/// Taken from the old stage's resolved resource and its program. Future
/// native callers need the same fields from the accepted program plan.
#[derive(Clone, Copy)]
pub(in crate::gpu) struct Resource {
    pub written: bool,
    pub pointer: bool,
    pub copy_kernel: bool,
    pub listed: bool,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Inputs {
    pub resource: Option<Resource>,
    pub copy_snap: bool,
    pub data_snapshots: bool,
    pub spike_snap: u64,
    pub const_snap: u64,
    pub placed_in_mirror: bool,
    /// The old bind's tiny-buffer eligibility before it attempts any copy.
    pub tiny_ok: bool,
}

pub(in crate::gpu) fn snapshot_test(input: Inputs) -> Decision {
    let Some(resource) = input.resource else {
        return Decision::Unknown("no_plan_bit");
    };
    if resource.written {
        return Decision::Unknown("written");
    }
    if resource.pointer {
        return Decision::Unknown("pointer");
    }
    if resource.copy_kernel {
        if input.tiny_ok && input.copy_snap {
            return Decision::Snapshot;
        }
        return Decision::Unknown("copy_kernel");
    }
    if resource.listed {
        return Decision::Unknown("listed");
    }
    // Spike and const modes depend on the shader stage, format, and live
    // memory. Their attempts can fail, so they have no try-only answer here.
    if !input.copy_snap || !input.data_snapshots || input.spike_snap != 0 || input.const_snap != 0 {
        return Decision::Unknown("switch");
    }
    if !input.placed_in_mirror {
        return Decision::Unknown("no_placement");
    }
    // The early copy cannot run for this program at these settings. A mirror
    // answer gives the old bind a home, which excludes all three fallbacks.
    Decision::Mirror
}

pub(in crate::gpu::exec) fn tiny_fallback(tiny_ok: bool, tiny: bool, home: bool) -> bool {
    tiny_ok && !tiny && !home
}

pub(in crate::gpu::exec) fn data_fallback(read_only: bool, resident: bool, home: bool, data_load: bool) -> bool {
    read_only && !resident && !home && data_load
}

pub(in crate::gpu::exec) fn pre_copy_fallback(read_only: bool, snapshot: bool, mirrored: bool, home: bool) -> bool {
    read_only && !snapshot && !mirrored && !home
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUFFER: Resource = Resource { written: false, pointer: false, copy_kernel: false, listed: false };
    const DEFAULTS: Inputs = Inputs {
        resource: Some(BUFFER), copy_snap: true, data_snapshots: true, spike_snap: 0,
        const_snap: 0, placed_in_mirror: true, tiny_ok: false,
    };

    #[test]
    fn rres_snapshot_test_refuses_unsupported_or_unknown_inputs() {
        for (input, reason) in [
            (Inputs { resource: None, ..DEFAULTS }, "no_plan_bit"),
            (Inputs { resource: Some(Resource { written: true, ..BUFFER }), ..DEFAULTS }, "written"),
            (Inputs { resource: Some(Resource { pointer: true, ..BUFFER }), ..DEFAULTS }, "pointer"),
            (Inputs { resource: Some(Resource { copy_kernel: true, ..BUFFER }), ..DEFAULTS }, "copy_kernel"),
            (Inputs { resource: Some(Resource { listed: true, ..BUFFER }), ..DEFAULTS }, "listed"),
            (Inputs { spike_snap: 3, ..DEFAULTS }, "switch"),
            (Inputs { const_snap: 2, ..DEFAULTS }, "switch"),
            (Inputs { copy_snap: false, ..DEFAULTS }, "switch"),
            (Inputs { data_snapshots: false, ..DEFAULTS }, "switch"),
            (Inputs { placed_in_mirror: false, ..DEFAULTS }, "no_placement"),
        ] {
            assert_eq!(snapshot_test(input), Decision::Unknown(reason));
        }
    }

    #[test]
    fn rres_snapshot_test_agrees_with_settled_old_copy_branches() {
        // Each row gives the resolver's inputs, then the independent old bind outcomes.
        // An early copy or a missing mirror answer refuses even if the old copy later fails.
        for (kernel, tiny_ok, mirror, home, resident, data_load, copies, prediction, old_copied) in [
            (false, true, true, true, false, false, true, Decision::Mirror, false),
            (false, false, true, true, false, false, true, Decision::Mirror, false),
            (true, true, true, false, false, false, true, Decision::Snapshot, true),
            (true, true, true, true, false, false, false, Decision::Snapshot, false),
            (false, true, false, false, false, false, true, Decision::Unknown("no_placement"), true),
            (false, false, false, false, false, true, true, Decision::Unknown("no_placement"), true),
            (false, false, false, false, false, false, true, Decision::Unknown("no_placement"), true),
            (false, false, false, false, true, false, true, Decision::Unknown("no_placement"), false),
            (false, true, false, false, false, false, false, Decision::Unknown("no_placement"), false),
            // Inject disagreement. The observed copy must leave the mirror prediction visible.
            (false, true, true, false, false, false, true, Decision::Mirror, true),
        ] {
            let resource = Resource { copy_kernel: kernel, ..BUFFER };
            let answer = snapshot_test(Inputs { resource: Some(resource), placed_in_mirror: mirror, tiny_ok, ..DEFAULTS });
            let tiny = ((tiny_ok && kernel) || tiny_fallback(tiny_ok, false, home)) && copies;
            let data = !tiny && data_fallback(true, resident, home, data_load) && copies;
            let pre = pre_copy_fallback(true, tiny || data, resident, home) && copies;
            assert_eq!((answer, tiny || data || pre), (prediction, old_copied));
        }
    }
}
