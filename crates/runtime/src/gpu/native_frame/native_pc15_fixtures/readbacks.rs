//! Compare independently collected outputs at stable game or display sinks.
//! Each run's collector must wait for and read its own completed version.

use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) enum Scope {
    Visual,
    Protected,
}

pub(in crate::gpu::native_frame) struct Required {
    pub name: &'static str,
    pub bytes: usize,
    pub scope: Scope,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct Observation<'a> {
    pub name: &'static str,
    pub result: Result<&'a [u8], &'static str>,
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) enum Refusal {
    InvalidManifest,
    Duplicate(&'static str),
    Missing(&'static str),
    Unexpected(&'static str),
    Unavailable(&'static str, &'static str),
    WrongSize(&'static str),
    Changed(&'static str),
}

/// With an empty visual allowance, every observation must equal the control
/// run byte for byte. This is the Original check. An active setting may
/// declare which visual observations it affects. No allowance can name a
/// protected observation. List both sinks of a mixed resource separately.
/// Treat unknown resources as protected until their consumers are proven.
pub(in crate::gpu::native_frame) fn compare(
    manifest: &[Required],
    control: &[Observation<'_>],
    candidate: &[Observation<'_>],
    visual_allowance: &[&str],
) -> Result<(), Refusal> {
    if !manifest
        .iter()
        .any(|row| matches!(row.scope, Scope::Visual))
        || !manifest
            .iter()
            .any(|row| matches!(row.scope, Scope::Protected))
    {
        return Err(Refusal::InvalidManifest);
    }
    for allowed in visual_allowance {
        if !manifest
            .iter()
            .any(|row| row.name == *allowed && matches!(row.scope, Scope::Visual))
        {
            return Err(Refusal::InvalidManifest);
        }
    }

    let mut originals = index(control)?;
    let mut candidates = index(candidate)?;
    let mut seen = BTreeMap::new();
    for row in manifest {
        if row.name.is_empty() || row.bytes == 0 || seen.insert(row.name, ()).is_some() {
            return Err(Refusal::InvalidManifest);
        }
        let original = take(&mut originals, row)?;
        let candidate = take(&mut candidates, row)?;
        if !visual_allowance.contains(&row.name) && original != candidate {
            return Err(Refusal::Changed(row.name));
        }
    }
    if let Some((&name, _)) = originals
        .first_key_value()
        .or_else(|| candidates.first_key_value())
    {
        return Err(Refusal::Unexpected(name));
    }
    Ok(())
}

type Observations<'a> = BTreeMap<&'static str, Result<&'a [u8], &'static str>>;

fn index<'a>(observations: &[Observation<'a>]) -> Result<Observations<'a>, Refusal> {
    let mut by_sink = BTreeMap::new();
    for obs in observations {
        if by_sink.insert(obs.name, obs.result).is_some() {
            return Err(Refusal::Duplicate(obs.name));
        }
    }
    Ok(by_sink)
}

fn take<'a>(observations: &mut Observations<'a>, row: &Required) -> Result<&'a [u8], Refusal> {
    let bytes = observations
        .remove(row.name)
        .ok_or(Refusal::Missing(row.name))?
        .map_err(|why| Refusal::Unavailable(row.name, why))?;
    if bytes.len() != row.bytes {
        return Err(Refusal::WrongSize(row.name));
    }
    Ok(bytes)
}

// These bytes exercise the verifier. Saved command and descriptor evidence
// alone does not supply complete Original or changed-setting readbacks.
const SINKS: &[Required] = &[
    Required {
        name: "display",
        bytes: 4,
        scope: Scope::Visual,
    },
    Required {
        name: "unaffected_ui",
        bytes: 4,
        scope: Scope::Visual,
    },
    Required {
        name: "game_image",
        bytes: 4,
        scope: Scope::Protected,
    },
    Required {
        name: "gpu_only_visibility",
        bytes: 4,
        scope: Scope::Protected,
    },
    Required {
        name: "indirect_args",
        bytes: 4,
        scope: Scope::Protected,
    },
    Required {
        name: "simulation_state",
        bytes: 4,
        scope: Scope::Protected,
    },
    Required {
        name: "streaming_feedback",
        bytes: 4,
        scope: Scope::Protected,
    },
    Required {
        name: "game_history",
        bytes: 4,
        scope: Scope::Protected,
    },
    Required {
        name: "game_completion",
        bytes: 4,
        scope: Scope::Protected,
    },
    Required {
        name: "logical_description",
        bytes: 4,
        scope: Scope::Protected,
    },
    Required {
        name: "frame_step",
        bytes: 4,
        scope: Scope::Protected,
    },
    Required {
        name: "unknown_consumer",
        bytes: 4,
        scope: Scope::Protected,
    },
];

fn control() -> Vec<Observation<'static>> {
    SINKS
        .iter()
        .map(|row| Observation {
            name: row.name,
            result: Ok(&[0x12, 0x54, 0x98, 0x76]),
        })
        .collect()
}

#[test]
fn native_v_pc15_original_compares_every_output_byte() {
    let original = control();
    let mut candidate = original.clone();
    candidate.reverse();
    assert_eq!(compare(SINKS, &original, &candidate, &[]), Ok(()));
    for i in 0..candidate.len() {
        let unchanged = candidate[i];
        candidate[i].result = Ok(&[0x12, 0x54, 0x98, 0x77]);
        assert_eq!(
            compare(SINKS, &original, &candidate, &[]),
            Err(Refusal::Changed(unchanged.name))
        );
        candidate[i] = unchanged;
    }
}

#[test]
fn native_v_pc15_override_cannot_change_protected_or_unaffected_outputs() {
    let original = control();
    let mut candidate = original.clone();
    candidate[0].result = Ok(&[0xaa, 0xbb, 0xcc, 0xdd]);
    assert_eq!(compare(SINKS, &original, &candidate, &["display"]), Ok(()));
    for i in 1..candidate.len() {
        let unchanged = candidate[i];
        candidate[i].result = Ok(&[0x12, 0x54, 0x98, 0x77]);
        assert_eq!(
            compare(SINKS, &original, &candidate, &["display"]),
            Err(Refusal::Changed(unchanged.name))
        );
        candidate[i] = unchanged;
    }
    assert_eq!(
        compare(SINKS, &original, &candidate, &["game_image"]),
        Err(Refusal::InvalidManifest)
    );
}

#[test]
fn native_v_pc15_readbacks_require_complete_independent_observations() {
    let original = control();
    let mut candidate = original.clone();
    let last = candidate.pop().unwrap();
    for (control, trial) in [(&original, &candidate), (&candidate, &original)] {
        assert_eq!(
            compare(SINKS, control, trial, &[]),
            Err(Refusal::Missing(last.name))
        );
    }
    candidate.push(Observation {
        result: Ok(&[0x12, 0x54, 0x98]),
        ..last
    });
    assert_eq!(
        compare(SINKS, &original, &candidate, &[]),
        Err(Refusal::WrongSize(last.name))
    );
    *candidate.last_mut().unwrap() = Observation {
        result: Err("unrun_writer_read"),
        ..last
    };
    assert_eq!(
        compare(SINKS, &candidate, &candidate, &[]),
        Err(Refusal::Unavailable(last.name, "unrun_writer_read"))
    );
    *candidate.last_mut().unwrap() = last;
    candidate.push(last);
    assert_eq!(
        compare(SINKS, &original, &candidate, &[]),
        Err(Refusal::Duplicate(last.name))
    );
    candidate.last_mut().unwrap().name = "unexpected_sink";
    assert_eq!(
        compare(SINKS, &original, &candidate, &[]),
        Err(Refusal::Unexpected("unexpected_sink"))
    );
    assert_eq!(compare(&[], &[], &[], &[]), Err(Refusal::InvalidManifest));
}
