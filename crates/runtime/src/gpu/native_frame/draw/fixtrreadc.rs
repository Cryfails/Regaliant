use super::*;
use rdna::seal::{Outcome, Run, WitnessBatch};

pub(crate) fn stage_route_fixtures() -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    let at = At { queue: 0, submit: 1, seq: 0, packet: 0 };
    for mode in 0..8 {
        let expected = mode != targets::CB_MODE_RESOLVE;
        assert_eq!(adopt_stage_route(&mut rdna::seal::Evaluation::off(), mode), expected);
        assert_eq!(trial_stage_route(&mut batch, Run::Fixture, at, mode, false), expected);
        let outcome = if expected { Outcome::Pass } else { Outcome::Fail };
        assert_eq!(batch.events().last().unwrap().0.outcome(), outcome);
    }
    batch
}
