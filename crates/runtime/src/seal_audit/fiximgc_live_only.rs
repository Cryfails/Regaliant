use crate::seal_audit::LiveOnlyProof;

// A live feed is absent in the dedicated saved replay. PendingMaps, recorded
// image incarnations, device offers and remap operands can be exercised outside
// the running game. Keep unwitnessed cases open in the shared audit.
pub(super) const PROOFS: &[LiveOnlyProof<'static>] = &[];
