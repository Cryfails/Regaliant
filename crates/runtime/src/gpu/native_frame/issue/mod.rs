//! M1: native issue of a saved frame (no game, `dsport --native-replay`).
//!
//! `seam` is the shared contract every M1 lane codes against (M1-PLAN.md sections 1 and 2): traits and small data
//! types only. Lane A adds the walk scheduler, the arena, barriers and the final copy here (`sched`, `arena`,
//! `barrier`); lanes B, D, F and G implement the other traits in their own files.

pub mod seam;
