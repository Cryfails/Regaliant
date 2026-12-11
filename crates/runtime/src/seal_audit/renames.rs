//! Reviewed owner renames. A row keeps its check, part and prerequisite and changes only its owner
//! when the function that owned it moved. The pinned roster still names the old owner, so the shared
//! audit pairs each old row with the row of the new owner and the catalogue has to retain it.

use super::{Row, RowKey};

/// (family, old owner, new owner). stagedecode's `observe_unprepared` and `observe_stage_registers`
/// were replaced by the one stage preparation path in `stage_prepare.rs`: `pair` drives the stages and
/// decides their applicability, `pre` reads the register facts of one stage. The range plan row is owned
/// by the native operand provider's `plan`.
pub(crate) const OWNERS: &[(&str, &str, &str)] = &[
    ("wiftrans", "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared",
        "crates/runtime/src/gpu/native_frame/stagedecode/stage_prepare.rs::pair"),
    ("wiftrans", "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_stage_registers",
        "crates/runtime/src/gpu/native_frame/stagedecode/stage_prepare.rs::pre"),
    ("wifrange", "stagedecode.rs::NativeStages::observe_unprepared_with",
        "stagedecode/stage_prepare.rs::Native::plan"),
];

/// The reviewed renames of `family`: every roster row of an old owner paired with the same row under
/// its new owner. A pair is returned only when the roster row is gone from `current`, so a row that
/// never moved is not renamed.
pub(crate) fn reviewed<'a>(family: &str, roster: &[Row<'a>], current: &[Row<'a>]) -> Vec<(RowKey<'a>, RowKey<'a>)> {
    roster.iter().filter_map(|row| {
        let (_, _, new) = OWNERS.iter().find(|(f, old, _)| *f == family && *old == row.key.owner)?;
        let renamed = RowKey { owner: new, ..row.key };
        (!current.iter().any(|candidate| candidate.key == row.key)
            && current.iter().any(|candidate| candidate.key == renamed)).then_some((row.key, renamed))
    }).collect()
}
