//! The one in-tree list of retired seal rows (`catalogue/retired.tsv`).
//!
//! A retirement is a reviewed claim that a row has no decision consumer in the engine. The list holds
//! the row key, the refusals that cover it, the test that proves the claim and the lane that retired
//! it. The shared audit reads this file. To unretire a row, delete its line: the catalogue row still
//! says RETIRED, so the audit then counts it as a gap again.

use super::{RetiredKindProof, RetiredProof};
use rdna::seal::{InputKind, RowKey};
use std::sync::OnceLock;

pub(crate) const FILE: &str = include_str!("../gpu/native_frame/issue/allwhy/catalogue/retired.tsv");

#[derive(Debug, Clone)]
pub(crate) struct RetiredRow {
    pub key: RowKey<'static>,
    pub replacements: Vec<&'static str>,
    pub test: &'static str,
    pub retired_by: &'static str,
}

pub(crate) const KIND_HEADER: &str = "kind\tfamily\towner\tcheck_id\tpart\tprerequisite\treason\ttest\tretired_by";

/// One retired prescribed input kind of a live row (the file's kind section, fixm4gap). The row's other kinds stay
/// with the audit; deleting the line unretires the kind, and the audit counts its missing registration as a gap again.
#[derive(Debug, Clone)]
pub(crate) struct RetiredKind {
    pub kind: InputKind,
    pub key: RowKey<'static>,
    pub reason: &'static str,
    pub test: &'static str,
    pub retired_by: &'static str,
}

fn sections() -> (Vec<&'static str>, Vec<&'static str>) {
    let mut lines = FILE.lines().map(str::trim_end).filter(|line| !line.is_empty() && !line.starts_with('#'));
    assert_eq!(lines.next(), Some("family\towner\tcheck_id\tpart\tprerequisite\treplacements\ttest\tretired_by"),
        "retired.tsv header");
    let rows: Vec<_> = lines.by_ref().take_while(|line| *line != KIND_HEADER).collect();
    (rows, lines.collect())
}

/// Every retired kind of the file, in file order. A malformed line is a fault of the file, not a skipped kind.
pub(crate) fn kinds() -> &'static [RetiredKind] {
    static KINDS: OnceLock<Vec<RetiredKind>> = OnceLock::new();
    KINDS.get_or_init(|| {
        sections().1.into_iter().map(|line| {
            let columns: Vec<&'static str> = line.split('\t').collect();
            assert_eq!(columns.len(), 9, "retired.tsv kind row {line:?}");
            RetiredKind {
                kind: InputKind::parse(columns[0]).unwrap_or_else(|| panic!("retired.tsv kind {line:?}")),
                key: RowKey { family: columns[1], owner: columns[2], check: columns[3], part: columns[4], prerequisite: columns[5] },
                reason: columns[6],
                test: columns[7],
                retired_by: columns[8],
            }
        }).collect()
    })
}

/// The retired kind of `key`, if the file names one. The replay audit reads the file directly, as it reads row retirements.
pub(crate) fn kind_retired(key: RowKey<'_>, kind: InputKind) -> Option<&'static RetiredKind> {
    kinds().iter().find(|retired| retired.key == key && retired.kind == kind)
}

/// The proofs of the file's retired kinds of `family`, each with the check its test names (a test with no registered
/// check fails, so the audit reports the kind as a gap).
pub(crate) fn kind_proofs(family: &str, executable: impl Fn(&str) -> Option<fn() -> bool>) -> Vec<RetiredKindProof<'static>> {
    kinds().iter().filter(|retired| retired.key.family == family).map(|retired| RetiredKindProof {
        row: retired.key,
        kind: retired.kind,
        reason: retired.reason,
        retired_by: retired.retired_by,
        test: retired.test,
        executable: executable(retired.test).unwrap_or(|| false),
    }).collect()
}

/// Every retired row of the file, in file order. A malformed line is a fault of the file, not a skipped row.
pub(crate) fn rows() -> &'static [RetiredRow] {
    static ROWS: OnceLock<Vec<RetiredRow>> = OnceLock::new();
    ROWS.get_or_init(|| {
        sections().0.into_iter().map(|line| {
            let columns: Vec<&'static str> = line.split('\t').collect();
            assert_eq!(columns.len(), 8, "retired.tsv row {line:?}");
            RetiredRow {
                key: RowKey { family: columns[0], owner: columns[1], check: columns[2], part: columns[3], prerequisite: columns[4] },
                replacements: columns[5].split(", ").collect(),
                test: columns[6],
                retired_by: columns[7],
            }
        }).collect()
    })
}

/// The proofs of the file's rows of `family`. `executable` names the check a test runs; a row whose
/// test has no registered check gets one that always fails, so the audit reports it as a gap.
pub(crate) fn proofs(family: &str, executable: impl Fn(&str) -> Option<fn() -> bool>) -> Vec<RetiredProof<'static>> {
    rows().iter().filter(|row| row.key.family == family).map(|row| RetiredProof {
        row: row.key,
        replacements: Box::leak(row.replacements.clone().into_boxed_slice()),
        test: row.test,
        executable: executable(row.test).unwrap_or(|| false),
    }).collect()
}
