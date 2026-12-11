//! The one in-tree list of retired seal rows (`catalogue/retired.tsv`).
//!
//! A retirement is a reviewed claim that a row has no decision consumer in the engine. The list holds
//! the row key, the refusals that cover it, the test that proves the claim and the lane that retired
//! it. The shared audit reads this file. To unretire a row, delete its line: the catalogue row still
//! says RETIRED, so the audit then counts it as a gap again.

use super::RetiredProof;
use rdna::seal::RowKey;
use std::sync::OnceLock;

pub(crate) const FILE: &str = include_str!("../gpu/native_frame/issue/allwhy/catalogue/retired.tsv");

#[derive(Debug, Clone)]
pub(crate) struct RetiredRow {
    pub key: RowKey<'static>,
    pub replacements: Vec<&'static str>,
    pub test: &'static str,
    pub retired_by: &'static str,
}

/// Every retired row of the file, in file order. A malformed line is a fault of the file, not a skipped row.
pub(crate) fn rows() -> &'static [RetiredRow] {
    static ROWS: OnceLock<Vec<RetiredRow>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let mut lines = FILE.lines().map(str::trim_end).filter(|line| !line.is_empty() && !line.starts_with('#'));
        assert_eq!(lines.next(), Some("family\towner\tcheck_id\tpart\tprerequisite\treplacements\ttest\tretired_by"),
            "retired.tsv header");
        lines.map(|line| {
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
