//! Normalize the five legacy catalogue headers without losing merge identity.

use super::{RetiredProof, Row, RowKey, valid_retirement};
use rdna::seal::registry::{self, Entry, SiteOwner};
use std::collections::BTreeSet;
use std::path::Path;

pub(crate) const DIRECTORY: &str = "src/gpu/native_frame/issue/allwhy/catalogue";
pub(crate) const FAMILIES: [&str; 5] = ["wifcomp", "wifdraw", "wifimg", "wifrange", "wiftrans"];

#[derive(Debug)]
pub(crate) struct Catalogue {
    pub family: &'static str,
    pub rows: String,
    pub crosswalk: String,
}

impl Catalogue {
    pub(crate) fn in_tree(runtime: &Path, family: &'static str) -> Result<Self, std::io::Error> {
        let directory = runtime.join(DIRECTORY);
        Ok(Self {
            family,
            rows: std::fs::read_to_string(directory.join(format!("{family}.tsv")))?,
            crosswalk: std::fs::read_to_string(directory.join(format!("{family}.seal.tsv")))?,
        })
    }

    pub(crate) fn entries(&self) -> Result<Vec<Entry<'_>>, String> {
        registry::parse(self.family, &self.crosswalk)
    }

    pub(crate) fn catalogue_rows(&self) -> Result<Vec<Row<'_>>, String> {
        parse(self.family, &self.rows)
    }
}

pub(crate) fn parse<'a>(family: &'a str, source: &'a str) -> Result<Vec<Row<'a>>, String> {
    let mut lines = source.lines();
    let header: Vec<_> = lines
        .next()
        .ok_or_else(|| format!("{family}: empty catalogue"))?
        .split('\t')
        .collect();
    let columns: BTreeSet<_> = header.iter().copied().collect();
    if columns.len() != header.len() {
        return Err(format!("{family}: duplicate catalogue column"));
    }
    let find = |names: &[&str]| {
        let choices: Vec<_> = header
            .iter()
            .enumerate()
            .filter_map(|(index, name)| names.contains(name).then_some(index))
            .collect();
        match choices.as_slice() {
            [one] => Ok(*one),
            _ => Err(format!(
                "{family}: missing or ambiguous column {}",
                names[0]
            )),
        }
    };
    let owner = find(&["owner", "owner_function"])?;
    let check = find(&["check_id"])?;
    let prerequisite = find(&["prerequisite"])?;
    let kinds = find(&["mode", "stand_in_kind", "stand_in"])?;
    let authority = find(&["domain_authority"])?;
    let coverage = header.iter().position(|column| *column == "coverage");
    let part = if family == "wifdraw" || family == "wifimg" {
        Some(find(&["part", "part_or_multiplicity"])?)
    } else {
        None
    };

    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    for (index, line) in lines.enumerate() {
        let columns: Vec<_> = line.split('\t').collect();
        if columns.len() != header.len() || columns.iter().any(|column| column.trim().is_empty()) {
            return Err(format!("{family}:{}: malformed catalogue row", index + 2));
        }
        let key = RowKey {
            family,
            owner: columns[owner],
            check: columns[check],
            part: part.map_or("0", |part| columns[part]),
            prerequisite: columns[prerequisite],
        };
        if !seen.insert(key) {
            return Err(format!(
                "{family}:{}: duplicate catalogue key {key:?}",
                index + 2
            ));
        }
        rows.push(Row {
            key,
            kinds: columns[kinds],
            source: columns[authority],
            retired: coverage.is_some_and(|column| columns[column] == "RETIRED"),
        });
    }
    if rows.is_empty() {
        return Err(format!("{family}: catalogue has no data rows"));
    }
    Ok(rows)
}

/// The denominator is compared against a separately selected producer/guard roster.
/// A reviewed rename can be provided explicitly, and has to retain a destination row.
pub(crate) fn reconcile(
    rows: &[Row<'_>],
    inventory: &[Row<'_>],
    renames: &[(RowKey<'_>, RowKey<'_>)],
    retired: &[RetiredProof<'_>],
) -> Result<(), String> {
    let current: BTreeSet<_> = rows.iter().map(|row| row.key).collect();
    let expected: BTreeSet<_> = inventory.iter().map(|row| row.key).collect();
    let mut retired_keys = BTreeSet::new();
    for proof in retired {
        if !retired_keys.insert(proof.row)
            || !expected.contains(&proof.row)
            || !rows.iter().any(|row| row.key == proof.row && row.retired)
            || !valid_retirement(proof)
        {
            return Err(format!("invalid catalogue retirement {:?}", proof.row));
        }
    }
    for row in rows.iter().filter(|row| row.retired) {
        if !retired_keys.contains(&row.key) {
            return Err(format!("catalogue retirement has no proof {:?}", row.key));
        }
    }
    let mut old_names = BTreeSet::new();
    let mut new_names = BTreeSet::new();
    for &(from, to) in renames {
        if from.family != to.family
            || !expected.contains(&from)
            || !current.contains(&to)
            || current.contains(&from)
            || !old_names.insert(from)
            || !new_names.insert(to)
        {
            return Err(format!("invalid catalogue rename {from:?} -> {to:?}"));
        }
    }
    for missing in expected.difference(&current) {
        if !old_names.contains(missing) {
            return Err(format!(
                "catalogue deleted an inventoried producer/guard {missing:?}"
            ));
        }
    }
    Ok(())
}

// Pinned to the join126 tip (lead 12-11): the joined, keyed-merged catalogue is the reconciled roster.
// These pinned bodies preview the cold audit, with no local paths or family-tree writes.
// The integrated zero-gap gate uses the in-tree catalogues and their reconciled roster.
#[cfg(test)]
pub(crate) const PREVIEW: [(&str, &str); 5] = [
    ("wifcomp", "95e8717b78c32bdba14d73f9bd1662da755cee46"),
    ("wifdraw", "95e8717b78c32bdba14d73f9bd1662da755cee46"),
    ("wifimg", "95e8717b78c32bdba14d73f9bd1662da755cee46"),
    ("wifrange", "95e8717b78c32bdba14d73f9bd1662da755cee46"),
    ("wiftrans", "95e8717b78c32bdba14d73f9bd1662da755cee46"),
];

#[cfg(test)]
pub(crate) fn from_preview(runtime: &Path, family: &str, commit: &str) -> Result<String, String> {
    let path = format!("{commit}:crates/runtime/{DIRECTORY}/{family}.tsv");
    let output = std::process::Command::new("git")
        .current_dir(runtime)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_COMMON_DIR")
        .args(["show", &path])
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(format!("{path}: pinned catalogue object unavailable"));
    }
    String::from_utf8(output.stdout).map_err(|error| format!("{path}: {error}"))
}

pub(crate) fn runtime_path() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Check the named census/refusal keys against the production guard inventory.
pub(crate) fn known_producer_row(key: &str) -> bool {
    let inventory = include_str!("../gpu/native_frame/issue/allwhy/producers.tsv");
    inventory.lines().any(|row| {
        let mut fields = row.split('\t').skip(3);
        fields.next() == Some("name")
            && fields.next().and_then(|value| value.split_once("=\""))
                .is_some_and(|(_, value)| value.strip_suffix('"') == Some(key))
    })
}

pub(crate) fn known_boundary(owner: SiteOwner<'_>) -> bool {
    owner.file.starts_with("crates/runtime/src/") || owner.file.starts_with("crates/rdna/src/")
}
