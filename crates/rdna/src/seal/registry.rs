//! Checked crosswalk format shared by the host validator and the replay audit.
//!
//! Each line declares a reachable branch for one row, scenario, and class.
//! Repeat a branch across slots/classes by repeating its exact site binding.
//! Legacy keys survive migration, including prerequisite and part/multiplicity.
//! The production identities are workspace-relative file::qualified-function;
//! result types and patterns are Rust fragments resolved at the production site.

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum InputKind {
    Exact,
    Premise,
    Tainted,
    Varied,
    Device,
}

impl InputKind {
    pub fn parse(code: &str) -> Option<Self> {
        Some(match code {
            "E" => Self::Exact,
            "P" => Self::Premise,
            "T" => Self::Tainted,
            "V" => Self::Varied,
            "G" => Self::Device,
            _ => return None,
        })
    }

    pub const fn code(self) -> &'static str {
        match self {
            Self::Exact => "E",
            Self::Premise => "P",
            Self::Tainted => "T",
            Self::Varied => "V",
            Self::Device => "G",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct RowKey<'a> {
    pub family: &'a str,
    pub owner: &'a str,
    pub check: &'a str,
    pub part: &'a str,
    pub prerequisite: &'a str,
}

pub const HEADER: &str = concat!(
    "owner\tcheck_id\tpart\tprerequisite\tscenario\tinput_kind\tclass\t",
    "source\tproof\tpredicate\tbranch\toutcome\tproduction\tconsumption\tconsumer\t",
    "result_type\tresult_pattern\n",
);

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ExpectedOutcome<'a> {
    Pass,
    Fail,
    Route(&'a str),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SiteOwner<'a> {
    pub file: &'a str,
    pub function: &'a str,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BranchBinding<'a> {
    pub predicate: &'a str,
    pub branch: &'a str,
    pub outcome: ExpectedOutcome<'a>,
    pub production: SiteOwner<'a>,
    pub consumption: &'a str,
    pub consumer: SiteOwner<'a>,
    pub result_type: &'a str,
    pub result_pattern: &'a str,
}

#[derive(Debug)]
pub struct Entry<'a> {
    pub row: RowKey<'a>,
    pub scenario: &'a str,
    pub kind: InputKind,
    pub class: &'a str,
    pub source: &'a str,
    pub proof: &'a str,
    pub binding: BranchBinding<'a>,
}

pub fn parse<'a>(family: &'a str, source: &'a str) -> Result<Vec<Entry<'a>>, String> {
    let mut lines = source.lines();
    if lines.next() != Some(HEADER.trim_end()) {
        return Err(format!("{family}: invalid seal crosswalk header"));
    }
    let mut keys = std::collections::BTreeSet::new();
    lines
        .enumerate()
        .map(|(index, line)| {
            let error = |message| format!("{family}:{}: {message}", index + 2);
            let fields: Vec<_> = line.split('\t').collect();
            let [
                owner,
                check,
                part,
                prerequisite,
                scenario,
                kind,
                class,
                source,
                proof,
                predicate,
                branch,
                outcome,
                production,
                consumption,
                consumer,
                result_type,
                result_pattern,
            ] = fields.as_slice()
            else {
                return Err(error("wrong seal crosswalk field count"));
            };
            if fields
                .iter()
                .any(|field| field.trim() != *field || field.is_empty())
            {
                return Err(error("empty or untrimmed seal crosswalk field"));
            }
            let row = RowKey {
                family,
                owner,
                check,
                part,
                prerequisite,
            };
            let kind = InputKind::parse(kind).ok_or_else(|| error("unknown input kind"))?;
            let outcome = match *outcome {
                "pass" => ExpectedOutcome::Pass,
                "fail" => ExpectedOutcome::Fail,
                name => ExpectedOutcome::Route(
                    name.strip_prefix("route:")
                        .filter(|route| !route.is_empty())
                        .ok_or_else(|| error("unknown outcome"))?,
                ),
            };
            let production =
                site_owner(production).ok_or_else(|| error("invalid production owner"))?;
            let consumer =
                site_owner(consumer).ok_or_else(|| error("invalid consumption owner"))?;
            if !keys.insert((row, *scenario, kind, *class, *branch)) {
                return Err(error("duplicate seal obligation key"));
            }
            Ok(Entry {
                row,
                scenario,
                kind,
                class,
                source,
                proof,
                binding: BranchBinding {
                    predicate,
                    branch,
                    outcome,
                    production,
                    consumption,
                    consumer,
                    result_type,
                    result_pattern,
                },
            })
        })
        .collect()
}

fn site_owner(source: &str) -> Option<SiteOwner<'_>> {
    let (file, function) = source.split_once("::")?;
    let path = file
        .strip_prefix("crates/rdna/src/")
        .or_else(|| file.strip_prefix("crates/runtime/src/"))?;
    if function.is_empty()
        || !path.ends_with(".rs")
        || path.contains('\\')
        || path.split('/').any(|part| matches!(part, "" | "." | ".."))
    {
        return None;
    }
    Some(SiteOwner { file, function })
}
