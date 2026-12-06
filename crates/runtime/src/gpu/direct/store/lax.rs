//! The lax compute store's forms (test side only; `--run-all` of the saved-frame replay, never the live game).
//!
//! A strict store refuses a program whose translation takes a form nothing proves (`compute_image_table`, a wave
//! mode the old core's per-program lists ask for, a cross-lane form no measurement covers). The lax store is a NEW
//! store folder built from a lax capture (`--lax-input`): the same translator and the same native spec, each such
//! form taken one stated way, the way recorded in the entry (`lax.txt` beside the program's files). The replay reads
//! it only under `--run-all` and only after the strict store has no program for a dispatch, and then taints the
//! dispatch with `stand_in:lax_<form>`. No existing store is ever written.

use std::collections::BTreeMap;
use std::path::Path;

/// The names of the forms (the taint reads `stand_in:lax_<name>`).
pub(crate) mod forms {
    /// The old core runs the program with a per-lane or lane-vote mode (`shaders::apply_modes`), which the native
    /// translation does not have: the program is translated in the portable lane model (`compute::native_spec`).
    pub const WAVE_MODE: &str = "wave_mode";
    /// A cross-lane form no measurement proves (`lanes.rs`) is translated as the translator emits it.
    pub const CROSS_LANE: &str = "cross_lane";
    /// An image table (an array of sampled images indexed by the shader) is bound as the table of the dispatch's own
    /// T#s, each entry that does not resolve bound as the first entry that does.
    pub const IMAGE_TABLE: &str = "image_table";
}

/// The file of a lax capture folder: one row per shape, `<shape id> <form>[,<form>...]`.
pub(crate) const INPUT_FILE: &str = "lax-forms.txt";
/// The file in a lax store entry: one row per form, `<form> <the way it was taken>`.
pub(crate) const ENTRY_FILE: &str = "lax.txt";

/// The stated way a form is taken (what `lax.txt` records).
pub(crate) fn way(form: &str) -> &'static str {
    match form {
        forms::WAVE_MODE => "portable_lane_model (the old core's per_lane and lane_votes lists are not applied)",
        forms::CROSS_LANE => "as_translated (no measurement proves the form)",
        forms::IMAGE_TABLE => "entries_as_the_dispatch_has_them (an entry that does not resolve binds the first one that does)",
        _ => "unknown",
    }
}

/// The known form named `name`, else None.
pub(crate) fn known(name: &str) -> Option<&'static str> {
    [forms::WAVE_MODE, forms::CROSS_LANE, forms::IMAGE_TABLE].into_iter().find(|f| *f == name)
}

/// The rows of `lax-forms.txt` for `shapes` (shape id -> forms).
pub(crate) fn render_input(shapes: &BTreeMap<u64, Vec<&'static str>>) -> String {
    let mut text = String::new();
    for (id, list) in shapes {
        text.push_str(&format!("{id:016x} {}\n", list.join(",")));
    }
    text
}

/// Parses `lax-forms.txt`: shape id -> forms. A row that does not parse, or names a form this build does not know, is an error.
pub(crate) fn parse_input(text: &str) -> Result<BTreeMap<u64, Vec<&'static str>>, String> {
    let mut out = BTreeMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (id, list) = line.split_once(' ').ok_or_else(|| format!("lax-forms row without forms: {line}"))?;
        let id = u64::from_str_radix(id, 16).map_err(|_| format!("lax-forms row with a bad shape id: {line}"))?;
        let list = list.trim().split(',').map(|f| known(f).ok_or_else(|| format!("lax-forms row with an unknown form {f}"))).collect::<Result<Vec<_>, _>>()?;
        out.insert(id, list);
    }
    Ok(out)
}

/// Reads a capture folder's `lax-forms.txt`.
pub(crate) fn read_input(input: &Path) -> Result<BTreeMap<u64, Vec<&'static str>>, String> {
    let path = input.join(INPUT_FILE);
    parse_input(&std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?)
}

/// The text of an entry's `lax.txt` for `forms`.
pub(crate) fn render_entry(list: &[&'static str]) -> String {
    list.iter().map(|f| format!("{f} {}\n", way(f))).collect()
}

/// The forms an entry's `lax.txt` names.
pub(crate) fn parse_entry(text: &str) -> Vec<&'static str> {
    text.lines().filter_map(|l| known(l.split_whitespace().next()?)).collect()
}

/// The first cross-lane form of a program no measurement proves (`lanes::unproven_cross_lane`), by its key.
pub(crate) fn unproven_cross_lane(insts: &[rdna::Inst], wave64: bool, group_threads: u64) -> Option<String> {
    super::lanes::unproven_cross_lane(insts, wave64, group_threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lax_forms_file_round_trips_and_refuses_an_unknown_form() {
        let shapes: BTreeMap<u64, Vec<&'static str>> = [(1, vec![forms::WAVE_MODE]), (0xabc, vec![forms::WAVE_MODE, forms::CROSS_LANE])].into();
        assert_eq!(parse_input(&render_input(&shapes)).unwrap(), shapes);
        assert!(parse_input("0000000000000001 made_up\n").is_err());
        assert!(parse_input("zz wave_mode\n").is_err());
        assert_eq!(parse_entry(&render_entry(&[forms::IMAGE_TABLE, forms::WAVE_MODE])), vec![forms::IMAGE_TABLE, forms::WAVE_MODE]);
    }
}
