//! What a draw record answers of a register proof refusal, and what is carried when it answers nothing (owner G488, units FW and FW2).
//!
//! A draw whose stream left a register unproven refuses by that register's name (`register_unwritten:<NAME>`, `regvalid`). Two things
//! follow, in this order, before the draw is booked (no draw is refused and then retried):
//!
//! 1. Where the title's own record of that draw (joined to the packet by `feed`) states the register, the register is written with the
//!    record's value and proven. The value is the title's own word, rebuilt by the title's own arithmetic (`pairs`), never a value of this
//!    port's choosing. The stream stays the exact source: only a register the stream left unproven is answered, never one it proved.
//! 2. Where the record does not state it (the record is absent, or the title's code sends nothing the record holds) and the call carries
//!    (G487: `UnrunBook::carry`, a live call or a `--run-all` replay), the register is proven as the register file holds it, in game memory
//!    as it is, and the draw runs tainted `register_carried:<NAME>` (the lane notes it, `DrawLane::carried_regs`). The title sends every
//!    register it uses as a `{register index, value}` pair that sits in command-buffer memory; a register the stream never wrote is one the
//!    title never wrote on this queue in queue order, so the value in the file is what the GPU would hold. A strict replay stays as it was.
//!
//! A draw is skipped only where it cannot be built: that is decided later, by the decoder that reads the value (no program address, a
//! format with no Vulkan form), never here.
//!
//! The coverage of registers a record states is the table at the head of `pairs`. A register no record field states, and why:
//!
//! | register | reason (`unanswered` row) |
//! |---|---|
//! | `SPI_SHADER_USER_DATA_*`, `COMPUTE_USER_DATA_*` | `user_data_only_in_stream`: both the graphics binder (`+1d0c450`) and the compute binder (`+1d0a6e0`) write SET_SH_REG packets into the stream, so a user data word the stream left unwritten was never written on this queue; there is no value anywhere else to answer from (carried) |
//! | `CB_COLORn_PITCH`, `CB_COLORn_SLICE` | `title_never_writes_this_register` (carried) |
//! | `PA_SU_POLY_OFFSET_DB_FMT_CNTL` for format codes 0 and 2 | `title_value_is_uninitialised_stack` (carried) |
//! | any register of a field the draw's record did not state | `record_states_no_*` (carried) |

use std::collections::BTreeMap;

use parking_lot::Mutex;

use super::pairs;
use super::state::DrawRecord;
use crate::gpu::native_frame::regs::regvalid::{self, Ent};
use crate::gpu::native_frame::regs::{Regs, Space, CTX_BASE, SH_BASE, UC_BASE};

pub(crate) use pairs::reason;

/// One register write a record proves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mapped {
    pub address: u32,
    pub value: u32,
}

/// What the answer found for a refused draw that it could not answer: the refusal and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Unanswered {
    pub refusal: &'static str,
    pub reason: &'static str,
}

/// The register file a draw is prepared from, with what was done to it.
pub(crate) struct Prepared {
    pub regs: Regs,
    /// Refusal names written from the record (first to last).
    pub answered: Vec<&'static str>,
    /// Refusal names proven as the file holds them (`register_carried:`), under a carrying call only.
    pub carried: Vec<&'static str>,
}

/// Registers one draw may have answered or carried before the walk gives up and proves the three applied tables whole (a draw applies a few
/// hundred registers, so this is far above any real draw).
const MAX_WRITES: usize = 1024;

/// The refusal name's register (`register_unwritten:CB_COLOR0_BASE` gives `CB_COLOR0_BASE`).
pub(crate) fn register_of(refusal: &str) -> &str {
    refusal.split_once(':').map_or(refusal, |(_, register)| register)
}

/// The applied-table entry of the register named `register` (its name without the refusal prefix), and its file.
pub(crate) fn entry_named(register: &str) -> Option<(Space, &'static Ent)> {
    [(Space::Ctx, regvalid::DRAW_CTX), (Space::Sh, regvalid::DRAW_SH), (Space::Uc, regvalid::DRAW_UC)]
        .into_iter()
        .find_map(|(space, table)| table.iter().find(|ent| register_of(ent.name) == register).map(|ent| (space, ent)))
}

/// The file index of byte address `addr` in `space`.
fn index_of(space: Space, addr: u32) -> u32 {
    let base = match space {
        Space::Ctx => CTX_BASE,
        Space::Sh => SH_BASE,
        Space::Uc => UC_BASE,
    };
    (addr - base) / 4
}

/// The register `register` as the record's pairs state it, or why they do not.
pub(crate) fn mapped_in(record: &DrawRecord, pairs: &[(u32, u32)], register: &str) -> Result<Mapped, &'static str> {
    let Some((_, ent)) = entry_named(register) else { return Err(reason::NO_FIELD) };
    match pairs::value_at(pairs, ent.addr) {
        Some(value) => Ok(Mapped { address: ent.addr, value }),
        None => Err(pairs::why_unstated(record, ent.addr, register)),
    }
}

/// `mapped_in` for one register (rebuilds the record's pairs: the tests' form).
pub(crate) fn mapped(record: &DrawRecord, register: &str) -> Result<Mapped, &'static str> {
    mapped_in(record, &pairs::record_pairs(record), register)
}

/// Why a register no field states is refused or carried (`pairs::why_unstated`, by name).
pub(crate) fn refused_reason(record: &DrawRecord, register: &str) -> &'static str {
    match entry_named(register) {
        Some((_, ent)) => pairs::why_unstated(record, ent.addr, register),
        None => reason::NO_FIELD,
    }
}

/// The register file of a draw with every register its proof refusals name written from `record` (when it states them) or carried (when the
/// call carries), and the refusal names of each kind. `Ok(None)`: the draw has no proof refusal (nothing to prepare). `Err`: a refusal the
/// record does not state and the call does not carry (a strict replay), or one that no write proves: the draw keeps the stream's refusal.
pub(crate) fn regs_for(record: Option<&DrawRecord>, regs: &Regs, opcode: u32, carry: bool) -> Result<Option<Prepared>, Unanswered> {
    let first = match regvalid::draw(regs, opcode) {
        Ok(_) => return Ok(None),
        Err(name) if regvalid::is_proof_refusal(name) => name,
        Err(_) => return Ok(None),
    };
    let mut patched = regs.clone();
    // A predicated packet loses the proof of what it writes; this write is the record's, not the packet's.
    patched.unproven_writes = false;
    let pairs = record.map(pairs::record_pairs);
    let mut answered: Vec<&'static str> = Vec::new();
    let mut carried: Vec<&'static str> = Vec::new();
    let mut refusal = first;
    for _ in 0..MAX_WRITES {
        let unanswered = |reason| Unanswered { refusal, reason };
        let register = register_of(refusal);
        let Some((space, ent)) = entry_named(register) else { return Err(unanswered("refusal_names_no_applied_register")) };
        let stated = match (record, &pairs) {
            (Some(record), Some(pairs)) => mapped_in(record, pairs, register),
            _ => Err(reason::NO_FIELD),
        };
        match stated {
            Ok(write) => {
                if !patched.write_by_addr(write.address, write.value) {
                    return Err(unanswered("write_dropped"));
                }
                answered.push(refusal);
            }
            Err(_) if carry => {
                patched.proof.set(space, index_of(space, ent.addr));
                carried.push(refusal);
            }
            Err(why) => return Err(unanswered(why)),
        }
        match regvalid::draw(&patched, opcode) {
            Ok(_) => return Ok(Some(Prepared { regs: patched, answered, carried })),
            Err(name) if regvalid::is_proof_refusal(name) && name != refusal => refusal = name,
            Err(name) => return Err(Unanswered { refusal: name, reason: "write_did_not_prove_the_register" }),
        }
    }
    // More refusals than any draw applies: the refusal names do not converge. Nothing is guessed.
    Err(Unanswered { refusal, reason: "too_many_registers" })
}

/// The answers by name: `(answered, unanswered)` counts per key since the last `take_delta`.
static NOTES: Mutex<BTreeMap<String, (u64, u64)>> = Mutex::new(BTreeMap::new());

fn note_answered(refusal: &str) {
    NOTES.lock().entry(register_of(refusal).to_string()).or_default().0 += 1;
}

fn note_carried(refusal: &str) {
    NOTES.lock().entry(format!("carried:{}", register_of(refusal))).or_default().0 += 1;
}

fn note_unanswered(refusal: &str, reason: &str) {
    NOTES.lock().entry(format!("{}({reason})", register_of(refusal))).or_default().1 += 1;
}

/// The draw lane's one call: the register file to draw with (counted by name), or None for a draw with no proof refusal (it runs as it was) or
/// whose refusal no write proves (counted by name; the stream's refusal stands). `carry` is the call's carry flag (`UnrunBook::carry`).
pub(crate) fn attempt(record: Option<&DrawRecord>, regs: &Regs, opcode: u32, carry: bool) -> Option<Prepared> {
    // Must change nothing: with no record (the layer off, or a draw the hooks did not see) a call that does not carry (a strict replay) has
    // nothing to answer and nothing to carry, so the draw is not looked at here at all.
    if record.is_none() && !carry {
        return None;
    }
    match regs_for(record, regs, opcode, carry) {
        Ok(Some(prepared)) => {
            prepared.answered.iter().for_each(|name| note_answered(name));
            prepared.carried.iter().for_each(|name| note_carried(name));
            Some(prepared)
        }
        Ok(None) => None,
        Err(Unanswered { refusal, reason }) => {
            note_unanswered(refusal, reason);
            None
        }
    }
}

/// The answered (and carried) and unanswered counts since the last call, as `name=n,...` (`-` when none).
pub(crate) fn take_delta() -> (String, String) {
    let notes = std::mem::take(&mut *NOTES.lock());
    let join = |pick: fn(&(u64, u64)) -> u64| {
        let parts: Vec<String> = notes.iter().filter(|(_, value)| pick(value) != 0).map(|(key, value)| format!("{key}={}", pick(value))).collect();
        if parts.is_empty() { "-".to_string() } else { parts.join(",") }
    };
    (join(|value| value.0), join(|value| value.1))
}
