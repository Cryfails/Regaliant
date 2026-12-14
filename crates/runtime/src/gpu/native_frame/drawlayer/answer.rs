//! What a draw record can answer of a register proof refusal (owner G488, unit FW).
//!
//! A draw whose stream left a register unwritten refuses by that register's name (`register_unwritten:<NAME>`, `regvalid`). Where the
//! title's own record of that draw (joined to the packet by `feed`) states the field the register holds, the draw is prepared again
//! from the stream with that register written, once, and counted by name. The record's field is the title's own value, read on the
//! title thread at the moment the title stated it (G171, G488). A register no field of the record states is never guessed: the
//! refusal stays, and `unanswered` names the register and why (`COVERAGE`).
//!
//! Coverage (owner G398, every register this module reads, each value it can hold):
//!
//! | register | record field | status |
//! |---|---|---|
//! | `PA_CL_VPORT_XSCALE`, `_XOFFSET`, `_YOFFSET` | `state.viewport.rect` | handled: half the extent, half the sum (AMD: screen = scale * ndc + offset) |
//! | `PA_CL_VPORT_ZSCALE`, `_ZOFFSET` | `state.viewport.z` | handled: the title's stored float bits |
//! | `PA_SC_VPORT_SCISSOR_0_TL`, `_BR` | `state.view.scissor` | handled: x and y cut to 15 bits at bits 0 and 16, the title's top bits ORed in |
//! | `PA_CL_VPORT_YSCALE` | none | refused: the sign (y up or down) is the title setter's choice and no field states it |
//! | `PA_SC_VPORT_ZMIN_0`, `_ZMAX_0` | none | refused: the record holds no depth range |
//! | `CB_COLORn_*`, `DB_Z_INFO`, `DB_STENCIL_INFO` | `state.targets` | refused: the owner-to-register map is not proven from the encoder's flush code |
//! | `CB_BLENDn_CONTROL`, `CB_TARGET_MASK`, `PA_SU_SC_MODE_CNTL`, `DB_DEPTH_CONTROL`, `DB_STENCIL_CONTROL` | prepared words | refused: not proven to be the register words |
//! | `VGT_INDEX_TYPE` | `state.index.width` | refused: the register also holds policy and packing bits the record does not state |
//! | every SH register (user data) | none | refused: the record holds no user data |
//!
//! A refusal stays only where no value exists to run on: a register the game never wrote and the record does not state has no memory
//! to read (G487 carries missing proofs of memory contents; a register is not memory).

use std::collections::BTreeMap;

use parking_lot::Mutex;

use super::state::{DrawRecord, ScissorWriter, State, VIEWPORT};
use crate::gpu::native_frame::regs::regvalid::{self, REGISTER_UNWRITTEN};
use crate::gpu::native_frame::regs::Regs;

pub(crate) const PA_CL_VPORT_XSCALE: u32 = 0x2843c;
pub(crate) const PA_CL_VPORT_XOFFSET: u32 = 0x28440;
pub(crate) const PA_CL_VPORT_YSCALE: u32 = 0x28444;
pub(crate) const PA_CL_VPORT_YOFFSET: u32 = 0x28448;
pub(crate) const PA_CL_VPORT_ZSCALE: u32 = 0x2844c;
pub(crate) const PA_CL_VPORT_ZOFFSET: u32 = 0x28450;
pub(crate) const PA_SC_VPORT_SCISSOR_0_TL: u32 = 0x28250;
pub(crate) const PA_SC_VPORT_SCISSOR_0_BR: u32 = 0x28254;

/// Why a record does not answer a register. These are reasons printed in the `unanswered` counts, never refusal names a draw is booked
/// with (the draw keeps the refusal the stream gave it).
pub(crate) mod reason {
    pub const NO_VIEWPORT: &str = "record_states_no_viewport";
    pub const NO_SCISSOR: &str = "record_states_no_scissor";
    pub const SCISSOR_TEMPLATE_UNREAD: &str = "scissor_template_unread";
}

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

/// Registers a loop of answers may write for one draw (a draw applies a few hundred registers; these are the ones a record states).
const MAX_WRITES: usize = 16;

fn halves(low: i32, high: i32) -> (u32, u32) {
    let (low, high) = (i64::from(low), i64::from(high));
    // Half the extent and half the sum: exact in f32 below 2^24, and the title's rectangles are 15 bit.
    ((((high - low) as f32) * 0.5).to_bits(), (((high + low) as f32) * 0.5).to_bits())
}

/// The scissor words the title builds: x and y at bits 0 and 16 (15 bits each), its template's top bits ORed in.
fn scissor_words(state: &State) -> Result<(u32, u32), &'static str> {
    let scissor = &state.view.scissor;
    if scissor.writer == ScissorWriter::None {
        return Err(reason::NO_SCISSOR);
    }
    if !scissor.flags_read {
        return Err(reason::SCISSOR_TEMPLATE_UNREAD);
    }
    let [x0, y0, x1, y1] = scissor.rect;
    Ok(((x0 & 0x7fff) | ((y0 & 0x7fff) << 16) | scissor.flags[0], (x1 & 0x7fff) | ((y1 & 0x7fff) << 16) | scissor.flags[1]))
}

/// The register `register` (its name without `register_unwritten:`) as the record states it, or why it does not.
pub(crate) fn mapped(record: &DrawRecord, register: &str) -> Result<Mapped, &'static str> {
    let state = &record.state;
    let viewport = || {
        if state.have & VIEWPORT == 0 { Err(reason::NO_VIEWPORT) } else { Ok(state.viewport) }
    };
    let write = |address, value| Ok(Mapped { address, value });
    match register {
        "PA_CL_VPORT_XSCALE" => {
            let rect = viewport()?.rect;
            write(PA_CL_VPORT_XSCALE, halves(rect[0], rect[2]).0)
        }
        "PA_CL_VPORT_XOFFSET" => {
            let rect = viewport()?.rect;
            write(PA_CL_VPORT_XOFFSET, halves(rect[0], rect[2]).1)
        }
        "PA_CL_VPORT_YOFFSET" => {
            let rect = viewport()?.rect;
            write(PA_CL_VPORT_YOFFSET, halves(rect[1], rect[3]).1)
        }
        "PA_CL_VPORT_ZSCALE" => write(PA_CL_VPORT_ZSCALE, viewport()?.z[0]),
        "PA_CL_VPORT_ZOFFSET" => write(PA_CL_VPORT_ZOFFSET, viewport()?.z[1]),
        "PA_SC_VPORT_SCISSOR_0_TL" => write(PA_SC_VPORT_SCISSOR_0_TL, scissor_words(state)?.0),
        "PA_SC_VPORT_SCISSOR_0_BR" => write(PA_SC_VPORT_SCISSOR_0_BR, scissor_words(state)?.1),
        other => Err(refused_reason(other)),
    }
}

/// Why a register no field states stays refused (the coverage table above).
pub(crate) fn refused_reason(register: &str) -> &'static str {
    if register == "PA_CL_VPORT_YSCALE" {
        "yscale_sign_not_stated"
    } else if register.starts_with("PA_SC_VPORT_ZM") {
        "depth_range_not_stated"
    } else if register.starts_with("CB_COLOR") || register.starts_with("DB_Z_") || register.starts_with("DB_STENCIL_INFO")
        || register.starts_with("DB_RENDER")
    {
        "owner_register_map_unproven"
    } else if register.starts_with("CB_BLEND") || register == "CB_TARGET_MASK" || register == "PA_SU_SC_MODE_CNTL"
        || register == "DB_DEPTH_CONTROL" || register == "DB_STENCIL_CONTROL"
    {
        "prepared_words_not_proven_register_words"
    } else if register == "VGT_INDEX_TYPE" {
        "index_type_policy_bits_not_stated"
    } else if register.starts_with("SPI_SHADER_USER_DATA") || register.starts_with("COMPUTE_USER_DATA") {
        "record_holds_no_user_data"
    } else {
        "no_record_field"
    }
}

/// The register file of a draw with every register its proof refusal names written from `record`, when the record states all of them:
/// the file and the refusal names that were answered (first to last). `Ok(None)`: the draw has no proof refusal (nothing to answer).
pub(crate) fn regs_for(record: &DrawRecord, regs: &Regs, opcode: u32) -> Result<Option<(Regs, Vec<&'static str>)>, Unanswered> {
    let first = match regvalid::draw(regs, opcode) {
        Ok(_) => return Ok(None),
        Err(name) if regvalid::is_proof_refusal(name) => name,
        Err(_) => return Ok(None),
    };
    let mut patched = regs.clone();
    // A predicated packet loses the proof of what it writes; this write is the record's, not the packet's.
    patched.unproven_writes = false;
    let mut answered: Vec<&'static str> = Vec::new();
    let mut refusal = first;
    for _ in 0..MAX_WRITES {
        let unanswered = |reason| Unanswered { refusal, reason };
        let Some(register) = refusal.strip_prefix(REGISTER_UNWRITTEN).and_then(|rest| rest.strip_prefix(':')) else {
            return Err(unanswered("not_an_unwritten_register"));
        };
        let write = mapped(record, register).map_err(unanswered)?;
        if !patched.write_by_addr(write.address, write.value) {
            return Err(unanswered("write_dropped"));
        }
        answered.push(refusal);
        match regvalid::draw(&patched, opcode) {
            Ok(_) => return Ok(Some((patched, answered))),
            Err(name) if regvalid::is_proof_refusal(name) && !answered.contains(&name) => refusal = name,
            Err(name) => return Err(Unanswered { refusal: name, reason: "write_did_not_prove_the_register" }),
        }
    }
    Err(Unanswered { refusal, reason: "too_many_registers" })
}

/// The answers by name: `(answered, unanswered)` counts per key since the last `take_delta`.
static NOTES: Mutex<BTreeMap<String, (u64, u64)>> = Mutex::new(BTreeMap::new());

fn note_answered(refusal: &str) {
    NOTES.lock().entry(register_of(refusal).to_string()).or_default().0 += 1;
}

fn note_unanswered(refusal: &str, reason: &str) {
    NOTES.lock().entry(format!("{}({reason})", register_of(refusal))).or_default().1 += 1;
}

fn register_of(refusal: &str) -> &str {
    refusal.split_once(':').map_or(refusal, |(_, register)| register)
}

/// The draw lane's one call: the register file to draw with, when the record answers the draw's register proof refusal (counted by
/// name), else None (counted by name when there was a refusal to answer). None also for a draw with no proof refusal: it runs as it was.
pub(crate) fn attempt(record: &DrawRecord, regs: &Regs, opcode: u32) -> Option<Regs> {
    match regs_for(record, regs, opcode) {
        Ok(Some((patched, names))) => {
            for name in names {
                note_answered(name);
            }
            Some(patched)
        }
        Ok(None) => None,
        Err(Unanswered { refusal, reason }) => {
            note_unanswered(refusal, reason);
            None
        }
    }
}

/// The answered and unanswered counts since the last call, as `name=n,...` (`-` when none), and the totals of each.
pub(crate) fn take_delta() -> (String, String) {
    let notes = std::mem::take(&mut *NOTES.lock());
    let join = |pick: fn(&(u64, u64)) -> u64| {
        let parts: Vec<String> = notes.iter().filter(|(_, value)| pick(value) != 0).map(|(key, value)| format!("{key}={}", pick(value))).collect();
        if parts.is_empty() { "-".to_string() } else { parts.join(",") }
    };
    (join(|value| value.0), join(|value| value.1))
}
