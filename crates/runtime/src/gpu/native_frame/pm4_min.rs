//! The reader's refusal rules for the shape of a packet (rows cp1-0023, -0024, -0026, -0027, -0030, -0031, -0034, -0066): how many payload
//! dwords an opcode must carry, and the words of a register or private packet that no source defines. Each rule names its input and the
//! packet is not run; nothing here changes a packet that fits its layout.
//!
//! Cost per packet: one table load and one compare (`PAYLOAD_MIN`, 256 bytes, in cache), about 1 ns against the reader's 52 ns per packet;
//! a private packet adds one `match` and a compare; a SET_CONTEXT_REG one shift and compare. No guest memory is read, nothing is kept per frame.

use crate::hle::libs::agc_cmd::{op, pop};

/// The minimum payload of every opcode the reader runs, in dwords after the header (PAL `PM4_<ENGINE>_<OP>_SIZEDW__CORE` of
/// `gfx9_plus_merged_f32_{pfp,me,mec}_pm4_packets.h` counts the header, so the payload is that constant less one; the PFP, ME and MEC
/// constants of each opcode below agree unless noted). This title's own command library (`hle/libs/agc_cmd.rs`) writes exactly these
/// counts for the opcodes it emits (`hdr(op, <payload>)` of each emitter). An entry of 0 is an opcode with no minimum here:
///  - the draws and dispatches, which refuse short packets under their own names (`draw_opcode_unsupported:<op>`, `dispatch_packet_short`);
///  - SET_PREDICATION, the LOAD_* packets and EVENT_WRITE, which have their own length rules (`predication_field_unmodelled`,
///    `load_packet_layout_unmodelled`, `occlusion_event_no_address`);
///  - NOP (PAL size 1: no payload), the opcodes that are named and never run (SET_CONFIG_REG, SET_SH_REG_OFFSET) and unknown opcodes.
/// An entry of 1 never fires (a packet has at least one payload dword) and only records PAL's size.
pub(super) const PAYLOAD_MIN: [u8; 256] = {
    let mut t = [0u8; 256];
    t[op::SET_BASE as usize] = 3; // PFP 4
    t[op::CLEAR_STATE as usize] = 1; // PFP 2
    t[op::INDEX_BUFFER_SIZE as usize] = 1; // PFP 2
    t[op::COND_EXEC as usize] = 4; // PFP 5, MEC 5
    t[op::INDEX_BASE as usize] = 2; // PFP 3
    t[op::CONTEXT_CONTROL as usize] = 2; // PFP 3, ME 3
    t[op::NUM_INSTANCES as usize] = 1; // PFP 2
    t[op::WRITE_DATA as usize] = 3; // PAL PFP/ME/MEC: four core dwords including header. The zero-transfer rule is in effects::write_data.
    t[op::WAIT_REG_MEM as usize] = 6; // PFP 7, ME 7, MEC 7
    t[op::INDIRECT_BUFFER as usize] = 3; // PFP 4, MEC 4
    t[op::COPY_DATA as usize] = 5; // PFP 6, ME 6, MEC 6
    t[op::PFP_SYNC_ME as usize] = 1; // PFP 2, ME 2
    t[op::RELEASE_MEM as usize] = 7; // ME 8, MEC 8
    t[op::DMA_DATA as usize] = 6; // PFP 7, ME 7, MEC 7
    t[op::ACQUIRE_MEM as usize] = 7; // PFP 8, ME 8, MEC 8
    t[op::REWIND as usize] = 1; // PFP 2, MEC 2
    t[op::SET_CONTEXT_REG as usize] = 1; // PFP 2, ME 2
    t[op::SET_SH_REG as usize] = 1; // ME 2, MEC 2
    t[op::SET_SH_REG_INDEX as usize] = 1; // PFP 2, ME 2, MEC 2
    t[op::SET_UCONFIG_REG as usize] = 1; // PFP 2, ME 2, MEC 2
    t[op::SET_UCONFIG_REG_INDEX as usize] = 1; // PFP 2, ME 2
    t[op::WAIT_REG_MEM64 as usize] = 8; // PFP 9, ME 9, MEC 9
    t
};

#[inline(always)]
pub(super) fn payload_fits(opcode: u32, words: u64) -> bool {
    payload_fits_with::<rdna::seal::Off>(&mut rdna::seal::Evaluation::off(), opcode, words)
}

#[inline(always)]
pub(super) fn payload_fits_with<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, opcode: u32, words: u64,
) -> bool {
    if words >= u64::from(PAYLOAD_MIN[opcode as usize & 255]) {
        rdna::decide!(P, evaluation, "translation.reader.packet.packet_size.yes", true)
    } else {
        rdna::decide!(P, evaluation, "translation.reader.packet.packet_size.no", false)
    }
}

/// The minimum argument count of a private NOP operation (`[NOP header, DS_MAGIC, op, args...]`): the arguments the library writes for it
/// (`hle/libs/agc_cmd.rs`, the call of `private` for each operation, and the field list beside each `pop` constant). `None` for an
/// operation with its own length rule (`LOD_STATS` in `Reader::private`) or an unknown operation.
pub(super) fn private_args_min(operation: u32) -> Option<u32> {
    Some(match operation {
        pop::FLIP => 5,                       // handle, index, mode, arg lo, arg hi
        pop::WAIT_SAFE_FOR_RENDERING => 2,    // handle, index
        pop::WORKLOADS_ACTIVE => 2,           // stream, count, then the ids
        pop::WORKLOAD_COMPLETE => 2,          // stream, id
        pop::PUSH_MARKER | pop::SET_MARKER => 2, // color, then the text words (at least one: the terminator)
        pop::POP_MARKER => 0,
        pop::BRANCH => 13,                    // ctl, compare address lo/hi, mask lo/hi, reference lo/hi, two targets of (lo, hi, size and cp)
        pop::DRAW_INDEX_MULTI_INSTANCED => 6, // count, address lo/hi, ids lo/hi, instances
        pop::ACB_RESET => 1,                  // operation
        pop::CONTEXT_STATE => 1,              // operation
        _ => return None,
    })
}

/// The detail of `packet_payload_short` for a private operation: `PRIVATE_DETAIL | operation` (an opcode is below 0x100, so the two never meet).
pub(super) const PRIVATE_DETAIL: u32 = 0x100;

/// The details of `reg_index_unmodelled` for the context-register packets: the dword-1 field above bit 15 is added to the form (the SH and
/// UCONFIG forms keep the details they have: the field itself).
/// PAL `PM4_PFP_SET_CONTEXT_REG` ordinal2: `reg_offset : 16`, `reserved1 : 16`: a nonzero reserved field has no rule.
pub(super) const CTX_RESERVED_DETAIL: u32 = 0x1_0000;
/// SET_CONTEXT_REG_INDEX (0x6A): the opcode is in PAL's `IT_OPCODE_TYPE` list only (`gfx9_plus_merged_pm4_it_opcodes.h`); no PAL packet struct
/// defines its words, so every such packet is named, whatever it holds.
pub(super) const CTX_INDEX_FORM_DETAIL: u32 = 0x2_0000;

/// The BRANCH words the library defines (`sceAgcCbBranch`): the first word is `(mode & 3) | (func & 7) << 8` and the two target words are
/// `size & 0xFFFFF | (cp & 3) << 28` (the cache policy, all four values defined as for INDIRECT_BUFFER's `cache_policy`). The walk reads the compare
/// function (bits 10:8) and the sizes (19:0) and nothing else, and the mode bits 1:0, which `Reader::branch_fields_defined` takes as 0 call-and-return and
/// 1 chain (counted `branch_mode_chain:1`; 2 and 3 refuse as `branch_mode_undefined:<mode>`): any bit the library does not write is named `private_field_unmodelled:<op>` and not run.
const BRANCH_CTL_DEFINED: u32 = 7 << 8 | 3;
const BRANCH_TARGET_DEFINED: u32 = 0xF_FFFF | 3 << 28;

/// Whether a BRANCH carries a bit in its control word or in either target word that no source defines.
#[inline]
pub(super) fn branch_field_unmodelled(ctl: u32, target1: u32, target2: u32) -> bool {
    ctl & !BRANCH_CTL_DEFINED != 0 || (target1 | target2) & !BRANCH_TARGET_DEFINED != 0
}
