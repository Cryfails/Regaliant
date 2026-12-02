//! Version 1 visibility rows, shared by the hooks and offline reader.

use std::sync::OnceLock;

use super::{Tag, U, emit};

pub(crate) static DEPTH_COMPARE_IP: OnceLock<u64> = OnceLock::new();

pub(crate) fn set_depth_compare_ip(ip: u64) {
    let _ = DEPTH_COMPARE_IP.set(ip);
}

pub(crate) const DEPTH: u64 = 0xad91de;
pub(crate) const VIEW_CULL: u64 = 0xa1f560;
pub(crate) const VIEW_READ: u64 = 0xa1f020;
pub(crate) const VIEW_DRAW: u64 = 0xa1f290;
pub(crate) const DECAL: u64 = 0xa20cae;
pub(crate) const READBACK: u64 = 0x909970;

// Visibility evidence kinds.
pub(crate) const TITLE_COMPARE: u64 = 1;
pub(crate) const PORT_READ: u64 = 2;
pub(crate) const WALK_ENTRY: u64 = 3;
pub(crate) const WALK_EXTENT: u64 = 4;
pub(crate) const HELPER_REQUEST: u64 = 5;
pub(crate) const HELPER_CLAMPED: u64 = 6;
pub(crate) const C4_TITLE_FAULT: u64 = 7;
pub(crate) const C4_UNKNOWN_FAULT: u64 = 8;
pub(crate) const C4_PORT_RELEASE: u64 = 9;
pub(crate) const C4_SYNC_RELEASE: u64 = 10;

// Words definitions. Site-specific fields are documented at the emitters.
pub(crate) const DEPTH_COMPARE: u64 = 0x401;
pub(crate) const DEPTH_WRITER: u64 = 0x402;
pub(crate) const DEPTH_COST: u64 = 0x403;
pub(crate) const WALK_INPUT: u64 = 0x404;
pub(crate) const WAIT_LINK: u64 = 0x405;
pub(crate) const READBACK_INPUT: u64 = 0x406;
pub(crate) const C4_INPUT: u64 = 0x407;

// Wait reasons and results are local to visibility consumers.
pub(crate) const WRITER: u64 = 0x401;
pub(crate) const QUEUE_CATCH_UP: u64 = 0x402;
pub(crate) const WALK_DECISION: u64 = 0x403;

pub(crate) const FAST: u64 = 0x401;
pub(crate) const NO_PENDING: u64 = 0x402;
pub(crate) const ALREADY_COMPLETE: u64 = 0x403;
pub(crate) const WAITED: u64 = 0x404;
pub(crate) const NOT_COMPLETED: u64 = 0x405;
pub(crate) const TRUSTED_BLANK: u64 = 0x406;
pub(crate) const DISABLED: u64 = 0x407;
pub(crate) const NO_RANGE: u64 = 0x408;
pub(crate) const TIMED_OUT: u64 = 0x409;

// Gap reasons.
pub(crate) const DESCRIPTOR_UNKNOWN: u64 = 0x401;
pub(crate) const RANGE_UNKNOWN: u64 = 0x402;
pub(crate) const RETURN_UNKNOWN: u64 = 0x403;

// Exact writer and version require a join with the committed writer ranges.
pub(crate) fn range(parent: u64, site: u64, evidence: u64, address: u64, bytes: u64, disposition: u64) -> u64 {
    emit(Tag::Visibility, parent, [site, evidence, address, bytes, U, U, U, disposition])
}
