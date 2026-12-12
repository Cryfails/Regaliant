//! gfx10 resource descriptors: buffer (V#), image (T#) and sampler (S#).
//!
//! Field layouts from Mesa `src/amd/registers/gfx10-rsrc.json` (MIT; see
//! docs/PROVENANCE.md and docs/RENDERER.md).

// This module is also compiled by standalone descriptor tests. Keep its
// test-only observer independent of the frame renderer.
#[cfg(test)]
pub(crate) mod witness {
    use std::{cell::Cell, panic::Location};

    #[derive(Clone, Copy)]
    pub(crate) enum Check {
        Type,
        Bits,
        Extent,
    }

    type Listener = fn(Check, bool, &'static Location<'static>);
    thread_local! {
        static LISTENER: Cell<Option<Listener>> = const { Cell::new(None) };
    }

    pub(crate) fn with_listener<T>(listener: Listener, run: impl FnOnce() -> T) -> T {
        struct Restore(Option<Listener>);
        impl Drop for Restore {
            fn drop(&mut self) {
                LISTENER.with(|slot| slot.set(self.0));
            }
        }
        let _restore = Restore(LISTENER.with(|slot| slot.replace(Some(listener))));
        run()
    }

    #[track_caller]
    pub(super) fn decided(check: Check, passed: bool) {
        LISTENER.with(|slot| {
            if let Some(listener) = slot.get() {
                listener(check, passed, Location::caller());
            }
        });
    }
}

fn bits(v: u32, lo: u32, n: u32) -> u32 {
    (v >> lo) & ((1u32 << n) - 1)
}

/// Address encoded in the low 48 bits of two descriptor words.
#[inline(always)]
pub(crate) const fn buffer_address(low: u32, high: u32) -> u64 {
    low as u64 | ((high as u64 & 0xffff) << 32)
}

/// Address passed to the index-base packet by the guest index setter.
#[inline(always)]
pub(crate) const fn index_buffer_address(address: u64) -> u64 {
    address & !1
}

/// Width selected by VGT_INDEX_TYPE for the supported index formats.
#[inline(always)]
pub(crate) const fn index_element_width(index_type: u32) -> Option<u32> {
    match index_type & 3 {
        0 => Some(2),
        1 => Some(4),
        _ => None,
    }
}

/// Word 3 bits of a V# that neither RDNA2 ISA Table 37 nor Mesa `gfx10-rsrc.json` lists: V# bits 116:115 (word 3 bits 20:19) and 121 (bit 25).
pub const V_UNMAPPED_WORD3: u32 = 0b11 << 19 | 1 << 25;
/// The refusal of a V# whose TYPE (bits 127:126) is not 0 (`Vsharp::unmapped_field`).
pub const V_TYPE_NOT_BUFFER: &str = "buffer_type_not_buffer";
/// The refusal of a V# with a bit set in `V_UNMAPPED_WORD3` (`Vsharp::unmapped_field`).
pub const V_WORDS_UNMAPPED: &str = "buffer_words_unmapped";

/// The DST_SEL a V# selects, each 3-bit component with the values 2 and 3 read as 1 (the constant one). BEST EVIDENCE (owner G391, no text
/// defines them): RDNA2 ISA 8.1.8 Table 37 lists "0=0, 1=1, 4=R, 5=G, 6=B, 7=A"; AMD's own register enum (PAL `gfx9_plus_merged_enum.h`
/// `SQ_SEL_XYZW01`) names the two values `SQ_SEL_N_BC_1 = 2` (the "1" of the border colour family, a buffer access has no border colour)
/// and `SQ_SEL_RESERVED_1 = 3`; both end in 1 and both have the low bit of SEL_1 set, so both read as the constant 1 (named
/// `dst_sel_2_3_read_one`). `Vsharp::raw` keeps the words as the game wrote them. Cost: three mask tests per V# decoded.
pub const fn effective_dst_sel(dst_sel: u16) -> u16 {
    let mut out = 0u16;
    let mut i = 0;
    while i < 4 {
        let s = (dst_sel >> (3 * i)) & 7;
        out |= (if s == 2 || s == 3 { 1 } else { s }) << (3 * i);
        i += 1;
    }
    out
}

/// Buffer descriptor (4 dwords).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Vsharp {
    pub base: u64,
    pub stride: u32,
    pub num_records: u32,
    pub dst_sel: u16,
    pub format: u8,
    pub add_tid: bool,
    /// Range check (RDNA2 ISA 8.1.5 table 35): 0 index and offset, 1 index,
    /// 2 only NumRecords == 0, 3 raw (byte offset against NumRecords; a
    /// swizzled strided surface checks index and offset against the
    /// stride). The title's raw buffers use 3.
    pub oob_select: u8,
    /// covdesc2v2 (COVDESC-0041 and 0045, "decide only what executes"): 0 for a V# the stage decode decided, else why the decode left it
    /// undecided (`DEFERRED_TYPE`, `DEFERRED_WORDS`, `DEFERRED_FORMAT`). An undecided V# is bound as an unbound resource and a lane that runs an
    /// access through it names the refusal (`fmtbuf::not_decided_kind`, `rdna::translate::ADDR_NOT_DECIDED_TYPE`).
    pub deferred: u8,
    pub raw: [u32; 4],
}

/// `Vsharp::deferred`: TYPE is not 0, a word 3 bit no source lists is set, a formatted access reads a FORMAT no source names.
pub const DEFERRED_TYPE: u8 = 1;
pub const DEFERRED_WORDS: u8 = 2;
pub const DEFERRED_FORMAT: u8 = 3;

impl Vsharp {
    pub fn decode(w: &[u32]) -> Vsharp {
        Vsharp {
            base: buffer_address(w[0], w[1]),
            stride: bits(w[1], 16, 14),
            num_records: w[2],
            dst_sel: effective_dst_sel(bits(w[3], 0, 12) as u16),
            format: bits(w[3], 12, 7) as u8,
            add_tid: bits(w[3], 23, 1) != 0,
            oob_select: bits(w[3], 28, 2) as u8,
            deferred: 0,
            raw: [w[0], w[1], w[2], w[3]],
        }
    }

    /// The V# a stage binds in place of one it cannot decide (`reason` one of `DEFERRED_TYPE` and `DEFERRED_WORDS`, or `DEFERRED_FORMAT` with
    /// `self`'s own range): an unbound resource, FORMAT 0 with no records, so every access through it is out of range and reads 0 or drops its write
    /// (RDNA2 ISA 8.1.4 under Table 31 and 8.1.8: "A resource set to all zeros acts as an unbound texture or buffer (return 0,0,0,0)"). It records the
    /// reason; the lane that runs an access through it names the refusal. TYPE and the unlisted bits are not a buffer's words, so those two
    /// reasons drop every word of the V# (a formatted FORMAT keeps the range an untyped access of the same V# reads).
    pub fn undecided(&self, reason: u8) -> Vsharp {
        if reason == DEFERRED_FORMAT {
            return Vsharp { format: 0, deferred: reason, ..*self };
        }
        Vsharp { deferred: reason, ..Vsharp::decode(&[0; 4]) }
    }

    /// Which field a V# the decode must not decide is, if any (`reason` of `undecided`): TYPE and the unlisted bits of word 3 of every V# a vector
    /// access reads (`unmapped_field`), and for a formatted access that reads the V#'s own FORMAT a 7-bit id no source names (78 to 127; 0 is the unbound
    /// resource, 1 to 77 are Table 47's).
    pub fn undecided_reason(&self, formatted: bool) -> Option<u8> {
        match self.unmapped_field() {
            Some(V_TYPE_NOT_BUFFER) => Some(DEFERRED_TYPE),
            Some(_) => Some(DEFERRED_WORDS),
            None if formatted && !self.unbound() && rdna::format::gfx10(u16::from(self.format)).is_none() => Some(DEFERRED_FORMAT),
            None => None,
        }
    }

    /// `decode` for a V# a vector memory (typed or untyped buffer) access reads: a V# whose FORMAT is 0 (INVALID) is an unbound resource and holds
    /// no records (`unbound`), so every access through it is out of range. RDNA2 ISA 8.1.4, under Table 31: "The resource's data format must not
    /// be INVALID; that format has specific meaning (unbound resource), and for that case the data format is not replaced by the instruction's
    /// implied data format"; 8.1.8: "A resource set to all zeros acts as an unbound texture or buffer (return 0,0,0,0)" (Table 35: an access out
    /// of range reads 0, SEL_1 components 1, and a write is dropped). A scalar memory read does not read the data format (the SMEM chapter has no
    /// format), so a caller whose resource is read by a scalar load keeps `decode`. Cost: one 7-bit compare per V# decoded for a stage.
    pub fn decode_bound(w: &[u32]) -> Vsharp {
        let mut v = Vsharp::decode(w);
        if v.unbound() {
            v.num_records = 0;
            v.raw[2] = 0;
        }
        v
    }

    /// FORMAT (word 3 bits 18:12, V# bits 114:108) is 0, INVALID: an unbound resource (`decode_bound`).
    pub fn unbound(&self) -> bool {
        self.format == 0
    }

    /// SWIZZLE_ENABLE: word 1 bit 31 (Mesa `S_008F04_SWIZZLE_ENABLE_GFX6`; word 1 bit 30 is CACHE_SWIZZLE).
    pub fn swizzle_en(&self) -> bool {
        self.raw[1] >> 31 != 0
    }

    /// CACHE_SWIZZLE: word 1 bit 30 (V# bit 62). Read and ignored, by two sources. RDNA2 ISA 8.1.8, Table 37 (PDF p.73): "Cache
    /// swizzle: Buffer access. Optionally, swizzle texture cache TC L0 cache banks"; Mesa `gfx10-rsrc.json` `SQ_BUF_RSRC_WORD1`
    /// (bit 30, `CACHE_SWIZZLE`). It picks cache banks: the address of an access and the bytes it moves are the same with either
    /// value, and Vulkan has no such control, so nothing it selects can reach a draw or a dispatch. (The device resolver, `resolve.rs`,
    /// keeps its own refusal of word 1 bits 31:30: a V# a shader wrote is read by the kernel and not changed here.) Cost: none per draw (the
    /// accessor is a shift; no code calls it on the frame path).
    pub fn cache_swizzle(&self) -> bool {
        (self.raw[1] >> 30) & 1 != 0
    }

    /// RESOURCE_LEVEL: word 3 bit 24 (V# bit 120). RDNA2 ISA Table 37: "Resource Level: Set to 1"; Mesa `gfx10-rsrc.json`
    /// `SQ_BUF_RSRC_WORD3` "must be 1"; the game writes 0 in nearly every V# it builds (687,049 of 687,051 uses in the seven saves
    /// held) and 1 in two. The sources define 1 only, so 0 is not defined by a primary source. Owner G352 (12-09): 0 is accepted on the
    /// console's own evidence (the pictures drawn through those buffers) and labelled so, never "handled"; this is the same label as the
    /// T# field (`images/tsharp.rs`). Vulkan has no such field: a buffer is made from the address, the range, the stride and the format, so
    /// the bit cannot reach the card. Both values are therefore taken and the bit changes nothing (`resource_level_changes_no_decode`).
    /// The census (`--census`) prints the count by value and lists the uses of 1. Cost: none per draw.
    pub fn resource_level(&self) -> u32 {
        (self.raw[3] >> 24) & 1
    }

    /// LLC_NOALLOC: word 3 bits 27:26 (V# bits 123:122; gfx10.3 only). Not in RDNA2 ISA Table 37 (which lists no field at bits
    /// 123:121); Mesa `gfx10-rsrc.json` `SQ_BUF_RSRC_WORD3_gfx103` names it (`LLC_NOALLOC`, bits 26 to 27). The T# field of the same name
    /// is a cache allocation hint (ISA Table 45, bits 201:200, "LLC No-alloc"), and a hint to the last level cache never changes what an
    /// access reads or writes. Read and ignored; all four values change nothing. Cost: none per draw.
    pub fn llc_noalloc(&self) -> u32 {
        (self.raw[3] >> 26) & 3
    }

    /// TYPE: word 3 bits 31:30 (V# bits 127:126). ISA Table 37: "Type: Value == 0 for buffer. Overlaps upper two bits of four-bit TYPE
    /// field in 128-bit V# resource"; Mesa `SQ_BUF_RSRC_WORD3` "must be 0". A nonzero value is the upper half of an image type (a T#)
    /// and no source gives a V# that value a meaning, see `unmapped_field`.
    pub fn descriptor_type(&self) -> u32 {
        Self::type_of_word(self.raw[3])
    }

    pub(crate) fn type_of_word(word: u32) -> u32 { word >> 30 }

    pub(crate) fn buffer_type_valid(word: u32) -> bool { Self::type_of_word(word) == 0 }

    pub(crate) fn buffer_bits_valid(word: u32) -> bool { word & V_UNMAPPED_WORD3 == 0 }

    /// The first field of the V# that is not a buffer's or that no source defines: its refusal name (a `buffer_*` name of
    /// `native_frame::fmtbuf::refusal`), None for a V# whose every nonzero bit is a listed field. Two rules, both from the ISA's own
    /// table (RDNA2 ISA 8.1.8, Table 37, PDF p.73): TYPE nonzero (bits 127:126, "Value == 0 for buffer") is not a buffer; and bits
    /// 116:115 and 121 (word 3 bits 20:19 and 25) are listed by neither Table 37 (it has rows at 114:108, 118:117, 119, 120 and 125:124)
    /// nor Mesa `gfx10-rsrc.json` (`SQ_BUF_RSRC_WORD3` and `_gfx103`: 11:0, 18:12, 22:21, 23, 24, 26:27 gfx10.3, 28:29, 30:31), so a bit
    /// there has no meaning to read. Cost: two mask tests per V# a stage reads, once at its preparation (`stagedecode` `resolve`, through
    /// `fmtbuf::v_sharp_fields`), and the same two in the resolver kernel for a V# a shader wrote.
    pub fn unmapped_field(&self) -> Option<&'static str> {
        self.unmapped_field_with(&mut (), |word, _| Self::buffer_type_valid(word),
            |word, _| Self::buffer_bits_valid(word))
    }

    #[inline(always)]
    pub(crate) fn unmapped_field_with<S>(
        &self, state: &mut S, type_check: impl FnOnce(u32, &mut S) -> bool, bits_check: impl FnOnce(u32, &mut S) -> bool,
    ) -> Option<&'static str> {
        let buffer = type_check(self.raw[3], state);
        #[cfg(test)]
        witness::decided(witness::Check::Type, buffer);
        if !buffer { return Some(V_TYPE_NOT_BUFFER); }
        let valid = bits_check(self.raw[3], state);
        #[cfg(test)]
        witness::decided(witness::Check::Bits, valid);
        (!valid).then_some(V_WORDS_UNMAPPED)
    }

    /// Whether NUM_RECORDS counts records of `stride` bytes. RDNA2 ISA 8.1.5 (tables 33 and 35): the structured checks
    /// (OOB_SELECT 0 and 1) compare the index with NumRecords, and raw OOB_SELECT 3 does so only for a swizzled, strided
    /// surface (it checks `offset + payload > NumRecords` in bytes otherwise); NumRecords is in bytes when the stride is 0 or
    /// the surface is not swizzled, and in records otherwise (table 33, the rule OOB_SELECT 2 leaves).
    fn counts_records(&self) -> bool {
        self.stride != 0
            && match self.oob_select {
                0 | 1 => true,
                _ => self.swizzle_en(),
            }
    }

    /// Bytes addressable through the descriptor (None: no bounds check). OOB_SELECT 2 checks only `NumRecords == 0`
    /// (table 35): everything is out of bounds then, and nothing otherwise. The old core's rule; the native lanes use `isa_bytes`.
    pub fn byte_size(&self) -> Option<u64> {
        if self.oob_select == 2 {
            return (self.num_records == 0).then_some(0);
        }
        Some(self.extent())
    }

    /// Bytes addressable through the descriptor (None: the byte offset is not range checked), by the RDNA2 ISA, 8.1 Range
    /// Checking, Table 35: OOB_SELECT 0 checks `index >= NumRecords` and `offset >= stride`, so the bytes are the extent;
    /// 1 checks `index >= NumRecords` only (Mesa names it the structured check) and 2 checks `NumRecords == 0` only ("do not
    /// check bounds"): the byte offset is not bounded; 3 (raw) bounds the offset by `NumRecords` bytes. A V# with no records is
    /// out of range for every access under every select (0 and 1: index >= 0; 2: the check itself; 3: offset + payload > 0).
    /// The resolver kernel (`rdna::kernels::desc_resolve`) and `resolve::buffer_record` are the same rule.
    pub fn isa_bytes(&self) -> Option<u64> {
        let bounded = Self::isa_byte_extent_bounded(self.num_records, self.oob_select);
        #[cfg(test)]
        witness::decided(witness::Check::Extent, bounded);
        bounded.then(|| self.extent())
    }

    pub(crate) fn isa_byte_extent_bounded(records: u32, select: u8) -> bool {
        records == 0 || !matches!(select, 1 | 2)
    }

    /// Whether the V# does not check the byte offset of an access although it holds records: RDNA2 ISA 8.1, Table 35, OOB_SELECT 1
    /// (`index >= NumRecords` only) and 2 (`NumRecords == 0` only). An access at any byte offset is in range on the hardware then
    /// (the engine binds the bytes the V# states and a lane outside them names itself, `ADDR_RANGE_UNCHECKED`).
    pub fn unchecked(&self) -> bool {
        self.num_records != 0 && (self.oob_select == 1 || self.oob_select == 2)
    }

    /// Bytes the descriptor describes (whatever its range check).
    pub fn extent(&self) -> u64 {
        if self.counts_records() { self.num_records as u64 * self.stride as u64 } else { self.num_records as u64 }
    }

    /// Records an index may address (the index checks: an index at
    /// or beyond reads 0 and drops writes); u32::MAX when not checked.
    ///
    /// For a V# with OOB_SELECT 3 that is swizzled or adds the thread id (`oob3_end_checked`) the word is NumRecords whether or not the index is
    /// checked: rule A (`oob3_rule_a`) checks the index against it, rule B checks `offset + payload` against it (in bytes, ISA Table 35; the
    /// shader's end check, `rdna::translate::ADDR_OFFSET_END_CHECKED`) and no index.
    pub fn index_limit(&self) -> u32 {
        if self.stride != 0 && (self.oob_select <= 1 || (self.oob_select == 3 && self.swizzle_en())) || self.oob3_end_checked() { self.num_records } else { u32::MAX }
    }

    /// OOB_SELECT 3 on a V# that is swizzled (word 1 bit 31) or adds the thread id (word 3 bit 23): its range check is made at the end of the
    /// access (RDNA 2 ISA Table 35 "if (swizzle_en & const_stride != 0x0) OOB = (index >= NumRecords() || (offset+payload > stride)) else
    /// OOB = (offset+payload > NumRecords)"), by the translated access (`rdna::translate::ADDR_OFFSET_END_CHECKED`), not by the bytes bound.
    pub fn oob3_end_checked(&self) -> bool {
        self.oob_select == 3 && (self.swizzle_en() || self.add_tid)
    }

    /// Rule A of Table 35's select 3: swizzled with a stride (index against NumRecords, `offset + payload` against the stride); the other
    /// swizzled or ADD_TID V# of `oob3_end_checked` is rule B (`offset + payload` against NumRecords reduced by the SGPR offset).
    pub fn oob3_rule_a(&self) -> bool {
        self.oob_select == 3 && self.swizzle_en() && self.stride != 0
    }
}

/// Image descriptor (8 dwords).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tsharp {
    pub base: u64,
    pub min_lod: u32,
    pub format: u16,
    pub width: u32,
    pub height: u32,
    pub dst_sel: u16,
    pub base_level: u32,
    pub last_level: u32,
    pub sw_mode: u32,
    /// 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array, 14 2D MSAA, 15 2D MSAA array.
    pub ty: u32,
    pub depth: u32,
    pub base_array: u32,
    /// Mip count of the resource - 1 (word5[7:4]).
    pub max_mip: u32,
    pub raw: [u32; 8],
}

impl Tsharp {
    pub fn decode(w: &[u32]) -> Tsharp {
        Tsharp {
            base: ((w[0] as u64) << 8) | ((bits(w[1], 0, 8) as u64) << 40),
            min_lod: bits(w[1], 8, 12),
            format: bits(w[1], 20, 9) as u16,
            width: (bits(w[1], 30, 2) | (bits(w[2], 0, 12) << 2)) + 1,
            height: bits(w[2], 14, 14) + 1,
            dst_sel: bits(w[3], 0, 12) as u16,
            base_level: bits(w[3], 12, 4),
            last_level: bits(w[3], 16, 4),
            sw_mode: bits(w[3], 20, 5),
            ty: bits(w[3], 28, 4),
            depth: bits(w[4], 0, 13) + 1,
            base_array: bits(w[4], 16, 13),
            max_mip: bits(w[5], 4, 4),
            raw: [w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vsharp_from_capture() {
        // Fill kernel V# from the captured frame: 16-byte stride, 0x800
        // records, 32_32_32_32_UINT, identity swizzle.
        let v = Vsharp::decode(&[0xf6670000, 0x00100010, 0x00000800, 0x0004bfac]);
        assert_eq!(v.base, 0x10_f667_0000);
        assert_eq!(v.stride, 16);
        assert_eq!(v.format, 75);
        assert_eq!(v.dst_sel, 0xFAC);
        assert_eq!(v.byte_size(), Some(0x8000));
    }

    /// covdesc R1: FORMAT 0 (INVALID) is an unbound resource for the vector accesses (RDNA2 ISA 8.1.4 under Table 31 and 8.1.8): `decode_bound` holds
    /// no records for it, so every select gives an empty extent and no check reaches past it; every other FORMAT keeps `decode`'s V#, and
    /// `decode` itself is unchanged (a scalar read keeps its range).
    #[test]
    fn a_v_sharp_of_format_zero_is_unbound_and_holds_no_records() {
        for oob in 0..4u32 {
            for swizzle in [0u32, 1 << 31] {
                let w = [0x1100, 16 << 16 | swizzle, 8, 0xFAC | oob << 28];
                let v = Vsharp::decode_bound(&w);
                assert!(v.unbound(), "oob {oob}");
                assert_eq!((v.num_records, v.raw[2], v.byte_size(), v.isa_bytes(), v.extent(), v.unchecked()), (0, 0, Some(0), Some(0), 0, false), "oob {oob}");
                let checks_index = oob <= 1 || (oob == 3 && swizzle != 0);
                assert_eq!(v.index_limit(), if checks_index { 0 } else { u32::MAX }, "oob {oob}: an index is out of range where the V# checks one");
                // The scalar read keeps the words.
                let plain = Vsharp::decode(&w);
                assert!(plain.num_records == 8 && plain.extent() > 0, "oob {oob}");
            }
        }
        // Must change nothing: any other format decodes as `decode` does.
        for format in 1..128u32 {
            let w = [0x1100, 16 << 16, 8, format << 12 | 3 << 28];
            assert_eq!(Vsharp::decode_bound(&w), Vsharp::decode(&w), "format {format}");
            assert!(!Vsharp::decode_bound(&w).unbound());
        }
    }

    /// RDNA2 ISA 8.1.5 tables 33 and 35: the structured checks count records, raw OOB_SELECT 3 counts bytes unless the
    /// surface is swizzled and strided, and OOB_SELECT 2 only tells NumRecords == 0 from the rest.
    #[test]
    fn range_check_selects_size_the_buffer() {
        // Word 1: stride 16 in bits 16..30, swizzle enable in bit 31.
        let v = |oob: u32, swizzle: bool, stride: u32| Vsharp::decode(&[0, stride << 16 | (swizzle as u32) << 31, 100, oob << 28]);
        for (oob, swizzle, stride, bytes, limit) in [
            (0, false, 16, Some(1600), 100),
            (1, false, 16, Some(1600), 100),
            (1, false, 0, Some(100), u32::MAX),
            // Raw: bytes, even for a strided descriptor, until it is swizzled and strided.
            (3, false, 16, Some(100), u32::MAX),
            (3, false, 0, Some(100), u32::MAX),
            // (A swizzled surface of OOB_SELECT 3 has its range check at the end of the access, `oob3_end_checked`: the limit word is NumRecords.)
            (3, true, 0, Some(100), 100),
            (3, true, 16, Some(1600), 100),
            (2, false, 16, None, u32::MAX),
        ] {
            let d = v(oob, swizzle, stride);
            assert_eq!((d.byte_size(), d.index_limit()), (bytes, limit), "oob {oob} swizzle {swizzle} stride {stride}");
        }
        // No records: out of bounds everywhere under every check.
        assert_eq!(Vsharp::decode(&[0, 0, 0, 2 << 28]).byte_size(), Some(0));
    }

    /// covdesc2v2 (COVDESC-0035): which V# of OOB_SELECT 3 has its range check made at the end of the access, and by which rule of Table 35, for
    /// every select, swizzle, ADD_TID and stride (zero and not): only select 3 and a swizzled or ADD_TID V# do; rule A is swizzled with a stride.
    #[test]
    fn oob_select_three_end_check_rules_follow_table_35() {
        for oob in 0..4u32 {
            for swizzle in [false, true] {
                for add_tid in [false, true] {
                    for stride in [0u32, 4, 16] {
                        let w = [0, stride << 16 | (swizzle as u32) << 31, 100, oob << 28 | (add_tid as u32) << 23];
                        let v = Vsharp::decode(&w);
                        let end = oob == 3 && (swizzle || add_tid);
                        assert_eq!(v.oob3_end_checked(), end, "oob {oob} swizzle {swizzle} tid {add_tid} stride {stride}");
                        assert_eq!(v.oob3_rule_a(), oob == 3 && swizzle && stride != 0);
                        // A V# with no end check has the limit word it always had.
                        let before = if stride != 0 && (oob <= 1 || (oob == 3 && swizzle)) { 100 } else { u32::MAX };
                        assert_eq!(v.index_limit(), if end { 100 } else { before }, "oob {oob} swizzle {swizzle} tid {add_tid} stride {stride}");
                    }
                }
            }
        }
    }

    /// covdesc2v2 (COVDESC-0041 and 0045): which field a stage's decode leaves undecided, for every TYPE, every unlisted word 3 bit and every FORMAT id,
    /// for an access that reads the V#'s FORMAT and one that does not, and the V# it binds in its place (an unbound resource, FORMAT 0).
    #[test]
    fn an_undecided_v_sharp_is_unbound_and_names_its_field() {
        for ty in 0..4u32 {
            for unlisted in [None, Some(19u32), Some(20), Some(25)] {
                for format in 0..128u32 {
                    for formatted in [false, true] {
                        let w3 = ty << 30 | unlisted.map_or(0, |b| 1 << b) | format << 12 | 3 << 28;
                        let v = Vsharp::decode(&[0x1000, 16 << 16, 8, w3]);
                        assert_eq!(v.deferred, 0, "a decoded V# is a decided one");
                        let want = if ty != 0 {
                            Some(DEFERRED_TYPE)
                        } else if unlisted.is_some() {
                            Some(DEFERRED_WORDS)
                        } else if formatted && format >= 78 {
                            Some(DEFERRED_FORMAT)
                        } else {
                            None
                        };
                        assert_eq!(v.undecided_reason(formatted), want, "type {ty} unlisted {unlisted:?} format {format} formatted {formatted}");
                        if let Some(reason) = want {
                            let u = v.undecided(reason);
                            assert!(u.unbound() && u.deferred == reason, "{reason}");
                            // TYPE and the unlisted bits drop every word; a FORMAT keeps the range an untyped access of the same V# reads.
                            assert_eq!((u.base, u.num_records, u.add_tid, u.raw), if reason == DEFERRED_FORMAT { (0x1000, 8, false, v.raw) } else { (0, 0, false, [0; 4]) });
                            assert!(u.unmapped_field().is_none());
                        }
                    }
                }
            }
        }
    }

    /// RDNA2 ISA 8.1 Table 35: OOB_SELECT 1 and 2 do not check the byte offset of an access, so a V# with records and one of those
    /// selects is `unchecked`; 0 and 3 check it, and a V# with no records is out of range for every access (checked, not unchecked).
    #[test]
    fn only_selects_one_and_two_with_records_leave_the_byte_offset_unchecked() {
        let v = |oob: u32, records: u32| Vsharp::decode(&[0, 16 << 16, records, oob << 28]);
        for (oob, records, unchecked) in [(0, 8, false), (1, 8, true), (2, 8, true), (3, 8, false), (1, 0, false), (2, 0, false), (3, 0, false)] {
            assert_eq!(v(oob, records).unchecked(), unchecked, "oob {oob} records {records}");
        }
        // The extent the engine binds for it is the bytes the V# states (records of the stride for select 1, bytes for select 2).
        assert_eq!(v(1, 8).extent(), 128);
        assert_eq!(v(2, 8).extent(), 8);
    }

    /// Everything a V# decodes to or answers, apart from the raw words (the fields the rules below must leave alone).
    fn answers(v: &Vsharp) -> String {
        format!("{:?}", (v.base, v.stride, v.num_records, v.dst_sel, v.format, v.add_tid, v.oob_select, v.swizzle_en(), v.byte_size(), v.isa_bytes(), (v.extent(), v.index_limit(), v.unchecked(), v.unmapped_field())))
    }

    /// desc-0128, desc-0149, desc-0150 (and the must-change-nothing case): CACHE_SWIZZLE (word 1 bit 30), RESOURCE_LEVEL (word 3 bit
    /// 24) and LLC_NOALLOC (word 3 bits 27:26) are read at the bit positions of RDNA2 ISA Table 37 / Mesa `gfx10-rsrc.json`, and every
    /// value of each leaves every decoded field and every answer of the V# as it was, for a plain, a strided, a swizzled and a raw V#.
    #[test]
    fn cache_swizzle_resource_level_and_llc_noalloc_change_nothing_else() {
        // The captured fill V#, a V# with a stride and records under each select, a swizzled one and a raw one.
        let bases: [[u32; 4]; 5] = [
            [0xf667_0000, 0x0010_0010, 0x0000_0800, 0x0004_bfac],
            [0x1000, 16 << 16, 100, 1 << 28 | 0xfac],
            [0x2000, 16 << 16 | 1 << 31, 100, 3 << 28 | 2 << 21 | 0xfac],
            [0x3000, 0, 100, 3 << 28 | 0xfac],
            [0x4000, 4 << 16, 7, 2 << 28 | 1 << 23 | 0xfac],
        ];
        for w in bases {
            let base = Vsharp::decode(&w);
            assert_eq!((base.cache_swizzle(), base.resource_level(), base.llc_noalloc()), (false, 0, 0), "{w:08x?}");
            let want = answers(&base);
            assert_eq!(base.unmapped_field(), None);
            for cs in [0u32, 1] {
                for level in [0u32, 1] {
                    for llc in 0..4u32 {
                        let mut x = w;
                        x[1] = x[1] & !(1 << 30) | cs << 30;
                        x[3] = x[3] & !(1 << 24 | 3 << 26) | level << 24 | llc << 26;
                        let v = Vsharp::decode(&x);
                        assert_eq!((u32::from(v.cache_swizzle()), v.resource_level(), v.llc_noalloc()), (cs, level, llc), "{x:08x?}");
                        assert_eq!(answers(&v), want, "{x:08x?}");
                    }
                }
            }
        }
    }

    /// desc-0155, desc-0157: TYPE (bits 127:126) other than 0 and a set bit at V# 116:115 or 121 are named refusals; no other bit of
    /// any of the four words is (the listed fields are not refused by this rule), and the three fields above are not.
    #[test]
    fn a_v_sharp_type_and_the_bits_no_source_lists_are_named_refusals() {
        let ok = [0xf667_0000u32, 0x0010_0010, 0x0000_0800, 0x0004_bfac];
        assert_eq!(Vsharp::decode(&ok).unmapped_field(), None);
        for t in 1..4u32 {
            let mut w = ok;
            w[3] |= t << 30;
            assert_eq!(Vsharp::decode(&w).descriptor_type(), t);
            assert_eq!(Vsharp::decode(&w).unmapped_field(), Some(V_TYPE_NOT_BUFFER), "type {t}");
        }
        for bit in 0..32u32 {
            for word in 0..4usize {
                let mut w = ok;
                w[word] |= 1 << bit;
                let want = match (word, bit) {
                    (3, 19 | 20 | 25) => Some(V_WORDS_UNMAPPED),
                    (3, 30 | 31) => Some(V_TYPE_NOT_BUFFER),
                    _ => None,
                };
                assert_eq!(Vsharp::decode(&w).unmapped_field(), want, "word {word} bit {bit}");
            }
        }
        // The bit numbers are the sources': V# bit 116:115 is word 3 bits 20:19 and 121 is word 3 bit 25.
        assert_eq!(V_UNMAPPED_WORD3, (1 << 19) | (1 << 20) | (1 << 25));
        // TYPE wins where both are set (one name per V#).
        assert_eq!(Vsharp::decode(&[0, 0, 0, 3 << 30 | 1 << 25]).unmapped_field(), Some(V_TYPE_NOT_BUFFER));
    }
}

/// A descriptor a stage's code names, as read from guest memory.
#[derive(Clone, Debug, PartialEq)]
pub enum Resolved {
    Buffer(Vsharp),
    /// A base address and, for data loads at constant offsets, the bytes they
    /// read from it.
    Global(u64, Option<u64>),
    Image(Tsharp),
    /// The entries of an image table (None: unusable entry, bound as a
    /// dummy image).
    ImageTable(Vec<Option<Tsharp>>),
    Sampler([u32; 4]),
}

/// The resources of `plan` whose V# format and swizzle the translation
/// reads (format loads and stores, typed buffer ones included; a bit per
/// resource, all past 64). Other buffers keep them out of their spec: one
/// translation whatever the title's descriptors hold there (and a spec a
/// shader object alone can give, `guess_compute_spec`).
pub fn format_resources(insts: &[rdna::Inst], plan: &rdna::analysis::Plan) -> u64 {
    if plan.resources.len() > 64 {
        return u64::MAX;
    }
    let mut m = 0u64;
    for i in insts {
        let Some(n) = i.name() else { continue };
        let n = n.strip_prefix('t').unwrap_or(n);
        if n.starts_with("buffer_load_format_") || n.starts_with("buffer_store_format_") {
            if let Some(&(r, _)) = plan.inst_res.get(&i.pc) {
                m |= 1 << r.min(63);
            }
        }
    }
    m
}
