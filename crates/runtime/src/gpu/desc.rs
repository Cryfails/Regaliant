//! gfx10 resource descriptors: buffer (V#), image (T#) and sampler (S#).
//!
//! Field layouts from Mesa `src/amd/registers/gfx10-rsrc.json` (MIT; see
//! docs/PROVENANCE.md and docs/RENDERER.md).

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

/// Buffer descriptor (4 dwords).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Vsharp {
    pub base: u64,
    pub stride: u32,
    pub num_records: u32,
    pub dst_sel: u16,
    pub format: u8,
    pub add_tid: bool,
    /// Range check: 0 structured (index and offset), 1 structured (index),
    /// 2 none, 3 raw (byte offset). Values from LLVM's MLIR AMDGPU lowering
    /// (makeBufferRsrc: "0 = structured, 1 = check index, 2 = none, 3 =
    /// either swizzles or testing against offset field"); the title's raw
    /// buffers use 3.
    pub oob_select: u8,
    pub raw: [u32; 4],
}

impl Vsharp {
    pub fn decode(w: &[u32]) -> Vsharp {
        Vsharp {
            base: buffer_address(w[0], w[1]),
            stride: bits(w[1], 16, 14),
            num_records: w[2],
            dst_sel: bits(w[3], 0, 12) as u16,
            format: bits(w[3], 12, 7) as u8,
            add_tid: bits(w[3], 23, 1) != 0,
            oob_select: bits(w[3], 28, 2) as u8,
            raw: [w[0], w[1], w[2], w[3]],
        }
    }

    /// Bytes addressable through the descriptor (None: no bounds check). The old core's rule; the native lanes use `isa_bytes`.
    pub fn byte_size(&self) -> Option<u64> {
        if self.oob_select == 2 {
            return None;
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
        if self.num_records == 0 {
            return Some(0);
        }
        if self.oob_select == 1 || self.oob_select == 2 {
            return None;
        }
        Some(self.extent())
    }

    /// Bytes the descriptor describes (whatever its range check).
    pub fn extent(&self) -> u64 {
        if self.stride == 0 { self.num_records as u64 } else { self.num_records as u64 * self.stride as u64 }
    }

    /// Records an index may address (structured range checks: an index at
    /// or beyond reads 0 and drops writes); u32::MAX when not checked.
    pub fn index_limit(&self) -> u32 {
        if self.oob_select <= 1 && self.stride != 0 { self.num_records } else { u32::MAX }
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
