//! Depth-stencil preset words and raster state by constructor order.
//!
//! Pure functions. Nothing here is called from a boot path yet (lane L7A step 2 wires them).

use ash::vk;

use super::record::NotOwned;
use super::super::packet::{
    self, Gap, PassSlot, RasterValue, Read, CASCADE, CASCADE_ALT, SPOT,
};
use super::super::tables;

// Return RVAs of the three `+0x902350` raster constructor calls, in call order
// (edx = 0, 1, 2). Source: TRACE-PASS-SETUP.md 1a (spot: output stores at
// +0xa12f2c/+0xa12f5a/+0xa12f88, i.e. the instruction after each call at
// +0xa12f27/+0xa12f55/+0xa12f83) and 1b (cascade shared body: calls at
// +0xa13ec6/+0xa13eee/+0xa13f16, returns +0xa13ecb/+0xa13ef3/+0xa13f1b, as
// the pass-slot table in section 3 lists them).
pub(in crate::gpu::native_pass) const SPOT_RETURNS: [u32; 3] = [0xa12f2c, 0xa12f5a, 0xa12f88];
pub(in crate::gpu::native_pass) const CASCADE_RETURNS: [u32; 3] = [0xa13ecb, 0xa13ef3, 0xa13f1b];

/// One stencil face of the preset, mapped through `tables`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Face {
    pub compare: vk::CompareOp,
    pub fail: tables::StencilOpMap,
    pub pass: tables::StencilOpMap,
    pub depth_fail: tables::StencilOpMap,
}

/// The 32 preset bytes at `+911ab0`'s first argument, decoded.
///
/// `refmask` keeps the raw dwords at +0x10..+0x1f (two pairs); their meaning is
/// not decoded here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct DepthStencil {
    pub depth_control: u32,
    pub stencil_control: u32,
    pub refmask: [[u32; 2]; 2],
    pub stencil_enable: bool,
    pub z_enable: bool,
    /// DB_DEPTH_CONTROL Z write bit (bit 2) alone. The old core's `z_write`
    /// also needs the bound format, so it is not computed here.
    pub z_write_bit: bool,
    pub depth_bounds: bool,
    pub z_compare: vk::CompareOp,
    pub back_face: bool,
    pub front: Face,
    /// Equals `front` when `back_face` is clear, as the old core does.
    pub back: Face,
}

fn dword(bytes: &[u8; 32], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn mapped<T>(value: tables::Mapped<T>, name: &'static str) -> Result<T, NotOwned> {
    value.map_err(|tables::Unsupported(trace)| NotOwned::at(name, trace, 0))
}

fn face(compare: u32, word: u32, name: &'static str) -> Result<Face, NotOwned> {
    Ok(Face {
        compare: mapped(tables::compare_op(compare), name)?,
        fail: mapped(tables::stencil_op(word & 0xf), name)?,
        pass: mapped(tables::stencil_op((word >> 4) & 0xf), name)?,
        depth_fail: mapped(tables::stencil_op((word >> 8) & 0xf), name)?,
    })
}

/// DB_DEPTH_CONTROL at +0x04, DB_STENCIL_CONTROL at +0x0c. A selector that has
/// no mapping refuses; it is never replaced by a default.
pub(in crate::gpu::native_pass) fn decode_depth_stencil(bytes: &[u8; 32]) -> Result<DepthStencil, NotOwned> {
    let depth_control = dword(bytes, 0x04);
    let stencil_control = dword(bytes, 0x0c);
    let back_face = depth_control & 0x80 != 0;
    let front = face((depth_control >> 8) & 7, stencil_control & 0xff_ffff, "preset.stencil.front")?;
    let back = if back_face {
        face((depth_control >> 20) & 7, (stencil_control & 0xff_ffff) >> 12, "preset.stencil.back")?
    } else { front };
    Ok(DepthStencil {
        depth_control, stencil_control,
        refmask: [[dword(bytes, 0x10), dword(bytes, 0x14)], [dword(bytes, 0x18), dword(bytes, 0x1c)]],
        stencil_enable: depth_control & 1 != 0,
        z_enable: depth_control & 2 != 0,
        z_write_bit: depth_control & 4 != 0,
        depth_bounds: depth_control & 8 != 0,
        z_compare: mapped(tables::compare_op((depth_control >> 4) & 7), "preset.depth.compare")?,
        back_face, front, back,
    })
}

/// Slot i takes the record whose `ret_rva` is constructor call i's return for
/// this bind. Polygon line mode keeps the `R+0x168` fallback (the caller still
/// checks those bytes); every slot is then the line value. A missing record
/// refuses as `PassStale`, a record under the wrong call as `RasterMismatch`,
/// and a repeated call as `RasterAmbiguous` (a dedicated `raster_order` gap
/// kind is a step 2 change in packet.rs).
pub(in crate::gpu::native_pass) fn raster_by_order(slot: &PassSlot, bind_rva: u32, polygon: u8) -> [Read<RasterValue>; 3] {
    if polygon != 0 {
        return [Ok(packet::raster_value(packet::Raster { mode: 0x20, ..Default::default() })); 3];
    }
    let returns = match bind_rva {
        SPOT => SPOT_RETURNS,
        CASCADE | CASCADE_ALT => CASCADE_RETURNS,
        _ => return [Err(Gap::PassSetup); 3],
    };
    let known = |k: usize| slot.valid & (2 << k) != 0 && slot.raster[k].serial_lo == slot.serial as u32;
    std::array::from_fn(|i| {
        let hits = (0..3).filter(|&k| known(k) && slot.raster[k].ret_rva == returns[i]).collect::<Vec<_>>();
        match hits[..] {
            [] => Err(Gap::PassStale),
            [k] if k == i => Ok(packet::raster_value(slot.raster[k])),
            [_] => Err(Gap::RasterMismatch),
            _ => Err(Gap::RasterAmbiguous),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::packet::{raster_output, Raster};

    // The old core's decode, copied from exec/draw.rs compare_op, stencil_op and
    // the face split at its depth-stencil setter.
    fn old_compare(f: u32) -> vk::CompareOp {
        match f & 7 {
            0 => vk::CompareOp::NEVER, 1 => vk::CompareOp::LESS, 2 => vk::CompareOp::EQUAL,
            3 => vk::CompareOp::LESS_OR_EQUAL, 4 => vk::CompareOp::GREATER, 5 => vk::CompareOp::NOT_EQUAL,
            6 => vk::CompareOp::GREATER_OR_EQUAL, _ => vk::CompareOp::ALWAYS,
        }
    }
    fn old_stencil(op: u32) -> vk::StencilOp {
        match op & 0xF {
            1 => vk::StencilOp::ZERO, 3 | 4 => vk::StencilOp::REPLACE,
            5 => vk::StencilOp::INCREMENT_AND_CLAMP, 6 => vk::StencilOp::DECREMENT_AND_CLAMP,
            7 => vk::StencilOp::INVERT, 8 => vk::StencilOp::INCREMENT_AND_WRAP,
            9 => vk::StencilOp::DECREMENT_AND_WRAP, _ => vk::StencilOp::KEEP,
        }
    }

    fn preset(dctl: u32, sctl: u32) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[4..8].copy_from_slice(&dctl.to_le_bytes());
        b[12..16].copy_from_slice(&sctl.to_le_bytes());
        b[0x10..0x14].copy_from_slice(&0x1111u32.to_le_bytes());
        b[0x14..0x18].copy_from_slice(&0xffu32.to_le_bytes());
        b[0x18..0x1c].copy_from_slice(&0x2222u32.to_le_bytes());
        b[0x1c..0x20].copy_from_slice(&0xffu32.to_le_bytes());
        b
    }

    fn check_equals_old(dctl: u32, sctl: u32) {
        let d = decode_depth_stencil(&preset(dctl, sctl)).unwrap();
        let back = dctl & (1 << 7) != 0;
        let ffunc = old_compare(dctl >> 8);
        let bfunc = if back { old_compare(dctl >> 20) } else { ffunc };
        assert_eq!(d.z_compare, old_compare(dctl >> 4));
        assert_eq!((d.front.compare, d.back.compare), (ffunc, bfunc));
        let bs = if back { sctl >> 12 } else { sctl };
        for (face, w) in [(d.front, sctl), (d.back, bs)] {
            assert_eq!([face.fail.op, face.pass.op, face.depth_fail.op],
                [old_stencil(w), old_stencil(w >> 4), old_stencil(w >> 8)]);
        }
        assert_eq!((d.stencil_enable, d.z_enable, d.z_write_bit, d.depth_bounds, d.back_face),
            (dctl & 1 != 0, dctl & 2 != 0, dctl & 4 != 0, dctl & 8 != 0, back));
        assert_eq!(d.refmask, [[0x1111, 0xff], [0x2222, 0xff]]);
    }

    #[test]
    fn decoder_equals_old_core_on_fixtures() {
        // S218 section 3: depth control 0x83 | 0x700 | 7 << 20 under the template top bits, ops all KEEP.
        for dctl in [0x0070_0783u32, 0x1070_0783, 0x0000_0036, 0x0000_0017, 0x0010_0000 | 0x80 | 0x300 | 0x1,
            0x0000_0001 | 0x4 | (3 << 4), 0x00f0_0000 | 0xf0 | 0x80, 0x0070_0700 | 0x8] {
            for sctl in [0u32, 0x0f00_0000, 0x0000_0123, 0x0014_3567, 0x0098_7653, 0x00ff_f000 & 0x0099_9000, 0x0000_9876] {
                // Selector 2 (ONES) and 10..15 refuse, so keep only fixtures that map.
                let nib = |w: u32| [w & 15, (w >> 4) & 15, (w >> 8) & 15];
                let back = dctl & 0x80 != 0;
                let used: Vec<u32> = nib(sctl).into_iter().chain(if back { nib(sctl >> 12) } else { [0; 3] }).collect();
                if used.iter().any(|&o| o == 2 || o >= 10) {
                    assert!(decode_depth_stencil(&preset(dctl, sctl)).is_err());
                } else {
                    check_equals_old(dctl, sctl);
                }
            }
        }
        let s218 = decode_depth_stencil(&preset(0x0070_0783, 0x0f00_0000)).unwrap();
        assert_eq!((s218.front.compare, s218.back.compare), (vk::CompareOp::ALWAYS, vk::CompareOp::ALWAYS));
        assert!([s218.front, s218.back].iter().all(|f| [f.fail.op, f.pass.op, f.depth_fail.op] == [vk::StencilOp::KEEP; 3]));
    }

    #[test]
    fn unmapped_selectors_refuse() {
        assert!(decode_depth_stencil(&preset(0x0000_0001, 0x2)).is_err());
        assert!(decode_depth_stencil(&preset(0x0000_0001, 0xf00)).is_err());
        // Back face ops only matter (and only refuse) when the back face bit is set.
        assert!(decode_depth_stencil(&preset(0x0000_0001, 0x2000)).is_ok());
        assert!(decode_depth_stencil(&preset(0x0000_0081, 0x2000)).is_err());
        assert!(tables::compare_op(8).is_err());
    }

    fn slot(bind: u32, rets: [u32; 3]) -> PassSlot {
        let mut s = PassSlot::default();
        s.serial = 7;
        s.bind_rva = bind;
        s.valid = 1 | 2 | 4 | 8;
        for k in 0..3 {
            s.raster[k] = Raster { mode: k as u32 + 1, cull: k as u32, bias0: 0, bias1: 0, ret_rva: rets[k], serial_lo: 7 };
        }
        s
    }

    #[test]
    fn raster_slots_follow_constructor_order() {
        for (bind, rets) in [(SPOT, SPOT_RETURNS), (CASCADE, CASCADE_RETURNS), (CASCADE_ALT, CASCADE_RETURNS)] {
            let s = slot(bind, rets);
            let out = raster_by_order(&s, bind, 0);
            for k in 0..3 { assert_eq!(out[k], Ok(packet::raster_value(s.raster[k]))); }
            // Out of order: records 0 and 1 swap places.
            let mut swapped = s;
            swapped.raster.swap(0, 1);
            let out = raster_by_order(&swapped, bind, 0);
            assert_eq!(out[0], Err(Gap::RasterMismatch));
            assert_eq!(out[1], Err(Gap::RasterMismatch));
            assert_eq!(out[2], Ok(packet::raster_value(s.raster[2])));
            // Missing: call 1 never happened.
            let mut missing = s;
            missing.valid &= !(2 << 1);
            assert_eq!(raster_by_order(&missing, bind, 0)[1], Err(Gap::PassStale));
            // Repeated: record 2 carries call 0's return.
            let mut repeated = s;
            repeated.raster[2].ret_rva = rets[0];
            let out = raster_by_order(&repeated, bind, 0);
            assert_eq!(out[0], Err(Gap::RasterAmbiguous));
            assert_eq!(out[2], Err(Gap::PassStale));
            // Stale serial.
            let mut stale = s;
            stale.raster[0].serial_lo = 6;
            assert_eq!(raster_by_order(&stale, bind, 0)[0], Err(Gap::PassStale));
        }
        // Spot returns on a cascade bind refuse.
        let s = slot(CASCADE, SPOT_RETURNS);
        assert!(raster_by_order(&s, CASCADE, 0).iter().all(|r| *r == Err(Gap::PassStale)));
        assert!(raster_by_order(&s, 0x1234, 0).iter().all(|r| *r == Err(Gap::PassSetup)));
    }

    #[test]
    fn line_mode_uses_the_fallback_value() {
        let s = slot(SPOT, SPOT_RETURNS);
        let line = packet::raster_value(Raster { mode: 0x20, ..Default::default() });
        assert_eq!(raster_by_order(&s, SPOT, 1), [Ok(line); 3]);
        // Even with no pass records at all.
        assert_eq!(raster_by_order(&PassSlot::default(), SPOT, 1), [Ok(line); 3]);
    }

    #[test]
    fn equal_outputs_with_different_cull_refuse() {
        // R8: the byte match stays the check. Two records with the same 16 bytes but different cull.
        let template = 0x1234_5678_9abc_def0u64;
        let mut s = slot(SPOT, SPOT_RETURNS);
        s.raster[0] = Raster { mode: 0, cull: 0, ret_rva: SPOT_RETURNS[0], serial_lo: 7, ..Default::default() };
        s.raster[1] = Raster { mode: 0, cull: 0, ret_rva: SPOT_RETURNS[1], serial_lo: 7, ..Default::default() };
        // Cull bit 3 is dropped by the output mask, so the 16 bytes stay equal.
        s.raster[1].cull = 0x8;
        let outputs = s.raster.map(|r| raster_output(r, template));
        assert_eq!(outputs[0], outputs[1], "fixture must produce equal 16 byte outputs");
        let out = packet::match_raster(s, outputs, template, 0, None);
        assert_eq!(out[0], Err(Gap::RasterAmbiguous));
        assert_eq!(out[1], Err(Gap::RasterAmbiguous));
    }
}
