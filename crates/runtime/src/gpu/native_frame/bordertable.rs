//! The border colour table read for an S# of border colour type 3 (piece covdesc2s3).
//!
//! RDNA2 ISA Table 46: S# word 3 bits 11:0 "border color ptr", bits 31:30 "border color type: Opaque-black, transparent-black, white, use border color ptr";
//! PAL `SQ_TEX_BORDER_COLOR_REGISTER` is type 3. The table is the guest memory at the address the base registers hold: TA_BC_BASE_ADDR and
//! TA_BC_BASE_ADDR_HI (context registers 0x28080 and 0x28084, graphics) or TA_CS_BC_BASE_ADDR and its HI (user config registers 0x30E00 and 0x30E04,
//! compute) (Mesa `gfx103.json`; Linux `gc_10_3_0_offset.h`). The address arithmetic and the entry layout are `rres_sampler::border_entry_address` (PAL
//! `gfx9BorderColorPalette.cpp`, `borderColorPalette.cpp`).
//!
//! Rule: a type 3 S# that clamps to its border (`uses_border_axis`) has its entry read once per stage preparation from the arena through the
//! guest reader (the same ordered read the descriptor words use, logged so that a command that may have written the table is caught at the draw
//! like any descriptor word), and the colour reaches the sampler as a custom border colour. The registers are read only for such an S#, and only with
//! their write proof (`Regs::proven`): an unwritten base is the named `border_table_base`, never read as zero. Every other S# costs nothing here.
//!
//! Cost per stage preparation (a draw): one scan of the stage's resources for a type 3 S# (a field compare each); per such S#: two register
//! proofs and four ordered word reads. Nothing on the GPU.

use super::guest::GuestReader;
use super::issue::seam::Arena;
use super::regs::{Regs, Space};
use crate::gpu::desc::Resolved;
use crate::gpu::native_pass::rres_sampler;
use ash::vk;
/// The shared native sampler decode's table type and proof, named here so the compute lane names no `native_pass` module
/// (`cs_no_old_core_function_runs_in_the_lane`). `rres_sampler` is shared native code (a pure S# decode; `source_wall.rs` lists it as a shared helper).
pub(super) use crate::gpu::native_pass::rres_sampler::{BorderTable, border_table_proof};

/// Opaque black and custom colours on a device without defined border
/// swizzling need a view with identity components. The prepared shader
/// then applies the requested mapping to the sampled result (or uses the
/// mapped component in a gather). The sampler keeps the original border.
#[allow(dead_code)] // S consumes the returned mapping in the prepared variant.
pub(crate) fn shader_border_mapping(
    state: rres_sampler::SamplerSpec, mapping: [vk::ComponentSwizzle; 4], border_swizzle: bool,
) -> Option<[vk::ComponentSwizzle; 4]> {
    use vk::ComponentSwizzle as C;
    if border_swizzle
        || !state.addr.contains(&rres_sampler::Addr::ClampBorder)
        || !matches!(state.border, rres_sampler::Border::OpaqueBlack | rres_sampler::Border::Table)
    {
        return None;
    }
    let identity = [C::R, C::G, C::B, C::A];
    mapping.iter().zip(identity).any(|(&mapped, channel)| mapped != C::IDENTITY && mapped != channel)
        .then_some(mapping)
}

/// Enabled border swizzle mode of the selected Vulkan device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BorderSwizzle {
    Unsupported,
    Sampler,
    Image,
}

/// Map the original border against the selected view. When the hardware cannot
/// apply the swizzle, the key describes an identity view's sampler and the
/// prepared shader must apply the returned mapping after sampling.
pub(super) fn selected_border(
    state: rres_sampler::SamplerSpec,
    format: vk::Format,
    mapping: [vk::ComponentSwizzle; 4],
    swizzle: BorderSwizzle,
) -> Result<(Option<(u16, bool)>, Option<[vk::ComponentSwizzle; 4]>), &'static str> {
    use vk::ComponentSwizzle as C;
    if !state.addr.contains(&rres_sampler::Addr::ClampBorder) {
        return Ok((None, None));
    }
    use super::images::format_table;
    let integer = format_table::is_integer_color(format);
    let shader = shader_border_mapping(state, mapping, swizzle != BorderSwizzle::Unsupported);
    let dst_sel = if swizzle == BorderSwizzle::Sampler
        && matches!(state.border, rres_sampler::Border::OpaqueBlack | rres_sampler::Border::Table)
    {
        mapping.iter().enumerate().try_fold(0, |bits, (i, &swizzle)| {
            let component = match swizzle {
                C::IDENTITY => 4 + i as u16,
                C::ZERO => 0,
                C::ONE => 1,
                C::R => 4,
                C::G => 5,
                C::B => 6,
                C::A => 7,
                _ => return Err(super::images::name::TEXTURE_DST_SEL),
            };
            Ok(bits | (component << (i * 3)))
        })?
    } else {
        0xfac
    };
    let native = match (dst_sel != 0xfac, integer) {
        (false, false) => None,
        (false, true) => Some((dst_sel | super::images::BORDER_INT, false)),
        (true, _) => Some((
            dst_sel | if integer { super::images::BORDER_INT } else { 0 },
            format_table::color(format).is_some_and(|c| c.kind == rdna::format::Num::Srgb),
        )),
    };
    Ok((native, shader))
}

/// Which base registers an entry is read through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Table {
    /// A draw: TA_BC_BASE_ADDR (context 0x28080) and TA_BC_BASE_ADDR_HI (0x28084).
    Graphics,
    /// A dispatch: TA_CS_BC_BASE_ADDR (user config 0x30E00) and TA_CS_BC_BASE_ADDR_HI (0x30E04).
    Compute,
}

/// The two base registers as the game wrote them, or `BorderTable::NoBase` when either has no write proof.
pub(super) fn base_registers(regs: &Regs, table: Table) -> Result<(u32, u32), BorderTable> {
    let (space, lo) = match table {
        Table::Graphics => (Space::Ctx, 0x20usize),
        Table::Compute => (Space::Uc, 0x380usize),
    };
    let file = match table {
        Table::Graphics => &regs.ctx,
        Table::Compute => &regs.uc,
    };
    if !regs.proven(space, lo as u32) || !regs.proven(space, lo as u32 + 1) {
        return Err(BorderTable::NoBase);
    }
    match (file.get(lo), file.get(lo + 1)) {
        (Some(&a), Some(&b)) => Ok((a, b)),
        _ => Err(BorderTable::NoBase),
    }
}

/// The four words of the entry the S# `s` points at, read through `guest`; `Unread` when a word is not in the memory the reader holds, a command of
/// the frame wrote it, or the address does not fit. Pure of the registers: `base` is what `base_registers` gave.
pub(super) fn read_entry<const OBSERVE: bool, W: super::issue::allwhy::what_if::wifrange::Watch>(
    guest: &GuestReader<'_, OBSERVE, W>, base: (u32, u32), s: [u32; 4],
) -> Result<[u32; 4], BorderTable> {
    let at = rres_sampler::border_entry_address(base.0, base.1, s);
    let mut out = [0u32; 4];
    for (k, word) in out.iter_mut().enumerate() {
        *word = guest.word(at + 4 * k as u64).map_err(|_| BorderTable::Unread)?;
    }
    Ok(out)
}

/// The entries of the type 3 S# of a stage that clamp to their border: (sampler resource, the entry or why not), and the ranges read (to join the stage's
/// reads). `arena` is the stage's memory; `sub` its submission numbering. Distinct S# words read once.
pub(super) fn read_tables(
    regs: &Regs, arena: &dyn Arena, sub: Option<u32>, resources: &[Resolved], table: Table,
) -> (Vec<(usize, Result<[u32; 4], BorderTable>)>, Vec<(u64, u64)>) {
    let wanted = |r: &Resolved| matches!(r, Resolved::Sampler(s) if s[3] >> 30 == 3 && rres_sampler::uses_border_axis(*s));
    if !resources.iter().any(wanted) {
        return (Vec::new(), Vec::new());
    }
    let log = std::cell::RefCell::new(Vec::new());
    let stale = Default::default();
    let guest = GuestReader::<false, ()> { arena, stale: &stale, unrun: None, blanket: false, log: Some(&log), sub, lax: None, watch: () };
    let base = base_registers(regs, table);
    let mut out = Vec::new();
    let mut seen: Vec<([u32; 4], Result<[u32; 4], BorderTable>)> = Vec::new();
    for (i, r) in resources.iter().enumerate() {
        let Resolved::Sampler(s) = r else { continue };
        if !wanted(r) {
            continue;
        }
        let entry = match seen.iter().find(|(w, _)| w == s) {
            Some((_, e)) => *e,
            None => {
                let e = base.and_then(|b| read_entry(&guest, b, *s));
                seen.push((*s, e));
                e
            }
        };
        out.push((i, entry));
    }
    (out, log.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::issue::seam::Arena;

    fn proven(table: Table, lo: u32, hi: u32) -> Regs {
        let mut regs = Regs::unwritten();
        let (space, at) = match table {
            Table::Graphics => (Space::Ctx, 0x20u32),
            Table::Compute => (Space::Uc, 0x380u32),
        };
        regs.set(space, at, lo);
        regs.set(space, at + 1, hi);
        regs
    }

    /// A guest memory of one run of bytes.
    struct Bytes(u64, Vec<u8>);

    impl Arena for Bytes {
        fn locate(&self, _: super::super::compute::GuestRange) -> Result<super::super::issue::seam::BufRef, &'static str> { Err("none") }
        fn read(&self, r: super::super::compute::GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            let at = r.base.checked_sub(self.0).ok_or("outside")? as usize;
            out.copy_from_slice(self.1.get(at..at + out.len()).ok_or("outside")?);
            Ok(())
        }
        fn save_hole(&self, _: super::super::compute::GuestRange) -> Option<&str> { None }
    }

    /// The entry is read from the table the registers name, once per distinct S# that is type 3 and clamps to its border; an S# of any other type, or one
    /// with no such axis, is not looked at; an unwritten base and an entry outside the memory are named, never read as zero.
    #[test]
    fn the_entry_of_a_type_3_sampler_is_read_from_the_table_the_registers_name() {
        // A table at 0x2000 (base register 0x20, 256 byte units) with entry 3 holding four words.
        let mut memory = vec![0u8; 0x100];
        for (k, w) in [0x3f80_0000u32, 0x3f00_0000, 7, 0xdead_beef].iter().enumerate() {
            memory[3 * 16 + 4 * k..][..4].copy_from_slice(&w.to_le_bytes());
        }
        let arena = Bytes(0x2000, memory);
        let clamp = |ptr: u32| [6 | (6 << 3), 0, 0, (3 << 30) | ptr];
        let resources = vec![Resolved::Sampler(clamp(3)), Resolved::Sampler([6, 0, 0, 1 << 30]), Resolved::Sampler([0, 0, 0, (3 << 30) | 3]), Resolved::Sampler(clamp(3)), Resolved::Sampler(clamp(0x80))];
        let regs = proven(Table::Graphics, 0x20, 0);
        let (tables, reads) = read_tables(&regs, &arena, None, &resources, Table::Graphics);
        let entry = Ok([0x3f80_0000, 0x3f00_0000, 7, 0xdead_beef]);
        assert_eq!(tables[..2], [(0, entry), (3, entry)], "type 1 and the wrap-only type 3 are not looked at");
        assert_eq!(tables[2], (4, Err(BorderTable::Unread)), "an entry past the memory");
        assert_eq!(tables.len(), 3);
        assert!(!reads.is_empty());
        // The compute registers hold nothing here: the base is not proven for a dispatch.
        let (compute, _) = read_tables(&regs, &arena, None, &resources, Table::Compute);
        assert!(compute.iter().all(|(_, e)| *e == Err(BorderTable::NoBase)));
        // Must change nothing: no type 3 S# reads nothing at all.
        let (none, reads) = read_tables(&regs, &arena, None, &resources[1..3], Table::Graphics);
        assert!(none.is_empty() && reads.is_empty());
    }

    /// The base registers of a draw and of a dispatch are different registers, each read only with its write proof (PAL writes TA_BC_BASE_ADDR for
    /// graphics and TA_CS_BC_BASE_ADDR for compute); a base never written is `NoBase`, not zero.
    #[test]
    fn the_base_registers_are_the_graphics_or_the_compute_pair_and_need_their_proof() {
        let g = proven(Table::Graphics, 0x1234, 0x5);
        assert_eq!(base_registers(&g, Table::Graphics), Ok((0x1234, 0x5)));
        assert_eq!(base_registers(&g, Table::Compute), Err(BorderTable::NoBase));
        let c = proven(Table::Compute, 0x77, 0x1);
        assert_eq!(base_registers(&c, Table::Compute), Ok((0x77, 0x1)));
        assert_eq!(base_registers(&c, Table::Graphics), Err(BorderTable::NoBase));
        let mut half = Regs::unwritten();
        half.set(Space::Ctx, 0x20, 1);
        assert_eq!(base_registers(&half, Table::Graphics), Err(BorderTable::NoBase), "the HI register was never written");
        assert_eq!(base_registers(&Regs::unwritten(), Table::Graphics), Err(BorderTable::NoBase));
    }
}
