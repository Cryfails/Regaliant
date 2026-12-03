//! First-sight lookup for the packet consumer.

use super::super::readers::{PacketHeader, packet_header};
use super::bindings::StageResourceFacts;
use super::store::PreparedObjects;
use super::store_id::{MrtClasses, RegisteredStage, StoreId, Unformed, alpha_to_mask_reset, native_early_ok};

#[derive(Clone, Copy)]
pub(crate) struct StageStamp {
    header_hash: u64,
    registered: RegisteredStage,
}

pub(crate) fn read_registered_stage(h: u64, code: u64) -> Result<RegisteredStage, Unformed> {
    let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    RegisteredStage::read(h, code, |addr, dst| crate::mem::copy_checked_diagnostic(addr, dst, generation))
}

/// Capture the same post-relocation fingerprint the packet checks.
pub(crate) fn check_stamp(h: u64, entry: u64, kind: u8, registered: RegisteredStage) -> Option<StageStamp> {
    let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let read = |addr, dst: &mut [u8]| crate::mem::copy_checked_diagnostic(addr, dst, generation);
    let header = packet_header(h, kind, &read, &read).ok()?;
    (header.complete && header.entry == entry).then_some(StageStamp { header_hash: header.hash, registered })
}

fn checked_stage(header: PacketHeader, stamp: Option<StageStamp>, failure: Unformed) -> Result<RegisteredStage, Unformed> {
    let stamp = stamp.ok_or(failure)?;
    if header.complete && header.hash == stamp.header_hash { Ok(stamp.registered) } else { Err(failure) }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) enum Resolved {
    Handle(u16),
    Miss,
    RegistryBusy,
    Unformed(Unformed),
}

/// First-member inputs. Depth and stencil writes come from the game preset.
pub(in crate::gpu::native_pass) struct EarlyOkDraw {
    pub z_write: bool,
    pub s_write: bool,
    /// Old-core context 0x203, used only to refuse a mismatch.
    pub shader_control_witness: u32,
}

fn checked_early_ok(ps: RegisteredStage, draw: EarlyOkDraw) -> Result<bool, Unformed> {
    let dsc = ps.ps_shader_control.ok_or(Unformed::PixelHeader)?;
    if draw.shader_control_witness != dsc {
        return Err(Unformed::ShaderControlWitnessDiffers);
    }
    native_early_ok(dsc, alpha_to_mask_reset()?, draw.z_write, draw.s_write, crate::gpu::tune::early_auto())
}

/// Resolve once at first sight after the existing alpha-to-coverage setter gate.
/// The caller keeps the result in its walk slot.
pub(in crate::gpu::native_pass) fn resolve(
    vs: PacketHeader, ps: Option<PacketHeader>, colour_count: Option<u8>, mrt: Option<MrtClasses>,
    early_ok_draw: Option<EarlyOkDraw>,
) -> Resolved {
    if ps.is_some() && early_ok_draw.is_none() {
        return Resolved::Unformed(Unformed::EarlyOk);
    }
    let Some([vertex, pixel]) = crate::hle::libs::agc::shader_store_registrations_try(
        [Some(vs.entry), ps.map(|header| header.entry)],
    ) else { return Resolved::RegistryBusy; };
    let id = (|| {
        let vs = checked_stage(vs, vertex, Unformed::VertexHeader)?;
        let ps = ps.map(|header| checked_stage(header, pixel, Unformed::PixelHeader)).transpose()?;
        let early_ok = match ps.zip(early_ok_draw) {
            Some((ps, draw)) => checked_early_ok(ps, draw),
            None => Err(Unformed::EarlyOk),
        };
        StoreId::new(vs, ps, colour_count, mrt, early_ok)
    })();
    let id = match id {
        Ok(id) => id,
        Err(reason) => return Resolved::Unformed(reason),
    };
    let Some(device) = crate::gpu::vk::try_ctx().and_then(|ctx| ctx.direct.as_ref()) else {
        return Resolved::Miss;
    };
    super::counts::note_store_lookup();
    match device.prepared_objects_by_store_id(&id) {
        Ok((handle, _)) => Resolved::Handle(handle),
        Err(_) => Resolved::Miss,
    }
}

pub(in crate::gpu::native_pass) fn objects(handle: u16) -> Option<PreparedObjects> {
    crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.lookup_handle(handle)
}

/// Saved resource facts for the stage plan, indexed by the translator's plan order.
pub(in crate::gpu::native_pass) fn resource_facts(
    handle: u16,
) -> Option<(StageResourceFacts<'static>, Option<StageResourceFacts<'static>>)> {
    crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.resource_facts(handle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::store_id::{HeaderInputs, VertexInputs};

    fn header() -> PacketHeader {
        PacketHeader {
            entry: 0x100, root_user: 0, pair_count: 0, pairs_matched: 0, hash: 0x99, complete: true,
            instance: Some(0), wave: Some(32), inputs: None, colors: None, early: None,
        }
    }

    #[test]
    fn packet_hash_only_checks_the_registered_stage() {
        let header = header();
        let registered = RegisteredStage {
            content: std::num::NonZeroU64::new(0x42).unwrap(),
            ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
        };
        let stamp = Some(StageStamp { header_hash: header.hash, registered });
        assert_eq!(checked_stage(header, stamp, Unformed::VertexHeader), Ok(registered));
        let edited = PacketHeader { hash: 0x11, ..header };
        assert_eq!(checked_stage(edited, stamp, Unformed::VertexHeader), Err(Unformed::VertexHeader));
        let partial = PacketHeader { complete: false, ..header };
        assert_eq!(checked_stage(partial, stamp, Unformed::VertexHeader), Err(Unformed::VertexHeader));
    }

    #[test]
    fn shader_control_witness_can_only_refuse() {
        use super::super::store_id::{HeaderInputs, PixelInputs};
        let ps = RegisteredStage {
            content: std::num::NonZeroU64::new(1).unwrap(),
            ps_shader_control: Some(0x50),
            inputs: HeaderInputs::Pixel(PixelInputs {
                wave64: false, input_addr: 0, export_formats: 0, early_tests: false,
                depth_export_format: 0, export_control: 0,
            }),
        };
        let mismatch = EarlyOkDraw { z_write: true, s_write: false, shader_control_witness: 0x10 };
        assert_eq!(checked_early_ok(ps, mismatch), Err(Unformed::ShaderControlWitnessDiffers));
        let match_with_kill = EarlyOkDraw { z_write: true, s_write: false, shader_control_witness: 0x50 };
        assert_eq!(checked_early_ok(ps, match_with_kill), Ok(false));
        let match_no_writes = EarlyOkDraw { z_write: false, s_write: false, shader_control_witness: 0x50 };
        assert_eq!(checked_early_ok(ps, match_no_writes), Ok(crate::gpu::tune::early_auto()));
    }

    #[test]
    fn pixel_header_early_tests_cannot_supply_early_ok() {
        let ps = PacketHeader { early: Some(true), ..header() };
        assert_eq!(resolve(header(), Some(ps), Some(0), None, None), Resolved::Unformed(Unformed::EarlyOk));
    }
}
