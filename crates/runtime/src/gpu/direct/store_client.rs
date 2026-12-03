//! First-sight lookup for the packet consumer.

use super::super::readers::{PacketHeader, packet_header};
use super::store::PreparedObjects;
use super::store_id::{MrtClasses, RegisteredStage, StoreId, Unformed};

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
    Unformed(Unformed),
}

/// Resolve once at first sight. The caller keeps the result in its walk slot.
pub(in crate::gpu::native_pass) fn resolve(
    vs: PacketHeader, ps: Option<PacketHeader>, colour_count: Option<u8>, mrt: Option<MrtClasses>, early_ok: Option<bool>,
) -> Resolved {
    if ps.is_some() && early_ok.is_none() {
        return Resolved::Unformed(Unformed::EarlyOk);
    }
    let [vertex, pixel] = crate::hle::libs::agc::shader_store_registrations([Some(vs.entry), ps.map(|header| header.entry)]);
    let id = (|| {
        let vs = checked_stage(vs, vertex, Unformed::VertexHeader)?;
        let ps = ps.map(|header| checked_stage(header, pixel, Unformed::PixelHeader)).transpose()?;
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
