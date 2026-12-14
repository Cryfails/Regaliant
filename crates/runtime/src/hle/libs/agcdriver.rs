//! libSceAgcDriver: submission, GPU events and resource registration.
//!
//! Submissions go to the command processor (`crate::gpu`): DCBs to the
//! graphics queue, ACBs to their compute queue. End-of-pipe interrupts
//! (RELEASE_MEM with an interrupt) trigger every event added with
//! `sceAgcDriverAddEqEvent` (filter EVFILT_GRAPHICS, ident = event id,
//! data = interrupt context id).
//!
//! Resource registration (owners/resources named by the title for GPU capture
//! tools) is recorded and used to name guest memory in GPU diagnostics.

use crate::gpu::native_observe as obs;
use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

const MAX_NAME: u32 = 127;

#[derive(Clone, Debug)]
pub struct Resource {
    pub owner: u32,
    pub addr: u64,
    pub size: u64,
    pub name: String,
    pub kind: u32,
}

static NEXT_HANDLE: AtomicU32 = AtomicU32::new(1);
static OWNERS: Mutex<BTreeMap<u32, String>> = Mutex::new(BTreeMap::new());
static RESOURCES: Mutex<BTreeMap<u32, Resource>> = Mutex::new(BTreeMap::new());

use crate::gpu::native_observe as publish_obs;
use crate::gpu::native_observe::code::publication;

// The caller holds the existing resource table guard.
fn resource_observation_sequence() -> u64 {
    static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    SEQUENCE.fetch_add(1, Ordering::Relaxed) + 1
}

fn observe_resource_registration(op: u64, handle: u32, sequence: u64, owner: u32, addr: u64, size: u64, kind: u32) {
    let id = publish_obs::emit(publish_obs::Tag::Lifetime, 0, [
        op, u64::from(handle), publish_obs::U, addr, size, u64::from(owner), publish_obs::U, sequence,
    ]);
    if id != 0 {
        publish_obs::words(id, publication::RESOURCE_KIND, &[u64::from(kind)]);
    }
}

use crate::hle::kernel::equeue::{self, EVFILT_GRAPHICS, Equeue};

static EQ_EVENTS: Mutex<Vec<(u64, i32, Arc<Equeue>)>> = Mutex::new(Vec::new());
const ERR_EINVAL: i32 = 0x8002_0016u32 as i32;
const ERR_EBADF: i32 = 0x8002_0009u32 as i32;

/// Called by the command processor for RELEASE_MEM interrupts.
pub fn raise_eop(ctx: u32) {
    // The graphics filter and its registration change under this same lock.
    for (_, id, queue) in EQ_EVENTS.lock().iter() {
        queue.trigger(*id as u64, EVFILT_GRAPHICS, Some(ctx as u64), None);
    }
}

pub(crate) fn forget_eq(handle: u64) {
    EQ_EVENTS.lock().retain(|(eq, _, _)| *eq != handle);
}

/// Name of the registered resource containing `addr`, if any (diagnostics).
pub fn resource_at(addr: u64) -> Option<Resource> {
    RESOURCES.lock().values().find(|r| addr >= r.addr && addr < r.addr + r.size.max(1)).cloned()
}

/// Every registered resource: (handle, owner, owner name, address, size, kind, name), by handle. The table is kept whether or
/// not the registration history is observed (`sceAgcDriverRegisterResource`). The kind is the game's own number, raw.
pub fn resources_snapshot() -> Vec<(u32, u32, String, u64, u64, u32, String)> {
    let owners = OWNERS.lock().clone();
    RESOURCES.lock().iter().map(|(h, r)| (*h, r.owner, owners.get(&r.owner).cloned().unwrap_or_default(), r.addr, r.size, r.kind, r.name.clone())).collect()
}

fn submit_one(queue: u32, api: u64, packet: u64, addr: u64, size: u32) {
    // Native frame (`DS_NATIVE_FRAME=1`): no old-core preparation (observer records, native_pass seals, order attempts).
    if crate::gpu::native_frame::selected() {
        crate::gpu::submit(queue, vec![(addr, size)], None, None, None, crate::gpu::native_pass::clip::stamp::GameCall::Packet { packet });
        return;
    }
    let entry;
    let observed = if obs::enabled(obs::group::LOWER) {
        entry = [obs::lower::SubmitEntry { base: addr, dw: size, accepted: 0 }];
        Some(obs::lower::SubmitInfo { api, entries: &entry })
    } else {
        None
    };
    use crate::gpu::native_pass::{self as np, cost::{Group, TickPair}};
    let native = np::sealing_active(queue, 1).then(|| {
        let _cost = TickPair::start(Group::SubmitReceipt);
        vec![np::SubmitEntry { address: addr, words: size, original: 0, accepted: Some(0) }]
    });
    let order = np::order::take_attempt(queue, packet, addr, size);
    crate::gpu::submit(queue, vec![(addr, size)], observed, native, order, np::clip::stamp::GameCall::Packet { packet });
}

/// `submit_many` in a native frame: the entries the title named, nothing prepared for the old core.
unsafe fn submit_many_native(queue: u32, addrs: *const u64, sizes: *const u32, count: u32) -> i32 {
    if count == 0 {
        return 0;
    }
    if addrs.is_null() || sizes.is_null() {
        return ERR_EINVAL;
    }
    let accepted: Vec<(u64, u32)> = (0..count as usize).map(|i| unsafe { (*addrs.add(i), *sizes.add(i)) }).filter(|(a, s)| *a != 0 && *s != 0).collect();
    let call = crate::gpu::native_pass::clip::stamp::GameCall::Array { addrs: addrs as u64, sizes: sizes as u64, count };
    crate::gpu::submit(queue, accepted, None, None, None, call);
    0
}

unsafe fn submit_many(queue: u32, api: u64, addrs: *const u64, sizes: *const u32, count: u32) -> i32 {
    // Native frame (`DS_NATIVE_FRAME=1`): no old-core preparation (observer records, native_pass seals, stamp failure notes).
    if crate::gpu::native_frame::selected() {
        return unsafe { submit_many_native(queue, addrs, sizes, count) };
    }
    if count == 0 {
        obs::lower::empty_submit(queue, api, obs::code::disposition::NO_OP);
        return 0;
    }
    if addrs.is_null() || sizes.is_null() {
        obs::lower::empty_submit(queue, api, obs::code::disposition::REJECTED);
        if queue == crate::gpu::GFX { crate::gpu::native_pass::clip::stamp::submit_failed(); }
        return ERR_EINVAL;
    }
    let entries = (0..count as usize).map(|i| unsafe { (*addrs.add(i), *sizes.add(i)) });
    use crate::gpu::native_pass::{self as np, cost::{Group, TickPair}};
    let call = np::clip::stamp::GameCall::Array { addrs: addrs as u64, sizes: sizes as u64, count };
    let observe = obs::enabled(obs::group::LOWER);
    let mut native = np::sealing_active(queue, count).then(Vec::new);
    if observe || native.is_some() {
        let mut observed = obs::lower::SubmitEntries::new();
        let mut accepted = Vec::new();
        for (original, (base, dw)) in entries.enumerate() {
            let ordinal = if base != 0 && dw != 0 {
                let ordinal = accepted.len() as u64;
                accepted.push((base, dw));
                ordinal
            } else {
                obs::U
            };
            if observe {
                observed.push(obs::lower::SubmitEntry { base, dw, accepted: ordinal });
            }
            if let Some(native) = &mut native {
                let _cost = TickPair::start(Group::SubmitReceipt);
                native.push(np::SubmitEntry {
                    address: base, words: dw, original: original as u32, accepted: u32::try_from(ordinal).ok(),
                });
            }
        }
        crate::gpu::submit(queue, accepted, observe.then(|| obs::lower::SubmitInfo { api, entries: observed.entries() }), native, None, call);
    } else {
        let accepted = entries.filter(|(a, s)| *a != 0 && *s != 0).collect();
        crate::gpu::submit(queue, accepted, None, None, None, call);
    }
    0
}

sysv! {
    fn sceAgcDriverGetResourceRegistrationMaxNameLength() -> u32 { MAX_NAME }
    fn sceAgcDriverQueryResourceRegistrationUserMemoryRequirements(size: *mut u64) -> i32 {
        // Bookkeeping lives on the host side; no title memory is needed.
        if !size.is_null() { *size = 0; }
        0
    }
    fn sceAgcDriverInitResourceRegistration(mem: u64, size: u64) -> i32 { 0 }
    fn sceAgcDriverGetDefaultOwner() -> u32 { 0 }
    fn sceAgcDriverRegisterOwner(out: *mut u32, name: *const u8) -> i32 {
        let h = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
        OWNERS.lock().insert(h, cstr(name).to_string());
        if publish_obs::history(publish_obs::group::RESOURCES) {
            publish_obs::emit(publish_obs::Tag::Lifetime, 0, [
                publication::OWNER_REGISTERED, u64::from(h), publish_obs::U, publish_obs::U, publish_obs::U, publish_obs::U, publish_obs::U, publish_obs::U,
            ]);
        }
        crate::debug!("agc: owner {h} '{}'", cstr(name));
        if !out.is_null() { *out = h; }
        0
    }
    fn sceAgcDriverRegisterResource(out: *mut u32, owner: u32, addr: u64, size: u64, name: *const u8, kind: u32, user: u64) -> i32 {
        let h = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
        let r = Resource { owner, addr, size, name: cstr(name).to_string(), kind };
        crate::debug!("agc: resource {h} '{}' type {kind:#x} {addr:#x}+{size:#x} owner {owner}", r.name);
        let observe = publish_obs::history(publish_obs::group::RESOURCES);
        let mut resources = RESOURCES.lock();
        resources.insert(h, r);
        let sequence = observe.then(resource_observation_sequence);
        drop(resources);
        if let Some(sequence) = sequence {
            observe_resource_registration(publication::RESOURCE_REGISTERED, h, sequence, owner, addr, size, kind);
        }
        if !out.is_null() { *out = h; }
        0
    }
    fn sceAgcDriverUnregisterResource(h: u32) -> i32 {
        if publish_obs::history(publish_obs::group::RESOURCES) {
            let mut resources = RESOURCES.lock();
            let removed = resources.remove(&h);
            let sequence = resource_observation_sequence();
            drop(resources);
            if let Some(r) = removed {
                observe_resource_registration(publication::RESOURCE_UNREGISTERED, h, sequence, r.owner, r.addr, r.size, r.kind);
            } else {
                publish_obs::emit(publish_obs::Tag::Lifetime, 0, [
                    publication::RESOURCE_UNREGISTER_MISS, u64::from(h), publish_obs::U, publish_obs::U, publish_obs::U, publish_obs::U, publish_obs::U, sequence,
                ]);
            }
        } else {
            RESOURCES.lock().remove(&h);
        }
        0
    }
    fn sceAgcDriverUnregisterOwnerAndResources(owner: u32) -> i32 {
        OWNERS.lock().remove(&owner);
        let observe = publish_obs::history(publish_obs::group::RESOURCES);
        let mut resources = RESOURCES.lock();
        resources.retain(|_, r| r.owner != owner);
        let sequence = observe.then(resource_observation_sequence);
        drop(resources);
        if let Some(sequence) = sequence {
            publish_obs::emit(publish_obs::Tag::Lifetime, 0, [
                publication::OWNER_UNREGISTERED, u64::from(owner), publish_obs::U, publish_obs::U, publish_obs::U, u64::from(owner), publish_obs::U, sequence,
            ]);
        }
        0
    }
    fn sceAgcDriverGetResourceName(h: u32, buf: *mut u8, size: u32) -> i32 {
        match RESOURCES.lock().get(&h) {
            Some(r) => { crate::hle::write_cstr(buf, size as usize, &r.name); 0 }
            None => 0x8A6C_0035u32 as i32,
        }
    }
    fn sceAgcDriverGetResourceType(h: u32, kind: *mut u32) -> i32 {
        match RESOURCES.lock().get(&h) {
            Some(r) => { if !kind.is_null() { *kind = r.kind; } 0 }
            None => 0x8A6C_0035u32 as i32,
        }
    }
    /// No GPU capture tool is attached.
    fn sceAgcDriverIsCaptureInProgress() -> i32 { 0 }

    // ---- submission. Packet = {u32* addr, u32 size in dwords, u8 flags}.
    fn sceAgcDriverSubmitDcb(packet: *const u64) -> i32 {
        if packet.is_null() {
            // (A native frame notes no refusal to the old core's observation or clip stamp; the title still gets the error.)
            if crate::hle::libs::agc::old_core_active() {
                obs::lower::empty_submit(crate::gpu::GFX, obs::code::submit::DCB, obs::code::disposition::REJECTED);
                crate::gpu::native_pass::clip::stamp::submit_failed();
            }
            return ERR_EINVAL;
        }
        let addr = *packet;
        let size = *(packet as *const u32).add(2);
        submit_one(crate::gpu::GFX, obs::code::submit::DCB, packet as u64, addr, size);
        0
    }
    fn sceAgcDriverSubmitMultiDcbs(addrs: *const u64, sizes: *const u32, count: u32) -> i32 {
        submit_many(crate::gpu::GFX, obs::code::submit::MULTI_DCB, addrs, sizes, count)
    }
    fn sceAgcDriverSubmitAcb(queue: u32, packet: *const u64) -> i32 {
        if packet.is_null() {
            if crate::hle::libs::agc::old_core_active() {
                obs::lower::empty_submit(queue, obs::code::submit::ACB, obs::code::disposition::REJECTED);
            }
            return ERR_EINVAL;
        }
        let addr = *packet;
        let size = *(packet as *const u32).add(2);
        submit_one(queue, obs::code::submit::ACB, packet as u64, addr, size);
        0
    }
    fn sceAgcDriverSubmitMultiAcbs(queue: u32, addrs: *const u64, sizes: *const u32, count: u32) -> i32 {
        submit_many(queue, obs::code::submit::MULTI_ACB, addrs, sizes, count)
    }

    // ---- GPU events
    fn sceAgcDriverAddEqEvent(eq: u64, id: i32, udata: u64) -> i32 {
        let mut g = EQ_EVENTS.lock();
        let Some(q) = equeue::from_handle(eq) else { return ERR_EBADF };
        if !q.add(id as u64, EVFILT_GRAPHICS, equeue::EV_CLEAR, udata) { return ERR_EBADF; }
        g.retain(|(e, i, _)| !(*e == eq && *i == id));
        g.push((eq, id, Arc::clone(&q)));
        drop(g);
        crate::info!("sceAgcDriverAddEqEvent(equeue '{}', id {id:#x})", q.name);
        0
    }
    fn sceAgcDriverDeleteEqEvent(eq: u64, id: i32) -> i32 {
        let mut g = EQ_EVENTS.lock();
        let Some(q) = equeue::from_handle(eq) else { return ERR_EBADF };
        q.remove(id as u64, EVFILT_GRAPHICS);
        g.retain(|(e, i, _)| !(*e == eq && *i == id));
        0
    }
    /// Kevent {u64 ident, i16 filter, u16 flags, u32 fflags, u64 data, u64 udata}.
    fn sceAgcDriverGetEqEventType(ev: *const u8) -> i32 {
        if ev.is_null() { return 0; }
        let filter = *(ev.add(8) as *const i16);
        if filter == crate::hle::kernel::equeue::EVFILT_GRAPHICS { *(ev as *const u64) as i32 } else { *(ev.add(16) as *const u64) as i32 }
    }
    fn sceAgcDriverGetEqContextId(ev: *const u8) -> u32 {
        if ev.is_null() { return 0; }
        let filter = *(ev.add(8) as *const i16);
        if filter == crate::hle::kernel::equeue::EVFILT_GRAPHICS { *(ev.add(16) as *const u64) as u32 } else { *(ev as *const u64) as u32 }
    }

    // ---- workload streams (GPU profiling of the title's workloads): accepted.
    fn sceAgcDriverRegisterWorkloadStream(id: u32, stream: u64) -> i32 { 0 }
    fn sceAgcDriverUnregisterWorkloadStream(id: u32) -> i32 { 0 }
}

#[cfg(test)]
mod native_wall_tests;

pub fn register(r: &mut Registry) {
    reg!(r, "libSceAgcDriver", [
        sceAgcDriverGetResourceRegistrationMaxNameLength, sceAgcDriverQueryResourceRegistrationUserMemoryRequirements,
        sceAgcDriverInitResourceRegistration, sceAgcDriverGetDefaultOwner, sceAgcDriverRegisterOwner,
        sceAgcDriverRegisterResource, sceAgcDriverUnregisterResource, sceAgcDriverUnregisterOwnerAndResources,
        sceAgcDriverGetResourceName, sceAgcDriverGetResourceType, sceAgcDriverIsCaptureInProgress,
        sceAgcDriverSubmitDcb, sceAgcDriverSubmitMultiDcbs, sceAgcDriverSubmitAcb, sceAgcDriverSubmitMultiAcbs,
        sceAgcDriverAddEqEvent, sceAgcDriverDeleteEqEvent, sceAgcDriverGetEqEventType, sceAgcDriverGetEqContextId,
        sceAgcDriverRegisterWorkloadStream, sceAgcDriverUnregisterWorkloadStream,
    ]);
}
