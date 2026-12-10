//! VK_KHR_pipeline_binary (the driver's pipeline binaries in the port's own
//! pipeline store, `gpu::pcache`): the structures and commands, which ash
//! 0.38 (Vulkan 1.3.281) predates. Declarations from the Vulkan reference
//! pages (docs.vulkan.org, PROVENANCE.md); the structure type numbers are
//! checked against the driver when the device is made (`supported`: its
//! properties and features read back as vulkaninfo reports them).
//!
//! Persisted pipeline binaries require the global Vulkan pipeline key plus
//! the logical device's enabled extensions and features (`Fns::global`).
//!
//! The pipeline's own key is the spec's per-pipeline check (vkGetPipelineKeyKHR with a
//! create info, `Fns::pipeline_key`). Vulkan spec, vkGetPipelineKeyKHR: "the key works as a way
//! to compare two pipeline creation infos ... Matching keys mean the pipelines will produce
//! identical binary contents"; a pipeline key differs from a pipeline binary key, and pipeline
//! keys "can be computed beforehand". The store keeps a pipeline's key beside its binaries
//! (`gpu::pcache`) and uses the binaries only when the current create info's key is the stored
//! one; a different key means that one pipeline compiles and its binaries are captured again.

use crate::gpu::native_frame::hostlife::lost_code;
use ash::vk;
use std::ffi::{CStr, c_void};

pub const NAME: &CStr = c"VK_KHR_pipeline_binary";
pub const ST_FEATURES: i32 = 1000483000;
pub const ST_CREATE_INFO: i32 = 1000483001;
pub const ST_BINARY_INFO: i32 = 1000483002;
pub const ST_KEY: i32 = 1000483003;
pub const ST_PROPERTIES: i32 = 1000483004;
pub const ST_RELEASE_INFO: i32 = 1000483005;
pub const ST_DATA_INFO: i32 = 1000483006;
pub const ST_PIPELINE_CREATE_INFO: i32 = 1000483007;
pub const ST_CACHE_CONTROL: i32 = 1000483008;
pub const ST_HANDLES_INFO: i32 = 1000483009;
/// VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR.
pub const MAX_KEY: usize = 32;
/// VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR.
pub const CAPTURE_DATA: u64 = 0x8000_0000;

/// VkPipelineBinaryKHR (a non-dispatchable handle).
pub type Binary = u64;

#[repr(C)]
pub struct Features {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub pipeline_binaries: u32,
}

#[repr(C)]
pub struct Properties {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub internal_cache: u32,
    pub internal_cache_control: u32,
    pub prefers_internal_cache: u32,
    pub precompiled_internal_cache: u32,
    pub compressed_data: u32,
}

#[repr(C)]
pub struct CacheControl {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub disable_internal_cache: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Key {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub key_size: u32,
    pub key: [u8; MAX_KEY],
}

impl Key {
    pub fn new() -> Key {
        Key { s_type: ST_KEY, p_next: std::ptr::null_mut(), key_size: 0, key: [0; MAX_KEY] }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.key[..(self.key_size as usize).min(MAX_KEY)]
    }
}

#[repr(C)]
pub struct Data {
    pub data_size: usize,
    pub p_data: *mut c_void,
}

#[repr(C)]
pub struct KeysAndData {
    pub binary_count: u32,
    pub p_keys: *const Key,
    pub p_data: *const Data,
}

#[repr(C)]
pub struct PipelineCreateInfo {
    pub s_type: i32,
    pub p_next: *mut c_void,
}

#[repr(C)]
pub struct CreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub p_keys_and_data: *const KeysAndData,
    pub pipeline: vk::Pipeline,
    pub p_pipeline_create_info: *const PipelineCreateInfo,
}

/// VkPipelineBinaryInfoKHR: extends VkComputePipelineCreateInfo and
/// VkGraphicsPipelineCreateInfo (the pipeline made from these binaries).
#[repr(C)]
pub struct BinaryInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub binary_count: u32,
    pub p_binaries: *const Binary,
}

#[repr(C)]
pub struct ReleaseInfo {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub pipeline: vk::Pipeline,
}

#[repr(C)]
pub struct DataInfo {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub binary: Binary,
}

#[repr(C)]
pub struct HandlesInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub count: u32,
    pub p_binaries: *mut Binary,
}

type CreateFn = unsafe extern "system" fn(vk::Device, *const CreateInfo, *const c_void, *mut HandlesInfo) -> vk::Result;
type DestroyFn = unsafe extern "system" fn(vk::Device, Binary, *const c_void);
type DataFn = unsafe extern "system" fn(vk::Device, *const DataInfo, *mut Key, *mut usize, *mut c_void) -> vk::Result;
type ReleaseFn = unsafe extern "system" fn(vk::Device, *const ReleaseInfo, *const c_void) -> vk::Result;
/// vkGetPipelineKeyKHR(device, pPipelineCreateInfo, pPipelineKey).
type PipelineKeyFn = unsafe extern "system" fn(vk::Device, *const PipelineCreateInfo, *mut Key) -> vk::Result;

/// The extension's commands on the device and its persisted compatibility key.
pub struct Fns {
    device: vk::Device,
    create: CreateFn,
    destroy: DestroyFn,
    data: DataFn,
    release: ReleaseFn,
    pipeline_key: PipelineKeyFn,
    pub global: Vec<u8>,
    /// File lookup prefix for shared blobs. The file also holds the full key.
    pub shared_prefix: u64,
    /// Binaries every pipeline shares (the driver's 2 MB dictionary), made
    /// once a session from their stored data, by key.
    shared: parking_lot::Mutex<Vec<(Vec<u8>, Binary)>>,
}

/// A pipeline's binary as stored: its own key and data, or the key of a
/// shared one (`Fns::share`).
pub enum Part {
    Own(Vec<u8>, Vec<u8>),
    Shared(Vec<u8>),
}

/// What a device reports about pipeline binaries (`supported` reads it back from the driver; a
/// test makes one up): whether it lists the extension, the five properties and the
/// pipelineBinaries feature, as the raw 32-bit values the driver wrote.
#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub has_extension: bool,
    pub properties: [u32; 5],
    pub pipeline_binaries: u32,
}

/// Whether a device report offers pipeline binaries (VkPhysicalDevicePipelineBinaryFeaturesKHR::
/// pipelineBinaries set; every reported VkBool32 a 0 or 1: a structure type the driver did not
/// know leaves its fields as set).
pub fn report_offers(r: &Report) -> bool {
    r.has_extension && r.properties.iter().chain(std::iter::once(&r.pipeline_binaries)).all(|&b| b <= 1) && r.pipeline_binaries == 1
}

/// How the device's pipelines are stored this session, from what the device offers alone (no
/// card, vendor or driver name, no file of the store): `want` is the session's own switch
/// (`vk::pipeline_binaries`), `has_maintenance5` the device's extension (the capture flag needs
/// it). Binaries only when everything is offered; otherwise the VkPipelineCache path (`pcache`
/// cache files), with the reason named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Binaries,
    CacheData(&'static str),
}

pub fn mode_for(want: bool, has_maintenance5: bool, report: &Report) -> Mode {
    if !want {
        Mode::CacheData("not asked for (DS_PIPELINE_BINARIES=0)")
    } else if !has_maintenance5 {
        Mode::CacheData("the device has no VK_KHR_maintenance5 (the capture flag)")
    } else if !report.has_extension {
        Mode::CacheData("the device has no VK_KHR_pipeline_binary")
    } else if !report_offers(report) {
        Mode::CacheData("the device does not report the pipelineBinaries feature")
    } else {
        Mode::Binaries
    }
}

/// The device's report of the extension and its feature, by the structures above read back
/// (properties as vulkaninfo gives them: an internal cache; features: pipelineBinaries).
pub unsafe fn report(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> Report {
    let has_extension = unsafe { instance.enumerate_device_extension_properties(pdev) }.unwrap_or_default().iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == NAME);
    if !has_extension {
        return Report { has_extension, properties: [0; 5], pipeline_binaries: 0 };
    }
    let mut props = Properties { s_type: ST_PROPERTIES, p_next: std::ptr::null_mut(), internal_cache: 0xFFFF, internal_cache_control: 0xFFFF, prefers_internal_cache: 0xFFFF, precompiled_internal_cache: 0xFFFF, compressed_data: 0xFFFF };
    let mut p2 = vk::PhysicalDeviceProperties2::default();
    p2.p_next = &mut props as *mut Properties as *mut c_void;
    unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
    let mut feats = Features { s_type: ST_FEATURES, p_next: std::ptr::null_mut(), pipeline_binaries: 0xFFFF };
    let mut f2 = vk::PhysicalDeviceFeatures2::default();
    f2.p_next = &mut feats as *mut Features as *mut c_void;
    unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
    crate::info!(
        "Vulkan pipeline binaries: feature {}, internal cache {}, its control {}, prefers it {}, precompiled {}, compressed {}",
        feats.pipeline_binaries,
        props.internal_cache,
        props.internal_cache_control,
        props.prefers_internal_cache,
        props.precompiled_internal_cache,
        props.compressed_data
    );
    Report { has_extension, properties: [props.internal_cache, props.internal_cache_control, props.prefers_internal_cache, props.precompiled_internal_cache, props.compressed_data], pipeline_binaries: feats.pipeline_binaries }
}

fn persistence_key(
    features: Option<&[u8]>,
    query: impl FnOnce(*const PipelineCreateInfo, &mut Key) -> vk::Result,
) -> Result<Vec<u8>, &'static str> {
    let features = features.ok_or("pipeline_binary_enabled_features_unavailable")?;
    // Vulkan, vkGetPipelineKeyKHR: "If pPipelineCreateInfo is NULL, then the implementation
    // must return the global key that applies to all pipelines."
    let mut key = Key::new();
    let result = query(std::ptr::null(), &mut key);
    if result != vk::Result::SUCCESS || !(1..=MAX_KEY).contains(&(key.key_size as usize)) {
        return Err("pipeline_binary_global_key_unavailable");
    }
    let mut global = b"DSPBK001".to_vec();
    global.extend_from_slice(&key.key_size.to_le_bytes());
    global.extend_from_slice(key.bytes());
    global.extend_from_slice(features);
    Ok(global)
}

impl Fns {
    /// Loads the extension commands and the persisted compatibility key once at device creation.
    pub unsafe fn load(instance: &ash::Instance, device: vk::Device, features: Option<&[u8]>) -> Result<Fns, &'static str> {
        let get = |n: &CStr| unsafe { instance.get_device_proc_addr(device, n.as_ptr()) };
        let command = |n| get(n).ok_or("pipeline_binary_commands_missing");
        let create = command(c"vkCreatePipelineBinariesKHR")?;
        let destroy = command(c"vkDestroyPipelineBinaryKHR")?;
        let data = command(c"vkGetPipelineBinaryDataKHR")?;
        let release = command(c"vkReleaseCapturedPipelineDataKHR")?;
        let pipeline_key = get(c"vkGetPipelineKeyKHR").ok_or("pipeline_binary_global_key_unavailable")?;
        // SAFETY: the driver's entry points for these commands, with the
        // prototypes above.
        let (create, destroy, data, release, pipeline_key): (CreateFn, DestroyFn, DataFn, ReleaseFn, PipelineKeyFn) =
            unsafe { (std::mem::transmute(create), std::mem::transmute(destroy), std::mem::transmute(data), std::mem::transmute(release), std::mem::transmute(pipeline_key)) };
        let global = persistence_key(features, |info, key| {
            lost_code(unsafe { pipeline_key(device, info, key) }, "vkGetPipelineKeyKHR")
        })?;
        let shared_prefix = crate::gpu::pcache::fnv64(&global);
        Ok(Fns { device, create, destroy, data, release, pipeline_key, global, shared_prefix, shared: parking_lot::Mutex::new(Vec::new()) })
    }

    /// The pipeline key of `create_info` (a VkComputePipelineCreateInfo or
    /// VkGraphicsPipelineCreateInfo without a VkPipelineBinaryInfoKHR of binaries in its chain,
    /// VUID of vkGetPipelineKeyKHR): vkGetPipelineKeyKHR with a VkPipelineCreateInfoKHR whose pNext
    /// is it. One driver call that hashes the create info; nothing is compiled. An empty key
    /// (keySize 0) is not a key.
    pub fn pipeline_key(&self, create_info: *const c_void) -> Result<Vec<u8>, vk::Result> {
        let pci = PipelineCreateInfo { s_type: ST_PIPELINE_CREATE_INFO, p_next: create_info as *mut c_void };
        let mut key = Key::new();
        let r = unsafe { (self.pipeline_key)(self.device, &pci, &mut key) };
        if r != vk::Result::SUCCESS {
            return Err(r);
        }
        if key.key_size == 0 || key.key_size as usize > MAX_KEY {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        Ok(key.bytes().to_vec())
    }

    /// Whether the shared binary of `key` is made this session.
    pub fn has_shared(&self, key: &[u8]) -> bool {
        self.shared.lock().iter().any(|e| e.0 == key)
    }

    /// Makes the shared binary of `key` from its data (once a session).
    pub fn share(&self, key: &[u8], data: &[u8]) -> Result<(), vk::Result> {
        if self.has_shared(key) {
            return Ok(());
        }
        let h = self.make(&[(key, data)])?;
        let mut g = self.shared.lock();
        if g.iter().any(|e| e.0 == key) {
            self.destroy(&h);
        } else {
            g.push((key.to_vec(), h[0]));
        }
        Ok(())
    }

    /// The binaries of the pipeline that `create_info` (a VkComputePipelineCreateInfo
    /// or VkGraphicsPipelineCreateInfo) makes, from the driver's internal
    /// cache (right after that pipeline was made): each one's key and data
    /// (`dsport --pb-test`).
    pub fn probe(&self, create_info: *const c_void) -> Result<Vec<(Vec<u8>, Vec<u8>)>, vk::Result> {
        let pci = PipelineCreateInfo { s_type: ST_PIPELINE_CREATE_INFO, p_next: create_info as *mut c_void };
        let ci = CreateInfo { s_type: ST_CREATE_INFO, p_next: std::ptr::null(), p_keys_and_data: std::ptr::null(), pipeline: vk::Pipeline::null(), p_pipeline_create_info: &pci };
        self.binaries_of(&ci, None, &|_| false)
    }

    /// The binaries of `pipeline` (made with CAPTURE_DATA): each one's key
    /// and data (empty for keys `known` says are stored already: the 2 MB
    /// shared one is not copied again); its captured data released.
    pub fn capture(&self, pipeline: vk::Pipeline, known: &dyn Fn(&[u8]) -> bool) -> Result<Vec<(Vec<u8>, Vec<u8>)>, vk::Result> {
        let ci = CreateInfo { s_type: ST_CREATE_INFO, p_next: std::ptr::null(), p_keys_and_data: std::ptr::null(), pipeline, p_pipeline_create_info: std::ptr::null() };
        self.binaries_of(&ci, Some(pipeline), known)
    }

    /// The binaries `ci` names, each one's key and data (`release`: the
    /// pipeline whose captured data is released after).
    fn binaries_of(&self, ci: &CreateInfo, release: Option<vk::Pipeline>, known: &dyn Fn(&[u8]) -> bool) -> Result<Vec<(Vec<u8>, Vec<u8>)>, vk::Result> {
        let mut hi = HandlesInfo { s_type: ST_HANDLES_INFO, p_next: std::ptr::null(), count: 0, p_binaries: std::ptr::null_mut() };
        let r = lost_code(unsafe { (self.create)(self.device, ci, std::ptr::null(), &mut hi) }, "vkCreatePipelineBinariesKHR");
        let out = if r != vk::Result::SUCCESS || hi.count == 0 {
            Err(if r == vk::Result::SUCCESS { vk::Result::INCOMPLETE } else { r })
        } else {
            let mut handles = vec![0 as Binary; hi.count as usize];
            hi.p_binaries = handles.as_mut_ptr();
            let r = lost_code(unsafe { (self.create)(self.device, ci, std::ptr::null(), &mut hi) }, "vkCreatePipelineBinariesKHR");
            let mut got = Vec::with_capacity(handles.len());
            let mut err = (r != vk::Result::SUCCESS).then_some(r);
            for &h in &handles {
                if err.is_some() || h == 0 {
                    err.get_or_insert(vk::Result::ERROR_UNKNOWN);
                    continue;
                }
                let di = DataInfo { s_type: ST_DATA_INFO, p_next: std::ptr::null_mut(), binary: h };
                let mut k = Key::new();
                let mut size = 0usize;
                let r = lost_code(unsafe { (self.data)(self.device, &di, &mut k, &mut size, std::ptr::null_mut()) }, "vkGetPipelineBinaryDataKHR");
                if r != vk::Result::SUCCESS {
                    err = Some(r);
                    continue;
                }
                if known(k.bytes()) {
                    got.push((k.bytes().to_vec(), Vec::new()));
                    continue;
                }
                let mut buf = vec![0u8; size];
                let r = lost_code(unsafe { (self.data)(self.device, &di, &mut k, &mut size, buf.as_mut_ptr() as *mut c_void) }, "vkGetPipelineBinaryDataKHR");
                if r != vk::Result::SUCCESS {
                    err = Some(r);
                    continue;
                }
                buf.truncate(size);
                got.push((k.bytes().to_vec(), buf));
            }
            for h in handles.into_iter().filter(|&h| h != 0) {
                unsafe { (self.destroy)(self.device, h, std::ptr::null()) };
            }
            match err {
                Some(e) => Err(e),
                None => Ok(got),
            }
        };
        if let Some(pipeline) = release {
            let ri = ReleaseInfo { s_type: ST_RELEASE_INFO, p_next: std::ptr::null_mut(), pipeline };
            let _ = lost_code(unsafe { (self.release)(self.device, &ri, std::ptr::null()) }, "vkReleaseCapturedPipelineDataKHR");
        }
        out
    }

    /// A pipeline's binaries from its stored parts, in their order: its
    /// own made now (the second list: to be destroyed with `destroy` once the
    /// pipeline is made), the shared ones as made (`share`).
    pub fn from_parts(&self, parts: &[Part]) -> Result<(Vec<Binary>, Vec<Binary>), vk::Result> {
        let own: Vec<(&[u8], &[u8])> = parts
            .iter()
            .filter_map(|p| match p {
                Part::Own(k, d) => Some((k.as_slice(), d.as_slice())),
                Part::Shared(_) => None,
            })
            .collect();
        let made = if own.is_empty() { Vec::new() } else { self.make(&own)? };
        let shared = self.shared.lock();
        let mut it = made.iter();
        let mut all = Vec::with_capacity(parts.len());
        for p in parts {
            match p {
                Part::Own(..) => all.push(*it.next().unwrap_or(&0)),
                Part::Shared(k) => match shared.iter().find(|e| &e.0 == k) {
                    Some(e) => all.push(e.1),
                    None => {
                        drop(shared);
                        self.destroy(&made);
                        return Err(vk::Result::ERROR_UNKNOWN);
                    }
                },
            }
        }
        Ok((all, made))
    }

    /// Binaries made from keys and data.
    fn make(&self, stored: &[(&[u8], &[u8])]) -> Result<Vec<Binary>, vk::Result> {
        let keys: Vec<Key> = stored
            .iter()
            .map(|(k, _)| {
                let mut key = Key::new();
                let n = k.len().min(MAX_KEY);
                key.key[..n].copy_from_slice(&k[..n]);
                key.key_size = n as u32;
                key
            })
            .collect();
        let data: Vec<Data> = stored.iter().map(|(_, d)| Data { data_size: d.len(), p_data: d.as_ptr() as *mut c_void }).collect();
        let kd = KeysAndData { binary_count: stored.len() as u32, p_keys: keys.as_ptr(), p_data: data.as_ptr() };
        let ci = CreateInfo { s_type: ST_CREATE_INFO, p_next: std::ptr::null(), p_keys_and_data: &kd, pipeline: vk::Pipeline::null(), p_pipeline_create_info: std::ptr::null() };
        let mut handles = vec![0 as Binary; stored.len()];
        let mut hi = HandlesInfo { s_type: ST_HANDLES_INFO, p_next: std::ptr::null(), count: handles.len() as u32, p_binaries: handles.as_mut_ptr() };
        let r = lost_code(unsafe { (self.create)(self.device, &ci, std::ptr::null(), &mut hi) }, "vkCreatePipelineBinariesKHR");
        if r != vk::Result::SUCCESS || handles.iter().any(|&h| h == 0) {
            for &h in handles.iter().filter(|&&h| h != 0) {
                unsafe { (self.destroy)(self.device, h, std::ptr::null()) };
            }
            return Err(if r == vk::Result::SUCCESS { vk::Result::ERROR_UNKNOWN } else { r });
        }
        Ok(handles)
    }

    pub fn destroy(&self, handles: &[Binary]) {
        for &h in handles.iter().filter(|&&h| h != 0) {
            unsafe { (self.destroy)(self.device, h, std::ptr::null()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(has_extension: bool, properties: [u32; 5], pipeline_binaries: u32) -> Report {
        Report { has_extension, properties, pipeline_binaries }
    }

    /// Made-up device reports: the feature, the extension, a driver that left a field as set,
    /// and the session's own switch decide, by what the device offers and nothing else.
    #[test]
    fn pipeline_binary_device_reports() {
        let good = report(true, [1, 1, 0, 0, 1], 1);
        assert_eq!(mode_for(true, true, &good), Mode::Binaries);
        // The same report with every property at 0 or 1 in any mix.
        for p in 0..32u32 {
            let props = [p & 1, p >> 1 & 1, p >> 2 & 1, p >> 3 & 1, p >> 4 & 1];
            assert_eq!(mode_for(true, true, &report(true, props, 1)), Mode::Binaries, "properties {props:?}");
        }
        // No feature: the VkPipelineCache path, named.
        assert!(matches!(mode_for(true, true, &report(true, [1, 1, 1, 1, 1], 0)), Mode::CacheData(why) if why.contains("pipelineBinaries")));
        // No extension.
        assert!(matches!(mode_for(true, true, &report(false, [0; 5], 0)), Mode::CacheData(why) if why.contains("VK_KHR_pipeline_binary")));
        // A property the driver did not write (a structure type it did not know leaves 0xFFFF).
        assert!(matches!(mode_for(true, true, &report(true, [0xFFFF, 1, 1, 1, 1], 1)), Mode::CacheData(_)));
        // A feature value that is not a VkBool32 0 or 1.
        assert!(matches!(mode_for(true, true, &report(true, [1; 5], 0xFFFF)), Mode::CacheData(_)));
        assert!(matches!(mode_for(true, true, &report(true, [1; 5], 2)), Mode::CacheData(_)));
        // No maintenance5 (the capture flag).
        assert!(matches!(mode_for(true, false, &good), Mode::CacheData(why) if why.contains("maintenance5")));
        // Not asked for: cache data whatever the device offers.
        assert!(matches!(mode_for(false, true, &good), Mode::CacheData(why) if why.contains("DS_PIPELINE_BINARIES")));
    }
    #[test]
    fn pipeline_binary_persistence_uses_the_vulkan_global_key_and_enabled_features() {
        let card = |vendor_id, device_id, driver_version| vk::PhysicalDeviceProperties {
            vendor_id, device_id, driver_version, ..Default::default()
        };
        let first = card(1, 2, 3);
        let other = card(4, 5, 6);
        assert_ne!((first.vendor_id, first.device_id, first.driver_version),
            (other.vendor_id, other.device_id, other.driver_version));

        let key_for = |_: vk::PhysicalDeviceProperties, bytes: &[u8], tail, independent_blend| {
            let core = vk::PhysicalDeviceFeatures::default().independent_blend(independent_blend);
            let enabled = unsafe { super::super::device_digest(&vk::DeviceCreateInfo::default().enabled_features(&core)) };
            persistence_key(enabled.as_deref(), |info, key| {
                assert!(info.is_null());
                assert_eq!(key.s_type, ST_KEY);
                assert!(key.p_next.is_null());
                key.key_size = bytes.len() as u32;
                key.key.fill(tail);
                key.key[..bytes.len()].copy_from_slice(bytes);
                vk::Result::SUCCESS
            }).unwrap()
        };
        for size in 1..=MAX_KEY {
            let bytes = vec![0; size];
            let reference = key_for(first, &bytes, 0, false);
            assert_eq!(reference, key_for(other, &bytes, 0xff, false));
            let mut different = bytes.clone();
            different[size - 1] = 1;
            assert_ne!(reference, key_for(other, &different, 0, false));
            assert_ne!(reference, key_for(other, &bytes, 0, true));
            if size < MAX_KEY {
                assert_ne!(reference, key_for(other, &[bytes, vec![0]].concat(), 0, false));
            }
        }
    }

    #[test]
    fn pipeline_binary_persistence_is_off_without_a_proven_key() {
        let unavailable = Err("pipeline_binary_global_key_unavailable");
        for size in [0, MAX_KEY as u32 + 1, u32::MAX] {
            assert_eq!(persistence_key(Some(b"features"), |_, key| {
                key.key_size = size;
                vk::Result::SUCCESS
            }), unavailable);
        }
        for error in [
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            vk::Result::ERROR_UNKNOWN,
            vk::Result::ERROR_VALIDATION_FAILED_EXT,
        ] {
            assert_eq!(persistence_key(Some(b"features"), |_, key| {
                key.key_size = 1;
                error
            }), unavailable);
        }
        assert_eq!(persistence_key(None, |_, _| panic!("no complete feature record")),
            Err("pipeline_binary_enabled_features_unavailable"));
    }

    /// A vertex shader with no inputs that writes one position, all four components `c` (the bits of a float; SPIR-V 1.0,
    /// hand-assembled: capability Shader, entry point `main` writing the Position built-in).
    fn tiny_vertex(c: u32) -> Vec<u32> {
        vec![
            0x07230203, 0x00010000, 0, 11, 0, // header: magic, 1.0, generator, id bound, schema
            0x00020011, 1, // OpCapability Shader
            0x0003000E, 0, 1, // OpMemoryModel Logical GLSL450
            0x0006000F, 0, 1, 0x6e69616d, 0, 2, // OpEntryPoint Vertex %1 "main" %2
            0x00040047, 2, 11, 0, // OpDecorate %2 BuiltIn Position
            0x00020013, 3, // %3 = OpTypeVoid
            0x00030021, 4, 3, // %4 = OpTypeFunction %3
            0x00030016, 5, 32, // %5 = OpTypeFloat 32
            0x00040017, 6, 5, 4, // %6 = OpTypeVector %5 4
            0x00040020, 7, 3, 6, // %7 = OpTypePointer Output %6
            0x0004002B, 5, 8, c, // %8 = OpConstant %5 c
            0x0007002C, 6, 9, 8, 8, 8, 8, // %9 = OpConstantComposite %6 %8 %8 %8 %8
            0x0004003B, 7, 2, 3, // %2 = OpVariable %7 Output
            0x00050036, 3, 1, 0, 4, // %1 = OpFunction %3 None %4
            0x000200F8, 10, // %10 = OpLabel
            0x0003003E, 2, 9, // OpStore %2 %9
            0x000100FD, // OpReturn
            0x00010038, // OpFunctionEnd
        ]
    }

    /// The pipeline key of a compute create info made of `code` and `layout`.
    unsafe fn compute_key(pb: &Fns, device: &ash::Device, code: &[u32], layout: vk::PipelineLayout) -> Vec<u8> {
        use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
        let module = unsafe { device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None, Site::Pcache) }.expect("shader module");
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let k = pb.pipeline_key(&ci as *const vk::ComputePipelineCreateInfo as *const c_void).expect("vkGetPipelineKeyKHR (compute)");
        unsafe { device.destroy_shader_module(module, None) };
        k
    }

    /// The pipeline key of a graphics create info (vertex stage only, rasterizer discard, dynamic
    /// rendering with no attachment) of `code`, `topology` and `layout`.
    unsafe fn graphics_key(pb: &Fns, device: &ash::Device, code: &[u32], topology: vk::PrimitiveTopology, layout: vk::PipelineLayout) -> Vec<u8> {
        use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
        let module = unsafe { device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None, Site::Pcache) }.expect("shader module");
        let stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(module).name(c"main")];
        let vin = vk::PipelineVertexInputStateCreateInfo::default();
        let asm = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().rasterizer_discard_enable(true).polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vin)
            .input_assembly_state(&asm)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .dynamic_state(&dy)
            .layout(layout)
            .push_next(&mut rendering);
        let k = pb.pipeline_key(&ci as *const vk::GraphicsPipelineCreateInfo as *const c_void).expect("vkGetPipelineKeyKHR (graphics)");
        unsafe { device.destroy_shader_module(module, None) };
        k
    }

    /// The per-create-info key query on this machine's GPU (Vulkan spec, vkGetPipelineKeyKHR: matching keys mean the
    /// pipelines produce identical binary contents): the same create info gives the same key twice, and again from a
    /// module and a layout made anew with the same contents (what another process makes); a changed create info gives
    /// another key (compute: its shader, or a layout with one more binding; graphics: its vertex shader); the Khronos
    /// validation layer reports no error. Skips by name when the device does not offer VK_KHR_pipeline_binary.
    /// Run with the layer: `DS_VK_VALIDATION=1 VK_ADD_LAYER_PATH=<folder of VkLayer_khronos_validation.json>
    /// cargo test ... pipeline_key_query_on_the_device -- --ignored --test-threads=1`.
    #[test]
    #[ignore = "device test: run on the lead's cycle under the shared machine lock, with DS_VK_VALIDATION=1 and VK_ADD_LAYER_PATH"]
    fn pipeline_key_query_on_the_device() {
        let _one = crate::mem::test_state::DEVICE.lock();
        // (Not `direct::device::enable_tool`: the game's own pipeline path, binaries on.)
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("pipeline_key_query_on_the_device skipped: no Vulkan device ({e})");
            return;
        }
        let c = crate::gpu::vk::ctx();
        let Some(pb) = c.pbin.as_ref() else {
            eprintln!("pipeline_key_query_on_the_device skipped: the device does not offer VK_KHR_pipeline_binary with its feature and VK_KHR_maintenance5 (or DS_PIPELINE_BINARIES=0)");
            return;
        };
        assert!(c.validation, "run with DS_VK_VALIDATION=1 and VK_ADD_LAYER_PATH set to the validation layer's folder: the key query is judged by the layer");
        let errors_before = crate::gpu::vk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed);
        unsafe {
            let d = &c.device;
            let layout_of = |bindings: u32| {
                let b: Vec<vk::DescriptorSetLayoutBinding> =
                    (0..bindings).map(|i| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
                let set = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b), None).expect("set layout");
                let sets = [set];
                let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * (4 + 2 * rdna::kernels::TS_MANY) }];
                let l = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges), None).expect("pipeline layout");
                (set, l)
            };
            // Compute.
            let (set2, l2) = layout_of(2);
            let (set2b, l2b) = layout_of(2);
            let (set3, l3) = layout_of(3);
            let many = rdna::kernels::timestamp_store_many();
            let one = rdna::kernels::timestamp_store();
            let k1 = compute_key(pb, d, &many, l2);
            assert!(!k1.is_empty() && k1.len() <= MAX_KEY, "a key of 1..={MAX_KEY} bytes, got {}", k1.len());
            assert_eq!(compute_key(pb, d, &many, l2), k1, "the same compute create info, asked twice");
            assert_eq!(compute_key(pb, d, &many.clone(), l2b), k1, "the same contents in a module and a layout made anew (another process's)");
            assert_ne!(compute_key(pb, d, &one, l2), k1, "another shader");
            assert_ne!(compute_key(pb, d, &many, l3), k1, "a layout with one more binding");
            // Graphics.
            let lg = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).expect("empty layout");
            let lg2 = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).expect("empty layout");
            let vs = tiny_vertex(0);
            let vs_other = tiny_vertex(0x3f80_0000);
            let g1 = graphics_key(pb, d, &vs, vk::PrimitiveTopology::POINT_LIST, lg);
            assert!(!g1.is_empty() && g1.len() <= MAX_KEY);
            assert_eq!(graphics_key(pb, d, &vs, vk::PrimitiveTopology::POINT_LIST, lg), g1, "the same graphics create info, asked twice");
            assert_eq!(graphics_key(pb, d, &vs.clone(), vk::PrimitiveTopology::POINT_LIST, lg2), g1, "the same contents in a module and a layout made anew");
            assert_ne!(graphics_key(pb, d, &vs_other, vk::PrimitiveTopology::POINT_LIST, lg), g1, "another vertex shader");
            // (Not asserted: whether a topology the vertex stage's compile does not depend on changes the key is the driver's own
            // judgement of "identical binary contents"; on the NVIDIA driver the vertex-only pipeline's key is the same for both.)
            let t = graphics_key(pb, d, &vs, vk::PrimitiveTopology::TRIANGLE_LIST, lg);
            eprintln!("pipeline_key_query_on_the_device: another topology gives {} key", if t == g1 { "the same" } else { "another" });
            assert_ne!(g1, k1, "a graphics and a compute create info");
            d.destroy_pipeline_layout(lg, None);
            d.destroy_pipeline_layout(lg2, None);
            for l in [l2, l2b, l3] {
                d.destroy_pipeline_layout(l, None);
            }
            for s in [set2, set2b, set3] {
                d.destroy_descriptor_set_layout(s, None);
            }
        }
        let errors = crate::gpu::vk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed) - errors_before;
        assert_eq!(errors, 0, "the validation layer reported {errors} errors for the key queries");
    }
}
