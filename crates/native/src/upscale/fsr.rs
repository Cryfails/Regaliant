//! AMD FSR through the FSR API's C interface (interface facts from its headers ffx_api.h,
//! ffx_api_types.h, ffx_upscale.h and vk/ffx_api_vk.h, SDK 2.4.0): amd_fidelityfx_loader_vk.dll,
//! which loads amd_fidelityfx_upscaler_vk.dll beside it (FSR 4 on the AMD cards it supports,
//! else FSR 3.1). Both are AMD's, MIT, and shipped beside the game.
//!
//! The context is made for one output size (`maxUpscaleSize`, the render size at most that)
//! and made again when it changes. Native keeps its images in GENERAL layout: each resource is
//! given as unordered-access state, which the backend's transitions start from and return to.

use super::lib::Lib;
use super::{Eval, Img, Mode};
use ash::vk;
use ash::vk::Handle;
use std::ffi::{CStr, c_char, c_void};
use std::path::Path;

pub(super) type Ctx = *mut c_void;

/// A context handed from the executor's thread to the recording worker's or to a retirement
/// (the API's contexts are plain handles; every call on them goes through `Fsr`'s lock).
#[derive(Clone, Copy, Debug)]
pub struct Context(Ctx);

// SAFETY: a handle, used only under the owner's lock.
unsafe impl Send for Context {}
pub(super) type PfnCreate = unsafe extern "C" fn(*mut Ctx, *mut Header, *const c_void) -> u32;
pub(super) type PfnDestroy = unsafe extern "C" fn(*mut Ctx, *const c_void) -> u32;
pub(super) type PfnQuery = unsafe extern "C" fn(*mut Ctx, *mut Header) -> u32;
pub(super) type PfnDispatch = unsafe extern "C" fn(*mut Ctx, *const Header) -> u32;

#[repr(C)]
pub(super) struct Header {
    pub(super) ty: u64,
    pub(super) next: *mut Header,
}

impl Header {
    pub(super) fn new(ty: u64) -> Header {
        Header { ty, next: std::ptr::null_mut() }
    }
}

const EFFECT_UPSCALE: u64 = 0x0001_0000;
const CREATE_UPSCALE: u64 = EFFECT_UPSCALE;
const DISPATCH_UPSCALE: u64 = EFFECT_UPSCALE | 1;
const QUERY_RENDER_SIZE: u64 = EFFECT_UPSCALE | 3;
pub(super) const QUERY_PROVIDER_VERSION: u64 = 6;
pub(super) const CREATE_BACKEND_VK: u64 = 0x0100_0000 | 3;

const UPSCALE_HDR: u32 = 1 << 0;
const UPSCALE_DEPTH_INVERTED: u32 = 1 << 3;
const UPSCALE_AUTO_EXPOSURE: u32 = 1 << 5;

const TEXTURE2D: u32 = 2;
const USAGE_UAV: u32 = 1 << 1;
const USAGE_DEPTH: u32 = 1 << 2;
const USAGE_STENCIL: u32 = 1 << 5;
const STATE_UNORDERED_ACCESS: u32 = 1 << 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Dims {
    pub(super) width: u32,
    pub(super) height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct ResDesc {
    ty: u32,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    mips: u32,
    flags: u32,
    usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Res {
    pub(super) resource: *mut c_void,
    pub(super) desc: ResDesc,
    pub(super) state: u32,
}

impl Default for Res {
    fn default() -> Res {
        Res { resource: std::ptr::null_mut(), desc: ResDesc::default(), state: 0 }
    }
}

#[repr(C)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: Dims,
    max_upscale: Dims,
    message: Option<unsafe extern "C" fn(u32, *const u16)>,
}

#[repr(C)]
pub(super) struct DeviceContext {
    pub(super) device: vk::Device,
    pub(super) pdev: vk::PhysicalDevice,
    pub(super) gdpa: vk::PFN_vkGetDeviceProcAddr,
}

#[repr(C)]
pub(super) struct CreateBackendVk {
    pub(super) header: Header,
    pub(super) ctx: DeviceContext,
}

#[repr(C)]
struct DispatchUpscale {
    header: Header,
    cmd: vk::CommandBuffer,
    color: Res,
    depth: Res,
    motion: Res,
    exposure: Res,
    reactive: Res,
    tc: Res,
    output: Res,
    jitter: [f32; 2],
    mv_scale: [f32; 2],
    render: Dims,
    upscale: Dims,
    sharpen: bool,
    sharpness: f32,
    dt_ms: f32,
    pre_exposure: f32,
    reset: bool,
    near: f32,
    far: f32,
    fov_y: f32,
    meters: f32,
    flags: u32,
}

#[repr(C)]
struct QueryRenderSize {
    header: Header,
    width: u32,
    height: u32,
    mode: u32,
    out_w: *mut u32,
    out_h: *mut u32,
}

#[repr(C)]
pub(super) struct QueryProvider {
    pub(super) header: Header,
    pub(super) id: u64,
    pub(super) name: *const c_char,
}

/// The FSR API's surface format of a Vulkan format (its header's own mapping; 0: unknown).
pub(super) fn surface_format(f: vk::Format) -> u32 {
    use vk::Format as F;
    match f {
        F::R32G32B32A32_UINT => 2,
        F::R32G32B32A32_SFLOAT => 3,
        F::R16G16B16A16_SFLOAT => 4,
        F::R32G32B32_SFLOAT => 5,
        F::R32G32_SFLOAT => 6,
        F::R8_UINT | F::S8_UINT => 7,
        F::R32_UINT | F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32 => 8,
        F::R8G8B8A8_UNORM => 10,
        F::R8G8B8A8_SNORM => 11,
        F::R8G8B8A8_SRGB => 12,
        F::B8G8R8A8_UNORM => 14,
        F::B8G8R8A8_SRGB => 15,
        F::B10G11R11_UFLOAT_PACK32 => 16,
        F::A2B10G10R10_UNORM_PACK32 => 17,
        F::R16G16_SFLOAT => 18,
        F::R16G16_UINT => 19,
        F::R16G16_SINT => 20,
        F::R16_SFLOAT => 21,
        F::R16_UINT => 22,
        F::R16_UNORM | F::D16_UNORM | F::D16_UNORM_S8_UINT => 23,
        F::R16_SNORM => 24,
        F::R8_UNORM => 25,
        F::R8G8_UNORM => 26,
        F::R8G8_UINT => 27,
        F::R32_SFLOAT | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => 28,
        F::E5B9G9R9_UFLOAT_PACK32 => 29,
        F::R8_SNORM => 39,
        _ => 0,
    }
}

fn is_depth(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(f, F::D16_UNORM | F::X8_D24_UNORM_PACK32 | F::D32_SFLOAT | F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT)
}

fn has_stencil(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(f, F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT)
}

/// An image as the FSR API describes it (its header's description of a Vulkan image: depth
/// formats with the depth usage, which makes the backend's views depth-aspect ones).
pub(super) fn res(i: &Img, uav: bool) -> Result<Res, String> {
    let format = surface_format(i.format);
    if format == 0 {
        return Err(format!("FSR has no format for {:?}", i.format));
    }
    let mut usage = if uav { USAGE_UAV } else { 0 };
    if is_depth(i.format) {
        usage |= USAGE_DEPTH;
    }
    if has_stencil(i.format) {
        usage |= USAGE_STENCIL;
    }
    Ok(Res {
        resource: i.image.as_raw() as *mut c_void,
        desc: ResDesc { ty: TEXTURE2D, format, width: i.width, height: i.height, depth: 1, mips: i.levels.max(1), flags: 0, usage },
        state: STATE_UNORDERED_ACCESS,
    })
}

/// The FSR API's messages since the last call (its message callback's, for the runtime's log).
static MESSAGES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

unsafe extern "C" fn on_message(ty: u32, msg: *const u16) {
    if msg.is_null() {
        return;
    }
    // SAFETY: the API passes a NUL-terminated wide string, read before the call returns.
    let n = (0..4096).take_while(|&i| unsafe { *msg.add(i) } != 0).count();
    let text = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(msg, n) });
    let kind = if ty == 0 { "error" } else { "warning" };
    if let Ok(mut m) = MESSAGES.lock()
        && m.len() < 64
    {
        m.push(format!("{kind}: {}", text.trim_end()));
    }
}

/// The FSR API's messages since the last call.
pub fn take_messages() -> Vec<String> {
    MESSAGES.lock().map(|mut m| std::mem::take(&mut *m)).unwrap_or_default()
}

/// The signer AMD's libraries carry.
pub(super) const AMD: &str = "Advanced Micro Devices";

pub struct Fsr {
    _lib: Lib,
    create: PfnCreate,
    destroy: PfnDestroy,
    query: PfnQuery,
    dispatch: PfnDispatch,
    device: vk::Device,
    pdev: vk::PhysicalDevice,
    gdpa: vk::PFN_vkGetDeviceProcAddr,
    /// The context, the output size it was made for and whether it estimates the exposure
    /// itself (no exposure given).
    ctx: Option<(Ctx, (u32, u32), bool)>,
    /// The provider's version name (as "FSR 3.1.5"), once a context is made.
    pub provider: String,
    pub signer: String,
}

// SAFETY: the context is used from one thread at a time (the executor's, under its lock).
unsafe impl Send for Fsr {}

impl Fsr {
    /// The loader from `dir` (beside it the upscaler's library), for this device.
    pub fn load(dir: &Path, instance: &ash::Instance, device: vk::Device, pdev: vk::PhysicalDevice) -> Result<Fsr, String> {
        let effect = dir.join("amd_fidelityfx_upscaler_vk.dll");
        if !effect.is_file() {
            return Err(format!("{} is not there", effect.display()));
        }
        // (The effect's library is loaded by the loader from beside it: its signature is
        // checked here too.)
        if std::env::var("DS_UPSCALER_UNSIGNED").ok().as_deref() != Some("1") {
            let who = super::lib::signer(&effect)?;
            if !who.contains(AMD) {
                return Err(format!("{} is signed by {who}, not by {AMD}", effect.display()));
            }
        }
        let lib = Lib::load(&dir.join("amd_fidelityfx_loader_vk.dll"), &[AMD])?;
        let create = lib.sym::<PfnCreate>("ffxCreateContext")?;
        let destroy = lib.sym::<PfnDestroy>("ffxDestroyContext")?;
        let query = lib.sym::<PfnQuery>("ffxQuery")?;
        let dispatch = lib.sym::<PfnDispatch>("ffxDispatch")?;
        let gdpa = instance.fp_v1_0().get_device_proc_addr;
        let signer = lib.signer.clone();
        Ok(Fsr { _lib: lib, create, destroy, query, dispatch, device, pdev, gdpa, ctx: None, provider: String::new(), signer })
    }

    fn backend(&self) -> CreateBackendVk {
        CreateBackendVk { header: Header::new(CREATE_BACKEND_VK), ctx: DeviceContext { device: self.device, pdev: self.pdev, gdpa: self.gdpa } }
    }

    /// The render size FSR gives `mode` at the output size `out`.
    pub fn render_size(&self, out: (u32, u32), mode: Mode) -> (u32, u32) {
        let m = match mode {
            Mode::NativeAa => 0,
            Mode::Quality => 1,
            Mode::Balanced => 2,
            Mode::Performance => 3,
            Mode::UltraPerformance => 4,
        };
        let (mut w, mut h) = (0u32, 0u32);
        let mut q = QueryRenderSize { header: Header::new(QUERY_RENDER_SIZE), width: out.0, height: out.1, mode: m, out_w: &mut w, out_h: &mut h };
        let mut be = self.backend();
        q.header.next = &mut be.header;
        // SAFETY: a query of the API's own arithmetic, its structures alive through the call.
        let r = unsafe { (self.query)(std::ptr::null_mut(), &mut q.header) };
        if r != 0 || w == 0 || h == 0 {
            let f = mode.ratio();
            return (((out.0 as f32 / f).round() as u32).max(1), ((out.1 as f32 / f).round() as u32).max(1));
        }
        (w, h)
    }

    /// The context for output size `out` (estimating the exposure itself when `auto`), made
    /// when the current one is for another size or the other kind (on the executor's thread,
    /// before the evaluation's commands are recorded). The context it replaces is handed back:
    /// the caller destroys it (`destroy`) once the GPU is past its last evaluation, which may
    /// not even be recorded yet.
    pub fn ensure(&mut self, out: (u32, u32), auto: bool) -> Result<(Context, Option<Context>), String> {
        if let Some((c, size, a)) = self.ctx
            && size == out
            && a == auto
        {
            return Ok((Context(c), None));
        }
        let stale = self.ctx.take().map(|(c, _, _)| Context(c));
        let c = self.make(out, auto)?;
        Ok((Context(c), stale))
    }

    /// Destroys a context `ensure` handed back.
    pub fn destroy(&mut self, c: Context) {
        let mut c = c.0;
        // SAFETY: the caller's retirement: the GPU is past every evaluation recorded on it.
        unsafe { (self.destroy)(&mut c, std::ptr::null()) };
    }

    fn make(&mut self, out: (u32, u32), auto: bool) -> Result<Ctx, String> {
        let mut be = self.backend();
        let mut cd = CreateUpscale {
            header: Header::new(CREATE_UPSCALE),
            flags: UPSCALE_HDR | UPSCALE_DEPTH_INVERTED | if auto { UPSCALE_AUTO_EXPOSURE } else { 0 },
            max_render: Dims { width: out.0, height: out.1 },
            max_upscale: Dims { width: out.0, height: out.1 },
            message: Some(on_message),
        };
        cd.header.next = &mut be.header;
        let mut ctx: Ctx = std::ptr::null_mut();
        // SAFETY: the descriptions are alive through the call; the device is this one.
        let r = unsafe { (self.create)(&mut ctx, &mut cd.header, std::ptr::null()) };
        if r != 0 || ctx.is_null() {
            return Err(format!("FSR's context could not be made for {}x{} (FSR API error {r})", out.0, out.1));
        }
        let mut pv = QueryProvider { header: Header::new(QUERY_PROVIDER_VERSION), id: 0, name: std::ptr::null() };
        // SAFETY: a query on the context just made.
        let q = unsafe { (self.query)(&mut ctx, &mut pv.header) };
        self.provider = if q == 0 && !pv.name.is_null() {
            // SAFETY: the API's NUL-terminated name, kept by it for the context's life.
            unsafe { CStr::from_ptr(pv.name) }.to_string_lossy().into_owned()
        } else {
            "FSR (its version not given)".into()
        };
        self.ctx = Some((ctx, out, auto));
        Ok(ctx)
    }

    /// Ends the context (the GPU must be done with every evaluation recorded on it).
    pub fn drop_context(&mut self) {
        if let Some((mut c, _, _)) = self.ctx.take() {
            // SAFETY: the caller has waited for the GPU (the setting's change or the exit).
            unsafe { (self.destroy)(&mut c, std::ptr::null()) };
        }
    }

    /// Records one evaluation into `cmd` on context `c` (`ensure`'s for the output's size).
    pub fn record(&mut self, c: Context, cmd: vk::CommandBuffer, e: &Eval) -> Result<(), String> {
        let out = (e.output.width, e.output.height);
        let mut ctx = c.0;
        let d = DispatchUpscale {
            header: Header::new(DISPATCH_UPSCALE),
            cmd,
            color: res(&e.color, false)?,
            depth: res(&e.depth, false)?,
            motion: res(&e.motion, false)?,
            exposure: match &e.exposure {
                Some(x) => res(x, false)?,
                None => Res::default(),
            },
            reactive: match &e.reactive {
                Some(x) => res(x, false)?,
                None => Res::default(),
            },
            tc: Res::default(),
            output: res(&e.output, true)?,
            jitter: [e.jitter.0, e.jitter.1],
            mv_scale: [e.mv_scale.0, e.mv_scale.1],
            render: Dims { width: e.render.0, height: e.render.1 },
            upscale: Dims { width: out.0, height: out.1 },
            sharpen: false,
            sharpness: 0.0,
            dt_ms: e.dt_ms.clamp(1.0, 100.0),
            pre_exposure: 1.0,
            reset: e.reset,
            near: e.near,
            far: e.far,
            fov_y: e.fov_y,
            meters: 1.0,
            flags: 0,
        };
        // SAFETY: the description is alive through the call; its images are the executor's,
        // alive until the command buffer is done.
        let r = unsafe { (self.dispatch)(&mut ctx, &d.header) };
        if r != 0 {
            return Err(format!("FSR's evaluation failed (FSR API error {r})"));
        }
        Ok(())
    }
}

impl Drop for Fsr {
    fn drop(&mut self) {
        self.drop_context();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The structures' sizes and the dispatch's field offsets as the headers' C layout gives
    /// them (x64).
    #[test]
    fn layouts() {
        assert_eq!(std::mem::size_of::<Res>(), 48);
        assert_eq!(std::mem::size_of::<CreateUpscale>(), 48);
        assert_eq!(std::mem::size_of::<CreateBackendVk>(), 40);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, color), 24);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, jitter), 24 + 7 * 48);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, sharpen), 24 + 7 * 48 + 32);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, sharpness), 24 + 7 * 48 + 36);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, reset), 24 + 7 * 48 + 48);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, near), 24 + 7 * 48 + 52);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, flags), 24 + 7 * 48 + 68);
        assert_eq!(std::mem::size_of::<DispatchUpscale>(), 24 + 7 * 48 + 72);
    }
}
