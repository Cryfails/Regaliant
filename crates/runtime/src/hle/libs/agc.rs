//! libSceAgc: PS5 graphics command-buffer construction (HLE).
//!
//! The title builds gfx10 PM4 command buffers through `sceAgcDcb*`/`Acb*`/`Cb*`
//! writers into title-owned memory, sizes them with `*GetSize`, and edits
//! written packets with `*Patch*` functions. This module emits genuine gfx10
//! PM4 packets so that the title's own inline packet code, these writers and
//! the command processor (`crate::gpu`) all agree on one format.
//!
//! Register-default tables (`sceAgcGetRegisterDefaults2*`) normally come from
//! the firmware library, which is not supplied; see `agc_defaults.rs` for the
//! entries served and their provenance. The title looks up register types by
//! 32-bit IDs and caches the `{register, value}` it finds (-1 when absent).

use crate::hle::Registry;
use crate::gpu::native_frame::{
    diagnostic_host,
    resource::{HleCallback, Observation},
};
use crate::{reg, sysv};
use parking_lot::Mutex;

/// AGC CommandBuffer (title-owned): {bottom, top, cursor_up, cursor_down,
/// grow_callback, user_data, reserved_dw}.
pub mod cb {
    pub const BOTTOM: u64 = 0x00;
    pub const TOP: u64 = 0x08;
    pub const CURSOR_UP: u64 = 0x10;
    pub const CURSOR_DOWN: u64 = 0x18;
    pub const CALLBACK: u64 = 0x20;
    pub const USER_DATA: u64 = 0x28;
    pub const RESERVED_DW: u64 = 0x30;
}

unsafe fn rd64(a: u64) -> u64 {
    unsafe { std::ptr::read_volatile(a as *const u64) }
}
unsafe fn rd32(a: u64) -> u32 {
    unsafe { std::ptr::read_volatile(a as *const u32) }
}
unsafe fn wr64(a: u64, v: u64) {
    unsafe { std::ptr::write_volatile(a as *mut u64, v) }
}

/// The old core's per-command-buffer, per-shader and per-submit bookkeeping (native_pass seals, clip stamps, handover books,
/// capture stamps, order attempts) runs only when the native frame is not selected (`DS_NATIVE_FRAME=1`): no old-core code
/// runs beside a native frame (G448). The writers' output, the grow callback and the registered shader table stay as they are.
pub(crate) fn old_core_active() -> bool {
    !crate::gpu::native_frame::selected()
}

/// Reserves `n` dwords at the command buffer's upward cursor (calling the
/// title's grow callback when needed) and returns their address, or 0.
pub fn alloc_dw(buf: u64, n: u32) -> u64 {
    alloc_dw_inner::<false>(buf, n).0
}

pub(crate) fn alloc_dw_observed(buf: u64, n: u32) -> (u64, bool) {
    alloc_dw_inner::<true>(buf, n)
}

fn alloc_dw_inner<const OBSERVE: bool>(buf: u64, n: u32) -> (u64, bool) {
    let mut grew = false;
    if buf == 0 || n == 0 {
        return (0, grew);
    }
    unsafe {
        let avail = |b: u64| -> u64 {
            let up = rd64(b + cb::CURSOR_UP) as i64;
            let down = rd64(b + cb::CURSOR_DOWN) as i64;
            let a = ((down - up) >> 2) as u64;
            a.saturating_sub(rd32(b + cb::RESERVED_DW) as u64)
        };
        if (n as u64) > avail(buf) {
            let callback = rd64(buf + cb::CALLBACK);
            if callback == 0 {
                crate::error!("agc: command buffer {buf:#x} full ({} dwords requested) and no grow callback", n);
                return (0, grew);
            }
            let reserved = rd32(buf + cb::RESERVED_DW) as u64;
            grew = OBSERVE;
            let old_core = old_core_active();
            if old_core {
                crate::gpu::native_pass::order::invalidate(buf);
            }
            let stamp_epoch = if old_core { crate::gpu::native_pass::clip::stamp::epoch() } else { 0 };
            if stamp_epoch != 0 { crate::gpu::native_pass::clip::stamp::invalidate(stamp_epoch, buf); }
            let tracked = old_core && crate::gpu::native_pass::handover::invalidate_grow(buf);
            let ok = crate::hle::call_guest(callback, &[buf, n as u64 + reserved, rd64(buf + cb::USER_DATA)]) & 0xFF != 0;
            // A failed callback can still change storage.
            if tracked {
                crate::gpu::native_pass::handover::retire(buf);
            }
            if !ok || (n as u64) > avail(buf) {
                crate::error!("agc: command buffer {buf:#x} grow callback failed for {n} dwords");
                return (0, grew);
            }
        }
        let p = rd64(buf + cb::CURSOR_UP);
        wr64(buf + cb::CURSOR_UP, p + n as u64 * 4);
        (p, grew)
    }
}

/// PM4 type-3 header: `count` = dwords following the header.
pub const fn pm4_hdr(opcode: u32, count: u32, compute: bool) -> u32 {
    (3 << 30) | (((count - 1) & 0x3FFF) << 16) | ((opcode & 0xFF) << 8) | ((compute as u32) << 1)
}

// ---------------------------------------------------------------------------
// Register defaults

/// ShaderRegister offset convention: dword index within the register's
/// space (context 0x28000, SH 0xB000, uconfig 0x30000).
pub fn reg_index(addr: u32) -> u32 {
    match addr {
        0x28000..=0x2FFFF => (addr - 0x28000) / 4,
        0xB000..=0xBFFF => (addr - 0xB000) / 4,
        0x30000..=0x3FFFF => (addr - 0x30000) / 4,
        _ => addr / 4,
    }
}

/// Builds a RegisterDefaults structure in guest memory mirroring the system
/// library's shape: {tbl0..tbl3: ShaderRegister**, u32 counts[4],
/// types: {u32 id, u32 loc, u32 0}*, u32 count}, loc = (pointer index << 2) | table
/// plus run-shape bits (served verbatim).
/// Pointer slots without a known entry are NULL (the title treats them as absent).
fn build_defaults(defs: &[super::agc_defaults::Def], what: &str) -> u64 {
    let s = crate::mem::arena_alloc(0x40, 8);
    unsafe {
        std::ptr::write_bytes(s as *mut u8, 0, 0x40);
        for table in 0..4u32 {
            let ds: Vec<&super::agc_defaults::Def> = defs.iter().filter(|d| d.table() == table).collect();
            let slots = ds.iter().map(|d| d.index() + 1).max().unwrap_or(0);
            if slots == 0 {
                continue;
            }
            let ptrs = crate::mem::arena_alloc(8 * slots as u64, 8);
            std::ptr::write_bytes(ptrs as *mut u8, 0, 8 * slots as usize);
            for d in &ds {
                let regs = crate::mem::arena_alloc(8 * d.regs.len() as u64, 8);
                for (k, &(off, val)) in d.regs.iter().enumerate() {
                    *((regs + 8 * k as u64) as *mut u32) = off;
                    *((regs + 8 * k as u64 + 4) as *mut u32) = val;
                }
                *((ptrs + 8 * d.index() as u64) as *mut u64) = regs;
            }
            *((s + 8 * table as u64) as *mut u64) = ptrs;
            *((s + 0x20 + 4 * table as u64) as *mut u32) = slots;
        }
        let types = crate::mem::arena_alloc(12 * defs.len().max(1) as u64, 8);
        for (i, d) in defs.iter().enumerate() {
            let t = types + 12 * i as u64;
            *(t as *mut u32) = d.id;
            *((t + 4) as *mut u32) = d.loc;
            *((t + 8) as *mut u32) = 0;
        }
        *((s + 0x30) as *mut u64) = types;
        *((s + 0x38) as *mut u32) = defs.len() as u32;
    }
    crate::info!("agc: {what} register defaults: {} register types", defs.len());
    s
}

static DEFAULTS_PTR: Mutex<(u64, u64)> = Mutex::new((0, 0));

// ---------------------------------------------------------------------------
// Shader objects
//
// Agc shader object (version 0x18), found inside the title's `.csdr` files and
// embedded in the eboot: {u32 magic "1234", u32 version, user_data*, code*,
// cx_registers*, sh_registers*, specials*, input_semantics*, output_semantics*,
// u32 header_size, u32 shader_size, u32 ecb_size_dqw, u32 target,
// u32 num_input_semantics, u16 scratch_dw, u16 num_output_semantics,
// u16 special_sizes, u8 type, u8 num_cx_registers, u8 num_sh_registers}.
// Pointers are stored self-relative until sceAgcCreateShader relocates them.

struct ShaderRegistration {
    size: usize,
    instance_slot: Option<u8>,
    capture_stamp: bool,
    graphics: Option<Result<crate::gpu::native_pass::direct::capture::CapturedStageRegistration, &'static str>>,
    number: u64,
}

/// Shader programs created by the title, indexed by program address.
struct ShaderRegistry {
    programs: std::collections::BTreeMap<u64, ShaderRegistration>,
    // At most one stamp per registered address, under the same publication lock.
    stamps: std::collections::BTreeMap<u64, CaptureStamp>,
}

#[derive(Clone)]
pub(crate) struct CaptureStamp {
    pub(crate) program: crate::gpu::native_pass::direct::capture::ProgramStamp,
    number: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl CaptureStamp {
    /// The registration replaces this number even if capture is paused.
    pub(crate) fn is_current(&self, number: u64) -> bool {
        self.number.load(std::sync::atomic::Ordering::Acquire) == number
    }
}

static SHADERS: Mutex<ShaderRegistry> = Mutex::new(ShaderRegistry {
    programs: std::collections::BTreeMap::new(),
    stamps: std::collections::BTreeMap::new(),
});

/// Shader objects created so far (`sceAgcCreateShader`): caches of decoded
/// programs stay valid while it is unchanged.
static REGISTRATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bumped after each insert into SHADERS: the recording threads' copies of
/// instance-offset slots (`instance_offset_slot`) hold while it is unchanged.
static SHADERS_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The direct store uses shader identities from registration even when the stage 1 observer is off.
fn native_shader_stamps_requested() -> bool {
    static REQUESTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REQUESTED.get_or_init(|| std::env::var_os("DS_NATIVE_STORE").is_some_and(|path| !path.is_empty()))
}

use crate::gpu::native_observe as publish_obs;
use crate::gpu::native_observe::code::{disposition as shader_disposition, publication};

// Advanced only while the existing SHADERS guard is held. REGISTRATIONS
// is allocated before the guard and can disagree with the insert order.
static OBS_SHADER_INSERT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn observe_shader_create_gap(reason: u64, base: u64, bytes: u64, create: &[u64]) {
    let id = publish_obs::emit_history(publish_obs::Tag::Gap, 0, [
        reason, publish_obs::U, publish_obs::code::kind::HOST_HELPER, publish_obs::U, publish_obs::U, base, bytes, publish_obs::U,
    ]);
    if id != 0 {
        publish_obs::words(id, publication::SHADER_CREATE, create);
    }
}

/// Code size of the program at `addr` (from its shader object), if known.
pub fn shader_code_size(addr: u64) -> Option<usize> {
    SHADERS.lock().programs.get(&addr).map(|entry| entry.size).filter(|&n| n > 0 && n < 1 << 20)
}

/// Test tool (the saved-frame census): registers a shader object read back from a save, whose header is already
/// relocated (the title's own `sceAgcCreateShader` ran before the save), so program sizes are known as in the game.
/// Stores the checked graphics record with the registry entry. Returns the program address.
pub(crate) fn register_saved_shader(h: u64, code: u64) -> Result<u64, &'static str> {
    use crate::gpu::native_pass::direct::capture::StageRegistrationCapture;
    use shader::*;
    unsafe {
        if rd32(h) != MAGIC || rd32(h + 4) != VERSION {
            return Err("header_magic");
        }
        let stage = *((h + TYPE) as *const u8);
        let lo_reg = program_register(stage).ok_or("stage_without_program_register")?;
        let regs = rd64(h + SH_REGS);
        let n = *((h + NUM_SH) as *const u8) as u64;
        for i in 0..n.saturating_sub(1) {
            let e = regs + 8 * i;
            if rd32(e) == lo_reg {
                let addr = ((rd32(e + 4) as u64) << 8) | (((rd32(e + 12) & 0xFF) as u64) << 40);
                let code_bytes = u64::from(rd32(h + SHADER_SIZE));
                let size = (code + code_bytes).saturating_sub(addr);
                let capture_graphics = matches!(stage, 1 | 2 | 6);
                let graphics = capture_graphics.then(|| StageRegistrationCapture::at_registration(addr, stage, h));
                let next_registration = || REGISTRATIONS.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
                // Match the game path: take the snapshot before locking and number graphics records in publication order.
                let prior_number = (!capture_graphics).then(next_registration);
                let mut shaders = SHADERS.lock();
                let number = prior_number.unwrap_or_else(next_registration);
                shaders.programs.insert(addr, ShaderRegistration {
                    size: size as usize, instance_slot: instance_offset_slot_of(h, stage), capture_stamp: false,
                    graphics: graphics.map(|capture| capture.and_then(|stage| stage.publish(number))), number,
                });
                if !capture_graphics {
                    drop(shaders);
                }
                SHADERS_GEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                return Ok(addr);
            }
        }
        Err("program_register_pair_missing")
    }
}

/// User-data slot (counted from the stage's first user SGPR) in which the
/// program at `addr` expects a draw's start instance, if it has one.
pub fn instance_offset_slot(addr: u64) -> Option<u32> {
    // From this thread's copy: indirect draws ask for every draw, and the
    // registry's lock is shared by all recording threads. Consecutive draws
    // mostly keep their shader: the last answer is checked first (the map
    // lookup was ~10% of the graphics CP's busy time at a vista).
    thread_local! {
        static LAST: std::cell::Cell<(u64, u64, Option<u32>)> = const { std::cell::Cell::new((u64::MAX, u64::MAX, None)) };
        static MEMO: std::cell::RefCell<(u64, crate::gpu::fx::Map<u64, Option<u32>>)> = std::cell::RefCell::new((u64::MAX, Default::default()));
    }
    let g = SHADERS_GEN.load(std::sync::atomic::Ordering::Acquire);
    let (lg, la, lv) = LAST.get();
    if lg == g && la == addr && crate::gpu::tune::plan_fast() {
        return lv;
    }
    let v = MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.0 != g {
            m.0 = g;
            m.1.clear();
        }
        if let Some(&v) = m.1.get(&addr) {
            return v;
        }
        let v = SHADERS.lock().programs.get(&addr).and_then(|entry| entry.instance_slot).map(u32::from);
        m.1.insert(addr, v);
        v
    });
    LAST.set((g, addr, v));
    v
}

/// How many shader objects have been created (changes with every creation).
pub fn shader_registrations() -> u64 {
    REGISTRATIONS.load(std::sync::atomic::Ordering::Acquire)
}

/// The registration number of the shader object whose program is at `addr`.
pub fn shader_registration(addr: u64) -> Option<u64> {
    SHADERS.lock().programs.get(&addr).map(|entry| entry.number)
}

/// Return the immutable object published for the selection reaching the draw.
pub(crate) fn graphics_registration(
    program: u64, number: u64,
) -> Result<crate::gpu::native_pass::direct::capture::CapturedStageRegistration, &'static str> {
    let registry = SHADERS.lock();
    let entry = registry.programs.get(&program).filter(|entry| entry.number == number)
        .ok_or("pgm_registration_moved")?;
    entry.graphics.clone().ok_or("stage_registration_unproven")?
}

/// The registration retains its stamp eligibility across a capture pause.
pub(crate) fn shader_registration_for_program(addr: u64) -> Option<(u64, Option<CaptureStamp>, bool)> {
    let shaders = SHADERS.lock();
    let entry = shaders.programs.get(&addr)?;
    let stamp = if entry.capture_stamp && crate::gpu::native_pass::direct::capture::enabled() {
        shaders.stamps.get(&addr).cloned()
    } else { None };
    Some((entry.number, stamp, entry.capture_stamp))
}

/// Draw-modifier bit of primitive shaders that take an instance offset in
/// a user SGPR (the modifier's layout is otherwise unknown; in this title
/// it comes with bit 2 set as well: 0x40100004 against 0x40000000).
const DRAW_MODIFIER_INSTANCE_OFFSET: u64 = 1 << 20;

/// The instance-offset slot of a primitive shader object: the last dword of
/// its user-data range. In PPSA01341 every shader with the flag has a range
/// one dword longer than its declared resources (ShaderUserData +0x2A), and
/// its code adds the low half of that SGPR to the instance id (s10 in the
/// GPU-driven static meshes' vertex shaders). On hardware an indirect draw
/// has the command processor write its start instance there
/// (START_INST_LOC), and the instance id VGPR counts from 0.
unsafe fn instance_offset_slot_of(h: u64, stage: u8) -> Option<u8> {
    use shader::*;
    let sp = unsafe { rd64(h + SPECIALS) };
    if stage != 2 || sp == 0 {
        return None;
    }
    let modifier = unsafe { rd64(sp + specials::DRAW_MODIFIER) };
    let end = unsafe { *((sp + specials::USER_DATA_RANGE + 2) as *const u16) };
    let slot = (modifier & DRAW_MODIFIER_INSTANCE_OFFSET != 0 && (1..=32).contains(&end)).then(|| (end - 1) as u8);
    static SEEN: Mutex<Option<std::collections::HashSet<(u64, Option<u8>)>>> = Mutex::new(None);
    if SEEN.lock().get_or_insert_with(Default::default).insert((modifier, slot)) {
        crate::info!("agc: primitive shaders with draw modifier {modifier:#x}: start instance in user-data slot {slot:?} (shader {h:#x})");
    }
    slot
}

pub mod shader {
    pub const MAGIC: u32 = 0x3433_3231; // "1234"
    pub const VERSION: u32 = 0x18;
    pub const USER_DATA: u64 = 0x08;
    pub const CODE: u64 = 0x10;
    pub const CX_REGS: u64 = 0x18;
    pub const SH_REGS: u64 = 0x20;
    pub const SPECIALS: u64 = 0x28;
    pub const INPUT_SEMANTICS: u64 = 0x30;
    pub const OUTPUT_SEMANTICS: u64 = 0x38;
    pub const SHADER_SIZE: u64 = 0x44;
    pub const TYPE: u64 = 0x5A;
    pub const NUM_CX: u64 = 0x5B;
    pub const NUM_SH: u64 = 0x5C;
    /// ShaderUserData: {direct_resource_offset*, sharp_resource_offset*[4], ...}.
    pub const UD_DIRECT: u64 = 0x00;
    pub const UD_SHARP: u64 = 0x08;

    /// SH register (dword index from 0xB000) holding a stage's program address (the header's stage type at `TYPE`).
    pub fn program_register(stage: u8) -> Option<u32> {
        Some(match stage {
            0 => 0x20C, // COMPUTE_PGM_LO
            1 => 0x008, // SPI_SHADER_PGM_LO_PS
            2 => 0x0C8, // SPI_SHADER_PGM_LO_ES (NGG primitive shader)
            3 => 0x148, // SPI_SHADER_PGM_LO_LS (merged LS/HS)
            6 => 0x088, // SPI_SHADER_PGM_LO_GS
            7 => 0x108, // SPI_SHADER_PGM_LO_HS
            _ => return None,
        })
    }
}

/// SH register (dword index from 0xB000) holding a stage's program address.
fn program_register(stage: u8) -> Option<u32> {
    shader::program_register(stage)
}

unsafe fn relocate(field: u64) {
    unsafe {
        let v = rd64(field);
        if v != 0 {
            wr64(field, field.wrapping_add(v));
        }
    }
}

const ERR_INVALID_SHADER_PROGRAM: i32 = 0x8A6C_0005u32 as i32;

/// `DS_SHADER_INFO=1`: logs each created shader object's header, special
/// registers, user-data layout and SH registers (interface research).
unsafe fn log_shader_info(h: u64) {
    use shader::*;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("DS_SHADER_INFO").is_some()) {
        return;
    }
    let readable = |a: u64, n: u64| a != 0 && crate::gpu::cp::guest_readable(a, n);
    let words = |a: u64, n: u64| (0..n).map(|i| format!("{:08x}", unsafe { rd32(a + 4 * i) })).collect::<Vec<_>>().join(" ");
    unsafe {
        let stage = *((h + TYPE) as *const u8);
        let mut s = format!("agc: shader info {h:#x} stage {stage} header [{}]", words(h, 0x60 / 4));
        let sp = rd64(h + SPECIALS);
        if readable(sp, 0x30) {
            s += &format!(" specials [{}]", words(sp, 0x30 / 4));
        }
        let ud = rd64(h + USER_DATA);
        if readable(ud, 0x40) {
            s += &format!(" userdata [{}]", words(ud, 0x40 / 4));
            let d = rd64(ud + UD_DIRECT);
            if readable(d, 0x40) {
                let v: Vec<String> = (0..32).map(|i| format!("{:04x}", *((d + 2 * i) as *const u16))).collect();
                s += &format!(" direct [{}]", v.join(" "));
            }
        }
        let regs = rd64(h + SH_REGS);
        let n = *((h + NUM_SH) as *const u8) as u64;
        if readable(regs, 8 * n) {
            let v: Vec<String> = (0..n).map(|i| format!("{:x}={:08x}", rd32(regs + 8 * i), rd32(regs + 8 * i + 4))).collect();
            s += &format!(" sh [{}]", v.join(" "));
        }
        crate::info!("{s}");
    }
}

/// ShaderSpecialRegs (0x30 bytes): {ge_cntl, vgt_shader_stages_en: ShaderRegister,
/// u32 dispatch_modifier, u16 user_data start/end, u64 draw_modifier,
/// vgt_gs_out_prim_type, ge_user_vgpr_en: ShaderRegister}.
pub mod specials {
    pub const GE_CNTL: u64 = 0x00;
    pub const VGT_SHADER_STAGES_EN: u64 = 0x08;
    pub const DISPATCH_MODIFIER: u64 = 0x10;
    pub const USER_DATA_RANGE: u64 = 0x14;
    pub const DRAW_MODIFIER: u64 = 0x18;
    pub const VGT_GS_OUT_PRIM_TYPE: u64 = 0x20;
    pub const GE_USER_VGPR_EN: u64 = 0x28;
}

const REG_SPI_PS_INPUT_CNTL_0: u32 = 0x191; // context 0x28644
const REG_VGT_GS_OUT_PRIM_TYPE: u32 = 0x29B; // context 0x28A6C
const REG_VGT_PRIMITIVE_TYPE: u32 = 0x242; // uconfig 0x30908

/// VGT_GS_OUT_PRIM_TYPE for a VGT_DI_PRIM_TYPE (DI_PT_*) draw primitive.
fn gs_out_prim(di_pt: u32) -> u32 {
    match di_pt {
        1 => 0,                       // points
        2 | 3 | 10 | 11 | 18 => 1,    // line types -> LINESTRIP
        7 | 17 => 3,                  // 2D rectangle / rect list -> RECTLIST
        _ => 2,                       // triangle types -> TRISTRIP
    }
}

unsafe fn copy_reg(dst: u64, src: u64) {
    unsafe { wr64(dst, rd64(src)) }
}

/// One SPI_PS_INPUT_CNTL value from a PS input semantic word and the matching
/// GS/VS output semantic word (if any). Semantic word: semantic[7:0],
/// hardware_mapping[15:8], size[19:16], f16 halves mask[21:20], flat[22],
/// linear[23], custom[24], default_value[29:28], default_value_hi[31:30].
/// Register fields: OFFSET[5:0] (bit 5 = use DEFAULT_VAL), DEFAULT_VAL[9:8],
/// FLAT_SHADE[10], FP16_INTERP_MODE[19], USE_DEFAULT_ATTR1[20],
/// DEFAULT_VAL_ATTR1[22:21], ATTR0_VALID[24], ATTR1_VALID[25].
pub(crate) fn ps_input_cntl(ps: u32, gs: Option<u32>) -> u32 {
    let flat = (ps >> 22) & 1 != 0 || (ps >> 24) & 1 != 0;
    let f16 = (ps >> 20) & 3;
    let mut v = ((ps >> 28) & 3) << 8; // DEFAULT_VAL
    match gs {
        Some(g) => v |= (g >> 8) & 0x1F,
        None => v |= 0x20,
    }
    if flat {
        v |= 1 << 10;
    }
    if f16 != 0 {
        v |= 1 << 19;
        v |= (f16 & 1) << 24 | ((f16 >> 1) & 1) << 25;
        v |= ((ps >> 30) & 3) << 21;
        // The second half falls back to its default when the producer does not
        // write it.
        let gs_f16 = gs.map(|g| (g >> 20) & 3).unwrap_or(0);
        if f16 & 2 != 0 && gs_f16 & 2 == 0 {
            v |= 1 << 20;
        }
    }
    v
}

/// The game's interpolant-mapping rule for one PS input semantic word: the first
/// GS/VS output word with the same semantic (low byte) feeds it. Shared by the
/// AGC call below and the native store build (store_id::semantic_ps_input_controls).
pub(crate) fn input_control(ps: u32, mut outputs: impl Iterator<Item = u32>) -> u32 {
    ps_input_cntl(ps, outputs.find(|&g| g & 0xFF == ps & 0xFF))
}

/// Writes SPI_PS_INPUT_CNTL_0..31 for a GS/VS -> PS pair (identity for unused slots).
unsafe fn interpolant_mapping(regs: u64, gs: u64, ps: u64) -> i32 {
    use shader::*;
    unsafe {
        let n_in = if ps != 0 { rd32(ps + 0x50) } else { 0 };
        let ins = if ps != 0 { rd64(ps + INPUT_SEMANTICS) } else { 0 };
        let n_out = if gs != 0 { *((gs + 0x56) as *const u16) as u64 } else { 0 };
        let outs = if gs != 0 { rd64(gs + OUTPUT_SEMANTICS) } else { 0 };
        for i in 0..32u32 {
            let value = if i < n_in && ins != 0 {
                input_control(rd32(ins + 4 * i as u64), (0..n_out).map(|j| rd32(outs + 4 * j)))
            } else {
                i
            };
            *((regs + 8 * i as u64) as *mut u32) = REG_SPI_PS_INPUT_CNTL_0 + i;
            *((regs + 8 * i as u64 + 4) as *mut u32) = value;
        }
    }
    0
}

sysv! {
    /// NID 23LRUSvYu1M (label "AgcInit" in public research; the plain
    /// `sceAgcInit` name does not hash to it). Called with (state, 13).
    fn ds_agc_init(state: u64, version: u32) -> i32 {
        crate::info!("agc: init(state {state:#x}, version {version})");
        0
    }
    fn sceAgcGetRegisterDefaults2(version: u32) -> u64 {
        let mut g = DEFAULTS_PTR.lock();
        if g.0 == 0 { g.0 = build_defaults(super::agc_defaults::PUBLIC, &format!("public (v{version})")); }
        g.0
    }
    fn sceAgcGetRegisterDefaults2Internal(version: u32) -> u64 {
        let mut g = DEFAULTS_PTR.lock();
        if g.1 == 0 { g.1 = build_defaults(super::agc_defaults::INTERNAL, &format!("internal (v{version})")); }
        g.1
    }
    /// Base PS5 (see sceKernelIsTrinityMode).
    fn sceAgcGetIsTrinityMode(out: *mut u8) {
        if !out.is_null() { *out = 0; }
    }

    /// Relocates a shader object in place, records its code address and rebases
    /// the program-address registers; returns the object through `out`.
    fn sceAgcCreateShader(out: *mut u64, h: u64, code: u64) -> i32 {
        use shader::*;
        let observe = diagnostic_host::admits(HleCallback::Observer(Observation::ShaderInsertRow), || {
            publish_obs::history(publish_obs::group::RESOURCES)
        });
        let failed = |stage| {
            observe_shader_create_gap(publication::SHADER_CREATE_FAILED, code, publish_obs::U, &[
                h, stage, publish_obs::U, publish_obs::U, shader_disposition::FAILED,
            ]);
        };
        if out.is_null() || h == 0 || code == 0 {
            if observe { failed(publish_obs::U); }
            return ERR_INVALID_SHADER_PROGRAM;
        }
        if rd32(h) != MAGIC || rd32(h + 4) != VERSION {
            crate::error!("agc: shader object {h:#x} has magic {:#x} version {:#x}", rd32(h), rd32(h + 4));
            if observe { failed(publish_obs::U); }
            return ERR_INVALID_SHADER_PROGRAM;
        }
        if code & 0xFF != 0 {
            crate::error!("agc: shader code {code:#x} is not 256-byte aligned");
            if observe { failed(publish_obs::U); }
            return ERR_INVALID_SHADER_PROGRAM;
        }
        use crate::gpu::native_pass::direct::{capture as a7_capture, store_client, store::startup, store_id::RegisteredStage};
        // (The capture session, proof epoch and origin book are the old core's; the stage stamp store below is shared.)
        let old_core = old_core_active();
        let capture_session = if old_core { a7_capture::registration_capture() } else { None };
        let capture = capture_session == Some(true);
        let stage = *((h + TYPE) as *const u8);
        let stamp_store = if old_core { startup::stamp_enabled() } else { native_shader_stamps_requested() };
        let native = if capture { a7_capture::registered_stage(stage, h, code, stamp_store) } else { None };
        let registered = if stamp_store && matches!(stage, 1 | 2) {
            if old_core {
                native.as_ref().and_then(a7_capture::Registration::stage)
                    .unwrap_or_else(|| store_client::read_registered_stage(h, code)).ok()
            } else {
                let mapping = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
                RegisteredStage::read(h, code, |addr, dst| crate::mem::copy_checked_diagnostic(addr, dst, mapping)).ok()
            }
        } else {
            None
        };
        for f in [USER_DATA, CX_REGS, SH_REGS, SPECIALS, INPUT_SEMANTICS, OUTPUT_SEMANTICS] {
            relocate(h + f);
        }
        let ud = rd64(h + USER_DATA);
        if ud != 0 {
            relocate(ud + UD_DIRECT);
            for i in 0..4 { relocate(ud + UD_SHARP + 8 * i); }
        }
        wr64(h + CODE, code);
        let proof_epoch = if old_core { crate::gpu::native_pass::shader_proof_epoch() } else { 0 };
        let mut programmed_addr = publish_obs::U;
        if let Some(lo_reg) = program_register(stage) {
            let regs = rd64(h + SH_REGS);
            let n = *((h + NUM_SH) as *const u8) as u64;
            let mut patched = false;
            for i in 0..n {
                let e = regs + 8 * i;
                if rd32(e) == lo_reg && i + 1 < n && rd32(e + 8) == lo_reg + 1 {
                    let lo = rd32(e + 4) as u64;
                    let hi = rd32(e + 12);
                    let addr = code + ((lo << 8) | (((hi & 0xFF) as u64) << 40));
                    *((e + 4) as *mut u32) = (addr >> 8) as u32;
                    *((e + 12) as *mut u32) = (hi & !0xFF) | ((addr >> 40) as u32 & 0xFF);
                    patched = true;
                    if observe || proof_epoch != 0 { programmed_addr = addr; }
                    break;
                }
            }
            if !patched {
                crate::error!("agc: shader {h:#x} (stage {stage}) has no program address register pair {lo_reg:#x}");
                if observe { failed(u64::from(stage)); }
                return ERR_INVALID_SHADER_PROGRAM;
            }
        }
        crate::debug!("agc: shader {h:#x} stage {stage} code {code:#x} size {:#x}", rd32(h + SHADER_SIZE));
        log_shader_info(h);
        if let Some(lo_reg) = program_register(stage) {
            // Program address as programmed (code may hold data before it).
            let regs = rd64(h + SH_REGS);
            let n = *((h + NUM_SH) as *const u8) as u64;
            for i in 0..n.saturating_sub(1) {
                let e = regs + 8 * i;
                if rd32(e) == lo_reg {
                    let addr = ((rd32(e + 4) as u64) << 8) | (((rd32(e + 12) & 0xFF) as u64) << 40);
                    let code_bytes = u64::from(rd32(h + SHADER_SIZE));
                    let size = (code + code_bytes).saturating_sub(addr);
                    // Publish the capture stamp together with the registration. Finish
                    // the snapshot before invalidating any decoded-program caches.
                    let a7 = native.map(|native| a7_capture::shader_created(addr, h, lo_reg, native));
                    if stage == 0 && capture {
                        // A compute object has no draw to carry it: its header and code are taken here.
                        a7_capture::compute_registered(addr, h, lo_reg, size as usize);
                    }
                    let store_stamp = registered.filter(|_| addr == code)
                        .and_then(|registered| store_client::check_stamp(h, addr, stage, registered));
                    let graphics = (!old_core && matches!(stage, 1 | 2 | 6))
                        .then(|| a7_capture::StageRegistrationCapture::at_registration(addr, stage, h));
                    let stamped = capture || stamp_store || graphics.is_some();
                    let next_registration = || REGISTRATIONS.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
                    // Only stamped registrations need the number assigned in publication order.
                    let prior_number = (!stamped).then(next_registration);
                    let mut shaders = SHADERS.lock();
                    let r = prior_number.unwrap_or_else(next_registration);
                    if stamp_store {
                        store_client::publish_registration(addr, r, store_stamp);
                    }
                    let previous = shaders.programs.insert(addr, ShaderRegistration {
                        size: size as usize, instance_slot: instance_offset_slot_of(h, stage), capture_stamp: a7.is_some(),
                        graphics: graphics.map(|capture| capture.and_then(|stage| stage.publish(r))), number: r,
                    });
                    if capture_session.is_some() && (capture || previous.as_ref().is_some_and(|entry| entry.capture_stamp)) {
                        use std::collections::btree_map::Entry;
                        use std::sync::atomic::Ordering::Release;
                        match (shaders.stamps.entry(addr), a7) {
                            (Entry::Occupied(mut entry), Some(program)) => {
                                let stamp = entry.get_mut();
                                stamp.number.store(r, Release);
                                stamp.program = program;
                            }
                            (Entry::Vacant(entry), Some(program)) => {
                                entry.insert(CaptureStamp {
                                    program, number: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(r)),
                                });
                            }
                            (Entry::Occupied(entry), None) => {
                                entry.remove().number.store(r, Release);
                            }
                            (Entry::Vacant(_), None) => {}
                        }
                    }
                    let commit = observe.then(|| {
                        let order = OBS_SHADER_INSERT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        (order, previous.map_or(0, |entry| entry.number))
                    });
                    if old_core {
                        crate::gpu::native_pass::record_shader_origin(addr, h);
                    }
                    if stamped {
                        SHADERS_GEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    }
                    drop(shaders);
                    if proof_epoch != 0 && addr == programmed_addr {
                        crate::gpu::native_pass::record_programmed_shader(proof_epoch, out as u64, h, code, stage, addr, r);
                    }
                    if !stamped {
                        SHADERS_GEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    }
                    if let Some((order, previous)) = commit {
                        // Registration scans for the low register alone. Require
                        // the actual relocated pair and a nonempty in-bounds range.
                        if addr == programmed_addr && addr >= code && code.checked_add(code_bytes).is_some()
                            && size != 0 && crate::gpu::cp::valid(addr, size)
                        {
                            let id = publish_obs::emit(publish_obs::Tag::Publish, 0, [
                                publication::SHADER, h, r, addr, size, u64::from(stage), code, addr - code,
                            ]);
                            if id != 0 {
                                publish_obs::words(id, publication::SHADER_INSERT, &[order, shader_disposition::COMPLETE, previous]);
                            }
                        } else {
                            observe_shader_create_gap(publication::SHADER_RANGE_INVALID, addr, size, &[
                                h, u64::from(stage), r, order, shader_disposition::COMPLETE,
                                code, previous, programmed_addr,
                            ]);
                        }
                    }
                    if old_core && matches!(stage, 0..=2)
                        && let Some(preparation) = crate::gpu::precompile::ReferenceRegistration::current()
                    {
                        if stage == 0 {
                            // The registers a legacy compute dispatch takes from the object.
                            let reg = |r: u32| (0..n).map(|k| regs + 8 * k).find(|&a| rd32(a) == r).map(|a| rd32(a + 4));
                            let sp = rd64(h + SPECIALS);
                            let modifier = if sp != 0 { rd32(sp + specials::DISPATCH_MODIFIER) } else { 0 };
                            let threads = |r: u32| reg(r).unwrap_or(1) & 0xFFFF;
                            preparation.compute(addr, reg(0x213).unwrap_or(0), [threads(0x207), threads(0x208), threads(0x209)], modifier);
                        } else {
                            preparation.graphics(addr);
                        }
                    }
                    break;
                }
            }
        } else if observe {
            observe_shader_create_gap(publication::SHADER_STAGE_UNREGISTERED, code, publish_obs::U, &[
                h, u64::from(stage), publish_obs::U, publish_obs::U, shader_disposition::COMPLETE,
            ]);
        }
        *out = h;
        0
    }

    fn sceAgcCreateInterpolantMapping(regs: u64, gs: u64, ps: u64) -> i32 {
        if regs == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        interpolant_mapping(regs, gs, ps)
    }
    /// NID dbOlWdppb4o ("CreateInterpolantMapping2" in public research); the title
    /// passes (regs, gs, ps, flag) â€” the flag's meaning is not known yet.
    fn ds_agc_create_interpolant_mapping2(regs: u64, gs: u64, ps: u64, flag: u64) -> i32 {
        if regs == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        interpolant_mapping(regs, gs, ps)
    }
    /// cx: {VGT_SHADER_STAGES_EN, VGT_GS_OUT_PRIM_TYPE}; uc: {GE_CNTL,
    /// GE_USER_VGPR_EN, VGT_PRIMITIVE_TYPE}, from the shaders' special registers.
    fn sceAgcCreatePrimState(cx: u64, uc: u64, hs: u64, gs: u64, prim: u32) -> i32 {
        use shader::SPECIALS;
        if cx == 0 && uc == 0 { return 0; }
        if gs == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        let gsp = rd64(gs + SPECIALS);
        let hsp = if hs != 0 { rd64(hs + SPECIALS) } else { 0 };
        if gsp == 0 || (hs != 0 && hsp == 0) { return ERR_INVALID_SHADER_PROGRAM; }
        if cx != 0 {
            copy_reg(cx, gsp + specials::VGT_SHADER_STAGES_EN);
            let mut stages = rd32(cx + 4);
            if hsp != 0 { stages |= rd32(hsp + specials::VGT_SHADER_STAGES_EN + 4); }
            *((cx + 4) as *mut u32) = stages;
            if stages & 0x20 != 0 {
                copy_reg(cx + 8, gsp + specials::VGT_GS_OUT_PRIM_TYPE); // real GS: its own output type
            } else if hsp != 0 {
                copy_reg(cx + 8, hsp + specials::VGT_GS_OUT_PRIM_TYPE);
            } else {
                *((cx + 8) as *mut u32) = REG_VGT_GS_OUT_PRIM_TYPE;
                *((cx + 12) as *mut u32) = gs_out_prim(prim);
            }
        }
        if uc != 0 {
            copy_reg(uc, gsp + specials::GE_CNTL);
            copy_reg(uc + 8, if hsp != 0 { hsp } else { gsp } + specials::GE_USER_VGPR_EN);
            *((uc + 16) as *mut u32) = REG_VGT_PRIMITIVE_TYPE;
            *((uc + 20) as *mut u32) = prim;
        }
        0
    }
    fn sceAgcUpdatePrimState(cx: u64, uc: u64, prim: u32) -> i32 {
        if cx != 0 && rd32(cx + 4) & 0x24 == 0 {
            let v = rd32(cx + 12);
            *((cx + 12) as *mut u32) = (v & !7) | gs_out_prim(prim);
        }
        if uc != 0 { *((uc + 20) as *mut u32) = prim; }
        0
    }
}

pub fn register(r: &mut Registry) {
    r.func_nid("libSceAgc", "23LRUSvYu1M", "agc_init (23LRUSvYu1M)", ds_agc_init as *const () as u64);
    r.func_nid("libSceAgc", "dbOlWdppb4o", "agc_create_interpolant_mapping2 (dbOlWdppb4o)", ds_agc_create_interpolant_mapping2 as *const () as u64);
    reg!(r, "libSceAgc", [
        sceAgcGetRegisterDefaults2, sceAgcGetRegisterDefaults2Internal, sceAgcGetIsTrinityMode, sceAgcCreateShader,
        sceAgcCreateInterpolantMapping, sceAgcCreatePrimState, sceAgcUpdatePrimState,
    ]);
}

#[cfg(test)]
mod stage1_registration_tests {
    use super::*;

    fn native_store_stage_key() -> u64 {
        use crate::gpu::native_pass::{direct::store_id::RegisteredStage, registered_content_for_test};
        use std::sync::atomic::Ordering::Acquire;

        #[repr(align(256))]
        struct Shader([u8; 0x200]);

        let mut shader = Shader([0; 0x200]);
        let code = shader.0.as_mut_ptr() as u64;
        let header = code + 0x100;
        let stage = 2;
        let program = shader::program_register(stage).unwrap();
        let (words, object) = shader.0.split_at_mut(0x100);
        words[..4].copy_from_slice(&0xbf81_0000u32.to_le_bytes());
        let put = |object: &mut [u8], at: usize, value: u32| {
            object[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        put(object, 0, shader::MAGIC);
        put(object, 4, shader::VERSION);
        put(object, 0x20, 0x90 - 0x20);
        put(object, 0x28, 0x60 - 0x28);
        put(object, 0x40, 0xa0);
        put(object, 0x44, 4);
        put(object, 0x58, 0x30 | u32::from(stage) << 16);
        object[0x5c] = 2;
        put(object, 0x68, 0x2d5); // VGT_SHADER_STAGES_EN.
        put(object, 0x90, program);
        put(object, 0x98, program + 1);

        let mapping = crate::mem::MAP_GEN.load(Acquire);
        let expected = RegisteredStage::read(header, code, |addr, dst| {
            crate::mem::copy_checked_diagnostic(addr, dst, mapping)
        }).expect("valid raw stage fixture").content.get();
        let mut out = 0;
        assert_eq!(unsafe { sceAgcCreateShader(&mut out, header, code) }, 0);
        assert_eq!(out, header);
        assert_eq!(registered_content_for_test(header, stage, mapping), Some(expected));
        expected
    }

    fn check_command_bytes() {
        use super::super::agc_cmd::{op, sceAgcDcbSetIndexCount};

        let mut packet = [0u32; 2];
        let start = packet.as_mut_ptr() as u64;
        let mut command_buffer = [start, start + 8, start, start + 8, 0, 0, 0];
        let cb = command_buffer.as_mut_ptr() as u64;
        assert_eq!(unsafe { sceAgcDcbSetIndexCount(cb, 17) }, start);
        assert_eq!(packet, [pm4_hdr(op::INDEX_BUFFER_SIZE, 1, false), 17]);
        assert_eq!(command_buffer[2], start + 8);
    }

    #[test]
    fn native_shader_registration_keeps_the_relocated_program_with_or_without_shadow() {
        const CHILD: &str = "DS_TEST_STAGE1_SHADER_REGISTRATION";
        if let Ok(shadow) = std::env::var(CHILD) {
            use crate::gpu::native_pass::{self, LevelError};

            assert!(crate::gpu::native_frame::selected());
            assert_eq!(native_pass::requested_at_boot(), shadow == "1");
            assert!(!native_pass::nonzero_level_at_boot());
            let refused = if shadow == "1" { LevelError::Shadow } else { LevelError::NativeFrame };
            assert_eq!(native_pass::set_level(1), Err(refused));
            assert!(!crate::gpu::tune::set_default("native_pass", 1));

            #[repr(align(256))]
            struct Code([u8; 256]);

            let code = Code([0; 256]);
            let address = code.0.as_ptr() as u64;
            for stage in [0, 1, 2] {
                let mut header = [0_u64; 14];
                let lo_reg = shader::program_register(stage).unwrap();
                header[0] = u64::from(shader::MAGIC) | u64::from(shader::VERSION) << 32;
                header[4] = 0x40; // Offset relative to the SH_REGS field, from 0x20 to 0x60.
                header[8] = 256_u64 << 32;
                header[11] = u64::from(stage) << 16 | 2 << 32;
                header[12] = u64::from(lo_reg);
                header[13] = u64::from(lo_reg + 1);

                let h = header.as_mut_ptr() as u64;
                let before = shader_registrations();
                let mut out = 0;
                assert_eq!(unsafe { sceAgcCreateShader(&mut out, h, address) }, 0);
                assert_eq!(out, h);
                assert_eq!(header[2], address);
                assert_eq!(header[4], h + 0x60);
                let programmed = (header[12] >> 32) << 8 | ((header[13] >> 32) & 0xFF) << 40;
                assert_eq!(programmed, address);
                assert_eq!(shader_code_size(address), Some(256));
                assert_eq!(shader_registration(address), Some(before + 1));
            }
            check_command_bytes();
            println!("stage-key={:016x}", native_store_stage_key());
            return;
        }

        let (_, test) = concat!(module_path!(), "::native_shader_registration_keeps_the_relocated_program_with_or_without_shadow")
            .split_once("::").unwrap();
        let mut stage_keys = Vec::new();
        for shadow in ["0", "1"] {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"])
                .env(CHILD, shadow)
                .env("DS_NATIVE_FRAME", "1")
                .env("DS_NATIVE_SHADOW", shadow)
                .env("DS_NATIVE_PASS", "0")
                .env("DS_NATIVE_PASS_HOOKS", "0")
                .env("DS_PRECOMPILE", "2")
                .env("DS_NATIVE_STORE", "registration-test")
                .env_remove("DS_SHADER_INFO")
                .output().unwrap();
            assert!(result.status.success(), "shadow={shadow}\n{}\n{}", String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr));
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(stdout.contains("1 passed"), "shadow={shadow}: child test did not run");
            stage_keys.push(stdout.lines().find_map(|line| line.split_once("stage-key=").map(|(_, key)| key))
                .expect("child did not publish a stage key").to_owned());
        }
        assert_eq!(stage_keys[0], stage_keys[1]);
    }
}

#[cfg(test)]
mod saved_graphics_registration_tests {
    use super::*;

    #[repr(align(256))]
    struct ShaderObject([u8; 0x300]);

    impl ShaderObject {
        const SEMANTIC: u32 = 0x0000_0305;

        fn new(kind: u8) -> Self {
            use shader::*;
            let mut shader = Self([0; 0x300]);
            put(&mut shader.0, 0x100, 0xbf81_0000); // The program starts after the shader's data.
            let h = shader.header();
            let lo = program_register(kind).unwrap();
            put(h, 0, MAGIC);
            put(h, 4, VERSION);
            put(h, SH_REGS as usize, 0x60 - SH_REGS as u32);
            put(h, 0x40, 0x100); // Header extent.
            put(h, SHADER_SIZE as usize, 0x200);
            h[TYPE as usize] = kind;
            h[NUM_SH as usize] = 2;
            put(h, 0x60, lo);
            put(h, 0x64, 1); // Program offset in units of 256 bytes before relocation.
            put(h, 0x68, lo + 1);
            match kind {
                1 => {
                    put(h, INPUT_SEMANTICS as usize, 0x90 - INPUT_SEMANTICS as u32);
                    put(h, 0x50, 1);
                }
                2 | 6 => {
                    put(h, OUTPUT_SEMANTICS as usize, 0x90 - OUTPUT_SEMANTICS as u32);
                    h[0x56] = 1;
                }
                _ => {}
            }
            put(h, 0x90, Self::SEMANTIC);
            shader
        }

        fn header(&mut self) -> &mut [u8] {
            &mut self.0[0x200..]
        }

        fn register_game(&mut self) -> (u64, u64, u64) {
            let code = self.0.as_mut_ptr() as u64;
            let header = self.header().as_mut_ptr() as u64;
            let program = code + 0x100;
            let mut out = 0;
            assert_eq!(unsafe { sceAgcCreateShader(&mut out, header, code) }, 0);
            assert_eq!(out, header);
            assert_eq!(shader_code_size(program), Some(0x100));
            (header, code, program)
        }
    }

    fn put(bytes: &mut [u8], offset: usize, word: u32) {
        bytes[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }

    #[test]
    fn saved_graphics_capture_matches_game_and_rejects_moved_registrations() {
        if !crate::mem::test_state::isolated_with(
            concat!(module_path!(), "::saved_graphics_capture_matches_game_and_rejects_moved_registrations"),
            &[("DS_NATIVE_FRAME", "1")],
        ) {
            return;
        }
        for kind in [1, 2, 6, 0] {
            let mut shader = ShaderObject::new(kind);
            let (header, code, program) = shader.register_game();
            let game_number = shader_registration(program).unwrap();
            let game = graphics_registration(program, game_number);

            assert_eq!(register_saved_shader(header, code), Ok(program));
            let saved_number = shader_registration(program).unwrap();
            assert!(saved_number > game_number);
            assert_eq!(shader_code_size(program), Some(0x100));
            assert_eq!(graphics_registration(program, game_number), Err("pgm_registration_moved"));
            let saved = graphics_registration(program, saved_number);
            if kind == 0 {
                assert_eq!(game, Err("stage_registration_unproven"));
                assert_eq!(saved, Err("stage_registration_unproven"));
            } else {
                let game = game.unwrap();
                let saved = saved.unwrap();
                assert_eq!(game.number, game_number);
                assert_eq!(saved.number, saved_number);
                assert_eq!(saved.stage, game.stage);
                assert_eq!(saved.stage.program, program);
                assert_eq!(saved.stage.kind, kind);
                assert_eq!(saved.stage.object, header);
                assert!(saved.stage.header.ends_with(&ShaderObject::SEMANTIC.to_le_bytes()));
            }
        }
    }

    #[test]
    fn saved_graphics_capture_refuses_a_different_program_in_the_checked_pair() {
        if !crate::mem::test_state::isolated_with(
            concat!(module_path!(), "::saved_graphics_capture_refuses_a_different_program_in_the_checked_pair"),
            &[("DS_NATIVE_FRAME", "1")],
        ) {
            return;
        }
        let mut shader = ShaderObject::new(1);
        let (header, code, _) = shader.register_game();
        let h = shader.header();
        // The first low register names `code`. Only the later, different program has a matching high register.
        h.copy_within(0x60..0x70, 0x70);
        h[shader::NUM_SH as usize] = 4;
        put(h, 0x64, (code >> 8) as u32);
        put(h, 0x68, 0);
        put(h, 0x6c, (code >> 40) as u32 & 0xff);

        assert_eq!(register_saved_shader(header, code), Ok(code));
        let number = shader_registration(code).unwrap();
        assert_eq!(graphics_registration(code, number), Err("shader_header_program_differs"));
    }
}

#[cfg(test)]
mod input_control_tests {
    use super::*;

    // SPI_PS_INPUT_CNTL register fields (PAL/Mesa register layout, as the game library's own text above `ps_input_cntl`
    // lists them): OFFSET[5:0] (bit 5 = use DEFAULT_VAL), DEFAULT_VAL[9:8], FLAT_SHADE[10], FP16_INTERP_MODE[19],
    // USE_DEFAULT_ATTR1[20], DEFAULT_VAL_ATTR1[22:21], ATTR0_VALID[24], ATTR1_VALID[25].
    const OFFSET_USE_DEFAULT: u32 = 1 << 5;
    const FLAT_SHADE: u32 = 1 << 10;
    const FP16_INTERP_MODE: u32 = 1 << 19;
    const USE_DEFAULT_ATTR1: u32 = 1 << 20;
    const ATTR0_VALID: u32 = 1 << 24;
    const ATTR1_VALID: u32 = 1 << 25;

    // The PS input semantic word (the game library's text): semantic[7:0], hardware_mapping[15:8], size[19:16], f16 halves
    // mask[21:20], flat[22], linear[23], custom[24], default_value[29:28], default_value_hi[31:30].
    fn ps_word(semantic: u32, mapping: u32, size: u32, f16: u32, flat: u32, linear: u32, custom: u32, default: u32, hi: u32) -> u32 {
        semantic | mapping << 8 | size << 16 | f16 << 20 | flat << 22 | linear << 23 | custom << 24 | default << 28 | hi << 30
    }

    // A GS/VS output semantic word: semantic[7:0], hardware_mapping[15:8] (the parameter slot), size[19:16], f16 mask[21:20].
    fn out_word(semantic: u32, param: u32, f16: u32) -> u32 {
        semantic | param << 8 | f16 << 20
    }

    /// The rule written out field by field from the layout above, for every combination.
    fn reference(ps: u32, gs: Option<u32>) -> u32 {
        let semantic_default = (ps >> 28) & 3;
        let flat = (ps >> 22) & 1 | (ps >> 24) & 1;
        let f16 = (ps >> 20) & 3;
        let mut value = semantic_default << 8;
        value |= match gs { Some(g) => (g >> 8) & 0x1f, None => OFFSET_USE_DEFAULT };
        if flat == 1 {
            value |= FLAT_SHADE;
        }
        if f16 != 0 {
            value |= FP16_INTERP_MODE;
            if f16 & 1 != 0 { value |= ATTR0_VALID; }
            if f16 & 2 != 0 { value |= ATTR1_VALID; }
            value |= ((ps >> 30) & 3) << 21;
            let produced = gs.map_or(0, |g| (g >> 20) & 3);
            if f16 & 2 != 0 && produced & 2 == 0 { value |= USE_DEFAULT_ATTR1; }
        }
        value
    }

    #[test]
    fn the_first_output_with_the_same_semantic_feeds_the_input() {
        let ps = ps_word(0x05, 0, 0, 0, 0, 0, 0, 0, 0);
        // A match at output 0.
        let outputs = [out_word(0x05, 7, 0), out_word(0x06, 8, 0), out_word(0x07, 9, 0), out_word(0x08, 10, 0)];
        assert_eq!(input_control(ps, outputs.into_iter()), 7);
        // A match at output 3 (the others differ in the low byte).
        let outputs = [out_word(0x01, 1, 0), out_word(0x02, 2, 0), out_word(0x03, 3, 0), out_word(0x05, 11, 0)];
        assert_eq!(input_control(ps, outputs.into_iter()), 11);
        // Two outputs with the same low byte: the first wins, in either order.
        let outputs = [out_word(0x01, 1, 0), out_word(0x05, 12, 0), out_word(0x05, 13, 0)];
        assert_eq!(input_control(ps, outputs.into_iter()), 12);
        let outputs = [out_word(0x05, 13, 0), out_word(0x05, 12, 0)];
        assert_eq!(input_control(ps, outputs.into_iter()), 13);
        // The match reads the low byte only: the other bits of the two words do not take part.
        let outputs = [(0xfff1_ff05 & !0xff00) | 14 << 8];
        assert_eq!(input_control(ps_word(0x05, 3, 9, 0, 0, 0, 0, 0, 0), outputs.into_iter()) & 0x1f, 14);
        // Every semantic low byte matches itself and no other.
        for semantic in 0..=0xff_u32 {
            let ps = ps_word(semantic, 0, 0, 0, 0, 0, 0, 0, 0);
            let outputs: Vec<u32> = (0..=0xff_u32).map(|s| out_word(s, s & 0x1f, 0)).collect();
            assert_eq!(input_control(ps, outputs.iter().copied()), semantic & 0x1f, "semantic {semantic:#x}");
        }
    }

    #[test]
    fn an_input_with_no_matching_output_uses_its_default() {
        // Empty output list, and an output list with no equal low byte: OFFSET[5] set, nothing else.
        for outputs in [vec![], vec![out_word(0x01, 1, 0), out_word(0x02, 2, 0), out_word(0x04, 4, 0)]] {
            assert_eq!(input_control(ps_word(0x05, 0, 0, 0, 0, 0, 0, 0, 0), outputs.iter().copied()), OFFSET_USE_DEFAULT);
            for default in 0..4 {
                let ps = ps_word(0x05, 0, 0, 0, 0, 0, 0, default, 0);
                assert_eq!(input_control(ps, outputs.iter().copied()), OFFSET_USE_DEFAULT | default << 8);
            }
        }
    }

    #[test]
    fn every_field_of_the_input_word_and_the_register_follows_the_layout() {
        let mapped = [out_word(0x05, 0, 0), out_word(0x05, 1, 1), out_word(0x05, 0x1f, 2), out_word(0x05, 0x13, 3)];
        for semantic in [0x05u32, 0xff] {
            for mapping in [0u32, 0xff] {
                for size in [0u32, 0xf] {
                    for f16 in 0..4 {
                        for flat in 0..2 {
                            for linear in 0..2 {
                                for custom in 0..2 {
                                    for default in 0..4 {
                                        for hi in 0..4 {
                                            let ps = ps_word(semantic, mapping, size, f16, flat, linear, custom, default, hi);
                                            // No output carries this semantic (or it is absent): the default path.
                                            let outputs: Vec<u32> = mapped.iter().map(|w| (w & !0xff) | ((semantic ^ 1) & 0xff)).collect();
                                            assert_eq!(input_control(ps, outputs.iter().copied()), reference(ps, None), "none {ps:#x}");
                                            // An output carries it, with every parameter slot and f16 mask.
                                            for param in 0..=0xff {
                                                for produced in 0..4 {
                                                    let out = out_word(semantic, param, produced);
                                                    let got = input_control(ps, [out].into_iter());
                                                    assert_eq!(got, reference(ps, Some(out)), "ps {ps:#x} out {out:#x}");
                                                    // OFFSET is the low five bits of the producer's hardware mapping: bit 5 never set.
                                                    assert_eq!(got & 0x3f, param & 0x1f);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fields_the_rule_does_not_read_change_nothing() {
        // hardware_mapping, size and linear of the input word, and the size and bits above bit 21 of the output word.
        let out = out_word(0x05, 9, 0);
        let base = input_control(ps_word(0x05, 0, 0, 0, 0, 0, 0, 0, 0), [out].into_iter());
        for (mapping, size, linear) in [(0xff, 0, 0), (0, 0xf, 0), (0, 0, 1), (0xab, 7, 1)] {
            assert_eq!(input_control(ps_word(0x05, mapping, size, 0, 0, linear, 0, 0, 0), [out].into_iter()), base);
        }
        for noise in [0xf_0000, 0xffc0_0000] {
            assert_eq!(input_control(ps_word(0x05, 0, 0, 0, 0, 0, 0, 0, 0), [out | noise].into_iter()), base);
        }
        // With no f16 half the producer's f16 mask and the hi default do not appear in the register.
        assert_eq!(input_control(ps_word(0x05, 0, 0, 0, 0, 0, 0, 0, 3), [out_word(0x05, 9, 3)].into_iter()), base);
    }

    #[test]
    fn the_interpolant_mapping_writes_the_rule_and_the_identity_for_unused_slots() {
        let gs_outputs = [out_word(0x01, 3, 0), out_word(0x02, 4, 0), out_word(0x03, 5, 0)];
        let ps_inputs = [ps_word(0x03, 0, 0, 0, 0, 0, 0, 0, 0), ps_word(0x09, 0, 0, 0, 0, 0, 0, 2, 0), ps_word(0x01, 0, 0, 0, 1, 0, 0, 0, 0)];
        // Header words at the offsets the call reads: n_in at +0x50, the input array at +INPUT_SEMANTICS, n_out (u16) at +0x56,
        // the output array at +OUTPUT_SEMANTICS.
        let mut gs = vec![0u64; 16];
        let mut ps = vec![0u64; 16];
        let (gs_base, ps_base) = (gs.as_mut_ptr() as u64, ps.as_mut_ptr() as u64);
        let mut regs = vec![0u64; 32];
        unsafe {
            *((gs_base + 0x56) as *mut u16) = gs_outputs.len() as u16;
            *((gs_base + shader::OUTPUT_SEMANTICS) as *mut u64) = gs_outputs.as_ptr() as u64;
            *((ps_base + 0x50) as *mut u32) = ps_inputs.len() as u32;
            *((ps_base + shader::INPUT_SEMANTICS) as *mut u64) = ps_inputs.as_ptr() as u64;
            assert_eq!(interpolant_mapping(regs.as_mut_ptr() as u64, gs_base, ps_base), 0);
        }
        for i in 0..32u32 {
            let (reg, value) = ((regs[i as usize] & 0xffff_ffff) as u32, (regs[i as usize] >> 32) as u32);
            assert_eq!(reg, REG_SPI_PS_INPUT_CNTL_0 + i);
            let expected = match i {
                0 => 5,
                1 => OFFSET_USE_DEFAULT | 2 << 8,
                2 => 3 | FLAT_SHADE,
                _ => i,
            };
            assert_eq!(value, expected, "slot {i}");
        }
        // No PS object: all 32 slots are the identity.
        let mut regs = vec![0u64; 32];
        unsafe { assert_eq!(interpolant_mapping(regs.as_mut_ptr() as u64, 0, 0), 0) };
        for i in 0..32u32 {
            assert_eq!((regs[i as usize] >> 32) as u32, i);
        }
    }
}
