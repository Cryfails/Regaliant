//! Pipeline compiles that survive the driver's crash (issue #53, 2026-12-13): an RX 6700 XT's
//! driver crashed on about one pipeline in a thousand, a null write deep in its compiler. The
//! launcher's preparation stepped over 17 such crashes (each step begun again), and the game's
//! own compiles ended the game at each new one, one session per pipeline.
//!
//! A compile runs inside `call`: its entry saves the registers the calling convention keeps and
//! notes where its stack and its own epilogue are (`Point`). When a fault inside the driver goes
//! unhandled during the compile (nothing in the driver took it at its first or its second
//! chance), whoever sees it last sends the thread back there: the runtime's host (the game's
//! debugger, `hosted`) at the second chance, or the runtime's unhandled-exception filter when
//! there is no host. `call` then returns `None` and the pipeline is left out as the crash list
//! would leave it after a restart (`store::make`). The driver's frames below are abandoned: their
//! memory leaks, and a lock one of them held would hold the next compile (the runtime then ends
//! the game after a wait, `Hooks::recovered`). Faults the driver handles itself never come here:
//! a first-chance fault only logs.

use std::cell::Cell;
use std::ffi::c_void;

/// Where a guarded call resumes after a fault nothing handled: its stack pointer after its
/// prologue and its recovery path (both written by `ds_guard_call` itself).
#[repr(C)]
pub struct Point {
    pub rsp: u64,
    pub rip: u64,
}

/// What the runtime gives: `arm` (this thread compiles inside a guarded call: the address of its
/// `Point`; false where nothing could send this thread back, as under the host when it had no slot
/// left for the thread: the call then runs unguarded and a crash in it is reported as before),
/// `disarm` (the call returned or was recovered: the exception's code and address when
/// it was recovered), `describe` (an address as module and offset) and `recovered` (a recovery
/// happened: the runtime watches the driver's next compiles).
pub struct Hooks {
    pub arm: fn(u64) -> bool,
    pub disarm: fn() -> Option<(u32, u64)>,
    pub describe: fn(u64) -> String,
    pub recovered: fn(),
}

pub static HOOKS: std::sync::OnceLock<Hooks> = std::sync::OnceLock::new();

/// Guarded calls in progress and finished (recovered ones too): the runtime's watch after a
/// recovery ends the game when calls stay in progress and none finishes for long (a lock a
/// recovered compile left held).
pub static ACTIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static DONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// This thread's `Point` while it is inside a guarded call (0: not).
    static ARMED: Cell<u64> = const { Cell::new(0) };
    /// Set by the runtime's unhandled-exception filter when it recovered this thread (no host).
    static TAKEN: Cell<Option<(u32, u64)>> = const { Cell::new(None) };
}

#[cfg(all(windows, target_arch = "x86_64"))]
std::arch::global_asm!(
    ".text",
    ".globl ds_guard_call",
    ".def ds_guard_call",
    ".scl 2",
    ".type 32",
    ".endef",
    ".p2align 4",
    "ds_guard_call:",
    ".seh_proc ds_guard_call",
    "push rbp",
    ".seh_pushreg rbp",
    "push rbx",
    ".seh_pushreg rbx",
    "push rdi",
    ".seh_pushreg rdi",
    "push rsi",
    ".seh_pushreg rsi",
    "push r12",
    ".seh_pushreg r12",
    "push r13",
    ".seh_pushreg r13",
    "push r14",
    ".seh_pushreg r14",
    "push r15",
    ".seh_pushreg r15",
    "sub rsp, 216",
    ".seh_stackalloc 216",
    "movaps xmmword ptr [rsp + 32], xmm6",
    ".seh_savexmm xmm6, 32",
    "movaps xmmword ptr [rsp + 48], xmm7",
    ".seh_savexmm xmm7, 48",
    "movaps xmmword ptr [rsp + 64], xmm8",
    ".seh_savexmm xmm8, 64",
    "movaps xmmword ptr [rsp + 80], xmm9",
    ".seh_savexmm xmm9, 80",
    "movaps xmmword ptr [rsp + 96], xmm10",
    ".seh_savexmm xmm10, 96",
    "movaps xmmword ptr [rsp + 112], xmm11",
    ".seh_savexmm xmm11, 112",
    "movaps xmmword ptr [rsp + 128], xmm12",
    ".seh_savexmm xmm12, 128",
    "movaps xmmword ptr [rsp + 144], xmm13",
    ".seh_savexmm xmm13, 144",
    "movaps xmmword ptr [rsp + 160], xmm14",
    ".seh_savexmm xmm14, 160",
    "movaps xmmword ptr [rsp + 176], xmm15",
    ".seh_savexmm xmm15, 176",
    ".seh_endprologue",
    "stmxcsr dword ptr [rsp + 192]",
    "fnstcw word ptr [rsp + 196]",
    "mov qword ptr [rcx], rsp",
    "lea rax, [rip + .Lds_guard_recover]",
    "mov qword ptr [rcx + 8], rax",
    "mov rax, rdx",
    "mov rcx, r8",
    "call rax",
    "xor eax, eax",
    ".Lds_guard_out:",
    "movaps xmm6, xmmword ptr [rsp + 32]",
    "movaps xmm7, xmmword ptr [rsp + 48]",
    "movaps xmm8, xmmword ptr [rsp + 64]",
    "movaps xmm9, xmmword ptr [rsp + 80]",
    "movaps xmm10, xmmword ptr [rsp + 96]",
    "movaps xmm11, xmmword ptr [rsp + 112]",
    "movaps xmm12, xmmword ptr [rsp + 128]",
    "movaps xmm13, xmmword ptr [rsp + 144]",
    "movaps xmm14, xmmword ptr [rsp + 160]",
    "movaps xmm15, xmmword ptr [rsp + 176]",
    "add rsp, 216",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rsi",
    "pop rdi",
    "pop rbx",
    "pop rbp",
    "ret",
    // (Entered with the stack pointer of `Point::rsp`: the floating-point state as at the entry,
    // the direction flag clear, 1 returned.)
    ".Lds_guard_recover:",
    "cld",
    "fninit",
    "fldcw word ptr [rsp + 196]",
    "ldmxcsr dword ptr [rsp + 192]",
    "mov eax, 1",
    "jmp .Lds_guard_out",
    ".seh_endproc",
);

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "C" {
    fn ds_guard_call(p: *mut Point, f: unsafe extern "C" fn(*mut c_void), data: *mut c_void) -> u32;
}

/// The closure's slot: the closure, then a panic it raised (carried across the call's frame,
/// which no unwinding may cross).
type Slot<F> = (Option<F>, Option<Box<dyn std::any::Any + Send>>);

unsafe extern "C" fn tramp<F: FnOnce()>(data: *mut c_void) {
    // SAFETY: `call` passes its own slot, alive across the call.
    let slot = unsafe { &mut *(data as *mut Slot<F>) };
    if let Some(f) = slot.0.take()
        && let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
    {
        slot.1 = Some(p);
    }
}

/// `f` inside a guarded call: `Some` of its result, or `None` when a fault inside the driver that
/// nothing handled sent the thread back (the exception's code and address then in `taken`).
/// Without the runtime's hooks, or nested, `f` runs as it is.
pub fn call<R>(f: impl FnOnce() -> R) -> Option<R> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        let Some(h) = HOOKS.get() else { return Some(f()) };
        if ARMED.with(|a| a.get()) != 0 {
            return Some(f());
        }
        let mut p = Point { rsp: 0, rip: 0 };
        let at = &mut p as *mut Point as u64;
        // (Armed only where something can send this thread back: the runtime's fault handler
        // leaves a fault in a driver alone while this thread is armed, the review of 2026-12-13.)
        if !(h.arm)(at) {
            return Some(f());
        }
        let mut out: Option<R> = None;
        let mut slot: Slot<_> = (Some(|| out = Some(f())), None);
        ARMED.with(|a| a.set(at));
        TAKEN.with(|t| t.set(None));
        ACTIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let fp = tramp_of(&slot);
        // SAFETY: the point and the slot live across the call; the trampoline matches the slot.
        let r = unsafe { ds_guard_call(&mut p, fp, &mut slot as *mut _ as *mut c_void) };
        let host = (h.disarm)();
        ARMED.with(|a| a.set(0));
        ACTIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        DONE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(panic) = slot.1.take() {
            std::panic::resume_unwind(panic);
        }
        if r != 0 {
            let t = host.or_else(|| TAKEN.with(|t| t.get()));
            TAKEN.with(|x| x.set(t));
            return None;
        }
        out
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        Some(f())
    }
}

/// The trampoline for a slot's closure type.
fn tramp_of<F: FnOnce()>(_: &Slot<F>) -> unsafe extern "C" fn(*mut c_void) {
    tramp::<F>
}

/// This thread's recovery point while it is inside a guarded call (for the runtime's
/// unhandled-exception filter, without a host).
pub fn armed() -> Option<&'static Point> {
    let a = ARMED.try_with(|a| a.get()).unwrap_or(0);
    // SAFETY: the point lives in `call`'s frame while the thread is inside it.
    (a != 0).then(|| unsafe { &*(a as *const Point) })
}

/// The runtime's filter recovered this thread from exception `code` at `addr` (no host).
pub fn note_taken(code: u32, addr: u64) {
    let _ = TAKEN.try_with(|t| t.set(Some((code, addr))));
}

/// The exception the last guarded call on this thread was recovered from.
pub fn taken() -> Option<(u32, u64)> {
    TAKEN.try_with(|t| t.get()).ok().flatten()
}

/// A test (`DS_NATIVE_SIM_DRIVER_FAULT=<n>`): pipelines whose key `n` divides fault inside a
/// system library as the driver's compile would (a write through a null pointer two calls deep
/// in ntdll, nothing there handling it), so that the recovery is met as a player's would be.
pub fn sim_fault(key: u64) {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let n = *N.get_or_init(|| std::env::var("DS_NATIVE_SIM_DRIVER_FAULT").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0));
    if n < 2 || key % n != 0 {
        return;
    }
    #[cfg(windows)]
    {
        // (RtlFillMemory through its export: ntdll's own frames, then the write at 0x8.)
        type Fill = unsafe extern "system" fn(*mut c_void, usize, u8);
        // SAFETY: ntdll is always loaded; the fill faults on purpose, inside ntdll.
        unsafe {
            let m = windows_sys::Win32::System::LibraryLoader::GetModuleHandleA(c"ntdll.dll".as_ptr() as _);
            if let Some(f) = windows_sys::Win32::System::LibraryLoader::GetProcAddress(m, c"RtlFillMemory".as_ptr() as _) {
                let fill: Fill = std::mem::transmute(f);
                fill(std::ptr::null_mut::<u8>().add(8) as *mut c_void, 64, 0);
            }
        }
    }
}
