//! Load-time code patching of guest modules.
//!
//! * `mov r64, fs:[0]` (the TCB self pointer) is rewritten in place to
//!   `mov r64, gs:[TEB.TlsSlots[slot]]`, where the slot holds the guest thread
//!   pointer. Same length, no trampolines.
//! * `mov r64, fs:[disp]` with disp != 0 jumps to a trampoline that loads the
//!   thread pointer and then the field.
//! * `syscall` becomes `ud2`, so a raw FreeBSD syscall can never reach the Windows
//!   kernel; the exception handler reports the site if one is ever executed.
//! * Any other FS-relative instruction (PS5 libc stores error codes with
//!   `mov dword ptr fs:[28h], imm32`) jumps to a generic trampoline that
//!   executes it against the guest thread pointer (`fs_trampoline`); forms
//!   that cannot be rewritten are listed at load time.
//! * Diagnostic hooks (`DS_TEXT_HOOK`): a `jmp` to a trampoline that saves the
//!   registers, calls a host function with them, replays the displaced
//!   instructions and jumps back (`hook`).
//! * Title fixes (`titlefix`): a `jmp` to a trampoline that runs inserted
//!   instructions, then the displaced ones, and jumps back (`insert`).

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};

pub(crate) mod hook_stack;

#[derive(Default, Debug)]
pub struct PatchStats {
    pub functions: usize,
    pub fs_zero: usize,
    pub fs_raw_extra: usize,
    pub fs_disp: usize,
    /// Other FS-relative instructions rewritten through generic trampolines.
    pub fs_tramp: usize,
    pub fs_unknown: Vec<(u64, String, (u64, u64))>,
    pub syscalls: Vec<u64>,
}

/// TEB offset of TlsSlots[slot] on x64.
pub fn teb_tls_slot_offset(slot: u32) -> u32 {
    0x1480 + slot * 8
}

fn gpr64_index(r: Register) -> Option<u8> {
    use Register::*;
    Some(match r {
        RAX => 0,
        RCX => 1,
        RDX => 2,
        RBX => 3,
        RSP => 4,
        RBP => 5,
        RSI => 6,
        RDI => 7,
        R8 => 8,
        R9 => 9,
        R10 => 10,
        R11 => 11,
        R12 => 12,
        R13 => 13,
        R14 => 14,
        R15 => 15,
        _ => return Option::None,
    })
}

/// Encodes `mov reg64, gs:[disp32]`.
fn enc_mov_gs(reg: u8, disp: u32) -> Vec<u8> {
    let rex = 0x48 | if reg >= 8 { 0x04 } else { 0 };
    let mut v = vec![0x65, rex, 0x8B, ((reg & 7) << 3) | 0x04, 0x25];
    v.extend_from_slice(&disp.to_le_bytes());
    v
}

/// Encodes `mov reg64, [reg64 + disp32]`.
fn enc_mov_load(reg: u8, disp: i32) -> Vec<u8> {
    let rex = 0x48 | if reg >= 8 { 0x05 } else { 0 };
    let mut v = vec![rex, 0x8B, 0x80 | ((reg & 7) << 3) | (reg & 7)];
    if reg & 7 == 4 {
        v.push(0x24);
    }
    v.extend_from_slice(&disp.to_le_bytes());
    v
}

pub(crate) fn enc_jmp(from: u64, to: u64) -> Option<[u8; 5]> {
    let rel = to as i64 - (from as i64 + 5);
    let rel32 = i32::try_from(rel).ok()?;
    let mut b = [0xE9, 0, 0, 0, 0];
    b[1..].copy_from_slice(&rel32.to_le_bytes());
    Some(b)
}

/// RBX keeps the guest register bank. RBP names the switched fiber, or zero
/// if RSP already belongs to the thread or fiber's host stack.
fn hook_stack_enter(
    a: &mut iced_x86::code_asm::CodeAssembler, entry_offset: i32, allocator: u64,
    native_gate: bool, site: Option<&hook_stack::Site>,
) -> Result<(), iced_x86::IcedError> {
    use crate::hle::libs::fiber::{OBJ_ALT_BASE, OBJ_ALT_TOP, OBJ_GUEST_RSP, hook_stack_tls};
    use iced_x86::code_asm::*;

    let tls = hook_stack_tls();
    let mut already_host = a.create_label();
    let mut ready = a.create_label();
    // Native-only hooks already tested their own gate. Shared hooks can run
    // independently of native pass, including in a prepared level-zero boot.
    if !native_gate {
        a.mov(rax, crate::gpu::native_pass::gate_address())?;
        a.test(dword_ptr(rax), crate::gpu::native_pass::ADMISSION)?;
        a.jz(already_host)?;
    }
    a.mov(rax, qword_ptr(0x58).gs())?;
    a.mov(rax, qword_ptr(rax + tls.slot))?;
    a.mov(rbp, qword_ptr(rax + tls.fiber))?;
    a.test(rbp, rbp)?;
    a.jz(ready)?;
    a.lea(rdx, ptr(rbx + entry_offset))?;
    a.cmp(rdx, qword_ptr(rax + tls.high))?;
    a.jae(already_host)?;
    a.sub(rdx, qword_ptr(rax + tls.low))?;
    a.jb(already_host)?;

    // A hook can be the first host call on a fiber, even if the lane was
    // enabled after that fiber started. Provision its stack only on demand.
    let mut allocated = a.create_label();
    a.cmp(qword_ptr(rbp + OBJ_ALT_TOP as i32), 0)?;
    a.jne(allocated)?;
    a.mov(rsi, qword_ptr(rax + tls.run_rsp))?;
    a.call(allocator)?;
    a.set_label(&mut allocated)?;

    // Use the current top, which guest_callback lowers when the host stack
    // already has suspended frames. All switch bookkeeping goes on the host.
    a.mov(rsp, qword_ptr(rbp + OBJ_ALT_TOP as i32))?;
    a.push(qword_ptr(rbp + OBJ_GUEST_RSP as i32))?;
    a.push(qword_ptr(8).gs())?;
    a.push(qword_ptr(0x10).gs())?;
    a.mov(r15, rsp)?;
    a.mov(qword_ptr(rbp + OBJ_GUEST_RSP as i32), rbx)?;
    a.lea(rcx, ptr(r15 + 24))?;
    a.mov(qword_ptr(8).gs(), rcx)?;
    a.mov(rcx, qword_ptr(rbp + OBJ_ALT_BASE as i32))?;
    a.mov(qword_ptr(0x10).gs(), rcx)?;
    if let Some(site) = site {
        hook_stack::emit(a, site)?;
    }
    a.jmp(ready)?;
    a.set_label(&mut already_host)?;
    a.xor(ebp, ebp)?;
    a.set_label(&mut ready)
}

fn hook_stack_leave(a: &mut iced_x86::code_asm::CodeAssembler) -> Result<(), iced_x86::IcedError> {
    use crate::hle::libs::fiber::OBJ_GUEST_RSP;
    use iced_x86::code_asm::*;

    let mut ready = a.create_label();
    a.test(rbp, rbp)?;
    a.jz(ready)?;
    a.mov(rsp, r15)?;
    a.pop(qword_ptr(0x10).gs())?;
    a.pop(qword_ptr(8).gs())?;
    a.pop(qword_ptr(rbp + OBJ_GUEST_RSP as i32))?;
    a.set_label(&mut ready)
}

// Cold path for a fiber's first hook. RSI points to the ds_fiber_switch
// frame suspended by sceFiberRun. Its limit and base follow the FP word.
// Borrow that thread stack solely for VirtualAlloc. No guest callback runs.
fn hook_stack_allocator(at: u64) -> Result<Vec<u8>, iced_x86::IcedError> {
    use iced_x86::code_asm::*;

    let mut a = CodeAssembler::new(64)?;
    a.mov(r12, rsp)?;
    a.mov(r13, rdx)?; // entry headroom
    a.mov(r14, qword_ptr(8).gs())?;
    a.mov(r15, qword_ptr(0x10).gs())?;
    a.mov(rsp, rsi)?;
    a.mov(rax, qword_ptr(rsi + 16))?;
    a.mov(qword_ptr(8).gs(), rax)?;
    a.mov(rax, qword_ptr(rsi + 8))?;
    a.mov(qword_ptr(0x10).gs(), rax)?;
    let state = crate::cullread::vector_state();
    crate::cullread::save_vector(&mut a, state)?;
    a.mov(rcx, rbp)?;
    a.sub(rsp, 32)?; // Win64 home space
    a.mov(rax, crate::hle::libs::fiber::allocate_host_stack as *const () as u64)?;
    a.call(rax)?;
    a.add(rsp, 32)?;
    crate::cullread::restore_vector(&mut a, state)?;
    a.mov(rax, qword_ptr(0x10).gs())?;
    a.mov(qword_ptr(rsi + 8), rax)?; // the thread stack may have grown
    a.mov(rsp, r12)?;
    a.mov(qword_ptr(8).gs(), r14)?;
    a.mov(qword_ptr(0x10).gs(), r15)?;
    a.mov(rdx, r13)?;
    a.ret()?;
    a.assemble(at)
}

pub struct Patcher<'a> {
    /// Host-writable view of the module image, indexed by module-relative vaddr.
    pub image: &'a mut [u8],
    pub base: u64,
    pub tls_slot_disp: u32,
    /// Trampoline space (absolute address + writable slice) near the module.
    pub tramp_base: u64,
    pub tramp: &'a mut [u8],
    pub tramp_used: usize,
    pub(crate) hook_allocator: Option<u64>,
    pub(crate) native_arena: Option<NativeArena>,
}

#[derive(Default)]
pub(crate) struct NativeArena {
    installed: usize,
    refused: usize,
    rejected: usize,
}

const ARENA_FULL: &str = "trampoline space exhausted";

#[derive(Clone, Copy)]
enum HookGate {
    Observe(u32),
    Word { address: u64, mask: u32 },
}

#[derive(Clone, Copy)]
pub(crate) enum GatedHandler {
    Registers(extern "sysv64" fn(*const u64, u32)),
    Arguments {
        call: extern "sysv64" fn(*const u64, u32, u32, *const [u8; 16]) -> *const u64,
        xmm: u8,
        xmm_gate: u32,
        timing_mask: u32,
    },
}

impl GatedHandler {
    fn address(self) -> u64 {
        match self {
            Self::Registers(call) => call as usize as u64,
            Self::Arguments { call, .. } => call as usize as u64,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum HookReplay {
    Plain,
    WholeSpan,
    TailCall { prefix: usize },
    StackAdjustAndLoad,
}

#[derive(Clone, Copy)]
enum Replay {
    Bytes,
    Call(u64),
    StackAdjustAndLoad(u64),
}

pub(crate) struct GatedHook {
    pub(crate) rva: u64,
    pub(crate) len: usize,
    pub(crate) handler: GatedHandler,
    pub(crate) arg: u32,
    pub(crate) gate: Option<(u64, u32)>,
    pub(crate) timing: Option<(u64, u64)>,
}

impl<'a> Patcher<'a> {
    pub(crate) fn arena_usage(&self) -> (usize, usize) {
        (self.tramp_used, self.tramp.len() - self.tramp_used)
    }

    pub(crate) fn begin_native_arena(&mut self, rejected: usize) {
        self.native_arena = Some(NativeArena { rejected, ..NativeArena::default() });
    }

    pub(crate) fn finish_native_arena(&mut self) {
        let NativeArena { installed, refused, rejected } = self.native_arena.take().unwrap_or_default();
        let (arena_used, arena_free) = self.arena_usage();
        crate::info!("NPASS ARENA installed={installed} refused={refused} rejected={rejected} arena_used={arena_used} arena_free={arena_free}");
    }

    fn trampoline_end(&self, start: usize, len: usize) -> Option<usize> {
        let aligned = start.checked_add(len)?.checked_add(15)? & !15;
        (aligned <= self.tramp.len()).then_some(aligned)
    }

    fn emit_trampoline(&mut self, code: &[u8]) -> Option<u64> {
        let next = self.trampoline_end(self.tramp_used, code.len())?;
        let at = self.tramp_base + self.tramp_used as u64;
        self.tramp[self.tramp_used..self.tramp_used + code.len()].copy_from_slice(code);
        self.tramp_used = next;
        Some(at)
    }

    fn prepare_hook_allocator(&mut self) -> Result<(), String> {
        if self.hook_allocator.is_none() {
            let at = self.tramp_base + self.tramp_used as u64;
            let code = hook_stack_allocator(at).map_err(|e| format!("assemble stack allocator: {e}"))?;
            self.hook_allocator = Some(self.emit_trampoline(&code).ok_or(ARENA_FULL)?);
        }
        Ok(())
    }

    /// Generic rewrite of an FS-relative instruction: a 5-byte `jmp` to a
    /// trampoline that loads the guest thread pointer into a scratch register
    /// the instruction does not use, executes the instruction with that
    /// register as the base (FS prefix dropped), restores the scratch register
    /// and jumps back. Flags are untouched (lea/push/pop/mov/jmp only) and the
    /// System V red zone below rsp is skipped before pushing.
    fn fs_trampoline(&mut self, ins: &Instruction) -> Result<(), String> {
        use iced_x86::{BlockEncoder, BlockEncoderOptions, Code, FlowControl, InstructionBlock, InstructionInfoFactory, MemoryOperand};
        if ins.len() < 5 {
            return Err(format!("{} bytes: too short for a jump", ins.len()));
        }
        if ins.flow_control() != FlowControl::Next {
            return Err("control-flow instruction".into());
        }
        if ins.is_ip_rel_memory_operand() {
            return Err("rip-relative".into());
        }
        let mut info = InstructionInfoFactory::new();
        let used: Vec<Register> = info.info(ins).used_registers().iter().map(|u| u.register().full_register()).collect();
        if used.contains(&Register::RSP) || ins.memory_base() == Register::RSP || ins.memory_index() == Register::RSP {
            return Err("uses rsp".into());
        }
        let candidates = [
            Register::RAX, Register::RCX, Register::RDX, Register::RBX, Register::RSI, Register::RDI, Register::R8, Register::R9,
            Register::R10, Register::R11, Register::R12, Register::R13, Register::R14, Register::R15,
        ];
        let scratch = *candidates
            .iter()
            .find(|r| !used.contains(r) && ins.memory_base().full_register() != **r && ins.memory_index().full_register() != **r)
            .ok_or("no free scratch register")?;
        let e = |r: Result<Instruction, iced_x86::IcedError>| r.map_err(|e| e.to_string());
        let mut list = vec![
            e(Instruction::with2(Code::Lea_r64_m, Register::RSP, MemoryOperand::with_base_displ(Register::RSP, -0x80)))?,
            e(Instruction::with1(Code::Push_r64, scratch))?,
            e(Instruction::with2(
                Code::Mov_r64_rm64,
                scratch,
                MemoryOperand::new(Register::None, Register::None, 1, self.tls_slot_disp as i64, 4, false, Register::GS),
            ))?,
        ];
        let mut rewritten = *ins;
        rewritten.set_segment_prefix(Register::None);
        if ins.memory_base() != Register::None {
            // tp + base first; the instruction keeps index*scale + disp.
            list.push(e(Instruction::with2(Code::Lea_r64_m, scratch, MemoryOperand::new(scratch, ins.memory_base(), 1, 0, 0, false, Register::None)))?);
        }
        if matches!(
            ins.code(),
            Code::Mov_AL_moffs8
                | Code::Mov_AX_moffs16
                | Code::Mov_EAX_moffs32
                | Code::Mov_RAX_moffs64
                | Code::Mov_moffs8_AL
                | Code::Mov_moffs16_AX
                | Code::Mov_moffs32_EAX
                | Code::Mov_moffs64_RAX
        ) {
            // moffs forms (A0-A3) cannot take a base register.
            return Err("absolute moffs form".into());
        }
        let disp = rewritten.memory_displacement64() as i64;
        if i32::try_from(disp).is_err() {
            return Err(format!("displacement {disp:#x} does not fit 32 bits"));
        }
        rewritten.set_memory_base(scratch);
        // Absolute [disp32] decodes with an 8-byte displacement size in 64-bit
        // mode; relative to a base register it is a sign-extended disp32.
        rewritten.set_memory_displ_size(if disp == 0 { 0 } else { 4 });
        list.push(rewritten);
        list.push(e(Instruction::with1(Code::Pop_r64, scratch))?);
        list.push(e(Instruction::with2(Code::Lea_r64_m, Register::RSP, MemoryOperand::with_base_displ(Register::RSP, 0x80)))?);
        list.push(e(Instruction::with_branch(Code::Jmp_rel32_64, ins.next_ip()))?);
        let at = self.tramp_base + self.tramp_used as u64;
        let enc = BlockEncoder::encode(64, InstructionBlock::new(&list, at), BlockEncoderOptions::NONE).map_err(|e| e.to_string())?;
        let t = self.emit_trampoline(&enc.code_buffer).ok_or(ARENA_FULL)?;
        debug_assert_eq!(t, at);
        let j = enc_jmp(ins.ip(), t).ok_or("trampoline out of rel32 range")?;
        let off = (ins.ip() - self.base) as usize;
        self.image[off..off + 5].copy_from_slice(&j);
        for b in &mut self.image[off + 5..off + ins.len()] {
            *b = 0xCC; // never executed: control returns to next_ip
        }
        Ok(())
    }

    fn handle_fs(&mut self, ins: &Instruction, range: (u64, u64), stats: &mut PatchStats, fmt: &mut iced_x86::FastFormatter) {
        let rel = ins.ip() - self.base;
        let off = rel as usize;
        let len = ins.len();
        let bytes = self.image[off..off + len].to_vec();
        // `mov r64, fs:[disp32]`, possibly after padding prefixes (PS5 TLS
        // relaxation emits `66 66 66 64 48 8b 04 25 ...`): the last 9 bytes.
        let tail = len.checked_sub(9).map(|p| &bytes[p..]).unwrap_or(&[]);
        let simple_abs = ins.mnemonic() == Mnemonic::Mov
            && ins.op_count() == 2
            && ins.op0_kind() == OpKind::Register
            && ins.op1_kind() == OpKind::Memory
            && ins.memory_base() == Register::None
            && ins.memory_index() == Register::None
            && gpr64_index(ins.op0_register()).is_some()
            && len >= 9
            && bytes[..len - 9].iter().all(|&b| b == 0x66)
            && tail[0] == 0x64
            && (tail[1] & 0xF8) == 0x48
            && tail[2] == 0x8B
            && (tail[3] & 0xC7) == 0x04
            && tail[4] == 0x25;
        if simple_abs {
            let reg = gpr64_index(ins.op0_register()).unwrap();
            let disp = ins.memory_displacement64();
            if disp == 0 {
                let new = enc_mov_gs(reg, self.tls_slot_disp);
                self.image[off + len - 9..off + len].copy_from_slice(&new);
                stats.fs_zero += 1;
                return;
            }
            // fs:[disp] -> trampoline: mov reg, gs:[slot]; mov reg, [reg+disp]; jmp back
            let mut code = enc_mov_gs(reg, self.tls_slot_disp);
            code.extend(enc_mov_load(reg, disp as i32));
            let jmp_pos = self.tramp_base + self.tramp_used as u64 + code.len() as u64;
            if let Some(j) = enc_jmp(jmp_pos, ins.next_ip()) {
                code.extend_from_slice(&j);
                if let Some(t) = self.emit_trampoline(&code) {
                    if let Some(j2) = enc_jmp(ins.ip(), t) {
                        self.image[off..off + 5].copy_from_slice(&j2);
                        for b in &mut self.image[off + 5..off + 9] {
                            *b = 0xCC; // never executed: control returns to next_ip
                        }
                        stats.fs_disp += 1;
                        return;
                    }
                }
            }
        }
        let mut text = String::new();
        fmt.format(ins, &mut text);
        match self.fs_trampoline(ins) {
            Ok(()) => stats.fs_tramp += 1,
            Err(why) => {
                // Not patched: usually bytes that are not instructions (decoder
                // desynchronized inside a function range). Recorded for fault diagnostics.
                stats.fs_unknown.push((rel, format!("{text} ({why})"), range));
            }
        }
    }

    /// Inline hook at module-relative `rel`: `handler(regs, arg)` runs before
    /// the instructions there, with `regs` the 16 general registers in
    /// encoding order (rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8..r15) as they
    /// were at the hook (rsp as seen by the trampoline). Flags and the SSE
    /// state (fxsave) are preserved. The displaced instructions must not be
    /// RIP-relative or branches, and no branch in the function may target their
    /// interior.
    pub fn hook(&mut self, rel: u64, ranges: &[(u64, u64)], handler: u64, arg: u32) -> Result<u64, String> {
        self.hook_inner(rel, ranges, handler, arg, None, false)
    }

    pub(crate) fn hook_native_shared(&mut self, rel: u64, ranges: &[(u64, u64)], handler: u64, arg: u32) -> Result<u64, String> {
        self.hook_inner(rel, ranges, handler, arg, None, true)
    }

    /// Observer-only hook. The zero path skips the callback and shares the
    /// original displaced instructions with the active path.
    pub(crate) fn hook_native_observe(&mut self, rel: u64, ranges: &[(u64, u64)], handler: u64, arg: u32, group: u32) -> Result<u64, String> {
        self.hook_inner(rel, ranges, handler, arg, Some(HookGate::Observe(group)), true)
    }

    fn hook_inner(&mut self, rel: u64, ranges: &[(u64, u64)], handler: u64, arg: u32, gate: Option<HookGate>, observe: bool) -> Result<u64, String> {
        let len = self.displaced_len(rel, ranges)?;
        let stack_site = if crate::gpu::native_pass::requested_at_boot() {
            self.prepare_hook_allocator()?;
            Some(hook_stack::Site::new(rel))
        } else {
            None
        };
        let tramp_at = self.tramp_base + self.tramp_used as u64;
        let code = self.hook_code(rel, len, tramp_at, handler, arg, gate, observe, None, None, stack_site.as_deref(), Replay::Bytes)?;
        let trampoline = self.divert(rel, len, &code, tramp_at)?;
        if let Some(site) = stack_site {
            hook_stack::Site::install(site);
        }
        Ok(trampoline)
    }

    /// Builds and checks the whole group before changing any site.
    pub(crate) fn hook_group(&mut self, ranges: &[(u64, u64)], sites: &[GatedHook]) -> Result<(), (u64, String)> {
        self.hook_group_with_replay(ranges, sites, |_| HookReplay::Plain)
    }

    pub(crate) fn hook_group_with_replay(
        &mut self, ranges: &[(u64, u64)], sites: &[GatedHook], mode: impl Fn(u64) -> HookReplay,
    ) -> Result<(), (u64, String)> {
        self.hook_group_impl(ranges, sites, mode, None)
    }

    /// Returns the planned destinations independently of the patched image.
    pub(crate) fn hook_group_with_targets(
        &mut self, ranges: &[(u64, u64)], sites: &[GatedHook], targets: &mut [u64],
    ) -> Result<(), (u64, String)> {
        assert_eq!(sites.len(), targets.len());
        self.hook_group_impl(ranges, sites, |_| HookReplay::Plain, Some(targets))
    }

    fn hook_group_impl(
        &mut self, ranges: &[(u64, u64)], sites: &[GatedHook], mode: impl Fn(u64) -> HookReplay,
        targets: Option<&mut [u64]>,
    ) -> Result<(), (u64, String)> {
        let result = self.install_hook_group(ranges, sites, mode, targets);
        if let Some(arena) = &mut self.native_arena {
            match &result {
                Ok(()) => arena.installed += sites.len(),
                Err((_, reason)) => {
                    // A hook group is all-or-nothing. Every physical site in
                    // it was refused, even when only the last would not fit.
                    arena.refused += sites.len();
                    if reason == ARENA_FULL {
                        for site in sites {
                            let rva = site.rva;
                            crate::warn!("NPASS READER_INSTALL label=boot group=arena rva={rva:#x} status=refused reason=\"arena full\"");
                        }
                    }
                }
            }
        }
        result
    }

    fn install_hook_group(
        &mut self, ranges: &[(u64, u64)], sites: &[GatedHook], mode: impl Fn(u64) -> HookReplay,
        mut targets: Option<&mut [u64]>,
    ) -> Result<(), (u64, String)> {
        let Some(first) = sites.first() else { return Ok(()) };
        self.prepare_hook_allocator().map_err(|e| (first.rva, e))?;
        let mut used = self.tramp_used;
        let mut prepared = Vec::with_capacity(sites.len());
        for (index, site) in sites.iter().enumerate() {
            let fault = |e: String| (site.rva, e);
            let (patch, replay) = self.check_hook_replay(site, ranges, mode(site.rva)).map_err(fault)?;
            if sites[..index].iter().any(|other| {
                other.rva < site.rva + site.len as u64 && site.rva < other.rva + other.len as u64
            }) {
                return Err(fault("hook spans overlap".into()));
            }
            let tramp_at = self.tramp_base + used as u64;
            if let Some(targets) = targets.as_deref_mut() { targets[index] = tramp_at; }
            if enc_jmp(self.base + patch, tramp_at).is_none() {
                return Err(fault("trampoline out of rel32 range".into()));
            }
            let gate = site.gate.map(|(address, mask)| HookGate::Word { address, mask });
            let stack_site = crate::gpu::native_pass::requested_at_boot().then(|| hook_stack::Site::new(site.rva));
            let code = self.hook_code(site.rva, site.len, tramp_at, site.handler.address(), site.arg, gate, true, site.timing,
                match site.handler {
                    GatedHandler::Registers(_) => None,
                    GatedHandler::Arguments { xmm, xmm_gate, timing_mask, .. } => Some((xmm, xmm_gate, timing_mask)),
                }, stack_site.as_deref(), replay)
                .map_err(fault)?;
            used = self.trampoline_end(used, code.len()).ok_or_else(|| fault(ARENA_FULL.into()))?;
            let call = matches!(replay, Replay::Call(_));
            let patch_len = site.len - (patch - site.rva) as usize;
            prepared.push((site.rva, patch, patch_len, call, tramp_at, code, stack_site));
        }
        for (rva, patch, len, call, tramp_at, code, stack_site) in prepared {
            self.divert(patch, len, &code, tramp_at).map_err(|e| (rva, e))?;
            if call { self.image[patch as usize] = 0xe8; }
            if let Some(site) = stack_site {
                hook_stack::Site::install(site);
            }
        }
        Ok(())
    }

    fn hook_code(&self, rel: u64, len: usize, tramp_at: u64, handler: u64, arg: u32, gate: Option<HookGate>, observe: bool, timing: Option<(u64, u64)>, arguments: Option<(u8, u32, u32)>, stack_site: Option<&hook_stack::Site>, replay_code: Replay) -> Result<Vec<u8>, String> {
        use iced_x86::code_asm::*;
        let at = self.base + rel;
        let back = at + len as u64;
        if arguments.is_some() && !matches!(gate, Some(HookGate::Word { .. })) {
            return Err("argument view requires a word gate".into());
        }
        let frame = if arguments.is_some() { 0x88 } else { 0x80 };
        let asm = || -> Result<Vec<u8>, IcedError> {
            let mut a = CodeAssembler::new(64)?;
            a.lea(rsp, ptr(rsp - frame))?; // System V red zone, then the optional gate spill
            let mut disabled = a.create_label();
            let mut replay = a.create_label();
            if let Some(gate) = gate {
                use crate::gpu::native_observe as obs;
                let (address, mask) = match gate {
                    HookGate::Observe(group) => (obs::group_word(), group),
                    HookGate::Word { address, mask } => (address, mask),
                };
                a.pushfq()?;
                a.push(rax)?;
                a.mov(rax, address)?;
                a.mov(eax, dword_ptr(rax))?;
                a.test(eax, mask)?;
                a.jz(disabled)?;
                if matches!(gate, HookGate::Observe(group) if group & (obs::group::HISTORY | obs::group::RESOURCES) != 0) {
                    let mut ready = a.create_label();
                    a.test(eax, obs::ISOLATED)?;
                    a.jz(ready)?;
                    a.mov(rax, obs::capture_word())?;
                    a.cmp(dword_ptr(rax), 0)?;
                    a.jz(disabled)?;
                    a.set_label(&mut ready)?;
                } else if matches!(gate, HookGate::Observe(_)) {
                    a.mov(rax, obs::capture_word())?;
                    a.cmp(dword_ptr(rax), 0)?;
                    a.jz(disabled)?;
                }
                if arguments.is_some() {
                    a.mov(dword_ptr(rsp + 16), eax)?;
                }
                a.pop(rax)?;
                a.popfq()?;
            }
            for r in [r15, r14, r13, r12, r11, r10, r9, r8, rdi, rsi, rbp, rsp, rbx, rdx, rcx, rax] {
                a.push(r)?;
            }
            a.pushfq()?;
            a.mov(rbx, rsp)?;
            // Both stack moves and the TEB updates are outside diversion timing.
            if let Some(allocator) = self.hook_allocator {
                hook_stack_enter(&mut a, frame + 17 * 8, allocator,
                    matches!(gate, Some(HookGate::Word { .. })), stack_site)?;
            }
            if arguments.is_some() {
                a.mov(r12d, dword_ptr(rbx + 17 * 8))?;
            }
            let state = if observe { crate::cullread::vector_state() } else { None };
            if let Some((epoch, totals)) = timing {
                // Guest GPRs and flags are already saved. The handler
                // preserves r13 and r14 under the System V ABI.
                let mut inactive = a.create_label();
                if let Some((_, _, mask)) = arguments {
                    a.xor(r13d, r13d)?;
                    a.test(r12d, mask)?;
                    a.jz(inactive)?;
                }
                a.mov(rax, epoch)?;
                a.mov(r13, qword_ptr(rax))?;
                a.test(r13, r13)?;
                a.jle(inactive)?;
                if arguments.is_some() {
                    a.mov(r11, totals)?;
                    a.lock().inc(qword_ptr(r11 + 24))?;
                }
                a.lfence()?;
                a.rdtsc()?;
                a.lfence()?;
                a.shl(rdx, 32)?;
                a.or(rax, rdx)?;
                a.mov(r14, rax)?;
                a.set_label(&mut inactive)?;
            }
            crate::cullread::save_vector(&mut a, state)?;
            a.lea(rdi, ptr(rbx + 8))?;
            a.mov(esi, arg)?;
            if let Some((mask, capture, _)) = arguments {
                a.mov(edx, r12d)?;
                a.xor(ecx, ecx)?;
                if mask != 0 {
                    let mut call = a.create_label();
                    a.sub(rsp, 8 * 16)?;
                    a.test(r12d, capture)?;
                    a.jz(call)?;
                    for (i, reg) in [xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7].into_iter().enumerate() {
                        if mask & (1 << i) != 0 {
                            a.movdqu(ptr(rsp + (i * 16) as i32), reg)?;
                        }
                    }
                    a.mov(rcx, rsp)?;
                    a.set_label(&mut call)?;
                }
            }
            a.mov(rax, handler)?;
            a.call(rax)?;
            if arguments.is_some() && timing.is_some() {
                a.mov(r12, rax)?;
            }
            if arguments.is_some_and(|(mask, _, _)| mask != 0) {
                a.add(rsp, 8 * 16)?;
            }
            crate::cullread::restore_vector(&mut a, state)?;
            if let Some((epoch, totals)) = timing {
                let mut inactive = a.create_label();
                let mut maximum = a.create_label();
                let mut recorded = a.create_label();
                a.test(r13, r13)?;
                a.jle(inactive)?;
                a.lfence()?;
                a.rdtsc()?;
                a.lfence()?;
                a.shl(rdx, 32)?;
                a.or(rax, rdx)?;
                a.sub(rax, r14)?;
                a.jb(inactive)?;
                a.mov(r10, epoch)?;
                a.cmp(r13, qword_ptr(r10))?;
                a.jne(inactive)?;
                a.mov(r11, totals)?;
                if arguments.is_none() {
                    a.lock().inc(qword_ptr(r11))?;
                }
                a.lock().add(qword_ptr(r11 + 8), rax)?;
                if arguments.is_some() {
                    let mut no_thread = a.create_label();
                    a.test(r12, r12)?;
                    a.jz(no_thread)?;
                    a.lock().add(qword_ptr(r12), rax)?;
                    a.set_label(&mut no_thread)?;
                }
                a.mov(rdx, rax)?;
                a.mov(rax, qword_ptr(r11 + 16))?;
                a.set_label(&mut maximum)?;
                a.cmp(rdx, rax)?;
                if arguments.is_some() {
                    a.jbe(recorded)?;
                } else {
                    a.jbe(inactive)?;
                }
                a.lock().cmpxchg(qword_ptr(r11 + 16), rdx)?;
                a.jne(maximum)?;
                if arguments.is_some() {
                    a.set_label(&mut recorded)?;
                    a.lock().inc(qword_ptr(r11))?;
                }
                a.set_label(&mut inactive)?;
            }
            if self.hook_allocator.is_some() {
                hook_stack_leave(&mut a)?;
            }
            a.mov(rsp, rbx)?;
            a.popfq()?;
            for r in [rax, rcx, rdx, rbx] {
                a.pop(r)?;
            }
            a.lea(rsp, ptr(rsp + 8))?; // saved rsp
            for r in [rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15] {
                a.pop(r)?;
            }
            a.lea(rsp, ptr(rsp + frame))?;
            if gate.is_some() {
                a.jmp(replay)?;
                a.set_label(&mut disabled)?;
                a.pop(rax)?;
                a.popfq()?;
                a.lea(rsp, ptr(rsp + frame))?;
                a.set_label(&mut replay)?;
            }
            let start = rel as usize;
            match replay_code {
                Replay::Bytes => {
                    a.db(&self.image[start..start + len])?;
                    a.jmp(back)?;
                }
                // The original call instruction now targets this diversion.
                // Keep the exact title return address, including on its shadow stack.
                Replay::Call(target) => a.jmp(target)?,
                Replay::StackAdjustAndLoad(address) => {
                    a.db(&self.image[start..start + 4])?;
                    // MOV RAX, moffs64 reads the same qword without changing flags.
                    a.db(&[0x48, 0xa1])?;
                    a.db(&address.to_le_bytes())?;
                    a.jmp(back)?;
                }
            }
            a.assemble(tramp_at)
        };
        asm().map_err(|e| format!("assemble: {e}"))
    }

    /// Inline insertion at module-relative `rel`: `code` (machine code that
    /// does not depend on its address) runs before the instructions there,
    /// which follow it in a trampoline. The constraints of `hook` apply;
    /// `code` must leave the registers and the stack as it found them, and
    /// may change flags only where the displaced instructions set them
    /// before any use.
    pub fn insert(&mut self, rel: u64, ranges: &[(u64, u64)], code: &[u8]) -> Result<u64, String> {
        use iced_x86::code_asm::*;
        let len = self.displaced_len(rel, ranges)?;
        let at = self.base + rel;
        let tramp_at = self.tramp_base + self.tramp_used as u64;
        let start = rel as usize;
        let asm = || -> Result<Vec<u8>, IcedError> {
            let mut a = CodeAssembler::new(64)?;
            a.db(code)?;
            a.db(&self.image[start..start + len])?;
            a.jmp(at + len as u64)?;
            a.assemble(tramp_at)
        };
        let bytes = asm().map_err(|e| format!("assemble: {e}"))?;
        self.divert(rel, len, &bytes, tramp_at)
    }

    /// Checks a required hook span before any diversion is emitted.
    pub(crate) fn preflight_hook_span(
        &self, rel: u64, expected_len: usize, ranges: &[(u64, u64)],
    ) -> Result<(), String> {
        let len = self.displaced_len(rel, ranges)?;
        if len != expected_len {
            return Err(format!("expected {expected_len} displaced bytes, found {len}"));
        }
        if enc_jmp(self.base + rel, self.tramp_base + self.tramp_used as u64).is_none() {
            return Err("trampoline out of rel32 range".into());
        }
        Ok(())
    }

    fn check_hook_replay(
        &self, site: &GatedHook, ranges: &[(u64, u64)], mode: HookReplay,
    ) -> Result<(u64, Replay), String> {
        if matches!(mode, HookReplay::Plain) {
            self.preflight_hook_span(site.rva, site.len, ranges)?;
            return Ok((site.rva, Replay::Bytes));
        }
        use iced_x86::{Mnemonic, OpKind, Register};

        let instructions = self.displaced(site.rva, ranges, site.len)?;
        if instructions.iter().map(|i| i.len()).sum::<usize>() != site.len {
            return Err("hook span ends within an instruction".into());
        }
        let plain = |i: &Instruction| !i.is_invalid() && !i.is_ip_rel_memory_operand() && i.flow_control() == FlowControl::Next;
        let result = match mode {
            HookReplay::WholeSpan if instructions.iter().all(plain) => (site.rva, Replay::Bytes),
            HookReplay::TailCall { prefix } if site.len == prefix + 5 => {
                let (call, before) = instructions.split_last().ok_or("missing near call")?;
                if !before.iter().all(plain) || call.mnemonic() != Mnemonic::Call
                    || call.op0_kind() != OpKind::NearBranch64 || call.len() != 5
                {
                    return Err("expected straight instructions and a final near call".into());
                }
                (site.rva + prefix as u64, Replay::Call(call.near_branch_target()))
            }
            HookReplay::StackAdjustAndLoad => {
                let [add, load] = instructions.as_slice() else { return Err("expected stack adjustment and load".into()); };
                if add.len() != 4 || add.mnemonic() != Mnemonic::Add || add.op0_register() != Register::RSP
                    || load.mnemonic() != Mnemonic::Mov || load.op0_register() != Register::RAX
                    || !load.is_ip_rel_memory_operand()
                {
                    return Err("expected stack adjustment and RIP-relative qword load".into());
                }
                (site.rva, Replay::StackAdjustAndLoad(load.ip_rel_memory_address()))
            }
            _ => return Err("instructions unsuitable for the declared hook replay".into()),
        };
        Ok(result)
    }

    /// The module image as patched so far (module-relative).
    pub fn image_view(&self) -> &[u8] {
        self.image
    }

    /// Replaces the instruction at module-relative `rel` with `code`
    /// (position-independent): a jump to a trampoline that runs `code`, then
    /// the other instructions the jump displaces, and jumps back. The
    /// constraints of `insert` apply.
    pub fn replace(&mut self, rel: u64, ranges: &[(u64, u64)], code: &[u8]) -> Result<u64, String> {
        use iced_x86::code_asm::*;
        let len = self.displaced_len(rel, ranges)?;
        let first = {
            let mut d = Decoder::with_ip(64, &self.image[rel as usize..], self.base + rel, DecoderOptions::NONE);
            d.decode().len()
        };
        let at = self.base + rel;
        let tramp_at = self.tramp_base + self.tramp_used as u64;
        let start = rel as usize;
        let asm = || -> Result<Vec<u8>, IcedError> {
            let mut a = CodeAssembler::new(64)?;
            a.db(code)?;
            a.db(&self.image[start + first..start + len])?;
            a.jmp(at + len as u64)?;
            a.assemble(tramp_at)
        };
        let bytes = asm().map_err(|e| format!("assemble: {e}"))?;
        self.divert(rel, len, &bytes, tramp_at)
    }

    /// Emits trampoline `bytes` (assembled for `tramp_at`, the next free
    /// trampoline address) and replaces the `len` bytes at `rel` with a jump
    /// to it, padded with nops.
    fn divert(&mut self, rel: u64, len: usize, bytes: &[u8], tramp_at: u64) -> Result<u64, String> {
        let j = enc_jmp(self.base + rel, tramp_at).ok_or("trampoline out of rel32 range")?;
        let t = self.emit_trampoline(bytes).ok_or(ARENA_FULL)?;
        debug_assert_eq!(t, tramp_at);
        let off = rel as usize;
        self.image[off..off + 5].copy_from_slice(&j);
        for b in &mut self.image[off + 5..off + len] {
            *b = 0x90;
        }
        Ok(t)
    }

    /// The length of the instructions at module-relative `rel` that a 5-byte
    /// jump displaces. They must not be RIP-relative or branches, and no
    /// branch in the function may target their interior.
    fn displaced_len(&self, rel: u64, ranges: &[(u64, u64)]) -> Result<usize, String> {
        let displaced = self.displaced(rel, ranges, 5)?;
        if displaced.iter().any(|i| i.is_ip_rel_memory_operand() || i.flow_control() != FlowControl::Next) {
            return Err("displaced instructions are RIP-relative or change control flow".into());
        }
        Ok(displaced.iter().map(|i| i.len()).sum())
    }

    fn displaced(&self, rel: u64, ranges: &[(u64, u64)], minimum: usize) -> Result<Vec<Instruction>, String> {
        let &(fstart, fend) = ranges.iter().find(|r| r.0 <= rel && rel < r.1).ok_or("not inside a known function")?;
        let code = &self.image[fstart as usize..fend as usize];
        let mut targets = Vec::new();
        let mut displaced: Vec<Instruction> = Vec::new();
        let mut dec = Decoder::with_ip(64, code, self.base + fstart, DecoderOptions::NONE);
        let mut ins = Instruction::default();
        let at = self.base + rel;
        while dec.can_decode() {
            dec.decode_out(&mut ins);
            if matches!(ins.flow_control(), FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch) && ins.op0_kind() == OpKind::NearBranch64 {
                targets.push(ins.near_branch64());
            }
            if ins.ip() >= at && displaced.iter().map(|i| i.len()).sum::<usize>() < minimum {
                displaced.push(ins);
            }
        }
        let len: usize = displaced.iter().map(|i| i.len()).sum();
        if displaced.first().map(|i| i.ip()) != Some(at) || len < minimum {
            return Err("not an instruction boundary (or function too short)".into());
        }
        if targets.iter().any(|&t| t > at && t < at + len as u64) {
            return Err("a branch targets the patched bytes".into());
        }
        Ok(displaced)
    }

    /// Decodes each function range and applies patches. `ranges` are module-relative.
    pub fn patch_functions(&mut self, ranges: &[(u64, u64)], stats: &mut PatchStats) {
        let mut fmt = iced_x86::FastFormatter::new();
        let mut ins = Instruction::default();
        for &(start, end) in ranges {
            if end as usize > self.image.len() || start >= end {
                continue;
            }
            stats.functions += 1;
            let code = self.image[start as usize..end as usize].to_vec();
            let mut dec = Decoder::with_ip(64, &code, self.base + start, DecoderOptions::NONE);
            let mut fs_sites = Vec::new();
            let mut sys_sites = Vec::new();
            while dec.can_decode() {
                dec.decode_out(&mut ins);
                if ins.is_invalid() {
                    continue;
                }
                if ins.segment_prefix() == Register::FS || (ins.op_count() > 0 && has_fs_mem(&ins)) {
                    fs_sites.push(ins);
                } else if ins.mnemonic() == Mnemonic::Syscall {
                    sys_sites.push(ins.ip() - self.base);
                }
            }
            for s in fs_sites {
                self.handle_fs(&s, (start, end), stats, &mut fmt);
            }
            for rel in sys_sites {
                let off = rel as usize;
                self.image[off] = 0x0F;
                self.image[off + 1] = 0x0B;
                stats.syscalls.push(rel);
            }
        }
    }

    /// Byte-pattern pass for `mov r64, fs:[0]` outside FDE-described code.
    pub fn patch_raw_fs_zero(&mut self, code_end: u64, stats: &mut PatchStats) {
        let n = (code_end as usize).min(self.image.len());
        let mut i = 0usize;
        while i + 9 <= n {
            let b = &self.image[i..i + 9];
            if b[0] == 0x64
                && (b[1] == 0x48 || b[1] == 0x4C)
                && b[2] == 0x8B
                && (b[3] & 0xC7) == 0x04
                && b[4] == 0x25
                && b[5..9] == [0, 0, 0, 0]
            {
                let reg = ((b[3] >> 3) & 7) | if b[1] == 0x4C { 8 } else { 0 };
                let new = enc_mov_gs(reg, self.tls_slot_disp);
                self.image[i..i + 9].copy_from_slice(&new);
                stats.fs_raw_extra += 1;
                i += 9;
            } else {
                i += 1;
            }
        }
    }
}

fn has_fs_mem(ins: &Instruction) -> bool {
    (0..ins.op_count()).any(|i| ins.op_kind(i) == OpKind::Memory) && ins.memory_segment() == Register::FS
}

/// Debug aid: disassembles a function range around `site` (module-relative).
pub fn dump_around(base: u64, range: (u64, u64), site: u64) {
    let code = unsafe { std::slice::from_raw_parts((base + range.0) as *const u8, (range.1 - range.0) as usize) };
    let mut dec = Decoder::with_ip(64, code, base + range.0, DecoderOptions::NONE);
    let mut fmt = iced_x86::FastFormatter::new();
    let mut ins = Instruction::default();
    let mut out = String::new();
    while dec.can_decode() {
        dec.decode_out(&mut ins);
        let rel = ins.ip() - base;
        if rel + 96 >= site && rel <= site + 32 {
            let mut t = String::new();
            fmt.format(&ins, &mut t);
            let off = (ins.ip() - base - range.0) as usize;
            let bytes: String = code[off..off + ins.len()].iter().map(|b| format!("{b:02x}")).collect();
            out.push_str(&format!("    {:#x}: {:<24} {}\n", rel, bytes, t));
        }
    }
    crate::info!("function {:#x}..{:#x} around {:#x}:\n{}", range.0, range.1, site, out);
}

#[cfg(test)]
mod native_pass_diversion_tests {
    use super::*;

    #[test]
    fn relocated_round_10_call_and_rip_load_keep_the_title_result() {
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        static GATE: AtomicU32 = AtomicU32::new(0);
        static HITS: AtomicU32 = AtomicU32::new(0);
        extern "sysv64" fn observe(_: *const u64, _: u32) { HITS.fetch_add(1, Relaxed); }

        struct Allocation(*mut core::ffi::c_void);
        impl Drop for Allocation {
            fn drop(&mut self) { unsafe { VirtualFree(self.0, 0, MEM_RELEASE); } }
        }
        let code = Allocation(unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) });
        assert!(!code.0.is_null());
        let base = code.0 as u64;
        let memory = unsafe { std::slice::from_raw_parts_mut(code.0.cast::<u8>(), 4096) };
        let (image, tramp) = memory.split_at_mut(128);
        // Four bytes of stack setup, three of argument setup, then CALL.
        // The callee returns the return address the title actually pushed.
        image[..17].copy_from_slice(&[0x48, 0x83, 0xec, 8, 0x48, 0x89, 0xf7,
            0xe8, 20, 0, 0, 0, 0x48, 0x83, 0xc4, 8, 0xc3]);
        image[32..37].copy_from_slice(&[0x48, 0x8b, 0x04, 0x24, 0xc3]);
        // This load follows a stack adjustment, like the order signal tap.
        image[48..64].copy_from_slice(&[0x48, 0x83, 0xec, 16, 0x48, 0x83, 0xc4, 16,
            0x48, 0x8b, 0x05, 17, 0, 0, 0, 0xc3]);
        image[80..88].copy_from_slice(&0xa112feedu64.to_le_bytes());
        let mut patcher = Patcher {
            image, base, tls_slot_disp: 0, tramp_base: base + 128,
            tramp, tramp_used: 0, hook_allocator: None, native_arena: None,
        };
        let spec = |rva, len| GatedHook {
            rva, len, handler: GatedHandler::Registers(observe), arg: 0,
            gate: Some((GATE.as_ptr() as u64, 1)), timing: None,
        };
        patcher.hook_group_with_replay(&[(0, 17), (48, 64)], &[spec(4, 8), spec(52, 11)], |rva| {
            if rva == 4 { HookReplay::TailCall { prefix: 3 } } else { HookReplay::StackAdjustAndLoad }
        }).unwrap();
        assert_ne!(unsafe { FlushInstructionCache(GetCurrentProcess(), code.0, 4096) }, 0);
        let call: extern "sysv64" fn() -> u64 = unsafe { std::mem::transmute(base as usize) };
        let load: extern "sysv64" fn() -> u64 = unsafe { std::mem::transmute((base + 48) as usize) };
        for (gate, hits) in [(0, 0), (1, 2)] {
            GATE.store(gate, Relaxed);
            assert_eq!(call(), base + 12);
            assert_eq!(load(), 0xa112feed);
            assert_eq!(HITS.load(Relaxed), hits);
        }
    }

    #[test]
    fn stack_switch_brackets_timing_and_vector_save_and_keeps_displaced_bytes() {
        let mut image = [0x55, 0x48, 0x89, 0xe5, 0x41, 0x57];
        let mut trampoline = [0; 1024];
        let patcher = Patcher {
            image: &mut image, base: 0x1000, tls_slot_disp: 0, tramp_base: 0x2000,
            tramp: &mut trampoline, tramp_used: 0, hook_allocator: Some(0x2800), native_arena: None,
        };
        let code = patcher.hook_code(
            0, 6, 0x2000, 0x4000, 0,
            Some(HookGate::Word { address: 0x3000, mask: 1 }),
            true, Some((0x3100, 0x3200)), None, None, super::Replay::Bytes,
        ).unwrap();
        let instructions: Vec<_> = Decoder::with_ip(64, &code, 0x2000, DecoderOptions::NONE).iter().collect();
        let writes_rsp = |i: &Instruction| i.mnemonic() == Mnemonic::Mov && i.op0_register() == Register::RSP;
        let switch = instructions.iter().position(|i| writes_rsp(i) && i.memory_base() == Register::RBP).unwrap();
        let restore = instructions.iter().position(|i| writes_rsp(i) && i.op1_register() == Register::RBX).unwrap();
        let save = instructions.iter().position(|i| matches!(i.mnemonic(), Mnemonic::Xsave64 | Mnemonic::Fxsave64)).unwrap();
        let reads: Vec<_> = instructions.iter().enumerate().filter_map(|(n, i)| (i.mnemonic() == Mnemonic::Rdtsc).then_some(n)).collect();
        assert_eq!(reads.len(), 2);
        assert!(switch < reads[0] && reads[0] < save && save < reads[1] && reads[1] < restore);
        assert!(code.windows(6).any(|bytes| bytes == patcher.image));
    }
}
