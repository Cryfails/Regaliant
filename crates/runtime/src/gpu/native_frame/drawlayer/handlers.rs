//! The hook handlers. Each runs on the title thread that hit the site, before the displaced instructions, with the
//! sixteen general registers as they were (`regs`, encoding order: rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8 to r15).
//!
//! Rules every handler keeps:
//! * It never reads the guest stack and never calls into the guest.
//! * Memory the title's own function reads before it branches (the encoder object, the first words of a request
//!   pointer) is read directly: a fault there would fault the title first. Every other pointer (an owner object, a
//!   shader wrapper and its header) is read through `mem::readable`, and an unreadable one is recorded as unread.
//! * It writes only this thread's own tables and the per-thread ring. No lock is held across title memory.
//!
//! The per-encoder state is kept per thread: the title builds a command buffer on one thread through one encoder at a
//! time, and a thread keeps up to `WAYS` encoders at once (the oldest is replaced). The state of an encoder starts afresh
//! when its command buffer pointer (`[E]`) changes.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::rings::{self, DescriptorCopy, SamplerWords, ThreadRing, LOADER};
use super::sites::Hook;
use super::state::{CopyEvent, DrawKind, DrawRecord, Owner, ShaderRef, State, Targets, SET_BYTES};

/// Opened when the encoder group is installed. The trampoline tests it before it saves any register.
pub(crate) static GATE: AtomicU32 = AtomicU32::new(0);

pub(crate) fn gate_address() -> u64 {
    &GATE as *const AtomicU32 as u64
}

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;
const RSI: usize = 6;
const RDI: usize = 7;
const R8: usize = 8;
const R14: usize = 14;

/// The register bank a trampoline hands to a handler.
#[derive(Clone, Copy)]
pub(crate) struct Regs(*const u64);

impl Regs {
    pub(crate) fn new(bank: *const u64) -> Regs {
        Regs(bank)
    }

    fn get(self, index: usize) -> u64 {
        unsafe { *self.0.add(index) }
    }

    fn low(self, index: usize) -> u32 {
        self.get(index) as u32
    }
}

/// Reads a `T` at `address`. Only for memory the title's own function reads before it branches (see the module notes).
fn raw<T: Copy>(address: u64) -> T {
    unsafe { std::ptr::read_unaligned(address as *const T) }
}

/// Reads `N` bytes at `address` when the guest map says they are readable.
fn guarded<const N: usize>(address: u64) -> Option<[u8; N]> {
    if address == 0 || !crate::mem::readable(address, N as u64) {
        return None;
    }
    let mut bytes = [0u8; N];
    unsafe { std::ptr::copy_nonoverlapping(address as *const u8, bytes.as_mut_ptr(), N) };
    Some(bytes)
}

fn thread_id() -> u32 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

// ------------------------------------------------------------------ pure decoders (unit tests call these)

/// Header bytes the layout reads (`header+0` to `header+0x60`).
pub(crate) const HEADER_BYTES: usize = 0x60;

fn le32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn le64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

/// A shader stage from its wrapper, the header pointer the wrapper holds and the header's bytes (when they could be read).
pub(crate) fn stage_of(wrapper: u64, header: Option<u64>, bytes: Option<&[u8; HEADER_BYTES]>) -> ShaderRef {
    let mut stage = ShaderRef { wrapper, ..ShaderRef::default() };
    let Some(header) = header else { return stage };
    stage.header = header;
    stage.read = true;
    if header == 0 {
        return stage;
    }
    if let Some(bytes) = bytes {
        stage.entry = le64(bytes, 0x10);
        stage.size = le32(bytes, 0x44);
        stage.stage = bytes[0x5a];
        stage.valid = le32(bytes, 0) == 0x3433_3231 && le32(bytes, 4) == 0x18;
    }
    stage
}

/// An attachment owner from what could be read of it.
pub(crate) fn owner_of(address: u64, info: Option<[u8; 5]>, extent: Option<[u8; 8]>) -> Owner {
    let mut owner = Owner { address, ..Owner::default() };
    if let Some(info) = info {
        owner.info = info;
        owner.info_read = true;
    }
    if let Some(extent) = extent {
        owner.width = le32(&extent, 0);
        owner.height = le32(&extent, 4);
        owner.extent_read = true;
    }
    owner
}

fn read_stage(wrapper: u64) -> ShaderRef {
    if wrapper == 0 {
        return ShaderRef::default();
    }
    let header = guarded::<8>(wrapper).map(u64::from_le_bytes);
    let bytes = header.filter(|&header| header != 0).and_then(guarded::<HEADER_BYTES>);
    stage_of(wrapper, header, bytes.as_ref())
}

fn read_owner(address: u64) -> Owner {
    owner_of(address, guarded::<5>(address.wrapping_add(0x60)), guarded::<8>(address.wrapping_add(0x264)))
}

// ------------------------------------------------------------------ the per-thread tables

const WAYS: usize = 8;

struct Slot {
    key: u64,
    command_buffer: u64,
    stamp: u64,
    state: State,
}

pub(crate) struct Local {
    ring: Arc<ThreadRing>,
    thread: u32,
    clock: u64,
    slots: Vec<Slot>,
}

impl Local {
    pub(crate) fn new(ring: Arc<ThreadRing>, thread: u32) -> Local {
        let slots = (0..WAYS)
            .map(|_| Slot { key: 0, command_buffer: 0, stamp: 0, state: State::default() })
            .collect();
        Local { ring, thread, clock: 0, slots }
    }

    /// The state of `encoder`, afresh when the encoder is new here or its command buffer changed.
    pub(crate) fn state(&mut self, encoder: u64, command_buffer: u64) -> &mut State {
        self.clock += 1;
        let clock = self.clock;
        let index = match self.slots.iter().position(|slot| slot.key == encoder) {
            Some(index) => index,
            None => {
                let mut oldest = 0;
                for (index, slot) in self.slots.iter().enumerate() {
                    if slot.stamp < self.slots[oldest].stamp {
                        oldest = index;
                    }
                }
                self.slots[oldest] = Slot { key: encoder, command_buffer, stamp: clock, state: State::default() };
                oldest
            }
        };
        let slot = &mut self.slots[index];
        if slot.command_buffer != command_buffer {
            slot.command_buffer = command_buffer;
            slot.state = State::default();
        }
        slot.stamp = clock;
        &mut slot.state
    }

    pub(crate) fn ring(&self) -> &Arc<ThreadRing> {
        &self.ring
    }
}

thread_local! {
    static LOCAL: RefCell<Option<Box<Local>>> = const { RefCell::new(None) };
}

/// The trampoline's entry. `index` is the hook's number (`Hook as u32`).
pub(crate) extern "sysv64" fn hit(regs: *const u64, index: u32) {
    let Some(hook) = Hook::from_index(index) else { return };
    let regs = Regs::new(regs);
    let flip = crate::gpu::FRAMES.load(Relaxed);
    let _ = LOCAL.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return };
        let local = slot.get_or_insert_with(|| Box::new(Local::new(rings::register(), thread_id())));
        if let Some(missing) = handle(local, hook, regs, flip) {
            rings::note_draw(flip, missing);
        }
    });
}

/// One hook hit. Returns the draw's missing mask when the hit was a draw.
pub(crate) fn handle(local: &mut Local, hook: Hook, regs: Regs, flip: u64) -> Option<u32> {
    match hook {
        Hook::TextureDescriptor => {
            let texture = regs.get(RDI);
            let destination = regs.get(RAX).wrapping_add(regs.get(RSI).wrapping_mul(4));
            let words: [u32; 8] = raw(texture.wrapping_add(0xbc));
            LOADER.descriptor_copies.fetch_add(1, Relaxed);
            local.ring.push_copy(DescriptorCopy { thread: local.thread, flip, texture, destination, words });
            return None;
        }
        Hook::Sampler => {
            rings::note_sampler(SamplerWords { table: regs.get(RCX), words: [regs.get(RAX), regs.get(RDX)] });
            return None;
        }
        Hook::MeshFactory => {
            LOADER.factory.fetch_add(1, Relaxed);
            return None;
        }
        Hook::MeshReady => {
            let wrapper = regs.get(RBX);
            let state: u8 = raw(wrapper.wrapping_add(0x6c));
            let payload: u64 = raw(wrapper.wrapping_add(0x20));
            if state == 0x0b && payload != 0 {
                LOADER.ready.fetch_add(1, Relaxed);
            } else {
                LOADER.not_ready.fetch_add(1, Relaxed);
            }
            return None;
        }
        Hook::MeshFree => {
            LOADER.freed.fetch_add(1, Relaxed);
            if regs.get(R14) != 0 {
                LOADER.freed_with_payload.fetch_add(1, Relaxed);
            }
            return None;
        }
        _ => {}
    }
    let encoder = regs.get(RDI);
    if encoder == 0 {
        return None;
    }
    // The title tests `E+8` first thing in every function hooked here, so `E` and `[E]` are mapped.
    let command_buffer: u64 = raw(encoder);
    match hook {
        Hook::DrawAuto => {
            let (primitive, count) = (regs.low(RSI), regs.low(RDX));
            return Some(draw(local, flip, DrawKind::Auto, encoder, command_buffer, primitive, 0, count, 1));
        }
        Hook::DrawIndex => {
            let (primitive, first, count) = (regs.low(RSI), regs.low(RDX), regs.low(RCX));
            return Some(draw(local, flip, DrawKind::IndexOffset, encoder, command_buffer, primitive, first, count, 1));
        }
        Hook::DrawIndexInstanced => {
            let (primitive, first, count, instances) = (regs.low(RSI), regs.low(RDX), regs.low(RCX), regs.low(R8));
            return Some(draw(
                local, flip, DrawKind::IndexOffsetInstanced, encoder, command_buffer, primitive, first, count, instances,
            ));
        }
        _ => {}
    }
    match hook {
        Hook::ShaderPair => {
            let (vertex, pixel) = (regs.get(RSI), regs.get(RDX));
            // The title sends a binding again only when its force byte (`E+8`, bit 0) is set or a wrapper differs.
            let force: u8 = raw(encoder.wrapping_add(8));
            let resend = force & 1 != 0;
            let state = local.state(encoder, command_buffer);
            if !resend && state.wrappers() == Some((vertex, pixel)) {
                return None;
            }
            let (vertex, pixel) = (read_stage(vertex), read_stage(pixel));
            local.state(encoder, command_buffer).set_shader_pair(vertex, pixel);
        }
        Hook::ShaderVertexOnly => {
            let vertex = read_stage(regs.get(RSI));
            local.state(encoder, command_buffer).set_vertex_only(vertex);
        }
        Hook::Targets => {
            let set: [u8; SET_BYTES] = raw(regs.get(RSI));
            let targets = Targets::decode(&set, read_owner);
            local.state(encoder, command_buffer).set_targets(targets);
        }
        Hook::Viewport => {
            local.state(encoder, command_buffer).set_viewport(
                regs.low(RSI) as i32, regs.low(RDX) as i32, regs.low(RCX) as i32, regs.low(R8) as i32,
            );
        }
        Hook::BlendAll => {
            let request = regs.get(RSI);
            let control: u64 = raw(request);
            let mask: u32 = raw(request.wrapping_add(8));
            local.state(encoder, command_buffer).set_blend_all(control, mask);
        }
        Hook::BlendFive => {
            let request = regs.get(RSI);
            let controls: [u64; 5] = raw(request);
            let mask: u32 = raw(request.wrapping_add(0x28));
            local.state(encoder, command_buffer).set_blend_five(controls, mask);
        }
        Hook::Raster => {
            let request = regs.get(RSI);
            let word: u64 = raw(request);
            let bias: [u32; 2] = raw(request.wrapping_add(8));
            local.state(encoder, command_buffer).set_raster(word, bias);
        }
        Hook::Depth => {
            let request = regs.get(RSI);
            let words: [u64; 4] = raw(request);
            local.state(encoder, command_buffer).set_depth(words, regs.get(RDX) as u8);
        }
        Hook::Index => {
            let request = regs.get(RSI);
            let (low, high, count): (u32, u32, u32) = (
                raw(request),
                raw(request.wrapping_add(4)),
                raw(request.wrapping_add(8)),
            );
            local.state(encoder, command_buffer).set_index(low, high, count);
        }
        Hook::Copy => {
            let event = CopyEvent {
                destination: regs.get(RSI), source: regs.get(RCX), window: regs.low(RDX), dwords: regs.low(R8),
            };
            local.state(encoder, command_buffer).note_copy(event);
        }
        _ => {}
    }
    None
}

fn draw(
    local: &mut Local, flip: u64, kind: DrawKind, encoder: u64, command_buffer: u64,
    primitive: u32, first_index: u32, count: u32, instances: u32,
) -> u32 {
    let state = *local.state(encoder, command_buffer);
    let record = DrawRecord::new(
        rings::next_order(), flip, local.thread, kind, encoder, command_buffer,
        primitive, first_index, count, instances, &state,
    );
    local.ring.push_draw(record);
    record.missing
}
