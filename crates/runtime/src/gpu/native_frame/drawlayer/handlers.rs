//! The hook handlers. Each runs on the title thread that hit the site, before the displaced instructions, with the
//! sixteen general registers as they were (`regs`, encoding order: rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8 to r15).
//!
//! Rules every handler keeps:
//! * It never reads the guest stack and never calls into the guest.
//! * Memory the title's own function reads before it branches (the encoder object, the first words of a request
//!   pointer) is read directly: a fault there would fault the title first. Every other pointer (an owner object, a
//!   shader wrapper and its header) is read through `mem::readable`, and an unreadable one is recorded as unread.
//! * The second part's setters (`handle_state_hook`) read only what the title's own function reads at that point: the
//!   owner a viewport setter names, the override object its span loads from, the clip stack the push or pop works on, the
//!   encoder's colour slots and depth owner a clear reads. A clip stack whose bounds are not a stack of 16 byte entries
//!   is recorded as unread, never guessed. No hook reads the guest stack: the depth constructor's eight stack arguments
//!   are not read (the prepared qwords the depth setter states carry the same words).
//! * It writes only this thread's own tables and the per-thread ring. No lock is held across title memory.
//!
//! The per-encoder state is kept per thread: the title builds a command buffer on one thread through one encoder at a
//! time, and a thread keeps up to `WAYS` encoders at once (the oldest is replaced). The state of an encoder starts afresh
//! when its command buffer pointer (`[E]`) changes.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use super::rings::{self, ClearRecord, DescriptorCopy, SamplerWords, ThreadRing, LOADER};
use super::sites::{self, Hook, SITES};
use super::state::{
    intersect, CbState, ClearEvent, CopyEvent, DepthInputs, DrawExtra, DrawKind, DrawRecord, Owner,
    RasterInputs, ShaderRef, State, Targets, ToolkitArgs, EMPTY_CLIP, SET_BYTES,
};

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
const R9: usize = 9;
const R14: usize = 14;
const R15: usize = 15;

/// The register bank a trampoline hands to a handler, and the xmm vectors when the hook asked for them (`Site::xmm`).
#[derive(Clone, Copy)]
pub(crate) struct Regs {
    bank: *const u64,
    vectors: *const [u8; 16],
}

impl Regs {
    pub(crate) fn new(bank: *const u64) -> Regs {
        Regs { bank, vectors: std::ptr::null() }
    }

    /// `vectors` is indexed by xmm number; only the lanes the hook's `Site::xmm` names are filled.
    pub(crate) fn with_vectors(bank: *const u64, vectors: *const [u8; 16]) -> Regs {
        Regs { bank, vectors }
    }

    fn get(self, index: usize) -> u64 {
        unsafe { *self.bank.add(index) }
    }

    fn low(self, index: usize) -> u32 {
        self.get(index) as u32
    }

    /// The four dwords of `xmm<index>`, when the trampoline handed the vectors over.
    fn xmm(self, index: usize) -> Option<[u32; 4]> {
        if self.vectors.is_null() {
            return None;
        }
        let bytes = unsafe { *self.vectors.add(index) };
        Some([le32(&bytes, 0), le32(&bytes, 4), le32(&bytes, 8), le32(&bytes, 12)])
    }
}

/// The title module's base address, set when the group that needs it is installed.
pub(crate) static TITLE_BASE: AtomicU64 = AtomicU64::new(0);

/// The scissor writers' template object (`eboot+0x2783420`, 16 bytes): every scissor word the title builds has
/// `template dword & 0x80008000` ORed in (dword 1 for the top left word, dword 3 for the bottom right).
const SCISSOR_TEMPLATE: u64 = 0x278_3420;
const TEMPLATE_UNREAD: u64 = u64::MAX;
static TEMPLATE_FLAGS: AtomicU64 = AtomicU64::new(TEMPLATE_UNREAD);

/// The two flag words of a template read as 16 bytes.
pub(crate) fn template_flags_of(bytes: &[u8; 16]) -> [u32; 2] {
    [le32(bytes, 4) & 0x8000_8000, le32(bytes, 12) & 0x8000_8000]
}

/// Keeps the flag words once they are read (the template never changes after the title's start).
pub(crate) fn remember_template_flags(flags: [u32; 2]) {
    TEMPLATE_FLAGS.store(u64::from(flags[0]) | u64::from(flags[1]) << 32, Relaxed);
}

/// The template's flag words, read from the title module on first use.
fn template_flags() -> Option<[u32; 2]> {
    let cached = TEMPLATE_FLAGS.load(Relaxed);
    if cached != TEMPLATE_UNREAD {
        return Some([cached as u32, (cached >> 32) as u32]);
    }
    let base = TITLE_BASE.load(Relaxed);
    if base == 0 {
        return None;
    }
    let bytes = guarded::<16>(base.wrapping_add(SCISSOR_TEMPLATE))?;
    let flags = template_flags_of(&bytes);
    remember_template_flags(flags);
    Some(flags)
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

// ------------------------------------------------------------------ pure decoders of the second part

/// Most clip entries the title's stack is believed to hold (a stack deeper than this is read as unreadable).
const MAX_CLIP_DEPTH: u64 = 4096;

/// The number of 16 byte entries between a clip stack's begin and end, or `None` when the bounds are not a stack.
pub(crate) fn clip_depth(begin: u64, end: u64) -> Option<u32> {
    match end.checked_sub(begin) {
        Some(bytes) if bytes % 16 == 0 && bytes / 16 <= MAX_CLIP_DEPTH => Some((bytes / 16) as u32),
        _ => None,
    }
}

/// A clip entry's four dwords.
fn entry_of(bytes: &[u8; 16]) -> [u32; 4] {
    [le32(bytes, 0), le32(bytes, 4), le32(bytes, 8), le32(bytes, 12)]
}

/// The alternate viewport's extent from the owner's word at `+0x250`.
pub(crate) fn alternate_extent(word: u32) -> (u32, u32) {
    ((word & 0x3fff) + 1, ((word >> 16) & 0x3fff) + 1)
}

/// The colour slot mask (bit `i` set: slot `i` non-null) of the encoder's eight colour pointers.
pub(crate) fn color_slot_mask(slots: &[u64; 8]) -> u8 {
    slots.iter().enumerate().fold(0, |mask, (i, &slot)| mask | u8::from(slot != 0) << i)
}

// ------------------------------------------------------------------ the per-thread tables

const WAYS: usize = 8;
/// Command buffers a thread keeps the guard level state of.
const CB_WAYS: usize = 8;
/// Constructor calls a thread keeps for joining (the newest overwrite the oldest).
const CTOR_WAYS: usize = 8;

struct Slot {
    key: u64,
    command_buffer: u64,
    stamp: u64,
    state: State,
}

struct CbSlot {
    key: u64,
    flip: u64,
    stamp: u64,
    state: CbState,
}

pub(crate) struct Local {
    ring: Arc<ThreadRing>,
    thread: u32,
    clock: u64,
    slots: Vec<Slot>,
    cbs: Vec<CbSlot>,
    raster_ctors: [RasterInputs; CTOR_WAYS],
    raster_ctor_count: u32,
    depth_ctors: [DepthInputs; CTOR_WAYS],
    depth_ctor_count: u32,
    /// The newest register arguments of the two toolkit draw functions (`Site::detail` 0 and 1).
    toolkit: [ToolkitArgs; 2],
}

impl Local {
    pub(crate) fn new(ring: Arc<ThreadRing>, thread: u32) -> Local {
        let slots = (0..WAYS)
            .map(|_| Slot { key: 0, command_buffer: 0, stamp: 0, state: State::default() })
            .collect();
        let cbs = (0..CB_WAYS).map(|_| CbSlot { key: 0, flip: 0, stamp: 0, state: CbState::default() }).collect();
        Local {
            ring, thread, clock: 0, slots, cbs,
            raster_ctors: [RasterInputs::default(); CTOR_WAYS], raster_ctor_count: 0,
            depth_ctors: [DepthInputs::default(); CTOR_WAYS], depth_ctor_count: 0,
            toolkit: [ToolkitArgs::default(); 2],
        }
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

    /// The encoder (and a copy of its state) this thread last used with command buffer `command_buffer`. A draw outside the
    /// encoder layer knows only its command buffer. `(0, default)` when no encoder here used it.
    pub(crate) fn encoder_of(&self, command_buffer: u64) -> (u64, State) {
        if command_buffer == 0 {
            return (0, State::default());
        }
        self.slots
            .iter()
            .filter(|slot| slot.key != 0 && slot.command_buffer == command_buffer)
            .max_by_key(|slot| slot.stamp)
            .map_or((0, State::default()), |slot| (slot.key, slot.state))
    }

    /// What the guard level setters stated for `command_buffer` in the flip `flip`. A command buffer is rebuilt every
    /// flip, so what an earlier flip stated is dropped.
    pub(crate) fn cb(&mut self, command_buffer: u64, flip: u64) -> &mut CbState {
        self.clock += 1;
        let clock = self.clock;
        let index = match self.cbs.iter().position(|slot| slot.key == command_buffer) {
            Some(index) => index,
            None => {
                let mut oldest = 0;
                for (index, slot) in self.cbs.iter().enumerate() {
                    if slot.stamp < self.cbs[oldest].stamp {
                        oldest = index;
                    }
                }
                self.cbs[oldest] = CbSlot { key: command_buffer, flip, stamp: clock, state: CbState::default() };
                oldest
            }
        };
        let slot = &mut self.cbs[index];
        if slot.flip != flip {
            slot.flip = flip;
            slot.state = CbState::default();
        }
        slot.stamp = clock;
        &mut slot.state
    }

    fn note_raster_ctor(&mut self, inputs: RasterInputs) {
        self.raster_ctors[(self.raster_ctor_count as usize) % CTOR_WAYS] = inputs;
        self.raster_ctor_count = self.raster_ctor_count.wrapping_add(1);
    }

    /// The newest raster constructor call whose negated bias bits are `bias`.
    fn raster_inputs_for(&self, bias: [u32; 2]) -> Option<RasterInputs> {
        let seen = (self.raster_ctor_count as usize).min(CTOR_WAYS);
        (0..seen)
            .map(|back| self.raster_ctors[(self.raster_ctor_count as usize - 1 - back) % CTOR_WAYS])
            .find(|inputs| inputs.request_bias() == bias)
    }

    fn note_depth_ctor(&mut self, inputs: DepthInputs) {
        self.depth_ctors[(self.depth_ctor_count as usize) % CTOR_WAYS] = inputs;
        self.depth_ctor_count = self.depth_ctor_count.wrapping_add(1);
    }

    /// The newest depth constructor call that wrote `output`.
    fn depth_inputs_for(&self, output: u64) -> Option<DepthInputs> {
        let seen = (self.depth_ctor_count as usize).min(CTOR_WAYS);
        (0..seen)
            .map(|back| self.depth_ctors[(self.depth_ctor_count as usize - 1 - back) % CTOR_WAYS])
            .find(|inputs| inputs.output == output)
    }

    pub(crate) fn ring(&self) -> &Arc<ThreadRing> {
        &self.ring
    }
}

thread_local! {
    static LOCAL: RefCell<Option<Box<Local>>> = const { RefCell::new(None) };
}

/// The trampoline's entry for a hook that needs no vector register. `index` is the site's number (its index in
/// `SITES`; for the first part's sites that is also `Hook as u32`).
pub(crate) extern "sysv64" fn hit(regs: *const u64, index: u32) {
    dispatch(regs, index, std::ptr::null());
}

/// The trampoline's entry for a hook that asked for vector registers (`Site::xmm`).
pub(crate) extern "sysv64" fn hit_with_vectors(
    regs: *const u64, index: u32, _gate: u32, vectors: *const [u8; 16],
) -> *const u64 {
    dispatch(regs, index, vectors);
    std::ptr::null()
}

fn dispatch(regs: *const u64, index: u32, vectors: *const [u8; 16]) {
    let index = index as usize;
    if index >= SITES.len() {
        return;
    }
    let regs = Regs::with_vectors(regs, vectors);
    let flip = crate::gpu::FRAMES.load(Relaxed);
    let _ = LOCAL.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return };
        let local = slot.get_or_insert_with(|| Box::new(Local::new(rings::register(), thread_id())));
        rings::note_site(flip, index);
        if let Some(missing) = handle_index(local, index, regs, flip) {
            rings::note_draw(flip, missing);
        }
    });
}

/// One hook hit of the first site that has `hook`. Returns the draw's missing mask when the hit was a draw.
pub(crate) fn handle(local: &mut Local, hook: Hook, regs: Regs, flip: u64) -> Option<u32> {
    let index = SITES.iter().position(|site| site.hook == hook)?;
    handle_index(local, index, regs, flip)
}

/// One hook hit of site `index`.
pub(crate) fn handle_index(local: &mut Local, index: usize, regs: Regs, flip: u64) -> Option<u32> {
    let site = &SITES[index];
    let hook = site.hook;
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
            // The title stores the two qwords the constructor returned (`rax`, `rdx`) at `[base + disp]`; the base
            // register and the displacement are the site's (`Site::detail`), the words are the registers.
            let (base, disp) = sites::store_base_and_disp(site);
            rings::note_sampler(SamplerWords {
                table: regs.get(base), offset: disp, site: index as u16, words: [regs.get(RAX), regs.get(RDX)],
            });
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
        // The second part: command buffer level guards (no encoder in sight).
        Hook::SetBaseArgs => {
            local.cb(regs.get(RDI), flip).base_args = Some(regs.get(RSI));
            return None;
        }
        Hook::SetIndexBase => {
            local.cb(regs.get(RDI), flip).index_base = Some(regs.get(RSI));
            return None;
        }
        Hook::SetIndexCount => {
            local.cb(regs.get(RDI), flip).index_count = Some(regs.low(RSI));
            return None;
        }
        Hook::SetIndexType => {
            local.cb(regs.get(RDI), flip).index_size = Some(regs.low(RSI));
            return None;
        }
        Hook::SetInstances => {
            local.cb(regs.get(RDI), flip).instances = Some(regs.low(RSI));
            return None;
        }
        Hook::ToolkitEntry => {
            let slot = (site.detail & 1) as usize;
            local.toolkit[slot] = ToolkitArgs {
                seen: true,
                regs: [regs.get(RDI), regs.get(RSI), regs.get(RDX), regs.get(RCX), regs.get(R8), regs.get(R9)],
            };
            return None;
        }
        // Constructors: only their arguments are kept, joined to the setter that states their result.
        Hook::RasterCtor => {
            if let (Some(first), Some(second)) = (regs.xmm(0), regs.xmm(1)) {
                local.note_raster_ctor(RasterInputs {
                    mode: regs.low(RSI), cull: regs.low(RDX), bias: [first[0], second[0]],
                });
            }
            return None;
        }
        Hook::DepthCtor => {
            local.note_depth_ctor(DepthInputs {
                output: regs.get(RDI),
                selectors: [regs.low(RDX), regs.low(RCX), regs.low(R8), regs.low(R9)],
            });
            return None;
        }
        Hook::DrawIndirect | Hook::DrawIndexIndirect | Hook::DrawIndexIndirectMulti | Hook::DrawIndexOffsetCall
        | Hook::DrawToolkit | Hook::DrawRect => return Some(call_site_draw(local, index, regs, flip)),
        _ => {}
    }
    if let Some(missing) = handle_state_hook(local, index, regs, flip) {
        return missing;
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
            let joined = local.raster_inputs_for(bias);
            let state = local.state(encoder, command_buffer);
            state.set_raster(word, bias);
            if let Some(inputs) = joined {
                state.join_raster_inputs(inputs);
            }
        }
        Hook::Depth => {
            let request = regs.get(RSI);
            let words: [u64; 4] = raw(request);
            let joined = local.depth_inputs_for(request);
            let state = local.state(encoder, command_buffer);
            state.set_depth(words, regs.get(RDX) as u8);
            if let Some(inputs) = joined {
                state.join_depth_inputs(inputs);
            }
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

/// The state setters of the second part (viewport, scissor, clip, clear, stencil). `Some(result)` when `index` is one of
/// them (the result is `handle_index`'s: always `None`, a setter is not a draw), `None` for any other hook.
///
/// Memory read here is memory the title's own function reads before it can branch away (the encoder, the owner it names,
/// the clip stack, the override object), so a fault here would have been the title's first.
fn handle_state_hook(local: &mut Local, index: usize, regs: Regs, flip: u64) -> Option<Option<u32>> {
    let site = &SITES[index];
    match site.hook {
        Hook::TargetBounds => {
            let (encoder, owner) = (regs.get(RDI), regs.get(RSI));
            if encoder == 0 || owner == 0 {
                return Some(None);
            }
            let command_buffer: u64 = raw(encoder);
            let extent: [u32; 2] = raw(owner.wrapping_add(0x264));
            local.state(encoder, command_buffer).set_bounds(extent[0], extent[1]);
        }
        Hook::AlternateViewport => {
            let (encoder, owner) = (regs.get(RDI), regs.get(RSI));
            if encoder == 0 || owner == 0 {
                return Some(None);
            }
            let taken: u8 = raw(owner.wrapping_add(0x1e3));
            if taken & 0x20 == 0 {
                return Some(None);
            }
            let command_buffer: u64 = raw(encoder);
            let word: u32 = raw(owner.wrapping_add(0x250));
            let (width, height) = alternate_extent(word);
            local.state(encoder, command_buffer).set_alternate_viewport(width, height);
        }
        Hook::ScissorOverride => {
            let (encoder, object) = (regs.get(R15), regs.get(RAX));
            if encoder == 0 || object == 0 {
                return Some(None);
            }
            let command_buffer: u64 = raw(encoder);
            let bytes: [u8; 16] = raw(object.wrapping_add(0x3c));
            let flags = template_flags();
            local.state(encoder, command_buffer).set_scissor_override(entry_of(&bytes), flags);
        }
        Hook::ClipPush => {
            let (stack, holder) = (regs.get(RDI), regs.get(R9));
            let (Some(encoder), command_buffer) = holder_encoder(holder) else { return Some(None) };
            let pushed = [regs.low(RSI), regs.low(RCX), regs.low(RDX), regs.low(R8)];
            let bounds: [u64; 2] = raw(stack.wrapping_add(0x1e8));
            let flags = template_flags();
            let state = local.state(encoder, command_buffer);
            match clip_depth(bounds[0], bounds[1]) {
                Some(0) => state.set_clip_push(1, pushed, flags),
                Some(depth) => {
                    let top: [u8; 16] = raw(bounds[1].wrapping_sub(16));
                    state.set_clip_push(depth + 1, intersect(entry_of(&top), pushed), flags);
                }
                None => state.clip_lost(),
            }
        }
        Hook::ClipPop => {
            let (stack, holder) = (regs.get(RDI), regs.get(RSI));
            let (Some(encoder), command_buffer) = holder_encoder(holder) else { return Some(None) };
            let bounds: [u64; 2] = raw(stack.wrapping_add(0x1e8));
            let flags = template_flags();
            let state = local.state(encoder, command_buffer);
            match clip_depth(bounds[0], bounds[1]) {
                None | Some(0) => state.clip_lost(),
                Some(1) => state.set_clip_pop(0, EMPTY_CLIP, flags),
                Some(depth) => {
                    let below: [u8; 16] = raw(bounds[1].wrapping_sub(32));
                    state.set_clip_pop(depth - 1, entry_of(&below), flags);
                }
            }
        }
        Hook::Clear => {
            let encoder = regs.get(RDI);
            if encoder == 0 {
                return Some(None);
            }
            let command_buffer: u64 = raw(encoder);
            let flags = regs.low(RSI);
            let mut event = ClearEvent { flags, stencil: regs.low(RDX), ..ClearEvent::default() };
            if let (Some(first), Some(second), Some(depth)) = (regs.xmm(0), regs.xmm(1), regs.xmm(2)) {
                event.color = [first[0], second[0], first[1], second[1]];
                event.depth = depth[0];
                event.lanes_read = true;
            }
            if flags & 1 != 0 {
                let slots: [u64; 8] = raw(encoder.wrapping_add(0x20));
                event.color_slots = color_slot_mask(&slots);
                event.slots_read = true;
            }
            if flags & 6 != 0 {
                let owner: u64 = raw(encoder.wrapping_add(0xa0));
                event.depth_bound = owner != 0;
                event.depth_read = true;
            }
            local.state(encoder, command_buffer).note_clear(event);
            local.ring.push_clear(ClearRecord { thread: local.thread, flip, encoder, command_buffer, event });
        }
        Hook::StencilOverride => {
            let encoder = regs.get(RDI);
            if encoder == 0 {
                return Some(None);
            }
            let command_buffer: u64 = raw(encoder);
            local.state(encoder, command_buffer).set_stencil_override(regs.get(RSI) as u8);
        }
        _ => return None,
    }
    Some(None)
}

/// The encoder a clip holder names (`[holder]`) and that encoder's command buffer (`[E]`).
fn holder_encoder(holder: u64) -> (Option<u64>, u64) {
    if holder == 0 {
        return (None, 0);
    }
    let encoder: u64 = raw(holder);
    if encoder == 0 {
        return (None, 0);
    }
    (Some(encoder), raw(encoder))
}

/// A draw outside the encoder layer: a near call of a draw guard. The registers are the guard's arguments.
fn call_site_draw(local: &mut Local, index: usize, regs: Regs, flip: u64) -> u32 {
    let site = &SITES[index];
    let command_buffer = regs.get(RDI);
    let mut extra = DrawExtra { site: index as u16, ..DrawExtra::default() };
    let (kind, primitive, first_index, count, mut instances) = match site.hook {
        Hook::DrawRect => {
            extra.modifier = regs.get(RDX);
            (DrawKind::Rect, RECT_LIST, 0, regs.low(RSI), 1)
        }
        Hook::DrawToolkit => {
            extra.modifier = regs.get(RDX);
            extra.toolkit = local.toolkit[(site.detail & 1) as usize];
            (DrawKind::ToolkitAuto, 0, 0, regs.low(RSI), 1)
        }
        Hook::DrawIndexOffsetCall => {
            extra.modifier = regs.get(RCX);
            extra.offset = regs.low(RSI);
            (DrawKind::IndexOffset, 0, regs.low(RSI), regs.low(RDX), 1)
        }
        Hook::DrawIndirect => {
            extra.modifier = regs.get(RDX);
            extra.offset = regs.low(RSI);
            (DrawKind::Indirect, 0, 0, 0, 1)
        }
        Hook::DrawIndexIndirect => {
            extra.modifier = regs.get(RDX);
            extra.offset = regs.low(RSI);
            (DrawKind::IndexIndirect, 0, 0, 0, 1)
        }
        _ => {
            // DrawIndexIndirectMulti: offset, maximum count, the count's address, the stride, the modifier.
            extra.offset = regs.low(RSI);
            extra.max_count = regs.low(RDX);
            extra.count_address = regs.get(RCX);
            extra.stride = regs.low(R8);
            extra.modifier = regs.get(R9);
            (DrawKind::IndexIndirectMulti, 0, 0, 0, 1)
        }
    };
    let (encoder, mut state) = local.encoder_of(command_buffer);
    let cb = *local.cb(command_buffer, flip);
    state.adopt_cb_index(&cb);
    extra.base_args = cb.base_args;
    if site.hook == Hook::DrawToolkit {
        instances = cb.instances.unwrap_or(1);
    }
    let record = DrawRecord::new(
        rings::next_order(), flip, local.thread, kind, encoder, command_buffer,
        primitive, first_index, count, instances, &state,
    )
    .with_extra(extra);
    local.ring.push_draw(record);
    record.missing
}

/// The title's primitive selector for a rectangle list (the rectangle helper fixes it).
pub(crate) const RECT_LIST: u32 = 7;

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
