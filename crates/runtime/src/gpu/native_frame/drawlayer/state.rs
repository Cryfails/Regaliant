//! What the title's encoder holds, and the record of one draw.
//!
//! The title's encoder layer sets each piece of draw state through its own setter, and its setters skip a request that
//! equals what the encoder already holds. The hooks see every request, before the skip, so the last request on an encoder
//! is what the encoder holds. These types keep that last request per encoder (`State`), and a draw copies the state it
//! saw when the draw call came (`DrawRecord`). Nothing here reads memory: the handlers read the title and call these
//! functions with plain values, so every rule below is a unit test.
//!
//! Words the title prepares for the hardware (blend control words, the raster and depth presets) are kept exactly as the
//! title stores them. This layer does not interpret them and never writes them anywhere. The draw lane decodes each
//! with the decoders it already has (`tables::blend_equation` for a blend control dword), by AMD's register
//! definitions.

use ash::vk;

/// One bit per piece of state a draw needs. A draw's `missing` is the bits it needs that no request on its encoder set.
pub(crate) const SHADER: u32 = 1 << 0;
pub(crate) const TARGETS: u32 = 1 << 1;
pub(crate) const VIEWPORT: u32 = 1 << 2;
pub(crate) const BLEND: u32 = 1 << 3;
pub(crate) const RASTER: u32 = 1 << 4;
pub(crate) const DEPTH: u32 = 1 << 5;
pub(crate) const INDEX: u32 = 1 << 6;
/// Copies of tables to the card's memory seen on this encoder. Informational: a draw may rely on tables copied earlier.
pub(crate) const BINDINGS: u32 = 1 << 7;
// Informational bits of the second part (never required by a draw kind): the setters that need no state to be complete
// but that a draw may rely on.
/// The target owner's size (`+912040`).
pub(crate) const BOUNDS: u32 = 1 << 8;
/// The alternate viewport (`+913f10`) set the viewport.
pub(crate) const ALT_VIEWPORT: u32 = 1 << 9;
/// The scissor override (`+992fdf`) set the scissor.
pub(crate) const SCISSOR_OVERRIDE: u32 = 1 << 10;
/// A clip push or pop (`+ddb750`, `+ddb990`) set the scissor.
pub(crate) const CLIP: u32 = 1 << 11;
/// A clear (`+9133f0`) was stated on this encoder.
pub(crate) const CLEAR: u32 = 1 << 12;
/// The raster constructor's inputs were joined to the raster request.
pub(crate) const RASTER_INPUTS: u32 = 1 << 13;
/// The depth constructor's selectors were joined to the depth request.
pub(crate) const DEPTH_INPUTS: u32 = 1 << 14;
/// The stencil override (`+a579f0`) replaced the stencil references.
pub(crate) const STENCIL_OVERRIDE: u32 = 1 << 15;

const FIELD_NAMES: [(u32, &str); 16] = [
    (SHADER, "shader"),
    (TARGETS, "targets"),
    (VIEWPORT, "viewport"),
    (BLEND, "blend"),
    (RASTER, "raster"),
    (DEPTH, "depth"),
    (INDEX, "index"),
    (BINDINGS, "bindings"),
    (BOUNDS, "bounds"),
    (ALT_VIEWPORT, "alt_viewport"),
    (SCISSOR_OVERRIDE, "scissor_override"),
    (CLIP, "clip"),
    (CLEAR, "clear"),
    (RASTER_INPUTS, "raster_inputs"),
    (DEPTH_INPUTS, "depth_inputs"),
    (STENCIL_OVERRIDE, "stencil_override"),
];

/// The names of the bits in `mask`, comma separated, or `none`.
pub(crate) fn field_names(mask: u32) -> String {
    let names: Vec<&str> = FIELD_NAMES.iter().filter(|(bit, _)| mask & bit != 0).map(|(_, name)| *name).collect();
    if names.is_empty() { "none".to_string() } else { names.join(",") }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrawKind {
    /// `+914510`: `DrawIndexAuto`, no index buffer.
    Auto,
    /// `+914360`: `DrawIndexOffset`.
    IndexOffset,
    /// `+914430`: `DrawIndexOffset` with the instance count set around it.
    IndexOffsetInstanced,
    /// `+913c7d`: the rectangle helper's three vertex `DrawIndexAuto` (primitive selector 7).
    Rect,
    /// `+1d21659`, `+1d25029`: the SDK toolkit's `DrawIndexAuto`. Its state is set through AGC register packets.
    ToolkitAuto,
    /// `+1d0b080`: `DrawIndirect` (arguments in a GPU buffer).
    Indirect,
    /// `+1d0b110`: `DrawIndexIndirect`.
    IndexIndirect,
    /// `+1d0b0d0`: `DrawIndexIndirectMulti` (the count stays on the GPU).
    IndexIndirectMulti,
}

impl DrawKind {
    /// What a draw of this kind needs the encoder to have been told.
    pub(crate) fn required(self) -> u32 {
        let base = SHADER | TARGETS | VIEWPORT | BLEND | RASTER | DEPTH;
        match self {
            DrawKind::Auto | DrawKind::Rect | DrawKind::Indirect => base,
            DrawKind::IndexOffset | DrawKind::IndexOffsetInstanced | DrawKind::IndexIndirect
            | DrawKind::IndexIndirectMulti => base | INDEX,
            // The toolkit sets its shaders, targets and registers in packets of its own.
            DrawKind::ToolkitAuto => 0,
        }
    }
}

/// A shader stage as the title binds it: the wrapper the title passed, the header the wrapper points at, and what the
/// header says about the program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShaderRef {
    pub wrapper: u64,
    pub header: u64,
    /// The program's code address (`header+0x10`).
    pub entry: u64,
    /// The program's size (`header+0x44`).
    pub size: u32,
    /// The stage byte (`header+0x5a`): 1 pixel, 2 vertex.
    pub stage: u8,
    /// The wrapper was read. A wrapper that holds no header (a stage left unbound) is read, with `header` 0.
    pub read: bool,
    /// The header's bytes were read and start with the documented words (`0x34333231`, `0x18`).
    pub valid: bool,
}

/// An attachment owner: the title object a colour or depth slot points at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Owner {
    pub address: u64,
    /// Format, type, usage, AA and view bytes (`owner+0x60..0x65`).
    pub info: [u8; 5],
    /// Width and height (`owner+0x264`, `+0x268`).
    pub width: u32,
    pub height: u32,
    pub info_read: bool,
    pub extent_read: bool,
    /// The 16 `{register index, value}` pairs the title's targets setter copies for this owner when it binds it to a colour slot: the
    /// owner's own words at `owner+0xdc` (`owner+0x15c` when the set's flag bit 0 is set), raw (`Targets::note_blocks`). `None`: not a
    /// colour slot's owner, or the block could not be read.
    pub block: Option<[u64; 16]>,
}

/// Where an owner's colour block sits (`+9120a9`, `+9120c5`, `+9120f2`): `owner+0xdc`, or `owner+0x15c` when the set's flag dword has bit 0.
pub(crate) const COLOR_BLOCK: u64 = 0xdc;
pub(crate) const COLOR_BLOCK_FLAGGED: u64 = 0x15c;
/// The depth owner's block of 17 pairs (`+91254a..+91259e`, 0x88 bytes at `owner+0x1dc`).
pub(crate) const DEPTH_BLOCK: u64 = 0x1dc;

/// What the title's targets setter passes for one colour slot (`+9120b9..+9120f2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColorSlot {
    /// The owner is bound: its block of 16 pairs.
    Bound([u64; 16]),
    /// No owner, or one whose usage byte fails the setter's test (`(byte +0x62 | 2) == 3`): the setter passes 0 and the null template is sent.
    Null,
    /// The owner's usage byte or block was not read: nothing is stated.
    Unread,
}

/// What the setter passes for the depth owner (`+912429`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DepthSlot {
    /// The owner's block of 17 pairs, copied verbatim.
    Block([u64; 17]),
    /// No depth owner: the null template is sent.
    Null,
    Unread,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Targets {
    pub colors: [Owner; 8],
    pub depth: Owner,
    /// The set's flag dword (`set+0x48`).
    pub flags: u32,
    /// Bit `n` set: colour slot `n`'s owner passed the setter's own usage test (`owner != 0 && (byte +0x62 | 2) == 3`).
    pub bound: u8,
    /// The depth owner's 17 pairs (`owner+0x1dc`), when there is an owner and they could be read.
    pub depth_block: Option<[u64; 17]>,
}

/// The first 80 bytes of an attachment set, as the title lays them out.
pub(crate) const SET_BYTES: usize = 0x50;

impl Owner {
    /// The setter's own usage test for a colour slot (`+9120b9..+9120c3`): `owner != 0` and `(byte +0x62 | 2) == 3`. `None` when the byte was
    /// not read, so the test cannot be applied.
    pub(crate) fn binds_color(&self) -> Option<bool> {
        if self.address == 0 {
            return Some(false);
        }
        self.info_read.then(|| (self.info[2] | 2) == 3)
    }
}

impl Targets {
    /// Reads the owner blocks the setter copies (the closures read the memory; every value they return is the title's own words). Called by
    /// the hook after `decode`, so the blocks are the ones the setter reads at this very call. `color` reads 16 pairs at an address, `depth` 17.
    pub(crate) fn note_blocks(
        &mut self, mut color: impl FnMut(u64) -> Option<[u64; 16]>, mut depth: impl FnMut(u64) -> Option<[u64; 17]>,
    ) {
        let offset = if self.flags & 1 != 0 { COLOR_BLOCK_FLAGGED } else { COLOR_BLOCK };
        for slot in 0..8 {
            let owner = &mut self.colors[slot];
            if owner.binds_color() == Some(true) {
                self.bound |= 1 << slot;
                owner.block = color(owner.address.wrapping_add(offset));
            }
        }
        if self.depth.address != 0 {
            self.depth_block = depth(self.depth.address.wrapping_add(DEPTH_BLOCK));
        }
    }

    /// What the setter passes for colour slot `slot`.
    pub(crate) fn color_slot(&self, slot: usize) -> ColorSlot {
        let Some(owner) = self.colors.get(slot) else { return ColorSlot::Unread };
        match owner.binds_color() {
            Some(false) => ColorSlot::Null,
            Some(true) => owner.block.map_or(ColorSlot::Unread, ColorSlot::Bound),
            None => ColorSlot::Unread,
        }
    }

    /// What the setter passes for the depth owner.
    pub(crate) fn depth_slot(&self) -> DepthSlot {
        if self.depth.address == 0 {
            return DepthSlot::Null;
        }
        self.depth_block.map_or(DepthSlot::Unread, DepthSlot::Block)
    }

    /// The depth owner's format code the setter reads (`owner+0x1e0 & 3`, the value dword of the block's first pair), when the block was read.
    pub(crate) fn depth_format(&self) -> Option<u32> {
        self.depth_block.map(|block| (block[0] >> 32) as u32 & 3)
    }

    /// Builds the targets of one set. `owner` reads one owner object (it is called for non-null pointers only).
    pub(crate) fn decode(set: &[u8; SET_BYTES], mut owner: impl FnMut(u64) -> Owner) -> Targets {
        let qword = |at: usize| u64::from_le_bytes(set[at..at + 8].try_into().unwrap());
        let mut targets = Targets { flags: u32::from_le_bytes(set[0x48..0x4c].try_into().unwrap()), ..Targets::default() };
        for slot in 0..8 {
            let address = qword(slot * 8);
            targets.colors[slot] = if address == 0 { Owner::default() } else { owner(address) };
        }
        let depth = qword(0x40);
        targets.depth = if depth == 0 { Owner::default() } else { owner(depth) };
        targets
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Viewport {
    /// x0, y0, x1, y1 as the title asked.
    pub rect: [i32; 4],
    /// The same four values cut to 15 bits, which is what the title builds its scissor from. The scissor words the
    /// title also carries (their top bits) come from a template of its own (`Scissor::flags`).
    pub scissor: [u32; 4],
    /// Z scale and offset as the title's setter stores them (float bits): 1.0 and 0.0 for the rectangle setter, 0.5 and
    /// 0.5 for the alternate viewport.
    pub z: [u32; 2],
    /// The alternate viewport (`+913f10`) set this one.
    pub alternate: bool,
    /// The alternate viewport's extent word as the owner holds it (`owner+0x250`), whole, bits 14, 15, 30 and 31 included.
    /// The title's function keeps only 14 bits of each half (`and 0x3fff`, `bextr` 14 bits at bit 16) and does nothing
    /// with the other four (`ALTERNATE_IGNORED_BITS`), so the extent above is the title's own; the raw word is here so
    /// those four bits are recorded, not dropped unseen.
    pub alternate_word: Option<u32>,
    /// The top bits the viewport builder ORs into the two viewport scissor words (`template & 0x80008000`, dwords 1 and 3 of the 16 bytes at
    /// `eboot+0x2783670`: entries 6 and 7 of the viewport template, `+1d1f507`, `+1d1f50e`), read where the builder reads them. `None`: not read.
    pub flags: Option<[u32; 2]>,
}

/// The bits of the alternate viewport's extent word the title's own function ignores (bits 14 and 15 of the width half,
/// 30 and 31 of the height half): `+913f10` extracts 14 bits at bit 0 and 14 bits at bit 16 and reads nothing else of it.
pub(crate) const ALTERNATE_IGNORED_BITS: u32 = 0xc000_c000;

impl Viewport {
    /// The alternate extent word's bits the title ignores (zero when this is not an alternate viewport).
    pub(crate) fn alternate_ignored(&self) -> u32 {
        self.alternate_word.map_or(0, |word| word & ALTERNATE_IGNORED_BITS)
    }
}

/// `1.0f32` and `0.0f32`: what `+911e70` stores as the Z scale and offset.
pub(crate) const Z_RECT: [u32; 2] = [0x3f80_0000, 0];
/// `0.5f32` twice: what `+913f10` stores.
pub(crate) const Z_ALTERNATE: [u32; 2] = [0x3f00_0000, 0x3f00_0000];

/// Which setter wrote the scissor last.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ScissorWriter {
    #[default]
    None,
    Viewport,
    Override,
    ClipPush,
    ClipPop,
}

/// The scissor as the title states it, apart from the viewport.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Scissor {
    pub writer: ScissorWriter,
    /// x0, y0, x1, y1 cut to 15 bits.
    pub rect: [u32; 4],
    /// The top bits the title ORs into the two scissor words (`template & 0x80008000`, dwords 1 and 3 of its template),
    /// when the template was read.
    pub flags: [u32; 2],
    pub flags_read: bool,
    /// Entries on the clip stack after the last push or pop.
    pub clip_depth: u32,
    /// The clip stack could not be read at the last push or pop.
    pub clip_unread: bool,
}

/// What a clear states (`+9133f0`), as the title passes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClearEvent {
    /// Bit 0 colour, bit 1 depth, bit 2 stencil.
    pub flags: u32,
    /// The colour lanes `[xmm0.l0, xmm1.l0, xmm0.l1, xmm1.l1]` (float bits).
    pub color: [u32; 4],
    /// The depth request (`xmm2.l0`, float bits). A request below zero or NaN clears no depth.
    pub depth: u32,
    pub stencil: u32,
    /// The xmm lanes were handed to the handler.
    pub lanes_read: bool,
    /// Bit `i` set: colour slot `i` of the encoder is bound (`E+0x20..0x60`), when `slots_read`.
    pub color_slots: u8,
    pub slots_read: bool,
    /// The depth owner `E+0xa0` is bound, when `depth_read`.
    pub depth_bound: bool,
    pub depth_read: bool,
}

impl ClearEvent {
    /// Whether the depth aspect is cleared: asked, not below zero and not NaN, and a depth target bound.
    pub(crate) fn depth_cleared(&self) -> bool {
        let depth = f32::from_bits(self.depth);
        self.flags & 2 != 0 && depth >= 0.0 && self.depth_bound
    }

    /// Whether the stencil aspect is cleared: asked, the sign bit of the argument clear, and a depth target bound.
    pub(crate) fn stencil_cleared(&self) -> bool {
        self.flags & 4 != 0 && (self.stencil as i32) >= 0 && self.depth_bound
    }

    /// Whether the colour aspect is cleared: asked and at least one colour slot bound.
    pub(crate) fn color_cleared(&self) -> bool {
        self.flags & 1 != 0 && self.color_slots != 0
    }
}

/// A raster constructor call (`+902350`): its inputs, and what it returned. The constructor returns its preset by value
/// (the qword in `rax`, the two bias floats negated in `xmm0`); the caller stores both at the preset's address and the
/// raster setter later states that address. The constructor's entry hook (`+902357`) sees the inputs, its return hook
/// (`+9023b9`) sees the word, and the two are the same call because the function is a leaf (call order on one thread).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RasterInputs {
    pub mode: u32,
    pub cull: u32,
    /// The two bias floats the constructor was given (float bits).
    pub bias: [u32; 2],
    /// The qword the constructor returned (preset `+0`). Zero in a receipt whose return was not seen.
    pub word: u64,
    /// Another call with other inputs returned the same word and bias bits (so the preset says the same, and which of the
    /// two inputs built it is not known). The record keeps the newest inputs.
    pub ambiguous: bool,
}

impl RasterInputs {
    /// The bias bits a raster request carries for these inputs: the constructor stores the floats negated.
    pub(crate) fn request_bias(&self) -> [u32; 2] {
        self.bias.map(|bits| bits ^ 0x8000_0000)
    }
}

/// A depth constructor call (`+90245b`): the four register selectors, the output address and the eight stack arguments.
/// The hook runs on the title thread after the function's three pushes, before it reads its stack arguments, so the
/// slots are the title's own memory at the moment it reads them (`[rsp+0x20]` to `[rsp+0x58]` of the hooked instruction).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DepthInputs {
    pub output: u64,
    pub selectors: [u32; 4],
    /// The eight stack argument slots, raw qwords. The function reads a dword of slots 0 to 5 and 7 and a byte of slot 6.
    pub stack: [u64; 8],
    pub stack_read: bool,
}

impl DepthInputs {
    /// The values the function reads of its stack slots: the low dword of slots 0 to 5 and 7, the low byte of slot 6
    /// (`movzx esi, byte [rsp+0x50]`).
    pub(crate) fn stack_values(&self) -> [u32; 8] {
        let mut values = self.stack.map(|slot| slot as u32);
        values[6] &= 0xff;
        values
    }
}

/// The state the second part adds to an encoder's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ViewExtra {
    /// The target owner's size from `+912040`.
    pub bounds: [u32; 2],
    pub scissor: Scissor,
    /// The last clear and how many were stated since the encoder's command buffer began.
    pub clear: ClearEvent,
    pub clears: u32,
    /// The raster constructor inputs whose negated bias bits are the raster request's, when one matched.
    pub raster_inputs: Option<RasterInputs>,
    /// The depth constructor call whose output is the depth request's address, when one matched.
    pub depth_inputs: Option<DepthInputs>,
    /// The stencil reference the override put on both faces.
    pub stencil_override: Option<u8>,
}

/// What the command buffer level guards were told for one command buffer (a draw outside the encoder layer reads them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CbState {
    /// The indirect argument buffer address (`SetBaseIndirectArgs`).
    pub base_args: Option<u64>,
    /// The index buffer address (`SetIndexBuffer`).
    pub index_base: Option<u64>,
    /// The index count (`SetIndexCount`).
    pub index_count: Option<u32>,
    /// The index size code (`SetIndexType`): 0 sixteen bit, 1 thirty-two bit.
    pub index_size: Option<u32>,
    /// The instance count set before a toolkit draw.
    pub instances: Option<u32>,
}

/// The arguments the SDK toolkit's draw functions were called with: six integer registers and the stack slots the function
/// reads, all raw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ToolkitArgs {
    pub seen: bool,
    /// `rdi, rsi, rdx, rcx, r8, r9`.
    pub regs: [u64; 6],
    /// How many stack argument slots the function reads (from its code: `+1d21410` none, `+1d24b00` two, the dwords at
    /// `[rbp+0x10]` and `[rbp+0x18]`).
    pub stack_count: u8,
    /// The slots, raw qwords read at entry (`[rsp+8]`, `[rsp+0x10]`); the function reads the low dword of each.
    pub stack: [u64; 2],
    /// The slots were read (false when the function has none, or the stack pointer was not known).
    pub stack_read: bool,
}

/// What a draw outside the encoder layer adds to its record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrawExtra {
    /// The `SITES` index of the hook that saw the draw (`sites::NO_SITE` for an encoder layer draw).
    pub site: u16,
    /// The guard's modifier argument (its top three bits clear: the guard skips the draw).
    pub modifier: u64,
    /// Indirect forms: the offset into the argument buffer, the argument buffer's base address, the stride (the multi form
    /// only: the single forms pass none), the maximum count and the count's address (0: none).
    pub offset: u32,
    pub base_args: Option<u64>,
    pub stride: u32,
    pub max_count: u32,
    pub count_address: u64,
    pub toolkit: ToolkitArgs,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Blend {
    /// The control word of each slot, as the title stores it.
    pub controls: [u64; 8],
    /// Bit `i` set: slot `i` was requested on this encoder.
    pub seen: u8,
    pub write_mask: u32,
    pub mask_seen: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Raster {
    /// The prepared word (`preset+0`), kept as the title stores it.
    pub word: u64,
    /// The two bias floats' bits (`preset+8`, `+0xc`).
    pub bias: [u32; 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DepthState {
    /// The four prepared qwords of the preset, kept as the title stores them.
    pub words: [u64; 4],
    /// The stencil reference (`dl`), both faces.
    pub reference: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IndexState {
    /// The buffer address: base low 32 bits and the low 16 bits of the second word.
    pub base: u64,
    /// The second word, whole (its bits above 16 carry the index width).
    pub high: u32,
    /// The buffer's index count as requested.
    pub count: u32,
    /// Bytes per index: 4 when the width field (`high & 0x3fff0000`) equals `0x40000`, else 2.
    pub width: u8,
}

/// One copy of a table into the card's memory (`+912e60`). Addresses only: the bytes are not read here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopyEvent {
    pub destination: u64,
    pub source: u64,
    /// The destination's window (`edx`).
    pub window: u32,
    pub dwords: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct State {
    /// Bits of `SHADER..BINDINGS` set by a request on this encoder.
    pub have: u32,
    pub vertex: ShaderRef,
    pub pixel: ShaderRef,
    pub targets: Targets,
    pub viewport: Viewport,
    pub blend: Blend,
    pub raster: Raster,
    pub depth: DepthState,
    pub index: IndexState,
    /// The last four copies, oldest overwritten first (`copies[(copy_count - 1) % 4]` is the newest).
    pub copies: [CopyEvent; 4],
    pub copy_count: u32,
    pub view: ViewExtra,
}

/// A clip or scissor entry `x0, x1, y0, y1` as the scissor `x0, y0, x1, y1` cut to 15 bits.
pub(crate) fn entry_rect(entry: [u32; 4]) -> [u32; 4] {
    [entry[0], entry[2], entry[1], entry[3]].map(|v| v & 0x7fff)
}

/// The title's unsigned intersection of two clip entries: the larger low edges, the smaller high edges.
pub(crate) fn intersect(top: [u32; 4], pushed: [u32; 4]) -> [u32; 4] {
    [top[0].max(pushed[0]), top[1].min(pushed[1]), top[2].max(pushed[2]), top[3].min(pushed[3])]
}

/// What a pop to an empty stack shows: the full 0x4000 square.
pub(crate) const EMPTY_CLIP: [u32; 4] = [0, 0x4000, 0, 0x4000];

impl State {
    pub(crate) fn set_shader_pair(&mut self, vertex: ShaderRef, pixel: ShaderRef) {
        self.vertex = vertex;
        self.pixel = pixel;
        self.have |= SHADER;
    }

    /// `+914280`: the vertex stage only, the pixel stage unbound.
    pub(crate) fn set_vertex_only(&mut self, vertex: ShaderRef) {
        self.vertex = vertex;
        self.pixel = ShaderRef::default();
        self.have |= SHADER;
    }

    /// The wrappers the encoder holds now, for the title's own skip rule (same wrappers, same binding).
    pub(crate) fn wrappers(&self) -> Option<(u64, u64)> {
        (self.have & SHADER != 0).then_some((self.vertex.wrapper, self.pixel.wrapper))
    }

    pub(crate) fn set_targets(&mut self, targets: Targets) {
        self.targets = targets;
        self.have |= TARGETS;
    }

    pub(crate) fn set_viewport(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        let rect = [x0, y0, x1, y1];
        self.viewport = Viewport {
            rect, scissor: rect.map(|v| v as u32 & 0x7fff), z: Z_RECT, alternate: false, alternate_word: None, flags: None,
        };
        self.view.scissor.writer = ScissorWriter::Viewport;
        self.view.scissor.rect = self.viewport.scissor;
        self.have |= VIEWPORT;
    }

    /// The top bits the viewport builder ORs into the viewport scissor words (`None`: the template could not be read).
    pub(crate) fn note_viewport_flags(&mut self, flags: Option<[u32; 2]>) {
        if flags.is_some() {
            self.viewport.flags = flags;
        }
    }

    /// The top bits the title's scissor writers OR into their words, read from the template at the moment the writer ran
    /// (`None`: the template could not be read, and the scissor says so by leaving `flags_read` as it was).
    pub(crate) fn note_scissor_flags(&mut self, flags: Option<[u32; 2]>) {
        if let Some(flags) = flags {
            self.view.scissor.flags = flags;
            self.view.scissor.flags_read = true;
        }
    }

    /// `+913f10`: `(0, 0, width, height)` with the Z scale and offset 0.5, 0.5. The scissor is not touched. `word` is the
    /// extent word the owner holds, whole; `width` and `height` are what the title makes of it.
    pub(crate) fn set_alternate_viewport(&mut self, width: u32, height: u32, word: u32) {
        let rect = [0, 0, width as i32, height as i32];
        self.viewport = Viewport {
            rect, scissor: rect.map(|v| v as u32 & 0x7fff), z: Z_ALTERNATE, alternate: true, alternate_word: Some(word), flags: None,
        };
        self.have |= VIEWPORT | ALT_VIEWPORT;
    }

    /// `+912040`: the target owner's width and height.
    pub(crate) fn set_bounds(&mut self, width: u32, height: u32) {
        self.view.bounds = [width, height];
        self.have |= BOUNDS;
    }

    /// `+992fdf`: the override rectangle `x0, x1, y0, y1` as the object holds it.
    pub(crate) fn set_scissor_override(&mut self, entry: [u32; 4], flags: Option<[u32; 2]>) {
        self.set_scissor(ScissorWriter::Override, entry_rect(entry), flags);
        self.have |= SCISSOR_OVERRIDE;
    }

    /// `+ddb750`: `depth_after` entries on the stack, the new top `entry` (`x0, x1, y0, y1`, already intersected).
    pub(crate) fn set_clip_push(&mut self, depth_after: u32, entry: [u32; 4], flags: Option<[u32; 2]>) {
        self.set_scissor(ScissorWriter::ClipPush, entry_rect(entry), flags);
        self.view.scissor.clip_depth = depth_after;
        self.view.scissor.clip_unread = false;
        self.have |= CLIP;
    }

    /// `+ddb990`: `depth_after` entries remain and the entry below the old top (`EMPTY_CLIP` when none) is the scissor.
    pub(crate) fn set_clip_pop(&mut self, depth_after: u32, entry: [u32; 4], flags: Option<[u32; 2]>) {
        self.set_scissor(ScissorWriter::ClipPop, entry_rect(entry), flags);
        self.view.scissor.clip_depth = depth_after;
        self.view.scissor.clip_unread = false;
        self.have |= CLIP;
    }

    /// The clip stack could not be read: the depth is unknown and says so.
    pub(crate) fn clip_lost(&mut self) {
        self.view.scissor.clip_unread = true;
        self.have |= CLIP;
    }

    fn set_scissor(&mut self, writer: ScissorWriter, rect: [u32; 4], flags: Option<[u32; 2]>) {
        let scissor = &mut self.view.scissor;
        scissor.writer = writer;
        scissor.rect = rect;
        if let Some(flags) = flags {
            scissor.flags = flags;
            scissor.flags_read = true;
        }
    }

    /// `+9133f0`.
    pub(crate) fn note_clear(&mut self, event: ClearEvent) {
        self.view.clear = event;
        self.view.clears = self.view.clears.wrapping_add(1);
        self.have |= CLEAR;
    }

    /// `+a579f0`: the reference that replaces both faces'.
    pub(crate) fn set_stencil_override(&mut self, reference: u8) {
        self.view.stencil_override = Some(reference);
        self.have |= STENCIL_OVERRIDE;
    }

    /// The index request the command buffer level guards stated, for a draw whose encoder never made an index request.
    pub(crate) fn adopt_cb_index(&mut self, cb: &CbState) {
        if self.have & INDEX != 0 {
            return;
        }
        let (Some(base), Some(count)) = (cb.index_base, cb.index_count) else { return };
        let width = if cb.index_size == Some(1) { 4 } else { 2 };
        self.index = IndexState { base, high: (base >> 32) as u32, count, width };
        self.have |= INDEX;
    }

    /// `+9113a0`: one control word to all eight slots, and the write mask.
    pub(crate) fn set_blend_all(&mut self, control: u64, write_mask: u32) {
        self.blend.controls = [control; 8];
        self.blend.seen = 0xff;
        self.blend.write_mask = write_mask;
        self.blend.mask_seen = true;
        self.have |= BLEND;
    }

    /// `+9116d0`: slots 0 to 4, and the write mask. Slots 5 to 7 keep what they held.
    pub(crate) fn set_blend_five(&mut self, controls: [u64; 5], write_mask: u32) {
        for (slot, control) in controls.into_iter().enumerate() {
            self.blend.controls[slot] = control;
            self.blend.seen |= 1 << slot;
        }
        self.blend.write_mask = write_mask;
        self.blend.mask_seen = true;
        self.have |= BLEND;
    }

    pub(crate) fn set_raster(&mut self, word: u64, bias: [u32; 2]) {
        self.raster = Raster { word, bias };
        self.view.raster_inputs = None;
        self.have = (self.have | RASTER) & !RASTER_INPUTS;
    }

    /// The raster constructor call whose negated bias bits are this request's (`inputs` is the thread's newest match).
    pub(crate) fn join_raster_inputs(&mut self, inputs: RasterInputs) {
        self.view.raster_inputs = Some(inputs);
        self.have |= RASTER_INPUTS;
    }

    /// A depth request sends its own stencil references (`+911b81..+911c1b`), so an override stated before it is replaced: the override a
    /// draw sees is only one stated after the newest depth request (owner G488, unit FW2: the registers follow queue order).
    pub(crate) fn set_depth(&mut self, words: [u64; 4], reference: u8) {
        self.depth = DepthState { words, reference };
        self.view.depth_inputs = None;
        self.view.stencil_override = None;
        self.have = (self.have | DEPTH) & !(DEPTH_INPUTS | STENCIL_OVERRIDE);
    }

    /// The depth constructor call whose output is the request's address.
    pub(crate) fn join_depth_inputs(&mut self, inputs: DepthInputs) {
        self.view.depth_inputs = Some(inputs);
        self.have |= DEPTH_INPUTS;
    }

    /// `+9142c0`: the three words of an index request (base low, base high and width bits, count).
    pub(crate) fn set_index(&mut self, low: u32, high: u32, count: u32) {
        let width = if high & 0x3fff_0000 == 0x4_0000 { 4 } else { 2 };
        self.index = IndexState { base: u64::from(low) | (u64::from(high & 0xffff) << 32), high, count, width };
        self.have |= INDEX;
    }

    pub(crate) fn note_copy(&mut self, event: CopyEvent) {
        self.copies[(self.copy_count % 4) as usize] = event;
        self.copy_count = self.copy_count.wrapping_add(1);
        self.have |= BINDINGS;
    }

    /// The copies seen, newest first (at most four).
    pub(crate) fn recent_copies(&self) -> Vec<CopyEvent> {
        let seen = self.copy_count.min(4);
        (0..seen).map(|back| self.copies[((self.copy_count - 1 - back) % 4) as usize]).collect()
    }
}

/// One draw, as the title's encoder layer stated it, with the state its encoder held at that moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DrawRecord {
    /// Draw number since the hooks were installed (all threads).
    pub order: u64,
    /// `gpu::FRAMES` when the draw was stated.
    pub flip: u64,
    pub thread: u32,
    pub kind: DrawKind,
    pub encoder: u64,
    pub command_buffer: u64,
    /// The title's primitive selector.
    pub primitive: u32,
    /// The index offset (`DrawIndexOffset` forms), 0 for the auto form.
    pub first_index: u32,
    /// Vertices (auto form) or indices.
    pub count: u32,
    pub instances: u32,
    /// The needed state no request on this encoder had set.
    pub missing: u32,
    pub state: State,
    /// What a draw outside the encoder layer adds (default for an encoder layer draw).
    pub extra: DrawExtra,
    /// What VGT_INDEX_TYPE held on the draw's command buffer when the draw's AGC import wrote its packet: the last value any of the title's
    /// index type writes made there in queue order (`feed::note_index_type`), filled when the record is bound. `None` before the join, or when
    /// the command buffer had none since its flip began.
    pub index_type: Option<u32>,
}

impl DrawRecord {
    pub(crate) fn new(
        order: u64, flip: u64, thread: u32, kind: DrawKind, encoder: u64, command_buffer: u64,
        primitive: u32, first_index: u32, count: u32, instances: u32, state: &State,
    ) -> DrawRecord {
        DrawRecord {
            order, flip, thread, kind, encoder, command_buffer, primitive, first_index, count, instances,
            missing: kind.required() & !state.have,
            state: *state,
            extra: DrawExtra { site: super::sites::NO_SITE, ..DrawExtra::default() },
            index_type: None,
        }
    }

    pub(crate) fn with_extra(mut self, extra: DrawExtra) -> DrawRecord {
        self.extra = extra;
        self
    }

    pub(crate) fn complete(&self) -> bool {
        self.missing == 0
    }

    /// The Vulkan topology of the title's primitive selector, or the existing table's named reason (rectangle and quad
    /// lists have none: they need the expansion the draw lane owns).
    pub(crate) fn topology(&self) -> Result<vk::PrimitiveTopology, &'static str> {
        crate::gpu::native_pass::tables::primitive_topology(self.primitive).map_err(|unsupported| unsupported.0)
    }
}
