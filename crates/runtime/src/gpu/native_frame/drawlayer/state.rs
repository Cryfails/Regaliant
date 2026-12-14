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

const FIELD_NAMES: [(u32, &str); 8] = [
    (SHADER, "shader"),
    (TARGETS, "targets"),
    (VIEWPORT, "viewport"),
    (BLEND, "blend"),
    (RASTER, "raster"),
    (DEPTH, "depth"),
    (INDEX, "index"),
    (BINDINGS, "bindings"),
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
}

impl DrawKind {
    /// What a draw of this kind needs the encoder to have been told.
    pub(crate) fn required(self) -> u32 {
        let base = SHADER | TARGETS | VIEWPORT | BLEND | RASTER | DEPTH;
        match self {
            DrawKind::Auto => base,
            DrawKind::IndexOffset | DrawKind::IndexOffsetInstanced => base | INDEX,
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
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Targets {
    pub colors: [Owner; 8],
    pub depth: Owner,
    /// The set's flag dword (`set+0x48`).
    pub flags: u32,
}

/// The first 80 bytes of an attachment set, as the title lays them out.
pub(crate) const SET_BYTES: usize = 0x50;

impl Targets {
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
    /// title also carries (their top bits) come from a template of its own and are not read.
    pub scissor: [u32; 4],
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
}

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
        self.viewport = Viewport { rect, scissor: rect.map(|v| v as u32 & 0x7fff) };
        self.have |= VIEWPORT;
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
        self.have |= RASTER;
    }

    pub(crate) fn set_depth(&mut self, words: [u64; 4], reference: u8) {
        self.depth = DepthState { words, reference };
        self.have |= DEPTH;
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
        }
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
