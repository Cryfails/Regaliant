//! The draw layer's hook sites and their fingerprints (title build PPSA01341 01.007.000).
//!
//! Every site is a spot in the title's own encoder layer, a layer above the AGC calls. The bytes the hook
//! displaces and a window of the title code around it are both fingerprinted (FNV-1a, `titlefix::fnv1a`). A site
//! whose bytes differ is refused by name and so is its whole group, so another title build never gets a hook that
//! reads a layout it was not checked against.
//!
//! How each site was proven (read-only disassembly of the shipped image, the same bytes the hashes are taken from):
//!
//! * Encoder layer functions (`E` is the encoder object in `rdi`, `[E]` its command buffer, `E+8` a force byte):
//!   - `+914510` full-screen helper: `esi` primitive selector, `edx` vertex count, then `DrawIndexAuto(cb, count, modifier)`.
//!   - `+914360` and `+914430`: `esi` primitive, `edx` index offset, `ecx` index count, and for `+914430` `r8d` instance
//!     count (the title sets the number of instances around its `DrawIndexOffset(cb, offset, count, modifier)` call, whose
//!     argument order is the HLE's `sceAgcDcbDrawIndexOffset`).
//!   - `+914200` shader header: `rsi` vertex wrapper, `rdx` pixel wrapper (a wrapper holds the header pointer); `+914280`
//!     vertex only.
//!   - `+912080` attachments: `rsi` points at 8 colour owner pointers, the depth owner at `+0x40` and a flag dword at `+0x48`;
//!     an owner holds format, type, usage, AA and view bytes at `+0x60` and its width and height at `+0x264`.
//!   - `+911e70` viewport: `esi, edx, ecx, r8d` are x0, y0, x1, y1; the title derives its scissor from the low 15 bits.
//!   - `+9113a0` blend broadcast: the qword at `rsi` goes to all 8 slots, the dword at `rsi+8` is the write mask.
//!   - `+9116d0` blend five slots: qwords at `rsi+0..0x20` go to slots 0 to 4, the dword at `rsi+0x28` is the write mask.
//!   - `+911900` raster: prepared qword at `rsi`, bias floats at `rsi+8` and `rsi+0xc`.
//!   - `+911ab0` depth and stencil: four prepared qwords at `rsi`, `dl` the stencil reference.
//!   - `+9142c0` index: `rsi` points at base low, base high and width bits, and the buffer count.
//!   - `+912e60` copy body (also reached by the wrapper `+9131c0`, which forwards its arguments unchanged): `rsi`
//!     destination, `edx` its window, `rcx` source, `r8d` dwords.
//! * Material and sampler sites inside the loops that fill a material block and the renderer's sampler table:
//!   - `+a82534` copies one 32-byte image descriptor from the texture object (`rdi+0xbc`) to `rax+rsi*4`.
//!   - `+905654` stores the two qwords the sampler constructor returned (`rax`, `rdx`) into the table at `rcx+0x20`. The
//!     constructor call at `+905644` is a relative call and cannot be displaced, so the store after it is the hook.
//! * Loader sites (counts only): `+ac1383` the mesh factory returns its mesh, `+8b15d3` a wrapper publication ends
//!   (`rbx` the wrapper, state byte at `+0x6c` and payload at `+0x20`), `+8aa45f` the payload of a wrapper (`rsi`) is cleared.
//!
//! Second part (the call sites, the state setters and the sampler stores; unit F2):
//!
//! * Draw call sites. The title issues every draw that is not in the encoder layer through a guard (`+1d0b050` and its
//!   neighbours: they return without drawing when the top three bits of the modifier argument are 0, and otherwise issue
//!   the AGC draw). A guard's entry is already owned by the port's own readers, so the near call to it is the hook:
//!   `HookReplay::TailCall` retargets the call to the trampoline, which jumps on to the guard with the title's own return
//!   address. The site is known by its rva, and the registers are the guard's arguments (System V): `rdi` command buffer,
//!   then per guard:
//!   - `+1d0b050` DrawIndexAuto: `esi` count, `rdx` modifier. Callers hooked: the rectangle helper `+913c7d` (3 vertices,
//!     primitive selector 7 fixed by the function), the SDK toolkit `+1d21659` and `+1d25029`.
//!   - `+1d0b070` DrawIndexOffset: `esi` offset, `edx` count, `rcx` modifier (decals `+adae38`, `+adaeb8`).
//!   - `+1d0b080` DrawIndirect: `esi` offset into the argument buffer, `rdx` modifier (fur `+a4230e`, particles `+a9b9de`).
//!   - `+1d0b110` DrawIndexIndirect: same registers (fur `+a417c2`, virtual geometry `+a578d1`, mesh particles `+a9ccd1`,
//!     the first family's `+ad8f11` and `+ad9587`).
//!   - `+1d0b0d0` DrawIndexIndirectMulti: `esi` offset, `edx` max count, `rcx` count address, `r8d` stride, `r9` modifier
//!     (the second family `+a2a20a` passes 3, 0 and 0x14). The count itself stays on the GPU.
//!   - The argument buffer address is set before the draw by `SetBaseIndirectArgs` (`+1d0b1c0`: `rdi` command buffer, `rsi`
//!     address; a five byte plain entry `mov rdx,rsi; xor esi,esi`, callers `+a2a1e4 +a417a7 +a422cf +a57c3e +a9b99c
//!     +a9cc9e +ab6297 +ad8cbf` and a tail jump at `+a57692`). The index buffer is set by `+1d0b1f0` (address in `rsi`),
//!     `+1d0b200` (count in `esi`) and `+1d0b1e0` (size code in `esi`: 0 sixteen bit, 1 thirty-two bit). Their call sites
//!     are hooked (`+ab61ff +ab620d +ab623f` first family, `+ad8e6f +ad8e7a +ad8ebb` second). The encoder's own index
//!     request (`+9142c0`) is the FE hook. The only calls of `+1d0b210` (instance count, `esi`) that set more than one are
//!     the two toolkit sites (`+1d2163d`, `+1d2500d`); every other caller sets 1 after the draws.
//!   - The toolkit draws (`+1d21410`, `+1d24b00` are the functions) set their state through AGC register packets, not
//!     the encoder, so the entry hooks keep the six register arguments raw and the draw record says the state is in
//!     packets (`DrawKind::ToolkitAuto` needs nothing from the encoder). The entry hook runs on the title thread at the
//!     function's first instruction (`55 48 89 e5 41 57`: `push rbp; mov rbp,rsp; push r15`), so the stack argument
//!     slots are title memory the function reads itself a few instructions later: `[rbp+0x10]` and `[rbp+0x18]` are, at
//!     entry, `[rsp+8]` and `[rsp+0x10]` (the return address is at `[rsp]`, and `push rbp` moves `rbp` 8 below it).
//!     `+1d24b00` reads two (`mov r15d,[rbp+0x10]` and `mov esi,[rbp+0x18]` in its first ten instructions, compared with
//!     each other like the `r8d`, `r9d` pair) and nothing else above its frame up to its last `ret` at `+1d24f91` and its
//!     cold tail to `+1d25194`. `+1d21410` reads none: its body up to the `ret` at `+1d216ff` has no `[rbp+n]` with n above
//!     8 and no `[rsp+n]` at all, so it takes only its six register arguments (`Site::detail`, `stack_args_of`).
//!   - A draw that is not an encoder draw finds its encoder state by command buffer (`slot.command_buffer == rdi`).
//! * State setters (`E` the encoder in `rdi` unless noted):
//!   - `+912040` target bounds: `rsi` owner, width and height at `+0x264/+0x268`; the setter then jumps to the viewport
//!     setter, whose hook (FE) records the rectangle.
//!   - `+913f10` alternate viewport: owner `rsi`, taken when the byte at `+0x1e3` has bit 5, extent word at `+0x250`
//!     (`w = (v & 0x3fff) + 1`, `h = ((v >> 16) & 0x3fff) + 1`), z scale and offset 0.5 and 0.5, scissor untouched.
//!     What the title does with bits 14, 15, 30 and 31 of the word: nothing. The function loads it once (`mov r15d,[r14+0x250]`
//!     at `+914031`), takes 14 bits at bit 16 with `bextr r14d,r15d,0xe10` (start 0x10, length 0x0e) and 14 bits at bit 0
//!     with `and r15d,0x3fff`, and no other instruction of it reads the word (the layout is two 14 bit fields at bits 0 and
//!     16, with the top two bits of each half unused). A scan of every function that tests the owner's flag byte `+0x1e3`
//!     found no other reader. So the extent is the title's own; the hook also keeps the raw word and the four ignored bits
//!     (`Viewport::alternate_word`, `alternate_ignored`).
//!   - `+992fdf` scissor override: `rax` holds x0, x1, y0, y1 at `+0x3c/+0x40/+0x44/+0x48`, `r15` is `E`. The span is
//!     `mov edi,[rax+0x3c]; mov edx,0x7fff`.
//!   - `+ddb750` clip push and `+ddb990` clip pop: `rdi` the stack owner (begin `+0x1e8`, end `+0x1f0`, 16 byte entries
//!     x0, x1, y0, y1), push `esi, ecx, edx, r8d = x0, x1, y0, y1` and holder `r9`, pop holder `rsi`; `E` is the qword
//!     at the holder. A push intersects with the top entry (unsigned max of the low edges, min of the high); a pop shows
//!     the entry below, or (0, 0x4000, 0, 0x4000) when the stack empties.
//!   - Scissor top bits: every writer (the viewport setter `+911e70` at `+911f6b`, the override at `+992fd8`, the clip push
//!     and pop in `+ddb8c5`, `+ddb9da`, `+ddba22`, `+ddcb63`) ORs `template & 0x80008000` into its words, dwords 1 and 3 of
//!     the 16 byte object at eboot+0x2783420. The hooks read the template where the title reads it, every time. The
//!     title writes it in exactly one place (`vmovdqu [rip+..],xmm0` at `+1d089ea`, inside the registry loader `+1d064b0`,
//!     which has one caller at `+1d09619`, in the once guarded step `+1d09590` whose state word `0x334a8bc` only goes
//!     0, 1, 2 and is never reset); the other ten references are reads. Reading it each time costs one 16 byte read and
//!     makes no assumption about when that step has run.
//!   - `+9133f0` clear: `esi` flags (bit 0 colour, 1 depth, 2 stencil), `edx` stencil, `xmm0.l0, xmm1.l0, xmm0.l1, xmm1.l1`
//!     the colour, `xmm2.l0` the depth the title passes on as `1.0 - depth`; colour slots at `E+0x20..0x60`, depth owner
//!     at `E+0xa0`.
//!   - `+902357` raster constructor entry (`esi` mode, `edx` cull, `xmm0.l0` and `xmm1.l0` the two bias floats). The
//!     function (`+902350`) is a leaf that returns its preset by value: `rax` the word, `xmm0` the two floats negated, and
//!     the caller stores both at the preset's address (`mov [rbx+0x128],rax; vmovlps [rbx+0x130],xmm0`). The return hook
//!     `+9023b9` (`vxorps xmm0,xmm0,xmm1; or rax,rdx`, seven plain bytes before the `ret`) sees `rax` (low dword) and `rdx`
//!     (high dword, already shifted), so the word is `rax | rdx`; paired with the entry hook of the same call on the same
//!     thread it gives the inputs of every returned preset (`presets`). The raster setter's `rsi` is the address of that
//!     stored preset (`[0x2f0a5f8]+0x128`), so the setter joins by the whole content (word and both bias bit patterns).
//!   - `+90245b` depth constructor (`rdi` output, `edx, ecx, r8d, r9d` four selectors and eight stack arguments). The
//!     hook is after the function's three pushes (`push rbp; push r14; push rbx` at `+902450`), so the stack slots are
//!     `[rsp+0x20]` to `[rsp+0x58]` of the hooked instruction (slot 6 at `[rsp+0x50]` is read as a byte, the others as
//!     dwords) and are read before the function reads them. The setter `+911ab0` is passed the output address
//!     (`[0x2f0a5f8]+0x338`), which is the join key.
//!   - `+a579f0` stencil override: `sil` replaces both stencil references.
//! * Sampler stores. `+902550` (the sampler constructor, a pure function) has 45 call sites; after each the title stores the
//!   two qwords it returned (`rax`, `rdx`) into a table. The 20 renderer slots are the sites that store into the table at
//!   `[rbx+0x578]` at offsets 0, 0x10 .. 0x130 (`+9055c6` to `+905a98`); the other 25 build other tables (`+a141bb` to
//!   `+a144d9`, `+a91e82`, `+dd95f0` to `+dd9795`, `+ddcdd7` to `+ddcfa7`, `+ddcfa7`). Each hook is the two stores after
//!   the call; `Site::detail` holds the base register and displacement of the first store.

/// One hook per variant. The discriminant is the argument the trampoline passes to the handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Hook {
    DrawAuto = 0,
    DrawIndex = 1,
    DrawIndexInstanced = 2,
    ShaderPair = 3,
    ShaderVertexOnly = 4,
    Targets = 5,
    Viewport = 6,
    BlendAll = 7,
    BlendFive = 8,
    Raster = 9,
    Depth = 10,
    Index = 11,
    Copy = 12,
    TextureDescriptor = 13,
    Sampler = 14,
    MeshFactory = 15,
    MeshReady = 16,
    MeshFree = 17,
    // Second part (unit F2).
    DrawIndirect = 18,
    DrawIndexIndirect = 19,
    DrawIndexIndirectMulti = 20,
    DrawIndexOffsetCall = 21,
    DrawToolkit = 22,
    DrawRect = 23,
    ToolkitEntry = 24,
    SetBaseArgs = 25,
    SetIndexBase = 26,
    SetIndexCount = 27,
    SetIndexType = 28,
    SetInstances = 29,
    TargetBounds = 30,
    AlternateViewport = 31,
    ScissorOverride = 32,
    ClipPush = 33,
    ClipPop = 34,
    Clear = 35,
    RasterCtor = 36,
    DepthCtor = 37,
    StencilOverride = 38,
    // Unit F3.
    RasterCtorReturn = 39,
}

/// Hooks are installed and refused by group, so one wrong fingerprint takes out only its group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Group {
    Encoder,
    Material,
    Loader,
    /// The draw call sites outside the encoder layer, the toolkit entries and the command buffer level setters.
    Draws,
    /// The viewport, scissor, clip, clear, constructor and stencil setters the encoder group does not cover.
    State,
    /// The 19 renderer sampler stores that the encoder layer's `+905654` does not cover (20 slots in all).
    Samplers,
    /// The 25 sampler stores into the title's other tables.
    Tables,
}

pub(crate) const GROUPS: [Group; 7] =
    [Group::Encoder, Group::Material, Group::Loader, Group::Draws, Group::State, Group::Samplers, Group::Tables];

impl Group {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Group::Encoder => "encoder",
            Group::Material => "material",
            Group::Loader => "loader",
            Group::Draws => "draws",
            Group::State => "state",
            Group::Samplers => "samplers",
            Group::Tables => "tables",
        }
    }
}

/// A hook site: the displaced span (`rva`, `len`, `hash`) and a window of title code around it (`context`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Site {
    pub hook: Hook,
    pub group: Group,
    pub rva: u64,
    pub len: usize,
    pub hash: u64,
    pub context: (u64, usize, u64),
    pub replay: Replay,
    /// Bit `i` set: the trampoline hands the handler `xmm<i>` (the clear and the raster constructor read them).
    pub xmm: u8,
    /// A number the handler needs about the site: a sampler store's base register (bits 16 and up) and displacement
    /// (low 16 bits), the toolkit function a draw belongs to (0 or 1, the low bit). For the two sites that read stack
    /// argument slots (the toolkit entries and the depth constructor): the slot count in bits 8 to 15 and the byte offset
    /// of the first slot from the hooked instruction's `rsp` in bits 16 and up (`stack_detail`, `stack_args_of`).
    pub detail: u32,
}

/// How the patcher takes the span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Replay {
    /// The span is whole plain instructions, replayed from the trampoline.
    Plain,
    /// The span is one near call (`HookReplay::TailCall { prefix: 0 }`): the call is retargeted to the trampoline.
    CallSite,
}

/// The `arg` value of a hook that belongs to no site.
pub(crate) const NO_SITE: u16 = u16::MAX;

#[allow(clippy::too_many_arguments)]
pub(crate) const fn site(
    hook: Hook, group: Group, rva: u64, len: usize, hash: u64, context: (u64, usize, u64), replay: Replay, xmm: u8,
    detail: u32,
) -> Site {
    Site { hook, group, rva, len, hash, context, replay, xmm, detail }
}

/// The `detail` of a site that reads `count` stack argument slots starting `first` bytes above the hooked instruction's `rsp`.
pub(crate) const fn stack_detail(count: u32, first: u32) -> u32 {
    (count << 8) | (first << 16)
}

/// How many stack argument slots a site reads, and the byte offset of the first from the hooked instruction's `rsp`.
/// `(0, 0)` for a site that reads none.
pub(crate) fn stack_args_of(site: &Site) -> (usize, u64) {
    if !matches!(site.hook, Hook::ToolkitEntry | Hook::DepthCtor) {
        // Another hook's `detail` means something else (a sampler store's displacement, for one).
        return (0, 0);
    }
    let count = ((site.detail >> 8) & 0xff) as usize;
    if count == 0 { (0, 0) } else { (count, u64::from(site.detail >> 16)) }
}

const PROLOGUE: u64 = 0x82d7_5a35_aabe_38aa; // push rbp; mov rbp,rsp; push r15
const PROLOGUE_R14: u64 = 0x82d7_5b35_aabe_3a5d; // push rbp; mov rbp,rsp; push r14

const fn entry(hook: Hook, rva: u64, hash: u64, body_len: usize, body_hash: u64) -> Site {
    site(hook, Group::Encoder, rva, 6, hash, (rva, body_len, body_hash), Replay::Plain, 0, 0)
}

/// The encoder layer, material and loader sites of the first part come first (a hook's number is its index there).
pub(crate) const FIRST_PART: usize = 18;

/// Every site of every group: the first part's 18, then the second part's.
pub(crate) const SITE_COUNT: usize = FIRST_PART + 78;

pub(crate) static SITES: [Site; SITE_COUNT] = [
    entry(Hook::DrawAuto, 0x914510, PROLOGUE, 237, 0x00cb_ed1e_06ad_e225),
    entry(Hook::DrawIndex, 0x914360, PROLOGUE, 199, 0x98ad_bd30_0a8a_5e68),
    entry(Hook::DrawIndexInstanced, 0x914430, PROLOGUE, 222, 0xcc59_f7b4_f9c7_eaeb),
    entry(Hook::ShaderPair, 0x914200, PROLOGUE, 125, 0x5ff9_42dd_5bdb_bf91),
    entry(Hook::ShaderVertexOnly, 0x914280, PROLOGUE_R14, 62, 0xdfea_dae2_baf5_02f4),
    entry(Hook::Targets, 0x912080, PROLOGUE, 1603, 0x1606_4a4e_5470_5684),
    entry(Hook::Viewport, 0x911e70, PROLOGUE, 460, 0xd550_6884_23f4_17f4),
    entry(Hook::BlendAll, 0x9113a0, PROLOGUE, 803, 0x4147_8401_5a66_a7d8),
    entry(Hook::BlendFive, 0x9116d0, PROLOGUE, 550, 0xba47_2b8d_93d1_c072),
    entry(Hook::Raster, 0x911900, PROLOGUE, 422, 0x4f47_b7ca_8849_c807),
    entry(Hook::Depth, 0x911ab0, PROLOGUE, 424, 0x417e_4074_f731_db48),
    entry(Hook::Index, 0x9142c0, PROLOGUE, 157, 0x0629_160a_7545_e711),
    entry(Hook::Copy, 0x912e60, PROLOGUE, 807, 0x394e_25a2_28f2_28df),
    site(
        Hook::TextureDescriptor, Group::Material, 0xa82534, 8, 0x35f1_9a20_2a13_915d,
        (0xa82530, 26, 0x45f9_20ae_54a6_7622), Replay::Plain, 0, 0,
    ),
    // The store at `[rcx+0x20]` (`mov [rcx+0x20],rax; mov [rcx+0x28],rdx`): base register rcx (1), displacement 0x20.
    site(
        Hook::Sampler, Group::Material, 0x905654, 8, 0x206d_e405_e360_4bb9,
        (0x905644, 24, 0x68ac_6c60_9f34_9d3f), Replay::Plain, 0, 0x1_0020,
    ),
    site(
        Hook::MeshFactory, Group::Loader, 0xac1383, 7, 0xe5c0_85a5_3f9f_9d7e,
        (0xac137c, 14, 0xa61f_13f4_54d4_ec30), Replay::Plain, 0, 0,
    ),
    site(
        Hook::MeshReady, Group::Loader, 0x8b15d3, 5, 0x083a_7fbe_5c11_0124,
        (0x8b15ca, 18, 0xbb94_1ec7_aa86_a1b2), Replay::Plain, 0, 0,
    ),
    site(
        Hook::MeshFree, Group::Loader, 0x8aa45f, 8, 0x67fc_20d8_cac6_3e06,
        (0x8aa450, 26, 0x7036_182c_81ca_ae63), Replay::Plain, 0, 0,
    ),
    site(Hook::DrawIndexIndirectMulti, Group::Draws, 0xa2a20a, 5, 0xed51acc8ca00ce6d, (0xa2a1f2, 29, 0xc0e9aa44c082d73e), Replay::CallSite, 0, 0x0), // draw a2a20a
    site(Hook::DrawIndexIndirect, Group::Draws, 0xa417c2, 5, 0x7c3f2fdd4a1393aa, (0xa417aa, 29, 0xf6a573bf39b2c561), Replay::CallSite, 0, 0x0), // draw a417c2
    site(Hook::DrawIndirect, Group::Draws, 0xa4230e, 5, 0x647544c6f38cedca, (0xa422f6, 29, 0x537fe371816be65d), Replay::CallSite, 0, 0x0), // draw a4230e
    site(Hook::DrawIndexIndirect, Group::Draws, 0xa578d1, 5, 0x9c0c6b7205378a79, (0xa578b9, 29, 0x80ce7f18ea6b1834), Replay::CallSite, 0, 0x0), // draw a578d1
    site(Hook::DrawIndirect, Group::Draws, 0xa9b9de, 5, 0xc0fa1e7cc0ea7161, (0xa9b9c6, 29, 0x1fc3a2868af58b7b), Replay::CallSite, 0, 0x0), // draw a9b9de
    site(Hook::DrawIndexIndirect, Group::Draws, 0xa9ccd1, 5, 0x3ed44375c7b4d554, (0xa9ccb9, 29, 0xdd1da8b4f8f46a36), Replay::CallSite, 0, 0x0), // draw a9ccd1
    site(Hook::DrawIndexIndirect, Group::Draws, 0xad8f11, 5, 0xd76e2c87b50ff4f6, (0xad8ef9, 29, 0x3290bbce2d298a37), Replay::CallSite, 0, 0x0), // draw ad8f11
    site(Hook::DrawIndexIndirect, Group::Draws, 0xad9587, 5, 0x34b63c54fd284ca, (0xad956f, 29, 0x18a1d84702dbc4f1), Replay::CallSite, 0, 0x0), // draw ad9587
    site(Hook::DrawIndexOffsetCall, Group::Draws, 0xadae38, 5, 0x681eef27cb7500fe, (0xadae20, 29, 0xe1947519814f5269), Replay::CallSite, 0, 0x0), // draw adae38
    site(Hook::DrawIndexOffsetCall, Group::Draws, 0xadaeb8, 5, 0x5cc4ae52e16587e7, (0xadaea0, 29, 0xa8100449cd35d2b0), Replay::CallSite, 0, 0x0), // draw adaeb8
    site(Hook::DrawToolkit, Group::Draws, 0x1d21659, 5, 0x7269de479f4a61e1, (0x1d21641, 29, 0x59c7988c7f5176c6), Replay::CallSite, 0, 0x0), // draw 1d21659
    site(Hook::DrawToolkit, Group::Draws, 0x1d25029, 5, 0xe29f1db4df5e7e32, (0x1d25011, 29, 0x1ce2c537aadc38d4), Replay::CallSite, 0, 0x1), // draw 1d25029
    site(Hook::DrawRect, Group::Draws, 0x913c7d, 5, 0x923275df67183e8c, (0x913c65, 29, 0x5ddfb55f5292530a), Replay::CallSite, 0, 0x0), // draw 913c7d
    site(Hook::ToolkitEntry, Group::Draws, 0x1d21410, 6, 0x82d75a35aabe38aa, (0x1d21410, 96, 0x77d89a0312ba5041), Replay::Plain, 0, stack_detail(0, 8)), // toolkit entry a: no stack argument
    site(Hook::ToolkitEntry, Group::Draws, 0x1d24b00, 6, 0x82d75a35aabe38aa, (0x1d24b00, 96, 0x81df5739b0e91cb5), Replay::Plain, 0, stack_detail(2, 8) | 0x1), // toolkit entry b: two stack arguments
    site(Hook::SetBaseArgs, Group::Draws, 0x1d0b1c0, 5, 0xcca59e2e70016667, (0x1d0b1c0, 10, 0xeb2c146e1cfc352a), Replay::Plain, 0, 0x0), // set base args
    site(Hook::SetIndexBase, Group::Draws, 0xab61ff, 5, 0xfc26d2fc147a7a14, (0xab61e7, 29, 0xb0d0c7d0124f9b11), Replay::CallSite, 0, 0x0), // cb ab61ff
    site(Hook::SetIndexBase, Group::Draws, 0xad8e6f, 5, 0xd5d4864d3195db6a, (0xad8e57, 29, 0x46f4da2ed7154951), Replay::CallSite, 0, 0x0), // cb ad8e6f
    site(Hook::SetIndexCount, Group::Draws, 0xab620d, 5, 0xdff2eeb051f380e, (0xab61f5, 29, 0x70a5d89680465ef7), Replay::CallSite, 0, 0x0), // cb ab620d
    site(Hook::SetIndexCount, Group::Draws, 0xad8e7a, 5, 0x768cefdd83a56543, (0xad8e62, 29, 0x9ada74935ea47d60), Replay::CallSite, 0, 0x0), // cb ad8e7a
    site(Hook::SetIndexType, Group::Draws, 0xab623f, 5, 0xfbd1938177d64324, (0xab6227, 29, 0xa5674a8de2f6cef1), Replay::CallSite, 0, 0x0), // cb ab623f
    site(Hook::SetIndexType, Group::Draws, 0xad8ebb, 5, 0x29e0d8c58f8a2bb6, (0xad8ea3, 29, 0x362e275d77053ee4), Replay::CallSite, 0, 0x0), // cb ad8ebb
    site(Hook::SetInstances, Group::Draws, 0x1d2163d, 5, 0x3a0a83dea4d2aabf, (0x1d21625, 29, 0xe3bca389ebd38b32), Replay::CallSite, 0, 0x0), // cb 1d2163d
    site(Hook::SetInstances, Group::Draws, 0x1d2500d, 5, 0x80a5ae67952b4e0d, (0x1d24ff5, 29, 0xe1d64da1e41026ff), Replay::CallSite, 0, 0x0), // cb 1d2500d
    site(Hook::TargetBounds, Group::State, 0x912040, 6, 0x82d75a35aabe38aa, (0x912040, 64, 0xef30825f3887f0ff), Replay::Plain, 0, 0x0), // target bounds
    site(Hook::AlternateViewport, Group::State, 0x913f10, 6, 0x82d75a35aabe38aa, (0x913f10, 96, 0xedc8096a732b0580), Replay::Plain, 0, 0x0), // alternate viewport
    site(Hook::ScissorOverride, Group::State, 0x992fdf, 8, 0x4ef6f3d2fe221252, (0x992fd8, 72, 0xae9fba37c208d886), Replay::Plain, 0, 0x0), // scissor override
    site(Hook::ClipPush, Group::State, 0xddb750, 6, 0x82d75a35aabe38aa, (0xddb750, 128, 0xfba9fcd7f18826d), Replay::Plain, 0, 0x0), // clip push
    site(Hook::ClipPop, Group::State, 0xddb990, 6, 0x82d75b35aabe3a5d, (0xddb990, 128, 0x31e32af73188b6a4), Replay::Plain, 0, 0x0), // clip pop
    site(Hook::Clear, Group::State, 0x9133f0, 6, 0x82d75a35aabe38aa, (0x9133f0, 96, 0x9c706b30cb541bc), Replay::Plain, 7, 0x0), // clear
    site(Hook::RasterCtor, Group::State, 0x902357, 7, 0xb1391b5cf3eb27cb, (0x902350, 114, 0x56df2ffa0d2b24bd), Replay::Plain, 3, 0x0), // raster ctor
    site(Hook::DepthCtor, Group::State, 0x90245b, 6, 0x39a412d9e36effd, (0x902450, 255, 0xb9aab40b0d2b1c84), Replay::Plain, 0, stack_detail(8, 0x20)), // depth ctor: eight stack arguments
    site(Hook::RasterCtorReturn, Group::State, 0x9023b9, 7, 0x5efe08f215166e05, (0x9023a2, 31, 0x9437b1ddffb0bbd9), Replay::Plain, 0, 0x0), // raster ctor return
    site(Hook::StencilOverride, Group::State, 0xa579f0, 6, 0x82d75a35aabe38aa, (0xa579f0, 64, 0xc13377845fef7b48), Replay::Plain, 0, 0x0), // stencil override
    site(Hook::Sampler, Group::Samplers, 0x9055d6, 7, 0x5d17705c39c80287, (0x9055c6, 23, 0x6a916e0aee18823), Replay::Plain, 0, 0x10000), // sampler 9055c6
    site(Hook::Sampler, Group::Samplers, 0x905610, 8, 0x7efb10287d7e9a59, (0x905600, 24, 0xac2812615b7efeeb), Replay::Plain, 0, 0x10010), // sampler 905600
    site(Hook::Sampler, Group::Samplers, 0x905692, 8, 0xead18ad8d502ac19, (0x905682, 24, 0xa626e7603f59f1e4), Replay::Plain, 0, 0x10030), // sampler 905682
    site(Hook::Sampler, Group::Samplers, 0x9056d0, 8, 0xde6ca2dc6c52d339, (0x9056c0, 24, 0x12ba38a7c165b03e), Replay::Plain, 0, 0x10040), // sampler 9056c0
    site(Hook::Sampler, Group::Samplers, 0x905714, 8, 0xae24815928390f59, (0x905704, 24, 0xddcab6fd5f2160c2), Replay::Plain, 0, 0x10050), // sampler 905704
    site(Hook::Sampler, Group::Samplers, 0x905752, 8, 0x4a435d8cc3d751b9, (0x905742, 24, 0x94741d0fccdb63c4), Replay::Plain, 0, 0x10060), // sampler 905742
    site(Hook::Sampler, Group::Samplers, 0x905790, 8, 0x16947c097cd91e99, (0x905780, 24, 0x61dd351f2449a98d), Replay::Plain, 0, 0x10070), // sampler 905780
    site(Hook::Sampler, Group::Samplers, 0x9057ce, 7, 0x1f3f997ef5630b1, (0x9057be, 23, 0x7b549b05543bccaf), Replay::Plain, 0, 0x10080), // sampler 9057be
    site(Hook::Sampler, Group::Samplers, 0x905818, 7, 0x19eba1d52b1f9c1, (0x905808, 23, 0xce008d05a64b7155), Replay::Plain, 0, 0x10090), // sampler 905808
    site(Hook::Sampler, Group::Samplers, 0x90585c, 7, 0x29e788d289e9e91, (0x90584c, 23, 0x3a109d4c5b1f814e), Replay::Plain, 0, 0x100a0), // sampler 90584c
    site(Hook::Sampler, Group::Samplers, 0x9058a3, 7, 0x24939128bfa67a1, (0x905893, 23, 0xc965f5c17625fe95), Replay::Plain, 0, 0x100b0), // sampler 905893
    site(Hook::Sampler, Group::Samplers, 0x9058e1, 7, 0x9efbad7cc554f1, (0x9058d1, 23, 0xf5377bb5da97ad27), Replay::Plain, 0, 0x100c0), // sampler 9058d1
    site(Hook::Sampler, Group::Samplers, 0x90591f, 7, 0x49bc32e0211e01, (0x90590f, 23, 0x478e7f24ff6b7f59), Replay::Plain, 0, 0x100d0), // sampler 90590f
    site(Hook::Sampler, Group::Samplers, 0x90595a, 7, 0x1497aa2b60dc2d1, (0x90594a, 23, 0xcbd8fba585d90f18), Replay::Plain, 0, 0x100e0), // sampler 90594a
    site(Hook::Sampler, Group::Samplers, 0x90599e, 7, 0xf43b2819698be1, (0x90598e, 23, 0x3da60a55e62daed1), Replay::Plain, 0, 0x100f0), // sampler 90598e
    site(Hook::Sampler, Group::Samplers, 0x9059df, 7, 0xf6a082c3054c7a86, (0x9059cf, 23, 0x8fdda0d68ff3dc27), Replay::Plain, 0, 0x10100), // sampler 9059cf
    site(Hook::Sampler, Group::Samplers, 0x905a29, 7, 0xf64b434868a84396, (0x905a19, 23, 0x64364e81b2f35bc9), Replay::Plain, 0, 0x10110), // sampler 905a19
    site(Hook::Sampler, Group::Samplers, 0x905a6a, 7, 0xf74b01b83e94e866, (0x905a5a, 23, 0xa9828f0713c0cd55), Replay::Plain, 0, 0x10120), // sampler 905a5a
    site(Hook::Sampler, Group::Samplers, 0x905aaa, 7, 0xf6f5c23da1f0b176, (0x905a98, 25, 0x13cbbf81499eb0a3), Replay::Plain, 0, 0x10130), // sampler 905a98
    site(Hook::Sampler, Group::Tables, 0xa141c4, 5, 0x13ea74c2f9ff4a05, (0xa141bb, 14, 0x6effea645f0b6a96), Replay::Plain, 0, 0xc0010), // sampler a141bb
    site(Hook::Sampler, Group::Tables, 0xa14238, 8, 0x29c336f779d89a67, (0xa1422f, 17, 0x30b2dd13a205aeae), Replay::Plain, 0, 0xc00c0), // sampler a1422f
    site(Hook::Sampler, Group::Tables, 0xa142b2, 8, 0x2a187672167cd157, (0xa142a9, 17, 0x60a05defbdd3d373), Replay::Plain, 0, 0xc00d0), // sampler a142a9
    site(Hook::Sampler, Group::Tables, 0xa1430d, 8, 0x2a6db5ecb3210847, (0xa14304, 17, 0xdc9ba0c275042d8e), Replay::Plain, 0, 0xc00e0), // sampler a14304
    site(Hook::Sampler, Group::Tables, 0xa14371, 8, 0x2ac2f5674fc53f37, (0xa14368, 17, 0x8b8360c52177bd03), Replay::Plain, 0, 0xc00f0), // sampler a14368
    site(Hook::Sampler, Group::Tables, 0xa143ec, 8, 0x1fc4be0d025fbffc, (0xa143e3, 17, 0xe0a9043f1b1e0fbb), Replay::Plain, 0, 0xc0100), // sampler a143e3
    site(Hook::Sampler, Group::Tables, 0xa14467, 8, 0x206f3d023ba82ddc, (0xa1445e, 17, 0xb930c6677118d575), Replay::Plain, 0, 0xc0120), // sampler a1445e
    site(Hook::Sampler, Group::Tables, 0xa144e2, 7, 0xafd56249e241ad2b, (0xa144d9, 16, 0x436ddc06012d9909), Replay::Plain, 0, 0xf0130), // sampler a144d9
    site(Hook::Sampler, Group::Tables, 0xa91e8e, 8, 0x858e6dff678f3589, (0xa91e82, 20, 0x57e06e0cb62abb6a), Replay::Plain, 0, 0xf0054), // sampler a91e82
    site(Hook::Sampler, Group::Tables, 0xdd95f9, 7, 0x4b14f8f9555f8981, (0xdd95f0, 16, 0xe5690603e3b54eb3), Replay::Plain, 0, 0xf0000), // sampler dd95f0
    site(Hook::Sampler, Group::Tables, 0xdd9639, 8, 0x1ce3e882aa3083a1, (0xdd9630, 17, 0x7e7808cea264bd7), Replay::Plain, 0, 0xf0040), // sampler dd9630
    site(Hook::Sampler, Group::Tables, 0xdd966e, 8, 0xbeee9a251403961, (0xdd9665, 17, 0x78bc3f93980f6b19), Replay::Plain, 0, 0xf0020), // sampler dd9665
    site(Hook::Sampler, Group::Tables, 0xdd96a6, 8, 0x88b9e33301b3bbe1, (0xdd969d, 17, 0x3b979a035b8aca21), Replay::Plain, 0, 0xf0060), // sampler dd969d
    site(Hook::Sampler, Group::Tables, 0xdd96e7, 8, 0xd653107542e37341, (0xdd96de, 17, 0x31ab0b602227434e), Replay::Plain, 0, 0xf0010), // sampler dd96de
    site(Hook::Sampler, Group::Tables, 0xdd972b, 8, 0x550c01afbab73bc1, (0xdd9722, 17, 0xc64e7f093784b3da), Replay::Plain, 0, 0xf0050), // sampler dd9722
    site(Hook::Sampler, Group::Tables, 0xdd9763, 8, 0xec9bc6ff6616bfc1, (0xdd975a, 17, 0x11f58e913bd399e3), Replay::Plain, 0, 0xf0030), // sampler dd975a
    site(Hook::Sampler, Group::Tables, 0xdd979e, 8, 0x130ac08643a9c341, (0xdd9795, 17, 0x8de5886eeddee81c), Replay::Plain, 0, 0xf0070), // sampler dd9795
    site(Hook::Sampler, Group::Tables, 0xddcde0, 7, 0xa8d624aeec8ec130, (0xddcdd7, 16, 0x4095223cd4a6dfb), Replay::Plain, 0, 0xf0080), // sampler ddcdd7
    site(Hook::Sampler, Group::Tables, 0xddce27, 7, 0xa78126c479fde570, (0xddce1e, 16, 0xad9f6508f9328adc), Replay::Plain, 0, 0xf00c0), // sampler ddce1e
    site(Hook::Sampler, Group::Tables, 0xddce62, 7, 0xa980a3a425d72f10, (0xddce59, 16, 0xfbef98ef748c9a6c), Replay::Plain, 0, 0xf00a0), // sampler ddce59
    site(Hook::Sampler, Group::Tables, 0xddcea0, 7, 0xa82ba5b9b3465350, (0xddce97, 16, 0x3a904992f8a2b27a), Replay::Plain, 0, 0xf00e0), // sampler ddce97
    site(Hook::Sampler, Group::Tables, 0xddcee7, 7, 0xa92b64298932f820, (0xddcede, 16, 0x4d394d0a9183b8fd), Replay::Plain, 0, 0xf0090), // sampler ddcede
    site(Hook::Sampler, Group::Tables, 0xddcf31, 7, 0xa7d6663f16a21c60, (0xddcf28, 16, 0x6295520a1840428f), Replay::Plain, 0, 0xf00d0), // sampler ddcf28
    site(Hook::Sampler, Group::Tables, 0xddcf6f, 7, 0xa9d5e31ec27b6600, (0xddcf66, 16, 0x97beac0cd8e43e56), Replay::Plain, 0, 0xf00b0), // sampler ddcf66
    site(Hook::Sampler, Group::Tables, 0xddcfb0, 7, 0xe2ecfc1e8dcfb5fb, (0xddcfa7, 16, 0x5cab9ced1195f0a6), Replay::Plain, 0, 0x300f0), // sampler ddcfa7
];

impl Hook {
    pub(crate) fn from_index(index: u32) -> Option<Hook> {
        SITES.get(index as usize).map(|site| site.hook)
    }

    /// The first site of this hook (the only one for the first part's hooks).
    pub(crate) fn site(self) -> &'static Site {
        SITES.iter().find(|site| site.hook == self).expect("every hook has a site")
    }
}

/// The fingerprints of one site as read from a title image: the hash of the displaced span and of its context window.
pub(crate) type ReadHash<'a> = dyn Fn(u64, usize) -> Option<u64> + 'a;

/// Why a group is refused. Named, never guessed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// The span of this site overlaps a hook another unit of the port already owns.
    Reserved(u64),
    /// The displaced bytes are not the documented ones (another title build).
    SpanChanged(u64),
    /// The surrounding code is not the documented code.
    ContextChanged(u64),
}

impl Refused {
    pub(crate) fn rva(&self) -> u64 {
        match self {
            Refused::Reserved(rva) | Refused::SpanChanged(rva) | Refused::ContextChanged(rva) => *rva,
        }
    }

    pub(crate) fn text(&self) -> String {
        match self {
            Refused::Reserved(_) => "span overlaps a hook the port already owns".to_string(),
            Refused::SpanChanged(_) => "displaced bytes differ from the documented title build".to_string(),
            Refused::ContextChanged(_) => "surrounding code differs from the documented title build".to_string(),
        }
    }
}

fn overlaps(a: (u64, usize), b: (u64, usize)) -> bool {
    a.0 < b.0.saturating_add(b.1 as u64) && b.0 < a.0.saturating_add(a.1 as u64)
}

/// Checks every site of `group` against the image (`read` returns the FNV-1a hash of `len` bytes at `rva`) and against
/// the spans other units of the port already hook (`reserved`).
pub(crate) fn check_group(group: Group, read: &ReadHash<'_>, reserved: &[(u64, usize)]) -> Result<(), Refused> {
    for site in SITES.iter().filter(|site| site.group == group) {
        let span = (site.rva, site.len);
        if reserved.iter().any(|&other| overlaps(span, other)) {
            return Err(Refused::Reserved(site.rva));
        }
        if read(site.rva, site.len) != Some(site.hash) {
            return Err(Refused::SpanChanged(site.rva));
        }
        let (rva, len, hash) = site.context;
        if read(rva, len) != Some(hash) {
            return Err(Refused::ContextChanged(site.rva));
        }
    }
    Ok(())
}

/// The sites of `group` with their index in `SITES` (the number the trampoline hands the handler).
pub(crate) fn sites_of(group: Group) -> impl Iterator<Item = (usize, &'static Site)> {
    SITES.iter().enumerate().filter(move |(_, site)| site.group == group)
}

/// A sampler store site's base register (index into the register bank) and displacement.
pub(crate) fn store_base_and_disp(site: &Site) -> (usize, u32) {
    ((site.detail >> 16) as usize, site.detail & 0xffff)
}
