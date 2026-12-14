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
}

/// Hooks are installed and refused by group, so one wrong fingerprint takes out only its group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Group {
    Encoder,
    Material,
    Loader,
}

pub(crate) const GROUPS: [Group; 3] = [Group::Encoder, Group::Material, Group::Loader];

impl Group {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Group::Encoder => "encoder",
            Group::Material => "material",
            Group::Loader => "loader",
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
}

const PROLOGUE: u64 = 0x82d7_5a35_aabe_38aa; // push rbp; mov rbp,rsp; push r15
const PROLOGUE_R14: u64 = 0x82d7_5b35_aabe_3a5d; // push rbp; mov rbp,rsp; push r14

const fn entry(hook: Hook, rva: u64, hash: u64, body_len: usize, body_hash: u64) -> Site {
    Site { hook, group: Group::Encoder, rva, len: 6, hash, context: (rva, body_len, body_hash) }
}

pub(crate) static SITES: [Site; 18] = [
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
    Site {
        hook: Hook::TextureDescriptor, group: Group::Material, rva: 0xa82534, len: 8, hash: 0x35f1_9a20_2a13_915d,
        context: (0xa82530, 26, 0x45f9_20ae_54a6_7622),
    },
    Site {
        hook: Hook::Sampler, group: Group::Material, rva: 0x905654, len: 8, hash: 0x206d_e405_e360_4bb9,
        context: (0x905644, 24, 0x68ac_6c60_9f34_9d3f),
    },
    Site {
        hook: Hook::MeshFactory, group: Group::Loader, rva: 0xac1383, len: 7, hash: 0xe5c0_85a5_3f9f_9d7e,
        context: (0xac137c, 14, 0xa61f_13f4_54d4_ec30),
    },
    Site {
        hook: Hook::MeshReady, group: Group::Loader, rva: 0x8b15d3, len: 5, hash: 0x083a_7fbe_5c11_0124,
        context: (0x8b15ca, 18, 0xbb94_1ec7_aa86_a1b2),
    },
    Site {
        hook: Hook::MeshFree, group: Group::Loader, rva: 0x8aa45f, len: 8, hash: 0x67fc_20d8_cac6_3e06,
        context: (0x8aa450, 26, 0x7036_182c_81ca_ae63),
    },
];

impl Hook {
    pub(crate) fn from_index(index: u32) -> Option<Hook> {
        SITES.get(index as usize).map(|site| site.hook)
    }

    pub(crate) fn site(self) -> &'static Site {
        &SITES[self as usize]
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

/// The sites of `group`, as the hook specs the patcher takes.
pub(crate) fn sites_of(group: Group) -> impl Iterator<Item = &'static Site> {
    SITES.iter().filter(move |site| site.group == group)
}
