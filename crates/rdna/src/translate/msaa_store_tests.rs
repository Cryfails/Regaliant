//! Image stores, loads and atomics through a multisampled resource (`covmsaast`): the fragment id is the last address component of a multisampled
//! DIM (RDNA2 ISA 8.2.3, Table 42: 2D MSAA is (x, y, fragid), 2D Array MSAA is (x, y, slice, fragid)) and is the `Sample` image operand of the SPIR-V
//! access; the multisampled storage image type declares `StorageImageMultisample` (and `ImageMSArray` where arrayed); a `_mip` form on a multisampled
//! DIM has no row in the table and is a named refusal. The same instructions on an image that is not multisampled are what they were.

use super::tests::cs_spec;
use super::*;
use crate::tables::*;
use rspirv::dr::Operand as Op;
use rspirv::spirv::{Capability, ImageOperands};

fn op(name: &str) -> u32 {
    MIMG.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("{name}")).0 as u32
}

/// One MIMG instruction without a sampler, `name v[4:7], v[8:...], s[0:7] dmask <dmask> dim <dim>` (A16 and GLC as asked), then `s_endpgm`.
fn program(name: &str, dim: u32, dmask: u32, a16: bool, glc: bool) -> Vec<u32> {
    vec![
        (0x3C << 26) | (op(name) << 18) | (dmask << 8) | (dim << 3) | (u32::from(glc) << 13),
        8 | 4 << 8 | u32::from(a16) << 30,
        0xBF81_0000,
    ]
}

fn translated(words: &[u32], res: ImageDim, class: NumClass) -> Result<rspirv::dr::Module, String> {
    let code = crate::decode_program(words).unwrap();
    let plan = crate::analysis::analyze(&code, 16, 0);
    let mut spec = cs_spec([64, 1, 1]);
    spec.user_sgprs = 16;
    spec.resources = plan
        .resources
        .iter()
        .map(|r| match r.kind {
            ResKind::Image => ResSpec::Image { dim: res, class, depth: false },
            ResKind::Sampler => ResSpec::Sampler,
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        })
        .collect();
    let out = translate(&code, &plan, &spec)?;
    Ok(rspirv::dr::load_words(&out.spirv).unwrap())
}

fn insts(m: &rspirv::dr::Module) -> Vec<&rspirv::dr::Instruction> {
    m.types_global_values.iter().chain(m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))).collect()
}

fn def<'m>(all: &[&'m rspirv::dr::Instruction], id: u32) -> &'m rspirv::dr::Instruction {
    all.iter().find(|i| i.result_id == Some(id)).copied().unwrap_or_else(|| panic!("no definition of %{id}"))
}

fn count_caps(m: &rspirv::dr::Module, cap: Capability) -> usize {
    m.capabilities.iter().filter(|c| matches!(c.operands.first(), Some(Op::Capability(x)) if *x == cap)).count()
}

/// The `Sample` operand of an access instruction whose image operands start at `at`: `None` when it has no image operands.
fn sample_of(i: &rspirv::dr::Instruction, at: usize) -> Option<u32> {
    match i.operands.get(at) {
        Some(Op::ImageOperands(mask)) => {
            assert_eq!(*mask, ImageOperands::SAMPLE, "only the Sample operand: {i:?}");
            Some(i.operands[at + 1].unwrap_id_ref())
        }
        Some(other) => panic!("unexpected operand {other:?}"),
        None => None,
    }
}

/// The multisampled storage image types of a module: (arrayed, MS, sampled) of each `OpTypeImage`.
fn image_types(m: &rspirv::dr::Module) -> Vec<(u32, u32, u32)> {
    m.types_global_values
        .iter()
        .filter(|i| i.class.opcode == rspirv::spirv::Op::TypeImage)
        .map(|i| (i.operands[3].unwrap_literal_bit32(), i.operands[4].unwrap_literal_bit32(), i.operands[5].unwrap_literal_bit32()))
        .collect()
}

fn components(all: &[&rspirv::dr::Instruction], coord: u32) -> u32 {
    let c = def(all, coord);
    let t = def(all, c.result_type.unwrap());
    if t.class.opcode == rspirv::spirv::Op::TypeVector { t.operands[1].unwrap_literal_bit32() } else { 1 }
}

fn is_constant(all: &[&rspirv::dr::Instruction], id: u32) -> bool {
    def(all, id).class.opcode == rspirv::spirv::Op::Constant
}

/// covmsaast, rows CMS-02 and CMS-05: `image_store` on DIM 6 and 7, A16 off and on, takes its fragment id from the LAST address component as the
/// `Sample` operand of `OpImageWrite`; the coordinate is (x, y) or (x, y, slice) and never holds the fragment id; the storage image type is a
/// multisampled one and the capabilities are declared once each, `ImageMSArray` only for the arrayed one.
#[test]
fn covmsaast_store_takes_fragid_as_sample() {
    for (dim, res, comps, arrayed) in [(6, ImageDim::D2Msaa, 2, 0), (7, ImageDim::D2MsaaArray, 3, 1)] {
        for a16 in [false, true] {
            let m = translated(&program("image_store", dim, 0xF, a16, false), res, NumClass::Float).unwrap();
            let all = insts(&m);
            let writes: Vec<_> = all.iter().filter(|i| i.class.opcode == rspirv::spirv::Op::ImageWrite).collect();
            assert_eq!(writes.len(), 1, "dim {dim} a16 {a16}");
            let w = writes[0];
            let sample = sample_of(w, 3).expect("the Sample operand");
            assert!(!is_constant(&all, sample), "dim {dim} a16 {a16}: the fragment id is the instruction's, not a constant");
            let coord = w.operands[1].unwrap_id_ref();
            assert_eq!(components(&all, coord), comps, "dim {dim} a16 {a16}");
            let made = def(&all, coord);
            assert_eq!(made.class.opcode, rspirv::spirv::Op::CompositeConstruct);
            assert!(made.operands.iter().all(|o| o.unwrap_id_ref() != sample), "dim {dim} a16 {a16}: the coordinate holds no fragment id");
            assert!(image_types(&m).contains(&(arrayed, 1, 2)), "{:?}", image_types(&m));
            assert_eq!(count_caps(&m, Capability::StorageImageMultisample), 1, "dim {dim}: declared once");
            assert_eq!(count_caps(&m, Capability::ImageMSArray), arrayed as usize, "dim {dim}: only for the arrayed type");
        }
    }
    // The array form's fragment id is not its slice: two different address components.
    let m = translated(&program("image_store", 7, 0xF, false, false), ImageDim::D2MsaaArray, NumClass::Float).unwrap();
    let all = insts(&m);
    let w = all.iter().find(|i| i.class.opcode == rspirv::spirv::Op::ImageWrite).unwrap();
    let slice = def(&all, w.operands[1].unwrap_id_ref()).operands[2].unwrap_id_ref();
    assert_ne!(slice, sample_of(w, 3).unwrap());
    // A DIM with no fragment id (2D) on a multisampled resource keeps the one sample it always had: sample 0, a constant. The type is still the
    // multisampled one, so it still declares the capability.
    let m = translated(&program("image_store", 1, 0xF, false, false), ImageDim::D2Msaa, NumClass::Float).unwrap();
    let all = insts(&m);
    let w = all.iter().find(|i| i.class.opcode == rspirv::spirv::Op::ImageWrite).unwrap();
    assert!(is_constant(&all, sample_of(w, 3).expect("a multisampled image is written with a Sample operand")));
    assert_eq!(count_caps(&m, Capability::StorageImageMultisample), 1);
}

/// covmsaast, row CMS-03 and CMS-04: a storage `image_load` reads with the fragment id as `OpImageRead`'s `Sample`; a sampled `image_load` (a
/// resource nothing writes) fetches the sample the address names instead of the constant 0; an atomic's `OpImageTexelPointer` takes it as its sample
/// operand (R32 unsigned integer, a single dword) where it took the constant 0.
#[test]
fn covmsaast_loads_and_atomics_take_fragid() {
    for (dim, res) in [(6, ImageDim::D2Msaa), (7, ImageDim::D2MsaaArray)] {
        // Sampled: image_load alone.
        let m = translated(&program("image_load", dim, 0xF, false, false), res, NumClass::Float).unwrap();
        let all = insts(&m);
        let fetch = all.iter().find(|i| i.class.opcode == rspirv::spirv::Op::ImageFetch).expect("a fetch");
        assert!(!is_constant(&all, sample_of(fetch, 2).expect("Sample")), "dim {dim}: a sampled load fetches the addressed sample");
        assert_eq!(count_caps(&m, Capability::StorageImageMultisample), 0, "a sampled multisampled image declares no storage capability");
        // Storage: the resource is also written (one image variable per resource), so the load is an OpImageRead.
        let mut words = program("image_load", dim, 0xF, false, false);
        words.splice(words.len() - 1..words.len() - 1, program("image_store", dim, 0xF, false, false)[..2].iter().copied());
        let m = translated(&words, res, NumClass::Float).unwrap();
        let all = insts(&m);
        let read = all.iter().find(|i| i.class.opcode == rspirv::spirv::Op::ImageRead).expect("a read");
        assert!(!is_constant(&all, sample_of(read, 2).expect("Sample")), "dim {dim}: a storage load reads the addressed sample");
        assert_eq!(count_caps(&m, Capability::StorageImageMultisample), 1);
        // Atomics: add and compare-and-swap.
        for name in ["image_atomic_add", "image_atomic_cmpswap"] {
            let m = translated(&program(name, dim, 0x1, false, true), res, NumClass::Uint).unwrap();
            let all = insts(&m);
            let ptr = all.iter().find(|i| i.class.opcode == rspirv::spirv::Op::ImageTexelPointer).unwrap_or_else(|| panic!("{name}: a texel pointer"));
            assert!(!is_constant(&all, ptr.operands[2].unwrap_id_ref()), "{name} dim {dim}: the sample is the fragment id");
            assert_eq!(count_caps(&m, Capability::StorageImageMultisample), 1, "{name}");
        }
    }
    // A DIM with no fragment id on a multisampled resource: sample 0 for the load and the atomic as before.
    let m = translated(&program("image_load", 1, 0xF, false, false), ImageDim::D2Msaa, NumClass::Float).unwrap();
    let all = insts(&m);
    let fetch = all.iter().find(|i| i.class.opcode == rspirv::spirv::Op::ImageFetch).unwrap();
    assert!(is_constant(&all, sample_of(fetch, 2).unwrap()));
    let m = translated(&program("image_atomic_add", 1, 0x1, false, true), ImageDim::D2Msaa, NumClass::Uint).unwrap();
    let all = insts(&m);
    let ptr = all.iter().find(|i| i.class.opcode == rspirv::spirv::Op::ImageTexelPointer).unwrap();
    assert!(is_constant(&all, ptr.operands[2].unwrap_id_ref()));
}

/// covmsaast, row CMS-06: the `_mip` forms have no row for a multisampled DIM in Table 42: a named refusal of the instruction, and only there.
#[test]
fn covmsaast_mip_forms_on_msaa_are_named() {
    for name in ["image_load_mip", "image_store_mip"] {
        for (dim, res) in [(6, ImageDim::D2Msaa), (7, ImageDim::D2MsaaArray)] {
            let why = translated(&program(name, dim, 0xF, false, false), res, NumClass::Float).err().unwrap_or_else(|| panic!("{name} dim {dim} is refused"));
            assert!(why.contains(mem::MSAA_MIP_FORM), "{why}");
        }
        // The same forms on the dimensions that have rows are not refused.
        for (dim, res) in [(1, ImageDim::D2), (5, ImageDim::D2Array)] {
            translated(&program(name, dim, 0xF, false, false), res, NumClass::Float).unwrap_or_else(|why| panic!("{name} dim {dim}: {why}"));
        }
    }
}

/// Must change nothing: the same stores, loads and atomics on images that are not multisampled have no image operands, declare no multisample
/// capability and keep the constant sample 0 of their texel pointers.
#[test]
fn covmsaast_single_sample_accesses_are_as_they_were() {
    for (dim, res) in [(1, ImageDim::D2), (5, ImageDim::D2Array)] {
        let m = translated(&program("image_store", dim, 0xF, false, false), res, NumClass::Float).unwrap();
        let all = insts(&m);
        let w = all.iter().find(|i| i.class.opcode == rspirv::spirv::Op::ImageWrite).unwrap();
        assert_eq!(w.operands.len(), 3, "dim {dim}: no image operands");
        assert_eq!(count_caps(&m, Capability::StorageImageMultisample) + count_caps(&m, Capability::ImageMSArray), 0);
        assert!(image_types(&m).iter().all(|&(_, ms, _)| ms == 0));
        let mut words = program("image_load", dim, 0xF, false, false);
        words.splice(words.len() - 1..words.len() - 1, program("image_store", dim, 0xF, false, false)[..2].iter().copied());
        let m = translated(&words, res, NumClass::Float).unwrap();
        let all = insts(&m);
        let read = all.iter().find(|i| i.class.opcode == rspirv::spirv::Op::ImageRead).unwrap();
        assert_eq!(read.operands.len(), 2, "dim {dim}: a storage read with no image operands");
        let m = translated(&program("image_atomic_add", dim, 0x1, false, true), res, NumClass::Uint).unwrap();
        let all = insts(&m);
        let ptr = all.iter().find(|i| i.class.opcode == rspirv::spirv::Op::ImageTexelPointer).unwrap();
        assert!(is_constant(&all, ptr.operands[2].unwrap_id_ref()), "dim {dim}: sample 0");
    }
}
