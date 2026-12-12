//! The translated 32-bit buffer atomics are atomic across work-groups (piece ex3livewindow, live-window-atomics).
//!
//! A buffer a shader does an atomic on can be a window of the game's memory imported in place (VK_EXT_external_memory_host,
//! `VkImportMemoryHostPointerInfoEXT`: importing "shares ownership of the memory between the host and the Vulkan implementation"). The
//! atomic must then be atomic against the other invocations of the whole dispatch, not only those of one work-group. Vulkan's memory
//! model (Vulkan spec, "Memory Model" appendix, scopes): "the scope determines which other agents it is atomic with respect to". A buffer
//! atomic therefore uses `Scope::Device` (SPIR-V scope id 1) on the storage buffer; `Workgroup` (2) or `Invocation` (4) would let two
//! work-groups update the same dword non-atomically against each other.
//!
//! The lane semantics are RDNA 2 ISA 12.14 (MUBUF opcodes, Table 99): `BUFFER_ATOMIC_ADD` is `tmp = MEM[ADDR]; MEM[ADDR] += DATA;
//! RETURN_DATA = tmp`; `BUFFER_ATOMIC_CMPSWAP` is `MEM[ADDR] = (tmp == cmp) ? src : tmp` with `src = DATA[0]`, `cmp = DATA[1]`; and for
//! atomics (ISA 8.1.10) GLC 1 returns the previous value, GLC 0 returns nothing.
//!
//! The test reads the SPIR-V of every mapped 32-bit buffer atomic (no device). The device runs the same program in the runtime crate's
//! `live_window_tests`.

use rdna::analysis::{self, ResKind};
use rdna::translate::{self as tr, MrtSpec, ResSpec, Spec, Stage};

/// SPIR-V opcodes (SPIR-V spec, instruction numbers).
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const OP_ATOMIC_EXCHANGE: u32 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
const OP_ATOMIC_I_ADD: u32 = 234;
const OP_ATOMIC_I_SUB: u32 = 235;
const OP_ATOMIC_S_MIN: u32 = 236;
const OP_ATOMIC_U_MIN: u32 = 237;
const OP_ATOMIC_S_MAX: u32 = 238;
const OP_ATOMIC_U_MAX: u32 = 239;
const OP_ATOMIC_AND: u32 = 240;
const OP_ATOMIC_OR: u32 = 241;
const OP_ATOMIC_XOR: u32 = 242;
/// Every atomic instruction with a result (OpAtomicExchange 229 .. OpAtomicXor 242; same operand layout: type, result, pointer, scope, semantics).
const ATOMICS: std::ops::RangeInclusive<u32> = OP_ATOMIC_EXCHANGE..=OP_ATOMIC_XOR;

/// SPIR-V scope ids and storage classes.
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SC_WORKGROUP: u32 = 4;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

struct Inst {
    op: u32,
    w: Vec<u32>,
}

fn insts(spirv: &[u32]) -> Vec<Inst> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < spirv.len() {
        let (n, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
        assert!(n > 0 && i + n <= spirv.len(), "malformed SPIR-V at word {i}");
        out.push(Inst { op, w: spirv[i + 1..i + n].to_vec() });
        i += n;
    }
    out
}

/// One atomic of a module: its instruction number, its scope's value, and the storage class its pointer points into.
struct Atomic {
    op: u32,
    scope: u32,
    class: Option<u32>,
}

fn atomics(spirv: &[u32]) -> Vec<Atomic> {
    let all = insts(spirv);
    let constant = |id: u32| -> u32 {
        let c = all.iter().find(|i| i.op == OP_CONSTANT && i.w[1] == id).unwrap_or_else(|| panic!("scope id {id} is not a constant"));
        c.w[2]
    };
    // The storage class of the pointer `id`: its defining instruction's result type is an OpTypePointer.
    let class_of = |id: u32| -> Option<u32> {
        let def = all.iter().find(|i| matches!(i.op, OP_ACCESS_CHAIN | OP_CONVERT_U_TO_PTR | OP_BITCAST | OP_VARIABLE) && i.w[1] == id)?;
        let ty = all.iter().find(|i| i.op == OP_TYPE_POINTER && i.w[0] == def.w[0])?;
        Some(ty.w[1])
    };
    all.iter()
        .filter(|i| ATOMICS.contains(&i.op))
        .map(|i| Atomic { op: i.op, scope: constant(i.w[3]), class: class_of(i.w[2]) })
        .collect()
}

/// The spec every program here is translated with: compute, 32 lanes, the resource info and addresses in the SGPR data (`addresses`,
/// `bindless`) or the descriptor binding of the older route (neither).
fn spec(resources: Vec<ResSpec>, by_address: bool, cs_rsrc2: u32) -> Spec {
    Spec {
        stage: Stage::Compute,
        user_sgprs: 10,
        user_base: 0,
        code_base: 0x1000,
        wave64: false,
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        sample_mode: Default::default(),
        barycentric: false,
        bary_gs: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [32, 1, 1],
        cs_rsrc2,
        resources,
        binding_base: 0,
        probe: None,
        dump: None,
        force_dispatcher: false,
        dispatcher_for_loops: false,
        dom_nest: false,
        reg_vars: true,
        lane_guards: true,
        mip_views: true,
        lod_stats: false,
        lod_lean: false,
        early_tests: false,
        early_ok: false,
        tests_declare: rdna::translate::TestsDeclare::Nothing,
        pops_interlock: false,
        smask_dropped: false,
        mrtz_alpha_color0: false,
        post_depth_coverage: false,
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        sg_waves: false,
        sg_appends: false,
        known_active: false,
        hw_bounds: false,
        base_instance_sgpr: None,
        sgpr_pc: None,
        addresses: by_address,
        batched: false,
        write_marks: false,
        marks_untouched: false,
        touch_test: false,
        mark_twice: false,
        touch_twice: false,
        part_twice: false,
        dep_loads: false,
        marks_part: false,
        marks_held: false,
        sgpr_ubo: 0,
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        outlier: None,
        pkrtz_rtz: false,
        bindless: by_address,
        clip_planes: false,
        out_semantics: Vec::new(),
        lane_identity: false,
        lane_pad: false,
        partial_tail: false,
        stencil_dropped: false,
        vertex_input_limit: None,
        float_mode: None,
        vgprs: None,
        ps_words: rdna::translate::PsWords::default(),
        vs_out: None,
        ps_out: rdna::translate::psout::PsOut::default(),
        pa_form: Default::default(),
        alpha_fold: None,
    }
}

fn mubuf_op(name: &str) -> u32 {
    rdna::tables::MUBUF.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("no op {name}")).0 as u32
}

/// `buffer_<op> v4 (v5 the compare), v0, s[0:3] offen` (GLC as asked), then `s_endpgm`.
fn program_of(full_name: &str, glc: bool) -> Vec<u32> {
    let w0 = (0x38 << 26) | (mubuf_op(full_name) << 18) | u32::from(glc) << 14 | 1 << 12;
    // vaddr v0, vdata v4, srsrc s[0:3], soffset 128 (the inline 0)
    vec![w0, 4 << 8 | 128 << 24, 0xBF81_0000]
}

fn atomic_program(op: &str, glc: bool) -> Vec<u32> {
    program_of(&format!("buffer_atomic_{op}"), glc)
}

/// The atomics the translation of the program adds to those of the same program with a plain `buffer_load_dword` in the instruction's
/// place (the translated module has atomics of its own on the refusal ring, which are not the shader's): (instruction, scope, class)
/// each, sorted. The baseline's must all be in the program's.
fn added_atomics(op: &str, glc: bool, by_address: bool) -> (Vec<(u32, u32, Option<u32>)>, Vec<String>) {
    let out = translate(&atomic_program(op, glc), by_address);
    let base = translate(&program_of("buffer_load_dword", glc), by_address);
    let key = |a: &Atomic| (a.op, a.scope, a.class);
    let mut have: Vec<_> = atomics(&out.spirv).iter().map(key).collect();
    for b in atomics(&base.spirv).iter().map(key) {
        let at = have.iter().position(|h| *h == b).unwrap_or_else(|| panic!("{op}: the baseline's atomic {b:?} is not in the program's module"));
        have.remove(at);
    }
    (have, out.warnings)
}

fn translate(words: &[u32], by_address: bool) -> tr::Output {
    let code = rdna::decode_program(words).expect("decodes");
    let plan = analysis::analyze(&code, 10, 0);
    let resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0 }).collect();
    tr::translate(&code, &plan, &spec(resources, by_address, 0)).expect("translates")
}

/// The mapped 32-bit forms and the SPIR-V instruction each is (ISA Table 99 opcodes 48..59; the translator's `atomic_op_in`).
const MAPPED: [(&str, u32); 11] = [
    ("swap", OP_ATOMIC_EXCHANGE),
    ("cmpswap", OP_ATOMIC_COMPARE_EXCHANGE),
    ("add", OP_ATOMIC_I_ADD),
    ("sub", OP_ATOMIC_I_SUB),
    ("smin", OP_ATOMIC_S_MIN),
    ("umin", OP_ATOMIC_U_MIN),
    ("smax", OP_ATOMIC_S_MAX),
    ("umax", OP_ATOMIC_U_MAX),
    ("and", OP_ATOMIC_AND),
    ("or", OP_ATOMIC_OR),
    ("xor", OP_ATOMIC_XOR),
];

#[test]
fn every_mapped_32_bit_buffer_atomic_is_one_device_scope_atomic_on_the_storage_buffer_with_or_without_a_return() {
    for by_address in [true, false] {
        for (name, spirv_op) in MAPPED {
            for glc in [false, true] {
                let (added, warnings) = added_atomics(name, glc, by_address);
                assert!(warnings.is_empty(), "{name} glc={glc} address={by_address}: {warnings:?}");
                assert_eq!(added.len(), 1, "{name} glc={glc} address={by_address}: exactly one atomic instruction of the shader's own: {added:?}");
                let (op, scope, class) = added[0];
                assert_eq!(op, spirv_op, "{name}: the SPIR-V operation");
                assert_eq!(scope, SCOPE_DEVICE, "{name} glc={glc} address={by_address}: Device scope, atomic against every invocation of the dispatch");
                let class = class.unwrap_or_else(|| panic!("{name}: the atomic's pointer is not a storage pointer the test can follow"));
                if by_address {
                    assert_eq!(class, SC_PHYSICAL_STORAGE_BUFFER, "{name}: a window bound by address is reached through a device pointer");
                } else {
                    assert_eq!(class, SC_STORAGE_BUFFER, "{name}: a bound buffer is a storage buffer");
                }
            }
        }
    }
}

#[test]
fn the_atomic_buffer_is_written_and_marked_atomic_in_the_plan() {
    // The plan names the resource a buffer atomic touches as a written buffer (so the window is bound writable, in place).
    let code = rdna::decode_program(&atomic_program("add", true)).unwrap();
    let plan = analysis::analyze(&code, 10, 0);
    let r = plan.resources.iter().find(|r| r.kind == ResKind::Buffer).expect("a buffer");
    assert!(r.written && r.atomic, "{r:?}");
}

#[test]
fn what_the_translator_does_not_map_emits_no_atomic_and_stays_a_named_unsupported_warning() {
    // csub, inc, dec, the float forms (no equal SPIR-V operation) and the 64-bit forms: no atomic is made, the translation says so by name.
    for name in ["csub", "inc", "dec", "fcmpswap", "fmin", "fmax", "swap_x2", "cmpswap_x2", "add_x2", "sub_x2", "smin_x2", "umin_x2", "smax_x2", "umax_x2", "and_x2", "or_x2", "xor_x2"] {
        for by_address in [true, false] {
            let (added, warnings) = added_atomics(name, true, by_address);
            assert!(added.is_empty(), "{name}: no atomic instruction: {added:?}");
            assert!(warnings.iter().any(|w| w.contains("unsupported") && w.contains(&format!("buffer_atomic_{name}"))), "{name}: {warnings:?}");
        }
    }
}

#[test]
fn must_change_nothing_a_local_data_share_atomic_keeps_the_work_groups_own_scope() {
    // ds_add_u32 (DS opcode 0) is the work-group's own memory (LDS, 1 allocation unit in COMPUTE_PGM_RSRC2 bits 24:15): Workgroup scope on Workgroup storage, as before.
    let words = [0xD800_0000, 1 << 8, 0xBF81_0000];
    let code = rdna::decode_program(&words).unwrap();
    let plan = analysis::analyze(&code, 10, 0);
    let out = tr::translate(&code, &plan, &spec(Vec::new(), true, 1 << 15)).expect("translates");
    let a = atomics(&out.spirv);
    assert_eq!(a.len(), 1, "{:?}", out.warnings);
    assert_eq!(a[0].scope, SCOPE_WORKGROUP);
    assert_eq!(a[0].class, Some(SC_WORKGROUP));
}
