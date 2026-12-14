//! Fold a proven command-uniform branch before selecting image bindings.
//! Unknown data, unsupported execution control and loops retain the normal route.

use crate::analysis::{self, Plan, ResKind};
use crate::translate::{self, Spec, Stage};
use crate::{Enc, Ext, Inst};

/// Facts about the exact immutable inputs of one command. The owner must
/// keep their versions ordered and valid until that command consumes them.
pub trait CommandInputs {
    fn user_word(&self, _word: u16) -> Option<u32> {
        None
    }

    fn scalar_word(&self, _load: usize, _word: u32) -> Option<u32> {
        None
    }

    /// The exact translated load result, uniform across every possible
    /// executing lane, including format conversion, selectors and OOB.
    /// The proof must cover the current view and contents, and exclude
    /// writes in the command (including aliases) that could change it.
    fn uniform_image_load(&self, _pc: u32, _resource: usize, _component: u32) -> Option<u32> {
        None
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommandInput {
    User(u16),
    Scalar {
        load: usize,
        word: u32,
    },
    Image {
        pc: u32,
        resource: usize,
        component: u32,
    },
}

/// The predicates used to remove branches. Indices belong to the ordinary
/// plan. Validate them against fresh, ordered evidence on each use.
#[derive(PartialEq, Eq)]
pub struct ImageAccessGuard {
    tests: Vec<(Comparison, bool)>,
}

impl ImageAccessGuard {
    pub fn required_inputs(&self) -> impl Iterator<Item = CommandInput> + '_ {
        self.tests
            .iter()
            .flat_map(|(test, _)| [test.a, test.b])
            .filter_map(|word| match word {
                Word::Input(input) => Some(input),
                Word::Constant(_) => None,
            })
    }

    pub fn matches(&self, inputs: &(impl CommandInputs + ?Sized)) -> bool {
        self.tests
            .iter()
            .all(|&(test, expected)| test.eval(inputs) == Some(expected))
    }
}

pub struct ImageAccessVariant {
    pub code: Vec<Inst>,
    pub plan: Plan,
    pub spec: Spec,
    pub guard: ImageAccessGuard,
}

/// Returns a smaller program and its own resource plan. A normal prepared
/// shader is still required for commands whose current facts do not prove
/// the same branches. No input values are substituted in the shader.
pub fn specialize_image_accesses(
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
    inputs: &impl CommandInputs,
) -> Option<(Vec<Inst>, Plan, Spec)> {
    let variant = prove_image_accesses(code, plan, spec, inputs)?;
    Some((variant.code, variant.plan, variant.spec))
}

pub fn prove_image_accesses(
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
    inputs: &(impl CommandInputs + ?Sized),
) -> Option<ImageAccessVariant> {
    if code.is_empty()
        || spec.stage != Stage::Compute
        || spec.cs_rsrc2 & translate::tess::RSRC2_HULL != 0
        || spec.batched
        || spec.gpu_loads != 0
        || spec.gpu_res != 0
        || spec.sg_waves
        || spec.per_lane
        || spec.lane_votes
        || spec.lockstep_off
        || spec.has_marks()
        || spec.dump.is_some()
        || spec.probe.is_some()
        || super::check_extent(code).is_err()
        || code
            .iter()
            .any(|inst| inst.branch_target().is_some_and(|target| target <= inst.pc))
    {
        return None;
    }

    let mut s = [None; 106];
    for word in 0..spec.user_sgprs {
        *s.get_mut(usize::from(spec.user_base.checked_add(word)?))? =
            Some(Word::Input(CommandInput::User(word)));
    }
    let mut values = Values {
        s,
        v: [None; 256],
        exec_empty: None,
        scc: None,
    };
    let mut folded = Vec::new();
    let mut tests = Vec::new();
    let mut index = 0;
    while let Some(inst) = code.get(index) {
        if inst.is_endpgm() {
            break;
        }
        if let Some(target) = inst.branch_target() {
            let name = inst.base_name()?;
            let taken = if name == "s_branch" {
                true
            } else {
                let (test, expected, taken) = match name {
                    "s_cbranch_execz" | "s_cbranch_execnz" => {
                        let Some(test) = values.exec_empty else { break };
                        (test, false, name == "s_cbranch_execz")
                    }
                    "s_cbranch_scc0" | "s_cbranch_scc1" => {
                        let Some(test) = values.scc else { break };
                        let Some(value) = test.eval(inputs) else {
                            break;
                        };
                        (test, value, value == (name == "s_cbranch_scc1"))
                    }
                    _ => break,
                };
                if !tests.contains(&(test, expected)) {
                    tests.push((test, expected));
                }
                folded.push((index, taken));
                taken
            };
            if taken {
                index = code.binary_search_by_key(&target, |inst| inst.pc).ok()?;
                continue;
            }
        } else if !values.step(inst, plan, inputs) {
            break;
        }
        index += 1;
    }
    if folded.is_empty() {
        return None;
    }

    let mut rewritten = code.to_vec();
    for (index, taken) in folded {
        let inst = &mut rewritten[index];
        let (opcode, immediate) = if taken { (2, inst.simm16()) } else { (0, 0) };
        inst.op = opcode;
        inst.w0 = 0xbf80_0000 | u32::from(opcode) << 16 | u32::from(immediate);
    }
    let mut live = vec![false; code.len()];
    let mut pending = vec![0];
    while let Some(index) = pending.pop() {
        if std::mem::replace(live.get_mut(index)?, true) {
            continue;
        }
        let inst = &rewritten[index];
        if let Some(target) = inst.branch_target() {
            pending.push(code.binary_search_by_key(&target, |inst| inst.pc).ok()?);
            if inst.base_name() == Some("s_branch") {
                continue;
            }
        }
        if !inst.is_endpgm() {
            pending.push(index + 1);
        }
    }
    if !code.iter().zip(&live).any(|(inst, &live)| {
        !live
            && inst.enc == Enc::Mimg
            && !inst
                .base_name()
                .is_some_and(|name| name.starts_with("image_store"))
    }) {
        return None;
    }
    let program: Vec<_> = rewritten
        .into_iter()
        .zip(live)
        .filter_map(|(inst, live)| live.then_some(inst))
        .collect();
    let plan_out = analysis::analyze_native(
        &program,
        spec.user_sgprs,
        spec.user_base,
        &translate::spec_seeds(spec),
    );
    if !plan_out.errors.is_empty() {
        return None;
    }
    let mut spec_out = spec.clone();
    spec_out.resources = plan_out
        .resources
        .iter()
        .map(|resource| {
            // Small indexes can change after control flow is pruned. Only carry
            // a specialization if the reaching descriptor is still the same.
            let old = plan.resources.iter().position(|candidate| {
                candidate.kind == resource.kind
                    && candidate.dwords == resource.dwords
                    && candidate.table == resource.table
            })?;
            spec.resources.get(old).cloned()
        })
        .collect::<Option<_>>()?;
    Some(ImageAccessVariant {
        code: program,
        plan: plan_out,
        spec: spec_out,
        guard: ImageAccessGuard { tests },
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Word {
    Constant(u32),
    Input(CommandInput),
}

impl Word {
    fn eval(self, inputs: &(impl CommandInputs + ?Sized)) -> Option<u32> {
        match self {
            Self::Constant(value) => Some(value),
            Self::Input(CommandInput::User(word)) => inputs.user_word(word),
            Self::Input(CommandInput::Scalar { load, word }) => inputs.scalar_word(load, word),
            Self::Input(CommandInput::Image {
                pc,
                resource,
                component,
            }) => inputs.uniform_image_load(pc, resource, component),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Comparison {
    op: &'static str,
    a: Word,
    b: Word,
}

impl Comparison {
    fn eval(self, inputs: &(impl CommandInputs + ?Sized)) -> Option<bool> {
        compare(self.op, self.a.eval(inputs)?, self.b.eval(inputs)?)
    }
}

struct Values {
    s: [Option<Word>; 106],
    v: [Option<Word>; 256],
    // The compare that is known false and emptied EXEC.
    exec_empty: Option<Comparison>,
    scc: Option<Comparison>,
}

impl Values {
    fn read(&self, inst: &Inst, operand: u16) -> Option<Word> {
        match operand {
            // Special scalar registers are not ordinary user words.
            0..=105 => self.s[usize::from(operand)],
            128..=192 => Some(Word::Constant(u32::from(operand - 128))),
            193..=208 => Some(Word::Constant(0u32.wrapping_sub(u32::from(operand - 192)))),
            240..=247 => Some(Word::Constant(
                [0.5f32, -0.5, 1., -1., 2., -2., 4., -4.][usize::from(operand - 240)].to_bits(),
            )),
            255 => inst.lit.map(Word::Constant),
            256..=511 => self.v[usize::from(operand - 256)],
            _ => None,
        }
    }

    fn step(&mut self, inst: &Inst, plan: &Plan, inputs: &(impl CommandInputs + ?Sized)) -> bool {
        let Some(name) = inst.base_name() else {
            return false;
        };
        match (inst.enc, name) {
            (Enc::Sopp, "s_nop" | "s_waitcnt" | "s_inst_prefetch") => {}
            (Enc::Sop1, "s_mov_b32") if inst.sdst() <= 105 => {
                self.s[usize::from(inst.sdst())] = self.read(inst, inst.ssrc0());
            }
            (Enc::Sopc, name) => {
                self.scc = self
                    .read(inst, inst.ssrc0())
                    .zip(self.read(inst, inst.ssrc1()))
                    .zip(name.strip_prefix("s_cmp_"))
                    .map(|((a, b), op)| Comparison { op, a, b });
            }
            (Enc::Smem, name) if name.starts_with("s_load_dword") => {
                let Some(load) = plan.inst_load.get(&inst.pc).copied() else {
                    return false;
                };
                let first = usize::from(inst.sdst());
                let words = plan.loads[load].dwords;
                let end = first + words as usize;
                // Some loads also replace VCC. We track only ordinary SGPRs.
                if end > usize::from(crate::OP_EXEC_LO) {
                    return false;
                }
                for register in first..end.min(self.s.len()) {
                    self.s[register] = Some(Word::Input(CommandInput::Scalar {
                        load,
                        word: (register - first) as u32,
                    }));
                }
            }
            (Enc::Vop1, "v_mov_b32") if inst.ext == Ext::None => {
                if self.exec_empty.is_none() {
                    self.v[usize::from(inst.vdst())] = self.read(inst, inst.src(0));
                }
            }
            (Enc::Vop3, "v_lshl_add_u32") => {
                if self.exec_empty.is_none() {
                    self.v[usize::from(inst.vdst())] = None;
                }
            }
            (Enc::Vopc, name) if inst.ext == Ext::None && name.starts_with("v_cmpx_") => {
                if self.exec_empty.is_none() {
                    let Some((a, b)) = self
                        .read(inst, inst.src(0))
                        .zip(self.read(inst, inst.src(1)))
                    else {
                        return false;
                    };
                    let test = Comparison {
                        op: &name["v_cmpx_".len()..],
                        a,
                        b,
                    };
                    if test.eval(inputs) != Some(false) {
                        return false;
                    }
                    self.exec_empty = Some(test);
                }
            }
            (Enc::Mimg, "image_load" | "image_load_mip")
                if !inst.mimg_d16() && inst.w0 & (1 << 16) == 0 =>
            {
                let Some(&(resource, None)) = plan.inst_res.get(&inst.pc) else {
                    return false;
                };
                if plan.resources[resource].kind != ResKind::Image
                    || plan.resources[resource].written
                {
                    return false;
                }
                if self.exec_empty.is_none() {
                    let mut dst = usize::from(inst.vdst());
                    for component in 0..4 {
                        if inst.mimg_dmask() & (1 << component) != 0 {
                            let Some(word) = self.v.get_mut(dst) else {
                                return false;
                            };
                            *word = Some(Word::Input(CommandInput::Image {
                                pc: inst.pc,
                                resource,
                                component,
                            }));
                            dst += 1;
                        }
                    }
                }
            }
            _ => return false,
        }
        true
    }
}

fn compare(op: &str, a: u32, b: u32) -> Option<bool> {
    let (predicate, kind) = op.rsplit_once('_')?;
    let order = match kind {
        "u32" => a.cmp(&b),
        "i32" => (a as i32).cmp(&(b as i32)),
        "f32" => {
            let (a, b) = (f32::from_bits(a), f32::from_bits(b));
            // Denormal and unordered inputs need additional numeric rules.
            if a.is_subnormal() || b.is_subnormal() {
                return None;
            }
            a.partial_cmp(&b)?
        }
        _ => return None,
    };
    Some(match predicate {
        "eq" => order.is_eq(),
        "lg" | "neq" => !order.is_eq(),
        "lt" => order.is_lt(),
        "le" => !order.is_gt(),
        "gt" => order.is_gt(),
        "ge" | "nlt" => !order.is_lt(),
        _ => return None,
    })
}
