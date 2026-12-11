//! Boolean domain of the register-only vertex and pixel spec gates.
//!
//! FIELDS supplies the pinned and selectable masks. The other projections
//! are the ones consumed by pixel_spec_from_regs: sample mode, input layout,
//! interpolant count/words, MRT exports and POPS. Register words outside
//! these projections can still change the returned typed Spec.

use super::*;
use std::collections::BTreeMap;

struct Clause {
    addr: u32,
    mask: u32,
    accepted: Vec<u32>,
}

impl Clause {
    fn fixed(addr: u32, mask: u32, want: u32) -> Self {
        Self {
            addr,
            mask,
            accepted: vec![want & mask],
        }
    }

    fn holds(&self, word: u32) -> bool {
        self.accepted.contains(&(word & self.mask))
    }
}

#[derive(Clone, Copy, Default)]
struct Word {
    mask: u32,
    bits: u32,
}

impl Word {
    fn extend(self, mask: u32, bits: u32) -> Option<Self> {
        ((self.bits ^ bits) & self.mask & mask == 0).then(|| Self {
            mask: self.mask | mask,
            bits: self.bits | (bits & mask),
        })
    }

    fn rejecting(self, clause: &Clause) -> Option<u32> {
        let free = clause.mask & !self.mask;
        let combinations = 1u64 << free.count_ones();
        // Walk at most the accepted-set size plus one. Each subset of
        // 'free' gives one assignment on the full projected word.
        let attempts = combinations.min(1 + clause.accepted.len() as u64);
        let mut subset = 0u32;
        for _ in 0..attempts {
            let word = self.bits | subset;
            if !clause.holds(word) {
                return Some(word);
            }
            subset = subset.wrapping_sub(free) & free;
        }
        None
    }
}

fn satisfying(word: Word, clauses: &[&Clause]) -> Option<u32> {
    let Some((first, rest)) = clauses.split_first() else {
        return Some(word.bits);
    };
    first
        .accepted
        .iter()
        .find_map(|&good| satisfying(word.extend(first.mask, good)?, rest))
}

fn known(regs: &Regs, addr: u32) -> Word {
    if regs.proven_addr(addr) {
        let (space, index) = Regs::resolve(addr).expect("stage input register");
        Word {
            mask: u32::MAX,
            bits: regs.get(space, index),
        }
    } else {
        Word::default()
    }
}

fn set_unknown(regs: &Regs, scratch: &mut Regs, addr: u32, bits: u32) {
    if !regs.proven_addr(addr) {
        let (space, index) = Regs::resolve(addr).expect("stage input register");
        // Only the scratch decoder reads these words. Keep the proof and
        // pending-register journals untouched.
        match space {
            Space::Ctx => scratch.ctx[index as usize] = bits,
            Space::Sh => scratch.sh[index as usize] = bits,
            Space::Uc => scratch.uc[index as usize] = bits,
        }
    }
}

fn folded_clauses(pins: &[Pin], choices: &[Choice], free: &[(u32, u32)]) -> Vec<Clause> {
    let mut clauses: Vec<_> = pins
        .iter()
        .map(|pin| Clause::fixed(pin.addr, pin_mask(pin, free), pin.want))
        .collect();
    clauses.extend(choices.iter().map(|choice| {
        Clause {
            addr: choice.addr,
            mask: choice.mask << choice.lo,
            accepted: choice
                .values
                .iter()
                .map(|&bits| bits << choice.lo)
                .collect(),
        }
    }));
    clauses
}

const AA: u32 = 0x28be0;
const EQAA: u32 = 0x28804;

fn pixel_modes(regs: &Regs) -> [Option<(u32, u32)>; 2] {
    let mut cases = [None; 2];
    for aa in 0..8 {
        if context(regs, AA).is_some_and(|current| current & 7 != aa) {
            continue;
        }
        for iter in 0..8 {
            if context(regs, EQAA).is_some_and(|current| current >> 4 & 7 != iter) {
                continue;
            }
            let per_sample = predicate::sample_mode_fields(aa, iter).passes();
            cases[usize::from(per_sample)].get_or_insert((aa, iter));
        }
    }
    cases
}

fn pixel_clauses(regs: &Regs, per_sample: bool, barycentric: bool, interlock: bool) -> Vec<Clause> {
    let f = folded();
    let mut clauses = folded_clauses(&f.pixel, &f.pixel_choices, pixel_free_fields(per_sample));
    if per_sample {
        clauses.extend([
            Clause::fixed(SPI_BARYC_CNTL, 3 << 16, 2 << 16),
            Clause::fixed(SPI_PS_INPUT_ADDR, 1 << 14, 0),
        ]);
    }
    for slot in 0..8 {
        clauses.push(Clause {
            addr: SPI_SHADER_COL_FORMAT,
            mask: 15 << (slot * 4),
            accepted: (0..16)
                .map(|value| value << (slot * 4))
                .filter(|&word| !pixel_export_bad(word, slot))
                .collect(),
        });
    }
    // If NUM_INTERP is unknown, count zero is the weakest class. It
    // drops every slot gate and changes no other acceptance condition.
    // The complementary refusal is witnessed by an invalid count.
    let count = context(regs, SPI_PS_IN_CONTROL)
        .and_then(pixel_input_count)
        .unwrap_or(0);
    let mut accepted = Vec::new();
    if count != 0 {
        let ctl_mask = 0x3f | (1 << 10) | if barycentric { 0 } else { 0xf << 13 };
        for offset in 0..64 {
            for flat in 0..2 {
                for wrap in 0..if barycentric { 1 } else { 16 } {
                    let word = offset | flat << 10 | wrap << 13;
                    if !pixel_input_offset_bad(word)
                        && pixel_wrap_supported(barycentric, pixel_input_wrap(word) != 0)
                    {
                        accepted.push(word);
                    }
                }
            }
        }
        for slot in 0..count {
            let addr = SPI_PS_INPUT_CNTL_0 + 4 * slot;
            clauses.push(Clause::fixed(addr, f.cntl_mask, 0));
            clauses.push(Clause {
                addr,
                mask: ctl_mask,
                accepted: accepted.clone(),
            });
        }
    }
    // gfx103 DB_SHADER_CONTROL, AMD's 16/17 and 22:20.
    let pops_words = (0..32).map(|bits| ((bits & 3) << 16) | ((bits >> 2) << 20));
    clauses.push(Clause {
        addr: DB_SHADER_CONTROL,
        mask: (3 << 16) | (7 << 20),
        accepted: pops_words
            .filter(|&word| targets::pops_form(word, interlock).is_ok())
            .collect(),
    });
    clauses
}

fn examine(
    regs: &Regs,
    fixed: &[(u32, Word)],
    clauses: &[Clause],
    pixel: bool,
    native_accepts: &mut impl FnMut(&Regs) -> bool,
    pass: &mut Option<Regs>,
    fails: &mut bool,
) {
    let mut grouped = BTreeMap::<u32, Vec<_>>::new();
    for clause in clauses {
        let addr = if pixel && clause.addr == SPI_PS_INPUT_ENA {
            SPI_PS_INPUT_ADDR
        } else {
            clause.addr
        };
        grouped.entry(addr).or_default().push(clause);
    }
    if pixel {
        grouped.entry(SPI_PS_INPUT_ADDR).or_default();
    }
    // Fixed selector masks identify this class, and the original proof
    // supplies the exact words at other known addresses.
    let base = |addr| {
        let word = known(regs, addr);
        if let Some((_, chosen)) = fixed.iter().find(|&&(at, _)| at == addr) {
            word.extend(chosen.mask, chosen.bits)
                .expect("selector class is feasible")
        } else {
            word
        }
    };
    let mut accepted = regs.clone();
    let mut rejected = regs.clone();
    for &(addr, _) in fixed {
        set_unknown(regs, &mut accepted, addr, base(addr).bits);
        set_unknown(regs, &mut rejected, addr, base(addr).bits);
    }
    let mut found_rejection = false;
    let mut possible = true;
    for (addr, rules) in grouped {
        let input = base(addr);
        let paired = pixel && addr == SPI_PS_INPUT_ADDR;
        let enable = paired.then(|| base(SPI_PS_INPUT_ENA)).unwrap_or_default();
        if let Some(bits) = input
            .extend(enable.mask, enable.bits)
            .and_then(|word| satisfying(word, &rules))
        {
            set_unknown(regs, &mut accepted, addr, bits);
            if paired {
                set_unknown(regs, &mut accepted, SPI_PS_INPUT_ENA, bits);
            }
        } else {
            possible = false;
        }
        if !found_rejection && !*fails {
            for clause in rules {
                if let Some(bad) = base(clause.addr).rejecting(clause) {
                    set_unknown(regs, &mut rejected, clause.addr, bad);
                    found_rejection = true;
                    break;
                }
            }
            // ENA=ADDR is the only equality between independent words.
            // A missing half can take any other value in the same mode.
            if paired && !found_rejection {
                if input.bits != enable.bits {
                    set_unknown(regs, &mut rejected, addr, input.bits);
                    set_unknown(regs, &mut rejected, SPI_PS_INPUT_ENA, enable.bits);
                    found_rejection = true;
                } else if enable.mask != u32::MAX || input.mask != u32::MAX {
                    let (addr, word) = if enable.mask != u32::MAX {
                        (SPI_PS_INPUT_ENA, enable)
                    } else {
                        (SPI_PS_INPUT_ADDR, input)
                    };
                    set_unknown(
                        regs,
                        &mut rejected,
                        addr,
                        word.bits ^ (!word.mask & word.mask.wrapping_add(1)),
                    );
                    found_rejection = true;
                }
            }
        }
    }
    if possible && pass.is_none() {
        let accepted_by_native = native_accepts(&accepted);
        debug_assert!(
            accepted_by_native,
            "stage interface clauses lost a native guard"
        );
        if accepted_by_native {
            *pass = Some(accepted);
        }
    }
    if (found_rejection || !possible) && !*fails {
        *fails = !native_accepts(&rejected);
        debug_assert!(
            *fails,
            "stage interface rejection did not reach the native guard"
        );
    }
}

pub(super) fn domain<C: Census>(
    stages: &NativeStages<C>,
    regs: &Regs,
    vertex: bool,
    instance: Option<u16>,
) -> (Outcome, Option<Regs>) {
    let mut pass = None;
    let mut fail = false;
    // This projection fixes all accepted-mask clauses in each reachable
    // mode. Their complement is any failed clause (or ENA != ADDR), so
    // a concrete native decision represents each satisfiable side.
    if vertex {
        let f = folded();
        let mut clauses = folded_clauses(&f.vertex, &f.vertex_choices, &[]);
        clauses.push(Clause::fixed(
            VGT_SHADER_STAGES_EN,
            VGT_STAGES_LEGACY | VGT_STAGES_PRIMGEN_EN,
            VGT_STAGES_PRIMGEN_EN,
        ));
        examine(
            regs,
            &[],
            &clauses,
            false,
            &mut |r| translation_input!(VertexSpec, stages.vertex_spec(r, instance), |_| {
                Some(translation_checks::Input::Values(translation_checks::STAGE_FIELDS))
            }).is_ok(),
            &mut pass,
            &mut fail,
        );
    } else {
        let mut native = |r: &Regs| {
            translation_input!(PixelSpec, stages.pixel_spec_impl::<false>(r, crate::gpu::offer_modes::current()), |_| {
                Some(translation_checks::Input::Values(translation_checks::STAGE_FIELDS))
            }).is_ok()
        };
        let count = context(regs, SPI_PS_IN_CONTROL);
        if count.is_some_and(|word| pixel_input_count(word).is_none()) {
            fail = !native(regs);
        } else {
            if count.is_none() {
                let mut bad = regs.clone();
                set_unknown(regs, &mut bad, SPI_PS_IN_CONTROL, 33);
                fail = !native(&bad);
            }
            for (per_sample, mode) in pixel_modes(regs).into_iter().enumerate() {
                let Some((aa, iter)) = mode else { continue };
                let mut fixed = vec![
                    (AA, Word { mask: 7, bits: aa }),
                    (
                        EQAA,
                        Word {
                            mask: 7 << 4,
                            bits: iter << 4,
                        },
                    ),
                ];
                if count.is_none() {
                    fixed.push((SPI_PS_IN_CONTROL, Word { mask: 63, bits: 0 }));
                }
                let clauses = pixel_clauses(
                    regs,
                    per_sample == 1,
                    stages.device.barycentric,
                    stages.device.pixel_interlock,
                );
                examine(
                    regs,
                    &fixed,
                    &clauses,
                    true,
                    &mut native,
                    &mut pass,
                    &mut fail,
                );
            }
        }
    }
    let outcome = if pass.is_some() || fail {
        Outcome::InterfaceDomain {
            success_possible: pass.is_some(),
            failure_possible: fail,
        }
    } else {
        Outcome::Unresolved("stage_register_domain_has_no_decisive_witness")
    };
    (outcome, pass)
}
