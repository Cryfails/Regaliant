//! Acceptance of a register-derived graphics spec with missing register words.
//! All presented variants are private. A representative can prove a guard
//! disposition, but its spec never becomes a command or a translation input.

use super::*;
use std::collections::BTreeMap;

const AA_CONFIG: u32 = 0x28be0;
const EQAA: u32 = 0x28804;


struct Projection<'a> {
    known: &'a Regs,
    regs: Regs,
    first_failure: Option<(u32, u32, u32)>,
}

impl<'a> Projection<'a> {
    fn new(known: &'a Regs) -> Self {
        Self {
            known,
            regs: known.clone(),
            first_failure: None,
        }
    }

    fn assign(&mut self, addr: u32, mask: u32, value: u32, failure: Option<u32>) {
        if self.known.proven_addr(addr) {
            return;
        }
        let old = self.regs.by_addr(addr);
        self.write(addr, (old & !mask) | (value & mask));
        if let Some(value) = failure {
            self.first_failure.get_or_insert((addr, mask, value));
        }
    }

    fn write(&mut self, addr: u32, word: u32) {
        let (space, index) = Regs::resolve(addr).expect("sourced stage register");
        match space {
            Space::Ctx => self.regs.ctx[index as usize] = word,
            Space::Sh => self.regs.sh[index as usize] = word,
            Space::Uc => self.regs.uc[index as usize] = word,
        }
    }

    fn interface(&mut self, pins: &[Pin], choices: &[Choice], free: &[(u32, u32)]) {
        for pin in pins {
            let mask = pin_mask(pin, free);
            let flip = mask & mask.wrapping_neg();
            self.assign(
                pin.addr,
                mask,
                pin.want,
                (flip != 0).then_some(pin.want ^ flip),
            );
        }
        for choice in choices {
            // The choice mask is the sourced field width. Staying in that
            // mask, one member of its list and one nonmember cover its gate.
            let accepted = choice.values[0];
            let refused = (0..=choice.mask).find(|&v| !predicate::choice(choice, v).passes());
            self.assign(
                choice.addr,
                choice.mask << choice.lo,
                accepted << choice.lo,
                refused.map(|v| v << choice.lo),
            );
        }
    }

    fn sample(&mut self, aa: u32, iter: u32) {
        self.assign(AA_CONFIG, 7, aa, None);
        self.assign(EQAA, 7 << 4, iter << 4, None);
    }

    fn export_formats(&mut self) {
        if self.known.proven_addr(SPI_SHADER_COL_FORMAT) {
            return;
        }
        let mut rejected = None;
        // Mesa gfx103 SPI_SHADER_COL_FORMAT has eight independent four-bit
        // nibbles. The native gate is the conjunction of their acceptance.
        // Holding the other seven at accepted format 0 isolates each of the
        // sixteen values at each slot. No product of accepted classes can
        // fail here, and one refused class suffices to fail the whole gate.
        for slot in 0..8 {
            for format in 0..16 {
                let word = format << (4 * slot);
                if predicate::export_formats_refused::<false>(word, |_, _, _| {}) {
                    rejected.get_or_insert(word);
                }
            }
        }
        self.assign(SPI_SHADER_COL_FORMAT, u32::MAX, 0, rejected);
    }

    fn controls(&mut self, per_sample: bool) {
        if per_sample {
            self.assign(SPI_BARYC_CNTL, 3 << 16, 2 << 16, Some(0));
            self.assign(SPI_PS_INPUT_ADDR, 1 << 14, 0, Some(1 << 14));
        }
        // ENA has no pins or choices of its own. Equality ties it to ADDR:
        // a known side forces the other, and two unknown sides can take the
        // already constrained ADDR. One flipped bit always proves inequality.
        let ena = self.known.proven_addr(SPI_PS_INPUT_ENA);
        let addr = self.known.proven_addr(SPI_PS_INPUT_ADDR);
        if ena && !addr {
            let word = self.known.by_addr(SPI_PS_INPUT_ENA);
            self.assign(SPI_PS_INPUT_ADDR, u32::MAX, word, Some(word ^ 1));
        } else if !ena {
            let word = self.regs.by_addr(SPI_PS_INPUT_ADDR);
            self.assign(SPI_PS_INPUT_ENA, u32::MAX, word, Some(word ^ 1));
        }
        // The folded NUM_INTERP choice starts at zero, which omits every
        // optional slot. A fixed valid count instead requires each slot,
        // where OFFSET=0, flat clear, CYL_WRAP=0 and reserved bits zero pass.
        let count = self.regs.by_addr(SPI_PS_IN_CONTROL) & 63;
        for slot in 0..count.min(32) {
            self.assign(SPI_PS_INPUT_CNTL_0 + 4 * slot, u32::MAX, 0, Some(63));
        }
        // AMD DB_SHADER_CONTROL bits 16, 17 and 22:20. Off with EXEC_IF_
        // OVERLAPPED clear asks nothing of the device. Bit 17 always refuses.
        self.assign(DB_SHADER_CONTROL, (3 << 16) | (7 << 20), 0, Some(1 << 17));
    }

    fn outcomes(
        mut self,
        check: impl Fn(&Regs) -> Result<Spec, Refuse>,
    ) -> (Option<(Regs, Spec)>, bool) {
        // The representative satisfies each unknown independent gate, and
        // correlated gates are fixed above by the joint mode and ENA/ADDR
        // equality. A refusal at this point is therefore forced for this
        // class by a known operand (or a forced equality operand).
        let Ok(spec) = check(&self.regs) else {
            return (None, true);
        };
        let fails = if let Some((addr, mask, value)) = self.first_failure {
            let old = self.regs.by_addr(addr);
            self.write(addr, (old & !mask) | (value & mask));
            let fails = check(&self.regs).is_err();
            self.write(addr, old);
            fails
        } else {
            false
        };
        (Some((self.regs, spec)), fails)
    }
}

pub(super) struct Domain {
    pub outcome: Outcome,
    pub witness: Option<(Regs, Spec)>,
}

pub(super) fn evaluate<C: Census>(
    stages: &NativeStages<C>,
    regs: &Regs,
    vertex: bool,
    slot: Option<u16>,
) -> Domain {
    let fields = folded();
    let mut witness = None;
    let mut fails = false;
    if vertex {
        let mut p = Projection::new(regs);
        p.interface(&fields.vertex, &fields.vertex_choices, &[]);
        p.assign(
            VGT_SHADER_STAGES_EN,
            VGT_STAGES_LEGACY | VGT_STAGES_PRIMGEN_EN,
            VGT_STAGES_PRIMGEN_EN,
            Some(0),
        );
        (witness, fails) = p.outcomes(|regs| stages.vertex_spec(regs, slot));
    } else {
        // Only PerSample changes acceptance of the interface. The native
        // sample decoder is total over the two independent three-bit fields.
        // Single and Multi differ in the resulting spec but share these gates.
        let known_aa = context(regs, AA_CONFIG).map(|v| v & 7);
        let known_iter = context(regs, EQAA).map(|v| (v >> 4) & 7);
        let mut modes = [None; 2];
        for aa in 0..8 {
            for iter in 0..8 {
                if known_aa.is_none_or(|v| aa == v) && known_iter.is_none_or(|v| iter == v) {
                    let per_sample = predicate::sample_mode_fields(aa, iter).passes();
                    modes[usize::from(per_sample)].get_or_insert((aa, iter));
                }
            }
        }
        for (k, (aa, iter)) in modes
            .into_iter()
            .enumerate()
            .filter_map(|(k, pair)| pair.map(|pair| (k, pair)))
        {
            let mut p = Projection::new(regs);
            p.sample(aa, iter);
            p.interface(
                &fields.pixel,
                &fields.pixel_choices,
                pixel_free_fields(k != 0),
            );
            p.export_formats();
            p.controls(k != 0);
            let (pass, fail) = p.outcomes(|regs| {
                stages.pixel_spec_impl::<false>(regs, crate::gpu::offer_modes::current())
            });
            if witness.is_none() {
                witness = pass;
            }
            fails |= fail;
        }
    }
    Domain {
        outcome: Outcome::StageSpecDomain {
            passes: witness.is_some(),
            fails,
        },
        witness,
    }
}

use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

const MRT_ROWS: [RowKey<'static>; 3] = [
    RowKey {
        family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::pixel_spec_with",
        check: "stage.pixel.export_format", part: "0", prerequisite: "reached native MRT slot guard",
    },
    RowKey {
        family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::pixel_spec_with",
        check: "site.4dd2b2ad3ade.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain",
    },
    RowKey {
        family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::pixel_spec_with",
        check: "site.675ad07e1f12.1", part: "0", prerequisite: "reached native MRT slot guard",
    },
];

const MRT_CLASSES: [&str; 9] = [
    "all_eight_accepted",
    "first_refused_slot_0", "first_refused_slot_1", "first_refused_slot_2", "first_refused_slot_3",
    "first_refused_slot_4", "first_refused_slot_5", "first_refused_slot_6", "first_refused_slot_7",
];

fn observe_mrt<C: Census>(
    stages: &NativeStages<C>, regs: &Regs, row: RowKey<'static>, class: usize,
    batch: &mut WitnessBatch, run: Run, at: At,
) -> Result<Spec, Refuse> {
    let mut evaluation = Evaluation::<On>::begin(batch, || Input {
        row, scenario: "varied_color_export_word", class: MRT_CLASSES[class],
        occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
        run,
        provenance: Provenance::Varied {
            domain: "eight independent SPI_SHADER_COL_FORMAT nibbles, each 0 to 15",
            representative: MRT_CLASSES[class],
            preserved: "all other command-time stage registers and device facts",
        },
        // The selected gate only reads the color word; stage prerequisites
        // still run with the current device and the unchanged register book.
        device_offer: 0,
        specialization: "native pixel specification through the color format guard",
    });
    stages.pixel_spec_with_exports::<false, false, _>(regs, crate::gpu::offer_modes::current(), &mut evaluation, |_, _, _| {}, || close_seal::adopt_census::<false, C, _>(&mut rdna::seal::Evaluation::off()))
}

pub(super) fn observe_mrt_domain<C: Census>(stages: &NativeStages<C>, regs: &Regs, scope: &mut Scope, at: At) {
    use crate::gpu::native_frame::issue::allwhy::what_if::Policy;
    let Some(run) = scope.shader_checks.seal_run() else { return };
    let batch = <On as Policy>::seal_batch(scope);
    // With all other registers fixed, the first refused nibble determines
    // the refusal. Each legal word is all accepted or has exactly one first
    // failure; 0 is accepted and 10 refused in every independent nibble.
    let mut variant = regs.clone();
    for class in 0..MRT_CLASSES.len() {
        let word = if class == 0 { 0 } else { 10 << (4 * (class - 1)) };
        variant.set(Space::Ctx, (SPI_SHADER_COL_FORMAT - 0x28000) / 4, word);
        for row in MRT_ROWS {
            let _ = observe_mrt(stages, &variant, row, class, batch, run, at);
        }
    }
}

#[cfg(test)]
pub(crate) fn mrt_seal_fixtures() -> WitnessBatch {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let decoder: NativeStages = NativeStages::with_device(false, DeviceFacts::default());
    let baseline = iface_baseline().proven_for_test();
    let modes = &crate::gpu::offer_modes::Modes::NONE;
    let col_reg = (SPI_SHADER_COL_FORMAT - 0x28000) / 4;
    let runs = (0..8).flat_map(|slot| (0..16).map(move |format| (slot, format)))
        .map(|(slot, format)| (format << (4 * slot), (format >= 10).then_some(slot), Some((slot, format))))
        .chain([(0x9999_9999, None, None), (0xf00a_0000, Some(4), None)]);
    let mut batch = WitnessBatch::default();
    for (word, fail, field) in runs {
        let mut regs = baseline.clone();
        regs.set(Space::Ctx, col_reg, word);
        let expected = if fail.is_some() { rdna::seal::Outcome::Fail } else { rdna::seal::Outcome::Pass };
        let at = At { queue: 0, submit: 0, seq: u64::from(word), packet: 0 };
        let off = decoder.pixel_spec_with(&regs, modes);
        for row in MRT_ROWS {
            let native = observe_mrt(&decoder, &regs, row, fail.map_or(0, |slot| slot + 1), &mut batch, Run::Fixture, at);
            assert_eq!(native.as_ref().err().map(|e| e.detail), off.as_ref().err().map(|e| e.detail));
            match native {
                Ok(spec) => {
                    assert!(fail.is_none());
                    if let Some((slot, format)) = field {
                        assert_eq!(spec.mrt[slot].export_format, format as u8);
                    }
                }
                Err(error) => {
                    assert!(fail.is_some());
                    assert_eq!(error.detail, "spi_col_format");
                }
            }
            assert_eq!(batch.events().last().unwrap().0.outcome(), expected);
        }
        let domain = evaluate(&decoder, &regs, false, None);
        assert_eq!(domain.outcome, Outcome::StageSpecDomain { passes: fail.is_none(), fails: fail.is_some() });
    }
    // The same field is present, but an earlier stage refusal means no
    // format decision is reached. A projected invalid nibble earns nothing.
    let mut earlier = baseline;
    earlier.set(Space::Ctx, col_reg, 10);
    earlier.set(Space::Ctx, (SPI_PS_IN_CONTROL - 0x28000) / 4, 33);
    let prior = batch.events().count();
    let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
    assert_eq!(observe_mrt(&decoder, &earlier, MRT_ROWS[0], 1, &mut batch, Run::Fixture, at).err().unwrap().detail, "ps_in_control_count");
    assert_eq!(batch.events().count(), prior);
    batch
}

#[cfg(test)]
#[test]
fn mrt_export_domain_seal() {
    let batch = mrt_seal_fixtures();
    let catalogue = crate::seal_audit::catalogues::Catalogue::in_tree(crate::seal_audit::catalogues::runtime_path(), "wiftrans").unwrap();
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter().filter(|entry| MRT_ROWS.contains(&entry.row)).collect();
    assert_eq!(entries.len(), MRT_ROWS.len() * 9);
    let rows = catalogue.catalogue_rows().unwrap().into_iter().filter(|row| MRT_ROWS.contains(&row.key));
    let audit = crate::seal_audit::verify(rows, &entries, [&batch], crate::seal_audit::AuditMode::UNIT, &Default::default()).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}

// The Boolean domain uses FIELDS for pinned and selectable masks and
// pixel_spec_from_regs for the remaining projections.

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
    domain_with_trials(stages, regs, vertex, instance, None)
}

pub(super) fn domain_with_trials<C: Census>(
    stages: &NativeStages<C>, regs: &Regs, vertex: bool, instance: Option<u16>,
    mut trials: Option<register_seal::RegisterTrials<'_>>,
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
            &mut |r| {
                if let Some(trials) = trials.as_mut() {
                    return trials.trial(stages, r, true, instance).is_ok();
                }
                translation_input!(VertexSpec, stages.vertex_spec(r, instance), |_| {
                    Some(translation_checks::Input::Values(translation_checks::STAGE_FIELDS))
                }).is_ok()
            },
            &mut pass,
            &mut fail,
        );
    } else {
        let mut native = |r: &Regs| {
            if let Some(trials) = trials.as_mut() {
                return trials.trial(stages, r, false, instance).is_ok();
            }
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
