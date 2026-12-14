//! Acceptance of a register-derived graphics spec with missing register words.
//! All presented variants are private. A representative can prove a guard
//! disposition, but its spec never becomes a command or a translation input.

use super::*;
use std::collections::BTreeMap;

const EQAA: u32 = 0x28804;

#[cfg(test)]
use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

#[cfg(test)]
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

#[cfg(test)]
const MRT_CLASSES: [&str; 9] = [
    "all_eight_accepted",
    "first_refused_slot_0", "first_refused_slot_1", "first_refused_slot_2", "first_refused_slot_3",
    "first_refused_slot_4", "first_refused_slot_5", "first_refused_slot_6", "first_refused_slot_7",
];

#[cfg(test)]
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
        let (outcome, _) = domain(&decoder, &regs, false, None);
        assert_eq!(outcome, Outcome::InterfaceDomain { success_possible: fail.is_none(), failure_possible: fail.is_some() });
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

fn pixel_mode_proved(regs: &Regs) -> bool {
    use super::super::super::msaa;
    regs.proven_addr(AA) && (!matches!(msaa::log2_samples(regs), Ok(1..))
        || context(regs, EQAA).is_some_and(|word| word >> 4 & 7 != 0 || regs.proven_addr(SPI_PS_INPUT_ADDR)))
}

fn count_prefix_proved(regs: &Regs) -> bool {
    let f = folded();
    pixel_mode_proved(regs)
        && [SPI_PS_INPUT_ADDR, SPI_PS_INPUT_ENA].into_iter().all(|addr| regs.proven_addr(addr))
        && f.pixel.iter().all(|pin| regs.proven_addr(pin.addr))
        && f.pixel_choices.iter().all(|choice| regs.proven_addr(choice.addr))
}

pub(super) fn exact_pixel_prefix(regs: &Regs) -> pixel_seal::Inputs {
    let mode = pixel_mode_proved(regs);
    let slots = if count_prefix_proved(regs)
        && [SPI_PS_IN_CONTROL, SPI_SHADER_COL_FORMAT].into_iter().all(|addr| regs.proven_addr(addr))
    {
        let control = regs.by_addr(SPI_PS_IN_CONTROL);
        if pixel_primitive_input_count(control) == 0 {
            pixel_input_count(control)
        } else if regs.proven_addr(SPI_VS_OUT_CONFIG) {
            // The native preflight checks all primitive words before visiting the control prefix.
            pixel_input_count(control).filter(|&count| (control & PS_VERTEX_INPUT_COUNT_MASK..count)
                .all(|slot| regs.proven_addr(SPI_PS_INPUT_CNTL_0 + 4 * slot)))
        } else {
            None
        }
    } else {
        None
    };
    let controls = slots.map_or(0, |count| (0..count)
        .find(|slot| !regs.proven_addr(SPI_PS_INPUT_CNTL_0 + 4 * slot))
        .unwrap_or(count));
    pixel_seal::Inputs::ExactPrefix { mode, controls, wrap: slots == Some(controls) }
}

type PixelVisitor<'a> = dyn FnMut(&Regs, pixel_seal::Guard, &'static str) + 'a;

/// The words that can still reach the next native guard. Retain constraints
/// on each word, since two guards may read different fields of the same word.
struct PixelPrefix<'a> {
    regs: &'a Regs,
    trial: Regs,
    clauses: BTreeMap<u32, Vec<Clause>>,
}

impl<'a> PixelPrefix<'a> {
    fn new(regs: &'a Regs, raster: u32, iter: u32) -> Self {
        let mut prefix = Self { regs, trial: regs.clone(), clauses: BTreeMap::new() };
        prefix.require(Clause::fixed(AA, 7, raster));
        prefix.require(Clause::fixed(EQAA, 7 << 4, iter << 4));
        prefix
    }

    fn solve(&self, clause: &Clause) -> Option<u32> {
        let mut clauses = vec![clause];
        if let Some(earlier) = self.clauses.get(&clause.addr) {
            clauses.extend(earlier);
        }
        satisfying(known(self.regs, clause.addr), &clauses)
    }

    fn require(&mut self, clause: Clause) -> bool {
        let Some(word) = self.solve(&clause) else { return false };
        set_unknown(self.regs, &mut self.trial, clause.addr, word);
        self.clauses.entry(clause.addr).or_default().push(clause);
        true
    }

    fn representative(&mut self, addr: u32, word: u32, guard: pixel_seal::Guard, class: &'static str, visit: &mut PixelVisitor<'_>) {
        let before = self.trial.by_addr(addr);
        set_unknown(self.regs, &mut self.trial, addr, word);
        visit(&self.trial, guard, class);
        set_unknown(self.regs, &mut self.trial, addr, before);
    }

    fn rejecting_word(&self, clause: &Clause) -> Option<u32> {
        let held = known(self.regs, clause.addr);
        if held.mask == u32::MAX {
            return (!clause.holds(held.bits)).then_some(held.bits);
        }
        // A pin's complement is the union of its opposite bits. For a finite
        // choice the mask describes the entire field, so walk its complement.
        if let [accepted] = clause.accepted.as_slice() {
            return (0..32).map(|bit| 1u32 << bit)
                .filter(|bit| bit & clause.mask != 0)
                .find_map(|bit| self.solve(&Clause::fixed(clause.addr, bit, accepted ^ bit)));
        }
        let mut bits = 0u32;
        loop {
            if !clause.holds(bits)
                && let Some(word) = self.solve(&Clause::fixed(clause.addr, clause.mask, bits))
            {
                return Some(word);
            }
            bits = bits.wrapping_sub(clause.mask) & clause.mask;
            if bits == 0 { return None; }
        }
    }

    fn guard(&mut self, clause: Clause, guard: pixel_seal::Guard, class: &'static str, visit: &mut PixelVisitor<'_>) -> bool {
        if let Some(word) = self.rejecting_word(&clause) {
            self.representative(clause.addr, word, guard, class, visit);
        }
        self.require(clause)
    }

    fn layout(&mut self, visit: &mut PixelVisitor<'_>) -> bool {
        use pixel_seal::Guard::Layout;
        if let Some(ena) = context(self.regs, SPI_PS_INPUT_ENA) {
            return self.guard(Clause::fixed(SPI_PS_INPUT_ADDR, u32::MAX, ena), Layout, "unequal_enable_address", visit);
        }
        let addr = self.trial.by_addr(SPI_PS_INPUT_ADDR);
        self.representative(SPI_PS_INPUT_ENA, addr ^ 1, Layout, "unequal_enable_address", visit);
        set_unknown(self.regs, &mut self.trial, SPI_PS_INPUT_ENA, addr);
        true
    }
}

/// Preserve proved words, then walk the native prefix. Each selected branch
/// is a representative input to that decoder. The suffix stays unconstrained
/// until processing reaches it, so later missing words cannot mask an exit.
pub(super) fn pixel_partitions(
    regs: &Regs, device: &DeviceFacts, mut visit: impl FnMut(&Regs, pixel_seal::Guard, &'static str),
) {
    use pixel_seal::Guard;

    if !pixel_mode_proved(regs) {
        let raster = context(regs, AA).map(|word| word & 7);
        let iter = context(regs, EQAA).map(|word| word >> 4 & 7);
        let coverage = context(regs, SPI_PS_INPUT_ADDR).map(|word| word & super::super::super::msaa::PIXEL_MULTI_BITS);
        let mut trial = regs.clone();
        let mut seen = [false; 3];
        for aa in (0..8).filter(|&aa| raster.is_none_or(|known| known == aa)) {
            for shader in (0..8).filter(|&value| iter.is_none_or(|known| value == known)) {
                for address in [0, 1 << 14, 1, 1 << 4, 1 | 1 << 4, 1 << 14 | 1, 1 << 14 | 1 << 4, 1 << 14 | 1 | 1 << 4].into_iter().filter(|&value| coverage.is_none_or(|known| value == known)) {
                    use translate::SampleMode;
                    let mode = super::super::super::msaa::pixel_mode_fields(aa, || shader, address);
                    let (index, class) = match mode {
                        SampleMode::Single => (0, "single_sample_mode"),
                        SampleMode::Multi => (1, "coverage_multisample_mode"),
                        SampleMode::PerSample => (2, "per_sample_mode"),
                    };
                    if !seen[index] {
                        seen[index] = true;
                        set_unknown(regs, &mut trial, AA, aa);
                        set_unknown(regs, &mut trial, EQAA, shader << 4);
                        set_unknown(regs, &mut trial, SPI_PS_INPUT_ADDR, address);
                        visit(&trial, Guard::Mode, class);
                    }
                }
            }
        }
    }

    // Single and Multi share all acceptance rules. PerSample adds the two
    // sample input guards and changes which interface fields are pinned.
    let f = folded();
    let count_prefix = count_prefix_proved(regs);
    for (per_sample, mode) in pixel_modes(regs).into_iter().enumerate() {
        let Some((raster, iter)) = mode else { continue };
        let per_sample = per_sample == 1;
        let mut prefix = PixelPrefix::new(regs, raster, iter);
        let interface = folded_clauses(&f.pixel, &f.pixel_choices, pixel_free_fields(per_sample));
        if !interface.into_iter().all(|clause| {
            prefix.guard(clause, Guard::Interface, "first_refused_interface_field", &mut visit)
        }) {
            continue;
        }
        if per_sample && (!prefix.guard(
            Clause { addr: SPI_BARYC_CNTL, mask: 3 << 16, accepted: vec![0, 2 << 16] }, Guard::SamplePosition, "per_sample_position", &mut visit,
        ) || !prefix.guard(
            Clause::fixed(SPI_PS_INPUT_ADDR, 1 << 14, 0), Guard::SampleCoverage, "per_sample_coverage", &mut visit,
        )) {
            continue;
        }
        if !prefix.layout(&mut visit) {
            continue;
        }

        // The two GFX10.3 counts share a 32-word array. With an unknown control,
        // 0 and 33 represent the two outcomes, then shorter vertex-only prefixes
        // vary the declared control slot.
        let count = context(regs, SPI_PS_IN_CONTROL).map(pixel_input_total);
        let control = prefix.trial.by_addr(SPI_PS_IN_CONTROL) & !(PS_VERTEX_INPUT_COUNT_MASK | PS_PRIMITIVE_INPUT_COUNT_MASK);
        match count {
            Some(value) => visit(&prefix.trial, Guard::Count, if value <= 32 {
                "held_num_interp_in_bounds"
            } else {
                "held_num_interp_out_of_bounds"
            }),
            None => {
                prefix.representative(SPI_PS_IN_CONTROL, control | 33, Guard::Count, "num_interp_out_of_bounds", &mut visit);
                prefix.representative(SPI_PS_IN_CONTROL, control, Guard::Count, "num_interp_in_bounds", &mut visit);
            }
        }
        if count.is_some_and(|value| value > 32) {
            continue;
        }
        set_unknown(regs, &mut prefix.trial, SPI_PS_IN_CONTROL, control);

        // Independent four-bit MRT nibbles: an accepted prefix is all zero
        // for a missing word. Any refused nibble in each slot represents
        // that slot's first refusal; a held word fixes the first reachable one.
        if let Some(col) = context(regs, SPI_SHADER_COL_FORMAT) {
            if let Some(slot) = (0..8).find(|&slot| pixel_export_bad(col, slot)) {
                visit(&prefix.trial, Guard::Export(slot), "held_export_format");
                continue;
            }
        } else {
            for slot in 0..8 {
                if let Some(word) = (0..16).map(|format| format << (slot * 4)).find(|&word| pixel_export_bad(word, slot)) {
                    prefix.representative(SPI_SHADER_COL_FORMAT, word, Guard::Export(slot), "first_refused_export_format", &mut visit);
                }
            }
            set_unknown(regs, &mut prefix.trial, SPI_SHADER_COL_FORMAT, 0);
        }

        let mut earlier_unproved = !count_prefix || count.is_none() || !regs.proven_addr(SPI_SHADER_COL_FORMAT);
        let control_addr = |slot| SPI_PS_INPUT_CNTL_0 + 4 * slot;
        let mut first_wrap = None;
        let mut controls_accept = true;
        for slot in 0..count.unwrap_or(32) {
            let addr = control_addr(slot);
            set_unknown(regs, &mut prefix.trial, SPI_PS_IN_CONTROL, control | (slot + 1));
            if let Some(word) = context(regs, addr) {
                let valid = pixel_control_valid(word, f.cntl_mask) && !pixel_input_offset_bad(word);
                if earlier_unproved {
                    visit(&prefix.trial, Guard::Control(slot), "declared_held_control");
                } else if !valid {
                    // The exact-prefix pass already seals this control. Keep
                    // the concrete refusal in the domain without relabelling it.
                    visit(&prefix.trial, Guard::HeldControl(slot), "declared_held_control");
                }
                if !valid {
                    controls_accept = false;
                    break;
                }
                if pixel_input_wrap(word) != 0 {
                    first_wrap.get_or_insert(slot);
                }
            } else {
                earlier_unproved = true;
                // The reserved mask is read before OFFSET/FLAT_SHADE.
                // Their complement is one valid control, with wrap clear.
                for (word, class) in [(RESERVED_CONTROL_PROBE, "reserved_control_bits"), (0x520, "unsupported_offset_flat_pair"), (0, "accepted_control")] {
                    prefix.representative(addr, word, Guard::Control(slot), class, &mut visit);
                }
                set_unknown(regs, &mut prefix.trial, addr, 0);
                first_wrap.get_or_insert(slot);
            }
        }
        if count.is_some() && !controls_accept {
            continue;
        }
        set_unknown(regs, &mut prefix.trial, SPI_PS_IN_CONTROL, control | count.unwrap_or(0));
        visit(&prefix.trial, Guard::Wrap, "no_added_wrap_in_declared_prefix");
        if let Some(slot) = first_wrap {
            // For a variable count the shortest accepted prefix reaching
            // this slot excludes every later control. A fixed count keeps
            // every declared control and varies only a missing slot.
            set_unknown(regs, &mut prefix.trial, SPI_PS_IN_CONTROL, control | count.unwrap_or(slot + 1));
            prefix.representative(control_addr(slot), 1 << 13, Guard::Wrap, "nonzero_wrap_in_declared_prefix", &mut visit);
        }
        set_unknown(regs, &mut prefix.trial, SPI_PS_IN_CONTROL, control | count.unwrap_or(0));
        let held_wrap = count.is_some_and(|count| (0..count).any(|slot| {
            context(regs, control_addr(slot)).is_some_and(|word| pixel_input_wrap(word) != 0)
        }));
        if held_wrap && !device.barycentric {
            continue;
        }

        // AMD DB_SHADER_CONTROL bits 16, 17 and 22:20 are the whole input
        // of the POPS predicate. No earlier gate reads those bits.
        if let Some(word) = context(regs, DB_SHADER_CONTROL) {
            if pixel_pops(word, device.pixel_interlock).is_err() {
                visit(&prefix.trial, Guard::Pops, "held_pops_form");
                continue;
            }
        } else {
            let mut seen = std::collections::BTreeSet::new();
            for bits in 0..32 {
                let word = ((bits & 3) << 16) | ((bits >> 2) << 20);
                if let Err(name) = pixel_pops(word, device.pixel_interlock)
                    && seen.insert(name)
                {
                    prefix.representative(DB_SHADER_CONTROL, word, Guard::Pops, "refused_pops_form", &mut visit);
                }
            }
            set_unknown(regs, &mut prefix.trial, DB_SHADER_CONTROL, 0);
        }
        visit(&prefix.trial, Guard::Accept, "accepted_pixel_registers");
    }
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

pub(super) fn outcome(pass: bool, fail: bool) -> Outcome {
    if pass || fail {
        Outcome::InterfaceDomain { success_possible: pass, failure_possible: fail }
    } else {
        Outcome::Unresolved("stage_register_domain_has_no_decisive_witness")
    }
}

pub(super) fn domain<C: Census>(
    stages: &NativeStages<C>,
    regs: &Regs,
    vertex: bool,
    instance: Option<u16>,
) -> (Outcome, Option<Regs>) {
    let (pass, fail) = if vertex {
        let f = folded();
        let mut clauses = folded_clauses(&f.vertex, &f.vertex_choices, &[]);
        clauses.push(Clause::fixed(
            VGT_SHADER_STAGES_EN,
            VGT_STAGES_LEGACY | VGT_STAGES_PRIMGEN_EN,
            VGT_STAGES_PRIMGEN_EN,
        ));
        let mut pass = None;
        let mut fail = false;
        examine(regs, &[], &clauses, false, &mut |r| stages.vertex_spec_impl(r, instance).is_ok(),
            &mut pass, &mut fail);
        (pass, fail)
    } else {
        let mut pass = None;
        let mut fail = false;
        pixel_partitions(regs, &stages.device, |trial, _, _| {
            if stages.pixel_spec_observed::<false, false>(trial, crate::gpu::offer_modes::current(), |_, _, _| {}, || false).is_ok() {
                if pass.is_none() { pass = Some(trial.clone()); }
            } else {
                fail = true;
            }
        });
        (pass, fail)
    };
    (outcome(pass.is_some(), fail), pass)
}
