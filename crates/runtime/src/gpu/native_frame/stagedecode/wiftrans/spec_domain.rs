//! Acceptance of a register-derived graphics spec with missing register words.
//! All presented variants are private. A representative can prove a guard
//! disposition, but its spec never becomes a command or a translation input.

use super::*;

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

#[cfg(test)]
#[test]
fn every_mrt_export_encoding_reaches_the_native_slot_gate() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let decoder: NativeStages = NativeStages::with_device(false, DeviceFacts::default());
    let baseline = iface_baseline().proven_for_test();
    let modes = &crate::gpu::offer_modes::Modes::NONE;
    let col_reg = (SPI_SHADER_COL_FORMAT - 0x28000) / 4;
    for slot in 0..8 {
        for format in 0..16 {
            let mut regs = baseline.clone();
            let word = format << (4 * slot);
            regs.set(Space::Ctx, col_reg, word);
            let mut branches = Vec::new();
            let native = decoder.pixel_spec_observed::<false, true>(&regs, modes, |part, visit, value| {
                if let Some(marker) = visit.decisive_branch().filter(|marker| marker.0 == "pixel_export_format") {
                    branches.push((u32::from(part), marker, value));
                }
            });
            match native {
                Ok(spec) => assert_eq!(spec.mrt[slot as usize].export_format, format as u8),
                Err(error) => assert_eq!(error.detail, "spi_col_format"),
            }
            let expected = if format < 10 {
                (0, ("pixel_export_format", "format_accepted", true), Some(u64::from(word)))
            } else {
                (slot, ("pixel_export_format", "format_refused", false), Some(u64::from(word)))
            };
            assert_eq!(branches, [expected]);
            assert_eq!(evaluate(&decoder, &regs, false, None).outcome, Outcome::StageSpecDomain {
                passes: format < 10,
                fails: format >= 10,
            });
            regs.unprove_addr(SPI_SHADER_COL_FORMAT);
            let domain = evaluate(&decoder, &regs, false, None);
            assert_eq!(domain.outcome, Outcome::StageSpecDomain { passes: true, fails: true });
            assert_eq!(domain.witness.unwrap().1.mrt[slot as usize].export_format, 0);
        }
    }
}
