//! Consumption of a vertex or pixel register specialization from the native decoder.

use super::{Census, NativeStages, Refuse, Regs, Spec, pixel_seal};
use crate::gpu::native_frame::compute::At;
use rdna::seal::{Evaluation, Input, Occurrence, Off, On, Provenance, RowKey, Run, WitnessBatch};

const ROW: RowKey<'static> = RowKey {
    family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_pre",
    check: "stage.spec", part: "0", prerequisite: "applicable native stage",
};

const VERTEX_ROW: RowKey<'static> = RowKey {
    check: "site.76344439782b.1", prerequisite: "reached reader or stage decision under the named prerequisites",
    ..ROW
};
const PIXEL_ROW: RowKey<'static> = RowKey {
    check: "site.60755f488d84.1", prerequisite: "reached reader or stage decision under the named prerequisites",
    ..ROW
};

pub(super) struct RegisterAdoption<'a> {
    pub batch: &'a mut WitnessBatch,
    pub run: Run,
    pub at: At,
}

impl RegisterAdoption<'_> {
    pub(super) fn adopt<C: Census>(
        &mut self, stages: &NativeStages<C>, regs: &Regs, vertex: bool, instance: Option<u16>,
    ) -> Result<Spec, Refuse> {
        self.adopt_row(stages, regs, vertex, instance, ROW)
    }

    fn adopt_row<C: Census>(
        &mut self, stages: &NativeStages<C>, regs: &Regs, vertex: bool, instance: Option<u16>,
        row: RowKey<'static>,
    ) -> Result<Spec, Refuse> {
        let class = if vertex { "vertex_registers" } else { "pixel_registers" };
        let at = self.at;
        let run = self.run;
        let mut evaluation = Evaluation::<On>::begin(self.batch, || Input {
            row, scenario: "varied_stage_registers", class,
            occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
            run,
            provenance: Provenance::Varied {
                domain: "joined register fields and reached stage guard order",
                representative: class,
                preserved: "other stage inputs and current device offer",
            },
            device_offer: u64::from(stages.device.barycentric) | u64::from(stages.device.pixel_interlock) << 1,
            specialization: class,
        });
        if vertex {
            stages.adopt_vertex_registers(regs, instance, &mut evaluation, super::vertex_legacy_stages, super::native_pixel_interface)
        } else {
            let mut state = ();
            let mut exports = Evaluation::<Off>::begin(&mut state, || unreachable!());
            stages.adopt_pixel_registers::<false, false, _, _>(
                regs, crate::gpu::offer_modes::current(), &mut exports, &mut evaluation,
                pixel_seal::NativePixel, super::native_pixel_interface, |_, info| super::native_mrt_class(info), super::pixel_pops,
                |_, _, _| {}, || super::close_seal::adopt_census::<false, C, _>(&mut Evaluation::off()),
            )
        }
    }
}

#[cfg(test)]
pub(crate) fn stage_register_seal_fixtures() -> WitnessBatch {
    use super::*;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let stages: NativeStages = NativeStages::with_device(false, DeviceFacts::default());
    let baseline = iface_baseline().proven_for_test();
    let mut batch = WitnessBatch::default();
    let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
    let set = |regs: &mut Regs, addr, val| {
        let (space, index) = Regs::resolve(addr).unwrap();
        regs.set(space, index, val);
    };
    let mut check = |regs: &Regs, vertex, branch: &str| {
        let native = if vertex { stages.vertex_spec(regs, None) } else { stages.pixel_spec(regs) };
        for row in [ROW, if vertex { VERTEX_ROW } else { PIXEL_ROW }] {
            let witnessed = RegisterAdoption { batch: &mut batch, run: Run::Fixture, at }.adopt_row(&stages, regs, vertex, None, row);
            assert_eq!(native.as_ref().err().map(|e| e.detail), witnessed.as_ref().err().map(|e| e.detail));
            assert_eq!(native.as_ref().ok(), witnessed.as_ref().ok());
            assert_eq!(batch.events().last().unwrap().0.branch(), format!("translation.stage.registers.{branch}"));
        }
    };

    check(&baseline, true, "vertex.accept");
    for mode in 0..512 {
        let mut regs = baseline.clone();
        let other = regs.by_addr(VGT_SHADER_STAGES_EN) & !(VGT_STAGES_LEGACY | VGT_STAGES_PRIMGEN_EN);
        set(&mut regs, VGT_SHADER_STAGES_EN, other | (mode & 255) | ((mode >> 8) * VGT_STAGES_PRIMGEN_EN));
        // (ES_EN 2, bit 4 alone, is the NGG stage: `VGT_STAGES_LEGACY` leaves it out.)
        check(&regs, true, if mode >= 256 && (mode & VGT_STAGES_LEGACY) == 0 { "vertex.accept" } else { "vertex.legacy" });
    }
    for vertex in [true, false] {
        let pins = if vertex { &folded().vertex } else { &folded().pixel };
        let pin = pins.iter().find(|p| p.mask != 0 && p.addr != VGT_SHADER_STAGES_EN).unwrap();
        let mut regs = baseline.clone();
        let original = regs.by_addr(pin.addr);
        set(&mut regs, pin.addr, original ^ (pin.mask & pin.mask.wrapping_neg()));
        check(&regs, vertex, if vertex { "vertex.interface" } else { "pixel.interface" });
    }
    check(&baseline, false, "pixel.accept");
    let mut sampled = baseline.clone();
    super::super::msaa::radv_words(&mut sampled, 1);
    let eqaa = sampled.by_addr(0x28804);
    set(&mut sampled, 0x28804, eqaa & !(7 << 4) | 1 << 4);
    let raster = sampled.by_addr(0x28A4C) | (1 << 16);
    set(&mut sampled, 0x28A4C, raster);
    let baryc = sampled.by_addr(SPI_BARYC_CNTL) & !(3 << 16);
    for position in 0..4 {
        let mut regs = sampled.clone();
        set(&mut regs, SPI_BARYC_CNTL, baryc | position << 16);
        check(&regs, false, if position == 0 || position == 2 { "pixel.accept" } else { "pixel.sample_position" });
    }
    set(&mut sampled, SPI_BARYC_CNTL, baryc | (2 << 16));
    let address = sampled.by_addr(SPI_PS_INPUT_ADDR) | (1 << 14);
    set(&mut sampled, SPI_PS_INPUT_ADDR, address);
    set(&mut sampled, SPI_PS_INPUT_ENA, address);
    check(&sampled, false, "pixel.sample_coverage");
    let mut invalid = sampled.clone();
    let free = pixel_free_fields(true);
    let pin = folded().pixel.iter().find(|p| pin_mask(p, free) != 0
        && p.addr != SPI_BARYC_CNTL && p.addr != SPI_PS_INPUT_ADDR).unwrap();
    let mask = pin_mask(pin, free);
    set(&mut invalid, pin.addr, sampled.by_addr(pin.addr) ^ (mask & mask.wrapping_neg()));
    check(&invalid, false, "pixel.interface");

    for (addr, value, branch) in [
        (SPI_PS_INPUT_ENA, 1, "input_layout"), (SPI_PS_IN_CONTROL, 33, "input_count"),
        (SPI_PS_IN_CONTROL, 1 << 9, "primitive_input"),
        (SPI_SHADER_COL_FORMAT, 10 << 28, "mrt"), (DB_SHADER_CONTROL, 1 << 16, "pops"),
    ] {
        let mut regs = baseline.clone();
        set(&mut regs, addr, value);
        check(&regs, false, &format!("pixel.{branch}"));
    }
    for (word, branch) in [(1 << 18 | 1 << 19, "input_bits"), (0x520, "input_offset"), (1 << 13, "input_wrap"), (0x21, "input_wrap"), (1 << 17, "input_wrap")] {
        let mut regs = baseline.clone();
        set(&mut regs, SPI_PS_IN_CONTROL, 1);
        set(&mut regs, SPI_PS_INPUT_CNTL_0, word);
        check(&regs, false, &format!("pixel.{branch}"));
    }

    // The interface result must stop or pass the actual pixel register stage.
    let mut single_invalid = baseline.clone();
    let pin = folded().pixel.iter().find(|pin| pin.mask != 0).unwrap();
    set(&mut single_invalid, pin.addr, baseline.by_addr(pin.addr) ^ (pin.mask & pin.mask.wrapping_neg()));
    for (class, regs, interface_pass) in [
        ("single", &baseline, true), ("single", &single_invalid, false),
        ("per_sample", &sampled, true), ("per_sample", &invalid, false),
    ] {
        let native = stages.pixel_spec_impl::<false>(regs, crate::gpu::offer_modes::current());
        let result = stages.adopt_pixel_registers::<false, false, _, _>(
            regs, crate::gpu::offer_modes::current(), &mut Evaluation::off(), &mut Evaluation::off(),
            pixel_seal::NativePixel, |regs, pins, choices, free| super::close_seal::trial(
                &mut batch, Run::Fixture, at, super::close_seal::PIXEL_INTERFACE, class,
                Provenance::Varied {
                    domain: "pixel interface pins and choices in each native sample mode",
                    representative: "one matched or rejected interface under the selected sample mode",
                    preserved: "remaining register fields and device offer",
                },
                |evaluation| super::outcome_seal::adopt_interface(evaluation, regs, pins, choices, free),
            ), |_, info| native_mrt_class(info), pixel_pops, |_, _, _| {}, || false,
        );
        assert_eq!(result, native);
        assert_eq!(batch.events().last().unwrap().0.outcome(), if interface_pass {
            rdna::seal::Outcome::Pass
        } else {
            rdna::seal::Outcome::Fail
        });
    }
    batch
}
