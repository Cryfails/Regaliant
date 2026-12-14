use super::*;
use crate::gpu::native_frame::stagedecode::*;

pub(crate) fn stage_pixel_plan_fixtures() -> WitnessBatch {
    let modes = &crate::gpu::offer_modes::Modes::NONE;
    let base = iface_baseline().proven_for_test();
    let at = At { queue: 0, submit: 1, seq: 0, packet: 0 };
    let mut batch = WitnessBatch::default();
    let set = |regs: &mut Regs, addr, word| assert!(regs.write_by_addr(addr, word));
    let mut check = |regs: &Regs, barycentric, expected_mode, count, control, wrap, refusal, wrap_needed: bool| {
        let stages = NativeStages::with_device(false, DeviceFacts { barycentric, ..DeviceFacts::default() });
        let native = stages.pixel_spec_with(regs, modes);
        assert_eq!(native.as_ref().err().map(|error| error.detail), refusal);
        if let Ok(spec) = &native {
            assert_eq!(spec.sample_mode, expected_mode);
        }
        {
            let before = batch.events().count();
            let got = stages.adopt_pixel_registers::<false, false, _, _>(
                regs, modes, &mut Evaluation::off(), &mut Evaluation::off(),
                RecordPixel {
                    batch: |record: &mut dyn FnMut(&mut WitnessBatch)| record(&mut batch),
                    run: Some(Run::Fixture), at, inputs: Inputs::Exact, barycentric, next_control: 0,
                },
                native_pixel_interface, |_, info| native_mrt_class(info), pixel_pops, |_, _, _| {}, || false,
            );
            assert_eq!(got, native);
            let mode = match expected_mode {
                SampleMode::Single => "translation.pixel.mode.single",
                SampleMode::Multi => "translation.pixel.mode.multi",
                SampleMode::PerSample => "translation.pixel.mode.per_sample",
            };
            assert_exact_branches(&batch, before, MODE, |_| Some(mode));
            assert_exact_branches(&batch, before, COUNT, |_| count);
            assert_exact_branches(&batch, before, CONTROLS, |row| {
                if row.check == "site.5e6155cb608f.1" && barycentric { None } else { control }
            });
            assert_exact_branches(&batch, before, WRAP, |row| {
                if row.check == "site.ce30bf9c8bab.1" && !wrap_needed { None } else { wrap }
            });
        }
    };

    let count_pass = Some("translation.field.input_count.pass");
    let count_fail = Some("translation.field.input_count.fail");
    let control_pass = Some("translation.pixel.control.accept");
    let wrap_pass = Some("translation.field.input_wrap.pass");
    for aa in 0..8 {
        for iter in 0..8 {
            for coverage in [0, 1 << 14] {
                let mut regs = base.clone();
                let per_sample = (1..=4).contains(&aa) && iter != 0;
                if (1..=4).contains(&aa) {
                    msaa::radv_words(&mut regs, aa);
                }
                let eqaa = regs.by_addr(0x28804) & !(7 << 4);
                let aa_config = regs.by_addr(0x28be0) & !7;
                set(&mut regs, 0x28be0, aa_config | aa);
                set(&mut regs, 0x28804, eqaa | (iter << 4));
                let address = regs.by_addr(SPI_PS_INPUT_ADDR) | coverage;
                let enable = regs.by_addr(SPI_PS_INPUT_ENA) | coverage;
                set(&mut regs, SPI_PS_INPUT_ADDR, address);
                set(&mut regs, SPI_PS_INPUT_ENA, enable);
                if per_sample {
                    let raster = regs.by_addr(0x28A4C) | (1 << 16);
                    let baryc = regs.by_addr(SPI_BARYC_CNTL) & !(3 << 16);
                    set(&mut regs, 0x28A4C, raster);
                    set(&mut regs, SPI_BARYC_CNTL, baryc | 2 << 16);
                }
                let mode = if per_sample { SampleMode::PerSample }
                    else if (1..=4).contains(&aa) && coverage != 0 { SampleMode::Multi }
                    else { SampleMode::Single };
                let refusal = (per_sample && coverage != 0).then_some("ps_per_sample_coverage");
                check(&regs, false, mode, refusal.is_none().then_some(count_pass).flatten(), None,
                    refusal.is_none().then_some(wrap_pass).flatten(), refusal, false);
            }
        }
    }

    for count in 0..64 {
        let mut regs = base.clone();
        set(&mut regs, SPI_PS_IN_CONTROL, count);
        check(&regs, false, SampleMode::Single, if count <= 32 { count_pass } else { count_fail },
            if (1..=32).contains(&count) { control_pass } else { None },
            if count <= 32 { wrap_pass } else { None }, (count > 32).then_some("ps_in_control_count"), false);
    }

    let mut regs = base.clone();
    set(&mut regs, SPI_PS_IN_CONTROL, 1);
    // DUP alone is inert on a 32-bit input (covspips5); with the 16-bit form it is a reserved bit.
    for reserved in [RESERVED_CONTROL_PROBE] {
        set(&mut regs, SPI_PS_INPUT_CNTL_0, reserved | 63);
        check(&regs, false, SampleMode::Single, count_pass, Some("translation.pixel.control.bits"),
            None, Some("ps_input_control_bits"), false);
    }
    for barycentric in [false, true] {
        for offset in 0..64 {
            for flat in 0..2 {
                for wrap in 0..16 {
                    for default in if offset == 32 { 0..4 } else { 0..1 } {
                        let word = offset | (flat << 10) | (wrap << 13) | (default << 8);
                        set(&mut regs, SPI_PS_INPUT_CNTL_0, word);
                        // OFFSET and FLAT_SHADE name a form: a parameter, a constant, or the passthrough read of a parameter (OFFSET bit 5);
                        // OFFSET 0x20 with FLAT_SHADE and a DEFAULT_VAL of 1 to 3 is the DEFAULT_VAL constant (every word has a form now).
                        let passthrough = offset > 32 || offset == 32 && flat == 1 && default == 0;
                        let valid = true;
                        let wrapped = valid && offset < 32 && flat == 0 && wrap != 0;
                        let needs_vertices = wrapped || passthrough;
                        let error = if !valid { Some("ps_input_offset") }
                            else if needs_vertices && !barycentric {
                                Some(if wrapped { translate::CYL_WRAP_UNOFFERED } else { translate::PASSTHROUGH_UNOFFERED })
                            }
                            else { None };
                        check(&regs, barycentric, SampleMode::Single, count_pass,
                            if valid { control_pass } else { Some("translation.pixel.control.offset") },
                            valid.then_some(if needs_vertices && !barycentric { "translation.field.input_wrap.fail" }
                                else { "translation.field.input_wrap.pass" }), error, needs_vertices && valid);
                    }
                }
            }
        }
    }
    for slot in 0..32 {
        let mut regs = base.clone();
        set(&mut regs, SPI_PS_INPUT_CNTL_0 + 4 * slot, 0x520);
        set(&mut regs, SPI_PS_IN_CONTROL, slot);
        check(&regs, false, SampleMode::Single, count_pass, (slot != 0).then_some(control_pass).flatten(), wrap_pass, None, false);
        // 0x520 is OFFSET 0x20 with FLAT_SHADE and DEFAULT_VAL 1: the flat constant of that DEFAULT_VAL, so the word is read and accepted.
        set(&mut regs, SPI_PS_IN_CONTROL, slot + 1);
        check(&regs, false, SampleMode::Single, count_pass, control_pass, wrap_pass, None, false);
    }
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let stages: NativeStages = NativeStages::with_device(false, DeviceFacts::default());
    for missing in [
        &[0x28be0, 0x28804, SPI_PS_INPUT_ADDR][..],
        &[SPI_PS_IN_CONTROL],
        &[SPI_PS_INPUT_CNTL_0],
    ] {
        let mut partial = base.clone();
        set(&mut partial, SPI_PS_IN_CONTROL, 1);
        for &address in missing {
            partial.unprove_addr(address);
        }
        wiftrans::seal_pixel_partitions(&stages, &partial, at, Run::Fixture, &mut batch);
    }
    for count in [0, 32, 33, 63] {
        let mut partial = base.clone();
        set(&mut partial, SPI_PS_IN_CONTROL, count);
        partial.unprove_addr(SPI_PS_INPUT_ENA);
        let before = batch.events().count();
        wiftrans::seal_pixel_partitions(&stages, &partial, at, Run::Fixture, &mut batch);
        for &(row, _) in COUNT {
            let mut reached = batch.events().skip(before)
                .filter(|(_, _, input)| input.row == row).map(|(event, _, _)| event.branch());
            let branch = if count <= 32 { count_pass } else { count_fail };
            assert_eq!(reached.next(), branch, "{} NUM_INTERP={count}", row.check);
            assert!(reached.all(|actual| Some(actual) == branch));
        }
    }
    batch
}

fn assert_exact_branches(
    batch: &WitnessBatch, before: usize, rows: &[(RowKey<'static>, bool)],
    branch: impl Fn(RowKey<'static>) -> Option<&'static str>,
) {
    for &(row, _) in rows.iter().filter(|(_, row_varied)| !*row_varied) {
        let mut branches = batch.events().skip(before).filter(|(_, _, input)| input.row == row).map(|(event, _, _)| event.branch());
        if let Some(branch) = branch(row) {
            assert!(branches.any(|actual| actual == branch), "{}: {branch}", row.check);
        } else {
            assert!(branches.next().is_none(), "{}: native guard was not reached", row.check);
        }
    }
}
