use super::*;
use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};

pub(crate) fn fixtures() -> (WitnessBatch, Vec<Input>) {
    let mut batch = WitnessBatch::default();
    let mut inputs = Vec::new();
    let mut input = |row: RowKey<'static>, class, kind| {
        let provenance = if kind == "P" {
            // The packet operands remain fixed while the host supplies a
            // concrete mapped interval for this fixture's placement premise.
            Provenance::Premise { missing: "guest mapping for the effective packet interval", preserved: row.prerequisite }
        } else {
            Provenance::Exact { facts: row.prerequisite }
        };
        let input = Input {
            row,
            scenario: "cp-operands",
            class,
            occurrence: Occurrence { command: inputs.len() as u64 + 1, version: 0, generation: 0 },
            run: Run::Fixture,
            provenance,
            device_offer: 0,
            specialization: "native command processor walk",
        };
        inputs.push(input.clone());
        input
    };
    let host = SparseHost::new();
    host.set_limits(u64::MAX, 0x2000);
    host.mark_stale(0x1100);
    let book = LabelBook::default();
    book.note(0x3000);

    // All encoded destination selectors and address-space bits. The nowhere
    // decision is reached only after the register/GDS route has been refused.
    for (class, want, bytes) in [
        ("zero", true, 0),
        ("nonzero", false, 1),
        ("nonzero", false, 0x03ff_ffff),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(DMA_EMPTY_ROW, class, "E"));
        assert_eq!(dma_empty_with(bytes, &mut evaluation), want);
        assert_eq!(dma_empty_with(bytes, &mut Evaluation::off()), want);
    }

    for (class, want, dst_sel, das) in [
        ("sel0_das0", false, 0, false),
        ("sel0_das1", true, 0, true),
        ("sel1_das0", true, 1, false),
        ("sel1_das1", true, 1, true),
        ("sel2_das0", false, 2, false),
        ("sel2_das1", true, 2, true),
        ("sel3_das0", false, 3, false),
        ("sel3_das1", true, 3, true),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(DMA_DESTINATION_SPACE_ROW, class, "E"));
        assert_eq!(dma_destination_space_with(dst_sel, das, &mut evaluation), want);
        assert_eq!(dma_destination_space_with(dst_sel, das, &mut Evaluation::off()), want);
    }

    for (class, want, dst_sel) in [
        ("sel0", false, 0),
        ("sel2", true, 2),
        ("sel3", false, 3),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(DMA_NOWHERE_ROW, class, "E"));
        assert_eq!(dma_nowhere_with(dst_sel, &mut evaluation), want);
        assert_eq!(dma_nowhere_with(dst_sel, &mut Evaluation::off()), want);
    }

    for (class, want, base, len) in [
        ("inside", true, 0x1000, 4),
        ("ends_at_mapping", true, 0x1ffc, 4),
        ("crosses_mapping", false, 0x1ffc, 5),
        ("outside", false, 0x2000, 4),
        ("wraps", false, u64::MAX, 4),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(DMA_DESTINATION_MAPPED_ROW, class, "P"));
        assert_eq!(dma_destination_mapped_with(&host, base, len, &mut evaluation), want);
        assert_eq!(dma_destination_mapped_with(&host, base, len, &mut Evaluation::off()), want);
    }

    for (class, want, base, len) in [
        ("inside", true, 0x1000, 4),
        ("ends_at_mapping", true, 0x1ffc, 4),
        ("crosses_mapping", false, 0x1ffc, 5),
        ("outside", false, 0x2000, 4),
        ("wraps", false, u64::MAX, 4),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(DMA_SOURCE_MAPPED_ROW, class, "P"));
        assert_eq!(dma_source_mapped_with(&host, base, len, &mut evaluation), want);
        assert_eq!(dma_source_mapped_with(&host, base, len, &mut Evaluation::off()), want);
    }

    for (class, want, at, bytes) in [
        ("current_dword", false, 0x1000, 4),
        ("current_qword", false, 0x1000, 8),
        ("stale_dword", true, 0x1100, 4),
        ("stale_low_qword", true, 0x1100, 8),
        ("stale_high_qword", true, 0x10fc, 8),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(WAIT_WORD_STALE_ROW, class, "E"));
        assert_eq!(wait_word_stale_with(&host, at, bytes, &mut evaluation), want);
        assert_eq!(wait_word_stale_with(&host, at, bytes, &mut Evaluation::off()), want);
    }

    for (class, want, func, value, reference) in [
        ("function_0_less", true, 0, 0, 1),
        ("function_0_equal", true, 0, 1, 1),
        ("function_0_greater", true, 0, 2, 1),
        ("function_1_less", true, 1, 0, 1),
        ("function_1_equal", false, 1, 1, 1),
        ("function_1_greater", false, 1, 2, 1),
        ("function_2_less", true, 2, 0, 1),
        ("function_2_equal", true, 2, 1, 1),
        ("function_2_greater", false, 2, 2, 1),
        ("function_3_less", false, 3, 0, 1),
        ("function_3_equal", true, 3, 1, 1),
        ("function_3_greater", false, 3, 2, 1),
        ("function_4_less", true, 4, 0, 1),
        ("function_4_equal", false, 4, 1, 1),
        ("function_4_greater", true, 4, 2, 1),
        ("function_5_less", false, 5, 0, 1),
        ("function_5_equal", true, 5, 1, 1),
        ("function_5_greater", true, 5, 2, 1),
        ("function_6_less", false, 6, 0, 1),
        ("function_6_equal", false, 6, 1, 1),
        ("function_6_greater", true, 6, 2, 1),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(WAIT_WORD_MET_ROW, class, "E"));
        assert_eq!(wait_word_met_with(func, value, reference, &mut evaluation), want);
        assert_eq!(wait_word_met_with(func, value, reference, &mut Evaluation::off()), want);
    }

    for (class, want, at) in [
        ("label_word", true, 0x3000),
        ("same_aligned_word", true, 0x3004),
        ("no_label", false, 0x3008),
        ("before_label", false, 0x2ffc),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(WAIT_LABEL_KNOWN_ROW, class, "E"));
        assert_eq!(wait_label_known_with(&book, at, &mut evaluation), want);
        assert_eq!(wait_label_known_with(&book, at, &mut Evaluation::off()), want);
    }

    // Model the two outcomes of the host's command-entry read gate. A
    // refused read never evaluates the load, including in the Off path.
    for (wide, class) in [(false, "available_dword"), (true, "available_qword")] {
        host.put(0x1000, &[0x0123_4567, 0x89ab_cdef]);
        let value = if wide { 0x89ab_cdef_0123_4567 } else { 0x0123_4567 };
        let load = || if wide { host.rd64(0x1000) } else { u64::from(host.rd32(0x1000)) };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(WAIT_WORD_READ_ROW, class, "E"));
        assert_eq!(wait_word_read_with(|| host.check_read(0x1000, if wide { 8 } else { 4 }, name::WAIT_WORD_SHADER_WRITTEN), load, &mut evaluation), Some(value));
    }
    let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(WAIT_WORD_READ_ROW, "read_refused", "E"));
    assert_eq!(wait_word_read_with(|| false, || panic!("refused poll loaded data"), &mut evaluation), None);
    drop(evaluation);
    assert_eq!(wait_word_read_with(|| false, || panic!("refused poll loaded data"), &mut Evaluation::off()), None);

    for (stopped, class) in [(false, "running"), (true, "shutdown")] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(WAIT_WORD_STOP_ROW, class, "E"));
        assert_eq!(wait_word_stop_with(|| stopped, &mut evaluation), stopped);
        assert_eq!(wait_word_stop_with(|| stopped, &mut Evaluation::off()), stopped);
    }

    (batch, inputs)
}

#[test]
fn fixcompa_reader_adopts_cp_decisions_only_with_capture() {
    use crate::gpu::native_frame::issue::allwhy::CollectWithWhatIf;
    use crate::gpu::native_frame::reader::{CommandCtx, CommandHook};

    struct Hook;
    impl CommandHook for Hook {
        fn command(&mut self, _: &CommandCtx) {}
    }

    const STREAM: u64 = 0x2000;
    const TARGET: u64 = 0x4000;
    fn commands() -> Vec<u32> {
        let mut words = Vec::new();
        for (count, payload) in [(0, 10), (4, 20)] {
            words.extend_from_slice(&[
                (3 << 30) | (5 << 16) | (op::DMA_DATA << 8),
                2 << 29, payload, 0, TARGET as u32, 0, count,
            ]);
        }
        words
    }
    let command = commands();
    let host = Arc::new(SparseHost::new());
    host.put(STREAM, &command);
    let book = Arc::new(LabelBook::default());
    let capture = fixcompa_capture::Capture::start(&book, 17);
    {
        let mut reader = Reader::<CollectWithWhatIf>::with_diagnostics("seal-fixture", 3, true, host.clone(), book.clone());
        reader.hook = Some(Box::new(Hook));
        reader.run(STREAM, command.len() as u32);
        assert_eq!(host.get(TARGET), 20);
    }
    let batches = capture.finish();
    assert_eq!(batches.len(), 1);
    let events: Vec<_> = batches[0].events().collect();
    assert_eq!(events.iter().filter(|(_, _, input)| input.row == DMA_EMPTY_ROW).count(), 2);
    for (branch, observed) in [
        ("wifcomp.cp.dma.form.empty.true", "cp.dma.form.empty"),
        ("wifcomp.cp.dma.form.empty.false", "cp.dma.form.empty"),
        ("wifcomp.cp.dma.destination_mapped.true", "cp.dma.destination_mapped"),
        ("wifcomp.dma.range.insert.disjoint", "cp.dma.range.insert"),
    ] {
        assert!(events.iter().any(|(witness, _, input)| {
            witness.branch() == branch && input.row.check == observed
                && input.run == (Run::Replay { capture: 17 })
        }), "{observed}: {branch}");
    }

    let host = Arc::new(SparseHost::new());
    host.put(STREAM, &command);
    let book = Arc::new(LabelBook::default());
    let capture = fixcompa_capture::Capture::start(&book, 18);
    Reader::new("strict-fixture", 3, true, host.clone(), book).run(STREAM, command.len() as u32);
    assert_eq!(host.get(TARGET), 20);
    assert!(capture.finish().is_empty());
}
