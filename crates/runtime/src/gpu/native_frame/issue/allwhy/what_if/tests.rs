use super::*;
use crate::gpu::native_frame::{SparseHost, reader::{CommandHook, Reader}, regs::Regs};
use crate::hle::libs::agc_cmd::op;
use std::sync::{Arc, Mutex};

#[test]
fn fixm2c_synthetic_replay_reports_native_seals_and_every_reason() {
    use super::super::{Collect, CollectWithWhatIf, ReplayDiagnostics};
    use crate::gpu::native_frame::compute::{DispatchPacket, INITIATOR_COMPUTE_SHADER_EN};
    use crate::gpu::native_frame::reader::CommandCtx;
    use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
    use crate::gpu::offer_modes::Modes;
    use rdna::seal::{Run, WitnessBatch};
    use rdna::translate::Stage;

    struct Hook<D: ReplayDiagnostics>(Arc<Mutex<D::Frame>>);
    impl<D: ReplayDiagnostics> CommandHook for Hook<D>
    where D::Frame: Send {
        fn command(&mut self, _: &CommandCtx<'_>) {}

        fn with_what_if_packet_decisions(&mut self, visit: &mut dyn FnMut(&mut WitnessBatch, Run)) {
            let mut frame = self.0.lock().unwrap();
            let scope = D::what_if(&mut frame);
            visit(&mut scope.sealed, scope.sealed_run.unwrap());
        }

        fn what_if_packet(&mut self, at: At, opcode: u32, header: u32, words: u64, predicated: bool) {
            let mut frame = self.0.lock().unwrap();
            D::what_if(&mut frame).packet(at, opcode, header, words, predicated);
        }

        fn replay_dispatch_packet(&mut self, at: At, opcode: u32, _: &Regs, _: &Result<DispatchPacket, &'static str>) {
            let mut frame = self.0.lock().unwrap();
            let canonical = D::collecting(&mut frame);
            canonical.start(at, opcode).failure("fixture_second");
            canonical.finish(at, opcode, Verdict::Skip("fixture_first"), Some("fixture_first".into()), false, false);
            if D::WhatIf::ENABLED {
                let scope = D::what_if(&mut frame);
                scope.named(at, Rule::ArgumentWriter, 0, Outcome::Exact(false), None, Some("writer_refused"));
                scope.named(at, Rule::IndirectGroups, 1, Outcome::Exact(false), None, Some("group_limit"));
                scope.replay_finding(at, None, "fenced_shader_lookup", "lookup_marker_missing", "fixture lookup");
                let modes = Modes::NONE;
                let spec = common_spec_of(&DeviceFacts::default(), Stage::Compute);
                let words = [0xbf8d_0001, 0xbf81_0000]; // S_SETHALT and S_ENDPGM
                let code = rdna::decode_native_program(&words).unwrap();
                let plan = rdna::analysis::analyze_native(&code, 0, 0, &Default::default());
                let source = scope.translation_seal.lowering_operands(at.cmd(), 2, modes.digest_bits(),
                    "synthetic compute specialization", 0x54, &spec);
                let mut batch = WitnessBatch::default();
                let _ = modes.translate_sealed::<true>(&code, &plan, &spec, &mut batch, source, |_| {});
                assert!(batch.events().next().is_some());
                scope.translation_seal.adopt(batch);
            }
        }
    }

    fn run<D: ReplayDiagnostics + 'static>() -> String
    where D::Frame: Send + 'static {
        let host = Arc::new(SparseHost::new());
        let base = 0x20_0000;
        host.put(base, &[
            (3 << 30) | (2 << 16) | (op::DISPATCH_INDIRECT << 8), 0x1000, 0, INITIATOR_COMPUTE_SHADER_EN,
            2 << 30, // Type-2 padding
        ]);
        let mut totals = D::Totals::default();
        let frame = Arc::new(Mutex::new(D::start(&totals, 7)));
        let mut reader = Reader::<D>::with_diagnostics("synthetic-seal-replay", 1, true, host, Default::default());
        reader.enable_compute(Arc::new(crate::gpu::native_frame::compute::AgcRegistry));
        reader.hook = Some(Box::new(Hook::<D>(frame.clone())));
        reader.run(base, 5);
        drop(reader);
        let frame = Arc::into_inner(frame).unwrap().into_inner().unwrap();
        D::finish(frame, &mut totals).unwrap()
    }

    let strict = run::<Collect>();
    let all = run::<CollectWithWhatIf>();
    let (canonical, diagnostic) = all.split_once("# WHATIF").unwrap();
    assert_eq!(canonical, strict);
    let command = canonical.lines().find(|line| line.contains("fixture_first")).unwrap();
    assert!(command.contains("first=Some(\"fixture_first\")"));
    assert!(command.contains("strict:\"fixture_first\"") && command.contains("strict:\"fixture_second\""));
    assert!(diagnostic.contains("finding=failing_now reason=\"writer_refused\""));
    assert!(diagnostic.contains("finding=failing_now reason=\"group_limit\""));
    assert!(diagnostic.contains("# SEALED REPLAY frame=7"));
    assert!(diagnostic.lines().any(|line| line.starts_with("seal_event=prescribed provider=native_command")
        && line.contains("native PM4 packet reader")), "{diagnostic}");
    assert!(diagnostic.lines().any(|line| line.starts_with("seal_event=observed provider=native_shader_translation")
        && line.contains("stage=Compute program=0000000000000054 translation_specialization=")), "{diagnostic}");
    assert!(diagnostic.contains("lookup_marker_missing=1"));
    for family in crate::seal_audit::catalogues::FAMILIES {
        assert!(diagnostic.lines().any(|line| line.starts_with(&format!("{family} | "))));
    }
    assert!(!strict.contains("seal_event="));
    assert_eq!(std::mem::size_of::<<Off as Policy>::Frame>(), 0);
    assert_eq!(std::mem::size_of::<Evaluation<'_, Off>>(), 0);
}

#[test]
fn a_skipped_writer_hides_independent_and_value_dependent_indirect_checks() {
    use crate::gpu::native_frame::compute::{DispatchPacket, INITIATOR_COMPUTE_SHADER_EN};
    use crate::gpu::native_frame::issue::seam::Unrun;

    struct Capture(Arc<Mutex<Scope>>);
    impl CommandHook for Capture {
        fn command(&mut self, _: &crate::gpu::native_frame::reader::CommandCtx<'_>) {}
        fn what_if_packet(&mut self, at: At, opcode: u32, header: u32, words: u64, predicated: bool) {
            self.0.lock().unwrap().packet(at, opcode, header, words, predicated);
        }
        fn replay_dispatch_packet(&mut self, at: At, _: u32, _: &Regs, packet: &Result<DispatchPacket, &'static str>) {
            let range = packet.as_ref().unwrap().indirect.unwrap();
            let writer = At { queue: 2, submit: 1, seq: at.seq, packet: 0x2000 };
            let mut unrun = Unrun { cmd: writer.cmd(), ..Unrun::default() };
            unrun.note(GuestRange { len: 8, ..range });
            let mut scope = self.0.lock().unwrap();
            scope.indirect(at, range, &unrun, Indirect {
                values: [None, None, Some(9)],
                partial: [(0, 0); 3],
                local: [Some(1); 3],
                max_groups: [8; 3],
                start: [Some(0); 3],
                threads: false,
                epoch: 19,
            });
        }
    }

    let host = Arc::new(SparseHost::new());
    let base = 0x20_0000;
    // MEC DISPATCH_INDIRECT: two address words, then the initiator.
    host.put(base, &[(3 << 30) | (2 << 16) | (op::DISPATCH_INDIRECT << 8), 0x1000, 0, INITIATOR_COMPUTE_SHADER_EN]);
    let facts = Arc::new(Mutex::new(Scope::default()));
    let mut reader = Reader::<super::super::CollectWithWhatIf>::with_diagnostics("what-if-packet", 1, true, host, Default::default());
    // Enabling the book causes the reader to decode the real packet before shader identification.
    reader.enable_compute(Arc::new(crate::gpu::native_frame::compute::AgcRegistry));
    reader.hook = Some(Box::new(Capture(facts.clone())));
    reader.run(base, 4);
    let mut facts = facts.lock().unwrap();
    let at = *facts.packets.keys().next().unwrap();
    assert_eq!(facts.packets[&at].opcode, op::DISPATCH_INDIRECT);
    let checks = &facts.checks[&at];
    assert_eq!(checks.iter().filter(|c| c.rule == Rule::IndirectGroups && matches!(c.outcome, Outcome::Interval { pass_through: 8 })).count(), 2);
    assert!(checks.iter().any(|c| c.rule == Rule::IndirectGroups && c.part == 2 && c.outcome == Outcome::Exact(false)));
    assert!(checks.iter().any(|c| c.rule == Rule::ArgumentWriter && c.outcome == Outcome::Exact(false)));
    let writer = At { queue: 2, submit: 1, seq: at.seq, packet: 0x2000 };
    let mut canonical = super::super::Frame::new(0);
    canonical.finish(at, op::DISPATCH_INDIRECT, crate::gpu::native_frame::compute::Verdict::Skip("fixture_first"), Some("fixture_first".to_owned()), false, false);
    let baseline = canonical.report(&mut super::super::Totals::default());
    assert!(baseline.contains("fixture_first"));
    assert!(!baseline.contains("dispatch.indirect.groups"));
    facts.fenced = true;
    let mut output = String::new();
    std::mem::take(&mut *facts).report(0, &mut output, &mut Summary::default());
    assert!(output.contains("domain=u32 pass=0..=8 fail=9..=4294967295"), "{output}");
    assert!(output.contains(&format!("writer={}", writer.cmd())), "{output}");
}

#[test]
fn indirect_intervals_match_the_actual_count_conversion_at_limits() {
    for threads in [false, true] {
        for local in [0, 1, 2, 17, 65_535, u32::MAX] {
            for limit in [0, 1, 2, 65_535, u32::MAX] {
                let Outcome::Interval { pass_through } = indirect_group_outcome(None, (0, 0), threads, Some(local), limit) else {
                    panic!("expected one exact interval");
                };
                for word in [0, 1, 0xAAAA_AAAA, 0x5555_5555, pass_through.saturating_sub(1), pass_through, pass_through.saturating_add(1), u32::MAX] {
                    let groups = if threads { u64::from(word).div_ceil(u64::from(local.max(1))) } else { u64::from(word) };
                    let expected = groups <= u64::from(limit);
                    assert_eq!(word <= pass_through, expected);
                    assert_eq!(indirect_group_outcome(Some(word), (0, 0), threads, Some(local), limit), Outcome::Exact(expected));
                }
            }
        }
    }
    assert_eq!(indirect_group_outcome(None, (0, 0), true, None, 4096), Outcome::WifComp(
        wifcomp::Domain::IndirectCountAndLocal { known_mask: 0, known_value: 0, limit: 4096 },
    ));
    assert_eq!(indirect_group_outcome(Some(4096), (0, 0), false, None, 4096), Outcome::Exact(true));
}

#[test]
fn component_select_exhausts_one_missing_field_and_keeps_its_siblings() {
    let mut shadow = Scope::default();
    let at = At { queue: 1, submit: 2, seq: 3, packet: 0x1000 };
    for value in 0..8 {
        crate::gpu::native_frame::images::what_if_components(&mut shadow, at, [Some(4), Some(value), None, Some(7)]);
    }
    for (value, checks) in shadow.checks[&at].chunks_exact(4).enumerate() {
        assert_eq!(checks[0].outcome, Outcome::Exact(true));
        assert_eq!(checks[1].outcome, Outcome::Exact(!matches!(value, 2 | 3)));
        assert_eq!(checks[2].outcome, Outcome::Finite { encodings: 8, pass_bits: 0xf3 });
        assert_eq!(checks[3].outcome, Outcome::Exact(true));
    }
}

#[test]
fn legacy_frame_output_is_identical_with_the_shadow_policy_enabled() {
    use super::super::{Collect, CollectWithWhatIf, ReplayDiagnostics};
    fn run<D: ReplayDiagnostics>() -> String {
        let mut totals = D::Totals::default();
        let mut frame = D::start(&totals, 9);
        let at = At { queue: 1, submit: 2, seq: 3, packet: 0x1000 };
        let observed = D::collecting(&mut frame);
        observed.start(at, op::DISPATCH_INDIRECT).unevaluated("known_fixture_blocker");
        observed.finish(at, op::DISPATCH_INDIRECT, Verdict::Skip("fixture_first"), Some("fixture_first".into()), false, false);
        if <D::WhatIf as Policy>::ENABLED {
            D::what_if(&mut frame).packet(at, op::DISPATCH_INDIRECT, 0, 3, false);
            D::what_if(&mut frame).check(at, Rule::ArgumentWriter, 0, Outcome::Exact(false), None);
        }
        D::finish(frame, &mut totals).unwrap()
    }
    let baseline = run::<Collect>();
    let enabled = run::<CollectWithWhatIf>();
    let (legacy, what_if) = enabled.split_once("# WHATIF").unwrap();
    assert_eq!(baseline, legacy);
    assert!(what_if.contains("known_fixture_blocker"));
    assert!(what_if.contains("fence=unobserved"));
    assert!(!baseline.contains("dispatch.indirect.writer"));
    assert_eq!(std::mem::size_of::<<Off as Policy>::Frame>(), 0);
    assert_eq!(std::mem::size_of::<<Off as Policy>::Totals>(), 0);
}

#[test]
fn a_partial_word_only_varies_bytes_the_consumer_does_not_prove() {
    let at = At { queue: 0, submit: 1, seq: 1, packet: 0x40 };
    let range = GuestRange { base: 0x2000, len: 12 };
    let mut shadow = Scope::default();
    shadow.indirect(at, range, &Unrun::default(), Indirect {
        values: [None; 3],
        partial: [(0xffff_ff00, 0x100), (0xffff_ff00, 0), (0xffff_ff00, 0x200)],
        local: [Some(1); 3],
        max_groups: [127, 255, 600],
        start: [Some(0); 3],
        threads: false,
        epoch: 5,
    });
    let mut out = String::new();
    shadow.report(0, &mut out, &mut Summary::default());
    assert!(out.contains("outcome=FAILS-FOR-ALL domain=u32&(mask=0xffffff00,value=0x100)"), "{out}");
    assert!(out.contains("outcome=PASSES-FOR-ALL domain=u32&(mask=0xffffff00,value=0x0)"), "{out}");
    assert!(out.contains("outcome=DEPENDS domain=u32&(mask=0xffffff00,value=0x200)"), "{out}");
}

#[test]
fn device_snapshot_holds_pre_overwrite_words_on_the_existing_fence() {
    let _device = crate::mem::test_state::DEVICE.lock();
    use crate::gpu::native_frame::issue::{arena::Written, barrier::VkRecorder};
    use ash::vk;
    let _lock = crate::gpu::native_frame::bindless::one_stream();
    if crate::gpu::vk::init().is_err() {
        return;
    }
    let transfer = match transfer::Buffer::new() {
        Ok(buffer) => buffer,
        Err(reason) => {
            eprintln!("WhatIf transfer witness unavailable: {reason}");
            return;
        }
    };
    let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    let c = crate::gpu::vk::ctx();
    let use_flags = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let (buffer, memory) = c.device_buffer(12, use_flags).unwrap();
    let placed = BufRef { buffer, offset: 0, len: 12 };
    rec.cp_write(placed, &[4, 0, 19]).unwrap();
    transfer.record(rec.what_if_transfer_cmd().unwrap(), placed, 0);
    rec.cp_fill(placed, u32::MAX).unwrap();
    transfer.record(rec.what_if_transfer_cmd().unwrap(), placed, 1);
    rec.submit_wait().unwrap();
    assert_eq!(transfer.words_after_fence(0), Some([4, 0, 19]));
    assert_eq!(transfer.words_after_fence(1), Some([u32::MAX; 3]));
    assert_eq!(transfer.words_after_fence(2), None);
    assert_eq!(rec.submits, 1);
    unsafe {
        c.device.destroy_buffer(buffer, None);
        c.device.free_memory(memory, None);
    }
}
