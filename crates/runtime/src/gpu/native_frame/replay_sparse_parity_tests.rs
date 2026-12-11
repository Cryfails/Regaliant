//! Synthetic CP commands through the real strict replay and native image store.

use super::super::{
    draw::DrawLane,
    file_host::{self, testsave},
    images::{ImageCensusOnly, NativeImages, WithPictures, name, sparse::dense::FALLBACKS},
    issue::{IssueRun, Session, allwhy::{ReplayCensus, StrictCensus}, sched::SavedRegistry},
    prtpics::policy::Off,
    regs::{CTX_BASE, CTX_DWORDS},
    savefmt::{self, RegSeed},
    targets::CB_COLOR_CONTROL,
};
use super::*;
use crate::{gpu::GFX, hle::libs::agc_cmd::op};

const BLOCK: u64 = 0x1_0000;
const SOURCE: u64 = 0x4_0000_0000;
const ORDINARY: u64 = SOURCE + 4 * BLOCK;
const PRT_MAPPED: u64 = SOURCE + 8 * BLOCK;
const PRT_UNMAPPED: u64 = PRT_MAPPED + BLOCK;
const CB_COLOR1_BASE: u32 = 0x28c9c;
const CB_BLEND1_CONTROL: u32 = 0x28784;

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let dir = Self(std::env::temp_dir().join(format!("regaliant-strict-sparse-{}", std::process::id())));
        std::fs::create_dir(&dir.0).unwrap();
        let mut stream = Vec::new();
        let mut packet = |opcode: u32, payload: &[u32]| {
            stream.push((3 << 30) | ((payload.len() as u32 - 1) << 16) | (opcode << 8));
            stream.extend_from_slice(payload);
        };
        packet(op::DRAW_INDEX_AUTO, &[3, 2]);
        for base in [PRT_MAPPED, PRT_UNMAPPED] {
            packet(op::SET_CONTEXT_REG, &[(CB_COLOR1_BASE - CTX_BASE) / 4, (base >> 8) as u32]);
            packet(op::DRAW_INDEX_AUTO, &[3, 2]);
        }
        // Blending on the destination is a legal register setting that strict CB_RESOLVE refuses.
        packet(op::SET_CONTEXT_REG, &[(CB_BLEND1_CONTROL - CTX_BASE) / 4, 1 << 30]);
        packet(op::DRAW_INDEX_AUTO, &[3, 2]);

        let trace = trace::SharedBuf::default();
        let writer = trace::TraceWriter::with_writer(Box::new(trace.clone())).unwrap();
        writer.set_active(true);
        writer.record(GFX, trace::KIND_SUBMISSION_START, 1, &[]);
        writer.record(GFX, trace::KIND_SUBMISSION_BUFFER, SOURCE + 0x10_0000, &stream);
        writer.set_active(false);
        let blocks = (0..4).map(|i| SOURCE + i * BLOCK).chain([ORDINARY, PRT_MAPPED])
            .map(|base| (base, vec![0x26; BLOCK as usize])).collect();
        testsave::write(&dir.0, "strict-sparse-unit", &[testsave::TestFrame {
            flip: 1, display: file_host::testsave::display(), trace: trace.0.lock().clone(), blocks,
        }], testsave::Deflate::Zlib);
        std::fs::write(dir.0.join("meta.txt"), format!(
            "format=NFSAVE4\nscreen=strict-sparse-unit\nexe=test.exe\nframes=1\nframe.0.flip=1\n\
             prt.0.0=0 {PRT_MAPPED:x} {:x}\nnonres.0.0={PRT_UNMAPPED:x} {:x}\n",
            2 * BLOCK, PRT_UNMAPPED + BLOCK,
        )).unwrap();
        savefmt::write_regs(&dir.0, 0, &[(GFX, resolve_registers())]).unwrap();
        dir
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for name in ["meta.txt", "blocks.bin", "blocks.idx", "cmd-0.nftrace", "frame-0.blocks", "picture-0.png", "regs-0.bin"] {
            let _ = std::fs::remove_file(self.0.join(name));
        }
    }
}

fn resolve_registers() -> RegSeed {
    let mut ctx = vec![0; CTX_DWORDS];
    let mut set = |addr, value| ctx[((addr - CTX_BASE) / 4) as usize] = value;
    // The si_do_CB_resolve form in targets::decode_resolve: a four-sample
    // color source in slot 0 and a one-sample destination in slot 1.
    for (slot, base, samples) in [(0, SOURCE, 2), (1, ORDINARY, 0)] {
        let cb = 0x28c60 + 0x3c * slot;
        set(cb, (base >> 8) as u32);
        set(cb + 0x10, 10 << 2);
        set(cb + 0x14, samples << 12 | samples << 15);
        set(0x28ec0 + 4 * slot, (127 << 14) | 127);
        set(0x28ee0 + 4 * slot, 27 << 14);
    }
    set(CB_COLOR_CONTROL, 0x00cc0030);
    set(0x28238, 0xf0);
    RegSeed { ctx, num_instances: 1, ..RegSeed::default() }
}

fn issue_strict(fixture: &Fixture, attach: impl FnOnce(&mut Session<StrictCensus>, &FileHost)) -> IssueRun {
    let host = Arc::new(FileHost::new(Arc::new(Save::open(&fixture.0).unwrap()), 0).unwrap());
    let registry = Arc::new(SavedRegistry::unframed(host.clone(), Vec::new()));
    let mut consumers = Consumers::not_drawn_yet();
    consumers.images = Box::new(NativeImages::<WithPictures<ImageCensusOnly, Off>>::with_diagnostics());
    consumers.draw = Box::new(DrawLane::<ReplayCensus>::on_replay(false, registry.clone()).unwrap());
    let mut session = Session::<StrictCensus>::with_diagnostics(&host, &[0], consumers, registry, ()).unwrap();
    attach(&mut session, &host);
    session.frame(&host, 0).unwrap()
}

fn dense_reason(run: &IssueRun, base: u64) -> Option<&str> {
    let base = format!("{base:#x}");
    run.holes_txt.lines().filter_map(|line| line.strip_prefix("# "))
        .filter_map(|line| line.split_once(": surface "))
        .find_map(|(reason, rest)| {
            (FALLBACKS.contains(&reason) && rest.split_whitespace().next() == Some(base.as_str()))
                .then_some(reason)
        })
}

#[test]
fn strict_sparse_replay_preserves_ordered_decisions() {
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::strict_sparse_replay_preserves_ordered_decisions")) {
        return;
    }
    headless_setup();
    crate::gpu::native_pass::direct::device::enable_tool();
    crate::gpu::vk::init().expect("initialize Vulkan for strict replay");
    let fixture = Fixture::new();
    let before = issue_strict(&fixture, |_, _| {});
    let strict = issue_strict(&fixture, |session, host| attach_sparse_for_run_all(session, host, true));
    let attached = issue_strict(&fixture, Session::attach_sparse_replay);

    assert_eq!(before.draws.total(), 4, "{}", before.holes_txt);
    assert_eq!(before.draws.done, 3, "{}", before.holes_txt);
    assert_eq!(before.draws.skipped.get("msaa_resolve_form_unmodeled"), Some(&1));
    assert_eq!(strict.draws, before.draws);
    assert_eq!(strict.dispatches, before.dispatches);
    assert_eq!(strict.holes, before.holes);
    assert_eq!(strict.census_only, before.census_only);
    assert_eq!(strict.cover_census, before.cover_census);
    assert_eq!(strict.pixel_census, before.pixel_census);
    for base in [ORDINARY, PRT_MAPPED, PRT_UNMAPPED] {
        assert_eq!(dense_reason(&strict, base), dense_reason(&before, base));
    }

    assert_eq!(attached.draws, before.draws, "{}", attached.holes_txt);
    assert_eq!(attached.dispatches, before.dispatches);
    assert_eq!(attached.holes, before.holes);
    assert_eq!(dense_reason(&attached, ORDINARY), None);
    assert_eq!(dense_reason(&before, ORDINARY), None);
    assert_eq!(dense_reason(&before, PRT_MAPPED), None);
    assert_eq!(dense_reason(&before, PRT_UNMAPPED), Some(name::PRT_SPARSE_UNSUPPORTED));
    // The incomplete map log blocks sparse creation. Attaching still changes the
    // old plain route for a mapped aperture image into one of the named dense routes.
    let changed = dense_reason(&attached, PRT_MAPPED);
    assert!(changed.is_some(), "{}", attached.holes_txt);
    assert_eq!(dense_reason(&attached, PRT_UNMAPPED), changed);
}
