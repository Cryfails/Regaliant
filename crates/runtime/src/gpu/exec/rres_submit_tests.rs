use super::{SubmitSpec, observe_submit_result};
use crate::gpu::native_pass::{self, witness};
use ash::vk;

pub(in crate::gpu) fn in_isolated_process(test_path: &str) -> bool {
    // Lifetime installation and ordinary witness counts are process-wide.
    const CHILD: &str = "NPASS_RRES_SUBMIT_FIXTURE";
    let (_, test) = test_path.split_once("::").unwrap();
    if std::env::var(CHILD).as_deref() == Ok(test) {
        return true;
    }
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, test)
        .env_remove("DS_NATIVE_PASS_HOOKS")
        .env_remove("DS_NATIVE_PASS")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        result.status.success() && stdout.contains("running 1 test"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&result.stderr)
    );
    false
}

fn inert_spec(native: Option<witness::Batch>) -> SubmitSpec {
    SubmitSpec {
        observe: None,
        native,
        xpre: None,
        pre: None,
        cmd: vk::CommandBuffer::null(),
        lists: None,
        wait: 0,
        on_c: false,
        pre_on_c: false,
        xwait: 0,
        cpu_wait: 0,
        bind: 0,
        name: String::new(),
        ups: Vec::new(),
        reads: Vec::new(),
        shaders: Vec::new(),
        snap: Vec::new(),
        snap_bytes: Vec::new(),
    }
}

pub(in crate::gpu) fn submit_meter_batches<const N: usize>(
    batches: [witness::Batch; N],
    ok: bool,
) -> [bool; N] {
    assert!(!witness::executions_active());
    let mut sequence = 0;
    let specs = batches.map(|batch| {
        sequence += 1;
        (sequence, inert_spec(Some(batch)))
    });
    observe_submit_result(&specs, ok);
    specs
        .each_ref()
        .map(|(_, spec)| spec.native.as_ref().unwrap().fixture_terminal())
}

#[test]
fn rres_submit_settles_a_native_batch_without_an_ordinary_execution() {
    if !in_isolated_process(concat!(
        module_path!(),
        "::rres_submit_settles_a_native_batch_without_an_ordinary_execution"
    )) {
        return;
    }
    let specs = [
        (1, inert_spec(None)),
        (2, inert_spec(Some(witness::Batch::fixture_empty()))),
    ];
    let batch = specs[1].1.native.as_ref().unwrap();
    assert!(!native_pass::requested_at_boot());
    assert!(!native_pass::lifetimes_active());
    observe_submit_result(&specs, true);
    assert!(
        !batch.fixture_terminal(),
        "hooks-off callback leaves the fixture untouched"
    );

    native_pass::install_ready(None);
    assert!(native_pass::lifetimes_active());
    assert!(!witness::executions_active());
    observe_submit_result(&specs[..1], true);
    assert!(specs[0].1.native.is_none());
    observe_submit_result(&specs, true);
    assert!(
        batch.fixture_terminal(),
        "ok=1 native_present=1 ordinary_live=0 terminal_before_drop must be 1"
    );
}
