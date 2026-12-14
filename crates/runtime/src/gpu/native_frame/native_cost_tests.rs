//! Check that native controls can use the existing fast paths. Timing and
//! GPU transfer costs belong to the corresponding integration capture.

use super::compute::GuestRange;
use super::issue::seam::RangeMark;
use super::resource::{
    Backing, Batch, MappingGeneration, Phase, Retirement, Storage, Timeline, WriteCursor,
};

#[test]
fn native_v_cost_validator_stays_out_of_the_shipped_renderer() {
    let module = include_str!("mod.rs");
    for area in ["boundary", "alternative", "capability", "cost"] {
        let declaration = format!("pub(crate) mod native_{area}_tests;");
        let mut declarations = module.lines();
        let preceding = declarations
            .by_ref()
            .zip(module.lines().skip(1))
            .find_map(|(before, line)| (line.trim() == declaration).then_some(before));
        assert_eq!(
            preceding.map(str::trim),
            Some("#[cfg(test)]"),
            "{declaration}"
        );
    }
}

#[test]
fn native_v_pc15_verification_is_test_only() {
    let frame = include_str!("mod.rs").replace("\r\n", "\n");
    for (parent, source, child, path) in [
        (
            "native_boundary_tests",
            include_str!("native_boundary_tests.rs"),
            "pub(super) mod pc15_readbacks;",
            "readbacks.rs",
        ),
        (
            "native_capability_tests",
            include_str!("native_capability_tests.rs"),
            "mod native_pc15_fixtures;",
            "mod.rs",
        ),
    ] {
        assert!(frame.contains(&format!("#[cfg(test)]\npub(crate) mod {parent};")));
        let fixture = format!("#[cfg(test)]\n#[path = \"native_pc15_fixtures/{path}\"]\n{child}");
        assert!(source.replace("\r\n", "\n").contains(&fixture));
    }
}

fn backing() -> Backing {
    Backing {
        allocation: 2,
        storage: Storage::Owned {
            bytes: GuestRange { base: 64, len: 64 },
            offset: 0,
            lifetime: 1,
        },
        mark: RangeMark {
            touched: 0,
            image: 0,
            cp: 0,
            map: 7,
            copies: 0,
        },
        watch: 3,
    }
}

#[test]
fn native_v_cost_idle_retirement_queries_no_gpu_timeline() {
    let run = backing();
    let idle = Retirement {
        run,
        last_uses: Box::new([]),
    };
    let mut calls = 0;
    idle.check(|_| {
        calls += 1;
        Ok(Phase::Completed)
    })
    .unwrap();
    assert_eq!(calls, 0);

    let gfx = Batch {
        timeline: Timeline::Queue(0),
        value: 3,
    };
    let compute = Batch {
        timeline: Timeline::Queue(1),
        value: 3,
    };
    let busy = Retirement {
        run,
        last_uses: Box::new([gfx, compute]),
    };
    let mut checked = Vec::new();
    let result = busy.check(|batch| {
        checked.push(batch);
        Ok(if batch == gfx {
            Phase::Completed
        } else {
            Phase::Submitted
        })
    });
    assert_eq!(checked, [gfx, compute]);
    assert_eq!(result, Err("allocation_gpu_use_pending"));
}

#[test]
fn native_v_cost_unchanged_memory_advances_without_acknowledging_an_alias() {
    let run = backing();
    let oldest = MappingGeneration(7);
    let mut cursor = WriteCursor { run };
    cursor.advance(run, 3, oldest).unwrap();
    assert_eq!(cursor.run, run);
    assert_eq!(
        cursor.advance(
            Backing {
                allocation: 3,
                ..run
            },
            3,
            oldest
        ),
        Err("cpu_write_mapping_changed")
    );
    assert_eq!(cursor.run, run);
}
