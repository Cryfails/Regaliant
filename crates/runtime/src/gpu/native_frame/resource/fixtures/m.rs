use super::super::super::{compute::GuestRange, issue::seam::{LastWriters, LiveLatest, LiveRead}, livepresent, present::validation};

/// Exercise the recorder and mailbox without a Vulkan device. GPU completion
/// and actual window output are checked by the external P14 checker.
#[test]
fn display() {
    livepresent::tests::display_fixture();
}

/// Select only an issue-time writer covering the entire request. Keep earlier, retired and incomplete candidates distinct.
#[test]
fn writer_attribution() {
    // pm12ci q64 #73157 was blocked on these exact 16 bytes. A current-flip
    // stamp was absent and the oldest stamp had been overwritten in full.
    let range = GuestRange { base: 0x100ec7fd00, len: 16 };
    let first = 280998;
    let newest = 288258;
    let mut index = LastWriters::default();
    index.note(range.base, range.base + range.len, first);
    let seen = LiveRead { range, known: true, first: Some(first), detail_stamp: None, unknown: None };
    let old = index.over(range);
    assert_eq!(validation::attribute(&seen, Some(&old)).followed, Some(first));

    index.note(range.base + 8, range.base + 16, newest);
    let partial = index.over(range);
    assert_eq!(partial.stamp, Some(newest));
    assert!(!partial.whole);
    index.note(range.base, range.base + 8, newest);
    let whole = index.over(range);
    let selected = validation::attribute(&seen, Some(&whole));
    assert_eq!((selected.followed, selected.earlier, selected.candidate), (Some(newest), Some(first), false));

    for receipt in [partial, LiveLatest { complete: false, ..whole },
        LiveLatest { range: GuestRange { base: range.base + 4, ..range }, ..whole },
        LiveLatest { stamp: None, ..whole },
    ] {
        let selected = validation::attribute(&seen, Some(&receipt));
        assert_eq!((selected.followed, selected.earlier, selected.candidate), (Some(first), None, false));
    }
    let guess = LiveRead { known: false, unknown: Some(first), ..seen };
    assert!(validation::attribute(&guess, Some(&partial)).candidate);
    assert!(!validation::attribute(&guess, Some(&whole)).candidate);
}

/// Negative observations for the complete saved gameplay dependency chain.
/// R594 and both original pm10e holes-3 logs prove that these reads failed.
/// They don't provide a live D32 receipt or a trusted final display source.
#[test]
fn gap_saved_gameplay_chain_original_missing_depth_refuses() {
    use super::super::{Blocker, Evidence, Region, Resource};
    use super::super::super::{compute::At, issue::seam::hole};

    // The shared atlas failure is known. Neither saved area proves which
    // historical representation currently owns all of the atlas.
    assert_eq!(validation::source_piece(Evidence::Missing(hole::READ_BEFORE_WRITE)), Err(hole::READ_BEFORE_WRITE));
    // Fixture control: even a precise later blocked range cannot replace
    // the missing version with a readable display source.
    let blocker = Blocker::Skipped {
        at: At { queue: u32::MAX, submit: 1, seq: 1, packet: 1 },
        region: Region { resource: Resource::Host, bytes: GuestRange { base: 0x1000, len: 16 },
            rect: None, z: None, samples: None },
        backing: None,
        why: hole::READ_BEFORE_WRITE,
    };
    assert_eq!(validation::source_piece(Evidence::Blocked(&blocker)), Err(hole::READ_BEFORE_WRITE));
}

/// The combined recorder must consume the original captured atlas, then
/// publish fog, lighting and indirect outputs through their actual providers.
#[test]
#[ignore = "needs the integrated resource providers and original saved commands"]
fn gap_saved_gameplay_chain() {
    panic!("saved_gameplay_chain_proof_unavailable");
}
