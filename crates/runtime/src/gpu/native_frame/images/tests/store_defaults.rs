use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::{copyfresh, prtpics::policy::{Off, Record}};

pub(in crate::gpu::native_frame::images) fn assert_defaults() {
    let reads = assert_store(NativeImages::new, false, false);
    assert_off(&reads);

    assert_policies::<NoDiag>(false, false);
    assert_policies::<ImageCensusOnly>(true, false);
    assert_policies::<ImageAllWhyOnly>(false, true);
    assert_policies::<ImageDiagnosticsOn>(true, true);
}

fn assert_off(reads: &<Off as PicturePolicy>::Reads) {
    assert_eq!(std::mem::size_of_val(reads), 0);
    Off::note(reads, || panic!("evaluated a disabled picture read"));
}

fn assert_policies<D: ImageDiagnostics>(census: bool, allwhy: bool) {
    let reads = assert_store(NativeImages::<WithPictures<D, Off>>::with_diagnostics, census, allwhy);
    assert_off(&reads);
    let reads = assert_store(NativeImages::<WithPictures<D, Record>>::with_diagnostics, census, allwhy);
    let reads = reads.into_inner();
    assert!(reads.bases.is_empty());
    assert!(!reads.resolver);
}

fn assert_store<D: ImageDiagnostics>(
    make: impl FnOnce() -> NativeImages<D>,
    census: bool,
    allwhy: bool,
) -> <D::Pictures as PicturePolicy>::Reads {
    // Other tests can publish events while this store is being constructed.
    let table = copyfresh::global();
    let before = table.latest();
    let mut store = make();
    let after = table.latest();
    assert_eq!(D::CENSUS, census);
    assert_eq!(D::ENABLED, allwhy);
    assert_eq!(store.census_on(), census);
    assert_eq!(std::mem::align_of::<NativeImages<D>>(), std::mem::align_of::<u64>());

    // The image store's initial values come from the flat constructor at 787a7196.
    let NativeImages {
        initialization_at, initialization_writes, initialization_sources, color_replacements,
        active, texture_decode, sampler_cache, srgb_views, depth_bindings, contents, aliases,
        retirement, freshness, transfers, refills, guest_reads, recorders, frame_census, sparse, stand, device, display_sw,
    } = &mut store;
    assert!(display_sw.is_empty(), "a new store knows no display swizzle");
    assert!(initialization_at.is_none() && initialization_writes.is_empty() && initialization_sources.is_empty() && color_replacements.is_empty());
    assert!(device.get().is_none(), "a new store owns no device object");
    let create::ActiveImages { store_only_maker, feedback_maker, surfaces, placer, cube_limits, volume_offers, create_offer, register_clear_words } = active;
    assert!(register_clear_words.is_empty());
    assert!(create_offer.is_none());
    assert!(!*store_only_maker);
    assert!(!*feedback_maker);
    assert_eq!((surfaces.capacity(), cube_limits.capacity(), volume_offers.capacity()), (0, 0, 0));
    placer.assert_device_default();
    let tsharp::DecodeState { lax_unread } = texture_decode;
    assert!(!*lax_unread);
    let samplercap::SamplerCache { last_sampler_field, samplers, sampler_states, compare_formats } = sampler_cache;
    assert_eq!(*last_sampler_field, "");
    assert_eq!((samplers.capacity(), sampler_states.capacity(), compare_formats.capacity()), (0, 0, 0));
    let srgbpair::ViewFamily { srgb_limits, srgb_family, unorm_family, srgb_remade } = srgb_views;
    assert!(unorm_family.is_empty());
    assert_eq!((srgb_limits.capacity(), *srgb_remade), (0, 0));
    assert!(srgb_family.is_empty());

    let depth_layout::DepthBindings { depth_pattern, depth_moves, stencil_of, lent, prt_scratch } = depth_bindings;
    assert!(prt_scratch.is_empty());
    assert!(depth_pattern.is_none());
    assert!(lent.is_empty());
    assert_eq!(stencil_of.capacity(), 0);
    depth_moves.assert_cold();
    let ledger::Contents { parked, grown, ledger, frame_no, session_written, session_written_ranges, written_levels, stencil_levels, parked_shadow, tail_synced, tail_sync, tail_why } = contents;
    assert!(parked_shadow.is_empty() && tail_synced.is_none() && tail_why.is_none());
    assert_eq!(*tail_sync, [0; 2]);
    assert!(written_levels.is_empty() && stencil_levels.is_empty());
    assert_eq!((parked.capacity(), *grown, *frame_no), (0, 0, 0));
    assert!(session_written.is_empty());
    assert_eq!(session_written_ranges.len(), 0);
    ledger.assert_cold();
    let alias::Overlaps { overlap, alias_last, color_meta, color_meta_last, htile_owed, write_words, cover_why, stencil_expanded, stencil_marks } = aliases;
    assert!(stencil_marks.is_empty());
    assert_eq!(overlap.capacity(), 0);
    assert!(htile_owed.is_empty() && write_words.is_empty());
    assert!(cover_why.is_none() && stencil_expanded.is_empty());
    assert!(color_meta.is_empty() && color_meta_last.iter().all(Option::is_none));
    assert_eq!(*alias_last, (0, None));

    let evict::Retirement { graveyard, doomed, flight, life, live_retire, reaps, evict } = retirement;
    assert_eq!((graveyard.capacity(), doomed.capacity(), *reaps), (0, 0, 0));
    assert!(flight.is_none() && life.is_none() && !*live_retire);
    evict.assert_cold();
    let fresh::Freshness { fresh, tail_floor, tail_unproven, dates, tail_dated } = freshness;
    assert!(dates.is_empty());
    assert_eq!(*tail_dated, 0);
    assert!((before..=after).contains(tail_floor));
    assert_eq!(*tail_unproven, [0; 4]);
    fresh.assert_initial_global(before..=after);
    let stagingretire::TransferStaging { staging, staging_bytes, live_staging, scratch } = transfers;
    assert_eq!((staging.capacity(), *staging_bytes), (0, 0));
    assert!(live_staging.is_none() && scratch.is_none());

    let refill::RefillState { voided, fills, meta, meta_states, transfer_caps, plane_msaa, refill, meta_writes } = refills;
    assert_eq!((voided.len(), fills.capacity()), (0, 0));
    assert!(meta.is_empty() && transfer_caps.is_none() && plane_msaa.is_none() && meta_states.is_empty());
    meta.add(4, 8, 0x0102_0304);
    assert_eq!(meta.find(4, 8), metaclear::Found::Whole(metaclear::MetaFill {
        lo: 4, hi: 8, word: 0x0102_0304, index: 0,
    }));
    refill.assert_cold();
    assert!(meta_writes.is_empty(), "a new store records no GPU write");
    let guestsync::GuestReads { surf_epoch, homes, readers, syncs } = guest_reads;
    assert_eq!((*surf_epoch, readers.get_mut().capacity()), (0, 0));
    assert_eq!(*syncs, [0; 3]);
    homes.get_mut().assert_cold();
    sparse.assert_cold();
    let standin::State { on, carry, carry_unfilled, carry_specs, notes, epoch, side, predraw, owed } = stand;
    assert!(!*on);
    assert!(!*carry && carry_unfilled.is_empty() && carry_specs.is_empty());
    assert_eq!((notes.capacity(), *epoch, side.capacity(), *predraw), (0, 0, 0, 0));
    assert_eq!(owed.get_mut().capacity(), 0);

    let diagnostics::FrameCensus {
        touches, touches_native, fill_lines, target_lines, saved_layout_from_consumer, rl_uses,
        t_inert, rl_cmds, float_left, dcc_view_clears, dcc_reversed_clears, dcc_partial, pipes_wide,
        arena_runs, bc_pitch_texels, launch_counts, ps_order_rows,
    } = frame_census;
    assert_eq!((*touches, *touches_native), ([0; 3], [0; 3]));
    assert_eq!((fill_lines.capacity(), target_lines.capacity()), (0, 0));
    assert_eq!((*saved_layout_from_consumer, *dcc_view_clears, *dcc_reversed_clears, *arena_runs), (0, 0, 0, 0));
    assert_eq!([rl_uses[0].get(), rl_uses[1].get()], [0; 2]);
    assert!(t_inert.iter().all(|c| c.get() == 0));
    assert!(rl_cmds.get_mut().is_empty() && float_left.is_empty() && dcc_partial.is_empty());
    assert!(pipes_wide.is_empty() && bc_pitch_texels.get_mut().is_empty());
    assert_eq!(*launch_counts, [0; 11]);
    assert_eq!(*ps_order_rows, [0; 23]);
    let diagnostics::RecorderState { counts, prt_reads } = recorders;
    counts.assert_cold(census);
    std::mem::take(prt_reads)
}
