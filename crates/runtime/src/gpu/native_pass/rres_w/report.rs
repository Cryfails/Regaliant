use super::*;
use std::fmt::Write as _;

fn ratio(n: u64, total: u64) -> f64 { if total == 0 { 0.0 } else { n as f64 / total as f64 } }

pub(in crate::gpu::native_pass) fn render(out: &mut String, label: &str, view: Option<u32>, flips: usize, submissions: super::super::packet::SubmissionStatus) {
    let t = TOTAL.each_ref().map(|c| c.load(Relaxed));
    let matched = super::super::packet::rres_matched_members();
    let view = view.map_or_else(|| "unavailable".into(), |view| view.to_string());
    let super::super::packet::SubmissionStatus { losses, in_flight } = submissions;
    let _ = writeln!(out, "NPASS RRES_BATCH_LOSS label={label} view={view} batches={losses} in_flight={in_flight}");
    let (walks, parts, members) = (t[WALKS], t[PARTS], t[MEMBERS]);
    details::render(out, label, &view, EPOCH.load(Relaxed), parts, t[MOVED]);
    let (parts_main_cp, members_main_cp) = (t[PARTS_MAIN], t[MEMBERS_MAIN]);
    let (members_per_part_max, parts_per_walk_max) = (t[MEMBERS_MAX], t[PARTS_MAX]);
    let _ = writeln!(out, "NPASS RRES_PART label={label} view={view} walks={walks} parts={parts} members={members} parts_main_cp={parts_main_cp} members_main_cp={members_main_cp} members_per_part_max={members_per_part_max} parts_per_walk_max={parts_per_walk_max}");
    let (resolvable_walks, resolvable_members) = (t[RESOLVABLE], t[RESOLVED_MEMBERS]);
    let (index_union_refused, index_member_refused) = (t[UNION_REFUSED], t[RANGE_REFUSED]);
    let (index_union_refused_parts, index_member_refused_parts) = (t[UNION_REFUSED_PARTS], t[RANGE_REFUSED_PARTS]);
    let (index_union_compared, index_union_different) = (t[UNION_COMPARED], t[UNION_DIFFERENT]);
    let index_union_refused_share = ratio(index_union_refused, matched);
    let index_member_refused_share = ratio(index_member_refused, matched);
    let (index_union_pages_max, vsharp_over_16_pages, distinct_vsharps_per_walk_max, w_scratch_made) =
        (t[UNION_PAGES], t[LARGE_VSHARPS], t[VSHARPS_MAX], t[SCRATCH]);
    let _ = writeln!(out, "NPASS RRES_W label={label} view={view} walks={parts} members={members} resolvable_walks={resolvable_walks} resolvable_members={resolvable_members} index_union_pages_max={index_union_pages_max} index_union_refused={index_union_refused} index_member_refused={index_member_refused} index_union_refused_parts={index_union_refused_parts} index_member_refused_parts={index_member_refused_parts} index_union_refused_share={index_union_refused_share:.6} index_member_refused_share={index_member_refused_share:.6} index_union_compared={index_union_compared} index_union_different={index_union_different} vsharp_over_16_pages={vsharp_over_16_pages} distinct_vsharps_per_walk_max={distinct_vsharps_per_walk_max} w_scratch_made={w_scratch_made} scope=part");
    for (count, table) in ["first", "any"].into_iter().zip(&REFUSE) {
        for (&reason, row) in REASONS.iter().zip(table) {
            let [walks, members, first_walk] = row.each_ref().map(|c| c.load(Relaxed));
            let share_of_matched_members = ratio(members, matched);
            let note = if reason == Reason::TargetDiffers { "old core object, by address" } else { "none" };
            let _ = writeln!(out, "NPASS RRES_REFUSE label={label} view={view} reason={} count={count} walks={walks} members={members} first_walk={first_walk:#x} share_of_matched_members={share_of_matched_members:.6} note=\"{note}\"", reason.name());
        }
    }
    for (kind, row) in NAMES.into_iter().zip(&CHECK) {
        let r = row.each_ref().map(|c| c.load(Relaxed));
        let units = r[UNIT_N];
        let (compared_direct, compared_inherited) = (r[DIRECT], r[INHERITED]);
        let compared = compared_direct + compared_inherited;
        let (equal, different) = (r[EQUAL], r[DIFFERENT]);
        let not_compared: u64 = r[9..].iter().sum();
        let (old_snapshot_refused, old_snapshot_mirror) = (r[SNAP_REFUSED], r[SNAP_MIRROR]);
        let unit_direct = r[UNIT_OK];
        let resolved = r[RESOLVED];
        let inherited_share = ratio(compared_inherited, compared);
        let _ = write!(out, "NPASS RRES_CHECK label={label} view={view} kind={kind} units={units} units_compared_direct={unit_direct} resolved={resolved} compared={compared} compared_direct={compared_direct} compared_inherited={compared_inherited} equal={equal} different={different} inherited={compared_inherited} inherited_share={inherited_share:.6} not_compared={not_compared} old_snapshot_refused={old_snapshot_refused} old_snapshot_mirror={old_snapshot_mirror}");
        for (gap, n) in GAPS.into_iter().zip(&r[9..]) {
            let _ = write!(out, " not_compared_{gap}={n}");
        }
        out.push('\n');
        let unit_share = ratio(unit_direct, units);
        let members_for_coverage = resolved + r[9 + Gap::RepeatOutside as usize] + r[9 + Gap::RepeatWords as usize];
        let member_share = ratio(compared, members_for_coverage);
        let units_pass = u8::from(losses == 0 && in_flight == 0 && units > 0 && unit_share >= 0.99 && different == 0);
        let members_pass = u8::from(losses == 0 && in_flight == 0 && members_for_coverage > 0 && member_share >= 0.99 && different == 0);
        let _ = writeln!(out, "NPASS RRES_PASS label={label} view={view} kind={kind} unit_share={unit_share:.6} member_share={member_share:.6} units_pass={units_pass} members_pass={members_pass}");
    }
    let hz = crate::hle::kernel::time::tsc_hz();
    let us = |ticks: u64| ratio(ticks, hz) * 1e6 / flips.max(1) as f64;
    let (rres_us, old_bind_us, rres_begin_us) = (us(t[TRY_TICKS]), us(t[OLD_TICKS]), us(t[BEGIN_TICKS]));
    let (runs, lookups, dedup_hits) = (t[RUNS], t[LOOKUPS], t[HITS]);
    let cost_pass = u8::from(hz > 0 && members > 0 && lookups > 0 && t[TRY_TICKS] > 0 && t[OLD_TICKS] > 0 && rres_us <= old_bind_us);
    let _ = writeln!(out, "NPASS RRES_COST label={label} view={view} rres_us={rres_us:.3} old_bind_us={old_bind_us:.3} rres_begin_us={rres_begin_us:.3} members={members} runs={runs} walks={parts} lookups={lookups} dedup_hits={dedup_hits} cost_pass={cost_pass}");
    for (group, row) in GROUPS.into_iter().zip(&PRICE) {
        let [walks, members, ticks] = row.each_ref().map(|c| c.load(Relaxed));
        let old_bind_us = us(ticks);
        let _ = writeln!(out, "NPASS RRES_PRICE label={label} view={view} group={group} walks={walks} members={members} old_bind_us={old_bind_us:.3}");
    }
    let index_capacity = INDEX_CAP + (t[INDEX_HIGH] as usize).saturating_sub(INDEX_CAP).div_ceil(INDEX_SPILL) * INDEX_SPILL;
    for (table, size, hits, high_water) in [
        ("w_units", UNIT_CAP, t[UNIT_FULL], t[UNIT_HIGH]),
        ("w_index_members", index_capacity, t[INDEX_FULL], t[INDEX_HIGH]),
        ("w_index_unions", index_capacity, 0, t[UNIONS_HIGH]),
        ("w_index_ranges", index_capacity, 0, t[RANGES_HIGH]),
    ] {
        let _ = writeln!(out, "NPASS RRES_CAP label={label} table={table} size={size} hits={hits} high_water={high_water}");
    }
    for (reason, walks, members) in [
        ("rres_batch_begun", t[BEGUN], t[BEGUN_MEMBERS]),
        ("rres_batch_unused", t[UNUSED], t[UNUSED_MEMBERS]),
    ] {
        let share_of_matched_members = ratio(members, matched);
        let pass_5pct = u8::from(matched > 0 && share_of_matched_members <= 0.05);
        let _ = writeln!(out, "NPASS RRES {reason} label={label} view={view} walks={walks} members={members} share_of_matched_members={share_of_matched_members:.6} pass_5pct={pass_5pct}");
    }
    let rres_batch_moved = t[MOVED];
    let _ = writeln!(out, "NPASS RRES rres_batch_moved label={label} view={view} parts={rres_batch_moved}");
    let _ = writeln!(out, "NPASS RRES_HANDOVER label={label} view={view} settled_closes={} unhanded_parts={}", t[SETTLED], t[UNHANDED]);
}
