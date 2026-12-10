//! Local diagnostics for LOD feedback unit tests.

use super::{lf, lod_counter, view_of, PacketFlags, ResForm, Tsharp};
use lf::estimate as labels;

/// One test's counts. `note` returns the first hits for that test's observer.
#[derive(Default)]
pub(super) struct Census {
    counts: [u64; labels::ALL.len()],
}

impl Census {
    pub(super) fn note(&mut self, mask: u16) -> u16 {
        let mut first = 0;
        for (k, (bit, _)) in labels::ALL.iter().enumerate() {
            if mask & bit != 0 {
                if self.counts[k] == 0 {
                    first |= bit;
                }
                self.counts[k] += 1;
            }
        }
        first
    }

    pub(super) fn image(&mut self, t: &Tsharp, form: &ResForm, instruction_labels: u16) -> u16 {
        self.note(tsharp_labels(t, form, instruction_labels))
    }

    fn sampler(&mut self, words: &[u32; 4]) -> u16 {
        self.note(if words[3] >> 31 != 0 { labels::NEAREST_TIE } else { 0 })
    }
}

fn tsharp_labels(t: &Tsharp, form: &ResForm, mut mask: u16) -> u16 {
    if lod_counter(&t.raw).is_none() || !form.image_used {
        return 0;
    }
    if form.handled && view_of(t).0 != 0 {
        mask |= labels::BASE_LEVEL;
    }
    if form.handled && form.chain && t.min_lod & 0xFF != 0 {
        mask |= labels::VIEW_MIN_LOD_FRACTION;
    }
    mask
}

/// Observed only for a packet that has a plan. Cache policy leaves the game bytes alone.
pub(super) fn packet_labels(flags: u32) -> u16 {
    let flags = PacketFlags::decode(flags);
    if flags.report_and_reset && !flags.reset_force && flags.reset_cnt == 0 && flags.interval == 0 {
        0
    } else {
        labels::FLAGS
    }
}

#[test]
fn lodfeed_observer_records_first_hits_for_all_labels() {
    let mut census = Census::default();
    let all = labels::ALL.iter().fold(0, |mask, (bit, _)| mask | bit);
    assert_eq!(census.note(all), all);
    assert_eq!(census.note(labels::GRADIENT | labels::FLAGS), 0);
    assert!(census.counts.iter().zip(labels::ALL).all(|(n, (bit, _))| {
        *n == if bit == labels::GRADIENT || bit == labels::FLAGS { 2 } else { 1 }
    }));
    assert_eq!(Census::default().note(all), all, "observers are local");
}

#[test]
fn lodfeed_observer_leaves_the_game_report_and_reset_unchanged() {
    use super::{cpu_mode, cpu_record, fresh_feed, plan_packet, tests, Interval, StageLod, FLAGS_REPORT_AND_RESET};

    let run = |mut observer: Option<&mut Census>| {
        let mut feed = fresh_feed();
        let mut info_and_taints = Vec::new();
        let mut flags_outcomes = Vec::new();
        let mut game = tests::game_words();
        let mut interval = Interval::default();
        let dispatch = tests::lod(true, 0x7000, true, true);
        let chain = ResForm { handled: true, chain: true, image_used: true };
        let query = ResForm { image_used: true, ..Default::default() };
        let (rule, sample_labels) = lf::labelled_lod_use("image_sample_d_cl", rdna::translate::Stage::Compute, false);
        assert!(rule.form.handled() && rule.form.chain() && rule.clamp);

        for bank in 0..lf::FEED_BANKS {
            for enabled in [false, true] {
                // Leave the final bank empty. Other banks get two subgroup slots and a mip with base 2.
                let enabled = enabled && bank + 1 < lf::FEED_BANKS;
                let t = tests::t(u32::from(enabled) << 25, bank, 2, 5, 0x80);
                let (info, noted) = tests::info_of(&t, &chain, &dispatch);
                let graphics = super::tsharp_info(&t, &chain, StageLod::On);
                assert_eq!(graphics, (info, None));
                assert_eq!(info, if enabled { lf::info_word(bank, 2, 4, 0x80) } else { 0 });
                assert!(noted.is_empty());
                info_and_taints.push((info, noted));

                if let Some(census) = observer.as_deref_mut() {
                    census.image(&t, &chain, sample_labels);
                    census.image(&t, &query, labels::GET_LOD);
                }
                if enabled {
                    cpu_record(&mut feed, bank, 5, 3, 0);
                    cpu_record(&mut feed, bank, 2, 1, 1);
                }
            }
        }
        let t = tests::t(1 << 25, 0, 2, 5, 0x80);
        assert_eq!(tests::info_of(&t, &query, &dispatch), (0, vec![]));
        let mut taints = Vec::new();
        super::compute_gpu_resolved(false, &query, &dispatch, &mut |why| taints.push(why));
        assert_eq!(taints, [super::name::TSHARP_GPU_RESOLVED]);
        // Slot wrap and the game's 24-bit count limit are both observable in the report.
        cpu_record(&mut feed, 0, 3, u32::MAX, 0);
        cpu_record(&mut feed, 1, 3, lf::COUNT_MAX, 1);
        if let Some(census) = observer.as_deref_mut() {
            census.sampler(&lf::sampler_info(0.0, 0.0, 15.0, 16.0, true));
        }
        for flags in [0, FLAGS_REPORT_AND_RESET, 1 << 18] {
            let plan = plan_packet(&mut interval, 0x4000, lf::GAME_BYTES as u32, flags, 0, &|_| u64::MAX).unwrap().unwrap();
            if let Some(census) = observer.as_deref_mut() {
                census.note(packet_labels(flags));
            }
            assert!(!cpu_mode(&mut feed, &mut game, plan.mode_word()));
            flags_outcomes.push((plan, feed.clone(), game.clone()));
        }
        assert_eq!(&feed, &fresh_feed());
        for (bank, count, mip) in [(0, lf::COUNT_MAX, 2), (1, lf::COUNT_MAX, 2), (2, 4, 2), (255, 0, 15)] {
            let high = game[(lf::GAME_HEADER_BYTES / 4) as usize + 2 * bank + 1];
            assert_eq!((high & 0xFF_FFFF, (high >> 24) & 0xF), (count, mip));
        }
        (info_and_taints, taints, flags_outcomes)
    };

    let mut census = Census::default();
    assert_eq!(run(None), run(Some(&mut census)));
    for (idx, (bit, name)) in labels::ALL.iter().enumerate() {
        let expected = match *bit {
            labels::GRADIENT | labels::LOD_CLAMP | labels::BASE_LEVEL | labels::VIEW_MIN_LOD_FRACTION | labels::GET_LOD => 255,
            labels::NEAREST_TIE => 1,
            labels::FLAGS => 2,
            _ => 0,
        };
        assert_eq!(census.counts[idx], expected, "{name}");
    }
}
