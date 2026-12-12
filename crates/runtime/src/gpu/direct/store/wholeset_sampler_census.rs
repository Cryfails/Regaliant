//! The census of the S# fields the sampler decode still keeps as refusals or ties to a proof (covdesc2s3): how many distinct S# of the saved games, and how
//! many uses of them, have border colour type 3, FORCE_UNNORMALIZED, SKIP_DEGAMMA, FORCE_DEGAMMA, or a clamp mode of 4, 5 or 7 (half border, mirror once
//! half border, mirror once border). Research only: it reads the saved-descriptor word table (`kind, flags, words, uses, saves` columns, the words as four
//! hex dwords joined by commas), named by `DS_R4_DESCWORDS`, so it is ignored and runs by hand. A count of zero keeps a refusal and records the count; a
//! nonzero count is reported to the lead before any route is built (the unnormalized coordinate route divides by the view size in the translator).

use crate::gpu::native_pass::rres_sampler;
use std::collections::BTreeMap;

#[test]
#[ignore = "reads the saved descriptor word table, named by DS_R4_DESCWORDS"]
fn covdesc2s3_census_of_sampler_fields() {
    let path = std::env::var("DS_R4_DESCWORDS").expect("DS_R4_DESCWORDS");
    let text = std::fs::read_to_string(path).expect("descriptor word table");
    let mut counts = BTreeMap::<&'static str, (u64, u64)>::new();
    let mut tally = |name: &'static str, uses: u64| {
        let e = counts.entry(name).or_default();
        e.0 += 1;
        e.1 += uses;
    };
    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 4 || cols[0] != "S#" {
            continue;
        }
        let w: Vec<u32> = cols[2].split(',').filter_map(|h| u32::from_str_radix(h, 16).ok()).collect();
        let Ok(s) = <[u32; 4]>::try_from(w) else { continue };
        let uses: u64 = cols[3].parse().unwrap_or(0);
        tally("distinct_sampler", uses);
        if s[3] >> 30 == 3 {
            tally("border_color_type_3", uses);
        }
        if rres_sampler::force_unnormalized(s) {
            tally("force_unnormalized", uses);
        }
        if rres_sampler::skip_degamma(s) {
            tally("skip_degamma", uses);
        }
        if rres_sampler::force_degamma(s) {
            tally("force_degamma", uses);
        }
        if (0..3).any(|axis| matches!((s[0] >> (3 * axis)) & 7, 4 | 5 | 7)) {
            tally("clamp_mode_4_5_7", uses);
        }
    }
    for (name, (distinct, uses)) in &counts {
        println!("COVDESC2S3 sampler_census {name} distinct={distinct} uses={uses}");
    }
}
