//! The cap on the sampler objects of the image store, as a pure function of the count made and the limit a device reports
//! (`maxSamplerAllocationCount`, Vulkan spec, VkPhysicalDeviceLimits: "the maximum number of sampler objects, as created by
//! vkCreateSampler, which can simultaneously exist on a device"). Made-up device reports, no device needed (owner G375 b).

use super::*;
use crate::gpu::native_frame::images::name;
use crate::gpu::native_frame::images::samplercap::sampler_allocation_refusal;

/// How many sampler states a device that reports `limit` lets the store make, counting up the way `sampler_inner` does (the check comes
/// before the object is made, with the count of objects made so far).
fn made_before_refusal(limit: u32, ask: usize) -> usize {
    let mut made = 0usize;
    for _ in 0..ask {
        if sampler_allocation_refusal(made, limit).is_some() {
            break;
        }
        made += 1;
    }
    made
}

#[test]
fn samplercap_with_a_made_up_limit_of_one() {
    assert_eq!(sampler_allocation_refusal(0, 1), None, "the first object fits");
    assert_eq!(sampler_allocation_refusal(1, 1), Some(name::SAMPLER_ALLOCATION_LIMIT), "the second does not");
    assert_eq!(sampler_allocation_refusal(2, 1), Some(name::SAMPLER_ALLOCATION_LIMIT));
    assert_eq!(made_before_refusal(1, 50), 1);
}

#[test]
fn samplercap_with_a_made_up_limit_of_4096() {
    assert_eq!(sampler_allocation_refusal(0, 4096), None);
    assert_eq!(sampler_allocation_refusal(4095, 4096), None, "object number 4096 fits");
    assert_eq!(sampler_allocation_refusal(4096, 4096), Some(name::SAMPLER_ALLOCATION_LIMIT), "number 4097 does not");
    assert_eq!(sampler_allocation_refusal(usize::MAX, 4096), Some(name::SAMPLER_ALLOCATION_LIMIT));
    assert_eq!(made_before_refusal(4096, 5000), 4096);
    // Must change nothing: a count under the limit is never refused, whatever the limit is (every count 0..limit, limits 1..=64).
    for limit in 1..=64u32 {
        for made in 0..limit as usize {
            assert_eq!(sampler_allocation_refusal(made, limit), None, "limit {limit}, made {made}");
        }
        assert_eq!(made_before_refusal(limit, 200), limit as usize);
    }
}

#[test]
fn samplercap_edges_of_the_reported_limit() {
    // A device that reports 0 lets nothing be made; one that reports the largest value refuses only at that count.
    assert_eq!(sampler_allocation_refusal(0, 0), Some(name::SAMPLER_ALLOCATION_LIMIT));
    assert_eq!(sampler_allocation_refusal(u32::MAX as usize - 1, u32::MAX), None);
    assert_eq!(sampler_allocation_refusal(u32::MAX as usize, u32::MAX), Some(name::SAMPLER_ALLOCATION_LIMIT));
    // The refusal is the name the rest of the engine knows.
    assert_eq!(name::SAMPLER_ALLOCATION_LIMIT, "sampler_allocation_limit");
}
