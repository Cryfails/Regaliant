//! The cap on the sampler objects of the image store.
//!
//! Vulkan spec, `VkPhysicalDeviceLimits::maxSamplerAllocationCount`: "the maximum number of sampler objects, as created by
//! vkCreateSampler, which can simultaneously exist on a device". The store makes one `VkSampler` per distinct decoded state
//! (`NativeImages::sampler_inner`); a state that would be the one past the cap is refused by name, never given a near sampler.
//! The check is a pure function of the number of objects made and the limit the device reported, so a test can state any
//! made-up device report (the limit enters only as what the device offers, with a named refusal and no device id).
//!
//! Cost per frame: none (one integer compare, only when a sampler state is made for the first time).

use super::{name, rres_sampler};
use ash::vk;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::collections::hash_map::{Drain, Keys};
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

#[derive(Default)]
pub(super) struct SamplerCache {
    /// The field the last refused sampler named (`rres_sampler`'s refusal has a name and a field).
    pub(super) last_sampler_field: &'static str,
    pub(super) samplers: WordSamplers,
    /// One VkSampler for each distinct Vulkan state (`rres_sampler::SamplerSpec`, which `create_info` is a function of), shared by every S# word
    /// set that decodes to it: `samplers` maps words to these, `sampler_states` owns them.
    pub(super) sampler_states: SamplerStates,
    pub(super) compare_formats: HashMap<vk::Format, bool>,
}

type WordKey = ([u32; 4], bool, Option<(u16, bool)>, bool, Option<u8>, bool, rres_sampler::Minmax, bool, rres_sampler::Unnorm, rres_sampler::BorderTable, bool, u16);
type StateKey = (rres_sampler::SamplerSpec, Option<(u16, bool)>);

/// The samplers a store made for S# words and a compare mode alone (every use proof at its default, as `NativeImages::sampler_cmp` asks):
/// the native sampler homes of the direct walk (`direct::resident::SamplerHome`). A home is published when the store maps the words to its
/// sampler and withdrawn before the store destroys that sampler or lets go of it, so every handle here is a `VkSampler` the store owns now.
pub(crate) struct SamplerHomes {
    homes: Mutex<Vec<([u32; 4], bool, vk::Sampler)>>,
    /// Bumped under the lock by every withdrawal, before the sampler is destroyed: a reader that took the count before the homes trusts them
    /// only while the count is unchanged.
    withdrawn: AtomicU64,
}

impl SamplerHomes {
    pub(crate) const fn new() -> Self {
        SamplerHomes { homes: Mutex::new(Vec::new()), withdrawn: AtomicU64::new(0) }
    }

    fn publish(&self, ssharp: [u32; 4], compare: bool, sampler: vk::Sampler) {
        let mut homes = self.homes.lock();
        if sampler != vk::Sampler::null() && !homes.contains(&(ssharp, compare, sampler)) {
            homes.push((ssharp, compare, sampler));
        }
    }

    fn withdraw(&self, gone: impl Fn(&([u32; 4], bool, vk::Sampler)) -> bool) {
        let mut homes = self.homes.lock();
        let before = homes.len();
        homes.retain(|h| !gone(h));
        if homes.len() != before {
            self.withdrawn.fetch_add(1, SeqCst);
        }
    }

    /// Every home published and not withdrawn: the S# words, the compare mode and the store's sampler.
    pub(crate) fn homes(&self) -> Vec<([u32; 4], bool, vk::Sampler)> {
        self.homes.lock().clone()
    }

    /// How many withdrawals there were.
    pub(crate) fn withdrawn(&self) -> u64 {
        self.withdrawn.load(SeqCst)
    }
}

#[cfg(test)]
impl SamplerHomes {
    /// For the owners' tests outside `images`: publish and withdraw as a store's memo and states do.
    pub(crate) fn publish_for_test(&self, ssharp: [u32; 4], compare: bool, sampler: vk::Sampler) {
        self.publish(ssharp, compare, sampler);
    }
    pub(crate) fn withdraw_for_test(&self, sampler: vk::Sampler) {
        self.withdraw(|h| h.2 == sampler);
    }
}

/// The process's sampler homes: every image store's.
pub(crate) static LIVE_SAMPLERS: SamplerHomes = SamplerHomes::new();

/// The S# words and compare mode of a memo key whose uses are all the defaults (None: the sampler holds a use proof the words alone lack).
fn plain(k: &WordKey) -> Option<([u32; 4], bool)> {
    let d = rres_sampler::SampleUses::default();
    (k.2 == d.border_dst_sel && k.3 == d.non_volume && k.4 == d.perf_mod && k.5 == d.degamma_view && k.6 == d.minmax && k.7 == d.no_srgb_views
        && k.8 == d.unnorm && k.9 == d.border_table && k.10 == d.unorm_view && k.11 == d.lod_floor)
        .then_some((k.0, k.1))
}

/// The memo from the game's words (and the uses the decode read) to the store's sampler; a plain key's sampler is published as a home.
pub(super) struct WordSamplers {
    map: HashMap<WordKey, vk::Sampler>,
    homes: &'static SamplerHomes,
}

impl Default for WordSamplers {
    fn default() -> Self {
        WordSamplers { map: HashMap::new(), homes: &LIVE_SAMPLERS }
    }
}

impl WordSamplers {
    #[cfg(test)]
    fn publishing_to(homes: &'static SamplerHomes) -> Self {
        WordSamplers { map: HashMap::new(), homes }
    }
    pub(super) fn get(&self, key: &WordKey) -> Option<&vk::Sampler> {
        self.map.get(key)
    }
    pub(super) fn contains_key(&self, key: &WordKey) -> bool {
        self.map.contains_key(key)
    }
    pub(super) fn insert(&mut self, key: WordKey, sampler: vk::Sampler) -> Option<vk::Sampler> {
        let words = plain(&key);
        let old = self.map.insert(key, sampler);
        if let Some((ssharp, compare)) = words {
            if let Some(old) = old.filter(|&o| o != sampler) {
                self.homes.withdraw(|h| *h == (ssharp, compare, old));
            }
            self.homes.publish(ssharp, compare, sampler);
        }
        old
    }
    pub(super) fn len(&self) -> usize {
        self.map.len()
    }
    pub(super) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    pub(super) fn capacity(&self) -> usize {
        self.map.capacity()
    }
    /// The store no longer maps any words: their homes are withdrawn.
    pub(super) fn clear(&mut self) {
        let published: Vec<_> = self.map.drain().filter_map(|(k, s)| plain(&k).map(|(w, c)| (w, c, s))).collect();
        if !published.is_empty() {
            self.homes.withdraw(|h| published.contains(h));
        }
    }
}

impl Drop for WordSamplers {
    fn drop(&mut self) {
        self.clear();
    }
}

/// The samplers the store owns, one per Vulkan state. Every home of a sampler is withdrawn before `drain` hands it out to be destroyed, and
/// when the store drops it without destroying it (the store no longer owns it).
pub(super) struct SamplerStates {
    map: HashMap<StateKey, vk::Sampler>,
    homes: &'static SamplerHomes,
}

impl Default for SamplerStates {
    fn default() -> Self {
        SamplerStates { map: HashMap::new(), homes: &LIVE_SAMPLERS }
    }
}

impl SamplerStates {
    #[cfg(test)]
    fn publishing_to(homes: &'static SamplerHomes) -> Self {
        SamplerStates { map: HashMap::new(), homes }
    }
    pub(super) fn get(&self, key: &StateKey) -> Option<&vk::Sampler> {
        self.map.get(key)
    }
    /// A sampler this replaces (and the store no longer holds under another state) has its homes withdrawn before the caller gets it back.
    pub(super) fn insert(&mut self, key: StateKey, sampler: vk::Sampler) -> Option<vk::Sampler> {
        let old = self.map.insert(key, sampler);
        if let Some(old) = old.filter(|&o| o != sampler && !self.map.values().any(|&s| s == o)) {
            self.homes.withdraw(|h| h.2 == old);
        }
        old
    }
    pub(super) fn keys(&self) -> Keys<'_, StateKey, vk::Sampler> {
        self.map.keys()
    }
    pub(super) fn len(&self) -> usize {
        self.map.len()
    }
    pub(super) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    pub(super) fn capacity(&self) -> usize {
        self.map.capacity()
    }
    /// Every sampler, for its destruction: their homes are withdrawn first.
    pub(super) fn drain(&mut self) -> Drain<'_, StateKey, vk::Sampler> {
        self.withdraw_all();
        self.map.drain()
    }
    fn withdraw_all(&self) {
        if !self.map.is_empty() {
            self.homes.withdraw(|h| self.map.values().any(|&s| s == h.2));
        }
    }
}

impl Drop for SamplerStates {
    fn drop(&mut self) {
        self.withdraw_all();
    }
}

/// The refusal for a new sampler state when `made` objects exist and the device reports `limit` as its
/// `maxSamplerAllocationCount`: the state would be object number `made + 1`, which the limit does not allow once `made >= limit`.
pub(super) fn sampler_allocation_refusal(made: usize, limit: u32) -> Option<&'static str> {
    (made as u64 >= u64::from(limit)).then_some(name::SAMPLER_ALLOCATION_LIMIT)
}

/// The refusal for a new sampler state with a custom border colour when `alive` such samplers exist and the device reports `limit` as
/// `maxCustomBorderColorSamplers` (Vulkan, VkPhysicalDeviceCustomBorderColorPropertiesEXT: "the maximum number of samplers with custom border
/// colors which can simultaneously exist on a device"). The state would be number `alive + 1`.
pub(super) fn custom_border_refusal(alive: usize, limit: u32) -> Option<&'static str> {
    (alive as u64 >= u64::from(limit)).then_some(name::SAMPLER_ALLOCATION_LIMIT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    const CAPS: rres_sampler::SamplerCaps =
        rres_sampler::SamplerCaps { mirror_once: true, max_lod_bias: 15.0, max_anisotropy: 16.0, anisotropy: true, non_seamless: false };
    /// A trilinear wrap S# (`rres_sampler` tests' `plain`).
    const WORDS: [u32; 4] = [0, 2048 << 12, (2 << 26) | (1 << 22) | (1 << 20), 0];

    fn key(uses: rres_sampler::SampleUses, compare: bool) -> WordKey {
        (WORDS, compare, uses.border_dst_sel, uses.non_volume, uses.perf_mod, uses.degamma_view, uses.minmax, uses.no_srgb_views, uses.unnorm,
            uses.border_table, uses.unorm_view, uses.lod_floor)
    }

    fn state() -> StateKey {
        (rres_sampler::decode(WORDS, false, CAPS).unwrap(), None)
    }

    #[test]
    fn a_plain_sampler_is_a_home_from_its_insert_until_its_destruction() {
        let homes: &'static SamplerHomes = Box::leak(Box::new(SamplerHomes::new()));
        let mut words = WordSamplers::publishing_to(homes);
        let mut states = SamplerStates::publishing_to(homes);
        let s = vk::Sampler::from_raw(0x51);
        states.insert(state(), s);
        // A state alone names no words: nothing is published until the store maps words to it.
        assert!(homes.homes().is_empty());
        words.insert(key(Default::default(), true), s);
        assert_eq!(homes.homes(), vec![(WORDS, true, s)]);
        assert_eq!(homes.withdrawn(), 0);
        // The teardown order of the store: the words go, then the states are drained for vkDestroySampler.
        words.clear();
        assert!(homes.homes().is_empty());
        assert_eq!(homes.withdrawn(), 1);
        words.insert(key(Default::default(), true), s);
        let handed: Vec<vk::Sampler> = {
            let drained = states.drain();
            // Withdrawn before the caller gets the handle to destroy.
            assert!(homes.homes().is_empty());
            drained.map(|(_, v)| v).collect()
        };
        assert_eq!(handed, vec![s]);
        assert_eq!(homes.withdrawn(), 2);
    }

    #[test]
    fn a_sampler_made_under_a_use_proof_or_dropped_is_no_home() {
        let homes: &'static SamplerHomes = Box::leak(Box::new(SamplerHomes::new()));
        let mut words = WordSamplers::publishing_to(homes);
        let mut states = SamplerStates::publishing_to(homes);
        // A sampler of a floored LOD or a non-volume proof is not the sampler of the words alone.
        let floored = vk::Sampler::from_raw(0x61);
        states.insert(state(), floored);
        words.insert(key(rres_sampler::SampleUses { lod_floor: 256, ..Default::default() }, false), floored);
        words.insert(key(rres_sampler::SampleUses { non_volume: true, ..Default::default() }, false), floored);
        assert!(homes.homes().is_empty());
        // A null handle is no sampler.
        words.insert(key(Default::default(), true), vk::Sampler::null());
        assert!(homes.homes().is_empty());
        // The plain one is published; a store dropped without destroying its samplers withdraws it (it no longer owns it).
        words.insert(key(Default::default(), false), floored);
        assert_eq!(homes.homes(), vec![(WORDS, false, floored)]);
        drop(words);
        assert!(homes.homes().is_empty());
        let other = vk::Sampler::from_raw(0x62);
        let mut words = WordSamplers::publishing_to(homes);
        words.insert(key(Default::default(), false), other);
        // Dropping states that never held `other` must change nothing for it.
        drop(states);
        assert_eq!(homes.homes(), vec![(WORDS, false, other)]);
        drop(words);
        assert!(homes.homes().is_empty());
    }

    #[test]
    fn a_replaced_state_sampler_is_withdrawn_and_a_kept_one_is_not() {
        let homes: &'static SamplerHomes = Box::leak(Box::new(SamplerHomes::new()));
        let mut words = WordSamplers::publishing_to(homes);
        let mut states = SamplerStates::publishing_to(homes);
        let (old, new) = (vk::Sampler::from_raw(0x71), vk::Sampler::from_raw(0x72));
        states.insert(state(), old);
        words.insert(key(Default::default(), false), old);
        // Control: inserting the same sampler again for its state replaces nothing.
        assert_eq!(states.insert(state(), old), Some(old));
        assert_eq!((homes.homes(), homes.withdrawn()), (vec![(WORDS, false, old)], 0));
        // Another sampler for the state: the old one is handed back for destruction, its home already gone.
        assert_eq!(states.insert(state(), new), Some(old));
        assert!(homes.homes().is_empty());
        assert_eq!(homes.withdrawn(), 1);
        words.insert(key(Default::default(), false), new);
        assert_eq!(homes.homes(), vec![(WORDS, false, new)]);
    }
}
