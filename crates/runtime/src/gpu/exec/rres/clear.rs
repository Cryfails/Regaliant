//! Read-only observation at the ordinary target ownership step.
use super::Exec;
use crate::gpu::images::{self, ImageKey};
use crate::gpu::native_pass::rres_w2::route::ExtraRefusal as Reason;

fn explicit(clear: bool, color: bool) -> Option<Reason> {
    clear.then_some(if color {
        Reason::ClearUnknown
    } else {
        Reason::ClearSubstitution
    })
}

fn pending(shared: bool, held: bool, alias: bool, overwrite: bool) -> Option<Reason> {
    if shared || held {
        Some(Reason::ClearPending)
    } else if alias {
        Some(Reason::ClearAliased)
    } else {
        overwrite.then_some(Reason::ClearOverwrite)
    }
}

impl Exec {
    pub(in crate::gpu) fn w2_clear_targets(
        &self,
        targets: impl Iterator<Item = (ImageKey, Option<u64>)>,
        clear: bool,
        color: bool,
        textures_unproved: bool,
    ) -> Option<Reason> {
        if let Some(reason) = explicit(clear, color) {
            return Some(reason);
        }
        let Some(cache) = images::IMAGES.try_lock() else {
            return Some(Reason::ImageCacheBusy);
        };
        let Some(cache) = cache.as_ref() else {
            return Some(Reason::ClearUnknown);
        };
        let mut unknown = textures_unproved;
        for (key, meta) in targets {
            let held_kind = self.held_run_keys.as_ref().and_then(|keys| keys.get(&key)).copied();
            let local = self.held_clears.contains_key(&key)
                || self.rec2_adopted.iter().any(|(k, _)| *k == key)
                || held_kind == Some(0);
            let alias = meta.filter(|&m| m != 0).is_some_and(|m| {
                cache.meta_pending_elsewhere(key, m)
                    || self
                        .held_clears
                        .iter()
                        .any(|(other, clear)| *other != key && clear.0 == m)
                    || self
                        .rec2_adopted
                        .iter()
                        .any(|(other, clear)| *other != key && clear.0 == m)
                    || self.held_run_keys.as_ref().is_some_and(|keys| {
                        keys.iter().any(|(other, &kind)| {
                            *other != key && kind == 0 && cache.meta_bound(*other) == Some(m)
                        })
                    })
            });
            let (shared, reload, _) = cache.pending_info(key);
            let overwrite = reload || (self.held || self.rec2)
                && (self.held_over.contains(&key) || held_kind.is_some_and(|kind| kind != 0));
            if let Some(reason) = pending(shared, local, alias, overwrite) {
                return Some(reason);
            }
            unknown |= !cache.rres_target_cached(key) || meta.is_none();
            unknown |= meta.is_some_and(|m| m != 0)
                && self.held_run_keys.as_ref().is_some_and(|keys| {
                    keys.iter()
                        .any(|(other, &kind)| kind == 0 && cache.meta_bound(*other).is_none())
                });
        }
        unknown.then_some(Reason::ClearUnknown)
    }
}

#[cfg(test)]
#[test]
fn rres_w2_clear_refusals_preserve_explicit_and_pending_ownership() {
    use std::cell::Cell;
    assert_eq!(explicit(true, false), Some(Reason::ClearSubstitution));
    assert_eq!(explicit(true, true), Some(Reason::ClearUnknown));
    assert_eq!(explicit(false, true), None);
    let metadata = Cell::new(None);
    let peek = || pending(false, false, metadata.get().is_some(), false);
    assert_eq!(peek(), None);
    metadata.set(Some((3, 0x1234, 1)));
    assert_eq!(peek(), Some(Reason::ClearAliased));
    for (shared, held, alias, unproved, expected) in [
        (true, false, false, false, Some(Reason::ClearPending)),
        (false, true, false, false, Some(Reason::ClearPending)),
        (true, true, true, false, Some(Reason::ClearPending)),
        (false, false, true, false, Some(Reason::ClearAliased)),
        (false, false, false, true, Some(Reason::ClearOverwrite)),
        (false, false, false, false, None),
    ] {
        assert_eq!(pending(shared, held, alias, unproved), expected);
    }
    assert_eq!(metadata.get(), Some((3, 0x1234, 1)));
}
