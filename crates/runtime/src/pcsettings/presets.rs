//! Scene quality presets. The menu stores the individual choices, with no
//! separate preset value to get out of sync. Display, pacing, UI and AA remain
//! independent player choices.

use super::graphics::{self, Setting, Snapshot};
use crate::gpu::native_frame::output_settings::Backend;
use Setting::*;

pub const NAMES: [&str; 6] = ["Custom", "Low", "Medium", "High", "Ultra", "Original"];
pub(super) const LEGACY_NAMES: [&str; 5] = ["Custom", "Low", "Medium", "High", "Ultra"];

const LEGACY_SCOPE: &[Setting] = &[RenderScale, GeometryDetail, ShadowDistance, TextureFiltering];
const NATIVE_SCOPE: &[Setting] = &[
    RenderScale, GeometryDetail, ShadowDistance, TextureFiltering, ShadowQuality,
    ContactShadows, AmbientOcclusion, AoQuality, LodDistance, VirtualGeometry,
    Reflections, ParticleQuality, VolumetricFog, MouseMotionBlur, DepthOfField,
    Bloom, Vignette, Sharpness,
];

fn preset(backend: Backend, choice: u32) -> Option<impl Iterator<Item = (Setting, u32)>> {
    let (scope, overrides): (&[Setting], &[(Setting, u32)]) = match (backend, choice) {
        (Backend::Legacy, 1) => (LEGACY_SCOPE, &[(RenderScale, 3), (GeometryDetail, 1), (ShadowDistance, 3)]),
        (Backend::Legacy, 2) => (LEGACY_SCOPE, &[(RenderScale, 5), (GeometryDetail, 2), (ShadowDistance, 2)]),
        (Backend::Legacy, 3) => (LEGACY_SCOPE, &[]),
        (Backend::Legacy, 4) => (LEGACY_SCOPE, &[(RenderScale, 6), (GeometryDetail, 5), (TextureFiltering, 2)]),
        (Backend::Native, 1) => (NATIVE_SCOPE, &[
            (RenderScale, 3), (GeometryDetail, 1), (ShadowDistance, 3), (ShadowQuality, 1),
            (AoQuality, 1), (Reflections, 1), (ParticleQuality, 2), (VolumetricFog, 1), (DepthOfField, 2),
        ]),
        (Backend::Native, 2) => (NATIVE_SCOPE, &[
            (RenderScale, 5), (GeometryDetail, 2), (ShadowDistance, 2), (ShadowQuality, 2),
            (AoQuality, 2), (Reflections, 2), (ParticleQuality, 3), (VolumetricFog, 2), (DepthOfField, 3),
        ]),
        (Backend::Native, 3) => (NATIVE_SCOPE, &[
            (GeometryDetail, 3), (TextureFiltering, 1), (ShadowQuality, 3),
            (AoQuality, 3), (Reflections, 3), (ParticleQuality, 1), (VolumetricFog, 3), (DepthOfField, 4),
        ]),
        (Backend::Native, 4) => (NATIVE_SCOPE, &[
            (RenderScale, 6), (GeometryDetail, 5), (TextureFiltering, 2), (ShadowQuality, 4),
            (AoQuality, 4), (Reflections, 4), (ParticleQuality, 1), (VolumetricFog, 4), (DepthOfField, 5),
        ]),
        (Backend::Native, 5) => (NATIVE_SCOPE, &[]),
        _ => return None,
    };
    Some(scope.iter().map(move |&setting| {
        let choice = overrides.iter().find(|&&(s, _)| s == setting)
            .map_or(setting.original(), |&(_, choice)| choice);
        (setting, choice)
    }))
}

pub(super) fn matching(backend: Backend, snapshot: Snapshot) -> u32 {
    (1..NAMES.len() as u32).find(|&choice| {
        preset(backend, choice).is_some_and(|mut values| {
            values.all(|(setting, value)| snapshot.choice(setting) == value)
        })
    }).unwrap_or(0)
}

pub fn current() -> u32 {
    matching(Backend::current(), graphics::current())
}

/// Custom changes no values. The store publishes and persists each preset once.
pub fn apply(choice: u32) {
    let Some(values) = preset(Backend::current(), choice) else { return };
    if super::store::set_graphics(&values.collect::<Vec<_>>()) {
        crate::info!("pc settings: Quality Preset {}", NAMES[choice as usize]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_presets_match_one_snapshot_and_original_resets_every_quality_choice() {
        for choice in 1..=5 {
            let values: Vec<_> = preset(Backend::Native, choice).unwrap().collect();
            let make = |sharpness| Snapshot::capture(|s| match s {
                HdrOutput => Some(1),
                Sharpness => Some(sharpness),
                _ => values.iter().find(|&&(setting, _)| s == setting).map(|&(_, v)| v),
            });
            assert_eq!(matching(Backend::Native, make(0)), choice);
            assert_eq!(matching(Backend::Native, make(1)), 0);
            assert_eq!(make(0).choice(HdrOutput), 1);
        }
        assert!(preset(Backend::Native, 5).unwrap().all(|(setting, v)| v == setting.original()));
        assert_eq!(matching(Backend::Native, Snapshot::capture(|_| None)), 5);
        assert_eq!(matching(Backend::Legacy, Snapshot::capture(|_| None)), 3);
    }
}
