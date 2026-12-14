//! Requested PC choices. Zero means Original for new scene controls. Existing
//! settings keep their saved option codes. Original defers to the native producer.

use parking_lot::RwLock;

use super::{Item, ItemKind, store};

macro_rules! graphics_settings {
    ($($setting:ident: $default:literal, $max:literal;)*) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub(crate) enum Setting { $($setting,)* }

        impl Setting {
            pub(crate) const ALL: [Self; [$(stringify!($setting)),*].len()] = [$(Self::$setting,)*];

            pub(crate) const fn key(self) -> &'static str {
                match self { $(Self::$setting => concat!("Setting_PC_", stringify!($setting)),)* }
            }

            const fn bounds(self) -> (u32, u32) {
                match self { $(Self::$setting => ($default, $max),)* }
            }
        }
    };
}

graphics_settings! {
    RenderScale: 0, 9;
    AntiAliasing: 0, 4;
    UpscaleMode: 1, 4;
    TextureFiltering: 0, 2;
    ShadowDistance: 0, 3;
    ShadowQuality: 0, 4;
    ContactShadows: 0, 2;
    AmbientOcclusion: 0, 4;
    AoQuality: 0, 4;
    GeometryDetail: 0, 5;
    LodDistance: 0, 4;
    VirtualGeometry: 0, 4;
    Reflections: 0, 4;
    ParticleQuality: 0, 3;
    VolumetricFog: 0, 4;
    MouseMotionBlur: 0, 2;
    DepthOfField: 0, 5;
    Bloom: 1, 1;
    Vignette: 1, 1;
    Sharpness: 0, 4;
    HdrOutput: 0, 1;
    WindowMode: 0, 2;
    AspectRatio: 1, 4;
    Monitor: 0, 0;
    Resolution: 0, 0;
    RefreshRate: 0, 0;
    UiSize: 0, 3;
    HudMargin: 0, 4;
    FrameRateLimit: 1, 2;
    VSync: 0, 2;
}

impl Setting {
    pub(crate) const fn original(self) -> u32 {
        self.bounds().0
    }

    pub(crate) fn normalized(self, requested: u32) -> u32 {
        match self {
            // These are indices into the display service's session lists.
            Self::Monitor | Self::Resolution | Self::RefreshRate => requested,
            _ if requested <= self.bounds().1 => requested,
            _ => self.original(),
        }
    }

    /// The requested values are stable across sessions. The native consumer
    /// maps each named choice only after identifying the actual game's pass.
    pub(crate) fn pending_options(self) -> Option<&'static [&'static str]> {
        use Setting::*;
        const QUALITY: &[&str] = &["Original", "Low", "Medium", "High", "Ultra"];
        Some(match self {
            ShadowQuality | AoQuality | LodDistance | VirtualGeometry | Reflections
            | VolumetricFog => QUALITY,
            ContactShadows | VSync => &["Original", "Off", "On"],
            AmbientOcclusion => &["Original", "Off", "Texture AO", "SSAO", "Texture AO + SSAO"],
            ParticleQuality => &["Original", "High", "Low", "Dynamic"],
            DepthOfField => &["Original", "Off", "Low", "Medium", "High", "Ultra"],
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Snapshot {
    values: [u32; Setting::ALL.len()],
}

impl Snapshot {
    const ORIGINAL: Self = Self {
        values: {
            let mut values = [0; Setting::ALL.len()];
            let mut i = 0;
            while i < values.len() {
                values[i] = Setting::ALL[i].original();
                i += 1;
            }
            values
        },
    };

    pub(crate) fn capture(mut value: impl FnMut(Setting) -> Option<u32>) -> Self {
        let mut snapshot = Self::ORIGINAL;
        for setting in Setting::ALL {
            if let Some(requested) = value(setting) {
                snapshot.values[setting as usize] = setting.normalized(requested);
            }
        }
        snapshot
    }

    pub(crate) fn choice(&self, setting: Setting) -> u32 {
        self.values[setting as usize]
    }

    /// Visual consumers can use the game's value directly when the choice is Original.
    pub(crate) fn override_choice(&self, setting: Setting) -> Option<u32> {
        let choice = self.choice(setting);
        (choice != setting.original()).then_some(choice)
    }
}

// The render thread takes one small copy. File I/O never holds this lock.
static CURRENT: RwLock<Snapshot> = RwLock::new(Snapshot::ORIGINAL);

pub(crate) fn current() -> Snapshot {
    *CURRENT.read()
}

pub(super) fn publish(snapshot: Snapshot) {
    *CURRENT.write() = snapshot;
}

/// Stored controls awaiting visual consumers. Register their real option codes
/// now. Keep them out of the player menu until each implementation is admitted.
pub(super) fn pending_defs() -> impl Iterator<Item = store::Def> {
    Setting::ALL
        .into_iter()
        .filter(|setting| setting.pending_options().is_some())
        .map(|setting| store::Def {
            name: setting.key().into(),
            kind: store::Kind::Int,
            default: setting.original(),
            live: None,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_defaults_defer_to_the_game_and_bad_choices_do_the_same() {
        let original = Snapshot::capture(|_| None);
        let invalid = Snapshot::capture(|setting| {
            (!matches!(
                setting,
                Setting::Monitor | Setting::Resolution | Setting::RefreshRate
            ))
            .then_some(u32::MAX)
        });
        assert_eq!(original, invalid);
        for setting in Setting::ALL {
            assert_eq!(original.override_choice(setting), None);
            if let Some(labels) = setting.pending_options() {
                assert_eq!(labels.len(), setting.bounds().1 as usize + 1);
                assert_eq!(labels[setting.original() as usize], "Original");
            }
        }
    }
}

pub(super) fn original_labels(item: &mut Item) {
    if let ItemKind::Choice(options, _) = &mut item.kind {
        for (id, index) in [
            ("RenderScale", 0),
            ("GeometryDetail", 0),
            ("ShadowDistance", 0),
            ("TextureFiltering", 0),
            ("Sharpness", 0),
            ("MouseMotionBlur", 0),
            ("AspectRatio", 1),
            ("UiSize", 0),
            ("HudMargin", 0),
        ] {
            if item.id == id {
                options[index] = "Original".into();
            }
        }
    }
}
