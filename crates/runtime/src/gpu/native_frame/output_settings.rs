//! Output features supported by the selected renderer.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backend {
    Native,
    Legacy,
}

pub(crate) const AA_TAA: u32 = 0;
pub(crate) const AA_OFF: u32 = 1;
const NATIVE_AA: &[(u32, &str)] = &[(AA_TAA, "TAA"), (AA_OFF, "Off")];
const LEGACY_UPSCALERS: [(u32, &str, &str); 3] =
    [(2, "dlss", "DLSS"), (3, "fsr", "FSR"), (4, "xess", "XeSS")];

impl Backend {
    pub(crate) fn current() -> Self {
        if super::super::selected() { Self::Native } else { Self::Legacy }
    }

    pub(crate) fn aa_choices(self) -> &'static [(u32, &'static str)] {
        match self {
            Self::Native => NATIVE_AA,
            Self::Legacy => {
                static CHOICES: std::sync::OnceLock<Vec<(u32, &'static str)>> = std::sync::OnceLock::new();
                CHOICES.get_or_init(|| {
                    let mut choices = NATIVE_AA.to_vec();
                    choices.extend(
                        LEGACY_UPSCALERS.iter().filter(|(_, name, _)| crate::gpu::upscale::offered(name))
                            .map(|&(code, _, label)| (code, label)),
                    );
                    choices
                })
            }
        }
    }

    pub(crate) fn apply_aa(self, stored: u32) {
        if self == Self::Legacy && std::env::var_os("DS_UPSCALER").is_none() {
            // Keep the saved legacy choice across startup, when the optional backend may still be loading.
            let name = LEGACY_UPSCALERS.iter().find(|(code, _, _)| *code == stored)
                .map_or("off", |&(_, name, _)| name);
            crate::gpu::upscale::set_choice(name);
        }
    }

    pub(crate) fn upscaler_active(self) -> bool {
        self == Self::Legacy && crate::gpu::upscale::active()
    }

    pub(crate) fn requested_upscaler(self) -> &'static str {
        use crate::gpu::upscale::Kind;
        if self == Self::Native {
            return "unavailable";
        }
        match crate::gpu::upscale::choice() {
            Kind::Off => "off",
            Kind::Dlss => "DLSS",
            Kind::Fsr => "FSR",
            Kind::Xess => "XeSS",
        }
    }

    pub(crate) fn note_sizes(self, sizes: impl FnOnce() -> ((u32, u32), (u32, u32))) {
        if self == Self::Legacy {
            let (render, output) = sizes();
            crate::gpu::upscale::note_sizes(render, output);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_output_only_offers_game_aa_and_never_reads_upscaler_sizes() {
        assert_eq!(Backend::Native.aa_choices(), &[(0, "TAA"), (1, "Off")]);
        assert!(!Backend::Native.upscaler_active());
        assert_eq!(Backend::Native.requested_upscaler(), "unavailable");
        Backend::Native.note_sizes(|| panic!("native output requested legacy upscaler sizes"));
    }
}
