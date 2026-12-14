//! Output features supported by the selected renderer.

use ash::vk;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicU8,
    Ordering::{Acquire, Relaxed, Release},
};

use crate::gpu::upscale::{self, DeviceUpscalers, Kind};

use super::resource::{DeviceNeeds, DeviceProfile, NativeOutput, SamplerState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backend {
    Native,
    Legacy,
}

pub(crate) const AA_TAA: u32 = 0;
pub(crate) const AA_OFF: u32 = 1;
const BASE_AA: &[(u32, &str)] = &[(AA_TAA, "TAA"), (AA_OFF, "Off")];
const UPSCALERS: [(u32, Kind, &str, &str); 3] =
    [(2, Kind::Dlss, "dlss", "DLSS"), (3, Kind::Fsr, "fsr", "FSR"), (4, Kind::Xess, "xess", "XeSS")];

const OUTPUT_STARTED: u8 = 1 << 7;
static NATIVE_UPSCALERS: AtomicU8 = AtomicU8::new(0);
static NATIVE_CHOICE: AtomicU8 = AtomicU8::new(Kind::Off as u8);

fn native_upscalers() -> u8 {
    NATIVE_UPSCALERS.load(Acquire) & !OUTPUT_STARTED
}

fn native_upscaler_refusal(kind: Kind) -> &'static str {
    if native_upscalers() & kind.support_bit() == 0 {
        "native_upscaler_device_unavailable"
    } else {
        // Until the native recorder has ordered temporal inputs, keep the game's TAA.
        "native_upscaler_input_unavailable"
    }
}

/// The selected adapter's output service. N gets the request before starting T.
/// T verifies the actual Vulkan feature chain before handing back the profile.
#[derive(Default)]
pub(crate) struct Output {
    probed: DeviceUpscalers,
    started: bool,
}

impl Output {
    /// Live only, once T has chosen an adapter but before it creates a logical device.
    /// Instance extensions come from `upscale::instance_extensions` before this step.
    pub(crate) fn probe(instance: &ash::Instance, adapter: vk::PhysicalDevice) -> Self {
        Self { probed: upscale::probe_device(instance, adapter), started: false }
    }
}

impl NativeOutput for Output {
    fn needs(&self) -> Result<DeviceNeeds, &'static str> {
        Ok(self.probed.needs.clone())
    }

    fn start(&mut self, profile: &DeviceProfile) -> Result<(), &'static str> {
        if self.started {
            return Err("native_output_already_started");
        }
        if self.probed.needs != profile.upscaler {
            return Err("native_output_device_needs_mismatch");
        }
        NATIVE_UPSCALERS.compare_exchange(0, OUTPUT_STARTED | self.probed.mask, Release, Relaxed)
            .map_err(|_| "native_output_already_started")?;
        self.started = true;
        Ok(())
    }

    fn shutdown(&mut self) -> Result<(), &'static str> {
        if self.started {
            NATIVE_CHOICE.store(Kind::Off as u8, Relaxed);
            NATIVE_UPSCALERS.store(0, Release);
            self.started = false;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TextureFiltering {
    AsOriginal = 0,
    Anisotropic8 = 8,
    Anisotropic16 = 16,
}

static ANISO: AtomicU8 = AtomicU8::new(TextureFiltering::AsOriginal as u8);

impl TextureFiltering {
    pub(crate) fn set(setting: Option<u32>) {
        let choice = match setting {
            Some(1) => Self::Anisotropic8,
            Some(2) => Self::Anisotropic16,
            _ => Self::AsOriginal,
        };
        ANISO.store(choice as u8, Relaxed);
    }

    pub(crate) fn current() -> Self {
        match ANISO.load(Relaxed) {
            8 => Self::Anisotropic8,
            16 => Self::Anisotropic16,
            _ => Self::AsOriginal,
        }
    }

    /// Q applies this to the actual sampler state before cache lookup. The caller must
    /// have proved the sampled output is solely visual. Pass the resulting state to
    /// both the native sampler cache and descriptor publication.
    pub(crate) fn sampler_state(
        self,
        mut state: SamplerState,
        anisotropy_enabled: bool,
        max_anisotropy: f32,
        visual_only: bool,
    ) -> SamplerState {
        use crate::gpu::native_frame::images::rres_sampler::{Mip, Reduction};

        if self != Self::AsOriginal
            && visual_only
            && anisotropy_enabled
            && !state.compare
            && !state.unnormalized
            && state.reduction == Reduction::Average
            && state.min_linear
            && state.mag_linear
            && state.mip == Mip::Linear
        {
            let level = (self as u8).min(max_anisotropy as u8);
            state.aniso = if level >= 2 { level } else { 0 };
        }
        state
    }
}

fn choices(mask: u8) -> &'static [(u32, &'static str)] {
    if mask == 0 {
        return BASE_AA;
    }
    static CHOICES: OnceLock<[Vec<(u32, &'static str)>; 8]> = OnceLock::new();
    &CHOICES.get_or_init(|| {
        std::array::from_fn(|mask| {
            let mut choices = BASE_AA.to_vec();
            choices.extend(UPSCALERS.iter().filter_map(|&(code, kind, _, label)| {
                ((mask as u8 & kind.support_bit()) != 0).then_some((code, label))
            }));
            choices
        })
    })[usize::from(mask)]
}

impl Backend {
    pub(crate) fn current() -> Self {
        if super::selected() { Self::Native } else { Self::Legacy }
    }

    pub(crate) fn aa_choices(self) -> &'static [(u32, &'static str)] {
        match self {
            Self::Native => choices(native_upscalers()),
            Self::Legacy => {
                static MASK: OnceLock<u8> = OnceLock::new();
                choices(*MASK.get_or_init(|| {
                    UPSCALERS.iter().filter(|&&(_, _, name, _)| upscale::offered(name))
                        .fold(0, |mask, &(_, kind, _, _)| mask | kind.support_bit())
                }))
            }
        }
    }

    pub(crate) fn apply_aa(self, stored: u32) {
        let entry = if let Some(name) = std::env::var_os("DS_UPSCALER") {
            if self == Self::Legacy {
                return;
            }
            name.to_str().and_then(|name| UPSCALERS.iter().find(|(_, _, key, _)| *key == name.trim()))
        } else {
            UPSCALERS.iter().find(|(code, _, _, _)| *code == stored)
        };
        match self {
            Self::Native => {
                let selected = entry.map_or(Kind::Off, |&(_, kind, _, _)| kind);
                if NATIVE_CHOICE.swap(selected as u8, Relaxed) != selected as u8
                    && let Some(&(_, _, _, label)) = entry
                {
                    let why = native_upscaler_refusal(selected);
                    crate::info!("native output: {label} selected ({why})");
                }
            }
            Self::Legacy => upscale::set_choice(entry.map_or("off", |&(_, _, name, _)| name)),
        }
    }

    pub(crate) fn upscaler_active(self) -> bool {
        self == Self::Legacy && crate::gpu::upscale::active()
    }

    pub(crate) fn requested_upscaler(self) -> &'static str {
        match self.requested_upscaler_kind() {
            Kind::Off => "off",
            Kind::Dlss => "DLSS",
            Kind::Fsr => "FSR",
            Kind::Xess => "XeSS",
        }
    }

    pub(crate) fn requested_upscaler_kind(self) -> Kind {
        match self {
            Self::Native => Kind::from_u8(NATIVE_CHOICE.load(Relaxed)),
            Self::Legacy => upscale::choice(),
        }
    }

    pub(crate) fn upscaler_unavailable(self) -> Option<&'static str> {
        if self != Self::Native {
            return None;
        }
        let kind = self.requested_upscaler_kind();
        (kind != Kind::Off).then(|| native_upscaler_refusal(kind))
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
    fn native_output_publishes_only_after_the_device_accepts_the_probe() {
        use super::super::resource::{BindingBackend, ShaderBackend};
        use crate::gpu::{offer::{Offer, Report}, offer_modes::Modes};

        let wanted = DeviceNeeds {
            features: vec!["shaderFloat16".into()],
            ..DeviceNeeds::default()
        };
        let mut output = Output {
            probed: DeviceUpscalers { mask: Kind::Fsr.support_bit(), needs: wanted.clone() },
            started: false,
        };
        let mut profile = DeviceProfile {
            offer: Offer::from_report(Report::everything()),
            modes: Modes::NONE,
            shaders: ShaderBackend::Pipelines,
            bindings: BindingBackend::Indexed,
            enabled: [1].into(),
            upscaler: DeviceNeeds::default(),
        };
        assert_eq!(output.needs(), Ok(wanted.clone()));
        assert_eq!(output.start(&profile), Err("native_output_device_needs_mismatch"));
        assert_eq!(Backend::Native.aa_choices(), BASE_AA);
        profile.upscaler = wanted;
        assert_eq!(output.start(&profile), Ok(()));
        assert_eq!(Backend::Native.aa_choices(), &[(AA_TAA, "TAA"), (AA_OFF, "Off"), (3, "FSR")]);
        assert_eq!(native_upscaler_refusal(Kind::Fsr), "native_upscaler_input_unavailable");
        assert_eq!(native_upscaler_refusal(Kind::Dlss), "native_upscaler_device_unavailable");
        assert_eq!(output.start(&profile), Err("native_output_already_started"));
        assert_eq!(output.shutdown(), Ok(()));
        assert_eq!(Backend::Native.aa_choices(), BASE_AA);
    }

    #[test]
    fn texture_filtering_preserves_game_state_except_for_supported_visual_surfaces() {
        use crate::gpu::native_frame::images::rres_sampler::{Addr, Border, Mip, Reduction};
        let state = SamplerState {
            addr: [Addr::ClampEdge; 3],
            mag_linear: true,
            min_linear: true,
            mip: Mip::Linear,
            aniso: 4,
            lod_bias: 12,
            min_lod: 0,
            max_lod: 7 * 256,
            border: Border::OpaqueBlack,
            compare: false,
            compare_func: 2,
            non_seamless_cube: false,
            reduction: Reduction::Average,
            unnormalized: false,
            table: Default::default(),
        };
        assert_eq!(TextureFiltering::AsOriginal.sampler_state(state, true, 16.0, true), state);
        let filtered = TextureFiltering::Anisotropic16.sampler_state(state, true, 12.5, true);
        assert_eq!(filtered, SamplerState { aniso: 12, ..state });
        assert_eq!(TextureFiltering::Anisotropic8.sampler_state(state, true, 16.0, true).aniso, 8);
        assert_eq!(TextureFiltering::Anisotropic16.sampler_state(state, false, 16.0, true), state);
        assert_eq!(TextureFiltering::Anisotropic16.sampler_state(state, true, 16.0, false), state);
        let comparison = SamplerState { compare: true, ..state };
        assert_eq!(TextureFiltering::Anisotropic16.sampler_state(comparison, true, 16.0, true), comparison);
    }

    #[test]
    fn native_output_only_offers_supported_upscalers_and_never_reads_legacy_sizes() {
        assert_eq!(choices(0), &[(0, "TAA"), (1, "Off")]);
        assert_eq!(choices(Kind::Xess.support_bit()), &[(0, "TAA"), (1, "Off"), (4, "XeSS")]);
        assert_eq!(choices(7), &[(0, "TAA"), (1, "Off"), (2, "DLSS"), (3, "FSR"), (4, "XeSS")]);
        assert!(!Backend::Native.upscaler_active());
        Backend::Native.note_sizes(|| panic!("native output requested legacy upscaler sizes"));
    }
}
