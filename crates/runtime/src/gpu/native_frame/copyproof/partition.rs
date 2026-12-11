/// Predicates on the actual inputs of the copy proof after earlier checks have
/// passed. Each pass set and its complement cover every representable input.
/// No execution of a guessed store, read, dispatch, or Vulkan operation is
/// needed to evaluate these partitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::gpu::native_frame) enum CopyPartition {
    Groups,
    Agreement(bool),
    Coefficient(u64),
    StepExtent(u64),
    Tile(u64),
    Elements,
    Limit,
    Overlap,
}

impl CopyPartition {
    fn fits_step_extent(step: u64, extent: u32) -> bool {
        u64::from(extent) <= u64::MAX.checked_div(step).unwrap_or(u64::MAX)
    }

    fn fails_for_all(self) -> bool {
        match self {
            Self::Tile(0) => true,
            Self::StepExtent(step) => !Self::fits_step_extent(step, 2),
            _ => false,
        }
    }

    pub(in crate::gpu::native_frame) fn varies(self) -> bool {
        match self {
            Self::Agreement(false) | Self::Tile(0) => false,
            Self::StepExtent(step) => Self::fits_step_extent(step, 2) && !Self::fits_step_extent(step, u32::MAX),
            _ => true,
        }
    }

    pub(in crate::gpu::native_frame) fn category(self, conditional: bool) -> Option<u8> {
        match self {
            _ if self.fails_for_all() => Some(if conditional { 2 } else { 1 }),
            _ if self.varies() => Some(4),
            _ => None,
        }
    }

    pub(in crate::gpu::native_frame) fn template(self, reason: &str) -> String {
        let (domain, pass, fail) = match self {
            Self::Groups => ("group_counts:u32[3]", "all_axes!=0".into(), "any_axis==0".into()),
            Self::Agreement(true) => ("store_terms:i128[6]_per_store",
                "every_store_terms_equal_first".into(), "any_store_terms_differ_from_first".into()),
            Self::Agreement(false) => ("only_one_store_terms:i128[6]", "all".into(), "none".into()),
            Self::Coefficient(step) => ("positive_dword_aligned_store_coefficient:u64",
                format!("coefficient=={step}"), format!("coefficient!={step}")),
            Self::StepExtent(0) => ("lane_extent:2..=u32_MAX", "all".into(), "none".into()),
            Self::StepExtent(step) => {
                let max = (u64::MAX / step).min(u64::from(u32::MAX));
                ("lane_extent:2..=u32_MAX", format!("lane_extent<={max}"), format!("lane_extent>{max}"))
            }
            Self::Tile(0) => ("relative_byte:u64,occupied:bool", "none".into(), "all".into()),
            Self::Tile(slots) => ("relative_byte:u64,occupied:bool_if_in_tile",
                format!("byte/4<{slots}&&byte%4==0&&!occupied"),
                format!("byte/4>={slots}||byte%4!=0||occupied")),
            Self::Elements => ("lane_prefix:u64", "elements!=0".into(), "elements==0".into()),
            Self::Limit => {
                let max = super::FORWARD_BYTES_MAX;
                ("destination_bytes:u64", format!("bytes<={max}"), format!("bytes>{max}"))
            }
            Self::Overlap => ("nonempty_half_open_u64_source_and_destination_with_representable_ends",
                "dst_start>=src_end||src_start>=dst_end".into(),
                "dst_start<src_end&&src_start<dst_end".into()),
        };

        let kind = match self {
            _ if self.fails_for_all() => "FAILS-FOR-ALL",
            _ if self.varies() => "DEPENDS",
            _ => "PASSES-FOR-ALL",
        };
        format!("mode=OVER-VALUES outcome={kind} domain={domain} pass_if={pass} fail_if={fail} coverage=exact_partition reason={reason}")
    }
}
