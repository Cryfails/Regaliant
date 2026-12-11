/// Predicates on the actual inputs of the copy proof after earlier checks have
/// passed. Each pass set and its complement cover every representable input.
/// No execution of a guessed store, read, dispatch, or Vulkan operation is
/// needed to evaluate these partitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::gpu::native_frame) enum CopyPartition {
    Groups,
    IndexedStrideCoefficient(u8),
    FirstStoreCount(u64),
    Agreement(bool),
    Coefficient(u64),
    StepExtent(u64),
    Tile(u64),
    Elements,
    Limit,
    Overlap,
}

impl CopyPartition {
    /// ISA Table 37 supplies all 14-bit byte strides. For coefficient equal
    /// to stride, positivity separates zero, and every positive value has
    /// one of four remainders. Use the real coefficient test on each class.
    pub(super) fn indexed_stride_coefficient(accepts: impl Fn(i128) -> bool) -> Self {
        let pass = (0..=4).fold(0, |bits, sample| bits | (u8::from(accepts(sample)) << sample));
        Self::IndexedStrideCoefficient(pass)
    }

    /// Table 35's byte extent is monotone in NumRecords for a fixed mode and
    /// stride (count or count * stride). Its rising edge partitions all u32
    /// values, including the cases where every count or no count fits.
    pub(super) fn first_passing_count(mut fits: impl FnMut(u32) -> bool) -> Self {
        let (mut lo, mut hi) = (0, u64::from(u32::MAX) + 1);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if fits(mid as u32) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Self::FirstStoreCount(lo)
    }

    pub(super) fn decision_route(self) -> Option<&'static str> {
        match self {
            Self::Agreement(_) => Some("store_terms_agree"),
            Self::Coefficient(_) => Some("store_dense_step"),
            Self::StepExtent(_) => Some("store_step_extent_fits"),
            Self::Tile(_) => Some("store_tile_slot_available"),
            Self::Elements => Some("store_prefix_nonempty"),
            Self::Limit => Some("store_prefix_within_forward_limit"),
            Self::Overlap => Some("store_source_disjoint"),
            _ => None,
        }
    }

    fn fits_step_extent(step: u64, extent: u32) -> bool {
        u64::from(extent) <= u64::MAX.checked_div(step).unwrap_or(u64::MAX)
    }

    fn fails_for_all(self) -> bool {
        match self {
            Self::Tile(0) | Self::IndexedStrideCoefficient(0) => true,
            Self::FirstStoreCount(first) => first > u64::from(u32::MAX),
            Self::StepExtent(step) => !Self::fits_step_extent(step, 2),
            _ => false,
        }
    }

    pub(in crate::gpu::native_frame) fn varies(self) -> bool {
        match self {
            Self::Agreement(false) | Self::Tile(0) => false,
            Self::IndexedStrideCoefficient(pass) => pass != 0 && pass != 0b1_1111,
            Self::FirstStoreCount(first) => (1..=u64::from(u32::MAX)).contains(&first),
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
            Self::IndexedStrideCoefficient(pass) => (
                "direct_lane_index_stride:0..=16383(class_0_for_zero_else_1_plus_(stride-1)%4)", format!("stride_class_bit_in_{pass:05b}"),
                format!("stride_class_bit_in_{:05b}", !pass & 0b1_1111)),
            Self::FirstStoreCount(first) => ("store_num_records:u32", format!("num_records>={first}"),
                format!("num_records<{first}")),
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
