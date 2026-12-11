/// Predicates on the actual inputs of the copy proof after earlier checks have
/// passed. Each pass set and its complement cover every representable input.
/// No execution of a guessed store, read, dispatch, or Vulkan operation is
/// needed to evaluate these partitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::gpu::native_frame) enum CopyPartition {
    Groups,
    IndexedStrideCoefficient { reached: StrideSet, pass: StrideSet },
    FirstStoreCount(u64),
    Agreement(bool),
    Coefficient(u64),
    StepExtent(u64),
    Tile(u64),
    Elements,
    Limit,
    Overlap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::gpu::native_frame) struct StrideSet {
    start: u16,
    end: u16,
    residues: u8,
}

impl StrideSet {
    pub(super) const FULL: Self = Self { start: 0, end: CopyPartition::STRIDE_END, residues: 0b1111 };

    pub(super) fn new(start: u16, end: u16, residues: u8) -> Self {
        let end = end.max(start);
        let present = (start..end.min(start + 4)).fold(0, |bits, s| bits | (1 << (s % 4)));
        Self { start, end, residues: residues & present }
    }

    fn intersect(self, other: Self) -> Self {
        Self::new(self.start.max(other.start), self.end.min(other.end), self.residues & other.residues)
    }

    pub(super) fn is_empty(self) -> bool {
        self.residues == 0
    }

    #[cfg(test)]
    pub(super) fn contains(self, stride: u16) -> bool {
        (self.start..self.end).contains(&stride) && self.residues & (1 << (stride % 4)) != 0
    }

    fn condition(self) -> String {
        format!("{}<=stride&&stride<{}&&stride_mod_4_bit_in_{:04b}", self.start, self.end, self.residues)
    }
}

impl CopyPartition {
    pub(super) const STRIDE_END: u16 = 1 << 14;

    /// ISA Table 37 gives [0, 16384). For a*s+b the positive strides are
    /// one interval. Outside it the coefficient test always fails. Inside
    /// it, changing s by four changes a*s+b by 4*a, preserving alignment.
    /// Evaluate the real coefficient predicate once per nonempty residue.
    pub(super) fn indexed_stride_coefficient(
        reached: StrideSet, a: i64, b: i64, accepts: impl Fn(i128) -> bool,
    ) -> (Self, StrideSet) {
        let coefficient = |s| i128::from(a) * i128::from(s) + i128::from(b);
        let (start, end) = if a >= 0 {
            (Self::stride_edge(|s| coefficient(s) > 0), Self::STRIDE_END)
        } else {
            (0, Self::stride_edge(|s| coefficient(s) <= 0))
        };
        let mut residues = 0;
        for s in start..end.min(start + 4) {
            if accepts(coefficient(s)) {
                residues |= 1 << (s % 4);
            }
        }
        let pass = reached.intersect(StrideSet::new(start, end, residues));
        (Self::IndexedStrideCoefficient { reached, pass }, pass)
    }

    fn stride_edge(mut second: impl FnMut(u16) -> bool) -> u16 {
        let (mut lo, mut hi) = (0, Self::STRIDE_END);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if second(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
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
            Self::Tile(0) => true,
            Self::IndexedStrideCoefficient { reached, pass } => reached == StrideSet::FULL && pass.is_empty(),
            Self::FirstStoreCount(first) => first > u64::from(u32::MAX),
            Self::StepExtent(step) => !Self::fits_step_extent(step, 2),
            _ => false,
        }
    }

    pub(in crate::gpu::native_frame) fn varies(self) -> bool {
        match self {
            Self::Agreement(false) | Self::Tile(0) => false,
            Self::IndexedStrideCoefficient { reached, pass } =>
                reached != StrideSet::FULL || (!pass.is_empty() && pass != StrideSet::FULL),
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
            Self::IndexedStrideCoefficient { reached, pass } => (
                "indexed_store_descriptor_stride:0..=16383",
                pass.condition(),
                format!("({})&&!({})", reached.condition(), pass.condition())),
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
        let not_reached = match self {
            Self::IndexedStrideCoefficient { reached, .. } if reached != StrideSet::FULL =>
                format!(" not_reached_if=!({})", reached.condition()),
            _ => String::new(),
        };
        format!("mode=OVER-VALUES outcome={kind} domain={domain} pass_if={pass} fail_if={fail}{not_reached} coverage=exact_partition reason={reason}")
    }
}
