//! Concrete results of image predicates used by the replay evaluator.

/// The rule and verdict travel together from the production decision. Symbolic
/// domains and missing operands have no token.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame) struct ImagePredicate {
    id: &'static str,
    passed: bool,
}

impl ImagePredicate {
    #[inline(always)]
    pub(super) fn evaluated(id: &'static str, passed: bool) -> Self {
        Self { id, passed }
    }

    #[inline(always)]
    pub(super) fn result<T>(id: &'static str, result: &Result<T, &'static str>) -> Self {
        Self::evaluated(id, result.is_ok())
    }

    pub(in crate::gpu::native_frame) fn id(self) -> &'static str {
        self.id
    }
    pub(in crate::gpu::native_frame) fn passed(self) -> bool {
        self.passed
    }
}
