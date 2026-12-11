//! Branches issued by shared image decisions. Reports only consume the resulting token.

use std::panic::Location;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(in crate::gpu::native_frame) struct ImageBranch {
    pub site: &'static Location<'static>,
    pub arm: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame) struct ImagePredicate {
    id: &'static str,
    branch: ImageBranch,
    passed: bool,
}

impl ImagePredicate {
    #[track_caller]
    #[inline(always)]
    pub(super) fn legacy_branch<const MARK: bool>(
        id: &'static str,
        passed: bool,
        accept: &'static str,
        refuse: &'static str,
        mark: impl FnOnce(Self),
    ) -> bool {
        if MARK {
            let site = Location::caller();
            let branch = if passed {
                ImageBranch { site, arm: accept }
            } else {
                ImageBranch { site, arm: refuse }
            };
            mark(Self { id, branch, passed });
        }
        passed
    }

    pub(in crate::gpu::native_frame) fn id(self) -> &'static str { self.id }
    pub(in crate::gpu::native_frame) fn passed(self) -> bool { self.passed }
    pub(in crate::gpu::native_frame) fn branch(self) -> ImageBranch { self.branch }

    #[track_caller]
    #[inline(always)]
    pub(super) fn check_result<const MARK: bool, T>(
        id: &'static str,
        result: Result<T, &'static str>,
        mark: impl FnOnce(Self, Option<&'static str>),
    ) -> Result<T, &'static str> {
        if !MARK { return result; }
        let site = Location::caller();
        match result {
            Ok(value) => {
                let branch = ImageBranch { site, arm: "accepted" };
                mark(Self { id, branch, passed: true }, None);
                Ok(value)
            }
            Err(reason) => {
                let branch = ImageBranch { site, arm: reason };
                mark(Self { id, branch, passed: false }, Some(reason));
                Err(reason)
            }
        }
    }
}
