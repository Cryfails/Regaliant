//! Old-core graphics pipeline key mapping, also used by the Level 1 check.

pub(crate) const MAX_RT: usize = 8;

/// Pipeline state that is baked into a graphics pipeline.
#[derive(Hash, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GfxKey {
    pub(crate) vs: u64,
    pub(crate) ps: u64,
    pub(crate) rect_gs: Option<u32>,
    pub(crate) colors: [i32; MAX_RT],
    pub(crate) blend: [u32; MAX_RT],
    pub(crate) masks: [u8; MAX_RT],
    pub(crate) depth: i32,
    pub(crate) topology_class: u8,
    pub(crate) depth_clamp: bool,
}

/// A graphics pipeline's state apart from its stages (`GfxKey` without the
/// translation keys; `gpu::precompile` keeps it with the stages' specs).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct GfxState {
    pub rect: bool,
    pub colors: [i32; MAX_RT],
    pub blend: [u32; MAX_RT],
    pub masks: [u8; MAX_RT],
    pub depth: i32,
    pub topology_class: u8,
    pub depth_clamp: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GfxStageKey {
    pub translation: u64,
    pub io_mask: u32,
}

impl GfxKey {
    #[inline]
    pub(crate) fn from_state(vs: GfxStageKey, ps: Option<GfxStageKey>, state: &GfxState) -> Self {
        Self {
            vs: vs.translation,
            ps: ps.map_or(0, |stage| stage.translation),
            rect_gs: state.rect.then(|| rect_gs_mask(vs.io_mask, ps.map_or(0, |stage| stage.io_mask))),
            colors: state.colors,
            blend: state.blend,
            masks: state.masks,
            depth: state.depth,
            topology_class: state.topology_class,
            depth_clamp: state.depth_clamp,
        }
    }
}

#[inline]
pub(crate) fn target_write_mask(mask: u32, target: usize) -> u8 {
    ((mask >> (4 * target)) & 0xf) as u8
}

/// A rect-list draw's geometry shader key: the vertex stage's outputs and
/// the pixel stage's inputs (`rdna::translate::gs::rect_list_gs` passes the
/// first through and writes zeros at the rest of the second: a pixel input
/// the vertex stage does not write had no output before it).
pub(crate) fn rect_gs_mask(vs_mask: u32, ps_inputs: u32) -> u32 {
    vs_mask | ps_inputs
}
