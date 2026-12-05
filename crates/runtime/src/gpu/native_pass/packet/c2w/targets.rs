use super::{Walk, span::PacketSeal};
use std::ops::Range;

#[derive(Clone, Copy)]
pub(crate) enum TargetKind { Color, Depth, Stencil, Cmask, Fmask, Dcc, Htile, Streamout, Gs, TessFactor, OffchipRing }

#[allow(dead_code)]
#[derive(Clone)]
pub(crate) enum TargetFact { None, Ranges(Vec<Range<u64>>) }

#[derive(Clone)]
pub(crate) struct Targets {
    facts: [TargetFact; 11],
}

impl Targets {
    pub(crate) fn complete(&self) -> bool { false }

    pub(crate) fn fact(&self, kind: TargetKind) -> &TargetFact { &self.facts[kind as usize] }

    pub(crate) fn intervals(&self) -> impl Iterator<Item = (TargetKind, Range<u64>)> + '_ {
        std::iter::empty()
    }
}

pub(crate) enum TargetRefusal { Unread }

impl TargetRefusal {
    pub(crate) fn name(&self) -> &'static str {
        match self { Self::Unread => "target_record_unread" }
    }
}

#[allow(private_interfaces)]
pub(crate) fn draw_targets(_walk: &Walk, _packets: Option<&PacketSeal>) -> Result<Targets, TargetRefusal> {
    Err(TargetRefusal::Unread)
}
