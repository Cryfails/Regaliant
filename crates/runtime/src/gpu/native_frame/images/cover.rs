//! The texels of one (level, layer) a recorded write is proven to have overwritten: a cover of disjoint rectangles.
//!
//! The write ledger (`WriteLedger`) used to prove a whole (level, layer) from one recorded write, whatever the write
//! covered. A write now adds only the texels it is proven to overwrite (its "must" region): a clear or a fill adds the whole
//! level, a storage store adds the rectangle its launch grid names (`storeproof.rs`). A write that proves nothing adds
//! nothing (it is still recorded as having touched the level, for the rules that need an upper bound). A read of a level
//! reaches the whole level, so it is proven only when the cover is the whole level.
//!
//! Rectangles are in texels of the level, `x0..x1` and `y0..y1` (far edges outside). They are disjoint and clipped to the
//! level's extent. A cover holds at most [`CAP`] rectangles: past it a new piece is dropped, which can only lose proof.
//! Pure; no device, no guest memory. Cost: one pass over at most [`CAP`] rectangles per write.

/// A rectangle of texels: x0, y0, x1, y1 (the far edges are outside).
pub type Rect = (u32, u32, u32, u32);

/// The most rectangles one cover keeps.
pub const CAP: usize = 32;

/// What one write is proven to overwrite in each (level, layer) it reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Must {
    /// Nothing is proven: the write only touched the level.
    Nothing,
    /// Every texel of every level and layer the write names (a clear or a fill).
    Whole,
    /// These texels of the one level the write names, in a level of `extent` (width, height).
    Rect { rect: Rect, extent: (u32, u32) },
}

/// The proven texels of one (level, layer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cover {
    /// Every texel.
    Full,
    /// Disjoint rectangles inside a level of `extent`; their union is not the whole level.
    Rects { extent: (u32, u32), rects: Vec<Rect> },
}

fn area(r: Rect) -> u64 {
    u64::from(r.2.saturating_sub(r.0)) * u64::from(r.3.saturating_sub(r.1))
}

pub(in crate::gpu::native_frame::images) fn clip(r: Rect, extent: (u32, u32)) -> Option<Rect> {
    let c = (r.0, r.1, r.2.min(extent.0), r.3.min(extent.1));
    (c.0 < c.2 && c.1 < c.3).then_some(c)
}

/// The pieces of `r` outside `cut` (up to four disjoint rectangles).
fn minus(r: Rect, cut: Rect) -> Vec<Rect> {
    let (x0, y0, x1, y1) = (cut.0.max(r.0), cut.1.max(r.1), cut.2.min(r.2), cut.3.min(r.3));
    if x0 >= x1 || y0 >= y1 {
        return vec![r];
    }
    let mut out = Vec::with_capacity(4);
    if r.1 < y0 {
        out.push((r.0, r.1, r.2, y0));
    }
    if y1 < r.3 {
        out.push((r.0, y1, r.2, r.3));
    }
    if r.0 < x0 {
        out.push((r.0, y0, x0, y1));
    }
    if x1 < r.2 {
        out.push((x1, y0, r.2, y1));
    }
    out
}

impl Cover {
    /// A cover of `rect` alone in a level of `extent`; None when nothing of it lies inside the level.
    pub fn of_rect(rect: Rect, extent: (u32, u32)) -> Option<Cover> {
        let mut c = Cover::Rects { extent, rects: Vec::new() };
        c.add(rect, extent);
        match &c {
            Cover::Rects { rects, .. } if rects.is_empty() => None,
            _ => Some(c),
        }
    }

    /// Whether every texel of the level is covered.
    pub fn is_full(&self) -> bool {
        matches!(self, Cover::Full)
    }

    /// Whether a rectangle inside this level is fully proven. The stored rectangles are disjoint,
    /// so each potential read contributes to the sum at most once. The sum fits in the level's u64 area.
    pub fn covers(&self, rect: Rect, size: (u32, u32)) -> bool {
        match self {
            Cover::Full => true,
            Cover::Rects { extent, rects } => {
                *extent == size
                    && rects.iter().map(|r| area((rect.0.max(r.0), rect.1.max(r.1), rect.2.min(r.2), rect.3.min(r.3)))).sum::<u64>() == area(rect)
            }
        }
    }

    /// Proof held by two independent histories of the same level.
    pub(in crate::gpu::native_frame::images) fn intersection(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Full, proof) | (proof, Self::Full) => Some(proof),
            (Self::Rects { extent, rects }, Self::Rects { extent: other_extent, rects: other }) if extent == other_extent => {
                let rects = rects.into_iter().flat_map(|a| other.iter().map(move |b| {
                    (a.0.max(b.0), a.1.max(b.1), a.2.min(b.2), a.3.min(b.3))
                })).filter(|&rect| area(rect) != 0).take(CAP).collect::<Vec<_>>();
                (!rects.is_empty()).then_some(Self::Rects { extent, rects })
            }
            _ => None,
        }
    }

    /// Remove texels overwritten by an unproved operation, leaving disjoint proof.
    pub(in crate::gpu::native_frame::images) fn subtract(self, cut: Rect, extent: (u32, u32)) -> Option<Self> {
        let source = match self {
            Self::Full => vec![(0, 0, extent.0, extent.1)],
            Self::Rects { extent: held, rects } if held == extent => rects,
            Self::Rects { .. } => return None,
        };
        let rects: Vec<_> = source.into_iter().flat_map(|r| minus(r, cut)).take(CAP).collect();
        (!rects.is_empty()).then_some(Self::Rects { extent, rects })
    }

    /// The covered texels' count (the whole level's `extent` when full).
    pub fn texels(&self, extent: (u32, u32)) -> u64 {
        match self {
            Cover::Full => u64::from(extent.0) * u64::from(extent.1),
            Cover::Rects { rects, .. } => rects.iter().map(|r| area(*r)).sum(),
        }
    }

    /// Adds the texels of `rect` (clipped to `extent`): the whole level makes the cover full; a piece past [`CAP`] is dropped.
    pub fn add(&mut self, rect: Rect, extent: (u32, u32)) {
        let Some(r) = clip(rect, extent) else { return };
        let Cover::Rects { extent: have, rects } = self else { return };
        // A level of another extent than the cover's (the image was made again at another size): what was covered says nothing
        // about this level.
        if *have != extent {
            *have = extent;
            rects.clear();
        }
        if r == (0, 0, extent.0, extent.1) {
            *self = Cover::Full;
            return;
        }
        let mut pieces = vec![r];
        for &held in rects.iter() {
            pieces = pieces.into_iter().flat_map(|p| minus(p, held)).collect();
            if pieces.is_empty() {
                return;
            }
        }
        for p in pieces {
            if rects.len() < CAP {
                rects.push(p);
            }
        }
        let total: u64 = rects.iter().map(|r| area(*r)).sum();
        if total == u64::from(extent.0) * u64::from(extent.1) {
            *self = Cover::Full;
        }
    }

    /// The cover after `must` is added to it (None: no cover yet). `Must::Nothing` changes nothing.
    pub fn with(prev: Option<Cover>, must: &Must) -> Option<Cover> {
        match must {
            Must::Nothing => prev,
            Must::Whole => Some(Cover::Full),
            Must::Rect { rect, extent } => match prev {
                Some(Cover::Full) => Some(Cover::Full),
                Some(mut c) => {
                    c.add(*rect, *extent);
                    Some(c)
                }
                None => Cover::of_rect(*rect, *extent),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const E: (u32, u32) = (16, 8);

    #[test]
    fn a_rect_inside_the_level_covers_part_of_it() {
        let c = Cover::of_rect((0, 0, 8, 8), E).unwrap();
        assert!(!c.is_full());
        assert_eq!(c.texels(E), 64);
    }

    #[test]
    fn a_rect_past_the_level_is_clipped_and_one_over_the_level_is_full() {
        let c = Cover::of_rect((0, 0, 100, 100), E).unwrap();
        assert!(c.is_full());
        let c = Cover::of_rect((8, 0, 100, 4), E).unwrap();
        assert_eq!(c.texels(E), 8 * 4);
        assert!(Cover::of_rect((20, 0, 30, 4), E).is_none());
        assert!(Cover::of_rect((4, 4, 4, 6), E).is_none());
    }

    #[test]
    fn two_halves_make_the_whole_and_an_overlap_counts_once() {
        let mut c = Cover::of_rect((0, 0, 8, 8), E).unwrap();
        c.add((4, 0, 12, 8), E);
        assert_eq!(c.texels(E), 12 * 8, "the overlap of 4 columns is counted once");
        assert!(!c.is_full());
        c.add((8, 0, 16, 8), E);
        assert!(c.is_full());
    }

    #[test]
    fn a_rect_inside_what_is_covered_adds_nothing() {
        let mut c = Cover::of_rect((0, 0, 8, 8), E).unwrap();
        c.add((2, 2, 4, 4), E);
        assert_eq!(c, Cover::Rects { extent: E, rects: vec![(0, 0, 8, 8)] });
    }

    #[test]
    fn the_pieces_stay_disjoint_around_a_hole() {
        let mut c = Cover::of_rect((4, 2, 8, 6), E).unwrap();
        c.add((0, 0, 16, 8), E);
        assert!(c.is_full(), "a rect over the level is the whole level");
        let mut c = Cover::of_rect((4, 2, 8, 6), E).unwrap();
        c.add((0, 0, 12, 8), E);
        assert_eq!(c.texels(E), 12 * 8);
        let Cover::Rects { rects, .. } = &c else { panic!() };
        for (i, a) in rects.iter().enumerate() {
            for b in &rects[i + 1..] {
                assert!(a.2 <= b.0 || b.2 <= a.0 || a.3 <= b.1 || b.3 <= a.1, "{a:?} and {b:?} overlap");
            }
        }
    }

    #[test]
    fn past_the_cap_new_pieces_are_dropped_and_proof_is_only_lost() {
        let big = (4096, 4096);
        let mut c = Cover::of_rect((0, 0, 1, 1), big).unwrap();
        for i in 1..(CAP as u32 + 10) {
            c.add((i * 2, 0, i * 2 + 1, 1), big);
        }
        let Cover::Rects { rects, .. } = &c else { panic!() };
        assert_eq!(rects.len(), CAP);
        assert_eq!(c.texels(big), CAP as u64);
    }

    #[test]
    fn a_level_of_another_extent_starts_over() {
        let mut c = Cover::of_rect((0, 0, 8, 8), E).unwrap();
        c.add((0, 0, 4, 4), (8, 8));
        assert_eq!(c.texels((8, 8)), 16);
    }

    #[test]
    fn must_adds_what_it_proves_and_nothing_proves_nothing() {
        assert_eq!(Cover::with(None, &Must::Nothing), None);
        assert_eq!(Cover::with(None, &Must::Whole), Some(Cover::Full));
        let part = Cover::with(None, &Must::Rect { rect: (0, 0, 4, 4), extent: E });
        assert!(part.as_ref().is_some_and(|c| !c.is_full()));
        assert_eq!(Cover::with(part.clone(), &Must::Nothing), part);
        assert_eq!(Cover::with(Some(Cover::Full), &Must::Rect { rect: (0, 0, 1, 1), extent: E }), Some(Cover::Full));
        let both = Cover::with(part, &Must::Rect { rect: (0, 0, 16, 8), extent: E });
        assert_eq!(both, Some(Cover::Full));
    }
}
