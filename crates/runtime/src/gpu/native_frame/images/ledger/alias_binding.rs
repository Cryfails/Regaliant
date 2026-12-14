//! Bounded live evidence at a refused texture bind, before the command's skipped
//! writes can change the ledger. No arena reads, transfers or image state changes.
use super::*;
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
};

const LIMIT: usize = 96;
const WRITER_EVENTS: usize = 256;
const WRITER_CELLS: usize = 32;
static WRITER_EVENT_COUNT: AtomicUsize = AtomicUsize::new(0);

fn writer_base(value: &str) -> Option<u64> {
    u64::from_str_radix(value.strip_prefix("0x").unwrap_or(value), 16)
        .ok()
        .filter(|&base| base != 0)
}

#[derive(Debug, PartialEq, Eq)]
struct WriterShape {
    family: Family,
    layers: u32,
    compressed: bool,
    slice_bytes: u64,
}

impl WriterShape {
    fn from_descriptor(value: &str) -> Option<Self> {
        let mut words = [0; 8];
        let mut fields = value.split(',');
        for word in &mut words {
            let field = fields.next()?.trim();
            *word = u32::from_str_radix(field.strip_prefix("0x").unwrap_or(field), 16).ok()?;
        }
        if fields.next().is_some() {
            return None;
        }
        // Use the allocation interpretation of the T#, independent of its
        // guest address and the mip or array interval selected by its view.
        let spec = texture_spec_view(&words, false, ImageUses::default(), false).ok()?;
        Some(Self {
            family: family_of_spec(&spec),
            layers: spec.layers,
            compressed: spec.dcc,
            slice_bytes: spec.layout.as_ref().ok()?.slice_size,
        })
    }
}

struct WriterSelector {
    base: AtomicU64,
    shape: Option<WriterShape>,
}

impl WriterSelector {
    fn arm(&self, base: u64, inserted: impl FnOnce() -> Option<WriterShape>) -> bool {
        let Some(wanted) = &self.shape else {
            return false;
        };
        base != 0
            && self.base.load(Relaxed) == 0
            && inserted().as_ref() == Some(wanted)
            && self.base.compare_exchange(0, base, Relaxed, Relaxed).is_ok()
    }

    fn selected(&self, base: u64) -> bool {
        self.base.load(Relaxed) == base && base != 0
    }
}

fn writer_selector() -> &'static WriterSelector {
    static SELECTOR: OnceLock<WriterSelector> = OnceLock::new();
    SELECTOR.get_or_init(|| {
        let base = std::env::var("DS_LIVE_ALIAS_WRITER_BASE")
            .ok()
            .as_deref()
            .and_then(writer_base);
        let shape = if base.is_none() {
            std::env::var("DS_LIVE_ALIAS_WRITER_SHAPE")
                .ok()
                .as_deref()
                .and_then(WriterShape::from_descriptor)
        } else {
            None
        };
        WriterSelector { base: AtomicU64::new(base.unwrap_or_default()), shape }
    })
}

pub(super) fn writer_event(base: u64, tracking: bool) -> bool {
    tracking
        && writer_selector().selected(base)
        && WRITER_EVENT_COUNT
            .fetch_update(Relaxed, Relaxed, |count| {
                (count <= WRITER_EVENTS).then_some(count + 1)
            })
            .is_ok_and(|count| count < WRITER_EVENTS)
}

#[derive(Debug, Default)]
struct Receipt {
    recorded: Option<(u64, Span, Must)>,
    refused: Option<(u64, Span)>,
}

type ReceiptSample = (
    (u32, u32),
    Option<(String, Span, Must, bool)>,
    Option<(String, Span)>,
);

/// Diagnostic receipts move with the actual ledger rows on parking.
pub(super) struct AliasWriters {
    pub(super) base: u64,
    cells: BTreeMap<(u32, u32), Receipt>,
    dropped: bool,
}

impl AliasWriters {
    pub(super) fn new(base: u64) -> Self {
        Self { base, cells: BTreeMap::new(), dropped: false }
    }

    fn cell(&mut self, mip_layer: (u32, u32)) -> Option<&mut Receipt> {
        if self.cells.len() == WRITER_CELLS && !self.cells.contains_key(&mip_layer) {
            self.dropped = true;
            return None;
        }
        Some(self.cells.entry(mip_layer).or_default())
    }

    pub(super) fn record(&mut self, key: Cell, cmd: u64, span: Span, must: Must, still_refused: bool) {
        if let Some(cell) = self.cell((key.1, key.2)) {
            cell.recorded = Some((cmd, span, must));
            if !still_refused {
                cell.refused = None;
            }
        }
    }

    pub(super) fn refuse(&mut self, key: Cell, cmd: u64, span: Span) {
        if let Some(cell) = self.cell((key.1, key.2)) {
            cell.refused = Some((cmd, span));
        }
    }

    pub(super) fn unprove(&mut self, key: &Cell) {
        if self.base == key.0 && let Some(cell) = self.cells.get_mut(&(key.1, key.2)) {
            cell.recorded = None;
        }
    }

    fn sample(&self, recorded: impl Fn(Cell) -> bool, refused: impl Fn(Cell) -> bool, full: impl Fn(Cell) -> bool)
        -> Vec<ReceiptSample> {
        self.cells.iter().filter_map(|(&(mip, layer), cell)| {
            let key = (self.base, mip, layer);
            let rec = cell.recorded.filter(|_| recorded(key)).map(|(cmd, span, must)| (compute::cmd_name(cmd), span, must, full(key)));
            let skip = cell.refused.filter(|_| refused(key)).map(|(cmd, span)| (compute::cmd_name(cmd), span));
            (rec.is_some() || skip.is_some()).then_some(((mip, layer), rec, skip))
        }).collect::<Vec<_>>()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Signature {
    site: &'static str,
    queue: u64,
    write: bool,
    uses: ImageUses,
    requested: [u32; 6],
    held: Option<(Family, u32, bool, bool, bool)>,
    parked: Option<(Family, bool)>,
}

fn descriptor(w: &[u32; 8]) -> [u32; 6] {
    // Exclude the data and metadata addresses. A moving allocation of the
    // same texture must not spend another class on each frame.
    [w[1] & !255, w[2], w[3], w[4], w[5], w[6] & 0x00ff_ffff]
}

fn claim(seen: &mut Vec<Signature>, key: Signature) -> Option<usize> {
    if seen.len() >= LIMIT || seen.contains(&key) {
        return None;
    }
    seen.push(key);
    Some(seen.len())
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Arm the existing receipt bank before a matching allocation can record
    /// upload or writer rows. Only the first matching live base is tracked.
    pub(in crate::gpu::native_frame::images) fn arm_alias_writer(&self, base: u64, entry: &Entry) {
        if !self.retirement.live_retire {
            return;
        }
        let selector = writer_selector();
        if selector.arm(base, || Some(WriterShape {
            family: family_of(entry),
            layers: entry.layers,
            compressed: entry.compressed(),
            slice_bytes: entry.layout.as_ref().ok()?.slice_size,
        })) {
            crate::info!("NFRAME LIVE alias_probe writer_target cmd={} base={base:#x} shape={:?}",
                compute::cmd_name(self.contents.ledger.cmd), selector.shape);
        }
    }

    #[cold]
    pub(in crate::gpu::native_frame::images) fn trace_alias_binding(
        &self,
        words: &[u32; 8],
        write: bool,
        uses: ImageUses,
        site: &'static str,
    ) {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        static SEEN: Mutex<Vec<Signature>> = Mutex::new(Vec::new());
        if !self.retirement.live_retire || !*ENABLED.get_or_init(|| std::env::var("DS_LIVE_ALIAS_BIND").as_deref() == Ok("1")) {
            return;
        }
        let base = Tsharp::decode(words).base;
        let owner = self.canon(base);
        let l = &self.contents.ledger;
        let active = self.active.surfaces.get(&owner);
        let parked = self.contents.parked.get(&owner).map(Vec::as_slice).unwrap_or_default();
        // Same first candidate as reshape_predicate when the active image is absent.
        let blocked = parked
            .iter()
            .find(|p| p.shadowed || p.e.native_made || p.e.prior_shape_wrote || !p.rows.attempted.is_empty());
        let recorded = any_layer(&l.recorded, owner);
        let refused = any_layer(&l.refused, owner);
        let key = Signature {
            site,
            queue: l.cmd >> compute::CMD_SEQ_BITS,
            write,
            uses,
            requested: descriptor(words),
            held: active.map(|e| (family_of(e), e.layers, e.compressed(), recorded, refused)),
            parked: blocked.map(|p| (family_of(&p.e), p.shadowed)),
        };
        if writer_selector().selected(owner) {
            trace_writer_receipts(l, active, parked, owner, words, site);
        }
        let Some(n) = SEEN.lock().ok().and_then(|mut seen| claim(&mut seen, key)) else {
            return;
        };
        let stamp = l.latest.get(&owner).copied();
        let latest = stamp.and_then(|stamp| {
            l.home_writes
                .as_ref()?
                .iter()
                .rev()
                .find(|(st, _, span)| *st == stamp && span.base == owner)
                .map(|(_, cmd, span)| (compute::cmd_name(*cmd), *span))
        });
        let keys = (owner, 0, 0)..=(owner, u32::MAX, u32::MAX);
        let first_recorded = l.recorded.range(keys.clone()).next().map(|k| (*k, l.cover_full(k)));
        let first_refused = l
            .refused
            .range(keys)
            .next()
            .map(|k| (*k, l.first_refused.get(k).map(|cmd| compute::cmd_name(*cmd))));
        let ask = texture_spec_view(
            words,
            self.texture_decode.lax_unread,
            if write { ImageUses { store: true, ..uses } } else { uses },
            write,
        )
        .map(|s| {
            (
                family_of_spec(&s),
                s.layers,
                s.base_level,
                s.view_levels,
                s.base_layer,
                s.view_layers,
                s.dcc,
            )
        });
        let held = active.map(|e| {
            (
                family_of(e),
                e.layers,
                e.made,
                e.range,
                e.stencil,
                e.compressed(),
                e.native_made,
                e.prior_shape_wrote,
                e.any_created_holes(),
                e.incomplete,
                e.stale,
                e.bound_writer,
            )
        });
        let parked_writer = blocked.map(|p| {
            (
                family_of(&p.e),
                p.e.layers,
                p.e.range,
                p.shadowed,
                p.rows.attempted.len(),
                p.rows.recorded.len(),
                p.rows.refused.len(),
            )
        });
        let parked_match = ask
            .as_ref()
            .ok()
            .and_then(|s| parked.iter().find(|p| family_of(&p.e) == s.0))
            .map(|p| p.shadowed);
        crate::info!(
            "NFRAME LIVE alias_bind class={n}/{LIMIT} cmd={} frame={} site={site} base={base:#x} owner={owner:#x} write={write} uses={uses:?} t={words:08x?} asked={ask:?} held_family_layers_made_range_stencil_compressed_native_prior_holes_incomplete_stale_bound={held:x?} first_recorded_full={first_recorded:x?} first_refused={first_refused:x?} stamp={stamp:?} latest_stamp_match={latest:x?} parked_count={} parked_match_shadow={parked_match:?} parked_writer={parked_writer:x?}",
            compute::cmd_name(l.cmd),
            self.contents.frame_no,
            parked.len()
        );
    }
}

fn trace_writer_receipts<D: ImageDiagnostics>(
    ledger: &Ledger<D>, active: Option<&Entry>, parked: &[Parked<D>], base: u64, words: &[u32; 8], site: &'static str,
) {
    const BINDS: usize = 32;
    const PARKED: usize = 4;
    static BIND_COUNT: AtomicUsize = AtomicUsize::new(0);
    if BIND_COUNT.fetch_update(Relaxed, Relaxed, |count| (count < BINDS).then_some(count + 1)).is_err() {
        return;
    }
    let active_image = active.map(|e| (family_of(e), ash::vk::Handle::as_raw(e.image)));
    let active_rows = ledger.alias_writers.as_ref().filter(|w| w.base == base).map(|w| {
        (w.sample(|key| ledger.recorded.contains(&key), |key| ledger.refused.contains(&key), |key| ledger.cover_full(&key)), w.dropped)
    });
    let parked_rows: Vec<_> = parked.iter().rev().take(PARKED).map(|p| {
        let receipts = p.rows.alias_writers.as_ref().map(|w| {
            (w.sample(|key| p.rows.recorded.binary_search(&key).is_ok(),
                |key| p.rows.refused.binary_search(&key).is_ok(),
                |key| p.rows.cover.binary_search_by_key(&key, |(k, _)| *k).is_ok_and(|i| p.rows.cover[i].1.is_full())), w.dropped)
        });
        (family_of(&p.e), ash::vk::Handle::as_raw(p.e.image), p.shadowed, p.rows.recorded.len(), p.rows.refused.len(), receipts)
    }).collect();
    let capped = WRITER_EVENT_COUNT.load(Relaxed) > WRITER_EVENTS;
    crate::info!("NFRAME LIVE alias_writer cmd={} site={site} base={base:#x} t={words:08x?} active={active_image:x?} active_receipts={active_rows:x?} parked_receipts={parked_rows:x?} parked_total={} event_cap_exceeded={capped}",
        compute::cmd_name(ledger.cmd), parked.len());
}

#[test]
fn alias_binding_capture_is_bounded_and_ignores_moving_addresses() {
    let mut w = [0x1000, 0xc4700000, 0x00b3c13f, 0x91b00fac, 0, 0x00700000, 0, 0];
    let key = Signature {
        site: "surface",
        queue: 3,
        write: false,
        uses: ImageUses::default(),
        requested: descriptor(&w),
        held: None,
        parked: None,
    };
    let mut seen = Vec::new();
    assert_eq!(claim(&mut seen, key), Some(1));
    w[0] += 1;
    w[1] |= 1;
    w[6] |= 1 << 24;
    w[7] += 1;
    assert_eq!(
        claim(
            &mut seen,
            Signature {
                requested: descriptor(&w),
                ..key
            }
        ),
        None
    );
    w[2] += 1;
    assert_eq!(
        claim(
            &mut seen,
            Signature {
                requested: descriptor(&w),
                ..key
            }
        ),
        Some(2)
    );
    assert_eq!(claim(&mut seen, Signature { write: true, ..key }), Some(3));
    for n in 3..LIMIT {
        assert_eq!(
            claim(
                &mut seen,
                Signature {
                    queue: n as u64 + 10,
                    ..key
                }
            ),
            Some(n + 1)
        );
    }
    assert_eq!(claim(&mut seen, Signature { site: "preflight", ..key }), None);
}

#[test]
fn alias_writer_shape_selects_one_allocation_before_bind() {
    const OLD_BASE: u64 = 0x115eb00000;
    const NEW_BASE: u64 = 0x115f100000;
    const OLD: &str = "115eb000,c3800000,01ffc1ff,91bb0fac,0,007000b0,0,0";
    const NEW: &str = "115f1000,c3800000,01ffc1ff,91bbbfac,0,007000b0,0,0";
    const OTHER: &str = "10c1d300,c4700000,0050c08f,91b00fac,0,00700000,0,0";

    let wanted = WriterShape::from_descriptor(OLD).unwrap();
    assert_eq!(wanted.family.format, vk::Format::R8G8B8A8_UNORM);
    assert_eq!((wanted.family.width, wanted.family.height, wanted.family.levels), (2048, 2048, 12));
    assert_eq!(WriterShape::from_descriptor(NEW).as_ref(), Some(&wanted));
    assert!(WriterShape::from_descriptor("115f1000,c3800000").is_none());

    for (base, descriptor) in [(OLD_BASE, OLD), (NEW_BASE, NEW)] {
        let selector = WriterSelector {
            base: AtomicU64::new(0),
            shape: WriterShape::from_descriptor(OLD),
        };
        assert!(!selector.selected(0));
        assert!(!selector.selected(base));
        assert!(!selector.arm(0x10c1d30000, || WriterShape::from_descriptor(OTHER)));
        assert!(selector.arm(base, || WriterShape::from_descriptor(descriptor)));
        assert!(selector.selected(base));
        assert!(!selector.selected(base + 1));
        assert!(!selector.arm(base + 1, || panic!("a selected base must never be replaced")));
    }

    let pinned = WriterSelector { base: AtomicU64::new(OLD_BASE), shape: None };
    assert!(pinned.selected(OLD_BASE));
    assert!(!pinned.arm(NEW_BASE, || panic!("a pinned selector must skip shape matching")));
    assert!(!pinned.selected(NEW_BASE));
}

#[test]
fn alias_writer_receipts_follow_parked_cells() {
    let base = writer_base("0x1000").unwrap();
    assert_eq!(writer_base("1137..1190"), None);
    assert_eq!(writer_base("0"), None);
    assert!(!writer_event(base, false));

    let key = (base, 1, 0);
    let span = Span { base, lo: 1, hi: 1, first: 0, count: 1 };
    let mut l = WriteLedger::default();
    l.cmd = 13;
    l.record_plane_cover(base, (1, 1), (0, 1), &Must::Whole, true);
    let mut writers = AliasWriters::new(base);
    writers.record(key, l.cmd, span, Must::Whole, false);
    l.cmd = 29;
    l.refuse_span(span);
    writers.refuse(key, l.cmd, span);
    l.alias_writers = Some(Box::new(writers));
    assert!(l.take_rows(base + 1).alias_writers.is_none());

    let parked = l.take_rows(base);
    assert!(l.alias_writers.is_none());
    assert!(!l.refused.contains(&key));
    assert_eq!(parked.alias_writers.as_ref().unwrap().cells[&(1, 0)].refused, Some((29, span)));
    l.put_rows(base, parked);
    assert!(l.refused.contains(&key) && !l.cover_full(&key));
    assert_eq!(l.alias_writers.as_ref().unwrap().cells[&(1, 0)].recorded, Some((13, span, Must::Whole)));
    l.unprove_cell(&key);
    let writers = l.alias_writers.as_mut().unwrap();
    assert!(writers.cells[&(1, 0)].recorded.is_none());
    assert_eq!(writers.cells[&(1, 0)].refused, Some((29, span)));

    for mip in 2..=WRITER_CELLS as u32 + 1 {
        writers.refuse((base, mip, 0), 37, Span { lo: mip, hi: mip, ..span });
    }
    assert_eq!(writers.cells.len(), WRITER_CELLS);
    assert!(writers.dropped);
    assert_eq!(writers.cells[&(1, 0)].refused, Some((29, span)));
}
