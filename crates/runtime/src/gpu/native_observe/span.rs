//! Bounded evidence for the coarse title consumers. Epochs and tickets travel
//! with immutable records so a delayed reader cannot acquire the next window.
use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst},
};

use super::{U, group, upper};

const EVENTS: usize = 12_288;
const SEGMENTS: usize = 16_384;
const OBJECTS: usize = 512;
const ACTORS: usize = 256;
const DEPTH: usize = 8;
const MAX_SPANS: usize = 96;
const MAX_LIST: usize = 32 * 1024;
const NO_SPAN: u8 = 1;
const AMBIGUOUS: u8 = 2;
const LATE_FILL: u8 = 3;
const STALE: u8 = 4;
const UNSEALED: u8 = 5;
const TRANSLATION: u8 = 6;
const LIST: u8 = 7;
const EDITED: u8 = 8;
const CAPACITY: u8 = 9;
const CLOSED: u8 = 1;
const EDIT: u8 = 2;
const COPY: u8 = 3;
const LIST_DEF: u8 = 4;
const GROW: u8 = 5;
const CANDIDATES: u8 = 6;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Resolution {
    pub(crate) family: u8,
    pub(crate) reason: u8,
    pub(crate) activation: u64,
}

impl Resolution {
    pub(crate) const fn missing(reason: u8) -> Self {
        Self {
            family: 0,
            reason,
            activation: 0,
        }
    }
}

fn epoch() -> u32 {
    super::DETAIL_RECORD.load(Acquire)
}
fn ticket(epoch: u32, index: u32) -> u64 {
    u64::from(epoch) << 32 | u64::from(index)
}

struct Record<const N: usize> {
    generation: AtomicU64,
    words: [AtomicU64; N],
}

impl<const N: usize> Record<N> {
    fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            words: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    fn write(&self, id: u64, data: [u64; N]) -> bool {
        let old = self.generation.load(SeqCst);
        if old >= id
            || self
                .generation
                .compare_exchange(old, u64::MAX, SeqCst, Relaxed)
                .is_err()
        {
            return false;
        }
        for (dst, word) in self.words.iter().zip(data) {
            dst.store(word, Relaxed);
        }
        self.generation.store(id, SeqCst);
        true
    }

    fn read(&self, id: u64) -> Option<[u64; N]> {
        if self.generation.load(SeqCst) != id {
            return None;
        }
        let data = std::array::from_fn(|i| self.words[i].load(Relaxed));
        std::sync::atomic::fence(SeqCst);
        (self.generation.load(SeqCst) == id).then_some(data)
    }
}

struct Pool<const N: usize> {
    next: AtomicU64,
    slots: Box<[Record<N>]>,
}

impl<const N: usize> Pool<N> {
    fn new(count: usize) -> Self {
        Self {
            next: AtomicU64::new(0),
            slots: (0..count).map(|_| Record::new()).collect(),
        }
    }
    fn reserve(&self, ep: u32, count: usize) -> Option<u64> {
        if ep == 0 || count == 0 {
            return None;
        }
        for _ in 0..8 {
            let prior = self.next.load(Relaxed);
            let old_ep = (prior >> 32) as u32;
            if old_ep > ep {
                return None;
            }
            let start = if old_ep == ep {
                prior as u32 as usize
            } else {
                0
            };
            let end = start.checked_add(count)?;
            if end > self.slots.len() {
                break;
            }
            if self
                .next
                .compare_exchange(prior, ticket(ep, end as u32), AcqRel, Relaxed)
                .is_ok()
            {
                return Some(ticket(ep, start as u32 + 1));
            }
        }
        lost(ep);
        None
    }
    fn put(&self, id: u64, row: [u64; N]) -> bool {
        let ok = self.slots[(id as u32 - 1) as usize].write(id, row);
        if !ok {
            lost((id >> 32) as u32);
        }
        ok
    }
    fn read(&self, id: u64) -> Option<[u64; N]> {
        self.slots
            .get((id as u32).checked_sub(1)? as usize)?
            .read(id)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct CbKey {
    object: u64,
    construction: u64,
    backing: u64,
}

#[derive(Clone, Copy, Default)]
struct Cursor {
    key: CbKey,
    bottom: u64,
    top: u64,
    up: u64,
    down: u64,
}

#[derive(Clone, Copy, Default)]
struct ObjectData {
    epoch: u32,
    key: CbKey,
    bottom: u64,
    top: u64,
    head: u64,
    open: u32,
    live: bool,
}

struct Object {
    address: AtomicU64,
    state: Record<8>,
    revision: AtomicU64,
}

// A writer claims one revision. Another writer or the sealer can decline
// immediately. Readers touch only atomic scalars.
impl Object {
    fn new() -> Self {
        Self {
            address: AtomicU64::new(0),
            state: Record::new(),
            revision: AtomicU64::new(0),
        }
    }
    fn data(&self, rev: u64) -> Option<ObjectData> {
        if rev == 0 {
            return Some(ObjectData::default());
        }
        let w = self.state.read(rev)?;
        Some(ObjectData {
            epoch: w[0] as u32,
            key: CbKey {
                object: self.address.load(Relaxed),
                construction: w[1],
                backing: w[2],
            },
            bottom: w[3],
            top: w[4],
            head: w[5],
            open: w[6] as u32,
            live: w[7] != 0,
        })
    }
    fn change<R>(&self, ep: u32, f: impl FnOnce(&mut ObjectData) -> R) -> Option<R> {
        let rev = self.revision.load(Acquire);
        if rev & 1 != 0
            || self
                .revision
                .compare_exchange(rev, rev + 1, AcqRel, Relaxed)
                .is_err()
        {
            lost(ep);
            return None;
        }
        let Some(mut data) = self.data(rev) else {
            self.revision.store(rev, Release);
            lost(ep);
            return None;
        };
        let before = (data.epoch, data.key, data.bottom, data.top, data.live);
        if data.epoch > ep {
            self.revision.store(rev, Release);
            return None;
        }
        if data.epoch != ep {
            data = ObjectData {
                epoch: ep,
                key: CbKey {
                    object: self.address.load(Relaxed),
                    ..CbKey::default()
                },
                ..ObjectData::default()
            };
        }
        let value = f(&mut data);
        self.state.put_data(rev + 2, data);
        if before != (data.epoch, data.key, data.bottom, data.top, data.live) {
            STORE.get()?.map_version.fetch_add(1, Release);
        }
        self.revision.store(rev + 2, Release);
        Some(value)
    }
    fn snapshot(&self, ep: u32) -> Option<ObjectData> {
        let rev = self.revision.load(Acquire);
        if rev & 1 != 0 {
            return None;
        }
        let data = self.data(rev)?;
        (self.revision.load(Acquire) == rev && data.epoch == ep).then_some(data)
    }
}

impl Record<8> {
    fn put_data(&self, revision: u64, data: ObjectData) {
        self.write(
            revision,
            [
                u64::from(data.epoch),
                data.key.construction,
                data.key.backing,
                data.bottom,
                data.top,
                data.head,
                u64::from(data.open),
                u64::from(data.live),
            ],
        );
    }
}

#[derive(Clone, Copy, Default)]
struct Activation {
    id: u64,
    parent: u64,
    ctx: u64,
    tag: u64,
    entry: Cursor,
    list_ref: u64,
    family: u8,
    reason: u8,
}

#[derive(Default)]
struct Stack {
    ep: u32,
    depth: usize,
    excess: u32,
    frames: [Activation; DEPTH],
    copy: Option<CopyIntent>,
}

struct Actor {
    // Key is an actual fiber generation or the lifetime ID of a guest pthread.
    token: AtomicU64,
    in_use: AtomicBool,
    stack: UnsafeCell<Stack>,
}
unsafe impl Sync for Actor {}
impl Actor {
    fn new() -> Self {
        Self {
            token: AtomicU64::new(0),
            in_use: AtomicBool::new(false),
            stack: UnsafeCell::new(Stack::default()),
        }
    }
}

struct Store {
    objects: Box<[Object]>,
    actors: Box<[Actor]>,
    events: Pool<13>,
    segments: Pool<4>,
    wild: Pool<2>,
    scratch: Box<[ScratchSlot]>,
    lost: AtomicU64,
    map_version: AtomicU64,
    bad_epoch: AtomicU64,
}
static STORE: OnceLock<Store> = OnceLock::new();

pub(crate) fn initialize() {
    STORE.get_or_init(|| Store {
        objects: (0..OBJECTS).map(|_| Object::new()).collect(),
        actors: (0..ACTORS).map(|_| Actor::new()).collect(),
        events: Pool::new(EVENTS),
        segments: Pool::new(SEGMENTS),
        wild: Pool::new(1024),
        scratch: (0..32).map(|_| ScratchSlot::new()).collect(),
        lost: AtomicU64::new(0),
        map_version: AtomicU64::new(0),
        bad_epoch: AtomicU64::new(0),
    });
}
pub(crate) fn bytes() -> usize {
    STORE.get().map_or(0, |_| {
        std::mem::size_of::<Store>()
            + 1024 * std::mem::size_of::<Record<2>>()
            + 32 * std::mem::size_of::<ScratchSlot>()
            + OBJECTS * std::mem::size_of::<Object>()
            + ACTORS * std::mem::size_of::<Actor>()
            + EVENTS * std::mem::size_of::<Record<13>>()
            + SEGMENTS * std::mem::size_of::<Record<4>>()
    })
}
pub(crate) fn losses() -> u64 {
    STORE.get().map_or(0, |s| s.lost.load(Relaxed))
}
fn lost(ep: u32) {
    if let Some(s) = STORE.get() {
        s.lost.fetch_add(1, Relaxed);
        s.bad_epoch.fetch_max(u64::from(ep), SeqCst);
    }
}
fn object(ep: u32, cb: u64) -> Option<&'static Object> {
    lookup_object(ep, cb, true)
}
fn lookup_object(ep: u32, cb: u64, claim: bool) -> Option<&'static Object> {
    if cb < 0x10000 || cb == U || cb & 7 != 0 {
        return None;
    }
    let s = STORE.get()?;
    let start = (cb ^ (cb >> 17)) as usize >> 3;
    for i in 0..OBJECTS {
        let slot = &s.objects[start.wrapping_add(i) % OBJECTS];
        match slot.address.load(Acquire) {
            t if t == cb => return Some(slot),
            0 if !claim => return None,
            0 => match slot.address.compare_exchange(0, cb, AcqRel, Acquire) {
                Ok(_) => return Some(slot),
                Err(t) if t == cb => return Some(slot),
                _ => {}
            },
            _ => {}
        }
    }
    if claim {
        lost(ep);
    }
    None
}
fn with_actor<R>(ep: u32, f: impl FnOnce(&mut Stack, u64, u64) -> R) -> Option<R> {
    let s = STORE.get()?;
    let (token, writer) = crate::hle::libs::fiber::span_identity()?;
    let start = token.wrapping_mul(0x9e3779b97f4a7c15) as usize;
    for i in 0..ACTORS {
        let a = &s.actors[start.wrapping_add(i) % ACTORS];
        let t = a.token.load(Acquire);
        if t != token && !(t == 0 && a.token.compare_exchange(0, token, AcqRel, Acquire).is_ok()) {
            if a.token.load(Acquire) != token {
                continue;
            }
        }
        if a.in_use.swap(true, Acquire) {
            lost(ep);
            return None;
        }
        let stack = unsafe { &mut *a.stack.get() };
        if stack.ep != ep {
            *stack = Stack {
                ep,
                ..Stack::default()
            };
        }
        let r = f(stack, token, writer);
        a.in_use.store(false, Release);
        return Some(r);
    }
    lost(ep);
    None
}
pub(crate) fn cancel(token: u64) {
    let Some(s) = STORE.get() else { return };
    for a in s.actors.iter() {
        if a.token.load(Acquire) != token {
            continue;
        }
        if a.in_use.swap(true, Acquire) {
            lost(epoch());
            return;
        }
        let stack = unsafe { &mut *a.stack.get() };
        if stack.ep == epoch() && stack.depth != 0 {
            lost(stack.ep);
        }
        *stack = Stack::default();
        a.token.store(0, Release);
        a.in_use.store(false, Release);
        return;
    }
}

fn raw_cursor(cb: u64) -> Option<Cursor> {
    if cb < 0x10000 || cb == U || cb & 7 != 0 {
        return None;
    }
    let w = upper::read::<32>(cb, 0)?;
    let word = |i: usize| u64::from_le_bytes(w[i..i + 8].try_into().unwrap());
    let (bottom, top, up, down) = (word(0), word(8), word(16), word(24));
    (bottom >= 0x10000
        && (bottom | top | up | down) & 3 == 0
        && bottom <= up
        && up <= down
        && down <= top
        && top != U)
        .then_some(Cursor {
            key: CbKey {
                object: cb,
                ..CbKey::default()
            },
            bottom,
            top,
            up,
            down,
        })
}
fn read_cursor(ctx: u64) -> Option<Cursor> {
    if ctx & 7 != 0 {
        return None;
    }
    let encoder = upper::read64(ctx, 0);
    if encoder & 7 != 0 {
        return None;
    }
    let cb = upper::read64(encoder, 0);
    if cb & 7 != 0 {
        return None;
    }
    raw_cursor(cb)
}
pub(crate) fn note_init(cb: u64, begin: u64, end: u64) {
    let ep = epoch();
    if ep == 0 || !super::enabled(group::UPPER) {
        return;
    }
    let Some(o) = object(ep, cb) else { return };
    o.change(ep, |d| {
        if d.open != 0 {
            lost(ep);
        }
        *d = ObjectData {
            epoch: ep,
            key: CbKey { object: cb, construction: upper::serial(), backing: 0 },
            bottom: begin,
            top: end,
            ..ObjectData::default()
        };
    });
}

fn qualify(d: &mut ObjectData, c: &mut Cursor) -> bool {
    if d.key.construction == 0 || (!d.live && d.bottom == c.bottom && d.top == c.top) {
        if d.key.construction == 0 {
            d.key.construction = upper::serial();
        }
        d.key.backing = upper::serial();
        d.live = true;
        d.bottom = c.bottom;
        d.top = c.top;
    }
    if !d.live || d.bottom != c.bottom || d.top != c.top {
        return false;
    }
    c.key = d.key;
    true
}

fn publish(d: &mut ObjectData, data: [u64; 12]) -> u64 {
    let Some(s) = STORE.get() else { return 0 };
    let Some(id) = s.events.reserve(d.epoch, 1) else {
        return 0;
    };
    let mut w = [0; 13];
    w[..12].copy_from_slice(&data);
    w[12] = d.head;
    if s.events.put(id, w) {
        d.head = id;
        id
    } else {
        0
    }
}
fn packed(kind: u8, family: u8, reason: u8) -> u64 {
    u64::from(kind) | (u64::from(family) << 8) | (u64::from(reason) << 16)
}
fn row(
    kind: u8,
    a: Activation,
    d: &ObjectData,
    token: u64,
    writer: u64,
    begin: u64,
    end: u64,
) -> [u64; 12] {
    [
        packed(kind, a.family, a.reason),
        writer,
        token,
        a.id,
        a.parent,
        d.key.object,
        d.key.construction,
        d.key.backing,
        begin,
        end,
        a.tag,
        a.list_ref,
    ]
}

fn evidence(ep: u32, words: [u64; 12]) -> Option<u64> {
    let s = STORE.get()?;
    let id = s.events.reserve(ep, 1)?;
    let mut full = [0; 13];
    full[..12].copy_from_slice(&words);
    s.events.put(id, full).then_some(id)
}
fn block(addr: u64, offset: usize, out: &mut [u8]) -> Option<()> {
    upper::read_into(addr, i64::try_from(offset).ok()?, out)
}
fn word(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}

fn capture_list(ep: u32, a: &Activation, r: &[u64]) -> Option<u64> {
    let mut def = [0; 12];
    def[0] = packed(LIST_DEF, a.family, 0);
    def[3] = a.id;
    if a.family <= 2 {
        let section = r[7];
        let count = usize::try_from(upper::read16(section, 0x64)).ok()?;
        if count > u16::MAX as usize {
            return None;
        }
        def[4] = section;
        def[5] = count as u64;
        if count == 0 {
            return evidence(ep, def);
        }
        let meta = upper::read64(section, 0x50);
        let flags = upper::read64(meta, 0x20);
        let (primary, secondary, draw) = (r[6], r[2], if a.family == 1 { r[2] } else { r[1] });
        let fields = upper::read::<12>(draw, 0x18)?;
        let base = u32::from_le_bytes(fields[..4].try_into().ok()?) as u64;
        let pass = u32::from_le_bytes(fields[8..].try_into().ok()?) & 31;
        def[6] = meta;
        def[7] = primary;
        def[8] = if a.family == 2 { secondary } else { 0 };
        def[9] = u64::from(pass);
        def[10] = base;
        let mut primary_seen = 0u64;
        for group_index in 0..count.div_ceil(64) {
            let n = (count - group_index * 64).min(64);
            let mut left = word(&upper::read::<8>(primary, (group_index * 8) as i64)?);
            let right = if a.family == 2 {
                word(&upper::read::<8>(secondary, (group_index * 8) as i64)?)
            } else {
                u64::MAX
            };
            let tail = u64::MAX >> (64 - n);
            left &= tail;
            let mut selected = left & right;
            if selected != 0 {
                let mut values = [0; 256];
                block(flags, group_index * 256, &mut values[..n * 4])?;
                let mut check = selected;
                while check != 0 {
                    let bit = check.trailing_zeros() as usize;
                    check &= check - 1;
                    let mask = u32::from_le_bytes(values[bit * 4..bit * 4 + 4].try_into().unwrap());
                    if mask & (1 << pass) == 0 {
                        selected &= !(1u64 << bit);
                    }
                }
            }
            let mut mask = [0; 12];
            mask[0] = packed(CANDIDATES, a.family, 0);
            mask[3] = a.id;
            mask[4] = group_index as u64 * 64;
            mask[5] = left;
            mask[6] = right & tail;
            mask[7] = selected;
            mask[8] = if a.family == 2 {
                base.checked_add(primary_seen)?
            } else {
                group_index as u64 * 64
            };
            mask[9] = 20;
            evidence(ep, mask)?;
            primary_seen += u64::from(left.count_ones());
            def[11] += u64::from(selected.count_ones());
        }
    } else {
        let owner = r[6];
        let slot = r[1] as i32;
        let offset = i64::from(slot).checked_mul(40)?.checked_add(0x178)?;
        if slot < 0 {
            return None;
        }
        let range = upper::read::<16>(owner, offset)?;
        let begin = word(&range);
        let end = word(&range[8..]);
        let bytes = usize::try_from(end.checked_sub(begin)?).ok()?;
        if bytes % 32 != 0 || bytes > MAX_LIST || (bytes != 0 && begin & 7 != 0) {
            return None;
        }
        def[4] = owner;
        def[5] = (bytes / 32) as u64;
        def[6] = slot as u64;
        def[7] = begin;
        def[8] = end;
        // Each record's item pointer is one candidate. Preserve groups of six
        // pointers. The second consumer may issue two commands for one item.
        let mut buf = [0; 192];
        for pos in (0..bytes).step_by(192) {
            let n = (bytes - pos).min(buf.len());
            block(begin, pos, &mut buf[..n])?;
            let mut items = [0; 12];
            items[0] = packed(CANDIDATES, a.family, 0);
            items[3] = a.id;
            items[4] = (pos / 32) as u64;
            items[5] = (n / 32) as u64;
            for (i, record) in buf[..n].chunks_exact(32).enumerate() {
                items[6 + i] = word(&record[8..]);
            }
            evidence(ep, items)?;
        }
        if upper::read::<16>(owner, offset)? != range {
            return None;
        }
    }
    evidence(ep, def)
}

fn enter_walk(ep: u32, family: u8, r: &[u64]) {
    let result = with_actor(ep, |stack, _, _| {
        if stack.depth == DEPTH || stack.excess != 0 {
            stack.excess = stack.excess.saturating_add(1);
            lost(ep);
            return;
        }
        let parent = stack.depth.checked_sub(1).map_or(0, |i| stack.frames[i].id);
        let ctx = match family {
            1 => r[1],
            2 => r[8],
            _ => r[2],
        };
        let mut a = Activation {
            id: upper::serial(),
            parent,
            ctx,
            tag: if family <= 2 { r[7] } else { r[6] },
            family,
            ..Activation::default()
        };
        match capture_list(ep, &a, r) {
            Some(id) => a.list_ref = id,
            None => a.reason = LIST,
        }
        let empty = STORE
            .get()
            .and_then(|s| s.events.read(a.list_ref))
            .is_some_and(|def| def[5] == 0);
        if empty {
            stack.frames[stack.depth] = a;
            stack.depth += 1;
            return;
        }
        let found = read_cursor(ctx).and_then(|mut cursor| {
            let o = object(ep, cursor.key.object)?;
            o.change(ep, |d| {
                if !qualify(d, &mut cursor) {
                    return false;
                }
                d.open += 1;
                a.entry = cursor;
                true
            })
        });
        if found != Some(true) {
            a.reason = STALE;
            // A dropped child may have written into its parent's extent.
            for p in &mut stack.frames[..stack.depth] {
                p.reason = STALE;
            }
        }
        stack.frames[stack.depth] = a;
        stack.depth += 1;
    });
    if result.is_none() {
        lost(ep);
    }
}
fn leave_walk(ep: u32, family: u8) {
    let result = with_actor(ep, |stack, token, writer| {
        if stack.excess != 0 {
            stack.excess -= 1;
            return;
        }
        let Some(i) = stack.depth.checked_sub(1) else {
            // The entry can precede reset. This actor owns no open span.
            let mut unmatched = [0; 12];
            unmatched[0] = packed(CLOSED, family, UNSEALED);
            unmatched[1] = writer;
            unmatched[2] = token;
            evidence(ep, unmatched);
            return;
        };
        let mut a = stack.frames[i];
        if a.family != family {
            lost(ep);
            stack.depth = 0;
            return;
        }
        stack.depth = i;
        if a.entry.key.object == 0 {
            let mut w = [0; 12];
            w[0] = packed(CLOSED, family, a.reason);
            w[1] = writer;
            w[2] = token;
            w[3] = a.id;
            w[4] = a.parent;
            w[10] = a.tag;
            w[11] = a.list_ref;
            evidence(ep, w);
            return;
        }
        let current = read_cursor(a.ctx);
        if let Some(o) = object(ep, a.entry.key.object) {
            o.change(ep, |d| {
                d.open = d.open.saturating_sub(1);
                let end = current
                    .filter(|c| {
                        c.key.object == d.key.object
                            && c.bottom == d.bottom
                            && c.top == d.top
                            && c.up >= a.entry.up
                            && a.entry.key == d.key
                    })
                    .map(|c| c.up);
                if end.is_none() {
                    a.reason = STALE;
                    for p in &mut stack.frames[..stack.depth] {
                        p.reason = STALE;
                    }
                }
                let words = row(
                    CLOSED,
                    a,
                    d,
                    token,
                    writer,
                    a.entry.up,
                    end.unwrap_or(d.top.max(a.entry.up)),
                );
                publish(d, words);
            });
        }
    });
    if result.is_none() {
        lost(ep);
    }
}

fn probe_active() -> bool {
    let word = super::probe::entry_word() as *const std::sync::atomic::AtomicU32;
    unsafe { (*word).load(Acquire) & super::probe::ENTRY_ACTIVE != 0 }
}
pub(crate) extern "sysv64" fn coarse(regs: *const u64, slot: u32) {
    if probe_active() {
        super::probe::hit(slot);
        return;
    }
    let ep = epoch();
    if ep == 0 || !super::enabled(group::UPPER) || !(8..16).contains(&slot) {
        return;
    }
    let Some(_guard) = super::pin_detail(ep) else {
        lost(ep);
        return;
    };
    let family = ((slot - 8) / 2 + 1) as u8;
    if slot & 1 == 0 {
        enter_walk(ep, family, unsafe { std::slice::from_raw_parts(regs, 16) })
    } else {
        leave_walk(ep, family)
    }
}

pub(crate) struct Grow {
    ep: u32,
    before: Cursor,
}
pub(crate) fn before_grow(cb: u64) -> Option<Grow> {
    if !super::capture(group::UPPER | group::TRANSLATION) {
        return None;
    }
    Some(Grow {
        ep: epoch(),
        before: raw_cursor(cb)?,
    })
}
pub(crate) fn note_grow(g: Grow, ok: bool) {
    let ep = g.ep;
    let Some(after) = raw_cursor(g.before.key.object) else {
        lost(ep);
        return;
    };
    let Some(o) = object(ep, after.key.object) else {
        return;
    };
    let result = with_actor(ep, |stack, token, writer| {
        o.change(ep, |d| {
            let mut before = g.before;
            if !qualify(d, &mut before) {
                lost(ep);
                return;
            }
            let changed =
                before.bottom != after.bottom || before.top != after.top || before.up != after.up;
            if !changed && ok {
                return;
            }
            let old = d.key;
            for a in &mut stack.frames[..stack.depth] {
                if a.entry.key != old {
                    continue;
                }
                if before.up < a.entry.up {
                    lost(ep);
                    continue;
                }
                let mut segment = *a;
                if !ok {
                    segment.reason = TRANSLATION;
                }
                let w = row(GROW, segment, d, token, writer, a.entry.up, before.up);
                publish(d, w);
            }
            if changed {
                d.key.backing = upper::serial();
                d.bottom = after.bottom;
                d.top = after.top;
                d.head = 0;
            }
            for a in &mut stack.frames[..stack.depth] {
                if a.entry.key != old {
                    continue;
                }
                a.entry = Cursor {
                    key: d.key,
                    ..after
                };
                if !ok {
                    a.reason = TRANSLATION;
                }
            }
        })
    });
    if result.is_none() {
        lost(ep);
    }
}

fn containing(ep: u32, begin: u64, end: u64) -> Option<(&'static Object, ObjectData)> {
    let mut result = None;
    for o in STORE.get()?.objects.iter() {
        let Some(d) = o.snapshot(ep) else { continue };
        if d.live && d.bottom <= begin && end <= d.top {
            if result.is_some() {
                return None;
            }
            result = Some((o, d));
        }
    }
    result
}
pub(crate) fn note_edit(begin: u64, bytes: u64, late: bool) {
    if !super::capture(group::UPPER | group::TRANSLATION) {
        return;
    }
    let ep = epoch();
    let end = if bytes == U {
        begin.checked_add(1)
    } else {
        begin.checked_add(bytes)
    };
    let Some(end) = end.filter(|&v| v > begin) else {
        if bytes != 0 {
            lost(ep);
        }
        return;
    };
    if let Some((o, start)) = containing(ep, begin, end) {
        o.change(ep, |d| {
            if d.key != start.key {
                lost(ep);
                return;
            }
            let mut w = [0; 12];
            w[0] = packed(EDIT, 0, if late { LATE_FILL } else { EDITED });
            w[5] = d.key.object;
            w[6] = d.key.construction;
            w[7] = d.key.backing;
            w[8] = begin;
            w[9] = if bytes == U { d.top } else { end };
            publish(d, w);
        });
    } else {
        // A payload lookup can precede the first observed pass. The address
        // range still shadows any overlapping span in this epoch.
        let mut w = [0; 12];
        w[0] = packed(EDIT, 0, if late { LATE_FILL } else { EDITED });
        w[8] = begin;
        w[9] = if bytes == U { u64::MAX } else { end };
        evidence(ep, w);
        if let Some(s) = STORE.get() {
            if let Some(id) = s.wild.reserve(ep, 1) {
                s.wild.put(id, [w[8], w[9]]);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Lease {
    ep: u32,
    first: u64,
    count: u16,
    begin: u64,
    end: u64,
    reason: u8,
}

impl Lease {
    fn failed(ep: u32, begin: u64, end: u64, reason: u8) -> Self {
        Self {
            ep,
            begin,
            end,
            reason,
            ..Self::default()
        }
    }
    pub(crate) fn resolve(&self, addr: u64, bytes: u64) -> Resolution {
        let Some(end) = addr.checked_add(bytes) else {
            return Resolution::missing(NO_SPAN);
        };
        if bytes == 0 || addr < self.begin || end > self.end || self.ep == 0 {
            return Resolution::missing(NO_SPAN);
        }
        if self.reason != 0 {
            return Resolution::missing(self.reason);
        }
        let Some(s) = STORE.get() else {
            return Resolution::missing(NO_SPAN);
        };
        let mut lo = 0;
        let mut hi = u64::from(self.count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let Some(w) = s.segments.read(self.first + mid) else {
                return Resolution::missing(STALE);
            };
            if addr < w[0] {
                hi = mid;
            } else if addr >= w[1] {
                lo = mid + 1;
            } else {
                if end > w[1] {
                    return Resolution::missing(TRANSLATION);
                }
                return Resolution {
                    family: w[3] as u8,
                    reason: (w[3] >> 8) as u8,
                    activation: w[2],
                };
            }
        }
        Resolution::missing(NO_SPAN)
    }
}

#[derive(Clone, Copy, Default)]
struct Extent {
    start: u64,
    end: u64,
    activation: u64,
    parent: u64,
    family: u8,
    reason: u8,
    kind: u8,
}
fn ancestor(rows: &[Extent], possible: u64, mut child: u64) -> bool {
    for _ in 0..DEPTH {
        if possible == child {
            return true;
        }
        if child == 0 {
            return false;
        }
        let Some(row) = rows
            .iter()
            .find(|r| r.activation == child && r.kind != EDIT)
        else {
            return false;
        };
        child = row.parent;
    }
    false
}
fn choose(rows: &[Extent], start: u64, end: u64) -> Resolution {
    // A copy assigns the destination from the frozen source witness. A
    // competing copy without an ordered final value cannot inherit the pass.
    let covers = |r: &&Extent| r.start <= start && end <= r.end;
    if let Some(edit) = rows.iter().filter(covers).find(|r| r.kind == EDIT) {
        return Resolution::missing(edit.reason);
    }
    let mut copies = rows.iter().filter(covers).filter(|r| r.kind == COPY);
    if let Some(r) = copies.next() {
        if copies.next().is_some() {
            return Resolution::missing(TRANSLATION);
        }
        return Resolution {
            activation: r.activation,
            family: r.family,
            reason: r.reason,
        };
    }
    let mut best: Option<Extent> = None;
    for r in rows.iter().filter(|r| r.start <= start && end <= r.end) {
        if let Some(b) = best {
            if r.activation == b.activation {
                if r.reason != 0 {
                    best = Some(*r);
                }
            } else if ancestor(rows, b.activation, r.activation) {
                best = Some(*r);
            } else if !ancestor(rows, r.activation, b.activation) {
                return Resolution::missing(AMBIGUOUS);
            }
        } else {
            best = Some(*r);
        }
    }
    best.map_or(Resolution::missing(NO_SPAN), |r| Resolution {
        family: r.family,
        activation: r.activation,
        reason: r.reason,
    })
}

struct SealScratch {
    rows: [Extent; MAX_SPANS],
    ends: [u64; MAX_SPANS * 2],
}
struct ScratchSlot {
    busy: AtomicBool,
    data: UnsafeCell<SealScratch>,
}
unsafe impl Sync for ScratchSlot {}
impl ScratchSlot {
    fn new() -> Self {
        Self {
            busy: AtomicBool::new(false),
            data: UnsafeCell::new(SealScratch {
                rows: [Extent::default(); MAX_SPANS],
                ends: [0; MAX_SPANS * 2],
            }),
        }
    }
}
struct ReturnScratch<'a>(&'a AtomicBool);
impl Drop for ReturnScratch<'_> {
    fn drop(&mut self) {
        self.0.store(false, Release);
    }
}

pub(crate) fn seal_submission(begin: u64, bytes: u64) -> Option<Lease> {
    if !super::capture(group::UPPER | group::TRANSLATION) {
        return None;
    }
    let ep = epoch();
    let end = begin.checked_add(bytes)?;
    if ep == 0 || bytes == 0 {
        return None;
    }
    let s = STORE.get()?;
    let fail = |why| Some(Lease::failed(ep, begin, end, why));
    if !super::enabled(group::TRANSLATION) {
        return fail(TRANSLATION);
    }
    let map_version = s.map_version.load(Acquire);
    if s.bad_epoch.load(Acquire) == u64::from(ep) {
        return fail(UNSEALED);
    }
    let mut found = None;
    for o in s.objects.iter() {
        if o.address.load(Relaxed) == 0 {
            continue;
        }
        let v = o.revision.load(Acquire);
        if v & 1 != 0 {
            return fail(UNSEALED);
        }
        if let Some(d) = o.snapshot(ep) {
            if d.bottom < end && begin < d.top {
                // An init for another CB can reuse these bytes before its first live cursor.
                if !d.live {
                    return fail(STALE);
                }
                if found.is_some() || d.bottom > begin || end > d.top {
                    return fail(AMBIGUOUS);
                }
                if d.open != 0 {
                    return fail(UNSEALED);
                }
                found = Some((o, v, d));
            }
        }
        if o.revision.load(Acquire) != v {
            return fail(UNSEALED);
        }
    }
    let Some((o, rev, d)) = found else {
        return fail(NO_SPAN);
    };
    let Some(slot) = s.scratch.iter().find(|scratch| {
        !scratch.busy.load(Relaxed)
            && scratch
                .busy
                .compare_exchange(false, true, Acquire, Relaxed)
                .is_ok()
    }) else {
        lost(ep);
        return fail(CAPACITY);
    };
    let _release = ReturnScratch(&slot.busy);
    let scratch = unsafe { &mut *slot.data.get() };
    let rows = &mut scratch.rows;
    let mut n = 0usize;
    let mut add = |w: [u64; 13]| -> bool {
        let k = w[0] as u8;
        if !matches!(k, CLOSED | EDIT | COPY | GROW) || w[8] >= end || begin >= w[9] || w[9] <= w[8]
        {
            return true;
        }
        if n == MAX_SPANS {
            return false;
        }
        rows[n] = Extent {
            start: w[8].max(begin),
            end: w[9].min(end),
            activation: w[3],
            parent: w[4],
            family: (w[0] >> 8) as u8,
            reason: (w[0] >> 16) as u8,
            kind: k,
        };
        n += 1;
        true
    };
    let mut id = d.head;
    let mut visited = 0;
    while id != 0 {
        if (id >> 32) != u64::from(ep) || visited >= EVENTS {
            return fail(UNSEALED);
        }
        let Some(w) = s.events.read(id) else {
            return fail(UNSEALED);
        };
        if w[5] != d.key.object || w[6] != d.key.construction || w[7] != d.key.backing {
            return fail(STALE);
        }
        if !add(w) {
            lost(ep);
            return fail(CAPACITY);
        }
        id = w[12];
        visited += 1;
    }
    let wild_watermark = s.wild.next.load(Acquire);
    if wild_watermark >> 32 == u64::from(ep) {
        for index in 1..=wild_watermark as u32 {
            let Some(range) = s.wild.read(ticket(ep, index)) else {
                return fail(UNSEALED);
            };
            let mut w = [0; 13];
            w[0] = packed(EDIT, 0, LATE_FILL);
            w[8] = range[0];
            w[9] = range[1];
            if !add(w) {
                lost(ep);
                return fail(CAPACITY);
            }
        }
    }
    if s.wild.next.load(Acquire) != wild_watermark {
        return fail(UNSEALED);
    }
    if s.map_version.load(Acquire) != map_version
        || o.revision.load(Acquire) != rev
        || epoch() != ep
        || s.bad_epoch.load(Acquire) == u64::from(ep)
    {
        return fail(UNSEALED);
    }
    if n == 0 {
        return fail(NO_SPAN);
    }
    let rows = &rows[..n];
    let ends = &mut scratch.ends;
    for (pair, r) in ends.chunks_exact_mut(2).zip(rows) {
        pair[0] = r.start;
        pair[1] = r.end;
    }
    let ends = &mut ends[..2 * n];
    ends.sort_unstable();
    let count = ends.windows(2).filter(|p| p[0] < p[1]).count();
    let Some(first) = s.segments.reserve(ep, count) else {
        return fail(CAPACITY);
    };
    for (i, p) in ends.windows(2).filter(|p| p[0] < p[1]).enumerate() {
        let r = choose(rows, p[0], p[1]);
        if !s.segments.put(
            first + i as u64,
            [
                p[0],
                p[1],
                r.activation,
                u64::from(r.family) | u64::from(r.reason) << 8,
            ],
        ) {
            return fail(CAPACITY);
        }
    }
    Some(Lease {
        ep,
        first,
        count: count as u16,
        begin,
        end,
        reason: 0,
    })
}

#[derive(Clone, Copy, Default)]
struct CopyIntent {
    source: u64,
    bytes: u64,
    cb: u64,
    lease: Option<Lease>,
    source_key: CbKey,
    source_rev: u64,
}
pub(crate) extern "sysv64" fn copy_hook(regs: *const u64, phase: u32) {
    let ep = epoch();
    if ep == 0 {
        return;
    }
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    if phase == 0 {
        // r13 was built from rbp-0x468 at +1d18c9b and passed to the
        // initializer with rbp-0x430 and 0x400 bytes. Consult this exact
        // object before attempting a range seal.
        let intent = r[5].checked_sub(0x468).and_then(|source_cb| {
            let raw = raw_cursor(source_cb)?;
            let source = raw.bottom;
            let bytes = raw.up.checked_sub(source)?;
            let sd = lookup_object(ep, source_cb, false)
                .and_then(|o| o.snapshot(ep).map(|d| (o, d)))
                .filter(|(_, d)| d.live && d.bottom == source && d.top == raw.top);
            let rev = sd.map_or(0, |(o, _)| o.revision.load(Acquire));
            let lease = if sd.is_some_and(|(_, d)| d.head != 0) {
                seal_submission(source, bytes)
            } else {
                None
            };
            let key = sd.map_or_else(
                || CbKey {
                    object: source_cb,
                    construction: upper::serial(),
                    backing: upper::serial(),
                },
                |(_, d)| d.key,
            );
            Some(CopyIntent {
                source,
                bytes,
                cb: r[3],
                lease,
                source_key: key,
                source_rev: rev,
            })
        });
        with_actor(ep, |stack, _, _| {
            if stack.copy.is_some() {
                lost(ep);
            }
            stack.copy = intent;
        });
    } else {
        let dst = r[0];
        let pending = with_actor(ep, |stack, _, _| stack.copy.take()).flatten();
        if dst != 0 {
            if let Some(intent) = pending {
                note_copy(ep, intent, dst);
            } else {
                lost(ep);
            }
        }
    }
}
fn note_copy(ep: u32, intent: CopyIntent, dst: u64) {
    if intent.bytes == 0 {
        return;
    }
    let Some(dst_end) = dst.checked_add(intent.bytes) else {
        lost(ep);
        return;
    };
    let Some(mut raw) = raw_cursor(intent.cb) else {
        lost(ep);
        return;
    };
    let Some(obj) = object(ep, intent.cb) else {
        return;
    };
    let current = lookup_object(ep, intent.source_key.object, false)
        .and_then(|o| o.snapshot(ep).map(|d| (o.revision.load(Acquire), d.key)));
    let verified =
        intent.source_rev != 0 && current == Some((intent.source_rev, intent.source_key));
    obj.change(ep, |d| {
        if !qualify(d, &mut raw) || dst < d.bottom || dst_end > raw.up {
            lost(ep);
            return;
        }
        let mut w = [0; 12];
        w[0] = packed(COPY, 0, TRANSLATION);
        w[5] = d.key.object;
        w[6] = d.key.construction;
        w[7] = d.key.backing;
        w[8] = dst;
        w[9] = dst_end;
        w[10] = intent.source;
        w[11] = intent.source_key.backing;
        let Some(l) = intent
            .lease
            .filter(|l| verified && l.reason == 0 && l.count != 0)
        else {
            publish(d, w);
            return;
        };
        let mut covered = dst;
        for i in 0..u64::from(l.count) {
            let Some(s) = STORE.get().and_then(|s| s.segments.read(l.first + i)) else {
                lost(ep);
                return;
            };
            let Some((start, end)) =
                upper::translate_interval(dst, intent.source, intent.bytes, s[0], s[1])
            else {
                lost(ep);
                return;
            };
            if start > covered {
                let mut gap = w;
                gap[8] = covered;
                gap[9] = start;
                publish(d, gap);
            }
            let mut piece = w;
            piece[0] = packed(COPY, s[3] as u8, (s[3] >> 8) as u8);
            piece[3] = s[2];
            piece[8] = start;
            piece[9] = end;
            if s[2] == 0 {
                piece[0] = packed(COPY, 0, TRANSLATION);
            }
            publish(d, piece);
            covered = end;
        }
        if covered < dst_end {
            w[8] = covered;
            publish(d, w);
        }
    });
}

pub(crate) fn snapshot(ep: u32) -> Vec<[u64; 12]> {
    let Some(s) = STORE.get() else {
        return Vec::new();
    };
    let high = s.events.next.load(Acquire);
    if ep == 0 || high >> 32 != u64::from(ep) {
        return Vec::new();
    }
    (1..=high as u32)
        .map(|i| {
            let Some(full) = s.events.read(ticket(ep, i)) else {
                // Keep ticket -> row position exact even when admission failed.
                let mut gap = [0; 12];
                gap[0] = packed(CLOSED, 0, UNSEALED);
                return gap;
            };
            full[..12].try_into().unwrap()
        })
        .collect()
}

#[cfg(test)]
mod span_tests {
    use super::*;

    fn extent(id: u64, parent: u64, family: u8, start: u64, end: u64) -> Extent {
        Extent {
            activation: id,
            parent,
            family,
            start,
            end,
            kind: CLOSED,
            ..Extent::default()
        }
    }

    #[test]
    fn explicit_child_overrides_parent_and_siblings_remain_ambiguous() {
        let parent = extent(1, 0, 1, 20, 80);
        let child = extent(2, 1, 2, 24, 48);
        assert_eq!(choose(&[parent, child], 24, 48).activation, 2);
        assert_eq!(choose(&[child, parent], 24, 48).activation, 2);
        assert_eq!(choose(&[parent, child], 48, 80).activation, 1);
        let unrelated = extent(3, 0, 3, 24, 48);
        assert_eq!(choose(&[unrelated, parent], 24, 48).reason, AMBIGUOUS);
        let zero = extent(4, 1, 1, 24, 24);
        assert_eq!(choose(&[zero, parent], 24, 28).activation, 1);
    }

    #[test]
    fn late_fill_masks_only_its_overlapping_bytes() {
        let parent = extent(11, 0, 1, 32, 64);
        let fill = Extent {
            kind: EDIT,
            reason: LATE_FILL,
            start: 40,
            end: 44,
            ..Extent::default()
        };
        assert_eq!(choose(&[parent, fill], 40, 44).reason, LATE_FILL);
        assert_eq!(choose(&[parent, fill], 44, 48).activation, 11);
    }

    #[test]
    fn immutable_publication_rejects_wrong_generation_and_late_writer() {
        let p = Pool::<2>::new(2);
        let first = p.reserve(3, 1).unwrap();
        assert!(p.put(first, [1, 2]));
        assert_eq!(p.read(first), Some([1, 2]));
        let next = p.reserve(4, 1).unwrap();
        assert!(p.put(next, [3, 4]));
        assert_eq!(p.read(first), None);
        assert!(!p.slots[0].write(first, [5, 6]));
        assert_eq!(p.read(next), Some([3, 4]));
    }
}
