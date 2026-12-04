//! Sort physical handles and settle records without moving the draw order.

use super::{Memory, Pool, ReadSite, SETTLE_SPAN_BYTES, SETTLE_STACK, argument_words, dword, settle_member};
use super::storage::Accept;
use std::sync::atomic::Ordering::Relaxed;

fn key(access: &Accept<'_>, handle: u32) -> (u64, u32) {
    let member = access.get(handle);
    (member.base.unwrap(), member.offset)
}

fn merge(access: &mut Accept<'_>, mut a: u32, mut b: u32) -> u32 {
    let mut head = 0;
    let mut tail = 0;
    while a != 0 && b != 0 {
        let node = if key(access, a - 1) <= key(access, b - 1) {
            let node = a;
            a = access.link(a - 1);
            node
        } else {
            let node = b;
            b = access.link(b - 1);
            node
        };
        if head == 0 { head = node; } else { access.set_link(tail - 1, node); }
        tail = node;
    }
    let rest = if a != 0 { a } else { b };
    if head == 0 { rest } else { access.set_link(tail - 1, rest); head }
}

#[derive(Clone, Copy)]
enum Order<'a> {
    Stack(&'a [u32]),
    Linked(u32),
}

impl Order<'_> {
    fn next(&mut self, access: &Accept<'_>) -> Option<u32> {
        match self {
            Self::Stack(handles) => {
                let (&first, rest) = handles.split_first()?;
                *handles = rest;
                Some(first)
            }
            Self::Linked(node) => {
                if *node == 0 { return None; }
                let handle = *node - 1;
                *node = access.link(handle);
                Some(handle)
            }
        }
    }
}

pub(super) fn settle_members_profiled(pool: &Pool, access: &mut Accept<'_>, memory: &Memory<'_>, bulk: bool, histogram: bool) {
    let settle = memory.for_site(pool, ReadSite::Settle);
    if !bulk {
        for handle in access.handles() {
            let member = access.get_mut(handle);
            let (base, offset) = (member.base, member.offset);
            settle_member(pool, member, || argument_words(&settle, base, offset));
        }
        return;
    }

    let mut scratch = [0; SETTLE_STACK];
    let mut count = 0;
    let mut heads = [0; usize::BITS as usize];
    let mut small = true;
    for handle in access.handles() {
        let member = access.get(handle);
        if member.record.is_err() || member.base.is_err() {
            let base = member.base;
            settle_member(pool, access.get_mut(handle), || base.map(|_| unreachable!()));
        } else if count < SETTLE_STACK {
            scratch[count] = handle;
            count += 1;
        } else {
            if small {
                scratch.sort_unstable_by_key(|&handle| key(access, handle));
                for pair in scratch.windows(2) { access.set_link(pair[0], pair[1] + 1); }
                access.set_link(scratch[SETTLE_STACK - 1], 0);
                heads[SETTLE_STACK.ilog2() as usize] = scratch[0] + 1;
                small = false;
            }
            access.set_link(handle, 0);
            let mut list = handle + 1;
            for head in &mut heads {
                if *head == 0 { *head = list; break; }
                list = merge(access, std::mem::take(head), list);
            }
        }
    }
    let order = if small {
        let handles = &mut scratch[..count];
        handles.sort_unstable_by_key(|&handle| key(access, handle));
        Order::Stack(handles)
    } else {
        Order::Linked(heads.into_iter().fold(0, |tail, list| merge(access, list, tail)))
    };

    let mut gaps = [0u64; 5];
    if histogram {
        let mut scan = order;
        let mut previous = scan.next(access).map(|handle| key(access, handle));
        while let Some(handle) = scan.next(access) {
            let (base, offset) = key(access, handle);
            if let Some((before, first)) = previous && before == base {
                let bin = match offset - first {
                    0..=1024 => 0, 1025..=4096 => 1, 4097..=8192 => 2, 8193..=16384 => 3, _ => 4,
                };
                gaps[bin] += 1;
            }
            previous = Some((base, offset));
        }
    }

    let mut bytes = [0u8; SETTLE_SPAN_BYTES];
    let mut stats = [0u64; 3];
    let mut high = 0;
    let mut rest = order;
    loop {
        let mut cluster = rest;
        let Some(first) = rest.next(access) else { break; };
        let (base, min) = key(access, first);
        let mut last = min;
        let mut n = 1;
        let mut scan = rest;
        while let Some(handle) = scan.next(access) {
            let (candidate, offset) = key(access, handle);
            if candidate != base || offset - min > 4096 { break; }
            rest = scan;
            last = offset;
            n += 1;
        }
        let len = (last - min) as usize + 20;
        high = high.max(len);
        stats[0] += 1;
        stats[1] += len as u64;
        stats[2] += n as u64;
        let snapshot = if len <= bytes.len() {
            base.checked_add(u64::from(min)).and_then(|at| settle.probe(at, &mut bytes[..len]))
                .map(|()| &bytes[..len])
        } else {
            pool.settle_span_cap.hit();
            None
        };
        for _ in 0..n {
            let handle = cluster.next(access).unwrap();
            let member = access.get_mut(handle);
            let offset = member.offset;
            settle_member(pool, member, || {
                if let Some(data) = snapshot {
                    let at = (offset - min) as usize;
                    Ok(std::array::from_fn(|word| dword(data, at + word * 4)))
                } else { argument_words(&settle, Ok(base), offset) }
            });
        }
    }
    if high > pool.settle_span_cap.peak.load(Relaxed) { pool.settle_span_cap.see(high); }
    for (counter, value) in pool.totals.settle.iter().zip(stats).chain(pool.totals.gaps.iter().zip(gaps)) {
        if value != 0 { counter.fetch_add(value, Relaxed); }
    }
}
