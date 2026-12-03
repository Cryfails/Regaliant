//! Order subscribers. Copy arguments are taken once from the shared hook.

use std::cell::Cell;

use super::super::{order, span};
use order::{Event, Recording, Route};
use super::Loss;
use super::sites::{Abi, Fingerprint, Handler, HookArgs, Site, Sites};

const fn fingerprint(rva: u64, len: usize, hash: u64) -> Fingerprint {
    Fingerprint { rva, len, hash }
}

fn site(code: Fingerprint, handler: fn(&HookArgs<'_>) -> Result<bool, Loss>) -> Site {
    Site { code, handler: Handler::Order(handler), abi: Abi::default(), optional: true }
}

pub(super) fn sites() -> Sites {
    Sites {
        name: "seal_order",
        hooks: vec![
            site(fingerprint(0x911ca9, 6, 0x6b2c1a5679ea6fe8), submit),
            site(fingerprint(0x911daa, 5, 0xac7ce6213b9649a9), submit),
            site(fingerprint(0x915540, 7, 0xa5adcaf9aa8c4f97), submit),
            site(fingerprint(0xa04ed0, 6, 0x82d75a35aabe38aa), fork),
            site(fingerprint(0x913136, 8, 0xa016a33e6632ed6a), finish_copy),
            site(fingerprint(0x91509e, 8, 0x1c0fcaa79b520927), finish_copy),
            site(fingerprint(0x1d18be8, 7, 0xd970d4d86d2035d8), signal),
            site(fingerprint(0x1d18f4a, 5, 0x774c0d22ce956550), stage_acb_signal),
            site(fingerprint(0xada5fa, 8, 0x9c96e69cd575a319), cull),
            site(fingerprint(0xadaaa4, 8, 0xf55836e7f151939f), cull),
        ],
        callers: &[],
    }
}

pub(super) fn copy_sites() -> Sites {
    Sites {
        name: "seal_order",
        hooks: vec![
            Site { optional: false, ..site(fingerprint(0x912e60, 6, 0x82d75a35aabe38aa), copy_entry) },
            Site { optional: false, ..site(fingerprint(0x914e10, 6, 0x82d75a35aabe38aa), copy_entry) },
        ],
        callers: super::bindings::CALLERS,
    }
}

fn copy_entry(args: &HookArgs<'_>) -> Result<bool, Loss> {
    let rsp = args.entry_rsp().ok_or(Loss::Mapping)?;
    let caller = return_site(rsp).ok_or(Loss::Mapping)?;
    let outer = if args.site == 0x912e60 && caller == 0x9131ce {
        return_site(rsp.checked_add(0x20).ok_or(Loss::Mapping)?).ok_or(Loss::Mapping)?
    } else {
        0
    };
    begin_copy(args, caller, outer).ok_or(Loss::Mapping)?;
    Ok(false)
}

pub(super) fn callers(rva: u64) -> &'static [Fingerprint] {
    match rva {
        0x911ca9 => const { &[
            fingerprint(0xa188f0, 0x13, 0xc721451013bd364e),
            fingerprint(0x911c90, 0x35, 0x3b1a3e438b61aebb),
            fingerprint(0x1d09fb0, 0x50, 0xecfdd19c62677054),
        ] },
        0x911daa => const { &[
            fingerprint(0xa18953, 0x19, 0x5b9b639b837170f6),
            fingerprint(0x911d60, 0x62, 0x4a835f61ba3e7fb1),
            fingerprint(0x1d09fb0, 0x50, 0xecfdd19c62677054),
        ] },
        0x915540 => const { &[
            fingerprint(0xa18920, 0x0c, 0xd2cd89470d9e0d3e),
            fingerprint(0x915540, 0x44, 0x250513c641789391),
            fingerprint(0x1d0a090, 0x50, 0x792d6a7cc6c78cd6),
        ] },
        0xa04ed0 => const { &[fingerprint(0xa04ed0, 0x52, 0xb29cec60591f5920)] },
        0x913136 => const { &[
            fingerprint(0x912e60, 0x9e, 0x0101058903d006ec),
            fingerprint(0x913106, 0x38, 0x2e401f4b9ccf78ec),
            fingerprint(0x9131c0, 0x1e, 0x96d554c6c3a081af),
            fingerprint(0xab6a1c, 0x1a, 0x1e08ef0a3c44c029),
        ] },
        0x91509e => const { &[
            fingerprint(0x914e10, 0x48, 0x39a04c00dea3aeb4),
            fingerprint(0x91506c, 0x3a, 0x7274d79c7a148df5),
        ] },
        0x1d18be8 => const { &[
            fingerprint(0x1d18baf, 0x40, 0x54de39b9cdb0b2f5),
            fingerprint(0x912926, 0x27, 0xb9906cd95632225d),
            fingerprint(0x912c42, 0x27, 0xb83120f07060a885),
        ] },
        0x1d18f4a => const { &[
            fingerprint(0xaac918, 0x10, 0x2c8e6e93798a7bb7),
            fingerprint(0x915257, 0x24, 0xd8688adee568f9fe),
            fingerprint(0x1d18f2e, 0x25, 0x8f5aa454218ff527),
        ] },
        0xada5fa => const { &[fingerprint(0xada5b6, 0x44, 0x859f6dab682418b3)] },
        0xadaaa4 => const { &[fingerprint(0xadaa65, 0x3f, 0xc113c354008668d6)] },
        _ => &[],
    }
}

fn return_site(stack: u64) -> Option<u64> {
    order::word(stack)?.checked_sub(crate::jobidle::image_base())
}

fn submit(args: &HookArgs<'_>) -> Result<bool, Loss> {
    let epoch = args.epoch;
    let rbp = args.gpr(5);
    let (route, object, packet, encoder) = match args.site {
        0x911ca9 | 0x911daa => {
            let caller = return_site(rbp.checked_add(8).ok_or(Loss::Mapping)?)
                .ok_or(Loss::Mapping)?;
            let (route, encoder) = match (args.site, caller) {
                (0x911ca9, 0xa18903) => (Route::OrdinaryDcb, args.gpr(7)),
                (0x911daa, 0xa1896c) => (Route::FinalDcb, args.gpr(3)),
                _ => return Ok(false),
            };
            (route, order::word(encoder).ok_or(Loss::Mapping)?, rbp.checked_sub(0x60), encoder)
        }
        _ => {
            let rsp = args.entry_rsp().ok_or(Loss::Mapping)?;
            if return_site(rsp).ok_or(Loss::Mapping)? != 0xa1892c { return Ok(false); }
            (Route::Acb, args.gpr(7), rsp.checked_sub(40), 0)
        }
    };
    let packet = packet.ok_or(Loss::Mapping)?;
    // A rejected attempt is counted by the order book, not a setter loss.
    Ok(order::submit_route(epoch, route, object, packet, encoder).is_some())
}

fn fork(args: &HookArgs<'_>) -> Result<bool, Loss> {
    let flags = args.gpr(1) as u32;
    if flags & 1 != 0 || flags & 2 == 0 { return Ok(false); }
    let context = args.gpr(6);
    let encoder = order::word(context).ok_or(Loss::Mapping)?;
    let object = order::word(encoder).ok_or(Loss::Mapping)?;
    let cursor = order::word(object.checked_add(0x10).ok_or(Loss::Mapping)?)
        .ok_or(Loss::Mapping)?;
    record_site(args.epoch, Event::Fork, object, cursor, 0, args.site,
        [context, encoder, args.gpr(2), u64::from(flags)])
}

#[derive(Clone, Copy)]
struct CopyCall {
    epoch: u64,
    producer: u64,
    bp: u64,
    object: u64,
    generation: u64,
    frame: u32,
    origin: u64,
    caller: u32,
    invocation: u64,
    mapping: u64,
    args: [u64; 4],
}

thread_local! {
    static COPY: Cell<Option<CopyCall>> = const { Cell::new(None) };
}

fn begin_copy(args: &HookArgs<'_>, caller: u64, outer: u64) -> Option<()> {
    let direct = match (args.site, caller) {
        (0x912e60, 0x9131ce) if matches!(outer, 0xa00d70 | 0xa047e3 | 0xab6a36) => outer,
        (0x914e10, 0xaac8e2) | (0x912e60, 0xaad2c2) => caller,
        _ => return Some(()),
    };
    if let Some(stale) = COPY.replace(None).filter(|copy| copy.epoch == args.epoch) {
        order::lose(stale.epoch);
    }
    let bp = args.entry_rsp()?.checked_sub(8)?;
    let caller_frame = if matches!(direct, 0xa00d70 | 0xa047e3) { order::word(args.gpr(5))? } else { args.gpr(5) };
    let caller = if matches!(direct, 0xa00d70 | 0xa047e3) {
        return_site(caller_frame.checked_add(8)?)? as u32
    } else { 0 };
    let object = if args.site == 0x914e10 { args.gpr(7) } else { order::word(args.gpr(7))? };
    let (generation, _, _) = order::generation(args.epoch, object)?;
    let producer = span::producer()?;
    let frame = order::frame()?;
    // Keep both extents as arguments. In particular the clear repeats its
    // five source words over a larger destination.
    let source = args.gpr(1);
    let destination = args.gpr(6);
    let source_words = args.gpr(8) as u32;
    let destination_words = args.gpr(2) as u32;
    if source == 0 || destination == 0 || source_words == 0 || destination_words == 0 {
        return None;
    }
    COPY.set(Some(CopyCall {
        epoch: args.epoch, producer, bp, object, generation, frame, origin: direct, caller, invocation: caller_frame,
        mapping: crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire),
        args: [source, destination, u64::from(source_words), u64::from(destination_words)],
    }));
    Some(())
}

fn finish_copy(args: &HookArgs<'_>) -> Result<bool, Loss> {
    let Some(copy) = COPY.get().filter(|copy| copy.epoch == args.epoch && copy.bp == args.gpr(5)) else {
        return Ok(false);
    };
    COPY.set(None);
    let object = if args.site == 0x913136 { args.gpr(14) } else { args.gpr(3) };
    let cursor = args.gpr(0);
    if object != copy.object || span::producer() != Some(copy.producer) || cursor == 0
        || order::generation(copy.epoch, object).map(|(id, _, _)| id) != Some(copy.generation)
    {
        return Err(Loss::Generation);
    }
    let event = if copy.origin == 0xab6a36 { Event::Clear } else { Event::Copy };
    order::record(Recording {
        epoch: copy.epoch, object, generation: copy.generation, producer: copy.producer,
        frame: copy.frame, invocation: if event == Event::Clear { copy.mapping } else { copy.invocation }, event, cursor, site: copy.origin, caller: copy.caller, args: copy.args,
    }, 20).ok_or(Loss::Full)?;
    Ok(true)
}

// The ACB material helper uses the returned WRITE_DATA position, not
// the earlier event position returned from the enclosing release helper.
fn signal(args: &HookArgs<'_>) -> Result<bool, Loss> {
    let rbp = args.gpr(5);
    let caller = return_site(rbp.checked_add(8).ok_or(Loss::Mapping)?).ok_or(Loss::Mapping)?;
    if !matches!(caller, 0x91294d | 0x912c69) { return Ok(false); }
    let object = args.gpr(12);
    let label = order::word(rbp.checked_sub(0x60).ok_or(Loss::Mapping)?).ok_or(Loss::Mapping)?;
    let value = order::word(rbp.checked_sub(0x38).ok_or(Loss::Mapping)?).ok_or(Loss::Mapping)?;
    if label == 0 || label & 7 != 0 || args.gpr(0) == 0 { return Err(Loss::Mapping); }
    record_site(args.epoch, Event::Signal, object, args.gpr(0), 24, args.site,
        [label, value, u64::MAX, 8])
}

#[derive(Clone, Copy)]
struct AcbSignal {
    epoch: u64,
    object: u64,
    generation: u64,
    producer: u64,
    label: u64,
    data: u64,
    value: u64,
}

thread_local! {
    static ACB_SIGNAL: Cell<Option<AcbSignal>> = const { Cell::new(None) };
}

fn stage_acb_signal(args: &HookArgs<'_>) -> Result<bool, Loss> {
    ACB_SIGNAL.set(None);
    // The epilogue at +1d18f53 is also reached without this WRITE_DATA.
    // Keep the original call/return and finish from the actual packet emit.
    let rbp = args.gpr(5);
    if return_site(rbp.checked_add(8).ok_or(Loss::Mapping)?) != Some(0x91527b) {
        return Ok(false);
    }
    let parent = order::word(rbp).ok_or(Loss::Mapping)?;
    if return_site(parent.checked_add(8).ok_or(Loss::Mapping)?) != Some(0xaac928) {
        return Ok(false);
    }
    let object = args.gpr(7);
    let label = args.gpr(1);
    let data = rbp.checked_sub(0x38).ok_or(Loss::Mapping)?;
    if label == 0 || label & 7 != 0 || args.gpr(8) != data || args.gpr(9) != 2 {
        return Err(Loss::Mapping);
    }
    let (generation, _, _) = order::generation(args.epoch, object).ok_or(Loss::Generation)?;
    let producer = span::producer().ok_or(Loss::MissedObservation)?;
    let value = order::word(data).ok_or(Loss::Mapping)?;
    ACB_SIGNAL.set(Some(AcbSignal { epoch: args.epoch, object, generation, producer, label, data, value }));
    Ok(true)
}

pub(crate) fn finish_acb_signal(object: u64, label: u64, data: u64, words: u32, packet: u64) {
    let epoch = order::epoch();
    if epoch == 0 { return; }
    let Some(signal) = ACB_SIGNAL.take().filter(|stamp| stamp.epoch == epoch) else { return; };
    let _cost = super::super::cost::reader::PhaseTimer::start(super::super::cost::reader::Phase::OrderImport, epoch);
    if (object, label, data, words) != (signal.object, signal.label, signal.data, 2)
        || packet == 0 || span::producer() != Some(signal.producer)
        || order::generation(epoch, object).map(|(id, _, _)| id) != Some(signal.generation)
        || record_site(epoch, Event::Signal, object, packet, 24, 0x1d18f4f,
            [label, signal.value, u64::MAX, 8]).is_err()
    {
        order::lose(epoch);
    }
}

fn cull(args: &HookArgs<'_>) -> Result<bool, Loss> {
    let object = if args.site == 0xada5fa { args.gpr(13) } else { args.gpr(12) };
    let stamp = if super::cull::armed(args.epoch) {
        let root = args.gpr(5).checked_sub(0x38).and_then(order::word);
        let producer = span::producer();
        root.zip(producer).and_then(|(root, producer)| {
            let destination = super::cull::take_dispatch(args.epoch, args.site, producer, args.gpr(5), root)?;
            Some([destination.args, destination.indices, destination.mapping, root])
        }).unwrap_or_default()
    } else {
        [0; 4]
    };
    record_site(args.epoch, Event::Dispatch, object, args.gpr(0), 20, args.site, stamp)
}

fn record_site(epoch: u64, event: Event, object: u64, cursor: u64, width: u32, site: u64, args: [u64; 4]) -> Result<bool, Loss> {
    let (generation, _, _) = order::generation(epoch, object).ok_or(Loss::Generation)?;
    let producer = span::producer().ok_or(Loss::MissedObservation)?;
    let frame = order::frame().ok_or(Loss::Mapping)?;
    order::record(Recording {
        epoch, event, object, generation, producer, frame, invocation: 0, cursor, site, caller: 0, args,
    }, width).ok_or(Loss::Full)?;
    Ok(true)
}
