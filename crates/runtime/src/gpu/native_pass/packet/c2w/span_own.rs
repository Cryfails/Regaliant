//! The own-packet span's lists for the close (CHECK-SPAN-OWN fixes 1, 3 and 4): which packets of the part's span the
//! pass itself owns (its member draws, its register-pair loads, its clear fill), built from the dp record only when the
//! record is clean, with every owned packet and every owned pair table inside the record's protected words, and the
//! per-member proof that streamout and the stage modes are off. Nothing here is a guess: a value that no protected
//! record word proves is `slot_streamout_unproven`, a packet or table outside the protected words is `own_unprotected`,
//! a vetoed record is refused by the veto's own name.
//!
//! The lists go to R-RES's own-packet span rule (`Span::Own`, `OwnPacket`/`OwnRole`): the close maps each entry with
//! `OwnPacket::rres`. A member carries R-RES's `MemberProof` when all four registers are proven (else none); a pair load is
//! a `PairLoad`; a fill carries its `writes`, from the write facts of the fill's own dispatch (the dp record keeps the
//! dispatch's `DrawKey`, `Record::dispatch_key`) and R-RES's `fill_writes` over the target's planes. A fill whose facts
//! cannot be read is `fill_writes_unread`. The local refusals stay in front of the rule's own (`end.streamout`
//! refuses for every member of the record, with or without a copied range).
//! native: every compared value is a word read from the dp record's protected copy (the command words and the pair
//! tables copied at the bind); the fill's writes are the pinned provider's facts for that exact key.
#![allow(dead_code)]

use crate::gpu::exec::settled::{self, GuestRange, MemberProof, SpanPacket};
use crate::gpu::native_pass::clip::stamp::reach::{DrawKey, DrawWrites, WriteFacts};
use crate::gpu::native_pass::packet::depth_pass::{self as dp, STAGE_REGS};
use crate::hle::libs::agc::pm4_hdr;
use crate::hle::libs::agc_cmd::op;

use super::close_resolver::STREAMOUT_UNPROVEN as UNPROVEN;

/// A member draw has streamout on (a proven value of 0x2e5 or 0x2e6 that is not 0): a draw that writes guest memory.
pub(in crate::gpu) const OWN_STREAMOUT: &str = "own_streamout";
/// A member draw has a stage mode on (a proven 0x290 or 0x2d5 value outside the one allowed bit).
pub(in crate::gpu) const OWN_STAGES: &str = "own_stages";
/// An owned packet or an owned pair table is not inside the record's protected words (or the listed packet is not the
/// protected copy's). A refusal local to the C2-W resolver path, like `slot_streamout_unproven`.
pub(in crate::gpu) const OWN_UNPROTECTED: &str = "own_unprotected";

/// The fill dispatch's write facts cannot be read: the dp record holds no key for it, or the pinned provider has no
/// confirmed facts for that key and epoch (or its binding range is unproven). A refusal local to the C2-W resolver path.
pub(in crate::gpu) const FILL_WRITES_UNREAD: &str = "fill_writes_unread";

/// The one bit of 0x2d5 a member may have set (the shader-stage word's 1 << 23).
const STAGE_ALLOWED: u32 = 1 << 23;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum OwnRole {
    /// A member draw. `off` is the proof that streamout and the stage modes are off at this draw (the registers'
    /// protected values, pair loads included), or the name of what is missing or on. `proof`: the four register values
    /// R-RES's rule compares, present only when all four are proven record words.
    Member { off: Result<(), &'static str>, proof: Option<MemberProof> },
    /// A context register-pair load of the pass (LOAD_CONTEXT_REG_INDEX); its table is protected.
    PairLoad,
    /// A clear fill dispatch and the guest ranges its own write facts say it writes (inside the target's planes).
    Fill { writes: Vec<GuestRange> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct OwnPacket {
    pub at: u64,
    pub role: OwnRole,
}

impl OwnPacket {
    /// The entry as R-RES's own-packet rule takes it (the fill's writes borrowed).
    pub(in crate::gpu) fn rres(&self) -> settled::OwnPacket<'_> {
        let role = match &self.role {
            OwnRole::Member { proof, .. } => settled::OwnRole::Member { proof: *proof },
            OwnRole::PairLoad => settled::OwnRole::PairLoad,
            OwnRole::Fill { writes } => settled::OwnRole::Fill { writes },
        };
        settled::OwnPacket { at: self.at, role }
    }
}

/// The own list of one span and the streamout proof over all its members.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct OwnSpan {
    /// The owned packets inside the span, strictly increasing by address.
    pub own: Vec<OwnPacket>,
    /// Ok only when every member's registers are proven off. Err: `slot_streamout_unproven` while any member's value
    /// cannot be proven, else the name of the first value that is on.
    pub streamout: Result<(), &'static str>,
}

impl OwnSpan {
    /// Nothing listed, nothing proven.
    pub(in crate::gpu) fn unproven() -> Self {
        Self { own: Vec::new(), streamout: Err(UNPROVEN) }
    }
}

/// Fix 3: the record's vetoes. `terminal_veto` and every member's `Draw.veto` must be Ok before any list is built; else
/// the veto's own name (`clip_stamp_writes_unknown` until D154), never a wrapper name.
pub(in crate::gpu) fn gate(record: &dp::Record) -> Result<(), &'static str> {
    record.terminal_veto().map_err(dp::Refusal::name)?;
    for draw in record.pass_draws() { draw.veto.map_err(dp::Refusal::name)?; }
    Ok(())
}

/// The value of a record word, proven: the word sits in protected storage with a generation, and the protected copy
/// holds that value at its address.
pub(super) fn proven(record: &dp::Record, word: &dp::Word) -> Option<u32> {
    let storage = record.word_storage(word)?;
    if record.generation(storage) == 0 { return None; }
    let held = record.protected().get(storage)?.get(word.address, 1)?;
    (held == [word.value]).then_some(word.value)
}

/// The four registers' values at one member draw, each one a proven record word (set by a SET_CONTEXT_REG packet or a
/// pair load). None: a value no protected record word proves.
pub(super) fn member_proof(record: &dp::Record, draw: &dp::Draw) -> Option<MemberProof> {
    let mut values = [0u32; 4];
    for (value, (_, word)) in values.iter_mut().zip(draw.stage()) {
        *value = word.as_ref().ok().and_then(|word| proven(record, word))?;
    }
    debug_assert_eq!(STAGE_REGS, [0x2e5, 0x2e6, 0x290, 0x2d5]);
    let [so_2e5, so_2e6, stage_290, stage_2d5] = values;
    Some(MemberProof { so_2e5, so_2e6, stage_290, stage_2d5 })
}

/// The proof that streamout and the stage modes are off at one member draw: all four values proven, else
/// `slot_streamout_unproven`; then 0x2e5 and 0x2e6 must be 0 (`own_streamout`), and 0x290 and 0x2d5 (but for one bit)
/// must be 0 (`own_stages`).
pub(super) fn member_off(proof: Option<MemberProof>) -> Result<(), &'static str> {
    let MemberProof { so_2e5, so_2e6, stage_290, stage_2d5 } = proof.ok_or(UNPROVEN)?;
    if so_2e5 != 0 || so_2e6 != 0 { return Err(OWN_STREAMOUT); }
    if stage_290 != 0 || stage_2d5 & !STAGE_ALLOWED != 0 { return Err(OWN_STAGES); }
    Ok(())
}

/// The listed packet is inside the record's protected words, in full, and equals the protected copy (header and the
/// first two payload dwords, as the scan lists them). A packet that is not is not the one the record proved.
fn packet_protected(record: &dp::Record, p: &SpanPacket) -> bool {
    let dwords = if p.header >> 30 == 3 { ((p.header >> 16) & 0x3fff) as usize + 2 } else { 1 };
    record.protected().iter().find_map(|words| words.get(p.at, dwords)).is_some_and(|held| {
        held[0] == p.header && held.get(1).copied().unwrap_or(0) == p.first && held.get(2).copied().unwrap_or(0) == p.second
    })
}

/// Fix 4: a pair load's whole table (`8 * count` bytes from its address) is inside one protected range.
fn table_protected(record: &dp::Record, block: &dp::Block) -> bool {
    let words = 2 * block.header[3] as usize;
    record.protected().iter().any(|held| held.get(block.table, words).is_some())
}

/// The own list of `span` (the packets from the part's open to its last member, in the scan's order) and the streamout
/// proof. Fix 3 first (`gate`); then each owned packet found in the span, in the record's three lists (member draws,
/// context pair loads, clear fills), is checked inside the protected words (fix 4: `own_unprotected`); a pair load's table
/// too. An owned packet the span does not list is not owned (it keeps its ordinary class in the settle). An empty span
/// lists nothing and proves nothing. `fill_writes` gives the write set of a listed fill dispatch from its own key
/// (`fill_writes_unread` when it cannot); a fill the record holds no key for is `fill_writes_unread` too.
pub(in crate::gpu) fn own_span(
    record: &dp::Record, span: &[SpanPacket], fill_writes: &dyn Fn(&DrawKey) -> Result<Vec<GuestRange>, &'static str>,
) -> Result<OwnSpan, &'static str> {
    gate(record)?;
    if span.is_empty() { return Ok(OwnSpan::unproven()); }
    let listed = |at: u64| span.iter().find(|p| p.at == at);
    let mut own = Vec::new();
    // The streamout proof covers every draw of the record, listed or not: a member the span does not list is no proof.
    let (mut streamout, mut members) = (Ok(()), 0);
    for draw in record.pass_draws() {
        let proof = member_proof(record, draw);
        let off = member_off(proof);
        members += 1;
        match (streamout, off) {
            // An unproven member outranks one that is on: the proof is missing, not refuted.
            (Err(UNPROVEN), _) | (Ok(()), Ok(())) | (Err(_), Ok(())) => {}
            (_, Err(UNPROVEN)) => streamout = Err(UNPROVEN),
            (Ok(()), Err(on)) => streamout = Err(on),
            (Err(_), Err(_)) => {}
        }
        let Some(p) = listed(draw.at.packet) else { continue };
        if !packet_protected(record, p) { return Err(OWN_UNPROTECTED); }
        own.push(OwnPacket { at: p.at, role: OwnRole::Member { off, proof } });
    }
    if members == 0 { streamout = Err(UNPROVEN); }
    let load = pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false);
    for block in record.blocks().iter().filter(|block| block.header[0] == load) {
        let Some(p) = listed(block.command.packet) else { continue };
        if !packet_protected(record, p) || !table_protected(record, block) { return Err(OWN_UNPROTECTED); }
        own.push(OwnPacket { at: p.at, role: OwnRole::PairLoad });
    }
    for at in record.clear() {
        let Some(p) = listed(at.packet) else { continue };
        if !packet_protected(record, p) { return Err(OWN_UNPROTECTED); }
        let key = record.dispatch_key(*at).ok_or(FILL_WRITES_UNREAD)?;
        own.push(OwnPacket { at: p.at, role: OwnRole::Fill { writes: fill_writes(&key)? } });
    }
    own.sort_unstable_by_key(|packet| packet.at);
    Ok(OwnSpan { own, streamout })
}

/// The write set of a fill dispatch from a facts source: the facts of that exact key in the source's current epoch
/// (read again after, so a source that moved is refused), then R-RES's `fill_writes` over `planes` (the pass's target
/// planes). `fill_writes_unread` when the source has no confirmed facts or moved; R-RES's own name when the facts
/// are unsafe (`rres_settle_own_fill_unproven`: a raw-address store or a binding with no range; `..._overlap`: a range
/// outside the planes).
pub(in crate::gpu) fn fill_writes_from(source: &dyn WriteFacts, key: &DrawKey, planes: &[GuestRange]) -> Result<Vec<GuestRange>, &'static str> {
    let epoch = source.epoch();
    let mut facts = DrawWrites::default();
    source.fill_checked(key, epoch, &mut facts).map_err(|_| FILL_WRITES_UNREAD)?;
    if source.epoch() != epoch { return Err(FILL_WRITES_UNREAD); }
    crate::gpu::native_pass::rres_settle::fill_writes(&facts, planes)
}

/// `fill_writes_from` the armed key-map window's provider (`keymap::pin_facts`, not waiting for its lock). No window, no
/// provider of the stamp's epoch, or a busy lock: `fill_writes_unread`.
pub(in crate::gpu) fn fill_writes_live(key: &DrawKey, planes: &[GuestRange]) -> Result<Vec<GuestRange>, &'static str> {
    use crate::gpu::native_pass::{clip::stamp, packet::keymap::{self, PinFacts}};
    match keymap::pin_facts(stamp::epoch(), false) {
        PinFacts::Source(source) => fill_writes_from(&*source, key, planes),
        PinFacts::NoWindow | PinFacts::Refused | PinFacts::Busy => Err(FILL_WRITES_UNREAD),
    }
}

/// The register-writing packets of a listed span that the settle's `Packets` rule refuses as writers (`in_span_writer`):
/// (SET packets, LOAD packets). A SET_CONTEXT_REG, SET_SH_REG or SET_UCONFIG_REG packet is clean only after a clean
/// CONTEXT_CONTROL whose second payload dword is 0x80000000 (shadowing off) came earlier in the span; every other SET
/// form, and every LOAD form, is a writer there. The shadow state starts false at the span's open. A mirror of the rule
/// for counting only: it decides nothing.
pub(in crate::gpu) fn span_register_writers(span: &[SpanPacket]) -> (u64, u64) {
    const SHADOW_DISABLE: u32 = 0x8000_0000;
    let (mut sets, mut loads) = (0u64, 0u64);
    let mut shadow_off = false;
    for p in span {
        if p.header >> 30 != 3 { continue; }
        let count = (p.header >> 16) & 0x3fff;
        let plain = p.header & 1 == 0 && count != 0x3fff;
        match (p.header >> 8) & 0xff {
            op::CONTEXT_CONTROL if plain && count >= 1 && p.second == SHADOW_DISABLE => shadow_off = true,
            op::SET_CONTEXT_REG | op::SET_SH_REG | op::SET_UCONFIG_REG => if !(plain && shadow_off) { sets += 1 },
            op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG_INDEX | op::SET_UCONFIG_REG_INDEX => sets += 1,
            op::LOAD_CONTEXT_REG_INDEX | op::LOAD_SH_REG_INDEX | op::LOAD_UCONFIG_REG | op::LOAD_SH_REG | op::LOAD_CONTEXT_REG => loads += 1,
            _ => {}
        }
    }
    (sets, loads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::packet::depth_pass::tests::{SpotShape, spot_fixture};

    const OFF_PAIRS: [[u32; 2]; 2] = [[0x2e5, 0], [0x2e6, 0]];
    const OFF_SETS: [[u32; 2]; 2] = [[0x290, 0], [0x2d5, 1 << 23]];

    /// Every one of the four registers proven off (two from the pair load, two from sets).
    fn off() -> SpotShape<'static> { SpotShape { pair_regs: &OFF_PAIRS, set_regs: &OFF_SETS, ..Default::default() } }

    /// The four registers' values of `off()`: the proof a clean member carries.
    const OFF_PROOF: MemberProof = MemberProof { so_2e5: 0, so_2e6: 0, stage_290: 0, stage_2d5: 1 << 23 };

    fn member(at: u64, off: Result<(), &'static str>, proof: Option<MemberProof>) -> OwnPacket { OwnPacket { at, role: OwnRole::Member { off, proof } } }

    const FILL_WRITES: [GuestRange; 1] = [(0x9000, 16)];

    /// A fill source that proves the fill writes `FILL_WRITES`.
    fn fills(_: &DrawKey) -> Result<Vec<GuestRange>, &'static str> { Ok(FILL_WRITES.to_vec()) }

    #[test]
    fn the_own_list_is_the_load_the_fill_and_the_draw_in_address_order_with_streamout_proven_off() {
        let f = spot_fixture(SpotShape { fill: true, ..off() });
        let span = own_span(&f.record, &f.packets, &fills).unwrap();
        // (The sets and the clip are no owned packets.)
        assert_eq!(span.own, [OwnPacket { at: f.load, role: OwnRole::PairLoad },
            OwnPacket { at: f.fill.unwrap(), role: OwnRole::Fill { writes: FILL_WRITES.to_vec() } },
            member(f.draws[0], Ok(()), Some(OFF_PROOF))]);
        assert_eq!(span.streamout, Ok(()));
        // No fill: no fill entry, and the fill source is never asked. One bit of 0x2d5 (the 1 << 23) is allowed, and it is
        // the only one.
        let f = spot_fixture(off());
        let span = own_span(&f.record, &f.packets, &|_| panic!("no fill")).unwrap();
        assert_eq!(span.own.iter().map(|p| p.role.clone()).collect::<Vec<_>>(),
            [OwnRole::PairLoad, OwnRole::Member { off: Ok(()), proof: Some(OFF_PROOF) }]);
    }

    #[test]
    fn a_register_no_record_word_proves_keeps_the_streamout_refusal() {
        // 0x290 and 0x2d5 were never set: unproven, not assumed off. The own list is still built.
        let f = spot_fixture(SpotShape { pair_regs: &OFF_PAIRS, ..Default::default() });
        let span = own_span(&f.record, &f.packets, &fills).unwrap();
        assert_eq!(span.streamout, Err("slot_streamout_unproven"));
        // No proof is handed to R-RES's rule: it is None, never a guess from the registers that were proven.
        assert_eq!(span.own[1], member(f.draws[0], Err("slot_streamout_unproven"), None));
        // Nothing set at all, and a context clear after the sets: the same.
        let f = spot_fixture(SpotShape::default());
        assert_eq!(own_span(&f.record, &f.packets, &fills).unwrap().streamout, Err("slot_streamout_unproven"));
        let f = spot_fixture(SpotShape { reset: true, ..off() });
        assert_eq!(own_span(&f.record, &f.packets, &fills).unwrap().streamout, Err("slot_streamout_unproven"));
        // No span, no members: nothing is proven.
        assert_eq!(own_span(&f.record, &[], &fills).unwrap(), OwnSpan::unproven());
    }

    #[test]
    fn a_proven_value_that_is_on_is_named_streamout_or_stages() {
        let shape = |sets: &'static [[u32; 2]], pairs: &'static [[u32; 2]]| SpotShape { pair_regs: pairs, set_regs: sets, ..Default::default() };
        let streamout = |f: &crate::gpu::native_pass::packet::depth_pass::tests::SpotFixture| own_span(&f.record, &f.packets, &fills).unwrap().streamout;
        // 0x2e5 or 0x2e6 not 0 (from the pair load): own_streamout.
        for pairs in [&[[0x2e5, 1], [0x2e6, 0]], &[[0x2e5, 0], [0x2e6, 4]]] {
            assert_eq!(streamout(&spot_fixture(shape(&OFF_SETS, pairs))), Err("own_streamout"));
        }
        // 0x290 not 0, or 0x2d5 with a bit other than 1 << 23: own_stages.
        for sets in [&[[0x290, 1], [0x2d5, 1 << 23]], &[[0x290, 0], [0x2d5, 1 << 22]], &[[0x290, 0], [0x2d5, (1 << 23) | 1]]] {
            assert_eq!(streamout(&spot_fixture(shape(sets, &OFF_PAIRS))), Err("own_stages"));
        }
        // Both: streamout is named first.
        assert_eq!(streamout(&spot_fixture(shape(&[[0x290, 1], [0x2d5, 0]], &[[0x2e5, 1], [0x2e6, 0]]))), Err("own_streamout"));
        // A later set turns it off for the later draw only: the first draw's value stands for the first draw.
        let f = spot_fixture(SpotShape { second: Some(&[[0x2e5, 0]]), pair_regs: &[[0x2e5, 1], [0x2e6, 0]], set_regs: &OFF_SETS, ..Default::default() });
        let span = own_span(&f.record, &f.packets, &fills).unwrap();
        // The proof is the values the draw saw, the first with streamout on and the second with it set off again.
        let proofs: Vec<_> = span.own.iter().filter_map(|p| match &p.role { OwnRole::Member { off, proof } => Some((*off, *proof)), _ => None }).collect();
        assert_eq!(proofs, [(Err("own_streamout"), Some(MemberProof { so_2e5: 1, ..OFF_PROOF })), (Ok(()), Some(OFF_PROOF))]);
        assert_eq!(span.streamout, Err("own_streamout"));
    }

    #[test]
    fn an_unproven_member_outranks_one_that_is_on_and_every_record_draw_counts_even_when_unlisted() {
        // The first draw has no 0x2d5 (unproven); the second has it and streamout on.
        let f = spot_fixture(SpotShape { pair_regs: &OFF_PAIRS, set_regs: &[[0x290, 0]], second: Some(&[[0x2d5, 0], [0x2e5, 1]]), ..Default::default() });
        assert_eq!(own_span(&f.record, &f.packets, &fills).unwrap().streamout, Err("slot_streamout_unproven"));
        // A span that stops before the second (proven) draw still counts its stage registers: the first draw is not listed
        // and its on-value is the proof's refusal.
        let f = spot_fixture(SpotShape { pair_regs: &[[0x2e5, 1], [0x2e6, 0]], set_regs: &OFF_SETS, ..Default::default() });
        let span = own_span(&f.record, &f.packets[..2], &fills).unwrap();
        assert_eq!(span.own.iter().map(|p| p.role.clone()).collect::<Vec<_>>(), [OwnRole::PairLoad]);
        assert_eq!(span.streamout, Err("own_streamout"));
    }

    #[test]
    fn fix3_a_vetoed_record_builds_no_list_and_refuses_by_the_veto_name() {
        let f = spot_fixture(SpotShape { veto: true, ..off() });
        assert_eq!(f.record.terminal_veto(), Err(dp::Refusal::WritesUnknown));
        assert!(f.record.pass_draws().all(|draw| draw.veto.is_err()));
        assert_eq!(gate(&f.record), Err("clip_stamp_writes_unknown"));
        assert_eq!(own_span(&f.record, &f.packets, &fills), Err("clip_stamp_writes_unknown"));
        // The clean record passes the gate.
        let f = spot_fixture(off());
        assert_eq!(gate(&f.record), Ok(()));
    }

    #[test]
    fn fix4_an_owned_packet_or_table_outside_the_protected_words_is_own_unprotected() {
        // The pair table's copy is not protected: the load's table is outside.
        let mut f = spot_fixture(off());
        f.record.keep_protected(1);
        assert_eq!(own_span(&f.record, &f.packets, &fills), Err("own_unprotected"));
        // Nothing protected: the packets themselves are.
        f.record.keep_protected(0);
        assert_eq!(own_span(&f.record, &f.packets, &fills), Err("own_unprotected"));
        // The listed packet is not the protected one (a word the scan read differs): not the packet the record proved.
        let mut f = spot_fixture(off());
        let draw = f.draws[0];
        f.packets.iter_mut().find(|p| p.at == draw).unwrap().first ^= 1;
        assert_eq!(own_span(&f.record, &f.packets, &fills), Err("own_unprotected"));
        // A header that claims more words than the protected range holds (the extent must fit in full).
        let mut f = spot_fixture(off());
        f.packets.iter_mut().find(|p| p.at == draw).unwrap().header |= 0x3000 << 16;
        assert_eq!(own_span(&f.record, &f.packets, &fills), Err("own_unprotected"));
        // A packet the span does not list is not owned and is not checked.
        let mut f = spot_fixture(off());
        f.record.keep_protected(1);
        assert_eq!(own_span(&f.record, &f.packets[2..], &fills).unwrap().own, [member(f.draws[0], Err("slot_streamout_unproven"), None)]);
    }

    #[test]
    fn the_fill_is_asked_for_by_the_key_the_record_kept_and_its_refusal_refuses_the_span() {
        let f = spot_fixture(SpotShape { fill: true, ..off() });
        let fill = *f.record.clear().first().unwrap();
        let asked = std::cell::RefCell::new(Vec::new());
        let span = own_span(&f.record, &f.packets, &|key| { asked.borrow_mut().push(*key); Ok(FILL_WRITES.to_vec()) }).unwrap();
        assert_eq!(*asked.borrow(), [f.record.dispatch_key(fill).unwrap()], "once, for the fill's own execution");
        assert_eq!(asked.borrow()[0].packet, f.fill.unwrap());
        assert!(span.own.iter().any(|p| p.at == f.fill.unwrap()));
        // A fill with no readable facts refuses the span by that name (the whole close refuses before it reserves anything).
        assert_eq!(own_span(&f.record, &f.packets, &|_| Err(FILL_WRITES_UNREAD)), Err("fill_writes_unread"));
        // R-RES's names pass through.
        assert_eq!(own_span(&f.record, &f.packets, &|_| Err("rres_settle_own_fill_overlap")), Err("rres_settle_own_fill_overlap"));
        // A fill the span does not list is not asked for.
        let span = own_span(&f.record, &f.packets[f.packets.iter().position(|p| p.at == f.fill.unwrap()).unwrap() + 1..], &|_| panic!("not listed")).unwrap();
        assert!(span.own.iter().all(|p| !matches!(p.role, OwnRole::Fill { .. })));
        // An unprotected fill packet is named before its facts are asked for.
        let mut g = spot_fixture(SpotShape { fill: true, ..off() });
        let at = g.fill.unwrap();
        g.packets.iter_mut().find(|p| p.at == at).unwrap().second ^= 1;
        assert_eq!(own_span(&g.record, &g.packets, &|_| panic!("unprotected first")), Err("own_unprotected"));
    }

    #[test]
    fn the_entries_map_to_rres_roles_with_the_proof_and_the_fill_writes() {
        use settled::OwnRole as R;
        let proof = Some(OFF_PROOF);
        assert_eq!(member(0x10, Ok(()), proof).rres(), settled::OwnPacket { at: 0x10, role: R::Member { proof } });
        // An unproven member has no proof, whatever `off` says.
        assert_eq!(member(0x20, Err("slot_streamout_unproven"), None).rres().role, R::Member { proof: None });
        assert_eq!(OwnPacket { at: 0x30, role: OwnRole::PairLoad }.rres().role, R::PairLoad);
        let fill = OwnPacket { at: 0x40, role: OwnRole::Fill { writes: FILL_WRITES.to_vec() } };
        assert_eq!(fill.rres().role, R::Fill { writes: &FILL_WRITES });
    }

    /// A facts source with one answer: `answer` (None: no facts for the key), and an epoch that moves after the fill if asked.
    struct Facts { answer: Option<DrawWrites>, moves: bool, reads: std::sync::atomic::AtomicU64 }

    impl WriteFacts for Facts {
        fn epoch(&self) -> u64 {
            let n = self.reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.moves && n > 0 { 8 } else { 7 }
        }
        fn fill(&self, _: &DrawKey, epoch: u64, out: &mut DrawWrites) -> bool {
            assert_eq!(epoch, 7, "the epoch the source gave");
            self.answer.as_ref().is_some_and(|facts| { *out = facts.clone(); true })
        }
        fn complete_through(&self, _: u32) -> u64 { 0 }
    }

    fn facts(answer: Option<DrawWrites>, moves: bool) -> Facts { Facts { answer, moves, reads: Default::default() } }

    #[test]
    fn the_fill_writes_come_from_the_facts_of_its_key_inside_the_planes_or_refuse_by_name() {
        use crate::gpu::native_pass::clip::stamp::reach::WritableBinding;
        let planes = [(0x1000, 0x1000), (0x8000, 0x100)];
        let key = DrawKey { packet: 0x40, ..Default::default() };
        let proved = |targets: Vec<std::ops::Range<u64>>| DrawWrites { targets, no_address_stores: true, ..Default::default() };
        // Facts with every range inside a plane: those ranges, as (base, len).
        assert_eq!(fill_writes_from(&facts(Some(proved(vec![0x1000..0x1800, 0x8000..0x8040])), false), &key, &planes),
            Ok(vec![(0x1000, 0x800), (0x8000, 0x40)]));
        // A binding the shader writes through counts, with its range.
        let bound = DrawWrites { write_bits: [1, 0, 0, 0, 0, 0], bindings: vec![WritableBinding { stage: 0, slot: 0, range: 0x1100..0x1200 }],
            no_address_stores: true, ..Default::default() };
        assert_eq!(fill_writes_from(&facts(Some(bound), false), &key, &planes), Ok(vec![(0x1100, 0x100)]));
        // No facts for the key: unread.
        assert_eq!(fill_writes_from(&facts(None, false), &key, &planes), Err("fill_writes_unread"));
        // The source moved while it was asked: unread.
        assert_eq!(fill_writes_from(&facts(Some(proved(vec![0x1000..0x1800])), true), &key, &planes), Err("fill_writes_unread"));
        // A raw-address store, or no write at all: R-RES's unproven. A range outside the planes: its overlap.
        let raw = DrawWrites { targets: vec![0x1000..0x1800], ..Default::default() };
        assert_eq!(fill_writes_from(&facts(Some(raw), false), &key, &planes), Err("rres_settle_own_fill_unproven"));
        assert_eq!(fill_writes_from(&facts(Some(proved(Vec::new())), false), &key, &planes), Err("rres_settle_own_fill_unproven"));
        assert_eq!(fill_writes_from(&facts(Some(proved(vec![0x1800..0x2800])), false), &key, &planes), Err("rres_settle_own_fill_overlap"));
    }

    #[test]
    fn no_armed_window_is_fill_writes_unread() {
        let _body = crate::mem::test_state::MEM_BODY.lock();
        // A unit test has no key-map window: nothing is confirmed, so nothing is read.
        assert_eq!(fill_writes_live(&DrawKey::default(), &[(0, 16)]), Err("fill_writes_unread"));
    }

    fn packet(at: u64, op: u32, first: u32, second: u32) -> SpanPacket {
        SpanPacket { at, header: pm4_hdr(op, 3, false), first, second }
    }

    #[test]
    fn the_writer_count_mirrors_the_packets_rule_sets_before_shadow_off_and_every_load() {
        const SHADOW_DISABLE: u32 = 0x8000_0000;
        let span = [
            packet(0x00, op::SET_CONTEXT_REG, 1, 2),
            packet(0x10, op::LOAD_CONTEXT_REG_INDEX, 0, 0),
            packet(0x20, op::NOP, 0, 0),
            // A CONTEXT_CONTROL that does not disable shadowing does not turn it off.
            packet(0x30, op::CONTEXT_CONTROL, 0, 0x8000_0001),
            packet(0x40, op::SET_SH_REG, 1, 2),
            packet(0x50, op::CONTEXT_CONTROL, 0, SHADOW_DISABLE),
            // After it, the plain three SETs are clean; the index forms, a predicated SET and every LOAD form are writers.
            packet(0x60, op::SET_CONTEXT_REG, 1, 2),
            packet(0x70, op::SET_UCONFIG_REG, 1, 2),
            packet(0x80, op::SET_SH_REG_INDEX, 1, 2),
            SpanPacket { at: 0x90, header: pm4_hdr(op::SET_CONTEXT_REG, 3, false) | 1, first: 1, second: 2 },
            packet(0xa0, op::LOAD_SH_REG_INDEX, 0, 0),
            packet(0xb0, op::LOAD_UCONFIG_REG, 0, 0),
            packet(0xc0, op::DRAW_INDEX_OFFSET_2, 0, 0),
        ];
        assert_eq!(span_register_writers(&span), (4, 3));
        assert_eq!(span_register_writers(&[]), (0, 0));
    }
}
