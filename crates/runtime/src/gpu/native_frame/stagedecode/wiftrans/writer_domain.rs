//! Value partitions for absent writer outputs. A representative stays in
//! the replay survey and never becomes a decoded stage or a GPU input.

use super::*;
use rdna::analysis::{Prov, Ptr};
use std::collections::BTreeMap;

const MAX_WORDS: usize = 64;

struct Words<'a> {
    arena: &'a dyn Arena,
    words: BTreeMap<u64, u32>,
}

#[derive(Clone, Copy)]
struct Word {
    value: u32,
    known: u32,
}

impl Arena for Words<'_> {
    fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
        self.arena.locate(range)
    }

    fn save_hole(&self, _: GuestRange) -> Option<&str> {
        None // Each word of this test domain is explicit. Missing map entries refuse in read.
    }

    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let word = self
            .words
            .get(&range.base)
            .ok_or("writer_domain_untracked_word")?;
        if range.len != 4 || out.len() != 4 {
            return Err("writer_domain_untracked_word");
        }
        out.copy_from_slice(&word.to_le_bytes());
        Ok(())
    }
}

// Keep the original pointer and placement proof. An unavailable word is a
// value variable only when its place is proved and no real GPU value must
// be followed through the native deferred load path.
fn word(guest: &Guest<'_>, mem: &StageMem<'_>, at: u64) -> Option<Word> {
    let range = GuestRange { base: at, len: 4 };
    if guest.gpu_written_raw_probe(at)
        || mem.arena.gpu_image_dirty(range)
        || !mem.images.what_if_buffer_readable(mem.arena, range)
    {
        return None;
    }
    match guest.word(at) {
        Ok(value) => Some(Word {
            value,
            known: u32::MAX,
        }),
        Err(error)
            if matches!(
                error.verdict,
                cs_refusal::UNRUN_WRITER_READ
                    | cs_refusal::DESC_NOT_PROVEN
                    | super::super::super::issue::seam::hole::ARENA_GAP
            ) && guest.arena.locate(range).is_ok() =>
        {
            let mut word = Word { value: 0, known: 0 };
            for byte in 0..4 {
                let byte_range = GuestRange {
                    base: at + byte,
                    len: 1,
                };
                let skipped = guest.unrun.is_some_and(|book| {
                    if guest.blanket {
                        book.covers(byte_range)
                    } else {
                        book.covers_known(byte_range)
                    }
                });
                if !skipped
                    && guest.arena.save_hole(byte_range).is_none()
                    && let Some(value) = guest.arena.what_if_byte(byte_range.base)
                {
                    word.value |= u32::from(value) << (8 * byte);
                    word.known |= 0xff << (8 * byte);
                }
            }
            Some(word)
        }
        Err(_) => None,
    }
}

fn direct(ptr: &Ptr) -> bool {
    matches!(ptr, Ptr::User(_) | Ptr::Pc(_))
}

pub(super) fn scalar_payload<C: Census>(
    guest: &Guest<'_>,
    mem: &StageMem<'_>,
    plan: &Plan,
    user: &[u32],
    addr: u64,
) -> Option<Outcome> {
    let mut words = BTreeMap::new();
    let mut missing = false;
    for load in &plan.loads {
        if !direct(&load.ptr) {
            return None;
        }
        let base = guest
            .ptr_addr(&load.ptr, user, addr)
            .ok()?
            .checked_add(u64::from(load.offset))?;
        base.checked_add(4 * u64::from(load.dwords))?;
        for i in 0..load.dwords {
            if words.len() == MAX_WORDS {
                return None;
            }
            let at = base + 4 * u64::from(i);
            let value = word(guest, mem, at)?;
            missing |= value.known != u32::MAX;
            words.insert(at, value.value);
        }
    }
    if !missing {
        return None;
    }

    // With static pointers and all read locations proved, sgpr_block only
    // copies each value into its output. No payload bit changes the decision,
    // so one value represents every completion of all absent scalar words.
    let arena = Words {
        arena: guest.arena,
        words,
    };
    let inputs = Guest {
        arena: &arena,
        unrun: None,
        lax: None,
        ..*guest
    };
    let pass = stage_payload(NativeStages::<C>::sgpr_block(
        &inputs, plan, user, addr, None,
    ))
    .is_ok();
    Some(Outcome::InterfaceDomain {
        success_possible: pass,
        failure_possible: !pass,
    })
}

#[derive(Clone, Copy)]
enum DescriptorField {
    Buffer,
    ImageFormat,
    ImageType,
}

impl DescriptorField {
    fn of(kind: ResKind, word: usize) -> Option<Self> {
        match (kind, word) {
            (ResKind::Buffer, 3) => Some(Self::Buffer),
            (ResKind::Image, 1) => Some(Self::ImageFormat),
            (ResKind::Image, 3) => Some(Self::ImageType),
            _ => None,
        }
    }

    fn mask(self) -> u32 {
        match self {
            Self::Buffer => (3 << 30) | crate::gpu::desc::V_UNMAPPED_WORD3,
            Self::ImageFormat => 0x1ff << 20,
            Self::ImageType => 0xf << 28,
        }
    }

    fn accepts(self, value: u32) -> bool {
        match self {
            Self::Buffer => crate::gpu::native_frame::fmtbuf::v_sharp_fields(&Vsharp::decode(&[0, 0, 0, value])).is_ok(),
            // (An unbound FORMAT, INVALID or in no AMD table, is the zero stand-in's and decides: `images::is_unbound`, covdesc2t2 R3, R4.)
            Self::ImageFormat => crate::gpu::native_frame::images::is_unbound(&[0, value, 0, 0, 0, 0, 0, 0])
                || compute::image_num_class(Tsharp::decode(&[0, value, 0, 0, 0, 0, 0, 0]).format).is_ok(),
            Self::ImageType => ImageDim::from_type(value >> 28, 1).is_some(),
        }
    }

    fn representatives(self, word: Word) -> (Option<u32>, Option<u32>) {
        let mask = self.mask();
        let unknown = mask & !word.known;
        let fixed = word.value & mask;
        let mut subset = unknown;
        let mut cases = (None, None);
        loop {
            let value = fixed | subset;
            if self.accepts(value) { cases.0 = Some(value); } else { cases.1 = Some(value); }
            if subset == 0 || cases.0.is_some() && cases.1.is_some() { return cases; }
            subset = subset.wrapping_sub(1) & unknown;
        }
    }
}

pub(super) fn descriptor_resources<C: Census>(
    stages: &NativeStages<C>,
    guest: &Guest<'_>,
    mem: &StageMem<'_>,
    planned: &Planned,
    user: &[u32],
    addr: u64,
) -> Option<Outcome> {
    let mut words = BTreeMap::new();
    let mut projections: BTreeMap<u64, u32> = BTreeMap::new();
    let mut reject = None;
    let mut missing = false;
    for res in &planned.plan.resources {
        let width = match res.kind {
            ResKind::Buffer | ResKind::Sampler => 4,
            ResKind::Image => 8,
            _ => return None,
        };
        if res.dwords.len() != width {
            return None;
        }
        for (i, prov) in res.dwords.iter().enumerate() {
            match prov {
                Prov::Const(_) | Prov::User(_) => {}
                Prov::Mem(ptr, offset) if direct(ptr) => {
                    if words.len() == MAX_WORDS {
                        return None;
                    }
                    let at = guest
                        .ptr_addr(ptr, user, addr)
                        .ok()?
                        .checked_add(u64::from(*offset))?;
                    at.checked_add(4)?;
                    // Distinct aligned dwords cannot share individual bytes.
                    // A partial overlap would need a joint field domain.
                    if at % 4 != 0 { return None; }
                    let value = word(guest, mem, at)?;
                    missing |= value.known != u32::MAX;
                    let selected = words.entry(at).or_insert(value.value);
                    if let Some(field) = DescriptorField::of(res.kind, i) {
                        let mask = field.mask();
                        let unknown = mask & !value.known;
                        if unknown == 0 { continue; }
                        let occupied = projections.entry(at).or_default();
                        if *occupied & unknown != 0 { return None; }
                        *occupied |= unknown;
                        let (accept, fail) = field.representatives(value);
                        if let Some(accept) = accept {
                            *selected = (*selected & !mask) | accept;
                        }
                        if let Some(fail) = fail { reject = Some((at, mask, fail)); }
                    }
                }
                _ => return None,
            }
        }
    }
    if !missing {
        return None;
    }

    // RDNA2 ISA Tables 37, 45 and 46 name the V#, T# and S# fields.
    // Native resolve checks only TYPE/unmapped bits for V#, and TYPE and
    // FORMAT for T#. T# DEPTH splits cube and cube-array but changes no
    // acceptance result. S# words are carried intact to sampler binding.
    // All other bits only change outputs. Each unknown field is enumerated
    // against its known bits. Disjoint projections make the accepted
    // combinations a conjunction of independent choices, its complement
    // any rejected field. Fixed bad bits can make the conjunction empty.
    // This is a domain of the resolve decision, not an executable resource.
    let native = |arena: &Words<'_>| {
        let inputs = Guest {
            arena,
            unrun: None,
            lax: None,
            ..*guest
        };
        translation_input!(Resources, translation_decision!(
            Resources,
            stages.resolve(&inputs, planned, user, addr, &mut (), &mut Vec::new(), None, None),
            Result::is_ok
        ), |_| Some(translation_checks::Input::Values("graphics_descriptor_checked_fields_domain")))
        .is_ok()
    };
    let mut arena = Words {
        arena: guest.arena,
        words,
    };
    let pass = native(&arena);
    let mut fail = !pass;
    if let Some((at, mask, bits)) = reject.filter(|_| pass) {
        let word = arena.words.get_mut(&at).unwrap();
        *word = (*word & !mask) | bits;
        fail = !native(&arena);
    }
    Some(Outcome::InterfaceDomain {
        success_possible: pass,
        failure_possible: fail,
    })
}

pub(super) fn single_program_word<C: Census>(
    stages: &NativeStages<C>,
    arena: &dyn Arena,
    addr: u64,
    lookup: Lookup,
) -> Option<Outcome> {
    if !matches!(lookup, Lookup::Registered { size: 4, .. }) {
        return None;
    }
    // With one entirely unknown dword and a proved extent, the native
    // decoder accepts a complete single-word instruction with no external
    // target, or refuses the complement. SOPP S_ENDPGM and a truncated
    // two-word VOP3 reach the respective branches (RDNA2 ISA 12.5/12.12).
    let native = |word| {
        let inputs = Words {
            arena,
            words: BTreeMap::from([(addr, word)]),
        };
        stage_program(
            NativeStages::<C>::program_words(&inputs, addr, lookup)
                .and_then(|words| stages.decode_observed_words(words)),
        )
    };
    Some(Outcome::InterfaceDomain {
        success_possible: native(0xbf81_0000).is_ok(),
        failure_possible: native(0xd400_0000).is_err(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_field_partitions_match_all_fixed_and_partial_values() {
        for field in [DescriptorField::Buffer, DescriptorField::ImageFormat, DescriptorField::ImageType] {
            let mask = field.mask();
            let mut all = Vec::new();
            let mut subset = mask;
            loop {
                all.push(subset);
                if subset == 0 { break; }
                subset = subset.wrapping_sub(1) & mask;
            }
            for known in [mask, 0, mask & 0x0fff_ffff, mask & 0xff00_0000, mask & 0x5555_5555] {
                for &raw in &all {
                    let word = Word { known, value: raw & known };
                    let (accept, refuse) = field.representatives(word);
                    let possible = || all.iter().copied().filter(|&v| v & known == word.value);
                    assert_eq!(accept.is_some(), possible().any(|v| field.accepts(v)));
                    assert_eq!(refuse.is_some(), possible().any(|v| !field.accepts(v)));
                    assert!(accept.is_none_or(|v| v & known == word.value && field.accepts(v)));
                    assert!(refuse.is_none_or(|v| v & known == word.value && !field.accepts(v)));
                    // Bits outside this projection cannot change its class.
                    assert_eq!(field.accepts(raw), field.accepts(raw | !mask));
                }
            }
        }
        assert!(DescriptorField::of(ResKind::Sampler, 0).is_none());
        assert!(DescriptorField::of(ResKind::Sampler, 1).is_none());
        assert!(DescriptorField::of(ResKind::Sampler, 2).is_none());
        assert!(DescriptorField::of(ResKind::Sampler, 3).is_none());
    }
}
