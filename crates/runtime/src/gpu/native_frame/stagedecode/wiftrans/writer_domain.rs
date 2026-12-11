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
        || mem.images.guest_sync_owed(mem.arena, range)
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

pub(super) fn buffer_resources<C: Census>(
    stages: &NativeStages<C>,
    guest: &Guest<'_>,
    mem: &StageMem<'_>,
    planned: &Planned,
    user: &[u32],
    addr: u64,
) -> Option<Outcome> {
    let mut words = BTreeMap::new();
    let mut selector = None;
    let mut missing = false;
    const CHECKED_VSHARP_BITS: u32 = (3 << 30) | crate::gpu::desc::V_UNMAPPED_WORD3;
    for res in &planned.plan.resources {
        if res.kind != ResKind::Buffer || res.dwords.len() != 4 {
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
                    let value = word(guest, mem, at)?;
                    if value.known != u32::MAX {
                        missing = true;
                        let free = CHECKED_VSHARP_BITS & !value.known;
                        if i == 3 && free != 0 {
                            selector = Some((at, 1 << free.trailing_zeros()));
                        }
                    }
                    words.insert(at, value.value);
                }
                _ => return None,
            }
        }
    }
    if !missing {
        return None;
    }

    // RDNA2 ISA 8.1.8/Table 37: TYPE selects a buffer only at zero.
    // resolve checks only TYPE and V_UNMAPPED_WORD3 for a complete V#.
    // All other bits flow into the result. Clear the unknown checking bits
    // to represent the conjunction, then set a free checked bit in word 3 to
    // represent its complement. A known bad word already fixes rejection.
    let native = |arena: &Words<'_>| {
        let inputs = Guest {
            arena,
            unrun: None,
            lax: None,
            ..*guest
        };
        translation_decision!(
            Resources,
            stages.resolve(&inputs, planned, user, addr, &mut (), &mut Vec::new(), None, None),
            Result::is_ok
        )
        .is_ok()
    };
    let mut arena = Words {
        arena: guest.arena,
        words,
    };
    let pass = native(&arena);
    let mut fail = !pass;
    if let Some((at, bit)) = selector.filter(|_| pass) {
        *arena.words.get_mut(&at).unwrap() |= bit;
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
