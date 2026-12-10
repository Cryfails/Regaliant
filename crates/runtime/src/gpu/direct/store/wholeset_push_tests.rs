//! The draw store's record of a bindless program under the push switch (`relayout`): a bindless program has no set of its own (the
//! table's set 0 and the push constant range), so the record is the same where the device offers push descriptors and where it does
//! not, and the store no longer refuses it by name for the missing extension. A plain program follows the switch as before.

use super::*;
use ash::vk;

const PUSH: u32 = vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR.as_raw();

fn program(bindless: bool) -> super::super::Program {
    let mut p = super::super::tests::sample();
    if bindless {
        let mut spec = p.vs.key_spec().unwrap();
        spec.bindless = true;
        p.vs.spec = spec.to_words();
    }
    p
}

fn yes(_: &[&rdna::translate::Output]) -> bool {
    true
}

fn no(_: &[&rdna::translate::Output]) -> bool {
    false
}

/// The same bindless record for the switch on and off, and no refusal by a push name; the plain program's record follows the switch
/// (must change nothing: with it on, the plain program is stored with the push layout, as before).
#[test]
fn a_bindless_program_is_stored_alike_with_the_push_switch_on_and_off() {
    let (mut on, mut off) = (program(true), program(true));
    let (a, b) = (relayout(&mut on, yes).unwrap(), relayout(&mut off, no).unwrap());
    assert_eq!(a, b, "the refusal, if any, is the translation's and the same");
    assert!(a.is_none_or(|name| !name.contains("push")), "{a:?}");
    assert_eq!(on, off);
    assert_eq!((on.flags, on.push, on.bindings.is_empty()), (PUSH, true, true));
    assert_eq!((on.flags, on.sgpr_pc, on.bindings.clone()), super::super::layout::native_layout());

    let (mut with, mut without) = (program(false), program(false));
    relayout(&mut with, yes).unwrap();
    relayout(&mut without, no).unwrap();
    assert_eq!((with.push, with.flags), (true, PUSH));
    assert_eq!((without.push, without.flags), (false, 0));
}
