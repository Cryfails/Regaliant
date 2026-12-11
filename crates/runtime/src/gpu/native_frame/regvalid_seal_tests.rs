use super::{RegisterRow, RegisterTrace, draw, draw_with, rows};
use super::super::{
    Ent, Gate, Regs, Space, CS_SH, DRAW_CTX, DRAW_SH, DRAW_UC, index_of, resolve_table,
    GS_RSRC2, PS_PGM_LO, PS_PGM_HI, PS_RSRC2, RESTART_ENABLE, VGT_PRIMITIVE_TYPE,
};
use crate::gpu::native_frame::{images, targets};
use crate::hle::libs::agc_cmd::op;
use crate::seal_audit::{AuditMode, Direction, DomainProof, Proofs, catalogues, verify};
use rdna::seal::{InputKind, Occurrence, Outcome, Provenance, Run, WitnessBatch, registry};
use std::collections::BTreeMap;

const OPCODE: u32 = op::DRAW_INDEX_2;
const SELECTOR: &str = "register_unwritten:CB_COLOR_CONTROL";
const PREDICATE: &str = "draw.register.required";
const PROVEN: &str = "draw.register.required.proven";
const MISSING: &str = "draw.register.required.missing";
const PREMISE: &str = "native draw selects resolve through proven CB_COLOR_CONTROL.MODE";
const P_SCENARIO: &str = "proof-premise";
const V_SCENARIO: &str = "selector-domain";

fn set(regs: &mut Regs, space: Space, addr: u32, value: u32) {
    assert!(regs.set(space, index_of(space, addr), value));
}

fn set_ctx(regs: &mut Regs, addr: u32, value: u32) {
    set(regs, Space::Ctx, addr, value);
}

fn configured(resolve: bool) -> Regs {
    let mut regs = Regs::new();
    set_ctx(&mut regs, targets::CB_COLOR_CONTROL, if resolve { targets::CB_MODE_RESOLVE << 4 } else { 1 << 4 });
    set_ctx(&mut regs, 0x28814, 1 << 3);
    set_ctx(&mut regs, 0x28040, 1);
    set_ctx(&mut regs, 0x28800, 1 << 3);
    set_ctx(&mut regs, 0x28a48, 2);
    set_ctx(&mut regs, RESTART_ENABLE, 1);
    set(&mut regs, Space::Uc, VGT_PRIMITIVE_TYPE, 4);
    set_ctx(&mut regs, 0x28be0, 4);
    for addr in [0x28238, 0x2823c, 0x28714] {
        set_ctx(&mut regs, addr, u32::MAX);
    }
    for slot in 0..8 {
        set_ctx(&mut regs, images::color_info_addr(slot), (1 << 28) | (1 << 2));
    }
    set(&mut regs, Space::Sh, PS_PGM_LO, 1);
    set_ctx(&mut regs, 0x286d8, 32);
    set(&mut regs, Space::Sh, GS_RSRC2, 1 << 27);
    set(&mut regs, Space::Sh, PS_RSRC2, 1 << 27);
    regs
}

/// Independent of the catalogue's owner/check/part columns: the real draw entry tables.
fn native_rows() -> BTreeMap<(bool, &'static str), (Space, Ent)> {
    let mut entries = BTreeMap::new();
    for (space, list) in [(Space::Uc, DRAW_UC), (Space::Sh, DRAW_SH), (Space::Ctx, DRAW_CTX)] {
        for &ent in list {
            assert!(entries.insert((false, ent.name), (space, ent)).is_none());
        }
    }
    let resolve = resolve_table();
    for &ent in resolve.always.iter().chain(resolve.view.iter().flatten()).chain(resolve.dcc.iter().flatten()) {
        assert!(entries.insert((true, ent.name), (Space::Ctx, ent)).is_none());
    }
    entries
}

fn assume_proof(regs: &mut Regs, resolve: bool, ent: Ent) -> Provenance {
    let (space, addr, missing) = if !resolve && ent.name == SELECTOR {
        (Space::Uc, VGT_PRIMITIVE_TYPE, "VGT_PRIMITIVE_TYPE proof")
    } else {
        (Space::Ctx, targets::CB_COLOR_CONTROL, "CB_COLOR_CONTROL proof")
    };
    let known = regs.by_addr(addr);
    let index = index_of(space, addr);
    regs.proof.unset(space, index);
    assert!(!regs.proven_addr(addr));
    regs.proof.set(space, index);
    assert_eq!(regs.by_addr(addr), known);
    Provenance::Premise { missing, preserved: "all register words, the opcode and all unrelated proof bits" }
}

/// Active selector classes are defined by the consumer's prerequisite. Once active,
/// the native predicate sees only the required address and its proof bit. A fixture
/// varies only the named selectors and preserves the other inputs.
fn vary_selectors(regs: &mut Regs, row: RegisterRow, ent: Ent) -> (u32, Provenance) {
    let mut opcode = OPCODE;
    let representative = if row.key.part == "1" {
        let table = resolve_table();
        if let Some(slot) = table.view.iter().position(|es| es.iter().any(|e| e.addr == ent.addr)) {
            set_ctx(regs, images::color_info_addr(slot as u32), 2 << 2);
            "selected slot has nonzero FORMAT"
        } else {
            let slot = table.dcc.iter().position(|es| es.iter().any(|e| e.addr == ent.addr)).unwrap();
            let primary = u32::from(slot == 0);
            set_ctx(regs, images::color_info_addr(slot as u32), (1 << 28) | (2 << 2));
            set_ctx(regs, images::color_info_addr(primary), (1 << 28) | (3 << 2));
            "same compressed slot and an enabled primary DCC slot"
        }
    } else {
        match ent.gate {
            Gate::PsOn => {
                set(regs, Space::Sh, PS_PGM_LO, 0);
                set(regs, Space::Sh, PS_PGM_HI, 1);
                "nonzero high pixel-program address"
            }
            Gate::Lines | Gate::Points => {
                set_ctx(regs, 0x28814, 0);
                set(regs, Space::Uc, VGT_PRIMITIVE_TYPE, if ent.gate == Gate::Lines { 2 } else { 1 });
                "primitive applies raster state with polygon mode off"
            }
            Gate::ColorAny | Gate::ColorInputs | Gate::Slot(_) => {
                let slot = if let Gate::Slot(slot) = ent.gate { slot } else { 7 };
                for addr in [0x28238, 0x2823c, 0x28714] {
                    set_ctx(regs, addr, 2 << (u32::from(slot) * 4));
                }
                "single matching nonzero mask and export nibble"
            }
            Gate::DepthBound => {
                set_ctx(regs, 0x28040, 0);
                set_ctx(regs, 0x28044, 1);
                "stencil bound while depth format is zero"
            }
            Gate::DepthBoundsEn => {
                set_ctx(regs, 0x28800, 9);
                "depth bounds bit with depth test enabled"
            }
            Gate::VportScissor => {
                set_ctx(regs, 0x28a48, 3);
                "viewport-scissor bit with MSAA enable"
            }
            Gate::Indexed | Gate::Restart => {
                opcode = op::DRAW_INDEX_INDIRECT;
                set(regs, Space::Uc, VGT_PRIMITIVE_TYPE, 3);
                "indexed indirect opcode and restart-capable line strip"
            }
            Gate::Msaa | Gate::Msaa8 | Gate::Msaa16 => {
                set_ctx(regs, 0x28be0, match ent.gate { Gate::Msaa => 1, Gate::Msaa8 => 3, _ => 4 });
                "least supported sample count that applies this word"
            }
            Gate::PsIn(slot) => {
                set_ctx(regs, 0x286d8, u32::from(slot) + 1);
                "interpolant count ends at this slot"
            }
            Gate::GsUser(slot) | Gate::PsUser(slot) => {
                let count = u32::from(slot) + 1;
                let encoded = (count & 31) << 1 | (count >> 5) << 27;
                let addr = if matches!(ent.gate, Gate::GsUser(_)) { GS_RSRC2 } else { PS_RSRC2 };
                set(regs, Space::Sh, addr, encoded);
                "user SGPR count ends at this slot"
            }
            _ => panic!("no varied selector for {:?}", ent.gate),
        }
    };
    (opcode, Provenance::Varied {
        domain: row.key.prerequisite,
        representative,
        preserved: "the route, unrelated register words and unrelated proof bits",
    })
}

fn check_pair(
    batch: &mut WitnessBatch, version: &mut u64, row: RegisterRow, space: Space, ent: Ent,
    regs: &Regs, opcode: u32, scenario: &'static str, provenance: Provenance,
) {
    let resolve = row.key.part == "1";
    let one_sided = resolve && ent.name == SELECTOR;
    let mut missing = regs.clone();
    missing.proof.unset(space, index_of(space, ent.addr));
    assert_eq!(missing.by_addr(ent.addr), regs.by_addr(ent.addr), "proof changed the register word");

    for (input, expected) in [(regs, Ok(resolve)), (&missing, Err(ent.name))] {
        assert_eq!(draw(input, opcode).map(|proof| proof.is_resolve()), expected, "{:?}", row.key);
        // Missing CB_COLOR_CONTROL stops in geometry before resolve can consume it.
        if one_sided && expected.is_err() {
            continue;
        }
        *version += 1;
        let mut trace = RegisterTrace {
            batch, rows: rows(), only: Some(row.key), run: Run::Fixture,
            occurrence: Occurrence { command: *version, version: *version, generation: 0 },
            scenario, provenance: provenance.clone(),
        };
        assert_eq!(draw_with(input, opcode, &mut trace).map(|proof| proof.is_resolve()), expected, "{:?}", row.key);
    }
}

pub(crate) fn fixtures() -> (WitnessBatch, DomainProof<'static>) {
    let inventory = native_rows();
    assert_eq!(inventory.len(), rows().len());
    let mut batch = WitnessBatch::default();
    let mut version = 0;
    for ((resolve, check), (space, ent)) in inventory {
        let row = rows()[&(resolve, check)];
        let regs = configured(resolve);
        let mut premised = regs.clone();
        let premise = assume_proof(&mut premised, resolve, ent);
        check_pair(&mut batch, &mut version, row, space, ent, &premised, OPCODE, P_SCENARIO, premise);
        if row.kinds.split('/').any(|kind| InputKind::parse(kind) == Some(InputKind::Varied)) {
            let mut varied = regs;
            let (opcode, provenance) = vary_selectors(&mut varied, row, ent);
            check_pair(&mut batch, &mut version, row, space, ent, &varied, opcode, V_SCENARIO, provenance);
        }
    }
    (batch, selector_proof())
}

fn selector_proof() -> DomainProof<'static> {
    let row = rows()[&(true, SELECTOR)];
    DomainProof {
        row: row.key,
        direction: Direction::PassesForAll,
        predicate: PREDICATE,
        branch: PROVEN,
        source: row.source,
        premises: PREMISE,
        classes: &[(P_SCENARIO, "applied")],
        exclusion: "draw_with requires proven_addr(CB_COLOR_CONTROL) for resolve. The resolve table's check reads the same context proof bit, including queue-start defaults.",
        test: "resolve_selector_proof_is_required_before_resolve",
        executable: resolve_selector_domain,
        earlier_stop: None,
        stop_inputs: &[],
    }
}

fn resolve_selector_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != [(P_SCENARIO, "applied")] || premises != PREMISE {
        return false;
    }
    let mut batch = WitnessBatch::default();
    for mode in 0..8 {
        for origin in 0..3 {
            let mut regs = configured(true);
            let addr = targets::CB_COLOR_CONTROL;
            let index = index_of(Space::Ctx, addr);
            set_ctx(&mut regs, addr, mode << 4);
            if origin != 0 {
                regs.proof.unset(Space::Ctx, index);
                if origin == 1 {
                    regs.proof.start_live = true;
                    regs.proof.ctx_start[index as usize / 64] |= 1 << (index % 64);
                }
            }
            let mut trace = RegisterTrace {
                batch: &mut batch, rows: rows(), only: Some(rows()[&(true, SELECTOR)].key), run: Run::Fixture,
                occurrence: Occurrence { command: mode as u64, version: origin, generation: 0 },
                scenario: P_SCENARIO,
                provenance: Provenance::Premise { missing: "CB_COLOR_CONTROL proof", preserved: "route selector MODE and all unrelated proof bits" },
            };
            let expected = if origin == 2 { Err(SELECTOR) } else { Ok(mode == targets::CB_MODE_RESOLVE) };
            if draw_with(&regs, OPCODE, &mut trace).map(|proof| proof.is_resolve()) != expected
                || draw(&regs, OPCODE).map(|proof| proof.is_resolve()) != expected {
                return false;
            }
        }
    }
    let events: Vec<_> = batch.events().collect();
    events.len() == 2 && events.iter().all(|(event, _, input)| {
        input.row == rows()[&(true, SELECTOR)].key && event.branch() == PROVEN && event.outcome() == Outcome::Pass
    })
}

#[test]
fn resolve_selector_proof_is_required_before_resolve() {
    assert!(resolve_selector_domain(&[(P_SCENARIO, "applied")], PREMISE));
    assert!(!resolve_selector_domain(&[], PREMISE));
    assert!(!resolve_selector_domain(&[(P_SCENARIO, "applied")], "any CB mode or proof state"));
}

#[test]
fn register_seal_covers_catalogue() {
    let (batch, proof) = fixtures();
    let catalogue = catalogues::parse("wifdraw", super::CATALOGUE).unwrap();
    let crosswalk = include_str!("issue/allwhy/catalogue/wifdraw.seal.tsv");
    let verify_row = |key| rows().values().any(|row| row.key == key);
    let entries: Vec<_> = registry::parse("wifdraw", crosswalk).unwrap().into_iter()
        .filter(|entry| verify_row(entry.row)).collect();
    let audit = verify(catalogue.into_iter().filter(|row| verify_row(row.key)), &entries, [&batch],
        AuditMode::UNIT, &Proofs { domains: &[proof], ..Proofs::default() }).unwrap();
    use std::io::Write;
    std::io::stdout().lock().write_all(audit.report().as_bytes()).unwrap();
    assert_eq!(audit.gap_rows(), 0);
}

#[test]
fn native_entry_adoption_does_not_pass_an_inactive_or_unreached_slot() {
    let mut regs = configured(false);
    let mut batch = WitnessBatch::default();
    let row = rows()[&(false, "register_unwritten:SPI_PS_INPUT_CNTL_31")];
    let selected = native_rows()[&(false, row.key.check)].1;
    regs.proof.unset(Space::Ctx, index_of(Space::Ctx, selected.addr));
    set_ctx(&mut regs, 0x286d8, 31);
    let mut trace = RegisterTrace {
        batch: &mut batch, rows: rows(), only: Some(row.key), run: Run::Fixture,
        occurrence: Occurrence { command: 0, version: 0, generation: 0 },
        scenario: V_SCENARIO,
        provenance: Provenance::Varied { domain: row.key.prerequisite, representative: "count excludes slot 31", preserved: "all other registers" },
    };
    assert!(draw_with(&regs, OPCODE, &mut trace).is_ok());
    assert!(draw(&regs, OPCODE).is_ok());
    assert_eq!(batch.events().count(), 0);

    set_ctx(&mut regs, 0x286d8, 32);
    let first = DRAW_UC.iter().find(|e| e.gate == Gate::Always).unwrap();
    regs.proof.unset(Space::Uc, index_of(Space::Uc, first.addr));
    let mut trace = RegisterTrace {
        batch: &mut batch, rows: rows(), only: Some(row.key), run: Run::Fixture,
        occurrence: Occurrence { command: 1, version: 1, generation: 0 },
        scenario: V_SCENARIO,
        provenance: Provenance::Varied { domain: row.key.prerequisite, representative: "count includes slot 31", preserved: "all other registers" },
    };
    assert_eq!(draw_with(&regs, OPCODE, &mut trace).err(), Some(first.name));
    assert_eq!(draw(&regs, OPCODE).err(), Some(first.name));
    assert_eq!(batch.events().count(), 0);
    assert!(CS_SH.iter().all(|entry| !rows().contains_key(&(false, entry.name))));
}

#[test]
fn register_selector_classes_cover_native_field_domains() {
    use super::super::{Gates, NativeChecks, resolve_proof};
    let mut regs = configured(false);
    // gfx103 SPI user and interpolant counts, including saturation at 32.
    for raw in 0..64 {
        let user = (raw & 31) << 1 | (raw >> 5) << 27;
        set(&mut regs, Space::Sh, GS_RSRC2, user);
        set(&mut regs, Space::Sh, PS_RSRC2, user);
        set_ctx(&mut regs, 0x286d8, raw);
        for pixel in [false, true] {
            set(&mut regs, Space::Sh, PS_PGM_LO, u32::from(pixel));
            let gates = Gates::of_draw(&regs, OPCODE);
            assert_eq!(gates.applies_gate(Gate::PsOn), pixel);
            for slot in 0..32 {
                let in_range = u32::from(slot) < raw;
                assert_eq!(gates.applies_gate(Gate::GsUser(slot)), in_range);
                assert_eq!(gates.applies_gate(Gate::PsUser(slot)), pixel && in_range);
                assert_eq!(gates.applies_gate(Gate::PsIn(slot)), pixel && in_range);
            }
        }
    }

    // The opcode, low six primitive bits, polygon mode and RESET_EN jointly
    // select the applied raster words. RESET_EN is compared to the complete word.
    for (opcode, indexed) in [
        (op::DRAW_INDEX_AUTO, false), (op::DRAW_INDIRECT, false),
        (op::DRAW_INDIRECT_MULTI, false), (op::DRAW_INDEX_2, true),
        (op::DRAW_INDEX_OFFSET_2, true), (op::DRAW_INDEX_INDIRECT, true),
        (op::DRAW_INDEX_INDIRECT_MULTI, true),
    ] {
        for prim in 0..64 {
            set(&mut regs, Space::Uc, VGT_PRIMITIVE_TYPE, prim);
            for poly in 0..4 {
                set_ctx(&mut regs, 0x28814, poly << 3);
                for restart in [0, 1, 2, u32::MAX] {
                    set_ctx(&mut regs, RESTART_ENABLE, restart);
                    let gates = Gates::of_draw(&regs, opcode);
                    assert_eq!(gates.applies_gate(Gate::Indexed), indexed);
                    assert_eq!(gates.applies_gate(Gate::Restart), indexed && (1..=6).contains(&prim) && restart == 1);
                    assert_eq!(gates.applies_gate(Gate::Lines), poly != 0 || [2, 3].contains(&prim));
                    assert_eq!(gates.applies_gate(Gate::Points), poly != 0 || prim == 1);
                }
            }
        }
    }

    for z in 0..4 {
        for stencil in 0..2 {
            set_ctx(&mut regs, 0x28040, z);
            set_ctx(&mut regs, 0x28044, stencil);
            for enables in 0..4 {
                set_ctx(&mut regs, 0x28800, (enables & 1) << 3);
                set_ctx(&mut regs, 0x28a48, enables & 2);
                for samples in 0..8 {
                    set_ctx(&mut regs, 0x28be0, samples);
                    let gates = Gates::of_draw(&regs, OPCODE);
                    assert_eq!(gates.applies_gate(Gate::DepthBound), z != 0 || stencil != 0);
                    assert_eq!(gates.applies_gate(Gate::DepthBoundsEn), enables & 1 != 0);
                    assert_eq!(gates.applies_gate(Gate::VportScissor), enables & 2 != 0);
                    assert_eq!(gates.applies_gate(Gate::Msaa), (1..=4).contains(&samples));
                    assert_eq!(gates.applies_gate(Gate::Msaa8), (3..=4).contains(&samples));
                    assert_eq!(gates.applies_gate(Gate::Msaa16), samples == 4);
                }
            }
        }
    }

    // Test the joint nibble domain at every slot. Nonzero but disjoint shader
    // and target masks leave the slot inactive.
    for pixel in [false, true] {
        set(&mut regs, Space::Sh, PS_PGM_LO, u32::from(pixel));
        for slot in 0..8 {
            let shift = u32::from(slot) * 4;
            for target in 0..16 {
                set_ctx(&mut regs, 0x28238, target << shift);
                for shader in 0..16 {
                    set_ctx(&mut regs, 0x2823c, shader << shift);
                    for format in 0..16 {
                        set_ctx(&mut regs, 0x28714, format << shift);
                        let gates = Gates::of_draw(&regs, OPCODE);
                        let writes = target & shader != 0 && format != 0;
                        assert_eq!(gates.applies_gate(Gate::ColorAny), writes);
                        assert_eq!(gates.applies_gate(Gate::ColorInputs), writes || pixel);
                        for other in 0..8 {
                            assert_eq!(gates.applies_gate(Gate::Slot(other)), writes && slot == other);
                        }
                    }
                }
            }
        }
    }

    // CB resolve selects view and DCC inputs jointly, using the format and
    // compression bit of each slot and the primary-slot constraint.
    let mut regs = configured(true);
    for slot in 0..8 {
        for other in 0..8 {
            set_ctx(&mut regs, images::color_info_addr(other), 0);
        }
        let primary = u32::from(slot == 0);
        for primary_info in [0, 1 << 2, 1 << 28, (1 << 28) | (1 << 2)] {
            set_ctx(&mut regs, images::color_info_addr(primary), primary_info);
            for format in 0..32 {
                for compressed in [false, true] {
                    set_ctx(&mut regs, images::color_info_addr(slot), (format << 2) | (u32::from(compressed) << 28));
                    let inputs = resolve_proof(&regs, &mut NativeChecks).unwrap();
                    let primary_on = primary_info == (1 << 28) | (1 << 2);
                    let slot_on = format != 0 && compressed;
                    assert_eq!(inputs.views & (1 << slot) != 0, format != 0);
                    assert_eq!(inputs.dcc & (1 << slot) != 0, slot_on && (slot < 2 || primary_on));
                }
            }
        }
    }
}

#[test]
fn register_replay_adopts_the_first_refusal_with_its_command_and_slot() {
    use crate::gpu::native_frame::{compute::At, issue::allwhy::what_if::{Policy, Scope}};
    let mut regs = configured(false);
    let first = native_rows()[&(false, "register_unwritten:SPI_PS_INPUT_CNTL_1")].1;
    let later = native_rows()[&(false, "register_unwritten:SPI_PS_INPUT_CNTL_2")].1;
    for entry in [first, later] {
        regs.proof.unset(Space::Ctx, index_of(Space::Ctx, entry.addr));
    }
    let at = At { queue: 2, submit: 3, seq: 4, packet: 5 };
    let mut scope = Scope::default();
    scope.seal_replay = Some((6, 7));
    assert_eq!(super::draw_observed(&regs, OPCODE, at, &mut scope).err(), Some(first.name));
    assert_eq!(draw(&regs, OPCODE).err(), Some(first.name));
    let events: Vec<_> = rdna::seal::On::seal_batch(&mut scope).events().collect();
    let (event, _, input) = events.last().unwrap();
    assert_eq!(event.branch(), MISSING);
    assert_eq!(input.row, rows()[&(false, first.name)].key);
    assert_eq!(input.run, Run::Replay { capture: 6 });
    assert_eq!(input.occurrence, Occurrence { command: at.cmd(), version: at.submit, generation: 7 });
    assert!(events.iter().all(|(_, _, input)| input.row.check != later.name));
    assert_eq!(std::mem::size_of::<rdna::seal::Evaluation<'_, rdna::seal::Off>>(), 0);
}
