use super::{
    Fixtures, append_forms, builder_cases, instruction_forms, preflight, resource_forms, wave_cases,
};
use crate::seal_audit::{Direction, DomainProof};
use rdna::seal::{Outcome, registry};
use std::{collections::BTreeSet, sync::OnceLock};

const CLASSES: &[(&str, &str)] = &[("specialized", "admitted")];

// Each premise names the production entry and the state it establishes. The
// exclusion is over that state, regardless of the value read or the shader PC.
const DOMAINS: &[(&str, &str, &str)] = &[
    (
        "emit.label_block",
        "A native emission helper requests its phi predecessor in an open block",
        "a_when and the guarded memory joins call current_label inside an opened block or after another successful helper returned in its merge block",
    ),
    (
        "emit.label_id",
        "current_label obtained a selected function and block",
        "the Builder opens every selected block with OpLabel and a result ID, and the native emitter never removes that label",
    ),
    (
        "emit.loop_block",
        "A native counted loop is inserted into an open predecessor",
        "The swizzled store marks and the table-probe loop are emitted from a shader instruction in an open block, with any inner helpers returning in an open merge",
    ),
    (
        "emit.loop_label",
        "counted_loop obtained a selected function and block",
        "Every selected predecessor comes from Builder::begin_block and retains its OpLabel result ID",
    ),
    (
        "emit.leader_read",
        "A lowered append result read is in Appends::results",
        "Only an admitted append inserts its result reads, after inserting a leader. The prologue declares the variable for any nonempty leaders set",
    ),
    (
        "emit.leader_write",
        "A lowered append reaches an EXEC write in Appends::leaders",
        "The prologue declares its leader variable for any nonempty leaders set. The set and variable survive until the shader body is emitted",
    ),
    (
        "emit.pops_structured",
        "emit_body reached a multi-block retained POPS region",
        "prepare proved all edges outside the removed poll go forward and excluded dispatcher mode. After removal there are no loop ranges and the dispatcher-for-loops switch is inapplicable",
    ),
    (
        "emit.pops_operand",
        "A source reaches the strict operand emitter after native POPS preparation",
        "prepare rejects exiting-wave source 239 outside a pixel shader and rejects any retained read outside its removed recognized poll. SMEM SOFFSET is seven bits and vector-only fields cannot encode this scalar source",
    ),
    (
        "emit.sampler_fixed",
        "A bindless sample names a sampler in the native resource plan",
        "MIMG analysis constructs the sampler index from a resource of kind Sampler. Translation inserts every resource of that kind before emitting an image instruction",
    ),
    (
        "emit.sampler_push",
        "A pushed sample names a sampler in the native resource plan",
        "MIMG analysis constructs the sampler index from a resource of kind Sampler. Translation inserts every resource of that kind before emitting an image instruction",
    ),
    (
        "emit.sgpr_entry_offset",
        "A populated SGPR hoist is reinserted in its entry block",
        "The prologue offset instruction dominates all hoisted reads. Only the new suffix after a read's starting index is removed before reinsertion",
    ),
    (
        "emit.sgpr_entry_block",
        "A populated SGPR hoist is reinserted in its recorded function",
        "The recorded function was selected after opening its first block. Builder appends functions and blocks and the emitter does not delete the entry block",
    ),
    (
        "emit.sgpr_load_block",
        "A batched data read is emitted in the function owning its SGPR hoist",
        "The prologue and each translated instruction execute with a selected block. Helper functions cannot enter the hoisting case for a different function",
    ),
    (
        "emit.sgpr_hoist_table",
        "sgpr_data takes its new-read path in the function with a hoist",
        "Entry to that path requires an existing hoist. Building the load cannot remove it. The only take is placement after the completed function",
    ),
    (
        "emit.sgpr_uniform",
        "sgpr_data selected its batched uniform-buffer load",
        "The caller chooses sgpr_data_split only while sgpr_ub is present, and the binding is unchanged throughout the function",
    ),
    (
        "emit.sgpr_split_offset",
        "sgpr_data selected its batched uniform-buffer load after the prologue",
        "The same prologue sets sgpr_base before installing the hoist. All data reads in that path retain the base",
    ),
    (
        "emit.sgpr_hoist_function",
        "The batched compute prologue is installing its SGPR hoist",
        "Native translation began its entry function before the prologue emitted the command offset, and ends the function after emitting the body",
    ),
    (
        "emit.sgpr_index_offset",
        "A resource or data read requires the command-relative SGPR base",
        "Compute, vertex and pixel batching assign the base in their prologues. The remaining caller reaches this check only with sgpr_pc set, whose prologue loads the base before any indexed read",
    ),
    (
        "emit.append_ballot_uniform",
        "A candidate ballot passes the earlier native append shape checks",
        "The selected EXEC copy was already proved uniform. The ballot must share that block with one of those copies. Uniformity is per block and uses the same instruction-boundary partition",
    ),
    (
        "emit.image_sample_type",
        "A native image declaration reached its numerical-class emission loop",
        "The declaration expands Any to Float, Sint and Uint before calling image_sample_type. Each of the other variants is already concrete",
    ),
    (
        "emit.fixed_binding",
        "The ordinary fixed-layout emitter reached its final binding check",
        "The old bindings require a nonfixed layout, or buffer resources without addresses already stopped at fixed-input admission. The private table probe has a separate check",
    ),
    (
        "emit.texel_access",
        "The formatted access plan selected a native Texel form",
        "fmtplan::decide creates Texel only from a nonempty access list and inserts matching entries for that resource before the declaration iterates forms",
    ),
    (
        "emit.wave_any",
        "branch_cond chose a workgroup vote in compute lockstep without wave masks",
        "Lockstep is compute-only and without wave masks subgroup waves cannot be selected. The prologue declares both workgroup vote variables and the compute stage supplies LocalInvocationIndex",
    ),
    (
        "emit.wave_ballot",
        "lane_mask selected the workgroup ballot for a complete mask",
        "own_bit is only set in compute wave-mask lockstep. The alternate subgroup route is chosen if subgroup waves are enabled, otherwise the workgroup vote state was declared in the prologue",
    ),
];

fn executable(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != CLASSES {
        return false;
    }
    let Some(predicate) = DOMAINS
        .iter()
        .find_map(|&(predicate, text, _)| (text == premises).then_some(predicate))
    else {
        return false;
    };
    static REACHED: OnceLock<BTreeSet<&'static str>> = OnceLock::new();
    REACHED
        .get_or_init(|| {
            let mut fixture = Fixtures::new();
            preflight(&mut fixture);
            resource_forms(&mut fixture);
            append_forms(&mut fixture);
            instruction_forms(&mut fixture);
            wave_cases(&mut fixture);
            builder_cases(&mut fixture);
            fixture
                .batch
                .events()
                .filter_map(|(event, _, input)| {
                    (input.class == "admitted" && event.outcome() == Outcome::Pass)
                        .then_some(event.predicate())
                })
                .collect()
        })
        .contains(predicate)
}

pub(super) fn proofs(entries: &[registry::Entry<'static>]) -> Vec<DomainProof<'static>> {
    DOMAINS
        .iter()
        .map(|&(predicate, premises, exclusion)| {
            let entry = entries
                .iter()
                .find(|entry| entry.binding.predicate == predicate && entry.class == "admitted")
                .unwrap_or_else(|| panic!("missing one-sided emission binding for {predicate}"));
            DomainProof {
                row: entry.row,
                direction: Direction::PassesForAll,
                predicate,
                branch: entry.binding.branch,
                source: entry.source,
                premises,
                classes: CLASSES,
                exclusion,
                test: entry.proof,
                executable,
                earlier_stop: None,
                stop_inputs: &[],
            }
        })
        .collect()
}
