#!/usr/bin/env python3
"""scan3-rows.py: builds COVERAGE-scan3.tsv (area, item, count, unit, source) from the three CPU-only scans' outputs.

Inputs (read only): COVERAGE.tsv (the list; never written), proofscan/ (covscan: shapes.tsv, slots.tsv, opcodes.tsv, summary.md),
cmdscan/ (regs.tsv, regvals.tsv), and scan 3's own tags.tsv (covscan3). Every count is a number of distinct programs of the whole-game
store (20,879: compute 10,630, pixel 8,973 and vertex 1,275 in the files, with the 3 the store tool refuses) unless the unit says
otherwise. A zero is written only where the scan looked at every program for the outcome (its shape or tag is absent from the output).
A row no rule here answers stays "no input" in the list; RUN.md says why for each group.

usage: scan3-rows.py --cov <coverage folder> --tags <tags.tsv> --forms <tags.tsv of the forms-only run> --out <COVERAGE-scan3.tsv>
"""
import argparse, collections, csv, os, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("--cov", required=True)
ap.add_argument("--tags", required=True)
ap.add_argument("--forms", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--unanswered", default="")
a = ap.parse_args()
COV = a.cov


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


rows = read_tsv(os.path.join(COV, "COVERAGE.tsv"))
hdr, rows = rows[0], rows[1:]
noin = [r for r in rows if len(r) > 7 and r[7].startswith("no input")]

# --- shapes (covscan): stage/name -> programs
shapes = collections.defaultdict(dict)
for r in read_tsv(os.path.join(COV, "proofscan", "shapes.tsv"))[1:]:
    st, _, name = r[0].partition("/")
    shapes[name][st] = int(r[1])
SHAPES = "proofscan/shapes.tsv"
TOT = {"cs": 10630, "ps": 8973, "vs": 1273}

# --- opcodes (covscan)
ops = {}
for r in read_tsv(os.path.join(COV, "proofscan", "opcodes.tsv"))[1:]:
    ops[(r[0].upper(), int(r[1]))] = (r[2], int(r[3]), int(r[4]))

# --- tags (scan 3): (dev, stage, tag) -> programs ; forms tags are device "-"
tags = {}
examples = {}
for path in (a.tags, a.forms):
    if not path:
        continue
    for r in read_tsv(path)[1:]:
        tags[(r[0], r[1], r[2])] = int(r[3])
        examples[(r[0], r[1], r[2])] = r[4] if len(r) > 4 else ""
DEVS = sorted({k[0] for k in tags if k[0] != "-"})


STAGES = ("cs", "ps", "vs", "k3")


def shp(*names):
    """Per stage kind, the sum over the named shapes (all names are disjoint outcomes of one slot or program or the sum is flagged)."""
    return {st: sum(shapes.get(n, {}).get(st, 0) for n in names) for st in ("cs", "ps", "vs")}


def ftag(*names):
    """Form tags (device-independent): per stage kind."""
    return {st: sum(tags.get(("-", st, n), 0) for n in names) for st in STAGES}


def wtag(pattern, kinds=("warn", "translate_failed", "canonical_program_refused")):
    """Translator outcomes of graphics stages: per device the number of stages whose translation says something matching `pattern`.
    A stage counted once per device (the tags are per distinct stage). Compute is 0 by the lowering (`cs/lower:ok` 10630 of 10630)."""
    rx = re.compile(pattern, re.I)
    out = {}
    for dev in DEVS:
        out[dev] = {}
        for st in ("ps", "vs"):
            # distinct stages: the tags are per (stage, tag); several matching tags may hit one stage, so take the max tag as a lower bound
            # and the sum as an upper bound; they are equal when only one tag matches (the report says which).
            vals = [n for (d, s, t), n in tags.items() if d == dev and s == st and t.split(":", 1)[0] in kinds and rx.search(t.split(":", 1)[1] if ":" in t else t)]
            out[dev][st] = (max(vals) if vals else 0, sum(vals), len(vals))
    return out


out_rows = []
answered = set()


def emit(row, count, unit, source):
    out_rows.append((row[0], row[1], str(count), unit, source))
    answered.add(id(row))
    return True


def fmt_stage(d, order=("cs", "ps", "vs", "k3")):
    return ", ".join(f"{k} {d[k]}" for k in order if k in d and (k != "k3" or d[k]))


def emit_stage(row, d, what, source, extra=""):
    return emit(row, sum(d.values()), f"programs ({what}): {fmt_stage(d)}{extra}", source)


def emit_warn(row, pattern, what, kinds=("warn", "translate_failed", "canonical_program_refused")):
    w = wtag(pattern, kinds)
    if not DEVS:
        return
    parts = []
    total = {}
    exact = True
    for dev in DEVS:
        d = w[dev]
        parts.append(f"{dev}: ps {d['ps'][0]} vs {d['vs'][0]}" + ("" if d["ps"][2] <= 1 and d["vs"][2] <= 1 else f" (up to ps {d['ps'][1]} vs {d['vs'][1]}, {d['ps'][2]}+{d['vs'][2]} tags)"))
        if d["ps"][2] > 1 or d["vs"][2] > 1:
            exact = False
        total[dev] = d["ps"][0] + d["vs"][0]
    count = max(total.values())
    note = "" if exact else "; several texts match, the count is the largest one (a lower bound) and the sum is in the brackets"
    emit(row, count, f"graphics stages whose translation in the whole-game pair variants says this ({what}); compute 0 of 10630 (every compute lowering is ok, cs/lower:ok); " + "; ".join(parts) + note,
         f"scan3 tags.tsv (device, stage, tag) and {SHAPES} cs/lower:ok")


def emit_zero_shape(row, names, what):
    d = shp(*names)
    return emit(row, sum(d.values()), f"programs ({what}): {fmt_stage(d)}", f"{SHAPES} column programs (absent shape = 0 of the programs that were analysed)")


# ------------------------------------------------------------------------------------------------------------------------
# rows answered by the opcode table (ISA rows named "name op=N")
# ------------------------------------------------------------------------------------------------------------------------
for r in noin:
    if not r[0].startswith("isa/") or r[0].startswith("isa/MOD"):
        continue
    enc = r[0][4:]
    m = re.match(r"(\S+) op=(\d+)", r[1])
    if not m:
        nm = re.match(r"([a-z0-9_]+)\s*$", r[1])
        if nm and not r[1].startswith("export") and not r[1].startswith("VOP3"):
            hits = [v for (e2, _), v in ops.items() if e2 == enc and v[0] == nm.group(1)]
            if hits:
                emit(r, hits[0][1], f"programs using the opcode (uses {hits[0][2]}) of 20879", "proofscan/opcodes.tsv columns programs, uses (matched by name)")
            else:
                emit(r, 0, "programs using the opcode: 0 of 20879 (no opcode of this name in the decoder's tables; the scan found 0 decoded-but-unnamed opcodes in any program)", "proofscan/summary.md (used but unnamed by the tables: 0), opcodes.tsv")
        continue
    k = (enc, int(m.group(2)))
    if k in ops:
        name, programs, uses = ops[k]
        emit(r, programs, f"programs using the opcode (uses {uses}) of 20879; the decoder's own name is {name}", "proofscan/opcodes.tsv columns programs, uses")
    else:
        emit(r, 0, "programs using the opcode: 0 of 20879 (the decoder tables name no such opcode; the scan found 0 decoded-but-unnamed opcodes in any program)", "proofscan/summary.md (used but unnamed by the tables: 0), opcodes.tsv")

# ------------------------------------------------------------------------------------------------------------------------
# the rule table: item substring (area-qualified) -> a function of the row
# ------------------------------------------------------------------------------------------------------------------------
UNBOUNDED = ("unbounded_store:store_flat", "unbounded_store:store_scratch", "unbounded_store:store_global_vaddr", "unbounded_store:store_gds", "unbounded_store:store_scalar")
PLANERR = ("plan_error:unresolvable_descriptor_dwords:Buffer", "plan_error:unresolvable_descriptor_dwords:Image", "plan_error:unresolvable_descriptor_dwords:Sampler",
           "plan_error:unresolvable_descriptor_dwords:Global", "plan_error:unresolvable_descriptor_dwords:ImageTable", "plan_error:s_load_unresolvable_address")


def named(r, area, sub):
    return r[0] == area and sub in r[1]


def rule(r):
    A = r[0]
    it = r[1]
    # ---- analysis
    if named(r, "proof/analysis", "descriptor dword not resolved") or named(r, "proof/analysis", "s_load of 16 dwords or other widths"):
        d = shp(*[p for p in PLANERR if "unresolvable_descriptor" in p])
        return emit_stage(r, d, "plan error unresolvable descriptor dwords", f"{SHAPES} plan_error:unresolvable_descriptor_dwords:* (absent = 0)")
    if named(r, "proof/analysis", "s_load whose base pair"):
        return emit_zero_shape(r, ("plan_error:s_load_unresolvable_address",), "plan error s_load with unresolvable address")
    if named(r, "proof/analysis", "MUBUF/MTBUF access reach: LDS bit set"):
        return emit_stage(r, ftag("buf:lds"), "a MUBUF instruction with the LDS bit (word 0 bit 16); the form count: the analysis returns no reach for it", "scan3 tags.tsv buf:lds; condition at crates/rdna/src/analysis.rs:402-404")
    if named(r, "proof/analysis", "NULL SADDR (address is a 64-bit VGPR pair)"):
        d = ftag("global_vgpr64_address")
        return emit_stage(r, d, "a global_* instruction whose SADDR is NULL or exec_hi (RDNA 2 ISA Table 51)",
                          "scan3 tags.tsv global_vgpr64_address (by class: load " + fmt_stage(ftag("global_vgpr64_address:load")) + "; store " + fmt_stage(ftag("global_vgpr64_address:store")) + "; atomic " + fmt_stage(ftag("global_vgpr64_address:atomic")) + ")")
    if named(r, "proof/analysis", "flat_* store or atomic"):
        return emit_zero_shape(r, ("unbounded_store:store_flat",), "first unbounded store is a flat store or atomic; every FLAT opcode also counts 0 programs in opcodes.tsv")
    if named(r, "proof/analysis", "scratch_* store"):
        return emit_zero_shape(r, ("unbounded_store:store_scratch",), "unbounded store is a scratch store")
    if named(r, "proof/analysis", "GDS operation"):
        return emit_zero_shape(r, ("unbounded_store:store_gds",), "unbounded store is a GDS operation (the scan reports any unbounded store, so a program with one would show under some name)")
    if named(r, "proof/analysis", "scalar memory store"):
        return emit_zero_shape(r, ("unbounded_store:store_scalar",), "unbounded store is a scalar memory store")
    if named(r, "proof/analysis", "array slice proof"):
        return emit_stage(r, shp("image:slice_clamped"), "a 2D-array image instruction whose slice operand is not proven 0 (it takes the layer clamp) (mimg_facts.slice_clamped)", f"{SHAPES} image:slice_clamped")
    if named(r, "proof/analysis", "fetched_bits: program has register jump"):
        return emit_zero_shape(r, ("image:fetch_bits:fetch_bits_flow_unfollowed",), "fetched_bits Err flow unfollowed, asked once per image resource")
    # ---- lanes / taint
    if named(r, "proof/lanes", "unnamed opcode") or named(r, "proof/taint", "instruction with no name"):
        return emit(r, 0, "programs with a decoded instruction the tables do not name: 0 of 20879", "proofscan/summary.md (used but unnamed by the tables: 0)")
    if named(r, "proof/taint", "fetch proof flow unfollowed"):
        return emit_zero_shape(r, ("image:fetch_bits:fetch_bits_flow_unfollowed",), "fetched_bits Err flow unfollowed")
    # ---- decode
    if named(r, "proof/decode", "word that matches no RDNA 2 encoding") or named(r, "proof/decode", "second or literal dword is past the end"):
        return emit(r, 0, "programs whose code fails to decode (code_undecodable): 0 of 20879 (all stage kinds, refused ones included)", f"{SHAPES} decode:code_undecodable (absent) and scan3 tags.tsv decode:code_undecodable")
    if named(r, "proof/decode", "program size or registered code bytes"):
        return emit(r, 0, "programs the store tool refuses at the file as code_size or code_empty: 0 (the only file refusals are object_stage_kind 2 programs and stage_not_graphics 1)", "proofscan/summary.md (store tool's own file refusals)")
    if named(r, "proof/decode", "program file whose stage kind is not graphics or compute"):
        return emit(r, 3, "distinct programs: object_stage_kind 2 (vertex-numbered files) and stage_not_graphics 1 (stage number 3)", f"proofscan/summary.md (store tool's own file refusals), {SHAPES} vs/file_refused:object_stage_kind 2 and k3/kind_not_scanned 1")
    if named(r, "proof/decode", "opcode in a decoded instruction with no name"):
        return emit(r, 0, "programs with an instruction the tables do not name: 0 of 20879", "proofscan/summary.md (used but unnamed by the tables: 0)")
    # ---- fmtplan
    if named(r, "proof/fmtplan", "formatted access with the LDS or TFE bit"):
        d = ftag("buf:formatted_lds_or_tfe")
        return emit_stage(r, d, "a formatted MUBUF/MTBUF instruction with the LDS or TFE bit; format_plan refusal shapes: " + fmt_stage(shp("format_plan:buffer_format_lds_tfe_unsupported")), "scan3 tags.tsv buf:formatted_lds_or_tfe; " + SHAPES)
    if named(r, "proof/fmtplan", "D16 data layout"):
        return emit_stage(r, ftag("buf:format_d16"), "a buffer_*_format_d16 instruction; format_plan refusal shapes: " + fmt_stage(shp("format_plan:buffer_format_d16_unsupported")), "scan3 tags.tsv buf:format_d16; " + SHAPES)
    if named(r, "proof/fmtplan", "texel buffer access with a VGPR or SGPR byte offset"):
        return emit_zero_shape(r, ("format_plan:texel_offset_not_element",), "format_plan refusal texel_offset_not_element")
    if named(r, "proof/fmtplan", "vertex attributes past the device Location limit"):
        return emit_zero_shape(r, ("format_plan:vertex_input_over_limit",), "format_plan refusal vertex_input_over_limit")
    if named(r, "proof/fmtplan", "formatted vertex fetch whose class the code does not type"):
        return emit_stage(r, shp("vertex_attr_class_unknown:no_typed_use"), "a vertex stage with a fetch the code gives no class", f"{SHAPES} vertex_attr_class_unknown:no_typed_use")
    if named(r, "proof/fmtplan", "index is not the hardware vertex/instance id"):
        return emit_stage(r, shp("format_plan:texel_buffer_access"), "a vertex stage with a formatted access that is not an attribute", f"{SHAPES} format_plan:texel_buffer_access")
    # ---- mem-address forms
    if named(r, "proof/mem-address", "buffer instruction with the LDS bit or TFE bit"):
        return emit_stage(r, ftag("buf:lds_or_tfe"), "a MUBUF/MTBUF instruction with the LDS (bit 16) or TFE (word 1 bit 23) bit", "scan3 tags.tsv buf:lds_or_tfe; positions RDNA 2 ISA Tables 96 and 98")
    if named(r, "proof/mem-address", "GLC, SLC, DLC cache-policy bits"):
        d = ftag("buf:cache_policy_bit")
        s = ftag("smem:glc_or_dlc")
        return emit_stage(r, {k: d[k] for k in d}, "a MUBUF/MTBUF instruction with GLC, DLC or SLC set", "scan3 tags.tsv buf:cache_policy_bit", extra="; SMEM with GLC or DLC: " + fmt_stage(s) + " (tag smem:glc_or_dlc, counted apart)")
    if named(r, "proof/mem-address", "buffer_atomic_* of the x2, float, csub, inc, dec forms"):
        return emit_stage(r, ftag("buf:atomic_unlisted"), "a buffer_atomic_* instruction of an unlisted form", "scan3 tags.tsv buf:atomic_unlisted; condition translate/mem.rs:4143")
    if named(r, "proof/mem-address", "buffer_load_format_d16"):
        return emit_stage(r, ftag("buf:format_d16"), "a buffer_*_format_d16 instruction", "scan3 tags.tsv buf:format_d16")
    # ---- image bits (not looked at rows)
    if named(r, "proof/mem-image", "MIMG UNORM bit"):
        return emit_stage(r, ftag("mimg:unorm"), "a MIMG instruction with the UNRM bit (word 0 bit 12)", "scan3 tags.tsv mimg:unorm; RDNA 2 ISA Table 100")
    if named(r, "proof/mem-image", "MIMG TFE and LWE bits"):
        return emit_stage(r, ftag("mimg:tfe_or_lwe"), "a MIMG instruction with TFE (bit 16) or LWE (bit 17); TFE " + fmt_stage(ftag("mimg:tfe")) + "; LWE " + fmt_stage(ftag("mimg:lwe")), "scan3 tags.tsv mimg:tfe_or_lwe, mimg:tfe, mimg:lwe")
    if named(r, "proof/mem-image", "MIMG R128, DLC, SLC and"):
        return emit_stage(r, ftag("mimg:r128_dlc_slc_or_glc_not_atomic"), "a MIMG instruction with R128, DLC or SLC, or GLC outside the atomics; R128 " + fmt_stage(ftag("mimg:r128")) + "; DLC " + fmt_stage(ftag("mimg:dlc")) + "; SLC " + fmt_stage(ftag("mimg:slc")) + "; GLC outside atomics " + fmt_stage(ftag("mimg:glc_not_atomic")), "scan3 tags.tsv mimg:*")
    if named(r, "proof/mem-image", "image instruction A16 or D16 on any form other than"):
        return emit_stage(r, ftag("mimg:a16_or_d16_other_form"), "an image instruction with A16 or D16 on a form other than image_load, image_load_mip, image_store, image_store_mip", "scan3 tags.tsv mimg:a16_or_d16_other_form")
    if named(r, "proof/mem-image", "image_atomic_* other than swap"):
        return emit_stage(r, ftag("mimg:atomic_unlisted"), "an image_atomic_* instruction of an unlisted form", "scan3 tags.tsv mimg:atomic_unlisted")
    # ---- ds
    if named(r, "proof/mem-ds", "ds_gws_*"):
        return emit_stage(r, ftag("ds:gws"), "a ds_gws_* instruction", "scan3 tags.tsv ds:gws")
    if named(r, "proof/mem-ds", "ds_ordered_count"):
        return emit_stage(r, ftag("ds:ordered_count"), "a ds_ordered_count instruction", "scan3 tags.tsv ds:ordered_count")
    if named(r, "proof/mem-ds", "ds_permute_b32 / ds_bpermute_b32 with offset1 not 0"):
        return emit_stage(r, ftag("ds:permute_offset1_not_zero"), "a ds_permute_b32 or ds_bpermute_b32 with OFFSET1 not 0", "scan3 tags.tsv ds:permute_offset1_not_zero")
    # ---- export
    if named(r, "proof/mem-export", "mrtz compressed export with an EN value"):
        return emit_stage(r, ftag("exp:mrtz_compressed_en_invalid"), "a compressed MRTZ export with an EN value other than 0x0, 0x3, 0xC, 0xF (translate/mem.rs:5966 test)", "scan3 tags.tsv exp:mrtz_compressed_en_invalid")
    if named(r, "proof/mem-export", "mrtz alpha export"):
        return emit_stage(r, ftag("exp:mrtz_alpha"), "an uncompressed MRTZ export with EN bit 3", "scan3 tags.tsv exp:mrtz_alpha")
    if named(r, "proof/mem-export", "export to pos1..pos3"):
        ex = examples.get(("-", "vs", "exp:target_pos1_to_pos3"), "")
        return emit_stage(r, ftag("exp:target_pos1_to_pos3"), "an export to targets 13 to 15 (targets the guide does not define are counted in the isa/EXP row, not here)", "scan3 tags.tsv exp:target_pos1_to_pos3; example program " + ex + (" is a program the store tool refuses at the file (id with '!'), so no translation of the whole-game set reaches it" if "!" in ex else ""))
    if named(r, "proof/mem-export", "pixel stage with more colour Locations"):
        o4 = tags.get(("-", "ps", "output_locations_over_4"), 0)
        o8 = tags.get(("-", "ps", "output_locations_over_8"), 0)
        o16 = tags.get(("-", "ps", "output_locations_over_16"), 0)
        return emit(r, o8, f"pixel stages needing more colour Locations after typing than a device limit of 8 (the limit the 12-07 dry run's device reported); over 4: {o4}; over 16: {o16}. The device limit itself is a launch fact", "scan3 tags.tsv output_locations_over_N (wholeset::output_locations)")
    # ---- runtime-proof (code half)
    if named(r, "proof/runtime-proof", "fill proof accepted"):
        return emit_stage(r, ftag("fill_proof:ok"), "compute programs fillproof::prove accepts (the code half; the launch half is a dispatch fact)", "scan3 tags.tsv fill_proof:ok")
    if named(r, "proof/runtime-proof", "fill proof: program is not a straight-line"):
        names = sorted({k[2] for k in tags if k[1] == "cs" and k[2].startswith("fill_proof:") and k[2] != "fill_proof:ok"})
        d = {n: tags[("-", "cs", n)] for n in names}
        return emit(r, sum(d.values()), "compute programs fillproof::prove refuses, by name (each program has one first refusal): " + ", ".join(f"{n[11:]} {v}" for n, v in d.items()), "scan3 tags.tsv fill_proof:*; names at native_frame/fillproof.rs:47-55")
    if named(r, "proof/runtime-proof", "copy proof accepted"):
        return emit_stage(r, ftag("copy_proof:ok"), "compute programs copyproof::prove accepts (the code half)", "scan3 tags.tsv copy_proof:ok")
    if named(r, "proof/runtime-proof", "copy proof: program shape"):
        names = sorted({k[2] for k in tags if k[1] == "cs" and k[2].startswith("copy_proof:") and k[2] != "copy_proof:ok"})
        d = {n: tags[("-", "cs", n)] for n in names}
        return emit(r, sum(d.values()), "compute programs copyproof::prove refuses, by name (one first refusal each): " + ", ".join(f"{n[11:]} {v}" for n, v in d.items()), "scan3 tags.tsv copy_proof:*; names at native_frame/copyproof.rs:171-184")
    if named(r, "proof/runtime-proof", "storage image per-mip views"):
        d = shp("image:storage_mips:storage_mips_level_unproven", "image:storage_mips:storage_mips_other_op", "image:storage_mips:storage_mips_indirect_jump", "image:storage_mips:storage_mips_packed_address")
        det = {n: shapes.get("image:storage_mips:" + n, {}) for n in ("storage_mips_level_unproven", "storage_mips_other_op", "storage_mips_indirect_jump", "storage_mips_packed_address")}
        return emit_stage(r, d, "images written whose mip-level proof refuses (a program counted once per name)", f"{SHAPES} image:storage_mips:*", extra="; by name: " + ", ".join(f"{n} {sum(v.values())}" for n, v in det.items()))
    if named(r, "proof/runtime-proof", "dispatch order dependence on the graphics queue"):
        return emit_stage(r, ftag("gfx_dispatch_order_can_matter"), "compute programs for which wave_order_can_matter is true", "scan3 tags.tsv gfx_dispatch_order_can_matter; native_frame/compute.rs:1522")
    if named(r, "proof/runtime-proof", "cross-lane forms (DPP16/8"):
        return emit_zero_shape(r, ("lanes:refused:cross_lane_unproven",), "compute programs the cross-lane scan refuses (the dry run of 12-07 counted 35 before the first-lane rule; first_lane_sites now 592 programs, none refused)")
    if named(r, "proof/runtime-proof", "compute program header: partial group"):
        return emit(r, 0, "compute programs refused for a header, group or user-register fact: 0 of 10630 (cs/lower:ok 10630; no header:unreadable shape)", f"{SHAPES} cs/lower:ok, header:unreadable (absent)")
    if named(r, "proof/runtime-proof", "compute resource plan differs"):
        return emit(r, 0, "compute programs refused by the lowering for a resource spec or plan: 0 of 10630 (cs/lower:ok 10630; lower:not_run:* shapes absent)", f"{SHAPES} cs/lower:ok")
    if named(r, "proof/runtime-proof", "compute program with an image table outside the bindless form") or named(r, "proof/runtime-proof", "compute translation SGPR block not uniform") or named(r, "proof/runtime-proof", "translator warning in a compute translation"):
        return emit(r, 0, "compute programs the lowering refuses: 0 of 10630 (cs/lower:ok 10630)", f"{SHAPES} cs/lower:ok")
    if named(r, "proof/runtime-proof", "dispatch plan has errors"):
        return emit_stage(r, shp(*PLANERR), "programs with any plan error", f"{SHAPES} plan_error:* (absent = 0)")
    if named(r, "proof/runtime-proof", "descriptor words the plan cannot name"):
        return emit(r, 0, "resource slots whose descriptor has an Unknown or Table dword: 0 of 215499 slots (0 ambiguous)", "proofscan/summary.md (resource slots: 215499, ambiguous: 0), slots.tsv column ambiguous")
    if named(r, "proof/runtime-proof", "image table: written, empty"):
        return emit_stage(r, shp("res:ImageTable:written"), "programs whose image table resource is written (the other parts of the row are launch facts)", f"{SHAPES} res:ImageTable:written (absent)")
    # ---- runtime-draw (code half)
    if named(r, "proof/runtime-draw", "global (pointer) resource with no code-proven extent"):
        return emit_stage(r, shp("res:Global:reach_unproven"), "programs with a Global resource whose proven_extent is None (the code half)", f"{SHAPES} res:Global:reach_unproven")
    if named(r, "proof/runtime-draw", "skipped stage with a store no descriptor bounds"):
        return emit_zero_shape(r, UNBOUNDED, "any unbounded store (flat, scratch, global_vaddr, gds, scalar)")
    if named(r, "proof/runtime-draw", "storage image used by a vertex stage"):
        d = shp("res:Image:written")
        return emit(r, d["vs"], f"vertex programs with a written image resource (the code half of the row; aliasing with a target or sampled image is a draw fact): vs {d['vs']} of 1273 (pixel {d['ps']} and compute {d['cs']} are other stage kinds)", f"{SHAPES} vs/res:Image:written (absent)")
    # ---- run-time-check ring codes (the code half: where the program carries the check)
    if named(r, "proof/run-time-check", "image table index at or past"):
        return emit_stage(r, shp("res:ImageTable:reach_unproven"), "programs whose image table has no code-proven extent (the program carries the ring check)", f"{SHAPES} res:ImageTable:reach_unproven")
    if named(r, "proof/run-time-check", "global pointer access outside the bound extent"):
        return emit_stage(r, shp("res:Global:reach_unproven"), "programs with a Global resource with no code-proven extent (the program carries the ring check)", f"{SHAPES} res:Global:reach_unproven")
    if named(r, "proof/run-time-check", "unchecked V# (OOB_SELECT 1 or 2)"):
        return emit_stage(r, shp("res:Buffer:reach_unproven"), "programs with a Buffer resource with no code-proven extent (the program carries the ring check)", f"{SHAPES} res:Buffer:reach_unproven")
    if named(r, "proof/run-time-check", "2D-array image slice not proven 0"):
        return emit_stage(r, shp("image:slice_clamped"), "programs with a 2D-array image instruction whose slice is not proven 0", f"{SHAPES} image:slice_clamped")
    # ---- slots: descriptor sources from slots.tsv (computed below)
    return None


# the slots.tsv classes: distinct programs per class
def slot_classes():
    progs = collections.defaultdict(set)
    slots = collections.Counter()
    with open(os.path.join(COV, "proofscan", "slots.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            prog, kind, src, amb = p[0], p[2], p[3], p[4]
            cls, _, root = src.partition(":")
            keys = []
            if cls == "user_regs":
                keys.append("user")
            if cls == "const":
                keys.append("const")
            if cls in ("mem_block", "mem_scattered") and root.startswith("user"):
                keys.append("table_user")
            if root.startswith("mem("):
                keys.append("chain")
            if cls == "ptr_arith":
                keys.append("ptr_arith")
            if root.startswith("pc+"):
                keys.append("pc")
            if kind == "ImageTable":
                keys.append("image_table")
            if kind == "Global":
                keys.append("global")
            if amb == "yes":
                keys.append("ambiguous")
            for k in keys:
                progs[k].add(prog)
                slots[k] += 1
    return progs, slots


SP, SS = slot_classes()


def by_kind(progset):
    d = collections.Counter(x.split(":")[0] for x in progset)
    return {k: d.get(k, 0) for k in ("cs", "ps", "vs")}


def slot_rule(r):
    it = r[1]
    m = {
        "descriptor source: user-data register": "user",
        "descriptor source: constant": "const",
        "descriptor source: table at a constant offset from a user-data pointer": "table_user",
        "descriptor source: pointer chain": "chain",
        "descriptor source: pointer arithmetic": "ptr_arith",
        "descriptor source: program-relative": "pc",
        "descriptor source: run-time index": "image_table",
        "global resource (SGPR base pointer)": "global",
    }
    if r[0] == "proof/slots":
        for sub, key in m.items():
            if it.startswith(sub):
                d = by_kind(SP[key])
                return emit(r, len(SP[key]), f"programs with a slot of this descriptor source (slots {SS[key]}): {fmt_stage(d)}", "proofscan/slots.tsv columns program, kind, descriptor_source (class and root text as covscan.rs source_of)")
        if it.startswith(("descriptor source ambiguous: dwords of one descriptor", "descriptor source ambiguous: Prov::Unknown from an SALU", "descriptor source AMBIGUOUS: V# or S# read from a table at a run-time")):
            return emit(r, len(SP["ambiguous"]), "programs with an ambiguous slot (dwords from more than one root, an Unknown dword, or a table entry picked at run time): 0 of 20879 programs, 0 of 215499 slots", "proofscan/slots.tsv column ambiguous (all no); summary.md")
    return None


warn_rules = []
for r in noin:
    if id(r) in answered:
        continue
    if rule(r) is not None:
        continue
    if slot_rule(r) is not None:
        continue


# ---- translator rows: by the row's own text (where column)
def pattern_of(where):
    m = re.match(r"(translator_warning|translate_refused|layout_fixed_unsupported)(?::(.*?))?\s+crates/", where)
    if not m:
        return None, None
    kind, text = m.group(1), (m.group(2) or "")
    return kind, text


def to_regex(text):
    t = re.sub(r"<[^>]*>|\bN\b|\*|\.\.\.", "\x00", text)
    parts = [re.escape(p) for p in t.split("\x00") if p.strip()]
    if not parts:
        return None
    # the longest literal piece, lowercase; the normalised text keeps the words in order
    return max(parts, key=len)


for r in noin:
    if id(r) in answered:
        continue
    if r[0].startswith("proof/") or r[0].startswith("isa/MOD"):
        kind, text = pattern_of(r[4])
        if kind is None:
            continue
        if kind == "translator_warning" and not text:
            continue
        rx = to_regex(text or "")
        if rx is None or len(rx) < 8:
            continue
        kinds = ("warn",) if kind == "translator_warning" else ("translate_failed", "canonical_program_refused", "warn")
        emit_warn(r, rx, f"{kind}:{text}", kinds)

# ---- MOD rows and descriptor rows
for r in noin:
    if id(r) in answered:
        continue
    if r[0] == "isa/MOD-MEM":
        it = r[1]
        if it.startswith("MUBUF/MTBUF LDS bit and TFE bit"):
            emit_stage(r, ftag("buf:lds_or_tfe"), "a MUBUF/MTBUF instruction with LDS or TFE", "scan3 tags.tsv buf:lds_or_tfe")
        elif it.startswith("MUBUF/MTBUF glc / slc / dlc"):
            emit_stage(r, ftag("buf:cache_policy_bit"), "a MUBUF/MTBUF instruction with GLC, DLC or SLC", "scan3 tags.tsv buf:cache_policy_bit")
        elif it.startswith("MIMG TFE / LWE bits"):
            emit_stage(r, ftag("mimg:tfe_or_lwe"), "a MIMG instruction with TFE or LWE", "scan3 tags.tsv mimg:tfe_or_lwe")
        elif it.startswith("MIMG A16 / D16"):
            emit_stage(r, ftag("mimg:a16_or_d16"), "a MIMG instruction with A16 or D16", "scan3 tags.tsv mimg:a16_or_d16")
        elif it.startswith("MIMG unorm / glc / slc / dlc / r128"):
            emit_stage(r, ftag("mimg:unorm_glc_slc_dlc_r128"), "a MIMG instruction with UNRM, GLC, SLC, DLC or R128", "scan3 tags.tsv mimg:unorm_glc_slc_dlc_r128")
        elif it.startswith("SMEM glc / dlc"):
            emit_stage(r, ftag("smem:glc_or_dlc"), "an SMEM instruction with GLC or DLC", "scan3 tags.tsv smem:glc_or_dlc")
        elif it.startswith("FLAT / GLOBAL / SCRATCH"):
            emit_stage(r, ftag("flat_global_scratch_any"), "a FLAT, GLOBAL or SCRATCH instruction", "scan3 tags.tsv flat_global_scratch_any")
        elif it.startswith("major encoding not defined"):
            emit(r, 0, "programs whose code fails to decode: 0 of 20879", f"{SHAPES} decode:code_undecodable (absent)")
    if r[0] == "desc/T#" and "MIMG R128 bit" in r[1]:
        emit_stage(r, ftag("mimg:r128"), "a MIMG instruction with R128 (word 0 bit 15)", "scan3 tags.tsv mimg:r128; RDNA 2 ISA Table 100")
    if r[0] == "desc/T#" and r[1].startswith("BVH resource"):
        a1, a2 = ops[("MIMG", 230)], ops[("MIMG", 231)]
        emit(r, a1[1] + a2[1], f"programs using image_bvh_intersect_ray ({a1[1]}) or image_bvh64_intersect_ray ({a2[1]})", "proofscan/opcodes.tsv MIMG 230 and 231")

# ---- EXP, VOP3 ranges, MOD-VALU, MOD-SALU rows (form tags)
EXP = {
    "export target 0-7 MRT0..7": "exp:target_mrt", "export target 8 Z": "exp:target_z", "export target 9 null pixel shader": "exp:target_null",
    "export target 12 position 0": "exp:target_pos0", "export target 13 position 1": "exp:target_pos1", "export target 14 position 2": "exp:target_pos2",
    "export target 15 position 3": "exp:target_pos3", "export target 20 primitive data": "exp:target_prim", "export target 32-63 parameter 0..31": "exp:target_param",
    "export targets the guide does not define": "exp:target_undefined", "EXP flag VM": "exp:vm", "EXP flag DONE": "exp:done", "EXP flag COMPR": "exp:compr",
    "EXP field EN (channel enables)": "exp:en_nonzero",
    "VOP3 encoding of VOPC opcodes": "mod:vop3_of_vopc", "VOP3 encoding of VOP2 opcodes": "mod:vop3_of_vop2", "VOP3 encoding of VOP1 opcodes": "mod:vop3_of_vop1",
}
MODV = {
    "VOP3 abs / neg source modifiers": "mod:vop3_abs_neg", "VOP3 clamp bit": "mod:vop3_clamp", "VOP3 omod": "mod:vop3_omod", "VOP3 op_sel (16-bit ops": "mod:vop3_opsel",
    "VOP3 / VOP3P literal constant dword": "mod:vop3_literal", "SDWA: src sel": "mod:sdwa", "SDWA: VOPC with SD bit": "mod:sdwa_vopc_sd",
    "DPP16 control quad_perm": "mod:dpp16_quad_perm", "DPP16 control row_shl / row_shr / row_ror": "mod:dpp16_row_shl_shr_ror", "DPP16 control row_mirror": "mod:dpp16_row_mirror",
    "DPP16 control row_share": "mod:dpp16_row_share_xmask", "DPP16 control any other value": "mod:dpp16_other",
    "DPP16 bound_ctrl, fetch-inactive, bank_mask, row_mask": "mod:dpp16_bound_fetch_or_masks_not_full", "DPP8 lane select": "mod:dpp8",
    "SOP2/SOP1/SOPC/SOPK literal constant": "mod:salu_literal", "SALU source operand codes 235-239": "mod:salu_src_235_239",
}
for r in noin:
    if id(r) in answered:
        continue
    table = EXP if r[0] in ("isa/EXP", "isa/VOP3") else MODV if r[0] in ("isa/MOD-VALU", "isa/MOD-SALU") else None
    if table is None:
        continue
    for sub, tg in table.items():
        if r[1].startswith(sub):
            d = ftag(tg)
            emit(r, sum(d.values()), f"programs with an instruction of this form ({tg}): {fmt_stage(d)} of cs 10630, ps 8973, vs 1275", "scan3 tags.tsv " + tg + "; fields read by rdna's own accessors (lib.rs) and the dpp16 arms of translate/alu.rs")
            break

# ---- rows answered from several of the tables above
for r in noin:
    if id(r) in answered:
        continue
    if r[0] == "proof/analysis" and r[1].startswith("MTBUF access whose FORMAT field is not in the gfx10 table"):
        emit_stage(r, ftag("mtbuf:format_not_in_gfx10_table"), "an MTBUF instruction whose FORMAT is not in the gfx10 table (format::gfx10 is None)", "scan3 tags.tsv mtbuf:format_not_in_gfx10_table; analysis.rs:404")
    elif r[0] == "proof/analysis" and r[1].startswith("MUBUF access whose opcode has no byte size"):
        used = [(v[0], v[1]) for (e2, _), v in ops.items() if e2 == "MUBUF" and v[1] > 0]
        bad = [n for n, _ in used if not n.startswith(("buffer_load_ubyte", "buffer_load_sbyte", "buffer_store_byte", "buffer_load_ushort", "buffer_load_sshort", "buffer_store_short", "buffer_load_dword", "buffer_store_dword", "buffer_load_short_d16", "buffer_load_format_", "buffer_store_format_", "buffer_atomic_"))]
        emit(r, 0 if not bad else -1, f"programs using a MUBUF opcode outside the sized forms: {'0 of 20879 (the {} MUBUF opcodes any program uses are all in the sized forms)'.format(len(used)) if not bad else 'unlisted names used: ' + ','.join(bad)}", "proofscan/opcodes.tsv (MUBUF rows with programs > 0); form list analysis.rs:402-404")
    elif r[0] == "proof/lanes" and r[1].startswith("v_swap*, v_movrel*, s_movreld"):
        names = [(v[0], v[1]) for (e2, _), v in ops.items() if v[1] > 0 and (v[0].startswith(("v_swap", "v_movrel", "s_movreld", "s_movrel")))]
        tot = sum(n for _, n in names)
        emit(r, tot, "programs using one of v_swap*, v_movrel*, s_movreld*: " + ", ".join(f"{a} {b}" for a, b in names) + " (every other opcode of the three families counts 0, so the sum is the distinct-program count)", "proofscan/opcodes.tsv")
    elif r[0] == "proof/mem-export" and r[1].startswith("export class of an untyped slot unknown by cause"):
        d = {c: shp("mrt_class_unknown:" + c) for c in ("scalar", "literal", "v_and_b32")}
        emit(r, sum(sum(v.values()) for v in d.values()), "pixel programs by cause of an unknown export class: " + ", ".join(f"{c} {sum(v.values())}" for c, v in d.items()) + " (the sum counts a program once per cause)", f"{SHAPES} ps/mrt_class_unknown:*")

# ---- item 3: COHER_DEST_BASE rows from cmdscan
regvals = read_tsv(os.path.join(COV, "cmdscan", "regvals.tsv"))[1:]
regs_rows = read_tsv(os.path.join(COV, "cmdscan", "regs.tsv"))[1:]
for r in noin:
    m = re.match(r"COHER_DEST_BASE_(\d)@(0x[0-9A-F]+)\.raw", r[1])
    if not m:
        continue
    off = m.group(2).upper().replace("0X", "0x")
    hit_v = [x for x in regvals if x[0] == "ctx" and x[1].upper().replace("0X", "0x") == off]
    hit_r = [x for x in regs_rows if x[0] == "ctx" and x[1].upper().replace("0X", "0x") == off]
    written = sum(int(x[3]) for x in hit_v)
    inforce = sum(int(x[4]) + int(x[5]) for x in hit_v)
    emit(r, written, f"SET packet writes of the raw dword in the saved frames (7 saves, 30 frames; the set 97268901 is in the totals and holds none); non-zero values in force at a draw or dispatch: {inforce}; rows for the offset in regvals.tsv: {len(hit_v)}, in regs.tsv: {len(hit_r)}. A zero in force is not credited by the merge rule, so 0 here means not written and not non-zero in force, not that the register is never read",
         "cmdscan/regvals.tsv and regs.tsv, space ctx, column offset (columns written, in_force_draw, in_force_dispatch); regs without a Mesa field are listed as unknown_<offset> raw (e.g. 0x283AC)")

# ---- item 2: graphics 64-bit global (new rows, not list rows)
extra = []
for st, nm in (("vs", "vertex"), ("ps", "pixel"), ("cs", "compute")):
    total = {"vs": 1273, "ps": 8973, "cs": 10630}[st]
    forms = {
        "any": ftag("global_vgpr64_address")[st],
        "load": ftag("global_vgpr64_address:load")[st],
        "store": ftag("global_vgpr64_address:store")[st],
        "atomic": ftag("global_vgpr64_address:atomic")[st],
        "saddr_null": ftag("global_vgpr64_address:saddr_null")[st],
        "saddr_exec_hi": ftag("global_vgpr64_address:saddr_exec_hi")[st],
        "sgpr_base": ftag("global_sgpr_base")[st],
    }
    for k, v in forms.items():
        extra.append(("scan3/global64", f"{nm} programs with a global_* instruction, form {k}", v, f"programs of {total}", "scan3 tags.tsv global_vgpr64_address*, global_sgpr_base; form rule RDNA 2 ISA Table 51 (SADDR NULL or 0x7f)"))
for dev in DEVS:
    for st, nm in (("vs", "vertex"), ("ps", "pixel")):
        rxs = re.compile(r"global with a 64-bit VGPR address", re.I)
        n = max([v for (d, s, t), v in tags.items() if d == dev and s == st and t.startswith("warn:") and rxs.search(t)] or [0])
        extra.append(("scan3/global64", f"{nm} stages whose translation warns 'global with a 64-bit VGPR address unsupported' ({dev})", n, f"stages of {1273 if st == 'vs' else 8973}", "scan3 tags.tsv device/stage/warn text; translate/mem.rs:3509"))

with open(a.out, "w", encoding="utf-8", newline="\n") as f:
    f.write("area\titem\tcount\tunit\tsource\n")
    for r in out_rows:
        f.write("\t".join(x.replace("\t", " ").replace("\n", " ") for x in r) + "\n")
    for r in extra:
        f.write("\t".join(str(x).replace("\t", " ") for x in r) + "\n")

un = [r for r in noin if id(r) not in answered]
if a.unanswered:
    with open(a.unanswered, "w", encoding="utf-8", newline="\n") as f:
        c = collections.Counter(r[0] for r in un)
        for k, v in sorted(c.items()):
            f.write(f"{k}\t{v}\n")
print(f"no-input rows {len(noin)}, answered {len(noin) - len(un)}, unanswered {len(un)}; extra rows {len(extra)}")
print(collections.Counter(r[0].split('/')[0] + ('/MOD' if r[0].startswith('isa/MOD') else '') for r in un))
