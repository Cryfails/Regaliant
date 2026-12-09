#!/usr/bin/env python3
"""merge-cmdscan.py: adds up the raw runs of the cmdscan test (one file per save and frame) and decodes the
register and descriptor words into fields with the saved Mesa databases (read as data).

usage: python -I merge-cmdscan.py --raw <folder of <save>__f<N>.tsv> --public <coverage/public folder> --out <folder>

Writes packets.tsv, regs.tsv, desc.tsv, three.tsv, fmtuse.tsv and sources.md in --out (new files only; each
written as <name>.new and renamed). Test side only; reads nothing but its arguments' folders.

Field layouts: registers from public/mesa-registers/gfx103.json (register_mappings: `at` is the byte address
(DB_RENDER_CONTROL at 0x28000), `type_ref` names the field list in register_types);
descriptors from public/mesa-rsrc/gfx10-rsrc.json (SQ_IMG_RSRC_WORD*, SQ_BUF_RSRC_WORD*, SQ_IMG_SAMP_WORD*, the
`_gfx103` type where the file has one). A bit no field of the type names is the field UNNAMED (printed only
when set); a word with no type is the field w<k> (wide: counted, values not listed).
"""
import argparse
import collections
import json
import os
import sys

WIDE = 16  # fields wider than this many bits list no values: one row, value "*"
SPACES = {"0": "ctx", "1": "sh", "2": "uconfig"}


def load_regs(path):
    d = json.load(open(path, encoding="utf-8"))
    types = d["register_types"]
    by_addr = collections.defaultdict(list)
    for m in d["register_mappings"]:
        by_addr[m["map"]["at"]].append((m["name"], m.get("type_ref")))
    return types, by_addr


def fields_of(types, ref):
    if ref is None or ref not in types:
        return []
    return [(f["name"], f["bits"][0], f["bits"][1]) for f in types[ref]["fields"]]


def decode_word(word, fields, wname):
    """[(field, value)]: every named field, the unnamed set bits as UNNAMED, a typeless word as w<k> (wide)."""
    if not fields:
        return [(wname, word, 32)]
    out = []
    mask = 0
    for name, lo, hi in fields:
        width = hi - lo + 1
        m = (1 << width) - 1
        mask |= m << lo
        out.append((name, (word >> lo) & m, width))
    rest = word & ~mask & 0xFFFFFFFF
    if rest:
        out.append((wname + ".UNNAMED", rest, 32))
    return out


def desc_types(path):
    d = json.load(open(path, encoding="utf-8"))
    types = d["register_types"]
    pick = {}
    for m in d["register_mappings"]:
        if "gfx103" in m["chips"]:
            pick[m["name"]] = m.get("type_ref")
    return types, pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    regtypes, reg_by_addr = load_regs(os.path.join(a.public, "mesa-registers", "gfx103.json"))
    dtypes, dpick = desc_types(os.path.join(a.public, "mesa-rsrc", "gfx10-rsrc.json"))

    packets = collections.defaultdict(lambda: [0, set()])   # (op, field, value) -> [count, saves]
    regw = collections.defaultdict(lambda: [0, set()])      # (space, addr, value) -> ...
    regw_over = collections.defaultdict(lambda: [0, set()])
    pairw = [0]                                              # writes through LOAD_*_REG pair tables (inside regw)
    pairw_saves = set()
    inforce = collections.defaultdict(lambda: [0, 0, set()])  # (space, addr, value) -> draws, dispatches
    inforce_over = collections.defaultdict(lambda: [0, 0, set()])
    by_addr = collections.defaultdict(lambda: [0, set()])
    descs = collections.defaultdict(lambda: [0, set()])     # (stage, kind, flags, words) -> ...
    notread = collections.defaultdict(lambda: [0, set()])
    rt = collections.defaultdict(lambda: [0, set()])
    xs = collections.defaultdict(list)                       # (save, key) -> values per frame
    three = collections.defaultdict(int)                      # (save, row, metric, value) -> count
    consts = {}
    saves_all = set()
    frames_of = collections.defaultdict(list)

    held = []                                                 # in-force lines, filtered below once every file of a save is read
    files = sorted(f for f in os.listdir(a.raw) if f.endswith(".tsv"))
    for fn in files:
        tag = fn[:-4]
        save, _, frame = tag.rpartition("__f")
        saves_all.add(save)
        frames_of[save].append(frame)
        for line in open(os.path.join(a.raw, fn), encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            t = p[0]
            if t == "P":
                e = packets[(int(p[1], 16), p[2], p[3])]
                e[0] += int(p[4]); e[1].add(save)
            elif t == "W":
                e = regw[(int(p[1]), int(p[2], 16), int(p[3], 16))]
                e[0] += int(p[4]); e[1].add(save)
            elif t == "PW":
                # A write through a LOAD_*_REG pair table: a write like a SET write (zero rule, written count, seen).
                e = regw[(int(p[1]), int(p[2], 16), int(p[3], 16))]
                e[0] += int(p[4]); e[1].add(save)
                pairw[0] += int(p[4]); pairw_saves.add(save)
            elif t == "PWO":
                e = regw_over[(int(p[1]), int(p[2], 16))]
                e[0] += int(p[3]); e[1].add(save)
                pairw[0] += int(p[3]); pairw_saves.add(save)
            elif t == "WO":
                e = regw_over[(int(p[1]), int(p[2], 16))]
                e[0] += int(p[3]); e[1].add(save)
            elif t == "A":
                e = by_addr[(p[1], p[2], int(p[3], 16))]
                e[0] += int(p[4]); e[1].add(save)
            elif t == "I":
                held.append((save, int(p[1]), int(p[2], 16), int(p[3], 16), int(p[4]), int(p[5])))
            elif t == "IO":
                e = inforce_over[(int(p[1]), int(p[2], 16))]
                e[0] += int(p[3]); e[1] += int(p[4]); e[2].add(save)
            elif t == "D":
                words = tuple(int(x, 16) for x in p[4].split(",")) if p[4] else ()
                e = descs[(p[1], p[2], p[3], words)]
                e[0] += int(p[5]); e[1].add(save)
            elif t == "N":
                e = notread[(p[1], p[2])]
                e[0] += int(p[3]); e[1].add(save)
            elif t == "R":
                e = rt[(p[1], p[2])]
                e[0] += int(p[3]); e[1].add(save)
            elif t == "C":
                consts[p[1]] = (int(p[2]), int(p[3]), int(p[4]))
            elif t == "T":
                three[(save, p[1], p[2])] += int(p[3])
            elif t == "S":
                three[(save, "S#." + p[1] + "=" + p[2], "uses")] += int(p[3])
                three[(save, "S#." + p[1] + "=" + p[2], "commands_reading_one")] += int(p[4])
                three[(save, "S#." + p[1] + "=" + p[2], "distinct_S#")] += int(p[5])
            elif t == "X":
                xs[(save, p[1])].append((frame, p[2]))

    # The three named rows: the positions the run used must be the saved Mesa file's.
    t_rl = [f for f in dtypes["SQ_IMG_RSRC_WORD2"]["fields"] if f["name"] == "RESOURCE_LEVEL"][0]["bits"]
    s_fields = {f["name"]: f["bits"] for f in dtypes["SQ_IMG_SAMP_WORD0"]["fields"]}
    assert consts.get("T#.RESOURCE_LEVEL") == (2, t_rl[0], t_rl[1]), (consts, t_rl)
    assert consts.get("S#.ANISO_THRESHOLD") == (0, s_fields["ANISO_THRESHOLD"][0], s_fields["ANISO_THRESHOLD"][1])
    assert consts.get("S#.TRUNC_COORD") == (0, s_fields["TRUNC_COORD"][0], s_fields["TRUNC_COORD"][1])

    def sv(s):
        return ",".join(sorted(s))

    def write(name, header, rows):
        tmp = os.path.join(a.out, name + ".new")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write("\t".join(header) + "\n")
            for r in rows:
                f.write("\t".join(str(x) for x in r) + "\n")
        os.replace(tmp, os.path.join(a.out, name))

    # packets.tsv
    names = {0x1000: "HEADER"}
    # In-force values. The frame-start register file the reader starts from is the old core's whole file, zero where
    # nothing set a register, so a value of 0 in force proves nothing by itself: a zero is credited only when a SET packet or a
    # LOAD_*_REG pair table of the same save wrote that register to 0 (what CLEAR_STATE leaves in a register is not stated by a primary source here, so a
    # zero it implies is not credited). A non-zero value in force was set by a packet of this or an earlier frame (the seed) or is
    # one of the game's own Agc register defaults that CLEAR_STATE loads.
    zero_written = set((save, sp, ad) for (sp, ad, v), (n, sv_) in regw.items() if v == 0 for save in sv_)
    dropped_zero = 0
    for save, sp, ad, v, d, c in held:
        if v == 0 and (save, sp, ad) not in zero_written:
            dropped_zero += d + c
            continue
        e = inforce[(sp, ad, v)]
        e[0] += d; e[1] += c; e[2].add(save)
    rows = []
    for (o, f, v), (n, s) in sorted(packets.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]).zfill(12))):
        rows.append(("0x%X" % o, names.get(o, ""), f, v, n, sv(s)))
    write("packets.tsv", ["opcode", "name", "field", "value", "count", "saves"], rows)
    # registers named by address in packets (A lines): into packets.tsv's sibling table inside regs.tsv as how=addressed
    # regs.tsv
    reg_stats = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, set()]))  # (space, addr) -> value -> [written, draws, disp, saves]
    for (sp, ad, v), (n, s) in regw.items():
        e = reg_stats[(sp, ad)][v]; e[0] += n; e[3] |= s
    for (sp, ad, v), (d, c, s) in inforce.items():
        e = reg_stats[(sp, ad)][v]; e[1] += d; e[2] += c; e[3] |= s
    rows = []
    for (sp, ad) in sorted(reg_stats):
        cands = reg_by_addr.get(ad) or [("unknown_%#x" % ad, None)]
        for rname, ref in cands:
            fields = fields_of(regtypes, ref)
            acc = collections.defaultdict(lambda: [0, 0, 0, set(), set()])  # (field, value) -> written, draws, disp, saves, distinct
            for v, (w, d, c, s) in reg_stats[(sp, ad)].items():
                for fname, fv, width in (decode_word(v, fields, "raw") if fields else [("raw", v, 32)]):
                    key = (fname, fv if width <= WIDE else "*")
                    e = acc[key]
                    e[0] += w; e[1] += d; e[2] += c; e[3] |= s; e[4].add(v)
            for (fname, fv), (w, d, c, s, dist) in sorted(acc.items(), key=lambda kv: (kv[0][0], str(kv[0][1]).zfill(12))):
                valtxt = fv if fv == "*" else ("%d" % fv)
                for how, n in (("written", w), ("in_force_draw", d), ("in_force_dispatch", c)):
                    if n:
                        rows.append((SPACES[str(sp)], "0x%X" % ad, rname, fname, valtxt, how, n, sv(s) if s else ""))
    for (sp, ad), (n, s) in sorted(regw_over.items()):
        rows.append((SPACES[str(sp)], "0x%X" % ad, (reg_by_addr.get(ad) or [("unknown", None)])[0][0], "raw", "other(past the %d value cap)" % 4096, "written", n, sv(s)))
    for (sp, ad), (d, c, s) in sorted(inforce_over.items()):
        for how, n in (("in_force_draw", d), ("in_force_dispatch", c)):
            if n:
                rows.append((SPACES[str(sp)], "0x%X" % ad, (reg_by_addr.get(ad) or [("unknown", None)])[0][0], "raw", "other(past the %d value cap)" % 4096, how, n, sv(s)))
    for (kind, sp, ad), (n, s) in sorted(by_addr.items()):
        nm = (reg_by_addr.get(ad) or [("unknown", None)])[0][0] if sp != "none" else ""
        rows.append((SPACES.get(sp, sp), "0x%X" % ad, nm, "named_by_" + kind, "-", "addressed", n, sv(s)))
    write("regs.tsv", ["space", "offset", "register", "field", "value", "how", "count", "saves"], rows)

    # regvals.tsv: the register values as counted (fill-seen.py tests any bit range against these)
    rows = []
    for (sp, ad) in sorted(reg_stats):
        for v, (w, d, c, s) in sorted(reg_stats[(sp, ad)].items()):
            rows.append((SPACES[str(sp)], "0x%X" % ad, "0x%08X" % v, w, d, c, sv(s)))
    for (sp, ad), (n, s) in sorted(regw_over.items()):
        rows.append((SPACES[str(sp)], "0x%X" % ad, "other", n, 0, 0, sv(s)))
    for (sp, ad), (d, c, s) in sorted(inforce_over.items()):
        rows.append((SPACES[str(sp)], "0x%X" % ad, "other", 0, d, c, sv(s)))
    write("regvals.tsv", ["space", "offset", "value", "written", "in_force_draw", "in_force_dispatch", "saves"], rows)

    # descwords.tsv: the distinct raw descriptors (stage added up)
    dw = collections.defaultdict(lambda: [0, set()])
    for (stage, kind, flags, words), (n, s) in descs.items():
        e = dw[(kind, flags, words)]; e[0] += n; e[1] |= s
    rows = [(k, fl, ",".join("%08x" % x for x in w), n, sv(s)) for (k, fl, w), (n, s) in sorted(dw.items())]
    write("descwords.tsv", ["kind", "flags", "words", "uses", "saves"], rows)

    # desc.tsv
    word_types = {
        "T#": [dpick.get("SQ_IMG_RSRC_WORD%d" % k) for k in range(8)],
        "T#table": [dpick.get("SQ_IMG_RSRC_WORD%d" % k) for k in range(8)],
        "V#": [dpick.get("SQ_BUF_RSRC_WORD%d" % k) for k in range(4)],
        "S#": [dpick.get("SQ_IMG_SAMP_WORD%d" % k) for k in range(4)],
    }
    agg = collections.defaultdict(lambda: [0, set(), set()])  # (kind, flags, field, value) -> count, saves, distinct raw
    kinds_seen = collections.defaultdict(lambda: [0, set()])
    for (stage, kind, flags, words), (n, s) in descs.items():
        kinds_seen[(kind, flags)][0] += n; kinds_seen[(kind, flags)][1] |= s
        if kind not in word_types:
            continue
        for k, w in enumerate(words):
            tref = word_types[kind][k]
            for fname, fv, width in decode_word(w, fields_of(dtypes, tref), "w%d" % k):
                fq = fname if fname == "w%d" % k or fname.startswith("w%d." % k) else "w%d.%s" % (k, fname)
                key = (kind, flags, fq, fv if width <= WIDE else "*")
                e = agg[key]
                e[0] += n; e[1] |= s; e[2].add(words)
    rows = []
    for (kind, flags, f, v), (n, s, dist) in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], str(kv[0][3]).zfill(12))):
        rows.append((kind, flags, f, v, n, len(dist), sv(s)))
    for (kind, flags), (n, s) in sorted(kinds_seen.items()):
        rows.append((kind, flags, "(uses)", "-", n, "", sv(s)))
    for (stage, why), (n, s) in sorted(notread.items()):
        rows.append(("not_read", stage, why, "-", n, "", sv(s)))
    write("desc.tsv", ["kind", "flags", "field", "value", "count", "distinct_descriptors", "saves"], rows)

    # fmtuse.tsv: the bound colour and depth targets, decoded from the raw register values
    def rt_fields(regname, val):
        ref = [r for (n, r) in [(m[0], m[1]) for lst in reg_by_addr.values() for m in lst] if n == regname]
        return {n: v for n, v, _ in decode_word(val, fields_of(regtypes, ref[0]) if ref else [], "raw")}
    rows = []
    for (kind, v), (n, s) in sorted(rt.items()):
        if kind == "color":
            f = rt_fields("CB_COLOR0_INFO", int(v, 16))
            keys = ["FORMAT=%d" % f["FORMAT"], "FORMAT=%d,NUMBER_TYPE=%d" % (f["FORMAT"], f["NUMBER_TYPE"]), "FORMAT=%d,NUMBER_TYPE=%d,COMP_SWAP=%d" % (f["FORMAT"], f["NUMBER_TYPE"], f["COMP_SWAP"]),
                    "COMP_SWAP=%d" % f["COMP_SWAP"], "ENDIAN=%d" % f["ENDIAN"], "NUMBER_TYPE=%d" % f["NUMBER_TYPE"]]
            for key in keys:
                rows.append(("rt_color", key, n, sv(s)))
        else:
            z, st = (int(x, 16) for x in v.split(":"))
            fz = rt_fields("DB_Z_INFO", z)
            fs = rt_fields("DB_STENCIL_INFO", st)
            rows.append(("depth", "Z_FORMAT=%d" % fz.get("FORMAT", 0), n, sv(s)))
            rows.append(("depth", "STENCIL_FORMAT=%d" % fs.get("FORMAT", 0), n, sv(s)))
    write("fmtuse.tsv", ["use", "key", "count", "saves"], rows)

    # three.tsv
    rows = [(s, r, m, c) for (s, r, m), c in sorted(three.items())]
    write("three.tsv", ["save", "row", "metric", "count"], rows)

    # sources.md
    lines = ["# cmdscan sources (generated by merge-cmdscan.py)", "",
             "Inputs read, one run per save and frame; each run reads the save's cmd-<frame>.nftrace (the command buffers as saved, raw),",
             "regs-<frame>.bin (the queues' registers at the frame start), meta.txt and blocks.idx/blocks.bin (the memory the streams point at),",
             "and the reader walks the frame over those blocks mapped into the scan process (CPU only, no GPU device).", "",
             "| run | packets | buffers (records) | words | commands (draws, dispatches) | blocks mapped | bytes mapped | programs decoded | seconds | notes |", "|---|---|---|---|---|---|---|---|---|---|"]
    for fn in files:
        tag = fn[:-4]
        save, _, frame = tag.rpartition("__f")
        g = lambda k: ",".join(v for fr, v in xs.get((save, k), []) if fr == frame)
        lines.append("| %s | %s | %s | %s | %s, %s | %s | %s | %s | %s | regs_seeded=%s, packets cut by buffer end %s, words after chained IB %s |" % (
            tag, g("packets"), g("records"), g("words"), g("draws"), g("dispatches"), g("blocks_mapped"), g("bytes_mapped"), g("distinct_programs_decoded"), g("scan_seconds"),
            g("regs_seeded"), g("packets_cut_by_buffer_end"), g("words_after_chained_ib")))
    probs = collections.Counter()
    for (save, k), vs in xs.items():
        if k.startswith("map_problem:"):
            probs[k] += len(vs)
    pt = collections.Counter()
    for (save, k), vs in xs.items():
        if k.startswith("pair_tables_") or k.startswith("pair_entries_"):
            pt[k] += sum(int(v) for _, v in vs)
    lines += ["", "Pair tables over all runs: " + (", ".join("%s %d" % kv for kv in sorted(pt.items())) or "none (runs of an older tool)")]
    lines += ["", "Map problems (blocks the save could not give): " + (", ".join("%s x%d" % kv for kv in sorted(probs.items())) or "none"), ""]
    lines += ["Field layouts: registers public/mesa-registers/gfx103.json (%d register types), descriptors public/mesa-rsrc/gfx10-rsrc.json. Packet fields: PAL pm4 headers, quoted in the tool's FIELDS table." % len(regtypes), ""]
    lines += ["Not read or not decided:",
              "- A register value of 0 in force counts only when a SET packet or a LOAD_*_REG pair table of the same save wrote that register to 0; the old core's frame-start register file is zero where nothing set a register, so a seeded zero proves nothing (%d command-register credits dropped for that)." % dropped_zero,
              "- Packet scan reads buffers as saved: a packet a COND_EXEC would skip, or one behind a REWIND, is counted as written; words after a chained indirect buffer are not read (counted above).",
              "- Register values loaded by LOAD_*_REG pair tables (title layout: pairs in memory) are writes (PW lines): each table is read from the frame-start memory of the save's file host, as the state walk's reader reads it, and every pair is counted like a SET write (zero rule, written count). A table not mapped, on a page the CPU rewrote in this frame, or with any entry past the register file of its space (the reader drops such an entry; the table may not be a register table at that address in the frame-start memory) is not credited, whole table (counts under X pair_tables_* and X pair_entries_*). Pair writes counted: %d (saves %s)." % (pairw[0], sv(pairw_saves)),
              "- A resolved descriptor whose words are all zero is listed under not_read as `*_all_zero_words`: the stage decode places an all-zero descriptor for one a shader of the frame wrote (gpu-written, not resolvable on CPU) and a real all-zero descriptor is the same words.",
              "- Descriptor reads are per draw or dispatch and per resource the program reads (the stage decode of the native replay); a stage that failed to prepare is listed under not_read by its refusal name.",
              "- SET_SH_REG_OFFSET (indirect SH write), the vs/gs/hs/ls programs' descriptors (not decoded by the stage decode here) are named, not read."]
    tmp = os.path.join(a.out, "sources.md.new")
    open(tmp, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    os.replace(tmp, os.path.join(a.out, "sources.md"))
    print("merged %d runs of %d saves" % (len(files), len(saves_all)))


if __name__ == "__main__":
    sys.exit(main())
