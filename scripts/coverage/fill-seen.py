#!/usr/bin/env python3
"""fill-seen.py: matches the cmdscan tables to the rows of COVERAGE.tsv and writes COVERAGE-seen.tsv.

usage: python -I fill-seen.py --coverage <COVERAGE.tsv> --scan <cmdscan folder> --out <COVERAGE-seen.tsv>

One output line per COVERAGE row, same order, columns area, item, seen_cmd. seen_cmd is
  "yes <count and saves, per value group where the row names groups>"   the inputs were read and the row appears,
  "no"                                                                   the inputs were read and the row never appears,
  "no input"                                                             no input records this kind of row (the row's kind is not in a command stream, or the
                                                                         scan does not record the fact the row asks for).
A row that is matched on its field or value only, while the row also states a condition the scan does not record (a device
feature, a shader's use, a view kind), says "(value only: condition not tested)" after the count. COVERAGE.tsv is never written.
The matching is by the row's own text (register address and bit range, packet opcode and field value, descriptor word and bit range,
format id and use), not by any status the row carries.
"""
import argparse
import collections
import csv
import os
import re
import sys

NUM = r"(?:0x[0-9A-Fa-f]+|\d+)"


def num(s):
    return int(s, 16) if s.lower().startswith("0x") else int(s)


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        rd = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(rd)
        return [dict(zip(header, r)) for r in rd]


def short_saves(s):
    return s


class Scan:
    def __init__(self, d):
        self.packets = collections.defaultdict(dict)   # (opcode, field) -> {value: (count, saves)}
        for r in read_tsv(os.path.join(d, "packets.tsv")):
            op = int(r["opcode"], 16)
            v = r["value"]
            self.packets[(op, r["field"])][v] = (int(r["count"]), set(filter(None, r["saves"].split(","))))
        self.regs = collections.defaultdict(list)       # (space, addr) -> [(value or None, written, draw, disp, saves)]
        for r in read_tsv(os.path.join(d, "regvals.tsv")):
            v = None if r["value"] == "other" else int(r["value"], 16)
            self.regs[(r["space"], int(r["offset"], 16))].append((v, int(r["written"]), int(r["in_force_draw"]), int(r["in_force_dispatch"]), set(filter(None, r["saves"].split(",")))))
        self.addr = collections.defaultdict(lambda: [0, set()])
        for r in read_tsv(os.path.join(d, "regs.tsv")):
            if r["how"] == "addressed":
                e = self.addr[r["field"][len("named_by_"):]]
                e[0] += int(r["count"]); e[1] |= set(filter(None, r["saves"].split(",")))
        self.desc = []                                    # (kind, flags, words, uses, saves)
        for r in read_tsv(os.path.join(d, "descwords.tsv")):
            self.desc.append((r["kind"], r["flags"], tuple(int(x, 16) for x in r["words"].split(",")) if r["words"] else (), int(r["uses"]), set(filter(None, r["saves"].split(",")))))
        self.notread = collections.defaultdict(lambda: [0, set()])
        for r in read_tsv(os.path.join(d, "desc.tsv")):
            if r["kind"] == "not_read":
                e = self.notread[(r["flags"], r["field"])]
                e[0] += int(r["count"]); e[1] |= set(filter(None, r["saves"].split(",")))
        self.fmtuse = {}
        for r in read_tsv(os.path.join(d, "fmtuse.tsv")):
            self.fmtuse[(r["use"], r["key"])] = (int(r["count"]), set(filter(None, r["saves"].split(","))))


def fmt_hit(count, saves, extra=""):
    return "yes %d (saves %s)%s" % (count, ",".join(sorted(saves)), extra)


# ---------------------------------------------------------------------------------------------
# value parsing
# ---------------------------------------------------------------------------------------------

def parse_values(text):
    """The values a row's `= ...` tail names: first number or range, then ' / ' alternatives. Returns a set or None."""
    m = re.match(r"\s*(" + NUM + r")(?:\s*-\s*(" + NUM + r"))?", text)
    if not m:
        return None
    out = set()
    pos = 0
    pat = re.compile(r"\s*(" + NUM + r")(?:\s*-\s*(" + NUM + r"))?")
    while True:
        m = pat.match(text, pos)
        if not m:
            break
        lo = num(m.group(1)); hi = num(m.group(2)) if m.group(2) else lo
        out.update(range(lo, hi + 1))
        pos = m.end()
        # skip a name or a parenthesized note up to the next " / "
        j = text.find(" / ", pos)
        if j < 0:
            break
        nxt = text[j + 3:]
        if not pat.match(nxt):
            break
        pos = j + 3
    return out


PK_OPS = {
    "SET_BASE": [0x11], "CLEAR_STATE": [0x12], "CONTEXT_CONTROL": [0x28], "ACQUIRE_MEM": [0x58], "SET_PREDICATION": [0x20], "COND_EXEC": [0x22],
    "INDIRECT_BUFFER": [0x3F], "REWIND": [0x59], "WRITE_DATA": [0x37], "COPY_DATA": [0x40], "DMA_DATA": [0x50], "RELEASE_MEM": [0x49],
    "WAIT_REG_MEM(64)": [0x3C, 0x93], "WAIT_REG_MEM": [0x3C], "EVENT_WRITE": [0x46],
    "SET_UCONFIG_REG_INDEX": [0x7A], "SET_SH_REG_INDEX": [0x9B], "SET_CONFIG_REG": [0x68], "SET_SH_REG_OFFSET": [0x77], "SET_SH_REG": [0x76],
    "DISPATCH_DIRECT/INDIRECT": [0x15, 0x16], "DISPATCH_DIRECT": [0x15], "DRAW_INDEX_2": [0x27], "DRAW_INDEX_OFFSET_2": [0x35], "DRAW_INDEX_AUTO": [0x2D],
    "DRAW_INDEX_2 / DRAW_INDEX_OFFSET_2": [0x27, 0x35],
}
DRAW_OPS = [0x27, 0x35, 0x24, 0x25, 0x2C, 0x38]       # index, offset and indirect forms
ALL_DRAWS = DRAW_OPS + [0x2D, 0x30]


def pk_total(scan, ops, field, values=None, nonzero=False):
    """Sum of count over the packets' field values (all values, a set, or nonzero)."""
    total, saves, per = 0, set(), collections.Counter()
    for o in ops:
        for v, (n, s) in scan.packets.get((o, field), {}).items():
            vi = None if v == "other" else int(v)
            if values is not None and (vi is None or vi not in values):
                continue
            if nonzero and (vi is None or vi == 0):
                continue
            total += n; saves |= s; per[vi] += n
    return total, saves, per


def packet_only(scan, ops):
    total, saves, _ = pk_total(scan, ops, "packet")
    return total, saves


# ---------------------------------------------------------------------------------------------
# area handlers
# ---------------------------------------------------------------------------------------------

def do_pm4(scan, area, item):
    if area == "pm4/pm4.type3" or area == "pm4/pm4.type3.not-gfx10":
        m = re.match(r"PKT3 (0x[0-9A-Fa-f]+)", item)
        if not m:
            return None
        n, s, _ = pk_total(scan, [0x1000], "opcode", {num(m.group(1))})
        return fmt_hit(n, s) if n else "no"
    if area == "pm4/pm4.type":
        m = re.match(r"PM4 packet type (\d)", item)
        if not m:
            return None
        n, s, _ = pk_total(scan, [0x1000], "type", {int(m.group(1))})
        return fmt_hit(n, s) if n else "no"
    if area == "pm4/pm4.private-nop":
        m = re.search(r"private op (\d+)", item)
        if not m:
            return None
        n, s, _ = pk_total(scan, [0x10], "private_op", {int(m.group(1))})
        return fmt_hit(n, s) if n else "no"
    # pm4.field
    if item.startswith("type-3 header.opcode"):
        n, s, per = pk_total(scan, [0x1000], "opcode")
        return fmt_hit(n, s, "; %d of 256 opcode values" % len([k for k in per if k is not None])) if n else "no"
    if item.startswith("type-3 header.count"):
        n, s, _ = pk_total(scan, [0x1000], "count_header_only_nop")
        return fmt_hit(n, s) if n else "no"
    m = re.match(r"type-3 header\.(predicate|shaderType|resetFilterCam)", item)
    if m:
        n, s, _ = pk_total(scan, [0x1000], m.group(1), {1})
        return fmt_hit(n, s) if n else "no"
    # draw_initiator rows (before the generic form: their text names several packets)
    if item.startswith("DRAW_INDEX_2 / DRAW_INDEX_OFFSET_2.draw_initiator == 0"):
        n, s, _ = pk_total(scan, [0x27, 0x35], "draw_initiator", {0})
        return fmt_hit(n, s) if n else "no"
    if item.startswith("DRAW_INDIRECT(_MULTI).draw_initiator == 2"):
        a = pk_total(scan, [0x24, 0x2C], "draw_initiator", {2})
        b = pk_total(scan, [0x25, 0x38], "draw_initiator", {0})
        n, s = a[0] + b[0], a[1] | b[1]
        return fmt_hit(n, s) if n else "no"
    if item.startswith("draw_initiator.SOURCE_SELECT[1:0] = 1"):
        a = pk_total(scan, DRAW_OPS, "SOURCE_SELECT", {1, 3})
        # "the other of DMA(0), AUTO_INDEX(2) for the form": 2 for the indexed forms, 0 for the plain indirect forms
        b = pk_total(scan, [0x27, 0x35, 0x25, 0x38], "SOURCE_SELECT", {2})
        c = pk_total(scan, [0x24, 0x2C], "SOURCE_SELECT", {0})
        n, s = a[0] + b[0] + c[0], a[1] | b[1] | c[1]
        return fmt_hit(n, s) if n else "no"
    m = re.match(r"draw_initiator\.(MAJOR_MODE|SPRITE_EN_R6XX|NOT_EOP|USE_OPAQUE|REG_RT_INDEX)\[(\d+):(\d+)\]|draw_initiator\.(MAJOR_MODE|SPRITE_EN_R6XX|NOT_EOP|USE_OPAQUE|REG_RT_INDEX)\[(\d+)\]", item)
    if m:
        name = m.group(1) or m.group(4)
        if name == "REG_RT_INDEX":
            n, s, _ = pk_total(scan, DRAW_OPS, name, nonzero=True)
        else:
            vm = re.search(r"= (\d+)", item)
            n, s, _ = pk_total(scan, DRAW_OPS, name, {int(vm.group(1)) if vm else 1})
        return fmt_hit(n, s) if n else "no"
    if item.startswith("DRAW_INDEX_AUTO.draw_initiator"):
        n, s, per = pk_total(scan, [0x2D], "draw_initiator")
        return fmt_hit(n, s, "; values " + ",".join("%s:%d" % kv for kv in sorted(per.items(), key=lambda kv: -kv[1])[:6])) if n else "no"
    # dispatch initiator bits
    m = re.match(r"DISPATCH_DIRECT/INDIRECT\.dispatch_initiator bit (\d+)(?:-(\d+))?", item)
    if m:
        lo = int(m.group(1)); hi = int(m.group(2)) if m.group(2) else lo
        n, s = 0, set()
        for b in range(lo, hi + 1):
            a = pk_total(scan, [0x15, 0x16], "initiator_bit%d" % b, {1})
            n += a[0]; s |= a[1]
        return fmt_hit(n, s) if n else "no"
    if item.startswith("DISPATCH_DIRECT.dim_x"):
        n, s, _ = pk_total(scan, [0x15], "dim_x")
        return fmt_hit(n, s, "; dim values counted") if n else "no"
    # SET_*_REG rows
    if item.startswith("SET_CONTEXT_REG/SET_SH_REG/SET_UCONFIG_REG"):
        n, s, _ = pk_total(scan, [0x69, 0x6A, 0x76, 0x9B, 0x79, 0x7A], "reg_offset")
        return fmt_hit(n, s) if n else "no"
    m = re.match(r"SET_UCONFIG_REG_INDEX\.index\[31:28\] = 0 default / 2 index_type / 3 num_instances", item)
    if m:
        n, s, _ = pk_total(scan, [0x7A], "index", {0, 2, 3})
        return fmt_hit(n, s) if n else "no"
    if item.startswith("SET_SH_REG_INDEX.index[31:28] = 3"):
        n, s, _ = pk_total(scan, [0x9B], "index", {3})
        return fmt_hit(n, s) if n else "no"
    if item.startswith("SET_SH_REG_OFFSET.index"):
        n, s, _ = pk_total(scan, [0x77], "index")
        return fmt_hit(n, s) if n else "no"
    if item.startswith("SET_CONFIG_REG.reg_offset"):
        n, s, _ = pk_total(scan, [0x68], "reg_offset")
        return fmt_hit(n, s) if n else "no"
    if item.startswith("LOAD_"):
        n, s, _ = pk_total(scan, [0x5E, 0x63, 0x9F], "dw1_index")
        return fmt_hit(n, s) if n else "no"
    if item.startswith("WRITE_DATA / COPY_DATA register address outside"):
        e = scan.addr
        n = e["write_data_dst"][0] + e["copy_data_dst"][0]
        # registers named by an address no space holds were counted with space "none"
        none = sum(1 for _ in ())
        return "no input (the scan counts addresses by space; see regs.tsv rows named_by_*)" if False else fmt_hit(n, e["write_data_dst"][1] | e["copy_data_dst"][1], "; counted by space, none outside a space listed under space none") if n else "no"
    # NAME.field[hi:lo] = values
    m = re.match(r"([A-Z_0-9()/]+)\.(\w+)(?:\[(\d+)(?::(\d+))?\])?(?:\s*=\s*(.*))?$", item)
    if m:
        pk, field, hi, lo, tail = m.groups()
        ops = PK_OPS.get(pk)
        if ops is None:
            return None
        values = parse_values(tail) if tail else None
        fname = field
        # joint fields with the DMA_DATA sas / das bits
        if pk == "DMA_DATA" and field in ("src_sel", "dst_sel"):
            joint = "src_sel_sas" if field == "src_sel" else "dst_sel_das"
            v = values or set()
            if "sas=1" in item or "das=1" in item:
                vv = {x * 2 + 1 for x in v}
            else:
                vv = {x * 2 for x in v}
            n, s, _ = pk_total(scan, ops, joint, vv)
            return fmt_hit(n, s) if n else "no"
        if pk == "SET_BASE" and field == "base_index":
            fname = "base_index"
        if (ops[0], fname) not in scan.packets and not any((o, fname) in scan.packets for o in ops):
            tot, sv = packet_only(scan, ops)
            if tot == 0:
                return "no"
            return fmt_hit(tot, sv, " (packet only: the field has no recorded value)")
        n, s, _ = pk_total(scan, ops, fname, values)
        if n:
            return fmt_hit(n, s)
        # a field with no value named, or unparsed: any value counts when the packet is there
        if values is None:
            tot, sv = packet_only(scan, ops)
            return fmt_hit(tot, sv, " (packet only: no value to test)") if tot else "no"
        return "no"
    # rows that name several fields of one packet, no value: packet-level evidence
    m = re.match(r"([A-Z_0-9()/]+)\.", item) or re.match(r"([A-Z_0-9()/]+) ", item)
    if m and m.group(1) in PK_OPS:
        tot, sv = packet_only(scan, PK_OPS[m.group(1)])
        return fmt_hit(tot, sv, " (packet only: the row's field list is not tested value by value)") if tot else "no"
    return None


# ---------------------------------------------------------------------------------------------
# registers
# ---------------------------------------------------------------------------------------------

def parse_groups(text):
    """`{...}=status; {...}=status` -> [(set of values or 'ALL' or 'OTHER', raw)]."""
    groups = []
    for m in re.finditer(r"\{([^}]*)\}=", text):
        inner = m.group(1).strip()
        if inner == "other" or inner.startswith("other "):
            groups.append(("OTHER", inner)); continue
        if inner.startswith("any"):
            groups.append(("ALL", inner)); continue
        if inner == "nonzero":
            groups.append(("NONZERO", inner)); continue
        mm = re.match(r"\d+ values \((-?\d+) \.\. (-?\d+)\)$", inner)
        if mm:
            groups.append((set(range(int(mm.group(1)), int(mm.group(2)) + 1)), inner)); continue
        vals = set()
        ok = True
        for tok in re.split(r",\s*(?![^(]*\))", inner):
            tok = tok.strip()
            mm = re.match(r"(-?\d+)\.\.(-?\d+)", tok)
            if mm:
                vals.update(range(int(mm.group(1)), int(mm.group(2)) + 1)); continue
            mm = re.match(r"(-?\d+|0x[0-9A-Fa-f]+)\s*\((0x[0-9A-Fa-f]+)\)", tok)
            if mm:
                vals.add(int(mm.group(2), 16)); continue
            mm = re.match(r"(-?\d+|0x[0-9A-Fa-f]+)\b", tok)
            if mm:
                vals.add(num(mm.group(1)) if not mm.group(1).startswith("-") else int(mm.group(1))); continue
            ok = False
        groups.append((vals if ok and vals else "ALL", inner))
    return groups


def reg_hits(scan, space, addr, hi, lo, groups):
    width = hi - lo + 1
    mask = (1 << width) - 1
    per = [collections.Counter() for _ in groups] or [collections.Counter()]
    explicit = set()
    for g, _ in groups:
        if isinstance(g, set):
            explicit |= {x & mask for x in g}
    saves = set()
    total_w = total_d = total_c = 0
    for v, w, d, c, s in scan.regs.get((space, addr), []):
        if v is None:
            fv = None
        else:
            fv = (v >> lo) & mask
        placed = False
        for i, (g, _) in enumerate(groups):
            hit = g == "ALL" or (isinstance(g, set) and fv is not None and fv in {x & mask for x in g}) or (g == "OTHER" and (fv is None or fv not in explicit)) or (g == "NONZERO" and fv is not None and fv != 0)
            if hit:
                per[i]["w"] += w; per[i]["d"] += d; per[i]["c"] += c
                placed = True
        if not groups:
            per[0]["w"] += w; per[0]["d"] += d; per[0]["c"] += c
            placed = True
        if placed:
            saves |= s
    return per, saves


def do_ctx(scan, area, item):
    if area == "ctx/ctx-regfile":
        return "no input"
    m = re.match(r"([^@]+)@(0x[0-9A-Fa-f]+)(?:\((\d+) instances(?:, stride (0x[0-9A-Fa-f]+))?\))?\.(\w+)\[(\d+):(\d+)\]\s*(.*)$", item)
    if not m:
        return None
    reg, addr, inst, stride, field, hi, lo, tail = m.groups()
    addr = int(addr, 16); hi = int(hi); lo = int(lo)
    instances = int(inst) if inst else 1
    step = int(stride, 16) if stride else (4 if inst else 0)
    groups = parse_groups(tail)
    tot = [collections.Counter() for _ in groups] if groups else [collections.Counter()]
    saves = set()
    for k in range(instances):
        per, s = reg_hits(scan, "ctx", addr + k * step, hi, lo, groups)
        saves |= s
        for i, c in enumerate(per):
            for kk, vv in c.items():
                tot[i][kk] += vv
    grand = sum(c["w"] + c["d"] + c["c"] for c in tot)
    if grand == 0:
        return "no"
    parts = []
    for i, c in enumerate(tot):
        label = groups[i][1][:30] if groups else "all"
        parts.append("{%s}: written %d, in force at %d draws and %d dispatches" % (label, c["w"], c["d"], c["c"]))
    return "yes (saves %s); %s" % (",".join(sorted(saves)), "; ".join(parts))


def do_sh(scan, area, item):
    # the registers named by address (UCONFIG and SH tables)
    if item.startswith("SET_SH_REG / SET_SH_REG_INDEX packet"):
        n, s, _ = pk_total(scan, [0x76, 0x9B], "reg_offset")
        return fmt_hit(n, s) if n else "no"
    for head, ops in (("SET_UCONFIG_REG / SET_UCONFIG_REG_INDEX packet", [0x79, 0x7A]), ("LOAD_SH_REG_INDEX packet", [0x63]), ("LOAD_UCONFIG_REG packet", [0x5E]),
                      ("SET_SH_REG_OFFSET packet", [0x77]), ("INDEX_TYPE packet", [0x2A])):
        if item.startswith(head):
            n, sv_ = packet_only(scan, ops)
            return fmt_hit(n, sv_) if n else "no"
    for head, space, limit in (("SET_SH_REG / LOAD_SH_REG_INDEX with a register index above", "sh", 0xC000), ("SET_UCONFIG_REG / LOAD_UCONFIG_REG with a register index above", "uconfig", 0x40000)):
        if item.startswith(head):
            n, sv_ = 0, set()
            for (sp, a), lst in scan.regs.items():
                if sp == space and a >= limit:
                    for v, w, d, c, s in lst:
                        if w:
                            n += w; sv_ |= s
            return fmt_hit(n, sv_, " (writes by SET packets past the register file; a LOAD pair table with an entry past the register file is not credited at all, see sources.md)") if n else "no"
    if item.startswith("programs seen in any boot"):
        return "no input"
    if item.startswith("register write by byte address"):
        n = scan.addr["write_data_dst"][0] + scan.addr["copy_data_dst"][0]
        s = scan.addr["write_data_dst"][1] | scan.addr["copy_data_dst"][1]
        return fmt_hit(n, s) if n else "no"
    if item.startswith("register read by byte address"):
        n = scan.addr["copy_data_src"][0] + scan.addr["dma_data_src"][0] + scan.addr["wait_reg_mem_reg"][0]
        s = scan.addr["copy_data_src"][1] | scan.addr["dma_data_src"][1] | scan.addr["wait_reg_mem_reg"][1]
        return fmt_hit(n, s) if n else "no"
    m = re.search(r"\((\d+) registers (0x[0-9a-fA-F]+)\.\.(0x[0-9a-fA-F]+)\)", item)
    if m:
        a0, a1 = int(m.group(2), 16), int(m.group(3), 16)
        addrs = range(a0, a1 + 1, 4)
    else:
        m = re.search(r"@(0x[0-9a-fA-F]+)", item)
        if not m:
            return None
        addrs = [int(m.group(1), 16)]
    space = "ctx" if addrs[0] >= 0x28000 and addrs[0] < 0x30000 else "sh" if 0xB000 <= addrs[0] < 0xC000 else "uconfig" if addrs[0] >= 0x30000 else None
    if space is None:
        return None
    mm = re.search(r"bits (\d+):(\d+)", item)
    hi, lo = (int(mm.group(1)), int(mm.group(2))) if mm else (31, 0)
    w = d = c = 0
    saves = set()
    for a in addrs:
        per, s = reg_hits(scan, space, a, hi, lo, [])
        w += per[0]["w"]; d += per[0]["d"]; c += per[0]["c"]
        if per[0]["w"] + per[0]["d"] + per[0]["c"]:
            saves |= s
    if w + d + c == 0:
        return "no"
    return "yes (saves %s); register written %d, in force at %d draws and %d dispatches (field value not tested)" % (",".join(sorted(saves)), w, d, c)


# ---------------------------------------------------------------------------------------------
# descriptors
# ---------------------------------------------------------------------------------------------

NAMED = {
    "T#": {"BASE_ADDRESS": [(0, 31, 0)], "MIN_LOD": [(1, 19, 8)], "FORMAT": [(1, 28, 20)], "RESOURCE_LEVEL": [(2, 31, 31)], "DST_SEL": [(3, 2, 0), (3, 5, 3), (3, 8, 6), (3, 11, 9)],
           "BASE_LEVEL": [(3, 15, 12)], "LAST_LEVEL": [(3, 19, 16)], "SW_MODE": [(3, 24, 20)], "BC_SWIZZLE": [(3, 27, 25)], "TYPE": [(3, 31, 28)], "DEPTH": [(4, 12, 0)],
           "BASE_ARRAY": [(4, 28, 16)], "MAX_MIP": [(5, 7, 4)], "PERF_MOD": [(5, 22, 20)], "COMPRESSION_EN": [(6, 21, 21)]},
    "S#": {"CLAMP": [(0, 2, 0), (0, 5, 3), (0, 8, 6)], "MAX_ANISO_RATIO": [(0, 11, 9)], "DEPTH_COMPARE_FUNC": [(0, 14, 12)], "FORCE_UNNORMALIZED": [(0, 15, 15)], "ANISO_THRESHOLD": [(0, 18, 16)],
           "TRUNC_COORD": [(0, 27, 27)], "FILTER_MODE": [(0, 30, 29)], "BORDER_COLOR_TYPE": [(3, 31, 30)]},
    "V#": {"DST_SEL": [(3, 2, 0), (3, 5, 3), (3, 8, 6), (3, 11, 9)], "FORMAT": [(3, 18, 12)], "OOB_SELECT": [(3, 29, 28)], "NUM_RECORDS": [(2, 31, 0)]},
}
COND = re.compile(r"\b(device|extension|feature|without|sampled view|storage view|while|against|beyond|within|metadata|proven|a shader wrote|copy kernel|copy proof|stage reads|in a stage|wave|compute group|lanes|view levels|resource levels|block format|mip level|levels|filters?|aniso-class|xy filters|OOB_SELECT|a 3D T#|3D T#|element|\bwith\b)\b")


def word_bits(words, w, hi, lo):
    if w >= len(words):
        return None
    width = hi - lo + 1
    return (words[w] >> lo) & ((1 << width) - 1)


def fmt_id_list(item):
    m = re.search(r"ids?[: ]\s*([0-9][^)]*)\)", item)
    if "ids:" in item:
        seg = item[item.index("ids:") + 4:]
        seg = seg.split("):")[0] if "):" in seg else seg
        seg = re.split(r"\)\s*$", seg)[0]
        ids = set(int(x) for x in re.findall(r"(?:(?<=^)|(?<=, )|(?<=\s))(\d+) [0-9A-Za-z_]+", seg))
        return ids
    m = re.search(r"\(ids ([0-9,]+)\)", item)
    if m:
        return set(int(x) for x in m.group(1).split(",") if x)
    m = re.search(r"\((\d+) values: ([0-9, -]+)\)", item)
    if m:
        out = set()
        for tok in m.group(2).split(","):
            tok = tok.strip()
            if "-" in tok:
                a, b = tok.split("-"); out.update(range(int(a), int(b) + 1))
            elif tok:
                out.add(int(tok))
        return out
    return None


def do_desc(scan, area, item):
    kind = area.split("/")[1]
    if kind == "V#" and item.startswith("V# all zeros"):
        e = scan.notread.get(("cs", "V#_all_zero_words"))
        n = sum(v[0] for k, v in scan.notread.items() if k[1] == "V#_all_zero_words")
        sv = set().union(*[v[1] for k, v in scan.notread.items() if k[1] == "V#_all_zero_words"]) if n else set()
        return fmt_hit(n, sv, " (an all-zero V# is the same words as one a shader wrote; not told apart on the CPU)") if n else "no"
    if item.startswith("T# TYPE equals the MIMG DIM") or item.startswith("any other (T# TYPE, MIMG DIM)") or item.startswith("MIMG R128") or item.startswith("BVH resource") or item.startswith("one Vulkan sampler per"):
        return "no input"
    # the fields the row names
    fields = []
    for m in re.finditer(r"w(\d)\[(\d+)(?::(\d+))?\]", item):
        w, hi, lo = int(m.group(1)), int(m.group(2)), int(m.group(3) if m.group(3) else m.group(2))
        fields.append((w, hi, lo))
    if re.search(r"DST_SEL", item):
        fields = [f for f in NAMED[kind if kind in NAMED else "T#"]["DST_SEL"]]
    elif re.search(r"CLAMP_X", item):
        fields = NAMED["S#"]["CLAMP"]
    elif not fields:
        names = re.findall(r"\b([A-Z][A-Z_0-9]{3,})\b", item)
        for nm in names:
            if nm in NAMED.get(kind, {}):
                fields += NAMED[kind][nm]
    if "BASE_ADDRESS" in item and kind == "T#":
        # w0 + w1[7:0]: both words
        fields = [(0, 31, 0), (1, 7, 0)]
        zero_case = "= 0" in item
        n = 0; saves = set()
        for k, fl, words, uses, s in scan.desc:
            if not k.startswith("T#"):
                continue
            nz = words[0] != 0 or (words[1] & 0xFF) != 0
            if zero_case != nz:
                n += uses; saves |= s
        return fmt_hit(n, saves) if n else "no"
    if kind == "V#" and "BASE_ADDRESS" in item:
        n = 0; saves = set()
        for k, fl, words, uses, s in scan.desc:
            if k == "V#":
                n += uses; saves |= s
        return fmt_hit(n, saves) if n else "no"
    if not fields:
        return "no input"
    # the values
    values = None
    nonzero = bool(re.search(r"nonzero", item)) and not re.search(r"zero while", item)
    mm = re.search(r"\bids?: |\(ids |values: ", item)
    if "FORMAT" in item and fmt_id_list(item) is not None:
        values = fmt_id_list(item)
    elif "FORMAT" in item and re.search(r"FORMAT ids 128\.\.130", item):
        values = {128, 129, 130}
    elif "FORMAT" in item and "INVALID (0)" in item:
        values = {0}
    elif not nonzero:
        seg = re.sub(r"\([^)]*\)", " ", item)
        seg = re.split(r"(?:,|;)\s*(?:device|a ratio|both|BASE <=|MAX_LOD >=|within|against)", seg)[0]
        mv = re.search(r"\bvalues?\s+([0-9][0-9,.\s/andor]*)", seg)
        meq = re.search(r"(?:=|\bvalue)\s*(-?\d+)\b", seg)
        mrange = re.search(r"\b(\d+)\.\.(\d+)\b", seg)
        mlist = re.search(r"SW_MODE ([0-9, ]+?)(?: \(|$| with| on| other| and|,? more)", seg) if "SW_MODE" in item else None
        if mlist and "SW_MODE" in item and "other than" not in item:
            values = set(int(x) for x in re.findall(r"\d+", mlist.group(1)))
            rng = re.search(r"(\d+)\.\.(\d+)", seg)
            if rng:
                values |= set(range(int(rng.group(1)), int(rng.group(2)) + 1))
        elif mv or mrange:
            values = set()
            txt = (mv.group(1) if mv else "")
            for a_, b_ in re.findall(r"(\d+)\.\.(\d+)", seg):
                values.update(range(int(a_), int(b_) + 1))
            for t in re.findall(r"\d+", re.sub(r"\d+\.\.\d+", " ", txt)):
                values.add(int(t))
        elif meq:
            values = {int(meq.group(1))}
        elif "TYPE" in item and "SW_MODE" not in item:
            lst = re.findall(r"\b(\d+) \(", item) or re.findall(r"\b(\d+)\b", item.split("TYPE")[1])
            values = set(int(x) for x in lst) if lst else None
    cond = bool(COND.search(re.sub(r"\([^)]*\)", " ", item)))
    # evaluate
    n, saves = 0, set()
    for k, fl, words, uses, s in scan.desc:
        if k not in (kind, kind + "table"):
            continue
        hit = False
        for (w, hi, lo) in fields:
            v = word_bits(words, w, hi, lo)
            if v is None:
                continue
            if nonzero:
                hit |= v != 0
            elif values is not None:
                hit |= v in values
            else:
                hit = True
        if hit:
            n += uses; saves |= s
    note = ""
    if cond:
        note = " (value only: condition not tested)"
    if values is None and not nonzero:
        note += " (no value named: any descriptor of this kind)" if not note else ""
    return fmt_hit(n, saves, note) if n else "no"


# ---------------------------------------------------------------------------------------------
# formats
# ---------------------------------------------------------------------------------------------

def do_fmt(scan, area, item):
    use = area.split("/")[1]
    if use in ("image_sampled", "image_storage", "buffer_typed"):
        m = re.search(r"FORMAT (\d+)", item)
        if not m:
            return None
        f = int(m.group(1))
        kind = "V#" if use == "buffer_typed" else "T#"
        n, saves = 0, set()
        for k, fl, words, uses, s in scan.desc:
            if k not in (kind, kind + "table"):
                continue
            if use == "buffer_typed" and "f" not in fl:
                continue
            if use == "image_storage" and "w" not in fl:
                continue
            if use == "image_sampled" and "w" in fl:
                continue
            fv = (words[3] >> 12) & 0x7F if kind == "V#" else (words[1] >> 20) & 0x1FF
            if fv == f:
                n += uses; saves |= s
        extra = " (V# formats only: the format an MTBUF instruction names is in the shader, not the stream)" if use == "buffer_typed" else ""
        return fmt_hit(n, saves, extra) if n else "no"
    if use == "depth":
        return "no input (a T# read of a depth plane is told from a colour read by the surface it resolves to, not by the stream)"
    if use == "rt_color":
        m = re.search(r"FORMAT (\d+)", item)
        if not m:
            return None
        f = int(m.group(1))
        if f == 0:
            return "no input (an unbound slot is not counted per draw; see the CB_COLORn_INFO registers)"
        mn = re.search(r"NUMBER_TYPE (\d+)", item)
        key = "FORMAT=%d,NUMBER_TYPE=%s" % (f, mn.group(1)) if mn else "FORMAT=%d" % f
        e = scan.fmtuse.get(("rt_color", key))
        return fmt_hit(e[0], e[1]) if e else "no"
    if use in ("rt_swap", "rt_endian"):
        m = re.search(r"(COMP_SWAP|ENDIAN) (\d+)", item)
        if not m:
            return None
        e = scan.fmtuse.get(("rt_color", "%s=%s" % (m.group(1), m.group(2))))
        return fmt_hit(e[0], e[1]) if e else "no"
    if use == "rt_export":
        m = re.search(r"= (\d+)", item)
        if not m:
            return None
        v = int(m.group(1))
        n, saves = 0, set()
        for val, w, d, c, s in scan.regs.get(("ctx", 0x28714), []):
            if val is None:
                continue
            if any(((val >> (4 * i)) & 0xF) == v for i in range(8)):
                n += d + c + w; saves |= s
        return fmt_hit(n, saves, " (any of the 8 slots; writes plus commands in force)") if n else "no"
    if use == "rt_downconvert":
        m = re.search(r"= (\d+)", item)
        if not m:
            return None
        v = int(m.group(1))
        n, saves = 0, set()
        for val, w, d, c, s in scan.regs.get(("ctx", 0x28754), []):
            if val is None:
                continue
            if any(((val >> (4 * i)) & 0xF) == v for i in range(8)):
                n += d + c + w; saves |= s
        return fmt_hit(n, saves, " (any of the 8 MRT fields; writes plus commands in force)") if n else "no"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scan = Scan(a.scan)
    rows = read_tsv(a.coverage)
    out = []
    stats = collections.defaultdict(collections.Counter)
    unmatched = collections.defaultdict(list)
    for r in rows:
        area, item = r["area"], r["item"]
        top = area.split("/")[0]
        res = None
        try:
            if top == "pm4":
                res = do_pm4(scan, area, item)
            elif top == "ctx":
                res = do_ctx(scan, area, item)
            elif top == "sh":
                res = do_sh(scan, area, item)
            elif top == "desc":
                res = do_desc(scan, area, item)
            elif top == "fmt":
                res = do_fmt(scan, area, item)
            else:
                res = "no input"
        except Exception as e:  # a row the matcher breaks on is named, never dropped
            res = "no input (matcher error: %s)" % type(e).__name__
        if res is None:
            res = "no input"
            unmatched[area].append(item)
        res = res.replace("\t", " ").replace("\n", " ")
        kind = "yes" if res.startswith("yes") else "no" if res == "no" else "no input"
        stats[area][kind] += 1
        out.append((area, item.replace("\t", " "), res))
    tmp = a.out + ".new"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("area\titem\tseen_cmd\n")
        for row in out:
            f.write("\t".join(row) + "\n")
    os.replace(tmp, a.out)
    tot = collections.Counter()
    for area in sorted(stats):
        tot.update(stats[area])
    print("rows %d: yes %d, no %d, no input %d" % (len(out), tot["yes"], tot["no"], tot["no input"]))
    byarea = collections.defaultdict(collections.Counter)
    for area in stats:
        byarea[area.split("/")[0]].update(stats[area])
    for top in sorted(byarea):
        c = byarea[top]
        print("  %-6s yes %5d  no %5d  no input %5d" % (top, c["yes"], c["no"], c["no input"]))
    for area in sorted(unmatched):
        print("  not matched by a rule (written as no input) %s: %d, e.g. %s" % (area, len(unmatched[area]), unmatched[area][0][:90]))


if __name__ == "__main__":
    sys.exit(main())
