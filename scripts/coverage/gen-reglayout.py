#!/usr/bin/env python3
"""Generates crates/runtime/src/gpu/native_frame/regs/regdisp/layout_table.rs: where Mesa's gfx10.json (RDNA 1) and gfx103.json (RDNA 2)
describe a register differently (round R13, owner G369 and G391).

usage: python -I gen-reglayout.py <gfx10.json> <gfx103.json> <out.rs>

Both files are Mesa src/amd/registers (register_mappings with the byte offset in map.at, register_types with fields, enums). Only the three
windows the register file holds are looked at (context 0x28000..0x2FFFF, SH 0xB000..0xBFFF, UCONFIG 0x30000..0x3FFFF). Per byte address:

- only one table has a register there: kind Only10 or Only103 (any write counts);
- both have one and the fields differ: `only10` is the mask of bits only gfx10 defines (a field covers the bit in gfx10, none in gfx103),
  `only103` the bits only gfx103 defines, `collide` the bits both define as different fields (a field with another name or other range), and
  per field both tables define alike (same name and bit range) the enum values only one table defines (`Side::Only10`, `Side::Only103`) or
  both define under different names (`Side::Differ`, a collision).
Registers whose fields and enum values agree get no entry. The output is sorted by address and deterministic.
"""
import hashlib
import json
import sys

WINDOWS = ((0x28000, 0x2FFFF), (0xB000, 0xBFFF), (0x30000, 0x3FFFF))


def in_window(a):
    return any(lo <= a <= hi for lo, hi in WINDOWS)


def load(path):
    raw = open(path, "rb").read()
    d = json.loads(raw)
    regs = {}
    for m in d["register_mappings"]:
        assert m["map"]["to"] == "mm"
        regs.setdefault(m["map"]["at"], []).append(m)
    return d, regs, hashlib.sha256(raw).hexdigest()


def fields_of(d, m):
    t = m.get("type_ref")
    if t is None:
        return []
    return d["register_types"][t].get("fields", [])


def enum_of(d, f):
    e = f.get("enum_ref")
    if e is None:
        return None
    return {x["value"]: x["name"] for x in d["enums"][e]["entries"]}


def bitmap(d, m):
    """bit -> (name, lo, hi, field)"""
    out = {}
    for f in fields_of(d, m):
        lo, hi = f["bits"]
        for b in range(lo, hi + 1):
            assert b not in out, (m["name"], f["name"])
            out[b] = (f["name"], lo, hi, f)
    return out


def mask(bits):
    v = 0
    for b in bits:
        v |= 1 << b
    return v


def zero_text(d, f):
    e = enum_of(d, f)
    if e is not None and 0 in e:
        return e[0]
    return "0"


def main():
    p10, p103, out = sys.argv[1:4]
    d10, r10, h10 = load(p10)
    d103, r103, h103 = load(p103)
    entries = []
    for a in sorted(set(r10) | set(r103)):
        if not in_window(a):
            continue
        a10, a103 = r10.get(a), r103.get(a)
        if a10 and not a103:
            entries.append(dict(addr=a, kind="Only10", name10=a10[0]["name"], name103="", only10=0, only103=0, collide=0, enums=[], zero="the register is named by gfx10 only"))
            continue
        if a103 and not a10:
            entries.append(dict(addr=a, kind="Only103", name10="", name103=a103[0]["name"], only10=0, only103=0, collide=0, enums=[], zero="the register is named by gfx103 only"))
            continue
        assert len(a10) == 1 and len(a103) == 1, hex(a)
        m10, m103 = a10[0], a103[0]
        b10, b103 = bitmap(d10, m10), bitmap(d103, m103)
        only10 = [b for b in b10 if b not in b103]
        only103 = [b for b in b103 if b not in b10]
        collide = [b for b in b10 if b in b103 and b10[b][:3] != b103[b][:3]]
        enums = []
        seen = set()
        for b in sorted(b10):
            if b in b103 and b10[b][:3] == b103[b][:3] and b10[b][:3] not in seen:
                seen.add(b10[b][:3])
                name, lo, hi, f10 = b10[b]
                f103 = b103[b][3]
                e10, e103 = enum_of(d10, f10), enum_of(d103, f103)
                if e10 is None and e103 is None:
                    continue
                e10, e103 = e10 or {}, e103 or {}
                vals = []
                for v in sorted(set(e10) | set(e103)):
                    if v in e10 and v not in e103:
                        vals.append((v, "Only10"))
                    elif v in e103 and v not in e10:
                        vals.append((v, "Only103"))
                    elif e10[v] != e103[v]:
                        vals.append((v, "Differ"))
                if vals:
                    enums.append(dict(lo=lo, hi=hi, name=name, values=vals))
        if not (only10 or only103 or collide or enums):
            continue
        zeros = []
        for label, bits, bm_a, ta, tb in (
            ("gfx10 only", only10, b10, "gfx10", "gfx103"),
            ("gfx103 only", only103, b103, "gfx103", "gfx10"),
        ):
            done = set()
            for b in bits:
                n, lo, hi, f = bm_a[b]
                if (n, lo) in done:
                    continue
                done.add((n, lo))
                dd = d10 if ta == "gfx10" else d103
                zeros.append(f"{n}[{hi}:{lo}] {label}: 0 is {zero_text(dd, f)} in {ta}, a reserved zero bit in {tb}")
        done = set()
        for b in collide:
            n10, lo10, hi10, f10 = b10[b]
            n103, lo103, hi103, f103 = b103[b]
            if (n10, n103, lo10, lo103) in done:
                continue
            done.add((n10, n103, lo10, lo103))
            zeros.append(f"bit {b} both: 0 is {n10}[{hi10}:{lo10}]={zero_text(d10, f10)} in gfx10 and {n103}[{hi103}:{lo103}]={zero_text(d103, f103)} in gfx103")
        for e in enums:
            zeros.append(f"{e['name']}[{e['hi']}:{e['lo']}] enum values differ")
        entries.append(dict(addr=a, kind="Both", name10=m10["name"], name103=m103["name"], only10=mask(only10), only103=mask(only103), collide=mask(collide), enums=enums, zero="; ".join(zeros)))

    def s(t):
        return json.dumps(t)

    lines = [
        "//! GENERATED by scripts/coverage/gen-reglayout.py from Mesa src/amd/registers gfx10.json and gfx103.json. Edit the generator, not this file.",
        f"//! gfx10.json sha256 {h10}",
        f"//! gfx103.json sha256 {h103}",
        "",
        "use super::layout::{Entry, EnumDiff, Kind, Side};",
        "",
        "pub static ENTRIES: &[Entry] = &[",
    ]
    for e in entries:
        lines.append("    Entry {")
        lines.append(f"        addr: {e['addr']:#x},")
        lines.append(f"        kind: Kind::{e['kind']},")
        lines.append(f"        name10: {s(e['name10'])},")
        lines.append(f"        name103: {s(e['name103'])},")
        lines.append(f"        only10: {e['only10']:#x},")
        lines.append(f"        only103: {e['only103']:#x},")
        lines.append(f"        collide: {e['collide']:#x},")
        if e["enums"]:
            lines.append("        enums: &[")
            for en in e["enums"]:
                vs = ", ".join(f"({v}, Side::{sd})" for v, sd in en["values"])
                lines.append(f"            EnumDiff {{ lo: {en['lo']}, hi: {en['hi']}, values: &[{vs}] }},")
            lines.append("        ],")
        else:
            lines.append("        enums: &[],")
        lines.append(f"        zero: {s(e['zero'])},")
        lines.append("    },")
    lines.append("];")
    open(out, "w", newline="\n").write("\n".join(lines) + "\n")
    kinds = {}
    for e in entries:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    print(len(entries), kinds, "with enum diffs:", sum(1 for e in entries if e["enums"]))


main()
