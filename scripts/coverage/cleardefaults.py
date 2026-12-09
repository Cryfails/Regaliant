#!/usr/bin/env python3
"""cleardefaults.py: clear-state defaults, what draws rely on them and where our table differs from Mesa's two tables (test side, no engine).

Inputs (all read as data):
  --raw      the raw cmdscan runs (`<save>__f<frame>.tsv`, tool cmdscan.rs; lines `CD` and `X draws`), one folder
  --agc      hle/libs/agc_defaults.rs: our clear-state table (context entries only, applied as `regs.rs` context_defaults/clear_context)
  --shadow   Mesa ac_shadowed_regs.c: `gfx10_emulate_clear_state` and `gfx103_emulate_clear_state` (its two clear-state tables)
  --mesa-json Mesa gfx103.json (register names by byte address)
  --coverage COVERAGE.tsv (ctx/ctx-reg rows: field rows with the owning decode in `where`)
Outputs in --out: relied.tsv, diff.tsv.
"""
import argparse, csv, json, os, re, sys, collections

CTX_BASE = 0x28000


def parse_ours(path):
    """The effective table of `context_defaults()` + `clear_context()`: entries with table 0 or 3, non-zero values only, in table order,
    a later one replacing an earlier one at the same index. Returns (value by byte address, set of byte addresses listed with value 0)."""
    s = open(path, encoding='utf8').read()
    val, zero_listed = {}, set()
    for m in re.finditer(r'Def \{ id: (0x[0-9A-Fa-f]+), loc: (0x[0-9A-Fa-f]+), regs: &\[(.*?)\] \}', s):
        loc = int(m.group(2), 16)
        if loc & 3 not in (0, 3):
            continue
        for r in re.finditer(r'\((0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+)\)', m.group(3)):
            a, v = CTX_BASE + 4 * int(r.group(1), 16), int(r.group(2), 16)
            if v != 0:
                val[a] = v
            else:
                zero_listed.add(a)
    return val, zero_listed


def parse_mesa(path, fn):
    """The register values of one Mesa emulate-clear-state function: byte address -> value (arrays are consecutive registers from the
    base named in the set_context_reg_seq_array call; the final loop over num_reg_pairs is a caller-supplied register and is not a table)."""
    lines = open(path, encoding='utf8').read().split('\n')
    st = next(i for i, l in enumerate(lines) if l.startswith('static void ' + fn))
    en = next(i for i in range(st, len(lines)) if lines[i] == '}')
    body = '\n'.join(lines[st:en])
    arrays = {}
    for m in re.finditer(r'static const uint32_t (\w+)\[\] = \{(.*?)\};', body, re.S):
        vals = []
        for l in m.group(2).split('\n'):
            l = l.split('//')[0].strip().rstrip(',').strip()
            if l:
                vals.append(int(l, 0))
        arrays[m.group(1)] = vals
    out = {}
    for m in re.finditer(r'set_context_reg_seq_array\(pm4,\s*R_([0-9A-Fa-f]{6})_\w+,\s*SET\((\w+)\)\)', body):
        base = int(m.group(1), 16)
        for i, v in enumerate(arrays[m.group(2)]):
            assert base + 4 * i not in out, hex(base + 4 * i)
            out[base + 4 * i] = v
    return out


def names(path):
    d = json.load(open(path, encoding='utf8'))
    return {r['map']['at']: r['name'] for r in d['register_mappings'] if r['map'].get('to') == 'mm'}


ITEM = re.compile(r'^(?P<name>[^@]+)@(?P<addr>0x[0-9A-Fa-f]+)(?:\((?P<n>\d+) instances, stride (?P<st>0x[0-9A-Fa-f]+)\))?\.(?P<field>[^\[]+)\[(?P<hi>\d+):(?P<lo>\d+)\]')


def coverage_rows(path):
    rows = []
    for r in csv.DictReader(open(path, encoding='utf8'), delimiter='\t'):
        if r['area'] != 'ctx/ctx-reg':
            continue
        m = ITEM.match(r['item'])
        if not m:
            print('cleardefaults: unparsed ctx row', r['item'][:80], file=sys.stderr)
            continue
        base, n, st = int(m['addr'], 16), int(m['n'] or 1), int(m['st'] or '0', 16)
        for k in range(n):
            rows.append(dict(name=m['name'], addr=base + k * st, field=m['field'], hi=int(m['hi']), lo=int(m['lo']), status=r['status'], where=r['where']))
    return rows


def read_raw(raw):
    """save -> {addr: [default, written, unknown]}, save -> draws, plus the number of runs per save."""
    cd = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0]))
    draws = collections.Counter()
    runs = collections.Counter()
    for f in sorted(os.listdir(raw)):
        if not f.endswith('.tsv'):
            continue
        save = f.split('__f')[0]
        runs[save] += 1
        for l in open(os.path.join(raw, f), encoding='utf8'):
            p = l.rstrip('\n').split('\t')
            if p[0] == 'CD':
                a = int(p[1], 16)
                for i in range(3):
                    cd[save][a][i] += int(p[2 + i])
            elif p[0] == 'X' and p[1] == 'draws':
                draws[save] += int(p[2])
    return cd, draws, runs


def main():
    ap = argparse.ArgumentParser()
    for a in ('raw', 'agc', 'shadow', 'mesa-json', 'coverage', 'out'):
        ap.add_argument('--' + a, required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ours, zero_listed = parse_ours(a.agc)
    m10 = parse_mesa(a.shadow, 'gfx10_emulate_clear_state')
    m103 = parse_mesa(a.shadow, 'gfx103_emulate_clear_state')
    nm = names(a.mesa_json)
    cd, draws, runs = read_raw(a.raw)
    saves = sorted(draws)
    covrows = coverage_rows(a.coverage)

    def ours_value(addr):
        return ours.get(addr, 0)

    def ours_src(addr):
        return 'table' if addr in ours else ('table_zero' if addr in zero_listed else 'zero_fill')

    # relied.tsv: one row per (register, field row of COVERAGE.tsv), and a whole-register row for a register no field row names.
    by_addr = collections.defaultdict(list)
    for r in covrows:
        by_addr[r['addr']].append(r)
    seen = set()
    for s in saves:
        seen |= set(cd[s])
    hdr = ['register', 'address', 'field', 'ours_word', 'ours_field_value', 'ours_source', 'acted_on_rule', 'owning_decode_or_refusal_site']
    for s in saves:
        hdr += [f'{s}.relying', f'{s}.origin_unknown', f'{s}.draws']
    hdr += ['total.relying', 'total.draws']
    out = [hdr]
    for addr in sorted(seen | set(by_addr)):
        if not any(cd[s].get(addr, [0, 0, 0])[0] for s in saves) and addr not in by_addr:
            continue
        rows = by_addr.get(addr) or [dict(name=nm.get(addr, '-'), field='(whole register)', hi=31, lo=0, status='no row', where='')]
        for r in rows:
            w = ours_value(addr)
            fv = (w >> r['lo']) & ((1 << (r['hi'] - r['lo'] + 1)) - 1)
            if r['status'] in ('handled', 'refused') and r['where']:
                rule = 'owning decode (COVERAGE.tsv where): counted at every draw, decode-internal gating not applied'
                site = r['where']
            else:
                rule = 'no decode yet: every draw'
                site = ''
            line = [r['name'], hex(addr), f"{r['field']}[{r['hi']}:{r['lo']}]", hex(w), hex(fv), ours_src(addr), rule, site]
            tot = 0
            for s in saves:
                c = cd[s].get(addr, [0, 0, 0])
                line += [c[0], c[2], draws[s]]
                tot += c[0]
            line += [tot, sum(draws.values())]
            out.append(line)
    with open(os.path.join(a.out, 'relied.tsv'), 'w', encoding='utf8', newline='') as f:
        csv.writer(f, delimiter='\t', lineterminator='\n').writerows(out)

    # diff.tsv: every register named by our table (listed, zero or not) or by one of Mesa's two tables.
    hdr = ['register', 'address', 'ours', 'ours_source', 'mesa_gfx10', 'mesa_gfx103', 'ours_eq_gfx10', 'ours_eq_gfx103', 'gfx10_eq_gfx103']
    hdr += [f'{s}.draws_relying' for s in saves] + ['total.draws_relying', 'differs_and_relied']
    out = [hdr]
    addrs = sorted(set(ours) | zero_listed | set(m10) | set(m103))
    for addr in addrs:
        o, v10, v103 = ours_value(addr), m10.get(addr), m103.get(addr)

        def eq(m):
            return 'not_in_mesa_table' if m is None else ('yes' if m == o else 'no')
        rel = [cd[s].get(addr, [0, 0, 0])[0] for s in saves]
        differs = any(m is not None and m != o for m in (v10, v103))
        out.append([nm.get(addr, '-'), hex(addr), hex(o), ours_src(addr), '-' if v10 is None else hex(v10), '-' if v103 is None else hex(v103),
                    eq(v10), eq(v103), 'n/a' if v10 is None or v103 is None else ('yes' if v10 == v103 else 'no')]
                   + rel + [sum(rel), 'yes' if differs and sum(rel) else ('no' if differs else 'n/a')])
    with open(os.path.join(a.out, 'diff.tsv'), 'w', encoding='utf8', newline='') as f:
        csv.writer(f, delimiter='\t', lineterminator='\n').writerows(out)
    print('saves', {s: (runs[s], draws[s]) for s in saves})
    print('ours nonzero', len(ours), 'ours zero-listed', len(zero_listed), 'mesa gfx10', len(m10), 'mesa gfx103', len(m103))


if __name__ == '__main__':
    main()
