"""lane_cycle_census.py: helper of lane_cycle.sh (test tool, no engine change).
  census  --out-root <m1-out> --tag <tag> --saves "<s1 s2>" --frame <n> --saves-dir <saves> --src <tree/crates> --out <file>
  miss    --base-census <file> --save <name> --mode strict|ra --stdout <replay stdout> --frame <n>   -> prints NEW or OK
  loadfail --stdout <replay stdout>                                                     -> prints the number of keys that failed to load
Run as: python -I lane_cycle_census.py ...
"""
import argparse, collections, json, os, re


FRAME_LINE = re.compile(r'^(?:frame (\d+): )?(.*)$')
DRAW_DISPATCH = re.compile(
    r'^draws ran clean (\d+), ran tainted (\d+), refused (\d+); '
    r'dispatches ran clean (\d+), ran tainted (\d+), refused (\d+)'
)
LEGACY_SUMMARY = re.compile(r'^native issue: \d+ holes \((.*)\), \d+ draws and \d+ dispatches')
LEGACY_COUNTER = re.compile(
    r'^(noted_t_|buffer_unbounded_arena_run$|float_denorm32_device_choice$|'
    r'ps_noop_no_fragment_stage$|ps_mem_depth_before_shader$|target_simple_float:[01]$|'
    r'image_table_extent_(arena|descriptor|resource|shader|refused)$|saved_layout_from_consumer$)'
)
NAME_COUNT = re.compile(r'^(.+) (\d+)$')


def parse(path, frame):
    d = {'dd': None, 'names': {}, 'counters': {}, 'typed': False}
    try:
        with open(path, encoding='utf-8', errors='replace') as src:
            lines = src.read().splitlines()
    except OSError:
        return d
    legacy = None
    unframed = []
    framed = set()
    for line in lines:
        prefix, payload = FRAME_LINE.fullmatch(line).groups()
        if prefix is not None:
            framed.add(int(prefix))
        if match := LEGACY_SUMMARY.match(payload):
            if prefix is None:
                unframed.append(match[1])
            elif int(prefix) == frame:
                legacy = match[1]
        if prefix is None or int(prefix) != frame:
            continue
        if match := DRAW_DISPATCH.match(payload):
            d['dd'] = match.groups()
        elif payload.startswith('census_holes '):
            d['names'] = json.loads(payload.removeprefix('census_holes '))
            d['typed'] = True
        elif payload.startswith('census_only '):
            if match := NAME_COUNT.fullmatch(payload.removeprefix('census_only ')):
                d['counters'][match[1]] = int(match[2])

    if not d['typed']:
        # Historical single-frame logs can omit a prefix. Never borrow another frame's summary.
        if legacy is None and framed == {frame} and len(unframed) == 1:
            legacy = unframed[0]
        if legacy is not None:
            for item in re.split(r', (?=[a-z_0-9]+[ :(])', legacy):
                if match := NAME_COUNT.fullmatch(item):
                    name, count = match[1], int(match[2])
                    if LEGACY_COUNTER.match(name) or name in d['counters']:
                        d['counters'].setdefault(name, count)
                    else:
                        d['names'][name] = count
    return d


def float_flags(path):
    """(flush, preserve) of f32 from the 'Vulkan float controls' line (3 digits f16/f32/f64, second = f32); None when missing."""
    try:
        t = open(path, errors='replace').read()
    except OSError:
        return None
    m = re.findall(r'Vulkan float controls:.*?denormal preserve (\d{3}), flush to zero (\d{3})', t)
    return (m[-1][1][1], m[-1][0][1]) if m else None


def base_name(n):
    return re.split(r'[:(]', n)[0]


def part(n, loc):
    b = base_name(n)
    f = loc[0] if loc else ''
    if b in ('carry_incomplete', 'gpu_image_not_captured', 'arena_gap', 'read_before_write', 'cpu_rewrote_between_reads', 'unsaved_read', 'block_missing', 'block_unreadable', 'regs_not_saved'):
        return 'save tool / memory the device writes' if b != 'cpu_rewrote_between_reads' else 'memory the device writes'
    if b in ('unrun_writer_read', 'index_unrun_writer', 'indirect_args_unrun_writer', 'image_contents_unproven', 'image_plane_buffer_write'):
        return 'memory the device writes'
    if b.startswith('target_') or 'target_meta' in b:
        return 'colour outputs' if b in ('target_not_bound', 'target_format_unmapped') else 'memory the device writes'
    if b.startswith('texture_dcc'):
        return 'images and layouts'
    if b.startswith('translat'):
        return 'shader translation'
    if b.startswith('stage_prepare'):
        return 'shader translation'
    if b.startswith('image_table') or b.startswith('texture') or b.startswith('surface') or b.startswith('image'):
        return 'images and layouts'
    if 'fmtbuf' in f or b.startswith(('buffer_', 'texel', 'vertex')):
        return 'formatted buffers and vertex fetch'
    if 'drawstate' in f or b.startswith(('depth_bias', 'stencil', 'primitive', 'viewport', 'clip')):
        return 'draw state'
    if 'bindless' in f or b.startswith(('desc_', 'descriptor', 'sampler')):
        return 'descriptors and resolve'
    if 'copyproof' in f or 'fillproof' in f or b.startswith(('copy', 'fill')):
        return 'copies'
    if 'compute' in f or b.startswith(('cs_', 'compute', 'dispatch', 'indirect_args', 'sgpr')):
        return 'compute dispatch'
    if 'draw.rs' in f:
        return 'draw state'
    if 'sync' in f or 'queue' in f:
        return 'sync and queues'
    return 'other'


def census(a):
    saves = a.saves.split()
    data = {}
    for s in saves:
        data[(s, 'strict')] = parse(f'{a.out_root}/{a.tag}/{s}-session/stdout.txt', a.frame)
        data[(s, 'ra')] = parse(f'{a.out_root}/{a.tag}-ra/{s}-session/stdout.txt', a.frame)
    idx = collections.defaultdict(list)
    if a.src and os.path.isdir(a.src):
        for root, _, fs in os.walk(a.src):
            for f in fs:
                if f.endswith('.rs') and 'test' not in f:
                    p = os.path.join(root, f).replace('\\', '/')
                    for i, l in enumerate(open(p, errors='replace'), 1):
                        for q in re.findall(r'"([a-z][a-z_0-9]+)', l):
                            if re.search(r'const|=>|hole|Hole|refus|"[a-z_0-9]+"\s*[,)]', l):
                                idx[q].append((p.replace(a.src + '/', ''), i))
    allnames = set()
    for v in data.values():
        allnames |= set(v['names'])
    rows = []
    for n in sorted(allnames):
        locs = [l for l in idx.get(base_name(n), []) if 'tests' not in l[0]]
        loc = locs[0] if locs else None
        rows.append((part(n, loc), n, loc))
    rows.sort(key=lambda r: (r[0], r[1]))
    out = [f'# {a.tag} hole census, frame {a.frame}. counts = strict/run-all per save: ' + ' | '.join(saves)]
    for s in saves:
        for fl in ('strict', 'ra'):
            d = data[(s, fl)]['dd']
            out.append(f'draws/dispatches {s} {fl}: clean/tainted/refused draws {d[0]}/{d[1]}/{d[2]} dispatches {d[3]}/{d[4]}/{d[5]}' if d else f'draws/dispatches {s} {fl}: no line')
    totals = collections.defaultdict(lambda: [0] * (2 * len(saves)))
    out.append('')
    out.append('part | name | ' + ' | '.join(f'{s[:9]} S/R' for s in saves) + ' | file:line')
    for p, n, loc in rows:
        cs = []
        for i, s in enumerate(saves):
            x = data[(s, 'strict')]['names'].get(n, 0)
            y = data[(s, 'ra')]['names'].get(n, 0)
            cs.append(f'{x}/{y}')
            totals[p][2 * i] += x
            totals[p][2 * i + 1] += y
        out.append(f'{p} | {n} | ' + ' | '.join(cs) + ' | ' + (f'{loc[0]}:{loc[1]}' if loc else 'no constant found (built from text)'))
    out.append('')
    out.append('PER-PART TOTALS (strict/run-all per save)')
    for p, t in sorted(totals.items()):
        out.append(f'{p}: ' + ' | '.join(f'{t[2 * i]}/{t[2 * i + 1]}' for i in range(len(saves))))
    out.append('')
    out.append('CENSUS ONLY (strict/run-all per save)')
    counter_names = sorted({name for d in data.values() for name in d['counters']})
    for name in counter_names:
        counts = (f"{data[s, 'strict']['counters'].get(name, 0)}/{data[s, 'ra']['counters'].get(name, 0)}" for s in saves)
        out.append(f'{name}: ' + ' | '.join(counts))
    for s in saves:
        for mode in ('strict', 'ra'):
            if data[s, mode]['typed']:
                out.append(f'census_holes {s} {mode}')
        report = os.path.join(a.out_root, a.tag + '-ra', s + '-session', f'allwhy-{a.frame}.txt')
        if os.path.isfile(report):
            with open(report, encoding='utf-8') as src:
                out.extend(('', f'# {s}', src.read().rstrip('\n')))
    out.append('')
    out.append('DEVICE FACTS (counted, never refusals or holes)')
    for s in saves:
        fl = None
        for sub in (f'{a.out_root}/{a.tag}', f'{a.out_root}/{a.tag}-ra'):
            fl = fl or float_flags(f'{sub}/{s}-session/stderr.txt')
        n = 'float_denorm32_device_choice'
        sc = data[(s, 'strict')]['counters'].get(n, 0)
        rc = data[(s, 'ra')]['counters'].get(n, 0)
        dev = f'flush={fl[0]} preserve={fl[1]}' if fl else 'flush=unknown preserve=unknown'
        out.append(f'{s}: float_denorm32: device offers f32 {dev}; modules whose f32 denormals the device decides: {sc} strict / {rc} run-all')
    out.append('')
    out.append('SAVE META hole.* kinds (all frames of the save, frame ' + str(a.frame) + ' shown separately)')
    for s in saves:
        c = collections.Counter()
        cf = collections.Counter()
        meta = f'{a.saves_dir}/{s}/meta.txt'
        lines = open(meta, errors='replace').read().splitlines() if os.path.exists(meta) else []
        for l in lines:
            m = re.match(r'hole\.(\d+)\.\d+=(\S+)', l)
            if m:
                c[m.group(2)] += 1
                if int(m.group(1)) == a.frame:
                    cf[m.group(2)] += 1
        out.append(f'{s}: frame{a.frame} ' + ', '.join(f'{k} {v}' for k, v in sorted(cf.items())) + ' ; all frames ' + ', '.join(f'{k} {v}' for k, v in sorted(c.items())))
        for l in lines:
            if re.match(r'(carry|gpu_image_not)', l):
                out.append('  ' + l.strip()[:160])
    open(a.out, 'w').write('\n'.join(out) + '\n')


def base_miss(path, save, mode):
    """store_miss count in the base census for one save and mode (strict or ra); None when it cannot be read."""
    try:
        lines = open(path, errors='replace').read().splitlines()
    except OSError:
        return None
    hdr = next((l for l in lines if l.startswith('part | name |')), None)
    if hdr is None:
        return None
    cols = [c.strip() for c in hdr.split('|')][2:]
    want = save[:9] + ' S/R'
    if want not in cols:
        return None
    i = cols.index(want)
    total = 0
    for l in lines:
        c = [x.strip() for x in l.split('|')]
        if len(c) > 2 + i and base_name(c[1]) == 'store_miss' and not l.startswith('part |'):
            m = re.match(r'(\d+)/(\d+)$', c[2 + i])
            if m:
                total += int(m.group(1 if mode == 'strict' else 2))
    return total


def miss(a):
    d = parse(a.stdout, a.frame)
    now = sum(v for k, v in d['names'].items() if base_name(k) == 'store_miss')
    base = base_miss(a.base_census, a.save, a.mode)
    if d['dd'] is None:
        print('NEW')  # the replay gave no frame line: not provable, capture
    elif base is None or now > base:
        print('NEW')
    else:
        print('OK')


def loadfail(a):
    try:
        t = open(a.stdout, errors='replace').read()
    except OSError:
        print(99999)
        return
    m = re.findall(r'(\d+) failed to load', t)
    print(sum(int(x) for x in m) if m else 99999)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['census', 'miss', 'loadfail'])
    ap.add_argument('--out-root'); ap.add_argument('--tag'); ap.add_argument('--saves'); ap.add_argument('--frame', type=int, default=3)
    ap.add_argument('--saves-dir'); ap.add_argument('--src'); ap.add_argument('--out')
    ap.add_argument('--base-census'); ap.add_argument('--save'); ap.add_argument('--mode'); ap.add_argument('--stdout')
    a = ap.parse_args()
    {'census': census, 'miss': miss, 'loadfail': loadfail}[a.cmd](a)
