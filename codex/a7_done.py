"""a7_done.py: the done-list of the A7 capture boot and tool run (test tool, not reviewed).
Inputs (under the current directory, or A7_PR if set):
  P\\test-area-a7-a-out.txt   boot runner output (names the session folder; its dsport.log is the session log)
  P\\a7\\capture\\manifest.txt  what the capture wrote at shutdown
  P\\a7\\capture\\misses.txt    additional programs selected by the tool (optional)
  P\\codex\\a7-tool-out.txt    output of scripts/native-objects.sh (build then reload)
  P\\codex\\a7-family.txt      the family a7cap.sh handed to the tool (optional; else picked the same way)
Family pick rule (same as a7cap.sh): among 'counts family=' lines with recorded==draws>0 and dropped=0 that also have
pair rows, the one with the most draws. Every item prints 'PASS|FAIL|NOT RUN <name>: <numbers> [file:line]'.
Last line 'A7 DONE: n pass, n fail, n not run'. Exit 0 all pass, 1 failed or missing check, 3 script error. '--self-test' runs fixtures."""
import os
import re
import sys
import tempfile
from pathlib import Path

PR = Path(os.environ.get("A7_PR") or Path.cwd())
BOOT4_FAMILY = "0x122f28abf0:2"
BOOT4_PROGRAM_IDS = {"202dbe71b44e08c0", "f222b5de25987fc3"}


def kv(line):
    return {k: v.strip('"') for k, v in re.findall(r'([\w.]+)=("[^"]*"|\S+)', line)}


def ln(path, idx):
    return f"{Path(path).name}:{idx + 1}"


def num(d, k):
    try:
        return float(d[k])
    except (KeyError, TypeError, ValueError):
        return None


def parse_manifest(text):
    """counts: family -> dict; pairs: family -> list of dict(id, vs, ps, draws, shader store id tokens, line index)."""
    counts, pairs = {}, {}
    for i, line in enumerate(text.splitlines()):
        w = line.split()
        if not w:
            continue
        if w[0] == "counts":
            d = kv(line)
            if "family" in d:
                counts[d["family"]] = dict(d, _line=i)
        elif w[0] == "pair" and len(w) >= 3:
            d = kv(line)
            ids = d.get("store_ids", d.get("native", ""))
            pairs.setdefault(w[1], []).append({"id": w[2], "vs": d.get("vs"), "ps": d.get("ps"), "draws": num(d, "draws") or 0,
                                               "store_ids": [t for t in ids.split(",") if t], "_line": i})
    return counts, pairs


def pick_family(counts, pairs):
    best = None
    for fam, d in counts.items():
        draws, rec, drop = num(d, "draws"), num(d, "recorded"), num(d, "dropped")
        if draws and draws > 0 and rec == draws and drop == 0 and fam in pairs:
            if best is None or draws > num(counts[best], "draws"):
                best = fam
    return best


def session_log_path(out_text):
    m = re.search(r"area-a7-a session (\S+)", out_text)
    return Path(m[1].rstrip(";").replace("\\", "/")) / "dsport.log" if m else None


def run_checks(out, outp, log, logp, man, manp, tool, toolp, famtxt, misses=None):
    res = []

    def add(ok, name, text):
        res.append(("PASS" if ok else "FAIL", name, text))

    def nr(name, why):
        res.append(("NOT RUN", name, why))

    # 1. boot complete with every planned stretch
    if out is None:
        nr("boot complete", "no runner output")
    else:
        idx = next((i for i, l in enumerate(out.splitlines()) if "AREA RESULT" in l), None)
        if idx is None:
            add(False, "boot complete", "no AREA RESULT line")
        else:
            line = out.splitlines()[idx]
            m = re.search(r"(\d+) condition stretches seen of (\d+) planned; done marker: (\w+)", line)
            ok = bool(m) and m[1] == m[2] and int(m[2]) > 0 and m[3] == "seen" and "SMOKE FAIL" not in line
            add(ok, "boot complete", f"{line.strip()[:150]} [{ln(outp, idx)}]")
    # 2. smoke count above zero
    if log is None:
        nr("smoke count", "no session log")
        nr("capture warnings", "no session log")
    else:
        rows = [(i, l) for i, l in enumerate(log.splitlines()) if "NPASS WINDOW label=L " in l]
        good = [(i, l) for i, l in rows if (num(kv(l), "decoded_draws") or 0) > 0 and (num(kv(l), "family_draws") or 0) > 0]
        if good:
            i, l = good[0]
            d = kv(l)
            add(True, "smoke count", f"decoded_draws={d['decoded_draws']} family_draws={d['family_draws']} [{ln(logp, i)}]")
        else:
            add(False, "smoke count", f"{len(rows)} NPASS WINDOW label=L rows, none with decoded_draws and family_draws above zero")
        bad = [(i, l) for i, l in enumerate(log.splitlines()) if "A7 capture" in l]
        add(not bad, "capture warnings", "none" if not bad else f"{len(bad)} line(s), first: {bad[0][1].strip()[:120]} [{ln(logp, bad[0][0])}]")
    # 3. capture counts for the chosen family
    counts, pairs, fam = {}, {}, None
    if man is None:
        nr("capture counts", "no manifest.txt")
        nr("capture pair rows", "no manifest.txt")
    else:
        counts, pairs = parse_manifest(man)
        fam = (famtxt or "").strip() or pick_family(counts, pairs)
        rows = pairs.get(fam, [])
        tot = sum(num(d, "draws") or 0 for d in counts.values())
        drp = sum(num(d, "dropped") or 0 for d in counts.values())
        if not counts:
            add(False, "capture counts", "manifest has no counts lines")
        elif fam is None or fam not in counts:
            add(False, "capture counts", f"no family with recorded==draws>0 and dropped=0 ({len(counts)} families, draws={tot:.0f}, dropped={drp:.0f})")
        else:
            d = counts[fam]
            program_ids = {row["id"] for row in rows}
            draws = num(d, "draws")
            ok = (program_ids == BOOT4_PROGRAM_IDS and draws is not None and draws > 0
                  and num(d, "recorded") == draws and num(d, "dropped") == 0)
            add(ok, "capture counts", f"family={fam} boot4_address={BOOT4_FAMILY} programs={','.join(sorted(program_ids)) or '-'} "
                                      f"draws={d.get('draws')} recorded={d.get('recorded')} dropped={d.get('dropped')} "
                                      f"reasons={d.get('reasons')} [{ln(manp, d['_line'])}] (all {len(counts)} families: draws={tot:.0f} dropped={drp:.0f})")
        if not rows:
            add(False, "capture pair rows", f"no pair rows for family {fam}")
        else:
            s = sum(r["draws"] for r in rows)
            want = num(counts.get(fam, {}), "draws")
            add(want is not None and s == want, "capture pair rows", f"{len(rows)} pairs, draws sum {s:.0f} vs counts draws {want} [{ln(manp, rows[0]['_line'])}]")
    # Join the tool inputs for this family. Capture completeness above uses manifest.txt alone.
    extra = parse_manifest(misses)[1] if misses is not None else {}
    selected = {}
    conflicting = None
    for path, source in ((Path(manp).with_name("misses.txt"), extra), (manp, pairs)):
        for row in source.get(fam, []):
            current = selected.setdefault(row["id"], dict(row, _path=path, store_ids=set()))
            if (current["vs"], current["ps"]) != (row["vs"], row["ps"]):
                conflicting = f" conflicting_stages={row['id']} [{ln(path, row['_line'])}]"
            current["store_ids"].update(tag for tag in row["store_ids"] if tag.startswith("k1:"))
    rows = list(selected.values())
    program_count = len(rows)
    want_ids = len(set().union(*(row["store_ids"] for row in rows)))
    want_unformed = sum(not row["store_ids"] for row in rows)

    # 4. tool lines
    if tool is None:
        for n in ("tool PROGRAMS", "tool unformed", "tool SPIRV", "tool RELOAD", "tool EXISTING", "tool RESULT"):
            nr(n, "no a7-tool-out.txt")
    else:
        tl = tool.splitlines()

        def last(prefix):
            hits = [(i, l) for i, l in enumerate(tl) if l.startswith(prefix)]
            return hits[-1] if hits else (None, None)
        i, l = last("A7 PROGRAMS")
        if l is None:
            add(False, "tool PROGRAMS", "no A7 PROGRAMS line")
            nr("tool unformed", "no A7 PROGRAMS line")
        else:
            d = kv(l)
            ok = not conflicting and program_count > 0 and num(d, "expected") == num(d, "found") == program_count and d.get("missing") == "-"
            add(ok, "tool PROGRAMS", f"expected={d.get('expected')} found={d.get('found')} missing={d.get('missing')} [{ln(toolp, i)}]"
                + (conflicting or ""))
            measured = num(d, "store_ids") == want_ids and num(d, "unformed") == want_unformed
            info = (f"store_ids={d.get('store_ids')} unformed={d.get('unformed')} "
                    f"expected_store_ids={want_ids} expected_unformed={want_unformed} [{ln(toolp, i)}]")
            if man is None or not rows:
                add(False, "tool unformed", info + " (no manifest rows to check null pixel shaders)")
            else:
                nullps = [r for r in rows if r["ps"] == "-"]
                bad = [r for r in nullps if not r["store_ids"]]
                with_ps = [r for r in rows if r["ps"] != "-"]
                unf_ps = [r for r in with_ps if not r["store_ids"]]
                add(measured and not bad, "tool unformed", f"{info}; null-PS pairs {len(nullps)} unformed {len(bad)}; PS pairs {len(with_ps)} unformed {len(unf_ps)} (expected on this base)"
                    + (f" first bad pair {bad[0]['id']} [{ln(bad[0]['_path'], bad[0]['_line'])}]" if bad else ""))
        i, l = last("A7 SPIRV")
        if l is None:
            add(False, "tool SPIRV", "no A7 SPIRV line")
        else:
            d = kv(l)
            add(program_count > 0 and num(d, "same") == program_count and num(d, "differ") == 0, "tool SPIRV",
                f"same={d.get('same')} differ={d.get('differ')} expected_programs={program_count} [{ln(toolp, i)}]")
        i, l = last("A7 RELOAD total")
        if l is None:
            add(False, "tool RELOAD", "no A7 RELOAD total line")
        else:
            d = kv(l)
            add(program_count > 0 and num(d, "ok") == program_count and num(d, "incompatible") == num(d, "failed") == 0, "tool RELOAD",
                f"ok={d.get('ok')} incompatible={d.get('incompatible')} failed={d.get('failed')} expected_programs={program_count} [{ln(toolp, i)}]")
        i, l = last("A7 EXISTING")
        if l is None:
            add(False, "tool EXISTING", "no A7 EXISTING line")
        else:
            add("unchanged=yes" in l, "tool EXISTING", f"{l.strip()[-60:]} [{ln(toolp, i)}]")
        i, l = last("A7 RESULT")
        if l is None:
            add(False, "tool RESULT", "no A7 RESULT line")
        else:
            add(l.strip() == "A7 RESULT PASS", "tool RESULT", f"{l.strip()[:120]} [{ln(toolp, i)}]")
    # 12. Every capture table stayed inside its bound.
    if man is None or log is None:
        nr("capture caps", "needs manifest and session log")
    else:
        caps = [(i, line) for i, line in enumerate(man.splitlines()) if line.startswith("caps ")]
        full = [(i, line) for i, line in enumerate(log.splitlines()) if "A7 HEADER_FULL " in line]
        if len(caps) != 1:
            add(False, "capture caps", f"expected one caps line, found {len(caps)}")
        else:
            i, line = caps[0]
            fields = {k: v for k, v in kv(line).items() if k.endswith("_full")}
            expected = {"retained_full", "shard_full", "association_full", "header_full"}
            ok = expected <= fields.keys() and all(v == "0" for v in fields.values()) and not full
            detail = f"{line.split(' |', 1)[0]} [{ln(manp, i)}]"
            if full:
                detail += f" {full[0][1].strip()} [{ln(logp, full[0][0])}]"
            add(ok, "capture caps", detail)
    # 13. Resource write metadata read back from the capture matched the witness.
    check = "capture resource write bits"
    if log is None:
        nr(check, "no session log")
    else:
        reports = [(i, line) for i, line in enumerate(log.splitlines()) if "A7 RESOURCE_WRITE_BITS " in line]
        if len(reports) != 1:
            add(False, check, f"expected one A7 RESOURCE_WRITE_BITS line, found {len(reports)}")
        else:
            i, line = reports[0]
            fields = kv(line)
            try:
                programs, resources, checked, equal, different, absent = (int(fields[name]) for name in (
                    "programs", "resources", "checked", "equal", "different", "absent"))
                ok = (fields.get("label") == "resource_write_bits,class_P"
                      and programs > 0 and checked > 0 and absent >= 0
                      and resources == checked + absent and checked == equal + different and different == 0)
            except (ValueError, KeyError):
                ok = False
            add(ok, check, f"{line.split('A7 RESOURCE_WRITE_BITS ', 1)[1]} [{ln(logp, i)}]")
    # 14. Every formed native early_ok answer matched the old core's witness.
    check = "capture early_ok"
    if log is None:
        nr(check, "no session log")
    else:
        reports = [(i, line) for i, line in enumerate(log.splitlines()) if "A7 EARLY_OK " in line]
        guards = [(i, line) for i, line in enumerate(log.splitlines()) if "A7 EARLY_OK_CHECK " in line]
        if len(reports) != 1 or len(guards) != 1:
            add(False, check, f"expected one A7 EARLY_OK and one A7 EARLY_OK_CHECK line, found {len(reports)} and {len(guards)}")
        else:
            i, line = reports[0]
            j, guard = guards[0]
            fields, guard_fields = kv(line), kv(guard)
            stale = {"early_ok_kill_awaiting_word", "unformed_kill"} & (fields.keys() | guard_fields.keys())
            try:
                programs, formed, equal, different, failed = (int(fields[name]) for name in (
                    "programs", "formed", "equal", "different", "failed"))
                ok = (not stale and fields.get("label") == "early_ok,class_a"
                      and fields.get("flags") == "old_core"
                      and guard_fields.get("label") == "header field 7, KILL_ENABLE, approved (RPERF-G220, G223)"
                      and formed > 0 and different == failed == 0
                      and programs == formed + failed and formed == equal + different
                      and int(guard_fields["shader_control_witness_differs"]) == 0)
            except (ValueError, KeyError):
                ok = False
            detail = f"stale build: {', '.join(sorted(stale))} | " if stale else ""
            add(ok, check, detail + f"{line.split('A7 EARLY_OK ', 1)[1]} [{ln(logp, i)}]"
                           f" {guard.split('A7 EARLY_OK_CHECK ', 1)[1]} [{ln(logp, j)}]")
    return res


def finish(res):
    for s, n, t in res:
        print(f"{s} {n}: {t}")
    c = {k: sum(1 for s, _, _ in res if s == k) for k in ("PASS", "FAIL", "NOT RUN")}
    print(f"A7 DONE: {c['PASS']} pass, {c['FAIL']} fail, {c['NOT RUN']} not run")
    return 1 if c["FAIL"] or c["NOT RUN"] else 0


def read(p):
    p = Path(p)
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else None


def main():
    if "--self-test" in sys.argv:
        return self_test()
    outp = PR / "test-area-a7-a-out.txt"
    out = read(outp)
    logp = session_log_path(out) if out else None
    log = read(logp) if logp else None
    manp = PR / "a7" / "capture" / "manifest.txt"
    toolp = PR / "codex" / "a7-tool-out.txt"
    famtxt = read(PR / "codex" / "a7-family.txt")
    return finish(run_checks(out, outp, log, logp, read(manp), manp, read(toolp), toolp, famtxt, read(manp.with_name("misses.txt"))))


# ---------------------------------------------------------------- self-test
EXAMPLE_FAMILY = "0x10:1"
EXAMPLE_PROGRAM_IDS = ("202dbe71b44e08c0", "f222b5de25987fc3")
EXAMPLE_STORE_ID = "k1:0000000000000001:0000000000000002:0:-:0.00000000.00000000.0.0.0:ff:-"


def fx(family=EXAMPLE_FAMILY, **f):
    out = ("  area-a7-a session X:/fake/log1; \nAREA RESULT 4-2 (area-a7-a): %s condition stretches seen of 3 planned; done marker: %s\n"
           % ("2" if f.get("short") else "3", "NOT SEEN (x)" if f.get("nodone") else "seen"))
    log = ("NPASS WINDOW label=L epoch=1 level=1 decoded_draws=%s family_draws=%s x\n" %
           ("0.000" if f.get("nosmoke") else "312.500", "0.000" if f.get("nosmoke") else "12.500"))
    if f.get("warn"):
        log += "W: A7 capture: capture needs a fresh session directory\n"
    rec = "5" if f.get("partial") else "10"
    drop = "5" if f.get("partial") else "0"
    first_id, second_id = ("00000000000000aa", "00000000000000ab") if f.get("wrongfamily") else EXAMPLE_PROGRAM_IDS
    man = f"pair {family} {first_id} vs=00000000000000b1 ps=- draws=6 store_ids={'unformed:early_ok' if f.get('nullbad') else EXAMPLE_STORE_ID}\n"
    man += f"pair {family} {second_id} vs=00000000000000b2 ps=00000000000000c1 draws=4 store_ids=unformed:early_ok\n"
    man += f"pair 0x20:1 00000000000000ac vs=00000000000000b3 ps=- draws=99 store_ids={EXAMPLE_STORE_ID}\n"
    man += f"counts family={family} draws=10 recorded={rec} dropped={drop} reasons={'0,5,0' if f.get('partial') else '0,0,0'}\n"
    man += "counts family=0x20:1 draws=99 recorded=90 dropped=9 reasons=9,0,0\n"
    if not f.get("nocaps"):
        header_full = int(bool(f.get("headerfull")))
        shard_full = int(bool(f.get("shardfull")))
        man += f"caps retain_code=0 retained_full=0 shard_full={shard_full} association_full=0 header_full={header_full} | fill headers=0/32768 header_index=0/65536\n"
    if f.get("headerline"):
        log += "W: A7 HEADER_FULL addr=0x1 content=0x2 probes=16 fill=16/32768\n"
    if not f.get("no_resource_bits"):
        checked = 0 if f.get("zero_resource_bits") else 3
        different = int(bool(f.get("different_resource_bits")))
        log += (f"A7 RESOURCE_WRITE_BITS label=resource_write_bits,class_P programs={int(checked != 0)}"
                f" resources={checked} checked={checked} equal={checked - different} different={different} absent=0\n")
    formed = int(not f.get("zero_early_ok"))
    different = int(bool(f.get("different_early_ok")))
    failed = int(bool(f.get("failed_early_ok")))
    flags = "native" if f.get("wrong_early_ok_flags") else "old_core"
    old_unformed = " unformed_kill=0" if f.get("stale_unformed_kill") else ""
    old_guard = " early_ok_kill_awaiting_word=0" if f.get("stale_kill_check") else ""
    if not f.get("no_early_ok"):
        log += (f"A7 EARLY_OK label=early_ok,class_a flags={flags} programs={formed + failed}"
                f" formed={formed} equal={formed - different} different={different} failed={failed}{old_unformed}\n")
    log += ('A7 EARLY_OK_CHECK label="header field 7, KILL_ENABLE, approved (RPERF-G220, G223)"'
            f" shader_control_witness_differs={int(bool(f.get('shader_control_differs')))}{old_guard}\n")
    if f.get("badsum"):
        man = man.replace("draws=6 ", "draws=5 ")
    tool = ("A7 DRIVER uuid=ab version=1 vendor=10de device=1 driver_version=2 driver_id=4\n"
            f"A7 PROGRAMS expected=2 found={'1' if f.get('missing') else '2'} missing={first_id if f.get('missing') else '-'} store_ids={0 if f.get('zeroids') else 1} unformed={0 if f.get('zerounformed') else 1}\n"
            f"A7 SPIRV same={0 if f.get('zerosame') else 2} differ={'1' if f.get('differ') else '0'}\n"
            f"A7 RELOAD total ok={1 if f.get('shortreload') else 2} incompatible={'1' if f.get('incompat') else '0'} failed=0 read_us=5 create_us=9\n"
            f"A7 EXISTING before files=3 newest_ms=1 after files=3 newest_ms=1 unchanged={'no' if f.get('changed') else 'yes'}\n"
            f"{'A7 RESULT FAIL x' if f.get('rfail') else 'A7 RESULT PASS'}\n")
    return out, log, man, tool


def self_test():
    ok = True

    def run(**f):
        out, log, man, tool = fx(**f)
        if f.get("noman"):
            man = None
        if f.get("notool"):
            tool = None
        r = run_checks(out, Path("out.txt"), log, Path("dsport.log"), man, Path("manifest.txt"), tool, Path("tool.txt"), None)
        return {n: s for s, n, _ in r}, r

    def expect(label, cond):
        nonlocal ok
        print(("self-test ok   " if cond else "self-test FAIL ") + label)
        ok &= cond
    base, r = run()
    expect("good fixtures: zero fail, zero not run", all(s == "PASS" for s in base.values()) and len(base) == 14)
    expect("picked family reports both program ids",
           any(f"programs={','.join(EXAMPLE_PROGRAM_IDS)}" in detail for _, name, detail in r if name == "capture counts"))
    res, _ = run(family="0x10:3")
    expect("matching programs at a different family address -> PASS capture counts", res.get("capture counts") == "PASS")
    for k, name in {"short": "boot complete", "nodone": "boot complete", "nosmoke": "smoke count", "warn": "capture warnings",
                    "partial": "capture counts", "nullbad": "tool unformed", "badsum": "capture pair rows", "missing": "tool PROGRAMS",
                                        "differ": "tool SPIRV", "incompat": "tool RELOAD", "changed": "tool EXISTING", "rfail": "tool RESULT",
                    "wrongfamily": "capture counts", "nocaps": "capture caps", "headerfull": "capture caps",
                    "shardfull": "capture caps", "headerline": "capture caps",
                    "zeroids": "tool unformed", "zerounformed": "tool unformed",
                    "zerosame": "tool SPIRV", "shortreload": "tool RELOAD",
                    "zero_resource_bits": "capture resource write bits", "different_resource_bits": "capture resource write bits",
                    "no_resource_bits": "capture resource write bits", "different_early_ok": "capture early_ok",
                    "no_early_ok": "capture early_ok", "shader_control_differs": "capture early_ok",
                    "zero_early_ok": "capture early_ok", "failed_early_ok": "capture early_ok",
                    "wrong_early_ok_flags": "capture early_ok"}.items():
        res, _ = run(**{k: True})
        expect(f"{k} -> FAIL {name}", res.get(name) == "FAIL")
    for fixture, field in [("stale_unformed_kill", "unformed_kill"), ("stale_kill_check", "early_ok_kill_awaiting_word")]:
        res, rows = run(**{fixture: True})
        expect(f"{field} -> FAIL capture early_ok as a stale build",
               res.get("capture early_ok") == "FAIL"
               and any(name == "capture early_ok" and detail.startswith(f"stale build: {field} | ") for _, name, detail in rows))
    res, missing = run(noman=True, notool=True)
    expect("missing manifest and tool -> NOT RUN, no crash", res.get("capture counts") == "NOT RUN" and res.get("tool RESULT") == "NOT RUN")
    from contextlib import redirect_stdout
    from io import StringIO

    with redirect_stdout(StringIO()):
        missing_rc = finish(missing)
    expect("missing required measurements -> exit 1", missing_rc == 1)
    legacy = fx()[2].replace(" store_ids=", " native=")
    _, pairs = parse_manifest(legacy)
    expect("legacy manifest still supplies shader store ids",
           pairs[EXAMPLE_FAMILY][0]["store_ids"] == [EXAMPLE_STORE_ID])
    # file mode: write fixtures to a temp tree and read them back through main()
    global PR
    old = PR
    with tempfile.TemporaryDirectory() as t:
        out, log, man, tool = fx()
        (Path(t) / "logs").mkdir()
        (Path(t) / "logs" / "dsport.log").write_text(log)
        (Path(t) / "a7" / "capture").mkdir(parents=True)
        (Path(t) / "codex").mkdir()
        (Path(t) / "test-area-a7-a-out.txt").write_text(out.replace("X:/fake/log1", (Path(t) / "logs").as_posix()))
        (Path(t) / "a7" / "capture" / "manifest.txt").write_text(man)
        (Path(t) / "codex" / "a7-tool-out.txt").write_text(tool)
        PR = Path(t)
        rc = sys.modules[__name__].main_files()
        PR = old
    expect("file mode over a temp tree: exit 0", rc == 0)
    out, log, man, tool = fx()
    extra_id = EXAMPLE_STORE_ID.replace(":0000000000000001:", ":0000000000000003:")
    misses = (f"pair {EXAMPLE_FAMILY} {EXAMPLE_PROGRAM_IDS[1]} vs=00000000000000b2 ps=00000000000000c1 draws=1 store_ids={extra_id}\n"
              f"pair {EXAMPLE_FAMILY} 00000000000000ad vs=00000000000000b4 ps=00000000000000c2 draws=1 store_ids=unformed:early_ok\n")
    tool = (tool.replace("expected=2 found=2", "expected=3 found=3").replace("store_ids=1", "store_ids=2")
            .replace("same=2", "same=3").replace("total ok=2", "total ok=3"))
    joined = run_checks(out, Path("out.txt"), log, Path("dsport.log"), man, Path("manifest.txt"),
                        tool, Path("tool.txt"), None, misses)
    expect("a program only in misses.txt counts once alongside manifest programs",
           all(status == "PASS" for status, _, _ in joined))
    print("SELF-TEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main_files():
    outp = PR / "test-area-a7-a-out.txt"
    out = read(outp)
    logp = session_log_path(out) if out else None
    log = read(logp) if logp else None
    manp = PR / "a7" / "capture" / "manifest.txt"
    toolp = PR / "codex" / "a7-tool-out.txt"
    return finish(run_checks(out, outp, log, logp, read(manp), manp, read(toolp), toolp, read(PR / "codex" / "a7-family.txt"),
                             read(manp.with_name("misses.txt"))))


def pick_cmd(path):
    """--pick-family <manifest>: print the family a7cap.sh hands to the tool; exit 1 if none qualifies."""
    counts, pairs = parse_manifest(Path(path).read_text(encoding="utf-8", errors="replace"))
    fam = pick_family(counts, pairs)
    if fam:
        print(fam)
        return 0
    print("no family with recorded==draws>0 and dropped=0 and pair rows", file=sys.stderr)
    return 1


def write_fixtures(root):
    """--fixtures <P root>: write one good set of inputs under a scratch root (stub runs of a7cap.sh only)."""
    root = Path(root)
    out, log, man, tool = fx()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "logs" / "dsport.log").write_text(log)
    (root / "a7" / "capture").mkdir(parents=True, exist_ok=True)
    (root / "test-area-a7-a-out.txt").write_text(out.replace("X:/fake/log1", (root / "logs").as_posix()))
    (root / "a7" / "capture" / "manifest.txt").write_text(man)
    (root / "codex").mkdir(parents=True, exist_ok=True)
    (root / "codex" / "a7-tool-fixture.txt").write_text(tool)
    return 0


if __name__ == "__main__":
    try:
        if "--pick-family" in sys.argv:
            sys.exit(pick_cmd(sys.argv[sys.argv.index("--pick-family") + 1]))
        if "--fixtures" in sys.argv:
            sys.exit(write_fixtures(sys.argv[sys.argv.index("--fixtures") + 1]))
        sys.exit(main_files() if "--self-test" not in sys.argv else main())
    except Exception as e:  # script error
        print(f"a7_done.py script error: {e!r}")
        sys.exit(3)
