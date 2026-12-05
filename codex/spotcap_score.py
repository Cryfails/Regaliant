"""Score the two spot capture logs against their test-area receipts."""

import argparse
from collections import Counter, defaultdict
from functools import cache
import ntpath
from pathlib import Path
import re
import subprocess


VIEWS = {"42": (6, "4-2"), "11": (1, "1-1")}
FIELDS = {
    "PASS": (
        "opened", "closed", "unclosed", "orphan_close", "flips", "pass_flips",
        "batches_crossed_max", "batches_unread", "lead_open", "lead_close", "lead_overflow",
    ),
    "TOTAL": ("draws_in_pass", "attributed", "other", "overflow"),
    "DRAW": ("draws", "records"),
    "CLEAR": ("no_op", "unobserved"),
}
CLEAR_FIELDS = {*FIELDS["CLEAR"], "label", "view", "caller", "fills_emitted", "partial"}
FORMS = {
    "DrawIndexOffset", "DrawIndexIndirectMulti", "walk_single_mask",
    "walk_dual_mask", "model_indirect", "other",
}
# A paired draw looked its program up, so it is yes, no, or unloaded when no
# store was loaded. A pairless draw never looked anything up.
PAIRED_STORE = {"yes", "no", "unloaded"}
PAIRLESS_STORE = "unlooked"
PASS_PAIRLESS = {"unsupported_draw_form", "no_fragment"}
PAIRLESS_REASONS = PASS_PAIRLESS | {
    "recorder_unsettled", "packet_not_recorded", "multiple_record_pairs",
    "no_p3a_receipt", "p3a_program_refused", "packet_address_reused",
}
ROW = re.compile(r"\bNPASS SPOT_(PASS|TOTAL|DRAW|CLEAR)\b(.*)")
DECIMAL = re.compile(r"[0-9]+")
HEX = re.compile(r"[a-fA-F0-9]{16}")
ADDRESS = re.compile(r"0x[0-9a-fA-F]+")
BATCHES = re.compile(r"0:[0-9]+,1:[0-9]+,2\+:[0-9]+")
CRASH = re.compile(
    r"panicked at|device[ _]lost|device fault|\b(?:fatal error|access violation)\b",
    re.IGNORECASE,
)
CHECKS = {
    "boot": "Both boots completed without a crash and used distinct receipt-bound raw logs",
    "pass": "At least one pass opened, all passes closed with no orphan close or lead overflow, lead closes within lead opens, and both windows captured 128 flips with batch counters",
    "total": "Draw attribution balances and overflow is zero in every window",
    "draw": "Every SPOT_DRAW has valid metadata and shader hashes and the draw counts match the totals",
    "clear": "Each view has one complete SPOT_CLEAR for caller 0xa12ef4",
    "pairless": "Every pairless draw has an allowed reason (unsupported_draw_form or no_fragment only)",
}


def read(path):
    if path != "-":
        try:
            return Path(path).read_text(encoding="utf-8-sig", errors="replace")
        except OSError as error:
            print(f"Cannot read {path}: {error.strerror}")
    return ""


@cache
def windows_path(path):
    if not path or path == "-":
        return None
    try:
        result = subprocess.run(
            ("cygpath", "-aw", "--", path), check=True, capture_output=True,
            encoding="utf-8", timeout=5,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    converted = result.stdout.rstrip("\r\n")
    if not ntpath.isabs(converted):
        return None
    return ntpath.normcase(ntpath.normpath(converted))


def boot_log(log, receipt, raw_path, tag):
    _, area = VIEWS[tag]
    name = f"area-spotcap-{tag}"
    sessions = re.findall(rf"^[ \t]+{name} session (.+)$", receipt, re.MULTILINE)
    summaries = re.findall(r"^[ \t]+session (.+); cap hit: (.+)$", receipt, re.MULTILINE)
    receipt_lines = receipt.splitlines()
    if (
        not log
        or CRASH.search(log)
        or len(sessions) != 1
        or len(summaries) != 1
        or summaries[0][1] != "False"
        or f"AREA RESULT {area} ({name}): 2 condition stretches seen of 2 planned; done marker: seen"
        not in receipt_lines
        or f"(verified: True); {name} done," not in receipt
        or "area files removed: yes" not in receipt_lines
        or "SPOTCAP BOOT rc=0 fresh=1" not in receipt_lines
        or re.search(
            r"^\s*(?:THE GAME ENDED|the game ended before the quit|FAULT seen:|ERROR:)",
            receipt, re.MULTILINE,
        )
    ):
        return None
    folder = windows_path(sessions[0])
    raw = windows_path(raw_path)
    if folder and windows_path(summaries[0][0]) == folder and raw == ntpath.join(folder, "dsport.log"):
        return raw
    return None


def rows(log, view):
    parsed = {kind: [] for kind in FIELDS}
    for line in log.splitlines():
        match = ROW.search(line)
        if match is None:
            continue
        kind, body = match.groups()
        tokens = [token.split("=", 1) for token in body.split()]
        if any(len(token) != 2 for token in tokens):
            parsed[kind].append(None)
            continue
        data = dict(tokens)
        if (
            len(data) != len(tokens)
            or data.get("label") != "A"
            or data.get("view") != str(view)
            or any(not DECIMAL.fullmatch(data.get(key, "")) for key in FIELDS[kind])
        ):
            parsed[kind].append(None)
        elif kind == "PASS" and not BATCHES.fullmatch(data.get("batches_crossed", "")):
            parsed[kind].append(None)
        elif kind == "CLEAR" and (
            set(data) != CLEAR_FIELDS
            or data["caller"] != "0xa12ef4"
            or any(
                data[key] != "unobserved" and not DECIMAL.fullmatch(data[key])
                for key in ("fills_emitted", "partial")
            )
        ):
            parsed[kind].append(None)
        else:
            parsed[kind].append(data)
    return parsed


def nonzero_hash(value):
    return HEX.fullmatch(value) is not None and value != "0" * 16


def draw_valid(draw):
    if draw is None:
        return False
    pair, vs, ps, store, reason = (draw.get(key, "") for key in ("pair", "vs", "ps", "store", "pairless"))
    form = draw.get("form")
    kind = draw.get("kind", "")
    masks = draw.get("mask", "").split(",")
    if (
        not ADDRESS.fullmatch(draw.get("caller", ""))
        or not ADDRESS.fullmatch(draw.get("site", ""))
        or form not in FORMS
        or (kind != "-" and not DECIMAL.fullmatch(kind))
        or len(masks) != (2 if form == "walk_dual_mask" else 1)
        or any(mask != "-" and not HEX.fullmatch(mask) for mask in masks)
        or draw.get("import") in (None, "", "-")
        or draw.get("attribution") not in ("known", "other")
        or store not in PAIRED_STORE | {PAIRLESS_STORE}
    ):
        return False
    if pair == "-":
        return (
            reason not in ("", "-")
            and store == PAIRLESS_STORE
            and all(field == "-" or nonzero_hash(field) for field in (vs, ps))
            and (reason != "no_fragment" or (nonzero_hash(vs) and ps == "-"))
        )
    return reason == "-" and store in PAIRED_STORE and all(nonzero_hash(field) for field in (pair, vs, ps))


def only_row(found):
    return found[0] if len(found) == 1 else None


def score(captures):
    pass_ok = total_ok = draw_ok = clear_ok = pairless_ok = True
    opened_any = False
    boot_logs = set()
    table = defaultdict(int)
    reports = {}
    for tag, (raw_path, log, receipt) in captures.items():
        view, area = VIEWS[tag]
        boot_logs.add(boot_log(log, receipt, raw_path, tag))
        found = rows(log, view)
        pass_row = only_row(found["PASS"])
        if pass_row is None:
            pass_ok = False
        else:
            opened = int(pass_row["opened"])
            opened_any |= opened > 0
            pass_ok &= (
                int(pass_row["unclosed"]) == int(pass_row["orphan_close"]) == 0
                and opened == int(pass_row["closed"])
                and int(pass_row["flips"]) == 128
                and int(pass_row["lead_overflow"]) == 0
                and int(pass_row["lead_close"]) <= int(pass_row["lead_open"])
            )

        total = only_row(found["TOTAL"])
        if total is None:
            total_ok = draw_ok = False
        else:
            total_ok &= int(total["draws_in_pass"]) == int(total["attributed"]) + int(total["other"])
            total_ok &= int(total["overflow"]) == 0
            draw_ok &= int(total["draws_in_pass"]) == sum(
                int(row["draws"]) for row in found["DRAW"] if row is not None
            )

        reasons = Counter(dict.fromkeys(PAIRLESS_REASONS, 0))
        for draw in found["DRAW"]:
            if draw_valid(draw):
                draws = int(draw["draws"])
                reason = draw["pairless"]
                table[area, view, draw["caller"], draw["pair"], draw["store"], reason] += draws
                if draw["pair"] == "-":
                    reasons[reason] += draws
            else:
                draw_ok = False
        pairless_ok &= not any(count for reason, count in reasons.items() if reason not in PASS_PAIRLESS)
        clear = only_row(found["CLEAR"])
        clear_ok &= clear is not None
        reports[area, view] = pass_row, clear, reasons
    checks = {
        "boot": None not in boot_logs and len(boot_logs) == len(VIEWS),
        "pass": pass_ok and opened_any,
        "total": total_ok,
        "draw": draw_ok,
        "clear": clear_ok,
        "pairless": pairless_ok,
    }
    return checks, table, reports


def report_lines(checks, table, reports):
    for key, description in CHECKS.items():
        status = "PASS" if checks[key] else "HOLD" if key == "pairless" else "FAIL"
        yield f"{status} {description}"

    for (area, view), (pass_row, clear, reasons) in reports.items():
        location = f"{area} view={view}"
        if pass_row is not None:
            yield (
                f"INFO {location} pass_flips={pass_row['pass_flips']}/{pass_row['flips']} "
                f"batches_crossed_max={pass_row['batches_crossed_max']} "
                f"batches_crossed={pass_row['batches_crossed']} batches_unread={pass_row['batches_unread']}"
            )
            yield (
                f"INFO {location} lead_open={pass_row['lead_open']} "
                f"lead_close={pass_row['lead_close']} lead_overflow={pass_row['lead_overflow']}"
            )
        if clear is not None:
            yield (
                f"INFO {location} SPOT_CLEAR caller={clear['caller']} no_op={clear['no_op']} "
                f"fills_emitted={clear['fills_emitted']} partial={clear['partial']} unobserved={clear['unobserved']}"
            )
        for reason, count in sorted(reasons.items()):
            status = "HOLD" if count and reason not in PASS_PAIRLESS else "INFO"
            yield f"{status} {location} pairless={reason} draws={count}"

    yield "\nArea  View  Caller  Pair  Draws  Store  Pairless reason"
    for (area, view, caller, pair, store, reason), draws in sorted(table.items()):
        yield f"{area:4}  {view:4}  {caller}  {pair}  {draws:5}  {store:8}  {reason}"


def self_test():
    def capture(tag, n=1):
        view, area = VIEWS[tag]
        name = f"area-spotcap-{tag}"
        session = rf"C:\Spot Capture\session-{tag}"
        receipt = "\n".join((
            f"  {name} session {session}",
            f"  session {session}; cap hit: False",
            f"AREA RESULT {area} ({name}): 2 condition stretches seen of 2 planned; done marker: seen",
            "area files removed: yes",
            f"restored (verified: True); {name} done, 120 s wall",
            "SPOTCAP BOOT rc=0 fresh=1",
        ))
        prefix = f"label=A view={view}"
        log = "\n".join((
            f"NPASS SPOT_PASS {prefix} opened=1 closed=1 unclosed=0 orphan_close=0 flips=128 "
            "pass_flips=1 batches_crossed_max=4 batches_crossed=0:0,1:0,2+:1 batches_unread=3 "
            "lead_open=2 lead_close=1 lead_overflow=0",
            f"NPASS SPOT_TOTAL {prefix} draws_in_pass={n} attributed={n} other=0 overflow=0",
            f"NPASS SPOT_DRAW {prefix} caller=0x1 form=DrawIndexOffset kind=2 "
            f"mask=00000000000000ff pair=0123456789abcdef vs=0000000000000001 ps=0000000000000002 "
            f"store=yes draws={n} records=1 attribution=known site=0x2 import=DrawIndexOffset pairless=-",
            f"NPASS SPOT_CLEAR {prefix} caller=0xa12ef4 no_op=0 fills_emitted=unobserved "
            "partial=unobserved unobserved=0",
        ))
        return ntpath.join(session, "dsport.log"), log, receipt

    raw, log, receipt = capture("42", 2)
    other = capture("11")
    paired, clear = log.splitlines()[2:]
    pairless = log.replace("pair=0123456789abcdef", "pair=-").replace("store=yes", "store=unlooked")
    cases = []

    def case(name, failed=(), expected_line=None, *, raw_path=raw, data=log, proof=receipt):
        cases.append((name, failed, expected_line, {"42": (raw_path, data, proof), "11": other}))

    case("complete", expected_line="INFO 4-2 view=6 pass_flips=1/128 batches_crossed_max=4 "
         "batches_crossed=0:0,1:0,2+:1 batches_unread=3")
    case("lead counts reported", expected_line="INFO 4-2 view=6 lead_open=2 lead_close=1 lead_overflow=0")
    case("zero reasons reported per view", expected_line="INFO 1-1 view=1 pairless=recorder_unsettled draws=0")
    case("unobserved clear is INFO",
         expected_line="INFO 4-2 view=6 SPOT_CLEAR caller=0xa12ef4 no_op=0 "
         "fills_emitted=unobserved partial=unobserved unobserved=0")
    case("crash", ("boot",), data=log + "\npanicked at runtime")
    case("failed runner", ("boot",), proof=receipt.replace("rc=0", "rc=1"))
    case("unbound raw log", ("boot",), raw_path=other[0])
    case("wrong raw basename", ("boot",), raw_path=raw.replace("dsport.log", "other.log"))
    case("normalized Windows log path", raw_path=raw.swapcase().replace("\\", "/"))
    case("duplicate receipt session", ("boot",), proof=receipt + "\n" + receipt.splitlines()[0])
    case("duplicate receipt session summary", ("boot",), proof=receipt + "\n" + receipt.splitlines()[1])
    case("receipt session summary mismatch", ("boot",),
         proof=receipt.replace("session-42; cap", "session-11; cap"))
    case("unclosed pass", ("pass",), data=log.replace("unclosed=0", "unclosed=1"))
    case("orphan close", ("pass",), data=log.replace("orphan_close=0", "orphan_close=1"))
    case("lead close equal to lead open", data=log.replace("lead_close=1", "lead_close=2"))
    case("lead close above lead open", ("pass",), data=log.replace("lead_close=1", "lead_close=3"))
    case("lead overflow", ("pass",), data=log.replace("lead_overflow=0", "lead_overflow=1"))
    for field in ("lead_open", "lead_close", "lead_overflow"):
        case(f"missing {field}", ("pass",), data=re.sub(rf" {field}=\d+", "", log))
        case(f"invalid {field}", ("pass",), data=re.sub(rf"\b{field}=\d+", f"{field}=-", log))
        case(f"hex {field}", ("pass",), data=re.sub(rf"\b{field}=\d+", f"{field}=0x1", log))
        case(f"duplicate {field}", ("pass",), data=log.replace("\nNPASS SPOT_TOTAL", f" {field}=0\nNPASS SPOT_TOTAL"))
    case("short window", ("pass",), data=log.replace("flips=128", "flips=127"))
    case("long window", ("pass",), data=log.replace("flips=128", "flips=129"))
    case("missing pass_flips", ("pass",), data=log.replace(" pass_flips=1", ""))
    case("invalid pass_flips", ("pass",), data=log.replace("pass_flips=1", "pass_flips=-"))
    case("invalid batch maximum", ("pass",), data=log.replace("batches_crossed_max=4", "batches_crossed_max=-"))
    case("missing batch histogram", ("pass",), data=log.replace(" batches_crossed=0:0,1:0,2+:1", ""))
    case("invalid batch histogram", ("pass",), data=log.replace("batches_crossed=0:0,1:0,2+:1", "batches_crossed=0:0,2+:1"))
    case("invalid batch unread", ("pass",), data=log.replace("batches_unread=3", "batches_unread=-"))
    case("overflow", ("total",), data=log.replace("other=0 overflow=0", "other=0 overflow=1"))
    case("attribution imbalance", ("total",), data=log.replace("attributed=2", "attributed=1"))
    case("missing draws", ("draw",), data=log.replace(paired + "\n", ""))
    case("pairless reason required", ("draw",), data=pairless)
    case("paired store unloaded", data=log.replace("store=yes", "store=unloaded"))
    case("paired store no", data=log.replace("store=yes", "store=no"))
    case("paired store unlooked", ("draw",), data=log.replace("store=yes", "store=unlooked"))
    case("unknown store state", ("draw",), data=log.replace("store=yes", "store=maybe"))
    case("missing store state", ("draw",), data=log.replace(" store=yes", ""))
    case("empty store state", ("draw",), data=log.replace("store=yes", "store="))
    for store in ("no", "yes", "unloaded"):
        case(f"pairless store {store}", ("draw",), data=pairless.replace("store=unlooked", f"store={store}")
             .replace("pairless=-", "pairless=unsupported_draw_form"))
    for field in ("pair", "vs", "ps"):
        case(f"zero paired {field}", ("draw",),
             data=re.sub(rf"\b{field}=[a-f0-9]{{16}}", f"{field}={'0' * 16}", log))
        case(f"malformed paired {field}", ("draw",),
             data=re.sub(rf"\b{field}=[a-f0-9]{{16}}", f"{field}=01234", log))
    for field in ("vs", "ps"):
        case(f"zero pairless {field}", ("draw",),
             data=re.sub(rf"\b{field}=[a-f0-9]{{16}}", f"{field}={'0' * 16}",
                         pairless.replace("pairless=-", "pairless=unsupported_draw_form")))
        case(f"unread pairless {field}",
             data=re.sub(rf"\b{field}=[a-f0-9]{{16}}", f"{field}=-",
                         pairless.replace("pairless=-", "pairless=unsupported_draw_form")))
    for reason in sorted(PAIRLESS_REASONS | {"new_reason"}):
        status = "INFO" if reason in PASS_PAIRLESS else "HOLD"
        evidence = pairless.replace("ps=0000000000000002", "ps=-") if reason == "no_fragment" else pairless
        case(f"pairless {reason}", () if reason in PASS_PAIRLESS else ("pairless",),
             f"{status} 4-2 view=6 pairless={reason} draws=2",
             data=evidence.replace("pairless=-", f"pairless={reason}"))
    fragment = pairless.replace("pairless=-", "pairless=no_fragment")
    case("no_fragment with a PS", ("draw",), data=fragment)
    case("no_fragment without its VS witness", ("draw",),
         data=fragment.replace("ps=0000000000000002", "ps=-").replace("vs=0000000000000001", "vs=-"))
    for form in sorted(FORMS):
        form_log = log.replace("form=DrawIndexOffset", f"form={form}")
        if form == "walk_dual_mask":
            form_log = form_log.replace("mask=00000000000000ff", "mask=-,0000000000000000")
        case(f"valid form {form}", data=form_log)
    case("bad form", ("draw",), data=log.replace("form=DrawIndexOffset", "form=unknown"))
    case("unread form", ("draw",), data=log.replace("form=DrawIndexOffset", "form=-"))
    case("known zero kind and unread mask", data=log.replace("kind=2", "kind=0").replace("mask=00000000000000ff", "mask=-"))
    case("unread kind", data=log.replace("kind=2", "kind=-"))
    case("invalid kind", ("draw",), data=log.replace("kind=2", "kind=0x2"))
    case("invalid mask", ("draw",), data=log.replace("mask=00000000000000ff", "mask=0x12"))
    case("too many selectors", ("draw",), data=log.replace("mask=00000000000000ff", "mask=-,-"))
    case("missing dual selector", ("draw",), data=log.replace("form=DrawIndexOffset", "form=walk_dual_mask"))
    for value in ("", "-"):
        case(f"empty import {value!r}", ("draw",), data=log.replace("import=DrawIndexOffset", f"import={value}"))
    case("missing clear", ("clear",), data=log.replace("\n" + clear, ""))
    case("multiple clears", ("clear",), data=log + "\n" + clear)
    case("missing clear field", ("clear",), data=log.replace(" no_op=0", ""))
    case("duplicate clear field", ("clear",), data=log + " no_op=0")
    case("unexpected clear field", ("clear",), data=log + " unexplained=0")
    case("wrong clear label", ("clear",), data=log.replace(clear, clear.replace("label=A", "label=B")))
    case("wrong clear view", ("clear",), data=log.replace(clear, clear.replace("view=6", "view=1")))
    case("wrong clear caller", ("clear",), data=log.replace("caller=0xa12ef4", "caller=0xa12ef5"))
    for key in ("no_op", "fills_emitted", "partial", "unobserved"):
        case(f"invalid clear {key}", ("clear",), data=re.sub(rf"\b{key}=\w+", f"{key}=-1", log))
    case("observed clears",
         expected_line="INFO 4-2 view=6 SPOT_CLEAR caller=0xa12ef4 no_op=0 "
         "fills_emitted=2 partial=1 unobserved=0",
         data=log.replace("fills_emitted=unobserved partial=unobserved", "fills_emitted=2 partial=1"))
    case("empty capture", ("boot", "pass", "total", "draw", "clear"), raw_path="-", data="", proof="")
    cases.append(("cross-view session reuse", ("boot",), None, {
        "42": (raw, log, receipt),
        "11": (raw, other[1], other[2].replace("session-11", "session-42")),
    }))

    for name, expected, expected_line, captures in cases:
        result = score(captures)
        failed = tuple(key for key, passed in result[0].items() if not passed)
        if failed != expected:
            raise AssertionError(f"{name}: {failed} differs from {expected}")
        if expected_line is not None and expected_line not in report_lines(*result):
            raise AssertionError(f"{name}: missing output {expected_line}")
    print(f"Spot capture scorer self-test PASS ({len(cases)} cases)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    for tag in VIEWS:
        parser.add_argument(f"--view-{tag}", nargs=2, metavar=("RAW_LOG", "RECEIPT"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    paths = {tag: getattr(args, f"view_{tag}") for tag in VIEWS}
    if not all(paths.values()):
        parser.error("provide both --view-42 and --view-11 with their log and receipt")
    result = score({tag: (log, read(log), read(receipt)) for tag, (log, receipt) in paths.items()})
    for line in report_lines(*result):
        print(line)
    return 0 if all(result[0].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
