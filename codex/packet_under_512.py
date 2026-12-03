"""Compare the complete output of packet_under_512_report on 3dd94c21 and the candidate.

Build both runtime test binaries with the same test-only review patch.
Pass the two binaries with --executables, or pass their
saved, delimited stdout. This command never builds the runtime or starts the game.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import shlex
import subprocess
import sys


TEST = "gpu::native_pass::packet::tests::packet_under_512_report"
BEGIN, END = "BEGIN UNDER512\n", "END UNDER512"
LABELS = ("L", "K", "K2", "K2T", "R", "W", "W0", "W2")


def capture(path, executable):
    if not executable:
        return path.read_text(encoding="utf-8-sig")
    result = subprocess.run(
        [str(path.resolve()), "--exact", TEST, "--nocapture"],
        env={**os.environ, "NPASS_E1_WALK_FIXTURE": "1"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
    )
    if result.returncode:
        raise ValueError(f"{path.name} fixture exited {result.returncode}\n{result.stdout}")
    return result.stdout


def parse(output):
    if output.count(BEGIN) != 1 or output.count(END) != 1:
        raise ValueError("expected exactly one complete fixture report")
    body, end, _ = output.split(BEGIN)[1].partition(END)
    if not end:
        raise ValueError("missing end of fixture report")
    rows = []
    for line in body.splitlines():
        words = shlex.split(line)
        if len(words) < 3 or words[0] != "NPASS":
            raise ValueError(f"malformed fixture row: {line!r}")
        first_field = next((i for i in range(2, len(words)) if "=" in words[i]), len(words))
        tag = " ".join(words[1:first_field])
        fields = {}
        for word in words[first_field:]:
            name, sep, value = word.partition("=")
            if not sep or not name or name in fields:
                raise ValueError(f"malformed or duplicate field: {line}")
            fields[name] = value
        if not fields:
            raise ValueError(f"no fields in {line}")
        rows.append((tag, fields))
    return rows


def one(rows, name, **match):
    found = [row for tag, row in rows if tag == name
             and all(row.get(k) == v for k, v in match.items())]
    if len(found) != 1:
        raise ValueError(f"expected one {name} {match}, got {len(found)}")
    return found[0]


def compare(before, after):
    old, new = parse(before), parse(after)
    for label in LABELS:
        cap = one(old, "PACKET_CAP", label=label, table="members_per_walk",
                  size="512", high_water="65", hits="0")
        pool = one(new, "PACKET_POOL", label=label, members_peak_per_walk="65",
                   chunks_peak_in_use="3", chunks_not_returned="0", pool_refusals="0")
        for rows in (old, new):
            one(rows, "PACKET", label=label, walks_opened="2", walks_empty="1", members="65")
            one(rows, "PACKET_MATCH", label=label, matched="1", handed_over="65")
            one(rows, "PACKET_CAP", label=label, table="span_draws_per_walk", size="512", hits="1", high_water="513")
            one(rows, "PACKET_MEM", label=label, tally_calls="1")
            one(rows, "FIXTURE_PHASE", label=label, group="packet_member", hits="65")
        old.remove(("PACKET_CAP", cap))
        new.remove(("PACKET_POOL", pool))
    for rows in (old, new):
        one(rows, "PACKET_CAP", label="K2T", table="header_observations", high_water="2")
        for label in ("W", "W0"):
            one(rows, "RRES_PART", label=label, members="65")
            one(rows, "RRES_CAP", label=label, table="w_index_members", high_water="65")
        one(rows, "RRES_ACCOUNT", label="W2", unique_seen="65", missing="0")

    # Final-owner chain return has its own phase on the chunked path.
    new = [(tag, row) for tag, row in new
           if not (tag == "FIXTURE_PHASE" and row.get("group") == "packet_release")]

    def inventory(rows):
        return Counter((tag, tuple(sorted(fields.items()))) for tag, fields in rows)

    expected, actual = inventory(old), inventory(new)
    if expected != actual:
        changes = []
        for side, delta in [("expected", expected - actual), ("found", actual - expected)]:
            for (tag, fields), count in delta.items():
                changes.append(f"{side} {count} x {tag} " + " ".join(f"{k}={v}" for k, v in fields))
        raise ValueError("\n".join(changes))
    return len(old), sum(len(fields) for _, fields in old)


def self_test():
    common = (
        "NPASS PACKET label=L walks_opened=2 walks_empty=1 members=65\n"
        "NPASS PACKET_MATCH label=L matched=1 handed_over=65\n"
        "NPASS PACKET_CAP label=L table=span_draws_per_walk size=512 hits=1 high_water=513\n"
        "NPASS PACKET_MEM label=L tally_calls=1\n"
        "NPASS FIXTURE_PHASE label=L group=packet_member hits=65\n"
        "NPASS PACKET_SITE site=root reads=17 sampled=0\n"
        'NPASS RRES example label=L note="old core object, by address"\n'
    )
    def fixture(cap):
        windows = "".join((common + cap).replace("label=L ", f"label={label} ") for label in LABELS)
        consumers = ("NPASS PACKET_CAP label=K2T table=header_observations high_water=2\n"
                     "NPASS RRES_ACCOUNT label=W2 unique_seen=65 missing=0\n")
        for label in ("W", "W0"):
            consumers += (f"NPASS RRES_PART label={label} members=65\n"
                          f"NPASS RRES_CAP label={label} table=w_index_members high_water=65\n")
        return BEGIN + windows + consumers + END

    old = fixture("NPASS PACKET_CAP label=L table=members_per_walk size=512 high_water=65 hits=0\n")
    new = fixture("NPASS PACKET_POOL label=L members_peak_per_walk=65 chunks_peak_in_use=3 "
                  "chunks_not_returned=0 pool_refusals=0\n")
    compare(old, new)
    release = "NPASS FIXTURE_PHASE label=L group=packet_release hits=1\n"
    compare(old, new.replace(END, release + END))
    compare(old, new.replace("reads=17 sampled=0", "sampled=0 reads=17"))
    row = "NPASS PACKET_SITE site=root reads=17 sampled=0\n"
    for changed in [new.replace(row, ""), new.replace(row, row * 2),
                    new.replace("sampled=0", "sampled=1"), new.replace(" sampled=0", ""),
                    new.replace("reads=17", "reads=17 extra=0"), new.replace("members=65", "members=0"),
                    new.replace("members_peak_per_walk=65", "members_peak_per_walk=512"), BEGIN + END]:
        try:
            compare(old, changed)
        except ValueError:
            continue
        raise ValueError("self-test accepted a changed or empty report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--executables", action="store_true")
    parser.add_argument("reports", nargs="*", type=Path, metavar="PATH")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("PASS under-512 comparator self-test")
        return
    if len(args.reports) != 2:
        parser.error("supply the baseline and candidate, in that order")
    rows, fields = compare(*(capture(path, args.executables) for path in args.reports))
    print(f"PASS under-512 parity: {rows} rows, {fields} fields")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"FAIL {error}")
