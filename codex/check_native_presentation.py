#!/usr/bin/env python3
"""Check a drained P14 validation log and its native ticket captures.

Pass each PNG as --capture COPY=PATH. COPY is the id on its RPERF CAPTURE
line. The checker expects the native screenshot encoder's RGBA8 output.
It measures distinct RGB pictures and nonblack pixels. Recognition of scene
content still requires inspecting the captures alongside the route log.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import struct
import zlib


PHASES = ("intro", "statue_menu", "continue", "offline", "gameplay")
ANIMATED = {"intro", "gameplay"}
CHECKS = {
    "route": "old_submits old_packets old_draws old_dispatches duplicate_issues",
    "input": "unowned_required ambiguous_required invented_operations",
    "shaders": "required_missing pending_draws incompatible_interfaces gameplay_compiles",
    "writes": "lost_required_receipts published_unrecorded stale_versions_used",
    "aliases": "required_unresolved unknown_bytes_consumed",
    "compression": "required_unresolved fabricated_clears",
    "depth": "required_import_failures stale_planes_used",
    "sparse": "required_missing_regions invalid_binds",
    "indirect": "missing_required_producers fabricated_arguments",
    "queues": "unordered_required_reads pending_effect_reads",
    "cpu": "unresolved_required_reads stale_reads",
    "display": "failed_required_writers incomplete_copies diagnostic_images",
}
ZERO = {
    "graphics_refused", "compute_refused", "unknown_ops", "cpu_read_of_unrun_output",
    "presented_hue_clear", "present_ring_failed", "present_attempt_failed", "display_transfer",
    "presented_refused_repeat", "presented_unclassified_repeat",
}
PROGRESS = {"draw_calls_recorded", "draw_calls_complete_seen", "present_ticketed", "presented_new_picture"}
FIELDS = re.compile(r"(?:^|\s)([a-z_0-9]+)=([^\s]+)")
EVENT = re.compile(r"\bRPERF (COPY|WINDOW|CHECK|CAPTURE|VALIDATION) (.*)$")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def fields(line):
    pairs = FIELDS.findall(line)
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate field")
    return result


def number(row, key, minimum=0, base=10):
    value = int(row[key], base)
    require(value >= minimum, f"invalid {key}={value}")
    return value


def png_pixels(path, size, expected_bytes, expected_crc):
    """Return a digest of decoded RGB rows and whether any RGB is nonzero."""
    w, h = size
    stride = 4 * w + 1
    raw_size = stride * h
    require(path.stat().st_size == expected_bytes and expected_bytes <= raw_size * 2 + 1024,
            "wrong capture length")
    png = path.read_bytes()
    require(zlib.crc32(png) == expected_crc and png.startswith(PNG_SIGNATURE), "wrong capture CRC or signature")
    pos = len(PNG_SIGNATURE)
    chunks = {}
    for kind in (b"IHDR", b"IDAT", b"IEND"):
        require(len(png) - pos >= 12, "truncated PNG chunk")
        length, name = struct.unpack_from(">I4s", png, pos)
        end = pos + 8 + length
        require(name == kind and end + 4 <= len(png), "unexpected PNG chunk")
        crc, = struct.unpack_from(">I", png, end)
        require(zlib.crc32(png[pos + 4:end]) == crc, "invalid PNG chunk CRC")
        chunks[name] = png[pos + 8:end]
        pos = end + 4
    require(pos == len(png) and not chunks[b"IEND"], "invalid PNG ending")
    require(chunks[b"IHDR"] == struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0), "wrong native capture dimensions or format")
    inflater = zlib.decompressobj()
    raw = inflater.decompress(chunks[b"IDAT"], raw_size + 1)
    require(len(raw) == raw_size and inflater.eof and not inflater.unused_data, "invalid PNG image data")
    digest = hashlib.sha256(struct.pack(">II", w, h))
    nonblack = False
    for offset in range(0, raw_size, stride):
        require(raw[offset] == 0, "unsupported native capture row filter")
        rgba = raw[offset + 1:offset + stride]
        for channel in range(3):
            values = rgba[channel::4]
            digest.update(values)
            if not nonblack:
                nonblack = values.count(0) != len(values)
    return digest.digest(), nonblack


@dataclass
class Copy:
    address: int
    width: int
    height: int
    recording: int
    flip: int | None = None
    batch: tuple[str, int] | None = None
    completed: bool = False

    @staticmethod
    def target(row):
        address = number(row, "address", 1, base=0)
        width, height = (number(row, key, 1) for key in ("width", "height"))
        require(width <= 16384 and height <= 16384, "oversized display copy")
        return address, width, height

    def update(self, stage, row):
        if stage == "invalid":
            raise ValueError(f"invalid display copy progress: {row['reason']}")
        if stage == "associated":
            require((self.address, self.width, self.height) == self.target(row),
                    "flip and recorded display source differ")
            require(self.flip is None, "copy associated twice")
            self.flip = number(row, "flip", 1)
            return
        batch = (row["timeline"], number(row, "batch", 1))
        require(re.fullmatch(r"(?:queue|graphics)/\d+", batch[0]), "invalid copy timeline")
        require(number(row, "recording") == self.recording, "batch did not contain the observed recording")
        if stage == "submitted":
            require(self.batch is None, "copy submitted twice")
            self.batch = batch
        elif stage == "completed":
            require(not self.completed and batch == self.batch, "completion did not match its submission")
            self.completed = True
        else:
            raise ValueError(f"unknown copy stage {stage}")


@dataclass(frozen=True)
class Window:
    phase: str
    kind: str
    copy: int

    @classmethod
    def from_row(cls, row):
        phase, kind, copy = row["phase"], row["kind"], number(row, "copy")
        require(phase in PHASES, f"unknown scene {phase}")
        require(kind in ("fresh", "game_repeat", "refused_repeat", "diagnostic"), f"unknown window source {kind}")
        require((copy == 0) == (kind == "diagnostic"), "window source has the wrong copy identity")
        return cls(phase, kind, copy)


class Report:
    def __init__(self):
        self.errors = []
        self.checks = set()
        self.counters = defaultdict(list)
        self.store_loaded = False
        self.copies = {}
        self.queued = {}
        self.presented = {}
        self.captures = {}
        self.final = False

    def read(self, log):
        for line_no, line in enumerate(log, 1):
            try:
                self.line(line)
            except (KeyError, ValueError) as error:
                self.errors.append(f"line {line_no}: {error}")

    def line(self, line):
        require("NFRAME STOP" not in line and "stream not readable" not in line, "native stream stopped")
        event = EVENT.search(line)
        if event is None:
            if "consumers=installed store=loaded" in line:
                self.store_loaded = True
            for key, value in FIELDS.findall(line):
                if key in ZERO | PROGRESS:
                    count = int(value)
                    require(count >= 0, f"invalid {key}={count}")
                    self.counters[key].append(count)
            return
        kind, payload = event.groups()
        require(not self.final, "validation evidence arrived after final close")
        row = fields(payload)
        if kind == "CHECK":
            group = payload.split()[0]
            require(group in CHECKS, f"unknown check group {group}")
            require(group not in self.checks, f"duplicate final check group {group}")
            for key in CHECKS[group].split():
                require(number(row, key) == 0, f"{group} {key}={row[key]}")
            self.checks.add(group)
        elif kind == "COPY":
            copy_id, stage = number(row, "id", 1), row["stage"]
            if stage == "recorded":
                require(copy_id not in self.copies, "recorded copy id reused")
                self.copies[copy_id] = Copy(*Copy.target(row), recording=number(row, "recording"))
            else:
                self.copies[copy_id].update(stage, row)
        elif kind == "WINDOW":
            self.window(row)
        elif kind == "CAPTURE":
            copy_id = number(row, "copy", 1)
            require(copy_id not in self.captures, "duplicate capture for copy")
            self.captures[copy_id] = (row["phase"], number(row, "bytes", 1), number(row, "crc32", base=16))
        else:
            require(row == {"final": "1"}, "invalid final marker")
            self.final = True

    def window(self, row):
        window = Window.from_row(row)
        flip, stage = number(row, "flip", 1), row["stage"]
        if stage == "queued":
            require(flip not in self.queued, "flip queued twice")
            if window.kind == "fresh":
                copy = self.copies[window.copy]
                require(copy.flip == flip and copy.batch is not None, "fresh window flip lacks its submitted copy")
            self.queued[flip] = window
        elif stage == "presented":
            require(flip not in self.presented and self.queued.get(flip) == window,
                    "presented flip does not match the queued copy and scene")
            self.presented[flip] = window
        elif stage == "failed":
            raise ValueError(f"window presentation failed at flip {flip}")
        else:
            raise ValueError(f"unknown window stage {stage}")

    def verify(self, files):
        if not self.final:
            self.errors.append("no orderly final validation marker")
        if not self.store_loaded:
            self.errors.append("prepared store and consumers were not observed")
        self.errors.extend(f"missing final check group {name}" for name in sorted(CHECKS.keys() - self.checks))
        for key in sorted(ZERO):
            if not self.counters[key] or any(self.counters[key]):
                self.errors.append(f"{key} is missing or nonzero")
        for key in sorted(PROGRESS):
            series = self.counters[key]
            if len(series) < 2 or series[-1] <= series[0] or any(a > b for a, b in zip(series, series[1:])):
                self.errors.append(f"{key} did not increase monotonically")

        fresh = {}
        intro_batches = []
        repeats = Counter()
        last = None
        phase_index = 0
        for flip, window in sorted(self.presented.items()):
            next_phase = PHASES.index(window.phase)
            if next_phase < phase_index:
                self.errors.append(f"flip {flip} regressed from {PHASES[phase_index]} to {window.phase}")
            phase_index = max(phase_index, next_phase)
            if window.kind == "fresh":
                copy = self.copies[window.copy]
                if not copy.completed:
                    self.errors.append(f"flip {flip} has no observed copy completion")
                    continue
                fresh[window.copy] = window.phase
                if window.phase == "intro" and len(intro_batches) < 3:
                    intro_batches.append(copy.batch)
                last = window.copy
            elif window.kind == "game_repeat" and last == window.copy:
                repeats[window.phase] += 1
            else:
                self.errors.append(f"flip {flip} has unverified or unacceptable source {window.kind}")
        for flip in self.queued.keys() - self.presented.keys():
            self.errors.append(f"flip {flip} was queued without a confirmed window result")
        if len(set(intro_batches)) != 3:
            self.errors.append("the intro needs three fresh presentations with independent completed copy batches")

        pictures = defaultdict(set)
        nonblack = Counter()
        for copy_id, path in files.items():
            try:
                phase, length, crc = self.captures[copy_id]
                require(fresh.get(copy_id) == phase, "capture has no matching fresh presentation")
                copy = self.copies[copy_id]
                digest, visible = png_pixels(path, (copy.width, copy.height), length, crc)
                pictures[phase].add(digest)
                nonblack[phase] += visible
            except (KeyError, OSError, ValueError, zlib.error) as error:
                self.errors.append(f"capture for copy {copy_id}: {error}")
        counts = Counter(fresh.values())
        for phase in PHASES:
            minimum = 2 if phase in ANIMATED else 1
            distinct = len(pictures[phase])
            print(f"{phase} fresh={counts[phase]} distinct_captures={distinct} nonblack_captures={nonblack[phase]} game_repeats={repeats[phase]}")
            if counts[phase] < minimum or distinct < minimum or not nonblack[phase]:
                self.errors.append(f"{phase} lacks the required fresh, distinct, nonblack evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--capture", metavar="COPY=PATH", action="append", default=[])
    args = parser.parse_args()
    files = {}
    for capture in args.capture:
        copy_id, sep, path = capture.partition("=")
        if not sep or not copy_id.isdecimal() or not path or int(copy_id) in files or int(copy_id) == 0:
            parser.error(f"invalid or repeated capture {capture!r}")
        files[int(copy_id)] = Path(path)

    report = Report()
    try:
        with args.log.open(encoding="utf-8-sig", errors="replace") as log:
            report.read(log)
    except OSError as error:
        parser.error(str(error))
    report.verify(files)
    if report.errors:
        for error in report.errors[:20]:
            print(f"FAIL {error}")
        if len(report.errors) > 20:
            print(f"FAIL {len(report.errors) - 20} further failures")
        return 1
    print("PASS copy, window and capture evidence. Review the captures for recognizable scene content.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
