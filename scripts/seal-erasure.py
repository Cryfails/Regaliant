#!/usr/bin/env python3
"""Compare disabled release code with an otherwise identical hooks-elided release.

Pass metadata files for the linked MSVC images, produced by the integration
build. Each contains image, sha256, map, map_sha256, rustc, profile, target,
features, flags, native_tree and roots (audit function -> map symbol). Paths are
relative to the metadata file. Only the reference sets hooks_elided=true and
adds --cfg=seal_erasure_reference to flags. Keep the same LTO and ICF settings.
Use objdump from the existing toolchain. Names omitted from the map, unresolved
indirect calls, non-readonly data, and unavailable analysis remain unverified.
"""

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys


# Several roots require distinct monomorphizations (including both picture settings).
FUNCTIONS = (
    "LiveDraws::command",
    "LiveDispatch::dispatch",
    "DrawLane::draw_with",
    "SeamCompute::dispatch_with",
    "NativeImages::texture_used",
    "image ledger park",
    "image ledger restore",
    "image ledger carry",
    "restore_saved_depth",
    "replay_with::<StrictCensus,false,P> pictures off",
    "replay_with::<StrictCensus,false,P> pictures on",
    "Hook::command pictures off",
    "Hook::command pictures on",
    "DispatchAdapter::dispatch pictures off",
    "DispatchAdapter::dispatch pictures on",
    "World::holes_after_fence pictures off",
    "World::holes_after_fence pictures on",
    "VkRecorder::submit_wait pictures off",
    "VkRecorder::submit_wait pictures on",
    "CP copy",
    "CP fill",
    "reader-only packet",
    "RecordedBindings::global_range",
    "unmapped_field",
    "isa_bytes",
    "store_tile_completion",
    "waveor::chain_checked",
    "translation caller",
)
EXAMPLE_OFF = "seal_example_off"
EXAMPLE_ON = "seal_example_on"
REFERENCE_FLAG = "--cfg=seal_erasure_reference"


class Unverified(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise Unverified(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metadata(path):
    fields = json.loads(path.read_text(encoding="utf-8"))
    for key in ("image", "map"):
        fields[key] = path.parent / fields[key]
        require(digest(fields[key]) == fields["map_sha256" if key == "map" else "sha256"],
                f"{key} digest mismatch")
    require(fields["profile"].startswith(("release", "dist")), "requires release code generation")
    require(fields["target"] == "x86_64-pc-windows-msvc", "unsupported target")
    require(isinstance(fields["roots"], dict), "missing function map")
    return fields


def matching(candidate, reference):
    for key in ("rustc", "profile", "target", "features", "native_tree"):
        require(candidate[key] == reference[key] and (key == "features" or candidate[key]),
                f"missing or different {key}")
    require(candidate["hooks_elided"] is False and reference["hooks_elided"] is True,
            "expected an enabled build and its hooks-elided reference")
    flags = list(reference["flags"])
    require(flags.count(REFERENCE_FLAG) == 1 and REFERENCE_FLAG not in candidate["flags"],
            "expected exactly one reference cfg")
    flags.remove(REFERENCE_FLAG)
    require(flags == candidate["flags"], "compiler or linker flags differ")


@dataclass(frozen=True)
class Section:
    virtual: int
    raw: int
    size: int
    flags: int


class Image:
    """Read PE sections and base relocations from the verified linked image."""

    def __init__(self, path):
        self.data = path.read_bytes()
        pe = self.unpack("<I", 0x3C)[0]
        require(self.data[pe:pe + 4] == b"PE\0\0", "missing PE header")
        machine, count, self.timestamp = self.unpack("<HHI", pe + 4)
        require(machine == 0x8664, "unsupported PE machine")
        opt_len = self.unpack("<H", pe + 20)[0]
        opt = pe + 24
        require(self.unpack("<H", opt)[0] == 0x20B, "expected PE32+")
        self.base = self.unpack("<Q", opt + 24)[0]
        directories = self.unpack("<I", opt + 108)[0]
        require(directories > 5, "missing PE directories")
        self.sections = []
        for index in range(count):
            start = opt + opt_len + index * 40
            _, rva, size, raw = self.unpack("<IIII", start + 8)
            flags = self.unpack("<I", start + 36)[0]
            if size:
                self.sections.append(Section(self.base + rva, raw, size, flags))
        self.relocations = set()
        rva, length = self.unpack("<II", opt + 112 + 5 * 8)
        if length:
            raw = self.read(self.base + rva, length)[0]
            index = 0
            while index < len(raw):
                page, size = struct.unpack_from("<II", raw, index)
                require(size >= 8 and index + size <= len(raw), "invalid base relocation")
                for (offset,) in struct.iter_unpack("<H", raw[index + 8:index + size]):
                    if offset >> 12:
                        address = self.base + page + (offset & 0xFFF)
                        self.relocations.update(range(address, address + 8))
                index += size

    def unpack(self, form, offset):
        return struct.unpack_from(form, self.data, offset)

    def read(self, address, size):
        for section in self.sections:
            delta = address - section.virtual
            if 0 <= delta and delta + size <= section.size:
                start = section.raw + delta
                require(start + size <= len(self.data), "PE section outside image")
                return self.data[start:start + size], section.flags
        raise Unverified(f"unknown target {address:#x}")


# GNU objdump -dw -Mintel emits full instruction bytes and the resolved rip comment.
INSTRUCTION = re.compile(r"^\s*([\da-f]+):\s+((?:[\da-f]{2}\s+)+)\s*(.*?)\s*$", re.I)
NUMERIC_TARGET = re.compile(r"^(?:0x)?([\da-f]+)(?:\s+<[^>]+>)?$", re.I)
MEMORY_SIZES = {
    "BYTE": 1, "WORD": 2, "DWORD": 4, "QWORD": 8,
    "XMMWORD": 16, "YMMWORD": 32, "ZMMWORD": 64,
}
SYMBOL = re.compile(r"^\s*[\da-f]{4}:[\da-f]{8}\s+(\S+)\s+([\da-f]{16})\s", re.I)


def load_map(path, image):
    source = path.read_text(encoding="utf-8-sig")
    timestamp = re.search(r"Timestamp is ([\da-f]+)", source, re.I)
    preferred = re.search(r"Preferred load address is ([\da-f]+)", source, re.I)
    require(timestamp and preferred, "unsupported MSVC linker map")
    require(int(timestamp[1], 16) == image.timestamp and int(preferred[1], 16) == image.base,
            "map timestamp or image base differs")
    symbols = {}
    for line in source.splitlines():
        match = SYMBOL.match(line)
        if match:
            name, address = match.groups()
            address = int(address, 16)
            require(name not in symbols or symbols[name] == address, f"ambiguous map symbol {name}")
            symbols[name] = address
    require(symbols, "no resolved MSVC map symbols")
    return symbols


class Program:
    def __init__(self, image, code):
        self.image = image
        self.code = code

    @classmethod
    def disassemble(cls, path, image, objdump):
        code = {}
        with subprocess.Popen(
            [objdump, "-dw", "-Mintel", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
        ) as process:
            for line in process.stdout:
                match = INSTRUCTION.match(line)
                if match:
                    address, machine, assembly = match.groups()
                    code[int(address, 16)] = (bytes.fromhex(machine), assembly)
            require(process.wait() == 0 and code, "unable to disassemble release image")
        return cls(image, code)

    def graph(self, start):
        """Canonicalize the reachable instruction graph, from the actual linked code.

        Calls and local/tail jumps carry graph edges, so inlining and folded names
        do not hide reachable changes. Non-control-flow bytes preserve ABI/field
        offsets. Fixed-width readonly RIP loads also compare the underlying bytes.
        Anything whose target, storage, or identity cannot be followed fails closed.
        """
        order = {start: 0}
        pending = deque([start])
        graph = []
        while pending:
            address = pending.popleft()
            require(len(order) < 1_000_000, "reachable-code analysis limit")
            require(address in self.code, f"no instruction at {address:#x}")
            machine, assembly = self.code[address]
            actual, flags = self.image.read(address, len(machine))
            require(flags & 0x20000000 and machine == actual, f"stale disassembly at {address:#x}")
            require(self.image.relocations.isdisjoint(range(address, address + len(machine))),
                    f"unresolved absolute code relocation at {address:#x}")
            parts = assembly.split(None, 1)
            require(parts and "(bad)" not in assembly, f"undecodable instruction at {address:#x}")
            opcode = parts[0]
            operand = parts[1] if len(parts) == 2 else ""
            successor = address + len(machine)
            targets = [successor]
            token = machine
            if opcode.startswith("j") or opcode in ("loop", "loope", "loopne", "call"):
                match = NUMERIC_TARGET.fullmatch(operand)
                require(match, f"unresolved indirect {opcode} at {address:#x}")
                target = int(match[1], 16)
                targets = [target] if opcode == "jmp" else [target, successor]
                token = opcode
            elif opcode in ("ret", "retf", "ud2", "int3", "hlt"):
                targets = []
            elif "rip" in operand:
                rip = re.search(r"\[rip[^\]]*\]", operand)
                comment = re.search(r"#\s*(?:0x)?([\da-f]+)", operand)
                width = re.search(r"\b([A-Z]+) PTR", operand)
                require(rip and comment and width and opcode != "lea" and width[1] in MEMORY_SIZES,
                        f"unbounded RIP reference at {address:#x}")
                target = int(comment[1], 16)
                size = MEMORY_SIZES[width[1]]
                data, flags = self.image.read(target, size)
                require(not flags & 0x80000000 and self.image.relocations.isdisjoint(range(target, target + size)),
                        f"mutable or relocated data at {target:#x}")
                token = (opcode, operand[:rip.start()] + "[RIP]" + operand[rip.end():comment.start()].strip(), data)
            elif opcode in ("db", "byte", "xbegin", "syscall", "sysret", "int", "iretq", "repz", "bnd"):
                raise Unverified(f"unsupported control flow at {address:#x}")
            edges = []
            for target in targets:
                if target not in order:
                    order[target] = len(order)
                    pending.append(target)
                edges.append(order[target])
            graph.append((token, edges))
        return graph


def symbol_address(meta, symbols, name):
    key = meta["roots"].get(name, name)
    require(key in symbols, "no resolved symbol or inline owner in the release map")
    return symbols[key]


def compare(candidate_path, reference_path, objdump, names, example):
    candidate = metadata(candidate_path)
    reference = metadata(reference_path)
    matching(candidate, reference)
    current, current_map = read_program(candidate, objdump)
    baseline, baseline_map = read_program(reference, objdump)
    if example:
        for meta in (candidate, reference):
            require(meta.get("kind") == "seal-erasure-example", "expected standalone example artifact")
            output = subprocess.run([str(meta["image"].resolve())], capture_output=True, text=True, check=True)
            require("enabled witnesses as expected" in output.stdout, "example On positive control unavailable")
    results = {}
    for name in names:
        try:
            actual = symbol_address(candidate, current_map, name)
            expected = symbol_address(reference, baseline_map, name)
            require(current.graph(actual) == baseline.graph(expected), "reachable code or readonly data changed")
            results[name] = (True, "matching normalized release code and reachable data")
        except Unverified as error:
            results[name] = (False, str(error))
    return results


def read_program(meta, objdump):
    image = Image(meta["image"])
    symbols = load_map(meta["map"], image)
    return Program.disassemble(meta["image"], image, objdump), symbols


def self_test():
    # A tiny relocated compare/branch/return graph like the example Off decision.
    class Memory:
        relocations = set()

        def __init__(self, code):
            self.code = code

        def read(self, address, size):
            return self.code[address][0][:size], 0x20000000

    def sample(base, bound):
        code = {
            base: (bytes((0x83, 0xF9, bound)), f"cmp ecx,{bound:#x}"),
            base + 3: (b"\x77\x05", f"ja {base + 10:x}"),
            base + 5: (b"\x8d\x41\x01", "lea eax,[rcx+0x1]"),
            base + 8: (b"\xc3", "ret"),
            base + 10: (b"\x31\xc0", "xor eax,eax"),
            base + 12: (b"\xc3", "ret"),
        }
        return Program(Memory(code), code).graph(base)

    assert sample(0x1000, 7) == sample(0x2000, 7)
    assert sample(0x1000, 7) != sample(0x2000, 8)
    print("erasure checker controls passed (relocated equal graph, changed decision bound)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("reference", type=Path, nargs="?")
    parser.add_argument("--objdump", default="objdump")
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.candidate or not args.reference:
        parser.error("candidate and hooks-elided reference metadata are required")
    names = (EXAMPLE_OFF,) if args.example else FUNCTIONS
    try:
        results = compare(args.candidate, args.reference, args.objdump, names, args.example)
    except (Unverified, OSError, KeyError, ValueError, struct.error, subprocess.SubprocessError) as error:
        results = dict.fromkeys(names, (False, str(error)))
    if args.example and all(ok for ok, _ in results.values()):
        print(f"{EXAMPLE_ON} | verified | standalone positive control")
    for name, (okay, reason) in results.items():
        status = "verified" if okay else "unverified"
        print(f"{name} | {status} | {reason}")
    return 0 if all(ok for ok, _ in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
