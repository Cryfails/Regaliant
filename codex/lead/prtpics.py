#!/usr/bin/env python3
"""Collect the --prt-pictures outputs into one portable HTML gallery.

python -I codex/lead/prtpics.py TAG --perf-runs PERF_RUNS SESSION [SESSION ...]
A SESSION may also be a replay run folder containing the per-save *-session folders.
"""

import argparse
import csv
from html import escape
from pathlib import Path
import re
import shutil
from urllib.parse import quote


FRAME = re.compile(r"prtpics-f([0-9]+)")
MIP = re.compile(r"mip-([0-9]+)-side\.png")
TEXTURE = re.compile(r"texture-[0-9a-f]+-[0-9]+")
TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

STYLE = """
:root { color-scheme: dark; font: 16px system-ui, sans-serif; }
body { margin: auto; max-width: 100rem; padding: 1rem; background: #181a20; color: #f0f1f4; }
a { color: #9dceff; }
section { margin-block: 2rem; }
details { margin-block: .65rem; padding: .6rem .8rem; border: 1px solid #464b59; border-radius: .35rem; }
summary { cursor: pointer; overflow-wrap: anywhere; }
figure { margin: 1rem 0; }
img { display: block; max-width: 100%; height: auto; background: repeating-conic-gradient(#252730 0% 25%, #353843 0% 50%) 0 0 / 16px 16px; }
figcaption { margin: .4rem 0; }
"""


def folders(paths):
    sessions = {}
    for path in paths:
        direct = any(p.is_dir() and FRAME.fullmatch(p.name) for p in path.iterdir())
        candidates = [path] if direct else sorted(path.glob("*-session"))
        if not candidates:
            raise ValueError(f"{path} has no PRT picture sessions")
        for session in candidates:
            frames = [
                (int(match[1]), p)
                for p in session.iterdir()
                if p.is_dir() and (match := FRAME.fullmatch(p.name))
            ]
            if not frames:
                raise ValueError(f"{session} has no PRT picture frames")
            if session.name in sessions:
                raise ValueError(f"duplicate session name {session.name}")
            sessions[session.name] = sorted(frames)
    return sessions


def link(path, text):
    return f'<a href="{quote(path.as_posix())}">{escape(text)}</a>'


def collect(sessions, destination):
    destination.mkdir(parents=True, exist_ok=False)
    page = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>PRT texture comparisons</title>",
        f"<style>{STYLE}</style><h1>PRT texture comparisons</h1>",
        "<p>Native replay is on the left and old-core saved bytes are on the right. "
        "Purple checks mark unavailable reference bytes. A frame-start picture can "
        "predate writes in replay. Mip grids list array layers or volume slices from "
        "left to right, then top to bottom, with samples in index order within each "
        "layer. Each native preview was captured after its first recorded descriptor "
        "reference. Command locations list the references resolved by replay.</p>",
    ]
    for session, frames in sorted(sessions.items()):
        page.append(f"<section><h2>{escape(session)}</h2>")
        for frame, source in frames:
            relative = Path(session) / source.name
            page.append(f"<h3>Frame {frame}</h3>")
            target = destination / relative
            target.mkdir(parents=True)
            manifest = source / "textures.tsv"
            shutil.copy2(manifest, target / manifest.name)
            with manifest.open(encoding="utf-8", newline="") as stream:
                rows = csv.DictReader(stream, delimiter="\t")
                if rows.fieldnames != ["texture", "summary"]:
                    raise ValueError(f"{manifest} has an invalid texture list")
                for row in rows:
                    render_texture(page, source, destination, relative, row)
            page.append(f"<p>{link(relative / manifest.name, 'Texture list')}</p>")
            coverage = source / "descriptor-coverage.txt"
            if coverage.is_file():
                shutil.copy2(coverage, target / coverage.name)
                page.append(f"<p>{link(relative / coverage.name, 'Descriptor capture limits')}</p>")
        page.append("</section>")
    (destination / "index.html").write_text("\n".join(page) + "\n", encoding="utf-8")


def render_texture(page, source, destination, relative, row):
    name = row["texture"]
    if name is None or not TEXTURE.fullmatch(name) or row["summary"] is None:
        raise ValueError(f"invalid texture entry in {source / 'textures.tsv'}")
    source = source / name
    relative = relative / name
    target = destination / relative
    target.mkdir()
    page.append(f"<details><summary>{escape(row['summary'])}</summary>")
    metadata = ["commands.txt", "regions.txt", "mips.tsv"]
    page.append("<p>")
    for filename in metadata:
        if (source / filename).is_file():
            shutil.copy2(source / filename, target / filename)
            page.append(link(relative / filename, filename))
    page.append("</p>")
    levels = {}
    if (source / "mips.tsv").is_file():
        with (source / "mips.tsv").open(encoding="utf-8", newline="") as stream:
            levels = {int(level["mip"]): level for level in csv.DictReader(stream, delimiter="\t")}
    mips = sorted(
        int(match[1])
        for image in source.iterdir()
        if image.is_file() and (match := MIP.fullmatch(image.name))
    )
    if not mips:
        page.append("<p>No mip previews were written.</p>")
    for mip in mips:
        level = levels.get(mip, {})
        samples = level.get("samples", "1")
        count = f" · {escape(samples)} samples per layer" if samples != "1" else ""
        reference = level.get("reference", "available")
        note = f" · {escape(reference)}" if reference != "available" else ""
        native, old, pair = [f"mip-{mip}-{kind}.png" for kind in ("native", "old", "side")]
        for filename in (native, old, pair):
            shutil.copy2(source / filename, target / filename)
        page.extend([
            "<figure>",
            f'<img loading="lazy" src="{quote((relative / pair).as_posix())}" '
            f'alt="Mip {mip}: native on the left, saved bytes on the right">',
            f"<figcaption>Mip {mip}{count} · {link(relative / native, 'Native')} · "
            f"{link(relative / old, 'Saved')}{note}</figcaption></figure>",
        ])
    page.append("</details>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--perf-runs", type=Path, required=True)
    args = parser.parse_intermixed_args()
    if not TAG.fullmatch(args.tag):
        parser.error("tag must contain only letters, digits, dots, dashes or underscores")
    destination = args.perf_runs / "pictures" / f"prtpics-{args.tag}"
    try:
        collect(folders(args.sessions), destination)
    except (OSError, ValueError) as error:
        parser.exit(2, f"prtpics: {error}\n")
    print(destination / "index.html")


if __name__ == "__main__":
    main()
