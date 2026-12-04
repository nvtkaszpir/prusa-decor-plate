"""Generate the Zensical documentation sources: pattern gallery, licence and constraint pages.

Render the images first, then generate ``docs/`` and build the site::

    decor-plate all --variants --dpi 100 --no-svg --no-preview --out out/docs
    python -m decor_plate.docsite --images out/docs --docs docs
    zensical build

The docs directory is wiped and rewritten on every run; its content depends only on the registry,
the images and the repository's ``licenses.md``, ``constraints-reverse-engineering.md``,
``transfer-2d-paper-print-onto-first-layer-of-3d-print.md``, ``discovery.md`` and ``LICENSE``.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from decor_plate.cli import Job, _names, all_jobs
from decor_plate.patterns import DESCRIPTIONS, PATTERNS

CONTEST_URL = "https://blog.prusa3d.com/the-decor-sheet-contest-choose-the-next-design-and-win-a-usd-500-voucher/"
MAX_WIDTH = 900
"""Images wider than this are downscaled for the site."""

GREY_LEVELS = 4
"""Downscaled images keep this many grey levels (2-bit PNG): anti-aliased edges at a fraction of 8-bit size."""

COPIED = {
    "licenses.md": "licenses.md",
    "constraints-reverse-engineering.md": "constraints.md",
    "transfer-2d-paper-print-onto-first-layer-of-3d-print.md": "print-test.md",
    "discovery.md": "discovery.md",
}
"""Repository documents copied into the site: source name -> page name."""

LINK_TARGETS = {**COPIED, "LICENSE": "license.md", "README.md": "index.md"}
"""Relative link targets of the copied documents, rewritten to their site pages."""

THEME_DIR = "theme"
"""Repository directory copied verbatim into the docs root: stylesheets and assets referenced by zensical.toml."""

_LINK = re.compile(r"\]\((?P<target>[^)#\s]+)(?P<anchor>#[^)\s]*)?\)")
_CELL_SPLIT = re.compile(r"(?<!\\)\|")


def stem(job: Job) -> str:
    return job.stem or job.name


def flag_args(options: dict[str, Any]) -> str:
    """CLI flags setting ``options``: ``--field-name value``, bools as ``--x`` / ``--no-x``."""
    flags = []
    for field, value in options.items():
        flag = field.replace("_", "-")
        if isinstance(value, bool):
            flags.append(f"--{flag}" if value else f"--no-{flag}")
        else:
            flags.append(f"--{flag} {value}")
    return " ".join(flags)


def license_rows(text: str) -> dict[str, list[str]]:
    """Family -> ``[origin, status, contest use]`` from the "Pattern families" table of ``licenses.md``.

    A row naming several families (``| `a`, `b` | ...``) applies to each of them.
    """
    start = text.find("## Pattern families")
    if start < 0:
        return {}
    end = text.find("\n## ", start + 1)
    rows: dict[str, list[str]] = {}
    for line in text[start : end if end >= 0 else None].splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in _CELL_SPLIT.split(line.strip().strip("|"))]
        if len(cells) < 5:
            continue
        for family in re.findall(r"`([^`]+)`", cells[0]):
            rows[family] = cells[2:5]
    return rows


def rewrite_links(text: str) -> str:
    """Point relative links between the repository documents at their site pages."""

    def repl(m: re.Match[str]) -> str:
        target = LINK_TARGETS.get(m["target"])
        return m[0] if target is None else f"]({target}{m['anchor'] or ''})"

    return _LINK.sub(repl, text)


def copy_image(src: Path, dst: Path) -> None:
    """Copy ``src``; downscale to ``MAX_WIDTH`` as a 2-bit grey PNG if wider, keeping its text chunks."""
    with Image.open(src) as im:
        if im.width <= MAX_WIDTH:
            shutil.copyfile(src, dst)
            return
        size = (MAX_WIDTH, round(im.height * MAX_WIDTH / im.width))
        grey = im.convert("L").resize(size, Image.Resampling.LANCZOS)
        info = PngInfo()
        for key, value in im.text.items():
            info.add_itxt(key, value)
    top = GREY_LEVELS - 1
    levels = grey.point(lambda v: (v * top + 127) // 255)
    out = Image.frombytes("P", size, levels.tobytes())
    out.putpalette([round(i * 255 / top) for i in range(GREY_LEVELS) for _ in range(3)])
    out.save(dst, "PNG", optimize=True, bits=2, pnginfo=info)


def _card(image: str, href: str, lines: list[str]) -> list[str]:
    body = [f"-   [![{Path(image).stem}]({image}){{ loading=lazy }}]({href})", ""]
    body += [f"    {line}" if line else "" for line in lines]
    return body + [""]


def _grid(cards: list[list[str]]) -> list[str]:
    return ['<div class="grid cards" markdown>', "", *(line for card in cards for line in card), "</div>", ""]


def _variant_count(n: int) -> str:
    return "defaults only" if n == 0 else f"{n} variant{'s' * (n != 1)}"


def index_page(families: dict[str, list[Job]]) -> str:
    first, jobs = next(iter(families.items()))
    variant = next((j for j in jobs if j.options), None)
    n_jobs = sum(map(len, families.values()))
    usage = [f"uv run decor-plate {first}"]
    if variant is not None:
        usage.append(f"uv run decor-plate {first} {flag_args(variant.options)}")
    usage += [
        f"uv run decor-plate {first} --help",
        "uv run decor-plate all --variants --jobs 8",
    ]
    lines = [
        "# Prusa Decor Sheet pattern generator",
        "",
        "`decor-plate` generates black-and-white stencil patterns (weaves, mazes, tilings, fractals, op-art and more)",
        f"for the [Prusa Decor Sheet contest]({CONTEST_URL}), and checks every result against the contest rules.",
        "",
        "## Contest rules in short",
        "",
        "- The sheet footprint is exactly 254 x 251 mm (width x height).",
        "- A solid, uncut 5 mm frame runs around the whole perimeter.",
        "- Every line or solid feature and every gap is at least 1.5 mm wide.",
        "- All material is one connected region tied to the frame: no floating islands.",
        "- The design is a repeating, all-over pattern, not a single centred illustration.",
        "",
        "In every image, **black is stencil material** (including the frame) and **white is cut out**.",
        "[Constraints](constraints.md) explains where these rules come from.",
        "",
        "## Contents",
        "",
        f"- [Gallery](gallery/index.md): {len(families)} pattern families and {n_jobs - len(families)} variants,"
        f" {n_jobs} images in total.",
        "- [Constraints](constraints.md): why the contest rules are what they are.",
        "- [Print test](print-test.md): testing a pattern on the bottom of a 3D print with an office printer.",
        "- [Licenses](licenses.md): origin and contest eligibility of every pattern family.",
        "- [License](license.md): the MIT License of the code.",
        "",
        "## Usage",
        "",
        "```sh",
        "uv sync",
        *usage,
        "```",
        "",
        "Each run writes a production PNG, an SVG and a preview image to `out/` and prints the rule checks.",
        "Every pattern option is a flag (`--field-name value`; on/off options as `--x` / `--no-x`).",
        "The gallery images are 100 dpi renders; generate full-resolution files with the CLI.",
        "",
    ]
    return "\n".join(lines)


def gallery_page(families: dict[str, list[Job]]) -> str:
    n_jobs = sum(map(len, families.values()))
    lines = [
        "# Gallery",
        "",
        f"{len(families)} pattern families, {n_jobs - len(families)} variants. Each card shows a family with its",
        "default options; open it for every variant, the CLI options and its licence notes.",
        "Black is stencil material, white is cut out.",
        "",
    ]
    cards = [
        _card(
            f"../images/{name}.png",
            f"{name}.md",
            [f"[`{name}`]({name}.md) · {_variant_count(len(jobs) - 1)}", "", DESCRIPTIONS[name]],
        )
        for name, jobs in families.items()
    ]
    return "\n".join(lines + _grid(cards))


def family_page(name: str, jobs: list[Job], licence: list[str] | None) -> str:
    variant = next((j for j in jobs if j.options), None)
    usage = [f"uv run decor-plate {name}"]
    if variant is not None:
        usage.append(f"uv run decor-plate {name} {flag_args(variant.options)}")
    usage.append(f"uv run decor-plate {name} --help")
    lines = [
        f"# {name}",
        "",
        DESCRIPTIONS[name],
        "",
        "## Usage",
        "",
        "```sh",
        *usage,
        "```",
        "",
        "## Variants",
        "",
        f"The default options and {_variant_count(len(jobs) - 1)}; each variant changes one option,"
        " as `decor-plate all --variants` renders them. Black is material, white is cut out.",
        "",
    ]
    cards = [
        _card(
            f"../images/{stem(job)}.png",
            f"../images/{stem(job)}.png",
            [f"`{stem(job)}` · " + (f"`{flag_args(job.options)}`" if job.options else "defaults")],
        )
        for job in jobs
    ]
    lines += _grid(cards)
    lines += [
        "## License",
        "",
        "The `decor-plate` code is released under the [MIT License](../license.md); the licence places no",
        "restriction on the patterns it generates.",
        "",
    ]
    if licence is None:
        lines += [
            "This family has no entry in the licensing table yet;"
            " see [Licensing and contest eligibility](../licenses.md).",
            "",
        ]
    else:
        origin, status, use = licence
        lines += [
            f"- **Origin and sources:** {origin}",
            f"- **Status:** {status}",
            f"- **Contest use:** {use}",
            "",
            "Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in"
            " [Licensing and contest eligibility](../licenses.md).",
            "",
        ]
    return "\n".join(lines)


def license_page(text: str) -> str:
    return "\n".join(
        [
            "# License",
            "",
            "The `decor-plate` code is released under the MIT License below.",
            "[Licenses](licenses.md) records where every pattern family comes from and whether it may be entered.",
            "",
            "```text",
            text.rstrip("\n"),
            "```",
            "",
        ]
    )


def nav_files(families: dict[str, list[Job]]) -> dict[str, str]:
    """``awesome-nav`` files: top-level pages, and the gallery in alphabetical order."""
    root = "\n".join(
        [
            "nav:",
            "  - Home: index.md",
            "  - Licenses: licenses.md",
            "  - Constraints: constraints.md",
            "  - Print test: print-test.md",
            "  - Discovery: discovery.md",
            "  - License: license.md",
            "  - Gallery: gallery",
            "",
        ]
    )
    gallery = "\n".join(["nav:", "  - index.md", *(f"  - {name}.md" for name in families), ""])
    return {".nav.yml": root, "gallery/.nav.yml": gallery}


def build(images: Path, docs: Path, *, names: tuple[str, ...] | None = None, source: Path = Path(".")) -> int:
    """Recreate ``docs`` from the rendered ``images``; return the number of images copied.

    Raises ``FileNotFoundError`` naming every job whose ``<stem>.png`` is missing from ``images``, and, for a
    full build (no ``names``), ``ValueError`` naming every stale ``<stem>.png`` that matches no job.
    """
    jobs = all_jobs(names or tuple(PATTERNS), variants=True)
    stems = {stem(j) for j in jobs}
    missing = [stem(j) for j in jobs if not (images / f"{stem(j)}.png").is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image(s) missing from {images}: {', '.join(missing)}")
    if names is None:
        stale = sorted(
            p.name for p in images.glob("*.png") if p.stem not in stems and not p.name.startswith("gallery")
        )
        if stale:
            raise ValueError(f"{len(stale)} stale image(s) in {images} match no job; delete them: {', '.join(stale)}")
    grouped: dict[str, list[Job]] = {}
    for job in jobs:
        grouped.setdefault(job.name, []).append(job)
    families = dict(sorted(grouped.items()))  # gallery cards, pages and nav are alphabetical
    licences = license_rows((source / "licenses.md").read_text(encoding="utf-8"))

    if docs.exists():
        shutil.rmtree(docs)
    (docs / "images").mkdir(parents=True)
    (docs / "gallery").mkdir()
    if (source / THEME_DIR).is_dir():
        shutil.copytree(source / THEME_DIR, docs, dirs_exist_ok=True)
    for job in jobs:
        copy_image(images / f"{stem(job)}.png", docs / "images" / f"{stem(job)}.png")

    pages = {
        "index.md": index_page(families),
        "gallery/index.md": gallery_page(families),
        "license.md": license_page((source / "LICENSE").read_text(encoding="utf-8")),
        **{f"gallery/{name}.md": family_page(name, fam, licences.get(name)) for name, fam in families.items()},
        **{dst: rewrite_links((source / src).read_text(encoding="utf-8")) for src, dst in COPIED.items()},
        **nav_files(families),
    }
    for path, text in pages.items():
        (docs / path).write_text(text, encoding="utf-8")
    return len(jobs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m decor_plate.docsite",
        description="Generate the documentation site sources (gallery, licences, constraints) for Zensical.",
    )
    parser.add_argument("--images", type=Path, required=True, metavar="DIR", help="rendered <stem>.png images")
    parser.add_argument("--docs", type=Path, required=True, metavar="DIR", help="docs directory to (re)create")
    parser.add_argument("--only", type=_names, default=None, metavar="NAMES", help="comma-separated pattern subset")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("."),
        metavar="DIR",
        help="repository root holding licenses.md, constraints-reverse-engineering.md, "
        "transfer-2d-paper-print-onto-first-layer-of-3d-print.md and LICENSE",
    )
    args = parser.parse_args(argv)
    try:
        count = build(args.images, args.docs, names=args.only, source=args.source)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.docs} ({count} images)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
