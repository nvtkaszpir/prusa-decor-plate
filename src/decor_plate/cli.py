"""Command-line entry point: generate, export and validate decor sheet patterns.

One subcommand per registered pattern (options derived from its params dataclass) plus ``all``.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args, get_origin, get_type_hints

from decor_plate.patterns import DESCRIPTIONS, PATTERNS
from decor_plate.render import rasterize, save_gallery, save_png, save_preview, save_svg
from decor_plate.spec import Pattern
from decor_plate.validate import validate

SHEET_FIELDS = frozenset({"width_mm", "height_mm", "frame_mm", "min_feature_mm", "min_gap_mm"})
"""Params fields fixed by the contest rules; never exposed as options."""

_HELP = {float: "number", int: "integer", bool: "flag", str: "text"}


def _common_options() -> argparse.ArgumentParser:
    o = argparse.ArgumentParser(add_help=False)
    g = o.add_argument_group("output options")
    g.add_argument("--out", type=Path, default=Path("out"), metavar="DIR", help="output directory")
    g.add_argument("--dpi", type=float, default=600.0, help="production PNG resolution")
    g.add_argument("--validate-dpi", type=float, default=300.0, help="validation raster resolution")
    g.add_argument("--invert", action="store_true", help="render material white instead of black")
    g.add_argument("--no-validate", action="store_true", help="skip the contest rule checks")
    g.add_argument("--no-preview", action="store_true", help="skip the preview image")
    g.add_argument("--no-svg", action="store_true", help="skip the SVG export")
    g.add_argument("--preview-width", type=int, default=2400, help="preview width in px")
    return o


def _add_param_options(parser: argparse.ArgumentParser, params_cls: type) -> None:
    """Add ``--field-name`` for every pattern-specific dataclass field (type, choices, default)."""
    hints = get_type_hints(params_cls)
    group = parser.add_argument_group("pattern options")
    for field in dataclasses.fields(params_cls):
        if field.name in SHEET_FIELDS:
            continue
        flag = "--" + field.name.replace("_", "-")
        hint = hints[field.name]
        if get_origin(hint) is Literal:
            group.add_argument(flag, choices=get_args(hint), default=field.default, help="choice")
        elif hint is bool:
            group.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default, help="flag")
        else:
            group.add_argument(flag, type=hint, default=field.default, help=_HELP[hint])


def build_parser() -> argparse.ArgumentParser:
    common = _common_options()
    parser = argparse.ArgumentParser(prog="decor-plate", description="Generate Prusa Decor Sheet stencil patterns.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="PATTERN")
    for name, (params_cls, _) in PATTERNS.items():
        p = sub.add_parser(
            name,
            parents=[common],
            help=DESCRIPTIONS[name],
            description=DESCRIPTIONS[name],
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        _add_param_options(p, params_cls)
    p_all = sub.add_parser(
        "all",
        parents=[common],
        help="every pattern with default options, plus a gallery",
        description="Generate every registered pattern with its default options and write gallery.png.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p_all.add_argument_group("batch options")
    g.add_argument(
        "--variants",
        action="store_true",
        help="also run every non-default value of every choice option, one at a time; writes gallery-variants.png",
    )
    g.add_argument("--only", type=_names, default=None, metavar="NAMES", help="comma-separated pattern subset")
    g.add_argument("--jobs", type=int, default=1, metavar="N", help="patterns generated in parallel")
    return parser


def _names(value: str) -> tuple[str, ...]:
    names = tuple(n.strip() for n in value.split(",") if n.strip())
    unknown = [n for n in names if n not in PATTERNS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown pattern(s): {', '.join(unknown)}")
    return names


class Job(NamedTuple):
    """One generator run of ``all``: output stem (``None`` keeps the pattern's own name) and options."""

    stem: str | None
    name: str
    options: dict[str, Any]


def variant_jobs(name: str, params_cls: type) -> list[Job]:
    """Every non-default value of every Literal field, one field at a time, stemmed ``<name>-<value>``.

    A value shared by two Literal fields is stemmed ``<name>-<field>-<value>`` instead.
    """
    hints = get_type_hints(params_cls)
    literals = [
        (f, get_args(hints[f.name]))
        for f in dataclasses.fields(params_cls)
        if f.name not in SHEET_FIELDS and get_origin(hints[f.name]) is Literal
    ]
    shared = Counter(v for _, values in literals for v in values)
    return [
        Job(f"{name}-{f.name}-{v}" if shared[v] > 1 else f"{name}-{v}", name, {f.name: v})
        for f, values in literals
        for v in values
        if v != f.default
    ]


def all_jobs(names: tuple[str, ...], *, variants: bool) -> list[Job]:
    """Jobs in registry order: each pattern's defaults, then (optionally) its variants."""
    jobs: list[Job] = []
    for name, (params_cls, _) in PATTERNS.items():
        if name not in names:
            continue
        jobs.append(Job(None, name, {}))
        if variants:
            jobs.extend(variant_jobs(name, params_cls))
    return jobs


def _generate(name: str, options: dict[str, Any]) -> Pattern | None:
    """Run one generator; report a ``ValueError`` on stderr and return ``None``."""
    params_cls, generate = PATTERNS[name]
    try:
        return generate(params_cls(**options))
    except ValueError as exc:
        print(f"error: {name}: {exc}", file=sys.stderr)
        return None


def _export(pattern: Pattern, args: argparse.Namespace) -> bool:
    """Write the outputs, then validate unless disabled; return whether the pattern passed."""
    print(f"pattern: {pattern.name} " + " ".join(f"{k}={v}" for k, v in pattern.meta.items()))
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    png = out / f"{pattern.name}.png"
    save_png(rasterize(pattern, args.dpi), png, args.dpi, invert=args.invert)
    print(f"wrote {png}")
    if not args.no_svg:
        svg = out / f"{pattern.name}.svg"
        save_svg(pattern, svg, invert=args.invert)
        print(f"wrote {svg}")
    if not args.no_preview:
        preview = out / f"{pattern.name}-preview.png"
        save_preview(pattern, preview, width_px=args.preview_width, invert=args.invert)
        print(f"wrote {preview}")

    if args.no_validate:
        return True
    report = validate(
        rasterize(pattern, args.validate_dpi),
        args.validate_dpi,
        width_mm=pattern.width_mm,
        height_mm=pattern.height_mm,
    )
    print(report)
    return report.ok


def _run_one(args: argparse.Namespace) -> int:
    params_cls, _ = PATTERNS[args.command]
    options = {
        f.name: getattr(args, f.name) for f in dataclasses.fields(params_cls) if f.name not in SHEET_FIELDS
    }
    pattern = _generate(args.command, options)
    if pattern is None:
        return 2
    return 0 if _export(pattern, args) else 1


def _run_job(job: Job, args: argparse.Namespace) -> tuple[str, str, Pattern | None]:
    """Generate and export one job; return its stem, status and (renamed) pattern."""
    pattern = _generate(job.name, job.options)
    if pattern is None:
        return job.stem or job.name, "ERROR", None
    if job.stem is not None:
        pattern = dataclasses.replace(pattern, name=job.stem)
    ok = _export(pattern, args)
    return pattern.name, "SKIP" if args.no_validate else "PASS" if ok else "FAIL", pattern


def _run_all(args: argparse.Namespace) -> int:
    jobs = all_jobs(args.only or tuple(PATTERNS), variants=args.variants)
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(_run_job, jobs, [args] * len(jobs)))
    else:
        results = [_run_job(job, args) for job in jobs]

    status = {stem: result for stem, result, _ in results}
    defaults = [p for job, (_, _, p) in zip(jobs, results) if p is not None and job.stem is None]
    if defaults:
        gallery = args.out / "gallery.png"
        save_gallery(defaults, gallery, columns=6, invert=args.invert)
        print(f"wrote {gallery}")
    if args.variants:
        every = [p for _, _, p in results if p is not None]
        if every:
            gallery = args.out / "gallery-variants.png"
            save_gallery(every, gallery, columns=8, invert=args.invert)
            print(f"wrote {gallery}")

    width = max(map(len, status))
    print()
    for name, result in status.items():
        print(f"{name.ljust(width)}  {result}")
    if "ERROR" in status.values():
        return 2
    return 1 if "FAIL" in status.values() else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return _run_all(args) if args.command == "all" else _run_one(args)
