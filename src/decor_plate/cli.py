"""Command-line entry point: generate, export and validate decor sheet patterns.

One subcommand per registered pattern (options derived from its params dataclass) plus ``all``.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args, get_origin, get_type_hints

from decor_plate import cache
from decor_plate.patterns import DESCRIPTIONS, PATTERNS
from decor_plate.render import rasterize, save_gallery, save_png, save_preview, save_svg
from decor_plate.spec import FRAME_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import Report, validate, validate_vector

SHEET_FIELDS = frozenset({"width_mm", "height_mm", "frame_mm", "min_feature_mm", "min_gap_mm"})
"""Params fields never exposed as pattern options: the size comes from ``--sheet``, the rest are contest rules."""

CONTEST_SHEET = (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
"""Default ``--sheet``: the contest sheet (width, height) in mm."""

MIN_VALIDATE_DPI = 300.0
"""Lowest ``--validate-dpi`` accepted; coarser rasters let clearly sub-minimum features through."""

INVERT_NOTE = "note: --invert, material is WHITE in the files"


def _validate_dpi(value: str) -> float:
    dpi = float(value)
    if dpi < MIN_VALIDATE_DPI:
        raise argparse.ArgumentTypeError(f"must be at least {MIN_VALIDATE_DPI:g}, got {value}")
    return dpi


def _sheet(value: str) -> tuple[float, float]:
    """Parse ``--sheet WIDTHxHEIGHT`` (mm), e.g. ``300x300``; each side must leave room inside the frame."""
    w, sep, h = value.lower().partition("x")
    try:
        size = (float(w), float(h)) if sep else None
    except ValueError:
        size = None
    if size is None or not all(math.isfinite(s) and s > 2 * FRAME_MM for s in size):
        raise argparse.ArgumentTypeError(
            f"expected WIDTHxHEIGHT in mm, each above {2 * FRAME_MM:g} (twice the frame), got {value!r}"
        )
    return size


def _sheet_options(args: argparse.Namespace) -> dict[str, float]:
    """Generator options for ``--sheet``; empty for the contest sheet, the params default."""
    if args.sheet == CONTEST_SHEET:
        return {}
    width_mm, height_mm = args.sheet
    return {"width_mm": width_mm, "height_mm": height_mm}


_HELP = {float: "number", int: "integer", bool: "flag", str: "text"}


def _common_options() -> argparse.ArgumentParser:
    o = argparse.ArgumentParser(add_help=False)
    g = o.add_argument_group("output options")
    g.add_argument("--out", type=Path, default=Path("out"), metavar="DIR", help="output directory")
    g.add_argument(
        "--sheet",
        type=_sheet,
        default=CONTEST_SHEET,
        metavar="WxH",
        help=f"sheet size in mm, e.g. 300x300 (default: the {SHEET_WIDTH_MM:g}x{SHEET_HEIGHT_MM:g} contest sheet);"
        f" the {FRAME_MM:g} mm frame and minimum widths stay fixed",
    )
    g.add_argument(
        "--dpi", type=float, default=635.0, help="production PNG resolution (635 = 25 px/mm, exact sheet size)"
    )
    g.add_argument(
        "--validate-dpi",
        type=_validate_dpi,
        default=MIN_VALIDATE_DPI,
        help=f"validation raster resolution (at least {MIN_VALIDATE_DPI:g})",
    )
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
    g.add_argument(
        "--incremental",
        action="store_true",
        help=f"skip jobs whose sources, options and output settings are unchanged since the last run (checksums in"
        f" DIR/{cache.CACHE_FILE}); remove outputs of jobs that no longer exist; galleries are only written when"
        " nothing was skipped",
    )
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

    A value shared by two Literal fields is stemmed ``<name>-<field>-<value>`` instead. Each bool field
    adds one job with the flag flipped, stemmed ``<name>-<field>`` (or ``<name>-no-<field>``).
    """
    hints = get_type_hints(params_cls)
    fields = [f for f in dataclasses.fields(params_cls) if f.name not in SHEET_FIELDS]
    literals = [(f, get_args(hints[f.name])) for f in fields if get_origin(hints[f.name]) is Literal]
    shared = Counter(v for _, values in literals for v in values)
    jobs = [
        Job(f"{name}-{f.name}-{v}" if shared[v] > 1 else f"{name}-{v}", name, {f.name: v})
        for f, values in literals
        for v in values
        if v != f.default
    ]
    jobs += [
        Job(f"{name}-no-{f.name}" if f.default else f"{name}-{f.name}", name, {f.name: not f.default})
        for f in fields
        if hints[f.name] is bool
    ]
    return jobs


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


def _check(pattern: Pattern, dpi: float, sheet: tuple[float, float] = CONTEST_SHEET) -> Report:
    """Raster checks against the ``sheet`` (width, height) mm at ``dpi`` plus the exact vector checks, combined."""
    width_mm, height_mm = sheet
    raster = validate(rasterize(pattern, dpi), dpi, width_mm=width_mm, height_mm=height_mm)
    vector = validate_vector(pattern)
    return Report(checks=raster.checks + vector.checks, warnings=raster.warnings + vector.warnings)


def _export(pattern: Pattern, args: argparse.Namespace) -> bool:
    """Validate unless disabled, then write the outputs only if the pattern passed; return whether it did."""
    print(f"pattern: {pattern.name} " + " ".join(f"{k}={v}" for k, v in pattern.meta.items()))
    files = _outputs(pattern.name, args)
    ok = True
    if not args.no_validate:
        report = _check(pattern, args.validate_dpi, args.sheet)
        print(report)
        ok = report.ok
    if args.invert:
        print(INVERT_NOTE)
    if args.sheet != CONTEST_SHEET:
        print(f"note: --sheet {args.sheet[0]:g}x{args.sheet[1]:g} mm, not the contest sheet")
    if not ok:
        for path in files:
            if path.is_file():
                path.unlink()
                print(f"removed stale {path}")
        print("not written (FAIL): " + ", ".join(str(p) for p in files))
        return False

    args.out.mkdir(parents=True, exist_ok=True)
    png = files[0]
    save_png(rasterize(pattern, args.dpi), png, args.dpi, invert=args.invert, title=pattern.name)
    print(f"wrote {png}")
    if not args.no_svg:
        svg = args.out / f"{pattern.name}.svg"
        save_svg(pattern, svg, invert=args.invert)
        print(f"wrote {svg}")
    if not args.no_preview:
        preview = args.out / f"{pattern.name}-preview.png"
        save_preview(pattern, preview, width_px=args.preview_width, invert=args.invert)
        print(f"wrote {preview}")
    return True


def _run_one(args: argparse.Namespace) -> int:
    params_cls, _ = PATTERNS[args.command]
    options = {
        f.name: getattr(args, f.name) for f in dataclasses.fields(params_cls) if f.name not in SHEET_FIELDS
    }
    pattern = _generate(args.command, options | _sheet_options(args))
    if pattern is None:
        return 2
    return 0 if _export(pattern, args) else 1


def _run_job(job: Job, args: argparse.Namespace) -> tuple[str, str, Pattern | None]:
    """Generate and export one job; return its stem, status and (renamed) pattern."""
    pattern = _generate(job.name, job.options | _sheet_options(args))
    if pattern is None:
        return job.stem or job.name, "ERROR", None
    pattern = dataclasses.replace(pattern, name=job.stem or job.name)
    ok = _export(pattern, args)
    return pattern.name, "SKIP" if args.no_validate else "PASS" if ok else "FAIL", pattern


LOWEST_PRIORITY = 19
"""Unix nice value ``all`` runs at, so a batch render (and its workers) never hogs the CPU."""


def _lower_priority() -> None:
    """Drop this process (and the workers it forks) to the lowest CPU priority, where supported."""
    if hasattr(os, "nice"):
        os.nice(LOWEST_PRIORITY - os.nice(0))


def _outputs(stem: str, args: argparse.Namespace) -> list[Path]:
    """Files ``_export`` writes for ``stem`` with these output settings."""
    out: Path = args.out
    files = [out / f"{stem}.png"]
    if not args.no_svg:
        files.append(out / f"{stem}.svg")
    if not args.no_preview:
        files.append(out / f"{stem}-preview.png")
    return files


def _job_key(job: Job, args: argparse.Namespace) -> str:
    settings = {k: getattr(args, k) for k in cache.OUTPUT_SETTINGS}
    return cache.job_key(PATTERNS[job.name][1].__module__, job.options | _sheet_options(args), settings)


def _prune(args: argparse.Namespace, manifest: dict[str, str], stems: set[str]) -> None:
    """Forget, and delete the outputs of, cached stems that are no longer jobs of a full run."""
    for stem in sorted(manifest.keys() - stems):
        for path in (args.out / f"{stem}{suffix}" for suffix in (".png", ".svg", "-preview.png")):
            if path.is_file():
                path.unlink()
                print(f"removed {path}")
        del manifest[stem]


def _run_all(args: argparse.Namespace) -> int:
    _lower_priority()
    jobs = all_jobs(args.only or tuple(PATTERNS), variants=args.variants)
    manifest = cache.load(args.out) if args.incremental else {}
    keys = {job.stem or job.name: _job_key(job, args) for job in jobs} if args.incremental else {}
    cached = {
        stem
        for stem, key in keys.items()
        if manifest.get(stem) == key and all(p.is_file() for p in _outputs(stem, args))
    }
    todo = [job for job in jobs if (job.stem or job.name) not in cached]

    results: list[tuple[str, str, Pattern | None]] = []
    pool = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 and len(todo) > 1 else None
    run = pool.map if pool else map
    try:
        # Results arrive in job order; the manifest is saved after each one so an interrupted run keeps its progress.
        for stem, result, pattern in run(_run_job, todo, [args] * len(todo)):
            results.append((stem, result, pattern))
            if args.incremental:
                if result in ("PASS", "SKIP"):
                    manifest[stem] = keys[stem]
                else:
                    manifest.pop(stem, None)
                cache.save(args.out, manifest)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)

    by_stem = {stem: result for stem, result, _ in results}
    status = {s: "CACHED" if s in cached else by_stem[s] for s in (job.stem or job.name for job in jobs)}
    if args.incremental:
        if args.only is None and args.variants:
            _prune(args, manifest, set(status))
        cache.save(args.out, manifest)

    if cached:
        print(f"skipped {len(cached)} unchanged job(s); galleries not written")
    else:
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
