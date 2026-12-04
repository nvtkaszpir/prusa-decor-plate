"""Organic Voronoi pattern: black cell borders forming one network, white rounded cell interiors.

Seeds are a jittered grid over the inner area (sheet minus frame), optionally
evened out by Lloyd relaxation.  Every Voronoi cell clipped to the inner
rectangle is convex; its white hole is the morphological opening

    hole = (cell eroded by line/2 + r) dilated by r,   r = max(corner, min_gap/2) + margin

Why the contest rules hold:

* gap width: every hole is a union of disks of radius r >= min_gap/2, so each
  white opening is at least min_gap wide (the small margin covers the polygonal
  approximation of buffer arcs, whose chords lie inside the true circle);
* feature width: each hole stays line/2 inside its own cell, so points of two
  different holes are >= line apart and holes are >= line/2 from the inner
  rectangle edge (with the solid frame beyond), so material is >= line wide;
* connectivity: holes are disjoint convex sets strictly inside the inner
  rectangle, so the material (sheet minus holes) is a single region including
  the frame; a cell too small to keep a hole simply stays solid.

Styles (``style``) -- all keep holes convex, disjoint and inset by half their border:

* ``classic``: the relaxed jittered-grid diagram above;
* ``graded``: variable-density seeds as in weighted Voronoi stippling (Secord, NPAR 2002,
  https://dl.acm.org/doi/10.1145/508530.508537): Poisson-disk seeds whose spacing grows from
  the centre to the corners, so cells swell outwards;
* ``delaunay``: the dual Delaunay triangulation ("low poly" facets) of the seeds plus seeds
  along the inner rectangle edge, so the triangles tile the whole inner area;
* ``crackle``: craquelure / dried-mud cracks: unrelaxed large plates split by major cracks
  (``CRACKLE_MAJOR * line_mm`` wide), each subdivided by its own Voronoi diagram into
  fragments with ``line_mm`` minor cracks and sharp (minimum-fillet) corners.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import MultiPoint

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

JITTER = 0.9
"""Share of the grid pitch over which each seed is randomly placed (1 = anywhere in its grid cell)."""

HOLE_SLACK_MM = 1.0
"""Extra cell size beyond the border and two fillet radii so typical cells keep a visible hole."""

POISSON_TRIES = 30
"""Candidates tried around an active seed before Bridson's sampler retires it."""

POISSON_SPACING = 0.75
"""Poisson-disk seed spacing per ``cell_mm``: Voronoi cells of such seeds average about ``cell_mm`` across."""

GRADED_SPACING = (0.5, 2.0)
"""``graded`` seed spacing per ``cell_mm`` at the centre and at the corners."""

DELAUNAY_PITCH = 1.6
"""``delaunay`` seed pitch per ``cell_mm``; each seed yields about two triangles."""

CRACKLE_PLATE = 3.0
"""``crackle`` plate (major-crack cell) pitch per ``cell_mm``."""

CRACKLE_MAJOR = 2.0
"""``crackle`` major-crack width per ``line_mm``."""

Style = Literal["classic", "graded", "delaunay", "crackle"]


@dataclass(frozen=True)
class VoronoiParams:
    cell_mm: float = 10.0
    line_mm: float = 2.0
    corner_mm: float = 1.5
    relax: int = 2
    style: Style = "classic"  # classic | graded (centre-to-corner size gradient) | delaunay (triangles) | crackle (craquelure)
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _min_cell_mm(p: VoronoiParams) -> float:
    return p.line_mm + 2 * max(p.corner_mm, p.min_gap_mm / 2) + HOLE_SLACK_MM


def _validate(p: VoronoiParams) -> None:
    if p.cell_mm <= 0:
        raise ValueError(f"cell_mm must be > 0, got {p.cell_mm}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm")
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm}")
    if p.relax < 0:
        raise ValueError(f"relax must be >= 0, got {p.relax}")
    inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    required = _min_cell_mm(p)
    if p.cell_mm < required:
        raise ValueError(
            f"cell_mm {p.cell_mm:g} is too small: a cell needs the {p.line_mm:g} mm border plus two fillet radii"
            f" of {max(p.corner_mm, p.min_gap_mm / 2):g} mm and {HOLE_SLACK_MM:g} mm slack to keep a hole;"
            f" use cell_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _seeds(p: VoronoiParams, rng: np.random.Generator, pitch_mm: float) -> np.ndarray:
    """(N, 2) jittered grid with pitch close to ``pitch_mm`` over the inner rectangle."""
    f = p.frame_mm
    inner_w, inner_h = p.width_mm - 2 * f, p.height_mm - 2 * f
    nx, ny = max(1, round(inner_w / pitch_mm)), max(1, round(inner_h / pitch_mm))
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny))
    grid = np.column_stack([ix.ravel(), iy.ravel()]).astype(float)
    offsets = 0.5 + JITTER * (rng.random(grid.shape) - 0.5)
    return f + (grid + offsets) * np.array([inner_w / nx, inner_h / ny])


def _cells(seeds: np.ndarray, inner: shapely.Polygon) -> np.ndarray:
    """Voronoi cells of ``seeds`` clipped to ``inner``, in seed order."""
    if len(seeds) < 2:
        return np.array([inner])
    diagram = shapely.voronoi_polygons(MultiPoint(seeds), extend_to=inner, ordered=True)
    return shapely.intersection(np.array(diagram.geoms), inner)


def _relaxed(seeds: np.ndarray, inner: shapely.Polygon, relax: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeds after ``relax`` Lloyd steps and their Voronoi cells clipped to ``inner``."""
    cells = _cells(seeds, inner)
    for _ in range(relax):
        seeds = shapely.get_coordinates(shapely.centroid(cells))
        cells = _cells(seeds, inner)
    return seeds, cells


def _poisson_disk(
    rng: np.random.Generator, region: shapely.Polygon, spacing: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Bridson's Poisson-disk seeds in ``region``: seeds ``a, b`` stay >= mean(spacing(a), spacing(b)) apart."""
    x0, y0, x1, y1 = region.bounds
    start = rng.uniform((x0, y0), (x1, y1))
    while not shapely.contains_xy(region, *start):
        start = rng.uniform((x0, y0), (x1, y1))
    capacity = 64
    pts = np.empty((capacity, 2))
    pts[0] = start
    radii = np.empty(capacity)
    radii[0] = spacing(start[None])[0]
    n, active = 1, [0]
    while active:
        k = int(rng.integers(len(active)))
        i = active[k]
        angle = rng.uniform(0, 2 * math.pi, POISSON_TRIES)
        dist = radii[i] * (1 + rng.random(POISSON_TRIES))
        cand = pts[i] + dist[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
        cand = cand[shapely.contains_xy(region, cand[:, 0], cand[:, 1])]
        cand_r = spacing(cand)
        for c, r in zip(cand, cand_r, strict=True):
            if (np.hypot(*(pts[:n] - c).T) >= (radii[:n] + r) / 2).all():
                if n == capacity:
                    capacity *= 2
                    pts, radii = np.resize(pts, (capacity, 2)), np.resize(radii, capacity)
                pts[n], radii[n] = c, r
                active.append(n)
                n += 1
                break
        else:
            active[k] = active[-1]
            active.pop()
    return pts[:n]


def _graded_cells(p: VoronoiParams, rng: np.random.Generator, inner: shapely.Polygon) -> np.ndarray:
    """Voronoi cells of seeds spaced from fine at the centre to coarse at the corners.

    The spacing never drops below the border plus two fillet radii, so even the smallest
    cell (it contains a disk of half the spacing around its seed) keeps a hole.
    """
    x0, y0, x1, y1 = inner.bounds
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    reach = math.hypot(x1 - x0, y1 - y0) / 2
    lo = max(GRADED_SPACING[0] * p.cell_mm, _min_cell_mm(p))
    hi = max(GRADED_SPACING[1] * p.cell_mm, lo)

    def spacing(xy: np.ndarray) -> np.ndarray:
        return lo + (hi - lo) * np.hypot(*(xy - centre).T) / reach

    return _cells(_poisson_disk(rng, inner, spacing), inner)


def _delaunay_cells(p: VoronoiParams, rng: np.random.Generator, inner: shapely.Polygon) -> np.ndarray:
    """Delaunay triangles of relaxed seeds plus evenly spaced seeds on the inner rectangle edge."""
    pitch = DELAUNAY_PITCH * p.cell_mm
    seeds, _ = _relaxed(_seeds(p, rng, pitch), inner, p.relax)
    edge = inner.exterior
    rim = shapely.line_interpolate_point(edge, np.linspace(0, 1, max(4, round(edge.length / pitch)), endpoint=False), normalized=True)
    corners = np.array(edge.coords[:-1])
    points = MultiPoint(np.unique(np.concatenate([seeds, shapely.get_coordinates(rim), corners]), axis=0))
    return np.array(shapely.delaunay_triangles(points).geoms)


def _crackle_cells(p: VoronoiParams, rng: np.random.Generator, inner: shapely.Polygon) -> np.ndarray:
    """Fragments of unrelaxed plates, each plate shrunk so plates stay a major crack apart.

    Fragments get a minor (``line_mm``) border, so the plate gap plus that border is a
    major crack of ``CRACKLE_MAJOR * line_mm``.
    """
    plates = _cells(_seeds(p, rng, CRACKLE_PLATE * p.cell_mm), inner)
    shrink = (CRACKLE_MAJOR - 1) * p.line_mm / 2
    radius = POISSON_SPACING * p.cell_mm
    fragments = []
    for plate in shapely.buffer(plates, -shrink, join_style="mitre"):
        if plate.is_empty:
            continue
        seeds = _poisson_disk(rng, plate, lambda xy: np.full(len(xy), radius))
        fragments.extend(_cells(seeds, plate))
    return np.array(fragments)


def generate(params: VoronoiParams) -> Pattern:
    """Build the Voronoi pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    rng = np.random.default_rng(p.seed)

    corner = p.corner_mm
    match p.style:
        case "classic":
            _, cells = _relaxed(_seeds(p, rng, p.cell_mm), inner, p.relax)
        case "graded":
            cells = _graded_cells(p, rng, inner)
        case "delaunay":
            cells = _delaunay_cells(p, rng, inner)
        case "crackle":
            cells = _crackle_cells(p, rng, inner)
            corner = 0.0

    holes = cells_to_holes(cells, line_mm=p.line_mm, radius_mm=fillet_radius(corner, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "style": p.style,
        "cells": len(holes),
        "cell_mm": p.cell_mm,
        "line_mm": p.line_mm,
        "corner_mm": p.corner_mm,
        "relax": p.relax,
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "voronoi", meta)
