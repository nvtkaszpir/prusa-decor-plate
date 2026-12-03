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
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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


@dataclass(frozen=True)
class VoronoiParams:
    cell_mm: float = 10.0
    line_mm: float = 2.0
    corner_mm: float = 1.5
    relax: int = 2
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


def _seeds(p: VoronoiParams, rng: np.random.Generator) -> np.ndarray:
    """(N, 2) jittered grid with pitch close to ``cell_mm`` over the inner rectangle."""
    f = p.frame_mm
    inner_w, inner_h = p.width_mm - 2 * f, p.height_mm - 2 * f
    nx, ny = max(1, round(inner_w / p.cell_mm)), max(1, round(inner_h / p.cell_mm))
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


def generate(params: VoronoiParams) -> Pattern:
    """Build the Voronoi pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)

    seeds = _seeds(p, np.random.default_rng(p.seed))
    cells = _cells(seeds, inner)
    for _ in range(p.relax):
        seeds = shapely.get_coordinates(shapely.centroid(cells))
        cells = _cells(seeds, inner)

    holes = cells_to_holes(cells, line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "cells": len(holes),
        "cell_mm": p.cell_mm,
        "line_mm": p.line_mm,
        "corner_mm": p.corner_mm,
        "relax": p.relax,
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "voronoi", meta)
