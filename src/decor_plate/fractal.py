"""Depth-limited fractals: Sierpinski carpet, Sierpinski triangle and Vicsek cross as white holes.

The infinite fractals shrink below the printable minimum, so each is cut off at a finite ``depth``.
Motifs are laid on a grid fitted to the inner area: ``repeat`` motifs per row, square motifs
(carpet, Vicsek) stretched to the rect per axis, triangle rows (up/down triangles alternating, each
row the mirror of the one above, i.e. a triangular lattice) stretched to fit the height; the
triangles at the row ends are clipped in half. Every level removes cells from the cells kept by the
previous one:

* carpet: the centre ninth of every kept square;
* Vicsek: the four corner ninths of every kept square (the kept cross recurses);
* triangle: the middle triangle (joining the edge midpoints) of every kept triangle.

Removed cells become holes with ``cells_to_holes``: each is inset by half ``line_mm`` and opened
with the fillet radius. Removed cells touching at single points (Sierpinski triangle vertices,
Vicsek corners of neighbouring motifs) thus keep a full ``line_mm`` bridge, and the black stays one
region because the holes are disjoint and away from the frame. ``depth = 0`` picks the deepest
level whose smallest removed cell still holds a hole after the inset and opening.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

Kind = Literal["carpet", "triangle", "vicsek"]
Point = tuple[float, float]
Square = tuple[float, float, float, float]
"""``(x, y, width, height)`` of a (stretched) square cell."""
Triangle = tuple[Point, Point, Point]

HOLE_MARGIN_MM = 0.1
"""Extra cell in-diameter beyond border and fillet so the smallest removed cells keep a visible hole."""

REMOVED_NINTHS: dict[str, frozenset[tuple[int, int]]] = {
    "carpet": frozenset({(1, 1)}),
    "vicsek": frozenset({(0, 0), (0, 2), (2, 0), (2, 2)}),
}
"""``(column, row)`` of the ninths each level removes from a kept square."""


@dataclass(frozen=True)
class FractalParams:
    kind: Kind = "carpet"  # Sierpinski carpet, Sierpinski triangle (tiled in alternating up/down rows), Vicsek cross fractal
    depth: int = 0  # recursion levels; 0 = deepest level whose smallest hole and smallest bar both stay printable
    repeat: int = 1  # motifs per row; the motif grid is fitted to cover the inner area
    line_mm: float = 1.8  # black border kept around every removed cell
    corner_mm: float = 0.6  # fillet radius of the hole corners
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _motif_size(p: FractalParams) -> tuple[float, float, int]:
    """``(motif width, motif/row height, rows)`` of the motif grid fitted to the inner area."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    w, h = x1 - x0, y1 - y0
    motif_w = w / p.repeat
    natural_h = motif_w * math.sqrt(3) / 2 if p.kind == "triangle" else motif_w
    rows = max(1, round(h / natural_h))
    return motif_w, h / rows, rows


def _smallest_inradius(kind: str, motif_w: float, motif_h: float, depth: int) -> float:
    """Inradius of the smallest cell removed at ``depth`` (for a stretched square: half its short side)."""
    if kind == "triangle":
        base, height = motif_w / 2**depth, motif_h / 2**depth
        return base * height / (base + 2 * math.hypot(height, base / 2))
    return min(motif_w, motif_h) / 3**depth / 2


def _max_depth(p: FractalParams, motif_w: float, motif_h: float) -> int:
    """Deepest level whose smallest removed cell survives the ``line_mm / 2`` inset and the opening."""
    required = p.line_mm / 2 + fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM / 2
    depth = 0
    while _smallest_inradius(p.kind, motif_w, motif_h, depth + 1) >= required:
        depth += 1
    return depth


def _validate(p: FractalParams) -> int:
    """Check the params and return the effective depth."""
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    if p.repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {p.repeat}")
    if p.depth < 0:
        raise ValueError(f"depth must be >= 0 (0 = deepest printable), got {p.depth}")
    motif_w, motif_h, _ = _motif_size(p)
    max_depth = _max_depth(p, motif_w, motif_h)
    if max_depth == 0:
        raise ValueError(
            f"repeat {p.repeat} makes the {p.kind} motifs ({motif_w:.4g} x {motif_h:.4g} mm) too small for one level"
            f" with line {p.line_mm:g} mm, corner {p.corner_mm:g} mm and min_gap {p.min_gap_mm:g} mm; use a smaller repeat"
        )
    if p.depth > max_depth:
        raise ValueError(
            f"depth {p.depth} is too deep: the smallest {p.kind} holes would close up below min_gap"
            f" {p.min_gap_mm:g} mm; use depth <= {max_depth}"
        )
    return p.depth or max_depth


def _square_cells(motif: Square, removed: frozenset[tuple[int, int]], depth: int) -> list[ShapelyPolygon]:
    """Cells removed from one square motif over ``depth`` levels, shallowest first."""
    cells: list[ShapelyPolygon] = []
    kept = [motif]
    for _ in range(depth):
        next_kept: list[Square] = []
        for x, y, w, h in kept:
            w, h = w / 3, h / 3
            for i in range(3):
                for j in range(3):
                    sub = (x + i * w, y + j * h, w, h)
                    if (i, j) in removed:
                        cells.append(box(sub[0], sub[1], sub[0] + w, sub[1] + h))
                    else:
                        next_kept.append(sub)
        kept = next_kept
    return cells


def _midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _triangle_cells(motif: Triangle, depth: int) -> list[Triangle]:
    """Middle triangles removed from one triangle motif over ``depth`` levels, shallowest first."""
    cells: list[Triangle] = []
    kept = [motif]
    for _ in range(depth):
        next_kept: list[Triangle] = []
        for a, b, c in kept:
            ab, bc, ca = _midpoint(a, b), _midpoint(b, c), _midpoint(c, a)
            cells.append((ab, bc, ca))
            next_kept.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c)))
        kept = next_kept
    return cells


def _square_motifs(p: FractalParams, motif_w: float, motif_h: float, rows: int) -> list[Square]:
    x0, y0, _, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return [(x0 + i * motif_w, y0 + j * motif_h, motif_w, motif_h) for j in range(rows) for i in range(p.repeat)]


def _triangle_motifs(p: FractalParams, motif_w: float, row_h: float, rows: int) -> list[Triangle]:
    """Triangular lattice rows: ``2 * repeat - 1`` whole triangles plus a half-outside one at each end."""
    x0, y0, _, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    half = motif_w / 2
    motifs: list[Triangle] = []
    for r in range(rows):
        top, bottom = y0 + r * row_h, y0 + (r + 1) * row_h
        for j in range(-1, 2 * p.repeat):
            left = x0 + j * half
            if (j + r) % 2:  # pointing down: base on top
                motifs.append(((left, top), (left + motif_w, top), (left + half, bottom)))
            else:
                motifs.append(((left + half, top), (left + motif_w, bottom), (left, bottom)))
    return motifs


def _cells(p: FractalParams, depth: int) -> list[ShapelyPolygon]:
    motif_w, motif_h, rows = _motif_size(p)
    if p.kind == "triangle":
        inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
        clipped = (
            ShapelyPolygon(cell).intersection(inner)
            for motif in _triangle_motifs(p, motif_w, motif_h, rows)
            for cell in _triangle_cells(motif, depth)
        )
        return [cell for cell in clipped if not cell.is_empty]
    removed = REMOVED_NINTHS[p.kind]
    return [cell for motif in _square_motifs(p, motif_w, motif_h, rows) for cell in _square_cells(motif, removed, depth)]


def generate(params: FractalParams) -> Pattern:
    """Build the fractal pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    depth = _validate(p)
    holes = cells_to_holes(
        _cells(p, depth),
        line_mm=p.line_mm,
        radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    meta: dict[str, object] = {
        "kind": p.kind,
        "depth": depth,
        "repeat": p.repeat,
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "fractal", meta)
