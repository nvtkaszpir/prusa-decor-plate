"""Shared shapely helpers for "hole field" patterns: a solid sheet with disjoint white cut-outs.

A hole-field pattern is the 5 mm frame plus one solid inner rectangle (material), minus
``holes``. It satisfies the contest rules by construction when every hole is:

* simply connected (no interior rings) -> no material island can sit inside a hole;
* a morphological opening with a disk of radius >= ``min_gap / 2`` -> every gap is wide enough;
* separated from every other hole by >= ``min_feature`` -> every material bridge is wide enough
  (tiling/stroke widths separate different source regions; ``open_holes`` separates the pieces
  one region splits into when its opening pinches it apart).

Disjoint, simply connected holes inside a solid rectangle always leave the material as one
connected region together with the frame.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import shapely
from shapely import box
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.spec import Pattern, Polygon

FILLET_MARGIN_MM = 0.02
"""Extra fillet radius: buffer arcs are polygonal approximations that sit slightly inside the true disk."""

QUAD_SEGS = 8
"""Segments per quarter circle for rounded hole corners."""

NOTCH_AREA_MM2 = 0.1
"""Area a closing may add to a hole before the hole counts as wrapping a too-thin black notch."""

CLOSING_QUAD_SEGS = 16
"""Segments per quarter circle for the notch-detecting closing."""

MATERIAL_CORNER_MM = 0.25
"""Radius that rounds sharp convex material corners (hole concave corners); far below any min feature."""


def rect(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def frame_rects(width_mm: float, height_mm: float, frame_mm: float) -> list[Polygon]:
    """The solid perimeter frame as four non-overlapping rectangles."""
    w, h, f = width_mm, height_mm, frame_mm
    return [rect(0, 0, w, f), rect(0, h - f, w, h), rect(0, f, f, h - f), rect(w - f, f, w, h - f)]


def inner_bounds(width_mm: float, height_mm: float, frame_mm: float) -> tuple[float, float, float, float]:
    """``(x0, y0, x1, y1)`` of the area inside the frame; raises ``ValueError`` if it is empty."""
    x0, y0, x1, y1 = frame_mm, frame_mm, width_mm - frame_mm, height_mm - frame_mm
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"frame {frame_mm:g} mm leaves no inner area on a {width_mm:g} x {height_mm:g} mm sheet")
    return x0, y0, x1, y1


def inner_box(width_mm: float, height_mm: float, frame_mm: float) -> ShapelyPolygon:
    return box(*inner_bounds(width_mm, height_mm, frame_mm))


def fillet_radius(corner_mm: float, min_gap_mm: float) -> float:
    """Opening radius for hole corners: at least half the minimum gap so every hole is wide enough."""
    return max(corner_mm, min_gap_mm / 2) + FILLET_MARGIN_MM


def _parts(geom: BaseGeometry) -> list[ShapelyPolygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, ShapelyPolygon):
        return [geom]
    return [g for g in getattr(geom, "geoms", ()) if isinstance(g, ShapelyPolygon) and not g.is_empty]


def coords(poly: ShapelyPolygon) -> Polygon:
    """Exterior ring as rounded ``(x, y)`` tuples without the repeated closing point."""
    return tuple((round(x, 4), round(y, 4)) for x, y in poly.exterior.coords[:-1])


def _order_key(poly: ShapelyPolygon) -> tuple[float, float, float]:
    c = poly.centroid
    return (-poly.area, c.x, c.y)


def _separate(pieces: list[ShapelyPolygon], *, radius_mm: float, min_feature_mm: float) -> list[ShapelyPolygon]:
    """Trim pieces of one opened region until every pair is >= ``min_feature_mm`` apart.

    The smaller piece of a close pair loses everything within ``min_feature_mm`` of the larger one
    and is re-opened with ``radius_mm`` so it stays wide enough.
    """
    pieces = sorted(pieces, key=_order_key)
    while True:
        close = next(
            ((i, j) for i in range(len(pieces)) for j in range(i + 1, len(pieces))
             if pieces[i].distance(pieces[j]) < min_feature_mm),
            None,
        )
        if close is None:
            return pieces
        i, j = close  # sorted by area desc, so pieces[i] is the larger one
        larger, smaller = pieces[i], pieces[j]
        trimmed = smaller.difference(larger.buffer(min_feature_mm + FILLET_MARGIN_MM, quad_segs=QUAD_SEGS))
        reopened = trimmed.buffer(-radius_mm).buffer(radius_mm, quad_segs=QUAD_SEGS)
        pieces = sorted(pieces[:j] + pieces[j + 1 :] + _parts(reopened), key=_order_key)


def open_holes(
    shapes: Iterable[BaseGeometry], *, inset_mm: float, radius_mm: float, min_feature_mm: float
) -> list[Polygon]:
    """Turn candidate white regions into rule-abiding holes.

    Each shape is shrunk by ``inset_mm`` and then opened with a disk of ``radius_mm`` (erode, dilate),
    which rounds its corners and drops parts narrower than ``2 * radius_mm``. It is then closed with a
    disk of ``MATERIAL_CORNER_MM`` (dilate, erode), which rounds the hole's concave corners, i.e. the
    sharp convex corners of the surrounding material, so rasterized material tips never hang on by a
    diagonal-only pixel. When the opening splits a shape into several pieces, they are trimmed to stay
    >= ``min_feature_mm`` apart. Interior rings are dropped (filled as cut) so no material island can
    remain inside a hole.
    """
    holes: list[Polygon] = []
    for shape in shapes:
        opened = shape.buffer(-(inset_mm + radius_mm), join_style="mitre").buffer(radius_mm, quad_segs=QUAD_SEGS)
        pieces = _parts(opened)
        if len(pieces) > 1:
            pieces = _separate(pieces, radius_mm=radius_mm, min_feature_mm=min_feature_mm)
        for piece in pieces:
            closed = piece.buffer(MATERIAL_CORNER_MM, quad_segs=QUAD_SEGS).buffer(-MATERIAL_CORNER_MM, quad_segs=QUAD_SEGS)
            holes.extend(coords(p) for p in _parts(closed))
    return holes


def cells_to_holes(
    cells: Iterable[BaseGeometry], *, line_mm: float, radius_mm: float, min_feature_mm: float
) -> list[Polygon]:
    """Holes from a tiling: each cell is inset by half the border line, so neighbours stay ``line_mm`` apart."""
    return open_holes(cells, inset_mm=line_mm / 2, radius_mm=radius_mm, min_feature_mm=min_feature_mm)


def strokes_to_holes(
    strokes: BaseGeometry, inner: ShapelyPolygon, *, radius_mm: float, min_feature_mm: float
) -> list[Polygon]:
    """Holes from a stroke network: the white regions are the parts of ``inner`` not covered by ``strokes``.

    ``strokes`` must already be buffered to their final width (>= min feature); the frame is material,
    so white regions may touch the inner rectangle's edge.
    """
    return open_holes(
        _parts(inner.difference(strokes)), inset_mm=0.0, radius_mm=radius_mm, min_feature_mm=min_feature_mm
    )


def separated(holes: Sequence[ShapelyPolygon], min_feature_mm: float, *, tolerance_mm: float = 0.0) -> list[int]:
    """Indices of holes kept greedily, larger first, so kept pairs are >= ``min_feature_mm - tolerance_mm`` apart.

    ``open_holes`` only separates pieces of one source shape; this resolves conflicts between holes
    built from different sources (dashes, bands, arcs) by dropping the smaller hole of a close pair.
    """
    if not holes:
        return []
    geoms = np.array(holes, dtype=object)
    areas = shapely.area(geoms)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=min_feature_mm - tolerance_mm)
    neighbours: list[list[int]] = [[] for _ in holes]
    for a, b in zip(left.tolist(), right.tolist(), strict=True):
        if a != b:
            neighbours[a].append(b)
    kept = [False] * len(holes)
    for i in sorted(range(len(holes)), key=lambda i: (-areas[i], i)):
        kept[i] = not any(kept[j] for j in neighbours[i])
    return [i for i in range(len(holes)) if kept[i]]


def notch_free(holes: Sequence[ShapelyPolygon], min_feature_mm: float) -> list[int]:
    """Indices of holes that do not wrap a black notch thinner than ``min_feature_mm`` (e.g. a hairpin dash).

    A closing by ``min_feature_mm / 2`` fills such notches; holes whose area grows by more than
    ``NOTCH_AREA_MM2`` are rejected.
    """
    if not holes:
        return []
    geoms = np.array(holes, dtype=object)
    r = min_feature_mm / 2
    closed = shapely.buffer(shapely.buffer(geoms, r, quad_segs=CLOSING_QUAD_SEGS), -r, quad_segs=CLOSING_QUAD_SEGS)
    return np.flatnonzero(shapely.area(closed) - shapely.area(geoms) <= NOTCH_AREA_MM2).tolist()


def hole_pattern(
    width_mm: float,
    height_mm: float,
    frame_mm: float,
    holes: Iterable[Polygon],
    name: str,
    meta: dict[str, object],
) -> Pattern:
    """Frame + solid inner rectangle as material, minus ``holes`` (all inside the inner rectangle)."""
    x0, y0, x1, y1 = inner_bounds(width_mm, height_mm, frame_mm)
    polygons = (*frame_rects(width_mm, height_mm, frame_mm), rect(x0, y0, x1, y1))
    return Pattern(
        width_mm=width_mm,
        height_mm=height_mm,
        polygons=tuple(polygons),
        name=name,
        meta=meta,
        holes=tuple(holes),
    )
