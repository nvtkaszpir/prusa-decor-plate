"""Raster helpers for turning a scalar field / mask into rule-abiding holes.

A field is thresholded into a white (cut) mask on a ``RASTER_MM`` grid, cleaned with disk
openings sized by ``radius_px``, black islands are joined with ``bridge`` capsules, and the
white regions are contoured back into hole outlines by ``regions``.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from contourpy import FillType, contour_generator
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import open_holes
from decor_plate.spec import Polygon

RASTER_MM = 0.1
"""Pixel size of the cleanup raster."""

MARGIN_MM = 0.1
"""Extra raster opening radius covering the contour smoothing and simplification."""

SMOOTH_PX = 1.0
"""Gaussian sigma applied to the cleaned mask before contouring at 0.5."""

SIMPLIFY_MM = 0.02
"""Tolerance for simplifying the contoured hole outlines."""

SEPARATION_MARGIN_MM = 0.01
"""Extra trim distance between holes: buffer arcs are polygons slightly inside the true circle."""


def opening(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """Morphological opening with a disk via Euclidean distance transforms."""
    eroded = ndimage.distance_transform_edt(mask) > radius_px
    return ndimage.distance_transform_edt(~eroded) <= radius_px


def radius_px(width_mm: float) -> float:
    """Raster opening radius keeping parts at least ``width_mm`` wide, plus the smoothing margin."""
    return (width_mm / 2 + MARGIN_MM) / RASTER_MM


def bridge(white: np.ndarray, p: tuple[int, int], q: tuple[int, int], radius_px: float) -> None:
    """Paint a black capsule of ``radius_px`` around the segment from pixel ``p`` to pixel ``q`` into ``white``."""
    (py, px), (qy, qx) = p, q
    reach = math.ceil(radius_px)
    y0, x0 = max(0, min(py, qy) - reach), max(0, min(px, qx) - reach)
    y1, x1 = min(white.shape[0], max(py, qy) + reach + 1), min(white.shape[1], max(px, qx) + reach + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dy, dx = qy - py, qx - px
    t = np.clip(((yy - py) * dy + (xx - px) * dx) / (dy * dy + dx * dx), 0.0, 1.0)
    inside = (yy - py - t * dy) ** 2 + (xx - px - t * dx) ** 2 <= radius_px**2
    white[y0 : y0 + inside.shape[0], x0 : x0 + inside.shape[1]] &= ~inside


def regions(white: np.ndarray, x: np.ndarray, y: np.ndarray) -> list[ShapelyPolygon]:
    """Exteriors of the white regions of ``white`` sampled at pixel centres ``x``, ``y`` (mm)."""
    z = ndimage.gaussian_filter(white.astype(np.float32), SMOOTH_PX)
    generator = contour_generator(x, y, z, fill_type=FillType.OuterOffset)
    rings, offsets = generator.filled(0.5, 2.0)
    shells = [ShapelyPolygon(points[: offset[1]]) for points, offset in zip(rings, offsets, strict=True)]
    return [shell.simplify(SIMPLIFY_MM) for shell in shells]


def join_black(white: np.ndarray, radius_px: float) -> None:
    """Join all black components of ``white`` with the bridges of a minimum spanning tree (in place).

    Every white pixel belongs to the component of its nearest black pixel.  Where the zones of two
    components meet, the pixel pair closest to both marks the shortest bridge between them, across
    the white neck that separates them; Kruskal's algorithm keeps the shortest bridges joining all.
    """
    labels, count = ndimage.label(~white)
    if count == 1:
        return
    distance, (near_y, near_x) = ndimage.distance_transform_edt(white, return_indices=True)
    owner = labels[near_y, near_x]
    h, w = owner.shape
    pairs = []
    for dy, dx in ((0, 1), (1, 0)):
        rows, cols = np.nonzero(owner[: h - dy, : w - dx] != owner[dy:, dx:])
        pairs.append((rows, cols, rows + dy, cols + dx))
    ya, xa, yb, xb = (np.concatenate(axis) for axis in zip(*pairs, strict=True))
    cost = distance[ya, xa] + distance[yb, xb]
    la, lb = owner[ya, xa], owner[yb, xb]
    by_cost = np.argsort(cost, kind="stable")
    key = np.minimum(la, lb) * (count + 1) + np.maximum(la, lb)
    _, first = np.unique(key[by_cost], return_index=True)
    edges = by_cost[np.sort(first)]  # the cheapest pixel pair of each pair of components, by cost

    parent = list(range(count + 1))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for e in edges.tolist():
        a, b = root(int(la[e])), root(int(lb[e]))
        if a != b:
            parent[a] = b
            p = (int(near_y[ya[e], xa[e]]), int(near_x[ya[e], xa[e]]))
            q = (int(near_y[yb[e], xb[e]]), int(near_x[yb[e], xb[e]]))
            bridge(white, p, q, radius_px)


def separate_holes(holes: list[Polygon], radius_mm: float, min_feature_mm: float) -> list[Polygon]:
    """Trim holes, larger first, so that every pair ends up >= ``min_feature_mm`` apart.

    A hole near larger kept holes loses everything within min_feature of them and is opened again.
    The kept holes are clipped to the neighbourhood of the trimmed one first: a percolating blob can
    be one sheet-wide hole, far too large to buffer for every small hole beside it.
    """
    shapes = [ShapelyPolygon(h) for h in holes]
    tree = shapely.STRtree(shapes)
    reach = min_feature_mm + SEPARATION_MARGIN_MM
    kept: dict[int, list[tuple[Polygon, ShapelyPolygon]]] = {}
    for i in sorted(range(len(shapes)), key=lambda i: (-shapes[i].area, i)):
        x0, y0, x1, y1 = shapes[i].bounds
        candidates = tree.query(shapes[i], predicate="dwithin", distance=min_feature_mm).tolist()
        local = [shapely.clip_by_rect(shape, x0 - reach, y0 - reach, x1 + reach, y1 + reach)
                 for j in candidates if j in kept for _, shape in kept[j]]
        near = [shape for shape in local if shape.distance(shapes[i]) < min_feature_mm]
        if not near:
            kept[i] = [(holes[i], shapes[i])]
            continue
        trimmed = shapes[i].difference(shapely.union_all(near).buffer(reach))
        pieces = open_holes([trimmed], inset_mm=0.0, radius_mm=radius_mm, min_feature_mm=min_feature_mm)
        kept[i] = [(piece, ShapelyPolygon(piece)) for piece in pieces]
    return [hole for i in sorted(kept) for hole, _ in kept[i]]
