"""Plotter hatching: a tone field drawn as black hatch lines whose density follows the tone.

Pen-plotter artists cannot vary ink, so they shade with line density: more, closer or crossing
lines where the image is dark, sparse lines where it is light (Generative Art Index, "plotter
hatching", https://generative-art-index.vercel.app/algorithm/plotter-hatching/ and the algorithm
index https://generative-art-index.vercel.app/algorithm; see also the classical engraving and
cross-hatching vocabulary in https://en.wikipedia.org/wiki/Hatching and the stroke textures of
Winkenbach and Salesin, "Computer-generated pen-and-ink illustration", SIGGRAPH 1994).  Here the
hatch lines are the material (black) and the paper between them is cut out.  Everything below is
implemented from these descriptions; no code was copied.

Two tone fields are used, both tiling the whole sheet (rule 4.4: no single centred motif):

* tiled shaded spheres: a hexagonal lattice of balls lit from the upper left with Lambert's
  cosine law; the darkness ``1 - max(0, n . L)`` of a ball is convex along every straight line
  (``n . L`` is a linear term plus a concave ``sqrt(1 - r^2)`` term), so the part of a hatch chord
  that is darker than any threshold is the chord minus one interval: every drawn hatch piece
  reaches the ball's outline, which holds it;
* noise terrain: periodic smoothed white noise (one or two octaves) as a height map, shaded like
  a hillshade (darker on the slopes facing away from an upper-left light); the darkness is
  equalised to a uniform distribution so every seed uses the full tone range.

Styles:

* ``spheres``: each ball has its own hatch angle; lines at ``pitch_mm`` are thinned by rank
  (every fourth line from darkness 0.15, every second from 0.4, all from 0.65), so the highlight
  stays white and the shadow side is densely hatched; the outline ring holds the lines, and the
  background is hatched with sparse horizontal lines running from frame to frame through the rings;
* ``cross_hatch``: one to three crossing layers over the terrain: +45 degree lines everywhere
  (frame to frame), -45 degree lines from the darker third and horizontal lines through the
  crossings in the darkest third, so every added line crosses the first layer;
* ``contour_hatch``: the terrain's level lines as index contours: the half-interval levels are
  drawn in the darker half only, and where the ground is so steep that the lines of a rank would
  come closer than ``pitch_mm`` only every second (fourth, ...) level is drawn, so the lines
  follow the form, their density follows the shading and they never crowd; closed loops are
  bridged to their neighbours (or dropped when tiny);
* ``stipple_hatch``: the negative, a stroke texture: a lattice of cells, each holding a cluster
  of 0 to 4 short parallel white strokes laid along the terrain's contour direction, with more
  and longer strokes where the tone is light; a cluster is clipped to its cell shrunk by half a
  line, so clusters stay a line apart;
* ``engraving``: continuous banknote-style lines running across the sheet, displaced by the
  terrain so they bend over its relief, their width swelling with the tone from the line width up
  to the local spacing minus the minimum gap.

Why the contest rules hold.  The line styles are drawn on a 0.1 mm raster with every line and gap
0.3 mm wider than the minimum, then the white is opened with a disk of min_gap / 2 and the black
with a disk of min_feature / 2 (both plus a margin for the contour smoothing).  Black islands left
(a contour loop, a hatch dash cut off by a tone boundary) are deleted when they are small and
otherwise joined to the black around them by a capsule bridge.  The white regions are vectorised
(exteriors only), clipped to the inner rectangle and opened with a disk of radius >= min_gap / 2;
a hole closer than min_feature to a larger one (across a black junction) is trimmed back and
re-opened.  The stipple strokes are capsules ``pitch_mm - line_mm >= min_gap`` wide, a line apart
within a cluster, opened the same way and kept greedily >= min_feature apart.  So the holes are
disjoint, simply connected, at least min_gap wide, at least min_feature apart and inside the inner
rectangle, and the material is one region with the frame.  The inner material fraction is checked
against the coverage range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import MARGIN_MM, RASTER_MM, SEPARATION_MARGIN_MM, bridge, opening, radius_px, regions
from decor_plate.geometry import (
    QUAD_SEGS,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    open_holes,
    separated,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)
from decor_plate.validate import COVERAGE_RANGE

Style = Literal["spheres", "cross_hatch", "contour_hatch", "stipple_hatch", "engraving"]

LIGHT = np.array([-1.0, -1.0, 1.2]) / math.sqrt(3.44)
"""Unit light direction (x right, y down, z towards the viewer): from the upper left, in front."""

SPHERE_RADIUS_PITCHES = 5.0
"""Largest ball radius in hatch pitches."""

SPHERE_GAP_PITCHES = 2.0
"""Extra lattice spacing between the largest balls, in pitches."""

SPHERE_MIN_SCALE = 0.75
"""Smallest random ball radius as a fraction of the largest."""

SPHERE_THRESHOLDS = (0.15, 0.4, 0.65)
"""Darkness from which every fourth, every second and every hatch line inside a ball is drawn."""

BACKGROUND_PITCHES = 2.0
"""Spacing of the horizontal background lines of ``spheres`` in pitches."""

CROSS_PITCHES = 2.0
"""Spacing of the diagonal ``cross_hatch`` layers in pitches."""

CROSS_THRESHOLDS = (1 / 3, 2 / 3)
"""Equalised darkness from which the second and the third ``cross_hatch`` layer are drawn."""

TERRAIN_PITCHES = 4.0
"""Gaussian sigma of the terrain's coarse octave in pitches."""

TERRAIN_OCTAVE = (0.4, 0.35)
"""Sigma (relative to the coarse octave) and amplitude of the terrain's fine octave."""

COARSE_MM = 1.0
"""Cell size of the grid on which the terrain is generated before upsampling."""

CONTOUR_DARK = 0.5
"""Equalised darkness from which the half-interval contours are drawn between the main ones."""

CONTOUR_BASE_QUANTILE = 0.8
"""Slope quantile at which the finest (half-interval) contours are ``pitch_mm`` apart; steeper ground
drops levels by rank, flatter ground just gets sparser lines."""

CONTOUR_MAX_RANK = 8
"""Coarsest index contour rank: every ``2^8``-th level."""

STROKE_CELL_PITCHES = 4.0
"""Side of the lattice cell holding one stipple stroke cluster, in pitches."""

STROKE_MAX = 4
"""Most strokes in a cluster (in the lightest tone)."""

STROKE_LENGTH_GAIN = 2.0
"""A stroke is ``pitch_mm * (1 + gain * lightness)`` long between its round caps' centres."""

STROKE_JITTER = 0.15
"""Random shift of clusters (in cells), of strokes along themselves (in pitches) and of lengths (relative)."""

STROKE_TURN_RAD = 0.3
"""Random turn of a cluster off the contour direction."""

ENGRAVING_PITCHES = 2.0
"""Spacing of the engraving lines in pitches."""

ENGRAVING_SWELL = 0.5
"""Largest slope of the terrain displacement of the engraving lines (their spacing varies by 1 +- this)."""

RASTER_SLACK_MM = 2 * MARGIN_MM + RASTER_MM
"""Extra width of every black line and white gap drawn on the raster, so the raster openings (radius
min / 2 + MARGIN_MM) keep it whole despite pixel rounding."""

ISLAND_AREA_LINES = 3.0
"""Black islands smaller than this many ``pitch_mm x line_mm`` rectangles are deleted, larger ones bridged."""

NECK_ROUNDS = 4
"""Most rounds of cutting holes back at material necks in ``_widen_necks``."""


@dataclass(frozen=True)
class HatchingParams:
    style: Style = "spheres"  # tone field and hatching technique
    pitch_mm: float = 3.6  # finest hatch line spacing (centre to centre)
    line_mm: float = 1.6  # hatch line width (thinnest engraving line)
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _stroke_mm(p: HatchingParams) -> float:
    """Width of the hatch lines drawn on the raster: ``line_mm``, but at least wide enough for the cleanup."""
    return max(p.line_mm, p.min_feature_mm + RASTER_SLACK_MM)


def _validate(p: HatchingParams) -> tuple[float, float, float, float]:
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use line_mm >= {p.min_feature_mm:g}"
        )
    needed = _stroke_mm(p) + p.min_gap_mm + RASTER_SLACK_MM
    if round(p.pitch_mm - needed, 9) < 0:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves less than min_gap {p.min_gap_mm:g} mm (plus {RASTER_SLACK_MM:g} mm"
            f" raster slack) between {_stroke_mm(p):g} mm lines; use pitch_mm >= {_round_up(needed):g}"
        )
    x0, y0, x1, y1 = bounds
    largest = min(x1 - x0, y1 - y0) / 10
    if p.pitch_mm > largest:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} is too coarse to fill a {x1 - x0:g} x {y1 - y0:g} mm area with a"
            f" repeating hatching; use pitch_mm <= {math.floor(largest * 10) / 10:g}"
        )
    return bounds


def _grid(bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Pixel centre coordinates (mm) of the inner rectangle's raster."""
    x0, y0, x1, y1 = bounds
    nx, ny = round((x1 - x0) / RASTER_MM), round((y1 - y0) / RASTER_MM)
    return x0 + (np.arange(nx) + 0.5) * RASTER_MM, y0 + (np.arange(ny) + 0.5) * RASTER_MM


def _upsample(coarse: np.ndarray, shape: tuple[int, int], order: int) -> np.ndarray:
    return ndimage.zoom(
        coarse, (shape[0] / coarse.shape[0], shape[1] / coarse.shape[1]), order=order, grid_mode=True, mode="grid-wrap"
    )


def _terrain(
    bounds: tuple[float, float, float, float],
    shape: tuple[int, int],
    pitch_mm: float,
    rng: np.random.Generator,
    *,
    detail: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Height (unit std) and equalised hillshade darkness in ``[0, 1]`` on the fine raster of ``shape``.

    The noise is periodic over the inner rectangle, generated on a ``COARSE_MM`` grid and upsampled;
    ``detail`` adds the fine octave.
    """
    x0, y0, x1, y1 = bounds
    coarse = (max(4, round((y1 - y0) / COARSE_MM)), max(4, round((x1 - x0) / COARSE_MM)))
    cell = ((y1 - y0) / coarse[0], (x1 - x0) / coarse[1])
    sigma = TERRAIN_PITCHES * pitch_mm / COARSE_MM
    fine_sigma, fine_amp = TERRAIN_OCTAVE
    h = ndimage.gaussian_filter(rng.standard_normal(coarse), sigma, mode="wrap")
    h /= h.std()
    fine = ndimage.gaussian_filter(rng.standard_normal(coarse), sigma * fine_sigma, mode="wrap")
    if detail:
        h += fine_amp * fine / fine.std()
        h /= h.std()

    hy, hx = np.gradient(h, *cell)
    slope = np.hypot(hx, hy)
    k = 1.0 / np.percentile(slope, 95)
    shade = (-k * hx * LIGHT[0] - k * hy * LIGHT[1] + LIGHT[2]) / np.sqrt(1 + (k * slope) ** 2)
    order = np.argsort(-shade, axis=None, kind="stable")
    tone = np.empty(shade.size)
    tone[order] = np.arange(shade.size) / (shade.size - 1)
    return _upsample(h, shape, 3), np.clip(_upsample(tone.reshape(coarse), shape, 1), 0.0, 1.0)


def _line_distance(u: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Index of the nearest line ``u = k * spacing`` and the distance to it."""
    k = np.rint(u / spacing)
    return k.astype(np.int64), np.abs(u - k * spacing)


def _sphere_lattice(
    bounds: tuple[float, float, float, float], pitch_mm: float, rng: np.random.Generator
) -> list[tuple[float, float, float, float]]:
    """``(cx, cy, radius, hatch angle)`` of balls on a hexagonal lattice covering the inner rectangle."""
    x0, y0, x1, y1 = bounds
    big = SPHERE_RADIUS_PITCHES * pitch_mm
    step = 2 * big + SPHERE_GAP_PITCHES * pitch_mm
    row = step * math.sqrt(3) / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ni, nj = math.ceil((x1 - x0) / 2 / step) + 1, math.ceil((y1 - y0) / 2 / row) + 1
    balls = []
    for j in range(-nj, nj + 1):
        for i in range(-ni, ni + 1):
            bx, by = cx + (i + (j % 2) / 2) * step, cy + j * row
            radius = big * rng.uniform(SPHERE_MIN_SCALE, 1.0)
            angle = rng.uniform(0.0, math.pi)
            if x0 - radius < bx < x1 + radius and y0 - radius < by < y1 + radius:
                balls.append((bx, by, radius, angle))
    return balls


def _spheres(p: HatchingParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> np.ndarray:
    x, y = _grid(bounds)
    _, dist = _line_distance(y, BACKGROUND_PITCHES * p.pitch_mm)
    line = _stroke_mm(p)
    black = np.broadcast_to((dist <= line / 2)[:, None], (y.size, x.size)).copy()
    for bx, by, radius, angle in _sphere_lattice(bounds, p.pitch_mm, rng):
        cols = slice(int(np.searchsorted(x, bx - radius)), int(np.searchsorted(x, bx + radius)))
        rows = slice(int(np.searchsorted(y, by - radius)), int(np.searchsorted(y, by + radius)))
        dx, dy = x[cols][None, :] - bx, y[rows][:, None] - by
        r2 = (dx * dx + dy * dy) / radius**2
        inside = r2 < 1
        nz = np.sqrt(np.clip(1 - r2, 0.0, 1.0))
        darkness = 1 - np.maximum(0.0, (dx * LIGHT[0] + dy * LIGHT[1]) / radius + nz * LIGHT[2])
        k, dist = _line_distance(dx * math.cos(angle) + dy * math.sin(angle), p.pitch_mm)
        threshold = np.where(k % 4 == 0, SPHERE_THRESHOLDS[0], np.where(k % 2 == 0, *SPHERE_THRESHOLDS[1:]))
        ring = r2 >= ((radius - line) / radius) ** 2
        ball = ring | ((dist <= line / 2) & (darkness >= threshold))
        view = black[rows, cols]
        view[inside] = ball[inside]
    return black


def _cross_hatch(p: HatchingParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> np.ndarray:
    x, y = _grid(bounds)
    _, tone = _terrain(bounds, (y.size, x.size), p.pitch_mm, rng)
    spacing = CROSS_PITCHES * p.pitch_mm
    half = _stroke_mm(p) / 2
    xx, yy = x[None, :], y[:, None]
    black = _line_distance((xx + yy) / math.sqrt(2), spacing)[1] <= half
    black |= (_line_distance((xx - yy) / math.sqrt(2), spacing)[1] <= half) & (tone >= CROSS_THRESHOLDS[0])
    # Horizontal lines through every crossing of the two diagonal layers.
    black |= (_line_distance(yy, spacing / math.sqrt(2))[1] <= half) & (tone >= CROSS_THRESHOLDS[1])
    return black


def _contour_hatch(p: HatchingParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> np.ndarray:
    x, y = _grid(bounds)
    h, tone = _terrain(bounds, (y.size, x.size), p.pitch_mm, rng, detail=False)
    gy, gx = np.gradient(h, RASTER_MM)
    slope = np.maximum(np.hypot(gx, gy), 1e-9)
    del gx, gy
    interval = p.pitch_mm * float(np.quantile(slope[::7, ::7], CONTOUR_BASE_QUANTILE))
    crowded = np.ceil(np.log2(p.pitch_mm * slope / interval))  # rank keeping the lines >= pitch_mm apart
    rank = np.clip(np.maximum(crowded, tone < CONTOUR_DARK), 0, CONTOUR_MAX_RANK)
    step = interval * np.exp2(rank)
    u = h / step
    return np.abs(u - np.rint(u)) * step / slope <= _stroke_mm(p) / 2


def _engraving(p: HatchingParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> np.ndarray:
    x, y = _grid(bounds)
    h, tone = _terrain(bounds, (y.size, x.size), p.pitch_mm, rng, detail=False)
    gy, gx = np.gradient(h, RASTER_MM)
    amplitude = ENGRAVING_SWELL / float(np.hypot(gx, gy).max())
    phi = y[:, None] + amplitude * h
    stretch = np.hypot(amplitude * gx, 1 + amplitude * gy)  # |grad phi|
    del gx, gy
    spacing = ENGRAVING_PITCHES * p.pitch_mm
    line = _stroke_mm(p)
    widest = np.maximum(spacing / stretch - p.min_gap_mm - RASTER_SLACK_MM, line)
    width = line + tone * (widest - line)
    return _line_distance(phi, spacing)[1] / stretch <= width / 2


def _join_black(white: np.ndarray, p: HatchingParams) -> None:
    """Delete small black islands and bridge the others to the black holding the padded frame (in place)."""
    labels, count = ndimage.label(~white)
    if count == 1:
        return
    main = labels[0, 0]
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    small = sizes * RASTER_MM**2 < ISLAND_AREA_LINES * p.pitch_mm * p.line_mm
    small[main] = False
    small[0] = False
    white |= small[labels]
    islands = [label for label in range(1, count + 1) if label != main and not small[label]]
    if not islands:
        return
    distance, nearest = ndimage.distance_transform_edt(labels != main, return_indices=True)
    feature_px = radius_px(p.min_feature_mm)
    for py, px in ndimage.minimum_position(distance, labels, islands):
        bridge(white, (py, px), (int(nearest[0, py, px]), int(nearest[1, py, px])), feature_px)


def _raster_holes(black: np.ndarray, p: HatchingParams, bounds: tuple[float, float, float, float]) -> list[Polygon]:
    """Clean the drawn black lines on the raster and vectorise the white between them into holes."""
    pad_px = math.ceil(radius_px(p.min_feature_mm)) + 2  # deep enough for the frame to survive the black opening
    white = np.pad(~black, pad_px, constant_values=False)
    del black
    white = opening(white, radius_px(p.min_gap_mm))
    white = ~opening(~white, radius_px(p.min_feature_mm))
    _join_black(white, p)

    x0, y0, _, _ = bounds
    ny, nx = white.shape
    x = x0 + (np.arange(nx) - pad_px + 0.5) * RASTER_MM
    y = y0 + (np.arange(ny) - pad_px + 0.5) * RASTER_MM
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = [region.intersection(inner) for region in regions(white, x, y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    # Widening only removes white, so it keeps the separation; separating can leave new necks.
    return _widen_necks(_separate(cut, radius, p.min_feature_mm), radius, p.min_feature_mm)


def _widen_necks(cut: list[Polygon], radius_mm: float, min_feature_mm: float) -> list[Polygon]:
    """Cut each hole back where it wraps a material peninsula hanging on a neck < ``min_feature_mm``.

    The raster black is a union of feature-size disks, and two of them barely overlapping leave such a
    neck between two arms of one hole. Growing the hole by half the minimum then encloses a pocket;
    the white within half the minimum of the closing's fill next to that pocket is removed and the
    hole re-opened, until no pocket is left.
    """
    half = min_feature_mm / 2 + SEPARATION_MARGIN_MM
    holes: list[Polygon] = []
    pending = list(cut)
    for _ in range(NECK_ROUNDS):
        retry: list[Polygon] = []
        for hole in pending:
            shape = ShapelyPolygon(hole)
            grown = shape.buffer(half, quad_segs=QUAD_SEGS)
            if not grown.interiors:
                holes.append(hole)
                continue
            pockets = shapely.union_all([ShapelyPolygon(ring).buffer(half, quad_segs=QUAD_SEGS) for ring in grown.interiors])
            fill = shapely.get_parts(grown.buffer(-half, quad_segs=QUAD_SEGS).difference(shape))
            necks = shapely.union_all(fill[shapely.intersects(fill, pockets)])
            trimmed = shape.difference(necks.buffer(half, quad_segs=QUAD_SEGS))
            retry.extend(open_holes([trimmed], inset_mm=0.0, radius_mm=radius_mm, min_feature_mm=min_feature_mm))
        if not retry:
            return holes
        pending = retry
    raise ValueError("could not widen the material necks of the hatching; use a larger pitch_mm or line_mm")


def _separate(cut: list[Polygon], radius_mm: float, min_feature_mm: float) -> list[Polygon]:
    """Trim holes, larger first, so that every pair ends up >= ``min_feature_mm`` apart.

    Three or more holes around a black junction can come closer than min_feature across it; a hole
    near larger kept holes loses everything within min_feature of them and is re-opened.
    """
    shapes = [ShapelyPolygon(c) for c in cut]
    tree = shapely.STRtree(shapes)
    kept: dict[int, list[tuple[Polygon, ShapelyPolygon]]] = {}
    for i in sorted(range(len(shapes)), key=lambda i: (-shapes[i].area, i)):
        candidates = tree.query(shapes[i], predicate="dwithin", distance=min_feature_mm).tolist()
        near = [
            shape
            for j in candidates
            if j in kept
            for _, shape in kept[j]
            if shape.distance(shapes[i]) < min_feature_mm
        ]
        if not near:
            kept[i] = [(cut[i], shapes[i])]
            continue
        trimmed = shapes[i].difference(shapely.union_all(near).buffer(min_feature_mm + SEPARATION_MARGIN_MM))
        pieces = open_holes([trimmed], inset_mm=0.0, radius_mm=radius_mm, min_feature_mm=min_feature_mm)
        kept[i] = [(piece, ShapelyPolygon(piece)) for piece in pieces]
    return [hole for i in sorted(kept) for hole, _ in kept[i]]


def _stipple_hatch(p: HatchingParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> list[Polygon]:
    """Clusters of short parallel white strokes along the terrain contours, more and longer where the tone is light.

    Each cluster is clipped to its lattice cell shrunk by half a line, so clusters stay a line apart.
    """
    x, y = _grid(bounds)
    h, tone = _terrain(bounds, (y.size, x.size), p.pitch_mm, rng)
    x0, y0, x1, y1 = bounds
    cell = STROKE_CELL_PITCHES * p.pitch_mm
    half = p.line_mm / 2
    radius = (p.pitch_mm - p.line_mm) / 2
    inner = shapely.box(*bounds)
    strokes = []
    for j in range(math.ceil((y1 - y0) / cell)):
        for i in range(math.ceil((x1 - x0) / cell)):
            left, top = x0 + i * cell, y0 + j * cell
            room = shapely.box(left + half, top + half, left + cell - half, top + cell - half).intersection(inner)
            cx = left + (0.5 + rng.uniform(-STROKE_JITTER, STROKE_JITTER)) * cell
            cy = top + (0.5 + rng.uniform(-STROKE_JITTER, STROKE_JITTER)) * cell
            px = min(max(int((cx - x0) / RASTER_MM), 1), x.size - 2)
            py = min(max(int((cy - y0) / RASTER_MM), 1), y.size - 2)
            light = 1 - tone[py, px]
            count = int(np.clip(math.floor(light * (STROKE_MAX + 1) + rng.uniform(-0.5, 0.5)), 0, STROKE_MAX))
            length = p.pitch_mm * (1 + STROKE_LENGTH_GAIN * light) * rng.uniform(1 - STROKE_JITTER, 1 + STROKE_JITTER)
            angle = math.atan2(h[py, px + 1] - h[py, px - 1], h[py - 1, px] - h[py + 1, px])  # along the contour
            angle += rng.uniform(-STROKE_TURN_RAD, STROKE_TURN_RAD)
            ux, uy = math.cos(angle) * length / 2, math.sin(angle) * length / 2
            for k in range(count):
                offset = (k - (count - 1) / 2) * p.pitch_mm / (length / 2)
                shift = rng.uniform(-STROKE_JITTER, STROKE_JITTER) * p.pitch_mm / (length / 2)
                sx, sy = cx - uy * offset + ux * shift, cy + ux * offset + uy * shift
                stroke = LineString([(sx - ux, sy - uy), (sx + ux, sy + uy)]).buffer(radius, quad_segs=QUAD_SEGS)
                strokes.append(stroke.intersection(room))
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(strokes, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    shapes = [ShapelyPolygon(c) for c in cut]
    return [cut[i] for i in separated(shapes, p.min_feature_mm)]


def generate(params: HatchingParams) -> Pattern:
    """Build the hatching pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    bounds = _validate(p)
    rng = np.random.default_rng(p.seed)
    match p.style:
        case "spheres":
            holes = _raster_holes(_spheres(p, bounds, rng), p, bounds)
        case "cross_hatch":
            holes = _raster_holes(_cross_hatch(p, bounds, rng), p, bounds)
        case "contour_hatch":
            holes = _raster_holes(_contour_hatch(p, bounds, rng), p, bounds)
        case "stipple_hatch":
            holes = _stipple_hatch(p, bounds, rng)
        case "engraving":
            holes = _raster_holes(_engraving(p, bounds, rng), p, bounds)
        case _:
            raise ValueError(f"unknown style {p.style!r}; use spheres, cross_hatch, contour_hatch, stipple_hatch or engraving")

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"style {p.style} with pitch_mm {p.pitch_mm:g} and line_mm {p.line_mm:g} leaves {material:.1%} material"
            f" inside the frame (allowed {low:.0%}-{high:.0%}); use a larger pitch_mm or a thinner line_mm"
            if material > high
            else f"style {p.style} with pitch_mm {p.pitch_mm:g} and line_mm {p.line_mm:g} leaves only {material:.1%}"
            f" material inside the frame (allowed {low:.0%}-{high:.0%}); use a smaller pitch_mm or a thicker line_mm"
        )
    meta: dict[str, object] = {
        "style": p.style,
        "pitch_mm": round(p.pitch_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "material": round(material, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "hatching", meta)
