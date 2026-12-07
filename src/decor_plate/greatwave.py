"""Great wave: a rendition of Hokusai's "The Great Wave off Kanagawa" (c. 1831) as white holes in a black sheet.

The print is redrawn from scratch as a parametric vector composition (cubic Bezier outlines in "print
heights": x right, y down, the print 1.3 wide and 1 tall), not traced from a bitmap. Its elements,
back to front:

- the sky: horizontal white hatching whose black gaps widen towards the horizon, so the sky darkens
  behind Mount Fuji as in the print's grey gradient, and a band of puffy cloud lobes at the top right;
  the hollow under the arch is left dark for the spray;
- Mount Fuji, small and far away under the arch of the wave: a concave, flat-topped cone with a white
  snow cap whose lower edge runs down the slopes in teeth; below a black zigzag, black ridge lines fan
  out from the summit through the teeth tips, leaving white wedges whose texture runs down the slopes;
- the wave on the right, rising towards the right edge, and the three long oshiokuri boats, each a
  curved hull with a raised, pointed prow, split by a black gunwale line, and a row of crouching rowers
  (round bumps on the gunwale with black notches between them);
- the great wave: a back slope rising from the left edge to the crest, which curls over to the right
  and hangs down in a lip hooking back; its underside and front face drop to the trough. White bands
  run parallel to its outer edge and to its underside and front face (offsets of the outline, dashed
  into streaks), a thick foam band follows the crest, and claw-like foam fingers reach out of it, their
  tips curling forward along the curl; they grow, curl further and fork towards the hanging lip;
- the foreground wave, a peak that echoes Fuji's profile, drawn light: a white cap along its edge like
  Fuji's snow over wide white strips that narrow with the depth, and foam claws around its peak;
- spray: white dots falling from the lip into the hollow under the arch, thinning out away from it.

Every element hides what lies behind it with a black halo at least ``line_mm`` (plus a margin) wide, so
overlaps read as depth; the great wave's halo is wider, so its claws stand out against the sky lines.
``scene`` picks the view and the drawing style: ``full`` fits the whole print to the sheet (the sky and
the sea run on to the frame), ``wave`` is a close-up of the curling crest, its claws and the spray (only
the sky, the cloud and the great wave), and ``lineart`` draws the whole print as white outline strokes,
like a woodblock key block. No text, cartouche or signature is drawn.

Why the contest rules hold: the composition is painted into the ``fieldholes`` raster, then cleaned as
in ``ocean``: the white is opened with a disk of min_gap / 2, the black with a disk of min_feature / 2
(both plus a margin covering the contour smoothing), black necks narrower than min_feature are widened
by bridges, every black component is joined to the frame by the bridges of a minimum spanning tree
(outlines of hulls, clouds and Fuji enclose black; the bridges cut them at their narrowest necks) and
the white is opened again. The white regions are vectorised (exteriors only), clipped to the inner
rectangle, opened with a disk of radius >= min_gap / 2, and holes closer than min_feature are trimmed
apart, larger first. So the holes are disjoint, simply connected, at least min_gap wide, >= min_feature
apart and inside the inner rectangle, and the material is one region together with the frame. Strokes
are at least ``stroke_mm`` wide and laid out ``line_mm`` apart, so the cleanup rarely has to change them.

The artwork is in the public domain (Katsushika Hokusai, died 1849); this module is implemented from
scratch for this project.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, box
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.fieldholes import RASTER_MM, join_black, opening, radius_px, regions, separate_holes
from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Scene = Literal["full", "wave", "lineart"]
Bounds = tuple[float, float, float, float]
Pt = tuple[float, float]
Curve = tuple[tuple[Pt, Pt, Pt, Pt], ...]
"""Cubic Bezier segments (start, handle, handle, end) in print heights."""

VIEW: dict[Scene, Bounds] = {
    "full": (0.0, 0.0, 1.3, 1.0),
    "wave": (0.17, 0.04, 0.86, 0.6),
    "lineart": (0.0, 0.0, 1.3, 1.0),
}
"""Part of the print (x0, y0, x1, y1 in print heights) fitted and centred into the inner rectangle per scene."""

STROKE_MARGIN_MM = 0.2
"""Extra white width beyond the raster opening, so the thinnest strokes survive the cleanup."""

BAND_MARGIN_MM = 0.5
"""Extra black between two bands beyond ``line_mm``."""

DEEP = 4.0
"""Depth (print heights) where the wave bodies close, far below every view."""

HORIZON = 0.725
"""Height of the horizon: the sky hatching ends here and the far sea begins."""

SKY_GAP = 2.2
"""Black gap between two sky lines at the horizon, in sky-line widths (``line_mm`` at the top of the sheet)."""

SEA_PITCH = (4.0, (0.05, 0.12), 0.03)
"""Far sea dashes: row pitch in strokes, dash length range and largest gap (print heights)."""

CLOUD = (((0.8, 0.205), 0.042), ((0.87, 0.17), 0.05), ((0.95, 0.19), 0.04), ((1.02, 0.15), 0.052),
         ((1.1, 0.17), 0.045), ((1.18, 0.14), 0.04), ((1.25, 0.16), 0.035))
"""Cloud lobes: centre and radius (print heights); the band is cut flat below the lowest centre."""

CLOUD_BASE = 0.225
"""Flat underside of the cloud band."""

GREAT_OUTER: Curve = (
    ((-0.3, 0.56), (0.03, 0.33), (0.22, 0.09), (0.45, 0.09)),  # back slope
    ((0.45, 0.09), (0.58, 0.09), (0.72, 0.16), (0.75, 0.3)),  # crest curling over
    ((0.75, 0.3), (0.765, 0.37), (0.75, 0.41), (0.72, 0.41)),  # lip hooking back
)
"""Outer edge of the great wave, from the left edge over the crest to the tip of the lip."""

GREAT_INNER: Curve = (
    ((0.72, 0.41), (0.7, 0.35), (0.64, 0.29), (0.57, 0.3)),  # underside of the lip
    ((0.57, 0.3), (0.51, 0.32), (0.52, 0.5), (0.6, 0.6)),  # front face
    ((0.6, 0.6), (0.65, 0.67), (0.7, 0.72), (0.8, 0.75)),  # foot in the trough
)
"""Inner edge of the great wave, from the tip of the lip back under it and down the front face."""

GREAT_FOAM = (0.42, 1.0)
"""Span of the outer edge (fractions of its length) carrying the foam band and the claws."""

GREAT_BANDS = 0.32
"""Depth of the bands parallel to the great wave's outer edge (print heights)."""

GREAT_FACE = 0.3
"""Depth of the bands parallel to the great wave's underside and front face (print heights)."""

FORE_BANDS = 0.2
"""Depth of the foreground wave's bands (print heights)."""

FORE_CAP = 0.035
"""Depth of the foreground wave's white cap along its edge (print heights)."""

RIGHT_BANDS = 0.25
"""Depth of the right wave's bands (print heights)."""

FORE_EDGE: Curve = (
    ((-0.4, 1.02), (0.1, 0.86), (0.38, 0.7), (0.46, 0.56)),
    ((0.46, 0.56), (0.52, 0.67), (0.66, 0.79), (1.0, 0.88)),
    ((1.0, 0.88), (1.2, 0.93), (1.4, 0.96), (1.7, 0.98)),
)
"""Top edge of the foreground wave: concave slopes up to a peak, echoing Fuji."""

FORE_FOAM = (0.38, 0.55)
"""Span of the foreground wave's edge carrying claws (around its peak)."""

RIGHT_EDGE: Curve = (((0.7, 0.8), (0.95, 0.76), (1.15, 0.62), (1.7, 0.36)),)
"""Top edge of the wave on the right, rising towards the right edge."""

FUJI = (0.885, 0.52, 0.15, 0.15)
"""Mount Fuji: summit x, summit y, half base width and height (print heights)."""

FUJI_SNOW = 0.5
"""Depth of the snow cap's teeth tips, as a fraction of Fuji's height."""

FUJI_TEETH = 5
"""Teeth along the snow cap's lower edge."""

FUJI_HALO = 2.0
"""Black margin around Fuji, in ``line_mm``, setting its cone apart from the sky lines."""

BOATS: tuple[tuple[Pt, Pt, Pt], ...] = (
    ((0.0, 0.47), (0.09, 0.62), (0.27, 0.71)),
    ((1.3, 0.53), (0.98, 0.725), (0.78, 0.705)),
    ((0.55, 0.77), (0.75, 0.9), (1.08, 0.93)),
)
"""Oshiokuri boats: bow, handle and stern of each hull's quadratic Bezier centre line (print heights)."""

BOAT_BEAM = 0.042
"""Hull depth (print heights)."""

BOAT_HALO = 0.02
"""Black water around a hull and its rowers (print heights; never less than ``line_mm``)."""

BOAT_DECK = 0.4
"""Depth of the deck strip above the black gunwale line, as a fraction of the hull depth."""

BOAT_PROW = 0.6
"""Rise of the prow above the gunwale, as a fraction of the hull depth."""

ROWERS = 8
"""Rowers per boat."""

HEAD = 0.011
"""Radius of a rower's bump on the gunwale (print heights)."""

CLAW = (0.04, 0.13)
"""Claw length range (print heights): shortest at the ends of a foam span, longest at its far end."""

CLAW_WIDTH = 0.0125
"""Claw width at its root (print heights; never below 1.3 strokes)."""

FOAM_WIDTH = 0.022
"""Width of the foam band along a crest (print heights; never below 2.2 strokes)."""

CLAW_PITCH = 0.032
"""Claw spacing along a foam span (print heights)."""

CLAW_CURL = (120.0, 220.0)
"""Turn of a claw's hooked tip (degrees), at the start and at the end of a foam span."""

CLAW_RADIUS = 0.18
"""Radius of a claw's hooked tip as a fraction of the claw's length (never so small that the black inside
the hook is thinner than a line)."""

CLAW_HOOK_SHARE = 0.55
"""Largest share of a claw's length taken by its hooked tip."""

CLAW_BEND = 0.35
"""Turn of a claw's stem towards the direction of the edge (radians)."""

CLAW_FORK = 2.5
"""Claws longer than this many claw pitches (width plus line) fork."""

CLAW_SPREAD = 1.5
"""Extra claw spacing at the end of a foam span, as a fraction of ``CLAW_PITCH``."""

GREAT_HALO = 0.05
"""Black margin around the great wave's body (print heights), so its claws stand out against the sky."""

SPRAY_REGION = ((0.57, 0.36), (0.78, 0.43), (0.9, 0.47), (0.88, 0.55), (0.78, 0.63), (0.62, 0.62))
"""Hollow under the arch where spray falls (print heights)."""

SPRAY_TRIES = 6000
"""Dart throws for the spray dots."""

SPRAY_SOURCE = 0.75
"""Start of the part of the great wave's outer edge (fraction of its length) that sheds spray."""

SPRAY_FALL = 0.08
"""Distance from the lip (print heights) over which the spray thins out to 1 / e."""

SPRAY_RADIUS = (1.0, 1.8)
"""Spray dot radius range, in multiples of the smallest dot radius."""

LINEART_BANDS = 2
"""In ``lineart`` every this many band offsets carries a line."""

POINT_MM = 0.6
"""Point spacing of sampled curves (mm)."""

EDGE_SAMPLE_MM = 0.25
"""Point spacing along an edge when measuring distances to it (nearest sample, off by far less than a line)."""


@dataclass(frozen=True)
class GreatwaveParams:
    scene: Scene = "full"  # full (whole print fitted to the sheet) | wave (close-up of the curling crest) | lineart (whole print as white outline strokes)
    stroke_mm: float = 2.0  # white width of the thinnest strokes (bands, claws, sky lines, outlines)
    line_mm: float = 1.5  # least black between two strokes
    seed: int = 0  # random seed of band dashes, claw lengths and spray
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def least_stroke_mm(p: GreatwaveParams) -> float:
    """Narrowest stroke that survives the raster opening of the white."""
    return 2 * radius_px(p.min_gap_mm) * RASTER_MM + STROKE_MARGIN_MM


def _round_up(value: float) -> float:
    return math.ceil(value * 10 - 1e-9) / 10


def _validate(p: GreatwaveParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    least = least_stroke_mm(p)
    if p.stroke_mm < least - 1e-9:
        raise ValueError(
            f"stroke_mm {p.stroke_mm:g} is narrower than the min gap {p.min_gap_mm:g} mm plus cleanup margins;"
            f" use stroke_mm >= {_round_up(least):g}"
        )


class _View:
    """Maps print heights to sheet millimetres: the scene's view box fitted and centred in the inner rectangle."""

    def __init__(self, p: GreatwaveParams) -> None:
        self.bounds: Bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
        x0, y0, x1, y1 = self.bounds
        u0, v0, u1, v1 = VIEW[p.scene]
        self.scale = min((x1 - x0) / (u1 - u0), (y1 - y0) / (v1 - v0))
        self.offset = np.array([(x0 + x1 - (u0 + u1) * self.scale) / 2, (y0 + y1 - (v0 + v1) * self.scale) / 2])

    def __call__(self, pts: object) -> np.ndarray:
        return np.asarray(pts, float) * self.scale + self.offset

    def curve(self, segments: Curve) -> np.ndarray:
        """Points of a Bezier chain in mm, about ``POINT_MM`` apart."""
        parts = []
        for k, seg in enumerate(segments):
            a, b, c, d = (self(q) for q in seg)
            n = max(4, math.ceil((np.linalg.norm(b - a) + np.linalg.norm(c - b) + np.linalg.norm(d - c)) / POINT_MM))
            t = np.linspace(0, 1, n)[:, None]
            pts = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t**3 * d
            parts.append(pts if k == 0 else pts[1:])
        return np.concatenate(parts)


class _Canvas:
    """The ``fieldholes`` raster over the inner rectangle plus a black pad (the frame), painted with PIL."""

    def __init__(self, p: GreatwaveParams, bounds: Bounds) -> None:
        self.bounds = bounds
        x0, y0, x1, y1 = bounds
        nx, ny = round((x1 - x0) / RASTER_MM), round((y1 - y0) / RASTER_MM)
        self.pad = math.ceil(radius_px(p.min_feature_mm)) + 2  # deep enough for the frame to survive the black opening
        self.x = x0 + (np.arange(nx + 2 * self.pad) - self.pad + 0.5) * RASTER_MM
        self.y = y0 + (np.arange(ny + 2 * self.pad) - self.pad + 0.5) * RASTER_MM
        self.image = Image.new("L", (self.x.size, self.y.size), 0)
        self.draw = ImageDraw.Draw(self.image)

    def _px(self, pts: np.ndarray) -> list[tuple[float, float]]:
        x0, y0, _, _ = self.bounds
        px = (np.asarray(pts) - (x0, y0)) / RASTER_MM + self.pad - 0.5
        return [(float(a), float(b)) for a, b in px]

    def paint(self, geom: BaseGeometry, white: bool) -> None:
        """Fill every polygon of ``geom`` (its holes in the opposite colour)."""
        for poly in shapely.get_parts(geom):
            if not isinstance(poly, ShapelyPolygon) or poly.is_empty:
                continue
            self.draw.polygon(self._px(poly.exterior.coords), fill=255 if white else 0)
            for ring in poly.interiors:
                self.draw.polygon(self._px(ring.coords), fill=0 if white else 255)

    def white(self) -> np.ndarray:
        white = np.asarray(self.image) > 127
        pad = self.pad
        white[:pad] = white[-pad:] = False
        white[:, :pad] = white[:, -pad:] = False
        return white


class _Layer(NamedTuple):
    """One element of the print: black ``hide`` (what it covers, with its halo) and the ``white`` drawn over it."""

    hide: BaseGeometry
    white: list[BaseGeometry]


def _arclength(pts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])


def _resample(pts: np.ndarray, start: float, stop: float) -> np.ndarray:
    """The part of polyline ``pts`` between arc lengths ``start`` and ``stop``, about ``POINT_MM`` apart."""
    s = _arclength(pts)
    q = np.linspace(start, stop, max(3, math.ceil((stop - start) / POINT_MM)))
    return np.column_stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])])


def _stroke(pts: np.ndarray, width: float) -> BaseGeometry:
    return LineString(pts).buffer(width / 2, quad_segs=6)


def _dashes(pts: np.ndarray, lengths: np.ndarray, gap: float) -> list[np.ndarray]:
    """Consecutive pieces of the polyline ``pts`` of the given ``lengths``, ``gap`` apart (pieces shorter than ``gap`` dropped)."""
    total = _arclength(pts)[-1]
    pieces, start = [], 0.0
    for length in lengths.tolist():
        if start >= total:
            break
        stop = min(start + length, total)
        if stop - start > gap:
            pieces.append(_resample(pts, start, stop))
        start = stop + gap
    return pieces


def _body(edge: np.ndarray, back: np.ndarray, deep: float) -> ShapelyPolygon:
    """Polygon under ``edge`` (closed by ``back``, then straight down to ``deep`` mm and across)."""
    tail = back if len(back) else edge[-1:]
    ring = np.concatenate([edge, back, [[tail[-1, 0], deep], [edge[0, 0], deep]]])
    return shapely.make_valid(ShapelyPolygon(ring)).buffer(0)


def _offsets(body: ShapelyPolygon, edge: cKDTree, depth: float, tol: float) -> list[np.ndarray]:
    """Runs of the outline of ``body`` shrunk by ``depth`` that run parallel to an edge (offsets of the edge),
    given as a tree of points densely sampled along it."""
    runs: list[np.ndarray] = []
    for ring in shapely.get_parts(body.buffer(-depth, quad_segs=8).boundary):
        pts = np.asarray(shapely.segmentize(ring, POINT_MM).coords)[:-1]
        if len(pts) < 3:
            continue
        keep = edge.query(pts, distance_upper_bound=depth + tol)[0] <= depth + tol
        if keep.all():
            runs.append(np.concatenate([pts, pts[:1]]))
            continue
        shift = int(np.flatnonzero(~keep)[0])  # start outside a run, so no run wraps around the array's end
        pts, keep = np.roll(pts, -shift, axis=0), np.append(np.roll(keep, -shift), False)
        edges = np.flatnonzero(np.diff(keep.astype(np.int8))) + 1
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            if b - a >= 3:
                runs.append(pts[a:b])
    return runs


def _finger(start: np.ndarray, out: np.ndarray, fwd: np.ndarray, length: float, lean: float, hook: float,
            radius: float, width: float) -> tuple[BaseGeometry, np.ndarray]:
    """A foam finger ``length`` long from ``start``: its stem leaves at ``lean`` (radians from ``out`` towards
    ``fwd``) and bends ``CLAW_BEND`` towards ``fwd``, then its tip curls ``hook`` radians on with ``radius``.
    Returns its shape and centre line."""
    s = np.linspace(0, length, max(8, math.ceil(length / POINT_MM)))
    arc = min(CLAW_HOOK_SHARE * length, hook * radius)
    stem = length - arc
    theta = lean + CLAW_BEND * np.minimum(s, stem) / stem + np.maximum(s - stem, 0.0) / radius
    heading = np.cos(theta)[:, None] * out + np.sin(theta)[:, None] * fwd
    pts = start + np.cumsum(heading * np.diff(s, prepend=0.0)[:, None], axis=0)
    return _ribbon(pts, width * (1 - 0.25 * s / length)), pts


def _claws(edge: np.ndarray, span: tuple[float, float], base: float, p: GreatwaveParams, view: _View,
           rng: np.random.Generator) -> list[BaseGeometry]:
    """Foam fingers out of ``edge`` (outward = left of its direction) over ``span``, their tips curling forward.

    Claws grow from ``CLAW[0]`` at the start of the span to ``CLAW[1]`` at its end, curl further and stand
    further apart as they grow, and the longest ones fork; each starts ``base`` inside the edge (in the foam
    band).
    """
    s = _arclength(edge)
    lo, hi = span[0] * s[-1], span[1] * s[-1]
    width = max(1.3 * p.stroke_mm, CLAW_WIDTH * view.scale)
    least = width + p.line_mm + BAND_MARGIN_MM
    claws: list[BaseGeometry] = []
    at = lo + least / 2
    while at < hi - least / 4:
        i = min(int(np.searchsorted(s, at)), len(edge) - 2)
        fwd = (edge[i + 1] - edge[i]) / np.hypot(*(edge[i + 1] - edge[i]))
        out = np.array([fwd[1], -fwd[0]])  # left of the direction of travel (y down)
        grow = (at - lo) / (hi - lo)
        length = (CLAW[0] + (CLAW[1] - CLAW[0]) * grow) * view.scale * rng.uniform(0.75, 1.0)
        hook = math.radians(CLAW_CURL[0] + (CLAW_CURL[1] - CLAW_CURL[0]) * grow) * rng.uniform(0.85, 1.1)
        radius = max(least / 2, CLAW_RADIUS * length)  # the black inside a hook is at least a line wide
        shape, pts = _finger(edge[i] - out * base, out, fwd, base + length, 0.0, hook, radius, width)
        claws.append(shape)
        if length > CLAW_FORK * least:  # a shorter finger forks off backwards and curls the same way
            j = len(pts) * 9 // 20
            d = (pts[j + 1] - pts[j]) / np.hypot(*(pts[j + 1] - pts[j]))
            inside = np.array([-d[1], d[0]])  # the side the claw curls towards
            fork, _ = _finger(pts[j], d, inside, 0.45 * length, math.radians(-45), hook,
                              max(least / 2, 0.45 * CLAW_RADIUS * length), width)
            claws.append(fork)
        at += max(least, CLAW_PITCH * view.scale * (1 + CLAW_SPREAD * grow))
    return claws


def _ribbon(pts: np.ndarray, widths: np.ndarray) -> BaseGeometry:
    """A stroke along ``pts`` whose width follows ``widths``, with a round start."""
    d = np.gradient(pts, axis=0)
    n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
    half = (widths / 2)[:, None] * n
    ring = np.concatenate([pts + half, (pts - half)[::-1]])
    return shapely.make_valid(ShapelyPolygon(ring)).union(Point(pts[0]).buffer(widths[0] / 2, quad_segs=6))


def _bands(body: ShapelyPolygon, edge: np.ndarray, first: float, depth: float, widths: tuple[float, float],
           p: GreatwaveParams, view: _View, rng: np.random.Generator, dash: tuple[float, float] | None,
           every: int = 1) -> list[BaseGeometry]:
    """Bands parallel to ``edge`` inside ``body``, from ``first`` to ``depth`` mm deep.

    Band widths go linearly from ``widths[0]`` (the first band) to ``widths[1]`` (the deepest); bands are
    ``line_mm`` plus a margin apart and cut into dashes of ``dash`` lengths (print heights) if given.
    """
    tree = cKDTree(np.asarray(shapely.segmentize(LineString(edge), EDGE_SAMPLE_MM).coords))
    out: list[BaseGeometry] = []
    d, k = first, 0
    gap = p.line_mm + BAND_MARGIN_MM
    while d <= depth:
        w = widths[0] + (widths[1] - widths[0]) * min(1.0, (d - first) / max(depth - first, 1e-9))
        if k % every == 0:
            for run in _offsets(body, tree, d, gap / 2):
                if dash is None:
                    pieces = [run]
                else:
                    total = _arclength(run)[-1]
                    count = math.ceil(total / (dash[0] * view.scale)) + 1
                    lengths = rng.uniform(*dash, size=count) * view.scale
                    pieces = _dashes(run, lengths, gap + w)
                out.extend(_stroke(piece, w) for piece in pieces)
        d += w + gap
        k += 1
    return out


def _outline(geom: BaseGeometry, width: float) -> BaseGeometry:
    return geom.boundary.buffer(width / 2, quad_segs=6)


def _sky(p: GreatwaveParams, view: _View, line_art: bool) -> _Layer:
    """Horizontal sky lines whose gaps widen towards the horizon, kept out of the hollow where spray falls."""
    x0, y0, x1, y1 = view.bounds
    horizon = float(view([0.0, HORIZON])[1])
    white: list[BaseGeometry] = []
    if not line_art:
        clear = ShapelyPolygon(view(SPRAY_REGION)).buffer(p.line_mm + BAND_MARGIN_MM)
        y = y0 + p.stroke_mm / 2
        while y < horizon - p.stroke_mm:
            white.append(box(x0 - 1, y - p.stroke_mm / 2, x1 + 1, y + p.stroke_mm / 2).difference(clear))
            t = max(0.0, (y - y0) / (horizon - y0))
            gap = p.line_mm + BAND_MARGIN_MM
            y += p.stroke_mm + gap + (SKY_GAP * p.stroke_mm - gap) * t * t
    return _Layer(box(x0 - 1, y0 - 1, x1 + 1, y1 + 1), white)


def _sea(p: GreatwaveParams, view: _View, rng: np.random.Generator, line_art: bool) -> _Layer:
    x0, _, x1, y1 = view.bounds
    horizon = float(view([0.0, HORIZON])[1])
    rows, (lo, hi), gap = SEA_PITCH
    pitch = rows * p.stroke_mm * (2 if line_art else 1)
    white: list[BaseGeometry] = []
    y = horizon + pitch / 2
    while y < y1:
        x = x0 + rng.uniform(0, hi) * view.scale
        while x < x1:
            length = rng.uniform(lo, hi) * view.scale
            white.append(_stroke(np.array([[x, y], [x + length, y]]), p.stroke_mm))
            x += length + p.line_mm + p.stroke_mm + rng.uniform(0, gap) * view.scale
        y += pitch
    return _Layer(box(x0 - 1, horizon, x1 + 1, y1 + 1), white)


def _cloud(p: GreatwaveParams, view: _View, line_art: bool) -> _Layer:
    lobes = shapely.union_all([Point(view(c)).buffer(r * view.scale, quad_segs=12) for c, r in CLOUD])
    x0, _, x1, _ = view.bounds
    base = float(view([0.0, CLOUD_BASE])[1])
    cloud = lobes.intersection(box(x0 - view.scale, base - view.scale, x1 + view.scale, base))
    white = [_outline(cloud, p.stroke_mm)] if line_art else [cloud]
    return _Layer(cloud.buffer(p.line_mm + BAND_MARGIN_MM), white)


def _fuji(p: GreatwaveParams, view: _View, line_art: bool) -> _Layer:
    cx, top, half, height = FUJI
    t = np.linspace(0, 1, 40)
    rim = 0.06 * half  # flat summit
    x = rim + (half - rim) * t**1.5  # concave slopes, steep at the summit
    y = top + height * t
    left, right = np.column_stack([cx - x, y]), np.column_stack([cx + x, y])
    cone = ShapelyPolygon(view(np.concatenate([left[::-1], right])))
    # Snow cap: the cone above a zigzag whose teeth run down the slopes.
    teeth = FUJI_TEETH
    zx = np.linspace(-1, 1, 2 * teeth + 1)
    zy = np.where(np.arange(2 * teeth + 1) % 2 == 0, FUJI_SNOW * 0.55, FUJI_SNOW)
    width = rim + (half - rim) * FUJI_SNOW**1.5
    zig = np.column_stack([cx + zx * width, top + height * zy])
    shoulder = top + height * FUJI_SNOW * 0.55
    zig = np.concatenate([[[cx - 2 * half, shoulder]], zig, [[cx + 2 * half, shoulder]]])
    above = ShapelyPolygon(view(np.concatenate([zig, [[cx + 2 * half, top - 1], [cx - 2 * half, top - 1]]])))
    snow = cone.intersection(above)
    hide = cone.buffer(FUJI_HALO * p.line_mm)
    if line_art:
        slopes = shapely.union_all([_stroke(view(left), p.stroke_mm), _stroke(view(right), p.stroke_mm)])
        return _Layer(hide, [slopes, _stroke(view(zig), p.stroke_mm).intersection(cone)])
    # Below the snow (a black zigzag apart), black ridge lines fan out from the summit through the teeth tips,
    # leaving white wedges whose texture runs down the slopes, unlike the level sky lines around.
    gap = p.line_mm + BAND_MARGIN_MM
    lower = cone.difference(above.buffer(gap))
    ridges = []
    for k in range(1, 2 * teeth, 2):
        tip = np.array([cx + zx[k] * width, top + height * FUJI_SNOW])
        foot = np.array([cx, top]) + (tip - (cx, top)) * (1 / FUJI_SNOW + 0.1)
        ridges.append(_stroke(view(np.array([tip, foot])), gap))
    return _Layer(hide, [snow, lower.difference(shapely.union_all(ridges))])


def _boat(p: GreatwaveParams, view: _View, bow: Pt, handle: Pt, stern: Pt, line_art: bool) -> _Layer:
    """A long hull along a quadratic Bezier with a raised, pointed prow and a row of crouching rowers (round
    bumps on the gunwale, black notches between them)."""
    least = least_stroke_mm(p)
    t = np.linspace(-0.1, 1.1, 73)[:, None]
    a, b, c = view(bow), view(handle), view(stern)
    centre = (1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c
    d = np.gradient(centre, axis=0)
    up = np.column_stack([d[:, 1], -d[:, 0]]) / np.hypot(d[:, 0], d[:, 1])[:, None]
    up *= np.where(up[:, 1:] > 0, -1, 1)  # towards the sky (y down)
    beam = max(BOAT_BEAM * view.scale, 1.5 * least)
    tt = np.clip(t[:, 0], 0.0, 1.0)
    taper = np.minimum(1.0, tt / 0.18) ** 0.6  # pointed bow
    prow = BOAT_PROW * beam * np.maximum(0.0, 1 - tt / 0.2) ** 2
    on = (t[:, 0] >= 0) & (t[:, 0] <= 1)
    top = (centre + up * (0.25 * beam * taper + prow)[:, None])[on]
    bottom = (centre - up * (0.75 * beam * taper * (1 - 0.35 * tt))[:, None])[on]
    hull = shapely.make_valid(ShapelyPolygon(np.concatenate([top, bottom[::-1]]))).buffer(0)
    head = max(HEAD * view.scale, least / 2 + 0.3)
    s = _arclength(top)
    rowers = [Point(top[i] + up[on][i] * 0.4 * head).buffer(head, quad_segs=8)
              for i in np.searchsorted(s, np.arange(0.3 * s[-1], 0.9 * s[-1], 2 * head + p.line_mm + BAND_MARGIN_MM))]
    crew = shapely.union_all([hull, *rowers[:ROWERS]])
    hide = crew.buffer(max(p.line_mm + BAND_MARGIN_MM, BOAT_HALO * view.scale))
    if line_art:
        return _Layer(hide, [_outline(crew, p.stroke_mm)])
    deck = BOAT_DECK * beam
    gunwale_mm = p.line_mm + BAND_MARGIN_MM
    if deck - gunwale_mm / 2 >= least:  # a black gunwale line splits the deck and crew from the hull's side
        gunwale = _stroke(centre + up * (0.25 * beam - deck), gunwale_mm)
        return _Layer(hide, [crew.difference(gunwale)])
    return _Layer(hide, [crew])


def _wave(p: GreatwaveParams, view: _View, rng: np.random.Generator, line_art: bool, edge: np.ndarray,
          back: np.ndarray, foam: tuple[float, float] | None, depth: float, light: bool,
          back_depth: float = 0.0, halo: float = 0.0) -> _Layer:
    """A wave body under ``edge`` (closed by ``back``) with bands parallel to ``edge`` down to ``depth`` mm and
    to ``back`` down to ``back_depth`` mm, foam claws over the ``foam`` span of ``edge`` and its black halo (the
    body grown by ``halo`` mm and the claws, both grown by ``line_mm`` and a margin)."""
    deep = float(view([0.0, DEEP])[1])
    body = _body(edge, back, deep)
    stroke, line = p.stroke_mm, p.line_mm
    gap = line + BAND_MARGIN_MM
    foam_w = max(2.2 * stroke, FOAM_WIDTH * view.scale)
    claws = _claws(edge, foam, foam_w / 2, p, view, rng) if foam else []
    white: list[BaseGeometry] = list(claws)
    if line_art:
        white.append(_stroke(np.concatenate([edge, back]) if len(back) else edge, stroke))
        bands = _bands(body, edge, stroke + gap + stroke / 2, depth, (stroke, stroke), p, view, rng, (0.1, 0.3),
                       LINEART_BANDS)
    else:
        first = 0.0
        if foam:
            s = _arclength(edge)
            crest = _resample(edge, foam[0] * s[-1], foam[1] * s[-1])
            n = np.gradient(crest, axis=0)
            n = np.column_stack([n[:, 1], -n[:, 0]]) / np.hypot(n[:, 0], n[:, 1])[:, None]
            white.append(_stroke(crest - n * foam_w / 2, foam_w).intersection(body))
            first = foam_w + gap
        if light:  # a white cap along the edge, like Fuji's snow, over strips narrowing with the depth
            cap = FORE_CAP * view.scale
            white.append(body.intersection(LineString(edge).buffer(cap, quad_segs=8)))
            first = max(first, cap + gap)
            bands = _bands(body, edge, first + 1.1 * stroke, depth, (2.2 * stroke, stroke), p, view, rng, (0.15, 0.5))
        else:
            bands = _bands(body, edge, first + 0.6 * stroke, depth, (1.2 * stroke, stroke), p, view, rng, (0.08, 0.25))
    white += bands
    if back_depth:
        taken = shapely.union_all(white).buffer(gap)
        every = LINEART_BANDS if line_art else 1
        width = (stroke, stroke) if line_art else (1.2 * stroke, stroke)
        inner = _bands(body, back, 0.6 * stroke + (stroke + gap) * (every - 1), back_depth, width, p, view, rng,
                       (0.06, 0.2), every)
        white += [band.difference(taken) for band in inner]
    hide = shapely.union_all([body.buffer(halo), *claws]).buffer(gap)
    return _Layer(hide, white)


def _spray(p: GreatwaveParams, view: _View, rng: np.random.Generator, region: BaseGeometry, source: LineString,
           blocked: BaseGeometry) -> _Layer:
    """Dots dart-thrown into ``region``, thinning out away from ``source``, ``line_mm`` and a margin clear of
    each other and of ``blocked``."""
    least = least_stroke_mm(p) / 2 + 0.05
    x0, y0, x1, y1 = region.bounds
    xy = np.column_stack([rng.uniform(x0, x1, SPRAY_TRIES), rng.uniform(y0, y1, SPRAY_TRIES)])
    r = least * rng.uniform(*SPRAY_RADIUS, SPRAY_TRIES)
    shapely.prepare(region)
    shapely.prepare(blocked)
    pts = shapely.points(xy)
    near = np.exp(-shapely.distance(source, pts) / (SPRAY_FALL * view.scale)) > rng.random(SPRAY_TRIES)
    gap = p.line_mm + BAND_MARGIN_MM
    ok = near & shapely.contains(region, pts) & ~shapely.intersects(blocked, shapely.buffer(pts, r + gap))
    kept: list[int] = []
    for i in np.flatnonzero(ok):
        if all(np.hypot(*(xy[i] - xy[j])) >= r[i] + r[j] + gap for j in kept):
            kept.append(int(i))
    dots = [Point(xy[i]).buffer(r[i], quad_segs=6) for i in kept]
    halo = shapely.union_all([Point(xy[i]).buffer(r[i] + gap, quad_segs=6) for i in kept])
    return _Layer(halo, dots)


def _layers(p: GreatwaveParams, view: _View, rng: np.random.Generator) -> list[_Layer]:
    """The print's elements, back to front."""
    line_art = p.scene == "lineart"
    close_up = p.scene == "wave"
    layers = [_sky(p, view, line_art), _sea(p, view, rng, line_art), _cloud(p, view, line_art)]
    if not close_up:
        layers.append(_fuji(p, view, line_art))
        layers.append(_wave(p, view, rng, line_art, view.curve(RIGHT_EDGE), np.zeros((0, 2)), None,
                            RIGHT_BANDS * view.scale, light=False))  # its crest lies behind the boat
        layers.append(_boat(p, view, *BOATS[1], line_art))
    outer = view.curve(GREAT_OUTER)
    layers.append(_wave(p, view, rng, line_art, outer, view.curve(GREAT_INNER), GREAT_FOAM, GREAT_BANDS * view.scale,
                        light=False, back_depth=GREAT_FACE * view.scale, halo=GREAT_HALO * view.scale))
    if not close_up:
        layers.append(_boat(p, view, *BOATS[0], line_art))
        layers.append(_wave(p, view, rng, line_art, view.curve(FORE_EDGE), np.zeros((0, 2)), FORE_FOAM,
                            FORE_BANDS * view.scale, light=True))
        layers.append(_boat(p, view, *BOATS[2], line_art))
    # Spray falls from the lip into the hollow under the arch, clear of every element drawn in front of the sky.
    blocked = shapely.union_all([layer.hide for layer in layers[2:]])
    s = _arclength(outer)
    lip = LineString(_resample(outer, SPRAY_SOURCE * s[-1], s[-1]))
    layers.append(_spray(p, view, rng, ShapelyPolygon(view(SPRAY_REGION)), lip, blocked))
    return layers


def _bridge_necks(white: np.ndarray, radius_px: float) -> np.ndarray:
    """``white`` with every black neck narrower than ``2 * radius_px`` widened by a bridge (as in ``ocean``)."""
    rim = math.ceil(radius_px)  # bridges ending in the core at the raster edge stay inside the array
    joined = np.pad(ndimage.distance_transform_edt(~white) <= radius_px, rim)  # the white grown to the core's border
    join_black(joined, radius_px)
    return white & joined[rim:-rim, rim:-rim]


def _white_mask(white: np.ndarray, p: GreatwaveParams) -> np.ndarray:
    """Cleaned ``white``: wide enough, its black wide enough, neck-free and in one piece with the frame."""
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.min_feature_mm)
    white = _bridge_necks(~opening(~opening(white, gap_px), feature_px), feature_px)
    join_black(white, feature_px)
    return opening(white, gap_px)  # only turns white into black, so the black stays in one piece


def generate(params: GreatwaveParams) -> Pattern:
    """Build the great wave pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    view = _View(p)
    canvas = _Canvas(p, view.bounds)
    for layer in _layers(p, view, rng):
        canvas.paint(layer.hide, white=False)
        for geom in layer.white:
            canvas.paint(geom, white=True)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = [region.intersection(inner) for region in regions(_white_mask(canvas.white(), p), canvas.x, canvas.y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes: list[Polygon] = separate_holes(cut, radius, p.min_feature_mm)
    meta: dict[str, object] = {
        "scene": p.scene,
        "scale_mm": round(view.scale, 4),
        "stroke_mm": round(p.stroke_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "greatwave", meta)
