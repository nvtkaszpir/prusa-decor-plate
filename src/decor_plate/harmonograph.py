"""Harmonograph pattern: classic parametric curves drawn as black strokes, tiled into one network.

Each lattice site carries one motif, scaled ``OVERLAP`` times larger than its share of the
lattice so neighbouring motifs cross each other; motifs at the edge are clipped by the inner
rectangle and run into the frame. Any stroke piece left unconnected (a clipped stub, an inner
loop) is joined to the network by a short straight bridge, so the black material is one region.
The white faces between the strokes become holes opened to the minimum gap; if the opening has
to fill too much of the white (curves too dense for the motif size), ``ValueError`` asks for a
larger ``size_mm``. A seeded per-motif jitter (phase or rotation) keeps neighbours from being
identical copies.

Curves (all normalised to the unit square before scaling):

- ``lissajous``: ``x = sin(a t + d), y = sin(b t)`` with ``a:b = 3:2`` - the figures traced by
  Lissajous' tuning-fork mirrors (https://en.wikipedia.org/wiki/Lissajous_curve); square lattice;
- ``rose``: Grandi's rhodonea ``r = cos(k theta)`` with ``k = 4`` (eight petals)
  (https://en.wikipedia.org/wiki/Rose_(mathematics)); hexagonal lattice;
- ``harmonograph``: two damped pendulums per axis, ``x = sum A sin(f t + p) exp(-d t)``, with
  frequencies slightly detuned from 2:3 so the figure slowly precesses as it decays to half size, after Paul Bourke
  (https://paulbourke.net/geometry/harmonograph) and Wikipedia
  (https://en.wikipedia.org/wiki/Harmonograph); square lattice;
- ``superformula``: Gielis' superformula ``r = (|cos(m phi / 4) / a|^n2 + |sin(m phi / 4) / b|^n3)^(-1 / n1)``
  (J. Gielis, "A generic geometric transformation that unifies a wide range of natural and abstract
  shapes", Am. J. Bot. 90(3), 2003, https://doi.org/10.3732/ajb.90.3.333) as a concave six-pointed
  star (``m = 6, n1 = n2 = n3 = 0.5``) with a nested half-size copy turned by 30 degrees; hexagonal lattice;
- ``butterfly``: Temple Fay's butterfly ``r = e^sin(theta) - 2 cos(4 theta) + sin^5((2 theta - pi) / 24)``
  (T. H. Fay, "The Butterfly Curve", Amer. Math. Monthly 96(5), 1989,
  https://doi.org/10.1080/00029890.1989.11972217; https://mathworld.wolfram.com/ButterflyCurve.html),
  drawn over one ``4 pi`` lobe pair; hexagonal lattice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely import LineString, MultiLineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Curve = Literal["lissajous", "rose", "harmonograph", "superformula", "butterfly"]
HEX_CURVES: frozenset[str] = frozenset({"rose", "superformula", "butterfly"})
OVERLAP = 1.2
"""Motif half-extent as a multiple of half the lattice period, so neighbours cross."""
MIN_WHITE_KEPT = 0.6
"""Fraction of the white between strokes that must survive the gap opening."""
JITTER = 0.35
"""Per-motif phase / rotation jitter amplitude (radians)."""

FRAME_OVERLAP_MM = 1e-3
"""The frame band reaches this far into the inner rectangle so clipped strokes merge with it."""

Points = np.ndarray


@dataclass(frozen=True)
class HarmonographParams:
    curve: Curve = "lissajous"  # lissajous | rose | harmonograph | superformula | butterfly
    size_mm: float = 60.0  # motif size / lattice period
    line_mm: float = 1.6  # black stroke width
    seed: int = 0  # per-motif phase / rotation jitter
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _lissajous(jitter: float) -> list[Points]:
    t = np.linspace(0.0, 2 * math.pi, 721)
    return [np.column_stack((np.sin(3 * t + math.pi / 2 + jitter), np.sin(2 * t)))]


def _rose(jitter: float) -> list[Points]:
    theta = np.linspace(0.0, 2 * math.pi, 1441) + jitter
    r = np.cos(4 * theta)
    return [np.column_stack((r * np.cos(theta), r * np.sin(theta)))]


def _harmonograph(jitter: float) -> list[Points]:
    t = np.linspace(0.0, 8 * math.pi, 4001)
    decay = np.exp(-0.0276 * t)  # amplitude halves over the drawing
    x = (np.sin(2 * t + jitter) + 0.5 * np.sin(3.03 * t + math.pi / 2)) * decay
    y = (np.sin(3 * t) + 0.5 * np.sin(2.02 * t + jitter)) * decay
    return [np.column_stack((x, y))]


def superformula(phi: Points, m: float, n1: float, n2: float, n3: float, a: float = 1.0, b: float = 1.0) -> Points:
    """Gielis superformula radius ``r(phi)``."""
    q = m * phi / 4
    return (np.abs(np.cos(q) / a) ** n2 + np.abs(np.sin(q) / b) ** n3) ** (-1 / n1)


def _superformula(jitter: float) -> list[Points]:
    phi = np.linspace(0.0, 2 * math.pi, 1441)
    r = superformula(phi, 6, 0.5, 0.5, 0.5)
    outer = np.column_stack((r * np.cos(phi + jitter), r * np.sin(phi + jitter)))
    inner = 0.5 * np.column_stack((r * np.cos(phi + jitter + math.pi / 6), r * np.sin(phi + jitter + math.pi / 6)))
    return [outer, inner]


def butterfly_radius(theta: Points) -> Points:
    """Fay's butterfly polar radius."""
    return np.exp(np.sin(theta)) - 2 * np.cos(4 * theta) + np.sin((2 * theta - math.pi) / 24) ** 5


def _butterfly(jitter: float) -> list[Points]:
    theta = np.linspace(0.0, 4 * math.pi, 2401)
    r = butterfly_radius(theta)
    pts = np.column_stack((r * np.cos(theta), -r * np.sin(theta)))  # y down: wings point up
    c, s = math.cos(jitter / 3), math.sin(jitter / 3)
    return [pts @ np.array([[c, s], [-s, c]])]


CURVES = {
    "lissajous": _lissajous,
    "rose": _rose,
    "harmonograph": _harmonograph,
    "superformula": _superformula,
    "butterfly": _butterfly,
}


def motif(curve: Curve, jitter: float) -> list[Points]:
    """Polylines of one motif, centred on its bounding box and scaled into ``[-1, 1]^2``."""
    lines = CURVES[curve](jitter)
    stacked = np.vstack(lines)
    lo, hi = stacked.min(axis=0), stacked.max(axis=0)
    centre, half = (lo + hi) / 2, float((hi - lo).max()) / 2
    return [(line - centre) / half for line in lines]


def lattice(curve: Curve, size_mm: float, bounds: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    """Motif centres covering ``bounds`` plus one motif reach beyond, centred on the inner rectangle."""
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hexagonal = curve in HEX_CURVES
    dy = size_mm * math.sqrt(3) / 2 if hexagonal else size_mm
    reach = OVERLAP * size_mm / 2
    nx = math.ceil(((x1 - x0) / 2 + reach) / size_mm) + 1
    ny = math.ceil(((y1 - y0) / 2 + reach) / dy) + 1
    centres = []
    for j in range(-ny, ny + 1):
        shift = size_mm / 2 if hexagonal and j % 2 else 0.0
        for i in range(-nx, nx + 1):
            x, y = cx + i * size_mm + shift, cy + j * dy
            if x0 - reach < x < x1 + reach and y0 - reach < y < y1 + reach:
                centres.append((x, y))
    return centres


def connect(strokes: BaseGeometry, frame: BaseGeometry, line_mm: float) -> BaseGeometry:
    """Join every stroke piece to the frame-anchored network with straight bridges, nearest first."""
    pieces = [p for p in shapely.get_parts(shapely.union(strokes, frame)) if isinstance(p, ShapelyPolygon)]
    main_index = max(range(len(pieces)), key=lambda i: pieces[i].intersection(frame).area)
    main = pieces.pop(main_index)
    bridges: list[BaseGeometry] = []
    while pieces:
        dist = [main.distance(p) for p in pieces]
        k = int(np.argmin(dist))
        piece = pieces.pop(k)
        bridge = shapely.shortest_line(piece, main).buffer(line_mm / 2, cap_style="round")
        bridges.append(bridge)
        main = shapely.union_all([main, piece, bridge])
    return shapely.union_all([strokes, *bridges])


def generate(params: HarmonographParams) -> Pattern:
    if params.line_mm < params.min_feature_mm:
        raise ValueError(f"line_mm {params.line_mm:g} is below min feature {params.min_feature_mm:g} mm")
    if params.size_mm < 10 * params.line_mm:
        raise ValueError(f"size_mm {params.size_mm:g} must be at least 10 x line_mm ({10 * params.line_mm:g} mm)")
    bounds = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    rng = np.random.default_rng(params.seed)
    scale = OVERLAP * params.size_mm / 2
    centres = lattice(params.curve, params.size_mm, bounds)
    lines = [
        LineString(line * scale + centre)
        for centre in centres
        for line in motif(params.curve, float(rng.uniform(-JITTER, JITTER)))
    ]
    strokes = MultiLineString(lines).buffer(params.line_mm / 2).intersection(inner)
    frame = inner.buffer(params.line_mm, join_style="mitre").difference(inner.buffer(-FRAME_OVERLAP_MM))
    network = connect(strokes, frame, params.line_mm).intersection(inner)
    holes = strokes_to_holes(
        network, inner, radius_mm=fillet_radius(0, params.min_gap_mm), min_feature_mm=params.min_feature_mm
    )
    white = inner.area - network.area
    kept = sum(ShapelyPolygon(h).area for h in holes)
    if kept < MIN_WHITE_KEPT * white:
        raise ValueError(
            f"{params.curve} curves are too dense at size_mm {params.size_mm:g}: only {kept / white:.0%} of the "
            f"white survives the {params.min_gap_mm:g} mm gap rule; use a bigger size_mm or thinner line_mm"
        )
    meta: dict[str, object] = {
        "curve": params.curve,
        "size_mm": round(params.size_mm, 4),
        "line_mm": round(params.line_mm, 4),
        "seed": params.seed,
        "motifs": len(centres),
        "white_kept": round(kept / white, 4),
    }
    return hole_pattern(params.width_mm, params.height_mm, params.frame_mm, holes, "harmonograph", meta)
