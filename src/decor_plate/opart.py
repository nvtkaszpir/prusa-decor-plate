"""Op-art illusions: generic black-and-white figures that make a flat stencil look curved or moving.

Generic constructions of classic op-art and perception-science figures, never copies of a specific
artwork (references: https://en.wikipedia.org/wiki/Op_art,
https://op-art.co.uk/victor-vasarely (the bulging grids of Vasarely's *Vega* series, 1957-),
https://michaelbach.de/ot/ang-cafewall and https://mathworld.wolfram.com/CafeWallIllusion.html
(Gregory & Heard 1979: alternate rows of tiles offset by half a tile, separated by mortar lines;
with dark mortar it is also called the Münsterberg illusion)).

``effect`` picks the figure; ``unit_mm`` is its base cell/pitch and ``line_mm`` its black line width:

* ``bulge_grid`` - a checkerboard of ``unit`` squares pushed through a radial lens: a disk around the
  sheet centre is magnified (``r -> r (1 + a (1 - (r/R)^2))``, a monotone map of the disk onto
  itself) so the board seems to swell out of the sheet.  White squares are full mapped cells
  minus everything within ``line`` of the diagonal white neighbours they touch, so the corners
  are bridged by black while black and white squares keep equal size.
* ``vortex_squares`` - nested squares, each turned ``VORTEX_TWIST_DEG`` further than the one inside
  it and grown so the inner square's corners stay ``unit / 2`` inside it; the bands between them
  alternate black and white and pinch at those corners, where each white band is cut by four
  ``line`` bridges that line up into four spiral arms.
* ``tunnel`` - a polar checkerboard on rings in geometric progression (log-polar, so every cell is
  roughly square): cells grow towards the edge like a tunnel seen from inside, around a black core
  (``TUNNEL_CORE`` of the inner half-side) at the vanishing point; the even spoke count makes the
  innermost cells about ``unit`` wide.  Corners are bridged as in ``bulge_grid``.
* ``shifted_rows`` - the café-wall (Münsterberg) illusion: rows of alternating white and black
  square tiles of ``CAFE_TILE_UNITS`` units, every other row shifted by half a tile, rows separated
  by ``line`` black mortar.  The parallel mortar lines seem to tilt into wedges.
* ``spheres`` - a regular grid of round dots with five spherical bulges (one central, four around
  it) made by the same lens; over a bulge the dots grow, move apart and flatten into ellipses
  along the rim.  A dot is a grid circle of ``DOT_FILL`` units mapped through the lens and clipped
  to its mapped cell inset by ``line / 2``.

Why the contest rules hold:

* feature width: insetting and corner cuts happen in sheet space, after the lens: lined holes
  (dots, tiles) lie inside their own cell inset by ``line / 2``; a checkerboard hole keeps
  ``line`` away from every other white cell within reach; vortex white bands are separated by
  black bands >= ``unit / 2`` and split by ``line`` bridges.  The narrowest cell (``unit`` squeezed
  by a lens rim, half a unit for vortex bands) is checked to leave >= ``line`` of black;
* gap width: every hole is opened with a disk of radius >= min_gap / 2, which drops slivers, and
  pieces of one shape split by the opening (or bridges) are kept >= min_feature apart;
* connectivity: holes are disjoint, simply connected and inside the solid inner rectangle, so the
  material stays one region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Effect = Literal["bulge_grid", "vortex_squares", "tunnel", "shifted_rows", "spheres"]

LENS_STRENGTH = 0.3
"""Lens magnification at its centre minus one; the radial scale at its rim is ``1 - 2 * LENS_STRENGTH``."""

BULGE_RADIUS = 0.48
"""``bulge_grid`` lens radius as a fraction of the smaller inner side."""

SPHERE_RADII = (0.28, 0.15)
"""``spheres`` radii of the central and the four outer bulges, as fractions of the smaller inner side."""

SPHERE_OFFSET = 0.32
"""``spheres`` outer bulge centres sit this fraction of the inner width/height from the centre."""

DOT_FILL = 0.7
"""``spheres`` dot diameter in units, before the lens."""

VORTEX_TWIST_DEG = 6.0
"""Rotation between neighbouring ``vortex_squares`` squares."""

CAFE_TILE_UNITS = 2.0
"""``shifted_rows`` tile side in units (mortar included)."""

TUNNEL_CORE = 0.25
"""``tunnel`` black core radius as a fraction of half the smaller inner side."""

TUNNEL_MIN_SPOKES = 8
"""Fewest ``tunnel`` spokes (cells per ring; always even, so the checkerboard closes around the circle)."""

SEGMENTS_PER_UNIT = 8
"""Polyline segments per ``unit`` of cell edge before mapping, so lensed edges curve smoothly."""

Lens = tuple[float, float, float]
"""``(cx, cy, radius)`` of a lens disk."""

NARROWEST_CELL = {
    "bulge_grid": 1 - 2 * LENS_STRENGTH,
    "vortex_squares": 0.5,
    "tunnel": 1.0,
    "shifted_rows": CAFE_TILE_UNITS,
    "spheres": 1 - 2 * LENS_STRENGTH,
}
"""Narrowest cell (lens rim, vortex band at a corner, tile) per effect, in units."""

LINED = frozenset({"shifted_rows", "spheres"})
"""Effects whose holes are cells inset by ``line / 2`` (the others alternate black and white cells)."""


@dataclass(frozen=True)
class OpartParams:
    effect: Effect = "bulge_grid"  # illusion: lensed checkerboard, twisted squares, polar tunnel, café wall or bulging dot grid
    unit_mm: float = 10.0  # base cell / tile / outline pitch of the figure
    line_mm: float = 1.8  # black line, mortar and bridge width
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _validate(p: OpartParams, bounds: tuple[float, float, float, float]) -> None:
    if p.effect not in get_args(Effect):
        raise ValueError(f"unknown effect {p.effect!r}; use one of {', '.join(get_args(Effect))}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    # Lined cells must hold a white gap inside the line; alternating cells must each be a line and a gap wide.
    radius = fillet_radius(0.0, p.min_gap_mm)
    need = p.line_mm + 2 * radius if p.effect in LINED else max(p.line_mm, 2 * radius)
    if p.effect == "tunnel":
        core, spokes = _tunnel_layout(bounds, p.unit_mm)
        chord = 2 * core * math.sin(math.pi / spokes)
        if chord < need:
            raise ValueError(
                f"tunnel core of {core:.4g} mm leaves {chord:.4g} mm inner cells, too thin for {p.line_mm:g} mm"
                f" lines and min_gap {p.min_gap_mm:g} mm; use a larger sheet or unit_mm"
            )
        return
    min_unit = need / NARROWEST_CELL[p.effect]
    if p.unit_mm < min_unit:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} makes the narrowest {p.effect} cells too thin for {p.line_mm:g} mm lines"
            f" and min_gap {p.min_gap_mm:g} mm; use unit_mm >= {_round_up(min_unit):g}"
        )


def _lensed(xy: np.ndarray, lenses: tuple[Lens, ...]) -> np.ndarray:
    """Points ``xy`` (N, 2) magnified by every lens; each maps its disk onto itself, outside is unchanged."""
    out = xy.copy()
    for cx, cy, radius in lenses:
        d = xy - (cx, cy)
        t2 = (d**2).sum(axis=1) / radius**2
        inside = t2 < 1
        out[inside] = (cx, cy) + d[inside] * (1 + LENS_STRENGTH * (1 - t2[inside]))[:, None]
    return out


def _grid_squares(bounds: tuple[float, float, float, float], unit: float) -> list[tuple[int, int, ShapelyPolygon]]:
    """``(i, j, square)``: unit squares covering the inner rectangle, on a grid with a vertex at its centre."""
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ni, nj = math.ceil((x1 - x0) / 2 / unit), math.ceil((y1 - y0) / 2 / unit)
    return [
        (i, j, shapely.box(cx + i * unit, cy + j * unit, cx + (i + 1) * unit, cy + (j + 1) * unit))
        for j in range(-nj, nj)
        for i in range(-ni, ni)
    ]


def _mapped(geom: BaseGeometry, unit: float, lenses: tuple[Lens, ...]) -> BaseGeometry:
    """``geom`` with its edges subdivided, mapped through ``lenses``.

    The lenses map their disks onto themselves, so shapes covering the inner rectangle still cover it.
    """
    return shapely.transform(shapely.segmentize(geom, unit / SEGMENTS_PER_UNIT), lambda xy: _lensed(xy, lenses))


def _checker(cells: list[BaseGeometry], line: float) -> list[BaseGeometry]:
    """White checkerboard cells, each minus everything within ``line`` of the white cells it touches at a corner."""
    tree = shapely.STRtree(cells)
    left, right = tree.query(cells, predicate="dwithin", distance=line)
    shapes = []
    for k, cell in enumerate(cells):
        touching = [cells[j] for j in right[(left == k) & (right != k)]]
        shapes.append(cell.difference(shapely.union_all(touching).buffer(line)) if touching else cell)
    return shapes


def _bulge_grid(p: OpartParams, bounds: tuple[float, float, float, float]) -> list[BaseGeometry]:
    x0, y0, x1, y1 = bounds
    lens = ((x0 + x1) / 2, (y0 + y1) / 2, BULGE_RADIUS * min(x1 - x0, y1 - y0))
    white = [_mapped(square, p.unit_mm, (lens,)) for i, j, square in _grid_squares(bounds, p.unit_mm) if (i + j) % 2 == 0]
    return _checker(white, p.line_mm)


def _sphere_lenses(bounds: tuple[float, float, float, float]) -> tuple[Lens, ...]:
    x0, y0, x1, y1 = bounds
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, min(x1 - x0, y1 - y0)
    big, small = (f * side for f in SPHERE_RADII)
    dx, dy = SPHERE_OFFSET * (x1 - x0), SPHERE_OFFSET * (y1 - y0)
    return ((cx, cy, big), *((cx + sx * dx, cy + sy * dy, small) for sx in (-1, 1) for sy in (-1, 1)))


def _spheres(p: OpartParams, bounds: tuple[float, float, float, float]) -> list[BaseGeometry]:
    """Grid dots of ``DOT_FILL`` units mapped through the bulges, each kept inside its mapped cell inset by ``line / 2``."""
    lenses, u = _sphere_lenses(bounds), p.unit_mm
    dots = []
    for _, _, square in _grid_squares(bounds, u):
        circle = square.centroid.buffer(DOT_FILL * u / 2, quad_segs=SEGMENTS_PER_UNIT)
        cell = _mapped(square, u, lenses).buffer(-p.line_mm / 2, join_style="mitre")
        dots.append(_mapped(circle, u, lenses).intersection(cell))
    return dots


def _square(half: float, angle: float) -> ShapelyPolygon:
    """Square of half-size ``half`` centred on the origin, turned by ``angle`` radians."""
    phis = angle + np.pi / 4 + np.arange(4) * np.pi / 2
    r = half * math.sqrt(2)
    return ShapelyPolygon(np.column_stack([r * np.cos(phis), r * np.sin(phis)]))


def _vortex_squares(p: OpartParams, bounds: tuple[float, float, float, float]) -> list[BaseGeometry]:
    """White centre square plus every second band between nested squares, bridged at its narrowest points.

    Square ``k`` has half-size ``h_k`` and angle ``k * twist``, with ``h_{k+1} = h_k (cos twist + sin twist) + unit / 2``:
    the turned square ``k`` fits inside square ``k + 1`` with its corners ``unit / 2`` from the edges.
    Bands alternate black and white; a white band is cut by ``line`` bridges at square ``k``'s corners.
    """
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    reach = math.hypot(x1 - x0, y1 - y0) / 2
    twist = math.radians(VORTEX_TWIST_DEG)
    grow = math.cos(twist) + math.sin(twist)
    half = p.unit_mm / 4
    shapes: list[BaseGeometry] = [_square(half, 0.0)]
    k = 0
    while half < reach:  # square k does not yet cover the inner rectangle
        inner_half, half = half, half * grow + p.unit_mm / 2
        if k % 2:
            band = _square(half, (k + 1) * twist).difference(_square(inner_half, k * twist))
            corners = k * twist + np.pi / 4 + np.arange(4) * np.pi / 2
            rays = shapely.MultiLineString([[(0, 0), (2 * reach * math.cos(a), 2 * reach * math.sin(a))] for a in corners])
            shapes.append(band.difference(rays.buffer(p.line_mm / 2, cap_style="flat")))
        k += 1
    return [affinity.translate(s, cx, cy) for s in shapes]


def _tunnel_layout(bounds: tuple[float, float, float, float], unit: float) -> tuple[float, int]:
    """``(core radius, spokes)``: the core is ``TUNNEL_CORE`` of the inner half-side, cells there ~``unit``."""
    x0, y0, x1, y1 = bounds
    core = TUNNEL_CORE * min(x1 - x0, y1 - y0) / 2
    return core, max(TUNNEL_MIN_SPOKES, 2 * round(math.pi * core / unit))


def _tunnel(p: OpartParams, bounds: tuple[float, float, float, float]) -> list[BaseGeometry]:
    """Checkerboard of polar cells: an even number of spokes, ring radii ``core * (1 + 2 pi / spokes)^i``."""
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    reach = math.hypot(x1 - x0, y1 - y0) / 2
    radius, spokes = _tunnel_layout(bounds, p.unit_mm)
    step = 2 * math.pi / spokes
    shapes: list[BaseGeometry] = []
    ring = 0
    while radius < reach:
        outer = radius * (1 + step)
        samples = max(2, math.ceil(outer * step / (p.unit_mm / SEGMENTS_PER_UNIT)))
        for s in range(ring % 2, spokes, 2):
            phis = np.linspace(s * step, (s + 1) * step, samples + 1)
            arc = np.column_stack([np.cos(phis), np.sin(phis)])
            ring_xy = np.vstack([outer * arc, radius * arc[::-1]]) + (cx, cy)
            shapes.append(ShapelyPolygon(ring_xy))
        radius, ring = outer, ring + 1
    return _checker(shapes, p.line_mm)


def _shifted_rows(p: OpartParams, bounds: tuple[float, float, float, float]) -> list[BaseGeometry]:
    """White tiles of a café wall: square tiles, every second row shifted by half a tile, ``line`` mortar."""
    x0, y0, x1, y1 = bounds
    cx, cy, tile = (x0 + x1) / 2, (y0 + y1) / 2, CAFE_TILE_UNITS * p.unit_mm
    ni, nj = math.ceil((x1 - x0) / 4 / tile) + 1, math.ceil((y1 - y0) / 2 / tile)
    shapes: list[BaseGeometry] = []
    for j in range(-nj, nj):
        shift = (j % 2) * tile / 2
        top, bottom = cy + j * tile + p.line_mm / 2, cy + (j + 1) * tile - p.line_mm / 2
        for i in range(-ni, ni):
            left = cx + 2 * i * tile + shift - 3 * tile / 4  # rows mirror each other about the centre line
            shapes.append(shapely.box(left, top, left + tile, bottom))
    return shapes


BUILDERS = {
    "bulge_grid": _bulge_grid,
    "vortex_squares": _vortex_squares,
    "tunnel": _tunnel,
    "shifted_rows": _shifted_rows,
    "spheres": _spheres,
}


def generate(params: OpartParams) -> Pattern:
    """Build the op-art pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    _validate(p, bounds)
    inner = shapely.box(*bounds)
    shapes = [s.intersection(inner) for s in BUILDERS[p.effect](p, bounds)]
    holes: list[Polygon] = open_holes(
        [s for s in shapes if not s.is_empty],
        inset_mm=0.0,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    meta: dict[str, object] = {
        "effect": p.effect,
        "unit_mm": round(p.unit_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "opart", meta)
