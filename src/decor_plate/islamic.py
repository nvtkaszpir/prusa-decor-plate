"""Islamic geometric strapwork: Hankin star patterns on four Archimedean tilings.

The motif follows Hankin's "polygons in contact" method (Kaplan 2005,
https://cs.uwaterloo.ca/~csk/publications/Papers/kaplan_2005.pdf), whose classic tilings
give the ``tiling`` variants, each with one large tile of width ``tile_mm`` on the sheet centre:

* ``octagons`` (4.8.8): octagons on a square lattice of period ``tile_mm``, squares between
  them; 8-pointed stars, default contact angle 67.5 degrees;
* ``hexagons`` (6.6.6): hexagons on a triangular lattice of period ``tile_mm``; interlaced
  6-pointed stars and hexagons, default 60 degrees;
* ``dodecagons`` (4.6.12): dodecagons on a triangular lattice of period ``tile_mm`` plus one
  edge, squares between neighbouring dodecagons, hexagons in the triangles; 12-pointed
  rosettes, default 70 degrees;
* ``squares`` (4.4.4.4): squares on a square lattice of period ``tile_mm``; 4-pointed stars
  and crosses, default 60 degrees.

The per-tiling default applies while ``contact_angle_deg`` keeps its default value. From every
tile edge midpoint two rays enter the tile at ``contact_angle`` to the edge; the ray
heading for a tile vertex meets its mirror image from the neighbouring edge on the
centre-vertex line. For a regular n-gon with apothem ``r`` that meeting point lies at

    s = r cos(theta) / cos(theta - pi / n)

from the tile centre, so each tile contributes one closed star ring alternating edge
midpoints and meeting points (an {8/3} star in each octagon for the classic 67.5 degrees).
Rings of adjacent tiles share their edge midpoints, where the rays cross straight on,
so the strap network is connected.

Why the contest rules hold:

* feature width: straps are the rings buffered by ``strap_mm / 2`` (>= min feature); where
  the opening drops the white region beyond a star valley, the black wedge left there is
  filleted with radius min_feature / 2 if it is sharper than ``ACUTE_CORNER_DEG``;
* gap width and connectivity: holes are the white regions between straps opened with a
  disk of radius >= min_gap / 2 (``geometry.strokes_to_holes``), disjoint and simply
  connected inside the solid inner rectangle;
* the opening only trims star tips and corners; if it would drop more than
  ``1 - MIN_KEPT_SHARE`` of the white area of one lattice period, the tile is too small
  for the straps and the minimum gap, and ``generate`` raises with a larger ``tile_mm``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import QUAD_SEGS, coords, fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern, Polygon

MIN_KEPT_SHARE = 0.7
"""Least share of the white area that must survive the min-gap opening for a tile size to be accepted."""

TILE_SEARCH_STEP = 1.1
"""Growth factor when searching a feasible ``tile_mm`` to suggest."""

SQUARE_APOTHEM = 1 / (2 * (1 + math.sqrt(2)))
"""Square apothem per lattice period: 4.8.8 squares have the octagon edge length ``tile / (1 + sqrt 2)``."""

ACUTE_CORNER_DEG = 80.0
"""Black corners sharper than this (star valleys whose neighbouring white region was too narrow to keep) get filleted."""

WELD_MM = 1e-6
"""Overlap that welds a fillet to its hole despite floating-point slivers."""

Tiling = Literal["octagons", "hexagons", "dodecagons", "squares"]

DEFAULT_CONTACT_ANGLE_DEG = 67.5
"""Default of ``contact_angle_deg``; it stands for the per-tiling angle in ``TILING_CONTACT_ANGLE_DEG``."""

TILING_CONTACT_ANGLE_DEG: dict[str, float] = {"octagons": 67.5, "hexagons": 60.0, "dodecagons": 70.0, "squares": 60.0}
"""Classic contact angle of each tiling, used while ``contact_angle_deg`` keeps its default."""

Tiles = tuple[np.ndarray, int, float, float]
"""Tile centres (N, 2), number of sides, apothem and direction of the first edge normal."""


@dataclass(frozen=True)
class IslamicParams:
    # base tiling: octagons (4.8.8, 8-point stars) | hexagons (6.6.6, 6-point stars) | dodecagons (4.6.12, 12-point rosettes) | squares (4.4.4.4, 4-point stars and crosses)
    tiling: Tiling = "octagons"
    # width across flats of the largest tile (the lattice period except for dodecagons)
    tile_mm: float = 30.0
    # width of the black straps
    strap_mm: float = 2.0
    # Hankin contact angle between each ray and its tile edge, in degrees (0, 90); the default picks the tiling's classic angle
    contact_angle_deg: float = DEFAULT_CONTACT_ANGLE_DEG
    # fillet radius of the hole corners (at least half the minimum gap is used)
    corner_mm: float = 0.8
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def contact_angle(p: IslamicParams) -> float:
    """The contact angle in degrees: the tiling's classic angle while ``contact_angle_deg`` keeps its default."""
    if p.contact_angle_deg == DEFAULT_CONTACT_ANGLE_DEG:
        return TILING_CONTACT_ANGLE_DEG[p.tiling]
    return p.contact_angle_deg


def _period(p: IslamicParams) -> float:
    """Lattice period: the largest tile's width, plus one edge for 4.6.12 where squares separate the dodecagons."""
    if p.tiling == "dodecagons":
        return p.tile_mm * (1 + math.tan(math.pi / 12))
    return p.tile_mm


def _hankin_rings(centres: np.ndarray, sides: int, apothem: float, phase: float, theta: float) -> np.ndarray:
    """(N, 2 * sides, 2) star rings: edge midpoints alternating with the meeting points of their rays.

    ``phase`` is the direction of the first edge normal; meeting points lie on the vertex directions.
    """
    alpha = math.pi / sides
    meet = apothem * math.cos(theta) / math.cos(theta - alpha)
    steps = np.arange(2 * sides)
    angles = phase + alpha * steps
    radii = np.where(steps % 2 == 0, apothem, meet)
    ring = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    return centres[:, None, :] + ring[None, :, :]


def _square_lattice(cx: float, cy: float, reach: int, period: float) -> np.ndarray:
    """Square lattice of ``period`` with ``reach`` points on each side of the centre."""
    steps = np.arange(-reach, reach + 1, dtype=float) * period
    gx, gy = np.meshgrid(steps + cx, steps + cy)
    return np.column_stack([gx.ravel(), gy.ravel()])


def _triangular_lattice(cx: float, cy: float, reach: int, period: float) -> np.ndarray:
    """Lattice ``i (1, 0) + j (1/2, sqrt 3 / 2)`` scaled by ``period`` within ``(reach + 1/2)`` periods of the centre."""
    n = 2 * reach + 2
    i, j = np.meshgrid(np.arange(-n, n + 1, dtype=float), np.arange(-n, n + 1, dtype=float))
    x, y = (i + j / 2).ravel() * period, j.ravel() * (period * math.sqrt(3) / 2)
    keep = (np.abs(x) <= (reach + 0.5) * period) & (np.abs(y) <= (reach + 0.5) * period)
    return np.column_stack([x[keep] + cx, y[keep] + cy])


def _tiles(cx: float, cy: float, reach: int, p: IslamicParams) -> list[Tiles]:
    """The tiles of ``p.tiling`` within about ``reach`` lattice periods of the large tile centred on ``(cx, cy)``."""
    big = p.tile_mm / 2
    if p.tiling == "octagons":
        octagons = _square_lattice(cx, cy, reach, p.tile_mm)
        return [(octagons, 8, big, 0.0), (octagons + p.tile_mm / 2, 4, p.tile_mm * SQUARE_APOTHEM, math.pi / 4)]
    if p.tiling == "squares":
        return [(_square_lattice(cx, cy, reach, p.tile_mm), 4, big, 0.0)]
    if p.tiling == "hexagons":
        return [(_triangular_lattice(cx, cy, reach, p.tile_mm), 6, big, 0.0)]
    # 4.6.12: dodecagons on a triangular lattice, squares between neighbouring dodecagons, hexagons in the triangles.
    edge = 2 * big * math.tan(math.pi / 12)
    period = _period(p)
    dodecagons = _triangular_lattice(cx, cy, reach, period)
    a1, a2 = np.array([period, 0.0]), np.array([period / 2, period * math.sqrt(3) / 2])
    tiles: list[Tiles] = [(dodecagons, 12, big, 0.0)]
    tiles += [(dodecagons + k * (a1 + a2) / 3, 6, edge * math.sqrt(3) / 2, math.pi / 6) for k in (1, 2)]
    tiles += [(dodecagons + offset / 2, 4, edge / 2, phase) for offset, phase in ((a1, 0.0), (a2, math.pi / 3), (a1 + a2, math.pi / 6))]
    return tiles


def _network(cx: float, cy: float, reach: int, p: IslamicParams) -> BaseGeometry:
    """Buffered star rings of the tiles about ``reach`` lattice periods around the large tile at ``(cx, cy)``."""
    theta = math.radians(contact_angle(p))
    rings = np.concatenate(
        [shapely.linearrings(_hankin_rings(centres, sides, apothem, phase, theta)) for centres, sides, apothem, phase in _tiles(cx, cy, reach, p)]
    )
    return shapely.union_all(shapely.buffer(rings, p.strap_mm / 2, join_style="mitre"))


def straps(p: IslamicParams) -> BaseGeometry:
    """The black strap network clipped to the area inside the frame, lattice centred on the sheet."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    reach = math.ceil(max(x1 - x0, y1 - y0) / 2 / _period(p)) + 1
    return _network(p.width_mm / 2, p.height_mm / 2, reach, p).intersection(inner)


def _kept_share(p: IslamicParams) -> float:
    """Share of the white area of one lattice period (around the large tile) that survives the min-gap opening.

    The opening is local, so white regions are opened on a two-period patch that holds every
    region reaching into the central period whole.
    """
    period = _period(p)
    half = period / 2
    network = _network(0.0, 0.0, 1, p)
    cell = shapely.box(-half, -half, half, half)
    white = cell.difference(network).area
    if white == 0:
        return 0.0
    patch = shapely.box(-period, -period, period, period)
    holes = strokes_to_holes(network, patch, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    kept = shapely.union_all([ShapelyPolygon(h) for h in holes]).intersection(cell).area
    return kept / white


def _validate(p: IslamicParams) -> None:
    if p.tile_mm <= 0:
        raise ValueError(f"tile_mm must be > 0, got {p.tile_mm}")
    if p.strap_mm < p.min_feature_mm:
        raise ValueError(f"strap_mm {p.strap_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm")
    if not 0 < p.contact_angle_deg < 90:
        raise ValueError(f"contact_angle_deg must be between 0 and 90 (exclusive), got {p.contact_angle_deg:g}")
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm}")
    kept = _kept_share(p)
    if kept < MIN_KEPT_SHARE:
        tile = p.tile_mm * TILE_SEARCH_STEP
        while _kept_share(replace(p, tile_mm=tile)) < MIN_KEPT_SHARE:
            tile *= TILE_SEARCH_STEP
        raise ValueError(
            f"tile_mm {p.tile_mm:g} is too small for {p.strap_mm:g} mm straps: holes narrower than min_gap"
            f" {p.min_gap_mm:g} mm would drop {1 - kept:.0%} of the white area (at most {1 - MIN_KEPT_SHARE:.0%});"
            f" use tile_mm >= {math.ceil(tile * 2) / 2:g}"
        )


def _fillet_acute_valleys(holes: list[Polygon], min_feature_mm: float) -> list[Polygon]:
    """Fill the hole valleys that leave a black wedge sharper than ``ACUTE_CORNER_DEG`` with a fillet of radius ``min_feature / 2``.

    A closing by that radius fills every valley; only fillets larger than the one of an
    ``ACUTE_CORNER_DEG`` corner are kept, so obtuse valleys stay sharp.
    """
    r = min_feature_mm / 2
    half = math.radians(ACUTE_CORNER_DEG) / 2
    least_fillet = r * r * (1 / math.tan(half) - (math.pi / 2 - half))
    filleted: list[Polygon] = []
    for ring in holes:
        hole = ShapelyPolygon(ring)
        closed = hole.buffer(r, quad_segs=QUAD_SEGS).buffer(-r, quad_segs=QUAD_SEGS)
        fillets = [part for part in shapely.get_parts(closed.difference(hole)) if part.area > least_fillet]
        if fillets:
            # Fillets meet the hole along its edges; the tiny overlap keeps the union one polygon.
            ring = coords(shapely.union_all([hole, *shapely.buffer(fillets, WELD_MM)]).intersection(closed))
        filleted.append(ring)
    return filleted


def generate(params: IslamicParams) -> Pattern:
    """Build the star strapwork of ``params.tiling``; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(straps(p), inner, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    holes = _fillet_acute_valleys(holes, p.min_feature_mm)
    meta: dict[str, object] = {
        "tiling": p.tiling,
        "tile_mm": round(p.tile_mm, 4),
        "strap_mm": round(p.strap_mm, 4),
        "contact_angle_deg": round(contact_angle(p), 4),
        "corner_mm": round(p.corner_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "islamic", meta)
