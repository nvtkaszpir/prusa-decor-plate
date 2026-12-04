"""Breeze block: a mid-century screen wall of square pierced concrete blocks laid in a mortar grid.

Decorative concrete screen blocks ("breeze blocks") spread from the 1950s Sun Belt modernism, made
famous by Edward Durell Stone's 1959 U.S. Embassy in New Delhi; each block is a square cast with
through-openings, and stacked blocks join into larger lattices of circles, flowers, diamonds and waves.
See https://retrorenovation.com/2010/04/26/where-to-buy-decorative-concrete-screen-blocks/ ,
https://la.curbed.com/2018/2/13/16936656/palm-springs-midcentury-breeze-blocks-photos and
https://dnrhistoric.illinois.gov/content/dam/soi/en/web/dnrhistoric/preserve/mid-century/documents/grille-is-gone-rise-and-fall-of-screen-block.pdf
(Rubano, "The Grille Is Gone: The Rise and Fall of Screen Block"). Only generic geometric piercings
are drawn here, no reproduction of a specific manufacturer's design.

Blocks are ``block_mm`` squares on a stack-bond grid of pitch ``block_mm + mortar_mm`` with a block
centred on the sheet. Each block is pierced by one design (``block``):

* ``circle_square`` - a round opening inscribed in the square plus the four corner openings around it;
* ``flower`` - four lens petals from the centre to the edge midpoints plus four corner openings;
* ``diamond`` - a 45-degree diamond lattice: four whole diamonds round the centre, half diamonds at the edges;
* ``wave`` - three wavy slots, one sine period per block, lining up from block to block;
* ``star_cross`` - an eight-point star whose tips reach the edge midpoints and corners, plus corner openings;
* ``ellipse_quad`` - four ellipses along the diagonals, each inscribed in its quarter of the block.

Each design partitions the block, inset by ``web_mm / 2``, into cells (a remainder around the main
openings is split along the block's axes so no cell can ring another). ``cells_to_holes`` insets every
cell by another ``web_mm / 2`` and rounds it, so openings stay ``web_mm`` apart and ``web_mm`` from the
block edge, i.e. ``2 * web_mm + mortar_mm`` from openings of the next block. Disjoint, simply connected
holes in a solid sheet keep the black one region with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import shapely
import shapely.affinity
from shapely import box
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_box
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern, Polygon
from decor_plate.validate import COVERAGE_RANGE

Block = Literal["circle_square", "flower", "diamond", "wave", "star_cross", "ellipse_quad"]

QUAD_SEGS = 32
"""Segments per quarter circle for round cells."""

PETAL_WIDTH = 0.42
"""``flower`` petal width (before the web inset) as a fraction of its length."""

WAVE_SLOTS = 3
"""Wavy slots per ``wave`` block."""

WAVE_AMPLITUDE = 0.28
"""``wave`` sine amplitude as a fraction of the half block."""

WAVE_SAMPLES = 48
"""Points per wavy slot edge."""

STAR_POINTS = 8
"""Tips of the ``star_cross`` star."""

STAR_INNER = 0.5
"""``star_cross`` inner (notch) radius as a fraction of the tip radius."""

ELLIPSE_MAJOR = 0.62
"""``ellipse_quad`` semi-major axis as a fraction of the half block; the minor one makes it touch its quarter."""

MAX_SUGGESTED_BLOCK_MM = 200.0
"""Largest block size tried when suggesting one that keeps every main opening."""


@dataclass(frozen=True)
class BreezeblockParams:
    block: Block = "flower"  # circle_square | flower | diamond | wave | star_cross | ellipse_quad
    block_mm: float = 30.0  # side of one square block (without mortar)
    mortar_mm: float = 2.0  # solid mortar joint between neighbouring blocks
    web_mm: float = 2.0  # solid concrete between openings and between an opening and the block edge
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _quadrants(h: float) -> list[ShapelyPolygon]:
    return [box(0, 0, h, h), box(-h, 0, 0, h), box(-h, -h, 0, 0), box(0, -h, h, 0)]


def _with_remainder(h: float, mains: list[BaseGeometry]) -> list[BaseGeometry]:
    """``mains`` plus the square of half-side ``h`` outside them, split into quadrants so no piece rings another."""
    rest = box(-h, -h, h, h).difference(shapely.union_all(mains))
    return [*mains, *(piece for q in _quadrants(h) if not (piece := rest.intersection(q)).is_empty)]


def _lens(length: float, width: float) -> ShapelyPolygon:
    """Symmetric lens (vesica) from ``(0, 0)`` to ``(length, 0)``, ``width`` across."""
    s = width / 2
    radius = ((length / 2) ** 2 + s * s) / (2 * s)
    offset = radius - s
    upper = Point(length / 2, offset).buffer(radius, quad_segs=QUAD_SEGS)
    lower = Point(length / 2, -offset).buffer(radius, quad_segs=QUAD_SEGS)
    return upper.intersection(lower)


def _star(radius: float, round_mm: float) -> BaseGeometry:
    """Eight-point star with tips and notches rounded by ``round_mm``.

    The web inset sharpens the reflex corners of a cell (mitre erosion), so a sharp star tip would leave a
    sharp black chevron around it whose point no ``min_feature`` disk can reach. Rounding the shared cell
    boundary by ``min_feature / 2`` turns those black corners into arcs of at least that radius.
    """
    n = 2 * STAR_POINTS
    radii = (radius, radius * STAR_INNER)
    star = ShapelyPolygon(
        [(radii[k % 2] * math.cos(2 * math.pi * k / n), radii[k % 2] * math.sin(2 * math.pi * k / n)) for k in range(n)]
    )
    opened = star.buffer(-round_mm).buffer(round_mm, quad_segs=QUAD_SEGS)
    return opened.buffer(round_mm, quad_segs=QUAD_SEGS).buffer(-round_mm, quad_segs=QUAD_SEGS)


def _ellipse(h: float, angle_deg: float) -> ShapelyPolygon:
    """Ellipse along the ``angle_deg`` diagonal, inscribed in that quarter of the square of half-side ``h``.

    Its extent along x and y is ``sqrt((a^2 + b^2) / 2)`` for a 45-degree major axis; making that ``h / 2``
    lets it touch all four sides of its quarter.
    """
    a = ELLIPSE_MAJOR * h
    b = math.sqrt(h * h / 2 - a * a)
    unit = Point(0, 0).buffer(1.0, quad_segs=QUAD_SEGS)
    ellipse = shapely.affinity.rotate(shapely.affinity.scale(unit, a, b), angle_deg)
    centre = h / 2 * math.sqrt(2)
    return shapely.affinity.translate(
        ellipse, centre * math.cos(math.radians(angle_deg)), centre * math.sin(math.radians(angle_deg))
    )


def _wave_slots(h: float) -> list[BaseGeometry]:
    """Bands between sine curves (one period across the block) splitting the square into wavy slots."""
    xs = [-h + 2 * h * i / (WAVE_SAMPLES - 1) for i in range(WAVE_SAMPLES)]

    def edge(k: int) -> list[tuple[float, float]]:
        y0 = -h + 2 * h * k / WAVE_SLOTS
        if k in (0, WAVE_SLOTS):
            return [(-h, y0), (h, y0)]
        return [(x, y0 + WAVE_AMPLITUDE * h * math.sin(math.pi * x / h)) for x in xs]

    return [ShapelyPolygon(edge(k) + edge(k + 1)[::-1]) for k in range(WAVE_SLOTS)]


def _design(p: BreezeblockParams, block_mm: float) -> list[BaseGeometry]:
    """Cells of one ``block_mm`` block centred at the origin, filling the block inset by ``web_mm / 2``."""
    h = (block_mm - p.web_mm) / 2
    match p.block:
        case "circle_square":
            return _with_remainder(h, [Point(0, 0).buffer(h, quad_segs=QUAD_SEGS)])
        case "flower":
            petal = _lens(h, PETAL_WIDTH * h)
            return _with_remainder(h, [shapely.affinity.rotate(petal, 90 * k, origin=(0, 0)) for k in range(4)])
        case "diamond":
            # diamonds centred on the half-pitch lattice points with odd i + j: four whole, eight halves
            diamond = ShapelyPolygon([(h / 2, 0), (0, h / 2), (-h / 2, 0), (0, -h / 2)])
            square = box(-h, -h, h, h)
            return [
                shapely.affinity.translate(diamond, i * h / 2, j * h / 2).intersection(square)
                for i in range(-2, 3)
                for j in range(-2, 3)
                if (i + j) % 2
            ]
        case "wave":
            return _wave_slots(h)
        case "star_cross":
            return _with_remainder(h, [_star(h, p.min_feature_mm / 2)])
        case "ellipse_quad":
            return [_ellipse(h, 45 + 90 * k) for k in range(4)]


def _radius(p: BreezeblockParams) -> float:
    return fillet_radius(0.0, p.min_gap_mm)


def _block_holes(p: BreezeblockParams, cx: float, cy: float, inner: ShapelyPolygon) -> list[Polygon]:
    """Holes of the block centred at ``(cx, cy)``, clipped to ``inner``."""
    cells = (shapely.affinity.translate(c, cx, cy).intersection(inner) for c in _design(p, p.block_mm))
    return cells_to_holes(
        [c for c in cells if not c.is_empty], line_mm=p.web_mm, radius_mm=_radius(p), min_feature_mm=p.min_feature_mm
    )


def _keeps_openings(p: BreezeblockParams, block_mm: float) -> bool:
    """Whether every opening of a whole block survives the web inset and the rounding in one piece."""
    radius = _radius(p)
    return all(
        len(cells_to_holes([cell], line_mm=p.web_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm)) == 1
        for cell in _design(p, block_mm)
    )


def _validate(p: BreezeblockParams) -> None:
    if p.web_mm < p.min_feature_mm:
        raise ValueError(
            f"web_mm {p.web_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use web_mm >= {p.min_feature_mm:g}"
        )
    if p.mortar_mm < 0:
        raise ValueError(f"mortar_mm must be >= 0, got {p.mortar_mm:g}")
    if p.block_mm <= 2 * p.web_mm or not _keeps_openings(p, p.block_mm):
        raise ValueError(
            f"block_mm {p.block_mm:g} is too small for block {p.block!r} with web_mm {p.web_mm:g}: its openings"
            f" would close up; use block_mm >= {_suggested_block_mm(p)}"
        )


def _suggested_block_mm(p: BreezeblockParams) -> str:
    size = math.floor(2 * p.web_mm) + 1.0
    while size <= MAX_SUGGESTED_BLOCK_MM:
        if _keeps_openings(p, size):
            return f"{size:g}"
        size += 1.0
    return f"{MAX_SUGGESTED_BLOCK_MM:g} (or a thinner web_mm)"


def _centres(p: BreezeblockParams) -> list[tuple[float, float]]:
    """Block centres on the stack-bond grid, a block centred on the sheet, covering the whole sheet."""
    pitch = p.block_mm + p.mortar_mm
    nx, ny = math.ceil(p.width_mm / (2 * pitch)) + 1, math.ceil(p.height_mm / (2 * pitch)) + 1
    cx, cy = p.width_mm / 2, p.height_mm / 2
    return [(cx + i * pitch, cy + j * pitch) for j in range(-ny, ny + 1) for i in range(-nx, nx + 1)]


def generate(params: BreezeblockParams) -> Pattern:
    """Build the breeze-block screen; raises ``ValueError`` if the rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = [hole for cx, cy in _centres(p) for hole in _block_holes(p, cx, cy, inner)]
    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"block {p.block!r} with block_mm {p.block_mm:g}, web_mm {p.web_mm:g} and mortar_mm {p.mortar_mm:g}"
            f" leaves {material:.0%} material (allowed {low:.0%}-{high:.0%}); use a larger block_mm or thinner web_mm/mortar_mm"
        )
    meta: dict[str, object] = {
        "block": p.block,
        "block_mm": round(p.block_mm, 4),
        "mortar_mm": round(p.mortar_mm, 4),
        "web_mm": round(p.web_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "breezeblock", meta)
