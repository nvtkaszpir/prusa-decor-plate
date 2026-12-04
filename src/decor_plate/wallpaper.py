"""Wallpaper groups: a seeded random asymmetric motif repeated by one of the 17 plane symmetry groups.

Every repeating flat pattern has the symmetry of exactly one of 17 wallpaper groups (Fedorov 1891,
Pólya 1924). Each group is given here the way the International Tables for Crystallography vol. A
list it: a lattice (square, or hexagonal with a 120 degree angle between basis vectors) plus the
general-position coordinate triplets of one cell, i.e. the coset representatives of the point group,
e.g. ``p4g``: (x, y), (-x, -y), (-y, x), (y, -x), (-x+1/2, y+1/2), (x+1/2, -y+1/2), (y+1/2, x+1/2),
(-y+1/2, -x+1/2). A fundamental domain (an asymmetric unit whose images tile the plane once) is
attached to each group.

References:

* https://en.wikipedia.org/wiki/Wallpaper_group (groups, lattices, fundamental domains)
* https://www.cryst.ehu.es/cgi-bin/plane/programs/nph-plane_getgen (Bilbao Crystallographic Server,
  plane-group general positions in ITA settings)
* https://ncatlab.org/nlab/files/Morandi-WallpaperPatterns.pdf (classification and notation)

Construction: a random star-shaped polygon (``motif_points`` vertices around the pole of the fundamental
domain shrunk by ``line_mm / 2``, unioned with a small core disk, closed to fill thin black notches and
clipped to the shrunk domain) is opened once with the fillet radius, then mapped by every group element
(point-group operation composed with a lattice translation) whose image reaches the inner rectangle.
The lattice origin sits at the centre of the inner rectangle.

Why the contest rules hold:

* feature width: fundamental domain images have disjoint interiors, and every motif point is
  >= ``line_mm / 2`` inside its domain, so motif images are >= ``line_mm`` apart; pieces split by the
  opening or the edge clip are separated by ``open_holes``, and ``separated`` drops any leftover conflict;
  black notches between motif spikes are filled by the closing with a disk of radius > ``min_feature / 2``;
* gap width: every hole is an opening with a disk of radius > ``min_gap / 2``;
* connectivity: holes are disjoint simply connected polygons inside the solid inner rectangle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import polylabel

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    QUAD_SEGS,
    coords,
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

Group = Literal[
    "p1", "p2", "pm", "pg", "cm", "pmm", "pmg", "pgg", "cmm", "p4", "p4m", "p4g", "p3", "p3m1", "p31m", "p6", "p6m"
]

Op = tuple[int, int, int, int, float, float]
"""Fractional affine map ``(m00, m01, m10, m11, tx, ty)``: ``x' = m00 x + m01 y + tx``, ``y' = m10 x + m11 y + ty``."""

SQUARE_BASIS = np.array([[1.0, 0.0], [0.0, 1.0]])
HEX_BASIS = np.array([[1.0, -0.5], [0.0, math.sqrt(3) / 2]])
"""Lattice basis vectors as columns (in cell units); hexagonal uses the ITA 120 degree setting."""

H = 0.5
P1: tuple[Op, ...] = ((1, 0, 0, 1, 0, 0),)
P2 = (*P1, (-1, 0, 0, -1, 0, 0))
PMM = (*P2, (-1, 0, 0, 1, 0, 0), (1, 0, 0, -1, 0, 0))
P4 = (*P2, (0, -1, 1, 0, 0, 0), (0, 1, -1, 0, 0, 0))
P3 = (*P1, (0, -1, 1, -1, 0, 0), (-1, 1, -1, 0, 0, 0))
P6 = (*P3, (-1, 0, 0, -1, 0, 0), (0, 1, -1, 1, 0, 0), (1, -1, 1, 0, 0, 0))
MIRRORS_3M1 = ((0, -1, -1, 0, 0, 0), (-1, 1, 0, 1, 0, 0), (1, 0, 1, -1, 0, 0))
MIRRORS_31M = ((0, 1, 1, 0, 0, 0), (1, -1, 0, -1, 0, 0), (-1, 0, -1, 1, 0, 0))


def _centred(ops: tuple[Op, ...]) -> tuple[Op, ...]:
    """Add the centring translation (1/2, 1/2) of the c-groups."""
    return (*ops, *((a, b, c, d, tx + H, ty + H) for a, b, c, d, tx, ty in ops))


@dataclass(frozen=True)
class GroupSpec:
    basis: np.ndarray
    ops: tuple[Op, ...]
    domain: tuple[tuple[float, float], ...]
    """Fundamental domain in fractional coordinates."""


QUARTER = ((0, 0), (H, 0), (H, H), (0, H))
HALF = ((0, 0), (H, 0), (H, 1), (0, 1))
CORNER_TRIANGLE = ((0, 0), (H, 0), (0, H))

GROUPS: dict[str, GroupSpec] = {
    "p1": GroupSpec(SQUARE_BASIS, P1, ((0, 0), (1, 0), (1, 1), (0, 1))),
    "p2": GroupSpec(SQUARE_BASIS, P2, HALF),
    "pm": GroupSpec(SQUARE_BASIS, (*P1, (-1, 0, 0, 1, 0, 0)), HALF),
    "pg": GroupSpec(SQUARE_BASIS, (*P1, (-1, 0, 0, 1, 0, H)), HALF),
    "cm": GroupSpec(SQUARE_BASIS, _centred((*P1, (-1, 0, 0, 1, 0, 0))), QUARTER),
    "pmm": GroupSpec(SQUARE_BASIS, PMM, QUARTER),
    "pmg": GroupSpec(SQUARE_BASIS, (*P2, (-1, 0, 0, 1, H, 0), (1, 0, 0, -1, H, 0)), ((0.25, 0), (0.75, 0), (0.75, H), (0.25, H))),
    "pgg": GroupSpec(SQUARE_BASIS, (*P2, (-1, 0, 0, 1, H, H), (1, 0, 0, -1, H, H)), QUARTER),
    "cmm": GroupSpec(SQUARE_BASIS, _centred(PMM), CORNER_TRIANGLE),
    "p4": GroupSpec(SQUARE_BASIS, P4, QUARTER),
    "p4m": GroupSpec(SQUARE_BASIS, (*P4, *PMM[2:], (0, 1, 1, 0, 0, 0), (0, -1, -1, 0, 0, 0)), ((0, 0), (H, 0), (H, H))),
    "p4g": GroupSpec(
        SQUARE_BASIS,
        (*P4, (-1, 0, 0, 1, H, H), (1, 0, 0, -1, H, H), (0, 1, 1, 0, H, H), (0, -1, -1, 0, H, H)),
        CORNER_TRIANGLE,
    ),
    "p3": GroupSpec(HEX_BASIS, P3, ((0, 0), (2 / 3, 1 / 3), (1, 1), (1 / 3, 2 / 3))),
    "p3m1": GroupSpec(HEX_BASIS, (*P3, *MIRRORS_3M1), ((0, 0), (2 / 3, 1 / 3), (1 / 3, 2 / 3))),
    "p31m": GroupSpec(HEX_BASIS, (*P3, *MIRRORS_31M), ((0, 0), (2 / 3, 1 / 3), (1, 1))),
    "p6": GroupSpec(HEX_BASIS, P6, ((0, 0), (H, 0), (2 / 3, 1 / 3), (H, H))),
    "p6m": GroupSpec(HEX_BASIS, (*P6, *MIRRORS_3M1, *MIRRORS_31M), ((0, 0), (H, 0), (2 / 3, 1 / 3))),
}

MIN_MOTIF_POINTS = 3
CORE_MARGIN_MM = 0.05
"""Core disk radius beyond the fillet radius, so the opened motif is never empty."""

RAY_FRACTIONS = (0.4, 1.4)
"""Range of motif vertex radii as a fraction of the way from the core disk to the domain boundary;
vertices beyond the boundary are clipped by it, which keeps small domains well filled."""

ANGLE_JITTER = 0.35
"""Random shift of each motif vertex angle, as a fraction of the even angular step."""


@dataclass(frozen=True)
class WallpaperParams:
    group: Group = "p4m"  # plane symmetry group (IUC short name) replicating the motif
    cell_mm: float = 30.0  # lattice period
    line_mm: float = 2.0  # minimum black bridge between motif images
    motif_points: int = 7  # complexity of the random motif (polygon vertices)
    seed: int = 0  # random motif shape
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _domain(spec: GroupSpec, cell_mm: float) -> ShapelyPolygon:
    """Fundamental domain in mm, relative to the lattice origin."""
    return ShapelyPolygon((np.array(spec.domain) @ spec.basis.T) * cell_mm)


def _required_cell_mm(p: WallpaperParams, spec: GroupSpec) -> float:
    """Smallest cell whose shrunk fundamental domain still holds the motif core disk."""
    unit = _domain(spec, 1.0)
    inradius = unit.exterior.distance(polylabel(unit, tolerance=1e-6))
    return (p.line_mm / 2 + fillet_radius(0.0, p.min_gap_mm) + 2 * CORE_MARGIN_MM) / inradius


def _validate(p: WallpaperParams) -> GroupSpec:
    if p.group not in GROUPS:
        raise ValueError(f"unknown group {p.group!r}; use one of {', '.join(GROUPS)}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.motif_points < MIN_MOTIF_POINTS:
        raise ValueError(f"motif_points {p.motif_points} cannot form a polygon; use motif_points >= {MIN_MOTIF_POINTS}")
    spec = GROUPS[p.group]
    required = _required_cell_mm(p, spec)
    if p.cell_mm < required:
        raise ValueError(
            f"cell_mm {p.cell_mm:g} leaves no room for a motif in the {p.group} fundamental domain;"
            f" use cell_mm >= {math.ceil(required * 10) / 10:g}"
        )
    return spec


def _motif(p: WallpaperParams, spec: GroupSpec, radius: float) -> ShapelyPolygon:
    """Random star-shaped polygon plus core disk inside the domain shrunk by ``line_mm / 2``."""
    room = _domain(spec, p.cell_mm).buffer(-p.line_mm / 2, join_style="mitre")
    centre = polylabel(room, tolerance=1e-3)
    core = radius + CORE_MARGIN_MM
    rng = np.random.default_rng(p.seed)
    n = p.motif_points
    step = 2 * math.pi / n
    angles = rng.uniform(0, 2 * math.pi) + step * (np.arange(n) + rng.uniform(-ANGLE_JITTER, ANGLE_JITTER, n))
    far = p.cell_mm * 2
    rays = shapely.linestrings(
        [[(centre.x, centre.y), (centre.x + far * math.cos(a), centre.y + far * math.sin(a))] for a in angles]
    )
    # room is convex, so each ray leaves it exactly once
    reach = shapely.length(shapely.intersection(rays, room))
    radii = core + rng.uniform(*RAY_FRACTIONS, n) * (reach - core)
    star = ShapelyPolygon(np.column_stack([centre.x + radii * np.cos(angles), centre.y + radii * np.sin(angles)]))
    # a closing fills black notches between spiky vertices; it stays inside the convex room
    closing = p.min_feature_mm / 2 + FILLET_MARGIN_MM
    body = star.union(centre.buffer(core, quad_segs=QUAD_SEGS))
    return body.buffer(closing, quad_segs=QUAD_SEGS).buffer(-closing, quad_segs=QUAD_SEGS).intersection(room)


def _transforms(spec: GroupSpec, cell_mm: float, origin: np.ndarray, reach: float, bounds: tuple[float, ...]) -> np.ndarray:
    """(N, 2, 3) cartesian affine maps of every group element whose motif image may reach ``bounds``."""
    basis = spec.basis * cell_mm
    inverse = np.linalg.inv(basis)
    x0, y0, x1, y1 = bounds
    corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) - origin
    frac = corners @ inverse.T
    lo = np.floor(frac.min(axis=0)) - 2
    hi = np.ceil(frac.max(axis=0)) + 2
    maps = []
    for m00, m01, m10, m11, tx, ty in spec.ops:
        linear = basis @ np.array([[m00, m01], [m10, m11]]) @ inverse
        for i in range(int(lo[0]), int(hi[0]) + 1):
            for j in range(int(lo[1]), int(hi[1]) + 1):
                shift = origin + basis @ np.array([tx + i, ty + j])
                maps.append(np.column_stack([linear, shift]))
    maps_arr = np.array(maps)
    # keep maps whose image of the lattice origin lies within reach of the rectangle
    moved = maps_arr[:, :, 2]
    near = (moved[:, 0] > x0 - reach) & (moved[:, 0] < x1 + reach) & (moved[:, 1] > y0 - reach) & (moved[:, 1] < y1 + reach)
    return maps_arr[near]


def generate(params: WallpaperParams) -> Pattern:
    """Build the wallpaper pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    spec = _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    radius = fillet_radius(0.0, p.min_gap_mm)
    pieces = [np.array(h) for h in open_holes([_motif(p, spec, radius)], inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)]

    origin = np.array([(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2])
    reach = max(np.hypot(*piece.T).max() for piece in pieces)
    maps = _transforms(spec, p.cell_mm, origin, reach, bounds)
    images = np.concatenate(
        [shapely.polygons(np.einsum("nij,kj->nki", maps[:, :, :2], piece) + maps[:, None, :, 2]) for piece in pieces]
    )
    images = images[shapely.intersects(inner, images)]
    full = shapely.covers(inner, images)
    candidates = [*images[full]]
    for image in images[~full]:
        candidates.extend(
            ShapelyPolygon(h)
            for h in open_holes([image.intersection(inner)], inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
        )
    holes: list[Polygon] = [coords(candidates[i]) for i in separated(candidates, p.min_feature_mm)]

    meta: dict[str, object] = {
        "group": p.group,
        "cell_mm": round(p.cell_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "motif_points": p.motif_points,
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "wallpaper", meta)
