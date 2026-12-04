"""Aperiodic tilings: black tile borders forming one network, white rounded tile interiors.

Sources: https://en.wikipedia.org/wiki/Penrose_tiling (P2, P3, Robinson triangles),
https://math.osu.edu/sites/math.osu.edu/files/Penrose.pdf (kite and dart deflation),
https://tilings.math.uni-bielefeld.de/substitution/ammann-beenker-rhomb-triangle/ (Ammann-Beenker rule).

``tiling`` picks the tile set:

* ``rhombs`` - Penrose P3, thick (72/108 deg) and thin (36/144 deg) rhombs,
* ``robinson`` - the Robinson half-rhomb triangles of P3 themselves,
* ``kite_dart`` - Penrose P2, kites (72/72/72/144 deg) and darts (36/72/36/216 deg),
* ``ammann_beenker`` - the octagonal tiling of squares and 45 deg rhombs.

The Penrose tilings are built by Robinson-triangle deflation.  A "sun" of ten triangles
``(a, b, c)`` with their apex ``a`` at the sheet centre is scaled so that after ``n``
deflations the triangle legs are exactly ``edge_mm`` and the decagon still covers the
inner rectangle with one edge of margin.  For P3 the triangles are thin half-rhombs
(36-72-72) and every deflation step splits

* a thin half (apex 36 deg) into one thin and one thick half,
* a thick half (apex 108 deg) into two thick halves and one thin half,

with the new points dividing legs in the golden ratio.  Mirror halves sharing their base
(the rhomb diagonal) are joined into rhombs.  For P2 the sun is five kites cut along their
axes ``a``-``b`` (apex = kite head, ``b`` = tail, ``c`` = side corner).  A half-kite
deflates into a whole kite with its head at ``c`` plus a half-dart along the long edge
``a``-``c``; a half-dart (``a`` = head, ``b`` = reflex corner) into a half-kite sharing its
axis and a half-dart along the long edge.  Mirror halves sharing their axis are joined
into kites and darts.  Halves left unpaired lie on the decagon rim, outside the inner
rectangle, and are dropped.

Ammann-Beenker inflates by the silver ratio ``1 + sqrt(2)``: a star of eight rhombs at the
sheet centre is inflated ``n`` times into rhombs and half-squares (isosceles right
triangles whose labelled corners ``p``, ``r``, ``q`` encode the edge arrows), and mirror
half-squares sharing their hypotenuse are joined into squares.

Each tile clipped to the inner rectangle becomes a hole via ``cells_to_holes``: it is
inset by ``line_mm / 2`` and opened with the fillet radius, so holes are at least
``min_gap`` wide and ``line_mm`` apart, which keeps the material one connected region.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import shapely

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Tiling = Literal["rhombs", "kite_dart", "robinson", "ammann_beenker"]

PHI = (1 + math.sqrt(5)) / 2
"""Golden ratio: the Penrose deflation scale factor and the limit of the thick:thin (kite:dart) ratio."""

SQRT2 = math.sqrt(2)

SILVER = 1 + SQRT2
"""Silver ratio: the Ammann-Beenker inflation factor."""

THIN_ANGLE = math.radians(36)
"""Acute angle of a thin rhomb; its height (distance between opposite sides) is ``edge * sin(36 deg)``."""

KEY_DECIMALS = 4
"""Rounding (in mm) of shared-edge endpoints when matching mirror halves."""

NARROWEST: dict[str, tuple[str, float]] = {
    "rhombs": ("thin rhomb", math.sin(THIN_ANGLE)),
    "kite_dart": ("dart", 2 * math.sin(THIN_ANGLE) / PHI**2),
    "robinson": ("thin half-rhomb", 2 * math.sin(THIN_ANGLE) / PHI**2),
    "ammann_beenker": ("rhomb", math.sin(math.pi / 4)),
}
"""Per tiling: its narrowest tile and twice the mitred inset that empties it (a rhomb's height), per unit ``edge_mm``."""

KINDS: dict[str, tuple[str, str]] = {
    "rhombs": ("thick", "thin"),
    "kite_dart": ("kite", "dart"),
    "robinson": ("thick", "thin"),
    "ammann_beenker": ("square", "rhomb"),
}
"""Per tiling: meta names of the tiles ``tile`` flags ``True`` and ``False``."""

Local = tuple[tuple[float, float], ...]
"""Corners of a child tile in local coordinates of its parent, in child edge lengths."""


class Rule(NamedTuple):
    """Children of one Ammann-Beenker tile: rhombs ``(v0, v1, v3)`` and half-squares ``(p, r, q)``.

    A rhomb has its obtuse corner ``v0`` between the acute ``v1`` and ``v3``; a half-square has its right angle at
    ``r`` and its edge arrows run ``p -> r -> q`` (both mirror halves of a square share ``p`` and ``q``).
    """

    rhombs: tuple[Local, ...]
    halves: tuple[Local, ...]


RHOMB_RULE = Rule(
    rhombs=(
        ((1, SILVER), (1, SQRT2), (0, SILVER)),
        ((1, SQRT2), (SILVER, SILVER), (0, 0)),
        ((SILVER, 1), (SILVER, 0), (SQRT2, 1)),
    ),
    halves=(
        ((0, 0), (1, SQRT2), (0, SQRT2)),
        ((SILVER, SILVER), (SQRT2, 1), (SILVER, 1)),
        ((0, 0), (SQRT2, 1), (SQRT2, 0)),
        ((SILVER, SILVER), (1, SQRT2), (1, SILVER)),
    ),
)
"""Rhomb substitution, local axes along ``v0 -> v1`` and ``v0 -> v3``."""

_M = SILVER / SQRT2
"""Midpoint of an inflated half-square's hypotenuse (and its height), in child edges; ``_M - 1 = 1 / sqrt(2)``."""

HALF_RULE = Rule(
    rhombs=(((1, 1), (_M, _M), (1, 0)), ((_M + 1, _M - 1), (2 * _M, 0), (_M, _M - 1))),
    halves=(((0, 0), (1, 0), (1, 1)), ((_M, _M), (_M, _M - 1), (_M + 1, _M - 1)), ((1, 0), (_M, _M - 1), (SILVER, 0))),
)
"""Half-square substitution, local axes along the hypotenuse ``q -> p`` and from its midpoint towards ``r``."""


@dataclass(frozen=True)
class PenroseParams:
    tiling: Tiling = "rhombs"  # rhombs (P3) | kite_dart (P2) | robinson (P3 half-rhombs) | ammann_beenker (squares + 45 deg rhombs)
    # tile edge length (long edge of kites and darts, legs of Robinson triangles)
    edge_mm: float = 12.0
    # width of the black border between neighbouring tiles
    line_mm: float = 2.0
    # fillet radius of the white tile corners (raised to min_gap / 2 if smaller)
    corner_mm: float = 1.0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: PenroseParams) -> None:
    if p.edge_mm <= 0:
        raise ValueError(f"edge_mm must be > 0, got {p.edge_mm}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm")
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm}")
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    name, ratio = NARROWEST[p.tiling]
    across = p.edge_mm * ratio
    if across - p.line_mm - 2 * radius <= 0:
        required = (p.line_mm + 2 * radius) / ratio
        raise ValueError(
            f"edge_mm {p.edge_mm:g} is too small: a {name} is only {across:.3g} mm across, less than the"
            f" {p.line_mm:g} mm border plus two fillet radii of {radius:g} mm needed for a min_gap-wide hole;"
            f" use edge_mm >= {math.floor(required * 10 + 1) / 10:g}"
        )


def _sun(p: PenroseParams) -> tuple[np.ndarray, int]:
    """Ten triangles ``(a, b, c)`` around the sheet centre and the deflation count reaching ``edge_mm``.

    Neighbours share the leg ``a``-``b`` or ``a``-``c``: read as thin half-rhombs (P3) or as five kites cut along
    their axes ``a``-``b`` (P2).
    """
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    # The decagon's inscribed radius must reach the inner corners plus one edge for the unpaired rim halves.
    needed = (math.hypot(x1 - x0, y1 - y0) / 2 + p.edge_mm) / math.cos(math.pi / 10)
    steps = math.ceil(math.log(needed / p.edge_mm, PHI))
    radius = p.edge_mm * PHI**steps
    centre = complex((x0 + x1) / 2, (y0 + y1) / 2)
    i = np.arange(10)
    left = centre + radius * np.exp(1j * (2 * i - 1) * math.pi / 10)
    right = centre + radius * np.exp(1j * (2 * i + 1) * math.pi / 10)
    # Mirror every other half so neighbours share their legs and the base ends alternate around the rim.
    even = i % 2 == 0
    b, c = np.where(even, right, left), np.where(even, left, right)
    return np.stack([np.full(10, centre), b, c]), steps


def _deflate(thick: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One Robinson deflation: ``tri`` is a (3, N) complex array of apex ``a`` and base ends ``b``, ``c``."""
    a, b, c = tri
    at, bt, ct = a[~thick], b[~thick], c[~thick]
    ak, bk, ck = a[thick], b[thick], c[thick]
    p = at + (bt - at) / PHI
    q = bk + (ak - bk) / PHI
    r = bk + (ck - bk) / PHI
    nt, nk = len(at), len(ak)
    kinds = np.concatenate([np.zeros(nt, bool), np.ones(nt + 2 * nk, bool), np.zeros(nk, bool)])
    return kinds, np.stack(
        [
            np.concatenate([ct, p, r, q, r]),
            np.concatenate([p, ct, ck, r, q]),
            np.concatenate([bt, at, ak, bk, ak]),
        ]
    )


def _deflate_kite_dart(kite: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One P2 deflation of half-kites and half-darts ``(a, b, c)``: axis ``a``-``b``, side corner ``c``."""
    a, b, c = tri
    ak, bk, ck = a[kite], b[kite], c[kite]
    ad, bd, cd = a[~kite], b[~kite], c[~kite]
    tail = ak + (bk - ak) / PHI  # new kite's tail on the old axis
    side = ck + (ak - ck) / PHI  # new kite's side corner on the old long edge
    reflex = ad + (cd - ad) / PHI  # new half-dart's reflex corner on the old long edge
    nk, nd = len(ak), len(ad)
    kinds = np.concatenate([np.ones(2 * nk + nd, bool), np.zeros(nk + nd, bool)])
    return kinds, np.stack(
        [
            np.concatenate([ck, ck, ad, ak, cd]),
            np.concatenate([tail, tail, bd, side, reflex]),
            np.concatenate([bk, side, reflex, tail, bd]),
        ]
    )


def _star(p: PenroseParams) -> tuple[np.ndarray, int]:
    """Eight rhombs ``(v0, v1, v3)`` with their acute ``v3`` at the sheet centre and the inflation count to ``edge_mm``."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    # The star's inscribed radius (at its obtuse corners) must reach the inner corners plus one edge for rim halves.
    needed = math.hypot(x1 - x0, y1 - y0) / 2 + p.edge_mm
    steps = math.ceil(math.log(needed / p.edge_mm, SILVER))
    centre = complex((x0 + x1) / 2, (y0 + y1) / 2)
    spokes = p.edge_mm * SILVER**steps * np.exp(1j * np.arange(8) * math.pi / 4)
    return np.stack([centre + spokes, centre + spokes + np.roll(spokes, -1), np.full(8, centre)]), steps


def _place(frame: tuple[np.ndarray, np.ndarray, np.ndarray], shapes: tuple[Local, ...]) -> list[np.ndarray]:
    """Child corners in a parent frame ``(origin, x axis, y axis)``: one (3, N) complex array per rule shape."""
    origin, ex, ey = frame
    return [np.stack([origin + x * ex + y * ey for x, y in shape]) for shape in shapes]


def _inflate_ammann_beenker(rhombs: np.ndarray, halves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One Ammann-Beenker substitution of rhombs ``(v0, v1, v3)`` and half-squares ``(p, r, q)``."""
    v0, v1, v3 = rhombs
    p, r, q = halves
    rhomb_frame = (v0, (v1 - v0) / SILVER, (v3 - v0) / SILVER)
    half_frame = (q, (p - q) / (2 * _M), (r - (p + q) / 2) / _M)
    return (
        np.concatenate(_place(rhomb_frame, RHOMB_RULE.rhombs) + _place(half_frame, HALF_RULE.rhombs), axis=1),
        np.concatenate(_place(rhomb_frame, RHOMB_RULE.halves) + _place(half_frame, HALF_RULE.halves), axis=1),
    )


def _mates(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices ``(i, j)`` of the triangle pairs sharing the edge ``u``-``v``; ``i`` is the later one."""
    keys = map(frozenset, zip(np.round(u, KEY_DECIMALS).tolist(), np.round(v, KEY_DECIMALS).tolist()))
    open_edges: dict[frozenset[complex], int] = {}
    pairs: list[tuple[int, int]] = []
    for i, key in enumerate(keys):
        j = open_edges.pop(key, None)
        if j is None:
            open_edges[key] = i
        else:
            pairs.append((i, j))
    i, j = np.array(pairs, dtype=int).reshape(-1, 2).T
    return i, j


def _robinson_halves(p: PenroseParams) -> tuple[np.ndarray, np.ndarray]:
    """Thick flags and (3, N) corners ``(a, b, c)`` of the P3 half-rhombs of the deflated sun."""
    tri, steps = _sun(p)
    thick = np.zeros(10, bool)
    for _ in range(steps):
        thick, tri = _deflate(thick, tri)
    return thick, tri


def _robinson(p: PenroseParams) -> tuple[np.ndarray, np.ndarray]:
    thick, tri = _robinson_halves(p)
    return thick, tri.T


def _rhombs(p: PenroseParams) -> tuple[np.ndarray, np.ndarray]:
    thick, (a, b, c) = _robinson_halves(p)
    i, j = _mates(b, c)
    return thick[i], np.stack([a[i], b[i], a[j], c[i]], axis=-1)


def _kite_dart(p: PenroseParams) -> tuple[np.ndarray, np.ndarray]:
    tri, steps = _sun(p)
    kite = np.ones(10, bool)
    for _ in range(steps):
        kite, tri = _deflate_kite_dart(kite, tri)
    a, b, c = tri
    i, j = _mates(a, b)
    return kite[i], np.stack([a[i], c[i], b[i], c[j]], axis=-1)


def _ammann_beenker(p: PenroseParams) -> tuple[np.ndarray, np.ndarray]:
    rhombs, steps = _star(p)
    halves = np.empty((3, 0), complex)
    for _ in range(steps):
        rhombs, halves = _inflate_ammann_beenker(rhombs, halves)
    v0, v1, v3 = rhombs
    hp, hr, hq = halves
    i, j = _mates(hp, hq)
    squares = np.stack([hp[i], hr[i], hq[i], hr[j]], axis=-1)
    kinds = np.concatenate([np.ones(len(squares), bool), np.zeros(len(v0), bool)])
    return kinds, np.concatenate([squares, np.stack([v0, v1, v1 + v3 - v0, v3], axis=-1)])


TILERS: dict[str, Callable[[PenroseParams], tuple[np.ndarray, np.ndarray]]] = {
    "rhombs": _rhombs,
    "kite_dart": _kite_dart,
    "robinson": _robinson,
    "ammann_beenker": _ammann_beenker,
}
"""Per tiling: kind flags (``KINDS``) and (N, corners) complex vertices of its tiles."""


def tile(params: PenroseParams) -> tuple[np.ndarray, np.ndarray]:
    """Unclipped tiles covering the inner rectangle: ``(kind flags, shapely polygons)``, flags named by ``KINDS``."""
    kinds, corners = TILERS[params.tiling](params)
    return kinds, shapely.polygons(np.stack([corners.real, corners.imag], axis=-1))


def generate(params: PenroseParams) -> Pattern:
    """Build the tiling pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    _validate(p)
    kinds, tiles = tile(p)
    cells = shapely.intersection(tiles, inner)
    inside = shapely.area(cells) > 0
    holes = cells_to_holes(cells[inside], line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    major, minor = KINDS[p.tiling]
    meta: dict[str, object] = {
        "tiling": p.tiling,
        "edge_mm": round(p.edge_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        major: int(np.count_nonzero(kinds & inside)),
        minor: int(np.count_nonzero(~kinds & inside)),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "penrose", meta)
