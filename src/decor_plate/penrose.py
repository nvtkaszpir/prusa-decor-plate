"""Penrose P3 tiling: black rhomb borders forming one network, white rounded rhomb interiors.

The tiling is built by Robinson-triangle deflation.  A "sun" of ten thin half-rhombs
(36-72-72 triangles, apex at the sheet centre) is scaled so that after ``n`` deflations
the triangle legs, i.e. the rhomb edges, are exactly ``edge_mm`` and the decagon still
covers the inner rectangle with one edge of margin.  Every deflation step splits

* a thin half (apex 36 deg) into one thin and one thick half,
* a thick half (apex 108 deg) into two thick halves and one thin half,

with the new points dividing legs in the golden ratio.  Mirror halves sharing their base
(the rhomb diagonal) are joined into thin (36/144 deg) and thick (72/108 deg) rhombs;
halves left unpaired lie on the decagon rim, outside the inner rectangle, and are dropped.

Each rhomb clipped to the inner rectangle becomes a hole via ``cells_to_holes``: it is
inset by ``line_mm / 2`` and opened with the fillet radius, so holes are convex, at least
``min_gap`` wide and ``line_mm`` apart, which keeps the material one connected region.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

PHI = (1 + math.sqrt(5)) / 2
"""Golden ratio: the deflation scale factor and the limit of the thick:thin rhomb ratio."""

THIN_ANGLE = math.radians(36)
"""Acute angle of a thin rhomb; its height (distance between opposite sides) is ``edge * sin(36 deg)``."""

KEY_DECIMALS = 4
"""Rounding (in mm) of base endpoints when matching mirror half-rhombs."""


@dataclass(frozen=True)
class PenroseParams:
    # rhomb edge length
    edge_mm: float = 12.0
    # width of the black border between neighbouring rhombs
    line_mm: float = 2.0
    # fillet radius of the white rhomb corners (raised to min_gap / 2 if smaller)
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
    thin_height = p.edge_mm * math.sin(THIN_ANGLE)
    if thin_height - p.line_mm - 2 * radius <= 0:
        required = (p.line_mm + 2 * radius) / math.sin(THIN_ANGLE)
        raise ValueError(
            f"edge_mm {p.edge_mm:g} is too small: a thin rhomb is only {thin_height:.3g} mm across, less than the"
            f" {p.line_mm:g} mm border plus two fillet radii of {radius:g} mm needed for a min_gap-wide hole;"
            f" use edge_mm >= {math.floor(required * 10 + 1) / 10:g}"
        )


def _sun(p: PenroseParams) -> tuple[np.ndarray, int]:
    """Ten thin half-rhombs ``(a, b, c)`` around the sheet centre and the deflation count reaching ``edge_mm``."""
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


def _pair(thick: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Join mirror halves sharing a base into rhombs: their kinds and (N, 4) complex vertices."""
    a, b, c = tri
    keys = map(frozenset, zip(np.round(b, KEY_DECIMALS).tolist(), np.round(c, KEY_DECIMALS).tolist()))
    open_halves: dict[frozenset[complex], int] = {}
    kinds: list[bool] = []
    quads: list[tuple[complex, complex, complex, complex]] = []
    for i, key in enumerate(keys):
        j = open_halves.pop(key, None)
        if j is None:
            open_halves[key] = i
        else:
            kinds.append(bool(thick[i]))
            quads.append((a[i], b[i], a[j], c[i]))
    return np.array(kinds, dtype=bool), np.array(quads, dtype=complex).reshape(-1, 4)


def tile(params: PenroseParams) -> tuple[np.ndarray, np.ndarray]:
    """Unclipped rhombs of the deflated sun covering the inner rectangle: ``(is_thick, shapely polygons)``."""
    tri, steps = _sun(params)
    thick = np.zeros(10, bool)
    for _ in range(steps):
        thick, tri = _deflate(thick, tri)
    kinds, quads = _pair(thick, tri)
    return kinds, shapely.polygons(np.stack([quads.real, quads.imag], axis=-1))


def generate(params: PenroseParams) -> Pattern:
    """Build the Penrose pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    _validate(p)
    thick, rhombs = tile(p)
    cells = shapely.intersection(rhombs, inner)
    inside = shapely.area(cells) > 0
    holes = cells_to_holes(cells[inside], line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "edge_mm": round(p.edge_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "thick": int(np.count_nonzero(thick & inside)),
        "thin": int(np.count_nonzero(~thick & inside)),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "penrose", meta)
