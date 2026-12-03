"""Halftone dot screen: white circular holes on a hexagonal lattice, sized by a smooth tone field.

Dot centres sit on a hexagonal lattice of ``pitch_mm`` centred on the sheet. A tone
``t(x, y)`` in ``[0, 1]`` (see ``FIELDS``) sets each dot diameter ``d = t * (pitch - line)``;
dots below ``min_dot_mm`` are dropped, leaving solid material.

Why the contest rules hold:

* feature width: neighbouring centres are ``pitch`` apart and every ``d <= pitch - line``, so
  the true circles are >= ``line`` apart; each dot is a polygon inscribed in its circle (or a
  subset of it), so the material bridges are at least as wide;
* gap width: a full dot is an inscribed polygon whose narrowest width ``d * cos(pi / (4 * QUAD_SEGS))``
  is kept >= ``min_gap``; a dot crossing the inner-rectangle edge is clipped to it and opened
  with a disk of radius > ``min_gap / 2``, which drops slivers;
* connectivity: dots are disjoint convex holes inside the solid inner rectangle, so the
  material stays one region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely

from decor_plate.geometry import QUAD_SEGS, coords, fillet_radius, hole_pattern, inner_bounds, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

WAVE_PERIOD_MM = 80.0
"""Wavelength of the ``wave`` field along x."""

RIPPLE_PERIOD_MM = 60.0
"""Distance between neighbouring rings of the ``ripple`` field."""

INSCRIBED_WIDTH = math.cos(math.pi / (4 * QUAD_SEGS))
"""Narrowest width of a buffered circle polygon relative to the true diameter."""


@dataclass(frozen=True)
class HalftoneParams:
    # distance between dot centres
    pitch_mm: float = 6.0
    # minimum black bridge between neighbouring dots
    line_mm: float = 1.8
    # tone field shaping dot sizes
    field: Literal["radial", "linear", "wave", "ripple"] = "ripple"
    # smallest dot drawn (smaller tones are dropped -> solid black)
    min_dot_mm: float = 1.6
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: HalftoneParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.min_dot_mm < p.min_gap_mm:
        raise ValueError(
            f"min_dot_mm {p.min_dot_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm;"
            f" use min_dot_mm >= {p.min_gap_mm:g}"
        )
    if p.pitch_mm - p.line_mm < p.min_dot_mm:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} minus the {p.line_mm:g} mm bridge leaves no dot of min_dot_mm {p.min_dot_mm:g};"
            f" use pitch_mm >= {p.line_mm + p.min_dot_mm:g}"
        )


def _centres(bounds: tuple[float, float, float, float], pitch: float, reach: float) -> np.ndarray:
    """(N, 2) hexagonal lattice centred on ``bounds``, keeping centres within ``reach`` of the rectangle."""
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    row = pitch * math.sqrt(3) / 2
    ni = math.ceil(((x1 - x0) / 2 + reach) / pitch) + 1
    nj = math.ceil(((y1 - y0) / 2 + reach) / row)
    ii, jj = np.meshgrid(np.arange(-ni, ni + 1), np.arange(-nj, nj + 1))
    xs = (cx + (ii + (jj % 2) / 2) * pitch).ravel()
    ys = (cy + jj * row).ravel()
    keep = (xs > x0 - reach) & (xs < x1 + reach) & (ys > y0 - reach) & (ys < y1 + reach)
    return np.column_stack([xs[keep], ys[keep]])


def _tone(field: str, xy: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """Tone in ``[0, 1]`` at each centre; 1 = largest dot."""
    x0, y0, x1, y1 = bounds
    x, y = xy[:, 0], xy[:, 1]
    r = np.hypot(x - (x0 + x1) / 2, y - (y0 + y1) / 2)
    match field:
        case "radial":
            t = 1 - r / math.hypot((x1 - x0) / 2, (y1 - y0) / 2)
        case "linear":
            t = (x - x0 + y - y0) / (x1 - x0 + y1 - y0)
        case "wave":
            t = 0.5 + 0.5 * np.sin(2 * math.pi * (x - x0) / WAVE_PERIOD_MM)
        case "ripple":
            t = 0.5 + 0.5 * np.cos(2 * math.pi * r / RIPPLE_PERIOD_MM)
        case _:
            raise ValueError(f"unknown field {field!r}; use radial, linear, wave or ripple")
    return np.clip(t, 0.0, 1.0)


def generate(params: HalftoneParams) -> Pattern:
    """Build the halftone pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    inner = shapely.box(*bounds)

    span = p.pitch_mm - p.line_mm
    xy = _centres(bounds, p.pitch_mm, span / 2)
    diameters = _tone(p.field, xy, bounds) * span
    drawn = diameters >= max(p.min_dot_mm, p.min_gap_mm / INSCRIBED_WIDTH)
    circles = shapely.buffer(shapely.points(xy[drawn]), diameters[drawn] / 2, quad_segs=QUAD_SEGS)
    full = shapely.covers(inner, circles)

    radius = fillet_radius(0.0, p.min_gap_mm)
    holes: list[Polygon] = []
    for circle, inside in zip(circles, full, strict=True):
        if inside:
            holes.append(coords(circle))
        else:
            holes.extend(open_holes([circle.intersection(inner)], inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm))

    meta: dict[str, object] = {
        "pitch_mm": round(p.pitch_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "field": p.field,
        "dots": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "halftone", meta)
