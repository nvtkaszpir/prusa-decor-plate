"""Knotty wood: long black grain lines on white, parting around small eye-shaped knots.

The look of a hand-drawn plank: nearly straight grain lines run from edge to edge, and here and
there one line splits into an almond-shaped eye (two lids meeting in pointed corners) that holds a
dark pupil. The neighbouring lines bow around the eye and settle back within a few lines.

Construction (all lines are graphs ``y(x)`` sampled every ``GRID_MM``):

* line ``j`` starts at ``v_j = v_0 + j * pitch`` and is wobbled by slow waves and short ripples, the
  same smooth noise field read at every line's height, so neighbours wobble almost together;
* an eye of half-length ``a`` and half-height ``b`` sits on one line ``k`` and splits it into the lids
  ``y_k -+ b (1 - u^2)`` with ``u = (x - cx) / a``: a lens with pointed corners whose line continues
  on both sides;
* a line ``d`` mm (nominal) away from the eye is pushed away from it by
  ``(b - delta (d - pitch)) * (1 - (u / w)^2)^2`` with ``w = LID_SPREAD + SPREAD_GROWTH (d - pitch) / pitch``.
  At ``d = pitch`` the bump clears the lid (``(1 - u^2 / w^2)^2 >= 1 - u^2`` for ``w >= sqrt 2``), the
  amplitude falls by ``delta`` per mm and the bump only widens farther out, so neighbouring lines
  come at most ``delta * pitch`` closer than ``pitch``. ``delta`` is the slack left between ``pitch``
  and ``line + min_gap`` after the waves took theirs, so the white between lines stays open;
* eyes are placed at random with their areas of influence kept apart, so their pushes do not add up;
* the pupil is a tilted ellipse resting on one lid (so it is attached to the material); with
  ``pupil glint`` the larger pupils get a white highlight slit, the way the eyes of drawn knots do.

Why the contest rules hold: the black is the union of the lines (each ``line_mm`` wide, at least
the minimum feature), the lids and the pupils; the white regions between them are opened with a disk
of radius >= ``min_gap / 2`` (``strokes_to_holes``), which only removes white, so every remaining gap
is wide enough and no black is thinned. Every grain line runs from the left to the right edge of the
inner area, so it touches the frame; lids and pupils touch their grain line, and holes are simply
connected, so the material is one region.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import ndimage
from shapely import affinity, unary_union
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

GRID_MM = 0.5
"""Sampling step along the grain lines (and of the wave noise)."""

WAVE_MM = 1.5
"""Amplitude of the slow waves of the grain."""

WAVE_SIGMA_MM = (40.0, 70.0)
"""Smoothing (across, along the grain) of the slow waves."""

RIPPLE_MM = 0.25
"""Amplitude of the short ripples of the grain."""

RIPPLE_SIGMA_MM = (6.0, 20.0)
"""Smoothing (across, along the grain) of the ripples."""

EYE_RADIUS_MM = (2.8, 4.8)
"""Range of the eye half-height ``b`` (lid centreline above the eye's own grain line)."""

EYE_ELONGATION = (1.9, 2.7)
"""Range of the eye's half-length to half-height ratio ``a / b``."""

LID_SPREAD = 1.5
"""Half-width, in eye half-lengths, of the push on the lines next to the eye (>= sqrt 2 clears the lid)."""

SPREAD_GROWTH = 0.1
"""Widening of the push per pitch of distance from the eye, so farther lines bend more gently."""

GAP_MARGIN_MM = 0.1
"""Extra white kept between neighbouring lines on top of the minimum gap."""

SLACK_SHARE = 0.95
"""Share of the spare white between lines that the eyes may take by pushing lines together."""

MIN_SLACK_MM = 0.5
"""Smallest spare white between lines (``pitch - line - min_gap - GAP_MARGIN_MM``) the knots need to push lines."""

EXTRA_LINES = 2
"""Lines beyond the top and bottom edges; eyes only push lines away from themselves, so the wobble is all they cover."""

PUPIL_ALONG = 0.38
"""Pupil half-length as a fraction of the eye half-length."""

PUPIL_ACROSS = 0.7
"""Pupil half-height as a fraction of the eye's inner half-height (``b - line / 2``)."""

PUPIL_TILT_DEG = 20.0
"""Largest tilt of the pupil."""

GLINT_HALF_MM = 0.85
"""Half-width of the white highlight slit in a pupil (> the opening radius, so it survives)."""

GLINT_ALONG = 0.55
"""Highlight slit half-length as a fraction of the pupil half-length."""

GLINT_MARGIN_MM = 0.1
"""Extra black kept around the highlight slit on top of the minimum feature."""

PLACEMENT_ATTEMPTS = 6000
"""Random eye placements tried before settling for fewer eyes."""

EYE_QUAD_SEGS = 16
"""Quarter-circle segments of the pupil and highlight outlines."""

Pupil = Literal["glint", "solid", "none"]


@dataclass(frozen=True)
class KnotwoodParams:
    knots: int = 27  # eyes to place (fewer when the sheet is too small for them)
    pitch_mm: float = 4.0  # distance between neighbouring grain-line centrelines
    line_mm: float = 1.5  # black grain line width
    pupil: Pupil = "glint"  # glint (black pupil, larger ones with a white highlight) | solid (black pupil) | none (empty eye)
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class Eye:
    cx: float  # centre x
    line: int  # index of the grain line it sits on
    a: float  # half-length
    b: float  # half-height
    reach: float  # nominal distance (mm) at which its push on other lines fades out
    spread: float  # half-width (mm) of its push on the farthest line it moves


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _validate(p: KnotwoodParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    tightest = p.line_mm + p.min_gap_mm + GAP_MARGIN_MM
    if p.pitch_mm < tightest + MIN_SLACK_MM:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves no room between {p.line_mm:g} mm lines for the knots to push them;"
            f" use pitch_mm >= {_round_up(tightest + MIN_SLACK_MM):g}"
        )
    if p.knots < 0:
        raise ValueError(f"knots must be >= 0, got {p.knots}")


def _noise(shape: tuple[int, int], sigma_mm: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """Smooth periodic noise of unit peak magnitude; ``sigma_mm`` is (along y, along x)."""
    z = ndimage.gaussian_filter(rng.standard_normal(shape), (sigma_mm[0] / GRID_MM, sigma_mm[1] / GRID_MM), mode="wrap")
    return z / np.abs(z).max()


def _bump(t: np.ndarray) -> np.ndarray:
    """``(1 - t^2)^2`` on ``|t| < 1``, zero outside: a smooth bump of unit height."""
    t = np.minimum(np.abs(t), 1.0)
    return (1 - t * t) ** 2


def _place_eyes(
    p: KnotwoodParams, v: np.ndarray, bounds: tuple[float, float, float, float], delta: float, rng: np.random.Generator
) -> list[Eye]:
    """Up to ``p.knots`` eyes on the lines at nominal heights ``v`` whose areas of influence (ellipses) do not overlap."""
    x0, y0, x1, y1 = bounds
    eyes: list[Eye] = []
    for _ in range(PLACEMENT_ATTEMPTS):
        if len(eyes) == p.knots:
            break
        b = rng.uniform(*EYE_RADIUS_MM)
        a = b * rng.uniform(*EYE_ELONGATION)
        line = int(rng.integers(0, len(v)))
        if x1 - x0 <= 2 * a or not y0 + b + p.pitch_mm < v[line] < y1 - b - p.pitch_mm:
            continue
        cx = rng.uniform(x0 + a, x1 - a)
        reach = p.pitch_mm + b / delta
        spread = a * (LID_SPREAD + SPREAD_GROWTH * (reach - p.pitch_mm) / p.pitch_mm)
        if all(
            ((cx - e.cx) / (spread + e.spread)) ** 2 + ((v[line] - v[e.line]) / (reach + e.reach)) ** 2 > 1 for e in eyes
        ):
            eyes.append(Eye(cx, line, a, b, reach, spread))
    return eyes


def _pupil(eye: Eye, cy: float, lid_y: float, p: KnotwoodParams, rng: np.random.Generator) -> BaseGeometry:
    """Tilted pupil ellipse resting on the lid at ``lid_y`` (its centreline), with an optional highlight slit."""
    along = PUPIL_ALONG * eye.a
    across = PUPIL_ACROSS * (eye.b - p.line_mm / 2)
    tilt = rng.uniform(-PUPIL_TILT_DEG, PUPIL_TILT_DEG)
    shape: BaseGeometry = affinity.scale(Point(eye.cx, cy).buffer(1.0, quad_segs=EYE_QUAD_SEGS), along, across)
    if p.pupil == "glint" and across >= GLINT_HALF_MM + p.min_feature_mm + GLINT_MARGIN_MM:
        glint = Point(eye.cx, cy).buffer(1.0, quad_segs=EYE_QUAD_SEGS)
        shape = shape.difference(affinity.scale(glint, GLINT_ALONG * along, GLINT_HALF_MM))
    shape = affinity.rotate(shape, tilt, origin=(eye.cx, cy))
    _, top, _, bottom = shape.bounds
    return affinity.translate(shape, 0.0, lid_y - (bottom if lid_y > cy else top))


def generate(params: KnotwoodParams) -> Pattern:
    """Build the knotty wood pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = bounds
    xs = np.linspace(x0, x1, max(2, round((x1 - x0) / GRID_MM) + 1))

    tightest = p.line_mm + p.min_gap_mm + GAP_MARGIN_MM
    count = math.ceil((y1 - y0) / p.pitch_mm) + 1 + 2 * EXTRA_LINES
    v = y0 + (rng.uniform(0.0, 1.0) - EXTRA_LINES) * p.pitch_mm + p.pitch_mm * np.arange(count)

    rows = np.arange(v[0], v[-1] + GRID_MM, GRID_MM)
    field = WAVE_MM * _noise((len(rows), len(xs)), WAVE_SIGMA_MM, rng)
    field += RIPPLE_MM * _noise((len(rows), len(xs)), RIPPLE_SIGMA_MM, rng)
    wobble = field[np.rint((v - v[0]) / GRID_MM).astype(int)]
    # Slack per mm of nominal distance left to the eyes after the waves pushed neighbours together.
    squeeze = max(0.0, float((wobble[:-1] - wobble[1:]).max()))
    delta = SLACK_SHARE * (p.pitch_mm - tightest - squeeze) / p.pitch_mm
    eyes = _place_eyes(p, v, bounds, delta, rng)
    y = v[:, None] + wobble
    lids = np.zeros_like(y)
    for eye in eyes:
        u = (xs - eye.cx) / eye.a
        lids[eye.line] += eye.b * np.maximum(1 - u * u, 0.0)
        for j in range(count):
            d = abs(j - eye.line) * p.pitch_mm
            amp = eye.b - delta * (d - p.pitch_mm)
            if j != eye.line and amp > 0:
                width = LID_SPREAD + SPREAD_GROWTH * (d - p.pitch_mm) / p.pitch_mm
                y[j] += math.copysign(amp, j - eye.line) * _bump(u / width)

    paths = [
        LineString(np.column_stack([xs, y[j] + side * lids[j]]))
        for j in range(count)
        for side in ((-1, 1) if lids[j].any() else (0,))
    ]
    black: list[BaseGeometry] = [path.buffer(p.line_mm / 2, cap_style="flat") for path in paths]
    if p.pupil != "none":
        for eye in eyes:
            ix = int(np.argmin(np.abs(xs - eye.cx)))
            row, half = y[eye.line], lids[eye.line]
            lens = ShapelyPolygon(np.column_stack([np.r_[xs, xs[::-1]], np.r_[row - half, (row + half)[::-1]]])).buffer(0)
            side = rng.choice((-1.0, 1.0))
            black.append(_pupil(eye, float(row[ix]), float(row[ix] + side * half[ix]), p, rng).intersection(lens))

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(
        unary_union(black), inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    meta: dict[str, object] = {
        "knots": len(eyes),
        "pitch_mm": round(p.pitch_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "pupil": p.pupil,
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "knotwood", meta)
