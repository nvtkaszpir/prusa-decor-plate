"""Punchcard: punched cards, pianola rolls, Jacquard chains, paper tape and music-box discs as hole fields.

Sources: the idea of a sheet filled with punched records comes from the shimmers sketch-book index,
sketch 'punchcard' (https://dgtized.github.io/shimmers/; idea only, no code); the media follow
Wikipedia 'Punched card' (https://en.wikipedia.org/wiki/Punched_card), 'Piano roll'
(https://en.wikipedia.org/wiki/Piano_roll), 'Jacquard machine'
(https://en.wikipedia.org/wiki/Jacquard_machine), 'Punched tape'
(https://en.wikipedia.org/wiki/Punched_tape) and 'Music box' (https://en.wikipedia.org/wiki/Music_box).

All data is random (seeded); nothing encodes text or music.

Media (``pitch`` = hole pitch ``p``, black between holes ``g = min_feature + MARGIN_MM``, hole width ``w = p - g``):

* ``ibm_card``: 12-row cards of ``IBM_COLUMNS`` columns of upright ``w x 2w`` slots, 1-5 punches per
  column, each card with its rounded top-left corner cut; cards tiled in brick-offset rows.
* ``piano_roll``: vertical lanes of slots of random length (whole cells), rolls of ``ROLL_LANES``
  lanes separated by a lane of tracking dots.
* ``jacquard``: chain of cards with 8 rows of round holes, a large peg hole at both ends and a row
  of lacing holes between cards.
* ``paper_tape``: alternating 5- and 8-level tape strips with a row of small sprocket holes and
  random blank leader runs.
* ``music_box``: hex-packed discs with a centre hole, concentric lanes of dots and a ring of drive
  holes at the rim.

Why the contest rules hold: every hole sits in its own cell of a grid of pitch ``p`` (or on a ring
whose chord and radial steps are >= ``p``), so neighbouring holes keep >= ``g`` >= min_feature of
black; larger holes (pegs, centres, corner cuts) occupy cells kept empty around them. Every hole is
>= ``w`` >= min_gap wide. Holes are disjoint convex shapes kept >= ``g`` inside the solid inner
rectangle, so the material stays one region with the frame. Holes cut by the inner border are dropped.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Point, box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import coords, hole_pattern, inner_bounds
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

MARGIN_MM = 0.1
"""Extra width over min_feature / min_gap absorbing rasterisation and polygonised circles."""

QUAD_SEGS = 8
"""Segments per quarter circle of round holes."""

IBM_COLUMNS = 16
IBM_ROWS = 12
ROLL_LANES = 16
JACQUARD_DATA = 24
JACQUARD_ROWS = 8
DISC_RADIUS_PITCHES = 12
"""Music-box disc radius in pitches."""


@dataclass(frozen=True)
class PunchcardParams:
    medium: Literal["ibm_card", "piano_roll", "jacquard", "paper_tape", "music_box"] = "ibm_card"  # punched medium
    pitch_mm: float = 4.0  # hole pitch (hole width = pitch - min_feature)
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _circle(x: float, y: float, d: float) -> ShapelyPolygon:
    return Point(x, y).buffer(d / 2, quad_segs=QUAD_SEGS)


def _ibm(rng: np.random.Generator, p: float, w: float, g: float, W: float, H: float, min_gap: float) -> list:
    rp = 2 * w + g
    m = p
    cw, ch = IBM_COLUMNS * p + 2 * m, IBM_ROWS * rp + 2 * m
    leg = 2 * m - math.sqrt(2) * g - MARGIN_MM
    r = min_gap / 2 + MARGIN_MM
    corner = ShapelyPolygon([(0, 0), (leg, 0), (0, leg)]).buffer(-r).buffer(r, quad_segs=QUAD_SEGS)
    holes = []
    for k in range(-1, int(H // (ch + g)) + 2):
        oy = k * (ch + g)
        ox0 = -(k % 2) * (cw + g) / 2
        for c in range(-1, int(W // (cw + g)) + 2):
            ox = ox0 + c * (cw + g)
            if not corner.is_empty:
                holes.append(shapely.affinity.translate(corner, ox, oy))
            for col in range(IBM_COLUMNS):
                n = rng.choice(np.arange(1, 6), p=[0.1, 0.25, 0.3, 0.2, 0.15])
                x = ox + m + col * p + g / 2
                for row in rng.choice(IBM_ROWS, size=n, replace=False):
                    y = oy + m + row * rp + g / 2
                    holes.append(box(x, y, x + w, y + 2 * w))
    return holes


def _roll(rng: np.random.Generator, p: float, w: float, g: float, W: float, H: float) -> list:
    holes = []
    rows = int(H // p) + 1
    for lane in range(int(W // p) + 1):
        x = lane * p + g / 2
        if lane % (ROLL_LANES + 1) == ROLL_LANES:
            holes.extend(_circle(x + w / 2, j * p + p / 2, w) for j in range(0, rows, 2))
            continue
        j = int(rng.integers(0, 6))
        while j < rows:
            length = int(rng.choice([1, 2, 3, 4, 6, 8, 12, 16]))
            holes.append(box(x, j * p + g / 2, x + w, (j + length) * p - g / 2))
            j += length + int(rng.choice([1, 1, 1, 2, 3, 5]))
    return holes


def _jacquard(rng: np.random.Generator, p: float, w: float, W: float, H: float) -> list:
    cols = JACQUARD_DATA + 4 + 1  # pegs 2 + data + pegs 2 + blank
    rows = JACQUARD_ROWS + 1  # data + lacing row
    holes = []
    for k in range(int(H // (rows * p)) + 1):
        oy = k * rows * p
        for c in range(int(W // (cols * p)) + 1):
            ox = c * cols * p
            for px in (ox + p, ox + (JACQUARD_DATA + 3) * p):
                holes.append(_circle(px, oy + JACQUARD_ROWS / 2 * p, p))
            for i in range(JACQUARD_DATA):
                x = ox + (i + 2.5) * p
                for j in np.flatnonzero(rng.random(JACQUARD_ROWS) < 0.6):
                    holes.append(_circle(x, oy + (j + 0.5) * p, w))
                if i % 6 in (1, 4):
                    holes.append(_circle(x, oy + (JACQUARD_ROWS + 0.5) * p, w))
    return holes


def _tape(rng: np.random.Generator, p: float, w: float, W: float, H: float, sprocket: float) -> list:
    holes = []
    y = 0.0
    eight = bool(rng.integers(2))
    cols = int(W // p) + 1
    while y < H:
        above, below = (3, 5) if eight else (2, 3)
        lanes = above + 1 + below
        blank = False
        for i in range(cols):
            if rng.random() < (0.3 if blank else 0.02):
                blank = not blank
            x = (i + 0.5) * p
            holes.append(_circle(x, y + (above + 0.5) * p, sprocket))
            if blank:
                continue
            bits = rng.random(lanes) < 0.65
            for j in np.flatnonzero(bits):
                if j != above:
                    holes.append(_circle(x, y + (j + 0.5) * p, w))
        y += (lanes + 2) * p
        eight = not eight
    return holes


def _discs(rng: np.random.Generator, p: float, w: float, W: float, H: float) -> list:
    R = DISC_RADIUS_PITCHES * p
    dx, dy = 2 * R + p, (2 * R + p) * math.sqrt(3) / 2
    holes = []
    for k in range(int(H // dy) + 2):
        cy = k * dy
        for c in range(-1, int(W // dx) + 2):
            cx = c * dx + (k % 2) * dx / 2
            holes.append(_circle(cx, cy, 2 * p))
            r = 2 * p
            while r <= R - 2 * p + 1e-9:
                n = int(2 * math.pi / (2 * math.asin(p / (2 * r))))
                phase = rng.random() * 2 * math.pi / n
                for t in np.flatnonzero(rng.random(n) < 0.6):
                    a = phase + 2 * math.pi * t / n
                    holes.append(_circle(cx + r * math.cos(a), cy + r * math.sin(a), w))
                r += p
            rd = R - p / 2
            n = int(2 * math.pi * rd / (3 * p))
            for t in range(n):
                a = 2 * math.pi * t / n
                holes.append(_circle(cx + rd * math.cos(a), cy + rd * math.sin(a), w))
    return holes


def generate(params: PunchcardParams) -> Pattern:
    p = params.pitch_mm
    g = params.min_feature_mm + MARGIN_MM
    w = p - g
    need = params.min_gap_mm + params.min_feature_mm + 2 * MARGIN_MM
    if w < params.min_gap_mm + MARGIN_MM:
        raise ValueError(
            f"pitch_mm {p:g} gives holes {w:g} mm wide with {g:g} mm of black;"
            f" use pitch_mm >= {math.ceil(need * 100) / 100:g}"
        )
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    W, H = x1 - x0, y1 - y0
    if min(W, H) < 2 * p + 2 * g:
        raise ValueError(f"inner area {W:g} x {H:g} mm is too small for pitch_mm {p:g}; use a smaller pitch_mm")
    rng = np.random.default_rng(params.seed)
    sprocket = max(params.min_gap_mm + MARGIN_MM, 0.7 * w)
    medium = params.medium
    if medium == "ibm_card":
        holes = _ibm(rng, p, w, g, W, H, params.min_gap_mm)
    elif medium == "piano_roll":
        holes = _roll(rng, p, w, g, W, H)
    elif medium == "jacquard":
        holes = _jacquard(rng, p, w, W, H)
    elif medium == "paper_tape":
        holes = _tape(rng, p, w, W, H, sprocket)
    elif medium == "music_box":
        holes = _discs(rng, p, w, W, H)
    else:
        raise ValueError(f"unknown medium {medium!r}; use ibm_card, piano_roll, jacquard, paper_tape or music_box")
    # drop holes cut by the inner border (kept g inside it)
    geoms = shapely.transform(np.array(holes, dtype=object), lambda xy: xy + (x0, y0))
    keep = box(x0 + g, y0 + g, x1 - g, y1 - g)
    geoms = geoms[shapely.covers(keep, geoms)]
    if geoms.size == 0:
        raise ValueError(f"no holes fit the inner area with pitch_mm {p:g}; use a smaller pitch_mm")
    meta: dict[str, object] = {
        k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(params).items()
    }
    return hole_pattern(
        params.width_mm, params.height_mm, params.frame_mm, [coords(h) for h in geoms], "punchcard", meta
    )
