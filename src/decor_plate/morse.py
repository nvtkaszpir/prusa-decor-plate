"""Morse: a customizable text in International Morse Code, repeated as one continuous stream over the sheet.

Sources: Wikipedia 'Morse code' (https://en.wikipedia.org/wiki/Morse_code) for the code table and
the timing, ITU-R Recommendation M.1677-1 'International Morse code'
(https://www.itu.int/rec/R-REC-M.1677-1-200910-I/) for the standard timing; generic procedure only.

The default ``text`` 'ORIGINAL PRUSA' encodes a product name (the Original Prusa printers; a
trademark of Prusa Research). It is only the default: any text of supported characters works.

Timing (ITU), with one unit ``u = unit_mm``: dot = 1 u of white, dash = 3 u, gap between the
elements of a character = 1 u of black, between characters 3 u, between words 7 u. Dots are round
holes of diameter ``u``, dashes are rounded slots ``3 u`` long and ``u`` tall. The message is
repeated with a word gap between repetitions and flows along straight *tracks* of whole units, one
track after another, so the code covers the whole inner area (rule 4.4). An element that does not
fit the rest of a track moves to the next track; the gap in front of it is kept at the start of
that track (1, 3 or 7 units of leading black), so every track decodes on its own: the leading gap
says whether the track continues a character, starts a character or starts a word.

Layouts (``P = u + line_mm`` is the track pitch; neighbouring tracks are ``line_mm`` of black apart):

* ``rows``: horizontal tracks read left to right, top to bottom.
* ``boustrophedon``: like ``rows``, but every second row reads right to left (ox-turning).
* ``columns``: vertical tracks read top to bottom, left to right.
* ``spiral_rows``: one rectangular spiral of tracks read clockwise from the top-left corner inwards;
  each side of each turn is a track.
* ``staggered``: like ``rows``, but every second row is shifted by half a unit, so the hole edges of
  neighbouring rows interleave like a brick bond instead of lining up on one unit grid.

Supported characters: letters (case-insensitive), digits and ``. , ? ' ! / ( ) & : ; = + - _ " $ @``;
any whitespace separates words. Other characters raise ``ValueError`` naming them.

Why the contest rules hold: holes are ``u`` wide (>= min_gap) and sit on tracks ``u`` tall; along
a track holes are >= 1 u (>= min_feature) apart, and tracks are ``line_mm`` (>= min_feature) apart
and ``line_mm`` inside the inner rectangle. Holes are disjoint convex shapes inside the solid inner
rectangle, so the material stays one region with the frame.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import shapely

from decor_plate.geometry import coords, hole_pattern, inner_bounds
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

Layout = Literal["rows", "boustrophedon", "columns", "spiral_rows", "staggered"]

QUAD_SEGS = 8
"""Segments per quarter circle of the rounded hole ends."""

EPS_MM = 1e-6
"""Slack when counting whole units on a track."""

DOT, DASH = 1, 3
INTRA_GAP, CHAR_GAP, WORD_GAP = 1, 3, 7
"""ITU timing in units."""

CODE: dict[str, str] = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.", "H": "....",
    "I": "..", "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---", "P": ".--.",
    "Q": "--.-", "R": ".-.", "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "'": ".----.", "!": "-.-.--", "/": "-..-.",
    "(": "-.--.", ")": "-.--.-", "&": ".-...", ":": "---...", ";": "-.-.-.", "=": "-...-",
    "+": ".-.-.", "-": "-....-", "_": "..--.-", '"': ".-..-.", "$": "...-..-", "@": ".--.-.",
}  # fmt: skip
"""International Morse Code (ITU letters, digits and punctuation plus the common ! & ; _ $)."""


@dataclass(frozen=True)
class MorseParams:
    text: str = "ORIGINAL PRUSA"  # message, repeated (letters, digits, basic punctuation)
    layout: Layout = "rows"  # how the stream of tracks is laid out
    unit_mm: float = 3.0  # Morse unit: dot length, hole height, gap between elements
    line_mm: float = 2.0  # black between neighbouring tracks
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


Track = tuple[float, float, float, float, int]
"""``(x, y, dx, dy, units)``: start of the centre line, unit direction, length in whole units."""


def elements(text: str) -> list[tuple[int, int]]:
    """One repetition of ``text`` as ``(gap_before, length)`` pairs in units; the first gap is a word gap."""
    words = text.upper().split()
    if not words:
        raise ValueError("text has no characters to encode; use e.g. text='SOS'")
    bad = sorted({c for c in "".join(text.split()) if c.upper() not in CODE})
    if bad:
        raise ValueError(
            f"unsupported characters {''.join(bad)!r} in text; use letters, digits and {''.join(CODE)[36:]}"
        )
    out: list[tuple[int, int]] = []
    for word in words:
        for c, char in enumerate(word):
            for s, symbol in enumerate(CODE[char]):
                gap = INTRA_GAP if s else CHAR_GAP if c else WORD_GAP
                out.append((gap, DOT if symbol == "." else DASH))
    return out


def _row_tracks(x0: float, y0: float, w: float, h: float, u: float, line: float, layout: str) -> list[Track]:
    """Horizontal tracks filling ``[x0, x0 + w] x [y0, y0 + h]`` with ``line`` of black around them."""
    pitch = u + line
    n = math.floor((h - 2 * line + line + EPS_MM) / pitch)
    shift = u / 2 if layout == "staggered" else 0.0
    units = math.floor((w - 2 * line - shift + EPS_MM) / u)
    if n < 1 or units < 1:
        return []
    top = y0 + (h - (n * pitch - line)) / 2
    left = x0 + (w - units * u - shift) / 2
    tracks: list[Track] = []
    for i in range(n):
        y = top + i * pitch + u / 2
        if layout == "boustrophedon" and i % 2:
            tracks.append((left + units * u, y, -1.0, 0.0, units))
        else:
            tracks.append((left + shift * (i % 2), y, 1.0, 0.0, units))
    return tracks


def _spiral_tracks(x0: float, y0: float, x1: float, y1: float, u: float, line: float) -> list[Track]:
    """Clockwise inward rectangular spiral: each side takes a ``u`` band off the remaining rectangle."""
    pitch = u + line
    X0, Y0, X1, Y1 = x0 + line, y0 + line, x1 - line, y1 - line
    tracks: list[Track] = []
    side = 0
    while X1 - X0 >= u - EPS_MM and Y1 - Y0 >= u - EPS_MM:
        if side == 0:  # top, rightwards
            tracks.append((X0, Y0 + u / 2, 1.0, 0.0, math.floor((X1 - X0 + EPS_MM) / u)))
            Y0 += pitch
        elif side == 1:  # right, downwards
            tracks.append((X1 - u / 2, Y0, 0.0, 1.0, math.floor((Y1 - Y0 + EPS_MM) / u)))
            X1 -= pitch
        elif side == 2:  # bottom, leftwards
            tracks.append((X1, Y1 - u / 2, -1.0, 0.0, math.floor((X1 - X0 + EPS_MM) / u)))
            Y1 -= pitch
        else:  # left, upwards
            tracks.append((X0 + u / 2, Y1, 0.0, -1.0, math.floor((Y1 - Y0 + EPS_MM) / u)))
            X0 += pitch
        side = (side + 1) % 4
    return tracks


def tracks(params: MorseParams) -> list[Track]:
    """The tracks of ``params.layout`` in reading order."""
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    u, line, layout = params.unit_mm, params.line_mm, params.layout
    if layout in ("rows", "boustrophedon", "staggered"):
        return _row_tracks(x0, y0, x1 - x0, y1 - y0, u, line, layout)
    if layout == "columns":  # rows of the transposed rectangle, transposed back
        return [(y, x, dy, dx, n) for x, y, dx, dy, n in _row_tracks(y0, x0, y1 - y0, x1 - x0, u, line, "rows")]
    if layout == "spiral_rows":
        return _spiral_tracks(x0, y0, x1, y1, u, line)
    raise ValueError(f"unknown layout {layout!r}; use rows, boustrophedon, columns, spiral_rows or staggered")


def _segments(stream: list[tuple[int, int]], track_list: list[Track], u: float) -> np.ndarray:
    """Centre-line end points ``(n, 2, 2)`` of the holes: the repeated stream poured into the tracks."""
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    k = 0
    for x, y, dx, dy, units in track_list:
        pos = 0
        while True:
            gap, length = stream[k % len(stream)]
            start = pos + gap if (k or pos) else 0  # the very first element starts the sheet without a gap
            if start + length > units:
                break
            a = (start + 0.5) * u
            b = (start + length - 0.5) * u
            segs.append(((x + dx * a, y + dy * a), (x + dx * b, y + dy * b)))
            pos = start + length
            k += 1
    return np.array(segs, dtype=float).reshape(-1, 2, 2)


def generate(params: MorseParams) -> Pattern:
    u, line = params.unit_mm, params.line_mm
    stream = elements(params.text)
    need_u = max(params.min_gap_mm, params.min_feature_mm)
    if u < need_u:
        raise ValueError(f"unit_mm {u:g} makes holes or gaps too thin; use unit_mm >= {need_u:g}")
    if line < params.min_feature_mm:
        raise ValueError(f"line_mm {line:g} is thinner than min_feature_mm; use line_mm >= {params.min_feature_mm:g}")
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    segs = _segments(stream, tracks(params), u)
    if len(segs) == 0:
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm is too small for unit_mm {u:g}; use a smaller unit_mm"
        )
    geoms = shapely.buffer(shapely.linestrings(segs), u / 2, quad_segs=QUAD_SEGS)
    dots = segs[:, 0, 0] == segs[:, 1, 0]
    dots &= segs[:, 0, 1] == segs[:, 1, 1]
    if dots.any():  # zero-length lines buffer to nothing: dots are circles
        geoms[dots] = shapely.buffer(shapely.points(segs[dots, 0]), u / 2, quad_segs=QUAD_SEGS)
    material = 1 - shapely.area(geoms).sum() / ((x1 - x0) * (y1 - y0))
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"inner material fraction {material:.1%} is outside {low:.0%}-{high:.0%};"
            " try a thinner line_mm or a larger unit_mm"
        )
    meta: dict[str, object] = {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(params).items()}
    return hole_pattern(
        params.width_mm, params.height_mm, params.frame_mm, [coords(g) for g in geoms], "morse", meta
    )
