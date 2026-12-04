"""Weaving draft drawdowns: threading x tie-up x treadling rendered as white float slots.

A handweaving draft has three parts: the *threading* (which shaft each warp end is drawn through),
the *tie-up* (which shafts each treadle raises) and the *treadling* (which treadle is pressed for
each weft pick).  The drawdown is the cloth they produce: in pick ``r`` and end ``c`` the warp is on
top exactly when the treadle of that pick raises the shaft of that end,
``D[r, c] = tieup[threading[c], treadling[r]]``.

Rendering: the inner area is a grid of ``thread_mm`` cells (one per end x pick).  Every vertical
run of warp-up cells in a column is one tall slot (a warp float), every horizontal run of weft-up
cells in a row one wide slot (a weft float).  These slots tile the grid exactly, and
``cells_to_holes`` insets each by ``line_mm / 2``, so the black is the network of slot borders —
the union of the boundaries of a rectangle tiling, which is always one connected region with the
frame — and float length reads as slot length.  The draft repeats over the whole sheet.

Sources and references (ideas only, no code copied):
- Wikimedia Commons, Category:Geometric patterns / Weaving patterns:
  https://commons.wikimedia.org/wiki/Category:Geometric_patterns
- Handweaving draft notation: https://en.wikipedia.org/wiki/Weaving#Draft and
  https://www.handweaving.net/ (draft archive: twills, overshot, huck lace, waffle, bird's eye)
- M. P. Davison, *A Handweaver's Pattern Book* (1944) — classic 4-shaft drafts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from shapely.geometry import box

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Draft = Literal["diamond_twill", "broken_twill", "goose_eye", "overshot", "waffle", "huck_lace", "bird_eye"]
DRAFTS: tuple[str, ...] = Draft.__args__  # type: ignore[attr-defined]


@dataclass(frozen=True)
class WeavedraftParams:
    draft: Draft = "diamond_twill"  # which threading / tie-up / treadling draft to weave
    thread_mm: float = 3.4  # cell pitch (one warp end / weft pick)
    line_mm: float = 1.6  # black line between floats
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _point(n: int) -> list[int]:
    """Point (mirrored straight) draw 0..n-1..1."""
    return list(range(n)) + list(range(n - 2, 0, -1))


def _twill(shafts: int, ups: list[int]) -> np.ndarray:
    """Twill tie-up ``[shaft, treadle]``: treadle t raises shafts per the up/down run lengths ``ups``, shifted by t."""
    row: list[bool] = []
    for k, n in enumerate(ups):
        row += [k % 2 == 0] * n
    assert len(row) == shafts
    return np.array([[row[(s - t) % shafts] for t in range(shafts)] for s in range(shafts)])


def _tieup(sets: list[set[int]], shafts: int) -> np.ndarray:
    """Tie-up from the set of shafts each treadle raises."""
    return np.array([[s in raised for raised in sets] for s in range(shafts)])


def draft_parts(draft: str) -> tuple[list[int], np.ndarray, list[int]]:
    """(threading, tie-up[shaft, treadle], treadling) of one repeat; shafts and treadles 0-based."""
    if draft == "diamond_twill":
        threading = _point(8)
        return threading, _twill(8, [3, 1, 1, 3]), threading
    if draft == "broken_twill":
        return [0, 1, 3, 2], _twill(4, [2, 2]), [0, 1, 2, 3]
    if draft == "goose_eye":
        threading = [0, 1, 2, 3, 0, 1, 2, 3, 2, 1, 0, 3, 2, 1]
        return threading, _twill(4, [2, 2]), threading
    if draft == "bird_eye":
        threading = _point(4)
        return threading, _twill(4, [3, 1]), threading
    if draft == "overshot":
        # Blocks on adjacent shaft pairs A=12, B=23, C=34, D=41; treadle k raises the pair *opposite* block k,
        # so the pattern weft floats over the block being woven.
        blocks = [(0, 4), (1, 2), (2, 4), (3, 2), (2, 4), (1, 2)]
        threading: list[int] = []
        treadling: list[int] = []
        for b, n in blocks:
            threading += [b, (b + 1) % 4] * n
            treadling += [b] * (2 * n)
        sets = [{(k + 2) % 4, (k + 3) % 4} for k in range(4)]
        return threading, _tieup(sets, 4), treadling
    if draft == "waffle":
        # Point draw on 5 shafts with a staircase tie-up: nested squares of growing floats.
        threading = _point(5)
        sets = [{0} | set(range(t + 1, 5)) if t else {0} for t in range(5)]
        return threading, _tieup(sets, 5), threading
    if draft == "huck_lace":
        # 5-end units A = 1 2 1 2 1, B = 3 4 3 4 3 (shafts 1/3 tabby-like, 2/4 carry the floats).
        threading = [0, 1, 0, 1, 0, 2, 3, 2, 3, 2]
        sets = [{0, 2}, {1, 3}, {1, 2}, {0, 3}]
        treadling = [0, 2, 0, 2, 0, 1, 3, 1, 3, 1]
        return threading, _tieup(sets, 4), treadling
    raise ValueError(f"draft must be one of {', '.join(DRAFTS)}, got {draft!r}")


def drawdown(threading: list[int], tieup: np.ndarray, treadling: list[int]) -> np.ndarray:
    """Drawdown ``[pick, end]``: True where the warp is up."""
    return tieup[np.ix_(threading, treadling)].T


def _runs(line: np.ndarray, state: bool) -> list[tuple[int, int]]:
    """Half-open index ranges of maximal runs equal to ``state``."""
    out: list[tuple[int, int]] = []
    start = None
    for i, v in enumerate(line.tolist() + [not state]):
        if v == state and start is None:
            start = i
        elif v != state and start is not None:
            out.append((start, i))
            start = None
    return out


def float_slots(d: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Slots ``(col0, row0, col1, row1)`` (half-open cells): vertical warp floats and horizontal weft floats."""
    slots = [(c, a, c + 1, b) for c in range(d.shape[1]) for a, b in _runs(d[:, c], True)]
    slots += [(a, r, b, r + 1) for r in range(d.shape[0]) for a, b in _runs(d[r], False)]
    return slots


def _validate(p: WeavedraftParams) -> None:
    if p.draft not in DRAFTS:
        raise ValueError(f"draft must be one of {', '.join(DRAFTS)}, got {p.draft!r}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} < min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}")
    if p.thread_mm <= 0:
        raise ValueError(f"thread_mm must be > 0, got {p.thread_mm}")
    need = p.line_mm + max(p.min_gap_mm, 2 * fillet_radius(0.0, p.min_gap_mm))
    if p.thread_mm < need:
        raise ValueError(
            f"thread_mm {p.thread_mm:g} leaves slots narrower than min_gap {p.min_gap_mm:g} mm after "
            f"line_mm {p.line_mm:g}; use thread_mm >= {math.ceil(need * 10) / 10:g} or a thinner line_mm"
        )


def generate(params: WeavedraftParams) -> Pattern:
    """Build the drawdown pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nx, ny = max(1, round((x1 - x0) / p.thread_mm)), max(1, round((y1 - y0) / p.thread_mm))
    cw, ch = (x1 - x0) / nx, (y1 - y0) / ny
    need = p.line_mm + p.min_gap_mm
    if min(cw, ch) < need:
        raise ValueError(f"inner area too small for thread_mm {p.thread_mm:g}; use a larger sheet or thread_mm")
    threading, tieup, treadling = draft_parts(p.draft)
    unit = drawdown(threading, tieup, treadling)
    d = np.tile(unit, (ny // unit.shape[0] + 1, nx // unit.shape[1] + 1))[:ny, :nx]
    cells = [box(x0 + a * cw, y0 + b * ch, x0 + c * cw, y0 + e * ch) for a, b, c, e in float_slots(d)]
    holes = cells_to_holes(
        cells, line_mm=p.line_mm, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    meta: dict[str, object] = {
        "draft": p.draft,
        "thread_mm": round(p.thread_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "ends": nx,
        "picks": ny,
        "repeat": [int(unit.shape[1]), int(unit.shape[0])],
        "floats": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "weavedraft", meta)
