"""Digits: random digits 0-9 in a 5x7 dot-matrix "ASCII" font, cut as white pixels over the whole sheet.

The font, the layouts, the styles and why the contest rules hold are described in ``asciifont``.
The digits are seeded random, and along every reading direction (across and down; ``staggered``
also both zig-zag diagonals; ``columns`` down and across) no digit equals another within two places
(so no 88, 666 or 1111 anywhere) and the hate-code numbers 14 and 18 never appear (rule 5.2,
``asciifont.safe_fill``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from decor_plate.asciifont import Layout, Origin, Style, pattern, safe_fill
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

DIGITS = "0123456789"

BANNED = ("14", "18")
"""Number codes that must not appear along any reading direction (repeats such as 88 are excluded anyway)."""


@dataclass(frozen=True)
class DigitsParams:
    style: Style = "dotmatrix"  # dotmatrix (round dots) | blocks (rounded squares) | stencil (merged strokes)
    layout: Layout = "grid"  # grid | staggered (alternate rows shifted half a character) | columns (offset columns)
    pixel_mm: float = 3.2  # smallest pixel pitch (stretched up so the pixel grid fits the inner area exactly)
    seed: int = 0  # random digits (and column offsets)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def draw(rng: np.random.Generator, lines: list[list[Origin]], layout: Layout) -> list[str]:
    """A safe random digit string per reading line."""
    return safe_fill(rng, lines, layout, DIGITS, BANNED)


def generate(params: DigitsParams) -> Pattern:
    """Build the digits pattern; raises ``ValueError`` if the contest rules cannot be met."""
    return pattern(params, "digits", draw)
