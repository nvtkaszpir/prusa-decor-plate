"""Letters: random capital letters A-Z in a 5x7 dot-matrix "ASCII" font, cut as white pixels over the whole sheet.

The font, the layouts, the styles and why the contest rules hold are described in ``asciifont``.

Word-safety rule: letters next to each other, horizontally or vertically, are either both vowels
(``AEIOUY``) or both consonants, so no pronounceable word (and so no word, offensive or not) can be
spelled in any reading direction. Rows, columns and the staggered neighbours all chain every glyph
to every other, so the whole sheet uses one seeded class: vowels with probability ``VOWEL_CHANCE``
(``grid`` only, see ``VOWEL_LAYOUTS``), otherwise consonants. On top of that no letter equals another
within two places along any reading direction (across and down; ``staggered`` also both zig-zag
diagonals; ``columns`` down and across), so no SS, HH, KKK or XXX reads anywhere, and the consonant
acronyms and vowel-only words of ``BANNED`` never appear along any of them (rule 5.2, ``asciifont.safe_fill``).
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

VOWELS = "AEIOUY"
CONSONANTS = "BCDFGHJKLMNPQRSTVWXZ"

VOWEL_CHANCE = 0.3
"""Probability that a sheet uses vowels only (otherwise consonants only), in the layouts of ``VOWEL_LAYOUTS``."""

VOWEL_LAYOUTS = ("grid",)
"""Layouts where the six vowels can be placed safely; ``staggered`` (three reading directions) and
``columns`` (each glyph meets two glyphs of the next column) leave too few vowels free, so they use
consonants only."""

BANNED = (
    "WTF", "FCK", "FK", "STFU", "GTFO", "NSFW", "BDSM", "FML", "DTF", "SMD", "CNT", "FGT", "NGR", "SHT", "PRN",
    "YO", "OY", "YA", "YE", "OI", "IOU", "OUI", "EAU",
)  # fmt: skip
"""Consonant acronyms and vowel-only words that must not appear along any reading direction."""


@dataclass(frozen=True)
class LettersParams:
    style: Style = "dotmatrix"  # dotmatrix (round dots) | blocks (rounded squares) | stencil (merged strokes)
    layout: Layout = "grid"  # grid | staggered (alternate rows shifted half a character) | columns (offset columns)
    pixel_mm: float = 3.2  # smallest pixel pitch (stretched up so the pixel grid fits the inner area exactly)
    seed: int = 0  # random letters, vowel/consonant lines (and column offsets)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def draw(rng: np.random.Generator, lines: list[list[Origin]], layout: Layout) -> list[str]:
    """A safe random letter string per reading line, the whole sheet all vowels or all consonants."""
    alphabet = VOWELS if layout in VOWEL_LAYOUTS and rng.random() < VOWEL_CHANCE else CONSONANTS
    return safe_fill(rng, lines, layout, alphabet, BANNED)


def generate(params: LettersParams) -> Pattern:
    """Build the letters pattern; raises ``ValueError`` if the contest rules cannot be met."""
    return pattern(params, "letters", draw)
