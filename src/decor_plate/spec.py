"""Prusa Decor Sheet contest constraints and the shared pattern model.

Source: https://blog.prusa3d.com/the-decor-sheet-contest-choose-the-next-design-and-win-a-usd-500-voucher/
(Official rules, section 4.4).

Coordinate convention: millimetres, origin at the top-left corner of the
sheet, x grows right, y grows down (same as SVG and raster images).
"Material" is the solid stencil part (rendered black by default); it must
form one connected region that includes the uncut perimeter frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SHEET_WIDTH_MM = 254.0
SHEET_HEIGHT_MM = 251.0
FRAME_MM = 5.0
MIN_FEATURE_MM = 1.5
MIN_GAP_MM = 1.5

Point = tuple[float, float]
Polygon = tuple[Point, ...]


@dataclass(frozen=True)
class Pattern:
    """A vector pattern: the material is the union of ``polygons`` (frame included) minus the union of ``holes``.

    Each hole must lie inside material that is covered by exactly one polygon (no overlapping
    material polygons under a hole), so a single nonzero-filled SVG path can express it.
    """

    width_mm: float
    height_mm: float
    polygons: tuple[Polygon, ...]
    name: str
    meta: dict[str, object] = field(default_factory=dict)
    holes: tuple[Polygon, ...] = ()
