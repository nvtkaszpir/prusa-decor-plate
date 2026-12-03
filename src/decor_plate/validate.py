"""Raster validation of a rendered pattern against the contest rules.

All checks work on a boolean mask (True = material) at a known DPI.

Minimum width checks (``min_feature`` / ``min_gap``) use a morphological
opening with a disk of radius ``r = min / 2`` built from Euclidean distance
transforms (fast even at 6000x6000 px). Pixels removed by the opening
(the *residue*) are either legitimate wedges cut off sharp convex corners or
parts of features thinner than the minimum. A 90 degree corner wedge has a
maximal inscribed radius of ``(sqrt(2) - 1) / (sqrt(2) + 1) * r ~= 0.17 r``,
whereas a too-thin feature leaves residue as thick as the feature itself
(inscribed radius close to ``r`` for near-miss widths). A pixel is therefore
reported as a violation only where the residue is thicker than
``max(0.3 r, 1 px)``.

The radius is shrunk by half a pixel so that features of exactly the minimum
width pass whichever way rasterization rounds them (1.5 mm may come out one
pixel narrower). The flip side is a resolution limit: only widths more than
~1 px below the minimum are reliably flagged, e.g. <= 1.4 mm at 254 dpi and
< 1.15 mm at 150 dpi. Validate at >= 300 dpi to catch near misses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
)

MM_PER_INCH = 25.4
# Radius tolerance absorbing rasterization rounding of exactly-minimum features.
RADIUS_TOLERANCE_PX = 0.5
# Residue thicker than this fraction of r is a real violation (corner wedges reach ~0.17 r).
RESIDUE_RADIUS_FRACTION = 0.3
COVERAGE_RANGE = (0.05, 0.95)
MAX_LISTED_ISLANDS = 3


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class Report:
    checks: tuple[Check, ...]

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def __str__(self) -> str:
        lines = [f"[{'PASS' if c.ok else 'FAIL'}] {c.name}: {c.detail}" for c in self.checks]
        lines.append(f"RESULT: {'PASS' if self.ok else 'FAIL'}")
        return "\n".join(lines)


def validate(
    mask: np.ndarray,
    dpi: float,
    *,
    width_mm: float = SHEET_WIDTH_MM,
    height_mm: float = SHEET_HEIGHT_MM,
    frame_mm: float = FRAME_MM,
    min_feature_mm: float = MIN_FEATURE_MM,
    min_gap_mm: float = MIN_GAP_MM,
) -> Report:
    """Run every contest check on ``mask`` (True = material) rendered at ``dpi``."""
    mask = np.asarray(mask, dtype=bool)
    px_per_mm = dpi / MM_PER_INCH
    frame_px = max(math.floor(frame_mm * px_per_mm) - 1, 0)
    return Report(
        (
            _check_dimensions(mask, px_per_mm, width_mm, height_mm),
            _check_frame(mask, frame_px),
            _check_connectivity(mask, px_per_mm, frame_px),
            _check_coverage(mask, frame_px),
            _check_min_width("min_feature", mask, px_per_mm, min_feature_mm, material=True),
            _check_min_width("min_gap", mask, px_per_mm, min_gap_mm, material=False),
        )
    )


def _bbox_mm(rows: slice, cols: slice, px_per_mm: float) -> str:
    return (
        f"x {cols.start / px_per_mm:.1f}-{cols.stop / px_per_mm:.1f} mm, "
        f"y {rows.start / px_per_mm:.1f}-{rows.stop / px_per_mm:.1f} mm"
    )


def _check_dimensions(mask: np.ndarray, px_per_mm: float, width_mm: float, height_mm: float) -> Check:
    expected = (round(height_mm * px_per_mm), round(width_mm * px_per_mm))
    h, w = mask.shape
    detail = (
        f"{w}x{h} px = {w / px_per_mm:.2f}x{h / px_per_mm:.2f} mm "
        f"(expected {expected[1]}x{expected[0]} px = {width_mm:g}x{height_mm:g} mm)"
    )
    return Check("dimensions", mask.shape == expected, detail)


def _inner(mask: np.ndarray, frame_px: int) -> np.ndarray:
    h, w = mask.shape
    return mask[frame_px : h - frame_px, frame_px : w - frame_px]


def _check_frame(mask: np.ndarray, frame_px: int) -> Check:
    inner = _inner(mask, frame_px)
    band_px = mask.size - inner.size
    missing = band_px - (np.count_nonzero(mask) - np.count_nonzero(inner))
    if missing:
        return Check("frame", False, f"{missing} of {band_px} px in the {frame_px} px border band are not material")
    return Check("frame", True, f"{frame_px} px border band is solid material")


def _check_connectivity(mask: np.ndarray, px_per_mm: float, frame_px: int) -> Check:
    # Default 2-D structure is 4-connectivity: diagonal pixel contact is not a physical bridge.
    labels, count = ndimage.label(mask)
    if count == 0:
        return Check("connectivity", False, "no material at all")
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    h, w = mask.shape
    border = np.concatenate((labels[0], labels[h - 1], labels[:, 0], labels[:, w - 1]))
    on_border = np.unique(border[border > 0])
    if on_border.size == 0:
        return Check("connectivity", False, f"{count} material components, none touches the sheet edge/frame")
    main = on_border[np.argmax(sizes[on_border])]
    sizes[main] = 0
    islands = np.flatnonzero(sizes)
    if islands.size == 0:
        return Check("connectivity", True, "material is one connected region including the frame")
    largest = islands[np.argsort(sizes[islands])[::-1][:MAX_LISTED_ISLANDS]]
    objects = ndimage.find_objects(labels, max_label=int(largest.max()))
    boxes = "; ".join(
        f"{sizes[i]} px at {_bbox_mm(*objects[i - 1], px_per_mm)}" for i in largest
    )
    return Check("connectivity", False, f"{islands.size} floating island(s), largest: {boxes}")


def _check_coverage(mask: np.ndarray, frame_px: int) -> Check:
    inner = _inner(mask, frame_px)
    if inner.size == 0:
        return Check("coverage", False, "no area inside the frame")
    fraction = np.count_nonzero(inner) / inner.size
    low, high = COVERAGE_RANGE
    ok = low <= fraction <= high
    return Check("coverage", ok, f"inner material fraction {fraction:.1%} (allowed {low:.0%}-{high:.0%})")


def _check_min_width(
    name: str, mask: np.ndarray, px_per_mm: float, min_mm: float, *, material: bool
) -> Check:
    radius_px = min_mm / 2 * px_per_mm - RADIUS_TOLERANCE_PX
    threshold_px = max(RESIDUE_RADIUS_FRACTION * radius_px, 1.0)
    pad = math.ceil(radius_px) + 2
    # Outside the sheet counts as material, so the image border never creates thin features or gaps.
    padded = np.pad(mask, pad, constant_values=True)
    shape = padded if material else ~padded
    eroded = ndimage.distance_transform_edt(shape) > radius_px
    opened = ndimage.distance_transform_edt(~eroded) <= radius_px
    residue = shape & ~opened
    del eroded, opened
    rows, cols = np.nonzero(residue.any(axis=1))[0], np.nonzero(residue.any(axis=0))[0]
    if rows.size == 0:
        return Check(name, True, f"ok (all >= {min_mm:g} mm)")
    # Measure residue thickness only on its bounding box (residue is usually sparse).
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = residue[r0:r1, c0:c1]
    cores = ndimage.distance_transform_edt(np.pad(crop, 1, constant_values=False))[1:-1, 1:-1] > threshold_px
    if not cores.any():
        return Check(name, True, f"ok (all >= {min_mm:g} mm)")
    # Report the whole residue pieces that contain a too-thick core, i.e. the entire thin feature.
    labels, _ = ndimage.label(crop)
    vr, vc = np.nonzero(np.isin(labels, np.unique(labels[cores])))
    top, left = r0 - pad, c0 - pad
    box = _bbox_mm(
        slice(top + vr.min(), top + vr.max() + 1), slice(left + vc.min(), left + vc.max() + 1), px_per_mm
    )
    kind = "material" if material else "gap"
    return Check(name, False, f"{vr.size} px of {kind} narrower than {min_mm:g} mm at {box}")
