"""Dithered picture or gradient: white circular dots on a square lattice, one bit per lattice point.

A tone image in ``[0, 1]`` (1 = white) is sampled at the centres of a square lattice of about
``pitch_mm`` that fits the inner rectangle exactly: ``n = floor(size / pitch)`` cells per axis,
stretched to ``size / n >= pitch``. The tone comes from a picture (grayscale, aspect-fill resized
and centre-cropped to the lattice) or from a built-in gradient (see ``_gradient``). It is dithered
to one bit with Floyd-Steinberg or Atkinson error diffusion or an 8x8 Bayer ordered matrix; every
white sample becomes a circular hole of ``dot_mm`` at its lattice point.

Why the contest rules hold:

* feature width: orthogonal neighbours are >= ``pitch`` apart and ``dot <= pitch - min_feature``,
  so the true circles are >= ``min_feature`` apart (diagonal neighbours even further); each dot is
  a polygon inscribed in its circle, so the material bridges are at least as wide. Dots sit at
  cell centres, so they stay >= ``min_feature / 2`` inside the inner rectangle and the frame;
* gap width: a dot's narrowest width ``dot * cos(pi / (4 * DOT_QUAD_SEGS))`` is kept >= ``min_gap``;
* connectivity: dots are disjoint convex holes inside the solid inner rectangle, so the material
  stays one region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from PIL import Image, ImageOps

from decor_plate.geometry import coords, hole_pattern, inner_bounds
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

DOT_QUAD_SEGS = 16
"""Segments per quarter circle of a dot polygon."""

INSCRIBED_WIDTH = math.cos(math.pi / (4 * DOT_QUAD_SEGS))
"""Narrowest width of a dot polygon relative to the true diameter."""

SPIRAL_ARMS = 3
"""Number of arms of the ``spiral`` gradient."""

SPIRAL_PERIOD_MM = 50.0
"""Radial distance between successive turns of one ``spiral`` arm."""

Kernel = tuple[tuple[int, int, float], ...]
"""Error-diffusion weights as ``(dx, dy, weight)``."""

KERNELS: dict[str, Kernel] = {
    "floyd": ((1, 0, 7 / 16), (-1, 1, 3 / 16), (0, 1, 5 / 16), (1, 1, 1 / 16)),
    "atkinson": ((1, 0, 1 / 8), (2, 0, 1 / 8), (-1, 1, 1 / 8), (0, 1, 1 / 8), (1, 1, 1 / 8), (0, 2, 1 / 8)),
}

KERNEL_REACH = 2
"""Largest ``|dx|`` / ``dy`` of any kernel: padding that keeps diffusion inside the array."""


@dataclass(frozen=True)
class DitherParams:
    image: str = ""  # path to a picture (any Pillow format); empty = built-in gradient
    method: Literal["floyd", "bayer", "atkinson"] = "floyd"  # dithering algorithm
    pitch_mm: float = 3.6  # dot lattice pitch (stretched up to fit the inner area exactly)
    dot_mm: float = 2.0  # white dot diameter (<= pitch - min_feature)
    gradient: Literal["radial", "linear", "spiral"] = "radial"  # built-in tone image when image is empty
    invert_tone: bool = False  # swap light and dark (dots where the picture is dark)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: DitherParams) -> None:
    min_dot = p.min_gap_mm / INSCRIBED_WIDTH
    if p.dot_mm < min_dot:
        raise ValueError(
            f"dot_mm {p.dot_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm once polygonised;"
            f" use dot_mm >= {math.ceil(min_dot * 100) / 100:g}"
        )
    if p.pitch_mm - p.dot_mm < p.min_feature_mm:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves a bridge thinner than min_feature {p.min_feature_mm:g} mm"
            f" between dots of {p.dot_mm:g} mm; use dot_mm <= {p.pitch_mm - p.min_feature_mm:g}"
            f" or pitch_mm >= {p.dot_mm + p.min_feature_mm:g}"
        )


def _lattice(bounds: tuple[float, float, float, float], pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres ``(xs, ys)`` of the square-ish lattice that tiles ``bounds`` exactly with steps >= ``pitch``."""
    x0, y0, x1, y1 = bounds
    span = min(x1 - x0, y1 - y0)
    if pitch > span:
        raise ValueError(f"inner area {span:g} mm is smaller than pitch_mm {pitch:g}; use pitch_mm <= {span:g}")
    cols, rows = math.floor((x1 - x0) / pitch), math.floor((y1 - y0) / pitch)
    xs = x0 + (np.arange(cols) + 0.5) * ((x1 - x0) / cols)
    ys = y0 + (np.arange(rows) + 0.5) * ((y1 - y0) / rows)
    return xs, ys


def _picture(path: str, cols: int, rows: int) -> np.ndarray:
    """(rows, cols) grayscale tone of the picture, aspect-filled and centre-cropped; 1 = white."""
    with Image.open(path) as img:
        gray = ImageOps.exif_transpose(img).convert("L")
    fitted = ImageOps.fit(gray, (cols, rows), method=Image.Resampling.LANCZOS)
    return np.asarray(fitted, dtype=float) / 255.0


def _gradient(kind: str, xs: np.ndarray, ys: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """Built-in tone at lattice centres ``xs`` (cols,) x ``ys`` (rows,); 1 = white."""
    x0, y0, x1, y1 = bounds
    x, y = np.meshgrid(xs - (x0 + x1) / 2, ys - (y0 + y1) / 2)
    r = np.hypot(x, y)
    match kind:
        case "radial":
            t = 1 - r / math.hypot((x1 - x0) / 2, (y1 - y0) / 2)
        case "linear":
            t = (x + (x1 - x0) / 2) / (x1 - x0)
        case "spiral":
            t = 0.5 + 0.5 * np.cos(SPIRAL_ARMS * np.arctan2(y, x) - 2 * math.pi * r / SPIRAL_PERIOD_MM)
        case _:
            raise ValueError(f"unknown gradient {kind!r}; use radial, linear or spiral")
    return np.clip(t, 0.0, 1.0)


def _diffuse(tone: np.ndarray, kernel: Kernel) -> np.ndarray:
    """Error-diffusion dither (row by row, left to right); True = white."""
    rows, cols = tone.shape
    k = KERNEL_REACH
    work = np.pad(tone, ((0, k), (k, k)))
    out = np.zeros(tone.shape, dtype=bool)
    for j in range(rows):
        for i in range(cols):
            old = work[j, i + k]
            new = 1.0 if old >= 0.5 else 0.0
            out[j, i] = new == 1.0
            err = old - new
            for dx, dy, w in kernel:
                work[j + dy, i + k + dx] += err * w
    return out


def _bayer(size: int) -> np.ndarray:
    """``size x size`` Bayer index matrix (``size`` a power of two), values ``0 .. size**2 - 1``."""
    m = np.zeros((1, 1), dtype=int)
    while m.shape[0] < size:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return m


def _ordered(tone: np.ndarray) -> np.ndarray:
    """8x8 Bayer ordered dither; True = white."""
    rows, cols = tone.shape
    threshold = (_bayer(8) + 0.5) / 64
    return tone > np.tile(threshold, (rows // 8 + 1, cols // 8 + 1))[:rows, :cols]


def _dither(method: str, tone: np.ndarray) -> np.ndarray:
    if method == "bayer":
        return _ordered(tone)
    if method not in KERNELS:
        raise ValueError(f"unknown method {method!r}; use floyd, bayer or atkinson")
    return _diffuse(tone, KERNELS[method])


def generate(params: DitherParams) -> Pattern:
    """Build the dither pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    xs, ys = _lattice(bounds, p.pitch_mm)
    cols, rows = len(xs), len(ys)

    tone = _picture(p.image, cols, rows) if p.image else _gradient(p.gradient, xs, ys, bounds)
    if p.invert_tone:
        tone = 1 - tone
    jj, ii = np.nonzero(_dither(p.method, tone))
    dots = shapely.buffer(shapely.points(xs[ii], ys[jj]), p.dot_mm / 2, quad_segs=DOT_QUAD_SEGS)
    holes = [coords(dot) for dot in dots]

    meta: dict[str, object] = {
        "image": p.image,
        "method": p.method,
        "pitch_x_mm": round((bounds[2] - bounds[0]) / cols, 4),
        "pitch_y_mm": round((bounds[3] - bounds[1]) / rows, 4),
        "dot_mm": round(p.dot_mm, 4),
        "gradient": p.gradient,
        "invert_tone": p.invert_tone,
        "cols": cols,
        "rows": rows,
        "dots": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "dither", meta)
