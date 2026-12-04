"""Op-art waves: horizontal black lines from frame to frame, displaced by a smooth 2D field.

Line ``i`` is the polyline ``y = y_i + D(x, y_i)`` sampled every ``SAMPLE_MM``. The rest heights
``y_i`` split the inner height into equal white gaps (the frame edges count as neighbour lines) and
``D`` is one of the displacement fields below, with ``dx``, ``dy`` measured from the sheet centre,
``A = amplitude_mm`` and ``k = 2 pi / wavelength_mm``:

* ``bulge``: a Gaussian lens ``D = A (dy / s) exp((1 - (dx^2 + dy^2) / s^2) / 2)`` with
  ``s = BULGE_SIGMA * wavelength``; lines spread apart over the centre and crowd around it, so the
  middle seems to swell towards the viewer;
* ``ripple``: sine waves whose amplitude follows a radial cosine, ``D = A sin(k dx) (1 + cos(k r)) / 2``,
  so rings of strong and calm waves spread from the centre;
* ``sine``: ``D = A sin(k (dx + dy / SINE_PHASE_SPAN))``, the phase turning once per
  ``SINE_PHASE_SPAN`` wavelengths of height, so the crests drift diagonally;
* ``zigzag``: the hard-edged chevron of op-art line paintings, a triangle wave
  ``D = A tri(k dx)`` peaking at the centre, stroked with mitred joins so the apexes stay sharp; its
  slope ``4 A / wavelength`` tilts the bands, so the spacing check below limits the amplitude;
* ``interference``: two sines of equal wavelength, the second turned by ``INTERFERENCE_ANGLE``,
  ``D = A / 2 (sin(k dx) + sin(k (dx cos a + dy sin a)))``; where they cancel the lines lie flat and
  where they agree they swing fully, so moiré beat bands cross the sheet diagonally
  (https://en.wikipedia.org/wiki/Moir%C3%A9_pattern);
* ``chirp``: a linear chirp (https://en.wikipedia.org/wiki/Chirp),
  ``D = A sin(k (dx + dx^2 / (2 L)))`` with ``L = CHIRP_SPAN * wavelength``; the local wavenumber
  ``k (1 + dx / L)`` grows steadily, so the waves tighten from left to right.

Why the contest rules hold:

* feature and gap width: lines are ``line_mm`` wide strokes around the sampled polylines, and
  neighbouring polylines are measured to stay >= ``line_mm + min_gap_mm`` apart (``ValueError``
  otherwise). Lines are graphs over x that never cross, so a line two rows away is farther still;
* connectivity: every line starts and ends ``frame / 2`` deep inside the side frames, so each stroke is
  attached to the frame; the white regions between strokes are opened with a disk of radius >=
  ``min_gap / 2`` and are simply connected (see ``decor_plate.geometry``), so the material stays one
  region and every white gap is wide enough. Mitred zigzag strokes are vertical translates of one band
  (the mitre tip sits on the vertical bisector at the same vertical half-thickness as the segments), so
  their white gaps are the centre-line distance minus ``line_mm`` as well.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import shapely

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

SAMPLE_MM = 0.5
"""Spacing of the polyline vertices along x."""

BULGE_SIGMA = 1 / 3
"""Width of the bulge's Gaussian lens per wavelength."""

SINE_PHASE_SPAN = 6.0
"""Wavelengths of height over which the sine style's phase turns once."""

INTERFERENCE_ANGLE = math.pi / 3
"""Angle between the two interfering sine waves; beat bands repeat every ``wavelength / (2 sin(angle / 2))``."""

CHIRP_SPAN = 3.0
"""Chirp length in wavelengths: the local wavenumber changes by ``k`` over this distance."""

SUGGEST_STEPS = 12
"""Bisection steps when searching the largest amplitude that keeps the lines apart."""

Field = Callable[[np.ndarray, np.ndarray, float, float], np.ndarray]


@dataclass(frozen=True)
class WavesParams:
    pitch_mm: float = 5.0  # vertical distance between line centres (fitted so all white gaps are equal)
    line_mm: float = 2.0  # black line width
    amplitude_mm: float = 6.0  # maximum vertical displacement of a line
    wavelength_mm: float = 80.0  # wave period along x (bulge: lens width, three Gaussian sigmas)
    style: Literal["bulge", "ripple", "sine", "zigzag", "interference", "chirp"] = "bulge"  # lens, radial ripple, drifting sine, chevron, moiré beats or linear chirp
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _bulge(dx: np.ndarray, dy: np.ndarray, amplitude: float, wavelength: float) -> np.ndarray:
    sigma = BULGE_SIGMA * wavelength
    return amplitude * (dy / sigma) * np.exp((1 - (dx**2 + dy**2) / sigma**2) / 2)


def _ripple(dx: np.ndarray, dy: np.ndarray, amplitude: float, wavelength: float) -> np.ndarray:
    k = 2 * math.pi / wavelength
    return amplitude * np.sin(k * dx) * (1 + np.cos(k * np.hypot(dx, dy))) / 2


def _sine(dx: np.ndarray, dy: np.ndarray, amplitude: float, wavelength: float) -> np.ndarray:
    k = 2 * math.pi / wavelength
    return amplitude * np.sin(k * (dx + dy / SINE_PHASE_SPAN))


def _zigzag(dx: np.ndarray, dy: np.ndarray, amplitude: float, wavelength: float) -> np.ndarray:
    t = dx / wavelength + 0.5  # crest (largest displacement) at the centre
    return amplitude * (1 - 4 * np.abs(t - np.floor(t) - 0.5))


def _interference(dx: np.ndarray, dy: np.ndarray, amplitude: float, wavelength: float) -> np.ndarray:
    k = 2 * math.pi / wavelength
    turned = dx * math.cos(INTERFERENCE_ANGLE) + dy * math.sin(INTERFERENCE_ANGLE)
    return amplitude / 2 * (np.sin(k * dx) + np.sin(k * turned))


def _chirp(dx: np.ndarray, dy: np.ndarray, amplitude: float, wavelength: float) -> np.ndarray:
    k, span = 2 * math.pi / wavelength, CHIRP_SPAN * wavelength
    return amplitude * np.sin(k * (dx + dx**2 / (2 * span)))


FIELDS: dict[str, Field] = {
    "bulge": _bulge,
    "ripple": _ripple,
    "sine": _sine,
    "zigzag": _zigzag,
    "interference": _interference,
    "chirp": _chirp,
}


def _fit(p: WavesParams) -> tuple[int, float]:
    """Line count and fitted pitch: ``n`` lines and ``n + 1`` equal white gaps fill the inner height.

    With the frame edges as neighbour lines, ``(n + 1) * pitch == inner_h + line``; ``n`` is rounded
    down, so the fitted pitch never shrinks below the requested one (unless not even one line fits).
    """
    _, y0, _, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    span = y1 - y0 + p.line_mm
    n = max(1, int(span / p.pitch_mm) - 1)
    return n, span / (n + 1)


def centerlines(params: WavesParams) -> np.ndarray:
    """Sampled line centres (shapely ``LineString`` array, top to bottom), each ``frame / 2`` deep in both side frames."""
    p = params
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    n, pitch = _fit(p)
    reach = p.frame_mm / 2
    xs = np.linspace(x0 - reach, x1 + reach, math.ceil((x1 - x0 + 2 * reach) / SAMPLE_MM) + 1)
    rest = (y0 - p.line_mm / 2 + pitch * np.arange(1, n + 1))[:, np.newaxis]
    ys = rest + FIELDS[p.style](xs - (x0 + x1) / 2, rest - (y0 + y1) / 2, p.amplitude_mm, p.wavelength_mm)
    return shapely.linestrings(np.stack([np.broadcast_to(xs, ys.shape), ys], axis=-1))


def neighbour_spacing(lines: np.ndarray) -> float:
    """Smallest distance between neighbouring centre lines (infinite for a single line)."""
    return float(shapely.distance(lines[:-1], lines[1:]).min(initial=math.inf))


def _validate(p: WavesParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.amplitude_mm < 0:
        raise ValueError(f"amplitude_mm must be >= 0, got {p.amplitude_mm:g}")
    if p.wavelength_mm <= 0:
        raise ValueError(f"wavelength_mm must be > 0, got {p.wavelength_mm:g}")
    if p.style not in FIELDS:
        raise ValueError(f"style must be one of {', '.join(FIELDS)}, got {p.style!r}")
    need = p.line_mm + p.min_gap_mm
    if p.pitch_mm < need:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves white gaps of {p.pitch_mm - p.line_mm:g} mm, below min_gap"
            f" {p.min_gap_mm:g} mm; use pitch_mm >= {need:g}"
        )
    if _fit(p)[1] < need:
        raise ValueError(
            f"height {p.height_mm:g} mm leaves no room inside the frame for one {p.line_mm:g} mm line"
            f" between {p.min_gap_mm:g} mm gaps"
        )


def _max_amplitude(p: WavesParams, need: float) -> float:
    """Largest amplitude on a 0.1 mm grid keeping neighbouring lines ``need`` apart (amplitude 0 always does)."""
    lo, hi = 0.0, p.amplitude_mm
    for _ in range(SUGGEST_STEPS):
        mid = (lo + hi) / 2
        if neighbour_spacing(centerlines(replace(p, amplitude_mm=mid))) >= need:
            lo = mid
        else:
            hi = mid
    return math.floor(lo * 10) / 10


def generate(params: WavesParams) -> Pattern:
    """Build the waves pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    lines = centerlines(p)
    need = p.line_mm + p.min_gap_mm
    spacing = neighbour_spacing(lines)
    if spacing < need:
        raise ValueError(
            f"{p.style} waves bring neighbouring lines {spacing:.3f} mm apart (centre to centre), below"
            f" line_mm + min_gap_mm = {need:g} mm; use amplitude_mm <= {_max_amplitude(p, need):g},"
            " a larger wavelength_mm or a larger pitch_mm"
        )

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    joins = "mitre" if p.style == "zigzag" else "round"
    strokes = shapely.union_all(shapely.buffer(lines, p.line_mm / 2, cap_style="flat", join_style=joins))
    holes = strokes_to_holes(strokes, inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "lines": len(lines),
        "pitch_mm": round(_fit(p)[1], 4),
        "line_mm": round(p.line_mm, 4),
        "amplitude_mm": round(p.amplitude_mm, 4),
        "wavelength_mm": round(p.wavelength_mm, 4),
        "style": p.style,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "waves", meta)
