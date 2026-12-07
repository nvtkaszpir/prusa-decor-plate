"""Ocean: sea waves drawn as white strokes in a black sheet.

``sea`` picks the scene (``scale_mm`` sets its near wave size):

- ``swell``: open-ocean swell seen in perspective. Rows of wave crests run across the sheet; each
  crest is a tapered crescent (pointed at both ends, arching towards the horizon). The horizon sits
  above the sheet, so row pitch, crest length and crest width shrink linearly with the distance from
  it, as on a ground plane seen from above the water: large, widely spaced crests at the bottom
  (near), small dense ones at the top (far). Crest lengths, breaks and offsets are random.
- ``curl``: curling breaking waves after Hokusai's Great Wave off Kanagawa. Rows of tall waves rise
  along a back slope and curl over into a logarithmic spiral; dashed inner bands run parallel to the
  lip (each band ends where the next turn of the spiral would crowd it), and hooked foam fingers
  (claws) reach out from the lip in the direction of the curl. Waves are painted back to front, each
  one blacking out what lies behind its body, so nearer waves overlap farther ones.
- ``glitter``: a sunlit, choppy sea: short glints (crescent arcs bulging up or down, and lenses) on
  perspective rows, small and dense far away and larger near by, crowded and longer in a central sun
  path that narrows towards the horizon, sparse beside it.
- ``wake``: a ship's Kelvin wake seen from above. The crests of a point disturbance moving on deep
  water are the curves ``x = A cos t (1 + sin^2 t)``, ``y = A sin t cos^2 t`` (lengths along and
  across the course, ``A`` a multiple of the transverse wavelength); they cusp at
  ``sin^2 t = 1 / 3``, on the lines ``atan(1 / sqrt 8) = 19.47`` degrees from the course that bound
  the wake wedge. The transverse parts (between the cusps) are strokes curving across the wedge that
  widen towards the cusps, where the real wave is highest; short divergent parts run on from each
  cusp back towards the course. A turbulent wash of foam flecks follows the course behind the hull,
  and small ripples dot the calm water outside the wedge. (Lord Kelvin, On ship waves, 1887;
  https://en.wikipedia.org/wiki/Kelvin_wake_pattern.)
- ``surf``: beach swash seen from above. Wavy, scalloped wave-front lines cross the sheet, each
  trailing a band of lacy, reticulated foam left by the receding wave: the edges of a Voronoi diagram
  of seeds that thin out with the distance behind the front, its strands narrowing and breaking up
  (dropped edges merge foam holes), its holes rounded; smooth sand (black) separates the foam bands.

Every scene is painted into the ``fieldholes`` raster (white strokes, and black where a nearer wave
or the wash hides what lies behind). As in ``metaballs`` the white is opened with a disk of
min_gap / 2, the black with a disk of min_feature / 2 (both plus a margin covering the contour
smoothing), every black component is joined to the frame by the bridges of a minimum spanning tree
(the foam lace and touching strokes enclose black; the bridges cut their strands at the narrowest
necks) and the white is opened again. The white regions are vectorised (exteriors only), clipped to
the inner rectangle, opened with a disk of radius >= min_gap / 2, and holes closer than min_feature
are trimmed apart, larger first. So the holes are disjoint, simply connected, at least min_gap wide,
>= min_feature apart and inside the inner rectangle, and the material is one region together with the
frame. Strokes are at least ``stroke_mm`` wide and laid out ``line_mm`` apart, so the cleanup rarely
has to merge, cut or trim them.

Implemented from scratch for this project.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import Voronoi
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import RASTER_MM, join_black, opening, radius_px, regions, separate_holes
from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Sea = Literal["swell", "curl", "glitter", "wake", "surf"]
Bounds = tuple[float, float, float, float]

DEFAULT_SCALE_MM: dict[Sea, float] = {"swell": 40.0, "curl": 70.0, "glitter": 28.0, "wake": 22.0, "surf": 56.0}
"""Near wave size per sea when ``scale_mm`` is 0: swell row pitch x 2, curl wave height, glitter row pitch x 3,
wake transverse wavelength, surf distance between wave fronts."""

SCALE_FLOOR: dict[Sea, float] = {"swell": 16.0, "curl": 40.0, "glitter": 12.0, "wake": 12.0, "surf": 30.0}
"""Smallest ``scale_mm`` per sea for 2 mm strokes 1.5 mm apart (it grows with ``stroke_mm + line_mm``)."""

FLOOR_SPACING_MM = 3.5
"""``stroke_mm + line_mm`` that ``SCALE_FLOOR`` is given for."""

STROKE_MARGIN_MM = 0.2
"""Extra white width beyond the raster opening, so the thinnest strokes survive the cleanup."""

RIBBON_POINTS = 24
"""Centre-line points of a crescent, glint, claw or crest."""

HORIZON = 0.25
"""Distance of the horizon above the inner top edge, as a fraction of the inner height (swell, glitter):
the top rows are ``HORIZON / (1 + HORIZON) = 0.2`` times the size of the bottom rows."""

ROW_JITTER = 0.15
"""Random row pitch change and vertical crest offset, as a fraction of the row pitch (swell, glitter)."""

SWELL_ROW = 0.5
"""Row pitch of the swell at the bottom of the sheet, as a fraction of ``scale_mm``."""

SWELL_CREST = (1.5, 4.0)
"""Crest length range in row pitches."""

SWELL_BREAK = (0.15, 0.9)
"""Break between two crests of a row in row pitches."""

SWELL_WIDTH = 0.28
"""Widest part of a crest as a fraction of its row pitch."""

SWELL_BOW = (0.05, 0.2)
"""Height of a crest's arch above its ends as a fraction of its row pitch."""

SWELL_SKEW = 0.6
"""Largest shift of a crest's widest part towards one end (fraction of the width profile)."""

GLITTER_ROW = 0.3
"""Row pitch of the glitter at the bottom of the sheet, as a fraction of ``scale_mm``."""

GLITTER_PATH = (0.06, 0.2)
"""Half-width of the sun path at the top and at the bottom of the sheet, as a fraction of the inner width."""

GLITTER_LENGTH = (0.25, 0.6)
"""Glint length range as a fraction of ``scale_mm`` (row-scaled) beside the sun path; up to ``1 + GLITTER_GLARE``
times that in it."""

GLITTER_GLARE = 3.0
"""Extra glint length in the middle of the sun path, in multiples of the length beside it."""

GLITTER_LEAST = 4.0
"""Shortest glint in glint thicknesses."""

GLITTER_BREAK = (0.02, 0.2)
"""Gap after a glint as a fraction of ``scale_mm`` (row-scaled) in the sun path."""

GLITTER_SPARSE = 12.0
"""How much wider the gaps between glints grow beside the sun path."""

GLITTER_FILL = 0.7
"""Largest share of a row's free height a glint in the sun path is thick (the rest lets it arch)."""

GLITTER_KINDS = (0.45, 0.25)
"""Shares of crests (arching up) and troughs (sagging down) among the glints; the rest are lenses."""

CURL_CENTRE = (0.3, 0.6)
"""Spiral centre of a curl in wave heights, from the middle of its foot (x forward, y up)."""

CURL_RADIUS = 0.4
"""Radius of the lip spiral at its start on the back of the crest, in wave heights."""

CURL_START = math.radians(125)
"""Polar angle (from the spiral centre) of the lip's start on the back of the crest."""

CURL_SHRINK = 0.42
"""Radius factor of the lip spiral per turn."""

CURL_TURNS = 1.35
"""Turns of the lip spiral, from the back of the crest to its core."""

CURL_BODY = 1.15 * math.pi
"""Turn of the lip where the wave body's silhouette leaves it and drops to the foot."""

CURL_FOOT = -1.15
"""Start of the back slope, in wave heights behind the foot's middle."""

CURL_HANDLE = 0.45
"""Bezier handle length of the back slope at the foot and at the spiral start, in wave heights."""

CURL_LIFT = 0.02
"""Rise of the back slope's foot handle, in wave heights."""

CURL_FOOT_SHIFT = 1.3
"""How far an inner band's foot moves forward per mm it lies inside the lip."""

CURL_LIP = 1.4
"""Width of the lip in strokes (it narrows to one stroke over its last third, towards the core)."""

CURL_BAND = 0.07
"""Pitch of the inner bands in wave heights (never below one stroke plus one line and a margin)."""

CURL_BAND_MARGIN_MM = 0.5
"""Extra black between two inner bands beyond ``line_mm``."""

CURL_SHORTEST = 0.3
"""Inner bands whose spiral part would turn less than this (radians) are left out."""

CURL_DASH = (0.12, 0.35)
"""Dash length range of the inner bands in wave heights."""

CURL_CLAW = (0.08, 0.17)
"""Claw length range in wave heights (claws in the middle of the clawed span are the longest)."""

CURL_CLAW_PITCH = 0.085
"""Claw spacing along the lip in wave heights."""

CURL_CLAW_SPAN = (0.0, math.radians(200))
"""Range of the lip (turn from the lip start) carrying claws."""

CURL_HOOK = 1.1
"""How far a claw bends forward along the lip, relative to its length (at its tip)."""

CURL_ROW = 0.62
"""Row pitch of the curls in wave heights."""

CURL_PITCH = 1.7
"""Spacing of the curls along a row in wave heights."""

CURL_SIZE = (0.85, 1.15)
"""Random size factor of a curl."""

CURL_JITTER = (0.15, 0.08)
"""Random horizontal and vertical offset of a curl in wave heights."""

WAKE_CUSP = math.asin(1 / math.sqrt(3))
"""Crest parameter of the Kelvin cusps, where ``sin^2 t = 1 / 3``."""

WAKE_HALF_ANGLE = math.atan(1 / math.sqrt(8))
"""Half-angle of the Kelvin wedge (19.47 degrees)."""

WAKE_SHIP = (0.2, 0.07)
"""Ship position as fractions of the inner width and height from the inner top-left corner."""

WAKE_COURSE = math.radians(28)
"""Angle of the wake (behind the ship) from straight down, turning towards +x."""

WAKE_CUSP_GAP = 0.07
"""Parameter gap left between a transverse crest and its divergent crests at each cusp."""

WAKE_DIVERGENT = 1.3
"""Length of a divergent crest from its cusp back towards the course, in wavelengths."""

WAKE_WIDTH = (0.08, 0.15)
"""Widest part (at the cusp) of a transverse and of a divergent crest, as a fraction of the wavelength."""

WAKE_WASH = (2.5, 0.05)
"""Half-width of the centre-line wash at the stern (mm) and its growth per mm behind the ship."""

WAKE_FLECK = (0.8, 2.0)
"""Foam fleck length range in strokes (growing behind the ship)."""

WAKE_HULL = (6.0, 18.0)
"""Hull beam and length in mm."""

WAKE_WATER = (8.0, (5.0, 14.0), (4.0, 12.0))
"""Calm water outside the wedge: row pitch, dash length range and gap range of its horizontal dashes (mm)."""

SURF_FOAM = 0.62
"""Depth of the foam band behind a wave front as a fraction of ``scale_mm``."""

SURF_FRONT = 2.0
"""Wave-front line width in strokes."""

SURF_LOBE = (6.0, 11.0)
"""Width range of the scallops along a wave front (mm); they bulge a quarter of their width."""

SURF_CELL = (5.5, 12.0)
"""Foam cell spacing right behind the front and at the back of the foam band (mm)."""

SURF_STRAND = (1.3, 1.0)
"""Foam strand width right behind the front and at the back of the foam band, in strokes."""

SURF_DROP = (0.02, 0.4)
"""Share of foam strands dropped right behind the front and at the back of the foam band."""

SURF_BEND = 0.15
"""Largest sideways bow of a foam strand, as a fraction of its length."""

SURF_ROUND_MM = 1.6
"""Radius rounding the corners of the foam holes (an opening of the black)."""

SURF_SWAY = (0.08, 0.6)
"""Amplitude (fraction of ``scale_mm``) and typical wavelength (in inner widths) of a front's sway."""

SURF_SEED_TRIES = 30
"""Dart throws per foam seed kept."""


@dataclass(frozen=True)
class OceanParams:
    sea: Sea = "swell"  # swell (perspective crest rows) | curl (Hokusai breakers) | glitter (sunlit chop) | wake (ship's Kelvin wake) | surf (swash fronts with foam lace)
    scale_mm: float = 0.0  # near wave size; 0 picks the sea default (swell 40, curl 70, glitter 28, wake 22, surf 56)
    stroke_mm: float = 2.0  # white width of the thinnest strokes (far crests, bands, flecks, foam strands)
    line_mm: float = 1.5  # least black between two strokes
    seed: int = 0  # random seed of crest, glint, claw, fleck and foam layout
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def scale_mm(p: OceanParams) -> float:
    """Effective near wave size: ``scale_mm`` or the sea default."""
    return p.scale_mm or DEFAULT_SCALE_MM[p.sea]


def least_stroke_mm(p: OceanParams) -> float:
    """Narrowest stroke that survives the raster opening of the white."""
    return 2 * radius_px(p.min_gap_mm) * RASTER_MM + STROKE_MARGIN_MM


def _round_up(value: float) -> float:
    return math.ceil(value * 10 - 1e-9) / 10


def _validate(p: OceanParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    least = least_stroke_mm(p)
    if p.stroke_mm < least - 1e-9:
        raise ValueError(
            f"stroke_mm {p.stroke_mm:g} is narrower than the min gap {p.min_gap_mm:g} mm plus cleanup margins;"
            f" use stroke_mm >= {_round_up(least):g}"
        )
    if p.scale_mm < 0:
        raise ValueError(f"scale_mm must be >= 0 (0 picks the sea default), got {p.scale_mm:g}")
    floor = SCALE_FLOOR[p.sea] * max(1.0, (p.stroke_mm + p.line_mm) / FLOOR_SPACING_MM)
    if p.scale_mm and p.scale_mm < floor:
        raise ValueError(
            f"scale_mm {p.scale_mm:g} is too small for {p.sea} strokes {p.stroke_mm:g} mm wide and {p.line_mm:g} mm apart;"
            f" use scale_mm >= {_round_up(floor):g}"
        )


class _Canvas:
    """The ``fieldholes`` raster over the inner rectangle plus a black pad (the frame), painted with PIL."""

    def __init__(self, p: OceanParams) -> None:
        self.bounds: Bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
        x0, y0, x1, y1 = self.bounds
        nx, ny = round((x1 - x0) / RASTER_MM), round((y1 - y0) / RASTER_MM)
        self.pad = math.ceil(radius_px(p.min_feature_mm)) + 2  # deep enough for the frame to survive the black opening
        self.x = x0 + (np.arange(nx + 2 * self.pad) - self.pad + 0.5) * RASTER_MM
        self.y = y0 + (np.arange(ny + 2 * self.pad) - self.pad + 0.5) * RASTER_MM
        self.image = Image.new("L", (self.x.size, self.y.size), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.round_px = 0.0  # radius of an extra opening of the black (rounds hole corners)

    def _px(self, pts: np.ndarray) -> list[tuple[float, float]]:
        x0, y0, _, _ = self.bounds
        px = (np.asarray(pts) - (x0, y0)) / RASTER_MM + self.pad - 0.5
        return [(float(a), float(b)) for a, b in px]

    def polygon(self, pts: np.ndarray, white: bool = True) -> None:
        self.draw.polygon(self._px(pts), fill=255 if white else 0)

    def disk(self, centre: np.ndarray, radius: float, white: bool = True) -> None:
        ((cx, cy),) = self._px(np.array([centre]))
        r = radius / RASTER_MM
        self.draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255 if white else 0)

    def ribbon(self, pts: np.ndarray, widths: np.ndarray | float, white: bool = True) -> None:
        """A stroke along ``pts`` whose width follows ``widths`` (one quad per segment, so tight bends fill)."""
        d = np.gradient(pts, axis=0)
        n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
        half = (np.broadcast_to(widths, len(pts)) / 2)[:, None] * n
        left, right = pts + half, pts - half
        for i in range(len(pts) - 1):
            self.polygon(np.array([left[i], left[i + 1], right[i + 1], right[i]]), white)

    def white(self) -> np.ndarray:
        white = np.asarray(self.image) > 127
        if self.round_px:
            white = ~opening(~white, self.round_px)
        pad = self.pad
        white[:pad] = white[-pad:] = False
        white[:, :pad] = white[:, -pad:] = False
        return white


def _profile(u: np.ndarray, skew: float = 0.0) -> np.ndarray:
    """Width profile over ``u`` in [-1, 1]: 0 at both ends, 1 at its widest (shifted towards ``u = 1`` by ``skew``)."""
    w = (1 - u * u) * (1 + skew * u)
    return w / w.max()


def _crescent(cx: float, cy: float, half: float, width: float, bow: float, skew: float) -> np.ndarray:
    """Crescent ``2 * half`` long, its arch rising ``bow`` (sagging if negative), ``width`` thick in the middle.

    ``cy`` is the height of its pointed ends; the thickness is added on the convex side.
    """
    u = np.linspace(-1, 1, RIBBON_POINTS)
    x = cx + half * u
    base = cy - bow * (1 - u * u)
    outer = base - math.copysign(width, bow or 1.0) * _profile(u, skew)
    return np.column_stack([np.concatenate([x, x[::-1]]), np.concatenate([outer, base[::-1]])])


def _lens(cx: float, cy: float, half: float, width: float, skew: float) -> np.ndarray:
    """Lens ``2 * half`` long and ``width`` thick, its upper side more convex than its lower one."""
    u = np.linspace(-1, 1, RIBBON_POINTS)
    x = cx + half * u
    t = width * _profile(u, skew)
    return np.column_stack([np.concatenate([x, x[::-1]]), np.concatenate([cy - 0.65 * t, (cy + 0.35 * t)[::-1]])])


def _rows(bounds: Bounds, near_pitch: float, least_pitch: float, rng: np.random.Generator) -> Iterator[tuple[float, float, float]]:
    """Perspective rows from the bottom up: ``(y, size, pitch)``, ``size`` 1 at the inner bottom edge."""
    _, y0, _, y1 = bounds
    horizon = y0 - HORIZON * (y1 - y0)
    y = y1 + 0.5 * near_pitch
    while y > y0 - near_pitch:
        size = (y - horizon) / (y1 - horizon)
        pitch = max(near_pitch * size, least_pitch) * (1 + rng.uniform(-ROW_JITTER, ROW_JITTER))
        yield y, size, pitch
        y -= pitch


def _swell(p: OceanParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, _, x1, _ = canvas.bounds
    least = (p.stroke_mm + p.line_mm) / (1 - SWELL_BOW[1] - 2 * ROW_JITTER)
    for y, _, pitch in _rows(canvas.bounds, SWELL_ROW * scale_mm(p), least, rng):
        width = max(SWELL_WIDTH * pitch, p.stroke_mm)
        x = x0 - rng.uniform(0, SWELL_CREST[1]) * pitch
        while x < x1:
            length = rng.uniform(*SWELL_CREST) * pitch
            bow = rng.uniform(*SWELL_BOW) * pitch
            cy = y + rng.uniform(-ROW_JITTER, ROW_JITTER) * pitch + bow / 2
            canvas.polygon(_crescent(x + length / 2, cy, length / 2, width, bow, rng.uniform(-SWELL_SKEW, SWELL_SKEW)))
            x += length + max(rng.uniform(*SWELL_BREAK) * pitch, p.line_mm)


def _glitter(p: OceanParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    s = scale_mm(p)
    stroke = p.stroke_mm
    mid = (x0 + x1) / 2
    keep = 1 - 2 * ROW_JITTER
    for y, size, pitch in _rows(canvas.bounds, GLITTER_ROW * s, (stroke + p.line_mm) / keep, rng):
        room = max(pitch * keep - p.line_mm, stroke)  # height a glint may fill: its row less the jitter and a line
        t = min(max((y - y0) / (y1 - y0), 0.0), 1.0)
        path = (GLITTER_PATH[0] + (GLITTER_PATH[1] - GLITTER_PATH[0]) * t) * (x1 - x0)
        x = x0 - rng.uniform(0, 1) * s * size
        while x < x1:
            sun = math.exp(-(((x - mid) / path) ** 2))
            width = stroke + max(GLITTER_FILL * room - stroke, 0.0) * sun * rng.uniform(0.6, 1.0)  # fatter in the sun path
            length = max(rng.uniform(*GLITTER_LENGTH) * s * size * (1 + GLITTER_GLARE * sun), GLITTER_LEAST * width)
            cy = y + rng.uniform(-ROW_JITTER, ROW_JITTER) * pitch
            kind = rng.random()
            skew = rng.uniform(-0.5, 0.5)
            if kind < GLITTER_KINDS[0] + GLITTER_KINDS[1]:
                bow = rng.uniform(0.4, 1.0) * (room - width) * (1 if kind < GLITTER_KINDS[0] else -1)
                ends = cy + math.copysign((abs(bow) + width) / 2, bow or 1.0)
                canvas.polygon(_crescent(x + length / 2, ends, length / 2, width, bow, skew))
            else:
                canvas.polygon(_lens(x + length / 2, cy, length / 2, width, skew))
            gap = rng.uniform(*GLITTER_BREAK) * s * size * (1 + (GLITTER_SPARSE - 1) * (1 - sun))
            x += length + max(gap, p.line_mm)


def _bezier(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, n: int) -> np.ndarray:
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t**3 * d


def _arclength(pts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])


def _dashes(pts: np.ndarray, lengths: np.ndarray, gap: float) -> list[np.ndarray]:
    """Consecutive pieces of the polyline ``pts`` of the given ``lengths``, ``gap`` apart (pieces shorter than ``gap`` dropped)."""
    s = _arclength(pts)
    pieces, start = [], 0.0
    for length in lengths.tolist():
        if start >= s[-1]:
            break
        stop = min(start + length, s[-1])
        if stop - start > gap:
            q = np.linspace(start, stop, max(3, math.ceil((stop - start) / 0.8)))
            pieces.append(np.column_stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])]))
        start = stop + gap
    return pieces


def _curl(p: OceanParams, canvas: _Canvas, cx: float, foot_y: float, height: float, rng: np.random.Generator) -> None:
    """One curling breaker ``height`` tall, the middle of its foot at ``(cx, foot_y)``, curling towards +x."""
    stroke, line = p.stroke_mm, p.line_mm
    k = -math.log(CURL_SHRINK) / (2 * math.pi)
    centre = np.array(CURL_CENTRE) * height
    r0 = CURL_RADIUS * height
    pitch = max(CURL_BAND * height, stroke + line + CURL_BAND_MARGIN_MM)
    foot = np.array([CURL_FOOT * height, 0.0])
    handle = CURL_HANDLE * height

    def sheet(local: np.ndarray) -> np.ndarray:
        return np.column_stack([cx + local[:, 0], foot_y - local[:, 1]])

    def spiral(turn: np.ndarray, offset: float = 0.0) -> np.ndarray:
        r = r0 * np.exp(-k * turn) - offset
        phi = CURL_START - turn
        return centre + r[:, None] * np.column_stack([np.cos(phi), np.sin(phi)])

    turn = np.linspace(0, 2 * math.pi * CURL_TURNS, round(CURL_TURNS * 2 * math.pi * r0 / 0.8))
    lip = spiral(turn)
    tangent = (lip[1] - lip[0]) / np.hypot(*(lip[1] - lip[0]))

    def back(offset: float) -> np.ndarray:
        """Back slope from the foot to the start of the spiral, ``offset`` inside the lip (its foot moved forward)."""
        start = spiral(np.zeros(1), offset)[0]
        lift = np.array([handle + offset, CURL_LIFT * height])
        return _bezier(foot + (CURL_FOOT_SHIFT * offset, 0.0), foot + lift, start - (handle - offset) * tangent, start, 30)

    # Black out what lies behind the wave body (its outline widened by the longest claw and a line).
    body = int(np.searchsorted(turn, CURL_BODY))
    outline = np.concatenate([back(0.0), lip[1:body], [[lip[body - 1, 0], -height], [foot[0], -height]]])
    hide = ShapelyPolygon(sheet(outline)).buffer(CURL_CLAW[1] * height + line)
    canvas.polygon(np.asarray(hide.exterior.coords), white=False)

    # The lip, narrowing over its last third.
    path = sheet(np.concatenate([back(0.0), lip[1:]]))
    widths = np.full(len(path), CURL_LIP * stroke)
    tail = len(lip) // 3
    widths[len(path) - tail :] = np.linspace(CURL_LIP * stroke, stroke, tail)
    canvas.ribbon(path, widths)

    # Dashed inner bands, offset ``j * pitch`` inside the lip. One turn on, the lip is back at ``CURL_SHRINK``
    # times the radius, so band ``j`` keeps room for itself and a line while r (1 - CURL_SHRINK) >= (j + 1) pitch.
    j = 1
    while (end := math.log(r0 * (1 - CURL_SHRINK) / ((j + 1) * pitch)) / k) > CURL_SHORTEST:
        arm = spiral(np.linspace(0, end, max(8, round(end * r0 / 0.8))), j * pitch)
        path = sheet(np.concatenate([back(j * pitch), arm[1:]]))
        lengths = rng.uniform(*CURL_DASH, size=math.ceil(_arclength(path)[-1] / (CURL_DASH[0] * height)) + 1) * height
        for dash in _dashes(path, lengths, line + CURL_BAND_MARGIN_MM):
            canvas.ribbon(dash, stroke)
        j += 1

    # Claws: hooked foam fingers reaching out of the lip and bending forward along the curl.
    rim = sheet(lip)
    s = _arclength(rim)
    lo, hi = (float(np.interp(t, turn, s)) for t in CURL_CLAW_SPAN)
    step = CURL_CLAW_PITCH * height
    u = np.linspace(0, 1, RIBBON_POINTS // 2)[:, None]
    for at in np.arange(lo + step / 2, hi, step):
        i = min(int(np.searchsorted(s, at)), len(rim) - 2)
        fwd = (rim[i + 1] - rim[i]) / np.hypot(*(rim[i + 1] - rim[i]))
        out = np.array([fwd[1], -fwd[0]])  # away from the spiral centre
        middle = math.sin(math.pi * (at - lo) / (hi - lo))
        length = (CURL_CLAW[0] + (CURL_CLAW[1] - CURL_CLAW[0]) * middle * rng.uniform(0.7, 1.0)) * height
        pts = rim[i] + out * (CURL_LIP * stroke / 2 + length * u) + fwd * (CURL_HOOK * length * u * u)
        canvas.ribbon(pts, stroke * (1.5 - 0.4 * u[:, 0]))


def _curls(p: OceanParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    s = scale_mm(p)
    spacing = CURL_PITCH * s
    foot_y = y0 + 0.55 * s
    row = 0
    while foot_y < y1 + 1.2 * s:
        shift = (row % 2) * spacing / 2 + rng.uniform(-0.2, 0.2) * s
        for cx in np.arange(x1 + spacing, x0 - spacing, -spacing) - shift:  # right to left: a curl overhangs the next one's back
            dx, dy = (rng.uniform(-j, j) * s for j in CURL_JITTER)
            _curl(p, canvas, float(cx + dx), foot_y + dy, s * rng.uniform(*CURL_SIZE), rng)
        foot_y += CURL_ROW * s
        row += 1


def kelvin_crest(a: float, t: np.ndarray) -> np.ndarray:
    """Kelvin crest of size ``a`` at parameters ``t``: ``(behind the ship, across the course)``."""
    return np.column_stack([a * np.cos(t) * (1 + np.sin(t) ** 2), a * np.sin(t) * np.cos(t) ** 2])


def _wake(p: OceanParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    lam = scale_mm(p)
    stroke, line = p.stroke_mm, p.line_mm
    ship = np.array([x0 + WAKE_SHIP[0] * (x1 - x0), y0 + WAKE_SHIP[1] * (y1 - y0)])
    aft = np.array([math.sin(WAKE_COURSE), math.cos(WAKE_COURSE)])  # behind the ship
    side = np.array([aft[1], -aft[0]])
    far = float(np.hypot(x1 - x0, y1 - y0))

    def sheet(local: np.ndarray) -> np.ndarray:
        return ship + local[:, :1] * aft + local[:, 1:] * side

    widest_t, widest_d = (max(w * lam, stroke) for w in WAKE_WIDTH)
    clear = widest_d / 2 + line + stroke / 2

    def calm(pts: np.ndarray) -> bool:
        """Whether all ``pts`` keep ``clear`` off the wedge (and off the ship)."""
        d = pts - ship
        along, across = d @ aft, np.abs(d @ side)
        off = across * math.cos(WAKE_HALF_ANGLE) - along * math.sin(WAKE_HALF_ANGLE)  # signed distance from the wedge arm
        return bool(((off > clear) | (along < -clear)).all() and (np.hypot(d[:, 0], d[:, 1]) > lam).all())

    # Calm water: rows of short horizontal dashes (the classic water hatching), clear of the wedge.
    row, dash, gap = WAKE_WATER
    for gy in np.arange(y0 + row / 2, y1, row):
        x = x0 - rng.uniform(0, dash[1])
        while x < x1:
            length = rng.uniform(*dash)
            y = gy + rng.uniform(-ROW_JITTER, ROW_JITTER) * row
            pts = np.column_stack([np.linspace(x, x + length, 5), np.full(5, y)])
            if calm(pts):
                canvas.ribbon(pts, stroke * np.array([0.8, 1.0, 1.0, 1.0, 0.8]))
            x += length + rng.uniform(*gap)

    n = 1
    while (a := n * lam) < far:
        for sign in (-1, 1):
            t = sign * np.linspace(0, WAKE_CUSP - WAKE_CUSP_GAP, 2 * RIBBON_POINTS)
            canvas.ribbon(sheet(kelvin_crest(a, t)), stroke + (widest_t - stroke) * (t / WAKE_CUSP) ** 2)
            t = sign * np.linspace(WAKE_CUSP + WAKE_CUSP_GAP, math.pi / 2, 4 * RIBBON_POINTS)
            pts = kelvin_crest(a, t)
            pts = pts[: max(2, int(np.searchsorted(_arclength(pts), WAKE_DIVERGENT * lam)))]
            canvas.ribbon(sheet(pts), stroke + (widest_d - stroke) * np.linspace(1, 0, len(pts)) ** 1.5)
        n += 1

    # Turbulent wash: black out a widening strip along the course, then scatter foam flecks in it.
    half0, grow = WAKE_WASH
    edge = line + stroke
    strip = np.array([[0.0, -half0 - edge], [far, -half0 - grow * far - edge], [far, half0 + grow * far + edge], [0.0, half0 + edge]])
    canvas.polygon(sheet(strip), white=False)
    hull_beam, hull_length = WAKE_HULL
    along = hull_length / 2 + line
    while along < far:
        half = half0 + grow * along
        length = rng.uniform(*WAKE_FLECK) * stroke * (1 + along / (4 * lam))
        angle = rng.uniform(-0.6, 0.6)
        u = np.linspace(-1, 1, 9)[:, None]
        local = np.array([along, rng.uniform(-half, half)]) + u * length / 2 * np.array([math.cos(angle), math.sin(angle)])
        canvas.ribbon(sheet(local), stroke * (1.25 - 0.25 * np.abs(u[:, 0])))
        along += rng.uniform(0.4, 1.0) * (stroke + line) * max(1.0, 8 / (half + 1))

    # Hull: a pointed white boat at the apex, bow forward.
    u = np.linspace(-1, 1, RIBBON_POINTS)
    beam = hull_beam / 2 * np.sqrt(1 - u * u) * (1 + 0.35 * u)
    local = np.column_stack([np.concatenate([-u, u]) * hull_length / 2, np.concatenate([beam[::-1], -beam])])
    canvas.polygon(sheet(local))


def _foam_seeds(front: np.ndarray, xs: np.ndarray, depth: float, rng: np.random.Generator) -> np.ndarray:
    """Dart-thrown seeds behind (above) ``front``, spaced from ``SURF_CELL[0]`` at the front to ``SURF_CELL[1]`` at ``depth``."""
    lo, hi = SURF_CELL
    tries = round(SURF_SEED_TRIES * (xs[-1] - xs[0]) * depth / lo**2)
    px = rng.uniform(xs[0], xs[-1], tries)
    behind = rng.uniform(-lo, depth + hi, tries)
    py = np.interp(px, xs, front) - behind
    spacing = lo + (hi - lo) * np.clip(behind / depth, 0, 1)
    seed_x, seed_y, seed_spacing = px.tolist(), py.tolist(), spacing.tolist()
    reach = math.ceil(hi / lo)  # grid cells of size ``lo`` holding every seed that could be too close
    grid: dict[tuple[int, int], list[int]] = {}
    kept: list[int] = []
    for i in range(tries):
        x, y, d = seed_x[i], seed_y[i], seed_spacing[i]
        gx, gy = int(x // lo), int(y // lo)
        near = (j for ix in range(gx - reach, gx + reach + 1) for iy in range(gy - reach, gy + reach + 1) for j in grid.get((ix, iy), ()))
        if all((x - seed_x[j]) ** 2 + (y - seed_y[j]) ** 2 >= (d + seed_spacing[j]) ** 2 / 4 for j in near):
            grid.setdefault((gx, gy), []).append(i)
            kept.append(i)
    return np.column_stack([px[kept], py[kept], behind[kept]])


def _surf(p: OceanParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    s = scale_mm(p)
    stroke = p.stroke_mm
    width = x1 - x0
    depth = SURF_FOAM * s
    xs = np.linspace(x0 - SURF_CELL[1], x1 + SURF_CELL[1], round(width))
    canvas.round_px = SURF_ROUND_MM / RASTER_MM
    y = y0 + rng.uniform(0.15, 0.4) * s
    while y < y1 + depth:
        sway = np.zeros_like(xs)
        for _ in range(3):
            wavelength = rng.uniform(0.5, 1.6) * SURF_SWAY[1] * width
            sway += rng.uniform(0.3, 1.0) * np.sin(2 * math.pi * xs / wavelength + rng.uniform(0, 2 * math.pi))
        front = y + SURF_SWAY[0] * s * sway / 1.5
        lobe = rng.uniform(*SURF_LOBE)
        front = front + lobe / 4 * np.abs(np.sin(math.pi * xs / lobe + rng.uniform(0, math.pi)))  # scalloped, cusps pointing back
        canvas.ribbon(np.column_stack([xs, front]), SURF_FRONT * stroke)
        seeds = _foam_seeds(front, xs, depth, rng)
        vor = Voronoi(seeds[:, :2])
        ends_behind = np.interp(vor.vertices[:, 0], xs, front) - vor.vertices[:, 1]
        for (i, j), (a, b) in zip(vor.ridge_points, vor.ridge_vertices, strict=True):
            if a < 0 or b < 0 or min(seeds[i, 2], seeds[j, 2]) < 0:
                continue  # unbounded, or between the front and a seed in front of it (the front line stands for it)
            t = max(seeds[i, 2], seeds[j, 2]) / depth
            if t >= 1 or not (-SURF_CELL[0] < ends_behind[[a, b]]).all() or not (ends_behind[[a, b]] < depth).all():
                continue
            if rng.random() < SURF_DROP[0] + (SURF_DROP[1] - SURF_DROP[0]) * t:
                continue
            w = stroke * (SURF_STRAND[0] + (SURF_STRAND[1] - SURF_STRAND[0]) * t)
            pa, pb = vor.vertices[a], vor.vertices[b]
            u = np.linspace(0, 1, 7)[:, None]
            bend = rng.uniform(-SURF_BEND, SURF_BEND) * np.array([pa[1] - pb[1], pb[0] - pa[0]])
            canvas.ribbon(pa + (pb - pa) * u + bend * 4 * u * (1 - u), w)
            canvas.disk(pa, w / 2)
            canvas.disk(pb, w / 2)
        y += s * rng.uniform(0.85, 1.15)


PAINTERS = {"swell": _swell, "curl": _curls, "glitter": _glitter, "wake": _wake, "surf": _surf}
"""Scene painter per sea."""


def _bridge_necks(white: np.ndarray, radius_px: float) -> np.ndarray:
    """``white`` with every black neck narrower than ``2 * radius_px`` widened by a bridge.

    Opening the black only drops what a disk cannot reach: two round stroke ends facing each other
    (a foam strand ending near another, a claw near the next band) leave a neck narrower than the disk
    that disks beside it still cover. The neck splits the black's core (the pixels farther than
    ``radius_px`` from the white), so the core's components are joined as ``join_black`` joins black
    components; its bridges, ``2 * radius_px`` wide, cut the white back across each neck.
    """
    rim = math.ceil(radius_px)  # bridges ending in the core at the raster edge stay inside the array
    joined = np.pad(ndimage.distance_transform_edt(~white) <= radius_px, rim)  # the white grown to the core's border
    join_black(joined, radius_px)
    return white & joined[rim:-rim, rim:-rim]


def _white_mask(white: np.ndarray, p: OceanParams) -> np.ndarray:
    """Cleaned ``white``: wide enough, its black wide enough, neck-free and in one piece with the frame."""
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.min_feature_mm)
    white = _bridge_necks(~opening(~opening(white, gap_px), feature_px), feature_px)
    join_black(white, feature_px)
    return opening(white, gap_px)  # only turns white into black, so the black stays in one piece


def generate(params: OceanParams) -> Pattern:
    """Build the ocean pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    canvas = _Canvas(p)
    PAINTERS[p.sea](p, canvas, rng)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = [region.intersection(inner) for region in regions(_white_mask(canvas.white(), p), canvas.x, canvas.y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes: list[Polygon] = separate_holes(cut, radius, p.min_feature_mm)
    meta: dict[str, object] = {
        "sea": p.sea,
        "scale_mm": round(scale_mm(p), 4),
        "stroke_mm": round(p.stroke_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "ocean", meta)
