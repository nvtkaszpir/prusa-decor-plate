"""Mountains: alpine ranges, snowy peaks and relief maps drawn as white strokes in a black sheet.

``view`` picks the scene (``scale_mm`` sets its main mountain size, ``snow`` the snow cover):

- ``snowcap``: side view of an alpine range above a lake. The ridgelines are the upper envelope of
  steep, uneven summit tents roughened by midpoint displacement (fractal, jagged crests). The sky is
  rows of dashed horizontal streaks; a second, lower range stands behind as a black silhouette with
  small snow caps and sparse mist streaks. The front range is black rock hatched along the fall line
  away from the nearest summit: wide strokes on the sunlit (left) flanks, narrow sparse ones on the
  shaded flanks, their dashes shortening towards the shore. Snow caps cover every summit down to a
  ragged snow line (at least a share of the summit's height deep) and snowfields streak down the
  gullies in tapering fingers that lean away from their summit. Below the shore, rippled streaks
  lengthen under the snowy summits like their reflection.
- ``range``: receding layered ridges in the manner of a sumi-e landscape. Soft ridge silhouettes
  (gentle summit tents, smoothed) are stacked from far (high on the sheet) to near (low), each
  outlined by a black gap; every layer is filled with dashed white bands at fixed distances from its
  crest, narrow under the crest and widening downwards into the mist, so every ridge stands dark
  against the mist of the layer behind. A low sun hangs behind the farthest layers.
- ``peaks``: tiled mountain icons. Staggered rows of triangular peaks of random height, width and
  lean overlap like scales, nearer rows (and smaller foothills) in front; each peak is outlined by
  two white legs meeting in a snow cap with a zigzag snow line, its shaded (right) flank hatched
  parallel to its right edge and its sunlit flank crossed by one or two spurs from the ridge line.
- ``aerial``: bird's-eye view of a mountain massif. A dendritic valley network grows inwards from
  outlets on the sheet edge (heads advance in rounds, wander and fork, and stop short of other
  valleys), the valley floors rising upstream; the terrain rises at slope 1 from the nearest valley
  under a broad dome, so branching ridges run midway between the valleys. Light comes from the upper
  left: slopes facing it carry hachures along the fall line (the distance along the nearest valley,
  continued across its flank, is constant on a fall line), slopes facing away stay black. The high
  ground is a white ice cap outlined in black, with tongues reaching down the valleys, split along
  its crests (aretes) and broken by dashed black crevasses across the ice flow (along the contours).
  Rivers run from the ice fronts down the valleys that drain enough valley length, widening downstream.
- ``hachure``: a 19th-century hachured relief map (Lehmann, Dufour). The terrain covers the sheet:
  dart-thrown summits are cones standing on gentle foothill aprons, joined by the ridges of a minimum
  spanning tree (with saddles) and sending out spurs, and one or two meandering valleys with flat
  floors are cut across it. Invisible contours at a fixed interval split the slopes into rows; seeds
  spaced along each contour (densely on steep ground, sparsely on gentle) are traced uphill along the
  gradient to the next contour or to a crest, so every stroke runs downslope, rows stack from foot to
  summit, summits show as radiating stars and ridges and valley walls as herringbone. Steep strokes are
  wide, gentle ones thin; flat valley floors, summits and ground too gentle for a stroke within
  ``HACHURE_LONGEST`` bands stay black; of strokes closer than a line the steeper stays, and strokes of
  neighbouring rows are kept apart by a black gap along every contour.

Every scene is painted into a raster over the inner rectangle (0.1 mm pixels, white strokes and
black occluders and margins), then cleaned as in ``ocean``: the white is opened with a disk of
min_gap / 2, the black with a disk of min_feature / 2 (both plus a margin covering the contour
smoothing), black necks narrower than min_feature are cut back by bridges, every black component is
joined to the frame by the bridges of a minimum spanning tree (crevasses and snow-line notches
inside white fields would otherwise float) and the white is opened again. The white regions are
vectorised (exteriors only), clipped to the inner rectangle, opened with a disk of radius >=
min_gap / 2, and holes closer than min_feature are trimmed apart, larger first. So the holes are
disjoint, simply connected, at least min_gap wide, >= min_feature apart and inside the inner
rectangle, and the material is one region together with the frame. Strokes are at least
``stroke_mm`` wide and laid out ``line_mm`` apart, so the cleanup rarely has to merge, cut or trim.

Implemented from scratch for this project (midpoint displacement: Fournier, Fussell and Carpenter
1982; hachures: J. G. Lehmann 1799).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from contourpy import LineType, contour_generator
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import LineString, MultiLineString, box
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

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

View = Literal["snowcap", "range", "peaks", "aerial", "hachure"]
Bounds = tuple[float, float, float, float]

DEFAULT_SCALE_MM: dict[View, float] = {"snowcap": 90.0, "range": 34.0, "peaks": 46.0, "aerial": 90.0, "hachure": 80.0}
"""Main mountain size per view when ``scale_mm`` is 0: snowcap peak spacing, range layer spacing, peaks icon
height, aerial ridge wavelength, hachure hill spacing."""

SCALE_FLOOR: dict[View, float] = {"snowcap": 40.0, "range": 20.0, "peaks": 24.0, "aerial": 40.0, "hachure": 40.0}
"""Smallest ``scale_mm`` per view for 2 mm strokes 1.5 mm apart (it grows with ``stroke_mm + line_mm``)."""

FLOOR_SPACING_MM = 3.5
"""``stroke_mm + line_mm`` that ``SCALE_FLOOR`` is given for."""

STROKE_MARGIN_MM = 0.2
"""Extra white width beyond the raster opening, so the thinnest strokes survive the cleanup."""

BLACK_MARGIN_MM = 0.25
"""Extra black half-width of black lines painted into white areas, so they survive the black opening."""

MIDPOINT_LEVELS = 10
"""Subdivision levels of a midpoint-displacement ridge (``2**10 + 1`` points across the sheet)."""

SKY_STREAK = (1.3, 0.35)
"""Sky streak white width (in strokes) and extra black between streaks (in lines) (snowcap)."""

SKY_DASH = (30.0, 90.0)
"""Sky streak dash length range in mm (snowcap)."""

BACK_RANGE = (0.12, 0.30, 0.6)
"""Back range: highest summit and lowest saddle as fractions of the inner height from the top, peak spacing in
``scale_mm`` (snowcap)."""

FRONT_RANGE = (0.24, 0.6, 1.0)
"""Front range: highest summit and lowest saddle as fractions of the inner height from the top, peak spacing in
``scale_mm`` (snowcap)."""

PEAK_SLOPE = (0.9, 1.7)
"""Flank slope range of a summit tent (rise over run; each flank draws its own)."""

RIDGE_JAG = 0.05
"""Midpoint-displacement roughness amplitude in ``scale_mm`` (snowcap)."""

BACK_STREAK = (1.0, 3.5)
"""Back range mist streak white width (in strokes) and extra black between streaks (in lines) (snowcap)."""

BACK_SNOW = 0.6
"""Snow line depth of the back range relative to the front range's, per unit of ``snow`` (snowcap)."""

SUMMIT_SNOW = 0.45
"""Least snow depth below every front summit's top, in front relief per unit of ``snow`` (snowcap)."""

SNOW_BLEND_MM = 4.0
"""Gaussian smoothing of the per-summit snow line where the nearest summit changes (snowcap)."""

SNOW_JAG_MM = 2.5
"""Amplitude of the ragged snow line (snowcap)."""

GULLY_PITCH = (4.0, 9.0)
"""Spacing range of the snow gullies along the range, in mm (snowcap)."""

GULLY_WIDTH = (1.6, 3.2)
"""Half-width range of a snow gully at the snow line, in mm (snowcap)."""

GULLY_LENGTH = (0.25, 1.1)
"""Gully length range below the snow line, as a fraction of the snow depth above it (snowcap)."""

GULLY_FAN = 0.35
"""How far a gully leans away from its summit per mm it runs down (snowcap)."""

HATCH_ANGLE = math.radians(58)
"""Angle of the rock hatches from the horizontal (they fall away from the summit) (snowcap)."""

HATCH = (1.3, 1.35, 2.4)
"""Rock hatch: widest sunlit stroke (in strokes; shaded strokes are one stroke wide) and the sunlit and shaded
pitch (in ``stroke_mm + line_mm``) (snowcap)."""

HATCH_DASH = (10.0, 0.8, 0.6)
"""Rock hatch dashes: shortest cycle (mm; up to twice that), dash share under the crest and its loss at the lake
(snowcap)."""

HATCH_SHORE = 0.85
"""Share of the way from the crest to the shore that carries rock hatches (a black band lines the shore) (snowcap)."""

LAKE = (0.85, 1.35, 0.35, 0.85)
"""Lake: shore as a fraction of the inner height from the top, streak pitch (in ``stroke_mm + line_mm``) and the
ripple dash share away from and under the snowy summits (snowcap)."""

LAKE_DASH = (8.0, 30.0)
"""Ripple dash cycle range in mm (snowcap)."""

LAKE_GLOW_MM = 6.0
"""Gaussian smoothing of the snow depth that lengthens the ripples under the summits (snowcap)."""

LAYER_SPAN = (0.2, 0.88)
"""Mean ridge height of the farthest and the nearest layer, as fractions of the inner height from the top (range)."""

LAYER_RELIEF = (0.5, 1.3)
"""Ridge relief (peak to trough) of the farthest and the nearest layer, in ``scale_mm`` (range)."""

LAYER_TOP = 0.7
"""Highest summit of a layer above its mean ridge height, as a fraction of its relief (range)."""

LAYER_PEAK = 2.2
"""Summit spacing along a layer in ``scale_mm`` (range)."""

LAYER_SLOPE = (0.35, 0.9)
"""Flank slope range of a layer's summits (range)."""

LAYER_SOFT_MM = 2.5
"""Gaussian smoothing of a layer's crest (soft, brush-like silhouettes) (range)."""

LAYER_GAP = 2.0
"""Black above every layer's crest, in lines: the dark ridge outline against the mist behind (range)."""

LAYER_PITCH = (1.15, 1.7)
"""Band pitch of the farthest and the nearest layer, in ``stroke_mm + line_mm`` (range)."""

LAYER_MIST = 0.9
"""Depth below a ridge at which its bands reach full mist width, in ``scale_mm`` (range)."""

LAYER_DASH = (25.0, 80.0)
"""Band dash length range in mm (range)."""

SUN = (0.7, 0.12, 0.08)
"""Sun centre (fractions of the inner width and height) and radius (fraction of the smaller side) (range)."""

ICON_TOP = 0.95
"""Baseline of the first icon row below the inner top edge, in ``scale_mm`` (peaks)."""

ICON_ROW = 0.62
"""Row pitch of the mountain icons in ``scale_mm`` (peaks)."""

ICON_PITCH = 0.9
"""Spacing of the icons along a row in ``scale_mm`` (odd rows are shifted by half of it) (peaks)."""

ICON_JITTER = 0.1
"""Random shift of an icon along its row, as a fraction of ``ICON_PITCH`` (peaks)."""

ICON_HEIGHT = (0.75, 1.0)
"""Icon height range in ``scale_mm`` (peaks)."""

ICON_FOOTHILL = 0.35
"""Chance that a smaller icon stands in front of an icon, beside it (peaks)."""

ICON_SMALL = (0.45, 0.62)
"""Height range of a foothill icon in ``scale_mm`` (peaks)."""

ICON_HALF = (0.5, 0.68)
"""Half base width range of an icon in icon heights (peaks)."""

ICON_LEAN = 0.15
"""Largest apex shift sideways, as a fraction of the half base (peaks)."""

ICON_SNOW = (0.15, 0.45)
"""Snow line depth below the apex in icon heights: the first value plus the second times ``snow`` (peaks)."""

ICON_TEETH = (2, 4)
"""Zigzag teeth range of a snow line (peaks)."""

ICON_TOOTH = (0.06, 0.13)
"""Tooth depth range below the snow line in icon heights (peaks)."""

ICON_FOOT = (0.05, 0.3)
"""Foot of the ridge line (lit/shaded flank border) right of the apex, as a fraction of the half base (peaks)."""

ICON_SPUR = (0.35, 0.8)
"""Range of a spur's start along the ridge line from the apex (peaks)."""

ICON_HATCH = 1.2
"""Hatch pitch of the shaded flank in ``stroke_mm + line_mm`` (peaks)."""

AERIAL_GRID_MM = 1.0
"""Cell size of the aerial heightfield."""

AERIAL_SPACING = 0.14
"""Least distance between two valleys in ``scale_mm`` (ridges run between them) (aerial)."""

AERIAL_CENTRE = (0.4, 0.6)
"""Range of the point the valleys head for, as fractions of the inner width and height (aerial)."""

AERIAL_DOME = 0.35
"""Height of the dome under the massif in ``scale_mm`` (it raises the middle of the sheet) (aerial)."""

AERIAL_SMOOTH_MM = 1.2
"""Gaussian smoothing of the terrain (rounds the crests and valley floors) (aerial)."""

AERIAL_HATCH = (1.15, 1.75)
"""Sunlit slope hatch: white width (in strokes) and pitch (in ``stroke_mm + line_mm``) (aerial)."""

VALLEY_STEP_MM = 1.5
"""Growth step of a valley head (aerial)."""

VALLEY_OUTLET = 5.0
"""Spacing of the valley outlets along the inner edge, in valley spacings (aerial)."""

VALLEY_AIM = 0.25
"""Standard deviation of a main valley's heading from the massif centre, in radians (aerial)."""

VALLEY_WANDER = 0.008
"""Standard deviation of a valley head's change of turn per step, in radians (aerial)."""

VALLEY_TURN = 0.02
"""Largest turn of a valley head per step, in radians (aerial)."""

VALLEY_FIRST_FORK = (0.5, 1.0)
"""Distance of a main valley's first fork from its outlet, in valley spacings (aerial)."""

VALLEY_FORK = (0.6, 1.4)
"""Distance between forks along a valley, in valley spacings (aerial)."""

VALLEY_FORK_ANGLE = (0.6, 1.1)
"""Angle range of a side valley from its main valley, in radians (aerial)."""

VALLEY_YOUNG = 2.0
"""Distance (in valley spacings) a side valley grows ignoring its main valley, to get clear of it (aerial)."""

VALLEY_RISE = 0.45
"""Rise of a valley floor per mm upstream (the flanks rise at slope 1) (aerial)."""

GLACIER = 0.3
"""Area share of the ice cap at ``snow`` 1 (the share is ``GLACIER * snow``) (aerial)."""

TONGUE = (0.25, 0.3)
"""Glacier tongues: how far below the ice cap (in ``scale_mm``) they reach down the valley floors, and their
widest half-width (in valley spacings) (aerial)."""

ICE_SMOOTH_MM = 1.5
"""Gaussian smoothing of the ice outline and of the light that splits the ice along its crests (aerial)."""

CREVASSE = (3.0, 2.0, 0.0)
"""Crevasses: spacing in strokes, gaussian sigma of the noise that breaks them (mm) and its threshold (aerial)."""

RIVER_LEAST = 0.8
"""Least valley length (with side valleys) a river drains, in ``scale_mm`` (aerial)."""

RIVER_WIDEST = 20.0
"""Drained length (in ``RIVER_LEAST``) at which a river reaches its widest (aerial)."""

RIVER_WIDTH = (1.0, 1.6)
"""River width at its head and at its widest, in strokes (aerial)."""

HACHURE_GRID_MM = 0.5
"""Cell size of the hachure heightfield."""

RELIEF_MARGIN = 0.3
"""Margin around the sheet that also holds summits, in ``scale_mm`` (hachure)."""

RELIEF_SUMMITS = 2.0
"""Summits per ``scale_mm`` squared of the sheet and its margin (hachure)."""

RELIEF_TRIES = 40
"""Dart throws per summit wanted (hachure)."""

RELIEF_APART = 0.6
"""Least distance between two summits in ``scale_mm`` (hachure)."""

RELIEF_TOP = (0.45, 0.75)
"""Summit height range in ``scale_mm`` (hachure)."""

RELIEF_SLOPE = (0.7, 1.15)
"""Flank slope range of a summit and of its ridges (hachure)."""

RELIEF_APRON = (0.5, 0.4)
"""A summit's foothill apron: its height at the summit (fraction of the summit's height) and its slope (fraction of
the summit's flank slope) (hachure)."""

RELIEF_SADDLE = 0.3
"""Dip of a ridge's saddle below the lower of its two summits, as a fraction of that summit's height (hachure)."""

RELIEF_SPURS = (1, 2)
"""Spur count range per summit (hachure)."""

RELIEF_SPUR = (0.35, 0.7)
"""Spur length range in ``scale_mm`` (hachure)."""

RELIEF_SPUR_DROP = 0.6
"""Height a spur loses from its summit to its end, as a fraction of the summit's height (hachure)."""

RELIEF_SECOND_VALLEY = 0.5
"""Chance of a second valley crossing the sheet (hachure)."""

RELIEF_MEANDER = (1.5, 3.0)
"""Meander wavelength range of a valley in ``scale_mm`` (hachure)."""

RELIEF_SWING = 0.15
"""Meander amplitude of a valley in ``scale_mm`` (hachure)."""

RELIEF_FLOOR = 0.12
"""Width of a valley's flat floor in ``scale_mm`` (hachure)."""

RELIEF_WALL = 1.1
"""Slope of a valley's walls (hachure)."""

RELIEF_SMOOTH_MM = 1.5
"""Gaussian smoothing of the terrain (rounds summits, crests and valley edges) (hachure)."""

HACHURE_BAND = 0.12
"""Contour band width on a typical slope, in ``scale_mm`` (the typical slope times it is the contour interval)."""

HACHURE_FLAT = 0.1
"""Slope (relative to the typical slope) below which ground counts as flat and a stroke ends."""

HACHURE_SPARSE = 1.8
"""Widest stroke spacing along a contour on gentle ground, in multiples of the spacing on steep ground."""

HACHURE_WIDE = 1.4
"""Widest stroke in strokes (the steepest slopes)."""

HACHURE_STEEP = (0.85, 1.3)
"""Slopes (relative to the typical slope) at which strokes start to widen and reach their widest."""

HACHURE_LONGEST = 3.0
"""Longest stroke in typical contour bands: on flatter ground no stroke is drawn."""

HACHURE_STEP_MM = 0.25
"""Uphill tracing step."""

HACHURE_TURN = math.radians(50)
"""Turn of the way up (from a stroke's start) at which the stroke has reached a crest and ends."""

HACHURE_TRIM_MM = 0.3
"""Extra trim of both stroke ends beyond half the line, so strokes of neighbouring bands stay apart."""

HACHURE_SHORTEST = 1.5
"""Shortest stroke drawn, in strokes (shorter ones would read as dots)."""

HACHURE_BEND = 0.08
"""Largest distance of a stroke from its chord, as a fraction of its length (more bent strokes run along a crest)."""


@dataclass(frozen=True)
class MountainsParams:
    view: View = "snowcap"  # snowcap (alpine range, snowed peaks) | range (receding layered ridges) | peaks (tiled mountain icons) | aerial (massif from above, glaciers, rivers) | hachure (relief map hachures)
    scale_mm: float = 0.0  # main mountain size; 0 picks the view default (snowcap 90, range 34, peaks 46, aerial 90, hachure 80)
    snow: float = 0.45  # snow cover: share of each peak under snow (snowcap, peaks) or of high ground under ice (aerial)
    stroke_mm: float = 2.0  # white width of the thinnest strokes (streaks, bands, hatches, rivers)
    line_mm: float = 1.5  # least black between two strokes
    seed: int = 0  # random seed of ridgelines, icons and terrain
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def scale_mm(p: MountainsParams) -> float:
    """Effective main mountain size: ``scale_mm`` or the view default."""
    return p.scale_mm or DEFAULT_SCALE_MM[p.view]


def least_stroke_mm(p: MountainsParams) -> float:
    """Narrowest stroke that survives the raster opening of the white."""
    return 2 * radius_px(p.min_gap_mm) * RASTER_MM + STROKE_MARGIN_MM


def _round_up(value: float) -> float:
    return math.ceil(value * 10 - 1e-9) / 10


def _validate(p: MountainsParams) -> None:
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
    if not 0 < p.snow <= 1:
        raise ValueError(f"snow must be in (0, 1], got {p.snow:g}")
    if p.scale_mm < 0:
        raise ValueError(f"scale_mm must be >= 0 (0 picks the view default), got {p.scale_mm:g}")
    floor = SCALE_FLOOR[p.view] * max(1.0, (p.stroke_mm + p.line_mm) / FLOOR_SPACING_MM)
    if p.scale_mm and p.scale_mm < floor:
        raise ValueError(
            f"scale_mm {p.scale_mm:g} is too small for {p.view} strokes {p.stroke_mm:g} mm wide and {p.line_mm:g} mm apart;"
            f" use scale_mm >= {_round_up(floor):g}"
        )


class _Canvas:
    """The ``fieldholes`` raster over the inner rectangle plus a black pad (the frame), painted with PIL or masks."""

    def __init__(self, p: MountainsParams) -> None:
        self.bounds: Bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
        x0, y0, x1, y1 = self.bounds
        nx, ny = round((x1 - x0) / RASTER_MM), round((y1 - y0) / RASTER_MM)
        self.pad = math.ceil(radius_px(p.min_feature_mm)) + 2  # deep enough for the frame to survive the black opening
        self.x = x0 + (np.arange(nx + 2 * self.pad) - self.pad + 0.5) * RASTER_MM
        self.y = y0 + (np.arange(ny + 2 * self.pad) - self.pad + 0.5) * RASTER_MM
        self.image = Image.new("L", (self.x.size, self.y.size), 0)
        self.draw = ImageDraw.Draw(self.image)

    def _px(self, pts: np.ndarray) -> list[tuple[float, float]]:
        x0, y0, _, _ = self.bounds
        px = (np.asarray(pts, dtype=float) - (x0, y0)) / RASTER_MM + self.pad - 0.5
        return [(float(a), float(b)) for a, b in px]

    def polygon(self, pts: np.ndarray, white: bool = True) -> None:
        self.draw.polygon(self._px(pts), fill=255 if white else 0)

    def line(self, pts: np.ndarray, width_mm: float, white: bool = True, cap: str = "flat") -> None:
        """A polyline ``width_mm`` wide with round joints (PIL's wide lines comb on dense polylines)."""
        self.shape(LineString(pts).buffer(width_mm / 2, cap_style=cap, quad_segs=4), white)

    def shape(self, geom: BaseGeometry, white: bool = True) -> None:
        """Every polygon of ``geom`` (holes painted back in the opposite colour)."""
        for part in getattr(geom, "geoms", (geom,)):
            if isinstance(part, ShapelyPolygon) and not part.is_empty:
                self.polygon(np.asarray(part.exterior.coords), white)
                for ring in part.interiors:
                    self.polygon(np.asarray(ring.coords), not white)

    def mask(self, where: np.ndarray, white: bool = True) -> None:
        """Paint the pixels of the boolean array ``where`` (canvas shape, or broadcastable to it)."""
        array = np.asarray(self.image).copy()
        array[np.broadcast_to(where, array.shape)] = 255 if white else 0
        self.image = Image.fromarray(array)
        self.draw = ImageDraw.Draw(self.image)

    def white(self) -> np.ndarray:
        white = np.asarray(self.image) > 127
        pad = self.pad
        white[:pad] = white[-pad:] = False
        white[:, :pad] = white[:, -pad:] = False
        return white


def _grow(mask: np.ndarray, mm: float) -> np.ndarray:
    """``mask`` dilated by a disk of ``mm``."""
    return ndimage.distance_transform_edt(~mask) <= mm / RASTER_MM


def _ragged(x: np.ndarray, rng: np.random.Generator, roughness: float = 0.55) -> np.ndarray:
    """Midpoint displacement over ``x``, scaled to a standard deviation of 1."""
    n = 2**MIDPOINT_LEVELS
    h = np.zeros(n + 1)
    h[[0, -1]] = rng.uniform(-1.0, 1.0, 2)
    amp, step = 1.0, n
    while step > 1:
        half = step // 2
        mids = (h[:-1:step] + h[step::step]) / 2
        h[half::step] = mids + rng.uniform(-amp, amp, mids.size)
        amp *= roughness
        step = half
    h = (h - h.mean()) / max(h.std(), 1e-9)
    return np.interp(x, np.linspace(x[0], x[-1], n + 1), h)


def _skyline(
    x: np.ndarray,
    top: float,
    low: float,
    pitch: float,
    jag: float,
    rng: np.random.Generator,
    slope: tuple[float, float] = PEAK_SLOPE,
) -> tuple[np.ndarray, np.ndarray]:
    """Crest y (screen, down) over ``x``: the upper envelope of uneven summit tents, clamped above ``low``, made
    jagged by midpoint displacement; also the summits' x."""
    count = math.ceil((x[-1] - x[0]) / pitch) + 2
    summits = x[0] + (np.arange(-1, count - 1) + rng.uniform(0.15, 0.85, count)) * pitch
    heights = (low - top) * rng.uniform(0.45, 1.0, count)
    heights[rng.integers(1, count - 1)] = low - top  # one summit reaches the top
    left, right = rng.uniform(*slope, count), rng.uniform(*slope, count)
    dx = x[None, :] - summits[:, None]
    rise = heights[:, None] - np.where(dx < 0, -dx * left[:, None], dx * right[:, None])
    crest = low - np.maximum(rise.max(axis=0), 0.0)
    return crest + jag * _ragged(x, rng), summits


def _below(crest: np.ndarray, y: np.ndarray, margin_mm: float) -> np.ndarray:
    """Pixels below the graph ``crest`` (one y per canvas column) grown by a disk of ``margin_mm``."""
    r = round(margin_mm / RASTER_MM)
    grown = crest.copy()
    for k in range(-r, r + 1):
        lift = math.sqrt(max(r * r - k * k, 0)) * RASTER_MM
        grown = np.minimum(grown, np.roll(crest, k) - lift)
    return y[:, None] > grown[None, :]


def _streaks(canvas: _Canvas, y_from: float, white_mm: float, pitch: float, dash: tuple[float, float],
             line: float, rng: np.random.Generator) -> np.ndarray:
    """Rows of dashed horizontal streaks ``white_mm`` wide, ``pitch`` apart, as a canvas mask."""
    rows = np.floor((canvas.y - y_from) / pitch).astype(int)
    rows -= rows.min()
    count = rows.max() + 1
    in_row = (canvas.y - y_from) - np.floor((canvas.y - y_from) / pitch) * pitch < white_mm
    length = rng.uniform(*dash, count)
    offset = rng.uniform(0, 1, count) * length
    phase = (canvas.x[None, :] + offset[rows][:, None]) % length[rows][:, None]
    return in_row[:, None] & (phase < length[rows][:, None] - line)


def _snow(x: np.ndarray, y: np.ndarray, crest: np.ndarray, summits: np.ndarray, snow_y: float, cap: float, line: float,
          rng: np.random.Generator, *, gullies: bool) -> np.ndarray:
    """Canvas mask of the snow below ``crest``: above a ragged snow line at ``snow_y`` but at least ``cap`` below
    the top of the nearest summit, plus (with ``gullies``) tapering fingers streaking down from it, each leaning
    away from its summit as it runs down."""
    tops = np.interp(summits, x, crest)
    nearest = np.argmin(np.abs(x[None, :] - summits[:, None]), axis=0)
    local = ndimage.gaussian_filter1d(tops[nearest] + cap, SNOW_BLEND_MM / RASTER_MM)
    snow_line = np.maximum(snow_y, local) + SNOW_JAG_MM * _ragged(x, rng)
    lean = np.sign(x - summits[nearest])
    reach_mm = np.zeros(0)
    if gullies:
        count = math.ceil((x[-1] - x[0]) / GULLY_PITCH[0]) + 1
        gx = x[0] + np.cumsum(rng.uniform(*GULLY_PITCH, count))
        gx = gx[gx < x[-1]]
        thick = np.interp(gx, x, snow_line - crest)
        reach_mm = np.where(thick > 2 * line, rng.uniform(*GULLY_LENGTH, gx.size) * thick, 0.0)
        half = rng.uniform(*GULLY_WIDTH, gx.size)
    i0 = int(np.searchsorted(y, crest.min()))
    i1 = int(np.searchsorted(y, snow_line.max() + (reach_mm.max() if reach_mm.size else 0.0) + 1.0))
    band = y[i0:i1, None]
    under = band - snow_line[None, :]
    reach = np.zeros_like(under)
    if gullies:
        for g, l_mm, w_mm in zip(gx, reach_mm, half, strict=True):
            if l_mm <= 0:
                continue
            c0, c1 = np.searchsorted(x, [g - w_mm - GULLY_FAN * l_mm, g + w_mm + GULLY_FAN * l_mm])
            u = x[None, c0:c1] - GULLY_FAN * lean[None, c0:c1] * np.maximum(under[:, c0:c1], 0.0)
            reach[:, c0:c1] = np.maximum(reach[:, c0:c1], l_mm * (1 - np.abs(u - g) / w_mm))
    snow = np.zeros((y.size, x.size), bool)
    snow[i0:i1] = (band > crest[None, :]) & (under < reach)
    return snow


def _snowcap(p: MountainsParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, _, y1 = canvas.bounds
    height = y1 - y0
    s = scale_mm(p)
    x, y = canvas.x, canvas.y
    stroke, line = p.stroke_mm, p.line_mm

    canvas.mask(_streaks(canvas, y0, SKY_STREAK[0] * stroke, (SKY_STREAK[0] * stroke + line * (1 + SKY_STREAK[1])),
                         SKY_DASH, 1.3 * line, rng))

    # Back range: a black silhouette with small snow caps and a few mist streaks.
    back_top, back_low = y0 + BACK_RANGE[0] * height, y0 + BACK_RANGE[1] * height
    back, back_summits = _skyline(x, back_top, back_low, BACK_RANGE[2] * s, RIDGE_JAG * s * 0.6, rng)
    canvas.mask(_below(back, y, line), white=False)
    back_snow = _snow(x, y, back, back_summits, back_top + p.snow * BACK_SNOW * (back_low - back_top),
                      p.snow * BACK_SNOW * (back_low - back_top), line, rng, gullies=False)
    streaks = _streaks(canvas, y0, BACK_STREAK[0] * stroke, BACK_STREAK[0] * stroke + line * (1 + BACK_STREAK[1]),
                       SKY_DASH, 1.3 * line, rng)
    canvas.mask((y[:, None] > back[None, :] + 2 * line) & streaks & ~_grow(back_snow, line))
    canvas.mask(back_snow)

    front_top, front_low = y0 + FRONT_RANGE[0] * height, y0 + FRONT_RANGE[1] * height
    front, summits = _skyline(x, front_top, front_low, FRONT_RANGE[2] * s, RIDGE_JAG * s, rng)
    canvas.mask(_below(front, y, line), white=False)
    depth = y[:, None] - front[None, :]
    below = depth > 0
    shore = y0 + LAKE[0] * height
    snow = _snow(x, y, front, summits, front_top + p.snow * (front_low - front_top),
                 p.snow * SUMMIT_SNOW * (front_low - front_top), line, rng, gullies=True)
    nearest = summits[np.argmin(np.abs(x[None, :] - summits[:, None]), axis=0)]
    lean = np.sign(x - nearest)  # -1 on the sunlit (left) flank of the nearest summit, 1 on its shaded flank

    # Rock: fall-line hatches falling away from the nearest summit, wide on the sunlit flanks and narrow on
    # the shaded ones, their dashes shortening towards the lake.
    fade = np.maximum(shore - line - front, 1.0)[None, :]
    t = np.clip(depth / fade, 0.0, 1.0)
    sn, cs = math.sin(HATCH_ANGLE), math.cos(HATCH_ANGLE)
    lit = lean[None, :] < 0
    pitch = np.where(lit, HATCH[1], HATCH[2]) * (stroke + line)
    across = (np.where(lit, x[None, :], -x[None, :]) * sn + y[:, None] * cs) / pitch
    along = np.where(lit, -x[None, :], x[None, :]) * cs + y[:, None] * sn
    stripe = np.floor(across)
    dash = HATCH_DASH[0] * (1 + (stripe * 0.618) % 1.0)
    dashed = (along + stripe * 7.31) % dash < dash * HATCH_DASH[1] * (1 - HATCH_DASH[2] * t)
    width = stroke + (np.where(lit, HATCH[0], 1.0) * stroke - stroke) * (1 - t)
    hatch = below & dashed & ((across - stripe) * pitch < width) & (depth > line) & (t < HATCH_SHORE)
    canvas.mask(hatch & ~_grow(snow, line))
    canvas.mask(snow)

    # Lake: rippled streaks below the shore, longer under the bright summits (their reflection).
    canvas.mask(y[:, None] > shore - line, white=False)
    pitch = LAKE[1] * (stroke + line)
    row = np.floor((y - shore) / pitch)
    in_row = (y - shore) - row * pitch < stroke
    glow = ndimage.gaussian_filter1d(snow.sum(axis=0).astype(float), LAKE_GLOW_MM / RASTER_MM)
    share = LAKE[2] + (LAKE[3] - LAKE[2]) * np.clip(glow / max(float(glow.max()), 1e-9), 0, 1)
    cycle = LAKE_DASH[0] + (LAKE_DASH[1] - LAKE_DASH[0]) * ((row * 0.618) % 1.0)
    lit_mm = np.minimum(cycle[:, None] * share[None, :], cycle[:, None] - 1.3 * line)
    ripples = (x[None, :] + (row * 13.7)[:, None]) % cycle[:, None] < lit_mm
    canvas.mask((y[:, None] > shore) & in_row[:, None] & ripples)


def _range(p: MountainsParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    width, height = x1 - x0, y1 - y0
    s = scale_mm(p)
    x, y = canvas.x, canvas.y
    stroke, line = p.stroke_mm, p.line_mm
    radius = SUN[2] * min(width, height)
    sun = (x[None, :] - (x0 + SUN[0] * width)) ** 2 + (y[:, None] - (y0 + SUN[1] * height)) ** 2 < radius**2
    canvas.mask(sun)
    count = max(3, round((LAYER_SPAN[1] - LAYER_SPAN[0]) * height / s) + 1)
    for k in range(count):
        t = k / (count - 1)
        mean = y0 + (LAYER_SPAN[0] + t * (LAYER_SPAN[1] - LAYER_SPAN[0])) * height
        relief = s * (LAYER_RELIEF[0] + t * (LAYER_RELIEF[1] - LAYER_RELIEF[0]))
        crest, _ = _skyline(x, mean - LAYER_TOP * relief, mean + (1 - LAYER_TOP) * relief, LAYER_PEAK * s,
                            RIDGE_JAG * relief, rng, slope=LAYER_SLOPE)
        crest = ndimage.gaussian_filter1d(crest, LAYER_SOFT_MM / RASTER_MM, mode="nearest")
        canvas.mask(_below(crest, y, LAYER_GAP * line), white=False)
        below = y[:, None] > crest[None, :]
        depth = ndimage.distance_transform_edt(below) * RASTER_MM
        pitch = (stroke + line) * (LAYER_PITCH[0] + t * (LAYER_PITCH[1] - LAYER_PITCH[0]))
        band = np.floor((depth - line) / pitch)
        within = depth - line - band * pitch
        mist = np.clip((depth - line) / (LAYER_MIST * s), 0.0, 1.0)
        white_mm = stroke + (pitch - line - 2 * BLACK_MARGIN_MM - stroke) * mist
        dash = rng.uniform(*LAYER_DASH, 64)
        shift = rng.uniform(0, 1, 64) * dash
        b = band.astype(int) % 64
        dashed = (x[None, :] + shift[b]) % dash[b] < dash[b] - 1.3 * line
        canvas.mask(below & (depth > line) & (within < white_mm) & dashed)


def _icon(p: MountainsParams, canvas: _Canvas, cx: float, base: float, h: float, rng: np.random.Generator) -> None:
    """One mountain icon ``h`` tall on the baseline ``base``: outline, snow cap, spurs and a hatched shaded flank."""
    stroke, line = p.stroke_mm, p.line_mm
    half = h * rng.uniform(*ICON_HALF)
    apex = np.array([cx + rng.uniform(-ICON_LEAN, ICON_LEAN) * half, base - h])
    left, right = np.array([cx - half, base]), np.array([cx + half, base])
    body = ShapelyPolygon([apex, left, right])
    canvas.shape(body.buffer(line, join_style="mitre", mitre_limit=10.0), white=False)
    core = body.buffer(-stroke, join_style="mitre", mitre_limit=10.0)
    legs = body.difference(core).intersection(box(cx - 2 * h, base - 2 * h, cx + 2 * h, base - stroke - line))

    y_snow = apex[1] + h * (ICON_SNOW[0] + ICON_SNOW[1] * p.snow)
    teeth = int(rng.integers(ICON_TEETH[0], ICON_TEETH[1] + 1))
    a = apex + (left - apex) * (y_snow - apex[1]) / h
    b = apex + (right - apex) * (y_snow - apex[1]) / h
    zig = a + (b - a) * np.linspace(0, 1, 2 * teeth + 1)[:, None]
    zig[1::2, 1] += h * rng.uniform(*ICON_TOOTH, teeth)
    cap = ShapelyPolygon(np.vstack([[apex], zig])).buffer(0).intersection(body)
    canvas.shape(legs.union(cap))

    inside = core.buffer(-line, join_style="mitre", mitre_limit=10.0).difference(cap.buffer(line))
    foot = np.array([apex[0] + rng.uniform(*ICON_FOOT) * half, base])
    shade = inside.intersection(ShapelyPolygon([apex, foot, right + (right - apex)]))
    lit = inside.intersection(ShapelyPolygon([apex, left + (left - apex), foot]))
    # Shaded flank: hatches parallel to the right edge.
    direction = (right - apex) / np.linalg.norm(right - apex)
    normal = np.array([-direction[1], direction[0]])  # points into the triangle
    pitch = ICON_HATCH * (stroke + line)
    hatches = [LineString([apex + normal * (stroke + line + (k + 0.5) * pitch) - direction * h,
                           apex + normal * (stroke + line + (k + 0.5) * pitch) + direction * 2 * h])
               for k in range(math.ceil(half / pitch))]
    canvas.shape(MultiLineString(hatches).buffer(stroke / 2, cap_style="flat").intersection(shade))
    # Sunlit flank: a few spurs leaving the ridge line down to the left.
    ridge = LineString([apex, foot])
    for at in np.sort(rng.uniform(*ICON_SPUR, int(rng.integers(1, 3)))):
        start = np.asarray(ridge.interpolate(at, normalized=True).coords[0])
        spur = LineString([start, start + (left - foot) * 0.45 + (foot - apex) * 0.4])
        canvas.shape(spur.buffer(stroke / 2, cap_style="flat").intersection(lit))


def _peaks(p: MountainsParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    s = scale_mm(p)
    base = y0 + ICON_TOP * s
    row = 0
    pitch = ICON_PITCH * s
    while base - ICON_HEIGHT[1] * s < y1:
        xs = np.arange(x0 - pitch + (row % 2) * pitch / 2, x1 + pitch, pitch)
        xs = xs + rng.uniform(-ICON_JITTER, ICON_JITTER, xs.size) * pitch
        for i in rng.permutation(xs.size):
            _icon(p, canvas, xs[i], base, s * rng.uniform(*ICON_HEIGHT), rng)
            if rng.random() < ICON_FOOTHILL:
                side = rng.choice([-1.0, 1.0])
                _icon(p, canvas, xs[i] + side * rng.uniform(0.3, 0.45) * pitch, base, s * rng.uniform(*ICON_SMALL), rng)
        base += ICON_ROW * s
        row += 1


def _noise(shape: tuple[int, int], sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Gaussian-filtered white noise with unit standard deviation."""
    n = ndimage.gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap")
    return n / max(n.std(), 1e-12)


class _Tip:
    """A growing valley head: its node, heading, branch and the recent nodes of its own valley."""

    __slots__ = ("node", "angle", "turn", "fork_in", "branch", "parent_branch", "travelled", "trail")

    def __init__(self, node: int, angle: float, fork_in: float, branch: int, parent_branch: int, trail: list[int]) -> None:
        self.node, self.angle, self.turn, self.fork_in = node, angle, 0.0, fork_in
        self.branch, self.parent_branch, self.travelled, self.trail = branch, parent_branch, 0.0, trail


def valleys(width: float, height: float, spacing: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dendritic valley network grown inwards from outlets on the edge of a ``width`` x ``height`` area.

    All heads advance one step per round, curving gently and forking to alternating sides; a head stops
    when its next node would come within ``spacing`` of another valley (its own fork and young side valleys
    excepted) or leave the area, so the valleys fill the area about ``spacing`` apart. Returns the node
    positions, each node's downstream (parent) node (-1 at an outlet) and its distance from the outlet.
    """
    step = VALLEY_STEP_MM
    pos: list[np.ndarray] = []
    down: list[int] = []
    along: list[float] = []
    branch: list[int] = []
    parent_branch: list[int] = []
    young: list[bool] = []
    grid: dict[tuple[int, int], list[int]] = {}
    window = int(spacing / step) + 2

    def add(point: np.ndarray, parent: int, tip_branch: int, tip_parent: int, is_young: bool) -> int:
        pos.append(point)
        down.append(parent)
        along.append(along[parent] + step if parent >= 0 else 0.0)
        branch.append(tip_branch)
        parent_branch.append(tip_parent)
        young.append(is_young)
        grid.setdefault((int(point[0] // spacing), int(point[1] // spacing)), []).append(len(pos) - 1)
        return len(pos) - 1

    def blocked(point: np.ndarray, tip: _Tip, is_young: bool) -> bool:
        trail = set(tip.trail)
        cx, cy = int(point[0] // spacing), int(point[1] // spacing)
        for key in ((a, b) for a in range(cx - 1, cx + 2) for b in range(cy - 1, cy + 2)):
            for j in grid.get(key, ()):
                if j in trail or (is_young and branch[j] in (tip.branch, tip.parent_branch)):
                    continue
                if young[j] and parent_branch[j] == tip.branch:
                    continue
                if (pos[j][0] - point[0]) ** 2 + (pos[j][1] - point[1]) ** 2 < spacing * spacing:
                    return True
        return False

    centre = np.array([width, height]) * rng.uniform(*AERIAL_CENTRE, 2)
    perimeter = 2 * (width + height)
    count = max(4, round(perimeter / (VALLEY_OUTLET * spacing)))
    tips: list[_Tip] = []
    for k in range(count):
        t = (k + rng.uniform(0.2, 0.8)) / count * perimeter
        if t < width:
            start = np.array([t, 0.0])
        elif t < width + height:
            start = np.array([width, t - width])
        elif t < 2 * width + height:
            start = np.array([2 * width + height - t, height])
        else:
            start = np.array([0.0, perimeter - t])
        node = add(start, -1, k, -1, False)
        heading = math.atan2(*(centre - start)[::-1]) + rng.normal(0, VALLEY_AIM)
        tips.append(_Tip(node, heading, rng.uniform(*VALLEY_FIRST_FORK) * spacing, k, -1, [node]))
    branches = count
    while tips:
        grown: list[_Tip] = []
        for tip in tips:
            tip.turn = float(np.clip(tip.turn + rng.normal(0, VALLEY_WANDER), -VALLEY_TURN, VALLEY_TURN))
            tip.angle += tip.turn
            point = pos[tip.node] + step * np.array([math.cos(tip.angle), math.sin(tip.angle)])
            is_young = tip.travelled < VALLEY_YOUNG * spacing
            if not (0 < point[0] < width and 0 < point[1] < height) or blocked(point, tip, is_young):
                continue
            node = add(point, tip.node, tip.branch, tip.parent_branch, is_young)
            tip.node, tip.travelled = node, tip.travelled + step
            tip.trail = [*tip.trail[-window:], node]
            tip.fork_in -= step
            if tip.fork_in <= 0:
                side = rng.choice([-1.0, 1.0])
                fork = tip.angle + side * rng.uniform(*VALLEY_FORK_ANGLE)
                grown.append(_Tip(node, fork, rng.uniform(*VALLEY_FORK) * spacing, branches, tip.branch, list(tip.trail)))
                branches += 1
                tip.fork_in = rng.uniform(*VALLEY_FORK) * spacing
            grown.append(tip)
        tips = grown
    return np.array(pos), np.array(down), np.array(along)


def _aerial(p: MountainsParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    width, height = x1 - x0, y1 - y0
    s = scale_mm(p)
    stroke, line = p.stroke_mm, p.line_mm
    spacing = AERIAL_SPACING * s
    pos, down, along = valleys(width, height, spacing, rng)

    # Terrain: valley floors rise upstream, flanks rise at slope 1 from the nearest valley, under a dome.
    g = AERIAL_GRID_MM
    shape = (math.ceil(height / g) + 1, math.ceil(width / g) + 1)
    node = np.full(shape, -1)
    cells = np.clip(np.round(pos / g).astype(int), 0, [shape[1] - 1, shape[0] - 1])
    node[cells[:, 1], cells[:, 0]] = np.arange(len(pos))
    distance, (iy, ix) = ndimage.distance_transform_edt(node < 0, return_indices=True)
    nearest = node[iy, ix]
    gy, gx = np.mgrid[0 : shape[0], 0 : shape[1]] * g
    dome = AERIAL_DOME * s * np.exp(-(((gx - width / 2) / width) ** 2 + ((gy - height / 2) / height) ** 2) * 2)
    floor = VALLEY_RISE * along[nearest] + dome
    h = ndimage.gaussian_filter(floor + distance * g, AERIAL_SMOOTH_MM / g)
    hy, hx = np.gradient(h, g)

    # Ice: a cap above the glacier line and tongues reaching down the valleys below it, narrowing.
    cap = np.quantile(h, 1 - GLACIER * p.snow)
    tongue = np.clip((floor - (cap - TONGUE[0] * s)) / (TONGUE[0] * s), 0.0, 1.0) * TONGUE[1] * spacing
    ice = ndimage.gaussian_filter(((h > cap) | (distance * g < tongue)).astype(float), ICE_SMOOTH_MM / g)
    # Aretes: where the (smoothed) light flips on the ice, i.e. along its crests and the valleys between.
    lit = ndimage.gaussian_filter(hx + hy, ICE_SMOOTH_MM / g) > 0
    flips = lit ^ ndimage.binary_erosion(lit, border_value=1)

    fy = np.clip((canvas.y - y0) / g, 0, shape[0] - 1)
    fx = np.clip((canvas.x - x0) / g, 0, shape[1] - 1)
    yy, xx = np.meshgrid(fy.astype(np.float32), fx.astype(np.float32), indexing="ij")

    def sample(field: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(field.astype(np.float32), [yy, xx], order=1)

    # Sunlit flanks: hachures along the fall line, i.e. across the valley each flank drops to (the distance
    # along the nearest valley, continued across its flank, is constant on a fall line).
    tangent = pos - pos[np.maximum(down, 0)]
    tangent /= np.maximum(np.hypot(tangent[:, 0], tangent[:, 1]), 1e-9)[:, None]
    upstream = along[nearest] + (gx - pos[nearest, 0]) * tangent[nearest, 0] + (gy - pos[nearest, 1]) * tangent[nearest, 1]
    light = sample(hx + hy)
    pitch = AERIAL_HATCH[1] * (stroke + line)
    canvas.mask((light > 0) & (sample(upstream) % np.float32(pitch) < AERIAL_HATCH[0] * stroke))

    on_ice = sample(ice) > 0.5
    canvas.mask(_grow(on_ice, line), white=False)
    canvas.mask(on_ice)
    canvas.mask(on_ice & _grow(sample(flips) > 0.5, BLACK_MARGIN_MM), white=False)
    # Crevasses across the flow: dashed black bands along the contours, CREVASSE[0] strokes apart.
    surface = sample(h)
    slope = sample(np.hypot(hx, hy)) + np.float32(1e-3)
    interval = CREVASSE[0] * stroke * float(np.median(np.hypot(hx, hy)[ice > 0.5]))
    off = (surface / np.float32(interval)) % 1.0
    band = np.minimum(off, 1 - off) * np.float32(interval) / slope < line / 2 + BLACK_MARGIN_MM
    gaps = sample(_noise(shape, CREVASSE[1] / g, rng)) > CREVASSE[2]
    canvas.mask(on_ice & band & gaps, white=False)

    # Rivers: valleys draining enough length, from the ice front (or their head) to the outlet.
    drained = np.full(len(pos), VALLEY_STEP_MM)
    for n in range(len(pos) - 1, 0, -1):
        if down[n] >= 0:
            drained[down[n]] += drained[n]
    iced = ice[cells[:, 1], cells[:, 0]] > 0.5
    river = (drained >= RIVER_LEAST * s) & ~iced
    has_river_child = np.zeros(len(pos), bool)
    has_river_child[down[river & (down >= 0)]] = True
    drawn = np.zeros(len(pos), bool)
    chains: list[tuple[np.ndarray, float]] = []
    for head in np.flatnonzero(river & ~has_river_child).tolist():
        chain = [head]
        while not drawn[chain[-1]] and down[chain[-1]] >= 0:
            drawn[chain[-1]] = True
            chain.append(int(down[chain[-1]]))
        if len(chain) > 2:
            level = min(1.0, math.log(drained[chain[-1]] / (RIVER_LEAST * s)) / math.log(RIVER_WIDEST))
            chains.append((pos[chain] + (x0, y0), stroke * (RIVER_WIDTH[0] + level * (RIVER_WIDTH[1] - RIVER_WIDTH[0]))))
    for xy, w_mm in chains:
        canvas.line(xy, w_mm + 2 * line, white=False, cap="round")
    for xy, w_mm in chains:
        canvas.line(xy, w_mm, cap="round")


def _segment_distance(gx: np.ndarray, gy: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance of the grid points from the segment ``a``-``b`` and the parameter (0 at ``a``, 1 at ``b``) of
    their nearest point on it."""
    d = b - a
    t = np.clip(((gx - a[0]) * d[0] + (gy - a[1]) * d[1]) / max(float(d @ d), 1e-12), 0.0, 1.0)
    return np.hypot(gx - a[0] - t * d[0], gy - a[1] - t * d[1]), t


def relief(p: MountainsParams, rng: np.random.Generator) -> np.ndarray:
    """Hachure terrain (heights in mm) on a ``HACHURE_GRID_MM`` grid over the inner rectangle, rows along y.

    Summits are dart-thrown over the sheet and a margin around it; each is a cone of its own height and
    flank slope, standing on a gentle apron (its foothills). The ridges of a minimum spanning tree join the summits (crest heights blend between the
    two summits and dip to a saddle midway; the flanks fall at the blended slope) and spurs run down from
    every summit. One valley crosses the sheet (sometimes a second one, crossing it): the terrain is cut down to a flat floor along each,
    its walls rising at ``RELIEF_WALL``. The terrain is clamped at the valley floor and smoothed.
    """
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    width, height = x1 - x0, y1 - y0
    s = scale_mm(p)
    g = HACHURE_GRID_MM
    shape = (math.ceil(height / g) + 1, math.ceil(width / g) + 1)
    gy, gx = np.mgrid[0 : shape[0], 0 : shape[1]] * g
    margin = RELIEF_MARGIN * s
    want = max(2, round((width + 2 * margin) * (height + 2 * margin) / (s * s) * RELIEF_SUMMITS))
    summits: list[np.ndarray] = []
    for _ in range(RELIEF_TRIES * want):
        q = rng.uniform((-margin, -margin), (width + margin, height + margin))
        if all(math.dist(q, other) >= RELIEF_APART * s for other in summits):
            summits.append(q)
            if len(summits) == want:
                break
    peaks = np.array(summits)
    tops = s * rng.uniform(*RELIEF_TOP, len(peaks))
    slopes = rng.uniform(*RELIEF_SLOPE, len(peaks))
    h = np.zeros(shape)
    for (cx, cy), top, slope in zip(peaks, tops, slopes, strict=True):
        r = np.hypot(gx - cx, gy - cy)
        h = np.maximum(h, np.maximum(top - slope * r, RELIEF_APRON[0] * top - RELIEF_APRON[1] * slope * r))
    # Ridges: Prim's minimum spanning tree over the summits.
    joined, edges = [0], []
    while len(joined) < len(peaks):
        a, b = min(((i, j) for i in joined for j in range(len(peaks)) if j not in joined),
                   key=lambda e: math.dist(peaks[e[0]], peaks[e[1]]))
        joined.append(b)
        edges.append((a, b))
    for a, b in edges:
        distance, t = _segment_distance(gx, gy, peaks[a], peaks[b])
        crest = tops[a] + t * (tops[b] - tops[a]) - RELIEF_SADDLE * min(tops[a], tops[b]) * np.sin(math.pi * t)
        h = np.maximum(h, crest - (slopes[a] + t * (slopes[b] - slopes[a])) * distance)
    for (cx, cy), top, slope in zip(peaks, tops, slopes, strict=True):
        for _ in range(int(rng.integers(RELIEF_SPURS[0], RELIEF_SPURS[1] + 1))):
            turn, length = rng.uniform(0, 2 * math.pi), rng.uniform(*RELIEF_SPUR) * s
            end = np.array([cx + length * math.cos(turn), cy + length * math.sin(turn)])
            distance, t = _segment_distance(gx, gy, np.array([cx, cy]), end)
            h = np.maximum(h, top * (1 - RELIEF_SPUR_DROP * t) - slope * distance)
    # Valleys: smooth curves across the sheet, each with a flat floor.
    floor = np.full(shape, np.inf)
    across = rng.random() < 0.5  # the first valley runs along x, else along y; a second one crosses it
    for second in range(1 + int(rng.random() < RELIEF_SECOND_VALLEY)):
        across ^= bool(second)
        span, side = (width, height) if across else (height, width)
        u = np.linspace(-margin, span + margin, math.ceil((span + 2 * margin) / g) + 1)
        wave, phase = rng.uniform(*RELIEF_MEANDER) * s, rng.uniform(0, 2 * math.pi)
        v = side * rng.uniform(0.25, 0.75) + RELIEF_SWING * s * np.sin(2 * math.pi * u / wave + phase)
        xy = np.column_stack([u, v] if across else [v, u])
        cells = np.round(xy / g).astype(int)
        inside = (cells[:, 0] >= 0) & (cells[:, 0] < shape[1]) & (cells[:, 1] >= 0) & (cells[:, 1] < shape[0])
        track = np.ones(shape, bool)
        track[cells[inside, 1], cells[inside, 0]] = False
        if track.all():
            continue
        distance = ndimage.distance_transform_edt(track) * g
        floor = np.minimum(floor, np.maximum(distance - RELIEF_FLOOR * s / 2, 0.0))
    h = np.minimum(h, RELIEF_WALL * floor)
    return ndimage.gaussian_filter(h, RELIEF_SMOOTH_MM / g)


def _sagitta(path: np.ndarray) -> float:
    """Largest distance of the polyline ``path`` from the chord between its ends."""
    chord = path[-1] - path[0]
    length = math.hypot(*chord)
    if length < 1e-9:
        return 0.0
    rel = path - path[0]
    return float(np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0]).max() / length)


def _hachure(p: MountainsParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, _, _ = canvas.bounds
    s = scale_mm(p)
    stroke, line = p.stroke_mm, p.line_mm
    g = HACHURE_GRID_MM
    h = relief(p, rng)
    hy, hx = np.gradient(h, g)
    slope = np.hypot(hx, hy)
    typical = sum(RELIEF_SLOPE) / 2  # the summits' mean flank slope
    band = HACHURE_BAND * s
    interval = typical * band
    widest = HACHURE_WIDE * stroke
    pitch = widest + line + 2 * BLACK_MARGIN_MM

    # Seeds along every contour, spaced by the local slope: dense on steep ground, sparse on gentle.
    gen = contour_generator(np.arange(h.shape[1]) * g, np.arange(h.shape[0]) * g, h, line_type=LineType.Separate)
    seeds, tops = [], []
    for level in np.arange(interval / 2, h.max(), interval):
        for path in gen.lines(level):
            steep = ndimage.map_coordinates(slope, [path[:, 1] / g, path[:, 0] / g], order=1, mode="nearest") / typical
            spacing = pitch * np.clip(1 / np.maximum(steep, 1e-9), 1.0, HACHURE_SPARSE)
            ds = np.hypot(*np.diff(path, axis=0).T)
            count = np.concatenate([[0.0], np.cumsum(ds / spacing[:-1])]) + rng.uniform()
            at = np.flatnonzero(np.diff(np.floor(count)) > 0)
            seeds.append(path[at + 1])
            tops.append(np.full(at.size, level + interval))
    if not seeds:
        return

    # Trace every seed uphill along the gradient to the next contour, or to a crest (where the way up turns).
    pos, top = np.concatenate(seeds), np.concatenate(tops)
    steps = math.ceil(HACHURE_LONGEST * band / HACHURE_STEP_MM)
    trail = np.full((steps + 1, len(pos), 2), np.nan)
    trail[0] = pos
    active = np.ones(len(pos), bool)
    start = np.zeros_like(pos)
    for k in range(steps):
        at = [pos[:, 1] / g, pos[:, 0] / g]
        up = np.column_stack([ndimage.map_coordinates(hx, at, order=1, mode="nearest"),
                              ndimage.map_coordinates(hy, at, order=1, mode="nearest")])
        norm = np.hypot(up[:, 0], up[:, 1])
        up /= np.maximum(norm, 1e-12)[:, None]
        if k == 0:
            start = up.copy()
        crest = active & ((np.einsum("ij,ij->i", up, start) < math.cos(HACHURE_TURN)) | (norm < HACHURE_FLAT * typical))
        active &= ~crest
        pos = np.where(active[:, None], pos + HACHURE_STEP_MM * up, pos)
        trail[k + 1] = np.where(active[:, None], pos, np.nan)
        active &= ndimage.map_coordinates(h, [pos[:, 1] / g, pos[:, 0] / g], order=1, mode="nearest") < top
        if not active.any():
            break
    paths = [trail[:, i][~np.isnan(trail[:, i, 0])] for i in np.flatnonzero(~active)]
    trim = line / 2 + HACHURE_TRIM_MM
    strokes: list[tuple[float, LineString, float]] = []
    for path in paths:
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        inside = (arc >= trim) & (arc <= arc[-1] - trim)
        if arc[-1] < 2 * trim + HACHURE_SHORTEST * stroke or inside.sum() < 2 or _sagitta(path) >= HACHURE_BEND * arc[-1]:
            continue
        rise = float(np.ptp(ndimage.map_coordinates(h, [path[[0, -1], 1] / g, path[[0, -1], 0] / g], order=1)))
        steep = rise / arc[-1] / typical
        w_mm = stroke + (widest - stroke) * float(np.clip((steep - HACHURE_STEEP[0]) / (HACHURE_STEEP[1] - HACHURE_STEEP[0]),
                                                          0.0, 1.0))
        strokes.append((steep, LineString(path[inside] + (x0, y0)), w_mm))
    if not strokes:
        return
    # Strokes crowd where they converge (summits, ridge crests): of strokes closer than a line, the steeper stays.
    reach = shapely.buffer(np.array([path for _, path, _ in strokes]), [w / 2 + line / 2 for _, _, w in strokes],
                           cap_style="flat")
    tree = shapely.STRtree(reach)
    keep = np.zeros(len(strokes), bool)
    for i in sorted(range(len(strokes)), key=lambda i: -strokes[i][0]):
        keep[i] = not keep[tree.query(reach[i], predicate="intersects")].any()
    for (_, path, w_mm), kept in zip(strokes, keep, strict=True):
        if kept:
            canvas.line(np.asarray(path.coords), w_mm)


PAINTERS = {"snowcap": _snowcap, "range": _range, "peaks": _peaks, "aerial": _aerial, "hachure": _hachure}
"""Scene painter per view."""


def _bridge_necks(white: np.ndarray, radius_px: float) -> np.ndarray:
    """``white`` with every black neck narrower than ``2 * radius_px`` widened by a bridge (as in ``ocean``).

    The neck splits the black's core (the pixels farther than ``radius_px`` from the white), so the
    core's components are joined as ``join_black`` joins black components; its bridges, ``2 * radius_px``
    wide, cut the white back across each neck.
    """
    rim = math.ceil(radius_px)  # bridges ending in the core at the raster edge stay inside the array
    joined = np.pad(ndimage.distance_transform_edt(~white) <= radius_px, rim)  # the white grown to the core's border
    join_black(joined, radius_px)
    return white & joined[rim:-rim, rim:-rim]


def _white_mask(white: np.ndarray, p: MountainsParams) -> np.ndarray:
    """Cleaned ``white``: wide enough, its black wide enough, neck-free and in one piece with the frame."""
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.min_feature_mm)
    white = _bridge_necks(~opening(~opening(white, gap_px), feature_px), feature_px)
    join_black(white, feature_px)
    return opening(white, gap_px)  # only turns white into black, so the black stays in one piece


def generate(params: MountainsParams) -> Pattern:
    """Build the mountains pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    canvas = _Canvas(p)
    PAINTERS[p.view](p, canvas, rng)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = [region.intersection(inner) for region in regions(_white_mask(canvas.white(), p), canvas.x, canvas.y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes: list[Polygon] = separate_holes(cut, radius, p.min_feature_mm)
    meta: dict[str, object] = {
        "view": p.view,
        "scale_mm": round(scale_mm(p), 4),
        "snow": round(p.snow, 4),
        "stroke_mm": round(p.stroke_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "mountains", meta)
