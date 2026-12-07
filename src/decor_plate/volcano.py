"""Volcano: volcanic scenes drawn as white strokes in a black sheet.

``scene`` picks the picture (``scale_mm`` sets the size of its main motif):

- ``eruption``: side view of an erupting stratovolcano. The cone has concave flanks (its height falls
  off as a power of the distance from the summit); its silhouette is a white line, its body is shaded
  by dashed generator lines that converge on the crater (long dashes on the lit left flank, short
  stipple on the shadowed right one), and branching lava flows run down from the crater rim, each
  cut into the shading by a black halo. Above the glowing crater a cauliflower ash plume rises,
  drifts and spreads into an umbrella: rows of puffs that grow with the height, painted top down so
  every lower puff hides the bottom of the ones behind it, leaving the scalloped upper arcs (and a
  dashed inner billow on the lit side). Lava bombs fly on ballistic arcs (a dashed trail behind a
  round bomb), and dashed swell lines mark the sea at the foot.
- ``fountain``: a Strombolian / Hawaiian fire fountain at night: a dense fan of dashed parabolic bomb
  trajectories (launch angles normally spread around the vertical, apex heights random, oblique ones
  lower) rising from the glowing vent and falling back onto the black cone or the ground; each
  trajectory's black halo cuts the ones behind it, so crossings read as over and under. The cone's
  silhouette is a white line, sparks are scattered along the fan and glowing rivulets run down the
  upper flanks.
- ``caldera``: a caldera seen from above, lit from the upper left. A dashed rim crest encloses a band
  of radial cliff hachures (shortened on the inner wall turned from the light) and a crater lake
  (dashed ripple rows) holding a small island cone (its own crater ring and radial slopes). Dendritic
  erosion gullies radiate from the rim down the outer flanks, each wandering by a smooth noise; wherever
  two neighbours drift apart, a tributary branches off one of them, and gullies on the shadowed flank
  are dashed. A few lava flow lobes run out over them towards the corners: tongues with a white levee
  open at the source and white pressure ridges (ogives) bowed downstream.
- ``lava``: close-up of ropy pahoehoe lava: dart-thrown, overlapping toes of varied width and heading
  flowing down the sheet, painted downstream first so every upstream toe's front lies on top. Each toe
  is rimmed by a glowing, jagged crack (with black breaks) and filled with ropes: parabolic arcs bowed
  towards its front, cut into twisted beads and clipped clear of the rim; every few ropes a jagged
  crack between crust plates instead.
- ``field``: a volcanic field seen from above: dart-thrown cinder cones standing in a lava plain. The
  plain is a uniform stream deflected round every cone (one potential-flow cylinder per cone,
  superposed), drawn as dashed streamlines (contours of the stream function). Each cone is lit from
  the upper left: white wedges widening down the lit flank (split by a black line wherever they grow
  too wide), a dashed foot on the shadowed flank, a crater ring and a lit crescent on the crater's far
  inner wall. Some are breached horseshoe cones whose ring opens downstream and spills a lava tongue
  (levee and ogives) that turns into the stream.

Every scene is painted into a raster of 0.1 mm pixels over the inner rectangle (white strokes, and
black halos where something in front hides what lies behind). As in ``ocean`` the white is opened
with a disk of min_gap / 2, the black with a disk of min_feature / 2 (both plus a margin covering the
contour smoothing), black necks narrower than min_feature are bridged, every black component is
joined to the frame by the bridges of a minimum spanning tree (rings, puffs and crossing trajectories
can enclose black; the bridges cut them at the narrowest necks) and the white is opened again. The
white regions are vectorised (exteriors only), clipped to the inner rectangle, opened with a disk of
radius >= min_gap / 2, and holes closer than min_feature are trimmed apart, larger first. So the holes
are disjoint, simply connected, at least min_gap wide, >= min_feature apart and inside the inner
rectangle, and the material is one region together with the frame. Strokes are at least
``stroke_mm`` wide and laid out ``line_mm`` apart, so the cleanup rarely has to merge, cut or trim them.

Implemented from scratch for this project.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from contourpy import LineType, contour_generator
from scipy import ndimage
from shapely.geometry import LineString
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

Scene = Literal["eruption", "fountain", "caldera", "lava", "field"]
Bounds = tuple[float, float, float, float]

DEFAULT_SHARE: dict[Scene, float] = {"eruption": 0.38, "fountain": 0.24, "caldera": 0.62, "lava": 0.3, "field": 0.3}
"""Main motif size per scene when ``scale_mm`` is 0, as a fraction of the shorter inner side: cone height
(eruption, fountain), caldera rim diameter, toe width (lava), largest cinder cone diameter (field)."""

SCALE_FLOOR: dict[Scene, float] = {"eruption": 20.0, "fountain": 15.0, "caldera": 30.0, "lava": 24.0, "field": 20.0}
"""Smallest ``scale_mm`` per scene for 2 mm strokes 1.5 mm apart (it grows with ``stroke_mm + line_mm``); the
default size never drops below it either."""

FLOOR_SPACING_MM = 3.5
"""``stroke_mm + line_mm`` that ``SCALE_FLOOR`` is given for."""

STROKE_MARGIN_MM = 0.2
"""Extra white width beyond the raster opening, so the thinnest strokes survive the cleanup."""

PITCH_MARGIN_MM = 0.5
"""Extra black between two parallel strokes beyond ``line_mm``."""

STEP_MM = 0.8
"""Sampling step along stroke centre lines."""

LIGHT = -0.75 * math.pi
"""Direction the light comes from in the plan views (screen angle: the upper left)."""

# Eruption.
ERUPTION_GROUND = 0.13
"""Height of the ground (sea) line above the inner bottom edge, as a fraction of the inner height."""

ERUPTION_CRATER = 0.12
"""Crater half-width in cone heights."""

ERUPTION_BASE = 1.45
"""Cone base half-width in cone heights."""

CONCAVITY = 1.7
"""Exponent of the flank profile: height ``h ((B - d) / (B - c)) ** CONCAVITY`` at distance ``d`` from the axis."""

OUTLINE = 1.4
"""Width of a cone silhouette line in strokes."""

HACHURE_SPACING = 2.4
"""Spacing of the shading generators at the cone base, in stroke pitches."""

HACHURE_DASH = ((10.0, 30.0), (2.0, 3.0), (3.0, 7.0), (3.0, 7.0))
"""Dash and gap length ranges (mm) of the shading on the lit flank, then on the shadowed flank."""

FLOWS = (3, 5)
"""Range of lava flows down the flanks (eruption)."""

FLOW_WIDTH = (3.2, 1.0)
"""Width of a flank lava flow at its source and at its end, in strokes."""

FLOW_REACH = (0.45, 0.85)
"""Reach of a flank lava flow down the flank, as a fraction of the flank length."""

PLUME_PUFF = (0.09, 0.24)
"""Puff radius at the vent and at the top of the plume, in cone heights."""

PLUME_SPREAD = 0.32
"""Growth of the plume half-width per mm of rise."""

PLUME_UMBRELLA = (0.55, 0.3)
"""Rise (fraction of the plume height) where the umbrella starts spreading, and its extra half-width
as a fraction of the inner width."""

PLUME_DRIFT = 0.18
"""Downwind drift of the plume's top, as a fraction of its height."""

PUFF_ARC = math.radians(125)
"""Half-angle of a puff's white arc around its top (the bottom stays open, hidden by lower puffs)."""

BOMBS = 9
"""Lava bombs in flight (eruption)."""

BOMB_RADIUS = (1.1, 1.5)
"""Bomb radius range in strokes."""

# Fountain.
FOUNTAIN_GROUND = 0.1
"""Height of the ground line above the inner bottom edge, as a fraction of the inner height."""

FOUNTAIN_BASE = 1.6
"""Cone base half-width in cone heights (a low cinder cone)."""

FOUNTAIN_CRATER = 0.1
"""Crater half-width in cone heights."""

JETS = 55
"""Bomb trajectories in the fan on the contest sheet (scaled with the sheet's area above the vent)."""

JET_SPREAD = 0.3
"""Standard deviation of the launch angle from the vertical (radians); angles are clipped at 2.5 of it."""

JET_APEX = (0.35, 1.0)
"""Apex height range of a vertical trajectory, as a fraction of the room above the vent (oblique ones
reach ``cos^2`` of that)."""

JET_DASH = ((6.0, 18.0), (2.5, 5.0))
"""Dash and gap length ranges (mm) along a trajectory."""

JET_START = 0.1
"""Share of the room above the vent each trajectory skips before its first dash (beyond the vent glow)."""

SPARKS = 0.6
"""Mean sparks per trajectory, scattered around it."""

# Caldera.
SHORE = 0.76
"""Lake shore radius as a fraction of the rim radius."""

ISLAND = (0.25, 0.32)
"""Island cone radius and its centre's offset from the lake centre, as fractions of the shore radius."""

GULLY_SPACING = 2.0
"""Least spacing between neighbouring gullies, in stroke pitches (a tributary branches off at twice that)."""

GULLY_WANDER_MM = 4.0
"""Sideways wander amplitude of a gully (mm)."""

GULLY_PERIOD_MM = 70.0
"""Longest wavelength of a gully's wander (mm)."""

GULLY_BRANCH_MM = 6.0
"""Distance over which a tributary veers from its parent gully out to the middle of the gap (mm, 1/e)."""

CALDERA_FLOWS = (2, 3)
"""Range of lava flow lobes on the outer flanks."""

CALDERA_FLOW_WIDTH = (0.2, 0.5)
"""Width of a caldera flank lava flow at its source and at its front, in rim radii."""

LEVEE = 1.2
"""Width of a lava tongue's levee in strokes."""

OGIVE_PITCH = 1.3
"""Pressure ridge (ogive) spacing along a lava tongue, in stroke pitches."""

OGIVE_BOW = 0.5
"""Downstream bow of a pressure ridge as a fraction of its half-length."""

# Lava.
TOE_LENGTH = 2.0
"""Length of a toe upstream of its front centre, in toe widths."""

TOE_FRONT = 0.95
"""Depth of a toe's front (half-ellipse) as a fraction of its half-width."""

TOE_SIZE = (0.6, 1.3)
"""Toe width range as a fraction of ``scale_mm``."""

TOE_SPACING = 0.85
"""Least distance between two toe fronts, as a fraction of their mean width."""

TOE_ATTEMPTS = 3000
"""Dart throws when placing toe fronts."""

TOE_TURN = 0.5
"""Standard deviation of a toe's flow direction from straight down the sheet (radians)."""

TOE_BREAKS = 3
"""Black breaks in a toe's rim crack."""

ROPE_PITCH = 1.6
"""Rope spacing along the flow in stroke pitches (the parabolas' slanted ends sit closer together)."""

ROPE_BOW = 0.7
"""Depth of a rope's parabola as a fraction of its half-length."""

ROPE_WIGGLE = (0.06, 1.9)
"""Rope wrinkle amplitude and wavelength in stroke pitches (neighbouring ropes wrinkle nearly in phase)."""

ROPE_BEAD = (4.0, 9.0)
"""Length range of the beads a rope is twisted into (mm)."""

ROPE_CRACK_EVERY = 5
"""Every this many ropes, a jagged crust crack instead."""

CRACK_WIDTH = 1.5
"""Width of a glowing crack in strokes."""

CRACK_JAG = 0.2
"""Zigzag amplitude of a crack in strokes."""

# Field.
CONE_SIZE = (0.45, 1.0)
"""Cinder cone diameter range as a fraction of ``scale_mm``."""

CONE_SPACING = 1.25
"""Least distance between two cone centres as a multiple of the sum of their radii (plus a pitch)."""

CONE_CRATER = 0.38
"""Crater radius as a fraction of the cone radius."""

BREACHED = 0.35
"""Share of cones tried for a breach (horseshoe cone with a lava flow); at least two are tried."""

CONE_TERMINATOR = -0.15
"""Hachures cover the flank where the cosine between its outward direction and the light exceeds this."""

CRESCENT = 0.4
"""Offset of the shading disk that leaves the lit crescent in a crater, as a fraction of the crater floor radius."""

WEDGE_MAX = 3.5
"""Widest lit-flank wedge in strokes before a black line splits it in two."""

BREACH = math.radians(80)
"""Opening angle of a breached crater ring."""

CONE_ATTEMPTS = 3000
"""Dart throws when placing cinder cones."""

FIELD_FLOW = (2.0, 3.5)
"""Length range of the lava tongue a breached cone spills downstream, in cone radii."""

FIELD_FLOW_WIDTH = (0.7, 1.1)
"""Width of a breach's lava tongue at its source and at its front, in cone radii."""

FIELD_WAKE = 1.1
"""Radius of the cylinder a cone sets in the lava stream, in cone radii (plus a stroke pitch)."""

FIELD_STREAM = 2.0
"""Streamline spacing of the lava plain far from the cones, in stroke pitches."""

FIELD_STREAM_DASH = ((8.0, 24.0), (2.5, 4.0))
"""Dash and gap length ranges (mm) along a streamline."""

FIELD_GRID_MM = 0.5
"""Grid step of the stream function sampled for the streamlines."""


@dataclass(frozen=True)
class VolcanoParams:
    scene: Scene = "eruption"  # eruption (erupting cone with ash plume) | fountain (night fire fountain) | caldera (caldera lake from above) | lava (ropy pahoehoe close-up) | field (cinder-cone field from above)
    scale_mm: float = 0.0  # main motif size; 0 fits the sheet (cone height, caldera diameter, lava toe width, largest cinder cone)
    stroke_mm: float = 2.0  # white width of the thinnest strokes (shading, ropes, trajectories, gullies)
    line_mm: float = 1.5  # least black between two strokes
    seed: int = 0  # random seed of flows, puffs, bombs, trajectories, gullies, toes and cones
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def scale_floor_mm(p: VolcanoParams) -> float:
    """Smallest main motif size for the scene's strokes and lines."""
    return SCALE_FLOOR[p.scene] * max(1.0, (p.stroke_mm + p.line_mm) / FLOOR_SPACING_MM)


def scale_mm(p: VolcanoParams) -> float:
    """Effective main motif size: ``scale_mm``, or the scene's share of the shorter inner side (at least the floor)."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return p.scale_mm or max(DEFAULT_SHARE[p.scene] * min(x1 - x0, y1 - y0), scale_floor_mm(p))


def least_stroke_mm(p: VolcanoParams) -> float:
    """Narrowest stroke that survives the raster opening of the white."""
    return 2 * radius_px(p.min_gap_mm) * RASTER_MM + STROKE_MARGIN_MM


def _round_up(value: float) -> float:
    return math.ceil(value * 10 - 1e-9) / 10


def _validate(p: VolcanoParams) -> None:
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
        raise ValueError(f"scale_mm must be >= 0 (0 fits the scene to the sheet), got {p.scale_mm:g}")
    floor = scale_floor_mm(p)
    if p.scale_mm and p.scale_mm < floor:
        raise ValueError(
            f"scale_mm {p.scale_mm:g} is too small for {p.scene} strokes {p.stroke_mm:g} mm wide and {p.line_mm:g} mm apart;"
            f" use scale_mm >= {_round_up(floor):g}"
        )


class _Canvas:
    """The ``fieldholes`` raster over the inner rectangle plus a black pad (the frame), painted with PIL."""

    def __init__(self, p: VolcanoParams) -> None:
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

    def shape(self, shape: ShapelyPolygon, white: bool = True) -> None:
        for part in getattr(shape, "geoms", (shape,)):
            if not part.is_empty:
                self.polygon(np.asarray(part.exterior.coords), white)

    def disk(self, centre: tuple[float, float], radius: float, white: bool = True) -> None:
        ((cx, cy),) = self._px(np.array([centre]))
        r = radius / RASTER_MM
        self.draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255 if white else 0)

    def ribbon(self, pts: np.ndarray, widths: np.ndarray | float, white: bool = True) -> None:
        """A stroke along ``pts`` whose width follows ``widths`` (one quad per segment, so tight bends fill)."""
        if len(pts) < 2:
            return
        d = np.gradient(pts, axis=0)
        n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
        half = (np.broadcast_to(widths, len(pts)) / 2)[:, None] * n
        left, right = pts + half, pts - half
        for i in range(len(pts) - 1):
            self.polygon(np.array([left[i], left[i + 1], right[i + 1], right[i]]), white)

    def white(self) -> np.ndarray:
        white = np.asarray(self.image) > 127
        pad = self.pad
        white[:pad] = white[-pad:] = False
        white[:, :pad] = white[:, -pad:] = False
        return white


def _arclength(pts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])


def _resample(pts: np.ndarray, step: float = STEP_MM) -> np.ndarray:
    """``pts`` resampled at about ``step`` mm along its length."""
    s = _arclength(pts)
    q = np.linspace(0, s[-1], max(2, math.ceil(s[-1] / step) + 1))
    return np.column_stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])])


def _dashes(
    pts: np.ndarray, dash: tuple[float, float], gap: tuple[float, float], rng: np.random.Generator, least: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Random-length dashes along ``pts``: ``(points, arclength fraction)`` pairs, the first one starting at a random phase.

    Dashes shorter than ``least`` are dropped (they would round to dots).
    """
    s = _arclength(pts)
    total = s[-1]
    out = []
    start = -rng.uniform(0, dash[1])
    while start < total:
        stop = start + rng.uniform(*dash)
        a, b = max(start, 0.0), min(stop, total)
        if b - a >= least:
            q = np.linspace(a, b, max(2, math.ceil((b - a) / STEP_MM) + 1))
            out.append((np.column_stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])]), q / max(total, 1e-9)))
        start = stop + rng.uniform(*gap)
    return out


def _arc(centre: tuple[float, float], radius: float, a0: float, a1: float) -> np.ndarray:
    """Circular arc from angle ``a0`` to ``a1`` (radians, screen coordinates: y down)."""
    n = max(3, math.ceil(abs(a1 - a0) * radius / STEP_MM) + 1)
    t = np.linspace(a0, a1, n)
    return np.column_stack([centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t)])


def _noise(rng: np.random.Generator, period: float, terms: int = 4) -> Callable[[np.ndarray], np.ndarray]:
    """Smooth random function of unit-ish amplitude: a sum of sines whose longest wavelength is ``period``."""
    k = np.arange(1, terms + 1)
    amp = 1 / k
    amp = amp / amp.sum()
    phase = rng.uniform(0, 2 * math.pi, terms)
    freq = k * rng.uniform(0.8, 1.25, terms) * 2 * math.pi / period

    def f(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (amp[:, None] * np.sin(freq[:, None] * t.ravel()[None, :] + phase[:, None])).sum(axis=0).reshape(t.shape)

    return f


def _pitch(p: VolcanoParams) -> float:
    return p.stroke_mm + p.line_mm + PITCH_MARGIN_MM


def _tongue_rim(path: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Outline of a tongue around the centre line ``path`` (source first) with full ``widths``: its left side, the
    rounded front, then its right side back to the source."""
    d = np.gradient(path, axis=0)
    t = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
    n = np.column_stack([-t[:, 1], t[:, 0]])
    left = path + n * (widths / 2)[:, None]
    right = path - n * (widths / 2)[:, None]
    phi = math.atan2(t[-1, 1], t[-1, 0])
    cap = _arc((path[-1, 0], path[-1, 1]), widths[-1] / 2, phi + math.pi / 2, phi - math.pi / 2)
    return np.concatenate([left, cap[1:-1], right[::-1]])


def _tongue(p: VolcanoParams, canvas: _Canvas, path: np.ndarray, widths: np.ndarray, rng: np.random.Generator) -> None:
    """A lava flow lobe: a black halo, a white levee along its sides and front (open at the source), and white
    pressure ridges (ogives) bowed downstream between the levees, clear of them by a line."""
    s, line = p.stroke_mm, p.line_mm
    path = _resample(path)
    widths = np.interp(_arclength(path) / _arclength(path)[-1], np.linspace(0, 1, len(widths)), widths)
    outline = ShapelyPolygon(_tongue_rim(path, widths)).buffer(0)
    canvas.shape(outline.buffer(line + s / 2), white=False)
    canvas.ribbon(_resample(_tongue_rim(path, widths - LEVEE * s)), LEVEE * s)
    arc = _arclength(path)
    d = np.gradient(path, axis=0)
    t = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
    pitch = OGIVE_PITCH * _pitch(p)
    at = arc[-1] - 0.2 * pitch
    while at > pitch:
        i = min(int(np.searchsorted(arc, at)), len(path) - 1)
        half = widths[i] / 2 - LEVEE * s - line - 0.4 - s / 2
        if half > 1.5 * s:
            v = np.linspace(-1, 1, max(9, math.ceil(2 * half / STEP_MM)))
            normal = np.array([-t[i, 1], t[i, 0]])
            canvas.ribbon(path[i] + np.outer(v * half, normal) + np.outer(OGIVE_BOW * half * (1 - v * v), t[i]), s)
        at -= pitch * rng.uniform(0.9, 1.1)


# --- eruption -------------------------------------------------------------------------------------


def _cone_profile(yg: float, h: float, c: float, b: float) -> Callable[[np.ndarray], np.ndarray]:
    """Flank height (screen y) at distance ``d`` from the cone axis."""

    def y(d: np.ndarray) -> np.ndarray:
        f = np.clip((b - np.asarray(d, dtype=float)) / (b - c), 0.0, 1.0)
        return yg - h * f**CONCAVITY

    return y


def _flank_line(xc: float, u: float, d: np.ndarray, profile: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Generator line of the cone at ``u`` (-1 left silhouette, 1 right) over distances ``d`` from the axis."""
    return np.column_stack([xc + u * d, profile(d)])


def _sea(p: VolcanoParams, canvas: _Canvas, top: float, rng: np.random.Generator) -> None:
    """Dashed swell lines from ``top`` down to the inner bottom edge, their pitch growing towards the viewer."""
    x0, _, x1, y1 = canvas.bounds
    pitch = _pitch(p)
    y = top + pitch
    k = 0
    while y < y1 - p.stroke_mm / 2:
        grow = 1 + 0.6 * k
        x = x0 - rng.uniform(0, 20)
        while x < x1:
            length = rng.uniform(4, 16) * grow
            canvas.ribbon(np.array([[x, y], [x + length, y]]), p.stroke_mm)
            x += length + rng.uniform(3, 9) * grow
        y += pitch * (1.3 + 0.25 * k)
        k += 1


def _flank_flows(
    p: VolcanoParams, canvas: _Canvas, xc: float, c: float, b: float, profile: Callable[[np.ndarray], np.ndarray],
    count: int, width: float, rng: np.random.Generator,
) -> None:
    """Branching lava flows from the crater rim down the flanks, each cut into the shading by a black halo."""
    paths = []
    for _ in range(count):
        u0 = rng.choice([-1, 1]) * rng.uniform(0.12, 0.6)
        reach = c + (b - c) * rng.uniform(*FLOW_REACH)
        d = np.linspace(c, reach, max(8, math.ceil((reach - c) / STEP_MM)))
        wander = _noise(rng, (b - c) * 0.8)
        u = np.clip(u0 + 0.25 * wander(d) * (d - c) / (b - c), -0.85, 0.85)
        main = _flank_line(xc, 0.0, d, profile)
        main[:, 0] = xc + u * d
        w = np.linspace(width, p.stroke_mm, len(d))
        paths.append((main, w))
        fork = int(len(d) * rng.uniform(0.3, 0.6))
        spread = rng.choice([-1, 1]) * rng.uniform(0.12, 0.25)
        tail = d[fork:][: int((len(d) - fork) * rng.uniform(0.5, 0.9))]
        if len(tail) > 4:
            ub = np.clip(u[fork : fork + len(tail)] + spread * np.linspace(0, 1, len(tail)) ** 0.7, -0.85, 0.85)
            branch = np.column_stack([xc + ub * tail, profile(tail)])
            paths.append((branch, np.linspace(w[fork] * 0.8, p.stroke_mm, len(tail))))
    for path, w in paths:
        canvas.ribbon(path, w + 2 * p.line_mm + 1.0, white=False)
    for path, w in paths:
        canvas.ribbon(path, w)


def _cone_shading(
    p: VolcanoParams, canvas: _Canvas, xc: float, c: float, b: float, profile: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
) -> None:
    """Dashed generator lines converging on the crater: long dashes on the lit left flank, stipple on the right."""
    x0, _, x1, _ = canvas.bounds
    pitch = _pitch(p)
    du = HACHURE_SPACING * pitch / b
    n = int((1 - 1.5 * pitch / b) / du)
    edge = np.linspace(c, b, max(3, math.ceil((b - c) / STEP_MM)))
    silhouette = np.concatenate([_flank_line(xc, -1, edge, profile), _flank_line(xc, 1, edge, profile)])
    clear = (OUTLINE + 1) * p.stroke_mm / 2 + p.line_mm + PITCH_MARGIN_MM
    for k in range(-n, n + 1):
        u = k * du
        level = (k & -k).bit_length() - 1 if k else 8
        start = max(c * 1.6, 1.2 * pitch / (du * 2 ** max(level, 0)))
        stop = min(b, (x1 - xc) / u if u > 0 else (xc - x0) / -u if u < 0 else b)
        if stop <= start + 3:
            continue
        d = np.linspace(start, stop, max(3, math.ceil((stop - start) / STEP_MM)))
        line = _flank_line(xc, u, d, profile)
        near = np.hypot(*(line[:, None, :] - silhouette[None, :, :]).transpose(2, 0, 1)).min(axis=1) < clear
        if near.any():
            line = line[: int(np.argmax(near))]
        if len(line) < 3:
            continue
        lit = u <= 0
        dash, gap = (HACHURE_DASH[0], HACHURE_DASH[1]) if lit else (HACHURE_DASH[2], HACHURE_DASH[3])
        for piece, _ in _dashes(line, dash, gap, rng, p.stroke_mm):
            canvas.ribbon(piece, p.stroke_mm)


def _cone_outline(
    p: VolcanoParams, canvas: _Canvas, xc: float, c: float, b: float, profile: Callable[[np.ndarray], np.ndarray]
) -> None:
    x0, _, x1, _ = canvas.bounds
    for u, edge in ((-1, xc - x0), (1, x1 - xc)):
        stop = min(b, edge + 2)
        d = np.linspace(c, stop, max(3, math.ceil((stop - c) / STEP_MM)))
        canvas.ribbon(_flank_line(xc, u, d, profile), OUTLINE * p.stroke_mm)


def _plume(p: VolcanoParams, canvas: _Canvas, vent: tuple[float, float], h: float, c: float, rng: np.random.Generator) -> None:
    """Cauliflower ash column rising from ``vent``, drifting and spreading into an umbrella at the top."""
    x0, y0, x1, _ = canvas.bounds
    rise = vent[1] - y0
    pitch = _pitch(p)
    puffs = []
    t = 0.0
    while t < rise + PLUME_PUFF[1] * h:
        f = min(t / rise, 1.0)
        r = h * (PLUME_PUFF[0] + (PLUME_PUFF[1] - PLUME_PUFF[0]) * f)
        g = np.clip((f - PLUME_UMBRELLA[0]) / (1 - PLUME_UMBRELLA[0]), 0, 1)
        half = 0.8 * c + PLUME_SPREAD * t + PLUME_UMBRELLA[1] * (x1 - x0) * g * g * (3 - 2 * g)
        centre = vent[0] + PLUME_DRIFT * rise * f * f
        count = max(1, round(2 * half / (1.15 * r)))
        xs = centre + (np.arange(count) - (count - 1) / 2) * (2 * half / count) if count > 1 else np.array([centre])
        for x in xs:
            rr = r * rng.uniform(0.8, 1.2)
            puffs.append((x + rng.uniform(-0.2, 0.2) * r, vent[1] - t - rng.uniform(-0.15, 0.15) * r, rr))
        t += 0.72 * r
    for x, y, r in sorted(puffs, key=lambda q: q[1]):
        canvas.disk((x, y), r + p.stroke_mm / 2, white=False)
        canvas.ribbon(_arc((x, y), r, -math.pi / 2 - PUFF_ARC, -math.pi / 2 + PUFF_ARC), p.stroke_mm * 1.2)
        inner = r - pitch * 1.1
        if inner > 3 * p.stroke_mm:
            canvas.ribbon(_arc((x, y), inner, -math.pi * 0.95, -math.pi * 0.6), p.stroke_mm)


def _bombs(
    p: VolcanoParams, canvas: _Canvas, vent: tuple[float, float], rise: float, xc: float,
    profile: Callable[[np.ndarray], np.ndarray], count: int, rng: np.random.Generator,
) -> None:
    """Lava bombs in flight: a round bomb on a ballistic arc trailing dashes back towards the vent."""
    x0, y0, x1, y1 = canvas.bounds
    for _ in range(count):
        theta = rng.choice([-1, 1]) * rng.uniform(math.radians(22), math.radians(60))
        apex = rise * rng.uniform(0.3, 0.75)
        vy = math.sqrt(2 * apex)
        vx = vy * math.tan(theta)
        t = np.linspace(0, 2.6 * vy, 400)
        x, y = vent[0] + vx * t, vent[1] - vy * t + t * t / 2
        inside = (x > x0) & (x < x1) & (y > y0) & (y < profile(np.abs(x - xc)) - 1)
        inside[: 5] = True
        end = int(np.argmin(inside)) if not inside.all() else len(t)
        head = int(end * rng.uniform(0.45, 0.85))
        tail = max(0, head - int(end * rng.uniform(0.25, 0.4)))
        path = _resample(np.column_stack([x[tail:head], y[tail:head]]))
        if len(path) < 4:
            continue
        radius = p.stroke_mm * rng.uniform(*BOMB_RADIUS)
        canvas.ribbon(path, p.stroke_mm + 2 * p.line_mm, white=False)
        canvas.disk(tuple(path[-1]), radius + p.line_mm, white=False)
        trail = path[: max(2, len(path) - math.ceil((radius + p.line_mm) / STEP_MM))]
        for piece, _ in _dashes(trail, (3.0, 6.0), (2.0, 3.0), rng, p.stroke_mm):
            canvas.ribbon(piece, p.stroke_mm)
        canvas.disk(tuple(path[-1]), radius)


def _eruption(p: VolcanoParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    h = scale_mm(p)
    xc = (x0 + x1) / 2
    yg = y1 - ERUPTION_GROUND * (y1 - y0)
    c, b = ERUPTION_CRATER * h, ERUPTION_BASE * h
    profile = _cone_profile(yg, h, c, b)
    vent = (xc, yg - h)
    _sea(p, canvas, yg, rng)
    _cone_shading(p, canvas, xc, c, b, profile, rng)
    _flank_flows(p, canvas, xc, c, b, profile, int(rng.integers(FLOWS[0], FLOWS[1] + 1)), FLOW_WIDTH[0] * p.stroke_mm, rng)
    _cone_outline(p, canvas, xc, c, b, profile)
    _plume(p, canvas, vent, h, c, rng)
    canvas.polygon(np.column_stack([xc + c * np.cos(np.linspace(0, math.pi, 20)), vent[1] - 0.3 * c * np.sin(np.linspace(0, math.pi, 20))]))
    _bombs(p, canvas, vent, vent[1] - y0, xc, profile, BOMBS, rng)


# --- fountain -------------------------------------------------------------------------------------


def _fountain(p: VolcanoParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    h = scale_mm(p)
    xc = (x0 + x1) / 2
    yg = y1 - FOUNTAIN_GROUND * (y1 - y0)
    c, b = FOUNTAIN_CRATER * h, FOUNTAIN_BASE * h
    profile = _cone_profile(yg, h, c, b)
    vent = (xc, yg - h)
    rise = vent[1] - y0
    pitch = _pitch(p)

    # Distant ground line and the cone silhouette.
    for side in (-1, 1):
        x = xc + side * b
        while x0 - 10 < x < x1 + 10:
            length = rng.uniform(8, 25)
            canvas.ribbon(np.array([[x, yg], [x + side * length, yg]]), p.stroke_mm)
            x += side * (length + rng.uniform(3, 6))
    _cone_outline(p, canvas, xc, c, b, profile)
    _flank_flows(p, canvas, xc, c, b * 0.7, profile, 2, 1.6 * p.stroke_mm, rng)

    # The fan of trajectories, each one's black halo cutting those behind it.
    jets = max(12, round(JETS * (x1 - x0) * rise / (244.0 * 160.0)))
    paths = []
    for _ in range(jets):
        theta = float(np.clip(rng.normal(0, JET_SPREAD), -2.5 * JET_SPREAD, 2.5 * JET_SPREAD))
        apex = rise * rng.uniform(*JET_APEX) * math.cos(theta) ** 2
        vy = math.sqrt(2 * apex)
        vx = vy * math.tan(theta)
        t = np.linspace(0, 3.0 * vy, 600)
        x, y = vent[0] + vx * t, vent[1] - vy * t + t * t / 2
        inside = (x > x0 - 1) & (x < x1 + 1) & (y > y0 - 1) & (y < profile(np.abs(x - xc)) - 0.5)
        inside[:5] = True
        end = int(np.argmin(inside)) if not inside.all() else len(t)
        start = int(np.searchsorted(-y[: max(2, end // 2)], -(vent[1] - JET_START * rise)))
        if end - start < 4:
            continue
        path = _resample(np.column_stack([x[start:end], y[start:end]]))
        pieces = [piece for piece, _ in _dashes(path, JET_DASH[0], JET_DASH[1], rng, p.stroke_mm)]
        for piece in pieces:
            canvas.ribbon(piece, p.stroke_mm + 2 * p.line_mm, white=False)
        for piece in pieces:
            canvas.ribbon(piece, p.stroke_mm)
        paths.append(path)

    # Vent glow and sparks around the fan.
    arch = np.linspace(0, math.pi, 24)
    canvas.polygon(np.column_stack([xc + 1.3 * c * np.cos(arch), vent[1] - 0.6 * c * np.sin(arch)]))
    for path in paths:
        for _ in range(rng.poisson(SPARKS)):
            q = path[int(rng.uniform(0.2, 1.0) * (len(path) - 1))] + rng.normal(0, pitch * 1.5, 2)
            canvas.disk((float(q[0]), float(q[1])), p.stroke_mm * 0.6 + p.line_mm, white=False)
            canvas.disk((float(q[0]), float(q[1])), p.stroke_mm * 0.6)


# --- caldera --------------------------------------------------------------------------------------


def _radial(centre: tuple[float, float], phi: float, r0: float, r1: float) -> np.ndarray:
    r = np.linspace(r0, r1, max(2, math.ceil(abs(r1 - r0) / STEP_MM) + 1))
    return np.column_stack([centre[0] + r * math.cos(phi), centre[1] + r * math.sin(phi)])


def _gullies(
    p: VolcanoParams, canvas: _Canvas, centre: tuple[float, float], start: Callable[[np.ndarray], np.ndarray],
    r1: float, rng: np.random.Generator,
) -> None:
    """Dendritic gullies radiating from the radius ``start(angle)`` out to ``r1``.

    Each gully wanders sideways by a smooth noise; wherever two neighbours have drifted more than twice
    the spacing apart, a tributary branches off one of them and veers out to the middle of the gap.
    """
    spacing = GULLY_SPACING * _pitch(p)
    r0 = float(start(np.linspace(0, 2 * math.pi, 360)).min())
    n = max(6, int(2 * math.pi * r0 / spacing))
    # Each gully: base angle, wander, birth radius, angle offset at birth (fading out), points.
    gullies: list[tuple[float, Callable[[np.ndarray], np.ndarray], float, float, list[tuple[float, float]]]] = []
    for k in range(n):
        a = (k + rng.uniform(-0.25, 0.25)) * 2 * math.pi / n
        gullies.append((a, _noise(rng, GULLY_PERIOD_MM), float(start(np.array([a]))[0]), 0.0, []))
    alive = [True] * n
    r = r0
    while r < r1:
        angles = {}
        for i, (base, wander, birth, offset, pts) in enumerate(gullies):
            if not alive[i] or r < birth:
                continue
            a = base + GULLY_WANDER_MM * float(wander(np.array([r]))[0]) / r + offset * math.exp(-(r - birth) / GULLY_BRANCH_MM)
            angles[i] = a
            pts.append((centre[0] + r * math.cos(a), centre[1] + r * math.sin(a)))
        order = sorted(angles, key=lambda i: angles[i] % (2 * math.pi))
        for j, i in enumerate(order):
            k = order[(j + 1) % len(order)]
            span = (angles[k] - angles[i]) % (2 * math.pi)
            young = r - max(gullies[i][2], gullies[k][2]) < 3 * GULLY_BRANCH_MM
            if span * r > 2 * spacing and not young:
                parent = i if rng.random() < 0.5 else k
                mid = angles[i] + span / 2
                gullies.append((mid, _noise(rng, GULLY_PERIOD_MM), r + 1.0, (angles[parent] - mid + math.pi) % (2 * math.pi) - math.pi, []))
                alive.append(True)
            elif span * r < 0.7 * spacing and not young:
                alive[k if len(gullies[k][4]) < len(gullies[i][4]) else i] = False
        r += 1.0
    for _, _, _, _, pts in gullies:
        if len(pts) < 5:
            continue
        path = np.array(pts)
        facing = np.cos(np.arctan2(path[:, 1] - centre[1], path[:, 0] - centre[0]) - LIGHT)
        lit = facing > -0.25
        runs = np.flatnonzero(np.diff(np.concatenate([[False], lit, [False]]).astype(int)))
        for i, j in zip(runs[::2], runs[1::2], strict=True):
            if j - i > 2:
                canvas.ribbon(path[i:j], p.stroke_mm)
        runs = np.flatnonzero(np.diff(np.concatenate([[False], ~lit, [False]]).astype(int)))
        for i, j in zip(runs[::2], runs[1::2], strict=True):
            if j - i > 2:
                for piece, _ in _dashes(path[i:j], (4.0, 9.0), (2.5, 4.0), rng, p.stroke_mm):
                    canvas.ribbon(piece, p.stroke_mm)


def _caldera(p: VolcanoParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    s, line = p.stroke_mm, p.line_mm
    pitch = _pitch(p)
    rim = scale_mm(p) / 2
    centre = ((x0 + x1) / 2 + rng.uniform(-0.05, 0.05) * rim, (y0 + y1) / 2 + rng.uniform(-0.05, 0.05) * rim)
    far = math.hypot(x1 - x0, y1 - y0)
    wobble = _noise(rng, 2 * math.pi)

    def rim_r(phi: np.ndarray) -> np.ndarray:
        return rim * (1 + 0.05 * wobble(phi))

    # Outer flanks.
    _gullies(p, canvas, centre, lambda a: rim_r(a) + 1.15 * s + line + 0.3, far, rng)
    count = int(rng.integers(CALDERA_FLOWS[0], CALDERA_FLOWS[1] + 1))
    for phi in math.pi / 4 + math.pi / 2 * rng.permutation(4)[:count] + rng.uniform(-0.15, 0.15, count):
        r = np.linspace(rim * 1.04, rim * 2.4, 80)
        a = phi + 0.15 * _noise(rng, rim)(r) * (r - r[0]) / rim
        path = np.column_stack([centre[0] + r * np.cos(a), centre[1] + r * np.sin(a)])
        _tongue(p, canvas, path, np.linspace(CALDERA_FLOW_WIDTH[0], CALDERA_FLOW_WIDTH[1], len(r)) * rim, rng)

    # Rim crest and the cliff hachures inside it.
    phi = np.linspace(0, 2 * math.pi, 720)
    rr = rim_r(phi)
    crest = np.column_stack([centre[0] + rr * np.cos(phi), centre[1] + rr * np.sin(phi)])
    canvas.ribbon(crest, s * 1.6 + 2 * line, white=False)
    for piece, _ in _dashes(crest, (25.0, 45.0), (line + 1.0, line + 1.5), rng, s):
        canvas.ribbon(piece, s * 1.3)
    shore = SHORE * rim
    n = int(2 * math.pi * shore / (pitch * 1.15))
    for k in range(n):
        a = (k + rng.uniform(-0.15, 0.15)) * 2 * math.pi / n
        outer = float(rim_r(np.array([a]))[0]) - 0.65 * s - line - 0.4
        inner = shore + s + line + 0.3
        if k % 2:
            outer -= rng.uniform(0, 0.35) * (outer - inner)
        if math.cos(a + math.pi - LIGHT) < -0.2:  # inner wall turned away from the light
            inner += 0.45 * (outer - inner)
        canvas.ribbon(_radial(centre, a, inner, outer), s)

    # Lake shore, ripples and the island cone.
    canvas.ribbon(_arc(centre, shore, 0, 2 * math.pi), s)
    ia = rng.uniform(0, 2 * math.pi)
    island_r = ISLAND[0] * shore
    island = (centre[0] + ISLAND[1] * shore * math.cos(ia), centre[1] + ISLAND[1] * shore * math.sin(ia))
    lake = shore - s / 2 - line - 0.3
    y = centre[1] - lake + pitch * 0.8
    while y < centre[1] + lake:
        half = math.sqrt(max(lake * lake - (y - centre[1]) ** 2, 0.0))
        x = centre[0] - half + rng.uniform(0, 4)
        while x < centre[0] + half - s:
            length = min(rng.uniform(5, 14), centre[0] + half - x)
            canvas.ribbon(np.array([[x, y], [x + length, y]]), s)
            x += length + rng.uniform(3, 6)
        y += 1.6 * pitch
    canvas.disk(island, island_r + s + line, white=False)
    canvas.ribbon(_arc(island, island_r + s / 2, 0, 2 * math.pi), s)
    crater = 0.35 * island_r
    canvas.ribbon(_arc(island, crater, 0.4, 2 * math.pi), s)
    m = max(6, int(2 * math.pi * (crater + s + line) / (pitch * 1.1)))
    for k in range(m):
        a = k * 2 * math.pi / m
        canvas.ribbon(_radial(island, a, crater + s / 2 + line + 0.3, island_r - s / 2 - line - 0.3), s)


# --- lava -----------------------------------------------------------------------------------------


def _jagged(pts: np.ndarray, amp: float, rng: np.random.Generator) -> np.ndarray:
    """``pts`` resampled every 2 mm, each sample shifted across it by a random amount up to ``amp``."""
    pts = _resample(pts, 2.0)
    d = np.gradient(pts, axis=0)
    n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
    return pts + n * rng.uniform(-amp, amp, len(pts))[:, None]


def _toe(p: VolcanoParams, canvas: _Canvas, front: np.ndarray, alpha: float, w: float, rng: np.random.Generator) -> None:
    """One pahoehoe toe: black body, jagged glowing rim crack with breaks, ropes bowed towards its front."""
    s, line = p.stroke_mm, p.line_mm
    pitch = _pitch(p)
    a = w / 2
    e = TOE_FRONT * a
    length = TOE_LENGTH * w
    along, across = np.array([math.cos(alpha), math.sin(alpha)]), np.array([-math.sin(alpha), math.cos(alpha)])

    def world(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return front + np.outer(u, along) + np.outer(v, across)

    phi = np.linspace(-math.pi / 2, math.pi / 2, 60)
    side = np.linspace(-length, 0, 40)
    lu = np.concatenate([side, e * np.cos(phi), side[::-1]])
    lv = np.concatenate([np.full(40, -a), a * np.sin(phi), np.full(40, a)])
    outline = world(lu, lv)
    canvas.polygon(np.asarray(ShapelyPolygon(outline).buffer(line + s / 2).exterior.coords), white=False)

    # Rim crack along the outline, with breaks.
    rim = _resample(outline)
    sarc = _arclength(rim)
    keep = np.ones(len(rim), bool)
    for b in rng.uniform(0, sarc[-1], TOE_BREAKS):
        keep &= np.abs(sarc - b) > (line + 1.0) / 2
    runs = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]])))
    for i, j in zip(runs[::2], runs[1::2], strict=True):
        if j - i > 3:
            canvas.ribbon(_jagged(rim[i:j], CRACK_JAG * s, rng), CRACK_WIDTH * s)

    # Ropes: wrinkled parabolic arcs bowed towards the front, clipped to the toe's inside, every few a crust crack.
    inset = CRACK_WIDTH * s / 2 + CRACK_JAG * s + line + 0.4 + s / 2
    inside = ShapelyPolygon(np.column_stack([lu, lv])).buffer(-inset)
    half = a - inset
    if inside.is_empty or half < 2 * s:
        return
    depth = ROPE_BOW * half
    step = ROPE_PITCH * pitch
    amp, wavelength = ROPE_WIGGLE[0] * pitch, ROPE_WIGGLE[1] * pitch
    phase = rng.uniform(0, 2 * math.pi)
    v = np.linspace(-half, half, max(12, math.ceil(2 * half / STEP_MM)))
    u0 = e - inset - depth - 0.3 * step
    k = 1
    while u0 + depth > -length:
        u = u0 + depth * (1 - (v / half) ** 2) + amp * np.sin(2 * math.pi * v / wavelength + phase + 0.25 * k)
        clipped = LineString(np.column_stack([u, v])).intersection(inside)
        for part in getattr(clipped, "geoms", (clipped,)):
            if part.geom_type != "LineString" or part.length < 2 * s:
                continue
            local = np.asarray(part.coords)
            pts = world(local[:, 0], local[:, 1])
            if k % ROPE_CRACK_EVERY == 0:
                canvas.ribbon(_jagged(pts, CRACK_JAG * s, rng), CRACK_WIDTH * s)
            else:
                for piece, _ in _dashes(pts, ROPE_BEAD, (line + 0.3, line + 0.6), rng, s):
                    canvas.ribbon(piece, s)
        u0 -= step * rng.uniform(0.95, 1.05)
        k += 1


def _lava(p: VolcanoParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    w = scale_mm(p)
    fronts: list[tuple[float, float, float]] = []
    for _ in range(TOE_ATTEMPTS):
        fw = w * rng.uniform(*TOE_SIZE)
        fx, fy = rng.uniform(x0 - 0.3 * w, x1 + 0.3 * w), rng.uniform(y0, y1 + 0.6 * w)
        if all(math.hypot(fx - gx, fy - gy) > TOE_SPACING * (fw + gw) / 2 for gx, gy, gw in fronts):
            fronts.append((fx, fy, fw))
    for fx, fy, fw in sorted(fronts, key=lambda q: -q[1]):
        alpha = math.pi / 2 + rng.normal(0, TOE_TURN)
        _toe(p, canvas, np.array([fx, fy]), alpha, fw, rng)


# --- field ----------------------------------------------------------------------------------------


def _cinder_cone(
    p: VolcanoParams, canvas: _Canvas, centre: tuple[float, float], r: float, breach: float | None, rng: np.random.Generator
) -> None:
    """A cinder cone from above, lit from ``LIGHT``: radial hachures on the flank facing the light (longest where
    it faces the light squarely; finer ones start further out), a dashed foot on the shadowed side, a crater ring
    (opened towards ``breach``) and a lit crescent on the crater's far inner wall.

    The cone hides what lies beneath it, except in the breach, where its lava flow leaves the crater."""
    s, line = p.stroke_mm, p.line_mm
    crater = CONE_CRATER * r
    gap = BREACH / 2 if breach is not None else (line + 1.0) / (2 * crater)
    at = breach if breach is not None else rng.uniform(0, 2 * math.pi)
    opening = BREACH / 2 + 0.3 if breach is not None else 0.0

    def shut(a: np.ndarray) -> np.ndarray:
        """Whether the angles ``a`` lie outside the breach."""
        return np.abs((np.asarray(a) - at + math.pi) % (2 * math.pi) - math.pi) >= opening

    if breach is None:
        canvas.disk(centre, r + line, white=False)
    else:
        canvas.polygon(np.concatenate([_arc(centre, r + line, at + gap, at + 2 * math.pi - gap), [centre]]), white=False)
    canvas.ribbon(_arc(centre, crater, at + gap, at + 2 * math.pi - gap), s * 1.5)

    # The lit flank: wedges widening down the slope, split in two by a black line wherever they grow too wide.
    start = crater + 0.75 * s + line + 0.3
    gap_mm = line + PITCH_MARGIN_MM
    widest = WEDGE_MAX * s
    n = int(2 * math.pi * start / (s + gap_mm))
    level, inner_r = 0, start if n >= 3 else r
    while inner_r < r - 2 * s:
        count = n * 2**level
        outer_r = min(r, (widest + gap_mm) * count / (2 * math.pi))
        for j in range(count):
            a = (j + 0.5) * 2 * math.pi / count
            facing = math.cos(a - LIGHT)
            if facing < CONE_TERMINATOR or not shut(a):
                continue
            stop = min(outer_r, start + (r - start) * (0.35 + 0.65 * min(1.0, (facing - CONE_TERMINATOR) / 0.8)))
            if stop - inner_r >= s:
                ray = _radial(centre, a, inner_r, stop)
                rho = np.hypot(ray[:, 0] - centre[0], ray[:, 1] - centre[1])
                canvas.ribbon(ray, np.maximum(2 * math.pi * rho / count - gap_mm, s))
        level, inner_r = level + 1, outer_r

    # Dashed foot on the shadowed flank.
    a = np.linspace(0, 2 * math.pi, max(12, math.ceil(2 * math.pi * r / STEP_MM)))
    foot = (np.cos(a - LIGHT) < CONE_TERMINATOR - 0.1) & shut(a)
    ring = _arc(centre, r - s / 2, 0, 2 * math.pi)
    runs = np.flatnonzero(np.diff(np.concatenate([[False], foot, [False]]).astype(int)))
    for i, j in zip(runs[::2], runs[1::2], strict=True):
        if j - i > 3:
            for piece, _ in _dashes(ring[i:j], (4.0, 8.0), (line + 1.0, line + 2.0), rng, s):
                canvas.ribbon(piece, s)

    # The crater's inner wall facing the light: a crescent on its far side.
    inner = crater - 0.75 * s - line - 0.3
    shift = CRESCENT * inner
    if shift >= s + 0.5:
        light = (math.cos(LIGHT), math.sin(LIGHT))
        shade = ShapelyPolygon(_arc((centre[0] + shift * light[0], centre[1] + shift * light[1]), inner, 0, 2 * math.pi))
        canvas.shape(ShapelyPolygon(_arc(centre, inner, 0, 2 * math.pi)).difference(shade))


def _stream(
    cones: list[tuple[float, float, float]], alpha: float, pitch: float
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Stream function and velocity of a uniform lava stream heading ``alpha`` around the cones (one cylinder per
    cone, ``FIELD_WAKE`` times its radius plus a pitch, superposed): complex position in, real / complex out."""
    z0 = np.array([complex(x, y) for x, y, _ in cones])
    r2 = np.array([(FIELD_WAKE * r + pitch) ** 2 for _, _, r in cones])
    turn = complex(math.cos(alpha), math.sin(alpha))

    def psi(z: np.ndarray) -> np.ndarray:
        w = z * turn.conjugate()
        for c, rr in zip(z0.tolist(), r2.tolist(), strict=True):
            w = w + rr * turn / (z - c)
        return w.imag

    def velocity(z: np.ndarray) -> np.ndarray:
        dw = np.full(z.shape, turn.conjugate())
        for c, rr in zip(z0.tolist(), r2.tolist(), strict=True):
            dw = dw - rr * turn / (z - c) ** 2
        return dw.conjugate()

    return psi, velocity


def _field(p: VolcanoParams, canvas: _Canvas, rng: np.random.Generator) -> None:
    x0, y0, x1, y1 = canvas.bounds
    big = scale_mm(p) / 2
    s, pitch = p.stroke_mm, _pitch(p)
    cones: list[tuple[float, float, float]] = []
    for _ in range(CONE_ATTEMPTS):
        r = big * rng.uniform(*CONE_SIZE)
        x, y = rng.uniform(x0 - 0.3 * r, x1 + 0.3 * r), rng.uniform(y0 - 0.3 * r, y1 + 0.3 * r)
        if all(math.hypot(x - cx, y - cy) > CONE_SPACING * (r + cr) + pitch for cx, cy, cr in cones):
            cones.append((x, y, r))
    alpha = rng.uniform(0, 2 * math.pi)
    psi, velocity = _stream(cones, alpha, pitch)

    # The lava plain: dashed streamlines of the stream around the cones.
    gx = np.arange(x0 - 2, x1 + 2, FIELD_GRID_MM)
    gy = np.arange(y0 - 2, y1 + 2, FIELD_GRID_MM)
    zz = gx[None, :] + 1j * gy[:, None]
    near = np.zeros(zz.shape, bool)
    for x, y, r in cones:
        near |= np.abs(zz - complex(x, y)) < FIELD_WAKE * r + pitch
    field = np.ma.masked_array(psi(zz), near)
    spacing = FIELD_STREAM * pitch
    lines = contour_generator(gx, gy, field, line_type=LineType.Separate)
    for level in np.arange(field.min() + rng.uniform(0, spacing), field.max(), spacing):
        for line in lines.lines(level):
            if len(line) > 2:
                for piece, _ in _dashes(_resample(line), FIELD_STREAM_DASH[0], FIELD_STREAM_DASH[1], rng, s):
                    canvas.ribbon(piece, s)

    # Breached cones spill a lava tongue downstream: straight out of the breach, then turning into the stream.
    breaches: dict[int, float] = {}
    for i in rng.permutation(len(cones))[: max(1, round(BREACHED * len(cones)))].tolist():
        x, y, r = cones[i]
        at = alpha + rng.normal(0, 0.25)
        out = complex(math.cos(at), math.sin(at))
        path = [complex(x, y) + CONE_CRATER * r * out]
        clear = FIELD_WAKE * r + pitch - CONE_CRATER * r  # distance to the cone's cylinder in the stream
        for k in range(int(rng.uniform(*FIELD_FLOW) * r / STEP_MM)):
            blend = min(1.0, max(0.0, (k * STEP_MM - clear) / r))
            v = complex(velocity(np.array([path[-1]]))[0]) if blend else out
            heading = (1 - blend) * out + blend * v / max(abs(v), 1e-9)
            path.append(path[-1] + STEP_MM * heading / max(abs(heading), 1e-9))
        pts = np.array([[z.real, z.imag] for z in path])
        _tongue(p, canvas, pts, np.linspace(FIELD_FLOW_WIDTH[0], FIELD_FLOW_WIDTH[1], len(pts)) * r, rng)
        breaches[i] = at
    for i, (x, y, r) in enumerate(cones):
        _cinder_cone(p, canvas, (x, y), r, breaches.get(i), rng)


PAINTERS = {"eruption": _eruption, "fountain": _fountain, "caldera": _caldera, "lava": _lava, "field": _field}
"""Scene painter per scene."""


def _bridge_necks(white: np.ndarray, radius: float) -> np.ndarray:
    """``white`` with every black neck narrower than ``2 * radius`` (pixels) widened by a bridge.

    Opening the black only drops what a disk cannot reach: two round stroke ends facing each other
    leave a neck narrower than the disk that disks beside it still cover. The neck splits the black's
    core (the pixels farther than ``radius`` from the white), so the core's components are joined as
    ``join_black`` joins black components; its bridges, ``2 * radius`` wide, cut the white back across
    each neck.
    """
    rim = math.ceil(radius)  # bridges ending in the core at the raster edge stay inside the array
    joined = np.pad(ndimage.distance_transform_edt(~white) <= radius, rim)  # the white grown to the core's border
    join_black(joined, radius)
    return white & joined[rim:-rim, rim:-rim]


def _white_mask(white: np.ndarray, p: VolcanoParams) -> np.ndarray:
    """Cleaned ``white``: wide enough, its black wide enough, neck-free and in one piece with the frame."""
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.min_feature_mm)
    white = _bridge_necks(~opening(~opening(white, gap_px), feature_px), feature_px)
    join_black(white, feature_px)
    return opening(white, gap_px)  # only turns white into black, so the black stays in one piece


def generate(params: VolcanoParams) -> Pattern:
    """Build the volcano pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    canvas = _Canvas(p)
    PAINTERS[p.scene](p, canvas, rng)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = [region.intersection(inner) for region in regions(_white_mask(canvas.white(), p), canvas.x, canvas.y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes: list[Polygon] = separate_holes(cut, radius, p.min_feature_mm)
    meta: dict[str, object] = {
        "scene": p.scene,
        "scale_mm": round(scale_mm(p), 4),
        "stroke_mm": round(p.stroke_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "volcano", meta)
