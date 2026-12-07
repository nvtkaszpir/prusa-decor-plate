"""Giant's Causeway: the polygonal basalt columns of County Antrim, Northern Ireland, as white holes in black.

Lava that cools slowly in a thick, still flow shrinks and cracks into long prismatic columns; seen from
above, the cracks form an irregular, mostly hexagonal tiling (at the Causeway about half the columns
have six sides, a third five, a tenth seven, a few four or eight), and the columns are broken across
by curved "ball-and-socket" joints (https://en.wikipedia.org/wiki/Giant%27s_Causeway,
https://en.wikipedia.org/wiki/Columnar_jointing). ``view`` picks the scene:

- ``tops``: the column tops seen from above. Column centres are thrown as darts whose spacing follows a
  smooth random size field (so the cells range from about 0.7 to 1.4 times ``column_mm``) and are
  relaxed by ``RELAX`` Lloyd steps: the Voronoi cells come out mostly hexagonal with some five- and
  seven-sided ones, like the real side-count mix. Every cell is a white top inside a black joint;
  a share ``detail`` of the tops is crossed by a curved ball-and-socket crack or holds a concave
  dish (a ring joined to the joint by a short spoke).
- ``steps``: the columns standing at different heights like stepping stones, seen obliquely from the
  front (parallel projection: depth foreshortened by ``STEPS_FORESHORTEN``, heights shown upright).
  Columns are lower towards the viewer, with random steps between neighbours; each shows its white
  top and its front-facing side faces hatched with vertical white stripes, and nearer columns hide
  the ones behind.
- ``organ``: the cliff face of the Organ: a colonnade of tall, straight columns of varying width, each
  showing two or three facets (the visible faces of a 5- to 7-sided prism) and broken into stacked
  blocks by slightly curved cross-joints, under a wavy band and a chaotic entablature of thin columns
  that curve and fan out (straight thin columns bent by a few area-preserving swirls).
- ``shore``: the causeway running into the sea, in perspective (a pinhole camera with a level axis, so
  column edges stay vertical and far columns are smaller): the columns step down towards the
  bottom-right, where they sink below the sea; dashed, curved wave crests run parallel to the shore
  and wash over the lowest columns.

The column scenes (``steps``, ``shore``) project every column (a vertical prism over its Voronoi cell)
and paint the faces front to back: a face keeps only the part not hidden by the silhouettes of the
columns (and wave dashes) in front of it. Voronoi cells can be ordered this way exactly: two
neighbours share the bisector of their seeds, so the one whose seed is nearer to the eye is in front.

Why the contest rules hold:

* black width: every visible face (column top, side face, wave dash) is inset by ``joint_mm / 2``, and
  visible faces never overlap, so holes of different faces are >= ``joint_mm`` apart; stripes of one
  side face are ``line_mm`` apart, and cracks, dishes and the organ's joints are black strokes at least
  ``line_mm`` wide; both are >= min_feature;
* white width: every white region is clipped to the inner rectangle and opened with a disk of radius
  >= min_gap / 2 (``open_holes``, ``strokes_to_holes``), which drops slivers and rounds corners;
* connectivity: holes are disjoint, simply connected and inside the inner rectangle, so the black is
  one region with the frame; every crack and dish stroke runs into the black joint around its top.

Implemented from scratch for this project.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import box
from shapely.geometry import LineString, MultiPoint
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, open_holes, strokes_to_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

View = Literal["tops", "steps", "organ", "shore"]

HOLE_MARGIN_MM = 0.1
"""Extra width of the narrowest stripe beyond the minimum gap and the opening's fillet margin."""

NOISE_TERMS = 8
"""Plane waves summed into a smooth random field."""

SIZE_WAVELENGTH = 5.0
"""Wavelength of the column-size field, in mean column widths."""

SIZE_SPREAD = 0.6
"""Standard deviation of the log dart spacing; after relaxation the cells span about 0.7-1.4 times ``column_mm``."""

SIZE_CLIP = 1.5
"""The size field is clipped to this many standard deviations, so no patch of tiny or huge cells forms."""

SEED_PACK = 0.95
"""Least distance between two dart seeds, as a fraction of their mean local spacing."""

DART_TRIES = 30
"""Darts thrown per mean column area."""

RELAX = 5
"""Lloyd steps: enough to make most cells hexagonal, few enough to keep five- and seven-sided ones."""

DETAIL_AREA = 0.5
"""Only tops larger than this many squared ``column_mm`` get a crack or a dish."""

CRACK_OFFSET = 0.15
"""Largest offset of a top's crack from its centre, as a fraction of the top's equivalent radius."""

CRACK_SAG = (0.12, 0.25)
"""Sagitta range of a curved crack, as a fraction of its chord."""

CRACK_POINTS = 32
"""Points along a crack."""

CRACK_OVERSHOOT = 0.15
"""How far a crack runs on past the cell outline (fraction of its chord), so it always meets the joint."""

DISH_RADIUS = (0.55, 0.7)
"""Radius range of a dish ring, as a fraction of the distance from the top's centre to its outline."""

DISH_QUAD_SEGS = 16
"""Segments per quarter circle of a dish ring."""

STEPS_FORESHORTEN = 0.55
"""Screen height of one millimetre of depth in ``steps`` (oblique view from the front)."""

STEPS_RISE = 0.35
"""Average column height gained per millimetre of depth in ``steps``: nearer columns are lower."""

STEPS_JITTER = 0.55
"""Random extra height of a column in ``steps``, in column widths."""

NORMAL_EPS = 0.05
"""A side face is drawn when its outward normal turns at least this much (cosine) towards the eye."""

ORGAN_ENTABLATURE = 0.4
"""Share of the inner height taken by the entablature above the colonnade."""

ORGAN_BAND = 2.0
"""Width of the black band between colonnade and entablature, in joint widths."""

ORGAN_BAND_WAVE = 0.25
"""Amplitude of the band's waviness, in column widths."""

ORGAN_COLUMN = 0.8
"""Mean colonnade column width, as a fraction of ``column_mm``."""

ORGAN_SPREAD = (0.7, 1.3)
"""Width range of a colonnade column, as a fraction of the mean."""

ORGAN_LEAN = 0.025
"""Largest lean of a colonnade column (horizontal mm per vertical mm)."""

ORGAN_GAP = 1.75
"""Width of the black gap between two colonnade columns, in joint widths."""

ORGAN_SIDES = (5, 8)
"""Side-count range (end exclusive) of the prism behind a colonnade column's facets."""

ORGAN_BLOCK = (1.2, 3.5)
"""Block height range between two cross-joints of a colonnade column, in column widths."""

ORGAN_SAG = (0.08, 0.2)
"""Sagitta range of a curved cross-joint, in column widths."""

ORGAN_THIN = 0.26
"""Mean entablature column width, as a fraction of ``column_mm``."""

ORGAN_THIN_SPREAD = (0.75, 1.3)
"""Width range of an entablature column, as a fraction of the mean."""

ORGAN_THIN_BLOCK = (2.0, 5.0)
"""Block height range of an entablature column, in its widths."""

ORGAN_SWIRLS = 3.5
"""Mean spacing of the swirls that bend the entablature, in column widths."""

ORGAN_SWIRL_ANGLE = (0.3, 0.55)
"""Range of a swirl's rotation at its centre, in radians (sign random)."""

ORGAN_SWIRL_RADIUS = (0.8, 1.4)
"""Range of a swirl's radius, as a fraction of the entablature height."""

SAMPLE_MM = 1.0
"""Point spacing of the polylines bent by the swirls."""

SHORE_GROUND = 0.6
"""Ground column width in ``shore``, as a fraction of ``column_mm`` (near columns show about twice that)."""

SHORE_NEAR_SCALE = 2.0
"""Screen millimetres per ground millimetre at the bottom of the sheet in ``shore``."""

SHORE_DEPTH = 2.0
"""Far-to-near depth ratio across the sheet in ``shore``: far columns are half the size of near ones."""

SHORE_CAMERA = 0.6
"""Camera height in ``shore``, as a fraction of the near depth (how steeply the camera looks down)."""

SHORE_HEAD = (-0.15, -0.15)
"""Screen position of the headland, as fractions of the inner width and height (top-left, outside)."""

SHORE_LINE = 0.72
"""Distance of the shoreline from the headland, as a fraction of the distance to the far corner."""

SHORE_RISE = 4.0
"""Column height at the headland in ``shore``, in ground column widths."""

SHORE_JITTER = 0.5
"""Random height spread of a column in ``shore``, in ground column widths."""

WASH = 0.7
"""Height of the wave foam above the sea in ``shore``, in ground column widths: columns lower than this are awash."""

WAVE_PITCH = 0.55
"""Distance between two wave crests in ``shore``, in column widths."""

WAVE_WOBBLE = (0.03, 0.08)
"""Amplitude range of a crest's waviness, in column widths."""

WAVE_SWELL = 3.0
"""Wavelength of a crest's waviness, in column widths."""

WAVE_DASH = (1.5, 3.5)
"""Dash length range along a crest, in column widths."""

WAVE_GAP = (0.3, 0.6)
"""Gap length range between crest dashes, in column widths."""

WAVE_WIDEN = 0.8
"""Extra crest width at the bottom of the sheet (nearer), as a fraction of ``stripe_mm``."""


@dataclass(frozen=True)
class CausewayParams:
    view: View = "tops"  # tops (column tops from above) | steps (oblique stepping stones) | organ (cliff: colonnade under a chaotic entablature) | shore (perspective causeway running into the sea)
    column_mm: float = 24.0  # mean column width (organ colonnade 0.6 and entablature 0.26 of it; shore ground 0.6, shown up to 1.2 near)
    joint_mm: float = 2.0  # black joint between columns and between the faces of a column
    line_mm: float = 1.5  # black line of top cracks and dishes, organ facets and cross-joints, side-face hatching
    stripe_mm: float = 2.5  # white stripe width of the side-face hatching (steps, shore) and far wave crests (shore)
    detail: float = 0.3  # share of column tops with a curved crack or a concave dish (tops)
    seed: int = 0  # random seed of column layout, heights, cracks and waves
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    return math.ceil(value * 10 - 1e-9) / 10


def _min_column_mm(p: CausewayParams) -> float:
    """Smallest ``column_mm`` whose mean entablature column still holds a stripe between its joints."""
    return (p.joint_mm + p.stripe_mm) / ORGAN_THIN


def _validate(p: CausewayParams) -> None:
    for name, value in (("joint_mm", p.joint_mm), ("line_mm", p.line_mm)):
        if value < p.min_feature_mm:
            raise ValueError(
                f"{name} {value:g} is thinner than min_feature {p.min_feature_mm:g} mm; use {name} >= {p.min_feature_mm:g}"
            )
    stripe_min = 2 * fillet_radius(0.0, p.min_gap_mm) + HOLE_MARGIN_MM
    if p.stripe_mm < stripe_min:
        raise ValueError(
            f"stripe_mm {p.stripe_mm:g} is narrower than the min gap {p.min_gap_mm:g} mm plus fillet margin;"
            f" use stripe_mm >= {_round_up(stripe_min):g}"
        )
    if not 0 <= p.detail <= 1:
        raise ValueError(f"detail must be in [0, 1], got {p.detail:g}")
    least = _min_column_mm(p)
    if p.column_mm < least:
        raise ValueError(
            f"column_mm {p.column_mm:g} is too small for the {p.joint_mm:g} mm joints and {p.stripe_mm:g} mm stripes;"
            f" use column_mm >= {_round_up(least):g}"
        )


def _noise(rng: np.random.Generator, wavelength_mm: float) -> Callable[[np.ndarray], np.ndarray]:
    """A smooth random field of (N, 2) points with zero mean and unit variance: a sum of plane waves."""
    angle = rng.uniform(0, 2 * math.pi, NOISE_TERMS)
    length = wavelength_mm * rng.uniform(0.7, 1.4, NOISE_TERMS)
    phase = rng.uniform(0, 2 * math.pi, NOISE_TERMS)
    k = (2 * math.pi / length)[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    scale = math.sqrt(2 / NOISE_TERMS)
    return lambda xy: scale * np.cos(xy @ k.T + phase).sum(axis=-1)


def _voronoi(seeds: np.ndarray, region: ShapelyPolygon) -> np.ndarray:
    """Voronoi cells of ``seeds`` clipped to ``region``, in seed order."""
    diagram = shapely.voronoi_polygons(MultiPoint(seeds), extend_to=region, ordered=True)
    return shapely.intersection(np.array(diagram.geoms), region)


def column_cells(
    bounds: tuple[float, float, float, float], column_mm: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Seeds and Voronoi cells (within ``bounds``) of a columnar-jointing tiling of mean width ``column_mm``.

    Darts are thrown at a spacing that follows a smooth log-normal size field, then relaxed by ``RELAX``
    Lloyd steps (each seed moves to its cell's centroid); the returned cells are the Voronoi cells of the
    relaxed seeds, so every cell holds its seed and neighbours share their seeds' bisector.
    """
    x0, y0, x1, y1 = bounds
    size = _noise(rng, SIZE_WAVELENGTH * column_mm)
    n = int(DART_TRIES * (x1 - x0) * (y1 - y0) / column_mm**2)
    darts = rng.uniform((x0, y0), (x1, y1), (n, 2))
    spacing = column_mm * SEED_PACK * np.exp(SIZE_SPREAD * np.clip(size(darts), -SIZE_CLIP, SIZE_CLIP))
    seeds, radii, m = np.empty((n, 2)), np.empty(n), 0
    for dart, s in zip(darts, spacing, strict=True):
        if m and (np.hypot(*(seeds[:m] - dart).T) < (radii[:m] + s) / 2).any():
            continue
        seeds[m], radii[m] = dart, s
        m += 1
    seeds = seeds[:m]
    region = box(*bounds)
    for _ in range(RELAX):
        seeds = shapely.get_coordinates(shapely.centroid(_voronoi(seeds, region)))
    return seeds, _voronoi(seeds, region)


def _crack(cell: ShapelyPolygon, p: CausewayParams, rng: np.random.Generator) -> BaseGeometry:
    """A curved ball-and-socket crack across ``cell``, running out past its outline at both ends."""
    centre = np.array(cell.centroid.coords[0])
    reach = math.sqrt(cell.area / math.pi)
    theta = rng.uniform(0, math.pi)
    along, across = np.array([math.cos(theta), math.sin(theta)]), np.array([-math.sin(theta), math.cos(theta)])
    mid = centre + across * rng.uniform(-CRACK_OFFSET, CRACK_OFFSET) * reach
    chord = LineString([mid - 3 * reach * along, mid + 3 * reach * along]).intersection(cell)
    sag = rng.choice((-1, 1)) * rng.uniform(*CRACK_SAG)
    if chord.length == 0:
        return chord
    a, b = np.array(chord.coords[0]), np.array(chord.coords[-1])
    u = np.linspace(-CRACK_OVERSHOOT, 1 + CRACK_OVERSHOOT, CRACK_POINTS)[:, None]
    points = a + (b - a) * u + across * sag * chord.length * 4 * u * (1 - u)
    return LineString(points).buffer(p.line_mm / 2, cap_style="flat")


def _dish(cell: ShapelyPolygon, p: CausewayParams, rng: np.random.Generator) -> BaseGeometry:
    """A concave dish: a ring around the top's centre, joined to the joint by a spoke to the nearest edge."""
    centre = cell.centroid
    inradius = cell.exterior.distance(centre)
    rho = rng.uniform(*DISH_RADIUS) * inradius
    ring = centre.buffer(rho, quad_segs=DISH_QUAD_SEGS).exterior.buffer(p.line_mm / 2)
    edge = np.array(nearest_points(cell.exterior, centre)[0].coords[0])
    c = np.array(centre.coords[0])
    direction = (edge - c) / max(np.hypot(*(edge - c)), 1e-9)
    spoke = LineString([c + direction * rho, edge + direction * p.joint_mm]).buffer(p.line_mm / 2, cap_style="flat")
    return ring.union(spoke)


def _tops(p: CausewayParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """White column tops (with their cracks and dishes cut out), each already inset by half the joint."""
    c = p.column_mm
    x0, y0, x1, y1 = inner.bounds
    _, cells = column_cells((x0 - 2 * c, y0 - 2 * c, x1 + 2 * c, y1 + 2 * c), c, rng)
    tops: list[BaseGeometry] = []
    for cell in cells:
        if not cell.intersects(inner):
            continue
        top = cell.buffer(-p.joint_mm / 2, join_style="mitre")
        roll = rng.random()
        if cell.within(inner) and roll < p.detail and cell.area > DETAIL_AREA * c**2:
            top = top.difference(_crack(cell, p, rng) if roll < p.detail / 2 else _dish(cell, p, rng))
        tops.append(top.intersection(inner))
    return tops


Face = tuple[ShapelyPolygon, bool]
"""A projected face and whether it is a hatched (vertical side) face."""

Project = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""Maps ground points (N, 2) and heights (N,) to screen points (N, 2)."""


def _prism(ring: np.ndarray, h: float, bottom: float, project: Project, eye: np.ndarray | None) -> list[Face]:
    """Projected top face and the side faces turned towards the eye of a column over the CCW ground ``ring``.

    ``eye`` is the eye's ground point, or None for a parallel view from +y (the viewer's side).
    """
    faces: list[Face] = [(ShapelyPolygon(project(ring, np.full(len(ring), h))), False)]
    for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        normal = np.array([b[1] - a[1], a[0] - b[0]])
        towards = np.array([0.0, 1.0]) if eye is None else eye - (a + b) / 2
        if normal @ towards <= NORMAL_EPS * np.hypot(*normal) * np.hypot(*towards):
            continue
        face = ShapelyPolygon(project(np.array([a, b, b, a]), np.array([h, h, bottom, bottom])))
        if face.is_valid and face.area > 1e-6:
            faces.append((face, True))
    return faces


def _paint(objects: list[list[Face]], inner: ShapelyPolygon) -> list[Face]:
    """Visible parts of the faces of ``objects`` listed front to back: each is hidden by those before it."""
    visible: list[Face] = []
    silhouettes: list[BaseGeometry] = []
    boxes = np.empty((len(objects), 4))
    for faces in objects:
        silhouette = shapely.union_all([f for f, _ in faces])
        if not silhouette.intersects(inner):
            continue
        b = np.array(silhouette.bounds)
        done = boxes[: len(silhouettes)]
        near = np.flatnonzero((done[:, 0] < b[2]) & (done[:, 2] > b[0]) & (done[:, 1] < b[3]) & (done[:, 3] > b[1]))
        cover = shapely.union_all([silhouettes[i] for i in near]) if len(near) else None
        for face, hatched in faces:
            part = face.intersection(inner)
            if cover is not None:
                part = part.difference(cover)
            if not part.is_empty:
                visible.append((part, hatched))
        boxes[len(silhouettes)] = b
        silhouettes.append(silhouette)
    return visible


def _face_shapes(visible: list[Face], p: CausewayParams) -> list[BaseGeometry]:
    """White regions of the visible faces: each inset by half the joint, hatched faces cut into vertical stripes."""
    shapes: list[BaseGeometry] = []
    for part, hatched in visible:
        core = part.buffer(-p.joint_mm / 2, join_style="mitre")
        if core.is_empty:
            continue
        if not hatched:
            shapes.append(core)
            continue
        cx0, cy0, cx1, cy1 = core.bounds
        n = int((cx1 - cx0 + p.line_mm) // (p.stripe_mm + p.line_mm))
        if n < 1:
            continue
        stripe = (cx1 - cx0 - (n - 1) * p.line_mm) / n
        for k in range(n):
            a = cx0 + k * (stripe + p.line_mm)
            shapes.append(core.intersection(box(a, cy0, a + stripe, cy1)))
    return shapes


def _ring(cell: ShapelyPolygon) -> np.ndarray:
    return np.asarray(orient(cell, 1.0).exterior.coords)[:-1]


def _steps(p: CausewayParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Columns at random heights, lower towards the viewer, in an oblique parallel view from the front."""
    c = p.column_mm
    x0, y0, x1, y1 = inner.bounds
    k, rise, jitter = STEPS_FORESHORTEN, STEPS_RISE, STEPS_JITTER * c
    near = (y1 + c) / k  # ground depth whose (lowest) tops sit below the sheet
    far = (y0 - c - jitter + rise * near) / (k + rise) - c  # ground depth whose tops sit above the sheet
    seeds, cells = column_cells((x0 - c, far, x1 + c, near + c), c, rng)
    heights = rise * (near - seeds[:, 1]) + jitter * rng.random(len(seeds))

    def project(xy: np.ndarray, h: np.ndarray) -> np.ndarray:
        return np.column_stack([xy[:, 0], k * xy[:, 1] - h])

    objects = [
        _prism(_ring(cells[i]), heights[i], k * seeds[i, 1] - y1 - 2 * c, project, None)
        for i in np.argsort(-seeds[:, 1], kind="stable")
    ]
    return _face_shapes(_paint(objects, inner), p)


def _shore(p: CausewayParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """The causeway stepping down into the sea in perspective, with dashed wave crests washing over it."""
    c, g = p.column_mm, p.column_mm * SHORE_GROUND
    x0, y0, x1, y1 = inner.bounds
    width, height, xc = x1 - x0, y1 - y0, (x0 + x1) / 2
    focal = (height + 2 * c) / (SHORE_CAMERA * (1 - 1 / SHORE_DEPTH))
    z_near = focal / SHORE_NEAR_SCALE
    camera = SHORE_CAMERA * z_near
    horizon = y1 + c - camera * focal / z_near

    def project(xz: np.ndarray, h: np.ndarray) -> np.ndarray:
        s = focal / xz[:, 1]
        return np.column_stack([xc + (xz[:, 0] - xc) * s, horizon + (camera - h) * s])

    def ground(xy: np.ndarray, h: float) -> np.ndarray:
        z = (camera - h) * focal / (xy[:, 1] - horizon)
        return np.column_stack([xc + (xy[:, 0] - xc) * z / focal, z])

    z_far = SHORE_DEPTH * z_near * 1.3
    half = (width / 2 + c) * z_far / focal
    seeds, cells = column_cells((xc - half, 0.9 * z_near, xc + half, z_far), g, rng)
    head = np.array([x0 + SHORE_HEAD[0] * width, y0 + SHORE_HEAD[1] * height])
    reach = np.hypot(*(np.array([x1, y1]) - head))
    u = np.hypot(*(project(seeds, np.zeros(len(seeds))) - head).T) / reach
    heights = SHORE_RISE * g * (1 - u / SHORE_LINE) + SHORE_JITTER * g * rng.uniform(-1, 1, len(seeds))
    wash = WASH * g
    eye = np.array([xc, 0.0])
    objects: list[tuple[float, list[Face]]] = [
        (float(np.hypot(*(seeds[i] - eye))), _prism(_ring(cells[i]), heights[i], 0.0, project, eye))
        for i in range(len(seeds))
        if heights[i] > 0
    ]
    tree = cKDTree(seeds)
    radius = SHORE_LINE * reach - 0.5 * WAVE_PITCH * c
    while radius < reach + c:
        crest = _crest(head, radius, c, inner, rng)
        if crest is not None:
            under = ground(crest, wash)
            dry = heights[tree.query(under)[1]] > wash  # crest points over a column standing out of the foam
            for dash in _dashes(crest, dry, c, rng):
                mid = ground(dash[len(dash) // 2][None], wash)[0]
                w = p.stripe_mm * (1 + WAVE_WIDEN * (dash[:, 1].mean() - y0) / height) + p.joint_mm
                objects.append((float(np.hypot(*(mid - eye))), [(LineString(dash).buffer(w / 2), False)]))
        radius += WAVE_PITCH * c
    objects.sort(key=lambda o: o[0])
    return _face_shapes(_paint([faces for _, faces in objects], inner), p)


def _crest(
    head: np.ndarray, radius: float, c: float, inner: ShapelyPolygon, rng: np.random.Generator
) -> np.ndarray | None:
    """Screen points of a wavy crest arc around the headland, sampled every ``SAMPLE_MM``, within the sheet."""
    wobble, phase = rng.uniform(*WAVE_WOBBLE) * c, rng.uniform(0, 2 * math.pi)
    t = np.arange(0.0, math.pi / 2 * radius, SAMPLE_MM) / radius
    r = radius + wobble * np.sin(t * radius / (WAVE_SWELL * c) * 2 * math.pi + phase)
    points = head + r[:, None] * np.column_stack([np.cos(t), np.sin(t)])
    x0, y0, x1, y1 = inner.bounds
    keep = (points[:, 0] > x0 - c) & (points[:, 0] < x1 + c) & (points[:, 1] > y0 - c) & (points[:, 1] < y1 + c)
    return points[keep] if keep.sum() > 1 else None


def _dashes(points: np.ndarray, dry: np.ndarray, c: float, rng: np.random.Generator) -> list[np.ndarray]:
    """Dashes along the polyline ``points``, skipping the ``dry`` points (where a column rises above the foam)."""
    dashes: list[np.ndarray] = []
    i = int(rng.uniform(0, WAVE_GAP[1] * c / SAMPLE_MM))
    while i < len(points):
        n = max(2, int(rng.uniform(*WAVE_DASH) * c / SAMPLE_MM))
        run = np.arange(i, min(i + n, len(points)))
        wet = run[~dry[run]]
        if len(wet) > 1:
            breaks = np.flatnonzero(np.diff(wet) > 1)
            for part in np.split(wet, breaks + 1):
                if len(part) > 1:
                    dashes.append(points[part])
        i += n + max(1, int(rng.uniform(*WAVE_GAP) * c / SAMPLE_MM))
    return dashes


def _swirl(points: np.ndarray, centre: np.ndarray, radius: float, angle: float) -> np.ndarray:
    """Rotate ``points`` about ``centre`` by ``angle * exp(-(r / radius)^2)``: an area-preserving, fold-free bend."""
    d = points - centre
    a = angle * np.exp(-(d**2).sum(axis=1) / radius**2)
    cos, sin = np.cos(a), np.sin(a)
    return centre + np.column_stack([d[:, 0] * cos - d[:, 1] * sin, d[:, 0] * sin + d[:, 1] * cos])


def _sampled(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = max(2, int(math.ceil(np.hypot(*(b - a)) / SAMPLE_MM)) + 1)
    return a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]


def _organ(p: CausewayParams, inner: ShapelyPolygon, rng: np.random.Generator) -> BaseGeometry:
    """Black strokes of the Organ cliff: colonnade joints, facets and cross-joints, the band, the entablature."""
    c = p.column_mm
    x0, y0, x1, y1 = inner.bounds
    width, height = x1 - x0, y1 - y0
    xs = np.arange(x0 - c, x1 + c, SAMPLE_MM)
    band_noise = _noise(rng, 3 * c)(np.column_stack([xs, np.zeros_like(xs)]))
    band_y = y0 + ORGAN_ENTABLATURE * height + ORGAN_BAND_WAVE * c * band_noise
    band = LineString(np.column_stack([xs, band_y]))
    band_mm = ORGAN_BAND * p.joint_mm
    below = ShapelyPolygon([*zip(xs, band_y, strict=True), (xs[-1], y1 + c), (xs[0], y1 + c)])
    above = ShapelyPolygon([*zip(xs, band_y, strict=True), (xs[-1], y0 - c), (xs[0], y0 - c)])
    strokes: list[BaseGeometry] = [band.buffer(band_mm / 2, cap_style="flat")]

    # colonnade: straight, slightly leaning columns with facets and curved cross-joints
    lean_noise = _noise(rng, 6 * c)
    w_mean = ORGAN_COLUMN * c
    bounds = [x0 - rng.uniform(0, w_mean)]
    while bounds[-1] < x1 + w_mean:
        bounds.append(bounds[-1] + w_mean * rng.uniform(*ORGAN_SPREAD))
    left = np.array(bounds)
    lean = ORGAN_LEAN * np.clip(lean_noise(np.column_stack([left, np.zeros_like(left)])), -1, 1)
    top, bottom = y0 - c, y1 + c

    def at(i: int, y: float) -> float:
        return left[i] + lean[i] * (y - y1)

    gap = ORGAN_GAP * p.joint_mm
    column: list[BaseGeometry] = []
    for i in range(len(left)):
        column.append(LineString([(at(i, top), top), (at(i, bottom), bottom)]).buffer(gap / 2, cap_style="flat"))
    for i in range(len(left) - 1):
        w = left[i + 1] - left[i]
        sides = int(rng.integers(*ORGAN_SIDES))
        angles = rng.uniform(0, 2 * math.pi / sides) + 2 * math.pi * np.arange(sides) / sides
        xv = np.cos(angles)
        span = xv.max() - xv.min()
        least = (p.stripe_mm + p.line_mm + gap / 2) / w
        kept: list[float] = []
        for f in sorted((xv[np.sin(angles) > 0] - xv.min()) / span):
            if f > least and f < 1 - least and all(abs(f - q) > least for q in kept):
                kept.append(float(f))
        for f in kept:
            a = (at(i, top) * (1 - f) + at(i + 1, top) * f, top)
            b = (at(i, bottom) * (1 - f) + at(i + 1, bottom) * f, bottom)
            column.append(LineString([a, b]).buffer(p.line_mm / 2, cap_style="flat"))
        sign = rng.choice((-1, 1))
        y = bottom - rng.uniform(0, 1) * w * ORGAN_BLOCK[1]
        while y > top:
            xa, xb = at(i, y) - gap / 2, at(i + 1, y) + gap / 2
            xm = np.linspace(xa, xb, 16)
            sag = sign * rng.uniform(*ORGAN_SAG) * w
            ym = y + sag * (1 - ((2 * xm - xa - xb) / (xb - xa)) ** 2)
            column.append(LineString(np.column_stack([xm, ym])).buffer(p.line_mm / 2, cap_style="flat"))
            y -= w * rng.uniform(*ORGAN_BLOCK)
    strokes.append(shapely.union_all(column).intersection(below))

    # entablature: thin straight columns with cross-joints, bent by a few swirls
    w_thin = ORGAN_THIN * c
    band_top, band_bottom = y0, float(band_y.max())
    swirls = []
    n_swirls = max(1, round(width / (ORGAN_SWIRLS * c)))
    for k in range(n_swirls):
        centre = np.array([x0 + (k + rng.uniform(0.2, 0.8)) * width / n_swirls, rng.uniform(band_top, band_bottom)])
        radius = rng.uniform(*ORGAN_SWIRL_RADIUS) * (band_bottom - band_top)
        swirls.append((centre, radius, rng.choice((-1, 1)) * rng.uniform(*ORGAN_SWIRL_ANGLE)))

    def bend(points: np.ndarray) -> np.ndarray:
        for centre, radius, angle in swirls:
            points = _swirl(points, centre, radius, angle)
        return points

    reach = 2 * c
    lo, hi = band_top - reach, band_bottom + reach
    edges = [x0 - reach - rng.uniform(0, w_thin)]
    while edges[-1] < x1 + reach:
        edges.append(edges[-1] + w_thin * rng.uniform(*ORGAN_THIN_SPREAD))
    thin: list[BaseGeometry] = []
    for u in edges:
        line = bend(_sampled(np.array([u, lo]), np.array([u, hi])))
        thin.append(LineString(line).buffer(p.joint_mm / 2, cap_style="flat"))
    for ua, ub in zip(edges[:-1], edges[1:], strict=True):
        w = ub - ua
        v = hi - rng.uniform(0, 1) * w * ORGAN_THIN_BLOCK[1]
        while v > lo:
            line = bend(_sampled(np.array([ua, v]), np.array([ub, v])))
            thin.append(LineString(line).buffer(p.line_mm / 2, cap_style="flat"))
            v -= w * rng.uniform(*ORGAN_THIN_BLOCK)
    strokes.append(shapely.union_all(thin).intersection(above))
    return shapely.union_all(strokes)


def generate(params: CausewayParams) -> Pattern:
    """Build the Giant's Causeway pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    radius = fillet_radius(0.0, p.min_gap_mm)
    if p.view == "organ":
        strokes = _organ(p, inner, rng)
        holes: list[Polygon] = strokes_to_holes(strokes, inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    else:
        scene = {"tops": _tops, "steps": _steps, "shore": _shore}[p.view]
        holes = open_holes(scene(p, inner, rng), inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "view": p.view,
        "column_mm": round(p.column_mm, 4),
        "joint_mm": round(p.joint_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "stripe_mm": round(p.stripe_mm, 4),
        "detail": round(p.detail, 4),
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "causeway", meta)
