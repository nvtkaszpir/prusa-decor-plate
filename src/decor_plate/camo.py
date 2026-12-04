"""Two-tone camouflage: lozenge, dazzle, splinter, woodland, digital, tiger-stripe, urban, desert, boxes, fleck and brushstroke schemes.

Generic disruptive-pattern camouflage reduced to two tones (material and cut).  Sources:

* Wikimedia Commons, Category:Geometric patterns
  (https://commons.wikimedia.org/wiki/Category:Geometric_patterns) and its subcategory
  Category:World War I aircraft camouflage patterns
  (https://commons.wikimedia.org/wiki/Category:World_War_I_aircraft_camouflage_patterns);
* Wikipedia, "Lozenge camouflage" (https://en.wikipedia.org/wiki/Lozenge_camouflage): printed
  fabric of irregular four- to six-sided polygons in a repeating tile, used on WWI German aircraft;
* Wikipedia, "Dazzle camouflage" (https://en.wikipedia.org/wiki/Dazzle_camouflage): bold stripes
  of contrasting tone, changing direction abruptly across large angular areas of a ship's hull;
* Wikipedia, "Splinter pattern" (https://en.wikipedia.org/wiki/Splinter_pattern): sharp-edged
  angular shards over a ground, overprinted with short vertical "rain" streaks;
* Wikipedia, "Military camouflage" (https://en.wikipedia.org/wiki/Military_camouflage) and
  "Disruptive Pattern Material": organic woodland blobs, pixelated ("digital") patterns and the
  brush-stroke tiger stripe;
* Wikipedia, "List of camouflage patterns" (https://en.wikipedia.org/wiki/List_of_camouflage_patterns)
  and "Military camouflage": the generic pattern types behind the urban (angular grey blocks), desert
  (sparse soft blobs with small dark "chocolate-chip" spots), boxes (blocky rectangular patches),
  fleck (clustered small dots) and brushstroke (broad hand-painted strokes) schemes.

All shapes are generated from scratch with generic procedures (random Voronoi tiles, line
arrangements, smoothed noise, brush strokes); none reproduces a specific issued or patented pattern
(the digital scheme thresholds generic smoothed noise on a square pixel grid, unlike MARPAT/CADPAT; the
fleck scheme scatters random spot clusters and is not the Flecktarn design).

``scheme``:

* ``lozenge``: a periodic tile of jittered Voronoi cells (``5 x 5`` cells of pitch ``scale_mm``),
  sheared into slanted lozenge-like polygons and repeated over the sheet; a random set of mutually
  non-adjacent cells stays solid, the rest are cut, each inset by half ``line_mm`` so neighbouring
  cut polygons keep a seam;
* ``dazzle``: an arrangement of random lines splits the sheet into large angular regions separated
  by ``line_mm`` seams; each region carries parallel bands at its own angle and period, the band
  widths graded across the region, and a few regions stay solid (black or cut);
* ``splinter``: a denser arrangement of lines along three dominant directions shatters the sheet
  into shards; shards adding up to a fixed share of the area are cut (merged where they touch), and
  short vertical rain dashes are cut into the black ground;
* ``woodland``: smoothed, horizontally stretched two-octave noise, thresholded into organic blobs
  and cleaned on the ``fieldholes`` raster;
* ``digital``: the same kind of noise sampled on square pixels of ``scale_mm / 6``; pixel clusters
  are cut, diagonal-only pixel contacts are removed first;
* ``tiger``: rows of long horizontal brush strokes, tapered at both ends with ragged edges;
* ``urban``: random blocks snapped to a ``scale_mm / 20`` grid (plain rectangles, rectangles with
  45 degree chamfered corners, and 45 degree turned rectangles), overlapping into building-footprint
  shapes;
* ``desert``: mostly material: large, soft noise blobs over a fifth of the raster, plus small ragged
  round "chocolate-chip" spots scattered on a jittered grid in the black between them;
* ``boxes``: rectangles of several sizes (1 to 4 cells of ``scale_mm / 4``) packed onto a coarse grid,
  largest first, each inset by half ``line_mm``;
* ``fleck``: jittered clusters of 3-7 small ragged spots, overlapping spots merging into irregular
  flecks;
* ``brushstroke``: broad tapered ragged strokes laid at random around a dominant direction (some
  across it), merging where they cross.

Why the contest rules hold:

* gap width: every cut shape is opened with a disk of radius >= min_gap / 2 (``open_holes``);
* feature width: lozenge and dazzle cut shapes stay inside their convex cells inset by
  ``line_mm / 2`` and dazzle bands are >= ``line_mm`` apart; digital clusters are whole pixels
  (>= ``line_mm``) apart; splinter shards and tiger strokes are opened and then closed with a disk
  of ``line_mm / 2`` until a reopening changes nothing (white necks the closing creates are carved
  back instead), so all black between them is a union of such disks, and rain dashes keep
  ``line_mm`` from the shards and each other; urban, fleck and brushstroke shapes settle the same way;
  boxes are grid cells inset by ``line_mm / 2``; desert chips keep ``line_mm`` from the blobs and each
  other; the woodland raster opens the black with a disk of
  ``line_mm / 2``, and every hole is trimmed ``line_mm`` from the larger ones; the pieces one shape
  splits into when it is opened are trimmed ``line_mm`` apart;
* connectivity: holes are disjoint, simply connected (exteriors only) and inside the inner
  rectangle, so the material is one region together with the frame;
* coverage: the material share inside the frame is measured and a ``ValueError`` is raised outside
  ``COVERAGE_RANGE``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy import ndimage
from shapely import affinity
from shapely.geometry import LineString, MultiPoint
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import RASTER_MM, join_black, opening, radius_px, regions, separate_holes
from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    cells_to_holes,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    open_holes,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)
from decor_plate.validate import COVERAGE_RANGE

Scheme = Literal["lozenge", "dazzle", "splinter", "woodland", "digital", "tiger", "urban", "desert", "boxes", "fleck", "brushstroke"]

SLACK_MM = 0.5
"""Narrowest designed cut part beyond the opening diameter, so typical shapes survive the opening."""

LOZENGE_CELLS = 5
"""Voronoi seeds per side of the repeating lozenge tile (one seed per ``scale_mm`` square)."""

LOZENGE_JITTER = 1.0
"""Share of the seed pitch over which each lozenge seed is randomly placed."""

LOZENGE_SHEAR = 0.45
"""Horizontal shear of the lozenge tile (sign chosen per seed): slants the polygons."""

LOZENGE_SQUASH = 0.8
"""Vertical scale of the lozenge tile."""

LOZENGE_NARROWEST = 0.3
"""Width of a narrow lozenge cell per ``scale_mm``, before the seam inset."""

LOZENGE_BLACK = 0.3
"""Share of the tile's cells that stay solid (fewer if no further non-adjacent cell is left)."""

DAZZLE_REGION = 2.5
"""Line count of the dazzle arrangement: one line per this many ``scale_mm`` of sheet width + height."""

DAZZLE_PERIOD = (0.5, 1.1)
"""Range of a region's band period per ``scale_mm``."""

DAZZLE_DUTY = (0.35, 0.65)
"""Range of the cut share of a band period; it is graded linearly across each region."""

DAZZLE_SOLID = (0.06, 0.06)
"""Chances that a dazzle region is solid black, and solid cut."""

SPLINTER_REGION = 0.6
"""Line count of the splinter arrangement: one line per this many ``scale_mm`` of sheet width + height."""

SPLINTER_DIRECTIONS = (0.0, 55.0, 118.0)
"""Dominant splinter line directions (degrees, relative to a random base angle)."""

SPLINTER_JITTER_DEG = 9.0
"""Largest random change of a splinter line's direction."""

SPLINTER_CUT = 0.42
"""Share of the inner area covered by cut shards."""

RAIN_LENGTH = 0.3
"""Rain dash length per ``scale_mm``."""

RAIN_PITCH = (0.25, 0.5)
"""Horizontal and vertical pitch of the rain dashes per ``scale_mm`` (columns staggered by half)."""

NOISE_MM = 1.0
"""Sample spacing of the smoothed noise behind the woodland and digital schemes."""

WOODLAND_BLOB = 0.22
"""Gaussian sigma of the woodland base noise per ``scale_mm`` (vertical; horizontal is stretched)."""

WOODLAND_DETAIL = (0.08, 0.35)
"""Sigma per ``scale_mm`` and relative weight of the woodland detail noise that makes the lobes."""

WOODLAND_STRETCH = 1.6
"""Horizontal stretch of the woodland and digital noise."""

WOODLAND_CUT = 0.45
"""Share of the woodland raster that is cut before the cleanup."""

WOODLAND_NARROWEST = 0.25
"""Width of a narrow woodland lobe per ``scale_mm``."""

DIGITAL_PIXEL = 1 / 6
"""Digital pixel size per ``scale_mm``."""

DIGITAL_BLOB = 0.16
"""Gaussian sigma of the digital base noise per ``scale_mm``."""

DIGITAL_DETAIL = (0.9, 0.7)
"""Sigma per pixel and relative weight of the digital detail noise that frays the clusters."""

DIGITAL_CUT = 0.45
"""Share of the pixels that are cut."""

TIGER_ROW = 0.45
"""Tiger stroke row spacing per ``scale_mm``."""

TIGER_LENGTH = (1.5, 3.0)
"""Tiger stroke length range per ``scale_mm``."""

TIGER_SPACE = (0.1, 0.6)
"""Range of the space between consecutive strokes of a row per ``scale_mm``."""

TIGER_HALF = (0.1, 0.17)
"""Range of a stroke's largest half width per ``scale_mm``."""

TIGER_DRIFT = 0.12
"""Largest vertical offset of a stroke from its row per ``scale_mm``."""

TIGER_TILT_DEG = 7.0
"""Largest tilt of a stroke from horizontal."""

TIGER_BOW = 0.06
"""Largest bow (sideways bend at the middle) of a stroke per stroke length."""

TIGER_TAPER = 0.6
"""Exponent of the ``sin`` width profile along a stroke: < 1 gives full bodies with pointed tips."""

TIGER_RAGGED = 0.3
"""Relative raggedness of each stroke edge (sum of its harmonic amplitudes)."""

TIGER_HARMONICS = (3, 11)
"""Inclusive range of ragged-edge harmonics along a stroke."""

STROKE_POINTS = 64
"""Samples along each edge of a tiger stroke."""

URBAN_UNIT = 0.05
"""Grid step of urban block corners per ``scale_mm`` (blocks snap to it, like building footprints)."""

URBAN_SIDE = (0.15, 0.6)
"""Range of an urban block side per ``scale_mm``."""

URBAN_KINDS = (0.55, 0.25)
"""Chances that an urban block is a plain rectangle, and a chamfered (45 degree corners) one; else it is turned 45 degrees."""

URBAN_CUT = 0.45
"""Share of the inner area the urban blocks cover before cleanup."""

DESERT_BLOB = 0.4
"""Gaussian sigma of the desert blob noise per ``scale_mm``."""

DESERT_CUT = 0.2
"""Share of the desert raster cut as large blobs."""

DESERT_CHIP = (0.065, 0.1)
"""Range of a chocolate-chip spot radius per ``scale_mm``."""

DESERT_CHIP_PITCH = 0.35
"""Grid pitch of the chocolate-chip candidates per ``scale_mm`` (each jittered, kept if clear of the rest)."""

BOX_CELL = 0.25
"""Coarse box grid step per ``scale_mm``."""

BOX_SIZES = ((4, 4), (4, 2), (2, 4), (3, 3), (2, 2), (3, 1), (1, 3), (2, 1), (1, 2), (1, 1))
"""Box sizes in grid cells, tried largest first."""

BOX_CUT = 0.55
"""Share of the grid cells covered by boxes."""

FLECK_CLUSTER = 0.45
"""Fleck cluster pitch per ``scale_mm`` (one jittered cluster per such square, some left out)."""

FLECK_SPOTS = (3, 7)
"""Inclusive range of flecks per cluster."""

FLECK_RADIUS = (0.07, 0.13)
"""Range of a fleck radius per ``scale_mm``."""

FLECK_SPREAD = 0.14
"""Largest distance of a fleck from its cluster centre per ``scale_mm``."""

FLECK_SKIP = 0.15
"""Chance that a fleck cluster site stays empty."""

SPOT_RAGGED = 0.2
"""Relative raggedness of chip and fleck outlines."""

SPOT_POINTS = 24
"""Outline points of a chip or fleck."""

BRUSH_LENGTH = (1.5, 3.5)
"""Brushstroke length range per ``scale_mm``."""

BRUSH_HALF = (0.12, 0.22)
"""Range of a brushstroke's largest half width per ``scale_mm``."""

BRUSH_SPREAD_DEG = 35.0
"""Largest deviation of a brushstroke from the sheet's dominant direction (a second family runs across it)."""

BRUSH_CUT = 0.4
"""Summed brushstroke area per inner area (overlaps make the cut share smaller)."""

SETTLE_PASSES = 8
"""Open/close passes allowed for splinter shards and tiger strokes to settle."""

SETTLE_EPS_MM = 0.02
"""Thickness below which a part the opening removes counts as polygon-approximation noise."""

REOPEN_STEP_MM = 0.05
"""Extra opening radius per pass for holes whose erosion by half the min gap still splits."""

REOPEN_PASSES = 4
"""Re-openings allowed before a split hole is given up as an error."""


@dataclass(frozen=True)
class CamoParams:
    scheme: Scheme = "lozenge"  # lozenge polygons | dazzle bands | splinter shards | woodland blobs | digital pixels | tiger stripes | urban blocks | desert blobs+chips | boxes | fleck clusters | brushstrokes
    scale_mm: float = 30.0  # motif size: lozenge cell pitch, band period, shard and blob size; digital pixels are 1/6
    line_mm: float = 2.0  # narrowest black: seams between cut shapes
    seed: int = 0  # random layout seed
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _rain_width(p: CamoParams) -> float:
    return 2 * fillet_radius(0.0, p.min_gap_mm) + SLACK_MM


def _min_scale_mm(p: CamoParams) -> float:
    """Smallest ``scale_mm`` whose narrowest designed cut and black parts are wide enough."""
    white = 2 * fillet_radius(0.0, p.min_gap_mm) + SLACK_MM
    match p.scheme:
        case "lozenge":
            return (white + p.line_mm) / LOZENGE_NARROWEST
        case "dazzle":
            narrow = DAZZLE_PERIOD[0] * min(DAZZLE_DUTY[0], 1 - DAZZLE_DUTY[1])
            return max(white, p.line_mm) / narrow
        case "splinter":
            return max((_rain_width(p) + p.line_mm) / RAIN_PITCH[0], p.line_mm / (RAIN_PITCH[1] - RAIN_LENGTH))
        case "woodland":
            return max(white, p.line_mm) / WOODLAND_NARROWEST
        case "digital":
            return max(white, p.line_mm) / DIGITAL_PIXEL
        case "tiger":
            return white / (2 * TIGER_HALF[0] * (1 - TIGER_RAGGED))
        case "urban":
            return max(white, p.line_mm) / URBAN_SIDE[0]
        case "desert":
            return max(white / (2 * DESERT_CHIP[0] * (1 - SPOT_RAGGED)), max(white, p.line_mm) / WOODLAND_NARROWEST)
        case "boxes":
            return (white + p.line_mm) / BOX_CELL
        case "fleck":
            return white / (2 * FLECK_RADIUS[0] * (1 - SPOT_RAGGED))
        case "brushstroke":
            return white / (2 * BRUSH_HALF[0] * (1 - TIGER_RAGGED))


def _validate(p: CamoParams) -> None:
    if p.scale_mm <= 0:
        raise ValueError(f"scale_mm must be > 0, got {p.scale_mm}")
    if p.min_gap_mm <= 0 or p.min_feature_mm <= 0:
        raise ValueError("min_gap_mm and min_feature_mm must be > 0")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}")
    inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    required = _min_scale_mm(p)
    if p.scale_mm < required - 1e-9:  # float noise: the suggestion is rounded to 9 digits
        raise ValueError(
            f"scale_mm {p.scale_mm:g} is too small for the {p.scheme} scheme with line_mm {p.line_mm:g} and"
            f" min_gap {p.min_gap_mm:g} mm; use scale_mm >= {_round_up(required):g}"
        )


def _harmonics(rng: np.random.Generator, t: np.ndarray, orders: np.ndarray, total: float) -> np.ndarray:
    """Sum of ``sin(pi k t + phase)`` over ``orders`` with random amplitudes adding up to ``total``."""
    amplitudes = total * rng.dirichlet(np.ones(len(orders)))
    phases = rng.uniform(0, 2 * math.pi, len(orders))
    return (amplitudes[:, None] * np.sin(math.pi * orders[:, None] * t + phases[:, None])).sum(axis=0)


def _settled(white: shapely.Geometry, p: CamoParams) -> np.ndarray:
    """Parts of ``white`` with every cut part >= min_gap wide and every black gap or notch >= ``line_mm`` wide.

    Each pass opens the white with the hole fillet radius and closes it with a disk of ``line_mm / 2``
    (filling black gaps thinner than ``line_mm`` and rounding the black cusps the opening leaves). A
    closing that bridges two parts almost ``line_mm`` apart can leave a white neck thinner than
    min_gap; reopening it would bring back the thin black, so the white is carved back by ``line_mm / 2``
    around such necks instead, and the pass repeats.  Clip the result to the inner rectangle afterwards:
    black left between the white and the frame is part of the frame.

    Openings and erosions act part by part (an opening never grows a part, so parts stay apart);
    only the dilation of the closing needs the union of all parts.
    """
    f = fillet_radius(0.0, p.min_gap_mm)
    r = p.line_mm / 2 + FILLET_MARGIN_MM
    parts = shapely.get_parts(white)
    for _ in range(SETTLE_PASSES):
        opened = shapely.buffer(shapely.buffer(parts, -f), f, quad_segs=8)
        grown = shapely.union_all(shapely.buffer(opened[~shapely.is_empty(opened)], r, quad_segs=8))
        closed = shapely.get_parts(shapely.buffer(shapely.get_parts(grown), -r, quad_segs=8))
        reopened = shapely.buffer(shapely.buffer(closed, -f), f, quad_segs=8)
        necks = shapely.buffer(shapely.difference(closed, reopened), -SETTLE_EPS_MM)
        necks = necks[~shapely.is_empty(necks)]
        if not necks.size:
            return closed
        carve = shapely.union_all(shapely.buffer(necks, SETTLE_EPS_MM + r, quad_segs=8))
        parts = shapely.get_parts(shapely.difference(closed, carve))
    raise ValueError(f"cut shapes did not settle; try another seed or a scale_mm other than {p.scale_mm:g}")


def _holes(shapes: list[shapely.Geometry], p: CamoParams) -> list[Polygon]:
    return open_holes(shapes, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.line_mm)


def _unsplit(holes: list[Polygon], p: CamoParams) -> list[Polygon]:
    """Holes that each erode to one core at half the min gap.

    An opening rebuilds a hole from polygonal disks whose chords sag inside the true circle, so a
    lobe on a narrow spine of the opening's core can come back with a crumb of core cut off by a
    sliver (a white neck a few hundredths of a millimetre under the minimum). Such holes are opened
    again with a slightly larger disk, which removes the crumb; the pieces stay inside the hole, so
    they keep their distance to every other hole.
    """
    half = p.min_gap_mm / 2
    out: list[Polygon] = []
    pending = holes
    for step in range(1, REOPEN_PASSES + 1):
        geoms = np.array([ShapelyPolygon(h) for h in pending], dtype=object)
        split = shapely.get_num_geometries(shapely.buffer(geoms, -half, quad_segs=8)) > 1
        out.extend(h for h, bad in zip(pending, split.tolist(), strict=True) if not bad)
        if not split.any():
            return out
        radius = fillet_radius(0.0, p.min_gap_mm) + step * REOPEN_STEP_MM
        pending = open_holes(geoms[split].tolist(), inset_mm=0.0, radius_mm=radius, min_feature_mm=p.line_mm)
    raise ValueError(f"cut shapes kept white necks; try another seed or a scale_mm other than {p.scale_mm:g}")


def _by_share(rng: np.random.Generator, cells: list[ShapelyPolygon], share: float) -> list[ShapelyPolygon]:
    """Randomly ordered cells taken until they cover ``share`` of the cells' total area."""
    areas = np.array([c.area for c in cells])
    order = rng.permutation(len(cells))
    taken = np.cumsum(areas[order]) - areas[order] < share * areas.sum()
    return [cells[i] for i in order[taken]]


def _arrangement(rng: np.random.Generator, inner: ShapelyPolygon, angles: np.ndarray) -> list[ShapelyPolygon]:
    """Cells of the inner rectangle cut by lines at ``angles`` through random points."""
    x0, y0, x1, y1 = inner.bounds
    reach = 2 * math.hypot(x1 - x0, y1 - y0)
    lines = [inner.boundary]
    for angle in angles:
        px, py = rng.uniform(x0, x1), rng.uniform(y0, y1)
        dx, dy = math.cos(angle) * reach, math.sin(angle) * reach
        lines.append(LineString([(px - dx, py - dy), (px + dx, py + dy)]).intersection(inner))
    noded = shapely.union_all([line for line in lines if not line.is_empty])
    return list(shapely.get_parts(shapely.polygonize(shapely.get_parts(noded))))


def _lozenge(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    s, n = p.scale_mm, LOZENGE_CELLS
    tile = n * s
    gi, gj = np.meshgrid(np.arange(n), np.arange(n))
    seeds = (np.column_stack([gi.ravel(), gj.ravel()]) + 0.5 + rng.uniform(-0.5, 0.5, (n * n, 2)) * LOZENGE_JITTER) * s
    shifts = [(a * tile, b * tile) for a in (0, -1, 1) for b in (0, -1, 1)]  # the central copy first
    copies = np.concatenate([seeds + shift for shift in shifts])
    frame = shapely.box(-2 * tile, -2 * tile, 3 * tile, 3 * tile)
    every = shapely.get_parts(shapely.voronoi_polygons(MultiPoint(copies), extend_to=frame, ordered=True))
    cells = every[: n * n]
    # Black cells: a random set of mutually non-adjacent cells (across the tile's periodic edges too),
    # so the cut polygons form one mosaic dotted with solid ones instead of separate clusters.
    left, right = shapely.STRtree(every).query(cells, predicate="touches")
    neighbours: list[set[int]] = [set() for _ in range(n * n)]
    for a, b in zip(left.tolist(), (right % (n * n)).tolist(), strict=True):
        neighbours[a].add(b)
    black: set[int] = set()
    for k in rng.permutation(n * n).tolist():
        if len(black) < round(LOZENGE_BLACK * n * n) and not neighbours[k] & black:
            black.add(k)
    cut = [k for k in range(n * n) if k not in black]
    shear = LOZENGE_SHEAR * rng.choice((-1.0, 1.0))
    matrix = np.array([[1.0, shear], [0.0, LOZENGE_SQUASH]])
    x0, y0, x1, y1 = inner.bounds
    # Lattice ranges of tile copies covering the inner rectangle: invert the affine map at its corners.
    corners = np.linalg.solve(matrix, np.array([[x0, x1, x0, x1], [y0, y0, y1, y1]]) - np.array([[x0], [y0]])) / tile
    (amin, bmin), (amax, bmax) = np.floor(corners.min(axis=1)) - 1, np.ceil(corners.max(axis=1)) + 1
    params = (matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1], 0.0, 0.0)
    tile_cells = [affinity.affine_transform(cells[k], params) for k in cut]
    shapes = []
    for a in range(int(amin), int(amax) + 1):
        for b in range(int(bmin), int(bmax) + 1):
            dx, dy = matrix @ np.array([a * tile, b * tile]) + np.array([x0, y0])
            for cell in tile_cells:
                moved = affinity.translate(cell, dx, dy)
                if moved.intersects(inner):
                    shapes.append(moved.intersection(inner))
    return cells_to_holes(shapes, line_mm=p.line_mm, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.line_mm)


def _dazzle(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    x0, y0, x1, y1 = inner.bounds
    count = max(2, round((x1 - x0 + y1 - y0) / (DAZZLE_REGION * p.scale_mm)))
    shapes = []
    for region in _arrangement(rng, inner, rng.uniform(0, math.pi, count)):
        cell = region.buffer(-p.line_mm / 2, join_style="mitre")
        roll = rng.random()
        if cell.is_empty or roll < DAZZLE_SOLID[0]:
            continue
        if roll < DAZZLE_SOLID[0] + DAZZLE_SOLID[1]:
            shapes.append(cell)
            continue
        angle = rng.uniform(0, 180)
        period = rng.uniform(*DAZZLE_PERIOD) * p.scale_mm
        duty = rng.uniform(*DAZZLE_DUTY, 2)
        local = affinity.rotate(cell, -angle, origin=(0, 0))
        u0, v0, u1, v1 = local.bounds
        starts = np.arange(v0 - rng.uniform(0, period), v1, period)
        widths = period * np.interp(starts, (v0, v1), duty)
        bands = shapely.box(u0 - 1, starts, u1 + 1, starts + widths)
        pieces = shapely.intersection(bands, local)
        shapes.extend(affinity.rotate(piece, angle, origin=(0, 0)) for piece in pieces if not piece.is_empty)
    return _holes(shapes, p)


def _splinter(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    x0, y0, x1, y1 = inner.bounds
    count = max(3, round((x1 - x0 + y1 - y0) / (SPLINTER_REGION * p.scale_mm)))
    base = rng.uniform(0, 180)
    directions = base + rng.choice(SPLINTER_DIRECTIONS, count) + rng.uniform(-SPLINTER_JITTER_DEG, SPLINTER_JITTER_DEG, count)
    shards = _by_share(rng, _arrangement(rng, inner, np.radians(directions)), SPLINTER_CUT)
    white = shapely.intersection(_settled(shapely.union_all(shards), p), inner)
    holes = _holes(list(white), p)

    # Vertical rain dashes on a staggered grid, kept line_mm clear of the shards.
    dx, dy = (pitch * p.scale_mm for pitch in RAIN_PITCH)
    length, half = RAIN_LENGTH * p.scale_mm, _rain_width(p) / 2
    ox, oy = rng.uniform(0, dx), rng.uniform(0, dy)
    dashes = []
    for column, cx in enumerate(np.arange(x0 - dx + ox, x1 + dx, dx)):
        for top in np.arange(y0 - dy + oy + (column % 2) * dy / 2, y1 + dy, dy):
            dashes.append(shapely.box(cx - half, top, cx + half, top + length))
    # Clear of the final shard holes, not of ``white``: open_holes fills white's interior rings as cut.
    shard_holes = np.array([ShapelyPolygon(h) for h in holes], dtype=object)
    keep_out = shapely.union_all(shapely.buffer(shard_holes, p.line_mm + FILLET_MARGIN_MM))
    rain = shapely.difference(shapely.intersection(np.array(dashes, dtype=object), inner), keep_out)
    return holes + _holes([d for d in rain if not d.is_empty], p)


def _lerp_matrix(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Matrix of linear interpolation weights from samples at ``src`` (ascending) to points ``dst``."""
    i = np.clip(np.searchsorted(src, dst) - 1, 0, len(src) - 2)
    t = np.clip((dst - src[i]) / (src[i + 1] - src[i]), 0.0, 1.0)
    m = np.zeros((len(dst), len(src)))
    rows = np.arange(len(dst))
    m[rows, i] = 1 - t
    m[rows, i + 1] = t
    return m


def _noise(
    rng: np.random.Generator, inner: ShapelyPolygon, octaves: tuple[tuple[float, float], ...], x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Sum of horizontally stretched smoothed-noise octaves ``(sigma_mm, weight)``, sampled at columns ``x`` and rows ``y``."""
    x0, y0, x1, y1 = inner.bounds
    margin = 2 * NOISE_MM + max(abs(x[0] - x0), abs(x[-1] - x1), abs(y[0] - y0), abs(y[-1] - y1))
    gx = np.arange(x0 - margin, x1 + margin + NOISE_MM, NOISE_MM)
    gy = np.arange(y0 - margin, y1 + margin + NOISE_MM, NOISE_MM)
    total = np.zeros((len(gy), len(gx)))
    for sigma, weight in octaves:
        z = ndimage.gaussian_filter(rng.standard_normal(total.shape), (sigma / NOISE_MM, WOODLAND_STRETCH * sigma / NOISE_MM), mode="wrap")
        total += weight * z / z.std()
    return _lerp_matrix(gy, y) @ total @ _lerp_matrix(gx, x).T


def _blobs(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon, octaves: tuple[tuple[float, float], ...], cut: float) -> list[Polygon]:
    """Holes from thresholded smoothed noise (``cut`` share of the raster), cleaned on the ``fieldholes`` raster."""
    x0, y0, x1, y1 = inner.bounds
    nx, ny = round((x1 - x0) / RASTER_MM), round((y1 - y0) / RASTER_MM)
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.line_mm)
    pad = math.ceil(feature_px) + 2  # deep enough for the frame to survive the black opening
    x = x0 + (np.arange(nx + 2 * pad) - pad + 0.5) * RASTER_MM
    y = y0 + (np.arange(ny + 2 * pad) - pad + 0.5) * RASTER_MM
    field = _noise(rng, inner, octaves, x[pad:-pad], y[pad:-pad])
    white = np.pad(field > np.quantile(field, 1 - cut), pad, constant_values=False)
    del field
    white = ~opening(~opening(white, gap_px), feature_px)
    join_black(white, feature_px)
    white = opening(white, gap_px)  # only turns white into black, so the black stays in one piece
    clipped = [region.intersection(inner) for region in regions(white, x, y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    return separate_holes(_holes(clipped, p), radius, p.line_mm)


def _woodland(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    s = p.scale_mm
    return _blobs(p, rng, inner, ((WOODLAND_BLOB * s, 1.0), (WOODLAND_DETAIL[0] * s, WOODLAND_DETAIL[1])), WOODLAND_CUT)


def _unpinch(white: np.ndarray) -> np.ndarray:
    """``white`` with pixels turned black until no 2 x 2 block is a checkerboard (diagonal-only contact)."""
    white = white.copy()
    while True:
        a, b, c, d = white[:-1, :-1], white[:-1, 1:], white[1:, :-1], white[1:, 1:]
        diag, anti = a & d & ~b & ~c, b & c & ~a & ~d
        if not (diag.any() or anti.any()):
            return white
        a &= ~diag  # views into ``white``: the top pixel of each pinch turns black
        b &= ~anti


def _digital(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    x0, y0, x1, y1 = inner.bounds
    pixel = DIGITAL_PIXEL * p.scale_mm
    nx, ny = math.ceil((x1 - x0) / pixel / 2) * 2 + 1, math.ceil((y1 - y0) / pixel / 2) * 2 + 1
    left, top = (x0 + x1 - nx * pixel) / 2, (y0 + y1 - ny * pixel) / 2  # centred grid, edge pixels clipped
    cx, cy = left + (np.arange(nx) + 0.5) * pixel, top + (np.arange(ny) + 0.5) * pixel
    octaves = ((DIGITAL_BLOB * p.scale_mm, 1.0), (DIGITAL_DETAIL[0] * pixel, DIGITAL_DETAIL[1]))
    field = _noise(rng, inner, octaves, cx, cy)
    white = _unpinch(field > np.quantile(field, 1 - DIGITAL_CUT))
    labels, count = ndimage.label(white)
    rows, cols = np.nonzero(white)
    boxes = shapely.box(left + cols * pixel, top + rows * pixel, left + (cols + 1) * pixel, top + (rows + 1) * pixel)
    owner = labels[rows, cols]
    clusters = [shapely.coverage_union_all(boxes[owner == k]).intersection(inner) for k in range(1, count + 1)]
    return _holes(clusters, p)


def _stroke(rng: np.random.Generator, cx: float, cy: float, length: float, half: float) -> ShapelyPolygon:
    t = np.linspace(0.0, 1.0, STROKE_POINTS)
    u = (t - 0.5) * length
    middle = rng.uniform(-TIGER_BOW, TIGER_BOW) * length * np.sin(math.pi * t)
    profile = half * np.sin(math.pi * t) ** TIGER_TAPER
    orders = np.arange(TIGER_HARMONICS[0], TIGER_HARMONICS[1] + 1)
    upper = middle - profile * (1 + _harmonics(rng, t, orders, TIGER_RAGGED))
    lower = middle + profile * (1 + _harmonics(rng, t, orders, TIGER_RAGGED))
    outline = np.concatenate([np.column_stack([u, upper]), np.column_stack([u, lower])[-2:0:-1]])
    stroke = ShapelyPolygon(outline)
    tilt = rng.uniform(-TIGER_TILT_DEG, TIGER_TILT_DEG)
    return affinity.translate(affinity.rotate(stroke, tilt, origin=(0, 0)), cx, cy)


def _tiger(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    x0, y0, x1, y1 = inner.bounds
    s = p.scale_mm
    strokes = []
    for row in np.arange(y0 + rng.uniform(0, TIGER_ROW) * s - TIGER_ROW * s, y1 + TIGER_ROW * s, TIGER_ROW * s):
        x = x0 - rng.uniform(0.5, 1.0) * TIGER_LENGTH[1] * s
        while x < x1:
            length = rng.uniform(*TIGER_LENGTH) * s
            cy = row + rng.uniform(-TIGER_DRIFT, TIGER_DRIFT) * s
            strokes.append(_stroke(rng, x + length / 2, cy, length, rng.uniform(*TIGER_HALF) * s))
            x += length + rng.uniform(*TIGER_SPACE) * s
    return _holes(list(shapely.intersection(_settled(shapely.union_all(strokes), p), inner)), p)


def _snap(value: np.ndarray | float, step: float) -> np.ndarray:
    return np.round(np.asarray(value) / step) * step


def _urban(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    x0, y0, x1, y1 = inner.bounds
    s, unit = p.scale_mm, URBAN_UNIT * p.scale_mm
    target = URBAN_CUT * inner.area
    blocks: list[ShapelyPolygon] = []
    covered = 0.0
    while covered < target:
        w, h = _snap(rng.uniform(*URBAN_SIDE, 2) * s, unit)
        w, h = max(w, URBAN_SIDE[0] * s), max(h, URBAN_SIDE[0] * s)
        cx, cy = _snap(rng.uniform((x0 - w / 2, y0 - h / 2), (x1 + w / 2, y1 + h / 2)), unit)
        block = shapely.box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        roll = rng.random()
        if roll >= URBAN_KINDS[0] + URBAN_KINDS[1]:
            block = affinity.rotate(block, 45, origin=(cx, cy))
        elif roll >= URBAN_KINDS[0]:
            cut = rng.uniform(0.15, 0.35) * min(w, h)
            half = (w + h) / 2 - cut  # |dx| + |dy| <= half clips each corner at 45 degrees
            block = block.intersection(ShapelyPolygon([(cx + half, cy), (cx, cy + half), (cx - half, cy), (cx, cy - half)]))
        blocks.append(block)
        covered += block.intersection(inner).area
    return _holes(list(shapely.intersection(_settled(shapely.union_all(blocks), p), inner)), p)


def _spot(rng: np.random.Generator, cx: float, cy: float, radius: float) -> ShapelyPolygon:
    """An irregular, slightly elongated round spot."""
    t = np.linspace(0.0, 2.0, SPOT_POINTS, endpoint=False)
    r = radius * (1 + _harmonics(rng, t, np.arange(2, 6), SPOT_RAGGED))
    a = math.pi * t
    return ShapelyPolygon(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]))


def _desert(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    s = p.scale_mm
    holes = _blobs(p, rng, inner, ((DESERT_BLOB * s, 1.0), (WOODLAND_DETAIL[0] * s, WOODLAND_DETAIL[1])), DESERT_CUT)
    x0, y0, x1, y1 = inner.bounds
    pitch = DESERT_CHIP_PITCH * s
    gx, gy = np.meshgrid(np.arange(x0, x1, pitch), np.arange(y0, y1, pitch))
    centres = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(0, pitch, (gx.size, 2))
    keep_out = shapely.union_all(shapely.buffer(np.array([ShapelyPolygon(h) for h in holes], dtype=object), p.line_mm + FILLET_MARGIN_MM))
    chips: list[ShapelyPolygon] = []
    for cx, cy in centres[rng.permutation(len(centres))]:
        chip = _spot(rng, cx, cy, rng.uniform(*DESERT_CHIP) * s).intersection(inner)
        if chip.is_empty or chip.intersects(keep_out):
            continue
        chips.append(chip)
        keep_out = keep_out.union(chip.buffer(p.line_mm + FILLET_MARGIN_MM))
    return holes + _holes(chips, p)


def _boxes(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    x0, y0, x1, y1 = inner.bounds
    cell = BOX_CELL * p.scale_mm
    nx, ny = math.ceil((x1 - x0) / cell), math.ceil((y1 - y0) / cell)
    left, top = (x0 + x1 - nx * cell) / 2, (y0 + y1 - ny * cell) / 2
    taken = np.zeros((ny, nx), dtype=bool)
    boxes = []
    for w, h in BOX_SIZES:
        tries = round(BOX_CUT * nx * ny / (len(BOX_SIZES) * w * h)) * 3
        for _ in range(tries):
            if taken.mean() >= BOX_CUT:
                break
            i, j = int(rng.integers(0, max(1, nx - w + 1))), int(rng.integers(0, max(1, ny - h + 1)))
            if taken[j : j + h, i : i + w].any():
                continue
            taken[j : j + h, i : i + w] = True
            boxes.append(shapely.box(left + i * cell, top + j * cell, left + (i + w) * cell, top + (j + h) * cell).intersection(inner))
    return cells_to_holes([b for b in boxes if not b.is_empty], line_mm=p.line_mm, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.line_mm)


def _fleck(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    x0, y0, x1, y1 = inner.bounds
    s = p.scale_mm
    pitch = FLECK_CLUSTER * s
    spots = []
    for cy in np.arange(y0 - pitch / 2, y1 + pitch / 2, pitch):
        for cx in np.arange(x0 - pitch / 2, x1 + pitch / 2, pitch):
            if rng.random() < FLECK_SKIP:
                continue
            ox, oy = cx + rng.uniform(0, pitch), cy + rng.uniform(0, pitch)
            for _ in range(int(rng.integers(FLECK_SPOTS[0], FLECK_SPOTS[1] + 1))):
                d, a = rng.uniform(0, FLECK_SPREAD) * s, rng.uniform(0, 2 * math.pi)
                spots.append(_spot(rng, ox + d * math.cos(a), oy + d * math.sin(a), rng.uniform(*FLECK_RADIUS) * s))
    return _holes(list(shapely.intersection(_settled(shapely.union_all(spots), p), inner)), p)


def _brushstroke(p: CamoParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    x0, y0, x1, y1 = inner.bounds
    s = p.scale_mm
    base = rng.uniform(0, 180)
    strokes = []
    total = 0.0
    while total < BRUSH_CUT * inner.area:
        length = rng.uniform(*BRUSH_LENGTH) * s
        cx, cy = rng.uniform(x0 - length / 3, x1 + length / 3), rng.uniform(y0 - length / 3, y1 + length / 3)
        stroke = _stroke(rng, 0.0, 0.0, length, rng.uniform(*BRUSH_HALF) * s)
        angle = base + rng.choice((0.0, 90.0)) * (rng.random() < 0.3) + rng.uniform(-BRUSH_SPREAD_DEG, BRUSH_SPREAD_DEG)
        stroke = affinity.translate(affinity.rotate(stroke, angle, origin=(0, 0)), cx, cy)
        strokes.append(stroke)
        total += stroke.intersection(inner).area
    return _holes(list(shapely.intersection(_settled(shapely.union_all(strokes), p), inner)), p)


def generate(params: CamoParams) -> Pattern:
    """Build the camouflage pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    rng = np.random.default_rng(p.seed)
    match p.scheme:
        case "lozenge":
            holes = _lozenge(p, rng, inner)
        case "dazzle":
            holes = _dazzle(p, rng, inner)
        case "splinter":
            holes = _splinter(p, rng, inner)
        case "woodland":
            holes = _woodland(p, rng, inner)
        case "digital":
            holes = _digital(p, rng, inner)
        case "tiger":
            holes = _tiger(p, rng, inner)
        case "urban":
            holes = _urban(p, rng, inner)
        case "desert":
            holes = _desert(p, rng, inner)
        case "boxes":
            holes = _boxes(p, rng, inner)
        case "fleck":
            holes = _fleck(p, rng, inner)
        case "brushstroke":
            holes = _brushstroke(p, rng, inner)

    holes = _unsplit(holes, p)
    material = 1 - float(shapely.area(np.array([ShapelyPolygon(h) for h in holes], dtype=object)).sum()) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        hint = "raise scale_mm or line_mm" if material < low else "lower line_mm or scale_mm, or use a larger sheet"
        raise ValueError(
            f"the {p.scheme} scheme leaves {material:.1%} material inside the frame (allowed {low:.0%}-{high:.0%}); {hint}"
        )
    meta: dict[str, object] = {
        "scheme": p.scheme,
        "scale_mm": round(p.scale_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "holes": len(holes),
        "material": round(material, 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "camo", meta)
