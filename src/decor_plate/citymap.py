"""City maps: a black street network around white city blocks, as on an abstract street map.

Every plan draws street centre lines, buffers each one to its street width (ordinary streets
``street_mm``, avenues, boulevards, ring roads and canals wider) and turns the white regions the
network leaves into holes with ``geometry.strokes_to_holes``. The plans are generic street
morphologies, not any real city:

- ``grid``: a Manhattan-like gridiron after the Commissioners' Plan of 1811 - long blocks between
  wide avenues and narrow crosstown streets, every few streets a wider crosstown street, a few merged
  superblocks and diagonal boulevards cutting across the grid the way Broadway does
  (https://en.wikipedia.org/wiki/Commissioners%27_Plan_of_1811,
  http://thegreatestgrid.mcny.org/greatest-grid/broadway-and-its-bowties).
- ``radial``: radial-concentric districts tiled across the sheet, each around its own roundabout
  (an etoile such as the Place Charles de Gaulle, or Palmanova's and Karlsruhe's radiating streets
  with ring roads); radial avenues fan out from every hub, ring roads circle it, extra radials start
  further out so the blocks keep their size, and boulevards run along the district borders (the
  Voronoi edges between hubs) (https://en.wikipedia.org/wiki/Palmanova,
  https://www.karlsruhe-erleben.de/en/kunst-kultur/architektur,
  http://urban-networks.blogspot.com/2015/04/aproximacion-al-circulo-como-estructura_25.html).
- ``medieval``: an organically grown old town - recursive subdivision of the area by slightly
  bent, randomly tilted cuts (the block-subdivision approach of procedural city generators), main
  streets from the first cuts wider than the alleys from the last ones, and a few blocks left open
  as market squares (https://cgl.ethz.ch/Downloads/Publications/Papers/2001/p_Par01.pdf,
  https://www.mysimulator.uk/articles/procedural-city-generation).
- ``suburban``: "loops and lollipops" - curving collector roads enclose superblocks served by a
  loop street or by a "lollipop on a stick" spine, with cul-de-sacs ending in turning circles
  (https://web.mit.edu/ebj/www/doc/culdesacs.pdf,
  https://publications.gc.ca/collections/collection_2008/cmhc-schl/nh18-23/NH18-23-108-012E.pdf).
- ``canals``: an Amsterdam-like canal belt (grachtengordel) - concentric curved canals as wide
  black bands around a centre beyond the top edge, so the belt sweeps across the whole sheet,
  cross streets (dwarsstraten) between neighbouring canals and a few radial canals
  (https://whc.unesco.org/en/list/1349/, https://grachten.museum/en/the-most-important-canals).
- ``eixample``: a Cerda-like extension grid - square blocks with chamfered (octagonal) corners so
  every crossing opens into a small square, one wide avenue each way and two diagonal avenues of
  opposite slope crossing at a round plaza (https://en.wikipedia.org/wiki/Eixample,
  https://en.wikipedia.org/wiki/Pla_Cerd%C3%A0).
- ``diagonal``: an L'Enfant-like plan - a rectangular grid overlaid by diagonal avenues that run
  between circles (ring roads around a white centre) on a staggered lattice, every row of circles on
  a wide grid avenue (https://en.wikipedia.org/wiki/L%27Enfant_Plan).
- ``organic``: an irregular old town grown from random seed points - lanes along the bowed edges of
  their Voronoi diagram, packed densest around a central plaza, main streets along shortest paths
  from that plaza to the edge, a few more plazas (some with a white fountain) and dead-end alleys
  (https://en.wikipedia.org/wiki/Voronoi_diagram,
  https://en.wikipedia.org/wiki/Dijkstra%27s_algorithm).
- ``highway``: an arterial grid with local streets, crossed by dual-carriageway highways around a
  white median; highways cross at cloverleaf interchanges (a loop ramp in each quadrant wrapped by
  an outer ramp) and arterials meet them at diamond interchanges
  (https://en.wikipedia.org/wiki/Cloverleaf_interchange,
  https://en.wikipedia.org/wiki/Diamond_interchange).
- ``blocks_parks``: a grid of perimeter blocks, many around a black inner courtyard reached through
  a passage, and parks of several blocks left as large white areas crossed by one winding path
  (https://en.wikipedia.org/wiki/Perimeter_block, https://en.wikipedia.org/wiki/Urban_park).

Why the contest rules hold:

* feature width: every street is a centre line buffered by at least ``street_mm / 2`` (>= min
  feature), every turning circle and market square is wider still;
* gap width and connectivity: blocks are the white regions between streets opened with a disk of
  radius >= min_gap / 2 (``geometry.strokes_to_holes``), disjoint, simply connected and >= min
  feature apart inside the solid inner rectangle, so the black streets and the frame form one
  region even where a cul-de-sac or a clipped street ends; blocks too small to keep a hole stay
  black like a small square; the white centres of circles and fountains are cut out of a black
  ring at least a min feature wide, and a black courtyard stays joined to its street by a passage;
* coverage: ``generate`` measures the street share and raises with a suggestion when it falls
  outside ``validate.COVERAGE_RANGE``.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, polygonize, polylabel, split, unary_union

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, separated, strokes_to_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

Plan = Literal["grid", "radial", "medieval", "suburban", "canals", "eixample", "diagonal", "organic", "highway", "blocks_parks"]

Stroke = tuple[BaseGeometry, float]
"""A street centre line (or area) and its full width in mm."""

HOLE_MARGIN_MM = 0.1
"""Extra block width beyond the streets and the fillet so the smallest designed block keeps a hole."""

SEPARATION_TOLERANCE_MM = 0.01
"""Slack of the final block separation check: blocks either side of a min-feature street are exactly that far apart."""

MIN_BLOCK_STREETS = 4.0
"""``block_mm`` must be at least this many ``street_mm``."""

WIDEST_STREET = 1.5
"""Widest street next to a smallest designed block (crosstown street, ring road), in ``street_mm``."""

BLOCKS_ACROSS_MIN = 2.0
"""The inner area must be at least this many blocks across in both directions."""

FAR_MM = 2000.0
"""Length that carries a straight cut or a ray past every edge of the sheet."""

RING_CHORD_MM = 1.0
"""Longest chord of the polygon approximating a ring road or ring canal, so long arcs stay smooth."""

GRID_ASPECT = 2.5
"""Grid block length between avenues / block depth between crosstown streets."""

GRID_JITTER = 0.12
"""Maximum jitter of the avenue spacing, as a fraction of the spacing."""

AVENUE_WIDTHS = (1.5, 2.0, 2.5)
"""Avenue widths in ``street_mm``; each avenue picks one."""

MAJOR_STREET_EVERY = 5
"""Every this many crosstown streets one is a wide major street."""

MAJOR_STREET = 1.5
"""Major crosstown street width in ``street_mm``."""

MERGED_BLOCK_PROBABILITY = 0.06
"""Chance that a crosstown street segment between two avenues is missing, merging two blocks."""

BOULEVARD = 1.5
"""Diagonal boulevard, radial avenue and district border width in ``street_mm``."""

BOULEVARD_SLOPE = (0.45, 0.9)
"""Range of the diagonal boulevards' horizontal run per unit of vertical run."""

BOULEVARD_BENDS = 4
"""Segments of a diagonal boulevard; its slope drifts slightly at every bend."""

HUB_BLOCKS = 5.5
"""Spacing of the radial hubs (hexagonal lattice) in blocks."""

HUB_JITTER = 0.15
"""Maximum jitter of the radial hubs, as a fraction of their spacing."""

ROUNDABOUT = 0.3
"""Radius of the black roundabout on every hub, in blocks."""

FIRST_RING = 0.85
"""Radius of the innermost ring road, in blocks; further rings follow one block apart."""

SPOKE_CHOICES = (6, 8)
"""Number of radial avenues leaving a hub."""

SPOKE_ARC = 1.5
"""Target block width along a ring in blocks; radials double in a ring band once blocks get wider."""

MEDIEVAL_SPLIT_AREA = (0.7, 1.5)
"""A medieval block is split further while its area exceeds ``block_mm**2`` times a draw from this range."""

MEDIEVAL_MIN_PIECE = 0.25
"""A cut is rejected if it leaves a piece smaller than this many ``block_mm**2``."""

MEDIEVAL_SHIFT = 0.15
"""Maximum shift of a cut from the block's centre along its long axis, as a fraction of its length."""

MEDIEVAL_TILT = 0.35
"""Maximum tilt of a cut from perpendicular to the block's long axis, in radians."""

MEDIEVAL_BEND = 0.25
"""Maximum bend of a cut at its middle, in radians."""

MEDIEVAL_WIDTHS = ((2, 2.0), (4, 1.5))
"""``(depth, width)``: cuts above this recursion depth are main streets this many ``street_mm`` wide."""

MARKET_SQUARE_PROBABILITY = 0.03
"""Chance that a finished, compact medieval block is left open as a black market square."""

MARKET_SQUARE_COMPACTNESS = 0.65
"""Least isoperimetric quotient ``4 pi area / perimeter**2`` of a block that may become a market square."""

SUPERBLOCK_BLOCKS = 3.6
"""Spacing of the suburban collector roads in blocks."""

COLLECTOR_AMPLITUDE = 0.18
"""Amplitude of the collector road meanders as a fraction of their spacing."""

COLLECTOR_WAVELENGTH = (1.6, 2.6)
"""Range of the collector road meander wavelength, in collector spacings."""

COLLECTOR = 1.5
"""Collector road width in ``street_mm``."""

LOT_DEPTH = 0.6
"""Depth of the house lots between a collector and a loop street, in blocks."""

LOOP_ROUNDING = 0.5
"""Corner rounding radius of a loop street, in blocks."""

CUL_SPACING = 1.8
"""Spacing of the cul-de-sacs along a loop street, in blocks."""

CUL_REACH = (0.45, 0.65)
"""Range of a cul-de-sac's reach from a loop street toward the block centre, as a fraction of the distance."""

CUL_CURVE = 0.25
"""Maximum sideways bend of a cul-de-sac, as a fraction of its length."""

TURNING_CIRCLE = 1.3
"""Radius of a cul-de-sac's turning circle in ``street_mm``."""

LOLLIPOP_PROBABILITY = 0.4
"""Chance that a superblock is served by a spine with side cul-de-sacs instead of a loop street."""

SPINE_POSITIONS = (0.3, 0.55, 0.8, 1.05)
"""Positions of the side cul-de-sacs along a spine, as a fraction of its way to the block centre."""

SIDE_CUL = 0.5
"""Length of a side cul-de-sac as a fraction of the spine's distance to the block centre."""

SPINE_REACH = 1.3
"""Length of a lollipop spine as a multiple of its start's distance to the block centre."""

CURVE_POINTS = 24
"""Points of the polyline approximating a curved cul-de-sac or spine."""

CANAL_CENTRE = 0.3
"""Distance of the canal belt's centre above the inner area, as a fraction of the inner height."""

CANAL = 3.0
"""Canal width in ``street_mm``."""

CANAL_BLOCKS = 1.6
"""Block depth between neighbouring canals, in blocks."""

CROSS_STREET_BLOCKS = 1.2
"""Spacing of the cross streets between canals, in blocks."""

MISSING_CROSS_PROBABILITY = 0.12
"""Chance that a cross street is missing, merging two canal blocks."""

RADIAL_CANALS = (2, 3)
"""Range of the number of radial canals."""

RADIAL_CANAL = 0.8
"""Radial canal width as a fraction of the ring canal width."""

CANAL_BEND = (0.2, 0.32)
"""Range of the angle, in radians around the centre, between neighbouring bends of the polygonal canals."""

CROSS_STREET_JITTER = 0.15
"""Maximum shift of a cross street along its canal, as a fraction of the cross street spacing."""

EIXAMPLE_CHAMFER = 0.15
"""Leg of the chamfer cut off every eixample block corner, in blocks."""

EIXAMPLE_AVENUE = 2.0
"""Width of the eixample's wide grid avenues and diagonal avenues in ``street_mm``."""

EIXAMPLE_SLOPES = ((0.3, 0.55), (1.6, 2.6))
"""Ranges of ``|dy / dx|`` of the two diagonal avenues: one shallow, one steep, of opposite signs."""

EIXAMPLE_PLAZA = 0.6
"""Radius of the round plaza where the two diagonal avenues cross, in blocks."""

LENFANT_CELL = 1.3
"""Width of an L'Enfant grid block in blocks; its depth is one block."""

LENFANT_HUB_STEP = (6, 3)
"""Spacing of the circles in grid columns and rows; every other row of circles is shifted by half."""

LENFANT_HUB_JITTER = 1
"""Maximum shift of a circle along its row, in grid columns."""

LENFANT_MISSING = 0.12
"""Chance that a diagonal avenue between two neighbouring circles is missing."""

LENFANT_AVENUE = 2.0
"""Diagonal avenue width in ``street_mm``."""

LENFANT_CIRCLE = 0.45
"""Centre-line radius of the ring road around a circle, in blocks."""

CIRCLE_RING = 1.5
"""Ring road width around a circle or a fountain plaza in ``street_mm``."""

ORGANIC_SPACING = (0.75, 1.2)
"""Least distance between seed points at the old-town centre and at the farthest corner, in blocks."""

ORGANIC_SEED_TRIES = 30
"""Candidate seed points drawn per block of area."""

ORGANIC_BEND = 0.12
"""Maximum sideways bow of a lane, as a fraction of its length."""

ORGANIC_MAIN_STREETS = (4, 6)
"""Range of the number of main streets running from the central plaza to the edge."""

ORGANIC_MAIN = 1.5
"""Main street width in ``street_mm``."""

ORGANIC_PLAZA_PROBABILITY = 0.05
"""Chance that a compact, at most block-sized cell is left open as a black plaza."""

ORGANIC_PLAZA_COMPACTNESS = 0.6
"""Least isoperimetric quotient of a cell that may become a plaza."""

ORGANIC_FOUNTAIN = 0.15
"""Radius of the white fountain or monument in a plaza, in blocks."""

ORGANIC_ALLEY_AREA = 1.0
"""Cells larger than this many ``block_mm**2`` may get a dead-end alley."""

ORGANIC_ALLEY_PROBABILITY = 0.4
"""Chance that a large cell gets a dead-end alley."""

ORGANIC_ALLEY_REACH = (0.45, 0.7)
"""Range of an alley's reach toward the cell centre, as a fraction of the distance."""

ARTERIAL_BLOCKS = 2.0
"""Spacing of the arterial roads in blocks; a local street runs midway between two."""

ARTERIAL = 1.5
"""Arterial road width in ``street_mm``."""

HIGHWAY_EVERY = 4
"""Every this many arterial lines one is a highway."""

HIGHWAY_LANE = 1.5
"""Width of each carriageway of a highway in ``street_mm``."""

HIGHWAY_MEDIAN = 1.0
"""Width of the white median strip between the carriageways in ``street_mm``."""

CLOVERLEAF = 0.8
"""Centre-line radius of a cloverleaf loop ramp, in blocks."""

RAMP_GAP = (0.5, 2.5)
"""Gap between a loop ramp and the outer ramp around it: the larger of ``[0]`` blocks and ``[1]`` streets."""

DIAMOND_PROBABILITY = 0.6
"""Chance that an arterial crossing a highway gets a diamond interchange."""

DIAMOND_RAMP = 0.6
"""Distance along the highway and along the arterial spanned by a diamond ramp, in blocks."""

PARK_CELL = 1.3
"""Width of a block in the parks plan in blocks; its depth is one block."""

PARK_PROBABILITY = 0.07
"""Chance that a park starts at a free grid cell."""

PARK_SIZES = (2, 3)
"""Choices of a park's width and depth in grid cells."""

PARK_PATH_AMPLITUDE = 0.2
"""Sideways amplitude of the winding path through a park, as a fraction of the park's depth."""

PARK_AVENUE_EVERY = 4
"""Every this many grid lines one is a wide avenue."""

COURTYARD_PROBABILITY = 0.6
"""Chance that a block has an inner courtyard."""

COURTYARD_DEPTH = 0.28
"""Depth of the buildings between a street and the courtyard, in blocks."""


@dataclass(frozen=True)
class CitymapParams:
    plan: Plan = "grid"  # grid (gridiron + diagonals) | radial (tiled etoiles) | medieval | suburban (loops, cul-de-sacs) | canals (canal belt) | eixample (chamfered blocks) | diagonal (avenues between circles) | organic (Voronoi lanes, plazas) | highway (cloverleafs) | blocks_parks (parks, courtyards)
    block_mm: float = 18.0  # nominal city block size: grid block depth, ring spacing, medieval block side, ...
    street_mm: float = 2.0  # width of an ordinary black street; avenues, boulevards and canals are wider
    seed: int = 0  # random seed of the street layout
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _radius(p: CitymapParams) -> float:
    return fillet_radius(0.0, p.min_gap_mm)


def _validate(p: CitymapParams) -> None:
    if p.street_mm < p.min_feature_mm:
        raise ValueError(
            f"street_mm {p.street_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use street_mm >= {p.min_feature_mm:g}"
        )
    smallest = max(MIN_BLOCK_STREETS * p.street_mm, WIDEST_STREET * p.street_mm + 2 * _radius(p) + HOLE_MARGIN_MM)
    if p.block_mm < smallest:
        raise ValueError(
            f"block_mm {p.block_mm:g} is too small for street_mm {p.street_mm:g}: the blocks would close up;"
            f" use block_mm >= {math.ceil(smallest * 10) / 10:g} or narrower streets"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    largest = min(x1 - x0, y1 - y0) / BLOCKS_ACROSS_MIN
    if p.block_mm > largest:
        raise ValueError(
            f"block_mm {p.block_mm:g} is too large for the {x1 - x0:g} x {y1 - y0:g} mm inner area;"
            f" use block_mm <= {math.floor(largest * 10) / 10:g}"
        )


def _unit(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)])


def _disk(centre: Point, radius: float) -> ShapelyPolygon:
    """Disk of ``radius`` around ``centre`` as a polygon with chords of at most ``RING_CHORD_MM``."""
    return centre.buffer(radius, quad_segs=max(8, math.ceil(math.pi * radius / 2 / RING_CHORD_MM)))


def _ring(centre: Point, radius: float) -> BaseGeometry:
    """Circle of ``radius`` around ``centre`` as a closed line with chords of at most ``RING_CHORD_MM``."""
    return _disk(centre, radius).exterior


def _positions(lo: float, hi: float, pitch: float, rng: np.random.Generator, jitter: float = 0.0) -> list[float]:
    """Positions ``pitch`` apart (each jittered by up to ``jitter * pitch``) covering ``[lo, hi]`` with one to spare."""
    start = lo - pitch * (1 + rng.random())
    count = math.ceil((hi - start) / pitch) + 2
    return [start + k * pitch + rng.uniform(-jitter, jitter) * pitch for k in range(count)]


def _grid(p: CitymapParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Stroke]:
    """Avenues ``GRID_ASPECT`` blocks apart, crosstown streets one block apart, diagonal boulevards."""
    x0, y0, x1, y1 = inner.bounds
    b, s = p.block_mm, p.street_mm
    avenues = _positions(x0, x1, GRID_ASPECT * b, rng, GRID_JITTER)
    streets = _positions(y0, y1, b, rng)
    strokes: list[Stroke] = [
        (LineString([(x, y0 - b), (x, y1 + b)]), float(rng.choice(AVENUE_WIDTHS)) * s) for x in avenues
    ]
    major = int(rng.integers(MAJOR_STREET_EVERY))
    for k, y in enumerate(streets):
        width = (MAJOR_STREET if k % MAJOR_STREET_EVERY == major else 1.0) * s
        for xa, xb in zip(avenues, avenues[1:]):
            if width > s or rng.random() >= MERGED_BLOCK_PROBABILITY:
                strokes.append((LineString([(xa, y), (xb, y)]), width))
    height = y1 - y0 + 2 * b
    for sign in (1.0, -1.0):
        slope = rng.uniform(*BOULEVARD_SLOPE)
        x = rng.uniform(x0 + 0.2 * (x1 - x0), x1 - 0.2 * (x1 - x0)) - sign * slope * height / 2
        y = y0 - b
        points = [(x, y)]
        for _ in range(BOULEVARD_BENDS):
            dy = height / BOULEVARD_BENDS
            x, y = x + sign * dy * slope * rng.uniform(0.8, 1.2), y + dy
            points.append((x, y))
        strokes.append((LineString(points), BOULEVARD * s))
    return strokes


def _hubs(inner: ShapelyPolygon, pitch: float, rng: np.random.Generator) -> np.ndarray:
    """A jittered hexagonal lattice of hub points with a random offset, covering ``inner`` with a margin."""
    x0, y0, x1, y1 = inner.bounds
    row = pitch * math.sqrt(3) / 2
    ox, oy = rng.random() * pitch, rng.random() * row
    points = [
        (x0 - pitch + ox + i * pitch + (j % 2) * pitch / 2, y0 - row + oy + j * row)
        for j in range(math.ceil((y1 - y0) / row) + 3)
        for i in range(math.ceil((x1 - x0) / pitch) + 3)
    ]
    return np.array(points) + rng.uniform(-HUB_JITTER, HUB_JITTER, (len(points), 2)) * pitch


def _radial(p: CitymapParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Stroke]:
    """Every hub of a lattice gets a roundabout, radial avenues and ring roads clipped to its Voronoi district."""
    b, s = p.block_mm, p.street_mm
    pitch = HUB_BLOCKS * b
    hubs = _hubs(inner, pitch, rng)
    regions = shapely.voronoi_polygons(MultiPoint(hubs), extend_to=inner.buffer(2 * pitch), ordered=True)
    strokes: list[Stroke] = []
    for hub, region in zip(hubs, regions.geoms, strict=True):
        if region.distance(inner) > 0:
            continue
        centre = Point(hub)
        reach = max(centre.distance(Point(c)) for c in region.exterior.coords)
        strokes.append((region.exterior, BOULEVARD * s))
        strokes.append((centre.buffer(ROUNDABOUT * b), 0.0))
        spokes = int(rng.choice(SPOKE_CHOICES))
        turn = rng.uniform(0, 2 * math.pi / spokes)
        for i in range(spokes):
            ray = LineString([hub, hub + reach * _unit(turn + 2 * math.pi * i / spokes)])
            strokes.append((ray.intersection(region), BOULEVARD * s))
        ring = 0
        while (radius := (FIRST_RING + ring) * b) < reach:
            strokes.append((_ring(centre, radius).intersection(region), s))
            mid = radius + b / 2
            count = spokes * 2 ** max(0, round(math.log2(2 * math.pi * mid / (spokes * SPOKE_ARC * b))))
            for i in range(count):
                if i % (count // spokes):
                    direction = _unit(turn + 2 * math.pi * i / count)
                    segment = LineString([hub + radius * direction, hub + (radius + b) * direction])
                    strokes.append((segment.intersection(region), s))
            ring += 1
    return strokes


def _cut_line(poly: ShapelyPolygon, rng: np.random.Generator) -> LineString:
    """A bent line across ``poly`` near its centre, roughly perpendicular to its long axis."""
    corners = np.array(poly.minimum_rotated_rectangle.exterior.coords)[:3]
    sides = np.diff(corners, axis=0)
    long_side = sides[int(np.argmax(np.hypot(*sides.T)))]
    length = float(np.hypot(*long_side))
    axis_angle = math.atan2(long_side[1], long_side[0])
    c = poly.centroid
    middle = np.array([c.x, c.y]) + _unit(axis_angle) * length * rng.uniform(-MEDIEVAL_SHIFT, MEDIEVAL_SHIFT)
    cut_angle = axis_angle + math.pi / 2 + rng.uniform(-MEDIEVAL_TILT, MEDIEVAL_TILT)
    bend = rng.uniform(-MEDIEVAL_BEND, MEDIEVAL_BEND)
    return LineString(
        [middle - FAR_MM * _unit(cut_angle - bend / 2), middle, middle + FAR_MM * _unit(cut_angle + bend / 2)]
    )


def _medieval(p: CitymapParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Stroke]:
    """Recursive bent cuts down to about one block per piece; early cuts are the wider main streets."""
    b, s = p.block_mm, p.street_mm
    strokes: list[Stroke] = []
    stack: list[tuple[ShapelyPolygon, int]] = [(inner, 0)]
    while stack:
        poly, depth = stack.pop()
        if poly.area <= b * b * rng.uniform(*MEDIEVAL_SPLIT_AREA):
            compact = 4 * math.pi * poly.area / poly.length**2 >= MARKET_SQUARE_COMPACTNESS
            if compact and rng.random() < MARKET_SQUARE_PROBABILITY:
                strokes.append((poly, 0.0))
            continue
        for _ in range(4):
            line = _cut_line(poly, rng)
            pieces = [g for g in split(poly, line).geoms if isinstance(g, ShapelyPolygon)]
            if len(pieces) > 1 and min(g.area for g in pieces) >= MEDIEVAL_MIN_PIECE * b * b:
                break
        else:
            continue
        width = next((w for d, w in MEDIEVAL_WIDTHS if depth < d), 1.0) * s
        strokes.append((line.intersection(poly), width))
        stack.extend((piece, depth + 1) for piece in pieces)
    return strokes


def _meander(start: float, along: np.ndarray, amplitude: float, wavelength: float, phase: float) -> np.ndarray:
    return start + amplitude * np.sin(2 * math.pi * along / wavelength + phase)


def _bezier(a: np.ndarray, b: np.ndarray, bend: float, t: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Points and tangents at ``t`` of the quadratic Bezier from ``a`` to ``b`` bowed sideways by ``bend * |b - a|``."""
    d = b - a
    control = (a + b) / 2 + bend * np.array([-d[1], d[0]])
    t = np.asarray(t)[..., None]
    points = (1 - t) ** 2 * a + 2 * (1 - t) * t * control + t**2 * b
    return points, 2 * (1 - t) * (control - a) + 2 * t * (b - control)


def _curve(a: np.ndarray, b: np.ndarray, bend: float) -> LineString:
    return LineString(_bezier(a, b, bend, np.linspace(0, 1, CURVE_POINTS))[0])


def _cul_de_sac(a: np.ndarray, b: np.ndarray, p: CitymapParams, rng: np.random.Generator) -> list[Stroke]:
    return [
        (_curve(a, b, rng.uniform(-CUL_CURVE, CUL_CURVE)), p.street_mm),
        (Point(b).buffer(TURNING_CIRCLE * p.street_mm), 0.0),
    ]


def _xy(point: Point) -> np.ndarray:
    return np.array([point.x, point.y])


def _loop(face: ShapelyPolygon, p: CitymapParams, rng: np.random.Generator) -> list[Stroke]:
    """A loop street one lot depth inside the collectors, two connectors and cul-de-sacs toward the centre."""
    b, s = p.block_mm, p.street_mm
    depth = COLLECTOR * s / 2 + LOT_DEPTH * b + s / 2
    rounding = LOOP_ROUNDING * b
    core = face.buffer(-(depth + rounding)).buffer(rounding)
    if not isinstance(core, ShapelyPolygon) or core.is_empty:
        return []
    ring = core.exterior
    strokes: list[Stroke] = [(ring, s)]
    start = rng.random()
    for share in (start, start + 0.5):
        point = ring.interpolate(share % 1.0, normalized=True)
        strokes.append((LineString(nearest_points(point, face.exterior)), s))
    centre = _xy(core.centroid)
    count = int(ring.length / (CUL_SPACING * b))
    offset = rng.random()
    for i in range(count):
        a = _xy(ring.interpolate((i + offset) / count, normalized=True))
        strokes += _cul_de_sac(a, a + (centre - a) * rng.uniform(*CUL_REACH), p, rng)
    return strokes


def _lollipop(face: ShapelyPolygon, p: CitymapParams, rng: np.random.Generator) -> list[Stroke]:
    """A curving spine from the collector to past the centre with cul-de-sacs branching off alternately left and right."""
    s = p.street_mm
    a = _xy(face.exterior.interpolate(rng.random(), normalized=True))
    to_centre = _xy(face.centroid) - a
    reach = float(np.hypot(*to_centre))
    end = a + to_centre * SPINE_REACH
    bend = rng.uniform(-CUL_CURVE, CUL_CURVE)
    strokes: list[Stroke] = [
        (_curve(a, end, bend), s),
        (Point(end).buffer(TURNING_CIRCLE * s), 0.0),
    ]
    side = 1.0 if rng.random() < 0.5 else -1.0
    for share in SPINE_POSITIONS:
        t = share / SPINE_REACH
        root, tangent = _bezier(a, end, bend, t)
        normal = np.array([-tangent[1], tangent[0]]) / float(np.hypot(*tangent))
        strokes += _cul_de_sac(root, root + side * normal * SIDE_CUL * reach, p, rng)
        side = -side
    return strokes


def _suburban(p: CitymapParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Stroke]:
    """Meandering collectors enclose superblocks, each served by a loop street or a lollipop spine."""
    b, s = p.block_mm, p.street_mm
    pitch = SUPERBLOCK_BLOCKS * b
    area = inner.buffer(pitch, join_style="mitre")
    x0, y0, x1, y1 = area.bounds
    collectors: list[LineString] = []
    for horizontal in (True, False):
        lo, hi = (y0, y1) if horizontal else (x0, x1)
        along = np.linspace(*((x0, x1) if horizontal else (y0, y1)), 400)
        for start in _positions(lo + pitch, hi - pitch, pitch, rng):
            across = _meander(
                start, along, COLLECTOR_AMPLITUDE * pitch, rng.uniform(*COLLECTOR_WAVELENGTH) * pitch,
                rng.uniform(0, 2 * math.pi),
            )
            collectors.append(LineString(np.column_stack([along, across] if horizontal else [across, along])))
    strokes: list[Stroke] = [(line, COLLECTOR * s) for line in collectors]
    faces = polygonize(unary_union([*collectors, area.exterior]))
    for face in sorted(faces, key=lambda f: (round(f.centroid.x, 3), round(f.centroid.y, 3))):
        if face.distance(inner) > 0:
            continue
        strokes += (_lollipop if rng.random() < LOLLIPOP_PROBABILITY else _loop)(face, p, rng)
    return strokes


def _canals(p: CitymapParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Stroke]:
    """Concentric polygonal canals around a centre above the sheet, cross streets between them, radial canals.

    As in Amsterdam the ring canals run straight between bends; the radial canals leave from some of the
    bends. All rings are copies of one polygon scaled about the centre, so a cross street through the
    centre direction ``(1 - u) * U_k + u * U_k+1`` meets every ring on its centre line.
    """
    b, s = p.block_mm, p.street_mm
    x0, y0, x1, y1 = inner.bounds
    centre = np.array([rng.uniform(x0 + 0.3 * (x1 - x0), x1 - 0.3 * (x1 - x0)), y0 - CANAL_CENTRE * (y1 - y0)])
    corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) - centre
    angles = np.arctan2(corners[:, 1], corners[:, 0])
    first, last = float(angles.min()), float(angles.max())
    bends = [first - CANAL_BEND[1] * rng.random()]
    while bends[-1] <= last:
        bends.append(bends[-1] + rng.uniform(*CANAL_BEND))
    units = np.array([_unit(a) for a in bends])
    shrink = math.cos(max(np.diff(bends)) / 2)  # least distance of a ring of radius 1 from the centre
    canal = CANAL * s
    pitch = CANAL_BLOCKS * b + canal
    near, far = Point(centre).distance(inner), float(np.hypot(*corners.T).max())
    radii = np.arange(near - pitch * rng.random(), far / shrink + pitch, pitch)
    count = int(rng.integers(RADIAL_CANALS[0], RADIAL_CANALS[1] + 1))
    inside = [k for k, a in enumerate(bends) if first < a < last]
    strokes: list[Stroke] = [
        (LineString([centre + radii[0] * units[k], centre + radii[-1] * units[k]]), RADIAL_CANAL * canal)
        for k in rng.choice(inside, size=min(count, len(inside)), replace=False)
    ]
    strokes += [(LineString(centre + r * units), canal) for r in radii]
    for r in radii[:-1]:
        for u0, u1 in zip(units, units[1:]):
            crossings = round(float(np.hypot(*(u1 - u0))) * (r + pitch / 2) / (CROSS_STREET_BLOCKS * b))
            for i in range(1, crossings):
                if rng.random() < MISSING_CROSS_PROBABILITY:
                    continue
                u = (i + rng.uniform(-CROSS_STREET_JITTER, CROSS_STREET_JITTER)) / crossings
                direction = (1 - u) * u0 + u * u1
                strokes.append((LineString([centre + r * direction, centre + (r + pitch) * direction]), s))
    return strokes


def _carve(strokes: list[Stroke], white: list[BaseGeometry]) -> list[Stroke]:
    """The street network with ``white`` areas (circle centres, fountains) cut back out, as one area stroke."""
    network = _network(strokes)
    return [(network.difference(unary_union(white)) if white else network, 0.0)]


def _circles(centres: list[np.ndarray], radius: float, p: CitymapParams) -> tuple[list[Stroke], list[BaseGeometry]]:
    """Ring roads of radius ``radius`` around ``centres`` and the white disks inside them, if wide enough to stay.

    The black ring is ``CIRCLE_RING`` streets wide, so a white centre stays that far from the blocks around it.
    """
    width = CIRCLE_RING * p.street_mm
    strokes: list[Stroke] = [(_ring(Point(c), radius), width) for c in centres]
    inside = radius - width / 2
    if inside <= _radius(p) + HOLE_MARGIN_MM:
        return [(_disk(Point(c), radius), 0.0) for c in centres], []
    return strokes, [_disk(Point(c), inside) for c in centres]


def _middle(lo: float, hi: float, rng: np.random.Generator) -> float:
    """A random position in the middle 40 % of ``[lo, hi]``."""
    return rng.uniform(lo + 0.3 * (hi - lo), hi - 0.3 * (hi - lo))


def _eixample(p: CitymapParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Stroke]:
    """A square grid of chamfered (octagonal) blocks, a wide avenue each way and two diagonal avenues meeting at a plaza."""
    x0, y0, x1, y1 = inner.bounds
    b, s = p.block_mm, p.street_mm
    xs, ys = _positions(x0, x1, b, rng), _positions(y0, y1, b, rng)
    widths = []
    for positions, lo, hi in ((xs, x0, x1), (ys, y0, y1)):
        inside = [k for k, v in enumerate(positions) if lo < v < hi]
        wide = int(rng.choice(inside)) if inside else -1
        widths.append([EIXAMPLE_AVENUE * s if k == wide else s for k in range(len(positions))])
    wx, wy = widths
    strokes: list[Stroke] = [(LineString([(x, ys[0]), (x, ys[-1])]), w) for x, w in zip(xs, wx)]
    strokes += [(LineString([(xs[0], y), (xs[-1], y)]), w) for y, w in zip(ys, wy)]
    chamfer = EIXAMPLE_CHAMFER * b
    for x, w in zip(xs, wx):
        for y, h in zip(ys, wy):
            # the block corner sits at (w / 2, h / 2) from the crossing: the diamond cuts a leg ``chamfer`` off it
            d = (w + h) / 2 + chamfer
            strokes.append((ShapelyPolygon([(x + d, y), (x, y + d), (x - d, y), (x, y - d)]), 0.0))
    centre = np.array([_middle(x0, x1, rng), _middle(y0, y1, rng)])
    sign = 1.0 if rng.random() < 0.5 else -1.0
    for (lo, hi), side in zip(EIXAMPLE_SLOPES, (sign, -sign)):
        direction = np.array([1.0, side * rng.uniform(lo, hi)])
        direction /= np.hypot(*direction)
        strokes.append((LineString([centre - FAR_MM * direction, centre + FAR_MM * direction]), EIXAMPLE_AVENUE * s))
    plaza, white = _circles([centre], EIXAMPLE_PLAZA * b, p)
    return _carve(strokes + plaza, white)


def _diagonal(p: CitymapParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Stroke]:
    """L'Enfant-like: a grid crossed by diagonal avenues between neighbouring circles of a staggered lattice.

    The circles sit on grid crossings; every row of circles lies on a wide grid avenue and is shifted half a
    lattice step against the row below, so each circle links to two circles above and two below.
    """
    x0, y0, x1, y1 = inner.bounds
    b, s = p.block_mm, p.street_mm
    px = LENFANT_CELL * b
    cols, rows = LENFANT_HUB_STEP
    ox, oy = x0 - rng.random() * cols * px, y0 - rng.random() * rows * b
    hubs: dict[tuple[int, int], np.ndarray] = {}
    for n in range(-1, math.ceil((y1 - oy) / (rows * b)) + 2):
        for m in range(-1, math.ceil((x1 - ox) / (cols * px)) + 2):
            i = m * cols + (cols // 2) * (n % 2) + int(rng.integers(-LENFANT_HUB_JITTER, LENFANT_HUB_JITTER + 1))
            hubs[n, m] = np.array([ox + i * px, oy + n * rows * b])
    xs = [ox + i * px for i in range(-1, math.ceil((x1 - ox) / px) + 2)]
    ys = [oy + j * b for j in range(-1, math.ceil((y1 - oy) / b) + 2)]
    strokes: list[Stroke] = [(LineString([(x, ys[0]), (x, ys[-1])]), s) for x in xs]
    strokes += [
        (LineString([(xs[0], oy + j * b), (xs[-1], oy + j * b)]), (BOULEVARD if j % rows == 0 else 1.0) * s)
        for j in range(-1, math.ceil((y1 - oy) / b) + 2)
    ]
    for (n, m), hub in hubs.items():
        for dm in (0, -1) if n % 2 == 0 else (0, 1):
            other = hubs.get((n + 1, m + dm))
            if other is not None and rng.random() >= LENFANT_MISSING:
                strokes.append((LineString([hub, other]), LENFANT_AVENUE * s))
    circles, white = _circles(list(hubs.values()), LENFANT_CIRCLE * b, p)
    return _carve(strokes + circles, white)


def _seeds(bounds: tuple[float, float, float, float], centre: np.ndarray, b: float, rng: np.random.Generator) -> np.ndarray:
    """Dart-throwing seed points, packed densest around ``centre`` and sparser toward the farthest corner."""
    x0, y0, x1, y1 = bounds
    far = max(math.hypot(x - centre[0], y - centre[1]) for x in (x0, x1) for y in (y0, y1))
    count = int(ORGANIC_SEED_TRIES * (x1 - x0) * (y1 - y0) / b**2)
    candidates = rng.uniform((x0, y0), (x1, y1), (count, 2))
    lo, hi = ORGANIC_SPACING
    spacing = b * (lo + (hi - lo) * np.hypot(*(candidates - centre).T) / far)
    seeds = np.empty((count, 2))
    n = 0
    for candidate, least in zip(candidates, spacing):
        if n == 0 or np.hypot(*(seeds[:n] - candidate).T).min() >= least:
            seeds[n] = candidate
            n += 1
    return seeds[:n]


Vertex = tuple[float, float]


def _vertex(point: np.ndarray) -> Vertex:
    return (round(float(point[0]), 6), round(float(point[1]), 6))


def _shortest_paths(adjacency: dict[Vertex, list[tuple[Vertex, float, int]]], start: Vertex) -> dict[Vertex, tuple[Vertex, int]]:
    """Dijkstra: for every reachable vertex its predecessor and the lane leading to it."""
    best = {start: 0.0}
    previous: dict[Vertex, tuple[Vertex, int]] = {}
    heap = [(0.0, start)]
    while heap:
        d, v = heapq.heappop(heap)
        if d > best[v]:
            continue
        for w, length, lane in adjacency[v]:
            if d + length < best.get(w, math.inf):
                best[w] = d + length
                previous[w] = (v, lane)
                heapq.heappush(heap, (d + length, w))
    return previous


def _organic(p: CitymapParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Stroke]:
    """Bowed lanes along the Voronoi edges of seed points, main streets from a central plaza, plazas and alleys."""
    b, s = p.block_mm, p.street_mm
    x0, y0, x1, y1 = inner.bounds
    area = inner.buffer(b, join_style="mitre")
    centre = np.array([_middle(x0, x1, rng), _middle(y0, y1, rng)])
    seeds = _seeds(area.bounds, centre, b, rng)
    edges = shapely.voronoi_polygons(MultiPoint(seeds), extend_to=area, only_edges=True).intersection(area)
    lanes: list[LineString] = []
    adjacency: dict[Vertex, list[tuple[Vertex, float, int]]] = {}
    for line in shapely.get_parts(edges):
        if not isinstance(line, LineString):
            continue
        coords = np.asarray(line.coords)
        for a, c in zip(coords[:-1], coords[1:]):
            va, vc, length = _vertex(a), _vertex(c), float(np.hypot(*(c - a)))
            adjacency.setdefault(va, []).append((vc, length, len(lanes)))
            adjacency.setdefault(vc, []).append((va, length, len(lanes)))
            lanes.append(_curve(a, c, rng.uniform(-ORGANIC_BEND, ORGANIC_BEND)))
    start = min(adjacency, key=lambda v: math.hypot(v[0] - centre[0], v[1] - centre[1]))
    previous = _shortest_paths(adjacency, start)
    rim = [v for v in adjacency if area.exterior.distance(Point(v)) < 1e-6 and v in previous]
    main: set[int] = set()
    count = int(rng.integers(ORGANIC_MAIN_STREETS[0], ORGANIC_MAIN_STREETS[1] + 1))
    turn = rng.uniform(0, 2 * math.pi)
    for k in range(count if rim else 0):
        angle = turn + 2 * math.pi * k / count
        v = min(
            rim,
            key=lambda w: abs((math.atan2(w[1] - centre[1], w[0] - centre[0]) - angle + math.pi) % (2 * math.pi) - math.pi),
        )
        while v != start:
            v, lane = previous[v]
            main.add(lane)
    strokes: list[Stroke] = [(lane, (ORGANIC_MAIN if k in main else 1.0) * s) for k, lane in enumerate(lanes)]
    white: list[BaseGeometry] = []
    faces = sorted(polygonize(unary_union([*lanes, area.exterior])), key=lambda f: (round(f.centroid.x, 3), round(f.centroid.y, 3)))
    fountain = ORGANIC_FOUNTAIN * b
    for face in faces:
        if face.distance(inner) > 0:
            continue
        compact = 4 * math.pi * face.area / face.length**2 >= ORGANIC_PLAZA_COMPACTNESS and face.area <= b * b
        if face.contains(Point(centre)) or (compact and rng.random() < ORGANIC_PLAZA_PROBABILITY):
            strokes.append((face, 0.0))
            label = polylabel(face, 0.1)
            if fountain > _radius(p) + HOLE_MARGIN_MM and face.exterior.distance(label) >= fountain + p.min_feature_mm:
                white.append(_disk(label, fountain))
        elif face.area > ORGANIC_ALLEY_AREA * b * b and rng.random() < ORGANIC_ALLEY_PROBABILITY:
            a = _xy(face.exterior.interpolate(rng.random(), normalized=True))
            end = a + (_xy(polylabel(face, 0.1)) - a) * rng.uniform(*ORGANIC_ALLEY_REACH)
            strokes.append((_curve(a, end, rng.uniform(-CUL_CURVE, CUL_CURVE)), s))
    return _carve(strokes, white)


def _highway(p: CitymapParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Stroke]:
    """An arterial grid with local streets, dual-carriageway highways, cloverleaf and diamond interchanges.

    Every ``HIGHWAY_EVERY``-th arterial line is a highway of two carriageways around a white median. Where two
    highways cross, a loop ramp fills each quadrant, tangent to both highways, wrapped by an outer ramp of the
    same centre; the arterials end on the outer ramps. Elsewhere an arterial crossing a highway may get the four
    slanted ramps of a diamond interchange. Local streets end on the highways' outer carriageways.
    """
    x0, y0, x1, y1 = inner.bounds
    b, s = p.block_mm, p.street_mm
    pitch = ARTERIAL_BLOCKS * b
    lane, median = HIGHWAY_LANE * s, HIGHWAY_MEDIAN * s
    lane_offset = median / 2 + lane / 2
    lines: list[tuple[list[float], list[float], list[float]]] = []  # per axis: highways, arterials, locals
    for lo, hi in ((x0, x1), (y0, y1)):
        origin = lo - rng.random() * HIGHWAY_EVERY * pitch
        ks = range(-1, math.ceil((hi - origin) / pitch) + 2)
        lines.append((
            [origin + k * pitch for k in ks if k % HIGHWAY_EVERY == 0],
            [origin + k * pitch for k in ks if k % HIGHWAY_EVERY],
            [origin + (k + 0.5) * pitch for k in ks],
        ))
    (hx, ax, lx), (hy, ay, ly) = lines
    xa, xb = min(lx) - pitch, max(lx) + pitch
    ya, yb = min(ly) - pitch, max(ly) + pitch

    def vertical(x: float) -> LineString:
        return LineString([(x, ya), (x, yb)])

    def horizontal(y: float) -> LineString:
        return LineString([(xa, y), (xb, y)])

    strokes: list[Stroke] = []
    for x in hx:
        strokes += [(vertical(x + side * lane_offset), lane) for side in (-1, 1)]
    for y in hy:
        strokes += [(horizontal(y + side * lane_offset), lane) for side in (-1, 1)]
    loop = CLOVERLEAF * b
    outer = loop + max(RAMP_GAP[0] * b, RAMP_GAP[1] * s)
    corner = loop + median / 2 + lane - s / 2  # the loop's outer edge reaches one street into the outer carriageway
    rise = corner - lane_offset
    sweep = math.atan2(rise, math.sqrt(outer**2 - rise**2))  # the outer ramp meets the outer carriageway's centre line
    arc = np.linspace(-sweep, math.pi / 2 + sweep, max(8, math.ceil(outer * (math.pi + 2 * sweep) / RING_CHORD_MM)))
    ramp = np.column_stack([np.cos(arc), np.sin(arc)]) * outer
    zones: list[BaseGeometry] = []
    for x in hx:
        for y in hy:
            # fill the slivers between the four loops and the crossing highways; the disk reaches the loops' centre lines
            strokes.append((_disk(Point(x, y), corner * math.sqrt(2) - loop), 0.0))
            for qx in (-1.0, 1.0):
                for qy in (-1.0, 1.0):
                    centre = np.array([x + qx * corner, y + qy * corner])
                    strokes.append((_ring(Point(centre), loop), s))
                    strokes.append((LineString(centre + ramp * (qx, qy)), s))
                    zones.append(_disk(Point(centre), outer))
    zone = unary_union(zones)
    highway_core = unary_union(
        [vertical(x).buffer(lane_offset) for x in hx] + [horizontal(y).buffer(lane_offset) for y in hy]
    )
    for x in ax:
        strokes.append((vertical(x).difference(zone), ARTERIAL * s))
    for y in ay:
        strokes.append((horizontal(y).difference(zone), ARTERIAL * s))
    for x in lx:
        strokes.append((vertical(x).difference(zone).difference(highway_core), s))
    for y in ly:
        strokes.append((horizontal(y).difference(zone).difference(highway_core), s))
    reach = DIAMOND_RAMP * b
    # (crossing, unit normal of the highway there)
    crossings = [((x, y), (0.0, 1.0)) for x in ax for y in hy] + [((x, y), (1.0, 0.0)) for x in hx for y in ay]
    for point, normal in crossings:
        if zones and zone.distance(Point(point)) <= reach + lane:
            continue
        if rng.random() >= DIAMOND_PROBABILITY:
            continue
        u, v, c = np.array(normal[::-1]), np.array(normal), np.array(point)
        for side in (-1.0, 1.0):
            for way in (-1.0, 1.0):
                a = c + way * reach * u + side * lane_offset * v
                strokes.append((LineString([a, c + side * (lane_offset + reach) * v]), s))
    return strokes


def _blocks_parks(p: CitymapParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Stroke]:
    """A grid whose blocks have black courtyards reached by a passage, and parks spanning several blocks.

    A park drops the streets inside it and keeps one winding path across; parks stay a block apart.
    """
    x0, y0, x1, y1 = inner.bounds
    b, s = p.block_mm, p.street_mm
    xs, ys = _positions(x0, x1, PARK_CELL * b, rng), _positions(y0, y1, b, rng)
    nx, ny = len(xs) - 1, len(ys) - 1
    offset = int(rng.integers(PARK_AVENUE_EVERY))
    wx = [(BOULEVARD if k % PARK_AVENUE_EVERY == offset else 1.0) * s for k in range(len(xs))]
    wy = [(BOULEVARD if k % PARK_AVENUE_EVERY == offset else 1.0) * s for k in range(len(ys))]
    park = np.full((nx, ny), -1)
    parks: list[tuple[int, int, int, int]] = []
    for i in range(nx):
        for j in range(ny):
            if rng.random() >= PARK_PROBABILITY:
                continue
            w, h = (int(v) for v in rng.choice(PARK_SIZES, 2))
            if i + w <= nx and j + h <= ny and (park[max(i - 1, 0) : i + w + 1, max(j - 1, 0) : j + h + 1] < 0).all():
                park[i : i + w, j : j + h] = len(parks)
                parks.append((i, j, w, h))

    def same_park(a: tuple[int, int], c: tuple[int, int]) -> bool:
        inside = all(0 <= cell[0] < nx and 0 <= cell[1] < ny for cell in (a, c))
        return inside and park[a] >= 0 and park[a] == park[c]

    strokes: list[Stroke] = []
    for i, x in enumerate(xs):
        for j in range(ny):
            if not same_park((i - 1, j), (i, j)):
                strokes.append((LineString([(x, ys[j]), (x, ys[j + 1])]), wx[i]))
    for j, y in enumerate(ys):
        for i in range(nx):
            if not same_park((i, j - 1), (i, j)):
                strokes.append((LineString([(xs[i], y), (xs[i + 1], y)]), wy[j]))
    for i, j, w, h in parks:
        across_x = xs[i + w] - xs[i] >= ys[j + h] - ys[j]
        lo, hi, a, c = (xs[i], xs[i + w], ys[j], ys[j + h]) if across_x else (ys[j], ys[j + h], xs[i], xs[i + w])
        along = np.linspace(lo, hi, CURVE_POINTS * 2)
        across = _meander(
            (a + c) / 2, along - lo, PARK_PATH_AMPLITUDE * (c - a), (hi - lo) / rng.uniform(0.6, 1.2),
            rng.uniform(0, 2 * math.pi),
        )
        strokes.append((LineString(np.column_stack([along, across] if across_x else [across, along])), s))
    depth = COURTYARD_DEPTH * b
    for i in range(nx):
        for j in range(ny):
            if park[i, j] >= 0 or rng.random() >= COURTYARD_PROBABILITY:
                continue
            cx0, cx1 = xs[i] + wx[i] / 2 + depth, xs[i + 1] - wx[i + 1] / 2 - depth
            cy0, cy1 = ys[j] + wy[j] / 2 + depth, ys[j + 1] - wy[j + 1] / 2 - depth
            side = int(rng.integers(4))
            if min(cx1 - cx0, cy1 - cy0) < 2 * s:
                continue
            strokes.append((shapely.box(cx0, cy0, cx1, cy1), 0.0))
            mx, my = (cx0 + cx1) / 2, (cy0 + cy1) / 2
            end = ((xs[i], my), (xs[i + 1], my), (mx, ys[j]), (mx, ys[j + 1]))[side]
            strokes.append((LineString([(mx, my), end]), s))
    return strokes


PLANS = {
    "grid": _grid,
    "radial": _radial,
    "medieval": _medieval,
    "suburban": _suburban,
    "canals": _canals,
    "eixample": _eixample,
    "diagonal": _diagonal,
    "organic": _organic,
    "highway": _highway,
    "blocks_parks": _blocks_parks,
}


def _network(strokes: list[Stroke]) -> BaseGeometry:
    """Union of the streets buffered to their widths; width 0 marks areas (squares, turning circles) kept as is."""
    shapes = [geom if width == 0 else geom.buffer(width / 2) for geom, width in strokes if not geom.is_empty]
    return unary_union(shapes)


def generate(params: CitymapParams) -> Pattern:
    """Build the city map; raises ``ValueError`` if the feature/gap or coverage rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    rng = np.random.default_rng(p.seed)
    network = _network(PLANS[p.plan](p, inner, rng))
    holes = strokes_to_holes(network, inner, radius_mm=_radius(p), min_feature_mm=p.min_feature_mm)
    # Streets meeting at a glancing angle (a turning circle brushing a collector) can pinch the black between
    # two blocks below their width; the smaller block of such a pair stays black.
    kept = separated([ShapelyPolygon(h) for h in holes], p.min_feature_mm, tolerance_mm=SEPARATION_TOLERANCE_MM)
    holes = [holes[i] for i in kept]
    material = 1.0 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"street_mm {p.street_mm:g} with block_mm {p.block_mm:g} leaves {material:.1%} streets, outside"
            f" {low:.0%}..{high:.0%}; use {'wider streets or smaller blocks' if material < low else 'narrower streets or larger blocks'}"
        )
    meta: dict[str, object] = {
        "plan": p.plan,
        "block_mm": round(p.block_mm, 4),
        "street_mm": round(p.street_mm, 4),
        "seed": p.seed,
        "blocks": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "citymap", meta)
