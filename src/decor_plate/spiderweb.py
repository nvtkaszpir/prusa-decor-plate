"""Spiderweb: spider webs tiled across the sheet as one connected black silk network.

Idea from the "spiderwebs" sketch of the generative sketch-book *shimmers* by dgtized
(https://dgtized.github.io/shimmers/; only the idea was taken, no code) and the Wikimedia Commons
category of geometric patterns (https://commons.wikimedia.org/wiki/Category:Geometric_patterns).
Web anatomy follows https://en.wikipedia.org/wiki/Spider_web and the orb-web nomenclature of
S. Zschokke, "Nomenclature of the orb-web", J. Arachnol. 27:542-546 (1999)
(https://www.americanarachnology.org/journal-joa/joa-all-articles/article/download/arac_27_02_0542.pdf):
a *hub* where the *radii* meet, a *free zone* without spiral, the *capture spiral* laid from the
outside in, *secondary radii* that start part-way out where the radii fan apart, the *frame*
threads the radii end on, and *anchor* threads that tie the frame to the supports.

Every web is a set of black silk threads of width ``silk_mm`` (centre lines buffered by half the
width); ``web_mm`` is the size of one web (the lattice pitch, or the largest orb's diameter).

* ``orb``: orb webs on a jittered hexagonal lattice (seeded offset, so no web sits centred): each
  web fills its Voronoi cell, its frame is the cell inset by a channel and anchor threads run from
  the frame corners to the cell corners, where three neighbouring webs meet. Radii run from a
  solid hub to the frame; where neighbouring radii fan apart, a secondary radius starts on the
  spiral between them, so the cells keep their width. The capture spiral is an Archimedean
  spiral, randomly left- or right-handed, from one radius to the next as a thread sagging
  slightly downwards, and stops short of the frame (incomplete outer turns, like real webs).
* ``tangled``: cobwebs (tangle webs of the Theridiidae,
  https://en.wikipedia.org/wiki/Theridiidae): clusters of knots on a jittered lattice, each knot
  tied to a few random knots nearby by straight threads that cross each other, and the clusters
  tied together by long scaffold threads.
* ``sheet``: funnel webs (Agelenidae, https://en.wikipedia.org/wiki/Agelenidae): every lattice
  cell is outlined by scaffold threads and holds a sheet whose round retreat (a white mouth in a
  solid silk collar) sends radii to the cell edge; short straight cross threads at irregular,
  staggered distances join neighbouring radii into an irregular brick-like net.
* ``offset_orbs``: orb webs of varied sizes packed randomly (largest first) with random polygonal
  frames, rotations, primary radius counts, handedness and off-centre hubs; neighbours
  (Delaunay pairs) are tied together by anchor threads between their frame corners, and the edge
  webs reach the frame.
* ``dewdrops``: the ``orb`` layout with a wider capture spiral strung with dew drops: round black
  beads on the spiral threads, the larger ones with a white glint (a small round hole, upper
  left) like light caught in a drop.

Why the contest rules hold:

* feature width: every thread is a centre line buffered by ``silk_mm / 2`` >= min feature / 2;
  beads are wider still and glints keep a wall >= min feature inside their bead;
* gap width and connectivity: the white regions between the threads are opened with a disk of
  radius >= min_gap / 2 (``geometry.strokes_to_holes``), so every hole is wide enough and holes
  stay >= min feature apart; holes are simple polygons inside the inner rectangle, so the black
  (frame + everything that is not a hole) is one connected region. Thread pieces cut off by the
  inner edge touch the frame. Openings too narrow to keep (near hubs, at thread crossings) simply
  stay black;
* survivability: the spiral is spaced ``silk_mm + min_gap_mm`` plus a margin apart, starts only
  where neighbouring radii are that far apart (the free zone is left without spiral) and
  secondary radii only start where the cells are wide enough to split; if a web is too small to
  hold a few spiral turns (or rows of cross threads, or knots), ``generate`` raises with the
  smallest ``web_mm`` that works;
* repetition (rule 4.4): webs tile a seeded lattice or packing over the whole area and
  ``web_mm`` may not exceed the short side of the inner area; the material fraction is checked
  against ``validate.COVERAGE_RANGE``.

The geometry is implemented from scratch from the cited descriptions; no code was copied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import MultiPoint, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import coords, fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Style = Literal["orb", "tangled", "sheet", "offset_orbs", "dewdrops"]

CORNER_MM = 0.6
"""Fillet radius of the hole corners (at least half the minimum gap is used)."""

CELL_MARGIN_MM = 0.4
"""Clear width beyond the minimum gap that a web cell needs to read as an opening."""

PITCH_FACTOR = {"orb": 1.15, "offset_orbs": 1.15, "dewdrops": 1.55, "sheet": 1.25, "tangled": 1.0}
"""Spiral pitch (or cross-thread step) in units of ``silk + min_gap + CELL_MARGIN_MM``."""

SPLIT_FACTOR = {"orb": 1.3, "offset_orbs": 1.3, "dewdrops": 1.6, "sheet": 1.3, "tangled": 1.3}
"""Narrowest cell, in pitches, left after a secondary radius splits a widening gap (dewdrops keep
wider cells so the large drops fit between the radii)."""

FREE_ZONE_FACTOR = 1.2
"""Least radius, in pitches, where the capture spiral starts (the free zone lies inside it)."""

OUTER_CLEAR_FACTOR = 0.8
"""Least distance, in pitches, between the outermost spiral point on a radius and the frame."""

INSET_FACTOR = 0.6
"""Inset of an orb's frame from its Voronoi cell, in pitches (half the channel between webs)."""

MIN_TURNS = 2
"""Least number of full capture-spiral turns (or cross-thread rows) a web must hold."""

HUB_FACTOR = 1.5
"""Radius of the solid hub, in silk widths."""

ORB_PRIMARIES = 8
"""Primary radii of the lattice orbs (offset orbs draw 6-10)."""

RADIAL_JITTER = 0.15
"""Random turn of each primary radius, as a share of the angle between primaries."""

SAG_SHARE = 0.05
"""Downward sag of a capture-spiral segment's middle, as a share of its chord."""

SAG_SAMPLES = 6
"""Straight pieces per sagging spiral segment."""

LATTICE_JITTER = 0.12
"""Random displacement of the lattice web centres, as a share of ``web_mm``."""

EXTEND_SHARE = 1.2
"""Margin around the inner area, in ``web_mm``, that is still filled with webs (clipped later)."""

OFFSET_MIN_SHARE = 0.4
"""Smallest offset orb radius as a share of the largest (raised to the feasible minimum)."""

OFFSET_SIDES = (6, 11)
"""Range of frame polygon sides of the offset orbs (upper bound exclusive)."""

OFFSET_FIT = 0.9
"""Least hub-to-frame distance of the smallest offset orb as a share of its radius; a random frame
that cannot hold the spiral is replaced by a regular polygon of the most sides, centred on the hub."""

OFFSET_FRAME_JITTER = 0.06
"""Random shrink of each offset orb frame corner, as a share of the orb radius."""

OFFSET_HUB_SHIFT = 0.05
"""Largest hub offset from an offset orb's centre, as a share of the orb radius."""

OFFSET_GAP_FACTOR = 1.2
"""Least distance between two packed offset orbs, in pitches."""

OFFSET_TRIES = 400
"""Failed placements before the packing moves on to a smaller orb size."""

OFFSET_OVERHANG = 0.9
"""How far an offset orb centre may lie beyond the inner edge, as a share of its radius."""

OFFSET_SHRINK = 0.85
"""Factor between consecutive orb sizes of the packing."""

OFFSET_FRAME_REACH = 0.6
"""Offset orbs closer than this many ``web_mm`` to the inner edge are anchored to the frame."""

SHEET_PRIMARIES = 10
"""Primary radii of a funnel web sheet."""

SHEET_STEP = (1.0, 1.6)
"""Range of distances between consecutive cross threads, in pitches."""

SHEET_SKEW = 0.15
"""Random radial offset of each cross-thread end, in pitches."""

MOUTH_SHARE = 0.1
"""Radius of the white funnel mouth, as a share of ``web_mm / 2``."""

COLLAR_FACTOR = 2.0
"""Width of the solid silk collar around the funnel mouth, in silk widths."""

NODE_SHARE = 0.17
"""Least distance between the knots of a cobweb cluster, as a share of ``web_mm``."""

NODE_FACTOR = 2.5
"""Least knot distance in units of ``silk + min_gap + CELL_MARGIN_MM``."""

CLUSTER_SHARE = 0.6
"""Radius of a cobweb cluster as a share of ``web_mm`` (neighbouring clusters overlap)."""

NODE_TRIES = 30
"""Random placement attempts per expected cobweb knot."""

TANGLE_DEGREE = (2, 4)
"""Range of extra random threads per knot (upper bound exclusive)."""

TANGLE_REACH = 3.0
"""Longest thread inside a cluster, in least knot distances."""

MIN_ANGLE_DEG = 20.0
"""Least angle between two threads leaving one knot, or crossing each other."""

SCAFFOLD_THREADS = 2
"""Threads tying two neighbouring cobweb clusters together."""

DEW_SHARE = 0.45
"""Chance that a capture-spiral segment of a dewdrops web tries to hold a drop."""

DEW_GLINT_SHARE = 0.7
"""Chance that a drop is a large drop with a white glint."""

DEW_SPAN = (0.3, 0.7)
"""Range along its segment where a drop sits."""

DEW_TRIES = 3
"""Placement attempts per drop."""

DEW_MARGIN_MM = 0.1
"""Extra clearance of a drop from neighbouring threads beyond the minimum gap."""

GLINT_RADIUS_MARGIN_MM = 0.08
"""Glint hole radius beyond half the minimum gap."""

GLINT_WALL_MARGIN_MM = 0.1
"""Glint wall thickness beyond the minimum feature."""

GLINT_OFFSET_MM = 0.15
"""Shift of the glint from the drop centre towards the upper left."""

QUAD_SEGS = 4
"""Segments per quarter circle of the thread buffers."""

SILK_MARGIN_MM = 0.02
"""Extra thread buffer radius: the polygonal round caps and joins sit slightly inside the true width."""

BEAD_QUAD_SEGS = 8
"""Segments per quarter circle of drops and glints."""


@dataclass(frozen=True)
class SpiderwebParams:
    style: Style = "orb"  # orb (lattice of orb webs) | tangled (cobwebs) | sheet (funnel webs) | offset_orbs (packed orbs of varied size) | dewdrops (orbs strung with dew drops)
    web_mm: float = 80.0  # size of one web: lattice pitch, or diameter of the largest packed orb
    silk_mm: float = 1.5  # width of the black silk threads
    seed: int = 0  # lattice offset/jitter, packing, rotations, cobweb knots and drops
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Geo:
    """Derived spacings shared by all webs of one pattern."""

    silk: float
    cell: float  # least centre-line distance of two threads around a kept opening
    pitch: float
    split: float  # narrowest cell after a secondary radius
    r_start: float  # first spiral radius (outer edge of the free zone)
    clear: float  # least distance of the outermost spiral point from the frame
    hub: float  # solid hub radius
    inset: float  # frame inset from the lattice cell


@dataclass(frozen=True)
class Web:
    """A web centre (hub, funnel mouth or cobweb cluster centre) and its nominal radius."""

    x: float
    y: float
    radius: float


@dataclass
class _Net:
    """Thread centre lines, spiral segments (drop carriers) and solid shapes of a web layout."""

    lines: list[np.ndarray]
    spiral: list[np.ndarray]
    solids: list[BaseGeometry]
    webs: list[Web]
    drops: list[ShapelyPolygon] = field(default_factory=list)


@dataclass(frozen=True)
class Silk:
    """The buffered black silk clipped to the inner area, with the parts the tests and meta need."""

    threads: BaseGeometry
    glints: list[ShapelyPolygon]  # white glint holes inside the large dew drops
    drops: list[ShapelyPolygon]  # dew drop disks inside the inner area
    webs: list[Web]  # web centres inside the inner area


def _geo(p: SpiderwebParams) -> _Geo:
    cell = p.silk_mm + p.min_gap_mm + CELL_MARGIN_MM
    pitch = PITCH_FACTOR[p.style] * cell
    primaries = SHEET_PRIMARIES if p.style == "sheet" else ORB_PRIMARIES
    r_start = max(FREE_ZONE_FACTOR * pitch, cell / (2 * math.sin(math.pi / primaries)))
    return _Geo(
        silk=p.silk_mm,
        cell=cell,
        pitch=pitch,
        split=SPLIT_FACTOR[p.style] * pitch,
        r_start=r_start,
        clear=OUTER_CLEAR_FACTOR * pitch,
        hub=HUB_FACTOR * p.silk_mm,
        inset=INSET_FACTOR * pitch,
    )


def _spiral_need(g: _Geo) -> float:
    """Least distance from a hub to its frame that holds ``MIN_TURNS`` spiral turns."""
    return g.r_start + MIN_TURNS * g.pitch + g.clear


def _offset_min_radius(g: _Geo) -> float:
    """Smallest offset orb radius whose frame holds the spiral."""
    return _spiral_need(g) / OFFSET_FIT


def _sheet_need(g: _Geo, web_mm: float) -> float:
    """Least distance from a funnel mouth to its cell edge that holds ``MIN_TURNS`` cross-thread rows."""
    collar = _mouth_radius(g, web_mm) + COLLAR_FACTOR * g.silk
    return max(g.r_start, collar) + MIN_TURNS * SHEET_STEP[1] * g.pitch + g.clear


def _mouth_radius(g: _Geo, web_mm: float) -> float:
    return max(MOUTH_SHARE * web_mm / 2, g.cell / 2)


def min_web_mm(p: SpiderwebParams) -> float:
    """Smallest ``web_mm`` whose (nominal, unjittered) webs hold ``MIN_TURNS`` spiral turns, cross-thread rows or a few knots."""
    g = _geo(p)
    if p.style in ("orb", "dewdrops"):
        return 2 * (g.inset + _spiral_need(g))
    if p.style == "offset_orbs":
        return 2 * _offset_min_radius(g)
    if p.style == "sheet":
        # the mouth grows with the web: solve web / 2 >= need(web) by fixed-point iteration
        web = 2 * _sheet_need(g, 0.0)
        for _ in range(20):
            web = 2 * _sheet_need(g, web)
        return web
    return 4 * NODE_FACTOR * g.cell


def _ray_lengths(origin: np.ndarray, angles: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Distance from ``origin`` along each angle to the closed polygon ``ring`` (inf if never hit)."""
    a, e = ring[:-1], ring[1:] - ring[:-1]
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    w = a - origin
    denom = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[None, :, 0] * e[None, :, 1] - w[None, :, 1] * e[None, :, 0]) / denom
        s = (w[None, :, 0] * d[:, None, 1] - w[None, :, 1] * d[:, None, 0]) / denom
    ok = (np.abs(denom) > 1e-12) & (t > 1e-9) & (s >= -1e-9) & (s <= 1 + 1e-9)
    return np.where(ok, t, np.inf).min(axis=1)


def _polar(origin: np.ndarray, angle: float, r: float) -> np.ndarray:
    return origin + r * np.array([math.cos(angle), math.sin(angle)])


def _sag(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A thread from ``a`` to ``b`` sagging downwards (+y) by ``SAG_SHARE`` of its chord."""
    chord = float(np.hypot(*(b - a)))
    control = (a + b) / 2 + np.array([0.0, 2 * SAG_SHARE * chord])
    s = np.linspace(0.0, 1.0, SAG_SAMPLES + 1)[:, None]
    return (1 - s) ** 2 * a + 2 * s * (1 - s) * control + s**2 * b


def _ring(poly: ShapelyPolygon) -> np.ndarray:
    return np.asarray(poly.exterior.coords)


def _orb(net: _Net, hub: np.ndarray, frame: ShapelyPolygon, g: _Geo, rng: np.random.Generator, primaries: int) -> None:
    """Radii, secondary radii, capture spiral, hub and frame of one orb web inside the convex ``frame``."""
    ring = _ring(frame)
    theta0 = rng.uniform(0, 2 * math.pi)
    spin = 1 if rng.random() < 0.5 else -1
    step = 2 * math.pi / primaries
    prim = theta0 + step * (np.arange(primaries) + rng.uniform(-RADIAL_JITTER, RADIAL_JITTER, primaries))
    angles, begins = list(prim), [0.0] * primaries

    def split(a1: float, a2: float, r_from: float) -> None:
        r_s = max(g.split / math.sin((a2 - a1) / 2), r_from, g.r_start)
        mid = (a1 + a2) / 2
        if r_s > _ray_lengths(hub, np.array([mid]), ring)[0] - g.clear:
            return
        angles.append(mid)
        begins.append(r_s)
        split(a1, mid, r_s)
        split(mid, a2, r_s)

    for k in range(primaries):
        split(prim[k], prim[(k + 1) % primaries] + (2 * math.pi if k == primaries - 1 else 0.0), 0.0)

    ang, beg = np.array(angles), np.array(begins)
    reach = _ray_lengths(hub, ang, ring)
    rel = ((ang - theta0) * spin) % (2 * math.pi)
    order = np.argsort(rel)
    first = np.full(ang.size, np.nan)  # where each radius meets its first spiral segment
    prev: tuple[int, float, np.ndarray] | None = None
    turn = 0
    while g.r_start + g.pitch * turn <= reach.max():
        for k in order:
            r = g.r_start + g.pitch * (turn + rel[k] / (2 * math.pi))
            if r < beg[k] - 1e-9:
                continue  # secondary radius not started yet: the spiral passes it by
            if r > reach[k] - g.clear:
                prev = None  # incomplete outer turn: the spiral turns back here
                continue
            pt = _polar(hub, ang[k], r)
            if prev is not None:
                net.spiral.append(_sag(prev[2], pt))
                for kk, rr in ((prev[0], prev[1]), (k, r)):
                    if np.isnan(first[kk]):
                        first[kk] = rr
            prev = (k, r, pt)
        turn += 1
    for k in range(ang.size):
        start = 0.0 if k < primaries else first[k]
        if not np.isnan(start):
            net.lines.append(np.array([_polar(hub, ang[k], start), _polar(hub, ang[k], reach[k])]))
    net.lines.append(ring)
    net.solids.append(Point(hub).buffer(g.hub, quad_segs=QUAD_SEGS))


def _lattice(p: SpiderwebParams, rng: np.random.Generator, ext: tuple[float, float, float, float]) -> np.ndarray:
    """Jittered hexagonal lattice of pitch ``web_mm`` with a seeded offset, covering ``ext``."""
    d = p.web_mm
    h = d * math.sqrt(3) / 2
    x0, y0, x1, y1 = ext
    ox, oy = rng.uniform(0, d), rng.uniform(0, h)
    pts = []
    for j in range(math.floor((y0 - oy) / h) - 1, math.ceil((y1 - oy) / h) + 2):
        shift = ox + (j % 2) * d / 2
        for i in range(math.floor((x0 - shift) / d) - 1, math.ceil((x1 - shift) / d) + 2):
            pts.append((shift + i * d, oy + j * h))
    sites = np.array(pts)
    r = LATTICE_JITTER * d * np.sqrt(rng.random(len(sites)))
    phi = rng.uniform(0, 2 * math.pi, len(sites))
    sites += np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1)
    inside = (sites[:, 0] >= x0) & (sites[:, 0] <= x1) & (sites[:, 1] >= y0) & (sites[:, 1] <= y1)
    return sites[inside]


def _extended(p: SpiderwebParams, inner: ShapelyPolygon) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = inner.bounds
    m = EXTEND_SHARE * p.web_mm
    return x0 - m, y0 - m, x1 + m, y1 + m


def _cells(p: SpiderwebParams, rng: np.random.Generator, inner: ShapelyPolygon) -> tuple[np.ndarray, list[ShapelyPolygon]]:
    """Lattice sites and their Voronoi cells, kept where a cell reaches into the inner area."""
    ext = _extended(p, inner)
    sites = _lattice(p, rng, ext)
    box = shapely.box(*ext)
    cells = shapely.intersection(
        shapely.get_parts(shapely.voronoi_polygons(MultiPoint(sites), extend_to=box, ordered=True)), box
    )
    keep = shapely.intersects(cells, inner)
    return sites[keep], list(cells[keep])


def _orb_lattice(p: SpiderwebParams, g: _Geo, rng: np.random.Generator, inner: ShapelyPolygon) -> _Net:
    net = _Net([], [], [], [])
    sites, cells = _cells(p, rng, inner)
    for site, cell in zip(sites, cells, strict=True):
        hub = np.asarray(site)
        frame = cell.buffer(-g.inset, join_style="mitre")
        net.webs.append(Web(float(hub[0]), float(hub[1]), p.web_mm / 2))
        if not isinstance(frame, ShapelyPolygon) or not frame.contains(Point(hub).buffer(g.r_start + g.pitch)):
            net.lines.append(_ring(cell))  # degenerate cell (lattice margin): just its outline
            continue
        _orb(net, hub, frame, g, rng, ORB_PRIMARIES)
        corners = _ring(cell)[:-1]
        towards = np.arctan2(corners[:, 1] - hub[1], corners[:, 0] - hub[0])
        enter = _ray_lengths(hub, towards, _ring(frame))
        for corner, angle, r in zip(corners, towards, enter, strict=True):
            if np.hypot(*(corner - hub)) > r + 1e-6:
                net.lines.append(np.array([corner, _polar(hub, angle, r)]))
    return net


def _pack(p: SpiderwebParams, g: _Geo, rng: np.random.Generator, inner: ShapelyPolygon) -> list[tuple[float, float, float]]:
    """Random packing of orb circles ``(x, y, r)``, largest first, reaching a little past the inner edge."""
    r_max = p.web_mm / 2
    r_min = min(r_max, max(OFFSET_MIN_SHARE * r_max, _offset_min_radius(g)))
    gap = OFFSET_GAP_FACTOR * g.pitch
    x0, y0, x1, y1 = inner.bounds
    placed = np.empty((0, 3))
    size = r_max
    while True:
        fails = 0
        while fails < OFFSET_TRIES:
            r = size * rng.uniform(OFFSET_SHRINK, 1.0) if size > r_min else r_min
            r = max(r, r_min)
            m = OFFSET_OVERHANG * r
            x, y = rng.uniform(x0 - m, x1 + m), rng.uniform(y0 - m, y1 + m)
            if placed.size and np.any(np.hypot(placed[:, 0] - x, placed[:, 1] - y) < placed[:, 2] + r + gap):
                fails += 1
                continue
            placed = np.vstack([placed, [x, y, r]])
            fails = 0
        if size <= r_min:
            break
        size = max(size * OFFSET_SHRINK, r_min)
    return [tuple(map(float, row)) for row in placed]


def _offset_orbs(p: SpiderwebParams, g: _Geo, rng: np.random.Generator, inner: ShapelyPolygon) -> _Net:
    net = _Net([], [], [], [])
    orbs = _pack(p, g, rng, inner)
    frames: list[ShapelyPolygon] = []
    for x, y, r in orbs:
        sides = int(rng.integers(*OFFSET_SIDES))
        turn = rng.uniform(0, 2 * math.pi)
        a = turn + 2 * math.pi * np.arange(sides) / sides
        radii = r * (1 - OFFSET_FRAME_JITTER * rng.random(sides))
        frame = MultiPoint(np.stack([x + radii * np.cos(a), y + radii * np.sin(a)], axis=1)).convex_hull
        shift_r, shift_a = OFFSET_HUB_SHIFT * r * rng.random(), rng.uniform(0, 2 * math.pi)
        hub = np.array([x + shift_r * math.cos(shift_a), y + shift_r * math.sin(shift_a)])
        if frame.exterior.distance(Point(hub)) < _spiral_need(g):
            sides = OFFSET_SIDES[1] - 1
            a = turn + 2 * math.pi * np.arange(sides) / sides
            frame = ShapelyPolygon(np.stack([x + r * np.cos(a), y + r * np.sin(a)], axis=1))
            hub = np.array([x, y])
        frames.append(frame)
        net.webs.append(Web(x, y, r))
        _orb(net, hub, frame, g, rng, int(rng.integers(6, 11)))
    _anchor_orbs(net, orbs, frames, inner, p.web_mm)
    return net


def _anchor_orbs(
    net: _Net, orbs: list[tuple[float, float, float]], frames: list[ShapelyPolygon], inner: ShapelyPolygon, web_mm: float
) -> None:
    """Anchor threads between neighbouring orbs' frame corners and from edge orbs to the frame."""
    n = len(orbs)
    centres = np.array([(x, y) for x, y, _ in orbs])
    corners = [_ring(f)[:-1] for f in frames]
    parent = list(range(n + 1))  # node n is the sheet frame

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        parent[find(i)] = find(j)

    boundary = inner.boundary
    x0, y0, x1, y1 = inner.bounds
    for i, f in enumerate(frames):
        if not inner.contains(f):
            union(i, n)  # cut by the inner edge: already tied to the frame
        elif boundary.distance(f) < OFFSET_FRAME_REACH * web_mm:
            c = corners[i]
            # corner nearest to the closest inner edge, anchored straight out to it
            dist = np.stack([c[:, 0] - x0, x1 - c[:, 0], c[:, 1] - y0, y1 - c[:, 1]], axis=1)
            k, side = np.unravel_index(np.argmin(dist), dist.shape)
            end = c[k].copy()
            end[side // 2] = (x0, x1, y0, y1)[side] + (-1, 1, -1, 1)[side]
            net.lines.append(np.array([c[k], end]))
            union(i, n)
    if n < 2:
        return
    edges = shapely.get_parts(shapely.delaunay_triangles(MultiPoint(centres), only_edges=True))
    index = {(round(x, 6), round(y, 6)): i for i, (x, y) in enumerate(centres)}
    pairs = []
    for e in edges:
        (ax, ay), (bx, by) = shapely.get_coordinates(e)
        i, j = index[(round(ax, 6), round(ay, 6))], index[(round(bx, 6), round(by, 6))]
        a = corners[i][np.argmin(np.hypot(*(corners[i] - centres[j]).T))]
        b = corners[j][np.argmin(np.hypot(*(corners[j] - centres[i]).T))]
        pairs.append((float(np.hypot(*(a - b))), i, j, a, b))
    others = shapely.STRtree(frames)
    rejected = []
    for length, i, j, a, b in sorted(pairs, key=lambda t: t[0]):
        line = shapely.LineString([a, b])
        hit = [k for k in others.query(line, predicate="crosses") if k not in (i, j)]
        if hit:
            rejected.append((length, i, j, a, b))
            continue
        net.lines.append(np.array([a, b]))
        union(i, j)
    for _length, i, j, a, b in rejected:  # tie any orb group still floating, shortest first
        if find(i) != find(j) and (find(i) != find(n) or find(j) != find(n)):
            net.lines.append(np.array([a, b]))
            union(i, j)


def _dewdrops(net: _Net, p: SpiderwebParams, g: _Geo, rng: np.random.Generator) -> list[ShapelyPolygon]:
    """Black drops on spiral segments clear of all other threads; returns the glint holes of large drops.

    A segment chosen for a large drop takes a small one where the large one does not fit.
    """
    small = g.silk
    glint = p.min_gap_mm / 2 + GLINT_RADIUS_MARGIN_MM
    large = glint + p.min_feature_mm + GLINT_WALL_MARGIN_MM + GLINT_OFFSET_MM
    geoms = [shapely.LineString(c) for c in net.lines] + [shapely.LineString(c) for c in net.spiral]
    tree = shapely.STRtree(geoms)
    offset = len(net.lines)
    drops = np.empty((0, 3))
    glints = []

    def fits(c: Point, r: float, own: int) -> bool:
        need = r + g.silk / 2 + p.min_gap_mm + DEW_MARGIN_MM
        if any(k != own for k in tree.query(c.buffer(need, quad_segs=QUAD_SEGS), predicate="intersects")):
            return False
        apart = drops[:, 2] + r + p.min_gap_mm + DEW_MARGIN_MM
        return bool(np.all(np.hypot(drops[:, 0] - c.x, drops[:, 1] - c.y) >= apart))

    def spot(own: int, sizes: tuple[float, ...]) -> tuple[Point, float] | None:
        for r in sizes:  # the larger size gets all its tries first
            for _ in range(DEW_TRIES):
                c = geoms[own].interpolate(rng.uniform(*DEW_SPAN), normalized=True)
                if fits(c, r, own):
                    return c, r
        return None

    for s in range(len(net.spiral)):
        if rng.random() >= DEW_SHARE:
            continue
        sizes = (large, small) if rng.random() < DEW_GLINT_SHARE else (small,)
        found = spot(offset + s, sizes)
        if found is None:
            continue
        c, r = found
        drops = np.vstack([drops, [c.x, c.y, r]])
        disk = c.buffer(r, quad_segs=BEAD_QUAD_SEGS)
        net.solids.append(disk)
        net.drops.append(disk)
        if r == large:
            shift = GLINT_OFFSET_MM / math.sqrt(2)
            glints.append(Point(c.x - shift, c.y - shift).buffer(glint, quad_segs=BEAD_QUAD_SEGS))
    return glints


def _sheet(p: SpiderwebParams, g: _Geo, rng: np.random.Generator, inner: ShapelyPolygon) -> _Net:
    net = _Net([], [], [], [])
    sites, cells = _cells(p, rng, inner)
    mouth = _mouth_radius(g, p.web_mm)
    collar = mouth + COLLAR_FACTOR * g.silk
    lo_step, hi_step = SHEET_STEP[0] * g.pitch, SHEET_STEP[1] * g.pitch
    skew = SHEET_SKEW * g.pitch
    for site, cell in zip(sites, cells, strict=True):
        hub = np.asarray(site)
        ring = _ring(cell)
        net.lines.append(ring)
        net.webs.append(Web(float(hub[0]), float(hub[1]), p.web_mm / 2))
        net.solids.append(Point(hub).buffer(collar, quad_segs=QUAD_SEGS).difference(Point(hub).buffer(mouth, quad_segs=QUAD_SEGS)))
        theta0 = rng.uniform(0, 2 * math.pi)
        step = 2 * math.pi / SHEET_PRIMARIES
        prim = theta0 + step * (np.arange(SHEET_PRIMARIES) + rng.uniform(-RADIAL_JITTER, RADIAL_JITTER, SHEET_PRIMARIES))
        reach = _ray_lengths(hub, prim, ring)
        for a, r in zip(prim, reach, strict=True):
            net.lines.append(np.array([_polar(hub, a, collar - g.silk), _polar(hub, a, r)]))

        def gap(a1: float, a2: float, l1: float, l2: float, r_lo: float) -> None:
            half = (a2 - a1) / 2
            mid = (a1 + a2) / 2
            lm = _ray_lengths(hub, np.array([mid]), ring)[0]
            limit = min(l1, l2) - g.clear
            r_s = g.split / math.sin(half)
            splits = r_s >= r_lo + lo_step and r_s <= min(limit, lm - g.clear)
            top = r_s - lo_step if splits else limit
            r = max(r_lo, g.cell / (2 * math.sin(half))) + rng.uniform(0, lo_step / 2)
            while r <= top:
                d1, d2 = rng.uniform(-skew, skew, 2)
                net.lines.append(np.array([_polar(hub, a1, r + d1), _polar(hub, a2, r + d2)]))
                r += rng.uniform(lo_step, hi_step)
            if splits:
                net.lines.append(np.array([_polar(hub, a1, r_s), _polar(hub, a2, r_s)]))
                net.lines.append(np.array([_polar(hub, mid, r_s), _polar(hub, mid, lm)]))
                gap(a1, mid, l1, lm, r_s + lo_step)
                gap(mid, a2, lm, l2, r_s + lo_step)

        for k in range(SHEET_PRIMARIES):
            a2 = prim[(k + 1) % SHEET_PRIMARIES] + (2 * math.pi if k == SHEET_PRIMARIES - 1 else 0.0)
            gap(prim[k], a2, reach[k], reach[(k + 1) % SHEET_PRIMARIES], collar)
    return net


def _crossing_angle_ok(seg: np.ndarray, segs: np.ndarray, min_angle: float) -> bool:
    """False if ``seg`` crosses any of ``segs`` (M, 2, 2) at less than ``min_angle`` radians."""
    if not len(segs):
        return True
    p, r = seg[0], seg[1] - seg[0]
    q, s = segs[:, 0], segs[:, 1] - segs[:, 0]
    denom = r[0] * s[:, 1] - r[1] * s[:, 0]
    w = q - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[:, 0] * s[:, 1] - w[:, 1] * s[:, 0]) / denom
        u = (w[:, 0] * r[1] - w[:, 1] * r[0]) / denom
    eps = 1e-6
    crossing = (np.abs(denom) > 1e-12) & (t > eps) & (t < 1 - eps) & (u > eps) & (u < 1 - eps)
    sin = np.abs(denom) / (np.hypot(*r) * np.hypot(s[:, 0], s[:, 1]))
    parallel_overlap = (np.abs(denom) <= 1e-12) & (np.abs(w[:, 0] * r[1] - w[:, 1] * r[0]) < 1e-9)
    return not (np.any(crossing & (sin < math.sin(min_angle))) or np.any(parallel_overlap))


def _tangled(p: SpiderwebParams, g: _Geo, rng: np.random.Generator, inner: ShapelyPolygon) -> _Net:
    net = _Net([], [], [], [])
    ext = _extended(p, inner)
    centres = _lattice(p, rng, ext)
    keep = shapely.intersects(shapely.buffer(shapely.points(centres), CLUSTER_SHARE * p.web_mm), inner)
    centres = centres[keep]
    spacing = max(NODE_SHARE * p.web_mm, NODE_FACTOR * g.cell)
    radius = CLUSTER_SHARE * p.web_mm
    nodes: list[np.ndarray] = []
    cluster_of: list[int] = []
    expected = max(3, round(math.pi * radius**2 / (2 * spacing**2)))
    for c, centre in enumerate(centres):
        placed = 0
        for _ in range(NODE_TRIES * expected):
            rr, aa = radius * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
            pt = _polar(centre, aa, rr)
            if nodes and np.min(np.hypot(*(np.array(nodes) - pt).T)) < spacing:
                continue
            nodes.append(pt)
            cluster_of.append(c)
            placed += 1
            if placed >= expected:
                break
    pts = np.array(nodes)
    owner = np.array(cluster_of)
    min_angle = math.radians(MIN_ANGLE_DEG)
    directions: list[list[float]] = [[] for _ in pts]
    segs: list[np.ndarray] = []

    def angle_free(i: int, j: int) -> bool:
        for a, b in ((i, j), (j, i)):
            d = math.atan2(*(pts[b] - pts[a])[::-1])
            if any(abs((d - e + math.pi) % (2 * math.pi) - math.pi) < min_angle for e in directions[a]):
                return False
        return True

    def add(i: int, j: int, *, forced: bool = False) -> bool:
        seg = np.array([pts[i], pts[j]])
        if not forced and not (angle_free(i, j) and _crossing_angle_ok(seg, np.array(segs).reshape(-1, 2, 2), min_angle)):
            return False
        segs.append(seg)
        directions[i].append(math.atan2(*(pts[j] - pts[i])[::-1]))
        directions[j].append(math.atan2(*(pts[i] - pts[j])[::-1]))
        return True

    reach = TANGLE_REACH * spacing
    for c in range(len(centres)):
        members = np.flatnonzero(owner == c)
        if members.size < 2:
            continue
        # spanning tree (Prim) keeps each cluster in one piece
        sub = pts[members]
        dist = np.hypot(sub[:, None, 0] - sub[None, :, 0], sub[:, None, 1] - sub[None, :, 1])
        inside = [0]
        best = dist[0].copy()
        link = np.zeros(members.size, dtype=int)
        best[0] = np.inf
        for _ in range(members.size - 1):
            k = int(np.argmin(best))
            add(members[link[k]], members[k], forced=True)
            inside.append(k)
            best[k] = np.inf
            closer = dist[k] < best
            closer[inside] = False
            best[closer] = dist[k][closer]
            link[closer] = k
        for a in range(members.size):
            near = np.flatnonzero((dist[a] > 0) & (dist[a] <= reach))
            for b in rng.permutation(near)[: int(rng.integers(*TANGLE_DEGREE))]:
                add(members[a], members[b])
    # scaffold threads between neighbouring clusters
    if len(centres) >= 2:
        edges = shapely.get_parts(shapely.delaunay_triangles(MultiPoint(centres), only_edges=True))
        index = {(round(x, 6), round(y, 6)): i for i, (x, y) in enumerate(centres)}
        for e in edges:
            (ax, ay), (bx, by) = shapely.get_coordinates(e)
            ca, cb = index[(round(ax, 6), round(ay, 6))], index[(round(bx, 6), round(by, 6))]
            ma, mb = np.flatnonzero(owner == ca), np.flatnonzero(owner == cb)
            if not ma.size or not mb.size:
                continue
            dist = np.hypot(pts[ma][:, None, 0] - pts[mb][None, :, 0], pts[ma][:, None, 1] - pts[mb][None, :, 1])
            order = np.argsort(dist, axis=None)
            done = 0
            for flat in order:
                i, j = np.unravel_index(flat, dist.shape)
                if add(ma[i], mb[j], forced=done == 0):
                    done += 1
                if done >= SCAFFOLD_THREADS:
                    break
    net.lines.extend(segs)
    net.webs.extend(Web(float(x), float(y), radius) for x, y in centres)
    return net


def silk(p: SpiderwebParams) -> Silk:
    """The black silk of ``p`` clipped to the inner area, its dew-drop glint holes and web centres."""
    g = _geo(p)
    rng = np.random.default_rng(p.seed)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    if p.style == "tangled":
        net = _tangled(p, g, rng, inner)
    elif p.style == "sheet":
        net = _sheet(p, g, rng, inner)
    elif p.style == "offset_orbs":
        net = _offset_orbs(p, g, rng, inner)
    else:
        net = _orb_lattice(p, g, rng, inner)
    glints = _dewdrops(net, p, g, rng) if p.style == "dewdrops" else []
    lines = shapely.multilinestrings([shapely.LineString(c) for c in net.lines + net.spiral])
    threads = shapely.union_all([lines.buffer(g.silk / 2 + SILK_MARGIN_MM, quad_segs=QUAD_SEGS), *net.solids])
    webs = [w for w in net.webs if inner.contains(Point(w.x, w.y))]
    return Silk(
        threads.intersection(inner),
        [gl for gl in glints if inner.contains(gl)],
        [d for d in net.drops if inner.intersects(d)],
        webs,
    )


def _validate(p: SpiderwebParams) -> None:
    if p.silk_mm < p.min_feature_mm:
        raise ValueError(f"silk_mm {p.silk_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use silk_mm >= {p.min_feature_mm:g}")
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    short = min(x1 - x0, y1 - y0)
    smallest = min_web_mm(p)
    if p.web_mm < smallest:
        raise ValueError(
            f"web_mm {p.web_mm:g} is too small for {p.style} webs of {p.silk_mm:g} mm silk with a"
            f" {p.min_gap_mm:g} mm min gap: each web must hold {MIN_TURNS} spiral turns or rows of threads"
            f" spaced {_geo(p).pitch:.2f} mm apart around its hub; use web_mm >= {math.ceil(smallest):g} or a thinner silk_mm"
        )
    if p.web_mm > short:
        raise ValueError(
            f"web_mm {p.web_mm:g} exceeds the {short:g} mm short side of the inner area, so the webs would not"
            f" repeat across the sheet; use web_mm <= {math.floor(short):g}"
        )


def generate(params: SpiderwebParams) -> Pattern:
    """Build the spider webs ``params.style``; raises ``ValueError`` if the rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    s = silk(p)
    glints = s.glints
    holes = strokes_to_holes(s.threads, inner, radius_mm=fillet_radius(CORNER_MM, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    holes += [coords(gl) for gl in glints]
    white = sum(ShapelyPolygon(h).area for h in holes)
    material = 1 - white / inner.area
    if not COVERAGE_RANGE[0] <= material <= COVERAGE_RANGE[1]:
        raise ValueError(
            f"{p.style} webs leave {material:.0%} material, outside {COVERAGE_RANGE}; use a larger web_mm,"
            f" a thinner silk_mm or another seed"
        )
    meta: dict[str, object] = {
        "style": p.style,
        "web_mm": round(p.web_mm, 4),
        "silk_mm": round(p.silk_mm, 4),
        "seed": p.seed,
        "pitch_mm": round(_geo(p).pitch, 4),
        "webs": len(s.webs),
        "drops": len(s.drops),
        "glints": len(glints),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "spiderweb", meta)
