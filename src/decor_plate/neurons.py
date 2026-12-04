"""Neurons and brain: nerve-cell networks, cortex layers, cerebellar fans, brain folds and fibre tracts.

Black is nervous tissue drawn as strokes and filled cell bodies; white is cut.  ``tissue`` picks
the picture (generic textbook histology, no specific illustration is reproduced):

* ``network`` - a culture of scattered neurons (https://en.wikipedia.org/wiki/Neuron): wobbly round
  somas dart-thrown at about ``scale_mm`` apart, each with four to six primary dendrites that fork
  twice as tapering, gently wandering random walks, and long curved axons along the edges of the
  relative neighbourhood graph of the somas (G. Toussaint, "The relative neighbourhood graph of a
  finite planar set", Pattern Recognition 12, 1980;
  https://en.wikipedia.org/wiki/Relative_neighborhood_graph), which contains the minimum spanning
  tree, so the axons join every soma to its neighbours in one network;
* ``pyramidal`` - layered cortex (https://en.wikipedia.org/wiki/Pyramidal_cell): rows of
  triangular somas, apex up, each with a long apical dendrite climbing to a forked tuft and
  sprouting oblique branches, forked basal dendrites from the base corners and a thin axon running
  down; wavy horizontal fibres between the rows mark the cortical layers
  (https://en.wikipedia.org/wiki/Cerebral_cortex#Layers);
* ``purkinje`` - cerebellar Purkinje cells (https://en.wikipedia.org/wiki/Purkinje_cell) in rows: a
  flask-shaped soma and a short trunk under a flat, fan-shaped dendritic tree grown by open space
  colonisation (A. Runions, B. Lane, P. Prusinkiewicz, "Modeling trees with a space colonization
  algorithm", Eurographics Workshop on Natural Phenomena, 2007) towards attractors on a jittered
  hexagonal lattice inside the fan's sector; each attractor belongs to the nearest cell whose
  sector holds it, so neighbouring fans tile the row, and branch widths follow the pipe model; a
  horizontal "parallel fibre" (https://en.wikipedia.org/wiki/Parallel_fiber) under each row picks
  up the axons;
* ``gyri`` - the folded brain surface (https://en.wikipedia.org/wiki/Gyrus), not an anatomical
  outline: a young (still disordered, tortuous) labyrinth of the Swift-Hohenberg equation
  (https://en.wikipedia.org/wiki/Swift%E2%80%93Hohenberg_equation) integrated semi-implicitly in
  Fourier space on a torus the size of the inner rectangle, so it is periodic over the sheet.  Its
  stripes are about ``GYRUS_SHARE * scale_mm`` apart; the white sulci are bands of constant width
  ``SULCUS_FACTOR * line_mm`` around the medial lines of the negative stripes (where the distance
  to the positive phase creases), branching where stripes meet, and the black gyri are the rest;
* ``connectome`` - diffusion tractography (https://en.wikipedia.org/wiki/Tractography): fibres
  traced as streamlines of a smooth random direction field with the evenly-spaced-streamline
  algorithm of B. Jobard and W. Lefer ("Creating evenly-spaced streamlines of arbitrary density",
  Visualization in Scientific Computing, 1997), with a separation that a second smooth field
  varies from dense bundles to sparse fringes.  A fibre that runs into another one merges into it
  along a tangent Bezier curve, so the fibres form flowing, joined bundles.

All five tissues cover the whole sheet: the cells, rows, labyrinth and field extend past the frame
and are clipped by it, as rule 4.4 asks; none is a single centred motif.

From drawing to stencil: the black primitives are drawn with round joins and caps (one extra
pixel wide) on the ``fieldholes`` raster over the inner rectangle, padded with the frame (the gyri
sulci are rasterised directly).  As in the metaballs pattern the white is opened with a disk of
min_gap / 2 (for gyri the black too, with a disk of min_feature / 2, as converging sulci can pinch a
gyrus, and a black neck where a sulcus end comes close to another sulcus is bridged, see
``_bridge_necks``), every black component is joined to the frame by the bridges of a minimum
spanning tree and the white is opened again (only turning white into black); the white regions are
vectorised (exteriors only), clipped to the inner rectangle, opened with a disk of radius >= min_gap / 2, and
holes closer than min_feature across a black junction are trimmed, larger first.

Why the contest rules hold:

* feature width: every stroke is at least ``line_mm >= min_feature`` wide, somas are wider, the
  gyri are opened, the bridges are min_feature plus a margin wide, and the white openings only add
  black;
* gap width and separation: the holes are opened with a disk of radius >= min_gap / 2 and trimmed
  to stay >= min_feature apart;
* connectivity: the black is one raster component before vectorising and only hole exteriors are
  kept, so the holes are simply connected and the material is one region with the frame;
* coverage: the material fraction is checked against ``COVERAGE_RANGE`` (``ValueError`` otherwise).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal, NamedTuple, get_args

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import (
    RASTER_MM,
    join_black,
    opening,
    radius_px,
    regions,
    separate_holes,
)
from decor_plate.geometry import (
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

Tissue = Literal["network", "pyramidal", "purkinje", "gyri", "connectome"]
TISSUES: tuple[str, ...] = get_args(Tissue)
Bounds = tuple[float, float, float, float]
Point = tuple[float, float]
Stored = tuple[float, float, int, int]
"""A fibre point in the proximity hash: ``(x, y, fibre index or -1 for the fibre being traced, point index)``."""
Hash = dict[tuple[int, int], list[Stored]]

MIN_SCALE_FACTOR = 6.0
"""Least ``scale_mm`` in ``line_mm + min_gap`` (smaller cells clog into solid black)."""

STEP_MM = 0.8
"""Length of one step of a dendrite or axon walk."""

WIGGLE = 0.06
"""Standard deviation of a walk's turn per square-root millimetre, in radians."""

TAPER = 0.8
"""Width ratio from one dendrite level to the next (never below ``line_mm``)."""

EXTEND_SHARE = 0.6
"""Cells are laid out over the inner rectangle grown by this share of ``scale_mm``, then clipped."""

# --- network ----------------------------------------------------------------------------------

SOMA_SPACING = 0.85
"""Least distance between network somas in ``scale_mm``."""

DARTS = 30
"""Candidate somas thrown per soma that fits at the dart spacing."""

SOMA_RADIUS = (0.1, 0.13)
"""Range of network soma radii in ``scale_mm``."""

DENDRITE_LENGTH = (0.15, 0.21)
"""Range of primary dendrite lengths in ``scale_mm``."""

DENDRITE_DECAY = 0.72
"""Length ratio from one dendrite level to the next."""

AXON_BEND = 0.12
"""Standard deviation of the sideways offset of an axon's Bezier control points, in its length."""

# --- pyramidal --------------------------------------------------------------------------------

LAYER_PITCH = 1.2
"""Row pitch of the cortex layers in ``scale_mm``."""

PYRAMID_SPACING = 0.75
"""Spacing of the pyramidal cells along a row in ``scale_mm``."""

# --- purkinje ---------------------------------------------------------------------------------

PURKINJE_PITCH = 0.95
"""Row pitch of the Purkinje cells in ``scale_mm``."""

PURKINJE_SPACING = 1.1
"""Spacing of the Purkinje cells along a row in ``scale_mm``."""

FAN_REACH = 0.8
"""Fan radius (trunk top to rim) in row pitches."""

FAN_HALF_ANGLE = (70.0, 80.0)
"""Range of the fan's half opening angle in degrees."""

TRUNK_SHARE = 0.1
"""Length of the bare trunk between soma and fan in fan radii."""

ATTRACTOR_SPACING = 1.25
"""Spacing of the space-colonisation attractors in ``line_mm + min_gap``; sets the branch spacing."""

KILL_SHARE = 0.6
"""An attractor is reached (and removed) within this share of the attractor spacing."""

GROW_MM = 1.0
"""Length of one space-colonisation growth step."""

DUPLICATE_SHARE = 0.5
"""A grown node closer than this share of a step to an existing node is a duplicate."""

MAX_GROW_STEPS = 400

PIPE_EXPONENT = 3.0
"""Pipe model: a branch's width ** n is the sum over the tips it carries."""

MAX_WIDTH_FACTOR = 2.2
"""Widest fan branch (the trunk) in ``line_mm``."""

SMOOTH_PASSES = 2
"""Moving-average passes smoothing the jagged colonisation branches."""

# --- gyri -------------------------------------------------------------------------------------

GYRUS_SHARE = 0.3
"""Labyrinth stripe period (gyrus plus sulcus) in ``scale_mm``."""

SULCUS_FACTOR = 1.4
"""White sulcus width in ``line_mm``."""

SH_POINTS = 8
"""Swift-Hohenberg grid points per stripe period."""

SH_EPSILON = 0.3
"""Swift-Hohenberg control parameter (distance above onset)."""

SH_DT = 0.5
SH_STEPS = 50

MEDIAL_SLOPE = 0.75
"""Distance-gradient magnitude below which a pixel lies on the medial line of a negative stripe."""

MEDIAL_DEPTH_PX = 3
"""Least distance (pixels) of a medial pixel from the positive phase; drops creases at contour pixel steps."""

# --- connectome -------------------------------------------------------------------------------

FIELD_GRID_MM = 2.0
"""Grid spacing of the direction and density fields."""

ANGLE_SIGMA = 0.5
"""Smoothing of the direction noise in ``scale_mm``."""

TWIST_RAD = 1.2
"""Standard deviation of the fibre direction around the field's mean heading."""

DENSITY_SIGMA = 0.4
"""Smoothing of the bundle density noise in ``scale_mm``."""

SPARSE = 1.5
"""Fibre separation grows from ``dmin`` in bundle cores to ``dmin * (1 + SPARSE)`` in fringes."""

SEPARATION_MARGIN_MM = 0.4
"""Least fibre separation beyond ``line_mm + min_gap``."""

TEST_SHARE = 0.55
"""A fibre stops (and merges) closer than this share of the local separation to another one."""

TRACE_MM = 0.5
"""Integration step of a fibre."""

KEEP_EVERY = 2
"""Every this many fibre points are stored in the proximity hash."""

SELF_WINDOW_MM = 6.0
"""Arc length of a fibre's own recent points exempt from its proximity test."""

MERGE_REACH = 1.5
"""A merging fibre meets the other one this many test distances downstream."""

SEED_STRIDE_MM = 3.0
"""Arc length between side seeds along an accepted fibre."""

MIN_FIBRE_SHARE = 0.25
"""Fibres shorter than this share of ``scale_mm`` are dropped."""

MAX_TRACE_STEPS = 6000


@dataclass(frozen=True)
class NeuronsParams:
    tissue: Tissue = "network"  # network | pyramidal | purkinje | gyri (brain folds) | connectome (fibre tracts)
    scale_mm: float = 40.0  # neuron spacing / layer pitch; gyri stripe period and fibre field size follow it
    line_mm: float = 1.6  # thinnest black stroke (dendrite tip, axon, fibre); gyri sulci are 1.4x this, white
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


class Stroke(NamedTuple):
    """A polyline ``points`` (n, 2) in mm with a stroke width per vertex ``widths`` (n,)."""

    points: np.ndarray
    widths: np.ndarray


@dataclass
class Neuron:
    """One cell: the filled ``soma`` outline (n, 2), its ``dendrites`` and its ``axons``."""

    soma: np.ndarray
    dendrites: list[Stroke]
    axons: list[Stroke]


@dataclass
class Sketch:
    """Black primitives in mm: cells and free ``fibres`` (axon links, layer lines, tracts)."""

    neurons: list[Neuron]
    fibres: list[Stroke]


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def sulcus_mm(p: NeuronsParams) -> float:
    return SULCUS_FACTOR * p.line_mm


def _validate(p: NeuronsParams) -> None:
    if p.tissue not in TISSUES:
        raise ValueError(f"unknown tissue {p.tissue!r}; use one of {', '.join(TISSUES)}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is below min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    least = MIN_SCALE_FACTOR * (p.line_mm + p.min_gap_mm)
    if p.scale_mm < least:
        raise ValueError(
            f"scale_mm {p.scale_mm:g} packs {p.line_mm:g} mm strokes too tightly to leave {p.min_gap_mm:g} mm gaps;"
            f" use scale_mm >= {_round_up(least):g}"
        )
    widest = 2 * radius_px(p.min_gap_mm) * RASTER_MM
    if p.tissue == "gyri" and sulcus_mm(p) < widest:
        raise ValueError(
            f"gyri sulci of {sulcus_mm(p):g} mm ({SULCUS_FACTOR:g} x line_mm) are narrower than min_gap"
            f" {p.min_gap_mm:g} mm plus margin; use line_mm >= {_round_up(widest / SULCUS_FACTOR):g}"
        )
    inner_bounds(p.width_mm, p.height_mm, p.frame_mm)


# ================================================================================================
# Shared drawing primitives (mm, y down)
# ================================================================================================


def _grown(bounds: Bounds, margin: float) -> Bounds:
    x0, y0, x1, y1 = bounds
    return x0 - margin, y0 - margin, x1 + margin, y1 + margin


def _walk(rng: np.random.Generator, start: np.ndarray, angle: float, length: float) -> tuple[np.ndarray, float]:
    """A gently wandering path of ``length`` from ``start`` heading ``angle``; returns it and its end heading."""
    n = max(2, math.ceil(length / STEP_MM))
    step = length / n
    angles = angle + np.cumsum(rng.normal(0.0, WIGGLE * math.sqrt(step), n))
    moves = step * np.column_stack([np.cos(angles), np.sin(angles)])
    return np.vstack([start, start + np.cumsum(moves, axis=0)]), float(angles[-1])


def _tapered(points: np.ndarray, w0: float, w1: float) -> Stroke:
    return Stroke(points, np.linspace(w0, w1, len(points)))


def _tree(
    rng: np.random.Generator,
    out: list[Stroke],
    start: np.ndarray,
    angle: float,
    length: float,
    depth: int,
    width: float,
    line: float,
    spread: float,
) -> None:
    """A dendrite forking in two ``depth`` times, ``spread`` radians to either side at each fork."""
    points, end = _walk(rng, start, angle, length)
    tip = max(line, width * TAPER)
    out.append(_tapered(points, width, tip))
    if depth > 0:
        for sign in (-1.0, 1.0):
            turn = end + sign * spread * rng.uniform(0.7, 1.3)
            child = length * DENDRITE_DECAY * rng.uniform(0.85, 1.15)
            _tree(rng, out, points[-1], turn, child, depth - 1, tip, line, spread)


def _blob(rng: np.random.Generator, centre: np.ndarray, radius: float) -> np.ndarray:
    """A wobbly round soma outline: low harmonics on a circle."""
    t = np.linspace(0.0, 2 * math.pi, 48, endpoint=False)
    r = radius * (
        1
        + rng.uniform(0.0, 0.15) * np.cos(2 * (t - rng.uniform(0, math.pi)))
        + rng.uniform(0.0, 0.1) * np.cos(3 * (t - rng.uniform(0, math.pi)))
    )
    return centre + np.column_stack([r * np.cos(t), r * np.sin(t)])


def _bezier(points: np.ndarray, step: float = STEP_MM) -> np.ndarray:
    """Cubic Bezier through control ``points`` (4, 2), sampled about every ``step`` mm."""
    chord = float(np.linalg.norm(points[3] - points[0]))
    t = np.linspace(0.0, 1.0, max(2, math.ceil(chord / step) + 1))[:, None]
    p0, p1, p2, p3 = points
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def _darts(rng: np.random.Generator, bounds: Bounds, spacing: float) -> np.ndarray:
    """Dart throwing: uniform candidates kept when at least ``spacing`` from every kept point."""
    x0, y0, x1, y1 = bounds
    cell = spacing / math.sqrt(2)
    grid: dict[tuple[int, int], np.ndarray] = {}
    count = math.ceil(DARTS * (x1 - x0) * (y1 - y0) / spacing**2)
    for q in np.column_stack([rng.uniform(x0, x1, count), rng.uniform(y0, y1, count)]):
        i, j = int((q[0] - x0) // cell), int((q[1] - y0) // cell)
        near = (grid.get((a, b)) for a in range(i - 2, i + 3) for b in range(j - 2, j + 3))
        if all(o is None or math.dist(o, q) >= spacing for o in near):
            grid[(i, j)] = q
    return np.array(sorted(grid.values(), key=lambda q: (q[1], q[0])))


def relative_neighbours(points: np.ndarray) -> list[tuple[int, int]]:
    """Edges of the relative neighbourhood graph: no third point is closer to both ends than they are."""
    n = len(points)
    d = np.linalg.norm(points[:, None] - points[None], axis=-1)
    edges = []
    for a in range(n):
        for b in range(a + 1, n):
            lune = np.maximum(d[a], d[b]) < d[a, b]
            if not lune.any():
                edges.append((a, b))
    return edges


def _rows(bounds: Bounds, pitch: float, spacing: float, rng: np.random.Generator) -> list[np.ndarray]:
    """Cells in rows ``pitch`` apart over ``bounds``, ``spacing`` apart at a random phase per row, jittered."""
    x0, y0, x1, y1 = bounds
    out = []
    for y in np.arange(y0, y1 + pitch, pitch):
        shift = rng.uniform(0, spacing)
        for x in np.arange(x0 - spacing + shift, x1 + spacing, spacing):
            jitter = rng.uniform(-0.12, 0.12, 2) * (spacing, pitch / 2)
            out.append(np.array([x, y]) + jitter)
    return out


def _layer_line(
    rng: np.random.Generator, bounds: Bounds, y: float, amplitude: float, period: float, width: float
) -> Stroke:
    """A wavy horizontal fibre across ``bounds`` at height ``y``."""
    x0, _, x1, _ = bounds
    x = np.arange(x0, x1 + STEP_MM, STEP_MM)
    phase = rng.uniform(0, 2 * math.pi, 2)
    wave = np.sin(2 * math.pi * x / period + phase[0]) + 0.4 * np.sin(2 * math.pi * x / (0.43 * period) + phase[1])
    return _tapered(np.column_stack([x, y + amplitude * wave]), width, width)


# ================================================================================================
# Tissues
# ================================================================================================


def _network(p: NeuronsParams, rng: np.random.Generator, bounds: Bounds) -> Sketch:
    s, line = p.scale_mm, p.line_mm
    centres = _darts(rng, _grown(bounds, EXTEND_SHARE * s), SOMA_SPACING * s)
    neurons = []
    for c in centres:
        r = s * rng.uniform(*SOMA_RADIUS)
        dendrites: list[Stroke] = []
        k = int(rng.integers(4, 7))
        base = rng.uniform(0, 2 * math.pi)
        for i in range(k):
            a = base + 2 * math.pi * i / k + rng.uniform(-0.3, 0.3)
            start = c + 0.8 * r * np.array([math.cos(a), math.sin(a)])
            spread = math.radians(rng.uniform(28.0, 42.0))
            _tree(rng, dendrites, start, a, s * rng.uniform(*DENDRITE_LENGTH), 2, 1.6 * line, line, spread)
        neurons.append(Neuron(_blob(rng, c, r), dendrites, []))
    fibres = []
    for a, b in relative_neighbours(centres):
        pa, pb = centres[a], centres[b]
        along = pb - pa
        normal = np.array([-along[1], along[0]])
        bend = rng.normal(0.0, AXON_BEND, 2)
        curve = _bezier(np.array([pa, pa + along / 3 + bend[0] * normal, pa + 2 * along / 3 + bend[1] * normal, pb]))
        t = np.linspace(0.0, 1.0, len(curve))
        fibres.append(Stroke(curve, line * (1 + 0.6 * np.clip(1 - t / 0.15, 0, 1))))  # thicker at the axon hillock
    return Sketch(neurons, fibres)


def _pyramidal(p: NeuronsParams, rng: np.random.Generator, bounds: Bounds) -> Sketch:
    s, line = p.scale_mm, p.line_mm
    pitch, spacing = LAYER_PITCH * s, PYRAMID_SPACING * s
    grown = _grown(bounds, EXTEND_SHARE * s)
    neurons = []
    for base in _rows(grown, pitch, spacing, rng):
        f = rng.uniform(0.9, 1.1)
        tilt = rng.normal(0.0, 0.08)
        up = np.array([math.sin(tilt), -math.cos(tilt)])
        side = np.array([-up[1], up[0]])
        h, b = 0.27 * s * f, 0.11 * s * f
        apex, left, right = base + h * up, base - b * side, base + b * side
        soma = np.array([apex, right, left])
        up_angle = math.atan2(up[1], up[0])
        dendrites: list[Stroke] = []
        # Apical dendrite with oblique branches and a forked tuft.
        length = 0.62 * pitch * f
        apical, end = _walk(rng, apex, up_angle, length)
        dendrites.append(_tapered(apical, 2 * line, line))
        n = len(apical)
        sign = rng.choice([-1.0, 1.0])
        for frac in np.arange(rng.uniform(0.2, 0.3), 0.75, 0.2 * s / length):
            sign = -sign
            start = apical[int(frac * (n - 1))]
            angle = up_angle + sign * math.radians(rng.uniform(45.0, 60.0))
            _tree(rng, dendrites, start, angle, s * rng.uniform(0.1, 0.14), 1, line, line, math.radians(25.0))
        for turn in (-1.0, 1.0):
            angle = end + turn * math.radians(rng.uniform(30.0, 45.0))
            _tree(rng, dendrites, apical[-1], angle, s * rng.uniform(0.08, 0.11), 1, line, line, math.radians(28.0))
        # Basal dendrites from the base corners, spreading downwards and outwards.
        down = up_angle + math.pi
        for start, offset in ((left, 50.0), (right, -50.0)):
            angle = down + math.radians(offset + rng.uniform(-10.0, 10.0))
            _tree(rng, dendrites, start, angle, s * rng.uniform(0.13, 0.17), 1, 1.4 * line, line, math.radians(30.0))
        axon, _ = _walk(rng, base, down, 0.5 * pitch)
        neurons.append(Neuron(soma, dendrites, [_tapered(axon, line, line)]))
    _, y0, _, y1 = grown
    fibres = [
        _layer_line(rng, grown, y + 0.42 * pitch, 0.04 * pitch, 2 * spacing * rng.uniform(1.5, 2.5), line)
        for y in np.arange(y0, y1 + pitch, pitch)
    ]
    return Sketch(neurons, fibres)


def _hex(rng: np.random.Generator, bounds: Bounds, spacing: float) -> np.ndarray:
    """A jittered hexagonal lattice of points over ``bounds``."""
    x0, y0, x1, y1 = bounds
    gx, gy = np.meshgrid(np.arange(x0, x1 + spacing, spacing), np.arange(y0, y1, spacing * math.sqrt(3) / 2))
    gx = gx + (np.arange(gx.shape[0]) % 2)[:, None] * spacing / 2
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    return pts + rng.uniform(-0.15, 0.15, pts.shape) * spacing


def colonise(root: np.ndarray, attractors: np.ndarray, kill: float) -> tuple[np.ndarray, np.ndarray]:
    """Open space colonisation (Runions et al. 2005) from ``root``: node positions and parents (-1 at the root).

    Every attractor pulls its nearest node; a pulled node grows one ``GROW_MM`` step along the mean of its
    pulls, and attractors within ``kill`` of a new node are removed.  A node whose mean step would land on
    an existing node (pulls that cancel out) steps towards its closest attractor instead, which splits it.
    """
    xy = root[None].astype(float)
    parent = np.array([-1])
    alive = attractors[np.linalg.norm(attractors - root, axis=1) > kill]
    for _ in range(MAX_GROW_STEPS):
        if not len(alive):
            break
        tree = cKDTree(xy)
        dist, near = tree.query(alive)
        pull = (alive - xy[near]) / dist[:, None]
        total = np.zeros_like(xy)
        np.add.at(total, near, pull)
        order = np.lexsort((dist, near))
        growing, first = np.unique(near[order], return_index=True)
        closest = pull[order[first]]
        norm = np.linalg.norm(total[growing], axis=1, keepdims=True)
        step = np.where(norm > 1e-6, total[growing] / np.maximum(norm, 1e-12), closest)
        new = xy[growing] + GROW_MM * step
        stuck = tree.query(new)[0] < DUPLICATE_SHARE * GROW_MM
        new[stuck] = xy[growing[stuck]] + GROW_MM * closest[stuck]
        fresh = tree.query(new)[0] >= DUPLICATE_SHARE * GROW_MM
        if not fresh.any():
            break
        new = new[fresh]
        xy = np.vstack([xy, new])
        parent = np.concatenate([parent, growing[fresh]])
        gone, _ = cKDTree(new).query(alive)
        alive = alive[gone > kill]
    return xy, parent


def _branches(xy: np.ndarray, parent: np.ndarray, line: float) -> list[Stroke]:
    """The colonised tree as smoothed chains between forks, widths by the pipe model over the tips carried."""
    n = len(xy)
    kids = np.bincount(parent[1:], minlength=n)
    tips = (kids == 0).astype(float)
    for i in range(n - 1, 0, -1):  # children are created after their parents
        tips[parent[i]] += tips[i]
    width = line * np.minimum(tips ** (1 / PIPE_EXPONENT), MAX_WIDTH_FACTOR)
    child = np.zeros(n, dtype=int)
    child[parent[1:]] = np.arange(1, n)  # the only child, where there is one
    strokes = []
    for i in range(1, n):
        if parent[i] != 0 and kids[parent[i]] == 1:
            continue  # not the first node of a chain
        path = [int(parent[i]), i]
        while kids[path[-1]] == 1:
            path.append(int(child[path[-1]]))
        pts = xy[path]
        for _ in range(SMOOTH_PASSES):
            pts[1:-1] = (pts[:-2] + 2 * pts[1:-1] + pts[2:]) / 4
        w = width[path]
        w[0] = w[1]
        strokes.append(Stroke(pts, w))
    return strokes


def _purkinje(p: NeuronsParams, rng: np.random.Generator, bounds: Bounds) -> Sketch:
    s, line = p.scale_mm, p.line_mm
    pitch, spacing = PURKINJE_PITCH * s, PURKINJE_SPACING * s
    grown = _grown(bounds, EXTEND_SHARE * s)
    cells = []
    for c in _rows(grown, pitch, spacing, rng):
        f = rng.uniform(0.9, 1.1)
        r = 0.075 * s * f
        t = np.linspace(0.0, 2 * math.pi, 48, endpoint=False)
        # Flask: an ellipse narrowing towards the top, where the trunk leaves.
        rx = r * (1 - 0.25 * np.clip(-np.sin(t), 0, 1))
        soma = c + np.column_stack([rx * np.cos(t), 1.25 * r * np.sin(t)])
        heading = -math.pi / 2 + rng.normal(0.0, 0.08)
        reach = FAN_REACH * pitch * f
        top = c + np.array([0.0, -1.1 * r])
        root = top + TRUNK_SHARE * reach * np.array([math.cos(heading), math.sin(heading)])
        half = math.radians(rng.uniform(*FAN_HALF_ANGLE))
        cells.append((c, r, soma, top, root, heading, half, reach))
    roots = np.array([cell[4] for cell in cells])
    headings, halves, reaches = (np.array([cell[k] for cell in cells]) for k in (5, 6, 7))
    spacing_a = ATTRACTOR_SPACING * (line + p.min_gap_mm)
    kill = KILL_SHARE * spacing_a
    attractors = _hex(rng, _grown(bounds, spacing_a), spacing_a)  # branches outside the frame would be clipped
    # Each attractor belongs to the nearest root whose fan sector holds it.
    rel = attractors[:, None, :] - roots[None]
    dist = np.linalg.norm(rel, axis=-1)
    off = np.angle(np.exp(1j * (np.arctan2(rel[..., 1], rel[..., 0]) - headings)))
    dist[(dist > reaches) | (np.abs(off) > halves)] = np.inf
    owner = np.argmin(dist, axis=1)
    owned = np.isfinite(dist.min(axis=1))
    neurons = []
    for k, (c, r, soma, top, root, _, _, _) in enumerate(cells):
        xy, parent = colonise(root, attractors[owned & (owner == k)], kill)
        trunk = _tapered(np.array([top, root]), MAX_WIDTH_FACTOR * line, MAX_WIDTH_FACTOR * line)
        axon, _ = _walk(rng, c + np.array([0.0, 1.2 * r]), math.pi / 2, 0.4 * pitch)
        neurons.append(Neuron(soma, [trunk, *_branches(xy, parent, line)], [_tapered(axon, line, line)]))
    _, y0, _, y1 = grown
    fibres = [
        _layer_line(rng, grown, y + 0.3 * pitch, 0.03 * pitch, spacing * rng.uniform(2.0, 3.0), line)
        for y in np.arange(y0, y1 + pitch, pitch)
    ]
    return Sketch(neurons, fibres)


# --- connectome -------------------------------------------------------------------------------


class _FibreField:
    """Direction and separation fields on a grid with bilinear lookups (plain lists: fast scalar access)."""

    def __init__(self, p: NeuronsParams, bounds: Bounds, rng: np.random.Generator, dmin: float):
        x0, y0, x1, y1 = bounds
        nx = math.ceil((x1 - x0) / FIELD_GRID_MM) + 3
        ny = math.ceil((y1 - y0) / FIELD_GRID_MM) + 3
        self.x0, self.y0 = x0 - FIELD_GRID_MM, y0 - FIELD_GRID_MM

        def noise(sigma_mm: float) -> np.ndarray:
            sigma = sigma_mm / FIELD_GRID_MM
            pad = math.ceil(3 * sigma)
            z = ndimage.gaussian_filter(rng.standard_normal((ny + 2 * pad, nx + 2 * pad)), sigma)[pad:-pad, pad:-pad]
            return (z - z.mean()) / z.std()

        angle = rng.uniform(0.0, 2 * math.pi) + TWIST_RAD * noise(ANGLE_SIGMA * p.scale_mm)
        density = 0.5 + 0.5 * np.tanh(1.5 * noise(DENSITY_SIGMA * p.scale_mm))
        self.u: list[list[float]] = np.cos(angle).tolist()
        self.v: list[list[float]] = np.sin(angle).tolist()
        self.sep: list[list[float]] = (dmin * (1 + SPARSE * (1 - density))).tolist()

    def _lerp(self, grid: list[list[float]], i: int, j: int, tx: float, ty: float) -> float:
        g0, g1 = grid[j], grid[j + 1]
        return (1 - ty) * ((1 - tx) * g0[i] + tx * g0[i + 1]) + ty * ((1 - tx) * g1[i] + tx * g1[i + 1])

    def sample(self, x: float, y: float) -> tuple[float, float, float]:
        """Unit direction and fibre separation at ``(x, y)``."""
        fx, fy = (x - self.x0) / FIELD_GRID_MM, (y - self.y0) / FIELD_GRID_MM
        i, j = int(fx), int(fy)
        tx, ty = fx - i, fy - j
        dx, dy = self._lerp(self.u, i, j, tx, ty), self._lerp(self.v, i, j, tx, ty)
        n = math.hypot(dx, dy) or 1.0
        return dx / n, dy / n, self._lerp(self.sep, i, j, tx, ty)


class _Tracer:
    """Jobard-Lefer streamlines whose ends merge into the fibre they run into."""

    def __init__(self, p: NeuronsParams, bounds: Bounds, field: _FibreField, dmin: float):
        self.bounds = bounds
        self.field = field
        self.dmin = dmin
        self.cell = dmin
        self.reach = math.ceil(TEST_SHARE * dmin * (1 + SPARSE) / self.cell)
        self.grid: Hash = {}
        self.lines: list[np.ndarray] = []
        self.min_length = MIN_FIBRE_SHARE * p.scale_mm

    def _key(self, x: float, y: float) -> tuple[int, int]:
        return math.floor(x / self.cell), math.floor(y / self.cell)

    def _inside(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.bounds
        return x0 <= x <= x1 and y0 <= y <= y1

    def _nearest(self, x: float, y: float, limit: float, own: Hash | None, k: int) -> Stored | None:
        """The closest stored point within ``limit`` (own points exempt within the self window)."""
        i, j = self._key(x, y)
        best, found = limit, None
        window = SELF_WINDOW_MM / TRACE_MM
        for a in range(i - self.reach, i + self.reach + 1):
            for b in range(j - self.reach, j + self.reach + 1):
                for q in self.grid.get((a, b), ()):
                    d = math.hypot(q[0] - x, q[1] - y)
                    if d < best:
                        best, found = d, q
                if own is not None:
                    for q in own.get((a, b), ()):
                        if abs(q[3] - k) > window:
                            d = math.hypot(q[0] - x, q[1] - y)
                            if d < best:
                                best, found = d, q
        return found

    def _merge(self, x: float, y: float, heading: Point, q: Stored, test: float) -> list[Point]:
        """A tangent Bezier from ``(x, y)`` into fibre ``q[2]`` a little downstream of its point ``q[3]``."""
        line = self.lines[q[2]]
        i = q[3]
        tangent = line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)]
        ahead = round(MERGE_REACH * test / TRACE_MM)
        step = ahead if tangent[0] * heading[0] + tangent[1] * heading[1] >= 0 else -ahead
        target = line[int(np.clip(i + step, 0, len(line) - 1))]
        start = np.array([x, y])
        dist = float(np.linalg.norm(target - start))
        lead = start + np.asarray(heading) * dist / 2
        curve = _bezier(np.array([start, lead, (lead + target) / 2, target]), TRACE_MM)
        return [tuple(c) for c in curve[1:]]

    def _march(self, seed: Point, sign: float, own: Hash) -> list[Point]:
        x, y = seed
        h = TRACE_MM
        out: list[Point] = []
        prev = None
        for k in range(1, MAX_TRACE_STEPS):
            u, v, _ = self.field.sample(x, y)
            u, v, _ = self.field.sample(x + sign * u * h / 2, y + sign * v * h / 2)
            heading = (sign * u, sign * v)
            if prev is not None and heading[0] * prev[0] + heading[1] * prev[1] < 0.5:
                break  # stalled at a sink or saddle
            prev = heading
            x, y = x + heading[0] * h, y + heading[1] * h
            if not self._inside(x, y):
                out.append((x, y))  # ends in the frame
                break
            sep = self.field.sample(x, y)[2]
            test = max(self.dmin, TEST_SHARE * sep)
            q = self._nearest(x, y, test, own, round(sign * k))
            if q is not None:
                if q[2] >= 0:
                    out.extend(self._merge(x, y, heading, q, test))
                break
            out.append((x, y))
            if k % KEEP_EVERY == 0:
                own.setdefault(self._key(x, y), []).append((x, y, -1, round(sign * k)))
        return out

    def trace(self, seed: Point) -> np.ndarray | None:
        x, y = seed
        if not self._inside(x, y):
            return None
        sep = self.field.sample(x, y)[2]
        if self._nearest(x, y, 0.99 * sep, None, 0) is not None:
            return None
        own: Hash = {}
        own[self._key(x, y)] = [(x, y, -1, 0)]
        forward = self._march(seed, 1.0, own)
        backward = self._march(seed, -1.0, own)
        line = np.array([*backward[::-1], seed, *forward])
        length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        return line if length >= self.min_length else None

    def accept(self, line: np.ndarray) -> None:
        idx = len(self.lines)
        self.lines.append(line)
        for i in range(0, len(line), KEEP_EVERY):
            x, y = float(line[i, 0]), float(line[i, 1])
            self.grid.setdefault(self._key(x, y), []).append((x, y, idx, i))

    def side_seeds(self, line: np.ndarray) -> list[Point]:
        seeds = []
        stride = max(1, round(SEED_STRIDE_MM / TRACE_MM))
        for i in range(stride // 2, len(line) - 1, stride):
            (x, y), (nx, ny) = line[i], line[i + 1]
            dx, dy = nx - x, ny - y
            n = math.hypot(dx, dy) or 1.0
            sep = self.field.sample(x, y)[2]
            for side in (-1.0, 1.0):
                seeds.append((x - side * dy / n * sep, y + side * dx / n * sep))
        return seeds


def _connectome(p: NeuronsParams, rng: np.random.Generator, bounds: Bounds) -> Sketch:
    dmin = p.line_mm + p.min_gap_mm + SEPARATION_MARGIN_MM
    traced = _grown(bounds, p.line_mm)  # fibres run into the frame
    tracer = _Tracer(p, traced, _FibreField(p, traced, rng, dmin), dmin)
    x0, y0, x1, y1 = traced
    pitch = dmin * (1 + SPARSE)
    gx, gy = np.meshgrid(np.arange(x0 + pitch / 2, x1, pitch), np.arange(y0 + pitch / 2, y1, pitch))
    grid = np.column_stack([gx.ravel(), gy.ravel()])[rng.permutation(gx.size)]
    for seed in grid.tolist():
        queue: deque[Point] = deque([tuple(seed)])
        while queue:
            line = tracer.trace(queue.popleft())
            if line is not None:
                tracer.accept(line)
                queue.extend(tracer.side_seeds(line))
    return Sketch([], [_tapered(line, p.line_mm, p.line_mm) for line in tracer.lines])


BUILDERS = {"network": _network, "pyramidal": _pyramidal, "purkinje": _purkinje, "connectome": _connectome}


def sketch(p: NeuronsParams) -> Sketch:
    """The black primitives of a drawn tissue (all but ``gyri``)."""
    _validate(p)
    return BUILDERS[p.tissue](p, np.random.default_rng(p.seed), inner_bounds(p.width_mm, p.height_mm, p.frame_mm))


# --- gyri -------------------------------------------------------------------------------------


def labyrinth(p: NeuronsParams, rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Swift-Hohenberg stripes on the torus of the inner rectangle, sampled on a ``shape`` pixel grid."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    period = GYRUS_SHARE * p.scale_mm
    nx = max(SH_POINTS, round(SH_POINTS * (x1 - x0) / period))
    ny = max(SH_POINTS, round(SH_POINTS * (y1 - y0) / period))
    # Wavenumbers in units of the stripe wavenumber 2 pi / period.
    kx = np.fft.rfftfreq(nx, d=(x1 - x0) / nx) * period
    ky = np.fft.fftfreq(ny, d=(y1 - y0) / ny) * period
    k2 = ky[:, None] ** 2 + kx[None, :] ** 2
    linear = SH_EPSILON - (1 - k2) ** 2
    u = 0.1 * rng.standard_normal((ny, nx))
    for _ in range(SH_STEPS):
        uh = (np.fft.rfft2(u) - SH_DT * np.fft.rfft2(u**3)) / (1 - SH_DT * linear)
        u = np.fft.irfft2(uh, s=(ny, nx))
    zoom = (shape[0] / ny, shape[1] / nx)
    return ndimage.zoom(u, zoom, order=3, mode="grid-wrap", grid_mode=True)


def _gyri(p: NeuronsParams, rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """White sulci of constant width along the medial lines of the labyrinth's negative stripes.

    On the medial line the distance to the positive phase has a crease, where its central-difference
    gradient drops well below the slope 1 it has everywhere else.
    """
    wrap = math.ceil(GYRUS_SHARE * p.scale_mm / RASTER_MM)  # the labyrinth is periodic: pad with itself
    negative = np.pad(labyrinth(p, rng, shape) < 0, wrap, mode="wrap")
    depth = ndimage.distance_transform_edt(negative)
    gy, gx = np.gradient(depth)
    medial = negative & (np.hypot(gx, gy) < MEDIAL_SLOPE) & (depth >= MEDIAL_DEPTH_PX)
    sulci = ndimage.distance_transform_edt(~medial) <= sulcus_mm(p) / 2 / RASTER_MM
    return sulci[wrap:-wrap, wrap:-wrap]


# ================================================================================================
# Raster to holes
# ================================================================================================


def _draw(drawing: Sketch, bounds: Bounds, pad: int, shape: tuple[int, int]) -> np.ndarray:
    """The black of ``drawing`` on the padded raster (pixel centres at ``RASTER_MM`` spacing)."""
    x0, y0, _, _ = bounds
    image = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(image)
    origin = np.array([x0, y0])

    def px(points: np.ndarray) -> np.ndarray:
        return (points - origin) / RASTER_MM + pad - 0.5

    def disk(c: np.ndarray, r: float) -> None:
        draw.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=255)

    def stroke(s: Stroke) -> None:
        pts = px(s.points)
        widths = np.ceil(s.widths / RASTER_MM).astype(int) + 1  # one extra pixel absorbs the edge rasterisation
        cuts = np.flatnonzero(np.diff(widths)) + 1
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(pts)], strict=True):
            run = pts[max(lo - 1, 0) : hi]
            w = int(widths[lo])
            if len(run) > 1:
                draw.line([tuple(q) for q in run.tolist()], fill=255, width=w, joint="curve")
            disk(run[0], w / 2)
            disk(run[-1], w / 2)

    for neuron in drawing.neurons:
        for s in (*neuron.dendrites, *neuron.axons):
            stroke(s)
        draw.polygon([tuple(q) for q in px(neuron.soma).tolist()], fill=255)
    for s in drawing.fibres:
        stroke(s)
    return np.asarray(image) > 0


def _bridge_necks(white: np.ndarray, radius_px: float) -> np.ndarray:
    """``white`` with every black neck narrower than ``2 * radius_px`` widened by a bridge.

    Opening the black only drops what a disk cannot reach: a sulcus ending close to another sulcus
    (or to itself, around a gyrus) leaves a neck between two round ends that is narrower than the
    disk yet still covered by disks beside it.  The neck splits the black's core (the pixels farther
    than ``radius_px`` from the white), so the core components are joined like the black ones are by
    ``join_black``: its bridges, ``2 * radius_px`` wide, cut the white back across each neck.
    """
    rim = math.ceil(radius_px)  # bridges ending in the core at the raster edge stay inside the array
    joined = np.pad(ndimage.distance_transform_edt(~white) <= radius_px, rim)  # the white grown to the core's border
    join_black(joined, radius_px)
    return white & joined[rim:-rim, rim:-rim]


def _holes(white: np.ndarray, x: np.ndarray, y: np.ndarray, p: NeuronsParams) -> list[Polygon]:
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.min_feature_mm)
    white = opening(white, gap_px)
    if p.tissue == "gyri":  # drawn strokes are wide enough; converging sulci can pinch a gyrus
        white = _bridge_necks(~opening(~white, feature_px), feature_px)
    join_black(white, feature_px)
    white = opening(white, gap_px)  # only turns white into black, so the black stays in one piece
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = [region.intersection(inner) for region in regions(white, x, y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    return separate_holes(cut, radius, p.min_feature_mm)


def generate(params: NeuronsParams) -> Pattern:
    """Build the neural tissue of ``params.tissue``; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = bounds
    nx, ny = round((x1 - x0) / RASTER_MM), round((y1 - y0) / RASTER_MM)
    pad = math.ceil(radius_px(p.min_feature_mm)) + 2
    x = x0 + (np.arange(nx + 2 * pad) - pad + 0.5) * RASTER_MM
    y = y0 + (np.arange(ny + 2 * pad) - pad + 0.5) * RASTER_MM
    counts: dict[str, object] = {}
    if p.tissue == "gyri":
        white = np.pad(_gyri(p, rng, (ny, nx)), pad, constant_values=False)
    else:
        drawing = BUILDERS[p.tissue](p, rng, bounds)
        counts = {"neurons": len(drawing.neurons), "fibres": len(drawing.fibres)}
        white = ~_draw(drawing, bounds, pad, (ny + 2 * pad, nx + 2 * pad))
        white[:pad] = white[-pad:] = False
        white[:, :pad] = white[:, -pad:] = False
    holes = _holes(white, x, y, p)

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        larger = (material > high) != (p.tissue == "gyri")  # gyri hold more black at a larger scale
        hint = "raise scale_mm" if larger else "lower scale_mm or raise line_mm"
        raise ValueError(
            f"{p.tissue} tissue leaves {material:.1%} material inside the frame (allowed {low:.0%}-{high:.0%}); {hint}"
        )
    meta: dict[str, object] = {
        "tissue": p.tissue,
        "scale_mm": p.scale_mm,
        "line_mm": p.line_mm,
        "seed": p.seed,
        **counts,
        "holes": len(holes),
        "material": round(material, 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "neurons", meta)
