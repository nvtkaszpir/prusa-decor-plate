"""Animal-skin prints: giraffe, leopard, zebra, snake, cheetah, Holstein cow and dalmatian coats.

The stencil is solid material (black) with white cut-outs, so every skin is drawn as the photographic
negative wherever the real animal has dark marks on a light ground: dark marks cut out of white would be
material islands.

* ``giraffe``: reticulated giraffe patches (Giraffe Conservation Foundation spot-pattern poster,
  https://giraffeconservation.org/wp-content/uploads/2016/03/GCF-Spot-Pattern-Poster-2022-LR.pdf; patch
  shape traits in Lee et al., PeerJ 2018, https://peerj.com/articles/5690/).  The patches are the cells of
  a relaxed Voronoi diagram; each is inset by half ``line_mm`` and then pulled towards its centroid by a
  per-cell amount modulated by a few angular harmonics, so the reticulation is irregular in width and the
  patch outlines are lobed and notched like the jagged Masai patches, then rounded.
* ``leopard``: rosettes, i.e. rings broken into two to four C-shaped, bean-like marks around a centre
  ("rosettes" vs the cheetah's "solid round spots": Britannica,
  http://www.britannica.com/science/Whats-the-Difference-Between-a-Cheetah-and-a-Leopard).  Every ring
  fragment is a white crescent tapering at both ends; the black ground runs through the breaks into the
  rosette centre.  Small irregular solid spots fill the space between rosettes.
* ``zebra``: stripes of a phase field ``2 pi (x + warp) / scale`` (``warp``: a few gentle plane waves, so
  stripes run mostly across the sheet and bend like the body and rump stripes) plus a few edge
  dislocations ``+-atan2(y - yi, x - xi)``, each of which forks one stripe into two, the Y-junctions
  that Turing-type stripe systems form on the zebra (Brett, "Of Turing and zebras", EMBO Reports 2023,
  https://www.embopress.org/doi/10.15252/embr.202357405; Staddon et al., https://arxiv.org/abs/2312.00637).
  White where ``cos(phase) > cos(pi * duty)`` with a slowly varying duty, so stripes swell and taper.
* ``snake``: an eastern diamondback rattlesnake back: a lattice of rhombic scales carrying dark diamonds,
  each lighter in its centre and outlined by a row of pale scales (Wikipedia, "Eastern diamondback
  rattlesnake", https://en.wikipedia.org/wiki/Eastern_diamondback_rattlesnake).  Every scale is a rounded
  rhombus hole; the dark ring of each diamond is solid black cutting straight through the scales, the
  centre and the pale outline keep full-size scales and the ground between diamonds has smaller ones.
  The diamonds sit on a fixed lattice centred on the sheet, so this skin ignores ``seed``.
* ``cheetah``: densely scattered solid, roundish spots of varying size (white on black).
* ``cow``: Holstein-Friesian piebald coat: large irregular patches with wavy, ragged edges and widely
  varying size (Wikipedia, "Holstein Friesian cattle",
  https://en.wikipedia.org/wiki/Holstein_Friesian_cattle; "Piebald", https://en.wikipedia.org/wiki/Piebald).
  The white patches are cut and the black ground runs between them.  Each patch is a star-shaped outline
  whose radius is modulated by many angular harmonics with amplitudes falling off as ``1 / k`` (big lobes
  plus a ragged fringe), stretched and turned at random; a few large patches are scattered first, then
  smaller ones fill the remaining ground.
* ``cow_spotted``: the same ragged patches, smaller and scattered densely over a log-uniform size range.
* ``dalmatian``: scattered round-ish spots of log-uniform size, sparser than the cheetah's (Wikipedia,
  "Dalmatian (dog)", https://en.wikipedia.org/wiki/Dalmatian_(dog)).

``scale_mm`` sets the motif size: giraffe patch pitch, leopard rosette and cheetah spot spacing, zebra
stripe period, 2.5 times the snake scale width (diamonds are seven scales wide and five tall), and the
radius unit of the cow patches and dalmatian spots.

Why the contest rules hold:

* gap width: every white shape is opened with a disk of radius >= min_gap / 2 (``open_holes``);
* feature width: giraffe and snake holes stay inside their cells inset by ``line_mm / 2`` (snake rings
  are far wider than ``line_mm``); leopard, cheetah, cow and dalmatian marks are scattered with bounding
  circles >= ``line_mm`` apart, ring fragments are split by breaks >= ``line_mm`` wide, and the smaller of
  any two holes still closer than ``line_mm`` is dropped; zebra white and every cow patch are
  morphologically closed with a disk of ``line_mm / 2`` so all black notches are unions of such disks,
  and pieces of the opened stripes are trimmed ``line_mm`` apart;
* connectivity: holes are disjoint, simply connected (``open_holes`` keeps exteriors only) and inside the
  inner rectangle, so the material is one region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from contourpy import FillType, contour_generator
from shapely import affinity
from shapely.geometry import MultiPoint
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, open_holes, separated
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Skin = Literal["giraffe", "leopard", "zebra", "snake", "cheetah", "cow", "cow_spotted", "dalmatian"]

SLACK_MM = 0.5
"""Narrowest designed white part beyond the opening diameter, so typical marks survive the opening."""

BLOB_POINTS = 48
"""Vertices of a spot or rosette-fragment outline."""

GIRAFFE_RELAX = 2
"""Lloyd steps evening out the giraffe Voronoi seeds."""

GIRAFFE_JITTER = 0.9
"""Share of the grid pitch over which each giraffe seed is randomly placed."""

GIRAFFE_CORE = 0.6
"""Width of a small giraffe cell per ``scale_mm``, used to size the narrowest patch."""

GIRAFFE_EXTRA = (0.02, 0.12)
"""Range of the per-patch extra reticulation (pull towards the centroid) per ``scale_mm``."""

GIRAFFE_HARMONICS = (4, 10)
"""Angular harmonics (inclusive range) modulating the pull along a patch outline: lobes and notches."""

GIRAFFE_CORNER = 0.07
"""Patch corner fillet per ``scale_mm``."""

ROSETTE_RADIUS = (0.3, 0.4)
"""Leopard rosette ring radius range per ``scale_mm``."""

ROSETTE_THICK = 0.65
"""Ring fragment thickness per ring radius, at the fragment middle."""

ROSETTE_THICK_JITTER = 0.2
"""Relative random change of each fragment's thickness."""

ROSETTE_WOBBLE = 0.12
"""Relative radial wobble of a rosette ring (sum of its harmonic amplitudes)."""

ROSETTE_FRAGMENTS = (2, 4)
"""Inclusive range of fragments a rosette ring breaks into."""

ROSETTE_TAPER = 0.3
"""Exponent of the ``sin`` thickness profile along a fragment: < 1 gives blunt, bean-like ends."""

ROSETTE_TRIES = 30
"""Rosette placement attempts per ``scale_mm`` squared of inner area."""

LEOPARD_SPOT_RADIUS = (0.1, 0.13)
"""Radius range of the solid filler spots between rosettes per ``scale_mm``."""

LEOPARD_SPOT_WOBBLE = 0.2
"""Relative radial wobble of a leopard filler spot."""

LEOPARD_SPOT_TRIES = 6
"""Filler spot placement attempts per ``scale_mm`` squared of inner area."""

MARK_GAP = 0.08
"""Extra random spacing between scattered marks per ``scale_mm`` (on top of ``line_mm``)."""

CHEETAH_RADIUS = (0.13, 0.21)
"""Cheetah spot radius range per ``scale_mm``."""

CHEETAH_WOBBLE = 0.15
"""Relative radial wobble of a cheetah spot."""

CHEETAH_TRIES = 120
"""Cheetah spot placement attempts per ``scale_mm`` squared of inner area."""

ZEBRA_RASTER_MM = 0.25
"""Sample spacing of the zebra phase field."""

ZEBRA_WAVES = 3
"""Plane waves summed into the zebra stripe warp."""

ZEBRA_WARP_PERIOD = (3.0, 7.0)
"""Warp wavelength range per stripe period."""

ZEBRA_BEND = 0.5
"""Bound of the warp slope: stripe spacing stays within ``scale / (1 +- ZEBRA_BEND)`` away from forks."""

ZEBRA_TILT_DEG = 20.0
"""Largest random tilt of the overall stripe direction from vertical."""

ZEBRA_DUTY = (0.4, 0.6)
"""Range of the white share of a stripe period; it drifts slowly so stripes swell and taper."""

ZEBRA_FORK_SPACING = 4.0
"""Minimum distance between forks (dislocations) per stripe period."""

ZEBRA_FORK_AREA = 36.0
"""Inner area per fork, in stripe periods squared."""

ZEBRA_FORK_CANDIDATES = 10
"""Fork positions tried per fork."""

SNAKE_SCALE = 0.5
"""Snake scale width (horizontal rhombus diagonal) per ``scale_mm``."""

SNAKE_ASPECT = 1.3
"""Snake scale height per width: scales are elongated along the body (vertical)."""

SNAKE_DIAMOND = (7, 5)
"""Diamond width in scale widths and height in scale heights; half of each lands on a scale centre."""

SNAKE_RING = (0.15, 0.29)
"""Diamond distance range of the dark ring of each diamond (solid black, cutting through the scales).

The diamond distance is ``|dx| / width + |dy| / height`` to the nearest diamond centre (0 to 0.5)."""

SNAKE_OUTLINE = 0.37
"""Diamond distance up to which scales are pale (full size); scales of the ground beyond are shrunk."""

SNAKE_GROUND = 0.65
"""Size factor of the ground scales between the diamonds' pale outlines."""

SNAKE_CORNER = 0.1
"""Scale corner fillet per scale width."""

RAGGED_POINTS = 192
"""Vertices of a ragged patch outline."""

PATCH_REACH_CAP = 0.4
"""Largest patch reach per short inner side, so a patch never swallows a small sheet."""


@dataclass(frozen=True)
class Scatter:
    """One layer of scattered patches; lengths are per ``scale_mm``."""

    radius: tuple[float, float]  # log-uniform mean radius range
    wobble: float  # relative radial wobble (sum of the harmonic amplitudes)
    harmonics: tuple[int, int]  # inclusive range of angular harmonics of the outline
    decay: float  # harmonic amplitudes fall off as 1 / k**decay: higher is smoother
    aspect: tuple[float, float]  # range of the length-to-width stretch of a patch
    tries: float  # placement attempts per scale_mm squared of inner area
    gap: float  # extra random spacing between patches (on top of line_mm)
    exact: bool  # test overlaps on the outlines (patches interlock), not only on bounding circles


COW = (
    Scatter(radius=(1.0, 2.6), wobble=0.5, harmonics=(2, 14), decay=1.3, aspect=(1.0, 1.8), tries=4.0, gap=0.5, exact=True),
    Scatter(radius=(0.35, 0.9), wobble=0.45, harmonics=(2, 10), decay=1.7, aspect=(1.0, 1.6), tries=8.0, gap=0.35, exact=True),
)
"""Holstein layers: big patches first, then smaller ones in the remaining ground."""

COW_SPOTTED = (
    Scatter(radius=(0.25, 1.1), wobble=0.45, harmonics=(2, 12), decay=1.6, aspect=(1.0, 1.6), tries=20.0, gap=0.4, exact=True),
)
"""Smaller cow patches over a wide size range."""

DALMATIAN = (
    Scatter(radius=(0.1, 0.42), wobble=0.12, harmonics=(2, 4), decay=1.0, aspect=(1.0, 1.2), tries=40.0, gap=0.35, exact=False),
)
"""Sparse round-ish dalmatian spots."""

SCATTERS: dict[str, tuple[Scatter, ...]] = {"cow": COW, "cow_spotted": COW_SPOTTED, "dalmatian": DALMATIAN}

NOTHING_PLACED = (np.empty((0, 2)), np.empty(0))
"""``_scatter`` input when no discs are placed yet."""


@dataclass(frozen=True)
class AnimalParams:
    skin: Skin = "giraffe"  # giraffe | leopard | zebra | snake | cheetah | cow (Holstein patches) | cow_spotted | dalmatian
    scale_mm: float = 20.0  # motif size: patch pitch, rosette/spot spacing, stripe period; snake scales are 0.4x
    line_mm: float = 2.0  # narrowest black between two white marks
    seed: int = 0  # random layout seed
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _narrowest_white(p: AnimalParams) -> tuple[float, float]:
    """``(per_scale, offset)``: the skin's narrowest designed white mark is ``per_scale * scale_mm + offset``."""
    match p.skin:
        case "giraffe":
            return GIRAFFE_CORE - 2 * GIRAFFE_EXTRA[1], -p.line_mm
        case "leopard":
            fragment = ROSETTE_THICK * ROSETTE_RADIUS[0] * (1 - ROSETTE_THICK_JITTER)
            return min(fragment, 2 * LEOPARD_SPOT_RADIUS[0] * (1 - LEOPARD_SPOT_WOBBLE)), 0.0
        case "zebra":
            return ZEBRA_DUTY[0] / (1 + ZEBRA_BEND), 0.0
        case "snake":
            a, b = SNAKE_SCALE, SNAKE_SCALE * SNAKE_ASPECT
            # Diameter of the inscribed circle of the inset rhombus, shrunk to the ground scale size.
            return SNAKE_GROUND * a * b / math.hypot(a, b), -SNAKE_GROUND * p.line_mm
        case "cheetah":
            return 2 * CHEETAH_RADIUS[0] * (1 - CHEETAH_WOBBLE), 0.0
        case "cow" | "cow_spotted" | "dalmatian":
            # The stretch keeps the area: the width shrinks by sqrt(aspect).
            return min(2 * s.radius[0] * (1 - s.wobble) / math.sqrt(s.aspect[1]) for s in SCATTERS[p.skin]), 0.0


def _min_scale_mm(p: AnimalParams) -> float:
    per_scale, offset = _narrowest_white(p)
    need = 2 * fillet_radius(0.0, p.min_gap_mm) + SLACK_MM
    required = (need - offset) / per_scale
    if p.skin == "zebra":
        required = max(required, p.line_mm * (1 + ZEBRA_BEND) / (1 - ZEBRA_DUTY[1]))
    return required


def _validate(p: AnimalParams) -> None:
    if p.scale_mm <= 0:
        raise ValueError(f"scale_mm must be > 0, got {p.scale_mm}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm")
    inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    required = _min_scale_mm(p)
    if p.scale_mm < required:
        raise ValueError(
            f"scale_mm {p.scale_mm:g} is too small for the {p.skin} skin with line_mm {p.line_mm:g} and"
            f" min_gap {p.min_gap_mm:g} mm; use scale_mm >= {_round_up(required):g}"
        )


def _harmonics(rng: np.random.Generator, theta: np.ndarray, orders: np.ndarray, total: float) -> np.ndarray:
    """Sum of ``cos(k theta + phase)`` over ``orders`` with random amplitudes adding up to ``total``."""
    amplitudes = total * rng.dirichlet(np.ones(len(orders)))
    phases = rng.uniform(0, 2 * math.pi, len(orders))
    return (amplitudes[:, None] * np.cos(orders[:, None] * theta + phases[:, None])).sum(axis=0)


def _blob(rng: np.random.Generator, cx: float, cy: float, radius: float, wobble: float) -> ShapelyPolygon:
    """Irregular round spot whose radius stays within ``radius * (1 +- wobble)``."""
    theta = np.linspace(0, 2 * math.pi, BLOB_POINTS, endpoint=False)
    r = radius * (1 + _harmonics(rng, theta, np.arange(2, 4), wobble))
    return ShapelyPolygon(np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta)]))


def _scatter(
    rng: np.random.Generator,
    bounds: tuple[float, float, float, float],
    radii: np.ndarray,
    gaps: np.ndarray,
    placed: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Random sequential placement of discs with ``radii`` (largest first), each ``gaps`` clear of all kept discs.

    ``placed`` holds centres ``(N, 2)`` and radii of discs already there.  Returns the centres of the
    new discs and their indices into ``radii``.
    """
    x0, y0, x1, y1 = bounds
    centres = rng.uniform((x0, y0), (x1, y1), (len(radii), 2))
    kept_xy, kept_r = np.empty((len(placed[0]) + len(radii), 2)), np.empty(len(placed[0]) + len(radii))
    n = len(placed[0])
    kept_xy[:n], kept_r[:n] = placed
    kept: list[int] = []
    for i in np.argsort(-radii, kind="stable").tolist():
        if (np.hypot(*(kept_xy[:n] - centres[i]).T) < kept_r[:n] + radii[i] + gaps[i]).any():
            continue
        kept_xy[n], kept_r[n] = centres[i], radii[i]
        n += 1
        kept.append(i)
    return centres[kept].reshape(-1, 2), np.array(kept, dtype=int)


def _tries(p: AnimalParams, per_scale_sq: float, inner_area: float) -> int:
    return max(1, round(per_scale_sq * inner_area / p.scale_mm**2))


def _giraffe(p: AnimalParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    x0, y0, x1, y1 = inner.bounds
    nx, ny = max(1, round((x1 - x0) / p.scale_mm)), max(1, round((y1 - y0) / p.scale_mm))
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny))
    grid = np.column_stack([ix.ravel(), iy.ravel()]).astype(float)
    offsets = 0.5 + GIRAFFE_JITTER * (rng.random(grid.shape) - 0.5)
    seeds = np.array([x0, y0]) + (grid + offsets) * np.array([(x1 - x0) / nx, (y1 - y0) / ny])
    cells = _voronoi(seeds, inner)
    for _ in range(GIRAFFE_RELAX):
        cells = _voronoi(shapely.get_coordinates(shapely.centroid(cells)), inner)

    orders = np.arange(GIRAFFE_HARMONICS[0], GIRAFFE_HARMONICS[1] + 1)
    patches = []
    for cell in shapely.buffer(cells, -p.line_mm / 2, join_style="mitre"):
        if cell.is_empty:
            continue
        ring = np.array(cell.segmentize(p.scale_mm / 40).exterior.coords[:-1])
        centre = np.array(cell.centroid.coords[0])
        offset = ring - centre
        reach = np.hypot(*offset.T)
        theta = np.arctan2(offset[:, 1], offset[:, 0])
        extra = p.scale_mm * rng.uniform(*GIRAFFE_EXTRA)
        pull = extra * (0.5 + 0.5 * _harmonics(rng, theta, orders, 1.0))
        # Moving outline points along rays to the centroid of a convex cell keeps the patch simple and inside it.
        keep = np.maximum(reach - pull, 0.05 * reach) / reach
        patches.append(ShapelyPolygon(centre + offset * keep[:, None]))
    radius = fillet_radius(GIRAFFE_CORNER * p.scale_mm, p.min_gap_mm)
    return open_holes(patches, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.line_mm)


def _voronoi(seeds: np.ndarray, inner: ShapelyPolygon) -> np.ndarray:
    """Voronoi cells of ``seeds`` clipped to ``inner``."""
    if len(seeds) < 2:
        return np.array([inner])
    diagram = shapely.voronoi_polygons(MultiPoint(seeds), extend_to=inner, ordered=True)
    return shapely.intersection(np.array(diagram.geoms), inner)


def _rosette(rng: np.random.Generator, cx: float, cy: float, radius: float, line_mm: float) -> list[ShapelyPolygon]:
    """Ring of tapering crescent fragments around ``(cx, cy)``, broken by gaps >= ``line_mm`` wide."""
    count = int(rng.integers(ROSETTE_FRAGMENTS[0], ROSETTE_FRAGMENTS[1] + 1))
    thick = ROSETTE_THICK * radius
    innermost = radius * (1 - ROSETTE_WOBBLE) - thick * (1 + ROSETTE_THICK_JITTER) / 2
    # The break angle spans line_mm at the innermost radius; the tapered ends only widen it.
    gap = 2 * math.asin(min(1.0, line_mm / (2 * innermost)))
    spans = (2 * math.pi - count * gap) * rng.dirichlet(np.full(count, 4.0))
    starts = rng.uniform(0, 2 * math.pi) + np.concatenate([[0.0], np.cumsum(spans + gap)[:-1]])
    s = np.linspace(0, 1, BLOB_POINTS)
    thetas = starts[:, None] + spans[:, None] * s
    mids = radius * (1 + _harmonics(rng, thetas.ravel(), np.arange(2, 4), ROSETTE_WOBBLE).reshape(thetas.shape))
    fragments = []
    for theta, mid in zip(thetas, mids, strict=True):
        half = thick * (1 + ROSETTE_THICK_JITTER * rng.uniform(-1, 1)) / 2 * np.sin(math.pi * s) ** ROSETTE_TAPER
        r = np.concatenate([mid + half, (mid - half)[::-1]])
        t = np.concatenate([theta, theta[::-1]])
        fragments.append(ShapelyPolygon(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])).buffer(0))
    return fragments


def _marks(p: AnimalParams, shapes: list[ShapelyPolygon]) -> list[Polygon]:
    """Open scattered marks and drop the smaller of any two holes closer than ``line_mm``."""
    radius = fillet_radius(0.0, p.min_gap_mm)
    holes = open_holes(shapes, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.line_mm)
    return [holes[i] for i in separated([ShapelyPolygon(h) for h in holes], p.line_mm)]


def _clipped(shapes: list[ShapelyPolygon], inner: ShapelyPolygon) -> list[ShapelyPolygon]:
    return [s for s in shapely.intersection(np.array(shapes, dtype=object), inner) if not s.is_empty]


def _leopard(p: AnimalParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    bounds, area, s = inner.bounds, inner.area, p.scale_mm
    n = _tries(p, ROSETTE_TRIES, area)
    rings = s * rng.uniform(*ROSETTE_RADIUS, n)
    outer = rings * (1 + ROSETTE_WOBBLE) + ROSETTE_THICK * rings * (1 + ROSETTE_THICK_JITTER) / 2
    gaps = p.line_mm + MARK_GAP * s * rng.random(n)
    centres, kept = _scatter(rng, bounds, outer, gaps, NOTHING_PLACED)
    shapes = [frag for (cx, cy), r in zip(centres, rings[kept], strict=True) for frag in _rosette(rng, cx, cy, r, p.line_mm)]

    m = _tries(p, LEOPARD_SPOT_TRIES, area)
    spots = s * rng.uniform(*LEOPARD_SPOT_RADIUS, m)
    spot_gaps = p.line_mm + MARK_GAP * s * rng.random(m)
    spot_xy, spot_kept = _scatter(rng, bounds, spots * (1 + LEOPARD_SPOT_WOBBLE), spot_gaps, (centres, outer[kept]))
    shapes += [_blob(rng, x, y, r, LEOPARD_SPOT_WOBBLE) for (x, y), r in zip(spot_xy, spots[spot_kept], strict=True)]
    return _marks(p, _clipped(shapes, inner))


def _cheetah(p: AnimalParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    n = _tries(p, CHEETAH_TRIES, inner.area)
    radii = p.scale_mm * rng.uniform(*CHEETAH_RADIUS, n)
    gaps = p.line_mm + MARK_GAP * p.scale_mm * rng.random(n)
    centres, kept = _scatter(rng, inner.bounds, radii * (1 + CHEETAH_WOBBLE), gaps, NOTHING_PLACED)
    spots = [_blob(rng, x, y, r, CHEETAH_WOBBLE) for (x, y), r in zip(centres, radii[kept], strict=True)]
    return _marks(p, _clipped(spots, inner))


def _ragged(
    rng: np.random.Generator, centre: np.ndarray, radius: float, aspect: float, layer: Scatter, line_mm: float
) -> ShapelyPolygon:
    """Star-shaped patch with lobes and a ragged fringe, stretched by ``aspect``, black notches >= ``line_mm`` wide.

    It lies between ``radius * (1 - wobble) / sqrt(aspect)`` and ``radius * (1 + wobble) * sqrt(aspect)``
    from the centre.
    """
    cx, cy = centre
    theta = np.linspace(0, 2 * math.pi, RAGGED_POINTS, endpoint=False)
    orders = np.arange(layer.harmonics[0], layer.harmonics[1] + 1)
    weights = rng.dirichlet(np.ones(len(orders))) / orders**layer.decay
    amplitudes = layer.wobble * weights / weights.sum()
    phases = rng.uniform(0, 2 * math.pi, len(orders))
    r = radius * (1 + (amplitudes[:, None] * np.cos(orders[:, None] * theta + phases[:, None])).sum(axis=0))
    patch = ShapelyPolygon(np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta)]))
    stretch = math.sqrt(aspect)
    patch = affinity.rotate(affinity.scale(patch, stretch, 1 / stretch, origin=(cx, cy)), rng.uniform(0, 180), origin=(cx, cy))
    # Closing stays inside the convex hull, so within the outer bound.
    close = line_mm / 2
    return patch.buffer(close, quad_segs=8).buffer(-close, quad_segs=8)


def _scattered(p: AnimalParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    """Cow patches or dalmatian spots: random sequential placement, largest first, layer after layer.

    A candidate whose bounding circle clears every kept one is kept; otherwise an ``exact`` layer builds
    its outline and keeps it if it stays ``line_mm`` plus its random gap clear of the overlapping neighbours.
    """
    shapes: list[ShapelyPolygon] = []
    xy: list[np.ndarray] = []
    rs: list[float] = []
    cs: list[float] = []
    x0, y0, x1, y1 = inner.bounds
    largest = PATCH_REACH_CAP * min(x1 - x0, y1 - y0)
    for layer in SCATTERS[p.skin]:
        n = _tries(p, layer.tries, inner.area)
        aspects = rng.uniform(*layer.aspect, n)
        spread = (1 + layer.wobble) * np.sqrt(aspects)
        radii = np.minimum(p.scale_mm * np.exp(rng.uniform(*np.log(layer.radius), n)), largest / spread)
        reach = radii * spread
        core = radii * (1 - layer.wobble) / np.sqrt(aspects)
        gaps = p.line_mm + layer.gap * p.scale_mm * rng.random(n)
        centres = rng.uniform((x0, y0), (x1, y1), (n, 2))
        for i in np.argsort(-radii, kind="stable").tolist():
            dist = np.hypot(*(np.reshape(xy, (-1, 2)) - centres[i]).T)
            near = np.flatnonzero(dist < np.array(rs) + reach[i] + gaps[i])
            if near.size and (not layer.exact or (dist[near] < np.array(cs)[near] + core[i] + gaps[i]).any()):
                continue
            shape = _ragged(rng, centres[i], radii[i], aspects[i], layer, p.line_mm)
            if near.size and (shapely.distance(shape, np.array([shapes[j] for j in near.tolist()])) < gaps[i]).any():
                continue
            shapes.append(shape)
            xy.append(centres[i])
            rs.append(reach[i])
            cs.append(core[i])
    return _marks(p, _clipped(shapes, inner))


def _zebra_field(p: AnimalParams, rng: np.random.Generator, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``cos(phase) - cos(pi * duty)`` on the grid ``x`` (columns) by ``y`` (rows): white where >= 0."""
    lam = p.scale_mm
    xx, yy = np.meshgrid(x, y)
    tilt = math.radians(rng.uniform(-ZEBRA_TILT_DEG, ZEBRA_TILT_DEG))
    across = xx * math.cos(tilt) + yy * math.sin(tilt)
    warp = np.zeros_like(xx)
    duty_wave = np.zeros_like(xx)
    for target in (warp, duty_wave):
        for _ in range(ZEBRA_WAVES):
            k = 2 * math.pi / (lam * rng.uniform(*ZEBRA_WARP_PERIOD))
            angle, phase = rng.uniform(0, 2 * math.pi, 2)
            target += np.sin(k * (xx * math.cos(angle) + yy * math.sin(angle)) + phase) / (ZEBRA_WAVES * k)
    # Each wave's slope is at most 1 / ZEBRA_WAVES before scaling, so |grad warp| <= ZEBRA_BEND.
    phase = 2 * math.pi / lam * (across + ZEBRA_BEND * warp)
    x0, x1, y0, y1 = x[0], x[-1], y[0], y[-1]
    forks = max(1, round((x1 - x0) * (y1 - y0) / (ZEBRA_FORK_AREA * lam**2)))
    reach = np.full(forks * ZEBRA_FORK_CANDIDATES, ZEBRA_FORK_SPACING * lam / 2)
    cores, _ = _scatter(rng, (x0, y0, x1, y1), reach, np.zeros_like(reach), NOTHING_PLACED)
    for cx, cy in cores[:forks]:
        phase += rng.choice((-1.0, 1.0)) * np.arctan2(yy - cy, xx - cx)
    swing = duty_wave / np.abs(duty_wave).max()
    duty = (ZEBRA_DUTY[0] + ZEBRA_DUTY[1]) / 2 + (ZEBRA_DUTY[1] - ZEBRA_DUTY[0]) / 2 * swing
    return np.cos(phase) - np.cos(math.pi * duty)


def _zebra(p: AnimalParams, rng: np.random.Generator, inner: ShapelyPolygon) -> list[Polygon]:
    x0, y0, x1, y1 = inner.bounds
    margin = 2 * p.line_mm  # stripes run past the frame edge, so the closing never leaves slivers along it
    x = np.arange(x0 - margin, x1 + margin + ZEBRA_RASTER_MM, ZEBRA_RASTER_MM)
    y = np.arange(y0 - margin, y1 + margin + ZEBRA_RASTER_MM, ZEBRA_RASTER_MM)
    field = _zebra_field(p, rng, x, y)
    polys, offsets = contour_generator(x, y, field, fill_type=FillType.OuterOffset).filled(0.0, math.inf)
    white = shapely.MultiPolygon(
        [ShapelyPolygon(points[o[0] : o[1]], [points[a:b] for a, b in zip(o[1:-1], o[2:])]) for points, o in zip(polys, offsets, strict=True)]
    ).buffer(0)
    close = p.line_mm / 2 + ZEBRA_RASTER_MM / 2
    white = white.buffer(close, quad_segs=8).buffer(-close, quad_segs=8).intersection(inner)
    radius = fillet_radius(0.0, p.min_gap_mm)
    return open_holes([white], inset_mm=0.0, radius_mm=radius, min_feature_mm=p.line_mm)


def _snake(p: AnimalParams, inner: ShapelyPolygon) -> list[Polygon]:
    a = SNAKE_SCALE * p.scale_mm
    b = SNAKE_ASPECT * a
    dw, dh = SNAKE_DIAMOND[0] * a, SNAKE_DIAMOND[1] * b
    x0, y0, x1, y1 = inner.bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    scale_centres = _centred_lattice(a, b, (x1 - x0) / 2, (y1 - y0) / 2)
    diamond_centres = _centred_lattice(dw, dh, (x1 - x0) / 2, (y1 - y0) / 2)

    def rhombus(d: float) -> ShapelyPolygon:
        return ShapelyPolygon([(dw * d, 0), (0, dh * d), (-dw * d, 0), (0, -dh * d)])

    ring = rhombus(SNAKE_RING[1]).difference(rhombus(SNAKE_RING[0]))
    dark = shapely.union_all([affinity.translate(ring, cx + x, cy + y) for x, y in diamond_centres])
    u, v = scale_centres[:, 0] / dw, scale_centres[:, 1] / dh
    shade = np.minimum(
        np.abs(u - np.round(u)) + np.abs(v - np.round(v)),
        np.abs(u - 0.5 - np.round(u - 0.5)) + np.abs(v - 0.5 - np.round(v - 0.5)),
    )
    factors = np.where(shade > SNAKE_OUTLINE, SNAKE_GROUND, 1.0)
    cell = ShapelyPolygon([(a / 2, 0), (0, b / 2), (-a / 2, 0), (0, -b / 2)]).buffer(-p.line_mm / 2, join_style="mitre")
    scales = [
        affinity.translate(affinity.scale(cell, f, f, origin=(0, 0)), cx + x, cy + y)
        for (x, y), f in zip(scale_centres, factors, strict=True)
    ]
    radius = fillet_radius(SNAKE_CORNER * a, p.min_gap_mm)
    light = shapely.difference(np.array(_clipped(scales, inner), dtype=object), dark)
    return open_holes(light, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.line_mm)


def _centred_lattice(a: float, b: float, half_w: float, half_h: float) -> np.ndarray:
    """Points ``(i a, j b)`` and ``((i + 1/2) a, (j + 1/2) b)`` around the origin, reaching one step past ``half_w, half_h``."""
    nx, ny = math.ceil(half_w / a) + 1, math.ceil(half_h / b) + 1
    i, j = (g.ravel() for g in np.meshgrid(np.arange(-nx, nx + 1), np.arange(-ny, ny + 1)))
    return np.concatenate([np.column_stack([i * a, j * b]), np.column_stack([(i + 0.5) * a, (j + 0.5) * b])])


def generate(params: AnimalParams) -> Pattern:
    """Build the animal-skin pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    rng = np.random.default_rng(p.seed)
    match p.skin:
        case "giraffe":
            holes = _giraffe(p, rng, inner)
        case "leopard":
            holes = _leopard(p, rng, inner)
        case "zebra":
            holes = _zebra(p, rng, inner)
        case "snake":
            holes = _snake(p, inner)
        case "cheetah":
            holes = _cheetah(p, rng, inner)
        case "cow" | "cow_spotted" | "dalmatian":
            holes = _scattered(p, rng, inner)
    meta: dict[str, object] = {
        "skin": p.skin,
        "scale_mm": round(p.scale_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "animal", meta)
