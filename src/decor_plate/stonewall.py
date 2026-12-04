"""Stone masonry and paving: white stones set in a network of black joints.

Every masonry style builds a tiling of stone cells (some stones already trimmed inside their cell:
rounded, chamfered or jittered) and turns it into holes with ``cells_to_holes``: each cell is inset
by half the joint, so neighbouring stones stay ``joint_mm`` apart and the joint network, which reaches
the frame everywhere, stays one connected black region. Stones too small to keep a rule-abiding hole
after the inset and opening stay solid joint.

Styles follow traditional walling and paving:

- ``ashlar``: random coursed ashlar - squared, dressed rectangular stones in horizontal courses whose
  heights vary from course to course, stones of random length, some stones of the taller courses laid
  as two thin stones stacked; every vertical joint is kept clear of the joints in the course below
  ("cross the joints")
  (https://en.wikipedia.org/wiki/Ashlar, https://ncert.nic.in/vocational/pdf/jeas101.pdf,
  https://cementconcrete.org/buildings/building-materials/stone-masonry/1959).
- ``rubble``: uncoursed random rubble - undressed, rounded field stones of very mixed sizes, the large
  ones set first and the gaps filled with small spalls, in wide, irregular mortar joints
  (https://www.britannica.com/technology/rubble-masonry, https://teara.govt.nz/en/diagram/8066/rubble-construction).
- ``cobble``: segmental arc paving (Segmentbogenpflaster) - rounded near-cubic setts laid in rows of
  shallow arcs, side by side in columns, every joint radial to its arc
  (https://neuelandschaft.de/artikel/junge-landschaft-galabau-wissen-mathematik-mit-steinen-bogenpflaster-8125,
  https://citadelstone.us/fan-pattern-paving).
- ``flagstone``: crazy paving - large angular flags of random shape, many of them broken again along
  straight cracks, with narrow even joints (https://en.wikipedia.org/wiki/Crazy_paving,
  https://www.pavingexpert.com/random01).
- ``drystone``: a mortarless field wall - roughly horizontal, uneven courses of irregular stones that
  get larger towards the foot, every stone crossing a joint below, and small chinking stones (pinnings)
  wedged into the gaps where stone corners do not meet
  (https://thestonetrust.org/wp-content/uploads/2020/07/Dry-stone-walling-basic-guide-3-2020.pdf,
  http://www.dswales.org.uk/files/Guide%20to%20inspecting%20English.pdf).
- ``opus_incertum``: Roman facing of small, roughly fist-sized irregular stones of similar size, rough
  polygons with knocked-off corners set at random in thick mortar
  (https://en.wikipedia.org/wiki/Opus_incertum, http://www.ostia-antica.org/dict/topics/masonry/glossary.htm).

The irregular styles (rubble, flagstone, opus incertum) pack random discs of the style's stone sizes
largest first and split the plane into their power diagram (https://en.wikipedia.org/wiki/Power_diagram),
computed from the lower convex hull of the lifted disc centres; every power cell contains its disc, so
every stone keeps at least the size of its disc.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy.spatial import ConvexHull
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import split

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

Masonry = Literal["ashlar", "rubble", "cobble", "flagstone", "drystone", "opus_incertum"]

HOLE_MARGIN_MM = 0.1
"""Extra stone width beyond joint and fillet so the smallest designed stone keeps a visible hole."""

DIVIDE_TRIES = 12
"""Random lengths tried per stone when looking for one whose joint clears the joints of the course below."""

ASHLAR_COURSE = (0.5, 1.0)
"""Course height range of ``ashlar``, per ``stone_mm``."""

ASHLAR_LENGTH = (1.0, 2.6)
"""Ashlar stone length range, per course height."""

ASHLAR_STACK_COURSE = 0.8
"""Courses at least this tall (per ``stone_mm``) may hold two thin stones stacked in place of one."""

ASHLAR_STACK_PROBABILITY = 0.5
"""Chance that a short enough stone of a tall course is laid as two stacked thin stones."""

ASHLAR_STACK_LENGTH = 2.0
"""Longest stone (per course height) that may be laid as a stack."""

ASHLAR_STACK_SPLIT = (0.4, 0.6)
"""Height range of the upper stacked stone, per course height."""

BOND_CLEAR = 0.3
"""Minimum horizontal distance of a vertical joint from the joints of the course below, per course height."""

COBBLE_ROW = 0.6
"""Row height of ``cobble`` setts, per ``stone_mm``."""

COBBLE_LENGTH = (0.5, 1.0)
"""Sett length range along the arc, per ``stone_mm``."""

ARC_CHORD = 4.0
"""Chord (column width) of one paving arc, per ``stone_mm``."""

ARC_RADIUS = 1.0
"""Arc radius per chord (a 60 degree segmental arc)."""

ARC_SAMPLES = 32
"""Points per paving arc."""

COBBLE_ROUND = 0.3
"""Corner radius of a sett, per row height."""

COBBLE_JITTER = 0.08
"""Maximum extra inset of a hand-set sett, per row height."""

RUBBLE_RADIUS = (0.15, 0.75)
"""Disc radius range of ``rubble`` stones, per ``stone_mm``."""

RUBBLE_ROUND = 0.5
"""Corner radius of a rubble stone, per its disc radius."""

RUBBLE_JITTER = 0.15
"""Maximum extra inset of a rubble stone (uneven mortar joints), per its disc radius."""

FLAG_RADIUS = (0.45, 1.0)
"""Disc radius range of ``flagstone`` flags before cracking, per ``stone_mm``."""

FLAG_CRACKS = 2
"""Crack attempts per flag."""

FLAG_CRACK_PROBABILITY = 0.6
"""Chance of each crack attempt."""

FLAG_MIN_PIECE = 0.18
"""Minimum inradius of a cracked flag piece, per ``stone_mm``."""

OPUS_RADIUS = (0.28, 0.4)
"""Disc radius range of ``opus_incertum`` stones, per ``stone_mm``."""

OPUS_CHAMFER_PROBABILITY = 0.5
"""Chance that an opus incertum stone corner is knocked off."""

OPUS_CHAMFER = (0.15, 0.4)
"""Knocked-off corner leg range, per adjacent edge length."""

OPUS_JITTER = 0.08
"""Maximum extra inset of an opus incertum stone (thick, uneven mortar), per its disc radius."""

PACKING_ATTEMPTS = 5.0
"""Disc placement attempts per smallest-disc area of the packed region."""

DRY_COURSE = (0.5, 1.0)
"""Course height range of ``drystone``, per ``stone_mm`` (scaled by the grading)."""

DRY_GRADE = 0.35
"""Drystone courses grow linearly by this fraction of their size from the top to the foot of the wall."""

DRY_LENGTH = (0.8, 2.0)
"""Drystone stone length range, per course height."""

DRY_WAVE = 0.12
"""Maximum vertical offset of a course bed's kinks, per the smaller adjacent course height."""

DRY_KINK = (0.5, 1.2)
"""Spacing range of a course bed's kinks, per ``stone_mm``."""

DRY_TILT = 0.15
"""Maximum lean of a drystone joint (horizontal offset top to bottom), per course height."""

DRY_CHINK_PROBABILITY = 0.55
"""Chance that the stones meeting at a joint end leave a gap filled by a chinking stone."""

DRY_CHINK = (0.25, 0.45)
"""Chink gap leg range along the bed and the joint, per course height."""

DRY_CHINK_MARGIN_MM = 0.4
"""Extra inradius a chinking gap needs beyond the smallest hole; tighter gaps are left closed."""

SMALLEST_STONE: dict[str, float] = {
    "ashlar": min(ASHLAR_COURSE[0], ASHLAR_STACK_SPLIT[0] * ASHLAR_STACK_COURSE),
    "rubble": 2 * RUBBLE_RADIUS[0] * (1 - RUBBLE_JITTER),
    "cobble": min(COBBLE_ROW * math.cos(math.asin(1 / (2 * ARC_RADIUS))), COBBLE_LENGTH[0]) - COBBLE_JITTER * COBBLE_ROW,
    "flagstone": 2 * FLAG_RADIUS[0],
    "drystone": DRY_COURSE[0] * (1 - DRY_GRADE / 2) * (1 - 2 * DRY_WAVE),
    "opus_incertum": 2 * OPUS_RADIUS[0] * (1 - OPUS_JITTER),
}
"""Width of each style's smallest designed stone per unit ``stone_mm`` (knocked-off corners are guarded)."""

STONES_ACROSS_MIN = 2.0
"""The inner area must be at least this many stones across in both directions."""


@dataclass(frozen=True)
class StonewallParams:
    masonry: Masonry = "ashlar"  # ashlar | rubble | cobble (arc setts) | flagstone (crazy paving) | drystone | opus_incertum
    stone_mm: float = 22.0  # nominal stone size: ashlar course height, cobble sett length, flag size, ...
    joint_mm: float = 2.0  # width of the black joint between neighbouring stones
    seed: int = 0  # random seed of stone sizes and placement
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _radius(p: StonewallParams) -> float:
    return fillet_radius(0.0, p.min_gap_mm)


def _keep_inset(p: StonewallParams) -> float:
    """Inset that must leave a stone non-empty for it to keep a rule-abiding hole."""
    return p.joint_mm / 2 + _radius(p) + HOLE_MARGIN_MM / 2


def _validate(p: StonewallParams) -> None:
    if p.joint_mm < p.min_feature_mm:
        raise ValueError(
            f"joint_mm {p.joint_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use joint_mm >= {p.min_feature_mm:g}"
        )
    smallest = (p.joint_mm + 2 * _radius(p) + HOLE_MARGIN_MM) / SMALLEST_STONE[p.masonry]
    if p.stone_mm < smallest:
        raise ValueError(
            f"stone_mm {p.stone_mm:g} is too small for masonry {p.masonry!r} with joint {p.joint_mm:g} mm: its smallest"
            f" stones would close up; use stone_mm >= {math.ceil(smallest * 10) / 10:g} or a thinner joint"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    largest = min(x1 - x0, y1 - y0) / STONES_ACROSS_MIN
    if p.stone_mm > largest:
        raise ValueError(
            f"stone_mm {p.stone_mm:g} is too large for the {x1 - x0:g} x {y1 - y0:g} mm inner area;"
            f" use stone_mm <= {math.floor(largest * 10) / 10:g}"
        )


def _divide(
    start: float,
    end: float,
    lo: float,
    hi: float,
    rng: np.random.Generator,
    *,
    avoid: Sequence[float] = (),
    clear: float = 0.0,
    grade: float = 0.0,
) -> list[float]:
    """Cut positions (``start`` and ``end`` included) splitting ``[start, end]`` into lengths in ``[lo, hi]``.

    Lengths are scaled by ``1 + grade * (t - 1/2)`` at relative position ``t``; cuts keep ``clear`` away from
    ``avoid`` whenever one of ``DIVIDE_TRIES`` random lengths allows it. Needs ``hi >= 2 * lo``.
    """
    avoided = np.asarray(avoid, dtype=float)
    cuts, pos = [start], start
    while True:
        scale = 1.0 + grade * ((pos - start) / (end - start) - 0.5)
        low, high = lo * scale, hi * scale
        if end - pos <= high:
            break
        options = pos + rng.uniform(low, min(high, end - pos - low), DIVIDE_TRIES)
        if avoided.size:
            clean = np.min(np.abs(options[:, None] - avoided[None, :]), axis=1) >= clear
            options = options[clean] if clean.any() else options
        pos = float(options[0])
        cuts.append(pos)
    cuts.append(end)
    return cuts


def _ashlar(p: StonewallParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Rectangular stones in courses of random height, joints crossed course to course.

    In tall courses some shorter stones are laid as two thin stones stacked, as in random range ashlar.
    """
    x0, y0, x1, y1 = inner.bounds
    ys = _divide(y0, y1, ASHLAR_COURSE[0] * p.stone_mm, ASHLAR_COURSE[1] * p.stone_mm, rng)
    cells: list[BaseGeometry] = []
    below: list[float] = []
    for top, bottom in zip(ys, ys[1:]):
        h = bottom - top
        xs = _divide(x0, x1, ASHLAR_LENGTH[0] * h, ASHLAR_LENGTH[1] * h, rng, avoid=below, clear=BOND_CLEAR * h)
        for a, b in zip(xs, xs[1:]):
            stack, split_at = rng.random() < ASHLAR_STACK_PROBABILITY, top + rng.uniform(*ASHLAR_STACK_SPLIT) * h
            if stack and h >= ASHLAR_STACK_COURSE * p.stone_mm and b - a <= ASHLAR_STACK_LENGTH * h:
                cells += [shapely.box(a, top, b, split_at), shapely.box(a, split_at, b, bottom)]
            else:
                cells.append(shapely.box(a, top, b, bottom))
        below = xs[1:-1]
    return cells


def _rounded(cell: BaseGeometry, inset: float, corner: float) -> BaseGeometry:
    """``cell`` shrunk by ``inset`` with its corners rounded to radius ``corner`` (always inside ``cell``)."""
    return cell.buffer(-(inset + corner), join_style="mitre").buffer(corner)


def _cobble(p: StonewallParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Setts in rows of segmental arcs; columns of arcs side by side, one centred on the sheet."""
    x0, y0, x1, y1 = inner.bounds
    h = COBBLE_ROW * p.stone_mm
    chord = ARC_CHORD * p.stone_mm
    r = ARC_RADIUS * chord
    half = math.asin(chord / (2 * r))
    sag = r * (1 - math.cos(half))
    thetas = np.linspace(-half, half, ARC_SAMPLES)
    arc = np.column_stack([r * np.sin(thetas), r * (1 - np.cos(thetas))])  # crown at the origin, y down
    centre_x = p.width_mm / 2
    columns = range(math.floor((x0 - centre_x) / chord - 0.5), math.ceil((x1 - centre_x) / chord + 0.5) + 1)
    rows = range(math.floor(-sag / h) - 1, math.ceil((y1 - y0) / h) + 1)
    lo, hi = (f * p.stone_mm for f in COBBLE_LENGTH)
    cells: list[BaseGeometry] = []
    for i in columns:
        cx = centre_x + i * chord
        below: list[float] = []
        for k in rows:
            crown = y0 + k * h
            band = ShapelyPolygon(np.vstack([arc + (cx, crown), (arc + (cx, crown + h))[::-1]]))
            if not band.intersects(inner):
                below = []
                continue
            cuts = _divide(-half * r, half * r, lo, hi, rng, avoid=below, clear=BOND_CLEAR * h)
            below = cuts[1:-1]
            angles = [c / r for c in cuts]
            angles[0], angles[-1] = -half - 0.5, half + 0.5
            centre = np.array([cx, crown + r])
            for a, b in zip(angles, angles[1:]):
                rays = [centre + 3 * r * np.array([math.sin(t), -math.cos(t)]) for t in (a, b)]
                sett = band.intersection(ShapelyPolygon([centre, *rays]))
                inset = rng.uniform(0.0, COBBLE_JITTER * h)
                cells.append(_rounded(sett, inset, COBBLE_ROUND * h))
    return cells


def _pack_discs(
    bounds: tuple[float, float, float, float], rmin: float, rmax: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Non-overlapping discs placed by dart throwing, largest radius first, so small ones fill the gaps."""
    bx0, by0, bx1, by1 = bounds
    n = int(PACKING_ATTEMPTS * (bx1 - bx0) * (by1 - by0) / (math.pi * rmin * rmin))
    radii = np.sort(rmin * (rmax / rmin) ** rng.random(n))[::-1]  # log-uniform: plenty of small spalls
    points = np.column_stack([rng.uniform(bx0, bx1, n), rng.uniform(by0, by1, n)])
    size = 2 * rmax
    grid: dict[tuple[int, int], list[int]] = {}
    xs: list[float] = []
    ys: list[float] = []
    rs: list[float] = []
    for (x, y), r in zip(points.tolist(), radii.tolist()):
        gi, gj = int((x - bx0) // size), int((y - by0) // size)
        if any(
            (x - xs[k]) ** 2 + (y - ys[k]) ** 2 < (r + rs[k]) ** 2
            for di in (-1, 0, 1)
            for dj in (-1, 0, 1)
            for k in grid.get((gi + di, gj + dj), ())
        ):
            continue
        grid.setdefault((gi, gj), []).append(len(xs))
        xs.append(x)
        ys.append(y)
        rs.append(r)
    return np.column_stack([xs, ys]), np.array(rs)


def _clip(poly: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Convex polygon ``poly`` clipped to the half-plane ``normal . x <= offset``."""
    d = poly @ normal - offset
    if (d <= 0).all():
        return poly
    out = []
    for k in range(len(poly)):
        a, b, da, db = poly[k], poly[(k + 1) % len(poly)], d[k], d[(k + 1) % len(poly)]
        if da <= 0:
            out.append(a)
        if (da <= 0) != (db <= 0):
            out.append(a + (b - a) * (da / (da - db)))
    return np.array(out).reshape(-1, 2)


def _power_cells(
    centres: np.ndarray, radii: np.ndarray, bounds: tuple[float, float, float, float]
) -> list[tuple[int, ShapelyPolygon]]:
    """``(disc index, power cell)`` within ``bounds``; neighbours come from the lower hull of the lifted centres."""
    lifted = np.column_stack([centres, (centres**2).sum(axis=1) - radii**2])
    hull = ConvexHull(lifted)
    neighbours: list[set[int]] = [set() for _ in centres]
    for simplex in hull.simplices[hull.equations[:, 2] < 0].tolist():
        for a in simplex:
            neighbours[a].update(simplex)
    bx0, by0, bx1, by1 = bounds
    frame = np.array([(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], dtype=float)
    power = (centres**2).sum(axis=1) - radii**2
    cells = []
    for i, near in enumerate(neighbours):
        if not near:
            continue  # a redundant disc (impossible for disjoint discs) has no cell
        poly = frame
        for j in near - {i}:
            poly = _clip(poly, 2 * (centres[j] - centres[i]), power[j] - power[i])
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            cells.append((i, ShapelyPolygon(poly)))
    return cells


def _packed_cells(
    inner: ShapelyPolygon, radius_range: tuple[float, float], p: StonewallParams, rng: np.random.Generator
) -> tuple[list[tuple[int, ShapelyPolygon]], np.ndarray]:
    """Power cells of discs packed over ``inner`` (and a margin), with the disc radii."""
    rmin, rmax = (f * p.stone_mm for f in radius_range)
    x0, y0, x1, y1 = inner.bounds
    centres, radii = _pack_discs((x0 - rmax, y0 - rmax, x1 + rmax, y1 + rmax), rmin, rmax, rng)
    reach = 4 * rmax
    return _power_cells(centres, radii, (x0 - reach, y0 - reach, x1 + reach, y1 + reach)), radii


def _rubble(p: StonewallParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Power cells of a mixed-size disc packing, each shrunk unevenly and well rounded."""
    cells, radii = _packed_cells(inner, RUBBLE_RADIUS, p, rng)
    stones = []
    for i, cell in cells:
        inset = rng.uniform(0.0, RUBBLE_JITTER * radii[i])
        stones.append(_rounded(cell, inset, RUBBLE_ROUND * radii[i]))
    return stones


def _cracked(flag: ShapelyPolygon, p: StonewallParams, rng: np.random.Generator) -> list[ShapelyPolygon]:
    """``flag`` broken by up to ``FLAG_CRACKS`` straight cracks, never into pieces narrower than allowed."""
    keep = max(_keep_inset(p), FLAG_MIN_PIECE * p.stone_mm)
    pieces = [flag]
    for _ in range(FLAG_CRACKS):
        crack, angle = rng.random() < FLAG_CRACK_PROBABILITY, rng.uniform(0.0, math.pi)
        shift = rng.uniform(-0.25, 0.25, 2)
        if not crack:
            continue
        pieces.sort(key=lambda piece: -piece.area)
        largest = pieces[0]
        c = largest.centroid
        x0, y0, x1, y1 = largest.bounds
        reach = math.dist((x0, y0), (x1, y1))
        px, py = c.x + shift[0] * (x1 - x0), c.y + shift[1] * (y1 - y0)
        dx, dy = reach * math.cos(angle), reach * math.sin(angle)
        parts = [g for g in split(largest, LineString([(px - dx, py - dy), (px + dx, py + dy)])).geoms]
        if len(parts) > 1 and all(not part.buffer(-keep).is_empty for part in parts):
            pieces = parts + pieces[1:]
    return pieces


def _flagstone(p: StonewallParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Power cells of a disc packing of large flags, many broken along straight cracks."""
    cells, _ = _packed_cells(inner, FLAG_RADIUS, p, rng)
    return [piece for _, cell in cells for piece in _cracked(cell, p, rng)]


def _knocked(poly: np.ndarray, probability: float, legs: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """Convex polygon with random corners cut off, each leg a random fraction of its adjacent edge."""
    out = []
    n = len(poly)
    for k in range(n):
        v, prev, nxt = poly[k], poly[k - 1], poly[(k + 1) % n]
        cut, a, b = rng.random() < probability, rng.uniform(*legs), rng.uniform(*legs)
        out.extend([v + a * (prev - v), v + b * (nxt - v)] if cut else [v])
    return np.array(out)


def _opus_incertum(p: StonewallParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Power cells of a disc packing of similar small stones, corners knocked off, set in uneven mortar."""
    cells, radii = _packed_cells(inner, OPUS_RADIUS, p, rng)
    keep = _keep_inset(p)
    stones = []
    for i, cell in cells:
        ring = np.asarray(cell.exterior.coords)[:-1]
        knocked = ShapelyPolygon(_knocked(ring, OPUS_CHAMFER_PROBABILITY, OPUS_CHAMFER, rng))
        inset = rng.uniform(0.0, OPUS_JITTER * radii[i])
        stone = knocked if knocked.is_valid and not knocked.buffer(-(keep + inset)).is_empty else cell
        stones.append(stone.buffer(-inset, join_style="mitre"))
    return stones


def _bed(xs: Sequence[float], y: float, wave: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Kinked course bed through ``y``: kinks at ``xs`` offset vertically by up to ``wave``."""
    return np.asarray(xs, dtype=float), y + rng.uniform(-wave, wave, len(xs))


def _on(bed: tuple[np.ndarray, np.ndarray], x: float) -> np.ndarray:
    """Point of ``bed`` at ``x``."""
    return np.array([x, float(np.interp(x, *bed))])


def _bed_points(bed: tuple[np.ndarray, np.ndarray], a: float, b: float) -> list[tuple[float, float]]:
    """Points of ``bed`` from ``x = a`` to ``x = b`` (either direction), kinks included."""
    bx, by = bed
    inside = (bx > min(a, b)) & (bx < max(a, b))
    mid = list(zip(bx[inside].tolist(), by[inside].tolist()))
    pts = [(a, float(np.interp(a, bx, by))), *mid, (b, float(np.interp(b, bx, by)))]
    return pts if a <= b else [pts[0], *mid[::-1], pts[-1]]


def _drystone(p: StonewallParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Graded, uneven courses of leaning-jointed stones; chinking stones fill the gaps at joint ends."""
    x0, y0, x1, y1 = inner.bounds
    s = p.stone_mm
    ys = _divide(y0, y1, DRY_COURSE[0] * s, DRY_COURSE[1] * s, rng, grade=DRY_GRADE)
    heights = np.diff(ys)
    beds = [(np.array([x0, x1]), np.array([y0, y0]))]
    for k in range(1, len(ys) - 1):
        kinks = _divide(x0 - s, x1 + s, DRY_KINK[0] * s, DRY_KINK[1] * s, rng)
        beds.append(_bed(kinks, ys[k], DRY_WAVE * min(heights[k - 1], heights[k]), rng))
    beds.append((np.array([x0, x1]), np.array([y1, y1])))
    stones: list[BaseGeometry] = []
    below: list[float] = []
    for k, h in enumerate(heights.tolist()):
        top, bottom = beds[k], beds[k + 1]
        mids = _divide(x0, x1, DRY_LENGTH[0] * h, DRY_LENGTH[1] * h, rng, avoid=below, clear=BOND_CLEAR * h)
        below = mids[1:-1]
        lean = [0.0, *rng.uniform(-DRY_TILT, DRY_TILT, len(mids) - 2).tolist(), 0.0]
        ends = (  # joint x positions on the top and the bottom bed
            [m - t * h / 2 for m, t in zip(mids, lean)],
            [m + t * h / 2 for m, t in zip(mids, lean)],
        )
        course: list[BaseGeometry] = [
            ShapelyPolygon(_bed_points(top, ends[0][j], ends[0][j + 1]) + _bed_points(bottom, ends[1][j + 1], ends[1][j]))
            for j in range(len(mids) - 1)
        ]
        for j in range(1, len(mids) - 1):
            for end, bed in ((0, top), (1, bottom)):
                chink, legs = rng.random() < DRY_CHINK_PROBABILITY, rng.uniform(*DRY_CHINK, 3) * h
                if not chink:
                    continue
                corner, other = _on(bed, ends[end][j]), _on(beds[k + 1 - end], ends[1 - end][j])
                joint_len = math.dist(corner, other)
                side = corner + (other - corner) * min(legs[0], 0.4 * joint_len) / joint_len
                left = corner[0] - min(legs[1], 0.3 * (ends[end][j] - ends[end][j - 1]))
                right = corner[0] + min(legs[2], 0.3 * (ends[end][j + 1] - ends[end][j]))
                pair = course[j - 1].union(course[j])
                gap = ShapelyPolygon([*_bed_points(bed, left, right), tuple(side)]).intersection(pair)
                if gap.buffer(-(_keep_inset(p) + DRY_CHINK_MARGIN_MM)).is_empty:
                    continue
                course[j - 1], course[j] = course[j - 1].difference(gap), course[j].difference(gap)
                stones.append(gap)
        stones.extend(course)
    return stones


MASONRY: dict[str, Callable[[StonewallParams, ShapelyPolygon, np.random.Generator], list[BaseGeometry]]] = {
    "ashlar": _ashlar,
    "rubble": _rubble,
    "cobble": _cobble,
    "flagstone": _flagstone,
    "drystone": _drystone,
    "opus_incertum": _opus_incertum,
}


def generate(params: StonewallParams) -> Pattern:
    """Build the stone wall pattern; raises ``ValueError`` if the feature/gap or coverage rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    rng = np.random.default_rng(p.seed)
    cells = (cell.intersection(inner) for cell in MASONRY[p.masonry](p, inner, rng))
    holes = cells_to_holes(
        [cell for cell in cells if not cell.is_empty],
        line_mm=p.joint_mm,
        radius_mm=_radius(p),
        min_feature_mm=p.min_feature_mm,
    )
    material = 1.0 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"joint_mm {p.joint_mm:g} with stone_mm {p.stone_mm:g} leaves {material:.0%} material, outside"
            f" {low:.0%}..{high:.0%}; use {'a wider joint or smaller stones' if material < low else 'a thinner joint or larger stones'}"
        )
    meta: dict[str, object] = {
        "masonry": p.masonry,
        "stone_mm": round(p.stone_mm, 4),
        "joint_mm": round(p.joint_mm, 4),
        "seed": p.seed,
        "stones": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "stonewall", meta)
