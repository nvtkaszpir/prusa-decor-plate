"""Paper marbling (ebru, suminagashi): ink boundaries floated, dropped and combed, cut as dashed white bands.

Built with *mathematical marbling* (S. Lu, A. Jaffer, X. Jin, H. Zhao, X. Mao, "Mathematical
Marbling", IEEE CG&A 32(6), 2012, http://www.cad.zju.edu.cn/home/jin/cga2012/mmarbling.pdf and
https://people.csail.mit.edu/jaffer/Marbling/): every marbling tool is a closed-form,
area-preserving homeomorphism of the bath surface, so the boundaries between inks are polylines
whose points are pushed through each tool in turn:

* ink drop at ``C`` of radius ``r``: ``P' = C + (P - C) * sqrt(1 + r^2 / |P - C|^2)`` (older inks
  spread radially around the new circular drop); a bull's-eye of concentric rings is one drop
  whose inside already holds the ring boundaries;
* comb (parallel tines of spacing ``s`` moving along ``M``): ``P' = P + a * l / (d + l) * M``
  with ``d`` the distance from ``P`` to the nearest tine;
* wavy comb: ``P' = P + A sin(2 pi (P . N) / w + phi) * M``;
* circular tine around ``C`` of radius ``r``: rotation of ``P`` about ``C`` by an arc of
  ``a * l / (||P - C| - r| + l)``.

Polylines are refined (source-space midpoints) whenever a warped segment near the sheet grows
longer than ``STEP_MM``.  ``style`` follows the classic patterns of marbled endpapers (see e.g.
https://armaghrobinsonlibrary.co.uk/collections/exhibitions-past-present/marbled-papers and
https://www.metmuseum.org/perspectives/marbled-paper):

* ``stone`` (Turkish *battal* ebru): bull's-eye drops sprinkled one by one, each on the barest
  of a few random spots, the later ones squeezing the earlier into polygonal stones;
* ``nonpareil``: vertical stripes raked sideways back and forth (*gel-git*) by a coarse comb,
  then pulled up once by a comb at right angles: rows of slanted strokes, alternating per row;
* ``chevron``: horizontal stripes raked up and down by a gel-git comb: herringbone chevrons;
* ``bouquet``: a nonpareil drawn through once more with a serpentine (wavy) comb along the
  rows, which bends the strokes into fans;
* ``suminagashi`` (Japanese "floating ink"): a few centres each receiving many concentric
  rings (the first reaching every corner), the later rings pushing the earlier ones aside,
  then gently swirled by circular tines.

Why the contest rules hold:

* spacing: boundaries are processed newest ink first and sampled every ``STEP_MM``; a point is
  cut only if no point of an already cut band (other than the neighbouring dash of the same
  boundary) lies within ``band + min_feature + CLEAR_MARGIN_MM`` on a ``CELL_MM`` grid, the
  margin covering sampling and grid error, so compressed boundaries are thinned out and bands
  stay >= min_feature apart;
* gap width: every band is opened with a disk of radius >= min_gap / 2; sharp corners of a
  boundary (combed cusps) get a bridge instead of a band, which would wrap a thin black wedge;
* feature width: holes wrapping a black notch thinner than min_feature (hairpin bends) are
  dropped, and of two holes closer than min_feature (neighbouring dashes on a tight curl) only
  the larger is kept;
* connectivity: holes are disjoint, simply connected and inside the inner rectangle; closed
  boundaries are cut into dashes separated by black bridges, so the material is one region.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import (
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    notch_free,
    open_holes,
    separated,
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

STEP_MM = 0.25
"""Longest warped segment near the sheet; also the sampling step of the spacing test."""

CELL_MM = 0.25
"""Cell size of the occupancy grid of cut bands."""

CLEAR_MARGIN_MM = 0.75
"""Extra clearance of the spacing test: grid cell diagonal + half paint step + half test step."""

PAINT_STRIDE = 2
"""Every this many band samples (``PAINT_STRIDE * STEP_MM`` apart) mark their clearance disk."""

DASH_MM = 24.0
"""Target length of each white dash along a boundary."""

BRIDGE_MM = 2.0
"""Black bridge between consecutive dashes (raised to min_feature + ``BRIDGE_MARGIN_MM``)."""

BRIDGE_MARGIN_MM = 0.5
"""Bridges are cut at sample granularity; this keeps them >= min_feature."""

MIN_PIECE_BANDS = 2.5
"""Dashes and clipped pieces shorter than this many band widths are not cut (no stray dots)."""

CORNER_TURN_DEG = 60.0
"""A boundary turning more than this within one band width on either side gets a bridge across the corner."""

PAD_SPACINGS = 8.0
"""Boundaries are refined and kept only within this many spacings around the inner rectangle."""

MAX_SPLITS = 32
"""Refinement rounds per tool (each halves the too-long segments)."""

MIN_INNER_SPACINGS = 4.0
"""The inner rectangle must be at least this many spacings on each side."""

STONE_RADII = (2.0, 4.5)
"""``stone`` drop radius range in spacings."""

STONE_COVER = 1.4
"""``stone`` total drop area relative to the drop region (the inner rectangle grown by half the pad)."""

STONE_CANDIDATES = 12
"""``stone`` drops land at the candidate spot farthest from the existing boundaries (best candidate), filling bare bath."""

STONE_SUBSAMPLE = 8
"""Every this many boundary points are used to measure the candidates' distance to the boundaries."""

STRIPE_SPACINGS = 1.5
"""Combed styles start from straight stripes this many spacings apart, so steep combed flanks stay spaced."""

CHEVRON_COMB = (8.0, 6.0, 6.0)
"""``chevron`` gel-git comb (tine spacing, shift, falloff) in spacings across horizontal stripes."""

NONPAREIL_GELGIT = (8.0, 3.0, 3.0)
"""``nonpareil`` gel-git comb (tine spacing, shift, falloff) in spacings, raked sideways across vertical stripes."""

NONPAREIL_COMB = (6.0, 3.0, 2.5)
"""``nonpareil`` comb (tine spacing, shift, falloff) in spacings, pulled once up through the gel-git."""

BOUQUET_WAVE = (3.0, 16.0)
"""Serpentine comb (amplitude, wavelength) in spacings drawn along the ``bouquet`` rows."""

SUMI_CENTRES = (3, 5)
"""``suminagashi`` number of ink centres (inclusive range)."""

SUMI_RADII = (0.2, 0.45)
"""Radius range of later ``suminagashi`` centres and of the swirls, relative to the shorter inner side."""

SUMI_SWIRL = 4.0
"""Shift and falloff of the circular tines (swirls) in spacings."""

SUMI_SWIRLS = 2
"""Circular tines (gentle swirls) applied to the suminagashi rings."""

Style = Literal["stone", "nonpareil", "chevron", "bouquet", "suminagashi"]
Warp = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class MarblingParams:
    style: Style = "nonpareil"  # stone | nonpareil | chevron | bouquet | suminagashi
    spacing_mm: float = 5.0  # distance between neighbouring ink boundaries before combing
    band_mm: float = 2.0  # white band width of each ink boundary
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _clearance(p: MarblingParams) -> float:
    """Centreline distance the spacing test enforces between cut bands."""
    return p.band_mm + p.min_feature_mm + CLEAR_MARGIN_MM


def _validate(p: MarblingParams) -> None:
    min_band = 2 * fillet_radius(0.0, p.min_gap_mm)
    if p.band_mm < min_band:
        raise ValueError(f"band_mm must be >= {_round_up(min_band)} so bands survive the min_gap opening")
    if p.spacing_mm < _clearance(p):
        raise ValueError(
            f"spacing_mm >= {_round_up(_clearance(p))} needed (band_mm + min_feature_mm + {CLEAR_MARGIN_MM})"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if min(x1 - x0, y1 - y0) < MIN_INNER_SPACINGS * p.spacing_mm:
        raise ValueError(
            f"inner area must be >= {MIN_INNER_SPACINGS:g} * spacing_mm on each side; use a larger sheet or smaller spacing_mm"
        )


# --- marbling tools (Lu et al. 2012) -------------------------------------------------------------


def _drop(c: np.ndarray, r: float) -> Warp:
    def warp(p: np.ndarray) -> np.ndarray:
        q = p - c
        return c + q * np.sqrt(1 + r * r / (q * q).sum(axis=1, keepdims=True))

    return warp


def _comb(origin: np.ndarray, angle: float, spacing: float, shift: float, falloff: float) -> Warp:
    """Rigid comb of tines through ``origin + k * spacing * N`` moving along ``(cos angle, sin angle)``."""
    m = np.array([math.cos(angle), math.sin(angle)])
    n = np.array([-m[1], m[0]])

    def warp(p: np.ndarray) -> np.ndarray:
        d = np.mod((p - origin) @ n, spacing)
        d = np.minimum(d, spacing - d)
        return p + (shift * falloff / (d + falloff))[:, None] * m

    return warp


def _wave(angle: float, amplitude: float, wavelength: float, phase: float) -> Warp:
    m = np.array([math.cos(angle), math.sin(angle)])
    n = np.array([-m[1], m[0]])

    def warp(p: np.ndarray) -> np.ndarray:
        return p + (amplitude * np.sin(2 * math.pi * (p @ n) / wavelength + phase))[:, None] * m

    return warp


def _swirl(c: np.ndarray, r: float, shift: float, falloff: float) -> Warp:
    def warp(p: np.ndarray) -> np.ndarray:
        q = p - c
        rho = np.hypot(q[:, 0], q[:, 1])
        theta = shift * falloff / (np.abs(rho - r) + falloff) / rho
        cos, sin = np.cos(theta), np.sin(theta)
        return c + np.column_stack([q[:, 0] * cos - q[:, 1] * sin, q[:, 0] * sin + q[:, 1] * cos])

    return warp


def _circle(c: np.ndarray, r: float) -> np.ndarray:
    n = max(8, math.ceil(2 * math.pi * r / STEP_MM))
    t = np.linspace(0.0, 2 * math.pi, n + 1)
    t[-1] = 0.0  # closed curves repeat their first point exactly
    return c + r * np.column_stack([np.cos(t), np.sin(t)])


class _Bath:
    """Ink boundaries as one point array; ``ids`` tells the boundary of each point (creation order)."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray) -> None:
        self.lo, self.hi = lo, hi
        self.pts = np.empty((0, 2))
        self.ids = np.empty(0, dtype=np.int64)
        self.closed: list[bool] = []

    def add(self, curve: np.ndarray, closed: bool) -> None:
        self.pts = np.concatenate([self.pts, curve])
        self.ids = np.concatenate([self.ids, np.full(len(curve), len(self.closed))])
        self.closed.append(closed)

    def _long(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Warped segments ``a -> b`` longer than ``STEP_MM`` whose bounding box meets the bath."""
        return (
            (np.hypot(*(b - a).T) > STEP_MM)
            & (np.maximum(a, b) >= self.lo).all(axis=1)
            & (np.minimum(a, b) <= self.hi).all(axis=1)
        )

    def apply(self, warp: Warp) -> None:
        """Warp every boundary, bisecting (in source space) the segments near the sheet that grow too long.

        Boundaries pushed entirely out of the bath are forgotten.
        """
        src, ids = self.pts, self.ids
        out = warp(src)
        seg = np.flatnonzero((ids[:-1] == ids[1:]) & self._long(out[:-1], out[1:]))
        t0, t1 = np.zeros(len(seg)), np.ones(len(seg))
        sa, sb, da, db = src[seg], src[seg + 1], out[seg], out[seg + 1]
        new: list[tuple[np.ndarray, ...]] = []
        for _ in range(MAX_SPLITS):
            if not seg.size:
                break
            tm, sm = (t0 + t1) / 2, (sa + sb) / 2
            dm = warp(sm)
            new.append((seg, tm, dm))
            left, right = self._long(da, dm), self._long(dm, db)
            seg = np.concatenate([seg[left], seg[right]])
            t0, t1 = np.concatenate([t0[left], tm[right]]), np.concatenate([tm[left], t1[right]])
            sa, sb = np.concatenate([sa[left], sm[right]]), np.concatenate([sm[left], sb[right]])
            da, db = np.concatenate([da[left], dm[right]]), np.concatenate([dm[left], db[right]])
        if new:
            seg, tm, dm = (np.concatenate(part) for part in zip(*new, strict=True))
            order = np.lexsort((tm, seg))
            out = np.insert(out, seg[order] + 1, dm[order], axis=0)
            ids = np.insert(ids, seg[order] + 1, ids[seg[order]])
        near = ((out >= self.lo) & (out <= self.hi)).all(axis=1)
        keep = np.isin(ids, np.unique(ids[near]))
        self.pts, self.ids = out[keep], ids[keep]

    def drop_rings(self, c: np.ndarray, radii: list[float]) -> None:
        """Bull's-eye drop: one drop of the outermost radius holding concentric ring boundaries.

        The outer ring is added last, so it is cut first and older boundaries squeezed against it give way.
        """
        self.apply(_drop(c, max(radii)))
        for r in sorted(radii):
            self.add(_circle(c, r), closed=True)

    def curves(self) -> list[tuple[np.ndarray, bool]]:
        """Boundaries newest first with their closed flag."""
        cuts = np.flatnonzero(np.diff(self.ids)) + 1
        parts = zip(np.split(self.pts, cuts), np.split(self.ids, cuts), strict=True)
        return [(pts, self.closed[ids[0]]) for pts, ids in sorted(parts, key=lambda part: -part[1][0])]


# --- styles --------------------------------------------------------------------------------------


def _stripes(bath: _Bath, spacing: float, vertical: bool, rng: np.random.Generator) -> None:
    """Parallel straight ink boundaries across the whole bath."""
    axis = 0 if vertical else 1
    along = np.arange(bath.lo[1 - axis], bath.hi[1 - axis] + STEP_MM, STEP_MM)
    for offset in np.arange(bath.lo[axis] + rng.uniform(0, spacing), bath.hi[axis], spacing):
        line = np.empty((len(along), 2))
        line[:, axis], line[:, 1 - axis] = offset, along
        bath.add(line, closed=False)


def _comb_stroke(bath: _Bath, angle: float, comb: tuple[float, float, float], s: float, phase: float) -> None:
    """One stroke of a rigid comb moving along ``angle``; ``phase`` offsets the tines across the stroke."""
    tines, shift, falloff = comb
    normal = np.array([-math.sin(angle), math.cos(angle)])
    bath.apply(_comb(bath.lo + phase * normal, angle, tines * s, shift * s, falloff * s))


def _gelgit(bath: _Bath, angle: float, comb: tuple[float, float, float], s: float, rng: np.random.Generator) -> None:
    """Gel-git: a comb raked one way, then back the other way between the first strokes."""
    tines, shift, falloff = comb
    phase = rng.uniform(0, tines * s)
    _comb_stroke(bath, angle, (2 * tines, shift, falloff), s, phase)
    _comb_stroke(bath, angle, (2 * tines, -shift, falloff), s, phase + tines * s)


def _style_stone(bath: _Bath, s: float, rng: np.random.Generator) -> None:
    """Sprinkled bull's-eye drops; each lands at the best of a few random spots, the one farthest from any ink boundary."""
    mean_r2 = s * s * (STONE_RADII[0] ** 2 + STONE_RADII[0] * STONE_RADII[1] + STONE_RADII[1] ** 2) / 3
    lo, hi = bath.lo + PAD_SPACINGS * s / 2, bath.hi - PAD_SPACINGS * s / 2
    count = math.ceil(STONE_COVER * float(np.prod(hi - lo)) / (math.pi * mean_r2))
    for _ in range(count):
        candidates = rng.uniform(lo, hi, (STONE_CANDIDATES, 2))
        if len(bath.pts):
            gaps, _ = cKDTree(bath.pts[:: STONE_SUBSAMPLE]).query(candidates)
            candidates = candidates[[int(np.argmax(gaps))]]
        outer = rng.uniform(*STONE_RADII) * s
        bath.drop_rings(candidates[0], [outer - k * s for k in range(int(outer / s))])


def _style_chevron(bath: _Bath, s: float, rng: np.random.Generator) -> None:
    _stripes(bath, STRIPE_SPACINGS * s, False, rng)
    _gelgit(bath, math.pi / 2, CHEVRON_COMB, s, rng)


def _style_nonpareil(bath: _Bath, s: float, rng: np.random.Generator) -> None:
    _stripes(bath, STRIPE_SPACINGS * s, True, rng)
    _gelgit(bath, 0.0, NONPAREIL_GELGIT, s, rng)
    _comb_stroke(bath, -math.pi / 2, NONPAREIL_COMB, s, rng.uniform(0, NONPAREIL_COMB[0] * s))


def _style_bouquet(bath: _Bath, s: float, rng: np.random.Generator) -> None:
    _style_nonpareil(bath, s, rng)
    amplitude, wavelength = BOUQUET_WAVE
    bath.apply(_wave(0.0, amplitude * s, wavelength * s, rng.uniform(0, 2 * math.pi)))


def _style_suminagashi(bath: _Bath, s: float, rng: np.random.Generator) -> None:
    """The first centre's rings reach every corner of the sheet; later centres push into them."""
    lo, hi = bath.lo + PAD_SPACINGS * s, bath.hi - PAD_SPACINGS * s
    count = int(rng.integers(SUMI_CENTRES[0], SUMI_CENTRES[1] + 1))
    for k in range(count):
        c = rng.uniform(lo, hi)
        reach = float(np.hypot(*np.maximum(c - lo, hi - c))) if k == 0 else rng.uniform(*SUMI_RADII) * float(np.min(hi - lo))
        bath.drop_rings(c, [j * s for j in range(1, int(reach / s) + 2)])
    for _ in range(SUMI_SWIRLS):
        c = rng.uniform(lo, hi)
        r = rng.uniform(*SUMI_RADII) * float(np.min(hi - lo))
        bath.apply(_swirl(c, r, rng.choice([-1.0, 1.0]) * SUMI_SWIRL * s, SUMI_SWIRL * s))


STYLES: dict[str, Callable[[_Bath, float, np.random.Generator], None]] = {
    "stone": _style_stone,
    "nonpareil": _style_nonpareil,
    "chevron": _style_chevron,
    "bouquet": _style_bouquet,
    "suminagashi": _style_suminagashi,
}


# --- cutting -------------------------------------------------------------------------------------


def _runs(mask: np.ndarray) -> list[slice]:
    """Maximal runs of True in ``mask``."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [slice(a, b) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _arc(pts: np.ndarray) -> np.ndarray:
    """Cumulative arc length at each point."""
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])


def _near_corner(pts: np.ndarray, window_mm: float, gap_mm: float) -> np.ndarray:
    """Points within ``gap_mm`` (along the curve) of a sharp corner.

    A corner turns by more than ``CORNER_TURN_DEG`` within ``window_mm`` on either side; a band
    there would wrap a thin black wedge, so the curve gets a bridge across the corner instead.
    """
    k = math.ceil(window_mm / STEP_MM)
    near = np.zeros(len(pts), dtype=bool)
    if len(pts) <= 2 * k:
        return near
    a = pts[k:-k] - pts[: -2 * k]
    b = pts[2 * k :] - pts[k:-k]
    turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))
    s = _arc(pts)
    corners = s[k:-k][turn > math.radians(CORNER_TURN_DEG)]
    if corners.size:
        i = np.searchsorted(corners, s)
        left = corners[np.clip(i - 1, 0, corners.size - 1)]
        right = corners[np.clip(i, 0, corners.size - 1)]
        near = np.minimum(np.abs(s - left), np.abs(s - right)) <= gap_mm
    return near


def _dashes(pts: np.ndarray, closed: bool, dash_mm: float, bridge_mm: float, min_mm: float) -> list[np.ndarray]:
    """Split a polyline into dashes close to ``dash_mm`` separated by ``bridge_mm``, evenly over its length."""
    s = _arc(pts)
    length = float(s[-1])
    period = dash_mm + bridge_mm
    if closed:
        n = max(1, round(length / period))
        dash = length / n - bridge_mm
    else:
        n = max(1, round((length + bridge_mm) / period))
        dash = (length - (n - 1) * bridge_mm) / n
    if dash < min_mm:
        return []
    step = dash + bridge_mm
    return [pts[(s >= i * step) & (s <= i * step + dash)] for i in range(n)]


class _Clearance:
    """Occupancy grid of cut band centrelines grown by the clearance radius."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, radius: float) -> None:
        self.lo = lo - radius - CELL_MM
        shape = np.ceil((hi - self.lo + radius + CELL_MM) / CELL_MM).astype(int)
        self.taken = np.zeros(shape, dtype=bool)
        k = math.ceil(radius / CELL_MM)
        i, j = np.mgrid[-k : k + 1, -k : k + 1]
        disk = np.hypot(i, j) * CELL_MM <= radius
        self.disk = np.column_stack([i[disk], j[disk]])

    def _cells(self, pts: np.ndarray) -> np.ndarray:
        return np.floor((pts - self.lo) / CELL_MM).astype(int)

    def free(self, pts: np.ndarray) -> np.ndarray:
        c = self._cells(pts)
        return ~self.taken[c[:, 0], c[:, 1]]

    def paint(self, pts: np.ndarray) -> None:
        c = np.unique(self._cells(pts[::PAINT_STRIDE] if len(pts) > 1 else pts), axis=0)
        cells = (c[:, None, :] + self.disk[None]).reshape(-1, 2)
        self.taken[cells[:, 0], cells[:, 1]] = True


def _length(pts: np.ndarray) -> float:
    return float(np.hypot(*np.diff(pts, axis=0).T).sum())


def _centrelines(curves: list[tuple[np.ndarray, bool]], p: MarblingParams, lo: np.ndarray, hi: np.ndarray) -> list[np.ndarray]:
    """Dash centrelines kept by the spacing test, newest boundaries first."""
    bridge = max(BRIDGE_MM, p.min_feature_mm + BRIDGE_MARGIN_MM)
    shortest = MIN_PIECE_BANDS * p.band_mm
    grid = _Clearance(lo, hi, _clearance(p))
    kept: list[np.ndarray] = []
    for pts, closed in curves:
        usable = ((pts >= lo) & (pts <= hi)).all(axis=1) & ~_near_corner(pts, p.band_mm, bridge + p.band_mm / 2)
        whole = closed and bool(usable.all())
        pending: list[np.ndarray] = []
        for run in _runs(usable):
            for dash in _dashes(pts[run], whole, DASH_MM, bridge, shortest):
                pieces = [dash[r] for r in _runs(grid.free(dash)) if r.stop - r.start >= 2]
                pieces = [q for q in pieces if _length(q) >= shortest]
                for q in pending:
                    grid.paint(q)
                pending = pieces
                kept.extend(pieces)
        for q in pending:
            grid.paint(q)
    return kept


def _marble(p: MarblingParams) -> _Bath:
    """The bath around the inner rectangle after every tool of ``p.style``."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    pad = PAD_SPACINGS * p.spacing_mm
    bath = _Bath(np.array([x0 - pad, y0 - pad]), np.array([x1 + pad, y1 + pad]))
    STYLES[p.style](bath, p.spacing_mm, np.random.default_rng(p.seed))
    return bath


def generate(params: MarblingParams) -> Pattern:
    """Build the marbling pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    bath = _marble(p)

    margin = p.band_mm / 2
    lines = _centrelines(bath.curves(), p, np.array([x0 - margin, y0 - margin]), np.array([x1 + margin, y1 + margin]))
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    bands = shapely.intersection(
        shapely.buffer(np.array([LineString(q) for q in lines], dtype=object), p.band_mm / 2, cap_style="flat"), inner
    )
    cut = open_holes(bands, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    shapes = [ShapelyPolygon(c) for c in cut]
    sound = notch_free(shapes, p.min_feature_mm)
    kept = [sound[i] for i in separated([shapes[i] for i in sound], p.min_feature_mm)]
    holes: list[Polygon] = [cut[i] for i in kept]

    material = 1 - sum(shapes[i].area for i in kept) / inner.area
    if not COVERAGE_RANGE[0] <= material <= COVERAGE_RANGE[1]:
        raise ValueError(
            f"{p.style} bands leave {material:.0%} material, outside {COVERAGE_RANGE}; use a larger sheet,"
            f" another seed or a smaller spacing_mm"
        )

    meta: dict[str, object] = {
        "style": p.style,
        "boundaries": len(bath.closed),
        "dashes": len(holes),
        "spacing_mm": round(p.spacing_mm, 4),
        "band_mm": round(p.band_mm, 4),
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "marbling", meta)
