"""Braids, plaits and cords: vertical bands of white strands on black, repeated across the sheet.

Idea: the 'braid' sketch of the shimmers generative sketch-book (https://dgtized.github.io/shimmers/,
idea only, no code) and the textile/cordage references Wikipedia 'Braid'
(https://en.wikipedia.org/wiki/Braid), 'Rope' (https://en.wikipedia.org/wiki/Rope) and 'Fishtail
braid' / 'Chain sinnet' (https://en.wikipedia.org/wiki/Chain_sinnet); see also the textile categories
of https://commons.wikimedia.org/wiki/Category:Geometric_patterns.  Everything is constructed here
from the descriptions.

The inner rectangle is split into ``bands`` equal columns, each holding one vertical braid of width
``band_mm`` centred in its column; the black between columns stays plain.  Each band gets a random
(seeded) vertical phase and, where the braid has two mirror forms, a random handedness.

Styles:

* ``three_strand`` — the classic plait: three sinusoids of amplitude ``A = (band - strand) / 2``,
  phase-shifted by a third of a period, cross alternately at ``x = +-A / 2``;
* ``four_strand`` — four sinusoids a quarter period apart: crossings in the middle and at
  ``+-A / sqrt 2``;
* ``rope_twist`` — a laid rope: white plies between black seam lines that follow the visible half of
  a helix, ``x = r sin(theta)``, ``y = r theta`` (S or Z twist chosen per band);
* ``chain_braid`` — a chain sinnet: elliptical loops, each overlapping the next and interlocking with
  it (over at one crossing, under at the other);
* ``fishtail`` — a fishtail plait: strands from both edges run diagonally past the middle, cross over
  one strand of the other side and tuck under the next, giving a herringbone 'V'.

Over/under: the crossings of all strands are found geometrically and solved as a parity problem so
every strand alternates over, under, over, ... along its length (for loops, around the loop); a
fishtail strand's last crossing is forced under so its tucked tail can be dropped.  As in
``celtic``, a strand is cut into pieces from one under-crossing to the next; a piece is its centre
line buffered by ``strand / 2``, minus at both ends the over-strand buffered by ``strand / 2 +
bridge`` (``bridge = min_feature + 0.25 mm``).

Why the contest rules hold:

* gap width: every piece is opened with a disk of radius >= min_gap / 2;
* feature width: an under-strand stops ``bridge`` short of the over-strand; strands that do not cross
  stay >= ``bridge`` apart by construction (band width check), and of two pieces still closer than
  min_feature only the larger one is kept;
* connectivity: pieces are disjoint, simply connected (a loop is always cut at least once) and lie
  inside the inner rectangle, so the black is one region together with the frame;
* coverage is measured and reported as a ``ValueError`` when out of range.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
import shapely
from shapely.geometry import LineString, box
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, open_holes, separated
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

Style = Literal["three_strand", "four_strand", "rope_twist", "chain_braid", "fishtail"]

BRIDGE_MARGIN_MM = 0.25
"""Extra black over min_feature at bridges and rope seams."""

GAP_FRACTION = 0.25
"""Target black between neighbouring bands, as a fraction of the band width."""

SAMPLE_MM = 0.4
"""Centre-line sampling step."""

MIN_SINE = 0.2
"""Floor on the crossing-angle sine when sizing a cutter (all styles cross far steeper)."""

FISHTAIL_ANGLE = math.radians(40.0)
"""Fishtail strand slope below the horizontal."""

FISHTAIL_WEAVE = 1
"""A fishtail strand crosses ``2 * FISHTAIL_WEAVE`` strands of the other side."""

CHAIN_STEP = 1.1
"""Chain loop spacing, in units of the loop half-width."""

MIN_BAND_UNITS: dict[str, float] = {
    "three_strand": 3.0,
    "four_strand": 3.5,
    "rope_twist": 1.5,
    "chain_braid": 4.2,
    "fishtail": 2.5,
}
"""Minimum ``band - strand`` per style, in units of ``strand + bridge``."""


@dataclass(frozen=True)
class BraidParams:
    band_mm: float = 24.0  # braid width
    strand_mm: float = 3.0  # white strand width (rope: half the ply width)
    style: Style = "three_strand"  # braid construction
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass
class Strand:
    """A strand centre line; closed strands repeat their first point at the end."""

    pts: np.ndarray
    closed: bool = False
    tuck: bool = False  # the far end tucks under its last crossing; the tail after it is dropped
    cum: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.cum = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(self.pts, axis=0).T))))

    @property
    def length(self) -> float:
        return float(self.cum[-1])

    def point(self, t: float) -> np.ndarray:
        return np.array([np.interp(t, self.cum, self.pts[:, 0]), np.interp(t, self.cum, self.pts[:, 1])])

    def tangent(self, t: float) -> np.ndarray:
        """Unit direction of the centre line at arc length ``t``."""
        d = self.point(min(t + SAMPLE_MM, self.length)) - self.point(max(t - SAMPLE_MM, 0.0))
        return d / np.linalg.norm(d)

    def _span(self, t0: float, t1: float) -> np.ndarray:
        inside = self.pts[(self.cum > t0) & (self.cum < t1)]
        return np.vstack((self.point(t0), inside, self.point(t1)))

    def sub(self, t0: float, t1: float) -> np.ndarray:
        """Centre line from arc length ``t0`` to ``t1``; closed strands wrap (once), open ones are clamped."""
        if not self.closed:
            return self._span(max(t0, 0.0), min(t1, self.length))
        start = t0 % self.length
        end = start + min(t1 - t0, self.length)
        if end <= self.length:
            return self._span(start, end)
        return np.vstack((self._span(start, self.length), self._span(0.0, end - self.length)[1:]))


@dataclass(frozen=True)
class Crossing:
    a: int  # strand indices, a < b
    b: int
    ta: float  # arc length of the crossing along each strand
    tb: float
    a_over: bool


def _round_up(value: float) -> float:
    return math.ceil(round(value * 10, 9)) / 10


def _round_down(value: float) -> float:
    return math.floor(round(value * 10, 9)) / 10


def bridge_mm(p: BraidParams) -> float:
    return p.min_feature_mm + BRIDGE_MARGIN_MM


def _validate(p: BraidParams, inner_w: float, inner_h: float) -> None:
    if p.style not in get_args(Style):
        raise ValueError(f"unknown style {p.style!r}; use one of {', '.join(get_args(Style))}")
    min_strand = 2 * fillet_radius(0.0, p.min_gap_mm)
    if p.strand_mm < min_strand:
        raise ValueError(
            f"strand_mm {p.strand_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm plus arc margin;"
            f" use strand_mm >= {_round_up(min_strand):g}"
        )
    min_band = p.strand_mm + MIN_BAND_UNITS[p.style] * (p.strand_mm + bridge_mm(p))
    if p.band_mm < min_band:
        raise ValueError(
            f"band_mm {p.band_mm:g} is too narrow for {p.style} strands of {p.strand_mm:g} mm with"
            f" {bridge_mm(p):g} mm black between them; use band_mm >= {_round_up(min_band):g}"
            f" or a thinner strand_mm"
        )
    if p.band_mm > min(inner_w, inner_h):
        raise ValueError(
            f"band_mm {p.band_mm:g} does not fit the {inner_w:g} x {inner_h:g} mm inner area;"
            f" use band_mm <= {_round_down(min(inner_w, inner_h)):g}"
        )


def _samples(y_lo: float, y_hi: float) -> np.ndarray:
    return np.linspace(y_lo, y_hi, max(2, math.ceil((y_hi - y_lo) / SAMPLE_MM) + 1))


def _sinusoids(n: int, xc: float, amp: float, y_lo: float, y_hi: float, phase: float) -> list[Strand]:
    """``n`` sinusoids a ``1 / n`` period apart; the period sets the slope at the shallowest crossings."""
    slope = math.sin(math.pi / n)  # |dx/dy| at a crossing of neighbouring phases, per unit A k
    k = (1.0 if n == 3 else 0.8) / (amp * slope)
    y = _samples(y_lo, y_hi)
    return [
        Strand(np.column_stack((xc + amp * np.sin(k * y + phase + 2 * math.pi * i / n), y))) for i in range(n)
    ]


def _chain(xc: float, half_w: float, step: float, half_h: float, y_lo: float, y_hi: float, phase: float) -> list[Strand]:
    count = math.ceil((y_hi - y_lo) / step) + 2
    n_pts = max(16, math.ceil(2 * math.pi * half_w / SAMPLE_MM))
    angle = np.linspace(-math.pi / 2, 1.5 * math.pi, n_pts + 1)
    angle[-1] = angle[0]
    ring = np.column_stack((half_w * np.cos(angle), half_h * np.sin(angle)))
    return [Strand(ring + (xc, y_lo - step + phase + i * step), closed=True) for i in range(count)]


def _fishtail(x_lo: float, x_hi: float, h: float, y_lo: float, y_hi: float, phase: float) -> list[Strand]:
    """Strands from the left edge going down-right and from the right edge going down-left, ``h`` apart."""
    cos_a, sin_a = math.cos(FISHTAIL_ANGLE), math.sin(FISHTAIL_ANGLE)
    span = (x_hi - x_lo) / cos_a
    delta = h / (2 * sin_a)  # crossing spacing along a strand
    length = span / 2 + FISHTAIL_WEAVE * delta
    t = np.linspace(0.0, length, max(2, math.ceil(length / SAMPLE_MM) + 1))
    start = y_lo - length * sin_a - h + phase
    count = math.ceil((y_hi - start) / h) + 1
    strands: list[Strand] = []
    for j in range(count):
        y = start + j * h
        strands.append(Strand(np.column_stack((x_lo + t * cos_a, y + t * sin_a)), tuck=True))
        strands.append(Strand(np.column_stack((x_hi - t * cos_a, y + h / 2 + t * sin_a)), tuck=True))
    return strands


def find_crossings(strands: list[Strand]) -> list[tuple[int, int, float, float]]:
    lines = [LineString(s.pts) for s in strands]
    left, right = shapely.STRtree(lines).query(lines, predicate="intersects")
    found: list[tuple[int, int, float, float]] = []
    for a, b in zip(left.tolist(), right.tolist(), strict=True):
        if a >= b:
            continue
        inter = lines[a].intersection(lines[b])
        for pt in getattr(inter, "geoms", [inter]):
            found.append((a, b, lines[a].project(pt), lines[b].project(pt)))
    return found


def _events(strands: list[Strand], raw: list[tuple[int, int, float, float]]) -> list[list[tuple[float, int]]]:
    """Per strand: ``(arc length, crossing index)`` in order along the strand."""
    events: list[list[tuple[float, int]]] = [[] for _ in strands]
    for c, (a, b, ta, tb) in enumerate(raw):
        events[a].append((ta, c))
        events[b].append((tb, c))
    for ev in events:
        ev.sort()
    return events


def orient(
    strands: list[Strand], raw: list[tuple[int, int, float, float]], rng: np.random.Generator
) -> list[Crossing]:
    """Over/under at every crossing so each strand alternates; a mirror flip per connected component."""
    events = _events(strands, raw)
    # state of strand x at crossing c = a_over[c] xor (x is c's b strand); consecutive states differ.
    adj: list[list[tuple[int, int]]] = [[] for _ in raw]
    for x, ev in enumerate(events):
        pairs = list(zip(ev, ev[1:]))
        if strands[x].closed and len(ev) > 2:
            pairs.append((ev[-1], ev[0]))
        for (_, c1), (_, c2) in pairs:
            parity = 1 ^ (raw[c1][1] == x) ^ (raw[c2][1] == x)
            adj[c1].append((c2, parity))
            adj[c2].append((c1, parity))
    value = [-1] * len(raw)
    comp = [-1] * len(raw)
    roots: list[int] = []
    for root in range(len(raw)):
        if value[root] >= 0:
            continue
        value[root], comp[root] = 0, len(roots)
        roots.append(root)
        queue = deque([root])
        while queue:
            c = queue.popleft()
            for d, parity in adj[c]:
                if value[d] < 0:
                    value[d], comp[d] = value[c] ^ parity, comp[c]
                    queue.append(d)
                elif value[d] != value[c] ^ parity:
                    raise RuntimeError("braid diagram has no alternating over/under assignment")
    # Strands cut short at the ends of the band have fewer crossings; only full ones fix the flip.
    full = max((len(ev) for x, ev in enumerate(events) if strands[x].tuck), default=0)
    flip: list[int | None] = [None] * len(roots)
    for x, ev in enumerate(events):
        if strands[x].tuck and len(ev) == full:
            c = ev[-1][1]
            want = 0 ^ (raw[c][1] == x)  # strand x under at its last crossing
            needed = value[c] ^ want
            if flip[comp[c]] is None:
                flip[comp[c]] = needed
            elif flip[comp[c]] != needed:
                raise RuntimeError("fishtail strands cannot all tuck under")
    for i, f in enumerate(flip):
        if f is None:
            flip[i] = int(rng.integers(2))
    return [
        Crossing(a, b, ta, tb, bool(value[c] ^ flip[comp[c]])) for c, (a, b, ta, tb) in enumerate(raw)
    ]


def strand_states(strands: list[Strand], crossings: list[Crossing]) -> list[list[bool]]:
    """Per strand: over (True) / under along the strand."""
    raw = [(c.a, c.b, c.ta, c.tb) for c in crossings]
    return [[crossings[c].a_over == (crossings[c].a == x) for _, c in ev] for x, ev in enumerate(_events(strands, raw))]


def _pieces(strands: list[Strand], crossings: list[Crossing], strand_mm: float, bridge: float) -> list[BaseGeometry]:
    cutters: dict[int, BaseGeometry] = {}
    for i, c in enumerate(crossings):
        over, t = (c.a, c.ta) if c.a_over else (c.b, c.tb)
        (ax, ay), (bx, by) = strands[c.a].tangent(c.ta), strands[c.b].tangent(c.tb)
        sine = abs(ax * by - ay * bx)
        # The under-strand's buffered end overlaps the over-strand for (strand + bridge) / sin(angle).
        reach = (strand_mm + bridge) / max(sine, MIN_SINE) + strand_mm / 2
        cutters[i] = LineString(strands[over].sub(t - reach, t + reach)).buffer(strand_mm / 2 + bridge)
    unders: list[list[tuple[float, int]]] = [[] for _ in strands]
    for i, c in enumerate(crossings):
        under, t = (c.b, c.tb) if c.a_over else (c.a, c.ta)
        unders[under].append((t, i))
    shapes: list[BaseGeometry] = []
    for s, cuts in zip(strands, unders, strict=True):
        cuts.sort()
        if s.closed:
            if not cuts:
                continue  # an uncut loop would enclose a black island
            spans = [(cuts[k], cuts[(k + 1) % len(cuts)]) for k in range(len(cuts))]
            spans = [((t0, c0), (t1 + (s.length if t1 <= t0 else 0.0), c1)) for (t0, c0), (t1, c1) in spans]
        else:
            bounds = [(0.0, None), *cuts, (s.length, None)]
            spans = list(zip(bounds, bounds[1:]))
            if s.tuck and cuts:
                spans.pop()
        for (t0, c0), (t1, c1) in spans:
            shape = LineString(s.sub(t0, t1)).buffer(strand_mm / 2)
            for c in (c0, c1):
                if c is not None:
                    shape = shape.difference(cutters[c])
            shapes.append(shape)
    return shapes


def band_strands(p: BraidParams, xc: float, y_lo: float, y_hi: float, phase: float) -> list[Strand]:
    """Centre lines of one braid band centred at ``xc``; ``phase`` in [0, 1) shifts it vertically."""
    amp = (p.band_mm - p.strand_mm) / 2
    bridge = bridge_mm(p)
    margin = p.band_mm
    lo, hi = y_lo - margin, y_hi + margin
    if p.style in ("three_strand", "four_strand"):
        return _sinusoids(3 if p.style == "three_strand" else 4, xc, amp, lo, hi, 2 * math.pi * phase)
    if p.style == "chain_braid":
        step = CHAIN_STEP * amp
        return _chain(xc, amp, step, step - (p.strand_mm + bridge) / 2, lo, hi, phase * step)
    h = (p.strand_mm + bridge) / math.cos(FISHTAIL_ANGLE)
    return _fishtail(xc - amp, xc + amp, h, lo, hi, phase * h)


def _rope_shapes(p: BraidParams, xc: float, y_lo: float, y_hi: float, phase: float, z_twist: bool) -> list[BaseGeometry]:
    """Plies of a laid rope: the band minus helix seam lines ``pitch`` apart."""
    r = p.band_mm / 2
    line = bridge_mm(p)
    pitch = (2 * p.strand_mm + line) * math.sqrt(2)  # seams cross the middle at 45 degrees
    theta = np.linspace(-math.pi / 2, math.pi / 2, max(16, math.ceil(math.pi * r / SAMPLE_MM)))
    sign = 1.0 if z_twist else -1.0
    seam = np.column_stack((xc + r * np.sin(theta) * sign, r * theta))
    first = y_lo - math.pi * r / 2 - pitch * (1 + phase)
    count = math.ceil((y_hi + math.pi * r / 2 - first) / pitch) + 1
    seams = shapely.union_all([LineString(seam + (0.0, first + i * pitch)) for i in range(count)])
    band = box(xc - r, y_lo, xc + r, y_hi)
    plies = band.difference(seams.buffer(line / 2))
    return list(getattr(plies, "geoms", [plies]))


@dataclass(frozen=True)
class Band:
    xc: float  # centre line of the band
    phase: float  # vertical shift, in periods
    z_twist: bool  # rope_twist only: Z (True) or S lay
    strands: list[Strand]  # empty for rope_twist
    crossings: list[Crossing]


def layout(params: BraidParams) -> list[Band]:
    """The validated band layout: strands and oriented crossings of every band (seeded)."""
    p = params
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    _validate(p, x1 - x0, y1 - y0)
    count = max(1, math.floor((x1 - x0) / (p.band_mm * (1 + GAP_FRACTION))))
    pitch = (x1 - x0) / count
    rng = np.random.default_rng(p.seed)
    bands: list[Band] = []
    for i in range(count):
        xc = x0 + (i + 0.5) * pitch
        phase = float(rng.random())
        if p.style == "rope_twist":
            bands.append(Band(xc, phase, bool(rng.integers(2)), [], []))
            continue
        strands = band_strands(p, xc, y0, y1, phase)
        bands.append(Band(xc, phase, False, strands, orient(strands, find_crossings(strands), rng)))
    return bands


def generate(params: BraidParams) -> Pattern:
    """Build the braid bands; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    bands = layout(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    inner_w, inner_h = x1 - x0, y1 - y0
    pitch = inner_w / len(bands)
    bridge = bridge_mm(p)
    inner = box(x0, y0, x1, y1)

    shapes: list[BaseGeometry] = []
    n_crossings = 0
    for band in bands:
        if p.style == "rope_twist":
            shapes += _rope_shapes(p, band.xc, y0, y1, band.phase, band.z_twist)
            continue
        n_crossings += sum(inner.contains(shapely.Point(band.strands[c.a].point(c.ta))) for c in band.crossings)
        shapes += _pieces(band.strands, band.crossings, p.strand_mm, bridge)

    clipped = [s.intersection(inner) for s in shapes]
    clipped = [s for s in clipped if not s.is_empty]
    cut = open_holes(clipped, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    geoms = [ShapelyPolygon(c) for c in cut]
    kept = separated(geoms, p.min_feature_mm)
    holes: list[Polygon] = [cut[i] for i in kept]

    material = 1 - sum(geoms[i].area for i in kept) / (inner_w * inner_h)
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        hint = "a wider strand_mm or narrower band_mm" if material > high else "a thinner strand_mm"
        raise ValueError(
            f"inner material fraction {material:.1%} is outside {low:.0%}-{high:.0%}; try {hint}"
        )

    meta: dict[str, object] = {
        "style": p.style,
        "band_mm": round(p.band_mm, 4),
        "strand_mm": round(p.strand_mm, 4),
        "bridge_mm": round(bridge, 4),
        "bands": len(bands),
        "band_pitch_mm": round(pitch, 4),
        "crossings": int(n_crossings),
        "pieces": len(holes),
        "dropped": len(geoms) - len(holes),
        "material": round(material, 4),
        "seed": p.seed,
        "width_mm": round(p.width_mm, 4),
        "height_mm": round(p.height_mm, 4),
        "frame_mm": round(p.frame_mm, 4),
        "min_feature_mm": round(p.min_feature_mm, 4),
        "min_gap_mm": round(p.min_gap_mm, 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "braid", meta)
