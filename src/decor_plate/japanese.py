"""Wagara: traditional Japanese textile patterns cut as white openings in black material.

``unit_mm`` is the repeat of every motif and ``line_mm`` the width of its black lines and bridges:

* ``yagasuri`` (矢絣, arrow-feather kasuri): columns ``unit`` wide of stacked V-shaped fletching
  chevrons, ``unit / 2`` tall, alternately white and black, every other column shifted by one
  chevron so the colours alternate across columns too (kotobank, デジタル大辞泉 "矢絣",
  https://kotobank.jp/word/%E7%9F%A2%E7%B5%A3-647599; Tokyo Weekender, "Wagara: Japanese Patterns and
  What They Mean",
  https://www.tokyoweekender.com/art_and_culture/japanese-culture/wagara-japanese-patterns-and-what-they-mean);
* ``uroko`` (鱗, scales): rows of equilateral triangles of side ``UROKO_SIDE * unit``, the upward ones
  white and the downward ones black, touching at their corners; the white triangles are inset by
  ``line_mm / 2`` so the black ones stay joined by bridges at every corner (Kateigaho, "Kimono
  Patterns 15: Uroko", https://int.kateigaho.com/articles/tradition/patterns-15/);
* ``kanoko`` (鹿の子, fawn spots of kanoko shibori tie-dye): a diagonal grid of white squares, each
  with the small dyed dot left by the binding thread in the middle - "a white square with a dot in
  its centre" (Nagoya City Museum, "鹿の子絞り",
  https://www.museum.city.nagoya.jp/exhibition/owari_joyubi_news/kanoko). The dot hangs on a
  ``line_mm`` bridge to the square's lower right side; ``seed`` jitters dot positions and square sizes
  like hand-tied knots;
* ``tachiwaki`` (立涌, rising steam): vertical wavy lines ``unit`` apart whose neighbours bulge apart and
  draw together, leaving gourd-shaped white bands from the top of the sheet to the bottom ("向かい合った
  二本の曲線で、瓢箪のように中央は膨れ、両端がすぼまった形", ArtWiki, Ritsumeikan University,
  https://www.arc.ritsumei.ac.jp/artwiki/index.php/%E7%AB%8B%E6%B6%8C%E6%96%87; kotobank "立涌",
  https://kotobank.jp/word/%E7%AB%8B%E6%B6%8C-561139);
* ``same_komon`` (鮫小紋, shark-skin Edo komon): fine dots on concentric arcs filling overlapping fans,
  laid like seigaiha scales of radius ``SAME_FAN * unit`` ("鮫の皮のような半円形を重ねた模様", Hirose Dyeworks,
  http://komonhirose.co.jp/edo_kmon/edo_komon_gara.html; Kyoto katagami archive,
  https://www.kyolite.co.jp/katagami/shark.php);
* ``kagome_weave`` (籠目, basket eyes): the triaxial bamboo basket weave - three families of white strips
  ``KAGOME_SPACING * unit`` apart at 0, 60 and 120 degrees leaving hexagonal and triangular eyes; at every
  crossing one strip passes under the other and is broken by ``line_mm`` black bridges on both sides of
  the strip above (P. Gailiunas, "Kagome from Deltahedra", Bridges 2023,
  https://archive.bridgesmathart.org/2023/bridges2023-337.pdf; Nippon Kogei Do,
  https://japanesecrafts.com/en/blogs/news/luckypattern). Family ``f`` lies over family ``f + 1``
  (mod 3); in the kagome lattice the crossings along a strip alternate between the other two
  families, so every strip goes over and under in turn, as in the real weave.

Why the contest rules hold:

* feature width: yagasuri, uroko and kanoko holes are cells of a tiling inset by ``line_mm / 2``, so
  neighbours stay ``line_mm`` apart (a segment between two inset cells crosses both cell borders);
  tachiwaki lines are ``line_mm`` wide strokes reaching the frame; same-komon dots keep ``line_mm / 2``
  plus their radius from the border of their own visible scale (and the scales tile the plane) and
  are ``line_mm`` apart along and between arcs; kagome pieces stop ``line_mm`` short of the strip above
  them, and the black triangles between strips are ``spacing / 3 - strip`` wide; kanoko dots and bridges
  are >= ``line_mm`` wide;
* gap width: every hole is opened with a disk of radius >= min_gap / 2 (``open_holes``), dots are
  disks at least that wide; ``generate`` raises with a larger ``unit_mm`` when the designed white
  widths (chevron, triangle inradius, kanoko ring, tachiwaki waist, same-komon arcs, kagome strip)
  cannot hold that disk;
* connectivity: holes are disjoint and simply connected inside the solid inner rectangle (a kanoko
  ring is a C broken by the dot's bridge), so the material is one region with the frame;
  ``separated`` drops the smaller of any two holes from different sources closer than min_feature.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import (
    QUAD_SEGS,
    cells_to_holes,
    coords,
    fillet_radius,
    hole_pattern,
    inner_box,
    open_holes,
    separated,
    strokes_to_holes,
)
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern, Polygon
from decor_plate.validate import COVERAGE_RANGE

Motif = Literal["yagasuri", "uroko", "kanoko", "tachiwaki", "same_komon", "kagome_weave"]

YAGASURI_RISE = 0.6
"""Rise of a fletching vane over half the column width (tangent of the feather angle)."""

UROKO_SIDE = 1.25
"""Triangle side in units."""

KANOKO_DOT = 0.2
"""Diameter of the tie-dye dot in units (at least ``line_mm``)."""

KANOKO_JITTER = 0.03
"""Largest random offset of a dot along each axis, in units."""

KANOKO_SHRINK = 0.03
"""Largest random extra inset of a kanoko square, in units."""

TACHIWAKI_SWAY = 0.3
"""Amplitude of the wavy lines in units; neighbouring bands are ``1 +- 2 * TACHIWAKI_SWAY`` units wide."""

TACHIWAKI_WAVE = 2.5
"""Height of one gourd (wavelength of the lines) in units."""

SAME_FAN = 1.5
"""Radius of a same-komon fan in units."""

KAGOME_SPACING = 1.5
"""Distance between parallel kagome strips in units."""

KAGOME_STRIP = 0.18
"""White strip width as a share of the strip spacing."""

UNIT_STEP_MM = 0.5
"""Resolution of the suggested ``unit_mm``."""

CURVE_SAMPLES_PER_UNIT = 24
"""Polyline vertices per unit of a tachiwaki line."""

ARC_SLACK_MM = 0.05
"""Pulls the outer same-komon arc inside the polygonal circle that bounds its scale (sag ~0.01 mm)."""

SQRT3 = math.sqrt(3)


@dataclass(frozen=True)
class JapaneseParams:
    motif: Motif = "yagasuri"  # yagasuri (arrows) | uroko (scales) | kanoko (fawn spots) | tachiwaki (steam) | same_komon (shark skin) | kagome_weave
    unit_mm: float = 16.0  # repeat: column / line / square pitch; uroko triangle 1.25, same-komon fan radius 1.5, kagome strips 1.5 units
    line_mm: float = 1.8  # width of the black lines and bridges
    seed: int = 0  # jitter of the hand-tied kanoko spots (other motifs are regular)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Field:
    """The inner rectangle, its centre (the motif origin) and the hole opening radius."""

    inner: ShapelyPolygon
    cx: float
    cy: float
    radius: float

    def span(self, pitch: float, axis: int) -> range:
        """Lattice indices ``k`` whose ``centre + k * pitch`` lies within one pitch of the inner rectangle on ``axis``."""
        lo, hi = self.inner.bounds[axis], self.inner.bounds[axis + 2]
        c = (self.cx, self.cy)[axis]
        return range(math.floor((lo - c) / pitch) - 1, math.ceil((hi - c) / pitch) + 2)


def _dot_radius(p: JapaneseParams) -> float:
    """Same-komon dot radius: as wide as a line and at least the minimum gap."""
    return fillet_radius(p.line_mm / 2, p.min_gap_mm)


def _kanoko_dot(p: JapaneseParams, unit: float) -> float:
    return max(p.line_mm, KANOKO_DOT * unit) / 2


def _kagome_strip(unit: float) -> float:
    return KAGOME_STRIP * KAGOME_SPACING * unit


def _fits(p: JapaneseParams, unit: float) -> bool:
    """Whether the designed white widths of ``p.motif`` at ``unit`` hold the opening disk (and kagome triangles min_feature)."""
    r2 = 2 * fillet_radius(0.0, p.min_gap_mm)
    line = p.line_mm
    match p.motif:
        case "yagasuri":
            return unit / 2 * math.cos(math.atan(YAGASURI_RISE)) - line >= r2
        case "uroko":
            return UROKO_SIDE * unit / (2 * SQRT3) - line / 2 >= r2
        case "kanoko":
            ring = unit * (1 / (2 * math.sqrt(2)) - KANOKO_SHRINK - math.sqrt(2) * KANOKO_JITTER) - line / 2
            return ring - _kanoko_dot(p, unit) >= r2
        case "tachiwaki":
            return unit * (1 - 2 * TACHIWAKI_SWAY) - line >= r2
        case "same_komon":
            dot = _dot_radius(p)
            return SAME_FAN * unit - line / 2 - dot >= 2 * dot + line
        case "kagome_weave":
            spacing, strip = KAGOME_SPACING * unit, _kagome_strip(unit)
            piece = 2 * spacing / SQRT3 - (strip + 2 * line) / math.sin(math.pi / 3)
            return strip >= r2 and spacing / 3 - strip >= p.min_feature_mm and piece >= r2


def _validate(p: JapaneseParams) -> None:
    if p.unit_mm <= 0:
        raise ValueError(f"unit_mm must be > 0, got {p.unit_mm}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}")
    if not _fits(p, p.unit_mm):
        unit = UNIT_STEP_MM
        while not _fits(p, unit):
            unit += UNIT_STEP_MM
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too small for {p.motif} with {p.line_mm:g} mm lines: its white parts would be"
            f" narrower than min_gap {p.min_gap_mm:g} mm; use unit_mm >= {unit:g}"
        )


def _clip(cells: Iterator[ShapelyPolygon], area: ShapelyPolygon) -> list[BaseGeometry]:
    return [c for c in (cell.intersection(area) for cell in cells if cell.intersects(area)) if not c.is_empty]


def _yagasuri(p: JapaneseParams, f: _Field) -> list[Polygon]:
    """White V chevrons in columns centred on ``cx + k * unit``; chevron ``j`` of column ``k`` is white when ``j + k`` is even."""
    u = p.unit_mm
    half, h = u / 2, u / 2
    rise = YAGASURI_RISE * half

    def cells() -> Iterator[ShapelyPolygon]:
        for k in f.span(u, 0):
            c = f.cx + k * u
            for j in f.span(h, 1):
                if (j + k) % 2 == 0:
                    y = f.cy + (j - 0.5) * h + rise / 2  # chevron j = 0 of column 0 is centred on the sheet centre
                    yield ShapelyPolygon([
                        (c - half, y - rise), (c, y), (c + half, y - rise),
                        (c + half, y - rise + h), (c, y + h), (c - half, y - rise + h),
                    ])

    area = f.inner.buffer(p.line_mm / 2, join_style="mitre")
    return cells_to_holes(_clip(cells(), area), line_mm=p.line_mm, radius_mm=f.radius, min_feature_mm=p.min_feature_mm)


def _uroko(p: JapaneseParams, f: _Field) -> list[Polygon]:
    """Upward triangles of side ``a`` in rows ``a sqrt3 / 2`` tall, alternate rows shifted by ``a / 2``; one apex on the sheet centre column."""
    a = UROKO_SIDE * p.unit_mm
    height = a * SQRT3 / 2

    def cells() -> Iterator[ShapelyPolygon]:
        for j in f.span(height, 1):
            base = f.cy + (j + 1 / 3) * height  # a triangle centroid on the sheet centre
            for i in f.span(a, 0):
                apex = f.cx + (i + (j % 2) / 2) * a
                yield ShapelyPolygon([(apex, base - height), (apex + a / 2, base), (apex - a / 2, base)])

    area = f.inner.buffer(p.line_mm / 2, join_style="mitre")
    return cells_to_holes(_clip(cells(), area), line_mm=p.line_mm, radius_mm=f.radius, min_feature_mm=p.min_feature_mm)


def kanoko_centres(p: JapaneseParams, f: _Field) -> list[tuple[float, float]]:
    """Centres of the kanoko squares: a square lattice of pitch ``unit`` and its cell centres (a diagonal grid)."""
    u = p.unit_mm
    return [
        (f.cx + (i + s) * u, f.cy + (j + s) * u)
        for s in (0.0, 0.5)
        for j in f.span(u, 1)
        for i in f.span(u, 0)
    ]


def _kanoko(p: JapaneseParams, f: _Field) -> list[Polygon]:
    """Diamonds of half-diagonal ``unit / 2`` (they tile the plane) inset by ``line / 2`` plus jitter, minus a dot on a bridge."""
    u = p.unit_mm
    rng = np.random.default_rng(p.seed)
    centres = kanoko_centres(p, f)
    offsets = rng.uniform(-KANOKO_JITTER * u, KANOKO_JITTER * u, size=(len(centres), 2))
    shrinks = rng.uniform(0.0, KANOKO_SHRINK * u, size=len(centres))
    dot = _kanoko_dot(p, u)
    reach = (1 / math.sqrt(2), 1 / math.sqrt(2))  # towards the middle of the lower right side
    shapes: list[BaseGeometry] = []
    for (x, y), (dx, dy), shrink in zip(centres, offsets, shrinks, strict=True):
        diamond = ShapelyPolygon([(x, y - u / 2), (x + u / 2, y), (x, y + u / 2), (x - u / 2, y)])
        if not diamond.intersects(f.inner):
            continue
        square = diamond.buffer(-(p.line_mm / 2 + shrink), join_style="mitre")
        knot = (x + dx, y + dy)
        bridge = LineString([knot, (knot[0] + reach[0] * u, knot[1] + reach[1] * u)]).buffer(p.line_mm / 2, cap_style="flat")
        black = shapely.union(Point(knot).buffer(dot, quad_segs=QUAD_SEGS), bridge)
        shapes.append(square.difference(black).intersection(f.inner))
    return open_holes(shapes, inset_mm=0.0, radius_mm=f.radius, min_feature_mm=p.min_feature_mm)


def tachiwaki_x(p: JapaneseParams, f: _Field, k: int, y: np.ndarray) -> np.ndarray:
    """Centre x of wavy line ``k``; lines ``-1`` and ``0`` bulge apart around the sheet centre."""
    u = p.unit_mm
    sway = TACHIWAKI_SWAY * u * np.cos(2 * math.pi * (y - f.cy) / (TACHIWAKI_WAVE * u))
    return f.cx + (k + 0.5) * u + (-1) ** k * sway


def _tachiwaki(p: JapaneseParams, f: _Field) -> list[Polygon]:
    _, y0, _, y1 = f.inner.bounds
    samples = math.ceil((y1 - y0 + 2 * p.unit_mm) / p.unit_mm * CURVE_SAMPLES_PER_UNIT) + 1
    y = np.linspace(y0 - p.unit_mm, y1 + p.unit_mm, samples)
    lines = shapely.multilinestrings([np.column_stack([tachiwaki_x(p, f, k, y), y]) for k in f.span(p.unit_mm, 0)])
    strokes = lines.buffer(p.line_mm / 2, quad_segs=QUAD_SEGS).intersection(f.inner)
    return strokes_to_holes(strokes, f.inner, radius_mm=f.radius, min_feature_mm=p.min_feature_mm)


def _fan_dots(p: JapaneseParams) -> list[tuple[float, float]]:
    """Dot centres of one same-komon fan relative to its circle centre.

    Fans are seigaiha scales: circles of radius ``R = SAME_FAN * unit`` in rows ``R / 2`` apart, ``2 R``
    apart in a row, alternate rows shifted by ``R``; lower rows lie in front, so only the upper half of a
    circle shows. Dots sit on arcs ``2 dot + line`` apart (radially and along the arc) and keep
    ``dot + line / 2`` from the border of the visible scale.
    """
    big = SAME_FAN * p.unit_mm
    dot = _dot_radius(p)
    pitch = 2 * dot + p.line_mm
    front = [
        Point((2 * i + j % 2) * big, j * big / 2).buffer(big, quad_segs=4 * QUAD_SEGS)
        for j in range(1, 5)
        for i in range(-3, 4)
    ]
    scale = Point(0.0, 0.0).buffer(big, quad_segs=4 * QUAD_SEGS).difference(shapely.union_all(front))
    allowed = scale.buffer(-(dot + p.line_mm / 2))
    dots: list[tuple[float, float]] = []
    radius = big - p.line_mm / 2 - dot - ARC_SLACK_MM
    while radius > 0:
        step = 2 * math.asin(min(1.0, pitch / (2 * radius)))
        count = math.floor(math.pi / 2 / step)
        for m in range(-count, count + 1):
            angle = -math.pi / 2 + m * step
            point = (radius * math.cos(angle), radius * math.sin(angle))
            if allowed.contains(Point(point)):
                dots.append(point)
        radius -= pitch
    return dots


def _same_komon(p: JapaneseParams, f: _Field) -> list[Polygon]:
    big = SAME_FAN * p.unit_mm
    fan = np.array(_fan_dots(p))
    rows = f.span(big / 2, 1)
    centres = np.array([
        (f.cx + (2 * i + j % 2) * big, f.cy + j * big / 2) for j in rows for i in f.span(2 * big, 0)
    ])
    points = (centres[:, None, :] + fan[None, :, :]).reshape(-1, 2)
    disks = shapely.buffer(shapely.points(points), _dot_radius(p), quad_segs=QUAD_SEGS)
    inside = disks[shapely.contains_properly(f.inner, disks)]
    return [coords(inside[i]) for i in separated(list(inside), p.min_feature_mm)]


def kagome_lines(p: JapaneseParams, f: _Field) -> list[list[LineString]]:
    """Strip centrelines per family ``f`` (direction ``120 f`` degrees); a hexagonal eye is centred on the sheet centre.

    Family lines satisfy ``n_f . (q - c) = spacing (i + 1/2)``; the normals sum to zero, so three lines
    never meet in one point (the offsets sum to a half-integer): the kagome lattice.
    """
    spacing = KAGOME_SPACING * p.unit_mm
    x0, y0, x1, y1 = f.inner.bounds
    reach = math.hypot(x1 - x0, y1 - y0)
    families: list[list[LineString]] = []
    for fam in range(3):
        theta = 2 * math.pi * fam / 3
        d = np.array([math.cos(theta), math.sin(theta)])
        n = np.array([-d[1], d[0]])
        count = math.ceil(reach / 2 / spacing) + 1
        lines = []
        for i in range(-count, count):
            base = np.array([f.cx, f.cy]) + n * spacing * (i + 0.5)
            lines.append(LineString([base - d * reach, base + d * reach]))
        families.append(lines)
    return families


def _kagome(p: JapaneseParams, f: _Field) -> list[Polygon]:
    strip = _kagome_strip(p.unit_mm)
    families = [shapely.multilinestrings(lines) for lines in kagome_lines(p, f)]
    strips = [fam.buffer(strip / 2, cap_style="flat").intersection(f.inner) for fam in families]
    # Family f passes under family f - 1 (mod 3): cut it ``line_mm`` beyond that strip's edges.
    cutters = [fam.buffer(strip / 2 + p.line_mm, cap_style="flat") for fam in families]
    pieces = [strips[k].difference(cutters[(k + 2) % 3]) for k in range(3)]
    shapes = [g for piece in pieces for g in getattr(piece, "geoms", (piece,))]
    holes = open_holes(shapes, inset_mm=0.0, radius_mm=f.radius, min_feature_mm=p.min_feature_mm)
    return [holes[i] for i in separated([ShapelyPolygon(h) for h in holes], p.min_feature_mm)]


BUILDERS = {
    "yagasuri": _yagasuri,
    "uroko": _uroko,
    "kanoko": _kanoko,
    "tachiwaki": _tachiwaki,
    "same_komon": _same_komon,
    "kagome_weave": _kagome,
}


def layout(p: JapaneseParams) -> _Field:
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    return _Field(inner, p.width_mm / 2, p.height_mm / 2, fillet_radius(0.0, p.min_gap_mm))


def _check_coverage(p: JapaneseParams, holes: list[Polygon], inner: ShapelyPolygon) -> None:
    white = sum(ShapelyPolygon(h).area for h in holes)
    material = 1 - white / inner.area
    low, high = COVERAGE_RANGE
    if material > high:
        raise ValueError(f"{p.motif} leaves {material:.0%} of the inner area black (at most {high:.0%}); use a smaller unit_mm or a larger sheet")
    if material < low:
        raise ValueError(f"{p.motif} leaves only {material:.0%} of the inner area black (at least {low:.0%}); use a smaller unit_mm or a larger line_mm")


def generate(params: JapaneseParams) -> Pattern:
    """Build the wagara ``params.motif``; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    f = layout(p)
    holes = BUILDERS[p.motif](p, f)
    _check_coverage(p, holes, f.inner)
    meta: dict[str, object] = {
        "motif": p.motif,
        "unit_mm": round(p.unit_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "japanese", meta)
