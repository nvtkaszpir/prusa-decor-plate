"""Substitution tilings from the Tilings Encyclopedia: rounded white tiles in black borders.

Catalogue: Tilings Encyclopedia (Bielefeld), https://tilings.math.uni-bielefeld.de/substitution/.
Every rule below was reconstructed from the entry's substitution figure and inflation factor and
implemented on exact coordinates (golden ratio ``PHI``, ``sqrt 2``, ``sqrt 3``, ``sin(k pi / 9)``);
the dissections are checked at import (children fit their prototiles exactly) and in the tests.

``tiling`` picks the rule:

* ``ammann_a3`` - https://tilings.math.uni-bielefeld.de/substitution/ammann-a3/ (Ammann 1977,
  Grünbaum & Shephard 1987): three rectilinear hexagons/decagons, inflation ``PHI``. The small
  stepped hexagon S (``PHI x 1``) becomes the stepped hexagon M plus an S; M becomes three Ss and
  the ten-gon L; L becomes L and two Ss.
* ``ammann_a4`` - https://tilings.math.uni-bielefeld.de/substitution/ammann-a4/: inflation
  ``1 + sqrt 2``. The octagon R (two unit squares overlapping along a diagonal by ``2 - sqrt 2``)
  becomes three Rs and four Ws, the notched ``1 x sqrt 2`` rectangle W two Rs and three Ws
  (mirror images included).
* ``golden_triangle`` - https://tilings.math.uni-bielefeld.de/substitution/golden-triangle/
  (Danzer & van Ophuysen): the right triangle with sides ``1, sqrt PHI, PHI`` in two sizes,
  inflation ``sqrt PHI``. The small one inflates to the large one; the large one splits along the
  altitude of its right angle into one small and one large triangle.
* ``armchair`` - https://tilings.math.uni-bielefeld.de/substitution/armchair/: the L-tetromino
  rep-tile, inflation 2, four rotated copies.
* ``half_hex`` - https://tilings.math.uni-bielefeld.de/substitution/half-hex/: the half regular
  hexagon (trapezoid with sides 2, 1, 1, 1), inflation 2: one copy in the middle, one inverted on
  top and one along each slanted side.
* ``pentiamond`` - https://tilings.math.uni-bielefeld.de/substitution/pentiamond-ac-factor-2/: two
  pentiamonds (five unit triangles each), the "A" (a 2 x 1 parallelogram with a triangle on top)
  and the "V" (a hexagon with one triangle notched out), inflation 2. The A becomes three As
  around a V, the V two interlocking Vs under two As (mirror images included).
* ``needle_deltoid`` - https://tilings.math.uni-bielefeld.de/substitution/needle-deltoid/
  (K.-P. Nischke): the seven triangles whose angles are multiples of 20 deg, inflation
  ``2 cos(pi / 9)``. With sides ``s_k = sin(k pi / 9)`` every inflated side ``2 cos(pi / 9) s_k``
  is ``s_(k-1) + s_(k+1)``, and each inflated triangle is cut at those points into two to four
  triangles as in the entry's figure.
* ``tuebingen`` - https://tilings.math.uni-bielefeld.de/substitution/tuebingen-triangle/
  (Baake, Kramer, Schlottmann, Zeidler): the golden triangles (36-72-72 and 108-36-36) in both
  handednesses, inflation ``PHI``. The acute triangle becomes a mirrored acute tip, an acute
  triangle and a mirrored obtuse triangle; the obtuse one an obtuse and an acute triangle.
* ``domino`` - https://tilings.math.uni-bielefeld.de/substitution/domino/ (Lançon, the "table"
  tiling): the ``2 x 1`` domino, inflation 2: a crosswise domino at each end and two lengthwise
  dominoes stacked between them.
* ``equithirds`` - https://tilings.math.uni-bielefeld.de/substitution/equithirds/ (B. Kalahurka):
  the equilateral triangle and the 30-30-120 triangle, inflation ``sqrt 3``. The equilateral
  triangle splits at its centre into three obtuse triangles; the obtuse one into an equilateral
  triangle between two obtuse ones, cutting its long side into thirds.
* ``fibonacci_squares`` - https://tilings.math.uni-bielefeld.de/substitution/fibonacci-times-fibonacci/:
  the Cartesian product of two Fibonacci tilings (``a -> ab``, ``b -> a``), inflation ``PHI``.
  The ``PHI x PHI`` square becomes the large square, a ``PHI x 1`` and a ``1 x PHI`` rectangle and
  the unit square; the rectangle a large square and a rectangle; the unit square a large square.
  The crosswise rectangle is the mirror image of the upright one in the diagonal, so all tiles
  keep the product's orientation.
* ``danzer_7fold`` - https://tilings.math.uni-bielefeld.de/substitution/danzers-7-fold/
  (L. Danzer): the isosceles triangles with angles ``(1, 3, 3)``, ``(2, 2, 3)`` and ``(1, 1, 5)``
  times ``pi / 7``, inflation ``1 + sin(2 pi / 7) / sin(pi / 7)``. With ``s_k = sin(k pi / 7)``
  their sides are ``s1, s3, s3``, ``s1 + s2, s3, s3`` and ``s2 + s3, s3, s3``; the (1, 3, 3)
  needle becomes two needles, two (1, 1, 5) and one (2, 2, 3) triangle, the (2, 2, 3) triangle
  one needle, five (2, 2, 3) and three (1, 1, 5), the (1, 1, 5) triangle two needles, three
  (2, 2, 3) and three (1, 1, 5). The handedness of every child follows the corner dots of the
  entry's figure.

The encyclopedia's Cromwell kite-rhombus-trapezium (/substitution/cromwell-kite-rhombus-trapezium/)
and 12-fold shuriken (/substitution/dto_c12/) entries were considered but not used: the former's
inflated tiles are cut by their children (no exact dissection can be read off the figure), the
latter has 14 prototiles with dense tile orientations shown only as a picture. ``half_hex`` and
``pentiamond`` replace them. Likewise the A->AB, B->C, C->A dual (/substitution/a-ab--b-c--c-a-dual/)
shows only a patch, no substitution rule, and the shield (/substitution/shield/) and Socolar
12-fold (/substitution/socolar/) rules let children overhang the inflated tile (their figures draw
the supertile dotted), so they are no dissections; ``equithirds`` and ``fibonacci_squares``
replace them. The chair entry (/substitution/chair/) is left out here: it lives in ``monotile.py``
(``monotile --tiling chair``).
Tiles with a symmetry (the Tübingen and Danzer triangles excepted, whose handedness the figures
colour or mark) are placed in the first pose that fits, as the figures carry no decorations for
them; their rules are symmetric under those poses.

The tiles are built by deflation: one prototile, scaled by ``INFLATION ** n`` so that its inscribed
circle (centred on the sheet) covers the inner rectangle, is substituted ``n`` times; children whose
bounding box misses the inner rectangle are dropped at every step. Tiles are scaled so their mean
area (weighted by the limit tile frequencies of the substitution) is ``tile_mm ** 2``. Each tile
clipped to the inner rectangle becomes a hole via ``cells_to_holes`` (inset by ``line_mm / 2``,
opened with the fillet radius), which keeps holes of different tiles ``line_mm`` apart and at least
``min_gap`` wide; a tile pinched at a sub-minimum neck splits into holes separated by a ``min_feature``
bridge. The material stays one connected region; slivers of very thin tiles stay solid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Literal, NamedTuple

import numpy as np
import shapely

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    QUAD_SEGS,
    cells_to_holes,
    coords,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
)
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern, Polygon
from decor_plate.validate import COVERAGE_RANGE

Tiling = Literal[
    "ammann_a3",
    "ammann_a4",
    "golden_triangle",
    "armchair",
    "half_hex",
    "pentiamond",
    "needle_deltoid",
    "tuebingen",
    "domino",
    "equithirds",
    "fibonacci_squares",
    "danzer_7fold",
]

PHI = (1 + math.sqrt(5)) / 2
SQRT2 = math.sqrt(2)
SQRT3 = math.sqrt(3)
SILVER = 1 + SQRT2

FIT_TOLERANCE = 1e-9
"""Absolute tolerance (in prototile units) when fitting a rule child onto its prototile."""

MAJOR_SHARE = 0.1
"""Prototiles covering at least this share of the plane must keep a hole; thinner ones may stay solid."""

INSET_BISECTIONS = 40
"""Bisection steps for ``insets``."""

MIN_TILES_ACROSS = 3
"""The inner rectangle's shorter side must span at least this many ``tile_mm``: a repeating pattern, not one motif."""

Corners = tuple[complex, ...]


class Child(NamedTuple):
    """A child in its parent's inflated frame: ``z -> a * (conj(z) if flip else z) + b`` of prototile ``kind``."""

    kind: str
    a: complex
    flip: bool
    b: complex


@dataclass(frozen=True)
class Rule:
    inflation: float
    prototiles: dict[str, np.ndarray]
    children: dict[str, tuple[Child, ...]]
    seed: str


def _fit(proto: np.ndarray, corners: Corners, flip: bool | None) -> tuple[complex, bool, complex]:
    """The congruence mapping ``proto`` onto ``corners`` (any cyclic order and direction), with ``flip`` if given."""
    target = np.array(corners, dtype=complex)
    if len(target) != len(proto):
        raise ValueError(f"child has {len(target)} corners, its prototile {len(proto)}")
    for mirrored in (False, True) if flip is None else (flip,):
        source = np.conj(proto) if mirrored else proto
        for ring in (target, target[::-1]):
            for shift in range(len(ring)):
                w = np.roll(ring, -shift)
                a = (w[1] - w[0]) / (source[1] - source[0])
                b = w[0] - a * source[0]
                if abs(abs(a) - 1) < FIT_TOLERANCE and np.allclose(a * source + b, w, atol=FIT_TOLERANCE, rtol=0):
                    return complex(a), mirrored, complex(b)
    raise ValueError(f"child {corners} is not congruent to its prototile")


def _rule(inflation: float, prototiles: dict[str, Corners], children: dict[str, list[tuple]], seed: str) -> Rule:
    """Build a ``Rule`` from child corner lists ``(kind, corners[, flip])``, fitting each child onto its prototile."""
    protos = {k: np.array(v, dtype=complex) for k, v in prototiles.items()}
    fitted = {
        parent: tuple(Child(spec[0], *_fit(protos[spec[0]], spec[1], spec[2] if len(spec) > 2 else None)) for spec in specs)
        for parent, specs in children.items()
    }
    return Rule(inflation, protos, fitted, seed)


def _pts(*xy: tuple[float, float]) -> Corners:
    return tuple(complex(x, y) for x, y in xy)


def _ammann_a3() -> Rule:
    p, q = PHI, 1 / PHI  # q = PHI - 1
    s5 = p + q  # sqrt 5
    protos = {
        "s": _pts((0, 0), (p, 0), (p, 1), (q, 1), (q, q), (0, q)),
        "m": _pts((0, 0), (2, 0), (2, q), (p, q), (p, p), (1, p), (1, 1), (0, 1)),
        "l": _pts((q**3, 0), (p, 0), (p, q), (2 * q, q), (2 * q, p), (q, p), (q, 1), (0, 1), (0, q), (q**3, q)),
    }
    children = {
        "s": [
            ("m", protos["m"]),
            ("s", _pts((p, q), (2, q), (2, 0), (p * p, 0), (p * p, p), (p, p))),
        ],
        "m": [
            ("s", _pts((0, 0), (1, 0), (1, 1), (q, 1), (q, p), (0, p))),
            ("l", _pts((1, 0), (p, 0), (p, q), (s5, q), (s5, 1), (2, 1), (2, p), (q, p), (q, 1), (1, 1))),
            ("s", _pts((p, p), (2, p), (2, 1), (p * p, 1), (p * p, p * p), (p, p * p))),
            ("s", _pts((p, 0), (2 * p, 0), (2 * p, 1), (s5, 1), (s5, q), (p, q))),
        ],
        "l": [
            ("l", _pts((q * q, 0), (1, 0), (1, q), (p, q), (p, 1), (2 - q, 1), (2 - q, p), (0, p), (0, 1), (q * q, 1))),
            ("s", _pts((1, p), (2 - q, p), (2 - q, 1), (2, 1), (2, p * p), (1, p * p))),
            ("s", _pts((1, 0), (p * p, 0), (p * p, 1), (p, 1), (p, q), (1, q))),
        ],
    }
    return _rule(PHI, protos, children, "m")


def _ammann_a4() -> Rule:
    s, t, r, lam = SQRT2 - 1, 2 - SQRT2, SQRT2, SILVER
    protos = {
        "r": _pts((0, 0), (1, 0), (1, s), (r, s), (r, 1 + s), (s, 1 + s), (s, 1), (0, 1)),
        "w": _pts((0, 0), (1, 0), (1, r), (t, r), (t, 1), (0, 1)),
    }
    mid_r = _pts((1, r), (r, r), (r, 1), (lam, 1), (lam, 2), (2, 2), (2, lam), (1, lam))
    left_w = _pts((0, 1), (s, 1), (s, r), (1, r), (1, lam), (0, lam))
    low_w = _pts((1, 0), (lam, 0), (lam, 1), (r, 1), (r, s), (1, s))
    children = {
        "r": [
            ("r", protos["r"]),
            ("r", mid_r),
            ("r", tuple(z + 2 + 2j for z in protos["r"])),
            ("w", _pts((1, lam), (2, lam), (2, 3), (lam, 3), (lam, 2 + r), (1, 2 + r))),
            ("w", left_w),
            ("w", _pts((lam, 1), (2 + r, 1), (2 + r, lam), (3, lam), (3, 2), (lam, 2))),
            ("w", low_w),
        ],
        "w": [
            ("r", protos["r"]),
            ("r", mid_r),
            ("w", _pts((r, lam), (r, 2 + r), (lam, 2 + r), (lam, 2), (2, 2), (2, lam))),
            ("w", left_w),
            ("w", low_w),
        ],
    }
    return _rule(SILVER, protos, children, "r")


def _golden_triangle() -> Rule:
    lam = math.sqrt(PHI)
    big = _pts((0, 0), (lam, 0), (0, PHI))
    x, y = complex(PHI, 0), complex(0, PHI * lam)
    foot = x + (y - x) * ((-x) * np.conj(y - x)).real / abs(y - x) ** 2  # altitude foot from the right angle
    children = {"a": [("b", big)], "b": [("a", (0, x, foot)), ("b", (0, y, foot))]}
    return _rule(lam, {"a": _pts((0, 0), (1, 0), (0, lam)), "b": big}, children, "b")


def _armchair() -> Rule:
    proto = _pts((0, 0), (1, 0), (1, 2), (2, 2), (2, 3), (0, 3))
    children = {
        "l": [
            ("l", _pts((0, 0), (2, 0), (2, 3), (1, 3), (1, 1), (0, 1))),
            ("l", _pts((0, 1), (1, 1), (1, 3), (2, 3), (2, 4), (0, 4))),
            ("l", _pts((0, 4), (3, 4), (3, 5), (1, 5), (1, 6), (0, 6))),
            ("l", _pts((1, 5), (3, 5), (3, 4), (4, 4), (4, 6), (1, 6))),
        ]
    }
    return _rule(2.0, {"l": proto}, children, "l")


def _half_hex() -> Rule:
    h = SQRT3 / 2
    children = {
        "h": [
            ("h", _pts((0, 0), (1, 0), (1.5, h), (1, 2 * h))),
            ("h", _pts((1, 0), (3, 0), (2.5, h), (1.5, h))),
            ("h", _pts((3, 0), (4, 0), (3, 2 * h), (2.5, h))),
            ("h", _pts((1, 2 * h), (1.5, h), (2.5, h), (3, 2 * h))),
        ]
    }
    return _rule(2.0, {"h": _pts((0, 0), (2, 0), (1.5, h), (0.5, h))}, children, "h")


def _pentiamond() -> Rule:
    h = SQRT3 / 2
    protos = {
        "a": _pts((0, 0), (2, 0), (2.5, h), (1.5, h), (1, 2 * h)),
        "v": _pts((0, 0), (1, 0), (1.5, h), (1, 2 * h), (0.5, h), (0, 2 * h), (-0.5, h)),
    }
    children = {
        "a": [
            ("a", protos["a"]),
            ("v", _pts((2, 2 * h), (3, 2 * h), (3.5, h), (3, 0), (2, 0), (2.5, h), (1.5, h))),
            ("a", _pts((1.5, h), (2, 2 * h), (3, 2 * h), (2, 4 * h), (1, 2 * h))),
            ("a", _pts((3, 0), (4, 0), (5, 2 * h), (3, 2 * h), (3.5, h))),
        ],
        "v": [
            ("v", _pts((0, 0), (1, 0), (1.5, h), (0.5, h), (1, 2 * h), (0, 2 * h), (-0.5, h))),
            ("v", _pts((1, 0), (2, 0), (2.5, h), (2, 2 * h), (1, 2 * h), (0.5, h), (1.5, h))),
            ("a", _pts((-0.5, h), (0, 2 * h), (1, 2 * h), (0, 4 * h), (-1, 2 * h))),
            ("a", _pts((1, 2 * h), (2, 2 * h), (2.5, h), (3, 2 * h), (2, 4 * h))),
        ],
    }
    return _rule(2.0, protos, children, "v")


NEEDLE_ANGLES = {"n": (1, 1), "d": (1, 2), "b": (1, 3), "m": (1, 4), "c": (2, 2), "o": (2, 3), "y": (3, 3)}
"""Needle-deltoid triangles: angles at the ends ``L``, ``R`` of the top side in multiples of 20 deg."""

NEEDLE_CUTS: dict[str, tuple[tuple[int, int, int], tuple[tuple[str, str], ...]]] = {
    "n": ((1, 0, 0), (("n", "LTB"), ("d", "TRB"))),
    "d": ((2, 1, 0), (("n", "LTQ"), ("d", "QTB"), ("c", "TRB"))),
    "b": ((4, 4, 0), (("m", "LTQ"), ("b", "TRQ"), ("c", "QRB"))),
    "m": ((4, 3, 0), (("b", "LTQ"), ("m", "TQB"), ("o", "TRB"))),
    "c": ((4, 3, 1), (("o", "LTQ"), ("d", "TRP"), ("c", "TPQ"), ("b", "QPB"))),
    "o": ((4, 2, 3), (("c", "LTQ"), ("y", "TRP"), ("o", "TPQ"), ("m", "QPB"))),
    "y": ((2, 4, 2), (("o", "LTQ"), ("o", "TRP"), ("o", "QPB"), ("y", "TPQ"))),
}
"""Per triangle: cut points ``T`` on L-R, ``Q`` on L-B and ``P`` on R-B at ``s_k`` from L, L and R (``k = 0``: none), and its children."""


def _needle_deltoid() -> Rule:
    lam = 2 * math.cos(math.pi / 9)

    def corners(kind: str, scale: float = 1.0) -> Corners:
        left, right = (math.pi / 9 * k for k in NEEDLE_ANGLES[kind])
        bottom = math.pi - left - right
        return (0j, complex(scale * math.sin(bottom), 0), scale * math.sin(right) * complex(math.cos(left), math.sin(left)))

    children: dict[str, list[tuple]] = {}
    for kind, ((kt, kq, kp), kids) in NEEDLE_CUTS.items():
        lo, ro, bo = corners(kind, lam)
        pts = {
            "L": lo,
            "R": ro,
            "B": bo,
            "T": lo + (ro - lo) / abs(ro - lo) * math.sin(kt * math.pi / 9),
            "Q": lo + (bo - lo) / abs(bo - lo) * math.sin(kq * math.pi / 9),
            "P": ro + (bo - ro) / abs(bo - ro) * math.sin(kp * math.pi / 9),
        }
        children[kind] = [(child, tuple(pts[c] for c in names)) for child, names in kids]
    return _rule(lam, {k: corners(k) for k in NEEDLE_ANGLES}, children, "y")


def _tuebingen() -> Rule:
    ha, ho = math.sqrt(PHI**2 - 0.25), math.sqrt(1 - PHI**2 / 4)
    p0, p1, p2 = 0j, complex(PHI, 0), complex(PHI / 2, PHI * ha)
    ql, qr = p0 + (p2 - p0) / PHI**2, p1 + (p2 - p1) / PHI**2
    o2 = complex(PHI**2 / 2, PHI * ho)
    children = {
        "acute": [("acute", (ql, qr, p2), True), ("obtuse", (p0, ql, qr), True), ("acute", (p0, p1, qr), False)],
        "obtuse": [("obtuse", (0, 1, o2), False), ("acute", (1, PHI**2, o2), False)],
    }
    protos = {"acute": _pts((0, 0), (1, 0), (0.5, ha)), "obtuse": _pts((0, 0), (PHI, 0), (PHI / 2, ho))}
    return _rule(PHI, protos, children, "acute")


def _domino() -> Rule:
    proto = _pts((0, 0), (2, 0), (2, 1), (0, 1))
    children = {
        "d": [
            ("d", _pts((0, 0), (1, 0), (1, 2), (0, 2))),
            ("d", _pts((1, 0), (3, 0), (3, 1), (1, 1))),
            ("d", _pts((1, 1), (3, 1), (3, 2), (1, 2))),
            ("d", _pts((3, 0), (4, 0), (4, 2), (3, 2))),
        ]
    }
    return _rule(2.0, {"d": proto}, children, "d")


def _equithirds() -> Rule:
    h = SQRT3 / 2
    v0, v1, v2 = 0j, complex(SQRT3, 0), complex(h, 1.5)
    centre = complex(h, 0.5)
    d, e, apex = 1 + 0j, 2 + 0j, complex(1.5, h)
    children = {
        "e": [("o", (v0, v1, centre)), ("o", (v1, v2, centre)), ("o", (v2, v0, centre))],
        "o": [("o", (0, d, apex)), ("e", (d, e, apex)), ("o", (e, 3, apex))],
    }
    return _rule(SQRT3, {"e": _pts((0, 0), (1, 0), (0.5, h)), "o": _pts((0, 0), (SQRT3, 0), (h, 0.5))}, children, "e")


def _fibonacci_squares() -> Rule:
    p, q = PHI, PHI + 1  # q = PHI ** 2
    protos = {"b": _pts((0, 0), (p, 0), (p, p), (0, p)), "r": _pts((0, 0), (1, 0), (1, p), (0, p)), "s": _pts((0, 0), (1, 0), (1, 1), (0, 1))}
    crosswise = ("r", _pts((0, p), (0, q), (p, q), (p, p)), True)  # the upright rectangle mirrored in the diagonal
    children = {
        "b": [("b", protos["b"]), crosswise, ("s", _pts((p, p), (q, p), (q, q), (p, q))), ("r", _pts((p, 0), (q, 0), (q, p), (p, p)), False)],
        "r": [("b", protos["b"]), crosswise],
        "s": [("b", protos["b"])],
    }
    return _rule(PHI, protos, children, "b")


DANZER_MARKS = {"a": (0, 1, 2), "b": (0, 1, 2), "c": (1, 0, 2)}
"""Danzer triangles: indices of the dotted base corner, the other base corner and the apex."""


def _danzer_7fold() -> Rule:
    s1, s2, s3 = (math.sin(k * math.pi / 7) for k in (1, 2, 3))
    lam = 1 + s2 / s1

    def ray(angle_sevenths: int) -> complex:
        return complex(math.cos(angle_sevenths * math.pi / 7), math.sin(angle_sevenths * math.pi / 7))

    def isosceles(base: float) -> Corners:
        return (0j, complex(base, 0), complex(base / 2, math.sqrt(s3**2 - base**2 / 4)))

    def turn(d: complex, o: complex, a: complex) -> float:
        return (np.conj(o - d) * (a - d)).imag

    protos = {"a": isosceles(s1), "b": isosceles(s1 + s2), "c": isosceles(s2 + s3)}
    proto_turn = {k: turn(*(protos[k][i] for i in DANZER_MARKS[k])) > 0 for k in protos}

    def child(kind: str, dot: complex, other: complex, apex: complex) -> tuple:
        return (kind, (dot, other, apex), (turn(dot, other, apex) > 0) != proto_turn[kind])

    # (1, 3, 3) needle: apex t, base l-r; legs cut at hl, hr; p the apex of the (2, 2, 3) child on l-r.
    l, r = 0j, complex(lam * s1, 0)
    t = lam * s3 * ray(3)
    hl, hr = (s2 + s3) * ray(3), r + (s2 + s3) * ray(4)
    p = s3 * ray(2)
    needle = [child("a", hr, hl, t), child("a", hr, hl, p), child("c", hl, l, p), child("c", hr, r, p), child("b", l, r, p)]
    # (2, 2, 3) triangle: base 0-w, apex t; x1, x2 on the base, y1, y2 on the legs.
    w = lam * (s1 + s2)
    t = lam * s3 * ray(2)
    x1, x2 = complex(s1 + s2, 0), complex(s1 + s2 + s3, 0)
    y1, y2 = s3 * ray(2), w + s3 * ray(5)
    o = x1 + s3 * ray(1)
    q, q2 = x1 + (s1 + s2) * ray(3), x2 + (s1 + s2) * ray(4)
    middle = [
        child("a", x2, o, x1),
        child("b", 0j, x1, y1),
        child("b", x1, q, y1),
        child("b", x1, q, o),
        child("b", x2, q2, y2),
        child("b", w, x2, y2),
        child("c", y1, t, q),
        child("c", y2, t, q2),
        child("c", o, t, q),
    ]
    # (1, 1, 5) triangle: base 0-w, apex t; p1 on the left leg, x1, x2, x3 on the base, y on the right leg.
    w = lam * (s2 + s3)
    t = lam * s3 * ray(1)
    p1 = s3 * ray(1)
    x1 = complex(s3, 0)
    m = x1 + s3 * ray(1)
    x2, x3 = x1 + s2 + s3, x1 + s2 + s3 + s1 + s2
    y = w + (s2 + s3) * ray(6)
    flat = [
        child("a", x1, p1, 0j),
        child("a", x1, p1, m),
        child("c", x1, x2, m),
        child("c", p1, t, m),
        child("b", t, x2, m),
        child("b", t, x2, y),
        child("b", x2, x3, y),
        child("c", y, w, x3),
    ]
    return _rule(lam, protos, {"a": needle, "b": middle, "c": flat}, "b")


BUILDERS = {
    "ammann_a3": _ammann_a3,
    "ammann_a4": _ammann_a4,
    "golden_triangle": _golden_triangle,
    "armchair": _armchair,
    "half_hex": _half_hex,
    "pentiamond": _pentiamond,
    "needle_deltoid": _needle_deltoid,
    "tuebingen": _tuebingen,
    "domino": _domino,
    "equithirds": _equithirds,
    "fibonacci_squares": _fibonacci_squares,
    "danzer_7fold": _danzer_7fold,
}


@cache
def rule(tiling: str) -> Rule:
    """The exact substitution rule of ``tiling`` (prototiles at unit scale, children in the inflated frame)."""
    return BUILDERS[tiling]()


def substitution_matrix(r: Rule) -> tuple[list[str], np.ndarray]:
    """Prototile names and the matrix ``M[i, j]`` = number of children of kind ``i`` in the rule of kind ``j``."""
    kinds = list(r.prototiles)
    m = np.zeros((len(kinds), len(kinds)))
    for j, parent in enumerate(kinds):
        for child in r.children[parent]:
            m[kinds.index(child.kind), j] += 1
    return kinds, m


def proto_areas(r: Rule) -> np.ndarray:
    return np.array([shapely.Polygon(np.stack([v.real, v.imag], axis=1)).area for v in r.prototiles.values()])


@cache
def frequencies(tiling: str) -> np.ndarray:
    """Limit tile frequencies per prototile (Perron-Frobenius eigenvector of the substitution matrix), summing to 1."""
    _, m = substitution_matrix(rule(tiling))
    values, vectors = np.linalg.eig(m)
    v = np.abs(vectors[:, np.argmax(values.real)].real)
    return v / v.sum()


@cache
def insets(tiling: str) -> np.ndarray:
    """Per prototile at unit scale: the deepest mitred inset (as ``cells_to_holes`` erodes) leaving part of it."""
    depths = []
    for v in rule(tiling).prototiles.values():
        poly = shapely.Polygon(np.stack([v.real, v.imag], axis=1))
        lo, hi = 0.0, math.sqrt(poly.area)
        for _ in range(INSET_BISECTIONS):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if not poly.buffer(-mid, join_style="mitre").is_empty else (lo, mid)
        depths.append(lo)
    return np.array(depths)


def unit_scale(tiling: str, tile_mm: float) -> float:
    """Scale from prototile units to mm giving a mean tile area of ``tile_mm ** 2``."""
    mean_area = float(frequencies(tiling) @ proto_areas(rule(tiling)))
    return tile_mm / math.sqrt(mean_area)


@dataclass(frozen=True)
class SubstitutionParams:
    tiling: Tiling = "ammann_a4"  # ammann_a3 | ammann_a4 | golden_triangle | armchair | half_hex | pentiamond | needle_deltoid | tuebingen | domino | equithirds | fibonacci_squares | danzer_7fold
    tile_mm: float = 14.0  # square root of the mean tile area
    line_mm: float = 1.8  # width of the black border between neighbouring tiles
    corner_mm: float = 0.8  # fillet radius of the white tile corners (raised to min_gap / 2 if smaller)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: SubstitutionParams) -> None:
    if p.tiling not in BUILDERS:
        raise ValueError(f"unknown tiling {p.tiling!r}; use one of {', '.join(BUILDERS)}")
    if p.tile_mm <= 0:
        raise ValueError(f"tile_mm must be > 0, got {p.tile_mm}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm")
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm}")
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    most = min(x1 - x0, y1 - y0) / MIN_TILES_ACROSS
    if p.tile_mm > most:
        raise ValueError(f"tile_mm {p.tile_mm:g} is too large for a repeating pattern; use tile_mm <= {math.floor(most * 10) / 10:g}")
    need = p.line_mm / 2 + fillet_radius(p.corner_mm, p.min_gap_mm)
    r = rule(p.tiling)
    shares = frequencies(p.tiling) * proto_areas(r)
    major = shares / shares.sum() >= MAJOR_SHARE
    scale = unit_scale(p.tiling, p.tile_mm)
    depths = insets(p.tiling)
    worst = int(np.argmin(np.where(major, depths, np.inf)))
    if depths[worst] * scale <= need:
        required = p.tile_mm * need / (depths[worst] * scale)
        name = list(r.prototiles)[worst]
        raise ValueError(
            f"tile_mm {p.tile_mm:g} is too small: the {p.line_mm / 2:g} mm half border plus the fillet radius"
            f" empty the {name!r} tiles of {p.tiling}; use tile_mm >= {math.floor(required * 10 + 1) / 10:g}"
        )


def _corners(r: Rule, kinds: np.ndarray, a: np.ndarray, flip: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    """World corners per tile (complex arrays), in the order of ``kinds``."""
    out: list[np.ndarray] = [np.empty(0, complex)] * len(kinds)
    for k, (name, proto) in enumerate(r.prototiles.items()):
        idx = np.flatnonzero(kinds == k)
        if len(idx) == 0:
            continue
        pts = a[idx, None] * np.where(flip[idx, None], np.conj(proto)[None, :], proto[None, :]) + b[idx, None]
        for i, row in zip(idx, pts, strict=True):
            out[i] = row
    return out


def _inflate(r: Rule, kinds: np.ndarray, a: np.ndarray, flip: np.ndarray, b: np.ndarray):
    """One deflation step: every tile is replaced by its children at ``1 / inflation`` of its scale."""
    names = list(r.prototiles)
    nk, na, nf, nb = [], [], [], []
    for k, name in enumerate(names):
        idx = np.flatnonzero(kinds == k)
        if len(idx) == 0:
            continue
        pa, pf, pb = a[idx], flip[idx], b[idx]
        for child in r.children[name]:
            ca = np.where(pf, np.conj(child.a), child.a)
            cb = np.where(pf, np.conj(child.b), child.b)
            nk.append(np.full(len(idx), names.index(child.kind)))
            na.append(pa * ca / r.inflation)
            nb.append(pa * cb / r.inflation + pb)
            nf.append(pf ^ child.flip)
    return np.concatenate(nk), np.concatenate(na), np.concatenate(nf), np.concatenate(nb)


def tile(params: SubstitutionParams) -> tuple[np.ndarray, np.ndarray, int]:
    """Unclipped tiles meeting the inner rectangle: ``(prototile names, shapely polygons, deflation steps)``."""
    p = params
    r = rule(p.tiling)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    scale = unit_scale(p.tiling, p.tile_mm)
    names = list(r.prototiles)
    seed = names.index(r.seed)
    proto = r.prototiles[r.seed]
    circle = shapely.maximum_inscribed_circle(shapely.Polygon(np.stack([proto.real, proto.imag], axis=1)), 1e-6)
    (cx, cy), _ = shapely.get_coordinates(circle)
    reach = math.hypot(x1 - x0, y1 - y0) / 2
    steps = max(0, math.ceil(math.log(reach / (shapely.length(circle) * scale), r.inflation)))
    size = scale * r.inflation**steps
    kinds = np.array([seed])
    a = np.array([complex(size)])
    flip = np.array([False])
    b = np.array([complex((x0 + x1) / 2, (y0 + y1) / 2) - size * complex(cx, cy)])
    for _ in range(steps):
        kinds, a, flip, b = _inflate(r, kinds, a, flip, b)
        corners = _corners(r, kinds, a, flip, b)
        lo_x = np.array([c.real.min() for c in corners])
        hi_x = np.array([c.real.max() for c in corners])
        lo_y = np.array([c.imag.min() for c in corners])
        hi_y = np.array([c.imag.max() for c in corners])
        keep = (lo_x < x1) & (hi_x > x0) & (lo_y < y1) & (hi_y > y0)
        kinds, a, flip, b = kinds[keep], a[keep], flip[keep], b[keep]
    corners = _corners(r, kinds, a, flip, b)
    polys = np.array([shapely.Polygon(np.stack([c.real, c.imag], axis=1)) for c in corners], dtype=object)
    return np.array(names)[kinds], polys, steps


def _round_material_corners(holes: list[Polygon], radius_mm: float) -> list[Polygon]:
    """Close every hole with a disk of ``radius_mm``, rounding the sharp material spikes in its reflex corners.

    The V pentiamond's 60 deg notch would otherwise leave a material spike thinner than the minimum
    feature at its tip. A closing only fills a hole's own concave corners, shortening such a spike
    by at most ``radius_mm`` while the neighbouring hole in the notch stays ``line_mm / sin 30 deg``
    from its tip, so holes remain ``line_mm`` apart.
    """
    polys = np.array([shapely.Polygon(h) for h in holes], dtype=object)
    closed = shapely.buffer(shapely.buffer(polys, radius_mm, quad_segs=QUAD_SEGS), -radius_mm, quad_segs=QUAD_SEGS)
    return [coords(shapely.Polygon(c.exterior)) for c in closed]


def generate(params: SubstitutionParams) -> Pattern:
    """Build the tiling pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    kinds, tiles, steps = tile(p)
    cells = shapely.intersection(tiles, inner)
    inside = shapely.area(cells) > 0
    opened = cells_to_holes(
        cells[inside], line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    holes = _round_material_corners(opened, p.min_feature_mm / 2 + FILLET_MARGIN_MM)
    white = sum(shapely.Polygon(h).area for h in holes)
    material = 1 - white / inner.area
    lo, hi = COVERAGE_RANGE
    if not lo <= material <= hi:
        raise ValueError(
            f"material covers {material:.0%} of the inner area, outside {lo:.0%}-{hi:.0%};"
            f" {'raise tile_mm or thin line_mm' if material > hi else 'thicken line_mm'}"
        )
    meta: dict[str, object] = {
        "tiling": p.tiling,
        "tile_mm": round(p.tile_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "inflation": round(rule(p.tiling).inflation, 4),
        "steps": steps,
        "tiles": int(np.count_nonzero(inside)),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "substitution", meta)
