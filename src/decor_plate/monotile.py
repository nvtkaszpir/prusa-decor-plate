"""Aperiodic monotiles and single-prototile substitution tilings: rounded white tiles in black borders.

``tiling`` picks the prototile:

* ``hat`` - the "einstein" of Smith, Myers, Kaplan and Goodman-Strauss, "An aperiodic monotile"
  (https://arxiv.org/abs/2303.10798): a 13-sided polykite, mirrored copies included. The patch is
  grown with the paper's H/T/P/F metatile substitution as implemented in Kaplan's reference
  hatviz (https://github.com/isohedral/hatviz, ``hat.js``; BSD-3-Clause, notice at the hat
  section): every step assembles a 29-metatile patch from H, T, P and F metatiles by matching
  their outline edges and reads the next level's outlines off it.
* ``spectre`` - the strictly chiral monotile of Smith et al., "A chiral aperiodic monotile"
  (https://arxiv.org/abs/2305.17743): Tile(1,1), a 14-sided equilateral polygon, built with the
  paper's Spectre/Mystic substitution (Figure 2.1) and the key-point layout algorithm of its
  Appendix A (Figure A.1): a Spectre becomes a cluster of a Mystic (a two-Spectre compound) and
  seven Spectres, a Mystic a cluster of a Mystic and six Spectres, chained by coinciding key
  points and mirrored at every level. Every edge is replaced by the same S-curve, point-symmetric
  about the edge midpoint, which only fits unreflected neighbours - the curved Spectre itself.
* ``pinwheel`` - Conway and Radin's pinwheel tiling (C. Radin, "The pinwheel tilings of the plane",
  Annals of Mathematics 139, 1994; https://tilings.math.uni-bielefeld.de/substitution/pinwheel/):
  a right triangle with legs 1 and 2 splits into five copies scaled by ``1/sqrt(5)`` in Conway's
  dissection (https://en.wikipedia.org/wiki/Pinwheel_tiling): four copies meet at the midpoint of
  the long leg and the central one is turned by ``arctan(1/2)``, an irrational fraction of a turn,
  so the tiles appear in ever more orientations (both mirror images included).
* ``chair`` - the chair (L-tromino) rep-tiling (https://tilings.math.uni-bielefeld.de/substitution/chair/):
  an L of three squares splits into four half-size Ls, one in each arm and one in the bend.
* ``sphinx`` - the sphinx hexiamond rep-tiling (https://tilings.math.uni-bielefeld.de/substitution/sphinx/):
  the sphinx splits into four half-size sphinxes, three of them mirrored (the only such dissection).

Every tiling is a hierarchy of supertiles over one leaf polygon at a fixed scale; the root grows
level by level until its leaves, scaled so one tile has area ``tile_mm ** 2`` and the root's anchor
sits on the sheet centre, cover the inner rectangle. Subtrees whose bounding circle misses the
inner rectangle are skipped. Tiles clipped to the inner rectangle become holes via
``cells_to_holes`` (inset by ``line_mm / 2``, opened with the fillet radius), which keeps holes
``line_mm`` apart and at least ``min_gap`` wide, so the material stays one connected region.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache, cached_property
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Tiling = Literal["hat", "spectre", "pinwheel", "chair", "sphinx"]
Bounds = tuple[float, float, float, float]

HR3 = math.sqrt(3) / 2

HOLE_MARGIN_MM = 0.1
"""Extra tile in-diameter beyond border and fillet so whole tiles keep a visible hole."""

COVER_TOLERANCE = 1e-9
"""Uncovered fraction of the inner rectangle accepted as covered (floating-point slivers)."""

SPECTRE_BULGE = 0.15
"""Amplitude of the Spectre's S-curved edges per unit edge length."""

SPECTRE_EDGE_STEPS = 12
"""Straight segments approximating one S-curved Spectre edge."""

INSET_BISECTIONS = 30
"""Bisection steps for a tile's largest mitred inset (precision ~1e-9 of its inradius)."""


@dataclass(frozen=True)
class MonotileParams:
    tiling: Tiling = "hat"  # hat (einstein) | spectre (curved, chiral) | pinwheel | chair (L-tromino) | sphinx
    tile_mm: float = 14.0  # tile size: side of the square with the same area as one tile
    line_mm: float = 1.8  # width of the black border between neighbouring holes
    corner_mm: float = 0.8  # fillet radius of the hole corners
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(eq=False)
class Node:
    """A leaf tile (``points`` = its corners) or a supertile (``points`` = its construction outline).

    ``children`` place sub-nodes with 3x3 homogeneous affine maps into this node's frame.
    """

    points: np.ndarray
    children: list[tuple[np.ndarray, Node]] = field(default_factory=list)

    @cached_property
    def radius(self) -> float:
        """Radius around the local origin of a disc holding every leaf below this node."""
        if not self.children:
            return float(np.hypot(*self.points.T).max())
        return max(float(np.hypot(*t[:2, 2])) + _scale(t) * child.radius for t, child in self.children)


def _scale(t: np.ndarray) -> float:
    return math.sqrt(abs(np.linalg.det(t[:2, :2])))


def _apply(t: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ t[:2, :2].T + t[:2, 2]


def _translate(x: float, y: float) -> np.ndarray:
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


def _rotate(degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _linear(a: float, b: float, c: float, d: float) -> np.ndarray:
    return np.array([[a, b, 0.0], [c, d, 0.0], [0.0, 0.0, 1.0]])


def _affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The affine map sending the three points ``src`` to ``dst``."""
    rows = np.linalg.solve(np.column_stack([src, np.ones(3)]), dst).T
    return np.vstack([rows, [0.0, 0.0, 1.0]])


def _signed_area(points: np.ndarray) -> float:
    x, y = points.T
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) / 2


# --- hat: H/T/P/F metatiles ---------------------------------------------------------------------
#
# Portions adapted from hatviz (https://github.com/isohedral/hatviz), Copyright (c) 2023 Craig S. Kaplan:
# the hat outline, the initial metatiles, the patch rules and the metatile outline construction below.
#
# BSD 3-Clause License
#
# Copyright (c) 2023, Craig S. Kaplan
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


def _hex(x: float, y: float) -> tuple[float, float]:
    return (x + 0.5 * y, HR3 * y)


HAT_CORNERS = ((0, 0), (-1, -1), (0, -2), (2, -2), (2, -1), (4, -2), (5, -1), (4, 0), (3, 0), (2, 2), (0, 3), (0, 2), (-1, 2))
HAT = np.array([_hex(*p) for p in HAT_CORNERS])
"""The hat on the hexagonal grid; the metatiles place it at half size."""

HAT_PATCH_RULES: tuple[tuple[int | str, ...], ...] = (
    ("H",),
    (0, 0, "P", 2), (1, 0, "H", 2), (2, 0, "P", 2), (3, 0, "H", 2), (4, 4, "P", 2), (0, 4, "F", 3),
    (2, 4, "F", 3), (4, 1, 3, 2, "F", 0), (8, 3, "H", 0), (9, 2, "P", 0), (10, 2, "H", 0), (11, 4, "P", 2),
    (12, 0, "H", 2), (13, 0, "F", 3), (14, 2, "F", 1), (15, 3, "H", 4), (8, 2, "F", 1), (17, 3, "H", 0),
    (18, 2, "P", 0), (19, 2, "H", 2), (20, 4, "F", 3), (20, 0, "P", 2), (22, 0, "H", 2), (23, 4, "F", 3),
    (23, 0, "F", 3), (16, 0, "P", 2), (9, 4, 0, 2, "T", 2), (4, 0, "F", 3),
)  # fmt: skip
"""Patch assembly: ``(child, edge, kind, edge')`` glues edge' of a new metatile to a child's edge;
``(child, vertex, other, vertex', kind, edge')`` glues it between vertices of two children."""

HAT_GROUPS = {
    "H": (0, 9, 16, 27, 26, 6, 1, 8, 10, 15),
    "T": (11,),
    "P": (7, 2, 3, 4, 28),
    "F": (21, 20, 22, 23, 24, 25),
}
"""Patch children forming each next-level metatile."""


def _match_segment(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The similarity sending the unit interval to ``p``-``q``."""
    dx, dy = q - p
    return np.array([[dx, -dy, p[0]], [dy, dx, p[1]], [0.0, 0.0, 1.0]])


def _match_two(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """The similarity sending segment ``p1``-``q1`` to ``p2``-``q2``."""
    return _match_segment(p2, q2) @ np.linalg.inv(_match_segment(p1, q1))


def _intersect(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Intersection of the lines ``p1``-``q1`` and ``p2``-``q2``."""
    d = (q2[1] - p2[1]) * (q1[0] - p1[0]) - (q2[0] - p2[0]) * (q1[1] - p1[1])
    u = ((q2[0] - p2[0]) * (p1[1] - p2[1]) - (q2[1] - p2[1]) * (p1[0] - p2[0])) / d
    return p1 + u * (q1 - p1)


def _hat_base() -> dict[str, Node]:
    hat = Node(HAT)
    h_outline = np.array([(0, 0), (4, 0), (4.5, HR3), (2.5, 5 * HR3), (1.5, 5 * HR3), (-0.5, HR3)])
    half = _linear(0.5, 0.0, 0.0, 0.5)
    turned = _translate(0.0, 2 * HR3) @ _linear(0.5, HR3, -HR3, 0.5) @ half
    straight = np.array([[0.5, 0.0, 1.5], [0.0, 0.5, HR3], [0.0, 0.0, 1.0]])
    pair = [(straight, hat), (turned, hat)]
    return {
        "H": Node(
            h_outline,
            [
                (_match_two(HAT[5], HAT[7], h_outline[5], h_outline[0]), hat),
                (_match_two(HAT[9], HAT[11], h_outline[1], h_outline[2]), hat),
                (_match_two(HAT[5], HAT[7], h_outline[3], h_outline[4]), hat),
                (_translate(2.5, HR3) @ _linear(-0.5, -HR3, HR3, -0.5) @ _linear(0.5, 0.0, 0.0, -0.5), hat),
            ],
        ),
        "T": Node(np.array([(0, 0), (3, 0), (1.5, 3 * HR3)]), [(_translate(0.5, HR3) @ half, hat)]),
        "P": Node(np.array([(0, 0), (4, 0), (3, 2 * HR3), (-1, 2 * HR3)]), list(pair)),
        "F": Node(np.array([(0, 0), (3, 0), (3.5, HR3), (3, 2 * HR3), (-1, 2 * HR3)]), list(pair)),
    }


def _hat_patch(metatiles: dict[str, Node]) -> list[tuple[np.ndarray, Node]]:
    patch: list[tuple[np.ndarray, Node]] = []
    for rule in HAT_PATCH_RULES:
        if len(rule) == 1:
            patch.append((np.eye(3), metatiles[str(rule[0])]))
            continue
        if len(rule) == 4:
            i, edge, kind, new_edge = rule
            t, node = patch[int(i)]
            n = len(node.points)
            p, q = _apply(t, node.points[[(int(edge) + 1) % n, int(edge)]])
        else:
            i, vi, j, vj, kind, new_edge = rule
            p = _apply(patch[int(j)][0], patch[int(j)][1].points[int(vj)][None])[0]
            q = _apply(patch[int(i)][0], patch[int(i)][1].points[int(vi)][None])[0]
        new = metatiles[str(kind)]
        m = len(new.points)
        patch.append((_match_two(new.points[int(new_edge)], new.points[(int(new_edge) + 1) % m], p, q), new))
    return patch


def _recentred(outline: list[np.ndarray], children: list[tuple[np.ndarray, Node]]) -> Node:
    shape = np.array(outline)
    centre = shape.mean(axis=0)
    shift = _translate(*(-centre))
    return Node(shape - centre, [(shift @ t, child) for t, child in children])


def _hat_supertiles(metatiles: dict[str, Node]) -> dict[str, Node]:
    patch = _hat_patch(metatiles)

    def at(child: int, vertex: int) -> np.ndarray:
        t, node = patch[child]
        return _apply(t, node.points[vertex][None])[0]

    bps1, bps2 = at(8, 2), at(21, 2)
    rbps = _apply(_translate(*bps1) @ _rotate(-120) @ _translate(*(-bps1)), bps2[None])[0]
    p72, p252, p62 = at(7, 2), at(25, 2), at(6, 2)
    llc = _intersect(bps1, rbps, p62, p72)
    w = _apply(_rotate(-60), (p62 - llc)[None])[0]
    h2 = bps1 + w
    w = _apply(_rotate(-60), w[None])[0]
    h3 = at(14, 2)
    h4 = h3 - w
    outlines = {
        "H": [llc, bps1, h2, h3, h4, p62],
        "P": [p72, p72 + (bps1 - llc), bps1, llc],
        "F": [bps2, at(24, 2), at(25, 0), p252, p252 + (llc - bps1)],
    }
    corner = bps1 + (h4 - p62)
    outlines["T"] = [corner, _apply(_translate(*corner) @ _rotate(-60) @ _translate(*(-corner)), h2[None])[0], h2]
    return {kind: _recentred(outlines[kind], [patch[i] for i in group]) for kind, group in HAT_GROUPS.items()}


def _hat_levels() -> Iterator[tuple[Node, np.ndarray]]:
    metatiles = _hat_base()
    while True:
        yield metatiles["H"], np.zeros(2)  # recentred: the outline's vertex mean is the origin
        metatiles = _hat_supertiles(metatiles)


# --- spectre: Spectre and Mystic clusters (arXiv:2305.17743, Figure 2.1 and Appendix A) ----------

SPECTRE_HEADINGS = (0, -2, 1, 3, 0, 2, 5, -5, 4, 6, 6, -4, -1, -3)
"""Directions of the Spectre's 14 unit edges in steps of 30 deg: every corner turns by 90 or 120 deg,
except the straight one splitting the double edge."""


def _spectre_corners() -> np.ndarray:
    angles = np.radians(30 * np.array(SPECTRE_HEADINGS[:-1]))
    steps = np.column_stack([np.cos(angles), np.sin(angles)])
    return np.vstack([np.zeros(2), np.cumsum(steps, axis=0)])


SPECTRE = _spectre_corners()
"""Tile(1,1), the polygonal Spectre, with unit edges."""

KEY_POINTS = (3, 5, 7, 11)
"""The Spectre corners marked as key points (Appendix A, step 1); clusters keep four key points too."""

MYSTIC_PARTNER = (8, 30)
"""The Mystic: a Spectre plus a second one turned by 30 deg with its first corner on corner 8."""

CLUSTER_TURNS = (0, 1, 1, 2, 3, 3, 4, 2)
"""Orientation of each cluster slot, in sixths of a turn, around the chain (Appendix A, step 2a)."""

CLUSTER_GLUE = ((3, 1), (2, 0), (3, 1), (3, 1), (2, 0), (3, 1), (3, 3))
"""For slots 1..7: (key point of the previous slot, own key point) that coincide."""

CLUSTER_KEY_POINTS = ((6, 2), (5, 1), (3, 2), (0, 1))
"""(slot, key point) of the children that become the cluster's own key points (step 2b)."""

MYSTIC_SLOT = 7
"""The slot holding a Mystic; every other slot holds a Spectre."""

MYSTIC_CLUSTER_GAP = 2
"""The slot a Mystic cluster leaves empty."""


def _spectre_clusters(spectre: Node, mystic: Node, keys: np.ndarray) -> tuple[Node, Node, np.ndarray]:
    """Spectre and Mystic clusters of the given tiles and their key points.

    The slots are chained: each is turned to its orientation and translated so its glued key point lands
    on its predecessor's. The whole cluster is then mirrored, so handedness alternates by level.
    """
    slots = [np.eye(3)]
    for turn, (previous, own) in zip(CLUSTER_TURNS[1:], CLUSTER_GLUE, strict=True):
        rotation = _rotate(60 * turn)
        shift = _apply(slots[-1], keys[previous][None])[0] - _apply(rotation, keys[own][None])[0]
        slots.append(_translate(*shift) @ rotation)
    mirror = _linear(-1.0, 0.0, 0.0, 1.0)
    slots = [mirror @ t for t in slots]
    cluster_keys = np.array([_apply(slots[slot], keys[k][None])[0] for slot, k in CLUSTER_KEY_POINTS])
    children = [(t, mystic if slot == MYSTIC_SLOT else spectre) for slot, t in enumerate(slots)]
    return (
        Node(cluster_keys, children),
        Node(cluster_keys, [child for slot, child in enumerate(children) if slot != MYSTIC_CLUSTER_GAP]),
        cluster_keys,
    )


def _spectre_levels() -> Iterator[tuple[Node, np.ndarray]]:
    keys = SPECTRE[list(KEY_POINTS)]
    corner, turn = MYSTIC_PARTNER
    spectre = Node(SPECTRE)
    mystic = Node(keys, [(np.eye(3), spectre), (_translate(*SPECTRE[corner]) @ _rotate(turn), spectre)])
    while True:
        spectre, mystic, keys = _spectre_clusters(spectre, mystic, keys)
        yield spectre, keys.mean(axis=0)


def _curved(points: np.ndarray) -> np.ndarray:
    """Replace every edge by the same S-curve; tiles of one handedness share edges traversed oppositely,
    and a curve point-symmetric about the edge midpoint reads the same both ways."""
    ring = points if _signed_area(points) > 0 else points[::-1]
    step = np.roll(ring, -1, axis=0) - ring
    normal = np.column_stack([-step[:, 1], step[:, 0]])
    t = np.arange(SPECTRE_EDGE_STEPS) / SPECTRE_EDGE_STEPS
    bulge = SPECTRE_BULGE * np.sin(2 * math.pi * t)
    curve = ring[:, None] + t[None, :, None] * step[:, None] + bulge[None, :, None] * normal[:, None]
    return curve.reshape(-1, 2)


# --- self-similar rep-tiles ---------------------------------------------------------------------

Substitution = tuple[np.ndarray, float, tuple[tuple[tuple[float, float], ...], ...]]

SUBSTITUTIONS: dict[str, Substitution] = {
    # right triangle: 0 = acute corner, 1 = right angle (legs 2 and 1), 2 = the 63.4 deg corner
    "pinwheel": (
        np.array([(2.0, 0.0), (0.0, 0.0), (0.0, 1.0)]),
        math.sqrt(5),
        (
            ((1.0, 0.0), (0.2, 0.4), (0.0, 0.0)),  # four copies meet at the long leg's midpoint (1, 0)
            ((1.0, 0.0), (0.2, 0.4), (0.4, 0.8)),
            ((0.4, 0.8), (1.2, 0.4), (1.0, 0.0)),  # the central copy, turned by arctan(1/2)
            ((2.0, 0.0), (1.2, 0.4), (1.0, 0.0)),
            ((0.0, 0.0), (0.4, 0.8), (0.0, 1.0)),  # hypotenuse on the short leg
        ),
    ),
    "chair": (
        np.array([(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)]),
        2.0,
        (
            ((0.0, 0.0), (1.0, 0.0), (1.0, 0.5)),  # the corner
            ((0.5, 0.5), (1.5, 0.5), (1.5, 1.0)),  # the bend
            ((2.0, 0.0), (2.0, 1.0), (1.5, 1.0)),  # the arms, turned outwards
            ((0.0, 2.0), (0.0, 1.0), (0.5, 1.0)),
        ),
    ),
    "sphinx": (
        np.array([(0.0, 0.0), (3.0, 0.0), (2.5, HR3), (1.5, HR3), (1.0, 2 * HR3)]),
        2.0,
        (
            ((1.0, HR3), (2.5, HR3), (2.25, HR3 / 2)),
            ((1.5, 0.0), (0.0, 0.0), (0.25, HR3 / 2)),
            ((3.0, 0.0), (1.5, 0.0), (1.75, HR3 / 2)),
            ((1.0, 2 * HR3), (0.25, HR3 / 2), (0.75, HR3 / 2)),  # the only unmirrored child
        ),
    ),
}
"""Per rep-tile: prototile corners, inflation factor, and each child as the images of corners 0, 1, 2."""


def _lift(child: np.ndarray, inflation: float, level: int) -> np.ndarray:
    """``child`` (prototile into prototile) as a map from a level ``level - 1`` supertile into a level ``level`` one."""
    lifted = child.copy()
    lifted[:2, :2] *= inflation
    lifted[:2, 2] *= inflation**level
    return lifted


def _substitution_levels(tiling: str) -> Iterator[tuple[Node, np.ndarray]]:
    proto, inflation, children = SUBSTITUTIONS[tiling]
    maps = [_affine(proto[:3], np.array(child)) for child in children]
    anchor = np.array(shapely.maximum_inscribed_circle(ShapelyPolygon(proto)).coords[0])
    node, level = Node(proto), 0
    while True:
        yield node, anchor * inflation**level
        level += 1
        node = Node(proto * inflation**level, [(_lift(m, inflation, level), node) for m in maps])


# --- assembly ---------------------------------------------------------------------------------


def _levels(tiling: Tiling) -> Iterator[tuple[Node, np.ndarray]]:
    """Ever larger root supertiles with the point of each that goes on the centre of the covered area."""
    if tiling == "hat":
        return _hat_levels()
    if tiling == "spectre":
        return _spectre_levels()
    return _substitution_levels(tiling)


def _leaf(node: Node) -> np.ndarray:
    """Corners of the first leaf below ``node``, at the size the hierarchy places it."""
    t = np.eye(3)
    while node.children:
        child_t, node = node.children[0]
        t = t @ child_t
    return _apply(t, node.points)


def _outline(tiling: Tiling, corners: np.ndarray) -> ShapelyPolygon:
    return ShapelyPolygon(_curved(corners) if tiling == "spectre" else corners)


def _leaves(root: Node, t: np.ndarray, bounds: Bounds) -> Iterator[np.ndarray]:
    """Corners of every leaf below ``root`` placed by ``t`` whose bounding disc meets ``bounds``."""
    x0, y0, x1, y1 = bounds
    stack = [(root, t)]
    while stack:
        node, t = stack.pop()
        cx, cy = t[:2, 2]
        if math.hypot(max(x0 - cx, 0.0, cx - x1), max(y0 - cy, 0.0, cy - y1)) >= node.radius * _scale(t):
            continue
        if node.children:
            stack.extend((child, t @ child_t) for child_t, child in reversed(node.children))
        else:
            yield _apply(t, node.points)


def tiles(tiling: Tiling, tile_mm: float, bounds: Bounds) -> list[ShapelyPolygon]:
    """Unclipped tiles of area ``tile_mm ** 2`` covering ``bounds``, the root's anchor on its centre.

    Only tiles whose bounding disc meets ``bounds`` are returned.
    """
    x0, y0, x1, y1 = bounds
    area = shapely.box(*bounds)
    half_diagonal = math.hypot(x1 - x0, y1 - y0) / 2
    levels = _levels(tiling)
    while True:
        root, anchor = next(levels)
        scale = tile_mm / math.sqrt(abs(_signed_area(_leaf(root))))
        if root.radius * scale < half_diagonal:
            continue
        place = _translate((x0 + x1) / 2, (y0 + y1) / 2) @ _linear(scale, 0.0, 0.0, scale) @ _translate(*(-anchor))
        found = [_outline(tiling, corners) for corners in _leaves(root, place, bounds)]
        if area.difference(shapely.union_all(found)).area <= COVER_TOLERANCE * area.area:
            return found


@cache
def inset_ratio(tiling: Tiling) -> float:
    """Largest mitred inset that leaves part of a tile of unit area, as used by ``cells_to_holes``.

    A mitred inset cuts past reflex corners (hat, chair, sphinx), so it is below the inradius; it is
    found by bisection between zero and the inradius.
    """
    root, _ = next(_levels(tiling))
    corners = _leaf(root)
    unit = _outline(tiling, corners / math.sqrt(abs(_signed_area(corners))))
    low, high = 0.0, shapely.maximum_inscribed_circle(unit, tolerance=1e-6).length
    for _ in range(INSET_BISECTIONS):
        mid = (low + high) / 2
        low, high = (mid, high) if not unit.buffer(-mid, join_style="mitre").is_empty else (low, mid)
    return low


def _validate(p: MonotileParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    required = (p.line_mm + 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM) / (2 * inset_ratio(p.tiling))
    if p.tile_mm < required:
        raise ValueError(
            f"tile_mm {p.tile_mm:g} is too small for {p.tiling} tiles: the hole left inside the {p.line_mm:g} mm"
            f" border must be at least min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm;"
            f" use tile_mm >= {math.ceil(required * 10) / 10:g}"
        )


def generate(params: MonotileParams) -> Pattern:
    """Build the monotile pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = (cell.intersection(inner) for cell in tiles(p.tiling, p.tile_mm, inner_bounds(p.width_mm, p.height_mm, p.frame_mm)))
    holes = cells_to_holes(
        [cell for cell in clipped if not cell.is_empty],
        line_mm=p.line_mm,
        radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    meta: dict[str, object] = {
        "tiling": p.tiling,
        "tile_mm": round(p.tile_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "monotile", meta)
