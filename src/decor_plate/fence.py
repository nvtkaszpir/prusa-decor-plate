"""Fence: wire meshes and fences drawn as a connected black wire network.

Every ``mesh`` is a network of black wires of width ``wire_mm`` (segments buffered by half the
width) anchored on the sheet centre and clipped to the area inside the frame; the white openings
between the wires are the holes (``geometry.strokes_to_holes``). ``cell_mm`` is the mesh size.

* ``chainlink``: chain-link fabric, i.e. vertical wires bent into zig-zags whose bends hook into
  the bends of both neighbours, interlocking into square diamonds ``cell_mm`` across. Each hooked
  joint is drawn as the two bends overshooting each other into a small knot, and the top and
  bottom selvages are knuckled: the bend rows are fitted to the inner edges and the wire pairs
  meeting there are bent back into round loops (knuckles) against the frame
  (https://en.wikipedia.org/wiki/Chain-link_fencing,
  https://chainlinkfittings.com/store/resources/resources-hub/residential-chain-link-fence-specifications.html,
  ASTM A392 https://www.astm.org/a0392-11ar22.html).
* ``chicken_wire``: hexagonal wire netting (poultry netting), vertically elongated hexagons
  ``cell_mm`` wide whose vertical sides are two neighbouring wires twisted around each other
  (drawn as two intertwined sine strands, a scalloped double-wire segment) and whose slanted
  sides are single wires (https://en.wikipedia.org/wiki/Chicken_wire,
  https://ferrierwire.com/chicken-wire-mesh.html, IS 16014 double-twisted hexagonal mesh
  https://law.resource.org/pub/in/bis/S08/is.16014.2012.pdf).
* ``expanded_metal``: a slit and stretched sheet: staggered diamonds with a long way of the
  diamond (LWD) ``cell_mm`` horizontal and a short way (SWD) ``EXPANDED_SWD_SHARE`` of it; at every
  bond (the solid intersection of two strands) a short horizontal bar flattens the diamond tips,
  and the strands, twisted out of the sheet plane, show a wider face on the falling strands than
  on the rising ones (https://en.wikipedia.org/wiki/Expanded_metal, EMMA 557
  https://www.naamm.org/content/uploads/products/emma-557_2025_final.pdf).
* ``welded_mesh``: welded wire fence panel, a rectangular grid of vertical line wires every
  ``cell_mm / 2`` and horizontal cross wires every ``cell_mm`` (the common 2 x 4 inch fence
  mesh proportion) with a round weld bead at every crossing
  (https://en.wikipedia.org/wiki/Welded_wire_mesh).
* ``lattice_fence``: a diagonal garden trellis of flat slats crossing at right angles, slat
  pitch ``cell_mm``; every slat shows a groove down its middle, so the slats read as boards, and
  the grooves of the falling slats run through every crossing while those of the rising slats
  stop at the falling slats laid over them (https://en.wikipedia.org/wiki/Trellis_(architecture)).

Why the contest rules hold:

* feature width: wires are segments buffered by ``wire_mm / 2`` >= min feature (slats keep
  ``wire_mm`` of board beside their groove); every wire ends on another wire or beyond the inner
  area, so the network has no loose ends and, clipped to the inner rectangle, is attached to the
  frame wherever it crosses the inner edge (the lattice's grooved slats split into strips that
  each run from frame to frame);
* gap width and connectivity: holes are the white openings between wires opened with a disk of
  radius >= min_gap / 2 (``geometry.strokes_to_holes``), disjoint and simply connected inside the
  solid inner rectangle; slivers too thin to keep (inside the knots and twists) stay black;
* if the opening would drop more than ``1 - MIN_KEPT_SHARE`` of the white area of a sample
  patch, the mesh is too fine for the wires and the minimum gap, and ``generate`` raises with a
  larger ``cell_mm``.

The geometry is implemented from scratch from the cited descriptions; no code was copied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Mesh = Literal["chainlink", "chicken_wire", "expanded_metal", "welded_mesh", "lattice_fence"]

CORNER_MM = 0.6
"""Fillet radius of the opening corners (at least half the minimum gap is used)."""

HOOK_SHARE = 0.5
"""How far, in wire widths, each chain-link bend overshoots the neighbour it hooks into."""

KNUCKLE_MARGIN_MM = 0.4
"""Extra inner diameter of a chain-link knuckle loop beyond twice the opening radius, so it stays open."""

KNUCKLE_OVERLAP_SHARE = 0.3
"""How far, in wire widths, the knuckle loops reach into the frame, so no hairline gap pinches beside them."""

CHICKEN_TWIST_SHARE = 0.45
"""Length of the twisted vertical hexagon sides, as a share of ``cell_mm``."""

CHICKEN_RISE_SHARE = 0.45
"""Rise of the slanted single-wire hexagon sides, as a share of ``cell_mm``."""

TWIST_AMPLITUDE_SHARE = 0.35
"""Sideways swing of each twisted strand, in wire widths (below 0.5 the strands never part)."""

TWIST_TURNS = 1.5
"""Full turns of the two strands along one twisted side."""

TWIST_SAMPLES = 24
"""Points per twisted strand."""

EXPANDED_SWD_SHARE = 0.55
"""Short way of the expanded-metal diamond (SWD) as a share of the long way (LWD = ``cell_mm``)."""

BOND_SHARE = 0.18
"""Length of the horizontal bond bar at every expanded-metal node, as a share of the LWD."""

STRAND_FACE_SHARE = 1.25
"""Width of the falling expanded-metal strands, in wire widths (the twisted strand's broad face)."""

WELD_SHARE = 1.3
"""Radius of the weld beads of the welded mesh, in wire widths."""

GROOVE_MARGIN_MM = 0.3
"""Extra width of the lattice slat groove beyond twice the opening radius, so it stays open."""

MIN_KEPT_SHARE = 0.7
"""Least share of the white area of a sample patch that must survive the min-gap opening."""

CELL_SEARCH_STEP = 1.1
"""Growth factor when searching a feasible ``cell_mm`` to suggest."""

PATCH_CELLS = 3.0
"""Half size of the feasibility sample patch, in cells; white area is measured in its middle third."""

QUAD_SEGS = 4
"""Segments per quarter circle of round wire ends and joints."""


@dataclass(frozen=True)
class FenceParams:
    # wire mesh: chainlink (zig-zag diamonds, knuckled edges) | chicken_wire (twisted hexagonal netting) | expanded_metal (staggered diamonds) | welded_mesh (rectangular grid with welds) | lattice_fence (diagonal slat trellis)
    mesh: Mesh = "chainlink"
    # mesh size: diamond width, hexagon width, long way of the diamond, double the line wire pitch, or slat pitch
    cell_mm: float = 14.0
    # width of the black wires (slats are two wires and a groove wide)
    wire_mm: float = 1.8
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


Box = tuple[float, float, float, float]


def _lines(segments: np.ndarray, width: float, *, cap: str = "round") -> BaseGeometry:
    """Union of the (N, 2, 2) segments buffered to ``width``."""
    lines = shapely.multilinestrings(shapely.linestrings(segments))
    return lines.buffer(width / 2, quad_segs=QUAD_SEGS, cap_style=cap)


def _index_range(lo: float, hi: float, origin: float, step: float) -> np.ndarray:
    """Integers ``k`` with ``origin + k * step`` covering ``[lo, hi]`` and one step beyond each side."""
    return np.arange(math.floor((lo - origin) / step) - 1, math.ceil((hi - origin) / step) + 2, dtype=float)


def _chainlink(p: FenceParams, cx: float, box: Box, edges: tuple[float, float] | None, radius: float) -> BaseGeometry:
    """Zig-zag wires hooked into diamonds; with ``edges`` the bend rows fit them and end in knuckles."""
    x0, y0, x1, y1 = box
    w = p.wire_mm
    a = p.cell_mm / 2
    knuckle_r = (2 * radius + KNUCKLE_MARGIN_MM + w) / 2  # centre-line radius of the knuckle loops
    if edges is None:
        rows = y0 + np.arange(-1, math.ceil((y1 - y0) / a) + 2) * a
    else:
        top = edges[0] + 2 * knuckle_r + w / 2 - KNUCKLE_OVERLAP_SHARE * w
        bottom = edges[1] - (top - edges[0])
        n = max(1, round((bottom - top) / a))
        rows = np.linspace(top, bottom, n + 1)
    ks = _index_range(x0, x1, cx, a).astype(int)
    j = np.arange(len(rows))
    hook = HOOK_SHARE * w
    wires = []
    for k in ks:
        right = (j + k) % 2 == 1  # bends right into wire k + 1, else left into wire k - 1
        xs = cx + (k + right) * a + np.where(right, hook, -hook)
        wires.append(shapely.linestrings(np.column_stack([xs, rows])))
    parts = [shapely.multilinestrings(wires).buffer(w / 2, quad_segs=QUAD_SEGS)]
    if edges is not None:
        loops = []
        for row, sign in ((0, -1.0), (len(rows) - 1, 1.0)):
            for k in ks:
                if (row + k) % 2 == 1:  # wires k and k + 1 meet here
                    centre = Point(cx + (k + 1) * a, rows[row] + sign * knuckle_r)
                    loops.append(centre.buffer(knuckle_r + w / 2, quad_segs=QUAD_SEGS).difference(centre.buffer(knuckle_r - w / 2, quad_segs=QUAD_SEGS)))
        parts.append(shapely.union_all(loops))
    return shapely.union_all(parts)


def _chicken_wire(p: FenceParams, cx: float, cy: float, box: Box) -> BaseGeometry:
    """Pointy-top hexagons: twisted double-wire vertical sides, single-wire slanted sides."""
    x0, y0, x1, y1 = box
    w, width = p.wire_mm, p.cell_mm
    twist, rise = CHICKEN_TWIST_SHARE * width, CHICKEN_RISE_SHARE * width
    pitch = twist + rise
    i, j = np.meshgrid(_index_range(x0, x1, cx, width), _index_range(y0, y1, cy, pitch))
    hx = (cx + (i + (j % 2) / 2) * width).ravel()
    hy = (cy + j * pitch).ravel()
    left, top_y, apex_y = hx - width / 2, hy - twist / 2, hy - twist / 2 - rise
    slants = np.concatenate([
        np.stack([np.column_stack([left, top_y]), np.column_stack([hx, apex_y])], axis=1),
        np.stack([np.column_stack([hx, apex_y]), np.column_stack([hx + width / 2, top_y])], axis=1),
    ])
    u = np.linspace(0.0, 1.0, TWIST_SAMPLES)
    swing = TWIST_AMPLITUDE_SHARE * w * np.sin(2 * math.pi * TWIST_TURNS * u)
    ys = top_y[:, None] + twist * u[None, :]
    strands = [np.stack([left[:, None] + sign * swing[None, :], ys], axis=-1) for sign in (1.0, -1.0)]
    twisted = shapely.multilinestrings(shapely.linestrings(np.concatenate(strands)))
    return shapely.union_all([_lines(slants, w), twisted.buffer(w / 2, quad_segs=QUAD_SEGS)])


def _expanded_metal(p: FenceParams, cx: float, cy: float, box: Box) -> BaseGeometry:
    """Staggered diamonds (LWD horizontal) with bond bars at the nodes and broad falling strands."""
    x0, y0, x1, y1 = box
    w, lwd = p.wire_mm, p.cell_mm
    swd = EXPANDED_SWD_SHARE * lwd
    i, j = np.meshgrid(_index_range(x0, x1, cx, lwd / 2), _index_range(y0, y1, cy, swd / 2))
    even = ((i + j) % 2 == 0).ravel()
    nx = (cx + i * lwd / 2).ravel()[even]
    ny = (cy + j * swd / 2).ravel()[even]
    node = np.column_stack([nx, ny])
    falling = np.stack([node, node + [lwd / 2, swd / 2]], axis=1)
    rising = np.stack([node, node + [lwd / 2, -swd / 2]], axis=1)
    half_bond = BOND_SHARE * lwd / 2
    bonds = np.stack([node - [half_bond, 0.0], node + [half_bond, 0.0]], axis=1)
    return shapely.union_all([_lines(rising, w), _lines(falling, STRAND_FACE_SHARE * w), _lines(bonds, w)])


def _welded_mesh(p: FenceParams, cx: float, cy: float, box: Box) -> BaseGeometry:
    """Vertical line wires every ``cell / 2``, horizontal cross wires every ``cell``, welds at crossings."""
    x0, y0, x1, y1 = box
    w = p.wire_mm
    xs = cx + _index_range(x0, x1, cx, p.cell_mm / 2) * p.cell_mm / 2
    ys = cy + _index_range(y0, y1, cy, p.cell_mm) * p.cell_mm
    lo_y, hi_y, lo_x, hi_x = ys[0], ys[-1], xs[0], xs[-1]
    verticals = np.array([[[x, lo_y], [x, hi_y]] for x in xs])
    horizontals = np.array([[[lo_x, y], [hi_x, y]] for y in ys])
    gx, gy = np.meshgrid(xs, ys)
    welds = shapely.points(np.column_stack([gx.ravel(), gy.ravel()]))
    beads = shapely.multipoints(welds).buffer(WELD_SHARE * w, quad_segs=QUAD_SEGS)
    return shapely.union_all([_lines(verticals, w), _lines(horizontals, w), beads])


def groove_mm(p: FenceParams) -> float:
    """Width of the groove down every lattice slat."""
    return max(p.min_gap_mm, 2 * fillet_radius(CORNER_MM, p.min_gap_mm) + GROOVE_MARGIN_MM)


def slat_mm(p: FenceParams) -> float:
    """Width of the lattice slats: a groove with a wire of board on each side."""
    return groove_mm(p) + 2 * p.wire_mm


def _lattice_fence(p: FenceParams, cx: float, cy: float, box: Box) -> BaseGeometry:
    """Diagonal slats at pitch ``cell``; falling slats lie on top, so the rising slats' grooves stop at them."""
    x0, y0, x1, y1 = box
    pitch, slat, groove = p.cell_mm, slat_mm(p), groove_mm(p)
    step = pitch * math.sqrt(2)  # spacing of the slat lines along a horizontal
    reach = (x1 - x0) + (y1 - y0)
    span = max(x1 - x0, y1 - y0) + 2 * step
    ks = np.arange(-math.ceil(reach / step) - 2, math.ceil(reach / step) + 3, dtype=float)
    # Falling slats: x - y = cx - cy + k step; rising slats: x + y = cx + cy + k step (through the box centre).
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    d = np.array([1.0, 1.0]) / math.sqrt(2)  # falling direction
    e = np.array([1.0, -1.0]) / math.sqrt(2)  # rising direction
    off_f = (cx - cy) - (mx - my)
    off_r = (cx + cy) - (mx + my)
    centre = np.array([mx, my])
    fall_mid = centre + np.outer((off_f + ks * step) / 2, [1.0, -1.0])
    rise_mid = centre + np.outer((off_r + ks * step) / 2, [1.0, 1.0])
    falling = np.stack([fall_mid - span * d, fall_mid + span * d], axis=1)
    rising = np.stack([rise_mid - span * e, rise_mid + span * e], axis=1)
    slats = shapely.union_all([_lines(falling, slat, cap="flat"), _lines(rising, slat, cap="flat")])
    # Rising grooves run between consecutive crossings, stopping at the edges of the falling slats.
    # Along a rising slat the crossings are ``pitch`` apart; parametrise by the falling index.
    seg_len = pitch - slat
    pieces = []
    for mid in rise_mid:
        # Crossing with falling slat k: the point on the rising line with x - y = cx - cy + k step.
        s = ((cx - cy + ks * step) - (mid[0] - mid[1])) / (e[0] - e[1])
        starts = mid + np.outer(s + slat / 2, e)
        pieces.append(np.stack([starts, starts + seg_len * e], axis=1))
    grooves = shapely.union_all([_lines(falling, groove, cap="flat"), _lines(np.concatenate(pieces), groove, cap="flat")])
    return slats.difference(grooves)


def _network(p: FenceParams, cx: float, cy: float, box: Box, edges: tuple[float, float] | None) -> BaseGeometry:
    """The buffered wire network of ``p.mesh`` reaching over ``box``, anchored at ``(cx, cy)``."""
    if p.mesh == "chainlink":
        return _chainlink(p, cx, box, edges, fillet_radius(CORNER_MM, p.min_gap_mm))
    if p.mesh == "chicken_wire":
        return _chicken_wire(p, cx, cy, box)
    if p.mesh == "expanded_metal":
        return _expanded_metal(p, cx, cy, box)
    if p.mesh == "welded_mesh":
        return _welded_mesh(p, cx, cy, box)
    return _lattice_fence(p, cx, cy, box)


def wires(p: FenceParams) -> BaseGeometry:
    """The black wire network clipped to the area inside the frame, anchored on the sheet centre."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    return _network(p, p.width_mm / 2, p.height_mm / 2, (x0, y0, x1, y1), (y0, y1)).intersection(inner)


def _holes(p: FenceParams, network: BaseGeometry, area: shapely.Polygon) -> list:
    return strokes_to_holes(network, area, radius_mm=fillet_radius(CORNER_MM, p.min_gap_mm), min_feature_mm=p.min_feature_mm)


def _kept_share(p: FenceParams, cell: float) -> float:
    """Share of the white area in the middle of a sample patch that survives the min-gap opening."""
    q = FenceParams(mesh=p.mesh, cell_mm=cell, wire_mm=p.wire_mm, min_feature_mm=p.min_feature_mm, min_gap_mm=p.min_gap_mm)
    if q.mesh == "lattice_fence" and cell - slat_mm(q) < groove_mm(q):
        return 0.0  # the slats close the square openings; only their grooves would stay white
    half = PATCH_CELLS * cell
    patch = shapely.box(-half, -half, half, half)
    network = _network(q, 0.0, 0.0, (-half, -half, half, half), None).intersection(patch)
    middle = shapely.box(-half / 3, -half / 3, half / 3, half / 3)
    white = middle.difference(network).area
    if white == 0:
        return 0.0
    holes = _holes(q, network, patch)
    kept = shapely.union_all([shapely.Polygon(h) for h in holes]).intersection(middle).area
    return kept / white


def _validate(p: FenceParams) -> None:
    if p.cell_mm <= 0:
        raise ValueError(f"cell_mm must be > 0, got {p.cell_mm}")
    if p.wire_mm < p.min_feature_mm:
        raise ValueError(f"wire_mm {p.wire_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use wire_mm >= {p.min_feature_mm:g}")
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    if min(x1 - x0, y1 - y0) < 2 * p.cell_mm:
        raise ValueError(f"cell_mm {p.cell_mm:g} is too large for the {x1 - x0:g} x {y1 - y0:g} mm inner area; use cell_mm <= {min(x1 - x0, y1 - y0) / 2:g}")
    kept = _kept_share(p, p.cell_mm)
    if kept < MIN_KEPT_SHARE:
        larger = p.cell_mm * CELL_SEARCH_STEP
        while _kept_share(p, larger) < MIN_KEPT_SHARE:
            larger *= CELL_SEARCH_STEP
        raise ValueError(
            f"cell_mm {p.cell_mm:g} is too small for {p.wire_mm:g} mm wires in {p.mesh}: openings narrower than"
            f" min_gap {p.min_gap_mm:g} mm would drop {1 - kept:.0%} of the white area (at most"
            f" {1 - MIN_KEPT_SHARE:.0%}); use cell_mm >= {math.ceil(larger * 2) / 2:g}"
        )


def generate(params: FenceParams) -> Pattern:
    """Build the wire mesh ``params.mesh``; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = _holes(p, wires(p), inner)
    meta: dict[str, object] = {
        "mesh": p.mesh,
        "cell_mm": round(p.cell_mm, 4),
        "wire_mm": round(p.wire_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "fence", meta)
