"""Printed-circuit-board look: white copper-free trace channels routed in black copper.

Every white feature is a PCB "trace": a band of ``trace_mm`` routed on a square grid of
``pitch_mm`` in the 0/45/90 degree directions PCB routers use (45 degree corners instead of
right angles, see Altium, "Any Angle Routing", https://resources.altium.com/p/any-angle-routing-when-should-you-use-it
and VSE, "Nine PCB Routing Best Practices", https://vse.com/blog/nine-pcb-routing-best-practices),
ending in round pads. Black is the connected copper pour / board.

Styles:

* ``traces``: random traces wandering over the grid with mostly straight runs and 45 degree bends;
* ``bus``: bundles of 3-6 parallel traces that turn together by 45 degrees, with staggered
  end pads, as in parallel data-bus routing (Altium, "PCB Bus Routing and Layout: The Basics",
  https://resources.altium.com/p/pcb-bus-routing-and-layout-basics); the gaps are filled with
  short random traces;
* ``radial``: one central quad-flat chip whose pin traces fan out towards the frame, the gaps
  filled with more outward-routed traces;
* ``chip``: several QFP (leads on four sides) and SOIC-like (two sides) packages - a white body
  outline split at the corners, gull-wing pins, a pin-1 dot and, on large chips, an exposed
  thermal pad window (QFP anatomy: G. Hunter, "QFP Component Package",
  http://blog.mbedded.ninja/pcb-design/component-packages/qfp-component-package) - each pin
  escaping with a fan-out trace, the rest filled with random traces.

Why the contest rules hold (``p`` = pitch, ``t`` = trace, ``d`` = pad diameter):

* grid occupancy: a trace may step only onto an unused, unblocked node; a diagonal step also needs
  both corner nodes of its grid square unused and blocks them, so crossing or adjacent diagonals
  (only ``p / sqrt(2)`` apart) never happen. Every other pair of trace centre lines is then >= ``p``
  apart, leaving ``p - t >= min_feature`` of black;
* pads: ``d <= 2 (p - min_feature) - t`` keeps a pad clear of a trace on a neighbouring node, two
  pads never sit on orthogonally adjacent nodes, and ``d <= p sqrt(2) - min_feature`` keeps
  diagonally adjacent pads apart;
* bus lanes are mitred offsets of one monotone centre line, ``p`` apart, staggered by ``p`` at the
  ends; bundles stay >= ``min_feature`` from each other and grid traces avoid them by distance tests;
* chips occupy a reserved block of nodes whose members are spaced by the same pitch arguments;
* every hole is a union of round-capped bands and disks wider than ``min_gap`` and every trace
  turns by at most 90 degrees per node, so no thin black notch forms; holes are disjoint and
  simply connected, so the black stays one region with the frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import shapely
from shapely import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import QUAD_SEGS, coords, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Style = Literal["traces", "bus", "radial", "chip"]
Node = tuple[int, int]
Vec = tuple[float, float]

DIRS: tuple[Node, ...] = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
"""Grid steps by direction index ``k`` (angle ``k * 45`` degrees, y down)."""

UNIT: tuple[Vec, ...] = tuple((dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)) for dx, dy in DIRS)

TURNS = (0, 1, -1, 2, -2)
"""Heading changes (in 45 degree steps) a trace may make at a node."""

EPS = 1e-6


@dataclass(frozen=True)
class Routing:
    """How a family of traces wanders: turn weights (straight, 45, 90 degrees) and pull towards a goal."""

    straight: float
    right_angle: float
    beta: float
    min_steps: int
    max_steps: int
    via_chance: float


RANDOM = Routing(straight=5.0, right_angle=0.15, beta=0.0, min_steps=3, max_steps=24, via_chance=0.25)
SHORT = Routing(straight=4.0, right_angle=0.2, beta=0.0, min_steps=2, max_steps=8, via_chance=0.3)
FANOUT = Routing(straight=3.0, right_angle=0.1, beta=3.0, min_steps=2, max_steps=1000, via_chance=0.15)
PINS = Routing(straight=4.0, right_angle=0.3, beta=1.2, min_steps=0, max_steps=30, via_chance=0.0)

BUS_LANES = (3, 6)
"""Inclusive range of traces per bus bundle."""

BUS_SEGMENTS = (2, 5)
"""Inclusive range of straight runs per bus bundle (each turn is 45 degrees)."""

BUS_RUN = (3, 12)
"""Inclusive range of a bus run length in grid steps."""

BUS_ATTEMPTS_PER_MM2 = 1 / 60
"""Random bundle placements tried per mm^2 of inner area."""

CHIP_SIDE = (3, 9)
"""Inclusive range of chip body sides in grid steps."""

CHIP_ATTEMPTS = 300
WINDOW_INSET = 0.3
"""Inset of the exposed thermal pad window per body side (at least two grid steps)."""

CHIP_GAP = 2
"""Free grid nodes kept between chip footprints so traces can pass."""

RIM = 2
"""Grid steps from the body outline to the outer end of a pin."""


@dataclass(frozen=True)
class CircuitParams:
    # board look: traces | bus | radial | chip
    style: Style = "traces"
    # routing grid pitch (distance between neighbouring parallel traces)
    pitch_mm: float = 4.0
    # width of a white trace channel
    trace_mm: float = 1.8
    # random seed for routing and chip placement
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def pad_diameter(p: CircuitParams) -> float:
    """Largest round pad that keeps every grid neighbour clear (see module docstring), at most two traces wide."""
    return min(2 * (p.pitch_mm - p.min_feature_mm) - p.trace_mm, p.pitch_mm * math.sqrt(2) - p.min_feature_mm, 2 * p.trace_mm)


def _validate(p: CircuitParams) -> None:
    if p.trace_mm < p.min_gap_mm:
        raise ValueError(f"trace_mm {p.trace_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm; use trace_mm >= {p.min_gap_mm:g}")
    if p.pitch_mm - p.trace_mm < p.min_feature_mm:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves less than min_feature {p.min_feature_mm:g} mm of black between"
            f" {p.trace_mm:g} mm traces; use pitch_mm >= {p.trace_mm + p.min_feature_mm:g}"
        )


@dataclass
class _Trace:
    nodes: list[Node]
    corners: list[tuple[Node, ...]] = field(default_factory=list)
    start_pad: bool = True
    pin: ShapelyPolygon | None = None
    end_pad: bool = True


class _Board:
    """Routing grid with node occupancy: ``used`` by a trace, ``blocked`` as a diagonal's corner, no-pad counts."""

    def __init__(self, bounds: tuple[float, float, float, float], pitch: float, margin: float) -> None:
        x0, y0, x1, y1 = bounds
        self.pitch = pitch
        self.nx = math.floor((x1 - x0 - 2 * margin) / pitch + EPS) + 1
        self.ny = math.floor((y1 - y0 - 2 * margin) / pitch + EPS) + 1
        self.ox = (x0 + x1) / 2 - (self.nx - 1) / 2 * pitch
        self.oy = (y0 + y1) / 2 - (self.ny - 1) / 2 * pitch
        shape = (self.nx, self.ny)
        self.used = np.zeros(shape, dtype=bool)
        self.blocked = np.zeros(shape, dtype=np.int32)
        self.nopad = np.zeros(shape, dtype=np.int32)
        self.node_ok = np.ones(shape, dtype=bool)
        self.edge_ok = np.ones((4, *shape), dtype=bool)

    def xy(self, node: tuple[float, float]) -> Vec:
        return self.ox + node[0] * self.pitch, self.oy + node[1] * self.pitch

    def inside(self, i: int, j: int) -> bool:
        return 0 <= i < self.nx and 0 <= j < self.ny

    def free(self, node: Node) -> bool:
        return not self.used[node] and not self.blocked[node] and bool(self.node_ok[node])

    def avoid(self, obstacle: shapely.Geometry, node_clearance: float, edge_clearance: float) -> None:
        """Forbid nodes and grid edges closer to ``obstacle`` than the given centre-line clearances."""
        shapely.prepare(obstacle)
        ii, jj = np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="ij")
        xs, ys = self.ox + ii * self.pitch, self.oy + jj * self.pitch
        self.node_ok &= ~shapely.dwithin(obstacle, shapely.points(xs, ys), node_clearance - EPS)
        for d in range(4):
            dx, dy = DIRS[d]
            ends = np.stack([np.stack([xs, ys], -1), np.stack([xs + dx * self.pitch, ys + dy * self.pitch], -1)], -2)
            self.edge_ok[d] &= ~shapely.dwithin(obstacle, shapely.linestrings(ends), edge_clearance - EPS)

    def can_step(self, node: Node, d: int) -> bool:
        i, j = node
        dx, dy = DIRS[d]
        target = (i + dx, j + dy)
        if not self.inside(*target) or not self.free(target):
            return False
        if not (self.edge_ok[d, i, j] if d < 4 else self.edge_ok[d - 4, target[0], target[1]]):
            return False
        return not (dx and dy and (self.used[i + dx, j] or self.used[i, j + dy]))

    def step(self, trace: _Trace, d: int) -> None:
        i, j = trace.nodes[-1]
        dx, dy = DIRS[d]
        target = (i + dx, j + dy)
        corners = ((i + dx, j), (i, j + dy)) if dx and dy else ()
        for c in corners:
            self.blocked[c] += 1
        self.used[target] = True
        trace.nodes.append(target)
        trace.corners.append(corners)

    def pop(self, trace: _Trace) -> None:
        self.used[trace.nodes.pop()] = False
        for c in trace.corners.pop():
            self.blocked[c] -= 1

    def pad_ok(self, node: Node, own: Node | None) -> bool:
        if self.nopad[node]:
            return False
        return own is None or abs(node[0] - own[0]) + abs(node[1] - own[1]) != 1

    def mark_pad(self, node: Node) -> None:
        i, j = node
        for dx, dy in DIRS[::2]:
            if self.inside(i + dx, j + dy):
                self.nopad[i + dx, j + dy] += 1


Goal = Callable[[Vec], Vec]


def _outward(centre: Vec) -> Goal:
    def goal(xy: Vec) -> Vec:
        dx, dy = xy[0] - centre[0], xy[1] - centre[1]
        r = math.hypot(dx, dy)
        return (dx / r, dy / r) if r > EPS else (0.0, 0.0)

    return goal


def _advance(board: _Board, trace: _Trace, heading: int, routing: Routing, goal: Goal | None, rng: np.random.Generator) -> int | None:
    """Take one weighted-random step of at most 90 degrees; the new heading, or ``None`` when stuck."""
    node = trace.nodes[-1]
    g = goal(board.xy(node)) if goal else (0.0, 0.0)
    options: list[int] = []
    weights: list[float] = []
    for turn in TURNS:
        d = (heading + turn) % 8
        if board.can_step(node, d):
            options.append(d)
            base = routing.straight if turn == 0 else 1.0 if abs(turn) == 1 else routing.right_angle
            weights.append(base * math.exp(routing.beta * (UNIT[d][0] * g[0] + UNIT[d][1] * g[1])))
    if not options:
        return None
    total = sum(weights)
    heading = options[int(rng.choice(len(options), p=[w / total for w in weights]))]
    board.step(trace, heading)
    return heading


def _grow(board: _Board, trace: _Trace, heading: int, routing: Routing, goal: Goal | None, rng: np.random.Generator) -> None:
    """Extend ``trace`` by up to ``routing.max_steps`` steps."""
    for _ in range(routing.max_steps):
        if (step := _advance(board, trace, heading, routing, goal, rng)) is None:
            return
        heading = step


def _finish(board: _Board, trace: _Trace, routing: Routing, rng: np.random.Generator) -> bool:
    """Back off until the end pad fits, then keep (and mark pads) or undo a too-short free trace."""
    start = trace.nodes[0]
    own = start if trace.start_pad else None
    while len(trace.nodes) > 1 and not board.pad_ok(trace.nodes[-1], own):
        board.pop(trace)
    steps = len(trace.nodes) - 1
    if trace.pin is None and steps < routing.min_steps and not (steps == 0 and rng.random() < routing.via_chance):
        while len(trace.nodes) > 1:
            board.pop(trace)
        board.used[start] = False
        return False
    trace.end_pad = steps > 0 or trace.pin is None
    if trace.start_pad:
        board.mark_pad(start)
    if trace.end_pad and steps:
        board.mark_pad(trace.nodes[-1])
    return True


def _fill(board: _Board, routing: Routing, goal: Goal | None, order: list[Node], rng: np.random.Generator) -> list[_Trace]:
    """Start a free trace (with a start pad) at every still free node of ``order``."""
    traces: list[_Trace] = []
    for node in order:
        if not board.free(node) or not board.pad_ok(node, None):
            continue
        board.used[node] = True
        trace = _Trace([node])
        _grow(board, trace, int(rng.integers(8)), routing, goal, rng)
        if _finish(board, trace, routing, rng):
            traces.append(trace)
    return traces


def _all_nodes(board: _Board, rng: np.random.Generator) -> list[Node]:
    nodes = [(i, j) for i in range(board.nx) for j in range(board.ny)]
    return [nodes[k] for k in rng.permutation(len(nodes))]


@dataclass(frozen=True)
class _Chip:
    i0: int
    j0: int
    i1: int
    j1: int
    quad: bool

    def footprint(self, margin: int) -> tuple[slice, slice]:
        return slice(max(0, self.i0 - margin), self.i1 + margin + 1), slice(max(0, self.j0 - margin), self.j1 + margin + 1)

    @property
    def centre(self) -> tuple[float, float]:
        return (self.i0 + self.i1) / 2, (self.j0 + self.j1) / 2

    def pins(self) -> list[tuple[Node, Node, int]]:
        """``(inner node, outer node, outward direction)`` per pin, the pins farthest from their side's middle first."""
        ci, cj = self.centre
        pins: list[tuple[float, Node, Node, int]] = []
        long_x = self.i1 - self.i0 >= self.j1 - self.j0
        if self.quad or long_x:
            for i in range(self.i0 + 1, self.i1):
                pins.append((abs(i - ci), (i, self.j0 - 1), (i, self.j0 - RIM), 6))
                pins.append((abs(i - ci), (i, self.j1 + 1), (i, self.j1 + RIM), 2))
        if self.quad or not long_x:
            for j in range(self.j0 + 1, self.j1):
                pins.append((abs(j - cj), (self.i0 - 1, j), (self.i0 - RIM, j), 4))
                pins.append((abs(j - cj), (self.i1 + 1, j), (self.i1 + RIM, j), 0))
        pins.sort(key=lambda pin: -pin[0])
        return [pin[1:] for pin in pins]


def _chip_body(board: _Board, chip: _Chip, p: CircuitParams, pad: float) -> list[ShapelyPolygon]:
    """Body outline bars (split at the corners so the body stays bridged), pin-1 dot and thermal pad window."""
    i0, j0, i1, j1 = chip.i0, chip.j0, chip.i1, chip.j1
    bars = [((i0 + 1, j0), (i1 - 1, j0)), ((i0 + 1, j1), (i1 - 1, j1)), ((i0, j0 + 1), (i0, j1 - 1)), ((i1, j0 + 1), (i1, j1 - 1))]
    holes = [LineString([board.xy(a), board.xy(b)]).buffer(p.trace_mm / 2, quad_segs=QUAD_SEGS) for a, b in bars]
    holes.append(Point(board.xy((i0 + 1, j0 + 1))).buffer(pad / 2, quad_segs=QUAD_SEGS))
    inset = max(2, round(WINDOW_INSET * min(i1 - i0, j1 - j0)))
    if min(i1 - i0, j1 - j0) > 2 * inset:
        holes.append(shapely.box(*board.xy((i0 + inset, j0 + inset)), *board.xy((i1 - inset, j1 - inset))))
    return holes


def _place_chip(board: _Board, chip: _Chip) -> bool:
    """Reserve the chip's nodes if its footprint (plus a passage gap) is on the grid and free."""
    gap = chip.footprint(RIM + CHIP_GAP)
    if chip.i0 - RIM < 0 or chip.j0 - RIM < 0 or chip.i1 + RIM >= board.nx or chip.j1 + RIM >= board.ny:
        return False
    if board.used[gap].any() or not board.node_ok[chip.footprint(RIM)].all():
        return False
    board.used[chip.footprint(RIM)] = True
    return True


def _route_pins(
    board: _Board, chip: _Chip, p: CircuitParams, pin_width: float, routing: Routing, rng: np.random.Generator
) -> list[_Trace]:
    """Escape every pin straight out, then grow all pin traces one step per round so they fan out side by side."""
    goal = _outward(board.xy(chip.centre))
    traces: list[_Trace] = []
    headings: dict[int, int] = {}
    for k, (inner, outer, d) in enumerate(chip.pins()):
        rect = LineString([board.xy(inner), board.xy(outer)]).buffer(pin_width / 2, cap_style="flat")
        traces.append(_Trace([outer], start_pad=False, pin=rect))
        if board.can_step(outer, d):
            board.step(traces[-1], d)
            headings[k] = d
    for _ in range(routing.max_steps - 1):
        if not headings:
            break
        for k in list(headings):
            if (step := _advance(board, traces[k], headings[k], routing, goal, rng)) is None:
                del headings[k]
            else:
                headings[k] = step
    for trace in traces:
        _finish(board, trace, routing, rng)
    return traces


def _bus_lanes(board: _Board, p: CircuitParams, rng: np.random.Generator) -> list[list[Vec]]:
    """Centre lines of one random bundle: mitred offsets of a monotone 45-degree-turning path, ends staggered."""
    lanes = int(rng.integers(BUS_LANES[0], BUS_LANES[1] + 1))
    h0 = int(rng.integers(8))
    heading = h0 + int(rng.integers(-1, 2))
    x, y = board.xy((int(rng.integers(board.nx)), int(rng.integers(board.ny))))
    spine = [(x, y)]
    headings: list[int] = []
    for _ in range(int(rng.integers(BUS_SEGMENTS[0], BUS_SEGMENTS[1] + 1))):
        run = int(rng.integers(BUS_RUN[0], BUS_RUN[1] + 1)) * p.pitch_mm
        dx, dy = DIRS[heading % 8]
        x, y = x + dx * run, y + dy * run
        spine.append((x, y))
        headings.append(heading)
        heading = heading + 1 if heading <= h0 - 1 else heading - 1 if heading >= h0 + 1 else heading + int(rng.choice((-1, 1)))
    units = [UNIT[h % 8] for h in headings]
    normals = [(-uy, ux) for ux, uy in units]
    out: list[list[Vec]] = []
    for m in range(lanes):
        offset = (m - (lanes - 1) / 2) * p.pitch_mm
        stagger = (m % 2) * p.pitch_mm
        pts: list[Vec] = []
        for k, (vx, vy) in enumerate(spine):
            if k == 0 or k == len(spine) - 1:
                nx, ny = normals[min(k, len(normals) - 1)]
                ux, uy = units[min(k, len(units) - 1)]
                sign = -1 if k == 0 else 1
                pts.append((vx + nx * offset + sign * ux * stagger, vy + ny * offset + sign * uy * stagger))
            else:
                (ax, ay), (bx, by) = normals[k - 1], normals[k]
                scale = offset / (1 + ax * bx + ay * by)
                pts.append((vx + (ax + bx) * scale, vy + (ay + by) * scale))
        out.append(pts)
    return out


def _bus(board: _Board, p: CircuitParams, pad: float, rng: np.random.Generator) -> list[ShapelyPolygon]:
    """Non-overlapping bundles; each lane with its two end pads is one hole."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    area = inner.area
    placed: list[ShapelyPolygon] = []
    zones: list[shapely.Geometry] = []
    for _ in range(max(1, round(area * BUS_ATTEMPTS_PER_MM2))):
        lanes = [
            shapely.union_all(
                [
                    LineString(pts).buffer(p.trace_mm / 2, quad_segs=QUAD_SEGS),
                    Point(pts[0]).buffer(pad / 2, quad_segs=QUAD_SEGS),
                    Point(pts[-1]).buffer(pad / 2, quad_segs=QUAD_SEGS),
                ]
            )
            for pts in _bus_lanes(board, p, rng)
        ]
        bundle = shapely.union_all(lanes)
        if not inner.contains(bundle) or (zones and shapely.dwithin(np.array(zones), bundle, p.min_feature_mm).any()):
            continue
        zones.append(bundle)
        placed.extend(lanes)
    return placed


def _trace_hole(board: _Board, trace: _Trace, p: CircuitParams, pad: float) -> ShapelyPolygon:
    pts = [board.xy(n) for n in trace.nodes]
    parts: list[shapely.Geometry] = []
    if len(pts) > 1:
        parts.append(LineString(pts).buffer(p.trace_mm / 2, quad_segs=QUAD_SEGS))
    if trace.start_pad:
        parts.append(Point(pts[0]).buffer(pad / 2, quad_segs=QUAD_SEGS))
    if trace.end_pad:
        parts.append(Point(pts[-1]).buffer(pad / 2, quad_segs=QUAD_SEGS))
    if trace.pin is not None:
        parts.append(trace.pin)
    return shapely.union_all(parts)


def _random_chips(board: _Board, rng: np.random.Generator) -> list[_Chip]:
    chips: list[_Chip] = []
    for _ in range(CHIP_ATTEMPTS):
        w, h = (int(v) for v in rng.integers(CHIP_SIDE[0], CHIP_SIDE[1] + 1, size=2))
        i0 = int(rng.integers(RIM, max(RIM + 1, board.nx - RIM - w)))
        j0 = int(rng.integers(RIM, max(RIM + 1, board.ny - RIM - h)))
        chip = _Chip(i0, j0, i0 + w, j0 + h, quad=bool(rng.random() < 0.6))
        if _place_chip(board, chip):
            chips.append(chip)
    return chips


def _central_chip(board: _Board, p: CircuitParams) -> _Chip:
    """Reserve a quad chip a third of the grid wide in the middle of the board."""
    side_i, side_j = (board.nx - 1) // 3, (board.ny - 1) // 3
    i0, j0 = (board.nx - 1 - side_i) // 2, (board.ny - 1 - side_j) // 2
    chip = _Chip(i0, j0, i0 + side_i, j0 + side_j, quad=True)
    if min(side_i, side_j) < CHIP_SIDE[0] or not _place_chip(board, chip):
        raise ValueError(f"sheet {p.width_mm:g} x {p.height_mm:g} mm is too small for a central chip at pitch {p.pitch_mm:g} mm")
    return chip


def generate(params: CircuitParams) -> Pattern:
    """Build the circuit-board pattern; raises ``ValueError`` if the rules cannot be met."""
    p = params
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    pad = pad_diameter(p)
    board = _Board(bounds, p.pitch_mm, pad / 2)
    if min(board.nx, board.ny) < 2:
        raise ValueError(f"inner area {bounds[2] - bounds[0]:g} x {bounds[3] - bounds[1]:g} mm fits no {p.pitch_mm:g} mm routing grid")
    rng = np.random.default_rng(p.seed)
    pin_width = min(pad, p.pitch_mm - p.min_feature_mm)
    holes: list[ShapelyPolygon] = []
    traces: list[_Trace] = []
    chips: list[_Chip] = []

    match p.style:
        case "traces":
            traces = _fill(board, RANDOM, None, _all_nodes(board, rng), rng)
        case "bus":
            holes = _bus(board, p, pad, rng)
            if holes:
                board.avoid(shapely.union_all(holes), pad / 2 + p.min_feature_mm, p.trace_mm / 2 + p.min_feature_mm)
            traces = _fill(board, SHORT, None, _all_nodes(board, rng), rng)
        case "radial":
            chips = [_central_chip(board, p)]
            mid = ((board.nx - 1) / 2, (board.ny - 1) / 2)
            goal = _outward(board.xy(mid))
            traces = _route_pins(board, chips[0], p, pin_width, FANOUT, rng)
            order = _all_nodes(board, rng)
            order.sort(key=lambda n: math.hypot(n[0] - mid[0], n[1] - mid[1]))
            traces += _fill(board, FANOUT, goal, order, rng)
        case "chip":
            chips = _random_chips(board, rng)
            if not chips:
                raise ValueError(f"sheet {p.width_mm:g} x {p.height_mm:g} mm is too small for a chip at pitch {p.pitch_mm:g} mm")
            for chip in chips:
                traces += _route_pins(board, chip, p, pin_width, PINS, rng)
            traces += _fill(board, RANDOM, None, _all_nodes(board, rng), rng)
        case _:
            raise ValueError(f"unknown style {p.style!r}; use traces, bus, radial or chip")

    for chip in chips:
        holes.extend(_chip_body(board, chip, p, pad))
    holes.extend(_trace_hole(board, t, p, pad) for t in traces)
    polygons: list[Polygon] = [coords(h) for h in holes]

    meta: dict[str, object] = {
        "style": p.style,
        "pitch_mm": round(p.pitch_mm, 4),
        "trace_mm": round(p.trace_mm, 4),
        "seed": p.seed,
        "pad_mm": round(pad, 4),
        "chips": len(chips),
        "traces": len(traces),
        "holes": len(polygons),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, polygons, "circuit", meta)
