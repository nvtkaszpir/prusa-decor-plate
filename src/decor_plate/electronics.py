"""Electronics drawings: schematics, circuit boards, breadboards and logic diagrams as stencils.

Four generic electronics drawing conventions, each repeated over the whole sheet:

* ``schematic``: a circuit diagram on an orthogonal wire grid (node spacing ``2 * pitch_mm``)
  with generic IEC 60617 / IEEE 315 component symbols inserted in the wires: resistors (ANSI
  zig-zag and IEC box), capacitors (plain and polarised), inductors (semicircular bumps), diodes
  (triangle and bar), open switches, fuses, integrated circuits as boxes with pins and a pin-1
  notch, stub terminals (signal and chassis ground, supply bar and arrow, open terminal) and
  junction dots where three or more wires meet; no text or labels
  (https://en.wikipedia.org/wiki/Electronic_symbol, https://en.wikipedia.org/wiki/Circuit_diagram).
* ``pcb``: black copper on a white board: traces routed in the 0/45/90 degree directions with
  45 degree bends, vias (annular rings around a drill) and, with ``symbols``, surface-mount and
  through-hole footprints (two-pad chip parts, SOT-23, SOIC and QFP packages with silkscreen body
  outlines and pin-1 marks, pin headers with square pin-1 pads)
  (https://en.wikipedia.org/wiki/Printed_circuit_board, https://en.wikipedia.org/wiki/Via_(electronics),
  https://en.wikipedia.org/wiki/Surface-mount_technology).
* ``breadboard``: solderless breadboards stacked over the sheet: square contact holes on a
  ``0.35 * pitch_mm`` grid in five-hole terminal strips either side of a centre ravine, power rails
  in groups of five with rail stripes, white jumper wires (straight, bent and arched, with a hole-free
  halo so they read as wires lying on the board) and, with ``symbols``, components plugged in:
  banded axial resistors and diodes, LEDs with a flat, electrolytic capacitors, TO-92 transistors and DIP
  chips with a pin-1 notch straddling the ravine (https://en.wikipedia.org/wiki/Breadboard).
* ``logic``: columns of distinctive-shape (ANSI/IEEE Std 91) logic gates, AND, OR, XOR, NAND, NOR
  and NOT with inversion bubbles, wired column to column through channels of vertical tracks with
  junction dots at branches; the first column is fed from the left frame, the last one drives the
  right frame (https://en.wikipedia.org/wiki/Logic_gate).

``symbols=False`` keeps only the bare wiring: plain wires (schematic), traces and vias (pcb),
holes and jumper wires (breadboard), and gates collapsed to wire junctions (logic).

Why the contest rules hold:

* stroke styles (schematic, pcb, logic): every black feature is a polyline buffered by
  ``line_mm / 2`` >= min feature, a filled dot, or a pad at least ``min_feature_mm`` wide. The holes
  are the white regions between them opened with a disk of radius >= min gap / 2
  (``geometry.strokes_to_holes``); white slivers that are too thin simply stay black. Different
  white regions are separated by whole strokes, so every black bridge is wide enough. Every stroke
  is joined to the frame by construction: the schematic wires form a spanning tree rooted in the
  frame (open symbols such as capacitors and switches sit only on extra, non-tree wires), PCB
  traces are grown one at a time and accepted only when they end on earlier copper or the frame,
  and every logic gate hangs on wires from the previous column, the first column on the frame.
* ``breadboard``: holes, rail stripes, the ravine, jumpers and components are white shapes kept
  >= the halo apart, each opened with a disk of radius >= min gap / 2; a final greedy filter drops
  the smaller hole of any pair closer than ``min_feature_mm``. White shapes are simply connected
  and disjoint, so the black stays one region with the frame.

The drawings are generated procedurally from the generic conventions cited above; no code or
specific published design was copied.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
import shapely
import shapely.ops
from shapely import LineString, Point
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import (
    QUAD_SEGS,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    open_holes,
    separated,
    strokes_to_holes,
)
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern, Polygon
from decor_plate.validate import COVERAGE_RANGE

COVERAGE_MARGIN = 0.005
"""Margin kept inside the validator's coverage range (rasterization shifts the share slightly)."""

Style = Literal["schematic", "pcb", "breadboard", "logic"]
Pt = tuple[float, float]
Line = list[Pt]

EPS = 1e-6

PITCH_FACTOR: dict[str, float] = {"schematic": 0.4, "pcb": 0.4, "breadboard": 0.35, "logic": 0.4}
"""Smallest designed spacing of each style in pitches: ``pitch * factor >= line_mm + min_gap_mm``."""

# --- schematic --------------------------------------------------------------------------------

SCH_MARGIN = 0.6
"""Pitches from the outermost wire nodes to the inner edge (wires run on into the frame)."""

SCH_EXTRA = 0.4
"""Chance that a lattice wire outside the spanning tree is drawn anyway (closing a loop)."""

SCH_FRAME_EXTRA = 0.6
"""Chance that an extra boundary wire runs into the frame."""

SCH_COMPONENT = 0.6
"""Chance that a drawn lattice wire carries a component symbol."""

SCH_TERMINAL = 0.35
"""Chance that a missing lattice wire grows a terminal stub (ground, supply, open terminal)."""

SCH_IC = 0.07
"""Chance per free 2 x 2 cell block of placing an integrated circuit."""

COMPONENTS: dict[str, float] = {
    "resistor": 3.0,
    "resistor_box": 2.0,
    "capacitor": 2.0,
    "polar_cap": 1.0,
    "inductor": 2.0,
    "diode": 2.0,
    "switch": 1.0,
    "fuse": 1.0,
}
"""Schematic component symbols and their relative frequency."""

OPEN_COMPONENTS = frozenset({"capacitor", "polar_cap", "switch"})
"""Symbols whose two wires are not joined in black; they only go on loop-closing wires."""

TERMINALS = ("ground", "chassis", "rail", "terminal", "arrow")

# --- logic ------------------------------------------------------------------------------------

LOGIC_ROW = 2.0
"""Row spacing in pitches."""

LOGIC_MARGIN = 1.0
"""Pitches from the outer gate rows to the inner edge."""

GATE_LEN = 1.5
"""Gate body length (back to tip) in pitches; the bubble adds ``2 * BUBBLE_R``."""

GATE_HALF = 0.65
"""Gate body half height in pitches."""

PIN_OFFSET = 0.4
"""Input pin offset from the gate axis in pitches."""

BUBBLE_R = 0.2
"""Inversion bubble radius in pitches."""

OR_BACK = 0.25
"""Depth of the concave back of OR-type gates in pitches."""

XOR_SHIFT = 0.35
"""Distance of the extra XOR back curve behind the gate in pitches."""

NOT_HALF = 0.5
"""NOT triangle half height in pitches."""

LEAD_IN = 0.8
"""Free run (pitches) between the last channel track and the gate back."""

LEAD_OUT = 0.5
"""Free run (pitches) between a gate output (or the frame) and the first channel track."""

TRACK = 0.5
"""Channel track spacing in pitches (at least 1.5 lines plus a gap, room for a junction dot)."""

GATE_CHANCE = 0.8
"""Chance that a row of a gate column holds a gate."""

GATES: dict[str, float] = {"AND": 3.0, "OR": 3.0, "NAND": 2.0, "NOR": 2.0, "XOR": 1.5, "NOT": 1.5}

SOURCE_REACH = 2
"""Rows up or down a gate input looks for a driving output in the previous column."""

# --- pcb --------------------------------------------------------------------------------------

PCB_CLEAR_EXTRA = 0.3
"""Copper-to-copper clearance beyond ``min_gap_mm`` kept by new traces."""

PCB_SLOPE = 1.5
"""Max ratio of (hit - clearance entry) to clearance along a trace: rejects grazing approaches."""

PCB_FAR = 1000.0
"""Length of the last run of a candidate trace path; it is cut where it hits copper or the frame."""

PCB_PATHS = 8
"""Candidate paths tried per trace."""

PCB_FOOTPRINT_AREA = 24.0
"""Inner area per footprint, in square pitches."""

PCB_VIA_TRIES = 1.6
"""Via placement attempts per square pitch of inner area."""

FOOTPRINTS: dict[str, float] = {"chip": 4.0, "sot23": 2.0, "soic": 2.0, "qfp": 1.0, "header": 1.5}

DIRS: tuple[Pt, ...] = tuple((math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8))
"""Unit vectors of the eight routing directions, ``k * 45`` degrees (y down)."""

# --- breadboard -------------------------------------------------------------------------------

BB_PITCH = 0.35
"""Breadboard hole pitch in ``pitch_mm``."""

BB_PERIOD = 23
"""Hole rows per breadboard module (including one blank row between modules)."""

BB_STRIPES = (0, 3, 18, 21)
BB_RAILS = (1, 2, 19, 20)
BB_TOP = (5, 6, 7, 8, 9)
BB_BOTTOM = (12, 13, 14, 15, 16)
BB_RAVINE = 10.5
"""Module row layout: rail stripes, rail hole rows, terminal strips A-E and F-J, ravine."""

BB_RAIL_GROUP = 6
"""Rail holes come in groups of ``BB_RAIL_GROUP - 1`` with one column skipped."""

BB_TRIES = 0.06
"""Feature placement attempts per grid hole."""

BB_COMPONENT_SHARE = 0.55
"""Share of placement attempts that try a component (with ``symbols``)."""

BB_COMPONENTS: dict[str, float] = {"resistor": 3.0, "diode": 1.5, "led": 2.0, "ecap": 1.5, "transistor": 1.5, "dip": 1.5}
BB_JUMPERS: dict[str, float] = {"row": 2.0, "rail": 2.0, "bridge": 1.0, "bent": 1.5, "arch": 3.0}


@dataclass(frozen=True)
class ElectronicsParams:
    style: Style = "schematic"  # schematic diagram / pcb copper / breadboard / logic gate diagram
    symbols: bool = True  # draw component symbols (False = bare wiring/traces only)
    pitch_mm: float = 10.0  # drawing unit: half the schematic node spacing, gate row half pitch, footprint scale; breadboard holes 0.35x
    line_mm: float = 1.6  # width of wires, traces and symbol strokes (breadboard: black web between holes)
    seed: int = 0  # random layout seed
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


# --- shared helpers ---------------------------------------------------------------------------


@dataclass
class _Ink:
    """Black strokes: polylines buffered to ``line_mm`` plus solid round dots."""

    lines: list[Line] = field(default_factory=list)
    dots: list[tuple[Pt, float]] = field(default_factory=list)

    def black(self, width: float) -> BaseGeometry:
        parts: list[BaseGeometry] = []
        if self.lines:
            parts.append(shapely.MultiLineString(self.lines).buffer(width / 2, quad_segs=QUAD_SEGS))
        parts.extend(Point(c).buffer(r, quad_segs=QUAD_SEGS) for c, r in self.dots)
        return shapely.union_all(parts)


@dataclass(frozen=True)
class _Place:
    """Maps local symbol coordinates (x along ``(ux, uy)``, y to its right) to the sheet."""

    x: float
    y: float
    ux: float
    uy: float

    def __call__(self, pts: Sequence[Pt]) -> Line:
        return [(self.x + a * self.ux - b * self.uy, self.y + a * self.uy + b * self.ux) for a, b in pts]

    def put(self, ink: _Ink, lines: Sequence[Sequence[Pt]], dots: Sequence[tuple[Pt, float]] = ()) -> None:
        ink.lines.extend(self(line) for line in lines)
        ink.dots.extend((self([c])[0], r) for c, r in dots)


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 12) -> Line:
    return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in np.linspace(a0, a1, n + 1)]


def _pick(rng: np.random.Generator, weights: dict[str, float], allowed: Sequence[str] | None = None) -> str:
    names = [k for k in weights if allowed is None or k in allowed]
    w = np.array([weights[k] for k in names])
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def _closed(pts: Sequence[Pt]) -> Line:
    return [*pts, pts[0]]


# --- schematic --------------------------------------------------------------------------------


def _component(kind: str, u: float, hl: float, dot_r: float) -> tuple[list[Line], list[tuple[Pt, float]]]:
    """Local symbol on a wire from ``(-hl, 0)`` to ``(hl, 0)``: polylines and solid dots."""

    def leads(x: float) -> list[Line]:
        return [[(-hl, 0.0), (-x, 0.0)], [(x, 0.0), (hl, 0.0)]]

    body = 0.6 * u
    if kind == "resistor":
        zig = [(-body + (k + 0.5) * 0.2 * u, (-1) ** (k + 1) * 0.3 * u) for k in range(6)]
        return [[(-hl, 0.0), (-body, 0.0), *zig, (body, 0.0), (hl, 0.0)]], []
    if kind == "resistor_box":
        return [*leads(body), _closed([(-body, -0.25 * u), (body, -0.25 * u), (body, 0.25 * u), (-body, 0.25 * u)])], []
    if kind == "capacitor":
        c = 0.2 * u
        return [*leads(c), [(-c, -0.4 * u), (-c, 0.4 * u)], [(c, -0.4 * u), (c, 0.4 * u)]], []
    if kind == "polar_cap":
        c = 0.2 * u
        curve = [(c + 0.15 * u * t * t, 0.4 * u * t) for t in np.linspace(-1, 1, 13)]
        return [*leads(c), [(-c, -0.4 * u), (-c, 0.4 * u)], curve], []
    if kind == "inductor":
        r = 0.2 * u
        coil: Line = [(-hl, 0.0)]
        for cx in (-0.4 * u, 0.0, 0.4 * u):
            coil.extend(_arc(cx, 0.0, r, math.pi, 2 * math.pi))
        coil.append((hl, 0.0))
        return [coil], []
    if kind == "diode":
        a, h = 0.3 * u, 0.35 * u
        return [*leads(a), _closed([(-a, -h), (a, 0.0), (-a, h)]), [(a, -h), (a, h)]], []
    if kind == "switch":
        c = 0.45 * u
        return [*leads(c), [(-c, 0.0), (0.4 * u, -0.4 * u)]], [((-c, 0.0), dot_r), ((c, 0.0), dot_r)]
    if kind == "fuse":
        return [[(-hl, 0.0), (hl, 0.0)], _closed([(-0.5 * u, -0.35 * u), (0.5 * u, -0.35 * u), (0.5 * u, 0.35 * u), (-0.5 * u, 0.35 * u)])], []
    raise AssertionError(kind)


def _terminal(kind: str, u: float) -> list[Line]:
    """Local stub symbol growing from a wire node at the origin along +x."""
    s, h = 0.6 * u, 0.35 * u
    stem: Line = [(0.0, 0.0), (s, 0.0)]
    bar: Line = [(s, -h), (s, h)]
    if kind == "ground":
        return [stem, _closed([(s, -h), (s + 0.45 * u, 0.0), (s, h)])]
    if kind == "chassis":
        return [stem, bar, *[[(s, y), (s + 0.3 * u, y + 0.12 * u)] for y in (-h, 0.0, h)]]
    if kind == "rail":
        return [stem, bar]
    if kind == "terminal":
        r = 0.25 * u
        return [stem, _closed(_arc(s + r, 0.0, r, math.pi, 3 * math.pi, 24)[:-1])]
    if kind == "arrow":
        tip = s + 0.4 * u
        return [[(0.0, 0.0), (tip, 0.0)], [(tip - 0.25 * u, -0.25 * u), (tip, 0.0), (tip - 0.25 * u, 0.25 * u)]]
    raise AssertionError(kind)


Node = tuple[int, int]
EdgeKey = tuple[str, int, int, int, int]
"""``("h"|"v", i, j, 0, 0)`` lattice wire from node ``(i, j)`` right/down; ``("s", i, j, dx, dy)`` frame wire."""


def _ends(key: EdgeKey) -> tuple[Node, Node | None]:
    kind, i, j, dx, dy = key
    if kind == "h":
        return (i, j), (i + 1, j)
    if kind == "v":
        return (i, j), (i, j + 1)
    return (i, j), None


def _schematic(p: ElectronicsParams, rng: np.random.Generator, bounds: tuple[float, float, float, float]) -> tuple[_Ink, dict[str, object]]:
    u = p.pitch_mm
    step = 2 * u
    x0, y0, x1, y1 = bounds
    m = SCH_MARGIN * u
    nx = math.floor((x1 - x0 - 2 * m) / step + EPS) + 1
    ny = math.floor((y1 - y0 - 2 * m) / step + EPS) + 1
    if nx < 2 or ny < 2:
        span = min(x1 - x0, y1 - y0)
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm is too small for a schematic grid at pitch {p.pitch_mm:g} mm"
            f" (needs {step + 2 * m:g} mm); use pitch_mm <= {math.floor(span / (2 + 2 * SCH_MARGIN) * 100) / 100:g}"
        )
    ox = (x0 + x1) / 2 - (nx - 1) * step / 2
    oy = (y0 + y1) / 2 - (ny - 1) * step / 2

    def xy(n: Node) -> Pt:
        return ox + n[0] * step, oy + n[1] * step

    ics: list[Node] = []
    if p.symbols:
        blocks = [(i, j) for i in range(nx - 2) for j in range(ny - 2)]
        for k in rng.permutation(len(blocks)).tolist():
            i, j = blocks[k]
            if rng.random() < SCH_IC and all(abs(i - a) >= 3 or abs(j - b) >= 3 for a, b in ics):
                ics.append((i, j))
        ics.sort()
    internal: set[EdgeKey] = set()
    forced: set[EdgeKey] = set()
    for i, j in ics:
        internal |= {("h", i, j + 1, 0, 0), ("h", i + 1, j + 1, 0, 0), ("v", i + 1, j, 0, 0), ("v", i + 1, j + 1, 0, 0)}
        forced |= {("v", i, j, 0, 0), ("v", i, j + 1, 0, 0), ("v", i + 2, j, 0, 0), ("v", i + 2, j + 1, 0, 0)}

    edges: list[EdgeKey] = []
    for j in range(ny):
        for i in range(nx):
            if i + 1 < nx:
                edges.append(("h", i, j, 0, 0))
            if j + 1 < ny:
                edges.append(("v", i, j, 0, 0))
            for dx, dy, edge in ((-1, 0, i == 0), (1, 0, i == nx - 1), (0, -1, j == 0), (0, 1, j == ny - 1)):
                if edge:
                    edges.append(("s", i, j, dx, dy))
    edges = [e for e in edges if e not in internal]

    # spanning tree rooted in the frame (Kruskal with random weights; IC side wires first)
    weights = rng.random(len(edges))
    parent: dict[Node | None, Node | None] = {}

    def root(n: Node | None) -> Node | None:
        while parent.setdefault(n, n) != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    tree: set[EdgeKey] = set()
    for k in sorted(range(len(edges)), key=lambda k: (-1.0 if edges[k] in forced else weights[k], k)):
        a, b = (root(n) for n in _ends(edges[k]))
        if a != b:
            parent[a] = b
            tree.add(edges[k])
    present = [e for e in edges if e in tree or e in forced or rng.random() < (SCH_FRAME_EXTRA if e[0] == "s" else SCH_EXTRA)]
    present_set = set(present)

    comp: dict[EdgeKey, str] = {}
    orient: dict[Node, set[str]] = {}
    terminals: list[tuple[Node, Pt, str]] = []
    if p.symbols:
        lattice = [e for e in present if e[0] != "s" and e not in forced]
        for k in rng.permutation(len(lattice)).tolist():
            key = lattice[k]
            if rng.random() >= SCH_COMPONENT:
                continue
            ends = _ends(key)
            cross = "v" if key[0] == "h" else "h"
            if any(cross in orient.get(n, ()) for n in ends if n is not None):
                continue
            allowed = [c for c in COMPONENTS if key not in tree or c not in OPEN_COMPONENTS]
            comp[key] = _pick(rng, COMPONENTS, allowed)
            for n in ends:
                if n is not None:
                    orient.setdefault(n, set()).add(key[0])
        absent = [e for e in edges if e[0] != "s" and e not in present_set]
        for k in rng.permutation(len(absent)).tolist():
            key = absent[k]
            if rng.random() >= SCH_TERMINAL:
                continue
            a, b = _ends(key)
            assert b is not None
            n, other = (a, b) if rng.random() < 0.5 else (b, a)
            cross = "v" if key[0] == "h" else "h"
            if cross in orient.get(n, ()):
                continue
            orient.setdefault(n, set()).add(key[0])
            terminals.append((n, (other[0] - n[0], other[1] - n[1]), TERMINALS[int(rng.integers(len(TERMINALS)))]))

    ink = _Ink()
    dot_r = p.line_mm
    degree: Counter[Node] = Counter()
    for key in present:
        a, b = _ends(key)
        pa = xy(a)
        degree[a] += 1
        if b is None:
            ex = {-1: x0 - 1.0, 0: pa[0], 1: x1 + 1.0}[key[3]]
            ey = {-1: y0 - 1.0, 0: pa[1], 1: y1 + 1.0}[key[4]]
            ink.lines.append([pa, (ex, ey)])
            continue
        degree[b] += 1
        pb = xy(b)
        if key not in comp:
            ink.lines.append([pa, pb])
            continue
        ux, uy = (1.0, 0.0) if key[0] == "h" else (0.0, 1.0)
        if rng.random() < 0.5:
            ux, uy = -ux, -uy
        lines, dots = _component(comp[key], u, u, dot_r)
        _Place((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, ux, uy).put(ink, lines, dots)
    for n, (dx, dy), kind in terminals:
        degree[n] += 1
        cx, cy = xy(n)
        _Place(cx, cy, float(dx), float(dy)).put(ink, _terminal(kind, u))
    for i, j in ics:
        bx, by = xy((i, j))
        left, right, top, bottom = bx + 0.7 * u, bx + 3.3 * u, by + 0.8 * u, by + 3.2 * u
        notch = _arc(bx + 2 * u, top, 0.3 * u, math.pi, 0.0)
        ink.lines.append([(left, top), *notch, (right, top), (right, bottom), (left, bottom), (left, top)])
        for f in (1.2, 1.6, 2.0, 2.4, 2.8):
            y = by + f * u
            ink.lines.append([(bx, y), (left, y)])
            ink.lines.append([(right, y), (bx + 4 * u, y)])
        degree[(i, j + 1)] += 1
        degree[(i + 2, j + 1)] += 1
    for n, d in sorted(degree.items()):
        if d >= 3:
            ink.dots.append((xy(n), dot_r))
    meta = {"nodes": nx * ny - len(ics), "wires": len(present), "components": len(comp), "terminals": len(terminals), "ics": len(ics)}
    return ink, meta


# --- logic ------------------------------------------------------------------------------------


def _or_back(u: float, dy: float) -> float:
    """x of the concave back of an OR-type gate at height ``dy`` from its axis."""
    h = GATE_HALF * u
    return OR_BACK * u * (1 - (dy / h) ** 2)


def _gate(kind: str, u: float) -> tuple[list[Line], float]:
    """Local gate outline (back at x = 0, axis y = 0) and the x where its output wire starts."""
    h, length = GATE_HALF * u, GATE_LEN * u
    lines: list[Line] = []
    if kind == "NOT":
        nh = NOT_HALF * u
        lines.append(_closed([(0.0, -nh), (length, 0.0), (0.0, nh)]))
    elif kind in ("AND", "NAND"):
        lines.append([(0.0, -h), (length - h, -h), *_arc(length - h, 0.0, h, -math.pi / 2, math.pi / 2, 16), (0.0, h), (0.0, -h)])
    else:
        ts = np.linspace(0.0, 1.0, 17)
        # quadratic Bezier from the back corner (0, -h) via (0.6 length, -h) to the tip (length, 0)
        top = [(2 * (1 - t) * t * 0.6 * length + t * t * length, -h * (1 - t * t)) for t in ts]
        bottom = [(x, -y) for x, y in reversed(top)]
        back = [(_or_back(u, y), y) for y in np.linspace(h, -h, 13)]
        lines.append([*top, *bottom[1:], *back[1:]])
        if kind == "XOR":
            lines.append([(_or_back(u, y) - XOR_SHIFT * u, y) for y in np.linspace(-h, h, 13)])
    if kind in ("NOT", "NAND", "NOR"):
        r = BUBBLE_R * u
        lines.append(_closed(_arc(length + r, 0.0, r, math.pi, 3 * math.pi, 24)[:-1]))
        return lines, length + 2 * r
    return lines, length


def _input_x(kind: str, u: float, dy: float) -> float:
    return _or_back(u, dy) if kind in ("OR", "NOR", "XOR") else 0.0


@dataclass
class _Column:
    gates: dict[int, str]
    nets: dict[int, list[float]]  # source row -> input pin ys it drives
    lanes: dict[int, int]  # source row -> channel lane of its vertical track (straight nets have none)
    count: int  # number of lanes
    width: float  # channel width before the gate column


def _lanes(spans: dict[int, tuple[float, float]], spacing: float) -> dict[int, int]:
    """Left-edge channel routing: nets whose vertical spans stay ``spacing`` apart share a lane."""
    ends: list[float] = []
    lane: dict[int, int] = {}
    for s in sorted(spans, key=lambda s: (spans[s], s)):
        lo, hi = spans[s]
        k = next((k for k, end in enumerate(ends) if lo >= end + spacing - EPS), len(ends))
        if k == len(ends):
            ends.append(hi)
        else:
            ends[k] = hi
        lane[s] = k
    return lane


def _logic(p: ElectronicsParams, rng: np.random.Generator, bounds: tuple[float, float, float, float]) -> tuple[_Ink, dict[str, object]]:
    u = p.pitch_mm
    x0, y0, x1, y1 = bounds
    row = LOGIC_ROW * u
    ny = math.floor((y1 - y0 - 2 * LOGIC_MARGIN * u) / row + EPS) + 1
    track = max(TRACK * u, 1.5 * p.line_mm + p.min_gap_mm + 0.2)
    body = (GATE_LEN + 2 * BUBBLE_R) * u
    final = LEAD_OUT * u
    min_width = (LEAD_OUT + LEAD_IN) * u + body + final
    if ny < 1 or x1 - x0 < min_width:
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm is too small for a gate column at pitch {p.pitch_mm:g} mm;"
            f" use pitch_mm <= {math.floor(min((x1 - x0) / (min_width / u), (y1 - y0) / (2 * LOGIC_MARGIN)) * 100) / 100:g}"
        )
    oy = (y0 + y1) / 2 - (ny - 1) * row / 2
    ys = [oy + r * row for r in range(ny)]
    pin = PIN_OFFSET * u

    columns: list[_Column] = []
    sources = list(range(ny))  # rows driving the next channel
    used = x0
    while True:
        gates: dict[int, str] = {}
        for r in range(ny):
            if rng.random() < GATE_CHANCE:
                gates[r] = _pick(rng, GATES, None if r in sources else [g for g in GATES if g != "NOT"])
        if not gates:
            r = int(rng.integers(ny))
            gates[r] = _pick(rng, GATES, [g for g in GATES if g != "NOT"])
        nets: dict[int, list[float]] = {}
        load = Counter[int]()
        for r, kind in sorted(gates.items()):
            if kind == "NOT":
                nets.setdefault(r, []).append(ys[r])
                load[r] += 1
                continue
            near = [s for s in sources if abs(s - r) <= SOURCE_REACH] or sorted(sources, key=lambda s: (abs(s - r), s))[:2]
            chosen: list[int] = []
            for _ in range(2):
                pool = [s for s in near if s not in chosen] or near
                fresh = [s for s in pool if load[s] == 0] or pool
                s = fresh[int(rng.integers(len(fresh)))]
                chosen.append(s)
                load[s] += 1
            for s, dy in zip(sorted(chosen), (-pin, pin), strict=True):
                nets.setdefault(s, []).append(ys[r] + dy)
        lanes = _lanes({s: (min(ys[s], *t), max(ys[s], *t)) for s, t in nets.items() if t != [ys[s]]}, pin)
        count = max(lanes.values(), default=-1) + 1
        width = (LEAD_OUT + LEAD_IN) * u + max(count - 1, 0) * track
        if used + width + body + final > x1 + EPS:
            if columns:
                break
            # the first channel is too wide for the sheet: fall back to inverters fed straight from the frame
            gates = {r: "NOT" for r in gates}
            nets = {r: [ys[r]] for r in gates}
            lanes, count, width = {}, 0, (LEAD_OUT + LEAD_IN) * u
        columns.append(_Column(gates, nets, lanes, count, width))
        used += width + body
        sources = sorted(gates)
    slack = (x1 - final - used) / len(columns)

    ink = _Ink()
    dot_r = p.line_mm
    x_out = x0
    prev: dict[int, str] = {}
    gate_count = 0
    for col in columns:
        width = col.width + slack
        x_g = x_out + width
        a, b = x_out + LEAD_OUT * u, x_g - LEAD_IN * u
        n = col.count
        track_x = {s: (a + b) / 2 if n == 1 else a + k * (b - a) / (n - 1) for s, k in col.lanes.items()}
        for s, targets in sorted(col.nets.items()):
            y_s = ys[s]
            start = x_out

            def end_x(y: float) -> float:
                r = round((y - oy) / row)
                kind = col.gates[r]
                return x_g + (_input_x(kind, u, y - ys[r]) if p.symbols else 0.0)

            if s not in track_x:
                ink.lines.append([(start, y_s), (end_x(y_s), y_s)])
                continue
            tx = track_x[s]
            ink.lines.append([(start, y_s), (tx, y_s)])
            span = sorted({y_s, *targets})
            ink.lines.append([(tx, span[0]), (tx, span[-1])])
            for y in targets:
                ink.lines.append([(tx, y), (end_x(y), y)])
            ink.dots.extend(((tx, y), dot_r) for y in span[1:-1])
        for r, kind in sorted(col.gates.items()):
            y = ys[r]
            if p.symbols:
                lines, tip = _gate(kind, u)
                _Place(x_g, y, 1.0, 0.0).put(ink, lines)
                ink.lines.append([(x_g + tip, y), (x_g + body, y)])
            elif kind == "NOT":
                ink.lines.append([(x_g, y), (x_g + body, y)])
            else:
                mid = x_g + body / 2
                ink.lines.append([(x_g, y - pin), (mid, y - pin), (mid, y + pin), (x_g, y + pin)])
                ink.lines.append([(mid, y), (x_g + body, y)])
                ink.dots.append(((mid, y), dot_r))
            gate_count += 1
        x_out = x_g + body
        prev = col.gates
    for r in sorted(prev):
        ink.lines.append([(x_out, ys[r]), (x1 + p.frame_mm, ys[r])])
    return ink, {"columns": len(columns), "rows": ny, "gates": gate_count}


# --- pcb --------------------------------------------------------------------------------------


class _Copper:
    """Copper items with clearance zones; traces are accepted only when they end on target copper or the frame."""

    def __init__(self, inner: ShapelyPolygon, line: float, clear: float) -> None:
        self.line = line
        self.reach = clear + line / 2
        self.inner = inner
        self.core = inner.buffer(-self.reach, join_style="mitre")
        self.shapes: list[BaseGeometry] = []
        self.zones: list[BaseGeometry] = []
        self.target: list[bool] = []
        self._tree: shapely.STRtree | None = None

    def add(self, shape: BaseGeometry, target: bool) -> int:
        self.shapes.append(shape)
        self.zones.append(shape.buffer(self.reach, quad_segs=4))
        self.target.append(target)
        self._tree = None
        return len(self.shapes) - 1

    def truncate(self, n: int) -> None:
        del self.shapes[n:], self.zones[n:], self.target[n:]
        self._tree = None

    def tree(self) -> shapely.STRtree:
        if self._tree is None:
            self._tree = shapely.STRtree(self.zones)
        return self._tree

    def near(self, geom: BaseGeometry, distance: float) -> bool:
        """Whether any copper lies within ``distance`` of ``geom``."""
        if not self.shapes:
            return False
        return bool(len(shapely.STRtree(self.shapes).query(geom, predicate="dwithin", distance=distance)))

    def route(self, path: Line, skip: set[int], blocked: set[int], min_len: float) -> LineString | None:
        """The part of ``path`` up to where it first meets copper or the frame, if it meets it cleanly."""
        line = LineString(path)
        if not self.core.contains(Point(path[0])):
            return None

        def first(geom: BaseGeometry) -> float | None:
            inter = line.intersection(geom)
            if inter.is_empty:
                return None
            return float(shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(inter))).min())

        t_core = first(self.core.exterior)
        t_frame = first(self.inner.exterior)
        if t_core is None or t_frame is None:
            return None
        entries: list[tuple[float, int]] = [(t_core, -1)]
        if self.shapes:
            for i in self.tree().query(line).tolist():
                if i in skip:
                    continue
                t = first(self.zones[i])
                if t is not None:
                    entries.append((t, i))
        entries.sort()
        t0, hit = entries[0]
        if hit == -1:
            t_hit = t_frame
        else:
            if hit in blocked or not self.target[hit]:
                return None
            t = first(self.shapes[hit])
            if t is None:
                return None
            t_hit = t
        if t_hit - t0 > PCB_SLOPE * self.reach or t_hit < min_len:
            return None
        if any(t < t_hit - EPS for t, i in entries[1:] if i != hit):
            return None
        return shapely.ops.substring(line, 0.0, t_hit)


def _paths(start: Pt, k: int, lead: float, u: float, rng: np.random.Generator) -> list[Line]:
    """Candidate trace paths from ``start`` heading ``k``: jogs and 90 degree turns made of 45 degree bends."""
    out: list[Line] = []
    sx, sy = start
    for n in range(PCB_PATHS):
        d = DIRS[k % 8]
        if n == PCB_PATHS - 1:
            out.append([start, (sx + PCB_FAR * d[0], sy + PCB_FAR * d[1])])
            break
        a = lead + 0.5 * u * int(rng.integers(0, 6))
        turn = 1 if rng.random() < 0.5 else -1
        diag = 0.5 * u * int(rng.integers(1, 4)) * math.sqrt(2)
        p1 = (sx + a * d[0], sy + a * d[1])
        e = DIRS[(k + turn) % 8]
        p2 = (p1[0] + diag * e[0], p1[1] + diag * e[1])
        f = DIRS[(k + 2 * turn) % 8] if rng.random() < 0.4 else d
        out.append([start, p1, p2, (p2[0] + PCB_FAR * f[0], p2[1] + PCB_FAR * f[1])])
    return out


def _footprint(kind: str, u: float, p: ElectronicsParams, rng: np.random.Generator) -> list[tuple[BaseGeometry, str, int]]:
    """Local footprint parts: (black shape, "pad" | "outline", exit direction index or -1)."""
    w = p.line_mm
    padw = max(0.1 * u, p.min_feature_mm / 2)

    def box(cx: float, cy: float, hw: float, hh: float) -> BaseGeometry:
        return shapely.box(cx - hw, cy - hh, cx + hw, cy + hh)

    def outline(pts: Line) -> BaseGeometry:
        return LineString(pts).buffer(w / 2, quad_segs=QUAD_SEGS)

    parts: list[tuple[BaseGeometry, str, int]] = []
    if kind == "chip":
        parts += [(box(-0.35 * u, 0, 0.15 * u, 0.2 * u), "pad", 4), (box(0.35 * u, 0, 0.15 * u, 0.2 * u), "pad", 0)]
        parts.append((outline(_closed([(-0.8 * u, -0.45 * u), (0.8 * u, -0.45 * u), (0.8 * u, 0.45 * u), (-0.8 * u, 0.45 * u)])), "outline", -1))
    elif kind == "sot23":
        hb = 0.3 * u
        parts += [(box(x, hb + 0.175 * u, padw, 0.175 * u), "pad", 2) for x in (-0.4 * u, 0.4 * u)]
        parts.append((box(0.0, -hb - 0.175 * u, padw, 0.175 * u), "pad", 6))
        parts.append((outline(_closed([(-0.5 * u, -hb), (0.5 * u, -hb), (0.5 * u, hb), (-0.5 * u, hb)])), "outline", -1))
    elif kind == "soic":
        n = int(rng.integers(3, 5))
        hb = 0.4 * u
        bx = (n - 1) / 2 * 0.4 * u + 0.35 * u
        for k in range(n):
            x = (k - (n - 1) / 2) * 0.4 * u
            parts += [(box(x, -hb - 0.225 * u, padw, 0.225 * u), "pad", 6), (box(x, hb + 0.225 * u, padw, 0.225 * u), "pad", 2)]
        notch = _arc(-bx, 0.0, 0.2 * u, math.pi / 2, -math.pi / 2)
        parts.append((outline([(-bx, -hb), (bx, -hb), (bx, hb), (-bx, hb), *notch, (-bx, -hb)]), "outline", -1))
    elif kind == "qfp":
        b, c = 0.7 * u, 0.2 * u
        for side in range(4):
            for k in range(3):
                pad = box((k - 1) * 0.4 * u, -b - 0.225 * u, padw, 0.225 * u)
                parts.append((affinity.rotate(pad, 90 * side, origin=(0, 0)), "pad", (6 + 2 * side) % 8))
        parts.append((outline(_closed([(-b + c, -b), (b, -b), (b, b), (-b, b), (-b, -b + c)])), "outline", -1))
    elif kind == "header":
        n = int(rng.integers(2, 6))
        drill = max(p.min_gap_mm / 2 + 0.1, 0.1 * u)
        ring = drill + w
        for k in range(n):
            x = (k - (n - 1) / 2) * 0.7 * u
            land = box(x, 0.0, ring, ring) if k == 0 else Point(x, 0.0).buffer(ring, quad_segs=QUAD_SEGS)
            parts.append((land.difference(Point(x, 0.0).buffer(drill, quad_segs=QUAD_SEGS)), "pad", 6 if k % 2 else 2))
        hx, hy = (n - 1) / 2 * 0.7 * u + 0.55 * u, 0.55 * u
        parts.append((outline(_closed([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)])), "outline", -1))
    else:
        raise AssertionError(kind)
    return parts


def _pcb(p: ElectronicsParams, rng: np.random.Generator, inner: ShapelyPolygon) -> tuple[BaseGeometry, dict[str, object]]:
    u, w = p.pitch_mm, p.line_mm
    x0, y0, x1, y1 = inner.bounds
    if min(x1 - x0, y1 - y0) < 4 * u:
        raise ValueError(f"inner area {x1 - x0:g} x {y1 - y0:g} mm is too small for pcb at pitch {p.pitch_mm:g} mm; use pitch_mm <= {math.floor(min(x1 - x0, y1 - y0) / 4 * 100) / 100:g}")
    copper = _Copper(inner, w, p.min_gap_mm + PCB_CLEAR_EXTRA)
    area = (x1 - x0) * (y1 - y0)
    drill = max(p.min_gap_mm / 2 + 0.1, 0.09 * u)
    via_r = drill + w
    min_len = 0.3 * u
    traces = 0

    def trace(start: Pt, k: int, lead: float, skip: set[int], blocked: set[int]) -> bool:
        nonlocal traces
        for path in _paths(start, k, lead, u, rng):
            cut = copper.route(path, skip, blocked, min_len)
            if cut is not None:
                copper.add(cut.buffer(w / 2, quad_segs=QUAD_SEGS), True)
                traces += 1
                return True
        return False

    footprints = 0
    if p.symbols:
        wanted = max(1, round(area / (PCB_FOOTPRINT_AREA * u * u)))
        keep_out = inner.buffer(-u, join_style="mitre")
        reserved: list[BaseGeometry] = []
        for _ in range(max(wanted * 8, 60)):
            if footprints >= wanted or keep_out.is_empty:
                break
            kind = _pick(rng, FOOTPRINTS)
            parts = _footprint(kind, u, p, rng)
            turn = int(rng.integers(4))
            cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
            placed = [(affinity.translate(affinity.rotate(g, 90 * turn, origin=(0, 0)), cx, cy), role, (k + 2 * turn) % 8 if k >= 0 else -1) for g, role, k in parts]
            hull = shapely.union_all([g for g, _, _ in placed]).convex_hull
            if not keep_out.contains(hull) or copper.near(hull, copper.reach + w) or any(hull.distance(r) < copper.reach + u for r in reserved):
                continue
            mark = len(copper.shapes)
            ids = [copper.add(g, role == "pad") for g, role, _ in placed]
            outline = {i for i, (_, role, _) in zip(ids, placed, strict=True) if role == "outline"}
            pads = [(i, g, k) for i, (g, role, k) in zip(ids, placed, strict=True) if role == "pad"]
            ok = True
            for i, g, k in pads:
                c = g.centroid
                if not trace((c.x, c.y), k, 1.2 * u, {i} | outline, set(ids) - {i} - outline):
                    ok = False
                    break
            if not ok:
                traces -= sum(1 for j in range(mark, len(copper.shapes)) if j not in ids)
                copper.truncate(mark)
                continue
            reserved.append(hull)
            footprints += 1

    vias = 0
    via_area = copper.core.buffer(-via_r)
    for _ in range(round(area / (u * u) * PCB_VIA_TRIES)):
        c = (rng.uniform(x0, x1), rng.uniform(y0, y1))
        disk = Point(c).buffer(via_r, quad_segs=QUAD_SEGS)
        if not via_area.contains(Point(c)) or copper.near(disk, copper.reach + 0.5 * u):
            continue
        ring = disk.difference(Point(c).buffer(drill, quad_segs=QUAD_SEGS))
        mark = len(copper.shapes)
        i = copper.add(ring, True)
        if trace(c, int(rng.integers(8)), via_r + 0.5 * u, {i}, set()):
            vias += 1
        else:
            copper.truncate(mark)
    if not copper.shapes:
        raise ValueError(f"no traces fit at pitch {p.pitch_mm:g} mm; use a smaller pitch_mm")
    # traces start at pad and via centres: cut the drills of pads and vias back out of the copper
    drills = [ShapelyPolygon(ring) for s, t in zip(copper.shapes, copper.target, strict=True) if t and isinstance(s, ShapelyPolygon) for ring in s.interiors]
    black = shapely.union_all(copper.shapes).difference(shapely.union_all(drills))
    return black, {"footprints": footprints, "vias": vias, "traces": traces}


# --- breadboard -------------------------------------------------------------------------------


def _capsule(a: Pt, b: Pt, r: float) -> BaseGeometry:
    return LineString([a, b]).buffer(r, quad_segs=QUAD_SEGS)


def _breadboard(p: ElectronicsParams, rng: np.random.Generator, inner: ShapelyPolygon) -> tuple[list[BaseGeometry], list[Polygon], dict[str, object]]:
    """White shapes to open (features, stripes, ravine) and the ready grid holes."""
    u, w = p.pitch_mm, p.line_mm
    hp = BB_PITCH * u
    hs = hp - w
    x0, y0, x1, y1 = inner.bounds
    ncol = math.floor((x1 - x0 - 2 * hp) / hp + EPS) + 1
    nrow = math.floor((y1 - y0 - 2 * hp) / hp + EPS) + 1
    if ncol < 6 or nrow < 5:
        raise ValueError(f"inner area {x1 - x0:g} x {y1 - y0:g} mm is too small for breadboard holes at pitch {p.pitch_mm:g} mm; use pitch_mm <= {math.floor(min(x1 - x0, y1 - y0) / (7 * BB_PITCH) * 100) / 100:g}")
    ox = (x0 + x1) / 2 - (ncol - 1) * hp / 2
    oy = (y0 + y1) / 2 - (nrow - 1) * hp / 2
    modules = math.ceil((nrow + 1) / BB_PERIOD)
    phase = (modules * BB_PERIOD - 1 - nrow) // 2

    def kind_of(g: int) -> int:
        return (g + phase) % BB_PERIOD

    def at(c: float, g: float) -> Pt:
        return ox + c * hp, oy + g * hp

    def rail_col(c: int) -> bool:
        return c % BB_RAIL_GROUP != BB_RAIL_GROUP - 1

    rows_of: dict[int, list[int]] = {}
    for g in range(nrow):
        rows_of.setdefault(kind_of(g), []).append(g)
    terminal_rows = sorted(g for g in range(nrow) if kind_of(g) in BB_TOP + BB_BOTTOM)
    rail_rows = sorted(g for g in range(nrow) if kind_of(g) in BB_RAILS)

    def hole_at(c: int, g: int) -> bool:
        k = kind_of(g)
        return 0 <= c < ncol and 0 <= g < nrow and (k in BB_TOP + BB_BOTTOM or (k in BB_RAILS and rail_col(c)))

    jw = max(p.min_gap_mm + 0.4, hs + 0.3)
    pin = jw / 2 + 0.2
    halo = max(p.min_feature_mm + 0.3, hp - hs / 2)
    clear = hp + jw / 2
    lead = p.min_gap_mm + 0.2
    band = max(w, p.min_feature_mm) + 0.1
    allowed = inner.buffer(-max(p.min_feature_mm + 0.2, hp / 2), join_style="mitre")
    features: list[BaseGeometry] = []

    def fits(shape: BaseGeometry) -> bool:
        if not allowed.contains(shape):
            return False
        return not features or bool(shapely.distance(np.array(features, dtype=object), shape).min() >= clear)

    def wire(points: Line) -> BaseGeometry:
        ends = [shapely.box(x - pin, y - pin, x + pin, y + pin) for x, y in (points[0], points[-1])]
        return shapely.union_all([LineString(points).buffer(jw / 2, quad_segs=QUAD_SEGS), *ends])

    def jumper() -> BaseGeometry | None:
        kind = _pick(rng, BB_JUMPERS)
        if not terminal_rows:
            return None
        g = terminal_rows[int(rng.integers(len(terminal_rows)))]
        c = int(rng.integers(ncol))
        if kind == "row":
            g = (terminal_rows + rail_rows)[int(rng.integers(len(terminal_rows) + len(rail_rows)))]
            c2 = c + int(rng.integers(2, 9)) * (1 if rng.random() < 0.5 else -1)
            if not (hole_at(c, g) and hole_at(c2, g)):
                return None
            return wire([at(c, g), at(c2, g)])
        if kind == "rail":
            k = kind_of(g)
            module = g - k
            targets = [module + r for r in (BB_RAILS[:2] if k in BB_TOP else BB_RAILS[2:])]
            g2 = targets[int(rng.integers(2))]
            if not (hole_at(c, g) and hole_at(c, g2)):
                return None
            return wire([at(c, g), at(c, g2)])
        if kind == "bridge":
            k = kind_of(g)
            module = g - k
            g, g2 = module + BB_TOP[int(rng.integers(5))], module + BB_BOTTOM[int(rng.integers(5))]
            if not (hole_at(c, g) and hole_at(c, g2)):
                return None
            return wire([at(c, g), at(c, g2)])
        c2 = c + int(rng.integers(3, 13)) * (1 if rng.random() < 0.5 else -1)
        g2 = g + int(rng.integers(-4, 5))
        if not (hole_at(c, g) and hole_at(c2, g2)):
            return None
        a, b = at(c, g), at(c2, g2)
        if kind == "bent":
            up = int(rng.integers(1, 3)) * (1 if rng.random() < 0.5 else -1)
            ga = min(g, g2) - abs(up) if up < 0 else max(g, g2) + up
            return wire([a, at(c, ga), at(c2, ga), b])
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        bulge = rng.uniform(0.25, 0.5) * length * (1 if rng.random() < 0.5 else -1)
        nx_, ny_ = -dy / length * bulge, dx / length * bulge
        c1 = (a[0] + dx / 3 + nx_, a[1] + dy / 3 + ny_)
        c2_ = (a[0] + 2 * dx / 3 + nx_, a[1] + 2 * dy / 3 + ny_)
        ts = np.linspace(0, 1, 25)
        curve = [
            ((1 - t) ** 3 * a[0] + 3 * (1 - t) ** 2 * t * c1[0] + 3 * (1 - t) * t * t * c2_[0] + t**3 * b[0],
             (1 - t) ** 3 * a[1] + 3 * (1 - t) ** 2 * t * c1[1] + 3 * (1 - t) * t * t * c2_[1] + t**3 * b[1])
            for t in ts
        ]
        return wire(curve)

    def banded(a: Pt, b: Pt, body_len: float, nbands: int) -> BaseGeometry:
        mx, my = (a[0] + b[0]) / 2, a[1]
        r = 0.48 * hp
        shape = shapely.union_all([
            _capsule((mx - body_len / 2 + r, my), (mx + body_len / 2 - r, my), r),
            _capsule(a, (mx - body_len / 2 + r, my), lead / 2),
            _capsule((mx + body_len / 2 - r, my), b, lead / 2),
            *[shapely.box(x - pin, my - pin, x + pin, my + pin) for x, _ in (a, b)],
        ])
        gap = max(p.min_gap_mm + 0.3, 0.5 * hp)
        start = mx - body_len / 2 + 0.22 * body_len
        cuts = [start + k * (band + gap) for k in range(nbands)]
        if nbands > 1:
            cuts.append(mx + body_len / 2 - 0.2 * body_len - band)
        if cuts[-1] + band > mx + body_len / 2 - gap or (len(cuts) > 1 and cuts[-1] < cuts[-2] + band + gap):
            cuts = cuts[:-1] if nbands > 1 else cuts
        for x in cuts:
            shape = shape.difference(shapely.box(x, my - 2 * r, x + band, my + 2 * r))
        return shape

    def component() -> BaseGeometry | None:
        kind = _pick(rng, BB_COMPONENTS)
        g = terminal_rows[int(rng.integers(len(terminal_rows)))]
        c = int(rng.integers(ncol))
        if kind in ("resistor", "diode"):
            span = 6 if kind == "resistor" else 5
            if not hole_at(c + span, g):
                return None
            body_len = (span - 2.6) * hp if kind == "resistor" else (span - 2.4) * hp
            shape = banded(at(c, g), at(c + span, g), body_len, 3 if kind == "resistor" else 1)
            if kind == "diode" and rng.random() < 0.5:
                mx = (at(c, g)[0] + at(c + span, g)[0]) / 2
                shape = affinity.scale(shape, -1, 1, origin=(mx, 0))
            return shape
        if kind == "led":
            if not hole_at(c + 1, g):
                return None
            cx, cy = at(c + 0.5, g)
            r = 0.8 * hp
            flat = shapely.box(cx - 2 * r, cy - 2 * r, cx + 0.65 * r, cy + 2 * r)
            dome = Point(cx, cy).buffer(r, quad_segs=QUAD_SEGS).intersection(flat)
            return dome if rng.random() < 0.5 else affinity.scale(dome, -1, 1, origin=(cx, cy))
        if kind == "ecap":
            if not hole_at(c + 1, g):
                return None
            cx, cy = at(c + 0.5, g)
            r = 1.3 * hp
            x = cx + 0.25 * r
            can = Point(cx, cy).buffer(r, quad_segs=QUAD_SEGS).difference(shapely.box(x, cy - 2 * r, x + band, cy + 2 * r))
            return can if rng.random() < 0.5 else affinity.scale(can, -1, 1, origin=(cx, cy))
        if kind == "transistor":
            # TO-92 seen from above: a half-round body with a flat side, covering its three legs in one row
            if not hole_at(c + 2, g):
                return None
            cx, cy = at(c + 1, g)
            flat = cy + 0.5 * hp
            r = 1.4 * hp
            body = Point(cx, flat).buffer(r, quad_segs=QUAD_SEGS).intersection(shapely.box(cx - r, flat - r, cx + r, flat))
            return body if rng.random() < 0.5 else affinity.scale(body, 1, -1, origin=(cx, cy))
        # dip: straddle the ravine between rows E and F
        k = kind_of(g)
        module = g - k
        ge, gf = module + BB_TOP[-1], module + BB_BOTTOM[0]
        n = int(rng.integers(4, 9))
        if not (hole_at(c, ge) and hole_at(c + n - 1, gf)):
            return None
        (lx, ey), (rx, fy) = at(c - 0.5, ge), at(c + n - 0.5, gf)
        top, bottom = ey + 0.45 * hp, fy - 0.45 * hp
        legs = []
        for col in range(c, c + n):
            x = at(col, ge)[0]
            legs.append(shapely.box(x - hs / 2, ey - hs / 2, x + hs / 2, top + EPS))
            legs.append(shapely.box(x - hs / 2, bottom - EPS, x + hs / 2, fy + hs / 2))
        notch_r = max(0.5 * hp, p.min_feature_mm)
        chip = shapely.box(lx, top, rx, bottom).difference(Point(lx, (top + bottom) / 2).buffer(notch_r, quad_segs=QUAD_SEGS))
        return shapely.union_all([chip, *legs])

    tries = round(BB_TRIES * ncol * nrow)
    jumpers = components = 0
    for _ in range(tries):
        is_comp = p.symbols and rng.random() < BB_COMPONENT_SHARE
        shape = component() if is_comp and terminal_rows else jumper()
        if shape is None or shape.is_empty or not fits(shape):
            continue
        features.append(shape)
        if is_comp:
            components += 1
        else:
            jumpers += 1

    covered = shapely.union_all(features).buffer(halo, quad_segs=QUAD_SEGS) if features else None
    slots: list[BaseGeometry] = []
    xa, xb = ox - 0.3 * hp, ox + (ncol - 1 + 0.3) * hp
    stripe = max(p.min_gap_mm + 0.1, 0.45 * hp)
    ravine = max(p.min_gap_mm + 0.2, hp)
    for g in range(nrow):
        k = kind_of(g)
        if k in BB_STRIPES:
            slots.append(shapely.box(xa, oy + g * hp - stripe / 2, xb, oy + g * hp + stripe / 2))
        if k == int(BB_RAVINE) and g + 1 < nrow:
            y = oy + (g + BB_RAVINE - k) * hp
            slots.append(shapely.box(xa, y - ravine / 2, xb, y + ravine / 2))
    if features:
        # stripes and the ravine only give way where a feature crosses them, with a min-feature bridge
        crossing = shapely.union_all(features).buffer(p.min_feature_mm + 0.3, quad_segs=QUAD_SEGS)
        slots = [s.difference(crossing) for s in slots]

    template = open_holes([shapely.box(-hs / 2, -hs / 2, hs / 2, hs / 2)], inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    centres = [at(c, g) for g in range(nrow) for c in range(ncol) if hole_at(c, g)]
    if covered is not None and centres:
        boxes = shapely.box(*np.array([(x - hs / 2, y - hs / 2, x + hs / 2, y + hs / 2) for x, y in centres]).T)
        keep = ~shapely.intersects(boxes, covered)
        centres = [cxy for cxy, k in zip(centres, keep.tolist(), strict=True) if k]
    grid: list[Polygon] = [tuple((round(x + cx, 4), round(y + cy, 4)) for x, y in hole) for cx, cy in centres for hole in template]
    return [*features, *slots], grid, {"holes": len(centres), "jumpers": jumpers, "components": components}


# --- entry point ------------------------------------------------------------------------------


def _validate(p: ElectronicsParams) -> None:
    if p.style not in get_args(Style):
        raise ValueError(f"unknown style {p.style!r}; use one of {', '.join(get_args(Style))}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}")
    factor = PITCH_FACTOR[p.style]
    need = (p.line_mm + p.min_gap_mm) / factor
    if p.style == "pcb":
        need = max(need, p.min_feature_mm / 0.2)
    if p.pitch_mm < need - EPS:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} is too small for {p.line_mm:g} mm lines and a {p.min_gap_mm:g} mm min gap in {p.style}"
            f" (symbol details are {factor:g} pitch apart); use pitch_mm >= {math.ceil(need * 10) / 10:g}"
        )


def _check_coverage(p: ElectronicsParams, holes: Sequence[Polygon]) -> None:
    """Raise unless the inner material share stays inside the validator's range (with a small margin)."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    white = float(shapely.area(np.array([ShapelyPolygon(h) for h in holes], dtype=object)).sum()) if holes else 0.0
    share = 1 - white / ((x1 - x0) * (y1 - y0))
    low, high = COVERAGE_RANGE
    if share < low + COVERAGE_MARGIN:
        line = math.ceil(p.line_mm * (low + 4 * COVERAGE_MARGIN) / max(share, 1e-3) * 10) / 10
        raise ValueError(
            f"{p.style} drawing leaves only {share:.1%} material inside the frame (needs >= {low:.0%});"
            f" use a smaller pitch_mm or line_mm >= {line:g}"
        )
    if share > high - COVERAGE_MARGIN:
        raise ValueError(f"{p.style} drawing leaves {share:.1%} material inside the frame (needs <= {high:.0%}); use a larger pitch_mm or a thinner line_mm")


def generate(params: ElectronicsParams) -> Pattern:
    """Build the electronics drawing; raises ``ValueError`` if the rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rng = np.random.default_rng(p.seed)
    radius = fillet_radius(0.0, p.min_gap_mm)
    meta: dict[str, object] = {"style": p.style, "symbols": p.symbols, "pitch_mm": round(p.pitch_mm, 4), "line_mm": round(p.line_mm, 4), "seed": p.seed}
    if p.style == "breadboard":
        shapes, grid, info = _breadboard(p, rng, inner)
        opened = open_holes([s for s in shapes if not s.is_empty], inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
        holes = [*opened, *grid]
        geoms = [ShapelyPolygon(h) for h in holes]
        holes = [holes[i] for i in separated(geoms, p.min_feature_mm)]
    else:
        if p.style == "schematic":
            ink, info = _schematic(p, rng, bounds)
            black = ink.black(p.line_mm)
        elif p.style == "logic":
            ink, info = _logic(p, rng, bounds)
            black = ink.black(p.line_mm)
        else:
            black, info = _pcb(p, rng, inner)
        holes = strokes_to_holes(black, inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    meta.update(info)
    _check_coverage(p, holes)
    meta["hole_count"] = len(holes)
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "electronics", meta)
