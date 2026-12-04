"""Cellular automata: the cells of a classic automaton cut as rounded square holes on a black grid.

The inner area is split into an exact-fit grid of ``cell_mm`` cells (one column/row count per axis,
pitch stretched slightly so the grid ends exactly at the frame). The automaton runs on that grid and
every cut cell becomes white - the live cells, except for ``rule90`` whose sparse Sierpinski triangle
stays black (as in Wolfram's black-on-white figures) and its dead cells are cut. 4-adjacent cut cells
merge into one hole (the black grid line between them is removed), diagonal contacts keep their
bridge. Black is the grid lines of width ``line_mm`` around uncut cells plus those cells themselves.

Merging can wrap white around uncut cells, which would leave black islands. Before cutting, every black
component not reaching the frame is reconnected by keeping the shortest chain of grid lines through
cut cells (a breadth-first search over the grid vertices), so the black stays one region and every
hole is simply connected. The white regions are then opened with the fillet radius (``strokes_to_holes``).

Rules (references):

* ``rule30``, ``rule90``, ``rule110`` - Wolfram's elementary automata evolved row by row from top to
  bottom on an unbounded line (cropped to the sheet): rule 30's chaotic cone and rule 90's Sierpinski
  triangle (Pascal's triangle mod 2) grow from a single central cell, rule 110's interacting gliders
  from a seeded random row (https://mathworld.wolfram.com/Rule30.html,
  https://mathworld.wolfram.com/Rule90.html, https://mathworld.wolfram.com/Rule110.html).
* ``life`` - Conway's Game of Life B3/S23 run from a seeded random soup on a torus; cells alive in any
  of the last few generations are cut, a short version of the history envelope of Golly's LifeHistory
  rule, so the sparse ash shows its oscillators and glider tracks
  (https://conwaylife.com/wiki/Conway%27s_Game_of_Life, https://conwaylife.com/wiki/LifeHistory).
* ``brain`` - Brian's Brain (Generations B2/S/C3): firing cells always turn refractory, then off;
  firing and refractory cells are both cut (https://conwaylife.com/wiki/OCA:Brian%27s_Brain).
* ``maze_ca`` - the Maze rule B3/S12345, which grows a sparse soup into maze-like corridors
  (https://conwaylife.com/wiki/OCA:Maze).
* ``langton``, ``multi_ant``, ``turmite_spiral``, ``turmite_fibonacci`` - turmites (2D Turing machines,
  after the shimmers sketch ``langton-ant``, https://dgtized.github.io/shimmers/): ants walk a torus
  of coloured cells; each step an ant reads its cell's colour, writes a new colour, turns by a quarter
  turn multiple, moves one cell forward and changes its internal state, all from a transition table.
  Several ants start from a jittered lattice over the whole sheet (seeded positions and headings) and
  step in turn for a budget proportional to their lattice tile, so their growths meet and the pattern
  covers the sheet; cells of an odd colour are cut. ``langton`` is Langton's ant RL (white: turn right,
  black: turn left), whose chaotic growth shows before the 104-step highway that appears after 9,977
  steps (https://en.wikipedia.org/wiki/Langton%27s_ant, https://oeis.org/A255938); ``multi_ant`` the
  four-colour ant RLLR, whose paired turns grow symmetric framed medallions (the Truchet-tile argument
  of Wikipedia's 'Extension to multiple colors'); ``turmite_spiral`` and ``turmite_fibonacci`` the
  two-state turmites 111180121010 (spiral growth into a disc) and 181181121010 (a Fibonacci spiral
  building a striped tilted rectangle) in Golly's notation (https://en.wikipedia.org/wiki/Turmite,
  https://mathworld.wolfram.com/Turmite.html).
* ``life_board``, ``life_zoo``, ``life_gun`` - frozen frames of Conway's Game of Life drawn like a Life
  program's board: no cells merge, the black grid line runs between every pair of cells, so every cut
  cell is its own rounded square hole. ``life_board`` cuts the live cells of a seeded random soup
  evolved exactly ``STEPS['life_board']`` generations on a torus (no history trail), a genuine Life
  state. ``life_zoo`` packs the classic small patterns (glider, blinker, block, beehive, loaf, boat,
  toad, beacon, lightweight spaceship and pulsar, https://conwaylife.com/wiki/Still_life,
  https://conwaylife.com/wiki/Oscillator, https://conwaylife.com/wiki/Spaceship), each in a seeded
  phase and one of the 8 symmetries, one cell apart into a square tile (first fit in row-major order,
  one of each pattern first, then seeded choices until nothing fits), and repeats that tile across the
  sheet; its live cells are cut. ``life_gun`` repeats a Gosper glider gun whose stream of gliders runs
  into an eater 1 (https://en.wikipedia.org/wiki/Gun_(cellular_automaton),
  https://conwaylife.com/wiki/Gosper_glider_gun, https://conwaylife.com/wiki/Eater_1): the gun, its
  stream and the eater form a period-30 configuration, laid on a rectangular lattice whose copies never
  interact, each copy in a seeded phase, so the sheet is a window into a genuine Life state. Its sparse
  live cells stay black, as on LifeWiki's black-on-white figures, and the dead cells are cut.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import shapely
from shapely import box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    cells_to_holes,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    strokes_to_holes,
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

MAX_ATTEMPTS = 8
"""Random starts tried (the seed, then derived seeds) before a coverage failure raises."""

COVERAGE_MARGIN = 0.01
"""Material fraction kept inside ``COVERAGE_RANGE`` to absorb rasterisation differences."""

Rule = Literal[
    "rule30",
    "rule90",
    "rule110",
    "life",
    "brain",
    "maze_ca",
    "langton",
    "multi_ant",
    "turmite_spiral",
    "turmite_fibonacci",
    "life_board",
    "life_zoo",
    "life_gun",
]

ELEMENTARY: dict[str, int] = {"rule30": 30, "rule90": 90, "rule110": 110}
"""Wolfram code of each elementary (1D) rule."""

LIFE_LIKE: dict[str, tuple[frozenset[int], frozenset[int]]] = {
    "life": (frozenset({3}), frozenset({2, 3})),
    "maze_ca": (frozenset({3}), frozenset({1, 2, 3, 4, 5})),
    "life_board": (frozenset({3}), frozenset({2, 3})),
}
"""Birth and survival neighbour counts of the two-state 2D rules."""

STEPS: dict[str, int] = {"life": 40, "brain": 10, "maze_ca": 120, "life_board": 6}
"""Generations each 2D rule runs from its soup."""

TRAIL: dict[str, int] = {"life": 4, "maze_ca": 1, "life_board": 1}
"""Last generations of a two-state 2D rule whose live cells are shown."""

SOUP_DENSITY: dict[str, float] = {"rule110": 0.5, "life": 0.37, "brain": 0.2, "maze_ca": 0.06, "life_board": 0.37}
"""Live fraction of the seeded random start."""

WORLD_MIN_CELLS = 64
"""Smallest torus side the 2D rules run on (cropped to the grid), so small sheets do not die out."""

GRID_RULES = frozenset({"life_board", "life_zoo", "life_gun"})
"""Rules drawn as a Life board: no cells merge, every cut cell is its own hole."""

CUT_DEAD = frozenset({"rule90", "life_gun"})
"""Rules whose sparse live cells stay black while the dead cells are cut."""

LIFE_ZOO: dict[str, str] = {
    "pulsar": (
        "..OOO...OOO../............./O....O.O....O/O....O.O....O/O....O.O....O/..OOO...OOO../"
        "............./..OOO...OOO../O....O.O....O/O....O.O....O/O....O.O....O/............./..OOO...OOO.."
    ),
    "lwss": ".O..O/O..../O...O/OOOO.",
    "glider": ".O./..O/OOO",
    "blinker": "OOO",
    "block": "OO/OO",
    "beehive": ".OO./O..O/.OO.",
    "loaf": ".OO./O..O/.O.O/..O.",
    "boat": "OO./O.O/.O.",
    "toad": ".OOO/OOO.",
    "beacon": "OO../OO../..OO/..OO",
}
"""The classic patterns of ``life_zoo`` (rows split by ``/``, ``O`` live), the pulsar placed first."""

ZOO_TILE = 28
"""Side of the square ``life_zoo`` tile, in cells."""

GOSPER_GUN = (
    "........................O.........../......................O.O.........../"
    "............OO......OO............OO/...........O...O....OO............OO/"
    "OO........O.....O...OO............../OO........O...O.OO....O.O.........../"
    "..........O.....O.......O.........../...........O...O..................../"
    "............OO......................"
)
"""The Gosper glider gun; its gliders leave towards the bottom right."""

EATER = "OO../O.O./..O./..OO"
"""Eater 1 in the orientation that absorbs the gun's gliders."""

GUN_EATER_OFFSET = (42, 56)
"""Eater cell offset from the gun's top-left cell: a stream of four to five gliders runs between them."""

GUN_PERIOD = 30
"""Period of the gun (one glider every 30 generations) and so of the gun-stream-eater configuration."""

GUN_WARMUP = 10 * GUN_PERIOD
"""Generations run from the bare gun and eater until the stream reaches the eater and settles."""

GUN_TILE = (26, 52)
"""Rows and columns of the rectangular lattice repeating the gun configuration (copies never interact)."""

Table = tuple[tuple[tuple[int, int, int], ...], ...]
"""Turmite transition table: ``[state][colour] -> (written colour, clockwise quarter turns, next state)``."""

Ant = tuple[int, int, int, int]
"""A turmite on the grid: ``(row, col, heading, state)``; headings 0-3 are north, east, south, west."""

ROW_STEP = (-1, 0, 1, 0)
COL_STEP = (0, 1, 0, -1)
"""Row and column move of each heading (rows grow downwards)."""

GOLLY_TURNS = {"1": 0, "2": 1, "4": 2, "8": 3}
"""Golly's turmite turn codes (no turn, right, U-turn, left) as clockwise quarter turns."""


def ant_table(name: str) -> Table:
    """One-state table of a multi-colour Langton's ant: colour ``k`` turns ``name[k]`` (L/R) and becomes ``k + 1``."""
    return (tuple(((k + 1) % len(name), 1 if turn == "R" else 3, 0) for k, turn in enumerate(name)),)


def golly_table(code: str) -> Table:
    """Two-colour table from Golly's flat notation (as in Wikipedia's ``Turmite-<code>`` figures).

    Triples ``(write, turn, next state)`` are listed state by state, colour 0 then 1; e.g. ``120080``
    is Langton's ant.
    """
    triples = [(int(code[i]), GOLLY_TURNS[code[i + 1]], int(code[i + 2])) for i in range(0, len(code), 3)]
    return tuple(tuple(triples[s : s + 2]) for s in range(0, len(triples), 2))


@dataclass(frozen=True)
class Turmite:
    table: Table
    spacing: int  # lattice pitch of the starting ants, in cells
    growth: float  # steps each ant takes per cell of its spacing x spacing lattice tile


TURMITES: dict[str, Turmite] = {
    "langton": Turmite(ant_table("RL"), 20, 10.0),
    "multi_ant": Turmite(ant_table("RLLR"), 22, 6.0),
    "turmite_spiral": Turmite(golly_table("111180121010"), 20, 3.0),
    "turmite_fibonacci": Turmite(golly_table("181181121010"), 22, 1.5),
}
"""Transition table, start lattice and step budget of each turmite rule."""

ANT_JITTER = 0.3
"""Largest random offset of a starting ant from its lattice tile centre, in tile pitches."""


@dataclass(frozen=True)
class AutomataParams:
    rule: Rule = "rule30"  # rule30 | rule90 (Sierpinski) | rule110 | life | brain (Brian's Brain) | maze_ca (B3/S12345) | langton | multi_ant (RLLR) | turmite_spiral | turmite_fibonacci | life_board (frozen Life soup) | life_zoo (classic Life patterns) | life_gun (Gosper glider guns)
    cell_mm: float = 3.6  # cell pitch (stretched slightly so the grid fits the inner area exactly)
    line_mm: float = 1.6  # width of the black grid line between cells
    seed: int = 0  # random start of rule110, the 2D soups and the turmites; layout of life_zoo and life_gun
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def grid_shape(p: AutomataParams) -> tuple[int, int]:
    """``(rows, cols)`` of the exact-fit cell grid."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return max(1, round((y1 - y0) / p.cell_mm)), max(1, round((x1 - x0) / p.cell_mm))


def _validate(p: AutomataParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rows, cols = grid_shape(p)
    pitch = min((x1 - x0) / cols, (y1 - y0) / rows)
    needed = p.line_mm + 2 * fillet_radius(0.0, p.min_gap_mm) + FILLET_MARGIN_MM
    if pitch < needed:
        raise ValueError(
            f"cell pitch {pitch:.3g} mm leaves no hole of min_gap {p.min_gap_mm:g} mm inside the {p.line_mm:g} mm line;"
            f" use cell_mm >= {needed:.2f}"
        )


def elementary(rule: int, start: np.ndarray, rows: int) -> np.ndarray:
    """Evolve a 1D elementary automaton for ``rows`` rows (row 0 = ``start``) with dead cells beyond the tape."""
    table = np.array([(rule >> k) & 1 for k in range(8)], dtype=bool)
    out = np.empty((rows, start.size), dtype=bool)
    out[0] = start
    for r in range(1, rows):
        padded = np.pad(out[r - 1], 1).astype(np.uint8)
        out[r] = table[(padded[:-2] << 2) | (padded[1:-1] << 1) | padded[2:]]
    return out


def _neighbours(grid: np.ndarray) -> np.ndarray:
    """Moore-neighbour live counts on a torus."""
    g = grid.astype(np.uint8)
    return sum(np.roll(g, (dy, dx), axis=(0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)


def life_step(grid: np.ndarray, birth: frozenset[int], survive: frozenset[int]) -> np.ndarray:
    """One generation of a two-state Life-like rule on a torus."""
    n = _neighbours(grid)
    return np.where(grid, np.isin(n, list(survive)), np.isin(n, list(birth)))


def brain_step(firing: np.ndarray, refractory: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One generation of Brian's Brain: off cells with exactly two firing neighbours fire, firing cells rest."""
    born = ~firing & ~refractory & (_neighbours(firing) == 2)
    return born, firing


def starting_ants(rng: np.random.Generator, world: tuple[int, int], spacing: int) -> list[Ant]:
    """One ant per tile of a ``spacing`` lattice over ``world``, jittered, with random headings, in state 0."""
    rows, cols = world
    nr, nc = max(1, round(rows / spacing)), max(1, round(cols / spacing))
    jitter = rng.uniform(-ANT_JITTER, ANT_JITTER, (nr, nc, 2))
    heading = rng.integers(4, size=(nr, nc))
    return [
        (
            int((i + 0.5 + jitter[i, j, 0]) * rows / nr) % rows,
            int((j + 0.5 + jitter[i, j, 1]) * cols / nc) % cols,
            int(heading[i, j]),
            0,
        )
        for i in range(nr)
        for j in range(nc)
    ]


def run_turmites(table: Table, colours: np.ndarray, ants: list[Ant], steps: int) -> tuple[np.ndarray, list[Ant]]:
    """Advance ``ants`` in turn for ``steps`` rounds on the torus ``colours``; returns the new colours and ants.

    Each step an ant reads its cell's colour, writes the table's colour there, turns by the table's
    quarter turns, moves one cell forward and takes the table's next state.
    """
    rows, cols = colours.shape
    cells = colours.ravel().tolist()
    moving = [list(ant) for ant in ants]
    for _ in range(steps):
        for ant in moving:
            row, col, heading, state = ant
            i = row * cols + col
            cells[i], turn, ant[3] = table[state][cells[i]]
            heading = (heading + turn) & 3
            ant[0] = (row + ROW_STEP[heading]) % rows
            ant[1] = (col + COL_STEP[heading]) % cols
            ant[2] = heading
    return np.array(cells, dtype=colours.dtype).reshape(rows, cols), [(a[0], a[1], a[2], a[3]) for a in moving]


def evolve(p: AutomataParams, attempt: int = 0) -> np.ndarray:
    """Boolean ``(rows, cols)`` grid of the cells lit after the automaton has run (see ``TRAIL``).

    Retry ``attempt``s > 0 draw the random start from a seed derived from ``(seed, attempt)``.
    """
    rows, cols = grid_shape(p)
    rng = np.random.default_rng(p.seed if attempt == 0 else (p.seed, attempt))
    if p.rule in ELEMENTARY:
        # A tape wider than the light cone on both sides behaves like an unbounded line inside the crop.
        tape = cols + 2 * rows
        if p.rule == "rule110":
            start = rng.random(tape) < SOUP_DENSITY[p.rule]
        else:
            start = np.zeros(tape, dtype=bool)
            start[rows + cols // 2] = True
        return elementary(ELEMENTARY[p.rule], start, rows)[:, rows : rows + cols]
    if p.rule == "life_zoo":
        return zoo_field(rng, rows, cols)
    if p.rule == "life_gun":
        return gun_field(rng, rows, cols)
    world = (max(rows, WORLD_MIN_CELLS), max(cols, WORLD_MIN_CELLS))
    if p.rule in TURMITES:
        turmite = TURMITES[p.rule]
        ants = starting_ants(rng, world, turmite.spacing)
        steps = round(turmite.growth * turmite.spacing**2)
        colours, _ = run_turmites(turmite.table, np.zeros(world, dtype=np.uint8), ants, steps)
        return (colours % 2 == 1)[:rows, :cols]
    return _evolve_2d(p.rule, rng.random(world) < SOUP_DENSITY[p.rule])[:rows, :cols]


def _evolve_2d(rule: str, soup: np.ndarray) -> np.ndarray:
    """Lit cells of a 2D rule run from ``soup`` on a torus."""
    if rule == "brain":
        firing, refractory = soup, np.zeros_like(soup)
        for _ in range(STEPS[rule]):
            firing, refractory = brain_step(firing, refractory)
        return firing | refractory
    grid, lit = soup, np.zeros_like(soup)
    for step in range(STEPS[rule]):
        grid = life_step(grid, *LIFE_LIKE[rule])
        if step >= STEPS[rule] - TRAIL[rule]:
            lit |= grid
    return lit


def pattern_cells(text: str) -> np.ndarray:
    """Boolean cells of a pattern written as ``/``-separated rows of ``O`` (live) and ``.`` (dead)."""
    rows = text.split("/")
    width = max(len(row) for row in rows)
    return np.array([[ch == "O" for ch in row.ljust(width, ".")] for row in rows])


def _crop(cells: np.ndarray) -> np.ndarray:
    """``cells`` cut down to the bounding box of their live cells."""
    r, c = np.nonzero(cells)
    return cells[r.min() : r.max() + 1, c.min() : c.max() + 1]


def plane_step(cells: np.ndarray) -> np.ndarray:
    """One Life generation of a pattern on an unbounded dead plane, cropped to its live cells."""
    return _crop(life_step(np.pad(cells, 2), *LIFE_LIKE["life"]))


@cache
def zoo_variants(name: str) -> tuple[np.ndarray, ...]:
    """Every phase of the ``LIFE_ZOO`` pattern ``name`` in each of the 8 symmetries of the square, without repeats.

    Phases are cropped to their live cells, so a spaceship's phases repeat after its period.
    """
    phases = [pattern_cells(LIFE_ZOO[name])]
    while True:
        following = plane_step(phases[-1])
        if any(following.shape == q.shape and np.array_equal(following, q) for q in phases):
            break
        phases.append(following)
    variants: dict[tuple[tuple[int, ...], bytes], np.ndarray] = {}
    for phase in phases:
        for quarter_turns in range(4):
            turned = np.rot90(phase, quarter_turns)
            for variant in (turned, turned[:, ::-1]):
                variants.setdefault((variant.shape, variant.tobytes()), np.ascontiguousarray(variant))
    return tuple(variants.values())


def zoo_tile(rng: np.random.Generator, size: int = ZOO_TILE) -> np.ndarray:
    """A ``size`` x ``size`` torus tile packed with ``LIFE_ZOO`` patterns at least one dead cell apart.

    Each placement draws a random phase and symmetry and takes the first position in row-major order
    where the pattern's bounding box, grown by one cell, overlaps no earlier box (wrapping around the
    tile). One of each pattern goes first, the pulsar leading; then patterns are tried in random order
    until none fits.
    """
    taken = np.zeros((size, size), dtype=bool)
    live = np.zeros((size, size), dtype=bool)
    names = list(LIFE_ZOO)

    def place(name: str) -> bool:
        variants = zoo_variants(name)
        cells = variants[rng.integers(len(variants))]
        h, w = cells.shape
        if h + 1 > size or w + 1 > size:
            return False
        wrapped = np.pad(taken, ((0, h + 1), (0, w + 1)), mode="wrap")
        total = np.zeros((size + h + 2, size + w + 2), dtype=np.int32)
        total[1:, 1:] = wrapped.cumsum(0).cumsum(1)
        # taken cells in the (h + 2) x (w + 2) window starting at each tile cell
        window = total[h + 2 :, w + 2 :] - total[: -h - 2, w + 2 :] - total[h + 2 :, : -w - 2] + total[: -h - 2, : -w - 2]
        free = np.argwhere(window == 0)
        if not len(free):
            return False
        r, c = free[0] + 1  # the window starts one cell before the pattern
        box_rows, box_cols = np.ix_(np.arange(r, r + h) % size, np.arange(c, c + w) % size)
        taken[box_rows, box_cols] = True
        live[box_rows, box_cols] = cells
        return True

    for i in [0, *rng.permutation(np.arange(1, len(names)))]:
        place(names[i])
    while any(place(names[i]) for i in rng.permutation(len(names))):
        pass
    return live


def zoo_field(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Live cells of ``life_zoo``: a seeded ``zoo_tile`` repeated over the grid from a seeded offset."""
    tile = zoo_tile(rng)
    dy, dx = (int(v) for v in rng.integers(ZOO_TILE, size=2))
    reps = (-(-(rows + dy) // ZOO_TILE), -(-(cols + dx) // ZOO_TILE))
    return np.tile(tile, reps)[dy : dy + rows, dx : dx + cols]


@cache
def gun_frames() -> np.ndarray:
    """The ``GUN_PERIOD`` phases of the gun, glider stream and eater, as a ``(GUN_PERIOD, rows, cols)`` stack.

    The stack is cropped to the union of the live cells of all phases; frame 0 has the gun in its
    canonical phase at the top-left corner.
    """
    gun, eater = pattern_cells(GOSPER_GUN), pattern_cells(EATER)
    er, ec = GUN_EATER_OFFSET
    pad = GUN_TILE[0]  # dead margin, so the torus behaves like the unbounded plane
    world = np.zeros((er + eater.shape[0] + 2 * pad, ec + eater.shape[1] + 2 * pad), dtype=bool)
    world[pad : pad + gun.shape[0], pad : pad + gun.shape[1]] = gun
    world[pad + er : pad + er + eater.shape[0], pad + ec : pad + ec + eater.shape[1]] = eater
    for _ in range(GUN_WARMUP):
        world = life_step(world, *LIFE_LIKE["life"])
    frames = [world]
    for _ in range(GUN_PERIOD - 1):
        frames.append(life_step(frames[-1], *LIFE_LIKE["life"]))
    stack = np.array(frames)
    r, c = np.nonzero(stack.any(axis=0))
    return stack[:, r.min() : r.max() + 1, c.min() : c.max() + 1]


def gun_field(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Live cells of ``life_gun``: ``gun_frames`` copies on the ``GUN_TILE`` lattice from a seeded offset.

    Each copy shows a seeded phase; the whole field is mirrored left-right on a seeded coin flip.
    """
    frames = gun_frames()
    (th, tw), (fh, fw) = GUN_TILE, frames.shape[1:]
    dy, dx = int(rng.integers(th)), int(rng.integers(tw))
    field = np.zeros((rows, cols), dtype=bool)
    for top in range(-dy - th * (fh // th + 1), rows, th):
        for left in range(-dx - tw * (fw // tw + 1), cols, tw):
            frame = frames[rng.integers(GUN_PERIOD)]
            r0, r1, c0, c1 = max(top, 0), min(top + fh, rows), max(left, 0), min(left + fw, cols)
            if r0 < r1 and c0 < c1:
                field[r0:r1, c0:c1] |= frame[r0 - top : r1 - top, c0 - left : c1 - left]
    return np.ascontiguousarray(field[:, ::-1]) if rng.integers(2) else field


def cut_cells(p: AutomataParams, attempt: int = 0) -> np.ndarray:
    """Boolean ``(rows, cols)`` grid of the cells cut as holes."""
    live = evolve(p, attempt)
    return ~live if p.rule in CUT_DEAD else live


class _Vertices:
    """Union-find over grid vertices, flattened as ``i * (cols + 1) + j``."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def kept_lines(cut: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grid lines left black: ``(horizontal (rows+1, cols), vertical (rows, cols+1))`` masks.

    A line is removed only between two cut cells (merging them); lines are kept back along shortest
    vertex paths until every black component reaches the frame.
    """
    rows, cols = cut.shape
    pad = np.pad(cut, 1)  # cells outside the grid count as uncut (the frame)
    h_removable = pad[:-1, 1:-1] & pad[1:, 1:-1]
    v_removable = pad[1:-1, :-1] & pad[1:-1, 1:]
    h_kept, v_kept = ~h_removable, ~v_removable
    stride = cols + 1
    uf = _Vertices((rows + 1) * stride)
    for i, j in zip(*np.nonzero(h_kept), strict=True):
        uf.union(i * stride + j, i * stride + j + 1)
    for i, j in zip(*np.nonzero(v_kept), strict=True):
        uf.union(i * stride + j, (i + 1) * stride + j)
    used = np.zeros((rows + 1, cols + 1), dtype=bool)
    used[:, :-1] |= h_kept
    used[:, 1:] |= h_kept
    used[:-1, :] |= v_kept
    used[1:, :] |= v_kept
    frame = 0  # vertex (0, 0) lies on the always-kept boundary
    islands: dict[int, list[int]] = {}
    for v in np.flatnonzero(used.ravel()).tolist():
        islands.setdefault(uf.find(v), []).append(v)
    for members in islands.values():
        if uf.find(members[0]) == uf.find(frame):
            continue
        path = _shortest_link(members, uf, frame, h_removable, v_removable, stride)
        for (a, b) in path:
            (ia, ja), (ib, jb) = divmod(a, stride), divmod(b, stride)
            if ia == ib:
                h_kept[ia, min(ja, jb)] = True
            else:
                v_kept[min(ia, ib), ja] = True
            uf.union(a, b)
    return h_kept, v_kept


def _shortest_link(
    sources: list[int], uf: _Vertices, frame: int, h_removable: np.ndarray, v_removable: np.ndarray, stride: int
) -> list[tuple[int, int]]:
    """Edges of a shortest path of removed lines from ``sources`` to the frame-connected black."""
    root = uf.find(frame)
    rows = v_removable.shape[0]
    previous: dict[int, int] = {s: s for s in sources}
    queue = deque(sources)
    while queue:
        a = queue.popleft()
        if uf.find(a) == root:
            path = []
            while previous[a] != a:
                path.append((previous[a], a))
                a = previous[a]
            return path
        i, j = divmod(a, stride)
        steps = []
        if j + 1 < stride and h_removable[i, j]:
            steps.append(a + 1)
        if j > 0 and h_removable[i, j - 1]:
            steps.append(a - 1)
        if i < rows and v_removable[i, j]:
            steps.append(a + stride)
        if i > 0 and v_removable[i - 1, j]:
            steps.append(a - stride)
        for b in steps:
            if b not in previous:
                previous[b] = a
                queue.append(b)
    raise AssertionError("the frame is reachable from every grid vertex")


def _black(p: AutomataParams, cut: np.ndarray) -> shapely.Geometry:
    """Uncut cells plus kept grid lines, in mm."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rows, cols = cut.shape
    px, py, half = (x1 - x0) / cols, (y1 - y0) / rows, p.line_mm / 2
    h_kept, v_kept = kept_lines(cut)
    r, c = np.nonzero(~cut)
    solid = box(x0 + c * px, y0 + r * py, x0 + (c + 1) * px, y0 + (r + 1) * py)
    i, j = np.nonzero(h_kept)
    h = box(x0 + j * px - half, y0 + i * py - half, x0 + (j + 1) * px + half, y0 + i * py + half)
    i, j = np.nonzero(v_kept)
    v = box(x0 + j * px - half, y0 + i * py - half, x0 + j * px + half, y0 + (i + 1) * py + half)
    return shapely.union_all(np.concatenate([solid, h, v]))


def _holes(p: AutomataParams, cut: np.ndarray, inner: ShapelyPolygon) -> list[Polygon]:
    """Rounded holes of the cut cells: one per cell for ``GRID_RULES``, else merged through removed grid lines."""
    radius = fillet_radius(0.0, p.min_gap_mm)
    if p.rule not in GRID_RULES:
        return strokes_to_holes(_black(p, cut), inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rows, cols = cut.shape
    px, py = (x1 - x0) / cols, (y1 - y0) / rows
    r, c = np.nonzero(cut)
    cells = box(x0 + c * px, y0 + r * py, x0 + (c + 1) * px, y0 + (r + 1) * py)
    return cells_to_holes(cells, line_mm=p.line_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm)


def generate(params: AutomataParams) -> Pattern:
    """Build the automaton pattern; raises ``ValueError`` if the contest rules cannot be met.

    A random start whose holes leave the material fraction outside ``COVERAGE_RANGE`` (a soup that
    died out on a small sheet) is redrawn from derived seeds up to ``MAX_ATTEMPTS`` times.
    """
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    low, high = COVERAGE_RANGE[0] + COVERAGE_MARGIN, COVERAGE_RANGE[1] - COVERAGE_MARGIN
    attempts = MAX_ATTEMPTS if p.rule in SOUP_DENSITY or p.rule in TURMITES or p.rule in GRID_RULES else 1
    for attempt in range(attempts):
        cut = cut_cells(p, attempt)
        holes = _holes(p, cut, inner)
        material = 1 - shapely.area([ShapelyPolygon(h) for h in holes]).sum() / inner.area
        if low <= material <= high:
            break
    else:
        raise ValueError(
            f"rule {p.rule!r} leaves {material:.1%} of the inner area as material after {attempts} start(s)"
            f" (allowed {low:.0%}-{high:.0%}); use a larger sheet, a different seed or a smaller cell_mm"
        )
    rows, cols = cut.shape
    meta: dict[str, object] = {
        "rule": p.rule,
        "cell_mm": round(p.cell_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "attempt": attempt,
        "rows": rows,
        "cols": cols,
        "cut_cells": int(cut.sum()),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "automata", meta)
