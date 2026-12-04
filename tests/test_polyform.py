import math
from typing import get_args

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import cells_to_holes, fillet_radius
from decor_plate.polyform import (
    CORNER_MM,
    UNITS,
    PolyformParams,
    Tiling,
    Unit,
    generate,
    min_unit_mm,
    placement,
    tiles,
    unit_partitions,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

H = math.sqrt(3) / 2
UNIT = 7.0
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
WINDOW = (3.0, -7.0, 61.0, 40.0)
TILINGS = list(get_args(Tiling))
SQUARE_TILINGS = [t for t in TILINGS if UNITS[t].grid == "square"]
TRANSLATION_ONLY = ["pentomino_p", "pentomino_y", "polyiamond_v", "polyhex_bee"]


def _hexagon(cx: float, cy: float) -> ShapelyPolygon:
    r = 1 / math.sqrt(3)
    return ShapelyPolygon([(cx + r * math.cos(a), cy + r * math.sin(a)) for a in np.radians(30 + 60 * np.arange(6))])


REFERENCE: dict[str, ShapelyPolygon] = {
    "pentomino_p": ShapelyPolygon([(0, 0), (2, 0), (2, 2), (1, 2), (1, 3), (0, 3)]),
    "pentomino_y": ShapelyPolygon([(0, 0), (4, 0), (4, 1), (2, 1), (2, 2), (1, 2), (1, 1), (0, 1)]),
    "tetromino_t_brick": ShapelyPolygon([(0, 0), (3, 0), (3, 1), (2, 1), (2, 2), (1, 2), (1, 1), (0, 1)]),
    "hexomino_mix": ShapelyPolygon([(0, 0), (2, 0), (2, -1), (3, -1), (3, 0), (4, 0), (4, 2), (3, 2), (3, 1), (0, 1)]),
    "sphinx_free": ShapelyPolygon([(0, 0), (3, 0), (2.5, H), (1.5, H), (1, 2 * H)]),
    "polyiamond_v": ShapelyPolygon([(0, 0), (1, -2 * H), (1.5, -H), (1, 0), (1.5, H), (1, 2 * H)]),
    "polyhex_bee": shapely.simplify(
        shapely.union_all([_hexagon(0, 0), _hexagon(1, 0), _hexagon(0.5, H), _hexagon(0.5, -H)], grid_size=1e-9), 1e-9
    ),
    "domino_herring": shapely.box(0, 0, 2, 1),
}
"""The polyforms drawn from their textbook outlines in unit coordinates, independently of the module."""


def window_pieces(tiling: str, seed: int | None = None) -> list[ShapelyPolygon]:
    if seed is None:
        return list(tiles(tiling, UNIT, WINDOW, origin=(20.0, 10.0)))
    matrix, phase = placement(tiling, seed)
    origin = tuple(np.array([20.0, 10.0]) + UNIT * (matrix @ phase))
    return list(tiles(tiling, UNIT, WINDOW, origin=origin, matrix=matrix))


def edge_angle_sequence(tile: ShapelyPolygon) -> list[float]:
    ring = np.asarray(tile.exterior.coords[:-1])
    if not shapely.Polygon(ring).exterior.is_ccw:
        ring = ring[::-1]
    into = ring - np.roll(ring, 1, axis=0)
    out = np.roll(into, -1, axis=0)
    lengths = np.hypot(*into.T)
    turns = np.degrees(np.arctan2(into[:, 0] * out[:, 1] - into[:, 1] * out[:, 0], np.einsum("ij,ij->i", into, out)))
    return [round(float(v), 4) for pair in zip(lengths, turns) for v in pair]


def congruence_class(tile: ShapelyPolygon, *, reflections: bool = True) -> tuple[float, ...]:
    """Edge lengths and signed turning angles around the ring, canonical under rotation (and reflection)."""
    seq = edge_angle_sequence(tile)
    variants = [seq]
    if reflections:
        mirrored = edge_angle_sequence(shapely.Polygon([(-x, y) for x, y in tile.exterior.coords]))
        variants.append(mirrored)
    return min(tuple(s[k:] + s[:k]) for s in variants for k in range(0, len(s), 2))


def orientation(tile: ShapelyPolygon) -> tuple[tuple[float, float], ...]:
    """The piece's vertex set up to translation."""
    ring = np.asarray(tile.exterior.coords[:-1])
    ring = ring - ring.min(axis=0)
    return tuple(sorted((round(float(x), 4), round(float(y), 4)) for x, y in ring))


def piece_map(unit: Unit, reach: int = 40) -> dict[tuple[int, int], tuple[int, int, int]]:
    """Square cell -> (lattice m, lattice n, piece index) over a patch around the origin."""
    a, b, c = unit.lattice
    owner: dict[tuple[int, int], tuple[int, int, int]] = {}
    for n in range(-reach, reach):
        for m in range(-3 * reach, 3 * reach):
            for p, cells in enumerate(unit.pieces):
                for i, j, _ in cells:
                    owner[(i + m * a + n * b, j + n * c)] = (m, n, p)
    return owner


def has_fourfold_centre(unit: Unit) -> bool:
    """True if a quarter turn about some cell corner or cell centre maps the square tiling onto itself."""
    owner = piece_map(unit)
    a, _, c = unit.lattice
    core = [(i, j) for i in range(-8, 9) for j in range(-8, 9)]
    for x2 in range(2 * a + 1):
        for y2 in range(2 * c + 1):
            cx, cy = x2 / 2, y2 / 2

            def turn(cell: tuple[int, int], cx: float = cx, cy: float = cy) -> tuple[int, int]:
                x, y = cell[0] + 0.5 - cx, cell[1] + 0.5 - cy
                return (math.floor(cx - y), math.floor(cy + x))

            if all(
                (owner[u] == owner[v]) == (owner[turn(u)] == owner[turn(v)])
                for u in core
                for v in ((u[0] + 1, u[1]), (u[0], u[1] + 1))
            ):
                return True
    return False


@pytest.mark.parametrize("tiling", TILINGS)
def test_pieces_partition_the_translation_unit(tiling: str) -> None:
    assert unit_partitions(UNITS[tiling])


def test_partition_check_rejects_overlap_and_gap() -> None:
    unit = UNITS["domino_herring"]
    shifted = ((1, 1, 0), (2, 1, 0))  # the lying domino moved up a row: overlaps one class, leaves another empty
    assert not unit_partitions(Unit(unit.grid, unit.polyform, (unit.pieces[0], shifted), unit.lattice))
    assert not unit_partitions(Unit(unit.grid, unit.polyform, unit.pieces[:1], unit.lattice))


@pytest.mark.parametrize("tiling", TILINGS)
def test_every_piece_is_congruent_to_the_polyform(tiling: str) -> None:
    reference = shapely.affinity.scale(REFERENCE[tiling], UNIT, UNIT, origin=(0, 0))
    found = window_pieces(tiling)
    assert len(found) >= 15
    expected = congruence_class(reference)
    for piece in found:
        assert piece.is_valid
        assert len(piece.interiors) == 0
        assert piece.area == pytest.approx(reference.area)
        assert congruence_class(piece) == expected


@pytest.mark.parametrize("tiling", TRANSLATION_ONLY)
def test_translation_tilings_use_one_orientation(tiling: str) -> None:
    assert len({orientation(piece) for piece in window_pieces(tiling)}) == 1


@pytest.mark.parametrize("tiling", ["sphinx_free", "hexomino_mix"])
def test_free_tilings_use_both_mirror_images(tiling: str) -> None:
    chiral = {congruence_class(piece, reflections=False) for piece in window_pieces(tiling)}
    assert len(chiral) == 2


@pytest.mark.parametrize("seed", [None, 0, 3, 11])
@pytest.mark.parametrize("tiling", TILINGS)
def test_tiles_cover_window_exactly(tiling: str, seed: int | None) -> None:
    window = shapely.box(*WINDOW)
    clipped = [piece.intersection(window) for piece in window_pieces(tiling, seed)]
    assert shapely.union_all(clipped).area == pytest.approx(window.area)
    assert sum(c.area for c in clipped) == pytest.approx(window.area)


@pytest.mark.parametrize("tiling", SQUARE_TILINGS)
def test_no_fourfold_pinwheel(tiling: str) -> None:
    assert not has_fourfold_centre(UNITS[tiling])


def test_fourfold_detector_finds_square_tetromino_grid() -> None:
    blocks = Unit("square", "O tetromino", (((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)),), (2, 0, 2))
    assert has_fourfold_centre(blocks)


@pytest.mark.parametrize("unit_mm", ["min", UNIT])
@pytest.mark.parametrize("tiling", TILINGS)
def test_full_piece_becomes_one_hole(tiling: str, unit_mm: object) -> None:
    params = PolyformParams(tiling=tiling)
    size = min_unit_mm(params) if unit_mm == "min" else UNIT
    pieces = list(tiles(tiling, size, (-0.1, -0.1, 0.1, 0.1)))
    holes = cells_to_holes(
        pieces, line_mm=params.line_mm, radius_mm=fillet_radius(CORNER_MM, params.min_gap_mm), min_feature_mm=1.5
    )
    assert len(holes) == len(pieces)


@pytest.mark.parametrize("tiling", TILINGS)
def test_tiling_passes_validation(tiling: str) -> None:
    pattern = generate(PolyformParams(tiling=tiling, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("seed", range(1, 7))
def test_seed_sweep_passes_validation(seed: int) -> None:
    tiling = TILINGS[seed % len(TILINGS)]
    pattern = generate(PolyformParams(tiling=tiling, seed=seed, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_seed_is_deterministic_and_changes_layout() -> None:
    first = generate(PolyformParams(seed=5, **SMALL)).holes
    assert generate(PolyformParams(seed=5, **SMALL)).holes == first
    assert len({generate(PolyformParams(seed=s, **SMALL)).holes for s in range(4)}) == 4


def test_default_pattern_passes_validation() -> None:
    params = PolyformParams()
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)


@pytest.mark.parametrize(
    "overrides",
    [
        {"line_mm": 1.0},
        {"unit_mm": 3.0},
        {"tiling": "sphinx_free", "unit_mm": 5.0},
        {"tiling": "polyiamond_v", "unit_mm": 5.0},
        {"unit_mm": 60.0},
        {"tiling": "pentomino_p", "unit_mm": 50.0, "line_mm": 1.5},
        {"tiling": "decomino"},
    ],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        generate(PolyformParams(**overrides))


def test_square_cells_allow_smaller_unit_than_triangles() -> None:
    assert generate(PolyformParams(tiling="domino_herring", unit_mm=5.0, **SMALL)).holes


def test_meta_reports_effective_params() -> None:
    pattern = generate(PolyformParams(tiling="sphinx_free", seed=2, **SMALL))
    assert pattern.name == "polyform"
    assert pattern.meta == {
        "tiling": "sphinx_free",
        "polyform": "sphinx hexiamond",
        "unit_mm": 7.0,
        "line_mm": 1.8,
        "seed": 2,
        "holes": len(pattern.holes),
    }
