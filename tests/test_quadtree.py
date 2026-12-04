import math
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.quadtree import PHI, QuadtreeParams, Split, _binary, _Cell, _golden, _quad, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SPLITS: tuple[str, ...] = get_args(Split)


def holes_of(params: QuadtreeParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def cells_of(params: QuadtreeParams) -> list[_Cell]:
    rng = np.random.default_rng(params.seed)
    if params.split in ("quad", "circle_quad"):
        return _quad(params, rng)
    if params.split == "golden":
        return _golden(params, rng)
    leaves, solid = _binary(params, rng)
    return leaves + solid


@pytest.mark.parametrize("split", SPLITS)
def test_small_pattern_validates(split: str) -> None:
    report = validate(rasterize(generate(QuadtreeParams(split=split, **SMALL)), 200), 200, **SMALL)  # type: ignore[arg-type]
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    report = validate(rasterize(generate(QuadtreeParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("size", [SMALL, {}])
def test_cells_tile_the_inner_area_exactly(split: str, size: dict[str, float]) -> None:
    params = QuadtreeParams(split=split, **size)  # type: ignore[arg-type]
    boxes = [shapely.box(c.x0, c.y0, c.x1, c.y1) for c in cells_of(params)]
    inner = (params.width_mm - 10.0) * (params.height_mm - 10.0)
    assert sum(b.area for b in boxes) == pytest.approx(inner)
    assert shapely.union_all(boxes).area == pytest.approx(inner)


@pytest.mark.parametrize("split", SPLITS)
def test_holes_are_inside_separated_by_lines_and_wide_enough(split: str) -> None:
    params = QuadtreeParams(split=split, **SMALL)  # type: ignore[arg-type]
    holes = holes_of(params)
    assert len(holes) >= 4
    assert shapely.is_valid(holes).all()
    allowed = shapely.box(5.0, 5.0, 75.0, 55.0).buffer(-params.line_mm / 2 + TOL, join_style="mitre")
    assert shapely.covers(allowed, holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)
    assert not shapely.is_empty(shapely.buffer(holes, -(params.min_gap_mm / 2 - TOL))).any()


@pytest.mark.parametrize("split", SPLITS)
def test_every_cell_keeps_a_hole_of_min_cell_minus_line(split: str) -> None:
    params = QuadtreeParams(split=split)  # type: ignore[arg-type]
    for cell in cells_of(params):
        hx0, hy0, hx1, hy1 = cell.hole()
        assert min(hx1 - hx0, hy1 - hy0) >= params.min_cell_mm - params.line_mm - TOL


def test_quad_root_grid_lines_are_twice_as_thick_as_deep_lines() -> None:
    cells = _quad(QuadtreeParams(split="quad"), np.random.default_rng(0))
    widths = {round(2 * h, 4) for c in cells for h in (c.hl, c.ht, c.hr, c.hb)}
    assert widths == {2.0, 2.5, 3.0, 4.0}  # frame side, deep cuts, first cut, root grid
    assert len({round(c.x1 - c.x0, 1) for c in cells}) >= 3  # several quadtree levels


def test_circle_quad_leaves_are_circles_in_quadtree_cells() -> None:
    params = QuadtreeParams(split="circle_quad")
    holes = holes_of(params)
    assert len(holes) == len(cells_of(params))
    for hole in holes:
        x0, y0, x1, y1 = hole.bounds
        assert x1 - x0 == pytest.approx(y1 - y0, abs=TOL)
        assert hole.area == pytest.approx(math.pi * ((x1 - x0) / 2) ** 2, rel=0.01)
        assert 4 * math.pi * hole.area / hole.length**2 > 0.99


def test_mondrian_cuts_snap_to_lattice_and_some_cells_stay_solid() -> None:
    params = QuadtreeParams(split="mondrian")
    lattice = params.min_cell_mm / 2
    leaves, solid = _binary(params, np.random.default_rng(0))
    for c in leaves + solid:
        for v, edge in ((c.x0, 5.0), (c.x1, 249.0), (c.y0, 5.0), (c.y1, 246.0)):
            assert v == pytest.approx(edge) or (v - 5.0) / lattice == pytest.approx(round((v - 5.0) / lattice))
    assert solid
    assert len({round(2 * h, 4) for c in leaves for h in (c.hl, c.hr, c.ht, c.hb)}) >= 3  # varied weights
    pattern = generate(params)
    assert pattern.meta["cells"] == len(leaves) + len(solid) > pattern.meta["holes"] == len(leaves)


def test_kd_random_alternates_axis_with_depth(monkeypatch: pytest.MonkeyPatch) -> None:
    params = QuadtreeParams(split="kd_random")
    cuts: list[tuple[int, int, float]] = []
    original = _Cell.cut

    def record(cell: _Cell, axis: int, s: float, w: float) -> tuple[_Cell, _Cell]:
        cuts.append((cell.depth, axis, cell.size))
        return original(cell, axis, s, w)

    monkeypatch.setattr(_Cell, "cut", record)
    _binary(params, np.random.default_rng(0))
    assert max(d for d, _, _ in cuts) >= 4
    # the inner area is wider than tall, so even depths cut vertically; only cells that must
    # split (longer than the maximum cell) may turn to the other axis
    assert all(axis == depth % 2 for depth, axis, size in cuts if size <= 8 * params.min_cell_mm)


def test_golden_tiles_whirl_by_the_golden_ratio() -> None:
    params = QuadtreeParams(split="golden", density=0.0)
    cells = _golden(params, np.random.default_rng(0))
    tile = [c for c in cells if c.x1 <= 5.0 + 244.0 / 3 + TOL and c.y1 <= 5.0 + 241.0 / 5 + TOL]
    sides = sorted((max(c.x1 - c.x0, c.y1 - c.y0) for c in tile), reverse=True)
    assert len(sides) >= 4
    for a, b in zip(sides[:3], sides[1:3]):
        assert a / b == pytest.approx(PHI, rel=0.1)
    # density 0: neighbouring tiles mirror each other
    first = next(c for c in cells if c.x0 == pytest.approx(5.0) and c.y0 == pytest.approx(5.0))
    mirror = next(c for c in cells if c.x1 == pytest.approx(5.0 + 2 * 244.0 / 3) and c.y0 == pytest.approx(5.0))
    assert first.x1 - first.x0 == pytest.approx(mirror.x1 - mirror.x0)


def test_deterministic_per_seed_and_splits_differ() -> None:
    a = generate(QuadtreeParams(**SMALL))
    assert a == generate(QuadtreeParams(**SMALL))
    assert a.holes != generate(QuadtreeParams(seed=1, **SMALL)).holes
    patterns = {generate(QuadtreeParams(split=s, **SMALL)).holes for s in SPLITS}  # type: ignore[arg-type]
    assert len(patterns) == len(SPLITS)


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("seed", range(1, 5))
def test_seed_sweep_is_valid_or_raises(split: str, seed: int) -> None:
    params = QuadtreeParams(split=split, seed=seed, density=0.3 * seed - 0.2 if seed > 1 else 0.0, **SMALL)  # type: ignore[arg-type]
    try:
        pattern = generate(params)
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"density": 1.5}, "density"),
        ({"min_cell_mm": 3.0}, "min_cell_mm >= 3.6"),
        ({"width_mm": 12.0, "height_mm": 12.0}, "material"),
        ({"width_mm": SHEET_WIDTH_MM, "height_mm": SHEET_HEIGHT_MM, "line_mm": 1.5, "min_cell_mm": 200.0}, "material"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(QuadtreeParams(**{**SMALL, **override}))  # type: ignore[arg-type]


def test_default_meta() -> None:
    pattern = generate(QuadtreeParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "quadtree")
    assert pattern.meta["split"] == "mondrian"
    assert pattern.meta["min_cell_mm"] == 6.0
    assert pattern.meta["holes"] == len(pattern.holes)
