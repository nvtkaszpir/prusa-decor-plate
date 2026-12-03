from collections.abc import Callable

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fractal import FractalParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
KINDS = ["carpet", "triangle", "vicsek"]


def hole_geoms(params: FractalParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


@pytest.mark.parametrize(
    ("kind", "per_motif"),
    [("carpet", lambda d: (8**d - 1) // 7), ("vicsek", lambda d: 5**d - 1)],
)
@pytest.mark.parametrize("depth", [1, 2])
def test_square_hole_counts_match_recursion(kind: str, per_motif: Callable[[int], int], depth: int) -> None:
    # 80 x 60 sheet, repeat 2: inner 70 x 50 mm holds one row of two 35 x 50 mm motifs
    pattern = generate(FractalParams(**SMALL, kind=kind, repeat=2, depth=depth))
    assert len(pattern.holes) == 2 * per_motif(depth)


@pytest.mark.parametrize("repeat", [1, 3])
def test_triangle_hole_counts_match_recursion(repeat: int) -> None:
    pattern = generate(FractalParams(kind="triangle", repeat=repeat))
    depth, per_tile = pattern.meta["depth"], (3 ** pattern.meta["depth"] - 1) // 2
    rows = 1 if repeat == 1 else 3  # rows of height closest to the equilateral one
    # each row: 2 * repeat - 1 whole triangles plus two clipped halves, which keep their intact holes
    # and may lose the one hole per level split by the inner edge
    full = rows * 2 * repeat * per_tile
    assert full - rows * depth <= len(pattern.holes) <= full + rows * depth


@pytest.mark.parametrize("kind", KINDS)
def test_holes_are_separated_by_line_width(kind: str) -> None:
    params = FractalParams(**SMALL, kind=kind)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("kind", KINDS)
def test_auto_depth_is_deepest_printable(kind: str) -> None:
    params = FractalParams(**SMALL, kind=kind)
    depth = generate(params).meta["depth"]
    assert depth >= 2
    assert generate(FractalParams(**SMALL, kind=kind, depth=depth)).holes == generate(params).holes
    with pytest.raises(ValueError, match=f"depth <= {depth}"):
        generate(FractalParams(**SMALL, kind=kind, depth=depth + 1))


def test_carpet_holes_shrink_by_three_per_level() -> None:
    params = FractalParams(**SMALL, depth=2)
    areas = np.sort(shapely.area(hole_geoms(params)))[::-1]
    big, small = areas[0], areas[1:]
    # inner 70 x 50 mm: centre cell 70/3 x 50/3, level-2 cells 70/9 x 50/9, each inset by line/2 per side
    assert big == pytest.approx((70 / 3 - 1.8) * (50 / 3 - 1.8), rel=0.01)
    assert small == pytest.approx(np.full(8, (70 / 9 - 1.8) * (50 / 9 - 1.8)), rel=0.04)  # minus rounded corners


@pytest.mark.parametrize(
    "overrides",
    [{"line_mm": 1.0}, {"corner_mm": -0.5}, {"repeat": 0}, {"repeat": 30}, {"depth": -1}, {"depth": 5}],
)
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate(FractalParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(FractalParams(**SMALL, kind="vicsek"))
    assert pattern.name == "fractal"
    assert pattern.meta == {
        "kind": "vicsek",
        "depth": 2,
        "repeat": 1,
        "line_mm": 1.8,
        "corner_mm": 0.6,
        "holes": len(pattern.holes),
    }


def test_default_pattern_passes_validation() -> None:
    params = FractalParams()
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)


@pytest.mark.parametrize("kind", ["triangle", "vicsek"])
def test_kind_passes_validation(kind: str) -> None:
    params = FractalParams(**SMALL, kind=kind)
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)
