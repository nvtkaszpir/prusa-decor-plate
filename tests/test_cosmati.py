import math
from typing import get_args

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.cosmati import (
    QUINCUNX_BORDER,
    QUINCUNX_TILE,
    RING_BAND,
    RING_OVERLAP,
    RING_RADIUS,
    SAWTOOTH,
    SIERPINSKI_SIDE,
    CosmatiParams,
    Panel,
    generate,
    pieces,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
PANELS = list(get_args(Panel))
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SMALL_UNIT = {
    "sierpinski_bands": 24.0,
    "quincunx_grid": 24.0,
    "hexagon_star": 30.0,
    "triangle_field": 30.0,
    "guilloche_roundels": 30.0,
}
"""Units that repeat across the 50 mm short side of the small sheet's inner area."""
CENTRE = (100.0, 80.0)
UNIT = 40.0


def small(panel: str, **overrides: object) -> CosmatiParams:
    return CosmatiParams(panel=panel, unit_mm=SMALL_UNIT[panel], **SMALL, **overrides)


def hole_geoms(params: CosmatiParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def cut_union(panel: str, window: tuple[float, float, float, float], **kwargs: bool) -> shapely.Geometry:
    return shapely.union_all([g for g, cut in pieces(panel, UNIT, CENTRE, window, **kwargs) if cut])


def piece_at(stones: list[tuple[ShapelyPolygon, bool]], x: float, y: float) -> int:
    (index,) = [i for i, (g, _) in enumerate(stones) if g.contains(Point(x, y))]
    return index


@pytest.mark.parametrize("panel", PANELS)
def test_pieces_partition_window_exactly(panel: str) -> None:
    window = (31.0, 17.0, 187.0, 151.0)
    stones = pieces(panel, UNIT, CENTRE, window)
    area = shapely.box(*window).area
    assert {cut for _, cut in stones} == {True, False}
    assert sum(g.area for g, _ in stones) == pytest.approx(area, rel=1e-6)
    assert shapely.union_all([g for g, _ in stones]).area == pytest.approx(area, rel=1e-6)
    assert all(not g.interiors for g, cut in stones if cut)  # cut stones never wrap a black island


@pytest.mark.parametrize("deep", [True, False])
def test_sierpinski_smallest_triangles_follow_depth(deep: bool) -> None:
    side = SIERPINSKI_SIDE * UNIT / (8 if deep else 4)
    window = (CENTRE[0] - 90, CENTRE[1] - 70, CENTRE[0] + 90, CENTRE[1] + 70)
    triangles = [g for g, cut in pieces("sierpinski_bands", UNIT, CENTRE, window, deep=deep)
                 if cut and len(g.exterior.coords) == 4 and shapely.box(*window).buffer(-1).contains(g)]
    assert min(g.area for g in triangles) == pytest.approx(side * side * math.sqrt(3) / 4)


def test_quincunx_has_square_symmetry_about_a_tile_corner() -> None:
    half = QUINCUNX_TILE * UNIT  # one whole tile on each side of the corner on the centre
    window = (CENTRE[0] - half, CENTRE[1] - half, CENTRE[0] + half, CENTRE[1] + half)
    cut = cut_union("quincunx_grid", window)
    for moved in (shapely.affinity.rotate(cut, 90, origin=CENTRE), shapely.affinity.scale(cut, -1, 1, origin=CENTRE)):
        assert cut.symmetric_difference(moved).area < 1e-3 * cut.area


def test_quincunx_centre_is_a_border_crossing_not_a_roundel() -> None:
    pattern = generate(CosmatiParams())
    centre = Point(pattern.width_mm / 2, pattern.height_mm / 2)
    (hole,) = [ShapelyPolygon(h) for h in pattern.holes if ShapelyPolygon(h).contains(centre)]
    assert hole.area < (QUINCUNX_BORDER * QUINCUNX_TILE * UNIT) ** 2


def test_hexagon_star_has_sixfold_symmetry_about_a_star() -> None:
    t = UNIT / 3
    star = (CENTRE[0] - math.sqrt(3) * t, CENTRE[1] - t)  # the hexagon between stars sits on the centre
    window = (star[0] - 70, star[1] - 70, star[0] + 70, star[1] + 70)
    clip = ShapelyPolygon([(star[0] + 60 * math.cos(k * math.pi / 3), star[1] + 60 * math.sin(k * math.pi / 3))
                           for k in range(6)])  # a regular hexagon: a polygonal disc would break the symmetry
    cut = cut_union("hexagon_star", window).intersection(clip)
    rotated = shapely.affinity.rotate(cut, 60, origin=star)
    assert cut.symmetric_difference(rotated).area < 1e-3 * cut.area


@pytest.mark.parametrize(("row", "fraction"), [(0, (3 / 4 + 1) / 2), (1, (1 + 6 / 9) / 2)])
def test_triangle_rows_alternate_subdivisions(row: int, fraction: float) -> None:
    h = UNIT * math.sqrt(3) / 2
    window = (CENTRE[0], CENTRE[1] + row * h, CENTRE[0] + 3 * UNIT, CENTRE[1] + (row + 1) * h)
    assert cut_union("triangle_field", window).area == pytest.approx(fraction * shapely.box(*window).area)


def test_guilloche_rings_pass_over_at_the_top_and_under_at_the_bottom() -> None:
    r, w, b = RING_RADIUS * UNIT, RING_BAND * UNIT, SAWTOOTH * UNIT
    d = 2 * r - RING_OVERLAP * w
    mid = r - w / 2  # band centre line
    cx, ry = CENTRE[0], CENTRE[1] + b / 2 + r  # ring 0 of chain row 0
    stones = pieces("guilloche_roundels", UNIT, CENTRE, (cx - 80, ry - 40, cx + 120, ry + 40))
    lift = math.sqrt(mid**2 - (d / 2) ** 2)
    top, bottom = piece_at(stones, cx + d / 2, ry - lift), piece_at(stones, cx + d / 2, ry + lift)
    assert stones[top][1] and stones[bottom][1]
    assert top == piece_at(stones, cx, ry - mid)  # ring 0 runs through the top crossing ...
    assert bottom == piece_at(stones, cx + d, ry + mid)  # ... and ring 1 through the bottom one
    assert piece_at(stones, cx, ry - mid) != piece_at(stones, cx, ry + mid)  # each band is interrupted


@pytest.mark.parametrize("panel", PANELS)
def test_holes_are_separated_by_line_width(panel: str) -> None:
    params = small(panel)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("panel", PANELS)
def test_generate_is_deterministic(panel: str) -> None:
    assert generate(small(panel)).holes == generate(small(panel)).holes


@pytest.mark.parametrize(
    "overrides",
    [
        {"line_mm": 1.2},
        {"unit_mm": 15.0},
        {"unit_mm": 130.0},
        {"panel": "quincunx_grid", "unit_mm": 22.0},
        {"panel": "hexagon_star", "unit_mm": 30.0, "line_mm": 3.0},
    ],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="use"):
        generate(CosmatiParams(**overrides))


def test_small_sheet_rejects_a_single_centred_quincunx() -> None:
    with pytest.raises(ValueError, match="repeat"):
        generate(CosmatiParams(panel="quincunx_grid", **SMALL))


def test_meta_reports_effective_params() -> None:
    pattern = generate(small("triangle_field"))
    assert pattern.name == "cosmati"
    assert pattern.meta == {"panel": "triangle_field", "unit_mm": 30.0, "line_mm": 1.8, "holes": len(pattern.holes)}


def test_meta_reports_sierpinski_depths() -> None:
    assert generate(small("sierpinski_bands")).meta["depths"] == "2/2"
    assert generate(CosmatiParams(panel="sierpinski_bands")).meta["depths"] == "3/2"


@pytest.mark.parametrize("panel", PANELS)
def test_panel_passes_validation(panel: str) -> None:
    pattern = generate(small(panel))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    params = CosmatiParams()
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)
