import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.spec import FRAME_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate
from decor_plate.voronoi import VoronoiParams, generate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANTS = [
    VoronoiParams(**SMALL),
    VoronoiParams(**SMALL, relax=0, seed=3),
    VoronoiParams(**SMALL, cell_mm=7.0, line_mm=1.5, corner_mm=0.0),
    VoronoiParams(**SMALL, cell_mm=15.0, line_mm=3.0, corner_mm=3.0, relax=4),
    VoronoiParams(**SMALL, style="graded"),
    VoronoiParams(**SMALL, style="delaunay", relax=0, seed=2),
    VoronoiParams(**SMALL, style="crackle", cell_mm=8.0, seed=4),
]
NEW_STYLES = ["graded", "delaunay", "crackle"]


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def rect(x0: float, y0: float, x1: float, y1: float) -> tuple[tuple[float, float], ...]:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


@pytest.mark.parametrize("params", VARIANTS)
def test_polygons_are_frame_and_inner_rect_and_holes_stay_inside(params: VoronoiParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    pattern = generate(params)
    assert pattern.polygons == (
        rect(0.0, 0.0, w, f),
        rect(0.0, h - f, w, h),
        rect(0.0, f, f, h - f),
        rect(w - f, f, w, h - f),
        rect(f, f, w - f, h - f),
    )
    assert pattern.holes
    allowed = shapely.box(f, f, w - f, h - f).buffer(-params.line_mm / 2 + TOL, join_style="mitre")
    assert shapely.covers(allowed, hole_geoms(pattern)).all()


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_valid_and_separated_by_line_width(params: VoronoiParams) -> None:
    holes = hole_geoms(generate(params))
    assert shapely.is_valid(holes).all()
    tree = shapely.STRtree(holes)
    left, right = tree.query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_at_least_min_gap_wide(params: VoronoiParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(generate(params)):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area


def test_same_seed_is_deterministic_and_seed_changes_layout() -> None:
    a = generate(VoronoiParams(**SMALL, seed=5))
    assert a.holes == generate(VoronoiParams(**SMALL, seed=5)).holes
    assert a.holes != generate(VoronoiParams(**SMALL, seed=6)).holes


def test_relaxation_evens_out_cell_areas() -> None:
    def area_cv(relax: int) -> float:
        areas = np.concatenate(
            [shapely.area(hole_geoms(generate(VoronoiParams(**SMALL, relax=relax, seed=s)))) for s in range(3)]
        )
        return float(areas.std() / areas.mean())

    assert area_cv(4) < area_cv(0)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"cell_mm": 3.0}, "cell_mm >= "),
        ({"relax": -1}, "relax"),
        ({"cell_mm": 0.0}, "cell_mm must be > 0"),
        ({"corner_mm": -1.0}, "corner_mm"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(VoronoiParams(**{**SMALL, **override}))


def test_default_sheet_smoke() -> None:
    pattern = generate(VoronoiParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "voronoi")
    assert pattern.meta == {
        "style": "classic",
        "cells": len(pattern.holes),
        "cell_mm": 10.0,
        "line_mm": 2.0,
        "corner_mm": 1.5,
        "relax": 2,
        "seed": 0,
    }
    assert len(pattern.holes) > 0.9 * round((SHEET_WIDTH_MM - 2 * FRAME_MM) / 10) * round((SHEET_HEIGHT_MM - 2 * FRAME_MM) / 10)
    holes = hole_geoms(pattern)
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=2.0 - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("style", NEW_STYLES)
def test_style_passes_contest_validation(style: str) -> None:
    pattern = generate(VoronoiParams(style=style, **SMALL))
    assert pattern.meta["style"] == style
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_graded_cells_grow_from_centre_to_corners() -> None:
    pattern = generate(VoronoiParams(style="graded"))
    holes = hole_geoms(pattern)
    centres = shapely.get_coordinates(shapely.centroid(holes))
    reach = np.hypot(centres[:, 0] - SHEET_WIDTH_MM / 2, centres[:, 1] - SHEET_HEIGHT_MM / 2)
    areas = shapely.area(holes)
    assert areas[reach > 100].mean() > 3 * areas[reach < 40].mean()
    assert np.corrcoef(reach, areas)[0, 1] > 0.7


def test_delaunay_holes_are_triangles_tiling_up_to_the_frame() -> None:
    params = VoronoiParams(style="delaunay")
    pattern = generate(params)

    def straight_sides(hole: tuple[tuple[float, float], ...]) -> int:
        ring = np.array(hole)
        return int((np.hypot(*(np.roll(ring, -1, axis=0) - ring).T) > 0.5).sum())

    assert max(straight_sides(h) for h in pattern.holes) == 3
    f, half = FRAME_MM, params.line_mm / 2
    x0, y0, x1, y1 = shapely.union_all(hole_geoms(pattern)).bounds
    assert np.allclose([x0, y0, SHEET_WIDTH_MM - x1, SHEET_HEIGHT_MM - y1], f + half, atol=0.01)


def test_crackle_plates_are_split_by_double_width_major_cracks() -> None:
    params = VoronoiParams(style="crackle")
    holes = hole_geoms(generate(params))
    plates = shapely.get_parts(shapely.union_all(shapely.buffer(holes, params.line_mm / 2 + TOL)))
    assert 10 < len(plates) < len(holes) / 5
    hole_idx, plate_idx = shapely.STRtree(plates).query(shapely.point_on_surface(holes), predicate="intersects")
    assert np.array_equal(hole_idx, np.arange(len(holes)))
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=2 * params.line_mm - TOL)
    assert np.array_equal(plate_idx[left], plate_idx[right])
