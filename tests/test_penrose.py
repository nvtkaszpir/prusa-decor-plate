import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.penrose import PHI, PenroseParams, generate, tile
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def interior_angles(ring: np.ndarray) -> np.ndarray:
    """Degrees at each vertex of a convex ``(N, 2)`` ring given without its closing point."""
    prev = np.roll(ring, 1, axis=0) - ring
    nxt = np.roll(ring, -1, axis=0) - ring
    cos = (prev * nxt).sum(axis=1) / (np.linalg.norm(prev, axis=1) * np.linalg.norm(nxt, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def test_rhombs_have_exact_edges_and_only_penrose_angles() -> None:
    params = PenroseParams(**SMALL)
    thick, rhombs = tile(params)
    for is_thick, rhomb in zip(thick, rhombs, strict=True):
        ring = shapely.get_coordinates(rhomb)[:-1]
        assert np.allclose(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1), params.edge_mm)
        angles = sorted(np.round(interior_angles(ring)).astype(int).tolist())
        assert angles == ([72, 72, 108, 108] if is_thick else [36, 36, 144, 144])


def test_rhombs_tile_the_inner_rectangle_without_overlap() -> None:
    params = PenroseParams(**SMALL)
    inner = shapely.box(5.0, 5.0, 75.0, 55.0)
    _, rhombs = tile(params)
    assert shapely.union_all(rhombs).buffer(TOL).covers(inner)
    assert shapely.area(shapely.intersection(rhombs, inner)).sum() == pytest.approx(inner.area, rel=1e-6)


def test_thick_to_thin_ratio_is_near_golden() -> None:
    thick, rhombs = tile(PenroseParams())
    inside = shapely.within(shapely.centroid(rhombs), shapely.box(5.0, 5.0, 249.0, 246.0))
    assert abs(np.count_nonzero(thick & inside) / np.count_nonzero(~thick & inside) - PHI) < 0.15


def test_holes_stay_inside_and_are_separated_by_line_width() -> None:
    params = PenroseParams(**SMALL, edge_mm=10.0, line_mm=1.5, corner_mm=0.5)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert len(holes) > 0
    assert shapely.is_valid(holes).all()
    assert shapely.covers(shapely.box(5.0, 5.0, 75.0, 55.0).buffer(-params.line_mm / 2 + TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


def test_meta_reports_fitted_params_and_rhomb_counts() -> None:
    pattern = generate(PenroseParams(**SMALL))
    meta = pattern.meta
    assert pattern.name == "penrose"
    assert {k: meta[k] for k in ("edge_mm", "line_mm", "corner_mm")} == {"edge_mm": 12.0, "line_mm": 2.0, "corner_mm": 1.0}
    assert meta["thick"] > 0 and meta["thin"] > 0
    assert len(pattern.holes) <= meta["thick"] + meta["thin"]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"edge_mm": 5.0}, "edge_mm >= "),
        ({"edge_mm": 0.0}, "edge_mm must be > 0"),
        ({"line_mm": 1.0}, "min_feature"),
        ({"corner_mm": -1.0}, "corner_mm"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(PenroseParams(**{**SMALL, **override}))


def test_default_pattern_passes_contest_validation() -> None:
    report = validate(rasterize(generate(PenroseParams()), 200), 200)
    assert report.ok, str(report)
