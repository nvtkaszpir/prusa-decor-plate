import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box

from decor_plate.rhombille import RhombilleParams, cube_faces, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SHADES = ["none", "top", "left"]


def hole_geoms(params: RhombilleParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def _angles(rhomb: ShapelyPolygon) -> list[float]:
    pts = np.array(rhomb.exterior.coords[:-1])
    out = []
    for k in range(len(pts)):
        a, b = pts[k - 1] - pts[k], pts[(k + 1) % len(pts)] - pts[k]
        out.append(math.degrees(math.acos(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))))
    return out


def test_rhombs_tile_window_with_60_120_angles() -> None:
    cube = 10.0
    pitch, row = cube, cube * math.sqrt(3) / 2
    rhombs = [
        r
        for j in range(-4, 5)
        for i in range(-4, 5)
        for r in cube_faces(i * pitch + (pitch / 2 if j % 2 else 0.0), j * row, cube).values()
    ]
    for r in rhombs:
        assert sorted(round(a) for a in _angles(r)) == [60, 60, 120, 120]
    window = box(-15, -15, 15, 15)
    clipped = [r.intersection(window) for r in rhombs]
    assert sum(c.area for c in clipped) == pytest.approx(window.area, rel=1e-9)
    assert shapely.union_all(clipped).symmetric_difference(window).area < 1e-6


def test_shade_keeps_one_face_per_cube_black() -> None:
    n_none = len(generate(RhombilleParams(**SMALL)).holes)
    for shade in ("top", "left"):
        n = len(generate(RhombilleParams(**SMALL, shade=shade)).holes)
        assert n / n_none == pytest.approx(2 / 3, abs=0.08)


@pytest.mark.parametrize("shade", SHADES)
def test_holes_are_separated_by_line_width(shade: str) -> None:
    params = RhombilleParams(**SMALL, shade=shade)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("overrides", [{"line_mm": 1.0}, {"corner_mm": -0.5}, {"cube_mm": 6.0}])
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate(RhombilleParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(RhombilleParams(**SMALL, shade="top"))
    assert pattern.name == "rhombille"
    assert pattern.meta == {"cube_mm": 16.0, "line_mm": 2.0, "corner_mm": 1.0, "shade": "top", "rhombs": len(pattern.holes)}


def test_default_pattern_passes_validation() -> None:
    p = RhombilleParams()
    report = validate(rasterize(generate(p), 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("shade", ["top", "left"])
def test_shaded_pattern_passes_validation(shade: str) -> None:
    report = validate(rasterize(generate(RhombilleParams(**SMALL, shade=shade)), 200), 200, **SMALL)
    assert report.ok, str(report)
