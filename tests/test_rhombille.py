import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import Point, box

from decor_plate.rhombille import RhombilleParams, cube_faces, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SHADES = ["none", "top", "left", "right", "sides", "tumbling"]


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


def test_shade_keeps_faces_per_cube_black() -> None:
    n_none = len(generate(RhombilleParams(**SMALL)).holes)
    for shade, kept in (("top", 2 / 3), ("left", 2 / 3), ("right", 2 / 3), ("sides", 1 / 3), ("tumbling", 2 / 3)):
        n = len(generate(RhombilleParams(**SMALL, shade=shade)).holes)
        assert n / n_none == pytest.approx(kept, abs=0.08), shade


def _white(params: RhombilleParams, x: float, y: float) -> bool:
    return shapely.union_all(hole_geoms(params)).contains(Point(x, y))


@pytest.mark.parametrize(
    ("shade", "white"),
    [
        ("right", {"top": True, "left": True, "right": False}),
        ("sides", {"top": True, "left": False, "right": False}),
    ],
)
def test_shaded_faces_of_centre_cube(shade: str, white: dict[str, bool]) -> None:
    params = RhombilleParams(**SMALL, shade=shade)
    faces = cube_faces(SMALL["width_mm"] / 2, SMALL["height_mm"] / 2, params.cube_mm)
    for face, rhomb in faces.items():
        c = rhomb.centroid
        assert _white(params, c.x, c.y) == white[face], face


def test_tumbling_alternates_upright_and_inverted_rows() -> None:
    params = RhombilleParams(**SMALL, shade="tumbling")
    cube, cx, cy = params.cube_mm, SMALL["width_mm"] / 2, SMALL["height_mm"] / 2
    h, r = cube / 2, cube / math.sqrt(3)
    upright = cube_faces(cx, cy, cube)
    inverted = cube_faces(cx + h, cy + cube * math.sqrt(3) / 2, cube, inverted=True)
    assert set(inverted) == {"bottom", "left", "right"}
    # the upper-left region of a hexagon is the shaded top face when upright, an open left face when inverted
    assert not _white(params, cx - h / 2, cy - r / 2)
    assert _white(params, inverted["left"].centroid.x, inverted["left"].centroid.y)
    assert _white(params, inverted["right"].centroid.x, inverted["right"].centroid.y)
    assert not _white(params, inverted["bottom"].centroid.x, inverted["bottom"].centroid.y)
    assert all(_white(params, f.centroid.x, f.centroid.y) for k, f in upright.items() if k != "top")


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


@pytest.mark.parametrize("shade", SHADES[1:])
def test_shaded_pattern_passes_validation(shade: str) -> None:
    report = validate(rasterize(generate(RhombilleParams(**SMALL, shade=shade)), 200), 200, **SMALL)
    assert report.ok, str(report)
