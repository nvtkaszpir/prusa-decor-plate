import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.herringbone import HerringboneParams, _planks, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def hole_geoms(params: HerringboneParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


@pytest.mark.parametrize(("width", "length"), [(7.0, 21.0), (5.0, 10.0), (3.3, 13.2)])
def test_planks_tile_window_exactly(width: float, length: float) -> None:
    window = shapely.box(-2 * length, -2 * length, 2 * length, 2 * length)
    planks = _planks(width, length, (0.0, 0.0), 3 * length)
    pieces = shapely.intersection(planks, window)
    union_area = shapely.union_all(pieces).area
    assert union_area == pytest.approx(window.area, rel=1e-6)
    assert shapely.area(pieces).sum() == pytest.approx(window.area, rel=1e-6)
    assert np.allclose(shapely.area(planks), width * length)


@pytest.mark.parametrize("angle", ["0", "45"])
def test_holes_are_valid_inside_and_separated_by_line(angle: str) -> None:
    params = HerringboneParams(**SMALL, angle=angle)
    holes = hole_geoms(params)
    assert len(holes) > 10
    assert shapely.is_valid(holes).all()
    f = params.frame_mm
    allowed = shapely.box(f, f, params.width_mm - f, params.height_mm - f).buffer(-params.line_mm / 2 + TOL)
    assert shapely.covers(allowed, holes).all()
    tree = shapely.STRtree(holes)
    left, right = tree.query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


def test_unrotated_full_planks_are_axis_aligned_with_plank_size() -> None:
    params = HerringboneParams(**SMALL, angle="0", corner_mm=0.0, min_gap_mm=0.0)
    holes = hole_geoms(params)
    full = params.plank_width_mm - params.line_mm
    sizes = {tuple(sorted(np.round(np.ptp(shapely.get_coordinates(h), axis=0), 3))) for h in holes}
    assert (round(full, 3), round(params.ratio * params.plank_width_mm - params.line_mm, 3)) in sizes


def test_meta() -> None:
    pattern = generate(HerringboneParams(**SMALL, plank_width_mm=6.0, ratio=4))
    assert pattern.name == "herringbone"
    assert pattern.meta == {
        "plank_width_mm": 6.0,
        "plank_length_mm": 24.0,
        "line_mm": 1.8,
        "corner_mm": 0.8,
        "angle": "45",
        "planks": len(pattern.holes),
    }


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (HerringboneParams(ratio=1), "ratio must be >= 2"),
        (HerringboneParams(line_mm=1.0), "min_feature.*line_mm >="),
        (HerringboneParams(plank_width_mm=3.0), "too narrow.*plank_width_mm >="),
        (HerringboneParams(corner_mm=-1.0), "corner_mm must be >= 0"),
        (HerringboneParams(width_mm=10.0), "leaves no inner area"),
    ],
)
def test_infeasible_params_raise(params: HerringboneParams, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(params)


@pytest.mark.parametrize("angle", ["0", "45"])
def test_default_sheet_validates(angle: str) -> None:
    report = validate(rasterize(generate(HerringboneParams(angle=angle)), 200), 200)
    assert report.ok, str(report)
