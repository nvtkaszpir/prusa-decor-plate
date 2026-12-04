import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.herringbone import HerringboneParams, _chevron, _double_planks, _planks, _rotate, _versailles, generate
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


@pytest.mark.parametrize("layout", [_chevron, _double_planks, _versailles])
@pytest.mark.parametrize(("width", "length"), [(7.0, 21.0), (5.0, 15.0), (3.3, 13.2)])
def test_style_layouts_tile_window_exactly(layout, width: float, length: float) -> None:
    window = shapely.box(-2 * length, -2 * length, 2 * length, 2 * length)
    pieces = shapely.intersection(layout(width, length, (0.0, 0.0), 3 * length), window)
    assert shapely.union_all(pieces).area == pytest.approx(window.area, rel=1e-6)
    assert shapely.area(pieces).sum() == pytest.approx(window.area, rel=1e-6)


@pytest.mark.parametrize("ratio", [2, 3, 5])
def test_chevron_columns_mirror_and_ends_meet_on_centre_line(ratio: int) -> None:
    width, length = 5.0, ratio * 5.0
    column = length / np.sqrt(2)
    planks = _rotate(_chevron(width, length, (0.0, 0.0), 4 * length), 45.0, (0.0, 0.0))  # classic: vertical centre lines
    assert np.allclose(shapely.area(planks), width * length)
    slopes: dict[int, set[float]] = {0: set(), 1: set()}
    ends: dict[int, set[float]] = {0: set(), 1: set()}
    for plank in planks:
        pts = shapely.get_coordinates(plank)[:-1]
        x0 = pts[:, 0].min()
        k = round(x0 / column)
        if k not in (0, 1) or abs(pts[:, 1].mean()) > 2 * length:
            continue
        assert np.allclose(np.sort(np.unique(np.round(pts[:, 0], 6))), [k * column, (k + 1) * column])
        left, right = pts[np.isclose(pts[:, 0], x0)], pts[~np.isclose(pts[:, 0], x0)]
        slopes[k].add(round((right[:, 1].mean() - left[:, 1].mean()) / column, 6))
        ends[k].update(np.round((right if k == 0 else left)[:, 1], 6).tolist())
    assert slopes[0] == {1.0} and slopes[1] == {-1.0}
    inside = {y for y in ends[0] & ends[1] if abs(y) < length}
    assert inside and {y for y in ends[0] ^ ends[1] if abs(y) < length} == set()


def test_double_planks_pair_along_full_long_edge() -> None:
    width, length = 5.0, 20.0
    planks = _double_planks(width, length, (0.0, 0.0), 2 * length)
    assert np.allclose(shapely.area(planks), width * length)
    tree = shapely.STRtree(planks)
    left, right = tree.query(planks, predicate="touches")
    shared = shapely.length(shapely.intersection(planks[left], planks[right]))
    full = np.isclose(shared, length)
    assert np.array_equal(np.bincount(left[full], minlength=len(planks)), np.ones(len(planks)))


def test_versailles_panel_centre_has_crossing_block_and_diamond_fields() -> None:
    params = HerringboneParams(**SMALL, style="versailles", angle="0", corner_mm=0.0, min_gap_mm=0.0)
    holes = hole_geoms(params)
    width, length, line = params.plank_width_mm, params.ratio * params.plank_width_mm, params.line_mm
    centre = shapely.Point(params.width_mm / 2, params.height_mm / 2)
    block = holes[shapely.contains(holes, centre)]
    assert len(block) == 1
    assert block[0].area == pytest.approx((width - line) ** 2, rel=1e-2)
    assert np.ptp(shapely.get_coordinates(block[0]), axis=0) == pytest.approx([(width - line) * np.sqrt(2)] * 2, rel=1e-2)
    fields = holes[np.isclose(shapely.area(holes), (length - width - line) ** 2, rtol=1e-2)]
    assert len(fields) == 4
    assert shapely.distance(fields, centre) == pytest.approx([(width + line) / np.sqrt(2)] * 4, rel=1e-2)


@pytest.mark.parametrize("style", ["herringbone", "chevron", "double", "versailles"])
@pytest.mark.parametrize("angle", ["0", "45"])
def test_holes_are_valid_inside_and_separated_by_line(angle: str, style: str) -> None:
    params = HerringboneParams(**SMALL, angle=angle, style=style)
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
        "style": "herringbone",
        "planks": len(pattern.holes),
    }


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (HerringboneParams(ratio=1), "ratio must be >= 2"),
        (HerringboneParams(line_mm=1.0), "min_feature.*line_mm >="),
        (HerringboneParams(plank_width_mm=3.0), "too narrow.*plank_width_mm >="),
        (HerringboneParams(corner_mm=-1.0), "corner_mm must be >= 0"),
        (HerringboneParams(style="double", ratio=2), "ratio must be >= 3 for the double style"),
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


@pytest.mark.parametrize("style", ["chevron", "double", "versailles"])
def test_style_small_sheet_validates(style: str) -> None:
    params = HerringboneParams(style=style, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, **SMALL)
    assert report.ok, str(report)
