import math
import re

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.breezeblock import BreezeblockParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
CENTRE = (40.0, 30.0)
BLOCKS = ["circle_square", "flower", "diamond", "wave", "star_cross", "ellipse_quad"]
OPENINGS = {"circle_square": 5, "flower": 8, "diamond": 12, "wave": 3, "star_cross": 5, "ellipse_quad": 4}


def hole_geoms(params: BreezeblockParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def in_block(holes: np.ndarray, params: BreezeblockParams, cx: float, cy: float) -> np.ndarray:
    """Holes whose centroid lies in the block centred at ``(cx, cy)``."""
    half = params.block_mm / 2
    return holes[shapely.contains(box(cx - half, cy - half, cx + half, cy + half), shapely.centroid(holes))]


def central_block(params: BreezeblockParams) -> tuple[np.ndarray, np.ndarray]:
    holes = hole_geoms(params)
    return holes, in_block(holes, params, *CENTRE)


def reach(hole: ShapelyPolygon, deg: float, length: float) -> float:
    """Distance from the hole's centroid to its boundary along the ``deg`` ray."""
    c = hole.centroid
    a = math.radians(deg)
    ray = LineString([(c.x, c.y), (c.x + length * math.cos(a), c.y + length * math.sin(a))])
    return c.distance(ray.intersection(hole.exterior))


def axis_angle_deg(hole: ShapelyPolygon) -> float:
    """Direction of the long side of the minimum rotated rectangle, in [0, 180)."""
    pts = list(hole.minimum_rotated_rectangle.exterior.coords)[:3]
    sides = [(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]), (pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])]
    dx, dy = max(sides, key=lambda s: math.hypot(*s))
    return math.degrees(math.atan2(dy, dx)) % 180


def aspect(hole: ShapelyPolygon) -> float:
    pts = list(hole.minimum_rotated_rectangle.exterior.coords)[:3]
    a, b = math.dist(pts[0], pts[1]), math.dist(pts[1], pts[2])
    return max(a, b) / min(a, b)


@pytest.mark.parametrize("block", BLOCKS)
def test_block_passes_validation(block: str) -> None:
    pattern = generate(BreezeblockParams(block=block, **SMALL))
    assert pattern.meta["block"] == block
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(BreezeblockParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("block", BLOCKS)
def test_thin_web_and_wide_mortar_pass_validation(block: str) -> None:
    params = BreezeblockParams(block=block, web_mm=1.5, block_mm=45.0, mortar_mm=6.0, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("block", BLOCKS)
def test_openings_keep_web_inside_blocks_and_mortar_between_them(block: str) -> None:
    params = BreezeblockParams(block=block, mortar_mm=3.0, **SMALL)
    holes, central = central_block(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.web_mm - TOL)
    assert np.array_equal(left, right)
    # openings stay web_mm off the block edge, so the next block's openings are two webs and the mortar away
    half = params.block_mm / 2 - params.web_mm + TOL
    assert shapely.contains(box(CENTRE[0] - half, CENTRE[1] - half, CENTRE[0] + half, CENTRE[1] + half), central).all()
    others = holes[~np.isin(holes, central)]
    assert shapely.distance(shapely.union_all(central), others).min() >= 2 * params.web_mm + params.mortar_mm - TOL


@pytest.mark.parametrize("block", BLOCKS)
def test_whole_block_has_all_openings_repeated_on_the_grid(block: str) -> None:
    params = BreezeblockParams(block=block, block_mm=24.0, mortar_mm=1.5, width_mm=120.0, height_mm=60.0)
    holes = hole_geoms(params)
    centre = in_block(holes, params, 60.0, 30.0)
    assert len(centre) == OPENINGS[block]
    pitch = params.block_mm + params.mortar_mm
    neighbour = shapely.union_all(in_block(holes, params, 60.0 + pitch, 30.0))
    moved = shapely.affinity.translate(shapely.union_all(centre), pitch, 0.0)
    assert moved.symmetric_difference(neighbour).area < 0.01 * moved.area


@pytest.mark.parametrize("block", BLOCKS)
def test_pattern_is_symmetric_about_centre(block: str) -> None:
    holes = shapely.union_all(hole_geoms(BreezeblockParams(block=block, **SMALL)))
    turned = shapely.affinity.rotate(holes, 180, origin=CENTRE)
    assert holes.symmetric_difference(turned).area < 0.01 * holes.area


def test_circle_square_is_a_round_opening_inscribed_in_the_web() -> None:
    params = BreezeblockParams(block="circle_square", **SMALL)
    _, central = central_block(params)
    circle = max(central, key=lambda h: h.area)
    radius = params.block_mm / 2 - params.web_mm
    assert circle.hausdorff_distance(Point(CENTRE).buffer(radius)) < 0.1
    # the four corner openings sit on the diagonals
    for corner in central:
        if corner is not circle:
            c = corner.centroid
            assert abs(abs(c.x - CENTRE[0]) - abs(c.y - CENTRE[1])) < TOL


def test_flower_petals_point_along_the_axes() -> None:
    params = BreezeblockParams(block="flower", **SMALL)
    _, central = central_block(params)
    on_axis = [h for h in central if min(abs(h.centroid.x - CENTRE[0]), abs(h.centroid.y - CENTRE[1])) < TOL]
    assert len(on_axis) == 4
    for petal in on_axis:
        c = petal.centroid
        x0, y0, x1, y1 = petal.bounds
        along, across = (x1 - x0, y1 - y0) if abs(c.y - CENTRE[1]) < TOL else (y1 - y0, x1 - x0)
        assert along > 2.0 * across
        assert 0.3 * params.block_mm / 2 < math.dist((c.x, c.y), CENTRE) < 0.7 * params.block_mm / 2


def test_diamond_lattice_has_four_whole_rhombi_round_the_centre() -> None:
    params = BreezeblockParams(block="diamond", **SMALL)
    _, central = central_block(params)
    h = (params.block_mm - params.web_mm) / 2
    whole = sorted(central, key=lambda g: -g.area)[:4]
    expected = [(CENTRE[0] + dx, CENTRE[1] + dy) for dx, dy in [(h / 2, 0), (-h / 2, 0), (0, h / 2), (0, -h / 2)]]
    assert sorted((round(g.centroid.x, 2), round(g.centroid.y, 2)) for g in whole) == sorted(
        (round(x, 2), round(y, 2)) for x, y in expected
    )
    for diamond in whole:
        # a rhombus standing on a corner: equal reach left/right/up/down, much less towards the corners
        tips = [reach(diamond, deg, h) for deg in (0, 90, 180, 270)]
        sides = [reach(diamond, deg, h) for deg in (45, 135, 225, 315)]
        assert max(tips) - min(tips) < 0.05
        assert min(tips) > 1.2 * max(sides)


def test_wave_slots_span_the_block_and_undulate() -> None:
    params = BreezeblockParams(block="wave", **SMALL)
    _, central = central_block(params)
    inner_width = params.block_mm - 2 * params.web_mm
    for slot in central:
        x0, _, x1, _ = slot.bounds
        assert x1 - x0 > 0.9 * inner_width
        assert slot.area < 0.85 * slot.convex_hull.area
    middle = min(central, key=lambda g: abs(g.centroid.y - CENTRE[1]))
    quarter = inner_width / 4

    def mid_y(x: float) -> float:
        cut = middle.intersection(LineString([(x, 0), (x, 60)]))
        return (cut.bounds[1] + cut.bounds[3]) / 2

    # one sine period: the slot rises on one side of the block centre and falls on the other
    assert mid_y(CENTRE[0] - quarter) - CENTRE[1] == pytest.approx(CENTRE[1] - mid_y(CENTRE[0] + quarter), abs=0.05)
    assert abs(mid_y(CENTRE[0] + quarter) - CENTRE[1]) > 0.1 * params.block_mm


def test_star_cross_has_an_eight_point_star() -> None:
    params = BreezeblockParams(block="star_cross", **SMALL)
    _, central = central_block(params)
    star = max(central, key=lambda g: g.area)
    assert star.centroid.distance(Point(CENTRE)) < TOL
    tips = [reach(star, 45 * k, params.block_mm) for k in range(8)]
    notches = [reach(star, 22.5 + 45 * k, params.block_mm) for k in range(8)]
    assert max(tips) - min(tips) < 0.05
    assert min(tips) > 1.3 * max(notches)


def test_ellipse_quad_has_four_ellipses_on_the_diagonals() -> None:
    params = BreezeblockParams(block="ellipse_quad", **SMALL)
    _, central = central_block(params)
    for ellipse in central:
        c = ellipse.centroid
        dx, dy = c.x - CENTRE[0], c.y - CENTRE[1]
        assert abs(abs(dx) - abs(dy)) < TOL
        along = 45.0 if dx * dy > 0 else 135.0
        assert abs(axis_angle_deg(ellipse) - along) < 1.0
        assert aspect(ellipse) > 1.5
        # smooth and convex, unlike a rounded polygon
        assert ellipse.area > 0.99 * ellipse.convex_hull.area


@pytest.mark.parametrize(
    "overrides",
    [{"web_mm": 1.0}, {"mortar_mm": -1.0}, {"block_mm": 4.0}, {"block_mm": 13.0, "mortar_mm": 40.0, "block": "ellipse_quad"}],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        generate(BreezeblockParams(**SMALL, **overrides))


@pytest.mark.parametrize("block", BLOCKS)
def test_too_small_block_suggests_a_working_size(block: str) -> None:
    with pytest.raises(ValueError, match="too small") as error:
        generate(BreezeblockParams(block=block, block_mm=10.0, **SMALL))
    suggested = float(re.search(r"block_mm >= ([\d.]+)", str(error.value)).group(1))
    params = BreezeblockParams(block=block, block_mm=suggested, **SMALL)
    assert len(in_block(hole_geoms(params), params, *CENTRE)) == OPENINGS[block]
    with pytest.raises(ValueError, match="too small"):
        generate(BreezeblockParams(block=block, block_mm=suggested - 1.0, **SMALL))


def test_meta_reports_effective_params() -> None:
    pattern = generate(BreezeblockParams(block="wave", **SMALL))
    assert pattern.name == "breezeblock"
    assert pattern.meta == {
        "block": "wave",
        "block_mm": 30.0,
        "mortar_mm": 2.0,
        "web_mm": 2.0,
        "holes": len(pattern.holes),
    }
