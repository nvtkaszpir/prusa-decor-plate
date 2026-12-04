import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.citymap import (
    CANAL,
    CLOVERLEAF,
    EIXAMPLE_CHAMFER,
    EIXAMPLE_PLAZA,
    GRID_ASPECT,
    HIGHWAY_MEDIAN,
    HUB_BLOCKS,
    LENFANT_CIRCLE,
    ORGANIC_FOUNTAIN,
    PARK_CELL,
    CitymapParams,
    _hubs,
    generate,
)
from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.validate import validate

PLANS = ["grid", "radial", "medieval", "suburban", "canals", "eixample", "diagonal", "organic", "highway", "blocks_parks"]


def holes(params: CitymapParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(params).holes]


def neighbour_distances(hs: list[ShapelyPolygon], within: float) -> np.ndarray:
    geoms = np.array(hs, dtype=object)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=within)
    keep = left < right
    return shapely.distance(geoms[left[keep]], geoms[right[keep]])


def solidity(h: ShapelyPolygon) -> float:
    return h.area / h.convex_hull.area


def circularity(h: ShapelyPolygon) -> float:
    return 4 * math.pi * h.area / h.length**2


def round_radii(hs: list[ShapelyPolygon], least_circularity: float = 0.97) -> np.ndarray:
    """Radii of the round holes (circle centres, loops, fountains)."""
    return np.array([math.sqrt(h.area / math.pi) for h in hs if circularity(h) >= least_circularity])


def slant(h: ShapelyPolygon) -> float:
    (ax, ay), (bx, by) = list(h.minimum_rotated_rectangle.exterior.coords)[:2]
    return math.degrees(math.atan2(by - ay, bx - ax)) % 90


@pytest.mark.parametrize("plan", PLANS)
def test_plan_passes_validation(plan: str) -> None:
    params = CitymapParams(plan=plan, width_mm=80.0, height_mm=60.0)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(CitymapParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("plan", PLANS)
def test_blocks_are_at_least_a_min_feature_apart(plan: str) -> None:
    assert neighbour_distances(holes(CitymapParams(plan=plan, street_mm=1.6)), 3.0).min() >= 1.5 - 0.01


@pytest.mark.parametrize("plan", ["grid", "medieval", "canals", "eixample", "diagonal", "organic", "highway", "blocks_parks"])
def test_crossing_streets_keep_their_width(plan: str) -> None:
    assert neighbour_distances(holes(CitymapParams(plan=plan, street_mm=2.5)), 5.0).min() >= 2.5 - 0.01


def test_grid_blocks_are_long_rectangles_cut_by_diagonals() -> None:
    p = CitymapParams()
    hs = holes(p)
    rectangles = [h for h in hs if h.area >= 0.97 * shapely.box(*h.bounds).area]
    assert len(rectangles) >= 0.4 * len(hs)
    aspects = [(x1 - x0) / (y1 - y0) for x0, y0, x1, y1 in (h.bounds for h in rectangles)]
    assert np.median(aspects) == pytest.approx((GRID_ASPECT * p.block_mm - 4.0) / (p.block_mm - p.street_mm), rel=0.25)
    slanted = [h for h in hs if h.area < 0.9 * shapely.box(*h.bounds).area]
    assert len(slanted) >= 10


def test_radial_hubs_tile_the_sheet_with_roundabouts_and_rings() -> None:
    p = CitymapParams(plan="radial", seed=2)
    hs = holes(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    hubs = [Point(h) for h in _hubs(inner, HUB_BLOCKS * p.block_mm, np.random.default_rng(p.seed))]
    visible = [h for h in hubs if inner.buffer(-p.block_mm).contains(h)]
    assert len(visible) >= 4
    tree = shapely.STRtree(hs)
    for hub in visible:
        assert len(tree.query(hub, predicate="intersects")) == 0, "roundabout is solid street"
        # the innermost ring band is split by the radial avenues into several blocks around the hub
        assert len(tree.query(hub.buffer(1.3 * p.block_mm).exterior, predicate="intersects")) >= 5
    curved = [h for h in hs if solidity(h) < 0.99]
    assert len(curved) >= 0.3 * len(hs)


def test_medieval_blocks_are_irregular_and_block_sized() -> None:
    p = CitymapParams(plan="medieval")
    hs = holes(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    assert 0.5 < len(hs) / (inner.area / p.block_mm**2) < 2.0

    def tilt(h: ShapelyPolygon) -> float:
        (ax, ay), (bx, by) = list(h.minimum_rotated_rectangle.exterior.coords)[:2]
        return math.degrees(math.atan2(by - ay, bx - ax)) % 90

    tilted = [h for h in hs if 5 < tilt(h) < 85]
    assert len(tilted) >= 0.5 * len(hs)


def test_suburban_blocks_wrap_cul_de_sacs() -> None:
    p = CitymapParams(plan="suburban")
    hs = holes(p)
    assert len(hs) < len(holes(CitymapParams(plan="grid")))
    # a block wrapped around dead-end streets is far from convex
    assert sum(solidity(h) < 0.8 for h in hs) >= 5


def test_canals_are_wide_bands_between_streets() -> None:
    p = CitymapParams(plan="canals")
    d = neighbour_distances(holes(p), CANAL * p.street_mm + 1.0)
    streets = np.count_nonzero(np.abs(d - p.street_mm) < 0.1)
    canals = np.count_nonzero(np.abs(d - CANAL * p.street_mm) < 0.1)
    assert streets >= 20
    assert canals >= 20


@pytest.mark.parametrize("seed", range(3))
def test_eixample_blocks_are_chamfered_squares_with_a_round_plaza(seed: int) -> None:
    p = CitymapParams(plan="eixample", seed=seed)
    hs = holes(p)
    side = p.block_mm - p.street_mm
    squares = [h for h in hs if all(abs(d - side) < 0.6 for d in (h.bounds[2] - h.bounds[0], h.bounds[3] - h.bounds[1]))]
    assert len(squares) >= 0.35 * len(hs)
    chamfer = EIXAMPLE_CHAMFER * p.block_mm
    fills = []
    for h in squares:
        # an octagon: each bounding-box corner is cut off by the chamfer, far more than a rounded corner would be
        x0, y0, x1, y1 = h.bounds
        assert min(Point(x, y).distance(h) for x in (x0, x1) for y in (y0, y1)) > 0.5 * chamfer
        fills.append(h.area / shapely.box(*h.bounds).area)
    assert np.median(fills) == pytest.approx(1 - 2 * chamfer**2 / side**2, abs=0.01)
    # the diagonal avenues cut slanted blocks, and they cross at a round plaza with a white centre
    assert sum(h.area < 0.85 * shapely.box(*h.bounds).area for h in hs) >= 10
    plaza = EIXAMPLE_PLAZA * p.block_mm - 0.75 * p.street_mm
    assert np.count_nonzero(np.abs(round_radii(hs) - plaza) < 0.1) == 1


def test_diagonal_avenues_run_between_circles() -> None:
    p = CitymapParams(plan="diagonal")
    hs = holes(p)
    centre = LENFANT_CIRCLE * p.block_mm - 0.75 * p.street_mm
    circles = [h for h in hs if circularity(h) >= 0.97 and abs(math.sqrt(h.area / math.pi) - centre) < 0.2]
    assert len(circles) >= 4
    tree = shapely.STRtree(hs)
    for circle in circles:
        # every circle sits on a crossing with grid streets and diagonal avenues fanning out: many small blocks
        around = tree.query(circle.centroid.buffer(centre + 2.5 * p.street_mm).exterior, predicate="intersects")
        assert len(around) >= 6
    assert sum(h.area < 0.9 * shapely.box(*h.bounds).area for h in hs) >= 30


def test_organic_cells_are_irregular_with_a_fountain_plaza() -> None:
    p = CitymapParams(plan="organic")
    hs = holes(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    assert 0.5 < len(hs) / (inner.area / p.block_mm**2) < 1.5
    assert sum(5 < slant(h) < 85 for h in hs) >= 0.5 * len(hs)
    # bowed lanes: most blocks have many boundary vertices, unlike straight-cut polygons
    assert np.median([len(h.exterior.coords) for h in hs]) > 40
    assert np.count_nonzero(np.abs(round_radii(hs) - ORGANIC_FOUNTAIN * p.block_mm) < 0.1) >= 1


@pytest.mark.parametrize("seed", range(3))
def test_highway_has_cloverleaf_loops_and_median_strips(seed: int) -> None:
    p = CitymapParams(plan="highway", seed=seed)
    hs = holes(p)
    loop = CLOVERLEAF * p.block_mm - p.street_mm / 2
    assert np.count_nonzero(np.abs(round_radii(hs) - loop) < 0.2) >= 4

    def sides(h: ShapelyPolygon) -> list[float]:
        corners = np.array(h.minimum_rotated_rectangle.exterior.coords)
        return sorted(np.hypot(*np.diff(corners, axis=0)[:2].T))

    medians = [h for h in hs if abs(sides(h)[0] - HIGHWAY_MEDIAN * p.street_mm) < 0.3 and sides(h)[1] > 5 * sides(h)[0]]
    assert len(medians) >= 8
    # the crossings are solid: no specks left between the loops and the highways
    assert min(h.area for h in hs) > 4.0


@pytest.mark.parametrize("seed", range(3))
def test_blocks_parks_have_courtyards_and_parks(seed: int) -> None:
    p = CitymapParams(plan="blocks_parks", seed=seed)
    hs = holes(p)
    cell = PARK_CELL * p.block_mm**2
    blocks = [h for h in hs if h.area < cell]
    parks = [h for h in hs if h.area > 1.5 * cell]
    assert len(parks) >= 3
    # a courtyard with its passage turns the white block into a U wrapped around black
    assert sum(solidity(h) < 0.8 for h in blocks) >= 0.3 * len(blocks)


@pytest.mark.parametrize("plan", PLANS)
def test_plans_are_deterministic_and_seeded(plan: str) -> None:
    a = generate(CitymapParams(plan=plan, seed=3))
    assert a == generate(CitymapParams(plan=plan, seed=3))
    assert a.holes != generate(CitymapParams(plan=plan, seed=4)).holes


@pytest.mark.parametrize("plan", PLANS)
@pytest.mark.parametrize("seed", range(4))
def test_seed_sweep(plan: str, seed: int) -> None:
    params = CitymapParams(plan=plan, block_mm=12.0, seed=seed, width_mm=80.0, height_mm=60.0)
    try:
        pattern = generate(params)
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"street_mm": 1.0}, "street_mm"),
        ({"block_mm": 6.0}, "too small"),
        ({"block_mm": 30.0, "width_mm": 80.0, "height_mm": 60.0}, "too large"),
        ({"plan": "suburban", "block_mm": 90.0, "street_mm": 1.5}, "streets"),
        ({"plan": "highway", "block_mm": 90.0, "street_mm": 1.5}, "streets"),
        ({"plan": "diagonal", "block_mm": 90.0, "street_mm": 1.5}, "streets"),
        ({"plan": "eixample", "street_mm": 1.2}, "street_mm"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(CitymapParams(**overrides))


def test_meta_reports_effective_params() -> None:
    meta = generate(CitymapParams(plan="canals", block_mm=20.0)).meta
    assert meta["plan"] == "canals"
    assert meta["block_mm"] == 20.0
    assert meta["street_mm"] == 2.0
    assert meta["seed"] == 0
