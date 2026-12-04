from functools import cache

import numpy as np
import pytest
import shapely
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.physarum import (
    FOOD_VEINS,
    RING_FOODS,
    PhysarumParams,
    _connect,
    _food,
    _grid,
    _thin,
    _trace,
    generate,
)
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE, validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
MID = {"width_mm": 140.0, "height_mm": 120.0}
STYLES = ("network", "foraging", "ring_food", "dense_mesh")

VARIANTS = [
    *(PhysarumParams(**SMALL, style=style) for style in STYLES),
    PhysarumParams(**SMALL, style="network", vein_mm=2.5, seed=3),
    PhysarumParams(**SMALL, style="dense_mesh", agents=2000, steps=200),
    PhysarumParams(**MID, style="foraging", seed=1),
]


@cache
def generated(params: PhysarumParams) -> Pattern:
    return generate(params)


def hole_geoms(params: PhysarumParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def material(params: PhysarumParams) -> shapely.Geometry:
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    return inner.difference(shapely.union_all(hole_geoms(params)))


def mean_vein_width(params: PhysarumParams) -> float:
    """Twice the inner material area over the black/white boundary length (frame edges excluded)."""
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    edge = shapely.length(shapely.difference(shapely.boundary(hole_geoms(params)), inner.exterior.buffer(TOL))).sum()
    return 2 * material(params).area / edge


def food_mm(params: PhysarumParams) -> np.ndarray:
    """Food positions (x, y) in mm, as drawn: the centre of each food cell."""
    grid = _grid(params)
    food = _food(params, grid, np.random.default_rng(params.seed))
    x0 = y0 = params.frame_mm
    cell = np.array([(params.width_mm - 2 * x0) / grid[1], (params.height_mm - 2 * y0) / grid[0]])
    return np.array([x0, y0]) + (np.floor(food[:, ::-1]) + 0.5) * cell


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simply_connected_and_inside_the_frame(params: PhysarumParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_separated_by_min_feature(params: PhysarumParams) -> None:
    holes = hole_geoms(params)
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_at_least_min_gap_wide(params: PhysarumParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(params):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area


@pytest.mark.parametrize("style", ["network", "dense_mesh"])
@pytest.mark.parametrize("vein_mm", [1.8, 2.4])
def test_vein_width_follows_vein_mm(style: str, vein_mm: float) -> None:
    width = mean_vein_width(PhysarumParams(**MID, style=style, vein_mm=vein_mm))
    assert vein_mm <= width <= 1.4 * vein_mm


def test_network_is_a_reticulated_web_of_cells() -> None:
    params = PhysarumParams(**MID, style="network")
    pattern = generated(params)
    assert pattern.meta["foods"] == 0
    assert len(pattern.holes) >= 8
    low, high = COVERAGE_RANGE
    assert low + 0.03 < material(params).area / inner_box(**MID, frame_mm=5.0).area < 0.3


def test_dense_mesh_has_many_more_smaller_cells_than_network() -> None:
    network = generated(PhysarumParams(**MID, style="network"))
    dense = generated(PhysarumParams(**MID, style="dense_mesh"))
    assert dense.meta["foods"] == 0
    assert len(dense.holes) > 2 * len(network.holes)
    assert dense.meta["agents"] > network.meta["agents"]


@pytest.mark.parametrize("style", ["foraging", "ring_food"])
def test_food_sources_are_solid_nodes(style: str) -> None:
    params = PhysarumParams(**MID, style=style)
    foods = food_mm(params)
    assert len(foods) == generated(params).meta["foods"] >= 8
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    nodes = shapely.buffer(shapely.points(foods), 0.9 * FOOD_VEINS * params.vein_mm / 2).tolist()
    assert shapely.covers(material(params), shapely.intersection(nodes, inner)).all()


def test_foraging_has_few_agents_and_ring_food_comes_in_rings() -> None:
    foraging = generated(PhysarumParams(**MID, style="foraging"))
    rings = generated(PhysarumParams(**MID, style="ring_food"))
    network = generated(PhysarumParams(**MID, style="network"))
    assert foraging.meta["agents"] < network.meta["agents"]
    assert rings.meta["foods"] % RING_FOODS == 0
    centred = food_mm(PhysarumParams(**MID, style="ring_food")).reshape(-1, RING_FOODS, 2)
    radii = np.linalg.norm(centred - centred.mean(axis=1, keepdims=True), axis=2)
    whole = np.ptp(centred, axis=1).max(axis=1) < 0.5 * MID["width_mm"]  # rings not split by the periodic wrap
    assert whole.any()
    assert np.allclose(radii[whole], radii[whole][:, :1], atol=1.0)  # food cells round to the grid


def test_styles_differ() -> None:
    patterns = [generated(PhysarumParams(**SMALL, style=style)) for style in STYLES]
    assert len({p.holes for p in patterns}) == len(STYLES)


def test_thinning_gives_a_one_pixel_connected_line() -> None:
    mask = np.zeros((30, 80), bool)
    mask[10:19, 5:75] = True
    skeleton = _thin(mask)
    assert skeleton.sum() > 50
    assert ndimage.label(skeleton, np.ones((3, 3)))[1] == 1
    blocks = skeleton[:-1, :-1] & skeleton[1:, :-1] & skeleton[:-1, 1:] & skeleton[1:, 1:]
    assert not blocks.any()


def test_trace_splits_at_junctions_and_prunes_short_spurs() -> None:
    skeleton = np.zeros((60, 60), bool)
    skeleton[30, 5:55] = True  # long bar
    skeleton[5:30, 30] = True  # long branch up from the middle
    skeleton[31:34, 12] = True  # short spur down
    chains = _trace(skeleton, np.zeros_like(skeleton), spur_px=6, gap_px=0)
    assert sorted(len(c) for c in chains) == [8, 19, 25, 26]  # bar split at both junctions + branch; no spur
    spur = np.ravel_multi_index((np.arange(31, 34), np.full(3, 12)), skeleton.shape)
    assert not np.isin(spur, np.concatenate(chains)).any()


def test_trace_closes_small_breaks() -> None:
    skeleton = np.zeros((40, 80), bool)
    skeleton[20, 2:38] = True
    skeleton[20, 42:78] = True
    chains = _trace(skeleton, np.zeros_like(skeleton), spur_px=5, gap_px=6)
    links = [c for c in chains if len(c) == 2]
    assert links
    ends = {int(i) for c in links for i in c}
    assert np.ravel_multi_index((20, 37), skeleton.shape) in ends


def test_black_islands_are_bridged_to_the_frame() -> None:
    frame = shapely.box(0, 0, 50, 50).difference(shapely.box(5, 5, 45, 45))
    island = shapely.Point(25, 25).buffer(4)
    speck = shapely.Point(12, 38).buffer(0.8)
    joined = _connect(shapely.union_all([frame, island, speck]), shapely.MultiPoint(), 0.9, 5.0)
    parts = shapely.get_parts(joined)
    assert len(parts) == 2  # the speck is left alone (cut out with its hole)
    assert any(p.buffer(TOL).covers(island) and p.buffer(TOL).covers(frame) for p in parts)


def test_meta_reports_effective_parameters() -> None:
    params = VARIANTS[0]
    pattern = generated(params)
    meta = pattern.meta
    assert pattern.name == "physarum"
    assert meta["holes"] == len(pattern.holes)
    assert {k: meta[k] for k in ("style", "vein_mm", "steps", "seed", "foods", "sensor_angle", "rotate_angle")} == {
        "style": "network",
        "vein_mm": 1.8,
        "steps": 400,
        "seed": 0,
        "foods": 0,
        "sensor_angle": 22.5,
        "rotate_angle": 67.5,
    }
    grid = _grid(params)
    assert meta["agents"] == round(0.25 * grid[0] * grid[1])
    cell = meta["cell_mm"]
    assert isinstance(cell, float) and 0.55 < cell < 0.65
    assert generated(VARIANTS[5]).meta["agents"] == 2000


def test_same_seed_is_deterministic_and_seed_changes_layout() -> None:
    a = generate(PhysarumParams(**SMALL, style="foraging", seed=5))
    assert a.holes == generate(PhysarumParams(**SMALL, style="foraging", seed=5)).holes
    assert a.holes != generate(PhysarumParams(**SMALL, style="foraging", seed=6)).holes


@pytest.mark.parametrize("style", STYLES)
def test_seed_sweep_is_valid_or_raises(style: str) -> None:
    for seed in range(1, 5):
        params = PhysarumParams(**SMALL, style=style, seed=seed)
        try:
            pattern = generate(params)
        except ValueError:
            continue
        report = validate(rasterize(pattern, 200), 200, width_mm=SMALL["width_mm"], height_mm=SMALL["height_mm"])
        assert report.ok, f"seed {seed}: {report}"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"vein_mm": 1.2}, "vein_mm >= 1.5"),
        ({"vein_mm": 6.0}, "vein_mm <= 3.7"),
        ({"agents": -1}, "agents"),
        ({"agents": 10**7}, "agents"),
        ({"agents": 1}, "more agents"),
        ({"steps": 10}, "50 to 5000"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(PhysarumParams(**{**SMALL, **override}))


@pytest.mark.parametrize("style", STYLES)
def test_small_sheet_style_passes_validation(style: str) -> None:
    pattern = generated(PhysarumParams(**SMALL, style=style))
    report = validate(rasterize(pattern, 200), 200, width_mm=SMALL["width_mm"], height_mm=SMALL["height_mm"])
    assert report.ok, str(report)


def test_default_sheet_passes_validation() -> None:
    pattern = generate(PhysarumParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


def test_veins_crossing_the_edge_run_into_the_frame() -> None:
    # At 254 x 241 mm a vein cut by the frame used to stop short and meet it on a sub-minimum neck.
    report = validate_vector(generate(PhysarumParams(width_mm=254.0, height_mm=241.0)))
    assert report.ok, str(report)
