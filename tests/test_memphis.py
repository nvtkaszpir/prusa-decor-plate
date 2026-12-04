import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box, notch_free
from decor_plate.memphis import MemphisParams, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ("confetti", "squiggles", "shapes", "terrazzo", "sprinkles")


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def solidity(holes: np.ndarray) -> np.ndarray:
    return shapely.area(holes) / shapely.area(shapely.convex_hull(holes))


def rect_sides(holes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(short, long) sides of each hole's minimum rotated rectangle."""
    sides = []
    for rect in shapely.minimum_rotated_rectangle(holes):
        xy = np.asarray(rect.exterior.coords)
        sides.append(sorted(np.hypot(*(xy[1:3] - xy[0:2]).T)))
    short, long = np.array(sides).T
    return short, long


def assert_valid(params: MemphisParams) -> None:
    report = validate(
        rasterize(generate(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
        min_feature_mm=params.min_feature_mm,
        min_gap_mm=params.min_gap_mm,
    )
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_style_validates(style: str) -> None:
    assert_valid(MemphisParams(style=style, **SMALL))


def test_default_validates_on_full_sheet() -> None:
    assert_valid(MemphisParams())


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_separate_simple_and_inside_inner_area(style: str) -> None:
    params = MemphisParams(style=style, **SMALL)
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_wide_and_wrap_no_thin_black_notch(style: str) -> None:
    params = MemphisParams(style=style, **SMALL)
    holes = hole_geoms(generate(params))
    assert notch_free(holes.tolist(), params.min_feature_mm) == list(range(holes.size))
    r = params.min_gap_mm / 2 - TOL
    opened = shapely.buffer(shapely.buffer(holes, -r), r, quad_segs=16)
    assert (shapely.area(opened) >= 0.99 * shapely.area(holes)).all()


@pytest.mark.parametrize("style", STYLES)
def test_white_fraction_reaches_target_density(style: str) -> None:
    params = MemphisParams(style=style, density=0.2, **SMALL)
    pattern = generate(params)
    holes = hole_geoms(pattern)
    inner_area = inner_box(params.width_mm, params.height_mm, params.frame_mm).area
    white = shapely.area(holes).sum() / inner_area
    assert pattern.meta["white_fraction"] == pytest.approx(white, abs=1e-3)
    assert 0.2 - 1e-3 <= white <= 0.2 + shapely.area(holes).max() / inner_area + 1e-3


def test_terrazzo_reaches_default_density() -> None:
    pattern = generate(MemphisParams(style="terrazzo", **SMALL))
    assert pattern.meta["white_fraction"] == pytest.approx(0.4, abs=0.02)


def test_confetti_pieces_are_small_convex_and_of_three_kinds() -> None:
    params = MemphisParams(style="confetti", **SMALL)
    holes = hole_geoms(generate(params))
    assert (solidity(holes) > 0.97).all()
    short, long = rect_sides(holes)
    assert long.max() <= 0.45 * params.scale_mm * 1.6 + TOL
    bars = long / short > 2.0
    roundish = shapely.area(holes) / (np.pi / 4 * long**2) > 0.95
    assert bars.any() and roundish.any() and (~bars & ~roundish).any()  # bars, discs, triangles


def test_squiggles_are_wavy_bands_of_three_or_more_bends() -> None:
    params = MemphisParams(style="squiggles", **SMALL)
    holes = hole_geoms(generate(params))
    short, long = rect_sides(holes)
    assert (solidity(holes) < 0.8).all()
    assert (long / short > 1.8).all()


def test_shapes_mix_open_rings_and_zigzags_with_solids_and_dot_grids() -> None:
    params = MemphisParams(style="shapes", **SMALL)
    holes = hole_geoms(generate(params))
    sol = solidity(holes)
    area = shapely.area(holes)
    assert (sol < 0.6).any()  # C-rings and zig-zags
    assert ((sol > 0.97) & (area > 10.0)).any()  # triangles and half discs
    dot = area.min()
    assert (np.isclose(area, dot, rtol=0.05)).sum() >= 4  # equal dots of a grid


def test_terrazzo_chips_are_convex_and_widely_sized() -> None:
    holes = hole_geoms(generate(MemphisParams(style="terrazzo", **SMALL, seed=1)))
    area = shapely.area(holes)
    assert (solidity(holes) > 0.99).all()
    assert area.max() / area.min() > 20.0


def test_sprinkles_are_round_capped_rods() -> None:
    params = MemphisParams(style="sprinkles", **SMALL)
    holes = hole_geoms(generate(params))
    short, long = rect_sides(holes)
    assert (solidity(holes) > 0.99).all()
    assert (long / short >= 2.4).all()
    assert (short >= params.min_gap_mm + 0.2 - TOL).all()
    corners = short**2 * (1 - np.pi / 4)
    assert np.allclose(short * long - shapely.area(holes), corners, rtol=0.05)


def test_holes_are_rotated_randomly() -> None:
    holes = hole_geoms(generate(MemphisParams(style="sprinkles", **SMALL)))
    angles = []
    for rect in shapely.minimum_rotated_rectangle(holes):
        xy = np.asarray(rect.exterior.coords)
        edges = xy[1:3] - xy[0:2]
        dx, dy = edges[np.argmax(np.hypot(*edges.T))]
        angles.append(np.arctan2(dy, dx) % np.pi)
    counts, _ = np.histogram(angles, bins=4, range=(0, np.pi))
    assert (counts > 0).all()


def test_same_seed_is_deterministic_and_seed_changes_layout() -> None:
    a = generate(MemphisParams(**SMALL, seed=5))
    assert a.holes == generate(MemphisParams(**SMALL, seed=5)).holes
    assert a.holes != generate(MemphisParams(**SMALL, seed=6)).holes


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", range(1, 5))
def test_seed_sweep_is_valid_or_raises(style: str, seed: int) -> None:
    params = MemphisParams(style=style, seed=seed, **SMALL)
    try:
        generate(params)
    except ValueError:
        return
    assert_valid(params)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"density": 0.05}, "density"),
        ({"density": 0.7}, "density"),
        ({"scale_mm": 3.0}, "scale_mm >= 6.8"),
        ({"style": "polka"}, "unknown style"),
        ({"scale_mm": 200.0, "width_mm": 30.0, "height_mm": 30.0}, "smaller scale_mm"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(MemphisParams(**{**SMALL, **override}))  # type: ignore[arg-type]


def test_default_meta() -> None:
    pattern = generate(MemphisParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "memphis")
    meta = dict(pattern.meta)
    white = meta.pop("white_fraction")
    assert meta == {"style": "shapes", "scale_mm": 14.0, "density": 0.4, "seed": 0}
    assert 0.25 < white <= 0.4 + 1e-3
