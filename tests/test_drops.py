import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.drops import DropsParams, _apollo, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ["condensation", "window", "teardrops", "rainfall", "puddle"]


@cache
def sheet_holes(style: str) -> np.ndarray:
    """Holes of ``style`` on the default contest sheet (seed 0), shared between tests."""
    return hole_geoms(DropsParams(style=style))


def hole_geoms(params: DropsParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def diameters(holes: np.ndarray) -> np.ndarray:
    """Equivalent-circle diameters."""
    return 2 * np.sqrt(shapely.area(holes) / math.pi)


def roundness(holes: np.ndarray) -> np.ndarray:
    """Isoperimetric quotient: 1 for a circle."""
    return 4 * math.pi * shapely.area(holes) / shapely.length(holes) ** 2


def lumpiness(hole: ShapelyPolygon) -> float:
    """Spread of the outline's distance from the centroid, relative to its mean: 0 for a circle."""
    pts = np.array(hole.exterior.coords)[:-1]
    r = np.hypot(*(pts - np.array(hole.centroid.coords[0])).T)
    return float(r.std() / r.mean())


def axis(hole: ShapelyPolygon) -> tuple[float, float]:
    """Lean of the long axis from vertical in degrees (positive: the top leans left) and the axis ratio."""
    pts = np.array(hole.exterior.coords)[:-1]
    w, v = np.linalg.eigh(np.cov((pts - pts.mean(axis=0)).T))
    a = v[:, 1] if v[1, 1] >= 0 else -v[:, 1]
    return math.degrees(math.atan2(a[0], a[1])), math.sqrt(w[1] / w[0])


def bottom_heavy(hole: ShapelyPolygon, slant_deg: float) -> float:
    """How far the centroid sits past the middle of the hole along the fall direction, as a share of its extent."""
    a = math.radians(slant_deg)
    along = np.array(hole.exterior.coords) @ np.array([math.sin(a), math.cos(a)])
    centre = np.array(hole.centroid.coords[0]) @ np.array([math.sin(a), math.cos(a)])
    return float((centre - (along.min() + along.max()) / 2) / np.ptp(along))


def long_side(hole: ShapelyPolygon) -> float:
    pts = np.array(hole.minimum_rotated_rectangle.exterior.coords)
    return float(np.hypot(*np.diff(pts, axis=0).T)[:2].max())


def nearest_gap(holes: np.ndarray, reach: float = 6.0) -> float:
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=reach)
    other = left != right
    return float(shapely.distance(holes[left[other]], holes[right[other]]).min())


def test_condensation_is_a_breath_figure() -> None:
    holes = sheet_holes("condensation")
    d = diameters(holes)
    assert max(long_side(h) for h in holes) <= 10.0 + TOL  # size_mm default; measured 9.80
    assert np.percentile(d, 95) / np.percentile(d, 5) > 3.0  # power-law sizes; measured 4.2
    assert (d < 3).mean() > 0.5  # many small drops fill the gaps; measured 0.60
    lump = np.array([lumpiness(h) for h in holes])
    assert np.median(lump[d > 7]) > 0.025  # large merged drops are lumpy; measured 0.044
    assert np.median(lump[d < 3]) < 0.005  # small ones are round; measured 0.00004


def test_window_drops_leave_dashed_trails() -> None:
    holes = sheet_holes("window")
    b = shapely.bounds(holes)
    height, width = b[:, 3] - b[:, 1], b[:, 2] - b[:, 0]
    trails = height > 20
    assert 6 <= trails.sum() <= 10  # one per running drop, about 30 mm apart; measured 8
    assert (height[trails] / width[trails]).min() > 3  # vertical; measured 4.1
    assert min(bottom_heavy(h, 0.0) for h in holes[trails]) > 0.03  # the drop hangs at the bottom; measured 0.051
    dashes = sum(1 for h in holes[~trails] if axis(h)[1] > 2.5)
    assert dashes >= 20  # the trails break into dashes higher up; measured 35-47
    assert (diameters(holes) < 4.5).mean() > 0.95  # small static droplets around; measured 0.987


def test_teardrops_lean_with_the_round_end_down() -> None:
    holes = sheet_holes("teardrops")
    lean = np.array([axis(h)[0] for h in holes])
    assert abs(np.median(lean) - 15.0) < 1.0  # slant_deg default; measured 15.1
    heavy = np.array([bottom_heavy(h, 15.0) for h in holes])
    assert np.percentile(heavy, 5) > 0.02  # round end down, tip up; measured 0.033
    assert heavy.mean() > 0.035  # measured 0.042
    assert np.median(roundness(holes)) < 0.93  # pointed, not round; measured 0.905
    assert max(long_side(h) for h in holes) <= 16.0 + TOL  # size_mm default; measured 15.02
    flipped = hole_geoms(DropsParams(style="teardrops", slant_deg=-20.0, **SMALL))
    assert abs(np.median([axis(h)[0] for h in flipped]) + 20.0) < 2.0  # measured -21.2


def test_rainfall_streaks_are_parallel_above_splashes() -> None:
    holes = sheet_holes("rainfall")
    b = shapely.bounds(holes)
    streaks = np.array([axis(h)[1] > 3 for h in holes]) & (b[:, 3] < 200)  # above the splash crowns
    assert streaks.sum() >= 150  # measured 218-230 over seeds 0-3
    lean = np.array([axis(h)[0] for h in holes[streaks]])
    assert np.percentile(lean, 5) > 12.0 and np.percentile(lean, 95) < 18.0  # slant_deg 15; measured 12.7-12.9, 17.3
    water = ((b[:, 2] - b[:, 0]) > 15) & ((b[:, 3] - b[:, 1]) < 3)
    assert water.sum() >= 4  # dashed water line; measured 5-6
    assert b[water, 1].min() > 230
    assert (b[:, 1] > 215).sum() >= 30  # crowns: bowls, spikes and beads; measured 47-57
    flipped = hole_geoms(DropsParams(style="rainfall", slant_deg=-20.0, **SMALL))
    assert abs(np.median([axis(h)[0] for h in flipped if axis(h)[1] > 3]) + 20.0) < 1.0  # measured -19.7


def test_rainfall_falls_in_curtains() -> None:
    holes = sheet_holes("rainfall")
    b = shapely.bounds(holes)
    streaks = holes[np.array([axis(h)[1] > 3 for h in holes]) & (b[:, 3] < 200)]
    a = math.radians(15.0)
    xy = shapely.get_coordinates(shapely.centroid(streaks))
    across = xy[:, 0] * math.cos(a) - xy[:, 1] * math.sin(a)
    rain, _ = np.histogram(across, bins=np.arange(-40.0, 250.0, 17.5), weights=shapely.area(streaks))
    inside = rain[2:-2]  # bins that lie across the whole sheet
    assert inside.max() > 1.8 * inside.min()  # measured 2.7-3.8 over seeds 0-3


def test_puddle_rings_are_dashed_arcs() -> None:
    holes = sheet_holes("puddle")
    hollow = shapely.area(shapely.convex_hull(holes)) / shapely.area(holes)
    assert (hollow > 1.3).sum() >= 200  # curved ring dashes; measured 271-286
    assert (hollow > 1.05).mean() > 0.45  # measured 0.56; the rest are centre drops and raindrops


def test_ripple_sets_meet_on_the_collision_line() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        ci, cj = rng.uniform(0, 50, 2), rng.uniform(0, 50, 2)
        ri, rj = rng.uniform(5, 30, 2)
        region = _apollo(ci, ri, cj, rj, 500.0)
        pts = rng.uniform(-20, 70, (400, 2))
        want = np.hypot(*(pts - cj).T) - rj < np.hypot(*(pts - ci).T) - ri
        got = np.zeros(len(pts), bool) if region is None else shapely.contains_xy(region, pts[:, 0], pts[:, 1])
        assert (want == got).mean() > 0.99  # polygonal boundary; measured 1.0


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_separated_by_gap(style: str) -> None:
    holes = hole_geoms(DropsParams(style=style, gap_mm=2.0, **SMALL))
    assert shapely.is_valid(holes).all()
    assert nearest_gap(holes) >= 2.0 - TOL  # measured 2.002-2.032


def test_size_mm_caps_drops() -> None:
    drops = hole_geoms(DropsParams(style="condensation", size_mm=6.0, **SMALL))
    assert max(long_side(h) for h in drops) <= 6.0 + TOL  # measured 5.6-5.9
    tears = hole_geoms(DropsParams(style="teardrops", size_mm=10.0, **SMALL))
    assert max(long_side(h) for h in tears) <= 10.0 + TOL  # measured 8.9-9.5


def test_seed_changes_layout() -> None:
    a = generate(DropsParams(seed=1, **SMALL)).holes
    assert generate(DropsParams(seed=1, **SMALL)).holes == a
    assert generate(DropsParams(seed=2, **SMALL)).holes != a


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"gap_mm": 1.0}, "gap_mm >= 1.5"),
        ({"size_mm": -1.0}, "size_mm must be >= 0"),
        ({"style": "puddle", "size_mm": 8.0}, "size_mm >= 12"),
        ({"slant_deg": 50.0}, "slant_deg must be between -45 and 45"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(DropsParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(DropsParams(**SMALL, style="teardrops", seed=3))
    assert pattern.name == "drops"
    assert pattern.meta == {
        "style": "teardrops",
        "size_mm": 16.0,
        "gap_mm": 1.5,
        "slant_deg": 15.0,
        "seed": 3,
        "holes": len(pattern.holes),
    }
    assert generate(DropsParams(**SMALL, size_mm=7.0)).meta["size_mm"] == 7.0


@pytest.mark.parametrize("style", STYLES)
def test_default_style_passes_validation(style: str) -> None:
    p = DropsParams(style=style)
    pattern = generate(p)
    report = validate(rasterize(pattern, 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("style", STYLES)
def test_small_style_passes_validation(style: str) -> None:
    pattern = generate(DropsParams(style=style, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
