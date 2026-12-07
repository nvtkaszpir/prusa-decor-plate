import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.causeway import CausewayParams, View, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
VIEWS: list[View] = ["tops", "steps", "organ", "shore"]
SHEET = CausewayParams()


@cache
def sheet_holes(view: View, **overrides: float) -> np.ndarray:
    """Holes of ``view`` on the default contest sheet (seed 0), shared between tests."""
    return hole_geoms(CausewayParams(view=view, **overrides))


def hole_geoms(params: CausewayParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def interior(holes: np.ndarray, margin: float = 10.0) -> np.ndarray:
    """Holes away from the frame of the default sheet (edge cells are cut by the frame)."""
    b = shapely.bounds(holes)
    lo = SHEET.frame_mm + margin
    hi_x, hi_y = SHEET.width_mm - lo, SHEET.height_mm - lo
    return holes[(b[:, 0] > lo) & (b[:, 1] > lo) & (b[:, 2] < hi_x) & (b[:, 3] < hi_y)]


def centroids(holes: np.ndarray) -> np.ndarray:
    return shapely.get_coordinates(shapely.centroid(holes))


def sides(hole: ShapelyPolygon, edge_mm: float = 2.0) -> int:
    """Straight sides of a hole: outline segments longer than ``edge_mm`` (rounded corners are short segments)."""
    xy = np.asarray(hole.exterior.coords)
    return int((np.hypot(*np.diff(xy, axis=0).T) > edge_mm).sum())


def vertical_share(holes: np.ndarray, within_deg: float = 15.0) -> float:
    """Share of the total outline length running within ``within_deg`` of vertical."""
    d = np.concatenate([np.diff(np.asarray(h.exterior.coords), axis=0) for h in holes])
    lengths = np.hypot(*d.T)
    upright = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1]))) < within_deg
    return float(lengths[upright].sum() / lengths.sum())


def rect_sides(hole: ShapelyPolygon) -> tuple[float, float]:
    """Short and long side of the minimum rotated rectangle."""
    pts = np.array(hole.minimum_rotated_rectangle.exterior.coords)
    a, b = np.hypot(*np.diff(pts, axis=0).T)[:2]
    return min(a, b), max(a, b)


def stripes(holes: np.ndarray) -> np.ndarray:
    """Narrow upright holes: at most 3 mm wide and at least twice as tall."""
    b = shapely.bounds(holes)
    width, height = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return (width <= 3.0) & (height >= 2 * width)


def dashes(holes: np.ndarray) -> np.ndarray:
    """Long thin holes that are not upright (wave crests): perimeter squared over area > 50, > 10 mm wide."""
    b = shapely.bounds(holes)
    return (shapely.length(holes) ** 2 / shapely.area(holes) > 50) & (b[:, 2] - b[:, 0] > 10)


def flat_tops(holes: np.ndarray) -> np.ndarray:
    """Compact holes wider than 6 mm (column tops, not stripes or dashes)."""
    b = shapely.bounds(holes)
    return (b[:, 2] - b[:, 0] > 6) & (shapely.length(holes) ** 2 / shapely.area(holes) < 25)


def test_tops_follow_the_causeway_side_count_mix() -> None:
    holes = interior(sheet_holes("tops", detail=0.0))
    counts = np.bincount([sides(h) for h in holes], minlength=10)
    share = counts / counts.sum()
    assert share.argmax() == 6  # measured 0.44 hexagons
    assert share[5] > 0.25  # measured 0.38
    assert share[7] > 0.05  # measured 0.10
    assert share[4] + share[8:].sum() < 0.15  # measured 0.08


def test_tops_vary_in_size() -> None:
    holes = interior(sheet_holes("tops", detail=0.0))
    widths = 2 * np.sqrt(shapely.area(holes) / math.pi)
    lo, mid, hi = np.percentile(widths, [5, 50, 95])
    assert 18.0 < mid < 28.0  # measured 22.9: column_mm 24 minus the 2 mm joint
    assert hi / lo > 1.5  # measured 1.72


def test_detail_adds_cracks_and_dishes() -> None:
    plain, rich = sheet_holes("tops", detail=0.0), sheet_holes("tops", detail=1.0)
    assert len(rich) > 1.4 * len(plain)  # measured 232 vs 140: cracks split tops, dishes add a disc
    roundness = 4 * math.pi * shapely.area(rich) / shapely.length(rich) ** 2
    assert ((roundness > 0.85) & (shapely.area(rich) < 80)).sum() >= 10  # dish discs, measured 20 (2 without detail)


def test_joint_mm_sets_the_gap_between_tops() -> None:
    holes = sheet_holes("tops", detail=0.0, joint_mm=3.0)
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=3.0 - TOL)
    assert (left == right).all()  # measured min gap 2.9999 (coordinates rounded to 4 decimals)


def test_steps_show_hatched_sides_below_flat_tops() -> None:
    holes = sheet_holes("steps")
    assert stripes(holes).sum() > 80  # measured 116 (tops 1)
    assert flat_tops(holes).sum() > 60
    assert stripes(sheet_holes("tops")).sum() < 10


def test_organ_colonnade_is_upright_under_thinner_entablature() -> None:
    holes = sheet_holes("organ")
    y = centroids(holes)[:, 1]
    inner_h = SHEET.height_mm - 2 * SHEET.frame_mm
    colonnade = holes[y > SHEET.frame_mm + 0.55 * inner_h]
    entablature = holes[y < SHEET.frame_mm + 0.3 * inner_h]
    assert vertical_share(colonnade) > 0.7  # measured 0.80-0.82
    assert vertical_share(interior(sheet_holes("tops"))) < 0.3  # measured 0.17-0.21
    assert np.median([b / a for a, b in map(rect_sides, colonnade)]) > 3  # tall blocks, measured 4.6-5.6
    thin = np.median([rect_sides(h)[0] for h in entablature])
    assert thin < 0.7 * np.median([rect_sides(h)[0] for h in colonnade])  # measured 3.7 vs 6.6


def test_shore_has_perspective_and_waves_in_the_bottom_right() -> None:
    holes = sheet_holes("shore")
    x, y = centroids(holes).T
    left = flat_tops(holes) & (x < SHEET.width_mm / 2)
    areas = shapely.area(holes)
    assert np.median(areas[left & (y > 170)]) > 1.8 * np.median(areas[left & (y < 85)])  # measured 151 vs 58
    corner = (x > SHEET.width_mm / 2) & (y > SHEET.height_mm / 2)
    assert (dashes(holes) & corner).sum() >= 5  # measured 11
    assert dashes(sheet_holes("steps")).sum() == 0


def test_seed_changes_layout() -> None:
    a = generate(CausewayParams(seed=1, **SMALL)).holes
    assert generate(CausewayParams(seed=1, **SMALL)).holes == a
    assert generate(CausewayParams(seed=2, **SMALL)).holes != a


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"joint_mm": 1.0}, "joint_mm >= 1.5"),
        ({"line_mm": 1.0}, "line_mm >= 1.5"),
        ({"stripe_mm": 1.0}, "stripe_mm >= 1.7"),
        ({"detail": 1.5}, r"detail must be in \[0, 1\]"),
        ({"column_mm": 10.0}, "column_mm >= 17.4"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(CausewayParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(CausewayParams(**SMALL, view="steps", seed=3))
    assert pattern.name == "causeway"
    assert pattern.meta == {
        "view": "steps",
        "column_mm": 24.0,
        "joint_mm": 2.0,
        "line_mm": 1.5,
        "stripe_mm": 2.5,
        "detail": 0.3,
        "seed": 3,
        "holes": len(pattern.holes),
    }


@pytest.mark.parametrize("view", VIEWS)
def test_default_sheet_view_passes_validation(view: View) -> None:
    pattern = generate(CausewayParams(view=view))
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("view", VIEWS)
def test_small_view_passes_validation(view: View) -> None:
    pattern = generate(CausewayParams(view=view, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
