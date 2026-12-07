import math
from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.mountains import (
    HACHURE_GRID_MM,
    RELIEF_SLOPE,
    SUN,
    VALLEY_OUTLET,
    VALLEY_STEP_MM,
    MountainsParams,
    View,
    generate,
    relief,
    valleys,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
VIEWS = get_args(View)
INNER = (5.0, 5.0, 249.0, 246.0)
"""Inner rectangle of the default contest sheet."""

INNER_HEIGHT = INNER[3] - INNER[1]


@cache
def sheet_holes(view: str) -> np.ndarray:
    """Holes of ``view`` on the default contest sheet (seed 0), shared between tests."""
    return np.array([ShapelyPolygon(h) for h in generate(MountainsParams(view=view)).holes])


def hole_geoms(params: MountainsParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def segments(holes: np.ndarray) -> np.ndarray:
    """Outline segment vectors of all holes."""
    return np.concatenate([np.diff(np.asarray(h.exterior.coords), axis=0) for h in holes])


def direction_share(holes: np.ndarray, angle_deg: float, tolerance_deg: float) -> float:
    """Share of the outline length running within ``tolerance_deg`` of ``angle_deg`` (mod 180)."""
    d = segments(holes)
    length = np.hypot(d[:, 0], d[:, 1])
    off = np.abs((np.degrees(np.arctan2(d[:, 1], d[:, 0])) - angle_deg + 90) % 180 - 90)
    return float(length[off <= tolerance_deg].sum() / length.sum())


def direction_histogram(holes: np.ndarray, bins: int = 12) -> np.ndarray:
    """Outline length per direction bin (mod 180), normalised to sum 1."""
    d = segments(holes)
    histogram, _ = np.histogram(np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180, bins=bins, range=(0, 180),
                                weights=np.hypot(d[:, 0], d[:, 1]))
    return histogram / histogram.sum()


def nearest_gaps(holes: np.ndarray) -> np.ndarray:
    tree = shapely.STRtree(holes)
    gaps = np.full(len(holes), np.inf)
    for i, hole in enumerate(holes):
        for j in tree.query(hole, predicate="dwithin", distance=3.0):
            if j != i:
                gaps[i] = min(gaps[i], hole.distance(holes[j]))
    return gaps


def test_snowcap_has_sky_streaks_snow_caps_and_a_lake() -> None:
    holes = sheet_holes("snowcap")
    b = shapely.bounds(holes)
    aspect = (b[:, 2] - b[:, 0]) / (b[:, 3] - b[:, 1])
    y = shapely.get_y(shapely.centroid(holes))
    assert ((y < INNER[1] + 0.1 * INNER_HEIGHT) & (aspect > 4)).sum() >= 15  # measured 29 (23-29 over seeds 0-3)
    assert ((y > INNER[1] + 0.86 * INNER_HEIGHT) & (aspect > 2)).sum() >= 50  # measured 89 (88-95)
    largest = int(np.argmax(shapely.area(holes)))  # a snow cap with its gullies
    assert shapely.area(holes[largest]) > 300  # measured 1108 (546-4353)
    assert y[largest] < INNER[1] + 0.5 * INNER_HEIGHT  # measured 0.38 (0.38-0.39) of the inner height


def test_range_bands_follow_the_ridges_under_a_sun() -> None:
    holes = sheet_holes("range")
    assert direction_share(holes, 0.0, 30.0) > 0.55  # measured 0.70 (0.57-0.70 over seeds 0-3)
    width = INNER[2] - INNER[0]
    centre = Point(INNER[0] + SUN[0] * width, INNER[1] + SUN[1] * INNER_HEIGHT)
    radius = SUN[2] * min(width, INNER_HEIGHT)
    (sun,) = [hole for hole in holes if hole.contains(centre)]
    assert sun.area > 0.6 * math.pi * radius**2  # measured 0.86 (0.82-1.0): partly behind the farthest ridge


def test_peaks_are_triangles() -> None:
    holes = sheet_holes("peaks")
    assert direction_share(holes, 60.0, 12.0) + direction_share(holes, 120.0, 12.0) > 0.65  # measured 0.80 (0.78-0.80)
    assert direction_share(holes, 0.0, 12.0) + direction_share(holes, 90.0, 12.0) < 0.15  # measured 0.07


def test_aerial_has_an_ice_field_fall_line_hachures_and_rivers() -> None:
    holes = sheet_holes("aerial")
    area, length = shapely.area(holes), shapely.length(holes)
    assert area.max() > 2000  # measured 3826 (3762-6237): the ice cap
    assert direction_histogram(holes).max() < 0.16  # measured 0.116 (0.094-0.116): hachures run every way
    rivers = (length > 150) & (2 * area / length < 4.0)  # long and about one stroke wide
    assert rivers.sum() >= 2  # measured 4 (2-7)


def hachure_slopes(holes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Terrain gradient (x, y) at every hole's centroid, relative to the summits' mean flank slope (seed 0)."""
    params = MountainsParams(view="hachure")
    hy, hx = np.gradient(relief(params, np.random.default_rng(params.seed)), HACHURE_GRID_MM)
    centres = shapely.centroid(holes)
    at = [(shapely.get_y(centres) - INNER[1]) / HACHURE_GRID_MM, (shapely.get_x(centres) - INNER[0]) / HACHURE_GRID_MM]
    typical = sum(RELIEF_SLOPE) / 2
    return ndimage.map_coordinates(hx, at, order=1) / typical, ndimage.map_coordinates(hy, at, order=1) / typical


def test_hachure_draws_short_strokes_every_way() -> None:
    holes = sheet_holes("hachure")
    assert len(holes) > 400  # measured 620 (608-682 over seeds 0-3)
    assert shapely.area(holes).max() < 100  # measured 36 (34-38): strokes only, no fields
    sides = [np.hypot(*np.diff(np.asarray(r.exterior.coords)[:3], axis=0).T)
             for r in shapely.minimum_rotated_rectangle(holes)]
    assert np.median([s.max() / s.min() for s in sides]) > 1.9  # measured 2.34 (2.17-2.69)
    assert direction_histogram(holes).max() < 0.2  # measured 0.126 (0.114-0.151)


def test_hachure_strokes_run_downslope() -> None:
    holes = sheet_holes("hachure")
    gx, gy = hachure_slopes(holes)
    cosines = []
    for rect, ux, uy in zip(shapely.minimum_rotated_rectangle(holes), gx, gy, strict=True):
        sides = np.diff(np.asarray(rect.exterior.coords)[:3], axis=0)
        lengths = np.hypot(sides[:, 0], sides[:, 1])
        if lengths.max() < 2 * lengths.min() or math.hypot(ux, uy) < 0.1:
            continue
        axis = sides[np.argmax(lengths)] / lengths.max()
        cosines.append(abs(axis[0] * ux + axis[1] * uy) / math.hypot(ux, uy))
    assert len(cosines) > 300  # measured 561 elongated strokes (561-632 over seeds 0-3)
    assert np.mean(np.array(cosines) > 0.9) > 0.9  # measured 1.00 (1.00): each stroke lies along the gradient


def test_hachure_steep_strokes_are_wider() -> None:
    holes = sheet_holes("hachure")
    gx, gy = hachure_slopes(holes)
    slope = np.hypot(gx, gy)
    width = 2 * shapely.area(holes) / shapely.length(holes)
    assert width[slope > 1.1].mean() > 1.05 * width[slope < 0.8].mean()  # measured 1.13 (1.08-1.13)


def test_hachure_leaves_no_large_empty_area() -> None:
    px_per_mm = 2
    material = rasterize(generate(MountainsParams(view="hachure")), 25.4 * px_per_mm)
    frame = 5 * px_per_mm
    inner = material[frame:-frame, frame:-frame]
    half = ndimage.distance_transform_cdt(np.pad(inner, 1, constant_values=False), metric="chessboard")
    assert 2 * half.max() / px_per_mm < 35  # measured 27 mm square side (22-30 over seeds 0-3), valley floors included


def test_valleys_branch_and_fill_the_area() -> None:
    spacing = 12.0
    pos, down, along = valleys(200.0, 150.0, spacing, np.random.default_rng(0))
    roots = down < 0
    assert roots.sum() == round(2 * (200.0 + 150.0) / (VALLEY_OUTLET * spacing))
    steps = np.hypot(*(pos[~roots] - pos[down[~roots]]).T)
    assert np.allclose(steps, VALLEY_STEP_MM)
    assert np.allclose(along[~roots], along[down[~roots]] + VALLEY_STEP_MM)
    assert (np.bincount(down[~roots], minlength=len(pos)) >= 2).sum() >= 20  # measured 47 forks (43-56 over seeds 0-3)
    gy, gx = np.mgrid[0:150:1.0, 0:200:1.0]
    distance, _ = cKDTree(pos).query(np.column_stack([gx.ravel(), gy.ravel()]))
    assert np.percentile(distance, 95) < 2 * spacing  # measured 18.0 (15.1-19.3)


@pytest.mark.parametrize("view", VIEWS)
def test_holes_are_separated(view: str) -> None:
    holes = hole_geoms(MountainsParams(view=view, **SMALL))
    assert shapely.is_valid(holes).all()
    assert nearest_gaps(holes).min() >= 1.5 - TOL


def test_seed_changes_layout() -> None:
    a = generate(MountainsParams(view="peaks", seed=1, **SMALL)).holes
    assert generate(MountainsParams(view="peaks", seed=1, **SMALL)).holes == a
    assert generate(MountainsParams(view="peaks", seed=2, **SMALL)).holes != a


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.0}, "line_mm >= 1.5"),
        ({"stroke_mm": 1.5}, "stroke_mm >= 1.9"),
        ({"snow": 0.0}, r"snow must be in \(0, 1\]"),
        ({"snow": 1.5}, r"snow must be in \(0, 1\]"),
        ({"scale_mm": -1.0}, "scale_mm must be >= 0"),
        ({"scale_mm": 10.0}, "scale_mm >= 40"),
        ({"view": "peaks", "scale_mm": 20.0}, "scale_mm >= 24"),
        ({"view": "range", "scale_mm": 25.0, "stroke_mm": 3.0}, "scale_mm >= 25.8"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(MountainsParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(MountainsParams(**SMALL, view="aerial", seed=3))
    assert pattern.name == "mountains"
    assert pattern.meta == {
        "view": "aerial",
        "scale_mm": 90.0,
        "snow": 0.45,
        "stroke_mm": 2.0,
        "line_mm": 1.5,
        "seed": 3,
        "holes": len(pattern.holes),
    }
    assert generate(MountainsParams(**SMALL, scale_mm=50.0)).meta["scale_mm"] == 50.0


@pytest.mark.parametrize("view", VIEWS)
def test_default_sheet_passes_validation(view: str) -> None:
    pattern = generate(MountainsParams(view=view))
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("view", VIEWS)
def test_small_views_pass_validation(view: str) -> None:
    pattern = generate(MountainsParams(view=view, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
