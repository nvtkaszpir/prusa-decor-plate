import math
from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.ocean import (
    WAKE_COURSE,
    WAKE_HALF_ANGLE,
    WAKE_SHIP,
    OceanParams,
    Sea,
    generate,
    kelvin_crest,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SEAS = get_args(Sea)
INNER = (5.0, 5.0, 249.0, 246.0)
"""Inner rectangle of the default contest sheet."""


@cache
def sheet_holes(sea: str) -> np.ndarray:
    """Holes of ``sea`` on the default contest sheet (seed 0), shared between tests."""
    return np.array([ShapelyPolygon(h) for h in generate(OceanParams(sea=sea)).holes])


@cache
def sheet_white(sea: str, dpi: int = 50) -> np.ndarray:
    """White (cut) mask of ``sea`` on the default contest sheet (seed 0)."""
    return ~rasterize(generate(OceanParams(sea=sea)), dpi)


def hole_geoms(params: OceanParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def solidity(holes: np.ndarray) -> np.ndarray:
    """Area over convex hull area: 1 for a convex hole, low for spirals, combs and lace."""
    return shapely.area(holes) / shapely.area(shapely.convex_hull(holes))


def nearest_gaps(holes: np.ndarray) -> np.ndarray:
    tree = shapely.STRtree(holes)
    src, dst = tree.query(holes, predicate="dwithin", distance=5.0)
    keep = src != dst
    gaps = np.full(len(holes), np.inf)
    np.minimum.at(gaps, src[keep], shapely.distance(holes[src[keep]], holes[dst[keep]]))
    return gaps


def test_swell_crests_shrink_towards_the_horizon() -> None:
    holes = sheet_holes("swell")
    y = shapely.get_y(shapely.centroid(holes))
    area = shapely.area(holes)
    third = (INNER[3] - INNER[1]) / 3
    far, near = area[y < INNER[1] + third], area[y > INNER[3] - third]
    assert near.mean() > 4 * far.mean()  # measured 5.6-6.7 over seeds 0-3 (111 vs 19 mm2 at seed 0)
    assert len(far) > 3 * len(near)  # measured 100-105 far vs 21-25 near crests


def test_curl_lips_spiral_with_claws() -> None:
    holes = sheet_holes("curl")
    long = holes[shapely.length(holes) > 150]
    assert len(long) >= 10  # measured 14 (10-14 over seeds 0-3); swell and glitter have none
    assert np.median(solidity(long)) < 0.4  # measured 0.29 (0.26-0.33): lips wrap their spiral, claws comb out
    assert not (shapely.length(sheet_holes("swell")) > 150).any()


def test_glitter_crowds_the_sun_path() -> None:
    white = sheet_white("glitter")
    frame = round(5 * 50 / 25.4)
    inner = white[frame:-frame, frame:-frame]
    w = inner.shape[1]
    path = inner[:, int(0.4 * w) : int(0.6 * w)].mean()
    sides = np.concatenate([inner[:, : int(0.2 * w)], inner[:, int(0.8 * w) :]], axis=1).mean()
    assert path > 1.6 * sides  # measured 2.12 (1.83-2.24 over seeds 0-3)


def test_glitter_glints_lie_flat() -> None:
    b = shapely.bounds(sheet_holes("glitter"))
    aspect = (b[:, 2] - b[:, 0]) / (b[:, 3] - b[:, 1])
    assert np.median(aspect) > 1.8  # measured 2.26 (2.26-2.28 over seeds 0-3)


def test_kelvin_crests_cusp_on_the_wedge_edge() -> None:
    t = np.linspace(0, math.pi / 2, 20001)
    pts = kelvin_crest(1.0, t)
    angle = np.arctan2(pts[:, 1], pts[:, 0])
    assert angle.max() == pytest.approx(WAKE_HALF_ANGLE, abs=1e-6)
    assert math.degrees(WAKE_HALF_ANGLE) == pytest.approx(19.47, abs=0.01)


def test_wake_fills_the_kelvin_wedge() -> None:
    white = sheet_white("wake")
    px = 50 / 25.4
    yy, xx = (np.indices(white.shape) + 0.5) / px
    ship = (INNER[0] + WAKE_SHIP[0] * (INNER[2] - INNER[0]), INNER[1] + WAKE_SHIP[1] * (INNER[3] - INNER[1]))
    dx, dy = xx - ship[0], yy - ship[1]
    along = dx * math.sin(WAKE_COURSE) + dy * math.cos(WAKE_COURSE)
    across = np.abs(dx * math.cos(WAKE_COURSE) - dy * math.sin(WAKE_COURSE))
    angle = np.degrees(np.arctan2(across, along))
    inside_sheet = (xx > INNER[0]) & (xx < INNER[2]) & (yy > INNER[1]) & (yy < INNER[3]) & (along > 40)
    band = inside_sheet & (angle > 16) & (angle < 18)
    beyond = inside_sheet & (angle > 20) & (angle < 22)
    calm = inside_sheet & (angle > 25)
    assert white[band].mean() > 2 * white[calm].mean()  # measured 0.34 vs 0.12: the cusps crowd the wedge edge
    assert white[beyond].mean() < 0.4 * white[calm].mean()  # measured 0.02 (0.01-0.03): calm water keeps clear of the edge


def test_surf_fronts_span_the_sheet_trailing_lace() -> None:
    holes = sheet_holes("surf")
    b = shapely.bounds(holes)
    fronts = holes[(b[:, 2] - b[:, 0]) > 0.9 * (INNER[2] - INNER[0])]
    assert len(fronts) >= 4  # measured 4 (4-5 over seeds 0-3)
    assert np.median(solidity(fronts)) < 0.45  # measured 0.36 (0.35-0.37): a lace of strands, not a solid band


@pytest.mark.parametrize("sea", SEAS)
def test_holes_are_separated(sea: str) -> None:
    holes = hole_geoms(OceanParams(sea=sea, **SMALL))
    assert shapely.is_valid(holes).all()
    assert nearest_gaps(holes).min() >= 1.5 - TOL


def test_seed_changes_layout() -> None:
    a = generate(OceanParams(sea="glitter", seed=1, **SMALL)).holes
    assert generate(OceanParams(sea="glitter", seed=1, **SMALL)).holes == a
    assert generate(OceanParams(sea="glitter", seed=2, **SMALL)).holes != a


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.0}, "line_mm >= 1.5"),
        ({"stroke_mm": 1.5}, "stroke_mm >= 1.9"),
        ({"scale_mm": -1.0}, "scale_mm must be >= 0"),
        ({"scale_mm": 10.0}, "scale_mm >= 16"),
        ({"sea": "curl", "scale_mm": 30.0}, "scale_mm >= 40"),
        ({"sea": "surf", "scale_mm": 35.0, "stroke_mm": 3.0}, "scale_mm >= 38.6"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(OceanParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(OceanParams(**SMALL, sea="wake", seed=3))
    assert pattern.name == "ocean"
    assert pattern.meta == {
        "sea": "wake",
        "scale_mm": 22.0,
        "stroke_mm": 2.0,
        "line_mm": 1.5,
        "seed": 3,
        "holes": len(pattern.holes),
    }
    assert generate(OceanParams(**SMALL, scale_mm=30.0)).meta["scale_mm"] == 30.0


@pytest.mark.parametrize("sea", SEAS)
def test_default_sheet_passes_validation(sea: str) -> None:
    pattern = generate(OceanParams(sea=sea))
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("sea", SEAS)
def test_small_seas_pass_validation(sea: str) -> None:
    pattern = generate(OceanParams(sea=sea, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
