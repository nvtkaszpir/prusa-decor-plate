import math
from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box
from shapely.ops import unary_union

from decor_plate.geometry import inner_bounds
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate, validate_vector
from decor_plate.waterflow import Flow, WaterflowParams, generate, street, wake

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
FLOWS = get_args(Flow)


@cache
def sheet(flow: str) -> Pattern:
    """``flow`` on the default contest sheet (seed 0), shared between tests."""
    return generate(WaterflowParams(flow=flow))


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def inner(p: WaterflowParams) -> ShapelyPolygon:
    return box(*inner_bounds(p.width_mm, p.height_mm, p.frame_mm))


def mean_width(holes: np.ndarray) -> np.ndarray:
    """Mean width of band-like holes: twice the area over the perimeter."""
    return 2 * shapely.area(holes) / shapely.length(holes)


def outline_steps(holes: np.ndarray) -> np.ndarray:
    return np.concatenate([np.diff(np.asarray(h.exterior.coords), axis=0) for h in holes])


def spiral_score(mask: np.ndarray, pattern: Pattern, vortex: tuple[float, float, float, float], sense: float) -> float:
    """Mean of ``cos(2 pi phase)`` over the white pixels of a vortex, ``phase`` being the spiral phase of ``sense``.

    The spiral of ``sense`` keeps its white band at phase 1/2, so its score is near -1/2; the mirrored
    spiral spreads the white over all phases, scoring near 0.
    """
    cx, cy, reach, _ = vortex
    sy, sx = mask.shape[0] / pattern.height_mm, mask.shape[1] / pattern.width_mm
    x0, x1 = int((cx - reach) * sx), int((cx + reach) * sx) + 1
    y0, y1 = int((cy - reach) * sy), int((cy + reach) * sy) + 1
    dx = (np.arange(x0, x1) + 0.5)[None, :] / sx - cx
    dy = (np.arange(y0, y1) + 0.5)[:, None] / sy - cy
    r = np.hypot(dx, dy)
    white = ~mask[y0:y1, x0:x1] & (r > 0.25 * reach) & (r < 0.9 * reach)
    phase = r / WaterflowParams().pitch_mm - sense * np.arctan2(dy, dx) / (2 * math.pi)
    return float(np.cos(2 * math.pi * phase)[white].mean())


def largest_empty_square_mm(pattern: Pattern) -> float:
    """Side of the largest all-black square inside the frame (at 10 px/mm)."""
    frame = round(WaterflowParams().frame_mm * 10)
    mask = rasterize(pattern, 254)[frame:-frame, frame:-frame]
    return 2 * int(ndimage.distance_transform_cdt(mask, metric="chessboard").max()) / 10


def bars(holes: np.ndarray, area: ShapelyPolygon) -> list[tuple[float, float]]:
    """``(aspect, angle from x in degrees)`` of the black islands left once the holes grow 1 mm (cutting the bridges)."""
    rest = area.difference(unary_union(holes).buffer(1.0))
    edge = area.exterior.buffer(0.01)
    out = []
    for part in getattr(rest, "geoms", [rest]):
        if part.intersects(edge) or part.area < 2:
            continue
        sides = np.diff(np.asarray(part.minimum_rotated_rectangle.exterior.coords), axis=0)[:2]
        lengths = np.hypot(sides[:, 0], sides[:, 1])
        k = int(np.argmax(lengths))
        angle = abs(math.degrees(math.atan2(sides[k, 1], sides[k, 0]))) % 180
        out.append((lengths.max() / lengths.min(), min(angle, 180 - angle)))
    return out


def test_stream_lines_run_along_the_stream_around_solid_boulders() -> None:
    p = WaterflowParams()
    holes = hole_geoms(sheet("stream"))
    boulders, _ = wake(p, inner_bounds(p.width_mm, p.height_mm, p.frame_mm), np.random.default_rng(p.seed))
    assert len(boulders) >= 5  # measured 7
    cores = [shapely.Point(cx, cy).buffer(r - 0.2) for cx, cy, r in boulders]
    assert not any(h.intersects(core) for h in holes for core in cores)
    d = outline_steps(holes)
    assert np.abs(d[:, 0]).sum() / np.abs(d[:, 1]).sum() > 4.0  # measured 4.8-6.8; karman 3.6, waterfall 0.3


@pytest.mark.parametrize("flow", ["stream", "karman"])
def test_eddies_and_vortices_are_spirals_of_their_sense(flow: str) -> None:
    p = WaterflowParams(flow=flow)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rng = np.random.default_rng(p.seed)
    if flow == "stream":
        _, vortices = wake(p, bounds, rng)
    else:
        _, streets = street(p, bounds, rng)
        for vortices in streets:
            senses = [v[3] for v in vortices]
            assert all(a == -b for a, b in zip(senses, senses[1:]))  # alternate rows, alternate sense
        vortices = [v for s in streets for v in s]
    x0, y0, x1, y1 = bounds
    whole = [v for v in vortices if x0 + v[2] < v[0] < x1 - v[2] and y0 + v[2] < v[1] < y1 - v[2]]
    assert len(whole) >= 10  # measured stream 14, karman 11
    pattern = sheet(flow)
    mask = rasterize(pattern, 254)
    for v in whole:
        assert spiral_score(mask, pattern, v, v[3]) < -0.25  # measured -0.36 to -0.44
        assert abs(spiral_score(mask, pattern, v, -v[3])) < 0.15  # measured within 0.09


def test_braided_bars_are_lenses_along_the_flow() -> None:
    p = WaterflowParams(flow="braided")
    found = bars(hole_geoms(sheet("braided")), inner(p))
    lenses = [aspect for aspect, angle in found if aspect > 3 and angle < 30]
    assert len(lenses) >= 15  # measured 21-28 (seeds 0-2); stream 5, karman 5
    assert len(lenses) >= 0.8 * len(found)  # measured 0.95-1.0


def test_meander_has_channels_and_scroll_lines() -> None:
    holes = hole_geoms(sheet("meander"))
    width, half_length = mean_width(holes), shapely.length(holes) / 2
    assert ((width > 6.0) & (half_length > 100)).sum() >= 2  # channel pieces, measured 2-3 at 8.7-8.9 mm
    scroll = (width > 2.6) & (width < 3.6) & (half_length > 15)  # bands of pitch - line = 3.2 mm
    assert scroll.sum() >= 25  # measured 35-50 (seeds 0-2)


@pytest.mark.parametrize("flow", ["braided", "meander"])
def test_rivers_fill_the_sheet(flow: str) -> None:
    assert largest_empty_square_mm(sheet(flow)) < 35  # measured braided 20-26, meander 26.6-27.8 (seeds 0-2)


def test_waterfall_strands_fall_and_break_into_spray() -> None:
    p = WaterflowParams(flow="waterfall")
    holes = hole_geoms(sheet("waterfall"))
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    height = y1 - y0
    cy = np.array([h.centroid.y for h in holes])
    curtain = holes[(cy > y0 + 0.15 * height) & (cy < y0 + 0.5 * height)]
    d = outline_steps(curtain)
    assert np.abs(d[:, 1]).sum() / np.abs(d[:, 0]).sum() > 6  # measured 11.7-12.6
    low = holes[cy > y0 + 0.6 * height]
    assert (shapely.area(low) < 25).sum() >= 50  # droplets and bubbles, measured 101-111
    foam = box(x0, y0 + 0.87 * height, x1, y1)
    assert unary_union(holes).intersection(foam).area / foam.area > 0.4  # measured 0.53-0.55


def test_seed_changes_layout() -> None:
    a = generate(WaterflowParams(seed=1, **SMALL)).holes
    assert generate(WaterflowParams(seed=1, **SMALL)).holes == a
    assert generate(WaterflowParams(seed=2, **SMALL)).holes != a


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.0}, "use line_mm >= 1.5"),
        ({"pitch_mm": 3.0}, "use pitch_mm >= 3.6"),
        ({"size_mm": -1.0}, "size_mm must be >= 0"),
        ({"size_mm": 6.0}, "use size_mm >= 10"),
        ({"flow": "meander", "size_mm": 1.0}, "use size_mm >= 1.8"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(WaterflowParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(WaterflowParams(**SMALL, flow="karman", seed=3))
    assert pattern.name == "waterflow"
    assert pattern.meta == {
        "flow": "karman",
        "pitch_mm": 5.0,
        "line_mm": 1.5,
        "size_mm": 14.0,
        "streets": 1,
        "vortices": 2,
        "seed": 3,
        "holes": len(pattern.holes),
    }
    assert generate(WaterflowParams(**SMALL, flow="meander", size_mm=8.0)).meta["size_mm"] == 8.0


@pytest.mark.parametrize("flow", FLOWS)
def test_default_flows_pass_validation(flow: str) -> None:
    pattern = sheet(flow)
    raster = validate(rasterize(pattern, 200), 200)
    assert raster.ok, str(raster)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("flow", FLOWS)
def test_small_flows_pass_validation(flow: str) -> None:
    pattern = generate(WaterflowParams(flow=flow, **SMALL))
    raster = validate(rasterize(pattern, 200), 200, **SMALL)
    assert raster.ok, str(raster)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
