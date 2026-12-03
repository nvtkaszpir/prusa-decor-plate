import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.sunburst import OFFSET, SunburstParams, generate
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0, "rays": 24, "hub_mm": 6.0}
ORIGINS = ("center", "corners", "offset")

VARIANTS = [
    SunburstParams(),
    *(SunburstParams(**SMALL, origin=origin) for origin in ORIGINS),
    SunburstParams(**SMALL, origin="corners", rings=6),
    SunburstParams(**SMALL, origin="offset", rings=5, spoke_mm=1.5),
]


def hole_geoms(params: SunburstParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def burst_origin(params: SunburstParams) -> tuple[float, float]:
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    fx, fy = (0.5, 0.5) if params.origin == "center" else OFFSET
    return x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)


def spoke_lines(origin: tuple[float, float], rays: int, length: float = 500.0) -> np.ndarray:
    ox, oy = origin
    angles = 2 * math.pi * np.arange(rays) / rays
    return np.array([shapely.LineString([(ox, oy), (ox + length * math.cos(a), oy + length * math.sin(a))]) for a in angles])


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_valid_inside_inner_area_and_spoke_width_apart(params: SunburstParams) -> None:
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.covers(inner.buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.spoke_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("origin", ["center", "offset"])
def test_rays_stay_between_spokes_outside_the_hub(origin: str) -> None:
    params = SunburstParams(origin=origin)
    holes = hole_geoms(params)
    centre = burst_origin(params)
    distances = shapely.distance(holes[:, None], spoke_lines(centre, params.rays)[None, :])
    assert distances.min() >= params.spoke_mm / 2 - TOL
    assert shapely.distance(shapely.Point(centre), holes).min() >= params.hub_mm - TOL


def test_default_has_one_ray_per_wedge() -> None:
    params = SunburstParams()
    holes = hole_geoms(params)
    cx, cy = burst_origin(params)
    xy = shapely.get_coordinates(shapely.centroid(holes))
    wedges = np.floor(np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx) % (2 * math.pi) / (2 * math.pi / params.rays))
    assert len(holes) == params.rays
    assert len(set(wedges.astype(int))) == params.rays


def test_narrow_wedge_tips_near_the_hub_are_dropped() -> None:
    params = SunburstParams()
    holes = hole_geoms(params)
    nearest = shapely.distance(shapely.Point(burst_origin(params)), holes)
    # 72 rays with 2 mm spokes only fit a 1.5 mm gap ~40 mm out, well beyond the 12 mm hub
    assert nearest.min() > 3 * params.hub_mm
    assert nearest.max() < generate(params).meta["open_radius_mm"]


def test_corner_bursts_are_split_by_diagonal_spokes() -> None:
    params = SunburstParams(**SMALL, origin="corners")
    holes = hole_geoms(params)
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    diagonals = np.array([shapely.LineString([corners[0], corners[2]]), shapely.LineString([corners[1], corners[3]])])
    assert shapely.distance(holes[:, None], diagonals[None, :]).min() >= params.spoke_mm / 2 - TOL
    centre = ((x0 + x1) / 2, (y0 + y1) / 2)
    triangles = [shapely.Polygon([a, b, centre]) for a, b in zip(corners, corners[1:] + corners[:1], strict=True)]
    for corner, triangle in zip(corners, triangles, strict=True):
        inside = holes[shapely.covers(triangle, holes)]
        assert inside.size
        # each triangle fans out from its own corner: its rays avoid that corner's hub and spokes
        assert shapely.distance(shapely.Point(corner), inside).min() >= params.hub_mm - TOL
        assert shapely.distance(inside[:, None], spoke_lines(corner, params.rays)[None, :]).min() >= params.spoke_mm / 2 - TOL


def test_rings_cut_rays_into_bands() -> None:
    plain = SunburstParams(**SMALL)
    ringed = SunburstParams(**SMALL, rings=6)
    holes = hole_geoms(ringed)
    origin = shapely.Point(burst_origin(ringed))
    near = shapely.distance(origin, holes)
    far = np.array([shapely.hausdorff_distance(origin, h) for h in holes])
    assert len(holes) > 2 * len(generate(plain).holes)
    assert (far - near).max() <= ringed.rings - ringed.spoke_mm + 0.1


@pytest.mark.parametrize(
    "params",
    [SunburstParams(), SunburstParams(**SMALL, origin="corners"), SunburstParams(**SMALL, origin="offset", rings=8)],
    ids=ORIGINS,
)
def test_pattern_validates(params: SunburstParams) -> None:
    report = validate(
        rasterize(generate(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
    )
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"rays": 400, "hub_mm": 12.0}, r"use hub_mm >= 192\.9 or rays <= 75"),
        ({"spoke_mm": 1.0}, "min_feature"),
        ({"rings": 3}, "rings >= 4"),
        ({"rays": 1}, "rays >= 2"),
        ({"hub_mm": 50.0}, "no white ray"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(SunburstParams(**{**SMALL, **override}))


def test_default_meta() -> None:
    pattern = generate(SunburstParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "sunburst")
    assert pattern.meta == {
        "origin": "center",
        "rays": 72,
        "spoke_mm": 2.0,
        "hub_mm": 12.0,
        "rings": 0,
        "open_radius_mm": 40.1198,
    }
