import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.sunburst import (
    OFFSET,
    PINWHEEL_PITCH,
    STAR_SHORT,
    SunburstParams,
    fork_radius,
    generate,
    tiers,
    wedge_open,
)
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0, "rays": 24, "hub_mm": 6.0}
ORIGINS = ("center", "corners", "offset")
STYLES = ("starburst", "pinwheel")

VARIANTS = [
    SunburstParams(),
    *(SunburstParams(**SMALL, origin=origin) for origin in ORIGINS),
    SunburstParams(**SMALL, origin="corners", rings=6),
    SunburstParams(**SMALL, origin="offset", rings=5, spoke_mm=1.5),
    *(SunburstParams(**SMALL, style=style) for style in STYLES),
    SunburstParams(**SMALL, style="pinwheel", origin="corners", rings=8),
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


def wedge(origin: tuple[float, float], angle: float, pitch: float, length: float = 500.0) -> ShapelyPolygon:
    ox, oy = origin
    return shapely.Polygon(
        [(ox, oy), *((ox + length * math.cos(a), oy + length * math.sin(a)) for a in (angle, angle + pitch))]
    )


def test_starburst_tiers_shrink_the_hub() -> None:
    params = SunburstParams(style="starburst")
    assert tiers(params) == [18, 36, 72]
    holes = hole_geoms(params)
    # 18 straight rays open inside the 12 mm hub, so white starts right at it (72 rays only open ~40 mm out)
    assert shapely.distance(shapely.Point(burst_origin(params)), holes).min() < params.hub_mm + 1.0
    assert shapely.distance(holes[:, None], spoke_lines(burst_origin(params), 18)[None, :]).min() >= params.spoke_mm / 2 - TOL


def test_starburst_rays_alternate_long_and_short() -> None:
    params = SunburstParams(**SMALL, style="starburst")
    white = shapely.union_all(hole_geoms(params))
    origin = burst_origin(params)
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    length = max(math.hypot(x - origin[0], y - origin[1]) for x in (x0, x1) for y in (y0, y1)) + params.spoke_mm
    opens = fork_radius(params.rays, params)
    short = opens + STAR_SHORT * (length - opens)
    outside = shapely.box(x0, y0, x1, y1).difference(shapely.Point(origin).buffer(short + 0.05, quad_segs=64))
    inside = shapely.Point(origin).buffer(short)
    pitch = 2 * math.pi / params.rays
    for i in range(params.rays):
        sector = wedge(origin, i * pitch, pitch)
        assert white.intersection(sector).intersection(inside).area > 1.0
        far = white.intersection(sector).intersection(outside).area
        if i % 2:
            assert far == pytest.approx(0.0, abs=TOL)
        elif sector.intersection(outside).area > 10.0:
            assert far > 1.0


def test_pinwheel_rays_follow_log_spirals() -> None:
    params = SunburstParams(**SMALL, style="pinwheel")
    base = tiers(params)[0]
    assert tiers(params) == [6, 12, 24]
    holes = hole_geoms(params)
    ox, oy = burst_origin(params)
    radii = np.geomspace(params.hub_mm, 100.0, 2000)
    twist = math.tan(PINWHEEL_PITCH) * np.log(radii / params.hub_mm)
    spirals = np.array(
        [shapely.LineString(np.column_stack([ox + radii * np.cos(a + twist), oy + radii * np.sin(a + twist)]))
         for a in 2 * math.pi * np.arange(base) / base]
    )
    assert shapely.distance(holes[:, None], spirals[None, :]).min() >= params.spoke_mm / 2 - 0.01
    # the rays really curve: straight spokes at the same angles cross the white arms
    assert shapely.intersects(holes[:, None], spoke_lines((ox, oy), base)[None, :]).any()
    assert shapely.distance(shapely.Point(ox, oy), holes).min() < wedge_open(base, params) + params.spoke_mm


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


@pytest.mark.parametrize("style", STYLES)
def test_style_validates(style: str) -> None:
    params = SunburstParams(style=style, width_mm=80.0, height_mm=60.0)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"rays": 400, "hub_mm": 12.0}, r"use hub_mm >= 192\.9 or rays <= 75"),
        ({"spoke_mm": 1.0}, "min_feature"),
        ({"rings": 3}, "rings >= 4"),
        ({"rays": 1}, "rays >= 2"),
        ({"hub_mm": 50.0}, "no white ray"),
        ({"style": "starburst", "rays": 25}, "even rays >= 4"),
        ({"style": "pinwheel", "rays": 75}, "more factors of 2"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(SunburstParams(**{**SMALL, **override}))


def test_default_meta() -> None:
    pattern = generate(SunburstParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "sunburst")
    assert pattern.meta == {
        "origin": "center",
        "style": "straight",
        "rays": 72,
        "spoke_mm": 2.0,
        "hub_mm": 12.0,
        "rings": 0,
        "open_radius_mm": 40.1198,
    }
