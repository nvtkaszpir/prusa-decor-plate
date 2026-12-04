import math

import numpy as np
import pytest
import shapely
from shapely import Point, box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import frame_rects, inner_bounds
from decor_plate.hilbert import d2xy
from decor_plate.infillcurve import InfillcurveParams, generate, hilbert_layout, octagram_vertices, strokes
from decor_plate.render import rasterize
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
PORTRAIT = {"width_mm": 60.0, "height_mm": 80.0}
FULL: dict[str, float] = {}
PATTERNS = ("concentric", "archimedean_chords", "octagram_spiral", "hilbert_curve")


def white(params: InfillcurveParams) -> shapely.Geometry:
    return shapely.union_all([ShapelyPolygon(h) for h in generate(params).holes])


def centre(params: InfillcurveParams) -> tuple[float, float]:
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    return (x0 + x1) / 2, (y0 + y1) / 2


@pytest.mark.parametrize("pattern", PATTERNS)
def test_small_sheet_validates(pattern: str) -> None:
    report = validate(rasterize(generate(InfillcurveParams(pattern=pattern, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_defaults_validate() -> None:
    pattern = generate(InfillcurveParams())
    assert pattern.name == "infillcurve"
    assert pattern.meta == {"pattern": "octagram_spiral", "spacing_mm": 4.0, "line_mm": 1.8}
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("size", [SMALL, PORTRAIT, FULL])
@pytest.mark.parametrize("pattern", PATTERNS)
def test_strokes_and_material_are_one_region_with_the_frame(pattern: str, size: dict[str, float]) -> None:
    params = InfillcurveParams(pattern=pattern, **size)
    frame = [ShapelyPolygon(r) for r in frame_rects(params.width_mm, params.height_mm, params.frame_mm)]
    network = shapely.union_all([strokes(params), *frame])
    assert network.geom_type == "Polygon"
    material = box(0, 0, params.width_mm, params.height_mm).difference(white(params))
    assert material.geom_type == "Polygon"


def test_concentric_rings_step_inwards_at_the_spacing() -> None:
    params = InfillcurveParams(pattern="concentric", **SMALL)
    holes = white(params)
    _, cy = centre(params)
    # 50 mm inner height: six rings with centre lines inset 3.1 + 4k, white gaps 2.2 mm between them
    rings = [5 + 3.1 + 4 * k for k in range(6)]
    assert not any(holes.intersects(Point(x, cy)) for x in rings)
    assert all(holes.contains(Point(x, cy)) for x in [5 + 1.1, *(r + 2 for r in rings[:-1])])


def test_concentric_connector_runs_down_the_centre_to_the_core_bar() -> None:
    params = InfillcurveParams(pattern="concentric")
    holes = white(params)
    cx, cy = centre(params)
    _, y0, _, _ = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    between = [y0 + 3.1 + 4 * k + 2 for k in range(28)]
    assert not any(holes.intersects(Point(cx, y)) for y in [*between, cy])
    assert all(holes.contains(Point(cx + 1.5, y)) for y in between)
    # 241 mm inner height: 29 rings (last inset 115.1 mm) and a centre bar 1.8 mm wide at inset 120.5 mm
    assert holes.contains(Point(cx + 5, cy - 2.7))
    assert not holes.intersects(Point(cx + 2, cy))


def test_archimedean_turns_are_spacing_apart_along_a_ray() -> None:
    params = InfillcurveParams(pattern="archimedean_chords", **SMALL)
    holes = white(params)
    cx, cy = centre(params)
    s = params.spacing_mm
    assert not any(holes.intersects(Point(cx + s * (1 + k), cy)) for k in range(8))
    assert all(holes.contains(Point(cx + s * (1.5 + k), cy)) for k in range(7))


def test_octagram_spiral_turns_are_eight_pointed_stars_spacing_apart() -> None:
    params = InfillcurveParams()
    v = octagram_vertices(inner_bounds(params.width_mm, params.height_mm, params.frame_mm), params)
    a, c = v[:-2] - v[1:-1], v[2:] - v[1:-1]
    angles = np.degrees(np.arccos((a * c).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(c, axis=1)))
    # {8/3} star: 90 degree notches alternate with 45 degree tips, 16 vertices per turn
    np.testing.assert_allclose(angles[32::2], 45.0, atol=0.2)
    np.testing.assert_allclose(angles[33::2], 90.0, atol=0.2)
    edges = shapely.linestrings(np.stack([v[:-1], v[1:]], axis=1))
    gaps = shapely.distance(edges[16:-16], edges[32:])
    assert gaps.min() >= 0.9 * params.spacing_mm
    assert gaps.max() <= 1.1 * params.spacing_mm


def test_octagram_spiral_notches_on_the_axis_are_material_with_white_between() -> None:
    params = InfillcurveParams(**SMALL)
    holes = white(params)
    cx, cy = centre(params)
    step = math.sqrt(2) * params.spacing_mm
    assert not any(holes.intersects(Point(cx + step * k, cy)) for k in range(1, 7))
    assert all(holes.contains(Point(cx + step * (k + 0.5), cy)) for k in range(1, 6))


def test_hilbert_curve_links_exactly_the_consecutive_cells() -> None:
    params = InfillcurveParams(pattern="hilbert_curve", **SMALL)
    holes = white(params)
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    order, ox, oy = hilbert_layout((x0, y0, x1, y1), params)
    n, s = 1 << order, params.spacing_mm
    assert (n // 2) * s < max(x1 - x0, y1 - y0) <= n * s
    index = {d2xy(order, d): d for d in range(n * n)}
    checked = 0
    for (x, y), d in index.items():
        for nx, ny in ((x + 1, y), (x, y + 1)):
            if (nx, ny) not in index:
                continue
            mid = Point(ox + (x + nx + 1) / 2 * s, oy + (y + ny + 1) / 2 * s)
            if not box(x0 + s, y0 + s, x1 - s, y1 - s).contains(mid):
                continue
            checked += 1
            assert holes.intersects(mid) != (abs(index[nx, ny] - d) == 1)
    assert checked > 100


def test_thin_line_raises() -> None:
    with pytest.raises(ValueError, match="min feature"):
        generate(InfillcurveParams(line_mm=1.2))


@pytest.mark.parametrize("pattern", PATTERNS)
def test_tight_spacing_raises(pattern: str) -> None:
    with pytest.raises(ValueError, match="spacing_mm"):
        generate(InfillcurveParams(pattern=pattern, spacing_mm=3.0))


def test_concentric_without_room_for_a_ring_raises() -> None:
    with pytest.raises(ValueError, match="concentric ring"):
        generate(InfillcurveParams(pattern="concentric", width_mm=40.0, height_mm=15.0))


def test_unknown_pattern_raises() -> None:
    with pytest.raises(ValueError, match="pattern"):
        generate(InfillcurveParams(pattern="gyroid"))  # type: ignore[arg-type]
