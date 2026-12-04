import math
import re
import typing

import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.tracery import (
    MIN_LIGHT_GAPS,
    OGEE_RISE,
    PANEL_UPPER,
    ROSE_BAYS,
    ROSE_RIM,
    ROSE_RING,
    SPRINGING,
    SUPERMULLION_SHARE,
    Style,
    TraceryParams,
    drawing,
    generate,
)
from decor_plate.validate import validate

STYLES = typing.get_args(Style)
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
FRAME = 5.0


def hole_geoms(pattern: Pattern) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in pattern.holes]


def hole_at(pattern: Pattern, x: float, y: float) -> ShapelyPolygon:
    return next(h for h in hole_geoms(pattern) if h.contains(Point(x, y)))


def same_shape(a: BaseGeometry, b: BaseGeometry, share: float = 0.02) -> bool:
    return a.symmetric_difference(b).area < share * a.area


def congruence_classes(areas: list[float]) -> list[list[float]]:
    """Groups of areas equal within 1 %."""
    groups: list[list[float]] = []
    for area in sorted(areas):
        if groups and area <= groups[-1][0] * 1.01:
            groups[-1].append(area)
        else:
            groups.append([area])
    return groups


def bay_and_row(pattern: Pattern) -> tuple[float, float]:
    """Drawn bay width and row height of an unclipped layout (whole rows fit the inner height)."""
    w = pattern.meta["bay_mm"] * (ROSE_BAYS if pattern.meta["style"] == "rose_grid" else 1.0)
    return w, (pattern.height_mm - 2 * FRAME) / pattern.meta["rows"]


@pytest.mark.parametrize("style", STYLES)
def test_style_validates(style: str) -> None:
    pattern = generate(TraceryParams(style=style, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_meta_and_validation() -> None:
    pattern = generate(TraceryParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "tracery")
    # Six whole bays across the 244 mm inner width, five rows of reticulation units.
    assert pattern.meta == {
        "style": "reticulated",
        "bay_mm": round(244 / 6, 4),
        "bar_mm": 2.0,
        "bays": 6,
        "rows": 5,
        "holes": len(pattern.holes),
    }
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_whole_bays_fit_and_no_glass_specks(style: str) -> None:
    params = TraceryParams(style=style, width_mm=130.0, height_mm=110.0)
    pattern = generate(params)
    unit = ROSE_BAYS if style == "rose_grid" else 1.0
    assert pattern.meta["bays"] * pattern.meta["bay_mm"] * unit == pytest.approx(120.0, abs=1e-3)
    areas = [h.area for h in hole_geoms(pattern)]
    assert areas
    assert min(areas) >= MIN_LIGHT_GAPS * params.min_gap_mm**2


@pytest.mark.parametrize("style", STYLES)
def test_generation_is_deterministic(style: str) -> None:
    params = TraceryParams(style=style, **SMALL)
    assert generate(params) == generate(params)


def test_geometric_head_circle_holds_a_quatrefoil_and_spandrels_trefoils() -> None:
    pattern = generate(TraceryParams(style="geometric", width_mm=120.0, height_mm=120.0))
    w, h = bay_and_row(pattern)
    # Middle bay of the top row: the head circle (radius w/4) sits sqrt(5) w/4 above the springing.
    mid, springing = FRAME + 1.5 * w, FRAME + SPRINGING * w
    centre = (mid, springing - math.sqrt(5) * w / 4)
    quatrefoil = hole_at(pattern, *centre)
    for turns in (1, 2, 3):
        assert same_shape(quatrefoil, affinity.rotate(quatrefoil, 90 * turns, origin=centre))
    # Four lobes and four rounded cusps: clearly smaller than the circle, but not a square.
    assert quatrefoil.area < 0.8 * math.pi * (w / 4) ** 2
    assert not same_shape(quatrefoil, affinity.rotate(quatrefoil, 45, origin=centre), 0.05)
    # Spandrel circle between the arches of bays 0 and 1, tangent to the top transom.
    rc = (SPRINGING * w) ** 2 / (2 * (SPRINGING * w + w))
    spandrel = (FRAME + w, FRAME + rc)
    trefoil = hole_at(pattern, *spandrel)
    assert same_shape(trefoil, affinity.rotate(trefoil, 120, origin=spandrel))
    assert same_shape(trefoil, affinity.rotate(trefoil, 240, origin=spandrel))
    # Two trefoil-headed lancets per bay, mirror images of each other.
    shaft = (springing + FRAME + h) / 2
    left, right = hole_at(pattern, mid - w / 4, shaft), hole_at(pattern, mid + w / 4, shaft)
    assert same_shape(left, affinity.scale(right, -1, 1, origin=(mid, shaft)))


def test_reticulated_units_form_a_staggered_net_of_cusped_ogees() -> None:
    pattern = generate(TraceryParams(style="reticulated", width_mm=160.0, height_mm=160.0))
    w, h = bay_and_row(pattern)
    # Unit tops sit on (x0 + i w/2, y0 + j h/2) with i + j even; take one inside the sheet and its diagonal neighbour.
    centre = (FRAME + 1.5 * w, FRAME + h)
    unit = hole_at(pattern, *centre)
    neighbour = hole_at(pattern, centre[0] + w / 2, centre[1] + h / 2)
    assert same_shape(unit, affinity.translate(neighbour, -w / 2, -h / 2))
    assert same_shape(unit, affinity.scale(unit, -1, 1, origin=centre))
    assert same_shape(unit, affinity.scale(unit, 1, -1, origin=centre))
    x0, y0, x1, y1 = unit.bounds
    assert y1 - y0 > x1 - x0  # taller than wide, pointed top and bottom
    # The ogee points reach almost to the net nodes; the swelling sides almost to the side nodes.
    assert y1 - y0 > 0.75 * h
    assert x1 - x0 > 0.75 * w
    # Cusps: the stone between the foils takes a clear share of the glass the ogee bars alone would leave.
    params = TraceryParams(style="reticulated", width_mm=160.0, height_mm=160.0)
    ogee_bars = shapely.union_all([shapely.LineString(pts).buffer(params.bar_mm / 2) for pts, _ in drawing(params).lines])
    plain = next(g for g in ogee_bars.envelope.difference(ogee_bars).geoms if g.contains(Point(centre)))
    assert unit.area < 0.93 * plain.area


def test_flowing_bay_head_is_mirror_symmetric_with_a_central_soufflet() -> None:
    pattern = generate(TraceryParams(style="flowing", width_mm=120.0, height_mm=120.0))
    w, _ = bay_and_row(pattern)
    x, springing = FRAME + w, FRAME + SPRINGING * w
    mid = x + w / 2
    head = shapely.box(x, FRAME, x + w, springing)
    glass = shapely.union_all(hole_geoms(pattern)).intersection(head)
    assert same_shape(glass, affinity.scale(glass, -1, 1, origin=(mid, 0)))
    # The soufflet runs from below the ogee points of the two lights up towards the arch apex.
    soufflet = hole_at(pattern, mid, springing - 0.45 * w)
    sx0, sy0, sx1, sy1 = soufflet.bounds
    assert sy1 - sy0 > 1.2 * (sx1 - sx0)
    assert sy1 > springing - OGEE_RISE * w
    assert sy0 < springing - 0.6 * w
    # Mouchettes and daggers: at least two separate lights on each side between the soufflet and the arch.
    sides = [h for h in hole_geoms(pattern) if head.contains(h) and h.centroid.x < mid - w / 8 and h.centroid.y < springing - OGEE_RISE * w]
    assert len(sides) >= 2


def test_perpendicular_bays_have_supermullions_and_panel_grid() -> None:
    params = TraceryParams(style="perpendicular", width_mm=130.0, height_mm=130.0)
    pattern = generate(params)
    w, h = bay_and_row(pattern)
    holes = hole_geoms(pattern)
    pw = w / 3
    for k in (1, 2):
        half = SUPERMULLION_SHARE * params.bar_mm / 2 - 0.05
        strip = shapely.box(FRAME + k * w - half, FRAME, FRAME + k * w + half, FRAME + h)
        assert not any(hole.intersects(strip) for hole in holes)
    # Six short panels per bay above the transom, three tall lights below and three quatrefoils; within each
    # set the lights next to a supermullion are a little narrower, the others congruent.
    upper = shapely.LineString([(FRAME, FRAME + 0.9 * PANEL_UPPER * pw), (FRAME + 3 * w, FRAME + 0.9 * PANEL_UPPER * pw)])
    lower = shapely.LineString([(FRAME, FRAME + h - 2 * pw), (FRAME + 3 * w, FRAME + h - 2 * pw)])
    frieze = shapely.LineString([(FRAME, FRAME + h - pw / 2), (FRAME + 3 * w, FRAME + h - pw / 2)])
    for line, count in ((upper, 18), (lower, 9), (frieze, 9)):
        crossing = [hole.area for hole in holes if hole.intersects(line)]
        assert len(crossing) == count
        assert len(congruence_classes(crossing)) <= 2
    tall = min((hole for hole in holes if hole.intersects(lower)), key=lambda g: g.centroid.x)
    tx0, ty0, tx1, ty1 = tall.bounds
    assert ty1 - ty0 > 2.5 * (tx1 - tx0)


def test_rose_grid_roses_and_fillers() -> None:
    pattern = generate(TraceryParams(style="rose_grid", width_mm=150.0, height_mm=150.0))
    w, h = bay_and_row(pattern)
    assert w == pytest.approx(h)
    centre = (FRAME + w / 2, FRAME + h / 2)
    hub = hole_at(pattern, *centre)
    for turns in range(1, 8):
        assert same_shape(hub, affinity.rotate(hub, 45 * turns, origin=centre))
    # Eight congruent round ring lights, centred midway between the hub and the inner edge of the rim.
    rim = ROSE_RIM * w / 2
    s = math.sin(math.pi / ROSE_RING)
    at = (rim + rim * (1 - s) / (1 + s)) / 2
    ring = [g for g in hole_geoms(pattern) if abs(Point(centre).distance(g.centroid) - at) < 0.5]
    assert len(ring) == 8
    areas = [g.area for g in ring]
    assert max(areas) < 1.01 * min(areas)
    assert all(g.area > 0.95 * shapely.minimum_bounding_circle(g).area for g in ring)
    # A quatrefoiled filler between four roses.
    corner = (FRAME + w, FRAME + h)
    filler = hole_at(pattern, *corner)
    for turns in (1, 2, 3):
        assert same_shape(filler, affinity.rotate(filler, 90 * turns, origin=corner))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"bar_mm": 1.0}, "min_feature"),
        ({"bay_mm": 20.0}, "bay_mm >= "),
        ({"bay_mm": 30.0, "bar_mm": 3.0}, "bay_mm >= "),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(TraceryParams(**{**SMALL, **override}))


@pytest.mark.parametrize("style", STYLES)
def test_suggested_bay_is_feasible(style: str) -> None:
    with pytest.raises(ValueError, match=r"bay_mm >= ([\d.]+)") as error:
        generate(TraceryParams(style=style, bay_mm=10.0, **SMALL))
    suggested = float(re.search(r"bay_mm >= ([\d.]+)", str(error.value)).group(1))
    pattern = generate(TraceryParams(style=style, bay_mm=suggested, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)
