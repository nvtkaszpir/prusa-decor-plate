import math
import re

import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.kirikane import (
    CHAIN_STEP,
    CLOUD_LOBES,
    HISHI_ASPECT,
    SQUARE_SHARE,
    STRIP_SHARE,
    WAVE_PERIOD_SHARE,
    WAVE_SHARE,
    KirikaneParams,
    generate,
    strokes,
)
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
CX, CY = 40.0, 30.0
U = 20.0
LINE = 1.5
MOTIFS = ["kikko_hanabishi", "shippo_tsunagi", "kumo_tatewaku", "hishi_lattice", "kaku_tsunagi"]
SYMMETRIES = {
    "kikko_hanabishi": ("mirror_x", "mirror_y"),
    "shippo_tsunagi": ("mirror_x", "mirror_y"),
    "kumo_tatewaku": ("mirror_x",),
    "hishi_lattice": ("mirror_x", "mirror_y"),
    "kaku_tsunagi": ("rotate_180",),
}


def holes(motif: str) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(KirikaneParams(**SMALL, motif=motif)).holes]


def hole_at(hs: list[ShapelyPolygon], x: float, y: float) -> ShapelyPolygon:
    found = [h for h in hs if h.contains(Point(x, y))]
    assert len(found) == 1, f"expected one hole at ({x}, {y}), found {len(found)}"
    return found[0]


def size(hole: ShapelyPolygon) -> tuple[float, float]:
    x0, y0, x1, y1 = hole.bounds
    return x1 - x0, y1 - y0


@pytest.mark.parametrize("motif", MOTIFS)
def test_motif_validates(motif: str) -> None:
    pattern = generate(KirikaneParams(**SMALL, motif=motif))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("motif", MOTIFS)
def test_lines_and_frame_form_one_connected_polygon(motif: str) -> None:
    params = KirikaneParams(**SMALL, motif=motif)
    sheet = shapely.box(0.0, 0.0, params.width_mm, params.height_mm)
    frame = sheet.difference(inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(-1e-3, join_style="mitre"))
    assert shapely.union_all([frame, strokes(params).intersection(sheet)]).geom_type == "Polygon"


@pytest.mark.parametrize("motif", MOTIFS)
def test_lattice_is_symmetric_about_the_sheet_centre(motif: str) -> None:
    cut = shapely.union_all(holes(motif))
    for symmetry in SYMMETRIES[motif]:
        if symmetry == "rotate_180":
            image = affinity.rotate(cut, 180, origin=(CX, CY))
        else:
            image = affinity.scale(cut, -1 if symmetry == "mirror_x" else 1, -1 if symmetry == "mirror_y" else 1, origin=(CX, CY))
        assert cut.symmetric_difference(image).area < 0.002 * cut.area, symmetry


def test_kikko_hexagon_holds_a_four_petal_diamond_on_stems() -> None:
    hs = holes("kikko_hanabishi")
    a, b = 0.28 * U, 0.33 * U
    petals = [hole_at(hs, CX + dx, CY + dy) for dx, dy in ((a / 2, 0), (-a / 2, 0), (0, b / 2), (0, -b / 2))]
    assert len({id(p) for p in petals}) == 4
    # quadrants between the diamond and the hexagon are split by the stems and larger than the petals
    quadrants = [hole_at(hs, CX + sx * 0.3 * U, CY + sy * 0.25 * U) for sx in (1, -1) for sy in (1, -1)]
    assert len({id(q) for q in quadrants}) == 4
    assert min(q.area for q in quadrants) > 2 * max(p.area for p in petals)
    # the hexagon is the next cell boundary: a point beyond its right side lies in another hexagon's cell
    assert all(not q.contains(Point(CX + 0.55 * U, CY)) for q in quadrants)


def test_shippo_circles_leave_four_pointed_stars_and_lenses() -> None:
    hs = holes("shippo_tsunagi")
    r = U / 2
    star = hole_at(hs, CX, CY)
    width, height = size(star)
    assert width == pytest.approx(height, abs=0.05)
    lens = hole_at(hs, CX + r / 2, CY + r / 2)
    assert lens.centroid.distance(Point(CX + r / 2, CY + r / 2)) < 0.05
    rect = lens.minimum_rotated_rectangle
    sides = sorted(shapely.LineString(rect.exterior.coords[i : i + 2]).length for i in range(2))
    assert sides[1] > 2 * sides[0]
    assert star.area > lens.area


def test_tatewaku_strips_swell_and_pinch_with_a_cloud_in_every_swelling() -> None:
    hs = holes("kumo_tatewaku")
    h = STRIP_SHARE * U
    period = WAVE_PERIOD_SHARE * U
    # the middle strip pinches at the sheet centre to 2 * (1/2 - WAVE_SHARE) strip pitches between line centres
    pinch = hole_at(hs, CX, CY)
    across = pinch.intersection(shapely.LineString([(CX - h, CY), (CX + h, CY)])).length
    assert across == pytest.approx((1 - 2 * WAVE_SHARE) * h - LINE, abs=0.1)
    # and swells half a wave below, where a cloud sits on a base line: the lobed cloud is a hole of its own
    dx, dy, radius = CLOUD_LOBES[0]
    cloud = hole_at(hs, CX + dx * h, CY + period / 2 + dy * h)
    width, _ = size(cloud)
    assert cloud.area < pinch.area
    assert width > 2 * radius * h
    # below the cloud's base line the swollen strip is wider than the pinch (lines cut on the slant look wider)
    y = CY + period / 2 + 0.3 * h
    below = hole_at(hs, CX, y).intersection(shapely.LineString([(CX - h, y), (CX + h, y)])).length
    assert below == pytest.approx(h - 2 * WAVE_SHARE * h * math.cos(2 * math.pi * (y - CY) / period) - LINE, abs=0.4)


def test_hishi_diamonds_hold_a_smaller_diamond_tied_to_the_side_corners() -> None:
    hs = holes("hishi_lattice")
    v = HISHI_ASPECT * U
    inner = hole_at(hs, CX, CY)
    width, height = size(inner)
    assert inner.centroid.distance(Point(CX, CY)) < 0.05
    assert 0.6 < height / width < 0.9  # lying diamond, HISHI_ASPECT before the line inset
    upper, lower = hole_at(hs, CX, CY - 0.35 * v), hole_at(hs, CX, CY + 0.35 * v)
    assert upper is not lower and upper.area == pytest.approx(lower.area, rel=0.01)
    # the side stems split the ring between the diamonds into an upper and a lower chevron
    assert not upper.contains(Point(CX + 0.35 * U, CY))
    assert upper.area > inner.area


def test_kaku_squares_link_corner_over_corner_into_diagonal_chains() -> None:
    hs = holes("kaku_tsunagi")
    s = SQUARE_SHARE * U
    step = CHAIN_STEP * U
    square = hole_at(hs, CX, CY)
    width, height = size(square)
    assert width == pytest.approx(s - LINE, abs=0.1) and height == pytest.approx(s - LINE, abs=0.1)
    # notched at the two corners linked to the chain neighbours only
    x0, y0, x1, y1 = square.bounds
    assert not square.contains(Point(x1 - 0.5, y1 - 0.5)) and not square.contains(Point(x0 + 0.5, y0 + 0.5))
    assert square.contains(Point(x1 - 0.5, y0 + 0.5)) and square.contains(Point(x0 + 0.5, y1 - 0.5))
    overlap = hole_at(hs, CX + step / 2, CY + step / 2)
    assert max(size(overlap)) == pytest.approx(s - step - LINE, abs=0.1)
    assert hole_at(hs, CX + step, CY + step).area == pytest.approx(square.area, rel=0.01)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"unit_mm": 0.0}, "unit_mm must be > 0"),
        ({"unit_mm": 30.0}, "unit_mm <= "),
        ({"unit_mm": 8.0}, "unit_mm >= "),
        ({"unit_mm": 20.0, "line_mm": 5.0}, "unit_mm >= "),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(KirikaneParams(**{**SMALL, **override}))


@pytest.mark.parametrize("motif", MOTIFS)
def test_suggested_unit_is_feasible(motif: str) -> None:
    with pytest.raises(ValueError, match=r"unit_mm >= ([\d.]+)") as error:
        generate(KirikaneParams(**SMALL, motif=motif, unit_mm=8.0))
    suggested = float(re.search(r"unit_mm >= ([\d.]+)", str(error.value)).group(1))
    pattern = generate(KirikaneParams(**SMALL, motif=motif, unit_mm=suggested))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_meta_and_validation() -> None:
    pattern = generate(KirikaneParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "kirikane")
    assert pattern.meta == {"motif": "shippo_tsunagi", "unit_mm": 20.0, "line_mm": 1.5, "holes": len(pattern.holes)}
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
