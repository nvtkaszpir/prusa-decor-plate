import re

import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import inner_box
from decor_plate.islamic import IslamicParams, generate, straps
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANTS = [
    IslamicParams(**SMALL),
    IslamicParams(**SMALL, tile_mm=20.0, contact_angle_deg=45.0),
    IslamicParams(**SMALL, strap_mm=2.5, contact_angle_deg=75.0, corner_mm=1.0),
]


def hole_union(pattern: Pattern) -> BaseGeometry:
    return shapely.union_all([ShapelyPolygon(h) for h in pattern.holes])


def centre(params: IslamicParams) -> Point:
    return Point(params.width_mm / 2, params.height_mm / 2)


@pytest.mark.parametrize("params", VARIANTS)
def test_straps_and_frame_form_one_connected_polygon(params: IslamicParams) -> None:
    sheet = shapely.box(0.0, 0.0, params.width_mm, params.height_mm)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    # The frame band reaches TOL into the inner area so float noise at the clip line cannot split it.
    frame = sheet.difference(inner.buffer(-TOL, join_style="mitre"))
    assert shapely.union_all([frame, straps(params)]).geom_type == "Polygon"


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_lie_between_straps(params: IslamicParams) -> None:
    pattern = generate(params)
    assert pattern.holes
    white = inner_box(params.width_mm, params.height_mm, params.frame_mm).difference(straps(params))
    holes = [ShapelyPolygon(h) for h in pattern.holes]
    assert shapely.is_valid(holes).all()
    assert shapely.covers(white.buffer(TOL), holes).all()


def test_octagon_at_sheet_centre_has_eightfold_symmetry() -> None:
    params = IslamicParams(**SMALL)
    origin = centre(params)
    disk = origin.buffer(0.8 * params.tile_mm / 2, quad_segs=64)
    motif = hole_union(generate(params)).intersection(disk)
    assert motif.area > 0.2 * disk.area
    turned = affinity.rotate(motif, 45.0, origin=origin)
    assert motif.symmetric_difference(turned).area < 0.02 * motif.area


def test_steeper_contact_angle_slims_the_central_star() -> None:
    def star_area(angle: float) -> float:
        params = IslamicParams(**SMALL, contact_angle_deg=angle)
        (star,) = [h for h in map(ShapelyPolygon, generate(params).holes) if h.contains(centre(params))]
        return star.area

    assert star_area(55.0) > star_area(67.5) > star_area(80.0)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"strap_mm": 1.0}, "min_feature"),
        ({"contact_angle_deg": 0.0}, "contact_angle_deg"),
        ({"contact_angle_deg": 90.0}, "contact_angle_deg"),
        ({"tile_mm": 0.0}, "tile_mm must be > 0"),
        ({"corner_mm": -1.0}, "corner_mm"),
        ({"width_mm": 10.0}, "inner area"),
        ({"tile_mm": 6.0}, "tile_mm >= "),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(IslamicParams(**{**SMALL, **override}))


def test_suggested_tile_size_is_feasible() -> None:
    with pytest.raises(ValueError, match=r"tile_mm >= ([\d.]+)") as error:
        generate(IslamicParams(**SMALL, tile_mm=6.0))
    suggested = float(re.search(r"tile_mm >= ([\d.]+)", str(error.value)).group(1))
    assert generate(IslamicParams(**SMALL, tile_mm=suggested)).holes


def test_default_sheet_meta_and_validation() -> None:
    pattern = generate(IslamicParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "islamic")
    assert pattern.meta == {
        "tile_mm": 30.0,
        "strap_mm": 2.0,
        "contact_angle_deg": 67.5,
        "corner_mm": 0.8,
        "holes": len(pattern.holes),
    }
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
