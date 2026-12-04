import math
import re

import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import inner_box
from decor_plate.islamic import TILING_CONTACT_ANGLE_DEG, IslamicParams, generate, straps
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANTS = [
    IslamicParams(**SMALL),
    IslamicParams(**SMALL, tile_mm=20.0, contact_angle_deg=45.0),
    IslamicParams(**SMALL, strap_mm=2.5, contact_angle_deg=75.0, corner_mm=1.0),
    IslamicParams(**SMALL, tiling="hexagons"),
    IslamicParams(**SMALL, tiling="dodecagons"),
    IslamicParams(**SMALL, tiling="squares", contact_angle_deg=72.0),
]
NEW_TILINGS = ["hexagons", "dodecagons", "squares"]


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
    # Only the fillets of acute star valleys (radius min_feature / 2) may round off strap corners.
    assert shapely.covers(white.buffer(params.min_feature_mm / 2), holes).all()
    assert (shapely.area(shapely.difference(holes, white)) < 0.05 * shapely.area(holes)).all()


def assert_rotational_symmetry(params: IslamicParams, origin: Point, radius: float, order: int) -> None:
    disk = origin.buffer(radius, quad_segs=64)
    motif = hole_union(generate(params)).intersection(disk)
    assert motif.area > 0.2 * disk.area
    turned = affinity.rotate(motif, 360.0 / order, origin=origin)
    assert motif.symmetric_difference(turned).area < 0.02 * motif.area


def test_octagon_at_sheet_centre_has_eightfold_symmetry() -> None:
    params = IslamicParams(**SMALL)
    assert_rotational_symmetry(params, centre(params), 0.8 * params.tile_mm / 2, 8)


@pytest.mark.parametrize(("tiling", "order"), [("hexagons", 6), ("dodecagons", 12), ("squares", 4)])
def test_large_tile_at_sheet_centre_has_its_rotational_symmetry(tiling: str, order: int) -> None:
    params = IslamicParams(**SMALL, tiling=tiling)
    assert_rotational_symmetry(params, centre(params), 0.8 * params.tile_mm / 2, order)


def test_dodecagon_tiling_has_sixfold_rosettes_in_its_hexagons() -> None:
    # 4.6.12: a hexagon of edge e = tile tan 15 sits in each triangle of dodecagons, (tile + e) / sqrt 3 off centre.
    params = IslamicParams(**SMALL, tiling="dodecagons", tile_mm=40.0)
    edge = params.tile_mm * math.tan(math.pi / 12)
    origin = centre(params)
    hexagon = Point(origin.x + (params.tile_mm + edge) / 2, origin.y + (params.tile_mm + edge) / (2 * math.sqrt(3)))
    assert_rotational_symmetry(params, hexagon, 0.9 * edge * math.sqrt(3) / 2, 6)


@pytest.mark.parametrize("tiling", NEW_TILINGS)
def test_new_tiling_validates(tiling: str) -> None:
    pattern = generate(IslamicParams(tiling=tiling, width_mm=80.0, height_mm=60.0))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize("tiling", NEW_TILINGS)
def test_default_contact_angle_follows_the_tiling_and_explicit_angles_win(tiling: str) -> None:
    assert generate(IslamicParams(**SMALL, tiling=tiling)).meta["contact_angle_deg"] == TILING_CONTACT_ANGLE_DEG[tiling]
    assert generate(IslamicParams(**SMALL, tiling=tiling, contact_angle_deg=50.0)).meta["contact_angle_deg"] == 50.0


@pytest.mark.parametrize("tiling", ["octagons", "dodecagons"])
def test_steep_contact_angle_leaves_no_thin_black_wedges(tiling: str) -> None:
    # At 80 degrees the white regions beyond the star valleys close up, leaving sharp black wedges to fillet.
    pattern = generate(IslamicParams(**SMALL, tiling=tiling, contact_angle_deg=80.0))
    report = validate(rasterize(pattern, 300), 300, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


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
        "tiling": "octagons",
        "tile_mm": 30.0,
        "strap_mm": 2.0,
        "contact_angle_deg": 67.5,
        "corner_mm": 0.8,
        "holes": len(pattern.holes),
    }
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
