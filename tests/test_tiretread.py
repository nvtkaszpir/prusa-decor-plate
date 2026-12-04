import math

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.tiretread import TiretreadParams, generate
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
TREADS = ["summer", "winter", "all_season", "offroad", "tractor", "motorcycle"]


def hole_geoms(params: TiretreadParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


@pytest.mark.parametrize("tread", TREADS)
def test_small_sheet_validates(tread: str) -> None:
    report = validate(rasterize(generate(TiretreadParams(tread=tread, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_full_sheet_default_validates() -> None:
    report = validate(rasterize(generate(TiretreadParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("tread", TREADS)
def test_angled_tracks_validate(tread: str) -> None:
    params = TiretreadParams(tread=tread, angle_deg=30.0, **SMALL)
    assert validate(rasterize(generate(params), 200), 200, **SMALL).ok


@pytest.mark.parametrize("angle", [0.0, 30.0])
@pytest.mark.parametrize("tread", TREADS)
def test_tread_repeats_by_pitch_along_track(tread: str, angle: float) -> None:
    params = TiretreadParams(tread=tread, angle_deg=angle, width_mm=160.0, height_mm=120.0)
    white = shapely.union_all(hole_geoms(params))
    a = math.radians(angle)
    shift = (params.pitch_mm * math.cos(a), params.pitch_mm * math.sin(a))
    window = shapely.box(40.0, 30.0, 100.0, 80.0)
    here = white.intersection(window)
    there = affinity.translate(white.intersection(affinity.translate(window, *shift)), -shift[0], -shift[1])
    assert here.area > 0.2 * window.area
    assert here.symmetric_difference(there).area < 0.005 * here.area
    half = affinity.translate(white.intersection(affinity.translate(window, shift[0] / 2, shift[1] / 2)), -shift[0] / 2, -shift[1] / 2)
    assert here.symmetric_difference(half).area > 0.05 * here.area  # the pitch is the true period, not half of it


@pytest.mark.parametrize("angle", [0.0, 30.0])
@pytest.mark.parametrize("tread", TREADS)
def test_tracks_are_black_separated_bands_along_angle(tread: str, angle: float) -> None:
    """Every hole lies within one track band, and the bands are separated by black along ``angle``."""
    params = TiretreadParams(tread=tread, angle_deg=angle, width_mm=160.0, height_mm=120.0)
    a = math.radians(angle)
    holes = hole_geoms(params)
    rotated = [affinity.rotate(h, -angle, origin=(0, 0)) for h in holes]
    spans = np.array([np.ptp(shapely.get_coordinates(h)[:, 1]) for h in rotated])
    assert spans.max() <= params.track_mm + 1e-3
    # the middle of the black band between the central track and its neighbour crosses no hole
    v_mid = params.track_mm / 2 + max(params.min_feature_mm, 0.2 * params.track_mm) / 2
    cx, cy = params.width_mm / 2 - v_mid * math.sin(a), params.height_mm / 2 + v_mid * math.cos(a)
    d = (200 * math.cos(a), 200 * math.sin(a))
    line = shapely.LineString([(cx - d[0], cy - d[1]), (cx + d[0], cy + d[1])])
    assert not shapely.intersects(holes, line).any()


def test_tractor_lugs_do_not_meet_across_centre() -> None:
    params = TiretreadParams(tread="tractor", width_mm=160.0, height_mm=120.0)
    holes = hole_geoms(params)
    cy = params.height_mm / 2
    centre_line = shapely.LineString([(0, cy), (params.width_mm, cy)])
    assert not shapely.intersects(holes, centre_line).any()


def test_offroad_has_wider_voids_than_summer() -> None:
    offroad = hole_geoms(TiretreadParams(tread="offroad", **SMALL))
    summer = hole_geoms(TiretreadParams(tread="summer", **SMALL))
    assert shapely.area(offroad).sum() < shapely.area(summer).sum()


def test_deterministic() -> None:
    assert generate(TiretreadParams(tread="all_season", **SMALL)) == generate(TiretreadParams(tread="all_season", **SMALL))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"pitch_mm": 5.0}, "pitch_mm"),
        ({"track_mm": 10.0}, "track_mm"),
        ({"tread": "slick"}, "unknown tread"),
        ({"frame_mm": 40.0, "width_mm": 60.0}, "frame"),
    ],
)
def test_invalid_params_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(TiretreadParams(**kwargs))
