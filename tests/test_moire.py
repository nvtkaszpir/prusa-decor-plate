import math
import typing

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.moire import Effect, MoireParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

EFFECTS = typing.get_args(Effect)
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def holes(p: MoireParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(p).holes]


def material_profile(p: MoireParams, axis: int, dpi: float = 50) -> np.ndarray:
    """Material fraction of the inner area along ``axis`` (0: per column, i.e. along x; 1: per row)."""
    mask = rasterize(generate(p), dpi)
    f = math.ceil(p.frame_mm * dpi / 25.4) + 1
    return mask[f:-f, f:-f].mean(axis=axis)


def band_count(profile: np.ndarray, window: int = 25) -> int:
    """Number of dark fringes: runs of the smoothed profile above its mean."""
    smooth = np.convolve(profile, np.ones(window) / window, mode="valid")
    dark = smooth > smooth.mean()
    return int(np.count_nonzero(dark[1:] & ~dark[:-1]) + dark[0])


@pytest.mark.parametrize("effect", EFFECTS)
def test_effect_passes_validation(effect: str) -> None:
    report = validate(rasterize(generate(MoireParams(effect=effect, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_passes_validation() -> None:
    report = validate(rasterize(generate(MoireParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("effect", EFFECTS)
def test_holes_are_disjoint_and_one_line_apart(effect: str) -> None:
    p = MoireParams(effect=effect, **SMALL)
    geoms = np.array(holes(p), dtype=object)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=p.min_feature_mm - 0.05)
    assert all(a == b for a, b in zip(left, right, strict=True))


def test_rotated_lines_beat_bands_follow_angle() -> None:
    # Gratings at +-angle/2 around horizontal: vertical fringes pitch / (2 sin(angle / 2)) apart.
    p = MoireParams(effect="rotated_lines")
    beat = p.pitch_mm / (2 * math.sin(math.radians(p.angle_deg) / 2))
    inner_w = p.width_mm - 2 * p.frame_mm
    assert abs(band_count(material_profile(p, 0)) - inner_w / beat) <= 1.5
    across, along = (np.convolve(material_profile(p, a), np.ones(25) / 25, mode="valid")[5:-5] for a in (1, 0))
    assert np.ptp(across) < 0.5 * np.ptp(along)  # fringes run across x only
    wider = MoireParams(effect="rotated_lines", angle_deg=12.0)
    assert band_count(material_profile(wider, 0)) > band_count(material_profile(p, 0)) + 2


def test_circles_offset_has_fringes_between_two_centres() -> None:
    p = MoireParams(effect="circles_offset")
    beat = p.pitch_mm / (2 * math.sin(math.radians(p.angle_deg) / 2))
    found = holes(p)
    cx, cy = p.width_mm / 2, p.height_mm / 2
    # Mirror symmetric about both axes through the midpoint of the two centres.
    flipped = [shapely.affinity.scale(h, -1, 1, origin=(cx, cy)) for h in found]
    union, mirror = shapely.union_all(found), shapely.union_all(flipped)
    assert union.symmetric_difference(mirror).area < 0.02 * union.area
    # Each ring centre lies on black (crossings of the innermost rings), the midpoint between them is open-ish.
    ring_centres = [Point(cx - beat / 2, cy), Point(cx + beat / 2, cy)]
    near = [h for h in found if h.distance(ring_centres[0]) < p.pitch_mm]
    assert near, "rings of both sets should cross near each centre, leaving small openings"
    # Holes are short arcs (rings cut by the other set), not complete annuli.
    assert max(h.length for h in found) < 0.6 * p.width_mm


def test_radial_lines_spoke_spacing_stays_bounded() -> None:
    p = MoireParams(effect="radial_lines")
    found = holes(p)
    centre = Point(p.width_mm / 2, p.height_mm / 2)
    hub = p.pitch_mm * 16 / (2 * math.pi)
    assert all(h.distance(centre) > hub for h in found)  # solid hub
    # Openings near the centre and near the corners are of similar size thanks to inserted spokes.
    inner_areas = [h.area for h in found if h.distance(centre) < 40]
    outer_areas = [h.area for h in found if h.distance(centre) > 100]
    assert inner_areas and outer_areas
    assert np.median(outer_areas) < 4 * np.median(inner_areas)


def test_zone_plate_rings_narrow_outwards() -> None:
    p = MoireParams(effect="zone_plate")
    cx, cy = p.width_mm / 2, p.height_mm / 2
    # Sample a ray midway between two grating lines, so only the zone rings interrupt the white.
    a = math.radians(p.angle_deg)
    ox, oy = cx - math.sin(a) * p.pitch_mm / 2, cy + math.cos(a) * p.pitch_mm / 2
    ray = shapely.LineString([(ox, oy), (ox + 200 * math.cos(a), oy + 200 * math.sin(a))])
    runs = shapely.union_all(holes(p)).intersection(ray)
    segments = sorted(runs.geoms, key=lambda s: Point(ox, oy).distance(s))
    assert segments[0].distance(Point(ox, oy)) < 0.1  # open centre
    widths = [s.length for s in segments]
    outer = [w for s, w in zip(segments, widths, strict=True) if s.distance(Point(ox, oy)) > 100]
    assert len(segments) > 8  # many zones
    assert widths[0] > 5 * np.median(outer)  # zones narrow as 1 / r
    assert all(b <= a + 0.3 for a, b in zip(widths, widths[1:]))


def test_wave_beat_has_wavy_full_width_bands() -> None:
    p = MoireParams(effect="wave_beat")
    found = holes(p)
    inner_w = p.width_mm - 2 * p.frame_mm
    # Where the waves coincide the open bands run across the whole sheet.
    assert max(h.bounds[2] - h.bounds[0] for h in found) > 0.95 * inner_w
    long = [h for h in found if h.bounds[2] - h.bounds[0] > 0.5 * inner_w]
    assert all(h.bounds[3] - h.bounds[1] > p.pitch_mm for h in long)  # sine lines, not straight
    beat = p.pitch_mm / (2 * math.sin(math.radians(p.angle_deg) / 2))
    inner_h = p.height_mm - 2 * p.frame_mm
    assert abs(band_count(material_profile(p, 1)) - inner_h / beat) <= 1.5


def test_effects_are_distinct() -> None:
    masks = [rasterize(generate(MoireParams(effect=e, **SMALL)), 50) for e in EFFECTS]
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            assert np.mean(masks[i] != masks[j]) > 0.05


def test_deterministic() -> None:
    p = MoireParams(effect="circles_offset", **SMALL)
    assert generate(p) == generate(p)


def test_meta_reports_effect() -> None:
    meta = generate(MoireParams(effect="zone_plate", angle_deg=4.5, **SMALL)).meta
    assert meta["effect"] == "zone_plate" and meta["angle_deg"] == 4.5 and meta["pitch_mm"] == 4.0


@pytest.mark.parametrize(
    "overrides",
    [{"line_mm": 1.0}, {"pitch_mm": 3.0}, {"angle_deg": 0.0}, {"angle_deg": 60.0}, {"effect": "wave_beat", "pitch_mm": 3.2}],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="use"):
        generate(MoireParams(**overrides))
