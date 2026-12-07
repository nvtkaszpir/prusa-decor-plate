import math
from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector
from decor_plate.volcano import (
    DEFAULT_SHARE,
    ERUPTION_GROUND,
    FIELD_WAKE,
    FOUNTAIN_GROUND,
    LIGHT,
    SHORE,
    Scene,
    VolcanoParams,
    _Canvas,
    _cinder_cone,
    _stream,
    generate,
)

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SCENES = get_args(Scene)
INNER = (5.0, 5.0, 249.0, 246.0)
"""Inner rectangle of the default contest sheet."""
SIDE = 241.0
"""Shorter inner side of the default contest sheet."""
AXIS = 127.0
"""Cone axis (eruption, fountain) and caldera centre x of the default contest sheet."""
DPI = 50


@cache
def sheet_holes(scene: str) -> np.ndarray:
    """Holes of ``scene`` on the default contest sheet (seed 0), shared between tests."""
    return np.array([ShapelyPolygon(h) for h in generate(VolcanoParams(scene=scene)).holes])


@cache
def sheet_white(scene: str) -> np.ndarray:
    """White (cut) mask of ``scene`` on the default contest sheet (seed 0) at ``DPI``."""
    return ~rasterize(generate(VolcanoParams(scene=scene)), DPI)


def white_share(white: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> float:
    """Share of white in the sheet rectangle ``(x0, y0)``-``(x1, y1)`` (mm) of a ``DPI`` mask."""
    px = DPI / 25.4
    return float(white[round(y0 * px) : round(y1 * px), round(x0 * px) : round(x1 * px)].mean())


def outline_segments(holes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Midpoints and vectors of every outline segment of ``holes``."""
    rings = [np.asarray(h.exterior.coords) for h in holes]
    return np.concatenate([(r[1:] + r[:-1]) / 2 for r in rings]), np.concatenate([np.diff(r, axis=0) for r in rings])


def nearest_gaps(holes: np.ndarray) -> np.ndarray:
    tree = shapely.STRtree(holes)
    src, dst = tree.query(holes, predicate="dwithin", distance=5.0)
    keep = src != dst
    gaps = np.full(len(holes), np.inf)
    np.minimum.at(gaps, src[keep], shapely.distance(holes[src[keep]], holes[dst[keep]]))
    return gaps


def test_eruption_plume_rises_over_a_dark_sky() -> None:
    white = sheet_white("eruption")
    ground = INNER[3] - ERUPTION_GROUND * SIDE
    summit = ground - DEFAULT_SHARE["eruption"] * SIDE
    plume = white_share(white, AXIS - 25, INNER[1], AXIS + 45, summit - 10)
    sky = white_share(white, INNER[0], summit - 15, 45, summit + 35) + white_share(white, 209, summit - 15, INNER[2], summit + 35)
    assert plume > 0.25  # measured 0.33 (0.32-0.34 over seeds 0-3)
    assert sky < 0.05  # measured 0.003 (0-0.003): only stray bombs beside the plume


def test_eruption_sea_lies_in_flat_dashes() -> None:
    holes = sheet_holes("eruption")
    ground = INNER[3] - ERUPTION_GROUND * SIDE
    b = shapely.bounds(holes[shapely.get_y(shapely.centroid(holes)) > ground + 3])
    assert len(b) >= 20  # measured 39 (38-40 over seeds 0-3)
    assert np.median((b[:, 2] - b[:, 0]) / (b[:, 3] - b[:, 1])) > 4  # measured 6.2 (6.2-6.9 over seeds 0-3): wider than tall


def test_eruption_lit_flank_has_longer_dashes() -> None:
    holes = sheet_holes("eruption")
    ground = INNER[3] - ERUPTION_GROUND * SIDE
    c = shapely.centroid(holes)
    x, y = shapely.get_x(c), shapely.get_y(c)
    band = (y > ground - 45) & (y < ground - 5)
    lit = np.median(shapely.length(holes[band & (x < AXIS - 15) & (x > AXIS - 80)]))
    shadow = np.median(shapely.length(holes[band & (x > AXIS + 15) & (x < AXIS + 80)]))
    assert lit > 2 * shadow  # measured 3.5 (3.1-3.5 over seeds 0-3): 41 vs 12 mm outlines at seed 0


def test_fountain_fan_falls_on_both_sides() -> None:
    white = sheet_white("fountain")
    ground = INNER[3] - FOUNTAIN_GROUND * SIDE
    vent = ground - DEFAULT_SHARE["fountain"] * SIDE
    assert white_share(white, INNER[0], INNER[1], AXIS - 20, vent) > 0.1  # measured 0.14 (0.14-0.17 over seeds 0-3)
    assert white_share(white, AXIS + 20, INNER[1], INNER[2], vent) > 0.1  # measured 0.16 (0.15-0.18)
    assert white_share(white, INNER[0], ground + 3, INNER[2], INNER[3]) < 0.01  # measured 0: nothing falls through the ground


def test_caldera_lake_ripples_lie_flat_and_gullies_run_radially() -> None:
    mids, vec = outline_segments(sheet_holes("caldera"))
    rim = DEFAULT_SHARE["caldera"] * SIDE / 2
    r = np.hypot(mids[:, 0] - AXIS, mids[:, 1] - (INNER[1] + INNER[3]) / 2)
    length = np.hypot(vec[:, 0], vec[:, 1])
    angle = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 180
    flat = (angle < 15) | (angle > 165)
    lake, flank, cliff = r < 0.65 * rim, r > 1.15 * rim, (r > SHORE * rim + 2) & (r < rim - 2)
    radial = np.abs(((mids - (AXIS, (INNER[1] + INNER[3]) / 2)) * vec).sum(axis=1)) / np.maximum(r * length, 1e-9)
    assert length[lake & flat].sum() > 0.5 * length[lake].sum()  # measured 0.65 (0.62-0.65 over seeds 0-3)
    assert length[flank & flat].sum() < 0.25 * length[flank].sum()  # measured 0.14 (0.14)
    assert (radial * length)[flank].sum() > 0.75 * length[flank].sum()  # measured 0.84 (0.82-0.85)
    assert (radial * length)[cliff].sum() > 0.6 * length[cliff].sum()  # measured 0.76 (0.65-0.76)


def test_lava_ropes_fill_the_sheet_evenly() -> None:
    white = sheet_white("lava")
    frame = round(5 * DPI / 25.4)
    inner = white[frame:-frame, frame:-frame]
    h, w = inner.shape
    tiles = [inner[i * h // 4 : (i + 1) * h // 4, j * w // 4 : (j + 1) * w // 4].mean() for i in range(4) for j in range(4)]
    assert 0.25 < min(tiles) and max(tiles) < 0.45  # measured 0.32-0.37 (0.32-0.38 over seeds 0-3)
    holes = sheet_holes("lava")
    assert len(holes) > 600  # measured 838 (812-838)
    assert np.median(shapely.length(holes) / 2) < 12  # measured 7.4 (7.3-7.4): ropes cut into short beads


def test_stream_skirts_a_lone_cone() -> None:
    radius, pitch = 20.0, 4.0
    psi, velocity = _stream([(50.0, 60.0, radius)], 0.7, pitch)
    phi = np.linspace(0, 2 * math.pi, 73)
    z = complex(50.0, 60.0) + (FIELD_WAKE * radius + pitch) * np.exp(1j * phi)
    assert np.ptp(psi(z)) < 1e-9  # the cylinder's rim is a streamline
    v = velocity(z)
    assert np.abs((v * np.exp(-1j * phi)).real).max() < 1e-9  # no flow through it
    far = velocity(np.array([complex(5000.0, 5000.0)]))[0]
    assert abs(far - complex(math.cos(0.7), math.sin(0.7))) < 1e-3  # the stream heads 0.7 rad far away


def test_cinder_cones_are_lit_from_the_upper_left() -> None:
    p = VolcanoParams(scene="field", **SMALL)
    canvas = _Canvas(p)
    centre = (40.0, 30.0)
    _cinder_cone(p, canvas, centre, 22.0, None, np.random.default_rng(0))
    white = canvas.white()
    toward = (canvas.x[None, :] - centre[0]) * math.cos(LIGHT) + (canvas.y[:, None] - centre[1]) * math.sin(LIGHT)
    lit, shadow = white[toward > 0].sum(), white[toward < 0].sum()
    assert lit > 1.8 * shadow  # measured 2.4 (2.4-2.7 over rng seeds 0-3); crater ring and crescent sit on both halves


def test_field_plain_is_streaked_everywhere() -> None:
    white = sheet_white("field")
    frame = round(5 * DPI / 25.4)
    inner = white[frame:-frame, frame:-frame]
    h, w = inner.shape
    tiles = [inner[i * h // 3 : (i + 1) * h // 3, j * w // 3 : (j + 1) * w // 3].mean() for i in range(3) for j in range(3)]
    assert min(tiles) > 0.12  # measured 0.20 (0.19-0.23 over seeds 0-3)


@pytest.mark.parametrize("scene", SCENES)
def test_holes_are_separated(scene: str) -> None:
    holes = np.array([ShapelyPolygon(h) for h in generate(VolcanoParams(scene=scene, **SMALL)).holes])
    assert shapely.is_valid(holes).all()
    assert nearest_gaps(holes).min() >= 1.5 - TOL


def test_seed_changes_layout() -> None:
    a = generate(VolcanoParams(scene="field", seed=1, **SMALL)).holes
    assert generate(VolcanoParams(scene="field", seed=1, **SMALL)).holes == a
    assert generate(VolcanoParams(scene="field", seed=2, **SMALL)).holes != a


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.0}, "line_mm >= 1.5"),
        ({"stroke_mm": 1.5}, "stroke_mm >= 1.9"),
        ({"scale_mm": -1.0}, "scale_mm must be >= 0"),
        ({"scale_mm": 10.0}, "scale_mm >= 20"),
        ({"scene": "caldera", "scale_mm": 25.0}, "scale_mm >= 30"),
        ({"scene": "lava", "scale_mm": 25.0, "stroke_mm": 3.0}, "scale_mm >= 30.9"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(VolcanoParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(VolcanoParams(**SMALL, scene="caldera", seed=3))
    assert pattern.name == "volcano"
    assert pattern.meta == {
        "scene": "caldera",
        "scale_mm": 31.0,
        "stroke_mm": 2.0,
        "line_mm": 1.5,
        "seed": 3,
        "holes": len(pattern.holes),
    }
    assert generate(VolcanoParams(**SMALL, scene="lava", scale_mm=30.0)).meta["scale_mm"] == 30.0


@pytest.mark.parametrize("scene", SCENES)
def test_default_sheet_passes_validation(scene: str) -> None:
    pattern = generate(VolcanoParams(scene=scene))
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("scene", SCENES)
def test_small_scenes_pass_validation(scene: str) -> None:
    pattern = generate(VolcanoParams(scene=scene, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
