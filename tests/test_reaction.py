from functools import cache

import numpy as np
import pytest
import shapely
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import RASTER_MM, opening
from decor_plate.geometry import inner_box
from decor_plate.reaction import PRESETS, ReactionParams, _bridge_islands, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ("spots", "stripes", "coral", "worms")
NEW_STYLES = ("fingerprint", "zebra")

VARIANTS = [
    *(ReactionParams(**SMALL, style=style) for style in STYLES),
    ReactionParams(**SMALL, style="spots", feature_mm=6.0),
    ReactionParams(**SMALL, style="coral", feature_mm=3.0, seed=2),
    *(ReactionParams(**SMALL, style=style) for style in NEW_STYLES),
]


@cache
def generated(params: ReactionParams) -> Pattern:
    return generate(params)


def hole_geoms(params: ReactionParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def full_holes(params: ReactionParams) -> np.ndarray:
    """Holes that do not touch the inner rectangle's edge (not cut by the frame)."""
    holes = hole_geoms(params)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    return holes[shapely.distance(inner.boundary, holes) > TOL]


def roundness(holes: np.ndarray) -> np.ndarray:
    """Isoperimetric quotient: 1 for a disk, small for long stripes."""
    return 4 * np.pi * shapely.area(holes) / shapely.length(holes) ** 2


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simply_connected_and_inside_the_frame(params: ReactionParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_separated_by_min_feature(params: ReactionParams) -> None:
    holes = hole_geoms(params)
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_at_least_min_gap_wide(params: ReactionParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(params):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area


@pytest.mark.parametrize("feature_mm", [4.0, 6.0])
def test_spot_diameter_follows_feature_mm(feature_mm: float) -> None:
    spots = full_holes(ReactionParams(**SMALL, style="spots", feature_mm=feature_mm))
    assert spots.size >= 10
    assert np.median(roundness(spots)) > 0.9
    diameters = np.sqrt(4 * shapely.area(spots) / np.pi)
    assert 0.8 * feature_mm <= np.median(diameters) <= 1.2 * feature_mm


@pytest.mark.parametrize("style", ["stripes", "coral", "worms", "fingerprint", "zebra"])
def test_band_width_follows_feature_mm(style: str) -> None:
    params = ReactionParams(**SMALL, style=style)
    holes = hole_geoms(params)
    mean_width = 2 * shapely.area(holes).sum() / shapely.length(holes).sum()
    assert 0.75 * params.feature_mm <= mean_width <= 1.25 * params.feature_mm
    assert np.median(roundness(holes)) < 0.8


def test_worms_are_many_separate_rods() -> None:
    worms = full_holes(ReactionParams(**SMALL, style="worms"))
    assert worms.size >= 10
    corners = shapely.get_coordinates(shapely.oriented_envelope(worms)).reshape(-1, 5, 2)
    sides = np.linalg.norm(corners[:, 1:3] - corners[:, 0:2], axis=2)
    assert np.median(sides.max(axis=1) / sides.min(axis=1)) > 2


def test_styles_differ() -> None:
    variants = [ReactionParams(**SMALL, style=style) for style in STYLES]
    assert len({generated(params).holes for params in variants}) == len(STYLES)
    spots, stripes, coral, worms = (
        shapely.area(hole_geoms(p)).sum() / inner_box(p.width_mm, p.height_mm, p.frame_mm).area for p in variants
    )
    assert spots < 0.3 < min(stripes, coral, worms)
    assert max(stripes, coral, worms) < 0.6
    assert len(generated(variants[3]).holes) > len(generated(variants[1]).holes)


def test_black_islands_are_bridged_to_the_frame() -> None:
    yy, xx = np.mgrid[:200, :200]
    r = np.hypot(yy - 100, xx - 100)
    white = (r > 30) & (r < 60)  # a white ring around a black disk, inside the black border
    _bridge_islands(white, 0.85 / RASTER_MM)
    black = ~white
    _, count = ndimage.label(black)
    assert count == 1
    assert black[100, 100] and black[0, 0]
    assert white.sum() > 0.85 * ((r > 30) & (r < 60)).sum()


def test_meta_reports_effective_parameters() -> None:
    params = VARIANTS[0]
    pattern = generated(params)
    meta = pattern.meta
    assert pattern.name == "reaction"
    assert meta["holes"] == len(pattern.holes)
    preset = PRESETS["spots"]
    assert {k: meta[k] for k in ("style", "feed", "kill", "feature_mm", "steps", "seed")} == {
        "style": "spots",
        "feed": preset.feed,
        "kill": preset.kill,
        "feature_mm": 4.0,
        "steps": preset.steps,
        "seed": 0,
    }
    cell = meta["cell_mm"]
    assert isinstance(cell, float) and cell == pytest.approx(4.0 / preset.cells, abs=0.01)


def test_explicit_steps_override_the_preset_count() -> None:
    short = generate(ReactionParams(**SMALL, style="stripes", steps=300))
    assert short.meta["steps"] == 300
    assert short.holes != generated(ReactionParams(**SMALL, style="stripes")).holes


def test_same_seed_is_deterministic_and_seed_changes_layout() -> None:
    a = generate(ReactionParams(**SMALL, style="stripes", seed=5))
    assert a.holes == generate(ReactionParams(**SMALL, style="stripes", seed=5)).holes
    assert a.holes != generate(ReactionParams(**SMALL, style="stripes", seed=6)).holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"feature_mm": 2.9}, "feature_mm >= 3"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(ReactionParams(**{**SMALL, **override}))


@pytest.mark.parametrize("style", ["spots", "stripes", "worms", "fingerprint", "zebra"])
def test_small_sheet_style_passes_validation(style: str) -> None:
    pattern = generated(ReactionParams(**SMALL, style=style))
    report = validate(rasterize(pattern, 200), 200, width_mm=SMALL["width_mm"], height_mm=SMALL["height_mm"])
    assert report.ok, str(report)


def test_default_sheet_passes_validation() -> None:
    pattern = generate(ReactionParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


def outline_segments(params: ReactionParams) -> np.ndarray:
    """Segment vectors of every hole outline."""
    return np.concatenate([np.diff(np.asarray(hole), axis=0) for hole in generated(params).holes])


def test_zebra_stripes_run_down_the_sheet() -> None:
    zebra = outline_segments(ReactionParams(**SMALL, style="zebra"))
    stripes = outline_segments(ReactionParams(**SMALL, style="stripes"))
    assert abs(zebra[:, 1]).sum() / abs(zebra[:, 0]).sum() > 4
    assert abs(stripes[:, 1]).sum() / abs(stripes[:, 0]).sum() < 2


def test_fingerprint_ridges_are_longer_than_stripes() -> None:
    fingerprint = shapely.length(hole_geoms(ReactionParams(**SMALL, style="fingerprint"))) / 2
    stripes = shapely.length(hole_geoms(ReactionParams(**SMALL, style="stripes"))) / 2
    assert fingerprint.mean() > 1.3 * stripes.mean()


def test_fingerprint_fills_the_default_sheet() -> None:
    params = ReactionParams(style="fingerprint")
    pattern = generated(params)
    dpi = 100
    frame_px = round(params.frame_mm / 25.4 * dpi)
    white = ~rasterize(pattern, dpi)[frame_px:-frame_px, frame_px:-frame_px]
    for band in np.array_split(white, 4, axis=0):
        for tile in np.array_split(band, 4, axis=1):
            assert 0.3 < tile.mean() < 0.6
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    "sheet", [{"seed": 0}, {"seed": 3}, *({**SMALL, "seed": seed} for seed in range(6))], ids=str
)
def test_fingerprint_has_no_thin_black_bars(sheet: dict[str, float]) -> None:
    # Natural black bands are about feature_mm wide; a bridge between ridges or a bar splitting a
    # pinched ridge is only min_feature wide, so an opening 2 mm wide removes it whole.
    dpi = 100
    black = rasterize(generated(ReactionParams(style="fingerprint", **sheet)), dpi)
    thick = opening(black, 1.0 / 25.4 * dpi)
    assert ndimage.label(thick)[1] == 1
    bars, count = ndimage.label(black & ~thick)
    largest_mm2 = ndimage.sum(np.ones_like(bars), bars, range(1, count + 1)).max(initial=0) * (25.4 / dpi) ** 2
    assert largest_mm2 < 0.5
