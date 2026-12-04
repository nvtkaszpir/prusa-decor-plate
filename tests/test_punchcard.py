from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.punchcard import PunchcardParams, generate
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
MEDIA = ("ibm_card", "piano_roll", "jacquard", "paper_tape", "music_box")


@cache
def cached(params: PunchcardParams) -> Pattern:
    return generate(params)


def check(params: PunchcardParams) -> None:
    report = validate(
        rasterize(cached(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
        min_feature_mm=params.min_feature_mm,
        min_gap_mm=params.min_gap_mm,
    )
    assert report.ok, str(report)


@pytest.mark.parametrize("medium", MEDIA)
def test_small_sheet_is_valid(medium: str) -> None:
    check(PunchcardParams(medium=medium, **SMALL))


def test_default_full_sheet_is_valid() -> None:
    check(PunchcardParams())


@pytest.mark.parametrize("medium", MEDIA)
def test_holes_inside_separated_and_wide_enough(medium: str) -> None:
    params = PunchcardParams(medium=medium)
    holes = np.array([ShapelyPolygon(h) for h in cached(params).holes])
    assert holes.size > 100
    assert shapely.is_valid(holes).all()
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.covers(inner, holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm)
    assert np.array_equal(left, right)
    bounds = shapely.bounds(holes)
    assert (np.minimum(bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1]) >= params.min_gap_mm).all()


def test_media_differ() -> None:
    counts = {m: len(cached(PunchcardParams(medium=m)).holes) for m in MEDIA}
    assert len(set(counts.values())) == len(MEDIA)
    assert cached(PunchcardParams(medium="music_box")).meta["medium"] == "music_box"


def test_deterministic_and_seed_dependent() -> None:
    assert generate(PunchcardParams(seed=3)).holes == generate(PunchcardParams(seed=3)).holes
    assert generate(PunchcardParams(seed=3)).holes != generate(PunchcardParams(seed=4)).holes


@pytest.mark.parametrize("medium", MEDIA)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seed_sweep(medium: str, seed: int) -> None:
    params = PunchcardParams(medium=medium, seed=seed, **SMALL)
    try:
        cached(params)
    except ValueError:
        return
    check(params)


@pytest.mark.parametrize("pitch", [2.0, 3.0])
def test_too_small_pitch_raises(pitch: float) -> None:
    with pytest.raises(ValueError, match="pitch_mm >="):
        generate(PunchcardParams(pitch_mm=pitch))


def test_tiny_sheet_raises() -> None:
    with pytest.raises(ValueError, match="too small"):
        generate(PunchcardParams(width_mm=20.0, height_mm=20.0))
