import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.validate import validate
from decor_plate.weavedraft import (
    DRAFTS,
    WeavedraftParams,
    _twill,
    draft_parts,
    drawdown,
    float_slots,
    generate,
)

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
TOL = 1e-3


def test_straight_2_2_twill_drawdown() -> None:
    d = drawdown([0, 1, 2, 3], _twill(4, [2, 2]), [0, 1, 2, 3])
    expected = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]], dtype=bool)
    assert np.array_equal(d, expected)


def test_plain_weave_drawdown_is_checkerboard() -> None:
    tieup = np.array([[True, False], [False, True]])
    d = drawdown([0, 1, 0, 1], tieup, [0, 1, 0, 1])
    assert np.array_equal(d, (np.add.outer(np.arange(4), np.arange(4)) % 2 == 0))


def test_point_draw_drawdown_is_mirror_symmetric() -> None:
    d = drawdown(*draft_parts("bird_eye"))
    mirror = (-np.arange(d.shape[1])) % d.shape[1]
    assert np.array_equal(d, d[:, mirror])
    assert np.array_equal(d, d[mirror])


@pytest.mark.parametrize("draft", DRAFTS)
def test_slots_tile_drawdown_exactly(draft: str) -> None:
    d = drawdown(*draft_parts(draft))
    cover = np.zeros(d.shape, dtype=int)
    for c0, r0, c1, r1 in float_slots(d):
        assert c1 - c0 == 1 or r1 - r0 == 1
        cover[r0:r1, c0:c1] += 1
        assert d[r0:r1, c0:c1].all() if c1 - c0 == 1 and r1 - r0 > 1 else True
    assert (cover == 1).all()


@pytest.mark.parametrize("draft", DRAFTS)
def test_holes_separated_by_line(draft: str) -> None:
    params = WeavedraftParams(**SMALL, draft=draft)
    pattern = generate(params)
    holes = np.array([ShapelyPolygon(h) for h in pattern.holes])
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)
    assert pattern.meta["draft"] == draft


@pytest.mark.parametrize("draft", DRAFTS)
def test_draft_passes_validation(draft: str) -> None:
    report = validate(rasterize(generate(WeavedraftParams(**SMALL, draft=draft)), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(WeavedraftParams()), 200), 200)
    assert report.ok, str(report)


def test_deterministic() -> None:
    assert generate(WeavedraftParams(**SMALL)).holes == generate(WeavedraftParams(**SMALL)).holes


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"line_mm": 1.0}, "line_mm"),
        ({"thread_mm": 2.0}, "thread_mm >="),
        ({"draft": "satin"}, "draft must be"),
    ],
)
def test_invalid_params_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(WeavedraftParams(**SMALL, **kwargs))
