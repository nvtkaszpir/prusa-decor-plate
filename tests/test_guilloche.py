import re

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.guilloche import (
    INNER_RATIO,
    MIN_CUT_SHARE,
    GuillocheParams,
    generate,
    lattice,
    period,
    rosette_curves,
    strokes,
    survival,
)
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANTS = [
    GuillocheParams(**SMALL),
    GuillocheParams(**SMALL, lobes=6, strands=2),
    GuillocheParams(**SMALL, rosette_mm=64.0, lobes=7, strands=3, line_mm=1.8),
]


def test_curves_swing_between_inner_and_outer_radius() -> None:
    params = GuillocheParams()
    curves = rosette_curves(params)
    radius = params.rosette_mm / 2
    radii = np.hypot(curves[..., 0], curves[..., 1])
    assert curves.shape[0] == params.strands
    assert radii.max() == pytest.approx(radius, rel=1e-3)
    assert radii.min() == pytest.approx(INNER_RATIO * radius, rel=1e-2)


def test_strands_are_evenly_rotated_copies() -> None:
    params = GuillocheParams(lobes=5, strands=3)
    rings = [shapely.LinearRing(c) for c in rosette_curves(params)]
    turn = 360.0 / (params.strands * params.lobes)
    for k, ring in enumerate(rings):
        turned = affinity.rotate(rings[0], k * turn, origin=(0, 0))
        assert ring.hausdorff_distance(turned) < 0.05
    # one petal turn maps the curve onto itself
    assert rings[0].hausdorff_distance(affinity.rotate(rings[0], 360.0 / params.lobes, origin=(0, 0))) < 0.05


def test_lattice_is_hexagonal_and_centred_on_the_sheet() -> None:
    params = GuillocheParams()
    centre = (params.width_mm / 2, params.height_mm / 2)
    centres = lattice(params, inner_box(params.width_mm, params.height_mm, params.frame_mm).bounds, centre)
    distances = np.hypot(*(centres[:, None, :] - centres[None, :, :]).transpose(2, 0, 1))
    nearest = np.where(distances > 0, distances, np.inf).min(axis=1)
    assert np.any(np.all(np.isclose(centres, centre), axis=1))
    assert np.allclose(nearest, period(params))
    # neighbouring rosettes overlap so their curves cross
    assert period(params) < params.rosette_mm


@pytest.mark.parametrize("params", VARIANTS)
def test_strokes_and_frame_form_one_connected_polygon(params: GuillocheParams) -> None:
    sheet = shapely.box(0.0, 0.0, params.width_mm, params.height_mm)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    # The frame band reaches TOL into the inner area so float noise at the clip line cannot split it.
    frame = sheet.difference(inner.buffer(-TOL, join_style="mitre"))
    assert shapely.union_all([frame, strokes(params)]).geom_type == "Polygon"


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_lie_between_strokes(params: GuillocheParams) -> None:
    pattern = generate(params)
    assert pattern.holes
    white = inner_box(params.width_mm, params.height_mm, params.frame_mm).difference(strokes(params))
    holes = [ShapelyPolygon(h) for h in pattern.holes]
    assert shapely.is_valid(holes).all()
    assert shapely.covers(white.buffer(TOL), holes).all()


def test_small_crowded_rosettes_merge_into_solid_black() -> None:
    # the opening keeps the few white bits, but only the centre holes are left to cut
    result = survival(GuillocheParams(rosette_mm=25.0, lobes=7, strands=3))
    assert not result.ok
    assert result.cut < MIN_CUT_SHARE


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"lobes": 2}, "lobes must be >= 3"),
        ({"strands": 0}, "strands must be >= 1"),
        ({"rosette_mm": 0.0}, "rosette_mm must be > 0"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_invalid_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(GuillocheParams(**{**SMALL, **override}))


def test_crowded_rosette_raises_with_feasible_suggestion() -> None:
    with pytest.raises(ValueError, match=r"drop \d+% of the white area.*rosette_mm >= ([\d.]+)") as error:
        generate(GuillocheParams(**SMALL, rosette_mm=30.0))
    suggested = float(re.search(r"rosette_mm >= ([\d.]+)", str(error.value)).group(1))
    assert suggested > 30.0
    assert generate(GuillocheParams(**SMALL, rosette_mm=suggested)).holes


def test_non_default_variant_validates() -> None:
    params = VARIANTS[2]
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


def test_default_sheet_meta_and_validation() -> None:
    pattern = generate(GuillocheParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "guilloche")
    meta = pattern.meta
    assert {k: meta[k] for k in ("rosette_mm", "lobes", "strands", "line_mm", "period_mm")} == {
        "rosette_mm": 50.0,
        "lobes": 5,
        "strands": 3,
        "line_mm": 1.6,
        "period_mm": 42.5,
    }
    assert meta["kept_share"] >= 0.6 and meta["cut_share"] >= MIN_CUT_SHARE
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
