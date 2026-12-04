import math

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.knit import GARTER_ROW_RATIO, ROW_RATIO, KnitParams, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
TALL = {"width_mm": 80.0, "height_mm": 120.0}
STITCHES = ("stockinette", "rib", "seed", "cable", "garter")


def interior_holes(params: KnitParams) -> list[ShapelyPolygon]:
    """Holes of whole stitches: cells cut by the inner rectangle end only ``line_mm / 2`` from its edge."""
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    holes = [ShapelyPolygon(h) for h in generate(params).holes]
    return [h for h in holes if inner.boundary.distance(h) > params.line_mm / 2 + TOL]


def column_row(params: KnitParams, hole: ShapelyPolygon) -> tuple[int, int, float]:
    """(column, row, column centre x) of a straight-row stitch; the grid is centred on the sheet."""
    x0, y0, w = params.width_mm / 2, params.height_mm / 2, params.stitch_mm
    c = math.floor((hole.centroid.x - x0) / w)
    k = math.floor((hole.bounds[1] - y0) / (ROW_RATIO * w))
    return c, k, x0 + (c + 0.5) * w


def is_notched(hole: ShapelyPolygon, cx: float) -> bool:
    """A knit V: black reaches down into the hole's top at the column centre."""
    x0, y0, x1, y1 = hole.bounds
    centre = hole.intersection(LineString([(cx, y0 - 1), (cx, y1 + 1)]))
    return centre.bounds[1] - y0 > 0.5


@pytest.mark.parametrize("stitch", STITCHES)
def test_holes_are_valid_inside_inner_area_and_separated_by_line_width(stitch: str) -> None:
    params = KnitParams(stitch=stitch, **SMALL)  # type: ignore[arg-type]
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert holes.size > 20
    assert shapely.is_valid(holes).all()
    assert not any(len(h.interiors) for h in holes)
    assert shapely.covers(inner_box(80.0, 60.0, params.frame_mm).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


def test_stockinette_is_one_centred_v_per_stitch() -> None:
    params = KnitParams(stitch="stockinette", **SMALL)
    holes = interior_holes(params)
    seen = set()
    for hole in holes:
        c, _, cx = column_row(params, hole)
        assert math.isclose(hole.centroid.x, cx, abs_tol=0.01)
        assert is_notched(hole, cx)
        seen.add((c, round(hole.centroid.y, 2)))
    assert len(seen) == len(holes)
    assert len(holes) >= 8 * 7


def test_rib_alternates_two_knit_and_two_purl_columns() -> None:
    params = KnitParams(stitch="rib", **SMALL)
    kinds: dict[int, set[bool]] = {}
    for hole in interior_holes(params):
        c, _, cx = column_row(params, hole)
        kinds.setdefault(c % 4, set()).add(is_notched(hole, cx))
    assert kinds == {0: {True}, 1: {True}, 2: {False}, 3: {False}}


def test_seed_checkerboards_knit_and_purl() -> None:
    params = KnitParams(stitch="seed", **SMALL)
    holes = interior_holes(params)
    knit = 0
    for hole in holes:
        c, k, cx = column_row(params, hole)
        assert is_notched(hole, cx) == ((k + c) % 2 == 0)
        knit += (k + c) % 2 == 0
    assert 0.4 < knit / len(holes) < 0.6


def test_garter_bumps_are_wide_and_brick_offset() -> None:
    params = KnitParams(stitch="garter", **SMALL)
    row_mm = GARTER_ROW_RATIO * params.stitch_mm
    holes = interior_holes(params)
    assert len(holes) > 60
    offsets = set()
    for hole in holes:
        x0, y0, x1, y1 = hole.bounds
        assert x1 - x0 > 1.4 * (y1 - y0)
        k = math.floor((hole.centroid.y - 30.0) / row_mm)
        u = (hole.centroid.x - 40.0) / params.stitch_mm - 0.5 - (k % 2) / 2
        assert math.isclose(u, round(u), abs_tol=0.01)
        offsets.add(k % 2)
    assert offsets == {0, 1}


def lean(hole: ShapelyPolygon) -> float:
    """x of the hole's lower half centroid minus its upper half centroid (> 0 leans like a backslash)."""
    x0, y0, x1, y1 = hole.bounds
    mid = (y0 + y1) / 2
    top = hole.intersection(shapely.box(x0, y0, x1, mid)).centroid.x
    bottom = hole.intersection(shapely.box(x0, mid, x1, y1)).centroid.x
    return bottom - top


def test_cable_front_strand_crosses_right_and_repeats_every_cable_rows() -> None:
    params = KnitParams(stitch="cable", cable_rows=5, **TALL)
    row_mm = ROW_RATIO * params.stitch_mm
    holes = interior_holes(params)
    leans = np.array([lean(h) for h in holes])
    assert (leans > 1.0).sum() > 2 * (leans < -1.0).sum() > 0

    centroids = np.array([(h.centroid.x, h.centroid.y) for h in holes])
    period = params.cable_rows * row_mm
    shifted = centroids[centroids[:, 1] + period < 100.0] + (0.0, period)
    assert len(shifted) > 30
    gaps = np.min(np.hypot(*(shifted[:, None, :] - centroids[None, :, :]).transpose(2, 0, 1)), axis=1)
    assert gaps.max() < 0.01


def test_cable_panels_are_vs_between_purl_columns() -> None:
    params = KnitParams(stitch="cable", **TALL)
    panel = []
    for hole in interior_holes(params):
        c, _, cx = column_row(params, hole)
        if c % 6 < 2:
            assert not is_notched(hole, cx)
        elif abs(lean(hole)) < TOL:
            panel.append(is_notched(hole, cx))
    assert np.mean(panel) > 0.6


@pytest.mark.parametrize(
    "params",
    [
        *(KnitParams(stitch=s, **SMALL) for s in STITCHES),  # type: ignore[arg-type]
        KnitParams(stitch="seed", stitch_mm=6.5, **SMALL),
        KnitParams(stitch="cable", stitch_mm=6.3, cable_rows=4, **SMALL),
        KnitParams(stitch="stockinette", stitch_mm=5.7, line_mm=1.5, **SMALL),
        KnitParams(),
    ],
)
def test_pattern_validates(params: KnitParams) -> None:
    report = validate(
        rasterize(generate(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
    )
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"stitch_mm": 5.0}, "stitch_mm >= 5.6"),
        ({"stitch": "seed", "stitch_mm": 6.0}, "stitch_mm >= 6.4"),
        ({"cable_rows": 3}, "cable_rows >= 4"),
        ({"stitch": "purl"}, "unknown stitch"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(KnitParams(**{**SMALL, **override}))  # type: ignore[arg-type]


def test_default_meta() -> None:
    pattern = generate(KnitParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "knit")
    assert pattern.meta == {
        "stitch": "stockinette",
        "stitch_mm": 7.0,
        "line_mm": 1.6,
        "cable_rows": 8,
        "row_mm": 5.25,
        "loops": len(pattern.holes),
    }
