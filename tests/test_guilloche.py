import re

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.guilloche import (
    EPI_INNER_RATIO,
    INNER_RATIO,
    MIN_CUT_SHARE,
    GuillocheParams,
    generate,
    lattice,
    period,
    rosette_curves,
    strand_curves,
    strand_rows,
    strokes,
    survival,
)
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

NEW_STYLES = ["epitrochoid", "wave", "border"]

VARIANTS = [
    GuillocheParams(**SMALL),
    GuillocheParams(**SMALL, lobes=6, strands=2),
    GuillocheParams(**SMALL, rosette_mm=64.0, lobes=7, strands=3, line_mm=1.8),
    *(GuillocheParams(**SMALL, style=style) for style in NEW_STYLES),
]


def _sheet_curves(params: GuillocheParams) -> np.ndarray:
    """Sine strands of ``params`` covering the area inside the frame, as ``strokes`` lays them."""
    bounds = inner_box(params.width_mm, params.height_mm, params.frame_mm).bounds
    return strand_curves(params, bounds, (params.width_mm / 2, params.height_mm / 2))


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


def _outer_tip_sweep(params: GuillocheParams) -> float:
    """Signed angular sweep of the first curve at its outermost point: > 0 forward, < 0 backward (a loop)."""
    curve = rosette_curves(params)[0]
    z = curve[:, 0] + 1j * curve[:, 1]
    i = int(np.argmax(np.abs(z)))
    return float((np.conj(z[i]) * (np.roll(z, -1)[i] - np.roll(z, 1)[i])).imag)


def test_epitrochoid_arches_bulge_outward_with_loops_inside() -> None:
    params = GuillocheParams(style="epitrochoid", lobes=5, strands=3)
    curves = rosette_curves(params)
    radius = params.rosette_mm / 2
    radii = np.hypot(curves[..., 0], curves[..., 1])
    assert radii.max() == pytest.approx(radius, rel=1e-3)
    assert radii.min() == pytest.approx(EPI_INNER_RATIO * radius, rel=1e-2)
    ring = shapely.LinearRing(curves[0])
    assert ring.hausdorff_distance(affinity.rotate(ring, 360.0 / params.lobes, origin=(0, 0))) < 0.05
    # the epitrochoid sweeps forward round its outer arches; the hypotrochoid loops back at its tips
    assert _outer_tip_sweep(params) > 0 > _outer_tip_sweep(GuillocheParams(lobes=5, strands=3))


def test_wave_bands_twist_evenly_shifted_strands_and_keep_apart() -> None:
    params = GuillocheParams(style="wave")
    curves = _sheet_curves(params)
    bands = curves.reshape(-1, params.strands, *curves.shape[1:])
    band = bands[len(bands) // 2]
    x = band[0, :, 0]
    shift = params.rosette_mm / params.strands
    inside = (x > x[0] + params.rosette_mm) & (x < x[-1] - params.rosette_mm)
    for k in range(1, params.strands):
        # strand k is the first strand moved k / strands of a wavelength along the band
        assert np.allclose(band[k, inside, 1], np.interp(x[inside] + k * shift, x, band[0, :, 1]), atol=0.05)
        assert shapely.LineString(band[0]).crosses(shapely.LineString(band[k]))
    for upper, lower in zip(bands, bands[1:]):
        channel = shapely.MultiLineString(list(upper)).distance(shapely.MultiLineString(list(lower)))
        assert channel - params.line_mm >= params.min_gap_mm


def test_barleycorn_rows_alternate_phase_and_cross_only_their_neighbours() -> None:
    params = GuillocheParams(style="border")
    _, phases = strand_rows(params, 0.0, params.height_mm, params.height_mm / 2)
    assert np.allclose(np.cos(np.diff(phases)), -1.0)
    rows = [shapely.LineString(c) for c in _sheet_curves(params)]
    for j in range(len(rows) - 2):
        assert rows[j].crosses(rows[j + 1])
        # every other row runs parallel two pitches away, leaving the grains between them open
        assert rows[j].distance(rows[j + 2]) - params.line_mm >= params.min_gap_mm


@pytest.mark.parametrize("style", NEW_STYLES)
def test_style_validates_on_small_sheet(style: str) -> None:
    pattern = generate(GuillocheParams(style=style, width_mm=80.0, height_mm=60.0))
    assert pattern.meta["style"] == style
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", ["rosette", "epitrochoid"])
def test_lattice_is_hexagonal_and_centred_on_the_sheet(style: str) -> None:
    params = GuillocheParams(style=style)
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


def test_crowded_barleycorn_raises_with_feasible_suggestion() -> None:
    with pytest.raises(ValueError, match=r"barleycorn rows.*drop \d+% of the white area.*rosette_mm >= ") as error:
        generate(GuillocheParams(**SMALL, style="border", rosette_mm=12.0))
    suggested = float(re.search(r"rosette_mm >= ([\d.]+)", str(error.value)).group(1))
    assert generate(GuillocheParams(**SMALL, style="border", rosette_mm=suggested)).holes


def test_sparse_rosettes_that_miss_their_neighbours_raise() -> None:
    # a single three-lobed strand leaves gaps between neighbouring rosettes: each would be a black island
    with pytest.raises(ValueError, match="black islands"):
        generate(GuillocheParams(**SMALL, lobes=3, strands=1))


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
