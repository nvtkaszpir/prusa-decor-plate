import math
from functools import cache

import numpy as np
import pytest
import shapely
from scipy import ndimage
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import RASTER_MM, join_black
from decor_plate.geometry import inner_box
from decor_plate.quasicrystal import FOLDS, MAX_THRESHOLD, QuasicrystalParams, field, generate
from decor_plate.render import MM_PER_INCH, rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SQUARE = {"width_mm": 80.0, "height_mm": 80.0}
SYMMETRIES = tuple(FOLDS)
RENDERS = ("blobs", "contours")

VARIANTS = [QuasicrystalParams(**SMALL, symmetry=s, render=r) for s in SYMMETRIES for r in RENDERS]
EXTRA_VARIANTS = [
    QuasicrystalParams(**SMALL, render="blobs", threshold=-MAX_THRESHOLD),
    QuasicrystalParams(**SMALL, render="blobs", wavelength_mm=6.0),
    QuasicrystalParams(**SMALL, render="contours", threshold=MAX_THRESHOLD, symmetry="eight"),
    QuasicrystalParams(**SMALL, render="contours", wavelength_mm=6.6, symmetry="twelve"),
]


@cache
def generated(params: QuasicrystalParams) -> Pattern:
    return generate(params)


def hole_geoms(params: QuasicrystalParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def field_at(params: QuasicrystalParams, points: np.ndarray) -> np.ndarray:
    """The pattern's field at sheet points ``points`` (N x 2, mm)."""
    folds = FOLDS[params.symmetry]
    offsets = points - [params.width_mm / 2, params.height_mm / 2]
    return np.array([field(folds, params.wavelength_mm, np.array([x]), np.array([y]))[0, 0] for x, y in offsets])


def rotated(points: np.ndarray, degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return points @ np.array([[c, s], [-s, c]])


@pytest.mark.parametrize("symmetry", SYMMETRIES)
def test_field_has_exactly_the_requested_rotational_symmetry(symmetry: str) -> None:
    folds = FOLDS[symmetry]
    params = QuasicrystalParams(symmetry=symmetry)
    offsets = np.random.default_rng(1).uniform(-100.0, 100.0, (64, 2))
    centre = np.array([params.width_mm / 2, params.height_mm / 2])
    values = field_at(params, centre + offsets)
    assert np.allclose(field_at(params, centre + rotated(offsets, 360 / folds)), values, atol=1e-9)
    # Cosines are even, so odd stars are 2n-fold symmetric; even stars must not be.
    half_step = np.allclose(field_at(params, centre + rotated(offsets, 180 / folds)), values, atol=1e-9)
    assert half_step == (folds % 2 == 1)
    assert not np.allclose(field_at(params, centre + rotated(offsets, 120 / folds)), values, atol=1e-3)


@pytest.mark.parametrize("symmetry", SYMMETRIES)
def test_field_peaks_at_the_centre_and_waves_have_the_wavelength(symmetry: str) -> None:
    folds, wavelength, step, size = FOLDS[symmetry], 10.0, 0.25, 800
    assert field(folds, wavelength, np.zeros(1), np.zeros(1))[0, 0] == pytest.approx(1.0)
    axis = (np.arange(size) - size / 2) * step
    z = field(folds, wavelength, axis, axis)
    assert z.max() <= 1.0 + 1e-9 and z.min() >= -1.0 - 1e-9
    spectrum = np.abs(np.fft.fft2(z - z.mean()))
    fy, fx = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    frequencies = np.fft.fftfreq(size, step)
    assert math.hypot(frequencies[fx], frequencies[fy]) == pytest.approx(1 / wavelength, abs=1.5 / (size * step))


@pytest.mark.parametrize("symmetry", SYMMETRIES)
def test_blobs_share_the_rotational_symmetry_about_the_sheet_centre(symmetry: str) -> None:
    folds = FOLDS[symmetry]
    params = QuasicrystalParams(**SQUARE, symmetry=symmetry)
    white = shapely.union_all(hole_geoms(params))
    centre = (params.width_mm / 2, params.height_mm / 2)
    disk = shapely.Point(centre).buffer(30.0)
    near = white.buffer(1.0)

    def stray(degrees: float) -> float:
        """Share of the rotated holes (within the disk) further than 1 mm from any hole."""
        turned = affinity.rotate(white, degrees, origin=centre).intersection(disk)
        return turned.difference(near).area / turned.area

    assert stray(360 / folds) < 0.02
    assert stray(120 / folds) > 0.1


@pytest.mark.parametrize("params", VARIANTS + EXTRA_VARIANTS)
def test_holes_are_simply_connected_and_inside_the_frame(params: QuasicrystalParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()


@pytest.mark.parametrize("params", VARIANTS + EXTRA_VARIANTS)
def test_holes_are_separated_by_min_feature(params: QuasicrystalParams) -> None:
    holes = hole_geoms(params)
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS + EXTRA_VARIANTS)
def test_holes_are_at_least_min_gap_wide(params: QuasicrystalParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(params):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area


@pytest.mark.parametrize("params", [p for p in VARIANTS + EXTRA_VARIANTS if p.render == "blobs"])
def test_blobs_are_cut_where_the_field_exceeds_the_threshold(params: QuasicrystalParams) -> None:
    pattern = generated(params)
    dpi = 200
    white = ~rasterize(pattern, dpi)
    px_mm = MM_PER_INCH / dpi
    rows, cols = np.nonzero(white)
    pick = np.random.default_rng(0).choice(rows.size, 2000, replace=False)
    points = np.column_stack([(cols[pick] + 0.5) * px_mm, (rows[pick] + 0.5) * px_mm])
    assert (field_at(params, points) > params.threshold).mean() > 0.95


@pytest.mark.parametrize("params", [p for p in VARIANTS + EXTRA_VARIANTS if p.render == "contours"])
def test_contour_dashes_are_bands_across_the_threshold_level(params: QuasicrystalParams) -> None:
    band = generated(params).meta["band_mm"]
    assert isinstance(band, float)
    for hole in hole_geoms(params):
        # A disk wider than the band only fits at a sharp bend of the band (<= 0.586 band for a right angle).
        assert hole.buffer(-0.6 * band).is_empty
        values = field_at(params, shapely.get_coordinates(hole))
        assert values.min() < params.threshold < values.max()


def test_threshold_sets_the_white_share_of_blobs() -> None:
    inner = inner_box(SMALL["width_mm"], SMALL["height_mm"], QuasicrystalParams().frame_mm).area
    low, mid, high = (
        shapely.area(hole_geoms(QuasicrystalParams(**SMALL, threshold=t))).sum() / inner
        for t in (-MAX_THRESHOLD, 0.0, MAX_THRESHOLD)
    )
    assert low > 0.6 > mid > 0.3 > high > 0.05


def test_symmetries_and_renders_differ() -> None:
    assert len({generated(params).holes for params in VARIANTS}) == len(VARIANTS)


def test_black_islands_are_joined_by_short_bridges() -> None:
    yy, xx = np.mgrid[:300, :300]
    border = (yy < 20) | (yy >= 280) | (xx < 20) | (xx >= 280)
    islands = np.hypot(yy - 100, xx - 100) < 25
    islands |= np.hypot(yy - 200, xx - 200) < 25
    islands |= np.hypot(yy - 100, xx - 230) < 15
    original = ~(border | islands)
    white = original.copy()
    join_black(white, 0.85 / RASTER_MM)
    _, count = ndimage.label(~white)
    assert count == 1
    # Three bridges of at most ~75 px each across white, about 17 px wide.
    assert (original & ~white).sum() < 3 * 75 * 19


def test_meta_reports_effective_parameters() -> None:
    blobs = generated(VARIANTS[0])
    assert blobs.name == "quasicrystal"
    assert blobs.meta == {
        "symmetry": "five",
        "folds": 5,
        "waves": 5,
        "wavelength_mm": 10.0,
        "threshold": 0.0,
        "render": "blobs",
        "holes": len(blobs.holes),
    }
    contours = generated(QuasicrystalParams(**SMALL, symmetry="twelve", render="contours"))
    assert {k: contours.meta[k] for k in ("folds", "waves", "band_mm", "dash_mm", "spacing_mm")} == {
        "folds": 12,
        "waves": 6,
        "band_mm": 1.8,
        "dash_mm": 20.0,
        "spacing_mm": 3.3,
    }


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"wavelength_mm": 5.9}, "wavelength_mm >= 6"),
        ({"wavelength_mm": 6.5, "render": "contours"}, "wavelength_mm >= 6.6"),
        ({"threshold": 0.31}, "threshold"),
        ({"threshold": -0.5}, "threshold"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(QuasicrystalParams(**{**SMALL, **override}))  # type: ignore[arg-type]


@pytest.mark.parametrize("params", VARIANTS + EXTRA_VARIANTS)
def test_small_sheet_passes_validation(params: QuasicrystalParams) -> None:
    report = validate(rasterize(generated(params), 200), 200, width_mm=SMALL["width_mm"], height_mm=SMALL["height_mm"])
    assert report.ok, str(report)


@pytest.mark.parametrize("params", VARIANTS + EXTRA_VARIANTS)
def test_small_sheet_passes_vector_validation(params: QuasicrystalParams) -> None:
    report = validate_vector(generated(params))
    assert report.ok, str(report)


@pytest.mark.parametrize("params", [QuasicrystalParams(symmetry=s, render=r) for s in SYMMETRIES for r in RENDERS])
def test_default_sheet_passes_vector_validation(params: QuasicrystalParams) -> None:
    report = validate_vector(generated(params))
    assert report.ok, str(report)


@pytest.mark.parametrize("render", RENDERS)
def test_default_sheet_passes_validation(render: str) -> None:
    pattern = generate(QuasicrystalParams(render=render))  # type: ignore[arg-type]
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
