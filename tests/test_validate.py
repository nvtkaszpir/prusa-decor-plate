from __future__ import annotations

import math

import numpy as np
import pytest
import shapely

from decor_plate.patterns import PATTERNS
from decor_plate.render import rasterize
from decor_plate.spec import Pattern, Polygon
from decor_plate.validate import Check, Report, validate, validate_vector

WIDTH_MM = 60.0
HEIGHT_MM = 50.0
FRAME_MM = 5.0
DPI = 254.0  # 10 px/mm


def _blank(dpi: float = DPI) -> np.ndarray:
    ppm = dpi / 25.4
    return np.zeros((round(HEIGHT_MM * ppm), round(WIDTH_MM * ppm)), dtype=bool)


def _fill(mask: np.ndarray, dpi: float, x0: float, y0: float, x1: float, y1: float, value: bool = True) -> None:
    """Set pixels whose centres lie inside the mm rectangle [x0, x1) x [y0, y1) (per-axis scale, as rasterize)."""
    ys = (np.arange(mask.shape[0]) + 0.5) * HEIGHT_MM / mask.shape[0]
    xs = (np.arange(mask.shape[1]) + 0.5) * WIDTH_MM / mask.shape[1]
    mask[np.ix_((ys >= y0) & (ys < y1), (xs >= x0) & (xs < x1))] = value


def _framed(dpi: float = DPI) -> np.ndarray:
    mask = _blank(dpi)
    _fill(mask, dpi, 0, 0, WIDTH_MM, HEIGHT_MM)
    _fill(mask, dpi, FRAME_MM, FRAME_MM, WIDTH_MM - FRAME_MM, HEIGHT_MM - FRAME_MM, value=False)
    return mask


def _grid(dpi: float = DPI, skip: tuple[int, ...] = ()) -> np.ndarray:
    """Frame plus 12 vertical 2 mm bars with 2 mm gaps (x = 7..9, 11..13, ..., 51..53)."""
    mask = _framed(dpi)
    for i in range(12):
        if i not in skip:
            x = 7 + 4 * i
            _fill(mask, dpi, x, FRAME_MM, x + 2, HEIGHT_MM - FRAME_MM)
    return mask


def _run(mask: np.ndarray, dpi: float = DPI) -> dict[str, Check]:
    report = validate(mask, dpi, width_mm=WIDTH_MM, height_mm=HEIGHT_MM)
    return {check.name: check for check in report.checks}


def _failing(mask: np.ndarray, dpi: float = DPI) -> set[str]:
    return {name for name, check in _run(mask, dpi).items() if not check.ok}


@pytest.mark.parametrize("dpi", [127.0, 150.0, 254.0, 300.0, 600.0])
def test_valid_grid_passes_everything(dpi: float) -> None:
    report = validate(_grid(dpi), dpi, width_mm=WIDTH_MM, height_mm=HEIGHT_MM)
    assert report.ok, str(report)
    assert [c.name for c in report.checks] == [
        "dimensions",
        "frame",
        "connectivity",
        "coverage",
        "min_feature",
        "min_gap",
    ]


@pytest.mark.parametrize("dpi", [127.0, 254.0])
def test_thin_bar_fails_min_feature(dpi: float) -> None:
    mask = _grid(dpi, skip=(1,))
    _fill(mask, dpi, 11, FRAME_MM, 12, HEIGHT_MM - FRAME_MM)  # 1.0 mm bar, gaps 2 mm / 3 mm
    checks = _run(mask, dpi)
    assert {n for n, c in checks.items() if not c.ok} == {"min_feature"}
    assert "x 11.0-12.0 mm" in checks["min_feature"].detail


def test_near_miss_bar_fails_min_feature_at_254_dpi() -> None:
    mask = _grid(skip=(1,))
    _fill(mask, DPI, 11, FRAME_MM, 12.4, HEIGHT_MM - FRAME_MM)  # 1.4 mm bar
    assert _failing(mask) == {"min_feature"}


@pytest.mark.parametrize("width_mm", [1.5, 1.6])
def test_bar_at_or_above_minimum_passes(width_mm: float) -> None:
    mask = _grid(skip=(1,))
    _fill(mask, DPI, 11, FRAME_MM, 11 + width_mm, HEIGHT_MM - FRAME_MM)
    assert _failing(mask) == set()


def test_narrow_gap_fails_min_gap() -> None:
    mask = _grid()
    _fill(mask, DPI, 10, FRAME_MM, 11, HEIGHT_MM - FRAME_MM)  # bar 1 becomes 10..13 -> 1 mm gap at 9..10
    checks = _run(mask)
    assert {n for n, c in checks.items() if not c.ok} == {"min_gap"}
    assert "x 9.0-10.0 mm" in checks["min_gap"].detail


def test_floating_island_fails_connectivity() -> None:
    mask = _grid(skip=(5, 6))  # 10 mm wide empty slot at x = 25..35
    _fill(mask, DPI, 28.5, 20, 31.5, 23)
    checks = _run(mask)
    assert {n for n, c in checks.items() if not c.ok} == {"connectivity"}
    assert "1 floating island" in checks["connectivity"].detail
    assert "x 28.5-31.5 mm, y 20.0-23.0 mm" in checks["connectivity"].detail


def test_diagonal_only_contact_is_an_island() -> None:
    mask = _grid(skip=(5, 6))  # 10 mm wide empty slot at x = 25..35
    _fill(mask, DPI, 25, 20, 30, 25)  # attached to bar 4 (x 23..25)
    _fill(mask, DPI, 30, 25, 33, 30)  # touches the block above only at one corner pixel
    checks = _run(mask)
    # The island is also 0 mm away from the block: the gap between them vanishes at the corner.
    assert {n for n, c in checks.items() if not c.ok} == {"connectivity", "min_gap"}
    assert "1 floating island" in checks["connectivity"].detail
    assert "x 30.0-30.7 mm, y 24.3-25.0 mm" in checks["min_gap"].detail


def test_notched_frame_fails_frame() -> None:
    mask = _grid()
    _fill(mask, DPI, 29, 0, 32, 3, value=False)  # 3 x 3 mm notch cut into the top frame edge
    checks = _run(mask)
    assert {n for n, c in checks.items() if not c.ok} == {"frame"}
    assert "900 of" in checks["frame"].detail


def test_frame_only_fails_coverage() -> None:
    assert _failing(_framed()) == {"coverage"}


@pytest.mark.parametrize("dpi", [127.0, 150.0, 254.0, 600.0])
def test_sharp_corners_do_not_false_positive(dpi: float) -> None:
    mask = _framed(dpi)
    _fill(mask, dpi, 10, 10, 25, 40)  # L-shape: tall block ...
    _fill(mask, dpi, 25, 30, 40, 40)  # ... plus a foot: convex and concave material corners
    _fill(mask, dpi, 28, 5, 29.5, 20)  # minimum-width stub hanging from the frame: free end with two corners
    _fill(mask, dpi, 45, 5, 55, 20)  # block attached to the frame
    _fill(mask, dpi, 47, 7, 53, 15, value=False)  # rectangular hole: convex gap corners
    _fill(mask, dpi, 5, 25, 10, 27)  # bridge from the frame to the L-shape
    checks = _run(mask, dpi)
    assert all(check.ok for check in checks.values()), [str(c) for c in checks.values() if not c.ok]


def test_wrong_shape_fails_dimensions() -> None:
    mask = _grid()[:, :-10]
    checks = _run(mask)
    assert not checks["dimensions"].ok
    assert "590x500 px" in checks["dimensions"].detail
    assert "expected 600x500 px" in checks["dimensions"].detail


def test_report_str_and_ok() -> None:
    report = Report((Check("frame", True, "solid"), Check("min_gap", False, "too thin")))
    assert not report.ok
    assert str(report) == "[PASS] frame: solid\n[FAIL] min_gap: too thin\nRESULT: FAIL"
    assert Report((Check("frame", True, "solid"),)).ok
    warned = Report((Check("frame", True, "solid"),), (Check("uniformity", False, "tile empty"),))
    assert warned.ok
    assert str(warned) == "[PASS] frame: solid\n[WARN] uniformity: tile empty\nRESULT: PASS"


# --- synthetic vector patterns (audit Q1 table), checked as vectors and as rendered rasters ---

SHEET: Polygon = ((0.0, 0.0), (WIDTH_MM, 0.0), (WIDTH_MM, HEIGHT_MM), (0.0, HEIGHT_MM))


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _circle(cx: float, cy: float, d: float, n: int = 64) -> Polygon:
    return tuple(
        (cx + d / 2 * math.cos(2 * math.pi * i / n), cy + d / 2 * math.sin(2 * math.pi * i / n)) for i in range(n)
    )


def _holes(*holes: Polygon) -> Pattern:
    return Pattern(WIDTH_MM, HEIGHT_MM, (SHEET,), "test", holes=holes)


def _raw(*polygons: Polygon) -> Pattern:
    """Frame rectangles plus raw material polygons, no holes."""
    f, w, h = FRAME_MM, WIDTH_MM, HEIGHT_MM
    frame = (_rect(0, 0, w, f), _rect(0, h - f, w, h), _rect(0, f, f, h - f), _rect(w - f, f, w, h - f))
    return Pattern(w, h, frame + polygons, "test")


def _vector_failing(pattern: Pattern) -> dict[str, str]:
    return {c.name: c.detail for c in validate_vector(pattern).checks if not c.ok}


def _raster_failing(pattern: Pattern, dpi: float) -> set[str]:
    report = validate(rasterize(pattern, dpi), dpi, width_mm=WIDTH_MM, height_mm=HEIGHT_MM)
    return {c.name for c in report.checks if not c.ok}


def _ring_with_tether(strand_mm: float) -> Polygon:
    """A hole around a 10 x 6 mm island whose only tie to the material is a strand ``strand_mm`` wide."""
    island = shapely.box(20, 20, 30, 26)
    strand = shapely.box(30, 23 - strand_mm / 2, 35.5, 23 + strand_mm / 2)
    ring = shapely.box(15, 15, 35, 31).difference(island.union(strand))
    return tuple(ring.exterior.coords)[:-1]


def _merged_circles(opening_mm: float) -> Polygon:
    """Two 4 mm round holes overlapping so that they join through an opening ``opening_mm`` wide."""
    distance = 2 * math.sqrt(4 - (opening_mm / 2) ** 2)
    merged = shapely.Polygon(_circle(20, 25, 4, 256)).union(shapely.Polygon(_circle(20 + distance, 25, 4, 256)))
    return tuple(merged.exterior.coords)[:-1]


def test_valid_vector_pattern_passes_both_validators() -> None:
    pattern = _holes(_rect(10, 10, 25, 40), _rect(26.5, 10, 40, 40), _circle(48, 25, 1.5))
    report = validate_vector(pattern)
    assert report.ok, str(report)
    assert [c.name for c in report.checks] == [
        "vector_frame",
        "vector_connectivity",
        "vector_min_feature",
        "vector_min_gap",
    ]
    for dpi in (300.0, 600.0):
        assert _raster_failing(pattern, dpi) == set()


# (pattern, failing vector check, failing raster check at 300 and 600 dpi)
VIOLATIONS = {
    "4.9 mm frame": (_holes(_rect(4.9, 10, 20, 40)), "vector_frame", "frame"),
    "corner-only contact": (_raw(_rect(5, 20, 30, 26), _rect(30, 26, 36, 32)), "vector_connectivity", "connectivity"),
    "island 0.5 mm from the frame": (_raw(_rect(5.5, 20, 15, 26)), "vector_connectivity", "connectivity"),
    "0.14 mm corner neck": (_raw(_rect(5, 20, 30.1, 26.1), _rect(30, 26, 36, 32)), "vector_min_feature", "min_feature"),
    "0.3 mm wall": (_holes(_rect(10, 10, 22, 20), _rect(22.3, 10, 34.3, 20)), "vector_min_feature", "min_feature"),
    "0.3 mm tether": (_holes(_ring_with_tether(0.3)), "vector_min_feature", "min_feature"),
    "0.3 mm slit": (_holes(_rect(10, 10, 10.3, 20)), "vector_min_gap", "min_gap"),
    "0.3 mm pinhole": (_holes(_rect(10, 10, 10.3, 10.3)), "vector_min_gap", "min_gap"),
    "holes merged through 0.3 mm": (_holes(_merged_circles(0.3)), "vector_min_gap", "min_gap"),
    "holes merged through 1.0 mm": (_holes(_merged_circles(1.0)), "vector_min_gap", "min_gap"),
}


@pytest.mark.parametrize("case", list(VIOLATIONS))
def test_violation_fails_vector_and_raster(case: str) -> None:
    pattern, vector_check, raster_check = VIOLATIONS[case]
    assert vector_check in _vector_failing(pattern)
    for dpi in (300.0, 600.0):
        assert raster_check in _raster_failing(pattern, dpi), dpi


def test_near_miss_bar_and_slot_fail_vector() -> None:
    # 1.45 mm passes the raster check even at 600 dpi (sub-pixel limit); the vector check is exact.
    bar = _holes(_rect(10, 10, 25, 40), _rect(26.45, 10, 40, 40))
    assert "narrowest 1.450 mm" in _vector_failing(bar)["vector_min_feature"]
    slot = _holes(_rect(10, 10, 11.45, 40))
    assert "narrowest 1.450 mm" in _vector_failing(slot)["vector_min_gap"]
    tether = _holes(_ring_with_tether(1.45))
    assert "peninsula" in _vector_failing(tether)["vector_min_feature"]
    for pattern in (bar, slot, tether):
        assert set(_vector_failing(pattern)) <= {"vector_min_feature", "vector_min_gap"}


def test_sub_micron_dent_is_not_a_peninsula() -> None:
    # A 5 um deep, 10 um wide dent in a hole edge (as left where buffered arcs meet) traps a ~3e-5 mm2 speck
    # when the hole is dilated; it is numerical noise, not material behind a neck.
    dent = ((10, 10), (30, 10), (30, 20), (20.005, 20), (20, 19.995), (19.995, 20), (10, 20))
    assert "vector_min_feature" not in _vector_failing(_holes(dent))


def test_white_neck_reports_width_and_location() -> None:
    detail = _vector_failing(_holes(_merged_circles(0.9)))["vector_min_gap"]
    assert "1 with a neck" in detail
    assert "narrowest 0.9" in detail
    assert "(21.9" in detail  # the neck lies between the two circle centres (x 20 and ~23.97)


@pytest.mark.parametrize(("diameter", "web"), [(1.6, 1.0), (2.0, 1.0), (3.0, 1.3), (4.0, 1.3), (6.0, 1.3)])
def test_thin_webs_between_round_holes_fail_vector(diameter: float, web: float) -> None:
    pitch = diameter + web
    holes = [
        _circle(8 + diameter / 2 + i * pitch, 8 + diameter / 2 + j * pitch, diameter)
        for i in range(int(44 / pitch))
        for j in range(int(34 / pitch))
    ]
    detail = _vector_failing(_holes(*holes))["vector_min_feature"]
    assert f"narrowest {web:.3f} mm" in detail


def test_round_holes_with_minimum_webs_pass_vector() -> None:
    pitch = 3.0 + 1.5
    holes = [_circle(9.5 + i * pitch, 9.5 + j * pitch, 3.0) for i in range(9) for j in range(7)]
    assert validate_vector(_holes(*holes)).ok


def test_uniformity_warning_does_not_fail() -> None:
    mask = _grid()
    _fill(mask, DPI, FRAME_MM, FRAME_MM, 17.5, 15)  # top-left 12.5 x 10 mm tile solid
    report = validate(mask, DPI, width_mm=WIDTH_MM, height_mm=HEIGHT_MM)
    assert report.ok, str(report)
    assert [w.name for w in report.warnings] == ["uniformity"]
    assert "tile row 1, column 1 (x 5.0-17.5 mm, y 5.0-15.0 mm) is 100.0% material" in report.warnings[0].detail
    assert "[WARN] uniformity:" in str(report)
    assert validate(_grid(), DPI, width_mm=WIDTH_MM, height_mm=HEIGHT_MM).warnings == ()


@pytest.mark.parametrize("name", ["maze", "voronoi", "honeycomb", "carbon", "kumiko", "morse", "digits"])
def test_neck_free_defaults_pass_both_validators(name: str) -> None:
    params_cls, generate = PATTERNS[name]
    pattern = generate(params_cls())
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
    raster = validate(rasterize(pattern, 300), 300)
    assert raster.ok, str(raster)
