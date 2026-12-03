from __future__ import annotations

import numpy as np
import pytest

from decor_plate.validate import Check, Report, validate

WIDTH_MM = 60.0
HEIGHT_MM = 50.0
FRAME_MM = 5.0
DPI = 254.0  # 10 px/mm


def _blank(dpi: float = DPI) -> np.ndarray:
    ppm = dpi / 25.4
    return np.zeros((round(HEIGHT_MM * ppm), round(WIDTH_MM * ppm)), dtype=bool)


def _fill(mask: np.ndarray, dpi: float, x0: float, y0: float, x1: float, y1: float, value: bool = True) -> None:
    """Set pixels whose centres lie inside the mm rectangle [x0, x1) x [y0, y1)."""
    ppm = dpi / 25.4
    ys = (np.arange(mask.shape[0]) + 0.5) / ppm
    xs = (np.arange(mask.shape[1]) + 0.5) / ppm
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
    assert {n for n, c in checks.items() if not c.ok} == {"connectivity"}
    assert "1 floating island" in checks["connectivity"].detail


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
