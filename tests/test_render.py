from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from decor_plate.render import _rasterize_window, rasterize, save_png, save_preview, save_svg
from decor_plate.spec import Pattern, Polygon

SVG_NS = "{http://www.w3.org/2000/svg}"


def rect(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def octagon(cx: float, cy: float, r: float) -> Polygon:
    angles = np.radians(22.5 + 45.0 * np.arange(8))
    return tuple((float(cx + r * np.cos(a)), float(cy + r * np.sin(a))) for a in angles)


def framed_pattern() -> Pattern:
    w, h, f = 254.0, 251.0, 5.0
    frame = (rect(0, 0, w, f), rect(0, h - f, w, h), rect(0, 0, f, h), rect(w - f, 0, w, h))
    bars = tuple(rect(f, y, w - f, y + 2.0) for y in np.arange(9.0, h - f, 4.0))
    return Pattern(w, h, frame + bars, "test-bars", {"tile_mm": 16.0, "bar_mm": 2.0, "gap_mm": 2.0})


@pytest.mark.parametrize(("dpi", "shape"), [(600, (5929, 6000)), (100, (988, 1000))])
def test_rasterize_shape_follows_dims_formula(dpi: float, shape: tuple[int, int]) -> None:
    mask = rasterize(Pattern(254.0, 251.0, (), "empty"), dpi)
    assert mask.dtype == bool
    assert mask.shape == shape
    assert not mask.any()


def test_square_lands_exactly_on_pixels() -> None:
    mask = rasterize(Pattern(30.0, 20.0, (rect(5, 5, 15, 15),), "sq"), 254)  # 10 px/mm
    assert mask.shape == (200, 300)
    assert mask.sum() == 100 * 100
    assert mask[50:150, 50:150].all()


def test_rectangle_orientation_and_closing_point_do_not_matter() -> None:
    ccw = ((5.0, 5.0), (5.0, 15.0), (15.0, 15.0), (15.0, 5.0), (5.0, 5.0))
    a = rasterize(Pattern(30.0, 20.0, (rect(5, 5, 15, 15),), "a"), 254)
    b = rasterize(Pattern(30.0, 20.0, (ccw,), "b"), 254)
    np.testing.assert_array_equal(a, b)


def test_touching_rectangles_leave_no_gap() -> None:
    pattern = Pattern(10.0, 10.0, (rect(0, 0, 3.33, 10), rect(3.33, 0, 10, 10)), "pair")
    for dpi in (100, 127, 150):
        mask = rasterize(pattern, dpi)
        assert mask.all(), dpi


def test_rectangles_outside_the_sheet_are_clipped() -> None:
    mask = rasterize(Pattern(10.0, 10.0, (rect(-5, -5, 2, 2), rect(8, 8, 20, 20)), "clip"), 254)
    assert mask.shape == (100, 100)
    assert mask[:20, :20].all()
    assert mask[80:, 80:].all()
    assert mask.sum() == 2 * 20 * 20


def test_generic_polygon_area_is_close() -> None:
    triangle = ((0.0, 0.0), (20.0, 0.0), (0.0, 20.0))
    mask = rasterize(Pattern(20.0, 20.0, (triangle,), "tri"), 254)
    assert mask.sum() == pytest.approx(200 * 100, rel=0.03)
    assert mask[0, 0] and mask[0, 195] and mask[195, 0]
    assert not mask[199, 199]


def test_rect_hole_is_cleared_pixel_exactly() -> None:
    pattern = Pattern(20.0, 20.0, (rect(0, 0, 20, 20),), "ring", holes=(rect(5, 5, 15, 15),))
    mask = rasterize(pattern, 254)  # 10 px/mm
    assert mask.sum() == 200 * 200 - 100 * 100
    assert not mask[50:150, 50:150].any()
    assert mask[:50].all() and mask[150:].all() and mask[:, :50].all() and mask[:, 150:].all()


def test_octagon_hole_is_cleared() -> None:
    pattern = Pattern(20.0, 20.0, (rect(0, 0, 20, 20),), "oct", holes=(octagon(10, 10, 6),))
    mask = rasterize(pattern, 254)
    assert not mask[100, 100]
    assert mask[0, 0] and mask[0, 199] and mask[199, 0] and mask[199, 199]
    hole_area_px = 2 * np.sqrt(2) * 60**2  # regular octagon with 60 px circumradius
    assert 200 * 200 - mask.sum() == pytest.approx(hole_area_px, rel=0.03)


@pytest.mark.parametrize("shape", [rect(3.33, 2.71, 15.07, 17.49), octagon(10, 10, 7.3)])
def test_hole_matching_its_polygon_leaves_nothing(shape: Polygon) -> None:
    # Holes use the same scan conventions as polygons, so an identical hole cancels exactly.
    pattern = Pattern(20.0, 20.0, (shape,), "cancel", holes=(shape,))
    for dpi in (100, 127, 254):
        assert not rasterize(pattern, dpi).any(), dpi


def test_window_raster_honours_holes() -> None:
    pattern = Pattern(20.0, 20.0, (rect(0, 0, 20, 20),), "oct", holes=(octagon(10, 10, 6),))
    window = _rasterize_window(pattern, (5.0, 5.0), (10.0, 10.0), 254)
    assert window.shape == (100, 100)
    assert not window[50, 50]
    assert window[0, 0] and window[99, 99]


def test_save_png_roundtrip(tmp_path: Path) -> None:
    mask = rasterize(Pattern(30.0, 20.0, (rect(5, 5, 15, 15),), "sq"), 150)
    normal, inverted = tmp_path / "normal.png", tmp_path / "inverted.png"
    save_png(mask, normal, 150)
    save_png(mask, inverted, 150, invert=True)

    with Image.open(normal) as img:
        assert img.format == "PNG"
        assert img.mode == "1"
        assert img.size == (mask.shape[1], mask.shape[0])
        assert img.info["dpi"] == pytest.approx((150, 150), abs=0.5)
        white = np.asarray(img, dtype=bool)
    np.testing.assert_array_equal(white, ~mask)  # material is black

    with Image.open(inverted) as img:
        np.testing.assert_array_equal(np.asarray(img, dtype=bool), mask)


def _subpath_areas(d: str) -> list[float]:
    areas = []
    for sub in re.findall(r"M([^Z]*)Z", d):
        nums = np.array([float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", sub)])
        xs, ys = nums[0::2], nums[1::2]
        areas.append(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2)
    return areas


def test_save_svg_structure_and_colors(tmp_path: Path) -> None:
    cw = rect(5, 5, 15.125, 15)
    ccw = tuple(reversed(rect(10, 2.5, 20, 12.3333333)))
    pattern = Pattern(30.0, 20.0, (cw, ccw), "two & more")
    normal, inverted = tmp_path / "n.svg", tmp_path / "i.svg"
    save_svg(pattern, normal)
    save_svg(pattern, inverted, invert=True)

    root = ET.parse(normal).getroot()
    assert root.tag == f"{SVG_NS}svg"
    assert root.get("width") == "30mm"
    assert root.get("height") == "20mm"
    assert root.get("viewBox") == "0 0 30 20"
    (bg,) = root.findall(f"{SVG_NS}rect")
    (path,) = root.findall(f"{SVG_NS}path")
    assert bg.get("fill") == "#ffffff"
    assert path.get("fill") == "#000000"
    assert path.get("fill-rule") == "nonzero"

    d = path.get("d") or ""
    assert d.count("M") == 2 and d.count("Z") == 2
    assert "15.125" in d and "12.3333" in d and "12.33333" not in d and "5.0" not in d
    # Overlapping subpaths share one winding, so nonzero fill renders their union.
    areas = _subpath_areas(d)
    assert all(a > 0 for a in areas) or all(a < 0 for a in areas)

    inv = ET.parse(inverted).getroot()
    assert inv.find(f"{SVG_NS}rect").get("fill") == "#000000"  # type: ignore[union-attr]
    assert inv.find(f"{SVG_NS}path").get("fill") == "#ffffff"  # type: ignore[union-attr]


def test_save_svg_holes_wind_opposite_to_material(tmp_path: Path) -> None:
    material = (rect(0, 0, 10, 20), tuple(reversed(rect(10, 0, 20, 20))))
    holes = (octagon(5, 10, 3), tuple(reversed(octagon(15, 10, 3))))
    out = tmp_path / "holes.svg"
    save_svg(Pattern(20.0, 20.0, material, "holes", holes=holes), out)

    (path,) = ET.parse(out).getroot().findall(f"{SVG_NS}path")
    assert path.get("fill-rule") == "nonzero"
    areas = _subpath_areas(path.get("d") or "")
    assert len(areas) == 4
    material_sign = np.sign(areas[0])
    assert material_sign != 0
    assert np.sign(areas[1]) == material_sign
    assert np.sign(areas[2]) == np.sign(areas[3]) == -material_sign


@pytest.mark.parametrize("invert", [False, True])
def test_save_preview_has_requested_width(tmp_path: Path, invert: bool) -> None:
    out = tmp_path / "preview.png"
    save_preview(framed_pattern(), out, width_px=640, invert=invert)
    with Image.open(out) as img:
        assert img.format == "PNG"
        assert img.width == 640
        assert img.height > 640 // 2
