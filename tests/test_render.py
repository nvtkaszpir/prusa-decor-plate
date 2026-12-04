from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import shapely
from PIL import Image

from decor_plate import AUTHOR, REPO_URL
from decor_plate.render import _rasterize_window, rasterize, save_gallery, save_png, save_preview, save_svg
from decor_plate.spec import Pattern, Polygon
from decor_plate.validate import validate

SVG_NS = "{http://www.w3.org/2000/svg}"


def rect(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def octagon(cx: float, cy: float, r: float) -> Polygon:
    angles = np.radians(22.5 + 45.0 * np.arange(8))
    return tuple((float(cx + r * np.cos(a)), float(cy + r * np.sin(a))) for a in angles)


def rotated_rect(cx: float, cy: float, w: float, h: float, deg: float) -> Polygon:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    corners = ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))
    return tuple((float(cx + x * c - y * s), float(cy + x * s + y * c)) for x, y in corners)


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


def test_rotated_square_area_is_unbiased() -> None:
    # Pixel-centre sampling has no outline growth; Pillow's polygon fill came out +0.33% here,
    # which a 0.5% tolerance would not catch.
    mask = rasterize(Pattern(20.0, 20.0, (rotated_rect(10, 10, 10, 10, 30),), "rot"), 254)
    assert mask.sum() == pytest.approx(100 * 100, rel=0.001)


def test_generic_rectangle_matches_rect_fast_path() -> None:
    # Half-pixel-aligned edges (x.x5 mm at 10 px/mm) are the tie case of the centre rule.
    fast = rect(2.05, 3.05, 12.35, 9.95)
    generic = ((2.05, 3.05), (7.0, 3.05), (12.35, 3.05), (12.35, 9.95), (2.05, 9.95))
    a = rasterize(Pattern(20.0, 20.0, (fast,), "fast"), 254)
    b = rasterize(Pattern(20.0, 20.0, (generic,), "generic"), 254)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "shape",
    [
        ((30.5, 20.5), (20.5, 30.5), (10.5, 20.5), (20.5, 10.5)),  # every vertex on a pixel centre
        ((14.5, 12.5), (26.5, 12.5), (32.5, 20.5), (26.5, 28.5), (14.5, 28.5), (8.5, 20.5)),  # edges on rows
    ],
)
def test_vertices_and_edges_on_pixel_centres_fill_exactly(shape: Polygon) -> None:
    # 1 px/mm: x.5 mm is exactly a pixel centre. Centres strictly inside must be filled, centres
    # outside must not; centres on the boundary may go either way (tie rule).
    centre = np.mgrid[0:40, 0:40] + 0.5
    inside = shapely.contains_xy(shapely.Polygon(shape), centre[1], centre[0])
    touching = shapely.intersects_xy(shapely.Polygon(shape), centre[1], centre[0])
    material = rasterize(Pattern(40.0, 40.0, (shape,), "on-centres"), 25.4)
    holed = rasterize(Pattern(40.0, 40.0, (rect(0, 0, 40, 40),), "on-centres", holes=(shape,)), 25.4)
    for filled in (material, ~holed):
        assert not (inside & ~filled).any()
        assert not (filled & ~touching).any()


@pytest.mark.parametrize("shift_mm", [0.0, 0.0125, 0.0275])
def test_slanted_min_width_band_between_holes_passes_validation(shift_mm: float) -> None:
    # A 1.5 mm material band at 30 deg between two straight-edged holes used to lose ~1 px
    # because Pillow grew every hole by its outline, failing min_feature at 600 dpi.
    w = h = 60.0
    f = 5.0
    frame = (rect(0, 0, w, f), rect(0, h - f, w, h), rect(0, f, f, h - f), rect(w - f, f, w, h - f))
    inner = rect(f, f, w - f, h - f)
    a = np.radians(30.0)
    normal = np.array([-np.sin(a), np.cos(a)]) * (1.5 / 2 + 3.0)  # band half-width + hole half-width
    cx = cy = w / 2 + shift_mm
    holes = tuple(rotated_rect(cx + dx, cy + dy, 24, 6, 30) for dx, dy in (-normal, normal))
    pattern = Pattern(w, h, (*frame, inner), "band", holes=holes)
    report = validate(rasterize(pattern, 600), 600, width_mm=w, height_mm=h)
    assert {c.name: c.ok for c in report.checks}["min_feature"], report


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
    assert root.findall(f"{SVG_NS}rect") == []  # white is the page, not a cut
    (path,) = root.findall(f"{SVG_NS}path")
    assert path.get("fill") == "#000000"
    assert path.get("fill-rule") == "nonzero"

    d = path.get("d") or ""
    # The overlapping rectangles are dissolved into one outline.
    assert d.count("M") == 1 and d.count("Z") == 1
    assert "15.125" in d and "12.3333" in d and "12.33333" not in d and "5.0" not in d
    assert _subpath_areas(d)[0] > 0

    inv = ET.parse(inverted).getroot()
    assert inv.find(f"{SVG_NS}rect").get("fill") == "#000000"  # type: ignore[union-attr]
    assert inv.find(f"{SVG_NS}path").get("fill") == "#ffffff"  # type: ignore[union-attr]


def _svg_subpaths(out: Path) -> list[np.ndarray]:
    (path,) = ET.parse(out).getroot().findall(f"{SVG_NS}path")
    return [
        np.array([float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", sub)]).reshape(-1, 2)
        for sub in re.findall(r"M([^Z]*)Z", path.get("d") or "")
    ]


def _winding_mask(subpaths: list[np.ndarray], width_mm: float, height_mm: float, dpi: float) -> np.ndarray:
    """Independent nonzero winding-number rasteriser sampling pixel centres (SVG renderer model)."""
    hpx, wpx = rasterize(Pattern(width_mm, height_mm, (), "dims"), dpi).shape
    cy = (np.arange(hpx)[:, None] + 0.5) * height_mm / hpx
    cx = (np.arange(wpx)[None, :] + 0.5) * width_mm / wpx
    winding = np.zeros((hpx, wpx), dtype=np.int32)
    for ring in subpaths:
        for (x0, y0), (x1, y1) in zip(ring, np.roll(ring, -1, axis=0)):
            if y0 == y1:
                continue
            crosses = (np.minimum(y0, y1) <= cy) & (cy < np.maximum(y0, y1))
            x_at = x0 + (cy - y0) * (x1 - x0) / (y1 - y0)
            winding += np.where(crosses & (x_at > cx), 1 if y1 > y0 else -1, 0)
    return winding != 0


def _hole_pattern() -> Pattern:
    w = h = 40.0
    f = 5.0
    frame = (rect(0, 0, w, f), rect(0, h - f, w, h), rect(0, f, f, h - f), rect(w - f, f, w, h - f))
    holes = (octagon(14.03, 13.97, 4.1), rotated_rect(26.01, 25.99, 9, 4, 30), rect(8.02, 28.03, 16.01, 31.98))
    return Pattern(w, h, (*frame, rect(f, f, w - f, h - f)), "holes", holes=holes)


def _bar_pattern() -> Pattern:
    # Carbon-like weave: abutting and overlapping bars, no holes.
    w = h = 40.0
    f = 5.0
    frame = (rect(0, 0, w, f), rect(0, h - f, w, h), rect(0, 0, f, h), rect(w - f, 0, w, h))
    bars = tuple(rect(f, y, w - f, y + 2.03) for y in np.arange(8.01, 32.0, 4.0))
    posts = tuple(rect(x, f, x + 2.01, h - f) for x in np.arange(10.02, 30.0, 6.0))
    slant = (rotated_rect(20.01, 20.02, 30, 1.97, 33),)
    return Pattern(w, h, frame + bars + posts + slant, "bars")


@pytest.mark.parametrize("pattern", [_hole_pattern(), _bar_pattern()], ids=["holes", "bars"])
def test_save_svg_nonzero_fill_matches_rasterize(tmp_path: Path, pattern: Pattern) -> None:
    out = tmp_path / "p.svg"
    save_svg(pattern, out)
    dpi = 100.0
    np.testing.assert_array_equal(
        _winding_mask(_svg_subpaths(out), pattern.width_mm, pattern.height_mm, dpi), rasterize(pattern, dpi)
    )


def test_save_svg_writes_dissolved_outline_only(tmp_path: Path) -> None:
    pattern = _hole_pattern()
    out = tmp_path / "p.svg"
    save_svg(pattern, out)
    subpaths = _svg_subpaths(out)
    assert len(subpaths) == 1 + len(pattern.holes)
    areas = [float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2 for p in subpaths]
    assert sum(a > 0 for a in areas) == 1 and sum(a < 0 for a in areas) == len(pattern.holes)
    # No edge runs along the seam between the frame bars and the inner rectangle.
    seam = shapely.box(5, 5, 35, 35).exterior
    for ring in subpaths:
        assert shapely.intersection(shapely.LinearRing(ring), seam).length == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("invert", [False, True])
def test_save_preview_has_requested_width(tmp_path: Path, invert: bool) -> None:
    out = tmp_path / "preview.png"
    save_preview(framed_pattern(), out, width_px=640, invert=invert)
    with Image.open(out) as img:
        assert img.format == "PNG"
        assert img.width == 640
        assert img.height > 640 // 2


def test_save_png_carries_author_metadata_and_identical_pixels(tmp_path: Path) -> None:
    mask = rasterize(framed_pattern(), 100)
    tagged, plain = tmp_path / "tagged.png", tmp_path / "plain.png"
    save_png(mask, tagged, 100, title="test-bars")
    Image.fromarray(~mask).save(plain, format="PNG")

    with Image.open(tagged) as img:
        info = dict(img.text)  # type: ignore[attr-defined]
        pixels = np.asarray(img)
    assert info["Author"] == AUTHOR
    assert info["Source"] == REPO_URL
    assert info["Copyright"] == f"© 2026 {AUTHOR}"
    assert "MIT" not in info["Copyright"]
    assert info["Software"].startswith("decor-plate")
    assert info["Title"] == "test-bars"
    with Image.open(plain) as img:
        np.testing.assert_array_equal(pixels, np.asarray(img))

    untitled = tmp_path / "untitled.png"
    save_png(mask, untitled, 100)
    with Image.open(untitled) as img:
        assert img.text["Author"] == AUTHOR  # type: ignore[attr-defined]
        assert "Title" not in img.text  # type: ignore[attr-defined]


def test_save_svg_has_dublin_core_metadata(tmp_path: Path) -> None:
    out = tmp_path / "meta.svg"
    save_svg(Pattern(20.0, 10.0, (rect(1, 2, 3, 4),), "a < b & c"), out)

    root = ET.parse(out).getroot()
    assert root.find(f"{SVG_NS}title").text == "a < b & c"  # type: ignore[union-attr]
    desc = root.find(f"{SVG_NS}desc").text or ""  # type: ignore[union-attr]
    assert AUTHOR in desc and REPO_URL in desc and "MIT" not in desc
    dc = "{http://purl.org/dc/elements/1.1/}"
    work = root.find(f"{SVG_NS}metadata/{{http://www.w3.org/1999/02/22-rdf-syntax-ns#}}RDF")
    assert work is not None
    assert work.findtext(f".//{dc}creator") == AUTHOR
    assert work.findtext(f".//{dc}source") == REPO_URL
    assert work.findtext(f".//{dc}rights") == f"© 2026 {AUTHOR}"
    assert work.findtext(f".//{dc}title") == "a < b & c"
    (ring,) = _svg_subpaths(out)
    assert shapely.Polygon(ring).equals(shapely.box(1, 2, 3, 4))


def test_preview_and_gallery_carry_author_metadata(tmp_path: Path) -> None:
    preview, gallery = tmp_path / "preview.png", tmp_path / "gallery.png"
    save_preview(framed_pattern(), preview, width_px=640)
    save_gallery([framed_pattern(), framed_pattern()], gallery, columns=2, thumb_px=100)
    for out in (preview, gallery):
        with Image.open(out) as img:
            assert img.text["Author"] == AUTHOR  # type: ignore[attr-defined]
            assert img.text["Source"] == REPO_URL  # type: ignore[attr-defined]
    with Image.open(preview) as img:
        assert img.text["Title"] == "test-bars"  # type: ignore[attr-defined]
