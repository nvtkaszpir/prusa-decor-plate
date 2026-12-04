"""Raster/vector export of a :class:`Pattern`: production PNG and SVG plus a preview image.

Masks are boolean arrays (rows = y, columns = x) with ``True`` = material.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

from . import AUTHOR, REPO_URL
from .spec import FRAME_MM, Pattern, Point, Polygon

MM_PER_INCH = 25.4

_DETAIL_MM = 40.0
_SCALE_BAR_MM = 10.0
_SHEET_SHARE = 0.58  # fraction of the preview's panel width taken by the whole-sheet view

_CANVAS = (242, 242, 240)
_INK = (34, 34, 34)
_MUTED = (110, 110, 110)
_OUTLINE = (120, 120, 120)
_RULE = (205, 205, 205)
_SATIN_BASE = np.array([0x2B, 0x2B, 0x2B], dtype=np.float32)
_SATIN_MATERIAL = np.array([0x4A, 0x4A, 0x4A], dtype=np.float32)

_COPYRIGHT_YEAR = 2026  # fixed so repeated exports stay byte-identical
_COPYRIGHT = f"© {_COPYRIGHT_YEAR} {AUTHOR}"
_AUTHOR_ASCII = "Michal Sochon"  # for fonts without ł/ń glyphs
_REPO_SHORT = REPO_URL.removeprefix("https://")


def rasterize(pattern: Pattern, dpi: float) -> np.ndarray:
    """Rasterize the whole sheet; per-axis scale makes the sheet edges land exactly on pixel edges."""
    width_px = round(pattern.width_mm / MM_PER_INCH * dpi)
    height_px = round(pattern.height_mm / MM_PER_INCH * dpi)
    scale = (width_px / pattern.width_mm, height_px / pattern.height_mm)
    return _raster(pattern, (width_px, height_px), (0.0, 0.0), scale)


def save_png(
    mask: np.ndarray, path: str | Path, dpi: float, *, invert: bool = False, title: str | None = None
) -> None:
    """Write a 1-bit PNG: material black on white (swapped when ``invert``), with DPI and author metadata."""
    material = np.asarray(mask, dtype=bool)
    image = Image.fromarray(material if invert else ~material)
    description = f"Decor plate stencil: {title}" if title else None
    image.save(path, format="PNG", dpi=(dpi, dpi), optimize=True, pnginfo=_png_info(title, description))


def save_svg(pattern: Pattern, path: str | Path, *, invert: bool = False) -> None:
    """Write an SVG 1.1 document in mm units: the dissolved cut geometry as one nonzero path.

    The material (union of the polygons minus the union of the holes, clipped to the sheet) is
    written as its own outline only: each exterior ring with positive winding, each interior ring
    with negative winding, so no path edge runs through solid material. White is the page;
    ``invert`` adds a black background rect behind white material.
    """
    material_fill = "#ffffff" if invert else "#000000"
    w, h = _fmt(pattern.width_mm), _fmt(pattern.height_mm)
    d = " ".join(_material_subpaths(pattern))
    background = f'  <rect x="0" y="0" width="{w}" height="{h}" fill="#000000"/>\n' if invert else ""
    svg = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
        f'width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">\n'
        f"  <title>{escape(pattern.name)}</title>\n"
        f"  <desc>{escape(f'Decor plate stencil by {AUTHOR}, {REPO_URL}')}</desc>\n"
        "  <metadata>\n"
        '    <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'
        ' xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:cc="http://creativecommons.org/ns#">\n'
        '      <cc:Work rdf:about="">\n'
        f"        <dc:title>{escape(pattern.name)}</dc:title>\n"
        f"        <dc:creator>{escape(AUTHOR)}</dc:creator>\n"
        f"        <dc:source>{escape(REPO_URL)}</dc:source>\n"
        f"        <dc:rights>{escape(_COPYRIGHT)}</dc:rights>\n"
        "      </cc:Work>\n"
        "    </rdf:RDF>\n"
        "  </metadata>\n"
        f"{background}"
        f'  <path fill="{material_fill}" fill-rule="nonzero" d="{d}"/>\n'
        "</svg>\n"
    )
    Path(path).write_text(svg, encoding="utf-8")


def _material_subpaths(pattern: Pattern) -> list[str]:
    """Subpaths of ``union(polygons) - union(holes)`` clipped to the sheet, one per ring."""
    material = shapely.union_all([shapely.Polygon(p) for p in pattern.polygons])
    if pattern.holes:
        holes = shapely.union_all([shapely.Polygon(p) for p in pattern.holes])
        material = material.difference(holes)
    material = material.intersection(shapely.box(0.0, 0.0, pattern.width_mm, pattern.height_mm))
    subpaths: list[str] = []
    for part in shapely.get_parts(material):
        if not isinstance(part, shapely.Polygon) or part.is_empty:
            continue  # lines/points left by touching boundaries have no area
        subpaths.append(_subpath(tuple(part.exterior.coords)[:-1], positive=True))
        subpaths.extend(_subpath(tuple(ring.coords)[:-1], positive=False) for ring in part.interiors)
    return subpaths


def save_preview(
    pattern: Pattern, path: str | Path, *, width_px: int = 2400, invert: bool = False
) -> None:
    """Write a presentation PNG ``width_px`` wide.

    Left: the whole sheet styled like a satin decor sheet (material = lighter gloss).
    Right: a black/white detail of the top-left corner (``invert`` swaps its colours)
    with a 10 mm scale bar. Below: name, dimensions and the pattern's meta values.
    """
    margin = max(width_px // 40, 8)
    panels_px = width_px - 3 * margin
    sheet_dpi = round(panels_px * _SHEET_SHARE) / pattern.width_mm * MM_PER_INCH
    sheet = _satin(rasterize(pattern, sheet_dpi))

    detail_mm = min(_DETAIL_MM, pattern.width_mm, pattern.height_mm)
    detail_px = panels_px - sheet.width
    detail_mask = _rasterize_window(
        pattern, (0.0, 0.0), (detail_mm, detail_mm), detail_px / detail_mm * MM_PER_INCH
    )
    detail = Image.fromarray(np.where(detail_mask != invert, 0, 255).astype(np.uint8))

    title_size = max(width_px // 40, 12)
    body_size = max(width_px // 75, 10)
    title_font = ImageFont.load_default(size=title_size)
    body_font = ImageFont.load_default(size=body_size)
    title_line = round(title_size * 1.4)
    body_line = round(body_size * 1.5)

    frame = pattern.meta.get("frame_mm", FRAME_MM)
    caption = [
        (pattern.name, title_font, title_line, _INK),
        (
            f"{_fmt(pattern.width_mm)} x {_fmt(pattern.height_mm)} mm, frame {_fmt_value(frame)} mm",
            body_font,
            body_line,
            _INK,
        ),
    ]
    meta = "   |   ".join(
        f"{key}: {_fmt_value(value)}" for key, value in pattern.meta.items() if key != "frame_mm"
    )
    if meta:
        caption.append((meta, body_font, body_line, _MUTED))
    credit_font = _fit_font(_credit(body_font), body_size, width_px - 2 * margin)
    caption.append((_credit(credit_font), credit_font, body_line, _MUTED))

    panel_h = max(sheet.height, detail.height)
    label_y = margin + panel_h + margin // 2
    rule_y = label_y + body_line + margin // 2
    caption_y = rule_y + margin // 2
    height_px = caption_y + sum(line for _, _, line, _ in caption) + margin

    canvas = Image.new("RGB", (width_px, height_px), _CANVAS)
    draw = ImageDraw.Draw(canvas)
    outline_w = max(1, width_px // 1200)
    sheet_xy = (margin, margin)
    detail_xy = (width_px - margin - detail.width, margin)
    for image, (x, y) in ((sheet, sheet_xy), (detail, detail_xy)):
        canvas.paste(image, (x, y))
        draw.rectangle(
            (x - outline_w, y - outline_w, x + image.width - 1 + outline_w, y + image.height - 1 + outline_w),
            outline=_OUTLINE,
            width=outline_w,
        )

    _scale_bar(draw, detail_xy, detail.width, detail.width / detail_mm, body_font, margin // 3)

    draw.text((sheet_xy[0], label_y), "Full sheet", font=body_font, fill=_MUTED)
    draw.text(
        (detail_xy[0], label_y),
        f"Detail: top-left {_fmt(detail_mm)} x {_fmt(detail_mm)} mm",
        font=body_font,
        fill=_MUTED,
    )
    draw.line((margin, rule_y, width_px - margin, rule_y), fill=_RULE, width=outline_w)
    y = caption_y
    for text, font, line, color in caption:
        draw.text((margin, y), text, font=font, fill=color)
        y += line

    canvas.save(
        path,
        format="PNG",
        optimize=True,
        pnginfo=_png_info(pattern.name, f"Decor plate preview: {pattern.name}"),
    )


def save_gallery(
    patterns: Sequence[Pattern],
    path: str | Path,
    *,
    columns: int = 4,
    thumb_px: int = 600,
    invert: bool = False,
) -> None:
    """Write a PNG grid of black/white thumbnails ``thumb_px`` wide, each captioned with its name."""
    thumbs = [
        Image.fromarray(
            np.where(rasterize(p, thumb_px / p.width_mm * MM_PER_INCH) != invert, 0, 255).astype(np.uint8)
        )
        for p in patterns
    ]
    columns = min(columns, len(thumbs))
    rows = math.ceil(len(thumbs) / columns)
    margin = max(thumb_px // 12, 8)
    font_size = max(thumb_px // 20, 10)
    font = ImageFont.load_default(size=font_size)
    caption_gap = margin // 3
    cell_w = max(t.width for t in thumbs)
    cell_h = max(t.height for t in thumbs) + caption_gap + round(font_size * 1.5)
    outline_w = max(1, thumb_px // 300)

    grid_w = columns * cell_w + (columns + 1) * margin
    grid_h = rows * cell_h + (rows + 1) * margin
    credit_font = _fit_font(_credit(font), font_size, grid_w - 2 * margin)
    credit = _credit(credit_font)
    footer_h = round(font_size * 1.5) + margin // 2
    canvas = Image.new("RGB", (grid_w, grid_h + footer_h), _CANVAS)
    draw = ImageDraw.Draw(canvas)
    for index, (pattern, thumb) in enumerate(zip(patterns, thumbs, strict=True)):
        row, col = divmod(index, columns)
        x = margin + col * (cell_w + margin)
        y = margin + row * (cell_h + margin)
        canvas.paste(thumb, (x, y))
        draw.rectangle(
            (x - outline_w, y - outline_w, x + thumb.width - 1 + outline_w, y + thumb.height - 1 + outline_w),
            outline=_OUTLINE,
            width=outline_w,
        )
        _, top, right, _ = draw.textbbox((0, 0), pattern.name, font=font)
        draw.text(
            (x + (thumb.width - right) // 2, y + thumb.height + caption_gap - top),
            pattern.name,
            font=font,
            fill=_INK,
        )

    draw.text((margin, grid_h), credit, font=credit_font, fill=_MUTED)
    names = ", ".join(p.name for p in patterns)
    canvas.save(
        path,
        format="PNG",
        optimize=True,
        pnginfo=_png_info("decor-plate gallery", f"Decor plate gallery: {names}"),
    )


@functools.cache
def _software() -> str:
    try:
        return f"decor-plate {version('decor-plate')}"
    except PackageNotFoundError:
        return "decor-plate"


def _png_info(title: str | None, description: str | None) -> PngInfo:
    """PNG text chunks crediting the author; iTXt (UTF-8) where values may be non-ASCII."""
    info = PngInfo()
    info.add_itxt("Author", AUTHOR)
    info.add_itxt("Copyright", _COPYRIGHT)
    info.add_text("Source", REPO_URL)
    info.add_text("Software", _software())
    if title:
        info.add_itxt("Title", title)
    if description:
        info.add_itxt("Description", description)
    return info


def _credit(font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> str:
    """Visible credit line; ASCII author name when ``font`` lacks its glyphs."""
    name = AUTHOR if _has_glyphs(font, AUTHOR) else _AUTHOR_ASCII
    return f"© {name} · {_REPO_SHORT}"


def _has_glyphs(font: ImageFont.FreeTypeFont | ImageFont.ImageFont, text: str) -> bool:
    """True unless some non-ASCII char of ``text`` renders as the font's missing-glyph box."""
    try:
        missing = bytes(font.getmask("\U0010ffff"))
        return all(bytes(font.getmask(ch)) != missing for ch in set(text) if not ch.isascii())
    except UnicodeEncodeError:  # Pillow's bitmap fallback font is Latin-1 only
        return False


def _fit_font(text: str, size: int, max_width: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Default font at ``size``, shrunk (down to 6 px) until ``text`` fits ``max_width``."""
    font = ImageFont.load_default(size=size)
    while size > 6 and font.getlength(text) > max_width:
        size -= 1
        font = ImageFont.load_default(size=size)
    return font


def _rasterize_window(
    pattern: Pattern, origin_mm: tuple[float, float], size_mm: tuple[float, float], dpi: float
) -> np.ndarray:
    """Rasterize only the mm window ``[x0, x0 + w] x [y0, y0 + h]`` at ``dpi`` (cheap high-res crops)."""
    scale = dpi / MM_PER_INCH
    size_px = (round(size_mm[0] * scale), round(size_mm[1] * scale))
    return _raster(pattern, size_px, origin_mm, (scale, scale))


def _raster(
    pattern: Pattern,
    size_px: tuple[int, int],
    origin_mm: tuple[float, float],
    scale: tuple[float, float],
) -> np.ndarray:
    """Material mask: the union of the polygons with the union of the holes cleared."""
    mask = _fill(pattern.polygons, size_px, origin_mm, scale)
    if pattern.holes:
        mask &= ~_fill(pattern.holes, size_px, origin_mm, scale)
    return mask


def _fill(
    polygons: Sequence[Polygon],
    size_px: tuple[int, int],
    origin_mm: tuple[float, float],
    scale: tuple[float, float],
) -> np.ndarray:
    """OR all polygons into a ``(height, width)`` mask.

    A pixel is filled iff its centre lies inside a polygon; a centre exactly on an edge counts for
    the right/bottom edge only, so abutting polygons share an edge pixel-exactly. Axis-aligned
    rectangles take a slicing fast path (``[round(x0), round(x1)) x [round(y0), round(y1))``,
    the same rule); other polygons go through :func:`_scan_fill`.
    """
    ox, oy = origin_mm
    sx, sy = scale
    rects: list[tuple[float, float, float, float]] = []
    generic: list[Polygon] = []
    for polygon in polygons:
        rect = _as_rect(polygon)
        if rect is None:
            generic.append(polygon)
        else:
            rects.append(rect)

    if generic:
        mask = _scan_fill(generic, size_px, origin_mm, scale)
    else:
        mask = np.zeros((size_px[1], size_px[0]), dtype=bool)

    for x0, y0, x1, y1 in rects:
        c0, c1 = _edge((x0 - ox) * sx), _edge((x1 - ox) * sx)
        r0, r1 = _edge((y0 - oy) * sy), _edge((y1 - oy) * sy)
        mask[max(r0, 0) : max(r1, 0), max(c0, 0) : max(c1, 0)] = True
    return mask


def _scan_fill(
    polygons: Sequence[Polygon],
    size_px: tuple[int, int],
    origin_mm: tuple[float, float],
    scale: tuple[float, float],
) -> np.ndarray:
    """Vectorised even-odd scanline fill sampling pixel centres (no outline growth, unlike Pillow).

    Every edge is intersected with the rows whose centre ``r + 0.5`` lies in ``(y_min, y_max]``;
    sorted crossings pair up into spans per polygon and row, spans of all polygons are merged
    into disjoint runs, and the runs are painted with a cumulative sum over the flat image.
    """
    width, height = size_px
    ox, oy = origin_mm
    sx, sy = scale
    rings = [p[:-1] if len(p) > 1 and p[0] == p[-1] else p for p in polygons]
    counts = np.array([len(ring) for ring in rings])
    points = np.array([point for ring in rings for point in ring], dtype=float)
    x0 = (points[:, 0] - ox) * sx
    y0 = (points[:, 1] - oy) * sy
    starts = np.cumsum(counts) - counts
    following = np.arange(len(points)) + 1
    following[starts + counts - 1] = starts
    x1, y1 = x0[following], y0[following]

    row_lo = np.clip(np.floor(np.minimum(y0, y1) + 0.5), 0, height).astype(np.intp)
    row_hi = np.clip(np.floor(np.maximum(y0, y1) + 0.5), 0, height).astype(np.intp)
    rows_per_edge = row_hi - row_lo
    edge = np.repeat(np.arange(len(points)), rows_per_edge)
    rows = np.arange(len(edge)) - np.repeat(np.cumsum(rows_per_edge) - rows_per_edge, rows_per_edge)
    rows += row_lo[edge]
    xs = x0[edge] + (rows + 0.5 - y0[edge]) * (x1[edge] - x0[edge]) / (y1[edge] - y0[edge])
    polygon_id = np.repeat(np.arange(len(rings)), counts)[edge]
    # Row-major (row, polygon, x) order: crossings pair up per polygon and the span starts
    # come out nearly sorted, which makes the stable merge sort below almost free.
    order = np.lexsort((xs, rows * len(rings) + polygon_id))
    rows, xs = rows[order][0::2], xs[order]
    c0 = np.clip(np.floor(xs[0::2] + 0.5), 0, width).astype(np.intp)
    c1 = np.clip(np.floor(xs[1::2] + 0.5), 0, width).astype(np.intp)

    keep = c1 > c0
    if not keep.any():
        return np.zeros((height, width), dtype=bool)
    begin = rows[keep] * width + c0[keep]
    order = np.argsort(begin, kind="stable")
    begin = begin[order]
    # Merge overlapping or touching spans (also across a row break) into disjoint runs, so every
    # run start and end lands on its own flat index and the running sum stays 0/1.
    reach = np.maximum.accumulate((rows[keep] * width + c1[keep])[order])
    run_start = np.empty(len(begin), dtype=bool)
    run_start[0] = True
    run_start[1:] = begin[1:] > reach[:-1]
    first = np.flatnonzero(run_start)
    flat = np.zeros(height * width + 1, dtype=np.int8)
    flat[begin[first]] = 1
    flat[reach[np.append(first[1:] - 1, len(begin) - 1)]] = -1
    np.cumsum(flat, dtype=np.int8, out=flat)
    return flat[:-1].view(bool).reshape(height, width)


def _as_rect(polygon: Polygon) -> tuple[float, float, float, float] | None:
    """Return ``(x0, y0, x1, y1)`` when the polygon is an axis-aligned rectangle, else ``None``."""
    points = polygon[:-1] if len(polygon) == 5 and polygon[0] == polygon[-1] else polygon
    if len(points) != 4:
        return None
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = points
    vertical_first = ax == bx and by == cy and cx == dx and dy == ay
    horizontal_first = ay == by and bx == cx and cy == dy and dx == ax
    if not (vertical_first or horizontal_first):
        return None
    return min(ax, cx), min(ay, cy), max(ax, cx), max(ay, cy)


def _edge(px: float) -> int:
    """Round half up (consistent for every edge, unlike banker's rounding)."""
    return math.floor(px + 0.5)


def _subpath(polygon: Polygon, *, positive: bool) -> str:
    """``M x y L ... Z`` with positive-area winding (material) or negative-area winding (hole)."""
    points: Sequence[Point] = polygon if (_signed_area(polygon) >= 0) == positive else polygon[::-1]
    coords = [f"{_fmt(x)} {_fmt(y)}" for x, y in points]
    return f"M {coords[0]} L {' L '.join(coords[1:])} Z"


def _signed_area(polygon: Polygon) -> float:
    xs = np.array([p[0] for p in polygon])
    ys = np.array([p[1] for p in polygon])
    return float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2.0


def _fmt(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _fmt_value(value: object) -> str:
    return _fmt(value) if isinstance(value, float) else str(value)


def _satin(mask: np.ndarray) -> Image.Image:
    """Charcoal satin base with glossier material and a gentle top-lit vertical sheen."""
    sheen = np.linspace(1.12, 0.88, mask.shape[0], dtype=np.float32)[:, None, None]
    rgb = np.where(mask[..., None], _SATIN_MATERIAL, _SATIN_BASE) * sheen
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def _scale_bar(
    draw: ImageDraw.ImageDraw,
    detail_xy: tuple[int, int],
    detail_px: int,
    px_per_mm: float,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    pad: int,
) -> None:
    """Draw a labelled 10 mm bar on a white card in the detail view's bottom-right corner."""
    label = f"{_fmt(_SCALE_BAR_MM)} mm"
    bar_w = round(_SCALE_BAR_MM * px_per_mm)
    bar_h = max(3, detail_px // 120)
    _, text_top, text_right, text_bottom = draw.textbbox((0, 0), label, font=font)
    card_w = max(bar_w, text_right) + 2 * pad
    card_h = pad + (text_bottom - text_top) + pad // 2 + bar_h + pad
    right = detail_xy[0] + detail_px - pad
    bottom = detail_xy[1] + detail_px - pad
    left, top = right - card_w, bottom - card_h
    draw.rectangle((left, top, right, bottom), fill=(255, 255, 255), outline=_INK, width=1)
    draw.text((left + (card_w - text_right) // 2, top + pad - text_top), label, font=font, fill=_INK)
    bar_x = left + (card_w - bar_w) // 2
    bar_y = bottom - pad - bar_h
    draw.rectangle((bar_x, bar_y, bar_x + bar_w - 1, bar_y + bar_h - 1), fill=_INK)
