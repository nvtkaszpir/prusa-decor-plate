"""Raster/vector export of a :class:`Pattern`: production PNG and SVG plus a preview image.

Masks are boolean arrays (rows = y, columns = x) with ``True`` = material.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


def rasterize(pattern: Pattern, dpi: float) -> np.ndarray:
    """Rasterize the whole sheet; per-axis scale makes the sheet edges land exactly on pixel edges."""
    width_px = round(pattern.width_mm / MM_PER_INCH * dpi)
    height_px = round(pattern.height_mm / MM_PER_INCH * dpi)
    scale = (width_px / pattern.width_mm, height_px / pattern.height_mm)
    return _raster(pattern, (width_px, height_px), (0.0, 0.0), scale)


def save_png(mask: np.ndarray, path: str | Path, dpi: float, *, invert: bool = False) -> None:
    """Write a 1-bit PNG: material black on white (swapped when ``invert``), with DPI metadata."""
    material = np.asarray(mask, dtype=bool)
    image = Image.fromarray(material if invert else ~material)
    image.save(path, format="PNG", dpi=(dpi, dpi), optimize=True)


def save_svg(pattern: Pattern, path: str | Path, *, invert: bool = False) -> None:
    """Write an SVG 1.1 document in mm units: background rect plus one nonzero path.

    Material polygons share one winding (overlaps stay a union); holes get the opposite winding,
    which cancels the single material polygon under each hole (see :class:`Pattern`).
    """
    material, background = ("#ffffff", "#000000") if invert else ("#000000", "#ffffff")
    w, h = _fmt(pattern.width_mm), _fmt(pattern.height_mm)
    d = " ".join(
        [_subpath(polygon, positive=True) for polygon in pattern.polygons]
        + [_subpath(hole, positive=False) for hole in pattern.holes]
    )
    svg = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
        f'width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">\n'
        f"  <title>{escape(pattern.name)}</title>\n"
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="{background}"/>\n'
        f'  <path fill="{material}" fill-rule="nonzero" d="{d}"/>\n'
        "</svg>\n"
    )
    Path(path).write_text(svg, encoding="utf-8")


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

    canvas.save(path, format="PNG", optimize=True)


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

    canvas = Image.new(
        "RGB", (columns * cell_w + (columns + 1) * margin, rows * cell_h + (rows + 1) * margin), _CANVAS
    )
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

    canvas.save(path, format="PNG", optimize=True)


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

    Axis-aligned rectangles fill ``[round(x0), round(x1)) x [round(y0), round(y1))`` so that
    abutting rectangles share an edge pixel-exactly; other polygons go through Pillow.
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
        image = Image.new("1", size_px, 0)
        draw = ImageDraw.Draw(image)
        for polygon in generic:
            # Pillow puts integer coordinates on pixel centres; mm edges map to px edges.
            draw.polygon([((x - ox) * sx - 0.5, (y - oy) * sy - 0.5) for x, y in polygon], fill=1)
        mask = np.array(image, dtype=bool)
    else:
        mask = np.zeros((size_px[1], size_px[0]), dtype=bool)

    for x0, y0, x1, y1 in rects:
        c0, c1 = _edge((x0 - ox) * sx), _edge((x1 - ox) * sx)
        r0, r1 = _edge((y0 - oy) * sy), _edge((y1 - oy) * sy)
        mask[max(r0, 0) : max(r1, 0), max(c0, 0) : max(c1, 0)] = True
    return mask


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
