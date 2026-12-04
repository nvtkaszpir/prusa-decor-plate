"""Inkblot: symmetric Rorschach-style blobs cut as white holes, repeated over the whole sheet.

Sources: Generative Art Index, "Symmetric blob" (https://generative-art-index.vercel.app/algorithm/symmetric-blob/);
J. F. Blinn, "A Generalization of Algebraic Surface Drawing", ACM TOG 1(3), 1982 (Gaussian "blobby"
metaball fields, https://doi.org/10.1145/357306.357310); wallpaper group pmm, e.g.
https://en.wikipedia.org/wiki/Wallpaper_group#Group_pmm_(2*22).

Every blob is the 0.5 level set of a Gaussian metaball field. The splats follow a few random
walks ("ink runs") from the centre with shrinking radii; some walks drop a satellite droplet past
their tip, and a few negative splats bite notches into the rim. The splat centres are then
replaced by their images under the blob's symmetry group, so the field itself is exactly symmetric:

* ``mirror``: bilateral (D1, vertical axis) blots, wider than tall, with a spine of splats along the
  fold; laid out in brick rows.
* ``quad``: D2 blots (mirrored left-right and top-bottom) on a rectangular grid.
* ``radial6``: D6 blots in the hexagons of a hexagonal lattice.
* ``kaleido8``: D8 kaleidoscope blots in the octagons of the truncated square (4.8.8) tiling, with
  small D4 blots in its diamonds.
* ``tile_mirror``: one asymmetric blot reflected across every cell edge (wallpaper group pmm), so
  four copies gather into folded clusters around every other lattice vertex.

All groups are dihedral (mirrors included), so no chiral pinwheel / hooked-cross shape can arise.

Why the contest rules hold:

* separation: a blob is confined to its tiling cell inset by ``min_feature / 2 + SEPARATION_MM``
  (and to the inner rectangle), so holes from different cells keep ``min_feature`` apart; droplets of
  one blob closer than ``min_feature`` to another piece are dropped (a symmetric rule, so symmetric
  twins go together);
* feature / gap width: the raster mask is alternately closed with a ``min_feature`` disk (removing
  thin black inlets; a closing stays inside the convex cell) and opened with a ``min_gap`` disk
  until both hold; spots that keep flipping between the two are carved to full black width; the
  contours are then opened once more in vector form (``geometry.open_holes``), which splits lobes
  joined by a waist narrower than ``min_gap`` with a ``min_feature`` black bridge;
* connectivity: black islands inside a blob are filled white and contours keep only exteriors, so
  every hole is simply connected; disjoint simply connected holes leave the black as one region
  with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple, get_args

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import RASTER_MM, radius_px, regions
from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    coords,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    open_holes,
    separated,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

Symmetry = Literal["mirror", "quad", "radial6", "kaleido8", "tile_mirror"]

SEPARATION_MM = 0.1
"""Extra inset of every cell domain (covers the half pixel the contour may bulge past the mask)."""

MIRROR_ASPECT = 0.8
"""Height of a ``mirror`` brick cell relative to its width (inkblots are wider than tall)."""

LEVEL = 0.5
"""Iso level of the metaball field; a lone splat of radius ``r`` gives a disk of ``r * sqrt(ln 2)``."""

DISK_RATIO = math.sqrt(math.log(2))

DIAMOND = 1 - 1 / math.sqrt(2)
"""Half diagonal of a 4.8.8 diamond relative to the square cell side."""

MIN_BLOB_PITCHES = 10.0
"""Smallest ``blob_mm`` in units of ``max(min_feature, min_gap)``."""

DROPLET_AREA = 4.0
"""Smallest droplet area in units of ``min_gap ** 2``."""

CLOSING_MARGIN_MM = 0.1
"""Extra radius of the closing that cuts away a material peninsula (see ``_absorb_peninsulas``)."""

CLEAN_PASSES = 4
SLIVER_PX = 1.5
"""Most closing / opening rounds of the raster mask before it settles."""


@dataclass(frozen=True)
class InkblotParams:
    symmetry: Symmetry = "mirror"  # bilateral / D2 / D6 hexagons / D8 octagons / pmm wallpaper of one blot
    blob_mm: float = 36.0  # repeat pitch of the blots (cell width; the pmm cluster of four)
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


class _Cell(NamedTuple):
    """One blob site: centre, domain shape (``rect`` / ``hex`` / ``octagon`` / ``diamond``) and its size."""

    cx: float
    cy: float
    shape: str
    hx: float  # rect half width, hex/octagon/diamond apothem (all before the inset)
    hy: float  # rect half height (equal to hx otherwise)
    folds: int  # dihedral order of the blob (0 = no symmetry)
    flip_x: bool = False
    flip_y: bool = False


def _dihedral(n: int) -> np.ndarray:
    """The ``2n`` matrices of the dihedral group D_n with a mirror along the y axis (x -> -x)."""
    mirror = np.diag([-1.0, 1.0])
    mats = []
    for k in range(n):
        a = 2 * math.pi * k / n
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        mats.extend([rot, rot @ mirror])
    return np.array(mats)


def _reach(cell: _Cell, inset: float) -> tuple[float, float]:
    """Semi-axes of the ellipse inscribed in the inset domain, where splat centres may wander."""
    if cell.shape == "rect":
        return cell.hx - inset, cell.hy - inset
    return cell.hx - inset, cell.hx - inset


class _Style(NamedTuple):
    """Random walk recipe of one symmetry (radii relative to the domain's inscribed half size)."""

    core: tuple[float, float]  # radius of the first splat
    arms: tuple[int, int]  # walks (high end exclusive)
    steps: tuple[int, int]  # splats per walk (high end exclusive)
    arm: tuple[float, float]  # first radius of a walk
    stride: tuple[float, float]  # walk step relative to the current splat radius
    outward: float  # pull of a walk's heading towards pointing away from the centre
    horizontal: float  # pull of a walk's heading towards the x axis
    rim: tuple[int, int]  # small bumps and bites around the rim (high end exclusive)


STYLES = {
    1: _Style((0.2, 0.28), (5, 9), (5, 12), (0.12, 0.22), (0.9, 1.4), 0.15, 0.3, (6, 14)),
    2: _Style((0.2, 0.28), (3, 7), (5, 11), (0.12, 0.22), (0.9, 1.4), 0.2, 0.0, (5, 12)),
    4: _Style((0.15, 0.22), (1, 3), (3, 8), (0.12, 0.2), (0.9, 1.3), 0.4, 0.0, (1, 4)),
    6: _Style((0.12, 0.2), (1, 4), (4, 10), (0.09, 0.16), (1.0, 1.5), 0.4, 0.0, (1, 4)),
    8: _Style((0.12, 0.2), (1, 4), (4, 10), (0.08, 0.14), (1.0, 1.5), 0.4, 0.0, (1, 4)),
    0: _Style((0.25, 0.35), (4, 8), (5, 11), (0.14, 0.26), (0.9, 1.4), 0.0, 0.0, (4, 10)),
}


def _turn(heading: float, target: float, pull: float) -> float:
    """``heading`` turned by ``pull`` of its signed angle to ``target``."""
    return heading + pull * math.remainder(target - heading, 2 * math.pi)


def _splats(cell: _Cell, inset: float, floor: float, rng: np.random.Generator) -> np.ndarray:
    """Rows ``(x, y, radius, weight)`` of the blob's metaball splats before the symmetry images."""
    ax, ay = _reach(cell, inset)
    size = min(ax, ay)
    pmm = cell.folds == 0
    style = STYLES[cell.folds]

    def radius(rel: float) -> float:
        return max(rel * size, floor)

    def clamp(x: float, y: float, r: float) -> tuple[float, float]:
        if pmm:
            return float(np.clip(x, -ax + r, ax - r)), float(np.clip(y, -ay + r, ay - r))
        sx, sy = max(ax - r, 1e-3), max(ay - r, 1e-3)
        scale = math.hypot(x / sx, y / sy)
        return (x / scale, y / scale) if scale > 1 else (x, y)

    start = (ax * rng.uniform(0.2, 0.5), ay * rng.uniform(0.2, 0.5)) if pmm else (0.0, 0.0)
    splats = [(*start, radius(rng.uniform(*style.core)), 1.0)]
    if cell.folds == 1:  # spine along the fold
        y = 0.0
        for _ in range(rng.integers(2, 5)):
            y += rng.choice((-1, 1)) * size * rng.uniform(0.2, 0.35)
            r = radius(rng.uniform(0.15, 0.25))
            splats.append((0.0, clamp(0.0, y, r)[1], r, 1.0))
    body = list(splats)
    for _ in range(rng.integers(*style.arms)):
        x, y, _r, _w = body[rng.integers(len(body))]
        heading = rng.uniform(0, 2 * math.pi)
        r = radius(rng.uniform(*style.arm))
        for _ in range(rng.integers(*style.steps)):
            heading += rng.normal(0.0, 0.6)
            if math.hypot(x, y) > 1e-6:
                heading = _turn(heading, math.atan2(y, x), style.outward)
            heading = _turn(heading, 0.0 if math.cos(heading) >= 0 else math.pi, style.horizontal)
            step = r * rng.uniform(*style.stride)
            x, y = clamp(x + step * math.cos(heading), y + step * math.sin(heading), r)
            splats.append((x, y, r, 1.0))
            r = max(r * rng.uniform(0.8, 0.95), floor)
        if rng.random() < 0.6:  # a droplet flung past the tip
            reach = r * rng.uniform(2.2, 3.2)
            dr = max(r * rng.uniform(0.6, 0.9), floor)
            splats.append((*clamp(x + reach * math.cos(heading), y + reach * math.sin(heading), dr), dr, 1.0))
    positive = list(splats)
    for _ in range(rng.integers(*style.rim)):  # bumps on and bites into the rim
        x, y, r, _w = positive[rng.integers(1, len(positive))]
        a = rng.uniform(0, 2 * math.pi)
        if rng.random() < 0.5:
            d = r * rng.uniform(0.9, 1.2)
            splats.append((x + d * math.cos(a), y + d * math.sin(a), max(r * rng.uniform(0.3, 0.5), floor), 0.8))
        elif pmm or math.hypot(x, y) >= 0.45 * size:
            d = r * rng.uniform(0.8, 1.1)
            splats.append((x + d * math.cos(a), y + d * math.sin(a), r * rng.uniform(0.4, 0.7), -0.9))
    return np.array(splats)


def _domain(cell: _Cell, inset: float, x: np.ndarray, y: np.ndarray, inner: tuple[float, ...]) -> np.ndarray:
    """Mask of the cell's inset domain (clipped to the inner rectangle) on the local grid ``x``, ``y``."""
    X, Y = np.abs(x)[None, :], np.abs(y)[:, None]
    if cell.shape == "rect":
        mask = (X <= cell.hx - inset) & (Y <= cell.hy - inset)
    elif cell.shape == "hex":  # pointy top: flat sides left and right
        a = cell.hx - inset
        mask = (X <= a) & (X / 2 + Y * math.sqrt(3) / 2 <= a)
    elif cell.shape == "octagon":
        a = cell.hx - inset
        mask = (X <= a) & (Y <= a) & (X + Y <= math.sqrt(2) * a)
    else:  # diamond
        mask = X + Y <= math.sqrt(2) * (cell.hx - inset)
    x0, y0, x1, y1 = (v + s * SEPARATION_MM for v, s in zip(inner, (1, 1, -1, -1), strict=True))
    gx, gy = x[None, :] + cell.cx, y[:, None] + cell.cy
    return mask & (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)


def _blob(cell: _Cell, p: InkblotParams, inner: tuple[float, ...], rng: np.random.Generator) -> list[ShapelyPolygon]:
    """Holes of one blob in cell-local millimetres (centre at the origin)."""
    inset = p.min_feature_mm / 2 + SEPARATION_MM
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.min_feature_mm)
    floor = (p.min_gap_mm / 2 + 3 * SEPARATION_MM) / DISK_RATIO
    splats = _splats(cell, inset, floor, rng)
    if cell.folds:
        group = _dihedral(cell.folds)
        centres = np.einsum("gij,sj->gsi", group, splats[:, :2]).reshape(-1, 2)
        radii, weights = np.tile(splats[:, 2], len(group)), np.tile(splats[:, 3], len(group))
    else:
        centres, radii, weights = splats[:, :2], splats[:, 2], splats[:, 3]

    pad = (max(gap_px, feature_px) + 4) * RASTER_MM
    match cell.shape:
        case "rect":
            half_x, half_y = cell.hx, cell.hy
        case "hex":
            half_x, half_y = cell.hx, cell.hx * 2 / math.sqrt(3)
        case "octagon":
            half_x = half_y = cell.hx
        case _:
            half_x = half_y = cell.hx * math.sqrt(2)
    nx, ny = math.ceil((half_x + pad) / RASTER_MM), math.ceil((half_y + pad) / RASTER_MM)
    x, y = np.arange(-nx, nx + 1) * RASTER_MM, np.arange(-ny, ny + 1) * RASTER_MM
    gx = np.exp(-(((x[None, :] - centres[:, :1]) / radii[:, None]) ** 2))
    gy = np.exp(-(((y[None, :] - centres[:, 1:]) / radii[:, None]) ** 2))
    field = (gy.T * weights) @ gx
    white = (field > LEVEL) & _domain(cell, inset, x, y, inner)
    rows, cols = np.flatnonzero(white.any(axis=1)), np.flatnonzero(white.any(axis=0))
    if rows.size == 0:
        return []
    # Crop to the ink plus a margin wide enough for the morphology and the contour smoothing.
    margin = math.ceil(max(gap_px, feature_px)) + 4
    r0, c0 = max(rows[0] - margin, 0), max(cols[0] - margin, 0)
    r1, c1 = min(rows[-1] + margin + 1, white.shape[0]), min(cols[-1] + margin + 1, white.shape[1])
    white, x, y = white[r0:r1, c0:c1], x[c0:c1], y[r0:r1]
    white = _clean(white, feature_px, gap_px)
    if not white.any():
        return []
    white = _pieces(white, (ny - r0, nx - c0), cell.folds > 0, p)
    # The contours are smoothed rasters: open them once more in vector form, so no white waist
    # narrower than ``min_gap`` survives and pinched lobes are split by a ``min_feature`` bridge.
    opened = open_holes(
        regions(white, x, y),
        inset_mm=0.0,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
        min_gap_mm=p.min_gap_mm,
    )
    holes = [h for o in opened for h in _absorb_peninsulas(ShapelyPolygon(o), p)]
    # An absorbed peninsula grows its hole towards the convex hull: drop droplets it came too close to.
    return [holes[i] for i in separated(holes, p.min_feature_mm)]


def _absorb_peninsulas(hole: ShapelyPolygon, p: InkblotParams) -> list[ShapelyPolygon]:
    """``hole`` with every material peninsula hanging on a neck < ``min_feature`` cut away.

    Lobes wrapping around a material knob can pinch its neck below the minimum: dilating the hole by
    half the minimum (plus a margin) then encloses the knob. Such a hole is replaced by its closing
    with those enclosures filled, i.e. the knob and its neck become white, and re-opened. The closing
    radius has ``CLOSING_MARGIN_MM`` more, so the material tip left where the neck was is no thinner
    than the minimum either. The closing stays inside the hole's convex hull, hence inside its domain.
    """
    reach = p.min_feature_mm / 2
    dilated = hole.buffer(reach + FILLET_MARGIN_MM, quad_segs=16)
    if not dilated.interiors:
        return [hole]
    closing = reach + CLOSING_MARGIN_MM
    closed = ShapelyPolygon(hole.buffer(closing, quad_segs=16).exterior).buffer(-closing, quad_segs=16)
    opened = open_holes(
        [closed],
        inset_mm=0.0,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
        min_gap_mm=p.min_gap_mm,
    )
    return [h for o in opened for h in _absorb_peninsulas(ShapelyPolygon(o), p)]


def _close(white: np.ndarray, radius: float) -> np.ndarray:
    """Fill black thinner than ``2 * radius`` and every black island (``white`` must hold a True pixel)."""
    return ndimage.binary_fill_holes(~_opening(~white, radius))


def _clean(white: np.ndarray, feature_px: float, gap_px: float) -> np.ndarray:
    """Alternate closings (black >= min feature) and openings (white >= min gap) until both hold.

    Raster rounding keeps the two from settling exactly, so a closing that only flips slivers at most
    ``SLIVER_PX`` deep (far inside the validator's residue tolerance) counts as settled. A black gap
    too thin for the closing to keep but bridged by white too thin for the opening to keep would
    flip forever; such spots are carved out to a full ``min_feature`` of black instead.
    """
    if not white.any():
        return white
    white = _close(white, feature_px)
    for _ in range(CLEAN_PASSES):
        opened = _opening(white, gap_px)
        if not opened.any():
            return opened
        white = _close(opened, feature_px)
        flipped = white & ~opened
        if not flipped.any() or ndimage.distance_transform_edt(flipped).max() <= SLIVER_PX:
            return opened
        white = opened & (ndimage.distance_transform_edt(~flipped) > feature_px)
        if not white.any():
            return white
        white = _close(white, feature_px)
    return np.zeros_like(white)  # never seen: drop the blob rather than risk a thin part


def _opening(mask: np.ndarray, radius: float) -> np.ndarray:
    """``fieldholes.opening`` that also handles a mask eroding to nothing (``mask`` must hold a False pixel)."""
    eroded = ndimage.distance_transform_edt(mask) > radius
    if not eroded.any():
        return eroded
    return ndimage.distance_transform_edt(~eroded) <= radius


def _pieces(white: np.ndarray, centre: tuple[int, int], symmetric: bool, p: InkblotParams) -> np.ndarray:
    """The blob's main component plus the droplets keeping ``min_feature`` to every other component.

    The main component holds the centre pixel (symmetric blobs) or is the largest one. A droplet is
    dropped when it is small or near any other component; the rule is symmetric, so symmetric twins
    share their fate.
    """
    labels, count = ndimage.label(white)
    if count == 0:
        return white
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    cy, cx = centre
    inside = 0 <= cy < labels.shape[0] and 0 <= cx < labels.shape[1]
    main = labels[centre] if symmetric and inside and labels[centre] else int(sizes.argmax())
    # Grow every component by half the separation; components meeting there are too close.
    distance, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    reach = (p.min_feature_mm / 2 + SEPARATION_MM) / RASTER_MM
    grown = np.where(distance <= reach, labels[iy, ix], 0)
    near: set[int] = set()
    for a, b in ((grown[:, :-1], grown[:, 1:]), (grown[:-1, :], grown[1:, :])):
        touch = (a != b) & (a > 0) & (b > 0)
        near.update(a[touch].tolist(), b[touch].tolist())
    droplet = DROPLET_AREA * p.min_gap_mm**2 / RASTER_MM**2
    keep = [main] + [k for k in range(1, count + 1) if k != main and sizes[k] >= droplet and k not in near]
    return np.isin(labels, keep)


def _rows(start: float, stop: float, pitch: float) -> np.ndarray:
    """Positions of ``ceil`` many rows of ``pitch`` centred on ``[start, stop]``."""
    count = math.ceil((stop - start) / pitch - 1e-9)
    return (start + stop) / 2 + (np.arange(count) - (count - 1) / 2) * pitch


def _cells(p: InkblotParams, inner: tuple[float, float, float, float]) -> tuple[list[_Cell], float, float]:
    """Blob sites of ``p.symmetry`` covering the inner rectangle, and the cell pitches."""
    x0, y0, x1, y1 = inner
    w, h = x1 - x0, y1 - y0
    pitch = p.blob_mm / 2 if p.symmetry == "tile_mirror" else p.blob_mm
    nx = max(1, round(w / pitch))
    cw = w / nx
    cells: list[_Cell] = []
    match p.symmetry:
        case "mirror":
            ny = max(1, round(h / (MIRROR_ASPECT * cw)))
            ch = h / ny
            for j in range(ny):
                shift = (j % 2) * cw / 2
                for i in range(nx + j % 2):
                    cells.append(_Cell(x0 + (i + 0.5) * cw - shift, y0 + (j + 0.5) * ch, "rect", cw / 2, ch / 2, 1))
        case "quad" | "tile_mirror":
            ny = max(1, round(h / pitch))
            ch = h / ny
            folds = 2 if p.symmetry == "quad" else 0
            for j in range(ny):
                for i in range(nx):
                    cx, cy = x0 + (i + 0.5) * cw, y0 + (j + 0.5) * ch
                    cells.append(_Cell(cx, cy, "rect", cw / 2, ch / 2, folds, i % 2 == 1, j % 2 == 1))
        case "radial6":
            ch = cw * math.sqrt(3) / 2
            ys = _rows(y0 - cw / math.sqrt(3), y1 + cw / math.sqrt(3), ch)
            for j, cy in enumerate(ys):
                shift = (j % 2) * cw / 2
                for i in range(nx + j % 2):
                    cells.append(_Cell(x0 + (i + 0.5) * cw - shift, float(cy), "hex", cw / 2, cw / 2, 6))
        case "kaleido8":
            ch = cw
            ys = _rows(y0, y1, cw)
            for cy in ys:
                for i in range(nx):
                    cells.append(_Cell(x0 + (i + 0.5) * cw, float(cy), "octagon", cw / 2, cw / 2, 8))
            corner = DIAMOND * cw / math.sqrt(2)
            for vy in np.concatenate([ys - cw / 2, ys[-1:] + cw / 2]):
                for i in range(nx + 1):
                    cells.append(_Cell(x0 + i * cw, float(vy), "diamond", corner, corner, 4))
    return cells, cw, ch


def _place(poly: ShapelyPolygon, cell: _Cell) -> ShapelyPolygon:
    sx, sy = (-1.0 if cell.flip_x else 1.0), (-1.0 if cell.flip_y else 1.0)
    return shapely.transform(poly, lambda xy: xy * (sx, sy) + (cell.cx, cell.cy))


def _check(p: InkblotParams, inner_w: float, inner_h: float) -> None:
    if p.symmetry not in get_args(Symmetry):
        raise ValueError(f"unknown symmetry {p.symmetry!r}; use {', '.join(get_args(Symmetry))}")
    smallest = MIN_BLOB_PITCHES * max(p.min_feature_mm, p.min_gap_mm)
    if p.blob_mm < smallest:
        raise ValueError(f"blob_mm {p.blob_mm:g} is too small for the minimum widths; use blob_mm >= {smallest:g}")
    largest = math.floor(min(inner_w, inner_h) * 100) / 100
    if p.blob_mm > largest:
        raise ValueError(f"blob_mm {p.blob_mm:g} does not fit the inner area; use blob_mm <= {largest:g}")


def generate(params: InkblotParams) -> Pattern:
    """Build the inkblot pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    inner = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    inner_w, inner_h = inner[2] - inner[0], inner[3] - inner[1]
    _check(p, inner_w, inner_h)
    rng = np.random.default_rng(p.seed)
    cells, cw, ch = _cells(p, inner)
    holes: list[ShapelyPolygon] = []
    if p.symmetry == "tile_mirror":
        motif = _blob(cells[0]._replace(cx=0.0, cy=0.0), p, (-math.inf, -math.inf, math.inf, math.inf), rng)
        holes = [_place(m, cell) for cell in cells for m in motif]
    else:
        for cell in cells:
            holes.extend(_place(b, cell) for b in _blob(cell, p, inner, rng))
    white = sum(h.area for h in holes) / (inner_w * inner_h)
    low, high = COVERAGE_RANGE
    if not holes or not low <= 1 - white <= high:
        raise ValueError(
            f"{p.symmetry} blots leave {1 - white:.0%} material, outside {COVERAGE_RANGE}; use a larger blob_mm"
        )
    meta: dict[str, object] = {
        "symmetry": p.symmetry,
        "blob_mm": round(p.blob_mm, 4),
        "seed": p.seed,
        "cell_w_mm": round(cw, 4),
        "cell_h_mm": round(ch, 4),
        "blots": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, [coords(h) for h in holes], "inkblot", meta)
