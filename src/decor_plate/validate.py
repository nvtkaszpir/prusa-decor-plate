"""Validation of a pattern against the contest rules (rule 4.4), on the vector and on a raster.

Two independent validators return the same :class:`Report`:

``validate_vector(pattern)`` — exact geometry (shapely) on the :class:`Pattern`. Its cut regions are
the parts of ``union(holes) + (sheet - union(polygons))``. A PASS certifies, up to ``VECTOR_TOLERANCE_MM``
(coordinates are rounded to 0.1 µm):

* ``vector_frame``: no cut region enters the ``frame_mm`` border band.
* ``vector_connectivity``: no cut region encloses material, so the material is one region tied to
  the frame (cut regions are disjoint, see ``vector_min_feature``).
* ``vector_min_feature``: every material web between two cut regions is >= ``min_feature_mm``; no
  material peninsula inside a cut region hangs on a neck < ``min_feature_mm`` (dilating the region by
  ``min_feature / 2`` encloses nothing); no material tongue inside a cut region is thinner than the
  minimum, i.e. the closing of the region by ``min_feature / 2`` adds nothing thicker than
  ``NOTCH_RADIUS_FRACTION * r`` and nothing farther than ``REACH_FRACTION * r`` from the remaining
  material (``r = min / 2``; this tolerates convex material corners of >= ~63°, not sharper ones).
* ``vector_min_gap``: every cut region erodes by ``min_gap / 2`` to exactly one piece, i.e. it is
  wide enough somewhere and has no white neck < ``min_gap_mm``.

``validate(mask, dpi)`` — raster checks on a boolean mask (True = material). A PASS certifies:

* ``dimensions``: the mask has ``round(size * dpi / 25.4)`` px per axis (the renderer's rounding).
* ``frame``: every pixel whose centre lies within ``frame_mm`` of the sheet edge is material (pixel
  size per axis = sheet size / mask size, as the renderer scales), i.e. the frame is at least
  ``frame_mm`` minus half a pixel wide.
* ``connectivity``: material is one 4-connected component touching the sheet edge (diagonal
  pixel contact is not a bridge).
* ``coverage``: the material fraction inside the frame is within ``COVERAGE_RANGE``.
* ``min_feature`` / ``min_gap``: a morphological opening with a disk of radius
  ``r = min / 2 * px_per_mm - 0.5 px`` (Euclidean distance transforms) is judged by four criteria:
  *thick* — residue (pixels the opening removes) with an inscribed radius above
  ``max(0.3 r, 1 px)``; a 90° corner wedge reaches only ~0.17 r, a too-thin feature ~r;
  *reach* — residue more than ``0.9 r + 1 px`` away from what the opening keeps (hairlines, slits,
  tethers, pinholes); *topo* — a residue piece joins two regions of the opposite colour (thin walls
  and slits); *neck* — a component (material 4-connected, cut 8-connected) does not erode to
  exactly one core at ``r - 1 px`` (necks between wide parts, regions too small everywhere).

Raster limits: half a pixel of tolerance plus rasterization rounding mean straight features are
only reliably flagged ~1-2 px below the minimum (a 1.45 mm bar can pass even at 600 dpi) and necks
from ~2-3 px below it; the vector check is the exact one. Convex corners of >= ~70° are tolerated
by both.

``validate`` additionally emits a ``uniformity`` *warning* (never a failure) when one of the 4 x 4
tiles of the inner area has a material fraction outside ``UNIFORMITY_RANGE`` — a hint that the
pattern may not cover the whole printable area.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from scipy import ndimage

from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

MM_PER_INCH = 25.4
# Radius tolerance absorbing rasterization rounding of exactly-minimum features.
RADIUS_TOLERANCE_PX = 0.5
# Residue thicker than this fraction of r is a real violation (corner wedges reach ~0.17 r).
RESIDUE_RADIUS_FRACTION = 0.3
# Residue farther than this fraction of r (+1 px) from the opened shape is a hairline, not a corner.
REACH_FRACTION = 0.9
COVERAGE_RANGE = (0.05, 0.95)
UNIFORMITY_RANGE = (0.03, 0.97)
UNIFORMITY_TILES = 4
MAX_LISTED_ISLANDS = 3
# Vector checks: tolerance for coordinates rounded to 4 decimals, arc approximation, notch threshold.
VECTOR_TOLERANCE_MM = 1e-3
PENINSULA_AREA_FLOOR_MM2 = 1e-4
"""Material trapped behind a sub-minimum neck is reported only above this area: smaller rings are numerical
specks (sub-micron dents where buffered arcs meet), far below any physical peninsula (~0.008 mm2 for a
1.6 mm knob on a 1.4 mm neck)."""
QUAD_SEGS = 16
NOTCH_RADIUS_FRACTION = 0.2
_NECK_BISECTIONS = 14
_MAX_MEASURED = 20

_EIGHT = np.ones((3, 3), dtype=bool)
_FOUR = ndimage.generate_binary_structure(2, 1)


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class Report:
    checks: tuple[Check, ...]
    warnings: tuple[Check, ...] = ()

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def __str__(self) -> str:
        lines = [f"[{'PASS' if c.ok else 'FAIL'}] {c.name}: {c.detail}" for c in self.checks]
        lines.extend(f"[WARN] {w.name}: {w.detail}" for w in self.warnings)
        lines.append(f"RESULT: {'PASS' if self.ok else 'FAIL'}")
        return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Raster validation


def validate(
    mask: np.ndarray,
    dpi: float,
    *,
    width_mm: float = SHEET_WIDTH_MM,
    height_mm: float = SHEET_HEIGHT_MM,
    frame_mm: float = FRAME_MM,
    min_feature_mm: float = MIN_FEATURE_MM,
    min_gap_mm: float = MIN_GAP_MM,
) -> Report:
    """Run every raster contest check on ``mask`` (True = material) rendered at ``dpi``."""
    mask = np.asarray(mask, dtype=bool)
    px_per_mm = dpi / MM_PER_INCH
    h, w = mask.shape
    # The renderer scales each axis so the sheet edges land on pixel edges and fills a pixel when its
    # centre lies inside a shape: an exact frame covers the pixels with centre < frame_mm (a centre
    # exactly on the frame edge is ambiguous and not required).
    frame_px = (
        max(math.ceil(frame_mm * h / height_mm - 0.5 - 1e-9), 0),
        max(math.ceil(frame_mm * w / width_mm - 0.5 - 1e-9), 0),
    )
    return Report(
        (
            _check_dimensions(mask, px_per_mm, width_mm, height_mm),
            _check_frame(mask, frame_px),
            _check_connectivity(mask, px_per_mm),
            _check_coverage(mask, frame_px),
            _check_min_width("min_feature", mask, px_per_mm, min_feature_mm, material=True),
            _check_min_width("min_gap", mask, px_per_mm, min_gap_mm, material=False),
        ),
        _uniformity_warnings(mask, frame_px, px_per_mm),
    )


def _bbox_mm(rows: slice, cols: slice, px_per_mm: float) -> str:
    return (
        f"x {cols.start / px_per_mm:.1f}-{cols.stop / px_per_mm:.1f} mm, "
        f"y {rows.start / px_per_mm:.1f}-{rows.stop / px_per_mm:.1f} mm"
    )


def _check_dimensions(mask: np.ndarray, px_per_mm: float, width_mm: float, height_mm: float) -> Check:
    expected = (round(height_mm * px_per_mm), round(width_mm * px_per_mm))
    h, w = mask.shape
    detail = (
        f"{w}x{h} px = {w / px_per_mm:.2f}x{h / px_per_mm:.2f} mm "
        f"(expected {expected[1]}x{expected[0]} px = {width_mm:g}x{height_mm:g} mm)"
    )
    return Check("dimensions", mask.shape == expected, detail)


def _inner(mask: np.ndarray, frame_px: tuple[int, int]) -> np.ndarray:
    h, w = mask.shape
    fy, fx = frame_px
    return mask[fy : h - fy, fx : w - fx]


def _check_frame(mask: np.ndarray, frame_px: tuple[int, int]) -> Check:
    inner = _inner(mask, frame_px)
    band_px = mask.size - inner.size
    missing = band_px - (np.count_nonzero(mask) - np.count_nonzero(inner))
    fy, fx = frame_px
    band = f"{fx} px (x) / {fy} px (y) border band"
    if missing:
        return Check("frame", False, f"{missing} of {band_px} px in the {band} are not material")
    return Check("frame", True, f"{band} is solid material")


def _check_connectivity(mask: np.ndarray, px_per_mm: float) -> Check:
    # Default 2-D structure is 4-connectivity: diagonal pixel contact is not a physical bridge.
    labels, count = ndimage.label(mask)
    if count == 0:
        return Check("connectivity", False, "no material at all")
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    h, w = mask.shape
    border = np.concatenate((labels[0], labels[h - 1], labels[:, 0], labels[:, w - 1]))
    on_border = np.unique(border[border > 0])
    if on_border.size == 0:
        return Check("connectivity", False, f"{count} material components, none touches the sheet edge/frame")
    main = on_border[np.argmax(sizes[on_border])]
    sizes[main] = 0
    islands = np.flatnonzero(sizes)
    if islands.size == 0:
        return Check("connectivity", True, "material is one connected region including the frame")
    largest = islands[np.argsort(sizes[islands])[::-1][:MAX_LISTED_ISLANDS]]
    objects = ndimage.find_objects(labels, max_label=int(largest.max()))
    boxes = "; ".join(
        f"{sizes[i]} px at {_bbox_mm(*objects[i - 1], px_per_mm)}" for i in largest
    )
    return Check("connectivity", False, f"{islands.size} floating island(s), largest: {boxes}")


def _check_coverage(mask: np.ndarray, frame_px: tuple[int, int]) -> Check:
    inner = _inner(mask, frame_px)
    if inner.size == 0:
        return Check("coverage", False, "no area inside the frame")
    fraction = np.count_nonzero(inner) / inner.size
    low, high = COVERAGE_RANGE
    ok = low <= fraction <= high
    return Check("coverage", ok, f"inner material fraction {fraction:.1%} (allowed {low:.0%}-{high:.0%})")


def _uniformity_warnings(mask: np.ndarray, frame_px: tuple[int, int], px_per_mm: float) -> tuple[Check, ...]:
    inner = _inner(mask, frame_px)
    h, w = inner.shape
    n = UNIFORMITY_TILES
    if h < n or w < n:
        return ()
    rows = np.linspace(0, h, n + 1).round().astype(int)
    cols = np.linspace(0, w, n + 1).round().astype(int)
    row_sums = np.add.reduceat(inner, rows[:-1], axis=0, dtype=np.int64)
    sums = np.add.reduceat(row_sums, cols[:-1], axis=1)
    fractions = sums / np.outer(np.diff(rows), np.diff(cols))
    low, high = UNIFORMITY_RANGE
    excess = np.maximum(low - fractions, fractions - high)
    bad = int(np.count_nonzero(excess > 0))
    if not bad:
        return ()
    r, c = np.unravel_index(int(np.argmax(excess)), excess.shape)
    fy, fx = frame_px
    box = _bbox_mm(
        slice(fy + rows[r], fy + rows[r + 1]), slice(fx + cols[c], fx + cols[c + 1]), px_per_mm
    )
    detail = (
        f"{bad} of {n * n} tiles outside {low:.0%}-{high:.0%} material; worst: tile row {r + 1}, "
        f"column {c + 1} ({box}) is {fractions[r, c]:.1%} material — the pattern may not cover "
        "the whole printable area"
    )
    return (Check("uniformity", False, detail),)


def _check_min_width(
    name: str, mask: np.ndarray, px_per_mm: float, min_mm: float, *, material: bool
) -> Check:
    radius_px = min_mm / 2 * px_per_mm - RADIUS_TOLERANCE_PX
    pad = math.ceil(radius_px) + 2
    # Outside the sheet counts as material, so the image border never creates thin features or gaps.
    padded = np.pad(mask, pad, constant_values=True)
    shape = padded if material else ~padded
    del padded
    # Material is 4-connected, cut regions 8-connected (the dual connectivity).
    own, other = (_FOUR, _EIGHT) if material else (_EIGHT, _FOUR)
    kind = "material" if material else "gap"

    def where(rows: slice, cols: slice) -> str:
        return _bbox_mm(slice(rows.start - pad, rows.stop - pad), slice(cols.start - pad, cols.stop - pad), px_per_mm)

    depth = ndimage.distance_transform_edt(shape)
    eroded = depth > radius_px
    neck = _neck_violation(shape, depth, radius_px, own)
    del depth
    far = ndimage.distance_transform_edt(~eroded)
    del eroded
    residue = shape & (far > radius_px)
    problems: list[str] = []
    if residue.any():
        thick = _thick_residue(residue, radius_px)
        if thick is not None:
            px, box = thick
            problems.append(f"{px} px of {kind} narrower than {min_mm:g} mm at {where(*box)}")
        reach = residue & (far > (1 + REACH_FRACTION) * radius_px + 1.0)
        if reach.any():
            rows, cols = np.nonzero(reach)
            box = (slice(int(rows.min()), int(rows.max()) + 1), slice(int(cols.min()), int(cols.max()) + 1))
            problems.append(f"hairline {kind} thinner than {min_mm:g} mm at {where(*box)}")
        del reach, far
        wall = _topology_violation(shape, residue, other)
        if wall is not None:
            opposite = "gaps" if material else "material regions"
            problems.append(f"thin {kind} separating two {opposite} at {where(*wall)}")
    if neck is not None:
        count, total, box, cores = neck
        what = "is narrower than the minimum everywhere" if cores == 0 else f"has a neck ({cores} cores)"
        problems.append(f"{count} of {total} {kind} region(s) with a part < {min_mm:g} mm, e.g. at {where(*box)} {what}")
    if problems:
        return Check(name, False, "; ".join(problems))
    return Check(name, True, f"ok (all >= {min_mm:g} mm)")


def _thick_residue(residue: np.ndarray, radius_px: float) -> tuple[int, tuple[slice, slice]] | None:
    """Residue pieces containing a core thicker than ``max(0.3 r, 1 px)``: pixel count and bbox."""
    threshold_px = max(RESIDUE_RADIUS_FRACTION * radius_px, 1.0)
    rows, cols = np.nonzero(residue.any(axis=1))[0], np.nonzero(residue.any(axis=0))[0]
    # Measure residue thickness only on its bounding box (residue is usually sparse).
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = residue[r0:r1, c0:c1]
    cores = ndimage.distance_transform_edt(np.pad(crop, 1, constant_values=False))[1:-1, 1:-1] > threshold_px
    if not cores.any():
        return None
    # Report the whole residue pieces that contain a too-thick core, i.e. the entire thin feature.
    labels, _ = ndimage.label(crop)
    vr, vc = np.nonzero(np.isin(labels, np.unique(labels[cores])))
    box = (slice(r0 + vr.min(), r0 + vr.max() + 1), slice(c0 + vc.min(), c0 + vc.max() + 1))
    return int(vr.size), box


def _neck_violation(
    shape: np.ndarray, depth: np.ndarray, radius_px: float, structure: np.ndarray
) -> tuple[int, int, tuple[slice, slice], int] | None:
    """Components that do not erode (radius ``r - 1 px``) to exactly one core.

    Returns (bad count, component count, bbox of the first bad one, its core count).
    """
    labels, count = ndimage.label(shape, structure)
    cores, n_cores = ndimage.label(depth > radius_px - 1.0, _EIGHT)
    if n_cores:
        parents = np.asarray(ndimage.maximum(labels, cores, index=np.arange(1, n_cores + 1)), dtype=np.intp)
    else:
        parents = np.zeros(0, dtype=np.intp)
    per_component = np.bincount(parents, minlength=count + 1)[1:]
    bad = np.flatnonzero(per_component != 1) + 1
    if bad.size == 0:
        return None
    first = int(bad[0])
    box = ndimage.find_objects(labels, max_label=first)[first - 1]
    return int(bad.size), count, box, int(per_component[first - 1])


def _topology_violation(
    shape: np.ndarray, residue: np.ndarray, other: np.ndarray
) -> tuple[slice, slice] | None:
    """Bbox of a residue piece that touches two components of the complement (a vanished wall/slit)."""
    complement, _ = ndimage.label(~shape, other)
    pieces, n_pieces = ndimage.label(residue, other)
    grown = ndimage.grey_dilation(pieces, footprint=other)
    touching = (grown > 0) & (complement > 0)
    pairs = np.unique(np.stack((grown[touching], complement[touching])), axis=1)
    piece_ids, neighbours = np.unique(pairs[0], return_counts=True)
    walls = piece_ids[neighbours > 1]
    if walls.size == 0:
        return None
    first = int(walls[0])
    return ndimage.find_objects(pieces, max_label=first)[first - 1]


# --------------------------------------------------------------------------------------------
# Vector validation


def validate_vector(
    pattern: Pattern,
    *,
    frame_mm: float = FRAME_MM,
    min_feature_mm: float = MIN_FEATURE_MM,
    min_gap_mm: float = MIN_GAP_MM,
) -> Report:
    """Exact geometric contest checks on ``pattern`` (see the module docstring)."""
    eps = VECTOR_TOLERANCE_MM
    cut = _cut_regions(pattern)
    if cut.size == 0:
        none = "no cut regions"
        return Report(
            (
                Check("vector_frame", True, f"{none}; the {frame_mm:g} mm frame is solid"),
                Check("vector_connectivity", True, f"{none}; material is one region"),
                Check("vector_min_feature", True, none),
                Check("vector_min_gap", True, none),
            )
        )
    return Report(
        (
            _vector_frame(cut, pattern.width_mm, pattern.height_mm, frame_mm, eps),
            _vector_connectivity(cut),
            _vector_min_feature(cut, min_feature_mm, eps),
            _vector_min_gap(cut, min_gap_mm, eps),
        )
    )


def _cut_regions(pattern: Pattern) -> np.ndarray:
    """Polygons of the cut: each hole (valid parts), merged with sheet areas no material polygon covers."""
    sheet = shapely.box(0.0, 0.0, pattern.width_mm, pattern.height_mm)
    material = shapely.union_all(_polygon_array(pattern.polygons))
    uncovered = sheet.difference(material)
    holes = shapely.make_valid(_polygon_array(pattern.holes))
    if uncovered.area > 0:
        # Raw-material patterns: cut = sheet - union(polygons) (+ holes), as one dissolved geometry.
        parts = shapely.get_parts(shapely.union_all(np.append(holes, uncovered)))
    else:
        # Hole patterns keep one geometry per hole; overlapping holes show up as 0 mm webs.
        parts = shapely.get_parts(holes)
    parts = parts[shapely.get_type_id(parts) == 3]  # polygons only (drop lines/points of touching edges)
    return parts[shapely.area(parts) > 0]


def _polygon_array(polygons: tuple[tuple[tuple[float, float], ...], ...]) -> np.ndarray:
    return np.array([shapely.Polygon(p) for p in polygons], dtype=object)


def _xy(point: shapely.Point) -> str:
    return f"({point.x:.2f}, {point.y:.2f}) mm"


def _vector_frame(cut: np.ndarray, width_mm: float, height_mm: float, frame_mm: float, eps: float) -> Check:
    inner = shapely.box(frame_mm, frame_mm, width_mm - frame_mm, height_mm - frame_mm).buffer(
        eps, join_style="mitre"
    )
    outside = np.flatnonzero(~shapely.covered_by(cut, inner))
    if outside.size == 0:
        return Check("vector_frame", True, f"no cut region within {frame_mm:g} mm of the sheet edge")
    b = shapely.bounds(cut[outside])
    worst = float(
        max(
            frame_mm - b[:, 0].min(),
            frame_mm - b[:, 1].min(),
            b[:, 2].max() - (width_mm - frame_mm),
            b[:, 3].max() - (height_mm - frame_mm),
        )
    )
    where = _xy(cut[outside[0]].difference(inner).representative_point())
    return Check(
        "vector_frame",
        False,
        f"{outside.size} cut region(s) enter the {frame_mm:g} mm frame band by up to {worst:.3f} mm, e.g. at {where}",
    )


def _vector_connectivity(cut: np.ndarray) -> Check:
    enclosing = np.flatnonzero(shapely.get_num_interior_rings(cut) > 0)
    if enclosing.size == 0:
        return Check("vector_connectivity", True, "no cut region encloses material")
    island = shapely.Polygon(cut[enclosing[0]].interiors[0])
    return Check(
        "vector_connectivity",
        False,
        f"{enclosing.size} cut region(s) enclose floating material, e.g. an island at {_xy(island.representative_point())}",
    )


def _vector_min_feature(cut: np.ndarray, min_mm: float, eps: float) -> Check:
    problems: list[str] = []
    # Webs: material between two cut regions closer than the minimum.
    if cut.size > 1:
        # dwithin stops at the first close pair of points; exact distances only for offending pairs.
        src, dst = shapely.STRtree(cut).query(cut, predicate="dwithin", distance=min_mm - eps)
        keep = src < dst
        src, dst = src[keep], dst[keep]
        if src.size:
            web = shapely.distance(cut[src], cut[dst])
            k = int(np.argmin(web))
            line = shapely.shortest_line(cut[src[k]], cut[dst[k]])
            problems.append(
                f"{src.size} web(s) between cut regions narrower than {min_mm:g} mm, "
                f"narrowest {web[k]:.3f} mm at {_xy(line.centroid)}"
            )
    # Material inside one cut region: closing by r (dilate then erode) must add nothing substantial.
    r = min_mm / 2 - eps
    dilated = shapely.buffer(cut, r, quad_segs=QUAD_SEGS)
    # A ring enclosed by the dilation is material behind a neck narrower than the minimum. Rings smaller
    # than PENINSULA_AREA_FLOOR_MM2 are numerical specks (sub-micron dents where buffered arcs meet),
    # orders of magnitude below any physical peninsula (a 1.6 mm knob on a 1.4 mm neck traps ~0.008 mm2).
    peninsulas = np.flatnonzero(shapely.get_num_interior_rings(dilated) > 0)
    real = [
        i
        for i in peninsulas
        if max(shapely.Polygon(ring).area for ring in dilated[i].interiors) > PENINSULA_AREA_FLOOR_MM2
    ]
    if real:
        poly = dilated[real[0]]
        trapped = max((shapely.Polygon(ring) for ring in poly.interiors), key=lambda p: p.area)
        problems.append(
            f"{len(real)} material peninsula(s) attached through a neck < {min_mm:g} mm, "
            f"e.g. near {_xy(trapped.representative_point())}"
        )
    closed = shapely.buffer(dilated, -r, quad_segs=QUAD_SEGS)
    del dilated
    # Split the added material into pieces (corner fillets, tongues) and judge each one.
    pieces, parent = shapely.get_parts(shapely.difference(closed, cut), return_index=True)
    keep = shapely.area(pieces) > eps * eps
    pieces, parent = pieces[keep], parent[keep]
    if pieces.size:
        thick = ~shapely.is_empty(shapely.buffer(pieces, -NOTCH_RADIUS_FRACTION * r, quad_segs=QUAD_SEGS))
        # Reach: a point of the piece farther than REACH_FRACTION * r from the material the closing
        # kept. Eroding the closed region clipped to the piece's bbox grown by r gives the same answer
        # inside the piece (the clip edges are > REACH_FRACTION * r away) at a fraction of the cost.
        x0, y0, x1, y1 = shapely.bounds(pieces).T
        window = shapely.intersection(closed[parent], shapely.box(x0 - r, y0 - r, x1 + r, y1 + r))
        deep = shapely.intersection(pieces, shapely.buffer(window, -REACH_FRACTION * r, quad_segs=QUAD_SEGS))
        reach = ~shapely.is_empty(shapely.buffer(deep, -eps))
        bad = np.flatnonzero(thick | reach)
        if bad.size:
            spot = deep[bad[0]] if reach[bad[0]] else pieces[bad[0]]
            problems.append(
                f"{np.unique(parent[bad]).size} cut region(s) contain a material tongue thinner than "
                f"{min_mm:g} mm, e.g. at {_xy(spot.representative_point())}"
            )
    if problems:
        return Check("vector_min_feature", False, "; ".join(problems))
    return Check("vector_min_feature", True, f"ok (all material >= {min_mm:g} mm)")


def _vector_min_gap(cut: np.ndarray, min_mm: float, eps: float) -> Check:
    half = min_mm / 2 - eps
    cores = shapely.buffer(cut, -half, quad_segs=QUAD_SEGS)
    pieces = np.where(shapely.is_empty(cores), 0, shapely.get_num_geometries(cores))
    bad = np.flatnonzero(pieces != 1)
    if bad.size == 0:
        return Check("vector_min_gap", True, f"ok (all cut regions >= {min_mm:g} mm, no neck)")
    narrowest = min((_narrowest_passage(cut[i], half) for i in bad[:_MAX_MEASURED]), key=lambda m: m[0])
    necked = int(np.count_nonzero(pieces[bad] > 1))
    return Check(
        "vector_min_gap",
        False,
        f"{bad.size} cut region(s) narrower than {min_mm:g} mm ({necked} with a neck, "
        f"{bad.size - necked} too thin everywhere); narrowest {narrowest[0]:.3f} mm at {_xy(narrowest[1])}",
    )


def _narrowest_passage(region: shapely.Polygon, half: float) -> tuple[float, shapely.Point]:
    """Width and location of the narrowest white passage of ``region`` (bisection on the erosion)."""
    lo, hi = 0.0, half
    for _ in range(_NECK_BISECTIONS):
        mid = (lo + hi) / 2
        core = region.buffer(-mid, quad_segs=QUAD_SEGS)
        if not core.is_empty and shapely.get_num_geometries(core) == 1:
            lo = mid
        else:
            hi = mid
    pieces = shapely.get_parts(region.buffer(-hi, quad_segs=QUAD_SEGS))
    if pieces.size > 1:
        # The neck lies between the first piece and its nearest sibling.
        line = shapely.shortest_line(pieces[0], shapely.union_all(pieces[1:]))
        return 2 * lo, line.centroid
    return 2 * lo, region.buffer(-lo, quad_segs=QUAD_SEGS).representative_point()
