import math
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely import LineString, box
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import polygonize

from decor_plate.infill2d import (
    LATTICE_SKEW,
    TRIANGLE_PITCH,
    Infill2dParams,
    InfillPattern,
    generate,
    layout,
    sierpinski,
    strokes,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
PATTERNS = get_args(InfillPattern)
PARALLEL_ONLY = ("aligned_rectilinear", "monotonic", "line", "lattice_2d")
TOL = 1e-6


def white(params: Infill2dParams) -> shapely.Geometry:
    return shapely.union_all([ShapelyPolygon(h) for h in generate(params).holes])


def inner(params: Infill2dParams) -> ShapelyPolygon:
    f = params.frame_mm
    return box(f, f, params.width_mm - f, params.height_mm - f)


def direction_deg(line: LineString) -> float:
    """Direction of a straight segment, counter-clockwise on the y-down sheet, in [0, 180)."""
    (ax, ay), (bx, by) = line.coords[0], line.coords[-1]
    return math.degrees(math.atan2(ay - by, bx - ax)) % 180


def corner_count(cell: ShapelyPolygon) -> int:
    return len(shapely.simplify(cell, 1e-6).exterior.coords) - 1


def central_cells(params: Infill2dParams, radius_mm: float = 20.0) -> list[ShapelyPolygon]:
    """Faces of the centreline network near the sheet centre (far from any clipping)."""
    centre = shapely.Point(params.width_mm / 2, params.height_mm / 2)
    network = shapely.union_all(layout(params).lines)
    return [cell for cell in polygonize(network) if cell.centroid.distance(centre) < radius_mm]


def cell_kinds(params: Infill2dParams) -> dict[int, list[float]]:
    """Distinct cell areas (to 0.01 mm^2) per corner count."""
    kinds: dict[int, set[float]] = {}
    for cell in central_cells(params):
        kinds.setdefault(corner_count(cell), set()).add(round(cell.area, 2))
    return {corners: sorted(areas) for corners, areas in kinds.items()}


@pytest.mark.parametrize("pattern", PATTERNS)
def test_pattern_passes_contest_validation(pattern: str) -> None:
    params = Infill2dParams(pattern=pattern, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_passes_contest_validation() -> None:
    report = validate(rasterize(generate(Infill2dParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("angle", [45.0, 0.0, 30.0])
@pytest.mark.parametrize("pattern", PATTERNS)
def test_strokes_and_frame_form_one_region(pattern: str, angle: float) -> None:
    params = Infill2dParams(pattern=pattern, angle_deg=angle, **SMALL)
    band = box(0, 0, params.width_mm, params.height_mm).difference(inner(params))
    assert shapely.union_all([strokes(params), band]).geom_type == "Polygon"


@pytest.mark.parametrize("pattern", PATTERNS)
def test_centrelines_stay_material(pattern: str) -> None:
    params = Infill2dParams(pattern=pattern, **SMALL)
    clipped = shapely.union_all(layout(params).lines).intersection(inner(params))
    assert not clipped.intersects(white(params))


@pytest.mark.parametrize("pattern", PARALLEL_ONLY)
def test_parallel_lines_touch_the_frame_at_both_ends(pattern: str) -> None:
    params = Infill2dParams(pattern=pattern, angle_deg=30.0, **SMALL)
    rim = inner(params).exterior
    for line in layout(params).lines:
        part = line.intersection(inner(params))
        if part.is_empty:
            continue
        assert isinstance(part, LineString)
        ends = [shapely.Point(part.coords[0]), shapely.Point(part.coords[-1])]
        assert all(rim.distance(end) < TOL for end in ends)


def test_rectilinear_overlays_two_perpendicular_zig_zag_layers_anchored_in_the_frame() -> None:
    params = Infill2dParams(pattern="rectilinear", angle_deg=20.0, **SMALL)
    paths = layout(params).lines
    assert len(paths) == 2
    for path, expected in zip(paths, (20.0, 110.0)):
        coords = list(path.coords)
        assert not inner(params).contains(shapely.Point(coords[0]))
        assert not inner(params).contains(shapely.Point(coords[-1]))
        segments = [LineString(pair) for pair in zip(coords, coords[1:])]
        longest = max(segments, key=lambda seg: seg.length)
        assert direction_deg(longest) == pytest.approx(expected, abs=1e-6)


def test_zig_zag_is_one_path_whose_chords_alternate_direction() -> None:
    params = Infill2dParams(pattern="zig_zag", angle_deg=0.0, **SMALL)
    (path,) = layout(params).lines
    xy = np.asarray(path.coords)[1:-1]  # without the runs into the frame
    steps = np.diff(xy, axis=0)
    is_chord = np.abs(steps[:, 0]) > params.spacing_mm  # horizontal runs; rail joins are short and vertical
    chords, rows = steps[is_chord], xy[:-1][is_chord, 1]
    assert len(chords) >= 5
    assert np.all(np.sign(chords[1:, 0]) == -np.sign(chords[:-1, 0]))
    assert np.allclose(np.diff(rows), params.spacing_mm)


def test_aligned_rectilinear_lines_are_parallel_and_one_spacing_apart() -> None:
    params = Infill2dParams(pattern="aligned_rectilinear", angle_deg=30.0, **SMALL)
    lines = layout(params).lines
    assert all(direction_deg(line) == pytest.approx(30.0) for line in lines)
    gaps = [a.distance(b) for a, b in zip(lines, lines[1:])]
    assert np.allclose(gaps, params.spacing_mm)


def test_monotonic_white_strips_are_equal_and_span_the_width() -> None:
    params = Infill2dParams(pattern="monotonic", **SMALL)
    pattern = generate(params)
    bounds = np.array([ShapelyPolygon(h).bounds for h in pattern.holes])
    pitch = pattern.meta["pitch_mm"]
    assert len(bounds) == round((params.height_mm - 2 * params.frame_mm + params.line_mm) / pitch)
    assert np.allclose(bounds[:, 3] - bounds[:, 1], pitch - params.line_mm, atol=1e-3)
    assert np.allclose(bounds[:, 0], params.frame_mm, atol=1e-3)
    assert pitch - params.line_mm >= params.min_gap_mm


def test_cross_zag_pairs_cross_into_chains_of_diamonds() -> None:
    params = Infill2dParams(pattern="cross_zag", angle_deg=0.0, **SMALL)
    kinds = cell_kinds(params)
    assert list(kinds) == [4]
    assert kinds[4] == pytest.approx([params.spacing_mm**2 / 2], abs=0.01)


def test_locked_zag_skin_band_is_denser_than_the_core() -> None:
    params = Infill2dParams(pattern="locked_zag", **SMALL)
    holes = [ShapelyPolygon(h) for h in generate(params).holes]
    depth = 2 * params.spacing_mm
    f = params.frame_mm
    core = box(f + depth, f + depth, params.width_mm - f - depth, params.height_mm - f - depth)
    in_core = [h.area for h in holes if core.contains(h)]
    in_band = [h.area for h in holes if not h.intersects(core)]
    assert in_core and in_band
    assert np.median(in_band) < np.median(in_core) / 2
    assert not core.exterior.intersects(shapely.union_all(holes))  # the rail around the core is solid


def test_line_neighbours_lean_apart_but_keep_the_minimum_gap() -> None:
    params = Infill2dParams(pattern="line", **SMALL)
    lay = layout(params)
    lines = [line.intersection(inner(params)) for line in lay.lines]
    assert lay.meta["tilt_deg"] > 1.0
    tilts = [direction_deg(line) - params.angle_deg for line in lines]
    assert np.allclose(np.abs(tilts), lay.meta["tilt_deg"], atol=1e-3)
    assert all(a * b < 0 for a, b in zip(tilts, tilts[1:]))
    gaps = [a.distance(b) - params.line_mm for a, b in zip(lines, lines[1:])]
    assert min(gaps) >= params.min_gap_mm


def test_grid_cells_are_squares_of_one_spacing() -> None:
    params = Infill2dParams(pattern="grid", angle_deg=0.0, **SMALL)
    kinds = cell_kinds(params)
    assert list(kinds) == [4]
    assert kinds[4] == pytest.approx([params.spacing_mm**2], abs=0.01)


def triangle_area(params: Infill2dParams) -> float:
    side = TRIANGLE_PITCH * params.spacing_mm * 2 / math.sqrt(3)
    return math.sqrt(3) / 4 * side**2


def test_triangles_meet_at_common_points() -> None:
    params = Infill2dParams(pattern="triangles", angle_deg=0.0, **SMALL)
    kinds = cell_kinds(params)
    assert list(kinds) == [3]
    assert kinds[3] == pytest.approx([triangle_area(params)], abs=0.01)


def test_tri_hexagon_forms_triangles_and_hexagons() -> None:
    params = Infill2dParams(pattern="tri_hexagon", angle_deg=0.0, width_mm=120.0, height_mm=120.0)
    kinds = cell_kinds(params)
    assert sorted(kinds) == [3, 6]
    assert kinds[3] == pytest.approx([triangle_area(params)], abs=0.01)
    assert kinds[6] == pytest.approx([6 * triangle_area(params)], abs=0.01)


def test_stars_ring_hexagons_with_triangles_of_two_sizes() -> None:
    params = Infill2dParams(pattern="stars", angle_deg=0.0, width_mm=160.0, height_mm=160.0)
    kinds = cell_kinds(params)
    assert sorted(kinds) == [3, 6]
    small = triangle_area(params)
    assert kinds[3] == pytest.approx([small, 4 * small], abs=0.01)


def test_cross_hatch_layers_cross_into_octagons() -> None:
    params = Infill2dParams(pattern="cross_hatch", angle_deg=0.0, width_mm=120.0, height_mm=120.0)
    octagons = [cell for cell in central_cells(params) if corner_count(cell) == 8]
    assert octagons
    for cell in octagons:
        x0, y0, x1, y1 = cell.bounds
        assert x1 - x0 == pytest.approx(y1 - y0)  # both layers contribute equally


def test_lattice_lines_come_in_pairs() -> None:
    params = Infill2dParams(pattern="lattice_2d", angle_deg=0.0, **SMALL)
    ys = sorted(line.coords[0][1] for line in layout(params).lines)
    gaps = np.diff(ys)
    s = params.spacing_mm
    assert np.allclose(gaps[::2], gaps[0]) and np.allclose(gaps[1::2], gaps[1])
    assert sorted([gaps[0], gaps[1]]) == pytest.approx([(1 - LATTICE_SKEW) * s, (1 + LATTICE_SKEW) * s])


def test_honeycomb_cells_are_regular_hexagons_one_spacing_across() -> None:
    params = Infill2dParams(pattern="honeycomb", angle_deg=0.0, **SMALL)
    cells = central_cells(params)
    assert cells and all(corner_count(cell) == 6 for cell in cells)
    for cell in cells:
        x0, _, x1, _ = cell.bounds
        assert x1 - x0 == pytest.approx(params.spacing_mm)
        assert cell.area == pytest.approx(math.sqrt(3) / 2 * params.spacing_mm**2)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_sierpinski_curve_is_one_closed_simple_loop_of_unit_steps(order: int) -> None:
    pts = sierpinski(order)
    steps = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    assert np.allclose(steps, 1.0)
    assert len(pts) == 4 ** (order + 1)
    assert shapely.LinearRing(pts).is_valid


def test_cross_loop_is_tied_to_the_frame_by_a_spoke() -> None:
    params = Infill2dParams(pattern="cross")
    lay = layout(params)
    loop, spoke = lay.lines
    assert loop.is_closed and lay.meta["order"] >= 3
    assert spoke.coords[-1][0] < params.frame_mm and loop.distance(shapely.Point(spoke.coords[0])) < TOL


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"spacing_mm": 3.0}, "spacing_mm >= 3.44"),
        ({"pattern": "cross_zag", "spacing_mm": 4.5}, "spacing_mm >= 4.87"),
        ({"pattern": "lattice_2d", "spacing_mm": 5.0}, "spacing_mm >= 5.74"),
        ({"pattern": "zigzag"}, "unknown pattern"),
        ({"pattern": "locked_zag", "spacing_mm": 12.0}, "skin band"),
        ({"pattern": "zig_zag", "spacing_mm": 30.0}, "too small"),
        ({"pattern": "monotonic", "height_mm": 12.0}, "monotonic"),
        ({"pattern": "cross", "spacing_mm": 25.0}, "cross"),
    ],
)
def test_impossible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(Infill2dParams(**{**SMALL, **override}))
