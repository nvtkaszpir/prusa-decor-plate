import math
from dataclasses import replace
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.infill3d import (
    PERIOD_CELLS,
    TPMS,
    Infill,
    Infill3dParams,
    centerlines,
    frame_band,
    generate,
    leaves,
    strokes,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
PATTERNS = get_args(Infill)
TOL = 1e-6


def segment_angles(lines: list) -> np.ndarray:
    """Directions (degrees in [0, 180)) of every non-degenerate polyline segment."""
    angles = []
    for line in lines:
        for part in shapely.get_parts(line):
            xy = shapely.get_coordinates(part)
            d = np.diff(xy, axis=0)
            d = d[np.hypot(d[:, 0], d[:, 1]) > 1e-6]
            angles.extend(np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180)
    return np.round(np.array(angles), 6) % 180


def family_offsets(lines: list, normal_deg: float, centre: tuple[float, float]) -> np.ndarray:
    """Sorted distinct offsets ``u . (q - centre)`` of the lines perpendicular to ``normal_deg``."""
    u = np.array([math.cos(math.radians(normal_deg)), math.sin(math.radians(normal_deg))])
    offsets = []
    for line in lines:
        xy = shapely.get_coordinates(line)
        d = xy[-1] - xy[0]
        if abs(d @ u) < 1e-6 * np.hypot(*d):
            offsets.append(round(float((xy[0] - centre) @ u), 6))
    return np.unique(offsets)


def test_literal_values_are_known() -> None:
    assert len(PATTERNS) == 13


@pytest.mark.parametrize("pattern", PATTERNS)
def test_pattern_passes_contest_validation(pattern: str) -> None:
    params = Infill3dParams(pattern=pattern, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def test_default_full_sheet_passes_contest_validation() -> None:
    params = Infill3dParams()
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_strokes_and_frame_form_one_region(pattern: str) -> None:
    params = Infill3dParams(pattern=pattern, **SMALL)
    assert shapely.union_all([strokes(params), frame_band(params)]).geom_type == "Polygon"


def test_fischer_koch_rings_are_connected_by_spokes() -> None:
    params = Infill3dParams(pattern="tpms_fk", **SMALL)
    body = shapely.union_all(shapely.buffer(np.array(centerlines(params), dtype=object), params.line_mm / 2))
    loose = [g for g in shapely.get_parts(body) if not g.intersects(frame_band(params))]
    assert loose, "the default Fischer-Koch slice should contain closed rings"
    black = strokes(params)
    assert all(black.contains(g.representative_point()) for g in loose)
    assert shapely.union_all([black, frame_band(params)]).geom_type == "Polygon"


@pytest.mark.parametrize("pattern", ["gyroid", "tpms_d", "tpms_fk"])
@pytest.mark.parametrize("z", [1.0, 3.0, 7.5])
def test_tpms_lines_lie_on_the_zero_level(pattern: str, z: float) -> None:
    params = Infill3dParams(pattern=pattern, z_mm=z, **SMALL)
    k = 2 * math.pi / (PERIOD_CELLS[pattern] * params.cell_mm)
    xy = shapely.get_coordinates(np.array(centerlines(params), dtype=object))
    assert len(xy) > 100
    values = TPMS[pattern](k * (xy[:, 0] - 40.0), k * (xy[:, 1] - 30.0), k * z)
    assert np.abs(values).max() < 0.02


@pytest.mark.parametrize("z", [0.0, 3.0])
def test_cubic_has_three_families_shifted_by_height(z: float) -> None:
    params = Infill3dParams(pattern="cubic", z_mm=z, **SMALL)
    lines = centerlines(params)
    assert set(np.unique(segment_angles(lines))) == {0.0, 60.0, 120.0}
    spacing = params.cell_mm * math.sqrt(1.5)
    for normal in (90.0, 210.0, 330.0):
        offsets = family_offsets(lines, normal, (40.0, 30.0))
        np.testing.assert_allclose(np.diff(offsets), spacing, atol=TOL)
        phase = (offsets[0] + z / math.sqrt(2)) % spacing
        assert min(phase, spacing - phase) < TOL


def test_adaptive_cubic_is_fine_at_the_walls_and_coarse_in_the_middle() -> None:
    params = Infill3dParams(pattern="adaptive_cubic")
    tree = leaves(params)
    x0, y0, x1, y1 = 5.0, 5.0, params.width_mm - 5.0, params.height_mm - 5.0
    border = [e for (a, b, c, d), e in tree if a < x0 or b < y0 or c > x1 or d > y1]
    assert set(border) == {params.cell_mm / 2}
    centre = [e for (a, b, c, d), e in tree if a <= 127.0 <= c and b <= 125.5 <= d]
    assert max(centre) == 2 * params.cell_mm


def test_cubic_subdivision_uses_four_cube_sizes() -> None:
    params = Infill3dParams(pattern="cubic_subdivision")
    assert {e for _, e in leaves(params)} == {params.cell_mm * f for f in (0.5, 1.0, 2.0, 4.0)}


def test_cubic_subdivision_density_repeats_across_the_sheet_instead_of_one_centre() -> None:
    params = Infill3dParams(pattern="cubic_subdivision")
    period = 8 * params.cell_mm
    size = {(round((a + c) / 2, 6), round((b + d) / 2, 6)): e for (a, b, c, d), e in leaves(params)}
    finest_columns = {round((x - 127.0) // period) for (x, _), e in size.items() if e == params.cell_mm / 2}
    assert len(finest_columns) >= 3
    shifted = [(e, size.get((round(x + period, 6), y))) for (x, y), e in size.items()]
    matched = [(e, f) for e, f in shifted if f is not None]
    assert len(matched) > len(size) / 3
    assert all(e == f for e, f in matched)


def test_cubic_subdivision_full_sheet_passes_contest_validation() -> None:
    params = Infill3dParams(pattern="cubic_subdivision")
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


def test_support_cubic_coarsens_away_from_the_top() -> None:
    params = Infill3dParams(pattern="support_cubic")
    tree = leaves(params)
    top = [e for (_, b, _, _), e in tree if b < 5.0]
    bottom = [e for (_, _, _, d), e in tree if d > params.height_mm - 5.0]
    assert set(top) == {params.cell_mm / 2}
    assert min(bottom) == 4 * params.cell_mm


@pytest.mark.parametrize("pattern", ["adaptive_cubic", "support_cubic", "cubic_subdivision"])
def test_quadtree_cubic_has_no_dead_ends(pattern: str) -> None:
    params = Infill3dParams(pattern=pattern, **SMALL)
    lines = centerlines(params)
    ends = [tuple(np.round(xy, 6)) for g in lines for xy in shapely.get_coordinates(g)[[0, -1]]]
    counts: dict[tuple, int] = {}
    for q in ends:
        counts[q] = counts.get(q, 0) + 1
    reach = (2.5, 2.5, 77.5, 57.5)
    for (x, y), n in counts.items():
        on_edge = min(abs(x - reach[0]), abs(x - reach[2]), abs(y - reach[1]), abs(y - reach[3])) < 1e-6
        assert n > 1 or on_edge


def test_octet_adds_cube_planes_to_the_split_diagonal_pairs() -> None:
    params = Infill3dParams(pattern="octet", z_mm=2.0, **SMALL)
    lines = centerlines(params)
    assert set(np.unique(segment_angles(lines))) == {0.0, 45.0, 90.0, 135.0}
    edge = PERIOD_CELLS["octet"] * params.cell_mm
    diag = family_offsets(lines, 45.0, (40.0, 30.0))
    # pairs +-z/sqrt(2) around every multiple of edge/sqrt(2)
    np.testing.assert_allclose(np.diff(diag)[::2], 2 * 2.0 / math.sqrt(2), atol=TOL)
    np.testing.assert_allclose(np.diff(family_offsets(lines, 0.0, (40.0, 30.0))), edge, atol=TOL)


def test_quarter_cubic_splits_the_anti_diagonal_pairs_where_the_diagonal_pairs_coincide() -> None:
    params = Infill3dParams(pattern="quarter_cubic", z_mm=0.0, **SMALL)
    lines = centerlines(params)
    assert set(np.unique(segment_angles(lines))) == {45.0, 135.0}
    spacing = PERIOD_CELLS["quarter_cubic"] * params.cell_mm / math.sqrt(2)
    np.testing.assert_allclose(np.diff(family_offsets(lines, 45.0, (40.0, 30.0))), spacing, atol=TOL)
    # the anti-diagonal pairs sit a quarter cube edge higher: fully split, half the spacing
    np.testing.assert_allclose(np.diff(family_offsets(lines, 135.0, (40.0, 30.0))), spacing / 2, atol=TOL)


def test_cross_3d_zigzag_amplitude_follows_height() -> None:
    flat = Infill3dParams(pattern="cross_3d", z_mm=0.0, **SMALL)
    assert set(np.unique(segment_angles(centerlines(flat)))) == {0.0, 90.0}
    peak = replace(flat, z_mm=flat.cell_mm / 4)
    rows = [g for g in centerlines(peak) if g.bounds[2] - g.bounds[0] > 70.0]
    assert rows
    heights = {round(g.bounds[3] - g.bounds[1], 6) for g in rows}
    assert heights == {round(peak.cell_mm / 2, 6)}


def test_honeycomb_3d_morphs_from_diamonds_to_squares() -> None:
    params = Infill3dParams(pattern="honeycomb_3d", **SMALL)
    assert set(np.unique(segment_angles(centerlines(replace(params, z_mm=0.0))))) == {45.0, 135.0}
    assert set(np.unique(segment_angles(centerlines(replace(params, z_mm=params.cell_mm / 2))))) == {0.0, 90.0}
    assert set(np.unique(segment_angles(centerlines(params)))) == {0.0, 45.0, 90.0, 135.0}


def test_lateral_lattice_struts_tilt_forty_degrees_from_vertical() -> None:
    lines = centerlines(Infill3dParams(pattern="lateral_lattice", **SMALL))
    assert set(np.unique(segment_angles(lines))) == {50.0, 130.0}


def test_lateral_honeycomb_walls_meet_their_neighbours() -> None:
    params = Infill3dParams(pattern="lateral_honeycomb", **SMALL)
    walls = sorted(centerlines(params), key=lambda g: g.bounds[0])
    assert set(np.unique(segment_angles(walls))) == {45.0, 90.0, 135.0}
    for a, b in zip(walls[:-1], walls[1:]):
        if a.bounds[3] - a.bounds[1] > 50 and b.bounds[3] - b.bounds[1] > 50:
            assert a.intersection(b).length > 0  # shared vertical wall


def test_meta_reports_effective_params() -> None:
    pattern = generate(Infill3dParams(pattern="cubic", **SMALL))
    assert pattern.name == "infill3d"
    assert {k: v for k, v in pattern.meta.items() if k != "white_kept"} == {
        "pattern": "cubic",
        "cell_mm": 12.0,
        "z_mm": 3.0,
        "line_mm": 1.8,
    }
    assert 0.6 <= pattern.meta["white_kept"] <= 1.0


def test_holes_are_simple_polygons() -> None:
    pattern = generate(Infill3dParams(**SMALL))
    holes = [ShapelyPolygon(h) for h in pattern.holes]
    assert holes and all(h.is_valid and not h.interiors for h in holes)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"cell_mm": 0.0}, "cell_mm must be > 0"),
        ({"cell_mm": 3.0}, "larger cell_mm"),
        ({"pattern": "octet", "cell_mm": 2.5}, "larger cell_mm"),
        ({"pattern": "hexagonal"}, "pattern must be one of"),
        ({"height_mm": 10.0}, "no inner area"),
    ],
)
def test_impossible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(Infill3dParams(**{**SMALL, **override}))
