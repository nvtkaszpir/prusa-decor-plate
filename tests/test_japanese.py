import math
import re

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.japanese import (
    KAGOME_SPACING,
    SAME_FAN,
    TACHIWAKI_SWAY,
    UROKO_SIDE,
    YAGASURI_RISE,
    JapaneseParams,
    generate,
    kagome_lines,
    kanoko_centres,
    layout,
)
from decor_plate.geometry import fillet_radius
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
MOTIFS = ["yagasuri", "uroko", "kanoko", "tachiwaki", "same_komon", "kagome_weave"]


def hole_geoms(pattern: Pattern) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in pattern.holes]


def interior(params: JapaneseParams, holes: list[ShapelyPolygon], margin: float) -> list[ShapelyPolygon]:
    """Holes at least ``margin`` inside the inner rectangle (whole motifs, not clipped by the frame)."""
    inner = layout(params).inner.buffer(-margin)
    return [h for h in holes if inner.contains(h)]


@pytest.mark.parametrize("motif", MOTIFS)
def test_motif_validates(motif: str) -> None:
    pattern = generate(JapaneseParams(motif=motif, width_mm=80.0, height_mm=60.0))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def test_default_sheet_meta_and_validation() -> None:
    pattern = generate(JapaneseParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "japanese")
    assert pattern.meta == {"motif": "yagasuri", "unit_mm": 16.0, "line_mm": 1.8, "seed": 0}
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("motif", MOTIFS)
def test_holes_are_simple_and_line_apart(motif: str) -> None:
    params = JapaneseParams(motif=motif, **SMALL)
    holes = hole_geoms(generate(params))
    assert holes
    assert shapely.is_valid(holes).all()
    tree = shapely.STRtree(holes)
    left, right = tree.query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert (left == right).all()


def test_yagasuri_columns_of_chevrons_alternate() -> None:
    params = JapaneseParams(motif="yagasuri", width_mm=120.0, height_mm=120.0)
    u, cx, cy = params.unit_mm, params.width_mm / 2, params.height_mm / 2
    holes = interior(params, hole_geoms(generate(params)), params.line_mm)
    centre = next(h for h in holes if h.contains(Point(cx - u / 4, cy)))
    # A V chevron: mirror-symmetric about the column centre, much smaller than its hull, its valley on the axis.
    mirrored = affinity.scale(centre, xfact=-1.0, origin=(cx, cy))
    assert centre.symmetric_difference(mirrored).area < 0.01 * centre.area
    assert centre.convex_hull.area > 1.2 * centre.area
    assert not centre.contains(Point(cx, centre.bounds[1] + YAGASURI_RISE * u / 4))
    # Chevrons of one column are one feather (u / 2) apart; the next column is shifted by one feather.
    def tops(column: float) -> list[float]:
        return sorted(h.bounds[1] for h in holes if abs((h.bounds[0] + h.bounds[2]) / 2 - column) < TOL)
    same, next_column = np.array(tops(cx)), np.array(tops(cx + u))
    assert np.diff(same) == pytest.approx(u, abs=TOL)
    assert np.diff(next_column) == pytest.approx(u, abs=TOL)
    assert ((next_column[0] - same[0]) / (u / 2)) % 2 == pytest.approx(1.0, abs=TOL)


def test_uroko_upward_triangles_on_a_triangular_lattice() -> None:
    params = JapaneseParams(motif="uroko", width_mm=120.0, height_mm=120.0)
    a = UROKO_SIDE * params.unit_mm
    height = a * math.sqrt(3) / 2
    cx, cy = params.width_mm / 2, params.height_mm / 2
    holes = interior(params, hole_geoms(generate(params)), params.line_mm)
    assert len(holes) >= 8
    areas = [h.area for h in holes]
    assert max(areas) < 1.001 * min(areas)
    for hole in holes:
        _, y0, _, y1 = hole.bounds
        # Apex up (y down): the centroid sits 2/3 of the height below the top.
        assert (hole.centroid.y - y0) / (y1 - y0) == pytest.approx(2 / 3, abs=0.03)
        row = (hole.centroid.y - cy) / height
        col = (hole.centroid.x - cx) / a - (round(row) % 2) / 2
        assert row == pytest.approx(round(row), abs=TOL)
        assert col == pytest.approx(round(col), abs=TOL)
    # Corner bridges: triangles touching at a lattice vertex keep at least one line of black between them.
    nearest = min(h.distance(g) for h in holes for g in holes if h is not g)
    assert nearest >= params.line_mm - TOL


def test_kanoko_squares_hold_a_bridged_dot() -> None:
    params = JapaneseParams(motif="kanoko", width_mm=120.0, height_mm=120.0)
    f = layout(params)
    holes = hole_geoms(generate(params))
    inner = f.inner.buffer(-params.unit_mm)
    centres = [Point(c) for c in kanoko_centres(params, f) if inner.contains(Point(c))]
    assert len(centres) >= 20
    for centre in centres:
        (hole,) = [h for h in holes if h.convex_hull.contains(centre)]
        # The dot at the centre stays black, yet the ring around it is one simply connected (C-shaped) hole.
        assert not hole.intersects(centre.buffer(params.line_mm / 2))
        assert len(hole.interiors) == 0
        assert hole.convex_hull.area > 1.1 * hole.area


def test_kanoko_seed_moves_the_knots_only_for_kanoko() -> None:
    kanoko = [generate(JapaneseParams(motif="kanoko", seed=s, **SMALL)).holes for s in (0, 1)]
    assert kanoko[0] != kanoko[1]
    yagasuri = [generate(JapaneseParams(motif="yagasuri", seed=s, **SMALL)).holes for s in (0, 1)]
    assert yagasuri[0] == yagasuri[1]


def test_tachiwaki_gourd_bands_run_edge_to_edge() -> None:
    params = JapaneseParams(motif="tachiwaki", **SMALL)
    u, cx, cy = params.unit_mm, params.width_mm / 2, params.height_mm / 2
    _, y0, _, y1 = layout(params).inner.bounds
    holes = hole_geoms(generate(params))
    sway = TACHIWAKI_SWAY * u

    def band_width(x: float, y: float) -> float:
        (band,) = [h for h in holes if h.contains(Point(x, y))]
        assert band.bounds[1] == pytest.approx(y0, abs=0.05)
        assert band.bounds[3] == pytest.approx(y1, abs=0.05)
        return band.intersection(shapely.box(0, y - 0.01, params.width_mm, y + 0.01)).length / 2

    # The band on the sheet centre bulges where its neighbour pinches, and vice versa.
    assert band_width(cx, cy) == pytest.approx(u + 2 * sway - params.line_mm, abs=0.05)
    assert band_width(cx + u, cy) == pytest.approx(u - 2 * sway - params.line_mm, abs=0.05)


def test_same_komon_dots_on_arcs_of_overlapping_fans() -> None:
    params = JapaneseParams(motif="same_komon", width_mm=120.0, height_mm=120.0)
    big = SAME_FAN * params.unit_mm
    cx, cy = params.width_mm / 2, params.height_mm / 2
    holes = hole_geoms(generate(params))
    areas = np.array([h.area for h in holes])
    assert areas.max() < 1.001 * areas.min()
    assert 2 * math.sqrt(areas.min() / math.pi) >= params.min_gap_mm
    fan = Point(cx, cy).buffer(big)
    front = shapely.union_all([Point(cx + dx * big, cy + dy * big).buffer(big) for dx, dy in ((-1, 0.5), (1, 0.5), (0, 1))])
    dots = [h.centroid for h in holes if fan.contains(h.centroid) and not front.contains(h.centroid)]
    radii = np.array([math.hypot(d.x - cx, d.y - cy) for d in dots])
    pitch = params.line_mm + 2 * fillet_radius(params.line_mm / 2, params.min_gap_mm)
    rings = (radii.max() - radii) / pitch
    assert rings == pytest.approx(np.round(rings), abs=0.02)
    assert len(set(np.round(rings).tolist())) >= 4
    # Fans open upwards: every dot of the fan lies above its circle centre.
    assert all(d.y < cy for d in dots)


def _family(hole: ShapelyPolygon) -> int:
    """Strip family (direction 0, 120 or 240 degrees, i.e. 0, 120 or 60 mod 180) of a kagome piece."""
    ring = np.array(hole.minimum_rotated_rectangle.exterior.coords)
    sides = np.diff(ring[:3], axis=0)
    long_side = max(sides, key=lambda s: math.hypot(*s))
    angle = math.degrees(math.atan2(long_side[1], long_side[0])) % 180
    return {0: 0, 120: 1, 60: 2}[round(angle / 60) * 60 % 180]


def test_kagome_strips_alternate_over_and_under() -> None:
    params = JapaneseParams(motif="kagome_weave", width_mm=150.0, height_mm=150.0)
    f = layout(params)
    holes = hole_geoms(generate(params))
    families = kagome_lines(params, f)
    inner = f.inner.buffer(-KAGOME_SPACING * params.unit_mm)
    tree = shapely.STRtree(holes)
    checked = 0
    for fam in range(3):
        for line in families[fam]:
            for other in (fam + 1) % 3, (fam + 2) % 3:
                for cross in families[other]:
                    point = line.intersection(cross)
                    if point.is_empty or not inner.contains(point):
                        continue
                    (hit,) = tree.query(point, predicate="within")
                    # Family k lies over family k + 1: the crossing is cut through the strip on top.
                    over = fam if other == (fam + 1) % 3 else other
                    assert _family(holes[hit]) == over
                    checked += 1
    assert checked >= 30


@pytest.mark.parametrize("motif", MOTIFS)
def test_generation_is_deterministic(motif: str) -> None:
    params = JapaneseParams(motif=motif, seed=3, **SMALL)
    assert generate(params) == generate(params)


@pytest.mark.parametrize("seed", range(5))
def test_kanoko_seed_sweep_is_valid(seed: int) -> None:
    pattern = generate(JapaneseParams(motif="kanoko", seed=seed, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"unit_mm": 0.0}, "unit_mm must be > 0"),
        ({"unit_mm": 6.0}, "unit_mm >= "),
        ({"unit_mm": 10.0, "motif": "kanoko"}, "unit_mm >= "),
        ({"unit_mm": 200.0, "motif": "tachiwaki"}, "black"),
        ({"unit_mm": 200.0, "motif": "kagome_weave"}, "black"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(JapaneseParams(**{**SMALL, **override}))


@pytest.mark.parametrize("motif", MOTIFS)
def test_suggested_unit_is_feasible(motif: str) -> None:
    with pytest.raises(ValueError, match=r"unit_mm >= ([\d.]+)") as error:
        generate(JapaneseParams(motif=motif, unit_mm=2.0, **SMALL))
    suggested = float(re.search(r"unit_mm >= ([\d.]+)", str(error.value)).group(1))
    pattern = generate(JapaneseParams(motif=motif, unit_mm=suggested, **SMALL))
    report = validate(rasterize(pattern, 300), 300, **SMALL)
    assert report.ok, str(report)
