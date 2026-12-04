import math
from collections import Counter

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.render import rasterize
from decor_plate.roman import (
    GUILLOCHE_PERIOD,
    JUNCTION_RATIO,
    STAR_PERIOD,
    RomanParams,
    circle_cells,
    generate,
    guilloche_strands,
    pelta_clearances,
    reticulatum_cells,
    scale_cells,
    star_cells,
)
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SQUARE = {"width_mm": 90.0, "height_mm": 90.0}
PATTERNS = [
    "peltae",
    "intersecting_circles",
    "reticulatum",
    "guilloche_mat",
    "scales_of_squares",
    "stars_and_lozenges",
]
UNIT = 28.0
CENTRE = (13.0, -4.0)
WINDOW = (-20.0, -30.0, 75.0, 52.0)


def hole_geoms(params: RomanParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def hole_union(params: RomanParams) -> BaseGeometry:
    return shapely.union_all(hole_geoms(params))


def assert_symmetric(geom: BaseGeometry, image: BaseGeometry) -> None:
    assert geom.symmetric_difference(image).area < 0.005 * geom.area


def assert_tiles_window(tiles: list[BaseGeometry]) -> None:
    window = shapely.box(*WINDOW)
    clipped = [tile.intersection(window) for tile in tiles]
    assert shapely.union_all(clipped).area == pytest.approx(window.area, rel=1e-4)
    assert sum(c.area for c in clipped) == pytest.approx(window.area, rel=1e-4)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_pattern_passes_validation(pattern: str) -> None:
    report = validate(rasterize(generate(RomanParams(pattern=pattern, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    params = RomanParams()
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_holes_are_valid_and_separated(pattern: str) -> None:
    params = RomanParams(pattern=pattern, **SMALL)
    holes = hole_geoms(params)
    assert len(holes) >= 10
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_patterns_are_deterministic_and_distinct(pattern: str) -> None:
    pattern_holes = generate(RomanParams(pattern=pattern, **SMALL)).holes
    assert generate(RomanParams(pattern=pattern, **SMALL)).holes == pattern_holes
    others = [generate(RomanParams(pattern=other, **SMALL)).holes for other in PATTERNS if other != pattern]
    assert all(other != pattern_holes for other in others)


# --- symmetry -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("pattern", ["peltae", "intersecting_circles", "stars_and_lozenges"])
def test_square_lattices_have_square_symmetry(pattern: str) -> None:
    holes = hole_union(RomanParams(pattern=pattern, **SQUARE))
    centre = (45.0, 45.0)
    assert_symmetric(holes, shapely.affinity.rotate(holes, 90, origin=centre))
    assert_symmetric(holes, shapely.affinity.scale(holes, -1, 1, origin=centre))


@pytest.mark.parametrize("pattern", ["reticulatum", "scales_of_squares"])
def test_rows_are_mirror_symmetric_about_the_vertical_centre_line(pattern: str) -> None:
    holes = hole_union(RomanParams(pattern=pattern, **SMALL))
    assert_symmetric(holes, shapely.affinity.scale(holes, -1, 1, origin=(40.0, 30.0)))


def test_guilloche_is_symmetric_under_a_half_turn_but_not_a_mirror() -> None:
    holes = hole_union(RomanParams(pattern="guilloche_mat", **SQUARE))
    centre = (45.0, 45.0)
    assert_symmetric(holes, shapely.affinity.rotate(holes, 180, origin=centre))
    mirrored = shapely.affinity.scale(holes, -1, 1, origin=centre)
    assert holes.symmetric_difference(mirrored).area > 0.02 * holes.area  # a mirror swaps over and under


def test_guilloche_junctions_are_mirror_symmetric() -> None:
    holes = hole_union(RomanParams(pattern="guilloche_mat", width_mm=130.0, height_mm=130.0))
    half = JUNCTION_RATIO * GUILLOCHE_PERIOD * UNIT
    period = GUILLOCHE_PERIOD * UNIT
    for x, y in ((65.0, 65.0), (65.0 + period, 65.0), (65.0 - period, 65.0 - period)):
        near = holes.intersection(shapely.box(x - half, y - half, x + half, y + half))
        assert near.area == pytest.approx(math.pi * (half - 1.8) ** 2, rel=0.01)  # only the round boss
        assert_symmetric(near, shapely.affinity.scale(near, -1, 1, origin=(x, y)))
        assert_symmetric(near, shapely.affinity.scale(near, 1, -1, origin=(x, y)))


# --- tilings --------------------------------------------------------------------------------------------


def test_intersecting_circles_tile_the_plane_with_lenses_and_concave_squares() -> None:
    tiles = list(circle_cells(UNIT, CENTRE, WINDOW))
    assert_tiles_window(tiles)
    r = UNIT / 2
    lens = 2 * r * r * (math.pi / 4 - 0.5)  # two circular segments of a quarter circle
    square = math.pi * r * r - 4 * lens
    whole = [t.area for t in tiles if shapely.box(*WINDOW).contains(t)]
    lenses = [a for a in whole if a == pytest.approx(lens, rel=5e-3)]
    squares = [a for a in whole if a == pytest.approx(square, rel=5e-3)]
    assert len(lenses) + len(squares) == len(whole)
    assert len(lenses) > len(squares) > 0


def test_intersecting_circles_meet_in_four_petal_rosettes() -> None:
    tiles = list(circle_cells(UNIT, (0.0, 0.0), (-30.0, -30.0, 30.0, 30.0)))
    point = Point(UNIT / 2, 0.0)  # a point where four circles meet
    around = [t for t in tiles if t.distance(point) < TOL]
    assert len(around) == 8  # four lenses and the cusps of the four circles' concave squares
    lenses = [t for t in around if t.area < 0.18 * UNIT * UNIT]  # lens 0.143 u^2, concave square 0.215 u^2
    assert len(lenses) == 4
    assert shapely.union_all(lenses).convex_hull.centroid.distance(point) < TOL


def test_reticulatum_is_square_stones_on_point_between_brick_courses() -> None:
    tiles = list(reticulatum_cells(UNIT, CENTRE, WINDOW))
    assert_tiles_window(tiles)
    window = shapely.box(*WINDOW)
    whole = [t for t in tiles if window.contains(t)]
    stone, half_stone, brick = UNIT * UNIT / 8, UNIT * UNIT / 16, UNIT * UNIT / 5
    areas = Counter(round(t.area, 3) for t in whole)
    assert set(areas) <= {round(stone, 3), round(half_stone, 3), round(brick, 3)}
    assert areas[round(stone, 3)] > areas[round(brick, 3)] > 0
    stones = [t for t in whole if t.area == pytest.approx(stone)]
    for t in stones:
        x0, y0, x1, y1 = t.bounds
        assert (x1 - x0, y1 - y0) == pytest.approx((UNIT / 2, UNIT / 2))  # diagonals horizontal and vertical


def test_scales_tile_the_plane_one_per_lattice_cell() -> None:
    scales = list(scale_cells(UNIT, CENTRE, WINDOW))
    assert_tiles_window([scale for _, _, scale in scales])
    window = shapely.box(*WINDOW)
    whole = [scale for _, _, scale in scales if window.contains(scale)]
    assert len(whole) >= 6
    for scale in whole:
        assert scale.area == pytest.approx(UNIT * UNIT / 2, rel=1e-3)


def test_scales_hold_a_lozenge_inside_a_horseshoe() -> None:
    holes = hole_geoms(RomanParams(pattern="scales_of_squares", **SQUARE))
    horseshoes = [h for h in holes if h.convex_hull.area > 1.3 * h.area]
    lozenges = [h for h in holes if h.convex_hull.area < 1.01 * h.area]
    assert len(horseshoes) >= 9
    for horseshoe in horseshoes:
        held = [z for z in lozenges if horseshoe.convex_hull.contains(z)]
        assert len(held) == 1
        x0, y0, x1, y1 = held[0].bounds
        assert x1 - x0 == pytest.approx(y1 - y0, rel=1e-2)  # a square on point


def test_stars_and_lozenges_tile_the_plane_with_equal_edges() -> None:
    period = 1.5 * UNIT
    tiles = list(star_cells(period, CENTRE, WINDOW))
    assert_tiles_window(tiles)
    s = period / STAR_PERIOD
    for tile in tiles:
        ring = np.asarray(tile.exterior.coords)
        assert np.hypot(*np.diff(ring, axis=0).T) == pytest.approx(s)
    cells = shapely.box(0.0, 0.0, 2 * period, 2 * period)  # four lattice cells
    cells = shapely.affinity.translate(cells, 0.123, 0.0789)  # no tile centroid on its edges
    inside = [t for t in star_cells(period, (0.0, 0.0), cells.bounds) if cells.contains(t.centroid)]
    kinds = Counter(len(t.exterior.coords) - 1 for t in inside)
    assert kinds == {4: 4 * 18, 8: 4}  # per cell: 8 star lozenges, 8 squares, 2 linking lozenges, 1 octagon


def test_star_is_eight_lozenges_around_a_point() -> None:
    tiles = list(star_cells(UNIT, (0.0, 0.0), (-1.0, -1.0, 1.0, 1.0)))
    at_centre = [t for t in tiles if t.distance(Point(0, 0)) < TOL]
    assert len(at_centre) == 8
    s = UNIT / STAR_PERIOD
    for tile in at_centre:
        assert tile.area == pytest.approx(s * s * math.sin(math.pi / 4))


# --- peltae and guilloche -------------------------------------------------------------------------------


def test_peltae_do_not_touch_and_disks_fit_between_them() -> None:
    gap, even, odd = pelta_clearances()
    assert gap > 0
    assert even > odd > 0


def test_peltae_groups_are_mirror_symmetric_about_the_diagonals() -> None:
    holes = hole_union(RomanParams(pattern="peltae", **SQUARE))
    diagonal = shapely.affinity.affine_transform(holes, [0, 1, 1, 0, 0, 0])  # x <-> y, the sheet is square
    assert_symmetric(holes, diagonal)


def test_guilloche_strands_alternate_over_and_under() -> None:
    period = GUILLOCHE_PERIOD * UNIT
    strands = guilloche_strands(period, (0.0, 0.0), (-40.0, -40.0, 40.0, 40.0))
    by_key = {s.key: s for s in strands}
    checked = 0
    for strand in strands:
        states = [c.over for c in strand.crossings]
        assert all(a != b for a, b in zip(states, states[1:], strict=False))
        for crossing in strand.crossings:
            other = by_key[crossing.other]
            if max(Point(crossing.point).distance(line) for line in (strand.line, other.line)) > 0.05:
                continue  # beyond the end of a sampled strand
            twins = [c for c in other.crossings if math.dist(c.point, crossing.point) < TOL]
            assert [c.other for c in twins] == [strand.key]
            assert twins[0].over != crossing.over
            checked += 1
    assert checked > 100


def test_guilloche_crossings_are_the_intersections_of_partner_strands() -> None:
    period = GUILLOCHE_PERIOD * UNIT
    strands = guilloche_strands(period, (0.0, 0.0), (-40.0, -40.0, 40.0, 40.0))
    by_key = {s.key: s for s in strands}
    for strand in strands[:: len(strands) // 6]:
        partner = by_key[(strand.key[0], strand.key[1], -strand.key[2])]
        found = [p for p in shapely.get_parts(partner.line.intersection(strand.line)) if p.geom_type == "Point"]
        listed = [
            Point(c.point)
            for c in strand.crossings
            if max(Point(c.point).distance(s.line) for s in (strand, *[o for o in strands if o.key == c.other])) < 0.05
        ]
        assert len(found) == len(listed) > 10
        assert all(min(p.distance(q) for q in listed) < 0.05 for p in found)


# --- parameters -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("pattern", PATTERNS)
def test_too_small_unit_raises_with_suggestion(pattern: str) -> None:
    with pytest.raises(ValueError, match="use unit_mm >= "):
        generate(RomanParams(pattern=pattern, unit_mm=8.0, **SMALL))


@pytest.mark.parametrize("pattern", PATTERNS)
def test_suggested_unit_passes_validation(pattern: str) -> None:
    with pytest.raises(ValueError) as error:
        generate(RomanParams(pattern=pattern, unit_mm=8.0, **SMALL))
    unit = float(str(error.value).split("use unit_mm >= ")[1].split()[0])
    report = validate(rasterize(generate(RomanParams(pattern=pattern, unit_mm=unit, **SMALL)), 300), 300, **SMALL)
    assert report.ok, str(report)


def test_thin_line_raises() -> None:
    with pytest.raises(ValueError, match="line_mm"):
        generate(RomanParams(line_mm=1.0, **SMALL))


def test_meta_reports_effective_params() -> None:
    pattern = generate(RomanParams(pattern="reticulatum", unit_mm=30.0, line_mm=2.0, **SMALL))
    assert pattern.name == "roman"
    assert pattern.meta == {"pattern": "reticulatum", "unit_mm": 30.0, "line_mm": 2.0, "holes": len(pattern.holes)}
