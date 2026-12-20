import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
import shapely
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fractal import FractalParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
MID = {"width_mm": 130.0, "height_mm": 130.0}  # inner 120 x 120 mm, centre (65, 65)
KINDS = [
    "carpet",
    "triangle",
    "vicsek",
    "cantor",
    "tsquare",
    "hexaflake",
    "pentaflake",
    "sierpinski_pentagon",
    "koch",
    "koch_lattice",
    "htree",
]
NEW_KINDS = KINDS[3:]


def hole_geoms(params: FractalParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def regular(centre: tuple[float, float], radius: float, sides: int, start_deg: float) -> ShapelyPolygon:
    angles = [math.radians(start_deg + 360 * k / sides) for k in range(sides)]
    return ShapelyPolygon([(centre[0] + radius * math.cos(a), centre[1] + radius * math.sin(a)) for a in angles])


def holes_inside(params: FractalParams, motif: ShapelyPolygon) -> list[ShapelyPolygon]:
    return [hole for hole in hole_geoms(params) if motif.contains(hole.centroid)]


# MID, repeat 1: the hexagon column touching both inner side edges has circumradius 60 mm
CENTRAL_HEXAGON = regular((65, 65), 60, 6, 0)
# MID, repeat 1: the up pentagon spans the inner width (4 a cos 54 = 120 mm), its bounding box centred
PENTAGON_APOTHEM = 120 / (4 * math.sin(math.radians(36)))
PENTAGON_RADIUS = PENTAGON_APOTHEM / math.cos(math.radians(36))
CENTRAL_PENTAGON = regular((65, 65 + (PENTAGON_RADIUS - PENTAGON_APOTHEM) / 2), PENTAGON_RADIUS, 5, -90)


@pytest.mark.parametrize(
    ("kind", "per_motif"),
    [
        ("carpet", lambda d: (8**d - 1) // 7),
        ("vicsek", lambda d: 5**d - 1),
        ("cantor", lambda d: 5 * (4**d - 1) // 3),
        ("tsquare", lambda d: 2 * 3 ** (d - 1) - 1),
    ],
)
@pytest.mark.parametrize("depth", [1, 2])
def test_square_hole_counts_match_recursion(kind: str, per_motif: Callable[[int], int], depth: int) -> None:
    # 80 x 60 sheet, repeat 2: inner 70 x 50 mm holds one row of two 35 x 50 mm motifs
    pattern = generate(FractalParams(**SMALL, kind=kind, repeat=2, depth=depth))
    assert len(pattern.holes) == 2 * per_motif(depth)


@pytest.mark.parametrize("repeat", [1, 3])
def test_triangle_hole_counts_match_recursion(repeat: int) -> None:
    pattern = generate(FractalParams(kind="triangle", repeat=repeat))
    depth, per_tile = pattern.meta["depth"], (3 ** pattern.meta["depth"] - 1) // 2
    rows = 1 if repeat == 1 else 3  # rows of height closest to the equilateral one
    # each row: 2 * repeat - 1 whole triangles plus two clipped halves, which keep their intact holes
    # and may lose the one hole per level split by the inner edge
    full = rows * 2 * repeat * per_tile
    assert full - rows * depth <= len(pattern.holes) <= full + rows * depth


@pytest.mark.parametrize(
    ("kind", "motif", "per_motif"),
    [
        ("hexaflake", CENTRAL_HEXAGON, lambda d: 2 * (7**d - 1)),  # 12 triangles per kept hexagon, 7 kept
        ("pentaflake", CENTRAL_PENTAGON, lambda d: 6**d - 1),  # 5 notches per kept pentagon, 6 kept
        ("sierpinski_pentagon", CENTRAL_PENTAGON, lambda d: 6 * (5**d - 1) // 4),  # 5 notches + centre, 5 kept
    ],
)
@pytest.mark.parametrize("depth", [1, 2])
def test_flake_hole_counts_match_recursion(
    kind: str, motif: ShapelyPolygon, per_motif: Callable[[int], int], depth: int
) -> None:
    params = FractalParams(**MID, kind=kind, repeat=1, depth=depth)
    assert len(holes_inside(params, motif)) == per_motif(depth)


@pytest.mark.parametrize("kind", KINDS)
def test_holes_are_separated_by_line_width(kind: str) -> None:
    params = FractalParams(**SMALL, kind=kind)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize(
    ("kind", "sheet"),
    [(kind, MID if kind in ("hexaflake", "pentaflake", "sierpinski_pentagon") else SMALL) for kind in KINDS],
)
def test_auto_depth_is_deepest_printable(kind: str, sheet: dict[str, float]) -> None:
    params = FractalParams(**sheet, kind=kind, repeat=1)
    depth = generate(params).meta["depth"]
    assert depth >= 2
    assert generate(FractalParams(**sheet, kind=kind, repeat=1, depth=depth)).holes == generate(params).holes
    with pytest.raises(ValueError, match=f"depth <= {depth}"):
        generate(FractalParams(**sheet, kind=kind, repeat=1, depth=depth + 1))


@pytest.mark.parametrize("kind", KINDS)
def test_default_repeat_tiles_the_full_sheet(kind: str) -> None:
    # contest rule: a repeating pattern, not one isolated centred motif
    meta = generate(FractalParams(kind=kind)).meta
    assert meta["repeat"] >= 2
    assert meta["depth"] >= 2


def test_auto_repeat_shrinks_to_hold_the_requested_depth() -> None:
    # full sheet, carpet: three 81 mm motifs per row hold two levels, two 122 mm motifs hold three
    assert generate(FractalParams(depth=2)).meta["repeat"] == 3
    assert generate(FractalParams(depth=3)).meta["repeat"] == 2


def test_carpet_holes_shrink_by_three_per_level() -> None:
    params = FractalParams(**SMALL, repeat=1, depth=2)
    areas = np.sort(shapely.area(hole_geoms(params)))[::-1]
    big, small = areas[0], areas[1:]
    # inner 70 x 50 mm: centre cell 70/3 x 50/3, level-2 cells 70/9 x 50/9, each inset by line/2 per side
    assert big == pytest.approx((70 / 3 - 1.8) * (50 / 3 - 1.8), rel=0.01)
    assert small == pytest.approx(np.full(8, (70 / 9 - 1.8) * (50 / 9 - 1.8)), rel=0.04)  # minus rounded corners


def test_cantor_removes_the_cross_ninths() -> None:
    holes = hole_geoms(FractalParams(**SMALL, kind="cantor", repeat=1, depth=1))
    centroids = sorted((round(h.centroid.x, 2), round(h.centroid.y, 2)) for h in holes)
    # inner 70 x 50 mm from (5, 5): ninth centres at x 5 + 70 (2i + 1) / 6, y 5 + 50 (2j + 1) / 6
    xs = [round(5 + 70 * (2 * i + 1) / 6, 2) for i in range(3)]
    ys = [round(5 + 50 * (2 * j + 1) / 6, 2) for j in range(3)]
    assert centroids == sorted([(xs[1], ys[0]), (xs[0], ys[1]), (xs[1], ys[1]), (xs[2], ys[1]), (xs[1], ys[2])])


def test_tsquare_children_are_l_shapes_centred_on_the_first_square_corners() -> None:
    holes = sorted(hole_geoms(FractalParams(**SMALL, kind="tsquare", repeat=1, depth=2)), key=lambda h: -h.area)
    first, children = holes[0], holes[1:]
    # first square: the centred half of the inner 70 x 50 mm, inset by line/2
    assert first.bounds == pytest.approx((23.4, 18.4, 56.6, 41.6))
    centres = sorted(((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in (c.bounds for c in children))
    expected = [(22.5, 17.5), (22.5, 42.5), (57.5, 17.5), (57.5, 42.5)]
    np.testing.assert_allclose(centres, expected, atol=1e-6)
    for child in children:  # the quarter inside the first square is left out
        x0, y0, x1, y1 = child.bounds
        assert child.area < 0.8 * (x1 - x0) * (y1 - y0)


def test_hexaflake_triangles_are_congruent() -> None:
    holes = holes_inside(FractalParams(**MID, kind="hexaflake", repeat=1, depth=1), CENTRAL_HEXAGON)
    # equilateral triangles of a third of the 60 mm side: inradius 20 / (2 sqrt 3) minus line/2
    side = (20 / (2 * math.sqrt(3)) - 0.9) * 2 * math.sqrt(3)
    assert [h.area for h in holes] == pytest.approx([math.sqrt(3) / 4 * side**2] * 12, rel=0.02)  # minus fillets


def test_pentaflake_notches_are_fivefold_symmetric() -> None:
    holes = holes_inside(FractalParams(**MID, kind="pentaflake", repeat=1, depth=1), CENTRAL_PENTAGON)
    centre = CENTRAL_PENTAGON.centroid
    assert [h.area for h in holes] == pytest.approx([holes[0].area] * 5, rel=1e-3)
    distances = [h.centroid.distance(centre) for h in holes]
    assert distances == pytest.approx([distances[0]] * 5, rel=1e-3)
    # notches sit on the edges: farther out than the inverted centre pentagon (circumradius r * R)
    assert distances[0] > (3 - math.sqrt(5)) / 2 * PENTAGON_RADIUS


def test_sierpinski_pentagon_removes_the_inverted_centre() -> None:
    holes = holes_inside(FractalParams(**MID, kind="sierpinski_pentagon", repeat=1, depth=1), CENTRAL_PENTAGON)
    centre = max(holes, key=lambda h: h.area)
    apothem = (3 - math.sqrt(5)) / 2 * PENTAGON_APOTHEM - 0.9  # inset by line/2
    assert centre.area == pytest.approx(5 * apothem**2 * math.tan(math.radians(36)), rel=0.02)
    assert centre.centroid.distance(CENTRAL_PENTAGON.centroid) < 0.5


def test_koch_snowflake_grows_by_the_koch_area_ratio() -> None:
    def central(depth: int) -> ShapelyPolygon:
        return max(hole_geoms(FractalParams(**MID, kind="koch", repeat=1, depth=depth)), key=lambda h: h.area)

    # snowflake area after n levels: A0 (1 + 1/3 sum (4/9)^k); bumps point outwards so it grows
    assert central(2).area / central(1).area == pytest.approx((1 + 1 / 3 + 4 / 27) / (1 + 1 / 3), rel=0.03)
    assert central(2).centroid.distance(central(1).centroid) < TOL


KOCH_PITCH = 60.0  # MID, repeat 2: two snowflakes per 120 mm row, one centred on (65, 65)
KOCH_TIP = Point(65 + KOCH_PITCH / 2, 65)  # where that snowflake touches its right neighbour
KOCH_GAP = Point(65 + KOCH_PITCH / 2, 65 + KOCH_PITCH / (2 * math.sqrt(3)))  # centre of the gap below that tip


def hole_at(params: FractalParams, point: Point) -> ShapelyPolygon | None:
    return next((hole for hole in hole_geoms(params) if hole.contains(point)), None)


def test_koch_lattice_cuts_the_gaps_the_koch_tiling_keeps_black() -> None:
    plain = FractalParams(**MID, kind="koch", repeat=2)
    lattice = FractalParams(**MID, kind="koch_lattice", repeat=2, depth=1)
    assert hole_at(plain, Point(65, 65)) is not None
    assert hole_at(plain, KOCH_GAP) is None
    flake, gap = hole_at(lattice, Point(65, 65)), hole_at(lattice, KOCH_GAP)
    assert flake is not None and gap is not None
    assert hole_at(lattice, KOCH_TIP) is None  # the outlines cross in material where the snowflakes touch
    # the black between a snowflake and a gap is the outline stroke
    assert flake.distance(gap) == pytest.approx(lattice.line_mm, abs=TOL)
    # depth 1: hexagram snowflakes around regular hexagon gaps of half their area and perimeter
    assert gap.centroid.distance(KOCH_GAP) < TOL
    assert gap.area == pytest.approx(flake.area / 2, rel=0.01)


@pytest.mark.parametrize("sheet", [{}, {"width_mm": 300.0, "height_mm": 300.0}])
def test_koch_lattice_passes_raster_and_vector_validation(sheet: dict[str, float]) -> None:
    # five small depth 2 snowflakes per row: 60 degree tips poke into the gaps and must stay a full line wide,
    # and the open bumps are only rounded at their tips
    params = FractalParams(**sheet, kind="koch_lattice")
    pattern = generate(params)
    assert (pattern.meta["repeat"], pattern.meta["depth"]) == (5, 2)
    report = validate(rasterize(pattern, 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize(
    ("sheet", "line_mm", "corner_mm", "depth", "repeat"),
    [
        ({}, 1.5, 0.0, 2, 6),
        ({}, 3.5, 1.5, 2, 2),
        ({"width_mm": 300.0, "height_mm": 300.0}, 1.5, 1.5, 3, 2),
    ],
)
def test_densest_koch_lattice_allowed_is_valid(
    sheet: dict[str, float], line_mm: float, corner_mm: float, depth: int, repeat: int
) -> None:
    # the open-bump depth bound admits smaller snowflakes than a closed cell would; its densest case must still pass
    params = FractalParams(**sheet, kind="koch_lattice", line_mm=line_mm, corner_mm=corner_mm, depth=depth)
    pattern = generate(replace(params, repeat=repeat))
    report = validate(rasterize(pattern, 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
    with pytest.raises(ValueError, match="too deep"):
        generate(replace(params, repeat=repeat + 1))


def test_too_thin_lattice_raises() -> None:
    # full sheet, one hexagram snowflake per row: 1.8 mm outlines leave about 3 % material, under the 5 % minimum
    with pytest.raises(ValueError, match="larger repeat"):
        generate(FractalParams(kind="koch_lattice", repeat=1, depth=1))


@pytest.mark.parametrize(("repeat", "depth", "regions"), [(1, 1, 2), (1, 2, 4), (2, 1, 2), (2, 2, 5)])
def test_htree_anchors_split_the_white_into_regions(repeat: int, depth: int, regions: int) -> None:
    # the corner leaf bars run to the frame (or meet the neighbour's): with one H they cut the area in two,
    # deeper trees hang from four anchors; neighbouring trees add the region between them
    assert len(generate(FractalParams(**SMALL, kind="htree", repeat=repeat, depth=depth)).holes) == regions


def test_htree_level_adds_four_half_size_hs() -> None:
    def material(depth: int) -> float:
        holes = hole_geoms(FractalParams(**SMALL, kind="htree", repeat=1, depth=depth))
        return 70 * 50 - shapely.area(holes).sum()

    # inner 70 x 50 mm: level 2 adds four H's with 17.5 mm bars and 12.5 mm legs; the anchors keep their length
    assert material(2) - material(1) == pytest.approx(4 * (17.5 + 2 * 12.5) * 1.8, rel=0.1)


@pytest.mark.parametrize(
    "overrides",
    [{"line_mm": 1.0}, {"corner_mm": -0.5}, {"repeat": -1}, {"repeat": 30}, {"depth": -1}, {"depth": 5}],
)
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate(FractalParams(**SMALL, **overrides))


def test_too_few_holes_raise() -> None:
    # hexaflake repeat 2 on 80 x 60: one level of 6.7 mm triangles shrinks to specks, under 5 % white
    with pytest.raises(ValueError, match="smaller repeat"):
        generate(FractalParams(**SMALL, kind="hexaflake", repeat=2))


def test_meta_reports_effective_params() -> None:
    pattern = generate(FractalParams(**SMALL, kind="vicsek"))
    assert pattern.name == "fractal"
    assert pattern.meta == {
        "kind": "vicsek",
        "depth": 2,
        "repeat": 2,  # auto: three motifs per row would hold only one level
        "line_mm": 1.8,
        "corner_mm": 0.6,
        "holes": len(pattern.holes),
    }


def test_default_pattern_passes_validation() -> None:
    params = FractalParams()
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)


@pytest.mark.parametrize("kind", ["triangle", "vicsek", *NEW_KINDS])
def test_kind_passes_validation(kind: str) -> None:
    params = FractalParams(**SMALL, kind=kind)
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)
