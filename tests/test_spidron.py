import cmath
import math

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.spidron import (
    CLOCKWISE,
    COUNTERCLOCKWISE,
    SHRINK,
    TURN_DEG,
    SpidronParams,
    belts,
    generate,
    hexagon,
    inset,
    nest,
    spidron_triangle,
    triangles,
    widths,
)
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0, "cell_mm": 25.0}
TILINGS = ["hexagonal", "spidron_nest", "triangular_spidron", "swirl_offset"]
CELL = 40.0


def poly(corners) -> ShapelyPolygon:
    return ShapelyPolygon([(z.real, z.imag) for z in corners])


def angles(corners) -> list[float]:
    out = []
    for k in range(3):
        a, b = corners[k - 1] - corners[k], corners[(k + 1) % 3] - corners[k]
        out.append(math.degrees(abs(cmath.phase(b / a))))
    return sorted(out)


def holes_of(tris, p: SpidronParams) -> shapely.Geometry:
    """Union of the triangles shrunk by half their border widths (the holes before rounding)."""
    return shapely.union_all([poly(inset(t.corners, [w / 2 for w in widths(t, p)])) for t in tris])


def assert_exact_tiling(pieces: list[ShapelyPolygon], region: ShapelyPolygon) -> None:
    assert sum(piece.area for piece in pieces) == pytest.approx(region.area, rel=1e-9)
    assert shapely.union_all(pieces).symmetric_difference(region).area < 1e-6 * region.area


def test_belt_triangles_are_30_30_120_and_equilateral() -> None:
    rings = list(belts(0j, hexagon(0j, CELL)))[:4]
    for level, ring in enumerate(rings):
        base = CELL * SHRINK**level
        for tri in ring[:6]:
            assert angles(tri.corners) == pytest.approx([30, 30, 120])
            assert abs(tri.corners[1] - tri.corners[0]) == pytest.approx(base)
        for tri in ring[6:]:
            assert angles(tri.corners) == pytest.approx([60, 60, 60])
            assert abs(tri.corners[1] - tri.corners[0]) == pytest.approx(base * SHRINK)
        assert {t.belt for t in ring} == {level}


def test_semispidron_chains_isosceles_leg_to_equilateral_side() -> None:
    """Each equilateral triangle stands on a leg of an isosceles one and carries the next belt's base."""
    rings = list(belts(0j, hexagon(0j, CELL)))[:2]
    for j in range(6):
        isosceles, equilateral, inner = rings[0][j], rings[0][6 + (j + 1) % 6], rings[1][j]
        shared = poly(isosceles.corners).intersection(poly(equilateral.corners))
        assert shared.length == pytest.approx(CELL * SHRINK)  # a whole leg
        on_base = poly(equilateral.corners).intersection(poly(inner.corners))
        assert on_base.length == pytest.approx(CELL * SHRINK)  # the next isosceles base


@pytest.mark.parametrize("chirality", [CLOCKWISE, COUNTERCLOCKWISE])
@pytest.mark.parametrize("twist", [0.0, 12.5, -20.0])
def test_nest_tiles_hexagon_exactly(chirality: int, twist: float) -> None:
    centre, depth = complex(3, -2), 5
    tris = nest(centre, hexagon(centre, CELL), depth, chirality=chirality, twist_deg=twist)
    assert len(tris) == 12 * depth
    core = hexagon(centre, CELL * SHRINK**depth, 30 + depth * (TURN_DEG + twist))
    assert_exact_tiling([poly(t.corners) for t in tris] + [poly(core)], poly(hexagon(centre, CELL)))


def test_spidron_triangle_tiles_lattice_triangle_exactly() -> None:
    side, depth = 2 * CELL, 4
    lattice = (0j, complex(side, 0), cmath.rect(side, math.pi / 3))
    tris = spidron_triangle(lattice, depth)
    centre = sum(lattice) / 3
    core_side = side / 3 * SHRINK**depth
    core = hexagon(centre, core_side, math.degrees(cmath.phase(lattice[0] + side / 3 - centre)) + depth * TURN_DEG)
    assert_exact_tiling([poly(t.corners) for t in tris] + [poly(core)], poly(lattice))
    corners = [t for t in tris if t.bold == (True, False, True)]
    assert len(corners) == 3
    assert all(angles(t.corners) == pytest.approx([60, 60, 60]) for t in corners)


@pytest.mark.parametrize("tiling", TILINGS)
def test_triangles_tile_inner_area_without_overlap(tiling: str) -> None:
    """Depth-1 triangles never overlap; what they leave uncovered is one nest core per nest."""
    p = SpidronParams(tiling=tiling, depth=1, **SMALL)
    inner = shapely.box(5, 5, 75, 55)
    tris, _ = triangles(p)
    clipped = [poly(t.corners).intersection(inner) for t in tris]
    union = shapely.union_all(clipped)
    assert sum(c.area for c in clipped) == pytest.approx(union.area, rel=1e-9)
    nest_side = p.cell_mm * (2 / 3 if tiling == "triangular_spidron" else 1)
    core_area = 3 * math.sqrt(3) / 2 * (nest_side * SHRINK) ** 2
    rest = inner.difference(union)
    parts = list(getattr(rest, "geoms", [rest]))
    assert parts
    for part in parts:
        if part.area > 1e-6:
            assert part.area <= core_area * (1 + 1e-6)
            if part.buffer(-1e-6).within(inner.buffer(-1e-3)):
                assert part.area == pytest.approx(core_area, rel=1e-6)


def test_counterclockwise_nest_mirrors_clockwise_nest() -> None:
    p = SpidronParams()
    cw = holes_of(nest(0j, hexagon(0j, CELL), 3, chirality=CLOCKWISE), p)
    ccw = holes_of(nest(0j, hexagon(0j, CELL), 3, chirality=COUNTERCLOCKWISE), p)
    mirrored = shapely.affinity.scale(cw, -1, 1, origin=(0, 0))  # mirror line through corners V1, V4
    assert mirrored.symmetric_difference(ccw).area < 1e-6 * ccw.area
    assert cw.symmetric_difference(ccw).area > 0.05 * ccw.area  # the spin is visible


def _nest_holes(tiling: str, offset: complex) -> shapely.Geometry:
    """Holes of the nest at ``offset`` from the centre of a 200 x 260 mm sheet, moved to the origin."""
    w, h = 200.0, 260.0
    pattern = generate(SpidronParams(tiling=tiling, width_mm=w, height_mm=h))
    centre = complex(w / 2, h / 2) + offset
    region = poly(hexagon(centre, CELL)).buffer(-0.01)
    holes = shapely.union_all([ShapelyPolygon(hole) for hole in pattern.holes]).intersection(region)
    return shapely.affinity.translate(holes, -centre.real, -centre.imag)


@pytest.mark.parametrize(("tiling", "mirrored"), [("hexagonal", False), ("spidron_nest", True)])
def test_neighbouring_rows_spin(tiling: str, mirrored: bool) -> None:
    centre_nest = _nest_holes(tiling, 0j)
    next_row = _nest_holes(tiling, complex(CELL * math.sqrt(3) / 2, 1.5 * CELL))
    flipped = shapely.affinity.scale(centre_nest, -1, 1, origin=(0, 0))
    same, mirror = centre_nest.symmetric_difference(next_row).area, flipped.symmetric_difference(next_row).area
    assert (mirror if mirrored else same) < 0.01 * next_row.area
    assert (same if mirrored else mirror) > 0.05 * next_row.area


def test_swirl_twists_nests_away_from_the_centre() -> None:
    assert _nest_holes("swirl_offset", 0j).symmetric_difference(_nest_holes("hexagonal", 0j)).area < 0.01 * _nest_holes(
        "hexagonal", 0j
    ).area
    side = complex(CELL * math.sqrt(3) / 2, 1.5 * CELL)
    flat = _nest_holes("hexagonal", side)
    assert _nest_holes("swirl_offset", side).symmetric_difference(flat).area > 0.1 * flat.area


def test_depth_limits_belts() -> None:
    shallow = generate(SpidronParams(depth=1))
    deep = generate(SpidronParams())
    assert shallow.meta["depth"] == 1
    assert deep.meta["depth"] == 3
    assert len(shallow.holes) < len(deep.holes)


@pytest.mark.parametrize(
    ("overrides", "hint"),
    [
        ({"depth": 5}, "use depth <= 3"),
        ({"cell_mm": 10.0}, "cell_mm >="),
        ({"tiling": "triangular_spidron", "cell_mm": 18.0}, "cell_mm >="),
        ({"cell_mm": 150.0}, "rule 4.4"),
        ({"line_mm": 1.2}, "line_mm >="),
        ({"arm_mm": 1.55}, "arm_mm >="),
        ({"depth": -1}, "depth must be"),
        ({"cell_mm": 0.0}, "cell_mm must be"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], hint: str) -> None:
    with pytest.raises(ValueError, match=hint):
        generate(SpidronParams(**overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(SpidronParams(tiling="spidron_nest", **SMALL))
    assert pattern.name == "spidron"
    assert pattern.meta == {
        "tiling": "spidron_nest",
        "cell_mm": 25.0,
        "line_mm": 1.6,
        "arm_mm": 3.5,
        "depth": 2,
        "holes": len(pattern.holes),
    }


@pytest.mark.parametrize("tiling", TILINGS)
def test_holes_are_separated_by_line_width(tiling: str) -> None:
    p = SpidronParams(tiling=tiling, **SMALL)
    holes = np.array([ShapelyPolygon(h) for h in generate(p).holes])
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=p.line_mm - 1e-3)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("tiling", TILINGS)
def test_small_pattern_passes_validation(tiling: str) -> None:
    p = SpidronParams(tiling=tiling, **SMALL)
    report = validate(rasterize(generate(p), 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("tiling", TILINGS)
def test_full_sheet_passes_validation(tiling: str) -> None:
    p = SpidronParams(tiling=tiling)
    report = validate(rasterize(generate(p), 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)
