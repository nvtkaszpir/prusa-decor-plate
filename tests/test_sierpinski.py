import math
from dataclasses import replace
from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from scipy import ndimage
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.sierpinski import Relative, SierpinskiParams, generate
from decor_plate.spec import Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SQUARE = {"width_mm": 130.0, "height_mm": 130.0, "repeat": 1}  # one 120 x 120 mm motif centred on (65, 65)
RELATIVES: tuple[Relative, ...] = get_args(Relative)
BOX_CODES = {"box_relative_a": "214", "box_relative_b": "184", "box_relative_c": "748"}

# One row of unstretched tiles 100 mm wide: the up tile B (5, base), C (105, base), apex A (55, 5) is whole.
SQRT3 = math.sqrt(3)
EQUILATERAL_SHEET = {"width_mm": 110.0, "height_mm": 10 + 50 * SQRT3, "repeat": 1}
EQUILATERAL_BASE = 5 + 50 * SQRT3
UP_EQUILATERAL = ShapelyPolygon([(5, EQUILATERAL_BASE), (105, EQUILATERAL_BASE), (55, 5)])
TAN65 = math.tan(math.radians(65))
PEDAL_SHEET = {"width_mm": 110.0, "height_mm": 10 + 50 * TAN65, "repeat": 1}  # the 65-50-65 triangle
PEDAL_BASE = 5 + 50 * TAN65
UP_PEDAL = ShapelyPolygon([(5, PEDAL_BASE), (105, PEDAL_BASE), (55, 5)])


@cache
def cached(params: SierpinskiParams) -> Pattern:
    return generate(params)


def hole_geoms(pattern: Pattern) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in pattern.holes]


def holes_in(pattern: Pattern, tile: ShapelyPolygon) -> list[ShapelyPolygon]:
    return [h for h in hole_geoms(pattern) if tile.contains(h.centroid)]


def incircle(hole: ShapelyPolygon) -> tuple[tuple[float, float], float]:
    """Centre and radius of the largest disc inside ``hole``."""
    line = shapely.maximum_inscribed_circle(hole, 0.01)
    return line.coords[0], line.length


def white(pattern: Pattern) -> shapely.Geometry:
    return shapely.union_all(hole_geoms(pattern))


def by_mm(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """``points`` ordered by their position rounded to the nearest mm (robust to sub-mm noise)."""
    return sorted(points, key=lambda p: (round(p[0]), round(p[1])))


def mul(m: tuple[int, ...], n: tuple[int, ...]) -> tuple[int, ...]:
    a, b, c, d = m
    p, q, r, s = n
    return (a * p + b * r, a * q + b * s, c * p + d * r, c * q + d * s)


# Riddle's square symmetries from his generators: T2 a quarter turn, T5 the flip y -> -y.
I2, T2, T5 = (1, 0, 0, 1), (0, -1, 1, 0), (1, 0, 0, -1)
T3 = mul(T2, T2)
T4 = mul(T3, T2)
D4 = {"1": I2, "2": T2, "3": T3, "4": T4, "5": T5, "6": mul(T3, T5), "7": mul(T2, T5), "8": mul(T4, T5)}


QUADRANTS = ((1, 1), (-1, 1), (-1, -1), (1, -1))
"""Quadrant directions in a square's own frame: the removed top-right, then top-left, bottom-left, bottom-right."""


def box_removed(code: str, depth: int) -> np.ndarray:
    """Removed cells of Sierpinski relative ``code`` on the ``2^depth`` grid, ``[row from the bottom, column]``."""
    n = 2**depth
    grid = np.zeros((n, n), dtype=bool)
    squares = [(n / 2, n / 2, float(n), I2)]  # centre, side, orientation
    for _ in range(depth):
        children = []
        for cx, cy, s, m in squares:
            q = s / 4
            centres = [(cx + (m[0] * lx + m[1] * ly) * q, cy + (m[2] * lx + m[3] * ly) * q) for lx, ly in QUADRANTS]
            (x, y), kept = centres[0], centres[1:]
            grid[round(y - q) : round(y + q), round(x - q) : round(x + q)] = True
            children += [(kx, ky, s / 2, mul(m, D4[k])) for (kx, ky), k in zip(kept, code)]
        squares = children
    return grid


# Riddle's squares 1-9 of the diamond, bottom to top and left to right; u runs up-right, v up-left.
NINE = sorted(((u, v) for u in range(3) for v in range(3)), key=lambda c: (c[0] + c[1], c[0]))


def carpet_removed(code: str, depth: int) -> np.ndarray:
    """Removed cells of carpet relative ``code`` on the ``3^depth`` grid of the diamond, ``[u, v]``."""
    n = 3**depth
    grid = np.zeros((n, n), dtype=bool)
    squares = [(0, 0, n, 0)]  # corner, size, quarter turns
    for _ in range(depth):
        children = []
        for u0, v0, s, turns in squares:
            t = s // 3
            for (du, dv), c in zip(NINE, code):
                x, y = du - 1, dv - 1
                for _ in range(turns):
                    x, y = -y, x
                u, v = u0 + (x + 1) * t, v0 + (y + 1) * t
                if c == "x":
                    grid[u : u + t, v : v + t] = True
                else:
                    children.append((u, v, t, (turns + int(c) - 1) % 4))
        squares = children
    return grid


@pytest.mark.parametrize("relative", RELATIVES)
def test_relative_validates_on_a_small_sheet(relative: Relative) -> None:
    pattern = cached(SierpinskiParams(relative=relative, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    report = validate(rasterize(generate(SierpinskiParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("relative", RELATIVES)
def test_holes_are_simple_and_a_line_apart(relative: Relative) -> None:
    params = SierpinskiParams(relative=relative, **SMALL)
    holes = np.array(hole_geoms(cached(params)))
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("relative", RELATIVES)
def test_auto_depth_is_deepest_printable(relative: Relative) -> None:
    params = SierpinskiParams(relative=relative, **SMALL)
    depth = cached(params).meta["depth"]
    assert depth >= 1
    assert generate(replace(params, depth=depth)).holes == cached(params).holes
    with pytest.raises(ValueError, match=f"depth <= {depth}"):
        generate(replace(params, depth=depth + 1))


@pytest.mark.parametrize("relative", list(BOX_CODES))
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_box_relative_cuts_the_turned_quadrants(relative: str, depth: int) -> None:
    pattern = generate(SierpinskiParams(relative=relative, depth=depth, **SQUARE))  # type: ignore[arg-type]
    removed = box_removed(BOX_CODES[relative], depth)
    n, cell = 2**depth, 120 / 2**depth
    rows, cols = np.indices((n, n))
    centres = shapely.points(5 + (cols + 0.5) * cell, 5 + (n - rows - 0.5) * cell)
    assert np.array_equal(shapely.contains(white(pattern), centres), removed)
    assert len(pattern.holes) == ndimage.label(removed)[1]  # quadrants sharing an edge make one hole
    assert pattern.meta["cells"] == (3**depth - 1) // 2


@pytest.mark.parametrize("depth", [1, 2])
def test_carpet_relative_cuts_the_flower_squares(depth: int) -> None:
    # the whole diamond of the 120 mm motif has its corners at the inner edge midpoints
    pattern = generate(SierpinskiParams(relative="carpet_relative", depth=depth, **SQUARE))
    removed = carpet_removed("142214xx1", depth)
    n = 3**depth
    us, vs = (np.indices((n, n)) + 0.5) / n
    centres = shapely.points(65 + (us - vs) * 60, 125 - (us + vs) * 60)
    assert np.array_equal(shapely.contains(white(pattern), centres), removed)


def test_divide_nine_cuts_the_bottom_and_inverted_middle_triangles() -> None:
    # the bottom motif maps (u, v) to (5 + 120 u, 125 - 120 v); f2 and f8 share the apex (65, 105)
    pattern = generate(SierpinskiParams(relative="divide_nine", depth=1, **SQUARE))
    inradius = 40 * (math.sqrt(2) - 1) / 2
    bottom = [(65, 125 - inradius), (65, 85 + inradius)]
    expected = [
        (65 + r * (x - 65) - s * (y - 65), 65 + s * (x - 65) + r * (y - 65))
        for r, s in ((1, 0), (0, 1), (-1, 0), (0, -1))
        for x, y in bottom
    ]
    centres = [incircle(h)[0] for h in hole_geoms(pattern)]
    assert len(centres) == 8
    assert np.allclose(by_mm(centres), by_mm(expected), atol=0.2)


@pytest.mark.parametrize("depth", [1, 2])
def test_divide_nine_square_motif_has_the_square_symmetry(depth: int) -> None:
    pattern = generate(SierpinskiParams(relative="divide_nine", depth=depth, **SQUARE))
    area = white(pattern)
    for image in (affinity.scale(area, -1, 1, origin=(65, 65)), affinity.rotate(area, 90, origin=(65, 65))):
        assert area.symmetric_difference(image).area < 0.01 * area.area
    assert pattern.meta["cells"] == 4 * 2 * (7**depth - 1) // 6


def test_pedal_cuts_the_triangle_of_the_altitude_feet() -> None:
    # the pedal triangle's incentre is the orthocentre, (BC / 2)^2 / height above the base, and its
    # inradius is 2 R cos A cos B cos C with circumradius R = BC / (2 sin A)
    pattern = generate(SierpinskiParams(relative="pedal", depth=1, **PEDAL_SHEET))
    holes = holes_in(pattern, UP_PEDAL)
    assert len(holes) == 1
    centre, radius = incircle(holes[0])
    assert centre == pytest.approx((55, PEDAL_BASE - 50**2 / (50 * TAN65)), abs=0.2)
    a, b = math.radians(50), math.radians(65)
    inradius = 2 * 100 / (2 * math.sin(a)) * math.cos(a) * math.cos(b) ** 2
    assert radius == pytest.approx(inradius - 0.9, abs=0.2)

def test_pedal_tiles_stop_at_their_own_printable_level() -> None:
    # the corner tiles shrink by cos 50 (apex) and cos 65: the small ones stop levels before the large
    params = SierpinskiParams(relative="pedal", **PEDAL_SHEET)
    pattern = generate(params)
    depth = pattern.meta["depth"]
    count = len(holes_in(pattern, UP_PEDAL))
    capped = len(holes_in(generate(replace(params, depth=depth - 1)), UP_PEDAL))
    assert depth >= 3
    assert capped < count < (3**depth - 1) // 2


@pytest.mark.parametrize(("depth", "count"), [(1, 1), (2, 4), (3, 13)])
def test_fat_gasket_cuts_one_small_central_triangle_per_tile(depth: int, count: int) -> None:
    w3 = max(r.real for r in np.roots([1, 1, 1, -1]) if abs(r.imag) < 1e-9)  # x^3 + x^2 + x = 1
    pattern = generate(SierpinskiParams(relative="fat_gasket", depth=depth, **EQUILATERAL_SHEET))
    holes = holes_in(pattern, UP_EQUILATERAL)
    assert len(holes) == count
    centre, radius = incircle(max(holes, key=lambda h: h.area))
    assert centre == pytest.approx((55, 5 + 100 / SQRT3), abs=0.2)  # the tile's centroid
    assert radius == pytest.approx((2 - 3 * w3) * 100 / (2 * SQRT3) - 0.9, abs=0.2)


def test_triangle_213_turns_the_quarters_by_120_0_and_240_degrees() -> None:
    # depth 2: the top quarter, then each kept quarter's own "top": the left one turned 120 degrees
    # puts it at the bottom-left corner, the right one turned 240 at the bottom-right corner, and
    # the upside-down middle one at the midpoint of the base
    pattern = generate(SierpinskiParams(relative="triangle_213", depth=2, **EQUILATERAL_SHEET))
    small = 25 / SQRT3 / 2  # inradius of the 25 mm triangles
    expected = [
        (55, 5 + 50 / SQRT3),  # the top quarter's centre
        (17.5, EQUILATERAL_BASE - small),
        (92.5, EQUILATERAL_BASE - small),
        (55, EQUILATERAL_BASE - 2 * small),  # upside down: its centre is two inradii above the base
    ]
    centres = [incircle(h)[0] for h in holes_in(pattern, UP_EQUILATERAL)]
    assert np.allclose(by_mm(centres), by_mm(expected), atol=0.2)


@pytest.mark.parametrize("relative", RELATIVES)
def test_generation_is_deterministic(relative: Relative) -> None:
    params = SierpinskiParams(relative=relative, **SMALL)
    assert generate(params).holes == cached(params).holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "use line_mm >= 1.5"),
        ({"repeat": 0}, "repeat must be >= 1"),
        ({"repeat": 500}, "use repeat <="),
        ({"relative": "divide_nine", "repeat": 3}, "use a smaller repeat"),
        ({"depth": -1}, "depth must be >= 0"),
        ({"depth": 9}, "use depth <="),
        ({"relative": "fat_gasket", "repeat": 4}, "holes cut only"),
        ({"relative": "koch"}, "unknown relative"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(SierpinskiParams(**{**SMALL, **override}))  # type: ignore[arg-type]


def test_meta_reports_effective_params() -> None:
    pattern = cached(SierpinskiParams(relative="box_relative_a", **SMALL))
    assert pattern.name == "sierpinski"
    assert pattern.meta == {
        "relative": "box_relative_a",
        "depth": 3,
        "repeat": 2,
        "line_mm": 1.8,
        "cells": 2 * 13,
        "holes": len(pattern.holes),
    }
