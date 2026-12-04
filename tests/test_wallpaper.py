import math
import typing

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate
from decor_plate.wallpaper import Group, WallpaperParams, generate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
GROUPS: tuple[str, ...] = typing.get_args(Group)
CELL = WallpaperParams().cell_mm
WINDOW_MM = 35.0
"""Radius of the central window compared under a symmetry; far from the clipped sheet edge."""

Iso = tuple[float, float, float, float, float, float]
"""Linear part ``(a, b, d, e)`` about the lattice origin, then a translation ``(tx, ty)``."""


def rot(deg: float) -> Iso:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c, -s, s, c, 0.0, 0.0)


def mirror(deg: float, tx: float = 0.0, ty: float = 0.0) -> Iso:
    """Reflection in the line through the origin at ``deg``, then a shift (a glide if along the line)."""
    c, s = math.cos(math.radians(2 * deg)), math.sin(math.radians(2 * deg))
    return (c, s, s, -c, tx, ty)


def shift(tx: float, ty: float) -> Iso:
    return (1.0, 0.0, 0.0, 1.0, tx, ty)


MX = mirror(90)  # x -> -x
MY = mirror(0)  # y -> -y
H = CELL / 2

# group -> (isometries that must map the pattern onto itself, isometries that must not)
SYMMETRIES: dict[str, tuple[list[Iso], list[Iso]]] = {
    "p1": ([shift(CELL, 0)], [rot(180)]),
    "p2": ([rot(180)], [MX]),
    "pm": ([MX], [rot(180)]),
    "pg": ([mirror(90, 0, H)], [MX]),
    "cm": ([MX, shift(H, H)], [MY]),
    "pmm": ([MX, MY], [rot(90)]),
    "pmg": ([rot(180), mirror(90, H, 0)], [MX, MY]),
    "pgg": ([rot(180), mirror(0, H, H)], [MX]),
    "cmm": ([MX, MY, shift(H, H)], [rot(90)]),
    "p4": ([rot(90)], [MX]),
    "p4m": ([rot(90), MX, mirror(45)], [shift(H, 0)]),
    "p4g": ([rot(90), mirror(-45, H, H)], [MX]),
    "p3": ([rot(120), shift(-H, CELL * math.sqrt(3) / 2)], [rot(180)]),
    "p3m1": ([rot(120), MX], [MY]),
    "p31m": ([rot(120), MY], [MX]),
    "p6": ([rot(60)], [MX]),
    "p6m": ([rot(60), MX, MY], [shift(H, 0)]),
}


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def origin(params: WallpaperParams) -> tuple[float, float]:
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    return (x0 + x1) / 2, (y0 + y1) / 2


def apply(geom: ShapelyPolygon, iso: Iso, centre: tuple[float, float]) -> ShapelyPolygon:
    a, b, d, e, tx, ty = iso
    cx, cy = centre
    return affinity.affine_transform(geom, [a, b, d, e, cx + tx - a * cx - b * cy, cy + ty - d * cx - e * cy])


def mismatch(union: ShapelyPolygon, iso: Iso, centre: tuple[float, float]) -> float:
    """Symmetric difference of the holes and their image inside the central window, relative to the hole area."""
    window = Point(centre).buffer(WINDOW_MM)
    here = union.intersection(window)
    there = apply(union, iso, centre).intersection(window)
    return here.symmetric_difference(there).area / here.area


@pytest.fixture(scope="module", params=GROUPS)
def full_sheet(request: pytest.FixtureRequest) -> tuple[WallpaperParams, np.ndarray]:
    params = WallpaperParams(group=request.param)
    return params, hole_geoms(generate(params))


def test_group_symmetries_hold_and_extra_ones_do_not(full_sheet: tuple[WallpaperParams, np.ndarray]) -> None:
    params, holes = full_sheet
    union = shapely.union_all(holes)
    centre = origin(params)
    holds, breaks = SYMMETRIES[params.group]
    for iso in holds:
        assert mismatch(union, iso, centre) < 0.01, iso
    for iso in breaks:
        assert mismatch(union, iso, centre) > 0.1, iso


def test_holes_are_simple_inside_inner_area_and_line_apart(full_sheet: tuple[WallpaperParams, np.ndarray]) -> None:
    params, holes = full_sheet
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert shapely.covers(inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("group", GROUPS)
def test_pattern_validates(group: str) -> None:
    params = WallpaperParams(group=group, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


def test_default_validates_on_full_sheet() -> None:
    report = validate(rasterize(generate(WallpaperParams()), 150), 150)
    assert report.ok, str(report)


def test_seed_is_deterministic_and_changes_motif() -> None:
    assert generate(WallpaperParams(**SMALL)).holes == generate(WallpaperParams(**SMALL)).holes
    assert generate(WallpaperParams(**SMALL, seed=1)).holes != generate(WallpaperParams(**SMALL)).holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"motif_points": 2}, "motif_points >= 3"),
        ({"group": "p6m", "cell_mm": 15.0}, "cell_mm >= "),
        ({"group": "p7"}, "unknown group"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(WallpaperParams(**{**SMALL, **override}))


def test_default_meta() -> None:
    pattern = generate(WallpaperParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "wallpaper")
    assert pattern.meta == {"group": "p4m", "cell_mm": 30.0, "line_mm": 2.0, "motif_points": 7, "seed": 0}
