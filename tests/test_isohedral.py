import math
import re
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely import box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds
from decor_plate.isohedral import (
    TYPES,
    IhType,
    IsohedralParams,
    apply,
    edge_isometries,
    generate,
    placements,
    prototile,
    tiles,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
IH_TYPES = list(get_args(IhType))
WINDOW = box(3.0, 7.0, 71.0, 52.0)

ORIENTATIONS = {"p2": (2, 0), "p3": (3, 0), "pg": (2, 1), "pgg": (4, 2)}
"""Wallpaper group -> (tile orientations, mirrored ones among them) for a tiling by asymmetric tiles."""


def edge_code(g: np.ndarray) -> str:
    """Heesch letter of the isometry joining a tile to its neighbour, read off its linear part."""
    m = g[:, :2]
    if np.linalg.det(m) < 0:
        return "G"
    turn = round(math.degrees(math.atan2(m[1, 0], m[0, 0]))) % 360
    return {0: "T", 180: "C", 120: "C3", 240: "C3"}[turn]


def shares_edge(tile: ShapelyPolygon, other: ShapelyPolygon, tile_mm: float) -> bool:
    """Neighbours share a whole deformed edge, not just touch at points, and do not overlap."""
    shared = tile.boundary.intersection(other.boundary.buffer(TOL))
    return shared.length > 0.25 * tile_mm and tile.intersection(other).area < TOL


@pytest.mark.parametrize("ih_type", IH_TYPES)
def test_tiles_cover_window_exactly(ih_type: str) -> None:
    params = IsohedralParams(**SMALL, ih_type=ih_type, tile_mm=12.0, seed=3)
    tile, amplitude = prototile(params)
    assert amplitude > 0
    cells = tiles(params, tile, WINDOW)
    # no gaps: the union fills the window; no overlaps: the areas add up to it as well
    assert shapely.union_all(cells).area == pytest.approx(WINDOW.area, rel=1e-9)
    assert shapely.area(cells).sum() == pytest.approx(WINDOW.area, rel=1e-9)


@pytest.mark.parametrize("ih_type", IH_TYPES)
def test_edge_isometries_follow_the_heesch_code(ih_type: str) -> None:
    params = IsohedralParams(ih_type=ih_type, seed=5)
    tile, _ = prototile(params)
    maps = edge_isometries(params)
    # the neighbour across each edge is a copy fitting along that whole deformed edge
    for g in maps:
        assert shares_edge(tile, ShapelyPolygon(apply(g, np.asarray(tile.exterior.coords))), params.tile_mm)
    assert "".join(edge_code(g) for g in maps) == re.sub(r"G\d", "G", TYPES[ih_type].heesch)


@pytest.mark.parametrize("ih_type", IH_TYPES)
def test_copies_are_congruent_in_the_group_orientations(ih_type: str) -> None:
    params = IsohedralParams(ih_type=ih_type, seed=1)
    tile, _ = prototile(params)
    window = box(40.0, 40.0, 200.0, 200.0)
    linear = np.array([g[:, :2] for g in placements(params, tile, window)])
    assert np.allclose(np.einsum("nji,njk->nik", linear, linear), np.eye(2))  # isometries only
    orientations = {tuple(np.round(m, 6).ravel()) for m in linear}
    mirrored = sum(np.linalg.det(np.reshape(m, (2, 2))) < 0 for m in orientations)
    assert (len(orientations), mirrored) == ORIENTATIONS[TYPES[ih_type].group]


@pytest.mark.parametrize("ih_type", IH_TYPES)
def test_no_quarter_or_sixth_turns(ih_type: str) -> None:
    # four or six identical arms around a centre would read as a pinwheel; every turn is 0, 120 or 180 degrees
    params = IsohedralParams(ih_type=ih_type)
    tile, _ = prototile(params)
    for g in placements(params, tile, box(20.0, 20.0, 230.0, 230.0)):
        turn = round(math.degrees(math.atan2(g[1, 0], g[0, 0]))) % 360
        assert np.linalg.det(g[:, :2]) < 0 or turn in (0, 120, 180, 240)


@pytest.mark.parametrize("ih_type", IH_TYPES)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("amplitude", [0.22, 0.4])
def test_prototile_is_simple_and_keeps_area(ih_type: str, seed: int, amplitude: float) -> None:
    params = IsohedralParams(ih_type=ih_type, seed=seed, amplitude=amplitude)
    tile, effective = prototile(params)
    assert tile.is_valid and tile.exterior.is_simple
    assert 0 < effective <= amplitude
    # every bulge on one edge is a dent on its partner edge (or the other half of a C edge)
    assert tile.area == pytest.approx(params.tile_mm**2, rel=1e-9)


def test_default_tile_is_deformed() -> None:
    params = IsohedralParams()
    tile, effective = prototile(params)
    assert effective == params.amplitude
    regular, _ = prototile(IsohedralParams(amplitude=0.0))
    assert tile.symmetric_difference(regular).area > 0.1 * regular.area


@pytest.mark.parametrize("ih_type", IH_TYPES)
def test_holes_are_separated(ih_type: str) -> None:
    params = IsohedralParams(**SMALL, ih_type=ih_type, tile_mm=14.0)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert len(holes) >= 12
    assert shapely.is_valid(holes).all()
    # clipped cells (inset from the frame by half a line) may split into pieces kept min_feature apart;
    # holes of whole cells keep the full line between them
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    inner = shapely.buffer(box(*inner_bounds(params.width_mm, params.height_mm, params.frame_mm)), -params.line_mm)
    whole = holes[shapely.contains_properly(inner, holes)]
    assert len(whole) >= 6
    left, right = shapely.STRtree(whole).query(whole, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


def test_generation_is_deterministic() -> None:
    params = IsohedralParams(**SMALL, seed=7)
    assert generate(params) == generate(params)
    assert generate(params).holes != generate(IsohedralParams(**SMALL, seed=8)).holes


@pytest.mark.parametrize(
    "overrides",
    [
        {"line_mm": 1.0},
        {"amplitude": 0.5},
        {"amplitude": -0.1},
        {"tile_mm": 40.0},
        {"ih_type": "ih28_pent_four_fold"},
    ],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="use "):
        generate(IsohedralParams(**SMALL, **overrides))


@pytest.mark.parametrize("ih_type", IH_TYPES)
def test_small_tiles_raise_with_a_size_that_works(ih_type: str) -> None:
    with pytest.raises(ValueError, match=r"use tile_mm >= ") as error:
        generate(IsohedralParams(**SMALL, ih_type=ih_type, tile_mm=3.0))
    smallest = float(re.search(r"tile_mm >= ([\d.]+)", str(error.value)).group(1))
    pattern = generate(IsohedralParams(**SMALL, ih_type=ih_type, tile_mm=smallest))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_meta_reports_effective_params() -> None:
    pattern = generate(IsohedralParams(**SMALL, ih_type="ih7_hex_three_fold", seed=2))
    assert pattern.name == "isohedral"
    assert pattern.meta == {
        "ih_type": "ih7_hex_three_fold",
        "heesch": "C3C3C3C3C3C3",
        "group": "p3",
        "tile_mm": 22.0,
        "amplitude": round(prototile(IsohedralParams(ih_type="ih7_hex_three_fold", seed=2))[1], 4),
        "line_mm": 1.8,
        "seed": 2,
        "cells": len(pattern.holes),
    }


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(IsohedralParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("ih_type", IH_TYPES)
def test_type_pattern_passes_validation(ih_type: str) -> None:
    report = validate(rasterize(generate(IsohedralParams(**SMALL, ih_type=ih_type)), 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("ih_type", IH_TYPES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seed_sweep_passes_validation(ih_type: str, seed: int) -> None:
    params = IsohedralParams(**SMALL, ih_type=ih_type, seed=seed, amplitude=0.4)
    report = validate(rasterize(generate(params), 200), 200, **SMALL)
    assert report.ok, str(report)
