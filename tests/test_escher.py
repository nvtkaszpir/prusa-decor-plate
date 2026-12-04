import math

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely import box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.escher import EscherParams, generate, lattice_vectors, motif, prototile, tiles
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
LATTICES = ["square", "hex", "triangle", "glide"]
TRANSLATION_LATTICES = ["square", "hex"]


def regular_area(p: EscherParams) -> float:
    return p.tile_mm**2 * {"square": 1.0, "glide": 1.0, "hex": math.sqrt(3) / 2, "triangle": math.sqrt(3) / 4}[p.lattice]


def shares_edge(tile: ShapelyPolygon, other: ShapelyPolygon, tile_mm: float) -> bool:
    """Neighbours share a whole deformed edge, not just touch at points, and do not overlap."""
    shared = tile.boundary.intersection(other.boundary.buffer(TOL))
    return shared.length > 0.25 * tile_mm and tile.intersection(other).area < TOL


@pytest.mark.parametrize("lattice", LATTICES)
def test_tiles_cover_window_exactly(lattice: str) -> None:
    params = EscherParams(**SMALL, lattice=lattice)
    tile, _ = prototile(params)
    window = box(3.0, 7.0, 71.0, 52.0)
    cells = tiles(params, tile, window)
    # no gaps: the union fills the window; no overlaps: the areas add up to it as well
    assert shapely.union_all(cells).area == pytest.approx(window.area, rel=1e-9)
    assert shapely.area(cells).sum() == pytest.approx(window.area, rel=1e-9)


@pytest.mark.parametrize("lattice", TRANSLATION_LATTICES)
def test_opposite_edges_are_translates(lattice: str) -> None:
    params = EscherParams(**SMALL, lattice=lattice, seed=3)
    tile, _ = prototile(params)
    for vector in lattice_vectors(params):
        assert shares_edge(tile, shapely.affinity.translate(tile, *vector), params.tile_mm)


@pytest.mark.parametrize("seed", range(3))
def test_triangle_edges_fit_their_half_turn(seed: int) -> None:
    params = EscherParams(lattice="triangle", seed=seed)
    tile, effective = prototile(params)
    assert effective > 0
    angles = np.radians([90.0, 210.0, 330.0])
    vertices = params.tile_mm / math.sqrt(3) * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    # each C-curve edge is point-symmetric about its midpoint, so the turned tile fits along it
    for k in range(3):
        midpoint = (vertices[k] + vertices[(k + 1) % 3]) / 2
        turned = shapely.affinity.rotate(tile, 180, origin=tuple(midpoint))
        assert shares_edge(tile, turned, params.tile_mm)


def test_glide_rows_are_mirror_images() -> None:
    params = EscherParams(lattice="glide", seed=3)
    tile, _ = prototile(params)
    next_row = ShapelyPolygon(motif(params, tile)[1])
    assert shares_edge(tile, next_row, params.tile_mm)
    left_right, _ = lattice_vectors(params)
    assert shares_edge(tile, shapely.affinity.translate(tile, *left_right), params.tile_mm)
    # the next row is the tile mirrored left-right, not a plain translate as in 'square'
    mirrored = shapely.affinity.translate(shapely.affinity.scale(tile, -1, 1, origin=(0, 0)), 0, -params.tile_mm)
    assert next_row.symmetric_difference(mirrored).area < TOL
    shifted = shapely.affinity.translate(tile, 0, -params.tile_mm)
    assert next_row.symmetric_difference(shifted).area > 0.05 * tile.area


@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("amplitude", [0.25, 0.5])
def test_prototile_is_simple_and_keeps_area(lattice: str, seed: int, amplitude: float) -> None:
    params = EscherParams(lattice=lattice, seed=seed, amplitude=amplitude)
    tile, effective = prototile(params)
    assert tile.is_valid and tile.exterior.is_simple
    assert 0 < effective <= amplitude
    # every bulge on one edge is a dent on the opposite edge
    assert tile.area == pytest.approx(regular_area(params), rel=1e-9)


def test_default_tile_is_deformed() -> None:
    params = EscherParams()
    tile, effective = prototile(params)
    assert effective == params.amplitude
    regular, _ = prototile(EscherParams(amplitude=0.0))
    assert tile.symmetric_difference(regular).area > 0.1 * regular.area


@pytest.mark.parametrize("lattice", LATTICES)
def test_holes_are_separated_by_line_width(lattice: str) -> None:
    params = EscherParams(**SMALL, lattice=lattice)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert len(holes) >= 8
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


def test_generation_is_deterministic() -> None:
    params = EscherParams(**SMALL, seed=7)
    assert generate(params) == generate(params)
    assert generate(params).holes != generate(EscherParams(**SMALL, seed=8)).holes


@pytest.mark.parametrize(
    "overrides",
    [{"line_mm": 1.0}, {"corner_mm": -0.5}, {"amplitude": 0.8}, {"amplitude": -0.1}, {"tile_mm": 4.0}],
)
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate(EscherParams(**SMALL, **overrides))


def test_triangle_size_is_checked_against_its_incircle() -> None:
    # a 7 mm square hole fits the 2 mm border and 1 mm fillets, a triangle of 7 mm edge does not
    with pytest.raises(ValueError, match=r"tile_mm >= 7\.2"):
        generate(EscherParams(**SMALL, lattice="triangle", tile_mm=7.0))


def test_meta_reports_effective_params() -> None:
    pattern = generate(EscherParams(**SMALL, lattice="square", seed=2))
    assert pattern.name == "escher"
    assert pattern.meta == {
        "lattice": "square",
        "tile_mm": 20.0,
        "amplitude": 0.25,
        "line_mm": 2.0,
        "corner_mm": 1.0,
        "seed": 2,
        "cells": len(pattern.holes),
    }


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(EscherParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("lattice", ["square", "triangle", "glide"])
def test_lattice_pattern_passes_validation(lattice: str) -> None:
    report = validate(rasterize(generate(EscherParams(**SMALL, lattice=lattice)), 200), 200, **SMALL)
    assert report.ok, str(report)
