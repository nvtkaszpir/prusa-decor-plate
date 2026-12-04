import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.polygon import orient

from decor_plate.monotile import SPECTRE_BULGE, SPECTRE_EDGE_STEPS, MonotileParams, generate, tiles
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
WINDOW = (3.0, -7.0, 61.0, 40.0)
SHEET = (5.0, 5.0, 249.0, 246.0)
SIZE = 14.0
TILINGS = ["hat", "spectre", "pinwheel", "chair", "sphinx"]


def window_tiles(tiling: str, bounds: tuple[float, float, float, float] = WINDOW) -> list[ShapelyPolygon]:
    return tiles(tiling, SIZE, bounds)


def ring(tile: ShapelyPolygon) -> np.ndarray:
    return np.asarray(tile.exterior.coords[:-1])


def edge_vectors(tile: ShapelyPolygon) -> np.ndarray:
    points = ring(tile)
    return np.roll(points, -1, axis=0) - points


def edge_lengths(tile: ShapelyPolygon) -> tuple[float, ...]:
    return tuple(sorted(round(float(v), 6) for v in np.hypot(*edge_vectors(tile).T)))


def handed_class(tile: ShapelyPolygon) -> tuple[float, ...]:
    """Edge lengths and signed turns around the counter-clockwise ring, canonical under rotation only."""
    steps = edge_vectors(orient(tile))
    after = np.roll(steps, -1, axis=0)
    cross = steps[:, 0] * after[:, 1] - steps[:, 1] * after[:, 0]
    turns = np.degrees(np.arctan2(cross, np.einsum("ij,ij->i", steps, after)))
    seq = [round(float(v), 4) for pair in zip(np.hypot(*steps.T), turns, strict=True) for v in pair]
    return min(tuple(seq[k:] + seq[:k]) for k in range(0, len(seq), 2))


def hole_geoms(params: MonotileParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


@pytest.mark.parametrize("tiling", TILINGS)
def test_tiles_cover_window_exactly(tiling: str) -> None:
    window = shapely.box(*WINDOW)
    clipped = [tile.intersection(window) for tile in window_tiles(tiling)]
    assert shapely.union_all(clipped).area == pytest.approx(window.area)
    assert sum(c.area for c in clipped) == pytest.approx(window.area)


@pytest.mark.parametrize("tiling", TILINGS)
def test_every_tile_is_congruent_to_the_prototile(tiling: str) -> None:
    found = window_tiles(tiling)
    assert len(found) >= 20
    assert len({edge_lengths(tile) for tile in found}) == 1
    for tile in found:
        assert tile.is_valid
        assert tile.area == pytest.approx(SIZE * SIZE)


def test_hat_is_a_polykite_with_a_mirrored_minority() -> None:
    found = window_tiles("hat", SHEET)
    lengths = np.array(edge_lengths(found[0]))
    short = lengths[0]
    assert lengths == pytest.approx([short] * 6 + [short * math.sqrt(3)] * 6 + [2 * short])
    classes = [handed_class(tile) for tile in found]
    assert len(set(classes)) == 2
    mirrored = min(classes.count(c) for c in set(classes)) / len(classes)
    assert 0.05 < mirrored < 0.25  # the reflected hats are the isolated H1 tiles of the H metatiles


def test_spectre_is_chiral_with_s_curved_equal_edges() -> None:
    found = window_tiles("spectre")
    assert len({handed_class(tile) for tile in found}) == 1  # no mirrored spectre
    for tile in found:
        points = ring(tile)
        corners = points[::SPECTRE_EDGE_STEPS]
        assert len(corners) == 14
        chords = np.hypot(*(np.roll(corners, -1, axis=0) - corners).T)
        assert chords == pytest.approx([chords[0]] * 14)
        bulge = ShapelyPolygon(corners).exterior.hausdorff_distance(tile.exterior)
        assert bulge == pytest.approx(SPECTRE_BULGE * chords[0], rel=0.05)


def test_pinwheel_triangles_take_many_orientations_and_both_hands() -> None:
    found = window_tiles("pinwheel")
    short, long, hypotenuse = edge_lengths(found[0])
    assert long == pytest.approx(2 * short)
    assert hypotenuse == pytest.approx(math.sqrt(5) * short)
    directions = set()
    for tile in found:
        steps = edge_vectors(tile)
        dx, dy = steps[np.argmax(np.hypot(*steps.T))]
        directions.add(round(math.degrees(math.atan2(dy, dx)) % 180, 3))
    assert len(directions) >= 6
    assert len({handed_class(tile) for tile in found}) == 2


def test_chair_tiles_are_axis_parallel_ls_in_all_four_orientations() -> None:
    found = window_tiles("chair")
    side = SIZE / math.sqrt(3)
    orientations = set()
    for tile in found:
        assert np.all(np.isclose(edge_vectors(tile), 0.0, atol=1e-6).any(axis=1))
        assert edge_lengths(tile) == pytest.approx([side] * 4 + [2 * side] * 2)
        x0, y0, x1, y1 = tile.bounds
        orientations.add((tile.centroid.x < (x0 + x1) / 2, tile.centroid.y < (y0 + y1) / 2))
    assert len(orientations) == 4


def test_sphinx_edges_follow_the_triangular_grid_in_both_hands() -> None:
    found = window_tiles("sphinx")
    side = SIZE / math.sqrt(6 * math.sqrt(3) / 4)
    for tile in found:
        assert edge_lengths(tile) == pytest.approx([side] * 3 + [2 * side, 3 * side])
        angles = np.degrees(np.arctan2(*edge_vectors(tile).T[::-1])) % 60
        assert np.all(np.isclose(angles, 0.0, atol=1e-6) | np.isclose(angles, 60.0, atol=1e-6))
    assert len({handed_class(tile) for tile in found}) == 2


@pytest.mark.parametrize("tiling", TILINGS)
def test_holes_are_separated_by_line_width(tiling: str) -> None:
    params = MonotileParams(tiling=tiling, **SMALL)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    # holes of different tiles keep the full border; one tile may split into closer pieces where it is
    # clipped at the frame or pinched by a waist too narrow for the opening (the spectre's small lobe)
    inner = shapely.box(params.frame_mm, params.frame_mm, 80.0 - params.frame_mm, 60.0 - params.frame_mm)
    cells = np.array(tiles(tiling, params.tile_mm, inner.bounds))
    hole_idx, cell_idx = shapely.STRtree(cells).query(shapely.point_on_surface(holes), predicate="within")
    assert np.array_equal(hole_idx, np.arange(len(holes)))
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(cell_idx[left], cell_idx[right])


@pytest.mark.parametrize(
    "overrides",
    [{"tile_mm": 3.0}, {"line_mm": 1.0}, {"corner_mm": -0.5}, {"tiling": "chair", "tile_mm": 6.0}],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        generate(MonotileParams(**SMALL, **overrides))


def test_chair_needs_larger_tiles_than_pinwheel() -> None:
    assert generate(MonotileParams(tiling="pinwheel", tile_mm=6.0, **SMALL)).holes


def test_meta_reports_effective_params() -> None:
    pattern = generate(MonotileParams(**SMALL))
    assert pattern.name == "monotile"
    assert pattern.meta == {
        "tiling": "hat",
        "tile_mm": 14.0,
        "line_mm": 1.8,
        "corner_mm": 0.8,
        "cells": len(pattern.holes),
    }


@pytest.mark.parametrize("tiling", TILINGS)
def test_tiling_passes_validation(tiling: str) -> None:
    pattern = generate(MonotileParams(tiling=tiling, **SMALL))
    assert pattern.meta["tiling"] == tiling
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    params = MonotileParams()
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)
