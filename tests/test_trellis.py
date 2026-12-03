import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely import box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.trellis import (
    DIAMOND_ASPECT,
    DOME_RATIO,
    FRET_PANE,
    ROW_RATIO,
    TrellisParams,
    generate,
    tile_cells,
)
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ["moroccan", "quatrefoil", "ogee", "diamond", "fretwork"]
MIRRORED = ["moroccan", "quatrefoil", "ogee", "diamond"]


@pytest.mark.parametrize("style", STYLES)
def test_cells_tile_a_window_without_gaps_or_overlaps(style: str) -> None:
    window = box(60.0, 50.0, 190.0, 170.0)
    cells = tile_cells(TrellisParams(style=style), window)
    assert all(cell.is_valid for cell in cells)
    assert sum(cell.area for cell in cells) == pytest.approx(window.area, rel=0.005)
    assert shapely.union_all(cells).area == pytest.approx(window.area, rel=0.005)


@pytest.mark.parametrize("style", MIRRORED)
def test_full_cells_are_mirror_symmetric(style: str) -> None:
    params = TrellisParams(style=style)
    inner = box(-1000.0, -1000.0, 1000.0, 1000.0)
    full = [cell for cell in tile_cells(params, inner) if box(60.0, 60.0, 190.0, 190.0).contains(cell)]
    assert len(full) >= 10
    for cell in full:
        x_mid = (cell.bounds[0] + cell.bounds[2]) / 2
        mirrored = shapely.affinity.scale(cell, xfact=-1, origin=(x_mid, 0.0))
        assert cell.symmetric_difference(mirrored).area < 1e-6 * cell.area


def test_moroccan_lanterns_have_domes_above_and_below() -> None:
    params = TrellisParams(style="moroccan")
    cells = tile_cells(params, box(-1000.0, -1000.0, 1000.0, 1000.0))
    full = [cell for cell in cells if box(60.0, 60.0, 190.0, 190.0).contains(cell)]
    assert len(full) >= 4
    for cell in full:
        x0, y0, x1, y1 = cell.bounds
        assert x1 - x0 == pytest.approx(params.size_mm)
        assert y1 - y0 == pytest.approx(params.size_mm * (ROW_RATIO + 2 * DOME_RATIO))


def test_diamond_cells_are_tall_rhombi() -> None:
    params = TrellisParams(style="diamond")
    cells = tile_cells(params, box(-1000.0, -1000.0, 1000.0, 1000.0))
    full = [cell for cell in cells if box(60.0, 60.0, 190.0, 190.0).contains(cell)]
    assert len(full) >= 10
    for cell in full:
        x0, y0, x1, y1 = cell.bounds
        assert x1 - x0 == pytest.approx(params.size_mm)
        assert y1 - y0 == pytest.approx(params.size_mm * DIAMOND_ASPECT)
        assert cell.area == pytest.approx(params.size_mm**2 * DIAMOND_ASPECT / 2)


def test_fretwork_square_holds_central_pane_and_four_trapezoids() -> None:
    params = TrellisParams(style="fretwork")
    size = params.size_mm
    square = box(127.0 - size / 2, 125.5 - size / 2, 127.0 + size / 2, 125.5 + size / 2)
    panes = [cell for cell in tile_cells(params, square) if cell.area > 1e-6]
    assert len(panes) == 5
    areas = sorted(pane.area for pane in panes)
    assert areas[-1] == pytest.approx((FRET_PANE * size) ** 2)
    assert areas[:4] == pytest.approx([(size**2 - (FRET_PANE * size) ** 2) / 4] * 4)


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_separated_by_line_width(style: str) -> None:
    params = TrellisParams(**SMALL, style=style)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert len(holes) >= 4
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize(
    "overrides",
    [{"line_mm": 1.0}, {"corner_mm": -0.5}, {"size_mm": 4.0}, {"style": "quatrefoil", "size_mm": 7.0}],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        generate(TrellisParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(TrellisParams(**SMALL, style="ogee", size_mm=20.0))
    assert pattern.name == "trellis"
    assert pattern.meta == {
        "style": "ogee",
        "size_mm": 20.0,
        "line_mm": 2.0,
        "corner_mm": 1.0,
        "cells": len(pattern.holes),
    }


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(TrellisParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", ["quatrefoil", "ogee", "diamond", "fretwork"])
def test_style_passes_validation(style: str) -> None:
    params = TrellisParams(**SMALL, style=style)
    report = validate(rasterize(generate(params), 200), 200, **SMALL)
    assert report.ok, str(report)
