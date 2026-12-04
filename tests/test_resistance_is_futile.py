from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.resistance_is_futile import ResistanceIsFutileParams, Style, generate
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES: tuple[str, ...] = get_args(Style)
TOL = 1e-3


def holes_of(params: ResistanceIsFutileParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(params).holes]


@pytest.mark.parametrize("style", STYLES)
def test_small_pattern_validates(style: str) -> None:
    params = ResistanceIsFutileParams(style=style, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    params = ResistanceIsFutileParams()
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_valid_inside_wide_and_apart(style: str) -> None:
    params = ResistanceIsFutileParams(style=style)
    holes = holes_of(params)
    assert len(holes) > 50
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(TOL)
    geoms = np.array(holes, dtype=object)
    assert all(h.is_valid and not h.interiors for h in holes)
    assert all(shapely.covered_by(geoms, inner))
    # every hole survives an opening by half the minimum gap (it is wide enough everywhere)
    r = params.min_gap_mm / 2
    assert all(abs(h.buffer(-r + TOL, join_style="mitre").buffer(r - TOL, join_style="mitre").area - h.area) < 1e-3 * h.area + 1e-6 for h in holes)
    tree = shapely.STRtree(geoms)
    left, right = tree.query(geoms, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert all(a == b for a, b in zip(left.tolist(), right.tolist(), strict=True))


@pytest.mark.parametrize("style", STYLES)
def test_modules_repeat(style: str) -> None:
    """The sheet is a grid of modules drawn from a small palette, so module contents recur."""
    params = ResistanceIsFutileParams(style=style)
    meta = generate(params).meta
    nx, ny = meta["modules"]
    assert nx * ny >= 25
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    tw, th = (x1 - x0) / nx, (y1 - y0) / ny
    signatures = set()
    holes = holes_of(params)
    for i in range(nx):
        for j in range(ny):
            cell = shapely.box(x0 + i * tw, y0 + j * th, x0 + (i + 1) * tw, y0 + (j + 1) * th)
            area = sum(h.intersection(cell).area for h in holes)
            signatures.add(round(area))
    assert len(signatures) <= 3


def test_conduit_pipes_line_up_across_modules() -> None:
    params = ResistanceIsFutileParams(style="conduits")
    long_slots = [h for h in holes_of(params) if h.bounds[2] - h.bounds[0] > 0.8 * params.module_mm]
    assert len(long_slots) >= 10
    rows = {round(h.bounds[1], 3) for h in long_slots}
    assert len(rows) < len(long_slots)  # same pipe rows recur in every module of a row


def test_grid_nodes_have_no_crosses() -> None:
    """Node boxes carry at most two stubs: no plus or pinwheel shapes (concave corners <= 4 when L-shaped)."""
    for h in holes_of(ResistanceIsFutileParams(style="grid_nodes")):
        assert len(h.exterior.coords) - 1 <= 12


@pytest.mark.parametrize("style", STYLES)
def test_deterministic(style: str) -> None:
    params = ResistanceIsFutileParams(style=style, seed=3, **SMALL)
    assert generate(params) == generate(params)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", range(1, 5))
def test_seed_sweep_validates(style: str, seed: int) -> None:
    params = ResistanceIsFutileParams(style=style, seed=seed, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def test_seeds_differ() -> None:
    a = generate(ResistanceIsFutileParams(seed=0, **SMALL)).holes
    b = generate(ResistanceIsFutileParams(seed=1, **SMALL)).holes
    assert a != b


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"module_mm": 5.0}, "module_mm"),
        ({"width_mm": 20.0, "height_mm": 20.0}, "inner area"),
        ({"min_gap_mm": 0.0}, "positive"),
    ],
)
def test_invalid_params_raise(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(ResistanceIsFutileParams(**kwargs))
