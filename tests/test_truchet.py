import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.truchet import TruchetParams, generate
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANTS = [
    TruchetParams(**SMALL),
    TruchetParams(**SMALL, seed=5, tile_mm=10.0, band_mm=2.0, bridge_mm=1.5, corner_mm=0.0),
    TruchetParams(**SMALL, tile_mm=17.0, band_mm=4.0, bridge_mm=2.5, corner_mm=1.9),
]


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def diagonal_black(params: TruchetParams, pattern: Pattern) -> float:
    """Black between the two quarter-ellipse bands of one tile, from finely segmented centrelines."""
    w, h = pattern.meta["tile_w_mm"], pattern.meta["tile_h_mm"]
    assert isinstance(w, float) and isinstance(h, float)
    t = np.linspace(0.0, math.pi / 2, 513)
    near = np.column_stack([w / 2 * np.cos(t), h / 2 * np.sin(t)])
    far = np.array([w, h]) - near
    return shapely.LineString(near).distance(shapely.LineString(far)) - params.band_mm


@pytest.mark.parametrize("params", VARIANTS)
def test_every_tile_gives_two_simple_sectors_inside_its_bridged_tile(params: TruchetParams) -> None:
    pattern = generate(params)
    nx, ny = pattern.meta["nx"], pattern.meta["ny"]
    w, h = pattern.meta["tile_w_mm"], pattern.meta["tile_h_mm"]
    assert isinstance(nx, int) and isinstance(ny, int) and isinstance(w, float) and isinstance(h, float)
    assert nx * w == pytest.approx(params.width_mm - 2 * params.frame_mm, abs=1e-3)
    assert ny * h == pytest.approx(params.height_mm - 2 * params.frame_mm, abs=1e-3)
    holes = hole_geoms(pattern)
    assert len(holes) == 2 * nx * ny
    assert shapely.is_valid(holes).all()
    assert all(len(hole.interiors) == 0 for hole in holes)
    inset = params.bridge_mm / 2 - TOL
    f = params.frame_mm
    for hole in holes:
        c = hole.representative_point()
        i, j = int((c.x - f) // w), int((c.y - f) // h)
        tile = shapely.box(f + i * w + inset, f + j * h + inset, f + (i + 1) * w - inset, f + (j + 1) * h - inset)
        assert tile.covers(hole)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_disjoint_and_separated_by_bridge_or_diagonal_black(params: TruchetParams) -> None:
    pattern = generate(params)
    holes = hole_geoms(pattern)
    separation = min(params.bridge_mm, diagonal_black(params, pattern)) - TOL
    tree = shapely.STRtree(holes)
    left, right = tree.query(holes, predicate="dwithin", distance=separation)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_at_least_min_gap_wide(params: TruchetParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(generate(params)):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area


def test_same_seed_is_deterministic_and_seeds_differ() -> None:
    assert generate(TruchetParams(**SMALL, seed=7)) == generate(TruchetParams(**SMALL, seed=7))
    assert generate(TruchetParams(**SMALL, seed=7)).holes != generate(TruchetParams(**SMALL, seed=8)).holes


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"band_mm": 1.4}, "band_mm"),
        ({"band_mm": 3.0, "corner_mm": 2.0}, "band_mm"),
        ({"bridge_mm": 1.0}, "bridge_mm"),
        ({"tile_mm": 10.0, "band_mm": 3.0}, "between its two arcs"),
    ],
)
def test_infeasible_params_raise(overrides: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(TruchetParams(**SMALL, **overrides))


def test_default_pattern_passes_contest_validation() -> None:
    params = TruchetParams()
    pattern = generate(params)
    assert pattern.name == "truchet"
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
