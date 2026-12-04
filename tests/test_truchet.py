import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.truchet import TruchetParams, generate, hex_black_mm, hex_centres, hexagon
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


def arcs_black(w: float, h: float, band_mm: float) -> float:
    """Black between the two quarter-ellipse bands of a ``w x h`` tile, from finely segmented centrelines."""
    t = np.linspace(0.0, math.pi / 2, 513)
    near = np.column_stack([w / 2 * np.cos(t), h / 2 * np.sin(t)])
    far = np.array([w, h]) - near
    return shapely.LineString(near).distance(shapely.LineString(far)) - band_mm


def diagonal_black(params: TruchetParams, pattern: Pattern) -> float:
    """Black between the two quarter-ellipse bands of one tile of ``pattern``."""
    w, h = pattern.meta["tile_w_mm"], pattern.meta["tile_h_mm"]
    assert isinstance(w, float) and isinstance(h, float)
    return arcs_black(w, h, params.band_mm)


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


@pytest.mark.parametrize("variant", ["diagonal", "hex", "multiscale"])
def test_variant_passes_contest_validation(variant: str) -> None:
    pattern = generate(TruchetParams(variant=variant, width_mm=80.0, height_mm=60.0))  # type: ignore[arg-type]
    assert pattern.meta["variant"] == variant
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("variant", "tile_mm", "message"),
    [("diagonal", 4.0, "half-square triangle"), ("hex", 6.0, "between its arcs"), ("multiscale", 10.0, "between its two arcs")],
)
def test_infeasible_variant_tiles_raise(variant: str, tile_mm: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(TruchetParams(**SMALL, variant=variant, tile_mm=tile_mm))  # type: ignore[arg-type]


def test_diagonal_gives_one_bridged_half_square_triangle_per_tile_in_every_orientation() -> None:
    params = TruchetParams(**SMALL, variant="diagonal")
    pattern = generate(params)
    nx, ny = pattern.meta["nx"], pattern.meta["ny"]
    w, h = pattern.meta["tile_w_mm"], pattern.meta["tile_h_mm"]
    assert isinstance(nx, int) and isinstance(ny, int) and isinstance(w, float) and isinstance(h, float)
    holes = hole_geoms(pattern)
    assert len(holes) == nx * ny
    f, inset = params.frame_mm, params.bridge_mm / 2 - TOL
    orientations: set[int] = set()
    for hole in holes:
        c = hole.representative_point()
        x, y = f + (c.x - f) // w * w, f + (c.y - f) // h * h
        corners = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
        halves = [
            ShapelyPolygon([corners[k], corners[(k + 1) % 4], corners[(k + 3) % 4]]).buffer(-inset, join_style="mitre")
            for k in range(4)
        ]
        covering = [k for k, half in enumerate(halves) if half.covers(hole)]
        assert len(covering) == 1
        orientations.add(covering[0])
    assert orientations == {0, 1, 2, 3}
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.bridge_mm - TOL)
    assert np.array_equal(left, right)


def test_hex_gives_three_arcs_per_hexagon_bridged_at_every_edge_midpoint() -> None:
    params = TruchetParams(**SMALL, variant="hex")
    pattern = generate(params)
    holes = hole_geoms(pattern)
    white = shapely.union_all(holes)
    f = params.frame_mm
    inner = shapely.box(f, f, params.width_mm - f, params.height_mm - f)
    whole = [c for c in hex_centres(params) if hexagon(c, params.tile_mm).within(inner)]
    assert len(whole) >= 3
    depth = params.bridge_mm / 2 + 1.0
    for centre in whole:
        cell = hexagon(centre, params.tile_mm)
        inside = [hole for hole in holes if cell.covers(hole.representative_point())]
        assert len(inside) == 3
        shrunk = cell.buffer(-(params.bridge_mm / 2 - TOL), join_style="mitre")
        assert all(shrunk.covers(hole) for hole in inside)
        ring = np.asarray(cell.exterior.coords)
        for a, b in zip(ring[:-1], ring[1:], strict=True):
            mid = (a + b) / 2
            normal = (np.asarray(centre) - mid) / np.linalg.norm(np.asarray(centre) - mid)
            assert not white.covers(shapely.Point(mid))
            assert white.covers(shapely.Point(mid + depth * normal))
    separation = min(params.bridge_mm, hex_black_mm(params.tile_mm, params.band_mm)) - TOL
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=separation)
    assert np.array_equal(left, right)


def test_multiscale_mixes_doubled_bands_with_split_tiles() -> None:
    params = TruchetParams(**SMALL, variant="multiscale")
    pattern = generate(params)
    nx, ny, split = pattern.meta["nx"], pattern.meta["ny"], pattern.meta["subdivided"]
    w, h = pattern.meta["tile_w_mm"], pattern.meta["tile_h_mm"]
    assert isinstance(nx, int) and isinstance(ny, int) and isinstance(split, int)
    assert isinstance(w, float) and isinstance(h, float)
    assert 0 < split < nx * ny
    holes = hole_geoms(pattern)
    radii = np.array([shapely.maximum_inscribed_circle(hole, 0.01).length for hole in holes])
    thick = radii > 0.75 * params.band_mm
    assert radii[thick] == pytest.approx(params.band_mm, abs=0.05)
    assert radii[~thick] == pytest.approx(params.band_mm / 2, abs=0.05)
    assert thick.sum() == 2 * (nx * ny - split)
    assert (~thick).sum() == 8 * split
    f, inset = params.frame_mm, params.bridge_mm / 2 - TOL
    for hole, is_thick in zip(holes, thick, strict=True):
        tw, th = (w, h) if is_thick else (w / 2, h / 2)
        c = hole.representative_point()
        x, y = f + (c.x - f) // tw * tw, f + (c.y - f) // th * th
        assert shapely.box(x + inset, y + inset, x + tw - inset, y + th - inset).covers(hole)
    separation = min(params.bridge_mm, arcs_black(w / 2, h / 2, params.band_mm)) - TOL
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=separation)
    assert np.array_equal(left, right)
