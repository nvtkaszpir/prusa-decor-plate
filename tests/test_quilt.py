import math
import re

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.quilt import PIE_RADIUS, QuiltParams, block_patches, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-6
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
BLOCKS = ["log_cabin", "flying_geese", "nine_patch", "ohio_star", "pinwheel", "drunkards_path", "bear_paw"]
PATCH_COUNTS = {  # (patches, light patches) per block
    "log_cabin": (13, 6),
    "flying_geese": (12, 4),
    "nine_patch": (9, 4),
    "ohio_star": (21, 13),
    "pinwheel": (8, 4),
    "drunkards_path": (8, 4),
    "bear_paw": (45, 21),
}


def light(block: str) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(pts) for pts, dark in block_patches(block) if not dark]


def same_shapes(a: list[ShapelyPolygon], b: list[ShapelyPolygon]) -> bool:
    return shapely.unary_union(a).symmetric_difference(shapely.unary_union(b)).area < TOL


def turn(poly: ShapelyPolygon) -> ShapelyPolygon:
    return ShapelyPolygon([(1 - y, x) for x, y in poly.exterior.coords])


def mirror(poly: ShapelyPolygon) -> ShapelyPolygon:
    return ShapelyPolygon([(1 - x, y) for x, y in poly.exterior.coords])


def hole_geoms(params: QuiltParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(params).holes]


@pytest.mark.parametrize("block", BLOCKS)
def test_block_passes_validation(block: str) -> None:
    pattern = generate(QuiltParams(block=block, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    params = QuiltParams()
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)


@pytest.mark.parametrize("block", BLOCKS)
def test_patches_tile_the_block_exactly(block: str) -> None:
    polys = [ShapelyPolygon(pts) for pts, _ in block_patches(block)]
    assert all(p.is_valid and p.area > 0 for p in polys)
    assert sum(p.area for p in polys) == pytest.approx(1.0, abs=1e-3)
    assert shapely.unary_union(polys).symmetric_difference(shapely.box(0, 0, 1, 1)).area < 1e-3


@pytest.mark.parametrize("block", BLOCKS)
def test_patch_counts(block: str) -> None:
    patches = block_patches(block)
    assert (len(patches), sum(not dark for _, dark in patches)) == PATCH_COUNTS[block]


@pytest.mark.parametrize("block", BLOCKS)
def test_every_light_patch_becomes_one_hole_separated_by_the_seam(block: str) -> None:
    params = QuiltParams(block=block, **SMALL)
    pattern = generate(params)
    nx, ny = pattern.meta["blocks_x"], pattern.meta["blocks_y"]
    per_block = PATCH_COUNTS[block][1]
    if block == "nine_patch":  # nine patches alternate with plain one-hole blocks
        nine = sum((i + j) % 2 == 0 for i in range(nx) for j in range(ny))
        expected = nine * per_block + (nx * ny - nine)
    else:
        expected = nx * ny * per_block
    holes = np.array(hole_geoms(params))
    assert len(holes) == expected == pattern.meta["patches"]
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.seam_mm - 1e-3)
    assert np.all(left == right)


@pytest.mark.parametrize("block", ["nine_patch", "ohio_star", "bear_paw"])
def test_symmetric_blocks_have_full_square_symmetry(block: str) -> None:
    shapes = light(block)
    assert same_shapes([turn(p) for p in shapes], shapes)
    assert same_shapes([mirror(p) for p in shapes], shapes)


def test_pinwheel_turns_but_is_not_mirror_symmetric() -> None:
    shapes = light("pinwheel")
    assert same_shapes([turn(p) for p in shapes], shapes)
    assert not same_shapes([mirror(p) for p in shapes], shapes)
    assert all(p.area == pytest.approx(1 / 8) and len(p.exterior.coords) == 4 for p in shapes)


def test_log_cabin_light_logs_fill_one_diagonal_half() -> None:
    patches = block_patches("log_cabin")
    for pts, dark in patches:
        c = ShapelyPolygon(pts).centroid
        if not dark:
            assert c.x + c.y > 1
        elif not math.isclose(c.x, 0.5):  # all dark logs but the hearth
            assert c.x + c.y < 1
    hearth = ShapelyPolygon(patches[0][0])
    assert hearth.area == pytest.approx(1 / 49) and hearth.centroid.equals_exact(shapely.Point(0.5, 0.5), TOL)


def test_flying_geese_are_isosceles_and_fill_half_the_block() -> None:
    geese = light("flying_geese")
    assert sum(g.area for g in geese) == pytest.approx(0.5)
    for g in geese:
        a, b, apex = np.asarray(g.exterior.coords[:3])
        assert a[1] == b[1] > apex[1]  # base below, apex up
        assert np.hypot(*(apex - a)) == pytest.approx(np.hypot(*(apex - b)))


def test_drunkards_pies_are_quarter_circles() -> None:
    pies = sorted(light("drunkards_path"), key=lambda p: p.area)[:2]
    assert all(p.area == pytest.approx(math.pi * (PIE_RADIUS / 2) ** 2 / 4, rel=1e-2) for p in pies)


def test_ohio_star_points_and_ground() -> None:
    shapes = light("ohio_star")
    triangles = [p for p in shapes if len(p.exterior.coords) == 4]
    assert len(triangles) == 12
    assert sum(p.area for p in shapes) == pytest.approx(1 / 9 + 12 / 36)


def test_bear_paw_spans_two_blocks() -> None:
    pattern = generate(QuiltParams(block="bear_paw"))
    assert (pattern.meta["blocks_x"], pattern.meta["blocks_y"]) == (3, 3)
    assert pattern.meta["block_width_mm"] == pytest.approx(244 / 3, abs=1e-3)


@pytest.mark.parametrize("block", ["ohio_star", "bear_paw", "nine_patch"])
def test_pattern_is_mirror_symmetric(block: str) -> None:
    params = QuiltParams(block=block, width_mm=130.0, height_mm=130.0)
    holes = hole_geoms(params)
    mirrored = [ShapelyPolygon([(params.width_mm - x, y) for x, y in h.exterior.coords]) for h in holes]
    assert shapely.unary_union(holes).symmetric_difference(shapely.unary_union(mirrored)).area < 1e-2


def test_drunkards_path_same_seed_is_deterministic_and_seeds_differ() -> None:
    p = {"block": "drunkards_path", **SMALL}
    assert generate(QuiltParams(**p, seed=3)) == generate(QuiltParams(**p, seed=3))
    assert generate(QuiltParams(**p, seed=3)).holes != generate(QuiltParams(**p, seed=4)).holes


@pytest.mark.parametrize("seed", range(4))
def test_drunkards_path_seed_sweep(seed: int) -> None:
    pattern = generate(QuiltParams(block="drunkards_path", seed=seed, block_mm=25.0, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"seam_mm": 1.4}, "seam_mm"),
        ({"block_mm": 0.0}, "block_mm must be > 0"),
        ({"block_mm": 12.0}, "use block_mm >="),
        ({"block": "bear_paw", "block_mm": 15.0}, "use block_mm >="),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(QuiltParams(**overrides))


@pytest.mark.parametrize("block", ["log_cabin", "ohio_star", "bear_paw"])
def test_suggested_block_size_works(block: str) -> None:
    with pytest.raises(ValueError) as err:
        generate(QuiltParams(block=block, block_mm=10.0))
    suggested = float(re.search(r"use block_mm >= ([\d.]+)", str(err.value)).group(1))
    assert generate(QuiltParams(block=block, block_mm=suggested)).holes


def test_meta_reports_effective_params() -> None:
    pattern = generate(QuiltParams(block="pinwheel", block_mm=37.12344, seam_mm=2.0, **SMALL))
    assert pattern.name == "quilt"
    assert pattern.meta["block"] == "pinwheel"
    assert pattern.meta["block_mm"] == 37.1234
    assert pattern.meta["seam_mm"] == 2.0
    assert pattern.meta["seed"] == 0
