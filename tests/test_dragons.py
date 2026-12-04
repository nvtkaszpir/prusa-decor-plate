import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.dragons import (
    CELL_SCALE,
    CLUSTER_LINE,
    GOLDEN_R,
    MAX_DEPTH,
    PHI,
    UNIT,
    DragonsParams,
    detail_mm,
    effective_depth,
    generate,
    golden_maps,
    gosper_periods,
    gosper_ring,
    gosper_shapes,
    gosper_side,
    gosper_unit_mm,
    golden_motif,
    golden_shapes,
    levy_motif,
    prototile_shapes,
    tiles,
)
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
WINDOW = (5.0, 5.0, 95.0, 75.0)
DRAGONS = [
    "twindragon",
    "terdragon",
    "fudgeflake",
    "golden",
    "levy_tapestry",
    "gosper_islands",
    "gosper_clusters",
    "twindragon_boundary",
]
TILINGS = ["twindragon", "terdragon", "fudgeflake"]


@cache
def generated(params: DragonsParams) -> Pattern:
    return generate(params)


def hole_geoms(params: DragonsParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def turns(points: np.ndarray, ring: str) -> str:
    """L/R turn sequence of a lattice polyline (counter-clockwise = L)."""
    z = points[:, 0] + points[:, 1] * UNIT[ring]
    steps = np.diff(z)
    cross = (np.conj(steps[:-1]) * steps[1:]).imag
    assert np.all(np.abs(cross) > 1e-9), "dragon curves never run straight on"
    return "".join("L" if c > 0 else "R" for c in cross)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_terdragon_curve_follows_riddles_turn_sequence(depth: int) -> None:
    # https://larryriddle.agnesscott.org/ifs/heighway/terdragon.htm, iterations 1-3
    _, t = prototile_shapes("terdragon", depth)
    side = t.prototiles[0][0]
    expected = {1: "RL", 2: "RLRRLLRL", 3: "RLRRLLRLRRLRRLLRLLRLRRLLRL"}
    sequence = turns(side, "eisenstein")
    assert len(side) == 3**depth + 1
    if depth in expected:
        assert sequence == expected[depth]
    # every segment of depth n - 1 becomes a Z (turns R, L); the turns between segments stay
    assert set(sequence[0::3]) == {"R"} and set(sequence[1::3]) == {"L"}
    if depth > 1:
        assert sequence[2::3] == turns(prototile_shapes("terdragon", depth - 1)[1].prototiles[0][0], "eisenstein")


@pytest.mark.parametrize("depth", [2, 5, 8])
def test_twindragon_halves_are_heighway_dragons_back_to_back(depth: int) -> None:
    _, t = prototile_shapes("twindragon", depth)
    first, second = t.prototiles[0]
    # regular paper-folding sequence: turn j is R iff the odd part of j is 1 mod 4
    expected = "".join("R" if (j >> ((j & -j).bit_length() - 1)) % 4 == 1 else "L" for j in range(1, 2**depth))
    assert turns(first, "gauss") == expected
    assert turns(second, "gauss") == expected
    # the second dragon is the first turned by 180 degrees about the segment's midpoint
    assert np.array_equal(second, t.segment - first)


@pytest.mark.parametrize("dragon", TILINGS)
@pytest.mark.parametrize("depth", [2, 3, 4])
def test_prototile_areas_match_riddles_formulas(dragon: str, depth: int) -> None:
    shapes, t = prototile_shapes(dragon, depth)
    scale = CELL_SCALE[t.ring]
    segment = abs(complex(t.segment[0] + t.segment[1] * UNIT[t.ring]))
    basis_det = 1.0 if t.ring == "gauss" else math.sqrt(3) / 2
    areas = [shape.area / scale**2 * basis_det for shape in shapes]
    # twindragon: b^2; terdragon: b^2 / (2 sqrt 3); fudgeflake: sqrt(3) / 2 b^2 (three terdragons)
    expected = {"twindragon": 1.0, "terdragon": 1 / (2 * math.sqrt(3)), "fudgeflake": math.sqrt(3) / 2}[dragon]
    assert areas == pytest.approx([expected * segment**2] * len(shapes), rel=1e-12)
    assert all(isinstance(shape, ShapelyPolygon) and not shape.interiors for shape in shapes)


@pytest.mark.parametrize("dragon", TILINGS)
@pytest.mark.parametrize("depth", [2, 3, 5])
def test_tiles_cover_the_window_exactly_once(dragon: str, depth: int) -> None:
    window = shapely.box(*WINDOW)
    found = tiles(dragon, 25.0, depth, WINDOW)
    assert all(tile.area == pytest.approx(25.0**2, rel=1e-9) for tile in found)
    clipped = shapely.intersection(np.array(found), window)
    assert shapely.area(clipped).sum() == pytest.approx(window.area, rel=1e-9)  # no overlaps
    assert shapely.union_all(clipped).area == pytest.approx(window.area, rel=1e-9)  # no gaps


def eisenstein(points: np.ndarray) -> np.ndarray:
    return points[..., 0] + points[..., 1] * UNIT["eisenstein"]


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_gosper_island_edges_are_unit_zigzags_with_the_hexagons_area(depth: int) -> None:
    ring = gosper_ring(depth)
    assert np.array_equal(ring[0], ring[-1]) and len(ring) == 6 * 3**depth + 1
    z = eisenstein(ring)
    steps = np.diff(z)
    assert np.abs(steps) == pytest.approx(np.ones(len(steps)))  # every edge is one lattice step
    # each fold turns an edge into s, s * exp(i pi / 3), s: the three-edge Koch-like Gosper replacement
    assert steps[1::3] / steps[0::3] == pytest.approx(np.full(len(steps) // 3, complex(0.5, math.sqrt(3) / 2)))
    assert steps[2::3] == pytest.approx(steps[0::3])
    island = ShapelyPolygon(np.column_stack([z.real, z.imag]))
    assert island.is_valid and not island.interiors
    side = abs(complex(eisenstein(gosper_side(depth))))
    assert side == pytest.approx(math.sqrt(7) ** depth)
    assert island.area == pytest.approx(3 * math.sqrt(3) / 2 * side**2, rel=1e-12)  # area of the unfolded hexagon


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("cluster", [False, True])
def test_gosper_islands_cover_the_window_exactly_once(depth: int, cluster: bool) -> None:
    window = shapely.box(*WINDOW)
    found = gosper_shapes(25.0, depth, WINDOW, cluster=cluster)
    expected = 25.0**2 * (7 if cluster else 1)
    assert all(island.area == pytest.approx(expected, rel=1e-9) for island in found)
    clipped = shapely.intersection(np.array(found), window)
    assert shapely.area(clipped).sum() == pytest.approx(window.area, rel=1e-9)  # no overlaps
    assert shapely.union_all(clipped).area == pytest.approx(window.area, rel=1e-9)  # no gaps


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_gosper_cluster_is_an_island_and_its_six_neighbours(depth: int) -> None:
    window = (-1.0, -1.0, 1.0, 1.0)  # centred like the islands' bounds below
    (cluster,) = [c for c in gosper_shapes(20.0, depth, window, cluster=True) if c.contains(shapely.Point(0.0, 0.0))]
    islands = [i for i in gosper_shapes(20.0, depth, (-150.0, -150.0, 150.0, 150.0)) if cluster.contains(i.centroid)]
    assert len(islands) == 7
    assert shapely.union_all(islands).symmetric_difference(cluster).area < 1e-9 * cluster.area
    # the cluster's period is (3 + omega) times the island's: sqrt(7) longer, turned by atan(sqrt(3) / 5)
    small, big = (complex(eisenstein(gosper_periods(level)[0])) for level in (depth, depth + 1))
    assert big / small == pytest.approx(complex(2.5, math.sqrt(3) / 2))
    assert gosper_unit_mm(20.0, depth) ** 2 * 3 * math.sqrt(3) / 2 * 7**depth == pytest.approx(islands[0].area)


@pytest.mark.parametrize("depth", [2, 4, 5])
def test_twindragon_halves_tile_the_window_exactly_once(depth: int) -> None:
    window = shapely.box(*WINDOW)
    halves = tiles("twindragon", 25.0, depth, WINDOW, halves=True)
    whole = tiles("twindragon", 25.0, depth, WINDOW)
    assert len(halves) == 2 * len(whole)
    assert all(half.area == pytest.approx(25.0**2 / 2, rel=1e-9) for half in halves)
    for k, twin in enumerate(whole):
        assert shapely.union_all(halves[2 * k : 2 * k + 2]).symmetric_difference(twin).area < 1e-9 * twin.area
    clipped = shapely.intersection(np.array(halves), window)
    assert shapely.area(clipped).sum() == pytest.approx(window.area, rel=1e-9)
    assert shapely.union_all(clipped).area == pytest.approx(window.area, rel=1e-9)


def test_twindragon_boundary_cuts_each_half_dragon_on_its_own() -> None:
    outlined = generated(DragonsParams(dragon="twindragon_boundary", **SMALL))
    plain = generated(DragonsParams(dragon="twindragon", **SMALL))
    assert outlined.meta["depth"] == plain.meta["depth"]
    assert len(outlined.holes) > len(plain.holes)  # the seams split the twindragons


def test_gosper_clusters_outlines_are_wider_than_the_seams() -> None:
    params = DragonsParams(dragon="gosper_clusters", tile_mm=20.0, width_mm=160.0, height_mm=140.0)
    holes = hole_geoms(params)
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=10.0)
    gaps = shapely.distance(holes[left[left < right]], holes[right[left < right]])
    assert gaps.min() == pytest.approx(params.line_mm, abs=0.3)
    assert (gaps >= CLUSTER_LINE * params.line_mm - 0.3).any()


def test_fudgeflake_is_three_terdragons() -> None:
    (flake,), _ = prototile_shapes("fudgeflake", 3)
    parts, _ = prototile_shapes("terdragon", 3)
    assert shapely.union_all(parts).symmetric_difference(flake).area == pytest.approx(0.0, abs=1e-9)
    assert sum(p.area for p in parts) == pytest.approx(flake.area, rel=1e-12)


def test_golden_dragon_ifs_matches_riddle() -> None:
    (first, zero), (second, one), (minus_second, minus_one) = golden_maps()
    assert GOLDEN_R**PHI + GOLDEN_R ** (2 * PHI) == pytest.approx(1.0)
    assert (first.real, first.imag) == pytest.approx((0.62367, 0.40337), abs=1e-5)
    assert (second.real, second.imag) == pytest.approx((-0.37633, 0.40337), abs=1e-5)
    assert (zero, one, minus_second, minus_one) == (0, 1, -second, -1)


@pytest.mark.parametrize("depth", [3, 6])
def test_golden_motif_has_half_turn_symmetry(depth: int) -> None:
    motif = golden_motif(depth)
    turned = affinity.rotate(motif, 180, origin=(0, 0))
    assert motif.symmetric_difference(turned).area < 1e-6 * motif.area


def test_golden_motifs_are_packed_line_width_apart() -> None:
    line = 2.0
    shapes = np.array(golden_shapes(25.0, 4, line, 0.8, (0.0, 0.0, 150.0, 150.0)))
    assert len(shapes) > 10
    left, right = shapely.STRtree(shapes).query(shapes, predicate="dwithin", distance=line - TOL)
    assert np.array_equal(left, right)
    # densely packed: some neighbour comes within twice the line width
    gaps = [shapes[0].distance(other) for other in shapes[1:]]
    assert min(gaps) < 2 * line


@pytest.mark.parametrize("depth", [2, 4, 6])
def test_levy_tapestry_is_fourfold_and_tiles_edge_to_edge(depth: int) -> None:
    segments, side, period = levy_motif(depth)
    assert side == 2 ** (depth // 2)
    assert np.all(np.abs(segments[:, 1] - segments[:, 0]).sum(axis=1) == 1)  # unit grid steps
    canon = {tuple(map(tuple, sorted(map(tuple, s)))) for s in segments.tolist()}
    turned = {tuple(sorted(((side - y, x) for x, y in s))) for s in canon}  # quarter turn about the square centre
    assert turned == canon
    xs = segments[..., 0]
    assert period == xs.max() - xs.min()
    # the outermost edge rows coincide when the copies are one period apart, so the copies are joined
    ys = segments[..., 1]
    top = {s for s in canon if s[0][1] == s[1][1] == ys.min()}
    bottom = {tuple((x, y - period) for x, y in s) for s in canon if s[0][1] == s[1][1] == ys.max()}
    assert top and top == bottom


@pytest.mark.parametrize("dragon", DRAGONS)
def test_auto_depth_is_the_deepest_with_wide_enough_cells(dragon: str) -> None:
    params = DragonsParams(dragon=dragon, **SMALL)
    depth = effective_depth(params)
    required = params.line_mm + params.min_gap_mm
    assert detail_mm(dragon, params.tile_mm, depth) >= required
    step = 2 if dragon == "levy_tapestry" else 1
    assert depth + step > MAX_DEPTH[dragon] or detail_mm(dragon, params.tile_mm, depth + step) < required + 0.4
    assert generated(params).meta["depth"] == depth


@pytest.mark.parametrize("dragon", DRAGONS)
def test_holes_are_separated_and_whole_tiles_by_line_width(dragon: str) -> None:
    params = DragonsParams(dragon=dragon, **SMALL)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    assert not any(h.interiors for h in holes)
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    inner = shapely.box(params.frame_mm, params.frame_mm, 80.0 - params.frame_mm, 60.0 - params.frame_mm)
    assert shapely.contains(inner, holes).all()


@pytest.mark.parametrize(
    "overrides",
    [
        {"line_mm": 1.0},
        {"tile_mm": 5.0},
        {"tile_mm": -3.0},
        {"depth": -1},
        {"depth": 1},
        {"depth": 9},
        {"dragon": "twindragon", "depth": MAX_DEPTH["twindragon"] + 1},
        {"dragon": "levy_tapestry", "depth": 5},
        {"dragon": "fudgeflake", "tile_mm": 15.0},
        {"dragon": "golden", "depth": 7},
        {"dragon": "gosper_islands", "depth": 3},
        {"dragon": "gosper_islands", "depth": MAX_DEPTH["gosper_islands"] + 1},
        {"dragon": "gosper_clusters", "tile_mm": 10.0},
        {"dragon": "twindragon_boundary", "depth": 1},
    ],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        generate(DragonsParams(**{**SMALL, **overrides}))


def test_too_deep_depth_suggests_a_working_one() -> None:
    with pytest.raises(ValueError, match=r"use depth <= 5"):
        generate(DragonsParams(dragon="twindragon", depth=7, **SMALL))
    with pytest.raises(ValueError, match=r"use depth <= 2"):
        generate(DragonsParams(dragon="gosper_islands", tile_mm=60.0, depth=3, **SMALL))


def test_huge_tiles_leave_too_little_material() -> None:
    with pytest.raises(ValueError, match=r"as material .*smaller tile_mm"):
        generate(DragonsParams(dragon="fudgeflake", tile_mm=400.0, line_mm=1.5, **SMALL))


@pytest.mark.parametrize(
    ("dragon", "depth"),
    [("twindragon", 2), ("terdragon", 2), ("levy_tapestry", 4), ("golden", 3), ("gosper_islands", 1), ("twindragon_boundary", 2)],
)
def test_explicit_shallow_depth_passes_validation(dragon: str, depth: int) -> None:
    pattern = generate(DragonsParams(dragon=dragon, depth=depth, **SMALL))
    assert pattern.meta["depth"] == depth
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("dragon", ["gosper_islands", "gosper_clusters"])
def test_larger_gosper_islands_fold_deeper_and_pass_validation(dragon: str) -> None:
    pattern = generate(DragonsParams(dragon=dragon, tile_mm=60.0, **SMALL))
    assert pattern.meta["depth"] == 2
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_meta_reports_effective_params() -> None:
    pattern = generated(DragonsParams(**SMALL))
    assert pattern.name == "dragons"
    assert pattern.meta == {
        "dragon": "twindragon",
        "tile_mm": 30.0,
        "line_mm": 1.8,
        "depth": 5,
        "holes": len(pattern.holes),
    }


@pytest.mark.parametrize("dragon", DRAGONS)
def test_dragon_passes_validation(dragon: str) -> None:
    pattern = generated(DragonsParams(dragon=dragon, **SMALL))
    assert pattern.meta["dragon"] == dragon
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    params = DragonsParams()
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)
