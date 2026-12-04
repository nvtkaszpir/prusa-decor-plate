import math
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import fillet_radius
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.squarepack import (
    DUIJVESTIJN_SIDE,
    Packing,
    SquarepackParams,
    _Packer,
    _spirals,
    duijvestijn,
    generate,
)
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
PACKINGS: tuple[str, ...] = get_args(Packing)


def holes_of(params: SquarepackParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def roundness(holes: np.ndarray) -> np.ndarray:
    """Isoperimetric ratio: ~0.6 for equilateral triangles, ~0.79 for squares (rounded corners raise both)."""
    return 4 * math.pi * shapely.area(holes) / shapely.length(holes) ** 2


@pytest.mark.parametrize("packing", PACKINGS)
def test_small_pattern_validates(packing: str) -> None:
    report = validate(rasterize(generate(SquarepackParams(packing=packing, **SMALL)), 200), 200, **SMALL)  # type: ignore[arg-type]
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    report = validate(rasterize(generate(SquarepackParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("packing", PACKINGS)
def test_holes_are_inside_separated_by_the_gap_and_wide_enough(packing: str) -> None:
    params = SquarepackParams(packing=packing, **SMALL)  # type: ignore[arg-type]
    holes = holes_of(params)
    assert len(holes) >= 8
    assert shapely.is_valid(holes).all()
    allowed = shapely.box(5.0, 5.0, 75.0, 55.0).buffer(-params.gap_mm / 2 + TOL, join_style="mitre")
    assert shapely.covers(allowed, holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.gap_mm - TOL)
    assert np.array_equal(left, right)
    assert not shapely.is_empty(shapely.buffer(holes, -(params.min_gap_mm / 2 - TOL))).any()
    sides = np.sqrt(shapely.area(holes))
    assert sides.max() > 2 * sides.min()  # several size levels


def test_duijvestijn_dissection_tiles_its_square_exactly() -> None:
    squares = duijvestijn()
    sides = [s for _, _, s in squares]
    assert len(sides) == len(set(sides)) == 21  # perfect: all different
    assert sum(s * s for s in sides) == DUIJVESTIJN_SIDE**2
    boxes = [shapely.box(x, y, x + s, y + s) for x, y, s in squares]
    whole = shapely.box(0, 0, DUIJVESTIJN_SIDE, DUIJVESTIJN_SIDE)
    assert all(whole.covers(b) for b in boxes)
    assert shapely.union_all(boxes).area == pytest.approx(DUIJVESTIJN_SIDE**2)
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert a.intersection(b).area == 0


@pytest.mark.parametrize("seed", range(3))
def test_squared_square_holes_are_the_dissection_inset_by_half_the_gap(seed: int) -> None:
    # inner area 112 x 112 mm and max_mm + gap_mm = 50: one unscaled tile, nothing clipped
    params = SquarepackParams(packing="squared_square", max_mm=48.2, width_mm=122.0, height_mm=122.0, seed=seed)
    half, n = params.gap_mm / 2, DUIJVESTIJN_SIDE
    got = {tuple(np.round(b, 2)) for b in shapely.bounds(holes_of(params))}
    kept = [(x, y, s) for x, y, s in duijvestijn() if s - params.gap_mm >= params.min_mm]
    symmetries = []
    for flip_x in (False, True):
        for flip_y in (False, True):
            for transpose in (False, True):
                cells = set()
                for x, y, s in kept:
                    u, v = (n - x - s if flip_x else x), (n - y - s if flip_y else y)
                    u, v = (v, u) if transpose else (u, v)
                    cells.add(tuple(np.round((5 + u + half, 5 + v + half, 5 + u + s - half, 5 + v + s - half), 2)))
                symmetries.append(cells)
    assert len(got) == len(kept)
    assert got in symmetries


@pytest.mark.parametrize("packing", ["random_squares", "squared_square"])
def test_axis_aligned_packings_cut_squares(packing: str) -> None:
    params = SquarepackParams(packing=packing)  # type: ignore[arg-type]
    holes = holes_of(params)
    bounds = shapely.bounds(holes)
    box_area = (bounds[:, 2] - bounds[:, 0]) * (bounds[:, 3] - bounds[:, 1])
    fillets = (4 - math.pi) * fillet_radius(0.0, params.min_gap_mm) ** 2
    assert (box_area - shapely.area(holes) < fillets + 0.05).all()  # rectangles up to their rounded corners
    if packing == "random_squares":
        assert np.allclose(bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1], atol=TOL)
        assert len(np.unique(np.round(bounds[:, 2] - bounds[:, 0], 2))) >= 8  # all size levels


def test_rotated_squares_take_many_angles() -> None:
    holes = holes_of(SquarepackParams(packing="rotated_squares"))
    assert (roundness(holes) > 0.75).all()
    angles = []
    for hole in holes:
        ring = np.array(shapely.oriented_envelope(hole).exterior.coords)
        dx, dy = ring[1] - ring[0]
        angles.append(math.degrees(math.atan2(dy, dx)) % 90)
    assert len(np.unique(np.round(angles))) >= 30


def test_triangles_point_up_or_down() -> None:
    holes = holes_of(SquarepackParams(packing="triangles"))
    holes = holes[shapely.area(holes) > 60.0]  # the fillets round the smaller triangles towards dots
    assert len(holes) >= 30
    assert (roundness(holes) < 0.72).all()
    bounds = shapely.bounds(holes)
    centroid_y = shapely.get_y(shapely.centroid(holes))
    rel = (centroid_y - bounds[:, 1]) / (bounds[:, 3] - bounds[:, 1])  # 2/3 pointing up, 1/3 pointing down
    up, down = np.abs(rel - 2 / 3) < 0.05, np.abs(rel - 1 / 3) < 0.05
    assert (up | down).all()
    assert up.sum() > len(holes) / 4 and down.sum() > len(holes) / 4


def test_spiral_squares_grow_with_the_distance_from_the_tile_centre() -> None:
    params = SquarepackParams(packing="spiral_squares")
    packer = _Packer((5.9, 5.9, 248.1, 245.1), params.gap_mm)
    tiles = _spirals(params, packer, np.random.default_rng(0))
    assert tiles == 4
    largest = params.max_mm / 2
    radius = (245.1 - 5.9) / 4
    count = 0
    for verts in packer.holes:
        cx, cy = verts.mean(axis=0)
        tx = 5.9 + (242.2 / 4) * (1 + 2 * int((cx - 5.9) // (242.2 / 2)))
        ty = 5.9 + (239.2 / 4) * (1 + 2 * int((cy - 5.9) // (239.2 / 2)))
        r = math.hypot(cx - tx, cy - ty)
        side = float(np.hypot(*(verts[1] - verts[0])))
        assert side == pytest.approx(params.min_mm + (largest - params.min_mm) * min(1.0, r / radius), abs=0.05)
        count += 1
    assert count >= 100  # several turns per tile


def test_deterministic_per_seed_and_packings_differ() -> None:
    a = generate(SquarepackParams(**SMALL))  # type: ignore[arg-type]
    assert a == generate(SquarepackParams(**SMALL))  # type: ignore[arg-type]
    assert a.holes != generate(SquarepackParams(seed=1, **SMALL)).holes  # type: ignore[arg-type]
    patterns = {generate(SquarepackParams(packing=k, **SMALL)).holes for k in PACKINGS}  # type: ignore[arg-type]
    assert len(patterns) == len(PACKINGS)


@pytest.mark.parametrize("packing", PACKINGS)
@pytest.mark.parametrize("seed", range(1, 5))
def test_seed_sweep_is_valid_or_raises(packing: str, seed: int) -> None:
    params = SquarepackParams(packing=packing, seed=seed, max_mm=6.0 * seed, gap_mm=1.5 + 0.3 * seed, **SMALL)  # type: ignore[arg-type]
    try:
        pattern = generate(params)
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"gap_mm": 1.0}, "min_feature"),
        ({"min_mm": 1.0}, "min_mm >= 1.6"),
        ({"packing": "triangles", "min_mm": 2.0}, "min_mm >= 2.7"),
        ({"max_mm": 2.0}, "max_mm >= 3"),
        ({"gap_mm": 30.0, "max_mm": 3.0}, "material"),
        ({"packing": "squared_square", "max_mm": 3.0}, "material"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(SquarepackParams(**{**SMALL, **override}))  # type: ignore[arg-type]


def test_default_meta() -> None:
    pattern = generate(SquarepackParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "squarepack")
    assert pattern.meta["packing"] == "random_squares"
    assert pattern.meta["max_mm"] == 30.0
    assert pattern.meta["holes"] == len(pattern.holes)
