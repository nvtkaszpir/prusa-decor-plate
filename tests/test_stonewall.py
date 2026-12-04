import numpy as np
import pytest
import shapely
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.stonewall import ARC_CHORD, ASHLAR_COURSE, BOND_CLEAR, StonewallParams, generate
from decor_plate.validate import validate

MASONRY = ["ashlar", "rubble", "cobble", "flagstone", "drystone", "opus_incertum"]


def holes(params: StonewallParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(params).holes]


def min_pair_distance(hs: list[ShapelyPolygon]) -> float:
    geoms = np.array(hs, dtype=object)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=5.0)
    return min(hs[a].distance(hs[b]) for a, b in zip(left, right) if a < b)


def interior(hs: list[ShapelyPolygon], p: StonewallParams, margin: float = 15.0) -> list[ShapelyPolygon]:
    """Holes away from the frame (edge stones are cut by the frame)."""
    return [
        h for h in hs
        if h.bounds[0] > margin and h.bounds[1] > margin
        and h.bounds[2] < p.width_mm - margin and h.bounds[3] < p.height_mm - margin
    ]


def interior_areas(hs: list[ShapelyPolygon], p: StonewallParams) -> np.ndarray:
    return np.array([h.area for h in interior(hs, p)])


def rounded_share(h: ShapelyPolygon, radius: float) -> float:
    """Share of the hole kept by an opening with ``radius``: 1 for well-rounded stones, less for sharp corners."""
    return h.buffer(-radius).buffer(radius, quad_segs=16).area / h.area


@pytest.mark.parametrize("masonry", MASONRY)
def test_masonry_passes_validation(masonry: str) -> None:
    params = StonewallParams(masonry=masonry, width_mm=80.0, height_mm=60.0)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(StonewallParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("masonry", MASONRY)
def test_neighbouring_stones_are_one_joint_apart(masonry: str) -> None:
    hs = holes(StonewallParams(masonry=masonry, joint_mm=2.5))
    assert min_pair_distance(hs) >= 2.5 - 0.01


def test_ashlar_is_rectangular_stones_with_crossed_joints() -> None:
    p = StonewallParams()
    hs = holes(p)
    assert all(h.area >= 0.99 * h.envelope.area for h in hs)
    stacked = crossed = 0
    for a in hs:
        for b in hs:
            ax0, ay0, ax1, ay1 = a.bounds
            bx0, by0, bx1, by1 = b.bounds
            if abs(by0 - ay1 - p.joint_mm) > 0.05 or bx0 >= ax1 or ax0 >= bx1:
                continue  # b is not directly below a
            if (ax0, ax1) == (bx0, bx1):
                stacked += 1  # two thin stones laid in place of one
                continue
            j = p.joint_mm / 2
            above, below = (ax0 - j, ax1 + j), (bx0 - j, bx1 + j)  # joint centre lines
            inside = (p.frame_mm + 1.0, p.width_mm - p.frame_mm - 1.0)
            ends = [abs(ea - eb) for ea in above for eb in below if inside[0] < min(ea, eb) and max(ea, eb) < inside[1]]
            assert min(ends) >= BOND_CLEAR * ASHLAR_COURSE[0] * p.stone_mm - 0.01
            crossed += 1
    assert stacked >= 2
    assert crossed > 50


def test_rubble_is_rounded_stones_of_mixed_size() -> None:
    p = StonewallParams(masonry="rubble")
    hs = holes(p)
    areas = interior_areas(hs, p)
    assert np.percentile(areas, 90) > 5 * np.percentile(areas, 10)
    big = [h for h in interior(hs, p) if h.area > np.median(areas)]
    assert all(rounded_share(h, 2.5) > 0.98 for h in big)


def test_cobble_setts_are_even_and_meet_at_column_seams() -> None:
    p = StonewallParams(masonry="cobble")
    hs = holes(p)
    areas = interior_areas(hs, p)
    assert np.percentile(areas, 90) < 3 * np.percentile(areas, 10)
    for k in (-1, 0):  # vertical seams between the arc columns either side of the centre
        x = p.width_mm / 2 + (k + 0.5) * ARC_CHORD * p.stone_mm
        seam = LineString([(x, 0.0), (x, p.height_mm)])
        assert min(h.distance(seam) for h in hs) >= p.joint_mm / 2 - 0.01
    angles = [
        np.degrees(np.arctan2(*np.diff(np.asarray(h.minimum_rotated_rectangle.exterior.coords)[:2], axis=0)[0][::-1]))
        % 90
        for h in hs
    ]
    tilts = [min(a, 90 - a) for a in angles]
    assert max(tilts) > 20  # setts follow the arcs instead of horizontal rows


def test_flagstone_is_large_straight_cut_flags() -> None:
    p = StonewallParams(masonry="flagstone")
    hs = holes(p)
    assert all(h.area >= 0.99 * h.convex_hull.area for h in hs)
    big = [h for h in hs if h.area > 200]
    assert np.mean([rounded_share(h, 2.5) for h in big]) < 0.985  # angular, not rounded
    opus = holes(StonewallParams(masonry="opus_incertum"))
    assert np.median([h.area for h in hs]) > 1.5 * np.median([h.area for h in opus])


def test_drystone_has_chinking_stones_and_larger_stones_at_the_foot() -> None:
    p = StonewallParams(masonry="drystone")
    hs = holes(p)
    median = np.median([h.area for h in hs])
    chinks = [h for h in hs if h.area < 0.15 * median]
    assert len(chinks) >= 10
    stones = [h for h in hs if h.area >= 0.3 * median]
    top = [h.bounds[3] - h.bounds[1] for h in stones if h.centroid.y < p.height_mm / 4]
    foot = [h.bounds[3] - h.bounds[1] for h in stones if h.centroid.y > 3 * p.height_mm / 4]
    assert np.median(foot) > 1.15 * np.median(top)


def test_opus_incertum_is_similar_small_polygons() -> None:
    p = StonewallParams(masonry="opus_incertum")
    hs = holes(p)
    areas = interior_areas(hs, p)
    assert np.percentile(areas, 90) < 2.5 * np.percentile(areas, 10)
    assert all(h.area >= 0.99 * h.convex_hull.area for h in hs)
    assert np.median(areas) < (0.9 * p.stone_mm) ** 2


@pytest.mark.parametrize("masonry", MASONRY)
def test_masonry_is_deterministic_and_seeded(masonry: str) -> None:
    a = generate(StonewallParams(masonry=masonry, seed=3))
    assert a == generate(StonewallParams(masonry=masonry, seed=3))
    assert a.holes != generate(StonewallParams(masonry=masonry, seed=4)).holes


@pytest.mark.parametrize("seed", range(1, 4))
@pytest.mark.parametrize("masonry", MASONRY)
def test_seed_sweep(masonry: str, seed: int) -> None:
    params = StonewallParams(masonry=masonry, stone_mm=16.0, seed=seed, width_mm=80.0, height_mm=60.0)
    try:
        pattern = generate(params)
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"joint_mm": 1.0}, "joint_mm"),
        ({"stone_mm": 6.0}, "too small"),
        ({"masonry": "drystone", "stone_mm": 10.0}, "too small"),
        ({"stone_mm": 30.0, "width_mm": 80.0, "height_mm": 60.0}, "too large"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(StonewallParams(**overrides))


def test_meta_reports_effective_params() -> None:
    meta = generate(StonewallParams(masonry="cobble", stone_mm=18.0)).meta
    assert meta["masonry"] == "cobble"
    assert meta["stone_mm"] == 18.0
    assert meta["joint_mm"] == 2.0
    assert meta["seed"] == 0
