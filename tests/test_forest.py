from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.forest import Canopy, ForestParams, _broadleaf, _conifer, _Tree, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
CANOPIES = get_args(Canopy)
INNER = (5.0, 5.0, 249.0, 246.0)
"""Inner rectangle of the default contest sheet."""


@cache
def sheet_holes(canopy: str) -> np.ndarray:
    """Holes of ``canopy`` on the default contest sheet (seed 0), shared between tests."""
    return np.array([ShapelyPolygon(h) for h in generate(ForestParams(canopy=canopy)).holes])


@cache
def sheet_material(canopy: str, dpi: int = 100) -> np.ndarray:
    """Material mask of ``canopy`` inside the frame of the default contest sheet (seed 0)."""
    mask = rasterize(generate(ForestParams(canopy=canopy)), dpi)
    frame = round(5.0 / 25.4 * dpi)
    return mask[frame:-frame, frame:-frame]


def hole_geoms(params: ForestParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def star_shares(holes: np.ndarray) -> tuple[float, float]:
    """Shares of the crowns (holes > 60 mm2) that are spiky (solidity < 0.8) and compact (solidity > 0.85)."""
    crowns = holes[shapely.area(holes) > 60]
    solidity = shapely.area(crowns) / shapely.area(shapely.convex_hull(crowns))
    return float((solidity < 0.8).mean()), float((solidity > 0.85).mean())


def neighbours(holes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance and direction (degrees mod 180) from every crown centre to its nearest neighbour."""
    centres = shapely.get_coordinates(shapely.centroid(holes[shapely.area(holes) > 20]))
    distance, index = cKDTree(centres).query(centres, 2)
    step = centres[index[:, 1]] - centres
    return distance[:, 1], np.degrees(np.arctan2(step[:, 1], step[:, 0])) % 180


def clearing_mm(canopy: str) -> float:
    """Radius of the largest black disk inside the frame: a clearing or meadow, or the widest gap."""
    return float(ndimage.distance_transform_edt(sheet_material(canopy)).max()) * 25.4 / 100


def nearest_gaps(holes: np.ndarray) -> np.ndarray:
    tree = shapely.STRtree(holes)
    gaps = np.full(len(holes), np.inf)
    for i, hole in enumerate(holes):
        near = [j for j in tree.query(hole, predicate="dwithin", distance=3.0).tolist() if j != i]
        if near:
            gaps[i] = shapely.distance(hole, holes[near]).min()
    return gaps


def test_conifers_are_stars_and_broadleaf_crowns_compact() -> None:
    conifer, _ = star_shares(sheet_holes("conifer"))
    deciduous_spiky, deciduous_compact = star_shares(sheet_holes("deciduous"))
    assert conifer > 0.75  # measured 0.88 (0.88-0.97 over seeds 0-3)
    assert deciduous_spiky < 0.12  # measured 0.02 (0.02-0.07)
    assert deciduous_compact > 0.6  # measured 0.72 (0.71-0.79)


def test_mixed_woodland_holds_both_kinds() -> None:
    spiky, compact = star_shares(sheet_holes("mixed"))
    assert 0.2 < spiky < 0.55  # measured 0.38 (0.34-0.41)
    assert compact > 0.3  # measured 0.44 (0.39-0.47)


def test_deciduous_canopy_is_closed() -> None:
    white = 1 - sheet_material("deciduous").mean()
    assert white > 0.66  # measured 0.72 (0.72 over seeds 0-3); conifer 0.52, plantation 0.43


def test_clearings_open_the_mixed_and_river_canopies() -> None:
    assert clearing_mm("mixed") > 7.0  # measured 12.2 (8.1-12.2 over seeds 0-3)
    assert clearing_mm("river") > 7.0  # measured 16.8 (9.2-16.8)
    assert clearing_mm("conifer") < 6.0  # measured 4.3 (4.3-5.2): no clearings
    assert clearing_mm("deciduous") < 6.0  # measured 4.0 (3.6-4.4)


def test_plantation_stands_in_rows() -> None:
    distance, direction = neighbours(sheet_holes("plantation"))
    counts, _ = np.histogram(direction, bins=9, range=(0, 180))
    assert counts.max() / counts.sum() > 0.85  # measured 0.995 (0.96-0.995): neighbours lie along the row
    assert distance.std() / distance.mean() < 0.15  # measured 0.08 (0.07-0.11): a regular pitch
    wild_distance, wild_direction = neighbours(sheet_holes("mixed"))
    wild, _ = np.histogram(wild_direction, bins=9, range=(0, 180))
    assert wild.max() / wild.sum() < 0.3  # measured 0.14 (0.14-0.19)
    assert wild_distance.std() / wild_distance.mean() > 0.2  # measured 0.23 (0.23-0.26)


def test_plantation_track_crosses_the_sheet() -> None:
    holes = sheet_holes("plantation")
    x0, y0, x1, y1 = shapely.bounds(holes[np.argmax(shapely.area(holes))])
    assert max(x1 - x0, y1 - y0) > 0.98 * (INNER[3] - INNER[1])  # measured 241 mm: edge to edge


def test_river_winds_from_top_to_bottom() -> None:
    holes = sheet_holes("river")
    river = holes[np.argmax(shapely.area(holes))]
    x0, y0, x1, y1 = river.bounds
    assert river.area > 3000  # measured 4419 mm2 (4113-4419); the largest mixed crown is 487 mm2
    assert y1 - y0 > 0.98 * (INNER[3] - INNER[1])  # measured 241 mm
    assert x1 - x0 > 4 * 14.0  # measured 104.9 mm (84-105): it meanders, wider than 4 river widths


@pytest.mark.parametrize("build", [_conifer, _broadleaf])
def test_creases_are_peninsulas_of_the_forest_floor(build) -> None:
    creases = 0
    for seed in range(20):
        tree = _Tree(0.0, 0.0, 12.0, "conifer" if build is _conifer else "broadleaf")
        crown, cuts = build(tree, 1.7, 1.5, np.random.default_rng(seed))
        for cut in cuts:
            assert cut.difference(crown).area > 0.5  # it opens onto the black outside the crown
            assert not cut.intersects(Point(0.0, 0.0).buffer(1.0))  # and leaves the crown centre white
        creases += len(cuts)
    assert creases >= 30  # measured 64 conifer, 67 broadleaf creases over 20 crowns


def test_larger_conifers_have_more_branch_tips() -> None:
    small, _ = _conifer(_Tree(0.0, 0.0, 4.0, "conifer"), 1.7, 1.5, np.random.default_rng(0))
    large, _ = _conifer(_Tree(0.0, 0.0, 12.0, "conifer"), 1.7, 1.5, np.random.default_rng(0))
    assert len(large.exterior.coords) > 2 * len(small.exterior.coords)  # 13 tips against 5


@pytest.mark.parametrize("canopy", CANOPIES)
def test_holes_are_separated(canopy: str) -> None:
    holes = hole_geoms(ForestParams(canopy=canopy, **SMALL))
    assert shapely.is_valid(holes).all()
    assert nearest_gaps(holes).min() >= 1.5 - TOL


def test_seed_changes_layout() -> None:
    a = generate(ForestParams(seed=1, **SMALL)).holes
    assert generate(ForestParams(seed=1, **SMALL)).holes == a
    assert generate(ForestParams(seed=2, **SMALL)).holes != a


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"gap_mm": 1.0}, "gap_mm >= 1.5"),
        ({"crown_mm": 5.0}, "crown_mm >= 5.5"),
        ({"crown_mm": 30.0}, "crown_mm <= 25"),
        ({"river_mm": 1.0}, "river_mm >= 1.6"),
        ({"track_mm": 1.5}, "track_mm >= 1.6"),
        ({"river_mm": 20.0}, "river_mm <= 16.6667"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(ForestParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(ForestParams(**SMALL, canopy="river", seed=3))
    assert pattern.name == "forest"
    trees = pattern.meta["trees"]
    assert isinstance(trees, int) and trees > 0
    assert pattern.meta == {
        "canopy": "river",
        "crown_mm": 16.0,
        "gap_mm": 1.5,
        "river_mm": 14.0,
        "track_mm": 6.0,
        "seed": 3,
        "trees": trees,
        "holes": len(pattern.holes),
    }
    assert generate(ForestParams(**SMALL, crown_mm=12.0)).meta["crown_mm"] == 12.0


@pytest.mark.parametrize("canopy", CANOPIES)
def test_default_sheet_passes_validation(canopy: str) -> None:
    pattern = generate(ForestParams(canopy=canopy))
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("canopy", CANOPIES)
def test_small_canopies_pass_validation(canopy: str) -> None:
    pattern = generate(ForestParams(canopy=canopy, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
