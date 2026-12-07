import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.concrete import CRACK_CLEAR_MM, ConcreteParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
FINISHES = ["polished", "exposed", "aerated", "cracked"]


@cache
def sheet_holes(finish: str) -> np.ndarray:
    """Holes of ``finish`` on the default contest sheet (seed 0), shared between tests."""
    return np.array([ShapelyPolygon(h) for h in generate(ConcreteParams(finish=finish)).holes])


def hole_geoms(params: ConcreteParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def interior(holes: np.ndarray, margin: float = 10.0) -> np.ndarray:
    """Holes away from the frame of the default sheet (edge stones are cut by the frame)."""
    p = ConcreteParams()
    b = shapely.bounds(holes)
    keep = (b[:, 0] > margin) & (b[:, 1] > margin) & (b[:, 2] < p.width_mm - margin) & (b[:, 3] < p.height_mm - margin)
    return holes[keep]


def diameters(holes: np.ndarray) -> np.ndarray:
    """Equivalent-circle diameters."""
    return 2 * np.sqrt(shapely.area(holes) / math.pi)


def straight_share(hole: ShapelyPolygon, segment_mm: float = 2.0) -> float:
    """Share of the outline made of straight edges longer than ``segment_mm``: high for crushed stone, 0 for smooth pebbles."""
    pts = np.array(hole.exterior.coords)
    lengths = np.hypot(*np.diff(pts, axis=0).T)
    return lengths[lengths > segment_mm].sum() / lengths.sum()


def roundness(holes: np.ndarray) -> np.ndarray:
    """Isoperimetric quotient: 1 for a circle."""
    return 4 * math.pi * shapely.area(holes) / shapely.length(holes) ** 2


def nearest_gaps(holes: np.ndarray, reach: float = 5.0) -> np.ndarray:
    """Distance from every hole to its nearest neighbour (inf when none is within ``reach``)."""
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=reach)
    other = left != right
    gaps = np.full(len(holes), np.inf)
    np.minimum.at(gaps, left[other], shapely.distance(holes[left[other]], holes[right[other]]))
    return gaps


def short_side(hole: ShapelyPolygon) -> float:
    pts = np.array(hole.minimum_rotated_rectangle.exterior.coords)
    return float(np.hypot(*np.diff(pts, axis=0).T)[:2].min())


def thin(holes: np.ndarray) -> np.ndarray:
    """Holes much longer than wide (perimeter squared over area > 30, a 20 x 2 mm dash is about 48, a circle 12.6)."""
    return shapely.length(holes) ** 2 / shapely.area(holes) > 30


def test_polished_aggregate_is_angular_and_graded() -> None:
    holes = interior(sheet_holes("polished"))
    large = holes[shapely.area(holes) > 40]
    assert np.mean([straight_share(h) for h in large]) > 0.6  # measured 0.82
    d = diameters(holes)
    sand, medium, coarse = (d < 3).sum(), ((d >= 3) & (d < 8)).sum(), (d >= 8).sum()
    assert coarse >= 50  # measured 96-100
    assert medium > 2 * coarse  # measured 378-396 vs 96-100
    assert sand > 1.5 * medium  # measured 887-936


def test_exposed_pebbles_are_round_and_tightly_packed() -> None:
    holes = sheet_holes("exposed")
    inner = interior(holes)
    large = inner[shapely.area(inner) > 40]
    assert max(straight_share(h) for h in large) < 0.05  # measured 0.0
    assert np.median(roundness(large)) > 0.9  # measured 0.95
    polished = interior(sheet_holes("polished"))
    assert np.median(roundness(polished[shapely.area(polished) > 40])) < 0.9  # measured 0.84
    assert diameters(inner).min() > 2.9  # pebbles start at 3 mm; measured 3.0
    paste = ConcreteParams().paste_mm
    assert np.median(nearest_gaps(holes)) < paste + 0.05  # measured 1.502; polished 1.75
    assert np.median(nearest_gaps(sheet_holes("polished"))) > paste + 0.1
    inner_area = (254.0 - 10.0) * (251.0 - 10.0)
    assert shapely.area(holes).sum() / inner_area > 0.45  # measured 0.52; polished 0.38


def test_aerated_bubbles_are_round_with_power_law_sizes() -> None:
    holes = interior(sheet_holes("aerated"))
    assert roundness(holes).min() > 0.97  # measured 0.997
    d = diameters(holes)
    assert d.max() <= 6.0 + TOL  # aggregate_mm default of aerated
    assert np.percentile(d, 95) / np.percentile(d, 5) > 2.5  # measured 2.9
    assert (d < 3).mean() > 0.55  # measured 0.69: many small, few large


def test_cracked_slab_has_dashed_cracks_clear_of_the_stones() -> None:
    pattern = generate(ConcreteParams(finish="cracked"))
    holes = np.array([ShapelyPolygon(h) for h in pattern.holes])
    count = pattern.meta["cracks"]
    cracks, stones = holes[:count], holes[count:]
    assert count >= 50  # measured 83-91
    assert thin(holes).sum() >= 50  # measured 75-78
    assert not thin(sheet_holes("polished")).any()
    assert not thin(stones).any()
    paste = ConcreteParams().paste_mm
    assert min(shapely.distance(stones, c).min() for c in cracks) >= paste + CRACK_CLEAR_MM - TOL  # measured 3.50
    assert len(stones) < 0.6 * len(sheet_holes("polished"))  # fewer stones: measured 741 vs 1580
    assert max(short_side(h) for h in stones) <= 10.0 + TOL  # smaller stones: cracked default aggregate_mm


@pytest.mark.parametrize("finish", FINISHES)
def test_holes_are_separated_by_paste(finish: str) -> None:
    holes = hole_geoms(ConcreteParams(finish=finish, paste_mm=2.0, **SMALL))
    assert shapely.is_valid(holes).all()
    assert nearest_gaps(holes).min() >= 2.0 - TOL  # measured 2.0009-2.044


def test_aggregate_mm_caps_stone_width() -> None:
    capped = hole_geoms(ConcreteParams(aggregate_mm=8.0, **SMALL))
    assert max(short_side(h) for h in capped) <= 8.0 + TOL  # measured 6.0-6.6
    default = hole_geoms(ConcreteParams(**SMALL))
    assert max(short_side(h) for h in default) > 8.0  # measured 10.1-13.3


def test_seed_changes_layout() -> None:
    a = generate(ConcreteParams(seed=1, **SMALL)).holes
    assert generate(ConcreteParams(seed=1, **SMALL)).holes == a
    assert generate(ConcreteParams(seed=2, **SMALL)).holes != a


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"paste_mm": 1.0}, "paste_mm >= 1.5"),
        ({"bridge_mm": 1.0}, "bridge_mm >= 1.5"),
        ({"crack_mm": 1.0}, "crack_mm >= 1.6"),
        ({"aggregate_mm": -1.0}, "aggregate_mm must be >= 0"),
        ({"aggregate_mm": 2.0}, "aggregate_mm >= 3.3"),
        ({"crack_cell_mm": 20.0}, "crack_cell_mm >= 40"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(ConcreteParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(ConcreteParams(**SMALL, finish="cracked", seed=3))
    assert pattern.name == "concrete"
    assert pattern.meta == {
        "finish": "cracked",
        "aggregate_mm": 10.0,
        "paste_mm": 1.5,
        "crack_mm": 2.0,
        "bridge_mm": 2.0,
        "crack_cell_mm": 50.0,
        "seed": 3,
        "cracks": pattern.meta["cracks"],
        "stones": len(pattern.holes) - pattern.meta["cracks"],
        "holes": len(pattern.holes),
    }
    assert pattern.meta["cracks"] > 0
    assert generate(ConcreteParams(**SMALL, aggregate_mm=9.0)).meta["aggregate_mm"] == 9.0


def test_default_pattern_passes_validation() -> None:
    p = ConcreteParams()
    pattern = generate(p)
    report = validate(rasterize(pattern, 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("finish", FINISHES)
def test_small_finishes_pass_validation(finish: str) -> None:
    pattern = generate(ConcreteParams(finish=finish, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
