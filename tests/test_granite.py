import numpy as np
import pytest
import shapely
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.granite import GraniteParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
ROCKS = ["granite", "porphyry", "graphic", "diorite"]


def hole_geoms(params: GraniteParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def diameters(holes: np.ndarray) -> np.ndarray:
    """Equivalent-circle diameters of the holes."""
    return 2 * np.sqrt(shapely.area(holes) / np.pi)


def size_spread(holes: np.ndarray) -> float:
    """90th over 10th percentile of the equivalent diameters."""
    d = diameters(holes)
    return float(np.percentile(d, 90) / np.percentile(d, 10))


def straight_share(holes: np.ndarray, min_mm: float = 1.0) -> float:
    """Share of the outline length in straight edges of at least ``min_mm`` (rounded arcs are short chords)."""
    total = straight = 0.0
    for hole in holes:
        d = np.diff(np.array(hole.exterior.coords), axis=0)
        lengths = np.hypot(d[:, 0], d[:, 1])
        total += lengths.sum()
        straight += lengths[lengths >= min_mm].sum()
    return straight / total


def rectangles(holes: np.ndarray) -> np.ndarray:
    """Per hole: minimum rotated rectangle length, width, fill (hole area / rectangle area), long-axis angle mod pi."""
    rows = []
    for hole, rect in zip(holes, shapely.minimum_rotated_rectangle(holes), strict=True):
        xy = np.array(rect.exterior.coords)[:3]
        e1, e2 = xy[1] - xy[0], xy[2] - xy[1]
        l1, l2 = np.hypot(*e1), np.hypot(*e2)
        axis = e1 if l1 >= l2 else e2
        rows.append((max(l1, l2), min(l1, l2), hole.area / rect.area, np.arctan2(axis[1], axis[0]) % np.pi))
    return np.array(rows)


def elongated_axes(holes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Holes longer than 1.3 times their width, and their long-axis angles."""
    r = rectangles(holes)
    keep = r[:, 0] > 1.3 * r[:, 1]
    return holes[keep], r[keep, 3]


def neighbour_alignment(holes: np.ndarray, radius_mm: float = 10.0) -> float:
    """Mean cos(2 * angle difference) of elongated holes whose centroids are within ``radius_mm`` (1 = parallel)."""
    kept, angles = elongated_axes(holes)
    centres = shapely.centroid(kept)
    left, right = shapely.STRtree(centres).query(centres, predicate="dwithin", distance=radius_mm)
    pair = left < right
    return float(np.mean(np.cos(2 * (angles[left[pair]] - angles[right[pair]]))))


def global_alignment(holes: np.ndarray) -> float:
    """Resultant length of the doubled long-axis angles of all elongated holes (1 = one orientation everywhere)."""
    _, angles = elongated_axes(holes)
    return float(np.hypot(np.cos(2 * angles).mean(), np.sin(2 * angles).mean()))


def widest_black_mm(params: GraniteParams, dpi: float = 100) -> float:
    """Radius of the largest disc of black inside the frame (mafic clusters show as wide black patches)."""
    mask = rasterize(generate(params), dpi)
    frame = round(params.frame_mm * dpi / 25.4) + 2
    return float(ndimage.distance_transform_edt(mask[frame:-frame, frame:-frame]).max() * 25.4 / dpi)


def test_granite_grains_are_graded_angular_and_clustered() -> None:
    granite = GraniteParams(**SMALL)
    diorite = GraniteParams(**SMALL, rock="diorite")
    holes = hole_geoms(granite)
    # widely graded grains (measured spread 2.55-3.03 over seeds 0-3) versus nearly uniform diorite speckle (1.79-2.06)
    assert size_spread(holes) > 2.3
    assert size_spread(hole_geoms(diorite)) < 2.3
    # polygonal outlines with long straight faces (measured 0.63-0.66), not round blobs
    assert straight_share(holes) > 0.55
    # mafic clusters leave wide black patches (measured 7.3-12.0 mm) unlike the diorite pepper (4.8-5.4 mm)
    assert widest_black_mm(granite) > 6.0
    assert widest_black_mm(diorite) < 6.0


def test_granite_fuses_some_grains_into_interlocking_shapes() -> None:
    holes = hole_geoms(GraniteParams())
    solidity = shapely.area(holes) / shapely.area(shapely.convex_hull(holes))
    assert np.count_nonzero(solidity < 0.93) >= 30  # measured 70 (seed 0); plain power cells are all convex


def test_porphyry_scatters_laths_in_a_speckled_groundmass() -> None:
    holes = hole_geoms(GraniteParams(**SMALL, rock="porphyry"))
    r = rectangles(holes)
    laths = (r[:, 0] >= 6.0) & (r[:, 0] >= 1.8 * r[:, 1]) & (r[:, 2] > 0.85)
    assert np.count_nonzero(laths) >= 6  # measured 8-12 over seeds 0-3
    assert np.count_nonzero(shapely.area(holes) < 8.0) >= 20  # groundmass speckle, measured 29-35
    granite = rectangles(hole_geoms(GraniteParams(**SMALL)))
    assert np.count_nonzero((granite[:, 0] >= 6.0) & (granite[:, 0] >= 1.8 * granite[:, 1]) & (granite[:, 2] > 0.85)) < 4


def test_graphic_runes_share_one_orientation_per_domain() -> None:
    holes = hole_geoms(GraniteParams(rock="graphic"))
    # neighbouring runes are parallel (measured 0.65-0.78 over seeds 0-2; granite 0.02-0.05) ...
    assert neighbour_alignment(holes) > 0.5
    assert neighbour_alignment(hole_geoms(GraniteParams())) < 0.25
    # ... but the domains are turned differently, so the sheet as a whole has no single direction (0.24-0.34)
    assert global_alignment(holes) < 0.5
    # one domain fills the small sheet: one orientation throughout (measured 0.77-0.98)
    assert global_alignment(hole_geoms(GraniteParams(**SMALL, rock="graphic"))) > 0.6


def test_graphic_runes_are_wedges_and_angles() -> None:
    holes = hole_geoms(GraniteParams(**SMALL, rock="graphic"))
    solidity = shapely.area(holes) / shapely.area(shapely.convex_hull(holes))
    assert np.mean(solidity < 0.93) > 0.15  # L and chevron runes, measured 0.21-0.35; diorite speckles are convex
    assert straight_share(holes) > 0.55  # measured 0.64-0.67


def test_diorite_is_dense_uniform_small_speckle() -> None:
    holes = hole_geoms(GraniteParams(**SMALL, rock="diorite"))
    d = diameters(holes)
    assert len(holes) >= 50  # measured 62-69 over seeds 0-3
    assert np.percentile(d, 10) > 2.3 and np.percentile(d, 90) < 6.5  # measured 2.76-2.98 and 5.20-5.83 mm
    assert np.all(shapely.area(holes) / shapely.area(shapely.convex_hull(holes)) > 0.97)  # convex speckles
    assert straight_share(holes) > 0.45  # angular, measured 0.55-0.59


@pytest.mark.parametrize("rock", ROCKS)
def test_holes_are_separated_by_line_width(rock: str) -> None:
    params = GraniteParams(**SMALL, rock=rock)
    holes = hole_geoms(params)
    assert all(h.is_valid for h in holes)
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.0}, "line_mm"),
        ({"grain_mm": 2.5}, "grain_mm >= 2.9"),
        ({"rock": "porphyry", "grain_mm": 2.0}, "grain_mm >= 2.1"),
        ({"rock": "graphic", "grain_mm": 4.0}, "grain_mm >= 4.4"),
        ({"rock": "diorite", "grain_mm": 2.5}, "grain_mm >= 2.8"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(GraniteParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(GraniteParams(**SMALL, rock="porphyry", seed=3))
    assert pattern.name == "granite"
    assert pattern.meta == {
        "rock": "porphyry",
        "grain_mm": 5.0,
        "line_mm": 1.5,
        "seed": 3,
        "holes": len(pattern.holes),
    }


def test_seed_changes_the_slab() -> None:
    assert generate(GraniteParams(**SMALL, seed=0)).holes != generate(GraniteParams(**SMALL, seed=1)).holes


@pytest.mark.parametrize("rock", ROCKS)
def test_default_pattern_passes_validation(rock: str) -> None:
    p = GraniteParams(rock=rock)
    pattern = generate(p)
    report = validate(rasterize(pattern, 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("rock", ROCKS)
def test_small_rocks_pass_validation(rock: str) -> None:
    pattern = generate(GraniteParams(**SMALL, rock=rock))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
