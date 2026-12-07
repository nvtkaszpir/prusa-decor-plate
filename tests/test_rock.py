from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely import Point, box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds
from decor_plate.render import rasterize
from decor_plate.rock import BRECCIA_SEAM_MM, Kind, RockParams, _crack, _veins, generate
from decor_plate.spec import Pattern
from decor_plate.validate import validate, validate_vector

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
KINDS = get_args(Kind)


@cache
def pattern(kind: str, seed: int = 0) -> Pattern:
    """Default contest sheet; cached because several tests measure the same patterns."""
    return generate(RockParams(kind=kind, seed=seed))


def holes(kind: str, seed: int = 0) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in pattern(kind, seed).holes]


def rect_shape(hole: ShapelyPolygon) -> tuple[float, float, float]:
    """Long side, aspect ratio and long-side direction (degrees mod 180) of the minimum rotated rectangle."""
    c = np.array(hole.minimum_rotated_rectangle.exterior.coords)[:3]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    long, short = (e1, e2) if np.hypot(*e1) >= np.hypot(*e2) else (e2, e1)
    return float(np.hypot(*long)), float(np.hypot(*long) / max(np.hypot(*short), 1e-9)), float(np.degrees(np.arctan2(long[1], long[0])) % 180)


def straight_share(hole: ShapelyPolygon, min_mm: float = 3.0) -> float:
    """Share of the outline made of straight edges at least ``min_mm`` long."""
    d = np.diff(np.array(hole.exterior.coords), axis=0)
    lengths = np.hypot(d[:, 0], d[:, 1])
    return float(lengths[lengths >= min_mm].sum() / lengths.sum())


def long_seams(shapes: list[ShapelyPolygon], within_mm: float = 2.4, min_mm: float = 6.0) -> int:
    """Pairs of holes facing each other closer than ``within_mm`` along at least ``min_mm`` of outline."""
    left, right = shapely.STRtree(shapes).query(shapes, predicate="dwithin", distance=within_mm)
    return sum(
        1
        for a, b in zip(left.tolist(), right.tolist(), strict=True)
        if a < b and shapes[a].exterior.intersection(shapes[b].buffer(within_mm)).length >= min_mm
    )


def inner_white(p: Pattern, dpi: float = 100) -> np.ndarray:
    frame = round(5.0 * dpi / 25.4)
    return ~rasterize(p, dpi)[frame:-frame, frame:-frame]


def tile_fractions(white: np.ndarray, n: int = 4) -> np.ndarray:
    h, w = white.shape
    return np.array([[white[i * h // n : (i + 1) * h // n, j * w // n : (j + 1) * w // n].mean() for j in range(n)] for i in range(n)])


def orientations(shapes: list[ShapelyPolygon]) -> tuple[np.ndarray, np.ndarray]:
    """Centroids and long-axis directions (degrees) of the elongated holes (area > 4 mm2, aspect > 1.4)."""
    picked = [(h.centroid.x, h.centroid.y, rect_shape(h)) for h in shapes if h.area > 4]
    picked = [(x, y, angle) for x, y, (_, aspect, angle) in picked if aspect > 1.4]
    return np.array([(x, y) for x, y, _ in picked]), np.array([a for *_, a in picked])


def neighbour_misalignment(shapes: list[ShapelyPolygon], radius_mm: float = 12.0) -> float:
    """Mean direction difference (degrees) between elongated holes whose centroids are < ``radius_mm`` apart."""
    xy, angle = orientations(shapes)
    distance = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    i, j = np.nonzero((distance < radius_mm) & (distance > 0))
    return float(np.abs((angle[i] - angle[j] + 90) % 180 - 90).mean())


def test_breccia_clasts_are_angular_and_poorly_sorted() -> None:
    breccia = holes("breccia")
    clasts = [h for h in breccia if h.area > 20]
    # Measured: breccia 0.71-0.76 (seeds 0-2), vesicular bubbles 0.0.
    assert np.median([straight_share(h) for h in clasts]) > 0.5
    assert np.median([straight_share(h) for h in holes("vesicular") if h.area > 20]) < 0.1
    largest = max(h.area for h in breccia)
    assert np.sqrt(4 * largest / np.pi) > 15  # measured 18.8-20.7 mm
    assert sum(h.area < 8 for h in breccia) >= 25  # small chips between the clasts, measured 42-45


def test_breccia_cracks_leave_fitting_fragments() -> None:
    params = RockParams()
    shard = box(-10, -10, 10, 10)
    for seed in range(6):
        parts = list(getattr(_crack(shard, 10.0, params, np.random.default_rng(seed)), "geoms", []))
        assert len(parts) >= 2
        seam = min(a.distance(b) for i, a in enumerate(parts) for b in parts[i + 1 :])
        assert params.line_mm <= seam <= params.line_mm + BRECCIA_SEAM_MM[1] + 0.1  # measured 1.76-2.15 mm
        assert sum(q.area for q in parts) > 0.8 * shard.area  # measured 0.88-0.90
    # Fragments face each other along long parallel seams: measured 30-41 (seeds 0-2) vs 0-1 for bubbles.
    assert long_seams(holes("breccia")) >= 20
    assert long_seams(holes("vesicular")) <= 3


def test_travertine_pores_are_flat_and_layered() -> None:
    shapes = [rect_shape(h) for h in holes("travertine") if h.area > 5]
    aspect = np.array([s[1] for s in shapes])
    angle = np.array([s[2] for s in shapes])
    assert np.median(aspect) > 3  # measured 4.5-5.1
    tilt = np.abs((angle[aspect > 2] + 90) % 180 - 90)
    assert np.mean(tilt < 20) > 0.9  # measured 1.0
    white = inner_white(pattern("travertine"))
    # Porous and solid layers alternate down the sheet, not across it: measured 3.6-4.9 (breccia 0.8-1.0).
    assert white.mean(axis=1).std() > 2.5 * white.mean(axis=0).std()


def test_marble_veins_are_long_and_forked() -> None:
    veins = holes("marble")
    # Thin, long holes: perimeter^2 / area, measured median 38-48 (breccia 15, vesicular 13.5).
    assert np.median([h.length**2 / h.area for h in veins]) > 25
    p = RockParams(kind="marble")
    branches = _veins(p, inner_bounds(p.width_mm, p.height_mm, p.frame_mm), np.random.default_rng(p.seed))
    assert sum(b.depth == 0 for b in branches) >= 3
    tree = shapely.STRtree(veins)
    forked = {
        int(i)
        for b in branches
        if b.depth > 0 and len(b.points) > 4
        for i in tree.query(Point(b.points[0]), predicate="intersects")
        if veins[i].contains(Point(b.points[4]))
    }
    assert len(forked) >= 0.3 * len(veins)  # holes holding a fork, measured 0.46-0.53


def test_gneiss_bands_follow_the_foliation_around_augen() -> None:
    shapes = holes("gneiss")
    total = along = 0.0
    for hole in shapes:
        d = np.diff(np.array(hole.exterior.coords), axis=0)
        lengths = np.hypot(d[:, 0], d[:, 1])
        tilt = np.abs((np.degrees(np.arctan2(d[:, 1], d[:, 0])) + 90) % 180 - 90)
        total += lengths.sum()
        along += lengths[tilt <= 30].sum()
    assert along / total > 0.6  # outline within 30 degrees of horizontal, measured 0.71-0.78
    assert np.median([rect_shape(h)[0] for h in shapes]) > 20  # long band dashes, measured 31 mm
    lenses = [h for h in shapes if h.area > 25 and 1.5 < rect_shape(h)[1] < 4 and h.area / h.convex_hull.area > 0.93]
    assert len(lenses) >= 10  # augen, measured 19-21 (18 placed)


def test_vesicular_bubbles_follow_a_curving_flow() -> None:
    bubbles = holes("vesicular")
    # Neighbours stretched alike, measured 3.8-5.4 degrees (breccia 30-34).
    assert neighbour_misalignment(bubbles) < 12
    _, angle = orientations(bubbles)
    # ...but the flow turns across the sheet: resultant of doubled angles, measured 0.72-0.83 (travertine 0.97).
    assert abs(np.mean(np.exp(2j * np.radians(angle)))) < 0.9
    areas = np.array([h.area for h in bubbles])
    assert areas.max() > 10 * np.median(areas)  # measured 17-19
    # Denser zones: spread of 4 x 4 tile white fractions, measured 0.073-0.090 (breccia 0.023-0.039).
    assert tile_fractions(inner_white(pattern("vesicular"))).std() > 0.06


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.0}, "line_mm >= 1.5"),
        ({"band_mm": 1.2}, "band_mm >= 1.6"),
        ({"scale_mm": 5.0}, "scale_mm >= 7.2"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(RockParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    p = generate(RockParams(**SMALL, kind="gneiss", seed=3))
    assert p.name == "rock"
    assert p.meta == {
        "kind": "gneiss",
        "scale_mm": 20.0,
        "line_mm": 1.6,
        "band_mm": 1.8,
        "seed": 3,
        "bodies": p.meta["bodies"],
        "holes": len(p.holes),
    }
    assert isinstance(p.meta["bodies"], int) and p.meta["bodies"] >= 1


@pytest.mark.parametrize("kind", KINDS)
def test_default_pattern_passes_validation(kind: str) -> None:
    p = pattern(kind)
    report = validate(rasterize(p, 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)
    vector = validate_vector(p)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("kind", KINDS)
def test_small_sheet_passes_validation(kind: str, seed: int) -> None:
    p = generate(RockParams(**SMALL, kind=kind, seed=seed))
    report = validate(rasterize(p, 200), 200, **SMALL)
    assert report.ok, str(report)
    assert validate_vector(p).ok
