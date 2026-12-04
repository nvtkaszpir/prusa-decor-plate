import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.stringart import (
    WHIRL_STEP,
    StringartParams,
    _cardioid,
    _parabola_corners,
    _pegs,
    _spiral_web,
    chords,
    envelope,
    generate,
    outer_tangents,
    poisson_disc,
    whirl,
)
from decor_plate.validate import validate

STYLES = ["parabola_corners", "cardioid", "grid_weave", "pegs_tangent", "spiral_web"]
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def _white_fraction(pattern: Pattern, x0: float, y0: float, x1: float, y1: float) -> float:
    """Share of a 20 x 20 probe grid over the box that falls inside a hole."""
    white = shapely.union_all([ShapelyPolygon(h) for h in pattern.holes])
    gx, gy = np.meshgrid(np.linspace(x0, x1, 20), np.linspace(y0, y1, 20))
    return float(shapely.contains_xy(white, gx.ravel(), gy.ravel()).mean())


def _is_white(pattern: Pattern, x: float, y: float) -> bool:
    return _white_fraction(pattern, x, y, x, y) == 1.0


def _cross(u: np.ndarray, v: np.ndarray) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


@pytest.mark.parametrize("style", STYLES)
def test_style_validates(style: str) -> None:
    pattern = generate(StringartParams(style=style, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert pattern.meta["style"] == style
    assert report.ok, str(report)


def test_defaults_validate() -> None:
    pattern = generate(StringartParams())
    assert pattern.name == "stringart"
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


def test_envelope_strings_are_tangent_to_the_quadratic_bezier() -> None:
    o, a, b = np.array([0.0, 0.0]), np.array([10.0, 0.0]), np.array([0.0, 10.0])
    segments = envelope(o, a, b, 8)
    assert len(segments) == 7
    for k, (p, q) in enumerate(segments, start=1):
        t = k / 8
        point = (1 - t) ** 2 * a + 2 * t * (1 - t) * o + t**2 * b
        tangent = 2 * (1 - t) * (o - a) + 2 * t * (b - o)
        direction = q - p
        # the Bezier point lies on the string, inside it, and the string runs along the curve's tangent
        assert _cross(direction, point - p) == pytest.approx(0.0, abs=1e-9)
        assert _cross(direction, tangent) == pytest.approx(0.0, abs=1e-9)
        assert 0 <= np.dot(point - p, direction) <= np.dot(direction, direction)
    # pegs advance in equal steps, one end walking towards the corner as the other walks away
    assert np.diff(np.hypot(*segments[:, 0].T)) == pytest.approx([-10 / 8] * 6)
    assert np.diff(np.hypot(*segments[:, 1].T)) == pytest.approx([10 / 8] * 6)


def test_parabola_corners_alternate_diagonals() -> None:
    square = np.array([(0.0, 0.0), (60.0, 0.0), (60.0, 60.0), (0.0, 60.0)])

    def corners(i: int, j: int) -> set[int]:
        _, *families = _parabola_corners(i, j, 0.0, 0.0, 60.0, 12)
        means = [f.reshape(-1, 2).mean(axis=0) for f in families]
        return {int(np.argmin(np.hypot(*(square - m).T))) for m in means}

    assert corners(0, 0) == corners(1, 1) == {0, 2}
    assert corners(1, 0) == corners(0, 1) == {1, 3}


def test_parabola_corners_hatch_stars_and_leave_lenses() -> None:
    p = StringartParams(style="parabola_corners", cell_mm=40.0, **SMALL)
    pattern = generate(p)
    cx, cy = p.width_mm / 2, p.height_mm / 2  # an even lattice vertex: four families meet here
    star = _white_fraction(pattern, cx + 1.0, cy + 1.0, cx + 8.0, cy + 8.0)
    lens = _white_fraction(pattern, cx + 17.0, cy + 17.0, cx + 23.0, cy + 23.0)
    assert lens == 1.0
    assert 0.0 < star < 0.5
    # the lens runs along the anti-diagonal towards the odd vertices, where four petals meet
    assert _is_white(pattern, cx + 30.0, cy + 10.0)
    assert _is_white(pattern, cx - 30.0, cy - 10.0)


def test_chords_multiply_peg_indices() -> None:
    assert chords(10, 2) == [(0, 5), (1, 2), (2, 4), (2, 6), (3, 6), (4, 7), (4, 8), (6, 8), (8, 9)]
    assert all(i != j for i, j in chords(24, 3))


@pytest.mark.parametrize("multiplier", [2, 3])
def test_chords_lie_tangent_to_the_times_table_envelope(multiplier: int) -> None:
    # chord theta -> m theta of the unit circle: its midpoint is the closest point to the centre at
    # distance |cos((m - 1) theta / 2)|, which traces the cardioid (m = 2) / nephroid (m = 3) family
    pegs = 48
    for i, j in chords(pegs, multiplier):
        a, b = 2 * math.pi * i / pegs, 2 * math.pi * j / pegs
        p, q = np.array([math.cos(a), math.sin(a)]), np.array([math.cos(b), math.sin(b)])
        assert (multiplier * i - j) % pegs == 0 or (multiplier * j - i) % pegs == 0
        assert abs(_cross(q - p, -p)) / np.hypot(*(q - p)) == pytest.approx(abs(math.cos((b - a) / 2)), abs=1e-9)


def test_cardioid_cells_alternate_cardioid_and_nephroid() -> None:
    _, rim, cardioid = _cardioid(0, 0, 0.0, 0.0, 60.0, 12)
    _, _, nephroid = _cardioid(1, 0, 0.0, 0.0, 60.0, 12)
    assert len(cardioid) == len(chords(24, 2)) and len(nephroid) == len(chords(24, 3))
    for segs in (cardioid, nephroid):
        assert np.hypot(*(segs.reshape(-1, 2) - 30.0).T) == pytest.approx(30.0)  # chords end on the ring
    # the ring touches all four cell borders
    assert rim.reshape(-1, 2).min(axis=0) == pytest.approx([0.0, 0.0])
    assert rim.reshape(-1, 2).max(axis=0) == pytest.approx([60.0, 60.0])


def test_cardioid_rings_leave_white_corners() -> None:
    p = StringartParams(style="cardioid", cell_mm=50.0, **SMALL)
    pattern = generate(p)
    cx, cy = p.width_mm / 2, p.height_mm / 2  # a cell corner between four rings
    assert _is_white(pattern, cx + 4.0, cy + 4.0)
    assert _is_white(pattern, cx - 4.0, cy - 4.0)
    ring = 25.0 - 25.0 / math.sqrt(2)
    assert _white_fraction(pattern, cx + ring - 0.5, cy + ring - 0.5, cx + ring + 0.5, cy + ring + 0.5) == 0.0


def test_grid_weave_hatches_every_vertex() -> None:
    p = StringartParams(style="grid_weave", cell_mm=30.0, strings=8, **SMALL)
    pattern = generate(p)
    corners = generate(StringartParams(style="parabola_corners", cell_mm=30.0, strings=8, **SMALL))
    cx, cy = p.width_mm / 2, p.height_mm / 2
    # every cell keeps its white centre
    for sx, sy in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        assert _is_white(pattern, cx + 15.0 * sx, cy + 15.0 * sy)
    # both the even and the odd vertices are hatched, while parabola_corners leaves odd ones open
    for vx in (cx, cx + 30.0):
        assert 0.0 < _white_fraction(pattern, vx - 4.0, cy - 4.0, vx + 4.0, cy + 4.0) < 0.5
    assert _white_fraction(corners, cx + 26.0, cy - 4.0, cx + 34.0, cy + 4.0) > 0.5
    assert pattern.meta["string_count"] > corners.meta["string_count"]


def test_outer_tangents_touch_both_circles() -> None:
    c1, r1, c2, r2 = np.array([0.0, 0.0]), 3.0, np.array([20.0, 5.0]), 1.5
    for p, q in outer_tangents(c1, r1, c2, r2):
        assert np.hypot(*(p - c1)) == pytest.approx(r1)
        assert np.hypot(*(q - c2)) == pytest.approx(r2)
        assert np.dot(q - p, p - c1) == pytest.approx(0.0, abs=1e-9)
        assert np.dot(q - p, q - c2) == pytest.approx(0.0, abs=1e-9)
    (p1, q1), (p2, q2) = outer_tangents(c1, r1, c2, r2)

    def side(p: np.ndarray, q: np.ndarray, c: np.ndarray) -> float:
        return _cross(q - p, c - p)

    # outer tangents: both circles on the same side of each line, the two lines on opposite sides
    assert side(p1, q1, c1) * side(p1, q1, c2) > 0
    assert side(p1, q1, c1) * side(p2, q2, c1) < 0


def test_poisson_disc_is_spaced_and_maximal() -> None:
    pts = poisson_disc(np.random.default_rng(3), (0.0, 0.0, 100.0, 80.0), 10.0)
    d = np.hypot(*(pts[:, None] - pts[None]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    assert d.min() >= 10.0
    gx, gy = np.meshgrid(np.linspace(5, 95, 30), np.linspace(5, 75, 25))
    probes = np.column_stack((gx.ravel(), gy.ravel()))
    assert np.hypot(*(probes[:, None] - pts[None]).transpose(2, 0, 1)).min(axis=1).max() < 20.0


def test_pegs_tangent_pegs_are_solid_and_wrapped() -> None:
    p = StringartParams(style="pegs_tangent", **SMALL)
    pattern = generate(p)
    segments, discs = _pegs(p, inner_bounds(p.width_mm, p.height_mm, p.frame_mm))
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    inside = [d.centroid for d in discs if x0 < d.centroid.x < x1 and y0 < d.centroid.y < y1]
    assert inside
    assert not any(_is_white(pattern, c.x, c.y) for c in inside)
    assert pattern.meta["string_count"] == 2 * len(segments)
    assert all(d.area >= math.pi * (p.min_feature_mm / 2) ** 2 * 0.95 for d in discs)


def test_whirl_nests_squares_along_edges() -> None:
    square = np.array([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])
    edges = whirl(square, 0.2, 3)
    assert len(edges) == 12
    assert edges[4, 0] == pytest.approx([2.0, 0.0])
    shrink = math.hypot(0.2, 0.8)
    sides = [float(np.hypot(*(e[1] - e[0]))) for e in edges[::4]]
    assert sides == pytest.approx([10.0, 10.0 * shrink, 10.0 * shrink**2])


def test_spiral_web_alternates_handedness() -> None:
    (a,) = _spiral_web(0, 0, 0.0, 0.0, 60.0, 12)
    (b,) = _spiral_web(1, 0, 0.0, 0.0, 60.0, 12)
    assert len(a) == len(b) == 4 * 12
    assert a[4, 0] == pytest.approx([60.0 * WHIRL_STEP, 0.0])
    # the mirrored cell's second square is the first cell's second square reflected in the diagonal
    mirror = {(round(y, 6), round(x, 6)) for x, y in a[4:8, 0]}
    assert {(round(x, 6), round(y, 6)) for x, y in b[4:8, 0]} == mirror
    assert mirror != {(round(x, 6), round(y, 6)) for x, y in a[4:8, 0]}


def test_spiral_web_keeps_the_innermost_square_open() -> None:
    p = StringartParams(style="spiral_web", cell_mm=40.0, **SMALL)
    pattern = generate(p)
    cx, cy = p.width_mm / 2, p.height_mm / 2
    assert _is_white(pattern, cx + 20.0, cy + 20.0)
    assert _is_white(pattern, cx - 20.0, cy + 20.0)


def test_pegs_are_deterministic_and_seeded() -> None:
    p = StringartParams(style="pegs_tangent", seed=4, **SMALL)
    assert generate(p).holes == generate(p).holes
    assert generate(p).holes != generate(StringartParams(style="pegs_tangent", **SMALL)).holes


@pytest.mark.parametrize("seed", range(6))
def test_seed_sweep_valid_or_value_error(seed: int) -> None:
    try:
        pattern = generate(StringartParams(style="pegs_tangent", seed=seed, **SMALL))
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_meta_records_params() -> None:
    meta = generate(StringartParams(style="spiral_web", **SMALL)).meta
    assert {k: meta[k] for k in ("style", "cell_mm", "line_mm", "strings", "seed")} == {
        "style": "spiral_web",
        "cell_mm": 60.0,
        "line_mm": 1.5,
        "strings": 12,
        "seed": 0,
    }
    assert 0.6 <= meta["white_kept"] <= 1.0


def test_thin_line_raises() -> None:
    with pytest.raises(ValueError, match="min feature"):
        generate(StringartParams(line_mm=1.0))


def test_too_few_strings_raise() -> None:
    with pytest.raises(ValueError, match="too few"):
        generate(StringartParams(strings=2))


def test_tiny_cell_raises() -> None:
    with pytest.raises(ValueError, match="bigger cell_mm"):
        generate(StringartParams(cell_mm=10.0))


def test_dense_pegs_raise() -> None:
    with pytest.raises(ValueError, match="pegs .* apart"):
        generate(StringartParams(style="grid_weave", strings=30, cell_mm=40.0, **SMALL))


def test_white_lost_to_the_opening_raises() -> None:
    with pytest.raises(ValueError, match="survives"):
        generate(StringartParams(style="spiral_web", strings=16, cell_mm=40.0, **SMALL))
