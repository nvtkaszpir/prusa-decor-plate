import math

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import unary_union

from decor_plate.geometry import inner_box
from decor_plate.jigsaw import (
    BRICK_RATIO,
    EDGE_SCALE,
    GRID_SCALE,
    WAVE_AMPLITUDE,
    WAVE_RAMP,
    JigsawParams,
    generate,
    puzzle,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

NEW_CUTS = ["voronoi", "brick", "double_tab", "wave", "polyomino"]
CUTS = ["classic", "hexagonal", "triangular", "random_grid", "strip", *NEW_CUTS]
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
GRID_CUTS = ["classic", "random_grid", "strip", "brick", "polyomino"]
SINGLE_TAB_CUTS = ["classic", "hexagonal", "triangular", "random_grid", "strip", "brick", "polyomino"]


def inner(p: JigsawParams) -> ShapelyPolygon:
    return inner_box(p.width_mm, p.height_mm, p.frame_mm)


def chord(curve: LineString) -> LineString:
    return LineString([curve.coords[0], curve.coords[-1]])


def excursions(curve: LineString, threshold: float) -> int:
    """Number of separate runs where ``curve`` leaves its chord by more than ``threshold`` (its tabs)."""
    line = chord(curve)
    far = np.array([line.distance(Point(c)) > threshold for c in curve.coords])
    return int(np.count_nonzero(far[1:] & ~far[:-1]) + far[0])


def bulge_side(curve: LineString) -> float:
    """Sign of the side of its chord the curve's farthest point lies on."""
    pts = np.array(curve.coords)
    a, b = pts[0], pts[-1]
    cross = (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])
    return float(np.sign(cross[np.argmax(np.abs(cross))]))


def excursion_sides(curve: LineString, threshold: float) -> list[float]:
    """Side of its chord (sign of the cross product) of each run where ``curve`` leaves the chord."""
    pts = np.array(curve.coords)
    a, b = pts[0], pts[-1]
    cross = ((b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])) / np.hypot(*(b - a))
    sides: list[float] = []
    inside = False
    for c in cross:
        if abs(c) > threshold and not inside:
            sides.append(float(np.sign(c)))
        inside = abs(c) > threshold
    return sides


@pytest.mark.parametrize("cut", CUTS)
def test_cut_passes_validation(cut: str) -> None:
    params = JigsawParams(cut=cut, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(JigsawParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("cut", NEW_CUTS)
def test_new_cut_full_sheet_passes_validation(cut: str) -> None:
    report = validate(rasterize(generate(JigsawParams(cut=cut)), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("cut", CUTS)
def test_pieces_tile_the_inner_area_exactly(cut: str) -> None:
    p = JigsawParams(cut=cut)
    pieces = puzzle(p).pieces
    area = inner(p).area
    assert sum(piece.area for piece in pieces) == pytest.approx(area, rel=1e-9)
    assert unary_union(pieces).area == pytest.approx(area, rel=1e-9)  # with the sum: no gaps, no overlaps


@pytest.mark.parametrize("cut", CUTS)
def test_neighbouring_pieces_share_identical_edges(cut: str) -> None:
    p = JigsawParams(cut=cut)
    layout = puzzle(p)
    box = inner(p)
    rings = np.array([piece.exterior for piece in layout.pieces], dtype=object)
    tree = shapely.STRtree(rings)
    for curve in layout.edges:
        if not box.covers(curve) or curve.distance(box.exterior) < 1e-6:
            continue
        owners = [j for j in tree.query(curve).tolist() if rings[j].buffer(1e-6).covers(curve)]
        assert len(owners) == 2


@pytest.mark.parametrize("cut", SINGLE_TAB_CUTS)
def test_each_interior_edge_has_one_tab(cut: str) -> None:
    p = JigsawParams(cut=cut)
    layout = puzzle(p)
    box = inner(p)
    threshold = 0.05 * p.piece_mm
    checked = 0
    for curve, tabbed in zip(layout.edges, layout.tabbed, strict=True):
        assert excursions(curve, threshold) == (1 if tabbed else 0)
        if cut in GRID_CUTS or chord(curve).distance(box.exterior) >= 0.5 * p.piece_mm:
            assert tabbed
            checked += 1
    assert checked >= 80


@pytest.mark.parametrize("cut", CUTS)
def test_every_piece_keeps_one_hole(cut: str) -> None:
    p = JigsawParams(cut=cut)
    layout = puzzle(p)
    holes = [ShapelyPolygon(h) for h in generate(p).holes]
    full = [piece for piece in layout.pieces if piece.area >= 0.5 * p.piece_mm**2]
    for piece in full:
        assert sum(piece.contains(h.representative_point()) for h in holes) == 1
    assert len(holes) <= len(layout.pieces)


@pytest.mark.parametrize("cut", NEW_CUTS)
@pytest.mark.parametrize("overrides", [{"seed": 0}, {"seed": 5}, {"piece_mm": 18.0, "cut_mm": 1.5, "seed": 2, **SMALL}])
def test_every_piece_has_a_tab(cut: str, overrides: dict[str, object]) -> None:
    layout = puzzle(JigsawParams(cut=cut, **overrides))
    tabbed = [c for c, t in zip(layout.edges, layout.tabbed, strict=True) if t]
    tree = shapely.STRtree(tabbed)
    for piece in layout.pieces:
        ring = piece.exterior.buffer(1e-6)
        assert any(ring.covers(tabbed[j]) for j in tree.query(ring).tolist())


def test_classic_is_a_square_grid_with_random_tab_directions() -> None:
    p = JigsawParams()
    layout = puzzle(p)
    n = round(244 / p.piece_mm)
    assert len(layout.pieces) == n * n
    assert len(layout.edges) == 2 * n * (n - 1)
    chords = [chord(c) for c in layout.edges]
    assert {round(c.length, 6) for c in chords} == {round(244 / n, 6), round(241 / n, 6)}
    sides = [bulge_side(c) for c in layout.edges]
    assert 0.3 < sides.count(1.0) / len(sides) < 0.7
    extra = [c.length - s.length for c, s in zip(layout.edges, chords, strict=True)]
    assert max(extra) == pytest.approx(min(extra), rel=1e-6)  # all tabs are the same shape


def test_hexagonal_pieces_are_hexagons_with_tabs() -> None:
    p = JigsawParams(cut="hexagonal")
    a = EDGE_SCALE["hexagonal"] * p.piece_mm
    cx, cy = p.width_mm / 2, p.height_mm / 2
    piece = next(q for q in puzzle(p).pieces if q.contains(Point(cx, cy)))
    corners = [(cx + a * math.cos(math.radians(30 + 60 * k)), cy + a * math.sin(math.radians(30 + 60 * k))) for k in range(6)]
    assert all(piece.exterior.distance(Point(c)) < 1e-6 for c in corners)
    assert piece.exterior.length > 6 * a * 1.3  # every side carries a tab or a blank


def test_triangular_pieces_are_triangles_in_rows() -> None:
    p = JigsawParams(cut="triangular")
    a = EDGE_SCALE["triangular"] * p.piece_mm
    cx, cy = p.width_mm / 2, p.height_mm / 2
    corners = [(cx, cy), (cx + a, cy), (cx + a / 2, cy + a * math.sqrt(3) / 2)]
    centroid = Point(np.mean(corners, axis=0))
    piece = next(q for q in puzzle(p).pieces if q.contains(centroid))
    assert all(piece.exterior.distance(Point(c)) < 1e-6 for c in corners)
    assert piece.area == pytest.approx(math.sqrt(3) / 4 * a * a, rel=0.25)


def test_random_grid_jitters_corners_and_tabs() -> None:
    p = JigsawParams(cut="random_grid")
    layout = puzzle(p)
    chords = [chord(c) for c in layout.edges]
    lengths = np.array([c.length for c in chords])
    assert lengths.std() > 0.05 * p.piece_mm
    slopes = [abs(c.coords[1][0] - c.coords[0][0]) > 1e-6 and abs(c.coords[1][1] - c.coords[0][1]) > 1e-6 for c in chords]
    assert sum(slopes) > 0.9 * len(chords)  # few edges stay axis-aligned
    ratio = np.array([c.length for c in layout.edges]) / lengths
    assert ratio.std() > 0.01  # tab sizes vary relative to their edges


def test_strip_pieces_are_long_with_staggered_joints() -> None:
    p = JigsawParams(cut="strip")
    layout = puzzle(p)
    box = inner(p)
    unit = 244 / round(244 / p.piece_mm)
    inner_pieces = [q for q in layout.pieces if q.distance(box.exterior) > 1.0]
    widths = [q.bounds[2] - q.bounds[0] for q in inner_pieces]
    heights = [q.bounds[3] - q.bounds[1] for q in inner_pieces]
    assert np.median(widths) > 1.6 * np.median(heights)
    sides: dict[float, set[float]] = {}  # strip top -> sides its joint tabs point to
    parities: dict[float, set[int]] = {}  # strip top -> parity of its joints' unit positions
    for curve in layout.edges:
        (x0, y0), (x1, y1) = chord(curve).coords
        if x0 == x1:
            top = round(min(y0, y1), 3)
            sides.setdefault(top, set()).add(bulge_side(curve) * math.copysign(1, y1 - y0))
            parities.setdefault(top, set()).add(round((x0 - box.bounds[0]) / unit) % 2)
    rows = sorted(sides)
    assert all(len(sides[r]) == 1 and len(parities[r]) == 1 for r in rows)  # one tab direction, one joint parity
    for upper, lower in zip(rows, rows[1:]):  # both alternate from strip to strip
        assert sides[upper] != sides[lower]
        assert parities[upper] != parities[lower]


def test_voronoi_pieces_are_irregular_cells_with_tabs_on_long_edges() -> None:
    p = JigsawParams(cut="voronoi")
    layout = puzzle(p)
    box = inner(p)
    chords = [chord(c) for c in layout.edges]
    lengths = np.array([c.length for c in chords])
    assert lengths.std() > 0.15 * lengths.mean()  # irregular, unlike a lattice
    degree: dict[tuple[float, float], int] = {}
    for c in chords:
        for xy in c.coords:
            key = (round(xy[0], 6), round(xy[1], 6))
            degree[key] = degree.get(key, 0) + 1
    for (x, y), d in degree.items():
        on_frame = box.exterior.distance(Point(x, y)) < 1e-9
        assert d == (1 if on_frame else 3)  # Voronoi vertices join three cells; cells end on the frame
    long = [t for t, length in zip(layout.tabbed, lengths, strict=True) if length >= EDGE_SCALE["voronoi"] * p.piece_mm]
    assert len(long) > 50 and all(long)
    assert not all(layout.tabbed)  # short edges stay straight


def test_brick_courses_are_in_running_bond() -> None:
    p = JigsawParams(cut="brick")
    layout = puzzle(p)
    x0, y0, _, _ = inner(p).bounds
    courses = round(241 / p.piece_mm)
    course = 241 / courses
    brick = 244 / max(2, round(244 / (BRICK_RATIO * course)))
    parities: dict[int, set[int]] = {}
    for curve in layout.edges:
        (ax, ay), (bx, by) = chord(curve).coords
        if ax == bx:  # a joint: on a half-brick position, whole bricks in even courses, halves in odd ones
            row = round((min(ay, by) - y0) / course)
            half = (ax - x0) / (brick / 2)
            assert half == pytest.approx(round(half), abs=1e-9)
            parities.setdefault(row, set()).add(round(half) % 2)
        else:  # a course line runs half a brick between a joint above and one below
            assert abs(bx - ax) == pytest.approx(brick / 2, rel=1e-9)
    assert sorted(parities) == list(range(courses))
    assert all(parities[row] == {row % 2} for row in parities)
    assert all(layout.tabbed)


def test_double_tab_edges_carry_one_or_two_tabs_either_way_round() -> None:
    p = JigsawParams(cut="double_tab")
    layout = puzzle(p)
    cell = GRID_SCALE["double_tab"] * p.piece_mm
    assert len(layout.pieces) == round(244 / cell) * round(241 / cell)
    sides = [excursion_sides(c, 0.05 * p.piece_mm) for c in layout.edges]
    counts = [len(s) for s in sides]
    assert set(counts) == {1, 2}
    assert 0.25 < counts.count(2) / len(counts) < 0.75
    pairs = [s for s in sides if len(s) == 2]
    assert any(s[0] == s[1] for s in pairs)  # two tabs into the same piece
    assert any(s[0] != s[1] for s in pairs)  # a tab and a blank


def test_wave_lines_alternate_and_leave_corners_level() -> None:
    p = JigsawParams(cut="wave")
    layout = puzzle(p)
    vertical: dict[float, list[tuple[float, float]]] = {}  # x -> (top y, side of the bulge along +x)
    horizontal: dict[float, list[tuple[float, float]]] = {}  # y -> (left x, side of the bulge along +y)
    for curve in layout.edges:
        pts = np.array(curve.coords)
        a, b = pts[0], pts[-1]
        length = float(np.hypot(*(b - a)))
        e = (b - a) / length
        n = np.array((e[1], -e[0]))
        d = (pts[1] - pts[0]) / np.hypot(*(pts[1] - pts[0]))
        assert abs(e[0] * d[1] - e[1] * d[0]) < 0.15  # level at the corner (the steepest rise is ~0.5)
        level = [s for s in (1.0, -1.0) if curve.distance(Point(a + WAVE_RAMP * length * e + s * WAVE_AMPLITUDE * length * n)) < 1e-6]
        assert len(level) == 1  # the edge stands off its chord by the wave amplitude
        if a[0] == b[0]:
            vertical.setdefault(round(a[0], 6), []).append((min(a[1], b[1]), level[0] * n[0]))
        else:
            horizontal.setdefault(round(a[1], 6), []).append((min(a[0], b[0]), level[0] * n[1]))
    for lines in (vertical, horizontal):
        rows = [[side for _, side in sorted(edges)] for _, edges in sorted(lines.items())]
        for row in rows:  # the bulges alternate along each line
            assert all(s != t for s, t in zip(row, row[1:]))
        for row, nxt in zip(rows, rows[1:]):  # and between neighbouring lines
            assert row[0] != nxt[0]


def test_polyomino_pieces_are_unions_of_grid_cells() -> None:
    p = JigsawParams(cut="polyomino")
    layout = puzzle(p)
    n = round(244 / p.piece_mm)
    xs = 5 + 244 * (np.arange(n) + 0.5) / n
    ys = 5 + 241 * (np.arange(n) + 0.5) / n
    centres = [Point(x, y) for x in xs for y in ys]
    sizes = [sum(piece.contains(c) for c in centres) for piece in layout.pieces]
    assert sum(sizes) == n * n
    assert min(sizes) >= 1 and max(sizes) <= 6
    assert sizes.count(4) >= 0.7 * len(sizes)  # mostly tetrominoes
    assert {round(chord(c).length, 6) for c in layout.edges} == {round(244 / n, 6), round(241 / n, 6)}
    assert len(layout.edges) < 2 * n * (n - 1)  # the edges inside a piece are gone


@pytest.mark.parametrize("cut", ["classic", "random_grid", "strip", "hexagonal", *NEW_CUTS])
def test_deterministic_and_seeded(cut: str) -> None:
    a = generate(JigsawParams(cut=cut, seed=3, **SMALL))
    assert a == generate(JigsawParams(cut=cut, seed=3, **SMALL))
    assert a.holes != generate(JigsawParams(cut=cut, seed=4, **SMALL)).holes


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("seed", range(4))
def test_seed_sweep(cut: str, seed: int) -> None:
    params = JigsawParams(cut=cut, piece_mm=18.0, cut_mm=1.5, seed=seed, **SMALL)
    try:
        pattern = generate(params)
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"cut_mm": 1.0}, "cut_mm"),
        ({"piece_mm": 12.0}, "too small"),
        ({"cut": "random_grid", "piece_mm": 17.0, "cut_mm": 1.5}, "too small"),
        ({"cut": "double_tab", "piece_mm": 17.0}, "too small"),
        ({"cut": "voronoi", "piece_mm": 18.0}, "too small"),
        ({"piece_mm": 30.0, **SMALL}, "too large"),
        ({"piece_mm": 120.0, "cut_mm": 1.5}, "material"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(JigsawParams(**overrides))


@pytest.mark.parametrize("cut", ["classic", "double_tab", "voronoi", "wave"])
def test_too_small_suggestion_is_valid(cut: str) -> None:
    with pytest.raises(ValueError, match=r"piece_mm >= ([\d.]+)") as info:
        generate(JigsawParams(cut=cut, piece_mm=15.0))
    suggested = float(info.value.args[0].split("piece_mm >= ")[1].split()[0])
    generate(JigsawParams(cut=cut, piece_mm=suggested))


def test_meta_reports_effective_params() -> None:
    meta = generate(JigsawParams(cut="strip", piece_mm=25.0)).meta
    assert meta["cut"] == "strip"
    assert meta["piece_mm"] == 25.0
    assert meta["cut_mm"] == 1.8
    assert meta["seed"] == 0
    assert meta["pieces"] > 0
