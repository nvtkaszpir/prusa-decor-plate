import math

import numpy as np
import pytest
import shapely

from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.lightning import (
    DIRECTIONS,
    SUPPORT_SPACING,
    TRUNK_FACTOR,
    LightningParams,
    forest,
    generate,
    link_conflicts,
    segment_distance,
    strokes,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ["bolts", "lichtenberg", "infill", "storm"]
LATTICE_STYLES = ["bolts", "lichtenberg", "storm"]


def _key(point: np.ndarray) -> tuple[float, float]:
    return (round(float(point[0]), 6), round(float(point[1]), 6))


def _frame_sides(p: LightningParams, point: np.ndarray) -> set[str]:
    """Which virtual frame lines (half a line outside the inner edges) ``point`` lies on."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    h = p.line_mm / 2
    x, y = point
    sides = {"left": x0 - h, "right": x1 + h, "top": y0 - h, "bottom": y1 + h}
    return {side for side, at in sides.items() if math.isclose(x if side in ("left", "right") else y, at, abs_tol=TOL)}


def _roots(segments: np.ndarray) -> list[np.ndarray]:
    """Parent ends that are not the child end of an earlier segment; asserts the growth order."""
    grown: set[tuple[float, float]] = set()
    roots = []
    for child, parent in segments:
        if _key(parent) not in grown:
            roots.append(parent)
        assert _key(child) not in grown, "a node grew twice (cycle)"
        grown.add(_key(child))
    return roots


def _unshared_pairs(segments: np.ndarray, within: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs of segments closer than ``within`` that share no endpoint, with their centre-line distance."""
    geoms = shapely.linestrings(segments)
    i, j = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=within)
    keep = i < j
    i, j = i[keep], j[keep]
    ends = np.round(segments, 6)
    shared = (ends[i][:, :, None, :] == ends[j][:, None, :, :]).all(axis=-1).any(axis=(1, 2))
    i, j = i[~shared], j[~shared]
    return i, j, shapely.distance(geoms[i], geoms[j])


@pytest.mark.parametrize("style", STYLES)
def test_strokes_and_frame_form_one_connected_polygon(style: str) -> None:
    p = LightningParams(style=style, seed=2, **SMALL)
    sheet = shapely.box(0.0, 0.0, p.width_mm, p.height_mm)
    # The frame band reaches TOL into the inner area so float noise at the clip line cannot split it.
    frame = sheet.difference(inner_box(p.width_mm, p.height_mm, p.frame_mm).buffer(-TOL, join_style="mitre"))
    assert shapely.union_all([frame, strokes(p)]).geom_type == "Polygon"


@pytest.mark.parametrize("style", STYLES)
def test_every_tree_grows_from_the_frame(style: str) -> None:
    p = LightningParams(style=style, seed=1, **SMALL)
    f = forest(p)
    roots = _roots(f.segments)
    if style == "lichtenberg":
        x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
        assert len({_key(r) for r in roots}) == 1
        assert np.hypot(*(roots[0] - [(x0 + x1) / 2, (y0 + y1) / 2])) < 2 * p.step_mm
        # the Lichtenberg tree reaches the frame through a branch that strikes it
        assert any(_frame_sides(p, child) for child, _ in f.segments)
    else:
        assert all(_frame_sides(p, r) for r in roots)


@pytest.mark.parametrize("style", LATTICE_STYLES)
def test_lattice_links_are_neighbours_square_to_the_frame(style: str) -> None:
    p = LightningParams(style=style, seed=3, **SMALL)
    segments = forest(p).segments
    delta = np.abs(segments[:, 0] - segments[:, 1])
    pitch = delta.max(axis=0)
    assert (pitch >= p.step_mm - TOL).all()
    steps = delta / pitch
    assert np.isin(np.round(steps, 6), [0.0, 1.0]).all() and (steps.sum(axis=1) > 0).all()
    for child, parent in segments:
        for end, other in ((child, parent), (parent, child)):
            sides = _frame_sides(p, end)
            if sides & {"left", "right"}:
                assert math.isclose(end[1], other[1], abs_tol=TOL)
            if sides & {"top", "bottom"}:
                assert math.isclose(end[0], other[0], abs_tol=TOL)


@pytest.mark.parametrize("style", STYLES)
def test_strokes_sharing_no_node_keep_a_step_apart(style: str) -> None:
    p = LightningParams(style=style, seed=4, **SMALL)
    *_, dist = _unshared_pairs(forest(p).segments, p.step_mm)
    assert (dist >= p.step_mm - TOL).all()


def test_bolts_grow_from_the_top_and_strike_the_bottom() -> None:
    p = LightningParams(seed=5)
    f = forest(p)
    assert all(_frame_sides(p, r) == {"top"} for r in _roots(f.segments))
    strikes = [child for child, _ in f.segments if _frame_sides(p, child)]
    assert strikes and all(_frame_sides(p, s) == {"bottom"} for s in strikes)
    assert f.meta["strikes"] == len(strikes) >= 3


def test_storm_bolts_come_from_every_edge_and_taper() -> None:
    p = LightningParams(style="storm")
    f = forest(p)
    roots = _roots(f.segments)
    assert set().union(*(_frame_sides(p, r) for r in roots)) == {"left", "right", "top", "bottom"}
    assert (f.widths >= p.min_feature_mm - TOL).all() and (f.widths <= TRUNK_FACTOR * p.line_mm + TOL).all()
    width_of = {_key(child): w for (child, _), w in zip(f.segments, f.widths, strict=True)}
    for (_, parent), w in zip(f.segments, f.widths, strict=True):
        assert w <= width_of.get(_key(parent), np.inf) + TOL  # never wider than the link it hangs from
    trunks = [w for (_, parent), w in zip(f.segments, f.widths, strict=True) if _frame_sides(p, parent)]
    assert max(trunks) > p.line_mm and min(f.widths) < p.line_mm


def test_storm_tapered_strokes_keep_the_min_gap_between_trees() -> None:
    p = LightningParams(style="storm", seed=1)
    f = forest(p)
    i, j, dist = _unshared_pairs(f.segments, TRUNK_FACTOR * p.line_mm + p.min_gap_mm)
    tree = {}
    for n, (child, parent) in enumerate(f.segments):
        tree[_key(child)] = tree.get(_key(parent), n)
    root = np.array([tree[_key(child)] for child, _ in f.segments])
    other = root[i] != root[j]  # strokes of different bolts have only white between them
    gap = dist[other] - (f.widths[i[other]] + f.widths[j[other]]) / 2
    assert len(gap) and (gap >= p.min_gap_mm - TOL).all()


def test_infill_joins_support_points_to_earlier_nodes_or_square_to_a_wall_and_prunes_bare_stubs() -> None:
    p = LightningParams(style="infill", seed=6)
    f = forest(p)
    starts = {_key(child) for child, _ in f.segments}
    assert len(starts) == len(f.segments)
    walls = 0
    for child, parent in f.segments:
        sides = _frame_sides(p, parent)
        assert not _frame_sides(p, child)
        if sides:
            walls += 1
            axis = 0 if sides & {"left", "right"} else 1
            assert math.isclose(child[1 - axis], parent[1 - axis], abs_tol=TOL)
        else:
            assert _key(parent) in starts
    assert 0 < walls < len(f.segments)
    parents = {_key(parent) for _, parent in f.segments}
    # points next to a wall are supported by it: every wall root carries a branch
    assert all(_key(child) in parents for child, parent in f.segments if _frame_sides(p, parent))


def test_link_conflicts_on_a_square_lattice() -> None:
    pitch = np.array([3.6, 3.6])
    table = {k: {tuple(row) for row in rows.tolist()} for k, rows in enumerate(link_conflicts(pitch, 3.6))}
    right, down, diag, anti = (DIRECTIONS.tolist().index(list(d)) for d in [(1, 0), (0, 1), (1, 1), (1, -1)])
    assert (diag, 1, 0) in table[diag]  # parallel diagonals half a pitch apart
    assert (anti, 0, 1) in table[diag]  # crossing diagonals
    assert (diag, 0, 0) in table[right]  # 45 degrees at a shared node
    assert (down, 1, 0) not in table[right]  # 90 degrees at a shared node
    assert (right, 0, 1) not in table[right]  # parallel links one pitch apart
    assert (right, 1, 0) not in table[right]  # straight continuation
    for k, rows in table.items():  # the relation is symmetric
        for m, rx, ry in rows:
            assert (k, -rx, -ry) in table[m]


def test_segment_distance() -> None:
    a, b = np.array([0.0, 0.0]), np.array([2.0, 0.0])
    assert segment_distance(a, b, np.array([1.0, -1.0]), np.array([1.0, 1.0])) == 0.0
    assert segment_distance(a, b, np.array([3.0, 4.0]), np.array([5.0, 4.0])) == pytest.approx(math.hypot(1, 4))
    assert segment_distance(a, b, np.array([0.5, 1.5]), np.array([1.5, 1.5])) == pytest.approx(1.5)


@pytest.mark.parametrize("style", STYLES)
def test_seed_is_deterministic(style: str) -> None:
    a = generate(LightningParams(style=style, seed=3, **SMALL))
    assert a.holes == generate(LightningParams(style=style, seed=3, **SMALL)).holes
    assert a.holes != generate(LightningParams(style=style, seed=4, **SMALL)).holes


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (LightningParams(line_mm=1.0), "min feature.*line_mm >= 1.5"),
        (LightningParams(step_mm=3.0), "min gap.*step_mm >= 3.3"),
        (LightningParams(branching=1.5), "branching"),
        (LightningParams(branching=-0.1), "branching"),
        (LightningParams(width_mm=15.0), "width_mm and height_mm >="),
        (LightningParams(step_mm=12.0, **SMALL), "cover only .* use a higher branching"),
    ],
)
def test_infeasible_params_raise(params: LightningParams, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(params)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sparse_infill_on_a_small_sheet_densifies_to_stay_valid(seed: int) -> None:
    p = LightningParams(style="infill", branching=0.0, seed=seed, **SMALL)
    pattern = generate(p)
    report = validate(rasterize(pattern, 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)
    assert pattern.meta["support_spacing_mm"] < SUPPORT_SPACING[0] * p.step_mm  # closer than branching 0 asks


@pytest.mark.parametrize("style", STYLES)
def test_validates(style: str) -> None:
    p = LightningParams(style=style, **SMALL)
    report = validate(rasterize(generate(p), 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)


def test_default_validates_on_the_full_sheet() -> None:
    p = LightningParams()
    report = validate(rasterize(generate(p), 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)


def test_infill_default_passes_exact_vector_check():
    # Round caps of strokes meeting at a node used to leave sub-micron dents read as material necks.
    from decor_plate.validate import validate_vector

    assert validate_vector(generate(LightningParams(style="infill"))).ok
