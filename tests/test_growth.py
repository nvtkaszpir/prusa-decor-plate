import math

import numpy as np
import pytest
import shapely

from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.growth import (
    GrowthParams,
    aggregate,
    close_segments,
    colonize,
    coral,
    generate,
    grow_line,
    prune,
    strokes,
    triangular_lattice,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ["dla", "differential", "coral", "tree"]


@pytest.mark.parametrize("style", STYLES)
def test_strokes_and_frame_form_one_connected_polygon(style: str) -> None:
    p = GrowthParams(style=style, seed=2, **SMALL)
    sheet = shapely.box(0.0, 0.0, p.width_mm, p.height_mm)
    # The frame band reaches TOL into the inner area so float noise at the clip line cannot split it.
    frame = sheet.difference(inner_box(p.width_mm, p.height_mm, p.frame_mm).buffer(-TOL, join_style="mitre"))
    assert shapely.union_all([frame, strokes(p)]).geom_type == "Polygon"


def test_aggregate_is_a_forest_hanging_from_the_frame() -> None:
    nx, ny, target = 20, 15, 120
    children, parents = aggregate(nx, ny, target, np.random.default_rng(5))
    assert len(children) == target
    order = {tuple(c): k for k, c in enumerate(children.tolist())}
    assert len(order) == target
    assert ((children >= 1) & (children <= (nx, ny))).all()
    assert (np.abs(children - parents).sum(axis=1) == 1).all()
    for k, parent in enumerate(parents.tolist()):
        on_frame = parent[0] in (0, nx + 1) or parent[1] in (0, ny + 1)
        # every site links to a frame seed or to a site that stuck before it, so each tree reaches the frame
        assert on_frame or order[tuple(parent)] < k


@pytest.mark.parametrize("params", [GrowthParams(), GrowthParams(step_mm=3.4, **SMALL)])
def test_dla_lattice_fits_inner_area_with_pitch_at_least_step(params: GrowthParams) -> None:
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    m = generate(params).meta
    for sites, pitch, inner in ((m["sites_x"], m["pitch_x_mm"], x1 - x0), (m["sites_y"], m["pitch_y_mm"], y1 - y0)):
        assert pitch >= params.step_mm - TOL
        # sites plus the two virtual frame rows half a line outside the inner edges
        assert (sites + 1) * pitch == pytest.approx(inner + params.line_mm, abs=1e-2)


def test_differential_line_is_anchored_and_keeps_distant_strands_apart() -> None:
    p = GrowthParams(style="differential", seed=4, **SMALL)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nodes = grow_line(p)
    margin = p.step_mm - p.line_mm / 2
    assert nodes[0][0] == x0 and nodes[-1][0] in (x0, x1)
    body = nodes[1:-1]
    assert (body >= np.array([x0, y0]) + margin - TOL).all() and (body <= np.array([x1, y1]) - margin + TOL).all()
    assert shapely.LineString(nodes).is_simple
    i, _ = close_segments(nodes, 0.98 * p.step_mm, math.pi * p.step_mm / 2)
    assert len(i) == 0


def _segment_pairs(links: np.ndarray, distance: float) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs ``i < j`` of the ``(k, 2, 2)`` segments closer than ``distance``."""
    segments = shapely.linestrings(links)
    i, j = shapely.STRtree(segments).query(segments, predicate="dwithin", distance=distance)
    return i[i < j], j[i < j]


def test_coral_links_hang_from_the_frame_on_the_lattice_and_keep_a_step_apart() -> None:
    p = GrowthParams(style="coral", seed=1, width_mm=160.0, height_mm=120.0)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    links, cores = coral(p)
    assert cores == 4
    starts, ends = links[:, 0], links[:, 1]
    margin = p.step_mm - p.line_mm / 2
    assert (starts >= np.array([x0, y0]) + margin - TOL).all() and (starts <= np.array([x1, y1]) - margin + TOL).all()
    assert len(np.unique(starts.round(6), axis=0)) == len(starts)
    framed = np.isin(ends[:, 0], [x0, x1])
    # the stalks run sideways into the frame; every other link joins lattice neighbours
    assert framed.sum() == cores and (ends[framed, 1] == starts[framed, 1]).all()
    length = np.hypot(*(ends - starts)[~framed].T)
    assert length == pytest.approx(2 * p.step_mm / math.sqrt(3))
    # each link hangs from the frame or from a site that is already part of the coral
    seen: set[tuple[float, ...]] = set()
    for start, end, on_frame in zip(starts.round(6).tolist(), ends.round(6).tolist(), framed.tolist(), strict=True):
        assert on_frame or tuple(end) in seen
        seen.add(tuple(start))
    i, j = _segment_pairs(links, p.step_mm - TOL)
    shared = (np.abs(links[i][:, :, None] - links[j][:, None]).sum(axis=-1) < TOL).any(axis=(1, 2))
    assert shared.all(), "links without a common site must keep step_mm apart (no row-to-row squeeze)"


def test_triangular_lattice_rows_are_a_step_apart_inside_the_margin() -> None:
    p = GrowthParams(style="coral", step_mm=4.0, line_mm=2.0, **SMALL)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    xy, inside = triangular_lattice(p)
    sites = xy[inside]
    assert np.diff(np.unique(sites[:, 1].round(6))) == pytest.approx(p.step_mm)
    margin = p.step_mm - p.line_mm / 2
    lo, hi = np.array([x0, y0]) + margin, np.array([x1, y1]) - margin
    assert (sites.min(axis=0) >= lo - TOL).all() and (sites.max(axis=0) <= hi + TOL).all()
    # centred and complete: no further row or column would fit on either side
    reach = np.array([2 * p.step_mm / math.sqrt(3), p.step_mm / 2])
    assert (sites.min(axis=0) - lo < reach).all() and (hi - sites.max(axis=0) < reach).all()
    # every border entry is outside, so walkers on the padded lattice never leave the array
    assert not inside[[0, -1], :].any() and not inside[:, [0, -1]].any()


def test_tree_grows_from_the_bottom_edge_with_step_segments_kept_apart() -> None:
    p = GrowthParams(style="tree", seed=2, width_mm=160.0, height_mm=120.0)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nodes, parents = colonize(p)
    anchors = parents < 0
    assert anchors.sum() == 2 and (nodes[anchors, 1] == y1).all()
    assert (parents < np.arange(len(parents))).all()
    margin = p.step_mm - p.line_mm / 2
    body = nodes[~anchors]
    assert (body >= np.array([x0, y0]) + margin - TOL).all() and (body <= np.array([x1, y1]) - margin + TOL).all()
    linked = np.flatnonzero(~anchors)
    length = np.hypot(*(nodes[linked] - nodes[parents[linked]]).T)
    trunks = anchors[parents[linked]]
    assert length[trunks] == pytest.approx(margin) and length[~trunks] == pytest.approx(p.step_mm)
    i, j = _segment_pairs(np.stack([nodes[linked], nodes[parents[linked]]], axis=1), p.step_mm * (1 - 1e-3))
    # Only the fork wedges may be closer: the newer segment starts at, or at the parent of, an end of the older.
    older, newer = linked[np.minimum(i, j)], linked[np.maximum(i, j)]
    near = np.column_stack([parents[newer], parents[parents[newer]]])
    ends = np.column_stack([older, parents[older]])
    assert (ends[:, :, None] == near[:, None]).any(axis=(1, 2)).all()


def test_prune_cuts_short_twigs_at_forks_only() -> None:
    # anchor 0 -> base 1 -> 2; fork at 2 into 3 -> 4, the one-segment twig 5, and 6 -> 7 -> 8
    parents = np.array([-1, 0, 1, 2, 3, 2, 2, 6, 7])
    assert prune(parents, 2).tolist() == [True] * 5 + [False] + [True] * 3
    assert prune(parents, 3).tolist() == [True] * 3 + [False] * 3 + [True] * 3
    # an unbranched trunk is never cut, however short
    assert prune(np.array([-1, 0, 1]), 5).all()


def test_tree_trunk_is_thicker_than_its_twigs() -> None:
    p = GrowthParams(style="tree", seed=1, **SMALL)
    x0, _, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    trunk = strokes(p).intersection(shapely.box(x0, y1 - 0.5, x1, y1))
    # the trunk carries every leaf (pipe model), up to twice the line width
    assert p.line_mm * 1.2 < trunk.bounds[2] - trunk.bounds[0] <= 2 * p.line_mm + TOL


@pytest.mark.parametrize("style", STYLES)
def test_seed_is_deterministic(style: str) -> None:
    a = generate(GrowthParams(style=style, seed=3, **SMALL))
    assert a.holes == generate(GrowthParams(style=style, seed=3, **SMALL)).holes
    assert a.holes != generate(GrowthParams(style=style, seed=4, **SMALL)).holes


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (GrowthParams(line_mm=1.0), "min feature.*line_mm >= 1.5"),
        (GrowthParams(step_mm=3.0), "min gap.*step_mm >= 3.4"),
        (GrowthParams(fill=1.0), "fill"),
        (GrowthParams(style="differential", iterations=-1), "iterations"),
        (GrowthParams(style="coral", fill=0.2, width_mm=20.0, height_mm=20.0), "fill 0.2 occupies no site of the triangular"),
        (GrowthParams(width_mm=15.0), "width_mm and height_mm >="),
    ],
)
def test_infeasible_params_raise(params: GrowthParams, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(params)


@pytest.mark.parametrize(
    "params",
    [
        GrowthParams(),
        GrowthParams(style="differential", **SMALL),
        GrowthParams(style="coral", **SMALL),
        GrowthParams(style="tree", **SMALL),
    ],
)
def test_validates(params: GrowthParams) -> None:
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)
