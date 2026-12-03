import math

import numpy as np
import pytest
import shapely

from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.growth import GrowthParams, aggregate, close_segments, generate, grow_line, strokes
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ["dla", "differential"]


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
        (GrowthParams(width_mm=15.0), "width_mm and height_mm >="),
    ],
)
def test_infeasible_params_raise(params: GrowthParams, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(params)


@pytest.mark.parametrize("params", [GrowthParams(), GrowthParams(style="differential", **SMALL)])
def test_validates(params: GrowthParams) -> None:
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)
