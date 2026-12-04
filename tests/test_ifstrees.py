import math

import numpy as np
import pytest
import shapely

from decor_plate.geometry import inner_box
from decor_plate.ifstrees import (
    BINARY_ANGLES,
    BINARY_RATIO,
    CURVE_STEPS,
    PENTADENDRITE_A_DEG,
    IfstreesParams,
    binary_segments,
    curve,
    generate,
    max_depth,
    pythagoras_squares,
    strokes,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-9
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
TREES = ["pythagoras", "binary_60", "binary_120", "golden_144", "pentadendrite", "pentigree"]


def _validate(p: IfstreesParams) -> None:
    report = validate(rasterize(generate(p), 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("tree", TREES)
def test_tree_passes_validation(tree: str) -> None:
    _validate(IfstreesParams(tree=tree, **SMALL))


def test_default_pattern_passes_validation() -> None:
    _validate(IfstreesParams())


@pytest.mark.parametrize("tree", TREES)
def test_strokes_and_frame_form_one_connected_region(tree: str) -> None:
    p = IfstreesParams(tree=tree, **SMALL)
    sheet = shapely.box(0.0, 0.0, p.width_mm, p.height_mm)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    # The frame band reaches 1 um into the inner area so float noise at the clip line cannot split it.
    frame = sheet.difference(inner.buffer(-1e-3, join_style="mitre"))
    black = shapely.union_all([frame, strokes(p).intersection(inner)])
    assert black.geom_type == "Polygon"


def test_pythagoras_squares_sit_on_right_isosceles_triangles() -> None:
    squares = pythagoras_squares(3)
    assert len(squares) == 2**4 - 1
    sides = np.abs(squares[:, 1] - squares[:, 0])
    expected = np.concatenate([np.full(2**k, math.sqrt(0.5) ** k) for k in range(4)])
    np.testing.assert_allclose(sides, expected, atol=TOL)
    # every square is a square (perpendicular equal edges, corners in order)
    np.testing.assert_allclose(squares[:, 3] - squares[:, 0], 1j * (squares[:, 1] - squares[:, 0]), atol=TOL)
    np.testing.assert_allclose(squares[:, 2] - squares[:, 1], squares[:, 3] - squares[:, 0], atol=TOL)
    # the trunk's two children: bases are the legs of the triangle on the trunk's top edge
    trunk, left, right = squares[0], squares[1], squares[2]
    assert abs(left[0] - trunk[3]) < TOL and abs(right[1] - trunk[2]) < TOL
    assert abs(left[1] - right[0]) < TOL
    apex = left[1]
    assert abs(apex - (0.5 + 1.5j)) < TOL  # right angle above the middle of the top edge


@pytest.mark.parametrize("tree", ["binary_60", "binary_120", "golden_144"])
def test_binary_branches_scale_and_turn_by_theta(tree: str) -> None:
    segs, levels = binary_segments(tree, 4)
    assert len(segs) == 2**5 - 1
    vectors = segs[:, 1] - segs[:, 0]
    np.testing.assert_allclose(np.abs(vectors), BINARY_RATIO**levels, atol=TOL)
    # the two children of the trunk turn by +-theta from its extension and start at its top
    children = vectors[levels == 1]
    turns = sorted(abs(math.degrees(np.angle(c / vectors[0]))) for c in children)
    assert turns == pytest.approx([BINARY_ANGLES[tree]] * 2)
    assert np.allclose(segs[levels == 1, 0], 1j)
    assert BINARY_RATIO == pytest.approx(2 / (1 + math.sqrt(5)))


def test_golden_144_tree_self_contacts() -> None:
    """At 144 degrees and r = 1/phi the LL and RR twigs end in the same point, on the trunk."""
    segs, levels = binary_segments("golden_144", 2)
    tips = segs[levels == 2, 1]
    distinct = np.unique(np.round(tips, 9))
    assert len(distinct) == 3
    assert any(abs(t.real) < TOL and 0 < t.imag < 1 for t in distinct)


@pytest.mark.parametrize("tree", ["pentadendrite", "pentigree"])
def test_curve_generator_replaces_each_segment_by_six(tree: str) -> None:
    r, _ = CURVE_STEPS[tree]
    for depth in range(4):
        pts = curve(tree, depth)
        assert len(pts) == 6**depth + 1
        assert abs(pts[0]) < TOL and abs(pts[-1] - 1) < 1e-9
        np.testing.assert_allclose(np.abs(np.diff(pts)), r**depth, atol=1e-9)


def test_curve_constants_match_riddle() -> None:
    assert CURVE_STEPS["pentadendrite"][0] == pytest.approx(0.34845, abs=1e-5)
    assert PENTADENDRITE_A_DEG == pytest.approx(11.81858573, abs=1e-6)
    assert CURVE_STEPS["pentigree"][0] == pytest.approx(0.381966, abs=1e-6)


@pytest.mark.parametrize("tree", TREES)
def test_auto_depth_is_deepest_printable_and_grows_with_size(tree: str) -> None:
    p = IfstreesParams(tree=tree)
    deepest = max_depth(p)
    assert generate(p).meta["depth"] == deepest
    assert max_depth(IfstreesParams(tree=tree, size_mm=120.0)) >= deepest
    with pytest.raises(ValueError, match="too deep"):
        generate(IfstreesParams(tree=tree, depth=deepest + 1))


@pytest.mark.parametrize("tree", TREES)
def test_motif_repeats_across_the_sheet(tree: str) -> None:
    """Rule 4.4: many holes spread over the whole inner area, not one centred illustration."""
    p = IfstreesParams(tree=tree)
    holes = [shapely.Polygon(h) for h in generate(p).holes]
    centres = np.array([(h.centroid.x, h.centroid.y) for h in holes])
    assert len(holes) >= 20
    for axis, extent in ((0, p.width_mm), (1, p.height_mm)):
        assert centres[:, axis].min() < extent / 4 and centres[:, axis].max() > 3 * extent / 4


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.2}, "min_feature"),
        ({"size_mm": 0.0}, "size_mm"),
        ({"size_mm": 3.0}, "too small"),
        ({"depth": -1}, "depth"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(IfstreesParams(**overrides))


def test_meta_reports_effective_params() -> None:
    meta = generate(IfstreesParams(tree="pentigree", size_mm=50.0, line_mm=2.0, depth=2, **SMALL)).meta
    assert meta["tree"] == "pentigree"
    assert meta["size_mm"] == 50.0
    assert meta["line_mm"] == 2.0
    assert meta["depth"] == 2
    assert meta["holes"] > 0
