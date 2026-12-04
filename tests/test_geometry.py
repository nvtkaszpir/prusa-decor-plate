from itertools import combinations

import pytest
import shapely
from shapely import box, union_all
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import QUAD_SEGS, cells_to_holes, hole_pattern, open_holes, rect

R = 0.77
MIN_FEATURE = 1.5
MIN_GAP = 1.5


def _polys(holes):
    return [ShapelyPolygon(h) for h in holes]


def _has_white_neck(hole: ShapelyPolygon) -> bool:
    """A neck narrower than ``MIN_GAP``: eroding by just under half the gap splits the hole."""
    return shapely.get_num_geometries(hole.buffer(-(MIN_GAP / 2 - 1e-3), quad_segs=16)) > 1


def test_pinched_strip_pieces_stay_min_feature_apart():
    bow_tie = union_all([box(0, 0, 6, 3), box(6, 1, 7, 2), box(7, 0, 13, 3)])
    pieces = _polys(open_holes([bow_tie], inset_mm=0.0, radius_mm=R, min_feature_mm=MIN_FEATURE))
    assert len(pieces) >= 2
    for a, b in combinations(pieces, 2):
        assert a.distance(b) >= MIN_FEATURE - 1e-6
    for p in pieces:
        assert not p.buffer(-(MIN_FEATURE / 2 - 0.01)).is_empty


def test_hourglass_waist_just_under_the_disk_becomes_a_bridge():
    # Two diamonds overlapping in a 1.5 mm waist: the eroded cores are 0.68 mm apart, closer than
    # 2 * R, so dilating them together would fuse them back through a ~1.38 mm white neck.
    hourglass = union_all([
        ShapelyPolygon([(-5, 0), (0, -5), (5, 0), (0, 5)]),
        ShapelyPolygon([(3.5, 0), (8.5, -5), (13.5, 0), (8.5, 5)]),
    ])
    pieces = _polys(open_holes([hourglass], inset_mm=0.0, radius_mm=R, min_feature_mm=MIN_FEATURE))
    assert len(pieces) == 2
    a, b = pieces
    assert a.distance(b) >= MIN_FEATURE - 1e-6
    assert not any(_has_white_neck(p) for p in pieces)


def test_dumbbell_waist_just_under_the_disk_never_leaves_a_neck():
    for waist in (1.45, 1.5, 1.53):  # all just under 2 * R
        half = (9 - (waist / 2) ** 2) ** 0.5  # two 3 mm disks overlapping in a ``waist`` wide lens
        dumbbell = union_all([shapely.Point(0, 0).buffer(3, quad_segs=32), shapely.Point(2 * half, 0).buffer(3, quad_segs=32)])
        pieces = _polys(open_holes([dumbbell], inset_mm=0.0, radius_mm=R, min_feature_mm=MIN_FEATURE))
        assert len(pieces) == 2
        assert pieces[0].distance(pieces[1]) >= MIN_FEATURE - 1e-6
        assert not any(_has_white_neck(p) for p in pieces)


def test_unpinched_shape_matches_plain_opening():
    shape = box(0, 0, 10, 4)
    (hole,) = _polys(open_holes([shape], inset_mm=0.0, radius_mm=R, min_feature_mm=MIN_FEATURE))
    plain = shape.buffer(-R, join_style="mitre").buffer(R, quad_segs=QUAD_SEGS)
    assert hole.symmetric_difference(plain).area < 1e-3


def test_cells_to_holes_keeps_line_width_between_neighbours():
    line = 2.0
    a, b = _polys(
        cells_to_holes([box(0, 0, 8, 8), box(8, 0, 16, 8)], line_mm=line, radius_mm=R, min_feature_mm=MIN_FEATURE)
    )
    assert a.distance(b) >= line - 1e-6


def test_cells_to_holes_rejects_borders_thinner_than_min_feature():
    with pytest.raises(ValueError, match="line_mm >= 1.5"):
        cells_to_holes([box(0, 0, 8, 8)], line_mm=0.3, radius_mm=R, min_feature_mm=MIN_FEATURE)


def test_open_holes_rejects_a_radius_below_half_the_min_gap():
    with pytest.raises(ValueError, match="radius_mm >= 0.75"):
        open_holes([box(0, 0, 8, 8)], inset_mm=0.0, radius_mm=0.3, min_feature_mm=MIN_FEATURE)
    with pytest.raises(ValueError, match="radius_mm >= 1.1"):
        open_holes([box(0, 0, 8, 8)], inset_mm=0.0, radius_mm=R, min_feature_mm=MIN_FEATURE, min_gap_mm=2.2)


def test_hole_pattern_rejects_holes_reaching_into_the_frame():
    meta: dict[str, object] = {}
    hole_pattern(100, 80, 5, [rect(5, 5, 20, 20), rect(80, 60, 95, 75)], "edge", meta)  # touching is fine
    with pytest.raises(ValueError, match="frame"):
        hole_pattern(100, 80, 5, [rect(10, 4.9, 20, 20)], "intrusion", meta)
    with pytest.raises(ValueError, match="frame"):
        hole_pattern(100, 80, 5, [rect(80, 60, 95.1, 70)], "intrusion", meta)


def test_coords_snaps_rings_that_rounding_would_fold() -> None:
    from decor_plate.geometry import coords

    # Valid ring whose tiny wiggle at (5, 10) folds into a zero-width spike when rounded to 4 decimals.
    ring = [(0, 0), (10, 0), (10, 10), (5.000009, 9.999995), (5.000002, 10.000054), (4.999972, 10.000006), (0, 10)]
    poly = ShapelyPolygon(ring)
    assert poly.is_valid
    assert not ShapelyPolygon([(round(x, 4), round(y, 4)) for x, y in ring]).is_valid
    out = ShapelyPolygon(coords(poly))
    assert out.is_valid
    assert out.symmetric_difference(poly).area < 1e-4  # moved by at most one 0.1 um grid step
