from itertools import combinations

from shapely import box, union_all
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import QUAD_SEGS, cells_to_holes, open_holes

R = 0.77
MIN_FEATURE = 1.5


def _polys(holes):
    return [ShapelyPolygon(h) for h in holes]


def test_pinched_strip_pieces_stay_min_feature_apart():
    bow_tie = union_all([box(0, 0, 6, 3), box(6, 1, 7, 2), box(7, 0, 13, 3)])
    pieces = _polys(open_holes([bow_tie], inset_mm=0.0, radius_mm=R, min_feature_mm=MIN_FEATURE))
    assert len(pieces) >= 2
    for a, b in combinations(pieces, 2):
        assert a.distance(b) >= MIN_FEATURE - 1e-6
    for p in pieces:
        assert not p.buffer(-(MIN_FEATURE / 2 - 0.01)).is_empty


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
