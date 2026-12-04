import math
import re

import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import inner_box
from decor_plate.kumiko import KumikoParams, cell_size, generate, laths
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
MOTIFS = ["asanoha", "kikko", "goma", "sakura", "yae_asanoha"]

# Multiplicities of congruent openings inside one whole grid triangle, smallest class count first.
TRIANGLE_OPENINGS = {
    "asanoha": [3],  # three leaf triangles
    "kikko": [3],  # three kites around the centre
    "goma": [1, 3, 3],  # centre triangle, three corner diamonds, three seeds along the sides
    "sakura": [3, 3],  # three corner triangles, three petals
    "yae_asanoha": [3, 6],  # thin inner leaves on the sides, six leaves around the centre
}


def hole_geoms(pattern: Pattern) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in pattern.holes]


def hole_union(pattern: Pattern) -> BaseGeometry:
    return shapely.union_all(hole_geoms(pattern))


def congruence_classes(areas: list[float]) -> list[int]:
    """Sizes of the groups of areas equal within 1 %, sorted."""
    groups: list[list[float]] = []
    for area in sorted(areas):
        if groups and area <= groups[-1][0] * 1.01:
            groups[-1].append(area)
        else:
            groups.append([area])
    return sorted(len(g) for g in groups)


@pytest.mark.parametrize("motif", MOTIFS)
def test_motif_validates(motif: str) -> None:
    pattern = generate(KumikoParams(motif=motif, width_mm=80.0, height_mm=60.0))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize("motif", MOTIFS)
def test_laths_and_frame_form_one_connected_polygon(motif: str) -> None:
    params = KumikoParams(**SMALL, motif=motif)
    sheet = shapely.box(0.0, 0.0, params.width_mm, params.height_mm)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    # The frame band reaches TOL into the inner area so float noise at the clip line cannot split it.
    frame = sheet.difference(inner.buffer(-TOL, join_style="mitre"))
    assert shapely.union_all([frame, laths(params)]).geom_type == "Polygon"


@pytest.mark.parametrize("motif", MOTIFS)
def test_holes_lie_between_laths(motif: str) -> None:
    params = KumikoParams(**SMALL, motif=motif)
    holes = hole_geoms(generate(params))
    assert holes
    assert shapely.is_valid(holes).all()
    white = inner_box(params.width_mm, params.height_mm, params.frame_mm).difference(laths(params))
    assert shapely.covers(white.buffer(TOL), holes).all()


@pytest.mark.parametrize("motif", MOTIFS)
def test_grid_joint_at_sheet_centre_has_sixfold_symmetry(motif: str) -> None:
    params = KumikoParams(**SMALL, motif=motif)
    origin = Point(params.width_mm / 2, params.height_mm / 2)
    disk = origin.buffer(min(0.75 * cell_size(params), 20.0), quad_segs=64)
    star = hole_union(generate(params)).intersection(disk)
    assert star.area > 0.2 * disk.area
    for turns in (1, 2, 3):
        turned = affinity.rotate(star, 60.0 * turns, origin=origin)
        assert star.symmetric_difference(turned).area < 0.01 * star.area


@pytest.mark.parametrize("motif", MOTIFS)
def test_one_grid_triangle_holds_the_motif_openings(motif: str) -> None:
    params = KumikoParams(motif=motif, width_mm=120.0, height_mm=120.0)
    a = cell_size(params)
    cx, cy = params.width_mm / 2, params.height_mm / 2
    triangle = ShapelyPolygon([(cx, cy), (cx + a, cy), (cx + a / 2, cy + a * math.sqrt(3) / 2)])
    inside = [h for h in hole_geoms(generate(params)) if triangle.buffer(TOL).covers(h)]
    assert congruence_classes([h.area for h in inside]) == TRIANGLE_OPENINGS[motif]


def test_asanoha_leaves_meet_at_the_triangle_centre_one_per_side() -> None:
    # Each leaf triangle has its 120 degree corner on the grid triangle centre and its base on one grid side.
    params = KumikoParams(motif="asanoha", width_mm=120.0, height_mm=120.0)
    a = params.cell_mm
    cx, cy = params.width_mm / 2, params.height_mm / 2
    centre = Point(cx + a / 2, cy + a * math.sqrt(3) / 6)
    leaves = [h for h in hole_geoms(generate(params)) if h.distance(centre) < params.line_mm]
    # Leaf centroids sit on the directions from the centre to the side midpoints (y down: 30, 150, 270 degrees).
    angles = sorted(math.degrees(math.atan2(h.centroid.y - centre.y, h.centroid.x - centre.x)) % 360 for h in leaves)
    assert angles == pytest.approx([30.0, 150.0, 270.0], abs=0.5)


def test_yae_asanoha_default_cell_doubles_and_explicit_cells_win() -> None:
    assert generate(KumikoParams(**SMALL, motif="yae_asanoha")).meta["cell_mm"] == 48.0
    assert generate(KumikoParams(**SMALL, motif="yae_asanoha", cell_mm=40.0)).meta["cell_mm"] == 40.0
    assert generate(KumikoParams(**SMALL, motif="goma")).meta["cell_mm"] == 24.0


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"cell_mm": 0.0}, "cell_mm must be > 0"),
        ({"corner_mm": -1.0}, "corner_mm"),
        ({"width_mm": 10.0}, "inner area"),
        ({"cell_mm": 8.0}, "cell_mm >= "),
        ({"cell_mm": 24.5, "motif": "yae_asanoha"}, "cell_mm >= "),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(KumikoParams(**{**SMALL, **override}))


@pytest.mark.parametrize("motif", ["asanoha", "yae_asanoha"])
def test_suggested_cell_size_is_feasible(motif: str) -> None:
    with pytest.raises(ValueError, match=r"cell_mm >= ([\d.]+)") as error:
        generate(KumikoParams(**SMALL, motif=motif, cell_mm=8.0))
    suggested = float(re.search(r"cell_mm >= ([\d.]+)", str(error.value)).group(1))
    assert generate(KumikoParams(**SMALL, motif=motif, cell_mm=suggested)).holes


def test_default_sheet_meta_and_validation() -> None:
    pattern = generate(KumikoParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "kumiko")
    assert pattern.meta == {
        "motif": "asanoha",
        "cell_mm": 24.0,
        "line_mm": 1.8,
        "corner_mm": 0.6,
        "holes": len(pattern.holes),
    }
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
