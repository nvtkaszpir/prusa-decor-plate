import math
import re
import statistics

import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fence import FenceParams, generate, groove_mm, slat_mm, wires
from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
MESHES = ["chainlink", "chicken_wire", "expanded_metal", "welded_mesh", "lattice_fence"]


def hole_geoms(pattern: Pattern) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in pattern.holes]


def interior_holes(params: FenceParams) -> list[ShapelyPolygon]:
    """Holes clear of the inner edge, i.e. whole mesh openings."""
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    core = inner.buffer(-TOL - 0.5, join_style="mitre")
    return [h for h in hole_geoms(generate(params)) if core.contains(h)]


def extents(hole: ShapelyPolygon) -> tuple[float, float]:
    x0, y0, x1, y1 = hole.bounds
    return x1 - x0, y1 - y0


def typical(holes: list[ShapelyPolygon]) -> list[ShapelyPolygon]:
    """The holes of the most common size (within 2 % of the median of the largest half)."""
    areas = sorted(h.area for h in holes)
    ref = statistics.median(areas[len(areas) // 2 :])
    return [h for h in holes if abs(h.area - ref) <= 0.02 * ref]


@pytest.mark.parametrize("mesh", MESHES)
def test_mesh_validates(mesh: str) -> None:
    pattern = generate(FenceParams(mesh=mesh, width_mm=80.0, height_mm=60.0))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize("mesh", MESHES)
def test_wires_and_frame_form_one_connected_polygon(mesh: str) -> None:
    params = FenceParams(**SMALL, mesh=mesh)
    sheet = shapely.box(0.0, 0.0, params.width_mm, params.height_mm)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    frame = sheet.difference(inner.buffer(-TOL, join_style="mitre"))
    assert shapely.union_all([frame, wires(params)]).geom_type == "Polygon"


@pytest.mark.parametrize("mesh", MESHES)
def test_holes_lie_between_wires(mesh: str) -> None:
    params = FenceParams(**SMALL, mesh=mesh)
    holes = hole_geoms(generate(params))
    assert holes
    assert shapely.is_valid(holes).all()
    white = inner_box(params.width_mm, params.height_mm, params.frame_mm).difference(wires(params))
    # Holes may round the sharp wire corners by the material-corner closing (0.25 mm).
    assert shapely.covers(white.buffer(0.3), holes).all()


def test_chainlink_square_diamonds_and_knuckles_on_top_and_bottom() -> None:
    params = FenceParams(mesh="chainlink", width_mm=120.0, height_mm=120.0)
    holes = hole_geoms(generate(params))
    diamonds = typical(interior_holes(params))
    assert len(diamonds) >= 20
    for diamond in diamonds:
        w, h = extents(diamond)
        assert w == pytest.approx(h, rel=0.15)
        assert w < params.cell_mm
        assert 0.5 < diamond.area / (w * h) < 0.65
    # Knuckle loops: small round holes in a row along the top and bottom edges only, one per wire pair.
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    _, y0, _, y1 = inner.bounds
    loops = [h for h in holes if h.area < 0.1 * diamonds[0].area]
    tops = [h for h in loops if h.centroid.y < y0 + 4 * params.wire_mm]
    bottoms = [h for h in loops if h.centroid.y > y1 - 4 * params.wire_mm]
    assert len(tops) + len(bottoms) == len(loops)
    expected = (inner.bounds[2] - inner.bounds[0]) / params.cell_mm
    for row in (tops, bottoms):
        assert abs(len(row) - expected) <= 2
        assert all(4 * h.area / (math.pi * extents(h)[0] ** 2) > 0.8 for h in row)  # round


def test_chicken_wire_openings_are_tall_hexagons_in_offset_rows() -> None:
    params = FenceParams(mesh="chicken_wire", width_mm=120.0, height_mm=120.0)
    hexes = typical(interior_holes(params))
    assert len(hexes) >= 10
    for hexagon in hexes:
        w, h = extents(hexagon)
        assert h > 1.15 * w
        # Six-sided: the hexagon fills between a diamond (1/2) and its box (1) - about 3/4 of its bounding box.
        assert 0.6 < hexagon.area / (w * h) < 0.85
    xs = sorted({round(h.centroid.x / (params.cell_mm / 2)) for h in hexes})
    assert all(b - a == 1 for a, b in zip(xs, xs[1:], strict=False))  # rows offset by half a cell


def test_expanded_metal_openings_are_flat_diamonds_staggered() -> None:
    params = FenceParams(mesh="expanded_metal", width_mm=120.0, height_mm=120.0)
    holes = typical(interior_holes(params))
    assert len(holes) >= 30
    for hole in holes:
        w, h = extents(hole)
        assert w > 1.5 * h
    # Bond bars flatten the top and bottom tips: the opening is wider than a pure diamond at mid-height.
    hole = holes[0]
    x0, y0, x1, y1 = hole.bounds
    assert hole.area > 0.5 * (x1 - x0) * (y1 - y0)
    rows: dict[int, set[int]] = {}
    for h in holes:
        rows.setdefault(round(h.centroid.y / (params.cell_mm * 0.55 / 2)), set()).add(round(h.centroid.x / (params.cell_mm / 2)) % 2)
    assert all(len(parity) == 1 for parity in rows.values())
    assert len({next(iter(p)) for p in rows.values()}) == 2


def test_welded_mesh_rectangles_on_a_two_by_four_grid() -> None:
    params = FenceParams(mesh="welded_mesh", width_mm=120.0, height_mm=120.0)
    holes = typical(interior_holes(params))
    assert len(holes) >= 20
    for hole in holes:
        w, h = extents(hole)
        assert w == pytest.approx(params.cell_mm / 2 - params.wire_mm, abs=0.05)
        assert h == pytest.approx(params.cell_mm - params.wire_mm, abs=0.05)
        # Weld beads bite the corners well beyond the fillet.
        assert hole.area < 0.95 * w * h
    cx, cy = params.width_mm / 2, params.height_mm / 2
    for hole in holes:
        assert ((hole.centroid.x - cx) / (params.cell_mm / 2)) % 1 == pytest.approx(0.5, abs=0.01)
        assert ((hole.centroid.y - cy) / params.cell_mm) % 1 == pytest.approx(0.5, abs=0.01)


def test_lattice_fence_grooves_run_through_on_falling_slats_only() -> None:
    params = FenceParams(mesh="lattice_fence", width_mm=120.0, height_mm=120.0)
    groove = groove_mm(params)
    grooves = [h for h in hole_geoms(generate(params)) if h.minimum_rotated_rectangle.buffer(-groove).is_empty]
    long_ = [g for g in grooves if g.length > 6 * params.cell_mm]
    short = [g for g in grooves if g.length < 2 * params.cell_mm]
    assert long_ and short
    for g in long_:  # falling: down-right in y-down coordinates
        (ax, ay), (bx, by) = g.minimum_rotated_rectangle.exterior.coords[:2]
        assert {round(abs(math.degrees(math.atan2(by - ay, bx - ax))) % 180)} <= {45, 135}
    # Short grooves end at the falling slats laid over them: length = pitch - slat (rounded ends shorten it).
    assert max(g.length / 2 for g in short) <= params.cell_mm - slat_mm(params) + groove + TOL
    # Square openings between the slats.
    squares = typical(interior_holes(params))
    side = params.cell_mm - slat_mm(params)
    assert all(h.area == pytest.approx(side**2, rel=0.05) for h in squares)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"wire_mm": 1.0}, "min_feature"),
        ({"cell_mm": 0.0}, "cell_mm must be > 0"),
        ({"cell_mm": 40.0}, "cell_mm <= "),
        ({"cell_mm": 4.0}, "cell_mm >= "),
        ({"cell_mm": 5.0, "mesh": "lattice_fence"}, "cell_mm >= "),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(FenceParams(**{**SMALL, **override}))


@pytest.mark.parametrize("mesh", MESHES)
def test_suggested_cell_size_is_feasible(mesh: str) -> None:
    with pytest.raises(ValueError, match=r"cell_mm >= ([\d.]+)") as error:
        generate(FenceParams(**SMALL, mesh=mesh, cell_mm=4.0))
    suggested = float(re.search(r"cell_mm >= ([\d.]+)", str(error.value)).group(1))
    pattern = generate(FenceParams(**SMALL, mesh=mesh, cell_mm=suggested))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_meta_and_validation() -> None:
    pattern = generate(FenceParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "fence")
    assert pattern.meta == {"mesh": "chainlink", "cell_mm": 14.0, "wire_mm": 1.8, "holes": len(pattern.holes)}
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
