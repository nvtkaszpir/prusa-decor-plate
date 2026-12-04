import math
import re
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.girih import APOTHEM, CONTACT_ANGLE_DEG, GirihParams, Layout, decoration, generate, straps, tiles
from decor_plate.geometry import MATERIAL_CORNER_MM, inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
LAYOUTS = list(get_args(Layout))
KINDS = {
    "decagon_periodic": {"decagon", "bowtie"},
    "hexagon_bowtie": {"hexagon", "bowtie"},
    "pentagon_rhombus": {"pentagon", "hexagon", "rhombus"},
    "quasi_decagon": {"decagon", "hexagon", "bowtie"},
    "quasi_bowtie_hexagon": {"hexagon", "bowtie"},
}
TOL = 1e-6


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layout_validates_on_small_sheet(layout: str) -> None:
    pattern = generate(GirihParams(layout=layout, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_meta_and_validation() -> None:
    pattern = generate(GirihParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "girih")
    assert pattern.meta == {"layout": "decagon_periodic", "edge_mm": 14.0, "strap_mm": 1.8, "holes": len(pattern.holes)}
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_girih_tiles_cover_the_inner_area_exactly(layout: str) -> None:
    params = GirihParams(layout=layout, **SMALL)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    found = tiles(params)
    assert {kind for kind, _ in found} == KINDS[layout]
    polygons = [ShapelyPolygon(verts) for _, verts in found]
    clipped = sum(p.intersection(inner).area for p in polygons)
    assert clipped == pytest.approx(inner.area, rel=TOL)
    assert shapely.union_all(polygons).intersection(inner).area == pytest.approx(inner.area, rel=TOL)
    for _, verts in found:
        edges = np.roll(verts, -1, axis=0) - verts
        assert np.allclose(np.linalg.norm(edges, axis=1), params.edge_mm)
        # Girih edges all run along multiples of 36 degrees.
        steps = np.degrees(np.arctan2(edges[:, 1], edges[:, 0])) / 36
        assert np.allclose(steps, np.round(steps), atol=1e-9)


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    return math.degrees(math.acos(np.clip(abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_straps_cross_every_edge_midpoint_at_54_degrees_and_run_straight_on(layout: str) -> None:
    params = GirihParams(layout=layout, **SMALL)
    outgoing: dict[tuple[float, float], list[np.ndarray]] = {}
    for _, verts in tiles(params):
        mids = (verts + np.roll(verts, -1, axis=0)) / 2
        edges = np.roll(verts, -1, axis=0) - verts
        ends = []
        for line in decoration(verts):
            for end, inner in ((line[0], line[1]), (line[2], line[1])):
                (k,) = np.flatnonzero(np.linalg.norm(mids - end, axis=1) < 1e-6)
                assert _angle_deg(inner - end, edges[k]) == pytest.approx(CONTACT_ANGLE_DEG, abs=1e-6)
                ends.append(k)
                key = (round(float(end[0]), 4), round(float(end[1]), 4))
                outgoing.setdefault(key, []).append((inner - end) / np.linalg.norm(inner - end))
        # Two lines leave every edge midpoint of every tile.
        assert sorted(ends) == sorted(list(range(len(verts))) * 2)
    shared = [dirs for dirs in outgoing.values() if len(dirs) == 4]
    assert len(shared) > 20
    for dirs in shared:
        # A line entering a tile at a shared midpoint continues straight into the neighbour.
        for d in dirs:
            assert min(np.linalg.norm(d + e) for e in dirs) < 1e-6


def _nearest_centre(params: GirihParams, kind: str) -> Point:
    centre = np.array([params.width_mm / 2, params.height_mm / 2])
    centres = [verts.mean(axis=0) for k, verts in tiles(params) if k == kind]
    return Point(min(centres, key=lambda c: np.linalg.norm(c - centre)))


def _assert_rotational_symmetry(params: GirihParams, origin: Point, radius: float, order: int) -> None:
    disk = origin.buffer(radius, quad_segs=64)
    holes = shapely.union_all([ShapelyPolygon(h) for h in generate(params).holes]).intersection(disk)
    black = disk.difference(holes)
    assert holes.area > 0.2 * disk.area
    assert black.area > 0.05 * disk.area
    # The disk is symmetric, so the black straps inside it are symmetric when the holes are.
    turned = affinity.rotate(holes, 360.0 / order, origin=origin)
    assert holes.symmetric_difference(turned).area < 0.02 * holes.area


@pytest.mark.parametrize("layout", ["decagon_periodic", "quasi_decagon"])
def test_decagon_rosette_has_tenfold_symmetry(layout: str) -> None:
    params = GirihParams(layout=layout, **SMALL)
    origin = _nearest_centre(params, "decagon")
    assert origin.distance(Point(params.width_mm / 2, params.height_mm / 2)) < 1e-6
    _assert_rotational_symmetry(params, origin, 0.9 * APOTHEM * params.edge_mm, 10)


def test_pentagon_star_has_fivefold_symmetry() -> None:
    params = GirihParams(layout="pentagon_rhombus", edge_mm=16.0, **SMALL)
    pentagon_apothem = params.edge_mm / (2 * math.tan(math.pi / 5))
    _assert_rotational_symmetry(params, _nearest_centre(params, "pentagon"), 0.9 * pentagon_apothem, 5)


def test_quasi_layout_differs_from_the_lattice() -> None:
    # The pentagrid decagons leave gaps of several kinds, so hexagons sit among the decagons.
    params = GirihParams(layout="quasi_decagon")
    kinds = [kind for kind, _ in tiles(params)]
    assert kinds.count("hexagon") > 0 and kinds.count("decagon") > 2 * kinds.count("hexagon")


@pytest.mark.parametrize("layout", LAYOUTS)
def test_holes_lie_between_straps(layout: str) -> None:
    params = GirihParams(layout=layout, **SMALL)
    white = inner_box(params.width_mm, params.height_mm, params.frame_mm).difference(straps(params))
    holes = [ShapelyPolygon(h) for h in generate(params).holes]
    assert shapely.is_valid(holes).all()
    # Only the closing that rounds sharp material corners may reach past the straps.
    assert shapely.covers(white.buffer(MATERIAL_CORNER_MM + 1e-6), holes).all()


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"strap_mm": 1.0}, "min_feature"),
        ({"edge_mm": 0.0}, "edge_mm must be > 0"),
        ({"width_mm": 10.0}, "inner area"),
        ({"layout": "squares"}, "unknown layout"),
        ({"layout": "hexagon_bowtie", "edge_mm": 3.0}, "edge_mm >= "),
        ({"edge_mm": 30.0}, "would not repeat; use edge_mm <= 16.2"),
        ({"width_mm": SHEET_WIDTH_MM, "height_mm": SHEET_HEIGHT_MM, "edge_mm": 60.0, "strap_mm": 1.5}, "material inside the frame"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(GirihParams(**{**SMALL, **override}))


@pytest.mark.parametrize("layout", ["hexagon_bowtie", "quasi_bowtie_hexagon"])
def test_suggested_edge_is_feasible(layout: str) -> None:
    with pytest.raises(ValueError, match=r"edge_mm >= ([\d.]+)") as error:
        generate(GirihParams(layout=layout, edge_mm=3.0, **SMALL))
    suggested = float(re.search(r"edge_mm >= ([\d.]+)", str(error.value)).group(1))
    pattern = generate(GirihParams(layout=layout, edge_mm=suggested, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_generation_is_deterministic() -> None:
    params = GirihParams(layout="quasi_bowtie_hexagon", **SMALL)
    assert generate(params) == generate(params)
