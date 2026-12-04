import typing

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.jali import Design, JaliParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

DESIGNS = typing.get_args(Design)
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def holes(p: JaliParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(p).holes]


def interior(p: JaliParams) -> list[ShapelyPolygon]:
    """Holes that do not touch the area near the frame (complete openings)."""
    box = shapely.box(p.frame_mm + 1, p.frame_mm + 1, p.width_mm - p.frame_mm - 1, p.height_mm - p.frame_mm - 1)
    return [h for h in holes(p) if box.contains(h)]


def centre_hole(p: JaliParams) -> ShapelyPolygon:
    centre = Point(p.width_mm / 2, p.height_mm / 2)
    return next(h for h in holes(p) if h.contains(centre))


@pytest.mark.parametrize("design", DESIGNS)
def test_design_passes_validation(design: str) -> None:
    report = validate(rasterize(generate(JaliParams(design=design, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_passes_validation() -> None:
    report = validate(rasterize(generate(JaliParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("design", DESIGNS)
def test_openings_are_at_least_one_web_apart(design: str) -> None:
    p = JaliParams(design=design, **SMALL)
    geoms = np.array(holes(p), dtype=object)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=p.web_mm - 0.05)
    assert all(a == b for a, b in zip(left, right, strict=True))


def test_star_octagon_has_octagon_at_cell_centre() -> None:
    p = JaliParams(design="star_octagon")
    hole = centre_hole(p)
    turned = shapely.affinity.rotate(hole, 45, origin=(p.width_mm / 2, p.height_mm / 2))
    assert hole.symmetric_difference(turned).area < 0.05 * hole.area
    assert hole.area < 0.05 * p.cell_mm**2


def test_hexagonal_mesh_has_hexagons_six_times_triangles() -> None:
    areas = sorted(h.area for h in interior(JaliParams(design="hexagonal")))
    small, large = areas[0], areas[-1]
    assert large / small > 4
    assert all(a < 1.1 * small or a > 0.9 * large for a in areas)


def test_lozenge_openings_are_congruent_rounded_diamonds() -> None:
    p = JaliParams(design="lozenge")
    found = interior(p)
    areas = np.array([h.area for h in found])
    assert np.ptp(areas) < 0.01 * areas.mean()
    hole = found[0]
    minx, miny, maxx, maxy = hole.bounds
    assert maxy - miny > 1.15 * (maxx - minx)  # tall diamonds
    assert len(hole.exterior.coords) > 12  # rounded corners, not a bare four-sided diamond


def test_interlace_has_bridged_band_channels() -> None:
    p = JaliParams(design="interlace")
    found = interior(p)
    elongations = []
    for h in found:
        rect = shapely.minimum_rotated_rectangle(h)
        xs, ys = rect.exterior.coords.xy
        sides = sorted(np.hypot(np.diff(xs), np.diff(ys))[:2])
        elongations.append(sides[1] / sides[0])
    channels = [e for e in elongations if e > 3]
    # Bridges cut every channel, so channels are shorter than the diagonal span of the sheet.
    assert len(channels) > 20
    assert max(h.length for h in found) < 3 * p.cell_mm * 2


def test_mughal_flower_is_eight_fold_symmetric() -> None:
    p = JaliParams(design="mughal_flower")
    hole = centre_hole(p)
    turned = shapely.affinity.rotate(hole, 45, origin=(p.width_mm / 2, p.height_mm / 2))
    assert hole.symmetric_difference(turned).area < 0.02 * hole.area
    assert hole.area < hole.convex_hull.area * 0.98  # petal notches


def test_deterministic() -> None:
    assert generate(JaliParams(design="interlace", **SMALL)) == generate(JaliParams(design="interlace", **SMALL))


def test_meta_reports_design() -> None:
    meta = generate(JaliParams(design="lozenge", **SMALL)).meta
    assert meta["design"] == "lozenge" and meta["web_mm"] == 2.2


@pytest.mark.parametrize("overrides", [{"web_mm": 1.0}, {"cell_mm": 10.0}])
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="use"):
        generate(JaliParams(**overrides))
