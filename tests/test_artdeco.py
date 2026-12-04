import math
import re

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.artdeco import (
    ARCH_BAND,
    ARCH_BODY,
    ARCH_RAYS,
    CHEVRON_GROUP,
    CHEVRON_PITCH,
    FAN_BAND,
    FAN_RIBS,
    FAN_SPREAD_DEG,
    SUN_CORONA,
    SUN_RADIUS,
    SUN_RAYS,
    ArtdecoParams,
    generate,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
CENTRE = (40.0, 30.0)
MOTIFS = ["fans", "sunrise", "stepped", "chevrons", "arches"]
TOL = 0.05


def hole_geoms(**kwargs: object) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(ArtdecoParams(**kwargs)).holes]


def mirror_x(geom: shapely.Geometry, x: float) -> shapely.Geometry:
    return affinity.scale(geom, xfact=-1, yfact=1, origin=(x, 0.0))


@pytest.mark.parametrize("motif", MOTIFS)
def test_motif_passes_validation(motif: str) -> None:
    pattern = generate(ArtdecoParams(motif=motif, **SMALL))
    assert pattern.meta["motif"] == motif
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_passes_validation() -> None:
    report = validate(rasterize(generate(ArtdecoParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("motif", MOTIFS)
def test_holes_are_disjoint_and_mirror_symmetric(motif: str) -> None:
    # An unbridged closed band would be filled as one hole swallowing the holes inside it.
    holes = hole_geoms(motif=motif, **SMALL)
    union = shapely.union_all(holes)
    assert sum(h.area for h in holes) == pytest.approx(union.area, rel=1e-9)
    assert union.symmetric_difference(mirror_x(union, CENTRE[0])).area < 1e-3 * union.area


def test_fan_ribs_and_border_stay_inside_their_scallop() -> None:
    p = ArtdecoParams(**SMALL)
    r = p.unit_mm / 2
    disk = Point(CENTRE).buffer(r, quad_segs=32)
    front = [Point(CENTRE[0] + dx, CENTRE[1] + dy).buffer(r, quad_segs=32) for dx, dy in ((-r, r), (r, r), (0, 2 * r))]
    scallop = disk.difference(shapely.union_all(front))
    inside = [h for h in hole_geoms(**SMALL) if scallop.contains(h.representative_point())]
    # rib wedges plus border band segments, all kept inside the black scallop outline
    assert len(inside) >= FAN_RIBS
    outline = scallop.buffer(-p.line_mm / 2 + TOL)
    assert all(h.within(outline) for h in inside)
    # ribs fan out from the pivot at the scallop's bottom cusp, one on the axis: the two largest wedges
    # inside the border arc flank it, half a rib spacing to either side as seen from the pivot
    border = Point(CENTRE).buffer(r * (1 - FAN_BAND), quad_segs=32)
    wedges = sorted((h for h in inside if border.contains(h.representative_point())), key=lambda h: -h.area)[:2]
    pivot = (CENTRE[0], CENTRE[1] + r)
    directions = sorted(math.degrees(math.atan2(w.centroid.x - pivot[0], pivot[1] - w.centroid.y)) for w in wedges)
    half_spacing = FAN_SPREAD_DEG / (FAN_RIBS - 1)
    assert directions == pytest.approx([-half_spacing, half_spacing], abs=1.0)


def test_sunrise_sun_is_a_half_disk_ringed_by_corona_sectors() -> None:
    p = ArtdecoParams(motif="sunrise", **SMALL)
    w = p.line_mm / 2
    rs, rc = SUN_RADIUS * p.unit_mm, (SUN_RADIUS + SUN_CORONA) * p.unit_mm
    holes = hole_geoms(motif="sunrise", **SMALL)
    # the base row runs through the sheet centre with a sun rising from it
    sun = next(h for h in holes if h.contains(Point(CENTRE[0], CENTRE[1] - rs / 2)))
    expected = Point(CENTRE).buffer(rs - w, quad_segs=32).intersection(box(0, 0, 80, CENTRE[1] - w))
    assert sun.hausdorff_distance(expected) < 0.6
    corona = [h for h in holes if rs < h.centroid.distance(Point(CENTRE)) < rc and h.centroid.y < CENTRE[1]]
    assert len(corona) == SUN_RAYS
    assert np.ptp([h.area for h in corona]) < 0.01


def test_stepped_bands_are_bridged_on_the_ziggurat_axis() -> None:
    p = ArtdecoParams(motif="stepped", **SMALL)
    u = p.unit_mm
    base, apex = CENTRE[1] + u / 2, CENTRE[1] - u / 2
    holes = hole_geoms(motif="stepped", **SMALL)
    # holes of the central upright ziggurat, which stands on the row line u/2 below the centre
    inside = [h for h in holes if apex < h.centroid.y < base and abs((h.bounds[0] + h.bounds[2]) / 2 - CENTRE[0]) < TOL]
    assert len(inside) >= 2
    for hole in inside:
        assert hole.symmetric_difference(mirror_x(hole, CENTRE[0])).area < 1e-3 * hole.area
    # nested: every band arches over the core
    core = min(inside, key=lambda h: h.area)
    assert all(h.bounds[1] <= core.bounds[1] + TOL for h in inside)
    # the black bridge runs on the axis from the base up to the innermost band
    bridge = LineString([(CENTRE[0], base), (CENTRE[0], core.bounds[3] + TOL)])
    assert not any(h.intersects(bridge) for h in holes)


def test_chevron_columns_nest_in_groups_and_alternate_by_half_a_pitch() -> None:
    p = ArtdecoParams(motif="chevrons", width_mm=120.0, height_mm=120.0)
    u, pitch = p.unit_mm, CHEVRON_PITCH * p.unit_mm
    holes = hole_geoms(motif="chevrons", width_mm=120.0, height_mm=120.0)

    def apexes(x: float) -> np.ndarray:
        # whole chevrons of the column, not cut by the frame
        top, bottom = p.frame_mm + TOL, p.height_mm - p.frame_mm - TOL
        column = [
            h for h in holes
            if abs(h.centroid.x - x) < TOL and x - u / 2 < h.bounds[0] and h.bounds[2] < x + u / 2 and top < h.bounds[1] and h.bounds[3] < bottom
        ]
        assert all(h.area < 0.6 * box(*h.bounds).area for h in column)  # V-shaped, not bars
        return np.sort([h.bounds[3] for h in column])

    centre, neighbour = apexes(60.0), apexes(90.0)
    gaps = np.round(np.diff(centre) / pitch).astype(int)
    # CHEVRON_GROUP - 1 white chevrons one pitch apart, then a black band of one pitch
    assert set(gaps) == {1, 2}
    assert np.all(np.diff(np.flatnonzero(gaps == 2)) == CHEVRON_GROUP - 1)
    assert ((neighbour[0] - centre[0]) / pitch) % 1 == pytest.approx(0.5, abs=0.01)


def test_arch_window_has_three_equal_lights_and_a_sunray_fanlight() -> None:
    p = ArtdecoParams(motif="arches", width_mm=80.0, height_mm=110.0)
    sill = 55.0
    spring = sill - ARCH_BODY * p.unit_mm
    inner = p.unit_mm / 2 - ARCH_BAND * p.unit_mm
    holes = hole_geoms(motif="arches", width_mm=80.0, height_mm=110.0)
    lights = [h for h in holes if spring < h.centroid.y < sill and abs(h.centroid.x - CENTRE[0]) < inner]
    assert len(lights) == 3
    assert np.ptp([h.area for h in lights]) < 0.01
    widths = [h.bounds[2] - h.bounds[0] for h in lights]
    assert widths == pytest.approx([2 * inner / 3 - p.line_mm] * 3, abs=TOL)
    # the head holds a half-disk hub and ARCH_RAYS sectors, mirror images in pairs
    head = [h for h in holes if h.bounds[3] < spring and abs(h.centroid.x - CENTRE[0]) < inner]
    assert len(head) == ARCH_RAYS + 1
    head_union = shapely.union_all(head)
    assert head_union.symmetric_difference(mirror_x(head_union, CENTRE[0])).area < 1e-3 * head_union.area


def test_meta_reports_effective_params() -> None:
    pattern = generate(ArtdecoParams(motif="arches", unit_mm=32.5, **SMALL))
    assert pattern.name == "artdeco"
    assert pattern.meta == {"motif": "arches", "unit_mm": 32.5, "line_mm": 1.8, "holes": len(pattern.holes)}


def test_thin_lines_raise() -> None:
    with pytest.raises(ValueError, match="line_mm"):
        generate(ArtdecoParams(line_mm=1.2, **SMALL))


@pytest.mark.parametrize("motif", MOTIFS)
def test_small_unit_raises_with_a_feasible_suggestion(motif: str) -> None:
    with pytest.raises(ValueError, match=motif) as error:
        generate(ArtdecoParams(motif=motif, unit_mm=15.0, **SMALL))
    suggested = float(re.search(r"unit_mm >= ([\d.]+)", str(error.value)).group(1))
    report = validate(rasterize(generate(ArtdecoParams(motif=motif, unit_mm=suggested, **SMALL)), 300), 300, **SMALL)
    assert report.ok, str(report)
    with pytest.raises(ValueError):
        generate(ArtdecoParams(motif=motif, unit_mm=math.floor(suggested * 10) / 10 - 0.2, **SMALL))
