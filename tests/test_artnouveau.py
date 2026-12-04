import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.artnouveau import (
    EYE_RX,
    EYE_RY,
    EYE_Y,
    GLASGOW_PERIOD,
    PUPIL,
    SQUARE_PITCH,
    STEM_GAP,
    ArtnouveauParams,
    generate,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
CENTRE = (40.0, 30.0)
MOTIFS = ["whiplash", "peacock", "glasgow_grid", "lily_lattice", "secession_squares"]
TOL = 0.05


def hole_geoms(**kwargs: object) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(ArtnouveauParams(**kwargs)).holes]


def holes_at(holes: list[ShapelyPolygon], x: float, y: float) -> list[ShapelyPolygon]:
    return [h for h in holes if h.contains(Point(x, y))]


@pytest.mark.parametrize("motif", MOTIFS)
def test_motif_passes_validation(motif: str) -> None:
    pattern = generate(ArtnouveauParams(motif=motif, **SMALL))
    assert pattern.meta["motif"] == motif
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("motif", MOTIFS)
def test_full_sheet_passes_validation(motif: str) -> None:
    report = validate(rasterize(generate(ArtnouveauParams(motif=motif)), 200), 200)
    assert report.ok, str(report)


def test_default_is_whiplash() -> None:
    assert ArtnouveauParams().motif == "whiplash"
    assert generate(ArtnouveauParams()).meta["motif"] == "whiplash"


@pytest.mark.parametrize("motif", MOTIFS)
def test_holes_disjoint_and_deterministic(motif: str) -> None:
    holes = hole_geoms(motif=motif, **SMALL)
    union = shapely.union_all(holes)
    assert sum(h.area for h in holes) == pytest.approx(union.area, rel=1e-9)
    assert generate(ArtnouveauParams(motif=motif, **SMALL)) == generate(ArtnouveauParams(motif=motif, **SMALL))


@pytest.mark.parametrize("motif", ["peacock", "glasgow_grid", "lily_lattice", "secession_squares"])
def test_symmetric_motifs_are_mirror_symmetric(motif: str) -> None:
    union = shapely.union_all(hole_geoms(motif=motif, **SMALL))
    mirrored = affinity.scale(union, xfact=-1, yfact=1, origin=(CENTRE[0], 0.0))
    assert union.symmetric_difference(mirrored).area < 1e-3 * union.area


def test_whiplash_curls_are_free_ends_inside_one_strip() -> None:
    # A curl's centre lies in the same white region as the space around it: the spiral is open, not a ring.
    p = ArtnouveauParams(**SMALL)
    u = p.unit_mm
    curl = (CENTRE[0] + 0.5 * u, CENTRE[1] + 1.5 * u * 0.25 - 0.25 * u)
    found = holes_at(hole_geoms(**SMALL), *curl)
    assert len(found) == 1
    outside = Point(curl[0], curl[1] - 0.25 * u)
    assert found[0].contains(outside)


def test_peacock_eye_ring_around_black_pupil() -> None:
    p = ArtnouveauParams(motif="peacock", **SMALL)
    r = p.unit_mm / 2
    ex, ey = CENTRE[0], CENTRE[1] + EYE_Y * r
    holes = hole_geoms(motif="peacock", **SMALL)
    assert not holes_at(holes, ex, ey)  # pupil is black
    # the white eye band between the pupil and the eye outline, beside the pupil
    band = holes_at(holes, ex + (1 + PUPIL) / 2 * EYE_RX * r, ey)
    assert len(band) == 1
    eye = Point(0, 0).buffer(1.0, quad_segs=64)
    eye = affinity.translate(affinity.scale(eye, EYE_RX * r, EYE_RY * r, origin=(0, 0)), ex, ey)
    assert band[0].within(eye.buffer(-p.line_mm / 2 + TOL))
    # the spine cuts the band below the pupil
    assert not holes_at(holes, ex, ey + (1 + PUPIL) / 2 * EYE_RY * r)


def test_glasgow_stem_and_grid_squares() -> None:
    p = ArtnouveauParams(motif="glasgow_grid", **SMALL)
    g = STEM_GAP * p.unit_mm
    holes = hole_geoms(motif="glasgow_grid", **SMALL)
    x, y = CENTRE
    # the 3 x 3 grid of white squares on the stem
    squares = [holes_at(holes, x + a * g, y + b * g) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    assert all(len(s) == 1 for s in squares)
    assert len({id(s[0]) for s in squares}) == 9
    assert all(s[0].area < g * g for s in squares)
    # the white slot between the two stem lines runs on from the grid towards the leaf row
    slot = holes_at(holes, x, y + GLASGOW_PERIOD * p.unit_mm / 4)
    assert len(slot) == 1 and slot[0].bounds[2] - slot[0].bounds[0] < g


def test_lily_cup_is_its_own_hole_on_the_cell_axis() -> None:
    p = ArtnouveauParams(motif="lily_lattice", **SMALL)
    holes = hole_geoms(motif="lily_lattice", **SMALL)
    # the cell centred on the sheet centre column, a quarter period below the crossing at the centre
    x, y = CENTRE[0], CENTRE[1] + 2.4 * p.unit_mm / 4
    cup = holes_at(holes, x, y - 0.05 * p.unit_mm)
    assert len(cup) == 1
    assert cup[0].bounds[2] - cup[0].bounds[0] < 0.4 * p.unit_mm
    cell = holes_at(holes, x + 0.35 * p.unit_mm, y)
    assert len(cell) == 1 and cell[0] is not cup[0]


def test_secession_cells_alternate_black_centre_and_corners() -> None:
    size = {"width_mm": 120.0, "height_mm": 60.0}
    p = ArtnouveauParams(motif="secession_squares", **size)
    q = SQUARE_PITCH * p.unit_mm
    holes = hole_geoms(motif="secession_squares", **size)
    x, y = 60.0, 30.0
    assert not holes_at(holes, x, y)  # centre square black
    assert holes_at(holes, x + q, y + q)  # corner square white
    xn = x + p.unit_mm
    assert holes_at(holes, xn, y)  # neighbour: centre white
    assert not holes_at(holes, xn + 1.25 * q, y + 1.25 * q)  # corner black


def test_thin_lines_rejected() -> None:
    with pytest.raises(ValueError, match="line_mm >= 1.5"):
        generate(ArtnouveauParams(line_mm=1.0))


@pytest.mark.parametrize("motif", MOTIFS)
def test_small_unit_rejected_with_suggestion(motif: str) -> None:
    with pytest.raises(ValueError, match=r"use unit_mm >= (\d+(\.\d)?)") as err:
        generate(ArtnouveauParams(motif=motif, unit_mm=10.0, **SMALL))
    suggested = float(err.value.args[0].rsplit(">= ", 1)[1])
    report = validate(rasterize(generate(ArtnouveauParams(motif=motif, unit_mm=suggested, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)
