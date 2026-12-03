import pytest
import shapely
from shapely import LineString, box
from shapely.affinity import translate
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.meander import MeanderParams, generate, key_arm, key_size, meander_motif, strokes
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-9
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def segments(points: list[tuple[int, int]]) -> list[LineString]:
    return [LineString(points[i : i + 2]) for i in range(len(points) - 1)]


def close_non_adjacent(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Pairs of non-consecutive segments closer than one unit (they would leave a too narrow white gap)."""
    segs = segments(points)
    return [(i, j) for i in range(len(segs)) for j in range(i + 2, len(segs)) if segs[i].distance(segs[j]) < 1 - TOL]


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_running_meander_is_orthogonal_and_keeps_one_unit_apart(turns: int) -> None:
    motif = meander_motif(turns)
    period = 4 * turns
    chain = [(x + k * period, y) for k in range(3) for x, y in motif]
    assert all(a[0] == b[0] or a[1] == b[1] for a, b in zip(chain, chain[1:]))
    assert motif[0] == (0, 0) and motif[-1] == (1, 0)
    assert {y for _, y in motif} == set(range(4 * turns))  # 4 turns - 1 units tall, one unit below each rule
    assert close_non_adjacent(chain) == []


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_key_arms_interlock_one_unit_apart_and_hang_from_their_rail(turns: int) -> None:
    size = key_size(turns)
    arm = key_arm(turns)
    lower = LineString(arm)
    upper = LineString([(size - 1 - x, size - y) for x, y in arm])
    rail_low, rail_high = LineString([(-size, 0), (2 * size, 0)]), LineString([(-size, size), (2 * size, size)])
    assert close_non_adjacent(arm) == []
    assert lower.distance(rail_low) == 0 and upper.distance(rail_high) == 0
    assert lower.distance(rail_high) == pytest.approx(1) and upper.distance(rail_low) == pytest.approx(1)
    assert lower.distance(upper) == pytest.approx(1)
    assert lower.distance(translate(upper, -size)) == pytest.approx(1)  # the neighbouring cell's upper key


@pytest.mark.parametrize(
    "params",
    [
        MeanderParams(),
        MeanderParams(style="grid"),
        MeanderParams(**SMALL, turns=1),
        MeanderParams(**SMALL, style="grid", turns=2, unit_mm=4.0, line_mm=2.2),
        MeanderParams(**SMALL, style="grid", turns=3, unit_mm=3.4, line_mm=1.8),
    ],
)
def test_strokes_and_frame_form_one_region(params: MeanderParams) -> None:
    w, h = params.width_mm, params.height_mm
    frame = box(0, 0, w, h).difference(inner_box(w, h, params.frame_mm))
    material = shapely.union_all([strokes(params), frame])
    assert isinstance(material, ShapelyPolygon)


def test_units_fit_whole_grid_and_never_shrink() -> None:
    p = MeanderParams(**SMALL)
    meta = generate(p).meta
    ux, uy = meta["unit_x_mm"], meta["unit_y_mm"]
    assert isinstance(ux, float) and isinstance(uy, float)
    assert ux >= p.unit_mm and uy >= p.unit_mm
    assert (p.width_mm - 2 * p.frame_mm) / ux == pytest.approx(round((p.width_mm - 2 * p.frame_mm) / ux), abs=1e-3)
    assert (p.height_mm - 2 * p.frame_mm) / uy == pytest.approx(round((p.height_mm - 2 * p.frame_mm) / uy), abs=1e-3)


def test_narrow_gap_raises() -> None:
    with pytest.raises(ValueError, match="min gap"):
        generate(MeanderParams(unit_mm=3.2, line_mm=1.9))


def test_too_many_turns_raises() -> None:
    with pytest.raises(ValueError, match="turns"):
        generate(MeanderParams(**SMALL, turns=4))


def test_bands_defaults_validate() -> None:
    report = validate(rasterize(generate(MeanderParams()), 200), 200)
    assert report.ok, str(report)


def test_grid_validates() -> None:
    p = MeanderParams(**SMALL, style="grid")
    report = validate(rasterize(generate(p), 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)
