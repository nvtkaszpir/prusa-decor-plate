import typing

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.bargello import BargelloParams, Motif, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

MOTIFS = typing.get_args(Motif)
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def holes(p: BargelloParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(p).holes]


def rows(p: BargelloParams) -> list[ShapelyPolygon]:
    """Holes running (almost) edge to edge, top to bottom."""
    inner = p.width_mm - 2 * p.frame_mm
    full = [h for h in holes(p) if h.bounds[2] - h.bounds[0] > inner - 3 * p.min_feature_mm - 1]
    return sorted(full, key=lambda h: h.centroid.y)


@pytest.mark.parametrize("motif", MOTIFS)
def test_motif_passes_validation(motif: str) -> None:
    report = validate(rasterize(generate(BargelloParams(motif=motif, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_passes_validation() -> None:
    report = validate(rasterize(generate(BargelloParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("motif", MOTIFS)
@pytest.mark.parametrize("seed", [1, 2, 3, 7])
def test_seeds_pass_validation(motif: str, seed: int) -> None:
    report = validate(rasterize(generate(BargelloParams(motif=motif, seed=seed, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("motif", MOTIFS)
def test_rows_are_separated_and_kept(motif: str) -> None:
    p = BargelloParams(motif=motif)
    found = holes(p)
    geoms = np.array(found, dtype=object)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=p.min_feature_mm - 0.05)
    assert all(a == b for a, b in zip(left, right, strict=True))
    assert len(found) > 20


def test_flame_rows_run_edge_to_edge_with_tall_peaks() -> None:
    p = BargelloParams(motif="flame")
    found = rows(p)
    assert len(found) > 12
    edge = p.frame_mm + p.min_feature_mm + 0.1
    partial = [h for h in holes(p) if h not in found]
    assert all(h.bounds[1] < edge or h.bounds[3] > p.height_mm - edge for h in partial)  # only clipped at top/bottom
    heights = [h.bounds[3] - h.bounds[1] for h in found[1:-1]]
    assert min(heights) > 5 * p.step_mm  # tall flames, 10 half-column steps high


def test_wave_steps_rows_are_soft_and_dense() -> None:
    p = BargelloParams(motif="wave_steps")
    found = rows(p)
    flame = rows(BargelloParams(motif="flame"))
    assert len(found) > len(flame)
    heights = [h.bounds[3] - h.bounds[1] for h in found[1:-1]]
    assert max(heights) < 2 * p.step_mm + p.band_mm + 0.5


def test_pomegranate_rows_alternate_mirrored() -> None:
    p = BargelloParams(motif="pomegranate")
    found = rows(p)
    assert len(found) > 10
    for upper, lower in zip(found[2:-3], found[3:-2], strict=True):
        axis = (upper.centroid.y + lower.centroid.y) / 2
        mirrored = shapely.affinity.scale(upper, 1, -1, origin=(0, axis))
        assert mirrored.symmetric_difference(lower).area < 0.15 * lower.area
        assert upper.symmetric_difference(shapely.affinity.translate(lower, 0, upper.centroid.y - lower.centroid.y)).area > 0.5 * lower.area


def test_diamond_crossings_are_bridged() -> None:
    p = BargelloParams(motif="diamond")
    found = holes(p)
    assert len(found) > 20
    # A white row would span the sheet; bridges cut every row into pieces one lozenge wide.
    assert max(h.bounds[2] - h.bounds[0] for h in found) < 8 * p.step_mm + p.band_mm
    assert all(not h.interiors for h in found)


def test_four_way_tile_is_fourfold_symmetric() -> None:
    p = BargelloParams(motif="four_way")
    pattern = generate(p)
    centre = Point(p.width_mm / 2, p.height_mm / 2)
    disk = centre.buffer(pattern.meta["repeat_mm"] / 2 - 1)
    tile = shapely.union_all([h for h in holes(p) if disk.contains(h)])
    turned = shapely.affinity.rotate(tile, 90, origin=centre)
    assert tile.area > 0.2 * disk.area
    assert tile.symmetric_difference(turned).area < 0.02 * tile.area
    assert not tile.contains(centre)  # diagonal seams meet in black at the centre


def test_deterministic_and_seeded() -> None:
    p = BargelloParams(motif="flame", seed=3, **SMALL)
    assert generate(p) == generate(p)
    assert generate(p).holes != generate(BargelloParams(motif="flame", **SMALL)).holes


def test_meta_reports_effective_params() -> None:
    meta = generate(BargelloParams(motif="diamond", **SMALL)).meta
    assert meta["motif"] == "diamond" and meta["step_mm"] == 4.0 and meta["band_mm"] == 2.4 and meta["seed"] == 0


@pytest.mark.parametrize("overrides", [{"band_mm": 1.0}, {"step_mm": 3.0}, {"width_mm": 16.0, "height_mm": 16.0}])
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="use"):
        generate(BargelloParams(**overrides))
