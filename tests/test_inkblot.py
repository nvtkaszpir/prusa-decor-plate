from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.inkblot import InkblotParams, Symmetry, generate
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SQUARE = {"width_mm": 120.0, "height_mm": 120.0}
SYMMETRIES: tuple[Symmetry, ...] = get_args(Symmetry)
SYMMETRIC: tuple[Symmetry, ...] = tuple(s for s in SYMMETRIES if s != "tile_mirror")
SYMMETRY_ERROR = 0.02
"""Largest symmetric difference (relative to the area) of a hole and its image under a symmetry."""
ASYMMETRY_ERROR = 0.1
"""Smallest symmetric difference of a hole and its image under a transformation that is not a symmetry."""


@cache
def cached(params: InkblotParams) -> Pattern:
    return generate(params)


def holes(params: InkblotParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in cached(params).holes]


def main_blots(params: InkblotParams) -> list[ShapelyPolygon]:
    """Large holes away from the frame, i.e. the unclipped blots without their droplets."""
    edge = inner_box(params.width_mm, params.height_mm, params.frame_mm).exterior
    largest = max(h.area for h in holes(params))
    return [h for h in holes(params) if h.area >= 0.4 * largest and h.distance(edge) > 1.0]


def error(hole: ShapelyPolygon, image: ShapelyPolygon) -> float:
    return hole.symmetric_difference(image).area / hole.area


def mirrored(hole: ShapelyPolygon, *, x: bool) -> ShapelyPolygon:
    c = hole.centroid
    return affinity.scale(hole, -1 if x else 1, 1 if x else -1, origin=c)


def turned(hole: ShapelyPolygon, degrees: float) -> ShapelyPolygon:
    return affinity.rotate(hole, degrees, origin=hole.centroid)


@pytest.mark.parametrize("symmetry", SYMMETRIES)
def test_pattern_validates(symmetry: Symmetry) -> None:
    pattern = cached(InkblotParams(symmetry=symmetry, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    pattern = cached(InkblotParams())
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


def test_default_blots_have_no_white_neck_below_min_gap() -> None:
    params = InkblotParams()
    eroded = shapely.buffer(np.array(holes(params)), -(params.min_gap_mm / 2 - TOL), quad_segs=16)
    assert (shapely.get_num_geometries(eroded) == 1).all()


@pytest.mark.parametrize("symmetry", SYMMETRIES)
def test_blots_are_simple_separated_and_inside(symmetry: Symmetry) -> None:
    params = InkblotParams(symmetry=symmetry, **SMALL)
    geoms = np.array(holes(params))
    assert geoms.size >= 2
    assert shapely.is_valid(geoms).all()
    assert all(len(h.interiors) == 0 for h in geoms)
    assert shapely.covers(inner_box(params.width_mm, params.height_mm, params.frame_mm), geoms).all()
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("symmetry", SYMMETRIC)
def test_blots_have_their_symmetry(symmetry: Symmetry) -> None:
    blots = main_blots(InkblotParams(symmetry=symmetry, **SQUARE))
    assert len(blots) >= 3
    for blot in blots:
        assert error(blot, mirrored(blot, x=True)) < SYMMETRY_ERROR
        match symmetry:
            case "quad":
                assert error(blot, mirrored(blot, x=False)) < SYMMETRY_ERROR
            case "radial6":
                assert error(blot, turned(blot, 60)) < SYMMETRY_ERROR
            case "kaleido8":
                assert error(blot, turned(blot, 45)) < SYMMETRY_ERROR


@pytest.mark.parametrize(
    ("symmetry", "broken"),
    [
        ("mirror", lambda h: mirrored(h, x=False)),
        ("quad", lambda h: turned(h, 90)),
        ("radial6", lambda h: turned(h, 30)),
        ("kaleido8", lambda h: turned(h, 22.5)),
    ],
)
def test_blots_have_no_higher_symmetry(symmetry: Symmetry, broken) -> None:
    blots = main_blots(InkblotParams(symmetry=symmetry, **SQUARE))
    assert max(error(blot, broken(blot)) for blot in blots) > ASYMMETRY_ERROR


def test_tile_mirror_reflects_one_asymmetric_blot_across_every_cell_edge() -> None:
    params = InkblotParams(symmetry="tile_mirror", **SQUARE)
    pattern = cached(params)
    x0, y0 = params.frame_mm, params.frame_mm
    cw, ch = pattern.meta["cell_w_mm"], pattern.meta["cell_h_mm"]
    geoms = holes(params)

    def cell(i: int, j: int) -> shapely.Geometry:
        inside = [h for h in geoms if 0 <= (h.centroid.x - x0) / cw - i < 1 and 0 <= (h.centroid.y - y0) / ch - j < 1]
        return shapely.union_all(inside)

    base = cell(0, 0)
    assert base.area > 0
    across_x = affinity.scale(base, -1, 1, origin=(x0 + cw, 0))
    across_y = affinity.scale(base, 1, -1, origin=(0, y0 + ch))
    assert error(cell(1, 0), across_x) < SYMMETRY_ERROR
    assert error(cell(0, 1), across_y) < SYMMETRY_ERROR
    assert error(cell(2, 2), affinity.translate(base, 2 * cw, 2 * ch)) < SYMMETRY_ERROR
    assert error(cell(1, 0), affinity.translate(base, cw, 0)) > ASYMMETRY_ERROR


def test_mirror_blots_are_wider_than_tall() -> None:
    params = InkblotParams(symmetry="mirror", **SQUARE)
    pattern = cached(params)
    assert pattern.meta["cell_w_mm"] > pattern.meta["cell_h_mm"]


def test_kaleido8_fills_the_diamonds_with_smaller_four_fold_blots() -> None:
    params = InkblotParams(symmetry="kaleido8", **SQUARE)
    edge = inner_box(params.width_mm, params.height_mm, params.frame_mm).exterior
    small = [h for h in holes(params) if h.distance(edge) > 1.0 and h.area < 0.25 * max(g.area for g in holes(params))]
    four_fold = [h for h in small if error(h, turned(h, 90)) < SYMMETRY_ERROR]
    assert four_fold


@pytest.mark.parametrize("symmetry", SYMMETRIES)
def test_seed_is_deterministic_and_changes_the_blots(symmetry: Symmetry) -> None:
    params = InkblotParams(symmetry=symmetry, seed=5, **SMALL)
    assert generate(params).holes == generate(params).holes
    assert generate(params).holes != generate(InkblotParams(symmetry=symmetry, seed=6, **SMALL)).holes


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("symmetry", SYMMETRIES)
def test_seed_sweep_stays_valid(symmetry: Symmetry, seed: int) -> None:
    params = InkblotParams(symmetry=symmetry, seed=seed, **SMALL)
    try:
        pattern = generate(params)
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("symmetry", "seed"),
    [
        ("mirror", 1),
        ("mirror", 2),
        ("quad", 1),
        ("quad", 5),
        ("radial6", 2),
        ("radial6", 3),
        ("kaleido8", 2),
        ("kaleido8", 3),
    ],
)
def test_full_sheet_has_no_material_peninsula(symmetry: Symmetry, seed: int) -> None:
    """Lobes wrapping a material knob used to pinch its neck below the minimum feature."""
    report = validate_vector(cached(InkblotParams(symmetry=symmetry, seed=seed)))
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"blob_mm": 10.0}, "blob_mm >= 15"),
        ({"blob_mm": 55.0}, "blob_mm <= 50"),
        ({"symmetry": "spiral"}, "unknown symmetry"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float | str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(InkblotParams(**{**SMALL, **override}))  # type: ignore[arg-type]


def test_meta_reports_effective_params() -> None:
    pattern = cached(InkblotParams(symmetry="quad", **SMALL))
    assert pattern.name == "inkblot"
    assert pattern.meta == {
        "symmetry": "quad",
        "blob_mm": 36.0,
        "seed": 0,
        "cell_w_mm": 35.0,
        "cell_h_mm": 50.0,
        "blots": len(pattern.holes),
    }
