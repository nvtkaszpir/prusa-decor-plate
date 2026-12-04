from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.camo import LOZENGE_CELLS, CamoParams, Scheme, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SCHEMES: tuple[str, ...] = get_args(Scheme)

VARIANTS = [
    *(CamoParams(scheme=scheme, **SMALL) for scheme in SCHEMES),
    CamoParams(scheme="lozenge", scale_mm=15.0, line_mm=1.5, seed=3, **SMALL),
    CamoParams(scheme="dazzle", scale_mm=20.0, line_mm=3.0, seed=1, **SMALL),
    CamoParams(scheme="splinter", scale_mm=20.0, seed=2, **SMALL),
    CamoParams(scheme="woodland", scale_mm=15.0, line_mm=1.5, seed=4, **SMALL),
    CamoParams(scheme="digital", scale_mm=18.0, line_mm=2.5, seed=5, **SMALL),
    CamoParams(scheme="tiger", scale_mm=20.0, line_mm=1.5, seed=6, **SMALL),
    CamoParams(scheme="urban", scale_mm=20.0, line_mm=1.5, seed=7, **SMALL),
    CamoParams(scheme="desert", scale_mm=25.0, line_mm=2.5, seed=8, **SMALL),
    CamoParams(scheme="boxes", scale_mm=20.0, line_mm=1.5, seed=9, **SMALL),
    CamoParams(scheme="fleck", scale_mm=20.0, line_mm=1.5, seed=10, **SMALL),
    CamoParams(scheme="brushstroke", scale_mm=20.0, line_mm=2.5, seed=11, **SMALL),
]


@cache
def generated(params: CamoParams) -> Pattern:
    return generate(params)


def hole_geoms(params: CamoParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def interior_holes(params: CamoParams) -> np.ndarray:
    """Holes that do not touch the inner rectangle's edge (not cut by the frame)."""
    holes = hole_geoms(params)
    f = params.frame_mm
    inner = shapely.box(f, f, params.width_mm - f, params.height_mm - f)
    return holes[shapely.distance(inner.boundary, holes) > TOL]


def bbox_sizes(holes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bounds = shapely.bounds(holes)
    return bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_scheme_passes_contest_validation(scheme: str) -> None:
    pattern = generated(CamoParams(scheme=scheme, **SMALL))
    assert pattern.meta["scheme"] == scheme
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_passes_contest_validation() -> None:
    pattern = generated(CamoParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "camo")
    assert pattern.meta == {
        "scheme": "lozenge",
        "scale_mm": 30.0,
        "line_mm": 2.0,
        "seed": 0,
        "holes": len(pattern.holes),
        "material": pattern.meta["material"],
    }
    report = validate(rasterize(pattern, 150), 150)
    assert report.ok, str(report)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simple_inside_the_frame_and_separated_by_line_width(params: CamoParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_at_least_min_gap_wide_and_black_has_no_thin_notches(params: CamoParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    r = params.min_feature_mm / 2
    for hole in hole_geoms(params):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area
        # A closing fills black notches thinner than min_feature; at rounded corners it only adds
        # slivers thinner than the validator's corner-wedge tolerance (0.3 r).
        added = hole.buffer(r, quad_segs=16).buffer(-r, quad_segs=16).difference(hole)
        assert added.buffer(-0.3 * r).is_empty


@pytest.mark.parametrize("params", VARIANTS)
def test_material_share_matches_the_holes(params: CamoParams) -> None:
    pattern = generated(params)
    f = params.frame_mm
    inner_area = (params.width_mm - 2 * f) * (params.height_mm - 2 * f)
    assert pattern.meta["material"] == pytest.approx(1 - shapely.area(hole_geoms(params)).sum() / inner_area, abs=1e-4)
    assert 0.25 < pattern.meta["material"] < 0.75


def test_lozenge_repeats_one_tile_with_solid_cells() -> None:
    params = CamoParams(scheme="lozenge")
    holes = hole_geoms(params)
    f = params.frame_mm
    inner = shapely.box(f, f, params.width_mm - f, params.height_mm - f)
    whole = holes[shapely.distance(inner.boundary, holes) > params.line_mm / 2 + TOL]  # not clipped by the frame
    # The tile repeats, so whole cells come in a few congruent shapes: at most one area per tile cell.
    areas = np.sort(shapely.area(whole))
    shapes = (np.diff(areas) > 0.05).sum() + 1
    assert shapes <= LOZENGE_CELLS**2
    assert len(whole) > 2 * shapes
    # Solid cells: the black is far more than the seams alone.
    assert generated(params).meta["material"] > 0.3


def test_dazzle_bands_are_straight_and_run_in_several_directions() -> None:
    params = CamoParams(scheme="dazzle")
    holes = hole_geoms(params)
    solidity = shapely.area(holes) / shapely.area(shapely.convex_hull(holes))
    assert (solidity > 0.97).all()
    rects = shapely.oriented_envelope(holes)
    angles = []
    for rect in rects:
        (x0, y0), (x1, y1), (x2, y2) = rect.exterior.coords[:3]
        long_side = (x1 - x0, y1 - y0) if np.hypot(x1 - x0, y1 - y0) >= np.hypot(x2 - x1, y2 - y1) else (x2 - x1, y2 - y1)
        angles.append(np.degrees(np.arctan2(long_side[1], long_side[0])) % 180)
    assert len(np.unique(np.round(np.array(angles) / 10))) >= 4


def test_splinter_has_angular_shards_and_vertical_rain() -> None:
    params = CamoParams(scheme="splinter")
    holes = hole_geoms(params)
    widths, heights = bbox_sizes(holes)
    rain = (widths < 3.0) & (heights > 2 * widths)
    assert rain.sum() > 100
    shards = holes[~rain]
    assert shapely.area(shards).sum() > 0.3 * (SHEET_WIDTH_MM - 10) * (SHEET_HEIGHT_MM - 10)
    # Touching shards merge into jagged, non-convex shapes.
    assert (shapely.area(shards) / shapely.area(shapely.convex_hull(shards)) < 0.9).any()


def test_woodland_blobs_are_organic_and_stretched_horizontally() -> None:
    params = CamoParams(scheme="woodland")
    holes = hole_geoms(params)
    # Horizontally stretched blobs: their outlines run more across than up and down.
    steps = np.concatenate([np.abs(np.diff(np.asarray(h.exterior.coords), axis=0)) for h in holes])
    across, along = steps.sum(axis=0)
    assert across > 1.2 * along
    big = holes[shapely.area(holes) > 100]
    assert np.median(shapely.area(big) / shapely.area(shapely.convex_hull(big))) < 0.85


def test_digital_holes_follow_the_pixel_grid() -> None:
    params = CamoParams(scheme="digital")
    straight = total = 0.0
    for hole in hole_geoms(params):
        ring = np.asarray(hole.exterior.coords)
        d = np.diff(ring, axis=0)
        length = np.hypot(d[:, 0], d[:, 1])
        total += length.sum()
        straight += length[(np.abs(d[:, 0]) < TOL) | (np.abs(d[:, 1]) < TOL)].sum()
    assert straight > 0.8 * total


def test_tiger_strokes_are_long_and_horizontal() -> None:
    params = CamoParams(scheme="tiger")
    holes = interior_holes(params)
    widths, heights = bbox_sizes(holes)
    assert np.median(widths / heights) > 2.5


def edge_lengths(holes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lengths and directions (degrees mod 180) of every hole outline segment."""
    d = np.concatenate([np.diff(np.asarray(h.exterior.coords), axis=0) for h in holes])
    return np.hypot(d[:, 0], d[:, 1]), np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180


def test_urban_block_edges_run_at_0_45_and_90_degrees() -> None:
    length, angle = edge_lengths(hole_geoms(CamoParams(scheme="urban")))
    off = np.abs(angle - 45 * np.round(angle / 45))
    assert length[off < 1.0].sum() > 0.7 * length.sum()
    diagonal = np.abs(angle - 45 * np.round(angle / 45)) < 1.0
    assert length[diagonal & (np.round(angle / 45) % 2 == 1)].sum() > 0.05 * length.sum()


def test_desert_is_mostly_material_with_big_blobs_and_small_chips() -> None:
    params = CamoParams(scheme="desert")
    assert generated(params).meta["material"] > 0.65
    areas = shapely.area(hole_geoms(params))
    assert (areas > 400).sum() >= 3
    assert (areas < 0.04 * params.scale_mm**2 * np.pi).sum() > 50


def test_boxes_are_axis_aligned_rectangles_of_several_sizes() -> None:
    params = CamoParams(scheme="boxes")
    holes = interior_holes(params)
    assert (shapely.area(holes) / shapely.area(shapely.envelope(holes)) > 0.97).all()
    widths, heights = bbox_sizes(holes)
    cell = params.scale_mm / 4
    assert len(np.unique(np.round((widths + params.line_mm) / cell))) >= 3
    assert len(np.unique(np.round((heights + params.line_mm) / cell))) >= 3


def test_fleck_spots_are_small_rounded_and_clustered() -> None:
    params = CamoParams(scheme="fleck")
    holes = interior_holes(params)
    assert len(holes) > 100
    assert np.median(shapely.area(holes)) < (0.4 * params.scale_mm) ** 2
    length, angle = edge_lengths(holes)
    off = np.abs(angle - 45 * np.round(angle / 45))
    assert length[off > 5].sum() > 0.5 * length.sum()  # organic outlines, not blocks
    assert (shapely.area(holes) / shapely.area(shapely.convex_hull(holes)) < 0.85).any()  # merged spot clusters


def test_brushstrokes_are_broad_and_long() -> None:
    params = CamoParams(scheme="brushstroke")
    holes = hole_geoms(params)
    assert shapely.area(holes).sum() > 0.25 * (SHEET_WIDTH_MM - 10) * (SHEET_HEIGHT_MM - 10)
    rects = shapely.oriented_envelope(holes[shapely.area(holes) > params.scale_mm**2])
    sides = np.array([sorted(np.hypot(*np.diff(np.asarray(r.exterior.coords)[:3], axis=0).T)) for r in rects])
    assert (sides[:, 1] > params.scale_mm).all()


@pytest.mark.parametrize("scheme", SCHEMES)
def test_generation_is_deterministic_and_seeded(scheme: str) -> None:
    params = CamoParams(scheme=scheme, **SMALL)
    assert generate(params).holes == generated(params).holes
    assert generate(CamoParams(scheme=scheme, seed=1, **SMALL)).holes != generated(params).holes


@pytest.mark.parametrize("scheme", SCHEMES)
def test_seed_sweep_is_valid_or_refused(scheme: str) -> None:
    for seed in range(1, 5):
        params = CamoParams(scheme=scheme, seed=seed, scale_mm=20.0, **SMALL)
        try:
            pattern = generate(params)
        except ValueError:
            continue
        report = validate(rasterize(pattern, 200), 200, **SMALL)
        assert report.ok, f"seed {seed}\n{report}"


@pytest.mark.parametrize(("scheme", "seed"), [("splinter", 1), ("splinter", 2), ("splinter", 4), ("splinter", 5), ("fleck", 4), ("fleck", 5)])
def test_full_sheet_seeds_pass_vector_validation(scheme: str, seed: int) -> None:
    # splinter: rain dashes used to land on black islands inside shards, which the shard holes fill as cut;
    # fleck: polygonal re-dilation used to leave a crumb of hole core behind a 1.48 mm white neck.
    report = validate_vector(generated(CamoParams(scheme=scheme, seed=seed)))
    assert report.ok, f"{scheme} seed {seed}\n{report}"


@pytest.mark.parametrize("scheme", SCHEMES)
def test_too_small_scale_is_refused_with_a_working_suggestion(scheme: str) -> None:
    with pytest.raises(ValueError, match="scale_mm >=") as error:
        generate(CamoParams(scheme=scheme, scale_mm=5.0, **SMALL))
    suggested = float(str(error.value).rsplit(">= ", 1)[1])
    pattern = generate(CamoParams(scheme=scheme, scale_mm=suggested, **SMALL))
    assert pattern.holes


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"line_mm": 1.0}, "line_mm"),
        ({"scale_mm": 0.0}, "scale_mm"),
        ({"frame_mm": 40.0}, "frame"),
    ],
)
def test_invalid_params_raise(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(CamoParams(**{**SMALL, **kwargs}))
