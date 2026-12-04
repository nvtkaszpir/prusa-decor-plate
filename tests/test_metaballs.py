from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.metaballs import MetaballsParams, generate, membrane
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0, "radius_mm": 6.0}
STYLES = ("bubbles", "lava", "cells", "grid_blobs", "drips")

VARIANTS = [
    *(MetaballsParams(**SMALL, style=style) for style in STYLES),
    MetaballsParams(**SMALL, style="lava", threshold=0.6, seed=3),  # melts into a network enclosing black
    MetaballsParams(**SMALL, style="bubbles", threshold=1.8, seed=1),
]


@cache
def generated(params: MetaballsParams) -> Pattern:
    return generate(params)


def hole_geoms(params: MetaballsParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def full_holes(params: MetaballsParams) -> np.ndarray:
    """Holes that do not touch the inner rectangle's edge (not cut by the frame)."""
    holes = hole_geoms(params)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    return holes[shapely.distance(inner.boundary, holes) > TOL]


def aspect(holes: np.ndarray) -> np.ndarray:
    """Bounding-box height over width."""
    bounds = shapely.bounds(holes)
    return (bounds[:, 3] - bounds[:, 1]) / (bounds[:, 2] - bounds[:, 0])


def roundness(holes: np.ndarray) -> np.ndarray:
    """Isoperimetric quotient: 1 for a disk."""
    return 4 * np.pi * shapely.area(holes) / shapely.length(holes) ** 2


def assert_valid(pattern: Pattern) -> None:
    report = validate(rasterize(pattern, 200), 200, width_mm=pattern.width_mm, height_mm=pattern.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simply_connected_and_inside_the_frame(params: MetaballsParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_separated_by_min_feature(params: MetaballsParams) -> None:
    holes = hole_geoms(params)
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_at_least_min_gap_wide(params: MetaballsParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(params):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area


def test_bubbles_are_separate_round_blobs_of_mixed_sizes() -> None:
    bubbles = full_holes(MetaballsParams(**SMALL, style="bubbles"))
    assert bubbles.size >= 10
    assert np.median(roundness(bubbles)) > 0.95
    diameters = np.sqrt(4 * shapely.area(bubbles) / np.pi)
    assert diameters.max() > 1.8 * diameters.min()
    assert diameters.max() < 2.4 * SMALL["radius_mm"]  # neighbours never melt together


def test_lava_blobs_are_tall() -> None:
    lava = full_holes(MetaballsParams(width_mm=SHEET_WIDTH_MM, height_mm=120.0, radius_mm=6.0, style="lava"))
    assert lava.size >= 10
    assert np.median(aspect(lava)) > 1.4


def test_cells_leave_a_membrane_network() -> None:
    params = MetaballsParams(**SMALL, style="cells")
    cells = full_holes(params)
    assert cells.size >= 10
    assert np.median(roundness(cells)) > 0.8
    # Membranes are thin: the black is far less than between separate bubbles of the same size.
    material = generated(params).meta["material"]
    assert isinstance(material, float) and material < 0.45
    assert material < generated(MetaballsParams(**SMALL, style="bubbles")).meta["material"]


def test_membrane_thickens_with_threshold() -> None:
    widths = [membrane(t) for t in (0.5, 1.0, 1.5)]
    assert widths == sorted(widths)
    assert 0.2 < membrane(1.0) < 0.3


def test_grid_blobs_grow_along_the_diagonal() -> None:
    params = MetaballsParams(width_mm=160.0, height_mm=160.0, radius_mm=6.0, style="grid_blobs")
    holes = hole_geoms(params)
    centres = shapely.get_coordinates(shapely.centroid(holes))
    g = centres[:, 0] / params.width_mm + centres[:, 1] / params.height_mm
    small, large = holes[g < 0.5], holes[g > 1.5]
    assert small.size >= 10
    assert roundness(small).min() > 0.95  # separate dots at the top left
    assert shapely.area(large).mean() > 4 * shapely.area(small).mean()  # beads melted into chains at the bottom right
    assert aspect(large).min() < 0.5


def test_drips_run_out_of_the_top_frame() -> None:
    params = MetaballsParams(**SMALL, style="drips")
    holes = hole_geoms(params)
    bounds = shapely.bounds(holes)
    at_top = holes[bounds[:, 1] < params.frame_mm + TOL]
    assert at_top.size >= 4
    assert (aspect(at_top) > 2).all()
    droplets = holes[bounds[:, 1] > params.frame_mm + 1]
    assert droplets.size >= 4


def test_styles_differ() -> None:
    variants = [MetaballsParams(**SMALL, style=style) for style in STYLES]
    assert len({generated(params).holes for params in variants}) == len(STYLES)


def test_threshold_controls_the_white() -> None:
    low, high = (generate(MetaballsParams(**SMALL, style="bubbles", threshold=t)) for t in (0.8, 1.4))
    assert low.meta["material"] < high.meta["material"]


def test_meta_reports_effective_parameters() -> None:
    params = VARIANTS[0]
    pattern = generated(params)
    meta = pattern.meta
    assert pattern.name == "metaballs"
    assert meta["holes"] == len(pattern.holes)
    assert {k: meta[k] for k in ("style", "radius_mm", "threshold", "seed")} == {
        "style": "bubbles",
        "radius_mm": 6.0,
        "threshold": 1.0,
        "seed": 0,
    }
    assert isinstance(meta["primitives"], int) and meta["primitives"] >= meta["holes"]


def test_same_seed_is_deterministic_and_seed_changes_layout() -> None:
    a = generate(MetaballsParams(**SMALL, style="lava", seed=5))
    assert a.holes == generate(MetaballsParams(**SMALL, style="lava", seed=5)).holes
    assert a.holes != generate(MetaballsParams(**SMALL, style="lava", seed=6)).holes


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seed_sweep_is_valid_or_rejected(style: str, seed: int) -> None:
    try:
        pattern = generate(MetaballsParams(**SMALL, style=style, seed=seed))
    except ValueError:
        return
    assert_valid(pattern)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"threshold": 0.3}, "threshold"),
        ({"threshold": 2.5}, "threshold"),
        ({"style": "drips", "radius_mm": 5.0}, "radius_mm >= 5.4"),
        ({"style": "cells", "threshold": 0.5}, "radius_mm >= 12"),
        ({"radius_mm": 9.0}, "radius_mm <= 8.3"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(MetaballsParams(**{**SMALL, **override}))


@pytest.mark.parametrize("style", STYLES)
def test_small_sheet_style_passes_validation(style: str) -> None:
    assert_valid(generated(MetaballsParams(**SMALL, style=style)))


def test_low_threshold_network_passes_validation() -> None:
    assert_valid(generated(VARIANTS[5]))


def test_default_sheet_passes_validation() -> None:
    pattern = generate(MetaballsParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    assert_valid(pattern)
