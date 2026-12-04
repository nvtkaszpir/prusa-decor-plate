import math

import numpy as np
import pytest
import shapely
from shapely import LineString

from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.substrate import (
    CRACK_JITTER_DEG,
    CURVED_RADIUS_SPACINGS,
    STEP_SPACINGS,
    SubstrateParams,
    generate,
    lines,
)
from decor_plate.validate import validate

STYLES = ["cracks", "city", "curved", "crystal"]
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def _headings(path: list[tuple[float, float]]) -> np.ndarray:
    d = np.diff(np.asarray(path), axis=0)
    return np.arctan2(d[:, 1], d[:, 0])


def _off_lattice(headings: np.ndarray, step: float) -> np.ndarray:
    """Distance of each heading from the nearest multiple of ``step`` (radians)."""
    r = np.mod(headings, step)
    return np.minimum(r, step - r)


@pytest.mark.parametrize("style", STYLES)
def test_style_validates(style: str) -> None:
    pattern = generate(SubstrateParams(style=style, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert pattern.meta["style"] == style
    assert report.ok, str(report)


def test_default_validates_on_the_full_sheet() -> None:
    pattern = generate(SubstrateParams())
    report = validate(rasterize(pattern, 200), 200)
    assert pattern.name == "substrate"
    assert pattern.meta["style"] == "cracks" and pattern.meta["cracks"] > 0
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_every_line_branches_from_the_frame_or_an_earlier_line(style: str) -> None:
    p = SubstrateParams(style=style, seed=3, **SMALL)
    paths = lines(p)
    network = inner_box(p.width_mm, p.height_mm, p.frame_mm).exterior
    assert len(paths) >= 5
    for path in paths:
        assert network.distance(shapely.Point(path[0])) < 1e-6
        network = network.union(LineString(path))


@pytest.mark.parametrize("style", ["city", "crystal"])
def test_lattice_styles_end_every_line_on_another_line(style: str) -> None:
    p = SubstrateParams(style=style, seed=1, **SMALL)
    paths = lines(p)
    frame = inner_box(p.width_mm, p.height_mm, p.frame_mm).exterior
    for i, path in enumerate(paths):
        others = shapely.union_all([frame, *(LineString(q) for j, q in enumerate(paths) if j != i)])
        assert others.distance(shapely.Point(path[-1])) < 1e-6


@pytest.mark.parametrize(("style", "step_deg"), [("city", 90.0), ("crystal", 60.0)])
def test_lattice_styles_keep_their_angles(style: str, step_deg: float) -> None:
    headings = np.concatenate([_headings(path) for path in lines(SubstrateParams(style=style, seed=2, **SMALL))])
    assert np.all(_off_lattice(headings, math.radians(step_deg)) < 1e-6)


@pytest.mark.parametrize("style", ["city", "crystal"])
def test_parallel_neighbours_keep_the_spacing(style: str) -> None:
    p = SubstrateParams(style=style, seed=4)
    paths = lines(p)
    segs = [LineString([path[0], path[-1]]) for path in paths]  # lattice lines are straight
    geoms = np.array(segs, dtype=object)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=p.spacing_mm - 1e-6)
    for a, b in zip(left.tolist(), right.tolist(), strict=True):
        if a >= b:
            continue
        (ax0, ay0), (ax1, ay1) = segs[a].coords
        (bx0, by0), (bx1, by1) = segs[b].coords
        ua = np.array([ax1 - ax0, ay1 - ay0]) / segs[a].length
        ub = np.array([bx1 - bx0, by1 - by0]) / segs[b].length
        if abs(ua[0] * ub[1] - ua[1] * ub[0]) > 1e-6 or segs[a].intersects(segs[b]):
            continue
        # parallel, not touching: their extents along the common direction overlap at most inside the
        # junction zones (one spacing around each end) that the spacing rule exempts
        pa = sorted([ua @ (ax0, ay0), ua @ (ax1, ay1)])
        pb = sorted([ua @ (bx0, by0), ua @ (bx1, by1)])
        assert min(pa[1], pb[1]) - max(pa[0], pb[0]) <= 2 * p.spacing_mm, (segs[a], segs[b])


def test_curved_lines_are_arcs_of_constant_curvature() -> None:
    p = SubstrateParams(style="curved", seed=5, **SMALL)
    ds = STEP_SPACINGS * p.spacing_mm
    lo, hi = CURVED_RADIUS_SPACINGS
    paths = [path for path in lines(p) if len(path) >= 4]
    assert paths
    for path in paths:
        turns = np.diff(np.unwrap(_headings(path)))
        assert np.ptp(turns) < 1e-6
        curvature = abs(turns[0]) / ds
        assert 1 / (hi * p.spacing_mm) - 1e-9 <= curvature <= 1 / (lo * p.spacing_mm) + 1e-9


def test_cracks_start_near_perpendicular_to_the_frame_then_wander() -> None:
    p = SubstrateParams(style="cracks", seed=6)
    paths = lines(p)
    x0, y0 = p.frame_mm, p.frame_mm
    x1, y1 = p.width_mm - p.frame_mm, p.height_mm - p.frame_mm
    started = 0
    for path in paths:
        (sx, sy), (nx, ny) = path[0], path[1]
        normals = [(abs(sx - x0), 0.0), (abs(sx - x1), math.pi), (abs(sy - y0), math.pi / 2), (abs(sy - y1), -math.pi / 2)]
        gap, normal = min(normals)
        if gap > 1e-6:
            continue
        started += 1
        deviation = abs(math.remainder(math.atan2(ny - sy, nx - sx) - normal, 2 * math.pi))
        assert deviation <= math.radians(CRACK_JITTER_DEG) + 1e-9
    assert started >= 1
    turns = [np.ptp(np.unwrap(_headings(path))) for path in paths if len(path) > 3]
    assert max(turns) > math.radians(5)


@pytest.mark.parametrize("style", STYLES)
def test_seed_is_deterministic(style: str) -> None:
    p = SubstrateParams(style=style, seed=11, **SMALL)
    assert generate(p).holes == generate(p).holes
    assert generate(p).holes != generate(SubstrateParams(style=style, seed=12, **SMALL)).holes


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", [1, 7, 42])
def test_seed_sweep_is_valid_or_raises(style: str, seed: int) -> None:
    p = SubstrateParams(style=style, seed=seed, **SMALL)
    try:
        pattern = generate(p)
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_explicit_line_count_is_grown_and_voids_are_filled() -> None:
    few = generate(SubstrateParams(style="city", cracks=1, **SMALL))
    many = generate(SubstrateParams(style="city", cracks=60, **SMALL))
    assert few.meta["cracks"] == 1 and few.meta["lines"] > 1
    assert many.meta["lines"] > few.meta["lines"]
    assert validate(rasterize(few, 200), 200, **SMALL).ok


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (SubstrateParams(line_mm=1.0), "min feature"),
        (SubstrateParams(spacing_mm=2.5), "spacing_mm >= 3.1"),
        (SubstrateParams(cracks=-1), "cracks"),
        (SubstrateParams(spacing_mm=20.0, width_mm=60.0, height_mm=60.0), "spacing_mm <="),
        (SubstrateParams(spacing_mm=20.0, line_mm=1.5), "material fraction"),
    ],
)
def test_infeasible_params_raise(params: SubstrateParams, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(params)
