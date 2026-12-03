import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.spiral import SpiralParams, generate
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


@pytest.mark.parametrize("style", ["round", "square"])
def test_spiral_material_is_one_region_with_the_frame(style: str) -> None:
    params = SpiralParams(style=style, **SMALL)
    pattern = generate(params)
    material = shapely.box(0, 0, params.width_mm, params.height_mm).difference(shapely.union_all(hole_geoms(pattern)))
    assert pattern.holes
    assert material.geom_type == "Polygon"


@pytest.mark.parametrize("style", ["rings", "squares"])
def test_ring_holes_are_simply_connected_and_separated(style: str) -> None:
    params = SpiralParams(style=style, **SMALL)
    holes = hole_geoms(generate(params))
    f = params.frame_mm
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, params.width_mm - f, params.height_mm - f).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


def test_full_rings_are_cut_into_one_arc_per_bridge() -> None:
    params = SpiralParams(style="rings", bridges=5, width_mm=80.0, height_mm=80.0)
    holes = hole_geoms(generate(params))
    cx = cy = params.width_mm / 2
    half_band = (params.pitch_mm - params.line_mm) / 2
    radii = [math.hypot(p.x - cx, p.y - cy) for p in (h.representative_point() for h in holes)]
    inner_half = params.width_mm / 2 - params.frame_mm
    full = [k for k in range(2, 20) if k * params.pitch_mm + half_band < inner_half]
    assert full
    for k in full:
        arcs = sum(1 for r in radii if abs(r - k * params.pitch_mm) <= half_band)
        assert arcs == params.bridges, f"ring {k}"
    # the centre disk is one uncut hole
    assert sum(1 for r in radii if r < half_band) == 1


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(SpiralParams(style="squares", **SMALL))
    assert pattern.name == "spiral"
    assert pattern.meta == {"style": "squares", "pitch_mm": 4.0, "line_mm": 2.0, "bridges": 4}


def test_defaults_validate() -> None:
    report = validate(rasterize(generate(SpiralParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", ["square", "rings", "squares"])
def test_styles_validate(style: str) -> None:
    report = validate(rasterize(generate(SpiralParams(style=style, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (SpiralParams(pitch_mm=3.0), "pitch_mm"),
        (SpiralParams(line_mm=1.0), "min feature"),
        (SpiralParams(style="rings", bridges=0), "bridges"),
    ],
)
def test_invalid_params_raise(params: SpiralParams, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(params)
