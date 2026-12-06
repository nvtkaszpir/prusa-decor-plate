import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.hatchcubes import HatchcubesParams, face_stripes, generate
from decor_plate.render import rasterize
from decor_plate.rhombille import cube_faces
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
HATCHES = ["spin", "pillars", "planks"]
TOPS = ["hatched", "open", "solid"]


def hole_geoms(params: HatchcubesParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def direction_share(holes: np.ndarray, angle_deg: float) -> float:
    """Share of total outline length whose direction is within 10 degrees of ``angle_deg`` (mod 180)."""
    total = near = 0.0
    for hole in holes:
        pts = np.array(hole.exterior.coords)
        d = np.diff(pts, axis=0)
        lengths = np.hypot(d[:, 0], d[:, 1])
        angles = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
        diff = np.abs((angles - angle_deg + 90) % 180 - 90)
        total += lengths.sum()
        near += lengths[diff <= 10].sum()
    return near / total


def test_face_stripes_tile_the_rhomb() -> None:
    for rhomb in cube_faces(0, 0, 26.0).values():
        for edge in (1, 3):
            parts = face_stripes(rhomb, edge, 4)
            assert len(parts) == 4
            assert sum(part.area for part in parts) == pytest.approx(rhomb.area, rel=1e-9)
            assert shapely.union_all(parts).symmetric_difference(rhomb).area < 1e-6


@pytest.mark.parametrize("hatch", HATCHES)
def test_each_face_of_centre_cube_holds_stripes(hatch: str) -> None:
    holes = hole_geoms(HatchcubesParams(**SMALL, hatch=hatch))
    centroids = [h.centroid for h in holes]
    for face, rhomb in cube_faces(40, 30, 26.0).items():
        assert sum(rhomb.contains(c) for c in centroids) == 4, face


def test_hatch_sets_stripe_directions() -> None:
    spin = hole_geoms(HatchcubesParams(**SMALL, hatch="spin"))
    for angle in (30, 90, 150):
        assert 0.2 < direction_share(spin, angle) < 0.4, angle
    pillars = hole_geoms(HatchcubesParams(**SMALL, hatch="pillars"))
    assert direction_share(pillars, 90) > 0.45
    assert direction_share(pillars, 30) < 0.1
    planks = hole_geoms(HatchcubesParams(**SMALL, hatch="planks"))
    assert direction_share(planks, 150) > 0.45
    assert direction_share(planks, 90) < 0.1


def test_top_modes() -> None:
    top = cube_faces(40, 30, 26.0)["top"]
    opened = [h for h in hole_geoms(HatchcubesParams(**SMALL, top="open")) if top.contains(h.centroid)]
    assert len(opened) == 1
    assert opened[0].area > 0.5 * top.area
    core = top.buffer(-1.5)
    assert not any(h.intersects(core) for h in hole_geoms(HatchcubesParams(**SMALL, top="solid")))


@pytest.mark.parametrize("top", TOPS)
@pytest.mark.parametrize("hatch", HATCHES)
def test_holes_are_separated_by_line_width(hatch: str, top: str) -> None:
    params = HatchcubesParams(**SMALL, hatch=hatch, top=top)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.0}, "line_mm"),
        ({"corner_mm": -0.5}, "corner_mm"),
        ({"stripes": 0}, "stripes"),
        ({"cube_mm": 20.0}, "cube_mm >= 25.2"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(HatchcubesParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(HatchcubesParams(**SMALL, hatch="planks", top="open"))
    assert pattern.name == "hatchcubes"
    assert pattern.meta == {
        "cube_mm": 26.0,
        "stripes": 4,
        "line_mm": 1.5,
        "corner_mm": 0.0,
        "hatch": "planks",
        "top": "open",
        "holes": len(pattern.holes),
    }


def test_default_pattern_passes_validation() -> None:
    p = HatchcubesParams()
    pattern = generate(p)
    report = validate(rasterize(pattern, 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("overrides", [{"hatch": "pillars"}, {"hatch": "planks"}, {"top": "open"}, {"top": "solid"}])
def test_small_variants_pass_validation(overrides: dict[str, str]) -> None:
    report = validate(rasterize(generate(HatchcubesParams(**SMALL, **overrides)), 200), 200, **SMALL)
    assert report.ok, str(report)
