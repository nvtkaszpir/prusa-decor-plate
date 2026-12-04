import math

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.textile import ARGYLE_HEIGHT, ARGYLE_WIDTH, TextileParams, generate
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
CENTRE = (40.0, 30.0)
PATTERNS = ["houndstooth", "argyle", "chevron", "gingham", "tartan", "pinstripe"]


def hole_geoms(params: TextileParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def hole_at(holes: np.ndarray, x: float, y: float) -> ShapelyPolygon:
    hits = [h for h in holes if h.contains(Point(x, y))]
    assert len(hits) == 1
    return hits[0]


def swapped(geom: shapely.Geometry, centre: tuple[float, float]) -> shapely.Geometry:
    """Mirror image across the 45-degree line ``y - cy = x - cx`` (x <-> y)."""
    cx, cy = centre
    return shapely.affinity.affine_transform(geom, [0, 1, 1, 0, cx - cy, cy - cx])


@pytest.mark.parametrize("pattern", PATTERNS)
def test_pattern_passes_validation(pattern: str) -> None:
    result = generate(TextileParams(pattern=pattern, **SMALL))
    assert result.meta["pattern"] == pattern
    report = validate(rasterize(result, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(TextileParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_holes_are_simple_inside_the_frame_and_separated(pattern: str) -> None:
    params = TextileParams(pattern=pattern, **SMALL)
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(5.0, 5.0, 75.0, 55.0).buffer(TOL), holes).all()
    # cells stay line_mm apart; pieces of one cell split at the frame are trimmed to min_feature_mm apart
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


def test_houndstooth_pieds_repeat_on_the_check_lattice_and_mirror_on_their_diagonal() -> None:
    params = TextileParams(width_mm=140.0, height_mm=140.0)
    holes = hole_geoms(params)
    pied = hole_at(holes, 71.0, 71.0)  # its square body is centred on the sheet centre
    # four-pointed, far from convex
    assert pied.area < 0.7 * pied.convex_hull.area
    # one white pied per 2 x 2 checks: the inset pied keeps most of its 2 * unit^2
    assert 0.6 * 2 * params.unit_mm**2 < pied.area < 2 * params.unit_mm**2
    # the straight-lined pied is symmetric about its body's main diagonal (x <-> y)
    assert pied.symmetric_difference(swapped(pied, (70.0, 70.0))).area < 0.01 * pied.area
    # neighbours are the same shape shifted by one repeat of two checks
    pitch = 2 * params.unit_mm
    for dx, dy in ((pitch, 0.0), (0.0, -pitch)):
        neighbour = hole_at(holes, 71.0 + dx, 71.0 + dy)
        assert neighbour.symmetric_difference(shapely.affinity.translate(pied, dx, dy)).area < 0.01 * pied.area


def test_argyle_white_diamonds_are_quartered_by_the_overcheck_and_black_ones_carry_a_white_cross() -> None:
    params = TextileParams(pattern="argyle", width_mm=140.0, height_mm=140.0)
    holes = hole_geoms(params)
    cx = cy = 70.0
    w, h = ARGYLE_WIDTH * params.unit_mm, ARGYLE_HEIGHT * params.unit_mm
    # the overcheck crosses at the centre of the central (white) diamond
    assert not any(hole.contains(Point(cx, cy)) for hole in holes)
    quarter = ShapelyPolygon([(0, -h / 4), (w / 4, 0), (0, h / 4), (-w / 4, 0)]).buffer(
        -params.line_mm / 2, join_style="mitre"
    )
    for dx, dy in ((0, -h / 4), (w / 4, 0), (0, h / 4), (-w / 4, 0)):
        piece = hole_at(holes, cx + dx, cy + dy)
        assert piece.area == pytest.approx(quarter.area, rel=0.05)
        assert piece.centroid.distance(Point(cx + dx, cy + dy)) < 0.1
    # the neighbouring black diamonds carry a white X centred on them, as wide as the overcheck line
    cross = hole_at(holes, cx + w / 2, cy + h / 2)
    assert cross.centroid.distance(Point(cx + w / 2, cy + h / 2)) < 0.1
    assert cross.area < 0.3 * cross.convex_hull.area
    assert cross.area == pytest.approx(2 * params.line_mm * math.hypot(w, h) / 2, rel=0.25)


def test_chevron_bands_zigzag_from_frame_to_frame_with_equal_stripes() -> None:
    params = TextileParams(pattern="chevron", **SMALL)
    holes = hole_geoms(params)
    bounds = shapely.bounds(holes)
    # holes keep half a line off the frame, like off any neighbouring cell
    edge = params.line_mm / 2 + TOL
    bands = holes[(bounds[:, 0] < 5.0 + edge) & (bounds[:, 2] > 75.0 - edge)]
    assert len(bands) >= 2
    for band in bands[(shapely.bounds(bands)[:, 1] > 5.0 + edge) & (shapely.bounds(bands)[:, 3] < 55.0 - edge)]:
        # the white band rises and falls by the amplitude across the sheet
        assert band.bounds[3] - band.bounds[1] > params.unit_mm
    middle = hole_at(holes, 40.0, 30.0 - params.unit_mm / 4)
    # white and black stripes share the repeat equally: the band is half a repeat thick vertically
    assert middle.area == pytest.approx(70.0 * params.unit_mm / 2, rel=0.03)


def test_gingham_has_white_crossings_dotted_single_stripes_and_black_ground() -> None:
    params = TextileParams(pattern="gingham", **SMALL)
    holes = hole_geoms(params)
    s, line = params.unit_mm, params.line_mm
    square = hole_at(holes, *CENTRE)
    assert square.area == pytest.approx((s - line) ** 2, rel=0.02)
    centroids = shapely.centroid(holes)

    def holes_in(x0: float, y0: float) -> np.ndarray:
        return holes[shapely.contains(shapely.box(x0, y0, x0 + s, y0 + s), centroids)]

    dots = holes_in(CENTRE[0] + s / 2, CENTRE[1] - s / 2)
    assert len(dots) == 9
    pitch = s / 3
    for dot in dots:
        assert dot.hausdorff_distance(dot.centroid.buffer((pitch - line) / 2)) < 0.05
    assert len(holes_in(CENTRE[0] + s / 2, CENTRE[1] + s / 2)) == 0


def test_tartan_sett_is_mirrored_at_the_centre_and_shared_by_warp_and_weft() -> None:
    params = TextileParams(pattern="tartan", width_mm=120.0, height_mm=120.0)
    union = shapely.union_all(hole_geoms(params))
    centre = (60.0, 60.0)
    for image in (
        shapely.affinity.scale(union, xfact=-1, origin=centre),
        shapely.affinity.scale(union, yfact=-1, origin=centre),
        swapped(union, centre),
    ):
        assert union.symmetric_difference(image).area < 0.01 * union.area


def test_tartan_is_deterministic_per_seed() -> None:
    first = generate(TextileParams(pattern="tartan", seed=3, **SMALL))
    assert first == generate(TextileParams(pattern="tartan", seed=3, **SMALL))
    assert first.holes != generate(TextileParams(pattern="tartan", seed=4, **SMALL)).holes


def test_tartan_light_crossings_are_whole_and_mixed_areas_are_dashed_strips() -> None:
    params = TextileParams(pattern="tartan", **SMALL)
    holes = hole_geoms(params)
    bounds = shapely.bounds(holes)
    sizes = np.sort(np.stack([bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1]], axis=1), axis=1)
    # strips along a light stripe are long and thin, crossings are blocky; all are rounded rectangles
    strips = sizes[:, 1] > 2 * sizes[:, 0]
    assert strips.any() and (~strips).any()
    assert (shapely.area(holes) / shapely.area(shapely.envelope(holes)) > 0.85).all()


def test_pinstripes_are_thin_bridged_dashes_on_the_stripe_pitch() -> None:
    params = TextileParams(pattern="pinstripe", **SMALL)
    holes = hole_geoms(params)
    bounds = shapely.bounds(holes)
    widths = bounds[:, 2] - bounds[:, 0]
    assert widths == pytest.approx(np.full(len(holes), params.line_mm), abs=0.01)
    pitch = params.unit_mm / 2
    columns = (bounds[:, 0] + bounds[:, 2]) / 2
    offsets = (columns - CENTRE[0]) / pitch - 0.5
    assert offsets == pytest.approx(np.round(offsets), abs=1e-3)
    breaks: list[tuple[float, ...]] = []
    for column in np.unique(np.round(offsets)):
        ys = np.sort(bounds[np.round(offsets) == column][:, [1, 3]], axis=0)
        gaps = ys[1:, 0] - ys[:-1, 1]
        assert gaps == pytest.approx(np.full(len(gaps), params.line_mm), abs=0.01)
        assert (ys[:, 1] - ys[:, 0] <= 4 * params.unit_mm).all()
        breaks.append(tuple(np.round(ys[1:, 0], 3)))
    # bridges are staggered from stripe to stripe
    assert len(set(breaks)) > 1


def test_meta_reports_effective_params() -> None:
    pattern = generate(TextileParams(pattern="gingham", **SMALL))
    assert pattern.name == "textile"
    assert pattern.meta == {
        "pattern": "gingham",
        "unit_mm": 16.0,
        "line_mm": 1.8,
        "seed": 0,
        "holes": len(pattern.holes),
    }


@pytest.mark.parametrize("pattern", PATTERNS)
def test_impossible_params_raise(pattern: str) -> None:
    with pytest.raises(ValueError, match="line_mm"):
        generate(TextileParams(pattern=pattern, line_mm=1.0, **SMALL))
    with pytest.raises(ValueError, match="unit_mm"):
        generate(TextileParams(pattern=pattern, unit_mm=3.0, **SMALL))
