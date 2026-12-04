import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box, notch_free
from decor_plate.paisley import PaisleyParams, generate
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
MEDIUM = {"width_mm": 160.0, "height_mm": 160.0, "size_mm": 30.0}
STYLES = ("outline", "filled", "nested", "scattered", "rows")


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def solidity(holes: np.ndarray) -> np.ndarray:
    return shapely.area(holes) / shapely.area(shapely.convex_hull(holes))


def inside(params: PaisleyParams, holes: np.ndarray) -> np.ndarray:
    """Holes not clipped by the frame."""
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(-TOL)
    return holes[shapely.contains(inner, holes)]


def dots_and_bands(holes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sol = solidity(holes)
    area = shapely.area(holes)
    round_ = holes[(sol > 0.97) & (area < 0.1 * area.max())]
    return round_, holes[sol < 0.75]


def assert_valid(params: PaisleyParams) -> None:
    report = validate(
        rasterize(generate(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
        min_feature_mm=params.min_feature_mm,
        min_gap_mm=params.min_gap_mm,
    )
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_style_validates(style: str) -> None:
    assert_valid(PaisleyParams(style=style, **SMALL))


def test_default_validates_on_full_sheet() -> None:
    assert_valid(PaisleyParams())


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_separate_simple_wide_and_inside_inner_area(style: str) -> None:
    params = PaisleyParams(style=style, **SMALL)
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    assert notch_free(holes.tolist(), params.min_feature_mm) == list(range(holes.size))
    r = params.min_gap_mm / 2 - TOL
    opened = shapely.buffer(shapely.buffer(holes, -r), r, quad_segs=16)
    assert (shapely.area(opened) >= 0.99 * shapely.area(holes)).all()


def band_depths(params: PaisleyParams) -> np.ndarray:
    """Per eye dot away from the frame, the median number of other holes crossed by rays out to the bulb rim."""
    holes = hole_geoms(generate(params))
    sol = solidity(holes)
    area = shapely.area(holes)
    is_dot = (sol > 0.97) & (area < 0.1 * area.max())
    reach = 0.36 * params.size_mm  # just past the bulb radius
    far = inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(-reach)
    angles = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
    ends = reach * np.column_stack([np.cos(angles), np.sin(angles)])
    others = holes[~is_dot]
    depths = []
    for dot in holes[is_dot & shapely.contains(far, holes)]:
        c = np.asarray(dot.centroid.coords[0])
        rays = shapely.linestrings(np.stack([np.broadcast_to(c, ends.shape), c + ends], axis=1))
        depths.append(np.median([shapely.intersects(others, ray).sum() for ray in rays]))
    return np.array(depths)


def test_outline_band_encloses_one_eye_dot() -> None:
    depths = band_depths(PaisleyParams(style="outline", width_mm=160.0, height_mm=160.0))
    assert depths.size and (depths == 1).all()


def test_nested_bands_are_concentric_around_core_dots() -> None:
    depths = band_depths(PaisleyParams(style="nested", width_mm=160.0, height_mm=160.0))
    assert depths.size and (depths >= 1).all()
    assert (depths >= 2).mean() > 0.5


def test_filled_teardrops_are_solid_curled_and_ringed_by_dots() -> None:
    params = PaisleyParams(style="filled", **MEDIUM)
    holes = inside(params, hole_geoms(generate(params)))
    area = shapely.area(holes)
    big = holes[area > 0.5 * area.max()]
    assert ((solidity(big) > 0.75) & (solidity(big) < 0.97)).all()  # solid, but the curled tip is concave
    dots, _ = dots_and_bands(holes)
    assert dots.size > 8 * big.size
    assert np.ptp(shapely.area(dots)) < 0.05 * shapely.area(dots).mean()  # one dot size
    near = shapely.distance(shapely.union_all(big), dots)
    assert (near[near < params.size_mm / 4] >= 1.5 * params.line_mm - 0.1).all()


def test_scattered_motifs_vary_in_size_and_stay_off_the_frame() -> None:
    params = PaisleyParams(style="scattered", **MEDIUM)
    holes = hole_geoms(generate(params))
    assert len(inside(params, holes)) == holes.size
    _, bands = dots_and_bands(holes)
    spans = np.array([max(b[2] - b[0], b[3] - b[1]) for b in shapely.bounds(bands)])
    assert spans.max() > 1.5 * spans.min()


def test_rows_alternate_mirrored_and_half_dropped() -> None:
    params = PaisleyParams(style="rows", **MEDIUM)
    holes = inside(params, hole_geoms(generate(params)))
    area = shapely.area(holes)
    cores = holes[(solidity(holes) > 0.85) & (area > 0.5 * area.max())]
    centres = shapely.get_coordinates(shapely.centroid(cores))
    rows = np.unique(np.round(centres[:, 1], 1))
    assert rows.size >= 3

    def row(k: int) -> tuple[ShapelyPolygon, np.ndarray]:
        sel = np.isclose(centres[:, 1], rows[k], atol=0.1)
        return cores[sel][0], np.sort(centres[sel, 0])

    def aligned(g: ShapelyPolygon) -> ShapelyPolygon:
        c = g.centroid
        return affinity.translate(g, -c.x, -c.y)

    (a, xa), (b, xb), (c, _) = row(0), row(1), row(2)
    mirrored = aligned(affinity.scale(a, -1.0, 1.0))
    assert mirrored.symmetric_difference(aligned(b)).area < 0.01 * a.area
    assert aligned(a).symmetric_difference(aligned(b)).area > 0.05 * a.area
    assert aligned(a).symmetric_difference(aligned(c)).area < 0.01 * a.area
    pitch = np.diff(xa).min()
    bulb_a, bulb_b = (shapely.get_coordinates(shapely.maximum_inscribed_circle(g, 0.05))[0, 0] for g in (a, b))
    offset = np.abs((xb - b.centroid.x + bulb_b)[:, None] - (xa - a.centroid.x + bulb_a)[None, :]).min()
    assert offset == pytest.approx(pitch / 2, abs=0.3)  # bulbs of mirrored rows sit half a repeat over


def test_deterministic() -> None:
    params = PaisleyParams(style="scattered", seed=3, **SMALL)
    assert generate(params) == generate(params)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", [1, 2])
def test_seed_sweep_is_valid_or_rejected(style: str, seed: int) -> None:
    params = PaisleyParams(style=style, seed=seed, size_mm=25.0, **SMALL)
    try:
        assert_valid(params)
    except ValueError:
        pass


def test_seed_shifts_lattice_phase() -> None:
    a = generate(PaisleyParams(style="nested", seed=0, **SMALL))
    b = generate(PaisleyParams(style="nested", seed=1, **SMALL))
    assert a.holes != b.holes


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"line_mm": 1.0}, "line_mm"),
        ({"size_mm": 10.0}, "size_mm"),
        ({"size_mm": 55.0}, "size_mm"),
    ],
)
def test_rejects_invalid_params(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(PaisleyParams(**{**SMALL, **kwargs}))
