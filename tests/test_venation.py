import math
import re

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate import venation
from decor_plate.geometry import fillet_radius, inner_box, separated
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector
from decor_plate.venation import VenationParams, generate, min_size

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ["open", "closed", "leaves", "ginkgo", "fern_fronds"]
MOTIF_STYLES = ["leaves", "ginkgo", "fern_fronds"]


def hole_geoms(pattern: Pattern) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in pattern.holes]


def assert_valid(params: VenationParams) -> None:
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


def template(style: str, scale: float = 1.0, **override: object) -> list[venation._Motif]:
    params = VenationParams(style=style, **{**SMALL, **override})
    radius = fillet_radius(venation.CORNER_MM, params.min_gap_mm)
    return venation._motifs(params, scale, np.random.default_rng(0), radius)


@pytest.mark.parametrize("style", STYLES)
def test_style_validates(style: str) -> None:
    assert_valid(VenationParams(style=style, **SMALL))


def test_default_validates_on_full_sheet() -> None:
    pattern = generate(VenationParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "venation")
    assert pattern.meta == {
        "style": "leaves",
        "size_mm": 40.0,
        "vein_mm": 1.6,
        "seed": 0,
        "holes": len(pattern.holes),
    }
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize(("style", "seed"), [("open", 0), ("closed", 0), ("closed", 3)])
def test_vein_networks_pass_the_vector_check_on_full_sheet(style: str, seed: int) -> None:
    # Many-vertex vein outlines used to make the min-feature buffer sprout sub-micron pockets, and
    # closed seed 3 had a vein tip overlapping another vein's end in a 1.29 mm waist.
    report = validate_vector(generate(VenationParams(style=style, seed=seed)))
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_simple_inside_and_apart(style: str) -> None:
    params = VenationParams(style=style, **SMALL)
    holes = hole_geoms(generate(params))
    assert holes
    assert all(h.is_valid and not h.interiors for h in holes)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.covers(inner.buffer(TOL), holes).all()
    assert separated(holes, params.min_feature_mm, tolerance_mm=TOL) == list(range(len(holes)))


@pytest.mark.parametrize("style", ["open", "closed"])
def test_vein_trees_grow_from_roots_on_the_frame(style: str) -> None:
    params = VenationParams(style=style, width_mm=120.0, height_mm=120.0)
    veins = venation._colonise(params, np.random.default_rng(0))
    x0, y0, x1, y1 = inner_box(params.width_mm, params.height_mm, params.frame_mm).bounds
    roots = veins.xy[veins.parent < 0]
    on_edge = np.isclose(roots[:, 0], x0) | np.isclose(roots[:, 0], x1) | np.isclose(roots[:, 1], y0) | np.isclose(roots[:, 1], y1)
    assert len(roots) >= 4 and on_edge.all()
    # Every node hangs from an earlier node, so following parents always ends at a root.
    children = np.flatnonzero(veins.parent >= 0)
    assert (veins.parent[children] < children).all()
    # Pipe model: veins near the roots are wider than the tips.
    widths = venation._vein_widths(veins, params.vein_mm)
    assert widths.min() == pytest.approx(params.vein_mm)
    assert widths[veins.parent < 0].max() > 2 * params.vein_mm


def test_open_venation_is_a_forest_and_closed_has_loops() -> None:
    size = {"width_mm": 120.0, "height_mm": 120.0}
    opened = generate(VenationParams(style="open", **size))
    closed = generate(VenationParams(style="closed", **size))
    assert opened.meta["loops"] == 0
    assert closed.meta["loops"] > 5
    # Trees from the frame never enclose white: one white region; anastomoses cut it into areoles.
    open_areas = sorted((h.area for h in hole_geoms(opened)), reverse=True)
    closed_areas = sorted((h.area for h in hole_geoms(closed)), reverse=True)
    assert open_areas[0] > 0.9 * sum(open_areas)
    assert len(closed_areas) > 5
    assert closed_areas[0] < 0.6 * sum(closed_areas)


def test_leaf_blade_has_midrib_from_the_petiole_and_secondary_veins() -> None:
    length = 40.0
    outline, strokes = venation._leaf(length, 1.6, 1.5)
    # The midrib reaches out of the blade at the base, joining the black background.
    assert strokes.contains(Point(0.0, 0.0))
    assert not outline.contains(Point(-1.0, 0.0))
    (motif,) = template("leaves")
    white = motif.shape
    midrib = LineString([(0, 0), (0.85 * length, 0)])
    assert white.distance(midrib) >= 1.6 / 2 - TOL
    # White on both sides of the midrib, about evenly, combed by secondary veins (far from convex).
    upper = white.intersection(shapely.box(-1, 0, length + 1, length)).area
    lower = white.intersection(shapely.box(-1, -length, length + 1, 0)).area
    assert upper == pytest.approx(lower, rel=0.25)
    assert white.area / outline.area < 0.75
    for part in venation._parts(white):
        assert part.area / part.convex_hull.area < 0.8


def test_ginkgo_fan_veins_fork_from_the_petiole() -> None:
    for motif in template("ginkgo"):
        fan = motif.shape
        radius = motif.length

        def crossings(r: float) -> int:
            """Veins crossing the arc of radius ``r`` (black runs between white along the arc)."""
            arc = LineString([(r * math.cos(t), r * math.sin(t)) for t in np.linspace(-1.2, 1.2, 400)])
            inside = arc.intersection(fan.convex_hull)
            black = inside.difference(fan)
            return len([g for g in shapely.get_parts(black) if g.length < 0.25 * r])

        # Dichotomous forking: more veins cross an arc near the margin than near the base.
        assert crossings(0.75 * radius) >= 2 * crossings(0.3 * radius) >= 4


def test_fern_frond_pinnae_alternate_and_taper_to_the_tip() -> None:
    length = 80.0
    pinnae = venation._frond(length, 1.6, 1.5, 0.0)
    assert len(pinnae) >= 16
    pinnae.sort(key=lambda p: p.centroid.x)
    sides = np.sign([p.centroid.y for p in pinnae])
    assert (sides[1:] != sides[:-1]).all()
    reach = np.array([max(abs(y) for _, y in p.exterior.coords) for p in pinnae])
    longest = int(np.argmax(reach))
    assert pinnae[longest].centroid.x < 0.5 * length
    assert reach[-1] < 0.5 * reach[longest]
    # The rachis stays black between the two rows of pinnae.
    rachis = LineString([(0, 0), (length, 0)])
    assert min(p.distance(rachis) for p in pinnae) >= 0.75 * 1.6 - TOL


def test_motifs_cover_the_sheet() -> None:
    for style in MOTIF_STYLES:
        params = VenationParams(style=style, width_mm=120.0, height_mm=120.0)
        holes = hole_geoms(generate(params))
        inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
        white = shapely.union_all(holes)
        # Every quadrant of the sheet carries foliage (a repeating pattern, not one centred motif).
        cx, cy = inner.centroid.x, inner.centroid.y
        x0, y0, x1, y1 = inner.bounds
        for quad in (shapely.box(x0, y0, cx, cy), shapely.box(cx, y0, x1, cy), shapely.box(x0, cy, cx, y1), shapely.box(cx, cy, x1, y1)):
            assert white.intersection(quad).area > 0.15 * quad.area, style


def test_fronds_point_up_the_sheet() -> None:
    params = VenationParams(style="fern_fronds", width_mm=120.0, height_mm=120.0)
    holes = hole_geoms(generate(params))
    # Pinnae lean towards the frond tips, which point up (y down): their long axes mostly rise outwards.
    angles = []
    for h in holes:
        rect = np.asarray(h.minimum_rotated_rectangle.exterior.coords)
        sides = rect[1:3] - rect[0:2]
        long = sides[int(np.argmax(np.hypot(*sides.T)))]
        angles.append(math.degrees(math.atan2(abs(long[1]), abs(long[0]))))
    assert np.median(angles) < 70.0


@pytest.mark.parametrize("style", STYLES)
def test_deterministic(style: str) -> None:
    params = VenationParams(style=style, seed=7, **SMALL)
    assert generate(params) == generate(params)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seed_sweep_is_valid_or_raises(style: str, seed: int) -> None:
    params = VenationParams(style=style, seed=seed, **SMALL)
    try:
        assert_valid(params)
    except ValueError:
        pass


def test_seeds_differ() -> None:
    a = generate(VenationParams(style="closed", seed=1, **SMALL))
    b = generate(VenationParams(style="closed", seed=2, **SMALL))
    assert a.holes != b.holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"vein_mm": 1.0}, "min_feature"),
        ({"size_mm": 0.0}, "size_mm must be > 0"),
        ({"width_mm": 10.0}, "inner area"),
        ({"style": "open", "size_mm": 10.0}, "size_mm >= 25"),
        ({"style": "closed", "size_mm": 10.0}, "size_mm >= 25"),
        ({"style": "leaves", "size_mm": 8.0}, "size_mm >= "),
        ({"style": "ginkgo", "size_mm": 8.0}, "size_mm >= "),
        ({"style": "fern_fronds", "size_mm": 4.0}, "size_mm >= "),
        ({"style": "leaves", "size_mm": 1000.0}, "smaller size_mm"),
        ({"style": "open", "size_mm": 1000.0}, "smaller size_mm"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(VenationParams(**{**SMALL, **override}))


@pytest.mark.parametrize("style", MOTIF_STYLES)
def test_suggested_size_is_feasible(style: str) -> None:
    with pytest.raises(ValueError, match=r"size_mm >= ([\d.]+)") as error:
        generate(VenationParams(style=style, size_mm=4.0, **SMALL))
    suggested = float(re.search(r"size_mm >= ([\d.]+)", str(error.value)).group(1))
    assert suggested == min_size(VenationParams(style=style, size_mm=4.0, **SMALL))
    assert_valid(VenationParams(style=style, size_mm=suggested, **SMALL))
