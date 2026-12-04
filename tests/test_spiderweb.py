import math
import re

import pytest
import shapely
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.spiderweb import SpiderwebParams, generate, min_web_mm, silk
from decor_plate.validate import validate, validate_vector

STYLES = ["orb", "tangled", "sheet", "offset_orbs", "dewdrops"]
SMALL = {"width_mm": 80.0, "height_mm": 60.0, "web_mm": 49.0}
MID = {"width_mm": 170.0, "height_mm": 170.0}


def hole_geoms(params: SpiderwebParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(params).holes]


def interior_webs(params: SpiderwebParams):
    """Web centres a whole web radius clear of the inner edge."""
    x0, y0, x1, y1 = inner_box(params.width_mm, params.height_mm, params.frame_mm).bounds
    return [w for w in silk(params).webs if x0 + w.radius <= w.x <= x1 - w.radius and y0 + w.radius <= w.y <= y1 - w.radius]


@pytest.mark.parametrize("style", STYLES)
def test_style_validates(style: str) -> None:
    pattern = generate(SpiderwebParams(style=style, **SMALL))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def test_default_sheet_meta_and_validation() -> None:
    pattern = generate(SpiderwebParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "spiderweb")
    meta = pattern.meta
    assert {k: meta[k] for k in ("style", "web_mm", "silk_mm", "seed")} == {
        "style": "orb",
        "web_mm": 80.0,
        "silk_mm": 1.5,
        "seed": 0,
    }
    assert meta["holes"] == len(pattern.holes) and meta["webs"] >= 4
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_holes_lie_between_threads(style: str) -> None:
    params = SpiderwebParams(style=style, **SMALL)
    s = silk(params)
    holes = [h for h in hole_geoms(params) if not any(h.equals_exact(g, 1e-3) for g in s.glints)]
    assert holes
    assert not shapely.intersects(s.threads.buffer(-0.05), shapely.union_all(holes))


def test_orb_hubs_are_solid_and_ringed_by_spiral_cells() -> None:
    params = SpiderwebParams(style="orb", web_mm=80.0, **MID)
    threads = silk(params).threads
    holes = hole_geoms(params)
    centroids = shapely.points([(h.centroid.x, h.centroid.y) for h in holes])
    webs = interior_webs(params)
    assert webs
    pitch = generate(params).meta["pitch_mm"]
    for w in webs:
        assert threads.contains(Point(w.x, w.y).buffer(1.0))  # solid hub
        dist = shapely.distance(centroids, Point(w.x, w.y))
        ring = dist[dist < 0.6 * w.radius]
        assert len(ring) >= 20
        assert len({int(d // pitch) for d in ring}) >= 4  # cells at several spiral radii


def test_tangled_threads_are_straight_so_openings_are_convex() -> None:
    params = SpiderwebParams(style="tangled", web_mm=60.0, **MID)
    core = inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(-1.0)
    holes = [h for h in hole_geoms(params) if core.contains(h) and h.area > 10.0]
    assert len(holes) >= 20
    convex = [h.area / h.convex_hull.area for h in holes]
    assert sum(c > 0.97 for c in convex) >= 0.9 * len(convex)
    assert len({round(h.area) for h in holes}) > 0.5 * len(holes)  # irregular, not a lattice


def test_sheet_funnel_mouths_are_round_holes() -> None:
    params = SpiderwebParams(style="sheet", web_mm=80.0, **MID)
    holes = hole_geoms(params)
    webs = interior_webs(params)
    assert webs
    for w in webs:
        mouth = [h for h in holes if h.contains(Point(w.x, w.y))]
        assert len(mouth) == 1
        circularity = 4 * math.pi * mouth[0].area / mouth[0].length ** 2
        assert circularity > 0.95
        assert math.sqrt(mouth[0].area / math.pi) == pytest.approx(0.1 * params.web_mm / 2, abs=0.3)


def test_offset_orbs_have_varied_sizes_and_do_not_overlap() -> None:
    params = SpiderwebParams(style="offset_orbs")
    webs = silk(params).webs
    assert len(webs) >= 5
    radii = [w.radius for w in webs]
    assert max(radii) <= params.web_mm / 2 + 1e-9
    assert max(radii) / min(radii) >= 1.3
    for i, a in enumerate(webs):
        for b in webs[i + 1 :]:
            assert math.hypot(a.x - b.x, a.y - b.y) >= a.radius + b.radius


def test_dewdrops_carry_glints_walled_by_black() -> None:
    params = SpiderwebParams(style="dewdrops", web_mm=80.0, **MID)
    s = silk(params)
    pattern = generate(params)
    assert pattern.meta["drops"] == len(s.drops) > pattern.meta["glints"] == len(s.glints) > 0
    holes = [ShapelyPolygon(h) for h in pattern.holes]
    for glint in s.glints:
        drop = next(d for d in s.drops if d.contains(glint))
        assert drop.exterior.distance(glint) >= params.min_feature_mm
        assert 2 * math.sqrt(glint.area / math.pi) >= params.min_gap_mm
        assert any(h.equals_exact(glint, 1e-3) for h in holes)
    # the orb layout without drops has none
    assert generate(SpiderwebParams(style="orb", web_mm=80.0, **MID)).meta["drops"] == 0


@pytest.mark.parametrize("style", STYLES)
def test_same_seed_is_deterministic_and_seed_changes_layout(style: str) -> None:
    a = generate(SpiderwebParams(style=style, seed=5, **SMALL))
    assert a.holes == generate(SpiderwebParams(style=style, seed=5, **SMALL)).holes
    assert a.holes != generate(SpiderwebParams(style=style, seed=6, **SMALL)).holes


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seed_sweep_is_valid_or_raises(style: str, seed: int) -> None:
    try:
        pattern = generate(SpiderwebParams(style=style, seed=seed, **SMALL))
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize("seed", [1, 3])
def test_tangled_thread_webs_are_at_least_min_feature(seed: int) -> None:
    # polygonal thread caps/joins once left 1.499 mm webs; the silk buffer margin keeps them >= 1.5 mm
    report = validate_vector(generate(SpiderwebParams(style="tangled", seed=seed)))
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"silk_mm": 1.2}, r"silk_mm >= 1\.5"),
        ({"web_mm": 20.0}, r"web_mm >= \d+"),
        ({"web_mm": 60.0}, r"web_mm <= 50"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(SpiderwebParams(**{**SMALL, **override}))


@pytest.mark.parametrize("style", STYLES)
def test_suggested_web_size_is_feasible(style: str) -> None:
    with pytest.raises(ValueError, match=r"web_mm >= ([\d.]+)") as error:
        generate(SpiderwebParams(style=style, width_mm=120.0, height_mm=120.0, web_mm=15.0))
    web = float(re.search(r"web_mm >= ([\d.]+)", str(error.value)).group(1))
    assert web >= min_web_mm(SpiderwebParams(style=style))
    pattern = generate(SpiderwebParams(style=style, width_mm=120.0, height_mm=120.0, web_mm=web))
    report = validate(rasterize(pattern, 200), 200, width_mm=120.0, height_mm=120.0)
    assert report.ok, str(report)
