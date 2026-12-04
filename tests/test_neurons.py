import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate import neurons
from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.neurons import (
    NeuronsParams,
    colonise,
    generate,
    labyrinth,
    relative_neighbours,
    sketch,
    sulcus_mm,
)
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
RASTER_TOL = 0.2  # outline shift from the 0.1 mm cleanup raster and its contour smoothing
MEDIUM = {"width_mm": 140.0, "height_mm": 120.0}
TISSUES = ["network", "pyramidal", "purkinje", "gyri", "connectome"]


@cache
def generated(params: NeuronsParams) -> Pattern:
    return generate(params)


def hole_geoms(params: NeuronsParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def assert_valid(params: NeuronsParams) -> None:
    report = validate(
        rasterize(generated(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
        min_feature_mm=params.min_feature_mm,
        min_gap_mm=params.min_gap_mm,
    )
    assert report.ok, str(report)


def inside_somas(params: NeuronsParams) -> list[ShapelyPolygon]:
    """Somas lying wholly inside the frame."""
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    somas = [ShapelyPolygon(n.soma) for n in sketch(params).neurons]
    return [s for s in somas if inner.contains(s)]


@pytest.mark.parametrize("tissue", TISSUES)
def test_tissue_validates_on_small_sheet(tissue: str) -> None:
    assert_valid(NeuronsParams(tissue=tissue, **SMALL))


@pytest.mark.parametrize("tissue", TISSUES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seed_sweep_validates(tissue: str, seed: int) -> None:
    assert_valid(NeuronsParams(tissue=tissue, seed=seed, **SMALL))


@pytest.mark.parametrize("tissue", TISSUES)
def test_smallest_scale_validates(tissue: str) -> None:
    assert_valid(NeuronsParams(tissue=tissue, scale_mm=18.6, **SMALL))


def test_default_validates_on_full_sheet() -> None:
    params = NeuronsParams()
    pattern = generated(params)
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "neurons")
    assert {k: pattern.meta[k] for k in ("tissue", "scale_mm", "line_mm", "seed", "holes")} == {
        "tissue": "network",
        "scale_mm": 40.0,
        "line_mm": 1.6,
        "seed": 0,
        "holes": len(pattern.holes),
    }
    assert_valid(params)


@pytest.mark.parametrize("tissue", TISSUES)
def test_holes_are_simple_inside_and_apart(tissue: str) -> None:
    params = NeuronsParams(tissue=tissue, **SMALL)
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("tissue", TISSUES)
def test_same_seed_is_deterministic_and_seed_changes_layout(tissue: str) -> None:
    a = generate(NeuronsParams(tissue=tissue, seed=5, **SMALL))
    assert a.holes == generate(NeuronsParams(tissue=tissue, seed=5, **SMALL)).holes
    assert a.holes != generate(NeuronsParams(tissue=tissue, seed=6, **SMALL)).holes


# --- network ------------------------------------------------------------------------------------


def test_relative_neighbourhood_graph_drops_the_square_diagonals() -> None:
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    assert sorted(relative_neighbours(square)) == [(0, 1), (0, 3), (1, 2), (2, 3)]


def test_network_axons_join_all_somas_and_dendrites_fork() -> None:
    params = NeuronsParams(tissue="network", **MEDIUM)
    drawing = sketch(params)
    centres = np.array([np.mean(n.soma, axis=0) for n in drawing.neurons])
    edges = relative_neighbours(centres)
    assert len(drawing.fibres) == len(edges) >= len(centres) - 1
    # The axon graph is connected (union-find over its edges).
    root = list(range(len(centres)))

    def find(i: int) -> int:
        while root[i] != i:
            i = root[i]
        return i

    for a, b in edges:
        root[find(a)] = find(b)
    assert len({find(i) for i in range(len(centres))}) == 1
    # Axons run soma to soma.
    for (a, b), axon in zip(edges, drawing.fibres, strict=True):
        assert np.allclose(axon.points[[0, -1]], centres[[a, b]], atol=1.0)
    # Four to six primary dendrites, each forking twice: 7 branches apiece.
    for n in drawing.neurons:
        assert len(n.dendrites) in (28, 35, 42)
        assert min(s.widths.min() for s in n.dendrites) >= params.line_mm


def test_network_somas_are_solid_blobs() -> None:
    params = NeuronsParams(tissue="network", **MEDIUM)
    somas = inside_somas(params)
    assert len(somas) >= 4
    holes = shapely.union_all(hole_geoms(params))
    for soma in somas:
        assert soma.area > math.pi * (0.09 * params.scale_mm) ** 2
        assert not soma.buffer(-RASTER_TOL).intersects(holes)


# --- pyramidal ----------------------------------------------------------------------------------


def test_pyramidal_cells_point_up_in_layers() -> None:
    params = NeuronsParams(tissue="pyramidal", **MEDIUM)
    pitch = neurons.LAYER_PITCH * params.scale_mm
    drawing = sketch(params)
    bases = []
    for n in drawing.neurons:
        apex, right, left = n.soma
        base = (left + right) / 2
        bases.append(base[1])
        assert apex[1] < min(left[1], right[1])  # apex up (y grows down)
        apical = n.dendrites[0]
        assert np.allclose(apical.points[0], apex)
        assert apical.points[-1][1] < apex[1] - 0.4 * pitch
        assert apical.widths[0] > apical.widths[-1] == params.line_mm
        (axon,) = n.axons
        assert axon.points[-1][1] > base[1] + 0.3 * pitch
    # Rows: the base heights cluster around one height per layer, a pitch apart.
    rows = np.round((np.array(bases) - bases[0]) / pitch)
    assert np.abs(np.array(bases) - bases[0] - rows * pitch).max() < 0.15 * pitch
    assert len(np.unique(rows)) >= 3
    # A wavy layer fibre per row crosses the whole sheet.
    x0, _, x1, _ = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    for fibre in drawing.fibres:
        assert fibre.points[0][0] < x0 and fibre.points[-1][0] > x1


def test_pyramidal_somas_stay_solid() -> None:
    params = NeuronsParams(tissue="pyramidal", **MEDIUM)
    somas = inside_somas(params)
    assert len(somas) >= 4
    holes = shapely.union_all(hole_geoms(params))
    assert not any(s.buffer(-RASTER_TOL).intersects(holes) for s in somas)


# --- purkinje -----------------------------------------------------------------------------------


def test_colonise_reaches_every_attractor_from_the_root() -> None:
    root = np.array([0.0, 0.0])
    angles = np.radians(np.linspace(-150, -30, 9))
    attractors = np.concatenate([r * np.column_stack([np.cos(angles), np.sin(angles)]) for r in (10.0, 20.0)])
    xy, parent = colonise(root, attractors, 2.0)
    assert parent[0] == -1 and (parent[1:] < np.arange(1, len(xy))).all()
    assert np.allclose(np.linalg.norm(xy[1:] - xy[parent[1:]], axis=1), neurons.GROW_MM)
    reached = np.linalg.norm(attractors[:, None] - xy[None], axis=-1).min(axis=1)
    assert (reached <= 2.0).all()
    # The tree forks: more tips than one.
    assert (np.bincount(parent[1:], minlength=len(xy)) == 0).sum() >= 9


def test_purkinje_dendrites_fan_out_above_the_soma() -> None:
    params = NeuronsParams(tissue="purkinje", **MEDIUM)
    pitch = neurons.PURKINJE_PITCH * params.scale_mm
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    fans = 0
    for n in sketch(params).neurons:
        centre = n.soma.mean(axis=0)
        points = np.concatenate([s.points for s in n.dendrites])
        assert (points[:, 1] < centre[1]).all()  # the whole tree is above its soma
        (axon,) = n.axons
        assert axon.points[-1][1] > centre[1] + 0.3 * pitch
        if not (x0 + pitch / 2 < centre[0] < x1 - pitch / 2 and y0 + pitch < centre[1] < y1):
            continue  # fans cut by the frame grow only towards the sheet
        fans += 1
        # A flat fan of many branches from one trunk, wider than tall, filling most of the row.
        assert len(n.dendrites) >= 20
        width = np.ptp(points[:, 0])
        height = centre[1] - points[:, 1].min()
        assert width > 0.9 * height > 0.6 * pitch
    assert fans >= 3


# --- gyri ---------------------------------------------------------------------------------------


def test_gyri_labyrinth_is_periodic_with_the_stripe_period() -> None:
    params = NeuronsParams(tissue="gyri", **MEDIUM)
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    shape = (round(y1 - y0) * 4, round(x1 - x0) * 4)  # 0.25 mm pixels
    u = labyrinth(params, np.random.default_rng(0), shape)
    # Periodic: the last column continues into the first as smoothly as neighbouring columns do.
    seam = np.abs(u[:, -1] - u[:, 0]).mean()
    step = np.abs(np.diff(u, axis=1)).mean()
    assert seam < 2 * step
    assert np.abs(u[:, 0] - u[:, shape[1] // 2]).mean() > 10 * step
    # Stripes: the power spectrum peaks at the stripe period.
    power = np.abs(np.fft.fft2(u)) ** 2
    fy = np.fft.fftfreq(shape[0], d=0.25)[:, None]
    fx = np.fft.fftfreq(shape[1], d=0.25)[None, :]
    peak = np.hypot(fx, fy).ravel()[np.argmax(power)]
    assert 1 / peak == pytest.approx(neurons.GYRUS_SHARE * params.scale_mm, rel=0.25)


def test_gyri_sulci_are_thin_long_white_lines() -> None:
    params = NeuronsParams(tissue="gyri", **MEDIUM)
    holes = hole_geoms(params)
    sulcus = sulcus_mm(params)
    assert generated(params).meta["material"] > 0.7
    # Never much wider than a sulcus (wider only where sulci meet; the openings only shave them) ...
    assert shapely.is_empty(shapely.buffer(holes, -0.8 * sulcus)).all()
    # ... and mostly long grooves: the area-weighted mean width 2A/P is about a sulcus.
    areas, perimeters = shapely.area(holes), shapely.length(holes)
    assert 2 * areas.sum() / perimeters.sum() == pytest.approx(sulcus, rel=0.25)
    assert (perimeters > 10 * sulcus).sum() >= 5
    # Spread over the sheet, not a centred motif: white in each quadrant.
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    white = shapely.union_all(holes)
    for box in ((x0, y0, mx, my), (mx, y0, x1, my), (x0, my, mx, y1), (mx, my, x1, y1)):
        assert white.intersection(shapely.box(*box)).area > 0.05 * (mx - x0) * (my - y0)


def test_gyri_sulcus_end_near_a_sulcus_keeps_a_wide_neck() -> None:
    # Seed 0 on 300 x 300 mm has a sulcus end within 1.5 mm of the sulcus looping back to it; the
    # black opening leaves that neck, so it must be bridged.
    assert validate_vector(generated(NeuronsParams(tissue="gyri", width_mm=300.0, height_mm=300.0))).ok


# --- connectome ---------------------------------------------------------------------------------


def test_connectome_fibres_flow_and_merge() -> None:
    params = NeuronsParams(tissue="connectome", **MEDIUM)
    drawing = sketch(params)
    assert not drawing.neurons
    fibres = [f.points for f in drawing.fibres]
    assert len(fibres) >= 20
    lines = [LineString(f) for f in fibres]
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    attached = 0
    for i, f in enumerate(fibres):
        assert lines[i].length >= neurons.MIN_FIBRE_SHARE * params.scale_mm - TOL
        # Smooth flow: the typical curvature stays gentle (radius above 4 mm).
        d = np.diff(f, axis=0)
        heading = np.arctan2(d[:, 1], d[:, 0])
        turn = np.abs(np.angle(np.exp(1j * np.diff(heading))))
        assert np.median(turn / np.linalg.norm(d[1:], axis=1)) < 0.25
        # Each end runs into the frame or merges into another fibre.
        for end in (f[0], f[-1]):
            point = shapely.Point(end)
            others = (lines[j] for j in range(len(lines)) if j != i)
            if not inner.contains(point) or any(o.distance(point) < params.line_mm for o in others):
                attached += 1
    assert attached >= 0.9 * 2 * len(fibres)


def test_connectome_bundles_vary_fibre_spacing() -> None:
    params = NeuronsParams(tissue="connectome", **MEDIUM)
    holes = hole_geoms(params)
    widths = 2 * shapely.area(holes) / shapely.length(holes)  # mean width of each white strip
    dmin = params.line_mm + params.min_gap_mm + neurons.SEPARATION_MARGIN_MM
    assert widths.min() < dmin  # dense bundle cores ...
    assert widths.max() > 2 * dmin - params.line_mm  # ... and sparse fringes


# --- errors -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.2}, "line_mm >= 1.5"),
        ({"scale_mm": 15.0}, "scale_mm >= 18.6"),
        ({"tissue": "gyri", "min_gap_mm": 2.5}, "line_mm >= 2"),
        ({"tissue": "cortex"}, "unknown tissue"),
        ({"tissue": "pyramidal", "scale_mm": 300.0}, "lower scale_mm"),
        ({"tissue": "gyri", "scale_mm": 200.0}, "lower scale_mm"),
        ({"width_mm": 9.0}, "no inner area"),
    ],
)
def test_invalid_parameters_raise_with_a_fix(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(NeuronsParams(**{**SMALL, **override}))
