import math

import numpy as np
import pytest
from shapely import Point, box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.harmonograph import (
    HarmonographParams,
    butterfly_radius,
    connect,
    generate,
    lattice,
    motif,
    superformula,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

CURVES = ["lissajous", "rose", "harmonograph", "superformula", "butterfly"]


@pytest.mark.parametrize("curve", CURVES)
def test_curve_validates(curve: str) -> None:
    pattern = generate(HarmonographParams(curve=curve, width_mm=80.0, height_mm=60.0))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert pattern.meta["curve"] == curve
    assert report.ok, str(report)


def test_defaults_validate() -> None:
    report = validate(rasterize(generate(HarmonographParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("curve", CURVES)
def test_motif_fills_unit_square(curve: str) -> None:
    pts = np.vstack(motif(curve, 0.2))
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    assert np.all(lo >= -1 - 1e-9) and np.all(hi <= 1 + 1e-9)
    assert max(hi - lo) == pytest.approx(2.0)
    assert (lo + hi) == pytest.approx([0.0, 0.0], abs=1e-9)


@pytest.mark.parametrize("curve", CURVES)
def test_edge_motifs_are_clipped_into_the_frame(curve: str) -> None:
    p = HarmonographParams(curve=curve, width_mm=80.0, height_mm=60.0)
    holes = [ShapelyPolygon(h) for h in generate(p).holes]
    lo, xi, yi = p.frame_mm + 0.05, p.width_mm - p.frame_mm - 0.05, p.height_mm - p.frame_mm - 0.05
    edges = [
        [(x, lo) for x in np.linspace(lo, xi, 400)],
        [(x, yi) for x in np.linspace(lo, xi, 400)],
        [(lo, y) for y in np.linspace(lo, yi, 300)],
        [(xi, y) for y in np.linspace(lo, yi, 300)],
    ]
    for edge in edges:
        white = [any(h.contains(Point(q)) for h in holes) for q in edge]
        # strokes cross every side (black reaches the frame) and white faces run up to it in between
        assert any(white) and not all(white)


def test_lissajous_is_closed_three_to_two_figure() -> None:
    (pts,) = motif("lissajous", 0.0)
    assert pts[0] == pytest.approx(pts[-1])
    # over one period x oscillates a = 3 times and y b = 2 times
    for axis, peaks in ((0, 3), (1, 2)):
        v = pts[:-1, axis]
        assert np.count_nonzero((v > np.roll(v, 1)) & (v >= np.roll(v, -1))) == peaks


def test_rose_has_eight_petals_meeting_at_the_centre() -> None:
    (pts,) = motif("rose", 0.0)
    r = np.hypot(pts[:-1, 0], pts[:-1, 1])
    tips = np.count_nonzero((r > np.roll(r, 1)) & (r >= np.roll(r, -1)) & (r > 0.9))
    assert tips == 8
    assert r.min() == pytest.approx(0.0, abs=1e-3)


def test_harmonograph_decays_to_half_size() -> None:
    (pts,) = motif("harmonograph", 0.0)
    r = np.hypot(pts[:, 0], pts[:, 1])
    quarter = len(r) // 4
    assert r[-quarter:].max() < 0.7 * r[:quarter].max()


def test_superformula_values_and_nested_star() -> None:
    assert superformula(np.array([0.0]), 6, 0.5, 0.5, 0.5)[0] == pytest.approx(1.0)
    # between two tips |cos| = |sin| = 1/sqrt2: r = (2 * 2^-0.25)^-2 = 2^-1.5
    assert superformula(np.array([math.pi / 6]), 6, 0.5, 0.5, 0.5)[0] == pytest.approx(2**-1.5)
    outer, inner = motif("superformula", 0.0)
    assert np.hypot(*inner.T).max() == pytest.approx(0.5 * np.hypot(*outer.T).max(), rel=1e-3)


def test_butterfly_radius_matches_fay() -> None:
    theta = np.array([0.0, math.pi / 2])
    expected = [1 - 2 + math.sin(-math.pi / 24) ** 5, math.e - 2 * math.cos(2 * math.pi) + 0.0]
    assert butterfly_radius(theta) == pytest.approx(expected)
    (pts,) = motif("butterfly", 0.0)
    # wings point up (y down): the wider part of the figure lies above its centre
    assert np.abs(pts[pts[:, 1] < 0, 0]).max() > np.abs(pts[pts[:, 1] > 0.5, 0]).max()


def test_hex_lattice_offsets_alternate_rows() -> None:
    centres = lattice("rose", 20.0, (0.0, 0.0, 100.0, 100.0))
    rows: dict[float, list[float]] = {}
    for x, y in centres:
        rows.setdefault(round(y, 6), []).append(x)
    ys = sorted(rows)
    assert ys[1] - ys[0] == pytest.approx(20.0 * math.sqrt(3) / 2)
    shift = (min(rows[ys[1]]) - min(rows[ys[0]])) % 20.0
    assert shift == pytest.approx(10.0)


def test_connect_bridges_stray_pieces_to_the_frame() -> None:
    inner = box(0.0, 0.0, 50.0, 50.0)
    frame = inner.buffer(2.0, join_style="mitre").difference(inner.buffer(-1e-3))
    strays = Point(25.0, 25.0).buffer(3.0).union(Point(10.0, 40.0).buffer(2.0))
    joined = connect(strays, frame, 1.6)
    assert joined.union(frame).geom_type == "Polygon"
    assert strays.difference(joined).area < 1e-9


def test_seed_is_deterministic_and_varies_motifs() -> None:
    p = HarmonographParams(curve="lissajous", width_mm=80.0, height_mm=60.0, seed=4)
    assert generate(p).holes == generate(p).holes
    assert generate(p).holes != generate(HarmonographParams(curve="lissajous", width_mm=80.0, height_mm=60.0)).holes


def test_thin_line_raises() -> None:
    with pytest.raises(ValueError, match="min feature"):
        generate(HarmonographParams(line_mm=1.0))


def test_tiny_size_raises() -> None:
    with pytest.raises(ValueError, match="size_mm"):
        generate(HarmonographParams(size_mm=10.0))


def test_too_dense_curves_raise() -> None:
    with pytest.raises(ValueError, match="bigger size_mm"):
        generate(HarmonographParams(curve="rose", size_mm=16.0, width_mm=80.0, height_mm=60.0))
