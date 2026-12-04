from functools import cache
from itertools import cycle, islice

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.morse import CODE, MorseParams, generate, tracks
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
LAYOUTS = ("rows", "boustrophedon", "columns", "spiral_rows", "staggered")
DECODE = {code: char for char, code in CODE.items()}
GAPS = {1: "", 3: "|", 7: " "}


@cache
def cached(params: MorseParams) -> Pattern:
    return generate(params)


def check(params: MorseParams) -> None:
    report = validate(
        rasterize(cached(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
        min_feature_mm=params.min_feature_mm,
        min_gap_mm=params.min_gap_mm,
    )
    assert report.ok, str(report)


def units(value: float, u: float) -> int:
    n = round(value / u)
    assert abs(value / u - n) < 1e-3, value / u
    return n


def to_text(runs: list[list[tuple[int, int]]]) -> list[str]:
    """Decode tracks of ``(leading gap, length)`` runs (gap 0 = start of the sheet) into words."""
    signal = ""
    for run in runs:
        for gap, length in run:
            signal += ("" if gap == 0 else GAPS[gap]) + {1: ".", 3: "-"}[length]
    return [
        "".join(DECODE.get(code, "?") for code in word.split("|")) for word in signal.split(" ")
    ]


def decode_rows(pattern: Pattern, u: float) -> list[str]:
    """Group holes into rows by centre y and read each row from its holes' x-extents."""
    bounds = shapely.bounds(np.array([ShapelyPolygon(h) for h in pattern.holes]))
    rows: dict[float, list[tuple[float, float]]] = {}
    for minx, miny, maxx, maxy in bounds.tolist():
        rows.setdefault(round((miny + maxy) / 2, 2), []).append((minx, maxx))
    ordered = [sorted(rows[y]) for y in sorted(rows)]
    origin = ordered[0][0][0]  # the stream starts the first row without a gap
    runs = []
    for row in ordered:
        run, end = [], origin
        for minx, maxx in row:
            run.append((units(minx - end, u), units(maxx - minx, u)))
            end = maxx
        runs.append(run)
    return to_text(runs)


def decode_tracks(params: MorseParams) -> list[str]:
    """Read every track of the layout: holes projected onto the track direction."""
    u = params.unit_mm
    holes = [np.array(h) for h in cached(params).holes]
    centres = np.array([h.mean(axis=0) for h in holes])
    runs = []
    for x, y, dx, dy, n in tracks(params):
        along = (centres[:, 0] - x) * dx + (centres[:, 1] - y) * dy
        across = (centres[:, 0] - x) * dy - (centres[:, 1] - y) * dx
        on = np.flatnonzero((np.abs(across) < u / 2) & (along > 0) & (along < n * u))
        spans = sorted(
            (float(p.min()), float(p.max())) for p in ((holes[i] - (x, y)) @ (dx, dy) for i in on)
        )
        run, end = [], 0.0
        for lo, hi in spans:
            run.append((units(lo - end, u), units(hi - lo, u)))
            end = hi
        runs.append(run)
    return to_text(runs)


def assert_repeats(words: list[str], text: str) -> None:
    message = text.split()
    assert words[: len(message)] == message
    complete = words[:-1]  # the last word may be cut by the end of the sheet
    assert len(complete) >= 3 * len(message)
    assert complete == list(islice(cycle(message), len(complete)))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_small_sheet_is_valid(layout: str) -> None:
    check(MorseParams(layout=layout, **SMALL))


def test_default_full_sheet_is_valid() -> None:
    check(MorseParams())


@pytest.mark.parametrize("text", ["ORIGINAL PRUSA", "SOS 42, HELLO? (A+B=C) @$!"])
def test_rows_decode_to_text(text: str) -> None:
    params = MorseParams(text=text)
    assert_repeats(decode_rows(cached(params), params.unit_mm), text)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_layout_decodes_along_its_tracks(layout: str) -> None:
    params = MorseParams(layout=layout)
    words = decode_tracks(params)
    assert_repeats(words, params.text)
    assert sum(len(w) for w in words) > 100


@pytest.mark.parametrize("layout", LAYOUTS)
def test_holes_inside_separated_and_wide_enough(layout: str) -> None:
    params = MorseParams(layout=layout)
    holes = np.array([ShapelyPolygon(h) for h in cached(params).holes])
    assert shapely.is_valid(holes).all()
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.covers(inner, holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm)
    assert np.array_equal(left, right)
    bounds = shapely.bounds(holes)
    w, h = bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1]
    assert np.allclose(np.minimum(w, h), params.unit_mm, atol=1e-3)
    assert set(np.round(np.maximum(w, h) / params.unit_mm, 3)) == {1.0, 3.0}  # dots and dashes
    horizontal = w > h + 1e-3
    vertical = h > w + 1e-3
    if layout == "columns":
        assert vertical.any() and not horizontal.any()
    elif layout == "spiral_rows":
        assert vertical.any() and horizontal.any()
    else:
        assert horizontal.any() and not vertical.any()


def test_boustrophedon_mirrors_every_second_row() -> None:
    rows = tracks(MorseParams(layout="rows"))
    serpentine = tracks(MorseParams(layout="boustrophedon"))
    assert [t[1] for t in rows] == [t[1] for t in serpentine]
    assert [t[2] for t in serpentine[:4]] == [1.0, -1.0, 1.0, -1.0]
    assert cached(MorseParams(layout="boustrophedon")).holes != cached(MorseParams()).holes


def test_staggered_rows_shift_by_half_a_unit() -> None:
    params = MorseParams(layout="staggered")
    u = params.unit_mm
    starts = [t[0] for t in tracks(params)]
    assert np.allclose(starts[1::2], starts[0] + u / 2)
    assert np.allclose(starts[::2], starts[0])
    phases = {
        round(((ShapelyPolygon(h).bounds[0] - starts[0]) / u) % 1, 3) for h in cached(params).holes
    }
    assert phases == {0.0, 0.5}


def test_spiral_turns_inward_clockwise() -> None:
    params = MorseParams(layout="spiral_rows")
    track_list = tracks(params)
    assert [t[2:4] for t in track_list[:4]] == [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
    lengths = [t[4] for t in track_list]
    assert lengths[0] > lengths[4] > lengths[8]
    assert len(track_list) > 40


def test_lowercase_text_is_uppercase() -> None:
    assert generate(MorseParams(text="sos  sos")).holes == generate(MorseParams(text="SOS SOS")).holes


def test_deterministic_and_text_dependent() -> None:
    assert generate(MorseParams()).holes == generate(MorseParams()).holes
    assert generate(MorseParams(text="SOS")).holes != generate(MorseParams()).holes


def test_unsupported_characters_are_named() -> None:
    with pytest.raises(ValueError, match="'#Ä'"):
        generate(MorseParams(text="ÄB #1"))


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_text_raises(text: str) -> None:
    with pytest.raises(ValueError, match="no characters"):
        generate(MorseParams(text=text))


def test_too_small_unit_raises() -> None:
    with pytest.raises(ValueError, match="unit_mm >= 1.5"):
        generate(MorseParams(unit_mm=1.2))


def test_too_thin_line_raises() -> None:
    with pytest.raises(ValueError, match="line_mm >= 1.5"):
        generate(MorseParams(line_mm=1.0))


def test_sparse_coverage_raises() -> None:
    with pytest.raises(ValueError, match="outside"):
        generate(MorseParams(line_mm=40.0))


def test_tiny_sheet_raises() -> None:
    with pytest.raises(ValueError, match="too small"):
        generate(MorseParams(width_mm=16.0, height_mm=16.0))
