import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal, get_args, get_type_hints

import pytest
from PIL import Image

from decor_plate.carbon import CarbonParams
from decor_plate.cli import Job, _export, all_jobs, build_parser, main, variant_jobs
from decor_plate.patterns import PATTERNS
from decor_plate.render import rasterize, save_gallery
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern


def _subparser(name: str) -> argparse.ArgumentParser:
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return sub.choices[name]


def test_carbon_writes_outputs_and_passes(tmp_path: Path) -> None:
    argv = ["carbon", "--out", str(tmp_path), "--dpi", "100", "--validate-dpi", "300", "--preview-width", "800"]
    assert main(argv) == 0
    names = sorted(p.name for p in tmp_path.iterdir())
    assert len(names) == 3
    assert any(n.endswith("-preview.png") for n in names)
    assert any(n.endswith(".svg") for n in names)


def _sheet(width_mm: float, height_mm: float, name: str) -> Pattern:
    """A full sheet with a grid of 10 mm square holes at a 20 mm pitch (valid on the contest sheet)."""
    rect = ((0.0, 0.0), (width_mm, 0.0), (width_mm, height_mm), (0.0, height_mm))
    holes = tuple(
        ((x, y), (x + 10.0, y), (x + 10.0, y + 10.0), (x, y + 10.0))
        for x in range(10, int(width_mm) - 20, 20)
        for y in range(10, int(height_mm) - 20, 20)
    )
    return Pattern(width_mm=width_mm, height_mm=height_mm, polygons=(rect,), name=name, holes=holes)


def _export_args(tmp_path: Path, *extra: str) -> argparse.Namespace:
    return build_parser().parse_args(["carbon", "--out", str(tmp_path), "--dpi", "30", "--no-preview", *extra])


def test_dimensions_checked_against_contest_sheet(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _export(_sheet(SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "good"), _export_args(tmp_path))
    assert not _export(_sheet(SHEET_WIDTH_MM, 241.0, "short"), _export_args(tmp_path))
    assert "[FAIL] dimensions" in capsys.readouterr().out


def test_failing_pattern_writes_no_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "short.png").write_bytes(b"stale")
    assert not _export(_sheet(SHEET_WIDTH_MM, 241.0, "short"), _export_args(tmp_path))
    assert not any(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "RESULT: FAIL" in out
    assert f"not written (FAIL): {tmp_path / 'short.png'}, {tmp_path / 'short.svg'}" in out


def test_invert_prints_note(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _export(_sheet(SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "inv"), _export_args(tmp_path, "--invert"))
    assert "note: --invert, material is WHITE in the files" in capsys.readouterr().out
    assert _export(_sheet(SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "plain"), _export_args(tmp_path))
    assert "WHITE" not in capsys.readouterr().out


def test_low_validate_dpi_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["carbon", "--validate-dpi", "299"])
    assert "--validate-dpi" in capsys.readouterr().err
    assert build_parser().parse_args(["carbon", "--validate-dpi", "600"]).validate_dpi == 600.0


def test_default_dpi_gives_exact_sheet_pixels() -> None:
    dpi = build_parser().parse_args(["carbon"]).dpi
    assert dpi == 635.0
    assert rasterize(_sheet(SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "exact"), dpi).shape == (6275, 6350)


@pytest.mark.parametrize("value", ["300", "300x", "x300", "10x300", "300x-1", "axb", "nanx300", "infx300"])
def test_bad_sheet_rejected(value: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["carbon", "--sheet", value])
    assert "--sheet" in capsys.readouterr().err


def test_sheet_sets_generated_and_validated_size(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert build_parser().parse_args(["carbon"]).sheet == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    argv = ["carbon", "--sheet", "300X320.5", "--out", str(tmp_path), "--dpi", "50", "--no-svg", "--no-preview"]
    assert main(argv) == 0
    assert "not the contest sheet" in capsys.readouterr().out
    with Image.open(tmp_path / "carbon-plain.png") as image:
        assert image.size == (round(300 / 25.4 * 50), round(320.5 / 25.4 * 50))
    # The dimension check expects the chosen sheet, so a contest-sized pattern fails against it.
    assert not _export(_sheet(SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "small"), _export_args(tmp_path, "--sheet", "300x300"))
    assert "[FAIL] dimensions" in capsys.readouterr().out


def test_maze_rejects_impossible_params(tmp_path: Path) -> None:
    assert main(["maze", "--out", str(tmp_path), "--passage-mm", "1.0"]) == 2
    assert not any(tmp_path.iterdir())


def test_options_derived_from_params() -> None:
    options = {opt: action for action in _subparser("carbon")._actions for opt in action.option_strings}
    assert list(options["--weave"].choices) == list(get_args(get_type_hints(CarbonParams)["weave"]))
    assert options["--stripes"].type is int
    assert "--width-mm" not in options
    assert "--min-gap-mm" not in options
    assert "--out" in options


def test_str_field_becomes_string_option() -> None:
    sub = _subparser("dither")
    assert sub.parse_args([]).image == ""
    assert sub.parse_args(["--image", "photo.jpg"]).image == "photo.jpg"


def test_every_pattern_has_subcommand() -> None:
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert set(PATTERNS) <= set(sub.choices)


def test_save_gallery_writes_png(tmp_path: Path) -> None:
    square = ((0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0))
    patterns = [
        Pattern(width_mm=20.0, height_mm=20.0, polygons=(square,), name="a"),
        Pattern(width_mm=20.0, height_mm=20.0, polygons=(square,), name="b"),
    ]
    path = tmp_path / "gallery.png"
    save_gallery(patterns, path, columns=4, thumb_px=100)
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.width > 200


def test_carbon_variants_one_per_non_default_weave() -> None:
    weaves = get_args(get_type_hints(CarbonParams)["weave"])
    jobs = variant_jobs("carbon", CarbonParams)
    expected = [f"carbon-{w}" for w in weaves if w != CarbonParams().weave]
    assert [j.stem for j in jobs if "weave" in j.options] == expected
    assert all(j.name == "carbon" and len(j.options) == 1 for j in jobs)


def test_shared_literal_value_uses_field_in_stem() -> None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Fake:
        a: Literal["x", "y"] = "x"
        b: Literal["y", "z"] = "z"
        width_mm: float = 254.0

    assert variant_jobs("fake", Fake) == [
        Job("fake-a-y", "fake", {"a": "y"}),
        Job("fake-b-y", "fake", {"b": "y"}),
    ]


def test_bool_fields_flip_once() -> None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Fake:
        on: bool = True
        off: bool = False
        width_mm: float = 254.0

    assert variant_jobs("fake", Fake) == [
        Job("fake-no-on", "fake", {"on": False}),
        Job("fake-off", "fake", {"off": True}),
    ]


@pytest.mark.skipif(not hasattr(os, "nice"), reason="no os.nice on this platform")
def test_all_runs_at_lowest_priority(tmp_path: Path) -> None:
    code = (
        "import os; from decor_plate.cli import main; "
        f"main(['all', '--only', 'maze', '--no-validate', '--no-svg', '--no-preview', '--dpi', '10', '--out', {str(tmp_path)!r}]); "
        "print('nice', os.nice(0))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.splitlines()[-1] == "nice 19"


def test_only_filters_in_registry_order() -> None:
    names = list(PATTERNS)[:3]
    args = build_parser().parse_args(["all", "--only", f"{names[2]},{names[0]}"])
    jobs = all_jobs(args.only, variants=False)
    assert [j.name for j in jobs] == [names[0], names[2]]
    assert all(j.stem is None and j.options == {} for j in jobs)


def test_only_rejects_unknown_name() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["all", "--only", "carbon,nope"])


def test_parallel_summary_matches_serial(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def summary(jobs: str) -> list[str]:
        argv = ["all", "--only", "carbon,maze", "--jobs", jobs, "--out", str(tmp_path / jobs)]
        argv += ["--dpi", "30", "--validate-dpi", "300", "--no-svg", "--no-preview"]
        code = main(argv)
        lines = capsys.readouterr().out.strip().splitlines()
        return [str(code), *lines[-2:]]

    serial = summary("1")
    assert serial[1].startswith("carbon") and serial[2].startswith("maze")
    assert summary("2") == serial


def _incremental(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *extra: str) -> str:
    monkeypatch.setattr("decor_plate.cli._lower_priority", lambda: None)
    argv = ["all", "--only", "maze", "--incremental", "--no-validate", "--no-svg", "--no-preview", "--out", str(tmp_path)]
    assert main([*argv, "--dpi", "10", *extra]) == 0
    return capsys.readouterr().out.splitlines()[-1]


def test_incremental_skips_unchanged_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _incremental(tmp_path, monkeypatch, capsys).split() == ["maze", "SKIP"]
    png = tmp_path / "maze.png"
    mtime = png.stat().st_mtime_ns
    assert _incremental(tmp_path, monkeypatch, capsys).split() == ["maze", "CACHED"]
    assert png.stat().st_mtime_ns == mtime
    # A changed option, or a missing output file, renders the job again.
    assert _incremental(tmp_path, monkeypatch, capsys, "--invert").split() == ["maze", "SKIP"]
    png.unlink()
    assert _incremental(tmp_path, monkeypatch, capsys, "--invert").split() == ["maze", "SKIP"]
    assert png.is_file()
    # So does another sheet size.
    assert _incremental(tmp_path, monkeypatch, capsys, "--invert", "--sheet", "300x300").split() == ["maze", "SKIP"]


def test_prune_removes_outputs_of_vanished_jobs(tmp_path: Path) -> None:
    from decor_plate.cli import _prune

    for name in ("keep.png", "gone.png", "gone.svg", "gone-preview.png", "other.png"):
        (tmp_path / name).write_bytes(b"")
    manifest = {"keep": "a", "gone": "b"}
    _prune(argparse.Namespace(out=tmp_path), manifest, {"keep"})
    assert manifest == {"keep": "a"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep.png", "other.png"]


def test_cache_key_covers_imported_modules_and_options() -> None:
    from decor_plate import cache

    files = {p.name for p in cache.closure("decor_plate.maze")}
    assert {"maze.py", "geometry.py", "spec.py"} <= files and "patterns.py" not in files
    settings = {"dpi": 100.0}
    key = cache.job_key("decor_plate.maze", {}, settings)
    assert key == cache.job_key("decor_plate.maze", {}, settings)
    assert key != cache.job_key("decor_plate.maze", {"grid": "hex"}, settings)
    assert key != cache.job_key("decor_plate.maze", {}, {"dpi": 200.0})
    assert key != cache.job_key("decor_plate.voronoi", {}, settings)


def test_cache_closures_are_per_family() -> None:
    from decor_plate import cache

    maze = {p.name for p in cache.closure("decor_plate.maze")}
    assert "voronoi.py" not in maze  # editing another family leaves this key alone
    assert "fieldholes.py" in {p.name for p in cache.closure("decor_plate.quasicrystal")}  # shared helpers count
    shared = {p.name for m in cache.RENDER_MODULES for p in cache.closure(m)}
    assert {"render.py", "validate.py", "spec.py"} <= shared and "cli.py" not in shared
