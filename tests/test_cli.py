import argparse
from pathlib import Path
from typing import Literal, get_args, get_type_hints

import pytest
from PIL import Image

from decor_plate.carbon import CarbonParams
from decor_plate.cli import Job, all_jobs, build_parser, main, variant_jobs
from decor_plate.patterns import PATTERNS
from decor_plate.render import save_gallery
from decor_plate.spec import Pattern


def _subparser(name: str) -> argparse.ArgumentParser:
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return sub.choices[name]


def test_carbon_writes_outputs_and_passes(tmp_path: Path) -> None:
    argv = ["carbon", "--out", str(tmp_path), "--dpi", "100", "--validate-dpi", "150", "--preview-width", "800"]
    assert main(argv) == 0
    names = sorted(p.name for p in tmp_path.iterdir())
    assert len(names) == 3
    assert any(n.endswith("-preview.png") for n in names)
    assert any(n.endswith(".svg") for n in names)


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
        argv += ["--dpi", "30", "--validate-dpi", "100", "--no-svg", "--no-preview"]
        code = main(argv)
        lines = capsys.readouterr().out.strip().splitlines()
        return [str(code), *lines[-2:]]

    serial = summary("1")
    assert serial[1].startswith("carbon") and serial[2].startswith("maze")
    assert summary("2") == serial
