from pathlib import Path

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from decor_plate.cli import all_jobs
from decor_plate.docsite import MAX_WIDTH, build, flag_args, main, stem

NAMES = ("maze", "camo")

LICENSES = """# Licensing

## Pattern families

| Family (subcommand) | Variants | Origin | Status | Contest use |
|---|---|---|---|---|
| `maze`, `voronoi` | square, hex / classic | Carved mazes (Pullen) | Original | Yes; see risk 11 |

## Risks worth knowing

1. **Risk.** See [constraints](constraints-reverse-engineering.md#tldr) and [code](LICENSE).
"""


def _source(root: Path) -> Path:
    root.mkdir()
    (root / "licenses.md").write_text(LICENSES)
    (root / "constraints-reverse-engineering.md").write_text("# Constraints\n\nSee [licenses](licenses.md).\n")
    (root / "transfer-2d-paper-print-onto-first-layer-of-3d-print.md").write_text(
        "# Print test\n\nSee [constraints](constraints-reverse-engineering.md).\n"
    )
    (root / "discovery.md").write_text("")
    (root / "theme/stylesheets").mkdir(parents=True)
    (root / "theme/stylesheets/extra.css").write_text("body {}\n")
    (root / "LICENSE").write_text("MIT License\n\nCopyright (c) 2026 Someone\n")
    return root


def _images(root: Path, stems: list[str], width: int = 40) -> Path:
    root.mkdir()
    for s in stems:
        Image.new("1", (width, width), 1).save(root / f"{s}.png")
    return root


def _stems() -> list[str]:
    return [stem(j) for j in all_jobs(NAMES, variants=True)]


def test_build_writes_gallery_pages_and_images(tmp_path: Path) -> None:
    images = _images(tmp_path / "img", _stems())
    docs = tmp_path / "docs"
    (docs / "stale").mkdir(parents=True)
    assert build(images, docs, names=NAMES, source=_source(tmp_path / "src")) == len(_stems())

    assert not (docs / "stale").exists()
    for page in ("index.md", "gallery/index.md", "licenses.md", "constraints.md", "print-test.md", "discovery.md", "license.md"):
        assert (docs / page).is_file()
    assert (docs / "stylesheets/extra.css").read_text() == "body {}\n"
    gallery = (docs / "gallery/index.md").read_text()
    assert gallery.index("(camo.md)") < gallery.index("(maze.md)")
    assert (docs / "gallery/.nav.yml").read_text().splitlines()[1:] == ["  - index.md", "  - camo.md", "  - maze.md"]
    for job in all_jobs(NAMES, variants=True):
        s = stem(job)
        assert (docs / "images" / f"{s}.png").is_file()
        page = (docs / "gallery" / f"{job.name}.md").read_text()
        assert f"](../images/{s}.png)" in page
        if job.options:
            assert f"`{s}` · `{flag_args(job.options)}`" in page
    assert "uv run decor-plate maze --grid " in (docs / "gallery/maze.md").read_text()
    index = (docs / "index.md").read_text()
    total = len(_stems())
    assert "{{" not in index
    assert f"{len(NAMES)} pattern families and {total - len(NAMES)} variants, {total} images in total." in index
    assert "uv sync\nuv run decor-plate camo\n" in index
    assert "uv run decor-plate camo --help\nuv run decor-plate all --variants --jobs 8\n" in index


def test_build_license_sections_and_link_rewrites(tmp_path: Path) -> None:
    images = _images(tmp_path / "img", _stems())
    docs = tmp_path / "docs"
    build(images, docs, names=NAMES, source=_source(tmp_path / "src"))

    maze = (docs / "gallery/maze.md").read_text()
    licence = maze[maze.index("## License") :]
    assert "[MIT License](../license.md)" in licence
    assert "Carved mazes (Pullen)" in licence
    assert "**Status:** Original" in licence
    assert "Yes; see risk 11" in licence
    camo = (docs / "gallery/camo.md").read_text()
    assert "no entry in the licensing table" in camo[camo.index("## License") :]
    assert "[Licensing and contest eligibility](../licenses.md)" in camo

    licenses = (docs / "licenses.md").read_text()
    assert "[constraints](constraints.md#tldr)" in licenses
    assert "[code](license.md)" in licenses
    assert "[licenses](licenses.md)" in (docs / "constraints.md").read_text()
    assert "[constraints](constraints.md)" in (docs / "print-test.md").read_text()
    assert "Copyright (c) 2026 Someone" in (docs / "license.md").read_text()


def test_build_fails_listing_missing_images(tmp_path: Path) -> None:
    stems = _stems()
    images = _images(tmp_path / "img", stems[2:])
    docs = tmp_path / "docs"
    with pytest.raises(FileNotFoundError, match=f"{stems[0]}, {stems[1]}$"):
        build(images, docs, names=NAMES, source=_source(tmp_path / "src"))
    assert not docs.exists()


def test_main_reports_missing_images(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    images = _images(tmp_path / "img", [])
    argv = ["--images", str(images), "--docs", str(tmp_path / "docs"), "--only", "maze"]
    assert main(argv + ["--source", str(_source(tmp_path / "src"))]) == 1
    assert "maze-hex" in capsys.readouterr().err


def test_wide_images_are_downscaled(tmp_path: Path) -> None:
    stems = [stem(j) for j in all_jobs(("maze",), variants=True)]
    images = _images(tmp_path / "img", stems, width=MAX_WIDTH + 300)
    info = PngInfo()
    info.add_itxt("Author", "Michał Sochoń")
    with Image.open(images / "maze.png") as im:
        im.load()
    im.save(images / "maze.png", pnginfo=info)
    docs = tmp_path / "docs"
    build(images, docs, names=("maze",), source=_source(tmp_path / "src"))
    with Image.open(docs / "images/maze.png") as im:
        assert im.size == (MAX_WIDTH, MAX_WIDTH)
        assert im.getextrema() == (3, 3)  # white maps to the top grey level
        assert im.text["Author"] == "Michał Sochoń"


def test_flag_args_follow_cli_naming() -> None:
    assert flag_args({"grid": "hex"}) == "--grid hex"
    assert flag_args({"show_symbols": False}) == "--no-show-symbols"
    assert flag_args({"show_symbols": True}) == "--show-symbols"


def test_full_build_rejects_stale_images(tmp_path: Path) -> None:
    from decor_plate.patterns import PATTERNS

    images = _images(tmp_path / "img", [stem(j) for j in all_jobs(tuple(PATTERNS), variants=True)])
    for name in ("carbon-plain.png", "gallery.png", "gallery-variants.png"):
        Image.new("1", (4, 4), 1).save(images / name)
    docs = tmp_path / "docs"
    with pytest.raises(ValueError, match="1 stale image") as exc:
        build(images, docs, source=_source(tmp_path / "src"))
    assert "carbon-plain.png" in str(exc.value) and "gallery" not in str(exc.value)
    assert not docs.exists()
