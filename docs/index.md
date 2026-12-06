# Prusa Decor Sheet pattern generator

!!! warning "AI generated"

    Everything in here is generated using Anthropic Claude Opus 5.5 or Fable 5.2,
    and the only content that was not generated is `discovery.md` :D

`decor-plate` generates black-and-white stencil patterns (weaves, mazes, tilings, fractals, op-art and more)
for the [Prusa Decor Sheet contest](https://blog.prusa3d.com/the-decor-sheet-contest-choose-the-next-design-and-win-a-usd-500-voucher/), and checks every result against the contest rules.

## Contest rules in short

- The sheet footprint is exactly 254 x 251 mm (width x height).
- A solid, uncut 5 mm frame runs around the whole perimeter.
- Every line or solid feature and every gap is at least 1.5 mm wide.
- All material is one connected region tied to the frame: no floating islands.
- The design is a repeating, all-over pattern, not a single centred illustration.

In every image, **black is stencil material** (including the frame) and **white is cut out**.
[Constraints](constraints.md) explains where these rules come from.

## Contents

- [Gallery](gallery/index.md): 123 pattern families and 585 variants, 708 images in total.
- [Constraints](constraints.md): why the contest rules are what they are.
- [Print test](print-test.md): testing a pattern on the bottom of a 3D print with an office printer.
- [Licenses](licenses.md): origin and contest eligibility of every pattern family.
- [License](license.md): the MIT License of the code.

## Usage

```sh
uv sync
uv run decor-plate agate
uv run decor-plate agate --stone malachite
uv run decor-plate agate --help
uv run decor-plate all --variants --jobs 8
```

Each run writes a production PNG, an SVG and a preview image to `out/` and prints the rule checks.
Every pattern option is a flag (`--field-name value`; on/off options as `--x` / `--no-x`).
The gallery images are 100 dpi renders; generate full-resolution files with the CLI.
