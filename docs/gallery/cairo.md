# cairo

Cairo pentagonal tiling (Cairo street paving); disjoint pentagon holes

## Usage

```sh
uv run decor-plate cairo
uv run decor-plate cairo --shape equilateral
uv run decor-plate cairo --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![cairo](../images/cairo.png){ loading=lazy }](../images/cairo.png)

    `cairo` · defaults

-   [![cairo-equilateral](../images/cairo-equilateral.png){ loading=lazy }](../images/cairo-equilateral.png)

    `cairo-equilateral` · `--shape equilateral`

-   [![cairo-elongated](../images/cairo-elongated.png){ loading=lazy }](../images/cairo-elongated.png)

    `cairo-elongated` · `--shape elongated`

-   [![cairo-dual](../images/cairo-dual.png){ loading=lazy }](../images/cairo-dual.png)

    `cairo-dual` · `--shape dual`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Pentagonal tilings (Reinhardt 1918; Kershner 1968; Rice 1977; Mann–McLoud–Von Derau 2015)
- **Status:** Public domain (type 15 coordinates taken as geometry only from a [MathWorks blog post](https://blogs.mathworks.com/graphics/2015/08/19/type-15-convex-pentagon/), no code reused)
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
