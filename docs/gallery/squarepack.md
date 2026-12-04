# squarepack

square/triangle packings: random squares, Duijvestijn squared square, rotated, spiral, triangles

## Usage

```sh
uv run decor-plate squarepack
uv run decor-plate squarepack --packing squared_square
uv run decor-plate squarepack --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![squarepack](../images/squarepack.png){ loading=lazy }](../images/squarepack.png)

    `squarepack` · defaults

-   [![squarepack-squared_square](../images/squarepack-squared_square.png){ loading=lazy }](../images/squarepack-squared_square.png)

    `squarepack-squared_square` · `--packing squared_square`

-   [![squarepack-rotated_squares](../images/squarepack-rotated_squares.png){ loading=lazy }](../images/squarepack-rotated_squares.png)

    `squarepack-rotated_squares` · `--packing rotated_squares`

-   [![squarepack-spiral_squares](../images/squarepack-spiral_squares.png){ loading=lazy }](../images/squarepack-spiral_squares.png)

    `squarepack-spiral_squares` · `--packing spiral_squares`

-   [![squarepack-triangles](../images/squarepack-triangles.png){ loading=lazy }](../images/squarepack-triangles.png)

    `squarepack-triangles` · `--packing triangles`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Square packing; Duijvestijn's perfect squared square (1978); idea from [shimmers](https://dgtized.github.io/shimmers/) (idea only)
- **Status:** Public domain maths, Original implementation
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
