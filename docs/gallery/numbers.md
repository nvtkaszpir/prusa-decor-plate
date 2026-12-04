# numbers

number patterns: Ulam and Sacks prime spirals, sunflower phyllotaxis, Ford circles, Pascal mod n

## Usage

```sh
uv run decor-plate numbers
uv run decor-plate numbers --plot ulam
uv run decor-plate numbers --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![numbers](../images/numbers.png){ loading=lazy }](../images/numbers.png)

    `numbers` · defaults

-   [![numbers-ulam](../images/numbers-ulam.png){ loading=lazy }](../images/numbers-ulam.png)

    `numbers-ulam` · `--plot ulam`

-   [![numbers-sacks](../images/numbers-sacks.png){ loading=lazy }](../images/numbers-sacks.png)

    `numbers-sacks` · `--plot sacks`

-   [![numbers-ford_circles](../images/numbers-ford_circles.png){ loading=lazy }](../images/numbers-ford_circles.png)

    `numbers-ford_circles` · `--plot ford_circles`

-   [![numbers-pascal_mod](../images/numbers-pascal_mod.png){ loading=lazy }](../images/numbers-pascal_mod.png)

    `numbers-pascal_mod` · `--plot pascal_mod`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Ulam (1963) and Sacks (1994) spirals, Vogel's sunflower, Ford circles, Pascal's triangle
- **Status:** Public domain maths, Original implementation
- **Contest use:** Yes; the spirals are centred compositions (risk 11)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
