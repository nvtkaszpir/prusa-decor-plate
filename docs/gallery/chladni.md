# chladni

Chladni plate nodal lines: square modes, circular Bessel mode, tiled plates

## Usage

```sh
uv run decor-plate chladni
uv run decor-plate chladni --mode square_4_7
uv run decor-plate chladni --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![chladni](../images/chladni.png){ loading=lazy }](../images/chladni.png)

    `chladni` · defaults

-   [![chladni-square_4_7](../images/chladni-square_4_7.png){ loading=lazy }](../images/chladni-square_4_7.png)

    `chladni-square_4_7` · `--mode square_4_7`

-   [![chladni-square_2_9](../images/chladni-square_2_9.png){ loading=lazy }](../images/chladni-square_2_9.png)

    `chladni-square_2_9` · `--mode square_2_9`

-   [![chladni-circular](../images/chladni-circular.png){ loading=lazy }](../images/chladni-circular.png)

    `chladni-circular` · `--mode circular`

-   [![chladni-tiled](../images/chladni-tiled.png){ loading=lazy }](../images/chladni-tiled.png)

    `chladni-tiled` · `--mode tiled`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Chladni figures (1787), closed-form nodal-line approximations (Bourke)
- **Status:** Public domain
- **Contest use:** Yes; auto-tiled by default, one plate filling the sheet is centred (risk 11)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
