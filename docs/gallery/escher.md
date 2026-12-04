# escher

interlocking Escher-style tiles from deformed square/hex edges; disjoint tile holes

## Usage

```sh
uv run decor-plate escher
uv run decor-plate escher --lattice square
uv run decor-plate escher --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![escher](../images/escher.png){ loading=lazy }](../images/escher.png)

    `escher` · defaults

-   [![escher-square](../images/escher-square.png){ loading=lazy }](../images/escher-square.png)

    `escher-square` · `--lattice square`

-   [![escher-triangle](../images/escher-triangle.png){ loading=lazy }](../images/escher-triangle.png)

    `escher-triangle` · `--lattice triangle`

-   [![escher-glide](../images/escher-glide.png){ loading=lazy }](../images/escher-glide.png)

    `escher-glide` · `--lattice glide`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Heesch tile types with random edge curves
- **Status:** Original (method in the public domain)
- **Contest use:** Yes; do not call it "Escher" (risk 2)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
