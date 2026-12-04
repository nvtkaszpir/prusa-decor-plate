# spidron

spiralling 30-30-120 triangle nests (after Erdely): hexagonal, alternating nests, triangular, swirl

## Usage

```sh
uv run decor-plate spidron
uv run decor-plate spidron --tiling spidron_nest
uv run decor-plate spidron --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![spidron](../images/spidron.png){ loading=lazy }](../images/spidron.png)

    `spidron` · defaults

-   [![spidron-spidron_nest](../images/spidron-spidron_nest.png){ loading=lazy }](../images/spidron-spidron_nest.png)

    `spidron-spidron_nest` · `--tiling spidron_nest`

-   [![spidron-triangular_spidron](../images/spidron-triangular_spidron.png){ loading=lazy }](../images/spidron-triangular_spidron.png)

    `spidron-triangular_spidron` · `--tiling triangular_spidron`

-   [![spidron-swirl_offset](../images/spidron-swirl_offset.png){ loading=lazy }](../images/spidron-swirl_offset.png)

    `spidron-swirl_offset` · `--tiling swirl_offset`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Erdély's semispidron geometry (Bridges 2005, [Bridges Archive](https://archive.bridgesmathart.org/))
- **Status:** Geometry in the public domain; "Spidron" is a registered trademark (risk 14)
- **Contest use:** Yes; do not title the entry "Spidron"

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
