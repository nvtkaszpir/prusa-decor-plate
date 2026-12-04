# girih

girih tile strapwork (Lu & Steinhardt): periodic decagons, hexagon-bowtie, pentagon-rhombus, quasiperiodic decagon layouts

## Usage

```sh
uv run decor-plate girih
uv run decor-plate girih --layout hexagon_bowtie
uv run decor-plate girih --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![girih](../images/girih.png){ loading=lazy }](../images/girih.png)

    `girih` · defaults

-   [![girih-hexagon_bowtie](../images/girih-hexagon_bowtie.png){ loading=lazy }](../images/girih-hexagon_bowtie.png)

    `girih-hexagon_bowtie` · `--layout hexagon_bowtie`

-   [![girih-pentagon_rhombus](../images/girih-pentagon_rhombus.png){ loading=lazy }](../images/girih-pentagon_rhombus.png)

    `girih-pentagon_rhombus` · `--layout pentagon_rhombus`

-   [![girih-quasi_bowtie_hexagon](../images/girih-quasi_bowtie_hexagon.png){ loading=lazy }](../images/girih-quasi_bowtie_hexagon.png)

    `girih-quasi_bowtie_hexagon` · `--layout quasi_bowtie_hexagon`

-   [![girih-quasi_decagon](../images/girih-quasi_decagon.png){ loading=lazy }](../images/girih-quasi_decagon.png)

    `girih-quasi_decagon` · `--layout quasi_decagon`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Lu & Steinhardt's girih tiles (Science 2007); the two quasi layouts are inspired by, not reproductions of, the [Tilings Encyclopedia](https://tilings.math.uni-bielefeld.de/substitution/) Bowtie-Hexagon(-Decagon) substitutions
- **Status:** Public domain
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
