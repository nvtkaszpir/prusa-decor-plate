# infill3d

3D slicer infills as layer slices: gyroid, cubic family, octet, TPMS, 3D honeycomb, lateral

## Usage

```sh
uv run decor-plate infill3d
uv run decor-plate infill3d --pattern cubic
uv run decor-plate infill3d --help
```

## Variants

The default options and 12 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![infill3d](../images/infill3d.png){ loading=lazy }](../images/infill3d.png)

    `infill3d` · defaults

-   [![infill3d-cubic](../images/infill3d-cubic.png){ loading=lazy }](../images/infill3d-cubic.png)

    `infill3d-cubic` · `--pattern cubic`

-   [![infill3d-adaptive_cubic](../images/infill3d-adaptive_cubic.png){ loading=lazy }](../images/infill3d-adaptive_cubic.png)

    `infill3d-adaptive_cubic` · `--pattern adaptive_cubic`

-   [![infill3d-support_cubic](../images/infill3d-support_cubic.png){ loading=lazy }](../images/infill3d-support_cubic.png)

    `infill3d-support_cubic` · `--pattern support_cubic`

-   [![infill3d-quarter_cubic](../images/infill3d-quarter_cubic.png){ loading=lazy }](../images/infill3d-quarter_cubic.png)

    `infill3d-quarter_cubic` · `--pattern quarter_cubic`

-   [![infill3d-octet](../images/infill3d-octet.png){ loading=lazy }](../images/infill3d-octet.png)

    `infill3d-octet` · `--pattern octet`

-   [![infill3d-cubic_subdivision](../images/infill3d-cubic_subdivision.png){ loading=lazy }](../images/infill3d-cubic_subdivision.png)

    `infill3d-cubic_subdivision` · `--pattern cubic_subdivision`

-   [![infill3d-cross_3d](../images/infill3d-cross_3d.png){ loading=lazy }](../images/infill3d-cross_3d.png)

    `infill3d-cross_3d` · `--pattern cross_3d`

-   [![infill3d-honeycomb_3d](../images/infill3d-honeycomb_3d.png){ loading=lazy }](../images/infill3d-honeycomb_3d.png)

    `infill3d-honeycomb_3d` · `--pattern honeycomb_3d`

-   [![infill3d-tpms_d](../images/infill3d-tpms_d.png){ loading=lazy }](../images/infill3d-tpms_d.png)

    `infill3d-tpms_d` · `--pattern tpms_d`

-   [![infill3d-tpms_fk](../images/infill3d-tpms_fk.png){ loading=lazy }](../images/infill3d-tpms_fk.png)

    `infill3d-tpms_fk` · `--pattern tpms_fk`

-   [![infill3d-lateral_lattice](../images/infill3d-lateral_lattice.png){ loading=lazy }](../images/infill3d-lateral_lattice.png)

    `infill3d-lateral_lattice` · `--pattern lateral_lattice`

-   [![infill3d-lateral_honeycomb](../images/infill3d-lateral_honeycomb.png){ loading=lazy }](../images/infill3d-lateral_honeycomb.png)

    `infill3d-lateral_honeycomb` · `--pattern lateral_honeycomb`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Infill geometries described by PrusaSlicer, OrcaSlicer and Cura
- **Status:** Original implementations of public geometric ideas (see risk 9)
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
