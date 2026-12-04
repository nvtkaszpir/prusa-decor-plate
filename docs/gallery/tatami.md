# tatami

tatami mat floors (no four mats meeting): running bond, herringbone, auspicious layouts, vertical strips, mixed half-mat courses

## Usage

```sh
uv run decor-plate tatami
uv run decor-plate tatami --layout running_bond
uv run decor-plate tatami --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![tatami](../images/tatami.png){ loading=lazy }](../images/tatami.png)

    `tatami` · defaults

-   [![tatami-running_bond](../images/tatami-running_bond.png){ loading=lazy }](../images/tatami-running_bond.png)

    `tatami-running_bond` · `--layout running_bond`

-   [![tatami-vertical_strips](../images/tatami-vertical_strips.png){ loading=lazy }](../images/tatami-vertical_strips.png)

    `tatami-vertical_strips` · `--layout vertical_strips`

-   [![tatami-herringbone_tatami](../images/tatami-herringbone_tatami.png){ loading=lazy }](../images/tatami-herringbone_tatami.png)

    `tatami-herringbone_tatami` · `--layout herringbone_tatami`

-   [![tatami-mixed_halfmats](../images/tatami-mixed_halfmats.png){ loading=lazy }](../images/tatami-mixed_halfmats.png)

    `tatami-mixed_halfmats` · `--layout mixed_halfmats`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Tatami floors (Erickson, Ruskey et al.; Ruskey & Woodcock, EJC 16 R126; Knuth, TAOCP 4 fascicle 1B; Wikipedia "Tatami")
- **Status:** Public domain
- **Contest use:** Yes; vortices left out (risk 14)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
