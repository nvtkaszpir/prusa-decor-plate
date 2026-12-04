# flowfield

evenly spaced streamlines of a noise flow field as white bands

## Usage

```sh
uv run decor-plate flowfield
uv run decor-plate flowfield --field vortex
uv run decor-plate flowfield --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![flowfield](../images/flowfield.png){ loading=lazy }](../images/flowfield.png)

    `flowfield` · defaults

-   [![flowfield-vortex](../images/flowfield-vortex.png){ loading=lazy }](../images/flowfield-vortex.png)

    `flowfield-vortex` · `--field vortex`

-   [![flowfield-dipole](../images/flowfield-dipole.png){ loading=lazy }](../images/flowfield-dipole.png)

    `flowfield-dipole` · `--field dipole`

-   [![flowfield-waves](../images/flowfield-waves.png){ loading=lazy }](../images/flowfield-waves.png)

    `flowfield-waves` · `--field waves`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Generic geometry and algorithms
- **Status:** Original
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
