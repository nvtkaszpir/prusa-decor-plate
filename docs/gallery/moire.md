# moire

moire superpositions: rotated gratings, offset rings, radial spokes, zone plate, wave beats

## Usage

```sh
uv run decor-plate moire
uv run decor-plate moire --effect circles_offset
uv run decor-plate moire --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![moire](../images/moire.png){ loading=lazy }](../images/moire.png)

    `moire` · defaults

-   [![moire-circles_offset](../images/moire-circles_offset.png){ loading=lazy }](../images/moire-circles_offset.png)

    `moire-circles_offset` · `--effect circles_offset`

-   [![moire-radial_lines](../images/moire-radial_lines.png){ loading=lazy }](../images/moire-radial_lines.png)

    `moire-radial_lines` · `--effect radial_lines`

-   [![moire-zone_plate](../images/moire-zone_plate.png){ loading=lazy }](../images/moire-zone_plate.png)

    `moire-zone_plate` · `--effect zone_plate`

-   [![moire-wave_beat](../images/moire-wave_beat.png){ loading=lazy }](../images/moire-wave_beat.png)

    `moire-wave_beat` · `--effect wave_beat`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Moiré of two gratings (Amidror), Fresnel zone plate
- **Status:** Public domain maths, Original implementation
- **Contest use:** Yes; ring/spoke effects are centred (risk 11)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
