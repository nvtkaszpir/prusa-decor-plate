# infillcurve

slicer curve infills: concentric (connected), Archimedean chords, octagram spiral, Hilbert curve

## Usage

```sh
uv run decor-plate infillcurve
uv run decor-plate infillcurve --pattern concentric
uv run decor-plate infillcurve --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![infillcurve](../images/infillcurve.png){ loading=lazy }](../images/infillcurve.png)

    `infillcurve` · defaults

-   [![infillcurve-concentric](../images/infillcurve-concentric.png){ loading=lazy }](../images/infillcurve-concentric.png)

    `infillcurve-concentric` · `--pattern concentric`

-   [![infillcurve-archimedean_chords](../images/infillcurve-archimedean_chords.png){ loading=lazy }](../images/infillcurve-archimedean_chords.png)

    `infillcurve-archimedean_chords` · `--pattern archimedean_chords`

-   [![infillcurve-hilbert_curve](../images/infillcurve-hilbert_curve.png){ loading=lazy }](../images/infillcurve-hilbert_curve.png)

    `infillcurve-hilbert_curve` · `--pattern hilbert_curve`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Infill geometries described by PrusaSlicer, OrcaSlicer and Cura
- **Status:** Original implementations of public geometric ideas (see risk 9)
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
