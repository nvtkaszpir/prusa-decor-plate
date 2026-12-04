# infill2d

2D slicer infills: rectilinear, zig-zag family, line, grid, triangles, tri-hexagon, stars, honeycomb, ...

## Usage

```sh
uv run decor-plate infill2d
uv run decor-plate infill2d --pattern rectilinear
uv run decor-plate infill2d --help
```

## Variants

The default options and 14 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![infill2d](../images/infill2d.png){ loading=lazy }](../images/infill2d.png)

    `infill2d` · defaults

-   [![infill2d-rectilinear](../images/infill2d-rectilinear.png){ loading=lazy }](../images/infill2d-rectilinear.png)

    `infill2d-rectilinear` · `--pattern rectilinear`

-   [![infill2d-aligned_rectilinear](../images/infill2d-aligned_rectilinear.png){ loading=lazy }](../images/infill2d-aligned_rectilinear.png)

    `infill2d-aligned_rectilinear` · `--pattern aligned_rectilinear`

-   [![infill2d-monotonic](../images/infill2d-monotonic.png){ loading=lazy }](../images/infill2d-monotonic.png)

    `infill2d-monotonic` · `--pattern monotonic`

-   [![infill2d-zig_zag](../images/infill2d-zig_zag.png){ loading=lazy }](../images/infill2d-zig_zag.png)

    `infill2d-zig_zag` · `--pattern zig_zag`

-   [![infill2d-cross_zag](../images/infill2d-cross_zag.png){ loading=lazy }](../images/infill2d-cross_zag.png)

    `infill2d-cross_zag` · `--pattern cross_zag`

-   [![infill2d-locked_zag](../images/infill2d-locked_zag.png){ loading=lazy }](../images/infill2d-locked_zag.png)

    `infill2d-locked_zag` · `--pattern locked_zag`

-   [![infill2d-line](../images/infill2d-line.png){ loading=lazy }](../images/infill2d-line.png)

    `infill2d-line` · `--pattern line`

-   [![infill2d-triangles](../images/infill2d-triangles.png){ loading=lazy }](../images/infill2d-triangles.png)

    `infill2d-triangles` · `--pattern triangles`

-   [![infill2d-tri_hexagon](../images/infill2d-tri_hexagon.png){ loading=lazy }](../images/infill2d-tri_hexagon.png)

    `infill2d-tri_hexagon` · `--pattern tri_hexagon`

-   [![infill2d-stars](../images/infill2d-stars.png){ loading=lazy }](../images/infill2d-stars.png)

    `infill2d-stars` · `--pattern stars`

-   [![infill2d-cross_hatch](../images/infill2d-cross_hatch.png){ loading=lazy }](../images/infill2d-cross_hatch.png)

    `infill2d-cross_hatch` · `--pattern cross_hatch`

-   [![infill2d-lattice_2d](../images/infill2d-lattice_2d.png){ loading=lazy }](../images/infill2d-lattice_2d.png)

    `infill2d-lattice_2d` · `--pattern lattice_2d`

-   [![infill2d-honeycomb](../images/infill2d-honeycomb.png){ loading=lazy }](../images/infill2d-honeycomb.png)

    `infill2d-honeycomb` · `--pattern honeycomb`

-   [![infill2d-cross](../images/infill2d-cross.png){ loading=lazy }](../images/infill2d-cross.png)

    `infill2d-cross` · `--pattern cross`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Infill geometries described by PrusaSlicer, OrcaSlicer and Cura
- **Status:** Original implementations of public geometric ideas (see risk 9)
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
