# mirrorcurve

mirror curves (Jablan): closed curves bouncing between grid mirrors, cut white with black bridges at under-crossings

## Usage

```sh
uv run decor-plate mirrorcurve
uv run decor-plate mirrorcurve --mirrors none
uv run decor-plate mirrorcurve --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![mirrorcurve](../images/mirrorcurve.png){ loading=lazy }](../images/mirrorcurve.png)

    `mirrorcurve` · defaults

-   [![mirrorcurve-none](../images/mirrorcurve-none.png){ loading=lazy }](../images/mirrorcurve-none.png)

    `mirrorcurve-none` · `--mirrors none`

-   [![mirrorcurve-border](../images/mirrorcurve-border.png){ loading=lazy }](../images/mirrorcurve-border.png)

    `mirrorcurve-border` · `--mirrors border`

-   [![mirrorcurve-checker](../images/mirrorcurve-checker.png){ loading=lazy }](../images/mirrorcurve-checker.png)

    `mirrorcurve-checker` · `--mirrors checker`

-   [![mirrorcurve-ring](../images/mirrorcurve-ring.png){ loading=lazy }](../images/mirrorcurve-ring.png)

    `mirrorcurve-ring` · `--mirrors ring`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Jablan, ["Mirror Curves"](https://archive.bridgesmathart.org/2001/bridges2001-233.html) (Bridges 2001), VisMath; Gerdes, *Geometry from Africa* (general construction only, no specific lusona drawing copied)
- **Status:** Public domain maths
- **Contest use:** Yes; review random seeds for plus-shaped outlines (risk 8)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
