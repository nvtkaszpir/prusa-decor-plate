# dither

picture or gradient dithered (Floyd-Steinberg, Atkinson, Bayer) into separate dots

## Usage

```sh
uv run decor-plate dither
uv run decor-plate dither --method bayer
uv run decor-plate dither --help
```

## Variants

The default options and 5 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![dither](../images/dither.png){ loading=lazy }](../images/dither.png)

    `dither` · defaults

-   [![dither-bayer](../images/dither-bayer.png){ loading=lazy }](../images/dither-bayer.png)

    `dither-bayer` · `--method bayer`

-   [![dither-atkinson](../images/dither-atkinson.png){ loading=lazy }](../images/dither-atkinson.png)

    `dither-atkinson` · `--method atkinson`

-   [![dither-linear](../images/dither-linear.png){ loading=lazy }](../images/dither-linear.png)

    `dither-linear` · `--gradient linear`

-   [![dither-spiral](../images/dither-spiral.png){ loading=lazy }](../images/dither-spiral.png)

    `dither-spiral` · `--gradient spiral`

-   [![dither-invert_tone](../images/dither-invert_tone.png){ loading=lazy }](../images/dither-invert_tone.png)

    `dither-invert_tone` · `--invert-tone`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Printing/halftoning techniques
- **Status:** Original
- **Contest use:** Yes; with `dither --image`, **only use a picture you own**

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
