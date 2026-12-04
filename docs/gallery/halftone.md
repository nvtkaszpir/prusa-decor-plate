# halftone

dots on a hex screen sized by a tone field; disjoint circular holes

## Usage

```sh
uv run decor-plate halftone
uv run decor-plate halftone --field radial
uv run decor-plate halftone --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![halftone](../images/halftone.png){ loading=lazy }](../images/halftone.png)

    `halftone` · defaults

-   [![halftone-radial](../images/halftone-radial.png){ loading=lazy }](../images/halftone-radial.png)

    `halftone-radial` · `--field radial`

-   [![halftone-linear](../images/halftone-linear.png){ loading=lazy }](../images/halftone-linear.png)

    `halftone-linear` · `--field linear`

-   [![halftone-wave](../images/halftone-wave.png){ loading=lazy }](../images/halftone-wave.png)

    `halftone-wave` · `--field wave`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Printing/halftoning techniques
- **Status:** Original
- **Contest use:** Yes; with `dither --image`, **only use a picture you own**

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
