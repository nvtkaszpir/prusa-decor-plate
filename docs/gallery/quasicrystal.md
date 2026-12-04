# quasicrystal

quasicrystal interference fields (5/7/8/12-fold) as blobs or dashed contours

## Usage

```sh
uv run decor-plate quasicrystal
uv run decor-plate quasicrystal --symmetry five
uv run decor-plate quasicrystal --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![quasicrystal](../images/quasicrystal.png){ loading=lazy }](../images/quasicrystal.png)

    `quasicrystal` · defaults

-   [![quasicrystal-five](../images/quasicrystal-five.png){ loading=lazy }](../images/quasicrystal-five.png)

    `quasicrystal-five` · `--symmetry five`

-   [![quasicrystal-eight](../images/quasicrystal-eight.png){ loading=lazy }](../images/quasicrystal-eight.png)

    `quasicrystal-eight` · `--symmetry eight`

-   [![quasicrystal-twelve](../images/quasicrystal-twelve.png){ loading=lazy }](../images/quasicrystal-twelve.png)

    `quasicrystal-twelve` · `--symmetry twelve`

-   [![quasicrystal-contours](../images/quasicrystal-contours.png){ loading=lazy }](../images/quasicrystal-contours.png)

    `quasicrystal-contours` · `--render contours`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Sums of plane waves (McAllister 2011, after Baez and Egan)
- **Status:** Original (maths in the public domain)
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
