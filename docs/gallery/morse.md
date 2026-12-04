# morse

International Morse code of a custom text (default ORIGINAL PRUSA) in rows, boustrophedon, columns, a spiral or staggered rows

## Usage

```sh
uv run decor-plate morse
uv run decor-plate morse --layout boustrophedon
uv run decor-plate morse --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![morse](../images/morse.png){ loading=lazy }](../images/morse.png)

    `morse` · defaults

-   [![morse-boustrophedon](../images/morse-boustrophedon.png){ loading=lazy }](../images/morse-boustrophedon.png)

    `morse-boustrophedon` · `--layout boustrophedon`

-   [![morse-columns](../images/morse-columns.png){ loading=lazy }](../images/morse-columns.png)

    `morse-columns` · `--layout columns`

-   [![morse-spiral_rows](../images/morse-spiral_rows.png){ loading=lazy }](../images/morse-spiral_rows.png)

    `morse-spiral_rows` · `--layout spiral_rows`

-   [![morse-staggered](../images/morse-staggered.png){ loading=lazy }](../images/morse-staggered.png)

    `morse-staggered` · `--layout staggered`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** International Morse code (ITU-R M.1677-1, Wikipedia "Morse code")
- **Status:** Encoding in the public domain; the default text is a Prusa Research trademark/product name
- **Contest use:** Caution: encoded text (risk 16)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
