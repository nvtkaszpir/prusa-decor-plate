# labyrinth

unicursal labyrinths: Cretan 7-circuit, Chartres 11-circuit, Roman, Baltic

## Usage

```sh
uv run decor-plate labyrinth
uv run decor-plate labyrinth --kind cretan
uv run decor-plate labyrinth --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![labyrinth](../images/labyrinth.png){ loading=lazy }](../images/labyrinth.png)

    `labyrinth` · defaults

-   [![labyrinth-cretan](../images/labyrinth-cretan.png){ loading=lazy }](../images/labyrinth-cretan.png)

    `labyrinth-cretan` · `--kind cretan`

-   [![labyrinth-roman](../images/labyrinth-roman.png){ loading=lazy }](../images/labyrinth-roman.png)

    `labyrinth-roman` · `--kind roman`

-   [![labyrinth-baltic](../images/labyrinth-baltic.png){ loading=lazy }](../images/labyrinth-baltic.png)

    `labyrinth-baltic` · `--kind baltic`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Classical and medieval unicursal labyrinths (Hébert's notation, Caerdroia 2004)
- **Status:** Public domain
- **Contest use:** Yes, tiled; `--repeat 1` is one centred motif (risk 11)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
