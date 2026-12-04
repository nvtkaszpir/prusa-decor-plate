# penrose

aperiodic tilings: Penrose P3 rhombs, P2 kites/darts, Robinson triangles, Ammann-Beenker

## Usage

```sh
uv run decor-plate penrose
uv run decor-plate penrose --tiling kite_dart
uv run decor-plate penrose --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![penrose](../images/penrose.png){ loading=lazy }](../images/penrose.png)

    `penrose` · defaults

-   [![penrose-kite_dart](../images/penrose-kite_dart.png){ loading=lazy }](../images/penrose-kite_dart.png)

    `penrose-kite_dart` · `--tiling kite_dart`

-   [![penrose-robinson](../images/penrose-robinson.png){ loading=lazy }](../images/penrose-robinson.png)

    `penrose-robinson` · `--tiling robinson`

-   [![penrose-ammann_beenker](../images/penrose-ammann_beenker.png){ loading=lazy }](../images/penrose-ammann_beenker.png)

    `penrose-ammann_beenker` · `--tiling ammann_beenker`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Roger Penrose (1974); Ammann–Beenker tiling
- **Status:** Patent expired, **but see risk 1**
- **Contest use:** **Avoid** rhombs, kite_dart, robinson; ammann_beenker lower risk

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
