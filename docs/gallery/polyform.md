# polyform

polyform tilings: P and Y pentominoes, T-tetromino bricks, hexomino pairs, sphinx, V hexiamond, bee tetrahex, domino herringbone

## Usage

```sh
uv run decor-plate polyform
uv run decor-plate polyform --tiling pentomino_p
uv run decor-plate polyform --help
```

## Variants

The default options and 7 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![polyform](../images/polyform.png){ loading=lazy }](../images/polyform.png)

    `polyform` · defaults

-   [![polyform-pentomino_p](../images/polyform-pentomino_p.png){ loading=lazy }](../images/polyform-pentomino_p.png)

    `polyform-pentomino_p` · `--tiling pentomino_p`

-   [![polyform-tetromino_t_brick](../images/polyform-tetromino_t_brick.png){ loading=lazy }](../images/polyform-tetromino_t_brick.png)

    `polyform-tetromino_t_brick` · `--tiling tetromino_t_brick`

-   [![polyform-hexomino_mix](../images/polyform-hexomino_mix.png){ loading=lazy }](../images/polyform-hexomino_mix.png)

    `polyform-hexomino_mix` · `--tiling hexomino_mix`

-   [![polyform-sphinx_free](../images/polyform-sphinx_free.png){ loading=lazy }](../images/polyform-sphinx_free.png)

    `polyform-sphinx_free` · `--tiling sphinx_free`

-   [![polyform-polyiamond_v](../images/polyform-polyiamond_v.png){ loading=lazy }](../images/polyform-polyiamond_v.png)

    `polyform-polyiamond_v` · `--tiling polyiamond_v`

-   [![polyform-polyhex_bee](../images/polyform-polyhex_bee.png){ loading=lazy }](../images/polyform-polyhex_bee.png)

    `polyform-polyhex_bee` · `--tiling polyhex_bee`

-   [![polyform-domino_herring](../images/polyform-domino_herring.png){ loading=lazy }](../images/polyform-domino_herring.png)

    `polyform-domino_herring` · `--tiling domino_herring`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Single-polyform tilings ([The Poly Pages](http://www.recmath.com/PolyPages/PolyPages/Tiling.htm), Myers' polyform database)
- **Status:** Public domain
- **Contest use:** Yes; no quarter-turn pinwheels (risk 14)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
