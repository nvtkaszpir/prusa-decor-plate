# caustics

water caustics web (refraction + watershed): pool, ripples, sunlit, shallow

## Usage

```sh
uv run decor-plate caustics
uv run decor-plate caustics --style ripples
uv run decor-plate caustics --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![caustics](../images/caustics.png){ loading=lazy }](../images/caustics.png)

    `caustics` · defaults

-   [![caustics-ripples](../images/caustics-ripples.png){ loading=lazy }](../images/caustics-ripples.png)

    `caustics-ripples` · `--style ripples`

-   [![caustics-sunlit](../images/caustics-sunlit.png){ loading=lazy }](../images/caustics-sunlit.png)

    `caustics-sunlit` · `--style sunlit`

-   [![caustics-shallow](../images/caustics-shallow.png){ loading=lazy }](../images/caustics-shallow.png)

    `caustics-shallow` · `--style shallow`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Refraction caustics of a synthetic water surface (GPU Gems ch. 2)
- **Status:** Original
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
