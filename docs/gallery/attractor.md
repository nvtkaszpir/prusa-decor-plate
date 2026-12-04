# attractor

strange-attractor density (Clifford, de Jong, Svensson, Bedhead, Hopalong) and fractal flames (sinusoidal, swirl, horseshoe, spherical/julia) as tiled hex-lattice stipple

## Usage

```sh
uv run decor-plate attractor
uv run decor-plate attractor --system de_jong
uv run decor-plate attractor --help
```

## Variants

The default options and 9 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![attractor](../images/attractor.png){ loading=lazy }](../images/attractor.png)

    `attractor` · defaults

-   [![attractor-de_jong](../images/attractor-de_jong.png){ loading=lazy }](../images/attractor-de_jong.png)

    `attractor-de_jong` · `--system de_jong`

-   [![attractor-de_jong_swapped](../images/attractor-de_jong_swapped.png){ loading=lazy }](../images/attractor-de_jong_swapped.png)

    `attractor-de_jong_swapped` · `--system de_jong_swapped`

-   [![attractor-svensson](../images/attractor-svensson.png){ loading=lazy }](../images/attractor-svensson.png)

    `attractor-svensson` · `--system svensson`

-   [![attractor-bedhead](../images/attractor-bedhead.png){ loading=lazy }](../images/attractor-bedhead.png)

    `attractor-bedhead` · `--system bedhead`

-   [![attractor-hopalong](../images/attractor-hopalong.png){ loading=lazy }](../images/attractor-hopalong.png)

    `attractor-hopalong` · `--system hopalong`

-   [![attractor-flame_sinusoidal](../images/attractor-flame_sinusoidal.png){ loading=lazy }](../images/attractor-flame_sinusoidal.png)

    `attractor-flame_sinusoidal` · `--system flame_sinusoidal`

-   [![attractor-flame_swirl](../images/attractor-flame_swirl.png){ loading=lazy }](../images/attractor-flame_swirl.png)

    `attractor-flame_swirl` · `--system flame_swirl`

-   [![attractor-flame_horseshoe](../images/attractor-flame_horseshoe.png){ loading=lazy }](../images/attractor-flame_horseshoe.png)

    `attractor-flame_horseshoe` · `--system flame_horseshoe`

-   [![attractor-flame_spherical_julia](../images/attractor-flame_spherical_julia.png){ loading=lazy }](../images/attractor-flame_spherical_julia.png)

    `attractor-flame_spherical_julia` · `--system flame_spherical_julia`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Published 2D chaotic maps rendered as density (after Bourke); `de_jong_swapped` is a variation, not a published map; flames after Draves & Reckase, ["The Fractal Flame Algorithm"](https://flam3.com/flame_draves.pdf) (algorithm only, no GPL flam3 code); [Generative Art Index](https://generative-art-index.vercel.app/algorithm)
- **Status:** Original (maths in the public domain)
- **Contest use:** Yes; pinwheel-like flames left out (risk 14)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
