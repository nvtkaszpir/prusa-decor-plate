# quadtree

recursive subdivision: noise quadtree, Mondrian-like grid, golden spiral tiles, k-d splits, circle leaves

## Usage

```sh
uv run decor-plate quadtree
uv run decor-plate quadtree --split quad
uv run decor-plate quadtree --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![quadtree](../images/quadtree.png){ loading=lazy }](../images/quadtree.png)

    `quadtree` · defaults

-   [![quadtree-quad](../images/quadtree-quad.png){ loading=lazy }](../images/quadtree-quad.png)

    `quadtree-quad` · `--split quad`

-   [![quadtree-golden](../images/quadtree-golden.png){ loading=lazy }](../images/quadtree-golden.png)

    `quadtree-golden` · `--split golden`

-   [![quadtree-kd_random](../images/quadtree-kd_random.png){ loading=lazy }](../images/quadtree-kd_random.png)

    `quadtree-kd_random` · `--split kd_random`

-   [![quadtree-circle_quad](../images/quadtree-circle_quad.png){ loading=lazy }](../images/quadtree-circle_quad.png)

    `quadtree-circle_quad` · `--split circle_quad`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Recursive subdivision ([Generative Art Index](https://generative-art-index.vercel.app/algorithm)); Finkel & Bentley (1974)
- **Status:** Original
- **Contest use:** Yes; do not replicate a specific Mondrian painting (risk 3)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
