# physarum

slime-mould transport networks (Jones 2010): network, foraging, food rings, dense mesh

## Usage

```sh
uv run decor-plate physarum
uv run decor-plate physarum --style foraging
uv run decor-plate physarum --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![physarum](../images/physarum.png){ loading=lazy }](../images/physarum.png)

    `physarum` · defaults

-   [![physarum-foraging](../images/physarum-foraging.png){ loading=lazy }](../images/physarum-foraging.png)

    `physarum-foraging` · `--style foraging`

-   [![physarum-ring_food](../images/physarum-ring_food.png){ loading=lazy }](../images/physarum-ring_food.png)

    `physarum-ring_food` · `--style ring_food`

-   [![physarum-dense_mesh](../images/physarum-dense_mesh.png){ loading=lazy }](../images/physarum-dense_mesh.png)

    `physarum-dense_mesh` · `--style dense_mesh`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Jones' Physarum agent model (Artificial Life 2010); [Generative Art Index](https://generative-art-index.vercel.app/algorithm)
- **Status:** Original
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
