# citymap

abstract city maps with black streets: grid, radial hubs, medieval, suburban, canal rings, Eixample chamfered grid, diagonal avenues, organic old town, highway cloverleafs, blocks with parks

## Usage

```sh
uv run decor-plate citymap
uv run decor-plate citymap --plan radial
uv run decor-plate citymap --help
```

## Variants

The default options and 9 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![citymap](../images/citymap.png){ loading=lazy }](../images/citymap.png)

    `citymap` · defaults

-   [![citymap-radial](../images/citymap-radial.png){ loading=lazy }](../images/citymap-radial.png)

    `citymap-radial` · `--plan radial`

-   [![citymap-medieval](../images/citymap-medieval.png){ loading=lazy }](../images/citymap-medieval.png)

    `citymap-medieval` · `--plan medieval`

-   [![citymap-suburban](../images/citymap-suburban.png){ loading=lazy }](../images/citymap-suburban.png)

    `citymap-suburban` · `--plan suburban`

-   [![citymap-canals](../images/citymap-canals.png){ loading=lazy }](../images/citymap-canals.png)

    `citymap-canals` · `--plan canals`

-   [![citymap-eixample](../images/citymap-eixample.png){ loading=lazy }](../images/citymap-eixample.png)

    `citymap-eixample` · `--plan eixample`

-   [![citymap-diagonal](../images/citymap-diagonal.png){ loading=lazy }](../images/citymap-diagonal.png)

    `citymap-diagonal` · `--plan diagonal`

-   [![citymap-organic](../images/citymap-organic.png){ loading=lazy }](../images/citymap-organic.png)

    `citymap-organic` · `--plan organic`

-   [![citymap-highway](../images/citymap-highway.png){ loading=lazy }](../images/citymap-highway.png)

    `citymap-highway` · `--plan highway`

-   [![citymap-blocks_parks](../images/citymap-blocks_parks.png){ loading=lazy }](../images/citymap-blocks_parks.png)

    `citymap-blocks_parks` · `--plan blocks_parks`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Generic street morphologies (Wikipedia "Eixample", "L'Enfant Plan", "Cloverleaf interchange"), no real city or map data traced
- **Status:** Original
- **Contest use:** Yes; do not trace a real city map

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
