# concrete

concrete surfaces as packed white holes in black paste: polished (graded angular aggregate + air voids), exposed (tight rounded pebbles), aerated (power-law foam bubbles), cracked (aggregate with a dashed shrinkage-crack network)

## Usage

```sh
uv run decor-plate concrete
uv run decor-plate concrete --finish exposed
uv run decor-plate concrete --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![concrete](../images/concrete.png){ loading=lazy }](../images/concrete.png)

    `concrete` · defaults

-   [![concrete-exposed](../images/concrete-exposed.png){ loading=lazy }](../images/concrete-exposed.png)

    `concrete-exposed` · `--finish exposed`

-   [![concrete-aerated](../images/concrete-aerated.png){ loading=lazy }](../images/concrete-aerated.png)

    `concrete-aerated` · `--finish aerated`

-   [![concrete-cracked](../images/concrete-cracked.png){ loading=lazy }](../images/concrete-cracked.png)

    `concrete-cracked` · `--finish cracked`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Concrete surfaces from graded random packing (Fuller-like grading, power-law bubbles) and a Voronoi map-cracking network with midpoint-displacement meander
- **Status:** Original implementation
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
