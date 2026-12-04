# pentagonal

other convex pentagonal tilings: prismatic, Reinhardt types 1-3, type 15; disjoint pentagon holes

## Usage

```sh
uv run decor-plate pentagonal
uv run decor-plate pentagonal --kind prismatic
uv run decor-plate pentagonal --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![pentagonal](../images/pentagonal.png){ loading=lazy }](../images/pentagonal.png)

    `pentagonal` · defaults

-   [![pentagonal-prismatic](../images/pentagonal-prismatic.png){ loading=lazy }](../images/pentagonal-prismatic.png)

    `pentagonal-prismatic` · `--kind prismatic`

-   [![pentagonal-type1](../images/pentagonal-type1.png){ loading=lazy }](../images/pentagonal-type1.png)

    `pentagonal-type1` · `--kind type1`

-   [![pentagonal-type2](../images/pentagonal-type2.png){ loading=lazy }](../images/pentagonal-type2.png)

    `pentagonal-type2` · `--kind type2`

-   [![pentagonal-type3](../images/pentagonal-type3.png){ loading=lazy }](../images/pentagonal-type3.png)

    `pentagonal-type3` · `--kind type3`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Pentagonal tilings (Reinhardt 1918; Kershner 1968; Rice 1977; Mann–McLoud–Von Derau 2015)
- **Status:** Public domain (type 15 coordinates taken as geometry only from a [MathWorks blog post](https://blogs.mathworks.com/graphics/2015/08/19/type-15-convex-pentagon/), no code reused)
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
