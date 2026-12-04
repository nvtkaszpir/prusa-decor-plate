# isohedral

isohedral (Heesch) tile types with curved edges: IH2, IH4, IH7, IH23, IH46, IH52

## Usage

```sh
uv run decor-plate isohedral
uv run decor-plate isohedral --ih-type ih2_hex_flipped
uv run decor-plate isohedral --help
```

## Variants

The default options and 5 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![isohedral](../images/isohedral.png){ loading=lazy }](../images/isohedral.png)

    `isohedral` · defaults

-   [![isohedral-ih2_hex_flipped](../images/isohedral-ih2_hex_flipped.png){ loading=lazy }](../images/isohedral-ih2_hex_flipped.png)

    `isohedral-ih2_hex_flipped` · `--ih-type ih2_hex_flipped`

-   [![isohedral-ih7_hex_three_fold](../images/isohedral-ih7_hex_three_fold.png){ loading=lazy }](../images/isohedral-ih7_hex_three_fold.png)

    `isohedral-ih7_hex_three_fold` · `--ih-type ih7_hex_three_fold`

-   [![isohedral-ih23_pent_half_turn](../images/isohedral-ih23_pent_half_turn.png){ loading=lazy }](../images/isohedral-ih23_pent_half_turn.png)

    `isohedral-ih23_pent_half_turn` · `--ih-type ih23_pent_half_turn`

-   [![isohedral-ih46_quad_half_turn](../images/isohedral-ih46_quad_half_turn.png){ loading=lazy }](../images/isohedral-ih46_quad_half_turn.png)

    `isohedral-ih46_quad_half_turn` · `--ih-type ih46_quad_half_turn`

-   [![isohedral-ih52_rect_two_flip](../images/isohedral-ih52_rect_two_flip.png){ loading=lazy }](../images/isohedral-ih52_rect_two_flip.png)

    `isohedral-ih52_rect_two_flip` · `--ih-type ih52_rect_two_flip`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Grünbaum–Shephard isohedral classification (tiled.art) with random edge curves
- **Status:** Original (maths in the public domain)
- **Contest use:** Yes; no Escher motif copied, do not call it "Escher" (risk 2)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
