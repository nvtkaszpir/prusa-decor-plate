# automata

cellular automata and turmites: rules 30/90/110, Life (soup, frozen board, classic zoo, glider guns), Brian's Brain, maze, Langton's ant, turmites

## Usage

```sh
uv run decor-plate automata
uv run decor-plate automata --rule rule90
uv run decor-plate automata --help
```

## Variants

The default options and 12 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![automata](../images/automata.png){ loading=lazy }](../images/automata.png)

    `automata` · defaults

-   [![automata-rule90](../images/automata-rule90.png){ loading=lazy }](../images/automata-rule90.png)

    `automata-rule90` · `--rule rule90`

-   [![automata-rule110](../images/automata-rule110.png){ loading=lazy }](../images/automata-rule110.png)

    `automata-rule110` · `--rule rule110`

-   [![automata-life](../images/automata-life.png){ loading=lazy }](../images/automata-life.png)

    `automata-life` · `--rule life`

-   [![automata-brain](../images/automata-brain.png){ loading=lazy }](../images/automata-brain.png)

    `automata-brain` · `--rule brain`

-   [![automata-maze_ca](../images/automata-maze_ca.png){ loading=lazy }](../images/automata-maze_ca.png)

    `automata-maze_ca` · `--rule maze_ca`

-   [![automata-langton](../images/automata-langton.png){ loading=lazy }](../images/automata-langton.png)

    `automata-langton` · `--rule langton`

-   [![automata-multi_ant](../images/automata-multi_ant.png){ loading=lazy }](../images/automata-multi_ant.png)

    `automata-multi_ant` · `--rule multi_ant`

-   [![automata-turmite_spiral](../images/automata-turmite_spiral.png){ loading=lazy }](../images/automata-turmite_spiral.png)

    `automata-turmite_spiral` · `--rule turmite_spiral`

-   [![automata-turmite_fibonacci](../images/automata-turmite_fibonacci.png){ loading=lazy }](../images/automata-turmite_fibonacci.png)

    `automata-turmite_fibonacci` · `--rule turmite_fibonacci`

-   [![automata-life_board](../images/automata-life_board.png){ loading=lazy }](../images/automata-life_board.png)

    `automata-life_board` · `--rule life_board`

-   [![automata-life_zoo](../images/automata-life_zoo.png){ loading=lazy }](../images/automata-life_zoo.png)

    `automata-life_zoo` · `--rule life_zoo`

-   [![automata-life_gun](../images/automata-life_gun.png){ loading=lazy }](../images/automata-life_gun.png)

    `automata-life_gun` · `--rule life_gun`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Wolfram elementary rules, Conway's Life and Life-like rules, Langton's ant and turmites; standard Game of Life objects (LifeWiki, Wikipedia)
- **Status:** Original (maths in the public domain)
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
