# jitterdots

round dots on square, hex, brick, diagonal or size-gradient lattices, each randomly displaced up to +-jitter (1.5 mm) in x and y

## Usage

```sh
uv run decor-plate jitterdots
uv run decor-plate jitterdots --lattice hex
uv run decor-plate jitterdots --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![jitterdots](../images/jitterdots.png){ loading=lazy }](../images/jitterdots.png)

    `jitterdots` · defaults

-   [![jitterdots-hex](../images/jitterdots-hex.png){ loading=lazy }](../images/jitterdots-hex.png)

    `jitterdots-hex` · `--lattice hex`

-   [![jitterdots-brick](../images/jitterdots-brick.png){ loading=lazy }](../images/jitterdots-brick.png)

    `jitterdots-brick` · `--lattice brick`

-   [![jitterdots-diagonal](../images/jitterdots-diagonal.png){ loading=lazy }](../images/jitterdots-diagonal.png)

    `jitterdots-diagonal` · `--lattice diagonal`

-   [![jitterdots-gradient](../images/jitterdots-gradient.png){ loading=lazy }](../images/jitterdots-gradient.png)

    `jitterdots-gradient` · `--lattice gradient`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Jittered stochastic sampling (Cook 1986; Wikipedia)
- **Status:** Original (maths in the public domain)
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
