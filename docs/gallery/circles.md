# circles

random circle packing or Apollonian gaskets; disjoint circular holes

## Usage

```sh
uv run decor-plate circles
uv run decor-plate circles --style apollonian
uv run decor-plate circles --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![circles](../images/circles.png){ loading=lazy }](../images/circles.png)

    `circles` · defaults

-   [![circles-apollonian](../images/circles-apollonian.png){ loading=lazy }](../images/circles-apollonian.png)

    `circles-apollonian` · `--style apollonian`

-   [![circles-poisson](../images/circles-poisson.png){ loading=lazy }](../images/circles-poisson.png)

    `circles-poisson` · `--style poisson`

-   [![circles-bubbles](../images/circles-bubbles.png){ loading=lazy }](../images/circles-bubbles.png)

    `circles-bubbles` · `--style bubbles`

-   [![circles-concentric](../images/circles-concentric.png){ loading=lazy }](../images/circles-concentric.png)

    `circles-concentric` · `--style concentric`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Generic geometry and algorithms
- **Status:** Original
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
