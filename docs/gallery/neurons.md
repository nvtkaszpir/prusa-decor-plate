# neurons

neurons and brain: neuron networks, layered pyramidal cortex, Purkinje fans, brain-fold labyrinth (gyri), tractography fibre bundles

## Usage

```sh
uv run decor-plate neurons
uv run decor-plate neurons --tissue pyramidal
uv run decor-plate neurons --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![neurons](../images/neurons.png){ loading=lazy }](../images/neurons.png)

    `neurons` · defaults

-   [![neurons-pyramidal](../images/neurons-pyramidal.png){ loading=lazy }](../images/neurons-pyramidal.png)

    `neurons-pyramidal` · `--tissue pyramidal`

-   [![neurons-purkinje](../images/neurons-purkinje.png){ loading=lazy }](../images/neurons-purkinje.png)

    `neurons-purkinje` · `--tissue purkinje`

-   [![neurons-gyri](../images/neurons-gyri.png){ loading=lazy }](../images/neurons-gyri.png)

    `neurons-gyri` · `--tissue gyri`

-   [![neurons-connectome](../images/neurons-connectome.png){ loading=lazy }](../images/neurons-connectome.png)

    `neurons-connectome` · `--tissue connectome`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Generic neuroscience references (neuron morphology, cortical folding)
- **Status:** Original
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
