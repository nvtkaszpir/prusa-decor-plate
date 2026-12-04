# circuit

printed-circuit-board look: random traces, buses, radial fan-out, chips with pins

## Usage

```sh
uv run decor-plate circuit
uv run decor-plate circuit --style bus
uv run decor-plate circuit --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![circuit](../images/circuit.png){ loading=lazy }](../images/circuit.png)

    `circuit` · defaults

-   [![circuit-bus](../images/circuit-bus.png){ loading=lazy }](../images/circuit-bus.png)

    `circuit-bus` · `--style bus`

-   [![circuit-radial](../images/circuit-radial.png){ loading=lazy }](../images/circuit-radial.png)

    `circuit-radial` · `--style radial`

-   [![circuit-chip](../images/circuit-chip.png){ loading=lazy }](../images/circuit-chip.png)

    `circuit-chip` · `--style chip`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Generic PCB routing look
- **Status:** Original
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
