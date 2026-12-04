# electronics

electronics drawings with or without symbols: schematic wire grid, PCB traces/vias/footprints, breadboard with jumpers and parts, logic gates

## Usage

```sh
uv run decor-plate electronics
uv run decor-plate electronics --style pcb
uv run decor-plate electronics --help
```

## Variants

The default options and 4 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![electronics](../images/electronics.png){ loading=lazy }](../images/electronics.png)

    `electronics` · defaults

-   [![electronics-pcb](../images/electronics-pcb.png){ loading=lazy }](../images/electronics-pcb.png)

    `electronics-pcb` · `--style pcb`

-   [![electronics-breadboard](../images/electronics-breadboard.png){ loading=lazy }](../images/electronics-breadboard.png)

    `electronics-breadboard` · `--style breadboard`

-   [![electronics-logic](../images/electronics-logic.png){ loading=lazy }](../images/electronics-logic.png)

    `electronics-logic` · `--style logic`

-   [![electronics-no-symbols](../images/electronics-no-symbols.png){ loading=lazy }](../images/electronics-no-symbols.png)

    `electronics-no-symbols` · `--no-symbols`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Generic IEC/ANSI schematic symbols, no text
- **Status:** Original (symbols are standard notation)
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
