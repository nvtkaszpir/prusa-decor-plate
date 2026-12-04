# guilloche

spirograph rosettes (banknote engraving) as an overlapping black line lattice

## Usage

```sh
uv run decor-plate guilloche
uv run decor-plate guilloche --style epitrochoid
uv run decor-plate guilloche --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![guilloche](../images/guilloche.png){ loading=lazy }](../images/guilloche.png)

    `guilloche` · defaults

-   [![guilloche-epitrochoid](../images/guilloche-epitrochoid.png){ loading=lazy }](../images/guilloche-epitrochoid.png)

    `guilloche-epitrochoid` · `--style epitrochoid`

-   [![guilloche-wave](../images/guilloche-wave.png){ loading=lazy }](../images/guilloche-wave.png)

    `guilloche-wave` · `--style wave`

-   [![guilloche-border](../images/guilloche-border.png){ loading=lazy }](../images/guilloche-border.png)

    `guilloche-border` · `--style border`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Spirograph curves (hypotrochoids), engine turning
- **Status:** Public domain maths
- **Contest use:** Yes; do not imitate real banknote security patterns (risk 4)

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
