# voronoi

organic cells; black border network around white rounded convex cells

## Usage

```sh
uv run decor-plate voronoi
uv run decor-plate voronoi --style graded
uv run decor-plate voronoi --help
```

## Variants

The default options and 3 variants; each variant changes one option, as `decor-plate all --variants` renders them. Black is material, white is cut out.

<div class="grid cards" markdown>

-   [![voronoi](../images/voronoi.png){ loading=lazy }](../images/voronoi.png)

    `voronoi` · defaults

-   [![voronoi-graded](../images/voronoi-graded.png){ loading=lazy }](../images/voronoi-graded.png)

    `voronoi-graded` · `--style graded`

-   [![voronoi-delaunay](../images/voronoi-delaunay.png){ loading=lazy }](../images/voronoi-delaunay.png)

    `voronoi-delaunay` · `--style delaunay`

-   [![voronoi-crackle](../images/voronoi-crackle.png){ loading=lazy }](../images/voronoi-crackle.png)

    `voronoi-crackle` · `--style crackle`

</div>

## License

The `decor-plate` code is released under the [MIT License](../license.md); the licence places no
restriction on the patterns it generates.

- **Origin and sources:** Voronoi (1908) / Delaunay diagrams from random seeds
- **Status:** Original (maths in the public domain)
- **Contest use:** Yes

Risk numbers refer to [Risks worth knowing](../licenses.md#risks-worth-knowing) in [Licensing and contest eligibility](../licenses.md).
