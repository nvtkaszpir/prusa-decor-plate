# prusa-decor-plate

Disclaimer: Everything in here is generated using Anthropic Claude Opus 5.5

The contents are for educational purposes only, some patterns are still copyrighted, see [licenses.md](licenses.md)

Generator for black-and-white stencil patterns (a "carbon fiber" weave, a maze, organic Voronoi cells, tilings,
op-art and more) for the
[Prusa Decor Sheet contest](https://blog.prusa3d.com/the-decor-sheet-contest-choose-the-next-design-and-win-a-usd-500-voucher/).
Each pattern produces a production PNG, an SVG and a preview image, and is checked against the contest rules.

![gallery](out/gallery.png)

## Contest constraints (rules section 4.4)

- Exact footprint 254 x 251 mm (width x height), nothing past the edges.
- Solid, uncut 5 mm frame around the whole perimeter.
- Seamless repeating pattern covering the printable area.
- Every line/solid feature and every gap at least 1.5 mm wide.
- No floating islands: all material connects to the frame through solid bridges.

Every generator meets these rules with its default options, and refuses options that cannot meet them
(exit code 2 with a message naming the rule and a workable value).

## Colour mapping

Black = solid stencil material (including the frame); white = cut-out gaps.
`--invert` swaps the colours in every output.

## Usage

```sh
uv run decor-plate carbon --weave twill
uv run decor-plate maze --seed 7
uv run decor-plate voronoi --cell-mm 12
uv run decor-plate all            # every pattern with defaults, plus out/gallery.png
uv run decor-plate all --variants --jobs 8 --only maze,fractal  # also every choice variant, 8 in parallel
uv run decor-plate --help         # list the patterns
uv run decor-plate maze --help    # options of one pattern, with their defaults
python -m decor_plate carbon
```

Each pattern is a subcommand; `uv run decor-plate <pattern> --help` lists that pattern's own options
(derived from its parameters, with defaults). The sheet size, frame and minimum widths are fixed to the
contest values. Options common to every subcommand:

| Option | Default | Meaning |
| --- | --- | --- |
| `--out DIR` | `out` | Output directory |
| `--dpi` | `600` | Production PNG resolution |
| `--validate-dpi` | `300` | Resolution used for validation |
| `--invert` | off | Material white, gaps black |
| `--no-validate` / `--no-preview` / `--no-svg` | off | Skip a step |
| `--preview-width` | `2400` | Preview width (px) |

Exit codes: 0 success, 1 validation failed, 2 parameters cannot satisfy the rules.
`all` runs every pattern with its defaults, writes `out/gallery.png` and prints a `name  PASS/FAIL` summary;
it exits 1 if any pattern failed validation and 2 if any generator raised an error. Its own options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--variants` | off | Also run every non-default value of every choice option (one option at a time, others at defaults); writes `out/gallery-variants.png` (8 columns) besides `gallery.png` |
| `--only NAMES` | all | Comma-separated subset of patterns, e.g. `maze,fractal` |
| `--jobs N` | `1` | Generate patterns in N parallel processes; output and summary order stay the same |

A variant is written as `<pattern>-<value>` (e.g. `maze-<value>`), or `<pattern>-<option>-<value>` when two
options of the pattern share that value name.

## Outputs

- `out/<name>.png` - 1-bit PNG with DPI metadata (6000 x 5929 px at 600 dpi).
- `out/<name>.svg` - vector version, sized in mm.
- `out/<name>-preview.png` - presentation preview: satin-styled full sheet, black/white corner detail
  with a scale bar, and the effective parameters.
- `out/gallery.png` - (`all` only) grid of thumbnails of every pattern, captioned with its name.
- `out/gallery-variants.png` - (`all --variants` only) thumbnails of defaults and every variant, captioned with their stems.

`<name>` is the pattern name (`maze`, `voronoi`, ...), except for the weave, which is named `carbon-<weave>` (e.g. `carbon-plain`, `carbon-satin`).

## Pattern catalogue

Every pattern is cut from one solid sheet. Most are a "hole field": disjoint, simply connected white holes
with rounded corners, separated by at least 1.5 mm of material, so the remaining material is necessarily
one connected region with the frame. Patterns built from lines instead show why their lines cannot
enclose an island.

- **carbon** - carbon-fiber plain, twill, satin (5-harness), herringbone twill or 2x2 basket weave: a
  checker of tiles filled with parallel bars. Every bar ends on a perpendicular edge bar of its
  neighbour (or the frame), so all bars join one network.
- **maze** - perfect maze carved by a randomized depth-first search; white walls, black passages. The
  passages form a spanning tree of the cell lattice, tied to the frame through the entrance and exit.
- **voronoi** - organic Voronoi cells from Lloyd-relaxed random seeds. The black borders form one network;
  the white cells are disjoint rounded convex holes.
- **honeycomb** - hexagonal cells; disjoint convex holes in a black hex lattice.
- **penrose** - aperiodic Penrose P3 tiling of thick and thin rhombs; each rhomb is a disjoint convex hole.
- **herringbone** - parquet planks in a herringbone layout; the planks are disjoint rectangular holes.
- **halftone** - dots on a hexagonal screen, sized by a tone field (radial, linear, wave or ripple); the dots
  are disjoint circular holes.
- **truchet** - Smith quarter-circle tiles drawn as white arc bands. Unbridged Truchet arcs close into loops
  that enclose islands, so the bands are bridged at the tile edges, stencil-style.
- **islamic** - 8-point star strapwork derived from the 4.8.8 (octagon-square) tiling with Hankin's
  polygons-in-contact method; the straps form one connected lattice joined to the frame.
- **hilbert** - one continuous Hilbert space-filling path of material, anchored to the frame, so the whole
  pattern is a single connected stroke.
- **waves** - op-art lines running edge to edge, each anchored to both side frames.
- **topographic** - terrain contour lines as dashed white bands with black bridges, because closed contours
  would enclose islands.
- **cairo** - Cairo pentagonal tiling, as in Cairo street paving; each pentagon is a disjoint hole.
- **floret** - floret pentagonal tiling, six pentagons per flower; each pentagon is a disjoint hole.
- **rhombille** - tumbling blocks, a 3D cube illusion; the rhombs are disjoint holes, and one face per cube
  may be left solid as shading.
- **archimedean** - regular and semi-regular tilings (square 4.4.4.4, triangle, 3.6.3.6, 3.4.6.4, 4.8.8,
  truncated hexagonal 3.12.12, truncated trihexagonal 4.6.12, elongated triangular 3.3.3.4.4, snub square,
  snub hexagonal); every tile is a disjoint polygon hole.
- **trellis** - Moroccan lantern, quatrefoil and ogee wallpaper lattices; the curved cells are disjoint holes.
- **scales** - scallop fish scales or Japanese seigaiha waves; the seigaiha arcs are separate white bands
  inside black scale outlines, so the outlines stay one lattice.
- **bricks** - running, stack, Flemish, English and basketweave bonds; the bricks are disjoint holes and the
  mortar is the connected black network.
- **meander** - Greek key bands or grid; the key lines run continuously into the frame.
- **curves** - Peano, Gosper flowsnake or Moore space-filling curves; one path (or clipped pieces), each
  anchored to the frame.
- **celtic** - knotwork ribbon cut white, with black bridges at every under-crossing, like stencil knots;
  the bridges break every closed loop.
- **chainmail** - 4-in-1 rings as white bands, broken where they pass under a neighbour, so no ring encloses
  an island.
- **spiral** - an Archimedean or square spiral line, or concentric rings/squares joined by bridges.
- **guilloche** - spirograph rosettes, as in banknote engraving; the overlapping black lines cross each other
  into one lattice.
- **flowfield** - evenly spaced streamlines of a noise flow field as white bands kept apart by black.
- **circles** - random circle packing or Apollonian gaskets; the circles are disjoint holes.
- **sunburst** - radial rays from the centre, the corners or an offset point; the black spokes meet in a hub
  and the frame.
- **escher** - interlocking Escher-style tiles from deformed square or hexagon edges; disjoint tile holes.
- **reaction** - Gray-Scott reaction-diffusion (spots, stripes, coral), simulated vectorized; small black
  islands are removed afterwards.
- **growth** - a diffusion-limited aggregation tree or a differential-growth line, grown from the frame.
- **dither** - a picture or gradient dithered (Floyd-Steinberg, Atkinson, Bayer) into separate dots; use
  `--image photo.jpg` for a picture.
- **pentagonal** - other convex pentagonal tilings (prismatic, Reinhardt types 1-3, type 15); each pentagon
  is a disjoint hole.
- **fractal** - Sierpinski carpet, Sierpinski triangle or Vicsek fractal. The depth is capped so the smallest
  feature stays >= 1.5 mm, and holes are inset so touching corners keep material bridges.

Most patterns offer several styles; `uv run decor-plate <pattern> --help` lists them.

Not possible under the rules:

- checkerboard - squares meet only at corners, i.e. zero-width bridges;
- infinite-depth fractals - details shrink below 1.5 mm;
- unbridged closed rings or contours - they enclose black islands.

## Validation

The pattern is rasterized at `--validate-dpi` and checked for:

- Size: raster matches 254 x 251 mm.
- Frame: the 5 mm border is entirely material.
- Connectivity: 4-connected component labeling of the material yields a single component (no islands).
- Minimum feature / gap width: a morphological opening with a 1.5 mm disk, built from Euclidean
  distance transforms, must leave the material (and, for gaps, the inverted mask) unchanged.

The report prints one `[PASS]` / `[FAIL]` line per check.
