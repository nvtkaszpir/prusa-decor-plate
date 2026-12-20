# prusa-decor-plate

!!! warning "AI generated"

    Everything in here is generated using Anthropic Claude Opus 5.5 or Fable 5.2,
    and the only content that was not generated is `discovery.md` :D

See [https://nvtkaszpir.github.io/prusa-decor-plate/](https://nvtkaszpir.github.io/prusa-decor-plate/) as standalone GitHub page,
generated from this repo.

The contents are for educational purposes only, some patterns are still copyrighted, see [licenses.md](licenses.md).
The code is released under the MIT License ([LICENSE](LICENSE)); it covers the code only, not the generated
images. [licenses.md](licenses.md) records the origin and contest eligibility of every pattern family and the
third-party code notices. [constraints-reverse-engineering.md](constraints-reverse-engineering.md) explains how the
contest constraints were derived.
[transfer-2d-paper-print-onto-first-layer-of-3d-print.md](transfer-2d-paper-print-onto-first-layer-of-3d-print.md)
describes how to test a pattern on the bottom of a 3D print using an office printer.

Generator for black-and-white stencil patterns (a "carbon fiber" weave, a maze, organic Voronoi cells, tilings,
op-art and more) for the
[Prusa Decor Sheet contest](https://blog.prusa3d.com/the-decor-sheet-contest-choose-the-next-design-and-win-a-usd-500-voucher/).
Each pattern produces a production PNG, an SVG and a preview image, and is checked against the contest rules.

[![gallery](./gallery.png)](https://nvtkaszpir.github.io/prusa-decor-plate/)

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
uv run decor-plate all            # every pattern with defaults, plus out/gallery.png (runs at nice 19)
uv run decor-plate all --variants --jobs 8 --only maze,fractal  # also every choice variant, 8 in parallel
uv run decor-plate all --sheet 300x300 --out out/300x300  # every pattern for a bigger 300 x 300 mm plate
uv run decor-plate --help         # list the patterns
uv run decor-plate maze --help    # options of one pattern, with their defaults
python -m decor_plate carbon
```

Each pattern is a subcommand; `uv run decor-plate <pattern> --help` lists that pattern's own options
(derived from its parameters, with defaults). The frame and minimum widths are fixed to the contest values;
the sheet size defaults to the contest sheet and can be changed with `--sheet`. Options common to every subcommand:

| Option | Default | Meaning |
| --- | --- | --- |
| `--out DIR` | `out` | Output directory |
| `--sheet WxH` | `254x251` | Sheet size in mm (width x height), e.g. `--sheet 300x300` for a bigger plate; each side must exceed twice the 5 mm frame. Patterns are generated for and validated against this size; any other size than the contest sheet prints `note: --sheet ... not the contest sheet` |
| `--dpi` | `635` | Production PNG resolution (25 px/mm: the sheet is exactly 6350 x 6275 px, the frame 125 px) |
| `--validate-dpi` | `300` | Resolution used for the raster checks; values below 300 are rejected |
| `--invert` | off | Material white, gaps black (the report then prints `note: --invert, material is WHITE in the files`) |
| `--no-validate` / `--no-preview` / `--no-svg` | off | Skip a step |
| `--preview-width` | `2400` | Preview width (px) |

Every pattern is validated (raster checks at `--validate-dpi` against the `--sheet` size, 254 x 251 mm by default, plus exact
vector checks of the geometry) before anything is written: a pattern that fails gets no PNG, SVG or preview, the
report lists the files not written, and stale outputs of the same name are removed.

Exit codes: 0 success, 1 validation failed, 2 parameters cannot satisfy the rules.
`all` runs every pattern with its defaults, writes `out/gallery.png` and prints a `name  PASS/FAIL` summary;
it exits 1 if any pattern failed validation and 2 if any generator raised an error. It lowers itself (and its
worker processes) to the lowest CPU priority (nice 19) so a batch render never hogs the machine. Its own options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--variants` | off | Also run every non-default value of every choice option, and every bool option flipped (one option at a time, others at defaults); writes `out/gallery-variants.png` (8 columns) besides `gallery.png` |
| `--only NAMES` | all | Comma-separated subset of patterns, e.g. `maze,fractal` |
| `--jobs N` | `1` | Generate patterns in N parallel processes; output and summary order stay the same |
| `--incremental` | off | Skip jobs whose output files exist and whose inputs are unchanged (reported as `CACHED`). Each job's checksum covers its generator module and every `decor_plate` module it imports, the rendering code, its options, the output options and the numpy/scipy/shapely/pillow/contourpy versions; checksums are kept in `<out>/.decor-plate-cache.json`, saved after every job so an interrupted run resumes. A full `--variants` run also deletes outputs of variants that no longer exist. Galleries are only written when nothing was skipped |

A variant is written as `<pattern>-<value>` (e.g. `maze-<value>`), or `<pattern>-<option>-<value>` when two
options of the pattern share that value name.

## Outputs

- `out/<name>.png` - 1-bit PNG with DPI metadata (6350 x 6275 px at the default 635 dpi).
- `out/<name>.svg` - vector version, sized in mm: the cut-safe outline (overlapping cut shapes dissolved into one
  path per region, no background rectangle). It is the authoritative file to submit; the PNG is exact at 635 dpi.
- `out/<name>-preview.png` - presentation preview: satin-styled full sheet, black/white corner detail
  with a scale bar, and the effective parameters.
- `out/gallery.png` - (`all` only) grid of thumbnails of every pattern, captioned with its name.
- `out/gallery-variants.png` - (`all --variants` only) thumbnails of defaults and every variant, captioned with their stems.

`<name>` is the pattern name (`maze`, `voronoi`, ...), except for the weave, which is named `carbon-<weave>` (e.g. `carbon-plain`, `carbon-satin`).
`all` names every file after its job instead: the default is `<pattern>` (so `carbon.png`), a variant `<pattern>-<value>`.

## Documentation site

A static gallery site (every pattern and variant, with descriptions and license info) is built with
[Zensical](https://zensical.org/) from `zensical.toml`. Requires [go-task](https://taskfile.dev/):

```sh
task docs:serve   # render new/changed images only, generate docs/, serve at http://127.0.0.1:8000/prusa-decor-plate/
task docs:build   # same, but build the static site into site/
```

`task docs:serve ADDR=127.0.0.1:8765` serves on another address; `JOBS=N` sets the render parallelism. Each step
declares its `sources`/`generates`, so Task skips steps whose inputs are unchanged (state in `.task/`, ignored);
when `images` does run, `--incremental` still re-renders only the patterns whose checksums changed.

The rendered gallery images in `out/docs/` are committed, together with their checksums
(`out/docs/.decor-plate-cache.json`), and so are the generated page sources in `docs/`: `task images` re-renders
only patterns whose code, options or output settings changed, so commit `out/docs/` and `docs/` (after
`task docs:gen`) whenever patterns change. Only `site/` (the built HTML) is ignored. `.github/workflows/docs.yml` does not render; it only generates the pages from
`out/docs/` and builds the site on every push and pull request, deploying to GitHub Pages from `main`. Enable it
once under repository Settings -> Pages -> Source = "GitHub Actions".

## Pattern catalogue

Every pattern is cut from one solid sheet. Most are a "hole field": disjoint, simply connected white holes
with rounded corners, separated by at least 1.5 mm of material, so the remaining material is necessarily
one connected region with the frame. Patterns built from lines instead show why their lines cannot
enclose an island. Variants are the values of a pattern's choice options (default first); `all --variants`
renders each of them, plus one variant per flipped bool option (e.g. `dither-invert_tone`,
`electronics-no-symbols`).

### Weaves & textiles

- **carbon** (`--weave` plain, twill, satin, herringbone, basket) - carbon-fiber weave: a checker of tiles
  filled with parallel bars. Every bar ends on a perpendicular edge bar of its neighbour (or the frame), so
  all bars join one network.
- **textile** (`--pattern` houndstooth, argyle, chevron, gingham, tartan, pinstripe) - classic textile
  prints; the cells never overlap and become disjoint rounded holes, with sharp black tips rounded off.
  Tartan draws a random sett.
- **knit** (`--stitch` stockinette, rib, seed, cable, garter) - knitted stitch loops as white cut-outs;
  non-overlapping stitch cells become disjoint holes at least the line width apart.
- **chainmail** (`--weave` european4in1, japanese6in1, japanese4in1, byzantine) - interlinked rings as white
  bands, broken where they pass under a neighbour, so no ring encloses an island.
- **sashiko** (`--style` hitomezashi, jujizashi, kakinohana, asanoha_stitch, shippo_stitch) - Japanese
  running-stitch embroidery; every stitch is a separate rounded hole, kept apart by stitch gaps and grid
  spacing.
- **caning** (`--weave` viennese, radio, square, blind, basket) - chair-cane and rattan webbing; the openings
  are disjoint convex holes at least a strand apart.
- **weavedraft** (`--draft` diamond_twill, broken_twill, goose_eye, overshot, waffle, huck_lace, bird_eye) -
  handweaving draft drawdowns; every warp or weft float is a separate white slot on a black thread grid.
- **quilt** (`--block` log_cabin, flying_geese, nine_patch, ohio_star, pinwheel, drunkards_path, bear_paw) -
  traditional pieced quilt blocks; light patches are disjoint inset holes and the seams are one black network.
- **braid** (`--style` three_strand, four_strand, rope_twist, chain_braid, fishtail) - braids and cords; every
  under-strand stops a bridge short of the over-strand, so the strand pieces are disjoint holes.
- **punchcard** (`--medium` ibm_card, piano_roll, jacquard, paper_tape, music_box) - punched records with
  random data (never encoded text or music); every hole sits in its own grid cell.
- **lace** (`--ground` torchon, kat_stitch, rose, honeycomb, point_ground, mayflower) - bobbin-lace grounds; the
  threads are one connected black mesh and the openings between them are disjoint holes.
- **bargello** (`--motif` flame, pomegranate, diamond, wave_steps, four_way) - Florentine stitch rows as white
  bands spaced at least a line apart, kept inside a margin so the black stays one region.
- **blackwork** (`--fill` octagon_lattice, stars_and_crosses, interlaced_squares, diamond_vines,
  stepped_diamonds, holbein_border_tile) - generic counted-thread fills; every fill is one connected line
  network that runs into the frame.

### Tilings & tessellations

- **honeycomb** (`--style` plain, graded, circles, stars; `--orientation` pointy, flat) - hexagonal cells and
  perforated-sheet layouts; every hole stays inside its cell inset by half the border.
- **archimedean** (`--tiling` rhombitrihexagonal, triangle, square, trihexagonal, truncated_square,
  snub_square, snub_hexagonal, truncated_hexagonal, truncated_trihexagonal, elongated_triangular) - regular
  and semi-regular tilings; every tile is a disjoint inset polygon hole.
- **cairo** (`--shape` classic, equilateral, elongated, dual) - Cairo pentagonal tiling (street paving);
  each pentagon is a disjoint hole.
- **floret** (`--style` floret, flower, snub, kite) - floret pentagonal tiling and its relatives; each tile is
  a disjoint hole.
- **pentagonal** (`--kind` type15, prismatic, type1, type2, type3) - other convex pentagonal tilings; each
  pentagon is a disjoint hole.
- **rhombille** (`--shade` none, top, left, right, sides, tumbling) - tumbling blocks cube illusion; the rhombs
  are disjoint holes, and shaded faces stay solid.
- **hatchcubes** (`--hatch` spin, pillars, planks; `--top` hatched, open, solid; `--stripes`, default 4;
  `--cube-mm`, default 26) - isometric cubes with every face hatched by parallel stripes; each stripe is a
  disjoint hole, `--top open` leaves the top face one rhomb hole and `--top solid` keeps it black.
- **herringbone** (`--style` herringbone, chevron, double, versailles; `--angle` 45, 0) - parquet layouts;
  the planks are disjoint holes in a grout network.
- **bricks** (`--bond` flemish, running, stack, english, basketweave) - brick bonds; the bricks are disjoint
  holes and the mortar is the connected black network.
- **escher** (`--lattice` hex, square, triangle, glide) - interlocking tiles from deformed edges (Heesch
  types); disjoint tile holes.
- **wallpaper** (`--group` p4m, p1, p2, pm, pg, cm, pmm, pmg, pgg, cmm, p4, p4g, p3, p3m1, p31m, p6, p6m) - a
  seeded random motif repeated by one of the 17 wallpaper groups; motif images stay inside disjoint
  fundamental domains, so the holes are disjoint.
- **voronoi** (`--style` classic, graded, delaunay, crackle) - organic Voronoi cells; the black borders form
  one network around disjoint rounded convex holes.
- **perforated** (`--hole` round_60, round_square, slot_staggered, square, hexagon, cloverleaf, grecian) -
  industrial perforated-sheet hole patterns; the pitch keeps every pair of holes a full bridge apart.
- **fence** (`--mesh` chainlink, chicken_wire, expanded_metal, welded_mesh, lattice_fence) - wire meshes and
  fences; every wire ends on another wire or the frame, so the wires are one network.
- **stonewall** (`--masonry` ashlar, rubble, cobble, flagstone, drystone, opus_incertum) - stone masonry and
  paving; the stones are disjoint holes in a joint network that reaches the frame everywhere.
- **jigsaw** (`--cut` classic, hexagonal, triangular, random_grid, strip, voronoi, brick, double_tab, wave,
  polyomino) - jigsaw puzzle cuts; the pieces tile the area and become disjoint inset holes, so the cut lines
  are one network.
- **squarepack** (`--packing` random_squares, squared_square, rotated_squares, spiral_squares, triangles) -
  squares or triangles of many sizes packed edge to edge; disjoint holes at least a line apart.
- **kuniform** (`--tiling` t3464_t3446, t36_t3346_1, t36_t3346_2, t36_t3366, t3346_t3366, t3636_t3366,
  t36_t33344_1, t36_t33344_2, t44_t33344_1, t44_t33344_2, t36_t33434, t36_t33412, t3464_t33434, t3464_t33344,
  t4612_t3464, t31212_t34312) - 16 of the 20 2-uniform (demiregular) tilings; every polygon is a disjoint
  inset hole.
- **polyform** (`--tiling` pentomino_y, pentomino_p, tetromino_t_brick, hexomino_mix, sphinx_free,
  polyiamond_v, polyhex_bee, domino_herring) - periodic tilings by one polyomino, polyiamond or polyhex; each
  piece is one disjoint hole (no quarter-turn pinwheels).
- **spidron** (`--tiling` hexagonal, spidron_nest, triangular_spidron, swirl_offset) - nests of equilateral and
  30-30-120 triangles spiralling into the cell centres; every triangle is a disjoint inset hole.
- **isohedral** (`--ih-type` ih4_hex_half_turn, ih2_hex_flipped, ih7_hex_three_fold, ih23_pent_half_turn,
  ih46_quad_half_turn, ih52_rect_two_flip) - interlocking tiles of six isohedral types; edge curves shrink
  until no tile overlaps or splits, and every tile is a disjoint inset hole.
- **tatami** (`--layout` auspicious_random, running_bond, vertical_strips, herringbone_tatami, mixed_halfmats) -
  tatami mat floors (no pinwheel vortices); every mat is a disjoint rectangular hole.

### Aperiodic & mathematical

- **penrose** (`--tiling` rhombs, kite_dart, robinson, ammann_beenker) - Penrose P3 rhombs, P2 kites and
  darts, Robinson triangles and the Ammann-Beenker octagonal tiling; each tile is a disjoint hole.
- **monotile** (`--tiling` hat, spectre, pinwheel, chair, sphinx) - aperiodic monotiles (hat, spectre) and
  single-prototile substitution tilings; each tile is a disjoint inset hole.
- **substitution** (`--tiling` ammann_a4, ammann_a3, golden_triangle, armchair, half_hex, pentiamond,
  needle_deltoid, tuebingen, domino, equithirds, fibonacci_squares, danzer_7fold) - substitution tilings from
  the Tilings Encyclopedia; each tile is a disjoint inset hole and slivers of very thin tiles stay solid.
- **hilbert** (`--style` square, rounded, double, diagonal) - one continuous Hilbert path of material,
  anchored to the frame, so the whole pattern is a single connected stroke.
- **curves** (`--curve` gosper, peano, moore, dragon, koch, arrowhead) - space-filling and fractal curves;
  one path (or clipped pieces), each anchored to the frame.
- **attractor** (`--system` clifford, de_jong, de_jong_swapped, svensson, bedhead, hopalong, flame_sinusoidal,
  flame_swirl, flame_horseshoe, flame_spherical_julia) - strange attractors and fractal flames as a tiled dot
  screen; the dots are disjoint circular holes. `de_jong_swapped` is a variation, not a published map.
- **mirrorcurve** (`--mirrors` random, none, border, checker, ring) - Jablan mirror curves (lusona-style) as
  white bands; an under-strand stops a bridge short of the over-strand, so the bands are disjoint holes.
- **automata** (`--rule` rule30, rule90, rule110, life, brain, maze_ca, langton, multi_ant, turmite_spiral,
  turmite_fibonacci, life_board, life_zoo, life_gun) - cellular automata, turmites (Langton's ant) and standard
  Game of Life objects cut as square holes on a black grid; any black cell that merging would isolate is
  reconnected through grid lines.
- **harmonograph** (`--curve` lissajous, rose, harmonograph, superformula, butterfly) - parametric curve
  motifs that overlap into one stroke lattice; any loose piece is bridged to the network.
- **maze** (`--grid` square, circular, hex, triangular) - perfect maze; the black passages form a spanning
  tree of the cells, tied to the frame through the entrance and exit.
- **quasicrystal** (`--symmetry` seven, five, eight, twelve; `--render` blobs, contours) - sums of n-fold
  plane waves that never repeat; blobs are disjoint holes, and contours are dashed bands with black bridges.
- **numbers** (`--plot` phyllotaxis, ulam, sacks, ford_circles, pascal_mod) - number-theory plots (prime
  spirals, sunflower, Ford circles, Pascal mod n); every dot is capped so neighbours keep a bridge between them.
- **chladni** (`--mode` square_3_5, square_4_7, square_2_9, circular, tiled) - nodal lines of vibrating plates
  as black strokes, auto-tiled by default (three plates across the short side); closed nodal loops are joined
  to the frame by connector strokes.

### Fractals & IFS

- **fractal** (`--kind` carpet, triangle, vicsek, cantor, tsquare, hexaflake, pentaflake, sierpinski_pentagon,
  koch, koch_lattice, htree) - depth-limited fractals, auto-tiled by default (`--repeat 0`). The depth is capped
  so the smallest feature stays >= 1.5 mm, and holes are inset so touching corners keep material bridges.
  `koch_lattice` draws the outlines of the tip-to-tip Koch snowflakes as one black stroke network, cutting out
  both the snowflakes and the smaller snowflake-shaped gaps between them (the two-size Koch tiling).
- **ifstrees** (`--tree` pythagoras, binary_60, binary_120, golden_144, pentadendrite, pentigree) - branching
  IFS fractals tiled in rows; the branches are one stroke network and the white between them is opened into
  disjoint holes.
- **dragons** (`--dragon` twindragon, terdragon, fudgeflake, golden, levy_tapestry, gosper_islands,
  gosper_clusters, twindragon_boundary) - self-similar tiles bounded by dragon and flowsnake curves; the tiles
  are disjoint rounded holes, with the depth capped so boundary detail stays cuttable.
- **sierpinski** (`--relative` box_relative_a, box_relative_b, box_relative_c, carpet_relative, divide_nine,
  pedal, fat_gasket, triangle_213) - Sierpinski gasket and carpet relatives from Riddle's IFS index
  (`triangle_213` is his triangle fractal 213); the kept tiles are connected and subdivision stops while
  holes are still printable.

### Ornament & traditional

- **islamic** (`--tiling` octagons, hexagons, dodecagons, squares) - Hankin star strapwork; the straps form
  one connected lattice joined to the frame.
- **kumiko** (`--motif` asanoha, kikko, goma, sakura, yae_asanoha) - Japanese wooden lattice; every lath ends
  on another lath, so the laths are one network attached to the frame.
- **meander** (`--style` bands, grid, spiral, diagonal) - Greek key; the key lines run continuously into the
  frame.
- **celtic** (`--symmetry` xy, x, y, none) - knotwork ribbon cut white, with black bridges at every
  under-crossing that break every closed loop.
- **trellis** (`--style` moroccan, quatrefoil, ogee, diamond, fretwork) - wallpaper lattices; the curved cells
  are disjoint holes.
- **scales** (`--style` seigaiha, scallop, pointed, shingle, nested) - fish scales, seigaiha waves and
  shingles; arcs are separate white bands inside black scale outlines, so the outlines stay one lattice.
- **guilloche** (`--style` rosette, epitrochoid, wave, border) - spirograph rosettes and engraved waves; the
  black lines cross each other into one lattice.
- **truchet** (`--variant` smith, diagonal, hex, multiscale) - Truchet tiles as white bands, bridged at the
  tile edges, because unbridged Truchet loops enclose islands.
- **artdeco** (`--motif` fans, sunrise, stepped, chevrons, arches) - Art Deco ornaments as a black line
  network; the white regions between lines are disjoint holes.
- **labyrinth** (`--kind` chartres, cretan, roman, baltic) - unicursal labyrinths tiled over the sheet
  (`--repeat 0` fits as many as fit whole); each white path is one simply connected strip, so the walls stay
  one region with the frame.
- **jali** (`--design` star_octagon, hexagonal, lozenge, interlace, mughal_flower) - pierced stone screen
  lattices; the webs form one network touching the frame, with bridges where interlaced bands pass under.
- **leaded** (`--layout` quarries, rondels, margin, geometric_panel, tiffany_shards) - leaded glass; the panes
  are disjoint holes in a came network that reaches the frame everywhere.
- **breezeblock** (`--block` flower, circle_square, diamond, wave, star_cross, ellipse_quad) - mid-century
  pierced concrete screen blocks; each block is split into cells that become disjoint holes.
- **japanese** (`--motif` yagasuri, uroko, kanoko, tachiwaki, same_komon, kagome_weave) - wagara textile
  motifs; tiling cells become disjoint inset holes and line motifs reach the frame.
- **tracery** (`--style` reticulated, geometric, flowing, perpendicular, rose_grid) - Gothic window tracery as
  a wall of panels; the glass lights are disjoint holes in the stone bars.
- **paisley** (`--style` nested, outline, filled, scattered, rows) - repeating boteh teardrops; bands of a
  motif are a line apart and bridged, so every cut-out is a separate hole.
- **kirikane** (`--motif` shippo_tsunagi, kikko_hanabishi, kumo_tatewaku, hishi_lattice, kaku_tsunagi) -
  Japanese cut-gold-leaf lattices as thin black lines; every line crosses or ends on another and each network
  runs into the frame.
- **girih** (`--layout` decagon_periodic, hexagon_bowtie, pentagon_rhombus, quasi_bowtie_hexagon,
  quasi_decagon) - strapwork of Lu & Steinhardt's five girih tiles (outlines never drawn); the straps cross
  every tile edge and form one network with the frame.
- **cosmati** (`--panel` quincunx_grid, sierpinski_bands, hexagon_star, triangle_field, guilloche_roundels) -
  medieval Cosmatesque pavement panels; the marble pieces are disjoint holes in black lead lines.
- **roman** (`--pattern` peltae, intersecting_circles, reticulatum, guilloche_mat, scales_of_squares,
  stars_and_lozenges) - Roman geometric floor mosaics (no swastika meanders); the tiles are disjoint inset holes.
- **artnouveau** (`--motif` whiplash, peacock, glasgow_grid, lily_lattice, secession_squares) - generic Art
  Nouveau ornaments as a black line network; the white regions between lines are disjoint holes.

### Curves & lines

- **waves** (`--style` bulge, ripple, sine, zigzag, interference, chirp) - op-art lines running edge to edge,
  each anchored to both side frames.
- **spiral** (`--style` round, square, rings, squares) - one spiral line reaching the frame, or concentric
  rings/squares cut by bridges.
- **sunburst** (`--style` straight, starburst, pinwheel; `--origin` center, corners, offset) - radial rays;
  the black spokes meet in a hub and the frame.
- **flowfield** (`--field` noise, vortex, dipole, waves) - evenly spaced streamlines as white bands kept apart
  by black.
- **topographic** (`--terrain` hills, ridges, islands, crater) - terrain contours as dashed white bands with
  black bridges, because closed contours would enclose islands.
- **woodgrain** (`--cut` plank, knots, endgrain, burl, knotty) - growth rings as dashed white bands, bridged
  like the topographic contours; `knotty` scatters small eye-shaped knots (a pupil between two lid arcs)
  through the grain.
- **knotwood** (`--pupil` glint, solid, none; `--knots`, default 27; `--pitch-mm`, default 4) - a hand-drawn
  knotty plank: black grain lines run edge to edge on white and part around small almond-shaped eyes, each
  with a pupil resting on one lid; the white between lines and inside the eyes is cut.
- **granite** (`--rock` granite, porphyry, graphic, diorite; `--grain-mm`, default 5; `--line-mm`, default 1.5) -
  polished crystalline rock slabs: `granite` is a mosaic of angular graded grains with black mafic clusters,
  `porphyry` scatters rectangular feldspar laths (some twinned) in a speckled groundmass, `graphic` aligns
  runic quartz wedges within a few large crystal domains, `diorite` is dense salt-and-pepper speckle.
- **concrete** (`--finish` polished, exposed, aerated, cracked; `--aggregate-mm`, 0 = finish default;
  `--paste-mm`, default 1.5) - concrete surfaces: `polished` cuts through graded crushed-stone aggregate (a few
  large angular stones, more medium ones, lots of sand grains, a sprinkle of air voids), `exposed` packs rounded
  river pebbles tightly, `aerated` packs round foam bubbles with a power-law size spread, and `cracked` crosses a
  lighter aggregate with meandering shrinkage cracks drawn as dashed bands (`--crack-mm`, `--bridge-mm`,
  `--crack-cell-mm`).
- **rock** (`--kind` breccia, travertine, marble, gneiss, vesicular; `--scale-mm`, default 20; `--line-mm`, default
  1.6; `--band-mm`, default 1.8) - hard rock textures: `breccia` packs sharp angular clasts, some cracked into
  fitting fragments, with chips in a black matrix; `travertine` lays flat lens-shaped pores in wavy, unevenly
  porous layers; `marble` grows meandering crack-like veins that fork into splinters, dashed by black bridges;
  `gneiss` folds dashed bands of varying width around lens-shaped augen holes; `vesicular` scatters gas bubbles
  of mixed sizes stretched along a curving flow, denser in some zones.
- **drops** (`--style` condensation, window, teardrops, rainfall, puddle; `--size-mm`, default 0 = per style; `--gap-mm`,
  default 1.5; `--slant-deg`, default 15) - water drops as disjoint holes: a breath figure of lumpy merged and tiny
  droplets, rain running down a window leaving trails that break into dashes and beads, leaning teardrops, slanted rain
  streaks in curtains over a water line with splash crowns, or rain on a puddle as dashed ripple rings whose sets stop
  at the line where their wave fronts meet.
- **waterflow** (`--flow` stream, karman, braided, meander, waterfall; `--pitch-mm`, default 5; `--size-mm`, default per
  flow) - flowing water: flow lines part around black boulders with spiral wake eddies, alternating spiral vortices
  of a von Karman street, braided channels around lens-shaped gravel bars, meandering rivers with oxbow lakes,
  point-bar scroll lines and abandoned-channel scars across the floodplain, or a waterfall curtain breaking into
  droplets and foam.
- **ocean** (`--sea` swell, curl, glitter, wake, surf; `--scale-mm`, default 0 = per-sea size; `--stroke-mm`, default 2) -
  sea waves as white strokes: `swell` rows of tapered crescent crests shrinking towards the horizon, `curl`
  Hokusai-style breakers curling into spirals with dashed inner bands and hooked foam claws, `glitter` short glints
  crowding a sun path, `wake` a ship's Kelvin wake (19.47 degree wedge, transverse and divergent crests, centre-line
  wash) in hatched calm water, `surf` swash fronts each trailing a band of lacy reticulated foam.
- **greatwave** (`--scene` full, wave, lineart; `--stroke-mm`, default 2; `--line-mm`, default 1.5) - a parametric
  rendition of Hokusai's "The Great Wave off Kanagawa": the great wave curls over with hooked foam claws and
  parallel streak bands, snow-capped Mount Fuji sits under the arch, three oshiokuri boats carry rowers, a
  Fuji-shaped foreground wave, falling spray and a cloud band over a hatched sky; `wave` is a close-up of the
  crest, `lineart` draws the whole print as white outline strokes.
- **mountains** (`--view` snowcap, range, peaks, aerial, hachure; `--scale-mm`, default per view; `--snow`, default
  0.45) - mountains: a jagged alpine range with snow caps and gully snowfields above a lake, receding sumi-e ridges
  under a sun, staggered peak icons with zigzag snow lines, a massif from above (downslope hatching, ice cap with
  crevasses, rivers) and a hachure relief map.
- **volcano** (`--scene` eruption, fountain, caldera, lava, field; `--scale-mm`, default 0 = fit the sheet;
  `--stroke-mm`, default 2) - volcanic scenes drawn as white strokes: a stratovolcano erupting a cauliflower
  ash plume and lava bombs over the sea, a night fire fountain of dashed bomb trajectories, a caldera lake with
  an island cone and radial gullies seen from above, overlapping ropy pahoehoe toes with glowing cracks, and a
  field of lit cinder cones (some breached, spilling lava tongues) in a lava stream.
- **forest** (`--canopy` mixed, conifer, deciduous, plantation, river; `--crown-mm`, default 16; `--gap-mm`,
  default 1.5) - a forest seen from the air: white tree crowns packed on the black forest floor, larger trees
  first and each crown trimmed back from its neighbours; conifers are stars of branch tips, broadleaf crowns rings
  of lobes, both with black creases opening onto the floor; `mixed` adds clearings, `plantation` plants young
  spruces in rotated rows crossed by a track (`--track-mm`, default 6) and `river` winds a river (`--river-mm`,
  default 14) past meadows.
- **causeway** (`--view` tops, steps, organ, shore; `--column-mm`, default 24; `--detail`, default 0.3) - the Giant's
  Causeway basalt columns: `tops` shows an irregular, mostly hexagonal tiling of column tops (some with a curved crack or
  a dish), `steps` shows columns at different heights with hatched sides, `organ` shows the cliff's tall columns under a
  curving upper layer, `shore` shows the columns stepping down into the sea under dashed wave crests.
- **spaghetti** (`--style` woven, tangle, curly, strands) - noodles as black strokes rooted in the frame, or
  as white bands broken at every under-crossing.
- **stringart** (`--style` parabola_corners, cardioid, grid_weave, pegs_tangent, spiral_web) - straight strings
  whose crossings draw curved envelopes, tiled; the strings form one network and faces too narrow to cut
  stay black.
- **hatching** (`--style` spheres, cross_hatch, contour_hatch, stipple_hatch, engraving) - plotter hatching
  whose line density follows a tone field; loose black dashes are removed or bridged to their neighbours.
- **spiderweb** (`--style` orb, tangled, sheet, offset_orbs, dewdrops) - spider webs tiled as one silk
  network; the white between threads is opened into disjoint holes.

### Organic & generative

- **growth** (`--style` dla, differential, coral, tree) - DLA, differential growth, coral and
  space-colonisation trees, all grown out of the frame.
- **lightning** (`--style` bolts, lichtenberg, infill, storm) - branching discharge trees; every tree hangs
  from the frame.
- **reaction** (`--style` coral, spots, stripes, worms, fingerprint, zebra) - Gray-Scott reaction-diffusion;
  the non-percolating phase is cut and small black islands are removed. `fingerprint` grows long parallel
  ridges from a few seeds; `zebra` aligns the stripes with anisotropic diffusion.
- **circles** (`--style` packing, apollonian, poisson, bubbles, concentric) - circle packings and gaskets; the
  circles are disjoint holes.
- **animal** (`--skin` giraffe, leopard, zebra, snake, cheetah, cow, cow_spotted, dalmatian) - animal skins drawn
  as the negative where needed, so the cut-outs are disjoint holes and no dark mark becomes an island.
- **circuit** (`--style` traces, bus, radial, chip) - PCB traces and pads as white channels in a connected
  black copper pour; traces never cross or touch.
- **electronics** (`--style` schematic, pcb, breadboard, logic; `--symbols`/`--no-symbols`) - generic IEC/ANSI
  schematic symbols, PCB and breadboard layouts (no text) as a connected black network.
- **neurons** (`--tissue` network, pyramidal, purkinje, gyri, connectome) - generic neural tissue: dendrite and
  axon networks kept as connected material.
- **agate** (`--stone` agate, malachite, onyx, geode, jasper) - growth bands of polished stone as dashed
  white bands, spaced and bridged like the topographic contours.
- **marbling** (`--style` nonpareil, stone, chevron, bouquet, suminagashi) - paper marbling (ebru,
  suminagashi) ink boundaries as dashed white bands kept apart by black.
- **snowflake** (`--crystal` stellar, dendrite, plate, fern, column, centric, centric_plate) - six-fold snow
  crystals, scattered (or one centred crystal for `centric`/`centric_plate`); each flake is one white hole whose
  branches keep a black gap to each other.
- **pondice** (`--ice` cracked, impact, frost, bubbles, pancake) - pond ice; cracks are black strokes with the
  white between them opened into holes, and bubbles and pancakes are disjoint holes.
- **venation** (`--style` leaves, open, closed, ginkgo, fern_fronds) - leaf vein networks and repeating
  leaves, fans and fronds; veins are connected strokes and motifs are kept a vein apart.
- **physarum** (`--style` network, foraging, ring_food, dense_mesh) - slime-mould transport networks kept as
  material; black islands are bridged to the network or removed.
- **substrate** (`--style` cracks, city, curved, crystal) - crack growth: every line starts on an existing line
  (first the frame) and stops at another, so all lines are one network.
- **quadtree** (`--split` mondrian, quad, golden, kd_random, circle_quad) - recursive subdivision; every leaf
  cell is a disjoint hole in black lines.
- **wfc** (`--tileset` pipes, knots, circuit, rooms, rivers) - Wave Function Collapse with socketed tiles; the
  white figure is split into disjoint, simply connected holes inside the frame.
- **metaballs** (`--style` lava, bubbles, cells, grid_blobs, drips) - implicit blobs; the blob holes are
  trimmed apart where they would meet, so they stay disjoint.
- **inkblot** (`--symmetry` mirror, quad, radial6, kaleido8, tile_mirror) - symmetric Rorschach-style blots
  repeated over the sheet; each blot stays inside its own inset cell.
- **caustics** (`--style` pool, ripples, sunlit, shallow) - the light web on a pool floor; each white cell
  stays inside its own disjoint cell.
- **citymap** (`--plan` grid, radial, medieval, suburban, canals, eixample, diagonal, organic, highway,
  blocks_parks) - generic street maps (no real city traced); the streets are one network and the blocks are
  disjoint holes.
- **farmland** (`--landscape` patchwork, center_pivot, strip_farming, terraces, vineyard) - aerial farmland;
  every field is inset half a road from its cell, so fields are disjoint holes between connected roads.

### 3D-printing infills

- **infill2d** (`--pattern` grid, rectilinear, aligned_rectilinear, monotonic, zig_zag, cross_zag, locked_zag,
  line, triangles, tri_hexagon, stars, cross_hatch, lattice_2d, honeycomb, cross) - 2D slicer infills as black
  strokes; every line ends in the frame and closed shapes are joined to a line that reaches it.
- **infill3d** (`--pattern` gyroid, cubic, adaptive_cubic, support_cubic, quarter_cubic, octet,
  cubic_subdivision, cross_3d, honeycomb_3d, tpms_d, tpms_fk, lateral_lattice, lateral_honeycomb) - a
  horizontal slice of a 3D infill; lines run into the frame and closed loops are tied to the network by
  connectors.
- **infillcurve** (`--pattern` octagram_spiral, concentric, archimedean_chords, hilbert_curve) - slicer curve
  infills; each path reaches past the inner area, so every clipped piece touches the frame.

### Illusions & misc

- **opart** (`--effect` bulge_grid, vortex_squares, tunnel, shifted_rows, spheres) - generic op-art
  illusions; holes stay inside their own cells inset by half the line.
- **halftone** (`--field` ripple, radial, linear, wave) - dots on a hexagonal screen sized by a tone field;
  the dots are disjoint circular holes.
- **dither** (`--method` floyd, bayer, atkinson; `--gradient` radial, linear, spiral) - a picture or gradient
  dithered into separate dots; use `--image photo.jpg` for a picture.
- **pixel** (`--style` sprites, mosaic, glitch, dither_blocks, maze_blocks) - generative pixel art cut as
  rounded square pixels on a black grid; any black cell a group would enclose is reconnected through grid lines.
- **memphis** (`--style` shapes, confetti, squiggles, terrazzo, sprinkles) - 1980s Memphis confetti scatter;
  separate white shapes kept apart by black.
- **moire** (`--effect` rotated_lines, circles_offset, radial_lines, zone_plate, wave_beat) - beat fringes of
  two overlaid gratings; the sheet is the union of both black layers and slivers too narrow to cut stay black.
- **camo** (`--scheme` lozenge, dazzle, splinter, woodland, digital, tiger, urban, desert, boxes, fleck,
  brushstroke) - generic two-tone camouflage (not any issued pattern such as MARPAT, CADPAT or Flecktarn); the
  cut shapes are kept a line apart as disjoint holes.
- **jitterdots** (`--lattice` square, hex, brick, diagonal, gradient; `--jitter-mm`, default 1.5) - jittered
  dot lattices (stochastic sampling); the jitter is capped so neighbouring dots keep a bridge.
- **tiretread** (`--tread` winter, summer, all_season, offroad, tractor, motorcycle; `--angle-deg`) - generic tyre
  treads; grooves and sipes are disjoint holes opened to the minimum gap.
- **morse** (`--text`, default "ORIGINAL PRUSA"; `--layout` rows, boustrophedon, columns, spiral_rows,
  staggered) - text encoded in Morse code (ITU-R M.1677-1); dots and dashes are disjoint holes on separate
  tracks.
- **digits**, **letters** (`--style` dotmatrix, blocks, stencil; `--layout` grid, staggered, columns;
  `--pixel-mm`, default 3.2) - random characters in an original 5x7 dot-matrix "ASCII" font; dots and blocks
  are separate pixel holes, stencil strokes keep a black joint into every counter (0, 8, A, B, ...).
  `letters` uses only vowels or only consonants per sheet, so no words form.
- **resistance_is_futile** (`--style` cube_hull, conduits, alcoves, grid_nodes, vents) - generic sci-fi
  greebles on guillotine-partitioned panels; each panel's slots are disjoint holes inset from its border.
- **coffeebeans** (`--layout` scatter, rows, herringbone, basket; `--bean` filled, outline; `--size-mm`,
  default 18) - coffee beans: two white lobes split by a black S-shaped crease, or line-art beans of two
  bridged arcs and a crease slot; beans keep `--gap-mm` (default 2.4) of material between them.

Not possible under the rules:

- checkerboard - squares meet only at corners, i.e. zero-width bridges;
- infinite-depth fractals - details shrink below 1.5 mm;
- unbridged closed rings or contours - they enclose black islands.

## Contest fit

Rule 4.4 asks for a repeating or continuous pattern covering the whole printable area and rules out single
isolated illustrations and centred logos. All patterns cover the whole sheet, but these variants read as one
centred motif or a strongly centred composition and are weaker, riskier entries:

- `labyrinth --repeat 1` (one big labyrinth); `maze --grid circular`;
- `sunburst` (`--origin center`/`offset`, and the `starburst` and `pinwheel` styles);
- `spiral` (all styles: `round`, `square`, `rings`, `squares`);
- `moire --effect circles_offset`/`radial_lines`/`zone_plate` (centred ring or spoke sets);
- `halftone --field radial`/`ripple`; `opart --effect tunnel`; `flowfield --field dipole`;
- `chladni --tile-mm` at least the inner short side (one centred plate; the default tiles three);
- `lightning --style lichtenberg`;
- `spiderweb` with a very large `--web-mm` (a few big webs; the default 80 mm tiles many);
- `snowflake --crystal centric`/`centric_plate` (deliberately one centred crystal);
- `numbers --plot ulam`/`sacks`/`phyllotaxis` (one spiral around the centre); `numbers` ford_circles (a few huge circles);
- `infillcurve` (default octagram_spiral, archimedean_chords, concentric); `circuit` radial; `venation` open/closed;
- `lightning` storm; `opart` vortex_squares; `dither` spiral; `automata` (default rule30, and rule90);
- `topographic` crater/islands; `woodgrain` endgrain; `morse` spiral_rows; `pixel` glitch.

Milder, sheet-covering but with a clear centre: all `attractor` variants (2x2 copies of one blob), `opart`
bulge_grid/spheres, `honeycomb` graded, `dither` radial, `citymap` canals. At their defaults `labyrinth` tiles 2x2
and `spiderweb` shows about ten webs.

Prefer tiled or repeating options instead: tilings, weaves, lattices, `labyrinth --repeat 0`, `fractal`
(auto-tiled by default), `chladni` (auto-tiled by default), `halftone --field linear`/`wave`. `quasicrystal` has
a centre of symmetry but fills the sheet with a continuous, non-repeating texture, so it is fine.

Some variants sit near the material limits of `COVERAGE_RANGE`: about 93 % black for `automata` life_board and
life_zoo, `digits`, `letters` and `topographic` islands, about 8 % for `lightning`. They pass, but a different seed
or parameter can push them out; validate the exact file you submit.

## Validation

Validation runs before any file is written; a pattern must pass both validators below to get outputs.

Vector checks (exact geometry on the shapes, tolerance 0.1 µm), on the cut regions (holes plus everything outside
the material polygons):

- `vector_frame`: no cut region enters the 5 mm border.
- `vector_connectivity`: no cut region encloses material, so the material is one piece tied to the frame (no islands).
- `vector_min_feature`: every material web between two cut regions is at least 1.5 mm; no material peninsula hangs
  on a neck under 1.5 mm; no material tongue reaching into a cut region is thinner than 1.5 mm (convex corners of
  about 63° or more are tolerated).
- `vector_min_gap`: every cut region is at least 1.5 mm wide and has no white neck under 1.5 mm.

Raster checks, on the pattern rasterized at `--validate-dpi` (at least 300):

- `dimensions`: raster matches the `--sheet` size (254 x 251 mm by default) with the renderer's rounding.
- `frame`: every pixel whose centre lies within 5 mm of the edge is material.
- `connectivity`: material is a single 4-connected component touching the edge (diagonal contact is not a bridge).
- `coverage`: material fraction inside the frame within the project's sanity range (not a contest rule).
- `min_feature` / `min_gap`: a morphological opening with a 1.5 mm disk, built from Euclidean distance transforms,
  on the material and on the inverted mask; thick residue, hairlines, thin walls and necks fail. The raster check
  only reliably flags features 1-2 px under the minimum; the vector check is the exact one.

A `[WARN] uniformity` line (never a failure) flags a 4 x 4 tile of the inner area whose material fraction is out of
range, a hint that the pattern may not cover the whole area (rule 4.4 "all-over"); review it by eye.

The report prints one `[PASS]` / `[FAIL]` line per check and `RESULT: PASS` only when both validators pass.
