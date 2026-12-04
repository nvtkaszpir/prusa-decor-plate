# Decor Sheet contest constraints: why they are what they are

This document works backwards from the contest rules to the manufacturing reasons behind them. Each claim carries a tag:

- **[SOURCE: …]** means a page says it, quoted or closely paraphrased.
- **[INFERENCE]** means it is reasoning from those sources.

Prusa has **not** published the stencil material, thickness, cutting method or coating sequence. Anything about "what Prusa does" beyond the quoted lines is inference.

Short source names used below:

- **C**: the contest post, [Prusa blog: The Decor Sheet contest](https://blog.prusa3d.com/the-decor-sheet-contest-choose-the-next-design-and-win-a-usd-500-voucher/)
- **P**: the product page, [Prusa e-shop: Decor Satin print sheet set](https://www.prusa3d.com/product/decor-satin-print-sheet-set-1/)
- **B**: the 2019 powder-coat blog post, [blog.prusa3d.com: How to print on a powder coated sheet](https://blog.prusa3d.com/how-to-print-on-a-powder-coated-sheet_30178)

The full list is in §7.

---

## 1. TL;DR

| Constraint | Value | Most likely reason | Confidence | Key source |
|---|---|---|---|---|
| Overall reason | "converted into physical manufacturing stencils" | Prusa states it directly | High (stated) | C §4.4 |
| Sheet size | 254 × 251 mm (contest) vs 254 × 241 mm (product page) | The stencil is the size of the sheet blank. 251 is probably a typo for the MK52 sheet's 241 | Medium on which number is right | C vs P |
| Solid frame | 5 mm, uncut, all four sides | Anchors every bridge so the stencil is one stiff piece. Seals the perimeter against powder creep. Hides edge build-up ("picture framing"). Absorbs placement error | High (structural), medium (others). The value 5 mm is a margin, not derived | C; Ponoko; KraftDXF; Prismatic |
| No islands | Zero floating pieces of *material* | A free-standing cut stencil would lose every enclosed piece (the "O" problem). The rule also implies the stencil is **not** mesh-backed or adhesive film | High | C; KraftDXF; Ponoko; freestencilmaker |
| Min line / feature | ≥ 1.5 mm | Web strength of a roughly 0.5–1 mm stencil (1–2 × thickness rules), laser kerf and heat warping, durability across many coating cycles | High that it's a deliberate floor, medium on which mechanism binds | Etchit; Ponoko; KraftDXF; FabFlow |
| Min gap | ≥ 1.5 mm | Powder shadowing in narrow openings (aspect ratio), edge build-up, creep under lifting webs. Also must stay visible across about 3 first-layer extrusion lines | Medium | Sundial; Echo Supply; Vitracoat; graphics-pro; Prusa forum |
| Repeating / all-over pattern | "no single isolated illustrations or centered logos" | Hides stencil-to-sheet misregistration on both faces. Lets Prusa crop or resize to other sheets. Gives even powder loading. Prints land anywhere on the bed | High (placement + function), medium (process) | C §4.4, §8.1 |
| Colours | "black-and-white image"; polarity not specified | Frame colour = material ("solid, uncut … material"). Openings may be separate pieces | High that frame colour = material; which colour that is in the file is not stated | C §4.2, §4.4 |
| Formats | .svg, .pdf, .png, .jpeg, "high-resolution" | Prusa redraws or adjusts the files for production (§8.1) | High (stated) | C §4.5, §8.1 |

---

## 2. Exact contest rule text

All quotes are from the contest post [SOURCE: C] (Jakub Kočí, 3 Dec 2026; the contest runs 3 Dec 2026 – 15 Jan 2027 CET).

Rule 4.4, word for word:

> "4.4. Because winning designs will be converted into physical manufacturing stencils, each submitted design ("Entry") must meet all of the following requirements:
> • A repeating, seamless texture, geometric motif, or continuous pattern covering the entire printable area (no single isolated illustrations or centered logos).
> • Every internal shape or enclosed loop must be connected to the surrounding material via solid bridges, leaving zero floating islands or isolated dots.
> • Every line and solid feature must be at least 1.5 mm wide, and all gaps/spaces between lines must be at least 1.5 mm wide.
> • Motif must match the exact footprint of the CORE One+ / MK4S print sheet without extending past the edges (254 x 251 mm), and must include a solid, uncut 5 mm frame around the entire perimeter."

Related rules:

- **4.2:** entries are "a black-and-white image" posted under the official Facebook or Discord post. **4.3:** one design per person. [SOURCE: C]
- **4.5:** winners must supply "high-resolution production files (such as .svg, .pdf, .png, or .jpeg)" within 7 days of being asked. [SOURCE: C]
- **6.1:** two winners, one design for each side of the double-sided sheet. [SOURCE: C]
- **8.1:** Prusa may "Modify, adapt, resize, adjust technical parameters … as necessary for manufacturing". [SOURCE: C]

The only reason Prusa gives for the rules is the opening clause of 4.4 ("physical manufacturing stencils"). Every other reason in this document is inferred. [SOURCE: C]

---

## 3. What the Decor sheet is and how it is probably made

### 3.1 Known

- It is a "Double-sided satin powder-coated spring steel sheet". [SOURCE: P]
- "We took the years-in-production satin sheet and altered the manufacturing process by adding a stencil for the design pattern. This pattern consists of glossy and satin surfaces created during the powder-coating process, and therefore is permanent." [SOURCE: C]
- The product page calls it a "stencil‑made decorative pattern, which combines rough and smooth (glossy) surfaces", "imprinted on the first layer". It adds that "Pattern visibility depends on the 3D‑printed material". [SOURCE: P]
- Each face has a different pattern: triangles on one, a brick grid on the other. [SOURCE: C, P]
- It "Doesn't affect mesh bed leveling in any way". [SOURCE: P] [INFERENCE] So the gloss and satin areas are about the same height. The pattern is a change in finish, not a raised relief.
- The base satin sheet is a "fine powder-coated surface with a lightly textured matte finish". [SOURCE: [help.prusa3d.com: Satin steel sheet](https://help.prusa3d.com/article/satin-steel-sheet_196526)]
- Prusa's powder-coated sheets come from a supplier "with phosphate and Ultem" (PEI). Furnace batches are 200 units. Markings are silk-screened afterwards, and minor defects "outside the printing area" are tolerated. [SOURCE: B]
- It is **not** printed, laminated, UV-printed or laser-textured. Prusa says explicitly that it is a stencil used during powder coating. [SOURCE: C, P]

### 3.2 Reconstructed process [INFERENCE, medium confidence]

- **Two-finish masking is standard practice.** The cycle is: coat, partly cure, mask, coat again, cure, remove the mask. [SOURCE: [viadon.com: Two color powder coating](https://viadon.com/resources/two-color-powder-coating)] A gloss/matte combination on the same part uses "the same masking and multi-cure approach". [SOURCE: [sundialpowdercoating.com: DIY powder coating multi color techniques](https://sundialpowdercoating.com/articles/diy-powder-coating-multi-color-techniques)]
- **Grain size sets the finish.** "PEI powder from 100-250 mesh … produce a frosted effect, and the finer PEI powder from 300-500 mesh could make the surface … more smooth and silky". [SOURCE: [ttindustrygroup.com: Milled PEI powder a versatile coating solution for 3D printer plate bed and SLS applications](https://ttindustrygroup.com/milled-pei-powder-a-versatile-coating-solution-for-3d-printer-plate-bed-and-sls-applications)] SABIC lists PEI coating powders at D50 = 60 µm and 17 µm (D90 = 94 µm and 26 µm). [SOURCE: [PCI Magazine: Kim Ly, CTT presentation (PDF)](https://www.pcimag.com/ext/resources/Events/CTT/presentations/Kim-Ly.pdf)] Textured PEI plates carry about 0.075 mm of sprayed powder. [SOURCE: [additiveinn.com: Bambu build plate](https://www.additiveinn.com/store/bambu-build-plate)]
- **Likely sequence [INFERENCE]:**
  1. A satin (coarser) PEI coat goes on the steel.
  2. A reusable cut stencil is laid on top.
  3. A glossy (finer or flowing) PEI powder goes through the openings. The order might be reversed.
  4. The sheet is cured.
  - If Prusa follows the coater's "matte first, mask, then gloss" recipe [SOURCE: sundial], the stencil material (frame colour) stays satin and the openings turn glossy. [INFERENCE, low confidence]
- **The stencil is probably free-standing and reusable** (laser-cut, photo-etched or waterjet metal, or a high-temperature film), not adhesive vinyl or a mesh screen. [INFERENCE, medium-high] Reasons:
  - PEI's Tg is 217 °C [SOURCE: [SABIC Material Finder: PEI datasheet](https://materialfinder.sabic-specialties.com/document-download/69d81a01-36d8-eb11-810a-005056857ef3)]. Common masking tapes are rated to 204 °C (polyester, 1 h) or 260 °C (polyimide). [SOURCE: viadon; [multimedia.3m.com: 3M polyimide film tape 5413 TDS (PDF)](https://multimedia.3m.com/mws/media/136011O/3m-polyimide-film-tape-5413-tds.pdf)]
  - Adhesive film with transfer tape, or a mesh-backed screen, can hold islands. A no-islands rule only matters for a stencil that has to hold together on its own. [SOURCE for transfer tape: [uvectors.com: Weeding fine detail how small is too small to cut](https://uvectors.com/blog/weeding-fine-detail-how-small-is-too-small-to-cut); INFERENCE for the conclusion]
  - Reusable masks offer "Repeatable placement accuracy" and "Multi-cycle reuse". Magnetic masks attach to ferrous parts, and the sheet is spring steel. [SOURCE: [htfp.com: Custom silicone magnet masks](https://htfp.com/custom-silicone-magnet-masks/); INFERENCE that Prusa uses one, speculative]
- **Screen printing is not what sets the limit.** Screen-printed lines can be about 121 µm wide [SOURCE: [printing.org: Screen making dobie (PDF)](https://www.printing.org/docs/default-source/printing-technology-docs/screen_making_dobie.pdf)], about 12× finer than 1.5 mm. Prusa already silk-screens its markings [SOURCE: B]. [INFERENCE] So the 1.5 mm floor comes from the stencil, the powder and the print transfer.

---

## 4. Each constraint

### 4.1 Sheet size: 254 × 251 mm (or 241?)

- The contest says "254 x 251 mm", "the exact footprint of the CORE One+ / MK4S print sheet". [SOURCE: C]
- The product page says "Dimensions 254 × 241 mm (CORE One+/MK4S size)". [SOURCE: P]
- Both say the sheet fits CORE One+, MK4S and older printers with the MK52 heatbed. [SOURCE: C, P]
- [INFERENCE, medium] 254 × 241 is the long-standing MK52 sheet outline, including the front tabs and the locating notches. 251 is most likely a one-digit typo, or it might include the handle tab. Under §8.1 Prusa can rescale or crop either way, but which number applies is unconfirmed.
- [INFERENCE] "Without extending past the edges" follows from the stencil being the size of the blank. Anything outside would be overspray onto the edges or the back.
- [INFERENCE] The real sheet has rounded corners, notches and a handle. The rule describes a bounding rectangle, and Prusa will probably mask the handle and logo area anyway.

### 4.2 Solid, uncut 5 mm frame

- **It anchors the stencil.** Every bridge needs something to connect to. "Add a rectangle around your design, to ensure you have a suitable amount of material around the stencil". [SOURCE: [help.ponoko.com: Designing for stencils](https://help.ponoko.com/en/articles/4849326-designing-for-stencils)] "a design sliced by the sheet edge leaves half-bridges that hold nothing. A solid frame around the panel … prevents it". [SOURCE: [kraftdxf.com: Bridge width laser cutting](https://kraftdxf.com/guides/bridge-width-laser-cutting)] Islands need "a bridge connecting it back to the frame". [SOURCE: [freestencilmaker.com: Laser cut stencils](https://freestencilmaker.com/blog/laser-cut-stencils)]
- **It makes the stencil stiff.** A closed ring makes a lacy sheet rigid and flat for lifting, placing and cleaning on every cycle. [INFERENCE, high]
- **It seals the perimeter.** "pressing all edges firmly to prevent powder from creeping underneath". [SOURCE: sundial] A continuous band gives a seal line all the way round. [INFERENCE, medium-high]
- **It hides edge effects.** Flat parts get "heavier buildup [at] the edges … what looks like a picture frame". [SOURCE: [prismaticpowders.com: Picture framing powder coating effect](https://www.prismaticpowders.com/knowledge-base/38/picture-framing-powder-coating-effect)] Electrostatic coating also suffers "the edge effect and the Faraday cage effect". [SOURCE: [ScienceDirect: Journal of Electrostatics, S0304388615300243](https://www.sciencedirect.com/science/article/abs/pii/S0304388615300243)] A 5 mm band with a uniform finish keeps the pattern out of that zone. [INFERENCE, medium]
- **It absorbs placement error.** A 5 mm margin absorbs stencil-to-blank placement error and keeps slivers off the rounded corners and notches. Defects "outside the printing area" are tolerated. [SOURCE: B; INFERENCE, medium]
- **Why 5 mm in particular:** it is about 3× the minimum feature size, a round engineering margin. Prusa says nothing about how it was chosen. [INFERENCE]

### 4.3 No islands

- **The classic stencil failure.** "An island is a piece of metal completely surrounded by cuts — the middle of a letter 'O' … the only acceptable count is zero." [SOURCE: kraftdxf] "The centers of letters will be lost if they are not connected … The width of the bridge should be equal to the thickness of the material." [SOURCE: [help.ponoko.com: How do I design for laser cut metal](https://help.ponoko.com/en/articles/3204835-how-do-i-design-for-laser-cut-metal)] Loose pieces can also tip into the cutting head during cutting. [SOURCE: kraftdxf]
- **By process:**
  - Laser, etch and waterjet stencils lose islands outright. [SOURCE: kraftdxf, freestencilmaker, ponoko; [fabflow.app: Waterjet cutting complete engineering guide](https://www.fabflow.app/blog/waterjet-cutting-complete-engineering-guide); INFERENCE for etching]
  - Vinyl or film masks can keep islands, but every piece has to be weeded and placed by hand on every part. "use tweezers or a craft knife to remove small stencil pieces". [SOURCE: sundial; INFERENCE for the cost at volume]
  - Screens keep islands because the mesh carries them. So the existence of this rule is evidence the stencil is not mesh-backed. [INFERENCE]
- **Which colour is material.** The rules never say which colour is black or white. [SOURCE: C, by absence] They do call the frame "solid, uncut" and say shapes must connect to "the surrounding material". So **the frame colour is the material**, and the no-islands rule applies to that colour only. [INFERENCE, high]
  - The project draws the frame black, which makes black = material and white = cut. That is consistent with the rules. [INFERENCE, medium on what Prusa expects]
  - Openings (the cut colour) may be any number of separate holes. [INFERENCE, high]
- **Corner-only contacts don't count.** "A bridge is measured at its narrowest point." [SOURCE: kraftdxf] Two material regions that touch only at a vertex (diagonal pixels) have a zero-width bridge, so they are separate. Connectivity must be 4-connected, and every neck must also be ≥ 1.5 mm wide. [INFERENCE, high]

### 4.4 Minimum 1.5 mm feature and 1.5 mm gap

The rule sets the same floor for both colours, but different physics binds each one.

**Stencil-thickness rules of thumb (feature ≥ k × thickness T):**

| Source | Rule | T allowed by 1.5 mm features |
|---|---|---|
| Etchit (photo-etch) | holes/slots ≥ 1.1 T; webs ≥ 1.25 T [SOURCE: [etchitmn.com: Etching design guide](https://www.etchitmn.com/etching-design-guide)] | ≈ 1.2–1.35 mm |
| Ponoko (laser metal) | positive features ≥ 1 T; holes ≥ 1.5 T [SOURCE: ponoko metal] | ≈ 1.0 mm |
| KraftDXF (decorative panels) | bridge ≥ 2 T [SOURCE: kraftdxf] | ≈ 0.75 mm |
| FabFlow / Action Stainless (waterjet) | slot ≥ 1.5 × kerf (≥ 1.5 mm for a 1.0 mm tube); web ≥ 1 T [SOURCE: fabflow; [actionstainless.com: Designing parts for waterjet cutting kerf taper and minimum feature size](https://www.actionstainless.com/designing-parts-for-waterjet-cutting-kerf-taper-and-minimum-feature-size)] | 1.5 mm is exactly the waterjet slot floor |

[INFERENCE, medium] All of these fit a rigid reusable stencil of about 0.5–1 mm steel.

**Kerf and heat:**

- Laser kerf on thin stencil sheet is about 0.1–0.3 mm. Every opening gets bigger and every bridge gets thinner, so "keep bridges and thin strips at least 1mm wide, and more on large stencils that'll be handled a lot". [SOURCE: freestencilmaker]
- Narrow bridges "melt or burn back" and twist as they cool, and dense patterns are cut into already-hot metal. [SOURCE: kraftdxf]
- A full 254 mm dense stencil is exactly that worst case. Flatness matters because any lift lets powder in. [INFERENCE]

**Durability:**

- Thin bridges "snap under a wire brush or a careless lift". [SOURCE: kraftdxf] Masks are rated for "intermittent heat", and thin polyimide "may break when pulled off". [SOURCE: viadon]
- Going past the DFM limits is possible "but with a reduction in yield percentage". [SOURCE: etchit] [INFERENCE] A blanket contest rule avoids a DFM round for every entry.

**Powder at mask edges (mainly the gap rule):**

- Build-up "against the stencil edges … create[s] a raised border". [SOURCE: sundial] Against masks this is called "bridging". [SOURCE: [echosupply.com: Masking experiments powder build up around caps](https://www.echosupply.com/blog/masking-experiments-powder-build-up-around-caps/)]
- In recesses, charged powder above the recess repels incoming powder. [SOURCE: [vitracoat.com: VCTB20212 The Faraday Cage Effect UPDATED (PDF)](https://vitracoat.com/wp-content/uploads/2021/08/VCTB20212-The-Faraday-Cage-Effect-UPDATED.pdf)]
- From sandblast resist: "you cannot blast a line deeper than it is wide". [SOURCE: [graphics-pro.com: What is the relationship between line quality and photoresist thickness](https://graphics-pro.com/what-is-the-relationship-between-line-quality-and-photoresist-thickness/)] [INFERENCE, medium] By analogy, an opening narrower than about the stencil thickness fills unevenly.
- Creep: thin webs lift, and powder gets "underneath". [SOURCE: sundial; echosupply]

**Scale check:**

- PEI grains: D90 ≈ 26–94 µm [SOURCE: SABIC pdf]. Generic powders: D50 30–45 µm; films 60–80 µm [SOURCE: sundial pages, via search summary].
- So 1.5 mm is about 15–60 grains across and about 20× the film thickness. That leaves room for an edge ridge without the gap closing; 0.3 mm would not. [INFERENCE, medium]

**Film masks, if Prusa used one:**

- Standard vinyl detail ≥ 1 mm (premium about 0.5 mm). [SOURCE: uvectors] Ponoko plastic stencil bridges ≥ 1 mm. [SOURCE: ponoko stencils] Thick resist is "Harder to weed on intricate patterns". [SOURCE: [artglasscut.com: Sandblast resist film thickness guide](https://artglasscut.com/sandblast-resist-film-thickness-guide/)]
- So 1.5 mm is a margin above the usual 1 mm floor. [INFERENCE]

**First-layer transfer:**

- The PrusaSlicer first-layer extrusion width for a 0.4 mm nozzle is about 0.5 mm (0.42 mm on MK3). [SOURCE: [Prusa forum: PrusaSlicer 2.9.4 default first layer width for MK3.5 and MK4](https://forum.prusa3d.com/forum/prusaslicer/prusaslicer-2-9-4-default-value-for-first-layer-width-for-mk3-5-and-mk4) — user forum]
- So 1.5 mm is about 3 lines. Much narrower, and the gloss/satin edge falls inside a single line and reads as noise. [INFERENCE, medium]

**Overall:** high confidence that 1.5 mm is a deliberate floor for both colours. Medium confidence on which mechanism actually binds. Best guess: stencil web strength for the material, and powder shadowing and edge build-up for the gaps, with first-layer visibility as a second check. [INFERENCE]

### 4.5 Repeating, all-over pattern (rule 4.4, first bullet)

- **Registration tolerance.** An all-over pattern has no "correct" centre, so a small X/Y offset, or a rotated or mirrored stencil on the second face, is invisible. A centred logo shows 1–2 mm of misregistration against the sheet outline. Placement prints are known to "increase your costs". [SOURCE: [thefashionbusinesscoach.com: Prints](https://thefashionbusinesscoach.com/blog/prints); INFERENCE, high]
- **Double-sided.** Two designs, one per face (§6.1). [SOURCE: C] [INFERENCE] Each face is coated separately, so placement errors add up. An all-over pattern tolerates that.
- **Resizing and cropping.** §8.1 allows "resize". [SOURCE: C] Prusa makes satin sheets for MK4/CORE One, XL, MINI and CORE One L. [SOURCE: Prusa KB satin] [INFERENCE, medium-high] A tileable pattern crops to any outline; a centred illustration does not.
- **Prints go anywhere on the bed.** The sheet "supports a vast variety of materials" [SOURCE: C] as a general-purpose surface. Every print should pick up some of the motif, wherever it is placed. [INFERENCE, high]
- **Process uniformity.** An even open-area fraction gives even powder loading and film build. Thickness differences show as shades: "thinner areas will be lighter". [SOURCE: [wiki.artisansasylum.com: Powder Coating Beginner's Guide (PDF)](https://wiki.artisansasylum.com/images/8/88/Powder_Coating_Beginner's_Guide.pdf), via search snippet] It also gives the stencil even stiffness and heat behaviour. [INFERENCE, medium]
- **Yield.** A defect in a repeating motif is less noticeable. [INFERENCE, medium; cf. etchit on yield]

### 4.6 File formats and colour

- Entries are a "black-and-white image" (4.2). Winners supply ".svg, .pdf, .png, or .jpeg" in "high-resolution" (4.5). [SOURCE: C]
- [INFERENCE] Raster formats are accepted, and §8.1 allows "adjust technical parameters", so Prusa probably redraws or vectorises winners for the stencil cutter. Sending a vector (SVG/PDF) avoids ambiguity from scaling or rasterising.
- Polarity is unspecified (§4.3 above). [INFERENCE] Within the 1.5 mm rule either polarity is safe, because both colours share the same minimum. Only the frame and connectivity rules depend on which colour is material, and the frame shows which one that is.

---

## 5. What this means for the project's validator

`src/decor_plate/validate.py` has two validators. `validate_vector()` checks the exact geometry of the pattern (shapely, cut regions = holes plus the sheet outside the material polygons). `validate()` checks a boolean mask (True = material). The CLI requires both to pass before it writes any file. The constants live in `spec.py`: `SHEET_WIDTH_MM = 254`, `SHEET_HEIGHT_MM = 251`, `FRAME_MM = 5`, `MIN_FEATURE_MM = MIN_GAP_MM = 1.5`. The sheet size is the default of the CLI's `--sheet WxH` option; the frame and minimum widths are fixed.

### 5.1 What it checks today

| Check | Implementation | Matches rule? |
|---|---|---|
| `vector_frame` | No cut region enters the 5 mm border band | Yes, exactly (0.1 µm tolerance) |
| `vector_connectivity` | No cut region encloses material | Yes. Material is one piece tied to the frame (§4.3) |
| `vector_min_feature` | Webs between cut regions ≥ 1.5 mm; dilating a region by 0.75 mm encloses nothing (no peninsula on a sub-1.5 mm neck); closing by 0.75 mm adds no thin tongue (convex corners ≥ ~63° tolerated) | Yes, exactly |
| `vector_min_gap` | Every cut region erodes by 0.75 mm to exactly one piece | Yes. Catches slits, hairlines and white necks under 1.5 mm |
| `dimensions` | Mask shape must equal `round(mm × dpi / 25.4)` for the `--sheet` size, the renderer's rounding | A raster sanity check; the sheet size itself comes from `--sheet`, default `spec.py` (see gap 1) |
| `frame` | Every pixel whose centre lies within 5 mm of the edge must be material | Yes, to half a pixel |
| `connectivity` | `ndimage.label` with **4-connectivity**. Material must be one component touching the edge | Yes. Diagonal-only contacts count as separate pieces, as §4.3 requires |
| `coverage` | Material fraction inside the frame must be within `COVERAGE_RANGE` | **Project heuristic, not a contest rule.** It catches empty or solid designs |
| `min_feature` / `min_gap` | Morphological **opening** with a disc of radius `1.5/2 mm − 0.5 px`, on material and on its inverse, judged by four criteria: thick residue (> `max(0.3 r, 1 px)`), reach (hairlines, slits, tethers, pinholes), topology (residue joining two opposite-colour regions) and necks (a component not eroding to exactly one core) | Yes, on both colours, to 1–2 px; the vector checks are the exact ones |
| `uniformity` | **Warning only**: a 4 × 4 tile of the inner area with a material fraction outside `UNIFORMITY_RANGE` | Advisory proxy for "all-over" (§4.5) |

`--validate-dpi` must be at least 300. The production PNG defaults to 635 dpi (25 px/mm), so it is exactly 6350 × 6275 px; the SVG is the cut-safe, authoritative file (overlapping cut shapes dissolved, no background rectangle). `geometry.open_holes` splits holes at sub-minimum white necks instead of letting them through.

The CLI's `--invert` only swaps output colours (material rendered white). Validation always treats the frame colour as material, which is the correct reading of §4.3.

### 5.2 Gaps and risks found

1. **Partly open: which sheet height is right.** The CLI's `--sheet WxH` option (default 254x251) generates and validates any sheet size, so `--sheet 254x241` renders the product-page size and bigger plates such as `--sheet 300x300` work the same way. Which height the contest wants is still unconfirmed; if Prusa confirms 241, change `SHEET_HEIGHT_MM`. [INFERENCE]
2. **Closed: resolution limit of the width checks.** The raster opening still flags only widths 1–2 px under the minimum (a 1.45 mm bar can pass even at 600 dpi), but the exact `vector_min_feature` / `vector_min_gap` checks now catch such near misses. Drawing to 1.6 mm still gives margin against kerf and edge build-up. [INFERENCE]
3. **Closed: frame band tolerance.** The raster band now covers every pixel centre within 5 mm, and `vector_frame` checks the border exactly; a 4.9 mm frame fails.
4. **4- vs 8-connectivity: already correct.** Material uses 4-connectivity, so corner contacts are not bridges. Cut regions are 8-connected in the neck check, so corner-only contacts in gaps fail as necks.
5. **Partly open: the "repeating / covers the whole area" rule.** It is a judgement call, so it stays advisory: the `uniformity` check prints a `[WARN]` for 4 × 4 tiles out of range (centred-logo or empty-quadrant designs) but never fails. [INFERENCE]
6. **Coverage range is arbitrary.** For stencil stiffness and visible contrast, something like 20–80 % is a more realistic design target. Keep the check as a sanity bound and don't present it as a contest rule. [INFERENCE]
7. **Sheet outline.** Notches, rounded corners and the handle aren't modelled. That is fine, because the rule specifies a rectangle. [INFERENCE]
8. **Closed: necks and hairlines.** Material peninsulas on sub-1.5 mm necks, thin tongues, white necks between wide gaps and hairline slits used to slip through the opening; the vector checks and the raster reach/topology/neck criteria now fail them.
9. **Closed: dimension tautology.** `dimensions` used to compare the mask with itself in effect; the raster is now checked against the renderer's rounding and the vector checks use the sheet in mm directly.

---

## 6. Open questions for Prusa (Discord / Facebook post)

1. Is the canvas 254 × **251** mm (contest) or 254 × **241** mm (product page)?
2. Which colour is the stencil material, i.e. which becomes satin and which glossy? Is black = material (the frame colour) correct?
3. Should the 5 mm frame follow the real sheet outline (notches, rounded corners, handle), or just the bounding rectangle?
4. Is 1.5 mm measured on the submitted artwork, or after stencil kerf? Should designers add a margin?
5. Is a vector (SVG/PDF) preferred over PNG for the production file, and at what DPI should a PNG be?
6. Will the design be scaled or cropped for XL, MINI or CORE One L sheets? Should it tile seamlessly at the edges?
7. Is the stencil free-standing metal, and roughly how thick? This would confirm the reason for the 1.5 mm rule.

---

## 7. Sources

**Prusa (primary):**

- Contest post: [Prusa blog: The Decor Sheet contest](https://blog.prusa3d.com/the-decor-sheet-contest-choose-the-next-design-and-win-a-usd-500-voucher/)
- Decor sheet product page: [Prusa e-shop: Decor Satin print sheet set](https://www.prusa3d.com/product/decor-satin-print-sheet-set-1/)
- Powder-coated sheet production (2019): [blog.prusa3d.com: How to print on a powder coated sheet](https://blog.prusa3d.com/how-to-print-on-a-powder-coated-sheet_30178)
- Satin sheet KB article: [help.prusa3d.com: Satin steel sheet](https://help.prusa3d.com/article/satin-steel-sheet_196526)
- PrusaSlicer first-layer width (user forum): [Prusa forum: PrusaSlicer 2.9.4 default first layer width for MK3.5 and MK4](https://forum.prusa3d.com/forum/prusaslicer/prusaslicer-2-9-4-default-value-for-first-layer-width-for-mk3-5-and-mk4)

**Stencil and cutting DFM guides:**

- [kraftdxf.com: Bridge width laser cutting](https://kraftdxf.com/guides/bridge-width-laser-cutting) (workshop practice; the author says no fabricator test cuts were made)
- [freestencilmaker.com: Laser cut stencils](https://freestencilmaker.com/blog/laser-cut-stencils)
- [help.ponoko.com: How do I design for laser cut metal](https://help.ponoko.com/en/articles/3204835-how-do-i-design-for-laser-cut-metal)
- [help.ponoko.com: Designing for stencils](https://help.ponoko.com/en/articles/4849326-designing-for-stencils)
- [etchitmn.com: Etching design guide](https://www.etchitmn.com/etching-design-guide)
- [fabflow.app: Waterjet cutting complete engineering guide](https://www.fabflow.app/blog/waterjet-cutting-complete-engineering-guide)
- [actionstainless.com: Designing parts for waterjet cutting kerf taper and minimum feature size](https://www.actionstainless.com/designing-parts-for-waterjet-cutting-kerf-taper-and-minimum-feature-size)
- [uvectors.com: Weeding fine detail how small is too small to cut](https://uvectors.com/blog/weeding-fine-detail-how-small-is-too-small-to-cut)
- [help.arlon.com: Cut weed minimum size](https://help.arlon.com/cut-weed-minimum-size)
- [artglasscut.com: Sandblast resist film thickness guide](https://artglasscut.com/sandblast-resist-film-thickness-guide/)
- [graphics-pro.com: What is the relationship between line quality and photoresist thickness](https://graphics-pro.com/what-is-the-relationship-between-line-quality-and-photoresist-thickness/)
- [printing.org: Screen making dobie (PDF)](https://www.printing.org/docs/default-source/printing-technology-docs/screen_making_dobie.pdf)

**Powder coating and masking:**

- [viadon.com: Two color powder coating](https://viadon.com/resources/two-color-powder-coating)
- [sundialpowdercoating.com: DIY powder coating multi color techniques](https://sundialpowdercoating.com/articles/diy-powder-coating-multi-color-techniques)
- [echosupply.com: Masking experiments powder build up around caps](https://www.echosupply.com/blog/masking-experiments-powder-build-up-around-caps/)
- [prismaticpowders.com: Picture framing powder coating effect](https://www.prismaticpowders.com/knowledge-base/38/picture-framing-powder-coating-effect)
- [vitracoat.com: VCTB20212 The Faraday Cage Effect UPDATED (PDF)](https://vitracoat.com/wp-content/uploads/2021/08/VCTB20212-The-Faraday-Cage-Effect-UPDATED.pdf)
- [ScienceDirect: Journal of Electrostatics, S0304388615300243](https://www.sciencedirect.com/science/article/abs/pii/S0304388615300243)
- [htfp.com: Custom silicone magnet masks](https://htfp.com/custom-silicone-magnet-masks/)
- [multimedia.3m.com: 3M polyimide film tape 5413 TDS (PDF)](https://multimedia.3m.com/mws/media/136011O/3m-polyimide-film-tape-5413-tds.pdf)
- [wiki.artisansasylum.com: Powder Coating Beginner's Guide (PDF)](https://wiki.artisansasylum.com/images/8/88/Powder_Coating_Beginner's_Guide.pdf) (search snippet)
- [sundialpowdercoating.com: How powder coating powder is manufactured](https://sundialpowdercoating.com/articles/how-powder-coating-powder-is-manufactured) and [sundialpowdercoating.com: How to measure powder coating thickness](https://sundialpowdercoating.com/articles/how-to-measure-powder-coating-thickness) (via search summary)

**PEI materials:**

- [ttindustrygroup.com: Milled PEI powder a versatile coating solution for 3D printer plate bed and SLS applications](https://ttindustrygroup.com/milled-pei-powder-a-versatile-coating-solution-for-3d-printer-plate-bed-and-sls-applications)
- [PCI Magazine: Kim Ly, CTT presentation (PDF)](https://www.pcimag.com/ext/resources/Events/CTT/presentations/Kim-Ly.pdf)
- [SABIC Material Finder: PEI datasheet](https://materialfinder.sabic-specialties.com/document-download/69d81a01-36d8-eb11-810a-005056857ef3)
- [additiveinn.com: Bambu build plate](https://www.additiveinn.com/store/bambu-build-plate)

**Other:**

- [thefashionbusinesscoach.com: Prints](https://thefashionbusinesscoach.com/blog/prints)

**Quality note:** Prusa's sources are primary but say nothing about the stencil's material, thickness or cutting method. The numerical rules come from vendor DFM guides and coater guides. They describe industry practice, not standards.
