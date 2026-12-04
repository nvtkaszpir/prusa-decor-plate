# Testing a pattern with a paper printer before it becomes a Decor Sheet

Can a black-and-white pattern be printed on an ordinary office printer, placed on the 3D printer's bed, and
used for a short (2-layer) test print to see whether, and how, the pattern shows on the underside of the print?
This page collects the findings. Claims are tagged **[SOURCE]** (with a link) or **[INFERENCE]** (reasoning, not
yet tested).

## What actually transfers on a Decor Sheet

The Decor Sheet pattern is not ink. It is a difference in surface finish: satin and glossy areas created in the
powder coating through a stencil. [SOURCE: [contest post](https://blog.prusa3d.com/the-decor-sheet-contest-choose-the-next-design-and-win-a-usd-500-voucher/),
[product page](https://www.prusa3d.com/product/decor-satin-print-sheet-set-1/)] The first layer replicates the
surface it is printed on, so the bottom of the print ends up glossy in some places and matte in others.
A meaningful test surface therefore needs the same thing: a matte/glossy pattern, ideally with (almost) no
height step. See [Constraints](constraints-reverse-engineering.md) for how the stencil is likely made.

## Options compared

| Method | What appears on the bottom of the print | Fidelity to the real sheet |
|---|---|---|
| Plain paper (inkjet or laser) on the bed, print on top | The plastic welds into the paper fibres and the paper stays stuck to the print. Ink and toner add essentially no relief, so the bottom shows paper, not the pattern. [INFERENCE] | Not useful, except as a scale and placement check |
| Paper under the steel sheet | Nothing; the sheet hides it | None |
| **Laser print on laser-safe transparency film, print onto the film** | The film is glossy and the toner areas are slightly raised and matte, so you get a gloss/matte imprint. With hot PLA the toner also comes off onto the print as black (toner transfer). [SOURCE: [Hackaday 2022](https://hackaday.com/2022/09/27/add-full-color-images-to-your-3d-prints-with-toner-transfer/), [thzinc 2026](https://thzinc.com/2026/09/11/a-laser-printer-and-a-3-d-printer-share-a-sheet-of-transparency-to-make-business-cards.html)] | Good, and the only route that needs just an office printer |
| **Glossy tape cut to the pattern and stuck on the satin sheet** (Kapton/polyimide or thin PET film, cut with a vinyl/craft plotter from the SVG, or a coarse pattern cut by hand) | Glossy where the tape is, satin elsewhere [INFERENCE] | Closest to the real sheet, apart from the tape's height step (about 0.05–0.07 mm) |

Toner transfer (the colour coming off onto the print) is optional: it is a side effect of printing PLA hot onto
toner. The gloss/matte imprint is the part that corresponds to the Decor Sheet.

[INFERENCE] The no-islands rule matters for the tape method too: every piece of tape has to be stuck down, but
loose islands simply stay where they are placed.

## Procedure (transparency film)

### 1. Make a 1:1 test crop

The full design is 254 × 251 mm and does not fit on A4 (210 × 297 mm); a test does not need all of it. The
production PNGs are 600 dpi (the DPI is stored in the file), so 100 mm is 2362 px. This writes a PDF whose page is
exactly 100 × 100 mm (on a MINI, sizes up to about 170 mm fit the bed):

```sh
uv run python -c "
from PIL import Image, ImageOps
im = Image.open('out/final/maze.png'); s = 2362
x, y = (im.width - s)//2, (im.height - s)//2
ImageOps.mirror(im.crop((x, y, x+s, y+s)).convert('L')).save('test-100mm.pdf', resolution=600)"
```

- The image is mirrored because the bottom of the print shows it reversed; this only matters for asymmetric
  designs.
- Print at **Actual size / 100 %**, not "fit to page", on transparency film rated for laser printers (ordinary
  film melts in the fuser).
- Check the scale with a ruler before going further.

### 2. Fix the film to the sheet

Following [thzinc's method](https://thzinc.com/2026/09/11/a-laser-printer-and-a-3-d-printer-share-a-sheet-of-transparency-to-make-business-cards.html):
use a smooth sheet, a thin layer of glue stick and water underneath, push out the bubbles with a dry paper towel,
then tape the edges outside the print area. The film has to lie completely flat. Toner side up: it must face the
print.

### 3. Account for the film's thickness

The right adjustment depends on how the printer finds the bed:

- **Inductive probe (MINI/MINI+ M.I.N.D.A./SuperPINDA, MK3 family):** the probe senses the steel, not the film
  [SOURCE: [Mesh bed leveling](https://help.prusa3d.com/article/mesh-bed-leveling_112163)], so the nozzle is placed
  as if the film were not there. Raise Live Adjust Z by the film thickness (about 0.1 mm; measure your film),
  otherwise the nozzle drags through the film. [INFERENCE]
- **Load cell (MK4/S, CORE One family, XL):** the nozzle itself touches the surface
  [SOURCE: [Mesh bed leveling](https://help.prusa3d.com/article/mesh-bed-leveling_112163)], so it measures on top
  of the film automatically. [INFERENCE] The hot nozzle may smudge toner where it probes, and tape edges under a
  probe point read as bumps: keep both outside the area being printed.

### 4. Test object

In PrusaSlicer add a box shape of 100 × 100 × 0.4 mm: two 0.2 mm layers, fully solid. A 0.6 mm (three-layer)
version is easier to peel off without bending.

### 5. Settings

- **If you want the toner to transfer (optional):** PLA first layer at about 230 °C, bed at 75 °C, and let the
  print cool on the film before removing it. [SOURCE: [thzinc 2026](https://thzinc.com/2026/09/11/a-laser-printer-and-a-3-d-printer-share-a-sheet-of-transparency-to-make-business-cards.html)]
  He also raised flow by about 40 %, which may be too much for a large solid square.
- **If you want only the gloss/matte imprint:** normal temperatures, or PETG, which picks up less toner.
  [INFERENCE, untested]

### 6. Evaluate

Look at the bottom of the print under light at a shallow angle. That is how the Decor Sheet's satin/gloss contrast
shows. Compare the 1.5 mm features and gaps with the larger ones: they show whether a pattern at that scale is
still readable.

## Caveats

- **Toner transfer is usually patchy at first:** thzinc's first prints had large white patches until he raised
  the temperatures and let the prints cool on the film.
  [SOURCE: [thzinc 2026](https://thzinc.com/2026/09/11/a-laser-printer-and-a-3-d-printer-share-a-sheet-of-transparency-to-make-business-cards.html)]
- **Paper and film can burn.** Paper ignites at roughly 230 °C and the bed only reaches 60–75 °C, so the risk is
  low, but stay with the printer for this test. [INFERENCE]
- **This only approximates the real sheet.** The powder coat's grain and gloss differ from toner on film or tape on
  satin. The test shows whether a pattern at 1.5 mm scale is visible on the bottom of a print, not exactly how it
  will look. [INFERENCE]

## Sources

- Prusa Research, *The Decor Sheet contest*:
  [Prusa blog: The Decor Sheet contest](https://blog.prusa3d.com/the-decor-sheet-contest-choose-the-next-design-and-win-a-usd-500-voucher/)
- Prusa Research, *Decor Satin print sheet* product page: [Prusa e-shop: Decor Satin print sheet set](https://www.prusa3d.com/product/decor-satin-print-sheet-set-1/)
- Prusa Knowledge Base, *Mesh bed leveling — automatic surface detection*:
  [help.prusa3d.com: Mesh bed leveling](https://help.prusa3d.com/article/mesh-bed-leveling_112163)
- Hackaday, *Add Full-Color Images To Your 3D Prints With Toner Transfer* (2022), Coverton's method:
  [hackaday.com: Add full color images to your 3D prints with toner transfer](https://hackaday.com/2022/09/27/add-full-color-images-to-your-3d-prints-with-toner-transfer/)
- thzinc, *A laser printer and a 3D printer share a sheet of transparency to make business cards* (2026):
  [thzinc.com: A laser printer and a 3D printer share a sheet of transparency to make business cards](https://thzinc.com/2026/09/11/a-laser-printer-and-a-3-d-printer-share-a-sheet-of-transparency-to-make-business-cards.html)
- Hackaday, *Dress Up Your 3D Prints With Toner-Transfer Labels* (2025), the paper + acrylic-medium alternative:
  [hackaday.com: Dress up your 3D prints with toner transfer labels](https://hackaday.com/2025/01/02/dress-up-your-3d-prints-with-toner-transfer-labels/)
