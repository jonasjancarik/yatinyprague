---
read_when: changing how paintings are joined into the map (seam fade, water colour, tone), comparing LoRAs or prompts, or deciding how to spend OpenAI credit on training
---

# How the frames join: seam fade and river colour

Findings from a test on 11–12 November 2026, and the two changes that came out of it. The
illustrated version, with close-ups of every seam, is the "Prague Seam Test" report page
(https://claude.ai/artifact/EYgsSkJs4hXZcxeFMpxT4w, private to the organiser).

## The test

Two blocks of the city centre were painted three ways and joined with different blends:

- **Blocks:** the north view `h0`, frames i −1…2 and j −1…0 (4 × 2, along the river by the
  Rudolfinum and across the Old Town), and the west view `h270`, frames i −2…0 and j 0…2 (3 × 3,
  New Town).
- **Painters:** the mndf LoRA, the FastCello LoRA (both on this Mac with the client's settings,
  4 steps, seed 0), and GPT at the GPT version's 2048 px. The GPT paintings cost $2.04 of OpenAI
  credit (17 frames at $0.12).
- **Checks:** all 51 paintings passed the reviewer's checks.

`pipeline/seam_eval.py FOLDER` produces every score below for any folder of paintings named by
frame id. It also writes stitched blocks and close-ups of the worst seams, so a new LoRA, prompt
or fade can be compared the same way before it goes on the map.

## Seam fade: 64 px

Neighbouring frames overlap by 256 px. The map used to blend across all of it, so wherever two
paintings drew something slightly differently, both versions showed at half strength: windows
and roof edges drawn twice. With a short fade (the "hemming" from Justin Chavez's Isometric SF
write-up), each painting stays whole up to the middle of the overlap and the change happens
within a few dozen pixels there.

| Painter | Block | Disagreement | Detail kept: whole overlap / 64 px / 32 px | Line at the seam: whole / 64 / 32 |
|---|---|---|---|---|
| mndf | north 4×2 | 0.092 | 0.92 / 0.98 / 0.99 | 1.00 / 1.02 / 1.03 |
| mndf | west 3×3 | 0.128 | 0.90 / 0.98 / 0.99 | 1.00 / 1.01 / 1.02 |
| FastCello | north 4×2 | 0.099 | 0.89 / 0.97 / 0.99 | 1.00 / 1.02 / 1.03 |
| FastCello | west 3×3 | 0.119 | 0.88 / 0.97 / 0.99 | 0.99 / 1.00 / 1.01 |
| GPT | north 4×2 | 0.184 | 0.90 / 0.98 / 0.99 | 0.99 / 1.00 / 1.02 |
| GPT | west 3×3 | 0.195 | 0.89 / 0.97 / 0.99 | 0.99 / 1.01 / 1.02 |

- **Disagreement** is how different two neighbours are in their overlap (mean absolute
  difference, 0–1).
- **Detail kept** is the edge strength of the joined overlap against the paintings' own, where
  1.00 means nothing was washed out.
- **Line at the seam** is how much the picture changes across the middle of the seam against
  each painting alone. A hard cut scores 1.12–1.19; near 1.00 nothing shows.

The 64 px fade went live with `seam_fade_px: 64` in `project.json`. 32 px keeps a little more
detail but moves towards a visible line, and looked the same in close-ups. 64 px leaves room for
colour differences between machines, which haven't been measured.

GPT redraws rather than traces, so its neighbours disagree about twice as much. The short fade
still hides it, though a road can show a small jog where frames meet.

## River colour: one shade per painter

Buildings hide small colour differences between frames; wide flat water doesn't. Each painting
picks its own shade for the Vltava, and no fade can hide a colour change across the river.
`pipeline/water.py` now evens out every painting's water before the tiles are blended:

1. **Where the water is:** OpenStreetMap's water areas, drawn through the frame's camera. The
   Vltava drops at its weirs, so each painting is matched against water heights from 176 to
   196 m, and the one that lines up best with the painted water is kept. On the test block the
   outlines landed on the painted banks within a few pixels, at about 186 m.
2. **Which pixels:** only pixels inside that area that are close in colour to the painting's own
   water. Bridges, boats and the banks keep their colours.
3. **The colour:** the water's slowly changing shade (over about 40 px) is replaced with one
   colour per painter; ripples and waves stay as painted. Frames with only a little water, or
   where the painting doesn't show water where OSM has it, are left as painted.

Colour difference between neighbours, measured only on water:

| Painter | As painted | Evened out |
|---|---|---|
| mndf | 0.04–0.07 | under 0.01 |
| FastCello | 0.01–0.07 | under 0.01 |
| GPT | 0.02–0.06 | about 0.02 (its wave texture, not its colour) |

The colours live in `project.json` under `"water"` as CIELAB values, keyed by part of the
painting's pipeline name (`mndf-pixel`, `fastcello`, `gpt-image`). The coordinator's frame list
says which pipeline painted each accepted painting, so a map with paintings from several painters
gives each its own colour. A painter with no colour set keeps its water as painted. To measure a
colour, paint a block with river in it and run:

```bash
uv run pipeline/water.py measure out/some-paintings
```

The tile builder evens each painting once and keeps the result next to the original in
`data/map/<server>/paintings/`. The tone adjustment in `project.json` `"tone"` is applied after
that.

## The painters

| Painter | Look | Lines up with the render (avg / worst) | Colour change (avg / worst) |
|---|---|---|---|
| mndf | bright and saturated, blue river | 0.84 / 0.73 | 0.108 / 0.082 |
| FastCello | warm, slightly sepia, dark green river | 0.86 / 0.76 | 0.115 / 0.101 |
| GPT | crisp, most detail, dark outlines | 0.76 / 0.66 | 0.130 / 0.094 |

The two LoRAs join equally well, so the choice between them is about the look. The main map now
paints with FastCello. In one close-up FastCello painted made-up lettering onto a plain facade,
so watch for that.

## Training our own LoRA on GPT paintings: no

OpenAI's Services Agreement (effective 1 January 2026) forbids using output "to develop
artificial intelligence models that compete" with OpenAI's services. The only exceptions are
private classifiers and embeddings, and fine-tuning OpenAI's own models. A Prague painting LoRA,
handed to every volunteer, would replace calls to their image API, which is what the GPT version
makes.

The money would otherwise suffice. About 1,600 frames at $0.12 is close to the ~2,000 pairs
Marcelo Eduardo used for his best klein LoRA (rank 32, learning rate 1e-4, 1024 px with flips,
6,500 steps, about 2.5 hours on one rented GPU). Two better options:

- **Spend the credit painting the GPT version of the map.** $197 buys about 1,600 frames, the
  whole inner ring (598 frames) in nearly three views. The credit expires on 11 December 2026.
- **For a LoRA we fully own:** repaint a few hundred IPR renders with an open model whose output
  carries no restrictions, such as Qwen-Image-Edit-2511 (Apache 2.0). Check them by eye and train
  klein 4B on those. Try 20–30 frames first to see whether the style is good enough; rented GPU
  time for a few rounds would be about $20–60.

## Not checked yet

- **Other devices:** paintings made on NVIDIA cards, against those from Macs.
- **Other ground:** forests, fields and suburbs. Both test blocks are in the city centre, and
  only the north block has river.
- **Water heights:** the full length of the Vltava. The height fitting was tested on one stretch
  only.
- **Zoomed out:** how the fade and the river look at the live map's lower zoom levels.
