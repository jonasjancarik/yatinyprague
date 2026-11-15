---
read_when: changing the painting prompt or the LoRA strength, or trying to change the paintings' colours or how closely they follow the render
---

# Experiment: a stricter prompt and a weaker LoRA

**This is an experiment, not part of the map.** It was tried on 13 November 2026, after reading
how [isometric-cities](https://github.com/Statecraft-Labs/isometric-cities) words its prompts. The
map still paints with prompt A.

## What was tried

The two seam test blocks from `docs/seams-and-water.md` (`h0` i −1…2, j −1…0, and `h270` i −2…0,
j 0…2) and the Kranner's Fountain frame `h180_f2_-1`, painted with the FastCello LoRA exactly as
the client does (4 steps, guidance 1, seed 0). Prompt A's paintings came out pixel for pixel the
same as the earlier seam test's, so the prompt was the only thing that differed.

| | Prompt |
|---|---|
| A | today's: "Repaint this 3D map render as mgwarm warm pixel-art map, keeping every road, building and tree in place" |
| B | "… Every building keeps its exact footprint, height, roofline and roof colour; every road, tree and open space stays where it is" |
| C | B, then "Terracotta tile roofs and pale plaster facades, delicate outlines in deeper shades of each local colour" |
| D | A, then ", with terracotta tile roofs and pale plaster facades" |

## Results

| | Lines up with the render (avg / worst) | Colour change | Different from A | Neighbours disagree (h0 / h270) |
|---|---|---|---|---|
| A | 0.864 / 0.763 | 0.115 | | 0.099 / 0.119 |
| B | 0.866 / 0.765 | 0.112 | 0.025 | 0.100 / 0.120 |
| C | 0.860 / 0.775 | 0.105 | 0.045 | 0.112 / 0.130 |
| D | 0.861 / 0.753 | 0.107 | 0.033 | 0.101 / 0.125 |

All 68 paintings passed the reviewer's checks. "Different from A" is the mean absolute difference
from prompt A's painting of the same frame (0–1). The other columns are explained in
`docs/seams-and-water.md`.

- **The prompt is a weak lever.** With 4 steps and guidance 1, the render and the LoRA decide
  almost everything. B is A with a few pixels moved. Side by side at full size, the four can hardly
  be told apart.
- **Wording about roof colour doesn't keep roof colour.** The render's roofs are a mix of reds,
  browns and greys. Every prompt paints them a fairly even saturated orange, and the river dark
  green. That is FastCello's own look.
- **Naming materials makes neighbours disagree more** (C and D). The paintings differ more from
  each other in their overlap, without matching the render better.

So the prompt stays as it is, and nothing needs repainting. To change how much of the render's own
colour survives, other levers are more likely to work: the LoRA's strength (isometric-cities uses
its pixel-art LoRA at 0.7; the client loads FastCello at full strength), or the per-LoRA colour
settings in `project.json` `"tone"`.

## LoRA strength

The same frames on 15 November, with today's prompt and FastCello at less than the client's full
strength (isometric-cities runs its LoRA at 0.7):

| Strength | Lines up with the render (avg / worst) | Colour change | Different from full | Neighbours disagree (h0 / h270) | Fine detail | Warmth | Saturation |
|---|---|---|---|---|---|---|---|
| 1.0 (A) | 0.864 / 0.763 | 0.115 | | 0.099 / 0.119 | 22.1 | 66.7 | 113 |
| 0.85 | 0.865 / 0.746 | 0.119 | 0.029 | 0.092 / 0.112 | 21.2 | 72.9 | 118 |
| 0.7 | 0.865 / 0.714 | 0.127 | 0.055 | 0.084 / 0.104 | 19.7 | 80.7 | 126 |
| 0.55 | 0.863 / 0.679 | 0.136 | 0.079 | 0.077 / 0.095 | 17.7 | 89.2 | 136 |

All passed the reviewer's checks. Fine detail is the mean brightness change between neighbouring
pixels, warmth the mean of red minus blue, saturation the mean HSV saturation (0–255).

- **A weaker LoRA doesn't bring the render's colours back.** The roofs stay orange, and the whole
  picture turns warmer, yellower and more saturated, which is the opposite of what the map's tone
  settings correct for FastCello (warmth −75). The colours move further from the render, not
  closer.
- **It loses crispness.** Outlines soften and fine detail drops by a fifth at 0.55. The worst frame,
  `h270_f-2_1` (around Jungmannovo náměstí), went from 0.80 to 0.68 lines-up, with a hazy golden
  cast over the whole frame.
- **Neighbours agree more, but mostly because there's less detail to disagree about.** Disagreement
  falls by about a fifth at 0.55, roughly in step with the lost detail; the colour part of it gets
  slightly worse.

So the client keeps FastCello at full strength. The even orange roofs belong to the LoRA itself; a
different LoRA, or the `"tone"` settings, are the remaining ways to change them.

## Running it again

```bash
uv run experiments/prompts/paint_prompts.py   # about 75 s a painting on an M5 Mac
uv run experiments/prompts/score.py
```

Strength variants are S85, S70 and S55 in `paint_prompts.py`. Paintings, `scores.json`, sheets (`sheets/<frame>.jpg`: render, then each prompt) and stitched
blocks go to `out/prompts/`. Edit `PROMPTS` in `paint_prompts.py` to try others; paintings already
made are kept.
