---
read_when: changing the prompt, the prompt embeddings, or what a claim hands out, or writing a hint by hand; for reported mistakes see corrections.md
---

# Landmark hints

The painting model paints what the 3D render looks like. A fountain's thin stone spire in a park
looks like a tree to it, so Kranner's Fountain on Smetanovo nábřeží came out as a large tree. The
automatic check compares the painting's layout with the render, so a mistake like that passes it.

A few words added to that frame's prompt fix it:

> Landmarks, not trees or other objects: a small neo-Gothic stone fountain monument, left.

## What the tests showed

All on the Kranner's Fountain frame, FLUX.2 klein 4B with the pixel-map LoRA, seed 0:

- **The model follows hints closely.** "a neo-Gothic stone monument with a statue" turned the spire
  into a tower several times too tall. Saying "small" brought it back to the size in the render, so
  every description starts with "a small …".
- **A place in the picture is enough.** "a little left of the centre" puts it in the right spot,
  so the words can come from the camera and OpenStreetMap, with no description of the surroundings.
- **A hint for something the render doesn't show makes the model invent it.** A hint for a statue
  "top right", where there was none, gave a large bronze statue standing on a roof. Most landmarks
  OpenStreetMap lists in a frame are in courtyards, on building corners or on roofs, so hints are
  never added automatically: a person picks them while looking at the render.
- **Whether the model gets a landmark wrong depends on the view.** Looking south (`h180_f2_-1`),
  the plain prompt already paints Kranner's Fountain as a dark stone spire, and the hint makes it
  a paler, plainer column. So hints go only on frames where a mistake was seen, after `--preview`.
- **The rest of the frame changes a little** (an average of 8–10 out of 255 per pixel away from the
  landmark), about as much as neighbouring frames already differ where they overlap, which the
  overlap blend hides.

## How to add one

Usually through a visitor's report and the review page: see [corrections.md](corrections.md). To set
a hint on a frame directly, from your own computer:

```bash
uv run pipeline/admin.py hint h180_f2_-1                    # lists the landmarks, marks them on the render
uv run pipeline/admin.py hint h180_f2_-1 --pick 1 --preview # paints it here with and without the hint
uv run pipeline/admin.py hint h180_f2_-1 --pick 1           # sets it for the painters
uv run pipeline/admin.py hint h180_f2_-1 --text "Landmarks, not trees or other objects: ..."   # in your own words
uv run pipeline/admin.py hint h180_f2_-1 --clear
```

The list comes from `pipeline/landmarks.py`: statues, sculptures, monuments, columns, obelisks and
named fountains from the OpenStreetMap extract that `builtup.py` already uses, placed in the frame
with the view's camera and the ground height from the EU-DEM. The marked render is saved in
`out/hints/<server>/<frame>.jpg`. `--preview` needs the painting model and the 8 GB text encoder on
this machine and takes a few minutes on a Mac.

A landmark shows up in several frames, in every view, each with its own place in the picture, so
each frame gets its own hint. Setting one:

1. encodes the prompt plus the hint with the text encoder (`client/paint_client.py
   --export-prompt-embeds FILE --hint TEXT`, kept in `data/embeds/`),
2. uploads it as an asset named after its hash, about 8 MB,
3. stores the hint and the asset's name on the frame (`PUT /admin/hint/<frame>`).

A claim for that frame then carries `hint` and `embeds_url`. The main map's client downloads that
frame's embeddings instead of using the plain prompt's; the GPT version's prompt gets the hint
added to its end. An accepted frame goes back in the queue and is painted again; the map keeps
the old painting until the new one is accepted. Spot checks repaint with the same hint, so they
still compare like with like.

## Updating an existing database

Clients from before hints can't use them, so the pipeline name now ends in `+hints` and older
clients are asked to update.

```bash
cd coordinator
npx wrangler d1 execute pixel-praha --remote --file hints-migration.sql   # once
npm run deploy
cd ..
uv run pipeline/admin.py asset client/paint_client.py
```
