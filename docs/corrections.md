---
read_when: handling mistakes reported on the map, changing the report form, the review page (/review), correction jobs in the painting client, or the reports table
---

# Corrections

The painting model sometimes gets a landmark wrong: a fountain's slim stone spire comes out as a
tree. The automatic check compares layout only, so it can't catch this. Corrections close the gap
without anyone typing commands:

1. **A visitor reports it on the map.** "Report a mistake", tap the spot, then pick one of the
   landmarks OpenStreetMap has there or say in a few words what should be there.
2. **You write a hint on the review page**, `/review` (sign in with the site's admin token). The
   page shows the 3D render with the tapped spot, the painting on the map, and a draft hint such as
   "Landmarks, not trees or other objects: a small neo-Gothic stone fountain monument, left." Edit it, then press
   "Have a volunteer try it".
3. **A volunteer's client makes a trial.** It turns the hint into prompt embeddings with the text
   model, uploads them, and "paints" the frame with them.
4. **The automatic check looks at the trial**, as at any painting. A trial that fails goes back to
   wait for another volunteer.
5. **You compare.** The review page shows the trial next to the painting on the map. "Use the trial
   on the map" replaces the painting and keeps the hint for that frame from now on, so later spot
   checks repaint it the same way. "Keep the current one" closes the report.

Nothing reaches the map without that last step, which is also what keeps a dishonest client from
doing harm: nobody can check embeddings by looking at them, but a bad one gives a bad trial.

## Writing a good hint

From the tests in [landmark-hints.md](landmark-hints.md):

- Describe only what the 3D render shows. A hint about something the render doesn't show (on a roof,
  in a courtyard, behind a building) makes the model invent it, usually far too large.
- Say "small", or the model makes the landmark much bigger than it is.
- Say where it is in the picture ("left", "a little below the centre"); the draft does this for you.
- Whether a landmark comes out wrong depends on the view. Only correct frames where you can see the
  mistake.

## Correction jobs in the painting client

Corrections are on by default; `--no-corrections` turns them off. A client takes them only when it
has the text model (about 7.5 GB: the encoder part of `FLUX.2-klein-base-4B`), and it downloads that
only when the server says corrections are waiting (`x-corrections-waiting` on every claim), in the
background while it keeps painting. Computers with less than 16 GB of memory, NVIDIA cards with less
than 10 GB, and disks with less than 10 GB free skip corrections.

The text model and the painting model don't fit in memory together, so for a correction the client
empties the painting model, loads the text model, encodes the hint, unloads it, loads the painting
model again and paints. On a Mac that adds a minute or two.

The server hands out corrections before anything else, to clients that send `corrections: true` with
their claim. The client uploads the embeddings (`PUT /api/correction/<lease>/embeds`; only a
bfloat16 1 x 512 x 7680 safetensors file is accepted, stored as an asset named after its contents)
and then the painting (`PUT /api/result/<lease>`, kind `correction`).

## For an AI assistant, or from the terminal

The same steps, with `--json` for output a program can read:

```bash
uv run pipeline/admin.py reports [--all] [--json]       # what needs doing
uv run pipeline/admin.py report 12 [--json]             # one report; saves its pictures in out/reports/<server>/
uv run pipeline/admin.py report 12 try --hint "Landmarks, not trees or other objects: a small stone fountain monument, left."
uv run pipeline/admin.py report 12 use                  # or keep, or dismiss
```

A prompt to hand an assistant such as Claude Code or Codex:

> Go through the open map corrections of Yet Another Tiny Prague with `uv run pipeline/admin.py
> reports --json` (set YATINYPRAGUE_URL and YATINYPRAGUE_ADMIN_TOKEN for the live site). For each
> report, run `report ID --json` and look at its saved pictures: the 3D render marks where the
> visitor tapped in red and the landmark they picked in blue. If the render really shows a landmark
> there that the painting gets wrong, start a trial with `report ID try --hint "..."`, following
> "Writing a good hint" in docs/corrections.md; otherwise `dismiss` it. For reports whose trial is
> ready (status review), compare the trial with the painting on the map and run `use` only if the
> trial is clearly better and otherwise unchanged; else `keep`. Tell me what you did for each.

## Setting it up on an existing site

```bash
cd coordinator
npx wrangler d1 execute pixel-praha --remote --file schema.sql   # adds the reports and frame_landmarks tables
npm run deploy
cd ..
uv run pipeline/admin.py landmarks                     # the landmarks the report form offers, for every frame
uv run pipeline/admin.py asset client/paint_client.py  # clients that can make corrections
```

Then update the reviewer (`git pull` and `docker compose up -d --build` on its server), so it checks
trial paintings too. If `TURNSTILE_SECRET` and `TURNSTILE_SITEKEY` are set, the report form asks for
the Turnstile check, with the action `report`; either way, one IP address can send 10 reports a day.
