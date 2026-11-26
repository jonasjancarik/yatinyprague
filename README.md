# Yet Another Tiny Prague

An illustrated bird's-eye map of Prague, painted frame by frame on volunteers' computers. There are
a few tiny Pragues already; this is the one anyone can help paint. The repo, folder and reviewer
are called `yatinyprague`, and so are the painters' files (`~/.config/yatinyprague`,
`~/.cache/yatinyprague`) and the `YATINYPRAGUE_*` settings. Only the Cloudflare Worker, its
databases and storage bucket keep the older name `pixel-praha`, because the live data is in them.

The method follows Marcelo Eduardo's [pixel LoRA experiments](https://marceloeduardo.com/pixel-lora-training.html):
render the real 3D city from one fixed game-style camera, then have an image model repaint every
2048 px frame as an illustration. Two things differ:

- **The 3D city is IPR Praha's open photorealistic mesh**, not Google's 3D tiles, so the renders
  can be shared freely (credit "© IPR Praha").
- **Painting is spread across many machines.** Each frame is painted on its own, and neighbours
  are blended over their 256 px overlap afterwards, so frames can be painted in any order by anyone.

The target is all of Prague, inside its administrative border: 496 km², about 5,170 frames per
view. The built-up city is painted first, in all four views together, and the big forests and
fields last: `pipeline/builtup.py` measures how much of each frame's ground is covered by
buildings (from OpenStreetMap) and sorts frames into three tiers, at least 10 %, at least 3 %, and
the rest. Within a tier, painting starts at Old Town Square and spreads outwards. Each frame's
priority is minus its distance from the centre in metres, minus a million for every tier before
its own; volunteers always get the highest-priority frame that's ready, and the mesh sheets are
listed in the same order. The 598 frames inside the Městský okruh
(`areas/mestsky_okruh.json`) are the first ring to fill in.

Live site: <https://yatinyprague.j11k.eu> (Cloudflare account "Jonas.jancarik@gmail.com's
Account"). The Worker's old address, <https://pixel-praha.jonas-jancarik.workers.dev>, keeps
working, because painting clients started from it remember that address.

## How it fits together

```
organiser's machine                      coordinator (Cloudflare Worker)            volunteers
───────────────────                      ──────────────────────────────            ──────────
plan.py         frame grid + sheets      D1: frames, leases, results,     ◄─claim── paint_client.py
prepare_sheet   unpack IPR mesh ZIPs         volunteers                   ──input─►  (FLUX.2 klein 4B
render_batch    Blender → renders/*.jpg  R2: inputs, paintings, assets    ◄─WebP──   + pixel LoRA,
admin.py        upload, tokens, review   /  progress page                            4 steps)
export_map.py   stitch accepted frames
```

- **Four views.** The map is painted from four sides, so the finished map can be turned and walked
  round. Each view is the same orthographic camera (tilt 30°, 3.4 px/m) looking in another
  direction, named after the compass: `h0` looks north (the first view, shown by default),
  `h90` east, `h180` south and `h270` west, all turning around the same anchor point. The views
  are listed in `project.json`, in the order they're painted. Their headings there are in the
  Czech S-JTSK grid, whose north is 7.84° (`grid_north_deg`) from true north at Prague, so `h0`
  has heading 7.84.
- **Frames** live on one grid per view: frame `h90_f{i}_{j}` is the `h90` camera moved `i` steps
  right and `j` steps down in its image plane, about 5,170 frames per view and 20,670 in all. The
  cameras are defined once in `project.json` and `pipeline/camera.py`. The view is axonometric (parallel projection,
  roofs and sides visible), not strictly isometric, and the painted result is an illustration
  with fine outlines rather than true pixel art, so the site calls it an illustrated bird's-eye map. Never change it after painting starts.
- **The website** at the coordinator's address shows overall progress, a live map of painted
  frames (click one to see it), the top painters, the latest frames, how to join, and what the
  project is and what it's based on. It's in English and Czech: Czech and Slovak browsers get
  Czech, the switch in the top corner (or `?lang=cs` / `?lang=en`) changes it, and the choice is
  remembered for the map page too. Sign-up errors come back in the page's language. The painting
  client itself only speaks English. Its first screen is a sheet of sample frames from test runs
  (`coordinator/public/img`, made from `out/angles`, `out/gpt`, `out/prague_fast` and
  `renders/a`), and a board further down lets visitors flip a painted stretch of Old Town back to
  its 3D render. "Help paint the map" describes both maps side by side, the free main map on your
  own computer and the GPT version on your own OpenAI account, then gives one prompt for an AI
  coding assistant, with the manual steps folded underneath. The assistant asks which map to help
  with (or both), and for the GPT version gives the volunteer the command to run themselves, so
  their OpenAI key never passes through it. The GPT part gives the cost of the whole map (12 cents
  a frame until 20 GPT frames are accepted, then the measured average) and asks people to use only
  OpenAI credit they'd otherwise leave unused, and to give to a charity rather than buy credit for
  it; `#join-gpt` points to it. The prompt mentions the GPT version only while it's open. The typeface, Bricolage Grotesque (OFL), is served from `coordinator/public/fonts`,
  so no page loads anything from Google. Wrangler uploads `public/` as static assets with the
  Worker; every other path goes to the Worker.
- **The painted map** at `/map` is the stitched result so far, which you can pan, zoom and turn
  (OpenSeadragon), drawn over a faint grid of the city's frames. The ↺ ↻ buttons switch to the
  next view and keep the same spot on the ground in the middle of the screen; a compass shows
  where north is. `/map?view=h270` opens a view and `/map?f=h90_f1_0` one frame (`f1_0` opens it in
  the first view). Each view has its own tile pyramid, built by `pipeline/tiles.py`: four 768 px tiles per frame at full detail
  (the block that frame owns, blended with its neighbours like `export_map.py`: each painting stays
  whole up to the middle of their 512 px overlap and crosses over within `seam_fade_px` there, 128 painting pixels (64 base-grid pixels); both editions use
  2048 px paintings and 2 × 2 tiles per frame), then levels at half scale each, up to the whole city in one tile.
  The full-detail tiles are lossless WebP (up to about 1 MB each) and the smaller levels lossy, quality 88; the map zooms in
  to at most twice the painting's own size, since beyond that there's no more detail. Only tiles near newly accepted frames are
  rebuilt; the page picks them up within a minute. Before blending, each painting's water is
  evened out to one colour for whoever painted it (`pipeline/water.py`, colours in `project.json`
  under `"water"`), so the river doesn't change shade where frames meet. Ripples, bridges and boats
  stay as painted. A new LoRA needs its colour measured once with `uv run pipeline/water.py measure
  <folder of its paintings>`; until then its water is left as painted. Then the map's colour and
  tone are adjusted per LoRA (`pipeline/tone.py`, settings in `project.json` under `"tone"`: warmth,
  saturation, brightness, contrast, shadows, midtones, highlights, each -100 to 100). This changes
  only the tiles; stored paintings and the checks stay as painted. Each build starts from the
  original painting, so after changing the numbers `admin.py tiles` remakes every tile without
  adjusting anything twice.
  How the seam fade and river colour were chosen, with the measurements: `docs/seams-and-water.md`.
- **Email updates** are optional: a sign-up form on the website, a one-time question in the
  painting client (Enter skips; `--newsletter you@example.com` for scripts), and a line in the
  AI-assistant prompt. They follow the same pattern as the Mayrovka site: addresses sit in their own
  D1 database restricted to the EU (`pixel-praha-newsletter`), nothing is sent until the owner
  presses the button behind the link in the confirmation email, unconfirmed sign-ups are deleted
  after 7 days by a nightly cron, and unsubscribing deletes the address (one-click from mail
  programs too). The website form uses Turnstile; the client can't, so it may sign up only with a
  painter's key and 5 times an hour per address. `/privacy` describes what is kept, in both
  languages. The whole feature is hidden until its settings and the Turnstile secret are in place (see below).
- **Claims** last 15 minutes and the client renews them while it paints. A frame whose claim runs
  out goes back into the pool.
- **Checks.** `admin.py review` scores every painting against its 3D render without any ML model:
  the edges must line up (catches wrong, shifted, or fake frames) and the colours must change
  (catches the render sent back). About 5% of claims are spot checks that repaint an accepted frame
  so two volunteers can be compared. Anyone who fails several checks gets paused. Thresholds and
  their calibration are in `pipeline/checks.py`.

## Painting frames (volunteers)

The main painting pipeline now produces **2048 × 2048** paintings from the full **2048 × 2048**
render reference. It raises Diffusers' internal 1-Mpx reference cap on the painter's own instance;
the model, LoRA, prompt, seed and four steps stay the same. The geographic grid remains 1024/768
in `project.json`; painting pixels are twice that scale. Frames painted at 1024 are sent back to be
painted again at 2048 (`admin.py repaint`, below); their old paintings stay stored in R2.

Memory requirements are higher than the earlier 1024 estimates below. A full-reference 2048 run
completed on an RTX 5060 Ti with 16 GB VRAM and 32 GB RAM in 137 s, but PyTorch reported about
17 GiB of CUDA allocations (more than physical VRAM). That is not a guarantee of a fit in 16 GB;
Apple Silicon requirements at this resolution have not been measured.

You need an Apple Silicon Mac or an NVIDIA GPU, [uv](https://docs.astral.sh/uv/) and about
10 GB of free disk for the model. The client's minimum eligibility checks remain 24 GB of RAM
on Apple Silicon and 12 GB of NVIDIA VRAM, but these thresholds came from the older 1024 pipeline
and do not guarantee that 2048 will fit. NVIDIA cards below 24 GB get a memory warning. If memory
runs out, the client stops and suggests the GPT edition or 3D rendering instead. Uploads report
peak CUDA/Metal memory (`results.gpu_peak_gb`) to support future requirement measurements.

```bash
uv run https://yatinyprague.j11k.eu/paint_client.py
```

On Windows x64 the script's uv metadata selects CUDA-enabled PyTorch from the official
PyTorch CUDA 12.8 index; other packages still come from PyPI, and Mac/Linux keep their usual
PyTorch source. Install a current NVIDIA driver. The client distinguishes a CPU-only PyTorch
installation from an unavailable GPU or driver, and runs a small CUDA calculation before
downloading Blender or the painting model.

The coordinator serves the client with its own address already filled in. On the first run it
asks for the name to show on the leaderboard (press Enter for a random one, such as "Zlatý Vodník
47"), signs you up and saves your key in `~/.config/yatinyprague/keys.json`, so later runs ask
nothing. Scripts and AI assistants, which can't answer the question, pass `--name "…"` instead;
without a terminal and without `--name` you get a random name. The website also has a ready-made
prompt for setting it up with Claude Code, Codex or a similar assistant. To paint under one
name on several computers, get a key on the website, or run the client with `--show-key` on a
computer that's already signed up, and give it to the others as `--token <key>` or in
`YATINYPRAGUE_TOKEN`. The client doesn't print the key at sign-up, so it stays out of logs that
people share when asking for help.

To change your name later, start the client once with `--rename "New name"`. Your frames and
place on the leaderboard stay yours, because they belong to your key, not your name. Painters with
a random name see a hint about it. The rename goes to `POST /api/me/name` with the painter's key,
so it can only change the name of whoever owns that key. It follows the sign-up rules (no name
another painter uses, in any capitalisation), allows 5 changes a day, and keeps the old names in
the `renames` table.

In a terminal the client shows a short header (your name, your computer, how far the city is),
then a live line for the frame it's painting: where it is in words ("0.4 km south of Old Town
Square, looking west"), the painting steps and the time so far. Each finished frame gets a line
with a link to it on the map, and when the reviewer has checked earlier paintings the client says
whether they passed. Every 10 frames, and when you stop, it sums up the session, your total and
place on the leaderboard, and the city's progress. Ctrl+C is answered at once: it stops after the
current painting step (a step already running on the GPU can't be cut short), and a second Ctrl+C
quits right away. With its output going to a file instead, it writes one plain line per event.
During model downloads it also writes a line every 20 seconds: received network bytes,
reconstructed file bytes and their total, recent transfer speed, elapsed time, and time since
the last data arrived. Network and file bytes can differ because downloads use compression
and deduplication; the total file size is refined as the Hub discovers files. A stalled transfer
keeps reporting, at 0 MB/s, rather than leaving a static count of completed files.
`--demo` shows what this looks like without signing up, downloading the model or using the GPU:
it paints three pretend frames at real places, using the server's public numbers.
The painter talks Czech on a computer set to Czech (or with `--lang cs`, which the Czech website's
commands include) and English otherwise.
With `--plain` it writes one plain line per event and asks no questions, which suits AI coding
assistants; it switches this on by itself when one runs it (Claude Code, Codex and Gemini CLI set
variables it looks for), and the website's assistant prompt passes it anyway.

The first start downloads about 7.5 GB of model weights. After that, each frame takes about
40–90 s on an M5 MacBook with nothing else heavy running (up to about 2 minutes when it's busy),
and less on a recent NVIDIA card. Stop it any time with Ctrl+C.

Only one painter runs on a computer at a time: a second copy says that one is already running,
instead of competing with it for the GPU. From another window (or an AI assistant running it in
the background), `--status` says what the painter is doing, how many frames it has painted and
where its log is, and `--stop` asks it to stop once the frame it's on is done, which also works on
Windows, where there's no Ctrl+C to send to a background process. A request made while it's still
starting up (signing up, downloading or loading the model) takes effect when painting begins.
Everything it writes also goes to `~/.cache/yatinyprague/painter.log` (kept to about 5 MB, with
the previous one in `painter.log.1`), next to `painter.json` with its status and `painter.lock`,
which the operating system releases even if the painter crashes. `--max-frames` still stops it
after a set number of frames.

### Making 3D renders

Every frame is painted from a 3D render of the city, and volunteers can make those too. The
client makes renders with [Blender](https://www.blender.org/download/) whenever there's nothing to
paint. Without Blender 4.2 or newer installed, it downloads its own copy: Blender 5.2.4 LTS from
blender.org (about 400 MB), checked against the SHA-256 pinned in the client and kept in
`~/.cache/yatinyprague/blender`. In a terminal it asks first and remembers a "no";
`--blender download` fetches it later anyway. Without a terminal it downloads without asking.
There are builds for Apple Silicon Macs, Linux x64 and Windows (x64 and ARM); anything else,
Intel Macs included, needs Blender installed by hand. 5.2.4 renders the same pixels as the 5.2.0
the project's own renders were made with.

`--render only` makes nothing but renders: it never loads the painting model, so a computer
without a strong GPU can help this way. `--render never` turns rendering off, and `--blender PATH`
points at a Blender the client doesn't find by itself.

A render job is a group of frames that need the same parts of the city's 3D model ("sheets",
about 1 GB each). The client downloads those from the project's mirror, or straight from IPR
Praha when a sheet isn't mirrored yet, unpacks them and renders the frames in Blender exactly the
way `pipeline/render_batch.py` does. The downloads go to `/tmp/yatinyprague` (`--cache-dir` for
somewhere else). The client keeps at most `--cache-gb` of them (default 20), deleting the least
recently used, and reuses what it has for the next job. When it stops, it offers to delete them;
`--clean` deletes them right away. The reviewer checks every render before anyone paints from it;
see [docs/distributed-rendering.md](docs/distributed-rendering.md).


### Switching an existing installation from 1024 to 2048

Deploy the updated coordinator (`PIPELINE` ends in `+2048-fullref`), publish
`client/paint_client.py` with `admin.py asset` and update the reviewer's code. Then, with the
reviewer stopped, run `uv run pipeline/admin.py repaint` to count the frames painted with an older
pipeline, and `repaint --confirm` to requeue them: each goes back to `pending`, its old result is
marked `superseded` (the painting stays in R2), its painter loses the credit for it, and the main
map's tiles are deleted on the server and in the reviewer's cache and rebuilt from the frames still
accepted (the main map now has the same 2× tile scale as GPT, so the old tiles don't fit anyway).
Run it where the reviewer's cache lives. Restart painters with the usual command; old clients are
refused by the pipeline identifier. Prompt embeddings from the unchanged model/LoRA/prompt recipe
remain compatible and need no regeneration. Spot checks only compare paintings from this same
pipeline. Thumbnails of requeued frames are replaced when they're repainted.

## Running the project (organiser)

Python tools use uv (`uv sync`), and the coordinator uses npm with Wrangler.

1. **Plan the frames** for an area (edit `areas/*.json` to change it):
   ```bash
   uv run pipeline/plan.py areas/praha.json
   ```
   This writes `plan/frames.json` (every view's frames, with `built`, the share of its ground
   covered by buildings) and `plan/sheets.json`. Priorities put the most built-up tier first and,
   within a tier, nearer the centre first, with all four views mixed, so one downloaded sheet
   serves every view. The first run downloads Prague's buildings from OpenStreetMap's Overpass
   API into `data/osm/buildings.json` (a few minutes; delete the file to fetch them again). The sheets file lists the IPR
   mesh sheets the area needs, with download links, in the order to download them: 521 sheets,
   about 563 GB for the whole city in all four views. Prague's outline in `areas/praha.json` comes
   from OpenStreetMap; an area file can set its own `centre_lat_lon`.
2. **Download and prepare mesh sheets.** This fetches each `ML-xx-yy.zip` with curl (IPR's share
   links set a cookie and redirect, so no browser is needed), prepares it and deletes the ZIP:
   ```bash
   uv run pipeline/fetch_sheets.py --next 10       # the next 10 unprepared sheets, centre first
   uv run pipeline/fetch_sheets.py 57-12 56-11     # or these sheets
   ```
   Preparing shrinks the textures to 2048 px (about 800 MB per sheet on disk). A ZIP downloaded
   by hand can be prepared with `uv run pipeline/prepare_sheet.py ~/Downloads/ML-57-14.zip`.
3. **Render inputs.** This needs Blender on the `PATH`. Only frames whose sheets are all prepared
   get rendered, in every view:
   ```bash
   uv run pipeline/render_batch.py
   ```
   Volunteers' clients can do this step instead (see "Making 3D renders" above); for that the
   coordinator needs the frames' sheets (step 5 registers them), the render script
   (`uv run pipeline/admin.py asset pipeline/blender_render.py`) and, ideally, the sheet mirror.
   Every 5 minutes, day and night, the Worker copies one sheet ZIP from IPR into R2, nearest the
   centre first, so the whole city is mirrored in about two days at a steady pace for IPR. It
   deletes sheets whose frames all have renders. `uv run pipeline/admin.py mirror` shows how far it is; `--next` copies one more
   sheet straight away.

   To grow the map without filling the disk, `grow.py` repeats steps 2 and 3: it renders what's
   ready, uploads it with `--upload`, deletes prepared sheets that no unrendered frame needs, and
   downloads the next few, keeping prepared sheets under `--disk-gb` (default 60). Each sheet is
   downloaded once and serves all four views:
   ```bash
   YATINYPRAGUE_URL=https://yatinyprague.j11k.eu YATINYPRAGUE_ADMIN_TOKEN=$(cat .secrets/admin_token) \
     uv run pipeline/grow.py --upload
   ```
4. **Run the coordinator** locally:
   ```bash
   cd coordinator && npm install && npm run db:local && npm run dev
   ```
   Put `ADMIN_TOKEN=<random>` in `coordinator/.dev.vars`.

   The live coordinator is already set up: `wrangler.jsonc` names its Cloudflare account, D1
   database and R2 bucket, and its admin token is kept in `.secrets/admin_token` (not in git).
   After changing `coordinator/src`, publish with `npm run deploy`. A schema change also needs
   `npx wrangler d1 execute pixel-praha --remote --file schema.sql`. To set it up from scratch
   in another account, run `wrangler d1 create pixel-praha` and put the returned id in
   `wrangler.jsonc`, then `wrangler r2 bucket create pixel-praha`, apply the schema as above,
   `wrangler secret put ADMIN_TOKEN` and `npm run deploy`.
   **Email updates** are sent from `yatinyprague@j11k.eu` (j11k.eu is onboarded in Cloudflare
   Email Sending). Mail to that address, the contact on the privacy page, is forwarded to
   Jonas's inbox by an Email Routing rule on j11k.eu. It uses the Turnstile widget "Yet Another Tiny Prague email updates". They are on
   only when `NEWSLETTER_FROM`, `TURNSTILE_SITEKEY` (in `wrangler.jsonc`) and the
   `TURNSTILE_SECRET` secret (`npx wrangler secret put TURNSTILE_SECRET`) are all set. The database schema lives in
   `newsletter-migrations/` (`npm run db:news` applies it). Locally, `.dev.vars` switches it on
   with Turnstile's test keys, and emails are saved under `.wrangler/tmp/email` instead of sent.
   Sending the updates themselves isn't built yet: confirmed addresses are the rows of
   `subscribers` with `confirmed` set.
5. **Load it up and invite people:**
   ```bash
   uv run pipeline/admin.py frames
   uv run pipeline/admin.py inputs
   uv run client/paint_client.py --export-prompt-embeds assets/prompt_embeds.safetensors
   uv run pipeline/admin.py asset assets/prompt_embeds.safetensors
   uv run pipeline/admin.py asset client/paint_client.py
   ```
   Publish the client again whenever it changes; it's served at `/paint_client.py`. When the
   LoRA or prompt changes, export and publish `prompt_embeds.safetensors` again too: clients keep
   their copy until its painting setup no longer matches theirs, then download the new one. People sign
   themselves up, either from the client or from the website, with a chosen or random name.
   Names are unique regardless of case, and each address can create 5 sign-ups per hour.
   `admin.py volunteer "Name"` still creates a key by hand. Admin commands talk to
   `YATINYPRAGUE_URL` (default `http://localhost:8787`) with `YATINYPRAGUE_ADMIN_TOKEN`; for the
   live site:
   ```bash
   export YATINYPRAGUE_URL=https://pixel-praha.jonas-jancarik.workers.dev
   export YATINYPRAGUE_ADMIN_TOKEN="$(cat .secrets/admin_token)"
   ```
   `admin.py inputs` remembers what it sent to each server in `renders/.uploaded-<server>`.
6. **Review and export.** `review --watch` keeps checking new paintings as they arrive. It also
   makes the small thumbnails for the progress page and updates the tiles of the painted map
   (`admin.py thumbs` and `admin.py tiles` rebuild them all). It keeps paintings and tiles in
   `data/map/<server>/`, so run it from one machine. The first tile build also downloads the
   OpenStreetMap extract (about 70 MB) for the river's outline, kept in `data/osm/`:
   ```bash
   uv run pipeline/admin.py review --watch
   uv run pipeline/export_map.py out/map.png
   ```
   **For the live site, the reviewer runs on mbxp** as the Compose project `yatinyprague`, from a
   checkout in `~/deployments/yatinyprague` (`deploy/reviewer/`). Its `.env` (site address and
   admin token) and `data/` (cached paintings and tiles) exist only on the server. Don't run a
   second live reviewer elsewhere: its tile cache would be missing the server's tiles.
   Its `.env` keeps the workers.dev address on purpose: the cache folder
   (`data/map/<server>`) is named after it, so switching addresses would start an empty cache.
   ```bash
   ssh mbxp 'cd ~/deployments/yatinyprague/deploy/reviewer && docker compose logs --tail 20'
   ssh mbxp 'cd ~/deployments/yatinyprague && git pull --ff-only && cd deploy/reviewer && docker compose up -d --build'
   ```
   The second command deploys changes to `pipeline/` after they are pushed to GitHub.

## Facing true north: moving an existing database

Databases from before the views faced true north have frames from the earlier views (`h70`,
`h160`, `h250`, `h340`). Their frames cover different ground, so nothing carries over. To move one
over, in this order:

```bash
cd coordinator
npx wrangler d1 execute pixel-praha --remote --file reorient-migration.sql   # once: drops the old views
npx wrangler d1 execute pixel-praha --remote --file schema.sql
npm run deploy
cd ..
uv run pipeline/admin.py frames        # registers the new views' frames and the cameras for /map
uv run pipeline/admin.py asset client/paint_client.py   # if the painting client changed too
```

Then update the reviewer. Old inputs, renders, paintings, thumbnails and tiles stay in R2 under
the old ids but are no longer used.

## Distributed rendering: updating an existing database

Databases from before render jobs need four new columns, then the new tables:

```bash
cd coordinator
npx wrangler d1 execute pixel-praha --remote --file render-migration.sql   # once
npx wrangler d1 execute pixel-praha --remote --file schema.sql
npm run deploy
cd ..
uv run pipeline/admin.py frames      # registers each frame's sheets, the sheet list, and the cameras clients render with
uv run pipeline/admin.py asset pipeline/blender_render.py
uv run pipeline/admin.py asset client/paint_client.py
```

Then update the reviewer, which now also checks renders.

## The GPT version of the map

A second map of the same frames, painted with OpenAI's image model instead of FLUX.2 klein, the
way Marcelo Eduardo painted MiniDF with Codex. Each painter pays with their own OpenAI API key,
so the bill is split between everyone who helps. Each frame is painted at 2048 px, twice the main
map's size, from the full 2048 px 3D render, at high quality with low planning; that costs about
12 US cents a frame (about $620 for one view, $2,480 for all four). In tests this drew small
landmarks (spires, crosses, window frames) far better than 1024 px for twice the price, and better
than painting a frame's four quarters separately, which cost four times as much and came out
uneven. It shares frames, 3D renders, painters and the reviewer with the main map, but has its
own frame state, map tiles (`/map?edition=gpt`, with one more zoom level), leaderboard and
spending total.

**Painting it (volunteers).** The usual client asks the first time, in a terminal, which map to
help with: the main map, the GPT version or both at once, and remembers the answer
(`--edition flux|gpt|both` sets or changes it; without a terminal it paints the main map). With
`both`, the GPT version paints in the background while the GPU paints the main map; it mostly
waits for OpenAI, so the two hardly slow each other down, and it starts while the free model is
still downloading. Without a GPU:

```bash
uv run https://yatinyprague.j11k.eu/paint_gpt.py
```

`/paint_gpt.py` is the same client that paints only the GPT version, without the local model's
packages, so it starts in seconds. It asks for the OpenAI key once (or reads
`OPENAI_API_KEY`) and can keep it in `~/.config/yatinyprague/openai_key`. The key goes only to
OpenAI, never to the coordinator. The client stops before a run spends more than `--budget`
dollars (default 5), working that out from the token counts OpenAI reports, and tells the
coordinator what each painting cost.

**How it differs from the main map.**

- The coordinator sets the model, prompt and options (`GPT_MODEL`, `GPT_OPTIONS`, `GPT_PROMPT` in
  `wrangler.jsonc`), and every client sends exactly those, so frames look alike. An optional
  style reference image (`assets/gpt_style.webp`, uploaded with `admin.py asset`) goes with every
  frame. Don't change any of them once painting has started.
- No spot checks: the model never paints a frame the same way twice, and each repaint would cost a
  painter money. Every painting is still checked against its 3D render with the same thresholds.
- Rejections don't count against a painter's main-map record. A key is paused only after 10
  rejected GPT paintings, and only if they outnumber the accepted ones.
- Painters' reported costs are capped at $1 a frame and are only shown, never billed.

**Setting it up (organiser).** Try the prompt and settings on your own key first. `gpt-test`
paints frames from `renders/` exactly as clients would and scores them with the reviewer's checks
(paintings go to `out/gpt/`):

```bash
OPENAI_API_KEY=sk-... uv run pipeline/admin.py gpt-test h0_f0_0 h0_f1_0 h0_f0_1 h0_f1_1
```

Then add the new columns and tables, publish the client and open the edition by setting
`GPT_EDITION` to `"open"` in `wrangler.jsonc`:

```bash
cd coordinator
npx wrangler d1 execute pixel-praha --remote --file gpt-migration.sql   # once
npx wrangler d1 execute pixel-praha --remote --file schema.sql
npm run deploy
cd ..
uv run pipeline/admin.py asset client/paint_client.py
```

Then update the reviewer, which now publishes both maps. `admin.py tiles --edition gpt` and
`thumbs --edition gpt` rebuild the GPT map.

## Corrections

The painting model paints what the render looks like, so a fountain's slim stone spire in a park
can come out as a tree, and the layout check doesn't notice. Visitors report such mistakes on the
map ("Report a mistake"). On the review page, `/review`, you write a hint for the painting model
("Landmarks, not trees or other objects: a small neo-Gothic stone fountain monument, left"). A volunteer's client
then encodes the hint and "paints" a trial of the frame, and you compare the trial with the painting
on the map and keep the better one. Clients make corrections by default, downloading the text model
they need (about 7.5 GB) only when corrections are waiting. The same steps work from the terminal or
for an AI assistant with `admin.py reports` and `admin.py report`. Details and setup:
[docs/corrections.md](docs/corrections.md); the tests behind the hints:
[docs/landmark-hints.md](docs/landmark-hints.md).

## Reviewer recovery

Accepted paintings are queued in D1 for publication in the same transaction as their review verdict.
The reviewer rebuilds their thumbnails and affected map tiles, updates the viewer version, and only
then acknowledges the queued work. Restarting it retries unfinished publication even when no new
paintings have arrived. Repeating a verdict leaves the first decision and volunteer counters unchanged;
a conflicting decision returns HTTP 409.

For this update, apply `coordinator/schema.sql` before deploying the updated Worker, then update the
reviewer. Applying the schema also queues existing accepted paintings for a refresh, repairing older
publication gaps. Keep the reviewer on its existing machine and cache directory. Reapplying the
schema queues another refresh; it does not recount verdicts. This does not repair historical counter
duplicates from before the fix.

The admin API adds `GET /admin/publications` (up to 200 `{frame_id, result_id}` records) and
`POST /admin/publications/ack` (that same array). Acknowledgement removes only the matching result's
work, so a delayed acknowledgement cannot erase a newer painting's publication job. Both require
the admin token. A reviewer remains a single writer to its tile cache.

## Visual reference set

`references/prague-centre/` freezes four adjacent experimental frames with their matching 3D renders,
lossless illustrations, camera settings and SHA-256 hashes. They cover central Prague's dense roofs,
church towers, trees and river edge. Renders: © IPR Praha, CC BY 4.0; illustration method/LoRA:
Marcelo Eduardo. They are separate from production frame IDs. The illustrations
came from an existing local experiment whose exact software/model revisions were not recorded:
use them for visual comparison, not to calibrate cross-machine matching thresholds.

Build the comparison without loading an image model:

```bash
uv run pipeline/reference_set.py
uv run pipeline/reference_set.py --paint-dir out/new-recipe --out out/new-recipe-comparison
```

The second command expects exactly four 1024 × 1024 images named `r0_c0`, `r0_c1`, `r1_c0`, and
`r1_c1` (PNG, WebP or JPEG). Outputs are a full-resolution comparison sheet and alignment/colour
scores. Examine corresponding 256 px overlaps as well as individual frames; scores are diagnostics,
not an automatic artistic-quality verdict. Hash checks reject altered reference assets.

Focused regression checks (Node 22.18+ with built-in TypeScript and SQLite support):

```bash
(cd coordinator && npm test && npx tsc --noEmit)
uv run python -m unittest discover -s tests
```

## Known gaps

- **Mesh downloads are large**: 525 sheets (566 GB) for the whole city, at about 5 MB/s from
  IPR, though only about 800 MB per sheet stays on disk after preparing it. Volunteers' render jobs
  and the R2 mirror spread this out, so no machine has to download the whole city.
- **Renders were only measured on one Mac.** Neighbouring renders made there agree to within
  0.015 where they overlap, and the check allows 0.05. Other GPUs and Blender versions may differ
  a little more; if honest renders fail, raise `RENDER_MAX_DIFF` in `checks.py`.
- **Frames near very tall things** (Žižkov TV tower, Petřín hill) need extra neighbouring sheets.
  The planner allows for heights up to 480 m, which is why most frames list 2–4 sheets.
- **Paintings from Macs and NVIDIA cards haven't been compared.** The same seed runs through
  different GPU code on each, so the pixels won't be identical, but nobody has measured whether
  the colours differ enough to see. Each painting records the device it was painted on, so once
  NVIDIA volunteers join, spot checks that repaint a Mac frame on NVIDIA (or the other way round)
  will show it.
- **Light differs between views.** The mesh's colours come from aerial photos, so the shaded sides
  of buildings (most of what the views looking east and south see) render darker and the sunlit ones (looking west and
  north) brighter. The painting evens most of it out. For the automatic check, honest paintings
  of sunlit views change the colours least (0.087 at worst, close to a lightly filtered render at
  0.056), so its colour limit is 0.07; see `checks.py`.
- **The automatic checks catch lazy or broken uploads**, not a determined cheater who paints with
  a different model. The spot checks and a look at the progress page cover the rest.
- **Landmarks can come out wrong**, a statue or fountain painted as a tree, and the layout check
  doesn't notice. Corrections fix a frame once a visitor reports it; nothing finds them by itself.
- **Licence of the LoRA.** FastCello is Apache 2.0, but its model card says it was trained on renders
  of Google Photorealistic 3D Tiles, whose terms don't allow model training, and calls it
  experimental, for personal use. Ask its author before running this publicly.
- **No moving vehicles yet.** An experiment with trams that go behind buildings, using height
  pictures rendered from the mesh, works on one block but isn't on the map: `experiments/trams/`.

## Credits

3D city model © IPR Praha (open data, CC BY 4.0). Image model FLUX.2 klein 4B by Black Forest Labs
(Apache 2.0). FastCello LoRA `handful/fastcello-flux2-klein-4b` and the overall method by
Marcelo Eduardo. Buildings, landmarks and water © OpenStreetMap contributors (ODbL); ground heights for
landmark hints from the EU-DEM (Copernicus).
