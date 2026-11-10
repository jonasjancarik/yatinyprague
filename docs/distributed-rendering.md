---
read_when: changing how frames get their 3D renders, the sheet mirror, render jobs, or the render checks
---

# Distributed rendering

Volunteers can now make the 3D renders as well as paint them. Every frame needs a render before
anyone can paint it, and making renders means downloading the city's 3D model (525 IPR sheets,
566 GB). Splitting that work among volunteers means no single machine has to download and render
the whole city. A mirror in R2 means IPR's server sends each sheet about once.

## How it works

1. **Mirror.** Every 5 minutes, day and night, the coordinator Worker copies one raw sheet ZIP
   from IPR into R2 (`sheets/<file>`), nearest to Old Town Square first. One sheet takes about
   100 s, so IPR sees a steady ~4 MB/s on average, and the whole city (525 sheets) is mirrored in
   about two days, before a call for volunteers sends many downloads at once. `MIRROR_AHEAD`
   (600, so no limit) caps how many sheets it keeps. A sheet is deleted from R2 once every frame
   that uses it has an accepted render, so the mirror shrinks as the map is rendered. Full, it
   costs about $8.50 a month in R2 storage.
2. **Render jobs.** A volunteer's client asks for a render job and says which sheets it already
   has. The coordinator gives it a group of frames that need the same few sheets, all from the
   first view (in `project.json` order) that still has frames to hand out, so the north view is
   rendered before the others: preferably frames it can render from the sheets the client already
   has, otherwise the highest-priority frame still without a render, plus every other such frame
   those sheets cover.
3. **Client.** It downloads each sheet from the mirror, or straight from IPR when the sheet isn't
   mirrored yet. It then unpacks the sheet the same way `prepare_sheet.py` does, renders with
   Blender exactly like `render_batch.py`, and uploads each render at Blender's full 2048 px
   (`render_px`): the GPT version paints from all of it, the main map's painters shrink it to
   1024 px. Downloads go to
   `/tmp/yatinyprague` (or `--cache-dir`), are kept under `--cache-gb` by deleting the least
   recently used sheets, and the client offers to delete them when it stops (`--clean` deletes
   them without painting).
4. **Checks.** The reviewer checks every volunteer render before anyone can paint it:
   - Frames overlap their neighbours by 256 px, and two renders of neighbouring frames are
     pixel-for-pixel the same there (measured: true neighbours differ by at most 0.015, wrong
     pairs by at least 0.19). A render is accepted when it matches every neighbour that already
     has an accepted render, and rejected when it clearly doesn't.
   - A render with no checked neighbour yet waits. After six hours it is offered to a different
     volunteer, and two renders of the same frame by different people that agree are accepted.
   - The middle of a frame overlaps no neighbour, so now and then (`RENDER_CHECK_RATE`) a job also
     re-renders a frame someone else rendered, from the same sheets. A mismatch counts like a
     failed painting check and is printed for a look by eye.
   An accepted render becomes the frame's input, and the frame is ready to paint.

Who renders: the client renders when there's nothing to paint and it has Blender, either
installed or its own pinned copy of Blender 5.2.4 downloaded from blender.org (`--render auto`, the default), only renders and never loads the painting model
(`--render only`, for computers without a strong GPU), or never renders (`--render never`).

The central route still works: `render_batch.py`, `grow.py` and `admin.py inputs` upload
renders directly, and those don't need checks.

## Pieces

- Coordinator: tables `sheets`, `frame_sheets`, `render_jobs`, `renders`; frame status
  `rendered` between `waiting_input` and `pending`; the mirror in `scheduled()`;
  `/api/render/*` for clients, `/api/sheet/<name>` for mirrored downloads, `/admin/renders` and
  `/admin/render-verdict/<id>` for the reviewer. `render-migration.sql` updates a live database.
- `admin.py frames` also registers each frame's sheets and the sheet list.
- `admin.py review` also judges renders (`checks.judge_render`).
- `client/paint_client.py`: render jobs, sheet cache, `--render`, `--cache-dir`, `--cache-gb`,
  `--clean`, `--blender`.
- `pipeline/blender_render.py` is published as a client asset; the client runs it in Blender.

## Not covered

- Renders from different Blender versions or GPUs may differ slightly more than renders from one
  machine. The limits leave room for that, but they've only been measured on one Mac.
- A volunteer whose check render mismatches isn't blocked straight away, and their other renders
  aren't withdrawn automatically; that needs a look by eye.
