---
read_when: adding moving vehicles, or anything else drawn over the paintings that should go behind buildings
---

# Experiment: trams that go behind buildings

**This is an experiment, not part of the map.** It was tried on 12 November 2026 on one block of
the north view (`h0`, frames i −1…2, j −1…0, along the river by the Rudolfinum). Nothing here is
wired into the pipeline, the coordinator or the map viewer, and the code is prototype quality.

The idea: draw trams moving along their real tracks on top of the paintings, and hide the parts
that a building, tree or bridge pylon stands in front of. A plain overlay would draw every tram on
top of everything.

## How it works

- **A height picture for each frame.** The frame is rendered from the 3D mesh a second time,
  with the same camera and size as the painting, but each pixel stores the height in metres of
  the surface it shows (`blender_height.py`, a 16-bit grey PNG: value / 65535 → 150–550 m;
  Blender writes it sRGB-encoded, so `heights.py` undoes that curve).
- **A top-down height picture** (0.5 m per pixel) over the same ground gives the street height
  under each point of track. Taking the street height from the oblique picture instead picks up
  the water beside a bridge. Trees and overhead wires are dropped by taking a low percentile
  over about 10 m of track.
- **Tram tracks** come from OpenStreetMap (`railway=tram`, without tunnels): about 2,600 ways,
  354 km counting each direction separately.
- **Hiding:** each point of a tram is placed at street height plus its height above the street.
  If the frame's height picture at that pixel shows something higher (with 0.75 m to spare),
  something stands in front of it and the point isn't drawn. This works per pixel, so a building
  corner can cut a tram in half. Trams are drawn far to near.

## Results

- Where the street is visible, the oblique height picture agrees with the top-down street height
  to within 0.07 m (median), so the two line up.
- The embankment track is about 99% visible; tracks behind building rows 9–31%.
- Trams on Mánes Bridge partly disappear behind the 7–9 m statue pylons at its end. That is
  correct: the pylons stand in front of the track in the mesh and in the painting.
- One height picture took about 2 minutes on a MacBook that was short of memory, and the top-down
  one about 3 minutes.

## Running it

From this folder, in order. Inputs and caches go to `data/trams/`, pictures to `out/trams/`
(both git-ignored).

```bash
uv run --with osmium tracks.py
```

```bash
uv run render_heights.py h0_f0_-1 h0_f0_0
```

```bash
uv run render_nadir.py h0_f0_-1 h0_f0_0
```

```bash
uv run visibility.py h0_f0_0
```

```bash
uv run draw.py h0_f0_0
```

```bash
uv run animate.py h0_f0_0 300,350,800,750
```

- `tracks.py` needs the OSM extract in `data/osm/` (`pipeline/builtup.py` downloads it).
- The two render scripts need Blender and the prepared mesh tiles, like `pipeline/render_batch.py`.
- `draw.py` and `animate.py` fetch the live painting with the admin token
  (`YATINYPRAGUE_ADMIN_TOKEN` or `.secrets/admin_token`; `YATINYPRAGUE_URL` picks the server).
- `draw.py` writes the tracks coloured by how visible they are, and one tram per track with and
  without hiding. `animate.py` writes a GIF of a crop (`x0,y0,x1,y1` in painting pixels).

## Not tried

- **Other views and blocks:** only the north view and this one block.
- **Other editions:** on the GPT edition, which redraws the most, trams may sit a few pixels off
  the painted tracks.
- **Real tram positions:** the trams here are placed by hand. Timetables (PID GTFS, no key) would
  be the first step; live positions need a Golemio key, fetched by the coordinator so the key
  stays private.

## What a live version would need

- **Height tiles:** a second set of map tiles holding heights, built like the picture tiles. A
  height picture never changes once rendered, so each frame needs it once. The volunteers'
  clients already run Blender and could make them.
- **A drawing layer in the map viewer** that moves tram sprites along the tracks, reads the height
  tile under each one and leaves out the hidden pixels.
