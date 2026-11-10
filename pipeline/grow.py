"""Keep the map growing: download sheets, render every view's frames, upload them, free the disk.

uv run pipeline/grow.py [--disk-gb 60] [--upload] [--batch 4]

Repeats until every planned frame is rendered:
1. render every frame whose sheets are all prepared (all four views, render_batch.py),
2. with --upload, send the new renders to the coordinator (admin.py inputs),
3. delete prepared sheets that no unrendered frame needs any more,
4. download and prepare the next few sheets the unrendered frames need, centre first
   (fetch_sheets.py), as long as prepared sheets stay under --disk-gb.

Sheets are downloaded once and serve all views, then deleted; a sheet that was
deleted is never needed again, because every frame that uses it has been rendered.
Stop it any time; it picks up where it left off.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fetch_sheets  # noqa: E402
import render_batch  # noqa: E402
from camera import ROOT  # noqa: E402

SHEETS = render_batch.SHEETS


def size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**30


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disk-gb", type=float, default=60, help="most space prepared sheets may take")
    ap.add_argument("--batch", type=int, default=4, help="sheets to download between renders")
    ap.add_argument("--upload", action="store_true", help="upload new renders to the coordinator")
    ap.add_argument("--plan", default=str(ROOT / "plan"))
    a = ap.parse_args()
    frames = json.loads((Path(a.plan) / "frames.json").read_text())["frames"]
    sheets = json.loads((Path(a.plan) / "sheets.json").read_text())  # in download order, centre first

    while True:
        render_batch.main(["--plan", str(Path(a.plan) / "frames.json")])
        if a.upload:
            subprocess.run([sys.executable, str(ROOT / "pipeline/admin.py"), "inputs"], check=True)

        waiting = [f for f in frames if not render_batch.rendered(f)]
        if not waiting:
            print("every planned frame is rendered"); return
        needed = {n for f in waiting for n in f["sheets"]}
        have = render_batch.prepared_sheets()
        for name in sorted(have - needed):
            shutil.rmtree(SHEETS / name)  # every frame that used it is rendered; it can be downloaded again
            print(f"deleted sheet {name}, no frame waits for it", flush=True)
        have &= needed

        used = sum(size_gb(SHEETS / n) for n in have)
        nxt = [s for s in sheets if s["name"] in needed and s["name"] not in have]
        room = int((a.disk_gb - used) // 0.8)  # a prepared sheet takes about 0.8 GB
        if not nxt:
            sys.exit("frames are waiting, but no sheet is missing: check render_batch.py's output")
        if room < 1:
            sys.exit(f"prepared sheets take {used:.0f} GB and none can be deleted yet; raise --disk-gb")
        for s in nxt[:min(a.batch, room)]:
            print(f"fetching {s['name']} ({s['size_mb']:.0f} MB, {len(waiting)} frames left)", flush=True)
            fetch_sheets.fetch(s)


if __name__ == "__main__":
    main()
