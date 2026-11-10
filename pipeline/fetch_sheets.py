"""Download IPR mesh sheets and prepare them for rendering, one at a time.

uv run pipeline/fetch_sheets.py 57-12 56-11 ...    these sheets
uv run pipeline/fetch_sheets.py --next 10          the next 10 not yet prepared, centre first

IPR's share links (in plan/sheets.json) answer with a redirect that sets a
cookie; curl follows it and gets the ZIP, so no browser is needed. Downloads go
to data/downloads/ and resume if interrupted. Each ZIP is unpacked by
prepare_sheet.py into data/sheets/<name>/ (about 800 MB) and then deleted.
Sheets that are already prepared are skipped. Fetch one sheet at a time, to go
easy on IPR's server.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from camera import ROOT  # noqa: E402
import prepare_sheet  # noqa: E402

SHEETS = ROOT / "data" / "sheets"
DOWNLOADS = ROOT / "data" / "downloads"


def prepared(name: str) -> bool:
    return (SHEETS / name / "tiles.json").exists()


def download(sheet: dict) -> Path:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    out = DOWNLOADS / sheet["file"]
    part = out.with_suffix(".zip.part")
    if not out.exists():
        with tempfile.NamedTemporaryFile() as jar:
            subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "10", "-C", "-",
                            "-b", jar.name, "-c", jar.name, "-o", str(part), sheet["url"]], check=True)
        part.rename(out)
    mb = out.stat().st_size / 2**20
    if abs(mb - sheet["size_mb"]) > max(5, 0.02 * sheet["size_mb"]):
        raise SystemExit(f"{out.name}: got {mb:.0f} MB, IPR lists {sheet['size_mb']:.0f} MB; delete it and try again")
    with zipfile.ZipFile(out) as z:  # raises if the file is not a complete ZIP
        z.namelist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="sheet names such as 57-12")
    ap.add_argument("--next", type=int, default=0, help="fetch this many unprepared sheets, in plan order")
    ap.add_argument("--plan", default=str(ROOT / "plan/sheets.json"))
    a = ap.parse_args()

    sheets = json.loads(Path(a.plan).read_text())
    by_name = {s["name"]: s for s in sheets}
    unknown = [n for n in a.names if n not in by_name]
    if unknown:
        raise SystemExit(f"not in {a.plan}: {', '.join(unknown)}")
    todo = [by_name[n] for n in a.names] + [s for s in sheets if not prepared(s["name"])][:a.next]
    todo = [s for s in dict((s["name"], s) for s in todo).values() if not prepared(s["name"])]
    if not todo:
        print("nothing to fetch"); return
    print(f"fetching {len(todo)} sheets, {sum(s['size_mb'] for s in todo) / 1024:.1f} GB", flush=True)
    for k, s in enumerate(todo, 1):
        print(f"[{k}/{len(todo)}] {s['name']} ({s['size_mb']:.0f} MB)", flush=True)
        fetch(s)


def fetch(sheet: dict) -> None:
    """Download one sheet and prepare it; the prepared sheet replaces the ZIP."""
    z = download(sheet)
    prepare_sheet.main(str(z))
    z.unlink()


if __name__ == "__main__":
    main()
