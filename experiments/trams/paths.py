"""Where the tram experiment keeps its inputs and results. Both folders are git-ignored."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "trams"  # height pictures, tram tracks, downloaded paintings
OUT = ROOT / "out" / "trams"  # pictures and animations
sys.path.insert(0, str(ROOT / "pipeline"))
