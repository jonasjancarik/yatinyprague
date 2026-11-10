"""The map cameras, shared by planning, rendering and stitching.

The map is painted from four directions ("views", listed in project.json): the
same orthographic camera, tilt and scale, turned 90° at a time around the same
anchor. A view is named after the compass direction it looks in (h0 looks north, h90
east, ...). Headings in project.json are in the S-JTSK grid (EPSG:5514), whose north is
grid_north_deg (7.84°) away from true north at Prague, so h0's heading is 7.84.
Within one view, every frame is that camera moved sideways in its own image
plane. Screen coordinates (u, v) are metres in that plane, measured from the
anchor point: u to the right, v up. Frame (i, j) is centred on
u = i * step_m, v = -j * step_m, so i grows to the right and j grows downwards,
like image rows.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Camera:
    anchor: tuple[float, float, float]
    heading_deg: float
    elevation_deg: float
    px_per_m: float
    frame_px: int
    step_px: int
    render_px: int
    z_range: tuple[float, float]

    @classmethod
    def load(cls, view: str | None = None, path: Path = ROOT / "project.json") -> "Camera":
        """The camera of one view (h0, h90, ...); without a view, the first one."""
        c = json.loads(path.read_text())
        heading = c["views"][view] if view else c["heading_deg"]
        return cls(tuple(c["anchor"]), heading, c["elevation_deg"], c["px_per_m"],
                   c["frame_px"], c["step_px"], c["render_px"], tuple(c["z_range"]))

    # --- geometry -----------------------------------------------------------
    @property
    def frame_m(self) -> float:          # metres across one frame (ortho scale)
        return self.frame_px / self.px_per_m

    @property
    def step_m(self) -> float:           # metres between neighbouring frame centres
        return self.step_px / self.px_per_m

    @property
    def axes(self):
        """right, up, forward (ground) unit vectors in world coordinates."""
        h, e = math.radians(self.heading_deg), math.radians(self.elevation_deg)
        fwd = np.array([math.sin(h), math.cos(h), 0.0])
        right = np.array([math.cos(h), -math.sin(h), 0.0])
        up = math.sin(e) * fwd + np.array([0.0, 0.0, math.cos(e)])
        return right, up, fwd

    def to_screen(self, xyz) -> np.ndarray:
        """World points (N, 3) -> screen (N, 2) in metres from the anchor."""
        p = np.atleast_2d(np.asarray(xyz, float)) - np.array(self.anchor)
        right, up, _ = self.axes
        return np.stack([p @ right, p @ up], axis=1)

    def to_ground(self, uv, z: float) -> np.ndarray:
        """Screen points (N, 2) -> world (N, 3) at height z."""
        uv = np.atleast_2d(np.asarray(uv, float))
        right, _, fwd = self.axes
        e = math.radians(self.elevation_deg)
        dz = z - self.anchor[2]
        s = (uv[:, 1] - math.cos(e) * dz) / math.sin(e)
        p = np.array(self.anchor)[None, :2] + uv[:, :1] * right[None, :2] + s[:, None] * fwd[None, :2]
        return np.column_stack([p, np.full(len(p), z)])

    def frame_center(self, i: int, j: int) -> tuple[float, float]:
        return i * self.step_m, -j * self.step_m

    def frame_rect(self, i: int, j: int, owned: bool = False):
        """Screen rectangle (u0, v0, u1, v1) of the whole frame, or only the
        step x step block it owns in the stitched map."""
        cu, cv = self.frame_center(i, j)
        half = (self.step_m if owned else self.frame_m) / 2
        return cu - half, cv - half, cu + half, cv + half

    def frame_footprint(self, i: int, j: int) -> np.ndarray:
        """Ground (x, y) points that can appear in frame (i, j) for any height
        in z_range: the convex outline of the frame projected at both heights."""
        u0, v0, u1, v1 = self.frame_rect(i, j)
        corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        pts = [self.to_ground(corners, z)[:, :2] for z in self.z_range]
        return np.vstack(pts)


def views() -> dict[str, float]:
    """View name -> camera heading in degrees, in the order the map turns through them."""
    return json.loads((ROOT / "project.json").read_text())["views"]


def frame_id(view: str, i: int, j: int) -> str:
    return f"{view}_f{i}_{j}"


def parse_frame_id(fid: str) -> tuple[str, int, int]:
    view, rest = fid.split("_f", 1)
    i, j = rest.split("_")
    return view, int(i), int(j)
