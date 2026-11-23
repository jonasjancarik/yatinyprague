"""Blender side of render_batch.py: import mesh tiles once, render a list of frames.

blender -b -P pipeline/blender_render.py -- job.json

job.json: objs, offset [x, y], anchor_z, heading_deg, elevation_deg, frame_m,
render_px, out_dir, frames [{id, u, v}] (frame centres in screen metres).
"""
import json
import math
import os
import sys

import bpy
from mathutils import Euler, Vector

job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
ox, oy = job["offset"]

for p in job["objs"]:
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=p, forward_axis="Y", up_axis="Z")
    tag = os.path.basename(p).replace("-mesh.obj", "")
    for ob in set(bpy.data.objects) - before:
        ob.location -= Vector((ox, oy, 0))
        # every IPR tile calls its material "0"; rename so the next import can't reuse it
        for slot in ob.material_slots:
            if slot.material and not slot.material.name.startswith("t"):
                slot.material.name = "t" + tag
print("imported", len(job["objs"]), "tiles", flush=True)

# Flat textured shading: daylight is already baked into the mesh texture.
scene.render.engine = "BLENDER_WORKBENCH"
sh = scene.display.shading
sh.light = "FLAT"
sh.color_type = "TEXTURE"
sh.background_type = "WORLD"
scene.world = bpy.data.worlds.new("w")
scene.world.color = (0.02, 0.02, 0.025)
scene.display.render_aa = "32"
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x = scene.render.resolution_y = job["render_px"]
scene.render.image_settings.file_format = "PNG"

cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = job["frame_m"]
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
e, h = math.radians(job["elevation_deg"]), math.radians(job["heading_deg"])
cam.rotation_euler = Euler((math.pi / 2 - e, 0, -h), "XYZ")
bpy.context.view_layer.update()
rot = cam.rotation_euler.to_matrix()
right, up, back = rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0)), rot @ Vector((0, 0, 1))
anchor = Vector((0, 0, job["anchor_z"]))

# The camera is orthographic, so sliding it along its view axis doesn't change the picture.
# Each frame slides it until the frame's bottom edge is TOP metres up, above everything in the
# city, and clips a little below sea level. A fixed distance along the view axis would put the
# camera underground in the near rows of the map (j >= 7) and leave the ground past the far
# clip in the far rows (j <= -17).
TOP, BOTTOM = 2000.0, -100.0
half = up.z * job["frame_m"] / 2  # height of the frame's top edge above its centre
cam_data.clip_start = 1
cam_data.clip_end = (TOP + 2 * half - BOTTOM) / back.z

os.makedirs(job["out_dir"], exist_ok=True)
for f in job["frames"]:
    centre = anchor + right * f["u"] + up * f["v"]
    cam.location = centre + back * ((TOP + half - centre.z) / back.z)
    scene.render.filepath = os.path.join(job["out_dir"], f["id"] + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", f["id"], flush=True)
