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
cam_data.clip_start, cam_data.clip_end = 1, 10000
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
e, h = math.radians(job["elevation_deg"]), math.radians(job["heading_deg"])
cam.rotation_euler = Euler((math.pi / 2 - e, 0, -h), "XYZ")
bpy.context.view_layer.update()
rot = cam.rotation_euler.to_matrix()
right, up, back = rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0)), rot @ Vector((0, 0, 1))
anchor = Vector((0, 0, job["anchor_z"]))

os.makedirs(job["out_dir"], exist_ok=True)
for f in job["frames"]:
    cam.location = anchor + right * f["u"] + up * f["v"] + back * 3000
    scene.render.filepath = os.path.join(job["out_dir"], f["id"] + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", f["id"], flush=True)
