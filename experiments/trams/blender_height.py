"""Like pipeline/blender_render.py, but each pixel stores the height (world z) of the surface it shows.

16-bit grey PNG: value / 65535 * 400 + 150 = metres above sea level; 0 = nothing there.
"""
import json, math, os, sys
import bpy
from mathutils import Euler, Vector

job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
ox, oy = job["offset"]

mat = bpy.data.materials.new("height")
mat.use_nodes = True
nt = mat.node_tree
for n in list(nt.nodes):
    nt.nodes.remove(n)
geo = nt.nodes.new("ShaderNodeNewGeometry")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
mapr = nt.nodes.new("ShaderNodeMapRange")
mapr.inputs[1].default_value, mapr.inputs[2].default_value = 150.0, 550.0
mapr.inputs[3].default_value, mapr.inputs[4].default_value = 0.0, 1.0
emit = nt.nodes.new("ShaderNodeEmission")
out = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(geo.outputs["Position"], sep.inputs[0])
nt.links.new(sep.outputs["Z"], mapr.inputs[0])
nt.links.new(mapr.outputs[0], emit.inputs["Color"])
nt.links.new(emit.outputs[0], out.inputs["Surface"])

for p in job["objs"]:
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=p, forward_axis="Y", up_axis="Z")
    for ob in set(bpy.data.objects) - before:
        ob.location -= Vector((ox, oy, 0))
        ob.data.materials.clear()
        ob.data.materials.append(mat)
print("imported", len(job["objs"]), flush=True)

try:
    scene.render.engine = "CYCLES"
except TypeError as e:
    print(e); raise
scene.cycles.samples = 1
scene.cycles.use_denoising = False
scene.cycles.pixel_filter_type = "BOX"
scene.cycles.filter_width = 0.01
scene.cycles.max_bounces = 0
scene.world = bpy.data.worlds.new("w")
scene.world.color = (0, 0, 0)
vts = [i.identifier for i in bpy.types.ColorManagedViewSettings.bl_rna.properties["view_transform"].enum_items]
scene.view_settings.view_transform = "Raw" if "Raw" in vts else "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure, scene.view_settings.gamma = 0, 1
scene.render.dither_intensity = 0
scene.render.resolution_x = scene.render.resolution_y = job["render_px"]
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "BW"
scene.render.image_settings.color_depth = "16"
print("view transform", scene.view_settings.view_transform, flush=True)

cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.clip_start, cam_data.clip_end = 1, 10000
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
if job.get("nadir"):
    # straight down over the box x0, y0, x1, y1 (S-JTSK), at job["m_per_px"]
    x0, y0, x1, y1 = job["nadir"]
    w, h = x1 - x0, y1 - y0
    scene.render.resolution_x, scene.render.resolution_y = round(w / job["m_per_px"]), round(h / job["m_per_px"])
    cam_data.ortho_scale = max(w, h)
    cam.rotation_euler = Euler((0, 0, 0), "XYZ")
    cam.location = Vector(((x0 + x1) / 2 - ox, (y0 + y1) / 2 - oy, 2000))
    scene.render.filepath = os.path.join(job["out_dir"], "nadir.png")
    bpy.ops.render.render(write_still=True)
    print("rendered nadir", flush=True)
    sys.exit(0)
cam_data.ortho_scale = job["frame_m"]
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
