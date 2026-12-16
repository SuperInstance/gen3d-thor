# Single 3/4-view preview render for one GLB: Cycles on GPU.
# Usage: blender -b -noaudio --python render_preview.py -- <asset.glb> <out.png>
# Adapted from ~/sitka-distill/gen3d/turntable_gen.py (12-frame orbit version).
# Trap carried over: this distro Blender 4.0.2 lacks OpenImageDenoiser and
# Cycles denoising defaults on -> renders abort to black. use_denoising=False.
import bpy, math, os, sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
glb, out_png = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)

mins = Vector((1e9, 1e9, 1e9)); maxs = Vector((-1e9, -1e9, -1e9))
for ob in bpy.context.scene.objects:
    if ob.type == "MESH":
        for corner in ob.bound_box:
            w = ob.matrix_world @ Vector(corner)
            mins = Vector(map(min, mins, w)); maxs = Vector(map(max, maxs, w))
centre = (mins + maxs) / 2
radius = max((maxs - mins).length / 2, 0.5)

sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(50), 0, math.radians(35))
bpy.context.scene.collection.objects.link(sun)
fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "AREA"))
fill.data.energy = 250; fill.data.shape = "DISK"; fill.data.size = radius * 4
fill.location = centre + Vector((-radius * 3, -radius * 3, radius * 2.5))
fill.rotation_euler = (math.radians(60), 0, math.radians(-45))
bpy.context.scene.collection.objects.link(fill)
world = bpy.data.worlds.new("w"); bpy.context.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.25, 0.28, 0.32, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.7

pivot = bpy.data.objects.new("pivot", None); pivot.location = centre
bpy.context.scene.collection.objects.link(pivot)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
dist = radius * 2.6
cam.location = centre + Vector((0, -dist, radius * 0.9))
cam.parent = pivot
con = cam.constraints.new("TRACK_TO"); con.target = pivot
con.track_axis = "TRACK_NEGATIVE_Z"; con.up_axis = "UP_Y"
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam
pivot.rotation_euler = (0, 0, math.radians(35))

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.cycles.samples = 48
scene.cycles.use_denoising = False
scene.render.resolution_x = 640
scene.render.resolution_y = 640
scene.render.filepath = out_png
scene.render.image_settings.file_format = "PNG"
bpy.ops.render.render(write_still=True)
print("PREVIEW_OK", out_png)
