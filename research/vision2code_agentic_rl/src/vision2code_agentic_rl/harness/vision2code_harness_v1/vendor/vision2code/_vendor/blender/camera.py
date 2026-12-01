"""Deterministic main / alternate / clay renders for both object and scene tasks."""

import math

import bpy
from mathutils import Quaternion, Vector
from signatures import geometry_matches


def bounds():
    points = []
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        obj = instance.object
        if obj.type not in {"MESH", "CURVE", "FONT", "SURFACE", "META"} or obj.hide_render:
            continue
        mesh = obj.to_mesh()
        if mesh is not None:
            if len(mesh.polygons):
                points.extend(instance.matrix_world @ v.co for v in mesh.vertices)
            obj.to_mesh_clear()
    if not points:
        raise ValueError("No evaluated visible geometry")
    low = Vector([min(p[i] for p in points) for i in range(3)])
    high = Vector([max(p[i] for p in points) for i in range(3)])
    size = max(high - low)
    if not 0.001 <= size <= 1000:
        raise ValueError("Invalid scene size")
    return points, low, high, size


def frame(camera, points, center, size, aspect, config):
    direction = Vector(config.get("direction", [1.5, -2.5, 1.5]))
    padding = float(config.get("padding", 1.15))
    lens = float(config.get("lens", 50))
    roll_degrees = float(config.get("roll_degrees", 0))
    projection = config.get("projection", "ORTHO")
    if (
        projection not in ("ORTHO", "PERSP")
        or not 0.1 <= padding <= 3
        or not 15 <= lens <= 150
        or direction.length < 0.01
        or not all(math.isfinite(v) for v in direction)
        or not math.isfinite(roll_degrees)
        or abs(roll_degrees) > 360
    ):
        raise ValueError("Invalid CAMERA specification")
    direction.normalize()
    camera.data.type = projection
    camera.data.lens = lens
    camera.data.sensor_width = 36
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.clip_end = max(1000, size * 20)
    camera.location = center + direction * size * 4
    camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    if roll_degrees:
        # Rotate about the optical axis before computing projected bounds, so
        # framing/padding also account for the new image-plane orientation.
        camera.rotation_euler = (
            camera.rotation_euler.to_quaternion()
            @ Quaternion((0, 0, 1), math.radians(roll_degrees))
        ).to_euler()
    local = [camera.rotation_euler.to_matrix().transposed() @ (p - center) for p in points]
    width = max(v.x for v in local) - min(v.x for v in local)
    height = max(v.y for v in local) - min(v.y for v in local)
    camera.data.ortho_scale = max(width, height * aspect) * padding
    if projection == "PERSP":
        distance = max(width, height * aspect) * padding * lens / 36 + max(v.z for v in local)
        camera.location = center + direction * max(distance, size * 0.6)
    offset = Vector(
        (
            (max(v.x for v in local) + min(v.x for v in local)) / 2,
            (max(v.y for v in local) + min(v.y for v in local)) / 2,
            0,
        )
    )
    camera.location += camera.rotation_euler.to_matrix() @ offset
    camera.data.shift_x = float(config.get("shift_x", 0))
    camera.data.shift_y = float(config.get("shift_y", 0))
    if not all(
        math.isfinite(v) and abs(v) <= 1 for v in (camera.data.shift_x, camera.data.shift_y)
    ):
        raise ValueError("Invalid camera shift")
    bpy.context.view_layer.update()


def render(inspector):
    root, request, report = inspector.root, inspector.request, inspector.report
    scene = bpy.context.scene
    points, low, high, size = bounds()
    center = (low + high) / 2
    whole_scene = request["task"]["scope"] == "scene"
    view = request.get("view")
    if not whole_scene and not view:
        for obj in list(scene.objects):
            if obj.type in {"CAMERA", "LIGHT"}:
                bpy.data.objects.remove(obj, do_unlink=True)
        scene.world = bpy.data.worlds.new("StudioWorld")
        scene.world.use_nodes = True
        scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.15, 0.18, 0.23, 1)
        scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.45
    if scene.camera is None:
        camera = bpy.data.objects.new("DeliveryCamera", bpy.data.cameras.new("DeliveryCamera"))
        scene.collection.objects.link(camera)
        scene.camera = camera
        auto_camera = True
    else:
        camera = scene.camera
        auto_camera = False
    if not any(o.type == "LIGHT" for o in scene.objects):
        for name, offset, power in [
            ("Key", (-2, -3, 4), 170),
            ("Fill", (3, -1, 2), 90),
            ("Rim", (1, 3, 3), 190),
        ]:
            light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
            scene.collection.objects.link(light)
            light.location = center + Vector(offset) * size
            light.data.energy = power * size**2
            light.data.shape = "DISK"
            light.data.size = size * 2
            light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()
    width, height = request["task"].get("image_size", [640, 640])
    config = request["render"]
    resolution = config["resolution"]
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = config["samples"]
    scene.cycles.use_denoising = True
    scene.cycles.seed = 1
    scene.cycles.use_animated_seed = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = config["threads"]
    scene.render.resolution_x = max(1, round(resolution * width / max(width, height)))
    scene.render.resolution_y = max(1, round(resolution * height / max(width, height)))
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if config['background'] == 'white' else "RGB"
    scene.render.film_transparent = config['background'] == 'white'
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = "AgX"
    bpy.context.preferences.filepaths.save_version = 0
    for layer in scene.view_layers:
        layer.material_override = None
    camera_config = inspector.namespace.get("CAMERA", {})
    if view:
        az, el = math.radians(view["azimuth"]), math.radians(view["elevation"])
        camera_config = {
            "direction": [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
            "padding": 1.15 / view["zoom"],
            "projection": view["projection"],
        }
    if auto_camera or not whole_scene or view:
        frame(camera, points, center, size, width / height, camera_config)
    inspector.project_geometry()
    resolution_x = scene.render.resolution_x
    resolution_y = scene.render.resolution_y
    projection = camera.calc_matrix_camera(
        bpy.context.evaluated_depsgraph_get(),
        x=resolution_x, y=resolution_y,
        scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y,
    )
    world_to_clip = projection @ camera.matrix_world.inverted()
    report["camera"] = {
        "matrix_world": [list(v) for v in camera.matrix_world],
        "projection": camera.data.type,
        "resolution": [resolution_x, resolution_y],
        "world_to_clip": [list(row) for row in world_to_clip],
        "world_bounds": [list(low), list(high)],
    }
    scene.render.filepath = str(root / "color.png")
    bpy.ops.render.render(write_still=True)
    scene.render.filepath = "//color.png"
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "scene.blend"), compress=True)
    if config["auxiliary_views"]:
        white = bpy.data.materials.new("QA_WhiteClay")
        white.use_nodes = True
        bsdf = white.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.75, 0.75, 0.75, 1)
        bsdf.inputs["Roughness"].default_value = 0.8
        for layer in scene.view_layers:
            layer.material_override = white
        scene.render.filepath = str(root / "white.png")
        bpy.ops.render.render(write_still=True)
        silhouette = bpy.data.materials.new("QA_Silhouette")
        silhouette.use_nodes = True
        nodes = silhouette.node_tree.nodes
        nodes.clear()
        emission = nodes.new("ShaderNodeEmission")
        output = nodes.new("ShaderNodeOutputMaterial")
        silhouette.node_tree.links.new(emission.outputs[0], output.inputs["Surface"])
        for layer in scene.view_layers:
            layer.material_override = silhouette
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        scene.cycles.samples = 1
        scene.render.filepath = str(root / "silhouette.png")
        bpy.ops.render.render(write_still=True)
        for layer in scene.view_layers:
            layer.material_override = white
        scene.render.film_transparent = False
        scene.render.image_settings.color_mode = "RGB"
        scene.cycles.samples = config["samples"]
        frame(
            camera,
            points,
            center,
            size,
            width / height,
            {"direction": [-1.5, 2.5, 1.5], "padding": 1.2},
        )
        scene.render.filepath = str(root / "alternate.png")
        bpy.ops.render.render(write_still=True)
    bpy.ops.wm.open_mainfile(filepath=str(root / "scene.blend"), load_ui=False, use_scripts=False)
    if not geometry_matches(inspector.audit(), report["geometry"]):
        raise ValueError("Geometry changed on reopening blend")
    if inspector.image_fingerprints() != report["texture_fingerprints"]:
        raise ValueError("Texture pixels changed on reopening blend")
    if inspector.material_fingerprints() != report["material_fingerprints"]:
        raise ValueError("Material state changed on reopening blend")
