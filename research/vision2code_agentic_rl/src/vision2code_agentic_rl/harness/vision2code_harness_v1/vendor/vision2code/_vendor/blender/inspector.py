"""Runtime geometry and reversible tool evidence, ported from the production validators.

Only imported by Blender inside the jail. See docs/source-map.json for provenance.
"""

import ast
import base64
import hashlib
import json
import math
import zlib
from array import array
from collections import OrderedDict
from typing import Any

import bmesh
import bpy
from failures import ExecutionInfrastructureError, record_evidence_error
from mathutils import Matrix, Vector
from signatures import canonical_rotation, geometry_matches, mesh_face_coordinates


def target_type(target):
    aliases = {
        "ARMATURE": "ArmatureModifier",
        "SKIN": "SkinModifier",
        "LATTICE": "LatticeModifier",
        "CURVE": "CurveModifier",
        "IK": "KinematicConstraint",
        "shape_key_add": "Object.shape_key_add",
    }
    name = target.removeprefix("bpy.types.")
    return aliases.get(name, name)


def mesh_snapshot_key(mesh: bpy.types.Mesh, matrix: Matrix) -> bytes:
    """Fingerprint every exact evaluated input consumed by mesh_state.

    This key is deliberately stricter than the quantized audit signatures:
    topology order, raw float32 coordinates/UVs, bindings and transform must all
    agree. No Blender datablock identity or update flag is trusted for reuse.
    """
    digest = hashlib.sha256()

    def add_buffer(collection: Any, field: str, components: int, typecode: str) -> None:
        values = array(typecode, [0]) * (components * len(collection))
        collection.foreach_get(field, values)
        digest.update(len(values).to_bytes(8, "little"))
        digest.update(values)

    add_buffer(mesh.vertices, "co", 3, "f")
    add_buffer(mesh.loops, "vertex_index", 1, "I")
    for field in ("loop_start", "loop_total", "material_index"):
        add_buffer(mesh.polygons, field, 1, "I")
    layers = sorted(mesh.uv_layers, key=lambda layer: layer.name)
    for layer in layers:
        add_buffer(layer.data, "uv", 2, "f")
    metadata = (
        tuple(tuple(row) for row in matrix),
        [material.name if material else None for material in mesh.materials],
        [(layer.name, layer.active_render) for layer in layers],
    )
    digest.update(repr(metadata).encode())
    return digest.digest()


class Inspector:
    def __init__(self, root, request, report, namespace):
        self.root = root
        self.request = request
        self.report = report
        self.namespace = namespace
        # Only successful complete signatures are retained. Bound the cache to
        # eight entries of at most 8 MiB each; it lives for one Blender process.
        self._mesh_state_cache = OrderedDict()

    def audit(self):
        r, converted = {}, {}

        for obj in bpy.context.scene.objects:
            if obj.type not in {"MESH", "CURVE", "FONT", "SURFACE", "META"} or obj.hide_render:
                continue
            state = self.mesh_state(obj, vertex_limit=self.request["render"]["max_vertices"],
                                    use_cache=True)
            r[obj.name] = state
            if obj.type != "MESH":
                evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                matrix = tuple(v for row in evaluated.matrix_world for v in row)
                converted.setdefault((obj.name, None, matrix), []).append(state)
        # Un-realized geometry/collection instances render too; account for every
        # evaluated placement rather than only the original object datablock.
        instances = []
        graph = bpy.context.evaluated_depsgraph_get()
        for instance in graph.object_instances:
            obj = instance.object
            if (
                instance.is_instance
                and obj.type in {"MESH", "CURVE", "FONT", "SURFACE", "META"}
                and not obj.hide_render
            ):
                matrix = instance.matrix_world.copy()
                original = obj.original
                parent = instance.parent.original.name if instance.parent else None
                if parent == original.name:
                    parent = None
                metadata = (obj.name, original.name, original.type, obj.type, parent)
                # RNA instance objects are transient: retain only plain Python
                # values past the iterator step, never evaluated object pointers.
                instances.append(
                    (
                        metadata,
                        tuple(v for row in matrix for v in row),
                        self.mesh_state(obj, matrix, evaluated=True,
                                        vertex_limit=self.request["render"]["max_vertices"],
                                        use_cache=True),
                    )
                )
        # Blender exposes a beveled curve both as CURVE and as an implicit MESH
        # instance. Match these representations one-for-one, preserving distinct
        # placements and all genuine (including coincident) mesh instances.
        for metadata, matrix, state in instances:
            _, original, original_type, evaluated_type, parent = metadata
            if original_type != "MESH" and evaluated_type != "MESH":
                converted.setdefault((original, parent, matrix), []).append(state)
        instances.sort(key=lambda entry: (entry[0][0], entry[1]))
        index = 0
        for metadata, matrix, state in instances:
            name, original, original_type, evaluated_type, parent = metadata
            key = (original, parent, matrix)
            if original_type != "MESH" and evaluated_type == "MESH":
                companions = converted.get(key, [])
                matched = next(
                    (
                        i
                        for i, other in enumerate(companions)
                        if geometry_matches({name: state}, {name: other})
                    ),
                    None,
                )
                if matched is not None:
                    companions.pop(matched)
                    continue
            r[f"instance:{name}:{index}"] = state
            index += 1
        if sum((v["faces"] for v in r.values())) < self.request["render"]["min_faces"]:
            raise ValueError("Empty or insufficient asset geometry")
        if sum((v["vertices"] for v in r.values())) > self.request["render"]["max_vertices"]:
            raise ValueError("Geometry budget exceeded")
        return r

    def bm_signature(self, bm):
        coords = {v: tuple((round(float(x), 7) for x in v.co)) for v in bm.verts}
        verts = sorted(coords.values())
        edges = sorted((tuple(sorted((coords[e.verts[0]], coords[e.verts[1]]))) for e in bm.edges))
        faces = []
        for f in bm.faces:
            seq = tuple((coords[v] for v in f.verts))
            if seq:
                faces.append(min((seq[i:] + seq[:i] for i in range(len(seq)))))
        uv_state = []
        for name in sorted(bm.loops.layers.uv.keys()):
            layer = bm.loops.layers.uv[name]
            uv_faces = []
            for face in bm.faces:
                seq = tuple(
                    (
                        (coords[loop.vert], tuple((round(float(x), 7) for x in loop[layer].uv)))
                        for loop in face.loops
                    )
                )
                if seq:
                    uv_faces.append(min((seq[i:] + seq[:i] for i in range(len(seq)))))
            uv_state.append((name, sorted(uv_faces)))
        return hashlib.sha256(repr((verts, edges, sorted(faces), uv_state)).encode()).hexdigest()

    def check_flat_print(self, ns):
        if not self.request["task"].get("require_flat_print"):
            return
        features = self.namespace.get("PRINT_FEATURES")
        checks = []
        if not isinstance(features, list) or not features:
            raise ValueError(
                "Flat print contract requires PRINT_FEATURES metadata and color-only masks"
            )
        for f in features:
            if not isinstance(f, dict) or not f.get("id") or f.get("geometry_objects") != []:
                raise ValueError("Flat print cannot have separate/extruded geometry: " + str(f))
            for field in ("id", "material", "mask_node"):
                if not isinstance(f.get(field), str) or not f[field].strip():
                    raise ValueError("Print feature requires a nonempty string " + field)
            mat = bpy.data.materials.get(f["material"])
            if not mat or not mat.use_nodes:
                raise ValueError("Missing printed host material")
            if not any(
                (
                    any((slot.material == mat for slot in ob.material_slots))
                    for ob in bpy.context.scene.objects
                    if ob.type == "MESH"
                )
            ):
                raise ValueError("Print material is not assigned to host geometry")
            node = mat.node_tree.nodes.get(f["mask_node"])
            if not node:
                raise ValueError("Missing actual print mask node")
            todo = [node]
            seen = set()
            has_color = False
            while todo:
                n = todo.pop()
                if n.name in seen:
                    continue
                seen.add(n.name)
                for sock in n.outputs:
                    for link in sock.links:
                        dst = link.to_node
                        name = link.to_socket.name
                        if name in ("Normal", "Displacement") or (
                            dst.type == "BUMP" and name == "Height"
                        ):
                            raise ValueError(
                                "Printed mask feeds geometric relief: "
                                + f["id"]
                                + " -> "
                                + dst.name
                                + "."
                                + name
                            )
                        if dst.type == "BSDF_PRINCIPLED" and name in ("Base Color", "Roughness"):
                            has_color = True
                        todo.append(dst)
            if not has_color:
                raise ValueError("Print mask does not reach base color or roughness")
            checks.append(
                {
                    "feature": f["id"],
                    "material": mat.name,
                    "mask_node": node.name,
                    "color_only_graph": True,
                }
            )
        self.report["surface_representation_audit"] = checks

    def used_materials(self):
        """Only delivered scene materials, including those assigned by geometry nodes.

        Factory-startup orphan meshes can retain a material user until save/reopen;
        they are not part of the asset and must not enter its appearance signature.
        """
        materials = {}
        for instance in bpy.context.evaluated_depsgraph_get().object_instances:
            obj = instance.object
            if obj.hide_render or obj.type not in {"MESH", "CURVE", "FONT", "SURFACE", "META"}:
                continue
            mesh = obj.to_mesh()
            if mesh is not None:
                for material in mesh.materials:
                    if material is not None:
                        materials[material.name] = material
                obj.to_mesh_clear()
        return [materials[name] for name in sorted(materials)]

    def image_fingerprints(self):
        images, visited = {}, set()

        def collect(tree):
            if tree is None or tree.as_pointer() in visited:
                return
            visited.add(tree.as_pointer())
            for node in tree.nodes:
                if node.type == "TEX_IMAGE" and node.image:
                    images[node.image.name] = node.image
                if node.type == "GROUP":
                    collect(node.node_tree)

        for material in self.used_materials():
            if material.use_nodes:
                collect(material.node_tree)
        if self.request["task"]["scope"] == "scene" and bpy.context.scene.world:
            collect(bpy.context.scene.world.node_tree)
        result = {}
        for name, im in images.items():
            pixels = bytes((max(0, min(255, round(v * 255))) for v in im.pixels))
            result[name] = {
                "size": list(im.size),
                "pixel_sha256_8bit": hashlib.sha256(pixels).hexdigest(),
                "rgb_sha256_8bit": hashlib.sha256(
                    bytes((v for (i, v) in enumerate(pixels) if i % 4 != 3))
                ).hexdigest(),
                "alpha_sha256_8bit": hashlib.sha256(pixels[3::4]).hexdigest(),
                "alpha_mode": im.alpha_mode,
                "colorspace": im.colorspace_settings.name,
            }
        return result

    def material_fingerprints(self):
        """Appearance state that can change without changing mesh vertices or pixels."""

        def value(item):
            if isinstance(item, (str, int, float, bool)) or item is None:
                return item
            if isinstance(item, set):
                return sorted(item)
            if isinstance(item, bpy.types.ID):
                return (item.bl_rna.identifier, item.name)
            return tuple(item)

        def graph(tree, seen):
            if tree is None or tree.as_pointer() in seen:
                return None
            seen.add(tree.as_pointer())
            nodes = []
            for node in tree.nodes:
                properties = {}
                for prop in node.bl_rna.properties:
                    if not prop.is_readonly and prop.type in {
                        "BOOLEAN",
                        "INT",
                        "FLOAT",
                        "STRING",
                        "ENUM",
                    }:
                        properties[prop.identifier] = value(getattr(node, prop.identifier))
                    elif prop.type == "POINTER":
                        pointed = getattr(node, prop.identifier)
                        if isinstance(pointed, bpy.types.ID):
                            properties[prop.identifier] = value(pointed)
                sockets = [
                    (side, index, sock.name, value(sock.default_value))
                    for side, collection in (("inputs", node.inputs), ("outputs", node.outputs))
                    for index, sock in enumerate(collection)
                    if hasattr(sock, "default_value")
                ]
                nodes.append(
                    (
                        node.name,
                        node.bl_idname,
                        properties,
                        sockets,
                        graph(node.node_tree, seen) if node.type == "GROUP" else None,
                    )
                )
            links = sorted(
                (
                    link.from_node.name,
                    link.from_socket.identifier,
                    link.to_node.name,
                    link.to_socket.identifier,
                )
                for link in tree.links
            )
            return (nodes, links)

        result = {
            material.name: hashlib.sha256(
                repr(
                    (
                        tuple(material.diffuse_color),
                        graph(material.node_tree, set()) if material.use_nodes else None,
                    )
                ).encode()
            ).hexdigest()
            for material in self.used_materials()
        }
        if self.request["task"]["scope"] == "scene" and bpy.context.scene.world:
            world = bpy.context.scene.world
            result["world:" + world.name] = hashlib.sha256(
                repr(
                    (tuple(world.color), graph(world.node_tree, set()) if world.use_nodes else None)
                ).encode()
            ).hexdigest()
        return result

    def independent_diagnostics(self):
        from mathutils.bvhtree import BVHTree

        dg = bpy.context.evaluated_depsgraph_get()
        objects = []
        spatial = {}
        for o in list(bpy.context.scene.objects):
            if o.type not in {"MESH", "CURVE", "FONT", "SURFACE", "META"} or o.hide_render:
                continue
            ev = o.evaluated_get(dg)
            me = ev.to_mesh()
            if me is None:
                continue
            pts = [ev.matrix_world @ v.co for v in me.vertices]
            faces = [tuple(f.vertices) for f in me.polygons]
            row = {
                "name": o.name,
                "vertices": len(pts),
                "faces": len(faces),
                "role": "visible_output",
                "modifiers": [
                    {"name": m.name, "type": m.type, "enabled": m.show_viewport}
                    for m in o.modifiers
                ],
            }
            if pts:
                low = [min((p[i] for p in pts)) for i in range(3)]
                high = [max((p[i] for p in pts)) for i in range(3)]
                row.update(
                    bounds_world=[low, high], dimensions_world=[b - a for (a, b) in zip(low, high)]
                )
                if faces and len(pts) < 100000:
                    try:
                        spatial[o.name] = (
                            pts[:: max(1, len(pts) // 128)],
                            BVHTree.FromPolygons(pts, faces, all_triangles=False),
                            low,
                            high,
                        )
                    except Exception as exc:
                        errors = []
                        record_evidence_error(errors, exc)
                        row["spatial_probe_errors"] = errors
            objects.append(row)
            ev.to_mesh_clear()
        pairs = []
        names = list(spatial)
        for i, n in enumerate(names):
            a = spatial[n]
            for m in names[i + 1 :]:
                b = spatial[m]
                gap = math.sqrt(
                    sum((max(0, a[2][k] - b[3][k], b[2][k] - a[3][k]) ** 2 for k in range(3)))
                )
                pairs.append((gap, n, m))
        measured = []
        for gap, n, m in sorted(pairs)[:40]:
            (a, b) = (spatial[n], spatial[m])
            dist = []
            for pts, tree in [(a[0], b[1]), (b[0], a[1])]:
                for p in pts:
                    hit = tree.find_nearest(p)
                    if hit and hit[0] is not None:
                        dist.append(hit[3])
            measured.append(
                {
                    "a": n,
                    "b": m,
                    "aabb_gap_lower_bound": gap,
                    "sampled_surface_distance_upper_bound": min(dist) if dist else None,
                    "scope": "Bounds/sample distances only; not an exact contact, penetration, or connectivity verdict.",
                }
            )
        return {
            "objects": objects,
            "nearest_pairs": measured,
            "empty_visible_objects": [r["name"] for r in objects if not r["faces"]],
            "scope": "Trusted evaluated world-space geometry; no model-written pass flags. No semantic connectivity inferred from object count.",
        }

    def mesh_state(self, obj, matrix=None, *, evaluated=False, vertex_limit=None,
                   use_cache: bool = False):
        # An instance belongs to the current depsgraph. Updating that graph here
        # invalidates its RNA pointer and can crash Blender in to_mesh_clear().
        if evaluated:
            ev = obj
        else:
            bpy.context.view_layer.update()
            ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.to_mesh()
        matrix = ev.matrix_world if matrix is None else matrix
        if me is None:
            return {"vertices": 0, "faces": 0, "sha256": None}
        # A single evaluated mesh exceeding the scene-wide limit cannot pass
        # the unchanged aggregate audit. Reject before the expensive canonical
        # geometry/UV fingerprints; do not apply scene limits to probe states.
        if vertex_limit is not None and len(me.vertices) > vertex_limit:
            count = len(me.vertices)
            ev.to_mesh_clear()
            raise ValueError(
                f"Geometry budget exceeded: evaluated mesh {obj.name!r} has "
                f"{count} vertices; scene limit is {vertex_limit}. "
                "Reduce mesh subdivisions or generated vertex count."
            )
        cache_key = mesh_snapshot_key(me, matrix) if use_cache else None
        if cache_key in self._mesh_state_cache:
            cached = self._mesh_state_cache[cache_key]
            self._mesh_state_cache.move_to_end(cache_key)
            ev.to_mesh_clear()
            return dict(cached)
        h = hashlib.sha256()
        quantized = []
        for v in me.vertices:
            xyz = matrix @ v.co
            if not all((math.isfinite(x) for x in xyz)):
                raise ValueError("Non-finite coordinate")
            h.update((",".join((f"{x:.5f}" for x in xyz)) + ";").encode())
            quantized.append(tuple(int(round(x * 100000)) for x in xyz))
        for p in me.polygons:
            h.update(str(tuple(p.vertices)).encode())
        canonical_faces = []
        appearances = []
        appearance_faces = []
        uv_layers = sorted(me.uv_layers, key=lambda layer: layer.name)
        # Blender stores float32 UVs. foreach_get into float32 buffers preserves
        # those exact values while avoiding a Python/RNA lookup per face corner.
        uv_buffers = []
        for layer in uv_layers:
            values = array("f", [0.0]) * (2 * len(layer.data))
            layer.data.foreach_get("uv", values)
            uv_buffers.append(values)
        for poly in me.polygons:
            try:
                coords = mesh_face_coordinates(quantized, poly.vertices)
            except ValueError:
                ev.to_mesh_clear()
                raise
            canonical_face = canonical_rotation(coords)
            canonical_faces.append(canonical_face)
            appearances.append(("", poly.material_index, canonical_face))
            raw_face = tuple(
                (
                    coordinate,
                    tuple(
                        float(v)
                        for values in uv_buffers
                        for v in (values[2 * index], values[2 * index + 1])
                    ),
                )
                for coordinate, index in zip(coords, poly.loop_indices, strict=True)
            )
            if not all(math.isfinite(v) for _, uv in raw_face for v in uv):
                raise ValueError("Non-finite UV coordinate")
            appearance_faces.append(
                (
                    poly.material_index,
                    canonical_rotation(raw_face, key=lambda corner: corner[0]),
                )
            )
            for layer_index, uv in enumerate(uv_layers):
                # raw_face already contains the exact Python floats read from
                # these corners. Reuse them instead of crossing Blender RNA
                # again for every layer and re-reading loop vertex indices.
                face = tuple(
                    (
                        coordinate,
                        # Keep the same explicit precision and layer ordering.
                        tuple(
                            int(round(v * 100000))
                            for v in values[2 * layer_index : 2 * layer_index + 2]
                        ),
                    )
                    for coordinate, values in raw_face
                )
                appearances.append(
                    (
                        uv.name,
                        poly.material_index,
                        canonical_rotation(face),
                    )
                )
        materials = [material.name if material else None for material in me.materials]
        layers = [(layer.name, layer.active_render) for layer in uv_layers]
        appearance = {
            "materials": materials,
            "layers": layers,
            "faces": sorted(
                appearance_faces,
                key=lambda face: (face[0], tuple(corner[0] for corner in face[1])),
            ),
        }
        r = {
            "vertices": len(me.vertices),
            "faces": len(me.polygons),
            "sha256": h.hexdigest(),
            "canonical_vertex_sha256": hashlib.sha256(repr(sorted(quantized)).encode()).hexdigest(),
            "canonical_face_sha256": hashlib.sha256(
                repr(sorted(canonical_faces)).encode()
            ).hexdigest(),
            "canonical_quantization": 1e-05,
            "uv_absolute_tolerance": 1e-05,
            # Retain exact values for the rare hash mismatch at a quantization
            # boundary. The shared comparator tolerates UVs only, never bindings.
            "material_uv_payload": base64.b64encode(
                zlib.compress(
                    json.dumps(appearance, separators=(",", ":"), allow_nan=False).encode()
                )
            ).decode(),
            "material_uv_sha256": hashlib.sha256(
                repr(
                    (
                        sorted(appearances),
                        materials,
                        layers,
                    )
                ).encode()
            ).hexdigest(),
        }
        ev.to_mesh_clear()
        if cache_key is not None and len(r["material_uv_payload"]) <= 8 * 1024 * 1024:
            self._mesh_state_cache[cache_key] = dict(r)
            self._mesh_state_cache.move_to_end(cache_key)
            if len(self._mesh_state_cache) > 8:
                self._mesh_state_cache.popitem(last=False)
        return r

    def observable(self):
        for obj in bpy.context.scene.objects:
            obj.update_tag()
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        rows = []
        geometry = {}
        for o in bpy.context.scene.objects:
            if o.hide_render or o.type not in {"MESH", "CURVE", "FONT", "SURFACE", "META"}:
                continue
            ev = o.evaluated_get(dg)
            me = ev.to_mesh()
            if me is None:
                continue
            verts = [tuple((round(x, 6) for x in ev.matrix_world @ v.co)) for v in me.vertices]
            faces = [(tuple(p.vertices), p.material_index) for p in me.polygons]
            attrs = []
            uv_names = {layer.name for layer in me.uv_layers}
            for a in me.attributes:
                if a.name.startswith(".") or a.name in uv_names:
                    continue
                vals = []
                for d in a.data:
                    for k in ("value", "vector", "color"):
                        if hasattr(d, k):
                            v = getattr(d, k)
                            try:
                                v = tuple((round(float(x), 6) for x in v))
                            except TypeError:
                                try:
                                    v = round(float(v), 6)
                                except (TypeError, ValueError):
                                    v = str(v)
                            vals.append(v)
                            break
                attrs.append((a.name, a.domain, a.data_type, vals))
            rows.append(
                (o.name, verts, faces, attrs, [m.name if m else None for m in me.materials])
            )
            ev.to_mesh_clear()
            # Keep the original strict geometry/non-UV/instance observation,
            # while comparing attached UVs through the shared lossless payload.
            # This evaluated object belongs to dg; do not update that graph here.
            geometry[o.name] = self.mesh_state(ev, evaluated=True)
        for inst in dg.object_instances:
            if inst.is_instance:
                rows.append(
                    (
                        "evaluated_instance",
                        inst.object.name,
                        tuple((round(x, 6) for row in inst.matrix_world for x in row)),
                    )
                )
        return {
            "geometry": geometry,
            "state_sha256": hashlib.sha256(repr(rows).encode()).hexdigest(),
        }

    def operation_state(self):
        geometry = {}
        rows = []
        for obj in bpy.context.scene.objects:
            if obj.type == "ARMATURE":
                bones = obj.data.edit_bones if obj.mode == "EDIT" else obj.data.bones
                rows.append(
                    (
                        obj.name,
                        "armature_rest",
                        [
                            (
                                b.name,
                                tuple(b.head),
                                tuple(b.tail),
                                b.parent.name if b.parent else None,
                            )
                            for b in bones
                        ],
                    )
                )
            elif obj.type == "MESH" and obj.mode == "EDIT":
                bm = bmesh.from_edit_mesh(obj.data)
                rows.append((obj.name, "edit_mesh", self.bm_signature(bm)))
                layer = bm.verts.layers.deform.active
                if layer:
                    rows.append(
                        (
                            obj.name,
                            "edit_weights",
                            [
                                sorted(((g, round(w, 7)) for (g, w) in v[layer].items()))
                                for v in bm.verts
                            ],
                        )
                    )
            elif obj.type in {"MESH", "CURVE", "FONT", "SURFACE", "META"} and (not obj.hide_render):
                geometry[obj.name] = self.mesh_state(obj)
                if obj.type in {"CURVE", "SURFACE"}:
                    if obj.mode == "EDIT":
                        obj.update_from_editmode()
                    rows.append(
                        (
                            obj.name,
                            "curve_spline_state",
                            [
                                (
                                    sp.type,
                                    sp.order_u,
                                    sp.use_cyclic_u,
                                    [
                                        (
                                            tuple(pt.co),
                                            round(pt.weight, 7),
                                            round(pt.radius, 7),
                                            round(pt.tilt, 7),
                                            round(pt.weight_softbody, 7),
                                        )
                                        for pt in sp.points
                                    ],
                                    [
                                        (
                                            tuple(pt.co),
                                            round(pt.radius, 7),
                                            round(pt.tilt, 7),
                                            round(pt.weight_softbody, 7),
                                        )
                                        for pt in sp.bezier_points
                                    ],
                                )
                                for sp in obj.data.splines
                            ],
                        )
                    )
                if obj.type == "MESH":
                    rows.append(
                        (
                            obj.name,
                            "vertex_weights",
                            [(g.index, g.name) for g in obj.vertex_groups],
                            [
                                (v.index, [(g.group, round(g.weight, 7)) for g in v.groups])
                                for v in obj.data.vertices
                            ],
                        )
                    )
        return {
            "geometry": geometry,
            "state_sha256": hashlib.sha256(repr(rows).encode()).hexdigest(),
        }

    @staticmethod
    def operation_matches(before, after):
        for state in (before, after):
            if (
                not isinstance(state, dict)
                or set(state) != {"geometry", "state_sha256"}
                or not isinstance(state["geometry"], dict)
                or not isinstance(state["state_sha256"], str)
                or not state["state_sha256"]
            ):
                raise ExecutionInfrastructureError("Malformed operation effect measurement")
        return before["state_sha256"] == after["state_sha256"] and geometry_matches(
            before["geometry"], after["geometry"]
        )

    def project_geometry(self):
        from bpy_extras.object_utils import world_to_camera_view

        scene = bpy.context.scene
        deps = bpy.context.evaluated_depsgraph_get()
        bindings = self.namespace.get("GEOMETRY_BINDINGS", {})
        result = {"parts": {}, "missing_bindings": []}
        for part in self.request["task"].get("geometry_contract", {}).get("parts", []):
            ident = part["id"]
            names = bindings.get(ident, []) if isinstance(bindings, dict) else []
            points = []
            if not isinstance(names, list):
                names = []
            for binding in names:
                name = binding.get("object") if isinstance(binding, dict) else binding
                group = binding.get("vertex_group") if isinstance(binding, dict) else None
                obj = scene.objects.get(name)
                if (
                    not obj
                    or obj.hide_render
                    or obj.type not in {"MESH", "CURVE", "SURFACE", "META"}
                ):
                    continue
                ev = obj.evaluated_get(deps)
                mesh = ev.to_mesh()
                if mesh:
                    for vertex in mesh.vertices:
                        if group:
                            vg = obj.vertex_groups.get(group)
                            if vg is None or not any(
                                (g.group == vg.index and g.weight > 0.25 for g in vertex.groups)
                            ):
                                continue
                        p = world_to_camera_view(scene, scene.camera, ev.matrix_world @ vertex.co)
                        if p.z > 0:
                            points.append((p.x, 1 - p.y))
                    ev.to_mesh_clear()
            if points:
                result["parts"][ident] = {
                    "bbox": [
                        min((p[0] for p in points)),
                        min((p[1] for p in points)),
                        max((p[0] for p in points)),
                        max((p[1] for p in points)),
                    ],
                    "objects": names,
                    "evaluated_vertices": len(points),
                }
            else:
                result["missing_bindings"].append(ident)
        self.report["projected_geometry"] = result
        if result["missing_bindings"]:
            self.report.setdefault("validation_errors", []).append(
                "Missing actual geometry bindings: " + str(result["missing_bindings"])
            )

    def safe(self, v):
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        if isinstance(v, (tuple, list)) and len(v) < 20:
            return [self.safe(x) for x in v]
        return "<" + type(v).__name__ + ">"

    def shader_checks(self):
        def nodes(tree, seen=None):
            seen = set() if seen is None else seen
            if tree.as_pointer() in seen:
                return
            seen.add(tree.as_pointer())
            for node in tree.nodes:
                yield node
                if node.type == "GROUP" and node.node_tree:
                    yield from nodes(node.node_tree, seen)

        for p in self.report["independent_tool_validation"]:
            typ = target_type(p["target"])
            if p["passed"] is True or not typ.startswith("ShaderNode"):
                continue
            for mat in list(bpy.data.materials):
                if not mat.use_nodes:
                    continue
                for n in list(nodes(mat.node_tree)):
                    if n.bl_idname != typ or n.mute:
                        continue
                    if not any((s.is_linked for s in n.outputs)):
                        continue
                    try:
                        normal = self.shader_snapshot()
                        try:
                            n.mute = True
                            disabled = self.shader_snapshot()
                        finally:
                            n.mute = False
                        restored = self.shader_snapshot()
                        delta = sum((abs(a - b) for (a, b) in zip(normal, disabled))) / len(normal)
                        noise = sum((abs(a - b) for (a, b) in zip(normal, restored))) / len(normal)
                        if delta > max(0.0001, noise * 10):
                            p["passed"] = True
                            p["status"] = "effect_verified"
                            p["evidence"].append(
                                {
                                    "kind": "shader_mute_render_restore",
                                    "material": mat.name,
                                    "node": n.name,
                                    "pixel_mean_absolute_change": delta,
                                    "restore_noise": noise,
                                    "resolution": 128,
                                    "samples": 8,
                                }
                            )
                    except Exception as e:
                        record_evidence_error(p["errors"], e)

    def shader_snapshot(self):
        s = bpy.context.scene
        if not s.camera:
            pts = []
            for o in s.objects:
                if o.type == "MESH" and (not o.hide_render):
                    pts.extend((o.matrix_world @ Vector(c) for c in o.bound_box))
            if not pts:
                raise ValueError("No mesh bounds for diagnostic camera")
            lo = Vector([min((v[i] for v in pts)) for i in range(3)])
            hi = Vector([max((v[i] for v in pts)) for i in range(3)])
            center = (lo + hi) / 2
            size = max(hi - lo)
            cam = bpy.data.objects.new("EvidenceCamera", bpy.data.cameras.new("EvidenceCamera"))
            s.collection.objects.link(cam)
            s.camera = cam
            cam.data.type = "ORTHO"
            cam.data.ortho_scale = size * 1.8
            cam.location = center + Vector((1.5, -2.5, 1.5)).normalized() * size * 3
            cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
            for i, d in enumerate([(-2, -3, 4), (3, 1, 2)]):
                link = bpy.data.objects.new(
                    "EvidenceLight" + str(i), bpy.data.lights.new("EvidenceLight" + str(i), "AREA")
                )
                s.collection.objects.link(link)
                link.location = center + Vector(d) * size
                link.data.energy = 180 * size * size
                link.data.size = size * 2
                link.rotation_euler = (center - link.location).to_track_quat("-Z", "Y").to_euler()
        s.render.engine = "CYCLES"
        s.cycles.device = "CPU"
        s.cycles.samples = 8
        s.cycles.seed = 123
        s.cycles.use_animated_seed = False
        s.cycles.use_denoising = False
        s.render.resolution_x = s.render.resolution_y = 128
        s.render.resolution_percentage = 100
        s.render.threads_mode = "FIXED"
        s.render.threads = 2
        s.render.image_settings.file_format = "PNG"
        s.render.filepath = str(self.root / "effect.png")
        try:
            (self.root / "effect.png").unlink(missing_ok=True)
            outcome = bpy.ops.render.render(write_still=True)
            if outcome != {"FINISHED"}:
                raise ExecutionInfrastructureError(
                    "Diagnostic render did not finish: " + str(outcome)
                )
            im = bpy.data.images.load(str(self.root / "effect.png"), check_existing=False)
            try:
                values = list(im.pixels[:])
            finally:
                bpy.data.images.remove(im)
            if not values or not all(math.isfinite(value) for value in values):
                raise ExecutionInfrastructureError(
                    "Diagnostic render produced empty or invalid pixels"
                )
        except ExecutionInfrastructureError:
            raise
        except Exception as exc:
            # A failed diagnostic render cannot distinguish an invalid generated
            # scene from a broken renderer. Keep the candidate pending rather
            # than treating unavailable measurements as negative tool evidence.
            raise ExecutionInfrastructureError(
                "Diagnostic render/output failed: " + str(exc)
            ) from exc
        return values

    def source_facts(self):
        tree = ast.parse((self.root / "source.py").read_text())
        calls = []
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and (n.func.attr == "modifier_apply")
            ):
                calls.append(
                    {
                        "line": n.lineno,
                        "modifier": next(
                            (
                                k.value.value
                                for k in n.keywords
                                if k.arg == "modifier" and isinstance(k.value, ast.Constant)
                            ),
                            None,
                        ),
                        "scope": "source call, execution trace required to confirm",
                    }
                )
        return {
            "modifier_apply_source_calls": calls,
            "successful_target_calls": [
                {"api": r["api"], "kwargs": r.get("kwargs", {})}
                for r in self.report["trace"]
                if r.get("ok")
                and (
                    r["api"] in self.request.get("task", {}).get("targets", [])
                    or r["api"].endswith("modifier_apply")
                )
            ][:100],
        }

    def tool_probe(self, task):
        results = []
        for target in task["targets"]:
            typ = target_type(target)
            proof = []
            errors = []
            if target.startswith(("bpy.ops.", "bmesh.ops.")):
                calls = [x for x in self.report["trace"] if x.get("api") == target and x.get("ok")]
                if target.startswith("bmesh."):
                    calls = [
                        x
                        for x in calls
                        if x.get("before") != x.get("after")
                        or x.get("before_geometry") != x.get("after_geometry")
                    ]
                changed = (
                    [
                        x
                        for x in calls
                        if x.get("operation_before")
                        and x.get("operation_after")
                        and not self.operation_matches(x["operation_before"], x["operation_after"])
                    ]
                    if target.startswith("bpy.ops.")
                    else calls
                )
                proof = (
                    [
                        {
                            "kind": "operation_before_after_change",
                            "count": len(changed),
                            "level": "effect",
                        }
                    ]
                    if changed
                    else []
                )
            else:
                for o in list(bpy.context.scene.objects):
                    for m in list(o.modifiers):
                        if m.bl_rna.identifier != typ or not m.show_viewport:
                            continue
                        try:
                            before = self.observable()
                            old = m.show_viewport
                            try:
                                m.show_viewport = False
                                after = self.observable()
                            finally:
                                m.show_viewport = old
                                restored = self.observable()
                            if not self.operation_matches(before, after) and self.operation_matches(
                                before, restored
                            ):
                                proof.append(
                                    {
                                        "kind": "modifier_ablation",
                                        "object": o.name,
                                        "modifier": m.name,
                                        "before": before,
                                        "disabled": after,
                                        "restored": restored,
                                    }
                                )
                        except Exception as e:
                            record_evidence_error(errors, e)
                    constraints = list(o.constraints)
                    if o.type == "ARMATURE":
                        constraints += [c for b in o.pose.bones for c in b.constraints]
                    for c in constraints:
                        if c.bl_rna.identifier != typ or c.influence == 0:
                            continue
                        try:
                            before = self.observable()
                            old = c.influence
                            try:
                                c.influence = 0
                                after = self.observable()
                            finally:
                                c.influence = old
                                restored = self.observable()
                            if not self.operation_matches(before, after) and self.operation_matches(
                                before, restored
                            ):
                                proof.append(
                                    {
                                        "kind": "constraint_ablation",
                                        "object": o.name,
                                        "constraint": c.name,
                                        "before": before,
                                        "disabled": after,
                                        "restored": restored,
                                    }
                                )
                        except Exception as e:
                            record_evidence_error(errors, e)
                groups = list(bpy.data.node_groups)
                for group in groups:
                    if group.bl_idname != "GeometryNodeTree":
                        continue
                    for node in list(group.nodes):
                        if node.bl_idname != typ:
                            continue
                        links = [
                            (link.from_socket, link.to_socket)
                            for link in group.links
                            if link.from_node == node
                        ]
                        if not links:
                            continue
                        try:
                            before = self.observable()
                            try:
                                for link in list(group.links):
                                    if link.from_node == node:
                                        group.links.remove(link)
                                group.update_tag()
                                after = self.observable()
                            finally:
                                for a, b in links:
                                    group.links.new(a, b)
                                group.update_tag()
                                restored = self.observable()
                            if not self.operation_matches(before, after) and self.operation_matches(
                                before, restored
                            ):
                                proof.append(
                                    {
                                        "level": "participation",
                                        "kind": "node_output_disconnect_restore",
                                        "group": group.name,
                                        "node": node.name,
                                        "before": before,
                                        "disconnected": after,
                                        "restored": restored,
                                    }
                                )
                        except Exception as e:
                            record_evidence_error(errors, e)
            results.append(
                {
                    "target": target,
                    "passed": True if proof else None,
                    "evidence": proof,
                    "errors": errors,
                    "status": "effect_verified" if proof else "needs_specific_effect_probe",
                }
            )
        return results

    def validate(self, task):
        proofs = []
        for target in task["targets"]:
            evidence = []
            if target.startswith("bmesh.ops.") or target.startswith("bpy.ops."):
                calls = [r for r in self.report["trace"] if r["api"] == target and r.get("ok")]
                if target.startswith("bmesh"):
                    calls = [
                        r
                        for r in calls
                        if r.get("before") != r.get("after")
                        or (
                            r.get("before_geometry") is not None
                            and r.get("before_geometry") != r.get("after_geometry")
                        )
                    ]
                evidence = calls
                if target == "bpy.ops.uv.unwrap":
                    uv = [
                        {
                            "object": o.name,
                            "uv_layers": len(o.data.uv_layers),
                            "uv_loops": len(o.data.uv_layers.active.data),
                        }
                        for o in bpy.data.objects
                        if o.type == "MESH"
                        and o.data.uv_layers.active
                        and (
                            len(
                                {
                                    (round(x.uv.x, 5), round(x.uv.y, 5))
                                    for x in o.data.uv_layers.active.data
                                }
                            )
                            > 3
                        )
                    ]
                    if not uv:
                        evidence = []
                    else:
                        evidence = [{"calls": calls, "uv_objects": uv}] if calls else []
            elif target in {"SKIN", "LATTICE", "CURVE", "ARMATURE"}:
                for o in list(bpy.context.scene.objects):
                    if o.type != "MESH" or o.hide_render:
                        continue
                    for m in o.modifiers:
                        if m.type != target or not m.show_viewport:
                            continue
                        before = self.mesh_state(o)
                        m.show_viewport = False
                        after = self.mesh_state(o)
                        m.show_viewport = True
                        if not geometry_matches({o.name: before}, {o.name: after}):
                            evidence.append(
                                {
                                    "object": o.name,
                                    "modifier": m.name,
                                    "active": before,
                                    "disabled": after,
                                }
                            )
            elif target == "IK":
                for arm in bpy.data.objects:
                    if arm.type != "ARMATURE":
                        continue
                    for bone in arm.pose.bones:
                        for c in bone.constraints:
                            if c.type == "IK" and c.target:
                                before = self.audit()
                                old = c.influence
                                c.influence = 0
                                after = self.audit()
                                c.influence = old
                                if not geometry_matches(before, after):
                                    evidence.append(
                                        {
                                            "armature": arm.name,
                                            "bone": bone.name,
                                            "constraint": c.name,
                                            "target": c.target.name,
                                            "chain_count": c.chain_count,
                                            "geometry_changed_when_disabled": True,
                                        }
                                    )
            elif target == "shape_key_add":
                for o in bpy.data.objects:
                    if o.type != "MESH" or o.hide_render or (not o.data.shape_keys):
                        continue
                    for k in o.data.shape_keys.key_blocks[1:]:
                        before = self.mesh_state(o)
                        old = k.value
                        k.value = 0
                        after = self.mesh_state(o)
                        k.value = old
                        if not geometry_matches({o.name: before}, {o.name: after}):
                            evidence.append(
                                {
                                    "object": o.name,
                                    "key": k.name,
                                    "value": old,
                                    "active": before,
                                    "zero": after,
                                }
                            )
            elif target == "GeometryNodeRaycast":
                for o in bpy.data.objects:
                    if o.hide_render:
                        continue
                    for m in o.modifiers:
                        if m.type != "NODES" or not m.node_group:
                            continue
                        for node in m.node_group.nodes:
                            if node.bl_idname == target:
                                before = self.mesh_state(o)
                                sock = node.inputs.get("Ray Length")
                                old = sock.default_value
                                sock.default_value = 0
                                after = self.mesh_state(o)
                                sock.default_value = old
                                if not geometry_matches({o.name: before}, {o.name: after}):
                                    evidence.append(
                                        {
                                            "object": o.name,
                                            "node": node.name,
                                            "connected_outputs": sum(
                                                (x.is_linked for x in node.outputs)
                                            ),
                                            "normal": before,
                                            "ray_length_zero": after,
                                        }
                                    )
            supported = target.startswith(("bmesh.ops.", "bpy.ops.")) or target in {
                "SKIN",
                "LATTICE",
                "CURVE",
                "ARMATURE",
                "IK",
                "shape_key_add",
                "GeometryNodeRaycast",
            }
            proofs.append(
                {
                    "target": target,
                    "passed": bool(evidence) if supported else None,
                    "evidence": evidence,
                    "status": "validated"
                    if evidence
                    else "failed"
                    if supported
                    else "effect_validator_pending",
                }
            )
        self.report["tool_validation"] = proofs
        if any((p["passed"] is False for p in proofs)):
            raise ValueError(
                "Target tool did not produce verifiable geometry changes: "
                + str([p["target"] for p in proofs if not p["passed"]])
            )

    def collect_evidence(self):
        self.report["independent_tool_validation"] = self.tool_probe(self.request["task"])
        self.shader_checks()
        for p in self.report["independent_tool_validation"]:
            typ = target_type(p["target"])
            if typ in {"Spline", "Curve"}:
                for o in bpy.context.scene.objects:
                    if o.type != "CURVE" or o.hide_render:
                        continue
                    for sp in o.data.splines:
                        before = self.observable()
                        old = sp.use_cyclic_u
                        try:
                            sp.use_cyclic_u = not old
                            after = self.observable()
                        finally:
                            sp.use_cyclic_u = old
                            restored = self.observable()
                        if not self.operation_matches(before, after) and self.operation_matches(
                            before, restored
                        ):
                            p.update(passed=True, status="effect_verified")
                            p["evidence"].append(
                                {
                                    "kind": "spline_cyclic_toggle_restore",
                                    "object": o.name,
                                    "spline_type": sp.type,
                                    "before": before,
                                    "toggled": after,
                                    "restored": restored,
                                }
                            )
            if typ in {"VertexGroups.new", "VertexGroup.add"}:
                for o in bpy.context.scene.objects:
                    if o.type != "MESH":
                        continue
                    for g in o.vertex_groups:
                        weights = [
                            (v.index, m.weight)
                            for v in o.data.vertices
                            for m in v.groups
                            if m.group == g.index and m.weight > 0
                        ]
                        if weights:
                            p.update(passed=True, status="data_effect_verified")
                            p["evidence"].append(
                                {
                                    "kind": "fresh_source_execution_vertex_weight_datablock",
                                    "object": o.name,
                                    "group": g.name,
                                    "assigned_vertex_count": len(weights),
                                    "minimum_weight": min((w for (i, w) in weights)),
                                    "maximum_weight": max((w for (i, w) in weights)),
                                    "weight_sha256": hashlib.sha256(
                                        repr(weights).encode()
                                    ).hexdigest(),
                                    "scope": "Confirms created groups and stored positive weights; does not claim visible deformation.",
                                }
                            )
        for item in self.report["independent_tool_validation"]:
            if item["passed"] is True:
                continue
            typ = target_type(item["target"])
            proof = []

            def trial(setter, restore, label):
                before = self.observable()
                try:
                    setter()
                    changed = self.observable()
                finally:
                    restore()
                    restored = self.observable()
                if not self.operation_matches(before, changed) and self.operation_matches(
                    before, restored
                ):
                    proof.append(
                        dict(
                            kind=label,
                            before=before,
                            perturbed=changed,
                            restored=restored,
                            scope="Reversible parameter capability in original scene; not a claim of visible effect at original value",
                        )
                    )

            try:
                if typ == "Object.shape_key_add":
                    for o in bpy.context.scene.objects:
                        if o.type != "MESH" or not o.data.shape_keys:
                            continue
                        for key in o.data.shape_keys.key_blocks[1:]:
                            old = key.value
                            test = 0.0 if abs(old) > 0.01 else 1.0
                            trial(
                                lambda: setattr(key, "value", test),
                                lambda: setattr(key, "value", old),
                                "shape_key_value_restore",
                            )
                elif typ == "ArmatureModifier":
                    for o in bpy.context.scene.objects:
                        for mod in o.modifiers:
                            if mod.type != "ARMATURE" or not mod.object:
                                continue
                            for bone in mod.object.pose.bones:
                                old = bone.matrix_basis.copy()
                                base = self.observable()
                                try:
                                    from mathutils import Matrix

                                    bone.matrix_basis = old @ Matrix.Rotation(0.25, 4, "X")
                                    active = self.observable()
                                    enabled = mod.show_viewport
                                    try:
                                        mod.show_viewport = False
                                        disabled = self.observable()
                                    finally:
                                        mod.show_viewport = enabled
                                finally:
                                    bone.matrix_basis = old
                                    restored = self.observable()
                                if (
                                    self.operation_matches(base, restored)
                                    and not self.operation_matches(active, base)
                                    and not self.operation_matches(active, disabled)
                                ):
                                    proof.append(
                                        {
                                            "kind": "pose_and_armature_ablation_restore",
                                            "object": o.name,
                                            "bone": bone.name,
                                            "base": base,
                                            "posed": active,
                                            "disabled": disabled,
                                            "restored": restored,
                                            "scope": "Pose edit capability; baseline pose may be neutral",
                                        }
                                    )
                elif typ.startswith(("GeometryNode", "FunctionNode")):
                    for group in bpy.data.node_groups:
                        if group.bl_idname != "GeometryNodeTree":
                            continue
                        for node in group.nodes:
                            if node.bl_idname != typ or not any(
                                (x.is_linked for x in node.outputs)
                            ):
                                continue
                            for sock in node.inputs:
                                if sock.is_linked or not hasattr(sock, "default_value"):
                                    continue
                                old = sock.default_value
                                if isinstance(old, bool):
                                    test = not old
                                elif isinstance(old, int):
                                    test = old + 1
                                elif isinstance(old, float):
                                    test = old + 0.37
                                elif getattr(sock, "type", "") in ("VECTOR", "RGBA"):
                                    old = tuple(old)
                                    test = tuple((v + 0.17 for v in old))
                                else:
                                    continue
                                try:

                                    def assign(value):
                                        sock.default_value = value
                                        group.update_tag()

                                    trial(
                                        lambda: assign(test),
                                        lambda: assign(old),
                                        "node_input_parameter_restore:"
                                        + node.name
                                        + ":"
                                        + sock.name,
                                    )
                                except Exception as e:
                                    record_evidence_error(item["errors"], e)
                                if proof:
                                    break
                if proof:
                    item.update(passed=True, status="effect_verified")
                    item["evidence"].extend(proof)
            except Exception as e:
                record_evidence_error(item["errors"], e)
