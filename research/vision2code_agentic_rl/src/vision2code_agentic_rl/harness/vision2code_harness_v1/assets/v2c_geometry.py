# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Generic native Blender geometry; no reference images, object templates or scores.

All functions return Blender datablocks/objects. Coordinates are world coordinates
until the caller transforms the returned object. No function uses active selection.
"""
import math
import operator
import bpy
from mathutils import Vector


def material(name, color, roughness=0.5, metallic=0.0):
    """Set both viewport RGBA and Principled BSDF colors."""
    rgba = tuple(color) if len(color) == 4 else (*color, 1.0)
    if len(rgba) != 4 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in rgba):
        raise ValueError('Color must contain 3 or 4 finite components in [0,1]')
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = rgba
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = rgba
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Metallic'].default_value = metallic
    return mat


def noise_material(name, color_a, color_b, scale=8.0, roughness=0.7, bump=0.08):
    """Two-color procedural 3D surface texture; no image textures or reference data."""
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(bump) or bump < 0:
        raise ValueError('Texture scale must be positive and bump nonnegative')
    mat = material(name, color_a, roughness=roughness)
    rgba_b = tuple(color_b) if len(color_b)==4 else (*color_b,1.0)
    if len(rgba_b)!=4 or any(not math.isfinite(v) or not 0<=v<=1 for v in rgba_b):
        raise ValueError('Texture colors must have 3 or 4 components in [0,1]')
    tree = mat.node_tree
    noise = tree.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = scale
    noise.inputs['Detail'].default_value = 3
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color = mat.diffuse_color
    ramp.color_ramp.elements[1].color = rgba_b
    tree.links.new(noise.outputs['Fac'],ramp.inputs['Fac'])
    bsdf = tree.nodes.get('Principled BSDF')
    tree.links.new(ramp.outputs['Color'],bsdf.inputs['Base Color'])
    if bump:
        node = tree.nodes.new('ShaderNodeBump')
        node.inputs['Strength'].default_value = bump
        node.inputs['Distance'].default_value = 0.05
        tree.links.new(noise.outputs['Fac'],node.inputs['Height'])
        tree.links.new(node.outputs['Normal'],bsdf.inputs['Normal'])
    return mat


def mesh(name, vertices, faces, mat=None, smooth=True):
    """Create one linked mesh without changing another object's selection/transform."""
    vertices = list(vertices)
    faces = [list(face) for face in faces]
    for face_number, face in enumerate(faces):
        if len(face) < 3:
            raise ValueError(f"Mesh {name!r} face {face_number} needs at least 3 vertex indices")
        for corner, value in enumerate(face):
            try:
                index = operator.index(value)
            except TypeError as exc:
                raise ValueError(f"Mesh {name!r} face {face_number} has noninteger vertex index {value!r}") from exc
            if not 0 <= index < len(vertices):
                raise ValueError(
                    f"Mesh {name!r} face {face_number} references vertex {index}, "
                    f"but only {len(vertices)} vertices exist (valid indices 0..{len(vertices)-1}). "
                    "Correct the face indices or supply the missing vertices."
                )
            face[corner] = index
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    if mat is not None:
        data.materials.append(mat)
    for polygon in data.polygons:
        polygon.use_smooth = smooth
    return obj


def _points_values(points, values):
    points = [Vector(p) for p in points]
    if len(points) < 2 or any(len(p) != 3 or not all(math.isfinite(v) for v in p) for p in points):
        raise ValueError('Provide at least two finite 3D points')
    if any((b-a).length < 1e-8 for a,b in zip(points, points[1:])):
        raise ValueError('Consecutive centerline points must differ')
    values = [float(values)] * len(points) if isinstance(values, (int, float)) else list(values)
    if len(values) != len(points) or any(not math.isfinite(v) or v < 0 for v in values) or max(values) <= 0:
        raise ValueError('Provide a nonnegative scalar or one width/radius per point, with positive maximum')
    return points, values


def tube(name, points, radii, mat=None, smooth=True):
    """Connected tapered tube. radii are absolute; smooth=True uses Bezier AUTO handles."""
    points, radii = _points_values(points, radii)
    data = bpy.data.curves.new(name, 'CURVE')
    data.dimensions = '3D'
    data.resolution_u = 8
    data.bevel_depth = 1.0
    data.bevel_resolution = 3
    data.use_fill_caps = True
    spline = data.splines.new('BEZIER' if smooth else 'POLY')
    if smooth:
        spline.bezier_points.add(len(points)-1)
        for p,co,r in zip(spline.bezier_points, points, radii):
            p.co = co
            p.radius = r
            p.handle_left_type = p.handle_right_type = 'AUTO'
    else:
        spline.points.add(len(points)-1)
        for p,co,r in zip(spline.points, points, radii):
            p.co = (*co, 1.0)
            p.radius = r
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    if mat is not None:
        data.materials.append(mat)
    return obj


def ribbon(name, points, widths, mat=None, normal=(0,0,1), thickness=0.0):
    """Tapered strip along a 3D centerline; widths are full widths, normal sets its plane."""
    points, widths = _points_values(points, widths)
    normal = Vector(normal)
    if normal.length < 1e-8 or not all(math.isfinite(v) for v in normal) or thickness < 0:
        raise ValueError('Invalid ribbon normal or thickness')
    normal.normalize()
    vertices = []
    for i,p in enumerate(points):
        tangent = points[min(i+1,len(points)-1)]-points[max(0,i-1)]
        if tangent.length < 1e-8:
            raise ValueError('Centerline doubles back at a point')
        side = tangent.cross(normal)
        if side.length < 1e-8:
            raise ValueError('Ribbon normal is parallel to its centerline; choose another normal')
        side.normalize()
        vertices.extend([tuple(p-side*widths[i]/2), tuple(p+side*widths[i]/2)])
    faces = [(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(points)-1)]
    obj = mesh(name, vertices, faces, mat)
    if thickness:
        modifier = obj.modifiers.new('Thickness','SOLIDIFY')
        modifier.thickness = thickness
    return obj


def lathe(name, profile, mat=None, segments=48, caps=True):
    """Revolve ordered (radius,z) profile around Z. profile can define hollow cross-sections."""
    if len(profile) < 2 or type(segments) is not int or segments < 3:
        raise ValueError('Lathe requires >=2 profile points and >=3 segments')
    if any(len(p)!=2 or p[0]<0 or not all(math.isfinite(v) for v in p) for p in profile):
        raise ValueError('Profile points must be finite (nonnegative radius,z)')
    vertices, rings, faces = [], [], []
    for radius,z in profile:
        ring = []
        for j in range(1 if radius==0 else segments):
            a = j*2*math.pi/segments
            ring.append(len(vertices));vertices.append((radius*math.cos(a),radius*math.sin(a),z))
        rings.append(ring)
    for a,b in zip(rings,rings[1:]):
        if len(a)==len(b)==1:
            continue
        for j in range(segments):
            k = (j+1)%segments
            if len(a)==1:faces.append((a[0],b[k],b[j]))
            elif len(b)==1:faces.append((a[j],a[k],b[0]))
            else:faces.append((a[j],a[k],b[k],b[j]))
    if caps:
        if len(rings[0])>1:faces.append(tuple(reversed(rings[0])))
        if len(rings[-1])>1:faces.append(tuple(rings[-1]))
    if not faces:
        raise ValueError('Lathe profile has no positive radius')
    return mesh(name,vertices,faces,mat)
