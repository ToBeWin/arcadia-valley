"""
Arcadia Valley — Castle & Landmarks Architecture Foundry
Builds 8 museum-grade, oil-painting realistic architectural GLB assets plus
4-view golden-hour Cycles preview contact sheets:

  1. castle.glb     (preview: castle.png)
  2. abbey.glb      (preview: abbey.png)      [separate pivot: PIVOT_AbbeyBell]
  3. aqueduct.glb   (preview: aqueduct.png)
  4. bridge.glb     (preview: bridge.png)
  5. windmill.glb   (preview: windmill.png)   [separate pivot: PIVOT_WindmillBlades]
  6. villa.glb      (preview: villa.png)
  7. belvedere.glb  (preview: belvedere.png)
  8. fountain.glb   (preview: fountain.png)

Coordinate contract:
  Blender Z-Up (+Z up, front faces -Y, ground level z = 0.0).
  On glTF export_yup=True: Blender (X, Y, Z) -> Three.js (X, Z, -Y).

Run all 8:
  /Applications/Blender.app/Contents/MacOS/Blender -b -P scripts/blender/build_architecture.py
Run subset:
  /Applications/Blender.app/Contents/MacOS/Blender -b -P scripts/blender/build_architecture.py -- castle abbey
"""

import math
import os
import random
import sys
import json
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common import (
    MODELS_DIR,
    PREVIEW_DIR,
    reset_scene,
    get_material,
    link_obj,
    make_mesh_obj as _make_mesh_obj,
    apply_smooth_by_angle,
    box_uv_project,
    add_box as _add_box,
    add_cylinder as _add_cylinder,
    add_lathe as _add_lathe,
    add_arch_block as _add_arch_block,
    add_tube as _add_tube,
    join_objects,
    transfer_canopy_normals,
    finalize_and_export,
)


def _safe_id(name):
    """Avoid '.' + >9 digits in Blender 5.2 ID names (which overflows std::stoi)."""
    return str(name).replace(".", "p")


def make_mesh_obj(name, *args, **kwargs):
    return _make_mesh_obj(_safe_id(name), *args, **kwargs)


def add_box(name, size, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, bevel=0.0, subdiv=0):
    """Polycount-clean box helper: crisp 1-segment chamfer on major blocks, 12-tri box on fine trims."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts[:])
    if subdiv > 0:
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=subdiv, use_grid_fill=True)
    if bevel >= 0.038:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=1, affect="EDGES", clamp_overlap=True)
        smooth_deg = 25.0
    else:
        smooth_deg = 0.0
    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=smooth_deg)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def add_cylinder(name, r_bot, r_top, height, segs=24, loc=(0, 0, 0), rot=(0, 0, 0),
                 mat=None, bevel=0.0, cap=True, smooth_deg=42.0):
    return _add_cylinder(_safe_id(name), r_bot, r_top, height, segs=segs, loc=loc, rot=rot,
                         mat=mat, bevel=0.0, cap=cap, smooth_deg=smooth_deg)


def add_lathe(name, *args, **kwargs):
    return _add_lathe(_safe_id(name), *args, **kwargs)


def add_arch_block(name, width, depth, height, arch_w, arch_h, segs=12,
                   pointed=False, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, bevel=0.0):
    """Clean low-poly genuine open arch block (no expensive 2-segment edge bevel bloat)."""
    return _add_arch_block(
        _safe_id(name), width, depth, height, arch_w, arch_h,
        segs=min(segs, 12), pointed=pointed, loc=loc, rot=rot, mat=mat, bevel=0.0,
    )


def add_tube(name, *args, **kwargs):
    return _add_tube(_safe_id(name), *args, **kwargs)


# ---------------------------------------------------------------------------
# UV & Transform Utilities
# ---------------------------------------------------------------------------

def uv_planar_both_axes(obj):
    """Map every face of a 3D glass prism/lantern core cleanly onto [0, 1] x [0, 1] UVs
    using its dominant horizontal face axis (XZ or YZ)."""
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.polygons) == 0:
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    x0, dx = min(xs), max(max(xs) - min(xs), 1e-5)
    y0, dy = min(ys), max(max(ys) - min(ys), 1e-5)
    z0, dz = min(zs), max(max(zs) - min(zs), 1e-5)
    for f in bm.faces:
        n = f.normal
        use_yz = abs(n.x) > abs(n.y)
        for loop in f.loops:
            c = loop.vert.co
            u = (c.y - y0) / dy if use_yz else (c.x - x0) / dx
            v = (c.z - z0) / dz
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()


def uv_planar_01(obj, plane="XZ"):
    """Map an object's local bounding box cleanly onto [0, 1] x [0, 1] UV space.
    Used for stained glass rose windows & lancet panels so radial tracery centers cleanly."""
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.polygons) == 0:
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    coords = [v.co for v in bm.verts]
    if plane == "XZ":
        us = [c.x for c in coords]
        vs = [c.z for c in coords]
    elif plane == "YZ":
        us = [c.y for c in coords]
        vs = [c.z for c in coords]
    else:
        us = [c.x for c in coords]
        vs = [c.y for c in coords]
    u0, u1 = min(us), max(us)
    v0, v1 = min(vs), max(vs)
    du = max(u1 - u0, 1e-5)
    dv = max(v1 - v0, 1e-5)
    for f in bm.faces:
        for loop in f.loops:
            c = loop.vert.co
            if plane == "XZ":
                u, v = (c.x - u0) / du, (c.z - v0) / dv
            elif plane == "YZ":
                u, v = (c.y - u0) / du, (c.z - v0) / dv
            else:
                u, v = (c.x - u0) / du, (c.y - v0) / dv
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()


def uv_cylindrical(obj, scale_u=1.0, scale_v=1.0, radial_r=None):
    """Seamless cylindrical/conical UV projection around local Z axis so roof tiles
    and masonry courses wrap concentrically without diagonal box-projection seams."""
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.polygons) == 0:
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    if radial_r is None:
        rs = [math.hypot(v.co.x, v.co.y) for v in bm.verts]
        radial_r = max(0.25, max(rs) if rs else 1.0)
    circ = 2.0 * math.pi * radial_r
    for f in bm.faces:
        angs = [math.atan2(loop.vert.co.y, loop.vert.co.x) for loop in f.loops]
        # Avoid seam wrap jump across +/-pi
        wrap_fix = (max(angs) - min(angs)) > math.pi
        for loop, a in zip(f.loops, angs):
            if wrap_fix and a < 0:
                a += 2.0 * math.pi
            u = (a / (2.0 * math.pi)) * circ * scale_u
            v = loop.vert.co.z * scale_v
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()


def uv_slope_roof(obj, scale=0.65):
    """Project UVs aligned to each face's local slope so roof tiles run straight down eaves."""
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.polygons) == 0:
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    mat_w = obj.matrix_world
    up = Vector((0, 0, 1))
    for f in bm.faces:
        n = (mat_w.to_3x3() @ f.normal).normalized()
        horiz = Vector((n.x, n.y, 0.0))
        if horiz.length < 0.05:
            t_u = Vector((1, 0, 0))
            t_v = Vector((0, 1, 0))
        else:
            # u runs along eave (horizontal perpendicular to slope normal)
            t_u = up.cross(n).normalized()
            # v runs up the slope
            t_v = n.cross(t_u).normalized()
        for loop in f.loops:
            p = mat_w @ loop.vert.co
            loop[uv_layer].uv = (p.dot(t_u) * scale, p.dot(t_v) * scale)
    bm.to_mesh(mesh)
    bm.free()


def prepare_and_join(objs, name, default_uv_scale=1.18):
    """Apply world-scale box UVs to any submesh lacking custom UVs, then join cleanly."""
    valid = [o for o in objs if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    if not valid:
        return None
    bpy.context.view_layer.update()
    no_uv = [o for o in valid if not o.data.uv_layers]
    if no_uv:
        bpy.ops.object.select_all(action="DESELECT")
        for o in no_uv:
            o.select_set(True)
        bpy.context.view_layer.objects.active = no_uv[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        for o in no_uv:
            box_uv_project(o, scale=default_uv_scale)
    return join_objects(valid, name)


def transform_pt_local(cx, cy, cz, lx, ly, lz, rot_z=0.0):
    c = math.cos(rot_z)
    s = math.sin(rot_z)
    return (cx + lx * c - ly * s, cy + lx * s + ly * c, cz + lz)


# ---------------------------------------------------------------------------
# Reusable Architectural Component Builders
# ---------------------------------------------------------------------------

def add_gable_roof(parts, name, span_x, length_y, ridge_h, overhang_x=0.45,
                   overhang_y=0.45, thickness=0.22, loc=(0, 0, 0), rot_z=0.0,
                   mat="slate_roof", ridge_mat=None, rafters_mat=None, rafter_count=0):
    """Build a thick, overhanging pitched gable roof whose ridge runs along local Y
    (sloping down to +/-X), optionally with ridge cap & exposed eave rafters."""
    hx = span_x * 0.5 + overhang_x
    hy = length_y * 0.5 + overhang_y
    slope_len = math.hypot(hx, ridge_h)
    slope_ang = math.atan2(ridge_h, hx)
    # Two crisp roof slabs meeting cleanly at ridge
    slab_w = slope_len + thickness * 0.35
    for side in (-1, 1):
        # Center of slope slab
        mid_x = side * (hx * 0.5)
        mid_z = ridge_h * 0.5 + thickness * 0.35
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(slab_w, hy * 2.0, thickness), verts=bm.verts[:])
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.025, segments=1, affect="EDGES", clamp_overlap=True)
        rot_m = Matrix.Rotation(side * slope_ang, 4, "Y")
        bmesh.ops.transform(bm, matrix=rot_m, verts=bm.verts[:])
        bmesh.ops.translate(bm, vec=(mid_x, 0.0, mid_z), verts=bm.verts[:])
        obj = make_mesh_obj(f"{name}_slab_{side}", bm, mat, smooth_angle_deg=25.0)
        obj.location = loc
        obj.rotation_euler = (0, 0, rot_z)
        bpy.context.view_layer.update()
        uv_slope_roof(obj, scale=0.65)
        parts.append(obj)

    # Ridge beam cap
    rc_mat = ridge_mat if ridge_mat else mat
    rc = add_box(
        f"{name}_ridge",
        (0.32, hy * 2.0 + 0.08, 0.26),
        loc=transform_pt_local(*loc, 0.0, 0.0, ridge_h + thickness * 0.55, rot_z),
        rot=(0, 0, rot_z),
        mat=rc_mat,
        bevel=0.04,
    )
    parts.append(rc)

    # Exposed timber eave rafters along both slopes
    if rafters_mat and rafter_count > 1:
        for i in range(rafter_count):
            t = -1.0 + 2.0 * i / (rafter_count - 1)
            ry = t * (hy - 0.18)
            for side in (-1, 1):
                rx = side * (span_x * 0.5 + overhang_x * 0.48)
                rz = ridge_h * (1.0 - (span_x * 0.5 + overhang_x * 0.48) / hx) - 0.04
                beam = add_box(
                    f"{name}_raf_{side}_{i}",
                    (overhang_x * 1.45, 0.12, 0.14),
                    loc=transform_pt_local(*loc, rx, ry, rz, rot_z),
                    rot=(0, side * slope_ang, rot_z),
                    mat=rafters_mat,
                    bevel=0.015,
                )
                parts.append(beam)


def add_gable_wall(parts, name, span_x, depth_y, ridge_h, loc=(0, 0, 0), rot_z=0.0,
                   mat="limestone_castle"):
    """Triangular masonry gable wall sitting at local z=0..ridge_h, spanning X, thick in Y."""
    bm = bmesh.new()
    hx = span_x * 0.5
    hy = depth_y * 0.5
    f0 = bm.verts.new((-hx, -hy, 0.0))
    f1 = bm.verts.new((hx, -hy, 0.0))
    f2 = bm.verts.new((0.0, -hy, ridge_h))
    b0 = bm.verts.new((-hx, hy, 0.0))
    b1 = bm.verts.new((hx, hy, 0.0))
    b2 = bm.verts.new((0.0, hy, ridge_h))
    bm.faces.new((f0, f1, f2))
    bm.faces.new((b1, b0, b2))
    bm.faces.new((f0, b0, b1, f1))
    bm.faces.new((f1, b1, b2, f2))
    bm.faces.new((f2, b2, b0, f0))
    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=20.0)
    obj.location = loc
    obj.rotation_euler = (0, 0, rot_z)
    parts.append(obj)
    return obj


def add_hipped_roof(parts, name, width_x, depth_y, height, overhang=0.55,
                    loc=(0, 0, 0), rot_z=0.0, mat="terracotta_roof",
                    ridge_mat=None, rafters_mat=None, rafter_spacing=0.85):
    """Build an authentic overhanging Italian hipped (or pyramid) roof with ridge/hip caps
    and optional exposed timber eave rafters on all 4 sides."""
    wx = width_x + 2.0 * overhang
    dy = depth_y + 2.0 * overhang
    hx, hy = wx * 0.5, dy * 0.5
    # Ridge runs along the longer axis
    if wx >= dy:
        rx = max(0.02, hx - hy * 0.85)
        ry = 0.0
    else:
        rx = 0.0
        ry = max(0.02, hy - hx * 0.85)

    bm = bmesh.new()
    eave_t = 0.18
    # Bottom eave perimeter and upper skirt perimeter
    b_pts = [(-hx, -hy, -eave_t), (hx, -hy, -eave_t), (hx, hy, -eave_t), (-hx, hy, -eave_t)]
    m_pts = [(-hx, -hy, 0.0), (hx, -hy, 0.0), (hx, hy, 0.0), (-hx, hy, 0.0)]
    vb = [bm.verts.new(p) for p in b_pts]
    vm = [bm.verts.new(p) for p in m_pts]

    # Fascia rim and soffit floor
    bm.faces.new((vb[3], vb[2], vb[1], vb[0]))
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((vb[i], vb[ni], vm[ni], vm[i]))

    if rx <= 0.03 and ry <= 0.03:
        # Pyramid hip roof
        vt = bm.verts.new((0.0, 0.0, height))
        for i in range(4):
            ni = (i + 1) % 4
            bm.faces.new((vm[i], vm[ni], vt))
        hip_pairs = [(m_pts[i], (0.0, 0.0, height)) for i in range(4)]
        ridge_seg = None
    elif rx > ry:
        vr0 = bm.verts.new((-rx, 0.0, height))
        vr1 = bm.verts.new((rx, 0.0, height))
        bm.faces.new((vm[0], vm[1], vr1, vr0))
        bm.faces.new((vm[2], vm[3], vr0, vr1))
        bm.faces.new((vm[1], vm[2], vr1))
        bm.faces.new((vm[3], vm[0], vr0))
        hip_pairs = [
            (m_pts[0], (-rx, 0.0, height)),
            (m_pts[1], (rx, 0.0, height)),
            (m_pts[2], (rx, 0.0, height)),
            (m_pts[3], (-rx, 0.0, height)),
        ]
        ridge_seg = ((-rx, 0.0, height), (rx, 0.0, height))
    else:
        vr0 = bm.verts.new((0.0, -ry, height))
        vr1 = bm.verts.new((0.0, ry, height))
        bm.faces.new((vm[1], vm[2], vr1, vr0))
        bm.faces.new((vm[3], vm[0], vr0, vr1))
        bm.faces.new((vm[0], vm[1], vr0))
        bm.faces.new((vm[2], vm[3], vr1))
        hip_pairs = [
            (m_pts[0], (0.0, -ry, height)),
            (m_pts[1], (0.0, -ry, height)),
            (m_pts[2], (0.0, ry, height)),
            (m_pts[3], (0.0, ry, height)),
        ]
        ridge_seg = ((0.0, -ry, height), (0.0, ry, height))

    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=22.0)
    obj.location = loc
    obj.rotation_euler = (0, 0, rot_z)
    bpy.context.view_layer.update()
    uv_slope_roof(obj, scale=0.62)
    parts.append(obj)

    # Terracotta hip & ridge roll tiles
    cap_mat = ridge_mat if ridge_mat else mat
    for idx, (p0, p1) in enumerate(hip_pairs):
        w0 = transform_pt_local(*loc, p0[0], p0[1], p0[2] + 0.05, rot_z)
        w1 = transform_pt_local(*loc, p1[0], p1[1], p1[2] + 0.06, rot_z)
        t = add_tube(f"{name}_hip_{idx}", [(*w0, 0.10), (*w1, 0.11)], segs=6, mat=cap_mat, smooth_deg=45.0)
        parts.append(t)
    if ridge_seg:
        w0 = transform_pt_local(*loc, ridge_seg[0][0], ridge_seg[0][1], ridge_seg[0][2] + 0.06, rot_z)
        w1 = transform_pt_local(*loc, ridge_seg[1][0], ridge_seg[1][1], ridge_seg[1][2] + 0.06, rot_z)
        t = add_tube(f"{name}_ridge", [(*w0, 0.13), (*w1, 0.13)], segs=6, mat=cap_mat, smooth_deg=45.0)
        parts.append(t)

    # Exposed timber eave rafters around all 4 eaves
    if rafters_mat:
        nx = max(3, int(wx / rafter_spacing))
        ny = max(3, int(dy / rafter_spacing))
        for i in range(nx):
            tx = -hx + 0.25 + (wx - 0.5) * i / max(1, nx - 1)
            for sy in (-1, 1):
                py = sy * (depth_y * 0.5 + overhang * 0.5)
                parts.append(add_box(
                    f"{name}_raf_x_{sy}_{i}",
                    (0.11, overhang * 1.25, 0.13),
                    loc=transform_pt_local(*loc, tx, py, -eave_t - 0.06, rot_z),
                    rot=(0, 0, rot_z),
                    mat=rafters_mat,
                ))
        for sx in (-1, 1):
            px = sx * (width_x * 0.5 + overhang * 0.5)
            for j in range(ny):
                ty = -hy + 0.25 + (dy - 0.5) * j / max(1, ny - 1)
                parts.append(add_box(
                    f"{name}_raf_y_{sx}_{j}",
                    (overhang * 1.25, 0.11, 0.13),
                    loc=transform_pt_local(*loc, px, ty, -eave_t - 0.06, rot_z),
                    rot=(0, 0, rot_z),
                    mat=rafters_mat,
                ))


def add_colmi_cap_run(parts, name, p0, p1, tile_len=0.40, r_back=0.125, r_front=0.152,
                      wall_t=0.026, arch_segs=6, mat="terracotta_roof"):
    """Build a continuous stepped run of individual overlapping half-round tapered cylindrical
    Tuscan terracotta ridge/hip cap tiles (`colmi`) from p0 to p1 (p0 = higher/crest end,
    p1 = lower/eave end so each upper tile's flared lip overlaps the tile below it)."""
    v0 = Vector(p0)
    v1 = Vector(p1)
    diff = v1 - v0
    total_len = diff.length
    if total_len < 0.12:
        return None
    fwd = diff / total_len
    up_world = Vector((0.0, 0.0, 1.0))
    side = fwd.cross(up_world)
    if side.length < 1e-4:
        side = Vector((1.0, 0.0, 0.0))
    else:
        side.normalize()
    crest_up = side.cross(fwd).normalized()
    if crest_up.z < 0.0:
        side = -side
        crest_up = -crest_up

    step = tile_len * 0.82
    n_tiles = max(2, int(math.ceil(total_len / step)))
    actual_step = total_len / n_tiles
    actual_len = actual_step * 1.22

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()

    for ti in range(n_tiles):
        s0 = ti * actual_step
        s1 = min(total_len + 0.04, s0 + actual_len)
        c0 = v0 + fwd * s0
        c1 = v0 + fwd * s1

        outer_back, outer_front = [], []
        inner_back, inner_front = [], []
        for ai in range(arch_segs + 1):
            u_a = ai / arch_segs
            ang = math.pi * u_a  # 0 (right skirt) -> pi/2 (crest) -> pi (left skirt)
            ca, sa = math.cos(ang), math.sin(ang)
            dir_r = side * ca + crest_up * (sa * 0.92)
            outer_back.append(bm.verts.new(c0 + dir_r * r_back))
            outer_front.append(bm.verts.new(c1 + dir_r * r_front))
            inner_back.append(bm.verts.new(c0 + dir_r * max(0.03, r_back - wall_t)))
            inner_front.append(bm.verts.new(c1 + dir_r * max(0.03, r_front - wall_t)))

        for ai in range(arch_segs):
            u0, u1 = ai / arch_segs, (ai + 1) / arch_segs
            # Outer barrel shell
            f_out = bm.faces.new((outer_back[ai], outer_front[ai], outer_front[ai + 1], outer_back[ai + 1]))
            f_out.loops[0][uv_layer].uv = (u0, 0.15)
            f_out.loops[1][uv_layer].uv = (u0, 0.85)
            f_out.loops[2][uv_layer].uv = (u1, 0.85)
            f_out.loops[3][uv_layer].uv = (u1, 0.15)
            # Inner underside shell
            f_in = bm.faces.new((inner_back[ai + 1], inner_front[ai + 1], inner_front[ai], inner_back[ai]))
            f_in.loops[0][uv_layer].uv = (u1, 0.15)
            f_in.loops[1][uv_layer].uv = (u1, 0.85)
            f_in.loops[2][uv_layer].uv = (u0, 0.85)
            f_in.loops[3][uv_layer].uv = (u0, 0.15)
            # Front overlapping bell-lip rim thickness (cast crisp shadow on tile below!)
            f_lip = bm.faces.new((outer_front[ai], inner_front[ai], inner_front[ai + 1], outer_front[ai + 1]))
            f_lip.loops[0][uv_layer].uv = (u0, 0.88)
            f_lip.loops[1][uv_layer].uv = (u0, 0.96)
            f_lip.loops[2][uv_layer].uv = (u1, 0.96)
            f_lip.loops[3][uv_layer].uv = (u1, 0.88)
            # Back cap rim
            bm.faces.new((outer_back[ai + 1], inner_back[ai + 1], inner_back[ai], outer_back[ai]))

        # Left & right lower tile edges
        for end_idx, flip in ((0, False), (arch_segs, True)):
            verts_e = (
                (outer_back[end_idx], inner_back[end_idx], inner_front[end_idx], outer_front[end_idx])
                if not flip else
                (outer_back[end_idx], outer_front[end_idx], inner_front[end_idx], inner_back[end_idx])
            )
            bm.faces.new(verts_e)

    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=38.0)
    parts.append(obj)
    return obj


def add_lead_ridge_roll(parts, name, p0, p1, radius=0.135, collar_spacing=1.15,
                        apron_w=0.34, slope_drop=0.15, mat="weathered_lead"):
    """Build a medieval oxidized lead/zinc (`weathered_lead`) ridge-roll batten flashing with
    sloped saddle apron wings and raised standing-seam strap collars along p0 -> p1."""
    v0 = Vector(p0)
    v1 = Vector(p1)
    diff = v1 - v0
    length = diff.length
    if length < 0.15:
        return
    fwd = diff / length
    up_w = Vector((0.0, 0.0, 1.0))
    side = fwd.cross(up_w)
    side = Vector((1.0, 0.0, 0.0)) if side.length < 1e-4 else side.normalized()
    crest_up = side.cross(fwd).normalized()
    if crest_up.z < 0.0:
        side = -side
        crest_up = -crest_up

    # Central cylindrical lead batten roll
    parts.append(add_tube(f"{name}_roll", [(*v0, radius), (*v1, radius)], segs=8, mat=mat, smooth_deg=48.0))

    # Sloped lead saddle apron flashing wings hugging both roof slopes + raised strap collars
    bm = bmesh.new()
    prof_pts = [
        (-apron_w, -slope_drop),
        (-radius * 0.72, 0.01),
        (0.0, radius * 0.45),
        (radius * 0.72, 0.01),
        (apron_w, -slope_drop),
        (apron_w, -slope_drop - 0.024),
        (0.0, radius * 0.45 - 0.028),
        (-apron_w, -slope_drop - 0.024),
    ]
    ring0 = [bm.verts.new(v0 + side * px + crest_up * pz) for px, pz in prof_pts]
    ring1 = [bm.verts.new(v1 + side * px + crest_up * pz) for px, pz in prof_pts]
    np_pts = len(prof_pts)
    for i in range(np_pts):
        ni = (i + 1) % np_pts
        bm.faces.new((ring0[i], ring1[i], ring1[ni], ring0[ni]))
    bm.faces.new(list(reversed(ring0)))
    bm.faces.new(ring1)
    parts.append(make_mesh_obj(f"{name}_apron", bm, mat, smooth_angle_deg=26.0))

    # Raised transverse lead seam collars clasping the ridge roll
    n_collars = max(2, int(round(length / collar_spacing)) + 1)
    for ci in range(n_collars):
        t = ci / max(1, n_collars - 1)
        cp = v0.lerp(v1, 0.03 + 0.94 * t)
        c0 = cp - fwd * 0.045
        c1 = cp + fwd * 0.045
        parts.append(add_tube(f"{name}_seam_{ci}", [(*c0, radius + 0.022), (*c1, radius + 0.022)], segs=8, mat=mat, smooth_deg=48.0))


def add_conical_spire(parts, name, r_eave, height, segs=24, loc=(0, 0, 0),
                      mat="slate_roof", bell_cast=0.14):
    """Build a romantic Loire/Neuschwanstein bell-cast (gracefully flared eaves)
    conical or octagonal slate spire with concentric cylindrical UVs."""
    profile = [(r_eave * 0.88, -0.18), (r_eave, 0.0)]
    steps = 10
    for i in range(1, steps):
        t = i / steps
        # Concave bell-cast curve near eaves tapering into needle cone
        r = r_eave * ((1.0 - t) ** (1.0 + bell_cast * 3.0))
        z = height * t
        profile.append((max(0.03, r), z))
    profile.append((0.0, height))
    obj = add_lathe(name, profile, segs=segs, loc=loc, mat=mat,
                    smooth_deg=36.0 if segs >= 14 else 18.0, cap_bottom=True, cap_top=False)
    uv_cylindrical(obj, scale_u=0.55, scale_v=0.65, radial_r=r_eave * 0.65)
    parts.append(obj)
    return obj


def add_spire_finial(parts, name, cx, cy, z_base, height=2.2, metal_mat="antique_bronze",
                     gold_mat="gold_trim", flag_mat=None, flag_dir_rad=0.35):
    """Sculpted metal finial orb + spire needle + optional waving heraldic pennant.
    Returns exact top coordinate (cx, cy, z_top)."""
    # Ornate lathed finial base + orb + collar + needle
    orb_z = height * 0.24
    r_base = max(0.11, height * 0.075)
    profile = [
        (r_base * 1.35, -0.12),
        (r_base * 1.1, 0.05),
        (r_base * 0.45, orb_z * 0.55),
        (r_base * 1.05, orb_z),
        (r_base * 0.40, orb_z * 1.45),
        (r_base * 0.72, orb_z * 1.65),
        (r_base * 0.24, orb_z * 1.90),
        (0.035, height * 0.94),
        (0.065, height * 0.96),
        (0.0, height),
    ]
    fin = add_lathe(f"{name}_finial", profile, segs=12, loc=(cx, cy, z_base),
                    mat=gold_mat if gold_mat else metal_mat, smooth_deg=48.0)
    parts.append(fin)

    # Optional waving swallowtail pennant flag near top of flagpole
    if flag_mat:
        bm = bmesh.new()
        f_len = min(2.4, height * 0.75)
        f_h = min(0.85, height * 0.28)
        z_top_flag = z_base + height * 0.92
        n_segs = 8
        top_row = []
        bot_row = []
        cd = math.cos(flag_dir_rad)
        sd = math.sin(flag_dir_rad)
        # Perpendicular wave normal
        px, py = -sd, cd
        for i in range(n_segs + 1):
            u = i / n_segs
            dist = 0.05 + u * f_len
            wave = math.sin(u * math.pi * 2.2) * (0.18 * u)
            droop = -0.18 * (u * u)
            taper = 1.0 - 0.58 * u
            wx = cx + cd * dist + px * wave
            wy = cy + sd * dist + py * wave
            top_row.append(bm.verts.new((wx, wy, z_top_flag + droop)))
            bot_row.append(bm.verts.new((wx, wy, z_top_flag - f_h * taper + droop)))
        for i in range(n_segs):
            bm.faces.new((top_row[i], top_row[i + 1], bot_row[i + 1], bot_row[i]))
        # Give flag a subtle thickness via solidify-like extrusion so both sides shade cleanly
        ret = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
        ext_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, vec=(px * 0.025, py * 0.025, 0.0), verts=ext_verts)
        flag_obj = make_mesh_obj(f"{name}_flag", bm, flag_mat, smooth_angle_deg=60.0)
        parts.append(flag_obj)

    return (cx, cy, z_base + height)


def add_crenellations(parts, name, p0, p1, z_top, merlon_w=0.85, gap_w=0.55,
                      merlon_h=0.95, thickness=0.55, mat="limestone_castle", coping=True):
    """Place toothed battlements with overhanging beveled coping caps along segment p0->p1."""
    v0 = Vector((p0[0], p0[1], 0.0))
    v1 = Vector((p1[0], p1[1], 0.0))
    diff = v1 - v0
    length = diff.length
    if length < 0.3:
        return
    ang = math.atan2(diff.y, diff.x)
    step = merlon_w + gap_w
    count = max(1, int((length + gap_w) / step))
    actual_step = length / count
    mw = min(merlon_w, actual_step * 0.62)

    for i in range(count):
        t = (i + 0.5) / count
        pos = v0.lerp(v1, t)
        parts.append(add_box(
            f"{name}_m_{i}",
            (mw, thickness, merlon_h),
            loc=(pos.x, pos.y, z_top + merlon_h * 0.5),
            rot=(0, 0, ang),
            mat=mat,
            bevel=0.03,
        ))
        if coping:
            parts.append(add_box(
                f"{name}_mc_{i}",
                (mw + 0.14, thickness + 0.14, 0.14),
                loc=(pos.x, pos.y, z_top + merlon_h + 0.07),
                rot=(0, 0, ang),
                mat=mat,
                bevel=0.025,
            ))


def add_machicolation_ring(parts, name, cx, cy, z_base, r_wall, r_gallery,
                           h_corbel=1.05, h_parapet=1.35, segs=16, num_corbels=16,
                           mat="limestone_castle", accent_mat="stone_dark", merlons=True):
    """Build a flared stone machicolation gallery with stepped radial corbel brackets
    and crenellated crown around a round or octagonal castle tower."""
    # Stepped flare collar profile
    prof = [
        (r_wall * 0.98, 0.0),
        (r_wall + (r_gallery - r_wall) * 0.38, h_corbel * 0.42),
        (r_gallery * 0.96, h_corbel * 0.88),
        (r_gallery + 0.08, h_corbel),
        (r_gallery + 0.08, h_corbel + 0.18),
        (r_gallery, h_corbel + 0.22),
        (r_gallery, h_corbel + h_parapet),
        (r_gallery - 0.38, h_corbel + h_parapet),
        (r_gallery - 0.38, h_corbel + 0.18),
    ]
    ring = add_lathe(f"{name}_gallery", prof, segs=segs, loc=(cx, cy, z_base),
                     mat=mat, smooth_deg=26.0 if segs >= 14 else 16.0, cap_bottom=True, cap_top=True)
    uv_cylindrical(ring, scale_u=0.45, scale_v=0.45, radial_r=r_gallery)
    parts.append(ring)

    # Radial stepped corbel brackets underneath overhang
    for i in range(num_corbels):
        a = 2.0 * math.pi * i / num_corbels
        r_mid = (r_wall + r_gallery) * 0.52
        bx = cx + math.cos(a) * r_mid
        by = cy + math.sin(a) * r_mid
        parts.append(add_box(
            f"{name}_corb_{i}",
            ((r_gallery - r_wall) * 1.15, 0.24, h_corbel * 0.88),
            loc=(bx, by, z_base + h_corbel * 0.48),
            rot=(0, -0.28, a),
            mat=accent_mat,
            bevel=0.02,
        ))
        # Optional crenellation merlons on top of gallery parapet
        if merlons and (i % 1 == 0):
            mx = cx + math.cos(a) * (r_gallery - 0.16)
            my = cy + math.sin(a) * (r_gallery - 0.16)
            chord = 2.0 * math.pi * r_gallery / num_corbels
            parts.append(add_box(
                f"{name}_merl_{i}",
                (0.36, chord * 0.56, 0.72),
                loc=(mx, my, z_base + h_corbel + h_parapet + 0.36),
                rot=(0, 0, a),
                mat=mat,
                bevel=0.025,
            ))


def add_gothic_window(parts, name, cx, cy, cz, w=1.15, h=2.7, depth=0.45,
                      rot_z=0.0, frame_mat="limestone_castle", glass_mat="stained_glass_glow",
                      pointed=True, mullion=True, sill_corbels=True):
    """Recessed Gothic or Romanesque arched window with projecting 3D carved reveal,
    projecting stone sill, physical 3D stone/wrought-iron mullions & transoms,
    and recessed [0,1]-UV leaded glass pane. Local front faces -Y (rot_z rotates around Z)."""
    recess = max(0.12, min(0.17, depth * 0.38))
    y_glass_c = -0.05
    glass_t = 0.04
    y_glass_front = y_glass_c - glass_t * 0.5  # -0.07 (cleanly proud of flat/curved wall y=0)
    y_front = y_glass_front - recess           # -0.19..-0.24 (0.12..0.17m deep stone reveal!)
    y_back = 0.18                              # embedded cleanly into flat or curved tower masonry
    arch_d = y_back - y_front
    arch_yc = 0.5 * (y_front + y_back)

    frame_w = w + 0.44
    frame_h = h + 0.42
    arch = add_arch_block(
        f"{name}_frame",
        width=frame_w, depth=arch_d, height=frame_h,
        arch_w=w, arch_h=h, segs=12, pointed=pointed,
        loc=transform_pt_local(cx, cy, cz, 0.0, arch_yc, 0.0, rot_z),
        rot=(0, 0, rot_z),
        mat=frame_mat, bevel=0.025,
    )
    parts.append(arch)

    # Projecting moulded stone sill & corbel brackets
    sill_front = y_front - 0.09
    sill_d = 0.14 - sill_front
    parts.append(add_box(
        f"{name}_sill",
        (frame_w + 0.24, sill_d, 0.17),
        loc=transform_pt_local(cx, cy, cz, 0.0, 0.5 * (sill_front + 0.14), -0.07, rot_z),
        rot=(0, 0, rot_z),
        mat=frame_mat, bevel=0.03,
    ))
    if sill_corbels or glass_mat == "window_warm_glow":
        for sx in (-1, 1):
            parts.append(add_box(
                f"{name}_sc_{sx}",
                (0.16, 0.22, 0.22),
                loc=transform_pt_local(cx, cy, cz, sx * (w * 0.44), y_front + 0.02, -0.23, rot_z),
                rot=(0, 0, rot_z),
                mat=frame_mat,
            ))

    # Recessed stained/leaded glass backing pane with clean [0, 1] x [0, 1] planar UVs
    glass = add_box(
        f"{name}_glass",
        (w + 0.06, glass_t, h + 0.04),
        loc=transform_pt_local(cx, cy, cz, 0.0, y_glass_c, h * 0.5, rot_z),
        rot=(0, 0, rot_z),
        mat=glass_mat,
    )
    uv_planar_01(glass, plane="XZ")
    parts.append(glass)

    # 3D physical mullions & transoms directly in front of the glass pane
    if mullion and w >= 0.85:
        parts.append(add_box(
            f"{name}_mul_v",
            (0.095, 0.14, h * 0.92),
            loc=transform_pt_local(cx, cy, cz, 0.0, y_glass_front - 0.06, h * 0.46, rot_z),
            rot=(0, 0, rot_z),
            mat=frame_mat,
        ))
        parts.append(add_box(
            f"{name}_mul_h",
            (w * 0.98, 0.14, 0.095),
            loc=transform_pt_local(cx, cy, cz, 0.0, y_glass_front - 0.06, h * 0.56, rot_z),
            rot=(0, 0, rot_z),
            mat=frame_mat,
        ))
        if glass_mat == "window_warm_glow":
            # Wrought-iron casement sub-mullions & saddle bars inside each stone light
            for sx in (-1, 1):
                parts.append(add_box(
                    f"{name}_ir_v_{sx}",
                    (0.032, 0.045, h * 0.78),
                    loc=transform_pt_local(cx, cy, cz, sx * (w * 0.25), y_glass_front - 0.024, h * 0.41, rot_z),
                    rot=(0, 0, rot_z),
                    mat="wrought_iron",
                ))
            for idx, zf in enumerate((0.25, 0.76)):
                parts.append(add_box(
                    f"{name}_ir_h_{idx}",
                    (w * 0.92, 0.045, 0.032),
                    loc=transform_pt_local(cx, cy, cz, 0.0, y_glass_front - 0.024, h * zf, rot_z),
                    rot=(0, 0, rot_z),
                    mat="wrought_iron",
                ))
    elif glass_mat == "window_warm_glow":
        # Dark-oak inner casement sill/jamb rebate + 3D wrought-iron casement mullions & transoms
        for sx in (-1, 1):
            parts.append(add_box(
                f"{name}_reb_{sx}",
                (0.052, 0.055, h * 0.74),
                loc=transform_pt_local(cx, cy, cz, sx * (w * 0.47), y_glass_front - 0.024, h * 0.37, rot_z),
                rot=(0, 0, rot_z),
                mat="oak_dark",
            ))
        parts.append(add_box(
            f"{name}_ir_vc",
            (0.044, 0.052, h * 0.93),
            loc=transform_pt_local(cx, cy, cz, 0.0, y_glass_front - 0.026, h * 0.465, rot_z),
            rot=(0, 0, rot_z),
            mat="wrought_iron",
        ))
        if w >= 0.64:
            for sx in (-1, 1):
                parts.append(add_box(
                    f"{name}_ir_vs_{sx}",
                    (0.026, 0.042, h * 0.74),
                    loc=transform_pt_local(cx, cy, cz, sx * (w * 0.25), y_glass_front - 0.020, h * 0.39, rot_z),
                    rot=(0, 0, rot_z),
                    mat="wrought_iron",
                ))
        z_bars = (0.28, 0.58) if h < 1.65 else (0.22, 0.47, 0.72)
        for idx, zf in enumerate(z_bars):
            bw = w * (0.94 if zf < 0.66 else 0.78)
            parts.append(add_box(
                f"{name}_ir_h_{idx}",
                (bw, 0.050, 0.036),
                loc=transform_pt_local(cx, cy, cz, 0.0, y_glass_front - 0.025, h * zf, rot_z),
                rot=(0, 0, rot_z),
                mat="wrought_iron",
            ))


def add_rose_window(parts, name, cx, cy, cz, radius=1.9, depth=0.46, rot_z=0.0,
                    frame_mat="limestone_castle", glass_mat="stained_glass_glow", spokes=12):
    """Sculpted circular Gothic Rose Window with deep moulded stone ring surround,
    radial stone tracery spokes, central oculus hub, and centered stained glass."""
    # Deep moulded circular surround (lathed in local Z then rotated so axis aligns with Y)
    r_in = radius * 0.82
    r_out = radius * 1.12
    hd = depth * 0.5
    prof = [
        (r_in, -hd),
        (r_out, -hd),
        (r_out + 0.08, -hd * 0.35),
        (r_out + 0.10, hd * 0.45),
        (r_out, hd),
        (r_in + 0.10, hd),
        (r_in, hd * 0.4),
    ]
    # Rotate +90 around X so lathe Z maps to -Y (normal facing -Y)
    ring = add_lathe(f"{name}_ring", prof, segs=22, loc=(cx, cy, cz),
                     rot=(math.pi * 0.5, 0.0, rot_z), mat=frame_mat,
                     smooth_deg=38.0, cap_bottom=False, cap_top=False)
    parts.append(ring)

    # Inner tracery ring (sits cleanly in front of the stained glass disc!)
    inner_r = radius * 0.34
    inner_prof = [
        (inner_r - 0.08, hd * 0.12),
        (inner_r + 0.08, hd * 0.12),
        (inner_r + 0.08, hd * 0.85),
        (inner_r - 0.08, hd * 0.85),
    ]
    iring = add_lathe(f"{name}_inner_ring", inner_prof, segs=16, loc=(cx, cy, cz),
                      rot=(math.pi * 0.5, 0.0, rot_z), mat=frame_mat,
                      smooth_deg=38.0, cap_bottom=False, cap_top=False)
    parts.append(iring)

    # Radial stone tracery spokes + Gothic trefoil cusp arches & spandrel oculus eyelets in front of recessed glass
    bay_half_ang = math.pi / spokes
    cusp_r = r_in - 0.14
    for i in range(spokes):
        a = 2.0 * math.pi * i / spokes
        sr = (inner_r + r_in) * 0.5
        slen = r_in - inner_r + 0.08
        lx = math.cos(a) * sr
        lz = math.sin(a) * sr
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(slen, depth * 0.32, 0.095), verts=bm.verts[:])
        bmesh.ops.rotate(bm, matrix=Matrix.Rotation(-a, 3, "Y"), verts=bm.verts[:])
        bmesh.ops.translate(bm, vec=(lx, -depth * 0.28, lz), verts=bm.verts[:])
        spoke = make_mesh_obj(f"{name}_sp_{i}", bm, frame_mat, smooth_angle_deg=25.0)
        spoke.location = (cx, cy, cz)
        spoke.rotation_euler = (0, 0, rot_z)
        parts.append(spoke)

        # Gothic trefoil foil arch & inward carved cusp nose bridging spoke i -> spoke i+1
        a_mid = a + bay_half_ang
        p_l = (math.cos(a + 0.06) * (r_in - 0.22), -depth * 0.28, math.sin(a + 0.06) * (r_in - 0.22), 0.046)
        p_cl = (math.cos(a + bay_half_ang * 0.52) * (cusp_r + 0.03), -depth * 0.30, math.sin(a + bay_half_ang * 0.52) * (cusp_r + 0.03), 0.044)
        p_ap = (math.cos(a_mid) * (r_in - 0.03), -depth * 0.31, math.sin(a_mid) * (r_in - 0.03), 0.048)
        p_cr = (math.cos(a + bay_half_ang * 1.48) * (cusp_r + 0.03), -depth * 0.30, math.sin(a + bay_half_ang * 1.48) * (cusp_r + 0.03), 0.044)
        p_r = (math.cos(a + 2.0 * bay_half_ang - 0.06) * (r_in - 0.22), -depth * 0.28, math.sin(a + 2.0 * bay_half_ang - 0.06) * (r_in - 0.22), 0.046)
        foil = add_tube(f"{name}_foil_{i}", [p_l, p_cl, p_ap, p_cr, p_r], segs=6, mat=frame_mat, smooth_deg=42.0)
        foil.location = (cx, cy, cz)
        foil.rotation_euler = (0, 0, rot_z)
        parts.append(foil)

        # Inward-pointing Gothic trefoil cusp barbs flanking each petal lobe
        for c_off in (0.45, 1.55):
            ca_c = a + bay_half_ang * c_off
            c0 = (math.cos(ca_c) * (r_in - 0.04), -depth * 0.29, math.sin(ca_c) * (r_in - 0.04), 0.045)
            c1 = (math.cos(ca_c) * (r_in - 0.25), -depth * 0.31, math.sin(ca_c) * (r_in - 0.25), 0.018)
            barb = add_tube(f"{name}_cusp_{i}_{c_off:.2f}", [c0, c1], segs=5, mat=frame_mat, smooth_deg=35.0)
            barb.location = (cx, cy, cz)
            barb.rotation_euler = (0, 0, rot_z)
            parts.append(barb)

    # Central carved stone quatrefoil boss inside the inner oculus ring
    boss = add_cylinder(f"{name}_hub_boss", inner_r * 0.42, inner_r * 0.34, depth * 0.34, segs=12,
                        loc=transform_pt_local(cx, cy, cz, 0.0, -depth * 0.29, 0.0, rot_z),
                        rot=(math.pi * 0.5, 0.0, rot_z), mat=frame_mat, bevel=0.02)
    parts.append(boss)

    # Recessed stained glass disc sitting cleanly at local y = -depth * 0.16 (in front of wall y=0!)
    bm = bmesh.new()
    segs = 22
    center_v = bm.verts.new((0.0, -depth * 0.18, 0.0))
    rim_v = []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        rim_v.append(bm.verts.new((r_in * 1.04 * math.cos(a), -depth * 0.18, r_in * 1.04 * math.sin(a))))
    for i in range(segs):
        bm.faces.new((center_v, rim_v[i], rim_v[(i + 1) % segs]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    ret = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
    ext_v = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=(0.0, 0.08, 0.0), verts=ext_v)
    glass = make_mesh_obj(f"{name}_glass", bm, glass_mat, smooth_angle_deg=35.0)
    uv_planar_01(glass, plane="XZ")
    glass.location = (cx, cy, cz)
    glass.rotation_euler = (0, 0, rot_z)
    parts.append(glass)


def add_dormer(parts, name, cx, cy, cz, w=1.15, h=1.55, d=1.55, rot_z=0.0,
               wall_mat="limestone_castle", roof_mat="slate_roof",
               glass_mat="window_warm_glow", finial_mat="antique_bronze"):
    """Projecting gable-roofed dormer window facing local -Y with 0.11m stone/oak reveal,
    [0,1] planar UVs on leaded glass, and 3D wrought-iron casement mullions."""
    # Main dormer cheek box
    parts.append(add_box(
        f"{name}_body",
        (w, d, h),
        loc=transform_pt_local(cx, cy, cz, 0.0, 0.0, h * 0.5, rot_z),
        rot=(0, 0, rot_z),
        mat=wall_mat, bevel=0.025,
    ))
    # Triangular front gable
    add_gable_wall(
        parts, f"{name}_gable", w, d, h * 0.58,
        loc=transform_pt_local(cx, cy, cz, 0.0, 0.0, h, rot_z),
        rot_z=rot_z, mat=wall_mat,
    )
    # Steep dormer roof
    add_gable_roof(
        parts, f"{name}_roof", w, d + 0.15, h * 0.62,
        overhang_x=0.22, overhang_y=0.28, thickness=0.11,
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.05, h, rot_z),
        rot_z=rot_z, mat=roof_mat,
    )

    # 3D stone/timber reveal surround projecting 0.13m ahead of dormer front (-d*0.5)
    gw, gh = w * 0.62, h * 0.68
    wz_c = h * 0.50
    yf = -d * 0.5
    for sx in (-1, 1):
        parts.append(add_box(
            f"{name}_jamb_{sx}",
            (0.11, 0.18, gh + 0.16),
            loc=transform_pt_local(cx, cy, cz, sx * (gw * 0.5 + 0.055), yf - 0.06, wz_c, rot_z),
            rot=(0, 0, rot_z),
            mat=wall_mat,
        ))
    parts.append(add_box(
        f"{name}_lintel",
        (gw + 0.24, 0.19, 0.12),
        loc=transform_pt_local(cx, cy, cz, 0.0, yf - 0.065, wz_c + gh * 0.5 + 0.055, rot_z),
        rot=(0, 0, rot_z),
        mat=wall_mat,
    ))
    parts.append(add_box(
        f"{name}_sill",
        (gw + 0.30, 0.26, 0.11),
        loc=transform_pt_local(cx, cy, cz, 0.0, yf - 0.095, wz_c - gh * 0.5 - 0.045, rot_z),
        rot=(0, 0, rot_z),
        mat=wall_mat,
    ))

    # Recessed diamond-leaded glass pane (0.11m recess behind reveal front) with [0,1] planar UVs
    glass = add_box(
        f"{name}_glass",
        (gw, 0.04, gh),
        loc=transform_pt_local(cx, cy, cz, 0.0, yf - 0.02, wz_c, rot_z),
        rot=(0, 0, rot_z),
        mat=glass_mat,
    )
    uv_planar_01(glass, plane="XZ")
    parts.append(glass)

    # Dark-oak casement stile + crisp 3D wrought-iron cross-mullions in front of dormer pane
    parts.append(add_box(
        f"{name}_oak_v",
        (0.050, 0.055, gh * 0.98),
        loc=transform_pt_local(cx, cy, cz, 0.0, yf - 0.062, wz_c, rot_z),
        rot=(0, 0, rot_z),
        mat="oak_dark",
    ))
    for idx, zf in enumerate((-0.18, 0.20)):
        parts.append(add_box(
            f"{name}_mul_h_{idx}",
            (gw * 0.98, 0.048, 0.036),
            loc=transform_pt_local(cx, cy, cz, 0.0, yf - 0.058, wz_c + gh * zf, rot_z),
            rot=(0, 0, rot_z),
            mat="wrought_iron",
        ))

    # Tiny metal spire finial on dormer peak
    if finial_mat:
        p_tip = transform_pt_local(cx, cy, cz, 0.0, -d * 0.5 - 0.15, h + h * 0.64, rot_z)
        parts.append(add_cylinder(
            f"{name}_fin", 0.04, 0.008, 0.65, segs=8,
            loc=(p_tip[0], p_tip[1], p_tip[2] + 0.30), mat=finial_mat,
        ))


def add_quoins(parts, name, x, y, z0, z1, sx_dir, sy_dir, size_long=0.62,
               size_short=0.34, course_h=0.46, mat="limestone_warm"):
    """Alternating long-and-short rusticated limestone corner blocks (Tuscan quoins)."""
    z = z0 + course_h * 0.5
    idx = 0
    while z < z1 - 0.15:
        if idx % 2 == 0:
            wx, wy = size_long, size_short
        else:
            wx, wy = size_short, size_long
        cx = x - sx_dir * (wx * 0.5 - 0.06)
        cy = y - sy_dir * (wy * 0.5 - 0.06)
        parts.append(add_box(
            f"{name}_q_{idx}",
            (wx, wy, course_h * 0.88),
            loc=(cx, cy, z),
            mat=mat, bevel=0.028,
        ))
        z += course_h
        idx += 1


def add_fluted_column(parts, name, cx, cy, z_bot, height, r_base=0.28, r_top=0.23,
                      mat="carrara_marble", flutes=12):
    """Classical fluted column with square plinth, Attic moulded base, entasis shaft
    with authentic carved geometric flutes, astragal neck, echinus, and moulded abacus."""
    flutes = min(flutes, 12)
    plinth_h = height * 0.055
    base_h = height * 0.075
    cap_h = height * 0.11
    shaft_z0 = z_bot + plinth_h + base_h
    shaft_h = height - plinth_h - base_h - cap_h

    # Square plinth
    parts.append(add_box(
        f"{name}_plinth",
        (r_base * 2.75, r_base * 2.75, plinth_h),
        loc=(cx, cy, z_bot + plinth_h * 0.5),
        mat=mat, bevel=0.0,
    ))

    # Attic torus-scotia-torus moulded base
    bprof = [
        (r_base * 1.34, 0.0),
        (r_base * 1.36, base_h * 0.28),
        (r_base * 1.12, base_h * 0.58),
        (r_base * 1.24, base_h * 0.84),
        (r_base * 1.04, base_h),
    ]
    parts.append(add_lathe(f"{name}_base", bprof, segs=12,
                           loc=(cx, cy, z_bot + plinth_h), mat=mat, smooth_deg=45.0))

    # Geometrically fluted shaft with classical entasis curve
    bm = bmesh.new()
    v_rings = 4
    n_pts = flutes * 2
    rings = []
    for k in range(v_rings):
        t = k / (v_rings - 1)
        z = shaft_z0 + t * shaft_h
        entasis = 1.0 + 0.045 * math.sin(t * math.pi)
        r_nom = (r_base * (1.0 - t) + r_top * t) * entasis
        flute_amp = 0.088 * r_nom * (0.25 if (k == 0 or k == v_rings - 1) else 1.0)
        ring = []
        for i in range(n_pts):
            a = 2.0 * math.pi * i / n_pts
            r = r_nom + (0.0 if i % 2 == 0 else -flute_amp)
            ring.append(bm.verts.new((cx + r * math.cos(a), cy + r * math.sin(a), z)))
        rings.append(ring)

    for k in range(v_rings - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(n_pts):
            ni = (i + 1) % n_pts
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    shaft = make_mesh_obj(f"{name}_shaft", bm, mat, smooth_angle_deg=32.0)
    parts.append(shaft)

    # Moulded classical capital (astragal + bell/echinus + square abacus)
    cprof = [
        (r_top * 0.98, 0.0),
        (r_top * 1.16, cap_h * 0.18),
        (r_top * 1.08, cap_h * 0.36),
        (r_top * 1.46, cap_h * 0.78),
        (r_top * 1.42, cap_h * 0.86),
    ]
    parts.append(add_lathe(f"{name}_cap", cprof, segs=12,
                           loc=(cx, cy, shaft_z0 + shaft_h), mat=mat, smooth_deg=42.0))
    ab_h = cap_h * 0.24
    parts.append(add_box(
        f"{name}_abacus",
        (r_top * 2.95, r_top * 2.95, ab_h),
        loc=(cx, cy, z_bot + height - ab_h * 0.5),
        mat=mat, bevel=0.0,
    ))


def add_baluster(parts, name, cx, cy, z_bot, height=0.66, r_max=0.095, mat="carrara_marble"):
    """Sculpted classical Italian vase baluster (clean web-ready polycount)."""
    prof = [
        (r_max * 0.95, 0.0),
        (r_max * 0.56, height * 0.18),
        (r_max * 1.02, height * 0.38),
        (r_max * 0.84, height * 0.55),
        (r_max * 0.46, height * 0.75),
        (r_max * 0.92, height * 0.90),
        (r_max * 0.92, height),
    ]
    parts.append(add_lathe(name, prof, segs=6, loc=(cx, cy, z_bot), mat=mat, smooth_deg=55.0))


def add_shuttered_window(parts, name, cx, cy, cz, w=1.15, h=1.75, rot_z=0.0,
                         frame_mat="limestone_warm", glass_mat="window_warm_glow",
                         shutter_mat="shutter_olive", wood_mat="oak_dark"):
    """Tuscan rectangular casement window with 0.14m deep carved stone architrave reveal,
    projecting stone sill + corbels, [0,1]-UV leaded glass, 3D dark-oak & wrought-iron
    mullions/transoms, and flanking hinged olive louvered shutters."""
    # Projecting moulded stone sill, sill corbels & pediment lintel (front at y=-0.20..-0.27)
    parts.append(add_box(
        f"{name}_sill", (w + 0.42, 0.38, 0.15),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.09, -h * 0.5 - 0.075, rot_z),
        rot=(0, 0, rot_z), mat=frame_mat,
    ))
    for sx in (-1, 1):
        parts.append(add_box(
            f"{name}_sc_{sx}", (0.14, 0.22, 0.18),
            loc=transform_pt_local(cx, cy, cz, sx * (w * 0.44), -0.14, -h * 0.5 - 0.21, rot_z),
            rot=(0, 0, rot_z), mat=frame_mat,
        ))
    parts.append(add_box(
        f"{name}_lintel", (w + 0.40, 0.34, 0.20),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.07, h * 0.5 + 0.10, rot_z),
        rot=(0, 0, rot_z), mat=frame_mat,
    ))
    # Deep 3D stone architrave jambs (front at y=-0.20, embedding +0.10 into stucco wall)
    for sx in (-1, 1):
        parts.append(add_box(
            f"{name}_jamb_{sx}", (0.15, 0.30, h + 0.04),
            loc=transform_pt_local(cx, cy, cz, sx * (w * 0.5 + 0.075), -0.05, 0.0, rot_z),
            rot=(0, 0, rot_z), mat=frame_mat,
        ))

    # Recessed leaded-glass pane (front at y=-0.06 -> 0.14m recessed inside stone reveal!)
    glass = add_box(
        f"{name}_glass", (w, 0.04, h),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.04, 0.0, rot_z),
        rot=(0, 0, rot_z), mat=glass_mat,
    )
    uv_planar_01(glass, plane="XZ")
    parts.append(glass)

    # Dark-oak casement perimeter frame, central meeting stile, transom & wrought-iron bars
    for sx in (-1, 1):
        parts.append(add_box(
            f"{name}_cf_{sx}", (0.055, 0.065, h),
            loc=transform_pt_local(cx, cy, cz, sx * (w * 0.5 - 0.025), -0.088, 0.0, rot_z),
            rot=(0, 0, rot_z), mat=wood_mat,
        ))
    parts.append(add_box(
        f"{name}_mv", (0.072, 0.075, h),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.095, 0.0, rot_z),
        rot=(0, 0, rot_z), mat=wood_mat,
    ))
    parts.append(add_box(
        f"{name}_mh", (w, 0.075, 0.068),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.095, h * 0.16, rot_z),
        rot=(0, 0, rot_z), mat=wood_mat,
    ))
    for sx in (-1, 1):
        parts.append(add_box(
            f"{name}_ir_v_{sx}", (0.026, 0.045, h * 0.96),
            loc=transform_pt_local(cx, cy, cz, sx * (w * 0.25), -0.082, 0.0, rot_z),
            rot=(0, 0, rot_z), mat="wrought_iron",
        ))
    for idx, zf in enumerate((-0.22, 0.34)):
        parts.append(add_box(
            f"{name}_ir_h_{idx}", (w * 0.96, 0.045, 0.028),
            loc=transform_pt_local(cx, cy, cz, 0.0, -0.082, h * zf, rot_z),
            rot=(0, 0, rot_z), mat="wrought_iron",
        ))

    # True 3D Hinged Tuscan Olive Louvered Shutters (perimeter stiles/rails + 12 angled 28-deg slats)
    # plus 2 forged wrought-iron strap hinges & S-scroll wall holdbacks (`fermaimposte`)!
    sh_w = w * 0.46
    sh_h = h - 0.02
    stile_w = 0.058
    frame_d = 0.052
    top_rail_h = 0.072
    mid_rail_h = 0.064
    bot_rail_h = 0.084
    inner_w = max(0.14, sh_w - 2.0 * stile_w + 0.012)
    tilt_rad = math.radians(28.0)

    def _append_local_box(bm_t, size_xyz, center_xyz, rot_x=0.0):
        g = bmesh.ops.create_cube(bm_t, size=1.0)
        vs = g["verts"]
        bmesh.ops.scale(bm_t, vec=size_xyz, verts=vs)
        if abs(rot_x) > 1e-5:
            bmesh.ops.rotate(bm_t, matrix=Matrix.Rotation(rot_x, 3, "X"), verts=vs)
        bmesh.ops.translate(bm_t, vec=center_xyz, verts=vs)

    for sx in (-1, 1):
        sh_x = sx * (w * 0.5 + 0.155 + sh_w * 0.5)
        sh_y = -0.088
        ang = rot_z - sx * 0.10

        bm_sh = bmesh.new()
        # Left & right vertical perimeter shutter stiles
        for st_s in (-1, 1):
            _append_local_box(bm_sh, (stile_w, frame_d, sh_h), (st_s * (sh_w * 0.5 - stile_w * 0.5), 0.0, 0.0))
        # Top rail, mid divider rail & bottom kick rail
        _append_local_box(bm_sh, (inner_w, frame_d, top_rail_h), (0.0, 0.0, sh_h * 0.5 - top_rail_h * 0.5))
        _append_local_box(bm_sh, (inner_w, frame_d, mid_rail_h), (0.0, 0.0, 0.02))
        _append_local_box(bm_sh, (inner_w, frame_d, bot_rail_h), (0.0, 0.0, -sh_h * 0.5 + bot_rail_h * 0.5))

        # 12 genuine 3D angled horizontal louver slats (6 upper bay + 6 lower bay, tilted ~28 deg)
        upper_z0 = 0.02 + mid_rail_h * 0.5 + 0.045
        upper_z1 = sh_h * 0.5 - top_rail_h - 0.042
        lower_z0 = -sh_h * 0.5 + bot_rail_h + 0.045
        lower_z1 = 0.02 - mid_rail_h * 0.5 - 0.042
        for bay_z0, bay_z1, n_slats in ((lower_z0, lower_z1, 6), (upper_z0, upper_z1, 6)):
            for li in range(n_slats):
                tz = bay_z0 + (bay_z1 - bay_z0) * (li / max(1, n_slats - 1))
                _append_local_box(bm_sh, (inner_w - 0.006, 0.050, 0.017), (0.0, -0.002, tz), rot_x=tilt_rad)

        sh_obj = make_mesh_obj(f"{name}_shutter_{sx}", bm_sh, shutter_mat, smooth_angle_deg=24.0)
        sh_obj.location = transform_pt_local(cx, cy, cz, sh_x, sh_y, 0.0, rot_z)
        sh_obj.rotation_euler = (0.0, 0.0, ang)
        parts.append(sh_obj)

        # 2 Forged wrought-iron strap hinges + hinge pintle barrels at jamb corner
        strap_len = sh_w * 0.68
        for hi, hz in enumerate((-sh_h * 0.34, sh_h * 0.34)):
            parts.append(add_cylinder(
                f"{name}_pintle_{sx}_{hi}", 0.018, 0.018, 0.075, segs=6,
                loc=transform_pt_local(cx, cy, cz, sx * (w * 0.5 + 0.152), -0.118, hz, rot_z),
                mat="wrought_iron",
            ))
            strap_cx = sx * (w * 0.5 + 0.155 + strap_len * 0.5)
            parts.append(add_box(
                f"{name}_hinge_{sx}_{hi}", (strap_len, 0.018, 0.036),
                loc=transform_pt_local(cx, cy, cz, strap_cx, -0.118, hz, rot_z),
                rot=(0, 0, ang), mat="wrought_iron",
            ))
            # Spear-leaf terminal tip on each strap hinge
            tip_cx = sx * (w * 0.5 + 0.155 + strap_len + 0.022)
            parts.append(add_box(
                f"{name}_htip_{sx}_{hi}", (0.042, 0.018, 0.048),
                loc=transform_pt_local(cx, cy, cz, tip_cx, -0.115, hz, rot_z),
                rot=(0, math.pi * 0.25, ang), mat="wrought_iron",
            ))

        # S-Scroll Wrought-Iron Shutter Holdback (`fermaimposta`) anchored in stucco wall
        hb_x = sx * (w * 0.5 + 0.155 + sh_w - 0.025)
        hb_z = -sh_h * 0.40
        p_pin0 = transform_pt_local(cx, cy, cz, hb_x, 0.03, hb_z, rot_z)
        p_pin1 = transform_pt_local(cx, cy, cz, hb_x, -0.132, hb_z, rot_z)
        parts.append(add_tube(f"{name}_hb_pin_{sx}", [(*p_pin0, 0.012), (*p_pin1, 0.012)], segs=5, mat="wrought_iron"))
        s_offsets = [
            (-sx * 0.048, 0.072, 0.009),
            (-sx * 0.062, 0.042, 0.012),
            (-sx * 0.026, 0.018, 0.014),
            (0.0,         0.0,   0.015),
            (sx * 0.026, -0.022, 0.014),
            (sx * 0.058, -0.048, 0.012),
            (sx * 0.042, -0.078, 0.009),
        ]
        s_pts = [
            (*transform_pt_local(cx, cy, cz, hb_x + dx, -0.128, hb_z + dz, rot_z), rad)
            for dx, dz, rad in s_offsets
        ]
        parts.append(add_tube(f"{name}_ferma_{sx}", s_pts, segs=5, mat="wrought_iron", smooth_deg=55.0))


def add_villa_window_flower_box(solid_parts, foliage_list, name, cx, cy, cz,
                                w=1.12, h=1.72, rot_z=0.0, seed=6301):
    """Moulded Tuscan `terracotta_pot` rectangular window-box trough mounted under an upper
    facade window on scrolled `wrought_iron` brackets, planted with `oak_dark` humus soil,
    3 blooming `geranium_flower_card` sprays, and 2 trailing `ivy_leaf_card` tendrils."""
    rng = random.Random(seed)
    box_w_top = w + 0.14
    box_w_bot = w + 0.02
    box_d_top = 0.32
    box_d_bot = 0.24
    box_h = 0.22
    # Seat trough right under the window casement / hugging front of stone sill
    yc_local = -0.30
    z_top_local = -h * 0.5 + 0.01
    z_bot_local = z_top_local - box_h

    # Moulded trapezoidal terracotta trough body + overhanging rolled lip + front relief panel
    bm_t = bmesh.new()
    ht_x, ht_y = box_w_top * 0.5, box_d_top * 0.5
    hb_x, hb_y = box_w_bot * 0.5, box_d_bot * 0.5
    vb = [
        bm_t.verts.new((-hb_x, -hb_y, z_bot_local)),
        bm_t.verts.new((hb_x, -hb_y, z_bot_local)),
        bm_t.verts.new((hb_x, hb_y, z_bot_local)),
        bm_t.verts.new((-hb_x, hb_y, z_bot_local)),
    ]
    vt = [
        bm_t.verts.new((-ht_x, -ht_y, z_top_local)),
        bm_t.verts.new((ht_x, -ht_y, z_top_local)),
        bm_t.verts.new((ht_x, ht_y, z_top_local)),
        bm_t.verts.new((-ht_x, ht_y, z_top_local)),
    ]
    for i in range(4):
        ni = (i + 1) % 4
        bm_t.faces.new((vb[i], vb[ni], vt[ni], vt[i]))
    bm_t.faces.new(list(reversed(vb)))
    bm_t.faces.new(vt)
    trough = make_mesh_obj(f"{name}_trough", bm_t, "terracotta_pot", smooth_angle_deg=24.0)
    trough.location = transform_pt_local(cx, cy, cz, 0.0, yc_local, 0.0, rot_z)
    trough.rotation_euler = (0.0, 0.0, rot_z)
    solid_parts.append(trough)

    # Rolled terracotta rim collar & raised front panel molding
    solid_parts.append(add_box(
        f"{name}_rim", (box_w_top + 0.07, box_d_top + 0.06, 0.044),
        loc=transform_pt_local(cx, cy, cz, 0.0, yc_local, z_top_local + 0.014, rot_z),
        rot=(0, 0, rot_z), mat="terracotta_pot", bevel=0.018,
    ))
    solid_parts.append(add_box(
        f"{name}_panel", (box_w_bot * 0.78, 0.032, box_h * 0.56),
        loc=transform_pt_local(cx, cy, cz, 0.0, yc_local - box_d_top * 0.46, 0.5 * (z_bot_local + z_top_local), rot_z),
        rot=(0, 0, rot_z), mat="terracotta_pot",
    ))

    # Mounded dark organic potting soil (`oak_dark`) inside the rim
    solid_parts.append(add_box(
        f"{name}_soil", (box_w_top - 0.06, box_d_top - 0.06, 0.048),
        loc=transform_pt_local(cx, cy, cz, 0.0, yc_local, z_top_local + 0.022, rot_z),
        rot=(0, 0, rot_z), mat="oak_dark", bevel=0.02,
    ))

    # 2 Forged wrought-iron scrolled under-sill support brackets + front retention rail
    for sx in (-1, 1):
        bx = sx * (w * 0.32)
        # Wall vertical anchor bar
        solid_parts.append(add_box(
            f"{name}_brk_wall_{sx}", (0.038, 0.045, 0.38),
            loc=transform_pt_local(cx, cy, cz, bx, -0.02, z_bot_local - 0.08, rot_z),
            rot=(0, 0, rot_z), mat="wrought_iron",
        ))
        # Horizontal cradle bar + upturned front hook
        solid_parts.append(add_box(
            f"{name}_brk_arm_{sx}", (0.038, 0.48, 0.032),
            loc=transform_pt_local(cx, cy, cz, bx, -0.24, z_bot_local - 0.016, rot_z),
            rot=(0, 0, rot_z), mat="wrought_iron",
        ))
        solid_parts.append(add_box(
            f"{name}_brk_hook_{sx}", (0.038, 0.032, 0.14),
            loc=transform_pt_local(cx, cy, cz, bx, yc_local - box_d_top * 0.5 - 0.02, z_bot_local + 0.055, rot_z),
            rot=(0, 0, rot_z), mat="wrought_iron",
        ))
        # Scrolled diagonal iron strut under cradle
        s_pts = [
            (*transform_pt_local(cx, cy, cz, bx, -0.03, z_bot_local - 0.24, rot_z), 0.015),
            (*transform_pt_local(cx, cy, cz, bx, -0.18, z_bot_local - 0.16, rot_z), 0.014),
            (*transform_pt_local(cx, cy, cz, bx, -0.32, z_bot_local - 0.05, rot_z), 0.014),
            (*transform_pt_local(cx, cy, cz, bx, -0.42, z_bot_local - 0.02, rot_z), 0.013),
        ]
        solid_parts.append(add_tube(f"{name}_brk_scroll_{sx}", s_pts, segs=5, mat="wrought_iron", smooth_deg=50.0))

    solid_parts.append(add_tube(
        f"{name}_guard_bar",
        [
            (*transform_pt_local(cx, cy, cz, -box_w_top * 0.48, yc_local - box_d_top * 0.5 - 0.022, z_bot_local + 0.11, rot_z), 0.013),
            (*transform_pt_local(cx, cy, cz,  box_w_top * 0.48, yc_local - box_d_top * 0.5 - 0.022, z_bot_local + 0.11, rot_z), 0.013),
        ],
        segs=5, mat="wrought_iron",
    ))

    # 2 Woody trailing vine stems spilling over front lip of window box
    for ti, tx_off in enumerate((-w * 0.25, w * 0.26)):
        p0 = transform_pt_local(cx, cy, cz, tx_off, yc_local - 0.08, z_top_local + 0.04, rot_z)
        p1 = transform_pt_local(cx, cy, cz, tx_off + (0.05 if ti == 1 else -0.04), yc_local - box_d_top * 0.5 - 0.07, z_top_local - 0.12, rot_z)
        p2 = transform_pt_local(cx, cy, cz, tx_off + (0.09 if ti == 1 else -0.08), yc_local - box_d_top * 0.5 - 0.05, z_bot_local - 0.24, rot_z)
        solid_parts.append(add_tube(
            f"{name}_ivystem_{ti}",
            [(*p0, 0.011), (*p1, 0.008), (*p2, 0.005)],
            segs=4, mat="vine_bark",
        ))

    # Build separate alpha-cutout botanical mesh (`geranium_flower_card` + `ivy_leaf_card`) for foliage_objs!
    bm_f = bmesh.new()
    uv_f = bm_f.loops.layers.uv.verify()
    out_nrm = Vector(transform_pt_local(0.0, 0.0, 0.0, 0.0, -1.0, 0.0, rot_z)).normalized()
    right_w = Vector(transform_pt_local(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, rot_z)).normalized()
    up_w = Vector((0.0, 0.0, 1.0))

    # (mat_idx: 0=geranium_flower_card, 1=ivy_leaf_card, lx, ly, lz, dir_vec, up_hint, len, wid, arch, droop)
    card_specs = [
        # 3 Lush blooming scarlet/coral Tuscan geranium sprays fanning out from the window box
        (0, -w * 0.30, yc_local - 0.02, z_top_local + 0.02,
         (-right_w * 0.36 + out_nrm * 0.52 + up_w * 0.78).normalized(),
         (out_nrm * 0.72 + up_w * 0.68).normalized(), 0.54, 0.56, 0.13, 0.06),
        (0, 0.01, yc_local - 0.03, z_top_local + 0.03,
         (right_w * rng.uniform(-0.10, 0.10) + out_nrm * 0.58 + up_w * 0.81).normalized(),
         (out_nrm * 0.76 + up_w * 0.65).normalized(), 0.58, 0.60, 0.14, 0.06),
        (0, w * 0.30, yc_local - 0.02, z_top_local + 0.02,
         (right_w * 0.36 + out_nrm * 0.52 + up_w * 0.78).normalized(),
         (out_nrm * 0.72 + up_w * 0.68).normalized(), 0.54, 0.56, 0.13, 0.06),
        # 2 Cascading trailing evergreen ivy tendrils draping down over the terracotta rim
        (1, -w * 0.24, yc_local - box_d_top * 0.45, z_top_local + 0.02,
         (-right_w * 0.22 + out_nrm * 0.42 - up_w * 0.88).normalized(),
         (out_nrm * 0.92 + up_w * 0.26).normalized(), 0.54, 0.50, 0.09, 0.11),
        (1, w * 0.25, yc_local - box_d_top * 0.45, z_top_local + 0.02,
         (right_w * 0.24 + out_nrm * 0.42 - up_w * 0.88).normalized(),
         (out_nrm * 0.92 + up_w * 0.26).normalized(), 0.52, 0.48, 0.09, 0.11),
    ]

    for mat_idx, lx, ly, lz, fwd, up_h, c_len, c_wid, arch_o, droop in card_specs:
        orig = Vector(transform_pt_local(cx, cy, cz, lx, ly, lz, rot_z))
        twist = rng.uniform(-0.26, 0.26)
        up_ht = (Matrix.Rotation(twist, 3, fwd) @ up_h).normalized()
        r_vec = fwd.cross(up_ht)
        r_vec = fwd.cross(up_w) if r_vec.length < 1e-5 else r_vec
        r_vec.normalize()
        c_nrm = r_vec.cross(fwd).normalized()
        if c_nrm.dot(up_ht) < 0.0:
            r_vec = -r_vec
            c_nrm = -c_nrm

        hw = c_wid * 0.5
        grid = [[None, None, None], [None, None, None], [None, None, None]]
        for iu in range(3):
            u = iu * 0.5
            xn = (u - 0.5) * 2.0
            for iv in range(3):
                v = iv * 0.5
                belly = arch_o * c_len * math.sin(v * math.pi * 0.85)
                cup_off = 0.14 * hw * (xn * xn)
                along = v * c_len * (1.0 - 0.04 * v * v)
                grav = Vector((0.0, 0.0, -droop * c_len * (v * v)))
                grid[iu][iv] = bm_f.verts.new(orig + fwd * along + r_vec * (xn * hw) + c_nrm * (belly + cup_off) + grav)

        for iu in range(2):
            u0, u1 = iu * 0.5, (iu + 1) * 0.5
            for iv in range(2):
                v0, v1 = iv * 0.5, (iv + 1) * 0.5
                try:
                    f = bm_f.faces.new((grid[iu][iv], grid[iu + 1][iv], grid[iu + 1][iv + 1], grid[iu][iv + 1]))
                    f.smooth = True
                    f.material_index = mat_idx
                    f.loops[0][uv_f].uv = (u0, v0)
                    f.loops[1][uv_f].uv = (u1, v0)
                    f.loops[2][uv_f].uv = (u1, v1)
                    f.loops[3][uv_f].uv = (u0, v1)
                except ValueError:
                    pass

    mesh_f = bpy.data.meshes.new(_safe_id(f"{name}_Foliage"))
    bm_f.to_mesh(mesh_f)
    bm_f.free()
    obj_f = bpy.data.objects.new(_safe_id(f"{name}_Foliage"), mesh_f)
    link_obj(obj_f)
    obj_f.data.materials.append(get_material("geranium_flower_card"))
    obj_f.data.materials.append(get_material("ivy_leaf_card"))

    attr = mesh_f.color_attributes.new(name="AO", type="BYTE_COLOR", domain="CORNER")
    mesh_f.color_attributes.active_color = attr
    mesh_f.color_attributes.render_color_index = list(mesh_f.color_attributes).index(attr)
    n_loops = len(mesh_f.loops)
    rgba = np.ones((n_loops, 4), dtype=np.float32)
    z_soil_w = cz + z_top_local
    for li in range(n_loops):
        vi = mesh_f.loops[li].vertex_index
        vz = mesh_f.vertices[vi].co.z
        h_t = max(0.0, min(1.0, (vz - (z_soil_w - 0.35)) / 0.85))
        ao = 0.66 + 0.34 * h_t
        rgba[li, 0] = min(1.0, ao + 0.018)
        rgba[li, 1] = min(1.0, ao + 0.012)
        rgba[li, 2] = max(0.0, ao - 0.012)
        rgba[li, 3] = 1.0
    attr.data.foreach_set("color", rgba.ravel())

    dome_center = transform_pt_local(cx, cy, cz, 0.0, yc_local + 0.08, z_top_local + 0.14, rot_z)
    transfer_canopy_normals(obj_f, dome_center, blend=0.78)
    if foliage_list is not None:
        foliage_list.append(obj_f)


def add_recessed_casement(parts, name, cx, cy, cz, w, h, rot_z=0.0,
                          reveal_depth=0.13, frame_mat="oak_dark",
                          sill_mat="limestone_warm", iron_mat="wrought_iron",
                          glass_mat="window_warm_glow"):
    """3D recessed timber/stone casement window (local front faces -Y) with [0,1] planar UVs,
    0.13m reveal recess, projecting sill, and physical dark-oak + wrought-iron mullions."""
    y_front = -0.06 - reveal_depth
    rev_d = 0.12 - y_front
    rev_yc = 0.5 * (y_front + 0.12)
    ft = 0.095

    # 3D reveal jambs, head lintel & projecting sill + corbels
    for sx in (-1, 1):
        parts.append(add_box(
            f"{name}_jamb_{sx}", (ft, rev_d, h + ft * 1.4),
            loc=transform_pt_local(cx, cy, cz, sx * (w * 0.5 + ft * 0.42), rev_yc, 0.0, rot_z),
            rot=(0, 0, rot_z), mat=frame_mat,
        ))
    parts.append(add_box(
        f"{name}_head", (w + ft * 2.1, rev_d + 0.03, ft * 1.15),
        loc=transform_pt_local(cx, cy, cz, 0.0, rev_yc - 0.015, h * 0.5 + ft * 0.48, rot_z),
        rot=(0, 0, rot_z), mat=frame_mat,
    ))
    parts.append(add_box(
        f"{name}_sill", (w + ft * 2.6, rev_d + 0.10, 0.11),
        loc=transform_pt_local(cx, cy, cz, 0.0, rev_yc - 0.05, -h * 0.5 - 0.05, rot_z),
        rot=(0, 0, rot_z), mat=sill_mat,
    ))

    # Recessed leaded glass with clean [0, 1] x [0, 1] planar UVs
    glass = add_box(
        f"{name}_glass", (w, 0.04, h),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.04, 0.0, rot_z),
        rot=(0, 0, rot_z), mat=glass_mat,
    )
    uv_planar_01(glass, plane="XZ")
    parts.append(glass)

    # Central dark-oak meeting stile & transom + wrought-iron casement bars
    parts.append(add_box(
        f"{name}_oak_v", (0.062, 0.065, h * 0.98),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.095, 0.0, rot_z),
        rot=(0, 0, rot_z), mat=frame_mat,
    ))
    if h >= 0.85:
        parts.append(add_box(
            f"{name}_oak_h", (w * 0.98, 0.065, 0.055),
            loc=transform_pt_local(cx, cy, cz, 0.0, -0.095, h * 0.15, rot_z),
            rot=(0, 0, rot_z), mat=frame_mat,
        ))
    if w >= 0.72:
        for sx in (-1, 1):
            parts.append(add_box(
                f"{name}_ir_vs_{sx}", (0.028, 0.045, h * 0.95),
                loc=transform_pt_local(cx, cy, cz, sx * (w * 0.25), -0.082, 0.0, rot_z),
                rot=(0, 0, rot_z), mat=iron_mat,
            ))
    z_fracs = (-0.18, 0.22) if h < 1.15 else (-0.24, 0.32)
    for idx, zf in enumerate(z_fracs):
        parts.append(add_box(
            f"{name}_ir_h_{idx}", (w * 0.96, 0.045, 0.032),
            loc=transform_pt_local(cx, cy, cz, 0.0, -0.082, h * zf, rot_z),
            rot=(0, 0, rot_z), mat=iron_mat,
        ))


def add_embrasure_window(parts, name, cx, cy, cz, w=0.38, h=1.12, rot_z=0.0,
                         frame_mat="limestone_warm", glass_mat="window_warm_glow",
                         iron_mat="wrought_iron"):
    """Narrow defensive castle/turret embrasure window with chamfered 3D stone reveal,
    projecting stone sill, 0.12m recessed [0,1]-UV leaded glass, and 3D wrought-iron grille."""
    # Chamfered stone jambs, hood-mould lintel & projecting weathered sill
    for sx in (-1, 1):
        parts.append(add_box(
            f"{name}_jamb_{sx}", (0.14, 0.34, h + 0.14),
            loc=transform_pt_local(cx, cy, cz, sx * (w * 0.5 + 0.065), -0.01, 0.0, rot_z),
            rot=(0, 0, rot_z), mat=frame_mat,
        ))
    parts.append(add_box(
        f"{name}_lintel", (w + 0.32, 0.36, 0.15),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.02, h * 0.5 + 0.075, rot_z),
        rot=(0, 0, rot_z), mat=frame_mat,
    ))
    parts.append(add_box(
        f"{name}_sill", (w + 0.36, 0.40, 0.13),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.04, -h * 0.5 - 0.065, rot_z),
        rot=(0, 0, rot_z), mat=frame_mat,
    ))

    # Recessed leaded glass pane (front at y=-0.06, 0.12m inside stone jambs at y=-0.18!)
    glass = add_box(
        f"{name}_glass", (w + 0.02, 0.04, h + 0.02),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.04, 0.0, rot_z),
        rot=(0, 0, rot_z), mat=glass_mat,
    )
    uv_planar_01(glass, plane="XZ")
    parts.append(glass)

    # 3D wrought-iron embrasure grille bars in front of the glass
    parts.append(add_box(
        f"{name}_ir_v", (0.038, 0.050, h * 0.96),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.095, 0.0, rot_z),
        rot=(0, 0, rot_z), mat=iron_mat,
    ))
    for idx, zf in enumerate((-0.24, 0.24)):
        parts.append(add_box(
            f"{name}_ir_h_{idx}", (w * 0.96, 0.050, 0.034),
            loc=transform_pt_local(cx, cy, cz, 0.0, -0.095, h * zf, rot_z),
            rot=(0, 0, rot_z), mat=iron_mat,
        ))


def add_wrought_iron_lantern(parts, name, cx, cy, cz, rot_z=0.0, scale=1.0,
                             mode="post", iron_mat="wrought_iron",
                             glass_mat="window_warm_glow"):
    """Forged wrought-iron coaching/entrance lantern with 3D iron cage, pyramid hood,
    spear finial, [0,1]-UV leaded glass core, and post-bracket / wall-bracket / hanging chain.
    - mode='post': forged iron standard + scrolled swan-neck arm + finial spike rising from pier top (cx, cy, cz).
    - mode='wall': forged wall backplate + scrolled bracket extending -Y from wall (cx, cy, cz).
    - mode='hang': ceiling chain suspending lantern below ceiling point (cx, cy, cz)."""
    s = scale
    if mode == "post":
        # Vertical forged iron standard with decorative collar & Gothic spear finial
        post_h = 1.48 * s
        parts.append(add_cylinder(
            f"{name}_post", 0.048 * s, 0.038 * s, post_h, segs=8,
            loc=transform_pt_local(cx, cy, cz, 0.0, 0.0, post_h * 0.5, rot_z),
            mat=iron_mat,
        ))
        parts.append(add_box(
            f"{name}_base_plate", (0.24 * s, 0.24 * s, 0.06 * s),
            loc=transform_pt_local(cx, cy, cz, 0.0, 0.0, 0.03 * s, rot_z),
            rot=(0, 0, rot_z), mat=iron_mat,
        ))
        fin_prof = [
            (0.065 * s, 0.0), (0.035 * s, 0.08 * s), (0.072 * s, 0.16 * s),
            (0.025 * s, 0.26 * s), (0.0, 0.42 * s),
        ]
        parts.append(add_lathe(
            f"{name}_finial", fin_prof, segs=8,
            loc=transform_pt_local(cx, cy, cz, 0.0, 0.0, post_h, rot_z),
            mat=iron_mat, smooth_deg=35.0,
        ))
        # Scrolled bracket arm projecting along local -Y to carry the suspended lantern
        p0 = transform_pt_local(cx, cy, cz, 0.0, 0.0, post_h * 0.78, rot_z)
        p1 = transform_pt_local(cx, cy, cz, 0.0, -0.24 * s, post_h * 0.90, rot_z)
        p2 = transform_pt_local(cx, cy, cz, 0.0, -0.46 * s, post_h * 0.84, rot_z)
        parts.append(add_tube(f"{name}_arm", [(*p0, 0.026 * s), (*p1, 0.024 * s), (*p2, 0.020 * s)], segs=6, mat=iron_mat))
        s0 = transform_pt_local(cx, cy, cz, 0.0, 0.0, post_h * 0.56, rot_z)
        s1 = transform_pt_local(cx, cy, cz, 0.0, -0.26 * s, post_h * 0.76, rot_z)
        parts.append(add_tube(f"{name}_scroll", [(*s0, 0.018 * s), (*s1, 0.016 * s)], segs=5, mat=iron_mat))
        lx, ly, lz = transform_pt_local(cx, cy, cz, 0.0, -0.46 * s, post_h * 0.58, rot_z)
    elif mode == "wall":
        parts.append(add_box(
            f"{name}_backplate", (0.14 * s, 0.05 * s, 0.42 * s),
            loc=transform_pt_local(cx, cy, cz, 0.0, -0.02 * s, 0.0, rot_z),
            rot=(0, 0, rot_z), mat=iron_mat,
        ))
        p0 = transform_pt_local(cx, cy, cz, 0.0, -0.03 * s, 0.12 * s, rot_z)
        p1 = transform_pt_local(cx, cy, cz, 0.0, -0.24 * s, 0.20 * s, rot_z)
        p2 = transform_pt_local(cx, cy, cz, 0.0, -0.42 * s, 0.14 * s, rot_z)
        parts.append(add_tube(f"{name}_arm", [(*p0, 0.024 * s), (*p1, 0.022 * s), (*p2, 0.018 * s)], segs=6, mat=iron_mat))
        s0 = transform_pt_local(cx, cy, cz, 0.0, -0.03 * s, -0.14 * s, rot_z)
        s1 = transform_pt_local(cx, cy, cz, 0.0, -0.26 * s, 0.08 * s, rot_z)
        parts.append(add_tube(f"{name}_strut", [(*s0, 0.016 * s), (*s1, 0.015 * s)], segs=5, mat=iron_mat))
        lx, ly, lz = transform_pt_local(cx, cy, cz, 0.0, -0.42 * s, -0.12 * s, rot_z)
    else:
        # Ceiling suspended lantern
        parts.append(add_cylinder(
            f"{name}_chain", 0.022 * s, 0.022 * s, 0.36 * s, segs=6,
            loc=(cx, cy, cz - 0.18 * s), mat=iron_mat,
        ))
        lx, ly, lz = cx, cy, cz - 0.56 * s

    # Lantern body centered at (lx, ly, lz)
    lw = 0.25 * s
    lh = 0.36 * s
    glass = add_box(f"{name}_glass", (lw * 0.78, lw * 0.78, lh * 0.88), loc=(lx, ly, lz), rot=(0, 0, rot_z), mat=glass_mat)
    uv_planar_both_axes(glass)
    parts.append(glass)

    # Top & bottom iron cage frames, 4 corner ribs, pyramid hood & bottom drop finial
    parts.append(add_box(f"{name}_bot", (lw, lw, 0.045 * s), loc=(lx, ly, lz - lh * 0.46), rot=(0, 0, rot_z), mat=iron_mat))
    parts.append(add_box(f"{name}_top", (lw * 1.12, lw * 1.12, 0.048 * s), loc=(lx, ly, lz + lh * 0.46), rot=(0, 0, rot_z), mat=iron_mat))
    for sx in (-1, 1):
        for sy in (-1, 1):
            rc = transform_pt_local(lx, ly, lz, sx * lw * 0.45, sy * lw * 0.45, 0.0, rot_z)
            parts.append(add_box(f"{name}_rib_{sx}_{sy}", (0.028 * s, 0.028 * s, lh), loc=rc, rot=(0, 0, rot_z), mat=iron_mat))
    parts.append(add_cylinder(
        f"{name}_hood", lw * 0.82, 0.03 * s, 0.20 * s, segs=4,
        loc=(lx, ly, lz + lh * 0.48 + 0.10 * s), rot=(0, 0, rot_z + math.pi * 0.25),
        mat=iron_mat, smooth_deg=15.0,
    ))
    parts.append(add_cylinder(
        f"{name}_drop", 0.045 * s, 0.008 * s, 0.11 * s, segs=6,
        loc=(lx, ly, lz - lh * 0.48 - 0.055 * s), mat=iron_mat,
    ))


def add_gargoyle_waterspout(parts, name, cx, cy, cz, rot_z=0.0,
                            mat="limestone_warm", spout_mat="antique_bronze"):
    """Carved Gothic stone rainwater gargoyle / chimera waterspout corbel projecting
    along local -Y from a tower cornice."""
    # Stepped carved stone wall-console corbel
    parts.append(add_box(
        f"{name}_corb_top", (0.44, 0.56, 0.22),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.10, 0.04, rot_z),
        rot=(0, 0, rot_z), mat=mat,
    ))
    parts.append(add_box(
        f"{name}_corb_low", (0.34, 0.38, 0.26),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.04, -0.18, rot_z),
        rot=(-0.32, 0, rot_z), mat=mat,
    ))
    # Crouching sculpted Gothic hound/chimera stone body & arched spine crest
    parts.append(add_box(
        f"{name}_torso", (0.32, 0.82, 0.28),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.52, 0.16, rot_z),
        rot=(-0.12, 0, rot_z), mat=mat,
    ))
    # Folded stone wing-ribs along flanks
    for sx in (-1, 1):
        parts.append(add_box(
            f"{name}_wing_{sx}", (0.07, 0.64, 0.24),
            loc=transform_pt_local(cx, cy, cz, sx * 0.18, -0.48, 0.26, rot_z),
            rot=(-0.24, sx * 0.18, rot_z), mat=mat,
        ))
        parts.append(add_box(
            f"{name}_ear_{sx}", (0.06, 0.16, 0.20),
            loc=transform_pt_local(cx, cy, cz, sx * 0.11, -0.84, 0.34, rot_z),
            rot=(-0.45, 0, rot_z), mat=mat,
        ))
    # Carved gargoyle head & open lower jaw
    parts.append(add_box(
        f"{name}_head", (0.26, 0.34, 0.24),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.96, 0.20, rot_z),
        rot=(-0.16, 0, rot_z), mat=mat,
    ))
    parts.append(add_box(
        f"{name}_jaw", (0.20, 0.28, 0.10),
        loc=transform_pt_local(cx, cy, cz, 0.0, -0.98, 0.06, rot_z),
        rot=(0.22, 0, rot_z), mat=mat,
    ))
    # Protruding aged bronze rainwater drainage spout pipe
    p0 = transform_pt_local(cx, cy, cz, 0.0, -0.88, 0.14, rot_z)
    p1 = transform_pt_local(cx, cy, cz, 0.0, -1.32, 0.05, rot_z)
    parts.append(add_tube(f"{name}_spout", [(*p0, 0.048), (*p1, 0.038)], segs=8, mat=spout_mat))


# ---------------------------------------------------------------------------
# 3D Architectural Evergreen Climbing Ivy & Tuscan Planter Foundry
# (`vine_bark` + `ivy_leaf_card` + `terracotta_pot`)
# ---------------------------------------------------------------------------

def _add_wall_ivy_spray_card(bm, uv_layer, card_meta, origin, dir_vec, wall_out_vec,
                             width, length, arch_out=0.065, grav_droop=0.055,
                             cup=0.12, mat_index=0, ao_height_t=0.5):
    """Append a curved 2x2 quad botanical alpha-cutout spray card (4 quads = 8 tris)
    clinging organically to an architectural wall with positive outward tilt so it
    never z-fights or pokes tips into masonry."""
    fwd = Vector(dir_vec)
    fwd = Vector((0.0, 0.0, 1.0)) if fwd.length < 1e-6 else fwd.normalized()

    up_h = Vector(wall_out_vec)
    up_h = Vector((0.0, -1.0, 0.0)) if up_h.length < 1e-6 else up_h.normalized()

    right = fwd.cross(up_h)
    if right.length < 1e-5:
        fallback = Vector((1.0, 0.0, 0.0)) if abs(fwd.z) > 0.85 else Vector((0.0, 0.0, 1.0))
        right = fwd.cross(fallback)
    right.normalize()
    card_nrm = right.cross(fwd).normalized()
    if card_nrm.dot(up_h) < 0.0:
        right = -right
        card_nrm = -card_nrm

    orig = Vector(origin)
    half_w = width * 0.5
    grid = [[None, None, None], [None, None, None], [None, None, None]]

    for iu in range(3):
        u = iu * 0.5
        xn = (u - 0.5) * 2.0
        for iv in range(3):
            v = iv * 0.5  # 0.0 = petiole stem attachment, 1.0 = outer leaf tips
            # Outward pillow arch + gentle tip lift away from wall plane (zero z-fight!)
            out_belly = arch_out * length * (math.sin(v * math.pi * 0.78) + 0.22 * v)
            cup_off = cup * half_w * (xn * xn)
            along = v * length * (1.0 - 0.04 * v * v)
            grav = Vector((0.0, 0.0, -grav_droop * length * (v * v)))
            pos = orig + fwd * along + right * (xn * half_w) + card_nrm * (out_belly + cup_off) + grav
            grid[iu][iv] = bm.verts.new(pos)

    target_nrm = (up_h * 0.78 + Vector((0.0, 0.0, 0.46))).normalized()
    for iu in range(2):
        u0, u1 = iu * 0.5, (iu + 1) * 0.5
        for iv in range(2):
            v0, v1 = iv * 0.5, (iv + 1) * 0.5
            try:
                f = bm.faces.new((grid[iu][iv], grid[iu + 1][iv], grid[iu + 1][iv + 1], grid[iu][iv + 1]))
                f.smooth = True
                f.material_index = 0
                f.loops[0][uv_layer].uv = (u0, v0)
                f.loops[1][uv_layer].uv = (u1, v0)
                f.loops[2][uv_layer].uv = (u1, v1)
                f.loops[3][uv_layer].uv = (u0, v1)
                card_meta.append((target_nrm, float(ao_height_t)))
            except ValueError:
                pass


def add_climbing_ivy(
    solid_parts,
    bm_fol,
    card_meta,
    name,
    root_pos,
    wall_normal,
    climb_height=5.0,
    spread_width=2.6,
    n_runners=4,
    cards_per_runner=11,
    leaf_scale=1.0,
    drape_mode=False,
    batter_below_z=None,
    lean_drift=0.0,
    corner_wrap=None,
    lat_bounds=None,
    seed=101,
):
    """Build an asymmetric, sprawling diagonal or cascading evergreen ivy tapestry:
    - Broad horizontal rock-crevice base apron tapering asymmetrically into 1-2 wandering
      diagonal woody `vine_bark` pioneer tendrils (never uniform vertical rectangles!)
    - Optional 90-degree `corner_wrap` and `lat_bounds=(min_lat, max_lat)` corner-wrapping so
      no tendril or leaf card ever floats off the edge of a pier, tower, or bridge!"""
    rng = random.Random(seed)
    uv_layer = bm_fol.loops.layers.uv.verify()

    n_vec = Vector((wall_normal[0], wall_normal[1], 0.0))
    n_vec = Vector((0.0, -1.0, 0.0)) if n_vec.length < 1e-6 else n_vec.normalized()
    up_vec = Vector((0.0, 0.0, 1.0))
    right_vec = up_vec.cross(n_vec).normalized()
    root = Vector(root_pos)

    wrap_lat = None
    wrap_nrm = None
    wrap_along = None
    if corner_wrap is not None:
        wrap_lat = float(corner_wrap[0])
        wn = Vector((corner_wrap[1][0], corner_wrap[1][1], 0.0)).normalized()
        wrap_nrm = wn
        if len(corner_wrap) >= 3:
            wrap_along = Vector((corner_wrap[2][0], corner_wrap[2][1], 0.0)).normalized()
        else:
            wrap_along = (-n_vec).normalized()

    def wall_pt_and_nrm(lat_x, z_val, extra_out=0.036):
        b_shift = 0.0
        if batter_below_z is not None:
            z_hinge, slope_per_m, ledge_out = batter_below_z
            if z_val < z_hinge:
                b_shift = ledge_out + slope_per_m * (z_hinge - z_val)
        tot_out = b_shift + extra_out
        if wrap_lat is not None:
            if (wrap_lat < 0.0 and lat_x < wrap_lat) or (wrap_lat > 0.0 and lat_x > wrap_lat):
                excess = min(1.85, abs(lat_x - wrap_lat))
                corner_p = Vector((root.x, root.y, z_val)) + right_vec * wrap_lat + n_vec * tot_out
                return corner_p + wrap_along * excess + wrap_nrm * extra_out, wrap_nrm
        if lat_bounds is not None:
            lmin, lmax = float(lat_bounds[0]), float(lat_bounds[1])
            if lat_x < lmin:
                excess = min(1.35, lmin - lat_x)
                corner_p = Vector((root.x, root.y, z_val)) + right_vec * lmin + n_vec * tot_out
                return corner_p + (-n_vec) * excess + (-right_vec) * extra_out, (-right_vec)
            if lat_x > lmax:
                excess = min(1.35, lat_x - lmax)
                corner_p = Vector((root.x, root.y, z_val)) + right_vec * lmax + n_vec * tot_out
                return corner_p + (-n_vec) * excess + right_vec * extra_out, right_vec
        return Vector((root.x, root.y, z_val)) + right_vec * lat_x + n_vec * tot_out, n_vec

    # Strongly staggered asymmetric runner heights so silhouette tapers into 1-2 pioneer leaders!
    if drape_mode:
        base_reaches = [0.98, 0.56, 0.78, 0.42, 0.86, 0.50, 0.68]
    else:
        base_reaches = [1.02, 0.44, 0.76, 0.28, 0.60, 0.35, 0.86]
    reach_pool = [base_reaches[i % len(base_reaches)] for i in range(n_runners)]
    rng.shuffle(reach_pool)
    if not drape_mode and n_runners >= 2:
        leader_idx = rng.randrange(n_runners)
        reach_pool[leader_idx] = rng.uniform(0.96, 1.06)

    runner_specs = []
    for r_i in range(n_runners):
        lat_frac = 0.0 if n_runners == 1 else (-1.0 + 2.0 * (r_i / (n_runners - 1)))
        reach_scale = reach_pool[r_i] * rng.uniform(0.92, 1.08)
        apron_flare = 1.38 if (not drape_mode and reach_scale < 0.55) else 1.0
        lat_target = (
            lat_frac * (spread_width * 0.5 * apron_flare) * rng.uniform(0.82, 1.18)
            + lean_drift * (reach_scale ** 0.85) * rng.uniform(0.82, 1.14)
        )
        root_offset = lat_frac * min(0.45, spread_width * 0.16) * rng.uniform(0.5, 1.2)
        fork_t = 0.0 if reach_scale > 0.72 else rng.uniform(0.04, 0.20)
        runner_specs.append((r_i, lat_frac, root_offset, lat_target, reach_scale, fork_t))

    for r_i, lat_frac, root_offset, lat_target, reach_scale, fork_t in runner_specs:
        n_pts = 10
        pts_xyzr = []
        stem_nodes = []
        wob_freq = rng.uniform(3.2, 6.2)
        wob_phase = rng.uniform(0.0, math.pi * 2.0)
        meander_amp = rng.uniform(0.18, 0.36) * (0.6 + 0.5 * reach_scale)

        for k in range(n_pts):
            t = k / (n_pts - 1)
            eff_t = max(0.0, (t - fork_t) / max(0.2, 1.0 - fork_t))
            wob = math.sin(t * wob_freq + wob_phase) * meander_amp * (t ** 0.65)
            lat = root_offset * (1.0 - eff_t * 0.5) + lat_target * (eff_t ** 0.92) + wob

            if drape_mode:
                arch_crest = math.sin(min(1.0, t * 2.2) * math.pi) * 0.15 * (1.0 - 0.4 * abs(lat_frac))
                z_cur = root.z + arch_crest - (t ** 1.15) * climb_height * reach_scale
                r_stem = (0.026 if reach_scale > 0.75 else 0.019) * (1.0 - 0.76 * t)
            else:
                z_cur = root.z + (t ** 0.96) * climb_height * reach_scale
                r_stem = (0.042 if reach_scale > 0.75 else 0.028) * (1.0 - 0.82 * t)

            r_stem = max(0.0055, r_stem)
            wp, loc_nrm = wall_pt_and_nrm(lat, z_cur, extra_out=r_stem * 0.90 + 0.014)
            pts_xyzr.append((wp.x, wp.y, wp.z, r_stem))
            stem_nodes.append((t, lat, z_cur, wp, loc_nrm))

        solid_parts.append(add_tube(
            f"{name}_stem_{r_i}", pts_xyzr, segs=5, mat="vine_bark", cap=True, smooth_deg=65.0
        ))

        # Wandering woody lateral tendrils + delicate pioneer leaf sprigs on taller runners
        n_tendrils = 2 if reach_scale > 0.72 else (1 if reach_scale > 0.45 else 0)
        for td_i in range(n_tendrils):
            node_idx = 4 + td_i * 3
            if node_idx >= len(stem_nodes):
                continue
            fk_t, fk_lat, fk_z, fk_wp, _ = stem_nodes[node_idx]
            sub_side = (1.0 if lean_drift >= 0 else -1.0) if td_i == 1 else (1.0 if (r_i + td_i) % 2 == 0 else -1.0)
            if abs(lat_frac) > 0.35 and td_i == 0:
                sub_side = 1.0 if lat_frac >= 0 else -1.0
            sub_lat_end = fk_lat + sub_side * rng.uniform(0.52, 1.15)
            sub_dz = (-1.0 if drape_mode else 1.0) * climb_height * reach_scale * rng.uniform(0.18, 0.32)
            sub_mid, n_mid = wall_pt_and_nrm((fk_lat + sub_lat_end) * 0.52 + rng.uniform(-0.12, 0.12), fk_z + sub_dz * 0.54, extra_out=0.020)
            sub_end, n_end = wall_pt_and_nrm(sub_lat_end, fk_z + sub_dz, extra_out=0.015)
            solid_parts.append(add_tube(
                f"{name}_sub_{r_i}_{td_i}",
                [
                    (fk_wp.x, fk_wp.y, fk_wp.z, 0.014),
                    (sub_mid.x, sub_mid.y, sub_mid.z, 0.009),
                    (sub_end.x, sub_end.y, sub_end.z, 0.005),
                ],
                segs=4, mat="vine_bark", cap=True, smooth_deg=60.0,
            ))
            for sk, (sp_pt, sp_nrm) in enumerate(((fk_wp.lerp(sub_mid, 0.55), n_mid), (sub_mid, n_mid), (sub_end, n_end))):
                sp_right = up_vec.cross(sp_nrm).normalized()
                s_dir = (
                    sp_right * (sub_side * rng.uniform(0.55, 1.05))
                    + up_vec * ((-0.55 if drape_mode else 0.52) + rng.uniform(-0.28, 0.28))
                    + sp_nrm * rng.uniform(0.22, 0.38)
                ).normalized()
                w_out = Matrix.Rotation(rng.uniform(-0.42, 0.42), 3, s_dir) @ (sp_nrm * 0.86 + up_vec * 0.32).normalized()
                c_len = rng.uniform(0.28, 0.42) * leaf_scale * (1.0 - 0.18 * sk)
                _add_wall_ivy_spray_card(
                    bm_fol, uv_layer, card_meta,
                    sp_pt + sp_nrm * rng.uniform(0.026, 0.058),
                    s_dir, w_out,
                    width=c_len * rng.uniform(0.94, 1.10), length=c_len,
                    arch_out=0.068, grav_droop=0.075 if drape_mode else 0.045,
                    ao_height_t=min(1.0, 0.70 + 0.28 * (sk / 2.0)),
                )

        eff_cards = max(4, int(round(cards_per_runner * (0.52 + 0.52 * min(1.05, reach_scale)))))
        for c_i in range(eff_cards):
            u_raw = (c_i + rng.uniform(0.10, 0.88)) / eff_cards
            ct = u_raw if drape_mode else (u_raw ** 1.38)
            ct = max(0.02, min(0.98, ct))
            seg_f = ct * (len(stem_nodes) - 1)
            i0 = min(len(stem_nodes) - 2, int(seg_f))
            frac = seg_f - i0
            p0 = stem_nodes[i0][3]
            p1 = stem_nodes[i0 + 1][3]
            loc_nrm = stem_nodes[i0][4]
            loc_right = up_vec.cross(loc_nrm).normalized()
            base_p = p0.lerp(p1, frac)
            tang = (p1 - p0)
            tang = (-up_vec if drape_mode else up_vec) if tang.length < 1e-5 else tang.normalized()

            side_alt = 1.0 if (c_i % 2 == 0) else -1.0
            lat_jitter = (0.16 if drape_mode else 0.28 * leaf_scale) * (1.22 - 0.68 * ct)
            orig = (
                base_p
                + loc_right * (side_alt * rng.uniform(0.02, max(0.05, lat_jitter)))
                + loc_nrm * rng.uniform(0.032, 0.095 * min(1.35, leaf_scale))
            )

            yaw_jitter = rng.uniform(-1.05, 1.05)
            tang_rot = Matrix.Rotation(yaw_jitter * (0.85 - 0.35 * ct), 3, loc_nrm) @ tang
            if drape_mode:
                dir_v = (
                    tang_rot * rng.uniform(0.60, 0.95)
                    + loc_right * (side_alt * rng.uniform(0.20, 0.65))
                    + loc_nrm * rng.uniform(0.22, 0.42)
                    + Vector((0.0, 0.0, rng.uniform(-0.32, -0.04)))
                ).normalized()
                ao_t = 0.36 + 0.62 * (1.0 - ct * 0.50)
            else:
                dir_v = (
                    tang_rot * rng.uniform(0.55, 0.95)
                    + loc_right * (side_alt * rng.uniform(0.22, 0.72))
                    + loc_nrm * rng.uniform(0.22, 0.40)
                    + Vector((0.0, 0.0, rng.uniform(-0.18, 0.26)))
                ).normalized()
                ao_t = min(1.0, max(0.0, 0.08 + 0.92 * ct * min(1.0, reach_scale + 0.15)))

            base_out = (loc_nrm * 0.84 + up_vec * 0.38).normalized()
            w_out = Matrix.Rotation(rng.uniform(-0.42, 0.42), 3, dir_v) @ base_out

            size_taper = (1.16 - 0.58 * (ct ** 0.95)) * leaf_scale
            c_len = rng.uniform(0.42, 0.60) * max(0.28, size_taper)
            c_wid = c_len * rng.uniform(0.95, 1.14)

            _add_wall_ivy_spray_card(
                bm_fol, uv_layer, card_meta,
                orig, dir_v, w_out,
                width=c_wid, length=c_len,
                arch_out=rng.uniform(0.06, 0.095),
                grav_droop=(0.085 if drape_mode else 0.048),
                cup=rng.uniform(0.09, 0.16),
                ao_height_t=ao_t,
            )


def _build_planter_bouquet_obj(name, cx, cy, z_base, scale, seed=501):
    """Build a lush 3D domed Mediterranean bouquet of 11 upright & arching botanical sprig cards
    (`olive_twig_card` + `ivy_leaf_card` + vibrant blooming `geranium_flower_card`) crowning a
    terracotta planter, complete with analytical vertex-color AO and volumetric dome normals via
    `transfer_canopy_normals`."""
    rng = random.Random(seed + 911)
    s = scale
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()

    rim_z = z_base + 0.71 * s
    # 11 lush upright & arching botanical sprigs (4 olive_twig_card + 3 ivy_leaf_card + 4 geranium_flower_card)
    # (mat_idx: 0 = olive_twig_card    [common._gen_olive_twig_card has stem at UV v=1, tip at UV v=0!],
    #           1 = ivy_leaf_card      [stem at UV v=0, tip at UV v=1],
    #           2 = geranium_flower_card [stem at UV v=0, scarlet/coral flower umbels at UV v=1])
    az_off = rng.uniform(0.0, math.pi * 2.0)
    sprig_specs = [
        # Central upright & splaying Mediterranean olive/herb crown leaders ("olive_twig_card")
        (0, 0.02 * s, rng.uniform(0.0, 0.6),          0.18, 0.98, 0.86 * s, 0.78 * s, 0.11, 0.04),
        (0, 0.07 * s, 0.75  + rng.uniform(-0.2, 0.2), 0.54, 0.84, 0.82 * s, 0.74 * s, 0.12, 0.06),
        (0, 0.07 * s, 2.84  + rng.uniform(-0.2, 0.2), 0.56, 0.82, 0.82 * s, 0.74 * s, 0.12, 0.06),
        (0, 0.08 * s, 4.93  + rng.uniform(-0.2, 0.2), 0.55, 0.83, 0.80 * s, 0.72 * s, 0.12, 0.06),
        # Arching full-bodied evergreen ivy sprays rounding out the 3D bouquet dome ("ivy_leaf_card")
        (1, 0.09 * s, 1.80  + rng.uniform(-0.2, 0.2), 0.64, 0.77, 0.68 * s, 0.70 * s, 0.11, 0.07),
        (1, 0.09 * s, 3.89  + rng.uniform(-0.2, 0.2), 0.66, 0.75, 0.68 * s, 0.70 * s, 0.11, 0.07),
        (1, 0.09 * s, 5.98  + rng.uniform(-0.2, 0.2), 0.65, 0.76, 0.68 * s, 0.70 * s, 0.11, 0.07),
        # 4 Vibrant blooming scarlet/coral Tuscan Pelargonium sprays arching outward over the rim ("geranium_flower_card")
        (2, 0.12 * s, az_off + 0.00 + rng.uniform(-0.18, 0.18), 0.72, 0.70, 0.76 * s, 0.74 * s, 0.14, 0.08),
        (2, 0.12 * s, az_off + 1.57 + rng.uniform(-0.18, 0.18), 0.74, 0.68, 0.74 * s, 0.72 * s, 0.14, 0.08),
        (2, 0.12 * s, az_off + 3.14 + rng.uniform(-0.18, 0.18), 0.71, 0.71, 0.76 * s, 0.74 * s, 0.14, 0.08),
        (2, 0.12 * s, az_off + 4.71 + rng.uniform(-0.18, 0.18), 0.73, 0.69, 0.74 * s, 0.72 * s, 0.14, 0.08),
    ]

    for mat_idx, r_off, az, rad_w, up_w, length, width, arch_out, droop in sprig_specs:
        ca, sa = math.cos(az), math.sin(az)
        rad_v = Vector((ca, sa, 0.0))
        orig = Vector((cx, cy, rim_z)) + rad_v * r_off
        fwd = (rad_v * rad_w + Vector((0.0, 0.0, up_w))).normalized()
        up_h = (rad_v * 0.72 + Vector((0.0, 0.0, 0.68))).normalized()
        # Slight organic twist around sprig axis so cards never align on flat planes
        twist = rng.uniform(-0.42, 0.42)
        up_h = (Matrix.Rotation(twist, 3, fwd) @ up_h).normalized()

        right = fwd.cross(up_h)
        if right.length < 1e-5:
            right = fwd.cross(Vector((1.0, 0.0, 0.0)))
        right.normalize()
        card_nrm = right.cross(fwd).normalized()
        if card_nrm.dot(up_h) < 0.0:
            right = -right
            card_nrm = -card_nrm

        half_w = width * 0.5
        grid = [[None, None, None], [None, None, None], [None, None, None]]
        for iu in range(3):
            u = iu * 0.5
            xn = (u - 0.5) * 2.0
            for iv in range(3):
                v = iv * 0.5
                belly = arch_out * length * math.sin(v * math.pi * 0.85)
                cup_off = 0.14 * half_w * (xn * xn)
                along = v * length * (1.0 - 0.05 * v * v)
                grav = Vector((0.0, 0.0, -droop * length * (v * v)))
                pos = orig + fwd * along + right * (xn * half_w) + card_nrm * (belly + cup_off) + grav
                grid[iu][iv] = bm.verts.new(pos)

        for iu in range(2):
            u0, u1 = iu * 0.5, (iu + 1) * 0.5
            for iv in range(2):
                v0, v1 = iv * 0.5, (iv + 1) * 0.5
                if mat_idx == 0:
                    # Flip UV v for `olive_twig_card` so stem base sits in humus soil & leafy crown fans upward!
                    tv0, tv1 = 1.0 - v0, 1.0 - v1
                else:
                    tv0, tv1 = v0, v1
                try:
                    f = bm.faces.new((grid[iu][iv], grid[iu + 1][iv], grid[iu + 1][iv + 1], grid[iu][iv + 1]))
                    f.smooth = True
                    f.material_index = mat_idx
                    f.loops[0][uv_layer].uv = (u0, tv0)
                    f.loops[1][uv_layer].uv = (u1, tv0)
                    f.loops[2][uv_layer].uv = (u1, tv1)
                    f.loops[3][uv_layer].uv = (u0, tv1)
                except ValueError:
                    pass

    mesh = bpy.data.meshes.new(_safe_id(f"{name}_Bouquet"))
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(_safe_id(f"{name}_Bouquet"), mesh)
    link_obj(obj)
    obj.data.materials.append(get_material("olive_twig_card"))
    obj.data.materials.append(get_material("ivy_leaf_card"))
    obj.data.materials.append(get_material("geranium_flower_card"))

    # Analytical botanical AO (rich inner soil-crown depth -> bright sun-kissed outer tips)
    attr = mesh.color_attributes.new(name="AO", type="BYTE_COLOR", domain="CORNER")
    mesh.color_attributes.active_color = attr
    mesh.color_attributes.render_color_index = list(mesh.color_attributes).index(attr)
    uv_act = mesh.uv_layers.active
    n_loops = len(mesh.loops)
    rgba = np.ones((n_loops, 4), dtype=np.float32)
    dome_base_z = rim_z
    dome_top_z = rim_z + 0.80 * s
    for li in range(n_loops):
        vi = mesh.loops[li].vertex_index
        vz = mesh.vertices[vi].co.z
        h_t = max(0.0, min(1.0, (vz - dome_base_z) / max(0.1, dome_top_z - dome_base_z)))
        ao = 0.66 + 0.34 * h_t
        sun = max(0.0, (ao - 0.80) / 0.20)
        rgba[li, 0] = min(1.0, ao + sun * 0.020)
        rgba[li, 1] = min(1.0, ao + sun * 0.015)
        rgba[li, 2] = max(0.0, ao - sun * 0.014)
        rgba[li, 3] = 1.0
    attr.data.foreach_set("color", rgba.ravel())

    transfer_canopy_normals(obj, (cx, cy, z_base + 0.88 * s), blend=0.78)
    return obj


def add_terracotta_planter(
    solid_parts,
    bm_fol,
    card_meta,
    name,
    cx,
    cy,
    z_base,
    scale=1.0,
    amphora_handles=True,
    plinth_h=0.0,
    plinth_buried=0.35,
    plinth_mat="limestone_warm",
    seed=501,
    foliage_list=None,
):
    """Lathed Tuscan Impruneta `terracotta_pot` urn/amphora planter (optionally seated on a
    buried dressed-stone plinth so zero edges float on sloped ground/steps), planted with dark
    humus soil (`oak_dark`), a lush 3D domed bouquet of `olive_twig_card` & `ivy_leaf_card`
    sprigs, and trailing evergreen ivy tendrils."""
    rng = random.Random(seed)
    s = scale

    if plinth_h > 0.0 or plinth_buried > 0.0:
        tot_p = plinth_h + plinth_buried
        pw = 0.74 * s
        solid_parts.append(add_box(
            f"{name}_plinth", (pw, pw, tot_p),
            loc=(cx, cy, z_base - plinth_h - plinth_buried + tot_p * 0.5),
            mat=plinth_mat,
        ))
        solid_parts.append(add_box(
            f"{name}_plinth_cap", (pw + 0.10 * s, pw + 0.10 * s, 0.09 * s),
            loc=(cx, cy, z_base - 0.045 * s),
            mat=plinth_mat,
        ))

    urn_prof = [
        (0.24 * s, 0.00),
        (0.25 * s, 0.05 * s),
        (0.19 * s, 0.11 * s),
        (0.31 * s, 0.26 * s),
        (0.39 * s, 0.46 * s),
        (0.41 * s, 0.52 * s),
        (0.38 * s, 0.56 * s),
        (0.33 * s, 0.67 * s),
        (0.39 * s, 0.73 * s),
        (0.39 * s, 0.78 * s),
        (0.32 * s, 0.78 * s),
        (0.30 * s, 0.68 * s),
    ]
    urn = add_lathe(f"{name}_urn", urn_prof, segs=14, loc=(cx, cy, z_base),
                    mat="terracotta_pot", smooth_deg=42.0, cap_bottom=True, cap_top=False)
    uv_cylindrical(urn, scale_u=0.95, scale_v=0.95, radial_r=0.36 * s)
    solid_parts.append(urn)

    # Mounded dark organic potting humus ("oak_dark") + woody central shrub stems
    soil_prof = [
        (0.315 * s, 0.68 * s),
        (0.310 * s, 0.725 * s),
        (0.190 * s, 0.748 * s),
        (0.0,       0.758 * s),
    ]
    solid_parts.append(add_lathe(
        f"{name}_soil", soil_prof, segs=12,
        loc=(cx, cy, z_base), mat="oak_dark", smooth_deg=55.0, cap_bottom=False,
    ))
    for st_i in range(3):
        st_a = st_i * (2.0 * math.pi / 3.0) + rng.uniform(-0.3, 0.3)
        ca_s, sa_s = math.cos(st_a), math.sin(st_a)
        solid_parts.append(add_tube(
            f"{name}_shrubstem_{st_i}",
            [
                (cx + ca_s * 0.03 * s, cy + sa_s * 0.03 * s, z_base + 0.73 * s, 0.016 * s),
                (cx + ca_s * 0.09 * s, cy + sa_s * 0.09 * s, z_base + 0.86 * s, 0.011 * s),
                (cx + ca_s * 0.14 * s, cy + sa_s * 0.14 * s, z_base + 0.99 * s, 0.006 * s),
            ],
            segs=4, mat="olive_bark",
        ))

    h_rot = rng.uniform(0.0, math.pi)
    if amphora_handles:
        for side in (-1.0, 1.0):
            ha = h_rot + (0.0 if side > 0 else math.pi)
            ca, sa = math.cos(ha), math.sin(ha)
            hp = [
                (cx + ca * 0.37 * s, cy + sa * 0.37 * s, z_base + 0.46 * s, 0.032 * s),
                (cx + ca * 0.49 * s, cy + sa * 0.49 * s, z_base + 0.58 * s, 0.028 * s),
                (cx + ca * 0.35 * s, cy + sa * 0.35 * s, z_base + 0.69 * s, 0.026 * s),
            ]
            solid_parts.append(add_tube(f"{name}_hdl_{side:+.0f}", hp, segs=5, mat="terracotta_pot", smooth_deg=50.0))

    if foliage_list is not None:
        foliage_list.append(_build_planter_bouquet_obj(name, cx, cy, z_base, scale=s, seed=seed))

    if bm_fol is not None:
        uv_layer = bm_fol.loops.layers.uv.verify()
        rim_z = z_base + 0.74 * s
        for i in range(10):
            ring_r = (0.06 if i < 4 else 0.18) * s
            elev_z = (0.72 if i < 4 else 0.34)
            ang = rng.uniform(0.0, 0.35) + (2.0 * math.pi * (i if i < 4 else i - 4) / (4.0 if i < 4 else 6.0))
            ca, sa = math.cos(ang), math.sin(ang)
            rad_v = Vector((ca, sa, 0.0))
            orig = Vector((cx, cy, rim_z)) + rad_v * ring_r + Vector((0.0, 0.0, (0.05 if i < 4 else 0.015) * s))
            dir_v = (rad_v * (0.58 if i < 4 else 0.88) + Vector((0.0, 0.0, elev_z))).normalized()
            w_out = (rad_v * 0.52 + Vector((0.0, 0.0, 0.85))).normalized()
            c_len = rng.uniform(0.38, 0.50) * s
            _add_wall_ivy_spray_card(
                bm_fol, uv_layer, card_meta,
                orig, dir_v, w_out,
                width=c_len * 1.06, length=c_len,
                arch_out=0.08, grav_droop=0.08, cup=0.14,
                ao_height_t=rng.uniform(0.72, 0.99),
            )
        for j in range(6):
            ang = h_rot + 0.32 + j * (2.0 * math.pi / 6.0) + rng.uniform(-0.18, 0.18)
            ca, sa = math.cos(ang), math.sin(ang)
            rad_v = Vector((ca, sa, 0.0))
            p_rim = Vector((cx, cy, z_base + 0.77 * s)) + rad_v * (0.37 * s)
            if j % 2 == 0:
                p_mid = Vector((cx, cy, z_base + 0.52 * s)) + rad_v * (0.45 * s)
                p_tip = Vector((cx, cy, z_base + 0.26 * s)) + rad_v * (0.42 * s)
                solid_parts.append(add_tube(
                    f"{name}_trail_{j}",
                    [(p_rim.x, p_rim.y, p_rim.z, 0.012 * s), (p_mid.x, p_mid.y, p_mid.z, 0.008 * s), (p_tip.x, p_tip.y, p_tip.z, 0.005 * s)],
                    segs=4, mat="vine_bark",
                ))
            dir_v = (rad_v * 0.52 + Vector((0.0, 0.0, -0.85))).normalized()
            w_out = (rad_v * 0.90 + Vector((0.0, 0.0, 0.30))).normalized()
            c_len = rng.uniform(0.38, 0.54) * s
            _add_wall_ivy_spray_card(
                bm_fol, uv_layer, card_meta,
                p_rim + rad_v * (0.04 * s), dir_v, w_out,
                width=c_len * 0.98, length=c_len,
                arch_out=0.07, grav_droop=0.10, cup=0.12,
                ao_height_t=rng.uniform(0.55, 0.86),
            )


def add_oak_barrel(parts, name, cx, cy, z_base, scale=1.0, mat_wood="oak_wood", mat_hoop="wrought_iron"):
    """Aged Tuscan winery oak barrel with swelled stave belly & 4 forged wrought-iron hoops."""
    s = scale
    h = 0.88 * s
    b_prof = [
        (0.26 * s, 0.00),
        (0.31 * s, 0.18 * s),
        (0.34 * s, 0.44 * s),
        (0.31 * s, 0.70 * s),
        (0.26 * s, h),
        (0.23 * s, h - 0.03 * s),
    ]
    barrel = add_lathe(f"{name}_staves", b_prof, segs=12, loc=(cx, cy, z_base), mat=mat_wood, smooth_deg=38.0)
    uv_cylindrical(barrel, scale_u=0.85, scale_v=0.85, radial_r=0.32 * s)
    parts.append(barrel)
    for idx, (hz, hr) in enumerate(((0.08, 0.282), (0.28, 0.326), (0.60, 0.326), (0.80, 0.282))):
        parts.append(add_cylinder(
            f"{name}_hoop_{idx}", hr * s, hr * s, 0.032 * s, segs=12,
            loc=(cx, cy, z_base + hz * s), mat=mat_hoop,
        ))


def finalize_ivy_foliage_obj(name, bm_fol, card_meta):
    """Convert architectural climbing/planter ivy BMesh into a separate `*_IvyFoliage` mesh
    using `ivy_leaf_card` (dark glossy Hedera helix evergreen spray), analytical vertex-color
    `AO` (0.58 in thick lower clusters -> 1.0 at outer sunlit shoots), and dome-blended normals."""
    if len(bm_fol.faces) == 0:
        bm_fol.free()
        return None

    mesh = bpy.data.meshes.new(name)
    bm_fol.to_mesh(mesh)
    bm_fol.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj)
    obj.data.materials.append(get_material("ivy_leaf_card"))

    attr = mesh.color_attributes.new(name="AO", type="BYTE_COLOR", domain="CORNER")
    mesh.color_attributes.active_color = attr
    mesh.color_attributes.render_color_index = list(mesh.color_attributes).index(attr)

    uv_layer = mesh.uv_layers.active
    n_loops = len(mesh.loops)
    rgba = np.ones((n_loops, 4), dtype=np.float32)

    blend = 0.76
    loop_normals = [(0.0, 0.0, 1.0)] * n_loops

    for p_idx, poly in enumerate(mesh.polygons):
        fn = poly.normal
        if p_idx < len(card_meta):
            target_nrm, h_t = card_meta[p_idx]
        else:
            target_nrm, h_t = Vector((0.0, -0.8, 0.6)).normalized(), 0.5

        fn_aligned = fn if fn.dot(target_nrm) >= -0.15 else -fn
        blended_n = (fn_aligned * (1.0 - blend) + target_nrm * blend)
        blended_n = Vector((0.0, 0.0, 1.0)) if blended_n.length < 1e-5 else blended_n.normalized()
        bn_tuple = (blended_n.x, blended_n.y, blended_n.z)

        for li in poly.loop_indices:
            loop_normals[li] = bn_tuple
            uv_v = uv_layer.data[li].uv[1] if uv_layer is not None else 0.5
            # Analytical AO: 0.58 near thick lower/inner clusters -> 1.00 at outer sunlit shoots
            t_shoot = min(1.0, max(0.0, 0.56 * h_t + 0.44 * uv_v))
            ao = 0.58 + 0.42 * t_shoot
            sun_amt = max(0.0, (ao - 0.78) / 0.22)
            rgba[li, 0] = min(1.0, ao + sun_amt * 0.018)
            rgba[li, 1] = min(1.0, ao + sun_amt * 0.014)
            rgba[li, 2] = max(0.0, ao - sun_amt * 0.014)
            rgba[li, 3] = 1.0

    attr.data.foreach_set("color", rgba.ravel())
    mesh.normals_split_custom_set(loop_normals)
    return obj


# ===========================================================================
# 1. CASTLE (Neuschwanstein / Loire Romantic Cliffside Castle)
# ===========================================================================

def build_castle():
    reset_scene()
    parts = []
    castle_extra_foliage = []
    meta = {"flagpole_tops_blender": {}, "flagpole_tops_threejs": {}}

    m_wall = "limestone_castle"
    m_warm = "limestone_warm"
    m_dark = "stone_dark"
    m_slate = "slate_roof"
    m_wood = "oak_wood"
    m_wdark = "oak_dark"
    m_iron = "wrought_iron"
    m_bronze = "antique_bronze"
    m_gold = "gold_trim"
    m_stucco = "tuscan_stucco"

    # 1. Deep battered cliffside stone foundation skirt (z = -7.0 to z = 0.0)
    # Build battered 8-sided irregular rocky masonry bastion skirt so it never floats on steep cliffs
    bm = bmesh.new()
    top_poly = [
        (-16.0, -10.8), (16.0, -10.8), (16.4, -4.5), (15.6, 10.6),
        (5.0, 11.4), (-14.5, 11.0), (-16.2, 2.0), (-16.0, -10.8)
    ][:-1]
    v_top = [bm.verts.new((x, y, 0.15)) for x, y in top_poly]
    v_mid = [bm.verts.new((x * 1.07, y * 1.08, -3.2)) for x, y in top_poly]
    v_bot = [bm.verts.new((x * 1.18, y * 1.20, -7.0)) for x, y in top_poly]
    n = len(top_poly)
    for i in range(n):
        ni = (i + 1) % n
        bm.faces.new((v_top[i], v_mid[i], v_mid[ni], v_top[ni]))
        bm.faces.new((v_mid[i], v_bot[i], v_bot[ni], v_mid[ni]))
    bm.faces.new(v_top)
    bm.faces.new(list(reversed(v_bot)))
    found = make_mesh_obj("Castle_Foundation", bm, m_dark, smooth_angle_deg=20.0)
    parts.append(found)

    # Molded limestone water-table plinth terrace pad (z = 0.0 to 0.55)
    parts.append(add_box("Courtyard_Pad", (31.6, 21.6, 0.65), loc=(0.0, 0.0, 0.22), mat=m_wall, bevel=0.08))

    # 2. Outer Terraced Curtain Walls with Buttresses & Crenellations
    wall_h = 6.8
    wall_t = 1.45
    # South curtain wall left & right of Gatehouse (gatehouse occupies x = -3.8..+3.8)
    parts.append(add_box("Wall_S_L", (11.8, wall_t, wall_h), loc=(-9.7, -10.0, wall_h * 0.5), mat=m_wall, bevel=0.05))
    parts.append(add_box("Wall_S_R", (11.8, wall_t, wall_h), loc=(9.7, -10.0, wall_h * 0.5), mat=m_wall, bevel=0.05))
    # East, West, North curtain walls
    parts.append(add_box("Wall_W", (wall_t, 20.6, wall_h + 0.8), loc=(-15.0, 0.0, (wall_h + 0.8) * 0.5), mat=m_wall, bevel=0.05))
    parts.append(add_box("Wall_E", (wall_t, 20.6, wall_h + 0.4), loc=(15.0, 0.0, (wall_h + 0.4) * 0.5), mat=m_wall, bevel=0.05))
    parts.append(add_box("Wall_N", (30.8, wall_t + 0.2, wall_h + 1.4), loc=(0.0, 10.0, (wall_h + 1.4) * 0.5), mat=m_wall, bevel=0.05))

    # Horizontal stringcourses on outer curtain walls
    for y_s, w_s, z_s in [(-10.0, 31.2, 6.65), (10.0, 31.2, 8.05)]:
        parts.append(add_box(f"Curtain_Cornice_{y_s}", (w_s, wall_t + 0.48, 0.28), loc=(0.0, y_s, z_s), mat=m_warm, bevel=0.04))
    for x_s, z_s in [(-15.0, 7.45), (15.0, 7.05)]:
        parts.append(add_box(f"Curtain_Cornice_X_{x_s}", (wall_t + 0.48, 21.0, 0.28), loc=(x_s, 0.0, z_s), mat=m_warm, bevel=0.04))

    # Crenellated battlements along all curtain wall tops
    add_crenellations(parts, "Cren_SL", (-14.5, -10.45), (-4.2, -10.45), wall_h, merlon_w=0.95, gap_w=0.55, merlon_h=0.95, thickness=0.55, mat=m_wall)
    add_crenellations(parts, "Cren_SR", (4.2, -10.45), (14.5, -10.45), wall_h, merlon_w=0.95, gap_w=0.55, merlon_h=0.95, thickness=0.55, mat=m_wall)
    add_crenellations(parts, "Cren_W", (-15.45, -9.5), (-15.45, 9.5), wall_h + 0.8, merlon_w=0.95, gap_w=0.60, merlon_h=0.95, thickness=0.55, mat=m_wall)
    add_crenellations(parts, "Cren_E", (15.45, -9.5), (15.45, 9.5), wall_h + 0.4, merlon_w=0.95, gap_w=0.60, merlon_h=0.95, thickness=0.55, mat=m_wall)
    add_crenellations(parts, "Cren_N", (-14.5, 10.45), (14.5, 10.45), wall_h + 1.4, merlon_w=1.05, gap_w=0.60, merlon_h=1.0, thickness=0.58, mat=m_wall)

    # Sloped stone buttresses along curtain walls
    for bx in (-12.5, -8.2, 8.2, 12.5):
        parts.append(add_box(f"But_S_{bx}", (0.85, 0.95, 5.8), loc=(bx, -10.95, 2.9), mat=m_warm, bevel=0.04))
        parts.append(add_box(f"But_S_cap_{bx}", (0.95, 1.05, 0.45), loc=(bx, -10.85, 5.95), rot=(0.35, 0, 0), mat=m_wall, bevel=0.03))
    for by in (-6.0, 0.0, 6.0):
        for sx in (-1, 1):
            parts.append(add_box(f"But_Side_{sx}_{by}", (0.95, 0.90, 6.2), loc=(sx * 15.9, by, 3.1), mat=m_warm, bevel=0.04))
    # Rear North curtain wall buttresses & rusticated outer bastion corner quoins
    for bx in (-8.5, -1.0, 6.5):
        parts.append(add_box(f"But_N_{bx}", (0.92, 0.95, 7.2), loc=(bx, 11.0, 3.6), mat=m_warm, bevel=0.04))
        parts.append(add_box(f"But_N_cap_{bx}", (1.02, 1.05, 0.45), loc=(bx, 10.9, 7.35), rot=(-0.35, 0, 0), mat=m_wall))
    for sx in (-1, 1):
        add_quoins(parts, f"Curtain_QN_{sx}", sx * 15.72, 10.80, 0.35, wall_h + 1.15, sx, 1, 0.68, 0.38, 0.52, mat=m_warm)

    # Curtain wall narrow defensive embrasures (recessed leaded panes + 3D wrought-iron grilles!)
    for ex in (-10.35, -6.10, 6.10, 10.35):
        add_embrasure_window(parts, f"CW_Emb_S_{ex}", ex, -10.72, 3.95, w=0.38, h=1.18, rot_z=0.0, frame_mat=m_warm)
    for ey in (-3.0, 3.0):
        add_embrasure_window(parts, f"CW_Emb_W_{ey}", -15.72, ey, 4.35, w=0.38, h=1.22, rot_z=-math.pi * 0.5, frame_mat=m_warm)
        add_embrasure_window(parts, f"CW_Emb_E_{ey}", 15.72, ey, 4.25, w=0.38, h=1.22, rot_z=math.pi * 0.5, frame_mat=m_warm)
    for ex in (-11.6, -4.8, 2.8, 10.4):
        add_embrasure_window(parts, f"CW_Emb_N_{ex}", ex, 10.80, 4.85, w=0.40, h=1.28, rot_z=math.pi, frame_mat=m_warm)

    # Corner Bartizans cantilevered on SE and SW curtain corners
    for sx, tag in [(-1, "SW"), (1, "SE")]:
        bx, by, bz = sx * 15.2, -10.2, 4.6
        b_prof = [(0.15, 0.0), (0.65, 0.7), (1.28, 1.55), (1.42, 1.85), (1.35, 4.55), (1.52, 4.78)]
        parts.append(add_lathe(f"Bartizan_{tag}", b_prof, segs=12, loc=(bx, by, bz), mat=m_wall, smooth_deg=28.0))
        add_conical_spire(parts, f"Bartizan_Roof_{tag}", 1.68, 3.6, segs=12, loc=(bx, by, bz + 4.75), mat=m_slate)
        add_spire_finial(parts, f"Bartizan_Fin_{tag}", bx, by, bz + 8.35, height=1.15, metal_mat=m_bronze)
        # Recessed 3D stone-framed bartizan watch embrasure
        wa_b = -math.pi * 0.5 + sx * 0.72
        add_embrasure_window(
            parts, f"Bartizan_Win_{tag}",
            bx + math.cos(wa_b) * 1.36, by + math.sin(wa_b) * 1.36, bz + 3.25,
            w=0.34, h=0.82, rot_z=wa_b + math.pi * 0.5, frame_mat=m_warm,
        )

    # 3. Monumental Arched Gatehouse facing -Y with Open Arch, Portcullis & Cobbled Forecourt Apron
    gh_y = -10.2
    parts.append(add_arch_block(
        "Gatehouse_Arch", width=5.6, depth=3.4, height=9.2,
        arch_w=3.4, arch_h=4.6, segs=16, pointed=True,
        loc=(0.0, gh_y, 0.0), mat=m_wall, bevel=0.05,
    ))
    parts.append(add_box("Gatehouse_Brow", (6.2, 4.1, 0.45), loc=(0.0, gh_y, 9.2), mat=m_warm, bevel=0.04))
    add_crenellations(parts, "Gatehouse_Cren", (-2.6, gh_y - 1.85), (2.6, gh_y - 1.85), 9.4, merlon_w=0.78, gap_w=0.42, merlon_h=0.90, thickness=0.52, mat=m_wall)
    # Pitched slate Gatehouse watch-chamber roof behind front battlements + weathered-lead ridge-roll flashing!
    add_gable_wall(parts, "Gatehouse_Gable_E", 2.75, 0.55, 1.50, loc=(2.45, gh_y + 0.28, 9.22), rot_z=math.pi * 0.5, mat=m_wall)
    add_gable_wall(parts, "Gatehouse_Gable_W", 2.75, 0.55, 1.50, loc=(-2.45, gh_y + 0.28, 9.22), rot_z=math.pi * 0.5, mat=m_wall)
    add_gable_roof(
        parts, "Gatehouse_Roof", span_x=2.75, length_y=5.30, ridge_h=1.55,
        overhang_x=0.28, overhang_y=0.25, thickness=0.18,
        loc=(0.0, gh_y + 0.28, 9.22), rot_z=math.pi * 0.5,
        mat=m_slate, ridge_mat="weathered_lead",
    )
    add_lead_ridge_roll(
        parts, "Gatehouse_LeadRidge",
        (-2.85, gh_y + 0.28, 9.22 + 1.55 + 0.14),
        ( 2.85, gh_y + 0.28, 9.22 + 1.55 + 0.14),
        radius=0.105, collar_spacing=0.95, apron_w=0.26, slope_drop=0.13, mat="weathered_lead",
    )
    # Recessed gothic arched window above gate arch (with 3D wrought-iron casement mullions!)
    add_gothic_window(parts, "Gate_Win", 0.0, gh_y - 1.70, 5.65, w=1.08, h=2.15, depth=0.42, rot_z=0.0, frame_mat=m_warm, glass_mat="window_warm_glow", pointed=True, mullion=True)

    # Carved Limestone & Gilded Royal Coat-of-Arms Heraldic Crest Relief Above Gatehouse Arch Keystone!
    sh_y = gh_y - 1.74
    sh_z = 4.98
    # Moulded stone escutcheon tablet backing & pointed heater-shield frame
    parts.append(add_box("Gate_CrestPlaque", (1.16, 0.16, 0.78), loc=(0.0, sh_y + 0.04, sh_z), mat=m_warm, bevel=0.03))
    parts.append(add_box("Gate_CrestHood", (1.32, 0.22, 0.12), loc=(0.0, sh_y + 0.01, sh_z + 0.42), mat=m_wall, bevel=0.025))
    bm_sh = bmesh.new()
    sh_prof = [
        (-0.38,  0.31), ( 0.38,  0.31), ( 0.38,  0.02),
        ( 0.28, -0.18), ( 0.00, -0.34), (-0.28, -0.18), (-0.38,  0.02),
    ]
    vf = [bm_sh.verts.new((px, sh_y - 0.08, sh_z + pz)) for px, pz in sh_prof]
    vb = [bm_sh.verts.new((px * 1.06, sh_y + 0.04, sh_z + pz * 1.06)) for px, pz in sh_prof]
    for k in range(len(sh_prof)):
        nk = (k + 1) % len(sh_prof)
        bm_sh.faces.new((vb[k], vb[nk], vf[nk], vf[k]))
    bm_sh.faces.new(vf)
    bm_sh.faces.new(list(reversed(vb)))
    parts.append(make_mesh_obj("Gate_HeraldicShield", bm_sh, m_wall, smooth_angle_deg=26.0))
    # Raised gold_trim quartered cross, fleur-de-lis charges & 3-point royal coronet crest
    parts.append(add_box("Gate_CrestCrossV", (0.075, 0.06, 0.56), loc=(0.0, sh_y - 0.095, sh_z - 0.01), mat=m_gold, bevel=0.012))
    parts.append(add_box("Gate_CrestCrossH", (0.64, 0.06, 0.075), loc=(0.0, sh_y - 0.095, sh_z + 0.03), mat=m_gold, bevel=0.012))
    for qx, qz in ((-0.17, 0.16), (0.17, 0.16), (-0.15, -0.11), (0.15, -0.11)):
        parts.append(add_box(f"Gate_Fleur_{qx}_{qz}", (0.09, 0.055, 0.11), loc=(qx, sh_y - 0.095, sh_z + qz), rot=(0, math.pi * 0.25, 0), mat=m_gold, bevel=0.01))
    parts.append(add_box("Gate_CrownBand", (0.46, 0.10, 0.07), loc=(0.0, sh_y - 0.07, sh_z + 0.34), mat=m_gold, bevel=0.015))
    for cx_p in (-0.17, 0.0, 0.17):
        parts.append(add_cylinder(f"Gate_CrownSpire_{cx_p}", 0.045, 0.01, 0.11, segs=6, loc=(cx_p, sh_y - 0.07, sh_z + 0.41), mat=m_gold))
    # Carved stone ribbon banderole scroll under shield point
    parts.append(add_tube("Gate_Banderole", [
        (-0.52, sh_y - 0.04, sh_z - 0.30, 0.042),
        (-0.26, sh_y - 0.07, sh_z - 0.38, 0.046),
        ( 0.00, sh_y - 0.08, sh_z - 0.40, 0.048),
        ( 0.26, sh_y - 0.07, sh_z - 0.38, 0.046),
        ( 0.52, sh_y - 0.04, sh_z - 0.30, 0.042),
    ], segs=6, mat=m_warm, smooth_deg=40.0))
    # Twin flanking gatehouse semi-octagonal turrets
    for sx in (-1, 1):
        tx = sx * 3.55
        ty = gh_y - 0.55
        parts.append(add_cylinder(f"GateTurret_{sx}", 1.48, 1.42, 11.4, segs=8, loc=(tx, ty, 5.7), mat=m_wall, bevel=0.04, smooth_deg=20.0))
        add_machicolation_ring(parts, f"GateMach_{sx}", tx, ty, 10.6, 1.42, 1.72, h_corbel=0.75, h_parapet=0.85, segs=8, num_corbels=8, mat=m_wall, merlons=False)
        add_conical_spire(parts, f"GateSpire_{sx}", 1.85, 4.4, segs=8, loc=(tx, ty, 12.15), mat=m_slate)
        # Weathered-lead hip batten rolls along the 8 arrises of each Gatehouse octagonal slate spire
        for hi in range(8):
            ha = 2.0 * math.pi * hi / 8.0
            ca_h, sa_h = math.cos(ha), math.sin(ha)
            r_pts = []
            for rj in range(5):
                rt = rj / 4.0
                rr = 1.85 * ((1.0 - rt) ** 1.42) + 0.025
                rz = 12.15 + 4.35 * rt
                r_pts.append((tx + ca_h * rr, ty + sa_h * rr, rz, 0.030 * (1.0 - 0.45 * rt)))
            parts.append(add_tube(f"GateSpire_LeadRib_{sx}_{hi}", r_pts, segs=5, mat="weathered_lead", smooth_deg=45.0))
        add_spire_finial(parts, f"GateFin_{sx}", tx, ty, 16.50, height=1.45, metal_mat=m_bronze)
        # Recessed stone-framed embrasures with 3D wrought-iron bars on gatehouse turrets
        for sz in (3.8, 7.6):
            add_embrasure_window(parts, f"GateSlit_{sx}_{sz}", tx, ty - 1.44, sz, w=0.30, h=1.02, rot_z=0.0, frame_mat=m_warm)

    # Raised wooden & wrought-iron portcullis grate inside the open gate arch!
    port_y = gh_y - 0.75
    for px in (-1.35, -0.90, -0.45, 0.0, 0.45, 0.90, 1.35):
        parts.append(add_box(f"Port_V_{px}", (0.09, 0.10, 2.65), loc=(px, port_y, 3.45), mat=m_iron))
    for pz in (2.35, 2.95, 3.55, 4.15):
        parts.append(add_box(f"Port_H_{pz}", (3.25, 0.12, 0.10), loc=(0.0, port_y, pz), mat=m_wdark))
    for sx in (-1, 1):
        parts.append(add_box(f"GateLeaf_{sx}", (0.16, 1.65, 3.7), loc=(sx * 1.56, gh_y + 0.75, 1.85), rot=(0, 0, sx * 0.14), mat=m_wdark, bevel=0.02))

    # Integrated Weathered Dressed-Stone & Cobbled Castle Forecourt Apron + Deep Cliff-Retaining Bastion
    # Spans x ~ -8.5..+8.5, y ~ -11.0..-21.0, z_deck ~ +0.10 down to -0.35, with massive battered
    # medieval cliff-retaining masonry bastion ("limestone_castle") extending down to z_skirt_bot = -4.8!
    def forecourt_z(y_val):
        if y_val >= -14.0:
            return 0.10
        t = min(1.0, (-14.0 - y_val) / 7.0)
        return 0.10 - 0.45 * (t ** 1.12)  # +0.10 at y=-14.0 -> -0.35 at y=-21.0

    fc_ys = [-10.9, -13.6, -16.0, -18.2, -19.7, -21.0]
    fc_hxs = [8.45, 8.50, 8.50, 8.40, 7.20, 5.75]
    z_skirt_bot = -4.8

    def forecourt_hx(y_val):
        if y_val >= fc_ys[0]:
            return fc_hxs[0]
        if y_val <= fc_ys[-1]:
            return fc_hxs[-1]
        for k in range(len(fc_ys) - 1):
            y0, y1 = fc_ys[k], fc_ys[k + 1]
            if y1 <= y_val <= y0:
                u = (y0 - y_val) / max(1e-5, y0 - y1)
                return fc_hxs[k] + u * (fc_hxs[k + 1] - fc_hxs[k])
        return fc_hxs[-1]

    def forecourt_surface_z(x_val, y_val):
        zd = forecourt_z(y_val)
        hx = max(1.0, forecourt_hx(y_val))
        ax = abs(x_val) / hx
        if ax <= 0.42:
            return zd + 0.03 - (0.015 / 0.42) * ax
        return zd + 0.015 - (0.035 / 0.58) * min(1.0, (ax - 0.42))

    # 1) Top cobbled walking deck ("stone_dark")
    bm_fc = bmesh.new()
    fc_rows = []
    for y_r, hx_r in zip(fc_ys, fc_hxs):
        zd = forecourt_z(y_r)
        # Slight central drainage camber (+0.03m crown along x=0)
        row_v = [
            bm_fc.verts.new((-hx_r, y_r, zd - 0.02)),
            bm_fc.verts.new((-hx_r * 0.42, y_r, zd + 0.015)),
            bm_fc.verts.new((0.0, y_r, zd + 0.03)),
            bm_fc.verts.new((hx_r * 0.42, y_r, zd + 0.015)),
            bm_fc.verts.new((hx_r, y_r, zd - 0.02)),
        ]
        fc_rows.append(row_v)
    for r_i in range(len(fc_rows) - 1):
        for c_i in range(4):
            bm_fc.faces.new((
                fc_rows[r_i][c_i], fc_rows[r_i + 1][c_i],
                fc_rows[r_i + 1][c_i + 1], fc_rows[r_i][c_i + 1],
            ))
    ret_deck = bmesh.ops.extrude_face_region(bm_fc, geom=bm_fc.faces[:])
    deck_bot_v = [g for g in ret_deck["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm_fc, vec=(0.0, 0.0, -0.14), verts=deck_bot_v)
    bmesh.ops.recalc_face_normals(bm_fc, faces=bm_fc.faces[:])
    parts.append(make_mesh_obj("Castle_Forecourt_CobbleApron", bm_fc, m_dark, smooth_angle_deg=26.0))

    # 2) Massive battered medieval cliff-retaining masonry bastion ("limestone_castle") down to z = -4.8
    #    Flared outward at z = -4.8 by +0.85m in X and -0.75m in Y so zero shadow gap exists on steep cliff slopes!
    bm_bas = bmesh.new()
    perim_xy = (
        [(-hx_r, y_r) for y_r, hx_r in zip(fc_ys, fc_hxs)]
        + [(-fc_hxs[-1] * 0.42, fc_ys[-1]), (0.0, fc_ys[-1]), (fc_hxs[-1] * 0.42, fc_ys[-1])]
        + [(hx_r, y_r) for y_r, hx_r in reversed(list(zip(fc_ys, fc_hxs)))]
        + [(fc_hxs[0] * 0.42, fc_ys[0]), (0.0, fc_ys[0]), (-fc_hxs[0] * 0.42, fc_ys[0])]
    )
    bas_top, bas_mid, bas_bot = [], [], []
    for px, py in perim_xy:
        zt = forecourt_surface_z(px, py) - 0.04
        # Full +/-0.85m X flare across flanks & corners, smooth linear interpolation across center
        flare_x = 0.85 * max(-1.0, min(1.0, px / 5.75))
        # Full -0.75m Y flare across front & mid-flanks, tapering cleanly to 0 at y=-10.9 curtain wall junction
        flare_y = -0.75 * max(0.0, min(1.0, (-10.9 - py) / 4.2))
        zm = 0.5 * (zt + z_skirt_bot)
        bas_top.append(bm_bas.verts.new((px, py, zt)))
        bas_mid.append(bm_bas.verts.new((px + flare_x * 0.46, py + flare_y * 0.46, zm)))
        bas_bot.append(bm_bas.verts.new((px + flare_x, py + flare_y, z_skirt_bot)))

    n_per = len(perim_xy)
    for i in range(n_per):
        ni = (i + 1) % n_per
        bm_bas.faces.new((bas_top[i], bas_mid[i], bas_mid[ni], bas_top[ni]))
        bm_bas.faces.new((bas_mid[i], bas_bot[i], bas_bot[ni], bas_mid[ni]))
    bm_bas.faces.new(bas_top)
    bm_bas.faces.new(list(reversed(bas_bot)))
    parts.append(make_mesh_obj("Castle_Forecourt_Bastion", bm_bas, m_wall, smooth_angle_deg=22.0))

    # Moulded forecourt bastion cornice stringcourse around flanks & front cliff rim (z ~ -0.22 at front)
    bm_corn = bmesh.new()
    front_chain = (
        [(-hx_r, y_r) for y_r, hx_r in zip(fc_ys, fc_hxs)]
        + [(0.0, fc_ys[-1])]
        + [(hx_r, y_r) for y_r, hx_r in reversed(list(zip(fc_ys, fc_hxs)))]
    )
    c_rings = []
    for px, py in front_chain:
        zc = forecourt_surface_z(px, py) - 0.02
        out_nx = 0.18 * max(-1.0, min(1.0, px / 5.75))
        out_ny = -0.18 * max(0.0, min(1.0, (-10.9 - py) / 4.2))
        c_rings.append([
            bm_corn.verts.new((px - out_nx * 1.4, py - out_ny * 1.4, zc)),
            bm_corn.verts.new((px + out_nx, py + out_ny, zc)),
            bm_corn.verts.new((px + out_nx, py + out_ny, zc - 0.22)),
            bm_corn.verts.new((px - out_nx * 1.4, py - out_ny * 1.4, zc - 0.26)),
        ])
    for i in range(len(c_rings) - 1):
        r0, r1 = c_rings[i], c_rings[i + 1]
        for k in range(4):
            nk = (k + 1) % 4
            bm_corn.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    bm_corn.faces.new(list(reversed(c_rings[0])))
    bm_corn.faces.new(c_rings[-1])
    parts.append(make_mesh_obj("Castle_Forecourt_Cornice", bm_corn, m_warm, smooth_angle_deg=24.0))

    # 3) Six Massive Battered Medieval Stone Cliff Buttresses (z = -4.8 up to forecourt cornice z = -0.22)
    #    - 4 across front cliff face at x in (-7.2, -3.4, 3.4, 7.2), y ~ -20.8 (leaving |x| < 2.6 clear for central approach stairway!)
    #    - 2 on left/right flanks at x ~ +/-10.0 (battered outer face reaching |x| = 10.25 at z = -4.8, anchored cleanly into bastion wall), y = -16.5
    def _add_battered_cliff_buttress(bname, top_quad, bot_quad, z_t, z_b, shaft_mat, cap_mat):
        bm_b = bmesh.new()
        z_m = 0.5 * (z_t + z_b)
        vt = [bm_b.verts.new((x, y, z_t)) for x, y in top_quad]
        vm = [bm_b.verts.new((0.52 * x0 + 0.48 * x1, 0.52 * y0 + 0.48 * y1, z_m))
              for (x0, y0), (x1, y1) in zip(top_quad, bot_quad)]
        vb = [bm_b.verts.new((x, y, z_b)) for x, y in bot_quad]
        for k in range(4):
            nk = (k + 1) % 4
            bm_b.faces.new((vt[k], vm[k], vm[ni := nk], vt[ni]))
            bm_b.faces.new((vm[k], vb[k], vb[ni], vm[ni]))
        bm_b.faces.new(vt)
        bm_b.faces.new(list(reversed(vb)))
        parts.append(make_mesh_obj(bname, bm_b, shaft_mat, smooth_angle_deg=20.0))

        # Sloped dressed-stone weather-table drip cap crowning the buttress under the forecourt cornice
        bm_cap = bmesh.new()
        vc_b = [bm_cap.verts.new((x, y, z_t - 0.02)) for x, y in top_quad]
        # Inner edge (indices 0, 1) rises +0.26m into wall; outer edge (indices 2, 3) has crisp 0.10m drip fascia
        vc_t = [
            bm_cap.verts.new((top_quad[0][0], top_quad[0][1], z_t + 0.24)),
            bm_cap.verts.new((top_quad[1][0], top_quad[1][1], z_t + 0.24)),
            bm_cap.verts.new((top_quad[2][0], top_quad[2][1], z_t + 0.08)),
            bm_cap.verts.new((top_quad[3][0], top_quad[3][1], z_t + 0.08)),
        ]
        for k in range(4):
            nk = (k + 1) % 4
            bm_cap.faces.new((vc_b[k], vc_t[k], vc_t[nk], vc_b[nk]))
        bm_cap.faces.new(vc_t)
        bm_cap.faces.new(list(reversed(vc_b)))
        parts.append(make_mesh_obj(f"{bname}_Cap", bm_cap, cap_mat, smooth_angle_deg=22.0))

    # 4 Front cliff buttresses at x in (-7.2, -3.4, 3.4, 7.2) (|x| >= 2.86 -> full clearance for |x| < 2.6 stairway!)
    for bx_f, y_in, y_tout, y_bout, b_mat in [
        (-7.2, -18.75, -20.55, -21.65, m_dark),
        (-3.4, -20.25, -21.55, -22.55, m_wall),
        ( 3.4, -20.25, -21.55, -22.55, m_wall),
        ( 7.2, -18.75, -20.55, -21.65, m_dark),
    ]:
        hw_t, hw_b = 0.48, 0.60
        # Counter-clockwise quad in XY so side faces point outward (+Z normal on top face):
        # (x_left, y_in) -> (x_right, y_in) -> (x_right, y_out) -> (x_left, y_out) is CW because y_out < y_in!
        # Since y_out < y_in, CCW order is: (x_right, y_in), (x_left, y_in), (x_left, y_out), (x_right, y_out)
        tq = [(bx_f + hw_t, y_in), (bx_f - hw_t, y_in), (bx_f - hw_t, y_tout), (bx_f + hw_t, y_tout)]
        bq = [(bx_f + hw_b, y_in), (bx_f - hw_b, y_in), (bx_f - hw_b, y_bout), (bx_f + hw_b, y_bout)]
        _add_battered_cliff_buttress(f"FC_CliffButtress_F_{bx_f}", tq, bq, -0.22, z_skirt_bot, b_mat, m_warm)

    # 2 Left/Right flank cliff buttresses at y = -16.5, battered outer face at x = +/-10.0
    for sx in (-1, 1):
        by_s = -16.5
        hy_t, hy_b = 0.56, 0.72
        x_in = sx * 8.10
        x_tout = sx * 9.35
        x_bout = sx * 10.28
        if sx > 0:
            tq = [(x_in, by_s - hy_t), (x_in, by_s + hy_t), (x_tout, by_s + hy_t), (x_tout, by_s - hy_t)]
            bq = [(x_in, by_s - hy_b), (x_in, by_s + hy_b), (x_bout, by_s + hy_b), (x_bout, by_s - hy_b)]
        else:
            tq = [(x_in, by_s + hy_t), (x_in, by_s - hy_t), (x_tout, by_s - hy_t), (x_tout, by_s + hy_t)]
            bq = [(x_in, by_s + hy_b), (x_in, by_s - hy_b), (x_bout, by_s - hy_b), (x_bout, by_s + hy_b)]
        _add_battered_cliff_buttress(f"FC_CliffButtress_Side_{sx}", tq, bq, -0.22, z_skirt_bot, m_dark, m_warm)

    # Dressed-stone transverse drainage bands & twin flush worn cobble wheel-track runner inlays on forecourt
    for idx, yb in enumerate((-15.4, -17.4, -19.2, -20.75)):
        bw = 15.8 if yb > -18.2 else (13.6 if yb > -19.6 else 11.2)
        zb = forecourt_z(yb)
        parts.append(add_box(
            f"FC_StoneBand_{idx}", (bw, 0.44, 0.24),
            loc=(0.0, yb, zb - 0.105), mat=m_warm,
        ))
    # Flush worn cobble runner inlays: thickness = 0.03m, top surface strictly +0.012m proud of sloped deck!
    wt_ys = [-15.1, -16.0, -17.1, -18.2, -19.0, -19.7, -20.3, -20.85]
    for sx in (-1, 1):
        bm_wt = bmesh.new()
        wt_rings = []
        for y_w in wt_ys:
            u_w = (-15.1 - y_w) / (-15.1 - (-20.85))
            cx_w = sx * (1.05 + 0.13 * u_w)
            hw_top = 0.31
            hw_bot = 0.34
            z_top_l = forecourt_surface_z(cx_w - hw_top, y_w) + 0.012
            z_top_r = forecourt_surface_z(cx_w + hw_top, y_w) + 0.012
            wt_rings.append([
                bm_wt.verts.new((cx_w - hw_bot, y_w, z_top_l - 0.03)),
                bm_wt.verts.new((cx_w + hw_bot, y_w, z_top_r - 0.03)),
                bm_wt.verts.new((cx_w + hw_top, y_w, z_top_r)),
                bm_wt.verts.new((cx_w - hw_top, y_w, z_top_l)),
            ])
        for i in range(len(wt_rings) - 1):
            r0, r1 = wt_rings[i], wt_rings[i + 1]
            for k in range(4):
                nk = (k + 1) % 4
                bm_wt.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
        bm_wt.faces.new(wt_rings[0])
        bm_wt.faces.new(list(reversed(wt_rings[-1])))
        parts.append(make_mesh_obj(f"FC_WheelTrack_{sx}", bm_wt, m_warm, smooth_angle_deg=25.0))

    # Low dressed-stone forecourt curb parapet walls, beveled coping slabs & outer gateway terminal piers
    for sx in (-1, 1):
        # Straight flank curb wall (y = -11.0 to -18.2 at x = +/-8.22, bottom flush with -0.84 skirt)
        parts.append(add_box(
            f"FC_CurbSide_{sx}", (0.52, 7.25, 1.34),
            loc=(sx * 8.22, -14.6, -0.16), mat=m_wall, bevel=0.038,
        ))
        parts.append(add_box(
            f"FC_CurbSideCap_{sx}", (0.66, 7.36, 0.14),
            loc=(sx * 8.22, -14.6, 0.55), mat=m_warm,
        ))
        # Chamfered outer corner curb wall turning from (+/-8.22, -18.2) to (+/-4.35, -20.65)
        dx_c = (sx * 4.35) - (sx * 8.22)
        dy_c = -20.65 - (-18.20)
        c_len = math.hypot(dx_c, dy_c)
        c_ang = math.atan2(dy_c, dx_c)
        parts.append(add_box(
            f"FC_CurbDiag_{sx}", (c_len + 0.18, 0.52, 1.20),
            loc=(sx * 6.28, -19.42, -0.23), rot=(0, 0, c_ang), mat=m_wall,
        ))
        parts.append(add_box(
            f"FC_CurbDiagCap_{sx}", (c_len + 0.24, 0.66, 0.14),
            loc=(sx * 6.28, -19.42, 0.40), rot=(0, sx * 0.05, c_ang), mat=m_warm,
        ))
        # Outer forecourt gateway stone terminal pier + carved stone acorn finial
        gx, gy = sx * 4.25, -20.65
        parts.append(add_box(f"FC_GatePier_{sx}", (0.92, 0.92, 1.54), loc=(gx, gy, -0.06), mat=m_warm, bevel=0.04))
        parts.append(add_box(f"FC_GatePierCap_{sx}", (1.08, 1.08, 0.16), loc=(gx, gy, 0.76), mat=m_wall))
        parts.append(add_lathe(
            f"FC_GateFinial_{sx}",
            [(0.24, 0.0), (0.15, 0.12), (0.28, 0.28), (0.22, 0.44), (0.0, 0.54)],
            segs=10, loc=(gx, gy, 0.84), mat=m_warm, smooth_deg=45.0,
        ))

    # Gatehouse Drawbridge Causeway, Heavy Oak Drawbridge Deck, Chains & Twin Wrought-Iron Entrance Lanterns
    parts.append(add_box("Gate_Bridge_Base", (4.9, 3.6, 1.16), loc=(0.0, -13.15, -0.25), mat=m_dark, bevel=0.05))
    # Heavy dark-oak drawbridge plank deck sloping gently from gate threshold (y=-11.8, z=0.40) to y=-14.8, z=0.22
    parts.append(add_box("Drawbridge_Planks", (3.55, 3.15, 0.18), loc=(0.0, -13.35, 0.28), rot=(-0.058, 0, 0), mat=m_wdark))
    for sx in (-1, 1):
        parts.append(add_box(f"Drawbridge_Kerb_{sx}", (0.22, 3.15, 0.24), loc=(sx * 1.72, -13.35, 0.34), rot=(-0.058, 0, 0), mat=m_iron))
        # Diagonal forged wrought-iron drawbridge lifting chains from gatehouse wall slots to bridge nose!
        parts.append(add_tube(
            f"Drawbridge_Chain_{sx}",
            [(sx * 1.76, gh_y - 1.72, 4.35, 0.036), (sx * 1.76, -14.72, 0.62, 0.034)],
            segs=6, mat=m_iron,
        ))
    # 2 broad dressed-stone landing steps transitioning from drawbridge onto cobbled forecourt
    parts.append(add_box("Gate_Step_0", (4.6, 0.64, 0.22), loc=(0.0, -15.05, 0.14), mat=m_warm))
    parts.append(add_box("Gate_Step_1", (5.1, 0.68, 0.22), loc=(0.0, -15.58, 0.05), mat=m_warm))

    # Flanking dressed-stone bridge parapets & twin entrance piers with Wrought-Iron Lantern Brackets/Finials!
    for sx in (-1, 1):
        parts.append(add_box(f"Ramp_Wall_{sx}", (0.50, 3.35, 1.08), loc=(sx * 2.42, -13.45, 0.42), rot=(-0.06, 0, 0), mat=m_wall))
        parts.append(add_box(f"Ramp_WallCap_{sx}", (0.62, 3.45, 0.13), loc=(sx * 2.42, -13.45, 0.98), rot=(-0.06, 0, 0), mat=m_warm))
        px_l, py_l = sx * 2.52, -15.22
        parts.append(add_box(f"Ramp_Post_{sx}", (0.86, 0.86, 1.95), loc=(px_l, py_l, 0.12), mat=m_warm, bevel=0.04))
        parts.append(add_box(f"Ramp_PostCap_{sx}", (1.02, 1.02, 0.16), loc=(px_l, py_l, 1.14), mat=m_wall))
        add_wrought_iron_lantern(
            parts, f"Castle_EntranceLantern_{sx}",
            px_l, py_l, 1.22, rot_z=0.0, scale=1.08, mode="post",
            iron_mat=m_iron, glass_mat="window_warm_glow",
        )

    # 4. Grand Central Keep (Palas) — Main East-West Hall + South Chapel Gable Wing
    palas_x, palas_y = -0.6, 2.2
    palas_w, palas_d, palas_h = 15.6, 9.2, 15.6
    parts.append(add_box("Palas_Main", (palas_w, palas_d, palas_h), loc=(palas_x, palas_y, palas_h * 0.5), mat=m_wall, bevel=0.06))
    # Rusticated corner quoins on all 4 corners of the rectangular Palas wing
    for sx in (-1, 1):
        for sy in (-1, 1):
            add_quoins(
                parts, f"Palas_Q_{sx}_{sy}",
                palas_x + sx * palas_w * 0.5, palas_y + sy * palas_d * 0.5,
                0.65, palas_h - 0.35, sx, sy, 0.68, 0.38, 0.54, mat=m_warm,
            )
    # Horizontal decorative stone belt courses
    for bz in (4.8, 10.2, 15.35):
        parts.append(add_box(f"Palas_Belt_{bz}", (palas_w + 0.52, palas_d + 0.52, 0.34), loc=(palas_x, palas_y, bz), mat=m_warm, bevel=0.04))
    # Main Palas pitched gable roof (ridge along X -> rot_z = pi/2)
    add_gable_wall(parts, "Palas_Gable_E", palas_d, 0.85, 7.6, loc=(palas_x + palas_w * 0.5 - 0.42, palas_y, palas_h), rot_z=math.pi * 0.5, mat=m_wall)
    add_gable_wall(parts, "Palas_Gable_W", palas_d, 0.85, 7.6, loc=(palas_x - palas_w * 0.5 + 0.42, palas_y, palas_h), rot_z=math.pi * 0.5, mat=m_wall)
    add_gable_roof(
        parts, "Palas_Roof", span_x=palas_d, length_y=palas_w, ridge_h=7.8,
        overhang_x=0.65, overhang_y=0.65, thickness=0.28,
        loc=(palas_x, palas_y, palas_h), rot_z=math.pi * 0.5,
        mat=m_slate, ridge_mat="weathered_lead",
    )
    add_lead_ridge_roll(
        parts, "Palas_LeadRidge",
        (palas_x - palas_w * 0.5 - 0.62, palas_y, palas_h + 7.8 + 0.22),
        (palas_x + palas_w * 0.5 + 0.62, palas_y, palas_h + 7.8 + 0.22),
        radius=0.145, collar_spacing=1.25, apron_w=0.38, slope_drop=0.24, mat="weathered_lead",
    )
    add_spire_finial(parts, "Palas_Fin_E", palas_x + palas_w * 0.5 + 0.2, palas_y, palas_h + 7.9, height=2.2, metal_mat=m_bronze, gold_mat=m_gold)
    add_spire_finial(parts, "Palas_Fin_W", palas_x - palas_w * 0.5 - 0.2, palas_y, palas_h + 7.9, height=2.2, metal_mat=m_bronze, gold_mat=m_gold)

    # 2 Medieval Dressed-Stone Chimney Stacks on Main Keep Roof with `weathered_lead` Flashing & Twin `terracotta_pot` Chimney Pots!
    for ch_x in (-4.4, 3.8):
        ch_y = palas_y + 2.4
        # Sloped lead base flashing collar where stack pierces the north slate roof slope
        parts.append(add_box(
            f"Chimney_LeadApron_{ch_x}", (1.46, 1.54, 0.22),
            loc=(ch_x, ch_y, palas_h + 4.18), rot=(-0.62, 0, 0), mat="weathered_lead",
        ))
        parts.append(add_box(f"Chimney_{ch_x}", (1.18, 1.18, 5.2), loc=(ch_x, ch_y, palas_h + 5.2), mat=m_warm, bevel=0.04))
        parts.append(add_box(f"Chimney_Neck_{ch_x}", (1.30, 1.30, 0.20), loc=(ch_x, ch_y, palas_h + 7.56), mat=m_wall, bevel=0.025))
        parts.append(add_box(f"Chimney_Cap_{ch_x}", (1.48, 1.48, 0.30), loc=(ch_x, ch_y, palas_h + 7.82), mat=m_wall, bevel=0.03))
        parts.append(add_box(f"Chimney_Flaunch_{ch_x}", (1.18, 1.18, 0.14), loc=(ch_x, ch_y, palas_h + 8.01), mat="weathered_lead", bevel=0.02))
        # Twin lathed octagonal/cylindrical crowned `terracotta_pot` medieval chimney pots atop each stack
        pot_z0 = palas_h + 8.06
        pot_prof = [
            (0.21, 0.00),
            (0.22, 0.10),
            (0.18, 0.16),
            (0.16, 0.68),
            (0.20, 0.75),
            (0.20, 0.84),
            (0.16, 0.88),
            (0.16, 0.96),
            (0.12, 0.96),
            (0.12, 0.72),
        ]
        for psx in (-1, 1):
            px_pot = ch_x + psx * 0.31
            pot = add_lathe(
                f"Chimney_Pot_{ch_x}_{psx}", pot_prof, segs=10,
                loc=(px_pot, ch_y, pot_z0), mat="terracotta_pot",
                smooth_deg=36.0, cap_bottom=True, cap_top=False,
            )
            uv_cylindrical(pot, scale_u=0.95, scale_v=0.95, radial_r=0.19)
            parts.append(pot)
            parts.append(add_cylinder(
                f"Chimney_Soot_{ch_x}_{psx}", 0.122, 0.122, 0.04, segs=10,
                loc=(px_pot, ch_y, pot_z0 + 0.74), mat=m_wdark,
            ))

    # Projecting South Royal Chapel / Great Hall Gable Wing facing -Y!
    wing_x, wing_y = -0.6, -2.5
    wing_w, wing_d, wing_h = 8.4, 6.4, 14.8
    parts.append(add_box("Palas_SouthWing", (wing_w, wing_d, wing_h), loc=(wing_x, wing_y, wing_h * 0.5), mat=m_wall, bevel=0.05))
    # Rusticated corner quoins on South Royal Wing exterior corners
    for sx in (-1, 1):
        add_quoins(
            parts, f"SouthWing_Q_{sx}",
            wing_x + sx * wing_w * 0.5, wing_y - wing_d * 0.5,
            0.65, wing_h - 0.35, sx, -1, 0.64, 0.36, 0.52, mat=m_warm,
        )
    for bz in (4.8, 10.2, 14.55):
        parts.append(add_box(f"Wing_Belt_{bz}", (wing_w + 0.46, wing_d + 0.46, 0.30), loc=(wing_x, wing_y, bz), mat=m_warm, bevel=0.04))
    # Prominent South Gable wall + roof facing -Y
    add_gable_wall(parts, "South_Gable", wing_w, 0.90, 6.8, loc=(wing_x, wing_y - wing_d * 0.5 + 0.45, wing_h), rot_z=0.0, mat=m_wall)
    add_gable_roof(
        parts, "SouthWing_Roof", span_x=wing_w, length_y=wing_d + 1.4, ridge_h=7.0,
        overhang_x=0.55, overhang_y=0.55, thickness=0.25,
        loc=(wing_x, wing_y + 0.55, wing_h), rot_z=0.0,
        mat=m_slate, ridge_mat="weathered_lead",
    )
    add_lead_ridge_roll(
        parts, "SouthWing_LeadRidge",
        (wing_x, wing_y + 0.55 - (wing_d + 1.4) * 0.5 - 0.52, wing_h + 7.0 + 0.20),
        (wing_x, wing_y + 0.55 + (wing_d + 1.4) * 0.5 + 0.35, wing_h + 7.0 + 0.20),
        radius=0.135, collar_spacing=1.15, apron_w=0.35, slope_drop=0.22, mat="weathered_lead",
    )
    add_spire_finial(parts, "SouthGable_Fin", wing_x, wing_y - wing_d * 0.5 - 0.15, wing_h + 7.1, height=2.1, metal_mat=m_bronze, gold_mat=m_gold)

    # Carved vertical stone buttresses framing the South Royal Facade
    for bx in (-4.8, -2.0, 0.8, 3.6):
        parts.append(add_box(f"SW_But_{bx}", (0.68, 0.82, 14.2), loc=(bx, wing_y - wing_d * 0.5 - 0.30, 7.1), mat=m_warm, bevel=0.04))
        parts.append(add_box(f"SW_But_Pinn_{bx}", (0.54, 0.54, 1.4), loc=(bx, wing_y - wing_d * 0.5 - 0.32, 14.85), mat=m_wall, bevel=0.03))
        parts.append(add_cylinder(f"SW_But_Spire_{bx}", 0.36, 0.02, 1.5, segs=4, loc=(bx, wing_y - wing_d * 0.5 - 0.32, 16.3), rot=(0, 0, math.pi * 0.25), mat=m_wall))

    # 2 Rows of Recessed Gothic Lancet Windows on South Wing (-Y)
    sf_y = wing_y - wing_d * 0.5
    for wx in (-3.4, -0.6, 2.2):
        add_gothic_window(parts, f"SW_Win_L_{wx}", wx, sf_y, 5.6, w=1.18, h=3.4, depth=0.44, rot_z=0.0, frame_mat=m_warm, glass_mat="window_warm_glow", pointed=True)
        add_gothic_window(parts, f"SW_Win_U_{wx}", wx, sf_y, 10.65, w=1.22, h=3.3, depth=0.46, rot_z=0.0, frame_mat=m_warm, glass_mat="stained_glass_glow", pointed=True)

    # Ornate Central GOTHIC ROSE WINDOW on the South (-Y) Gable!
    add_rose_window(
        parts, "Castle_RoseWindow",
        cx=wing_x, cy=sf_y - 0.08, cz=17.45, radius=1.95, depth=0.52, rot_z=0.0,
        frame_mat=m_warm, glass_mat="stained_glass_glow", spokes=12,
    )

    # Additional Gothic lancet windows on North (+Y), East (+X), West (-X) Palas facades
    for wx in (-5.4, -2.2, 1.0, 4.2):
        add_gothic_window(parts, f"Palas_N_L_{wx}", wx, palas_y + palas_d * 0.5, 6.2, w=1.15, h=3.1, depth=0.42, rot_z=math.pi, frame_mat=m_warm, glass_mat="window_warm_glow", pointed=True)
        add_gothic_window(parts, f"Palas_N_U_{wx}", wx, palas_y + palas_d * 0.5, 11.2, w=1.15, h=3.2, depth=0.42, rot_z=math.pi, frame_mat=m_warm, glass_mat="stained_glass_glow", pointed=True)
    for wy in (0.4, 4.0):
        add_gothic_window(parts, f"Palas_E_{wy}", palas_x + palas_w * 0.5, wy, 10.8, w=1.15, h=3.2, depth=0.42, rot_z=math.pi * 0.5, frame_mat=m_warm, glass_mat="window_warm_glow", pointed=True)
        add_gothic_window(parts, f"Palas_W_{wy}", palas_x - palas_w * 0.5, wy, 10.8, w=1.15, h=3.2, depth=0.42, rot_z=-math.pi * 0.5, frame_mat=m_warm, glass_mat="window_warm_glow", pointed=True)

    # Dormer windows projecting out of the main Palas slate roof slopes
    for dx in (-5.6, 4.4):
        add_dormer(parts, f"Palas_Dorm_S_{dx}", dx, palas_y - 2.65, palas_h + 1.85, w=1.25, h=1.75, d=1.8, rot_z=0.0, wall_mat=m_wall, roof_mat=m_slate)
        add_dormer(parts, f"Palas_Dorm_N_{dx}", dx, palas_y + 2.65, palas_h + 1.85, w=1.25, h=1.75, d=1.8, rot_z=math.pi, wall_mat=m_wall, roof_mat=m_slate)

    # 5. Inner Courtyard Wing: Ground Arched Stone Loggia + Upper Half-Timbered Gallery
    cw_x, cw_y = 9.2, -3.2
    # Ground floor 3-bay open stone arched loggia (facing -X into inner courtyard AND -Y)
    for i in range(3):
        ay = cw_y - 3.2 + i * 3.1
        parts.append(add_arch_block(
            f"Loggia_Arch_{i}", width=3.1, depth=1.1, height=4.6,
            arch_w=2.1, arch_h=3.4, segs=12, pointed=False,
            loc=(cw_x - 2.2, ay, 0.0), rot=(0, 0, -math.pi * 0.5), mat=m_warm, bevel=0.03,
        ))
    # Rear solid wall & vaulted ceiling slab of loggia
    parts.append(add_box("Loggia_Back", (4.6, 9.6, 4.6), loc=(cw_x + 0.55, cw_y - 0.1, 2.3), mat=m_wall, bevel=0.04))
    parts.append(add_box("Loggia_Floor", (5.4, 9.8, 0.38), loc=(cw_x + 0.1, cw_y - 0.1, 4.6), mat=m_wdark, bevel=0.03))
    # Recessed leaded transom windows & doors inside the loggia arcade
    for ly in (cw_y - 3.1, cw_y, cw_y + 3.1):
        parts.append(add_box(f"Loggia_Door_{ly}", (0.14, 1.35, 2.65), loc=(cw_x - 1.72, ly, 1.35), mat=m_wdark))
        add_recessed_casement(
            parts, f"Loggia_Glow_{ly}",
            cw_x - 1.75, ly, 3.22, w=0.82, h=0.68, rot_z=-math.pi * 0.5,
            reveal_depth=0.12, frame_mat=m_wdark, sill_mat=m_warm, iron_mat=m_iron,
        )

    # Upper cantilevered Half-Timbered Gallery (z = 4.75 to 9.35)
    ht_w, ht_d, ht_h = 5.8, 10.0, 4.6
    parts.append(add_box("HalfTimber_Core", (ht_w, ht_d, ht_h), loc=(cw_x - 0.05, cw_y - 0.1, 4.75 + ht_h * 0.5), mat=m_stucco, bevel=0.03))
    for by in range(5):
        cy_b = cw_y - 4.2 + by * 2.05
        # Carved stepped medieval dark-oak jetty bracket + S-scroll console & drop finial pendant
        parts.append(add_box(f"HT_CorbelCap_{by}", (0.98, 0.26, 0.18), loc=(cw_x - 2.68, cy_b, 4.66), mat=m_wdark, bevel=0.02))
        parts.append(add_box(f"HT_Corbel_{by}", (0.82, 0.22, 0.62), loc=(cw_x - 2.58, cy_b, 4.34), rot=(0, 0.40, 0), mat=m_wdark, bevel=0.02))
        parts.append(add_tube(f"HT_CorbelScroll_{by}", [
            (cw_x - 2.98, cy_b, 4.56, 0.055),
            (cw_x - 2.86, cy_b, 4.32, 0.062),
            (cw_x - 2.58, cy_b, 4.12, 0.058),
            (cw_x - 2.34, cy_b, 3.86, 0.048),
        ], segs=6, mat=m_wdark, smooth_deg=45.0))
        parts.append(add_cylinder(f"HT_DropFin_{by}", 0.065, 0.018, 0.22, segs=8, loc=(cw_x - 2.98, cy_b, 4.46), mat=m_wdark))
    ht_z0 = 4.75
    for hz in (ht_z0 + 0.15, ht_z0 + 2.15, ht_z0 + ht_h - 0.15):
        parts.append(add_box(f"HT_BeamH_W_{hz}", (0.20, ht_d + 0.12, 0.22), loc=(cw_x - ht_w * 0.5 - 0.04, cw_y - 0.1, hz), mat=m_wdark))
        parts.append(add_box(f"HT_BeamH_S_{hz}", (ht_w + 0.12, 0.20, 0.22), loc=(cw_x - 0.05, cw_y - 0.1 - ht_d * 0.5 - 0.04, hz), mat=m_wdark))
    for i in range(6):
        py = cw_y - 0.1 - ht_d * 0.5 + i * (ht_d / 5.0)
        parts.append(add_box(f"HT_Post_W_{i}", (0.20, 0.22, ht_h), loc=(cw_x - ht_w * 0.5 - 0.04, py, ht_z0 + ht_h * 0.5), mat=m_wdark))
        if i < 5:
            mid_y = py + ht_d / 10.0
            parts.append(add_box(f"HT_Diag_{i}", (0.16, 0.16, 2.35), loc=(cw_x - ht_w * 0.5 - 0.04, mid_y, ht_z0 + 1.15), rot=(0.68 if i % 2 == 0 else -0.68, 0, 0), mat=m_wdark))
            add_recessed_casement(
                parts, f"HT_Win_{i}",
                cw_x - ht_w * 0.5, mid_y, ht_z0 + 3.25,
                w=1.12, h=1.42, rot_z=-math.pi * 0.5,
                reveal_depth=0.13, frame_mat=m_wdark, sill_mat=m_wdark, iron_mat=m_iron,
            )
    add_gable_roof(
        parts, "CourtyardWing_Roof", span_x=ht_w, length_y=ht_d, ridge_h=3.4,
        overhang_x=0.55, overhang_y=0.55, thickness=0.20,
        loc=(cw_x - 0.05, cw_y - 0.1, ht_z0 + ht_h), rot_z=0.0,
        mat=m_slate, ridge_mat="weathered_lead",
    )
    add_lead_ridge_roll(
        parts, "CourtyardWing_LeadRidge",
        (cw_x - 0.05, cw_y - 0.1 - ht_d * 0.5 - 0.52, ht_z0 + ht_h + 3.4 + 0.16),
        (cw_x - 0.05, cw_y - 0.1 + ht_d * 0.5 + 0.52, ht_z0 + ht_h + 3.4 + 0.16),
        radius=0.115, collar_spacing=1.15, apron_w=0.30, slope_drop=0.17, mat="weathered_lead",
    )
    add_gable_wall(parts, "CourtyardWing_GableS", ht_w, 0.55, 3.3, loc=(cw_x - 0.05, cw_y - 0.1 - ht_d * 0.5 + 0.28, ht_z0 + ht_h), mat=m_stucco)
    gs_y = cw_y - 0.1 - ht_d * 0.5
    gs_z = ht_z0 + ht_h
    parts.append(add_box("HT_Gable_King", (0.20, 0.16, 3.1), loc=(cw_x - 0.05, gs_y - 0.03, gs_z + 1.55), mat=m_wdark))
    parts.append(add_box("HT_Gable_Collar", (3.2, 0.16, 0.20), loc=(cw_x - 0.05, gs_y - 0.03, gs_z + 1.45), mat=m_wdark))
    for sx in (-1, 1):
        parts.append(add_box(f"HT_Gable_Strut_{sx}", (0.16, 0.16, 1.85), loc=(cw_x - 0.05 + sx * 0.85, gs_y - 0.03, gs_z + 0.72), rot=(0, sx * 0.62, 0), mat=m_wdark))
        parts.append(add_box(f"HT_South_Post_{sx}", (0.20, 0.18, ht_h), loc=(cw_x - 0.05 + sx * 1.4, gs_y - 0.03, ht_z0 + ht_h * 0.5), mat=m_wdark))
    add_recessed_casement(
        parts, "HT_South_Win",
        cw_x - 0.05, gs_y, ht_z0 + 3.25,
        w=1.12, h=1.42, rot_z=0.0,
        reveal_depth=0.13, frame_mat=m_wdark, sill_mat=m_wdark, iron_mat=m_iron,
    )
    add_recessed_casement(
        parts, "HT_Gable_Win",
        cw_x - 0.05, gs_y, gs_z + 0.88,
        w=0.84, h=0.92, rot_z=0.0,
        reveal_depth=0.12, frame_mat=m_wdark, sill_mat=m_wdark, iron_mat=m_iron,
    )
    # 3D wrought-iron diamond leaded lattice cames + blooming crimson geranium window box on South Tudor Gable!
    for w_tag, w_cz, ww, wh in (("HTSouth", ht_z0 + 3.25, 1.06, 1.34), ("HTGable", gs_z + 0.88, 0.78, 0.86)):
        for d_i in (-1, 0, 1):
            for s_ang in (-0.68, 0.68):
                parts.append(add_box(
                    f"HT_Diam_{w_tag}_{d_i}_{s_ang:+.2f}", (0.018, 0.025, wh * 0.86),
                    loc=(cw_x - 0.05 + d_i * (ww * 0.24), gs_y - 0.075, w_cz),
                    rot=(0.0, s_ang, 0.0), mat=m_iron,
                ))
    # Carved South Gable overhang jetty corbels + blooming scarlet geranium window box
    for sx_j in (-1, 1):
        parts.append(add_box(f"HT_SouthJettyCorb_{sx_j}", (0.22, 0.56, 0.64),
                             loc=(cw_x - 0.05 + sx_j * 1.4, gs_y + 0.12, ht_z0 - 0.28),
                             rot=(-0.38, 0, 0), mat=m_wdark, bevel=0.02))
    add_villa_window_flower_box(
        parts, castle_extra_foliage, "HT_South_FlowerBox",
        cw_x - 0.05, gs_y, ht_z0 + 3.25, w=1.12, h=1.42, rot_z=0.0, seed=7101,
    )

    # 6. Five Asymmetric Round & Octagonal Towers (Heights 18m to 34m!) + 4 Carved Gargoyle Waterspouts
    towers = [
        # (key, x, y, r_bot, r_top, shaft_h, spire_h, fin_h, segs, flag_mat, dormers, gargoyle_az)
        ("main_nw_keep",    -8.8,  4.4, 3.25, 3.05, 22.2, 8.6, 3.4, 24, "banner_crimson", 4, -0.78 * math.pi),
        ("tall_ne_oct",      9.4,  5.2, 2.65, 2.45, 19.4, 7.6, 2.7,  8, "banner_royal",   3, -0.22 * math.pi),
        ("sw_donjon_round", -11.6, -5.8, 2.95, 2.75, 15.8, 6.8, 2.6, 20, "banner_crimson", 3, -0.62 * math.pi),
        ("se_watch_oct",     12.6, -5.4, 2.25, 2.08, 13.6, 5.8, 2.4,  8, "banner_royal",   0, -0.38 * math.pi),
        ("courtyard_stair",  -5.4, -5.7, 1.50, 1.42, 12.2, 5.0, 1.8, 16, None,             0, None),
    ]

    for key, tx, ty, rb, rt, sh, sph, fh, segs, flag_m, n_dorm, garg_az in towers:
        t_skirt = add_cylinder(f"T_{key}_skirt", rb * 1.16, rb * 1.03, 7.4, segs=segs,
                               loc=(tx, ty, -3.5), mat=m_dark, smooth_deg=34.0 if segs >= 14 else 16.0)
        uv_cylindrical(t_skirt, scale_u=0.42, scale_v=0.42, radial_r=rb)
        parts.append(t_skirt)

        t_shaft = add_cylinder(f"T_{key}_shaft", rb, rt, sh, segs=segs,
                               loc=(tx, ty, sh * 0.5), mat=m_wall, smooth_deg=34.0 if segs >= 14 else 16.0)
        uv_cylindrical(t_shaft, scale_u=0.40, scale_v=0.40, radial_r=rt)
        parts.append(t_shaft)

        for frac in (0.35, 0.70):
            rz = sh * frac
            r_band = rb * (1.0 - frac) + rt * frac + 0.14
            band = add_cylinder(f"T_{key}_band_{frac}", r_band, r_band, 0.30, segs=segs,
                                loc=(tx, ty, rz), mat=m_warm, bevel=0.04, smooth_deg=30.0 if segs >= 14 else 16.0)
            parts.append(band)

        h_corb = 1.05 if rt >= 2.0 else 0.72
        h_para = 1.25 if rt >= 2.0 else 0.82
        r_gal = rt + (0.58 if rt >= 2.0 else 0.36)
        add_machicolation_ring(
            parts, f"T_{key}_mach", tx, ty, sh - 0.25,
            r_wall=rt, r_gallery=r_gal,
            h_corbel=h_corb, h_parapet=h_para, segs=segs,
            num_corbels=16 if segs >= 16 else 8,
            mat=m_wall, accent_mat=m_warm, merlons=(rt >= 2.0),
        )

        # Carved Gothic stone rainwater gargoyle / waterspout corbel on the 4 perimeter tower cornices
        if garg_az is not None:
            gx = tx + math.cos(garg_az) * (r_gal - 0.04)
            gy = ty + math.sin(garg_az) * (r_gal - 0.04)
            add_gargoyle_waterspout(
                parts, f"T_{key}_gargoyle",
                gx, gy, sh + h_corb * 0.82,
                rot_z=garg_az + math.pi * 0.5,
                mat=m_warm, spout_mat=m_bronze,
            )

        # Recessed Gothic upper tower lancet windows (using exact tapered shaft radius at wz!)
        n_wins = 4 if rt >= 2.2 else 3
        for wi in range(n_wins):
            wa = -math.pi * 0.5 + wi * (2.0 * math.pi / n_wins) + 0.25
            wz = sh - 3.6 if rt >= 2.0 else sh - 2.4 - (wi * 1.6)
            r_at_z = rb + (rt - rb) * (max(0.0, wz) / sh)
            r_win = r_at_z + 0.045
            wx = tx + math.cos(wa) * r_win
            wy = ty + math.sin(wa) * r_win
            add_gothic_window(
                parts, f"T_{key}_win_{wi}", wx, wy, wz,
                w=0.82 if rt >= 2.2 else 0.56,
                h=2.15 if rt >= 2.2 else 1.45,
                depth=0.36, rot_z=wa + math.pi * 0.5,
                frame_mat=m_warm, glass_mat="window_warm_glow",
                pointed=True, mullion=False, sill_corbels=True,
            )

        spire_z = sh + h_corb + h_para - 0.45
        r_eave = rt + (0.78 if rt >= 2.0 else 0.48)
        add_conical_spire(parts, f"T_{key}_spire", r_eave, sph, segs=segs,
                          loc=(tx, ty, spire_z), mat=m_slate, bell_cast=0.14)

        if n_dorm > 0:
            for di in range(n_dorm):
                da = -math.pi * 0.5 + di * (2.0 * math.pi / n_dorm)
                dr = r_eave * 0.62
                dx = tx + math.cos(da) * dr
                dy = ty + math.sin(da) * dr
                add_dormer(
                    parts, f"T_{key}_dorm_{di}", dx, dy, spire_z + 0.85,
                    w=0.88, h=1.22, d=1.25, rot_z=da + math.pi * 0.5,
                    wall_mat=m_wall, roof_mat=m_slate, finial_mat=m_bronze,
                )

        top_pt = add_spire_finial(
            parts, f"T_{key}_fin", tx, ty, spire_z + sph - 0.08,
            height=fh, metal_mat=m_bronze, gold_mat=m_gold,
            flag_mat=flag_m, flag_dir_rad=0.22,
        )
        meta["flagpole_tops_blender"][key] = [round(c, 3) for c in top_pt]
        meta["flagpole_tops_threejs"][key] = [round(top_pt[0], 3), round(top_pt[2], 3), round(-top_pt[1], 3)]

    # 7. Asymmetric Sprawling Diagonal Evergreen Ivy Tapestries (`ivy_leaf_card`)
    # Zero uniform vertical strips! Hugs base rock crevices, SW corner bastion, Gatehouse West turret
    # re-entrant nook, West cliff escarpment, and spills a cascading trail over the SE parapet!
    bm_ivy = bmesh.new()
    ivy_meta = []
    # A. Broad SW cliff crevice & buttress tapestry sweeping diagonally toward SW Donjon & wrapping SW corner
    add_climbing_ivy(
        parts, bm_ivy, ivy_meta, "CastleIvy_SW_Tapestry",
        root_pos=(-13.25, -10.75, -2.75), wall_normal=(0.0, -1.0, 0.0),
        climb_height=9.8, spread_width=4.2, n_runners=7, cards_per_runner=17,
        leaf_scale=1.62, batter_below_z=(0.15, 0.27, 0.08),
        lean_drift=2.55, corner_wrap=(-2.48, (-1.0, 0.0, 0.0)),
        lat_bounds=(-4.2, 4.4), seed=1101,
    )
    # B. Asymmetric Gatehouse Left (-X) Turret-to-Wall Inner Corner Vine (leaving right side open sunlit stone!)
    add_climbing_ivy(
        parts, bm_ivy, ivy_meta, "CastleIvy_GateNookL",
        root_pos=(-6.05, -10.75, -0.10), wall_normal=(0.0, -1.0, 0.0),
        climb_height=7.6, spread_width=2.35, n_runners=5, cards_per_runner=15,
        leaf_scale=1.52, lean_drift=1.10,
        corner_wrap=(0.98, (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        lat_bounds=(-2.1, 1.95), seed=1102,
    )
    # C. Low sprawling forecourt-curb rock creeper on right side (+X base crevice only, 2.8m max)
    add_climbing_ivy(
        parts, bm_ivy, ivy_meta, "CastleIvy_ForecourtCreviceR",
        root_pos=(7.35, -10.75, -0.05), wall_normal=(0.0, -1.0, 0.0),
        climb_height=3.0, spread_width=2.8, n_runners=4, cards_per_runner=11,
        leaf_scale=1.45, lean_drift=1.15, lat_bounds=(-2.2, 4.5), seed=1103,
    )
    # D. Cascading Parapet Trail spilling over SE Battlement Coping & Bartizan Corbels!
    add_climbing_ivy(
        parts, bm_ivy, ivy_meta, "CastleIvy_SE_ParapetCascade",
        root_pos=(13.15, -10.75, 6.92), wall_normal=(0.0, -1.0, 0.0),
        climb_height=3.7, spread_width=2.3, n_runners=5, cards_per_runner=11,
        leaf_scale=1.42, drape_mode=True, lean_drift=0.65,
        lat_bounds=(-2.5, 1.55), seed=1104,
    )
    # E. East Cliff Diagonal Vine climbing northward & staying cleanly within East wall [-10.0, +10.0]
    add_climbing_ivy(
        parts, bm_ivy, ivy_meta, "CastleIvy_EastDiagonal",
        root_pos=(15.75, -4.8, -2.45), wall_normal=(1.0, 0.0, 0.0),
        climb_height=9.4, spread_width=3.8, n_runners=6, cards_per_runner=16,
        leaf_scale=1.58, batter_below_z=(0.15, 0.33, 0.24),
        lean_drift=2.4, lat_bounds=(-4.8, 12.0), seed=1105,
    )
    # F. West Escarpment Diagonal Tapestry climbing toward NW Keep + North Bastion corner vine
    add_climbing_ivy(
        parts, bm_ivy, ivy_meta, "CastleIvy_WestKeepSweep",
        root_pos=(-15.75, 0.85, -2.55), wall_normal=(-1.0, 0.0, 0.0),
        climb_height=10.2, spread_width=4.2, n_runners=6, cards_per_runner=16,
        leaf_scale=1.60, batter_below_z=(0.15, 0.34, 0.26),
        lean_drift=-2.85, lat_bounds=(-8.5, 8.5), seed=1106,
    )
    add_climbing_ivy(
        parts, bm_ivy, ivy_meta, "CastleIvy_NorthBastion",
        root_pos=(10.4, 10.82, -2.35), wall_normal=(0.0, 1.0, 0.0),
        climb_height=8.4, spread_width=3.4, n_runners=5, cards_per_runner=14,
        leaf_scale=1.52, batter_below_z=(0.15, 0.28, 0.14),
        lean_drift=2.1, lat_bounds=(-4.4, 12.0), seed=1107,
    )

    # 2 Classical Carved Plinth Amphora Urns with Blooming Scarlet Geraniums flanking the Forecourt Parapet Entrance!
    for u_idx, sx_u in enumerate((-1, 1)):
        ux = sx_u * 3.85
        uy = -18.85
        uz = forecourt_surface_z(ux, uy) + 0.34
        add_terracotta_planter(
            parts, bm_ivy, ivy_meta, f"Castle_ForecourtUrn_{sx_u}",
            ux, uy, uz, scale=0.98, amphora_handles=True,
            plinth_h=0.34, plinth_buried=0.26, plinth_mat=m_warm,
            seed=7210 + u_idx * 17, foliage_list=castle_extra_foliage,
        )

    castle_ivy_fol = finalize_ivy_foliage_obj("Castle_IvyFoliage", bm_ivy, ivy_meta)
    castle = prepare_and_join(parts, "Castle_Static", default_uv_scale=0.45)
    finalize_and_export(
        [castle], "castle.glb", bake_ao=True, ao_distance=4.2,
        ao_lift=0.46, preview_name="castle.png", preview_elev=20.0,
        foliage_objs=[castle_ivy_fol] + [f for f in castle_extra_foliage if f is not None],
        ground_weathering=True,
        extra_ground_z_bands=[(-4.8, 0.15)],
    )
    return meta


# ===========================================================================
# 2. ABBEY (Tuscan Romanesque Monastery & Campanile + PIVOT_AbbeyBell)
# ===========================================================================

def build_abbey():
    reset_scene()
    parts = []

    m_stone = "limestone_warm"
    m_trim = "limestone_castle"
    m_dark = "stone_dark"
    m_roof = "terracotta_roof"
    m_marble = "carrara_marble"
    m_wood = "oak_wood"
    m_wdark = "oak_dark"
    m_iron = "wrought_iron"
    m_bronze = "antique_bronze"

    # 1. Deep battered stone plinth skirt (z = -5.0 to 0.0) + monastery terrace pad
    bm = bmesh.new()
    top_p = [(-9.2, -7.2), (8.6, -7.2), (8.6, 7.2), (-9.2, 7.2)]
    vt = [bm.verts.new((x, y, 0.20)) for x, y in top_p]
    vb = [bm.verts.new((x * 1.14, y * 1.16, -5.0)) for x, y in top_p]
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((vt[i], vb[i], vb[ni], vt[ni]))
    bm.faces.new(vt)
    bm.faces.new(list(reversed(vb)))
    parts.append(make_mesh_obj("Abbey_Foundation", bm, m_dark, smooth_angle_deg=20.0))
    parts.append(add_box("Abbey_Terrace", (17.6, 14.2, 0.45), loc=(-0.3, 0.0, 0.15), mat=m_stone, bevel=0.06))

    # 2. Romanesque Abbey Chapel Nave (center x=-1.4, y=-0.4, 9.6m x 12.4m)
    nx, ny = -1.4, -0.4
    nw, nd, nh = 9.4, 12.2, 8.2
    parts.append(add_box("Nave_Body", (nw, nd, nh), loc=(nx, ny, nh * 0.5), mat=m_stone, bevel=0.05))
    # Corner quoins on chapel facade
    for sx in (-1, 1):
        for sy in (-1, 1):
            add_quoins(parts, f"Nave_Q_{sx}_{sy}", nx + sx * nw * 0.5, ny + sy * nd * 0.5, 0.3, nh - 0.2, sx, sy, 0.62, 0.34, 0.48, mat=m_trim)
    # Stone stringcourse & corbel eave frieze
    parts.append(add_box("Nave_Cornice", (nw + 0.44, nd + 0.44, 0.32), loc=(nx, ny, nh - 0.12), mat=m_trim, bevel=0.04))

    # Front & Rear Gable Walls + Terracotta Pitched Roof with exposed oak rafters
    ridge_h = 3.8
    add_gable_wall(parts, "Nave_Gable_S", nw, 0.80, ridge_h, loc=(nx, ny - nd * 0.5 + 0.40, nh), mat=m_stone)
    add_gable_wall(parts, "Nave_Gable_N", nw, 0.80, ridge_h, loc=(nx, ny + nd * 0.5 - 0.40, nh), mat=m_stone)
    add_gable_roof(
        parts, "Nave_Roof", span_x=nw, length_y=nd, ridge_h=ridge_h,
        overhang_x=0.55, overhang_y=0.55, thickness=0.22,
        loc=(nx, ny, nh), mat=m_roof, rafters_mat=m_wdark, rafter_count=14,
    )
    # 3D Terracotta Half-Round Ridge Cap Tiles (`colmi`) along the Abbey Nave Crest!
    add_colmi_cap_run(
        parts, "Abbey_Nave_Colmi",
        (nx, ny + nd * 0.5 + 0.52, nh + ridge_h + 0.24),
        (nx, ny - nd * 0.5 - 0.52, nh + ridge_h + 0.24),
        tile_len=0.42, r_back=0.145, r_front=0.175, mat=m_roof,
    )
    # Wrought-iron gable cross at front chapel peak
    parts.append(add_box("Nave_Cross_V", (0.10, 0.10, 1.25), loc=(nx, ny - nd * 0.5 - 0.15, nh + ridge_h + 0.75), mat=m_iron))
    parts.append(add_box("Nave_Cross_H", (0.72, 0.10, 0.10), loc=(nx, ny - nd * 0.5 - 0.15, nh + ridge_h + 1.05), mat=m_iron))

    # Front Romanesque Arched Portal (-Y)
    pf_y = ny - nd * 0.5  # -6.50 (front limestone wall face of Nave_Body)
    # Stepped double archivolt portal surround (projects out to pf_y - 0.59)
    parts.append(add_arch_block("Portal_Outer", width=4.1, depth=0.68, height=4.4, arch_w=2.7, arch_h=3.6, segs=16, pointed=False, loc=(nx, pf_y - 0.25, 0.2), mat=m_trim, bevel=0.04))
    parts.append(add_arch_block("Portal_Inner", width=3.2, depth=0.42, height=3.8, arch_w=2.1, arch_h=3.15, segs=14, pointed=False, loc=(nx, pf_y - 0.08, 0.2), mat=m_stone, bevel=0.03))
    # Twin marble colonnettes flanking portal
    for sx in (-1, 1):
        add_fluted_column(parts, f"Portal_Col_{sx}", nx + sx * 1.38, pf_y - 0.42, 0.25, 2.35, r_base=0.14, r_top=0.12, mat=m_marble, flutes=12)

    # Dark recessed stone/shadow arch backing proud of Nave_Body (front at pf_y - 0.03, zero z-fighting!)
    door_z0 = 0.36
    door_spring_z = 2.30  # matches Portal_Inner arch springline (0.20 + 3.15 - 1.05)
    door_r = 1.08

    def _build_arched_slab(obj_name, x_in, x_out, y_back, y_front, r_arch, z_bot, z_spr, mat_name, uv_wood=False):
        bm_d = bmesh.new()
        uv_l = bm_d.loops.layers.uv.verify()
        n_cols = 9
        xs = [x_in + (x_out - x_in) * (k / n_cols) for k in range(n_cols + 1)]
        if xs[0] > xs[-1]:
            xs.reverse()
        front_bot, front_top, back_bot, back_top = [], [], [], []
        for xv in xs:
            dx_c = min(abs(xv), r_arch * 0.999)
            zt = max(z_bot + 0.05, z_spr + math.sqrt(max(0.0, r_arch * r_arch - dx_c * dx_c)))
            front_bot.append(bm_d.verts.new((nx + xv, y_front, z_bot)))
            front_top.append(bm_d.verts.new((nx + xv, y_front, zt)))
            back_bot.append(bm_d.verts.new((nx + xv, y_back, z_bot)))
            back_top.append(bm_d.verts.new((nx + xv, y_back, zt)))
        for k in range(n_cols):
            # Front (-Y), back (+Y), top arch rim, bottom sill
            bm_d.faces.new((front_bot[k], front_bot[k + 1], front_top[k + 1], front_top[k]))
            bm_d.faces.new((back_bot[k + 1], back_bot[k], back_top[k], back_top[k + 1]))
            bm_d.faces.new((front_top[k], front_top[k + 1], back_top[k + 1], back_top[k]))
            bm_d.faces.new((front_bot[k + 1], front_bot[k], back_bot[k], back_bot[k + 1]))
        # Left & right vertical edges
        bm_d.faces.new((back_bot[0], front_bot[0], front_top[0], back_top[0]))
        bm_d.faces.new((front_bot[-1], back_bot[-1], back_top[-1], front_top[-1]))
        for f in bm_d.faces:
            for lp in f.loops:
                co = lp.vert.co
                if uv_wood:
                    # Vertical oak plank grain: U along Z, V across X
                    lp[uv_l].uv = (co.z * 0.46, (co.x - nx) * 0.92 + co.y * 0.5)
                else:
                    lp[uv_l].uv = ((co.x - nx) * 0.45, co.z * 0.45)
        return make_mesh_obj(obj_name, bm_d, mat_name, smooth_angle_deg=32.0)

    parts.append(_build_arched_slab(
        "Portal_ShadowBacking", -1.14, 1.14, pf_y + 0.02, pf_y - 0.03,
        r_arch=1.14, z_bot=door_z0, z_spr=door_spring_z, mat_name=m_dark, uv_wood=False,
    ))

    # Arched "oak_dark" double cathedral door panels (pf_y - 0.08 .. pf_y - 0.14, tucked cleanly inside Portal_Inner!)
    for sx in (-1, 1):
        tag = "L" if sx < 0 else "R"
        parts.append(_build_arched_slab(
            f"Portal_DoorLeaf_{tag}", sx * 0.016, sx * 1.07, pf_y - 0.075, pf_y - 0.125,
            r_arch=door_r, z_bot=door_z0, z_spr=door_spring_z, mat_name=m_wdark, uv_wood=True,
        ))
        # Vertical raised oak plank stiles/battens (projecting to pf_y - 0.142) across each cathedral door leaf
        for si, dx_stile in enumerate((0.075, 0.34, 0.62, 0.90)):
            z_arch_lim = door_spring_z + math.sqrt(max(0.0, (door_r - 0.04) ** 2 - dx_stile ** 2)) - 0.05
            sh = max(0.4, z_arch_lim - (door_z0 + 0.04))
            stile = add_box(
                f"Portal_DoorStile_{tag}_{si}", (0.068, 0.022, sh),
                loc=(nx + sx * dx_stile, pf_y - 0.133, door_z0 + 0.04 + sh * 0.5),
                mat=m_wdark,
            )
            uv_planar_01(stile, plane="XZ")
            parts.append(stile)
        # Raised horizontal oak lock-rail & bottom kick-rail on each leaf
        for ri, (rz_r, rh_r) in enumerate(((0.48, 0.16), (1.46, 0.13), (2.26, 0.12))):
            rail = add_box(
                f"Portal_DoorRail_{tag}_{ri}", (0.98, 0.018, rh_r),
                loc=(nx + sx * 0.53, pf_y - 0.131, rz_r), mat=m_wdark,
            )
            parts.append(rail)

    # Central forged wrought-iron meeting astragal seam bar & iron door studs
    parts.append(add_box(
        "Portal_Door_Astragal", (0.055, 0.048, door_spring_z + door_r - door_z0 - 0.03),
        loc=(nx, pf_y - 0.128, door_z0 + (door_spring_z + door_r - door_z0) * 0.5),
        mat=m_iron,
    ))

    # Forged "wrought_iron" medieval strap hinges with fleur-de-lis scroll terminals (front at pf_y - 0.155)
    for hi, hz in enumerate((0.82, 1.58, 2.22)):
        for sx in (-1, 1):
            tag = "L" if sx < 0 else "R"
            strap_len = 0.84
            parts.append(add_box(
                f"Portal_HingeStrap_{tag}_{hi}", (strap_len, 0.026, 0.075),
                loc=(nx + sx * (1.03 - strap_len * 0.5), pf_y - 0.143, hz), mat=m_iron,
            ))
            # Spearhead terminal & C-scroll flourishes at inner end of hinge strap
            tip_x = nx + sx * (1.03 - strap_len)
            parts.append(add_box(
                f"Portal_HingeTip_{tag}_{hi}", (0.11, 0.028, 0.11),
                loc=(tip_x, pf_y - 0.144, hz), rot=(0, math.pi * 0.25, 0), mat=m_iron,
            ))
            for s_curl in (-1, 1):
                c_pts = [
                    (tip_x + sx * 0.14, pf_y - 0.146, hz, 0.014),
                    (tip_x + sx * 0.06, pf_y - 0.148, hz + s_curl * 0.11, 0.012),
                    (tip_x + sx * 0.13, pf_y - 0.149, hz + s_curl * 0.16, 0.009),
                ]
                parts.append(add_tube(f"Portal_HingeScroll_{tag}_{hi}_{s_curl}", c_pts, segs=5, mat=m_iron))
            # Forged iron stud rivets along strap
            for r_i in range(4):
                rx_s = nx + sx * (0.96 - r_i * 0.22)
                parts.append(add_box(
                    f"Portal_HingeStud_{tag}_{hi}_{r_i}", (0.032, 0.018, 0.032),
                    loc=(rx_s, pf_y - 0.151, hz), mat=m_iron,
                ))

    # Twin "antique_bronze" cathedral ring knockers (rosette escutcheons + heavy rings at pf_y - 0.17)
    for sx in (-1, 1):
        tag = "L" if sx < 0 else "R"
        kx = nx + sx * 0.28
        kz = 1.34
        parts.append(add_cylinder(
            f"Portal_KnockerPlate_{tag}", 0.105, 0.088, 0.026, segs=14,
            loc=(kx, pf_y - 0.148, kz + 0.07), rot=(math.pi * 0.5, 0, 0), mat=m_bronze,
        ))
        parts.append(add_cylinder(
            f"Portal_KnockerBoss_{tag}", 0.048, 0.036, 0.036, segs=10,
            loc=(kx, pf_y - 0.162, kz + 0.07), rot=(math.pi * 0.5, 0, 0), mat=m_bronze,
        ))
        # Hanging antique bronze torus knocker ring at y = pf_y - 0.17
        ring_pts = []
        n_rp = 16
        for r_k in range(n_rp + 1):
            ra = 2.0 * math.pi * r_k / n_rp
            ring_pts.append((
                kx + 0.105 * math.cos(ra),
                pf_y - 0.170 - 0.008 * (1.0 - math.sin(ra)),
                kz - 0.02 + 0.105 * math.sin(ra),
                0.021,
            ))
        parts.append(add_tube(f"Portal_KnockerRing_{tag}", ring_pts, segs=7, mat=m_bronze, cap=False, smooth_deg=55.0))
    # Stone entry steps descending in front of portal + twin forged wrought-iron & warm-glow wall lanterns on carved stone corbels!
    for i in range(4):
        parts.append(add_box(f"Abbey_Step_{i}", (4.6 + i * 0.45, 0.52, 0.18), loc=(nx, pf_y - 0.80 - i * 0.44, 0.28 - i * 0.14), mat=m_trim, bevel=0.02))
    for sx in (-1, 1):
        lx_c = nx + sx * 2.42
        parts.append(add_box(f"Abbey_LanternCorbel_{sx}", (0.30, 0.28, 0.54), loc=(lx_c, pf_y - 0.08, 3.06), mat=m_trim, bevel=0.03))
        add_wrought_iron_lantern(
            parts, f"Abbey_PortalLantern_{sx}",
            lx_c, pf_y - 0.20, 3.12, rot_z=0.0, scale=1.14, mode="wall",
            iron_mat=m_iron, glass_mat="window_warm_glow",
        )

    # Recessed Circular Rose Window on chapel front facade (-Y)
    add_rose_window(
        parts, "Abbey_RoseWindow",
        cx=nx, cy=pf_y - 0.06, cz=7.45, radius=1.45, depth=0.44, rot_z=0.0,
        frame_mat=m_trim, glass_mat="stained_glass_glow", spokes=8,
    )

    # Semicircular North Apse (+Y) with half-conical terracotta roof & 3 glowing lancets
    apse_r = 3.2
    apse_y = ny + nd * 0.5 - 0.2
    apse_h = 6.6
    apse_cyl = add_cylinder("Abbey_Apse", apse_r, apse_r * 0.98, apse_h, segs=18, loc=(nx, apse_y, apse_h * 0.5), mat=m_stone, smooth_deg=35.0)
    uv_cylindrical(apse_cyl, scale_u=0.45, scale_v=0.45, radial_r=apse_r)
    parts.append(apse_cyl)
    add_conical_spire(parts, "Abbey_Apse_Roof", apse_r + 0.38, 2.35, segs=18, loc=(nx, apse_y, apse_h), mat=m_roof, bell_cast=0.04)
    for ai in (-0.65, 0.0, 0.65):
        a = math.pi * 0.5 + ai
        add_gothic_window(
            parts, f"Apse_Win_{ai:.1f}",
            nx + math.cos(a) * apse_r, apse_y + math.sin(a) * apse_r, 3.0,
            w=0.68, h=2.1, depth=0.30, rot_z=a + math.pi * 0.5,
            frame_mat=m_trim, glass_mat="stained_glass_glow", pointed=False, mullion=False, sill_corbels=False,
        )

    # Clerestory Romanesque windows along Nave upper west wall
    for wy in (-4.2, -1.6, 1.0, 3.6):
        add_gothic_window(
            parts, f"Nave_Cler_{wy}", nx - nw * 0.5, wy, 5.2,
            w=0.72, h=1.85, depth=0.30, rot_z=-math.pi * 0.5,
            frame_mat=m_trim, glass_mat="window_warm_glow", pointed=False, mullion=False, sill_corbels=False,
        )

    # 3. Arched Side Cloister Colonnade along West Flank (x = -8.6..-6.1, y = -5.6..+4.8)
    cl_x = -8.2
    cl_bays = 5
    bay_len = 2.05
    cl_y0 = -5.4
    # Low cloister stone dwarf-wall parapet
    parts.append(add_box("Cloister_Dwarf", (0.55, cl_bays * bay_len + 0.3, 1.05), loc=(cl_x, cl_y0 + cl_bays * bay_len * 0.5, 0.55), mat=m_stone, bevel=0.03))
    parts.append(add_box("Cloister_Coping", (0.70, cl_bays * bay_len + 0.45, 0.14), loc=(cl_x, cl_y0 + cl_bays * bay_len * 0.5, 1.12), mat=m_trim, bevel=0.025))
    # Cloister arcade open arches + slender marble colonnettes
    for i in range(cl_bays):
        ay = cl_y0 + (i + 0.5) * bay_len
        parts.append(add_arch_block(
            f"Cloister_Arch_{i}", width=bay_len, depth=0.52, height=1.45,
            arch_w=1.48, arch_h=1.08, segs=12, pointed=False,
            loc=(cl_x, ay, 2.60), rot=(0, 0, -math.pi * 0.5), mat=m_trim, bevel=0.02,
        ))
    for i in range(cl_bays + 1):
        py = cl_y0 + i * bay_len
        if i == 0 or i == cl_bays:
            parts.append(add_box(f"Cloister_Pier_{i}", (0.64, 0.64, 4.0), loc=(cl_x, py, 2.0), mat=m_stone, bevel=0.03))
        else:
            add_fluted_column(parts, f"Cloister_Col_{i}", cl_x, py, 1.15, 1.50, r_base=0.14, r_top=0.12, mat=m_marble, flutes=12)
    # Continuous beam & sloping terracotta lean-to roof connecting cloister to nave
    cl_len = cl_bays * bay_len + 0.6
    cl_mid_y = cl_y0 + cl_bays * bay_len * 0.5
    parts.append(add_box("Cloister_Beam", (0.66, cl_len, 0.24), loc=(cl_x, cl_mid_y, 4.05), mat=m_trim, bevel=0.03))
    # Sloped lean-to terracotta roof slab
    lean_span = abs((nx - nw * 0.5) - (cl_x - 0.45))
    lean_drop = 1.15
    lean_ang = math.atan2(lean_drop, lean_span)
    lean_slab = add_box(
        "Cloister_Roof", (math.hypot(lean_span, lean_drop) + 0.25, cl_len + 0.5, 0.20),
        loc=((cl_x - 0.45 + (nx - nw * 0.5)) * 0.5, cl_mid_y, 4.05 + lean_drop * 0.5),
        rot=(0, -lean_ang, 0), mat=m_roof, bevel=0.02,
    )
    bpy.context.view_layer.update()
    uv_slope_roof(lean_slab, scale=0.65)
    parts.append(lean_slab)

    # 4. Tall Square Stone Campanile (Bell Tower) rising to z = 24.0m!
    tx, ty = 5.4, -0.8
    tw = 4.6
    shaft_top = 16.0
    # Lower square tower shaft (z = 0.0 to 16.0)
    parts.append(add_box("Campanile_Shaft", (tw, tw, shaft_top), loc=(tx, ty, shaft_top * 0.5), mat=m_stone, bevel=0.06))
    # Stepped limestone corner buttresses (stepping back at z = 5.6 and z = 11.2)
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(add_box(f"Camp_But1_{sx}_{sy}", (0.95, 0.95, 5.6), loc=(tx + sx * (tw * 0.5 - 0.12), ty + sy * (tw * 0.5 - 0.12), 2.8), mat=m_trim, bevel=0.04))
            parts.append(add_box(f"Camp_But2_{sx}_{sy}", (0.76, 0.76, 5.6), loc=(tx + sx * (tw * 0.5 - 0.16), ty + sy * (tw * 0.5 - 0.16), 8.4), mat=m_trim, bevel=0.04))
            parts.append(add_box(f"Camp_But3_{sx}_{sy}", (0.60, 0.60, 4.8), loc=(tx + sx * (tw * 0.5 - 0.18), ty + sy * (tw * 0.5 - 0.18), 13.6), mat=m_trim, bevel=0.03))

    # Three projecting stringcourse cornices along Campanile shaft
    for cz in (5.6, 11.2, 16.0):
        parts.append(add_box(f"Camp_Cornice_{cz}", (tw + 0.62, tw + 0.62, 0.34), loc=(tx, ty, cz), mat=m_trim, bevel=0.04))
    # Lombardy corbel blind-arch tooth band right under the belfry cornice (z = 15.65)
    for side in range(4):
        sa = side * math.pi * 0.5
        for k in range(-3, 4):
            p = transform_pt_local(tx, ty, 15.68, k * 0.60, -(tw * 0.5 + 0.12), 0.0, sa)
            parts.append(add_box(f"Camp_Tooth_{side}_{k}", (0.18, 0.22, 0.34), loc=p, rot=(0, 0, sa), mat=m_trim))

    # Narrow Romanesque arched slit windows on shaft
    for wz in (7.8, 12.8):
        for side in range(4):
            sa = side * math.pi * 0.5
            wp = transform_pt_local(tx, ty, wz, 0.0, -(tw * 0.5), 0.0, sa)
            add_gothic_window(parts, f"Camp_Slit_{side}_{wz}", wp[0], wp[1], wp[2], w=0.58, h=1.75, depth=0.30, rot_z=sa, frame_mat=m_trim, glass_mat="window_warm_glow", pointed=False, mullion=False, sill_corbels=False)

    # Open 4-Sided Arched Belfry Gallery (z = 16.0 to 20.2)!
    bf_w = 4.4
    bf_h = 4.2
    bf_z0 = 16.0
    pier_s = 0.74
    # 4 corner masonry piers
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(add_box(
                f"Belfry_Pier_{sx}_{sy}", (pier_s, pier_s, bf_h),
                loc=(tx + sx * (bf_w * 0.5 - pier_s * 0.5), ty + sy * (bf_w * 0.5 - pier_s * 0.5), bf_z0 + bf_h * 0.5),
                mat=m_stone, bevel=0.03,
            ))
    # Open double-arches on ALL 4 SIDES with central marble mullion column!
    span_clear = bf_w - 2.0 * pier_s  # 2.92m clear between corner piers
    half_span = span_clear * 0.5      # 1.46m per arch
    sill_h = 0.72
    arch_base_z = bf_z0 + sill_h + 1.45  # 18.17m (colonnette supports twin arches above!)
    for side in range(4):
        sa = side * math.pi * 0.5
        # Low belfry sill balustrade panel
        sp = transform_pt_local(tx, ty, bf_z0 + sill_h * 0.5, 0.0, -(bf_w * 0.5 - 0.28), 0.0, sa)
        parts.append(add_box(f"Belfry_Sill_{side}", (span_clear + 0.08, 0.48, sill_h), loc=sp, rot=(0, 0, sa), mat=m_stone, bevel=0.025))
        sc = transform_pt_local(tx, ty, bf_z0 + sill_h + 0.06, 0.0, -(bf_w * 0.5 - 0.28), 0.0, sa)
        parts.append(add_box(f"Belfry_SillCap_{side}", (span_clear + 0.14, 0.62, 0.12), loc=sc, rot=(0, 0, sa), mat=m_trim, bevel=0.02))

        # Central marble mullion column dividing the double arch
        mp = transform_pt_local(tx, ty, bf_z0 + sill_h + 0.10, 0.0, -(bf_w * 0.5 - 0.28), 0.0, sa)
        add_fluted_column(parts, f"Belfry_Mullion_{side}", mp[0], mp[1], mp[2], 1.50, r_base=0.14, r_top=0.12, mat=m_marble, flutes=12)

        # Twin genuine open semicircular arches side by side!
        for sub in (-1, 1):
            ap = transform_pt_local(tx, ty, arch_base_z, sub * (half_span * 0.5), -(bf_w * 0.5 - 0.28), 0.0, sa)
            parts.append(add_arch_block(
                f"Belfry_Arch_{side}_{sub}",
                width=half_span, depth=0.52, height=(bf_z0 + bf_h) - arch_base_z,
                arch_w=half_span - 0.28, arch_h=1.22, segs=12, pointed=False,
                loc=ap, rot=(0, 0, sa), mat=m_trim, bevel=0.02,
            ))

    # Top belfry carved dentil cornice + oak bell-mounting crossbeam inside
    parts.append(add_box("Belfry_TopCornice", (bf_w + 0.72, bf_w + 0.72, 0.36), loc=(tx, ty, bf_z0 + bf_h + 0.12), mat=m_trim, bevel=0.04))
    bell_pivot = (tx, ty, 19.55)
    parts.append(add_box("Belfry_BellBeam", (bf_w - 0.35, 0.32, 0.32), loc=(tx, ty, bell_pivot[2] + 0.24), mat=m_wdark, bevel=0.02))
    # Cross brace timbers
    parts.append(add_box("Belfry_BellBeamY", (0.28, bf_w - 0.35, 0.26), loc=(tx, ty, bell_pivot[2] + 0.44), mat=m_wdark, bevel=0.02))

    # Hipped Pyramid Terracotta Cap + 3D `colmi` Hip Cap Tiles + Wrought-Iron Cross Finial reaching z = 24.0m
    roof_z = bf_z0 + bf_h + 0.30  # 20.50
    add_hipped_roof(
        parts, "Campanile_Roof", width_x=bf_w + 0.1, depth_y=bf_w + 0.1, height=2.25,
        overhang=0.45, loc=(tx, ty, roof_z), mat=m_roof, rafters_mat=m_wdark, rafter_spacing=0.72,
    )
    camp_hip_half = (bf_w + 0.1) * 0.5 + 0.45
    for hsx in (-1, 1):
        for hsy in (-1, 1):
            add_colmi_cap_run(
                parts, f"Campanile_HipColmi_{hsx}_{hsy}",
                (tx, ty, roof_z + 2.27),
                (tx + hsx * camp_hip_half, ty + hsy * camp_hip_half, roof_z + 0.04),
                tile_len=0.38, r_back=0.118, r_front=0.142, mat=m_roof,
            )
    # Wrought-iron Romanesque Cross Finial (22.75 to 24.05)
    parts.append(add_cylinder("Camp_FinOrb", 0.16, 0.16, 0.28, segs=12, loc=(tx, ty, roof_z + 2.32), mat=m_bronze))
    parts.append(add_box("Camp_Cross_V", (0.10, 0.10, 1.35), loc=(tx, ty, roof_z + 2.95), mat=m_iron, bevel=0.015))
    parts.append(add_box("Camp_Cross_H", (0.82, 0.10, 0.10), loc=(tx, ty, roof_z + 3.22), mat=m_iron, bevel=0.015))

    # 3D Evergreen Climbing Ivy + Tuscan Terracotta Amphora Planters & Monastery Micro-Props
    bm_abbey_ivy = bmesh.new()
    abbey_ivy_meta = []
    abbey_planter_fol = []

    # Twin lathed Tuscan terracotta amphora planters with lush 3D domed bouquets flanking portal steps!
    for sx, sd in ((-1, 2301), (1, 2302)):
        add_terracotta_planter(
            parts, bm_abbey_ivy, abbey_ivy_meta, f"Abbey_PortalPlanter_{sx}",
            cx=nx + sx * 2.85, cy=pf_y - 1.18, z_base=0.46,
            scale=0.98, amphora_handles=True,
            plinth_h=0.30, plinth_buried=0.55, plinth_mat=m_trim, seed=sd,
            foliage_list=abbey_planter_fol,
        )
    # Cloister corner terracotta herb planter & weathered carved limestone monastery bench
    add_terracotta_planter(
        parts, bm_abbey_ivy, abbey_ivy_meta, "Abbey_CloisterPlanter",
        cx=cl_x - 0.58, cy=cl_y0 - 0.45, z_base=0.42,
        scale=0.80, amphora_handles=False,
        plinth_h=0.14, plinth_buried=0.35, plinth_mat=m_stone, seed=2303,
        foliage_list=abbey_planter_fol,
    )
    parts.append(add_box("Abbey_CloisterBench_Seat", (0.48, 1.85, 0.10), loc=(nx - nw * 0.5 - 0.34, -2.2, 0.80), mat=m_trim))
    for by_leg in (-2.9, -1.5):
        parts.append(add_box(f"Abbey_CloisterBench_Leg_{by_leg}", (0.40, 0.16, 0.44), loc=(nx - nw * 0.5 - 0.34, by_leg, 0.55), mat=m_stone))

    # Asymmetric diagonal evergreen ivy tapestries hugging the Nave-to-Campanile inner nook & SE buttress
    add_climbing_ivy(
        parts, bm_abbey_ivy, abbey_ivy_meta, "AbbeyIvy_CampanileNook",
        root_pos=(4.65, -3.15, -0.75), wall_normal=(0.0, -1.0, 0.0),
        climb_height=9.4, spread_width=2.8, n_runners=5, cards_per_runner=15,
        leaf_scale=1.42, batter_below_z=(0.20, 0.22, 0.10),
        lean_drift=1.45, corner_wrap=(-1.30, (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        lat_bounds=(-3.0, 3.05), seed=2201,
    )
    add_climbing_ivy(
        parts, bm_abbey_ivy, abbey_ivy_meta, "AbbeyIvy_TowerEastSweep",
        root_pos=(7.75, -1.25, -0.80), wall_normal=(1.0, 0.0, 0.0),
        climb_height=8.2, spread_width=2.3, n_runners=4, cards_per_runner=14,
        leaf_scale=1.40, batter_below_z=(0.20, 0.22, 0.12),
        lean_drift=0.95, lat_bounds=(-1.82, 2.70), seed=2202,
    )
    # Soft cascading ivy trail spilling over one West cloister dwarf-wall coping bay
    add_climbing_ivy(
        parts, bm_abbey_ivy, abbey_ivy_meta, "AbbeyIvy_CloisterCascade",
        root_pos=(cl_x - 0.34, -0.85, 1.18), wall_normal=(-1.0, 0.0, 0.0),
        climb_height=1.75, spread_width=1.85, n_runners=4, cards_per_runner=8,
        leaf_scale=1.18, drape_mode=True, lean_drift=0.45,
        lat_bounds=(-3.8, 3.8), seed=2204,
    )

    abbey_ivy_fol = finalize_ivy_foliage_obj("Abbey_IvyFoliage", bm_abbey_ivy, abbey_ivy_meta)
    abbey_static = prepare_and_join(parts, "Abbey_Static", default_uv_scale=0.50)

    # 5. SEPARATE TOP-LEVEL PIVOT OBJECT: PIVOT_AbbeyBell (hanging local z = 0 to -1.60)
    bell_parts = []
    # Wooden headstock yoke & iron mounting straps at local z = 0..-0.22
    bell_parts.append(add_box("Bell_Yoke", (1.28, 0.28, 0.26), loc=(0.0, 0.0, -0.04), mat=m_wdark, bevel=0.025))
    for sx in (-1, 1):
        bell_parts.append(add_box(f"Bell_Strap_{sx}", (0.10, 0.34, 0.38), loc=(sx * 0.26, 0.0, -0.10), mat=m_iron))
    # Ringing wheel mounted on +X end of yoke
    wheel_prof = [(0.52, -0.04), (0.60, -0.04), (0.60, 0.04), (0.52, 0.04)]
    bell_parts.append(add_lathe("Bell_Wheel", wheel_prof, segs=18, loc=(0.62, 0.0, -0.02), rot=(0, math.pi * 0.5, 0), mat=m_wood, smooth_deg=35.0, cap_bottom=False, cap_top=False))
    for si in range(4):
        sa = si * math.pi * 0.25
        bell_parts.append(add_box(f"Bell_Spoke_{si}", (0.05, 1.12, 0.07), loc=(0.62, 0.0, -0.02), rot=(sa, 0, 0), mat=m_wood))

    # Sculpted flared antique_bronze church bell (local z = -0.18 down to -1.48)
    # Build thick hollow bell wall profile so underside looks authentically cast!
    bell_prof = [
        (0.0,  -0.18),
        (0.26, -0.22),
        (0.32, -0.34),
        (0.34, -0.58),
        (0.40, -0.88),
        (0.52, -1.18),
        (0.64, -1.38),
        (0.67, -1.46),
        (0.61, -1.48),
        (0.54, -1.40),
        (0.44, -1.16),
        (0.31, -0.82),
        (0.24, -0.45),
        (0.0,  -0.36),
    ]
    bell_parts.append(add_lathe("Bell_Body", bell_prof, segs=24, loc=(0.0, 0.0, 0.0), mat=m_bronze, smooth_deg=50.0, cap_bottom=False, cap_top=False))

    # Iron clapper rod + bronze striker ball hanging down to local z = -1.60
    bell_parts.append(add_cylinder("Bell_ClapperRod", 0.032, 0.028, 1.10, segs=8, loc=(0.0, 0.0, -0.92), mat=m_iron))
    clap_prof = [(0.0, -1.60), (0.09, -1.56), (0.125, -1.48), (0.09, -1.40), (0.0, -1.36)]
    bell_parts.append(add_lathe("Bell_ClapperBall", clap_prof, segs=12, loc=(0.0, 0.0, 0.0), mat=m_bronze, smooth_deg=55.0))

    pivot_bell = prepare_and_join(bell_parts, "PIVOT_AbbeyBell", default_uv_scale=1.0)
    pivot_bell.location = bell_pivot
    bpy.context.view_layer.update()

    finalize_and_export(
        [abbey_static, pivot_bell], "abbey.glb", bake_ao=True, ao_distance=3.8,
        ao_lift=0.48, preview_name="abbey.png", preview_elev=20.0,
        foliage_objs=[abbey_ivy_fol, *abbey_planter_fol], ground_weathering=True,
    )
    return {
        "pivot_name": "PIVOT_AbbeyBell",
        "pivot_blender": [round(c, 3) for c in bell_pivot],
        "pivot_threejs": [round(bell_pivot[0], 3), round(bell_pivot[2], 3), round(-bell_pivot[1], 3)],
        "bell_local_z_range": [0.0, -1.6],
    }


# ===========================================================================
# 3. AQUEDUCT (Roman Two-Tier Stone Arch Aqueduct, 56m x deck z=0, piers z=-24)
# ===========================================================================

def build_aqueduct():
    reset_scene()
    parts = []

    m_stone = "limestone_warm"
    m_trim = "limestone_castle"
    m_dark = "stone_dark"
    m_water = "water_basin"

    total_len = 56.0  # X from -28.0 to +28.0
    n_low = 6
    low_bay = 9.0     # 6 * 9.0 = 54.0m (-27 to +27), +1.0m abutment ends -> exact 56.0m!
    low_depth = 4.2
    up_depth = 3.2

    # Key elevation planes:
    # z = -24.0 : bottom of deep piers
    # z = -11.6 : lower arch spring-line cornice
    # z = -7.2  : lower tier spandrel top / mid cornice bottom
    # z = -6.5  : upper tier base
    # z = -3.8  : upper arch spring-line impost
    # z = -1.2  : upper tier spandrel top / top cornice
    # z =  0.0  : deck top (channel coping stones)

    # 1. Lower Tier — 7 Monumental Battered Piers + 6 Semicircular Arches
    pier_xs = [-27.0 + i * low_bay for i in range(n_low + 1)]
    for i, px in enumerate(pier_xs):
        pw = 2.6 if (0 < i < n_low) else 2.2
        # End abutments shift slightly inward/outward so outer edge hits exactly +/-28.0
        cx = px if (0 < i < n_low) else (-26.9 if i == 0 else 26.9)
        # Tall battered stone pier from z = -24.0 to -11.6
        bm = bmesh.new()
        hx_t, hy_t = pw * 0.5, low_depth * 0.5
        hx_b, hy_b = hx_t + 0.42, hy_t + 0.45
        vt = [bm.verts.new((cx + sx * hx_t, sy * hy_t, -11.55)) for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        vb = [bm.verts.new((cx + sx * hx_b, sy * hy_b, -24.0)) for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        for k in range(4):
            nk = (k + 1) % 4
            bm.faces.new((vt[k], vb[k], vb[nk], vt[nk]))
        bm.faces.new(vt)
        bm.faces.new(list(reversed(vb)))
        parts.append(make_mesh_obj(f"Aq_LowPier_{i}", bm, m_stone, smooth_angle_deg=18.0))

        # Stepped mid-height pier plinth band (z = -17.8)
        parts.append(add_box(f"Aq_PierBand_{i}", (pw + 0.72, low_depth + 0.78, 0.55), loc=(cx, 0.0, -17.8), mat=m_dark, bevel=0.05))

        # Protruding carved spring-line cornice / impost at z = -11.6
        parts.append(add_box(f"Aq_SpringImpost_{i}", (pw + 0.68, low_depth + 0.68, 0.48), loc=(cx, 0.0, -11.6), mat=m_trim, bevel=0.05))

        # Projecting chamfered front/back pier buttresses / cutwaters on -Y and +Y
        for sy in (-1, 1):
            parts.append(add_box(f"Aq_But_{i}_{sy}", (1.15, 0.72, 12.2), loc=(cx, sy * (low_depth * 0.5 + 0.28), -17.9), mat=m_dark, bevel=0.05))
            parts.append(add_box(f"Aq_ButCap_{i}_{sy}", (1.26, 0.84, 0.48), loc=(cx, sy * (low_depth * 0.5 + 0.24), -11.7), rot=(sy * -0.32, 0, 0), mat=m_trim, bevel=0.04))
            # Upper spandrel pilaster rising between lower arches (-11.5 to -7.2)
            parts.append(add_box(f"Aq_Pil_{i}_{sy}", (0.95, 0.36, 4.4), loc=(cx, sy * (low_depth * 0.5 + 0.14), -9.35), mat=m_trim, bevel=0.03))

    # 6 Monumental Lower Semicircular Arches (-11.6 to -7.2)
    for i in range(n_low):
        ax = -27.0 + (i + 0.5) * low_bay
        parts.append(add_arch_block(
            f"Aq_LowArch_{i}", width=low_bay, depth=low_depth, height=4.45,
            arch_w=6.4, arch_h=3.25, segs=18, pointed=False,
            loc=(ax, 0.0, -11.6), mat=m_stone, bevel=0.04,
        ))
        # Protruding radial rusticated Roman voussoir arch-ring stones + stepped central keystone on both faces!
        r_v = 3.38
        for k in range(13):
            a = math.pi * k / 12.0
            vx = ax + math.cos(a) * r_v
            vz = -11.55 + math.sin(a) * r_v
            is_key = (k == 6)
            alt_rust = (k % 2 == 1)
            v_depth = 0.34 if is_key else (0.25 if alt_rust else 0.19)
            v_len = 0.96 if is_key else (0.68 if alt_rust else 0.60)
            for sy in (-1, 1):
                parts.append(add_box(
                    f"Aq_Vous_{i}_{k}_{sy}",
                    (0.58 if is_key else 0.40, v_depth, v_len),
                    loc=(vx, sy * (low_depth * 0.5 + v_depth * 0.34), vz),
                    rot=(0, -(a - math.pi * 0.5), 0),
                    mat=m_stone if (alt_rust and not is_key) else m_trim, bevel=0.025,
                ))

    # Historic Wrought-Iron Structural Tie-Rod Anchor Plates (`Catene`) on Lower Spandrel Piers
    for i in range(n_low + 1):
        px_l = -27.0 + i * low_bay
        for sy in (-1, 1):
            cy_cat = sy * (low_depth * 0.5 + 0.34)
            parts.append(add_box(f"Aq_LowCatHub_{i}_{sy}", (0.16, 0.08, 0.16), loc=(px_l, cy_cat, -8.55), mat="wrought_iron"))
            parts.append(add_box(f"Aq_LowCatBar_{i}_{sy}", (0.11, 0.06, 1.18), loc=(px_l, cy_cat, -8.55), rot=(0, 0.24 * sy, 0), mat="wrought_iron"))
            for sz_c in (-0.52, 0.52):
                parts.append(add_torus_ring(
                    f"Aq_LowCatRing_{i}_{sy}_{sz_c:+.2f}", 0.11, 0.026, major_segs=10, minor_segs=5,
                    loc=(px_l + sz_c * 0.22 * sy, cy_cat, -8.55 + sz_c),
                    rot=(math.pi * 0.5, 0, 0), mat="wrought_iron",
                ) if "add_torus_ring" in globals() else add_cylinder(
                    f"Aq_LowCatCurl_{i}_{sy}_{sz_c:+.2f}", 0.10, 0.10, 0.06, segs=10,
                    loc=(px_l + sz_c * 0.22 * sy, cy_cat, -8.55 + sz_c),
                    rot=(math.pi * 0.5, 0, 0), mat="wrought_iron",
                ))

    # Continuous Heavy Mid-Tier Entablature Cornice (-7.2 to -6.5)
    parts.append(add_box("Aq_MidEntab", (total_len, low_depth + 0.45, 0.42), loc=(0.0, 0.0, -7.02), mat=m_stone, bevel=0.04))
    parts.append(add_box("Aq_MidCornice", (total_len + 0.36, low_depth + 0.92, 0.36), loc=(0.0, 0.0, -6.66), mat=m_trim, bevel=0.05))

    # 2. Upper Tier — 12 Crisp Roman Arcade Arches (-6.5 to -1.15) with 3D Rusticated Voussoirs & Keystones!
    n_up = 12
    up_bay = 4.5  # 12 * 4.5 = 54.0m (-27 to +27)
    for i in range(n_up):
        ax = -27.0 + (i + 0.5) * up_bay
        parts.append(add_arch_block(
            f"Aq_UpArch_{i}", width=up_bay, depth=up_depth, height=5.35,
            arch_w=2.95, arch_h=4.15, segs=14, pointed=False,
            loc=(ax, 0.0, -6.5), mat=m_stone, bevel=0.035,
        ))
        # Radial rusticated voussoirs & stepped central keystone around upper-tier semicircular arch head (spring z = -3.825, r = 1.475)
        r_uv = 1.58
        z_uspring = -6.5 + (4.15 - 2.95 * 0.5)
        for k in range(9):
            a_u = math.pi * k / 8.0
            uvx = ax + math.cos(a_u) * r_uv
            uvz = z_uspring + math.sin(a_u) * r_uv
            is_ukey = (k == 4)
            u_alt = (k % 2 == 1)
            ud = 0.24 if is_ukey else (0.17 if u_alt else 0.13)
            ul = 0.56 if is_ukey else (0.40 if u_alt else 0.34)
            for sy in (-1, 1):
                parts.append(add_box(
                    f"Aq_UpVous_{i}_{k}_{sy}",
                    (0.34 if is_ukey else 0.26, ud, ul),
                    loc=(uvx, sy * (up_depth * 0.5 + ud * 0.36), uvz),
                    rot=(0, -(a_u - math.pi * 0.5), 0),
                    mat=m_stone if (u_alt and not is_ukey) else m_trim, bevel=0.02,
                ))
    # Upper end abutment blocks sealing -28..-27 and +27..+28 cleanly
    for sx in (-1, 1):
        parts.append(add_box(f"Aq_EndAbut_Low_{sx}", (1.1, low_depth, 4.5), loc=(sx * 27.45, 0.0, -9.35), mat=m_stone, bevel=0.04))
        parts.append(add_box(f"Aq_EndAbut_Up_{sx}", (1.1, up_depth, 5.4), loc=(sx * 27.45, 0.0, -3.8), mat=m_stone, bevel=0.04))

    # Upper pier pilasters, spring-line impost collars & wrought-iron tie-rod anchor plates (`catene`)
    for i in range(n_up + 1):
        px = -27.0 + i * up_bay
        parts.append(add_box(f"Aq_UpImpost_{i}", (1.65, up_depth + 0.42, 0.28), loc=(px, 0.0, -3.82), mat=m_trim, bevel=0.03))
        for sy in (-1, 1):
            parts.append(add_box(f"Aq_UpPil_{i}_{sy}", (0.58, 0.26, 5.25), loc=(px, sy * (up_depth * 0.5 + 0.10), -3.85), mat=m_trim, bevel=0.025))
            cy_ucat = sy * (up_depth * 0.5 + 0.24)
            parts.append(add_box(f"Aq_UpCatHub_{i}_{sy}", (0.12, 0.06, 0.12), loc=(px, cy_ucat, -2.05), mat="wrought_iron"))
            parts.append(add_box(f"Aq_UpCatBarA_{i}_{sy}", (0.07, 0.045, 0.72), loc=(px, cy_ucat, -2.05), rot=(0, 0.42, 0), mat="wrought_iron"))
            parts.append(add_box(f"Aq_UpCatBarB_{i}_{sy}", (0.07, 0.045, 0.72), loc=(px, cy_ucat, -2.05), rot=(0, -0.42, 0), mat="wrought_iron"))

    # 3. Top Carved Limestone Cornice & Recessed Water Channel Trough (deck top at z = 0.0!)
    parts.append(add_box("Aq_TopCornice", (total_len + 0.42, up_depth + 0.72, 0.34), loc=(0.0, 0.0, -1.02), mat=m_trim, bevel=0.05))
    # Trough bed slab (-0.95 to -0.72)
    parts.append(add_box("Aq_TroughFloor", (total_len, up_depth + 0.16, 0.34), loc=(0.0, 0.0, -0.82), mat=m_dark, bevel=0.03))
    # Twin parapet channel walls rising cleanly up to exact deck top z = 0.0!
    for sy in (-1, 1):
        parts.append(add_box(f"Aq_ChannelWall_{sy}", (total_len, 0.68, 0.74), loc=(0.0, sy * 1.24, -0.45), mat=m_stone, bevel=0.03))
        parts.append(add_box(f"Aq_ChannelCap_{sy}", (total_len + 0.16, 0.84, 0.16), loc=(0.0, sy * 1.24, -0.08), mat=m_trim, bevel=0.025))

    # Luminous water_basin strip flowing inside the top recessed channel trough!
    parts.append(add_box("Aq_WaterStrip", (total_len - 0.10, 1.82, 0.08), loc=(0.0, 0.0, -0.26), mat=m_water))

    # 4. Asymmetric Diagonal Evergreen Ivy Tapestries & Mid-Cornice Cascade across Lower Stone Piers
    # `lat_bounds` wraps outer shoots 90 deg around each 2.6m pier corner onto the inner arch cheeks
    # so zero leaves ever float in the open arch voids!
    bm_aq_ivy = bmesh.new()
    aq_ivy_meta = []
    aqueduct_pier_ivy = [
        # Pier 2 (cx = -9.0, x in [-10.28, -7.72])
        ("AqIvy_P2_Front", (-9.25, -2.44, -22.2), (0.0, -1.0, 0.0), 14.4, 1.75, 5, 15, 1.65, (-11.60, 0.012, 0.32), False,  0.75, (-1.03, 1.53), 3301),
        ("AqIvy_P2_Back",  (-8.80,  2.44, -21.2), (0.0,  1.0, 0.0), 11.2, 1.60, 4, 13, 1.60, (-11.60, 0.012, 0.32), False,  0.70, (-1.48, 1.08), 3302),
        # Pier 3 (cx = 0.0, x in [-1.28, +1.28])
        ("AqIvy_P3_Front", ( 0.25, -2.44, -22.8), (0.0, -1.0, 0.0), 10.6, 1.80, 4, 13, 1.62, (-11.60, 0.012, 0.32), False, -0.70, (-1.53, 1.03), 3303),
        ("AqIvy_P3_Back",  (-0.20,  2.44, -21.8), (0.0,  1.0, 0.0), 13.8, 1.70, 5, 14, 1.65, (-11.60, 0.012, 0.32), False, -0.75, (-1.08, 1.48), 3304),
        # Pier 4 (cx = +9.0, x in [7.72, 10.28]) + mid-tier cornice drape over solid spandrel haunch!
        ("AqIvy_P4_Front", ( 8.75, -2.44, -19.8), (0.0, -1.0, 0.0), 12.8, 1.75, 4, 14, 1.60, (-11.60, 0.012, 0.32), False,  0.80, (-1.03, 1.53), 3305),
        ("AqIvy_P4_Drape", ( 9.25, -2.26,  -6.58), (0.0, -1.0, 0.0),  2.7, 1.85, 4,  9, 1.42, None,                  True,   0.35, (-1.50, 1.15), 3315),
        ("AqIvy_P4_Back",  ( 9.15,  2.44, -18.8), (0.0,  1.0, 0.0), 10.4, 1.60, 4, 12, 1.55, (-11.60, 0.012, 0.32), False,  0.65, (-1.13, 1.43), 3306),
        # Pier 5 (cx = +18.0, x in [16.72, 19.28])
        ("AqIvy_P5_Front", (18.20, -2.44, -18.8), (0.0, -1.0, 0.0),  7.8, 1.65, 3, 11, 1.52, (-11.60, 0.012, 0.32), False, -0.60, (-1.48, 1.08), 3307),
        ("AqIvy_P5_Back",  (17.85,  2.44, -18.0), (0.0,  1.0, 0.0),  9.2, 1.55, 3, 11, 1.52, (-11.60, 0.012, 0.32), False, -0.60, (-1.43, 1.13), 3308),
    ]
    for p_name, r_pos, w_nrm, ch, sw, nr, cpr, lsc, bat, is_drp, drift, l_bnd, sd in aqueduct_pier_ivy:
        add_climbing_ivy(
            parts, bm_aq_ivy, aq_ivy_meta, p_name,
            root_pos=r_pos, wall_normal=w_nrm,
            climb_height=ch, spread_width=sw,
            n_runners=nr, cards_per_runner=cpr,
            leaf_scale=lsc, drape_mode=is_drp, batter_below_z=bat,
            lean_drift=drift, lat_bounds=l_bnd, seed=sd,
        )

    aq_ivy_fol = finalize_ivy_foliage_obj("Aqueduct_IvyFoliage", bm_aq_ivy, aq_ivy_meta)
    aqueduct = prepare_and_join(parts, "Aqueduct_Static", default_uv_scale=0.38)
    finalize_and_export(
        [aqueduct], "aqueduct.glb", bake_ao=True, ao_distance=4.5,
        ao_lift=0.46, preview_name="aqueduct.png", preview_elev=16.0,
        foliage_objs=[aq_ivy_fol], ground_weathering=True,
        extra_ground_z_bands=[(-24.0, -13.2), (-11.8, -6.4), (-1.45, -0.55)],
    )
    return {"length_x": [-28.0, 28.0], "deck_top_z": 0.0, "pier_bottom_z": -24.0}


# ===========================================================================
# 4. BRIDGE (Classical Tuscan Stone Arch Bridge)
# ===========================================================================

def build_bridge():
    reset_scene()
    parts = []

    m_stone = "limestone_warm"
    m_trim = "limestone_castle"
    m_dark = "stone_dark"

    L = 14.5         # X from -7.25 to +7.25
    W = 4.6          # Y from -2.30 to +2.30
    half_L = L * 0.5
    half_W = W * 0.5
    z_bot = -3.2     # Deep stone abutments
    arch_r = 3.10    # Span 6.2m semicircular arch
    arch_cz = -1.20  # Crown at -1.20 + 3.10 = +1.90m clearance!

    def deck_z(x):
        # Smooth graceful classical bridge curve from z=0.40 at ends to z=2.30 at crest
        t = min(1.0, abs(x) / half_L)
        return 0.40 + 1.90 * (0.5 * (1.0 + math.cos(math.pi * t))) ** 0.85

    def under_z(x):
        if abs(x) < arch_r - 1e-4:
            return arch_cz + math.sqrt(max(0.0, arch_r * arch_r - x * x))
        return z_bot

    # 1. Main Sculpted Curved Masonry Bridge Body (bmesh with true semicircular arch vault & curved hump deck)
    n_x = 36
    # Ensure exact sample points at -arch_r and +arch_r so arch springing is razor-crisp!
    xs_left = [(-half_L + (half_L - arch_r) * i / 8.0) for i in range(8)]
    xs_arch = [(-arch_r * math.cos(math.pi * i / 20.0)) for i in range(21)]
    xs_right = [(arch_r + (half_L - arch_r) * i / 8.0) for i in range(1, 9)]
    xs = xs_left + xs_arch + xs_right

    bm = bmesh.new()
    f_top, f_bot, b_top, b_bot = [], [], [], []
    # Slight batter on abutments below water
    for x in xs:
        zt = deck_z(x)
        zb = under_z(x)
        # Front (-Y) and Back (+Y) bridge faces
        f_top.append(bm.verts.new((x, -half_W, zt)))
        f_bot.append(bm.verts.new((x, -half_W, zb)))
        b_top.append(bm.verts.new((x, half_W, zt)))
        b_bot.append(bm.verts.new((x, half_W, zb)))

    for i in range(len(xs) - 1):
        # Front spandrel face (-Y)
        bm.faces.new((f_bot[i], f_bot[i + 1], f_top[i + 1], f_top[i]))
        # Back spandrel face (+Y)
        bm.faces.new((b_top[i], b_top[i + 1], b_bot[i + 1], b_bot[i]))
        # Curved road top deck
        bm.faces.new((f_top[i], f_top[i + 1], b_top[i + 1], b_top[i]))
        # Arch intrados vault / abutment bottom
        bm.faces.new((b_bot[i], b_bot[i + 1], f_bot[i + 1], f_bot[i]))

    # End caps at x = -half_L and x = +half_L
    bm.faces.new((f_bot[0], f_top[0], b_top[0], b_bot[0]))
    bm.faces.new((b_bot[-1], b_top[-1], f_top[-1], f_bot[-1]))

    # Deep vertical pier side-walls flanking the arch opening (at x = -arch_r and +arch_r, z = z_bot..arch_cz)
    idx_l = len(xs_left)
    idx_r = len(xs_left) + len(xs_arch) - 1
    # Close step from z_bot up to arch_cz at springing points
    vl_fl = bm.verts.new((-arch_r, -half_W, z_bot))
    vl_bl = bm.verts.new((-arch_r, half_W, z_bot))
    bm.faces.new((vl_fl, f_bot[idx_l], b_bot[idx_l], vl_bl))
    vr_fr = bm.verts.new((arch_r, -half_W, z_bot))
    vr_br = bm.verts.new((arch_r, half_W, z_bot))
    bm.faces.new((vr_br, b_bot[idx_r], f_bot[idx_r], vr_fr))

    body = make_mesh_obj("Bridge_Body", bm, m_stone, smooth_angle_deg=28.0)
    parts.append(body)

    # Extra-solid battered submerged stone abutment blocks on left/right ends
    for sx in (-1, 1):
        ax = sx * (arch_r + (half_L - arch_r) * 0.5)
        aw = (half_L - arch_r)
        parts.append(add_box(f"Bridge_AbutBase_{sx}", (aw + 0.15, W + 0.36, 1.9), loc=(ax, 0.0, z_bot + 0.95), mat=m_dark, bevel=0.05))
        # Upstream & downstream stone cutwater buttresses
        for sy in (-1, 1):
            parts.append(add_cylinder(f"Bridge_Cutwater_{sx}_{sy}", 0.58, 0.44, 2.4, segs=6, loc=(sx * (arch_r + 0.48), sy * (half_W + 0.24), -1.8), mat=m_dark, smooth_deg=20.0))

    # 2. Curved Flagstone Roadway Strip (dark cobble stone surface sitting cleanly atop deck)
    bm_r = bmesh.new()
    rw = half_W - 0.52
    r_fl, r_bl = [], []
    for x in xs:
        zt = deck_z(x) + 0.04
        r_fl.append(bm_r.verts.new((x, -rw, zt)))
        r_bl.append(bm_r.verts.new((x, rw, zt)))
    for i in range(len(xs) - 1):
        bm_r.faces.new((r_fl[i], r_fl[i + 1], r_bl[i + 1], r_bl[i]))
    ret = bmesh.ops.extrude_face_region(bm_r, geom=bm_r.faces[:])
    ext_v = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm_r, vec=(0, 0, -0.08), verts=ext_v)
    parts.append(make_mesh_obj("Bridge_Roadway", bm_r, m_dark, smooth_angle_deg=35.0))

    # 3. Protruding Stone Voussoir Arch Ring & Sculpted Keystone on both -Y and +Y faces
    n_vous = 21
    for i in range(n_vous):
        a = math.pi * (0.04 + 0.92 * i / (n_vous - 1))
        r_mid = arch_r + 0.24
        vx = math.cos(a) * r_mid
        vz = arch_cz + math.sin(a) * r_mid
        is_key = (i == n_vous // 2)
        for sy in (-1, 1):
            parts.append(add_box(
                f"Bridge_Vous_{i}_{sy}",
                (0.46 if is_key else 0.34, 0.26 if is_key else 0.16, 0.72 if is_key else 0.54),
                loc=(vx, sy * (half_W + 0.06), vz),
                rot=(0, -(a - math.pi * 0.5), 0),
                mat=m_trim, bevel=0.025,
            ))

    # 4. Curved Projecting Belt Course + Low Beveled Stone Parapet Walls + Coping Stones
    para_h = 0.92
    para_t = 0.42
    for sy in (-1, 1):
        yc = sy * (half_W - para_t * 0.5)
        # Parapet wall extruded along exact deck curve
        bm_p = bmesh.new()
        p_in_b, p_out_b, p_in_t, p_out_t = [], [], [], []
        for x in xs:
            z0 = deck_z(x) - 0.04
            z1 = z0 + para_h
            yi = yc - sy * (para_t * 0.5)
            yo = yc + sy * (para_t * 0.5)
            p_in_b.append(bm_p.verts.new((x, yi, z0)))
            p_out_b.append(bm_p.verts.new((x, yo, z0)))
            p_in_t.append(bm_p.verts.new((x, yi, z1)))
            p_out_t.append(bm_p.verts.new((x, yo, z1)))
        for i in range(len(xs) - 1):
            bm_p.faces.new((p_out_b[i], p_out_b[i + 1], p_out_t[i + 1], p_out_t[i]))
            bm_p.faces.new((p_in_t[i], p_in_t[i + 1], p_in_b[i + 1], p_in_b[i]))
            bm_p.faces.new((p_in_t[i], p_out_t[i], p_out_t[i + 1], p_in_t[i + 1]))
            bm_p.faces.new((p_out_b[i], p_in_b[i], p_in_b[i + 1], p_out_b[i + 1]))
        bm_p.faces.new((p_in_b[0], p_out_b[0], p_out_t[0], p_in_t[0]))
        bm_p.faces.new((p_out_b[-1], p_in_b[-1], p_in_t[-1], p_out_t[-1]))
        parts.append(make_mesh_obj(f"Bridge_Parapet_{sy}", bm_p, m_stone, smooth_angle_deg=25.0))

        # Overhanging beveled coping stones & deck stringcourse along curve
        bm_c = bmesh.new()
        c_in_b, c_out_b, c_in_t, c_out_t = [], [], [], []
        cop_w = para_t + 0.18
        for x in xs:
            z0 = deck_z(x) + para_h - 0.05
            z1 = z0 + 0.16
            yi = yc - sy * (cop_w * 0.5)
            yo = yc + sy * (cop_w * 0.5)
            c_in_b.append(bm_c.verts.new((x, yi, z0)))
            c_out_b.append(bm_c.verts.new((x, yo, z0)))
            c_in_t.append(bm_c.verts.new((x, yi, z1)))
            c_out_t.append(bm_c.verts.new((x, yo, z1)))
        for i in range(len(xs) - 1):
            bm_c.faces.new((c_out_b[i], c_out_b[i + 1], c_out_t[i + 1], c_out_t[i]))
            bm_c.faces.new((c_in_t[i], c_in_t[i + 1], c_in_b[i + 1], c_in_b[i]))
            bm_c.faces.new((c_in_t[i], c_out_t[i], c_out_t[i + 1], c_in_t[i + 1]))
            bm_c.faces.new((c_out_b[i], c_in_b[i], c_in_b[i + 1], c_out_b[i + 1]))
        bm_c.faces.new((c_in_b[0], c_out_b[0], c_out_t[0], c_in_t[0]))
        bm_c.faces.new((c_out_b[-1], c_in_b[-1], c_in_t[-1], c_out_t[-1]))
        parts.append(make_mesh_obj(f"Bridge_Coping_{sy}", bm_c, m_trim, smooth_angle_deg=28.0))

        # Mid-bridge decorative pier pilasters over the keystone
        parts.append(add_box(f"Bridge_MidPier_{sy}", (0.76, para_t + 0.22, para_h + 0.34), loc=(0.0, yc, deck_z(0.0) + para_h * 0.5 + 0.08), mat=m_trim, bevel=0.04))

    # 5. Four Classical Corner Stone Bollards with Carved Ball Finials
    for sx in (-1, 1):
        for sy in (-1, 1):
            bx = sx * (half_L - 0.36)
            by = sy * (half_W - 0.24)
            bz = deck_z(bx)
            parts.append(add_box(f"Bollard_Base_{sx}_{sy}", (0.76, 0.76, 1.32), loc=(bx, by, bz + 0.56), mat=m_trim, bevel=0.04))
            parts.append(add_box(f"Bollard_Cap_{sx}_{sy}", (0.90, 0.90, 0.16), loc=(bx, by, bz + 1.26), mat=m_trim, bevel=0.03))
            fin_p = [(0.24, 0.0), (0.14, 0.12), (0.28, 0.30), (0.26, 0.44), (0.12, 0.56), (0.0, 0.60)]
            parts.append(add_lathe(f"Bollard_Fin_{sx}_{sy}", fin_p, segs=12, loc=(bx, by, bz + 1.34), mat=m_trim, smooth_deg=48.0))

    # 6. Tuscan Terracotta Amphora Planters Flanking Bridge Abutment Piers + Asymmetric Evergreen Ivy
    bm_br_ivy = bmesh.new()
    br_ivy_meta = []
    br_planter_fol = []

    # Dressed-stone inner wheel-guard kerbs & 4 Tuscan terracotta planters flanking abutment piers
    for sy in (-1, 1):
        for kx in (-4.4, 0.0, 4.4):
            parts.append(add_box(
                f"Bridge_WheelKerb_{sy}_{kx}", (2.6, 0.18, 0.16),
                loc=(kx, sy * (half_W - 0.50), deck_z(kx) + 0.06),
                rot=(0, -0.11 * (kx / 4.4 if kx != 0 else 0.0), 0), mat=m_trim,
            ))
    for sx in (-1, 1):
        for sy in (-1, 1):
            px_u = sx * (half_L - 1.15)
            py_u = sy * (half_W - 0.76)
            pz_u = deck_z(px_u) + 0.18
            add_terracotta_planter(
                parts, bm_br_ivy, br_ivy_meta, f"Bridge_Planter_{sx}_{sy}",
                cx=px_u, cy=py_u, z_base=pz_u,
                scale=0.80, amphora_handles=True,
                plinth_h=0.16, plinth_buried=0.22, plinth_mat=m_trim,
                seed=4500 + (sx + 1) * 10 + (sy + 1),
                foliage_list=br_planter_fol,
            )

    # Asymmetric river-cutwater climbing ivy & uneven cascading arch/parapet trails
    # Clamped strictly to solid abutment/spandrel stone (`|x| in [2.6, 7.12]`) so zero leaves
    # ever dangle in the open arch void or extend past x = +/-7.25!
    bridge_ivy_specs = [
        # -Y elevation (right_vec = +X)
        ("BridgeIvy_Climb_SW", (-4.65, -(half_W + 0.03), -1.35), (0.0, -1.0, 0.0), 3.15, 2.05, 4, 10, 1.15, False, -0.75, (-2.45, 1.35), 4401),
        ("BridgeIvy_Drape_SE", ( 3.85, -(half_W + 0.03), deck_z(3.85) + 0.96), (0.0, -1.0, 0.0), 2.15, 2.05, 4,  9, 1.12, True,   0.65, (-1.15, 3.10), 4402),
        ("BridgeIvy_Drape_SW", (-5.75, -(half_W + 0.03), deck_z(5.75) + 0.96), (0.0, -1.0, 0.0), 1.65, 1.45, 3,  7, 1.04, True,   0.40, (-1.30, 1.85), 4403),
        # +Y elevation (right_vec = -X)
        ("BridgeIvy_Climb_NE", ( 4.65,  (half_W + 0.03), -1.35), (0.0,  1.0, 0.0), 3.20, 2.05, 4, 10, 1.15, False, -0.75, (-2.45, 1.35), 4411),
        ("BridgeIvy_Drape_NW", (-3.85,  (half_W + 0.03), deck_z(3.85) + 0.96), (0.0,  1.0, 0.0), 2.15, 2.05, 4,  9, 1.12, True,   0.65, (-1.15, 3.10), 4412),
        ("BridgeIvy_Drape_NE", ( 5.75,  (half_W + 0.03), deck_z(5.75) + 0.96), (0.0,  1.0, 0.0), 1.65, 1.45, 3,  7, 1.04, True,   0.40, (-1.30, 1.85), 4413),
    ]
    for p_name, r_pos, w_nrm, ch, sw, nr, cpr, lsc, is_drp, drift, l_bnd, sd in bridge_ivy_specs:
        add_climbing_ivy(
            parts, bm_br_ivy, br_ivy_meta, p_name,
            root_pos=r_pos, wall_normal=w_nrm,
            climb_height=ch, spread_width=sw,
            n_runners=nr, cards_per_runner=cpr,
            leaf_scale=lsc, drape_mode=is_drp, lean_drift=drift,
            lat_bounds=l_bnd, seed=sd,
        )

    br_ivy_fol = finalize_ivy_foliage_obj("Bridge_IvyFoliage", bm_br_ivy, br_ivy_meta)
    bridge = prepare_and_join(parts, "Bridge_Static", default_uv_scale=0.52)
    finalize_and_export(
        [bridge], "bridge.glb", bake_ao=True, ao_distance=3.2,
        ao_lift=0.50, preview_name="bridge.png", preview_elev=20.0,
        foliage_objs=[br_ivy_fol, *br_planter_fol], ground_weathering=True,
    )
    return {"length_x": [-7.25, 7.25], "width_y": [-2.3, 2.3], "deck_z_end": 0.40, "deck_z_crest": 2.30, "arch_clearance_z": 1.90}


# ===========================================================================
# 5. WINDMILL (Tuscan Stone & Timber Windmill + PIVOT_WindmillBlades)
# ===========================================================================

def build_windmill():
    reset_scene()
    parts = []

    m_stone = "limestone_warm"
    m_trim = "limestone_castle"
    m_dark = "stone_dark"
    m_roof = "terracotta_roof"
    m_wood = "oak_wood"
    m_wdark = "oak_dark"
    m_iron = "wrought_iron"
    m_bronze = "antique_bronze"
    m_sail = "sail_linen"

    # 1. Deep Battered Stone Foundation Skirt (z = -3.5 to 0.0) & Tapered Tower (z = 0.0 to 11.2)
    r_bot, r_top, tower_h = 3.50, 2.40, 11.2
    skirt = add_cylinder("WM_Skirt", 3.92, r_bot + 0.08, 3.6, segs=18, loc=(0.0, 0.0, -1.75), mat=m_dark, smooth_deg=38.0)
    uv_cylindrical(skirt, scale_u=0.45, scale_v=0.45, radial_r=3.7)
    parts.append(skirt)

    # Molded stone base plinth collar
    parts.append(add_cylinder("WM_PlinthRing", r_bot + 0.16, r_bot + 0.04, 0.45, segs=18, loc=(0.0, 0.0, 0.22), mat=m_trim, smooth_deg=38.0))

    # Tapered limestone cylinder tower
    tower = add_cylinder("WM_Tower", r_bot, r_top, tower_h, segs=18, loc=(0.0, 0.0, tower_h * 0.5), mat=m_stone, smooth_deg=38.0)
    uv_cylindrical(tower, scale_u=0.45, scale_v=0.45, radial_r=3.0)
    parts.append(tower)

    # Decorative limestone belt ring + upper curb gear-track collar
    parts.append(add_cylinder("WM_MidRing", 2.94, 2.90, 0.28, segs=18, loc=(0.0, 0.0, 6.2), mat=m_trim))
    parts.append(add_cylinder("WM_CurbRing", r_top + 0.22, r_top + 0.26, 0.42, segs=18, loc=(0.0, 0.0, tower_h - 0.10), mat=m_wdark))

    # 2. Recessed Arched Wooden Doorway at -Y with Stone Entry Steps & Leaned Millstone
    parts.append(add_arch_block(
        "WM_DoorFrame", width=2.25, depth=0.78, height=2.45,
        arch_w=1.35, arch_h=2.05, segs=14, pointed=False,
        loc=(0.0, -r_bot + 0.08, 0.0), mat=m_trim, bevel=0.03,
    ))
    # Arched dark-oak double miller's door seated proud of tower cylinder (-3.50) inside frame reveal (-3.81)
    wm_door = add_arch_block(
        "WM_DoorShadow", width=1.44, depth=0.08, height=2.10,
        arch_w=0.02, arch_h=0.04, segs=8, pointed=False,
        loc=(0.0, -r_bot - 0.04, 0.02), mat=m_dark, bevel=0.005,
    )
    parts.append(wm_door)
    for pi, px_d in enumerate((-0.48, -0.16, 0.16, 0.48)):
        ph = 1.98 if abs(px_d) < 0.25 else 1.84
        parts.append(add_box(
            f"WM_DoorPlank_{pi}", (0.295, 0.09, ph),
            loc=(px_d, -r_bot - 0.09, ph * 0.5 + 0.02), mat=m_wdark, bevel=0.012,
        ))
    for hz in (0.62, 1.44):
        for sx in (-1, 1):
            parts.append(add_box(f"WM_DoorStrap_{hz}_{sx}", (0.52, 0.04, 0.075), loc=(sx * 0.34, -r_bot - 0.145, hz), mat=m_iron))
    parts.append(add_cylinder("WM_DoorRing", 0.065, 0.065, 0.03, segs=14, loc=(0.14, -r_bot - 0.165, 1.02), rot=(math.pi * 0.5, 0, 0), mat=m_bronze))
    # Authentic carved limestone millstone wheel leaned beside the windmill steps!
    ms = add_cylinder("WM_Millstone", 0.62, 0.62, 0.18, segs=22, loc=(-1.55, -r_bot - 0.28, 0.54), rot=(math.radians(76), 0, math.radians(-24)), mat=m_trim, bevel=0.02)
    parts.append(ms)
    parts.append(add_cylinder("WM_MillstoneEye", 0.14, 0.14, 0.21, segs=12, loc=(-1.55, -r_bot - 0.28, 0.54), rot=(math.radians(76), 0, math.radians(-24)), mat=m_dark))
    # Curved stone steps & wrought-iron coaching lantern beside doorway
    for i in range(3):
        parts.append(add_box(f"WM_Step_{i}", (2.2 + i * 0.36, 0.45, 0.18), loc=(0.0, -r_bot - 0.32 - i * 0.38, 0.22 - i * 0.14), mat=m_trim, bevel=0.025))
    add_wrought_iron_lantern(
        parts, "WM_DoorLantern",
        1.28, -r_bot + 0.22, 1.92, rot_z=0.0, scale=0.82, mode="wall",
        iron_mat=m_iron, glass_mat="window_warm_glow",
    )

    # 3. Wrap-Around Timber Gallery Deck & Railing (at z = 2.45m, railing top z = 3.35m -> blades bottom at z=3.60m clear cleanly!)
    gal_z = 2.48
    gal_r_in = 3.16
    gal_r_out = 4.42
    # Circular planked deck ring
    deck_prof = [(gal_r_in, 0.0), (gal_r_out, 0.0), (gal_r_out, 0.18), (gal_r_in, 0.18)]
    parts.append(add_lathe("WM_GalleryDeck", deck_prof, segs=24, loc=(0.0, 0.0, gal_z), mat=m_wood, smooth_deg=25.0, cap_bottom=False, cap_top=False))

    # 12 Diagonal oak knee-brace struts + vertical railing posts + rails
    n_posts = 12
    rail_h = 0.88
    post_pts = []
    for i in range(n_posts):
        a = 2.0 * math.pi * i / n_posts + math.pi / n_posts
        ca, sa = math.cos(a), math.sin(a)
        # Strut under deck
        parts.append(add_box(
            f"WM_Strut_{i}", (1.55, 0.16, 0.18),
            loc=(ca * 3.65, sa * 3.65, gal_z - 0.56),
            rot=(0, -0.68, a), mat=m_wdark, bevel=0.015,
        ))
        # Vertical railing post
        px, py = ca * (gal_r_out - 0.12), sa * (gal_r_out - 0.12)
        post_pts.append((px, py))
        parts.append(add_box(
            f"WM_Post_{i}", (0.14, 0.14, rail_h),
            loc=(px, py, gal_z + 0.18 + rail_h * 0.5),
            rot=(0, 0, a), mat=m_wdark, bevel=0.015,
        ))
    for i in range(n_posts):
        p0 = post_pts[i]
        p1 = post_pts[(i + 1) % n_posts]
        mid = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5)
        span = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        # Top handrail & mid rail & X-brace
        parts.append(add_box(f"WM_RailTop_{i}", (span + 0.08, 0.15, 0.10), loc=(mid[0], mid[1], gal_z + 0.18 + rail_h), rot=(0, 0, ang), mat=m_wood, bevel=0.015))
        parts.append(add_box(f"WM_RailMid_{i}", (span + 0.04, 0.10, 0.08), loc=(mid[0], mid[1], gal_z + 0.18 + rail_h * 0.48), rot=(0, 0, ang), mat=m_wood))

    # 4. Small Glowing Windows around the Windmill Shaft
    win_specs = [
        (5.2, -0.55), (5.2, 0.55), (5.2, math.pi),
        (8.0, 0.0), (8.0, math.pi * 0.5), (8.0, -math.pi * 0.5 + 0.65), (8.0, -math.pi * 0.5 - 0.65),
    ]
    for idx, (wz, wa) in enumerate(win_specs):
        r_at_z = r_bot - (r_bot - r_top) * (wz / tower_h)
        wx = math.cos(wa) * (r_at_z + 0.04)
        wy = math.sin(wa) * (r_at_z + 0.04)
        # Local front -Y -> face outward along angle wa -> rot_z = wa + pi/2
        add_gothic_window(
            parts, f"WM_Win_{idx}", wx, wy, wz,
            w=0.68, h=1.08, depth=0.30, rot_z=wa + math.pi * 0.5,
            frame_mat=m_trim, glass_mat="window_warm_glow",
            pointed=False, mullion=False, sill_corbels=False,
        )

    # 5. Curved Wooden/Terracotta Rotating Cap Dome (z = 11.2 to 13.85) + Front Windshaft Snout
    cap_prof = [
        (r_top + 0.20, 0.0),
        (r_top + 0.34, 0.18),
        (r_top + 0.24, 0.65),
        (r_top * 0.90, 1.25),
        (r_top * 0.62, 1.85),
        (r_top * 0.28, 2.35),
        (0.0,          2.62),
    ]
    cap = add_lathe("WM_CapDome", cap_prof, segs=24, loc=(0.0, 0.0, tower_h), mat=m_roof, smooth_deg=45.0)
    uv_cylindrical(cap, scale_u=0.60, scale_v=0.65, radial_r=r_top)
    parts.append(cap)

    # 8 Radial Terracotta Hip-Cap Ribs arching up the rotating Windmill Cap Dome
    cap_curve = [(r_top + 0.30, 0.20), (r_top + 0.22, 0.65), (r_top * 0.90, 1.25),
                 (r_top * 0.62, 1.85), (r_top * 0.28, 2.35), (0.08, 2.58)]
    for ri in range(8):
        ra = ri * (math.pi * 0.25)
        ca_r, sa_r = math.cos(ra), math.sin(ra)
        for seg_k in range(len(cap_curve) - 1):
            r_hi, z_hi = cap_curve[seg_k + 1]
            r_lo, z_lo = cap_curve[seg_k]
            add_colmi_cap_run(
                parts, f"WM_CapColmi_{ri}_{seg_k}",
                (ca_r * r_hi, sa_r * r_hi, tower_h + z_hi + 0.03),
                (ca_r * r_lo, sa_r * r_lo, tower_h + z_lo + 0.03),
                tile_len=0.34, r_back=0.088, r_front=0.108, mat=m_roof,
            )

    # Projecting timber windshaft dormer housing at -Y centered around hub z = 10.2..11.6
    parts.append(add_box("WM_CapSnout", (1.35, 1.65, 1.45), loc=(0.0, -2.15, 10.65), mat=m_wdark, bevel=0.04))
    add_gable_roof(parts, "WM_SnoutRoof", 1.45, 1.75, 0.62, overhang_x=0.16, overhang_y=0.18, thickness=0.10, loc=(0.0, -2.18, 11.35), mat=m_roof)
    add_colmi_cap_run(
        parts, "WM_Snout_Colmi",
        (0.0, -1.25, 11.35 + 0.62 + 0.09),
        (0.0, -3.22, 11.35 + 0.62 + 0.09),
        tile_len=0.34, r_back=0.095, r_front=0.118, mat=m_roof,
    )
    parts.append(add_box("WM_Snout_LeadFlashing", (1.56, 0.24, 0.20), loc=(0.0, -1.42, 11.62), rot=(-0.45, 0, 0), mat="weathered_lead"))
    # Bronze cap finial
    add_spire_finial(parts, "WM_CapFinial", 0.0, 0.0, tower_h + 2.58, height=1.25, metal_mat=m_bronze, gold_mat=m_bronze)

    # 6. Tail-Pole Brace Assembly at +Y (turning the rotating cap into the wind)
    parts.append(add_tube("WM_TailPole", [(0.0, 2.15, 11.15, 0.14), (0.0, 5.25, 3.10, 0.11)], segs=8, mat=m_wdark))
    for sx in (-1, 1):
        parts.append(add_tube(f"WM_TailStrut_{sx}", [(sx * 1.45, 2.10, 11.10, 0.09), (0.0, 4.75, 4.45, 0.08)], segs=6, mat=m_wdark))
        parts.append(add_tube(f"WM_TailLower_{sx}", [(sx * 1.15, 3.95, 3.30, 0.07), (0.0, 5.15, 3.30, 0.07)], segs=6, mat=m_wood))
    # Cap cross-beam protruding at +Y
    parts.append(add_box("WM_TailBeam", (3.2, 0.24, 0.24), loc=(0.0, 2.25, 11.12), mat=m_wdark, bevel=0.02))

    windmill_static = prepare_and_join(parts, "Windmill_Static", default_uv_scale=0.50)

    # 7. SEPARATE TOP-LEVEL PIVOT OBJECT: PIVOT_WindmillBlades at origin (0.0, -2.75, 10.2)
    hub_origin = (0.0, -2.75, 10.2)
    blade_parts = []

    # Windshaft & sculpted iron-banded wooden hub boss extending forward along local -Y
    # Local y = +0.55 (socketed cleanly into cap snout) to local y = -1.05 (front cap)
    # Sail plane sits at local y = -0.82 with 4.5 deg forward dish -> clears battered tower & gallery completely!
    blade_parts.append(add_cylinder("WM_Shaft", 0.24, 0.22, 1.55, segs=12, loc=(0.0, -0.22, 0.0), rot=(math.pi * 0.5, 0, 0), mat=m_wdark))
    hub_prof = [(0.38, -0.15), (0.44, 0.0), (0.44, 0.34), (0.34, 0.54), (0.14, 0.66), (0.0, 0.70)]
    blade_parts.append(add_lathe("WM_HubBoss", hub_prof, segs=16, loc=(0.0, -0.68, 0.0), rot=(math.pi * 0.5, 0, 0), mat=m_iron, smooth_deg=42.0))
    blade_parts.append(add_cylinder("WM_HubCollar", 0.32, 0.32, 0.16, segs=14, loc=(0.0, -0.58, 0.0), rot=(math.pi * 0.5, 0, 0), mat=m_bronze))

    # 4 Authentic European Timber Lattice Sail Arms (shortened by 0.42m -> 6.18m so blade tips clear the z=3.59m balcony rail cleanly!)
    arm_len = 6.18
    y_mount = -0.82
    dish_rad = math.radians(4.5)  # Gentle authentic forward coning away from battered tower
    base_phase = math.radians(22.0)  # Graceful painterly offset angle at rest

    n_rungs = 10  # 10 exposed "oak_dark" transverse wind-bars
    r_start, r_end = 1.25, 6.08
    sail_w = 1.18  # Trailing sail width
    lead_w = 0.18  # Leading wind-bar projection
    s_canvas0 = 0.078  # Canvas inner hem beside stock spar
    h_canvas = 0.007   # Canvas half-thickness (1.4cm total)
    h_windbar = h_canvas + 0.024   # +0.024m proud of BOTH faces of sail_linen canvas!
    h_hemlath = h_canvas + 0.0255  # +0.0255m proud of BOTH faces (1.5mm clear of wind-bars -> zero z-fighting!)

    for bi in range(4):
        ang = base_phase + bi * (math.pi * 0.5)
        rot_y = Matrix.Rotation(ang, 4, "Y")

        def to_blade_world(lx, ly, lz):
            py = y_mount + ly - lz * math.sin(dish_rad)
            pz = lz * math.cos(dish_rad)
            return rot_y @ Vector((lx, py, pz))

        def sail_frame(rz):
            t_r = (rz - r_start) / max(1e-5, (r_end - r_start))
            tw = math.radians(14.0 - 7.5 * t_r)
            ct, st = math.cos(tw), math.sin(tw)
            # Chord tangent T = (ct, st, 0), sail surface normal N = (-st, ct, 0)
            return ct, st

        def add_twisted_oak_bar(bar_name, stations_s_rz, half_inplane, half_normal, along_radial=False):
            """Build a crisp 3D rectangular 'oak_dark' lattice timber bar centered on the twisted sail plane
            so it sits proud of BOTH front (-Y) and rear (+Y) faces of the sail_linen canvas."""
            bm_b = bmesh.new()
            uv_l = bm_b.loops.layers.uv.verify()
            rings_b = []
            acc_len = 0.0
            prev_c = None
            lens_b = []
            for s_pos, rz_pos in stations_s_rz:
                ct, st = sail_frame(rz_pos)
                cx_l, cy_l = s_pos * ct, s_pos * st
                nx_l, ny_l = -st, ct
                c_w = to_blade_world(cx_l, cy_l, rz_pos)
                if prev_c is not None:
                    acc_len += (c_w - prev_c).length
                prev_c = c_w
                lens_b.append(acc_len)
                if along_radial:
                    # Cross-section spans +-half_inplane along chord T, +-half_normal along N
                    corners_l = [
                        (cx_l - half_inplane * ct - half_normal * nx_l, cy_l - half_inplane * st - half_normal * ny_l, rz_pos),
                        (cx_l + half_inplane * ct - half_normal * nx_l, cy_l + half_inplane * st - half_normal * ny_l, rz_pos),
                        (cx_l + half_inplane * ct + half_normal * nx_l, cy_l + half_inplane * st + half_normal * ny_l, rz_pos),
                        (cx_l - half_inplane * ct + half_normal * nx_l, cy_l - half_inplane * st + half_normal * ny_l, rz_pos),
                    ]
                else:
                    # Transverse wind-bar: cross-section spans +-half_inplane along radial Z, +-half_normal along N
                    corners_l = [
                        (cx_l - half_normal * nx_l, cy_l - half_normal * ny_l, rz_pos - half_inplane),
                        (cx_l - half_normal * nx_l, cy_l - half_normal * ny_l, rz_pos + half_inplane),
                        (cx_l + half_normal * nx_l, cy_l + half_normal * ny_l, rz_pos + half_inplane),
                        (cx_l + half_normal * nx_l, cy_l + half_normal * ny_l, rz_pos - half_inplane),
                    ]
                rings_b.append([bm_b.verts.new(to_blade_world(*pt)) for pt in corners_l])

            for k_b in range(len(rings_b) - 1):
                r0, r1 = rings_b[k_b], rings_b[k_b + 1]
                u0, u1 = lens_b[k_b] * 0.85, lens_b[k_b + 1] * 0.85
                for j_b in range(4):
                    nj_b = (j_b + 1) % 4
                    f_b = bm_b.faces.new((r0[j_b], r0[nj_b], r1[nj_b], r1[j_b]))
                    f_b.loops[0][uv_l].uv = (u0, j_b * 0.25)
                    f_b.loops[1][uv_l].uv = (u0, (j_b + 1) * 0.25)
                    f_b.loops[2][uv_l].uv = (u1, (j_b + 1) * 0.25)
                    f_b.loops[3][uv_l].uv = (u1, j_b * 0.25)
            bm_b.faces.new(list(reversed(rings_b[0])))
            bm_b.faces.new(rings_b[-1])
            return make_mesh_obj(bar_name, bm_b, m_wdark, smooth_angle_deg=24.0)

        # Tapered main "oak_dark" wooden stock spar (r = 0.0 to 6.18m)
        p_stock0 = to_blade_world(0.0, 0.0, 0.0)
        p_stock1 = to_blade_world(0.0, 0.0, arm_len)
        blade_parts.append(add_tube(
            f"WM_Spar_{bi}",
            [(p_stock0.x, p_stock0.y, p_stock0.z, 0.115), (p_stock1.x, p_stock1.y, p_stock1.z, 0.064)],
            segs=8, mat=m_wdark, smooth_deg=25.0,
        ))

        # 10 Exposed "oak_dark" 3D transverse wooden wind-bars (+0.024m proud of BOTH faces of sail_linen!)
        rung_rzs = [r_start + (k / (n_rungs - 1)) * (r_end - r_start) for k in range(n_rungs)]
        for k, rz in enumerate(rung_rzs):
            blade_parts.append(add_twisted_oak_bar(
                f"WM_WindBar_{bi}_{k}",
                [(-lead_w, rz), (0.0, rz), (sail_w * 0.5, rz), (sail_w + 0.022, rz)],
                half_inplane=0.023,
                half_normal=h_windbar,
                along_radial=False,
            ))

        # 2 Exposed "oak_dark" 3D longitudinal hemlaths across the sail grid (+0.0255m proud of BOTH faces!)
        for li, s_lath in enumerate((sail_w * 0.53, sail_w - 0.008)):
            blade_parts.append(add_twisted_oak_bar(
                f"WM_Hemlath_{bi}_{li}",
                [(s_lath, rz) for rz in rung_rzs],
                half_inplane=0.021,
                half_normal=h_hemlath,
                along_radial=True,
            ))
        # Slim leading-edge oak windboard strip tying the leading wind-bar tips cleanly together
        blade_parts.append(add_twisted_oak_bar(
            f"WM_LeadLath_{bi}",
            [(-lead_w + 0.016, rz) for rz in rung_rzs],
            half_inplane=0.016,
            half_normal=h_windbar * 0.85,
            along_radial=True,
        ))

        # Two-sided taut "sail_linen" canvas sheet centered on the twisted sail plane so every oak_dark
        # wind-bar and hemlath projects +0.024m proud of BOTH front and back canvas faces!
        bm_c = bmesh.new()
        uv_c = bm_c.loops.layers.uv.verify()
        u_steps = 4
        front_rows, back_rows = [], []
        for k, rz in enumerate(rung_rzs):
            ct, st = sail_frame(rz)
            nx_l, ny_l = -st, ct
            f_row, b_row = [], []
            for j in range(u_steps + 1):
                u = j / u_steps
                s_cur = s_canvas0 + u * (sail_w - 0.012 - s_canvas0)
                cx_l, cy_l = s_cur * ct, s_cur * st
                f_row.append(bm_c.verts.new(to_blade_world(cx_l - h_canvas * nx_l, cy_l - h_canvas * ny_l, rz)))
                b_row.append(bm_c.verts.new(to_blade_world(cx_l + h_canvas * nx_l, cy_l + h_canvas * ny_l, rz)))
            front_rows.append(f_row)
            back_rows.append(b_row)

        for k in range(n_rungs - 1):
            v0, v1 = k / (n_rungs - 1), (k + 1) / (n_rungs - 1)
            for j in range(u_steps):
                u0, u1 = j / u_steps, (j + 1) / u_steps
                ff = bm_c.faces.new((front_rows[k][j], front_rows[k][j + 1], front_rows[k + 1][j + 1], front_rows[k + 1][j]))
                fb = bm_c.faces.new((back_rows[k][j + 1], back_rows[k][j], back_rows[k + 1][j], back_rows[k + 1][j + 1]))
                for f_cur in (ff, fb):
                    f_cur.loops[0][uv_c].uv = (u0, v0)
                    f_cur.loops[1][uv_c].uv = (u1, v0)
                    f_cur.loops[2][uv_c].uv = (u1, v1)
                    f_cur.loops[3][uv_c].uv = (u0, v1)
            # Side hem edges
            bm_c.faces.new((back_rows[k][0], front_rows[k][0], front_rows[k + 1][0], back_rows[k + 1][0]))
            bm_c.faces.new((front_rows[k][-1], back_rows[k][-1], back_rows[k + 1][-1], front_rows[k + 1][-1]))
        for j in range(u_steps):
            bm_c.faces.new((back_rows[0][j], back_rows[0][j + 1], front_rows[0][j + 1], front_rows[0][j]))
            bm_c.faces.new((front_rows[-1][j], front_rows[-1][j + 1], back_rows[-1][j + 1], back_rows[-1][j]))

        sail_obj = make_mesh_obj(f"WM_SailCloth_{bi}", bm_c, m_sail, smooth_angle_deg=45.0)
        blade_parts.append(sail_obj)

    pivot_blades = prepare_and_join(blade_parts, "PIVOT_WindmillBlades", default_uv_scale=0.85)
    pivot_blades.location = hub_origin
    bpy.context.view_layer.update()

    finalize_and_export([windmill_static, pivot_blades], "windmill.glb", bake_ao=True, ao_distance=3.2,
                        ao_lift=0.52, preview_name="windmill.png", preview_elev=18.0, ground_weathering=True)
    return {
        "pivot_name": "PIVOT_WindmillBlades",
        "pivot_blender": list(hub_origin),
        "pivot_threejs": [hub_origin[0], hub_origin[2], -hub_origin[1]],
        "arm_length": arm_len,
        "spin_axis_blender": "Y",
        "spin_axis_threejs": "Z",
    }


# ===========================================================================
# 6. VILLA (Tuscan Stone Winery Villa)
# ===========================================================================

def build_villa():
    reset_scene()
    parts = []

    m_stucco = "tuscan_stucco"
    m_stone = "limestone_warm"
    m_trim = "limestone_castle"
    m_dark = "stone_dark"
    m_roof = "terracotta_roof"
    m_wood = "oak_wood"
    m_wdark = "oak_dark"
    m_shutter = "shutter_olive"
    m_iron = "wrought_iron"

    W, D = 13.6, 9.2   # Footprint ~14m x 9.5m including quoins/loggia/steps
    H = 7.15           # Eave height

    # 1. Deep Stone Foundation Skirt (z = -4.0 to 0.0) & Rustic Base Plinth
    bm = bmesh.new()
    top_p = [(-7.2, -4.95), (7.6, -4.95), (7.6, 4.95), (-7.2, 4.95)]
    vt = [bm.verts.new((x, y, 0.25)) for x, y in top_p]
    vb = [bm.verts.new((x * 1.12, y * 1.14, -4.0)) for x, y in top_p]
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((vt[i], vb[i], vb[ni], vt[ni]))
    bm.faces.new(vt)
    bm.faces.new(list(reversed(vb)))
    parts.append(make_mesh_obj("Villa_Foundation", bm, m_dark, smooth_angle_deg=20.0))

    # Stone terrace deck pad
    parts.append(add_box("Villa_Terrace", (14.4, 9.7, 0.36), loc=(0.1, 0.0, 0.14), mat=m_stone, bevel=0.05))

    # 2. Two-Story Manor House Body
    # Ground floor has a recessed 3-arch loggia veranda on the front (-Y) center!
    # Rear/core ground floor volume (y = -2.2 to +4.6) + left/right front wing piers
    parts.append(add_box("Villa_GroundCore", (W, 6.8, 3.65), loc=(0.0, 1.2, 1.825), mat=m_stucco, bevel=0.04))
    for sx in (-1, 1):
        parts.append(add_box(f"Villa_FrontWing_{sx}", (2.15, 2.45, 3.65), loc=(sx * (W * 0.5 - 1.075), -3.375, 1.825), mat=m_stucco, bevel=0.04))
    # Upper floor full manor volume (z = 3.65 to 7.15)
    parts.append(add_box("Villa_UpperFloor", (W, D, H - 3.65), loc=(0.0, 0.0, 3.65 + (H - 3.65) * 0.5), mat=m_stucco, bevel=0.04))

    # Rusticated Limestone Corner Quoins at all 4 exterior corners
    for sx in (-1, 1):
        for sy in (-1, 1):
            add_quoins(parts, f"Villa_Q_{sx}_{sy}", sx * W * 0.5, sy * D * 0.5, 0.28, H - 0.15, sx, sy, 0.64, 0.36, 0.44, mat=m_stone)

    # Mid-floor stone stringcourse belt & stone eave cornice
    parts.append(add_box("Villa_Belt", (W + 0.34, D + 0.34, 0.24), loc=(0.0, 0.0, 3.65), mat=m_stone, bevel=0.03))
    parts.append(add_box("Villa_TopFrieze", (W + 0.28, D + 0.28, 0.26), loc=(0.0, 0.0, H - 0.10), mat=m_trim, bevel=0.03))

    # 3. Ground-Floor 3-Arch Stone Loggia Veranda (-Y front, x = -4.65..+4.65, y = -4.60)
    bay_w = 3.10
    for i in range(3):
        ax = -bay_w + i * bay_w
        parts.append(add_arch_block(
            f"Villa_LoggiaArch_{i}", width=bay_w, depth=0.68, height=3.65,
            arch_w=2.35, arch_h=2.92, segs=14, pointed=False,
            loc=(ax, -D * 0.5 + 0.34, 0.0), mat=m_stone, bevel=0.03,
        ))
        # Low stone balustrade closing left/right bays (center bay stays open for entry!)
        if i != 1:
            parts.append(add_box(f"Villa_LogBase_{i}", (2.42, 0.38, 0.24), loc=(ax, -D * 0.5 + 0.34, 0.24), mat=m_stone, bevel=0.02))
            parts.append(add_box(f"Villa_LogRail_{i}", (2.46, 0.44, 0.12), loc=(ax, -D * 0.5 + 0.34, 1.02), mat=m_trim, bevel=0.02))
            for bi in range(-2, 3):
                add_baluster(parts, f"Villa_Bal_{i}_{bi}", ax + bi * 0.44, -D * 0.5 + 0.34, 0.34, height=0.64, r_max=0.075, mat=m_trim)

    # Carved impost collars on the 4 loggia piers
    for i in range(4):
        px = -1.5 * bay_w + i * bay_w
        parts.append(add_box(f"Villa_LogImpost_{i}", (0.88, 0.86, 0.18), loc=(px, -D * 0.5 + 0.34, 1.78), mat=m_trim, bevel=0.025))
    # Front stone entry steps below center arch
    for si in range(3):
        parts.append(add_box(f"Villa_EntryStep_{si}", (2.8 + si * 0.36, 0.42, 0.16), loc=(0.0, -D * 0.5 - 0.36 - si * 0.38, 0.22 - si * 0.13), mat=m_trim, bevel=0.02))

    # Recessed loggia back wall: arched wooden villa entry door (proud of y=-2.20 wall so zero z-fighting!) + bronze knockers
    parts.append(add_arch_block("Villa_MainDoorArch", width=2.1, depth=0.38, height=2.95, arch_w=1.45, arch_h=2.55, segs=12, pointed=False, loc=(0.0, -2.28, 0.2), mat=m_stone, bevel=0.02))
    parts.append(add_box("Villa_MainDoor", (1.48, 0.10, 2.58), loc=(0.0, -2.28, 1.49), mat=m_wdark, bevel=0.015))
    parts.append(add_box("Villa_MainDoorStile", (0.08, 0.04, 2.48), loc=(0.0, -2.34, 1.46), mat=m_wood))
    for sx_d in (-1, 1):
        for pz_d in (0.78, 1.65):
            parts.append(add_box(f"Villa_DoorPanel_{sx_d}_{pz_d}", (0.48, 0.03, 0.62), loc=(sx_d * 0.36, -2.335, pz_d), mat=m_wood, bevel=0.01))
        parts.append(add_cylinder(f"Villa_DoorRing_{sx_d}", 0.055, 0.055, 0.03, segs=10, loc=(sx_d * 0.16, -2.355, 1.22), rot=(math.pi * 0.5, 0, 0), mat="antique_bronze"))
    add_wrought_iron_lantern(
        parts, "Villa_Lantern",
        0.0, -3.45, 3.56, rot_z=0.0, scale=0.92, mode="hang",
        iron_mat=m_iron, glass_mat="window_warm_glow",
    )
    for sx in (-1, 1):
        add_shuttered_window(parts, f"Villa_LogWin_{sx}", sx * 3.1, -2.24, 1.95, w=1.05, h=1.55, rot_z=0.0, frame_mat=m_stone, shutter_mat=m_shutter)

    # 4. Upper-Floor & Side/Rear Shuttered Windows
    # Front upper floor: 4 balanced Tuscan windows with olive shutters
    for wx in (-4.8, -1.6, 1.6, 4.8):
        add_shuttered_window(parts, f"Villa_FrontU_{wx}", wx, -D * 0.5, 5.42, w=1.12, h=1.72, rot_z=0.0, frame_mat=m_stone, shutter_mat=m_shutter)
    # Rear (+Y) windows: 2 rows of 3
    for wx in (-4.2, 0.0, 4.2):
        add_shuttered_window(parts, f"Villa_BackL_{wx}", wx, D * 0.5, 2.05, w=1.08, h=1.62, rot_z=math.pi, frame_mat=m_stone, shutter_mat=m_shutter)
        add_shuttered_window(parts, f"Villa_BackU_{wx}", wx, D * 0.5, 5.42, w=1.08, h=1.68, rot_z=math.pi, frame_mat=m_stone, shutter_mat=m_shutter)
    # West (-X) windows + arched winery cellar door
    for wy in (-2.0, 2.0):
        add_shuttered_window(parts, f"Villa_WestU_{wy}", -W * 0.5, wy, 5.42, w=1.05, h=1.65, rot_z=-math.pi * 0.5, frame_mat=m_stone, shutter_mat=m_shutter)
    parts.append(add_arch_block("Villa_CellarArch", width=2.4, depth=0.45, height=2.85, arch_w=1.65, arch_h=2.40, segs=12, pointed=False, loc=(-W * 0.5 - 0.14, 0.0, 0.2), rot=(0, 0, -math.pi * 0.5), mat=m_stone, bevel=0.03))
    parts.append(add_box("Villa_CellarDoor", (0.14, 1.72, 2.45), loc=(-W * 0.5 - 0.02, 0.0, 1.42), mat=m_wdark))

    # 5. Exterior Tuscan Stone Staircase with Wrought-Iron Handrail along East Flank (+X)
    # Rises from ground at (7.45, -3.6, 0.2) up to upper landing at (7.45, +1.8, 3.65)
    st_x = W * 0.5 + 0.72
    land_y = 2.05
    land_z = 3.65
    # Upper stone landing supported on an open stone arch!
    parts.append(add_arch_block(
        "Villa_StairArch", width=2.5, depth=1.45, height=land_z,
        arch_w=1.55, arch_h=2.65, segs=12, pointed=False,
        loc=(st_x, land_y, 0.0), rot=(0, 0, math.pi * 0.5), mat=m_stone, bevel=0.03,
    ))
    # Upper side doorway accessed from landing: genuine open stone arch + recessed dark oak door + leaded transom
    parts.append(add_arch_block(
        "Villa_SideDoorArch", width=1.65, depth=0.32, height=2.55,
        arch_w=1.12, arch_h=2.22, segs=10, pointed=False,
        loc=(W * 0.5 + 0.10, land_y, land_z), rot=(0, 0, math.pi * 0.5), mat=m_stone,
    ))
    parts.append(add_box("Villa_SideDoor", (0.12, 1.14, 1.85), loc=(W * 0.5 + 0.02, land_y, land_z + 0.92), mat=m_wdark))
    add_recessed_casement(
        parts, "Villa_SideDoorTransom",
        W * 0.5 + 0.04, land_y, land_z + 2.02,
        w=1.06, h=0.44, rot_z=math.pi * 0.5,
        reveal_depth=0.11, frame_mat=m_wdark, sill_mat=m_wdark, iron_mat=m_iron,
    )
    # Stepped stone stair carriage & individual travertine treads
    n_steps = 14
    y_bot_s, y_top_s = -3.85, land_y - 1.25
    for si in range(n_steps):
        t0 = si / n_steps
        t1 = (si + 1) / n_steps
        sy = y_bot_s + (t0 + t1) * 0.5 * (y_top_s - y_bot_s)
        sz = 0.20 + t1 * (land_z - 0.20)
        tread_d = (y_top_s - y_bot_s) / n_steps + 0.06
        # Solid masonry under-step support + protruding tread slab
        parts.append(add_box(f"Villa_StairSub_{si}", (1.36, tread_d, sz), loc=(st_x, sy, sz * 0.5), mat=m_stone))
        parts.append(add_box(f"Villa_Tread_{si}", (1.48, tread_d + 0.06, 0.10), loc=(st_x, sy, sz + 0.02), mat=m_trim, bevel=0.015))

    # Wrought-iron handrail & vertical pickets along outer edge of stairs & landing
    rx = st_x + 0.68
    p_bot = (rx, y_bot_s, 0.25 + 0.96)
    p_top = (rx, y_top_s, land_z + 0.96)
    p_end = (rx, land_y + 1.18, land_z + 0.96)
    p_wall = (W * 0.5 + 0.05, land_y + 1.18, land_z + 0.96)
    parts.append(add_tube("Villa_RailSlope", [(*p_bot, 0.036), (*p_top, 0.036)], segs=8, mat=m_iron))
    parts.append(add_tube("Villa_RailLand", [(*p_top, 0.036), (*p_end, 0.036), (*p_wall, 0.036)], segs=8, mat=m_iron))
    # Lower parallel rail bar & vertical iron pickets
    parts.append(add_tube("Villa_RailSlopeLow", [(rx, y_bot_s, 0.45, 0.022), (rx, y_top_s, land_z + 0.20, 0.022)], segs=6, mat=m_iron))
    for k in range(13):
        t = k / 12.0
        py = y_bot_s + t * (y_top_s - y_bot_s)
        pz = 0.25 + t * (land_z - 0.25)
        parts.append(add_cylinder(f"Villa_Picket_{k}", 0.024, 0.024, 0.96, segs=6, loc=(rx, py, pz + 0.48), mat=m_iron))
    for py in (land_y - 0.8, land_y - 0.1, land_y + 0.6, land_y + 1.18):
        parts.append(add_cylinder(f"Villa_LPick_{py}", 0.026, 0.026, 0.96, segs=6, loc=(rx, py, land_z + 0.48), mat=m_iron))
    # East upper window beside stair door
    add_shuttered_window(parts, "Villa_EastU", W * 0.5, -2.15, 5.42, w=1.05, h=1.65, rot_z=math.pi * 0.5, frame_mat=m_stone, shutter_mat=m_shutter)

    # 6. Classic Low-Pitched Terracotta Roof with Exposed Wooden Eave Rafters, 3D `Colmi` Ridge/Hip Tiles & Copper/Lead Eave Gutters
    overhang_v = 0.72
    roof_h_v = 2.25
    add_hipped_roof(
        parts, "Villa_Roof", width_x=W, depth_y=D, height=roof_h_v,
        overhang=overhang_v, loc=(0.0, 0.0, H), mat=m_roof,
        rafters_mat=m_wdark, rafter_spacing=0.80,
    )
    v_hx = W * 0.5 + overhang_v  # 7.52
    v_hy = D * 0.5 + overhang_v  # 5.32
    v_rx = max(0.02, v_hx - v_hy * 0.85)  # 2.998
    # 3D Stepped Half-Round Terracotta Ridge & Hip Cap Tiles (`colmi`)
    add_colmi_cap_run(
        parts, "Villa_Ridge_Colmi",
        (-v_rx, 0.0, H + roof_h_v + 0.07),
        ( v_rx, 0.0, H + roof_h_v + 0.07),
        tile_len=0.40, r_back=0.145, r_front=0.172, mat=m_roof,
    )
    for hsx in (-1, 1):
        for hsy in (-1, 1):
            add_colmi_cap_run(
                parts, f"Villa_Hip_Colmi_{hsx}_{hsy}",
                (hsx * v_rx, 0.0, H + roof_h_v + 0.07),
                (hsx * v_hx, hsy * v_hy, H + 0.05),
                tile_len=0.40, r_back=0.126, r_front=0.152, mat=m_roof,
            )

    # Half-Round Copper/Bronze Eave Rain Gutters (`antique_bronze`) + `weathered_lead` Drip Apron & 2 Corner Downspouts!
    bm_gut = bmesh.new()
    gx, gy = v_hx + 0.055, v_hy + 0.055
    gz = H - 0.16
    g_r_out, g_r_in = 0.095, 0.076
    # Semicircular U-channel cross-section in (radial_out, z_off)
    g_prof = []
    for gi in range(7):
        ga = math.pi + math.pi * (gi / 6.0)  # pi (inner lip) -> 3pi/2 (trough bottom) -> 2pi (outer rolled bead)
        g_prof.append((math.cos(ga) * g_r_out, math.sin(ga) * g_r_out))
    for gi in range(6, -1, -1):
        ga = math.pi + math.pi * (gi / 6.0)
        g_prof.append((math.cos(ga) * g_r_in, math.sin(ga) * g_r_in))

    g_corners = [(-gx, -gy), (gx, -gy), (gx, gy), (-gx, gy)]
    g_norms = [
        Vector((-1.0, -1.0, 0.0)).normalized(),
        Vector(( 1.0, -1.0, 0.0)).normalized(),
        Vector(( 1.0,  1.0, 0.0)).normalized(),
        Vector((-1.0,  1.0, 0.0)).normalized(),
    ]
    g_rings = []
    for (cx_g, cy_g), cn_g in zip(g_corners, g_norms):
        miter = 1.4142
        ring = [
            bm_gut.verts.new((cx_g + cn_g.x * (pr * miter), cy_g + cn_g.y * (pr * miter), gz + pz))
            for pr, pz in g_prof
        ]
        g_rings.append(ring)
    np_g = len(g_prof)
    for ci in range(4):
        nci = (ci + 1) % 4
        r0, r1 = g_rings[ci], g_rings[nci]
        for pi in range(np_g):
            npi = (pi + 1) % np_g
            bm_gut.faces.new((r0[pi], r0[npi], r1[npi], r1[pi]))
    parts.append(make_mesh_obj("Villa_EaveGutter", bm_gut, "antique_bronze", smooth_angle_deg=42.0))

    # `weathered_lead` eave drip-apron flashing strips + forged `wrought_iron` gutter hanger straps
    for sy in (-1, 1):
        parts.append(add_box(
            f"Villa_LeadDrip_Y_{sy}", (v_hx * 2.0, 0.14, 0.032),
            loc=(0.0, sy * (v_hy - 0.02), H - 0.11), rot=(sy * 0.28, 0, 0), mat="weathered_lead",
        ))
        for bx_h in np.linspace(-v_hx + 0.75, v_hx - 0.75, 11):
            parts.append(add_box(
                f"Villa_GutHook_Y_{sy}_{bx_h:.2f}", (0.036, 0.22, 0.048),
                loc=(float(bx_h), sy * (v_hy + 0.03), gz - 0.065), mat=m_iron,
            ))
    for sx in (-1, 1):
        parts.append(add_box(
            f"Villa_LeadDrip_X_{sx}", (0.14, v_hy * 2.0, 0.032),
            loc=(sx * (v_hx - 0.02), 0.0, H - 0.11), rot=(0, -sx * 0.28, 0), mat="weathered_lead",
        ))
        for by_h in np.linspace(-v_hy + 0.75, v_hy - 0.75, 8):
            parts.append(add_box(
                f"Villa_GutHook_X_{sx}_{by_h:.2f}", (0.22, 0.036, 0.048),
                loc=(sx * (v_hx + 0.03), float(by_h), gz - 0.065), mat=m_iron,
            ))

    # 2 Sculpted Corner Rainwater Downspouts (`antique_bronze` + `weathered_lead` collector hoppers) on SW & SE corners
    for sx in (-1, 1):
        ds_wall_x = sx * 6.10
        ds_wall_y = -D * 0.5 - 0.23  # -4.83 (cleanly clears belt/frieze at -4.77 and shutters/quoins!)
        hop_x = sx * (v_hx - 0.42)
        hop_y = -gy
        # Collector hopper box under eave gutter
        parts.append(add_box(
            f"Villa_Hopper_{sx}", (0.24, 0.22, 0.24),
            loc=(hop_x, hop_y, gz - 0.15), mat="weathered_lead", bevel=0.02,
        ))
        ds_pts = [
            (hop_x, hop_y, gz - 0.24, 0.056),
            (sx * 6.62, -5.12, gz - 0.48, 0.052),
            (ds_wall_x, ds_wall_y, gz - 0.68, 0.052),
            (ds_wall_x, ds_wall_y, 0.46, 0.052),
            (ds_wall_x, ds_wall_y - 0.06, 0.34, 0.054),
            (ds_wall_x, ds_wall_y - 0.20, 0.24, 0.058),
        ]
        parts.append(add_tube(f"Villa_Downspout_{sx}", ds_pts, segs=8, mat="antique_bronze", smooth_deg=48.0))
        for ci, cz_c in enumerate((1.15, 2.65, 4.45, 5.95)):
            parts.append(add_cylinder(
                f"Villa_DSClamp_{sx}_{ci}", 0.066, 0.066, 0.042, segs=8,
                loc=(ds_wall_x, ds_wall_y, cz_c), mat=m_iron,
            ))
            parts.append(add_box(
                f"Villa_DSPin_{sx}_{ci}", (0.032, 0.22, 0.032),
                loc=(ds_wall_x, ds_wall_y + 0.11, cz_c), mat=m_iron,
            ))

    # 7. Tall Stone Chimney — top sits cleanly at (3.6, 1.0, 9.6) in Blender coords!
    ch_x, ch_y = 3.6, 1.0
    # Chimney base rising through roof (z = 6.8 to 8.95) + `weathered_lead` roof flashing apron
    parts.append(add_box("Villa_Chimney_LeadApron", (1.36, 1.36, 0.18), loc=(ch_x, ch_y, 8.42), mat="weathered_lead"))
    parts.append(add_box("Villa_Chimney_Base", (1.12, 1.12, 2.2), loc=(ch_x, ch_y, 7.85), mat=m_stone, bevel=0.04))
    parts.append(add_box("Villa_Chimney_Collar", (1.32, 1.32, 0.20), loc=(ch_x, ch_y, 8.92), mat=m_trim, bevel=0.03))
    # 4 corner smoke-vent piers (z = 8.98 to 9.44) leaving genuine open vents for smoke!
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(add_box(f"Villa_ChPier_{sx}_{sy}", (0.24, 0.24, 0.48), loc=(ch_x + sx * 0.38, ch_y + sy * 0.38, 9.22), mat=m_stone, bevel=0.02))
    # Chimney cap slab whose top sits at exact z = 9.60!
    parts.append(add_box("Villa_Chimney_Cap", (1.36, 1.36, 0.16), loc=(ch_x, ch_y, 9.52), mat=m_roof, bevel=0.03))
    chimney_top = (ch_x, ch_y, 9.60)

    # 8. Tuscan Terracotta Amphora Planters (`terracotta_pot`), Window-Sill Flower Boxes, Aged Winery Barrels & Climbing Ivy
    bm_villa_ivy = bmesh.new()
    villa_ivy_meta = []
    villa_planter_fol = []

    # Moulded Terracotta Window-Sill Flower Boxes under all 4 upper-floor front (-Y) facade windows!
    for idx_wb, wx in enumerate((-4.8, -1.6, 1.6, 4.8)):
        add_villa_window_flower_box(
            parts, villa_planter_fol, f"Villa_FrontWinBox_{idx_wb}",
            cx=wx, cy=-D * 0.5, cz=5.42, w=1.12, h=1.72, rot_z=0.0,
            seed=6310 + idx_wb * 17,
        )

    # Twin lathed Tuscan terracotta amphora planters with lush 3D domed bouquets flanking loggia steps!
    for sx, sd in ((-1, 6101), (1, 6102)):
        add_terracotta_planter(
            parts, bm_villa_ivy, villa_ivy_meta, f"Villa_LoggiaPlanter_{sx}",
            cx=sx * 1.92, cy=-D * 0.5 - 0.62, z_base=0.36,
            scale=0.94, amphora_handles=True,
            plinth_h=0.24, plinth_buried=0.48, plinth_mat=m_stone, seed=sd,
            foliage_list=villa_planter_fol,
        )
    # Smaller terracotta urn planter perched atop the East exterior stone staircase landing corner
    add_terracotta_planter(
        parts, bm_villa_ivy, villa_ivy_meta, "Villa_LandingPlanter",
        cx=st_x + 0.34, cy=land_y + 0.82, z_base=land_z + 0.02,
        scale=0.72, amphora_handles=False,
        plinth_h=0.0, plinth_buried=0.0, seed=6103,
        foliage_list=villa_planter_fol,
    )

    # Stone cellar apron & aged Tuscan oak wine barrels beside the West arched winery cellar door
    parts.append(add_box("Villa_CellarPad", (1.15, 2.45, 0.68), loc=(-W * 0.5 - 0.36, -1.95, -0.02), mat=m_stone))
    add_oak_barrel(parts, "Villa_Barrel_0", -W * 0.5 - 0.42, -1.55, 0.32, scale=0.92, mat_wood=m_wood, mat_hoop=m_iron)
    add_oak_barrel(parts, "Villa_Barrel_1", -W * 0.5 - 0.38, -2.35, 0.32, scale=0.84, mat_wood=m_wood, mat_hoop=m_iron)

    # Asymmetric evergreen ivy vine creeping organically up the East stone staircase arch & SE quoin
    add_climbing_ivy(
        parts, bm_villa_ivy, villa_ivy_meta, "VillaIvy_StairArch",
        root_pos=(st_x + 0.74, 2.02, -0.25), wall_normal=(1.0, 0.0, 0.0),
        climb_height=3.75, spread_width=1.75, n_runners=4, cards_per_runner=10,
        leaf_scale=1.12, lean_drift=-0.55, lat_bounds=(-1.15, 1.22), seed=6201,
    )

    villa_ivy_fol = finalize_ivy_foliage_obj("Villa_IvyFoliage", bm_villa_ivy, villa_ivy_meta)
    villa = prepare_and_join(parts, "Villa_Static", default_uv_scale=0.52)
    finalize_and_export(
        [villa], "villa.glb", bake_ao=True, ao_distance=3.4,
        ao_lift=0.50, preview_name="villa.png", preview_elev=22.0,
        foliage_objs=[villa_ivy_fol, *villa_planter_fol], ground_weathering=True,
    )
    return {
        "chimney_top_blender": list(chimney_top),
        "chimney_top_threejs": [chimney_top[0], chimney_top[2], -chimney_top[1]],
    }


# ===========================================================================
# 7. BELVEDERE (Classical Marble Belvedere Gazebo)
# ===========================================================================

def build_belvedere():
    reset_scene()
    parts = []

    m_marble = "carrara_marble"
    m_warm = "limestone_warm"
    m_dark = "stone_dark"
    m_dome = "slate_roof"
    m_bronze = "antique_bronze"
    m_gold = "gold_trim"

    # 1. Deep Battered Foundation Skirt (z = -2.2 to 0.0) & 3-Step Circular Marble Plinth (r = 4.4m)
    skirt = add_cylinder("Belv_Skirt", 4.78, 4.44, 2.25, segs=24, loc=(0.0, 0.0, -1.10), mat=m_dark, smooth_deg=42.0)
    uv_cylindrical(skirt, scale_u=0.45, scale_v=0.45, radial_r=4.6)
    parts.append(skirt)

    # 3 Concentric Stepped Marble Plinth Tiers (z = 0.0 -> 0.20 -> 0.40 -> 0.60)
    for idx, (r_step, z0) in enumerate([(4.40, 0.0), (4.10, 0.20), (3.80, 0.40)]):
        step = add_cylinder(f"Belv_Step_{idx}", r_step, r_step, 0.21, segs=28, loc=(0.0, 0.0, z0 + 0.10), mat=m_marble, smooth_deg=42.0)
        parts.append(step)
    # Inlaid decorative floor medallion disc at z = 0.61
    parts.append(add_cylinder("Belv_FloorInlay", 2.35, 2.35, 0.03, segs=24, loc=(0.0, 0.0, 0.605), mat=m_warm, smooth_deg=40.0))
    parts.append(add_cylinder("Belv_FloorCenter", 1.15, 1.15, 0.04, segs=20, loc=(0.0, 0.0, 0.61), mat=m_marble, smooth_deg=40.0))

    # 2. Eight Fluted Classical Columns arranged around r = 3.25m, leaving front -Y bay OPEN!
    # Bay 0 spans -112.5 deg to -67.5 deg (centered directly on -90 deg = -Y front entry!)
    col_r = 3.25
    col_z0 = 0.60
    col_h = 3.92
    col_angles = [math.radians(-67.5 + k * 45.0) for k in range(8)]
    for k, a in enumerate(col_angles):
        cx = col_r * math.cos(a)
        cy = col_r * math.sin(a)
        add_fluted_column(parts, f"Belv_Col_{k}", cx, cy, col_z0, col_h, r_base=0.25, r_top=0.205, mat=m_marble, flutes=12)

    # 3. Circular Stone Balustrade across the 7 Non-Entry Bays (open front entry at -Y!)
    # Bays k = 0..6 connect col_angles[k] to col_angles[k+1]; bay 7 (col[7] -> col[0]) is -112.5..-67.5 (-Y entry!)
    def add_arc_ring(name, r_in, r_out, z0, z1, a0, a1, segs_arc, mat):
        bm = bmesh.new()
        rings = []
        for i in range(segs_arc + 1):
            a = a0 + (a1 - a0) * i / segs_arc
            ca, sa = math.cos(a), math.sin(a)
            rings.append([
                bm.verts.new((r_in * ca, r_in * sa, z0)),
                bm.verts.new((r_out * ca, r_out * sa, z0)),
                bm.verts.new((r_out * ca, r_out * sa, z1)),
                bm.verts.new((r_in * ca, r_in * sa, z1)),
            ])
        for i in range(segs_arc):
            r0, r1 = rings[i], rings[i + 1]
            for j in range(4):
                nj = (j + 1) % 4
                bm.faces.new((r0[j], r1[j], r1[nj], r0[nj]))
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
        parts.append(make_mesh_obj(name, bm, mat, smooth_angle_deg=35.0))

    bal_a0 = col_angles[0] + math.radians(4.0)
    bal_a1 = col_angles[7] - math.radians(4.0)
    # Continuous curved base curb & moulded handrail along the 7 closed bays (315 deg arc)
    add_arc_ring("Belv_BalBase", col_r - 0.18, col_r + 0.18, col_z0, col_z0 + 0.18, bal_a0, bal_a1, 28, m_marble)
    add_arc_ring("Belv_BalRail", col_r - 0.22, col_r + 0.22, col_z0 + 0.84, col_z0 + 0.96, bal_a0, bal_a1, 28, m_marble)
    # Sculpted balusters filling each of the 7 bays
    for bay in range(7):
        a_start = col_angles[bay]
        a_end = col_angles[bay + 1]
        for bi in range(1, 6):
            ba = a_start + (a_end - a_start) * (bi / 6.0)
            add_baluster(parts, f"Belv_Bal_{bay}_{bi}", col_r * math.cos(ba), col_r * math.sin(ba), col_z0 + 0.18, height=0.66, r_max=0.088, mat=m_marble)

    # 4. Carved Entablature Frieze, Coffered Soffit & Dentil Cornice (z = 4.52 to 5.40)
    ent_z = col_z0 + col_h  # 4.52
    ent_prof = [
        (col_r - 0.42, 0.0),
        (col_r + 0.34, 0.0),
        (col_r + 0.34, 0.16),
        (col_r + 0.42, 0.26),   # Architrave taenia step
        (col_r + 0.36, 0.30),
        (col_r + 0.36, 0.56),   # Frieze vertical band
        (col_r + 0.46, 0.62),   # Lower cornice bed molding
        (col_r + 0.72, 0.76),   # Projecting corona cornice eaves!
        (col_r + 0.74, 0.86),
        (col_r + 0.55, 0.90),   # Top cymatium
        (col_r - 0.15, 0.90),
        (col_r - 0.32, 0.42),
        (col_r - 0.42, 0.18),
    ]
    ent = add_lathe("Belv_Entablature", ent_prof, segs=28, loc=(0.0, 0.0, ent_z), mat=m_marble, smooth_deg=32.0, cap_bottom=False, cap_top=False)
    parts.append(ent)

    # Interior classical coffered ceiling dome rim
    parts.append(add_cylinder("Belv_CeilingRim", col_r - 0.25, col_r - 0.25, 0.14, segs=24, loc=(0.0, 0.0, ent_z + 0.48), mat=m_marble, smooth_deg=35.0))

    # Ring of 32 Crisp Carved Dentil Blocks tucked right beneath projecting cornice!
    n_dent = 32
    for i in range(n_dent):
        a = 2.0 * math.pi * i / n_dent
        dr = col_r + 0.48
        parts.append(add_box(
            f"Belv_Dent_{i}", (0.14, 0.16, 0.13),
            loc=(dr * math.cos(a), dr * math.sin(a), ent_z + 0.64),
            rot=(0, 0, a), mat=m_marble,
        ))
    # 16 Subtle Decorative Bronze Medallion Rosettes along the Entablature Frieze
    for i in range(16):
        a = 2.0 * math.pi * i / 16.0
        fr = col_r + 0.37
        parts.append(add_cylinder(
            f"Belv_Rosette_{i}", 0.095, 0.085, 0.06, segs=8,
            loc=(fr * math.cos(a), fr * math.sin(a), ent_z + 0.43),
            rot=(0, math.pi * 0.5, a), mat=m_bronze,
        ))

    # 5. Graceful Ribbed Slate/Copper Dome Roof & Antique Bronze Finial (z = 5.40 to 7.80m!)
    dome_z0 = ent_z + 0.88  # 5.40
    dome_r = 3.38
    dome_h = 1.62           # Dome crown reaches z = 7.02
    # Stepped circular stone drum collar
    parts.append(add_cylinder("Belv_Drum", dome_r + 0.12, dome_r + 0.04, 0.24, segs=24, loc=(0.0, 0.0, dome_z0 + 0.10), mat=m_marble))

    # Graceful slightly-ogival classical dome shell
    dome_prof = []
    n_rings = 10
    for i in range(n_rings + 1):
        t = i / n_rings
        phi = t * math.pi * 0.48
        # Classic graceful Palladian dome profile
        r = dome_r * math.cos(phi) ** 0.92
        z = 0.18 + dome_h * math.sin(phi) ** 0.95
        dome_prof.append((max(0.0, r), z))
    dome_prof[-1] = (0.0, 0.18 + dome_h)
    dome = add_lathe("Belv_Dome", dome_prof, segs=24, loc=(0.0, 0.0, dome_z0), mat=m_dome, smooth_deg=48.0, cap_bottom=True, cap_top=False)
    uv_cylindrical(dome, scale_u=0.55, scale_v=0.60, radial_r=dome_r * 0.7)
    parts.append(dome)

    # 8 Primary Sculpted `weathered_lead` Standing-Seam Structural Dome Ribs aligned over the 8 columns
    # crowned with `gold_trim` gilded crest fillets, plus 8 intermediate `weathered_lead` standing seams!
    for i in range(8):
        a = col_angles[i]
        ca, sa = math.cos(a), math.sin(a)
        lead_pts = []
        gold_pts = []
        for j in range(8):
            t = j / 7.0
            phi = t * math.pi * 0.465
            r_surf = dome_r * (math.cos(phi) ** 0.92)
            z_surf = dome_z0 + 0.18 + dome_h * (math.sin(phi) ** 0.95)
            lead_pts.append(((r_surf + 0.068) * ca, (r_surf + 0.068) * sa, z_surf + 0.032, 0.072 * (1.0 - 0.28 * t)))
            gold_pts.append(((r_surf + 0.112) * ca, (r_surf + 0.112) * sa, z_surf + 0.056, 0.026 * (1.0 - 0.30 * t)))
        parts.append(add_tube(f"Belv_LeadRib_{i}", lead_pts, segs=6, mat="weathered_lead", smooth_deg=38.0))
        parts.append(add_tube(f"Belv_GoldRibFillet_{i}", gold_pts, segs=5, mat=m_gold, smooth_deg=45.0))
        # Gilded base scroll boss at foot of each primary standing-seam rib
        parts.append(add_cylinder(
            f"Belv_RibBoss_{i}", 0.095, 0.075, 0.11, segs=8,
            loc=((dome_r + 0.09) * ca, (dome_r + 0.09) * sa, dome_z0 + 0.24),
            rot=(0, math.pi * 0.42, a), mat=m_gold,
        ))
        # Intermediate `weathered_lead` standing-seam batten bisecting each dome bay
        am = a + math.radians(22.5)
        cam, sam = math.cos(am), math.sin(am)
        seam_pts = []
        for j in range(7):
            t = j / 6.0
            phi = t * math.pi * 0.46
            r_s = dome_r * (math.cos(phi) ** 0.92) + 0.036
            z_s = dome_z0 + 0.18 + dome_h * (math.sin(phi) ** 0.95) + 0.018
            seam_pts.append((r_s * cam, r_s * sam, z_s, 0.032 * (1.0 - 0.30 * t)))
        parts.append(add_tube(f"Belv_LeadSeam_{i}", seam_pts, segs=5, mat="weathered_lead", smooth_deg=40.0))

    # Gilded & bronze lantern crown ring + ornate classical finial reaching exact z = 7.80m!
    crown_z = dome_z0 + 0.18 + dome_h - 0.08  # 7.12
    parts.append(add_cylinder("Belv_CrownLeadCollar", 0.54, 0.48, 0.10, segs=16, loc=(0.0, 0.0, crown_z - 0.02), mat="weathered_lead"))
    fin_prof = [
        (0.46, 0.0),
        (0.50, 0.08),
        (0.32, 0.16),
        (0.20, 0.28),
        (0.28, 0.40),
        (0.14, 0.50),
        (0.04, 0.64),
        (0.0,  0.68),
    ]
    parts.append(add_lathe("Belv_Finial", fin_prof, segs=12, loc=(0.0, 0.0, crown_z), mat=m_gold, smooth_deg=48.0))
    # Weathered-lead dome eave drip flashing + gilded moulding ring around dome base
    eave_ring_p = [(dome_r - 0.02, 0.13), (dome_r + 0.11, 0.13), (dome_r + 0.11, 0.23), (dome_r - 0.02, 0.23)]
    parts.append(add_lathe("Belv_EaveTrim", eave_ring_p, segs=24, loc=(0.0, 0.0, dome_z0), mat="weathered_lead", smooth_deg=42.0, cap_bottom=False, cap_top=False))
    gold_ring_p = [(dome_r + 0.06, 0.22), (dome_r + 0.125, 0.22), (dome_r + 0.125, 0.265), (dome_r + 0.06, 0.265)]
    parts.append(add_lathe("Belv_EaveGoldBead", gold_ring_p, segs=24, loc=(0.0, 0.0, dome_z0), mat=m_gold, smooth_deg=42.0, cap_bottom=False, cap_top=False))

    # 6. Twin Classical Terracotta/Marble Amphora Planters blooming with Scarlet Geraniums & Trailing Ivy
    # placed on the +Y landward bay (y > 0, clear of columns/balustrade and never clipping the adjacent Fountain!)
    bm_belv_ivy = bmesh.new()
    belv_ivy_meta = []
    belv_planter_fol = []
    for sx, sd in ((-1, 7101), (1, 7102)):
        add_terracotta_planter(
            parts, bm_belv_ivy, belv_ivy_meta, f"Belv_EntryPlanter_{sx}",
            cx=sx * 1.50, cy=3.66, z_base=0.61,
            scale=0.85, amphora_handles=True,
            plinth_h=0.41, plinth_buried=0.22, plinth_mat=m_marble, seed=sd,
            foliage_list=belv_planter_fol,
        )

    belv_ivy_fol = finalize_ivy_foliage_obj("Belvedere_IvyFoliage", bm_belv_ivy, belv_ivy_meta)
    belvedere = prepare_and_join(parts, "Belvedere_Static", default_uv_scale=0.65)
    finalize_and_export(
        [belvedere], "belvedere.glb", bake_ao=True, ao_distance=3.0,
        ao_lift=0.52, preview_name="belvedere.png", preview_elev=20.0,
        foliage_objs=[belv_ivy_fol, *belv_planter_fol], ground_weathering=True,
    )
    return {"plinth_radius": 4.4, "total_height_z": round(crown_z + 0.66, 3), "entry_facing": "-Y (Three.js +Z)"}


# ===========================================================================
# 8. FOUNTAIN (Classical Three-Tier Marble Sculpted Fountain)
# ===========================================================================

def build_fountain():
    reset_scene()
    parts = []

    m_marble = "carrara_marble"
    m_warm = "limestone_warm"
    m_water = "water_basin"
    m_bronze = "antique_bronze"

    # Helper to build a true scalloped-lobe hollow classical marble bowl!
    def add_scalloped_bowl(name, r_stem, r_rim, z_bot, z_rim, lobes=16, scallop_amp=0.055,
                           water_z=None, mat=m_marble):
        bm = bmesh.new()
        n_segs = lobes * 4
        # Outer profile from stem junction flaring gracefully out to rolled scalloped lip,
        # then curving inside down to inner bowl floor!
        h = z_rim - z_bot
        # (t_radius_factor, z_offset, scallop_weight)
        prof = [
            (r_stem,         z_bot,             0.0),
            (r_rim * 0.42,   z_bot + h * 0.18,  0.35),
            (r_rim * 0.72,   z_bot + h * 0.42,  0.75),
            (r_rim * 0.94,   z_bot + h * 0.74,  1.00),
            (r_rim * 1.02,   z_rim - 0.04,      1.00),
            (r_rim * 1.00,   z_rim,             0.90),
            (r_rim * 0.90,   z_rim,             0.65),
            (r_rim * 0.84,   z_rim - 0.08,      0.40),
            (r_rim * 0.56,   z_bot + h * 0.46,  0.15),
            (r_stem * 0.85,  z_bot + h * 0.34,  0.0),
        ]
        rings = []
        for r_base, z, sw in prof:
            ring = []
            for i in range(n_segs):
                a = 2.0 * math.pi * i / n_segs
                # Sculpted lotus petal scallop modulation
                petal = abs(math.cos(a * lobes * 0.5))
                r = r_base * (1.0 + scallop_amp * sw * (petal - 0.5))
                z_mod = z + (0.018 * sw * (petal - 0.5) if z >= z_rim - 0.05 else 0.0)
                ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z_mod)))
            rings.append(ring)

        for k in range(len(rings) - 1):
            r0, r1 = rings[k], rings[k + 1]
            for i in range(n_segs):
                ni = (i + 1) % n_segs
                bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
        parts.append(make_mesh_obj(name, bm, mat, smooth_angle_deg=48.0))

        # Water surface disc inside bowl
        if water_z is not None:
            parts.append(add_cylinder(
                f"{name}_water", r_rim * 0.87, r_rim * 0.87, 0.03, segs=32,
                loc=(0.0, 0.0, water_z), mat=m_water, smooth_deg=45.0,
            ))

    # 1. Deep Foundation Skirt (z = -1.2 to 0.0)
    parts.append(add_cylinder("Fnt_Skirt", 2.72, 2.58, 1.24, segs=8, loc=(0.0, 0.0, -0.60),
                              rot=(0, 0, math.pi / 8.0), mat=m_warm, smooth_deg=18.0))

    # 2. Scalloped Octagonal Outer Marble Basin (r = 2.50m, rim height = 0.75m, hollow interior!)
    bm = bmesh.new()
    n_sides = 8
    sub_per_side = 6
    n_pts = n_sides * sub_per_side
    # Cross-section profile of outer basin wall: outer step plinth -> recessed carved wall -> rolled overhanging rim -> hollow inner wall -> basin floor!
    basin_prof = [
        (2.62, 0.00),
        (2.62, 0.14),
        (2.44, 0.18),
        (2.38, 0.54),
        (2.54, 0.62),
        (2.56, 0.72),
        (2.46, 0.75),
        (2.26, 0.75),
        (2.18, 0.68),
        (2.18, 0.14),
    ]
    rings = []
    for r_nom, z in basin_prof:
        ring = []
        for s in range(n_sides):
            a0 = 2.0 * math.pi * s / n_sides
            a1 = 2.0 * math.pi * (s + 1) / n_sides
            for sub in range(sub_per_side):
                u = sub / sub_per_side
                a = a0 + (a1 - a0) * u
                # Octagon edge radius plus gentle convex scallop lobe along each of the 8 sides!
                # Straight octagon chord radius relative to circumradius:
                mid_diff = (u - 0.5) * (2.0 * math.pi / n_sides)
                r_oct = r_nom * math.cos(math.pi / n_sides) / math.cos(mid_diff)
                scallop = 0.14 * math.sin(u * math.pi)
                r = r_oct + (scallop if r_nom > 2.22 else scallop * 0.85)
                ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(n_pts):
            ni = (i + 1) % n_pts
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    bm.faces.new(list(reversed(rings[0])))
    # Inner basin floor cap
    floor_c = bm.verts.new((0.0, 0.0, 0.14))
    for i in range(n_pts):
        ni = (i + 1) % n_pts
        bm.faces.new((rings[-1][i], rings[-1][ni], floor_c))
    parts.append(make_mesh_obj("Fnt_OuterBasin", bm, m_marble, smooth_angle_deg=32.0))

    # 8 Carved Corner Pilaster Pier Bosses & Bronze Rosettes at the octagon corners
    for s in range(n_sides):
        a = 2.0 * math.pi * s / n_sides
        ca, sa = math.cos(a), math.sin(a)
        parts.append(add_box(
            f"Fnt_CornerPier_{s}", (0.36, 0.34, 0.72),
            loc=(2.48 * ca, 2.48 * sa, 0.37), rot=(0, 0, a), mat=m_marble, bevel=0.03,
        ))
        parts.append(add_cylinder(
            f"Fnt_CornerRosette_{s}", 0.09, 0.08, 0.06, segs=10,
            loc=(2.67 * ca, 2.67 * sa, 0.40), rot=(0, math.pi * 0.5, a), mat=m_bronze,
        ))

    # Water surface filling outer basin cleanly at z = 0.62m with subtle sculpted concentric ripples!
    bm_w = bmesh.new()
    w_rings = []
    n_w_rad = 6
    n_w_seg = 48
    w_center = bm_w.verts.new((0.0, 0.0, 0.628))
    for k in range(1, n_w_rad + 1):
        t = k / n_w_rad
        r_base = 2.26 * t
        ripple = 0.012 * math.sin(t * math.pi * 5.0) * (1.0 - 0.5 * t)
        ring = []
        for i in range(n_w_seg):
            a = 2.0 * math.pi * i / n_w_seg
            ring.append(bm_w.verts.new((r_base * math.cos(a), r_base * math.sin(a), 0.62 + ripple)))
        w_rings.append(ring)
    for i in range(n_w_seg):
        bm_w.faces.new((w_center, w_rings[0][i], w_rings[0][(i + 1) % n_w_seg]))
    for k in range(len(w_rings) - 1):
        r0, r1 = w_rings[k], w_rings[k + 1]
        for i in range(n_w_seg):
            ni = (i + 1) % n_w_seg
            bm_w.faces.new((r0[i], r1[i], r1[ni], r0[ni]))
    parts.append(make_mesh_obj("Fnt_MainWater", bm_w, m_water, smooth_angle_deg=65.0))

    # 3. Central Fluted Carved Pedestal + 4 Acanthus Scroll Console Brackets
    ped_prof = [
        (0.76, 0.12),
        (0.76, 0.34),
        (0.64, 0.44),
        (0.56, 0.64),
        (0.42, 0.72),
    ]
    parts.append(add_lathe("Fnt_PedBase", ped_prof, segs=16, loc=(0.0, 0.0, 0.0), mat=m_marble, smooth_deg=35.0))
    # Fluted lower pedestal shaft (z = 0.68 to 1.18)
    add_fluted_column(parts, "Fnt_PedShaft", 0.0, 0.0, 0.64, 0.56, r_base=0.36, r_top=0.33, mat=m_marble, flutes=12)
    # 4 Carved scroll brackets supporting Tier 1 bowl
    for k in range(4):
        a = k * math.pi * 0.5 + math.pi * 0.25
        ca, sa = math.cos(a), math.sin(a)
        pts = [
            (0.42 * ca, 0.42 * sa, 0.66, 0.11),
            (0.64 * ca, 0.64 * sa, 0.86, 0.095),
            (0.56 * ca, 0.56 * sa, 1.06, 0.085),
            (0.76 * ca, 0.76 * sa, 1.24, 0.075),
        ]
        parts.append(add_tube(f"Fnt_Scroll_{k}", pts, segs=8, mat=m_marble, smooth_deg=55.0))

    # 4. Three Progressively Smaller Sculpted Scalloped Lotus Bowls (z = 1.50, 2.35, 3.05)!
    # Tier 1 Bowl (rim z = 1.50m, r = 1.28m)
    add_scalloped_bowl("Fnt_Bowl_1", r_stem=0.34, r_rim=1.28, z_bot=1.08, z_rim=1.50,
                       lobes=16, scallop_amp=0.065, water_z=1.44, mat=m_marble)

    # Fluted stem 1 -> 2 (z = 1.38 to 2.08)
    stem1_prof = [(0.34, 1.36), (0.28, 1.48), (0.34, 1.66), (0.24, 1.88), (0.28, 2.04)]
    parts.append(add_lathe("Fnt_Stem1", stem1_prof, segs=16, loc=(0.0, 0.0, 0.0), mat=m_marble, smooth_deg=48.0))

    # Tier 2 Bowl (rim z = 2.35m, r = 0.86m)
    add_scalloped_bowl("Fnt_Bowl_2", r_stem=0.24, r_rim=0.86, z_bot=1.98, z_rim=2.35,
                       lobes=16, scallop_amp=0.065, water_z=2.30, mat=m_marble)

    # Fluted stem 2 -> 3 (z = 2.24 to 2.82)
    stem2_prof = [(0.24, 2.22), (0.19, 2.36), (0.23, 2.52), (0.16, 2.70), (0.20, 2.80)]
    parts.append(add_lathe("Fnt_Stem2", stem2_prof, segs=16, loc=(0.0, 0.0, 0.0), mat=m_marble, smooth_deg=48.0))

    # Tier 3 Bowl (rim z = 3.05m, r = 0.50m)
    add_scalloped_bowl("Fnt_Bowl_3", r_stem=0.16, r_rim=0.50, z_bot=2.76, z_rim=3.05,
                       lobes=12, scallop_amp=0.070, water_z=3.01, mat=m_marble)

    # Sculpted Classical `antique_bronze` Waterspout Rosettes/Medallions around the Lower & Middle Marble Bowls!
    def _add_bronze_spout_rosette(r_name, r_wall, z_c, az, sc=1.0):
        ca, sa = math.cos(az), math.sin(az)
        # Stepped sculpted bronze medallion plate + raised mascaron boss oriented radially outward along `az`
        med_prof = [
            (0.125 * sc, -0.055 * sc),
            (0.132 * sc,  0.014 * sc),
            (0.112 * sc,  0.026 * sc),
            (0.096 * sc,  0.020 * sc),
            (0.082 * sc,  0.044 * sc),
            (0.056 * sc,  0.062 * sc),
            (0.032 * sc,  0.068 * sc),
            (0.0,         0.068 * sc),
        ]
        parts.append(add_lathe(
            f"{r_name}_medallion", med_prof, segs=12,
            loc=(ca * r_wall, sa * r_wall, z_c),
            rot=(0.0, math.pi * 0.5, az),
            mat=m_bronze, smooth_deg=42.0,
        ))
        # 4 Radial acanthus relief petals framing the bronze medallion
        for pi in range(4):
            pa = pi * math.pi * 0.5 + math.pi * 0.25
            tx, ty = -sa, ca
            off_t = math.cos(pa) * 0.092 * sc
            off_z = math.sin(pa) * 0.092 * sc
            parts.append(add_box(
                f"{r_name}_petal_{pi}", (0.036 * sc, 0.058 * sc, 0.058 * sc),
                loc=(ca * (r_wall + 0.018 * sc) + tx * off_t, sa * (r_wall + 0.018 * sc) + ty * off_t, z_c + off_z),
                rot=(pa, 0.0, az), mat=m_bronze,
            ))
        # Curved protruding tubular bronze waterspout nozzle arching outward where water jets emerge
        spout_pts = [
            (ca * (r_wall + 0.035 * sc), sa * (r_wall + 0.035 * sc), z_c + 0.005 * sc, 0.030 * sc),
            (ca * (r_wall + 0.095 * sc), sa * (r_wall + 0.095 * sc), z_c + 0.012 * sc, 0.024 * sc),
            (ca * (r_wall + 0.148 * sc), sa * (r_wall + 0.148 * sc), z_c - 0.014 * sc, 0.028 * sc),
        ]
        parts.append(add_tube(f"{r_name}_spout", spout_pts, segs=8, mat=m_bronze, smooth_deg=52.0))

    # 4 Lower Marble Bowl (`Fnt_Bowl_1`, rim z=1.50, r=1.28) sculpted bronze waterspout rosettes
    for k in range(4):
        az_low = k * math.pi * 0.5
        _add_bronze_spout_rosette(f"Fnt_LowBowlRosette_{k}", r_wall=1.21, z_c=1.39, az=az_low, sc=1.08)

    # 4 Middle Marble Bowl (`Fnt_Bowl_2`, rim z=2.35, r=0.86) sculpted bronze waterspout rosettes (aligned with upper water arcs)
    for k in range(4):
        az_mid = -(((1 + 3 * k) / 12.0) * 2.0 * math.pi + 0.13)
        _add_bronze_spout_rosette(f"Fnt_MidBowlRosette_{k}", r_wall=0.81, z_c=2.25, az=az_mid, sc=0.88)

    # 5. Carved Classical Medici Urn Finial & Bronze Water Spout Nozzle reaching exact z = 3.70m!
    urn_prof = [
        (0.18, 2.98),
        (0.14, 3.08),
        (0.24, 3.22),
        (0.26, 3.36),
        (0.18, 3.48),
        (0.10, 3.55),
        (0.14, 3.60),
        (0.05, 3.64),
        (0.0,  3.65),
    ]
    parts.append(add_lathe("Fnt_UrnFinial", urn_prof, segs=18, loc=(0.0, 0.0, 0.0), mat=m_marble, smooth_deg=50.0))
    parts.append(add_cylinder("Fnt_Nozzle", 0.045, 0.022, 0.12, segs=10, loc=(0.0, 0.0, 3.64), mat=m_bronze))

    fountain = prepare_and_join(parts, "Fountain_Static", default_uv_scale=0.85)
    finalize_and_export([fountain], "fountain.glb", bake_ao=True, ao_distance=2.2,
                        ao_lift=0.54, preview_name="fountain.png", preview_elev=22.0, ground_weathering=True)
    return {
        "outer_basin_radius": 2.50,
        "outer_rim_z": 0.75,
        "main_water_z": 0.62,
        "bowl_rim_zs": [1.50, 2.35, 3.05],
        "finial_top_z": 3.70,
    }


# ===========================================================================
# Main Driver
# ===========================================================================

BUILDERS = {
    "castle": build_castle,
    "abbey": build_abbey,
    "aqueduct": build_aqueduct,
    "bridge": build_bridge,
    "windmill": build_windmill,
    "villa": build_villa,
    "belvedere": build_belvedere,
    "fountain": build_fountain,
}


def main():
    # Optional subset filter after '--'
    targets = list(BUILDERS.keys())
    if "--" in sys.argv:
        idx = sys.argv.index("--")
        req = [a.strip().lower() for a in sys.argv[idx + 1:] if a.strip()]
        if req:
            targets = [t for t in req if t in BUILDERS]

    summary = {}
    for name in targets:
        print(f"\n==================== BUILDING {name.upper()} ====================")
        meta = BUILDERS[name]()
        glb_path = os.path.join(MODELS_DIR, f"{name}.glb")
        png_path = os.path.join(PREVIEW_DIR, f"{name}.png")
        summary[name] = {
            "glb": glb_path,
            "glb_kb": round(os.path.getsize(glb_path) / 1024.0, 1) if os.path.exists(glb_path) else 0.0,
            "preview": png_path,
            "preview_kb": round(os.path.getsize(png_path) / 1024.0, 1) if os.path.exists(png_path) else 0.0,
            "meta": meta,
        }

    print("\n==================== ARCHITECTURE SUMMARY ====================")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
