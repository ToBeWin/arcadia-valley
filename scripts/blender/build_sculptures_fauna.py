"""
Sculptures, Fauna & Western Props Artisan for Arcadia Valley.
Builds 10 classical, organic, museum-grade GLB assets + 4-view preview contact sheets:
  1. roman_bust_a.glb     - Classical Roman Emperor/Philosopher Marble Bust on Fluted Pedestal
  2. roman_bust_b.glb     - Classical Roman Goddess/Muse Marble Bust on Pedestal (12 deg turn)
  3. hot_air_balloon.glb  - Ornate 16-Gore Scalloped Renaissance/Tuscan Hot Air Balloon (+ BurnerFlame)
  4. white_horse.glb      - Sculpted White Andalusian Horse (+ PIVOT_HorseHead, PIVOT_HorseTail)
  5. sheep.glb            - Fluffy Woolly Grazing Sheep (+ PIVOT_SheepHead)
  6. oak_barrel.glb       - Bulging Tuscan Oak Wine Barrel with 6 Forged Iron Hoops
  7. wine_cart.glb        - Rustic Two-Wheel Tuscan Harvest Wine Cart with Barrels & Grape Baskets
  8. rowboat.glb          - Classic Curved Wooden Lakeside Rowboat with Ribs, Benches & Oars
  9. garden_lamp.glb      - Ornate Forged-Iron Tuscan Garden Lantern Post with Warm Glowing Glass
 10. stone_bench.glb      - Classical Carved Curved Marble Garden Bench with Lion-Scroll Legs
 11. wooden_pier.glb      - Weathered European Lakeside Oak Pier with External Pilings, Ladder & Harbor Lantern

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b -P scripts/blender/build_sculptures_fauna.py
"""

import math
import os
import random
import sys
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler, Quaternion

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common import (
    MODELS_DIR,
    PREVIEW_DIR,
    reset_scene,
    get_material,
    link_obj,
    make_mesh_obj,
    apply_smooth_by_angle,
    box_uv_project,
    add_box,
    add_cylinder,
    add_lathe,
    add_tube,
    join_objects,
    finalize_and_export,
)

# Metaball empirical true-extent scale factor for threshold=0.6, stiffness=2.0
MB_SCALE = 1.745


# ---------------------------------------------------------------------------
# Organic Sculpting & Geometry Helpers
# ---------------------------------------------------------------------------

def join_parts(objs, name, uv_scale=1.0):
    """Ensure every submesh has clean UVs BEFORE joining (prevents add_tube UV layers
    from zeroing out unmapped metaball/lathe/box UVs on joined models!)."""
    valid = [o for o in objs if o is not None and o.type == "MESH"]
    if not valid:
        return None
    bpy.context.view_layer.update()
    for o in valid:
        if not o.data.uv_layers:
            box_uv_project(o, scale=uv_scale)
    return join_objects(valid, name)


def set_origin_to_pivot(obj, pivot_xyz):
    """Shift mesh vertices so object origin sits cleanly at pivot_xyz in world space."""
    p = Vector(pivot_xyz)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.data.transform(Matrix.Translation(-p))
    obj.location = p
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    return obj


def mb_ball(co, r, negative=False, stiffness=2.0):
    return {
        "type": "BALL",
        "co": co,
        "radius": r * MB_SCALE,
        "negative": negative,
        "stiffness": stiffness,
    }


def mb_ellipsoid(co, rx, ry, rz, rot=(0.0, 0.0, 0.0), negative=False, stiffness=2.0):
    return {
        "type": "ELLIPSOID",
        "co": co,
        "radius": MB_SCALE,
        "size": (rx, ry, rz),
        "rot": rot,
        "negative": negative,
        "stiffness": stiffness,
    }


def mb_capsule(p0, p1, r, negative=False, stiffness=2.0):
    v0 = Vector(p0)
    v1 = Vector(p1)
    mid = (v0 + v1) * 0.5
    d = v1 - v0
    length = d.length
    if length < 1e-5:
        return mb_ball(tuple(mid), r, negative=negative, stiffness=stiffness)
    quat = Vector((1.0, 0.0, 0.0)).rotation_difference(d.normalized())
    return {
        "type": "CAPSULE",
        "co": tuple(mid),
        "radius": r * MB_SCALE,
        "size_x": length * 0.5,
        "quat": quat,
        "negative": negative,
        "stiffness": stiffness,
    }


def metaball_to_mesh(name, elements, resolution=0.032, threshold=0.6,
                     smooth_iters=5, smooth_factor=0.5, target_tris=None, mat=None):
    mb = bpy.data.metaballs.new(name + "_mb")
    mb.resolution = resolution
    mb.render_resolution = resolution
    mb.threshold = threshold
    for el in elements:
        e = mb.elements.new()
        e.type = el.get("type", "ELLIPSOID")
        e.co = el["co"]
        e.radius = el.get("radius", 0.2)
        if "size" in el:
            e.size_x, e.size_y, e.size_z = el["size"]
        elif "size_x" in el:
            e.size_x = el["size_x"]
        if "quat" in el:
            e.rotation = el["quat"]
        elif "rot" in el:
            e.rotation = Euler(el["rot"]).to_quaternion()
        e.stiffness = el.get("stiffness", 2.0)
        if el.get("negative", False):
            e.use_negative = True

    obj = bpy.data.objects.new(name, mb)
    link_obj(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.view_layer.objects.active
    obj.name = name

    if smooth_iters > 0:
        mod = obj.modifiers.new("Smooth", "SMOOTH")
        mod.factor = smooth_factor
        mod.iterations = smooth_iters
        bpy.ops.object.modifier_apply(modifier=mod.name)

    if target_tris is not None:
        cur_tris = sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)
        if cur_tris > target_tris:
            ratio = max(0.05, min(0.98, target_tris / float(cur_tris)))
            mod_d = obj.modifiers.new("Decimate", "DECIMATE")
            mod_d.ratio = ratio
            bpy.ops.object.modifier_apply(modifier=mod_d.name)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()

    if mat is not None:
        if isinstance(mat, str):
            mat = get_material(mat)
        obj.data.materials.append(mat)
    apply_smooth_by_angle(obj, 180.0)
    return obj


def add_elliptical_tube(name, stations, segs=12, mat=None, cap_start=True, cap_end=True,
                        smooth_deg=180.0, ref_axis=Vector((1.0, 0.0, 0.0))):
    """
    Build an organic lofted tube with elliptical cross-sections.
    stations: list of (x, y, z, rx, ry) where rx is along projected ref_axis (lateral X)
              and ry is along the perpendicular (front-to-back).
    """
    bm = bmesh.new()
    pts = [Vector((s[0], s[1], s[2])) for s in stations]
    rings = []
    prev_n = ref_axis.normalized()

    for i, st in enumerate(stations):
        p = pts[i]
        rx, ry = st[3], st[4]
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        if t.length < 1e-6:
            t = Vector((0, 0, -1))
        n = prev_n - t * prev_n.dot(t)
        if n.length < 1e-4:
            alt = Vector((0, 1, 0)) if abs(t.x) > 0.8 else Vector((1, 0, 0))
            n = alt - t * alt.dot(t)
        n.normalize()
        prev_n = n
        b = t.cross(n).normalized()

        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            offset = n * (math.cos(a) * rx) + b * (math.sin(a) * ry)
            ring.append(bm.verts.new(p + offset))
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for s in range(segs):
            ns = (s + 1) % segs
            bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))

    if cap_start and len(rings) >= 2:
        bm.faces.new(list(reversed(rings[0])))
    if cap_end and len(rings) >= 2:
        bm.faces.new(rings[-1])

    return make_mesh_obj(name, bm, mat, smooth_angle_deg=smooth_deg)


def add_uv_sphere(name, rx, ry, rz, loc=(0, 0, 0), rot=(0, 0, 0),
                  segs=16, rings=10, mat=None, smooth_deg=180.0):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=1.0)
    bmesh.ops.scale(bm, vec=(rx, ry, rz), verts=bm.verts[:])
    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=smooth_deg)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def add_ico(name, rx, ry, rz, loc=(0, 0, 0), rot=(0, 0, 0), subdiv=1, mat=None, smooth_deg=180.0):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    bmesh.ops.scale(bm, vec=(rx, ry, rz), verts=bm.verts[:])
    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=smooth_deg)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def add_torus_ring(name, major_r, minor_r, major_segs=32, minor_segs=10,
                   loc=(0, 0, 0), rot=(0, 0, 0), mat=None, smooth_deg=180.0):
    bm = bmesh.new()
    rings = []
    for i in range(major_segs):
        a = 2.0 * math.pi * i / major_segs
        ca, sa = math.cos(a), math.sin(a)
        ring = []
        for j in range(minor_segs):
            b = 2.0 * math.pi * j / minor_segs
            r = major_r + minor_r * math.cos(b)
            z = minor_r * math.sin(b)
            ring.append(bm.verts.new((r * ca, r * sa, z)))
        rings.append(ring)
    for i in range(major_segs):
        ni = (i + 1) % major_segs
        for j in range(minor_segs):
            nj = (j + 1) % minor_segs
            bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))
    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=smooth_deg)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def add_fluted_column(name, r_bot, r_top, z0, z1, flutes=16, flute_depth=0.015,
                      segs_per_flute=4, v_rings=6, mat="carrara_marble"):
    """Classical fluted cylindrical column shaft with subtle entasis and concave flutes."""
    bm = bmesh.new()
    total_segs = flutes * segs_per_flute
    rings = []
    for k in range(v_rings + 1):
        t = k / float(v_rings)
        z = z0 + (z1 - z0) * t
        # Classical subtle entasis swell around 1/3 height
        entasis = 0.012 * math.sin(t * math.pi)
        base_r = r_bot * (1.0 - t) + r_top * t + entasis
        # Taper flutes smoothly to flat collar at very top and bottom 6%
        flute_env = min(1.0, min(t, 1.0 - t) / 0.07)
        flute_env = flute_env * flute_env * (3.0 - 2.0 * flute_env)
        ring = []
        for i in range(total_segs):
            a = 2.0 * math.pi * i / total_segs
            local_f = (i % segs_per_flute) / float(segs_per_flute)
            # Flat fillet near 0/1, concave flute scoop in middle
            if local_f < 0.14 or local_f > 0.86:
                scoop = 0.0
            else:
                u = (local_f - 0.14) / 0.72
                scoop = math.sin(u * math.pi)
            r = base_r - flute_depth * scoop * flute_env
            ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(total_segs):
            ni = (i + 1) % total_segs
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    return make_mesh_obj(name, bm, mat, smooth_angle_deg=48.0)


def gauss(x, mu, sig):
    d = (x - mu) / sig
    return math.exp(-0.5 * d * d)


# ---------------------------------------------------------------------------
# Classical Greco-Roman Sculpted Head & Bust Helpers
# ---------------------------------------------------------------------------

def build_classical_head(name, head_center, gender="male", mat="carrara_marble",
                         yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """
    Parametrically sculpted museum-grade Greco-Roman marble head facing -Y.
    Heroic classical proportions with crisp brow ridge, deep eye sockets,
    sculpted eyelids, aquiline/straight classical nose, cheekbones, full
    sculpted lips, strong jaw/chin, and carved ears.
    """
    is_male = (gender == "male")
    # Heroic classical bust head scale (read clearly from gallery & garden distance!)
    sx = 0.122 if is_male else 0.108
    sy = 0.146 if is_male else 0.134
    sz = 0.168 if is_male else 0.154

    segs_u = 72
    segs_v = 48
    bm = bmesh.new()

    rings = []
    top_v = bm.verts.new((0.0, 0.015, sz * 1.02))
    bot_v = bm.verts.new((0.0, 0.010, -sz * 0.94))

    for iv in range(1, segs_v):
        phi = math.pi * 0.5 - math.pi * iv / segs_v
        cp = math.cos(phi)
        sp = math.sin(phi)
        ring = []
        for iu in range(segs_u):
            theta = 2.0 * math.pi * iu / segs_u
            if theta > math.pi:
                theta -= 2.0 * math.pi
            at = abs(theta)

            rx = sx
            ry = sy
            rz = sz

            if sp < 0.0:
                jaw_t = -sp
                taper_x = (0.30 if is_male else 0.38) * (jaw_t ** 1.28)
                rx *= (1.0 - taper_x)
                if at > 1.35:
                    ry *= (1.0 - 0.25 * jaw_t)
            else:
                rx *= (1.0 + 0.06 * math.sin(phi * 1.6))
                if at > 1.7:
                    ry *= (1.0 + 0.10 * cp)

            temple = gauss(at, 1.05, 0.28) * gauss(phi, 0.32, 0.22)
            rx -= 0.012 * temple

            x = rx * cp * math.sin(theta)
            y = -ry * cp * math.cos(theta)
            z = rz * sp

            front_dir_x = math.sin(theta)
            front_dir_y = -math.cos(theta)
            disp_fwd = 0.0
            disp_z = 0.0

            # 1. Strong Classical Brow Ridge & Glabella
            brow_strength = 0.028 if is_male else 0.018
            brow = brow_strength * gauss(phi, 0.175, 0.075) * gauss(at, 0.28, 0.36)
            glabella = -0.009 * gauss(phi, 0.165, 0.055) * gauss(at, 0.0, 0.075)
            disp_fwd += brow + glabella

            # 2. Deeply Carved Classical Orbital Eye Sockets
            orbit_depth = -0.031 if is_male else -0.025
            orbit = orbit_depth * gauss(phi, 0.042, 0.085) * gauss(at, 0.325, 0.155)
            disp_fwd += orbit

            # 3. Sculpted Eyeballs, Crisp Classical Eyelids & Carved Iris Rim
            eyeball = 0.017 * gauss(phi, 0.045, 0.044) * gauss(at, 0.32, 0.095)
            upper_lid = 0.012 * gauss(phi, 0.080, 0.020) * gauss(at, 0.32, 0.105)
            lower_lid = 0.008 * gauss(phi, 0.008, 0.019) * gauss(at, 0.32, 0.098)
            lid_slit = -0.007 * gauss(phi, 0.043, 0.010) * gauss(at, 0.32, 0.095)
            pupil_scoop = -0.004 * gauss(phi, 0.045, 0.016) * gauss(at, 0.315, 0.028)
            disp_fwd += eyeball + upper_lid + lower_lid + lid_slit + pupil_scoop

            # 4. Commanding Straight/Aquiline Roman Nose + Tip + Nostrils
            if -0.28 < phi < 0.24 and at < 0.36:
                nose_u = (0.16 - phi) / 0.32
                if 0.0 <= nose_u <= 1.14:
                    bridge_profile = math.sin(min(1.0, nose_u) * math.pi * 0.56)
                    aquiline = (0.010 * gauss(nose_u, 0.42, 0.17)) if is_male else 0.0
                    nose_h = (0.052 if is_male else 0.043) * bridge_profile + aquiline
                    if nose_u > 0.90:
                        nose_h *= max(0.0, 1.0 - (nose_u - 0.90) / 0.24)
                    ridge_w = 0.072 + 0.032 * min(1.0, nose_u)
                    nose_ridge = nose_h * gauss(at, 0.0, ridge_w)
                    tip_bulge = 0.015 * gauss(phi, -0.155, 0.038) * gauss(at, 0.0, 0.082)
                    alae = 0.018 * gauss(phi, -0.175, 0.035) * gauss(at, 0.132, 0.050)
                    nostril_cut = -0.010 * gauss(phi, -0.208, 0.020) * gauss(at, 0.088, 0.038)
                    disp_fwd += nose_ridge + tip_bulge + alae + nostril_cut

            # 5. Defined Classical Cheekbones, Nasolabial Fold & Noble Cheek Planes
            cheekbone = (0.021 if is_male else 0.018) * gauss(phi, -0.10, 0.10) * gauss(at, 0.55, 0.21)
            cheek_hollow = (-0.013 if is_male else -0.007) * gauss(phi, -0.32, 0.11) * gauss(at, 0.60, 0.19)
            disp_fwd += cheekbone + cheek_hollow

            # 6. Philtrum & Deeply Sculpted Classical Lips
            philtrum = -0.007 * gauss(phi, -0.255, 0.032) * gauss(at, 0.0, 0.045)
            lip_w = 0.21 if is_male else 0.19
            cupid = 0.84 + 0.28 * gauss(at, 0.078, 0.048) - 0.18 * gauss(at, 0.0, 0.032)
            upper_lip = (0.022 if is_male else 0.022) * cupid * gauss(phi, -0.322, 0.026) * gauss(at, 0.0, lip_w)
            lip_part = -0.012 * gauss(phi, -0.360, 0.012) * gauss(at, 0.0, lip_w * 0.92)
            lower_lip = (0.023 if is_male else 0.023) * gauss(phi, -0.402, 0.030) * gauss(at, 0.0, lip_w * 0.86)
            mento_groove = -0.013 * gauss(phi, -0.470, 0.035) * gauss(at, 0.0, 0.18)
            disp_fwd += philtrum + upper_lip + lip_part + lower_lip + mento_groove

            # 7. Strong Classical Chin & Defined Jawline
            chin_proj = (0.032 if is_male else 0.024) * gauss(phi, -0.58, 0.095) * gauss(at, 0.0, 0.22 if is_male else 0.17)
            chin_cleft = (-0.005 if is_male else 0.0) * gauss(phi, -0.59, 0.055) * gauss(at, 0.0, 0.040)
            jaw_angle = (0.020 if is_male else 0.010) * gauss(phi, -0.45, 0.13) * gauss(at, 1.15, 0.22)
            disp_fwd += chin_proj + chin_cleft + jaw_angle

            disp_z -= 0.016 * gauss(phi, -0.62, 0.15) * gauss(at, 0.0, 0.36)

            x += front_dir_x * disp_fwd
            y += front_dir_y * disp_fwd
            z += disp_z
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for iu in range(segs_u):
        niu = (iu + 1) % segs_u
        bm.faces.new((top_v, rings[0][iu], rings[0][niu]))
    for iv in range(len(rings) - 1):
        r0, r1 = rings[iv], rings[iv + 1]
        for iu in range(segs_u):
            niu = (iu + 1) % segs_u
            bm.faces.new((r0[iu], r1[iu], r1[niu], r0[niu]))
    for iu in range(segs_u):
        niu = (iu + 1) % segs_u
        bm.faces.new((bot_v, rings[-1][niu], rings[-1][iu]))

    head_obj = make_mesh_obj(name + "_skull", bm, mat, smooth_angle_deg=180.0)

    parts = [head_obj]
    for side in (-1.0, 1.0):
        ear_x = side * (sx * 0.94)
        ear_y = 0.018
        ear_z = -0.014
        ear_pts = [
            (ear_x - side * 0.006, ear_y - 0.012, ear_z + 0.024, 0.007, 0.008),
            (ear_x + side * 0.010, ear_y - 0.002, ear_z + 0.038, 0.008, 0.010),
            (ear_x + side * 0.017, ear_y + 0.016, ear_z + 0.026, 0.008, 0.011),
            (ear_x + side * 0.015, ear_y + 0.018, ear_z - 0.006, 0.008, 0.010),
            (ear_x + side * 0.007, ear_y + 0.006, ear_z - 0.034, 0.009, 0.011),
            (ear_x - side * 0.007, ear_y - 0.005, ear_z - 0.028, 0.008, 0.009),
        ]
        parts.append(add_elliptical_tube(f"{name}_ear_{side}", ear_pts, segs=6, mat=mat, smooth_deg=180.0))

    head = join_parts(parts, name, uv_scale=1.25)
    head.rotation_euler = (math.radians(pitch_deg), math.radians(roll_deg), math.radians(yaw_deg))
    head.location = head_center
    return head


def build_sculpted_bust_drapery(name, z_bot=1.48, z_top=1.90, width_x=0.35, depth_y=0.175,
                                diagonal=True, mat="carrara_marble"):
    """Continuous carved Greco-Roman marble toga/chiton torso & mantle with integrated
    sinusoidal catenary drapery folds (replaces separate floating sausage tubes!)."""
    bm = bmesh.new()
    n_u = 44
    n_v = 24
    rings = []
    for iv in range(n_v + 1):
        v = iv / float(n_v)  # 0 = narrow socle waist, 1 = broad classical shoulders/collar
        z = z_bot + (z_top - z_bot) * v
        # Classical heroic bust crescent silhouette: narrow at socle base, broad at shoulders, tapering into collar
        shoulder_env = math.sin(min(1.0, v * 1.12) * math.pi * 0.56) ** 0.72
        collar_taper = 1.0 - 0.52 * max(0.0, (v - 0.78) / 0.22) ** 1.5
        rx = (0.145 + (width_x - 0.145) * shoulder_env) * collar_taper
        ry = (0.105 + (depth_y - 0.105) * shoulder_env) * (1.0 - 0.34 * max(0.0, (v - 0.80) / 0.20))

        ring = []
        for iu in range(n_u):
            ang = 2.0 * math.pi * iu / n_u
            if ang > math.pi:
                ang -= 2.0 * math.pi
            sx_a = math.sin(ang)
            cy_a = -math.cos(ang)  # -Y is front (ang = 0)
            front_mask = max(0.0, math.cos(ang * 0.82)) ** 1.15

            # Continuous carved classical catenary toga/chiton folds integrated into the marble torso!
            if diagonal:
                # Imperial Roman paludamentum sweeping diagonally from right fibula (-X) across chest
                catenary = v * 4.4 + sx_a * 1.25 + 0.35 * (sx_a * sx_a)
                pleat = (0.5 + 0.5 * math.sin(catenary * math.pi * 2.0)) ** 1.45
                fold_disp = 0.022 * pleat * front_mask * math.sin(v * math.pi)
                # Tunic V-collar recess near upper center chest
                v_neck = -0.016 * gauss(sx_a, 0.05, 0.26) * smooth_step(0.62, 0.92, v) * front_mask
            else:
                # Symmetric Greek chiton V-draped pleats gathered from twin shoulder pins
                catenary = v * 5.0 + 1.55 * (1.0 - abs(sx_a))
                pleat = (0.5 + 0.5 * math.sin(catenary * math.pi * 2.0)) ** 1.40
                fold_disp = 0.019 * pleat * front_mask * math.sin(v * math.pi)
                v_neck = -0.015 * gauss(sx_a, 0.0, 0.28) * smooth_step(0.64, 0.94, v) * front_mask

            back_fold = 0.008 * math.sin((v * 3.2 + abs(sx_a) * 1.4) * math.pi * 2.0) * max(0.0, -math.cos(ang))
            disp = fold_disp + v_neck + back_fold
            x = (rx + disp * 0.65) * sx_a
            y = (ry + disp) * cy_a + 0.010
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for iv in range(n_v):
        r0, r1 = rings[iv], rings[iv + 1]
        for iu in range(n_u):
            niu = (iu + 1) % n_u
            bm.faces.new((r0[iu], r0[niu], r1[niu], r1[iu]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=180.0)
    box_uv_project(obj, scale=1.25)
    return obj


def smooth_step(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / max(1e-6, e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def build_roman_pedestal(prefix, top_z=1.32, skirt_z=-0.40, style="cylindrical",
                         mat="carrara_marble", socle_mat="statuary_marble"):
    """
    Classical Roman marble pedestal with underground skirt, stepped plinth,
    fluted shaft (cylindrical or octagonal), moulded cornice cap with front recessed
    inscription tablet, and turned round statuary marble socle.
    """
    parts = []

    # 1. Underground root skirt (z = skirt_z..0.0)
    parts.append(add_box(f"{prefix}_skirt", (0.76, 0.76, abs(skirt_z) + 0.02),
                         loc=(0, 0, skirt_z * 0.5), mat=mat, bevel=0.0))

    # 2. Stepped classical square base plinth (z = 0.0..0.24)
    parts.append(add_box(f"{prefix}_plinth1", (0.76, 0.76, 0.11),
                         loc=(0, 0, 0.055), mat=mat, bevel=0.012))
    parts.append(add_box(f"{prefix}_plinth2", (0.66, 0.66, 0.09),
                         loc=(0, 0, 0.155), mat=mat, bevel=0.012))

    # Base classical Attic torus-scotia-torus moulding (z = 0.20..0.34)
    base_prof = [
        (0.32, 0.20),
        (0.32, 0.225),
        (0.285, 0.255),
        (0.265, 0.285),
        (0.290, 0.310),
        (0.258, 0.335),
        (0.242, 0.348),
    ]
    parts.append(add_lathe(f"{prefix}_base_mould", base_prof,
                           segs=32 if style == "cylindrical" else 8, mat=mat,
                           smooth_deg=55.0 if style == "cylindrical" else 20.0))

    # 3. Classical fluted shaft (z = 0.34..0.98)
    shaft_z0 = 0.34
    shaft_z1 = top_z - 0.34
    if style == "cylindrical":
        parts.append(add_fluted_column(
            f"{prefix}_shaft", r_bot=0.242, r_top=0.222,
            z0=shaft_z0, z1=shaft_z1, flutes=16, flute_depth=0.015,
            segs_per_flute=4, v_rings=6, mat=mat
        ))
    else:
        # Octagonal classical shaft with 8 recessed fluted panels & crisp chamfered ribs
        parts.append(add_fluted_column(
            f"{prefix}_shaft_oct", r_bot=0.236, r_top=0.214,
            z0=shaft_z0, z1=shaft_z1, flutes=8, flute_depth=0.020,
            segs_per_flute=4, v_rings=6, mat=mat
        ))

    # 4. Necking astragal & classical echinus collar (shaft_z1..shaft_z1+0.09)
    neck_prof = [
        (0.220, shaft_z1 - 0.01),
        (0.242, shaft_z1 + 0.012),
        (0.224, shaft_z1 + 0.032),
        (0.255, shaft_z1 + 0.062),
        (0.295, shaft_z1 + 0.095),
    ]
    parts.append(add_lathe(f"{prefix}_necking", neck_prof,
                           segs=32 if style == "cylindrical" else 8, mat=mat,
                           smooth_deg=55.0 if style == "cylindrical" else 25.0))

    # 5. Square Classical Frieze Dado with Front Recessed Inscription Tablet (facing -Y)
    dado_z0 = shaft_z1 + 0.085
    dado_h = 0.165
    dado_cz = dado_z0 + dado_h * 0.5
    dado_w = 0.54
    parts.append(add_box(f"{prefix}_dado", (dado_w, dado_w, dado_h),
                         loc=(0, 0, dado_cz), mat=mat, bevel=0.010))
    # Recessed inscription tablet frame on front (-Y) face:
    # 4 crisp bevelled moulding bars framing a sunken front plaque!
    tab_y = -dado_w * 0.5 - 0.010
    tab_w = 0.38
    tab_h = 0.105
    bar_t = 0.020
    parts.append(add_box(f"{prefix}_tab_top", (tab_w + bar_t, 0.026, bar_t),
                         loc=(0, tab_y, dado_cz + tab_h * 0.5), mat=mat, bevel=0.004))
    parts.append(add_box(f"{prefix}_tab_bot", (tab_w + bar_t, 0.026, bar_t),
                         loc=(0, tab_y, dado_cz - tab_h * 0.5), mat=mat, bevel=0.004))
    parts.append(add_box(f"{prefix}_tab_l", (bar_t, 0.026, tab_h),
                         loc=(-tab_w * 0.5, tab_y, dado_cz), mat=mat, bevel=0.004))
    parts.append(add_box(f"{prefix}_tab_r", (bar_t, 0.026, tab_h),
                         loc=(tab_w * 0.5, tab_y, dado_cz), mat=mat, bevel=0.004))

    # 6. Stepped Flared Classical Cornice Cap (up to top_z)
    corn_z = dado_z0 + dado_h
    rem = top_z - corn_z
    parts.append(add_box(f"{prefix}_corn1", (0.60, 0.60, rem * 0.42),
                         loc=(0, 0, corn_z + rem * 0.21), mat=mat, bevel=0.010))
    parts.append(add_box(f"{prefix}_corn2", (0.68, 0.68, rem * 0.58),
                         loc=(0, 0, corn_z + rem * 0.71), mat=mat, bevel=0.012))

    # 7. Turned Round Classical Marble Socle (top_z .. top_z + 0.16)
    socle_h = 0.16 if style == "cylindrical" else 0.15
    soc_prof = [
        (0.165, top_z - 0.005),
        (0.168, top_z + socle_h * 0.15),
        (0.140, top_z + socle_h * 0.26),
        (0.105, top_z + socle_h * 0.52),
        (0.128, top_z + socle_h * 0.76),
        (0.152, top_z + socle_h * 0.92),
        (0.135, top_z + socle_h * 1.02),
    ]
    parts.append(add_lathe(f"{prefix}_socle", soc_prof, segs=28, mat=socle_mat, smooth_deg=60.0))

    return parts, top_z + socle_h


# ---------------------------------------------------------------------------
# 1. roman_bust_a.glb — Classical Roman Emperor/Philosopher Marble Bust
# ---------------------------------------------------------------------------

def build_roman_bust_a():
    reset_scene()
    parts, socle_top = build_roman_pedestal(
        "busta", top_z=1.32, skirt_z=-0.40, style="cylindrical",
        mat="carrara_marble", socle_mat="statuary_marble"
    )
    # socle_top == 1.48, total height == 2.35

    # Continuous Sculpted Roman Paludamentum / Toga Draped Chest & Classical Neck (z = 1.48..2.02)
    parts.append(build_sculpted_bust_drapery(
        "busta_draped_torso", z_bot=1.48, z_top=1.91, width_x=0.355, depth_y=0.172,
        diagonal=True, mat="statuary_marble"
    ))
    neck_els = [
        mb_capsule((-0.15, 0.015, 1.84), (0.0, 0.010, 1.94), 0.088),
        mb_capsule((0.15, 0.015, 1.84), (0.0, 0.010, 1.94), 0.088),
        mb_capsule((0.0, 0.012, 1.83), (0.0, 0.004, 2.02), 0.082),
        mb_capsule((-0.054, 0.004, 1.99), (-0.020, -0.048, 1.86), 0.030),
        mb_capsule((0.054, 0.004, 1.99), (0.020, -0.048, 1.86), 0.030),
    ]
    parts.append(metaball_to_mesh(
        "busta_neck", neck_els, resolution=0.018, smooth_iters=4,
        target_tris=520, mat="statuary_marble"
    ))

    # Carved Roman Military Fibula (Circular Shoulder Brooch Clasp in Antique Bronze)
    fib_loc = (-0.235, -0.082, 1.865)
    fib_rot = (math.radians(52), math.radians(-26), math.radians(-18))
    fib_prof = [(0.0, 0.0), (0.046, 0.0), (0.046, 0.012), (0.036, 0.020),
                (0.025, 0.017), (0.016, 0.026), (0.0, 0.029)]
    parts.append(add_lathe("busta_fibula", fib_prof, segs=16, loc=fib_loc, rot=fib_rot,
                           mat="antique_bronze", smooth_deg=55.0))

    # Commanding Classical Roman Emperor Head (center z = 2.130, crown + curls reach exact z = 2.35!)
    head_c = Vector((0.0, -0.010, 2.130))
    parts.append(build_classical_head("busta_head", head_c, gender="male", mat="statuary_marble"))

    # Lush Volumetric Classical Roman Wavy Curls Hair Cap completely crowning head & nape!
    hair_els = [
        mb_ellipsoid((0.0, 0.015, 2.252), 0.142, 0.160, 0.095),
        mb_ellipsoid((0.0, 0.090, 2.168), 0.134, 0.114, 0.126),
        mb_ellipsoid((0.0, 0.096, 2.055), 0.114, 0.090, 0.086),
        mb_ellipsoid((-0.114, 0.028, 2.192), 0.058, 0.106, 0.095),
        mb_ellipsoid((0.114, 0.028, 2.192), 0.058, 0.106, 0.095),
        mb_ellipsoid((-0.115, -0.024, 2.142), 0.038, 0.054, 0.062),
        mb_ellipsoid((0.115, -0.024, 2.142), 0.038, 0.054, 0.062),
        mb_ball((-0.075, 0.138, 2.21), 0.060, stiffness=2.8),
        mb_ball((0.075, 0.138, 2.21), 0.060, stiffness=2.8),
        mb_ball((0.0, 0.155, 2.16), 0.064, stiffness=2.8),
        mb_ball((-0.074, 0.142, 2.09), 0.058, stiffness=2.8),
        mb_ball((0.074, 0.142, 2.09), 0.058, stiffness=2.8),
        mb_ball((0.0, 0.144, 2.03), 0.058, stiffness=2.8),
        mb_ball((-0.058, 0.040, 2.29), 0.060, stiffness=2.8),
        mb_ball((0.058, 0.040, 2.29), 0.060, stiffness=2.8),
        mb_ball((0.0, -0.045, 2.275), 0.056, stiffness=2.8),
    ]
    parts.append(metaball_to_mesh(
        "busta_haircap", hair_els, resolution=0.018, smooth_iters=2,
        smooth_factor=0.40, target_tris=720, mat="statuary_marble"
    ))

    # Individually sculpted Augustan wavy curls framing forehead, temples AND back nape
    for i in range(11):
        t = (i / 10.0) * 2.0 - 1.0
        ang = t * 1.42
        swirl = 0.18 if t >= -0.15 else -0.20
        r_base = 0.136
        z_top = 2.275 - 0.032 * (t * t)
        z_mid = 2.238 - 0.040 * (t * t)
        z_tip = 2.204 - 0.036 * (t * t)
        pts = [
            (r_base * 0.88 * math.sin(ang), -r_base * 0.94 * math.cos(ang) - 0.005, z_top, 0.022, 0.015),
            (r_base * 1.05 * math.sin(ang + swirl * 0.5), -r_base * 1.10 * math.cos(ang + swirl * 0.5) - 0.008, z_mid, 0.024, 0.016),
            (r_base * 1.00 * math.sin(ang + swirl), -r_base * 1.08 * math.cos(ang + swirl) - 0.008, z_tip, 0.009, 0.007),
        ]
        parts.append(add_elliptical_tube(f"busta_curl_f_{i}", pts, segs=5, mat="statuary_marble"))

    for i in range(7):
        t = (i / 6.0) * 2.0 - 1.0
        ang = math.pi + t * 1.15
        r_b = 0.138
        pts = [
            (r_b * 0.92 * math.sin(ang), -r_b * 1.08 * math.cos(ang) + 0.012, 2.22, 0.024, 0.016),
            (r_b * 1.00 * math.sin(ang + 0.10 * math.sin(i)), -r_b * 1.16 * math.cos(ang) + 0.014, 2.11, 0.026, 0.017),
            (r_b * 0.88 * math.sin(ang - 0.08 * math.sin(i)), -r_b * 1.02 * math.cos(ang) + 0.012, 2.00, 0.013, 0.010),
        ]
        parts.append(add_elliptical_tube(f"busta_curl_b_{i}", pts, segs=5, mat="statuary_marble"))

    # Carved Imperial Roman Laurel Wreath (Antique Bronze / Gilt Inlaid Crown)
    for side in (-1.0, 1.0):
        branch_pts = []
        n_b = 9
        for k in range(n_b + 1):
            u = k / float(n_b)
            ang = side * (math.pi * (1.0 - u * 0.93))
            rx_w = 0.145
            ry_w = 0.166
            x = rx_w * math.sin(ang)
            y = -ry_w * math.cos(ang) + 0.014
            z = 2.125 + 0.158 * (u ** 0.85)
            branch_pts.append((x, y, z, 0.0075 - 0.0018 * u))
        parts.append(add_tube(f"busta_wreath_stem_{side}", branch_pts, segs=6, mat="antique_bronze"))

        for k in range(1, n_b):
            u = k / float(n_b)
            ang = side * (math.pi * (1.0 - u * 0.93))
            x = 0.146 * math.sin(ang)
            y = -0.167 * math.cos(ang) + 0.014
            z = 2.125 + 0.158 * (u ** 0.85)
            ang_next = side * (math.pi * (1.0 - (u + 0.07) * 0.93))
            tang = Vector((0.146 * math.sin(ang_next) - x, -0.167 * math.cos(ang_next) + 0.014 - y, 0.012)).normalized()
            out_n = Vector((math.sin(ang), -math.cos(ang), 0.22)).normalized()
            up_n = tang.cross(out_n).normalized() * side

            for leaf_dir in (-1.0, 1.0):
                l_dir = (tang * 0.80 + up_n * (leaf_dir * 0.52) + out_n * 0.24).normalized()
                l_len = 0.056 - 0.010 * u
                l_mid = Vector((x, y, z)) + l_dir * (l_len * 0.5) + out_n * 0.007
                leaf_q = Vector((0.0, 0.0, 1.0)).rotation_difference(l_dir)
                parts.append(add_ico(
                    f"busta_leaf_{side}_{k}_{leaf_dir}",
                    0.014, 0.0045, l_len * 0.52,
                    loc=tuple(l_mid), rot=tuple(leaf_q.to_euler()),
                    subdiv=1, mat="antique_bronze"
                ))

        # Sculpted laurel tie ribbon draped neatly against the back curls (no weird floating dots!)
        rib_pts = [
            (side * 0.014, 0.174, 2.125, 0.009, 0.004),
            (side * 0.028, 0.164, 2.045, 0.011, 0.004),
            (side * 0.042, 0.145, 1.960, 0.012, 0.004),
        ]
        parts.append(add_elliptical_tube(f"busta_ribbon_{side}", rib_pts, segs=6, mat="antique_bronze"))

    hero = join_parts(parts, "RomanBustEmperor", uv_scale=1.2)
    finalize_and_export(
        [hero], "roman_bust_a.glb", uv_scale=1.2, bake_ao=True,
        ao_distance=1.3, ao_lift=0.38, preview_name="roman_bust_a.png", preview_elev=16.0
    )


# ---------------------------------------------------------------------------
# 2. roman_bust_b.glb — Classical Roman Goddess/Muse Marble Bust (12 deg turn)
# ---------------------------------------------------------------------------

def build_roman_bust_b():
    reset_scene()
    parts, socle_top = build_roman_pedestal(
        "bustb", top_z=1.30, skirt_z=-0.40, style="octagonal",
        mat="carrara_marble", socle_mat="statuary_marble"
    )
    # socle_top == 1.45, total height == 2.30

    # Continuous Sculpted Greco-Roman Chiton Draped Shoulders & Proportional Classical Neck (z = 1.45..1.98)
    parts.append(build_sculpted_bust_drapery(
        "bustb_draped_torso", z_bot=1.45, z_top=1.88, width_x=0.315, depth_y=0.158,
        diagonal=False, mat="statuary_marble"
    ))
    g_neck_els = [
        mb_capsule((-0.13, 0.014, 1.81), (0.0, 0.010, 1.90), 0.072),
        mb_capsule((0.13, 0.014, 1.81), (0.0, 0.010, 1.90), 0.072),
        mb_capsule((0.0, 0.010, 1.80), (0.005, 0.002, 1.99), 0.066),
    ]
    parts.append(metaball_to_mesh(
        "bustb_neck", g_neck_els, resolution=0.017, smooth_iters=4,
        target_tris=460, mat="statuary_marble"
    ))

    # Twin golden shoulder chiton pins
    for sx_p in (-0.195, 0.195):
        parts.append(add_uv_sphere(f"bustb_pin_{sx_p}", 0.020, 0.020, 0.014,
                                   loc=(sx_p, -0.048, 1.855), segs=10, rings=6, mat="gold_trim"))

    # Delicate Classical Greco-Roman Goddess Head — turned 12 deg around Z for lively museum realism!
    head_c = Vector((0.005, -0.008, 2.092))
    yaw_deg = 12.0
    roll_deg = -2.5
    pitch_deg = -2.0
    head_rot = Euler((math.radians(pitch_deg), math.radians(roll_deg), math.radians(yaw_deg)))

    head_subparts = [build_classical_head("bustb_head_core", (0, 0, 0), gender="female", mat="statuary_marble")]

    # Lush Parted Wavy Greco-Roman Hair sweeping over temples into prominent Classical Chignon Bun
    g_hair_els = [
        mb_ellipsoid((-0.088, -0.025, 0.082), 0.070, 0.118, 0.072, rot=(0.25, 0.25, 0.18)),
        mb_ellipsoid((0.088, -0.025, 0.082), 0.070, 0.118, 0.072, rot=(0.25, -0.25, -0.18)),
        mb_ellipsoid((-0.110, 0.034, 0.024), 0.056, 0.108, 0.078, rot=(-0.22, 0.0, -0.12)),
        mb_ellipsoid((0.110, 0.034, 0.024), 0.056, 0.108, 0.078, rot=(-0.22, 0.0, 0.12)),
        mb_ellipsoid((0.0, 0.038, 0.106), 0.116, 0.132, 0.082),
        # Prominent sculptural low Greco-Roman chignon bun at nape (+Y)
        mb_ellipsoid((0.0, 0.172, -0.008), 0.078, 0.070, 0.072),
        mb_ellipsoid((0.0, 0.205, -0.015), 0.056, 0.050, 0.052),
    ]
    head_subparts.append(metaball_to_mesh(
        "bustb_hair_mass", g_hair_els, resolution=0.017, smooth_iters=4,
        target_tris=680, mat="statuary_marble"
    ))

    # Flowing side hair waves swept gracefully back into chignon bun
    for side in (-1.0, 1.0):
        for w_i in range(4):
            z_off = 0.090 - w_i * 0.032
            wave_pts = [
                (side * 0.018, -0.120, 0.112 - w_i * 0.010, 0.018, 0.013),
                (side * 0.106, -0.062, z_off + 0.014, 0.024, 0.016),
                (side * 0.126, 0.042, z_off - 0.010, 0.026, 0.017),
                (side * 0.072, 0.148, -0.006 + (w_i - 1.5) * 0.015, 0.022, 0.015),
                (side * 0.018, 0.184, -0.012, 0.018, 0.013),
            ]
            head_subparts.append(add_elliptical_tube(f"bustb_wave_{side}_{w_i}", wave_pts, segs=6, mat="statuary_marble"))

    # Braided Coronet Hair Coil wrapping around the crown
    for strand in (0, 1):
        braid_pts = []
        n_br = 22
        for k in range(n_br + 1):
            u = k / float(n_br)
            ang = -math.pi + 2.0 * math.pi * u
            phase = u * 14.0 * math.pi + strand * math.pi
            r_x = 0.122 + 0.009 * math.sin(phase)
            r_y = 0.138 + 0.009 * math.sin(phase)
            z = 0.116 - 0.040 * math.cos(ang - math.pi) * 0.4 + 0.008 * math.cos(phase)
            braid_pts.append((r_x * math.sin(ang), -r_y * math.cos(ang) + 0.020, z, 0.016))
        head_subparts.append(add_tube(f"bustb_coronet_{strand}", braid_pts, segs=6, mat="statuary_marble"))

    bun_ring = add_torus_ring("bustb_bun_braid", 0.070, 0.016, major_segs=16, minor_segs=6,
                              loc=(0.0, 0.156, -0.008), rot=(math.radians(82), 0, 0), mat="statuary_marble")
    head_subparts.append(bun_ring)

    # Prominent Classical Marble Crescent Diadem (Stephane Tiara reaching exact z ≈ 2.30)
    bm_d = bmesh.new()
    n_d = 16
    diadem_front_bot, diadem_front_top = [], []
    diadem_back_bot, diadem_back_top = [], []
    for k in range(n_d + 1):
        u = (k / float(n_d)) * 2.0 - 1.0
        ang = u * 1.22
        arch = math.cos(u * math.pi * 0.5) ** 1.25
        h = 0.012 + 0.060 * arch
        r_out = 0.132
        r_in = 0.118
        z_base = 0.135 - 0.036 * (u * u)
        sx_a, cy_a = math.sin(ang), -math.cos(ang)
        diadem_front_bot.append(bm_d.verts.new((r_out * sx_a, r_out * cy_a + 0.006, z_base)))
        diadem_front_top.append(bm_d.verts.new((r_out * 1.03 * sx_a, r_out * 1.04 * cy_a + 0.002, z_base + h)))
        diadem_back_bot.append(bm_d.verts.new((r_in * sx_a, r_in * cy_a + 0.010, z_base)))
        diadem_back_top.append(bm_d.verts.new((r_in * 1.02 * sx_a, r_in * 1.02 * cy_a + 0.006, z_base + h)))
    for k in range(n_d):
        bm_d.faces.new((diadem_front_bot[k], diadem_front_bot[k + 1], diadem_front_top[k + 1], diadem_front_top[k]))
        bm_d.faces.new((diadem_back_bot[k + 1], diadem_back_bot[k], diadem_back_top[k], diadem_back_top[k + 1]))
        bm_d.faces.new((diadem_front_top[k], diadem_front_top[k + 1], diadem_back_top[k + 1], diadem_back_top[k]))
        bm_d.faces.new((diadem_back_bot[k], diadem_back_bot[k + 1], diadem_front_bot[k + 1], diadem_front_bot[k]))
    bm_d.faces.new((diadem_back_bot[0], diadem_front_bot[0], diadem_front_top[0], diadem_back_top[0]))
    bm_d.faces.new((diadem_front_bot[-1], diadem_back_bot[-1], diadem_back_top[-1], diadem_front_top[-1]))
    head_subparts.append(make_mesh_obj("bustb_diadem", bm_d, "statuary_marble", smooth_angle_deg=42.0))

    d_trim_pts = []
    for k in range(n_d + 1):
        u = (k / float(n_d)) * 2.0 - 1.0
        ang = u * 1.16
        arch = math.cos(u * math.pi * 0.5) ** 1.25
        h = 0.012 + 0.060 * arch
        z_base = 0.135 - 0.036 * (u * u)
        d_trim_pts.append((0.135 * math.sin(ang), -0.136 * math.cos(ang) + 0.003, z_base + h + 0.002, 0.0042))
    head_subparts.append(add_tube("bustb_diadem_gold", d_trim_pts, segs=6, mat="gold_trim"))

    full_head = join_parts(head_subparts, "bustb_full_head", uv_scale=1.2)
    full_head.rotation_euler = head_rot
    full_head.location = head_c
    parts.append(full_head)

    hero = join_parts(parts, "RomanBustGoddess", uv_scale=1.2)
    finalize_and_export(
        [hero], "roman_bust_b.glb", uv_scale=1.2, bake_ao=True,
        ao_distance=1.3, ao_lift=0.38, preview_name="roman_bust_b.png", preview_elev=16.0
    )


# ---------------------------------------------------------------------------
# 3. hot_air_balloon.glb — 24-Gore Pillowed Montgolfier Balloon & Artisanal Gondola
# ---------------------------------------------------------------------------

def _balloon_profile_r(t):
    """
    Classical Montgolfier/Tuscan teardrop radius R(t) for t in [0, 1] -> z in [2.6, 13.5].
    Throat at t=0: r=0.92m, max belly at t≈0.62 (z≈9.36m): r=4.70m, smooth dome crown at t=1: r=0.
    """
    if t <= 0.0:
        return 0.92
    if t >= 1.0:
        return 0.0
    if t < 0.62:
        u = t / 0.62
        return 0.92 + (4.70 - 0.92) * (0.22 * u + 0.78 * (0.5 - 0.5 * math.cos(u * math.pi)) ** 0.72)
    else:
        u = (t - 0.62) / 0.38
        return 4.70 * math.sqrt(max(0.0, 1.0 - (u ** 2.08)))


def _balloon_billow_env(t):
    """Tapers gore pillowing smoothly to 0 at throat ring (t=0) and crown parachute ring (t>=0.980)."""
    if t <= 0.0 or t >= 0.980:
        return 0.0
    u = t / 0.980
    return math.sin(u * math.pi) ** 0.52


def _balloon_gore_r(t, idx_ang, sub_per_gore=4):
    """Exact pillowed 24-gore radius at vertical parameter t and circumferential vertex idx_ang."""
    r_base = _balloon_profile_r(t)
    u_local = (idx_ang % sub_per_gore) / float(sub_per_gore)
    billow_env = _balloon_billow_env(t)
    return r_base * (1.0 + 0.034 * (math.sin(u_local * math.pi) ** 0.78) * billow_env)


def build_hot_air_balloon():
    reset_scene()
    parts = []

    z_throat = 2.60
    z_crown = 13.50
    env_h = z_crown - z_throat
    n_gores = 24
    sub_per_gore = 4  # 24 * 4 = 96 circumferential vertices around Z
    n_ang = n_gores * sub_per_gore

    # Ring specs: (t_base, chev_amp)
    # Concentrates rings smoothly over the spherical upper dome up to t=0.980 crown parachute valve
    # AND uses true geometric chevron rings at the equator so the Montgolfier chevron ribbon has
    # razor-sharp diagonal edges with ZERO quad stair-stepping!
    ring_specs = [
        (0.000, 0.000),  # 0: throat ring (z = 2.60, r = 0.92)
        (0.055, 0.000),  # 1
        (0.110, 0.000),  # 2
        (0.155, 0.000),  # 3: lower accent band bottom
        (0.180, 0.000),  # 4: lower accent band top
        (0.250, 0.000),  # 5
        (0.325, 0.000),  # 6
        (0.400, 0.000),  # 7
        (0.462, 0.000),  # 8: lower equator trim border bottom
        (0.484, 0.000),  # 9: lower equator trim border top (horizontal load-tape #2)
        (0.554, 0.038),  # 10: true diagonal Montgolfier chevron ribbon lower edge!
        (0.586, 0.038),  # 11: true diagonal Montgolfier chevron ribbon upper edge!
        (0.656, 0.000),  # 12: upper equator trim border bottom (horizontal load-tape #3)
        (0.678, 0.000),  # 13: upper equator trim border top
        (0.738, 0.000),  # 14
        (0.796, 0.000),  # 15
        (0.848, 0.000),  # 16
        (0.892, 0.000),  # 17
        (0.930, 0.000),  # 18
        (0.960, 0.000),  # 19
        (0.980, 0.000),  # 20: crown parachute valve ring (r ≈ 1.54m)
        (0.993, 0.000),  # 21: parachute valve dome inner ring (r ≈ 0.91m)
        (1.000, 0.000),  # 22: crown apex (z = 13.50, r = 0.0)
    ]
    n_rings = len(ring_specs) - 1

    # 1. 24-Gore 3D Pillowed Scalloped Teardrop Envelope (balloon_primary, balloon_secondary, balloon_accent)
    bm = bmesh.new()
    rings = []
    for k, (t_base, chev_amp) in enumerate(ring_specs):
        if k == n_rings:
            rings.append([bm.verts.new((0.0, 0.0, z_crown))])
            continue
        valve_dip = -0.038 if k == 21 else 0.0
        ring = []
        for i in range(n_ang):
            # 12-point symmetric chevron wave peaking at each 2-gore stripe boundary/center
            p8 = i % (2 * sub_per_gore)  # 0..7 across a 2-gore pair
            chev_w = 1.0 - abs(p8 - 4) / 2.0  # exact triangle wave in [-1, +1]
            t_cur = t_base + chev_amp * chev_w
            z = z_throat + env_h * t_cur
            a = 2.0 * math.pi * i / n_ang
            r = _balloon_gore_r(t_cur, i, sub_per_gore)
            ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z + valve_dip)))
        rings.append(ring)

    # Assign classic European Montgolfier pattern:
    # slot 0: balloon_primary, slot 1: balloon_secondary, slot 2: balloon_accent
    for k in range(n_rings):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(n_ang):
            ni = (i + 1) % n_ang
            gore = i // sub_per_gore
            pair_parity = (gore // 2) % 2  # alternating vertical gore pairs (12 bold 2-gore panels)
            if len(r1) == 1:
                f = bm.faces.new((r0[i], r0[ni], r1[0]))
            else:
                f = bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))

            if k >= 20:
                # Crown parachute valve cap in balloon_accent with alternating starburst center
                f.material_index = 2 if (k == 20 or gore % 2 == 0) else pair_parity
            elif k in (3, 8, 10, 12):
                # Lower accent band (3), equator framing borders (8, 12), and razor-crisp diagonal chevron ribbon (10)!
                f.material_index = 2
            elif k == 11:
                # Counter-changed heraldic chevron field above the diagonal gold chevron ribbon
                f.material_index = 1 - pair_parity
            else:
                # Classic alternating vertical gore pairs
                f.material_index = pair_parity
            f.smooth = True

    # Crease the 24 pinched meridian gore-seam valleys while keeping the 4 sub-panels smoothly pillowed
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    seam_verts = set()
    for ring in rings[:21]:
        for i in range(0, n_ang, sub_per_gore):
            seam_verts.add(ring[i])
    for e in bm.edges:
        if e.verts[0] in seam_verts and e.verts[1] in seam_verts:
            e.smooth = False
        else:
            e.smooth = True

    # Inner throat return lining so looking up into the envelope throat shows solid double-layered fabric
    throat_in = []
    for i in range(n_ang):
        a = 2.0 * math.pi * i / n_ang
        r_in = _balloon_gore_r(0.025, i, sub_per_gore) - 0.045
        throat_in.append(bm.verts.new((r_in * math.cos(a), r_in * math.sin(a), z_throat + 0.24)))
    for i in range(n_ang):
        ni = (i + 1) % n_ang
        f = bm.faces.new((rings[0][ni], rings[0][i], throat_in[i], throat_in[ni]))
        f.material_index = 2
        f.smooth = True

    env_mesh = bpy.data.meshes.new("BalloonEnvelope")
    bm.to_mesh(env_mesh)
    bm.free()
    env_obj = bpy.data.objects.new("BalloonEnvelope", env_mesh)
    link_obj(env_obj)
    env_obj.data.materials.append(get_material("balloon_primary"))
    env_obj.data.materials.append(get_material("balloon_secondary"))
    env_obj.data.materials.append(get_material("balloon_accent"))
    box_uv_project(env_obj, scale=0.35)
    parts.append(env_obj)

    # 2. 24 Raised 3D Vertical Load-Tape Ribs along all 24 gore seam valleys (balloon_accent)
    # Match exact ring_specs t-stations so every rib chord stays uniformly proud over the convex dome!
    bm_vt = bmesh.new()
    vt_t_steps = [tb for tb, _ in ring_specs[:21]]
    for g in range(n_gores):
        ang = 2.0 * math.pi * g / n_gores
        ca, sa = math.cos(ang), math.sin(ang)
        tx, ty = -sa, ca
        rib_rings = []
        for t in vt_t_steps:
            r_s = _balloon_profile_r(t)
            z_s = z_throat + env_h * t
            dt = 0.008
            t0 = max(0.0, t - dt)
            t1 = min(0.985, t + dt)
            dr = _balloon_profile_r(t1) - _balloon_profile_r(t0)
            dz = env_h * (t1 - t0)
            n_len = math.hypot(dz, -dr)
            nr_out = dz / max(1e-5, n_len)
            nz_out = -dr / max(1e-5, n_len)

            scale_w = 0.44 + 0.56 * (r_s / 4.70)
            hw_base = 0.024 * scale_w
            hw_top = 0.016 * scale_w
            rib_h = 0.016 + 0.011 * (r_s / 4.70)

            bx0, by0, bz0 = (r_s - 0.002) * ca, (r_s - 0.002) * sa, z_s
            ox = bx0 + nr_out * rib_h * ca
            oy = by0 + nr_out * rib_h * sa
            oz = bz0 + nz_out * rib_h

            v_lb = bm_vt.verts.new((bx0 - tx * hw_base, by0 - ty * hw_base, bz0))
            v_lt = bm_vt.verts.new((ox - tx * hw_top, oy - ty * hw_top, oz))
            v_rt = bm_vt.verts.new((ox + tx * hw_top, oy + ty * hw_top, oz))
            v_rb = bm_vt.verts.new((bx0 + tx * hw_base, by0 + ty * hw_base, bz0))
            rib_rings.append((v_lb, v_lt, v_rt, v_rb))

        for m in range(len(rib_rings) - 1):
            a0, a1 = rib_rings[m], rib_rings[m + 1]
            bm_vt.faces.new((a0[0], a0[1], a1[1], a1[0]))
            bm_vt.faces.new((a0[1], a0[2], a1[2], a1[1]))
            bm_vt.faces.new((a0[2], a0[3], a1[3], a1[2]))
        bm_vt.faces.new((rib_rings[0][3], rib_rings[0][2], rib_rings[0][1], rib_rings[0][0]))
        bm_vt.faces.new((rib_rings[-1][0], rib_rings[-1][1], rib_rings[-1][2], rib_rings[-1][3]))

    vtape_obj = make_mesh_obj("bal_vertical_load_tapes", bm_vt, "balloon_accent", smooth_angle_deg=36.0)
    box_uv_project(vtape_obj, scale=0.6)
    parts.append(vtape_obj)

    # 3. 3 Horizontal Circumferential Load-Tape Bands hugging the 24 pillowed gores!
    bm_ht = bmesh.new()
    for t_band, half_h, proud in [(0.168, 0.042, 0.018), (0.473, 0.052, 0.022), (0.667, 0.052, 0.022)]:
        dt_b = half_h / env_h
        t_lo = max(0.01, t_band - dt_b)
        t_hi = min(0.97, t_band + dt_b)
        z_lo = z_throat + env_h * t_lo
        z_hi = z_throat + env_h * t_hi
        band_rings = []
        for i in range(n_ang):
            a = 2.0 * math.pi * i / n_ang
            ca, sa = math.cos(a), math.sin(a)
            r_lo = _balloon_gore_r(t_lo, i, sub_per_gore)
            r_hi = _balloon_gore_r(t_hi, i, sub_per_gore)
            v_bi = bm_ht.verts.new(((r_lo - 0.005) * ca, (r_lo - 0.005) * sa, z_lo))
            v_bo = bm_ht.verts.new(((r_lo + proud) * ca, (r_lo + proud) * sa, z_lo + 0.008))
            v_to = bm_ht.verts.new(((r_hi + proud) * ca, (r_hi + proud) * sa, z_hi - 0.008))
            v_ti = bm_ht.verts.new(((r_hi - 0.005) * ca, (r_hi - 0.005) * sa, z_hi))
            band_rings.append((v_bi, v_bo, v_to, v_ti))
        for i in range(n_ang):
            ni = (i + 1) % n_ang
            c0, c1 = band_rings[i], band_rings[ni]
            bm_ht.faces.new((c0[0], c1[0], c1[1], c0[1]))
            bm_ht.faces.new((c0[1], c1[1], c1[2], c0[2]))
            bm_ht.faces.new((c0[2], c1[2], c1[3], c0[3]))

    htape_obj = make_mesh_obj("bal_horiz_load_tapes", bm_ht, "balloon_accent", smooth_angle_deg=38.0)
    box_uv_project(htape_obj, scale=0.6)
    parts.append(htape_obj)

    # Crown Parachute Valve Load Ring + Center Hub & Throat Load Ring
    r_crown_ring = _balloon_profile_r(0.980)
    z_crown_ring = z_throat + env_h * 0.980
    crown_ring_obj = add_torus_ring("bal_crown_ring", r_crown_ring + 0.012, 0.028,
                                    major_segs=32, minor_segs=5,
                                    loc=(0, 0, z_crown_ring), mat="gold_trim")
    box_uv_project(crown_ring_obj, scale=1.0)
    parts.append(crown_ring_obj)

    crown_prof = [(0.30, 13.45), (0.34, 13.48), (0.18, 13.51), (0.07, 13.54), (0.0, 13.55)]
    crown_cap_obj = add_lathe("bal_crown_cap", crown_prof, segs=16, mat="gold_trim")
    box_uv_project(crown_cap_obj, scale=1.2)
    parts.append(crown_cap_obj)

    throat_ring_obj = add_torus_ring("bal_throat_ring", 0.925, 0.028, major_segs=32, minor_segs=5,
                                     loc=(0, 0, z_throat), mat="antique_bronze")
    box_uv_project(throat_ring_obj, scale=1.2)
    parts.append(throat_ring_obj)

    # 4. Scalloped Fabric Throat Skirt / Heat-Shield Nomex Collar above Burner Frame
    bm_sk = bmesh.new()
    sk_v_steps = [
        (0.00, 0.920, 0.000),  # top at z_throat = 2.60
        (0.55, 0.850, 0.030),  # mid Nomex heat-shield flare
        (1.00, 0.795, 0.072),  # scalloped 24-arch lower leather-bound hem around z ≈ 2.24..2.31
    ]
    sk_out_rings, sk_in_rings = [], []
    sk_drop = 0.36
    sk_thick = 0.016
    for v_frac, r_sk, arch_amp in sk_v_steps:
        ro_ring, ri_ring = [], []
        for i in range(n_ang):
            a = 2.0 * math.pi * i / n_ang
            u_loc = (i % sub_per_gore) / float(sub_per_gore)
            scallop_lift = arch_amp * (math.sin(u_loc * math.pi) ** 0.82)
            r_cur = r_sk + 0.014 * math.sin(u_loc * math.pi) * v_frac
            z_cur = z_throat - sk_drop * v_frac + scallop_lift
            ca, sa = math.cos(a), math.sin(a)
            ro_ring.append(bm_sk.verts.new((r_cur * ca, r_cur * sa, z_cur)))
            ri_ring.append(bm_sk.verts.new(((r_cur - sk_thick) * ca, (r_cur - sk_thick) * sa, z_cur)))
        sk_out_rings.append(ro_ring)
        sk_in_rings.append(ri_ring)

    for m in range(len(sk_v_steps) - 1):
        mat_idx = 1 if m == len(sk_v_steps) - 2 else 0  # slot 0: balloon_accent, slot 1: oak_dark leather hem
        for i in range(n_ang):
            ni = (i + 1) % n_ang
            fo = bm_sk.faces.new((sk_out_rings[m][ni], sk_out_rings[m][i],
                                  sk_out_rings[m + 1][i], sk_out_rings[m + 1][ni]))
            fi = bm_sk.faces.new((sk_in_rings[m][i], sk_in_rings[m][ni],
                                  sk_in_rings[m + 1][ni], sk_in_rings[m + 1][i]))
            fo.material_index = mat_idx
            fi.material_index = mat_idx
    for i in range(n_ang):
        ni = (i + 1) % n_ang
        f_top = bm_sk.faces.new((sk_out_rings[0][i], sk_out_rings[0][ni],
                                 sk_in_rings[0][ni], sk_in_rings[0][i]))
        f_bot = bm_sk.faces.new((sk_out_rings[-1][ni], sk_out_rings[-1][i],
                                 sk_in_rings[-1][i], sk_in_rings[-1][ni]))
        f_top.material_index = 0
        f_bot.material_index = 1

    skirt_obj = make_mesh_obj("bal_nomex_throat_skirt", bm_sk, "balloon_accent", smooth_angle_deg=42.0)
    skirt_obj.data.materials.append(get_material("oak_dark"))
    box_uv_project(skirt_obj, scale=0.9)
    parts.append(skirt_obj)

    # 5. Artisanal Woven Wicker Passenger Gondola, Rolled Braided Bolster, Leather Trim & 4 Sandbags
    bw_bot, bd_bot = 0.72, 0.61
    bw_top, bd_top = 0.81, 0.70
    bh = 1.10
    wall_t = 0.058

    def _rounded_rect_pts(hx, hy, r_c, per_corner=2):
        pts = []
        corners = [
            (hx - r_c, hy - r_c, 0.0),
            (-hx + r_c, hy - r_c, math.pi * 0.5),
            (-hx + r_c, -hy + r_c, math.pi),
            (hx - r_c, -hy + r_c, math.pi * 1.5),
        ]
        for cx, cy, a0 in corners:
            for k in range(per_corner + 1):
                a = a0 + (math.pi * 0.5) * k / per_corner
                pts.append((cx + r_c * math.cos(a), cy + r_c * math.sin(a)))
        return pts

    bm_b = bmesh.new()
    b_layers = 7
    out_rings, in_rings = [], []
    for k in range(b_layers + 1):
        u = k / float(b_layers)
        z = 0.045 + (bh - 0.045) * u
        flare = u + 0.04 * math.sin(u * math.pi)
        hx = bw_bot * (1.0 - flare) + bw_top * flare
        hy = bd_bot * (1.0 - flare) + bd_top * flare
        rc = 0.14 + 0.025 * u
        rib = 0.015 * math.sin(u * math.pi * 7.0)
        o_pts = _rounded_rect_pts(hx + rib, hy + rib, rc, per_corner=2)
        i_pts = _rounded_rect_pts(hx - wall_t, hy - wall_t, max(0.06, rc - wall_t), per_corner=2)
        out_rings.append([bm_b.verts.new((px, py, z)) for px, py in o_pts])
        in_rings.append([bm_b.verts.new((px, py, max(0.095, z))) for px, py in i_pts])

    np_b = len(out_rings[0])
    for k in range(b_layers):
        for i in range(np_b):
            ni = (i + 1) % np_b
            bm_b.faces.new((out_rings[k][i], out_rings[k][ni], out_rings[k + 1][ni], out_rings[k + 1][i]))
            bm_b.faces.new((in_rings[k][ni], in_rings[k][i], in_rings[k + 1][i], in_rings[k + 1][ni]))
    for i in range(np_b):
        ni = (i + 1) % np_b
        bm_b.faces.new((out_rings[-1][i], out_rings[-1][ni], in_rings[-1][ni], in_rings[-1][i]))
    bm_b.faces.new(list(reversed(out_rings[0])))
    bm_b.faces.new(in_rings[0])
    basket_obj = make_mesh_obj("bal_basket", bm_b, "wicker_basket", smooth_angle_deg=42.0)
    box_uv_project(basket_obj, scale=1.25)
    parts.append(basket_obj)

    # 3 Raised Woven Wicker Horizontal Wale Rib Bands + Rolled Braided Wicker Under-Rim Bolster ("wicker_basket")
    for wi, (u_wale, r_tube) in enumerate([(0.18, 0.020), (0.52, 0.022), (0.83, 0.020), (0.985, 0.038)]):
        z_w = 0.045 + (bh - 0.045) * u_wale
        hx_w = bw_bot * (1.0 - u_wale) + bw_top * u_wale + 0.012
        hy_w = bd_bot * (1.0 - u_wale) + bd_top * u_wale + 0.012
        w_pts_2d = _rounded_rect_pts(hx_w, hy_w, 0.155, per_corner=2)
        w_pts_3d = [(px, py, z_w, r_tube) for px, py in w_pts_2d] + [(w_pts_2d[0][0], w_pts_2d[0][1], z_w, r_tube)]
        parts.append(add_tube(f"bal_wicker_wale_{wi}", w_pts_3d, segs=5, mat="wicker_basket", cap=False))

    # Dark Leather ("oak_dark") Padded Suede Top Rail crowning the braided wicker bolster at z = 1.148
    rim_pts_2d = _rounded_rect_pts(bw_top - 0.005, bd_top - 0.005, 0.16, per_corner=2)
    rim_pts_3d = [(px, py, 1.148, 0.050) for px, py in rim_pts_2d] + [(rim_pts_2d[0][0], rim_pts_2d[0][1], 1.148, 0.050)]
    parts.append(add_tube("bal_leather_top_rail", rim_pts_3d, segs=6, mat="oak_dark", cap=False))

    # Leather Base Scuff Guard Trim wrapping lower perimeter + 3 Oak Hardwood Runner Skids at z = 0.000
    base_pts_2d = _rounded_rect_pts(bw_bot + 0.010, bd_bot + 0.010, 0.145, per_corner=2)
    base_pts_3d = [(px, py, 0.068, 0.024) for px, py in base_pts_2d] + [(base_pts_2d[0][0], base_pts_2d[0][1], 0.068, 0.024)]
    parts.append(add_tube("bal_leather_base_trim", base_pts_3d, segs=5, mat="oak_dark", cap=False))

    for sx_s in (-0.52, 0.0, 0.52):
        skid = add_box(f"bal_skid_{sx_s}", (0.095, 1.26, 0.045),
                       loc=(sx_s, 0.0, 0.0225), mat="oak_dark", bevel=0.008)
        box_uv_project(skid, scale=1.2)
        parts.append(skid)

    # 4 Stitched Dark Leather Corner Reinforcement Bumpers + Brass Buckles + Side Woven Cane Grab-Handles
    for sx_c in (-1, 1):
        for sy_c in (-1, 1):
            ang_c = math.atan2(sy_c * 1.0, sx_c * 1.0)
            for off_a in (-0.16, 0.16):
                ca_b = math.cos(ang_c + off_a)
                sa_b = math.sin(ang_c + off_a)
                p_b0 = (sx_c * (bw_bot - 0.14) + 0.155 * ca_b, sy_c * (bd_bot - 0.14) + 0.155 * sa_b, 0.06, 0.032)
                p_b1 = (sx_c * (bw_top - 0.16) + 0.175 * ca_b, sy_c * (bd_top - 0.16) + 0.175 * sa_b, 1.11, 0.034)
                parts.append(add_tube(f"bal_bumper_{sx_c}_{sy_c}_{off_a:+.2f}", [p_b0, p_b1], segs=5, mat="oak_dark"))
            buckle = add_box(f"bal_buckle_{sx_c}_{sy_c}", (0.068, 0.068, 0.062),
                             loc=(sx_c * (bw_top - 0.045), sy_c * (bd_top - 0.045), 0.96),
                             rot=(0, 0, ang_c), mat="antique_bronze", bevel=0.009)
            box_uv_project(buckle, scale=1.8)
            parts.append(buckle)

    for sy_h in (-1, 1):
        hy_h = sy_h * (bd_bot * 0.35 + bd_top * 0.65 + 0.02)
        h_pts = [
            (-0.14, hy_h, 0.74, 0.015),
            (-0.09, hy_h + sy_h * 0.045, 0.72, 0.016),
            ( 0.09, hy_h + sy_h * 0.045, 0.72, 0.016),
            ( 0.14, hy_h, 0.74, 0.015),
        ]
        parts.append(add_tube(f"bal_grab_handle_{sy_h}", h_pts, segs=5, mat="wicker_basket"))

    # 4 Classic Canvas Ballast Sandbags ("sail_linen" pouches with tied necks, hemp cord & leather straps)
    bag_specs = [
        (-0.855, -0.30, -1.0,  0.0),
        (-0.855,  0.30, -1.0,  0.0),
        ( 0.855, -0.30,  1.0,  0.0),
        ( 0.855,  0.30,  1.0,  0.0),
    ]
    for bi, (bx, by, nx_d, ny_d) in enumerate(bag_specs):
        rx_rim = bx - nx_d * 0.055
        ry_rim = by - ny_d * 0.055
        strap_pts = [
            (rx_rim - nx_d * 0.03, ry_rim, 1.155, 0.013),
            (rx_rim + nx_d * 0.03, ry_rim, 1.185, 0.013),
            (bx, by, 1.08, 0.012),
            (bx, by, 0.89, 0.011),
        ]
        parts.append(add_tube(f"bal_bag_strap_{bi}", strap_pts, segs=5, mat="oak_dark"))
        hook_ring = add_torus_ring(f"bal_bag_hook_{bi}", 0.024, 0.006, major_segs=8, minor_segs=4,
                                   loc=(bx, by, 0.96), rot=(math.radians(90), 0, 0), mat="antique_bronze")
        box_uv_project(hook_ring, scale=2.0)
        parts.append(hook_ring)

        bag_prof = [
            (0.000, 0.49),
            (0.088, 0.51),
            (0.132, 0.60),
            (0.126, 0.72),
            (0.082, 0.82),
            (0.038, 0.88),
            (0.064, 0.94),
            (0.045, 0.96),
            (0.000, 0.92),
        ]
        bag_obj = add_lathe(f"bal_sandbag_{bi}", bag_prof, segs=11, mat="sail_linen", smooth_deg=180.0)
        bm_sb = bmesh.new()
        bm_sb.from_mesh(bag_obj.data)
        for v in bm_sb.verts:
            ang_v = math.atan2(v.co.y, v.co.x)
            pleat_w = max(0.0, 1.0 - abs(v.co.z - 0.88) / 0.14)
            scale_xy = 1.0 + 0.085 * math.sin(ang_v * 5.0) * pleat_w
            v.co.x = v.co.x * scale_xy * 0.92
            v.co.y = v.co.y * scale_xy * 1.05
        bmesh.ops.recalc_face_normals(bm_sb, faces=bm_sb.faces[:])
        bm_sb.to_mesh(bag_obj.data)
        bm_sb.free()
        apply_smooth_by_angle(bag_obj, 180.0)
        bag_obj.location = (bx, by, 0.0)
        box_uv_project(bag_obj, scale=1.5)
        parts.append(bag_obj)

        tie_obj = add_torus_ring(f"bal_bag_tie_{bi}", 0.042, 0.011, major_segs=10, minor_segs=4,
                                 loc=(bx, by, 0.88), mat="wicker_basket")
        box_uv_project(tie_obj, scale=2.0)
        parts.append(tie_obj)

    # 6. 4 Strapped Interior Fuel Cylinders, 8-Point Burner Load Ring, Twin Brass Burners & 16 Suspension Cables
    b_corners = [(-0.71, -0.60), (0.71, -0.60), (0.71, 0.60), (-0.71, 0.60)]
    f_corners = [(-0.44, -0.38), (0.44, -0.38), (0.44, 0.38), (-0.44, 0.38)]
    z_frame = 2.08

    for i, ((bx, by), (fx, fy)) in enumerate(zip(b_corners, f_corners)):
        sx_i = 1.0 if bx > 0 else -1.0
        sy_i = 1.0 if by > 0 else -1.0
        mx_p = bx * 0.56 + fx * 0.44
        my_p = by * 0.56 + fy * 0.44
        mz_p = 1.13 * 0.56 + z_frame * 0.44
        parts.append(add_tube(f"bal_post_sleeve_{i}", [(bx, by, 1.13, 0.032), (mx_p, my_p, mz_p, 0.029)],
                              segs=6, mat="oak_dark"))
        parts.append(add_tube(f"bal_post_top_{i}", [(mx_p, my_p, mz_p, 0.023), (fx, fy, z_frame, 0.021)],
                              segs=6, mat="wrought_iron"))
        parts.append(add_tube(f"bal_post_brace_{i}",
                              [(bx - sx_i * 0.16, by, 1.14, 0.013), ((bx + mx_p) * 0.5, (by + my_p) * 0.5, 1.36, 0.012)],
                              segs=5, mat="wrought_iron"))

        tx_c, ty_c = bx * 0.69, by * 0.65
        tank_prof = [
            (0.000, 0.10), (0.122, 0.10), (0.125, 0.14), (0.125, 0.78),
            (0.112, 0.85), (0.065, 0.89), (0.036, 0.90), (0.036, 0.95), (0.000, 0.95),
        ]
        tank_obj = add_lathe(f"bal_fuel_tank_{i}", tank_prof, segs=10, loc=(tx_c, ty_c, 0.0),
                             mat="antique_bronze", smooth_deg=55.0)
        box_uv_project(tank_obj, scale=1.4)
        parts.append(tank_obj)

        collar_obj = add_cylinder(f"bal_tank_guard_{i}", 0.072, 0.072, 0.09, segs=8,
                                  loc=(tx_c, ty_c, 0.92), mat="gold_trim", cap=False)
        box_uv_project(collar_obj, scale=1.8)
        parts.append(collar_obj)

        for sz_t in (0.38, 0.68):
            s_ring = add_torus_ring(f"bal_tank_strap_{i}_{sz_t}", 0.130, 0.013, major_segs=10, minor_segs=4,
                                    loc=(tx_c + sx_i * 0.012, ty_c + sy_i * 0.012, sz_t), mat="oak_dark")
            box_uv_project(s_ring, scale=1.8)
            parts.append(s_ring)

        hose_pts = [
            (tx_c, ty_c, 0.93, 0.010),
            (bx * 0.88, by * 0.88, 1.15, 0.010),
            (fx * 0.92, fy * 0.92, z_frame - 0.03, 0.009),
            (sx_i * 0.17, 0.0, z_frame + 0.01, 0.009),
        ]
        parts.append(add_tube(f"bal_fuel_hose_{i}", hose_pts, segs=4, mat="wrought_iron"))

    # 8-Point Octagonal Load Ring & Gimbal Burner Frame at z = 2.08
    load_pts_8 = [
        (-0.44, -0.38), (0.00, -0.44), (0.44, -0.38), (0.48, 0.00),
        (0.44,  0.38), (0.00,  0.44), (-0.44, 0.38), (-0.48, 0.00),
    ]
    for i in range(8):
        p0 = load_pts_8[i]
        p1 = load_pts_8[(i + 1) % 8]
        parts.append(add_tube(f"bal_loadring_seg_{i}",
                              [(p0[0], p0[1], z_frame, 0.020), (p1[0], p1[1], z_frame, 0.020)],
                              segs=5, mat="wrought_iron"))

    parts.append(add_tube("bal_bcross_x", [(-0.48, 0.0, z_frame, 0.018), (0.48, 0.0, z_frame, 0.018)],
                          segs=5, mat="wrought_iron"))
    parts.append(add_tube("bal_bcross_y1", [(-0.29, -0.41, z_frame, 0.014), (-0.29, 0.41, z_frame, 0.014)],
                          segs=5, mat="wrought_iron"))
    parts.append(add_tube("bal_bcross_y2", [(0.29, -0.41, z_frame, 0.014), (0.29, 0.41, z_frame, 0.014)],
                          segs=5, mat="wrought_iron"))

    # Detailed Twin Brass Burner Cans ("antique_bronze") + Vaporizer Coils & Pressure Gauges ("gold_trim")
    for bi_c, bx_b in enumerate((-0.165, 0.165)):
        can_prof = [
            (0.085, z_frame - 0.03),
            (0.112, z_frame + 0.01),
            (0.116, z_frame + 0.15),
            (0.132, z_frame + 0.22),
            (0.120, z_frame + 0.22),
            (0.104, z_frame + 0.03),
            (0.000, z_frame + 0.02),
        ]
        can_obj = add_lathe(f"bal_burner_can_{bi_c}", can_prof, segs=12, loc=(bx_b, 0.0, 0.0),
                            mat="antique_bronze", smooth_deg=48.0)
        box_uv_project(can_obj, scale=1.8)
        parts.append(can_obj)

        for cz_off, cr in [(0.17, 0.128), (0.205, 0.134), (0.24, 0.136)]:
            coil = add_torus_ring(f"bal_coil_{bi_c}_{cz_off:.3f}", cr, 0.013, major_segs=10, minor_segs=4,
                                  loc=(bx_b, 0.0, z_frame + cz_off), mat="gold_trim")
            box_uv_project(coil, scale=2.0)
            parts.append(coil)

        valve_blk = add_box(f"bal_valve_blk_{bi_c}", (0.075, 0.085, 0.055),
                            loc=(bx_b, -0.095, z_frame - 0.045), mat="antique_bronze", bevel=0.006)
        gauge_dial = add_cylinder(f"bal_gauge_{bi_c}", 0.034, 0.034, 0.022, segs=10,
                                  loc=(bx_b, -0.145, z_frame - 0.052),
                                  rot=(math.radians(65), 0.0, 0.0), mat="gold_trim")
        gauge_face = add_cylinder(f"bal_gauge_face_{bi_c}", 0.025, 0.025, 0.006, segs=10,
                                  loc=(bx_b, -0.155, z_frame - 0.057),
                                  rot=(math.radians(65), 0.0, 0.0), mat="sail_linen")
        riser_pts = [
            (bx_b + 0.03, -0.08, z_frame - 0.03, 0.008),
            (bx_b + 0.125, -0.05, z_frame + 0.08, 0.008),
            (bx_b + 0.132,  0.00, z_frame + 0.21, 0.008),
        ]
        parts.append(add_tube(f"bal_riser_{bi_c}", riser_pts, segs=4, mat="gold_trim"))
        box_uv_project(valve_blk, scale=2.0)
        box_uv_project(gauge_dial, scale=2.2)
        box_uv_project(gauge_face, scale=2.2)
        parts.extend([valve_blk, gauge_dial, gauge_face])

    # 16 Taut Rigging Suspension Cables fanning cleanly from the 8-point load ring to the 24-gore throat ring!
    # Map the 16 cables onto symmetric gore-seam carabiners around the 24-gore throat ring
    for ci in range(16):
        ang_c = 2.0 * math.pi * (ci + 0.5) / 16.0
        # Snap smoothly toward nearest of the 24 gore seams for authentic load-tape carabiner attachment
        nearest_gore = round((ang_c / (2.0 * math.pi)) * n_gores) % n_gores
        ang_gore = 2.0 * math.pi * nearest_gore / n_gores
        ang_att = 0.65 * ang_gore + 0.35 * ang_c
        tx = 0.922 * math.cos(ang_att)
        ty = 0.922 * math.sin(ang_att)
        lp = min(load_pts_8, key=lambda p: (p[0] - tx) ** 2 + (p[1] - ty) ** 2)
        parts.append(add_tube(
            f"bal_susp_cable_{ci:02d}",
            [(lp[0], lp[1], z_frame + 0.01, 0.0095), (tx, ty, z_throat + 0.01, 0.0085)],
            segs=5, mat="wrought_iron",
        ))

    balloon_main = join_parts(parts, "HotAirBalloon", uv_scale=0.35)

    # 7. Separate Object `BurnerFlame` positioned at (0, 0, 2.35) for Three.js pulsing glow/scale!
    flame_prof = [
        (0.0, -0.18),
        (0.14, -0.10),
        (0.26, 0.04),
        (0.27, 0.18),
        (0.21, 0.38),
        (0.12, 0.60),
        (0.04, 0.78),
        (0.0, 0.90),
    ]
    flame = add_lathe("BurnerFlame", flame_prof, segs=12, mat="burner_flame", smooth_deg=180.0)
    bm_f = bmesh.new()
    bm_f.from_mesh(flame.data)
    for v in bm_f.verts:
        if v.co.z > 0.0:
            a = math.atan2(v.co.y, v.co.x)
            wob = 1.0 + 0.14 * math.sin(a * 3.0 + v.co.z * 5.0)
            v.co.x *= wob
            v.co.y *= wob
    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces[:])
    bm_f.to_mesh(flame.data)
    bm_f.free()
    apply_smooth_by_angle(flame, 180.0)
    box_uv_project(flame, scale=1.0)
    flame.location = (0.0, 0.0, 2.35)

    finalize_and_export(
        [balloon_main, flame], "hot_air_balloon.glb", uv_scale=0.35, bake_ao=True,
        ao_distance=4.5, ao_lift=0.56, preview_name="hot_air_balloon.png", preview_elev=14.0
    )


# ---------------------------------------------------------------------------
# 4. white_horse.glb — 4-Leg Articulated Walking/Grazing White Lipizzaner Horse
# ---------------------------------------------------------------------------

def _build_anatomical_equine_leg(pivot_name, side_x, is_hind=False, stride_y=0.0):
    """
    Articulated sculpted equine leg & flared hoof (18-segment custom cross-section BMesh loft)
    built in neutral vertical rest pose (stride_y = 0.0) with a closed/domed "horse_white"
    shoulder/hip ball-joint socket cap centered on its anatomical joint pivot:
      - Closed rounded ball-joint dome up to z ≈ 1.072 (front) / z ≈ 1.104 (hind) so ±0.28 rad
        X-axis stride swing NEVER exposes a gap, seam, or open mesh rim!
      - Seamless upper forearm (front) / muscular gaskin & pinched Achilles cord (hind)
      - Flat-shielded bony carpus (`knee`, front) or backward-jutting calcaneus (`hock` point, hind!)
      - Slender laterally-compressed cannon bone with carved lateral/medial flexor tendon grooves
      - Rounded fetlock joint + subtle rear ergot tuft
      - 45-deg forward-sloped pastern widening into oblique coronet band
      - Asymmetrical flared `"horse_hoof"` hoof resting flat at Z = 0.000 at rotX = 0
    """
    # Station tuple: (cy, cz, rx, ry, groove_depth, rear_point, front_flat, x_shift)
    if not is_hind:
        y0 = -0.455
        bx = side_x * 0.150
        pivot_vec = Vector((bx, y0, 0.98))
        apex_z = 1.074
        stations = [
            (y0 + stride_y * 0.01, 1.060, 0.038, 0.050, 0.0000, 0.000, 0.00, -0.005),  # closed shoulder ball-joint dome ring 1
            (y0 + stride_y * 0.02, 1.035, 0.064, 0.085, 0.0000, 0.000, 0.00, -0.003),  # closed shoulder ball-joint dome ring 2
            (y0 + stride_y * 0.04, 1.000, 0.075, 0.101, 0.0000, 0.004, 0.00, -0.001),  # shoulder ball-joint upper equator
            (y0 + stride_y * 0.08, 0.955, 0.077, 0.105, 0.0000, 0.012, 0.00,  0.000),  # shoulder ball-joint lower equator
            (y0 + stride_y * 0.12, 0.910, 0.076, 0.106, 0.0000, 0.022, 0.00,  0.000),  # upper forearm & olecranon elbow prominence
            (y0 + stride_y * 0.24, 0.780, 0.065, 0.088, 0.0010, 0.008, 0.00,  0.000),  # muscular antebrachium belly
            (y0 + stride_y * 0.38, 0.620, 0.044, 0.056, 0.0025, 0.002, 0.06,  0.000),  # crisp lower forearm taper above carpus
            (y0 - 0.011 + stride_y * 0.48, 0.520, 0.050, 0.061, 0.0010, 0.014, 0.30, 0.000),  # distinct sculpted carpus (flat-front knee + pisiform!)
            (y0 + 0.005 + stride_y * 0.58, 0.440, 0.030, 0.043, 0.0070, 0.004, 0.04, 0.000),  # upper cannon & sub-carpal check groove
            (y0 + 0.008 + stride_y * 0.70, 0.330, 0.026, 0.041, 0.0085, 0.004, 0.00, 0.000),  # slender tendon-grooved cannon bone
            (y0 + 0.010 + stride_y * 0.82, 0.235, 0.027, 0.041, 0.0075, 0.004, 0.00, 0.000),  # lower cannon necking above fetlock
            (y0 + 0.014 + stride_y * 0.90, 0.178, 0.043, 0.054, 0.0015, 0.019, 0.08, 0.000),  # distinct rounded fetlock joint + rear ergot!
            (y0 - 0.028 + stride_y * 0.96, 0.122, 0.030, 0.036, 0.0010, 0.000, 0.00, 0.000),  # 45-deg sloped pastern mid
            (y0 - 0.064 + stride_y * 1.00, 0.074, 0.040, 0.045, 0.0000, 0.000, 0.04, 0.000),  # flared coronet band above horse_hoof
        ]
        hoof_cy = y0 - 0.076 + stride_y * 1.00
    else:
        y0 = 0.585
        bx = side_x * 0.149
        pivot_vec = Vector((bx, y0, 1.00))
        apex_z = 1.106
        stations = [
            (y0 + stride_y * 0.01, 1.090, 0.044, 0.062, 0.0000, 0.000, 0.00, -0.005),  # closed hip/stifle ball-joint dome ring 1
            (y0 + stride_y * 0.02, 1.062, 0.072, 0.100, 0.0000, 0.000, 0.00, -0.003),  # closed hip/stifle ball-joint dome ring 2
            (y0 + stride_y * 0.04, 1.022, 0.084, 0.116, 0.0000, 0.002, 0.00, -0.001),  # hip/stifle ball-joint upper equator
            (y0 + 0.005 + stride_y * 0.09, 0.972, 0.086, 0.120, 0.0000, 0.005, 0.00,  0.000), # hip/stifle ball-joint lower equator
            (y0 + 0.010 + stride_y * 0.14, 0.920, 0.085, 0.120, 0.0000, 0.008, 0.00,  0.000), # muscular upper gaskin
            (y0 + 0.035 + stride_y * 0.28, 0.770, 0.067, 0.095, 0.0015, 0.010, 0.00, 0.000),  # mid gaskin belly
            (y0 + 0.068 + stride_y * 0.42, 0.650, 0.037, 0.062, 0.0080, 0.010, 0.00, 0.000),  # pinched Achilles tendon hollow above hock!
            (y0 + 0.112 + stride_y * 0.52, 0.568, 0.047, 0.076, 0.0035, 0.044, 0.10, 0.000),  # prominent sculpted rear calcaneus HOCK POINT!
            (y0 + 0.082 + stride_y * 0.62, 0.470, 0.032, 0.048, 0.0070, 0.008, 0.04, 0.000),  # base of tarsus into hind cannon
            (y0 + 0.068 + stride_y * 0.74, 0.340, 0.027, 0.043, 0.0085, 0.005, 0.00, 0.000),  # slender tendon-grooved hind cannon
            (y0 + 0.058 + stride_y * 0.84, 0.235, 0.028, 0.042, 0.0075, 0.004, 0.00, 0.000),  # lower hind cannon
            (y0 + 0.058 + stride_y * 0.92, 0.178, 0.044, 0.055, 0.0015, 0.019, 0.08, 0.000),  # distinct rounded hind fetlock + ergot!
            (y0 + 0.016 + stride_y * 0.97, 0.122, 0.031, 0.037, 0.0010, 0.000, 0.00, 0.000),  # 45-deg sloped pastern
            (y0 - 0.020 + stride_y * 1.00, 0.074, 0.041, 0.046, 0.0000, 0.000, 0.04, 0.000),  # flared coronet band above horse_hoof
        ]
        hoof_cy = y0 - 0.032 + stride_y * 1.00

    segs = 18
    bm = bmesh.new()
    apex_v = bm.verts.new((bx - side_x * 0.005, y0, apex_z))
    rings = []
    for cy, cz, rx, ry, grv, rpt, fflat, xsh in stations:
        cx = bx + side_x * xsh
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            sa = math.sin(a)        # lateral X (-1..+1)
            ca = -math.cos(a)       # +1 = anterior (-Y), -1 = posterior (+Y)
            cur_rx = rx
            cur_ry = ry
            # 1. Lateral & medial flexor tendon grooves separating cannon bone from rear flexor tendon
            if grv > 0.0:
                lat_mask = abs(sa) ** 1.8
                tendon_band = math.exp(-((ca + 0.16) / 0.30) ** 2)
                cur_rx -= grv * lat_mask * tendon_band
            # 2. Anterior flat bony knee / fetlock shield
            if fflat > 0.0 and ca > 0.25:
                cur_ry *= (1.0 - fflat * 0.32 * ((ca - 0.25) / 0.75) ** 1.4)
            # 3. Posterior calcaneus hock point / ergot / olecranon prominence (+Y)
            extra_y = 0.0
            if rpt > 0.0 and ca < -0.25:
                rear_t = (-ca - 0.25) / 0.75
                extra_y = rpt * (rear_t ** 1.7) * (1.0 - 0.45 * abs(sa))

            vx = cx + sa * cur_rx
            vy = cy - ca * cur_ry + extra_y
            # Oblique coronet slope on bottom ring (higher in front, slightly lower at heel)
            vz = cz - (0.010 * max(0.0, -ca) if cz < 0.08 else 0.0)
            ring.append(bm.verts.new((vx, vy, vz)))
        rings.append(ring)

    # Watertight dome cap at top of shoulder/hip ball-joint socket
    for s in range(segs):
        ns = (s + 1) % segs
        bm.faces.new((apex_v, rings[0][ns], rings[0][s]))

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for s in range(segs):
            ns = (s + 1) % segs
            bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
    bm.faces.new(rings[-1])
    leg_obj = make_mesh_obj(pivot_name + "_leg", bm, "horse_white", smooth_angle_deg=180.0)
    box_uv_project(leg_obj, scale=1.15)

    # Sculpted asymmetrical flared equine hoof ("horse_hoof") resting cleanly on Z = 0.000
    bm_h = bmesh.new()
    h_segs = 16
    # 4 hoof wall profiles from flat ground sole (z=0.0) up to oblique coronet rim (z=0.080)
    hoof_layers = [
        # (z_front, z_heel, rx, ry_toe, ry_heel, y_shift)
        (0.000, 0.000, 0.056, 0.070, 0.048, -0.012),
        (0.022, 0.018, 0.054, 0.064, 0.047, -0.008),
        (0.054, 0.043, 0.046, 0.052, 0.045,  0.003),
        (0.080, 0.064, 0.040, 0.044, 0.043,  0.012),
    ]
    h_rings = []
    for zf, zh, hrx, ryt, ryh, ysh in hoof_layers:
        hr = []
        for s in range(h_segs):
            a = 2.0 * math.pi * s / h_segs
            sa = math.sin(a)
            ca = -math.cos(a)  # +1 = toe (-Y), -1 = heel (+Y)
            ry_cur = ryt if ca >= 0.0 else ryh
            # Subtle rear heel bulb cleft at ca ~ -1
            heel_cleft = 0.007 * math.exp(-((abs(sa)) / 0.22) ** 2) * max(0.0, -ca - 0.55) / 0.45
            vx = bx + sa * hrx
            vy = hoof_cy + ysh - ca * ry_cur - heel_cleft
            vz = zh + (zf - zh) * (0.5 * ca + 0.5)
            hr.append(bm_h.verts.new((vx, vy, vz)))
        h_rings.append(hr)

    for k in range(len(h_rings) - 1):
        r0, r1 = h_rings[k], h_rings[k + 1]
        for s in range(h_segs):
            ns = (s + 1) % h_segs
            bm_h.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
    bm_h.faces.new(list(reversed(h_rings[0])))
    bm_h.faces.new(h_rings[-1])
    hoof_obj = make_mesh_obj(pivot_name + "_hoof", bm_h, "horse_hoof", smooth_angle_deg=52.0)
    box_uv_project(hoof_obj, scale=1.6)

    leg_pivot_obj = join_parts([leg_obj, hoof_obj], pivot_name, uv_scale=1.15)
    set_origin_to_pivot(leg_pivot_obj, pivot_vec)
    return leg_pivot_obj


def build_white_horse():
    reset_scene()
    body_parts = []

    # Coordinate convention: -Y = front (nose), +Y = rear (tail), Z = up, hooves at z = 0.0
    # Withers height = 1.55m, nose-to-tail ≈ 2.35m (nose y≈-1.17, tail sweep y≈+1.16)
    # PIVOT_HorseHead origin: ( 0.000, -0.780, 1.56)
    # PIVOT_HorseTail origin: ( 0.000,  0.860, 1.38)
    # PIVOT_HorseFL   origin: (-0.150, -0.455, 0.98)
    # PIVOT_HorseFR   origin: ( 0.150, -0.455, 0.98)
    # PIVOT_HorseHL   origin: (-0.149,  0.585, 1.00)
    # PIVOT_HorseHR   origin: ( 0.149,  0.585, 1.00)

    # 1. Sculpted Baroque Lipizzaner Equine Torso, Pectorals, Scapula, Ribcage & Hindquarters
    horse_els = [
        # Deep athletic brisket & paired positive pectoral chest muscle swells (NO negative crater pit!)
        mb_ellipsoid((0.0, -0.45, 1.18), 0.184, 0.228, 0.248, rot=(0.16, 0, 0)),
        mb_ellipsoid((-0.092, -0.535, 1.135), 0.104, 0.155, 0.145, rot=(0.15, 0, -0.14), stiffness=2.25),
        mb_ellipsoid(( 0.092, -0.535, 1.135), 0.104, 0.155, 0.145, rot=(0.15, 0,  0.14), stiffness=2.25),

        # Prominent withers ridge (peak z ≈ 1.55 at y = -0.35) & sloping scapula / shoulder deltoid musculature
        mb_ellipsoid((0.0, -0.35, 1.445), 0.124, 0.215, 0.138, rot=(-0.20, 0, 0)),
        mb_capsule((-0.112, -0.33, 1.43), (-0.176, -0.505, 1.14), 0.096, stiffness=2.2),
        mb_capsule(( 0.112, -0.33, 1.43), ( 0.176, -0.505, 1.14), 0.096, stiffness=2.2),
        # Symmetric upper shoulder ball-joint sockets centered around y = -0.455 for PIVOT_HorseFL/FR
        mb_capsule((-0.152, -0.455, 1.16), (-0.150, -0.455, 0.945), 0.086, stiffness=2.15),
        mb_capsule(( 0.152, -0.455, 1.16), ( 0.150, -0.455, 0.945), 0.086, stiffness=2.15),

        # Well-sprung barrel ribcage & heartgirth tapering cleanly to defined flank / stifle tuck
        mb_ellipsoid((0.0, -0.14, 1.185), 0.242, 0.335, 0.272),
        mb_ellipsoid((0.0,  0.14, 1.205), 0.232, 0.295, 0.252),
        mb_capsule((0.0, -0.28, 1.355), (0.0, 0.46, 1.368), 0.148),
        mb_ellipsoid((0.0,  0.38, 1.245), 0.184, 0.215, 0.198),

        # Rounded muscular Lipizzaner croup & paired gluteal hindquarters (clean positive gluteal lobes!)
        mb_ellipsoid((0.0, 0.55, 1.35), 0.190, 0.240, 0.212, rot=(-0.08, 0, 0)),
        mb_ellipsoid((-0.115, 0.605, 1.348), 0.158, 0.252, 0.216, rot=(-0.10, 0, 0), stiffness=2.15),
        mb_ellipsoid(( 0.115, 0.605, 1.348), 0.158, 0.252, 0.216, rot=(-0.10, 0, 0), stiffness=2.15),
        # Symmetric muscular stifle / hip ball-joint sockets centered around y = 0.585 for PIVOT_HorseHL/HR
        mb_capsule((-0.150, 0.585, 1.28), (-0.149, 0.585, 0.960), 0.097, stiffness=2.12),
        mb_capsule(( 0.150, 0.585, 1.28), ( 0.149, 0.585, 0.960), 0.097, stiffness=2.12),
        # Tail dock root into PIVOT_HorseTail (0.0, 0.86, 1.38)
        mb_capsule((0.0, 0.72, 1.365), (0.0, 0.84, 1.38), 0.072, stiffness=2.25),

        # Proud high-arched Lipizzaner neck rising cleanly into poll/throatlatch socket
        mb_ellipsoid((0.0, -0.54, 1.38), 0.130, 0.182, 0.232, rot=(-0.44, 0, 0)),
        mb_ellipsoid((0.0, -0.66, 1.565), 0.106, 0.162, 0.202, rot=(-0.54, 0, 0)),
        mb_ellipsoid((0.0, -0.755, 1.615), 0.090, 0.112, 0.122, rot=(-0.36, 0, 0)),
    ]
    torso_obj = metaball_to_mesh(
        "HorseTorso", horse_els, resolution=0.021, smooth_iters=4,
        smooth_factor=0.42, target_tris=3400, mat="horse_white"
    )

    # Direct 3D BMesh anatomical musculature sculpting pass on HorseTorso
    bm_t = bmesh.new()
    bm_t.from_mesh(torso_obj.data)
    for v in bm_t.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        ax = abs(x)
        sx = 1.0 if x >= 0.0 else -1.0

        # A) Noble paired superficial pectoral chest swells & clean shallow sternal furrow (zero black pit!)
        if y < -0.45 and 0.95 < z < 1.34:
            front_w = smooth_step(-0.45, -0.54, y)
            furrow = 0.011 * gauss(x, 0.0, 0.028) * gauss(z, 1.13, 0.10) * front_w
            pect = 0.022 * gauss(ax, 0.088, 0.048) * gauss(z, 1.13, 0.10) * front_w
            v.co.y += furrow - pect
            v.co.x += sx * pect * 0.42

        # B) Sloping scapular spine, deltoid / point-of-shoulder muscle & triceps contour
        if -0.60 < y < -0.22 and 1.00 < z < 1.50 and ax > 0.06:
            z_scap = 1.43 + (y + 0.33) * 1.45
            scap_ridge = 0.022 * gauss(z, z_scap, 0.056) * gauss(y, -0.43, 0.105)
            pt_shoulder = 0.018 * gauss(y, -0.525, 0.050) * gauss(z, 1.145, 0.058)
            triceps_swell = 0.012 * gauss(y, -0.36, 0.055) * gauss(z, 1.15, 0.065)
            triceps_line = -0.008 * gauss(y, -0.31, 0.038) * gauss(z, 1.12, 0.065)
            v.co.x += sx * (scap_ridge + pt_shoulder + triceps_swell + triceps_line)

        # C) Paralumbar flank tuck hollow, point-of-hip (tuber coxae) & smooth stifle contour
        if 0.18 < y < 0.62 and 1.04 < z < 1.46 and ax > 0.09:
            flank_tuck = -0.018 * gauss(y, 0.38, 0.090) * gauss(z, 1.27, 0.090)
            hip_pt = 0.018 * gauss(y, 0.49, 0.055) * gauss(z, 1.37, 0.052)
            croup_swell = 0.016 * gauss(y, 0.61, 0.095) * gauss(z, 1.30, 0.095)
            v.co.x += sx * (flank_tuck + hip_pt + croup_swell)

        # D) Smooth dorsal & rear intergluteal croup crease
        if y > 0.54 and z > 1.10:
            rear_cleft = 0.016 * gauss(x, 0.0, 0.036) * gauss(z, 1.25, 0.11) * smooth_step(0.68, 0.82, y)
            top_cleft = -0.009 * gauss(x, 0.0, 0.034) * gauss(y, 0.66, 0.10) * smooth_step(1.36, 1.46, z)
            v.co.y -= rear_cleft
            v.co.z += top_cleft

        # E) Sculpted equine jugular groove along both sides of the arched neck
        if -0.76 < y < -0.46 and 1.22 < z < 1.62 and ax > 0.04:
            z_jug = 1.28 + (-0.48 - y) * 0.96
            jug_groove = -0.014 * gauss(z, z_jug, 0.036) * gauss(y, -0.62, 0.11)
            v.co.x += sx * jug_groove

    bmesh.ops.recalc_face_normals(bm_t, faces=bm_t.faces[:])
    bm_t.to_mesh(torso_obj.data)
    bm_t.free()
    apply_smooth_by_angle(torso_obj, 180.0)
    box_uv_project(torso_obj, scale=0.95)
    body_parts.append(torso_obj)

    # 2. Four Independent Articulated Top-Level Equine Legs in Neutral Vertical Rest Pose (stride_y = 0.0)
    leg_fl_obj = _build_anatomical_equine_leg("PIVOT_HorseFL", -1.0, is_hind=False, stride_y=0.0)
    leg_fr_obj = _build_anatomical_equine_leg("PIVOT_HorseFR",  1.0, is_hind=False, stride_y=0.0)
    leg_hl_obj = _build_anatomical_equine_leg("PIVOT_HorseHL", -1.0, is_hind=True,  stride_y=0.0)
    leg_hr_obj = _build_anatomical_equine_leg("PIVOT_HorseHR",  1.0, is_hind=True,  stride_y=0.0)

    # 3. Rich Multi-Layered Wind-Swept 26-Lock Crest Mane ("horse_mane")
    # Routed cleanly OUTSIDE the arched neck surface so every lock cascades visibly!
    n_mane = 26
    for i in range(n_mane):
        u = i / float(n_mane - 1)  # 0 at poll, 1 at withers
        my = -0.775 * (1.0 - u) + (-0.315) * u
        # Exact dorsal neck-crest arch elevation
        mz = 1.725 * (1.0 - u) + 1.545 * u + 0.082 * math.sin(u * math.pi)
        neck_hw = 0.086 + 0.052 * (u ** 0.85)  # half-width of neck below crest
        is_top_wisp = (i % 3 == 2)
        wave_y = 0.036 * math.sin(i * 1.18)
        wind_x = 0.022 + 0.026 * (0.5 + 0.5 * math.sin(i * 0.95))
        if is_top_wisp:
            # Airy wind-lifted upper layer lock
            lock_len = 0.21 + 0.11 * math.sin(u * math.pi)
            pts = [
                (0.004, my, mz + 0.012, 0.016, 0.012),
                (neck_hw + 0.024, my + 0.010 + wave_y * 0.4, mz - lock_len * 0.26, 0.021, 0.010),
                (neck_hw + 0.058 + wind_x, my + 0.028 + wave_y, mz - lock_len * 0.66, 0.016, 0.008),
                (neck_hw + 0.072 + wind_x * 1.2, my + 0.044 + wave_y * 0.8, mz - lock_len, 0.004, 0.003),
            ]
        else:
            # Deep cascading S-curved primary Lipizzaner crest lock
            lock_len = 0.30 + 0.16 * math.sin(u * math.pi) + (i % 2) * 0.028
            pts = [
                (-0.006, my, mz + 0.015, 0.021, 0.016),
                (neck_hw + 0.018, my + 0.012 + wave_y * 0.3, mz - lock_len * 0.25, 0.028, 0.013),
                (neck_hw + 0.046 + wind_x * 0.7, my + 0.030 + wave_y * 0.8, mz - lock_len * 0.56, 0.024, 0.011),
                (neck_hw + 0.036 + wind_x * 0.9, my + 0.045 + wave_y, mz - lock_len * 0.82, 0.015, 0.008),
                (neck_hw + 0.048 + wind_x * 1.1, my + 0.055 + wave_y * 0.7, mz - lock_len, 0.005, 0.003),
            ]
        m_lock = add_elliptical_tube(f"HorseMane_{i:02d}", pts, segs=7, mat="horse_mane")
        box_uv_project(m_lock, scale=1.4)
        body_parts.append(m_lock)

    # Subtle crest-root counter-wisps along the -X crest edge so the mane reads plush from the left side too
    for ci in range(6):
        cu = (ci + 0.5) / 6.0
        cmy = -0.75 * (1.0 - cu) + (-0.35) * cu
        cmz = 1.72 * (1.0 - cu) + 1.55 * cu + 0.08 * math.sin(cu * math.pi)
        cnw = 0.084 + 0.048 * cu
        c_pts = [
            (0.008, cmy, cmz + 0.016, 0.018, 0.014),
            (-cnw - 0.010, cmy + 0.012, cmz - 0.055, 0.018, 0.010),
            (-cnw - 0.022, cmy + 0.024, cmz - 0.125, 0.005, 0.004),
        ]
        c_wisp = add_elliptical_tube(f"HorseManeCounter_{ci}", c_pts, segs=6, mat="horse_mane")
        box_uv_project(c_wisp, scale=1.4)
        body_parts.append(c_wisp)

    horse_body = join_parts(body_parts, "WhiteHorseBody", uv_scale=0.95)

    # 4. Separate Top-Level Object: PIVOT_HorseHead at (0.0, -0.78, 1.56)
    # High-res sculpted Lipizzaner skull with spherical poll socket, chiseled ganache jowls,
    # upper & lower sculpted eyelids, deeply cupped concave nostrils, and 9-lock wind-swept forelock!
    head_pivot = Vector((0.0, -0.78, 1.56))
    hp = head_pivot

    bm_sk = bmesh.new()
    # (cy, cz_top, cz_bot, hw_top, hw_mid, hw_bot)
    sk_stations = [
        (hp.y + 0.075, hp.z + 0.155, hp.z - 0.025, 0.074, 0.084, 0.070),  # 0: rounded neck-poll ball-joint socket (zero gap on nod!)
        (hp.y + 0.025, hp.z + 0.215, hp.z - 0.038, 0.084, 0.096, 0.078),  # 1: upper throatlatch collar
        (hp.y - 0.035, hp.z + 0.258, hp.z - 0.045, 0.086, 0.102, 0.082),  # 2: proud Lipizzaner poll & rear ganache jowl
        (hp.y - 0.102, hp.z + 0.212, hp.z - 0.056, 0.091, 0.106, 0.074),  # 3: broad flat forehead & deep rounded ganache cheek
        (hp.y - 0.168, hp.z + 0.144, hp.z - 0.074, 0.088, 0.089, 0.060),  # 4: supraorbital brow & zygomatic facial crest
        (hp.y - 0.222, hp.z + 0.076, hp.z - 0.106, 0.064, 0.071, 0.052),  # 5: noble refined Lipizzaner nasal bridge
        (hp.y - 0.278, hp.z + 0.010, hp.z - 0.142, 0.056, 0.063, 0.049),  # 6: lower nasal bridge above nostrils
        (hp.y - 0.314, hp.z - 0.032, hp.z - 0.168, 0.058, 0.066, 0.050),  # 7: velvet muzzle & rear nostril cup entry
        (hp.y - 0.344, hp.z - 0.066, hp.z - 0.190, 0.063, 0.070, 0.052),  # 8: flared velvet nostril zone & mouth corner
        (hp.y - 0.376, hp.z - 0.108, hp.z - 0.184, 0.049, 0.055, 0.041),  # 9: sculpted upper lip & rounded mentum chin
    ]
    n_ring = 32
    sk_rings = []
    for st_i, (cy, z_top, z_bot, wt, wm, wb) in enumerate(sk_stations):
        zc = 0.5 * (z_top + z_bot)
        hz = 0.5 * (z_top - z_bot)
        ring = []
        for k in range(n_ring):
            a = 2.0 * math.pi * k / n_ring
            sa, ca = math.sin(a), math.cos(a)  # ca=+1 is dorsal (+Z), ca=-1 is ventral (-Z)
            if ca >= 0.0:
                hw = wm + (wt - wm) * (ca ** 1.18)
            else:
                hw = wm + (wb - wm) * ((-ca) ** 1.22)
            vx = sa * hw
            vz = zc + ca * hz
            vy = cy

            # Crisp flat equine forehead & nasal bridge plane on dorsal face
            if st_i >= 2 and ca > 0.35:
                vz -= 0.0085 * (ca - 0.35) * (hw / 0.08)
            # Intermandibular hollow under jaw (stations 2..4, ca < -0.75)
            if st_i in (2, 3, 4) and ca < -0.72:
                vz += 0.011 * ((-ca - 0.72) / 0.28) * (1.0 - min(1.0, abs(sa) * 1.4))
            # Orbital eye socket recess at station 4
            if st_i == 4 and 0.10 < ca < 0.78 and abs(sa) > 0.62:
                vx *= 0.90
            # Deeply cupped concave nostril indent on muzzle stations 7 & 8!
            if st_i in (7, 8) and -0.10 < ca < 0.62 and abs(sa) > 0.58:
                cup = gauss(ca, 0.26, 0.20) * ((abs(sa) - 0.58) / 0.42)
                vx *= (1.0 - 0.22 * cup)
                vy += 0.008 * cup
            # Carved mouth commissure cleft along sides of station 8..9 & philtrum dip at tip
            if st_i in (8, 9) and -0.58 < ca < -0.18 and abs(sa) > 0.45:
                vx *= 0.92
            if st_i == len(sk_stations) - 1:
                vy -= 0.014 * (1.0 - abs(ca) * 0.48) * (1.0 - abs(sa) * 0.48)
                # Subtle central philtrum groove on upper lip
                if ca > -0.25 and abs(sa) < 0.28:
                    vy += 0.004 * (1.0 - abs(sa) / 0.28)

            ring.append(bm_sk.verts.new((hp.x + vx, vy, vz)))
        sk_rings.append(ring)

    for i in range(len(sk_rings) - 1):
        r0, r1 = sk_rings[i], sk_rings[i + 1]
        is_muzzle_band = (i >= 7)
        for k in range(n_ring):
            nk = (k + 1) % n_ring
            f = bm_sk.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            a_mid = 2.0 * math.pi * (k + 0.5) / n_ring
            if is_muzzle_band or (i == 6 and math.cos(a_mid) < 0.25):
                f.material_index = 1
            else:
                f.material_index = 0
    f_back = bm_sk.faces.new(list(reversed(sk_rings[0])))
    f_back.material_index = 0
    f_tip = bm_sk.faces.new(sk_rings[-1])
    f_tip.material_index = 1
    skull_obj = make_mesh_obj("HorseHeadMesh", bm_sk, "horse_white", smooth_angle_deg=180.0)
    skull_obj.data.materials.append(get_material("horse_muzzle"))
    box_uv_project(skull_obj, scale=1.25)
    h_parts = [skull_obj]

    # Sculpted velvety slate-rose upper lip cushion & rounded lower chin ("horse_muzzle")
    upper_lip_pad = add_uv_sphere(
        "HorseMuzzleLipTop", 0.044, 0.027, 0.022,
        loc=(hp.x, hp.y - 0.372, hp.z - 0.132), rot=(0.22, 0.0, 0.0),
        segs=14, rings=10, mat="horse_muzzle",
    )
    lower_chin_pad = add_uv_sphere(
        "HorseMuzzleChin", 0.035, 0.024, 0.019,
        loc=(hp.x, hp.y - 0.358, hp.z - 0.168), rot=(0.18, 0.0, 0.0),
        segs=12, rings=8, mat="horse_muzzle",
    )
    box_uv_project(upper_lip_pad, scale=1.4)
    box_uv_project(lower_chin_pad, scale=1.4)
    h_parts.extend([upper_lip_pad, lower_chin_pad])

    for sx_e in (-1.0, 1.0):
        # Glossy dark almond equine eye ("horse_eye") seated cleanly inside orbit under hooded upper eyelid ridge!
        eye_loc = (hp.x + sx_e * 0.074, hp.y - 0.168, hp.z + 0.111)
        eye_obj = add_uv_sphere(
            f"HorseEye_{sx_e}", 0.012, 0.020, 0.015,
            loc=eye_loc, rot=(math.radians(-22), 0, sx_e * math.radians(-14)),
            segs=14, rings=10, mat="horse_eye",
        )
        bpy.context.view_layer.update()
        box_uv_project(eye_obj, scale=1.6)
        h_parts.append(eye_obj)

        # Hooded sculpted upper eyelid ridge & supraorbital brow arch draping naturally over top of horse_eye
        up_lid_pts = [
            (hp.x + sx_e * 0.068, hp.y - 0.191, hp.z + 0.113, 0.0065, 0.0060),
            (hp.x + sx_e * 0.079, hp.y - 0.176, hp.z + 0.123, 0.0105, 0.0082),
            (hp.x + sx_e * 0.080, hp.y - 0.159, hp.z + 0.124, 0.0102, 0.0080),
            (hp.x + sx_e * 0.072, hp.y - 0.145, hp.z + 0.116, 0.0065, 0.0058),
        ]
        up_lid = add_elliptical_tube(f"HorseUpperLidRim_{sx_e}", up_lid_pts, segs=9, mat="horse_white")
        box_uv_project(up_lid, scale=1.5)
        h_parts.append(up_lid)

        brow_pts = [
            (hp.x + sx_e * 0.066, hp.y - 0.192, hp.z + 0.121, 0.0060, 0.0055),
            (hp.x + sx_e * 0.078, hp.y - 0.170, hp.z + 0.133, 0.0095, 0.0075),
            (hp.x + sx_e * 0.073, hp.y - 0.146, hp.z + 0.128, 0.0070, 0.0060),
        ]
        brow_arch = add_elliptical_tube(f"HorseBrowRidge_{sx_e}", brow_pts, segs=8, mat="horse_white")
        box_uv_project(brow_arch, scale=1.5)
        h_parts.append(brow_arch)

        # Sculpted lower eyelid rim cradling bottom of the glossy eyeball
        lo_lid_pts = [
            (hp.x + sx_e * 0.070, hp.y - 0.187, hp.z + 0.108, 0.0042, 0.0042),
            (hp.x + sx_e * 0.076, hp.y - 0.172, hp.z + 0.100, 0.0060, 0.0052),
            (hp.x + sx_e * 0.076, hp.y - 0.158, hp.z + 0.102, 0.0058, 0.0050),
            (hp.x + sx_e * 0.071, hp.y - 0.147, hp.z + 0.112, 0.0042, 0.0042),
        ]
        lo_lid = add_elliptical_tube(f"HorseLowerLidRim_{sx_e}", lo_lid_pts, segs=8, mat="horse_white")
        box_uv_project(lo_lid, scale=1.5)
        h_parts.append(lo_lid)

        # Deeply cupped C-curved alar nostril wing rim ("horse_muzzle") curving around dark inner nostril cavity!
        alar_pts = [
            (hp.x + sx_e * 0.044, hp.y - 0.356, hp.z - 0.112, 0.0055, 0.0050),
            (hp.x + sx_e * 0.056, hp.y - 0.348, hp.z - 0.095, 0.0085, 0.0072),
            (hp.x + sx_e * 0.060, hp.y - 0.330, hp.z - 0.090, 0.0092, 0.0076),
            (hp.x + sx_e * 0.055, hp.y - 0.318, hp.z - 0.102, 0.0075, 0.0062),
            (hp.x + sx_e * 0.047, hp.y - 0.332, hp.z - 0.116, 0.0055, 0.0048),
        ]
        alar_rim = add_elliptical_tube(f"HorseNostrilAlarRim_{sx_e}", alar_pts, segs=8, mat="horse_muzzle")
        box_uv_project(alar_rim, scale=1.6)
        h_parts.append(alar_rim)

        # Recessed dark inner nostril cup lining ("sheep_face") tucked deep inside the alar rim
        nost_cup = add_uv_sphere(
            f"HorseNostrilCup_{sx_e}", 0.007, 0.017, 0.014,
            loc=(hp.x + sx_e * 0.047, hp.y - 0.336, hp.z - 0.104),
            rot=(0.48, 0, sx_e * 0.24), segs=10, rings=8, mat="sheep_face",
        )
        box_uv_project(nost_cup, scale=1.6)
        h_parts.append(nost_cup)

        # Proportional alert cupped equine ears with hollowed forward/outward concha
        bm_ear = bmesh.new()
        ear_st = [
            (0.00, 0.025, 0.019, 0.000),
            (0.042, 0.028, 0.018, 0.012),
            (0.088, 0.021, 0.014, 0.013),
            (0.124, 0.010, 0.008, 0.006),
            (0.146, 0.003, 0.002, 0.000),
        ]
        e_rings = []
        for ez, erx, ery, cup_d in ear_st:
            er = []
            for k in range(14):
                ea = 2.0 * math.pi * k / 14
                ex = math.sin(ea) * erx
                ey = -math.cos(ea) * ery
                if math.cos(ea) > 0.10:
                    ey += cup_d * (math.cos(ea) ** 1.35)
                inward_tip = -sx_e * 0.010 * ((ez / 0.146) ** 2.2)
                wx = hp.x + sx_e * (0.056 + ez * 0.19) + inward_tip + ex
                wy = hp.y - 0.032 - ez * 0.21 + ey
                wz = hp.z + 0.246 + ez
                er.append(bm_ear.verts.new((wx, wy, wz)))
            e_rings.append(er)
        for i in range(len(e_rings) - 1):
            for k in range(14):
                nk = (k + 1) % 14
                bm_ear.faces.new((e_rings[i][k], e_rings[i][nk], e_rings[i + 1][nk], e_rings[i + 1][k]))
        bm_ear.faces.new(list(reversed(e_rings[0])))
        bm_ear.faces.new(e_rings[-1])
        ear_obj = make_mesh_obj(f"HorseEar_{sx_e}", bm_ear, "horse_white", smooth_angle_deg=180.0)
        box_uv_project(ear_obj, scale=1.4)
        h_parts.append(ear_obj)

    # Rich 9-strand multi-layered wind-swept forelock ("horse_mane") sweeping gracefully across the forehead
    forelock_specs = [
        (-0.032, 0.008, 0.19, 1.00),
        (-0.022, 0.016, 0.22, 1.05),
        (-0.011, 0.022, 0.24, 1.12),
        ( 0.000, 0.026, 0.25, 1.15),
        ( 0.012, 0.030, 0.23, 1.10),
        ( 0.024, 0.032, 0.20, 1.00),
        ( 0.034, 0.028, 0.17, 0.90),
        (-0.006, 0.034, 0.16, 0.85),  # airy upper breeze wisp
        ( 0.016, 0.040, 0.15, 0.85),  # airy upper breeze wisp
    ]
    for fi, (fx0, wind_dx, flen, w_mul) in enumerate(forelock_specs):
        lift = 0.010 if fi >= 7 else 0.0
        f_pts = [
            (hp.x + fx0 * 0.55, hp.y - 0.028, hp.z + 0.264, 0.013 * w_mul, 0.009 * w_mul),
            (hp.x + fx0 * 0.85 + wind_dx * 0.35, hp.y - 0.105, hp.z + 0.238 + lift, 0.016 * w_mul, 0.009 * w_mul),
            (hp.x + fx0 * 1.00 + wind_dx * 0.80, hp.y - 0.162, hp.z + 0.260 - flen * 0.55 + lift, 0.013 * w_mul, 0.007 * w_mul),
            (hp.x + fx0 * 0.92 + wind_dx * 1.15, hp.y - 0.195 - flen * 0.14, hp.z + 0.260 - flen + lift, 0.004 * w_mul, 0.003 * w_mul),
        ]
        fl_obj = add_elliptical_tube(f"HorseForelock_{fi}", f_pts, segs=6, mat="horse_mane")
        box_uv_project(fl_obj, scale=1.4)
        h_parts.append(fl_obj)

    head_pivot_obj = join_parts(h_parts, "PIVOT_HorseHead", uv_scale=1.15)
    set_origin_to_pivot(head_pivot_obj, head_pivot)

    # 5. Separate Top-Level Object: PIVOT_HorseTail at (0.0, 0.86, 1.38)
    # Muscular tail dock core fanning into a full 14-strand cascading S-curved Lipizzaner tail!
    tail_pivot = Vector((0.0, 0.86, 1.38))
    tp = tail_pivot
    t_parts = []

    dock_pts = [
        (tp.x, tp.y - 0.02, tp.z + 0.01, 0.045, 0.044),
        (tp.x, tp.y + 0.08, tp.z - 0.03, 0.040, 0.038),
        (tp.x, tp.y + 0.15, tp.z - 0.11, 0.028, 0.026),
    ]
    dock_obj = add_elliptical_tube("HorseTailDockCore", dock_pts, segs=8, mat="horse_mane")
    box_uv_project(dock_obj, scale=1.3)
    t_parts.append(dock_obj)

    tail_strands = [
        # (ox, oy, t_len, w_sc, s_amp, phase)
        ( 0.000,  0.00, 1.04, 1.02, 0.045, 0.0),
        (-0.026,  0.01, 1.00, 0.86, 0.042, 0.5),
        ( 0.026,  0.01, 1.01, 0.86, 0.042, -0.4),
        (-0.048,  0.00, 0.94, 0.74, 0.048, 1.0),
        ( 0.048,  0.00, 0.95, 0.74, 0.048, -0.9),
        (-0.018,  0.04, 0.98, 0.80, 0.052, 0.3),
        ( 0.018,  0.04, 0.97, 0.80, 0.052, -0.3),
        (-0.064, -0.01, 0.86, 0.62, 0.044, 1.5),
        ( 0.064, -0.01, 0.87, 0.62, 0.044, -1.4),
        (-0.038,  0.05, 0.91, 0.68, 0.055, 0.8),
        ( 0.038,  0.05, 0.90, 0.68, 0.055, -0.7),
        ( 0.000,  0.06, 0.96, 0.76, 0.058, 0.1),
        (-0.014, -0.03, 0.84, 0.66, 0.036, -0.6),
        ( 0.014, -0.03, 0.85, 0.66, 0.036, 0.7),
    ]
    for si, (ox, oy, t_len, w_sc, s_amp, ph) in enumerate(tail_strands):
        breeze_x = 0.022 + 0.014 * math.sin(si * 1.3 + ph)
        w_pts = [
            (tp.x + ox * 0.38, tp.y + 0.00, tp.z + 0.00, 0.036 * w_sc, 0.033 * w_sc),
            (tp.x + ox * 0.82 + breeze_x * 0.25, tp.y + 0.13 + oy * 0.6, tp.z - 0.045, 0.046 * w_sc, 0.039 * w_sc),
            (tp.x + ox * 1.22 + breeze_x * 0.60, tp.y + 0.23 + oy + s_amp * 0.5, tp.z - t_len * 0.27, 0.050 * w_sc, 0.040 * w_sc),
            (tp.x + ox * 1.30 + breeze_x * 0.95, tp.y + 0.25 + oy - s_amp * 0.6, tp.z - t_len * 0.56, 0.042 * w_sc, 0.032 * w_sc),
            (tp.x + ox * 1.05 + breeze_x * 1.25, tp.y + 0.22 + oy + s_amp * 0.8, tp.z - t_len * 0.82, 0.025 * w_sc, 0.019 * w_sc),
            (tp.x + ox * 0.85 + breeze_x * 1.50, tp.y + 0.26 + oy + s_amp * 1.1, tp.z - t_len, 0.006 * w_sc, 0.005 * w_sc),
        ]
        ts_obj = add_elliptical_tube(f"HorseTailStrand_{si:02d}", w_pts, segs=8, mat="horse_mane")
        box_uv_project(ts_obj, scale=1.25)
        t_parts.append(ts_obj)

    tail_pivot_obj = join_parts(t_parts, "PIVOT_HorseTail", uv_scale=1.2)
    set_origin_to_pivot(tail_pivot_obj, tail_pivot)

    finalize_and_export(
        [horse_body, head_pivot_obj, tail_pivot_obj, leg_fl_obj, leg_fr_obj, leg_hl_obj, leg_hr_obj],
        "white_horse.glb", uv_scale=1.0, bake_ao=True, ao_distance=1.6, ao_lift=0.46,
        preview_name="white_horse.png", preview_elev=16.0
    )


# ---------------------------------------------------------------------------
# 5. sheep.glb — Deep-Fleece Sculpted Merino Grazing Sheep
# ---------------------------------------------------------------------------

def _add_merino_wool_lobe(name, loc, rx, ry, rz, rot=(0.0, 0.0, 0.0), seed=0):
    """
    Softly-sculpted overlapping 3D Merino wool-lock fleece puff ("sheep_wool") with organic
    staple curl ripples that blend naturally into the plush Merino body silhouette!
    """
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    for v in bm.verts:
        nx, ny, nz = v.co.x, v.co.y, v.co.z
        c1 = abs(math.sin(nx * 5.0 + ny * 4.2 + seed * 1.37) * math.cos(ny * 4.6 - nz * 4.9 + seed * 0.91))
        c2 = abs(math.sin(nx * 9.2 - nz * 8.4 + ny * 7.6 + seed * 2.13))
        dome = 0.955 + 0.075 * (c1 ** 0.80) + 0.035 * (c2 ** 0.88)
        v.co.x = nx * rx * dome
        v.co.y = ny * ry * dome
        v.co.z = nz * rz * dome
    obj = make_mesh_obj(name, bm, "sheep_wool", smooth_angle_deg=180.0)
    obj.location = loc
    obj.rotation_euler = rot
    bpy.context.view_layer.update()
    box_uv_project(obj, scale=1.45)
    return obj


def build_sheep():
    reset_scene()
    body_parts = []

    # Back height ≈ 0.86m, total length ≈ 1.16m, hooves at z = 0.0
    # PIVOT_SheepHead origin: (0.0, -0.44, 0.68)

    # 1. Plush Organic Sculpted Merino Fleece Body Core (with subtle 3D staple-lock surface ripples!)
    #    + 22 Sculpted Overlapping "sheep_wool" Fleece Puffs (18 on body + 4 forehead topknot puffs = 22!)
    fleece_core_els = [
        mb_ellipsoid((0.0, -0.14, 0.605), 0.218, 0.240, 0.208, rot=(0.08, 0, 0)),
        mb_ellipsoid((0.0,  0.08, 0.620), 0.234, 0.278, 0.216),
        mb_ellipsoid((0.0,  0.29, 0.600), 0.216, 0.210, 0.202, rot=(-0.12, 0, 0)),
        mb_ellipsoid((0.0, -0.30, 0.560), 0.168, 0.140, 0.158, rot=(0.24, 0, 0)),   # chest brisket base
        mb_ellipsoid((0.0, -0.34, 0.672), 0.138, 0.118, 0.120, rot=(0.28, 0, 0)),   # neck ruff base
        mb_capsule((0.0, 0.42, 0.62), (0.0, 0.495, 0.495), 0.068, stiffness=2.2),   # woolly Merino dock tail
    ]
    core = metaball_to_mesh(
        "SheepWoolUnderCore", fleece_core_els, resolution=0.023, smooth_iters=3,
        smooth_factor=0.38, target_tris=1500, mat="sheep_wool",
    )
    bm_fc = bmesh.new()
    bm_fc.from_mesh(core.data)
    for v in bm_fc.verts:
        px, py, pz = v.co.x, v.co.y, v.co.z
        w1 = abs(math.sin(px * 15.5 + py * 13.0) * math.cos(py * 14.2 - pz * 15.0))
        w2 = abs(math.sin(px * 24.0 - pz * 22.0 + py * 19.0))
        disp = 0.012 * (w1 ** 0.78) + 0.005 * (w2 ** 0.85)
        n_out = Vector((px, (py - 0.05) * 0.45, (pz - 0.58) * 0.85))
        if n_out.length > 1e-4:
            v.co += n_out.normalized() * disp
    bmesh.ops.recalc_face_normals(bm_fc, faces=bm_fc.faces[:])
    bm_fc.to_mesh(core.data)
    bm_fc.free()
    apply_smooth_by_angle(core, 180.0)
    box_uv_project(core, scale=1.35)
    body_parts.append(core)

    # 18 Body Merino Fleece Puffs (+ 4 Forehead Topknot Puffs below = 22 overlapping "sheep_wool" fleece puffs!)
    merino_lobes = [
        # A) Billowing Flanks, Saddle & Haunches (8 harmonious overlapping cushions, no protruding side-pods!)
        ((-0.148, -0.14, 0.650), (0.112, 0.155, 0.132), ( 0.08, -0.22,  0.10)),
        (( 0.148, -0.13, 0.650), (0.112, 0.155, 0.132), ( 0.08,  0.22, -0.10)),
        ((-0.162,  0.05, 0.635), (0.115, 0.165, 0.138), ( 0.00, -0.24,  0.04)),
        (( 0.162,  0.06, 0.635), (0.115, 0.165, 0.138), ( 0.00,  0.24, -0.04)),
        ((-0.146,  0.23, 0.625), (0.114, 0.155, 0.134), (-0.10, -0.20, -0.08)),
        (( 0.146,  0.24, 0.625), (0.114, 0.155, 0.134), (-0.10,  0.20,  0.08)),
        (( 0.000, -0.05, 0.742), (0.168, 0.185, 0.116), ( 0.05,  0.00,  0.03)),
        (( 0.000,  0.19, 0.732), (0.168, 0.185, 0.116), (-0.08,  0.00, -0.03)),

        # B) Pendulous Merino Chest Brisket Apron (3 overlapping puffs)
        (( 0.000, -0.315, 0.540), (0.148, 0.122, 0.124), ( 0.28,  0.00,  0.00)),
        ((-0.098, -0.270, 0.495), (0.112, 0.122, 0.110), ( 0.20, -0.16,  0.10)),
        (( 0.098, -0.270, 0.495), (0.112, 0.122, 0.110), ( 0.20,  0.16, -0.10)),

        # C) Thick Layered Merino Neck Ruff Collar (3 overlapping puffs kept behind y = -0.34 so ears project 100% clear!)
        (( 0.000, -0.340, 0.720), (0.130, 0.105, 0.098), ( 0.22,  0.00,  0.00)),
        ((-0.108, -0.320, 0.655), (0.104, 0.110, 0.110), ( 0.14, -0.20,  0.16)),
        (( 0.108, -0.320, 0.655), (0.104, 0.110, 0.110), ( 0.14,  0.20, -0.16)),

        # D) Woolly Upper Thighs & Foreleg Breeches (4 overlapping puffs)
        ((-0.132, -0.220, 0.415), (0.082, 0.092, 0.100), ( 0.06,  0.00,  0.00)),
        (( 0.132, -0.205, 0.415), (0.082, 0.092, 0.100), (-0.04,  0.00,  0.00)),
        ((-0.142,  0.250, 0.435), (0.094, 0.110, 0.112), (-0.10, -0.08,  0.00)),
        (( 0.142,  0.265, 0.435), (0.094, 0.110, 0.112), (-0.08,  0.08,  0.00)),
    ]
    for li, (l_loc, (lrx, lry, lrz), l_rot) in enumerate(merino_lobes):
        body_parts.append(_add_merino_wool_lobe(
            f"SheepMerinoLobe_{li:02d}", l_loc, lrx, lry, lrz, rot=l_rot, seed=li + 11
        ))

    # 2. Four Slender Jointed Dark Ovine Legs ("sheep_face") + Cloven Hooves ("horse_hoof") at z = 0.0
    leg_configs = [
        ("SheepFL", -0.132, -0.225, -0.018),
        ("SheepFR",  0.132, -0.205,  0.018),
        ("SheepHL", -0.142,  0.240, -0.012),
        ("SheepHR",  0.142,  0.260,  0.018),
    ]
    for lname, lx, ly, dy in leg_configs:
        is_hind = (ly > 0)
        joint_y = ly + (0.048 if is_hind else -0.008)
        pts = [
            (lx, ly, 0.41, 0.040, 0.046),
            (lx, joint_y, 0.245, 0.028, 0.036),          # carpal knee / rear hock joint!
            (lx, ly + dy * 0.7, 0.135, 0.020, 0.023),    # slender cannon
            (lx, ly + dy, 0.082, 0.024, 0.027),          # fetlock knuckle
            (lx, ly + dy - 0.012, 0.038, 0.023, 0.026),  # pastern to coronet
        ]
        leg_tube = add_elliptical_tube(lname, pts, segs=12, mat="sheep_face", smooth_deg=180.0)
        box_uv_project(leg_tube, scale=1.5)
        body_parts.append(leg_tube)

        # Twin sculpted cloven hoof toes resting flat at z = 0.000
        for side_toe in (-0.012, 0.012):
            hoof_p = [(0.0145, 0.000), (0.014, 0.018), (0.011, 0.044), (0.0, 0.046)]
            hto = add_lathe(
                f"{lname}_hoof_{side_toe:+.3f}", hoof_p, segs=9,
                loc=(lx + side_toe, ly + dy - 0.016, 0.0),
                mat="horse_hoof", smooth_deg=48.0,
            )
            box_uv_project(hto, scale=1.8)
            body_parts.append(hto)

    sheep_body = join_parts(body_parts, "SheepBody", uv_scale=1.35)

    # 3. Separate Top-Level Object: PIVOT_SheepHead at (0.0, -0.44, 0.68)
    # Sculpted velvety dark "sheep_face" Roman-nosed muzzle with carved nostrils & mouth cleft,
    # glossy dark "horse_eye" lateral eyes under brow ridges, expressive ~11.8cm outward-drooping
    # horizontal cupped ears, and fluffy 5-puff Merino wool forehead topknot crown!
    head_pivot = Vector((0.0, -0.44, 0.68))
    sp = head_pivot

    bm_sf = bmesh.new()
    # (cy, zt, zb, wt, wm, wb)
    sf_st = [
        (sp.y + 0.055, sp.z + 0.058, sp.z - 0.045, 0.062, 0.068, 0.054),  # 0: rounded rear neck socket (seamless grazing nod!)
        (sp.y + 0.005, sp.z + 0.074, sp.z - 0.052, 0.068, 0.074, 0.058),  # 1: cranial poll & ear root
        (sp.y - 0.056, sp.z + 0.080, sp.z - 0.056, 0.072, 0.076, 0.056),  # 2: wide lateral orbital brow shelf
        (sp.y - 0.105, sp.z + 0.058, sp.z - 0.068, 0.052, 0.059, 0.046),  # 3: convex Roman-nosed nasal arch!
        (sp.y - 0.155, sp.z + 0.018, sp.z - 0.088, 0.041, 0.048, 0.039),  # 4: mid Roman nasal bridge
        (sp.y - 0.195, sp.z - 0.026, sp.z - 0.108, 0.037, 0.043, 0.034),  # 5: velvety muzzle & nostril zone
        (sp.y - 0.224, sp.z - 0.058, sp.z - 0.116, 0.029, 0.035, 0.026),  # 6: rounded snout tip, philtrum & mouth cleft
    ]
    n_sring = 24
    sf_rings = []
    for st_i, (cy, zt, zb, wt, wm, wb) in enumerate(sf_st):
        zc = 0.5 * (zt + zb)
        hz = 0.5 * (zt - zb)
        ring = []
        for k in range(n_sring):
            a = 2.0 * math.pi * k / n_sring
            sa, ca = math.sin(a), math.cos(a)
            hw = (wm + (wt - wm) * (ca ** 1.15)) if ca >= 0.0 else (wm + (wb - wm) * ((-ca) ** 1.2))
            vx = sa * hw
            vz = zc + ca * hz
            vy = cy
            # Orbital eye recess below lateral brow shelf at station 2
            if st_i == 2 and -0.05 < ca < 0.58 and abs(sa) > 0.68:
                vx *= 0.91
            # Cupped nostril indent on station 5
            if st_i == 5 and 0.05 < ca < 0.65 and abs(sa) > 0.52:
                vx *= 0.87
            # Carved mouth cleft & vertical Y-philtrum at muzzle stations 5 & 6
            if st_i in (5, 6) and -0.58 < ca < -0.22:
                vx *= 0.90
                vy += 0.005 * (1.0 - abs(sa) * 0.4)
            if st_i == 6:
                vy -= 0.009 * (1.0 - abs(ca) * 0.45) * (1.0 - abs(sa) * 0.45)
                if ca > -0.30 and abs(sa) < 0.25:
                    vy += 0.0045 * (1.0 - abs(sa) / 0.25)  # carved central philtrum cleft
            ring.append(bm_sf.verts.new((sp.x + vx, vy, vz)))
        sf_rings.append(ring)

    for i in range(len(sf_rings) - 1):
        for k in range(n_sring):
            nk = (k + 1) % n_sring
            bm_sf.faces.new((sf_rings[i][k], sf_rings[i][nk], sf_rings[i + 1][nk], sf_rings[i + 1][k]))
    bm_sf.faces.new(list(reversed(sf_rings[0])))
    bm_sf.faces.new(sf_rings[-1])
    face_obj = make_mesh_obj("SheepHeadFace", bm_sf, "sheep_face", smooth_angle_deg=180.0)
    box_uv_project(face_obj, scale=1.6)
    sh_parts = [face_obj]

    # Defined lower chin pad below carved mouth cleft ("sheep_face")
    chin_obj = add_uv_sphere(
        "SheepLowerChin", 0.024, 0.026, 0.014,
        loc=(sp.x, sp.y - 0.205, sp.z - 0.106), rot=(0.25, 0, 0),
        segs=12, rings=8, mat="sheep_face",
    )
    box_uv_project(chin_obj, scale=1.6)
    sh_parts.append(chin_obj)

    for sx_e in (-1.0, 1.0):
        # Carved flared nostril alar rim ("sheep_face") + recessed dark slit nostril ("horse_eye")
        n_rim = add_uv_sphere(
            f"SheepNostrilAla_{sx_e}", 0.008, 0.015, 0.011,
            loc=(sp.x + sx_e * 0.024, sp.y - 0.206, sp.z - 0.068),
            rot=(0.45, 0, sx_e * 0.30), segs=10, rings=6, mat="sheep_face",
        )
        n_slit = add_uv_sphere(
            f"SheepNostrilSlit_{sx_e}", 0.005, 0.012, 0.007,
            loc=(sp.x + sx_e * 0.021, sp.y - 0.212, sp.z - 0.071),
            rot=(0.45, 0, sx_e * 0.32), segs=8, rings=6, mat="wrought_iron",
        )
        box_uv_project(n_rim, scale=1.8)
        box_uv_project(n_slit, scale=1.8)
        sh_parts.extend([n_rim, n_slit])

        # Glossy dark lateral ovine eye ("horse_eye") positioned clearly on the sides of the head under sculpted brow ridges!
        s_eye = add_uv_sphere(
            f"SheepEye_{sx_e}", 0.0135, 0.0185, 0.0150,
            loc=(sp.x + sx_e * 0.071, sp.y - 0.064, sp.z + 0.025),
            rot=(math.radians(-16), 0, sx_e * math.radians(-12)),
            segs=14, rings=10, mat="horse_eye",
        )
        bpy.context.view_layer.update()
        box_uv_project(s_eye, scale=1.8)
        sh_parts.append(s_eye)

        # Projecting dark supraorbital brow ridge & upper/lower eyelids framing the glossy eye
        brow_pts = [
            (sp.x + sx_e * 0.064, sp.y - 0.084, sp.z + 0.028, 0.0048, 0.0048),
            (sp.x + sx_e * 0.076, sp.y - 0.068, sp.z + 0.039, 0.0076, 0.0062),
            (sp.x + sx_e * 0.074, sp.y - 0.048, sp.z + 0.037, 0.0068, 0.0054),
        ]
        brow_obj = add_elliptical_tube(f"SheepBrowRidge_{sx_e}", brow_pts, segs=8, mat="sheep_face")
        box_uv_project(brow_obj, scale=1.6)
        sh_parts.append(brow_obj)

        lo_pts = [
            (sp.x + sx_e * 0.065, sp.y - 0.080, sp.z + 0.019, 0.0038, 0.0038),
            (sp.x + sx_e * 0.073, sp.y - 0.064, sp.z + 0.012, 0.0050, 0.0044),
            (sp.x + sx_e * 0.070, sp.y - 0.049, sp.z + 0.019, 0.0040, 0.0036),
        ]
        lo_obj = add_elliptical_tube(f"SheepLowerLid_{sx_e}", lo_pts, segs=7, mat="sheep_face")
        box_uv_project(lo_obj, scale=1.6)
        sh_parts.append(lo_obj)

        # Expressive Outward-Drooping Horizontal Cupped Ovine Ears ("sheep_face", ~0.115m long, sticking clearly out to +-X!)
        bm_se = bmesh.new()
        # (u_along 0..1, half_height_z, half_thick_y, cup_hollow_fwd, droop_z, fwd_y)
        se_stations = [
            (0.00, 0.017, 0.014, 0.000,  0.000,  0.000),
            (0.22, 0.026, 0.014, 0.011,  0.004, -0.008),
            (0.50, 0.030, 0.013, 0.015, -0.003, -0.018),
            (0.76, 0.024, 0.011, 0.012, -0.013, -0.026),
            (0.92, 0.014, 0.007, 0.005, -0.021, -0.030),
            (1.00, 0.004, 0.003, 0.000, -0.025, -0.032),
        ]
        ear_span_x = 0.114  # ~0.114m horizontal projection (sticking clearly out to |X| = 0.178m!)
        se_rings = []
        for u_e, hhz, hty, cup_f, dz_e, dy_e in se_stations:
            cx_e = sp.x + sx_e * (0.064 + ear_span_x * u_e)
            cy_e = sp.y - 0.032 + dy_e
            cz_e = sp.z + 0.038 + dz_e
            er = []
            for k in range(14):
                ea = 2.0 * math.pi * k / 14
                ca_e = math.cos(ea)
                sa_e = math.sin(ea)
                off_z = ca_e * hhz
                off_y = -sa_e * hty
                if sa_e > 0.10:
                    off_y += cup_f * (sa_e ** 1.35)
                er.append(bm_se.verts.new((cx_e, cy_e + off_y, cz_e + off_z)))
            se_rings.append(er)
        for i in range(len(se_rings) - 1):
            for k in range(14):
                nk = (k + 1) % 14
                bm_se.faces.new((se_rings[i][k], se_rings[i][nk], se_rings[i + 1][nk], se_rings[i + 1][k]))
        bm_se.faces.new(list(reversed(se_rings[0])))
        bm_se.faces.new(se_rings[-1])
        sear_obj = make_mesh_obj(f"SheepCuppedEar_{sx_e}", bm_se, "sheep_face", smooth_angle_deg=180.0)
        box_uv_project(sear_obj, scale=1.6)
        sh_parts.append(sear_obj)

    # Fluffy 4-Puff Merino Wool Forehead Topknot Crown ("sheep_wool", completing 18 + 4 = 22 overlapping fleece puffs!)
    topknot_lobes = [
        ((sp.x,         sp.y - 0.015, sp.z + 0.095), (0.062, 0.058, 0.044), (0.10,  0.00, 0.0), 51),
        ((sp.x - 0.038, sp.y - 0.030, sp.z + 0.085), (0.046, 0.048, 0.038), (0.12, -0.22, 0.0), 52),
        ((sp.x + 0.038, sp.y - 0.030, sp.z + 0.085), (0.046, 0.048, 0.038), (0.12,  0.22, 0.0), 53),
        ((sp.x,         sp.y - 0.056, sp.z + 0.082), (0.048, 0.046, 0.035), (0.24,  0.00, 0.0), 54),
    ]
    for ti, (t_loc, (trx, try_, trz), t_rot, t_seed) in enumerate(topknot_lobes):
        sh_parts.append(_add_merino_wool_lobe(
            f"SheepTopknotPuff_{ti}", t_loc, trx, try_, trz, rot=t_rot, seed=t_seed
        ))

    head_pivot_obj = join_parts(sh_parts, "PIVOT_SheepHead", uv_scale=1.35)
    set_origin_to_pivot(head_pivot_obj, head_pivot)

    finalize_and_export(
        [sheep_body, head_pivot_obj], "sheep.glb",
        uv_scale=1.35, bake_ao=True, ao_distance=1.1, ao_lift=0.44,
        preview_name="sheep.png", preview_elev=18.0
    )


# ---------------------------------------------------------------------------
# 6. oak_barrel.glb — Authentic Bulging Tuscan Oak Wine Barrel
# ---------------------------------------------------------------------------

def build_barrel_parts(prefix, height=1.02, r_belly=0.38, r_end=0.30,
                       n_hoops=6, segs=24, loc=(0, 0, 0), rot=(0, 0, 0), detailed=True):
    """Reusable bulging Tuscan oak barrel with recessed heads, forged iron hoops & bung plug."""
    parts = []

    def r_at(z):
        u = (z / height) * 2.0 - 1.0  # -1..+1
        return r_belly - (r_belly - r_end) * (u * u)

    # Outer stave profile + thick chime rims + deeply recessed wooden heads!
    chime_d = height * 0.048
    rim_t = r_end * 0.095
    prof = [
        (0.0, chime_d),
        (r_end - rim_t, chime_d),
        (r_end - rim_t, 0.002),
        (r_end, 0.000),
    ]
    n_curve = 14 if detailed else 10
    for k in range(1, n_curve):
        z = height * k / float(n_curve)
        prof.append((r_at(z), z))
    prof.extend([
        (r_end, height),
        (r_end - rim_t, height - 0.002),
        (r_end - rim_t, height - chime_d),
        (0.0, height - chime_d),
    ])
    body = add_lathe(f"{prefix}_body", prof, segs=segs, mat="oak_wood", smooth_deg=38.0,
                     cap_bottom=False, cap_top=False)
    parts.append(body)

    # Forged Wrought-Iron Tension Hoops snugly hugging the stave curve
    if n_hoops == 6:
        hoop_fracs = [0.048, 0.195, 0.365, 0.635, 0.805, 0.952]
    else:
        hoop_fracs = [0.075, 0.30, 0.70, 0.925]

    hoop_h = height * 0.044
    hoop_t = 0.0085
    for hi, hf in enumerate(hoop_fracs):
        z0 = max(0.008, hf * height - hoop_h * 0.5)
        z1 = min(height - 0.008, hf * height + hoop_h * 0.5)
        r0 = r_at(z0)
        r1 = r_at(z1)
        h_prof = [
            (r0 - 0.002, z0),
            (r0 + hoop_t, z0),
            (r1 + hoop_t, z1),
            (r1 - 0.002, z1),
        ]
        parts.append(add_lathe(f"{prefix}_hoop_{hi}", h_prof, segs=segs,
                               mat="wrought_iron", smooth_deg=45.0, cap_bottom=False, cap_top=False))
        # Forged overlap rivets on front-side seam
        if detailed:
            rm = 0.5 * (r0 + r1) + hoop_t + 0.003
            zm = 0.5 * (z0 + z1)
            for ra in (-0.06, 0.06):
                parts.append(add_ico(f"{prefix}_riv_{hi}_{ra}", 0.006, 0.006, 0.006,
                                     loc=(rm * math.sin(ra), -rm * math.cos(ra), zm),
                                     subdiv=1, mat="wrought_iron"))

    # Protruding turned wooden bung plug & collar on belly (-Y)
    bung_z = height * 0.50
    bung_y = -r_belly
    parts.append(add_cylinder(
        f"{prefix}_bung_ring", 0.036, 0.036, 0.018, segs=12,
        loc=(0.0, bung_y - 0.004, bung_z), rot=(math.radians(90), 0, 0), mat="wrought_iron"
    ))
    parts.append(add_cylinder(
        f"{prefix}_bung", 0.026, 0.021, 0.046, segs=12,
        loc=(0.0, bung_y - 0.020, bung_z), rot=(math.radians(90), 0, 0), mat="oak_dark", bevel=0.004
    ))

    # Small wooden vent spile peg & plank bevel accents on top head
    if detailed:
        parts.append(add_cylinder(
            f"{prefix}_spile", 0.011, 0.008, 0.032, segs=8,
            loc=(r_end * 0.35, -r_end * 0.25, height - chime_d + 0.014), mat="oak_dark"
        ))
        for px in (-0.12, 0.0, 0.12):
            chord = 2.0 * math.sqrt(max(0.01, (r_end - rim_t - 0.01) ** 2 - px * px))
            parts.append(add_box(f"{prefix}_headseam_{px}", (0.006, chord, 0.005),
                                 loc=(px, 0.0, height - chime_d + 0.002), mat="oak_dark"))

    barrel = join_parts(parts, prefix, uv_scale=1.15)
    barrel.rotation_euler = rot
    barrel.location = loc
    return barrel


def build_oak_barrel():
    reset_scene()
    barrel = build_barrel_parts("OakBarrel", height=1.02, r_belly=0.38, r_end=0.30,
                                n_hoops=6, segs=28, detailed=True)
    finalize_and_export(
        [barrel], "oak_barrel.glb", uv_scale=1.1, bake_ao=True,
        ao_distance=1.2, ao_lift=0.46, preview_name="oak_barrel.png", preview_elev=22.0
    )


# ---------------------------------------------------------------------------
# 7. wine_cart.glb — Rustic Tuscan Two-Wheel Harvest Wine Cart
# ---------------------------------------------------------------------------

def _build_spoked_wheel(name, radius=0.58, x_pos=0.70, y_pos=0.22, n_spokes=12):
    """Build a 12-spoke wooden Tuscan harvest wheel with forged iron tire touching z = 0.0."""
    parts = []
    cz = radius
    # Turned wooden hub centered along X
    hub_prof = [
        (0.055, -0.075), (0.078, -0.060), (0.095, -0.035),
        (0.098, 0.000), (0.095, 0.035), (0.078, 0.060), (0.052, 0.075),
    ]
    parts.append(add_lathe(f"{name}_hub", hub_prof, segs=14,
                           loc=(x_pos, y_pos, cz), rot=(0, math.radians(90), 0), mat="oak_dark"))
    # Iron hub bands & axle cap
    for dx in (-0.056, 0.056):
        parts.append(add_cylinder(f"{name}_hband_{dx}", 0.082, 0.082, 0.022, segs=14,
                                  loc=(x_pos + dx, y_pos, cz), rot=(0, math.radians(90), 0), mat="wrought_iron"))
    parts.append(add_cylinder(f"{name}_cap", 0.034, 0.028, 0.175, segs=10,
                              loc=(x_pos, y_pos, cz), rot=(0, math.radians(90), 0), mat="wrought_iron"))

    # 12 Tapered Wooden Spokes radiating cleanly from hub to wooden felloe
    r_inner_felloe = radius - 0.068
    for i in range(n_spokes):
        a = 2.0 * math.pi * i / n_spokes
        cy_s = math.cos(a)
        sz_s = math.sin(a)
        p0 = (x_pos, y_pos + cy_s * 0.085, cz + sz_s * 0.085, 0.021)
        p1 = (x_pos, y_pos + cy_s * (r_inner_felloe + 0.015), cz + sz_s * (r_inner_felloe + 0.015), 0.016)
        parts.append(add_tube(f"{name}_sp_{i}", [p0, p1], segs=6, mat="oak_wood"))

    # Wooden Felloe Rim (square-profiled ring around X axis)
    bm_f = bmesh.new()
    segs_w = 18
    r_f0 = radius - 0.070
    r_f1 = radius - 0.014
    hw = 0.032
    f_rings = []
    for i in range(segs_w):
        a = 2.0 * math.pi * i / segs_w
        ca, sa = math.cos(a), math.sin(a)
        f_rings.append([
            bm_f.verts.new((x_pos - hw, y_pos + r_f0 * ca, cz + r_f0 * sa)),
            bm_f.verts.new((x_pos + hw, y_pos + r_f0 * ca, cz + r_f0 * sa)),
            bm_f.verts.new((x_pos + hw, y_pos + r_f1 * ca, cz + r_f1 * sa)),
            bm_f.verts.new((x_pos - hw, y_pos + r_f1 * ca, cz + r_f1 * sa)),
        ])
    for i in range(segs_w):
        ni = (i + 1) % segs_w
        for j in range(4):
            nj = (j + 1) % 4
            bm_f.faces.new((f_rings[i][j], f_rings[ni][j], f_rings[ni][nj], f_rings[i][nj]))
    parts.append(make_mesh_obj(f"{name}_felloe", bm_f, "oak_wood", smooth_angle_deg=35.0))

    # Forged Wrought-Iron Outer Tire Band touching z = 0.0 cleanly!
    bm_t = bmesh.new()
    r_t0 = radius - 0.016
    r_t1 = radius
    ht = 0.035
    t_rings = []
    for i in range(segs_w):
        a = 2.0 * math.pi * i / segs_w
        ca, sa = math.cos(a), math.sin(a)
        t_rings.append([
            bm_t.verts.new((x_pos - ht, y_pos + r_t0 * ca, cz + r_t0 * sa)),
            bm_t.verts.new((x_pos + ht, y_pos + r_t0 * ca, cz + r_t0 * sa)),
            bm_t.verts.new((x_pos + ht, y_pos + r_t1 * ca, cz + r_t1 * sa)),
            bm_t.verts.new((x_pos - ht, y_pos + r_t1 * ca, cz + r_t1 * sa)),
        ])
    for i in range(segs_w):
        ni = (i + 1) % segs_w
        for j in range(4):
            nj = (j + 1) % 4
            bm_t.faces.new((t_rings[i][j], t_rings[ni][j], t_rings[ni][nj], t_rings[i][nj]))
    parts.append(make_mesh_obj(f"{name}_tire", bm_t, "wrought_iron", smooth_angle_deg=35.0))
    return parts


def _add_curved_grape_leaf(name, loc, yaw, tilt=0.42, span=0.145, mat="grape_leaf"):
    """Curved 3D botanical grape-leaf spray mapped cleanly to [0..1]x[0..1] cutout UVs."""
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.verify()
    # 2x2 arched quad grid (v=0 at petiole attachment, v=1 at serrated leaf tip)
    grid_v = []
    for iv, vf in enumerate((0.0, 0.5, 1.0)):
        row = []
        for iu, uf in enumerate((0.0, 0.5, 1.0)):
            lx = (uf - 0.5) * span
            ly = vf * span * 1.05
            # Gentle downward leaf arch + subtle midrib V-cup
            lz = math.sin(vf * math.pi) * span * 0.16 - abs(uf - 0.5) * span * 0.10 - vf * vf * span * 0.14
            row.append(bm.verts.new((lx, ly, lz)))
        grid_v.append(row)

    uvs = (0.0, 0.5, 1.0)
    for iv in range(2):
        for iu in range(2):
            f = bm.faces.new((
                grid_v[iv][iu], grid_v[iv][iu + 1],
                grid_v[iv + 1][iu + 1], grid_v[iv + 1][iu],
            ))
            f.loops[0][uv_l].uv = (uvs[iu], uvs[iv])
            f.loops[1][uv_l].uv = (uvs[iu + 1], uvs[iv])
            f.loops[2][uv_l].uv = (uvs[iu + 1], uvs[iv + 1])
            f.loops[3][uv_l].uv = (uvs[iu], uvs[iv + 1])

    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=180.0)
    obj.location = loc
    # Local +Y points radially outward at angle `yaw` around Z, tilted outward by `tilt`
    obj.rotation_euler = (-tilt, 0.0, yaw - math.pi * 0.5)
    return obj


def _build_harvest_grape_basket(prefix, loc, grape_mat="grape_purple", accent_mat=None, seed=0):
    """Woven Tuscan harvest basket overflowing with sculpted grape clusters & [0..1] UV vine leaves."""
    parts = []
    bx, by, bz = loc
    b_prof = [
        (0.0, 0.00), (0.180, 0.00), (0.200, 0.08), (0.222, 0.20),
        (0.242, 0.32), (0.252, 0.35), (0.220, 0.35), (0.200, 0.24),
        (0.175, 0.06), (0.0, 0.05),
    ]
    b_body = add_lathe(f"{prefix}_body", b_prof, segs=16, loc=(bx, by, bz),
                       mat="wicker_basket", smooth_deg=45.0, cap_bottom=False, cap_top=False)
    box_uv_project(b_body, scale=1.5)
    parts.append(b_body)

    b_rim = add_torus_ring(f"{prefix}_rim", 0.240, 0.022, major_segs=16, minor_segs=6,
                           loc=(bx, by, bz + 0.35), mat="wicker_basket")
    box_uv_project(b_rim, scale=1.8)
    parts.append(b_rim)

    for sx_h in (-1.0, 1.0):
        h_pts = [
            (bx + sx_h * 0.235, by - 0.06, bz + 0.34, 0.014),
            (bx + sx_h * 0.265, by - 0.03, bz + 0.42, 0.014),
            (bx + sx_h * 0.265, by + 0.03, bz + 0.42, 0.014),
            (bx + sx_h * 0.235, by + 0.06, bz + 0.34, 0.014),
        ]
        parts.append(add_tube(f"{prefix}_handle_{sx_h}", h_pts, segs=5, mat="wicker_basket"))

    mound = add_uv_sphere(f"{prefix}_mound", 0.210, 0.210, 0.145,
                          loc=(bx, by, bz + 0.315), segs=12, rings=8, mat=grape_mat)
    box_uv_project(mound, scale=1.6)
    parts.append(mound)

    golden = 2.3999632
    for i in range(26):
        u = (i + 0.5) / 26.0
        ang = i * golden + seed * 1.7
        rad = 0.220 * math.sqrt(u)
        gz = bz + 0.335 + 0.150 * (1.0 - u * 0.76) + 0.018 * math.sin(i * 2.3 + seed)
        if i > 19:
            rad = 0.238 + 0.026 * ((i - 19) / 7.0)
            gz = bz + 0.345 - 0.048 * ((i - 19) / 7.0)
        gx = bx + rad * math.cos(ang)
        gy = by + rad * math.sin(ang)
        br = 0.037 + 0.009 * math.sin(i * 1.9 + seed)
        b_mat = accent_mat if (accent_mat and (i % 5 == 3)) else grape_mat
        berry = add_ico(f"{prefix}_g_{i}", br, br, br * 1.12,
                        loc=(gx, gy, gz), subdiv=1, mat=b_mat)
        box_uv_project(berry, scale=2.0)
        parts.append(berry)

    for li in range(4):
        la = li * (math.pi * 0.5) + 0.42 + seed * 0.6
        lx = bx + 0.175 * math.cos(la)
        ly = by + 0.175 * math.sin(la)
        parts.append(_add_curved_grape_leaf(
            f"{prefix}_leaf_{li}", (lx, ly, bz + 0.375), yaw=la, tilt=0.38, span=0.14
        ))
    return parts


def _build_oblong_harvest_pannier(prefix, loc, yaw=0.0, primary_mat="grape_purple",
                                  secondary_mat="grape_green", seed=0):
    """
    Sculpted oblong woven `"wicker_basket"` Tuscan harvest grape pannier (`cesta da vendemmia`)
    with braided wicker rim, horizontal rib bands, twisted handles, and overflowing mixed
    `"grape_purple"` & `"grape_green"` grape clusters!
    """
    bx, by, bz = loc
    ca_y, sa_y = math.cos(yaw), math.sin(yaw)

    def _to_world(lx, ly, lz):
        return (bx + lx * ca_y - ly * sa_y, by + lx * sa_y + ly * ca_y, bz + lz)

    parts = []
    # 1. Tapered oval/oblong woven wicker pannier shell (rx_top=0.235, ry_top=0.155, h=0.33)
    bm_p = bmesh.new()
    n_seg = 20
    layers = [
        (0.00, 0.175, 0.115),
        (0.10, 0.196, 0.130),
        (0.22, 0.218, 0.144),
        (0.33, 0.236, 0.156),
    ]
    out_r, in_r = [], []
    wall = 0.022
    for zl, rx, ry in layers:
        o_ring, i_ring = [], []
        for k in range(n_seg):
            a = 2.0 * math.pi * k / n_seg
            # Superellipse rounded-oblong harvest pannier contour
            ca, sa = math.cos(a), math.sin(a)
            ex = math.copysign(abs(ca) ** 0.82, ca)
            ey = math.copysign(abs(sa) ** 0.82, sa)
            o_ring.append(bm_p.verts.new(_to_world(ex * rx, ey * ry, zl)))
            i_ring.append(bm_p.verts.new(_to_world(ex * (rx - wall), ey * (ry - wall), max(0.04, zl))))
        out_r.append(o_ring)
        in_r.append(i_ring)

    for li in range(len(layers) - 1):
        for k in range(n_seg):
            nk = (k + 1) % n_seg
            bm_p.faces.new((out_r[li][k], out_r[li][nk], out_r[li + 1][nk], out_r[li + 1][k]))
            bm_p.faces.new((in_r[li][nk], in_r[li][k], in_r[li + 1][k], in_r[li + 1][nk]))
    for k in range(n_seg):
        nk = (k + 1) % n_seg
        bm_p.faces.new((out_r[-1][k], out_r[-1][nk], in_r[-1][nk], in_r[-1][k]))
    bm_p.faces.new(list(reversed(out_r[0])))
    bm_p.faces.new(in_r[0])
    pan_body = make_mesh_obj(f"{prefix}_body", bm_p, "wicker_basket", smooth_angle_deg=48.0)
    box_uv_project(pan_body, scale=1.55)
    parts.append(pan_body)

    # Braided top wicker rim & mid-body woven band
    for band_z, brx, bry, tr in [(0.332, 0.232, 0.153, 0.020), (0.18, 0.212, 0.140, 0.011)]:
        rim_pts = []
        for k in range(n_seg + 1):
            a = 2.0 * math.pi * (k % n_seg) / n_seg
            ca, sa = math.cos(a), math.sin(a)
            ex = math.copysign(abs(ca) ** 0.82, ca)
            ey = math.copysign(abs(sa) ** 0.82, sa)
            wx, wy, wz = _to_world(ex * brx, ey * bry, band_z)
            rim_pts.append((wx, wy, wz, tr))
        parts.append(add_tube(f"{prefix}_band_{band_z:.2f}", rim_pts, segs=6, mat="wicker_basket", cap=False))

    # Twin woven ear handles at +/-X ends of the oblong pannier
    for sx_h in (-1.0, 1.0):
        h_pts = []
        for lx_h, ly_h, lz_h in [
            (sx_h * 0.228, -0.048, 0.325),
            (sx_h * 0.258, -0.026, 0.405),
            (sx_h * 0.258,  0.026, 0.405),
            (sx_h * 0.228,  0.048, 0.325),
        ]:
            wx, wy, wz = _to_world(lx_h, ly_h, lz_h)
            h_pts.append((wx, wy, wz, 0.014))
        parts.append(add_tube(f"{prefix}_handle_{sx_h:+.0f}", h_pts, segs=5, mat="wicker_basket"))

    # 2. Twin Mounded Grape Cluster Domes + 30 Plump Purple & Golden-Green Berries + Vine Stems & Leaves!
    for m_off, m_mat, m_rx in [(-0.065, primary_mat, 0.145), (0.085, secondary_mat, 0.125)]:
        mx, my, mz = _to_world(m_off, 0.0, 0.315)
        m_sphere = add_uv_sphere(
            f"{prefix}_mound_{m_off:+.2f}", m_rx, 0.122, 0.125,
            loc=(mx, my, mz), rot=(0, 0, yaw), segs=12, rings=8, mat=m_mat,
        )
        box_uv_project(m_sphere, scale=1.6)
        parts.append(m_sphere)

    golden = 2.3999632
    for i in range(30):
        u = (i + 0.5) / 30.0
        ang = i * golden + seed * 1.9
        rad = math.sqrt(u)
        lx_g = rad * 0.215 * math.cos(ang)
        ly_g = rad * 0.142 * math.sin(ang)
        lz_g = 0.325 + 0.145 * (1.0 - u * 0.75) + 0.016 * math.sin(i * 2.1 + seed)
        # Cascading side bunch spilling slightly over the front/rear wicker rim!
        if i >= 23:
            k_sp = (i - 23) / 7.0
            lx_g = -0.10 + 0.18 * k_sp
            ly_g = (0.152 + 0.022 * math.sin(k_sp * math.pi)) * (1.0 if (seed % 2 == 0) else -1.0)
            lz_g = 0.340 - 0.065 * k_sp
        g_mat = secondary_mat if (lx_g > 0.035) else primary_mat
        wx, wy, wz = _to_world(lx_g, ly_g, lz_g)
        br = 0.036 + 0.008 * math.sin(i * 1.7 + seed)
        berry = add_ico(f"{prefix}_berry_{i:02d}", br, br, br * 1.13,
                        loc=(wx, wy, wz), subdiv=1, mat=g_mat)
        box_uv_project(berry, scale=2.0)
        parts.append(berry)

    # Woody green-brown grape cluster rachis stems ("grape_stem") peeking at cluster crowns
    for sx_st in (-0.06, 0.08):
        p0 = _to_world(sx_st, 0.0, 0.44)
        p1 = _to_world(sx_st + 0.025, 0.018, 0.50)
        parts.append(add_tube(f"{prefix}_stem_{sx_st:+.2f}",
                              [(*p0, 0.008), (*p1, 0.005)], segs=5, mat="grape_stem"))

    for li, la_loc in enumerate((0.35, 1.35, 2.55, 4.35)):
        la = la_loc + yaw
        lx_l = 0.165 * math.cos(la_loc)
        ly_l = 0.112 * math.sin(la_loc)
        wx, wy, wz = _to_world(lx_l, ly_l, 0.365)
        parts.append(_add_curved_grape_leaf(
            f"{prefix}_leaf_{li}", (wx, wy, wz), yaw=la, tilt=0.40, span=0.135
        ))
    return parts


def build_wine_cart():
    reset_scene()
    parts = []

    # Length = 2.9m (y = -1.75..+1.15), Width = 1.55m (x = -0.775..+0.775), ground z = 0, facing -Y
    wheel_r = 0.58
    axle_y = 0.22
    axle_z = wheel_r

    # 1. Two Large 12-Spoke Wooden Wheels with Iron Rims
    parts.extend(_build_spoked_wheel("CartWheelL", radius=wheel_r, x_pos=-0.695, y_pos=axle_y, n_spokes=12))
    parts.extend(_build_spoked_wheel("CartWheelR", radius=wheel_r, x_pos=0.695, y_pos=axle_y, n_spokes=12))

    # Heavy timber axle beam & bolster brackets
    parts.append(add_box("CartAxle", (1.36, 0.11, 0.11), loc=(0, axle_y, axle_z), mat="oak_dark", bevel=0.010))
    for sx_b in (-0.48, 0.48):
        parts.append(add_box(f"CartBolster_{sx_b}", (0.10, 0.22, 0.09),
                             loc=(sx_b, axle_y, axle_z + 0.06), mat="oak_dark", bevel=0.008))
        parts.append(add_box(f"CartAxleStrap_{sx_b}", (0.12, 0.14, 0.14),
                             loc=(sx_b, axle_y, axle_z + 0.01), mat="wrought_iron", bevel=0.005))

    # 2. Twin Longitudinal Frame Beams & Front Pulling Shafts extending to y = -1.75m!
    # Total span: y = -1.75 (shaft tips) to y = +1.15 (rear rail) == 2.90m!
    bed_z = 0.69
    for sx_s in (-0.48, 0.48):
        # Continuous main sill beam under bed tapering forward into curved pulling shaft
        shaft_pts = [
            (sx_s, 1.12, bed_z - 0.04, 0.042, 0.045),
            (sx_s, -0.58, bed_z - 0.04, 0.042, 0.045),
            (sx_s * 0.90, -1.10, bed_z - 0.02, 0.036, 0.040),
            (sx_s * 0.78, -1.52, bed_z + 0.03, 0.031, 0.033),
            (sx_s * 0.75, -1.75, bed_z + 0.06, 0.026, 0.028),
        ]
        parts.append(add_elliptical_tube(f"CartShaft_{sx_s}", shaft_pts, segs=8, mat="oak_dark", smooth_deg=35.0))
        # Iron harness tip collar & pull ring
        parts.append(add_torus_ring(f"CartRing_{sx_s}", 0.042, 0.009, major_segs=12, minor_segs=6,
                                    loc=(sx_s * 0.75, -1.73, bed_z + 0.03), rot=(math.radians(90), 0, 0),
                                    mat="wrought_iron"))
        # Authentic Tuscan parked front prop legs (puntelli) touching z = 0.0 cleanly!
        parts.append(add_box(f"CartPropLeg_{sx_s}", (0.055, 0.055, bed_z - 0.04),
                             loc=(sx_s * 0.92, -1.04, (bed_z - 0.04) * 0.5),
                             rot=(math.radians(4), 0, 0), mat="oak_dark", bevel=0.006))
        parts.append(add_box(f"CartPropFoot_{sx_s}", (0.09, 0.12, 0.03),
                             loc=(sx_s * 0.92, -1.06, 0.015), mat="wrought_iron", bevel=0.004))

    # Transverse crossbeams under plank bed + shaft tie bar
    for cy in (-0.52, -0.04, 0.44, 0.98):
        parts.append(add_box(f"CartCross_{cy}", (1.16, 0.075, 0.065),
                             loc=(0, cy, bed_z - 0.035), mat="oak_dark", bevel=0.006))
    parts.append(add_box("CartShaftBar", (0.86, 0.06, 0.055),
                         loc=(0, -1.06, bed_z - 0.02), mat="oak_dark", bevel=0.006))

    # 3. Wooden Plank Bed (x = -0.58..+0.58, y = -0.60..+1.14, top surface z = 0.725)
    n_planks = 7
    plank_w = 1.14 / n_planks
    for pi in range(n_planks):
        px = -0.57 + plank_w * (pi + 0.5)
        parts.append(add_box(f"CartPlank_{pi}", (plank_w - 0.010, 1.74, 0.036),
                             loc=(px, 0.27, bed_z + 0.018), mat="oak_wood", bevel=0.005))

    # 4. Slatted Wooden Side Rails & Front/Rear Headboards (z = 0.72..1.20)
    rail_h = 0.47
    for sx_r in (-1.0, 1.0):
        # 4 slightly outward-splayed side stakes
        for sy_p in (-0.56, -0.02, 0.52, 1.08):
            parts.append(add_box(f"CartPost_{sx_r}_{sy_p}", (0.052, 0.052, rail_h),
                                 loc=(sx_r * 0.565, sy_p, bed_z + 0.02 + rail_h * 0.5),
                                 rot=(0, sx_r * math.radians(-5), 0), mat="oak_dark", bevel=0.005))
        # Upper & mid side rail planks
        for rz_o, x_off in [(0.19, 0.575), (0.42, 0.595)]:
            parts.append(add_box(f"CartSideRail_{sx_r}_{rz_o}", (0.032, 1.72, 0.095),
                                 loc=(sx_r * x_off, 0.26, bed_z + rz_o),
                                 rot=(0, sx_r * math.radians(-5), 0), mat="oak_wood", bevel=0.005))
        # Corner iron brackets
        for sy_b in (-0.56, 1.08):
            parts.append(add_box(f"CartBracket_{sx_r}_{sy_b}", (0.072, 0.072, 0.075),
                                 loc=(sx_r * 0.59, sy_b, bed_z + 0.42), mat="wrought_iron", bevel=0.004))

    # Front (-0.58) & Rear (+1.12) slatted gate rails
    for ey in (-0.58, 1.12):
        for rz_o in (0.16, 0.34):
            parts.append(add_box(f"CartEndRail_{ey}_{rz_o}", (1.16, 0.034, 0.11),
                                 loc=(0, ey, bed_z + rz_o), mat="oak_wood", bevel=0.005))

    # 5. Loaded Cargo: Twin Reclining Oak Wine Barrels on Wooden Cradles (mid-bed y = -0.02..+0.76)
    bed_top = bed_z + 0.036
    b_len = 0.78
    b_belly = 0.252
    b_end = 0.202
    for bx_c in (-0.275, 0.275):
        for cy_ch in (0.14, 0.60):
            chock = add_box(f"CartChock_{bx_c}_{cy_ch}", (0.42, 0.065, 0.065),
                            loc=(bx_c, cy_ch, bed_top + 0.032), mat="oak_dark", bevel=0.006)
            box_uv_project(chock, scale=1.2)
            parts.append(chock)
        # Reclining oak barrel oriented along Y (rot X = 90 deg puts barrel +Z along -Y)
        b_obj = build_barrel_parts(
            f"CartBarrel_{bx_c}", height=b_len, r_belly=b_belly, r_end=b_end,
            n_hoops=4, segs=14,
            loc=(bx_c, -0.02 + b_len, bed_top + b_belly + 0.02),
            rot=(math.radians(90), math.radians(25 if bx_c < 0 else -25), 0),
            detailed=False
        )
        parts.append(b_obj)

    # 6. Front Harvest Baskets + 2 Woven "wicker_basket" Harvest Grape Panniers Mounded with
    #    "grape_purple" & "grape_green" Clusters Alongside the Oak Wine Barrels!
    front_riser = add_box("CartFrontDunnagePlank", (1.04, 0.42, 0.068),
                          loc=(0.0, -0.32, bed_top + 0.034), mat="oak_wood", bevel=0.006)
    rear_riser = add_box("CartRearPannierBench", (1.04, 0.34, 0.088),
                         loc=(0.0, 0.94, bed_top + 0.044), mat="oak_wood", bevel=0.006)
    box_uv_project(front_riser, scale=1.1)
    box_uv_project(rear_riser, scale=1.1)
    parts.extend([front_riser, rear_riser])

    parts.extend(_build_harvest_grape_basket(
        "CartBasketPurple", (-0.27, -0.32, bed_top + 0.068),
        grape_mat="grape_purple", accent_mat="grape_green", seed=1,
    ))
    parts.extend(_build_harvest_grape_basket(
        "CartBasketGreen", (0.27, -0.32, bed_top + 0.068),
        grape_mat="grape_green", accent_mat="grape_purple", seed=7,
    ))

    # 2 Oblong Woven Wicker Harvest Grape Panniers alongside the rear of the oak wine barrels!
    parts.extend(_build_oblong_harvest_pannier(
        "CartPannierLeft", (-0.28, 0.94, bed_top + 0.088), yaw=math.radians(-4.0),
        primary_mat="grape_green", secondary_mat="grape_purple", seed=13,
    ))
    parts.extend(_build_oblong_harvest_pannier(
        "CartPannierRight", (0.28, 0.94, bed_top + 0.088), yaw=math.radians(5.0),
        primary_mat="grape_purple", secondary_mat="grape_green", seed=29,
    ))

    for o in parts:
        if o is not None and o.type == "MESH" and not o.data.uv_layers:
            box_uv_project(o, scale=0.95)

    cart = join_parts(parts, "TuscanWineCart", uv_scale=0.95)
    finalize_and_export(
        [cart], "wine_cart.glb", uv_scale=0.85, bake_ao=True,
        ao_distance=2.2, ao_lift=0.48, preview_name="wine_cart.png", preview_elev=22.0
    )


# ---------------------------------------------------------------------------
# 8. rowboat.glb — Classic Curved Wooden Lakeside Rowboat
# ---------------------------------------------------------------------------

def _hull_half_beam(u):
    """
    u in [0, 1] from bow (y = -2.10) to transom stern (y = +2.10).
    Pinched graceful bow (0 at u=0), full max beam 0.725m near midships (u≈0.46),
    gracefully narrowed transom stern (half-beam ≈ 0.44m at u=1).
    """
    if u <= 0.0:
        return 0.0
    # Smooth classic Whitehall / lake skiff beam curve
    bow_curve = math.sin(min(1.0, u / 0.52) * math.pi * 0.5) ** 0.82
    stern_taper = 1.0 - 0.39 * max(0.0, (u - 0.48) / 0.52) ** 1.65
    return 0.725 * bow_curve * stern_taper


def _hull_keel_z(u):
    """Keel rocker curve: deepest -0.25m midships, sweeping cleanly up at bow & stern."""
    rocker_bow = 0.34 * max(0.0, (0.22 - u) / 0.22) ** 2.1
    rocker_stern = 0.16 * max(0.0, (u - 0.70) / 0.30) ** 1.8
    return -0.245 + rocker_bow + rocker_stern


def _hull_sheer_z(u):
    """Classic graceful sheerline: lowest +0.34m amidships, sweeping up to +0.52m bow & +0.44m stern."""
    d = u - 0.52
    if d < 0:
        return 0.34 + 0.18 * ((-d) / 0.52) ** 1.9
    return 0.34 + 0.10 * (d / 0.48) ** 1.8


def _hull_cross_section(u, s, inset=0.0):
    """
    Cross section point (x, z) for s in [-1..+1] (port sheer -> keel -> starboard sheer).
    """
    hb = max(0.0, _hull_half_beam(u) - inset)
    zk = _hull_keel_z(u) + inset * 0.85
    zs = _hull_sheer_z(u)
    abs_s = abs(s)
    sign_s = 1.0 if s >= 0 else -1.0
    # Rounded wineglass / classic skiff bilge profile
    x = sign_s * hb * (math.sin(abs_s * math.pi * 0.5) ** 0.76)
    z = zk + (zs - zk) * (abs_s ** 1.62)
    return x, z


def build_rowboat():
    reset_scene()
    parts = []

    y_bow = -2.08
    y_stern = 2.06
    n_st = 22
    n_sec = 10  # 11 vertices across from port (-1) through keel (0) to starboard (+1)
    wall_t = 0.032

    # 1. Double-Walled Solid Curved Wooden Hull Planking + Transom Stern (oak_wood)
    bm = bmesh.new()
    out_stations = []
    in_stations = []

    for i in range(n_st + 1):
        u = i / float(n_st)
        y = y_bow + (y_stern - y_bow) * u
        o_ring, i_ring = [], []
        for j in range(n_sec + 1):
            s = (j / float(n_sec)) * 2.0 - 1.0
            ox, oz = _hull_cross_section(u, s, inset=0.0)
            ix, iz = _hull_cross_section(u, s, inset=wall_t)
            # Bow stem pinch: fuse bow ring cleanly along x=0
            if i == 0:
                ox, ix = 0.0, 0.0
                # Slight bow rake forward at sheer
                y_cur = y - 0.05 * (abs(s) ** 1.5)
                o_ring.append(bm.verts.new((0.0, y_cur, oz)))
                i_ring.append(bm.verts.new((0.0, y_cur + 0.045, max(oz - 0.01, iz))))
            else:
                # Slight stern transom rake aft at top
                y_cur = y + (0.06 * abs(s) if i == n_st else 0.0)
                o_ring.append(bm.verts.new((ox, y_cur, oz)))
                i_ring.append(bm.verts.new((ix, y_cur - (0.035 if i == n_st else 0.0), iz)))
        out_stations.append(o_ring)
        in_stations.append(i_ring)

    # Outer & inner hull skin quads
    for i in range(n_st):
        for j in range(n_sec):
            bm.faces.new((out_stations[i][j], out_stations[i + 1][j],
                          out_stations[i + 1][j + 1], out_stations[i][j + 1]))
            bm.faces.new((in_stations[i][j + 1], in_stations[i + 1][j + 1],
                          in_stations[i + 1][j], in_stations[i][j]))

    # Sheer gunwale top rim connecting outer and inner skin along port (j=0) and starboard (j=n_sec)
    for i in range(n_st):
        bm.faces.new((out_stations[i][0], in_stations[i][0], in_stations[i + 1][0], out_stations[i + 1][0]))
        bm.faces.new((out_stations[i + 1][n_sec], in_stations[i + 1][n_sec],
                      in_stations[i][n_sec], out_stations[i][n_sec]))

    # Bow stem cap
    for j in range(n_sec):
        bm.faces.new((out_stations[0][j + 1], in_stations[0][j + 1], in_stations[0][j], out_stations[0][j]))

    # Solid Stern Transom Plate closing both outer and inner stern edges cleanly
    bm.faces.new(list(reversed(out_stations[-1])))
    bm.faces.new(in_stations[-1])
    # Top edge of transom
    bm.faces.new((out_stations[-1][0], out_stations[-1][-1], in_stations[-1][-1], in_stations[-1][0]))

    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
    parts.append(make_mesh_obj("BoatHull", bm, "oak_wood", smooth_angle_deg=42.0))

    # 2. External Oak Keel Spine (down to z = -0.26m) curving up into Bow Stempost
    keel_pts = []
    for k in range(16):
        u = k / 15.0
        y = y_bow + (y_stern - y_bow) * u
        zk = _hull_keel_z(u) - 0.015
        keel_pts.append((0.0, y, zk, 0.024, 0.032))
    # Continue keel spine upward along raked bow stempost
    keel_pts.insert(0, (0.0, y_bow - 0.03, _hull_sheer_z(0.0) + 0.01, 0.022, 0.028))
    parts.append(add_elliptical_tube("BoatKeel", keel_pts, segs=8, mat="oak_dark", smooth_deg=45.0))

    # 3. Continuous Curved Gunwale Trim Rails (port & starboard, oak_dark)
    for side in (-1.0, 1.0):
        gw_pts = []
        for i in range(n_st + 1):
            u = i / float(n_st)
            y = y_bow + (y_stern - y_bow) * u
            gx, gz = _hull_cross_section(u, side, inset=0.008)
            if i == 0:
                y -= 0.05
            elif i == n_st:
                y += 0.06
            gw_pts.append((gx, y, gz + 0.012, 0.026, 0.022))
        parts.append(add_elliptical_tube(f"BoatGunwale_{side}", gw_pts, segs=8, mat="oak_dark", smooth_deg=45.0))

    # Transom top rail trim
    tx_l, tz_l = _hull_cross_section(1.0, -1.0, inset=0.008)
    tx_r, tz_r = _hull_cross_section(1.0, 1.0, inset=0.008)
    parts.append(add_tube("BoatTransomTrim",
                          [(tx_l, y_stern + 0.05, tz_l + 0.012, 0.022),
                           (tx_r, y_stern + 0.05, tz_r + 0.012, 0.022)],
                          segs=6, mat="oak_dark"))

    # 4. Seven Curved Steam-Bent Interior Ribs (oak_dark) hugging inside hull
    for u_rib in (0.18, 0.30, 0.42, 0.54, 0.66, 0.78, 0.89):
        y_r = y_bow + (y_stern - y_bow) * u_rib
        rib_pts = []
        for j in range(11):
            s = (j / 10.0) * 2.0 - 1.0
            rx, rz = _hull_cross_section(u_rib, s, inset=wall_t + 0.006)
            rib_pts.append((rx, y_r, rz, 0.014, 0.018))
        parts.append(add_elliptical_tube(f"BoatRib_{u_rib:.2f}", rib_pts, segs=6, mat="oak_dark", smooth_deg=45.0))

    # 5. Slatted Wooden Floor Duckboards resting in the bilge
    for fx in (-0.22, -0.11, 0.0, 0.11, 0.22):
        f_len = 2.65 - abs(fx) * 2.2
        parts.append(add_box(f"BoatFloor_{fx}", (0.085, f_len, 0.022),
                             loc=(fx, 0.15, -0.145 + abs(fx) * 0.10), mat="oak_wood", bevel=0.004))

    # 6. Three Wooden Thwart Benches (bow breasthook seat, midship rowing bench, stern bench)
    bench_specs = [
        ("BowBench", 0.19, 0.36, 0.26),
        ("MidBench", 0.49, 0.30, 0.21),
        ("SternBench", 0.86, 0.44, 0.25),
    ]
    for bname, ub, b_depth, bz in bench_specs:
        by = y_bow + (y_stern - y_bow) * ub
        # Compute interior hull width at this height
        t_h = max(0.2, min(0.95, (bz - _hull_keel_z(ub)) / max(0.1, _hull_sheer_z(ub) - _hull_keel_z(ub))))
        s_est = t_h ** (1.0 / 1.62)
        bw, _ = _hull_cross_section(ub, s_est, inset=wall_t + 0.015)
        parts.append(add_box(bname, (bw * 2.0, b_depth, 0.036),
                             loc=(0.0, by, bz), mat="oak_wood", bevel=0.006))
        # Dark oak side hanging knee supports under each bench
        for sx_k in (-1.0, 1.0):
            parts.append(add_box(f"{bname}_knee_{sx_k}", (0.045, b_depth * 0.85, 0.08),
                                 loc=(sx_k * (bw - 0.03), by, bz - 0.05), mat="oak_dark", bevel=0.004))

    # 7. Antique Bronze Oarlocks & Bow Mooring Ring
    u_oar = 0.58
    y_oar = y_bow + (y_stern - y_bow) * u_oar
    for side in (-1.0, 1.0):
        ox, oz = _hull_cross_section(u_oar, side, inset=0.008)
        # Socket plate & stem
        parts.append(add_box(f"BoatOarPlate_{side}", (0.048, 0.095, 0.018),
                             loc=(ox, y_oar, oz + 0.025), mat="antique_bronze", bevel=0.003))
        parts.append(add_cylinder(f"BoatOarStem_{side}", 0.010, 0.010, 0.055, segs=8,
                                  loc=(ox, y_oar, oz + 0.055), mat="antique_bronze"))
        # U-shaped oarlock horn
        horn_pts = [
            (ox, y_oar - 0.042, oz + 0.125, 0.008),
            (ox, y_oar - 0.036, oz + 0.088, 0.009),
            (ox, y_oar, oz + 0.075, 0.010),
            (ox, y_oar + 0.036, oz + 0.088, 0.009),
            (ox, y_oar + 0.042, oz + 0.125, 0.008),
        ]
        parts.append(add_tube(f"BoatOarHorn_{side}", horn_pts, segs=6, mat="antique_bronze"))

    # Bow bronze mooring ring
    parts.append(add_torus_ring("BoatBowRing", 0.045, 0.009, major_segs=14, minor_segs=6,
                                loc=(0.0, y_bow - 0.06, _hull_sheer_z(0.0) - 0.03),
                                rot=(0, math.radians(90), 0), mat="antique_bronze"))

    # 8. Two Sculpted Wooden Oars resting neatly inside across the benches
    def _build_oar(oname, loc, rot):
        o_parts = []
        # Turned grip & slender tapered shaft along Y (-1.15..+0.48)
        shaft_prof = [
            (0.0, -1.16), (0.015, -1.15), (0.017, -1.00), (0.022, -0.94),
            (0.025, -0.40), (0.021, 0.35), (0.018, 0.55),
        ]
        o_parts.append(add_lathe(f"{oname}_shaft", shaft_prof, segs=10,
                                 rot=(math.radians(-90), 0, 0), mat="oak_wood"))
        # Leather oarlock collar sleeve
        o_parts.append(add_cylinder(f"{oname}_collar", 0.029, 0.029, 0.14, segs=10,
                                    loc=(0, -0.52, 0), rot=(math.radians(90), 0, 0), mat="oak_dark"))
        # Flat sculpted tapered paddle blade (y = 0.50..1.18)
        bm_bl = bmesh.new()
        b_st = [
            (0.48, 0.022, 0.014),
            (0.65, 0.052, 0.011),
            (0.95, 0.072, 0.009),
            (1.14, 0.064, 0.007),
            (1.19, 0.036, 0.005),
        ]
        b_rings = []
        for by_s, hw, ht in b_st:
            b_rings.append([
                bm_bl.verts.new((-hw, by_s, -ht * 0.6)),
                bm_bl.verts.new((0.0, by_s, -ht)),
                bm_bl.verts.new((hw, by_s, -ht * 0.6)),
                bm_bl.verts.new((hw, by_s, ht * 0.6)),
                bm_bl.verts.new((0.0, by_s, ht)),
                bm_bl.verts.new((-hw, by_s, ht * 0.6)),
            ])
        for k in range(len(b_rings) - 1):
            for j in range(6):
                nj = (j + 1) % 6
                bm_bl.faces.new((b_rings[k][j], b_rings[k][nj], b_rings[k + 1][nj], b_rings[k + 1][j]))
        bm_bl.faces.new(list(reversed(b_rings[0])))
        bm_bl.faces.new(b_rings[-1])
        o_parts.append(make_mesh_obj(f"{oname}_blade", bm_bl, "oak_wood", smooth_angle_deg=45.0))
        oar = join_parts(o_parts, oname, uv_scale=1.1)
        oar.rotation_euler = rot
        oar.location = loc
        return oar

    # 9. Storytelling Details: Coiled Bow Painter Rope, Floorboard Mooring Coil & Woven Lakeside Picnic Hamper!
    bow_coil_x, bow_coil_y, bow_coil_z = 0.01, y_bow + 0.79, 0.289
    for r_i in range(5):
        rr = 0.030 + r_i * 0.023
        c_ring = add_torus_ring(
            f"BoatBowPainterCoil_{r_i}", rr, 0.0125, major_segs=18, minor_segs=6,
            loc=(bow_coil_x, bow_coil_y, bow_coil_z), mat="wicker_basket",
        )
        box_uv_project(c_ring, scale=2.0)
        parts.append(c_ring)
    # Upper Flemish figure-8 rope bight + continuous bow painter lead tied through BoatBowRing!
    bight = add_torus_ring(
        "BoatBowPainterBight", 0.058, 0.0115, major_segs=14, minor_segs=6,
        loc=(bow_coil_x - 0.015, bow_coil_y - 0.01, bow_coil_z + 0.019),
        rot=(0.06, -0.05, 0.0), mat="wicker_basket",
    )
    box_uv_project(bight, scale=2.0)
    parts.append(bight)
    parts.append(add_tube(
        "BoatBowPainterLead",
        [
            (bow_coil_x + 0.095, bow_coil_y - 0.05, bow_coil_z, 0.012),
            (0.05, y_bow + 0.44, 0.31, 0.012),
            (0.02, y_bow + 0.14, 0.44, 0.012),
            (0.00, y_bow - 0.02, _hull_sheer_z(0.0) + 0.015, 0.012),
            (0.00, y_bow - 0.06, _hull_sheer_z(0.0) - 0.025, 0.012),
        ],
        segs=6, mat="wicker_basket",
    ))

    # Secondary coiled linen stern/anchor rope resting neatly on the forward bilge floorboards
    fl_cx, fl_cy, fl_cz = 0.075, -0.68, -0.121
    for f_i in range(4):
        fr = 0.028 + f_i * 0.021
        f_ring = add_torus_ring(
            f"BoatFloorRopeCoil_{f_i}", fr, 0.0105, major_segs=16, minor_segs=6,
            loc=(fl_cx, fl_cy, fl_cz), mat="sail_linen",
        )
        box_uv_project(f_ring, scale=2.0)
        parts.append(f_ring)
    parts.append(add_tube(
        "BoatFloorRopeTail",
        [
            (fl_cx - 0.08, fl_cy + 0.04, fl_cz, 0.0105),
            (fl_cx - 0.14, fl_cy + 0.18, fl_cz + 0.002, 0.0105),
            (fl_cx - 0.09, fl_cy + 0.32, fl_cz + 0.004, 0.0095),
        ],
        segs=5, mat="sail_linen",
    ))

    # Woven "wicker_basket" Lakeside Picnic Hamper on SternBench (with linen cloth, split lids & Tuscan wine bottle!)
    hx_p, hy_p, hz_p = -0.09, y_bow + (y_stern - y_bow) * 0.86, 0.268
    h_yaw = math.radians(11.0)
    hca, hsa = math.cos(h_yaw), math.sin(h_yaw)

    def _hamper_pt(lx_h, ly_h, lz_h):
        return (hx_p + lx_h * hca - ly_h * hsa, hy_p + lx_h * hsa + ly_h * hca, hz_p + lz_h)

    # Tapered woven wicker hamper chest (0.39m x 0.26m x 0.185m)
    bm_hm = bmesh.new()
    hm_layers = [(0.00, 0.175, 0.115), (0.09, 0.186, 0.123), (0.185, 0.198, 0.132)]
    hm_out, hm_in = [], []
    for zl_h, hwx, hwy in hm_layers:
        o_r, i_r = [], []
        for k in range(16):
            a = 2.0 * math.pi * k / 16
            ca, sa = math.cos(a), math.sin(a)
            ex = math.copysign(abs(ca) ** 0.55, ca)
            ey = math.copysign(abs(sa) ** 0.55, sa)
            o_r.append(bm_hm.verts.new(_hamper_pt(ex * hwx, ey * hwy, zl_h)))
            i_r.append(bm_hm.verts.new(_hamper_pt(ex * (hwx - 0.018), ey * (hwy - 0.018), max(0.025, zl_h))))
        hm_out.append(o_r)
        hm_in.append(i_r)
    for li in range(2):
        for k in range(16):
            nk = (k + 1) % 16
            bm_hm.faces.new((hm_out[li][k], hm_out[li][nk], hm_out[li + 1][nk], hm_out[li + 1][k]))
            bm_hm.faces.new((hm_in[li][nk], hm_in[li][k], hm_in[li + 1][k], hm_in[li + 1][nk]))
    for k in range(16):
        nk = (k + 1) % 16
        bm_hm.faces.new((hm_out[-1][k], hm_out[-1][nk], hm_in[-1][nk], hm_in[-1][k]))
    bm_hm.faces.new(list(reversed(hm_out[0])))
    bm_hm.faces.new(hm_in[0])
    hamper_body = make_mesh_obj("BoatPicnicHamperBody", bm_hm, "wicker_basket", smooth_angle_deg=42.0)
    box_uv_project(hamper_body, scale=1.8)
    parts.append(hamper_body)

    # Braided wicker top rim around hamper
    hm_rim_pts = []
    for k in range(17):
        a = 2.0 * math.pi * (k % 16) / 16
        ca, sa = math.cos(a), math.sin(a)
        ex = math.copysign(abs(ca) ** 0.55, ca)
        ey = math.copysign(abs(sa) ** 0.55, sa)
        hm_rim_pts.append((*_hamper_pt(ex * 0.196, ey * 0.130, 0.186), 0.013))
    parts.append(add_tube("BoatPicnicHamperRim", hm_rim_pts, segs=6, mat="wicker_basket", cap=False))

    # Folded cream "sail_linen" picnic napkin draping over the right-front corner under the ajar lid
    bm_cl = bmesh.new()
    cl_rows = [
        [(-0.02, -0.02, 0.176), (0.175, -0.02, 0.176)],
        [( 0.01, -0.136, 0.188), (0.182, -0.136, 0.188)],
        [( 0.03, -0.152, 0.135), (0.172, -0.148, 0.142)],
        [( 0.06, -0.150, 0.085), (0.155, -0.145, 0.095)],
    ]
    cl_v = [[bm_cl.verts.new(_hamper_pt(*pt)) for pt in row] for row in cl_rows]
    for r_i in range(len(cl_v) - 1):
        bm_cl.faces.new((cl_v[r_i][0], cl_v[r_i][1], cl_v[r_i + 1][1], cl_v[r_i + 1][0]))
    napkin = make_mesh_obj("BoatPicnicLinenCloth", bm_cl, "sail_linen", smooth_angle_deg=65.0)
    box_uv_project(napkin, scale=2.0)
    parts.append(napkin)

    # Twin split hinged wicker lids (left closed with leather buckle strap, right propped slightly ajar by Tuscan wine bottle!)
    lid_l = add_box("BoatHamperLidL", (0.195, 0.268, 0.022),
                    loc=_hamper_pt(-0.102, 0.0, 0.198), rot=(0.0, 0.0, h_yaw),
                    mat="wicker_basket", bevel=0.005)
    lid_r = add_box("BoatHamperLidR", (0.195, 0.268, 0.022),
                    loc=_hamper_pt(0.104, 0.0, 0.222),
                    rot=(0.0, math.radians(-14.0), h_yaw),
                    mat="wicker_basket", bevel=0.005)
    strap_l = add_box("BoatHamperStrapL", (0.026, 0.018, 0.078),
                      loc=_hamper_pt(-0.102, -0.134, 0.168), rot=(0.0, 0.0, h_yaw),
                      mat="oak_dark", bevel=0.003)
    buckle_l = add_box("BoatHamperBuckleL", (0.034, 0.022, 0.026),
                       loc=_hamper_pt(-0.102, -0.136, 0.155), rot=(0.0, 0.0, h_yaw),
                       mat="antique_bronze", bevel=0.003)
    for ho in (lid_l, lid_r, strap_l, buckle_l):
        box_uv_project(ho, scale=1.8)
        parts.append(ho)

    # Tuscan dark olive-glass wine bottle + gold foil capsule peeking out of the right hamper compartment!
    bot_loc = _hamper_pt(0.095, -0.025, 0.115)
    bot_rot = (math.radians(-18.0), math.radians(24.0), h_yaw)
    bottle_prof = [
        (0.000, 0.00), (0.038, 0.00), (0.039, 0.12),
        (0.028, 0.16), (0.014, 0.19), (0.014, 0.24),
    ]
    bottle = add_lathe("BoatPicnicWineBottle", bottle_prof, segs=12,
                       loc=bot_loc, rot=bot_rot, mat="shutter_olive", smooth_deg=55.0)
    foil = add_lathe("BoatPicnicBottleFoil",
                     [(0.0145, 0.225), (0.0155, 0.262), (0.0, 0.264)],
                     segs=12, loc=bot_loc, rot=bot_rot, mat="gold_trim", smooth_deg=55.0)
    box_uv_project(bottle, scale=2.0)
    box_uv_project(foil, scale=2.5)
    parts.extend([bottle, foil])

    # Central arched braided wicker carry handle spanning across the split lids
    parts.append(add_tube(
        "BoatPicnicHamperHandle",
        [
            (*_hamper_pt(0.0, -0.115, 0.198), 0.012),
            (*_hamper_pt(0.0, -0.085, 0.285), 0.012),
            (*_hamper_pt(0.0,  0.000, 0.312), 0.013),
            (*_hamper_pt(0.0,  0.085, 0.285), 0.012),
            (*_hamper_pt(0.0,  0.115, 0.198), 0.012),
        ],
        segs=6, mat="wicker_basket",
    ))

    parts.append(_build_oar("BoatOarL", loc=(-0.23, 0.22, 0.295), rot=(math.radians(1.5), math.radians(8), math.radians(-5))))
    parts.append(_build_oar("BoatOarR", loc=(0.24, 0.14, 0.295), rot=(math.radians(-1.5), math.radians(-12), math.radians(174))))

    for o in parts:
        if o is not None and o.type == "MESH" and not o.data.uv_layers:
            box_uv_project(o, scale=0.85)

    boat = join_parts(parts, "LakesideRowboat", uv_scale=0.85)
    finalize_and_export(
        [boat], "rowboat.glb", uv_scale=0.75, bake_ao=True,
        ao_distance=2.0, ao_lift=0.48, preview_name="rowboat.png", preview_elev=26.0
    )


# ---------------------------------------------------------------------------
# 9. garden_lamp.glb — Ornate Forged-Iron Tuscan Garden Lantern Post
# ---------------------------------------------------------------------------

def build_garden_lamp():
    reset_scene()
    parts = []

    # Height = 3.50m (z = 0.0..3.50m), rooted underground skirt to z = -0.45m, facing -Y
    # 1. Underground root anchor skirt (z = -0.45..0.0)
    parts.append(add_cylinder("LampRoot", 0.18, 0.20, 0.46, segs=8, loc=(0, 0, -0.225),
                              mat="wrought_iron", smooth_deg=20.0))

    # 2. Classical Octagonal Stepped Pedestal Base & Fluted Urn Belly (z = 0.0..0.90)
    base_prof = [
        (0.24, 0.00), (0.24, 0.07), (0.20, 0.11), (0.19, 0.18),
        (0.16, 0.22), (0.175, 0.30), (0.155, 0.42), (0.125, 0.65),
        (0.142, 0.72), (0.110, 0.78), (0.095, 0.86), (0.115, 0.90),
        (0.080, 0.93),
    ]
    parts.append(add_lathe("LampBase", base_prof, segs=8, mat="wrought_iron", smooth_deg=28.0))

    # Fluted lower decorative column belly (z = 0.22..0.72)
    parts.append(add_fluted_column("LampBaseFlutes", r_bot=0.168, r_top=0.128,
                                   z0=0.24, z1=0.70, flutes=8, flute_depth=0.014,
                                   segs_per_flute=3, v_rings=5, mat="wrought_iron"))

    # 3. Slender Fluted / Tapered Wrought-Iron Shaft (z = 0.90..3.05) with Ornamental Collars
    parts.append(add_cylinder("LampShaft", 0.068, 0.044, 2.02, segs=12, loc=(0, 0, 1.91),
                              mat="wrought_iron", smooth_deg=45.0))
    # Decorative mid-shaft & upper astragal rings (with subtle bronze collar bands)
    for rz, rr in [(1.55, 0.072), (2.25, 0.064), (2.78, 0.062)]:
        parts.append(add_torus_ring(f"LampRing_{rz}", rr, 0.015, major_segs=14, minor_segs=6,
                                    loc=(0, 0, rz), mat="wrought_iron"))
    parts.append(add_torus_ring("LampBronzeCollar", 0.056, 0.013, major_segs=14, minor_segs=6,
                                loc=(0, 0, 2.86), mat="antique_bronze"))

    # Graceful Post Crown Spire Cap at (0, 0, 2.92..3.22)
    cap_prof = [(0.046, 2.90), (0.072, 2.95), (0.052, 3.00), (0.032, 3.06), (0.012, 3.16), (0.0, 3.22)]
    parts.append(add_lathe("LampPostFinial", cap_prof, segs=12, mat="wrought_iron"))

    # 4. Ornate Scrolled Volute Forged-Iron Bracket Arm sweeping toward -Y to cradle lantern
    lantern_y = -0.50
    lantern_z0 = 2.66  # base of hexagonal lantern cage

    # Main sweeping S-curved bracket arm from post (z=2.36) up & out to lantern cradle (y=-0.50, z=2.66)
    arm_pts = [
        (0.0, -0.04, 2.32, 0.022),
        (0.0, -0.14, 2.48, 0.020),
        (0.0, -0.28, 2.58, 0.019),
        (0.0, -0.42, 2.60, 0.018),
        (0.0, lantern_y, lantern_z0, 0.020),
    ]
    parts.append(add_tube("LampBracketMain", arm_pts, segs=8, mat="wrought_iron"))

    # Upper graceful curved stay brace from post collar (z=2.84) down to mid-arm
    brace_pts = [
        (0.0, -0.04, 2.85, 0.016),
        (0.0, -0.16, 2.78, 0.015),
        (0.0, -0.32, 2.68, 0.014),
        (0.0, lantern_y + 0.03, lantern_z0 - 0.02, 0.014),
    ]
    parts.append(add_tube("LampBracketTop", brace_pts, segs=7, mat="wrought_iron"))

    # Decorative curled wrought-iron C-scroll & S-scroll volutes filling bracket triangle!
    scroll1 = []
    for k in range(15):
        t = k / 14.0
        a = -0.6 + t * math.pi * 1.95
        r_s = 0.13 * (1.0 - 0.55 * t)
        scroll1.append((0.0, -0.20 + r_s * math.cos(a), 2.46 + r_s * math.sin(a), 0.011))
    parts.append(add_tube("LampScroll1", scroll1, segs=6, mat="wrought_iron"))

    scroll2 = []
    for k in range(13):
        t = k / 12.0
        a = math.pi * 0.4 - t * math.pi * 1.85
        r_s = 0.095 * (1.0 - 0.52 * t)
        scroll2.append((0.0, -0.37 + r_s * math.cos(a), 2.52 + r_s * math.sin(a), 0.010))
    parts.append(add_tube("LampScroll2", scroll2, segs=6, mat="wrought_iron"))

    # Balanced ornamental counter-scroll volute on +Y rear of post
    cscroll = []
    for k in range(13):
        t = k / 12.0
        a = math.pi + t * math.pi * 1.75
        r_s = 0.125 * (1.0 - 0.55 * t)
        cscroll.append((0.0, 0.13 + r_s * math.cos(a), 2.74 + r_s * math.sin(a), 0.011))
    parts.append(add_tube("LampCounterScroll", cscroll, segs=6, mat="wrought_iron"))

    # 5. Hexagonal Wrought-Iron Lantern Cage (z = 2.66..3.50m) with Spire Finial & Glowing Glass Panes
    r_lbot = 0.145
    r_ltop = 0.235
    z_lbot = lantern_z0 + 0.06   # 2.72
    z_ltop = 3.16

    # Ornate base pendant cup & lower decorative drop finial under lantern
    cup_prof = [(0.0, lantern_z0 - 0.10), (0.028, lantern_z0 - 0.05), (0.075, lantern_z0),
                (0.148, z_lbot), (0.145, z_lbot + 0.02)]
    parts.append(add_lathe("LanternBaseCup", cup_prof, segs=6, loc=(0, lantern_y, 0),
                           mat="wrought_iron", smooth_deg=25.0))

    # Hexagonal lower & upper cage frames + 6 forged corner mullions + top scroll crests
    parts.append(add_torus_ring("LanternBotFrame", r_lbot, 0.016, major_segs=6, minor_segs=6,
                                loc=(0, lantern_y, z_lbot), mat="wrought_iron", smooth_deg=25.0))
    parts.append(add_torus_ring("LanternTopFrame", r_ltop, 0.018, major_segs=6, minor_segs=6,
                                loc=(0, lantern_y, z_ltop), mat="wrought_iron", smooth_deg=25.0))

    for i in range(6):
        a = 2.0 * math.pi * i / 6.0
        ca, sa = math.cos(a), math.sin(a)
        p0 = (r_lbot * ca, lantern_y + r_lbot * sa, z_lbot, 0.013)
        p1 = (r_ltop * ca, lantern_y + r_ltop * sa, z_ltop, 0.014)
        parts.append(add_tube(f"LanternRib_{i}", [p0, p1], segs=6, mat="wrought_iron"))
        # Tiny decorative forged finial spike at each upper corner
        parts.append(add_cylinder(f"LanternSpike_{i}", 0.012, 0.002, 0.06, segs=6,
                                  loc=(r_ltop * ca, lantern_y + r_ltop * sa, z_ltop + 0.03),
                                  mat="antique_bronze"))

    # Tiered Hexagonal Bell/Pagoda Roof Cap + Spire Finial reaching exact z = 3.50m!
    roof_prof = [
        (r_ltop + 0.025, z_ltop - 0.005),
        (r_ltop + 0.015, z_ltop + 0.025),
        (0.165, z_ltop + 0.095),
        (0.095, z_ltop + 0.165),
        (0.072, z_ltop + 0.195),
        (0.082, z_ltop + 0.215),  # small vent chimney crown
        (0.042, z_ltop + 0.245),
        (0.026, z_ltop + 0.270),
        (0.012, 3.44),
        (0.0, 3.50),              # exact 3.50m spire finial apex!
    ]
    parts.append(add_lathe("LanternRoof", roof_prof, segs=6, loc=(0, lantern_y, 0),
                           mat="wrought_iron", smooth_deg=25.0))

    # 6. Warm Glowing Glass Panes (window_warm_glow) recessed slightly inside hexagonal cage
    glass_prof = [
        (r_lbot - 0.012, z_lbot + 0.012),
        (r_ltop - 0.014, z_ltop - 0.010),
    ]
    parts.append(add_lathe("LanternGlassPanes", glass_prof, segs=6, loc=(0, lantern_y, 0),
                           mat="window_warm_glow", smooth_deg=15.0, cap_bottom=True, cap_top=True))
    # Inner glowing lantern candle/mantle bulb
    parts.append(add_uv_sphere("LanternGlowCore", 0.055, 0.055, 0.095,
                               loc=(0, lantern_y, 0.5 * (z_lbot + z_ltop)),
                               segs=12, rings=8, mat="window_warm_glow"))

    lamp = join_parts(parts, "TuscanGardenLamp", uv_scale=1.1)
    finalize_and_export(
        [lamp], "garden_lamp.glb", uv_scale=1.0, bake_ao=True,
        ao_distance=2.2, ao_lift=0.52, preview_name="garden_lamp.png", preview_elev=16.0
    )


# ---------------------------------------------------------------------------
# 10. stone_bench.glb — Classical Carved Curved Marble Garden Bench
# ---------------------------------------------------------------------------

def build_stone_bench():
    reset_scene()
    parts = []

    # Length = 2.3m (chord along X), seat height = 0.48m, ground z = 0, carrara_marble
    # Gently curved Italian villa exedra bench curving gracefully around center (0, +R_mid, 0)
    r_mid = 3.85
    half_ang = math.asin(1.15 / r_mid)  # exact 2.30m chord! (~17.37 deg each side)
    seat_w = 0.56
    seat_z_top = 0.48
    seat_z_bot = 0.365

    # 1. Curved Classical Moulded Marble Seat Slab (cyma-recta / ogee profile along front, back & ends)
    # Cross-section (dr from r_mid, z) going closed loop around slab section:
    sec_pts = [
        (-seat_w * 0.50, seat_z_top - 0.006),   # front upper bevel
        (-seat_w * 0.485, seat_z_top),          # front top edge
        (seat_w * 0.485, seat_z_top),           # back top edge
        (seat_w * 0.50, seat_z_top - 0.006),    # back upper bevel
        (seat_w * 0.50, seat_z_top - 0.032),    # back upper fascia
        (seat_w * 0.470, seat_z_top - 0.052),   # back ogee recess
        (seat_w * 0.482, seat_z_top - 0.072),   # back bead swell
        (seat_w * 0.445, seat_z_bot + 0.015),   # back scotia taper
        (seat_w * 0.435, seat_z_bot),           # back bottom soffit
        (-seat_w * 0.435, seat_z_bot),          # front bottom soffit
        (-seat_w * 0.445, seat_z_bot + 0.015),  # front scotia taper
        (-seat_w * 0.482, seat_z_top - 0.072),  # front bead swell
        (-seat_w * 0.470, seat_z_top - 0.052),  # front ogee recess
        (-seat_w * 0.50, seat_z_top - 0.032),   # front upper fascia
    ]

    bm_s = bmesh.new()
    n_arc = 20
    rings = []
    for k in range(n_arc + 1):
        u = (k / float(n_arc)) * 2.0 - 1.0  # -1..+1
        ang = u * half_ang
        sa, ca = math.sin(ang), math.cos(ang)
        # Taper end caps slightly inward at the very ends for carved bevel return
        ring = []
        for dr, z in sec_pts:
            r = r_mid + dr
            # Center arc around y_center = +r_mid so bench center sits at (0, 0) facing -Y
            x = r * sa
            y = r_mid - r * ca
            ring.append(bm_s.verts.new((x, y, z)))
        rings.append(ring)

    n_p = len(sec_pts)
    for k in range(n_arc):
        for j in range(n_p):
            nj = (j + 1) % n_p
            bm_s.faces.new((rings[k][j], rings[k][nj], rings[k + 1][nj], rings[k + 1][j]))

    # Carved moulded end returns (bevelled inset caps at both ends)
    for end_idx, flip in ((0, True), (-1, False)):
        u = -1.0 if end_idx == 0 else 1.0
        ang_cap = u * (half_ang + 0.008)
        sa, ca = math.sin(ang_cap), math.cos(ang_cap)
        cap_ring = []
        for dr, z in sec_pts:
            # Slightly inset the very tip edge for crisp chamfered marble return
            r = r_mid + dr * 0.96
            zc = z if abs(z - seat_z_top) > 0.01 else (z - 0.004)
            cap_ring.append(bm_s.verts.new((r * sa, r_mid - r * ca, zc)))
        for j in range(n_p):
            nj = (j + 1) % n_p
            if flip:
                bm_s.faces.new((cap_ring[j], cap_ring[nj], rings[end_idx][nj], rings[end_idx][j]))
            else:
                bm_s.faces.new((rings[end_idx][j], rings[end_idx][nj], cap_ring[nj], cap_ring[j]))
        bm_s.faces.new(list(reversed(cap_ring)) if flip else cap_ring)

    parts.append(make_mesh_obj("BenchSeatSlab", bm_s, "carrara_marble", smooth_angle_deg=35.0))

    # 2. Two Carved Classical Roman Scroll / Stylized Lion-Leg Marble Plinth Supports
    def _build_scroll_leg(lname, arc_ang):
        l_parts = []
        # Build leg cleanly in local coords (width along X ≈ 0.22m, depth along Y ≈ 0.48m, z = 0..0.375),
        # then rotate by -arc_ang and place radially on the bench curve!

        # A) Stepped base plinth pad resting flat on z = 0.0..0.065
        l_parts.append(add_box(f"{lname}_pad1", (0.24, 0.50, 0.042),
                               loc=(0, 0.0, 0.021), mat="carrara_marble", bevel=0.008))
        l_parts.append(add_box(f"{lname}_pad2", (0.205, 0.44, 0.032),
                               loc=(0, 0.0, 0.056), mat="carrara_marble", bevel=0.007))

        # B) Sculpted Stylized Roman Lion-Paw Claws on front (-Y) and rear (+Y) foot!
        for sy_p in (-1.0, 1.0):
            # 3 carved feline toe ridges gripping the plinth
            for tx_o, ty_o in [(-0.058, 0.012), (0.0, 0.0), (0.058, 0.012)]:
                paw_pts = [
                    (tx_o, sy_p * (0.14 - ty_o), 0.115, 0.028, 0.032),
                    (tx_o * 1.06, sy_p * (0.205 - ty_o), 0.088, 0.030, 0.032),
                    (tx_o * 1.08, sy_p * (0.238 - ty_o), 0.054, 0.025, 0.026),
                ]
                l_parts.append(add_elliptical_tube(f"{lname}_toe_{sy_p}_{tx_o}", paw_pts, segs=8,
                                                   mat="carrara_marble", smooth_deg=180.0))

        # C) Sweeping Double S-Scroll Classical Console Leg Body (z = 0.065..0.375)
        # Extrude a sculpted concave-waisted classical console profile along X with bevelled relief!
        prof_yz = [
            (-0.215, 0.070),
            (-0.225, 0.115),
            (-0.175, 0.175),
            (-0.185, 0.245),
            (-0.240, 0.305),
            (-0.235, 0.355),
            (-0.200, 0.375),
            (0.200, 0.375),
            (0.235, 0.355),
            (0.240, 0.305),
            (0.185, 0.245),
            (0.175, 0.175),
            (0.225, 0.115),
            (0.215, 0.070),
        ]
        bm_l = bmesh.new()
        hx_c = 0.088
        v_l = [bm_l.verts.new((-hx_c, py, pz)) for py, pz in prof_yz]
        v_r = [bm_l.verts.new((hx_c, py, pz)) for py, pz in prof_yz]
        np_l = len(prof_yz)
        for k in range(np_l):
            nk = (k + 1) % np_l
            bm_l.faces.new((v_l[k], v_l[nk], v_r[nk], v_r[k]))
        bm_l.faces.new(list(reversed(v_l)))
        bm_l.faces.new(v_r)
        bmesh.ops.bevel(bm_l, geom=bm_l.edges[:], offset=0.014, segments=2, affect="EDGES", clamp_overlap=True)
        l_parts.append(make_mesh_obj(f"{lname}_console", bm_l, "carrara_marble", smooth_angle_deg=42.0))

        # D) Carved Classical Volute Scroll Bosses & Fluted Rosette Spirals (upper front & rear!)
        for sy_v in (-1.0, 1.0):
            # Upper Ionic volute cylinder bolster rolling under the seat lip
            l_parts.append(add_cylinder(
                f"{lname}_vol_top_{sy_v}", 0.056, 0.056, 0.215, segs=16,
                loc=(0.0, sy_v * 0.205, 0.312), rot=(0, math.radians(90), 0),
                mat="carrara_marble", bevel=0.010, smooth_deg=60.0
            ))
            # Spiral boss medallions on both lateral faces of each volute
            for sx_m in (-0.112, 0.112):
                l_parts.append(add_torus_ring(
                    f"{lname}_spiral_{sy_v}_{sx_m}", 0.032, 0.009, major_segs=14, minor_segs=6,
                    loc=(sx_m, sy_v * 0.205, 0.312), rot=(0, math.radians(90), 0),
                    mat="carrara_marble"
                ))
                l_parts.append(add_uv_sphere(
                    f"{lname}_boss_{sy_v}_{sx_m}", 0.014, 0.016, 0.016,
                    loc=(sx_m, sy_v * 0.205, 0.312), segs=10, rings=6, mat="carrara_marble"
                ))

            # Carved vertical fluting ribs down the front & back acanthus faces of the leg
            for fx_f in (-0.055, 0.0, 0.055):
                f_pts = [
                    (fx_f, sy_v * 0.228, 0.115, 0.014, 0.014),
                    (fx_f, sy_v * 0.184, 0.185, 0.014, 0.014),
                    (fx_f, sy_v * 0.236, 0.285, 0.015, 0.015),
                ]
                l_parts.append(add_elliptical_tube(f"{lname}_acanth_{sy_v}_{fx_f}", f_pts, segs=6,
                                                   mat="carrara_marble"))

        # E) Moulded upper cushion abacus meeting underside of curved bench slab
        l_parts.append(add_box(f"{lname}_abacus", (0.24, 0.47, 0.032),
                               loc=(0, 0.0, seat_z_bot - 0.008), mat="carrara_marble", bevel=0.007))

        leg = join_parts(l_parts, lname, uv_scale=1.1)
        # Place leg radially along bench curve at arc_ang
        lx = r_mid * math.sin(arc_ang)
        ly = r_mid - r_mid * math.cos(arc_ang)
        leg.rotation_euler = (0.0, 0.0, arc_ang)
        leg.location = (lx, ly, 0.0)
        return leg

    leg_ang = half_ang * 0.66
    parts.append(_build_scroll_leg("BenchLegL", -leg_ang))
    parts.append(_build_scroll_leg("BenchLegR", leg_ang))

    bench = join_parts(parts, "ClassicalStoneBench", uv_scale=1.1)
    finalize_and_export(
        [bench], "stone_bench.glb", uv_scale=1.1, bake_ao=True,
        ao_distance=1.5, ao_lift=0.50, preview_name="stone_bench.png", preview_elev=20.0
    )


# ---------------------------------------------------------------------------
# 11. wooden_pier.glb — Weathered European Lakeside Wooden Pier
# ---------------------------------------------------------------------------

def _uv_wood_axis(obj, axis="X", scale_along=0.75, scale_across=0.95, offset_u=0.0, offset_v=0.0):
    """Project woodgrain UVs so `_gen_wood` fibers (along UV u) run strictly longitudinally
    along `axis` ('X' for deck planks/crossbeams, 'Y' for longitudinal stringers, 'Z' for pilings)."""
    bpy.context.view_layer.update()
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.polygons) == 0:
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    mat_w = obj.matrix_world
    rot_w = mat_w.to_3x3()
    for f in bm.faces:
        nw = rot_w @ f.normal
        ax, ay, az = abs(nw.x), abs(nw.y), abs(nw.z)
        for loop in f.loops:
            p = mat_w @ loop.vert.co
            if axis == "X":
                u = p.x * scale_along
                v = (p.y if az >= ay else p.z) * scale_across
            elif axis == "Y":
                u = p.y * scale_along
                v = (p.x if az >= ax else p.z) * scale_across
            else:  # "Z" vertical piling/post (use local XY around piling axis so grain runs straight vertically)
                u = p.z * scale_along
                ang = math.atan2(loop.vert.co.y, loop.vert.co.x)
                v = ang * 0.25 * scale_across
            loop[uv_layer].uv = (u + offset_u, v + offset_v)
    bm.to_mesh(mesh)
    bm.free()


def build_wooden_pier():
    """
    Photorealistic weathered European lakeside wooden pier (`wooden_pier.glb`).
    Coordinate mapping with glTF `export_yup=True`:
      X_blend -> X_three, Z_blend -> Y_three, Y_blend -> -Z_three.
      Shore entry at Y_blend = -1.60 (Z_three = +1.60) extending out into lake water
      at Y_blend = +5.85 (Z_three = -5.85), deck centered at Z_blend = +0.22 (Y_three = +0.22).
    """
    reset_scene()
    parts = []
    rng = random.Random(7701)

    y_shore = -1.60
    y_lake = 5.85
    n_planks = 26
    gap = 0.018
    total_span = y_lake - y_shore  # 7.45m
    plank_d = (total_span - (n_planks - 1) * gap) / float(n_planks)  # 0.2692m
    plank_t = 0.075
    z_deck_c = 0.22  # bottom +0.1825, top walking surface +0.2575

    # External piling positions at X = +/-1.325m (r = 0.112m -> inner face at |X| = 1.213m,
    # strictly OUTSIDE the walking planks so pilings flank the deck cleanly and NEVER poke through planks!)
    piling_x = 1.325
    piling_r = 0.112
    piling_ys = [-1.28, 0.46, 2.20, 3.94, 5.68]
    bollard_row_indices = {2, 4}  # 4 turned mooring bollards at Y_blend = +2.20 and +5.68

    # 1. 26 Individually Chamfered Weathered Oak Deck Planks ("weathered_pier_wood")
    bm_studs = bmesh.new()
    for i in range(n_planks):
        py = y_shore + plank_d * 0.5 + i * (plank_d + gap)
        near_pile = any(abs(py - yp) < (piling_r + plank_d * 0.5 + 0.025) for yp in piling_ys)
        if near_pile:
            # Crisp 2cm shadow clearance inside external pilings (half-width <= 1.195m < 1.213m)
            w_plank = 2.37 + rng.uniform(-0.015, 0.015)
            cx_jit = rng.uniform(-0.005, 0.005)
        else:
            # Full ~2.48m nominal plank width with +/-0.025m natural weathered end-length jitter
            w_plank = 2.47 + rng.uniform(-0.025, 0.025)
            cx_jit = rng.uniform(-0.014, 0.014)

        cz_jit = z_deck_c + rng.uniform(-0.0022, 0.0022)
        roll_jit = rng.uniform(-0.0025, 0.0025)
        pitch_jit = rng.uniform(-0.003, 0.003)

        plank = add_box(
            f"PierPlank_{i:02d}",
            (w_plank, plank_d, plank_t),
            loc=(cx_jit, py, cz_jit),
            rot=(pitch_jit, roll_jit, rng.uniform(-0.0018, 0.0018)),
            mat="weathered_pier_wood",
            bevel=0.009,
        )
        _uv_wood_axis(
            plank, axis="X", scale_along=0.72, scale_across=1.15,
            offset_u=i * 0.37 + rng.uniform(0.0, 0.2),
            offset_v=i * 0.23 + rng.uniform(0.0, 0.2),
        )
        parts.append(plank)

        # Tiny dark "wrought_iron" spike/bolt heads along left & right stringer lines (X = +/-1.02m)
        z_top = cz_jit + plank_t * 0.5
        for sx_b in (-1.02, 1.02):
            for dy_b in (-0.072, 0.072):
                bx = sx_b + rng.uniform(-0.005, 0.005)
                by = py + dy_b + rng.uniform(-0.004, 0.004)
                hs = 0.011
                zb0 = z_top - 0.003
                zb1 = z_top + 0.007
                v0 = bm_studs.verts.new((bx - hs, by - hs, zb0))
                v1 = bm_studs.verts.new((bx + hs, by - hs, zb0))
                v2 = bm_studs.verts.new((bx + hs, by + hs, zb0))
                v3 = bm_studs.verts.new((bx - hs, by + hs, zb0))
                vt0 = bm_studs.verts.new((bx - hs * 0.72, by - hs * 0.72, zb1))
                vt1 = bm_studs.verts.new((bx + hs * 0.72, by - hs * 0.72, zb1))
                vt2 = bm_studs.verts.new((bx + hs * 0.72, by + hs * 0.72, zb1))
                vt3 = bm_studs.verts.new((bx - hs * 0.72, by + hs * 0.72, zb1))
                bm_studs.faces.new((vt0, vt1, vt2, vt3))
                bm_studs.faces.new((v0, v1, vt1, vt0))
                bm_studs.faces.new((v1, v2, vt2, vt1))
                bm_studs.faces.new((v2, v3, vt3, vt2))
                bm_studs.faces.new((v3, v0, vt0, vt3))

    studs_obj = make_mesh_obj("PierPlankBoltStuds", bm_studs, "wrought_iron", smooth_angle_deg=25.0)
    box_uv_project(studs_obj, scale=2.0)
    parts.append(studs_obj)

    # 2. Heavy Longitudinal Timber Stringer Beams, Transverse Cross-Beams & Side Rub-Rails ("oak_dark")
    y_mid = 0.5 * (y_shore + y_lake)
    beam_len = total_span - 0.08
    for idx_s, sx_s in enumerate((-1.02, 0.0, 1.02)):
        w_s = 0.14 if idx_s != 1 else 0.12
        h_s = 0.165
        beam = add_box(
            f"PierStringer_{idx_s}", (w_s, beam_len, h_s),
            loc=(sx_s, y_mid, 0.098), mat="oak_dark", bevel=0.010,
        )
        _uv_wood_axis(beam, axis="Y", scale_along=0.65, scale_across=1.1, offset_u=idx_s * 0.41)
        parts.append(beam)

    # 5 Heavy transverse pile-cap cross-beams cradling the stringers & clamping into external pilings
    for idx_c, yc in enumerate(piling_ys):
        cbeam = add_box(
            f"PierCrossBeam_{idx_c}", (piling_x * 2.0 + 0.04, 0.15, 0.155),
            loc=(0.0, yc, -0.045), mat="oak_dark", bevel=0.010,
        )
        _uv_wood_axis(cbeam, axis="X", scale_along=0.70, scale_across=1.1, offset_v=idx_c * 0.29)
        parts.append(cbeam)

    # Outer Lakefront Head-Beam Bumper & Side Timber Rub-Rails ("oak_dark") flanking the deck
    head_rub = add_box(
        "PierFrontRubRail", (2.52, 0.065, 0.135),
        loc=(0.0, y_lake + 0.030, 0.195), mat="oak_dark", bevel=0.009,
    )
    _uv_wood_axis(head_rub, axis="X", scale_along=0.75, scale_across=1.1)
    parts.append(head_rub)

    for sx_r in (-1.0, 1.0):
        # Heavy side timber rub-rails fitted cleanly along each bay between the external pilings
        for b_i in range(len(piling_ys) - 1):
            ry0 = piling_ys[b_i] + piling_r * 0.85
            ry1 = piling_ys[b_i + 1] - piling_r * 0.85
            s_rub = add_box(
                f"PierSideRubRail_{sx_r:+.0f}_{b_i}", (0.052, ry1 - ry0, 0.125),
                loc=(sx_r * 1.245, 0.5 * (ry0 + ry1), 0.186), mat="oak_dark", bevel=0.007,
            )
            _uv_wood_axis(s_rub, axis="Y", scale_along=0.68, scale_across=1.1, offset_u=b_i * 0.31)
            parts.append(s_rub)

    # 3. 10 Heavy External Round Timber Pilings (X = +/-1.345m, Z_blend = -1.65m up to fender/bollard tops),
    #    Wrought-Iron Bolt Straps, Diagonal Underwater X-Cross-Bracing & Coiled Hemp Mooring Ropes
    z_lakebed = -1.65
    for r_idx, yp in enumerate(piling_ys):
        is_bollard = (r_idx in bollard_row_indices)
        for sx_p in (-1.0, 1.0):
            xp = sx_p * piling_x
            tag = f"{r_idx}_{'R' if sx_p > 0 else 'L'}"
            if is_bollard:
                # Tall turned mooring bollard piling rising to Z_blend = +0.86m
                bol_prof = [
                    (0.124, z_lakebed),
                    (0.118, -0.55),
                    (0.114, 0.28),
                    (0.114, 0.44),
                    (0.092, 0.54),   # turned mooring rope waist groove
                    (0.092, 0.64),
                    (0.116, 0.72),   # flared bollard head shoulder
                    (0.114, 0.79),
                    (0.096, 0.83),
                    (0.0,   0.835),
                ]
                pile = add_lathe(
                    f"PierBollardPile_{tag}", bol_prof, segs=16,
                    loc=(xp, yp, 0.0), mat="weathered_pier_wood", smooth_deg=48.0,
                )
                _uv_wood_axis(pile, axis="Z", scale_along=0.72, scale_across=1.0, offset_u=r_idx * 0.31)
                parts.append(pile)

                # Chamfered dark-oak collar + antique_bronze weather cap plate reaching exact Z_blend = +0.86m!
                cap_ring = add_cylinder(
                    f"PierBollardOakCollar_{tag}", 0.120, 0.116, 0.045, segs=16,
                    loc=(xp, yp, 0.755), mat="oak_dark", smooth_deg=45.0,
                )
                box_uv_project(cap_ring, scale=1.2)
                parts.append(cap_ring)

                bcap_prof = [
                    (0.112, 0.812),
                    (0.116, 0.822),
                    (0.092, 0.846),
                    (0.032, 0.858),
                    (0.0,   0.862),
                ]
                bcap = add_lathe(
                    f"PierBollardBronzeCap_{tag}", bcap_prof, segs=16,
                    loc=(xp, yp, 0.0), mat="antique_bronze", smooth_deg=50.0,
                )
                box_uv_project(bcap, scale=1.5)
                parts.append(bcap)

                # Coiled hemp mooring rope wraps around bollard waist ("wicker_basket" / "sail_linen")
                n_wraps = 3 if r_idx == 4 else 2
                rope_mat = "wicker_basket" if (sx_p < 0) else "sail_linen"
                for w_i in range(n_wraps):
                    rw_obj = add_torus_ring(
                        f"PierBollardRope_{tag}_{w_i}", 0.106, 0.017,
                        major_segs=16, minor_segs=6,
                        loc=(xp, yp, 0.545 + w_i * 0.033),
                        rot=(rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.0),
                        mat=rope_mat,
                    )
                    box_uv_project(rw_obj, scale=2.0)
                    parts.append(rw_obj)
            else:
                # External fender piling rising to Z_blend = +0.32m alongside the side rub-rail
                fend_prof = [
                    (0.122, z_lakebed),
                    (0.116, -0.45),
                    (0.112, 0.27),
                    (0.095, 0.315),
                    (0.0,   0.325),
                ]
                pile = add_lathe(
                    f"PierFenderPile_{tag}", fend_prof, segs=14,
                    loc=(xp, yp, 0.0), mat="weathered_pier_wood", smooth_deg=46.0,
                )
                _uv_wood_axis(pile, axis="Z", scale_along=0.72, scale_across=1.0, offset_u=r_idx * 0.27)
                parts.append(pile)

                fcap = add_cylinder(
                    f"PierFenderCap_{tag}", 0.106, 0.088, 0.028, segs=14,
                    loc=(xp, yp, 0.315), mat="oak_dark", smooth_deg=42.0,
                )
                box_uv_project(fcap, scale=1.2)
                parts.append(fcap)

            # Forged "wrought_iron" U-bolt collar straps & bolt plates clamping piling to rub-rail & cross-beam
            for sz_idx, z_strap in enumerate((0.185, -0.045)):
                strap_ring = add_cylinder(
                    f"PierIronCollar_{tag}_{sz_idx}", piling_r + 0.011, piling_r + 0.011, 0.036,
                    segs=14, loc=(xp, yp, z_strap), mat="wrought_iron", smooth_deg=40.0,
                )
                box_uv_project(strap_ring, scale=1.5)
                parts.append(strap_ring)
                # Twin iron side tie-straps anchoring collar back into cross-beam / rub-rail
                for dy_st in (-0.095, 0.095):
                    tie = add_box(
                        f"PierIronTie_{tag}_{sz_idx}_{dy_st:+.2f}",
                        (0.20, 0.020, 0.034),
                        loc=(xp - sx_p * 0.11, yp + dy_st, z_strap),
                        mat="wrought_iron",
                    )
                    box_uv_project(tie, scale=1.5)
                    parts.append(tie)

    # Diagonal Timber X-Cross-Bracing beneath the deck ("oak_dark")
    # A) Transverse X-braces across pilings on lakeward bents (rows 2, 3, 4)
    for b_idx in (2, 3, 4):
        yb = piling_ys[b_idx]
        for s_diag, dy_off in ((-1.0, -0.042), (1.0, 0.042)):
            p0 = Vector((-piling_x * s_diag, yb + dy_off, -0.08))
            p1 = Vector((piling_x * s_diag, yb + dy_off, -1.02))
            mid = (p0 + p1) * 0.5
            dv = p1 - p0
            ang_y = math.atan2(-dv.z, dv.x)
            xbrace = add_box(
                f"PierTransXBrace_{b_idx}_{s_diag:+.0f}",
                (dv.length, 0.038, 0.095),
                loc=(mid.x, mid.y, mid.z),
                rot=(0.0, ang_y, 0.0),
                mat="oak_dark", bevel=0.005,
            )
            _uv_wood_axis(xbrace, axis="X", scale_along=0.75, scale_across=1.1)
            parts.append(xbrace)

    # B) Longitudinal diagonal sway braces between outer lake pilings along both flanks
    for sx_b in (-1.0, 1.0):
        xb = sx_b * (piling_x - 0.04)
        for bay_i in (1, 2, 3):
            y0_b, y1_b = piling_ys[bay_i], piling_ys[bay_i + 1]
            z0_b, z1_b = (-0.06, -0.88) if (bay_i % 2 == 1) else (-0.88, -0.06)
            p0 = Vector((xb, y0_b, z0_b))
            p1 = Vector((xb, y1_b, z1_b))
            mid = (p0 + p1) * 0.5
            dv = p1 - p0
            ang_x = math.atan2(dv.z, dv.y)
            lbrace = add_box(
                f"PierLongBrace_{sx_b:+.0f}_{bay_i}",
                (0.040, dv.length, 0.090),
                loc=(mid.x, mid.y, mid.z),
                rot=(ang_x, 0.0, 0.0),
                mat="oak_dark", bevel=0.005,
            )
            _uv_wood_axis(lbrace, axis="Y", scale_along=0.75, scale_across=1.1)
            parts.append(lbrace)

    # Flat spiral coil of hemp mooring rope resting on the outer-left deck planks + tail up to bollard
    coil_cx, coil_cy, coil_cz = -0.92, 5.42, 0.273
    for c_i in range(4):
        cr = 0.040 + c_i * 0.028
        c_ring = add_torus_ring(
            f"PierDeckRopeCoil_{c_i}", cr, 0.015, major_segs=16, minor_segs=6,
            loc=(coil_cx, coil_cy, coil_cz), mat="wicker_basket",
        )
        box_uv_project(c_ring, scale=2.0)
        parts.append(c_ring)
    parts.append(add_tube(
        "PierDeckRopeLead",
        [
            (coil_cx + 0.02, coil_cy + 0.11, coil_cz, 0.015),
            (-1.12, 5.54, 0.36, 0.015),
            (-piling_x + 0.09, piling_ys[4] - 0.05, 0.54, 0.015),
        ],
        segs=6, mat="wicker_basket",
    ))

    # 4. Weathered Wooden Swim Ladder ("oak_dark") descending into water on outer right (X = +1.28, Y_blend ~ +4.8)
    lad_y_c = 4.80
    lad_half_y = 0.23
    for side_l, ly in (("A", lad_y_c - lad_half_y), ("B", lad_y_c + lad_half_y)):
        # Curved handgrip arch rising above deck (Z_blend = +0.54m) & vertical stile descending to Z_blend = -0.98m
        stile_pts = [
            (1.14, ly, 0.26, 0.026),
            (1.16, ly, 0.48, 0.026),
            (1.25, ly, 0.55, 0.026),
            (1.33, ly, 0.46, 0.026),
            (1.34, ly, 0.18, 0.027),
            (1.34, ly, -0.98, 0.026),
        ]
        parts.append(add_tube(f"PierLadderStile_{side_l}", stile_pts, segs=8, mat="oak_dark", smooth_deg=55.0))
        # Wrought-iron deck & rub-rail mounting brackets
        b_deck = add_box(f"PierLadderDeckFlange_{side_l}", (0.10, 0.08, 0.018), loc=(1.14, ly, 0.262), mat="wrought_iron")
        b_side = add_box(f"PierLadderSideClamp_{side_l}", (0.13, 0.045, 0.036), loc=(1.28, ly, 0.186), mat="wrought_iron")
        box_uv_project(b_deck, scale=1.5)
        box_uv_project(b_side, scale=1.5)
        parts.append(b_deck)
        parts.append(b_side)

    for r_i, rz in enumerate((0.12, -0.13, -0.38, -0.63, -0.88)):
        rung = add_box(
            f"PierLadderRung_{r_i}", (0.068, lad_half_y * 2.0 + 0.02, 0.028),
            loc=(1.34, lad_y_c, rz), mat="oak_dark", bevel=0.005,
        )
        _uv_wood_axis(rung, axis="Y", scale_along=0.9, scale_across=1.2)
        parts.append(rung)

    # 5. Antique Wrought-Iron & Bronze Harbor Lantern Post at X = -1.26, Y_blend = +5.35
    #    ("wrought_iron" post + scroll bracket, "antique_bronze" lantern housing + "window_warm_glow" leaded glass core)
    lx, ly = -1.26, 5.35
    # Heavy oak mounting corbel block bolted flush under outer-left rub-rail so post base sits solidly at X = -1.26
    l_pad = add_box("PierLanternOakPad", (0.20, 0.24, 0.16), loc=(lx + 0.03, ly, 0.185), mat="oak_dark", bevel=0.010)
    box_uv_project(l_pad, scale=1.1)
    parts.append(l_pad)

    # Stepped octagonal wrought-iron base pedestal & tapered harbor post (Z_blend = +0.26..+2.48m)
    lbase_prof = [
        (0.098, 0.258), (0.098, 0.285), (0.078, 0.315), (0.070, 0.39),
        (0.056, 0.45), (0.062, 0.50), (0.045, 0.56),
    ]
    lbase = add_lathe("PierLanternBase", lbase_prof, segs=8, loc=(lx, ly, 0.0), mat="wrought_iron", smooth_deg=28.0)
    box_uv_project(lbase, scale=1.2)
    parts.append(lbase)

    lshaft = add_cylinder("PierLanternPost", 0.042, 0.030, 1.76, segs=10, loc=(lx, ly, 1.43), mat="wrought_iron", smooth_deg=45.0)
    box_uv_project(lshaft, scale=1.2)
    parts.append(lshaft)

    for rz_c, rr_c, c_mat in [(1.18, 0.048, "wrought_iron"), (1.92, 0.044, "antique_bronze"), (2.26, 0.042, "wrought_iron")]:
        c_tor = add_torus_ring(f"PierLanternCollar_{rz_c:.2f}", rr_c, 0.011, major_segs=12, minor_segs=6, loc=(lx, ly, rz_c), mat=c_mat)
        box_uv_project(c_tor, scale=1.5)
        parts.append(c_tor)

    post_fin = add_lathe(
        "PierLanternPostCap",
        [(0.032, 2.30), (0.050, 2.34), (0.034, 2.38), (0.014, 2.45), (0.0, 2.50)],
        segs=10, loc=(lx, ly, 0.0), mat="wrought_iron",
    )
    box_uv_project(post_fin, scale=1.4)
    parts.append(post_fin)

    # Scrolled swan-neck wrought-iron bracket arm arching gracefully out over the boat-mooring side (-X / +Y_blend)
    arm_dx, arm_dy = -0.26, 0.16
    hx_l = lx + arm_dx
    hy_l = ly + arm_dy
    hz_top = 2.24  # top suspension ring of hanging harbor lantern

    parts.append(add_tube(
        "PierLanternArm",
        [
            (lx - 0.02, ly + 0.01, 1.96, 0.017),
            (lx - 0.09, ly + 0.05, 2.16, 0.016),
            (lx - 0.19, ly + 0.11, 2.29, 0.015),
            (hx_l, hy_l, 2.28, 0.014),
            (hx_l, hy_l, hz_top, 0.014),
        ],
        segs=7, mat="wrought_iron",
    ))
    parts.append(add_tube(
        "PierLanternStay",
        [
            (lx - 0.02, ly + 0.01, 2.27, 0.012),
            (lx - 0.12, ly + 0.07, 2.24, 0.011),
            (hx_l + 0.04, hy_l - 0.02, 2.26, 0.011),
        ],
        segs=6, mat="wrought_iron",
    ))
    scroll_pts = []
    for k in range(13):
        t = k / 12.0
        a = -0.5 + t * math.pi * 1.85
        rs = 0.095 * (1.0 - 0.52 * t)
        scroll_pts.append((lx - 0.13 + rs * math.cos(a) * 0.85, ly + 0.08 + rs * math.cos(a) * 0.52, 2.10 + rs * math.sin(a), 0.009))
    parts.append(add_tube("PierLanternScroll", scroll_pts, segs=6, mat="wrought_iron"))

    # Hexagonal "antique_bronze" harbor lantern housing + "window_warm_glow" leaded glass core (Z_blend = +1.74..+2.24)
    z_lroof = 2.09
    z_lbase = 1.83
    r_ltop = 0.145
    r_lbot = 0.105

    lroof_prof = [
        (0.0, 2.24), (0.022, 2.21), (0.016, 2.18), (0.052, 2.16),
        (0.045, 2.14), (0.110, 2.115), (r_ltop + 0.022, z_lroof),
        (r_ltop, z_lroof - 0.012),
    ]
    lroof = add_lathe("PierLanternBronzeRoof", lroof_prof, segs=6, loc=(hx_l, hy_l, 0.0), mat="antique_bronze", smooth_deg=25.0)
    box_uv_project(lroof, scale=1.5)
    parts.append(lroof)

    lcup_prof = [
        (0.0, 1.74), (0.020, 1.78), (0.055, 1.81),
        (r_lbot + 0.008, z_lbase), (r_lbot, z_lbase + 0.012),
    ]
    lcup = add_lathe("PierLanternBronzeBase", lcup_prof, segs=6, loc=(hx_l, hy_l, 0.0), mat="antique_bronze", smooth_deg=25.0)
    box_uv_project(lcup, scale=1.5)
    parts.append(lcup)

    for i in range(6):
        a = 2.0 * math.pi * i / 6.0
        ca, sa = math.cos(a), math.sin(a)
        parts.append(add_tube(
            f"PierLanternBronzeRib_{i}",
            [
                (hx_l + r_lbot * ca, hy_l + r_lbot * sa, z_lbase, 0.010),
                (hx_l + r_ltop * ca, hy_l + r_ltop * sa, z_lroof, 0.011),
            ],
            segs=5, mat="antique_bronze",
        ))

    lglass = add_lathe(
        "PierLanternGlassCore",
        [(r_lbot - 0.010, z_lbase + 0.010), (r_ltop - 0.012, z_lroof - 0.010)],
        segs=6, loc=(hx_l, hy_l, 0.0), mat="window_warm_glow", smooth_deg=15.0,
    )
    # Map [0, 1] x [0, 1] UVs onto each hexagonal glass facet so leaded diamond quarrels frame cleanly!
    bm_g = bmesh.new()
    bm_g.from_mesh(lglass.data)
    uv_g = bm_g.loops.layers.uv.verify()
    for f in bm_g.faces:
        if len(f.loops) == 4 and abs(f.normal.z) < 0.5:
            f.loops[0][uv_g].uv = (0.0, 0.0)
            f.loops[1][uv_g].uv = (1.0, 0.0)
            f.loops[2][uv_g].uv = (1.0, 1.0)
            f.loops[3][uv_g].uv = (0.0, 1.0)
        else:
            for lp in f.loops:
                lp[uv_g].uv = (0.5, 0.5)
    bm_g.to_mesh(lglass.data)
    bm_g.free()
    parts.append(lglass)

    lbulb = add_uv_sphere(
        "PierLanternGlowMantle", 0.038, 0.038, 0.062,
        loc=(hx_l, hy_l, 0.5 * (z_lbase + z_lroof)),
        segs=10, rings=8, mat="window_warm_glow",
    )
    box_uv_project(lbulb, scale=2.0)
    parts.append(lbulb)

    # 6. Integrated Beveled Dressed-Stone Shoreward Abutment & Stepped Masonry Wing-Walls
    #    (Y_blend = -1.60..-2.68; Z_blend = -1.45..+0.34m; Plank 0 ends at Y_blend = -1.60, top Z_blend = +0.257m)
    stone_uv = 0.72

    def _add_stone(name_s, size_s, loc_s, mat_s="limestone_castle", bevel_s=0.025, rot_s=(0.0, 0.0, 0.0)):
        blk = add_box(name_s, size_s, loc=loc_s, rot=rot_s, mat=mat_s, bevel=bevel_s)
        bpy.context.view_layer.update()
        box_uv_project(blk, scale=stone_uv)
        parts.append(blk)
        return blk

    # A) Beveled Dressed-Stone Threshold Coping Slabs ("limestone_warm", X = -1.35..+1.35,
    #    Y_blend = -1.605..-2.60, top Z_blend = +0.252m, bevel = 0.025) meeting Plank 0 flush!
    front_coping_widths = [0.51, 0.58, 0.50, 0.58, 0.51]  # sum + 4*0.005 joints = 2.70m (-1.35..+1.35)
    cur_x = -1.35
    for ci, cw in enumerate(front_coping_widths):
        cx_s = cur_x + cw * 0.5
        cur_x += cw + 0.005
        z_top_s = 0.252 + (0.0012 if ci % 2 == 0 else -0.0010)
        h_s = 0.138
        _add_stone(
            f"PierAbutCopingFront_{ci}",
            (cw, 0.495, h_s),
            (cx_s, -1.8525, z_top_s - h_s * 0.5),
            mat_s="limestone_warm", bevel_s=0.025,
        )

    rear_coping_widths = [0.65, 0.695, 0.69, 0.65]  # staggered joints across -1.35..+1.35
    cur_x = -1.35
    for ci, cw in enumerate(rear_coping_widths):
        cx_s = cur_x + cw * 0.5
        cur_x += cw + 0.005
        z_top_s = 0.250 + (0.0010 if ci % 2 == 1 else -0.0010)
        h_s = 0.140
        _add_stone(
            f"PierAbutCopingRear_{ci}",
            (cw, 0.495, h_s),
            (cx_s, -2.3525, z_top_s - h_s * 0.5),
            mat_s="limestone_warm", bevel_s=0.025,
            rot_s=(math.radians(0.8), 0.0, 0.0),
        )

    # Feathered shoreward anchor threshold sill tucking into shore slope (Y_blend = -2.59..-2.68)
    _add_stone(
        "PierAbutShoreSill", (2.66, 0.14, 0.22),
        (0.0, -2.61, 0.115), mat_s="limestone_castle", bevel_s=0.022,
        rot_s=(math.radians(3.0), 0.0, 0.0),
    )

    # Corbelled stone timber-bearing shelf directly beneath the 3 oak stringers (Z_blend = -0.14..+0.015, Y_blend = -1.49..-1.62)
    _add_stone(
        "PierAbutCorbelShelf", (2.46, 0.15, 0.155),
        (0.0, -1.555, -0.0625), mat_s="limestone_castle", bevel_s=0.020,
    )
    for ci_k, kx_c in enumerate((-1.02, 0.0, 1.02)):
        _add_stone(
            f"PierAbutStringerCorbel_{ci_k}", (0.24, 0.20, 0.19),
            (kx_c, -1.535, -0.095), mat_s="limestone_warm", bevel_s=0.020,
        )

    # B) Battered "limestone_castle" / "stone_dark" Masonry Abutment Foundation extending down to Z_blend = -1.45m
    def _add_battered_masonry_tier(name_t, z0, z1, hx_bot, hx_top, y_front_bot, y_front_top, y_back, mat_t):
        bm_bw = bmesh.new()
        bot_pts = [(-hx_bot, y_front_bot, z0), (hx_bot, y_front_bot, z0), (hx_bot, y_back, z0), (-hx_bot, y_back, z0)]
        top_pts = [(-hx_top, y_front_top, z1), (hx_top, y_front_top, z1), (hx_top, y_back, z1), (-hx_top, y_back, z1)]
        vb = [bm_bw.verts.new(p) for p in bot_pts]
        vt = [bm_bw.verts.new(p) for p in top_pts]
        for k in range(4):
            nk = (k + 1) % 4
            bm_bw.faces.new((vb[k], vb[nk], vt[nk], vt[k]))
        bm_bw.faces.new(list(reversed(vb)))
        bm_bw.faces.new(vt)
        bmesh.ops.bevel(bm_bw, geom=bm_bw.edges[:], offset=0.024, segments=2, affect="EDGES", clamp_overlap=True)
        obj_bw = make_mesh_obj(name_t, bm_bw, mat_t, smooth_angle_deg=35.0)
        box_uv_project(obj_bw, scale=stone_uv)
        parts.append(obj_bw)

    # Upper dressed limestone retaining breast-wall (Z_blend = -0.34 .. +0.125m)
    _add_battered_masonry_tier(
        "PierAbutRetainingUpper", -0.34, 0.125,
        hx_bot=1.42, hx_top=1.35, y_front_bot=-1.545, y_front_top=-1.605, y_back=-2.66,
        mat_t="limestone_castle",
    )
    # Lower water-washed battered dark-stone masonry foundation (Z_blend = -1.45 .. -0.33m)
    _add_battered_masonry_tier(
        "PierAbutRetainingLower", -1.45, -0.33,
        hx_bot=1.55, hx_top=1.43, y_front_bot=-1.455, y_front_top=-1.540, y_back=-2.68,
        mat_t="stone_dark",
    )

    # Projecting beveled rusticated ashlar courses & corner quoins across the lakeward breast face
    quoin_courses = [
        ( 0.01, 0.22, -1.595, 1.38, "limestone_castle"),
        (-0.22, 0.23, -1.565, 1.42, "limestone_castle"),
        (-0.46, 0.24, -1.535, 1.46, "stone_dark"),
        (-0.72, 0.26, -1.505, 1.50, "stone_dark"),
    ]
    for qi, (qz, qh, qy_f, qhx, qmat) in enumerate(quoin_courses):
        for sx_q in (-1.0, 1.0):
            qw = 0.48 if (qi % 2 == 0) else 0.36
            qd = 0.36 if (qi % 2 == 1) else 0.48
            _add_stone(
                f"PierAbutQuoin_{qi}_{sx_q:+.0f}",
                (qw, qd, qh),
                (sx_q * (qhx - qw * 0.46), qy_f - qd * 0.46, qz),
                mat_s=qmat, bevel_s=0.022,
            )

    # C) Low Flanking Stone Cheek Curbs (X = ±1.36, Z_blend = +0.34m) & Stepped Masonry Wing-Walls
    for sx_w in (-1.0, 1.0):
        wtag = "R" if sx_w > 0 else "L"
        # Tier 1 (Pier-entry cheek curb centered at X = ±1.36, Y_blend = -1.60..-2.10, top Z_blend = +0.340m)
        _add_stone(
            f"PierCheekCurbCap1_{wtag}", (0.24, 0.50, 0.095),
            (sx_w * 1.360, -1.85, 0.2925), mat_s="limestone_warm", bevel_s=0.022,
        )
        _add_stone(
            f"PierCheekCurbBody1_{wtag}", (0.22, 0.48, 0.26),
            (sx_w * 1.360, -1.85, 0.12), mat_s="limestone_castle", bevel_s=0.018,
        )
        # Tier 2 (Mid stepped wing-wall at Y_blend = -2.10..-2.44, top Z_blend = +0.290m)
        _add_stone(
            f"PierWingCap2_{wtag}", (0.25, 0.35, 0.090),
            (sx_w * 1.390, -2.27, 0.245), mat_s="limestone_warm", bevel_s=0.022,
        )
        _add_stone(
            f"PierWingBody2_{wtag}", (0.24, 0.34, 0.52),
            (sx_w * 1.395, -2.27, -0.05), mat_s="limestone_castle", bevel_s=0.018,
        )
        # Tier 3 (Shoreward tapered wing-wall tail at Y_blend = -2.44..-2.68, top Z_blend = +0.220m, down to -1.45m)
        _add_stone(
            f"PierWingCap3_{wtag}", (0.26, 0.25, 0.085),
            (sx_w * 1.425, -2.555, 0.1775), mat_s="limestone_warm", bevel_s=0.020,
            rot_s=(math.radians(3.0), 0.0, 0.0),
        )
        _add_stone(
            f"PierWingWallRoot_{wtag}", (0.28, 0.58, 1.58),
            (sx_w * 1.430, -2.38, -0.66), mat_s="stone_dark", bevel_s=0.020,
        )

    # D) 5 Chiseled Mossy Shoreline Boulders ("stone_dark") nestled around X = ±1.55, Y_blend = -1.5..-2.4, Z_blend = -0.35..+0.12
    boulder_specs = [
        ((-1.55, -1.54, -0.15), (0.38, 0.33, 0.22), (0.14, -0.18,  0.42), 101),
        (( 1.55, -1.56, -0.13), (0.40, 0.34, 0.23), (-0.12, 0.20, -0.55), 102),
        ((-1.58, -2.06, -0.08), (0.34, 0.38, 0.20), (0.10,  0.14,  1.05), 103),
        (( 1.56, -2.14, -0.09), (0.36, 0.36, 0.21), (-0.16, -0.12, 0.85), 104),
        ((-1.48, -2.38, -0.06), (0.33, 0.31, 0.18), (0.18,  0.08, -0.35), 105),
    ]
    for bi, (b_loc, (brx, bry, brz), b_rot, b_seed) in enumerate(boulder_specs):
        bm_b = bmesh.new()
        bmesh.ops.create_icosphere(bm_b, subdivisions=2, radius=1.0)
        b_rng = random.Random(b_seed)
        # Carve crisp chiseled angular rock facets + flat bedded underside
        planes = [(Vector((0.0, 0.0, -1.0)), 0.62)]
        for _ in range(8):
            pn = Vector((b_rng.uniform(-1, 1), b_rng.uniform(-1, 1), b_rng.uniform(-0.4, 1.0))).normalized()
            planes.append((pn, b_rng.uniform(0.68, 0.86)))
        for v in bm_b.verts:
            p = Vector(v.co)
            for pn, pd in planes:
                d = p.dot(pn)
                if d > pd:
                    p -= pn * ((d - pd) * 0.82)
            jit = 1.0 + 0.07 * math.sin(p.x * 5.3 + b_seed) * math.cos(p.y * 4.7 - p.z * 5.1)
            v.co = Vector((p.x * brx * jit, p.y * bry * jit, p.z * brz * jit))
        boulder = make_mesh_obj(f"PierShoreBoulder_{bi}", bm_b, "stone_dark", smooth_angle_deg=34.0)
        boulder.location = b_loc
        boulder.rotation_euler = b_rot
        bpy.context.view_layer.update()
        box_uv_project(boulder, scale=0.78)
        parts.append(boulder)

    # 7. Lakeside Storytelling Props: Slatted "oak_wood" Fisherman's Crate on Pier Deck (X=-0.92, Y_blend=+1.85) + Harbor Ring Buoy!
    cr_x, cr_y, cr_z = -0.92, 1.85, 0.258
    cr_yaw = math.radians(11.0)
    cca, csa = math.cos(cr_yaw), math.sin(cr_yaw)

    def _crate_pt(lx_c, ly_c, lz_c):
        return (cr_x + lx_c * cca - ly_c * csa, cr_y + lx_c * csa + ly_c * cca, cr_z + lz_c)

    cw_h, cd_h, ch_t = 0.24, 0.17, 0.29  # 0.48m x 0.34m x 0.29m slatted oak fisherman's crate
    cr_floor = add_box("PierCrateFloor", (cw_h * 1.94, cd_h * 1.94, 0.020),
                       loc=_crate_pt(0.0, 0.0, 0.010), rot=(0.0, 0.0, cr_yaw),
                       mat="oak_wood", bevel=0.003)
    bpy.context.view_layer.update()
    box_uv_project(cr_floor, scale=1.2)
    parts.append(cr_floor)

    for sx_c in (-1.0, 1.0):
        for sy_c in (-1.0, 1.0):
            cpost = add_box(
                f"PierCratePost_{sx_c:+.0f}_{sy_c:+.0f}", (0.032, 0.032, ch_t),
                loc=_crate_pt(sx_c * (cw_h - 0.022), sy_c * (cd_h - 0.022), ch_t * 0.5),
                rot=(0.0, 0.0, cr_yaw), mat="oak_dark", bevel=0.003,
            )
            bpy.context.view_layer.update()
            box_uv_project(cpost, scale=1.4)
            parts.append(cpost)
            for sz_st in (0.028, ch_t - 0.026):
                cstrap = add_box(
                    f"PierCrateIron_{sx_c:+.0f}_{sy_c:+.0f}_{sz_st:.2f}", (0.044, 0.044, 0.022),
                    loc=_crate_pt(sx_c * (cw_h - 0.012), sy_c * (cd_h - 0.012), sz_st),
                    rot=(0.0, 0.0, cr_yaw), mat="wrought_iron", bevel=0.002,
                )
                bpy.context.view_layer.update()
                box_uv_project(cstrap, scale=1.8)
                parts.append(cstrap)

    # 3 Slatted "oak_wood" side tiers with authentic gaps
    for sl_i, sl_z in enumerate((0.048, 0.142, 0.236)):
        for sy_s in (-1.0, 1.0):
            slat_l = add_box(
                f"PierCrateLongSlat_{sl_i}_{sy_s:+.0f}", (cw_h * 2.02, 0.018, 0.072),
                loc=_crate_pt(0.0, sy_s * cd_h, sl_z), rot=(0.0, 0.0, cr_yaw),
                mat="oak_wood", bevel=0.003,
            )
            bpy.context.view_layer.update()
            box_uv_project(slat_l, scale=1.3)
            parts.append(slat_l)
        for sx_s in (-1.0, 1.0):
            slat_s = add_box(
                f"PierCrateShortSlat_{sl_i}_{sx_s:+.0f}", (0.018, cd_h * 1.92, 0.072),
                loc=_crate_pt(sx_s * cw_h, 0.0, sl_z), rot=(0.0, 0.0, cr_yaw),
                mat="oak_wood", bevel=0.003,
            )
            bpy.context.view_layer.update()
            box_uv_project(slat_s, scale=1.3)
            parts.append(slat_s)

    # Half-closed "oak_wood" lid plank resting slightly askew across top of crate + coiled fisherman's hemp rope
    cr_lid = add_box(
        "PierCrateTopSlat", (cw_h * 2.02, 0.15, 0.020),
        loc=_crate_pt(0.0, -0.075, ch_t + 0.010),
        rot=(0.0, 0.0, cr_yaw + math.radians(4.0)),
        mat="oak_wood", bevel=0.003,
    )
    bpy.context.view_layer.update()
    box_uv_project(cr_lid, scale=1.3)
    parts.append(cr_lid)

    # Coiled hemp fisherman's line perched atop the crate lid & trailing down onto the pier planks
    for fc_i in range(4):
        fcr = 0.024 + fc_i * 0.018
        fc_ring = add_torus_ring(
            f"PierCrateRopeCoil_{fc_i}", fcr, 0.010, major_segs=14, minor_segs=6,
            loc=_crate_pt(-0.08, -0.07, ch_t + 0.028), mat="wicker_basket",
        )
        box_uv_project(fc_ring, scale=2.0)
        parts.append(fc_ring)
    parts.append(add_tube(
        "PierCrateRopeDraped",
        [
            (*_crate_pt(-0.02, -0.06, ch_t + 0.028), 0.010),
            (*_crate_pt(0.11, 0.05, ch_t + 0.015), 0.010),
            (*_crate_pt(0.24, 0.11, ch_t - 0.01), 0.010),
            (*_crate_pt(0.27, 0.14, 0.14), 0.010),
            (*_crate_pt(0.29, 0.18, 0.014), 0.010),
        ],
        segs=5, mat="wicker_basket",
    ))
    # Two turned wooden cork net floats inside the open half of the crate
    for nf_i, nf_x in enumerate((-0.07, 0.05)):
        nfloat = add_uv_sphere(
            f"PierCrateNetFloat_{nf_i}", 0.036, 0.026, 0.026,
            loc=_crate_pt(nf_x, 0.08, 0.06), rot=(0.1, 0.2 * nf_i, cr_yaw + 0.4),
            segs=10, rings=8, mat="oak_wood",
        )
        box_uv_project(nfloat, scale=2.0)
        parts.append(nfloat)

    # B) Antique Brass & Canvas/Linen Ring Buoy Hung on the Harbor Lantern Post (lx=-1.26, ly=+5.35, Z_blend≈+1.16m)
    buoy_x = lx + 0.082  # pier-facing (+X) side of harbor lantern post so it clears outer moorings & reads crisply!
    buoy_y = ly
    buoy_z = 1.15
    buoy_R = 0.205
    buoy_r = 0.046

    # Forged "antique_bronze" collar & J-hook bracket mounted onto the harbor lantern post at Z_blend = +1.36m
    hk_collar = add_torus_ring(
        "PierBuoyPostCollar", 0.044, 0.009, major_segs=12, minor_segs=6,
        loc=(lx, ly, buoy_z + buoy_R + 0.015), mat="antique_bronze",
    )
    box_uv_project(hk_collar, scale=2.0)
    parts.append(hk_collar)
    parts.append(add_tube(
        "PierBuoyBrassHook",
        [
            (lx + 0.035, ly, buoy_z + buoy_R + 0.015, 0.008),
            (buoy_x - 0.010, ly, buoy_z + buoy_R + 0.012, 0.008),
            (buoy_x + 0.018, ly, buoy_z + buoy_R - 0.018, 0.007),
            (buoy_x + 0.030, ly, buoy_z + buoy_R + 0.016, 0.006),
        ],
        segs=6, mat="antique_bronze",
    ))

    # Painted canvas ring buoy torus ("sail_linen") standing vertically in the YZ plane (rot Y = 90 deg)
    buoy_torus = add_torus_ring(
        "PierHarborRingBuoy", buoy_R, buoy_r, major_segs=24, minor_segs=10,
        loc=(buoy_x, buoy_y, buoy_z), rot=(0.0, math.radians(90.0), 0.0),
        mat="sail_linen",
    )
    box_uv_project(buoy_torus, scale=1.6)
    parts.append(buoy_torus)

    # 4 Sewn crimson canvas quarter-bands ("banner_crimson") + antique brass grommet collars ("antique_bronze")
    for q_i in range(4):
        qa = q_i * (math.pi * 0.5) + math.pi * 0.25
        qy = buoy_y + buoy_R * math.cos(qa)
        qz = buoy_z + buoy_R * math.sin(qa)
        # Tube tangent in YZ plane is (-sin(qa), cos(qa)) -> rotate band around X by qa
        q_band = add_torus_ring(
            f"PierBuoyCrimsonBand_{q_i}", buoy_r + 0.002, 0.013, major_segs=12, minor_segs=6,
            loc=(buoy_x, qy, qz), rot=(qa, 0.0, 0.0), mat="banner_crimson",
        )
        q_brass = add_torus_ring(
            f"PierBuoyBrassEye_{q_i}", 0.016, 0.0045, major_segs=10, minor_segs=5,
            loc=(buoy_x, buoy_y + (buoy_R + buoy_r + 0.006) * math.cos(qa), buoy_z + (buoy_R + buoy_r + 0.006) * math.sin(qa)),
            rot=(0.0, math.radians(90.0), 0.0), mat="antique_bronze",
        )
        box_uv_project(q_band, scale=2.0)
        box_uv_project(q_brass, scale=2.4)
        parts.extend([q_band, q_brass])

    # Festooned perimeter hemp grab-line ("wicker_basket") looping around the 4 brass eyes & hanging from J-hook
    grab_pts = []
    n_gp = 32
    for k in range(n_gp + 1):
        ga = 2.0 * math.pi * k / n_gp
        festoon = 0.022 * abs(math.cos(2.0 * (ga - math.pi * 0.25)))
        gr = buoy_R + buoy_r + 0.008 + festoon
        grab_pts.append((buoy_x + 0.004, buoy_y + gr * math.cos(ga), buoy_z + gr * math.sin(ga), 0.0075))
    parts.append(add_tube("PierBuoyGrabLine", grab_pts, segs=5, mat="wicker_basket", cap=False))

    for o in parts:
        if o is not None and o.type == "MESH" and not o.data.uv_layers:
            box_uv_project(o, scale=0.85)

    pier = join_parts(parts, "LakesideWoodenPier", uv_scale=0.85)
    bmin = [round(min(v.co[k] for v in pier.data.vertices), 3) for k in range(3)]
    bmax = [round(max(v.co[k] for v in pier.data.vertices), 3) for k in range(3)]
    print(f"WOODEN_PIER BLENDER BOUNDS: X={bmin[0]}..{bmax[0]}, Y={bmin[1]}..{bmax[1]}, Z={bmin[2]}..{bmax[2]}")
    print(f"WOODEN_PIER THREEJS BOUNDS: X={bmin[0]}..{bmax[0]}, Y={bmin[2]}..{bmax[2]}, Z={round(-bmax[1], 3)}..{round(-bmin[1], 3)}")

    finalize_and_export(
        [pier], "wooden_pier.glb", uv_scale=0.85, bake_ao=True,
        ao_distance=2.2, ao_lift=0.46, preview_name="wooden_pier.png",
        preview_elev=22.0, ground_weathering=True,
        extra_ground_z_bands=[(-0.65, 0.14)],
    )


# ---------------------------------------------------------------------------
# Master Runner
# ---------------------------------------------------------------------------

BUILDERS = [
    ("roman_bust_a", build_roman_bust_a),
    ("roman_bust_b", build_roman_bust_b),
    ("hot_air_balloon", build_hot_air_balloon),
    ("white_horse", build_white_horse),
    ("sheep", build_sheep),
    ("oak_barrel", build_oak_barrel),
    ("wine_cart", build_wine_cart),
    ("rowboat", build_rowboat),
    ("garden_lamp", build_garden_lamp),
    ("stone_bench", build_stone_bench),
    ("wooden_pier", build_wooden_pier),
]


def main():
    only = None
    if "--" in sys.argv:
        extra = sys.argv[sys.argv.index("--") + 1:]
        if extra:
            only = set(extra)

    print("=" * 72)
    print("ARCADIA VALLEY — SCULPTURES, FAUNA & PROPS ARTISAN")
    print("=" * 72)
    for name, fn in BUILDERS:
        if only and name not in only:
            continue
        print(f"\n>>> Building {name} ...")
        fn()
    print("\nALL SELECTED ASSETS BUILT SUCCESSFULLY.")


if __name__ == "__main__":
    main()
