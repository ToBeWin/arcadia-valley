"""
Arcadia Valley — V4 Photorealistic SpeedTree / ArchViz Botanical & Vineyard Foundry (Blender 5.2 LTS).

Generates 9 photorealistic botanical & Tuscan vineyard GLB models in public/models/
plus 4-view golden-hour contact sheets in scripts/blender/previews/:
  1. cypress_a.glb      (11.8m Mediterranean Cupressus sempervirens, 304 feathery curved cards + fissured trunk/25 branches)
  2. cypress_b.glb      (9.2m slender curved Mediterranean cypress variant, 278 feathery curved cards + trunk/25 branches)
  3. olive_tree.glb     (6.0m ancient gnarled split-root Tuscan Olea europaea, pale silver-ash olive_bark, 5 boughs)
  4. olive_tree_b.glb   (5.4m leaning wind-swept 3-stem ancient Tuscan olive from gnarled burl, cascading silver-sage pads)
  5. olive_tree_c.glb   (6.4m wide-spreading century-old orchard olive, low-forked 4 irregular boughs, airy sunlit gaps)
  6. pine_tree.glb      (13.3m Italian Stone Pine Pinus pinea, root-flared S-curved trunk, 7 sinuous boughs, cloud sub-domes)
  7. pine_tree_b.glb    (11.8m wind-sculpted twin-forked coastal Stone Pine forking at z~4.6m into 2 asymmetric umbrella domes)
  8. grapevine_row.glb  (6.0m Tuscan vineyard trellis row, 3 gnarled vines, organic compound winged grape clusters)
  9. pergola_bay.glb    (4.2m macro hero limestone & oak pergola, stone curbs, terracotta planters, compound grape clusters)

Key Photorealism Architecture:
  - Zero solid metaball/icosphere blobs anywhere: every leaf & needle surface uses curved 2x2 quad
    botanical alpha-cutout spray cards (512x512 RGBA, lossless PNG, glTF alphaMode='MASK', doubleSided=True)
    with exact [0, 1] x [0, 1] UVs (v=0 at twig attachment stem, v=1 at outer tip).
  - Woody Trunk/Structure and Alpha-Cutout Foliage are exported as separate mesh objects per GLB
    so custom volumetric dome normals (SpeedTree normal transfer) and Three.js alphaToCoverage + leaf flutter stay pristine.
  - Foliage objects use analytical radial/vertical/tip botanical crown-depth vertex-color AO ("AO" attribute),
    while solid trunks/stone/grapes use Cycles GPU AO + analytical grape-cluster inner-crevice darkening.
  - Grape clusters feature organic compound shouldered silhouettes (main curved tapering bunch + 1-2 upper shoulder
    wings, 0.85..1.18x berry size variation, snug relaxation packing, short curved 0.05-0.09m green peduncles).

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b -P /Users/bingo/workspace/demo/arcadia-valley/scripts/blender/build_vineyard_flora.py
"""

import math
import os
import random
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import common
from common import (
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
    bake_vertex_ao,
    transfer_canopy_normals,
    finalize_and_export,
)


# ---------------------------------------------------------------------------
# Scene Setup & Blender 5.2 glTF Alpha-Mask / Cycles Transparency Configuration
# ---------------------------------------------------------------------------

def prepare_botanical_scene():
    """Reset Blender scene and raise Cycles transparent_max_bounces so 300+ layered
    alpha-cutout branchlet cards render with zero dark transparency-depth artifacts."""
    reset_scene()
    scene = bpy.context.scene
    scene.cycles.transparent_max_bounces = 64
    scene.cycles.max_bounces = 10


def _dilate_rgb_into_alpha(col, alpha, threshold=0.25, iters=12, fallback_rgb=(0.20, 0.32, 0.14)):
    """Morphologically bleed opaque leaf/needle RGB outward into transparent pixels
    so mipmaps and bilinear filtering never show dark or white fringes."""
    mask = alpha > threshold
    out = col.copy()
    filled = mask.copy()
    shifts = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for _ in range(iters):
        if np.all(filled):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(alpha.shape, dtype=np.float32)
        for dy, dx in shifts:
            s_col = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            s_msk = np.roll(np.roll(filled, dy, axis=0), dx, axis=1)
            w = s_msk.astype(np.float32)
            acc += s_col * w[..., None]
            cnt += w
        can_fill = (~filled) & (cnt > 0.5)
        if not np.any(can_fill):
            break
        out[can_fill] = acc[can_fill] / cnt[can_fill][..., None]
        filled |= can_fill

    unfilled = ~filled
    if np.any(unfilled):
        out[unfilled] = np.array(fallback_rgb, dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def _wire_gltf_alpha_mask(mat, cutoff=0.36):
    """Connect TexImage.Alpha -> Math(GREATER_THAN, cutoff) -> Principled.Alpha.
    In Blender 5.2 LTS, io_scene_gltf2 detects GREATER_THAN to export alphaMode='MASK'
    with exact alphaCutoff, and Cycles renders razor-crisp botanical alpha cutouts."""
    mat.use_backface_culling = False
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "CLIP"
        except Exception:
            pass
    if hasattr(mat, "alpha_threshold"):
        mat.alpha_threshold = cutoff

    nt = mat.node_tree
    if not nt:
        return mat
    nodes = nt.nodes
    links = nt.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf and "Specular IOR Level" in bsdf.inputs:
        # Velvety botanical micro-scatter prevents flat-plane white mirror flashes at grazing angles
        bsdf.inputs["Specular IOR Level"].default_value = 0.26
    tex_col = next(
        (n for n in nodes if n.type == "TEX_IMAGE" and n.image and n.image.name.endswith("_col")),
        None,
    )
    if bsdf and tex_col:
        existing_gt = next(
            (n for n in nodes if n.type == "MATH" and n.operation == "GREATER_THAN"),
            None,
        )
        if existing_gt is None:
            for l in list(bsdf.inputs["Alpha"].links):
                links.remove(l)
            gt = nodes.new("ShaderNodeMath")
            gt.operation = "GREATER_THAN"
            gt.inputs[1].default_value = cutoff
            links.new(tex_col.outputs["Alpha"], gt.inputs[0])
            links.new(gt.outputs["Value"], bsdf.inputs["Alpha"])
    return mat


# ---------------------------------------------------------------------------
# High-Resolution 512x512 RGBA Photorealistic Botanical Spray Atlases
# Oriented strictly so UV v=0.0 is twig attachment stem & UV v=1.0 is outer tip!
# (Note: common._array_to_blender_image flips row order [::-1], so we pass [::-1]
#  arrays to place numpy row 0 [v=0 stem] at Blender Image row 0 [UV v=0.0].)
# ---------------------------------------------------------------------------

def _build_grape_leaf_spray_arrays(size=512, warm_variant=False):
    """3 overlapping serrated 5-lobed veined Vitis vinifera palmate grape leaves
    whose petioles converge to (u=0.5, v=0.0) stem base and fan out toward v=1.0."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0  # -1..+1
    v = yy / (size - 1)                # 0.0 (attachment stem) .. 1.0 (apical tip)

    col = np.zeros((size, size, 3), dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.full((size, size), 0.5, dtype=np.float32)
    n_micro = common._fbm_tile(size, 24, 4, 211)
    n_macro = common._fbm_tile(size, 8, 3, 223)

    def stamp_leaf(hub_u, hub_v, scale, rot_rad, hue_shift, shade_mul):
        nonlocal col, alpha, height
        # Petiole curving smoothly from (0.0, 0.01) attachment stem up to (hub_u, hub_v)
        t_proj = np.clip(
            ((u - 0.0) * hub_u + (v - 0.01) * (hub_v - 0.01))
            / (hub_u * hub_u + (hub_v - 0.01) ** 2 + 1e-6),
            0.0, 1.0,
        )
        bow = math.sin(rot_rad) * 0.035 * np.sin(t_proj * math.pi)
        px_line = hub_u * t_proj + bow
        py_line = 0.01 + (hub_v - 0.01) * t_proj
        dist_pet = np.sqrt((u - px_line) ** 2 + (v - py_line) ** 2)
        pet_w = 0.019 * (1.0 - 0.25 * t_proj)
        stem_mask = ((dist_pet < pet_w) & (v >= 0.005) & (t_proj <= 1.02)).astype(np.float32)
        stem_col = np.array([0.35, 0.32, 0.16], dtype=np.float32) * shade_mul

        # Local leaf coordinates around hub (hub_u, hub_v)
        ca, sa = math.cos(rot_rad), math.sin(rot_rad)
        du = u - hub_u
        dv = (v - hub_v) * 1.95  # map v span [0..1] into symmetric [-1..1] aspect
        lx = (du * ca - dv * sa) / scale
        ly = (du * sa + dv * ca) / scale

        r = np.sqrt(lx * lx + ly * ly + 1e-6)
        theta = np.arctan2(lx, ly)  # 0 = apical central lobe (+ly), +-pi = basal cordate sinus

        # Authentic 5-lobed Vitis vinifera palmate envelope + deep sinuses + marginal teeth
        lobe_env = (
            0.66
            + 0.24 * np.cos(theta * 2.5) * (np.abs(theta) < 2.48)
            + 0.13 * np.cos(theta * 5.0)
        )
        for s_ang, depth in [(0.66, 0.27), (-0.66, 0.27), (1.48, 0.24), (-1.48, 0.24)]:
            lobe_env -= depth * np.exp(-((theta - s_ang) / 0.155) ** 2)
        notch = 0.44 * np.exp(-((np.pi - np.abs(theta)) / 0.38) ** 2)
        teeth = 0.046 * np.abs(np.sin(theta * 28.0)) * (np.abs(theta) < 2.75)
        max_r = np.clip(lobe_env - notch + teeth, 0.07, 1.15)

        mask = (r <= max_r).astype(np.float32)

        # Palmate primary veins + herringbone secondary & fine tertiary venation
        vein = np.zeros_like(r)
        for v_ang in [0.0, 0.56, -0.56, 1.22, -1.22]:
            d_ang = np.abs(theta - v_ang)
            vein = np.maximum(vein, np.exp(-(d_ang * r / 0.013) ** 2) * (r < max_r * 0.95))
        sec_vein = (
            np.exp(-((np.sin(r * 25.0 - np.abs(theta) * 5.2)) / 0.17) ** 2)
            * 0.46
            * (r < max_r * 0.92)
        )
        total_vein = np.clip(vein + sec_vein, 0.0, 1.0)

        radial_t = np.clip(r / (max_r + 1e-4), 0.0, 1.0)
        g_base = np.zeros((size, size, 3), dtype=np.float32)
        g_base[..., 0] = (0.17 + hue_shift * 0.11 + 0.09 * radial_t) * (0.82 + 0.34 * n_micro)
        g_base[..., 1] = (0.35 + hue_shift * 0.11 + 0.11 * radial_t) * (0.85 + 0.30 * n_micro)
        g_base[..., 2] = (0.10 + hue_shift * 0.03 + 0.02 * radial_t) * (0.82 + 0.28 * n_micro)
        g_base *= (0.90 + 0.20 * n_macro[..., None]) * shade_mul

        vein_col = np.array([0.43, 0.55, 0.21], dtype=np.float32) * shade_mul
        leaf_rgb = g_base * (1.0 - total_vein[..., None] * 0.54) + vein_col * (total_vein[..., None] * 0.54)

        # Ambient contact shadow from this leaf onto any previously stamped leaf underneath
        overlap = (alpha > 0.4) & (mask > 0.4)
        col = np.where(overlap[..., None], col * 0.80, col)

        # Stamp petiole then lamina on top
        col = np.where((stem_mask > 0.5)[..., None], stem_col, col)
        alpha = np.maximum(alpha, stem_mask)
        col = np.where((mask > 0.5)[..., None], leaf_rgb, col)
        height = np.where(mask > 0.5, 0.46 + 0.32 * total_vein + 0.14 * n_micro, height)
        alpha = np.maximum(alpha, mask)

    # 3 lush overlapping grape leaves fanning from bottom stem hub (v=0) to outer tip (v=1)
    stamp_leaf(-0.37, 0.34, 0.58,  0.54, -0.14, 0.90)
    stamp_leaf( 0.37, 0.36, 0.56, -0.50,  0.22, 0.95)
    stamp_leaf( 0.00, 0.46, 0.72,  0.03,  0.06, 1.03)

    if warm_variant:
        col = np.clip(col * np.array([1.20, 1.09, 0.88], dtype=np.float32), 0.0, 1.0)

    col = _dilate_rgb_into_alpha(col, alpha, fallback_rgb=(0.22, 0.38, 0.12))
    rough = np.clip(0.56 + 0.20 * (1.0 - n_micro), 0.48, 0.78)
    return col[::-1], rough[::-1], height[::-1], alpha[::-1]


def _build_cypress_twig_arrays(size=512):
    """Lush feathery Mediterranean Cupressus sempervirens fastigiate scale-foliage fan
    growing from v=0.0 woody stem attachment into dense, finely crinkled evergreen plumes."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0
    v = yy / (size - 1)
    n1 = common._fbm_tile(size, 16, 4, 301)
    n_med = common._fbm_tile(size, 36, 4, 311)
    n_fine = common._fbm_tile(size, 84, 3, 307)

    col = np.full((size, size, 3), [0.13, 0.24, 0.11], dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.full((size, size), 0.45, dtype=np.float32)
    rng = np.random.default_rng(317)

    # 5 ascending fastigiate woody-green cypress sub-stems fanning from (0, 0)
    plumes = [
        ( 0.00, 0.00, 0.90, 22),
        (-0.34, 0.05, 0.76, 16),
        ( 0.34, 0.05, 0.76, 16),
        (-0.58, 0.12, 0.58, 12),
        ( 0.58, 0.12, 0.58, 12),
    ]

    for p_ang, y_start, p_len, n_twigs in plumes:
        pca, psa = math.cos(p_ang), math.sin(p_ang)
        dx0 = u
        dy0 = v - y_start
        # Gently curve outer plumes back upward (authentic fastigiate Cupressus habit!)
        along0 = dx0 * psa + dy0 * pca
        perp0 = dx0 * pca - dy0 * psa + (p_ang * 0.26) * (np.clip(along0, 0.0, 1.0) ** 2)
        stem = (along0 >= 0.0) & (along0 < p_len * 0.72) & (np.abs(perp0) < 0.018 * (1.1 - along0))
        alpha = np.where(stem, 1.0, alpha)
        col = np.where(stem[..., None], np.array([0.27, 0.21, 0.14], dtype=np.float32), col)

        for i in range(n_twigs):
            tf = (i + 0.4) / n_twigs
            s_pos = tf * p_len * 0.88
            side = 1.0 if (i % 2 == 0) else -1.0
            # Locate branchlet origin along curved plume axis
            curve_off = -(p_ang * 0.26) * (s_pos ** 2)
            ox = psa * s_pos + pca * curve_off
            oy = y_start + pca * s_pos - psa * curve_off

            t_ang = p_ang * (1.0 - 0.35 * tf) + side * rng.uniform(0.24, 0.62)
            t_len = (1.05 - 0.58 * tf) * p_len * rng.uniform(0.36, 0.54)
            tca, tsa = math.cos(t_ang), math.sin(t_ang)
            la = (u - ox) * tsa + (v - oy) * tca
            lp = (u - ox) * tca - (v - oy) * tsa
            nt = np.clip(la / (t_len + 1e-4), 0.0, 1.0)

            # Fine crinkled scale-foliage tuft silhouette (feathery & rounded, never spiky!)
            tuft_w = (
                0.088
                * np.sin(np.clip(nt * 0.92 + 0.08, 0.0, 1.0) * math.pi)
                * (0.62 + 0.58 * np.abs(np.sin(la * 54.0 + i * 1.7)))
            )
            in_tuft = (la > -0.015) & (la < t_len) & (np.abs(lp) < tuft_w + (n_fine - 0.5) * 0.030)

            shade = rng.uniform(0.82, 1.18) * (0.86 + 0.24 * tf)
            twig_rgb = np.stack([
                (0.11 + 0.085 * nt) * shade * (0.82 + 0.36 * n1),
                (0.21 + 0.125 * nt) * shade * (0.84 + 0.34 * n_med),
                (0.095 + 0.040 * n_fine) * shade,
            ], axis=-1)
            col = np.where(in_tuft[..., None], twig_rgb, col)
            height = np.where(in_tuft, 0.48 + 0.40 * n_fine + 0.12 * n_med, height)
            alpha = np.where(in_tuft, 1.0, alpha)

    col = _dilate_rgb_into_alpha(col, alpha, fallback_rgb=(0.14, 0.25, 0.11))
    rough = np.clip(0.68 + 0.18 * (1.0 - n_fine), 0.58, 0.88)
    return col[::-1], rough[::-1], height[::-1], alpha[::-1]


def _build_olive_twig_arrays(size=512):
    """Authentic Tuscan Olea europaea branching woody shoot with ~46 narrow lanceolate leaves
    showing both deep dusty olive-green tops and shimmering silvery-sage undersides!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0
    v = yy / (size - 1)
    n1 = common._fbm_tile(size, 20, 4, 401)
    n_fine = common._fbm_tile(size, 56, 3, 419)

    col = np.full((size, size, 3), [0.27, 0.34, 0.22], dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.full((size, size), 0.45, dtype=np.float32)
    rough = np.full((size, size), 0.56, dtype=np.float32)
    rng = np.random.default_rng(409)

    # 5 forked silvery-taupe olive twigs fanning from (0, 0) stem base
    branches = [
        ( 0.02,  0.00, 0.00, 0.86, 11),
        ( 0.48,  0.00, 0.14, 0.68,  9),
        (-0.46,  0.00, 0.16, 0.66,  9),
        ( 0.78,  0.08, 0.26, 0.48,  7),
        (-0.75, -0.07, 0.28, 0.48,  7),
    ]

    leaf_records = []
    for b_ang, b_x0, b_y0, b_len, n_pairs in branches:
        ca, sa = math.cos(b_ang), math.sin(b_ang)
        dx, dy = u - b_x0, v - b_y0
        along = dx * sa + dy * ca
        perp = dx * ca - dy * sa
        wiggle = np.sin(along * 10.5 + b_ang * 3.0) * 0.018
        twig = (along >= -0.01) & (along <= b_len) & (np.abs(perp - wiggle) < 0.015 * (1.15 - along / (b_len + 0.25)))
        alpha = np.where(twig, 1.0, alpha)
        col = np.where(twig[..., None], np.array([0.38, 0.34, 0.28], dtype=np.float32), col)
        height = np.where(twig, 0.52, height)

        for p in range(1, n_pairs + 1):
            t = (p / (n_pairs + 0.4)) * b_len
            w_off = math.sin(t * 10.5 + b_ang * 3.0) * 0.018
            wx = b_x0 + sa * t + ca * w_off
            wy = b_y0 + ca * t - sa * w_off
            for side in (-1.0, 1.0):
                if p == n_pairs and side < 0:
                    l_ang = b_ang + rng.uniform(-0.12, 0.12)
                else:
                    l_ang = b_ang + side * rng.uniform(0.48, 0.98)
                l_len = rng.uniform(0.19, 0.27)
                l_wid = l_len * rng.uniform(0.19, 0.25)
                is_silver = rng.random() < 0.42
                shade = rng.uniform(0.86, 1.14)
                leaf_records.append((wx, wy, l_ang, l_len, l_wid, is_silver, shade))

    # Stamp leaves back-to-front so upper leaves cast subtle depth onto underlying leaves
    rng.shuffle(leaf_records)
    for wx, wy, l_ang, l_len, l_wid, is_silver, shade in leaf_records:
        lca, lsa = math.cos(l_ang), math.sin(l_ang)
        la = (u - wx) * lsa + (v - wy) * lca
        lp = (u - wx) * lca - (v - wy) * lsa
        bend_l = 0.06 * ((la / (l_len + 1e-4)) ** 2) * l_wid
        lp_c = lp - bend_l
        norm_t = np.clip(la / l_len, 0.0, 1.0)
        # Classic willow/lanceolate Olea europaea leaf contour with pointed tip & short petiole
        profile = np.power(np.maximum(0.0, np.sin(norm_t * math.pi)), 0.82) * l_wid
        in_leaf = (la > 0.0) & (la < l_len) & (np.abs(lp_c) < profile)
        in_pet = (la >= -0.025) & (la <= 0.015) & (np.abs(lp_c) < 0.008)

        if is_silver:
            # Iconic shimmering silvery-sage Tuscan olive leaf underside
            base_leaf = np.array([0.50, 0.56, 0.46], dtype=np.float32) * shade
            r_val = 0.68
        else:
            # Deep dusty Mediterranean olive-green waxy upper face
            base_leaf = np.array([0.20, 0.28, 0.16], dtype=np.float32) * shade
            r_val = 0.58

        midrib = np.exp(-((lp_c / (l_wid * 0.16 + 1e-4)) ** 2)) * 0.28
        leaf_rgb = base_leaf[None, None, :] * (0.86 + 0.28 * n1[..., None]) + midrib[..., None] * 0.11

        overlap = (alpha > 0.4) & in_leaf
        col = np.where(overlap[..., None], col * 0.84, col)

        comb = in_leaf | in_pet
        col = np.where(comb[..., None], leaf_rgb, col)
        height = np.where(in_leaf, 0.54 + 0.28 * (1.0 - np.abs(lp_c) / (profile + 1e-4)) + 0.08 * n_fine, height)
        rough = np.where(in_leaf, np.clip(r_val + 0.14 * (0.5 - n_fine), 0.52, 0.84), rough)
        alpha = np.where(comb, 1.0, alpha)

    col = _dilate_rgb_into_alpha(col, alpha, fallback_rgb=(0.30, 0.37, 0.25))
    return col[::-1], rough[::-1], height[::-1], alpha[::-1]


def _build_pine_twig_arrays(size=512):
    """Authentic Italian Stone Pine (Pinus pinea) multi-fascicle radiating needle spray!
    Tuned to rich, deep Mediterranean dark pine-needle emerald across layers 0..2 so
    backlit crowns NEVER look washed-out pale lime, growing from v=0.0 scaly pine twig to v=1.0 needle tips."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0
    v = yy / (size - 1)
    n1 = common._fbm_tile(size, 20, 3, 503)

    col = np.full((size, size, 3), [0.068, 0.142, 0.060], dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.full((size, size), 0.48, dtype=np.float32)
    rng = np.random.default_rng(517)

    # Scaly reddish-grey pine shoot at v=0..0.48 branching into 7 candelabra fascicle buds
    buds = [
        (-0.40, 0.24, -0.45, 0.86),
        ( 0.40, 0.25,  0.45, 0.86),
        (-0.27, 0.40, -0.26, 0.94),
        ( 0.27, 0.41,  0.26, 0.94),
        (-0.12, 0.50, -0.12, 0.96),
        ( 0.12, 0.50,  0.12, 0.96),
        ( 0.00, 0.26,  0.00, 0.92),
    ]

    # Draw woody twigs from (0, 0) to each fascicle bud
    for bx, by, _, _ in buds:
        t_p = np.clip((u * bx + v * by) / (bx * bx + by * by + 1e-5), 0.0, 1.0)
        dist = np.sqrt((u - bx * t_p) ** 2 + (v - by * t_p) ** 2)
        w_twig = 0.024 * (1.0 - 0.32 * t_p)
        in_stem = (dist < w_twig) & (v >= 0.0)
        bark_rgb = np.array([0.34, 0.21, 0.15], dtype=np.float32) * (0.80 + 0.38 * n1[..., None])
        col = np.where(in_stem[..., None], bark_rgb, col)
        height = np.where(in_stem, 0.56 + 0.15 * n1, height)
        alpha = np.where(in_stem, 1.0, alpha)

    # Stamp ~252 individual crisp pine needles across 3 rich dark-emerald depth layers
    needles = []
    for bx, by, center_ang, sc in buds:
        n_count = 36
        for k in range(n_count):
            frac = (k / (n_count - 1)) * 2.0 - 1.0  # -1..+1 fan
            ang = center_ang + frac * 1.16 + rng.uniform(-0.045, 0.045)
            n_len = rng.uniform(0.33, 0.48) * sc * (1.04 - 0.18 * (frac * frac))
            layer = k % 3  # 0=deep forest shadow, 1=mid dark pine emerald, 2=sunlit rich pine green
            bend = frac * rng.uniform(0.05, 0.11)
            needles.append((layer, bx, by, ang, n_len, bend, rng.uniform(0.90, 1.08)))

    needles.sort(key=lambda item: item[0])
    for layer, bx, by, ang, n_len, bend, tone in needles:
        ca, sa = math.cos(ang), math.sin(ang)
        dx = u - bx
        dy = v - by
        along = dx * sa + dy * ca
        perp = dx * ca - dy * sa - bend * ((np.clip(along, 0.0, 1.0)) ** 2)
        t_n = np.clip(along / (n_len + 1e-5), 0.0, 1.0)
        half_w = 0.0142 * (1.0 - 0.62 * (t_n ** 1.6))
        in_ndl = (along >= 0.0) & (along <= n_len) & (np.abs(perp) <= half_w)

        if layer == 0:
            c0 = np.array([0.046, 0.108, 0.048], dtype=np.float32) * tone
            c1 = np.array([0.078, 0.160, 0.068], dtype=np.float32) * tone
        elif layer == 1:
            c0 = np.array([0.072, 0.148, 0.062], dtype=np.float32) * tone
            c1 = np.array([0.114, 0.212, 0.086], dtype=np.float32) * tone
        else:
            c0 = np.array([0.096, 0.184, 0.076], dtype=np.float32) * tone
            c1 = np.array([0.148, 0.262, 0.104], dtype=np.float32) * tone

        ndl_rgb = (c0[None, None, :] * (1.0 - t_n[..., None]) + c1[None, None, :] * t_n[..., None]) * (0.88 + 0.22 * n1[..., None])
        sheath = in_ndl & (t_n < 0.075)
        ridge = 1.0 - np.abs(perp) / (half_w + 1e-5)

        col = np.where(in_ndl[..., None], ndl_rgb * (0.86 + 0.22 * ridge[..., None]), col)
        col = np.where(sheath[..., None], np.array([0.42, 0.37, 0.30], dtype=np.float32), col)
        height = np.where(in_ndl, 0.52 + 0.28 * ridge + 0.06 * layer, height)
        alpha = np.where(in_ndl, 1.0, alpha)

    col = _dilate_rgb_into_alpha(col, alpha, fallback_rgb=(0.086, 0.172, 0.072))
    rough = np.clip(0.64 + 0.18 * (1.0 - n1), 0.55, 0.86)
    return col[::-1], rough[::-1], height[::-1], alpha[::-1]


def get_botanical_card_material(mat_key):
    """Build or fetch high-res RGBA alpha-cutout botanical spray material
    with strict v=0 (stem) -> v=1 (tip) orientation and glTF alphaMode='MASK'.
    Uses common.py's 1024x1024 double-serrated 'grape_leaf_card' / 'grape_leaf_warm'
    and 512x512 'geranium_flower_card' / 'ivy_leaf_card' directly."""
    if mat_key in ("grape_leaf_card", "grape_leaf_warm"):
        return _wire_gltf_alpha_mask(get_material(mat_key), cutoff=0.38)

    if mat_key in ("geranium_flower_card", "ivy_leaf_card"):
        return _wire_gltf_alpha_mask(get_material(mat_key), cutoff=0.36)

    if mat_key in bpy.data.materials:
        return bpy.data.materials[mat_key]

    if mat_key == "cypress_twig_card":
        c, r, h, a = _build_cypress_twig_arrays(512)
        mat = common._make_pbr_mat(
            mat_key, c, r, h, normal_strength=0.90, alpha_arr=a,
            alpha_threshold=0.36, double_sided=True, use_ao_vc=True, uv_scale=1.0,
        )
        return _wire_gltf_alpha_mask(mat, cutoff=0.36)

    if mat_key == "olive_twig_card":
        c, r, h, a = _build_olive_twig_arrays(512)
        mat = common._make_pbr_mat(
            mat_key, c, r, h, normal_strength=0.90, alpha_arr=a,
            alpha_threshold=0.36, double_sided=True, use_ao_vc=True, uv_scale=1.0,
        )
        return _wire_gltf_alpha_mask(mat, cutoff=0.36)

    if mat_key == "pine_twig_card":
        c, r, h, a = _build_pine_twig_arrays(512)
        mat = common._make_pbr_mat(
            mat_key, c, r, h, normal_strength=0.90, alpha_arr=a,
            alpha_threshold=0.36, double_sided=True, use_ao_vc=True, uv_scale=1.0,
        )
        return _wire_gltf_alpha_mask(mat, cutoff=0.36)

    return get_material(mat_key)


# ---------------------------------------------------------------------------
# Curved 2x2 & Doubly-Curved 3x3 Botanical Spray Card Builders
# ---------------------------------------------------------------------------

def add_curved_foliage_card(bm, uv_layer, origin, dir_vec, up_vec, width, length,
                            bend=0.18, cup=0.14, mat_index=0, grid_divs=2, twist=0.0):
    """Create a curved NxN quad botanical spray patch (`grid_divs=2` -> 4 quads for distant tree
    crowns; `grid_divs=3` -> 3x3 = 9 quads, 16 verts for macro doubly-curved grape/floral sprays)
    with longitudinal gravity droop (-Z arch toward v=1.0), transverse midrib V-cupping,
    optional asymmetric lamina twist, and exact [0..1] x [0..1] UVs (v=0 stem, v=1 outer tip)."""
    fwd = Vector(dir_vec)
    if fwd.length < 1e-6:
        fwd = Vector((0.0, 0.0, 1.0))
    else:
        fwd.normalize()

    up_h = Vector(up_vec)
    if up_h.length < 1e-6:
        up_h = Vector((0.0, 0.0, 1.0))

    right = fwd.cross(up_h)
    if right.length < 1e-5:
        fallback = Vector((1.0, 0.0, 0.0)) if abs(fwd.z) > 0.85 else Vector((0.0, 0.0, 1.0))
        right = fwd.cross(fallback)
    right.normalize()
    up = right.cross(fwd).normalized()

    orig = Vector(origin)
    half_w = width * 0.5
    n_pts = max(2, int(grid_divs)) + 1
    inv_d = 1.0 / (n_pts - 1)
    grid = [[None] * n_pts for _ in range(n_pts)]

    for iu in range(n_pts):
        u = iu * inv_d
        xn = (u - 0.5) * 2.0  # -1.0 .. +1.0
        for iv in range(n_pts):
            v = iv * inv_d     # 0.0 (petiole stem) .. 1.0 (outer leaf tip)
            # Longitudinal petiole lift near base transitioning into smooth downward arch toward tip
            arch_z = -bend * length * (v * v - 0.24 * v)
            if n_pts >= 4:
                # 3x3 macro botanical profile: crisp midrib V-cupping + soft outer lobe reflex
                v_env = 0.28 + 0.86 * math.sin(min(1.0, v * 1.12) * math.pi * 0.82)
                cup_z = cup * half_w * (0.66 * abs(xn) + 0.52 * (xn * xn) - 0.16 * (xn ** 4)) * v_env
            else:
                cup_z = cup * half_w * (xn * xn)

            along = v * length * (1.0 - 0.08 * abs(bend) * v * v)
            trans_vec = right * (xn * half_w) + up * cup_z
            if abs(twist) > 1e-5 or n_pts >= 4:
                tw_ang = twist * (v ** 1.15) + (0.05 * math.sin(v * math.pi * 2.0) * xn if n_pts >= 4 else 0.0)
                trans_vec = Matrix.Rotation(tw_ang, 3, fwd) @ trans_vec

            grav_drop = (
                Vector((0.0, 0.0, -0.42 * bend * length * (v ** 1.85)))
                if bend > 0
                else Vector((0.0, 0.0, 0.0))
            )
            pos = orig + fwd * along + up * (arch_z * 0.65) + trans_vec + grav_drop
            grid[iu][iv] = bm.verts.new(pos)

    for iu in range(n_pts - 1):
        u0, u1 = iu * inv_d, (iu + 1) * inv_d
        for iv in range(n_pts - 1):
            v0, v1 = iv * inv_d, (iv + 1) * inv_d
            v_bl = grid[iu][iv]
            v_br = grid[iu + 1][iv]
            v_tr = grid[iu + 1][iv + 1]
            v_tl = grid[iu][iv + 1]
            try:
                f = bm.faces.new((v_bl, v_br, v_tr, v_tl))
                f.smooth = True
                f.material_index = mat_index
                f.loops[0][uv_layer].uv = (u0, v0)
                f.loops[1][uv_layer].uv = (u1, v0)
                f.loops[2][uv_layer].uv = (u1, v1)
                f.loops[3][uv_layer].uv = (u0, v1)
            except ValueError:
                pass


def add_grape_leaf_spray(bm, uv_layer, origin, dir_vec, up_vec, width, length,
                         bend=0.24, cup=0.17, twist=0.14, mat_index=0, grid_divs=3):
    """Build a doubly-curved botanical leaf/floral spray card (3x3 macro or 2x2 hillside LOD)
    with longitudinal -Z gravity droop, midrib V-cupping, and subtle asymmetric lamina twist."""
    add_curved_foliage_card(
        bm, uv_layer, origin, dir_vec, up_vec,
        width=width, length=length,
        bend=bend, cup=cup, mat_index=mat_index,
        grid_divs=grid_divs, twist=twist,
    )


def make_foliage_mesh_obj(name, bm, materials):
    """Convert open curved-card foliage BMesh to Mesh Object WITHOUT recalc_face_normals
    so every card preserves its exact outward/upward +up normal prior to dome normal transfer."""
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj)
    mat_list = materials if isinstance(materials, (list, tuple)) else [materials]
    for m in mat_list:
        if isinstance(m, str):
            m = get_botanical_card_material(m)
        obj.data.materials.append(m)
    return obj


def bake_analytical_foliage_ao(obj, ao_eval_fn, warm_sun_tint=(0.025, 0.015, -0.018)):
    """AAA SpeedTree Crown-Depth Secret: write smooth analytical botanical self-occlusion
    directly into the 'AO' BYTE_COLOR corner attribute (darker 0.52..0.56 inside crown core &
    twig bases, brighter 1.0 at sunlit outer/upper leaf tips) with zero Cycles intersection artifacts."""
    mesh = obj.data
    if "AO" in mesh.color_attributes:
        mesh.color_attributes.remove(mesh.color_attributes["AO"])
    attr = mesh.color_attributes.new(name="AO", type="BYTE_COLOR", domain="CORNER")
    mesh.color_attributes.active_color = attr
    mesh.color_attributes.render_color_index = list(mesh.color_attributes).index(attr)

    uv_layer = mesh.uv_layers.active
    n_loops = len(mesh.loops)
    rgba = np.ones((n_loops, 4), dtype=np.float32)
    mat_w = obj.matrix_world

    for li in range(n_loops):
        vi = mesh.loops[li].vertex_index
        wp = mat_w @ mesh.vertices[vi].co
        uv_v = uv_layer.data[li].uv[1] if uv_layer is not None else 0.5
        ao = float(ao_eval_fn(wp, uv_v))
        ao = max(0.45, min(1.0, ao))
        # Subtle warm sunlight lift on exposed outer tips, cool ambient depth in inner shadow
        sun_amt = max(0.0, (ao - 0.68) / 0.32)
        rgba[li, 0] = min(1.0, max(0.0, ao + sun_amt * warm_sun_tint[0]))
        rgba[li, 1] = min(1.0, max(0.0, ao + sun_amt * warm_sun_tint[1]))
        rgba[li, 2] = min(1.0, max(0.0, ao + sun_amt * warm_sun_tint[2]))
        rgba[li, 3] = 1.0

    attr.data.foreach_set("color", rgba.ravel())


def transfer_subcrown_normals(obj, subcrown_centers, global_center, sub_weight=0.68, blend=0.80):
    """Multi-dome SpeedTree normal transfer: blends each foliage card loop normal toward its
    nearest botanical sub-crown dome normal + overall tree dome normal for plush 3D cloud shading."""
    if not subcrown_centers:
        transfer_canopy_normals(obj, global_center, blend=blend)
        return
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.loops) == 0:
        return
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    sc_vecs = [Vector(c) for c in subcrown_centers]
    gc = Vector(global_center)
    mat_w = obj.matrix_world
    inv_rot = mat_w.to_3x3().inverted().transposed()

    loop_normals = []
    for poly in mesh.polygons:
        fn = poly.normal
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            wp = mat_w @ mesh.vertices[vi].co
            nearest_sc = min(sc_vecs, key=lambda c: (wp - c).length_squared)

            d_sub = wp - nearest_sc
            d_sub.z *= 0.72
            d_sub = Vector((0, 0, 1)) if d_sub.length < 1e-4 else d_sub.normalized()

            d_glob = wp - gc
            d_glob.z *= 0.65
            d_glob = Vector((0, 0, 1)) if d_glob.length < 1e-4 else d_glob.normalized()

            out_dir = (d_sub * sub_weight + d_glob * (1.0 - sub_weight))
            out_dir = Vector((0, 0, 1)) if out_dir.length < 1e-4 else out_dir.normalized()

            local_out = (inv_rot @ out_dir).normalized()
            # Ensure card face normal aligns constructively with outward dome hemisphere
            fn_aligned = fn if fn.dot(local_out) >= -0.15 else -fn
            n = fn_aligned * (1.0 - blend) + local_out * blend
            n = Vector((0, 0, 1)) if n.length < 1e-5 else n.normalized()
            loop_normals.append((n.x, n.y, n.z))

    mesh.normals_split_custom_set(loop_normals)


def transfer_columnar_cypress_normals(obj, spine_fn, total_height, blend=0.80):
    """Columnar flame-dome SpeedTree normal transfer tailored to tall Tuscan cypresses
    so outward normals radiate horizontally/upward from the central trunk spine at every height."""
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.loops) == 0:
        return
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mat_w = obj.matrix_world
    inv_rot = mat_w.to_3x3().inverted().transposed()

    loop_normals = []
    for poly in mesh.polygons:
        fn = poly.normal
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            wp = mat_w @ mesh.vertices[vi].co
            sx, sy = spine_fn(wp.z)
            h_frac = max(0.0, min(1.0, wp.z / max(1.0, total_height)))
            # Radial outward from spine + natural upward sun-catching lift increasing toward spire tip
            out_dir = Vector((wp.x - sx, wp.y - sy, 0.28 + 0.42 * (h_frac ** 1.6)))
            if out_dir.length < 1e-4:
                out_dir = Vector((0.0, 0.0, 1.0))
            else:
                out_dir.normalize()
            local_out = (inv_rot @ out_dir).normalized()
            fn_aligned = fn if fn.dot(local_out) >= -0.15 else -fn
            n = fn_aligned * (1.0 - blend) + local_out * blend
            n = Vector((0, 0, 1)) if n.length < 1e-5 else n.normalized()
            loop_normals.append((n.x, n.y, n.z))

    mesh.normals_split_custom_set(loop_normals)


# ---------------------------------------------------------------------------
# Woody Trunk, Helical Tendril, and Smooth 14x10 Ellipsoid Grape Cluster Helpers
# ---------------------------------------------------------------------------

def add_organic_tube_to_bm(bm, points_xyzr, segs=8, cap_start=True, cap_end=True,
                           twist_rate=0.0, bark_flute=0.0, flute_freq=4,
                           uv_u_scale=1.0, uv_v_scale=1.0, uv_twist=0.0, seed=0.0):
    """Append an organic variable-radius gnarled bark tube with clean cylindrical UVs.
    Note: common._gen_wood(..., bark=True) has vertical fissures along X (U), so U wraps
    around circumference (with optional helical `uv_twist` so twisting vines never show
    straight parallel stripes) and V runs along branch length!"""
    if len(points_xyzr) < 2:
        return
    uv_layer = bm.loops.layers.uv.verify()
    pts = [Vector((p[0], p[1], p[2])) for p in points_xyzr]
    rads = [p[3] for p in points_xyzr]

    prev_n = Vector((1.0, 0.0, 0.0))
    rings = []
    arc_lens = [0.0]
    for i in range(1, len(pts)):
        arc_lens.append(arc_lens[-1] + (pts[i] - pts[i - 1]).length)

    for idx, (p, r, s_len) in enumerate(zip(pts, rads, arc_lens)):
        if idx == 0:
            t = pts[1] - pts[0]
        elif idx == len(pts) - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[idx + 1] - pts[idx - 1]
        t = Vector((0.0, 0.0, 1.0)) if t.length < 1e-6 else t.normalized()

        n = prev_n - t * prev_n.dot(t)
        if n.length < 1e-4:
            ref = Vector((0.0, 1.0, 0.0)) if abs(t.x) > 0.8 else Vector((1.0, 0.0, 0.0))
            n = ref - t * ref.dot(t)
        n.normalize()
        prev_n = n
        b = t.cross(n).normalized()

        ring = []
        twist = s_len * twist_rate
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            r_mod = r
            if bark_flute > 0.0:
                flute = (
                    math.sin(a * flute_freq + twist + seed) * 0.65
                    + math.cos(a * max(2, flute_freq - 1) - s_len * 1.4 + seed) * 0.35
                )
                r_mod = r * (1.0 + bark_flute * flute)
            offset = (n * math.cos(a + twist * 0.35) + b * math.sin(a + twist * 0.35)) * r_mod
            ring.append(bm.verts.new(p + offset))
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        v0 = arc_lens[k] * uv_v_scale
        v1 = arc_lens[k + 1] * uv_v_scale
        u_sh0 = arc_lens[k] * uv_twist + 0.06 * math.sin(arc_lens[k] * 2.3 + seed) * (1.0 if abs(uv_twist) > 1e-5 else 0.0)
        u_sh1 = arc_lens[k + 1] * uv_twist + 0.06 * math.sin(arc_lens[k + 1] * 2.3 + seed) * (1.0 if abs(uv_twist) > 1e-5 else 0.0)
        for s in range(segs):
            ns = (s + 1) % segs
            u0_a = (s / segs) * uv_u_scale + u_sh0
            u1_a = ((s + 1) / segs) * uv_u_scale + u_sh0
            u0_b = (s / segs) * uv_u_scale + u_sh1
            u1_b = ((s + 1) / segs) * uv_u_scale + u_sh1
            try:
                f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
                f.smooth = True
                f.loops[0][uv_layer].uv = (u0_a, v0)
                f.loops[1][uv_layer].uv = (u1_a, v0)
                f.loops[2][uv_layer].uv = (u1_b, v1)
                f.loops[3][uv_layer].uv = (u0_b, v1)
            except ValueError:
                pass

    if cap_start and len(rings[0]) >= 3:
        try:
            f = bm.faces.new(list(reversed(rings[0])))
            f.smooth = True
            for li, lp in enumerate(f.loops):
                ang = 2.0 * math.pi * li / len(rings[0])
                lp[uv_layer].uv = (0.5 + 0.12 * math.cos(ang), 0.12 * math.sin(ang))
        except ValueError:
            pass
    if cap_end and len(rings[-1]) >= 3:
        try:
            f = bm.faces.new(rings[-1])
            f.smooth = True
            v_end = arc_lens[-1] * uv_v_scale
            for li, lp in enumerate(f.loops):
                ang = 2.0 * math.pi * li / len(rings[-1])
                lp[uv_layer].uv = (0.5 + 0.12 * math.cos(ang), v_end + 0.12 * math.sin(ang))
        except ValueError:
            pass


def add_helical_tendril_to_bm(bm, start_pos, axis_dir, length=0.20, coil_radius=0.018,
                              turns=3.8, base_r=0.0040, tip_r=0.0015, steps=15, segs=5,
                              phase=0.0):
    """Add a delicate curling helical grapevine tendril (`cirrus`, r = 0.004..0.0015m) into `bm`."""
    d = Vector(axis_dir)
    d = Vector((0.0, 0.0, 1.0)) if d.length < 1e-5 else d.normalized()
    ref = Vector((0.0, 1.0, 0.0)) if abs(d.x) > 0.8 else Vector((1.0, 0.0, 0.0))
    u = ref.cross(d).normalized()
    v = d.cross(u).normalized()

    p0 = Vector(start_pos)
    pts = []
    for i in range(steps + 1):
        t = i / steps
        # Tightening watch-spring botanical helix envelope toward curling tip
        env = math.sin(min(1.0, t * 1.55) * math.pi * 0.5) * (1.0 - 0.42 * (t ** 1.7))
        ang = phase + (t ** 1.08) * turns * 2.0 * math.pi
        cr = coil_radius * env
        sag = Vector((0.0, 0.0, -0.024 * t * t))
        pos = p0 + d * (t * length) + (u * math.cos(ang) + v * math.sin(ang)) * cr + sag
        r = base_r * (1.0 - t) + tip_r * t
        pts.append((pos.x, pos.y, pos.z, r))

    add_organic_tube_to_bm(bm, pts, segs=segs, cap_start=False, cap_end=True, uv_v_scale=3.5)


def build_coiling_tendril_tube(name, shoot_origin, host_pt, host_axis, host_radius=0.012,
                               coil_span=0.14, turns=3.8, base_r=0.0040, tip_r=0.0015,
                               mat_stem=None, phase=0.0):
    """Build a `common.add_tube` helical vine tendril (`cirrus`, r = 0.004..0.0015m) that
    reaches from `shoot_origin` and coils snugly around an overhead cross-rafter, purlin,
    or main trellis wire (`host_pt`, `host_axis`, `host_radius`) with a curled free tip."""
    ax = Vector(host_axis)
    ax = Vector((1.0, 0.0, 0.0)) if ax.length < 1e-5 else ax.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(ax.z) < 0.85 else Vector((0.0, 1.0, 0.0))
    u = ref.cross(ax).normalized()
    v = ax.cross(u).normalized()

    p_shoot = Vector(shoot_origin)
    p_host = Vector(host_pt)
    wrap_r = host_radius + 0.0042

    pts = []
    # 3-point curved reach stem from vine shoot/cordon onto the host timber/wire surface
    first_coil_ang = phase
    p_touch = p_host - ax * (coil_span * 0.5) + (u * math.cos(first_coil_ang) + v * math.sin(first_coil_ang)) * wrap_r
    p_mid = p_shoot.lerp(p_touch, 0.52) + Vector((0.0, 0.0, -0.012))
    pts.append((p_shoot.x, p_shoot.y, p_shoot.z, base_r))
    pts.append((p_mid.x, p_mid.y, p_mid.z, base_r * 0.88))

    # Tight helical coiling around the rafter/wire + free curling watch-spring tail
    coil_steps = 16
    for i in range(coil_steps + 1):
        t = i / coil_steps
        ang = phase + t * turns * 2.0 * math.pi
        if t <= 0.78:
            wt = t / 0.78
            c_center = p_host + ax * ((wt - 0.5) * coil_span)
            cr = wrap_r * (1.0 - 0.04 * math.sin(wt * math.pi * 3.0))
        else:
            # Free curling tip trailing off the support
            ft = (t - 0.78) / 0.22
            c_center = p_host + ax * (0.5 * coil_span + ft * 0.035) + Vector((0.0, 0.0, -0.022 * ft * ft))
            cr = wrap_r * (1.0 - 0.58 * ft)
        pos = c_center + (u * math.cos(ang) + v * math.sin(ang)) * cr
        rad = (base_r * 0.80) * (1.0 - t) + tip_r * t
        pts.append((pos.x, pos.y, pos.z, rad))

    return add_tube(name, pts, segs=5, mat=mat_stem, cap=True, smooth_deg=78.0)


def build_flared_root_buttresses(prefix, mat_bark, trunk_xy=(0.0, 0.0), trunk_r=0.36,
                                 n_roots=5, reach_range=(0.34, 0.52), rng=None, seed=0.0):
    """Build 4-5 short gnarled surface root buttresses using `common.add_tube` tapering
    from `z = +0.42m` at the trunk base (`r = 0.14m`) outward across grade (`z = 0.0..-0.18m`)
    and diving cleanly downward into the hillside soil (`z = -0.44m`, `r = 0.035m`) so tree
    trunks grip sloped hillsides organically without horizontal tips poking into thin air."""
    if rng is None:
        rng = random.Random(int(seed * 100) + 17)
    bx, by = trunk_xy
    objs = []
    for i in range(n_roots):
        base_ang = i * (2.0 * math.pi / n_roots) + rng.uniform(-0.22, 0.22) + seed * 0.37
        reach = rng.uniform(reach_range[0], reach_range[1])
        bend_dir = 1.0 if (i % 2 == 0) else -1.0

        # Emerges at z = +0.42m (r = 0.14m), flares across grade to z = -0.18m (r = 0.052m),
        # and curves downward into hillside earth to z = -0.44m (r = 0.035m)
        stations = [
            (0.00,  0.42, 0.140, trunk_r * 0.50),
            (0.24,  0.22, 0.118, trunk_r * 0.78 + reach * 0.24),
            (0.50,  0.04, 0.092, trunk_r * 0.92 + reach * 0.58),
            (0.76, -0.18, 0.054, trunk_r * 0.96 + reach * 0.90),
            (1.00, -0.44, 0.035, trunk_r * 0.96 + reach * 1.00),
        ]
        pts = []
        for st_t, z_val, r_val, rad_dist in stations:
            ang = base_ang + bend_dir * math.sin(st_t * math.pi) * rng.uniform(0.08, 0.18)
            knuckle_z = z_val + (0.024 if abs(st_t - 0.50) < 0.05 else 0.0) * rng.uniform(0.6, 1.2)
            px = bx + math.cos(ang) * rad_dist
            py = by + math.sin(ang) * rad_dist
            pts.append((px, py, knuckle_z, r_val * rng.uniform(0.94, 1.06)))
        objs.append(add_tube(f"{prefix}_RootButtress_{i}", pts, segs=7, mat=mat_bark, cap=True, smooth_deg=72.0))
    return objs


def add_smooth_ellipsoid_berry_to_bm(bm, uv_layer, center, rx, ry, rz, rot_mat,
                                     u_segs=10, v_segs=6, uv_offset=(0.0, 0.0),
                                     ovoid_taper=0.075):
    """Build a 100% smooth prolate/ovoid wine-grape berry (`f.smooth = True` on EVERY face,
    subtle botanical ovoid teardrop contour: fuller lower belly toward `-rz`, gently tapered
    pedicel shoulder toward `+rz` where the stem receptacle seats, spherical UVs)."""
    c = Vector(center)
    v_bot = bm.verts.new(c + (rot_mat @ Vector((0.0, 0.0, -rz))))
    v_top = bm.verts.new(c + (rot_mat @ Vector((0.0, 0.0,  rz))))

    rings = []
    for j in range(1, v_segs):
        phi = -math.pi * 0.5 + math.pi * (j / v_segs)
        cp = math.cos(phi)
        sp = math.sin(phi)
        # Subtle ovoid fullness in lower half (sp < 0) and gentle taper toward pedicel top (sp > 0)
        ovoid_scale = 1.0 - ovoid_taper * sp
        ring = []
        for i in range(u_segs):
            theta = 2.0 * math.pi * (i / u_segs)
            local = Vector((
                rx * ovoid_scale * cp * math.cos(theta),
                ry * ovoid_scale * cp * math.sin(theta),
                rz * sp,
            ))
            ring.append(bm.verts.new(c + (rot_mat @ local)))
        rings.append(ring)

    uo, vo = uv_offset
    # Bottom polar cap triangles
    r_first = rings[0]
    v_uv1 = 1.0 / v_segs
    for i in range(u_segs):
        ni = (i + 1) % u_segs
        u0 = i / u_segs + uo
        u1 = (i + 1) / u_segs + uo
        f = bm.faces.new((v_bot, r_first[ni], r_first[i]))
        f.smooth = True
        f.loops[0][uv_layer].uv = (0.5 * (u0 + u1), vo)
        f.loops[1][uv_layer].uv = (u1, v_uv1 + vo)
        f.loops[2][uv_layer].uv = (u0, v_uv1 + vo)

    # Middle quad latitude bands
    for j in range(len(rings) - 1):
        r0 = rings[j]
        r1 = rings[j + 1]
        vj0 = (j + 1) / v_segs + vo
        vj1 = (j + 2) / v_segs + vo
        for i in range(u_segs):
            ni = (i + 1) % u_segs
            u0 = i / u_segs + uo
            u1 = (i + 1) / u_segs + uo
            f = bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
            f.smooth = True
            f.loops[0][uv_layer].uv = (u0, vj0)
            f.loops[1][uv_layer].uv = (u1, vj0)
            f.loops[2][uv_layer].uv = (u1, vj1)
            f.loops[3][uv_layer].uv = (u0, vj1)

    # Top polar cap triangles
    r_last = rings[-1]
    v_uv_last = (v_segs - 1) / v_segs
    for i in range(u_segs):
        ni = (i + 1) % u_segs
        u0 = i / u_segs + uo
        u1 = (i + 1) / u_segs + uo
        f = bm.faces.new((r_last[i], r_last[ni], v_top))
        f.smooth = True
        f.loops[0][uv_layer].uv = (u0, v_uv_last + vo)
        f.loops[1][uv_layer].uv = (u1, v_uv_last + vo)
        f.loops[2][uv_layer].uv = (0.5 * (u0 + u1), 1.0 + vo)


def add_chamfered_timber_beam_to_bm(bm, uv_layer, centerline_pts, up_hint, width, height,
                                    chamfer=0.010, taper_tails=False, tail_frac=0.13,
                                    corbel_profile=False, u_grain_scale=1.85,
                                    mat_key="oak_wood", plank_seed=0):
    """Build an architectural oak timber beam/rafter/corbel/purlin/knee-brace along `centerline_pts`
    with an 8-sided chamfered rectangular cross-section, optional Tuscan chamfered rafter tails or
    double-stepped ogee saddle corbel soffit (`corbel_profile=True`), and 100% crisp longitudinal
    wood-grain box UVs (`U` along beam length at macro-crisp `u_grain_scale`, `V` strictly inside
    single `oak_wood` / `oak_dark` plank bands, plus physical 2D-projected non-skewed end-cap UVs!)."""
    pts = [Vector(p) for p in centerline_pts]
    if len(pts) < 2:
        return

    up_ref = Vector(up_hint)
    if up_ref.length < 1e-5:
        up_ref = Vector((0.0, 0.0, 1.0))
    else:
        up_ref.normalize()

    arc_s = [0.0]
    for i in range(1, len(pts)):
        arc_s.append(arc_s[-1] + (pts[i] - pts[i - 1]).length)
    total_len = max(1e-5, arc_s[-1])

    hw_base = width * 0.5
    hh_base = height * 0.5
    rings = []
    ring_profs = []

    for idx, p in enumerate(pts):
        if idx == 0:
            tang = pts[1] - pts[0]
        elif idx == len(pts) - 1:
            tang = pts[-1] - pts[-2]
        else:
            tang = pts[idx + 1] - pts[idx - 1]
        tang = Vector((1.0, 0.0, 0.0)) if tang.length < 1e-6 else tang.normalized()

        up_n = up_ref - tang * up_ref.dot(tang)
        if up_n.length < 1e-4:
            alt = Vector((0.0, 1.0, 0.0)) if abs(tang.z) > 0.85 else Vector((0.0, 0.0, 1.0))
            up_n = alt - tang * alt.dot(tang)
        up_n.normalize()
        right_n = tang.cross(up_n).normalized()

        t_frac = arc_s[idx] / total_len
        end_dist = min(t_frac, 1.0 - t_frac)
        if corbel_profile and end_dist < tail_frac:
            # Classical Tuscan carved bolster corbel ogee/cyma soffit curve tapering toward tips
            u_tail = 1.0 - (end_dist / max(1e-4, tail_frac))
            ogee = 0.5 - 0.5 * math.cos(u_tail * math.pi)
            hw = hw_base * (1.0 - 0.12 * ogee)
            y_bot = -hh_base + height * (0.56 * ogee)
            y_top = hh_base
        elif taper_tails and end_dist < tail_frac:
            # Subtle Tuscan chamfered/bevelled rafter tail lifting the lower soffit near overhanging tips
            u_tail = 1.0 - (end_dist / max(1e-4, tail_frac))
            u_smooth = u_tail * u_tail * (3.0 - 2.0 * u_tail)
            hw = hw_base * (1.0 - 0.16 * u_smooth)
            y_bot = -hh_base * (1.0 - 0.44 * u_smooth)
            y_top = hh_base * (1.0 - 0.08 * u_smooth)
        else:
            hw = hw_base
            y_bot = -hh_base
            y_top = hh_base

        c = min(chamfer, hw * 0.34, max(0.002, (y_top - y_bot) * 0.28))
        prof_2d = [
            (-hw + c, y_bot),
            ( hw - c, y_bot),
            ( hw,     y_bot + c),
            ( hw,     y_top - c),
            ( hw - c, y_top),
            (-hw + c, y_top),
            (-hw,     y_top - c),
            (-hw,     y_bot + c),
        ]
        ring = [bm.verts.new(p + right_n * rx + up_n * uy) for rx, uy in prof_2d]
        rings.append(ring)
        ring_profs.append(prof_2d)

    # Exact plank-band pitch in mesh UV V:
    # - `oak_wood`: uv_scale=0.75, planks=8 -> 6.0 bands per 1.0 V unit (band_w = 1/6)
    # - `oak_dark`: uv_scale=0.85, planks=6 -> 5.1 bands per 1.0 V unit (band_w = 1/5.1)
    if mat_key == "oak_dark":
        band_w = 1.0 / 5.1
        n_bands = 5
    else:
        band_w = 1.0 / 6.0
        n_bands = 6

    margin = band_w * 0.12
    face_v_spans = []
    for seg_i in range(8):
        b_id = (plank_seed + (seg_i // 2)) % n_bands
        v_lo = b_id * band_w + margin
        v_hi = (b_id + 1) * band_w - margin
        if seg_i % 2 == 0:
            face_v_spans.append((v_lo, v_lo + (v_hi - v_lo) * 0.85))
        else:
            face_v_spans.append((v_lo + (v_hi - v_lo) * 0.85, v_hi))

    for k in range(len(rings) - 1):
        r0 = rings[k]
        r1 = rings[k + 1]
        u0 = arc_s[k] * u_grain_scale + plank_seed * 0.37
        u1 = arc_s[k + 1] * u_grain_scale + plank_seed * 0.37
        for s in range(8):
            ns = (s + 1) % 8
            v_a, v_b = face_v_spans[s]
            try:
                f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
                f.smooth = (s % 2 == 1)
                f.loops[0][uv_layer].uv = (u0, v_a)
                f.loops[1][uv_layer].uv = (u0, v_b)
                f.loops[2][uv_layer].uv = (u1, v_b)
                f.loops[3][uv_layer].uv = (u1, v_a)
            except ValueError:
                pass

    # Physical 2D-projected non-skewed end-cap UVs (strictly inside a single plank band, zero octagon warp!)
    cap_band = (plank_seed + 4) % n_bands
    cap_v_lo = cap_band * band_w + margin
    cap_v_hi = (cap_band + 1) * band_w - margin
    cap_v_mid = 0.5 * (cap_v_lo + cap_v_hi)
    cap_v_half = 0.46 * (cap_v_hi - cap_v_lo)

    for cap_verts, prof_cap, sign_u in (
        (list(reversed(rings[0])), list(reversed(ring_profs[0])), -1.0),
        (rings[-1], ring_profs[-1], 1.0),
    ):
        try:
            fc = bm.faces.new(cap_verts)
            fc.smooth = False
            u_center = 0.35 + (plank_seed * 0.29) + (0.22 if sign_u > 0 else 0.0)
            for lp, (rx, uy) in zip(fc.loops, prof_cap):
                u_c = u_center + sign_u * rx * u_grain_scale * 1.15
                uy_norm = max(-1.0, min(1.0, uy / max(0.015, hh_base)))
                v_c = cap_v_mid + uy_norm * cap_v_half
                lp[uv_layer].uv = (u_c, v_c)
        except ValueError:
            pass


def add_grape_cluster_to_bms(bm_berries, bm_stems, attach_pos, scale=1.0,
                             peduncle_len=None, cordon_dir=None,
                             tilt_dir=(0.0, 0.0), rng=None, cluster_records=None,
                             berry_u_segs=9, berry_v_segs=5, hillside_lod=False):
    """Build an organic compound shouldered wine-grape cluster (Muscat / Cabernet):
    - Short (0.05-0.09m), gently curved woody-green peduncle stem (`grape_stem`) directly
      under the vine cordon (zero long rigid drop-sticks!)
    - Compound shouldered silhouette: curved tapering main central rachis + 1-2 upper shoulder
      wings + 5 branched secondary lateral rachis twigs inside the upper/middle cluster
    - Natural 0.84..1.16x berry size variation, slight prolate/ovoid elongation (`scale_z ~ 1.06..1.14`),
      snug 3-step packing relaxation, and visible branched `grape_stem` pedicel twigs with flared
      torus receptacles connecting outer/upper/middle berries back to the central & lateral stems!"""
    if rng is None:
        rng = random.Random(42)

    p_top = Vector(attach_pos)
    tx, ty = tilt_dir
    down_axis = Vector((tx, ty, -1.0)).normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(down_axis.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    u_ax = ref.cross(down_axis).normalized()
    v_ax = down_axis.cross(u_ax).normalized()

    # 1. Short (0.05..0.09m world meters!) gently curved woody-green peduncle (`grape_stem`)
    ped_len = peduncle_len if peduncle_len is not None else rng.uniform(0.054, 0.086)
    ped_len = max(0.050, min(0.090, ped_len))

    curve_az = rng.uniform(0.0, math.pi * 2.0)
    lat_dir = (u_ax * math.cos(curve_az) + v_ax * math.sin(curve_az)).normalized()
    if cordon_dir is not None:
        cd = Vector(cordon_dir)
        if cd.length > 1e-4:
            cd.normalize()
            perp_c = lat_dir - cd * lat_dir.dot(cd)
            if perp_c.length > 1e-4:
                lat_dir = perp_c.normalized()

    bow_amp = rng.uniform(0.011, 0.020)
    drift_amp = rng.uniform(0.008, 0.016)
    ped_pts = []
    for k in range(5):
        ft = k / 4.0
        s_lat = math.sin(ft * math.pi * 0.88) * bow_amp + (ft * ft) * drift_amp * 0.4
        pos_k = p_top + down_axis * (ped_len * ft) + lat_dir * s_lat
        rad_k = (0.0064 if k == 0 else (0.0052 - 0.0010 * ft)) * min(1.18, max(0.92, scale * 0.82))
        ped_pts.append((pos_k.x, pos_k.y, pos_k.z, rad_k))
    add_organic_tube_to_bm(bm_stems, ped_pts, segs=5, cap_start=True, cap_end=False, uv_v_scale=4.5)

    shoulder_hub = Vector(ped_pts[-1][:3])

    # 2. Gently curved main central rachis
    rachis_len = rng.uniform(0.158, 0.190) * scale
    c_bend = rng.uniform(0.012, 0.022) * scale
    c_perp = (u_ax * math.cos(curve_az + 1.35) + v_ax * math.sin(curve_az + 1.35)).normalized()

    def eval_main_rachis(ft):
        off = -lat_dir * (math.sin(ft * math.pi) * c_bend * 0.7) + c_perp * ((ft ** 1.5) * c_bend * 0.85)
        return shoulder_hub + down_axis * (rachis_len * ft) + off

    main_rachis_pts = []
    rachis_nodes = []
    for k in range(8):
        ft = k / 7.0
        rp = eval_main_rachis(ft)
        rr = (0.0045 * (1.0 - 0.64 * ft)) * min(1.18, max(0.90, scale * 0.82))
        main_rachis_pts.append((rp.x, rp.y, rp.z, rr))
        rachis_nodes.append(rp.copy())
    add_organic_tube_to_bm(bm_stems, main_rachis_pts, segs=5, cap_start=False, cap_end=True, uv_v_scale=4.5)

    # 3A. 1 or 2 Distinct Upper Shoulder Lobes / Wings branching off the upper rachis
    n_wings = 1 if hillside_lod else (2 if rng.random() < 0.80 else 1)
    wing_az0 = curve_az + rng.uniform(0.4, 1.4)
    wings = []
    for w_i in range(n_wings):
        w_az = wing_az0 + w_i * rng.uniform(2.05, 2.75)
        w_dir = (u_ax * math.cos(w_az) + v_ax * math.sin(w_az)).normalized()
        w_start = eval_main_rachis(0.03 + 0.07 * w_i)
        w_out = rng.uniform(0.036, 0.050) * scale * (1.0 if w_i == 0 else 0.86)
        w_drop = rng.uniform(0.048, 0.068) * scale * (1.0 if w_i == 0 else 0.84)
        w_pts = [
            (*w_start, 0.0036 * scale * 0.84),
            (*(w_start + w_dir * (w_out * 0.55) + down_axis * (w_drop * 0.22)), 0.0029 * scale * 0.84),
            (*(w_start + w_dir * (w_out * 0.92) + down_axis * (w_drop * 0.58)), 0.0023 * scale * 0.84),
            (*(w_start + w_dir * w_out + down_axis * w_drop), 0.0017 * scale * 0.84),
        ]
        add_organic_tube_to_bm(bm_stems, w_pts, segs=4, cap_start=False, cap_end=True, uv_v_scale=4.5)
        wings.append((w_pts, w_dir, 5 if hillside_lod else (9 if w_i == 0 else 7)))
        for wp_t in w_pts[1:]:
            rachis_nodes.append(Vector(wp_t[:3]))

    # 3B. Branched Secondary Lateral Rachis Twigs inside the upper/middle cluster (`ft = 0.14..0.68`)
    #     so outer berries visibly branch off secondary woody-green stems back to the central rachis!
    golden_a = 2.39996323
    lateral_twigs = []
    lat_fracs = (0.20, 0.48) if hillside_lod else (0.14, 0.26, 0.39, 0.53, 0.67)
    for lat_i, lat_ft in enumerate(lat_fracs):
        lat_az = wing_az0 + 1.15 + lat_i * golden_a + rng.uniform(-0.22, 0.22)
        lat_d = (u_ax * math.cos(lat_az) + v_ax * math.sin(lat_az)).normalized()
        l_start = eval_main_rachis(lat_ft)
        l_out = rng.uniform(0.019, 0.029) * scale * (1.0 - 0.38 * lat_ft)
        l_drop = rng.uniform(0.013, 0.022) * scale
        l_mid = l_start + lat_d * (l_out * 0.56) + down_axis * (l_drop * 0.42)
        l_tip = l_start + lat_d * l_out + down_axis * l_drop
        add_organic_tube_to_bm(
            bm_stems,
            [
                (*l_start, 0.0030 * scale * 0.84),
                (*l_mid,   0.0023 * scale * 0.84),
                (*l_tip,   0.0017 * scale * 0.84),
            ],
            segs=4, cap_start=False, cap_end=True, uv_v_scale=4.5,
        )
        lateral_twigs.append((l_mid, l_tip))
        rachis_nodes.append(l_mid)
        rachis_nodes.append(l_tip)

    # 4. Seed organic berries (0.84x..1.16x natural radius variation!) on main bunch + shoulder wings
    nominal_r = (0.0198 if hillside_lod else 0.0170) * scale
    raw_berries = []  # [pos_vec, br, anchor_vec, target_dist, ft_rank]

    def pick_berry_radius(shoulder_bias):
        # Strictly within 0.84x..1.16x of nominal_r, with natural shot-berries & plump shoulder fruit!
        roll_p = rng.random()
        if roll_p < 0.20:
            mult = rng.uniform(0.84, 0.91)
        elif roll_p > 0.78:
            mult = shoulder_bias * rng.uniform(1.05, 1.16)
        else:
            mult = shoulder_bias * rng.uniform(0.92, 1.07)
        return nominal_r * max(0.84, min(1.16, mult))

    lump_p1 = rng.uniform(0.0, 6.28)
    lump_p2 = rng.uniform(0.0, 6.28)
    n_main = 13 if hillside_lod else 28
    for i in range(n_main):
        ft = (i / (n_main - 1)) ** 0.94
        base_anchor = eval_main_rachis(min(0.98, ft * 0.96))
        ang = i * golden_a + rng.uniform(-0.24, 0.24)
        rad_dir = (u_ax * math.cos(ang) + v_ax * math.sin(ang)).normalized()

        taper = (1.0 - 0.72 * (ft ** 1.18))
        lump = 1.0 + 0.20 * math.cos(2.0 * ang + lump_p1) + 0.14 * math.sin(3.0 * ang - ft * 5.0 + lump_p2)
        shell_d = nominal_r * (0.62 + 1.38 * taper * lump) * rng.uniform(0.86, 1.12)
        if not hillside_lod and i % 6 == 3 and ft < 0.56:
            shell_d *= 0.48

        jitter = (
            rad_dir * rng.uniform(-0.004, 0.004)
            + down_axis * rng.uniform(-0.006, 0.006)
        ) * scale
        pos = base_anchor + rad_dir * shell_d + down_axis * (0.006 * scale * ft) + jitter
        # Attach to nearest upper/middle secondary lateral rachis node if closer than central spine
        near_node = min(
            rachis_nodes,
            key=lambda nd: (pos - nd).length_squared + (0.012 if nd.z < pos.z - 0.006 else 0.0),
        )
        bias = 1.06 - 0.15 * ft
        br = pick_berry_radius(bias)
        raw_berries.append([pos, br, near_node, max(0.008 * scale, (pos - near_node).length), ft])

    # Pendant irregular tail tip at bottom of main rachis
    tip_anchor = eval_main_rachis(1.0)
    for t_i in range(1 if hillside_lod else 2):
        t_off = (u_ax * rng.uniform(-0.007, 0.007) + v_ax * rng.uniform(-0.007, 0.007)) * scale
        t_pos = tip_anchor + down_axis * ((0.009 + t_i * 0.021) * scale) + t_off
        t_br = nominal_r * rng.uniform(0.84, 0.93)
        raw_berries.append([t_pos, t_br, tip_anchor, 0.014 * scale, 0.98])

    # Shoulder wing mini-lobes (distinct compound upper wings!)
    for w_pts, w_dir, w_count in wings:
        w_perp = down_axis.cross(w_dir).normalized()
        for k in range(w_count):
            wf = (k + 0.35) / w_count
            idx_seg = min(2, int(wf * 3.0))
            seg_t = wf * 3.0 - idx_seg
            p_a = Vector(w_pts[idx_seg][:3])
            p_b = Vector(w_pts[idx_seg + 1][:3])
            w_anc = p_a.lerp(p_b, seg_t)

            ang = k * golden_a + rng.uniform(-0.25, 0.25)
            local_rad = (w_dir * (0.35 + 0.65 * math.cos(ang)) + w_perp * math.sin(ang) + down_axis * (0.25 * wf)).normalized()
            w_dist = nominal_r * (1.28 - 0.45 * wf) * rng.uniform(0.88, 1.12)
            pos = w_anc + local_rad * w_dist + down_axis * (rng.uniform(-0.004, 0.006) * scale)
            br = pick_berry_radius(1.05 - 0.10 * wf)
            raw_berries.append([pos, br, w_anc, w_dist, 0.18 * wf])

    # 5. 3-Iteration Snug Botanical Relaxation (tightly nestled turgid berries, zero floaters, zero deep clipping!)
    n_b = len(raw_berries)
    for _ in range(3):
        for i in range(n_b):
            pi, ri, anci, td_i, _ = raw_berries[i]
            diff_a = pi - anci
            da = diff_a.length
            if da > 1e-5:
                target_da = max(ri * 0.58, min(td_i * 1.18, ri * 2.40))
                pi += diff_a * ((target_da - da) / da * 0.22)
            raw_berries[i][0] = pi

        for i in range(n_b):
            for j in range(i + 1, n_b):
                delta = raw_berries[i][0] - raw_berries[j][0]
                dist = delta.length
                min_d = 0.88 * (raw_berries[i][1] + raw_berries[j][1])
                if dist < min_d:
                    push_dir = Vector((0.0, 0.0, 1.0)) if dist < 1e-5 else (delta / dist)
                    overlap = (min_d - dist) * 0.46
                    raw_berries[i][0] += push_dir * overlap
                    raw_berries[j][0] -= push_dir * overlap

        for i in range(n_b):
            pi, ri = raw_berries[i][0], raw_berries[i][1]
            best_j = -1
            best_gap = 1e9
            for j in range(n_b):
                if i == j:
                    continue
                gap = (pi - raw_berries[j][0]).length - (ri + raw_berries[j][1])
                if gap < best_gap:
                    best_gap = gap
                    best_j = j
            if best_j >= 0 and best_gap > -0.04 * ri:
                pull_v = raw_berries[best_j][0] - pi
                if pull_v.length > 1e-5:
                    raw_berries[i][0] = pi + pull_v.normalized() * (best_gap + 0.08 * ri) * 0.65

    # 6. Emit visible branched `grape_stem` pedicel twigs + flared torus receptacles + smooth prolate/ovoid berries
    uv_layer = bm_berries.loops.layers.uv.verify()
    cluster_spheres = []
    for b_idx, (pos, br, _orig_anc, _td, ft_rank) in enumerate(raw_berries):
        # Pick closest sub-rachis node slightly above/inward from the relaxed berry center
        stem_node = min(
            rachis_nodes,
            key=lambda nd: (pos - nd).length_squared + (0.008 if nd.z < pos.z - br * 0.35 else 0.0),
        )
        from_stem = pos - stem_node
        out_dir = down_axis if from_stem.length < 1e-5 else from_stem.normalized()

        # Orient prolate/ovoid berry axis (+Z toward pedicel stem & up, -Z hanging outward/downward)
        berry_up = (-out_dir * 0.46 - down_axis * 0.54)
        berry_up = Vector((0.0, 0.0, 1.0)) if berry_up.length < 1e-5 else berry_up.normalized()
        wobble = Euler((
            rng.uniform(-0.14, 0.14),
            rng.uniform(-0.14, 0.14),
            rng.uniform(0.0, math.pi * 2.0),
        )).to_matrix()
        align_q = Vector((0.0, 0.0, 1.0)).rotation_difference(berry_up)
        rot_m = align_q.to_matrix() @ wobble

        rx = br * rng.uniform(0.95, 1.03)
        ry = br * rng.uniform(0.95, 1.03)
        # Slight natural prolate/ovoid elongation (`scale_z ~ 1.06..1.14`)
        rz = br * rng.uniform(1.06, 1.14)

        # Connect upper/middle & outer berries visibly back to their secondary/central rachis twig!
        emit_pedicel = (b_idx < 4) if hillside_lod else (ft_rank < 0.80 or (b_idx % 2 == 0) or b_idx >= n_b - 12)
        if emit_pedicel:
            pole_up = (rot_m @ Vector((0.0, 0.0, 1.0))).normalized()
            berry_seat = pos + pole_up * (rz * 0.90)
            ped_vec = berry_seat - stem_node
            ped_d = ped_vec.length
            if 0.0025 * scale < ped_d < 0.068 * scale:
                receptacle_base = pos + pole_up * (rz * 0.83)
                add_organic_tube_to_bm(
                    bm_stems,
                    [
                        (*stem_node,       0.0020 * scale * 0.86),
                        (*berry_seat,      0.0014 * scale * 0.86),
                        (*receptacle_base, 0.0032 * scale * 0.88),
                    ],
                    segs=4, cap_start=False, cap_end=True, uv_v_scale=4.5,
                )

        add_smooth_ellipsoid_berry_to_bm(
            bm_berries, uv_layer, pos, rx, ry, rz, rot_m,
            u_segs=berry_u_segs, v_segs=berry_v_segs,
            uv_offset=(rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)),
            ovoid_taper=0.075,
        )
        cluster_spheres.append((pos.copy(), (rx + ry + rz) / 3.0))

    if cluster_records is not None and cluster_spheres:
        c_mean = sum((s[0] for s in cluster_spheres), Vector((0.0, 0.0, 0.0))) / len(cluster_spheres)
        cluster_records.append((c_mean, shoulder_hub.copy(), cluster_spheres))


def enhance_grape_crevice_ao(grape_obj, cluster_records):
    """Deepen inner-cluster core and inter-berry contact crevices in vertex-color 'AO'
    after Cycles GPU AO baking so compound grape bunches exhibit lush jewel-like macro depth."""
    if grape_obj is None or grape_obj.type != "MESH" or not cluster_records:
        return
    mesh = grape_obj.data
    attr = mesh.color_attributes.get("AO")
    if attr is None or len(mesh.loops) == 0:
        return

    n_loops = len(mesh.loops)
    buf = np.empty(n_loops * 4, dtype=np.float32)
    attr.data.foreach_get("color", buf)
    rgba = buf.reshape((n_loops, 4))

    n_verts = len(mesh.vertices)
    v_co = np.empty(n_verts * 3, dtype=np.float32)
    v_nrm = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", v_co)
    mesh.vertices.foreach_get("normal", v_nrm)
    v_co = v_co.reshape((n_verts, 3))
    v_nrm = v_nrm.reshape((n_verts, 3))

    mw = np.array(grape_obj.matrix_world, dtype=np.float32)
    w_co = v_co @ mw[:3, :3].T + mw[:3, 3]
    w_nrm = v_nrm @ mw[:3, :3].T
    w_nrm /= (np.linalg.norm(w_nrm, axis=1, keepdims=True) + 1e-8)

    vert_mul = np.ones(n_verts, dtype=np.float32)
    c_centers = np.array([[ r[0].x, r[0].y, r[0].z ] for r in cluster_records], dtype=np.float32)

    # Assign vertices to nearest cluster center and evaluate radial exposure + neighbor crevice occlusion
    dists_to_clusters = np.linalg.norm(w_co[:, None, :] - c_centers[None, :, :], axis=2)
    nearest_cid = np.argmin(dists_to_clusters, axis=1)

    for cid, (c_mean, _hub, spheres) in enumerate(cluster_records):
        v_idx = np.where(nearest_cid == cid)[0]
        if len(v_idx) == 0 or not spheres:
            continue
        pts = w_co[v_idx]
        nrms = w_nrm[v_idx]
        cm = np.array([c_mean.x, c_mean.y, c_mean.z], dtype=np.float32)

        rel = pts - cm[None, :]
        rel_len = np.linalg.norm(rel, axis=1) + 1e-6
        out_dir = rel / rel_len[:, None]

        # 1) Core depth (0 inside core -> 1 on outer berry crown)
        max_r = max(0.045, float(np.percentile(rel_len, 92)))
        radial_t = np.clip(rel_len / max_r, 0.0, 1.0)

        # 2) Normal alignment: berry skin facing inward toward rachis vs outward toward daylight
        facing_t = np.clip(np.sum(nrms * out_dir, axis=1) * 0.5 + 0.5, 0.0, 1.0)

        # 3) Contact crevice proximity to neighboring berries (2nd-nearest sphere surface)
        sp_c = np.array([[s[0].x, s[0].y, s[0].z] for s in spheres], dtype=np.float32)
        sp_r = np.array([s[1] for s in spheres], dtype=np.float32)
        surf_d = np.linalg.norm(pts[:, None, :] - sp_c[None, :, :], axis=2) - sp_r[None, :]
        if surf_d.shape[1] >= 2:
            part = np.partition(surf_d, 1, axis=1)
            neighbor_gap = part[:, 1]
            crevice_t = np.clip((neighbor_gap + 0.0025) / 0.011, 0.0, 1.0)
        else:
            crevice_t = np.ones(len(v_idx), dtype=np.float32)

        exposure = 0.36 * radial_t + 0.34 * facing_t + 0.30 * crevice_t
        vert_mul[v_idx] = 0.44 + 0.58 * np.clip(exposure, 0.0, 1.0)

    l_vi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", l_vi)
    lm = vert_mul[l_vi]
    rgba[:, 0] = np.clip(rgba[:, 0] * lm, 0.0, 1.0)
    rgba[:, 1] = np.clip(rgba[:, 1] * lm, 0.0, 1.0)
    rgba[:, 2] = np.clip(rgba[:, 2] * (lm * 0.98 + 0.02 * (lm ** 1.4)), 0.0, 1.0)
    attr.data.foreach_set("color", rgba.ravel())


def export_botanical_asset(solid_objs, foliage_objs, glb_name, preview_name,
                           ao_distance=2.8, ao_lift=0.48, preview_elev=16.0, uv_scale=1.0,
                           post_ao_fn=None):
    """Bake Cycles GPU vertex-AO ONLY on solid woody/stone/grape objects while preserving
    custom split canopy normals and analytical SpeedTree crown-depth AO on separate foliage objects."""
    solids = [o for o in solid_objs if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    fols = [o for o in foliage_objs if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]

    for o in solids:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        if not o.data.uv_layers:
            box_uv_project(o, scale=uv_scale)

    if solids:
        bake_vertex_ao(solids, samples=16, ao_distance=ao_distance, lift=ao_lift)
    if post_ao_fn is not None:
        post_ao_fn()

    all_objs = solids + fols
    finalize_and_export(
        all_objs,
        glb_name,
        uv_scale=uv_scale,
        bake_ao=False,
        preview_name=preview_name,
        preview_elev=preview_elev,
    )


# ---------------------------------------------------------------------------
# 1 & 2. MEDITERRANEAN TUSCAN CYPRESSES (cypress_a.glb [11.8m] & cypress_b.glb [9.2m])
# ---------------------------------------------------------------------------

def _build_cypress_variant(glb_name, preview_name, obj_prefix, total_height,
                           trunk_top_z, max_radius, fol_start_z, curve_x, curve_y,
                           n_cards, seed):
    print(f"\n--- Building {glb_name} ({total_height}m photorealistic Tuscan cypress) ---")
    prepare_botanical_scene()
    rng = random.Random(seed)

    mat_bark = get_material("vine_bark")
    mat_fol = get_botanical_card_material("cypress_twig_card")

    def spine_xy(z):
        t = max(0.0, min(1.05, z / total_height))
        sx = curve_x * (t ** 1.65) + math.sin(t * 4.0 + seed) * 0.035 * t
        sy = curve_y * (t ** 1.65) + math.cos(t * 3.5 + seed * 1.3) * 0.032 * t
        return sx, sy

    def flame_env(h_norm):
        """Classic slender Tuscan Cupressus sempervirens spindle-flame profile tapering to a razor spire."""
        h_norm = max(0.0, min(1.0, h_norm))
        if h_norm < 0.13:
            return 0.44 + 0.56 * math.sin((h_norm / 0.13) * math.pi * 0.5)
        elif h_norm < 0.32:
            u = (h_norm - 0.13) / 0.19
            return 1.0 - 0.06 * (u ** 1.3)
        else:
            u = (h_norm - 0.32) / 0.68
            return 0.94 * ((1.0 - u) ** 1.35) + 0.015 * (1.0 - u)

    # A. Tapered Fissured Central Trunk (z = -0.8..trunk_top_z) + 25 Short Ascending Inner Branches
    bm_bark = bmesh.new()
    trunk_pts = []
    t_steps = 16
    for i in range(t_steps + 1):
        t = i / t_steps
        z = -0.80 + t * (trunk_top_z + 0.80)
        sx, sy = spine_xy(z)
        if z < 0.35:
            r = 0.24 * (max_radius / 0.96) - (z + 0.80) * 0.055
        else:
            ht = max(0.0, (z - 0.35) / (trunk_top_z - 0.35))
            r = 0.17 * (max_radius / 0.96) * ((1.0 - ht * 0.84) ** 1.08)
        trunk_pts.append((sx, sy, z, max(0.024, r)))

    add_organic_tube_to_bm(
        bm_bark, trunk_pts, segs=9, cap_start=True, cap_end=True,
        twist_rate=0.85, bark_flute=0.16, flute_freq=5, uv_u_scale=1.2, uv_v_scale=0.85, seed=seed
    )

    # 25 short ascending inner woody fastigiate branches tucked inside the crown
    golden_ang = 2.39996323
    for b_i in range(25):
        bf = (b_i + 0.4) / 25.5
        bz0 = fol_start_z + 0.15 + bf * (trunk_top_z - fol_start_z - 0.55)
        hn = (bz0 - fol_start_z) / (total_height - fol_start_z)
        env = flame_env(hn)
        sx0, sy0 = spine_xy(bz0)
        ang = b_i * golden_ang + rng.uniform(-0.22, 0.22)
        reach = max_radius * env * rng.uniform(0.36, 0.54)
        rise = reach * rng.uniform(1.15, 1.65)  # 49°..59° ascending fastigiate pitch
        r0 = max(0.016, 0.054 * (1.0 - 0.68 * bf))
        p_mid = (
            sx0 + math.cos(ang) * reach * 0.58,
            sy0 + math.sin(ang) * reach * 0.58,
            bz0 + rise * 0.52,
            r0 * 0.66,
        )
        p_tip = (
            sx0 + math.cos(ang) * reach,
            sy0 + math.sin(ang) * reach,
            bz0 + rise,
            r0 * 0.34,
        )
        add_organic_tube_to_bm(
            bm_bark, [(sx0, sy0, bz0, r0), p_mid, p_tip],
            segs=5, cap_start=False, cap_end=True, uv_v_scale=1.3,
        )

    trunk_obj = make_mesh_obj(f"{obj_prefix}_Trunk", bm_bark, mat_bark, smooth_angle_deg=65.0)

    # B. 280-310 Layered Ascending Feathery `cypress_twig_card` Curved Cards (z = fol_start_z .. spire tip!)
    bm_fol = bmesh.new()
    uv_fol = bm_fol.loops.layers.uv.verify()
    fol_span = total_height - fol_start_z

    # Wave 1: Inner volume core shingle cards (~36% of budget) — eliminates any see-through gaps!
    n_inner = int(n_cards * 0.36)
    n_outer = n_cards - n_inner - 10  # reserve 10 slender spire-tip cards at the very top

    for i in range(n_inner):
        u_t = (i + 0.5) / n_inner
        h_norm = u_t ** 0.95
        z0 = fol_start_z + h_norm * (fol_span - 0.95)
        env = flame_env(h_norm)
        sx, sy = spine_xy(z0)

        ang = i * golden_ang + 1.15 + rng.uniform(-0.18, 0.18)
        r_attach = max_radius * env * rng.uniform(0.12, 0.26)
        orig = Vector((sx + math.cos(ang) * r_attach, sy + math.sin(ang) * r_attach, z0))

        pitch_deg = rng.uniform(54.0, 68.0) + 18.0 * (h_norm ** 1.6)
        pitch = math.radians(min(84.0, pitch_deg))
        tang_splay = rng.uniform(-0.26, 0.26) * (1.0 - 0.6 * h_norm)
        rad_dir = Vector((math.cos(ang + tang_splay), math.sin(ang + tang_splay), 0.0))
        dir_v = (rad_dir * math.cos(pitch) + Vector((0.0, 0.0, math.sin(pitch)))).normalized()

        roll = (1.0 if (i % 2 == 0) else -1.0) * rng.uniform(0.62, 1.05)
        out_normal = (rad_dir * 0.88 + Vector((0.0, 0.0, 0.38))).normalized()
        out_up = Matrix.Rotation(roll, 3, dir_v) @ out_normal

        c_len = (0.42 + 0.96 * env) * (total_height / 11.8) * rng.uniform(0.90, 1.10)
        c_wid = c_len * (0.56 + 0.30 * env) * rng.uniform(0.88, 1.08)
        c_len = min(c_len, max(0.32, (total_height - 0.25 - z0) / max(0.5, dir_v.z)))

        add_curved_foliage_card(
            bm_fol, uv_fol, orig, dir_v, out_up,
            width=c_wid, length=c_len,
            # Positive bend with outward +up bulges softly near base and curves tips INWARD hugging the flame!
            bend=rng.uniform(0.16, 0.25), cup=rng.uniform(0.12, 0.18),
        )

    # Wave 2: Dense spiral outer feathery shingle layers hugging the flame silhouette (z = fol_start_z .. spire)
    for i in range(n_outer):
        u_t = (i + 0.3) / n_outer
        h_norm = u_t ** 0.93
        z0 = fol_start_z + h_norm * (fol_span - 0.78)
        env = flame_env(h_norm)
        sx, sy = spine_xy(z0)

        ang = i * golden_ang + rng.uniform(-0.15, 0.15)
        asym = 1.0 + 0.07 * math.cos(ang * 2.0 + seed)
        r_attach = max_radius * env * asym * rng.uniform(0.28, 0.50)
        orig = Vector((sx + math.cos(ang) * r_attach, sy + math.sin(ang) * r_attach, z0))

        # Fastigiate ascending pitch: 48°..62° in belly, tightening smoothly to 80° near spire!
        pitch_deg = rng.uniform(48.0, 62.0) + 22.0 * (h_norm ** 1.5)
        pitch = math.radians(min(84.0, pitch_deg))
        az_jitter = rng.uniform(-0.20, 0.20) * (1.0 - 0.65 * h_norm)
        rad_dir = Vector((math.cos(ang + az_jitter), math.sin(ang + az_jitter), 0.0))
        dir_v = (rad_dir * math.cos(pitch) + Vector((0.0, 0.0, math.sin(pitch)))).normalized()

        out_normal = (rad_dir * 0.90 + Vector((0.0, 0.0, 0.35))).normalized()
        roll = rng.uniform(-0.62, 0.62)
        up_v = Matrix.Rotation(roll, 3, dir_v) @ out_normal

        scale_h = 0.84 + 0.16 * (total_height / 11.8)
        c_len = (0.36 + 0.98 * env) * scale_h * rng.uniform(0.88, 1.12)
        c_wid = c_len * (0.50 + 0.34 * env) * rng.uniform(0.88, 1.08)
        c_len = min(c_len, max(0.28, (total_height - 0.18 - z0) / max(0.55, dir_v.z)))

        add_curved_foliage_card(
            bm_fol, uv_fol, orig, dir_v, up_v,
            width=c_wid, length=c_len,
            # Positive bend with outward +up embraces the fastigiate flame taper instead of splaying outward!
            bend=rng.uniform(0.20, 0.30), cup=rng.uniform(0.12, 0.18),
        )

    # Wave 3: 10 Slender Pointed Spire-Tip Feathery Plumes converging to a fine flame tip at `total_height`
    for s_i in range(10):
        frac = s_i / 9.0
        z0 = total_height - (1.05 - frac * 0.58) * (0.85 + 0.15 * (total_height / 11.8))
        sx, sy = spine_xy(z0)
        ang = s_i * golden_ang + seed
        r_att = (1.0 - frac) * 0.08 * (max_radius / 0.96)
        orig = Vector((sx + math.cos(ang) * r_att, sy + math.sin(ang) * r_att, z0))
        pitch = math.radians(80.0 + frac * 9.0)
        rad_dir = Vector((math.cos(ang), math.sin(ang), 0.0))
        dir_v = (rad_dir * math.cos(pitch) + Vector((0.0, 0.0, math.sin(pitch)))).normalized()
        up_v = Matrix.Rotation(rng.uniform(-0.6, 0.6), 3, dir_v) @ rad_dir
        rem_h = max(0.28, total_height - z0)
        c_len = min(0.75, rem_h / max(0.85, dir_v.z))
        c_wid = c_len * (0.34 - 0.14 * frac)
        add_curved_foliage_card(
            bm_fol, uv_fol, orig, dir_v, up_v,
            width=c_wid, length=c_len,
            bend=0.16, cup=0.10,
        )

    fol_obj = make_foliage_mesh_obj(f"{obj_prefix}_Foliage", bm_fol, [mat_fol])

    # Analytical SpeedTree Crown-Depth AO (0.52 inner trunk core -> 1.0 sunlit outer feathery tips)
    def cypress_ao(wp, uv_v):
        sx, sy = spine_xy(wp.z)
        r_horiz = math.hypot(wp.x - sx, wp.y - sy)
        hn = max(0.0, min(1.0, (wp.z - fol_start_z) / max(1.0, fol_span)))
        shell_r = max(0.22, max_radius * flame_env(hn) * 0.95)
        radial_t = min(1.0, r_horiz / shell_r)
        height_t = 0.25 + 0.75 * (hn ** 0.65)
        tip_t = uv_v
        ao_raw = 0.48 * radial_t + 0.24 * height_t + 0.28 * tip_t
        return 0.52 + 0.48 * min(1.0, max(0.0, ao_raw))

    bake_analytical_foliage_ao(fol_obj, cypress_ao)
    transfer_columnar_cypress_normals(fol_obj, spine_xy, total_height, blend=0.78)

    export_botanical_asset(
        solid_objs=[trunk_obj],
        foliage_objs=[fol_obj],
        glb_name=glb_name,
        preview_name=preview_name,
        ao_distance=2.2,
        ao_lift=0.46,
        preview_elev=15.0,
    )


def build_cypress_a():
    _build_cypress_variant(
        glb_name="cypress_a.glb",
        preview_name="cypress_a.png",
        obj_prefix="CypressA",
        total_height=11.8,
        trunk_top_z=10.5,
        max_radius=0.98,
        fol_start_z=0.70,
        curve_x=0.10,
        curve_y=-0.07,
        n_cards=304,
        seed=303,
    )


def build_cypress_b():
    _build_cypress_variant(
        glb_name="cypress_b.glb",
        preview_name="cypress_b.png",
        obj_prefix="CypressB",
        total_height=9.2,
        trunk_top_z=8.1,
        max_radius=0.76,
        fol_start_z=0.68,
        curve_x=0.24,
        curve_y=-0.14,
        n_cards=278,
        seed=404,
    )


# ---------------------------------------------------------------------------
# 3, 4 & 5. ANCIENT TUSCAN OLIVE TREES — PALE SILVER-ASH `olive_bark`
#   - olive_tree.glb   (6.0m split-root Tuscan Olea europaea)
#   - olive_tree_b.glb (5.4m leaning wind-swept 3-stem olive from gnarled burl)
#   - olive_tree_c.glb (6.4m wide-spreading century-old orchard olive, low 4-bough fork)
# ---------------------------------------------------------------------------

def _populate_olive_foliage_clouds(bm_fol, uv_fol, branch_tips, rng,
                                   cards_per_branch=15, wind_drift_vec=(0.0, 0.0, 0.0),
                                   card_len_range=(0.82, 1.14), droop_bias=0.0):
    """Populate airy Mediterranean `olive_twig_card` rosettes around secondary branch twig tips
    with distinct sky/sunlight gaps between sub-crown clouds and natural silver-sage underside flashes."""
    golden_ang = 2.39996323
    wd = Vector(wind_drift_vec)

    for _b_tip, twig_anchors, base_az, _sc_id in branch_tips:
        for k in range(cards_per_branch):
            anchor = twig_anchors[k % len(twig_anchors)]
            orig = anchor + Vector((
                rng.uniform(-0.13, 0.13),
                rng.uniform(-0.13, 0.13),
                rng.uniform(-0.08, 0.11),
            ))
            local_az = base_az + (k * golden_ang)
            frac = k / max(1, cards_per_branch - 1)
            pitch = math.radians(48.0 - (62.0 + droop_bias * 16.0) * (frac ** 0.90) + rng.uniform(-7.0, 7.0))
            horiz_dir = Vector((math.cos(local_az), math.sin(local_az), 0.0))

            out_bias = Vector((orig.x, orig.y, 0.0))
            if out_bias.length > 0.12:
                horiz_dir = (horiz_dir * 0.70 + out_bias.normalized() * 0.30).normalized()
            if wd.length > 1e-4:
                horiz_dir = (horiz_dir + Vector((wd.x, wd.y, 0.0))).normalized()

            dir_v = (horiz_dir * math.cos(pitch) + Vector((0.0, 0.0, math.sin(pitch) + wd.z))).normalized()
            sky_up = (Vector((0.0, 0.0, 1.0)) + horiz_dir * 0.34).normalized()
            roll = rng.uniform(-1.18, 1.18)
            up_v = Matrix.Rotation(roll, 3, dir_v) @ sky_up

            c_len = rng.uniform(card_len_range[0], card_len_range[1])
            c_wid = c_len * rng.uniform(0.76, 0.94)
            add_curved_foliage_card(
                bm_fol, uv_fol, orig, dir_v, up_v,
                width=c_wid, length=c_len,
                bend=rng.uniform(0.17 + droop_bias * 0.06, 0.28 + droop_bias * 0.08),
                cup=rng.uniform(0.12, 0.18),
            )


def build_olive_tree():
    print("\n--- Building olive_tree.glb (6.0m ancient Tuscan Olea europaea, pale silver-ash olive_bark) ---")
    prepare_botanical_scene()
    rng = random.Random(505)

    mat_bark = get_material("olive_bark")
    mat_fol = get_botanical_card_material("olive_twig_card")

    bm_bark = bmesh.new()

    # A. Sculptural Twisted, Gnarled, Split-Root Trunk (z = -0.80 .. 2.02m)
    trunk_pts = [
        ( 0.00,  0.00, -0.80, 0.46),
        ( 0.06, -0.04, -0.20, 0.42),
        ( 0.11, -0.05,  0.35, 0.38),
        ( 0.04,  0.06,  0.94, 0.34),
        (-0.08,  0.10,  1.48, 0.36),
        (-0.06,  0.05,  1.98, 0.30),
    ]
    add_organic_tube_to_bm(
        bm_bark, trunk_pts, segs=11, cap_start=True, cap_end=True,
        twist_rate=2.7, bark_flute=0.26, flute_freq=5, uv_u_scale=1.35, uv_v_scale=0.85, seed=12.3
    )

    # 5 gnarled split-root buttress cords braiding up into the ancient silver-ash trunk
    for r_i in range(5):
        ang = r_i * (2.0 * math.pi / 5.0) + rng.uniform(-0.28, 0.28)
        r_pts = []
        for k in range(6):
            kt = k / 5.0
            z = -0.80 + kt * 2.55
            twist_ang = ang + kt * 1.02 * (1 if r_i % 2 == 0 else -0.75)
            orbit = (0.72 * ((1.0 - kt) ** 1.25) + 0.16)
            rx = math.cos(twist_ang) * orbit + trunk_pts[min(5, k)][0] * kt
            ry = math.sin(twist_ang) * orbit + trunk_pts[min(5, k)][1] * kt
            rad = 0.162 * (1.0 - 0.40 * kt)
            r_pts.append((rx, ry, z, rad))
        add_organic_tube_to_bm(
            bm_bark, r_pts, segs=7, cap_start=True, cap_end=True,
            twist_rate=2.0, bark_flute=0.20, flute_freq=3, uv_v_scale=0.95, seed=r_i * 4.7
        )

    # B. 5 Asymmetric Crooked Primary Boughs -> 18 Secondary Forked Branches -> Terminal Woody Twigs
    crown_hub = Vector((-0.06, 0.05, 1.92))
    bough_specs = [
        (  14.0, 1.56, 3.18, 0.190, 4),
        (  82.0, 1.24, 3.58, 0.168, 4),
        ( 166.0, 1.62, 3.08, 0.184, 4),
        ( 238.0, 1.36, 3.46, 0.166, 3),
        ( 308.0, 1.18, 3.78, 0.160, 3),
    ]

    branch_tips = []
    subcrown_accum = {}
    sec_global_idx = 0

    for b_idx, (az_deg, reach_r, end_z, base_r, n_sec) in enumerate(bough_specs):
        az = math.radians(az_deg)
        ca, sa = math.cos(az), math.sin(az)
        start_p = crown_hub + Vector((ca * 0.12, sa * 0.12, rng.uniform(-0.12, 0.14)))
        mid1 = start_p + Vector((
            math.cos(az + 0.20) * reach_r * 0.42,
            math.sin(az + 0.20) * reach_r * 0.42,
            (end_z - start_p.z) * 0.44 + rng.uniform(-0.08, 0.12),
        ))
        mid2 = start_p + Vector((
            math.cos(az - 0.15) * reach_r * 0.76,
            math.sin(az - 0.15) * reach_r * 0.76,
            (end_z - start_p.z) * 0.74,
        ))
        b_end = start_p + Vector((ca * reach_r, sa * reach_r, end_z - start_p.z))

        add_organic_tube_to_bm(
            bm_bark,
            [
                (*start_p, base_r),
                (*mid1, base_r * 0.80),
                (*mid2, base_r * 0.62),
                (*b_end, base_r * 0.46),
            ],
            segs=8, cap_start=False, cap_end=True,
            twist_rate=1.9, bark_flute=0.16, flute_freq=4, uv_v_scale=0.95, seed=b_idx * 7.3
        )

        for s_i in range(n_sec):
            frac = s_i / max(1, n_sec - 1)
            fork_orig = mid1.lerp(b_end, 0.28 + 0.72 * frac)
            s_az = az + (frac - 0.5) * 1.12 + rng.uniform(-0.16, 0.16)
            sca, ssa = math.cos(s_az), math.sin(s_az)

            is_upper = (s_i == n_sec - 1) or (b_idx in (1, 3, 4) and s_i == 0)
            if s_i == 0 and b_idx in (0, 2, 4):
                s_reach = rng.uniform(0.35, 0.68)
                s_rise = rng.uniform(1.48, 1.90)
            elif is_upper:
                s_reach = rng.uniform(0.75, 1.15)
                s_rise = rng.uniform(1.15, 1.65)
            else:
                s_reach = rng.uniform(0.95, 1.42)
                s_rise = rng.uniform(0.55, 1.12)

            kink = Vector((rng.uniform(-0.16, 0.16), rng.uniform(-0.16, 0.16), rng.uniform(-0.06, 0.16)))
            s_mid = fork_orig + Vector((sca * s_reach * 0.54, ssa * s_reach * 0.54, s_rise * 0.55)) + kink
            s_tip = fork_orig + Vector((sca * s_reach, ssa * s_reach, s_rise))

            horiz = math.hypot(s_tip.x, s_tip.y)
            if horiz > 2.38:
                s_tip.x *= 2.38 / horiz
                s_tip.y *= 2.38 / horiz
            s_tip.z = max(3.05, min(5.16, s_tip.z))

            sr0 = base_r * (0.50 - 0.08 * frac)
            add_organic_tube_to_bm(
                bm_bark,
                [(*fork_orig, sr0), (*s_mid, sr0 * 0.64), (*s_tip, sr0 * 0.34)],
                segs=6, cap_start=False, cap_end=True,
                twist_rate=1.6, bark_flute=0.11, uv_v_scale=1.25, seed=sec_global_idx * 3.9
            )

            sc_id = (5 + (b_idx % 3)) if s_tip.z > 4.45 else b_idx
            subcrown_accum.setdefault(sc_id, []).append(s_tip)

            twig_anchors = [s_tip]
            for side in (-1.0, 1.0):
                tw_az = s_az + side * rng.uniform(0.45, 0.85)
                tw_len = rng.uniform(0.30, 0.48)
                tw_rise = rng.uniform(0.14, 0.40)
                tw_end = s_tip + Vector((math.cos(tw_az) * tw_len, math.sin(tw_az) * tw_len, tw_rise))
                tw_end.z = min(5.30, tw_end.z)
                add_organic_tube_to_bm(
                    bm_bark,
                    [(*s_tip, sr0 * 0.32), (*tw_end, 0.015)],
                    segs=4, cap_start=False, cap_end=True, uv_v_scale=1.8,
                )
                twig_anchors.append(tw_end)

            branch_tips.append((s_tip, twig_anchors, s_az, sc_id))
            sec_global_idx += 1

    trunk_base = make_mesh_obj("OliveTree_TrunkBase", bm_bark, mat_bark, smooth_angle_deg=68.0)
    buttresses = build_flared_root_buttresses(
        "OliveTree", mat_bark, trunk_xy=(0.08, -0.04), trunk_r=0.36,
        n_roots=5, reach_range=(0.30, 0.44), rng=rng, seed=1.1,
    )
    trunk_obj = join_objects([trunk_base, *buttresses], "OliveTree_Trunk")

    subcrown_centers = [
        sum(pts, Vector((0, 0, 0))) / len(pts) + Vector((0, 0, 0.22))
        for pts in subcrown_accum.values()
    ]

    bm_fol = bmesh.new()
    uv_fol = bm_fol.loops.layers.uv.verify()
    _populate_olive_foliage_clouds(bm_fol, uv_fol, branch_tips, rng, cards_per_branch=15)
    fol_obj = make_foliage_mesh_obj("OliveTree_Foliage", bm_fol, [mat_fol])

    def olive_ao(wp, uv_v):
        nearest_sc = min(subcrown_centers, key=lambda c: (wp - c).length_squared)
        d_sub = (wp - nearest_sc).length
        sub_rad_t = min(1.0, d_sub / 1.18)
        sub_up_t = max(0.0, min(1.0, (wp.z - (nearest_sc.z - 0.65)) / 1.45))
        glob_h_t = max(0.0, min(1.0, (wp.z - 2.75) / 3.15))
        raw = 0.36 * sub_rad_t + 0.24 * sub_up_t + 0.16 * glob_h_t + 0.24 * uv_v
        return 0.55 + 0.45 * min(1.0, max(0.0, raw))

    bake_analytical_foliage_ao(fol_obj, olive_ao, warm_sun_tint=(0.02, 0.015, -0.01))
    transfer_subcrown_normals(
        fol_obj, subcrown_centers, global_center=(0.0, 0.0, 4.15), sub_weight=0.72, blend=0.78
    )

    export_botanical_asset(
        solid_objs=[trunk_obj],
        foliage_objs=[fol_obj],
        glb_name="olive_tree.glb",
        preview_name="olive_tree.png",
        ao_distance=2.8,
        ao_lift=0.54,
        preview_elev=17.0,
    )


def build_olive_tree_b():
    """Leaning wind-swept multi-stem ancient Tuscan olive (~5.4m tall):
    3 diverging twisted silver-ash trunks emerging from a gnarled basal root burl
    with asymmetric cascading silver-sage foliage pads."""
    print("\n--- Building olive_tree_b.glb (~5.4m wind-swept 3-stem Tuscan olive) ---")
    prepare_botanical_scene()
    rng = random.Random(515)

    mat_bark = get_material("olive_bark")
    mat_fol = get_botanical_card_material("olive_twig_card")
    bm_bark = bmesh.new()

    # A. Massive Ancient Gnarled Root Burl / Ceppaia (z = -0.85 .. +0.58m)
    burl_core = [
        ( 0.00,  0.00, -0.85, 0.56),
        ( 0.04, -0.02, -0.35, 0.62),
        ( 0.08,  0.03,  0.10, 0.54),
        ( 0.12,  0.04,  0.52, 0.42),
    ]
    add_organic_tube_to_bm(
        bm_bark, burl_core, segs=12, cap_start=True, cap_end=True,
        twist_rate=2.4, bark_flute=0.30, flute_freq=6, uv_u_scale=1.5, uv_v_scale=0.9, seed=21.7
    )

    # 6 knotted sprawling surface root claws & burl knuckles anchoring the hillside base
    for r_i in range(6):
        ang = r_i * (2.0 * math.pi / 6.0) + rng.uniform(-0.24, 0.24)
        r_pts = []
        for k in range(5):
            kt = k / 4.0
            z = -0.82 + kt * 1.34
            orbit = 0.82 * ((1.0 - kt) ** 1.35) + 0.18
            tw = ang + kt * 0.68 * (1 if r_i % 2 == 0 else -1)
            r_pts.append((math.cos(tw) * orbit, math.sin(tw) * orbit, z, 0.18 * (1.0 - 0.52 * kt)))
        add_organic_tube_to_bm(
            bm_bark, r_pts, segs=7, cap_start=True, cap_end=True,
            twist_rate=2.2, bark_flute=0.22, flute_freq=4, uv_v_scale=1.0, seed=r_i * 5.9
        )

    # B. 3 Diverging Twisted Trunks Leaning into Prevailing Tuscan Hillside Breeze (+X/+Y drift)
    stems = [
        # Stem 0: Tallest sweeping windward-leaning leader (reaches ~5.4m canopy top)
        (
            [
                ( 0.08,  0.05, 0.30, 0.26),
                ( 0.42,  0.16, 1.05, 0.22),
                ( 0.86,  0.30, 1.88, 0.19),
                ( 1.24,  0.42, 2.76, 0.16),
                ( 1.48,  0.52, 3.38, 0.13),
            ],
            [
                (  18.0, 1.15, 0.92),
                (  74.0, 0.96, 1.18),
                ( 146.0, 0.78, 1.32),
                ( 218.0, 0.92, 0.98),
                ( 292.0, 1.12, 0.74),
                (  42.0, 0.64, 1.46),
            ],
        ),
        # Stem 1: Mid cascading leeward-swept trunk
        (
            [
                ( 0.06, -0.10, 0.26, 0.23),
                ( 0.24, -0.44, 0.92, 0.19),
                ( 0.48, -0.82, 1.66, 0.16),
                ( 0.74, -1.08, 2.38, 0.13),
            ],
            [
                ( -42.0, 1.18, 0.68),
                ( -96.0, 1.08, 0.82),
                (  12.0, 1.05, 0.96),
                (-155.0, 0.84, 1.05),
                ( -68.0, 0.58, 1.24),
            ],
        ),
        # Stem 2: Low crooked counter-balancing stem with wind-sheared lower pad
        (
            [
                (-0.10,  0.08, 0.24, 0.21),
                (-0.46,  0.32, 0.84, 0.17),
                (-0.86,  0.56, 1.48, 0.145),
                (-1.08,  0.74, 2.02, 0.12),
            ],
            [
                ( 128.0, 1.06, 0.66),
                ( 178.0, 0.96, 0.82),
                (  72.0, 0.88, 0.98),
                ( 232.0, 0.84, 0.72),
            ],
        ),
    ]

    branch_tips = []
    subcrown_accum = {}
    sec_idx = 0

    for st_i, (st_pts, sub_specs) in enumerate(stems):
        add_organic_tube_to_bm(
            bm_bark, st_pts, segs=9, cap_start=False, cap_end=True,
            twist_rate=2.9, bark_flute=0.25, flute_freq=5, uv_u_scale=1.3, uv_v_scale=0.95, seed=st_i * 11.4
        )
        p_mid_stem = Vector(st_pts[-2][:3])
        p_top_stem = Vector(st_pts[-1][:3])
        r_top_stem = st_pts[-1][3]

        for b_j, (az_deg, s_reach, s_rise) in enumerate(sub_specs):
            t_fork = 0.25 + 0.75 * (b_j / max(1, len(sub_specs) - 1))
            fork_orig = p_mid_stem.lerp(p_top_stem, t_fork)
            az = math.radians(az_deg + rng.uniform(-10.0, 10.0))
            ca, sa = math.cos(az), math.sin(az)

            # Windward drift (+X, +0.25*Y) shapes crooked sweeping limbs
            mid_p = fork_orig + Vector((
                ca * s_reach * 0.50 + 0.14,
                sa * s_reach * 0.50 + 0.04,
                s_rise * 0.60 + rng.uniform(-0.06, 0.10),
            ))
            tip_p = fork_orig + Vector((
                ca * s_reach + 0.28,
                sa * s_reach + 0.08,
                s_rise,
            ))
            tip_p.z = max(2.45, min(4.68, tip_p.z))

            sr0 = r_top_stem * rng.uniform(0.62, 0.78)
            add_organic_tube_to_bm(
                bm_bark,
                [(*fork_orig, sr0), (*mid_p, sr0 * 0.62), (*tip_p, sr0 * 0.32)],
                segs=6, cap_start=False, cap_end=True,
                twist_rate=2.0, bark_flute=0.14, uv_v_scale=1.25, seed=sec_idx * 4.3
            )

            sc_id = st_i * 2 + (1 if b_j >= len(sub_specs) // 2 else 0)
            subcrown_accum.setdefault(sc_id, []).append(tip_p)

            twig_anchors = [tip_p]
            for side in (-1.0, 1.0):
                tw_az = az + side * rng.uniform(0.42, 0.80)
                tw_len = rng.uniform(0.32, 0.50)
                tw_end = tip_p + Vector((
                    math.cos(tw_az) * tw_len + 0.10,
                    math.sin(tw_az) * tw_len + 0.03,
                    rng.uniform(0.06, 0.32),
                ))
                tw_end.z = min(4.82, tw_end.z)
                add_organic_tube_to_bm(
                    bm_bark, [(*tip_p, sr0 * 0.30), (*tw_end, 0.014)],
                    segs=4, cap_start=False, cap_end=True, uv_v_scale=1.8,
                )
                twig_anchors.append(tw_end)

            branch_tips.append((tip_p, twig_anchors, az, sc_id))
            sec_idx += 1

    trunk_base = make_mesh_obj("OliveTreeB_TrunkBase", bm_bark, mat_bark, smooth_angle_deg=68.0)
    buttresses = build_flared_root_buttresses(
        "OliveTreeB", mat_bark, trunk_xy=(0.09, 0.03), trunk_r=0.44,
        n_roots=5, reach_range=(0.32, 0.46), rng=rng, seed=2.2,
    )
    trunk_obj = join_objects([trunk_base, *buttresses], "OliveTreeB_Trunk")

    subcrown_centers = [
        sum(pts, Vector((0, 0, 0))) / len(pts) + Vector((0.08, 0.0, 0.18))
        for pts in subcrown_accum.values()
    ]

    # C. Asymmetric Cascading Silver-Sage Foliage Pads (15 tips x 17 cards = 255 curved cards, top ~5.4m)
    bm_fol = bmesh.new()
    uv_fol = bm_fol.loops.layers.uv.verify()
    _populate_olive_foliage_clouds(
        bm_fol, uv_fol, branch_tips, rng,
        cards_per_branch=17,
        wind_drift_vec=(0.24, 0.07, -0.05),
        card_len_range=(0.80, 1.12),
        droop_bias=0.45,
    )
    fol_obj = make_foliage_mesh_obj("OliveTreeB_Foliage", bm_fol, [mat_fol])

    def olive_b_ao(wp, uv_v):
        nearest_sc = min(subcrown_centers, key=lambda c: (wp - c).length_squared)
        d_sub = (wp - nearest_sc).length
        sub_rad_t = min(1.0, d_sub / 1.12)
        sub_up_t = max(0.0, min(1.0, (wp.z - (nearest_sc.z - 0.60)) / 1.35))
        glob_h_t = max(0.0, min(1.0, (wp.z - 2.25) / 3.05))
        raw = 0.36 * sub_rad_t + 0.26 * sub_up_t + 0.14 * glob_h_t + 0.24 * uv_v
        return 0.55 + 0.45 * min(1.0, max(0.0, raw))

    bake_analytical_foliage_ao(fol_obj, olive_b_ao, warm_sun_tint=(0.02, 0.015, -0.01))
    transfer_subcrown_normals(
        fol_obj, subcrown_centers, global_center=(0.45, 0.05, 3.65), sub_weight=0.76, blend=0.78
    )

    export_botanical_asset(
        solid_objs=[trunk_obj],
        foliage_objs=[fol_obj],
        glb_name="olive_tree_b.glb",
        preview_name="olive_tree_b.png",
        ao_distance=2.6,
        ao_lift=0.54,
        preview_elev=17.0,
    )


def build_olive_tree_c():
    """Wide-spreading century-old orchard olive (~6.4m tall, ~7.0m spread):
    thick deeply fluted twisted silver-ash trunk forking low (z ~ 1.32m) into 4 irregular
    wide-splaying boughs with open airy sunlight gaps between separated foliage clouds."""
    print("\n--- Building olive_tree_c.glb (~6.4m wide century-old orchard olive) ---")
    prepare_botanical_scene()
    rng = random.Random(525)

    mat_bark = get_material("olive_bark")
    mat_fol = get_botanical_card_material("olive_twig_card")
    bm_bark = bmesh.new()

    # A. Massive Century-Old Fluted Twisted Trunk Forking Low at z ~ 1.32m
    trunk_pts = [
        ( 0.00,  0.00, -0.85, 0.58),
        ( 0.04, -0.03, -0.25, 0.54),
        ( 0.07,  0.04,  0.28, 0.49),
        (-0.04,  0.07,  0.82, 0.45),
        (-0.06,  0.03,  1.34, 0.42),
    ]
    add_organic_tube_to_bm(
        bm_bark, trunk_pts, segs=12, cap_start=True, cap_end=True,
        twist_rate=3.1, bark_flute=0.32, flute_freq=6, uv_u_scale=1.55, uv_v_scale=0.88, seed=33.1
    )

    # 6 heavy twisted buttress ribs braiding from deep roots into the low fork saddle
    for r_i in range(6):
        ang = r_i * (2.0 * math.pi / 6.0) + rng.uniform(-0.22, 0.22)
        r_pts = []
        for k in range(6):
            kt = k / 5.0
            z = -0.85 + kt * 2.12
            tw = ang + kt * 1.15 * (1 if r_i % 2 == 0 else -0.85)
            orbit = 0.86 * ((1.0 - kt) ** 1.3) + 0.20
            rx = math.cos(tw) * orbit + trunk_pts[min(4, k)][0] * kt
            ry = math.sin(tw) * orbit + trunk_pts[min(4, k)][1] * kt
            r_pts.append((rx, ry, z, 0.185 * (1.0 - 0.42 * kt)))
        add_organic_tube_to_bm(
            bm_bark, r_pts, segs=7, cap_start=True, cap_end=True,
            twist_rate=2.3, bark_flute=0.22, flute_freq=4, uv_v_scale=0.95, seed=r_i * 6.3
        )

    # B. 4 Irregular Wide-Spreading Primary Boughs from Low Saddle (z = 1.28m) -> 19 Separated Sub-Branches
    fork_hub = Vector((-0.05, 0.03, 1.28))
    # (az_deg, reach_r, end_z, base_r, sub_count, height_tier_boost)
    bough_specs = [
        (  18.0, 2.15, 2.88, 0.235, 5, 0.00),  # wide low orchard limb
        ( 108.0, 1.72, 3.55, 0.220, 5, 0.65),  # tall ascending crown-summit bough (reaches ~6.4m!)
        ( 198.0, 2.28, 3.02, 0.230, 5, 0.18),  # sweeping opposite wide limb
        ( 286.0, 1.88, 3.28, 0.210, 4, 0.38),  # mid-elevated twisted limb
    ]

    branch_tips = []
    subcrown_accum = {}
    sec_idx = 0

    for b_idx, (az_deg, reach_r, end_z, base_r, n_sec, h_boost) in enumerate(bough_specs):
        az = math.radians(az_deg)
        ca, sa = math.cos(az), math.sin(az)
        start_p = fork_hub + Vector((ca * 0.18, sa * 0.18, rng.uniform(-0.06, 0.10)))
        # Pronounced orchard elbow sweep: spreads wide horizontally first, then rises!
        p1 = start_p + Vector((
            math.cos(az + 0.22) * reach_r * 0.48,
            math.sin(az + 0.22) * reach_r * 0.48,
            (end_z - start_p.z) * 0.36,
        ))
        p2 = start_p + Vector((
            math.cos(az - 0.16) * reach_r * 0.80,
            math.sin(az - 0.16) * reach_r * 0.80,
            (end_z - start_p.z) * 0.72,
        ))
        b_end = start_p + Vector((ca * reach_r, sa * reach_r, end_z - start_p.z))

        add_organic_tube_to_bm(
            bm_bark,
            [(*start_p, base_r), (*p1, base_r * 0.78), (*p2, base_r * 0.58), (*b_end, base_r * 0.42)],
            segs=9, cap_start=False, cap_end=True,
            twist_rate=2.1, bark_flute=0.18, flute_freq=4, uv_v_scale=0.92, seed=b_idx * 8.1
        )

        for s_i in range(n_sec):
            frac = s_i / max(1, n_sec - 1)
            fork_orig = p1.lerp(b_end, 0.22 + 0.78 * frac)
            # Splay sub-branches wide apart to preserve open airy sunlight gaps between clouds!
            s_az = az + (frac - 0.5) * 1.32 + rng.uniform(-0.12, 0.12)
            sca, ssa = math.cos(s_az), math.sin(s_az)

            if s_i == n_sec - 2:
                s_reach = rng.uniform(0.65, 1.05)
                s_rise = rng.uniform(1.65, 2.08) + h_boost * 0.42
            elif s_i in (0, n_sec - 1):
                s_reach = rng.uniform(1.08, 1.48)
                s_rise = rng.uniform(0.75, 1.25) + h_boost * 0.25
            else:
                s_reach = rng.uniform(0.85, 1.25)
                s_rise = rng.uniform(1.18, 1.62) + h_boost * 0.35

            s_mid = fork_orig + Vector((
                sca * s_reach * 0.52 + rng.uniform(-0.15, 0.15),
                ssa * s_reach * 0.52 + rng.uniform(-0.15, 0.15),
                s_rise * 0.56,
            ))
            s_tip = fork_orig + Vector((sca * s_reach, ssa * s_reach, s_rise))

            horiz = math.hypot(s_tip.x, s_tip.y)
            if horiz > 2.98:
                s_tip.x *= 2.98 / horiz
                s_tip.y *= 2.98 / horiz
            # Keep open airy central bowl (push inner branches slightly outward so center isn't clogged!)
            if horiz < 0.85 and s_tip.z < 5.0:
                s_tip.x *= 0.92 / max(0.2, horiz)
                s_tip.y *= 0.92 / max(0.2, horiz)
            s_tip.z = max(3.15, min(5.58, s_tip.z))

            sr0 = base_r * (0.48 - 0.06 * frac)
            add_organic_tube_to_bm(
                bm_bark,
                [(*fork_orig, sr0), (*s_mid, sr0 * 0.64), (*s_tip, sr0 * 0.32)],
                segs=6, cap_start=False, cap_end=True,
                twist_rate=1.7, bark_flute=0.12, uv_v_scale=1.2, seed=sec_idx * 3.7
            )

            sc_id = b_idx * 2 + (1 if s_tip.z > 4.65 else 0)
            subcrown_accum.setdefault(sc_id, []).append(s_tip)

            twig_anchors = [s_tip]
            for side in (-1.0, 1.0):
                tw_az = s_az + side * rng.uniform(0.45, 0.82)
                tw_len = rng.uniform(0.28, 0.44)
                tw_end = s_tip + Vector((math.cos(tw_az) * tw_len, math.sin(tw_az) * tw_len, rng.uniform(0.16, 0.38)))
                tw_end.z = min(5.74, tw_end.z)
                add_organic_tube_to_bm(
                    bm_bark, [(*s_tip, sr0 * 0.30), (*tw_end, 0.015)],
                    segs=4, cap_start=False, cap_end=True, uv_v_scale=1.8,
                )
                twig_anchors.append(tw_end)

            branch_tips.append((s_tip, twig_anchors, s_az, sc_id))
            sec_idx += 1

    trunk_base = make_mesh_obj("OliveTreeC_TrunkBase", bm_bark, mat_bark, smooth_angle_deg=68.0)
    buttresses = build_flared_root_buttresses(
        "OliveTreeC", mat_bark, trunk_xy=(0.05, 0.03), trunk_r=0.46,
        n_roots=5, reach_range=(0.34, 0.48), rng=rng, seed=3.3,
    )
    trunk_obj = join_objects([trunk_base, *buttresses], "OliveTreeC_Trunk")

    subcrown_centers = [
        sum(pts, Vector((0, 0, 0))) / len(pts) + Vector((0, 0, 0.22))
        for pts in subcrown_accum.values()
    ]

    # C. Lush Yet Well-Separated Foliage Clouds (19 tips x 17 cards = 323 cards, summit ~6.4m, airy sunlit gaps!)
    bm_fol = bmesh.new()
    uv_fol = bm_fol.loops.layers.uv.verify()
    _populate_olive_foliage_clouds(
        bm_fol, uv_fol, branch_tips, rng,
        cards_per_branch=17,
        card_len_range=(0.88, 1.18),
        droop_bias=0.12,
    )
    fol_obj = make_foliage_mesh_obj("OliveTreeC_Foliage", bm_fol, [mat_fol])

    def olive_c_ao(wp, uv_v):
        nearest_sc = min(subcrown_centers, key=lambda c: (wp - c).length_squared)
        d_sub = (wp - nearest_sc).length
        sub_rad_t = min(1.0, d_sub / 1.15)
        sub_up_t = max(0.0, min(1.0, (wp.z - (nearest_sc.z - 0.65)) / 1.45))
        glob_h_t = max(0.0, min(1.0, (wp.z - 2.85) / 3.45))
        raw = 0.38 * sub_rad_t + 0.24 * sub_up_t + 0.14 * glob_h_t + 0.24 * uv_v
        return 0.56 + 0.44 * min(1.0, max(0.0, raw))

    bake_analytical_foliage_ao(fol_obj, olive_c_ao, warm_sun_tint=(0.02, 0.015, -0.01))
    transfer_subcrown_normals(
        fol_obj, subcrown_centers, global_center=(0.0, 0.0, 4.35), sub_weight=0.78, blend=0.78
    )

    export_botanical_asset(
        solid_objs=[trunk_obj],
        foliage_objs=[fol_obj],
        glb_name="olive_tree_c.glb",
        preview_name="olive_tree_c.png",
        ao_distance=3.0,
        ao_lift=0.54,
        preview_elev=17.0,
    )


# ---------------------------------------------------------------------------
# 6 & 7. ITALIAN STONE / UMBRELLA PINES — JIGSAW-PLATED `pine_bark` & CLOUD SUB-DOMES
#   - pine_tree.glb   (~13.3m S-curved leaning trunk + root flare, 7 sinuous boughs, tiered cloud domes)
#   - pine_tree_b.glb (~11.8m wind-sculpted twin-forked coastal pine forking at z~4.6m into 2 domes)
# ---------------------------------------------------------------------------

def _add_pine_cloud_dome_cards(bm_fol, uv_fol, dome_center, rx, ry, rz, n_cards, rng,
                               max_z=None, card_len_range=(1.18, 1.54)):
    """Sculpt a billowing 3D cloud-like Mediterranean Pinus pinea umbrella sub-dome cushion
    with dense dark-emerald needle cards hugging an ellipsoidal cloud envelope (never a flat slab!)."""
    golden_ang = 2.39996323
    dc = Vector(dome_center)

    for k in range(n_cards):
        frac = (k + 0.5) / n_cards
        # Concentrate foliage over the billowing upper hemisphere & rounded cloud rim
        phi = math.acos(1.0 - 1.28 * frac)  # 0 (zenith) .. ~106 deg (tucked rounded underside rim)
        az = k * golden_ang + rng.uniform(-0.18, 0.18)
        sp = math.sin(phi)
        cp = math.cos(phi)

        # Subtle cloud-lobe puffiness around azimuth
        puff = 1.0 + 0.10 * math.cos(az * 3.0 + dc.x) + 0.07 * math.sin(az * 2.0 - dc.y)
        shell_t = rng.uniform(0.62, 0.96)
        local_p = Vector((
            rx * puff * sp * math.cos(az) * shell_t,
            ry * puff * sp * math.sin(az) * shell_t,
            rz * (cp * (1.0 if cp >= 0 else 0.58)) * shell_t,
        ))
        orig = dc + local_p

        out_n = Vector((
            math.cos(az) * sp / max(0.4, rx),
            math.sin(az) * sp / max(0.4, ry),
            max(-0.15, cp) / max(0.35, rz),
        ))
        if out_n.length < 1e-4:
            out_n = Vector((0.0, 0.0, 1.0))
        else:
            out_n.normalize()

        # Cards fan tangentially/outward across the rounded cloud cushion surface
        tang_az = az + rng.uniform(-0.55, 0.55)
        horiz_dir = Vector((math.cos(tang_az), math.sin(tang_az), 0.0))
        pitch_deg = 56.0 * max(0.0, cp) + 12.0 * sp - 16.0 * max(0.0, -cp) + rng.uniform(-7.0, 7.0)
        pitch = math.radians(pitch_deg)
        dir_v = (horiz_dir * math.cos(pitch) + Vector((0.0, 0.0, math.sin(pitch)))).normalized()

        sky_up = (out_n * 0.72 + Vector((0.0, 0.0, 0.55))).normalized()
        up_v = Matrix.Rotation(rng.uniform(-0.78, 0.78), 3, dir_v) @ sky_up

        c_len = rng.uniform(card_len_range[0], card_len_range[1])
        if max_z is not None and orig.z + dir_v.z * c_len > max_z:
            c_len = max(0.78, (max_z - orig.z) / max(0.32, dir_v.z))
        c_wid = c_len * rng.uniform(0.96, 1.14)

        add_curved_foliage_card(
            bm_fol, uv_fol, orig, dir_v, up_v,
            width=c_wid, length=c_len,
            bend=rng.uniform(0.18, 0.28), cup=rng.uniform(0.14, 0.20),
        )


def _add_pine_root_flare(bm_bark, base_xy, base_r, n_roots, rng, seed=0.0):
    """Sculpt fluted Mediterranean Pinus pinea buttress root spurs flaring wide at grade (z=0)
    and tucking cleanly into the underground anchor below z=-0.35m."""
    bx, by = base_xy
    for r_i in range(n_roots):
        ang = r_i * (2.0 * math.pi / n_roots) + rng.uniform(-0.22, 0.22)
        r_pts = []
        # kt=0 at z=-0.65 (tucked inside anchor), peaking wide at grade z=-0.05..+0.25, blending into trunk at z=+1.15
        z_stations = [-0.65, -0.22, 0.04, 0.36, 0.74, 1.18]
        orbit_mults = [0.42, 1.48, 1.32, 0.92, 0.56, 0.28]
        rad_mults = [0.22, 0.36, 0.34, 0.28, 0.21, 0.12]
        for z, om, rm in zip(z_stations, orbit_mults, rad_mults):
            tw = ang + math.sin((z + 0.6) * 2.2 + r_i) * 0.12
            orbit = base_r * om
            rad = base_r * rm
            r_pts.append((bx + math.cos(tw) * orbit, by + math.sin(tw) * orbit, z, rad))
        add_organic_tube_to_bm(
            bm_bark, r_pts, segs=6, cap_start=True, cap_end=True,
            twist_rate=0.45, bark_flute=0.14, flute_freq=3, uv_v_scale=0.75, seed=seed + r_i * 3.7
        )


def build_pine_tree():
    print("\n--- Building pine_tree.glb (13.3m Pinus pinea with S-curve trunk, root flare & cloud sub-domes) ---")
    prepare_botanical_scene()
    rng = random.Random(606)

    mat_bark = get_material("pine_bark")
    mat_fol = get_botanical_card_material("pine_twig_card")
    bm_bark = bmesh.new()

    # A. Graceful Leaning / S-Curved Trunk with Fluted Root Flare (z = -1.0 .. 7.75m, NEVER a straight stick!)
    fork_z = 7.75

    def trunk_spine(z):
        ht = max(0.0, min(1.0, z / fork_z))
        # Pronounced natural Mediterranean S-curve & gentle lean
        sx = 0.78 * math.sin(ht * math.pi * 1.12) + 0.34 * (ht ** 1.5)
        sy = -0.44 * math.sin(ht * math.pi * 1.35) + 0.22 * ht
        return sx, sy

    trunk_pts = []
    t_steps = 18
    for i in range(t_steps + 1):
        t = i / t_steps
        z = -1.00 + t * (fork_z + 1.00)
        sx, sy = trunk_spine(z)
        if z < 0.85:
            flare_t = max(0.0, (0.85 - z) / 1.85)
            r = 0.39 + 0.24 * (flare_t ** 1.55)
        else:
            ht = (z - 0.85) / (fork_z - 0.85)
            r = 0.39 - 0.135 * (ht ** 0.88) + 0.012 * math.sin(ht * 9.0)
        trunk_pts.append((sx, sy, z, r))

    add_organic_tube_to_bm(
        bm_bark, trunk_pts, segs=11, cap_start=True, cap_end=True,
        twist_rate=0.55, bark_flute=0.14, flute_freq=6, uv_u_scale=1.55, uv_v_scale=0.55, seed=60.6
    )
    _add_pine_root_flare(bm_bark, (0.0, 0.0), base_r=0.44, n_roots=6, rng=rng, seed=61.0)

    # 3 weathered wind-pruned lower branch stubs along upper S-curved trunk
    for st_z, st_ang, st_len in ((5.15, 0.65, 0.46), (6.15, 2.85, 0.50), (6.95, 4.75, 0.38)):
        bx, by = trunk_spine(st_z)
        add_organic_tube_to_bm(
            bm_bark,
            [
                (bx, by, st_z, 0.088),
                (bx + math.cos(st_ang) * st_len * 0.58, by + math.sin(st_ang) * st_len * 0.58, st_z + 0.12, 0.054),
                (bx + math.cos(st_ang) * st_len, by + math.sin(st_ang) * st_len, st_z + 0.22, 0.026),
            ],
            segs=5, cap_start=False, cap_end=True, uv_v_scale=1.0,
        )

    crown_hub = Vector(trunk_pts[-1][:3])

    # B. 7 Sinuous Candelabra Spreading Boughs & Secondary Forks at Staggered Cloud-Tier Heights!
    # (az_deg, reach_r, end_z, tier_mode: 'low_skirt' | 'mid_cloud' | 'high_shoulder', n_sub)
    bough_specs = [
        (   8.0, 3.35,  9.72, "low_skirt",     3),
        (  58.0, 2.72, 10.58, "mid_cloud",     3),
        ( 112.0, 3.22,  9.88, "low_skirt",     3),
        ( 166.0, 2.38, 11.05, "high_shoulder", 4),
        ( 216.0, 3.28,  9.78, "low_skirt",     3),
        ( 268.0, 2.66, 10.68, "mid_cloud",     3),
        ( 318.0, 2.48, 10.95, "high_shoulder", 3),
    ]

    cloud_domes = []  # (center_vec, rx, ry, rz, n_cards)

    for l_i, (az_deg, reach, end_z, tier_mode, n_sub) in enumerate(bough_specs):
        az = math.radians(az_deg + rng.uniform(-6.0, 6.0))
        ca, sa = math.cos(az), math.sin(az)
        l_start = crown_hub + Vector((ca * 0.12, sa * 0.12, -rng.uniform(0.05, 0.48)))
        dz = end_z - l_start.z

        # Sinuous candelabra S-sweep: bows outward/slightly dipped at elbow, then curves upward!
        p1 = l_start + Vector((
            math.cos(az + 0.20) * reach * 0.42,
            math.sin(az + 0.20) * reach * 0.42,
            dz * 0.34 - 0.14,
        ))
        p2 = l_start + Vector((
            math.cos(az - 0.14) * reach * 0.78,
            math.sin(az - 0.14) * reach * 0.78,
            dz * 0.68,
        ))
        p3 = l_start + Vector((ca * reach, sa * reach, dz))
        base_r = rng.uniform(0.165, 0.198)

        add_organic_tube_to_bm(
            bm_bark,
            [(*l_start, base_r), (*p1, base_r * 0.76), (*p2, base_r * 0.54), (*p3, base_r * 0.34)],
            segs=7, cap_start=False, cap_end=True,
            twist_rate=0.85, bark_flute=0.10, uv_v_scale=0.75, seed=l_i * 5.3
        )

        limb_tips = []
        for s_i in range(n_sub):
            frac = s_i / max(1, n_sub - 1)
            fork_p = p1.lerp(p3, 0.36 + 0.64 * frac)
            s_az = az + (frac - 0.5) * 0.88 + rng.uniform(-0.10, 0.10)
            if tier_mode == "low_skirt":
                s_reach = rng.uniform(0.95, 1.32)
                s_rise = rng.uniform(0.52, 0.92)
            elif tier_mode == "mid_cloud":
                s_reach = rng.uniform(0.82, 1.18)
                s_rise = rng.uniform(0.82, 1.28)
            else:
                s_reach = rng.uniform(0.65, 1.02)
                s_rise = rng.uniform(1.05, 1.48)

            s_mid = fork_p + Vector((
                math.cos(s_az + 0.15) * s_reach * 0.54,
                math.sin(s_az + 0.15) * s_reach * 0.54,
                s_rise * 0.48,
            ))
            s_tip = fork_p + Vector((math.cos(s_az) * s_reach, math.sin(s_az) * s_reach, s_rise))

            rad_xy = math.hypot(s_tip.x - crown_hub.x, s_tip.y - crown_hub.y)
            if rad_xy > 3.92:
                sc_xy = 3.92 / rad_xy
                s_tip.x = crown_hub.x + (s_tip.x - crown_hub.x) * sc_xy
                s_tip.y = crown_hub.y + (s_tip.y - crown_hub.y) * sc_xy

            sr0 = base_r * 0.46
            add_organic_tube_to_bm(
                bm_bark,
                [(*fork_p, sr0), (*s_mid, sr0 * 0.64), (*s_tip, sr0 * 0.30)],
                segs=5, cap_start=False, cap_end=True, uv_v_scale=0.95,
            )

            for side in (-1.0, 1.0):
                tw_az = s_az + side * rng.uniform(0.45, 0.80)
                tw_end = s_tip + Vector((math.cos(tw_az) * 0.36, math.sin(tw_az) * 0.36, rng.uniform(0.20, 0.38)))
                add_organic_tube_to_bm(
                    bm_bark, [(*s_tip, sr0 * 0.28), (*tw_end, 0.018)],
                    segs=4, cap_start=False, cap_end=True, uv_v_scale=1.4,
                )
            limb_tips.append(s_tip)

        dome_c = sum(limb_tips, Vector((0, 0, 0))) / len(limb_tips) + Vector((0, 0, 0.26))
        if tier_mode == "low_skirt":
            cloud_domes.append((dome_c, 1.55, 1.42, 0.82, 46))
        elif tier_mode == "mid_cloud":
            cloud_domes.append((dome_c, 1.62, 1.48, 0.90, 50))
        else:
            cloud_domes.append((dome_c, 1.58, 1.46, 0.92, 50))

    # Central sinuous twin-forked summit leaders supporting 3 high billowing upper cloud domes (summit ~13.35m!)
    summit_specs = [
        (Vector((-0.55,  0.42, 4.15)), 1.78, 1.62, 0.98, 58),
        (Vector(( 0.68, -0.38, 3.88)), 1.68, 1.54, 0.92, 52),
        (Vector(( 0.08,  0.12, 4.48)), 1.56, 1.48, 0.94, 54),
    ]
    for s_off, rx, ry, rz, nc in summit_specs:
        l_mid = crown_hub + Vector((s_off.x * 0.45 + 0.12, s_off.y * 0.45 - 0.10, s_off.z * 0.52))
        l_top = crown_hub + s_off
        add_organic_tube_to_bm(
            bm_bark,
            [(*crown_hub, 0.19), (*l_mid, 0.12), (*l_top, 0.048)],
            segs=6, cap_start=False, cap_end=True, uv_v_scale=0.85,
        )
        cloud_domes.append((l_top + Vector((0, 0, 0.20)), rx, ry, rz, nc))

    trunk_base = make_mesh_obj("PineTree_TrunkBase", bm_bark, mat_bark, smooth_angle_deg=65.0)
    buttresses = build_flared_root_buttresses(
        "PineTree", mat_bark, trunk_xy=(0.06, -0.04), trunk_r=0.42,
        n_roots=5, reach_range=(0.32, 0.46), rng=rng, seed=4.4,
    )
    trunk_obj = join_objects([trunk_base, *buttresses], "PineTree_Trunk")

    # C. 10 Multi-Tiered Billowing Cloud-Like Umbrella Sub-Domes (498 rich dark-emerald needle cards)
    bm_fol = bmesh.new()
    uv_fol = bm_fol.loops.layers.uv.verify()
    subcrown_centers = []
    for dc, rx, ry, rz, nc in cloud_domes:
        _add_pine_cloud_dome_cards(
            bm_fol, uv_fol, dc, rx, ry, rz, nc, rng,
            max_z=13.40, card_len_range=(1.16, 1.52),
        )
        subcrown_centers.append(dc)

    fol_obj = make_foliage_mesh_obj("PineTree_Foliage", bm_fol, [mat_fol])

    def pine_ao(wp, uv_v):
        nearest_sc = min(subcrown_centers, key=lambda c: (wp - c).length_squared)
        d_vec = wp - nearest_sc
        sub_up_t = max(0.0, min(1.0, (d_vec.z + 0.75) / 1.65))
        sub_rad_t = min(1.0, math.hypot(d_vec.x, d_vec.y) / 1.65)
        glob_h_t = max(0.0, min(1.0, (wp.z - 9.45) / 3.75))
        raw = 0.36 * sub_up_t + 0.26 * (glob_h_t ** 0.85) + 0.16 * sub_rad_t + 0.22 * uv_v
        return 0.48 + 0.52 * min(1.0, max(0.0, raw))

    bake_analytical_foliage_ao(fol_obj, pine_ao, warm_sun_tint=(0.014, 0.012, -0.008))
    transfer_subcrown_normals(
        fol_obj, subcrown_centers,
        global_center=(crown_hub.x, crown_hub.y, 10.65),
        sub_weight=0.72, blend=0.80,
    )

    export_botanical_asset(
        solid_objs=[trunk_obj],
        foliage_objs=[fol_obj],
        glb_name="pine_tree.glb",
        preview_name="pine_tree.png",
        ao_distance=3.8,
        ao_lift=0.50,
        preview_elev=16.0,
    )


def build_pine_tree_b():
    """Wind-sculpted twin-forked coastal Italian Stone Pine (~11.8m tall):
    crooked leaning trunk with fluted root flare forking around z ~ 4.6m into two
    asymmetric sinuous sub-trunks supporting two multi-tiered umbrella cloud domes
    at distinctly different heights (~10.1m lower dome & ~11.8m upper dome)."""
    print("\n--- Building pine_tree_b.glb (~11.8m twin-forked crooked coastal Stone Pine) ---")
    prepare_botanical_scene()
    rng = random.Random(616)

    mat_bark = get_material("pine_bark")
    mat_fol = get_botanical_card_material("pine_twig_card")
    bm_bark = bmesh.new()

    # A. Leaning Crooked Coastal Main Trunk with Buttress Root Flare up to Saddle Fork at z = 4.60m!
    fork_z = 4.60
    main_pts = []
    for i in range(13):
        t = i / 12.0
        z = -1.00 + t * (fork_z + 1.00)
        ht = max(0.0, z) / fork_z
        sx = 0.72 * (ht ** 1.15) + 0.16 * math.sin(ht * math.pi * 1.3)
        sy = -0.26 * (ht ** 1.2) + 0.12 * math.sin(ht * math.pi)
        if z < 0.80:
            flare_t = max(0.0, min(1.0, (0.80 - max(-0.25, z)) / 1.05))
            r = 0.40 + 0.18 * (flare_t ** 1.5)
        else:
            r = 0.40 - 0.085 * ht
        main_pts.append((sx, sy, z, r))

    add_organic_tube_to_bm(
        bm_bark, main_pts, segs=11, cap_start=True, cap_end=True,
        twist_rate=0.65, bark_flute=0.16, flute_freq=6, uv_u_scale=1.55, uv_v_scale=0.58, seed=71.2
    )
    _add_pine_root_flare(bm_bark, (0.0, 0.0), base_r=0.45, n_roots=5, rng=rng, seed=74.0)

    fork_saddle = Vector(main_pts[-1][:3])

    # B. Twin Asymmetric Sinuous Sub-Trunks Forking Seamlessly at z = 4.60m!
    # Sub-Trunk 1 (Tall Windward Primary Crown Hub at z = 8.35m -> canopy top ~11.82m)
    sub1_pts = [
        (*(fork_saddle + Vector((0.04, 0.02, -0.18))), 0.295),
        (fork_saddle.x + 0.50, fork_saddle.y + 0.20, 5.80, 0.245),
        (fork_saddle.x + 1.04, fork_saddle.y + 0.38, 7.10, 0.210),
        (fork_saddle.x + 1.38, fork_saddle.y + 0.46, 8.35, 0.180),
    ]
    add_organic_tube_to_bm(
        bm_bark, sub1_pts, segs=9, cap_start=False, cap_end=True,
        twist_rate=0.75, bark_flute=0.12, flute_freq=5, uv_u_scale=1.35, uv_v_scale=0.62, seed=81.5
    )

    # Sub-Trunk 2 (Wide-Swept Lower Crooked Coastal Crown Hub at z = 6.38m -> canopy top ~9.75m)
    sub2_pts = [
        (*(fork_saddle + Vector((-0.05, -0.04, -0.22))), 0.275),
        (fork_saddle.x - 0.88, fork_saddle.y - 0.35, 5.26, 0.215),
        (fork_saddle.x - 1.84, fork_saddle.y - 0.62, 5.88, 0.182),
        (fork_saddle.x - 2.46, fork_saddle.y - 0.78, 6.38, 0.158),
    ]
    add_organic_tube_to_bm(
        bm_bark, sub2_pts, segs=9, cap_start=False, cap_end=True,
        twist_rate=0.85, bark_flute=0.12, flute_freq=5, uv_u_scale=1.35, uv_v_scale=0.62, seed=92.3
    )

    # Weathered coastal branch stubs on both sub-trunks
    for p_stub, s_ang in ((sub1_pts[1], 0.6), (sub1_pts[2], 3.5), (sub2_pts[1], 2.4)):
        add_organic_tube_to_bm(
            bm_bark,
            [
                (p_stub[0], p_stub[1], p_stub[2], 0.072),
                (p_stub[0] + math.cos(s_ang) * 0.38, p_stub[1] + math.sin(s_ang) * 0.38, p_stub[2] + 0.16, 0.024),
            ],
            segs=5, cap_start=False, cap_end=True, uv_v_scale=1.1,
        )

    hub_hi = Vector(sub1_pts[-1][:3])
    hub_lo = Vector(sub2_pts[-1][:3])
    cloud_domes = []

    def build_umbrella_boughs(hub, bough_list, leader_off, max_rad_clamp, seed_base):
        for idx_b, (az_deg, reach, rise, rx, ry, rz, nc) in enumerate(bough_list):
            az = math.radians(az_deg + rng.uniform(-6.0, 6.0))
            ca, sa = math.cos(az), math.sin(az)
            st = hub + Vector((ca * 0.10, sa * 0.10, -rng.uniform(0.04, 0.28)))
            p1 = st + Vector((math.cos(az + 0.18) * reach * 0.45, math.sin(az + 0.18) * reach * 0.45, rise * 0.34 - 0.10))
            p2 = st + Vector((math.cos(az - 0.12) * reach * 0.78, math.sin(az - 0.12) * reach * 0.78, rise * 0.70))
            p3 = st + Vector((ca * reach, sa * reach, rise))
            br0 = rng.uniform(0.135, 0.162)
            add_organic_tube_to_bm(
                bm_bark,
                [(*st, br0), (*p1, br0 * 0.75), (*p2, br0 * 0.52), (*p3, br0 * 0.32)],
                segs=7, cap_start=False, cap_end=True,
                twist_rate=0.8, bark_flute=0.09, uv_v_scale=0.8, seed=seed_base + idx_b * 4.1
            )

            tips = []
            for s_k in range(3):
                fk = s_k / 2.0
                fp = p1.lerp(p3, 0.38 + 0.62 * fk)
                s_az = az + (fk - 0.5) * 0.85 + rng.uniform(-0.08, 0.08)
                s_rch = rng.uniform(0.72, 1.06)
                s_ris = rng.uniform(0.55, 1.02)
                s_mid = fp + Vector((math.cos(s_az) * s_rch * 0.52, math.sin(s_az) * s_rch * 0.52, s_ris * 0.52))
                s_tip = fp + Vector((math.cos(s_az) * s_rch, math.sin(s_az) * s_rch, s_ris))
                r_xy = math.hypot(s_tip.x - hub.x, s_tip.y - hub.y)
                if r_xy > max_rad_clamp:
                    sc_r = max_rad_clamp / r_xy
                    s_tip.x = hub.x + (s_tip.x - hub.x) * sc_r
                    s_tip.y = hub.y + (s_tip.y - hub.y) * sc_r
                add_organic_tube_to_bm(
                    bm_bark,
                    [(*fp, br0 * 0.44), (*s_mid, br0 * 0.28), (*s_tip, br0 * 0.14)],
                    segs=5, cap_start=False, cap_end=True, uv_v_scale=1.0,
                )
                tips.append(s_tip)
            dc = sum(tips, Vector((0, 0, 0))) / len(tips) + Vector((0, 0, 0.22))
            cloud_domes.append((dc, rx, ry, rz, nc))

        # Summit leader dome for this umbrella fork
        l_mid = hub + leader_off * 0.52 + Vector((0.08, -0.06, 0.0))
        l_top = hub + leader_off
        add_organic_tube_to_bm(
            bm_bark,
            [(*hub, 0.15), (*l_mid, 0.095), (*l_top, 0.042)],
            segs=6, cap_start=False, cap_end=True, uv_v_scale=0.9,
        )
        cloud_domes.append((l_top + Vector((0, 0, 0.18)), 1.66, 1.52, 0.90, 54))

    # Upper Wind-Swept Umbrella Dome (~9.4 .. 11.82m)
    build_umbrella_boughs(
        hub_hi,
        [
            (   6.0, 2.35, 1.65, 1.48, 1.36, 0.80, 44),
            (  74.0, 2.10, 2.02, 1.45, 1.34, 0.84, 44),
            ( 148.0, 1.85, 2.18, 1.38, 1.28, 0.82, 40),
            ( 232.0, 1.98, 1.88, 1.42, 1.32, 0.80, 42),
            ( 304.0, 2.28, 1.72, 1.46, 1.36, 0.82, 44),
        ],
        leader_off=Vector((0.22, 0.10, 2.68)),
        max_rad_clamp=3.05,
        seed_base=100.0,
    )

    # Lower Asymmetric Coastal Umbrella Dome (~7.9 .. 10.05m)
    build_umbrella_boughs(
        hub_lo,
        [
            ( 118.0, 2.05, 1.45, 1.42, 1.30, 0.76, 40),
            ( 192.0, 2.28, 1.32, 1.48, 1.36, 0.78, 44),
            ( 266.0, 2.02, 1.62, 1.42, 1.30, 0.80, 40),
            ( 342.0, 1.62, 1.78, 1.32, 1.24, 0.76, 36),
        ],
        leader_off=Vector((-0.24, -0.10, 2.30)),
        max_rad_clamp=2.80,
        seed_base=200.0,
    )

    trunk_base = make_mesh_obj("PineTreeB_TrunkBase", bm_bark, mat_bark, smooth_angle_deg=65.0)
    buttresses = build_flared_root_buttresses(
        "PineTreeB", mat_bark, trunk_xy=(0.04, -0.02), trunk_r=0.42,
        n_roots=4, reach_range=(0.32, 0.46), rng=rng, seed=5.5,
    )
    trunk_obj = join_objects([trunk_base, *buttresses], "PineTreeB_Trunk")

    bm_fol = bmesh.new()
    uv_fol = bm_fol.loops.layers.uv.verify()
    subcrown_centers = []
    for dc, rx, ry, rz, nc in cloud_domes:
        _add_pine_cloud_dome_cards(
            bm_fol, uv_fol, dc, rx, ry, rz, nc, rng,
            max_z=11.86, card_len_range=(1.12, 1.46),
        )
        subcrown_centers.append(dc)

    fol_obj = make_foliage_mesh_obj("PineTreeB_Foliage", bm_fol, [mat_fol])

    def pine_b_ao(wp, uv_v):
        nearest_sc = min(subcrown_centers, key=lambda c: (wp - c).length_squared)
        d_vec = wp - nearest_sc
        sub_up_t = max(0.0, min(1.0, (d_vec.z + 0.70) / 1.55))
        sub_rad_t = min(1.0, math.hypot(d_vec.x, d_vec.y) / 1.55)
        glob_h_t = max(0.0, min(1.0, (wp.z - 7.65) / 4.05))
        raw = 0.40 * sub_up_t + 0.22 * glob_h_t + 0.16 * sub_rad_t + 0.22 * uv_v
        return 0.48 + 0.52 * min(1.0, max(0.0, raw))

    bake_analytical_foliage_ao(fol_obj, pine_b_ao, warm_sun_tint=(0.014, 0.012, -0.008))
    transfer_subcrown_normals(
        fol_obj, subcrown_centers,
        global_center=(0.0, 0.0, 9.45),
        sub_weight=0.76, blend=0.80,
    )

    export_botanical_asset(
        solid_objs=[trunk_obj],
        foliage_objs=[fol_obj],
        glb_name="pine_tree_b.glb",
        preview_name="pine_tree_b.png",
        ao_distance=3.6,
        ao_lift=0.50,
        preview_elev=16.0,
    )


# ---------------------------------------------------------------------------
# 5. GRAPEVINE ROW (grapevine_row.glb — 6.0m along X, height 2.15m)
# ---------------------------------------------------------------------------

def build_grapevine_row():
    print("\n--- Building grapevine_row.glb (V6 6.0m Tuscan vineyard row: 3x3 1024px leaves, ovoid berries, wire cirri, gnarled root crowns) ---")
    prepare_botanical_scene()
    rng = random.Random(101)

    mat_post = get_material("oak_dark")
    mat_iron = get_material("wrought_iron")
    mat_bark = get_material("vine_bark")
    mat_stem = get_material("grape_stem")
    mat_purple = get_material("grape_purple")
    mat_green = get_material("grape_green")
    mat_leaf = get_botanical_card_material("grape_leaf_card")
    mat_leaf_warm = get_botanical_card_material("grape_leaf_warm")

    struct_parts = []

    # A. Weathered Split-Oak Vineyard End-Posts (x = +-2.92) & Center Stake (x = 0.0) with crisp vertical oak_dark grain
    bm_posts = bmesh.new()
    uv_posts = bm_posts.loops.layers.uv.verify()
    post_specs = [
        (-2.92, 0.0, 0.132, 0.124, 2.12,  0.022, -0.014),
        ( 0.00, 0.0, 0.102, 0.098, 2.06, -0.010,  0.014),
        ( 2.92, 0.0, 0.132, 0.124, 2.12, -0.020,  0.012),
    ]
    for idx, (px, py, w_p, h_p, h_top, lean_x, lean_y) in enumerate(post_specs):
        pts = []
        steps = 7
        for i in range(steps + 1):
            t = i / steps
            z = -0.80 + t * (h_top + 0.80)
            wob_x = math.sin(t * 4.0 + idx * 1.7) * 0.010 + lean_x * max(0.0, z / h_top)
            wob_y = math.cos(t * 3.5 + idx * 2.1) * 0.008 + lean_y * max(0.0, z / h_top)
            pts.append((px + wob_x, py + wob_y, z))
        add_chamfered_timber_beam_to_bm(
            bm_posts, uv_posts, pts,
            up_hint=(0.0, 1.0, 0.0), width=w_p, height=h_p, chamfer=0.024,
            taper_tails=True, tail_frac=0.08, u_grain_scale=1.90,
            mat_key="oak_dark", plank_seed=idx * 2,
        )
    struct_parts.append(make_mesh_obj("TrellisPosts", bm_posts, mat_post, smooth_angle_deg=42.0))

    # B. 3 Horizontal Taut Galvanized/Wrought-Iron Wires (z = 0.86, 1.38, 1.84m) + Forged Post Collars
    wire_zs = (0.86, 1.38, 1.84)

    def eval_wire_z(wx, wz_base):
        span_phase = abs(((wx + 2.92) % 2.92) / 2.92 - 0.5) * 2.0
        return wz_base - 0.011 * (1.0 - span_phase * span_phase)

    bm_iron = bmesh.new()
    for wz in wire_zs:
        w_pts = []
        for i in range(13):
            t = i / 12.0
            wx = -2.96 + t * 5.92
            w_pts.append((wx, 0.0, eval_wire_z(wx, wz), 0.0070))
        add_organic_tube_to_bm(bm_iron, w_pts, segs=5, cap_start=True, cap_end=True, uv_v_scale=2.2)

        for px, r_col in ((-2.92, 0.078), (0.0, 0.060), (2.92, 0.078)):
            collar = []
            for s in range(7):
                a = 2.0 * math.pi * s / 6
                collar.append((px + math.cos(a) * r_col, math.sin(a) * r_col, wz, 0.0095))
            add_organic_tube_to_bm(bm_iron, collar, segs=4, cap_start=False, cap_end=False)
    struct_parts.append(make_mesh_obj("TrellisWires", bm_iron, mat_iron, smooth_angle_deg=50.0))

    # C. 3 Mature Gnarled Grapevines (x = -1.94, 0.0, +1.94) with Swollen Root Crowns, Flared Root Spurs,
    #    Bilateral Cordons, Arching Shoots & Helical Tendrils (`cirri`) Coiling Directly Around Trellis Wires!
    bm_bark = bmesh.new()
    bm_stems = bmesh.new()
    bm_purple = bmesh.new()
    bm_green = bmesh.new()
    bm_fol = bmesh.new()
    uv_fol = bm_fol.loops.layers.uv.verify()

    vine_xs = [-1.94, 0.00, 1.94]
    shoot_nodes = []
    tendril_tubes = []

    for v_idx, vx in enumerate(vine_xs):
        base_ox = 0.09 if v_idx == 1 else rng.uniform(-0.04, 0.04)
        base_oy = 0.075 if v_idx == 1 else rng.uniform(-0.05, 0.05)

        trunk_pts = []
        t_steps = 12
        for i in range(t_steps + 1):
            t = i / t_steps
            z = -0.80 + t * 1.68
            if v_idx == 1:
                ang = 0.7 + t * 3.9
                rad_wrap = 0.092 * (1.0 - 0.12 * t)
                tx = vx + math.cos(ang) * rad_wrap
                ty = math.sin(ang) * rad_wrap
            else:
                tx = vx + base_ox + math.sin(t * 5.2 + v_idx * 2.1) * 0.084 * max(0.0, (z + 0.2) / 1.1)
                ty = base_oy + math.cos(t * 4.5 + v_idx * 1.3) * 0.072 * max(0.0, (z + 0.2) / 1.1)

            # Swollen gnarled graft-union root crown around z = 0.04..0.22m + organic knot swells
            crown_bump = 0.026 * math.exp(-(((z - 0.11) / 0.11) ** 2))
            if t < 0.24:
                r = 0.090 - t * 0.08 + crown_bump
            elif t > 0.85:
                r = 0.052 + (t - 0.85) * 0.13
            else:
                r = 0.062 - (t - 0.24) * 0.018 + math.sin(t * 15.0 + v_idx) * 0.006 + crown_bump
            trunk_pts.append((tx, ty, z, r))

        add_organic_tube_to_bm(
            bm_bark, trunk_pts, segs=9, cap_start=True, cap_end=True,
            twist_rate=2.7, bark_flute=0.21, flute_freq=4,
            uv_u_scale=0.54, uv_v_scale=2.45, uv_twist=0.24, seed=v_idx * 5.3
        )

        # 4 gnarled ground-hugging root crown spurs gripping the soil at grade (z = +0.12 -> -0.32m)
        crown_cx = vx + (math.cos(1.6) * 0.082 if v_idx == 1 else base_ox)
        crown_cy = (math.sin(1.6) * 0.082 if v_idx == 1 else base_oy)
        for rs_i in range(4):
            r_ang = rs_i * (math.pi * 0.5) + v_idx * 0.7 + rng.uniform(-0.24, 0.24)
            r_len = rng.uniform(0.11, 0.17)
            spur_pts = [
                (crown_cx + math.cos(r_ang) * 0.028, crown_cy + math.sin(r_ang) * 0.028,  0.12, 0.052),
                (crown_cx + math.cos(r_ang + 0.12) * (0.035 + r_len * 0.45), crown_cy + math.sin(r_ang + 0.12) * (0.035 + r_len * 0.45),  0.02, 0.038),
                (crown_cx + math.cos(r_ang - 0.08) * (0.035 + r_len * 0.85), crown_cy + math.sin(r_ang - 0.08) * (0.035 + r_len * 0.85), -0.11, 0.025),
                (crown_cx + math.cos(r_ang) * (0.035 + r_len), crown_cy + math.sin(r_ang) * (0.035 + r_len), -0.32, 0.015),
            ]
            struct_parts.append(add_tube(f"VineRootCrown_{v_idx}_{rs_i}", spur_pts, segs=6, mat=mat_bark, cap=True, smooth_deg=70.0))

        head_pt = Vector(trunk_pts[-1][:3])

        for side in (-1.0, 1.0):
            arm_len = 0.96 if (v_idx == 1 or (v_idx == 0 and side > 0) or (v_idx == 2 and side < 0)) else 0.92
            c_pts = []
            c_steps = 7
            for i in range(c_steps + 1):
                t = i / c_steps
                cx = head_pt.x + side * t * arm_len
                ang = t * 5.2 + v_idx * 1.4 + side * 0.8
                cy = head_pt.y * (1.0 - t) + math.sin(ang) * 0.050
                cz = head_pt.z * (1.0 - t * 0.25) + 0.87 * (t * 0.25) + math.cos(ang) * 0.036
                r = 0.042 * (1.0 - t * 0.54) + math.sin(t * 11.0) * 0.0035
                c_pts.append((cx, cy, cz, r))
            add_organic_tube_to_bm(
                bm_bark, c_pts, segs=7, cap_start=False, cap_end=True,
                twist_rate=2.0, bark_flute=0.14, flute_freq=3,
                uv_u_scale=0.46, uv_v_scale=2.55, uv_twist=0.22, seed=v_idx * 7 + side
            )

            # Helical tendril coiling directly onto the lower cordon wire (z = 0.86m)
            cw_pt = Vector(c_pts[4][:3])
            tendril_tubes.append(build_coiling_tendril_tube(
                f"RowCordonTendril_{v_idx}_{int(side > 0)}",
                shoot_origin=cw_pt,
                host_pt=Vector((cw_pt.x + side * 0.04, 0.0, eval_wire_z(cw_pt.x + side * 0.04, 0.86))),
                host_axis=(side, 0.0, 0.0),
                host_radius=0.0075,
                coil_span=0.11,
                turns=3.8,
                base_r=0.0040,
                tip_r=0.0015,
                mat_stem=mat_stem,
                phase=rng.uniform(0.0, 6.28),
            ))

            # 4 rising & overarching shoots per cordon arm (24 shoots across the 6.0m row!)
            for s_i in range(4):
                u_t = 0.14 + s_i * 0.26 + rng.uniform(-0.03, 0.03)
                idx_f = min(len(c_pts) - 1, int(round(u_t * (len(c_pts) - 1))))
                anchor = Vector(c_pts[idx_f][:3])

                shoot_h = rng.uniform(1.06, 1.28)
                y_bow = (1.0 if ((s_i + v_idx) % 2 == 0) else -1.0) * rng.uniform(0.12, 0.25)
                x_drift = side * rng.uniform(0.06, 0.25) + rng.uniform(-0.10, 0.10)
                s_pts = []
                s_steps = 6
                for k in range(s_steps + 1):
                    st = k / s_steps
                    sx = anchor.x + x_drift * st + math.sin(st * 4.8 + s_i) * 0.055
                    sy = anchor.y + math.sin(st * math.pi * 0.85) * y_bow + (y_bow * 0.55 * st * st)
                    sz = anchor.z + st * shoot_h - (0.12 * max(0.0, st - 0.68) ** 2 * 5.0)
                    sr = 0.0165 * (1.0 - st * 0.65)
                    s_pts.append((sx, sy, sz, sr))
                add_organic_tube_to_bm(
                    bm_bark, s_pts, segs=5, cap_start=False, cap_end=True,
                    uv_u_scale=0.38, uv_v_scale=2.8, uv_twist=0.18
                )
                shoot_nodes.append((s_pts, y_bow))

                # Helical `grape_stem` tendrils (`cirri`, r=0.004..0.0015m) coiling onto mid (1.38m) & top (1.84m) wires!
                if s_i in (0, 2):
                    p_mid_s = Vector(s_pts[3][:3])
                    wx_m = max(-2.82, min(2.82, p_mid_s.x))
                    tendril_tubes.append(build_coiling_tendril_tube(
                        f"RowMidWireTendril_{v_idx}_{int(side > 0)}_{s_i}",
                        shoot_origin=p_mid_s,
                        host_pt=Vector((wx_m, 0.0, eval_wire_z(wx_m, 1.38))),
                        host_axis=(1.0 if (s_i == 0) else -1.0, 0.0, 0.0),
                        host_radius=0.0075,
                        coil_span=0.12,
                        turns=4.0,
                        base_r=0.0040,
                        tip_r=0.0015,
                        mat_stem=mat_stem,
                        phase=rng.uniform(0.0, 6.28),
                    ))
                if s_i in (1, 3):
                    p_top_s = Vector(s_pts[5][:3])
                    wx_t = max(-2.82, min(2.82, p_top_s.x))
                    tendril_tubes.append(build_coiling_tendril_tube(
                        f"RowTopWireTendril_{v_idx}_{int(side > 0)}_{s_i}",
                        shoot_origin=p_top_s,
                        host_pt=Vector((wx_t, 0.0, eval_wire_z(wx_t, 1.84))),
                        host_axis=(side, 0.0, 0.0),
                        host_radius=0.0075,
                        coil_span=0.13,
                        turns=4.2,
                        base_r=0.0038,
                        tip_r=0.0015,
                        mat_stem=mat_stem,
                        phase=rng.uniform(0.0, 6.28),
                    ))
                # Free curling terminal shoot cirrus
                if s_i in (0, 3):
                    t_tip = Vector(s_pts[-1][:3])
                    t_dir = Vector((rng.uniform(-0.7, 0.7), (1.0 if y_bow >= 0 else -1.0) * 0.55, rng.uniform(-0.45, 0.35)))
                    add_helical_tendril_to_bm(
                        bm_stems, t_tip, t_dir,
                        length=rng.uniform(0.15, 0.22),
                        coil_radius=rng.uniform(0.014, 0.020),
                        turns=rng.uniform(3.2, 4.2),
                        base_r=0.0038, tip_r=0.0015,
                        steps=14, segs=5,
                        phase=rng.uniform(0.0, 6.28),
                    )

    struct_parts.extend(tendril_tubes)

    # D. Lush Layered 1024px `grape_leaf_card` & `grape_leaf_warm` Doubly-Curved 3x3 Spray Cards (148 sprays!)
    for s_pts, y_bow in shoot_nodes:
        for l_i in range(4):
            lt = 0.30 + (l_i / 3.0) * 0.68
            p_idx = min(len(s_pts) - 1, int(round(lt * (len(s_pts) - 1))))
            lp = Vector(s_pts[p_idx][:3])
            y_face = (1.0 if (l_i % 2 == 0) else -1.0) if l_i < 3 else (1.0 if y_bow >= 0 else -1.0)

            orig = lp + Vector((
                rng.uniform(-0.08, 0.08),
                y_face * rng.uniform(0.02, 0.08),
                rng.uniform(-0.03, 0.05),
            ))
            for post_x in (-2.92, 0.0, 2.92):
                if abs(orig.x - post_x) < 0.14 and abs(orig.y) < 0.14:
                    orig.y = y_face * 0.16

            dir_v = Vector((
                rng.uniform(-0.65, 0.65),
                y_face * rng.uniform(0.70, 1.15),
                rng.uniform(-0.18, 0.45),
            )).normalized()
            sky_up = Vector((rng.uniform(-0.18, 0.18), y_face * 0.34, 1.0)).normalized()
            up_v = Matrix.Rotation(rng.uniform(-0.38, 0.38), 3, dir_v) @ sky_up

            is_warm = (orig.z > 1.62 and rng.random() < 0.48) or (rng.random() < 0.22)
            c_len = rng.uniform(0.46, 0.60)
            c_wid = c_len * rng.uniform(0.98, 1.14)
            add_grape_leaf_spray(
                bm_fol, uv_fol, orig, dir_v, up_v,
                width=c_wid, length=c_len,
                bend=rng.uniform(0.22, 0.32), cup=rng.uniform(0.15, 0.22),
                twist=rng.uniform(-0.24, 0.24),
                mat_index=(1 if is_warm else 0),
                grid_divs=2,
            )

    # 52 Sunlit overarching crown & side-draping 2x2 curved spray cards
    for i in range(52):
        lx = -2.80 + (i / 51.0) * 5.60 + rng.uniform(-0.08, 0.08)
        y_face = 1.0 if (i % 2 == 0) else -1.0
        ly = y_face * rng.uniform(0.06, 0.20)
        lz = rng.uniform(1.38, 1.98)
        dir_v = Vector((
            rng.uniform(-0.55, 0.55),
            y_face * rng.uniform(0.75, 1.15),
            rng.uniform(-0.26, 0.36),
        )).normalized()
        sky_up = Vector((0.0, y_face * 0.30, 1.0)).normalized()
        up_v = Matrix.Rotation(rng.uniform(-0.36, 0.36), 3, dir_v) @ sky_up
        is_warm = rng.random() < 0.42
        c_len = rng.uniform(0.48, 0.62)
        add_grape_leaf_spray(
            bm_fol, uv_fol, Vector((lx, ly, lz)), dir_v, up_v,
            width=c_len * rng.uniform(0.98, 1.14), length=c_len,
            bend=rng.uniform(0.24, 0.34), cup=rng.uniform(0.15, 0.22),
            twist=rng.uniform(-0.24, 0.24),
            mat_index=(1 if is_warm else 0),
            grid_divs=2,
        )

    # E. 14 Organic Compound Shouldered Ovoid Grape Clusters (10 purple Cabernet + 4 golden-green Muscat)
    cluster_specs = [
        (-2.54,  0.14, 1.18, 1.18, False),
        (-2.18, -0.15, 1.32, 1.15, True),
        (-1.68,  0.16, 1.12, 1.24, False),
        (-1.28, -0.15, 1.26, 1.18, False),
        (-0.88,  0.16, 1.35, 1.16, True),
        (-0.48, -0.15, 1.14, 1.24, False),
        (-0.18,  0.16, 1.28, 1.20, False),
        ( 0.22, -0.16, 1.32, 1.18, False),
        ( 0.56,  0.17, 1.12, 1.26, False),
        ( 0.94, -0.15, 1.26, 1.16, True),
        ( 1.34,  0.16, 1.35, 1.20, False),
        ( 1.72, -0.16, 1.12, 1.24, False),
        ( 2.14,  0.15, 1.28, 1.18, True),
        ( 2.54, -0.15, 1.18, 1.22, False),
    ]
    purple_records = []
    green_records = []
    for cx, cy, cz, sc, is_green in cluster_specs:
        cane_p0 = Vector((cx - 0.09, cy * 0.45, cz + 0.018))
        cane_p1 = Vector((cx, cy, cz))
        cane_p2 = Vector((cx + 0.08, cy * 0.65, cz + 0.012))
        add_organic_tube_to_bm(
            bm_bark, [(*cane_p0, 0.010), (*cane_p1, 0.0085), (*cane_p2, 0.0065)],
            segs=5, cap_start=False, cap_end=True, uv_u_scale=0.35, uv_v_scale=3.0,
        )
        bm_target = bm_green if is_green else bm_purple
        rec_target = green_records if is_green else purple_records
        add_grape_cluster_to_bms(
            bm_target, bm_stems, cane_p1,
            scale=sc,
            peduncle_len=rng.uniform(0.055, 0.082),
            cordon_dir=(1.0, 0.0, 0.0),
            tilt_dir=(rng.uniform(-0.05, 0.05), (0.09 if cy > 0 else -0.09)),
            rng=rng,
            cluster_records=rec_target,
            berry_u_segs=6,
            berry_v_segs=4,
            hillside_lod=True,
        )

    struct_parts.append(make_mesh_obj("VineBark", bm_bark, mat_bark, smooth_angle_deg=72.0))
    struct_parts.append(make_mesh_obj("GrapeStems", bm_stems, mat_stem, smooth_angle_deg=68.0))
    structure_obj = join_objects(struct_parts, "GrapevineRow_Structure")

    grapes_purple_obj = make_mesh_obj("GrapevineRow_GrapesPurple", bm_purple, mat_purple, smooth_angle_deg=180.0)
    grapes_green_obj = make_mesh_obj("GrapevineRow_GrapesGreen", bm_green, mat_green, smooth_angle_deg=180.0)

    fol_obj = make_foliage_mesh_obj("GrapevineRow_Foliage", bm_fol, [mat_leaf, mat_leaf_warm])

    def row_foliage_ao(wp, uv_v):
        y_out = min(1.0, abs(wp.y) / 0.42)
        z_up = max(0.0, min(1.0, (wp.z - 0.95) / 1.15))
        raw = 0.36 * y_out + 0.38 * z_up + 0.26 * uv_v
        return 0.56 + 0.44 * min(1.0, max(0.0, raw))

    bake_analytical_foliage_ao(fol_obj, row_foliage_ao)
    transfer_canopy_normals(fol_obj, (0.0, 0.0, 0.72), blend=0.42)

    def _enhance_row_grapes():
        enhance_grape_crevice_ao(grapes_purple_obj, purple_records)
        enhance_grape_crevice_ao(grapes_green_obj, green_records)

    export_botanical_asset(
        solid_objs=[structure_obj, grapes_purple_obj, grapes_green_obj],
        foliage_objs=[fol_obj],
        glb_name="grapevine_row.glb",
        preview_name="grapevine_row.png",
        ao_distance=1.4,
        ao_lift=0.48,
        preview_elev=15.0,
        uv_scale=1.15,
        post_ao_fn=_enhance_row_grapes,
    )


# ---------------------------------------------------------------------------
# 9. MACRO HERO PERGOLA BAY (pergola_bay.glb — 4.2m bay along X, walk width 3.6m along Y)
#    V6 Macro Photorealism Overhaul (0.5m Inspection Distance in `03_pergola_closeup.png`):
#      - Doubly-curved 3x3 (16-vert, 9-quad) 1024px grape leaf cards (`grape_leaf_card` & `grape_leaf_warm`)
#        with longitudinal -Z gravity droop, midrib V-cupping, asymmetric twist & `transfer_canopy_normals`
#      - Carved `oak_dark` saddle bolster corbels + 5 arched `oak_wood` transverse rafters + carrier beams &
#        purlins with explicit macro-crisp longitudinal woodgrain box UVs & physical 2D end-cap UVs BEFORE join
#      - Forged `wrought_iron` corner U-straps, rafter saddle brackets & hex bolt heads at stone capitals
#      - Lathed Tuscan terracotta amphora pots (`terracotta_pot`) with double-moulded lip rims, twin handles,
#        `oak_dark` humus soil, cascading `ivy_leaf_card` & blooming scarlet `geranium_flower_card` sprigs
#      - Gnarled non-stretched twisted `vine_bark` climbing trunks + coiling `grape_stem` helical tendrils (`cirri`)
#        wrapping around overhead cross-rafters & purlins + branched pedicels & varied ovoid grape berries
# ---------------------------------------------------------------------------

def build_pergola_bay():
    print("\n--- Building pergola_bay.glb (V6 Macro Hero Tuscan limestone, oak, iron, geranium amphora & grapevine pergola) ---")
    prepare_botanical_scene()
    rng = random.Random(202)

    mat_stone = get_material("limestone_warm")
    mat_oak = get_material("oak_wood")
    mat_oak_dark = get_material("oak_dark")
    mat_iron = get_material("wrought_iron")
    mat_glow = get_material("window_warm_glow")
    mat_pot = get_material("terracotta_pot")
    mat_bark = get_material("vine_bark")
    mat_stem = get_material("grape_stem")
    mat_purple = get_material("grape_purple")
    mat_green = get_material("grape_green")
    mat_leaf = get_botanical_card_material("grape_leaf_card")
    mat_leaf_warm = get_botanical_card_material("grape_leaf_warm")
    mat_ivy = get_botanical_card_material("ivy_leaf_card")
    mat_geranium = get_botanical_card_material("geranium_flower_card")

    struct_parts = []
    half_x = 2.10    # 4.20m bay length along X (-2.10 .. +2.10)
    pillar_y = 1.85  # Outer column lines at y = +-1.85m (3.70m centerline span)

    # A. Moulded Tuscan Limestone Column Plinths + Low Weathered Dressed-Stone Garden Curb Borders
    stone_parts = []
    for side in (-1.0, 1.0):
        py = side * pillar_y
        tag = "L" if side < 0 else "R"

        stone_parts.append(add_box(
            f"PillarFound_{tag}", (0.54, 0.54, 1.10),
            loc=(0.0, py, -0.55), mat=mat_stone, bevel=0.012
        ))
        stone_parts.append(add_box(
            f"PlinthSocle_{tag}", (0.54, 0.54, 0.20),
            loc=(0.0, py, 0.10), mat=mat_stone, bevel=0.016
        ))
        stone_parts.append(add_box(
            f"PlinthTable_{tag}", (0.48, 0.48, 0.10),
            loc=(0.0, py, 0.25), mat=mat_stone, bevel=0.022
        ))
        stone_parts.append(add_box(
            f"PlinthDie_{tag}", (0.43, 0.43, 0.16),
            loc=(0.0, py, 0.38), mat=mat_stone, bevel=0.014
        ))

        col_profile = [
            (0.228, 0.46),
            (0.236, 0.49),
            (0.214, 0.52),
            (0.194, 0.55),
            (0.204, 0.58),
            (0.180, 0.63),
            (0.175, 0.74),
            (0.178, 1.38),
            (0.166, 2.06),
            (0.153, 2.58),
            (0.170, 2.63),
            (0.153, 2.68),
            (0.226, 2.83),
            (0.238, 2.88),
        ]
        stone_parts.append(add_lathe(
            f"ColumnShaft_{tag}", col_profile, segs=22,
            loc=(0.0, py, 0.0), mat=mat_stone, smooth_deg=52.0
        ))
        stone_parts.append(add_box(
            f"AbacusLower_{tag}", (0.46, 0.46, 0.05),
            loc=(0.0, py, 2.895), mat=mat_stone, bevel=0.010
        ))
        stone_parts.append(add_box(
            f"AbacusUpper_{tag}", (0.52, 0.52, 0.09),
            loc=(0.0, py, 2.955), mat=mat_stone, bevel=0.015
        ))

        stone_parts.append(add_box(
            f"CurbSkirt_{tag}", (half_x * 2.0, 0.272, 0.465),
            loc=(0.0, py, -0.1175), mat=mat_stone, bevel=0.010
        ))
        curb_spans = [
            (-2.10, -1.48), (-1.48, -0.87), (-0.87, -0.26),
            ( 0.26,  0.87), ( 0.87,  1.48), ( 1.48,  2.10),
        ]
        for cb_i, (x_a, x_b) in enumerate(curb_spans):
            blk_len = (x_b - x_a) - 0.006
            blk_cx = 0.5 * (x_a + x_b)
            z_jit = rng.uniform(-0.0025, 0.0025)
            stone_parts.append(add_box(
                f"CurbCoping_{tag}_{cb_i}",
                (blk_len, 0.288, 0.068),
                loc=(blk_cx, py + rng.uniform(-0.002, 0.002), 0.126 + z_jit),
                mat=mat_stone, bevel=0.012
            ))

    for sp in stone_parts:
        bpy.ops.object.select_all(action="DESELECT")
        sp.select_set(True)
        bpy.context.view_layer.objects.active = sp
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        box_uv_project(sp, scale=1.35)
    struct_parts.extend(stone_parts)

    # B. Explicit Longitudinal-Grain Oak Timbers (`oak_wood` & Carved `oak_dark` Saddle Corbels)
    #    + Forged `wrought_iron` Corner Bolt Tie-Straps at Stone Capitals!
    #    Stone capital top = z 3.000m -> Carved `oak_dark` bolster corbel = z 3.000..3.095m ->
    #    Main longitudinal `oak_wood` carrier beam = z 3.095..3.285m (center z = 3.190m).
    def arch_z(y_val):
        u = min(1.25, abs(y_val) / pillar_y)
        return 3.66 - 0.42 * (u * u)

    bm_corbels = bmesh.new()
    uv_corbels = bm_corbels.loops.layers.uv.verify()

    bm_oak = bmesh.new()
    uv_oak = bm_oak.loops.layers.uv.verify()

    iron_strap_parts = []

    for s_idx, side in enumerate((-1.0, 1.0)):
        py = side * pillar_y
        tag = "L" if side < 0 else "R"

        # 1) Carved `oak_dark` double-cantilevered Tuscan bolster corbel seated on stone abacus (x = -0.62..+0.62)
        corbel_pts = [(-0.62 + (k / 10.0) * 1.24, py, 3.0475) for k in range(11)]
        add_chamfered_timber_beam_to_bm(
            bm_corbels, uv_corbels, corbel_pts,
            up_hint=(0.0, 0.0, 1.0), width=0.232, height=0.095, chamfer=0.011,
            corbel_profile=True, tail_frac=0.30, u_grain_scale=1.95,
            mat_key="oak_dark", plank_seed=s_idx * 2 + 1,
        )

        # 2) Main longitudinal `oak_wood` carrier beam (-2.10 .. +2.10, 9 stations for crisp UVs & smooth AO)
        beam_pts = [(-half_x + (k / 8.0) * (2.0 * half_x), py, 3.190) for k in range(9)]
        add_chamfered_timber_beam_to_bm(
            bm_oak, uv_oak, beam_pts,
            up_hint=(0.0, 0.0, 1.0), width=0.210, height=0.190, chamfer=0.012,
            taper_tails=False, u_grain_scale=1.88,
            mat_key="oak_wood", plank_seed=s_idx * 2,
        )

        # 3) Diagonal chamfered rectangular oak knee-braces supporting the bolster corbel & carrier beam
        for b_i, bx in enumerate((-1.0, 1.0)):
            add_chamfered_timber_beam_to_bm(
                bm_oak, uv_oak,
                [
                    (bx * 0.15, py, 2.40),
                    (bx * 0.42, py, 2.74),
                    (bx * 0.70, py, 3.08),
                ],
                up_hint=(-bx * 0.68, 0.0, 0.73), width=0.106, height=0.116, chamfer=0.010,
                taper_tails=False, u_grain_scale=1.95,
                mat_key="oak_wood", plank_seed=s_idx + b_i + 1,
            )

        # 4) Forged `wrought_iron` Corner Bolt Tie-Straps & Capital Brackets!
        # Twin vertical U-stirrup tie-straps at x = +-0.21 clamping main beam + dark corbel + stone abacus
        for st_i, sx in enumerate((-0.21, 0.21)):
            iron_strap_parts.append(add_box(
                f"IronBeamTop_{tag}_{st_i}", (0.046, 0.232, 0.009),
                loc=(sx, py, 3.289), mat=mat_iron
            ))
            for ch_s in (-1.0, 1.0):
                cy_cheek = py + ch_s * 0.117
                iron_strap_parts.append(add_box(
                    f"IronCheekStrap_{tag}_{st_i}_{int(ch_s > 0)}", (0.046, 0.009, 0.300),
                    loc=(sx, cy_cheek, 3.142), mat=mat_iron
                ))
                iron_strap_parts.append(add_box(
                    f"IronAbacusLug_{tag}_{st_i}_{int(ch_s > 0)}", (0.052, 0.012, 0.072),
                    loc=(sx, py + ch_s * 0.262, 2.958), mat=mat_iron
                ))
                iron_strap_parts.append(add_box(
                    f"IronAbacusStep_{tag}_{st_i}_{int(ch_s > 0)}", (0.046, 0.154, 0.009),
                    loc=(sx, py + ch_s * 0.190, 2.998), mat=mat_iron
                ))
                for b_z, b_y in ((3.205, cy_cheek), (3.048, cy_cheek), (2.958, py + ch_s * 0.264)):
                    iron_strap_parts.append(add_cylinder(
                        f"IronBolt_{tag}_{st_i}_{int(ch_s > 0)}_{int(b_z * 100)}",
                        r_bot=0.015, r_top=0.014, height=0.016, segs=6,
                        loc=(sx, b_y + ch_s * 0.006, b_z),
                        rot=(math.pi * 0.5, 0.0, 0.0), mat=mat_iron, smooth_deg=20.0
                    ))

        iron_strap_parts.append(add_cylinder(
            f"IronCollarBand_{tag}", r_bot=0.166, r_top=0.166, height=0.044, segs=18,
            loc=(0.0, py, 2.40), mat=mat_iron, smooth_deg=45.0
        ))
        for kb_i, bx in enumerate((-1.0, 1.0)):
            iron_strap_parts.append(add_box(
                f"IronBraceToe_{tag}_{kb_i}", (0.042, 0.224, 0.075),
                loc=(bx * 0.70, py, 3.115), mat=mat_iron
            ))
            for ch_s in (-1.0, 1.0):
                iron_strap_parts.append(add_cylinder(
                    f"IronBraceBolt_{tag}_{kb_i}_{int(ch_s > 0)}",
                    r_bot=0.013, r_top=0.012, height=0.015, segs=6,
                    loc=(bx * 0.70, py + ch_s * 0.116, 3.120),
                    rot=(math.pi * 0.5, 0.0, 0.0), mat=mat_iron, smooth_deg=20.0
                ))

    # 5 Arched transverse cross-rafters spanning Y (-2.28 .. +2.28) with sculpted chamfered Tuscan rafter tails!
    rafter_xs = (-1.72, -0.86, 0.0, 0.86, 1.72)
    for r_i, rx in enumerate(rafter_xs):
        n_seg = 18
        rafter_pts = []
        for i in range(n_seg + 1):
            t = i / n_seg
            ry = -2.28 + t * 4.56
            rz = arch_z(ry) + 0.088
            rafter_pts.append((rx, ry, rz))
        add_chamfered_timber_beam_to_bm(
            bm_oak, uv_oak, rafter_pts,
            up_hint=(0.0, 0.0, 1.0), width=0.118, height=0.146, chamfer=0.011,
            taper_tails=True, tail_frac=0.13, u_grain_scale=1.90,
            mat_key="oak_wood", plank_seed=r_i + 2,
        )
        for side in (-1.0, 1.0):
            py = side * pillar_y
            for rx_s in (-1.0, 1.0):
                iron_strap_parts.append(add_box(
                    f"IronRafterTie_{r_i}_{int(side > 0)}_{int(rx_s > 0)}",
                    (0.008, 0.185, 0.115),
                    loc=(rx + rx_s * 0.062, py, 3.290), mat=mat_iron
                ))
                iron_strap_parts.append(add_cylinder(
                    f"IronRafterBolt_{r_i}_{int(side > 0)}_{int(rx_s > 0)}",
                    r_bot=0.012, r_top=0.011, height=0.014, segs=6,
                    loc=(rx + rx_s * 0.068, py, 3.312),
                    rot=(0.0, math.pi * 0.5, 0.0), mat=mat_iron, smooth_deg=20.0
                ))

    # 7 Longitudinal slatted purlins seated cleanly atop the arched cross-rafters
    purlin_ys = (-1.62, -1.08, -0.54, 0.0, 0.54, 1.08, 1.62)
    for p_idx, py in enumerate(purlin_ys):
        pz = arch_z(py) + 0.186
        slope_ang = math.atan2(arch_z(py + 0.05) - arch_z(py - 0.05), 0.10)
        up_purlin = (0.0, -math.sin(slope_ang), math.cos(slope_ang))
        purlin_pts = [(-half_x + (k / 6.0) * (2.0 * half_x), py, pz) for k in range(7)]
        add_chamfered_timber_beam_to_bm(
            bm_oak, uv_oak, purlin_pts,
            up_hint=up_purlin, width=0.076, height=0.058, chamfer=0.007,
            taper_tails=True, tail_frac=0.08, u_grain_scale=1.92,
            mat_key="oak_wood", plank_seed=p_idx,
        )

    # Carved `oak_dark` transverse rafter corbel blocks under overhanging outer purlins at column lines
    struct_parts.append(make_mesh_obj("PergolaOakCorbels", bm_corbels, mat_oak_dark, smooth_angle_deg=38.0))
    struct_parts.append(make_mesh_obj("PergolaOakTimbers", bm_oak, mat_oak, smooth_angle_deg=38.0))

    for io in iron_strap_parts:
        bpy.ops.object.select_all(action="DESELECT")
        io.select_set(True)
        bpy.context.view_layer.objects.active = io
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        box_uv_project(io, scale=2.5)
    struct_parts.extend(iron_strap_parts)

    # C. 2 Lathed Tuscan Terracotta Amphora Pots (`terracotta_pot`) at Column Bases with
    #    Double-Moulded Lip Rim, Twin Loop Handles, `oak_dark` Humus Soil, Cascading `ivy_leaf_card`,
    #    AND Blooming Scarlet `geranium_flower_card` Sprigs!
    planter_locs = [(-0.62, -1.48), (0.64, 1.46)]
    pot_parts = []
    bm_humus = bmesh.new()
    uv_humus = bm_humus.loops.layers.uv.verify()
    planter_fol_objs = []

    amphora_profile = [
        (0.148, -0.09),  # below-grade hillside footing skirt
        (0.156,  0.00),
        (0.176,  0.025), # moulded pedestal foot torus
        (0.158,  0.055),
        (0.214,  0.17),
        (0.254,  0.30),  # classic swelling Impruneta amphora belly
        (0.242,  0.37),
        (0.252,  0.395), # embossed Tuscan shoulder cordon ring
        (0.216,  0.435), # narrowed amphora neck
        (0.204,  0.462),
        (0.252,  0.484), # lower lip collar moulding
        (0.270,  0.506), # thick rolled amphora lip rim
        (0.264,  0.526),
        (0.236,  0.532),
        (0.208,  0.508),
        (0.198,  0.450), # recessed inner amphora mouth wall down to humus soil
    ]
    for p_i, (px, py) in enumerate(planter_locs):
        pot_obj = add_lathe(
            f"TerracottaAmphora_{p_i}", amphora_profile, segs=24,
            loc=(px, py, 0.0), mat=mat_pot, smooth_deg=48.0, cap_bottom=True, cap_top=False
        )
        bpy.ops.object.select_all(action="DESELECT")
        pot_obj.select_set(True)
        bpy.context.view_layer.objects.active = pot_obj
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        box_uv_project(pot_obj, scale=1.45)
        pot_parts.append(pot_obj)

        # Twin sculpted terracotta amphora ear handles arcing from neck to shoulder belly
        h_base_az = 0.35 + p_i * 0.8
        for h_side in (-1.0, 1.0):
            haz = h_base_az + (0.0 if h_side > 0 else math.pi)
            hca, hsa = math.cos(haz), math.sin(haz)
            handle_pts = [
                (px + hca * 0.204, py + hsa * 0.204, 0.468, 0.019),
                (px + hca * 0.292, py + hsa * 0.292, 0.455, 0.017),
                (px + hca * 0.312, py + hsa * 0.312, 0.395, 0.016),
                (px + hca * 0.278, py + hsa * 0.278, 0.332, 0.018),
                (px + hca * 0.242, py + hsa * 0.242, 0.312, 0.021),
            ]
            h_obj = add_tube(f"AmphoraHandle_{p_i}_{int(h_side > 0)}", handle_pts, segs=7, mat=mat_pot, cap=True, smooth_deg=65.0)
            pot_parts.append(h_obj)

        # Mounded `oak_dark` humus soil disc inside amphora mouth (mapped strictly inside 1 dark band -> rich dark humus!)
        soil_segs = 16
        v_center = bm_humus.verts.new((px, py, 0.494))
        ring_mid = []
        ring_outer = []
        for s in range(soil_segs):
            a = 2.0 * math.pi * s / soil_segs
            rad_j = 1.0 + 0.03 * math.sin(a * 5.0 + p_i)
            ring_mid.append(bm_humus.verts.new((px + math.cos(a) * 0.11 * rad_j, py + math.sin(a) * 0.11 * rad_j, 0.486)))
            ring_outer.append(bm_humus.verts.new((px + math.cos(a) * 0.202, py + math.sin(a) * 0.202, 0.466)))
        # Keep V inside single dark band [0.035..0.155] of `oak_dark` so no plank seam crosses the humus mound
        for s in range(soil_segs):
            ns = (s + 1) % soil_segs
            f1 = bm_humus.faces.new((v_center, ring_mid[s], ring_mid[ns]))
            f1.smooth = True
            f1.loops[0][uv_humus].uv = (0.5, 0.095)
            f1.loops[1][uv_humus].uv = (0.5 + 0.22 * math.cos(2.0 * math.pi * s / soil_segs), 0.095 + 0.045 * math.sin(2.0 * math.pi * s / soil_segs))
            f1.loops[2][uv_humus].uv = (0.5 + 0.22 * math.cos(2.0 * math.pi * ns / soil_segs), 0.095 + 0.045 * math.sin(2.0 * math.pi * ns / soil_segs))

            f2 = bm_humus.faces.new((ring_mid[s], ring_outer[s], ring_outer[ns], ring_mid[ns]))
            f2.smooth = True
            f2.loops[0][uv_humus].uv = (0.5 + 0.22 * math.cos(2.0 * math.pi * s / soil_segs), 0.095 + 0.045 * math.sin(2.0 * math.pi * s / soil_segs))
            f2.loops[1][uv_humus].uv = (0.5 + 0.38 * math.cos(2.0 * math.pi * s / soil_segs), 0.095 + 0.055 * math.sin(2.0 * math.pi * s / soil_segs))
            f2.loops[2][uv_humus].uv = (0.5 + 0.38 * math.cos(2.0 * math.pi * ns / soil_segs), 0.095 + 0.055 * math.sin(2.0 * math.pi * ns / soil_segs))
            f2.loops[3][uv_humus].uv = (0.5 + 0.22 * math.cos(2.0 * math.pi * ns / soil_segs), 0.095 + 0.045 * math.sin(2.0 * math.pi * ns / soil_segs))

    struct_parts.extend(pot_parts)
    struct_parts.append(make_mesh_obj("AmphoraHumusSoil", bm_humus, mat_oak_dark, smooth_angle_deg=60.0))

    # D. Central Hanging Forged-Iron Lantern at (0, 0, 2.80) with `window_warm_glow` Core
    bm_iron = bmesh.new()
    add_organic_tube_to_bm(
        bm_iron,
        [(0.0, -0.56, arch_z(-0.56) + 0.02, 0.011), (0.0, 0.0, 3.46, 0.013), (0.0, 0.56, arch_z(0.56) + 0.02, 0.011)],
        segs=5, cap_start=True, cap_end=True, uv_v_scale=2.0
    )
    for l_i in range(6):
        lz = 3.43 - l_i * 0.056
        rot_z = 0.0 if (l_i % 2 == 0) else math.pi * 0.5
        link_pts = []
        for s in range(7):
            a = 2.0 * math.pi * s / 6
            lx = math.cos(a) * 0.016
            cz = lz + math.sin(a) * 0.032
            link_pts.append((0.0, lx, cz, 0.005) if rot_z > 0.1 else (lx, 0.0, cz, 0.005))
        add_organic_tube_to_bm(bm_iron, link_pts, segs=4, cap_start=False, cap_end=False)

    lan_z = 2.80
    lan_bot_z = lan_z - 0.145
    lan_top_z = lan_z + 0.145
    lan_r_bot = 0.098
    lan_r_top = 0.132

    for rz, rad, thick in ((lan_bot_z, lan_r_bot, 0.012), (lan_top_z, lan_r_top, 0.014)):
        rim = [(math.cos(2.0 * math.pi * s / 6) * rad, math.sin(2.0 * math.pi * s / 6) * rad, rz, thick) for s in range(7)]
        add_organic_tube_to_bm(bm_iron, rim, segs=4, cap_start=False, cap_end=False)

    for s in range(6):
        a = 2.0 * math.pi * s / 6
        ca, sa = math.cos(a), math.sin(a)
        add_organic_tube_to_bm(
            bm_iron,
            [(ca * lan_r_bot, sa * lan_r_bot, lan_bot_z, 0.008), (ca * lan_r_top, sa * lan_r_top, lan_top_z, 0.009)],
            segs=4, cap_start=True, cap_end=True,
        )

    struct_parts.append(make_mesh_obj("LanternIronCage", bm_iron, mat_iron, smooth_angle_deg=45.0))
    lan_cap = add_lathe(
        "LanternCap",
        [
            (0.160, lan_top_z - 0.005),
            (0.138, lan_top_z + 0.032),
            (0.072, lan_top_z + 0.088),
            (0.028, lan_top_z + 0.132),
            (0.0,   lan_top_z + 0.168),
        ],
        segs=6, loc=(0.0, 0.0, 0.0), mat=mat_iron, smooth_deg=25.0
    )
    lan_base = add_lathe(
        "LanternBase",
        [(0.0, lan_bot_z - 0.095), (0.024, lan_bot_z - 0.045), (0.098, lan_bot_z)],
        segs=6, loc=(0.0, 0.0, 0.0), mat=mat_iron, smooth_deg=35.0
    )
    lan_glass = add_cylinder(
        "LanternGlowGlass", r_bot=lan_r_bot * 0.85, r_top=lan_r_top * 0.85, height=0.275,
        segs=6, loc=(0.0, 0.0, lan_z), mat=mat_glow, smooth_deg=20.0
    )
    for lo in (lan_cap, lan_base, lan_glass):
        bpy.ops.object.select_all(action="DESELECT")
        lo.select_set(True)
        bpy.context.view_layer.objects.active = lo
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    box_uv_project(lan_cap, scale=2.0)
    box_uv_project(lan_base, scale=2.0)
    bm_lg = bmesh.new()
    bm_lg.from_mesh(lan_glass.data)
    uv_lg = bm_lg.loops.layers.uv.verify()
    for f in bm_lg.faces:
        if abs(f.normal.z) > 0.7:
            for lp in f.loops:
                lp[uv_lg].uv = (0.25, 0.25)
        else:
            for lp in f.loops:
                ang_u = (math.atan2(lp.vert.co.y, lp.vert.co.x) / (2.0 * math.pi)) % 1.0
                zv = max(0.12, min(0.88, (lp.vert.co.z - (lan_z - 0.14)) / 0.28 * 0.76 + 0.12))
                lp[uv_lg].uv = (0.12 + ang_u * 0.76, zv)
    bm_lg.to_mesh(lan_glass.data)
    bm_lg.free()
    struct_parts.extend([lan_cap, lan_base, lan_glass])

    # E. Ancient Gnarled Grapevines Climbing Columns (Non-Stretched Twisted Bark UVs!),
    #    Coiling `grape_stem` Helical Tendrils (`cirri`), Amphora Ivy & Scarlet Geranium Bouquets,
    #    & 3x3 Doubly-Curved 1024px Grape-Leaf Canopy
    bm_bark = bmesh.new()
    bm_stems = bmesh.new()
    bm_purple = bmesh.new()
    bm_green = bmesh.new()
    bm_fol = bmesh.new()
    uv_fol = bm_fol.loops.layers.uv.verify()

    golden_ang = 2.39996323
    tendril_tubes = []

    # E1. Amphora Planter Botanical Bouquets: Cascading `ivy_leaf_card` (mat 0) + Blooming Scarlet `geranium_flower_card` (mat 1)
    for p_i, (px, py) in enumerate(planter_locs):
        bm_pfol = bmesh.new()
        uv_pfol = bm_pfol.loops.layers.uv.verify()

        # 4 woody trailing ivy runners spilling over the moulded amphora lip rim
        for tr_k in range(4):
            tr_az = p_i * 1.9 + tr_k * 1.57 + 0.35
            ca, sa = math.cos(tr_az), math.sin(tr_az)
            add_organic_tube_to_bm(
                bm_bark,
                [
                    (px + ca * 0.08, py + sa * 0.08, 0.48, 0.014),
                    (px + ca * 0.24, py + sa * 0.24, 0.54, 0.010),
                    (px + ca * 0.31, py + sa * 0.31, 0.38, 0.007),
                    (px + ca * 0.33, py + sa * 0.33, 0.20, 0.004),
                ],
                segs=5, cap_start=False, cap_end=True, uv_u_scale=0.36, uv_v_scale=2.6, uv_twist=0.22,
            )

        # 8 Cascading 3x3 `ivy_leaf_card` trails (mat_index=0) draping over the moulded amphora lip rim
        for ik in range(8):
            az = ik * (2.0 * math.pi / 8.0) + p_i * 0.65 + rng.uniform(-0.18, 0.18)
            ca, sa = math.cos(az), math.sin(az)
            orig = Vector((px + ca * 0.22, py + sa * 0.22, 0.515 + rng.uniform(-0.012, 0.015)))
            pitch = math.radians(rng.uniform(-48.0, -18.0))
            dir_v = Vector((ca * math.cos(pitch), sa * math.cos(pitch), math.sin(pitch))).normalized()
            up_v = Vector((ca * 0.55, sa * 0.55, 0.84)).normalized()
            up_v = Matrix.Rotation(rng.uniform(-0.28, 0.28), 3, dir_v) @ up_v
            c_len = rng.uniform(0.34, 0.46)
            add_grape_leaf_spray(
                bm_pfol, uv_pfol, orig, dir_v, up_v,
                width=c_len * 0.96, length=c_len,
                bend=rng.uniform(0.30, 0.44), cup=0.16,
                twist=rng.uniform(-0.20, 0.20), mat_index=0,
            )

        # 12 Blooming Scarlet 3x3 `geranium_flower_card` sprigs (mat_index=1) forming a lush Pelargonium dome!
        for gk in range(12):
            az = gk * golden_ang + p_i * 1.15
            ca, sa = math.cos(az), math.sin(az)
            rad_off = 0.035 + 0.115 * ((gk % 4) / 3.0)
            orig = Vector((px + ca * rad_off, py + sa * rad_off, 0.488 + 0.016 * (gk % 3)))
            pitch = math.radians(rng.uniform(24.0, 62.0) - 10.0 * (rad_off / 0.15))
            dir_v = Vector((ca * math.cos(pitch), sa * math.cos(pitch), math.sin(pitch))).normalized()
            up_v = Vector((ca * 0.35, sa * 0.35, 0.94)).normalized()
            up_v = Matrix.Rotation(rng.uniform(-0.30, 0.30), 3, dir_v) @ up_v
            c_len = rng.uniform(0.36, 0.48)
            add_grape_leaf_spray(
                bm_pfol, uv_pfol, orig, dir_v, up_v,
                width=c_len * rng.uniform(0.94, 1.08), length=c_len,
                bend=rng.uniform(0.14, 0.24), cup=0.16,
                twist=rng.uniform(-0.18, 0.18), mat_index=1,
            )

        pfol_obj = make_foliage_mesh_obj(f"PergolaAmphoraFoliage_{p_i}", bm_pfol, [mat_ivy, mat_geranium])
        pot_c = Vector((px, py, 0.46))

        def _make_pot_ao(pc):
            def _eval(wp, uv_v):
                r_t = min(1.0, (wp - pc).length / 0.44)
                z_t = max(0.0, min(1.0, (wp.z - 0.18) / 0.62))
                return 0.60 + 0.40 * min(1.0, 0.38 * r_t + 0.30 * z_t + 0.32 * uv_v)
            return _eval

        bake_analytical_foliage_ao(pfol_obj, _make_pot_ao(pot_c), warm_sun_tint=(0.025, 0.012, -0.012))
        transfer_canopy_normals(pfol_obj, (px, py, 0.32), blend=0.56)
        planter_fol_objs.append(pfol_obj)

    # E2. Gnarled Twist-Bark Climbing Vines Wrapping Columns + Coiling Rafter Tendrils (`cirri`)
    fruiting_nodes = []

    for side_idx, side in enumerate((-1.0, 1.0)):
        py = side * pillar_y
        t_pts = []
        steps = 18
        start_ang = 0.6 if side > 0 else 3.7
        for i in range(steps + 1):
            t = i / steps
            z = -1.10 + t * 4.28
            # Non-uniform organic twist pitch + radial knot/burl swells up the limestone column
            ang = start_ang + side * (t * 4.8 + 0.22 * math.sin(t * 7.5 + side_idx))
            if z < 0.52:
                orbit = 0.320 + 0.015 * math.sin(t * 13.0)
            elif z > 2.62:
                orbit = 0.272 + (z - 2.62) * 0.15
            else:
                orbit = 0.228 + math.sin(t * 11.0 + side_idx) * 0.016
            vx = math.cos(ang) * orbit
            vy = py + math.sin(ang) * orbit
            knot_swell = 0.008 * math.sin(t * 19.0 + side_idx * 1.7) + 0.005 * math.cos(t * 31.0)
            vr = 0.078 * (1.0 - t * 0.38) + knot_swell
            t_pts.append((vx, vy, z, max(0.032, vr)))
        add_organic_tube_to_bm(
            bm_bark, t_pts, segs=10, cap_start=True, cap_end=True,
            twist_rate=2.8, bark_flute=0.22, flute_freq=4,
            uv_u_scale=0.56, uv_v_scale=2.55, uv_twist=0.26, seed=side_idx * 4.2
        )

        # Companion braided gnarled vine runner spiraling up column
        sub_pts = []
        for i in range(13):
            t = i / 12.0
            z = -0.60 + t * 3.72
            ang = start_ang + 1.85 + side * (t * 4.5 + 0.18 * math.cos(t * 8.0))
            orbit = 0.316 if z < 0.52 else (0.236 + 0.012 * math.cos(t * 9.0) if z < 2.62 else 0.285 + (z - 2.62) * 0.13)
            vr_s = 0.044 * (1.0 - t * 0.44) + 0.004 * math.sin(t * 17.0)
            sub_pts.append((math.cos(ang) * orbit, py + math.sin(ang) * orbit, z, max(0.018, vr_s)))
        add_organic_tube_to_bm(
            bm_bark, sub_pts, segs=7, cap_start=True, cap_end=True,
            twist_rate=2.9, bark_flute=0.16, flute_freq=3,
            uv_u_scale=0.42, uv_v_scale=2.70, uv_twist=-0.24, seed=side_idx + 9.0
        )

        # 10 Clinging cascading 3x3 grape-leaf spray cards per column hugging the climbing vine
        for c_i in range(10):
            ct = 0.32 + (c_i / 9.0) * 0.60
            p_i = min(len(t_pts) - 1, int(round(ct * (len(t_pts) - 1))))
            cp = Vector(t_pts[p_i][:3])
            radial_out = Vector((cp.x, cp.y - py, 0.0)).normalized()
            tang_dir = Vector((-radial_out.y, radial_out.x, 0.0)) * (1.0 if (c_i % 2 == 0) else -1.0)
            orig = cp + radial_out * 0.035
            dir_v = (radial_out * 0.55 + tang_dir * 0.65 + Vector((0.0, 0.0, rng.uniform(-0.26, 0.24)))).normalized()
            # Keep upward component strong so `common.transfer_canopy_normals` blends smoothly everywhere
            up_v = (radial_out * 0.38 + Vector((0.0, 0.0, 0.92))).normalized()
            c_len = rng.uniform(0.46, 0.58)
            add_grape_leaf_spray(
                bm_fol, uv_fol, orig, dir_v, up_v,
                width=c_len * 1.05, length=c_len,
                bend=rng.uniform(0.24, 0.34), cup=rng.uniform(0.15, 0.21),
                twist=rng.uniform(-0.22, 0.22),
                mat_index=(1 if c_i % 3 == 0 else 0),
            )

        crown_origin = Vector(t_pts[-1][:3])

        # Longitudinal beam cordons + graceful draped eave fruiting festoons (z ~ 2.74 .. 3.08m along beam sides!)
        for x_dir in (-1.0, 1.0):
            b_pts = []
            for i in range(9):
                t = i / 8.0
                bx = crown_origin.x * (1.0 - t) + (x_dir * 2.06) * t
                by = py + math.sin(t * 5.0 + side_idx) * 0.13 - side * 0.08 * t
                bz = 3.29 + math.cos(t * 4.5) * 0.046
                b_pts.append((bx, by, bz, 0.042 * (1.0 - t * 0.45) + 0.003 * math.sin(t * 13.0)))
            add_organic_tube_to_bm(
                bm_bark, b_pts, segs=7, cap_start=False, cap_end=True,
                twist_rate=2.1, bark_flute=0.14,
                uv_u_scale=0.45, uv_v_scale=2.60, uv_twist=0.22, seed=side_idx * 3 + x_dir
            )

            # Draped lateral fruiting cane festooning naturally under the knee-brace/beam eave
            f_pts = []
            for i in range(9):
                ft = i / 8.0
                fx = (x_dir * 0.24) * (1.0 - ft) + (x_dir * 1.96) * ft
                fy = py - side * (0.14 + 0.16 * math.sin(ft * math.pi))
                fz = 2.75 + 0.32 * ft - 0.13 * math.sin(ft * math.pi)
                fr = 0.024 * (1.0 - 0.38 * ft)
                f_pts.append((fx, fy, fz, fr))
            add_organic_tube_to_bm(
                bm_bark, f_pts, segs=6, cap_start=False, cap_end=True,
                twist_rate=2.2, bark_flute=0.12,
                uv_u_scale=0.38, uv_v_scale=2.80, uv_twist=0.20, seed=side_idx * 7 + x_dir * 2
            )
            for idx_n in (3, 6):
                p_n = Vector(f_pts[idx_n][:3])
                t_n = (Vector(f_pts[idx_n + 1][:3]) - Vector(f_pts[idx_n - 1][:3])).normalized()
                fruiting_nodes.append((p_n - Vector((0, 0, f_pts[idx_n][3] * 0.65)), t_n, True))

            # Coiling `grape_stem` helical tendrils (`cirri`, r = 0.004..0.0015m) wrapping outer purlin & cross-rafters!
            for r_coil_x in (x_dir * 0.86, x_dir * 1.72):
                ry_coil = py - side * 0.26
                rz_coil = arch_z(ry_coil) + 0.088
                shoot_near = Vector((r_coil_x - x_dir * 0.08, py - side * 0.18, 3.18))
                tendril_tubes.append(build_coiling_tendril_tube(
                    f"PergolaRafterTendril_{side_idx}_{int(x_dir > 0)}_{int(abs(r_coil_x) * 100)}",
                    shoot_origin=shoot_near,
                    host_pt=Vector((r_coil_x, ry_coil, rz_coil)),
                    host_axis=(0.0, -side, 0.18),
                    host_radius=0.072,
                    coil_span=0.18,
                    turns=3.5,
                    base_r=0.0040,
                    tip_r=0.0015,
                    mat_stem=mat_stem,
                    phase=rng.uniform(0.0, 6.28),
                ))

        # 4 Arching overhead cordons per side sweeping across the pergola purlins & under-rafter catenary canes
        for r_idx, tx_end in enumerate((-1.66, -0.58, 0.58, 1.66)):
            r_pts = []
            for i in range(9):
                t = i / 8.0
                rx = crown_origin.x * (1.0 - t) + tx_end * t + math.sin(t * 5.2 + r_idx) * 0.15
                ry = py * (1.0 - t) + (-side * 0.72) * t
                sag_under = -0.09 * math.sin(t * math.pi) if (r_idx in (0, 2)) else 0.05
                rz = arch_z(ry) + sag_under + math.sin(t * 6.5 + r_idx) * 0.030
                rr = 0.034 * (1.0 - t * 0.55)
                r_pts.append((rx, ry, rz, rr))
            add_organic_tube_to_bm(
                bm_bark, r_pts, segs=6, cap_start=False, cap_end=True,
                twist_rate=2.1, bark_flute=0.12,
                uv_u_scale=0.40, uv_v_scale=2.70, uv_twist=0.22, seed=r_idx * 5.1 + side_idx
            )

            cand_indices = (3, 6) if (r_idx in (0, 3)) else ((5,) if r_idx == 1 else (4,))
            for cand_idx in cand_indices:
                p_cand = Vector(r_pts[cand_idx][:3])
                if math.hypot(p_cand.x, p_cand.y) > 0.54:
                    t_cand = (Vector(r_pts[cand_idx + 1][:3]) - Vector(r_pts[cand_idx - 1][:3])).normalized()
                    fruiting_nodes.append((p_cand - Vector((0, 0, r_pts[cand_idx][3] * 0.65)), t_cand, False))

            # Coiling `grape_stem` helical tendrils wrapping around the overhead slatted purlins & cross-rafters!
            for tk in (2, 5, 7):
                tp = Vector(r_pts[tk][:3])
                nearest_py = min(purlin_ys, key=lambda py_c: abs(py_c - tp.y))
                pz_host = arch_z(nearest_py) + 0.186
                if tk in (2, 5):
                    tendril_tubes.append(build_coiling_tendril_tube(
                        f"PergolaPurlinTendril_{side_idx}_{r_idx}_{tk}",
                        shoot_origin=tp,
                        host_pt=Vector((tp.x, nearest_py, pz_host)),
                        host_axis=(1.0 if (r_idx % 2 == 0) else -1.0, 0.0, 0.0),
                        host_radius=0.042,
                        coil_span=0.15,
                        turns=3.8,
                        base_r=0.0040,
                        tip_r=0.0015,
                        mat_stem=mat_stem,
                        phase=rng.uniform(0.0, 6.28),
                    ))
                else:
                    td = Vector((rng.uniform(-0.65, 0.65), rng.uniform(-0.65, 0.65), rng.uniform(-0.80, -0.15)))
                    add_helical_tendril_to_bm(
                        bm_stems, tp, td,
                        length=rng.uniform(0.16, 0.24),
                        coil_radius=rng.uniform(0.015, 0.022),
                        turns=rng.uniform(3.4, 4.4),
                        base_r=0.0040, tip_r=0.0015,
                        steps=15, segs=5,
                        phase=rng.uniform(0.0, 6.28),
                    )

    struct_parts.extend(tendril_tubes)

    # F. Lush Sun-Dappled Overhead Vaulted Canopy (130 Doubly-Curved 3x3 1024px Spray Cards)
    placed_overhead = 0
    attempt = 0
    while placed_overhead < 130 and attempt < 320:
        attempt += 1
        gx = (attempt % 13) / 12.0 * 3.88 - 1.94
        gy = ((attempt // 13) % 11) / 10.0 * 3.92 - 1.96
        lx = max(-2.05, min(2.05, gx + rng.uniform(-0.22, 0.22)))
        ly = max(-2.08, min(2.08, gy + rng.uniform(-0.22, 0.22)))
        if math.hypot(lx, ly) < 0.36:
            continue

        is_eave = abs(ly) > 1.58
        lz = arch_z(ly) + rng.uniform(0.04, 0.22)
        orig = Vector((lx, ly, lz))

        if is_eave:
            out_y = 1.0 if ly > 0 else -1.0
            dir_v = Vector((rng.uniform(-0.55, 0.55), out_y * rng.uniform(0.75, 1.15), rng.uniform(-0.52, -0.08))).normalized()
            sky_up = Vector((0.0, out_y * 0.35, 1.0)).normalized()
        else:
            ang = placed_overhead * golden_ang + rng.uniform(-0.35, 0.35)
            dir_v = Vector((math.cos(ang), math.sin(ang), rng.uniform(-0.22, 0.26))).normalized()
            sky_up = Vector((rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18), 1.0)).normalized()

        up_v = Matrix.Rotation(rng.uniform(-0.32, 0.32), 3, dir_v) @ sky_up
        is_warm = (lz > 3.55 and rng.random() < 0.46) or (rng.random() < 0.22)
        c_len = rng.uniform(0.56, 0.74)
        c_wid = c_len * rng.uniform(0.98, 1.15)
        add_grape_leaf_spray(
            bm_fol, uv_fol, orig, dir_v, up_v,
            width=c_wid, length=c_len,
            bend=rng.uniform(0.24, 0.36), cup=rng.uniform(0.15, 0.22),
            twist=rng.uniform(-0.24, 0.24),
            mat_index=(1 if is_warm else 0),
        )
        placed_overhead += 1

    # G. 16 Hero Organic Compound Shouldered Ovoid Grape Clusters (10 Cabernet purple + 6 golden Muscat green)
    #    with Branched Secondary Rachis & Pedicel Twigs, 3x3 Umbrella Grape-Leaf Sprays & Helical Cirri!
    purple_records = []
    green_records = []

    for c_idx, (att_pos, cord_tang, is_eave_low) in enumerate(fruiting_nodes):
        is_green = (c_idx % 3 == 1)
        sc = rng.uniform(1.24, 1.38) if is_eave_low else rng.uniform(1.28, 1.42)
        ped_l = rng.uniform(0.054, 0.086)

        bm_target = bm_green if is_green else bm_purple
        rec_target = green_records if is_green else purple_records
        add_grape_cluster_to_bms(
            bm_target, bm_stems, att_pos,
            scale=sc,
            peduncle_len=ped_l,
            cordon_dir=cord_tang,
            tilt_dir=(rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06)),
            rng=rng,
            cluster_records=rec_target,
        )

        # 3 Overhead Umbrella 3x3 Grape-Leaf Sprays seated just ABOVE the cordon node
        base_az = rng.uniform(0.0, 6.28)
        for lf_k in range(3):
            l_az = base_az + lf_k * 2.09 + rng.uniform(-0.25, 0.25)
            lca, lsa = math.cos(l_az), math.sin(l_az)
            leaf_orig = att_pos + Vector((lca * 0.04, lsa * 0.04, rng.uniform(0.055, 0.105)))
            l_pitch = math.radians(rng.uniform(-14.0, 8.0))
            dir_v = Vector((lca * math.cos(l_pitch), lsa * math.cos(l_pitch), math.sin(l_pitch))).normalized()
            sky_up = Vector((lca * 0.26, lsa * 0.26, 0.96)).normalized()
            up_v = Matrix.Rotation(rng.uniform(-0.26, 0.26), 3, dir_v) @ sky_up
            c_len = rng.uniform(0.40, 0.52)
            add_grape_leaf_spray(
                bm_fol, uv_fol, leaf_orig, dir_v, up_v,
                width=c_len * rng.uniform(0.98, 1.12), length=c_len,
                bend=rng.uniform(0.22, 0.32), cup=rng.uniform(0.15, 0.22),
                twist=rng.uniform(-0.22, 0.22),
                mat_index=(1 if (c_idx + lf_k) % 4 == 0 else 0),
            )

        # Delicate curling woody-green vine tendril (`cirrus`, r = 0.004..0.0015m) beside every grape bunch!
        t_off = cord_tang * rng.choice([-0.055, 0.055]) + Vector((0, 0, 0.012))
        t_dir = Vector((rng.uniform(-0.65, 0.65), rng.uniform(-0.65, 0.65), rng.uniform(-0.85, -0.20)))
        add_helical_tendril_to_bm(
            bm_stems, att_pos + t_off, t_dir,
            length=rng.uniform(0.15, 0.22),
            coil_radius=rng.uniform(0.014, 0.020),
            turns=rng.uniform(3.4, 4.4),
            base_r=0.0040, tip_r=0.0015,
            steps=15, segs=5,
            phase=rng.uniform(0.0, 6.28),
        )

    struct_parts.append(make_mesh_obj("PergolaVines", bm_bark, mat_bark, smooth_angle_deg=72.0))
    struct_parts.append(make_mesh_obj("PergolaGrapeStems", bm_stems, mat_stem, smooth_angle_deg=68.0))
    structure_obj = join_objects(struct_parts, "PergolaBay_Structure")

    grapes_purple_obj = make_mesh_obj("PergolaBay_GrapesPurple", bm_purple, mat_purple, smooth_angle_deg=180.0)
    grapes_green_obj = make_mesh_obj("PergolaBay_GrapesGreen", bm_green, mat_green, smooth_angle_deg=180.0)

    fol_obj = make_foliage_mesh_obj("PergolaBay_Foliage", bm_fol, [mat_leaf, mat_leaf_warm])

    def pergola_foliage_ao(wp, uv_v):
        if wp.z < 2.52:
            col_t = max(0.0, min(1.0, (wp.z - 0.6) / 1.90))
            return 0.62 + 0.38 * (0.52 * col_t + 0.48 * uv_v)
        vault_top = arch_z(wp.y)
        h_t = max(0.0, min(1.0, (wp.z - (vault_top - 0.52)) / 0.74))
        raw = 0.56 * h_t + 0.44 * uv_v
        return 0.56 + 0.44 * min(1.0, max(0.0, raw))

    bake_analytical_foliage_ao(fol_obj, pergola_foliage_ao)
    transfer_canopy_normals(fol_obj, (0.0, 0.0, 0.85), blend=0.42)

    def _enhance_pergola_grapes():
        enhance_grape_crevice_ao(grapes_purple_obj, purple_records)
        enhance_grape_crevice_ao(grapes_green_obj, green_records)

    export_botanical_asset(
        solid_objs=[structure_obj, grapes_purple_obj, grapes_green_obj],
        foliage_objs=[fol_obj, *planter_fol_objs],
        glb_name="pergola_bay.glb",
        preview_name="pergola_bay.png",
        ao_distance=2.2,
        ao_lift=0.50,
        preview_elev=15.0,
        uv_scale=1.0,
        post_ao_fn=_enhance_pergola_grapes,
    )


# ---------------------------------------------------------------------------
# Main Entrypoint — All 9 V4 Photorealistic Botanical & Vineyard GLB Assets
# ---------------------------------------------------------------------------

FLORA_BUILDERS = {
    "cypress_a": build_cypress_a,
    "cypress_b": build_cypress_b,
    "olive_tree": build_olive_tree,
    "olive_tree_b": build_olive_tree_b,
    "olive_tree_c": build_olive_tree_c,
    "pine_tree": build_pine_tree,
    "pine_tree_b": build_pine_tree_b,
    "grapevine_row": build_grapevine_row,
    "pergola_bay": build_pergola_bay,
}


def main():
    targets = list(FLORA_BUILDERS.keys())
    if "--" in sys.argv:
        idx = sys.argv.index("--")
        req = [a.strip().lower() for a in sys.argv[idx + 1:] if a.strip()]
        if req:
            targets = [t for t in req if t in FLORA_BUILDERS]

    for name in targets:
        FLORA_BUILDERS[name]()

    print(f"\n=== Generated {len(targets)} Photorealistic Arcadia Valley Vineyard & Flora assets successfully! ===")


if __name__ == "__main__":
    main()
