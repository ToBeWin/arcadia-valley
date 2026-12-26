"""
Photorealistic Blender 5.2 LTS PBR Material & Botanical Alpha-Cutout Foundry
for Arcadia Valley.
Generates high-resolution seamless architectural masonry, weathered terracotta,
fissured bark, antique leaded cathedral glass, waxy pruina grape skins, and
botanical alpha-cutout leaf/branchlet sprays (grape, cypress, olive, stone pine),
plus Cycles Metal GPU vertex-AO baking and GLB export with AUTO alpha preservation.
"""

import math
import os
import tempfile
import bpy
import bmesh
import numpy as np
from mathutils import Vector

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "public", "models")
PREVIEW_DIR = os.path.join(PROJECT_ROOT, "scripts", "blender", "previews")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = (d.type == "METAL")
    scene.cycles.device = "GPU"
    scene.cycles.use_denoising = True
    scene.cycles.samples = 24
    scene.cycles.transparent_max_bounces = 32
    scene.view_settings.view_transform = "AgX"


# ---------------------------------------------------------------------------
# Seamless Multi-Octave Procedural Noise & Normal Synthesis
# ---------------------------------------------------------------------------

def _tile_noise(size, freq, seed=0):
    rng = np.random.default_rng(seed)
    f_clamped = max(2, min(int(freq), size))
    grid = rng.random((f_clamped, f_clamped), dtype=np.float32)
    y = np.linspace(0, f_clamped, size, endpoint=False, dtype=np.float32)
    x = np.linspace(0, f_clamped, size, endpoint=False, dtype=np.float32)
    ix = np.floor(x).astype(np.int32) % f_clamped
    iy = np.floor(y).astype(np.int32) % f_clamped
    fx = x - np.floor(x)
    fy = y - np.floor(y)
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    ix1 = (ix + 1) % f_clamped
    iy1 = (iy + 1) % f_clamped

    v00 = grid[np.ix_(iy, ix)]
    v10 = grid[np.ix_(iy, ix1)]
    v01 = grid[np.ix_(iy1, ix)]
    v11 = grid[np.ix_(iy1, ix1)]
    top = v00 * (1.0 - ux[None, :]) + v10 * ux[None, :]
    bot = v01 * (1.0 - ux[None, :]) + v11 * ux[None, :]
    return top * (1.0 - uy[:, None]) + bot * uy[:, None]


def _fbm_tile(size, base_freq=8, octaves=5, seed=0):
    out = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    freq = base_freq
    for i in range(octaves):
        out += amp * _tile_noise(size, min(freq, size), seed + i * 31)
        norm += amp
        freq *= 2
        amp *= 0.5
    return out / norm


def _height_to_normal(h, strength=2.5):
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def _array_to_blender_image(name, rgb_or_rgba, is_data=False):
    if name in bpy.data.images:
        return bpy.data.images[name]
    h, w = rgb_or_rgba.shape[:2]
    if rgb_or_rgba.ndim == 2:
        rgba = np.stack([rgb_or_rgba, rgb_or_rgba, rgb_or_rgba, np.ones_like(rgb_or_rgba)], axis=-1)
    elif rgb_or_rgba.shape[2] == 3:
        rgba = np.concatenate([rgb_or_rgba, np.ones((h, w, 1), dtype=np.float32)], axis=-1)
    else:
        rgba = rgb_or_rgba
    tmp_img = bpy.data.images.new(f"__tmp_{name}", width=w, height=h, alpha=True)
    tmp_img.pixels.foreach_set(np.ascontiguousarray(rgba[::-1], dtype=np.float32).ravel())
    fd, tmp_path = tempfile.mkstemp(prefix=f"b52_{os.getpid()}_{name}_", suffix=".png")
    os.close(fd)
    try:
        tmp_img.filepath_raw = tmp_path
        tmp_img.file_format = "PNG"
        tmp_img.save()
        bpy.data.images.remove(tmp_img)
        img = bpy.data.images.load(tmp_path)
        img.name = name
        img.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
        img.pack()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return img


def _make_pbr_mat(name, base_rgb, rough_arr=None, height_arr=None,
                  metallic=0.0, rough_scalar=0.68, normal_strength=1.15,
                  emissive_rgb=None, emissive_strength=0.0, alpha_arr=None,
                  alpha_threshold=0.38, double_sided=False,
                  use_ao_vc=True, uv_scale=1.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = not double_sided
    if alpha_arr is not None:
        if hasattr(mat, "blend_method"):
            mat.blend_method = "CLIP"
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = alpha_threshold

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    if isinstance(base_rgb, np.ndarray):
        if alpha_arr is not None:
            rgba = np.concatenate([base_rgb, alpha_arr[..., None]], axis=-1)
            img_col = _array_to_blender_image(f"{name}_col", rgba, is_data=False)
        else:
            img_col = _array_to_blender_image(f"{name}_col", base_rgb, is_data=False)
        tex_col = nodes.new("ShaderNodeTexImage")
        tex_col.image = img_col
        links.new(mapping.outputs["Vector"], tex_col.inputs["Vector"])
        col_socket = tex_col.outputs["Color"]
        if alpha_arr is not None:
            gt = nodes.new("ShaderNodeMath")
            gt.operation = "GREATER_THAN"
            gt.inputs[1].default_value = alpha_threshold
            links.new(tex_col.outputs["Alpha"], gt.inputs[0])
            links.new(gt.outputs["Value"], bsdf.inputs["Alpha"])
            if double_sided and "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.28
    else:
        rgb_node = nodes.new("ShaderNodeRGB")
        rgb_node.outputs["Color"].default_value = (*base_rgb, 1.0)
        col_socket = rgb_node.outputs["Color"]

    if use_ao_vc:
        vc = nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "AO"
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        links.new(col_socket, mix.inputs[6])
        links.new(vc.outputs["Color"], mix.inputs[7])
        links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    else:
        links.new(col_socket, bsdf.inputs["Base Color"])

    if rough_arr is not None:
        img_r = _array_to_blender_image(f"{name}_rough", rough_arr, is_data=True)
        tex_r = nodes.new("ShaderNodeTexImage")
        tex_r.image = img_r
        links.new(mapping.outputs["Vector"], tex_r.inputs["Vector"])
        links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = rough_scalar

    if height_arr is not None:
        nrm_rgb = _height_to_normal(height_arr, strength=normal_strength * 3.2)
        img_n = _array_to_blender_image(f"{name}_nrm", nrm_rgb, is_data=True)
        tex_n = nodes.new("ShaderNodeTexImage")
        tex_n.image = img_n
        links.new(mapping.outputs["Vector"], tex_n.inputs["Vector"])
        nrm_map = nodes.new("ShaderNodeNormalMap")
        nrm_map.inputs["Strength"].default_value = min(1.4, normal_strength)
        links.new(tex_n.outputs["Color"], nrm_map.inputs["Color"])
        links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])

    if emissive_rgb is not None:
        if isinstance(emissive_rgb, np.ndarray):
            img_e = _array_to_blender_image(f"{name}_emi", emissive_rgb, is_data=False)
            tex_e = nodes.new("ShaderNodeTexImage")
            tex_e.image = img_e
            links.new(mapping.outputs["Vector"], tex_e.inputs["Vector"])
            links.new(tex_e.outputs["Color"], bsdf.inputs["Emission Color"])
        else:
            bsdf.inputs["Emission Color"].default_value = (*emissive_rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emissive_strength

    return mat


# ---------------------------------------------------------------------------
# Photorealistic 1024px Micro-Scale Architectural Textures (Zero Cartoon Lines!)
# ---------------------------------------------------------------------------

def _gen_stone_ashlar(size=1024, rows=18, cols=9, base_c=(0.74, 0.70, 0.63),
                      mortar_c=(0.60, 0.56, 0.50), moss=0.10, seed=11):
    """Photoreal weathered European dressed limestone masonry with fine hairline lime-mortar,
    variable ashlar course heights/widths, travertine mineral grain, and rain-wash streaks."""
    y = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    n_macro = _fbm_tile(size, 6, 5, seed)
    n_med = _fbm_tile(size, 28, 4, seed + 5)
    n_grain = _fbm_tile(size, 112, 3, seed + 13)
    # Vertical rain-streak weathering
    n_streak = _tile_noise(size, 24, seed + 37)

    # Organic hand-dressed mortar waviness
    yw = (y * rows + (n_med - 0.5) * 0.055) % rows
    row_id = np.floor(yw).astype(np.int32)

    rng = np.random.default_rng(seed + 100)
    row_offsets = rng.uniform(0.15, 0.85, size=(rows + 2,)).astype(np.float32)
    row_col_scale = rng.choice([cols - 1, cols, cols + 1], size=(rows + 2,)).astype(np.float32)

    c_scale = row_col_scale[row_id % rows]
    xw = (x * c_scale + row_offsets[row_id % rows] * c_scale + (n_med - 0.5) * 0.045) % c_scale
    col_id = np.floor(xw).astype(np.int32)

    fy = yw - np.floor(yw)
    fx = xw - np.floor(xw)
    edge_y = np.minimum(fy, 1.0 - fy)
    edge_x = np.minimum(fx, 1.0 - fx)

    # Hairline lime-mortar joint (subtle & realistic, NOT thick dark cartoon outlines!)
    joint_w_y = 0.032 + 0.014 * n_grain
    joint_w_x = 0.022 + 0.010 * n_grain
    mortar_h = np.clip(edge_y / joint_w_y, 0.0, 1.0)
    mortar_v = np.clip(edge_x / joint_w_x, 0.0, 1.0)
    brick_mask = np.minimum(mortar_h, mortar_v)
    brick_mask = brick_mask * brick_mask * (3.0 - 2.0 * brick_mask)

    max_cols = cols + 3
    block_tones = rng.uniform(0.91, 1.08, size=(rows + 2, max_cols)).astype(np.float32)
    block_warm = rng.uniform(-0.022, 0.024, size=(rows + 2, max_cols)).astype(np.float32)
    tone = block_tones[row_id % rows, col_id % max_cols]
    warm = block_warm[row_id % rows, col_id % max_cols]

    # Travertine pitting & mineral micro-speckle
    pits = np.clip((0.36 - n_grain) * 3.2, 0.0, 0.25)
    rain_stain = 0.93 + 0.12 * n_streak

    col = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        bc = base_c[c] * tone + (warm if c == 0 else (-warm * 0.45 if c == 2 else 0.0))
        bc = bc * (0.88 + 0.20 * n_macro) * (0.94 + 0.11 * n_med) * (1.0 - pits * 0.35) * rain_stain
        mc = mortar_c[c] * (0.90 + 0.18 * n_grain)
        col[..., c] = mc * (1.0 - brick_mask) + bc * brick_mask

    if moss > 0:
        m_noise = _fbm_tile(size, 9, 4, seed + 77)
        # Lichen & moss settle naturally along mortar crevices and damp patches
        crevice_boost = (1.0 - brick_mask) * 0.22
        m_mask = np.clip((m_noise + crevice_boost - (1.0 - moss * 2.2)) * 2.4, 0.0, 0.38)
        moss_col = np.array([0.34, 0.38, 0.24], dtype=np.float32)
        col = col * (1.0 - m_mask[..., None]) + moss_col * m_mask[..., None]

    height = brick_mask * (0.55 + 0.22 * n_med + 0.23 * n_grain - pits * 0.45)
    rough = np.clip(0.86 - 0.12 * brick_mask + (n_grain - 0.5) * 0.16 + pits * 0.2, 0.62, 0.97)
    return np.clip(col, 0.0, 1.0), rough, height


def _gen_slate_tiles(size=1024, rows=22, cols=18, seed=21):
    y = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    n1 = _fbm_tile(size, 8, 5, seed)
    n_fine = _fbm_tile(size, 64, 3, seed + 9)

    ry = y * rows
    row_id = np.floor(ry).astype(np.int32)
    fy = ry - np.floor(ry)
    rx = (x * cols + (row_id % 2) * 0.5) % cols
    col_id = np.floor(rx).astype(np.int32)
    fx = rx - np.floor(rx)

    gap_x = np.clip(np.minimum(fx, 1.0 - fx) / 0.045, 0.0, 1.0)
    slope_y = 0.32 + 0.68 * fy
    height = slope_y * gap_x * (0.82 + 0.18 * n_fine)

    rng = np.random.default_rng(seed + 55)
    vt = rng.uniform(0.86, 1.14, size=(rows + 2, cols + 2)).astype(np.float32)
    tone = vt[row_id % rows, col_id % cols]

    # Natural weathered Loire/Alpine charcoal-blue slate
    base = np.array([0.22, 0.25, 0.29], dtype=np.float32)
    col = base[None, None, :] * tone[..., None] * (0.84 + 0.28 * n1[..., None]) * (0.94 + 0.12 * n_fine[..., None])
    col *= (0.78 + 0.22 * fy[..., None]) * (0.72 + 0.28 * gap_x[..., None])
    # Subtle golden-grey roof lichen flecks
    lichen = np.clip((_fbm_tile(size, 18, 3, seed + 91) - 0.72) * 3.2, 0.0, 0.32)
    col = col * (1.0 - lichen[..., None]) + np.array([0.46, 0.45, 0.36], dtype=np.float32) * lichen[..., None]
    rough = np.clip(0.52 + 0.26 * (1.0 - n1) + 0.14 * n_fine, 0.38, 0.88)
    return np.clip(col, 0.0, 1.0), rough, height


def _gen_terracotta_tiles(size=1024, cols=22, rows=16, seed=33):
    y = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    n1 = _fbm_tile(size, 8, 5, seed)
    n2 = _fbm_tile(size, 48, 3, seed + 7)

    cx = (x * cols) % 1.0
    col_id = np.floor(x * cols).astype(np.int32)
    ry = (y * rows) % 1.0
    row_id = np.floor(y * rows).astype(np.int32)

    arch = np.sin(cx * math.pi)
    step = np.clip(ry / 0.10, 0.0, 1.0) * (0.72 + 0.28 * ry)
    height = (0.32 + 0.68 * arch) * step * (0.88 + 0.12 * n2)

    rng = np.random.default_rng(seed + 88)
    vt = rng.uniform(0.78, 1.16, size=(rows + 2, cols + 2)).astype(np.float32)
    sh = rng.uniform(-0.055, 0.055, size=(rows + 2, cols + 2)).astype(np.float32)
    tone = vt[row_id % rows, col_id % cols]
    shift = sh[row_id % rows, col_id % cols]

    # Sun-baked aged Tuscan clay coppi (ochre, burnt sienna, weathered umber)
    col = np.zeros((size, size, 3), dtype=np.float32)
    col[..., 0] = (0.58 + shift) * tone * (0.80 + 0.26 * arch) * (0.84 + 0.28 * n1)
    col[..., 1] = (0.32 + shift * 0.45) * tone * (0.76 + 0.28 * arch) * (0.84 + 0.28 * n1)
    col[..., 2] = 0.21 * tone * (0.74 + 0.28 * arch) * (0.84 + 0.28 * n1)
    col *= (0.74 + 0.26 * step[..., None])
    moss = np.clip((_fbm_tile(size, 14, 4, seed + 123) - 0.68) * 2.8, 0.0, 0.35)
    col = col * (1.0 - moss[..., None]) + np.array([0.33, 0.35, 0.22], dtype=np.float32) * moss[..., None]

    rough = np.clip(0.72 + 0.18 * (1.0 - arch) + (n2 - 0.5) * 0.14, 0.55, 0.95)
    return np.clip(col, 0.0, 1.0), rough, height


def _gen_marble(size=512, base_c=(0.89, 0.87, 0.82), vein_c=(0.58, 0.56, 0.52), seed=41):
    y = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    n1 = _fbm_tile(size, 4, 5, seed)
    n2 = _fbm_tile(size, 16, 4, seed + 13)
    phase = (x * 2.0 + y * 1.0 + n1 * 1.9) * math.pi * 2.0
    vein = np.power(1.0 - np.abs(np.sin(phase)), 6.0) * (0.45 + 0.55 * n2)
    col = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        col[..., c] = base_c[c] * (0.94 + 0.08 * n1) * (1.0 - vein * 0.55) + vein_c[c] * (vein * 0.55)
    rough = np.clip(0.26 + 0.16 * n2 + 0.10 * vein, 0.18, 0.52)
    height = 0.5 + 0.15 * n2 - 0.12 * vein
    return np.clip(col, 0.0, 1.0), rough, height


def _gen_wood(size=512, base_c=(0.33, 0.22, 0.14), planks=8, bark=False, seed=51):
    y = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    n1 = _fbm_tile(size, 6, 5, seed)
    n_grain = _fbm_tile(size, 48, 4, seed + 7)
    if bark:
        # Deep vertical fissured tree/vine bark
        fissure = np.sin((x * 26.0 + n1 * 4.5) * math.pi) * 0.5 + 0.5
        fissure = np.power(fissure, 0.7) * (0.6 + 0.4 * n_grain)
        col = np.zeros((size, size, 3), dtype=np.float32)
        for c in range(3):
            col[..., c] = base_c[c] * (0.52 + 0.68 * fissure) * (0.85 + 0.26 * n1)
        moss = np.clip((n1 - 0.64) * 2.4, 0.0, 0.28)
        col = col * (1.0 - moss[..., None]) + np.array([0.28, 0.34, 0.20], dtype=np.float32) * moss[..., None]
        rough = np.clip(0.84 + 0.14 * (1.0 - fissure), 0.70, 0.98)
        height = fissure
        return np.clip(col, 0.0, 1.0), rough, height

    grain = np.sin((y * 34.0 + n1 * 4.0 + n_grain * 0.9) * math.pi) * 0.5 + 0.5
    plank_mask = np.ones((size, size), dtype=np.float32)
    if planks > 0:
        py = (y * planks) % 1.0
        plank_mask = np.clip(np.minimum(py, 1.0 - py) / 0.022, 0.0, 1.0)
    col = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        col[..., c] = base_c[c] * (0.76 + 0.36 * grain) * (0.86 + 0.24 * n1) * (0.52 + 0.48 * plank_mask)
    rough = np.clip(0.64 + 0.22 * (1.0 - grain) + 0.10 * (1.0 - plank_mask), 0.48, 0.94)
    height = (0.45 + 0.35 * grain + 0.20 * n_grain) * plank_mask
    return np.clip(col, 0.0, 1.0), rough, height


def _gen_stucco(size=1024, base_c=(0.81, 0.70, 0.54), seed=61):
    n1 = _fbm_tile(size, 5, 5, seed)
    n2 = _fbm_tile(size, 24, 4, seed + 17)
    n3 = _fbm_tile(size, 96, 3, seed + 29)
    n_trowel = _fbm_tile(size, 42, 3, seed + 43)
    # Subtle hairline limewash crazing & exposed mineral plaster undertone
    craze = np.power(1.0 - np.abs(np.sin((n2 * 4.5 + n3 * 0.8) * math.pi)), 10.0) * 0.18
    col = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        col[..., c] = base_c[c] * (0.85 + 0.24 * n1) * (0.92 + 0.13 * n2) * (1.0 - craze * 0.45)
    warm = np.clip((n1 - 0.50) * 1.9, 0.0, 0.30)
    col[..., 0] = np.clip(col[..., 0] + warm * 0.085, 0.0, 1.0)
    col[..., 1] = np.clip(col[..., 1] + warm * 0.032, 0.0, 1.0)
    rough = np.clip(0.81 + 0.13 * n2 + 0.06 * n3 + craze * 0.12, 0.68, 0.98)
    height = 0.40 * n1 + 0.32 * n2 + 0.16 * n_trowel + 0.12 * n3 - craze * 0.45
    return np.clip(col, 0.0, 1.0), rough, height


def _gen_stained_glass(size=512):
    """Authentic antique European leaded cathedral glass: dark iron tracery & deep muted
    amber/ruby/ochre glass from outside (zero neon rainbow candy!), warm amber night emission."""
    y = np.linspace(-1, 1, size, dtype=np.float32)[:, None]
    x = np.linspace(-1, 1, size, dtype=np.float32)[None, :]
    r = np.sqrt(x * x + y * y)
    ang = np.arctan2(y, x)
    n = _fbm_tile(size, 12, 3, 73)

    petals = np.abs(np.sin(ang * 8.0))
    rings = np.abs(np.sin(r * 10.0))
    lead = np.clip((np.minimum(petals, rings) - 0.10) / 0.05, 0.0, 1.0)
    diamond = np.minimum(np.abs(np.sin((x + y) * 14.0)), np.abs(np.sin((x - y) * 14.0)))
    lead = np.minimum(lead, np.clip((diamond - 0.07) / 0.05, 0.0, 1.0))

    # Daylight exterior albedo: dark antique smoked bronze/burgundy/slate glass
    albedo = np.zeros((size, size, 3), dtype=np.float32)
    albedo[..., 0] = (0.24 + 0.12 * np.cos(ang * 4.0)) * (0.8 + 0.4 * n)
    albedo[..., 1] = (0.17 + 0.07 * np.sin(r * 8.0)) * (0.8 + 0.4 * n)
    albedo[..., 2] = (0.14 + 0.08 * (r > 0.42)) * (0.8 + 0.4 * n)
    albedo = albedo * lead[..., None] + np.array([0.07, 0.07, 0.08], dtype=np.float32) * (1.0 - lead[..., None])

    # Interior warm candlelight/lantern emission through antique amber/gold/ruby glass
    emi = np.zeros((size, size, 3), dtype=np.float32)
    emi[..., 0] = 0.94 * (0.75 + 0.25 * n)
    emi[..., 1] = (0.58 + 0.14 * np.sin(r * 7.0)) * (0.75 + 0.25 * n)
    emi[..., 2] = (0.22 + 0.12 * np.cos(ang * 4.0)) * (0.75 + 0.25 * n)
    emi *= lead[..., None]

    rough = np.clip(0.10 + 0.55 * (1.0 - lead), 0.08, 0.70)
    return np.clip(albedo, 0.0, 1.0), np.clip(emi, 0.0, 1.0), rough


def _gen_balloon_fabric(size=512, seed=81):
    y = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    weave = (np.sin(x * 220.0) * np.sin(y * 220.0)) * 0.03
    n1 = _fbm_tile(size, 10, 3, seed)
    seam = np.clip(np.minimum((x * 4) % 1.0, 1.0 - ((x * 4) % 1.0)) / 0.025, 0.75, 1.0)
    col = np.ones((size, size, 3), dtype=np.float32) * ((0.88 + 0.09 * n1 + weave) * seam)[..., None]
    rough = np.clip(0.62 + 0.16 * n1, 0.48, 0.84)
    height = 0.5 + weave * 4.5 + 0.15 * n1
    return np.clip(col, 0.0, 1.0), rough, height


def _gen_leaded_window_glass(size=512):
    """Photorealistic antique European diamond-leaded casement glass:
    In daylight/sunset: deep dark specular obsidian-slate glass panes (roughness ~ 0.06)
    reflecting sky IBL with subtle hand-blown crown-glass waviness and dark lead cames.
    At dusk/night: warm amber interior room glow masked strictly inside the glass panes."""
    y = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    n_ripple = _fbm_tile(size, 10, 3, 181)
    n_fine = _fbm_tile(size, 32, 3, 193)

    # Diamond quarrel lead-came lattice + perimeter casement border
    d1 = np.abs(np.sin((x * 5.0 + y * 7.0) * math.pi))
    d2 = np.abs(np.sin((x * 5.0 - y * 7.0) * math.pi))
    diamond = np.minimum(d1, d2)
    pane_mask = np.clip((diamond - 0.085) / 0.045, 0.0, 1.0)

    # Vertical & horizontal iron saddle bars
    bar_x = np.clip((np.abs(np.sin(x * 2.0 * math.pi)) - 0.055) / 0.03, 0.0, 1.0)
    bar_y = np.clip((np.abs(np.sin(y * 3.0 * math.pi)) - 0.050) / 0.03, 0.0, 1.0)
    glass_mask = pane_mask * np.minimum(bar_x, bar_y)

    # Deep dark reflective exterior glass albedo + weathered dark lead/iron cames
    glass_col = np.zeros((size, size, 3), dtype=np.float32)
    glass_col[..., 0] = 0.030 + 0.020 * n_ripple
    glass_col[..., 1] = 0.042 + 0.022 * n_ripple
    glass_col[..., 2] = 0.058 + 0.026 * n_ripple

    lead_col = np.array([0.095, 0.095, 0.102], dtype=np.float32)[None, None, :] * (0.86 + 0.28 * n_fine[..., None])
    albedo = lead_col * (1.0 - glass_mask[..., None]) + glass_col * glass_mask[..., None]

    # Warm interior candlelight gradient (warmer/brighter in lower-central room interior, zero on lead bars)
    room_grad = (0.55 + 0.45 * (1.0 - y)) * (0.72 + 0.28 * np.sin(x * math.pi))
    emi = np.zeros((size, size, 3), dtype=np.float32)
    emi[..., 0] = 1.00 * room_grad * (0.82 + 0.26 * n_ripple)
    emi[..., 1] = 0.68 * room_grad * (0.80 + 0.28 * n_ripple)
    emi[..., 2] = 0.30 * room_grad * (0.78 + 0.30 * n_ripple)
    emi *= glass_mask[..., None]

    # Mirror-smooth antique crown glass (0.05..0.10) vs matte oxidized lead cames (0.54)
    rough = np.clip(0.54 * (1.0 - glass_mask) + (0.055 + 0.045 * n_ripple) * glass_mask, 0.04, 0.65)
    # Subtle pillowed crown-glass pane curvature + raised lead came bead
    height = (1.0 - glass_mask) * 0.72 + glass_mask * (0.35 + 0.22 * diamond + 0.15 * n_ripple)
    return np.clip(albedo, 0.0, 1.0), np.clip(emi, 0.0, 1.0), rough, height


def _gen_pine_plated_bark(size=512, seed=79):
    """Authentic Italian Stone Pine (Pinus pinea) bark: puzzle-like warm cinnamon-reddish
    scaly plates divided by deep dark charcoal-brown fissures."""
    n_plates = _fbm_tile(size, 7, 4, seed)
    n_crack = _fbm_tile(size, 18, 4, seed + 11)
    n_grain = _fbm_tile(size, 64, 3, seed + 23)
    y = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]

    # Elongated vertical scaly bark plates
    cell = np.sin((x * 16.0 + n_plates * 3.6) * math.pi) * 0.65 + np.sin((y * 5.0 + n_crack * 2.4) * math.pi) * 0.35
    plate_mask = np.clip((cell + 0.28) * 1.65, 0.0, 1.0)
    plate_mask = plate_mask * plate_mask * (3.0 - 2.0 * plate_mask)

    plate_col = np.stack([
        (0.42 + 0.11 * n_plates) * (0.86 + 0.26 * n_grain),
        (0.27 + 0.08 * n_plates) * (0.86 + 0.26 * n_grain),
        (0.19 + 0.06 * n_crack) * (0.86 + 0.26 * n_grain),
    ], axis=-1)
    # Silvery-grey weathered outer scale patina on raised plates
    ash = np.clip((n_crack - 0.56) * 2.4, 0.0, 0.42) * plate_mask
    plate_col = plate_col * (1.0 - ash[..., None]) + np.array([0.46, 0.43, 0.39], dtype=np.float32) * ash[..., None]

    fissure_col = np.array([0.14, 0.095, 0.07], dtype=np.float32)[None, None, :] * (0.80 + 0.35 * n_grain[..., None])
    col = fissure_col * (1.0 - plate_mask[..., None]) + plate_col * plate_mask[..., None]
    rough = np.clip(0.82 + 0.14 * (1.0 - plate_mask) + (n_grain - 0.5) * 0.10, 0.70, 0.98)
    height = plate_mask * (0.72 + 0.28 * n_grain) + (1.0 - plate_mask) * 0.15 * n_crack
    return np.clip(col, 0.0, 1.0), rough, height


def _gen_olive_gnarled_bark(size=512, seed=89):
    """Authentic ancient Mediterranean Olive (Olea europaea) bark: pale sun-bleached
    silvery ash-grey twisted ridges with warm umber-olive crevices and subtle lichen."""
    y = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    n_macro = _fbm_tile(size, 6, 4, seed)
    n_twist = _fbm_tile(size, 18, 4, seed + 13)
    n_fine = _fbm_tile(size, 72, 3, seed + 29)

    # Diagonal twisting bark sinews
    sinew = np.sin((x * 22.0 + y * 5.0 + n_macro * 5.2) * math.pi) * 0.5 + 0.5
    ridge = np.power(sinew, 0.65) * (0.65 + 0.35 * n_twist)

    ash_ridge = np.array([0.52, 0.49, 0.44], dtype=np.float32)
    crevice = np.array([0.24, 0.21, 0.17], dtype=np.float32)
    col = crevice[None, None, :] * (1.0 - ridge[..., None]) + ash_ridge[None, None, :] * ridge[..., None]
    col *= (0.88 + 0.24 * n_fine[..., None]) * (0.90 + 0.20 * n_macro[..., None])

    lichen = np.clip((n_twist - 0.66) * 2.6, 0.0, 0.32)
    col = col * (1.0 - lichen[..., None]) + np.array([0.46, 0.49, 0.36], dtype=np.float32) * lichen[..., None]
    rough = np.clip(0.80 + 0.16 * (1.0 - ridge) + (n_fine - 0.5) * 0.08, 0.68, 0.97)
    height = ridge * 0.80 + n_fine * 0.20
    return np.clip(col, 0.0, 1.0), rough, height


def _gen_ivy_leaf_card(size=512):
    """Authentic European climbing ivy (Hedera helix) 9-leaf evergreen spray:
    deep glossy dark forest-emerald 3/5-pointed hastate leaves with pale palmate veins
    and woody climbing rootlet stems (distinct from bright summer grapevine leaves!)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0
    v = yy / (size - 1)

    col = np.zeros((size, size, 3), dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.full((size, size), 0.5, dtype=np.float32)
    n_micro = _fbm_tile(size, 28, 4, 251)
    n_macro = _fbm_tile(size, 9, 3, 263)

    # Branching woody ivy vine tendrils running from v=0..0.82
    vines = [
        (0.0, 0.0, 0.02, 0.80),
        (0.0, 0.10, -0.48, 0.64),
        (0.0, 0.12, 0.46, 0.66),
    ]
    for x0, y0, x1, y1 in vines:
        dx, dy = x1 - x0, y1 - y0
        t_p = np.clip(((u - x0) * dx + (v - y0) * dy) / (dx * dx + dy * dy + 1e-6), 0.0, 1.0)
        bow = math.sin(x1 * 4.0) * 0.04 * np.sin(t_p * math.pi)
        dist = np.sqrt((u - (x0 + dx * t_p + bow)) ** 2 + (v - (y0 + dy * t_p)) ** 2)
        in_stem = (dist < 0.016 * (1.0 - 0.3 * t_p)) & (v >= 0.0)
        col = np.where(in_stem[..., None], np.array([0.24, 0.19, 0.14], dtype=np.float32), col)
        alpha = np.where(in_stem, 1.0, alpha)

    def stamp_ivy_leaf(hub_u, hub_v, scale, rot_rad, tone_mul):
        nonlocal col, alpha, height
        ca, sa = math.cos(rot_rad), math.sin(rot_rad)
        du = u - hub_u
        dv = (v - hub_v) * 1.95
        lx = (du * ca - dv * sa) / scale
        ly = (du * sa + dv * ca) / scale

        r = np.sqrt(lx * lx + ly * ly + 1e-6)
        theta = np.arctan2(lx, ly)

        # Classic 3/5-pointed Hedera helix hastate ivy leaf contour (smooth waxy margins, no jagged teeth!)
        apical = 0.82 * np.exp(-((theta / 0.58) ** 2))
        lat_l = 0.60 * np.exp(-(((theta - 1.15) / 0.48) ** 2))
        lat_r = 0.60 * np.exp(-(((theta + 1.15) / 0.48) ** 2))
        base_l = 0.38 * np.exp(-(((theta - 2.15) / 0.46) ** 2))
        base_r = 0.38 * np.exp(-(((theta + 2.15) / 0.46) ** 2))
        cordate = 0.24 * np.exp(-(((np.pi - np.abs(theta)) / 0.40) ** 2))
        max_r = np.clip(0.24 + apical + lat_l + lat_r + base_l + base_r - cordate, 0.05, 1.08)

        mask = (r <= max_r).astype(np.float32)

        vein = np.zeros_like(r)
        for v_ang in [0.0, 1.10, -1.10, 2.05, -2.05]:
            vein = np.maximum(vein, np.exp(-((np.abs(theta - v_ang) * r) / 0.014) ** 2) * (r < max_r * 0.92))

        radial_t = np.clip(r / (max_r + 1e-4), 0.0, 1.0)
        # Deep dark glossy forest-emerald evergreen ivy palette
        g_base = np.zeros((size, size, 3), dtype=np.float32)
        g_base[..., 0] = (0.075 + 0.045 * radial_t) * (0.84 + 0.32 * n_micro)
        g_base[..., 1] = (0.165 + 0.075 * radial_t) * (0.86 + 0.28 * n_micro)
        g_base[..., 2] = (0.062 + 0.025 * radial_t) * (0.84 + 0.28 * n_micro)
        g_base *= (0.88 + 0.24 * n_macro[..., None]) * tone_mul

        vein_col = np.array([0.28, 0.39, 0.17], dtype=np.float32) * tone_mul
        leaf_rgb = g_base * (1.0 - vein[..., None] * 0.52) + vein_col * (vein[..., None] * 0.52)

        overlap = (alpha > 0.4) & (mask > 0.4)
        col = np.where(overlap[..., None], col * 0.76, col)
        col = np.where((mask > 0.5)[..., None], leaf_rgb, col)
        height = np.where(mask > 0.5, 0.48 + 0.30 * vein + 0.12 * n_micro, height)
        alpha = np.maximum(alpha, mask)

    leaves = [
        (-0.46, 0.24, 0.34,  0.72, 0.84),
        ( 0.45, 0.25, 0.33, -0.68, 0.86),
        (-0.22, 0.26, 0.38,  0.30, 0.90),
        ( 0.24, 0.28, 0.37, -0.28, 0.92),
        (-0.52, 0.52, 0.35,  0.55, 0.94),
        ( 0.50, 0.54, 0.35, -0.52, 0.95),
        (-0.24, 0.58, 0.40,  0.24, 0.98),
        ( 0.25, 0.60, 0.39, -0.22, 1.00),
        ( 0.01, 0.72, 0.42,  0.04, 1.05),
    ]
    for args in leaves:
        stamp_ivy_leaf(*args)

    col = _dilate_rgb_alpha(col, alpha, fallback_rgb=(0.10, 0.20, 0.08))
    # Waxy evergreen ivy cuticle has lower roughness (0.36..0.56) for crisp sky specular glints!
    rough = np.clip(0.38 + 0.18 * (1.0 - n_micro), 0.34, 0.60)
    return col[::-1], rough[::-1], height[::-1], alpha[::-1]


def _gen_equine_white_coat(size=512, seed=733):
    """Andalusian / Lipizzaner white horse satin coat with subtle pearl-silver dapple shading
    and fine directional short-hair sheen normal map."""
    y = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, endpoint=False, dtype=np.float32)[None, :]
    n_dapple = _fbm_tile(size, 10, 4, seed)
    n_patch = _fbm_tile(size, 4, 3, seed + 17)
    # Fine short directional coat hairs
    hair = np.sin((x * 180.0 + n_dapple * 6.0) * math.pi) * 0.5 + 0.5
    n_hair = _fbm_tile(size, 96, 3, seed + 31)

    dapple = np.clip(0.84 + 0.16 * np.sin(n_dapple * 14.0) * (0.4 + 0.6 * n_patch), 0.76, 1.0)
    col = np.zeros((size, size, 3), dtype=np.float32)
    col[..., 0] = 0.90 * (0.91 + 0.10 * dapple) * (0.97 + 0.05 * n_hair)
    col[..., 1] = 0.88 * (0.90 + 0.11 * dapple) * (0.97 + 0.05 * n_hair)
    col[..., 2] = 0.84 * (0.89 + 0.12 * dapple) * (0.97 + 0.05 * n_hair)

    rough = np.clip(0.42 + 0.14 * (1.0 - dapple) + 0.06 * (1.0 - hair), 0.36, 0.62)
    height = 0.45 + 0.25 * hair + 0.30 * n_hair
    return np.clip(col, 0.0, 1.0), rough, height


def _gen_sheep_fleece(size=512, seed=701):
    """Plush curly European Merino/Suffolk wool fleece with rounded lanolin curl clusters,
    warm ivory-cream outer tips, and deeper lanolin-oatmeal curl crevices."""
    n_locks = _fbm_tile(size, 14, 4, seed)
    n_curls = _fbm_tile(size, 36, 4, seed + 19)
    n_fibers = _fbm_tile(size, 112, 3, seed + 41)

    # Billowing rounded wool lock domes
    lock_dome = 1.0 - np.abs(n_locks * 2.0 - 1.0)
    curl_dome = 1.0 - np.abs(n_curls * 2.0 - 1.0)
    fleece_h = np.clip(0.55 * np.power(lock_dome, 0.75) + 0.32 * np.power(curl_dome, 0.8) + 0.13 * n_fibers, 0.0, 1.0)

    crevice_c = np.array([0.66, 0.61, 0.52], dtype=np.float32)
    tip_c = np.array([0.92, 0.89, 0.82], dtype=np.float32)
    col = crevice_c[None, None, :] * (1.0 - fleece_h[..., None]) + tip_c[None, None, :] * fleece_h[..., None]
    col *= (0.94 + 0.10 * n_fibers[..., None])
    rough = np.clip(0.90 + 0.08 * (1.0 - fleece_h), 0.84, 0.99)
    return np.clip(col, 0.0, 1.0), rough, fleece_h


# ---------------------------------------------------------------------------
# High-Resolution Photorealistic Botanical Alpha-Cutout Atlases (512x512 RGBA)
# ---------------------------------------------------------------------------

def _dilate_rgb_alpha(col, alpha, threshold=0.25, iters=10, fallback_rgb=(0.22, 0.38, 0.12)):
    """Bleed opaque leaf RGB outward into transparent pixels to prevent dark mipmap fringes."""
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


def _gen_grape_leaf_card(size=1024):
    """Photorealistic 1024px 5-lobed serrated Vitis vinifera 3-leaf spray with primary,
    secondary, and tertiary capillary venation, sun-bronzed autumn-gold margin blush,
    inter-vein mesophyll pillowing normal map, and razor-sharp serrated alpha cutout.
    Oriented strictly with UV v=0.0 at petiole attachment stem and UV v=1.0 at apical leaf tips."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0  # -1..+1
    v = yy / (size - 1)                # 0.0 (attachment stem) .. 1.0 (outer tip)

    col = np.zeros((size, size, 3), dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.full((size, size), 0.5, dtype=np.float32)
    n_micro = _fbm_tile(size, 32, 4, 211)
    n_macro = _fbm_tile(size, 8, 3, 223)
    n_cell = _fbm_tile(size, 96, 3, 239)

    def stamp_leaf(hub_u, hub_v, scale, rot_rad, hue_shift, shade_mul):
        nonlocal col, alpha, height
        t_proj = np.clip(
            (u * hub_u + (v - 0.01) * (hub_v - 0.01))
            / (hub_u * hub_u + (hub_v - 0.01) ** 2 + 1e-6),
            0.0, 1.0,
        )
        bow = math.sin(rot_rad) * 0.035 * np.sin(t_proj * math.pi)
        px_line = hub_u * t_proj + bow
        py_line = 0.01 + (hub_v - 0.01) * t_proj
        dist_pet = np.sqrt((u - px_line) ** 2 + (v - py_line) ** 2)
        pet_w = 0.017 * (1.0 - 0.25 * t_proj)
        stem_mask = ((dist_pet < pet_w) & (v >= 0.005) & (t_proj <= 1.02)).astype(np.float32)
        # Woody-roseate Tuscan grape petiole tint
        stem_col = np.array([0.38, 0.30, 0.16], dtype=np.float32) * shade_mul

        ca, sa = math.cos(rot_rad), math.sin(rot_rad)
        du = u - hub_u
        dv = (v - hub_v) * 1.95
        lx = (du * ca - dv * sa) / scale
        ly = (du * sa + dv * ca) / scale

        r = np.sqrt(lx * lx + ly * ly + 1e-6)
        theta = np.arctan2(lx, ly)

        lobe_env = (
            0.66
            + 0.24 * np.cos(theta * 2.5) * (np.abs(theta) < 2.48)
            + 0.13 * np.cos(theta * 5.0)
        )
        for s_ang, depth in [(0.66, 0.28), (-0.66, 0.28), (1.48, 0.25), (-1.48, 0.25)]:
            lobe_env -= depth * np.exp(-((theta - s_ang) / 0.148) ** 2)
        notch = 0.45 * np.exp(-((np.pi - np.abs(theta)) / 0.37) ** 2)
        # Double-serrated botanical Vitis dentition (major + minor teeth)
        teeth = (
            0.044 * np.abs(np.sin(theta * 28.0))
            + 0.016 * np.abs(np.sin(theta * 56.0 + 0.6))
        ) * (np.abs(theta) < 2.76)
        max_r = np.clip(lobe_env - notch + teeth, 0.07, 1.15)

        mask = (r <= max_r).astype(np.float32)

        vein = np.zeros_like(r)
        for v_ang in [0.0, 0.56, -0.56, 1.22, -1.22]:
            d_ang = np.abs(theta - v_ang)
            vein = np.maximum(vein, np.exp(-(d_ang * r / 0.0105) ** 2) * (r < max_r * 0.96))
        sec_vein = (
            np.exp(-((np.sin(r * 26.0 - np.abs(theta) * 5.2)) / 0.145) ** 2)
            * 0.48
            * (r < max_r * 0.93)
        )
        tert_net = np.power(1.0 - np.abs(n_cell * 2.0 - 1.0), 3.0) * 0.24 * (r < max_r * 0.95)
        total_vein = np.clip(vein + sec_vein + tert_net, 0.0, 1.0)

        radial_t = np.clip(r / (max_r + 1e-4), 0.0, 1.0)
        # Sun-bronzed late-summer Tuscan golden-amber / russet margin blush
        margin_blush = np.clip((radial_t - 0.68) / 0.32, 0.0, 1.0) * np.clip((n_macro - 0.34) * 2.1, 0.0, 1.0)

        g_base = np.zeros((size, size, 3), dtype=np.float32)
        g_base[..., 0] = (0.16 + hue_shift * 0.11 + 0.09 * radial_t + 0.16 * margin_blush) * (0.82 + 0.34 * n_micro)
        g_base[..., 1] = (0.34 + hue_shift * 0.10 + 0.10 * radial_t + 0.05 * margin_blush) * (0.85 + 0.30 * n_micro)
        g_base[..., 2] = (0.09 + hue_shift * 0.03 + 0.02 * radial_t) * (0.82 + 0.28 * n_micro)
        g_base *= (0.88 + 0.24 * n_macro[..., None]) * shade_mul

        vein_col = np.array([0.45, 0.56, 0.21], dtype=np.float32) * shade_mul
        leaf_rgb = g_base * (1.0 - total_vein[..., None] * 0.50) + vein_col * (total_vein[..., None] * 0.50)

        overlap = (alpha > 0.4) & (mask > 0.4)
        col = np.where(overlap[..., None], col * 0.78, col)

        col = np.where((stem_mask > 0.5)[..., None], stem_col, col)
        alpha = np.maximum(alpha, stem_mask)
        col = np.where((mask > 0.5)[..., None], leaf_rgb, col)
        # Inter-vein mesophyll pillowing + crisp raised midribs
        pillow = (1.0 - sec_vein) * 0.12 * n_cell
        height = np.where(mask > 0.5, 0.44 + 0.34 * total_vein + pillow + 0.10 * n_micro, height)
        alpha = np.maximum(alpha, mask)

    stamp_leaf(-0.37, 0.34, 0.58,  0.54, -0.14, 0.90)
    stamp_leaf( 0.37, 0.36, 0.56, -0.50,  0.22, 0.95)
    stamp_leaf( 0.00, 0.46, 0.72,  0.03,  0.06, 1.03)

    col = _dilate_rgb_alpha(col, alpha, iters=14, fallback_rgb=(0.22, 0.37, 0.11))
    rough = np.clip(0.44 + 0.22 * (1.0 - n_micro) + 0.08 * n_cell, 0.34, 0.74)
    return col[::-1], rough[::-1], height[::-1], alpha[::-1]


def _gen_geranium_flower_card(size=512):
    """Authentic Tuscan balcony & amphora Pelargonium (trailing scarlet/coral geranium)
    floral spray: dark-zoned scalloped geranium leaves + 3 blooming umbel clusters of
    5-petaled vermilion-crimson & coral-rose blossoms!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0
    v = yy / (size - 1)

    col = np.zeros((size, size, 3), dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.full((size, size), 0.5, dtype=np.float32)
    n_micro = _fbm_tile(size, 28, 3, 811)
    rng = np.random.default_rng(823)

    # Green branching flower stalks
    stalks = [
        (0.0, 0.0, -0.34, 0.74),
        (0.0, 0.0, 0.04, 0.84),
        (0.0, 0.0, 0.38, 0.70),
        (0.0, 0.08, -0.52, 0.42),
        (0.0, 0.08, 0.50, 0.40),
    ]
    for x0, y0, x1, y1 in stalks:
        dx, dy = x1 - x0, y1 - y0
        tp = np.clip(((u - x0) * dx + (v - y0) * dy) / (dx * dx + dy * dy + 1e-6), 0.0, 1.0)
        bow = math.sin(x1 * 3.5) * 0.03 * np.sin(tp * math.pi)
        dist = np.sqrt((u - (x0 + dx * tp + bow)) ** 2 + (v - (y0 + dy * tp)) ** 2)
        in_st = (dist < 0.017 * (1.0 - 0.25 * tp)) & (v >= 0.0)
        col = np.where(in_st[..., None], np.array([0.20, 0.33, 0.13], dtype=np.float32), col)
        alpha = np.where(in_st, 1.0, alpha)

    # Scalloped reniform Pelargonium leaves with characteristic dark horseshoe zone
    leaf_specs = [
        (-0.48, 0.28, 0.27, 0.45, 0.90),
        (0.46, 0.26, 0.26, -0.42, 0.92),
        (-0.18, 0.24, 0.30, 0.16, 0.96),
        (0.20, 0.28, 0.29, -0.18, 0.98),
        (-0.34, 0.46, 0.25, 0.32, 1.00),
        (0.34, 0.45, 0.25, -0.28, 1.02),
        (0.0, 0.44, 0.28, 0.04, 1.04),
    ]
    for hu, hv, sc, rot, sh in leaf_specs:
        ca, sa = math.cos(rot), math.sin(rot)
        lx = ((u - hu) * ca - (v - hv) * 1.9 * sa) / sc
        ly = ((u - hu) * sa + (v - hv) * 1.9 * ca) / sc
        r = np.sqrt(lx * lx + ly * ly + 1e-6)
        th = np.arctan2(lx, ly)
        scallop = 0.82 + 0.08 * np.cos(th * 9.0) - 0.34 * np.exp(-(((np.pi - np.abs(th)) / 0.42) ** 2))
        m_leaf = r <= scallop
        radial = np.clip(r / (scallop + 1e-4), 0.0, 1.0)
        # Signature dark bronze-green Pelargonium ring at radial ~ 0.55
        horseshoe = np.exp(-(((radial - 0.56) / 0.14) ** 2)) * 0.42
        l_rgb = np.stack([
            (0.16 + 0.06 * radial) * (1.0 - horseshoe * 0.35),
            (0.32 + 0.08 * radial) * (1.0 - horseshoe * 0.55),
            (0.11 + 0.03 * radial) * (1.0 - horseshoe * 0.45),
        ], axis=-1) * (0.86 + 0.28 * n_micro[..., None]) * sh
        col = np.where(m_leaf[..., None], l_rgb, col)
        height = np.where(m_leaf, 0.48 + 0.18 * np.cos(th * 9.0) * radial + 0.12 * n_micro, height)
        alpha = np.where(m_leaf, 1.0, alpha)

    # 3 Lush spherical umbels of 5-petaled scarlet-crimson & coral-rose Pelargonium florets
    umbels = [(-0.34, 0.74, 0.22), (0.04, 0.83, 0.25), (0.38, 0.70, 0.21)]
    for ux, uy, urad in umbels:
        for f_i in range(9):
            ang_f = (f_i / 9.0) * math.pi * 2.0 + rng.uniform(-0.2, 0.2)
            rr_f = (0.25 + 0.70 * ((f_i % 3) / 2.0)) * urad * (0.65 if f_i == 0 else 1.0)
            if f_i == 0:
                rr_f = 0.0
            fx = ux + math.cos(ang_f) * rr_f
            fy = uy + math.sin(ang_f) * rr_f * 0.56
            f_sc = rng.uniform(0.085, 0.115)
            f_rot = rng.uniform(0, math.pi * 2.0)
            dx = (u - fx) / f_sc
            dy = ((v - fy) * 1.9) / f_sc
            fr = np.sqrt(dx * dx + dy * dy + 1e-6)
            fth = np.arctan2(dy, dx) + f_rot
            petal_r = 0.68 + 0.34 * np.cos(fth * 5.0) - 0.12 * np.abs(np.sin(fth * 5.0))
            in_fl = fr <= petal_r
            t_c = np.clip(fr / (petal_r + 1e-4), 0.0, 1.0)
            warm_var = rng.uniform(0.90, 1.08)
            p_rgb = np.stack([
                np.clip((0.76 + 0.14 * t_c) * warm_var * (0.90 + 0.20 * n_micro), 0.0, 0.96),
                np.clip((0.11 + 0.10 * t_c) * (0.88 + 0.24 * n_micro), 0.0, 0.40),
                np.clip((0.13 + 0.08 * t_c) * (0.88 + 0.24 * n_micro), 0.0, 0.38),
            ], axis=-1)
            # Deep ruby throat eye + tiny golden stamen pinpoint
            eye = fr < 0.16
            p_rgb = np.where(eye[..., None], np.array([0.42, 0.06, 0.07], dtype=np.float32), p_rgb)
            col = np.where(in_fl[..., None], p_rgb, col)
            height = np.where(in_fl, 0.62 + 0.22 * (1.0 - t_c) + 0.08 * np.cos(fth * 5.0), height)
            alpha = np.where(in_fl, 1.0, alpha)

    col = _dilate_rgb_alpha(col, alpha, iters=12, fallback_rgb=(0.42, 0.24, 0.16))
    rough = np.clip(0.52 + 0.18 * (1.0 - n_micro), 0.40, 0.76)
    return col[::-1], rough[::-1], height[::-1], alpha[::-1]


def _gen_cypress_twig_card(size=512):
    """Feathery Mediterranean Cupressus sempervirens scale-needle evergreen branchlet spray!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / size) * 2.0 - 1.0
    v = (yy / size)                   # 0 (stem base) .. 1 (feathered tip)
    n1 = _fbm_tile(size, 18, 4, 301)
    n_fine = _fbm_tile(size, 72, 3, 307)

    col = np.full((size, size, 3), [0.11, 0.21, 0.12], dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.full((size, size), 0.45, dtype=np.float32)

    rng = np.random.default_rng(311)
    # Central woody twig + 34 feathery sub-branchlets fanning upward
    stem = (np.abs(u) < 0.022 * (1.1 - v * 0.7)) & (v < 0.86)
    alpha = np.where(stem, 1.0, alpha)
    col = np.where(stem[..., None], np.array([0.26, 0.19, 0.14], dtype=np.float32), col)

    for i in range(38):
        y0 = 0.06 + (i / 38.0) * 0.82
        side = 1.0 if (i % 2 == 0) else -1.0
        if i > 33:
            side *= 0.25
        ang = side * rng.uniform(0.32, 0.68)
        length = (1.05 - y0 * 0.72) * rng.uniform(0.52, 0.78)
        dx = u
        dy = v - y0
        ca, sa = math.cos(ang), math.sin(ang)
        along = dx * sa + dy * ca
        perp = dx * ca - dy * sa
        # Feathery cypress scale-branchlet silhouette with pinnate sub-twigs
        pinnate = 0.048 * (1.0 - along / (length + 1e-4)) * (0.55 + 0.75 * np.abs(np.sin(along * 52.0 + i)))
        in_twig = (along > -0.02) & (along < length) & (np.abs(perp) < pinnate + (n_fine - 0.5) * 0.022)
        shade = rng.uniform(0.78, 1.22)
        twig_rgb = np.stack([
            (0.10 + 0.05 * (along / (length + 1e-4))) * shade * (0.8 + 0.4 * n1),
            (0.19 + 0.09 * (along / (length + 1e-4))) * shade * (0.82 + 0.36 * n1),
            (0.11 + 0.03 * n_fine) * shade
        ], axis=-1)
        col = np.where(in_twig[..., None], twig_rgb, col)
        height = np.where(in_twig, 0.52 + 0.35 * n_fine, height)
        alpha = np.where(in_twig, 1.0, alpha)

    rough = np.clip(0.68 + 0.20 * (1.0 - n_fine), 0.52, 0.90)
    return np.clip(col, 0.0, 1.0), rough, height, alpha


def _gen_olive_twig_card(size=512):
    """Authentic Tuscan Olea europaea branchlet with ~30 narrow lanceolate leaves
    (deep dusty olive-green upper faces & shimmering silvery-sage undersides!)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / size) * 2.0 - 1.0
    v = (yy / size)
    n1 = _fbm_tile(size, 20, 4, 401)

    col = np.full((size, size, 3), [0.28, 0.34, 0.23], dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.full((size, size), 0.45, dtype=np.float32)

    rng = np.random.default_rng(409)
    # Branching woody twigs
    for b_ang, b_x0, b_y0, b_len in [(0.0, 0.0, 0.0, 0.88), (0.52, 0.0, 0.22, 0.62), (-0.48, 0.0, 0.28, 0.60)]:
        ca, sa = math.cos(b_ang), math.sin(b_ang)
        dx, dy = u - b_x0, v - b_y0
        along = dx * sa + dy * ca
        perp = dx * ca - dy * sa
        wiggle = np.sin(along * 11.0) * 0.018
        twig = (along >= 0.0) & (along <= b_len) & (np.abs(perp - wiggle) < 0.016 * (1.1 - along / (b_len + 0.2)))
        alpha = np.where(twig, 1.0, alpha)
        col = np.where(twig[..., None], np.array([0.35, 0.30, 0.24], dtype=np.float32), col)

        # Opposite pairs of narrow willow/lance-shaped olive leaves along each twig
        n_pairs = int(b_len * 13)
        for p in range(1, n_pairs + 1):
            t = p / (n_pairs + 0.5) * b_len
            wx = b_x0 + sa * t
            wy = b_y0 + ca * t
            for side in (-1.0, 1.0):
                l_ang = b_ang + side * rng.uniform(0.55, 1.05)
                l_len = rng.uniform(0.18, 0.26)
                l_wid = l_len * rng.uniform(0.20, 0.26)
                lca, lsa = math.cos(l_ang), math.sin(l_ang)
                la = (u - wx) * lsa + (v - wy) * lca
                lp = (u - wx) * lca - (v - wy) * lsa
                norm_t = np.clip(la / l_len, 0.0, 1.0)
                profile = np.sin(norm_t * math.pi) * l_wid
                in_leaf = (la > 0.0) & (la < l_len) & (np.abs(lp) < profile)
                is_silver_underside = rng.random() < 0.38
                if is_silver_underside:
                    base_leaf = np.array([0.48, 0.53, 0.43], dtype=np.float32)
                else:
                    base_leaf = np.array([0.21, 0.29, 0.17], dtype=np.float32)
                midrib = np.exp(-((lp / (l_wid * 0.18 + 1e-4)) ** 2)) * 0.25
                leaf_rgb = base_leaf[None, None, :] * (0.85 + 0.30 * n1[..., None]) + midrib[..., None] * 0.12
                col = np.where(in_leaf[..., None], leaf_rgb, col)
                height = np.where(in_leaf, 0.55 + 0.25 * (1.0 - np.abs(lp) / (profile + 1e-4)), height)
                alpha = np.where(in_leaf, 1.0, alpha)

    rough = np.clip(0.54 + 0.24 * (1.0 - n1), 0.42, 0.84)
    return np.clip(col, 0.0, 1.0), rough, height, alpha


def _gen_pine_twig_card(size=512):
    """Italian Stone Pine (Pinus pinea) radiating needle fascicle spray!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / size) * 2.0 - 1.0
    v = (yy / size)
    n1 = _fbm_tile(size, 24, 3, 501)

    col = np.full((size, size, 3), [0.14, 0.25, 0.12], dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.full((size, size), 0.5, dtype=np.float32)

    rng = np.random.default_rng(509)
    # Reddish-brown scaly pine twig base
    stem = (np.abs(u) < 0.025) & (v < 0.42)
    alpha = np.where(stem, 1.0, alpha)
    col = np.where(stem[..., None], np.array([0.36, 0.21, 0.14], dtype=np.float32), col)

    # 3 dense pom-pom fans of radiating pine needles
    for hx, hy, spread in [(0.0, 0.36, 1.05), (-0.26, 0.22, 0.85), (0.26, 0.24, 0.85)]:
        dx = u - hx
        dy = v - hy
        r = np.sqrt(dx * dx + dy * dy + 1e-6)
        theta = np.arctan2(dx, dy)
        # 42 sharp radiating needles per fascicle bundle
        n_rays = 44.0
        ray_phase = (theta + rng.uniform(0, 1)) * n_rays
        ray_dist = np.abs(np.sin(ray_phase)) * r
        ray_len = (0.48 + 0.14 * np.sin(theta * 7.0 + hx * 5.0)) * spread
        in_needle = (np.abs(theta) < 1.38) & (r > 0.02) & (r < ray_len) & (ray_dist < 0.014)
        t_tip = np.clip(r / (ray_len + 1e-4), 0.0, 1.0)
        needle_rgb = np.stack([
            (0.13 + 0.08 * t_tip) * (0.85 + 0.30 * n1),
            (0.24 + 0.12 * t_tip) * (0.85 + 0.30 * n1),
            (0.10 + 0.04 * t_tip) * (0.85 + 0.30 * n1)
        ], axis=-1)
        col = np.where(in_needle[..., None], needle_rgb, col)
        height = np.where(in_needle, 0.60 + 0.20 * (1.0 - ray_dist / 0.014), height)
        alpha = np.where(in_needle, 1.0, alpha)

    rough = np.clip(0.56 + 0.20 * (1.0 - n1), 0.44, 0.82)
    return np.clip(col, 0.0, 1.0), rough, height, alpha


def get_material(mat_key):
    """Cached photorealistic procedural PBR & botanical alpha material library."""
    if mat_key in bpy.data.materials:
        return bpy.data.materials[mat_key]

    if mat_key == "limestone_castle":
        c, r, h = _gen_stone_ashlar(1024, rows=18, cols=9, base_c=(0.77, 0.71, 0.61),
                                    mortar_c=(0.58, 0.53, 0.45), moss=0.13, seed=11)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.15, uv_scale=0.22)

    if mat_key == "limestone_warm":
        c, r, h = _gen_stone_ashlar(1024, rows=16, cols=8, base_c=(0.74, 0.67, 0.56),
                                    mortar_c=(0.58, 0.52, 0.44), moss=0.11, seed=17)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.20, uv_scale=0.24)

    if mat_key == "stone_dark":
        c, r, h = _gen_stone_ashlar(1024, rows=14, cols=7, base_c=(0.48, 0.46, 0.42),
                                    mortar_c=(0.37, 0.35, 0.32), moss=0.16, seed=23)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.30, uv_scale=0.24)

    if mat_key == "tuscan_stucco":
        c, r, h = _gen_stucco(1024, base_c=(0.80, 0.69, 0.53), seed=61)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=0.80, uv_scale=0.26)

    if mat_key == "slate_roof":
        c, r, h = _gen_slate_tiles(1024, rows=22, cols=18, seed=21)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.20, uv_scale=0.30)

    if mat_key == "terracotta_roof":
        c, r, h = _gen_terracotta_tiles(1024, cols=22, rows=16, seed=33)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.25, uv_scale=0.28)

    if mat_key == "carrara_marble":
        c, r, h = _gen_marble(512, base_c=(0.89, 0.87, 0.82), vein_c=(0.60, 0.57, 0.53), seed=41)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=0.45, uv_scale=0.55)

    if mat_key == "statuary_marble":
        # Fine-grained luminous Parian / statuary Carrara marble for classical Roman busts (no dark facial blotches)
        c, r, h = _gen_marble(512, base_c=(0.94, 0.92, 0.88), vein_c=(0.79, 0.76, 0.72), seed=149)
        r_pol = np.clip(r * 0.82, 0.18, 0.40)
        return _make_pbr_mat(mat_key, c, r_pol, h, normal_strength=0.22, uv_scale=0.42)

    if mat_key == "weathered_pier_wood":
        # Sun-bleached silvered lakeside oak timber planks & pilings with deep weathered woodgrain
        c, r, h = _gen_wood(512, base_c=(0.43, 0.37, 0.30), planks=0, seed=157)
        n_patina = _fbm_tile(512, 12, 4, 163)
        silver = np.clip((n_patina - 0.44) * 2.1, 0.0, 0.48)
        c = c * (1.0 - silver[..., None]) + np.array([0.55, 0.52, 0.47], dtype=np.float32) * silver[..., None]
        return _make_pbr_mat(mat_key, np.clip(c, 0.0, 1.0), np.clip(r + 0.08, 0.62, 0.96), h,
                             normal_strength=1.25, uv_scale=0.95)

    if mat_key == "horse_muzzle":
        # Soft velvety slate-rose equine muzzle & nostril skin
        n_skin = _fbm_tile(256, 32, 3, 743)
        c = np.zeros((256, 256, 3), dtype=np.float32)
        c[..., 0] = 0.42 + 0.05 * (n_skin - 0.5)
        c[..., 1] = 0.36 + 0.04 * (n_skin - 0.5)
        c[..., 2] = 0.35 + 0.04 * (n_skin - 0.5)
        r = np.clip(0.48 + 0.14 * n_skin, 0.40, 0.64)
        return _make_pbr_mat(mat_key, np.clip(c, 0, 1), r, n_skin, normal_strength=0.25, uv_scale=3.0)

    if mat_key == "oak_wood":
        c, r, h = _gen_wood(512, base_c=(0.34, 0.23, 0.14), planks=8, seed=51)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.0, uv_scale=0.75)

    if mat_key == "oak_dark":
        c, r, h = _gen_wood(512, base_c=(0.22, 0.14, 0.09), planks=6, seed=57)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.05, uv_scale=0.85)

    if mat_key == "vine_bark":
        c, r, h = _gen_wood(512, base_c=(0.28, 0.21, 0.15), bark=True, seed=69)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.40, uv_scale=1.4)

    if mat_key == "pine_bark":
        c, r, h = _gen_pine_plated_bark(512, seed=79)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.45, uv_scale=1.25)

    if mat_key == "olive_bark":
        c, r, h = _gen_olive_gnarled_bark(512, seed=89)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.40, uv_scale=1.35)

    if mat_key == "terracotta_pot":
        c, r, h = _gen_stucco(512, base_c=(0.67, 0.36, 0.23), seed=167)
        return _make_pbr_mat(mat_key, c, np.clip(r - 0.10, 0.58, 0.88), h, normal_strength=0.75, uv_scale=0.85)

    if mat_key == "wrought_iron":
        return _make_pbr_mat(mat_key, (0.11, 0.11, 0.12), metallic=0.82, rough_scalar=0.46, use_ao_vc=True)

    if mat_key == "antique_bronze":
        return _make_pbr_mat(mat_key, (0.48, 0.37, 0.22), metallic=0.86, rough_scalar=0.38, use_ao_vc=True)

    if mat_key == "gold_trim":
        return _make_pbr_mat(mat_key, (0.76, 0.59, 0.25), metallic=0.88, rough_scalar=0.30, use_ao_vc=True)

    if mat_key == "stained_glass_glow":
        alb, emi, r = _gen_stained_glass(512)
        return _make_pbr_mat(mat_key, alb, r, None, metallic=0.08,
                             emissive_rgb=emi, emissive_strength=0.65, use_ao_vc=False, uv_scale=1.0)

    if mat_key == "window_warm_glow":
        alb, emi, r, h = _gen_leaded_window_glass(512)
        return _make_pbr_mat(mat_key, alb, r, h, metallic=0.06, normal_strength=0.55,
                             emissive_rgb=emi, emissive_strength=0.85, use_ao_vc=False, uv_scale=1.0)

    if mat_key == "banner_crimson":
        return _make_pbr_mat(mat_key, (0.48, 0.12, 0.13), rough_scalar=0.82, use_ao_vc=True)

    if mat_key == "banner_royal":
        return _make_pbr_mat(mat_key, (0.14, 0.22, 0.40), rough_scalar=0.82, use_ao_vc=True)

    if mat_key == "sail_linen":
        c, r, h = _gen_balloon_fabric(512, seed=91)
        c *= np.array([0.91, 0.86, 0.76], dtype=np.float32)[None, None, :]
        return _make_pbr_mat(mat_key, np.clip(c, 0, 1), r, h, normal_strength=0.45, uv_scale=1.0)

    if mat_key == "shutter_olive":
        # Sun-faded painted Tuscan sage-olive wooden shutter timber with brush grain & subtle wear
        c, r, h = _gen_wood(512, base_c=(0.25, 0.34, 0.24), planks=0, seed=199)
        return _make_pbr_mat(mat_key, c, np.clip(r + 0.06, 0.58, 0.90), h, normal_strength=0.65, uv_scale=1.6)

    if mat_key == "weathered_lead":
        # Oxidized lead/zinc & aged slate-copper roof ridge roll & gutter flashing
        n_pb = _fbm_tile(256, 16, 4, 293)
        c = np.stack([
            0.27 + 0.07 * n_pb,
            0.29 + 0.07 * n_pb,
            0.31 + 0.06 * n_pb,
        ], axis=-1)
        r = np.clip(0.42 + 0.22 * (1.0 - n_pb), 0.32, 0.68)
        return _make_pbr_mat(mat_key, c, r, n_pb, metallic=0.68, normal_strength=0.35, uv_scale=0.8)

    if mat_key in ("geranium_flower_card", "geranium_foliage"):
        c, r, h, a = _gen_geranium_flower_card(512)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=0.85, alpha_arr=a,
                             alpha_threshold=0.36, double_sided=True, use_ao_vc=True, uv_scale=1.0)

    if mat_key in ("ivy_leaf_card", "ivy_foliage"):
        c, r, h, a = _gen_ivy_leaf_card(512)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=0.90, alpha_arr=a,
                             alpha_threshold=0.36, double_sided=True, use_ao_vc=True, uv_scale=1.0)

    # High-res 1024px Botanical Alpha-Cutout Card Materials!
    if mat_key in ("grape_leaf_card", "grape_leaf", "grape_leaf_warm"):
        c, r, h, a = _gen_grape_leaf_card(1024)
        if mat_key == "grape_leaf_warm":
            c = np.clip(c * np.array([1.18, 1.07, 0.89], dtype=np.float32), 0.0, 1.0)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.05, alpha_arr=a,
                             alpha_threshold=0.38, double_sided=True, use_ao_vc=True, uv_scale=1.0)

    if mat_key in ("cypress_twig_card", "cypress_foliage"):
        c, r, h, a = _gen_cypress_twig_card(512)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=0.85, alpha_arr=a,
                             alpha_threshold=0.36, double_sided=True, use_ao_vc=True, uv_scale=1.0)

    if mat_key in ("olive_twig_card", "olive_foliage"):
        c, r, h, a = _gen_olive_twig_card(512)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=0.85, alpha_arr=a,
                             alpha_threshold=0.36, double_sided=True, use_ao_vc=True, uv_scale=1.0)

    if mat_key in ("pine_twig_card", "pine_foliage"):
        c, r, h, a = _gen_pine_twig_card(512)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=0.85, alpha_arr=a,
                             alpha_threshold=0.36, double_sided=True, use_ao_vc=True, uv_scale=1.0)

    if mat_key == "grape_stem":
        return _make_pbr_mat(mat_key, (0.30, 0.34, 0.16), rough_scalar=0.72, use_ao_vc=True)

    if mat_key == "grape_purple":
        # Deep jewel garnet-indigo Cabernet skin with delicate waxy pruina bloom
        n = _fbm_tile(256, 6, 4, 601)
        n01 = (n - n.min()) / (n.max() - n.min() + 1e-6)
        nb = _fbm_tile(256, 18, 3, 613)
        nb01 = (nb - nb.min()) / (nb.max() - nb.min() + 1e-6)
        c = np.zeros((256, 256, 3), dtype=np.float32)
        c[..., 0] = np.clip(0.14 + 0.10 * n01, 0.14, 0.24)
        c[..., 1] = np.clip(0.03 + 0.05 * nb01, 0.03, 0.08)
        c[..., 2] = np.clip(0.18 + 0.10 * (0.62 * n01 + 0.38 * nb01), 0.18, 0.28)
        r = np.clip(0.18 + 0.26 * nb01, 0.18, 0.46)
        return _make_pbr_mat(mat_key, c, r, None, use_ao_vc=True, uv_scale=1.0)

    if mat_key == "grape_green":
        # Luminous sunlit golden-amber Muscat / Chardonnay translucent fruit skin
        n = _fbm_tile(256, 6, 4, 607)
        n01 = (n - n.min()) / (n.max() - n.min() + 1e-6)
        nb = _fbm_tile(256, 18, 3, 619)
        nb01 = (nb - nb.min()) / (nb.max() - nb.min() + 1e-6)
        c = np.zeros((256, 256, 3), dtype=np.float32)
        c[..., 0] = np.clip(0.50 + 0.14 * n01, 0.50, 0.64)
        c[..., 1] = np.clip(0.58 + 0.10 * (0.70 * n01 + 0.30 * nb01), 0.58, 0.68)
        c[..., 2] = np.clip(0.18 + 0.08 * (0.45 * (1.0 - n01) + 0.55 * nb01), 0.18, 0.26)
        r = np.clip(0.16 + 0.24 * nb01, 0.16, 0.42)
        return _make_pbr_mat(mat_key, c, r, None, use_ao_vc=True, uv_scale=1.0)

    if mat_key == "horse_white":
        c, r, h = _gen_equine_white_coat(512, seed=733)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=0.35, uv_scale=2.4)

    if mat_key == "horse_mane":
        n_fine = _fbm_tile(256, 48, 3, 739)
        y = np.linspace(0, 1, 256, endpoint=False, dtype=np.float32)[:, None]
        x = np.linspace(0, 1, 256, endpoint=False, dtype=np.float32)[None, :]
        strands = np.sin((x * 140.0 + n_fine * 2.5) * math.pi) * 0.5 + 0.5
        c = np.zeros((256, 256, 3), dtype=np.float32)
        c[..., 0] = 0.89 + 0.05 * strands + 0.03 * (n_fine - 0.5)
        c[..., 1] = 0.86 + 0.05 * strands + 0.03 * (n_fine - 0.5)
        c[..., 2] = 0.80 + 0.05 * strands + 0.03 * (n_fine - 0.5)
        r = np.clip(0.46 + 0.14 * (1.0 - strands), 0.38, 0.64)
        h = 0.45 + 0.35 * strands + 0.20 * n_fine
        return _make_pbr_mat(mat_key, np.clip(c, 0, 1), r, h, normal_strength=0.45, uv_scale=2.2)

    if mat_key == "horse_hoof":
        return _make_pbr_mat(mat_key, (0.17, 0.15, 0.13), rough_scalar=0.38, use_ao_vc=True)

    if mat_key == "horse_eye":
        return _make_pbr_mat(mat_key, (0.025, 0.018, 0.015), rough_scalar=0.05, use_ao_vc=False)

    if mat_key == "sheep_wool":
        c, r, h = _gen_sheep_fleece(512, seed=701)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.25, uv_scale=2.6)

    if mat_key == "sheep_face":
        # Velvety short-haired dark Suffolk/Merino sheep face & ear fur
        n_fur = _fbm_tile(256, 56, 3, 719)
        c = np.stack([
            0.18 + 0.05 * n_fur,
            0.155 + 0.045 * n_fur,
            0.135 + 0.04 * n_fur,
        ], axis=-1)
        r = np.clip(0.66 + 0.18 * (1.0 - n_fur), 0.56, 0.86)
        return _make_pbr_mat(mat_key, c, r, n_fur, normal_strength=0.45, uv_scale=3.2)

    if mat_key == "wicker_basket":
        c, r, h = _gen_wood(512, base_c=(0.50, 0.36, 0.20), planks=16, seed=97)
        return _make_pbr_mat(mat_key, c, r, h, normal_strength=1.25, uv_scale=2.0)

    if mat_key == "balloon_primary":
        c, r, h = _gen_balloon_fabric(512, seed=82)
        c *= np.array([0.64, 0.18, 0.17], dtype=np.float32)[None, None, :]
        return _make_pbr_mat(mat_key, np.clip(c, 0, 1), r, h, normal_strength=0.45, uv_scale=1.0)

    if mat_key == "balloon_secondary":
        c, r, h = _gen_balloon_fabric(512, seed=83)
        c *= np.array([0.90, 0.85, 0.74], dtype=np.float32)[None, None, :]
        return _make_pbr_mat(mat_key, np.clip(c, 0, 1), r, h, normal_strength=0.45, uv_scale=1.0)

    if mat_key == "balloon_accent":
        c, r, h = _gen_balloon_fabric(512, seed=84)
        c *= np.array([0.76, 0.57, 0.23], dtype=np.float32)[None, None, :]
        return _make_pbr_mat(mat_key, np.clip(c, 0, 1), r, h, normal_strength=0.45, uv_scale=1.0)

    if mat_key == "burner_flame":
        return _make_pbr_mat(mat_key, (1.0, 0.72, 0.24), rough_scalar=0.2,
                             emissive_rgb=(1.0, 0.62, 0.14), emissive_strength=8.0, use_ao_vc=False)

    if mat_key == "water_basin":
        return _make_pbr_mat(mat_key, (0.14, 0.34, 0.38), rough_scalar=0.06, metallic=0.08, use_ao_vc=False)

    return _make_pbr_mat(mat_key, (0.68, 0.66, 0.63), rough_scalar=0.68, use_ao_vc=True)


# ---------------------------------------------------------------------------
# BMesh Construction & AAA Foliage Normal-Transfer Helpers
# ---------------------------------------------------------------------------

def link_obj(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_mesh_obj(name, bm, mat=None, smooth_angle_deg=None):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj)
    if mat is not None:
        if isinstance(mat, str):
            mat = get_material(mat)
        obj.data.materials.append(mat)
    if smooth_angle_deg is not None:
        apply_smooth_by_angle(obj, smooth_angle_deg)
    return obj


def apply_smooth_by_angle(obj, angle_deg=35.0):
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.polygons) == 0:
        return
    if angle_deg <= 0:
        mesh.polygons.foreach_set("use_smooth", [False] * len(mesh.polygons))
        return
    if angle_deg >= 179.0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    thresh = math.radians(angle_deg)
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        if len(e.link_faces) == 2:
            ang = e.calc_face_angle(0.0)
            e.smooth = (ang < thresh)
        else:
            e.smooth = False
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def transfer_canopy_normals(obj, center_xyz, blend=0.78):
    """AAA SpeedTree/ArchViz technique: blend foliage card normals toward outward
    volumetric canopy dome normal so alpha-cutout branchlets shade softly without planar card seams!"""
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.loops) == 0:
        return
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    c = Vector(center_xyz)
    mat_w = obj.matrix_world
    inv_rot = mat_w.to_3x3().inverted().transposed()
    loop_normals = []
    for poly in mesh.polygons:
        fn = poly.normal
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            wp = mat_w @ mesh.vertices[vi].co
            out_dir = (wp - c)
            out_dir.z *= 0.65
            if out_dir.length < 1e-4:
                out_dir = Vector((0, 0, 1))
            else:
                out_dir.normalize()
            local_out = (inv_rot @ out_dir).normalized()
            n = (fn * (1.0 - blend) + local_out * blend)
            if n.length < 1e-5:
                n = Vector((0, 0, 1))
            else:
                n.normalize()
            loop_normals.append((n.x, n.y, n.z))
    mesh.normals_split_custom_set(loop_normals)


def box_uv_project(obj, scale=1.0):
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or len(mesh.polygons) == 0:
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    mat_w = obj.matrix_world
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            p = mat_w @ loop.vert.co
            if az >= ax and az >= ay:
                u, v = p.x * scale, p.y * scale
            elif ax >= ay and ax >= az:
                u, v = p.y * scale, p.z * scale
            else:
                u, v = p.x * scale, p.z * scale
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()


def add_box(name, size, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, bevel=0.0, subdiv=0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts[:])
    if subdiv > 0:
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=subdiv, use_grid_fill=True)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=35.0 if bevel > 0 else 0.0)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def add_cylinder(name, r_bot, r_top, height, segs=24, loc=(0, 0, 0), rot=(0, 0, 0),
                 mat=None, bevel=0.0, cap=True, smooth_deg=42.0):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=cap, cap_tris=False, segments=segs,
        radius1=r_bot, radius2=r_top, depth=height
    )
    if bevel > 0 and cap:
        rim_edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
        bmesh.ops.bevel(bm, geom=rim_edges, offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=smooth_deg)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def add_lathe(name, profile_rz, segs=28, loc=(0, 0, 0), rot=(0, 0, 0), mat=None,
              smooth_deg=45.0, cap_bottom=True, cap_top=True):
    bm = bmesh.new()
    rings = []
    for r, z in profile_rz:
        if r < 1e-5:
            v = bm.verts.new((0.0, 0.0, z))
            rings.append([v])
        else:
            ring = []
            for i in range(segs):
                a = 2.0 * math.pi * i / segs
                ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
            rings.append(ring)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        if len(r0) == 1 and len(r1) > 1:
            for i in range(segs):
                bm.faces.new((r0[0], r1[(i + 1) % segs], r1[i]))
        elif len(r1) == 1 and len(r0) > 1:
            for i in range(segs):
                bm.faces.new((r0[i], r0[(i + 1) % segs], r1[0]))
        elif len(r0) > 1 and len(r1) > 1:
            for i in range(segs):
                ni = (i + 1) % segs
                bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))

    if cap_bottom and len(rings[0]) > 2:
        bm.faces.new(list(reversed(rings[0])))
    if cap_top and len(rings[-1]) > 2:
        bm.faces.new(rings[-1])

    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=smooth_deg)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def add_arch_block(name, width, depth, height, arch_w, arch_h, segs=16,
                   pointed=False, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, bevel=0.04):
    bm = bmesh.new()
    hw = width * 0.5
    hd = depth * 0.5
    aw = arch_w * 0.5
    spring_z = max(0.05, arch_h - (arch_w * 0.65 if pointed else aw))

    arch_pts = [(aw, 0.0), (aw, spring_z)]
    if pointed:
        for i in range(1, segs // 2):
            t = i / (segs // 2)
            a = t * (math.pi * 0.38)
            x = aw * math.cos(a)
            z = spring_z + (arch_h - spring_z) * math.sin(a) / math.sin(math.pi * 0.38)
            arch_pts.append((x, z))
        arch_pts.append((0.0, arch_h))
        for i in range(segs // 2 - 1, 0, -1):
            t = i / (segs // 2)
            a = t * (math.pi * 0.38)
            x = -aw * math.cos(a)
            z = spring_z + (arch_h - spring_z) * math.sin(a) / math.sin(math.pi * 0.38)
            arch_pts.append((x, z))
    else:
        for i in range(1, segs):
            a = math.pi * i / segs
            arch_pts.append((aw * math.cos(a), spring_z + aw * math.sin(a)))
    arch_pts.extend([(-aw, spring_z), (-aw, 0.0)])

    outer_pts = []
    for x, z in arch_pts:
        if z <= 0.01:
            outer_pts.append((hw if x > 0 else -hw, 0.0))
        elif abs(x) >= aw - 1e-4 and z <= spring_z + 1e-4:
            outer_pts.append((hw if x > 0 else -hw, spring_z))
        else:
            ox = max(-hw, min(hw, x * (hw / max(aw, 0.01))))
            outer_pts.append((ox, height))

    front_in = [bm.verts.new((x, -hd, z)) for x, z in arch_pts]
    front_out = [bm.verts.new((x, -hd, z)) for x, z in outer_pts]
    back_in = [bm.verts.new((x, hd, z)) for x, z in arch_pts]
    back_out = [bm.verts.new((x, hd, z)) for x, z in outer_pts]

    for i in range(len(arch_pts) - 1):
        bm.faces.new((front_in[i], front_out[i], front_out[i + 1], front_in[i + 1]))
        bm.faces.new((back_in[i + 1], back_out[i + 1], back_out[i], back_in[i]))
        bm.faces.new((front_in[i], front_in[i + 1], back_in[i + 1], back_in[i]))
        bm.faces.new((front_out[i + 1], front_out[i], back_out[i], back_out[i + 1]))

    bm.faces.new((front_in[0], back_in[0], back_out[0], front_out[0]))
    bm.faces.new((front_out[-1], back_out[-1], back_in[-1], front_in[-1]))

    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)

    obj = make_mesh_obj(name, bm, mat, smooth_angle_deg=35.0)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def add_tube(name, points_xyzr, segs=8, mat=None, cap=True, smooth_deg=75.0):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    rings = []
    pts = [Vector((p[0], p[1], p[2])) for p in points_xyzr]
    rads = [p[3] for p in points_xyzr]
    prev_n = Vector((1, 0, 0))
    arc_len = [0.0]
    for i in range(1, len(pts)):
        arc_len.append(arc_len[-1] + (pts[i] - pts[i - 1]).length)

    for idx, (p, r) in enumerate(zip(pts, rads)):
        if idx == 0:
            t = (pts[1] - pts[0]).normalized()
        elif idx == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[idx + 1] - pts[idx - 1]).normalized()
        if t.length < 1e-6:
            t = Vector((0, 0, 1))
        n = prev_n - t * prev_n.dot(t)
        if n.length < 1e-4:
            ref = Vector((0, 1, 0)) if abs(t.x) > 0.8 else Vector((1, 0, 0))
            n = ref - t * ref.dot(t)
        n.normalize()
        prev_n = n
        b = t.cross(n).normalized()

        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            offset = (n * math.cos(a) + b * math.sin(a)) * r
            ring.append(bm.verts.new(p + offset))
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        v0 = arc_len[k] * 0.8
        v1 = arc_len[k + 1] * 0.8
        for s in range(segs):
            ns = (s + 1) % segs
            u0 = s / segs
            u1 = (s + 1) / segs
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            f.loops[0][uv_layer].uv = (u0, v0)
            f.loops[1][uv_layer].uv = (u1, v0)
            f.loops[2][uv_layer].uv = (u1, v1)
            f.loops[3][uv_layer].uv = (u0, v1)

    if cap and len(rings) >= 2:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])

    return make_mesh_obj(name, bm, mat, smooth_angle_deg=smooth_deg)


def join_objects(objs, name):
    valid = [o for o in objs if o is not None and o.type == "MESH"]
    if not valid:
        return None
    bpy.ops.object.select_all(action="DESELECT")
    for o in valid:
        o.select_set(True)
    bpy.context.view_layer.objects.active = valid[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(valid) > 1:
        bpy.ops.object.join()
    out = bpy.context.view_layer.objects.active
    out.name = name
    return out


# ---------------------------------------------------------------------------
# Cycles Metal GPU Vertex-AO Baker & GLB Exporter (AUTO preserves PNG Alpha!)
# ---------------------------------------------------------------------------

def apply_architectural_weathering(obj, rgba, ao_gray, ground_z_range=(-2.0, 2.8),
                                   extra_ground_z_bands=None):
    """Apply 500-year-old European ground-splash dampness / olive-moss darkening (x 0.74..0.95
    modulated by 3D noise across z in [-2.0, +2.8m] and optional lower pier bands) plus subtle
    under-eave / arch-soffit rain-shadow patina onto vertex-color 'AO'."""
    mesh = obj.data
    n_loops = len(mesh.loops)
    if n_loops == 0 or rgba.shape[0] != n_loops:
        return

    n_verts = len(mesh.vertices)
    v_co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", v_co)
    v_co = v_co.reshape((n_verts, 3))
    mw = np.array(obj.matrix_world, dtype=np.float32)
    w_co = v_co @ mw[:3, :3].T + mw[:3, 3]

    l_vi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", l_vi)
    lp = w_co[l_vi]
    x, y, z = lp[:, 0], lp[:, 1], lp[:, 2]

    # Seamless isotropic 4-octave 3D procedural noise in [0, 1]
    n_macro = (
        0.50 * np.sin(x * 0.43 + y * 0.37 + z * 0.51 + 1.3)
        + 0.32 * np.cos(x * 0.89 - y * 0.73 + z * 0.67 + 2.7)
        + 0.18 * np.sin(-x * 1.63 + y * 1.41 - z * 1.29 + 4.1)
    ) * 0.5 + 0.5
    n_detail = (
        0.55 * np.sin(x * 2.71 + y * 2.33 - z * 2.17 + 0.7)
        + 0.45 * np.cos(-x * 4.37 + y * 3.89 + z * 3.53 + 3.4)
    ) * 0.5 + 0.5
    n3_raw = 0.60 * n_macro + 0.40 * n_detail
    # Stretch smoothly across [0, 1] so damp/dry contrast spans full 0.74..0.95 range
    noise3d = np.clip((n3_raw - 0.22) / 0.56, 0.0, 1.0)

    def _eval_band_mask(z_low, z_high):
        span = max(0.5, z_high - z_low)
        # Organic uneven capillary creep top edge modulated by 3D macro noise
        z_top_var = z_high - span * 0.28 * (1.0 - n_macro)
        t_up = np.clip((z_top_var - z) / np.maximum(0.35, z_top_var - (z_low + span * 0.30)), 0.0, 1.0)
        t_up = t_up * t_up * (3.0 - 2.0 * t_up)
        # Keep rich dampness through z_low and gentle damp-rock continuation below z_low
        below_t = np.where(z < z_low, np.clip(1.0 - (z_low - z) / 3.8, 0.38, 1.0), 1.0)
        return t_up * below_t

    g_mask = _eval_band_mask(ground_z_range[0], ground_z_range[1])
    if extra_ground_z_bands:
        for zb_low, zb_high in extra_ground_z_bands:
            g_mask = np.maximum(g_mask, _eval_band_mask(zb_low, zb_high))

    # Ground-splash damp-earth & olive-moss darkening: exact 0.74..0.95 at full ground mask
    base_dark = 0.95 - 0.21 * noise3d  # in [0.74, 0.95]
    damp_mul = 1.0 - g_mask * (1.0 - base_dark)

    # Subtle olive-moss tint in damp crevices (n_detail > 0.50) vs warm damp-earth umber
    moss_patch = np.clip((n_detail - 0.44) * 2.2, 0.0, 1.0) * g_mask
    r_ground = np.clip(damp_mul * (1.0 - 0.032 * moss_patch), 0.71, 1.0)
    g_ground = np.clip(damp_mul * (1.0 + 0.034 * moss_patch), 0.74, 1.0)
    b_ground = np.clip(damp_mul * (1.0 - 0.068 * moss_patch), 0.68, 1.0)

    # Under-eave / arch-soffit / corbel overhang rain-shadow patina
    n_polys = len(mesh.polygons)
    p_nrm = np.empty(n_polys * 3, dtype=np.float32)
    p_lstart = np.empty(n_polys, dtype=np.int32)
    p_ltot = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("normal", p_nrm)
    mesh.polygons.foreach_get("loop_start", p_lstart)
    mesh.polygons.foreach_get("loop_total", p_ltot)
    w_nrm = p_nrm.reshape((n_polys, 3)) @ mw[:3, :3].T
    w_nrm /= (np.linalg.norm(w_nrm, axis=1, keepdims=True) + 1e-8)

    loop_nz = np.zeros(n_loops, dtype=np.float32)
    order = np.argsort(p_lstart)
    loop_nz_sorted = np.repeat(w_nrm[order, 2], p_ltot[order])
    if len(loop_nz_sorted) == n_loops:
        loop_nz = loop_nz_sorted

    downward = np.clip((-loop_nz - 0.18) / 0.65, 0.0, 1.0)
    crevice = np.clip((0.62 - ao_gray) / 0.45, 0.0, 1.0) * np.clip((z - 1.5) / 2.5, 0.25, 1.0)
    eave_mask = np.clip(0.70 * downward + 0.35 * crevice, 0.0, 1.0) * (1.0 - 0.65 * g_mask)
    eave_mul = 1.0 - eave_mask * (0.04 + 0.08 * noise3d)  # subtle 0.88..0.96 under-eave patina

    rgba[:, 0] = np.clip(rgba[:, 0] * r_ground * eave_mul, 0.0, 1.0)
    rgba[:, 1] = np.clip(rgba[:, 1] * g_ground * eave_mul, 0.0, 1.0)
    rgba[:, 2] = np.clip(rgba[:, 2] * b_ground * (eave_mul * 0.985), 0.0, 1.0)


def bake_vertex_ao(objs, samples=14, ao_distance=3.5, lift=0.50, warm_tint=(0.02, 0.008, -0.01),
                   ground_weathering=False, extra_ground_z_bands=None):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.render.bake.target = "VERTEX_COLORS"
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False

    if scene.world is None:
        scene.world = bpy.data.worlds.new("AOWorld")
    scene.world.light_settings.distance = ao_distance

    mesh_objs = [o for o in objs if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    for obj in mesh_objs:
        mesh = obj.data
        if "AO" in mesh.color_attributes:
            mesh.color_attributes.remove(mesh.color_attributes["AO"])
        attr = mesh.color_attributes.new(name="AO", type="BYTE_COLOR", domain="CORNER")
        mesh.color_attributes.active_color = attr
        mesh.color_attributes.render_color_index = list(mesh.color_attributes).index(attr)

    for obj in mesh_objs:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        try:
            bpy.ops.object.bake(type="AO")
        except Exception as e:
            print(f"[AO bake fallback on {obj.name}]: {e}")
            continue

        attr = obj.data.color_attributes.get("AO")
        if attr is not None:
            n = len(attr.data)
            buf = np.empty(n * 4, dtype=np.float32)
            attr.data.foreach_get("color", buf)
            rgba = buf.reshape((n, 4))
            ao_gray = rgba[:, 0].copy()
            lifted = lift + (1.0 - lift) * ao_gray
            inv = 1.0 - ao_gray
            rgba[:, 0] = np.clip(lifted + inv * warm_tint[0], 0.0, 1.0)
            rgba[:, 1] = np.clip(lifted + inv * warm_tint[1], 0.0, 1.0)
            rgba[:, 2] = np.clip(lifted + inv * warm_tint[2], 0.0, 1.0)
            rgba[:, 3] = 1.0
            if ground_weathering:
                apply_architectural_weathering(
                    obj, rgba, ao_gray,
                    ground_z_range=(-2.0, 2.8),
                    extra_ground_z_bands=extra_ground_z_bands,
                )
            attr.data.foreach_set("color", rgba.ravel())


def finalize_and_export(objs, glb_filename, uv_scale=1.0, bake_ao=True, ao_distance=3.5,
                        ao_lift=0.50, preview_name=None, preview_elev=22.0,
                        foliage_objs=None, ground_weathering=False,
                        extra_ground_z_bands=None):
    mesh_objs = [o for o in objs if o is not None and o.type == "MESH"]
    fol_mesh_objs = [
        o for o in (foliage_objs or [])
        if o is not None and o.type == "MESH" and len(o.data.polygons) > 0
    ]

    for o in mesh_objs:
        if o.parent is None and not o.name.startswith("PIVOT_"):
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        if not o.data.uv_layers:
            box_uv_project(o, scale=uv_scale)

    if bake_ao:
        # Hide separate alpha-cutout foliage cards during Cycles AO bake so flat quad bounds
        # never cast dark rectangular AO artifacts onto stone walls or onto themselves.
        prev_hide = [fo.hide_render for fo in fol_mesh_objs]
        for fo in fol_mesh_objs:
            fo.hide_render = True
        try:
            bake_vertex_ao(
                mesh_objs, samples=14, ao_distance=ao_distance, lift=ao_lift,
                ground_weathering=ground_weathering,
                extra_ground_z_bands=extra_ground_z_bands,
            )
        finally:
            for fo, ph in zip(fol_mesh_objs, prev_hide):
                fo.hide_render = ph

    all_objs = [o for o in objs if o is not None] + fol_mesh_objs

    if preview_name:
        render_4view_preview(all_objs, os.path.join(PREVIEW_DIR, preview_name), elev_deg=preview_elev)

    bpy.ops.object.select_all(action="DESELECT")
    for o in all_objs:
        o.select_set(True)
    out_path = os.path.join(MODELS_DIR, glb_filename)
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_image_quality=88,
        export_vertex_color="MATERIAL",
    )
    all_meshes = mesh_objs + fol_mesh_objs
    size_kb = os.path.getsize(out_path) / 1024.0
    tris = sum(sum(max(0, len(p.vertices) - 2) for p in o.data.polygons) for o in all_meshes)
    print(f"EXPORTED {glb_filename}: {tris:,} tris, {size_kb:.1f} KB -> {out_path}")
    return out_path


def render_4view_preview(objs, out_png, panel_res=380, elev_deg=22.0):
    scene = bpy.context.scene
    pts = []
    for o in objs:
        if o is not None and o.type == "MESH":
            for corner in o.bound_box:
                pts.append(o.matrix_world @ Vector(corner))
    if not pts:
        return

    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    center = (bmin + bmax) * 0.5
    radius = max(0.5, (bmax - bmin).length * 0.5)

    if scene.world is None:
        scene.world = bpy.data.worlds.new("PreviewWorld")
    scene.world.use_nodes = True
    wn = scene.world.node_tree.nodes
    wl = scene.world.node_tree.links
    wn.clear()
    bg = wn.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.42, 0.45, 0.50, 1.0)
    bg.inputs["Strength"].default_value = 0.95
    wout = wn.new("ShaderNodeOutputWorld")
    wl.new(bg.outputs["Background"], wout.inputs["Surface"])

    sun_data = bpy.data.lights.new("PreviewSun", type="SUN")
    sun_data.energy = 4.0
    sun_data.color = (1.0, 0.88, 0.72)
    sun_obj = bpy.data.objects.new("PreviewSun", sun_data)
    link_obj(sun_obj)
    sun_obj.rotation_euler = (math.radians(62), 0, math.radians(-38))

    fill_data = bpy.data.lights.new("PreviewFill", type="SUN")
    fill_data.energy = 1.1
    fill_data.color = (0.68, 0.80, 1.0)
    fill_obj = bpy.data.objects.new("PreviewFill", fill_data)
    link_obj(fill_obj)
    fill_obj.rotation_euler = (math.radians(45), 0, math.radians(145))

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 45.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    link_obj(cam_obj)
    scene.camera = cam_obj

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 18
    scene.render.resolution_x = panel_res
    scene.render.resolution_y = panel_res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    angles = [35, 125, 215, 305]
    panels = []
    dist = radius * 2.7
    elev = math.radians(elev_deg)
    tmp_path = out_png + ".tmp.png"

    for az_deg in angles:
        az = math.radians(az_deg)
        cam_pos = center + Vector((
            dist * math.cos(elev) * math.cos(az),
            dist * math.cos(elev) * math.sin(az),
            dist * math.sin(elev),
        ))
        cam_obj.location = cam_pos
        direction = center - cam_pos
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = tmp_path
        bpy.ops.render.render(write_still=True)

        img = bpy.data.images.load(tmp_path)
        arr = np.empty(panel_res * panel_res * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        bpy.data.images.remove(img)
        panels.append(arr.reshape((panel_res, panel_res, 4)))

    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    top_row = np.concatenate([panels[0], panels[1]], axis=1)
    bot_row = np.concatenate([panels[2], panels[3]], axis=1)
    grid = np.concatenate([bot_row, top_row], axis=0)

    out_img = bpy.data.images.new("PreviewGrid", width=panel_res * 2, height=panel_res * 2, alpha=True)
    out_img.pixels.foreach_set(np.ascontiguousarray(grid, dtype=np.float32).ravel())
    out_img.filepath_raw = out_png
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)

    for o in (sun_obj, fill_obj, cam_obj):
        bpy.data.objects.remove(o, do_unlink=True)
