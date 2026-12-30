#!/usr/bin/env python3
"""
generate_broken_bridge.py
SECTOR 07 - collapsed concrete highway overpass, arid desert at dusk.

Builds a game-ready glTF 2.0 scene (1 unit = 1 m, Y-up, ground at Y=0) with
trimesh + numpy + Pillow only. Output: broken_bridge_area.glb (+ ./output/ kits).

Textures: auto-downloads 1K CC0 PBR maps and dusk HDRI from Poly Haven API into
./textures/ if missing; falls back to 512x512 procedural maps if offline.
"""
import glob
import json
import os
import urllib.request

import numpy as np
import trimesh
from PIL import Image
from trimesh.transformations import rotation_matrix
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

# ----------------------------------------------------------------- config ---
SEED = 7
INCLUDE_DUST_PLANES = False
EXPORT_MODULES = True
TEX_SIZE = 512
PH_RES = "1k"
TEXTURE_DIR = "./textures"
HDRI_PATH = os.path.join(TEXTURE_DIR, "kloppenheim_02_puresky_1k.hdr")
OUT_FILE = "broken_bridge_area.glb"
OUT_DIR = "./output"

POLY_HAVEN_ASSETS = {
    "desert_mud_dirt": "mud_cracked_dry_03",
    "weathered_concrete": "concrete_wall_008",
    "cracked_asphalt": "asphalt_02",
    "rusted_rebar_steel": "rust_coarse_01",
}
POLY_HAVEN_HDRI = "kloppenheim_02_puresky"

DECK_TOP = 6.5
DECK_THICK = 1.1
DECK_HALF_W = 3.75               # deck width Z = 7.5 m
LEFT_SPAN = (-18.0, -3.5)
RIGHT_SPAN = (2.5, 18.0)

rng = np.random.default_rng(SEED)


# ============================================================ POLY HAVEN ===
def _ph_fetch_json(asset_id):
    url = f"https://api.polyhaven.com/files/{asset_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "sector07-gen/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def _download(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "sector07-gen/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r, open(dest, "wb") as f:
        f.write(r.read())


def download_poly_haven_hdri():
    if os.path.exists(HDRI_PATH) and os.path.getsize(HDRI_PATH) > 10000:
        print(f"  [hdri] cached: {HDRI_PATH}")
        return
    try:
        data = _ph_fetch_json(POLY_HAVEN_HDRI)
        hdri_info = data["hdri"][PH_RES]
        url = hdri_info["hdr"]["url"]
        print(f"  [hdri] downloading {POLY_HAVEN_HDRI} ({PH_RES})...")
        _download(url, HDRI_PATH)
        print(f"  [hdri] saved {HDRI_PATH}")
    except Exception as e:
        print(f"  [hdri] download failed ({e})")


def download_poly_haven_material(mat_name):
    asset_id = POLY_HAVEN_ASSETS.get(mat_name)
    if not asset_id:
        return
    d = os.path.join(TEXTURE_DIR, mat_name)
    if (glob.glob(os.path.join(d, "*diff*"))
            and (glob.glob(os.path.join(d, "*rough*")) or glob.glob(os.path.join(d, "*arm*")))
            and glob.glob(os.path.join(d, "*nor_gl*"))):
        return
    try:
        data = _ph_fetch_json(asset_id)
        for key, suffix in [("Diffuse", "diff"), ("nor_gl", "nor_gl"), ("Rough", "rough"), ("arm", "arm")]:
            if key not in data:
                continue
            res_map = data[key].get(PH_RES) or next(iter(data[key].values()))
            fmt = "jpg" if "jpg" in res_map else "png"
            url = res_map[fmt]["url"]
            dest = os.path.join(d, f"{asset_id}_{suffix}_{PH_RES}.{fmt}")
            if not os.path.exists(dest):
                print(f"  [dl] {mat_name}/{os.path.basename(dest)}")
                _download(url, dest)
    except Exception as e:
        print(f"  [dl] {mat_name} ({asset_id}) failed: {e}")


# ================================================================ TEXTURES ===
def fbm(size, octaves=5, seed=0, base=4):
    r = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        small = r.random((n, n)).astype(np.float32)
        img = Image.fromarray(small, mode="F").resize((size, size), Image.BICUBIC)
        out += amp * np.asarray(img)
        tot += amp
        amp *= 0.5
    out /= tot
    return (out - out.min()) / (np.ptp(out) + 1e-6)


def voronoi_cracks(size, n_pts, seed, width=0.012):
    r = np.random.default_rng(seed)
    pts = r.random((n_pts, 2)).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    d = np.sqrt((xx[..., None] - pts[:, 0]) ** 2 + (yy[..., None] - pts[:, 1]) ** 2)
    d.sort(axis=-1)
    edge = d[..., 1] - d[..., 0]
    return np.clip(1.0 - edge / width, 0, 1)


def height_to_normal(h, strength=4.0):
    gy, gx = np.gradient(h.astype(np.float32))
    nx, ny, nz = -gx * strength, gy * strength, np.ones_like(h)
    l = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    n = np.stack([nx / l, ny / l, nz / l], -1)
    return Image.fromarray(((n * 0.5 + 0.5) * 255).astype(np.uint8), "RGB")


def colorize(t, c0, c1):
    c0, c1 = np.array(c0, np.float32), np.array(c1, np.float32)
    return c0 + (c1 - c0) * t[..., None]


def procedural_maps(name):
    S = TEX_SIZE
    yy = np.mgrid[0:S, 0:S][0].astype(np.float32) / S
    if name == "desert_mud_dirt":
        n = fbm(S, 6, 1)
        mud = np.clip((fbm(S, 3, 2, 2) - 0.55) * 4, 0, 1)
        cracks = voronoi_cracks(S, 70, 3, 0.010) * (0.4 + 0.6 * mud)
        col = colorize(n, (150, 118, 82), (201, 168, 120))
        col = col * (1 - mud[..., None] * 0.45) + np.array([92, 74, 55]) * mud[..., None] * 0.45
        col *= (1 - 0.55 * cracks)[..., None]
        rough = 0.9 + 0.08 * n - 0.15 * mud
        h = n * 0.6 - cracks * 0.8
        metal = 0.0
    elif name == "weathered_concrete":
        n = fbm(S, 6, 11)
        chips = (fbm(S, 4, 12, 8) > 0.78).astype(np.float32)
        soot = np.clip((fbm(S, 3, 13, 2) - 0.65) * 2.5, 0, 1)
        col = colorize(n, (132, 126, 114), (176, 168, 150))
        col = col * (1 - 0.2 * chips[..., None]) * (1 - 0.35 * soot)[..., None]
        rough = 0.82 + 0.15 * n
        h = n * 0.5 - chips * 0.6
        metal = 0.0
    elif name == "cracked_asphalt":
        n = fbm(S, 6, 21)
        grain = np.random.default_rng(22).random((S, S)).astype(np.float32)
        cracks = voronoi_cracks(S, 30, 23, 0.006)
        col = colorize(n * 0.6 + grain * 0.4, (48, 47, 46), (82, 80, 76))
        col *= (1 - 0.6 * cracks)[..., None]
        rough = 0.88 + 0.1 * grain
        h = grain * 0.3 + n * 0.4 - cracks
        metal = 0.0
    elif name == "rusted_rebar_steel":
        n = fbm(S, 6, 31)
        rust = np.clip((fbm(S, 4, 32, 6) - 0.35) * 2, 0, 1)
        col = colorize(n, (52, 48, 46), (78, 72, 68))
        col = col * (1 - rust[..., None]) + colorize(n, (95, 45, 22), (150, 78, 38)) * rust[..., None]
        rough = 0.55 + 0.2 * (rust - 0.5)
        metal = 0.8
        h = n * 0.5 + rust * 0.4
    elif name == "burlap_sandbag":
        xs, ys = np.mgrid[0:S, 0:S].astype(np.float32)
        weave = (np.sin(xs * 0.9) * np.sin(ys * 0.9)) * 0.5 + 0.5
        n = fbm(S, 5, 41)
        col = colorize(weave * 0.4 + n * 0.6, (140, 112, 72), (190, 160, 112))
        rough = np.full((S, S), 0.95, np.float32)
        metal = 0.0
        h = weave * 0.7 + n * 0.3
    else:
        raise ValueError(name)
    base = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB")
    return base, np.clip(rough, 0, 1), metal, height_to_normal(h)


def pack_mr(rough, metal):
    """glTF metallicRoughness: G = roughness, B = metallic."""
    S = rough.shape[0]
    mr = np.zeros((S, S, 3), np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = np.clip(rough * 255, 0, 255).astype(np.uint8)
    mr[..., 2] = int(metal * 255)
    return Image.fromarray(mr, "RGB")


DEFAULT_METAL = {"rusted_rebar_steel": 0.8}


def load_material(name):
    download_poly_haven_material(name)
    d = os.path.join(TEXTURE_DIR, name)

    def find(pat):
        hits = sorted(glob.glob(os.path.join(d, pat)))
        return hits[0] if hits else None

    diff, rgh, arm, nor = find("*diff*"), find("*rough*"), find("*arm*"), find("*nor_gl*")
    if diff and nor and (rgh or arm):
        print(f"  [tex] {name}: Poly Haven maps from {d}")
        base = Image.open(diff).convert("RGB").resize((TEX_SIZE, TEX_SIZE), Image.LANCZOS)
        if rgh:
            rough = np.asarray(Image.open(rgh).convert("L").resize((TEX_SIZE, TEX_SIZE), Image.LANCZOS),
                               np.float32) / 255.0
        else:
            arm_img = np.asarray(Image.open(arm).convert("RGB").resize((TEX_SIZE, TEX_SIZE), Image.LANCZOS),
                                 np.float32) / 255.0
            rough = arm_img[..., 1]  # ARM green channel = roughness
        normal = Image.open(nor).convert("RGB").resize((TEX_SIZE, TEX_SIZE), Image.LANCZOS)
        metal = DEFAULT_METAL.get(name, 0.0)
    else:
        print(f"  [tex] {name}: procedural {TEX_SIZE}x{TEX_SIZE}")
        base, rough, metal, normal = procedural_maps(name)
    return PBRMaterial(name=name, baseColorTexture=base,
                       metallicRoughnessTexture=pack_mr(rough, metal),
                       normalTexture=normal, metallicFactor=1.0, roughnessFactor=1.0)


# ============================================================== GEOMETRY ===
def terrain_height(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float)
    h = 0.09 * np.sin(x * 0.35 + 1.3) * np.cos(z * 0.30) \
        + 0.05 * np.sin(x * 1.1 + z * 0.8) + 0.03 * np.cos(x * 2.2 - z * 1.9)
    # twin tire ruts along Z under the overpass
    road = 0.10 * np.sin(z * 0.12)
    h -= 0.14 * (np.exp(-((x - road - 0.95) / 0.38) ** 2) + np.exp(-((x - road + 0.95) / 0.38) ** 2))
    h = np.clip(h, -0.25, 0.25)
    # smooth distant desert mesa hills around the horizon (120m x 120m terrain)
    dist = np.sqrt(x * x + z * z)
    hill_mask = np.clip((dist - 22.0) / 34.0, 0.0, 1.0) ** 1.8
    mesa = (1.0 + 0.45 * np.sin(np.arctan2(z, x) * 5.0 + 0.7)
            + 0.25 * np.cos(np.arctan2(z, x) * 9.0 - 0.4))
    # gently flatten mesa tops so they read as desert mesas/buttes
    ridge = np.minimum(1.0, np.clip((dist - 24.0) / 18.0, 0.0, 1.2) * 0.9)
    h += hill_mask * 9.5 * mesa * ridge + 0.6 * hill_mask * np.sin(x * 0.18) * np.cos(z * 0.16)
    return h


def uv_triplanar(mesh, scale=0.5):
    m = mesh.copy()
    m.unmerge_vertices()
    v, f, n = m.vertices, m.faces, m.face_normals
    ax = np.argmax(np.abs(n), axis=1)
    uv = np.zeros((len(v), 2))
    for a, cols in enumerate([(2, 1), (0, 2), (0, 1)]):
        idx = f[ax == a].ravel()
        uv[idx] = v[idx][:, cols] * scale
    return m, uv


SCENE = trimesh.Scene()
GROUPS = {"overpass_deck": [], "watchtower": [], "rubble_kit": []}
MATS = {}
_counter = {}


def add(mesh, name, mat, group=None, uv_scale=0.5, smooth=False):
    if smooth:
        m = mesh.copy()
        v = m.vertices
        uv = np.column_stack([v[:, 0], v[:, 2]]) * uv_scale
        _ = m.vertex_normals  # force smooth vertex normals with shared verts
    else:
        m, uv = uv_triplanar(mesh, uv_scale)
    m.visual = TextureVisuals(uv=uv, material=MATS[mat])
    _counter[name] = _counter.get(name, 0) + 1
    node = f"{name}_{_counter[name]:02d}"
    m.metadata["name"] = node
    SCENE.add_geometry(m, node_name=node, geom_name=node)
    if group:
        GROUPS[group].append((node, m))
    return m


def box(ext, center=(0, 0, 0)):
    b = trimesh.creation.box(extents=ext)
    b.apply_translation(center)
    return b


def hull(pts):
    return trimesh.convex.convex_hull(np.asarray(pts))


def bar(p0, p1, r, sections=6):
    return trimesh.creation.cylinder(radius=r, segment=[p0, p1], sections=sections)


# ---------------------------------------------------------------- terrain ---
def build_terrain():
    # 120m x 120m shared-vertex grid with smooth normals fading into desert mesas
    N, L = 96, 120.0
    g = np.linspace(-L / 2, L / 2, N + 1)
    X, Z = np.meshgrid(g, g)
    Y = terrain_height(X, Z)
    verts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    i = np.arange(N)
    a = (i[:, None] * (N + 1) + i[None, :]).ravel()
    b, c, d = a + 1, a + N + 1, a + N + 2
    faces = np.vstack([np.column_stack([a, c, b]), np.column_stack([b, c, d])])
    t = trimesh.Trimesh(verts, faces, process=False)
    t.fix_normals()
    add(t, "terrain_desert", "desert_mud_dirt", uv_scale=0.14, smooth=True)


# --------------------------------------------------------------- overpass ---
def deck_span(x0, x1, gap_end, sign):
    yb = DECK_TOP - DECK_THICK
    solid_end = gap_end - sign * 1.2
    lo, hi = sorted([x0 if sign > 0 else x1, solid_end])
    add(box((hi - lo, DECK_THICK - 0.08, 2 * DECK_HALF_W),
            ((lo + hi) / 2, yb + (DECK_THICK - 0.08) / 2, 0)), "deck_concrete",
        "weathered_concrete", "overpass_deck", uv_scale=0.22)
    add(box((hi - lo, 0.08, 2 * DECK_HALF_W - 0.6), ((lo + hi) / 2, DECK_TOP - 0.04, 0)),
        "deck_asphalt", "cracked_asphalt", "overpass_deck", uv_scale=0.18)
    pts = []
    for z in np.linspace(-DECK_HALF_W, DECK_HALF_W, 6):
        top_reach = 1.2 * rng.uniform(0.6, 1.0)
        bot_reach = 1.2 * rng.uniform(0.1, 0.45)
        pts += [[solid_end, DECK_TOP - 0.08, z], [solid_end, yb, z],
                [solid_end + sign * top_reach, DECK_TOP - rng.uniform(0.08, 0.35), z],
                [solid_end + sign * bot_reach, yb + rng.uniform(0, 0.3), z]]
    add(hull(pts), "deck_fracture", "weathered_concrete", "overpass_deck", uv_scale=0.22)
    for _ in range(int(rng.integers(12, 17))):
        z = rng.uniform(-DECK_HALF_W + 0.3, DECK_HALF_W - 0.3)
        y = rng.uniform(yb + 0.2, DECK_TOP - 0.2)
        p0 = np.array([gap_end - sign * 0.6, y, z])
        p1 = p0 + [sign * rng.uniform(0.7, 1.3), rng.uniform(-0.15, 0.15), rng.uniform(-0.1, 0.1)]
        p2 = p1 + [sign * rng.uniform(0.2, 0.7), -rng.uniform(0.2, 0.9), rng.uniform(-0.4, 0.4)]
        r = rng.uniform(0.018, 0.028)
        add(trimesh.util.concatenate([bar(p0, p1, r), bar(p1, p2, r)]), "rebar",
            "rusted_rebar_steel", "overpass_deck", uv_scale=1.5)


def guardrails():
    zs = [-DECK_HALF_W + 0.2, DECK_HALF_W - 0.2]
    for (x0, x1), sgn in [(LEFT_SPAN, 1), (RIGHT_SPAN, -1)]:
        gap_end = x1 if sgn > 0 else x0
        for z in zs:
            a, b = sorted([x0 if sgn > 0 else x1, gap_end - sgn * rng.uniform(2.0, 3.0)])
            prof = np.array([[a, 0, -0.25], [a, 0, 0.25], [a, 0.35, 0.18], [a, 0.35, -0.18],
                             [a, 0.85, 0.09], [a, 0.85, -0.09]])
            pts = np.vstack([prof, prof + [b - a, 0, 0]]) + [0, DECK_TOP, z]
            add(hull(pts), "guardrail", "weathered_concrete", "overpass_deck", uv_scale=0.25)
            L = rng.uniform(0.8, 1.4)
            frag = hull(np.vstack([prof - [a, 0, 0], prof - [a, 0, 0] + [L, 0, 0]]))
            T = rotation_matrix(rng.uniform(0.25, 0.6) * sgn, [0, 0, 1]) @ \
                rotation_matrix(rng.uniform(-0.2, 0.2), [0, 1, 0])
            frag.apply_transform(T)
            frag.apply_translation([gap_end - sgn * (L + 0.9), DECK_TOP - 0.05, z])
            add(frag, "guardrail_broken", "weathered_concrete", "overpass_deck", uv_scale=0.25)


def pier(x, tilt=0.0, shattered=False):
    yb = DECK_TOP - DECK_THICK
    w, d = 1.6, 4.2
    # beveled base plinth
    p0 = [[sx * (w / 2 + 0.55), 0.0, sz * (d / 2 + 0.55)] for sx in (-1, 1) for sz in (-1, 1)]
    p1 = [[sx * (w / 2 + 0.42), 0.65, sz * (d / 2 + 0.42)] for sx in (-1, 1) for sz in (-1, 1)]
    parts = [hull(p0 + p1)]
    top = yb - 0.8 if not shattered else yb - 2.4
    corners = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            for y in (0.6, top):
                chip = rng.uniform(0, 0.25) if rng.random() < 0.45 else 0.08
                corners.append([sx * (w / 2 - chip), y, sz * (d / 2 - chip * 1.4)])
            corners.append([sx * (w / 2 - 0.14), (0.6 + top) / 2, sz * (d / 2 - 0.14)])
    parts.append(hull(corners))
    if shattered:
        pts = [[sx * w / 2, top, sz * d / 2] for sx in (-1, 1) for sz in (-1, 1)]
        pts += [[rng.uniform(-w / 2, w / 2), top + rng.uniform(0.3, 1.2),
                 rng.uniform(-d / 2, d / 2)] for _ in range(6)]
        parts.append(hull(pts))
    else:
        c0 = [[sx * w / 2, top, sz * d / 2] for sx in (-1, 1) for sz in (-1, 1)]
        c1 = [[sx * (w / 2 + 0.45), top + 0.55, sz * (d / 2 + 0.6)] for sx in (-1, 1) for sz in (-1, 1)]
        c2 = [[sx * (w / 2 + 0.45), yb, sz * (d / 2 + 0.6)] for sx in (-1, 1) for sz in (-1, 1)]
        parts.append(hull(c0 + c1 + c2))
    m = trimesh.util.concatenate(parts)
    m.apply_transform(rotation_matrix(tilt, [0, 0, 1]))
    m.apply_translation([x, terrain_height(x, 0) - 0.15, 0])
    add(m, "pier", "weathered_concrete", "overpass_deck", uv_scale=0.22)


def build_overpass():
    deck_span(LEFT_SPAN[0], LEFT_SPAN[1], LEFT_SPAN[1], +1)
    deck_span(RIGHT_SPAN[0], RIGHT_SPAN[1], RIGHT_SPAN[0], -1)
    guardrails()
    pier(-14.0)
    pier(-7.5)
    pier(5.2, tilt=0.09, shattered=True)
    pier(13.0)


# ------------------------------------------------------------ rubble kit ---
def snap(mesh, x, z, sink=0.15):
    y = terrain_height(x, z)
    mesh.apply_translation([x, y - mesh.bounds[0][1] - sink * mesh.extents[1], z])
    return mesh


def build_rubble():
    slab = box((5.6, 0.9, 7.0))
    slab.apply_transform(rotation_matrix(0.32, [0, 0, 1]) @ rotation_matrix(0.12, [1, 0, 0])
                         @ rotation_matrix(0.15, [0, 1, 0]))
    snap(slab, -0.4, 0.3, sink=0.35)
    add(slab, "fallen_slab", "weathered_concrete", "rubble_kit", uv_scale=0.22)
    add(trimesh.util.concatenate([bar(slab.vertices[i], slab.vertices[i] + [0.3, 0.6, 0.2], 0.022)
                                  for i in range(0, 8, 2)]), "slab_rebar",
        "rusted_rebar_steel", "rubble_kit", uv_scale=1.5)
    # denser layered rubble around pier bases and collapsed slab
    centers = [(-14, 0), (-7.5, 0), (5.2, 0), (5.2, 0), (13, 0), (-0.4, 0.3), (-0.4, 0.3)]
    for k in range(52):
        cx, cz = centers[k % len(centers)]
        ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(1.3, 4.8)
        x, z = cx + np.cos(ang) * rad, cz + np.sin(ang) * rad
        if abs(x) < 1.8 and abs(z) > 4.2:
            x += 2.6 * np.sign(x + 1e-3)
        base_s = rng.uniform(0.2, 0.55) if k > 32 else rng.uniform(0.45, 1.2)
        s = base_s * np.array([1.0, rng.uniform(0.38, 0.78), rng.uniform(0.65, 1.2)])
        pts = (rng.random((int(rng.integers(8, 13)), 3)) - 0.5) * s
        chunk = hull(pts)
        chunk.apply_transform(rotation_matrix(rng.uniform(0, 2 * np.pi), [0, 1, 0]))
        snap(chunk, x, z, sink=0.18)
        is_rock = k % 3 == 0
        add(chunk, "desert_rock" if is_rock else "rubble_chunk",
            "desert_mud_dirt" if is_rock else "weathered_concrete", "rubble_kit", uv_scale=0.45)


# --------------------------------------------------------- tactical cover ---
def jersey_barrier(x, z, yaw):
    L = 3.0
    prof = np.array([[0, -0.3], [0, 0.3], [0.08, 0.3], [0.3, 0.12], [0.81, 0.08],
                     [0.81, -0.08], [0.3, -0.12], [0.08, -0.3]])
    p0 = np.column_stack([np.full(len(prof), -L / 2), prof[:, 0], prof[:, 1]])
    p1 = p0.copy()
    p1[:, 0] = L / 2
    m = hull(np.vstack([p0, p1]))
    m.apply_transform(rotation_matrix(yaw, [0, 1, 0]))
    snap(m, x, z, sink=0.03)
    add(m, "jersey_barrier", "weathered_concrete", uv_scale=0.4)


def sandbag_wall(x, z, yaw):
    bags = []
    for row in range(3):
        for i in range(4 - (row == 2)):
            b = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
            b.apply_scale([0.33, 0.12, 0.2])
            off = (i - (1.5 - 0.5 * (row == 2))) * 0.62 + (0.31 if row == 1 else 0)
            b.apply_translation([off, 0.11 + row * 0.21, rng.uniform(-0.02, 0.02)])
            bags.append(b)
    m = trimesh.util.concatenate(bags)
    m.apply_transform(rotation_matrix(yaw, [0, 1, 0]))
    m.apply_translation([x, terrain_height(x, z), z])
    add(m, "sandbag_barricade", "burlap_sandbag", uv_scale=1.5)


def build_cover():
    for x, z, yaw in [(-2.6, -9, 0.2), (2.8, -11, -0.15), (-2.9, 9.5, 1.4), (3.0, 12, 1.2)]:
        jersey_barrier(x, z, yaw)
    sandbag_wall(-3.5, -5.5, 0.1)
    sandbag_wall(3.6, 6.0, -0.3)


# ------------------------------------------------------------ watchtower ---
def build_watchtower(cx=12.0, cz=8.0):
    g = terrain_height(cx, cz)
    H_PLAT, H_TOP, hw = 4.6, 7.6, 1.5
    parts = []
    legs = [(sx, sz) for sx in (-1, 1) for sz in (-1, 1)]
    # thick structural steel corner legs + concrete footings
    for sx, sz in legs:
        parts.append(bar([sx * (hw + 0.35), -0.4, sz * (hw + 0.35)], [sx * hw, H_TOP - 0.25, sz * hw], 0.13, 8))
        add(box((0.6, 0.45, 0.6), (cx + sx * (hw + 0.35), g - 0.05, cz + sz * (hw + 0.35))),
            "watchtower_footing", "weathered_concrete", "watchtower", uv_scale=0.5)
    # heavy X cross-bracing & horizontal girts
    for (ax, az), (bx, bz) in [(legs[0], legs[1]), (legs[2], legs[3]), (legs[0], legs[2]), (legs[1], legs[3])]:
        for y0, y1 in [(0.3, 2.4), (2.4, H_PLAT)]:
            k0, k1 = 1 + 0.35 / hw * (1 - y0 / H_TOP), 1 + 0.35 / hw * (1 - y1 / H_TOP)
            parts.append(bar([ax * hw * k0, y0, az * hw * k0], [bx * hw * k1, y1, bz * hw * k1], 0.055))
            parts.append(bar([bx * hw * k0, y0, bz * hw * k0], [ax * hw * k1, y1, az * hw * k1], 0.055))
            parts.append(bar([ax * hw * k1, y1, az * hw * k1], [bx * hw * k1, y1, bz * hw * k1], 0.065))
    # elevated platform deck with rim beams
    parts.append(box((2 * hw + 0.7, 0.22, 2 * hw + 0.7), (0, H_PLAT, 0)))
    # solid guard booth lower walls (leaving front-right entry gap at -Z)
    wh, wt = 1.12, 0.12
    parts.append(box((2 * hw + 0.55, wh, wt), (0, H_PLAT + wh / 2 + 0.1, hw + 0.28)))
    parts.append(box((wt, wh, 2 * hw + 0.55), (-hw - 0.28, H_PLAT + wh / 2 + 0.1, 0)))
    parts.append(box((wt, wh, 2 * hw + 0.55), (hw + 0.28, H_PLAT + wh / 2 + 0.1, 0)))
    parts.append(box((1.5, wh, wt), (-hw + 0.45, H_PLAT + wh / 2 + 0.1, -hw - 0.28)))
    # top safety rail on open wall
    parts.append(bar([-hw - 0.28, H_PLAT + 1.15, -hw - 0.28], [hw + 0.28, H_PLAT + 1.15, -hw - 0.28], 0.04))
    # thick beveled corrugated steel roof + fascia
    parts.append(box((2 * hw + 1.3, 0.18, 2 * hw + 1.3), (0, H_TOP - 0.18, 0)))
    roof = hull([[sx * (hw + 0.65), H_TOP - 0.09, sz * (hw + 0.65)] for sx in (-1, 1) for sz in (-1, 1)]
                + [[0, H_TOP + 0.35, 0]])
    parts.append(roof)
    # diagonal steel ladder/stair stringers + treads on -Z side facing entry gap
    for s in (0.45, 1.05):
        parts.append(bar([s, -0.1, -hw - 2.3], [s, H_PLAT + 0.05, -hw - 0.35], 0.055))
    for i in range(11):
        t = (i + 0.5) / 11.0
        y = t * H_PLAT
        zz = (-hw - 2.3) * (1 - t) + (-hw - 0.35) * t
        parts.append(box((0.65, 0.06, 0.24), (0.75, y, zz)))
    # floodlight housing on the -X/-Z rail aimed at the collapsed bridge gap
    fy = H_PLAT + 1.35
    parts.append(bar([-0.85, H_PLAT + 1.1, -hw - 0.28], [-0.85, fy, -hw - 0.28], 0.045))
    lamp = trimesh.creation.cylinder(radius=0.22, height=0.38, sections=12)
    lamp.apply_transform(rotation_matrix(np.pi / 2 + 0.32, [1, 0, 0]))
    lamp.apply_transform(rotation_matrix(-0.55, [0, 1, 0]))
    lamp.apply_translation([-0.85, fy + 0.12, -hw - 0.35])
    parts.append(lamp)

    m = trimesh.util.concatenate(parts)
    m.apply_translation([cx, g, cz])
    add(m, "watchtower_frame", "rusted_rebar_steel", "watchtower", uv_scale=0.6)


# ================================================================== MAIN ===
def main():
    print("SECTOR 07 :: fetching Poly Haven HDRI & PBR materials")
    download_poly_haven_hdri()
    for n in ["desert_mud_dirt", "weathered_concrete", "cracked_asphalt",
              "rusted_rebar_steel", "burlap_sandbag"]:
        MATS[n] = load_material(n)

    print("SECTOR 07 :: building geometry")
    build_terrain()
    build_overpass()
    build_rubble()
    build_cover()
    build_watchtower()

    SCENE.export(OUT_FILE, file_type="glb")
    if EXPORT_MODULES:
        os.makedirs(OUT_DIR, exist_ok=True)
        for g, items in GROUPS.items():
            s = trimesh.Scene()
            for node, m in items:
                s.add_geometry(m, node_name=node, geom_name=node)
            s.export(os.path.join(OUT_DIR, f"{g}.glb"), file_type="glb")
            print(f"  [kit] {OUT_DIR}/{g}.glb  ({len(items)} parts)")

    loaded = trimesh.load(OUT_FILE, force="scene")
    tris = sum(len(loaded.geometry[loaded.graph[n][1]].faces) for n in loaded.graph.nodes_geometry)
    b = loaded.bounds
    print("\n=== VERIFICATION :: broken_bridge_area.glb ===")
    print(f"  file size      : {os.path.getsize(OUT_FILE) / 1024:.1f} KB")
    print(f"  triangles      : {tris:,}  ({'OK' if tris < 40000 else 'OVER BUDGET'} < 40,000)")
    print(f"  bounds min     : {np.round(b[0], 2)}")
    print(f"  bounds max     : {np.round(b[1], 2)}")
    print(f"  extents (m)    : {np.round(loaded.extents, 2)}")
    print(f"  part count     : {len(loaded.graph.nodes_geometry)}")


if __name__ == "__main__":
    main()
