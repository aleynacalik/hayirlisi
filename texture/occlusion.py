"""Burun deliği ve kanat kıvrımı için ortam gölgesini (AO) dokuya işler.

Burun deliğinin içi hiçbir fotoğrafta görünmez. Boşluk doldurma oraya ten rengi
koyar, görüntüleyicinin ışığı da bu yüzeyleri aydınlık, keskin levhalar gibi
gösterir. Kapalı yüzeyleri koyulaştırmak delikleri doğal bir boşluk gibi gösterir.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from texture.glb import compute_normals

RAYS = 64
REACH = 0.02          # metre: bu uzaklıktan ötesindeki engeller gölge sayılmaz
OPEN_AO = 0.6         # bu açıklığın üstü (yanak, burun sırtı) hiç değişmez
CLOSED_AO = 0.15      # bu açıklığın altı en koyu tona iner
DARKEST = 0.22        # en kapalı yüzeyin renk çarpanı


def _hemisphere_dirs(count, seed=0):
    dirs = np.random.default_rng(seed).normal(size=(count, 3))
    return dirs / np.linalg.norm(dirs, axis=1, keepdims=True)


def vertex_openness(verts, faces, region, *, rays=RAYS, reach=REACH):
    """region köşeleri için açıklık: 1 = tam açık, 0 = tamamen kapalı. Diğer köşeler 1.

    Möller-Trumbore ışın-üçgen testi; her köşe için yalnız reach yarıçapındaki üçgenler denenir.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    region = np.flatnonzero(region)
    openness = np.ones(len(verts))
    if not len(region):
        return openness

    normals = compute_normals(verts.astype(np.float32), faces).astype(np.float64)
    tri_all = verts[faces]
    centres = tri_all.mean(1)
    radius = np.linalg.norm(tri_all - centres[:, None], axis=2).max()
    tree = cKDTree(centres)
    base_dirs = _hemisphere_dirs(rays)

    for v in region:
        near = tree.query_ball_point(verts[v], reach + radius)
        tri = tri_all[near]
        origin, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        n = normals[v]
        dirs = base_dirs * np.sign(base_dirs @ n)[:, None]
        cosine = dirs @ n
        start = verts[v] + n * 1e-4
        p = np.cross(dirs[:, None], e2[None])                    # (R, T, 3)
        det = (p * e1[None]).sum(-1)
        valid = np.abs(det) > 1e-12
        inv = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
        s = start - origin
        u = (p * s[None]).sum(-1) * inv
        q = np.cross(s, e1)
        w = (dirs @ q.T) * inv
        t = (e2 * q).sum(-1)[None] * inv
        hit = valid & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-5) & (t < reach)
        openness[v] = 1.0 - (cosine * hit.any(1)).sum() / cosine.sum()

    # Az ışının gürültüsü lekelenmesin: bölgede bir halka komşu ortalaması.
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    n = len(verts)
    ring = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    ring = ((ring + ring.T + sp.eye(n)) > 0).astype(np.float64)
    averaged = (ring @ openness) / np.asarray(ring.sum(1)).ravel()
    openness[region] = averaged[region]
    return openness


def shade_factor(openness):
    """Açıklıktan renk çarpanı: açık yüzey 1, kapalı yüzey DARKEST. Arası smoothstep."""
    t = np.clip((openness - CLOSED_AO) / (OPEN_AO - CLOSED_AO), 0.0, 1.0)
    return DARKEST + (1.0 - DARKEST) * t * t * (3.0 - 2.0 * t)


def apply_occlusion(texture, atlas, faces, factor, *, pad=6):
    """Köşe çarpanlarını teksellere barisentrik dağıtır ve dokuyu koyulaştırır (yerinde).

    faces/factor GLB köşe sırasındadır. Adanın dışındaki pay (pad px) en yakın
    yüzey tekselinin çarpanını alır, böylece mip seviyelerinde açık kenar kalmaz.
    """
    surface = atlas.triangle >= 0
    scale = np.ones(surface.shape, dtype=np.float32)
    y, x = np.nonzero(surface)
    scale[y, x] = (atlas.barycentric[y, x] * factor[faces[atlas.triangle[y, x]]]).sum(1)
    if surface.any() and pad > 0:
        distance, nearest = distance_transform_edt(~surface, return_indices=True)
        border = ~surface & (distance <= pad)
        scale[border] = scale[nearest[0][border], nearest[1][border]]
    dark = scale < 1.0
    texture[dark] = np.rint(texture[dark] * scale[dark, None]).clip(0, 255).astype(np.uint8)
    return texture
