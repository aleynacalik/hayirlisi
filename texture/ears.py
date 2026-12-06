"""Kulak dokusu düzeltmesi.

MediaPipe kulakta nokta vermez; FLAME kulağı kişinin kulağına tam oturmaz ve fotoğraftan izdüşen doku
çoğu zaman saça ya da duvara düşer. Ayrıca fill_head'in orana dayalı kulak koruması FLAME'de hiçbir
köşeye denk gelmez (en geniş yer boyun tabanıdır), bu yüzden görünmeyen kulak saç rengiyle dolar
(siyah kulak). Kulak kepçesi nasion'a göre gerçek konumuyla seçilir; tenden uzak pikseller elenir,
elenen ve görünmeyen kulak pikselleri görünen en yakın kulak dokusundan (yoksa ten renginden) tamamlanır.

Test: python -m unittest texture.test_ears (yapay geometri, gerçek yüz yok)
"""
from __future__ import annotations

import numpy as np

from texture.fill_head import _sample_skin_and_hair_3d

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def ear_vertex_mask(template_verts, nasion_index):
    """FLAME şablonunda kulak kepçesi köşeleri (bool, FLAME sırası). Topoloji sabit: bir kez hesaplanır.

    fill_head'in orana dayalı kulak bölgesi FLAME'de boyun tabanına göre ölçeklendiği için hiçbir köşeye
    denk gelmiyor; burada kulak nasion'a göre gerçek konumuyla seçilir. Yalnız kafatasından dışa çıkan
    kepçe alınır (kulak hizasında kafatası yanı ~73 mm, kepçe dışı >84 mm); kulağın üstü ve arkasındaki
    kafa derisi saç olarak kalır.
    """
    V = np.asarray(template_verts, dtype=np.float64)
    n = V[nasion_index]
    dy, dz = V[:, 1] - n[1], V[:, 2] - n[2]
    return (np.abs(V[:, 0]) > 0.079) & (dy > -0.06) & (dy < -0.002) & (dz < -0.095) & (dz > -0.13)


def fix_ear_texture(texture, visible, verts, faces, atlas, ear_texel_weight, *, max_dist=60.0):
    """Kulak dokusunu düzeltir: tenden uzak görünür pikselleri eler; elenen ve görünmeyen kulak
    piksellerini fotoğrafta görünen en yakın (3D) tene benzer kulak piksellerinden tamamlar, hiç yoksa
    ten rengine boyar ve görünür sayar (fill_head artık onları saçla dolduramaz).

    ear_texel_weight: (H, W) 0..1, kulak köşe maskesinin dokuya izdüşümü (ear_texel_weight()).
    -> (doku, görünürlük, {"ear": kulak pikseli, "gated": elenen, "painted": boyanan})
    """
    tex = np.asarray(texture).copy()
    vis = np.asarray(visible, dtype=bool).copy()
    stats = {"ear": 0, "gated": 0, "painted": 0}
    surface = np.asarray(atlas.triangle >= 0)
    sy, sx = np.nonzero(surface)
    if not len(sy) or not vis.any():
        return tex, vis, stats
    verts = np.asarray(verts, dtype=np.float32)
    corners = np.asarray(faces)[atlas.triangle[sy, sx]]
    pos = (atlas.barycentric[sy, sx, :, None] * verts[corners]).sum(axis=1)
    vis_s = vis[sy, sx]
    y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    y_span, z_span = max(y_max - y_min, 1e-4), max(z_max - z_min, 1e-4)
    z_mid = z_min + 0.48 * z_span
    x_half = max(abs(float(verts[:, 0].min())), abs(float(verts[:, 0].max())), 1e-4)
    skin, _, _, _ = _sample_skin_and_hair_3d(tex, sy, sx, pos, vis_s, y_min, y_span, z_mid, x_half)

    ear = np.asarray(ear_texel_weight)[sy, sx] > 0.5
    stats["ear"] = int(ear.sum())
    if not ear.any():
        return tex, vis, stats
    seen = ear & vis_s
    col = tex[sy[seen], sx[seen]].astype(np.float32)
    lum, skin_lum = col @ LUMA, float(skin @ LUMA)
    # Saç (çok koyu), duvar (çok açık) ya da renkçe tenden uzak
    off = (np.linalg.norm(col - skin[None, :], axis=1) > max_dist) | (lum < 0.55 * skin_lum) | (lum > skin_lum + 55.0)
    stats["gated"] = int(off.sum())
    paint = ear.copy()
    paint[np.flatnonzero(seen)[~off]] = False          # tene benzeyen fotoğraf pikselleri kalır
    stats["painted"] = int(paint.sum())
    py, px = sy[paint], sx[paint]
    good = np.flatnonzero(seen)[~off]                  # fotoğrafta görünen, tene benzeyen kulak pikselleri
    if len(good) >= 32:
        # Görünen kulak dokusunu 3D'de en yakın 8 komşunun ortalamasıyla devam ettir (düz leke olmaz)
        from scipy.spatial import cKDTree
        tree = cKDTree(pos[good])
        _, nn = tree.query(pos[paint], k=min(8, len(good)))
        src = tex[sy[good], sx[good]].astype(np.float32)
        fill = src[nn].mean(axis=1) if nn.ndim == 2 else src[nn]
        # Görünen kısımdan uzaklaştıkça ten rengine yumuşakça yaklaş
        d, _ = tree.query(pos[paint], k=1)
        a = np.clip(d / 0.015, 0.0, 1.0)[:, None]
        fill = fill * (1.0 - a) + skin[None, :] * 0.96 * a
    else:
        fill = np.repeat(skin[None, :] * 0.96, len(py), axis=0)
    tex[py, px] = np.clip(fill, 0, 255).astype(np.uint8)
    vis[py, px] = True
    return tex, vis, stats


def ear_texel_weight(atlas, faces, flame_idx, ear_vmask):
    """Kulak köşe maskesini (FLAME sırası) doku piksellerine barisentrik olarak taşır -> (H, W) 0..1."""
    w = np.zeros(atlas.triangle.shape, np.float32)
    sy, sx = np.nonzero(atlas.triangle >= 0)
    vm = np.asarray(ear_vmask, dtype=np.float32)[np.asarray(flame_idx)]       # GLB köşe sırası
    corners = np.asarray(faces)[atlas.triangle[sy, sx]]
    w[sy, sx] = (atlas.barycentric[sy, sx] * vm[corners]).sum(axis=1)
    return w
