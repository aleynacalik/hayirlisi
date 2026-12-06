"""Kulak dokusu ve saç hacmi düzeltmeleri.

1. Kulak: MediaPipe kulakta nokta vermez; FLAME kulağı kişinin kulağına oturmaz ve fotoğraftan izdüşen
   doku çoğu zaman saça ya da duvara düşer (gri leke). Ayrıca fill_head'in kulak koruması FLAME'de hiçbir
   köşeye denk gelmediğinden görünmeyen kulak saç rengiyle dolar (koyu kulak). Kulak nasion'a göre gerçek
   konumuyla seçilir; tenden uzak pikseller elenir, elenen ve görünmeyen kulak ten rengine boyanır.
2. Saç: FLAME kel kafa yüzeyidir. Ön fotoğrafta saçın üst sınırı ile modelin kafatası tepesi
   arasındaki fark (mm) ölçülür; kafa tepesi bu kadar dışa itilir, alın ve şakağa doğru sönümlenir.
   Doku UV'ye bağlı olduğundan saç dokusu yerinde kalır.

Testler yapay veriyle: python -m unittest texture.test_ears_hair
"""
from __future__ import annotations

import numpy as np

from texture.fill_head import _sample_skin_and_hair_3d, _smoothstep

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


def inpaint_lower_face(texture, visible, verts, faces, atlas, y_cut, *, k=8, max_src=200_000):
    """Burnun altındaki ön yüzde (çene, çene altı, dudak çevresi) hiçbir fotoğrafta görünmeyen pikselleri
    3D'de en yakın görünen piksellerin ortalamasıyla doldurur ve görünür sayar.

    blend_textures görünmeyen pikseli düz ten rengiyle başlatır, fill_head ön-alt yüze dokunmaz;
    sakallı çene altında bu düz bir leke olarak görünür. y_cut: bu yüksekliğin altı (metre, kanonik).
    -> (doku, görünürlük, doldurulan piksel sayısı)
    """
    tex = np.asarray(texture).copy()
    vis = np.asarray(visible, dtype=bool).copy()
    sy, sx = np.nonzero(atlas.triangle >= 0)
    if not len(sy) or not vis.any():
        return tex, vis, 0
    verts = np.asarray(verts, dtype=np.float32)
    corners = np.asarray(faces)[atlas.triangle[sy, sx]]
    pos = (atlas.barycentric[sy, sx, :, None] * verts[corners]).sum(axis=1)
    z_mid = 0.5 * (float(verts[:, 2].min()) + float(verts[:, 2].max()))
    region = (pos[:, 1] < y_cut) & (pos[:, 2] > z_mid)
    vis_s = vis[sy, sx]
    src = np.flatnonzero(region & vis_s)
    dst = np.flatnonzero(region & ~vis_s)
    if len(src) < 64 or not len(dst):
        return tex, vis, 0
    if len(src) > max_src:
        src = src[np.random.default_rng(0).choice(len(src), max_src, replace=False)]
    from scipy.spatial import cKDTree
    _, nn = cKDTree(pos[src]).query(pos[dst], k=min(k, len(src)))
    cols = tex[sy[src], sx[src]].astype(np.float32)
    fill = cols[nn].mean(axis=1) if nn.ndim == 2 else cols[nn]
    tex[sy[dst], sx[dst]] = np.clip(fill, 0, 255).astype(np.uint8)
    vis[sy[dst], sx[dst]] = True
    return tex, vis, int(len(dst))


def ear_texel_weight(atlas, faces, flame_idx, ear_vmask):
    """Kulak köşe maskesini (FLAME sırası) doku piksellerine barisentrik olarak taşır -> (H, W) 0..1."""
    w = np.zeros(atlas.triangle.shape, np.float32)
    sy, sx = np.nonzero(atlas.triangle >= 0)
    vm = np.asarray(ear_vmask, dtype=np.float32)[np.asarray(flame_idx)]       # GLB köşe sırası
    corners = np.asarray(faces)[atlas.triangle[sy, sx]]
    w[sy, sx] = (atlas.barycentric[sy, sx] * vm[corners]).sum(axis=1)
    return w


def hair_top_row(rgb, col_lo, col_hi, *, thr=38.0, run=4):
    """Düz arka planlı fotoğrafta [col_lo, col_hi) sütunlarında saçın üst satırı (yoksa None).

    Arka plan rengi üst kenar şeridinden alınır; yukarıdan aşağı, arka plandan `thr` kadar farklı
    `run` ardışık satırın ilki bulunur. Sütunların medyanı döner.
    """
    h, w = rgb.shape[:2]
    col_lo, col_hi = max(0, int(col_lo)), min(w, int(col_hi))
    if col_hi - col_lo < 3:
        return None
    band = rgb[: max(4, h // 40)].reshape(-1, 3).astype(np.float32)
    bg = np.median(band, axis=0)
    diff = np.linalg.norm(rgb[:, col_lo:col_hi].astype(np.float32) - bg, axis=2) > thr   # (h, ncol)
    rows = []
    for c in range(diff.shape[1]):
        d = diff[:, c].astype(np.int32)
        if d.sum() < run:
            continue
        cs = np.convolve(d, np.ones(run, np.int32), mode="valid")
        hit = np.flatnonzero(cs == run)
        if hit.size:
            rows.append(int(hit[0]))
    # Üst şeritte arka plan yoksa (saç kadrajı kesiyorsa) güvenilir değil
    if len(rows) < 0.5 * (col_hi - col_lo) or np.median(rows) <= h // 40:
        return None
    return float(np.median(rows))


def estimate_hair_thickness(verts, cam, rgb, *, max_m=0.035):
    """Ön kamera + ön fotoğraftan kafa tepesindeki saç kalınlığı (metre, 0..max_m) ya da None."""
    R, s, t = np.asarray(cam["R"]), float(cam["s"]), np.asarray(cam["t"])
    P = (np.asarray(verts, dtype=np.float64) @ R.T)[:, :2] * [s, -s] + t[:2]
    u_lo, u_hi = np.percentile(P[:, 0], [2, 98])
    head_w = u_hi - u_lo
    cu = 0.5 * (u_lo + u_hi)
    near = np.abs(P[:, 0] - cu) < 0.12 * head_w
    if not near.any():
        return None
    skull_top = float(P[near, 1].min())
    top = hair_top_row(rgb, cu - 0.1 * head_w, cu + 0.1 * head_w)
    if top is None:
        return None
    return float(np.clip((skull_top - top) / s, 0.0, max_m))


def hair_weights(verts, nasion):
    """Kanonik pozdaki FLAME köşeleri için saç hacmi ağırlığı (0..1): kafa tepesi 1, alın/yüz/boyun 0."""
    V = np.asarray(verts, dtype=np.float64)
    nasion = np.asarray(nasion, dtype=np.float64)
    dy = V[:, 1] - nasion[1]
    # Önde saç çizgisi (nasion'un ~5–9 cm üstü); arkada saç enseye kadar iner ama kısa (fade) — hafif
    front = _smoothstep(dy, 0.050, 0.090)
    back = _smoothstep(nasion[2] - V[:, 2], 0.06, 0.12) * _smoothstep(dy, 0.0, 0.06) * 0.6
    return np.clip(np.maximum(front, back), 0.0, 1.0)


def inflate_hair(verts, normals, weights, thickness):
    """Köşeleri normal yönünde `thickness·weight` kadar dışa iter (FLAME sırası korunur)."""
    return (np.asarray(verts) + np.asarray(normals) * (thickness * np.asarray(weights))[:, None]).astype(np.float32)
