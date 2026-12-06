"""Görülmeyen kafa üstü, arkası ve ense/boyun bölgesini 3D saç dokusuyla tamamlar (K2-2).

Fotoğraflardan yalnızca yüzün ön/yan kısımları örneklenir; kafanın tepesi ve arkası
görünmez. Bu modül:
  1. Görünen üst kafa/şakak piksellerinden ten rengini ayıklayarak kişinin gerçek
     saç tonunu ve doğal açık/koyu kontrastını örnekler.
  2. 2D UV yerine doğrudan kafanın 3D (x, y, z) yüzey koordinatlarında tepeden
     şakaklara ve enseye akan dikişsiz saç dokusu üretir (UV dikişlerinde kırılma olmaz).
  3. Fotoğrafta görünen sınırdan 3D mesafe (cKDTree) ile yumuşak geçiş yapar;
     ense çizgisinde saçtan ten rengine, boyun altında yumuşak sönümlemeye geçer.

Kullanım:
    from texture.fill_head import fill_head

    filled = fill_head(texture, visible_mask, verts=verts, faces=faces, atlas=atlas)

Desen doğrulaması (gerçek yüz yok):
    python -m texture.fill_head
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom
from scipy.spatial import cKDTree


def _rgb_to_lab_f(rgb: np.ndarray) -> np.ndarray:
    """(N, 3) veya (H, W, 3) float/uint8 RGB -> float32 OpenCV Lab."""
    arr = np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr[:, None, :], cv2.COLOR_RGB2LAB)[:, 0, :].astype(np.float32)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)


def _lab_to_rgb_u8(lab: np.ndarray) -> np.ndarray:
    """(N, 3) veya (H, W, 3) float32 OpenCV Lab -> uint8 RGB."""
    arr = np.rint(np.clip(lab, 0, 255)).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr[:, None, :], cv2.COLOR_LAB2RGB)[:, 0, :]
    return cv2.cvtColor(arr, cv2.COLOR_LAB2RGB)


def _smootherstep(x: np.ndarray, edge0, edge1) -> np.ndarray:
    """C2 pürüzsüz geçiş (hem eğim hem eğrilik uçlarda sıfır)."""
    denom = np.asarray(edge1, dtype=np.float32) - np.asarray(edge0, dtype=np.float32)
    safe = np.where(np.abs(denom) < 1e-12, 1.0, denom)
    t = np.clip((x - edge0) / safe, 0.0, 1.0)
    t = np.where(np.abs(denom) < 1e-12, (x >= edge1).astype(np.float32), t)
    return (t * t * t * (t * (t * 6.0 - 15.0) + 10.0)).astype(np.float32)


def _smoothstep(x: np.ndarray, edge0, edge1) -> np.ndarray:
    denom = np.asarray(edge1, dtype=np.float32) - np.asarray(edge0, dtype=np.float32)
    safe = np.where(np.abs(denom) < 1e-12, 1.0, denom)
    t = np.clip((x - edge0) / safe, 0.0, 1.0)
    t = np.where(np.abs(denom) < 1e-12, (x >= edge1).astype(np.float32), t)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _fast_blur_rgb(img: np.ndarray, sigma: float = 12.0, ds: int = 4) -> np.ndarray:
    """Büyük dokularda kenar çizgilenmesini yumuşatmak için hızlı çok ölçekli bulanıklık."""
    h, w = img.shape[:2]
    if min(h, w) < 64 or ds <= 1:
        return np.stack(
            [gaussian_filter(img[:, :, c], sigma=sigma, mode="nearest") for c in range(3)],
            axis=-1,
        )
    small = img[::ds, ::ds].astype(np.float32)
    s_sig = max(sigma / ds, 1.0)
    blurred = np.stack(
        [gaussian_filter(small[:, :, c], sigma=s_sig, mode="nearest") for c in range(3)],
        axis=-1,
    )
    out = np.empty((h, w, 3), dtype=np.float32)
    zy = h / blurred.shape[0]
    zx = w / blurred.shape[1]
    for c in range(3):
        out[:, :, c] = zoom(blurred[:, :, c], (zy, zx), order=1)[:h, :w]
    return out


def _sample_skin_and_hair_3d(
    tex: np.ndarray,
    sy: np.ndarray,
    sx: np.ndarray,
    pos: np.ndarray,
    vis_s: np.ndarray,
    y_min: float,
    y_span: float,
    z_mid: float,
    x_half: float,
    hair_mask_s: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Görünen 3D bölgelerden ten rengini ve (ten renginden ayrılmış) saç paletini çıkarır."""
    px = pos[:, 0]
    py = pos[:, 1]
    pz = pos[:, 2]

    # 1) Ten rengi: yüzün orta bandı, orta parlaklık dilimi (göz/sakal/saç/parlama dışlanır)
    face_band = (
        vis_s
        & (py >= y_min + 0.34 * y_span)
        & (py <= y_min + 0.68 * y_span)
        & (pz >= z_mid)
        & (np.abs(px) <= 0.68 * x_half)
    )
    if hair_mask_s is not None and (face_band & (~hair_mask_s)).sum() >= 64:
        face_band = face_band & (~hair_mask_s)
    skin_src = tex[sy[face_band], sx[face_band]] if face_band.sum() >= 64 else tex[sy[vis_s], sx[vis_s]]
    skin_f = skin_src.astype(np.float32)
    lum_s = skin_f @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    p40, p82 = np.percentile(lum_s, [40, 82])
    mid_s = (lum_s >= p40) & (lum_s <= p82)
    skin_clean = skin_f[mid_s] if mid_s.sum() >= 16 else skin_f
    skin_color = np.median(skin_clean, axis=0).astype(np.float32)
    skin_spread = float(np.linalg.norm(skin_clean - skin_color[None, :], axis=1).std())

    # 2) Saç bölgesi: MediaPipe hair_mask varsa doğrudan gerçek saç piksellerini kullan
    # (kafa arkası fotoğrafı varken percentile(55) ile açık saç tellerini çöpe atıp tepeyi karartmaz!)
    if hair_mask_s is not None and (vis_s & hair_mask_s).sum() >= 64:
        cand = tex[sy[vis_s & hair_mask_s], sx[vis_s & hair_mask_s]].astype(np.float32)
    else:
        hair_band = vis_s & (
            (py >= y_min + 0.72 * y_span)
            | ((py >= y_min + 0.50 * y_span) & (np.abs(px) >= 0.56 * x_half))
        )
        hair_src = tex[sy[hair_band], sx[hair_band]] if hair_band.sum() >= 64 else tex[sy[vis_s], sx[vis_s]]
        hair_f = hair_src.astype(np.float32)
        skin_dist = np.linalg.norm(hair_f - skin_color[None, :], axis=1)
        abs_cut = max(28.0, skin_spread * 2.2)
        if (skin_dist >= abs_cut).sum() >= 64:
            cand = hair_f[skin_dist >= abs_cut]
        else:
            cut = float(np.percentile(skin_dist, 55))
            cand = hair_f[skin_dist >= cut] if (skin_dist >= cut).sum() >= 32 else hair_f

    # Beyaz duvar halesi kaçmışsa aşırı parlak pikselleri dışla
    lum_h = cand @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    p10, p88 = np.percentile(lum_h, [10, 88])
    clean = cand[(lum_h >= p10) & (lum_h <= p88)]
    if len(clean) < 16:
        clean = cand

    hair_base = np.median(clean, axis=0).astype(np.float32)
    hair_dark = np.percentile(clean, 18, axis=0).astype(np.float32)
    hair_light = np.percentile(clean, 82, axis=0).astype(np.float32)

    # Doğal tel kontrastı için alt/üst sınırları dengeli tut (ne düz plastik ne gürültülü)
    hair_dark = np.clip(np.minimum(hair_dark, hair_base - 8.0), np.maximum(6.0, hair_base - 34.0), hair_base)
    hair_light = np.clip(np.maximum(hair_light, hair_base + 7.0), hair_base, np.minimum(245.0, hair_base + 30.0))
    return skin_color, hair_base, hair_dark, hair_light


def _hair_strands_3d(
    pts: np.ndarray,
    center: np.ndarray,
    y_min: float,
    y_span: float,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """3D kafa yüzeyinde tepeden enseye ve şakaklara akan dikişsiz saç dokusu (-1..+1).

    Doğrudan 3D küresel koordinatlarda değerlendirildiği için UV adaları arasında
    hiçbir dikiş kırılması oluşmaz.
    """
    d = pts - center[None, :]
    r = np.linalg.norm(d, axis=1) + 1e-6
    dn = d / r[:, None]

    # Küresel koordinatlar: azimut (arkada 0, yanlarda ±pi/2), yükseklik (tepede +pi/2)
    az = np.arctan2(dn[:, 0], -dn[:, 2]).astype(np.float32)
    el = np.arcsin(np.clip(dn[:, 1], -1.0, 1.0)).astype(np.float32)
    # Tepe kutbunda (|el| -> pi/2) çizgilerin büzülmesini yumuşat
    pole_fade = np.clip(np.cos(el) / 0.35, 0.15, 1.0).astype(np.float32)

    # Hafif doğal dalga / saç akış eğimi
    az_flow = az + 0.032 * np.sin(5.5 * el + 1.8 * az) + 0.014 * np.sin(11.0 * el - 3.7 * az)

    rng = np.random.default_rng(seed)

    # 1) Orta ölçekli saç tutamları (doğal hacim ve gölge geçişi)
    clumps = np.zeros(len(pts), dtype=np.float32)
    for freq, amp in ((13.0, 0.34), (21.0, 0.28), (34.0, 0.22), (47.0, 0.16)):
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        ef = float(rng.uniform(2.0, 4.5))
        ep = float(rng.uniform(0.0, 2.0 * np.pi))
        clumps += amp * np.sin(freq * az_flow + ph) * (0.65 + 0.35 * np.cos(ef * el + ep))

    # 2) İnce yönlü saç telleri (tepeden aşağı uzanan yüksek frekanslı akış)
    strands = np.zeros(len(pts), dtype=np.float32)
    for freq, amp in ((67.0, 0.28), (103.0, 0.24), (151.0, 0.20), (211.0, 0.16), (293.0, 0.12)):
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        ef = float(rng.uniform(3.0, 7.5))
        ep = float(rng.uniform(0.0, 2.0 * np.pi))
        strands += amp * np.sin(freq * az_flow + 0.45 * np.sin(ef * el + ep) + ph)

    # Tepe merkezinde hafif dairesel tüy dokusu (kutup büzülmesini gizler)
    crown_tex = 0.35 * np.sin(95.0 * dn[:, 0] + 65.0 * dn[:, 2]) * np.cos(85.0 * dn[:, 2] - 45.0 * dn[:, 0])

    pattern = (0.48 * clumps + 0.52 * strands) * pole_fade + (1.0 - pole_fade) * crown_tex
    pattern = np.clip(pattern * 1.15, -1.0, 1.0).astype(np.float32)

    # Kafa üstünde hafif doğal ışık, ense/kulak arkasında hafif gölge
    y_norm = np.clip((pts[:, 1] - y_min) / max(y_span, 1e-6), 0.0, 1.0).astype(np.float32)
    shading = (0.86 + 0.20 * _smoothstep(y_norm, 0.35, 0.95)).astype(np.float32)
    return pattern, shading


def _fill_head_3d(
    tex: np.ndarray,
    vis: np.ndarray,
    surface: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    atlas,
    *,
    feather_m: float = 0.036,
    texture_grain: float = 1.0,
    seed: int = 0,
    hair_mask: np.ndarray | None = None,
) -> np.ndarray:
    """3D geometri + TexelMap ile dikişsiz kafa üstü/arkası saç sentezi ve ense geçişi."""
    out = tex.copy()
    sy, sx = np.nonzero(surface)
    if not len(sy):
        return out

    corners = faces[atlas.triangle[sy, sx]]
    pos = (atlas.barycentric[sy, sx, :, None] * verts[corners]).sum(axis=1).astype(np.float32)
    vis_s = vis[sy, sx]
    if not vis_s.any() or vis_s.all():
        return out

    y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    y_span = max(y_max - y_min, 1e-4)
    z_span = max(z_max - z_min, 1e-4)
    z_mid = z_min + 0.48 * z_span
    x_half = max(abs(float(verts[:, 0].min())), abs(float(verts[:, 0].max())), 1e-4)

    hair_mask_s = np.asarray(hair_mask, dtype=bool)[sy, sx] if hair_mask is not None else None
    skin_color, hair_base, hair_dark, hair_light = _sample_skin_and_hair_3d(
        tex, sy, sx, pos, vis_s, y_min, y_span, z_mid, x_half, hair_mask_s=hair_mask_s
    )

    unseen_s = ~vis_s
    uy, ux = sy[unseen_s], sx[unseen_s]
    upos = pos[unseen_s]

    # Yalnız kafa tepesi, şakak arkası ve baş arkası/enseye uygula;
    # ön yüzün ortasındaki görünmeyen iç delikler (burun deliği/ağız) ten renginde kalır.
    front_inner = (upos[:, 2] > z_mid + 0.06 * z_span) & (upos[:, 1] < y_min + 0.70 * y_span) & (np.abs(upos[:, 0]) < 0.62 * x_half)
    apply_mask = ~front_inner
    if not apply_mask.any():
        return out

    ay, ax = uy[apply_mask], ux[apply_mask]
    apos = upos[apply_mask]

    # Doğal kafa saçı + eğrisel ense saç çizgisi + gerçek kafa-bazlı kulak koruması (omuz genişliği hariç!)
    head_v = (verts[:, 1] - y_min) / y_span > 0.45
    x_head = max(abs(float(verts[head_v, 0].min())), abs(float(verts[head_v, 0].max())), 1e-4) if head_v.any() else x_half
    x_hrel = np.clip(np.abs(apos[:, 0]) / x_head, 0.0, 1.2)
    y_rel = (apos[:, 1] - y_min) / y_span
    z_rel = (apos[:, 2] - z_min) / z_span

    x_rel = np.clip(np.abs(apos[:, 0]) / x_half, 0.0, 1.0)
    nape_y = y_min + (0.37 - 0.04 * (x_rel ** 2)) * y_span

    crown_w = _smoothstep(apos[:, 1], y_min + 0.68 * y_span, y_min + 0.82 * y_span)
    back_w = _smoothstep(-apos[:, 2], -(z_mid + 0.03 * z_span), -(z_mid - 0.05 * z_span))
    above_nape = _smoothstep(apos[:, 1], nape_y - 0.04 * y_span, nape_y + 0.05 * y_span)
    hair_w = np.clip(np.maximum(crown_w, back_w * above_nape), 0.0, 1.0).astype(np.float32)

    # Gerçek FLAME kulak kepçesi ve iç kulak çukuru (x_hrel>=0.76, y_rel 0.46..0.68, z_rel 0.345..0.485)
    # hiçbir zaman saç rengiyle boyanmaz.
    ear_x = _smoothstep(x_hrel, 0.75, 0.83)
    ear_y = _smoothstep(y_rel, 0.455, 0.495) * (1.0 - _smoothstep(y_rel, 0.655, 0.695))
    ear_z = _smoothstep(z_rel, 0.335, 0.365) * (1.0 - _smoothstep(z_rel, 0.465, 0.505))
    ear_protect = np.clip(ear_x * ear_y * ear_z, 0.0, 1.0).astype(np.float32)
    hair_w = hair_w * (1.0 - ear_protect)

    # 3D dikişsiz saç telleri sentezi (saç rengi ten rengine çok yakınsa — kel kafa — tel kontrastını otomatik azalt)
    head_center = np.array([0.0, y_min + 0.58 * y_span, z_min + 0.45 * z_span], dtype=np.float32)
    pattern, shading = _hair_strands_3d(apos, head_center, y_min, y_span, seed=seed)
    hair_skin_gap = float(np.linalg.norm(hair_base - skin_color))
    auto_hair_strength = float(np.clip((hair_skin_gap - 12.0) / 28.0, 0.12, 1.0))
    strength = float(np.clip(texture_grain, 0.0, 1.5)) * auto_hair_strength
    pat = np.clip(pattern * strength, -1.0, 1.0)[:, None]

    pos_part = np.maximum(pat, 0.0)
    neg_part = np.maximum(-pat, 0.0)
    hair_rgb = (
        hair_base[None, :]
        + pos_part * (hair_light - hair_base)[None, :]
        + neg_part * (hair_dark - hair_base)[None, :]
    ) * shading[:, None]

    # Ense ve boyun altı yumuşak sönümleme
    neck_fade = (0.58 + 0.42 * _smoothstep(apos[:, 1], y_min, y_min + 0.18 * y_span))[:, None]
    nape_skin = skin_color[None, :] * (0.94 * neck_fade)
    target_rgb = hair_w[:, None] * hair_rgb + (1.0 - hair_w[:, None]) * nape_skin

    # Fotoğrafta görünen sınırdan k=8 ters-mesafe ağırlıklı (IDW) 3D geçiş:
    # sınır piksellerine öncelik vererek 2048 atlasta seyrek örneklemeyi önler.
    unseen_grid = (~vis) & surface
    k_bnd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bnd_vis = vis & (cv2.dilate(unseen_grid.astype(np.uint8), k_bnd) != 0)
    bnd_idx = np.flatnonzero(bnd_vis[sy, sx])
    if len(bnd_idx) >= 64:
        b_step = max(1, len(bnd_idx) // 12000)
        int_idx = np.flatnonzero(vis_s & (~bnd_vis[sy, sx]))
        if len(int_idx):
            i_step = max(1, len(int_idx) // 2000)
            sample_idx = np.concatenate((bnd_idx[::b_step], int_idx[::i_step]))
        else:
            sample_idx = bnd_idx[::b_step]
    else:
        vis_idx = np.flatnonzero(vis_s)
        step = max(1, len(vis_idx) // 10000)
        sample_idx = vis_idx[::step]
    vis_pts = pos[sample_idx]
    vis_rgb = tex[sy[sample_idx], sx[sample_idx]].astype(np.float32)

    tree = cKDTree(vis_pts)
    k_nn = min(8, len(vis_pts))
    dists, nn = tree.query(apos, k=k_nn, workers=-1)
    if k_nn == 1:
        dists = dists[:, None]
        nn = nn[:, None]
    inv_w = 1.0 / ((dists.astype(np.float32) + 0.004) ** 2)
    inv_w /= inv_w.sum(axis=1, keepdims=True)
    edge_rgb = (vis_rgb[nn] * inv_w[:, :, None]).sum(axis=1)
    dist_3d = dists[:, 0].astype(np.float32)

    # Saç bölgesinde kulak/ten kenarının saça sızmasını, boyunda ise koyu yaka sızmasını önle
    edge_to_hair = np.linalg.norm(edge_rgb - hair_base[None, :], axis=1)
    edge_to_skin = np.linalg.norm(edge_rgb - skin_color[None, :], axis=1)
    # Saç bölgesindeki kenar rengi aslında kulak/ten rengiyse doğrudan saç dokusuna geç
    skin_in_hair = hair_w * _smoothstep(edge_to_hair - edge_to_skin, 10.0, 40.0)
    edge_rgb = edge_rgb * (1.0 - skin_in_hair[:, None]) + hair_rgb * skin_in_hair[:, None]

    # Boyun/yaka bölgesinde koyu kıyafet rengi boyuna yayılmasın
    lower_neck = 1.0 - _smoothstep(apos[:, 1], y_min + 0.24 * y_span, y_min + 0.42 * y_span)
    collar_suppress = lower_neck * _smoothstep(edge_to_skin, 25.0, 58.0) * (1.0 - hair_w)
    edge_rgb = edge_rgb * (1.0 - collar_suppress[:, None]) + nape_skin * collar_suppress[:, None]

    # Yumuşak geçiş bandı: geniş (~3.6 cm ≈ 40-50 px @2048) ve Lab uzayında renk denkleştirmeli
    edge_lab = _rgb_to_lab_f(edge_rgb)
    target_lab = _rgb_to_lab_f(target_rgb)

    # Sınır yakınındaki (d < 1.6 cm) görünen kenar Lab tonuna göre sentetik saç/ten tonunu denkleştir
    near_bnd = dist_3d < max(0.016, 0.065 * y_span)
    near_hair = near_bnd & (hair_w > 0.65)
    if near_hair.sum() >= 64:
        shift_h = np.clip(
            np.median(edge_lab[near_hair], axis=0) - np.median(target_lab[near_hair], axis=0),
            [-20.0, -12.0, -12.0],
            [20.0, 12.0, 12.0],
        )
        target_lab = target_lab + (hair_w[:, None] * shift_h[None, :])
    near_skin = near_bnd & (hair_w < 0.25) & (apos[:, 1] > y_min + 0.22 * y_span)
    if near_skin.sum() >= 64:
        shift_s = np.clip(
            np.median(edge_lab[near_skin], axis=0) - np.median(target_lab[near_skin], axis=0),
            [-14.0, -8.0, -8.0],
            [14.0, 8.0, 8.0],
        )
        target_lab = target_lab + ((1.0 - hair_w)[:, None] * shift_s[None, :])

    base_feather = max(float(feather_m), 0.145 * y_span)
    f_dist = base_feather * (1.0 * hair_w + 0.75 * (1.0 - hair_w))
    blend = _smootherstep(dist_3d, 0.0, np.maximum(f_dist, 1e-4))[:, None]

    final_lab = (1.0 - blend) * edge_lab + blend * target_lab
    out[ay, ax] = _lab_to_rgb_u8(final_lab)

    # Tüm boş UV arka planını en yakın yüzey kenarıyla doldur (mipmap sızmasını sıfırlar)
    if surface.any() and not surface.all():
        nearest = distance_transform_edt(~surface, return_distances=False, return_indices=True)
        pad = ~surface
        out[pad] = out[nearest[0][pad], nearest[1][pad]]

    return out


def _organic_hair_grain_2d(h: int, w: int, seed: int) -> np.ndarray:
    """2D yedek mod için hafif yönlü saç dokusu (-1..+1)."""
    rng = np.random.default_rng(seed)
    gh, gw = max(32, h // 8), max(32, w // 8)
    coarse = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
    coarse = gaussian_filter(coarse, sigma=(2.4, 0.8), mode="wrap")
    std = float(coarse.std())
    if std > 1e-6:
        coarse /= std
    coarse = np.clip(coarse, -2.5, 2.5) / 2.5
    return zoom(coarse, (h / gh, w / gw), order=1)[:h, :w].astype(np.float32)


def _fill_head_2d(
    tex: np.ndarray,
    vis: np.ndarray,
    surface: np.ndarray,
    *,
    feather_px: float = 42.0,
    pad_px: int = 6,
    texture_grain: float = 0.04,
    seed: int = 0,
) -> np.ndarray:
    """3D geometri verilmediğinde yalnız 2D doku + maske ile çalışan yedek doldurucu."""
    out = tex.copy()
    h, w = vis.shape
    vy, _ = np.nonzero(vis)
    r_min, r_max = int(vy.min()), int(vy.max())
    r_span = max(r_max - r_min, 1)
    rows = np.arange(h, dtype=np.float32)[:, None]

    hair_band = vis & (rows <= r_min + 0.18 * r_span)
    skin_band = vis & (rows >= r_min + 0.25 * r_span) & (rows <= r_min + 0.75 * r_span)
    hair_color = np.median(tex[hair_band] if hair_band.sum() >= 16 else tex[vis], axis=0).astype(np.float32)
    skin_color = np.median(tex[skin_band] if skin_band.sum() >= 16 else tex[vis], axis=0).astype(np.float32)

    row_norm = np.broadcast_to(rows / max(h - 1, 1), (h, w))
    top_cut = (r_min + 0.45 * r_span) / max(h - 1, 1)
    hair_w = 1.0 - _smoothstep(row_norm, max(0.0, top_cut - 0.15), min(1.0, top_cut + 0.15))
    neck_start = min(0.95, (r_min + 0.85 * r_span) / max(h - 1, 1))
    neck_fade = 1.0 - 0.55 * _smoothstep(row_norm, neck_start, 1.0)

    dist, nearest = distance_transform_edt(~vis, return_indices=True)
    edge_smooth = _fast_blur_rgb(tex[nearest[0], nearest[1]].astype(np.float32), sigma=max(feather_px * 0.45, 4.0))
    blend = _smootherstep(dist.astype(np.float32), 0.0, max(float(feather_px), 1.0))

    far_rgb = hair_w[:, :, None] * hair_color[None, None, :] + (1.0 - hair_w[:, :, None]) * skin_color[None, None, :]
    if texture_grain > 0.0:
        grain = _organic_hair_grain_2d(h, w, seed)
        amp = (texture_grain * 255.0) * (hair_w * blend)
        far_rgb = far_rgb + grain[:, :, None] * amp[:, :, None]

    # Geniş Lab geçişi (30-50 px)
    edge_lab = _rgb_to_lab_f(edge_smooth * neck_fade[:, :, None])
    far_lab = _rgb_to_lab_f(far_rgb * neck_fade[:, :, None])
    filled_lab = (1.0 - blend[:, :, None]) * edge_lab + blend[:, :, None] * far_lab
    filled_u8 = _lab_to_rgb_u8(filled_lab)
    unseen = (~vis) & surface
    out[unseen] = filled_u8[unseen]

    if surface.any() and not surface.all() and pad_px > 0:
        s_dist, s_near = distance_transform_edt(~surface, return_indices=True)
        pad = (~surface) & (s_dist <= pad_px)
        out[pad] = out[s_near[0][pad], s_near[1][pad]]
    return out


def fill_head(
    texture: np.ndarray,
    visible_mask: np.ndarray,
    *,
    surface_mask: np.ndarray | None = None,
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    atlas=None,
    feather_px: float = 42.0,
    feather_m: float = 0.036,
    pad_px: int = 6,
    texture_grain: float = 1.0,
    seed: int = 0,
    hair_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Görülmeyen kafa üstü, arkası ve boyun altını doğal saç ve ten dokusuyla doldurur.

    `verts`, `faces` ve `atlas` verilirse 3D küresel saç akışı ve 3D yumuşak geçiş kullanır;
    verilmezse 2D doku + görünürlük maskesiyle çalışır. Görünen pikseller aynen korunur.
    """
    tex = np.asarray(texture)
    if tex.ndim != 3 or tex.shape[2] != 3 or tex.dtype != np.uint8:
        raise ValueError(f"texture (H, W, 3) uint8 RGB olmalı, gelen {tex.dtype} {tex.shape}")

    vis = np.asarray(visible_mask, dtype=bool)
    if vis.shape != tex.shape[:2]:
        raise ValueError(f"visible_mask {tex.shape[:2]} olmalı, gelen {vis.shape}")

    if not vis.any() or vis.all():
        return tex.copy()

    h, w = vis.shape
    if surface_mask is None and atlas is not None:
        surface = np.asarray(atlas.triangle >= 0, dtype=bool)
    elif surface_mask is not None:
        surface = np.asarray(surface_mask, dtype=bool)
        if surface.shape != (h, w):
            raise ValueError(f"surface_mask {(h, w)} olmalı, gelen {surface.shape}")
    else:
        surface = np.ones((h, w), dtype=bool)

    if verts is not None and faces is not None and atlas is not None:
        return _fill_head_3d(
            tex,
            vis,
            surface,
            np.asarray(verts, dtype=np.float32),
            np.asarray(faces, dtype=np.int64),
            atlas,
            feather_m=feather_m,
            texture_grain=texture_grain,
            seed=seed,
            hair_mask=hair_mask,
        )

    return _fill_head_2d(
        tex,
        vis,
        surface,
        feather_px=feather_px,
        pad_px=pad_px,
        texture_grain=min(texture_grain, 0.06),
        seed=seed,
    )


# ── Desen dokusuyla doğrulama (gerçek yüz yok) ────────────────────────────────

def _make_pattern_texture(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Yüz içermeyen yapay desen dokusu + ortada görünürlük maskesi üretir."""
    yy, xx = np.mgrid[0:size, 0:size]
    tex = np.full((size, size, 3), 128, dtype=np.uint8)

    cy, cx = size * 0.52, size * 0.5
    ry, rx = size * 0.30, size * 0.26
    vis = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0

    top_band = yy < (cy - ry * 0.45)
    checker = (((xx // 16) + (yy // 16)) % 2).astype(np.int16) * 8 - 4
    skin = np.clip(np.array([210, 168, 142])[None, None, :] + checker[:, :, None], 0, 255).astype(np.uint8)
    hair = np.clip(np.array([58, 42, 32])[None, None, :] + checker[:, :, None], 0, 255).astype(np.uint8)

    tex[vis & ~top_band] = skin[vis & ~top_band]
    tex[vis & top_band] = hair[vis & top_band]
    return tex, vis


def _self_test() -> None:
    for size in (512, 2048):
        tex, vis = _make_pattern_texture(size)
        t0 = time.perf_counter()
        out = fill_head(tex, vis)
        dt = time.perf_counter() - t0

        assert out.shape == tex.shape and out.dtype == np.uint8
        assert np.array_equal(out[vis], tex[vis]), "görünen pikseller değişmiş"
        gray_gap = (~vis) & (out[:, :, 0] == 128) & (out[:, :, 1] == 128) & (out[:, :, 2] == 128)
        assert gray_gap.mean() < 1e-4, f"doldurulmamış gri piksel oranı yüksek: {gray_gap.mean():.4f}"
        top_mean = out[: size // 8, :, :].mean()
        mid_skin = tex[vis].mean()
        assert top_mean < mid_skin * 0.75
        neck_upper = out[int(size * 0.86), :, :].mean()
        neck_bottom = out[size - 1, :, :].mean()
        assert neck_bottom < neck_upper
        print(f"  2D desen {size}x{size}: süre={dt*1000:.1f} ms, üst_ort={top_mean:.1f}, boyun={neck_bottom:.1f}/{neck_upper:.1f}")

    dummy = np.full((64, 64, 3), 100, dtype=np.uint8)
    assert np.array_equal(fill_head(dummy, np.zeros((64, 64), bool)), dummy)
    assert np.array_equal(fill_head(dummy, np.ones((64, 64), bool)), dummy)
    print("GEÇTİ: fill_head desen testlerini geçti.")


if __name__ == "__main__":
    _self_test()
