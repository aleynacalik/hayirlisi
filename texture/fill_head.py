"""Görülmeyen kafa üstü, arkası ve boyun altını saç ve ten rengiyle doldurur (K2-2).

Fotoğraflardan yalnızca yüzün ön/yan bölgeleri örneklenir; kafa tepesi, arkası ve
boyun altı görünmez. Bu modül görünen pikselleri hiç bozmadan, alın üstünden
örneklenen saç rengi ve yüz ortasından örneklenen ten rengiyle görünmeyen alanları
yumuşak geçişle doldurur, boyun altında yumuşak sönümleme uygular.

Kullanım:
    from texture.fill_head import fill_head

    filled = fill_head(texture, visible_mask)
    # İsteğe bağlı 3D konum bilgisiyle (daha isabetli alın/arka kafa/boyun ayrımı):
    filled = fill_head(texture, visible_mask, verts=verts, faces=faces, atlas=atlas)

Desen doğrulaması (gerçek yüz yok):
    python -m texture.fill_head
"""
from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom


def _smoothstep(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    if edge1 == edge0:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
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


def _organic_hair_grain(h: int, w: int, seed: int) -> np.ndarray:
    """Düz renk blok hissini kırmak için hafif, pürüzsüz saç doku varyasyonu (-1..+1)."""
    rng = np.random.default_rng(seed)
    gh, gw = max(32, h // 8), max(32, w // 8)
    coarse = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
    # Hafif yönlü (dikey/eğik) yumuşatma -> ince tel dokusu hissi
    coarse = gaussian_filter(coarse, sigma=(2.4, 0.8), mode="wrap")
    std = float(coarse.std())
    if std > 1e-6:
        coarse /= std
    coarse = np.clip(coarse, -2.5, 2.5) / 2.5
    return zoom(coarse, (h / gh, w / gw), order=1)[:h, :w].astype(np.float32)


def _regions_from_3d(
    visible: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    atlas,
    texture: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """3D teksel konumlarından saç/ten rengi, saç maskesi ve boyun sönümünü üretir."""
    h, w = visible.shape
    surface = atlas.triangle >= 0
    pos = np.zeros((h, w, 3), dtype=np.float32)
    sy, sx = np.nonzero(surface)
    corners = faces[atlas.triangle[sy, sx]]
    pos[sy, sx] = (atlas.barycentric[sy, sx, :, None] * verts[corners]).sum(axis=1)

    vis_surf = visible & surface
    if not vis_surf.any():
        vis_surf = visible

    y_vis = pos[:, :, 1][vis_surf]
    z_vis = pos[:, :, 2][vis_surf]
    y_lo, y_hi = float(np.percentile(y_vis, 5)), float(np.percentile(y_vis, 98))
    y_span = max(y_hi - y_lo, 1e-4)
    z_mid = float(np.percentile(z_vis, 45))

    # Saç örneği: görünen yüzün en üst şeridi (alın üstü / saç çizgisi)
    hair_band = vis_surf & (pos[:, :, 1] >= y_hi - 0.16 * y_span)
    skin_band = vis_surf & (pos[:, :, 1] >= y_lo + 0.25 * y_span) & (pos[:, :, 1] <= y_lo + 0.72 * y_span)

    hair_px = texture[hair_band] if hair_band.sum() >= 16 else texture[vis_surf]
    skin_px = texture[skin_band] if skin_band.sum() >= 16 else texture[vis_surf]

    # Alın üstü şeridinde cilt ve saç karışık olabilir: daha koyu %40 dilim saç rengini iyi yakalar
    lum = hair_px.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    dark_cut = np.percentile(lum, 45)
    dark_sel = lum <= dark_cut
    hair_color = np.median(hair_px[dark_sel] if dark_sel.sum() >= 8 else hair_px, axis=0).astype(np.float32)
    skin_color = np.median(skin_px, axis=0).astype(np.float32)

    # Saç maskesi: kafa tepesi (y yüksek) + kafa arkası (z düşük, ense üstü)
    y_all = pos[:, :, 1]
    z_all = pos[:, :, 2]
    crown_w = _smoothstep(y_all, y_lo + 0.68 * y_span, y_lo + 0.92 * y_span)
    back_z = _smoothstep(-z_all, -(z_mid + 0.01), -(z_mid - 0.03))
    above_nape = _smoothstep(y_all, y_lo + 0.08 * y_span, y_lo + 0.35 * y_span)
    hair_w = np.clip(np.maximum(crown_w, back_z * above_nape), 0.0, 1.0)

    # Boyun altı yumuşak sönümleme: en alt %18 şerit yumuşakça koyulaşır
    y_mesh_min = float(verts[:, 1].min())
    neck_fade = 0.38 + 0.62 * _smoothstep(y_all, y_mesh_min, y_mesh_min + 0.18 * y_span)
    return hair_color, skin_color, hair_w, neck_fade


def _regions_from_2d(
    visible: np.ndarray,
    texture: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Yalnız 2D doku ve görünürlük maskesinden saç/ten rengi ve bölgesel maskeleri üretir."""
    h, w = visible.shape
    vy, _ = np.nonzero(visible)
    r_min, r_max = int(vy.min()), int(vy.max())
    r_span = max(r_max - r_min, 1)

    rows = np.arange(h, dtype=np.float32)[:, None]

    # Üst şeritten saç, orta-alt şeritten ten rengi örnekle
    hair_band = visible & (rows <= r_min + 0.18 * r_span)
    skin_band = visible & (rows >= r_min + 0.25 * r_span) & (rows <= r_min + 0.75 * r_span)

    hair_px = texture[hair_band] if hair_band.sum() >= 16 else texture[visible]
    skin_px = texture[skin_band] if skin_band.sum() >= 16 else texture[visible]

    hair_color = np.median(hair_px, axis=0).astype(np.float32)
    skin_color = np.median(skin_px, axis=0).astype(np.float32)

    # Üst yarıya doğru saç, alt yarıya doğru ten/boyun (yumuşak dikey geçiş)
    row_norm = np.broadcast_to(rows / max(h - 1, 1), (h, w))
    top_cut = (r_min + 0.45 * r_span) / max(h - 1, 1)
    hair_w = 1.0 - _smoothstep(row_norm, max(0.0, top_cut - 0.15), min(1.0, top_cut + 0.15))

    # Alt kenarda (boyun altı) yumuşak sönümleme
    neck_start = min(0.95, (r_min + 0.85 * r_span) / max(h - 1, 1))
    neck_fade = 1.0 - 0.55 * _smoothstep(row_norm, neck_start, 1.0)
    return hair_color, skin_color, hair_w, neck_fade


def fill_head(
    texture: np.ndarray,
    visible_mask: np.ndarray,
    *,
    surface_mask: np.ndarray | None = None,
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    atlas=None,
    feather_px: float = 28.0,
    pad_px: int = 6,
    texture_grain: float = 0.04,
    seed: int = 0,
) -> np.ndarray:
    """Görülmeyen kafa üstü, arkası ve boyun altını yumuşak geçişle doldurur.

    Parametreler:
        texture       (H, W, 3) uint8 RGB doku
        visible_mask  (H, W) bool; fotoğraflardan doldurulan pikseller True
        surface_mask  (H, W) bool veya None; UV adalarının içi (yoksa tüm doku)
        verts, faces, atlas  İsteğe bağlı 3D geometri ve TexelMap; verilirse
                      alın üstü / arka kafa / boyun ayrımı 3D konumla yapılır
        feather_px    görünen sınırdan dolgu rengine yumuşak geçiş genişliği (px)
        pad_px        surface_mask dışında bırakılacak kenar payı (px)
        texture_grain saç bölgesinde hafif organik varyasyon şiddeti (0 = kapalı)

    Dönen:
        (H, W, 3) uint8 RGB doldurulmuş doku (görünen pikseller aynen korunur)
    """
    tex = np.asarray(texture)
    if tex.ndim != 3 or tex.shape[2] != 3 or tex.dtype != np.uint8:
        raise ValueError(f"texture (H, W, 3) uint8 RGB olmalı, gelen {tex.dtype} {tex.shape}")

    vis = np.asarray(visible_mask, dtype=bool)
    if vis.shape != tex.shape[:2]:
        raise ValueError(f"visible_mask {tex.shape[:2]} olmalı, gelen {vis.shape}")

    out = tex.copy()
    if not vis.any() or vis.all():
        return out

    h, w = vis.shape
    if surface_mask is None and atlas is not None:
        surface = np.asarray(atlas.triangle >= 0, dtype=bool)
    elif surface_mask is not None:
        surface = np.asarray(surface_mask, dtype=bool)
        if surface.shape != (h, w):
            raise ValueError(f"surface_mask {(h, w)} olmalı, gelen {surface.shape}")
    else:
        surface = np.ones((h, w), dtype=bool)

    use_3d = verts is not None and faces is not None and atlas is not None
    if use_3d:
        hair_color, skin_color, hair_w, neck_fade = _regions_from_3d(
            vis, np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int64), atlas, tex
        )
    else:
        hair_color, skin_color, hair_w, neck_fade = _regions_from_2d(vis, tex)

    # En yakın görünen kenar rengi + uzaklık (görünmeyen alan için)
    dist, nearest = distance_transform_edt(~vis, return_indices=True)
    nearest_rgb = tex[nearest[0], nearest[1]].astype(np.float32)
    edge_smooth = _fast_blur_rgb(nearest_rgb, sigma=max(feather_px * 0.45, 4.0))

    # Sınırdan uzaklaştıkça en yakın kenar renginden hedef saç/ten rengine yumuşak geçiş
    blend = _smoothstep(dist.astype(np.float32), 0.0, max(float(feather_px), 1.0))

    far_rgb = hair_w[:, :, None] * hair_color[None, None, :] + (1.0 - hair_w[:, :, None]) * skin_color[None, None, :]
    if texture_grain > 0.0:
        grain = _organic_hair_grain(h, w, seed)
        # Saç bölgesinde hafif organik pürüz (kenarda 0, içerde yumuşak)
        amp = (texture_grain * 255.0) * (hair_w * blend)
        far_rgb = far_rgb + grain[:, :, None] * amp[:, :, None]

    filled = (1.0 - blend[:, :, None]) * edge_smooth + blend[:, :, None] * far_rgb
    filled *= neck_fade[:, :, None]

    unseen = (~vis) & surface
    out[unseen] = np.rint(np.clip(filled[unseen], 0.0, 255.0)).astype(np.uint8)

    # UV adalarının dışına mipmap sızmasını önleyen kenar payı
    if surface.any() and not surface.all() and pad_px > 0:
        s_dist, s_near = distance_transform_edt(~surface, return_indices=True)
        pad = (~surface) & (s_dist <= pad_px)
        out[pad] = out[s_near[0][pad], s_near[1][pad]]

    return out


# ── Desen dokusuyla doğrulama (gerçek yüz yok) ────────────────────────────────

def _make_pattern_texture(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Yüz içermeyen yapay desen dokusu + ortada görünürlük maskesi üretir."""
    yy, xx = np.mgrid[0:size, 0:size]
    tex = np.full((size, size, 3), 128, dtype=np.uint8)  # görünmeyen alan gri (128)

    # Ortada yapay yüz bölgesi maskesi (elips)
    cy, cx = size * 0.52, size * 0.5
    ry, rx = size * 0.30, size * 0.26
    vis = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0

    # Görünen üst kısım koyu kahve (saç çizgisi deseni), orta/alt kısım sıcak ten deseni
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
        # 1) Görünen pikseller birebir korunmalı
        assert np.array_equal(out[vis], tex[vis]), "görünen pikseller değişmiş"
        # 2) Görünmeyen alanda düz gri (128,128,128) boşluk kalmamalı
        gray_gap = (~vis) & (out[:, :, 0] == 128) & (out[:, :, 1] == 128) & (out[:, :, 2] == 128)
        assert gray_gap.mean() < 1e-4, f"doldurulmamış gri piksel oranı yüksek: {gray_gap.mean():.4f}"
        # 3) Üst görünmeyen alan koyu saç rengine yakın, alt kısım ten/boyun sönümüne yakın olmalı
        top_mean = out[: size // 8, :, :].mean()
        mid_skin = tex[vis].mean()
        assert top_mean < mid_skin * 0.75, f"üst bölge saç rengiyle dolmamış (top={top_mean:.1f}, mid={mid_skin:.1f})"
        # 4) Boyun altı en alt şerit üst boyundan daha koyu (yumuşak sönümleme)
        neck_upper = out[int(size * 0.86), :, :].mean()
        neck_bottom = out[size - 1, :, :].mean()
        assert neck_bottom < neck_upper, "boyun altında yumuşak sönümleme yok"
        print(f"  desen {size}x{size}: süre={dt*1000:.1f} ms, üst_ort={top_mean:.1f}, boyun_alt={neck_bottom:.1f}/{neck_upper:.1f}")

    # Boş ve tam maske kenar durumları çökmemeli
    dummy = np.full((64, 64, 3), 100, dtype=np.uint8)
    assert np.array_equal(fill_head(dummy, np.zeros((64, 64), bool)), dummy)
    assert np.array_equal(fill_head(dummy, np.ones((64, 64), bool)), dummy)

    print("GEÇTİ: fill_head desen testlerini geçti.")


if __name__ == "__main__":
    _self_test()
