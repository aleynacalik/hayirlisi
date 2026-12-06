"""UV atlası, görünürlük ve fotoğraflardan doku üretimi."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from texture.glb import compute_normals


@dataclass(frozen=True)
class TexelMap:
    triangle: np.ndarray
    barycentric: np.ndarray


def build_texel_map(faces, uv, *, size: int = 2048) -> TexelMap:
    """Doku pikseli merkezlerini üçgenlere ve barisentrik ağırlıklara eşler.

    UV koordinatları glTF gibi sol üstten başlar ve [0, 1] aralığındadır.
    Boş piksellerin üçgen numarası -1'dir. Ortak kenarda ilk üçgen kazanır.
    """
    faces = np.asarray(faces)
    uv = np.asarray(uv, dtype=np.float64)
    if size <= 0:
        raise ValueError("Doku boyutu pozitif olmalı")
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.all((uv >= 0) & (uv <= 1)):
        raise ValueError("UV, [0, 1] aralığında bir (N, 2) dizi olmalı")
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or np.any(faces < 0) or np.any(faces >= len(uv))):
        raise ValueError("Üçgenler geçerli UV köşelerinden oluşan bir (M, 3) dizi olmalı")

    triangle = np.full((size, size), -1, dtype=np.int32)
    barycentric = np.zeros((size, size, 3), dtype=np.float32)
    for index, corners in enumerate(uv[faces] * size - 0.5):
        ax, ay = corners[0]
        (bx, by), (cx, cy) = corners[1:] - corners[0]
        area = bx * cy - by * cx
        if abs(area) < 1e-12:
            continue

        x0, y0 = np.maximum(0, np.ceil(corners.min(axis=0)).astype(int))
        x1, y1 = np.minimum(size - 1, np.floor(corners.max(axis=0)).astype(int))
        if x0 > x1 or y0 > y1:
            continue

        x = np.arange(x0, x1 + 1)[None, :] - ax
        y = np.arange(y0, y1 + 1)[:, None] - ay
        b = (x * cy - y * cx) / area
        c = (bx * y - by * x) / area
        a = 1 - b - c
        region = np.s_[y0:y1 + 1, x0:x1 + 1]
        ids = triangle[region]
        inside = (ids < 0) & (a >= -1e-8) & (b >= -1e-8) & (c >= -1e-8)
        ids[inside] = index
        barycentric[region][inside] = np.column_stack((a[inside], b[inside], c[inside]))

    return TexelMap(triangle, barycentric)


def _projected_rows(atlas, faces, vertex_projection, height, width):
    # Yüksek çözünürlükte bütün teksel/üçgen köşelerini aynı anda belleğe alma.
    for start in range(0, atlas.triangle.shape[0], 64):
        rows = slice(start, start + 64)
        triangles = atlas.triangle[rows]
        y, x = np.nonzero(triangles >= 0)
        weights = atlas.barycentric[rows][y, x]
        corners = faces[triangles[y, x]]
        points = np.einsum("ij,ijk->ik", weights, vertex_projection[corners])
        px, py = points[:, :2].T
        inside = (px >= 0) & (px <= width - 1) & (py >= 0) & (py <= height - 1)
        points = points[inside]
        nearest = np.floor(points[:, :2] + 0.5).astype(np.intp)
        image_index = nearest[:, 1] * width + nearest[:, 0]
        yield y[inside] + start, x[inside], points, image_index


def _sample_rgb(image, pixels):
    base = np.floor(pixels)
    x0, y0 = base.astype(np.intp).T
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    dx, dy = (pixels - base).T[:, :, None]
    top = image[y0, x0] * (1 - dx) + image[y0, x1] * dx
    bottom = image[y1, x0] * (1 - dx) + image[y1, x1] * dx
    return np.rint(top * (1 - dy) + bottom * dy).astype(np.uint8)


def _visible_samples(
    verts,
    faces,
    atlas,
    normals,
    image,
    *,
    rotation,
    scale,
    offset,
    depth_tolerance,
    mask=None,
    min_facing: float = 0.30,
    face_mask=None,
    ear_texels=None,
):
    image = np.asarray(image)
    rotation = np.asarray(rotation, dtype=np.float32)
    offset = np.asarray(offset, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
        raise ValueError("Kaynak görüntü boş olmayan bir RGB uint8 dizi olmalı")
    if rotation.shape != (3, 3) or offset.shape != (2,):
        raise ValueError("Kamera dönüşü (3, 3), piksel ofseti (2,) olmalı")
    if (not np.isfinite(rotation).all() or not np.isfinite(offset).all()
            or not np.isfinite(scale) or scale <= 0
            or not np.isfinite(depth_tolerance) or depth_tolerance < 0):
        raise ValueError("Kamera değerleri ve derinlik toleransı geçersiz")

    height, width = image.shape[:2]
    mask_feather = None
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != (height, width):
            raise ValueError("Yüz maskesi kaynak görüntüyle aynı boyutta olmalı")
        # Maske sınırına yakın ağırlıkları yumuşakça sıfıra indir (kenar bulaşması ve sert çizgiyi engeller)
        if mask_arr.any() and (~mask_arr).any():
            dist_in = cv2.distanceTransform(mask_arr.astype(np.uint8), cv2.DIST_L2, 3)
            fade_px = max(12.0, min(height, width) * 0.018)
            t = np.clip(dist_in / fade_px, 0.0, 1.0)
            mask_feather = (t * t * (3.0 - 2.0 * t)).reshape(-1)
        mask = mask_arr.reshape(-1)

    face_flat = None
    if face_mask is not None and ear_texels is not None:
        fm = np.asarray(face_mask, dtype=bool)
        if fm.shape == (height, width):
            face_flat = fm.reshape(-1)

    camera = verts @ rotation.T
    pixels = camera[:, :2] * np.array([scale, -scale], dtype=np.float32) + offset
    facing = normals @ rotation[2]
    # n·v < min_facing (varsayılan 0.30) olan sıyırma açısındaki tekseller bu görünümden alınmaz
    min_f = float(np.clip(min_facing, 0.0, 0.95))
    vertex_projection = np.column_stack((pixels, -camera[:, 2], facing))
    depth = np.full(height * width, np.inf, dtype=np.float32)
    for _, _, points, image_index in _projected_rows(atlas, faces, vertex_projection, height, width):
        np.minimum.at(depth, image_index, points[:, 2])

    inv_span = 1.0 / max(1.0 - min_f, 1e-4)
    for y, x, points, image_index in _projected_rows(atlas, faces, vertex_projection, height, width):
        keep = (points[:, 3] > min_f) & (points[:, 2] <= depth[image_index] + depth_tolerance)
        if mask is not None:
            keep &= mask[image_index]
        # 3B kulak bölgesine fotoğrafın saç/arka plan pikselleri asla bulaşmasın (yalnız yüz-ten sınıfı kabul)
        if face_flat is not None:
            on_ear = ear_texels[y, x]
            keep &= (~on_ear) | face_flat[image_index]
        # n·v = min_facing sınırında sıfırdan yumuşakça başla -> görünümler arası keskin dikiş oluşmaz
        eff_facing = np.clip((points[keep, 3] - min_f) * inv_span, 0.0, 1.0)
        if mask_feather is not None:
            eff_facing = eff_facing * mask_feather[image_index[keep]]
        yield y[keep], x[keep], _sample_rgb(image, points[keep, :2]), eff_facing


def project_texture(
    verts,
    faces,
    atlas: TexelMap,
    image,
    *,
    rotation,
    scale: float,
    offset,
    flame_idx=None,
    depth_tolerance: float = 0.001,
    fallback_color=(128, 128, 128),
) -> tuple[np.ndarray, np.ndarray]:
    """RGB dokuyu ve görüntüden renk alan doku piksellerinin maskesini döndürür.

    faces, atlası üretirken kullanılan üçgen dizisiyle aynı olmalı. Köşeler metre,
    image RGB uint8. rotation modeli kamera uzayına döndürür: +X sağa, +Y
    yukarı, +Z kameraya doğru. scale piksel/metre, offset model orijininin
    görüntüdeki (x, y) piksel konumudur. depth_tolerance metre cinsindendir.
    """
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces)
    normals = compute_normals(verts, faces, weld=flame_idx)
    visible = np.zeros(atlas.triangle.shape, dtype=bool)
    texture = np.empty((*visible.shape, 3), dtype=np.uint8)
    texture[:] = fallback_color
    for y, x, rgb, _ in _visible_samples(
        verts, faces, atlas, normals, image,
        rotation=rotation, scale=scale, offset=offset, depth_tolerance=depth_tolerance,
        min_facing=0.12,
    ):
        texture[y, x] = rgb
        visible[y, x] = True
    return texture, visible


def _match_overlap(colors, reference, overlap):
    """Lab istatistiklerini aynı yüzey noktalarından ölç; gölgede aşırı kazancı sınırla."""
    samples = np.flatnonzero(overlap)[::4]
    if len(samples) < 32:
        return colors
    lab = cv2.cvtColor(colors, cv2.COLOR_RGB2LAB)
    source = lab.reshape(-1, 3)[samples]
    target = cv2.cvtColor(reference.reshape(-1, 3)[samples, None], cv2.COLOR_RGB2LAB)[:, 0]
    gain = np.clip(target.std(0) / np.maximum(source.std(0), 1), 0.7, 1.4)
    shift = np.clip(target.mean(0) - source.mean(0), -32, 32)
    # Dönüşümü 256 giriş seviyesinde bir kez hesapla.
    center = source.mean(0)
    lut = np.clip((np.arange(256)[:, None] - center) * gain + center + shift, 0, 255)
    return cv2.cvtColor(cv2.LUT(lab, np.rint(lut).astype(np.uint8)[:, None]), cv2.COLOR_LAB2RGB)


def _finish_atlas(texture, seen, surface):
    """Reddedilen küçük/orta doku boşluklarını çevre renginden (inpaint) onar, dışa Voronoi dolgu yap."""
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(surface.astype(np.uint8), connectivity=4)
    # 21x21 elips: n·v < 0.30 veya maske aşındırmasıyla oluşan yüz içi dar boşlukları çevre rengiyle doldurur,
    # büyük görünmeyen baş arkası/tepesi alanlarını ise fill_head'e bırakır.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    filled = seen.copy()
    for label in range(1, count):
        x, y, w, h, _ = boxes[label]
        rows = np.s_[y:y+h, x:x+w]
        island = labels[rows] == label
        known = seen[rows] & island
        if not known.any():
            continue
        missing = island & ~known
        if not missing.any():
            continue
        dist_k, nearest = distance_transform_edt(~known, return_indices=True)
        # 1) İç delikler: çevre renginden Telea inpaint ile pürüzsüz doldur
        closed = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_CLOSE, kernel,
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        holes = missing & (closed != 0)
        if holes.any():
            source = texture[rows][nearest[0], nearest[1]]
            texture[rows][holes] = cv2.inpaint(source, holes.astype(np.uint8), 5, cv2.INPAINT_TELEA)[holes]
            filled[rows][holes] = True
        # 2) Ada kenarındaki 1-8 px sınır boşluklarını aynı adadan doldur (dikişte arka plan sızmasını önler)
        rim = missing & (~holes) & (dist_k <= 8.0)
        if rim.any():
            texture[rows][rim] = texture[rows][nearest[0][rim], nearest[1][rim]]
            filled[rows][rim] = True
    if surface.any():
        # Tüm boş atlas arka planını en yakın adanın kenar rengiyle (Voronoi) doldur:
        # WebGL mipmap (seviye 2-4) ve JPEG 8x8 bloklarında dikişe arka plan sızmasını sıfırlar.
        nearest = distance_transform_edt(~surface, return_distances=False, return_indices=True)
        pad = ~surface
        texture[pad] = texture[nearest[0][pad], nearest[1][pad]]
    return filled


def blend_textures(verts, faces, atlas: TexelMap, cameras, images, masks, *, flame_idx=None, face_masks=None):
    """FitResult kameralarıyla yüz renklerini görünürlük, maske ve bakış açısına göre harmanlar."""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces)
    normals = compute_normals(verts, faces, weld=flame_idx)
    weight_sum = np.zeros(atlas.triangle.shape, dtype=np.float32)
    color_sum = np.zeros((*weight_sum.shape, 3), dtype=np.float32)
    front = None
    front_weight = None

    # Gerçek FLAME kafa-bazlı 3B kulak maskesi (omuz genişliği hariç, iç kulak çukuru + dış kepçe dahil)
    ear_pos_mask = None
    ear_neg_mask = None
    ear_any_mask = None
    has_prof_pos = False
    has_prof_neg = False
    surface = atlas.triangle >= 0
    if len(verts) > 100 and surface.any():
        y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
        z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
        y_span = max(y_max - y_min, 1e-6)
        z_span = max(z_max - z_min, 1e-6)
        head_v = (verts[:, 1] - y_min) / y_span > 0.45
        if head_v.any():
            x_head = max(abs(float(verts[head_v, 0].min())), abs(float(verts[head_v, 0].max())), 1e-6)
        else:
            x_head = max(abs(float(verts[:, 0].min())), abs(float(verts[:, 0].max())), 1e-6)
        sy_e, sx_e = np.nonzero(surface)
        sc_e = faces[atlas.triangle[sy_e, sx_e]]
        p_e = (atlas.barycentric[sy_e, sx_e, :, None] * verts[sc_e]).sum(axis=1)
        y_rel = (p_e[:, 1] - y_min) / y_span
        z_rel = (p_e[:, 2] - z_min) / z_span
        ear_band = (y_rel >= 0.47) & (y_rel <= 0.67) & (z_rel >= 0.348) & (z_rel <= 0.478)
        ear_pos_mask = np.zeros(atlas.triangle.shape, dtype=bool)
        ear_neg_mask = np.zeros(atlas.triangle.shape, dtype=bool)
        pos_sel = ear_band & (p_e[:, 0] >= 0.77 * x_head)
        neg_sel = ear_band & (p_e[:, 0] <= -0.77 * x_head)
        ear_pos_mask[sy_e[pos_sel], sx_e[pos_sel]] = True
        ear_neg_mask[sy_e[neg_sel], sx_e[neg_sel]] = True
        ear_any_mask = ear_pos_mask | ear_neg_mask
        for cam in cameras:
            rx = float(np.asarray(cam["R"])[2, 0])
            if rx >= 0.85:
                has_prof_pos = True
            elif rx <= -0.85:
                has_prof_neg = True

    for camera in sorted(cameras, key=lambda c: c["view"] != "front"):
        view = camera["view"]
        colors = np.zeros(color_sum.shape, dtype=np.uint8)
        weight = np.zeros_like(weight_sum)
        fmask = face_masks.get(view) if face_masks else None
        for y, x, rgb, facing in _visible_samples(
            verts, faces, atlas, normals, images[view], rotation=camera["R"],
            scale=camera["s"], offset=camera["t"][:2], depth_tolerance=0.0025, mask=masks[view],
            min_facing=0.30, face_mask=fmask, ear_texels=ear_any_mask,
        ):
            colors[y, x] = rgb
            weight[y, x] = np.clip(facing, 0, 1) ** 3

        # Kulak kuralı: o tarafın 90° profil fotoğrafı varsa kulağa ön/çapraz fotoğrafı bulaştırma
        if ear_pos_mask is not None:
            rx = float(np.asarray(camera["R"])[2, 0])
            if has_prof_pos and rx < 0.85:
                weight[ear_pos_mask] = 0.0
            if has_prof_neg and rx > -0.85:
                weight[ear_neg_mask] = 0.0

        supported = weight > 0
        if supported.any():
            # Ada kenarında dışarıdaki 0'ların ağırlığı düşürmesini önlemek için normalize blur
            denom = cv2.GaussianBlur(supported.astype(np.float32), (0, 0), 2)
            weight = np.where(supported, cv2.GaussianBlur(weight, (0, 0), 2) / np.maximum(denom, 1e-6), 0.0)
        if view == "front":
            front, front_weight = colors, weight
        elif front is not None:
            # Kafa arkası (back) fotoğrafı ön yüzle örtüşmediği için _match_overlap'tan güvenle geçer
            colors = _match_overlap(colors, front, (weight > 0.1) & (front_weight > 0.1))
        color_sum += colors * weight[:, :, None]
        weight_sum += weight

    visible = weight_sum > 0
    texture = np.empty(color_sum.shape, dtype=np.uint8)
    colors = color_sum[visible] / weight_sum[visible, None]
    # Temel ten rengi: siyah saç/sakaldan koyulaşmaması için parlak orta-üst yüz piksellerinden tahmin et
    if colors.size:
        lum_all = colors @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        p45, p80 = np.percentile(lum_all, [45, 80])
        skin_sel = (lum_all >= p45) & (lum_all <= p80)
        skin_fill = np.median(colors[skin_sel], axis=0).astype(np.float32) if skin_sel.any() else colors.mean(axis=0).astype(np.float32)
    else:
        skin_fill = np.full(3, 128.0, np.float32)
    texture[:] = np.rint(skin_fill).clip(0, 255).astype(np.uint8)
    texture[visible] = np.rint(colors).clip(0, 255).astype(np.uint8)
    if front is not None:
        # Ön görünümde yalnız gerçek orta yüzü (göz, burun, dudak, iç yanak) koru;
        # şakak, favori ve kulaklar (|x| > 0.62 * yarı-genişlik) 45°/profil fotoğraftan pürüzsüz gelsin.
        y, x = np.nonzero(front_weight > 0)
        corners = faces[atlas.triangle[y, x]]
        lateral = (atlas.barycentric[y, x] * verts[corners, 0]).sum(axis=1)
        half_width = max(np.ptp(verts[:, 0]) / 2, 1e-6)
        t = np.clip((0.64 - np.abs(lateral) / half_width) / 0.24, 0, 1)
        alpha = (t*t*(3-2*t) * np.clip(front_weight[y, x] / 0.18, 0, 1))[:, None]
        texture[y, x] = np.rint(front[y, x]*alpha + texture[y, x]*(1-alpha)).astype(np.uint8)

    # Kulak tamamlama: fotoğrafta saç/sıyırma nedeniyle reddedilen kulak dış kenarı veya iç kulak çukuru
    # siyah saçla dolmak yerine kulağın kendi temiz ten tonuyla yumuşakça tamamlanır.
    if ear_any_mask is not None and visible.any():
        for em in (ear_pos_mask, ear_neg_mask):
            ear_missing = em & (~visible)
            if not ear_missing.any():
                continue
            ear_known = em & visible
            if ear_known.sum() >= 32:
                ey, ex = np.nonzero(em)
                y0, y1 = max(0, int(ey.min()) - 4), min(texture.shape[0], int(ey.max()) + 5)
                x0, x1 = max(0, int(ex.min()) - 4), min(texture.shape[1], int(ex.max()) + 5)
                sl = np.s_[y0:y1, x0:x1]
                sub_known = ear_known[sl]
                sub_miss = ear_missing[sl]
                dist_e, near_e = distance_transform_edt(~sub_known, return_indices=True)
                ear_skin_med = np.median(texture[ear_known].astype(np.float32), axis=0)
                nearest_rgb = texture[sl][near_e[0], near_e[1]].astype(np.float32)
                # Yakında gerçek kulak rengini koru, uzaklaştıkça kulağın kendi medyan ten tonuna yumuşakça erit
                t_e = np.clip(dist_e / 18.0, 0.0, 1.0)
                t_e = (t_e * t_e * (3.0 - 2.0 * t_e))[:, :, None]
                blended_ear = nearest_rgb * (1.0 - t_e) + ear_skin_med[None, None, :] * t_e
                texture[sl][sub_miss] = np.rint(np.clip(blended_ear[sub_miss], 0, 255)).astype(np.uint8)
                visible[ear_missing] = True
            else:
                texture[ear_missing] = np.rint(np.clip(skin_fill * 0.94, 0, 255)).astype(np.uint8)
                visible[ear_missing] = True

    if visible.any():
        visible = _finish_atlas(texture, visible, surface)
    return texture, visible
