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
    inv_tz: float = 0.0,
    principal=None,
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
        # Maske kenarında (şakak/saç sınırı) sert çizgi olmaması için ~14 px yumuşak sönümleme
        if mask_arr.any() and (~mask_arr).any():
            dist_in = cv2.distanceTransform(mask_arr.astype(np.uint8), cv2.DIST_L2, 3)
            fade_px = max(8.0, min(height, width) * 0.014)
            mask_feather = np.clip(dist_in / fade_px, 0.0, 1.0).reshape(-1)
        mask = mask_arr.reshape(-1)

    camera = verts @ rotation.T
    if inv_tz > 1e-6:
        pp = np.array([width * 0.5, height * 0.5] if principal is None else principal, dtype=np.float32)
        denom = np.maximum(1.0 - np.float32(inv_tz) * camera[:, 2], np.float32(0.25))[:, None]
        pixels = pp + (camera[:, :2] * np.array([scale, -scale], dtype=np.float32) + (offset - pp)) / denom
    else:
        pixels = camera[:, :2] * np.array([scale, -scale], dtype=np.float32) + offset
    facing = normals @ rotation[2]
    z_mid_v = 0.5 * (float(verts[:, 2].min()) + float(verts[:, 2].max()))
    # Kulak arkası / ense bölgesinde (z < z_mid) arka plandaki koyu kıyafet sızmasını önle
    min_facing_v = np.where(verts[:, 2] < z_mid_v, 0.22, 0.12).astype(np.float32)
    vertex_projection = np.column_stack((pixels, -camera[:, 2], facing, min_facing_v))
    depth = np.full(height * width, np.inf, dtype=np.float32)
    for _, _, points, image_index in _projected_rows(atlas, faces, vertex_projection, height, width):
        np.minimum.at(depth, image_index, points[:, 2])

    for y, x, points, image_index in _projected_rows(atlas, faces, vertex_projection, height, width):
        keep = (points[:, 3] > points[:, 4]) & (points[:, 2] <= depth[image_index] + depth_tolerance)
        if mask is not None:
            keep &= mask[image_index]
        eff_facing = points[keep, 3]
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
    """Küçük doku boşluklarını kendi adasının renkleriyle onar, dışa 8 px pay bırak."""
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(surface.astype(np.uint8), connectivity=4)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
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
        # 1) İç delikler: inpaint ile pürüzsüz doldur
        closed = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_CLOSE, kernel,
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        holes = missing & (closed != 0)
        if holes.any():
            source = texture[rows][nearest[0], nearest[1]]
            texture[rows][holes] = cv2.inpaint(source, holes.astype(np.uint8), 3, cv2.INPAINT_TELEA)[holes]
            filled[rows][holes] = True
        # 2) Ada kenarındaki (MORPH_CLOSE'un erişemediği) 1-6 px sınır boşluklarını aynı adadan doldur;
        #    böylece xatlas dikişinde ortalama arka plan rengi sızmaz.
        rim = missing & (~holes) & (dist_k <= 6.0)
        if rim.any():
            texture[rows][rim] = texture[rows][nearest[0][rim], nearest[1][rim]]
            filled[rows][rim] = True
    if surface.any():
        # Tüm boş atlas arka planını en yakın adanın kenar rengiyle (Voronoi) doldur:
        # WebGL mipmap (seviye 2-4) ve JPEG 8x8 bloklarında dikişe kahverengi arka plan sızmasını sıfırlar.
        nearest = distance_transform_edt(~surface, return_distances=False, return_indices=True)
        pad = ~surface
        texture[pad] = texture[nearest[0][pad], nearest[1][pad]]


def blend_textures(verts, faces, atlas: TexelMap, cameras, images, masks, *, flame_idx=None):
    """FitResult kameralarıyla yüz renklerini görünürlük ve bakış açısına göre harmanlar."""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces)
    normals = compute_normals(verts, faces, weld=flame_idx)
    weight_sum = np.zeros(atlas.triangle.shape, dtype=np.float32)
    color_sum = np.zeros((*weight_sum.shape, 3), dtype=np.float32)
    front = None
    front_weight = None
    for camera in sorted(cameras, key=lambda c: c["view"] != "front"):
        view = camera["view"]
        colors = np.zeros(color_sum.shape, dtype=np.uint8)
        weight = np.zeros_like(weight_sum)
        for y, x, rgb, facing in _visible_samples(
            verts, faces, atlas, normals, images[view], rotation=camera["R"],
            scale=camera["s"], offset=camera["t"][:2], depth_tolerance=0.0025, mask=masks[view],
            inv_tz=float(camera.get("inv_tz", 0.0)), principal=camera.get("pp"),
        ):
            colors[y, x] = rgb
            weight[y, x] = np.clip(facing, 0, 1) ** 4
        supported = weight > 0
        if supported.any():
            # Ada kenarında dışarıdaki 0'ların ağırlığı düşürmesini önlemek için normalize blur
            denom = cv2.GaussianBlur(supported.astype(np.float32), (0, 0), 2)
            weight = np.where(supported, cv2.GaussianBlur(weight, (0, 0), 2) / np.maximum(denom, 1e-6), 0.0)
        if view == "front":
            front, front_weight = colors, weight
        elif front is not None:
            colors = _match_overlap(colors, front, (weight > 0.1) & (front_weight > 0.1))
        color_sum += colors * weight[:, :, None]
        weight_sum += weight

    visible = weight_sum > 0
    surface = atlas.triangle >= 0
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
        # şakak, favori ve kulaklar (|x| > 0.62 * yarı-genişlik) 45° yan fotoğraftan pürüzsüz gelsin.
        y, x = np.nonzero(front_weight > 0)
        corners = faces[atlas.triangle[y, x]]
        lateral = (atlas.barycentric[y, x] * verts[corners, 0]).sum(axis=1)
        half_width = max(np.ptp(verts[:, 0]) / 2, 1e-6)
        t = np.clip((0.64 - np.abs(lateral) / half_width) / 0.24, 0, 1)
        alpha = (t*t*(3-2*t) * np.clip(front_weight[y, x] / 0.18, 0, 1))[:, None]
        texture[y, x] = np.rint(front[y, x]*alpha + texture[y, x]*(1-alpha)).astype(np.uint8)
    # Görünmeyen baş arkası/tepesi: kel ten rengi yerine görünen üst saç tonunu doğal geçişle uygula
    # (yalnız saçlı deri ve baş arkası; ön yüzdeki burun deliği/ağız içi dokunulmaz).
    if visible.any() and (~visible & surface).any() and len(verts) > 10:
        sy, sx = np.nonzero(surface)
        sc = faces[atlas.triangle[sy, sx]]
        tex_p = (atlas.barycentric[sy, sx, :, None] * verts[sc]).sum(axis=1)
        tex_y, tex_z = tex_p[:, 1], tex_p[:, 2]
        y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
        y_span = max(y_max - y_min, 1e-6)
        z_mid = 0.5 * (float(verts[:, 2].min()) + float(verts[:, 2].max()))
        vis_surf = visible[sy, sx]
        top_vis = vis_surf & (tex_y > y_min + 0.74 * y_span)
        if top_vis.sum() >= 64:
            top_cols = texture[sy[top_vis], sx[top_vis]].astype(np.float32)
            lum = top_cols @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
            p25, p65 = np.percentile(lum, [25, 65])
            hair_sel = (lum >= p25) & (lum <= p65)
            hair_fill = np.median(top_cols[hair_sel], axis=0) if hair_sel.any() else np.median(top_cols, axis=0)
            is_scalp_or_back = (tex_y > y_min + 0.70 * y_span) | (tex_z < z_mid)
            unseen_s = (~vis_surf) & is_scalp_or_back
            if unseen_s.any():
                uy, ux, u_y = sy[unseen_s], sx[unseen_s], tex_y[unseen_s]
                h_blend = np.clip((u_y - (y_min + 0.48 * y_span)) / (0.14 * y_span), 0.0, 1.0)
                h_blend = (h_blend * h_blend * (3.0 - 2.0 * h_blend))[:, None]
                unseen_rgb = skin_fill[None, :] * (1.0 - h_blend) + hair_fill[None, :] * h_blend
                # Baş arkasında düz plastik görünümü kırmak için çok hafif mat saç dokusu
                grain = np.random.default_rng(0).normal(0.0, 4.5, size=(len(uy), 1)).astype(np.float32) * h_blend
                texture[uy, ux] = np.rint(unseen_rgb + grain).clip(0, 255).astype(np.uint8)
    if visible.any():
        _finish_atlas(texture, visible, surface)
    return texture, visible
