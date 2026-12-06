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


def _smoothstep(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _rgb_to_lab_flat(rgb_u8: np.ndarray) -> np.ndarray:
    n = len(rgb_u8)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    out = np.empty((n, 3), dtype=np.float32)
    for i in range(0, n, 16384):
        sl = slice(i, min(i + 16384, n))
        out[sl] = cv2.cvtColor(rgb_u8[sl, None, :], cv2.COLOR_RGB2LAB)[:, 0, :]
    return out


def _lab_to_rgb_flat(lab_f: np.ndarray) -> np.ndarray:
    n = len(lab_f)
    if n == 0:
        return np.empty((0, 3), dtype=np.uint8)
    u8 = np.rint(np.clip(lab_f, 0.0, 255.0)).astype(np.uint8)
    out = np.empty((n, 3), dtype=np.uint8)
    for i in range(0, n, 16384):
        sl = slice(i, min(i + 16384, n))
        out[sl] = cv2.cvtColor(u8[sl, None, :], cv2.COLOR_LAB2RGB)[:, 0, :]
    return out


def _robust_lab_stats(
    lab: np.ndarray, *, lum_lo: float = 10.0, lum_hi: float = 90.0, max_samples: int = 8192
) -> tuple[np.ndarray, np.ndarray] | None:
    n = len(lab)
    if n < 64:
        return None
    s = lab[::max(1, n // max_samples)]
    lo, hi = np.percentile(s[:, 0], [lum_lo, lum_hi])
    keep = (s[:, 0] >= lo) & (s[:, 0] <= hi)
    if keep.sum() >= 32:
        s = s[keep]
    p16, med, p84 = np.percentile(s, [16.0, 50.0, 84.0], axis=0)
    std = np.maximum(0.5 * (p84 - p16), 1e-3).astype(np.float32)
    return med.astype(np.float32), std


def _blend_stats(a, b, w_a: float):
    if a is None:
        return b
    if b is None:
        return a
    w_b = 1.0 - w_a
    return (w_a * a[0] + w_b * b[0], w_a * a[1] + w_b * b[1])


def _lab_transfer_params(src, tgt, *, gain_lo, gain_hi, shift_max, std_floor=(6.0, 2.5, 2.5)):
    if src is None or tgt is None:
        return None
    mu_s, std_s = src
    mu_t, std_t = tgt
    gain = np.clip(
        std_t / np.maximum(std_s, np.asarray(std_floor, np.float32)),
        np.asarray(gain_lo, np.float32),
        np.asarray(gain_hi, np.float32),
    )
    shift = np.clip(mu_t - mu_s, -np.asarray(shift_max, np.float32), np.asarray(shift_max, np.float32))
    return mu_s, gain, shift


def _apply_affine_lab(lab: np.ndarray, params) -> np.ndarray:
    if params is None:
        return lab
    mu_s, gain, shift = params
    return np.clip((lab - mu_s) * gain + (mu_s + shift), 0.0, 255.0)


def _view_tier(cam) -> int:
    view = cam["view"]
    if view == "front":
        return 0
    rz = float(np.asarray(cam["R"])[2, 2])
    rx = abs(float(np.asarray(cam["R"])[2, 0]))
    if view == "back" or rz <= -0.5:
        return 3
    if view in ("right90", "left90", "right_side", "left_side") or cam.get("silhouette") or rx >= 0.92:
        return 2
    return 1


def _inward_edge_ramp(supported: np.ndarray, surface: np.ndarray, feather_px: float) -> np.ndarray:
    """UV ada dışına (~surface) düşmeden, yalnız görünüm desteğinin yüzey içi sınırından içe C1 rampa üretir."""
    if feather_px <= 1.0:
        return supported.astype(np.float32)
    h, w = supported.shape
    valid = supported | (~surface)
    if valid.all():
        return supported.astype(np.float32)
    if min(h, w) >= 512 and feather_px >= 10.0 and (h % 2 == 0) and (w % 2 == 0):
        valid_h = valid[0::2, 0::2] & valid[0::2, 1::2] & valid[1::2, 0::2] & valid[1::2, 1::2]
        d_h = cv2.distanceTransform(valid_h.astype(np.uint8), cv2.DIST_L2, 3) * 2.0
        dist = cv2.resize(d_h, (w, h), interpolation=cv2.INTER_LINEAR)
        dist = np.maximum(dist - 1.0, 0.0)
    else:
        dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
        dist = np.maximum(dist - 1.0, 0.0)
    ramp = 1e-4 + (1.0 - 1e-4) * _smoothstep(dist, 0.0, float(feather_px))
    return np.where(supported, ramp, 0.0).astype(np.float32)


def _masked_lowpass_lab(lab_img: np.ndarray, supported: np.ndarray, sigma: float) -> np.ndarray:
    """Yalnız desteklenen pikseller üzerinden siyah sızmasız hızlı Lab alçak-geçiren (low-freq) bandı."""
    h, w = supported.shape
    m_f = supported.astype(np.float32)
    if min(h, w) >= 512 and sigma >= 8.0:
        ds = 4
        sw, sh = max(32, w // ds), max(32, h // ds)
        m_ds = cv2.resize(m_f, (sw, sh), interpolation=cv2.INTER_AREA)
        lab_ds = cv2.resize(lab_img, (sw, sh), interpolation=cv2.INTER_AREA)
        sig_s = max(float(sigma) / ds, 1.0)
        m_b = cv2.GaussianBlur(m_ds, (0, 0), sig_s)
        lab_b = cv2.GaussianBlur(lab_ds, (0, 0), sig_s)
        low_ds = np.clip(lab_b / np.maximum(m_b[:, :, None], 1e-6), 0.0, 255.0)
        return cv2.resize(low_ds, (w, h), interpolation=cv2.INTER_LINEAR)
    m_b = cv2.GaussianBlur(m_f, (0, 0), float(sigma))
    lab_b = cv2.GaussianBlur(lab_img, (0, 0), float(sigma))
    return np.clip(lab_b / np.maximum(m_b[:, :, None], 1e-6), 0.0, 255.0)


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
    mask_fade_ratio: float = 0.018,
    hair_prob=None,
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
        if mask_arr.any() and (~mask_arr).any():
            dist_in = cv2.distanceTransform(mask_arr.astype(np.uint8), cv2.DIST_L2, 3)
            fade_px = max(12.0, min(height, width) * float(mask_fade_ratio))
            t = np.clip(dist_in / fade_px, 0.0, 1.0)
            mask_feather = (t * t * (3.0 - 2.0 * t)).reshape(-1)
        mask = mask_arr.reshape(-1)

    face_flat = None
    if face_mask is not None and ear_texels is not None:
        fm = np.asarray(face_mask, dtype=bool)
        if fm.shape == (height, width):
            face_flat = fm.reshape(-1)

    hair_flat = None
    if hair_prob is not None:
        hp = np.asarray(hair_prob, dtype=np.float32)
        if hp.shape == (height, width):
            hair_flat = hp.reshape(-1)

    camera = verts @ rotation.T
    pixels = camera[:, :2] * np.array([scale, -scale], dtype=np.float32) + offset
    facing = normals @ rotation[2]
    min_f = float(np.clip(min_facing, 0.0, 0.95))
    vertex_projection = np.column_stack((pixels, -camera[:, 2], facing))

    # 1e6 tabanlı Z-tamponu + 3x3 erozyon: dik burun üçgenlerindeki 1 px Z-deliklerini kapatır,
    # böylece arkadaki uzak yanak/göz pikselleri burun piksellerini sızdırıp çiftleme yapmaz.
    depth = np.full(height * width, 1e6, dtype=np.float32)
    for _, _, points, image_index in _projected_rows(atlas, faces, vertex_projection, height, width):
        np.minimum.at(depth, image_index, points[:, 2])
    if height >= 3 and width >= 3:
        depth = cv2.erode(depth.reshape(height, width), np.ones((3, 3), np.uint8)).reshape(-1)

    inv_span = 1.0 / max(1.0 - min_f, 1e-4)
    for y, x, points, image_index in _projected_rows(atlas, faces, vertex_projection, height, width):
        keep = (points[:, 3] > min_f) & (points[:, 2] <= depth[image_index] + depth_tolerance)
        if mask is not None:
            keep &= mask[image_index]
        if face_flat is not None:
            on_ear = ear_texels[y, x]
            keep &= (~on_ear) | face_flat[image_index]
        eff_facing = np.clip((points[keep, 3] - min_f) * inv_span, 0.0, 1.0)
        if mask_feather is not None:
            eff_facing = eff_facing * mask_feather[image_index[keep]]
        rgb = _sample_rgb(image, points[keep, :2])
        if hair_flat is not None:
            yield y[keep], x[keep], rgb, eff_facing, hair_flat[image_index[keep]]
        else:
            yield y[keep], x[keep], rgb, eff_facing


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
    """RGB dokuyu ve görüntüden renk alan doku piksellerinin maskesini döndürür."""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces)
    normals = compute_normals(verts, faces, weld=flame_idx)
    visible = np.zeros(atlas.triangle.shape, dtype=bool)
    texture = np.empty((*visible.shape, 3), dtype=np.uint8)
    texture[:] = fallback_color
    for sample in _visible_samples(
        verts, faces, atlas, normals, image,
        rotation=rotation, scale=scale, offset=offset, depth_tolerance=depth_tolerance,
        min_facing=0.12,
    ):
        y, x, rgb = sample[0], sample[1], sample[2]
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
    center = source.mean(0)
    lut = np.clip((np.arange(256)[:, None] - center) * gain + center + shift, 0, 255)
    return cv2.cvtColor(cv2.LUT(lab, np.rint(lut).astype(np.uint8)[:, None]), cv2.COLOR_LAB2RGB)


def _finish_atlas(texture, seen, surface):
    """Reddedilen küçük/orta doku boşluklarını çevre renginden (inpaint) onar, dışa Voronoi dolgu yap."""
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(surface.astype(np.uint8), connectivity=4)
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
        closed = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_CLOSE, kernel,
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        holes = missing & (closed != 0)
        if holes.any():
            source = texture[rows][nearest[0], nearest[1]]
            texture[rows][holes] = cv2.inpaint(source, holes.astype(np.uint8), 5, cv2.INPAINT_TELEA)[holes]
            filled[rows][holes] = True
        rim = missing & (~holes) & (dist_k <= 2.0)
        if rim.any():
            texture[rows][rim] = texture[rows][nearest[0][rim], nearest[1][rim]]
            filled[rows][rim] = True
    if surface.any():
        nearest = distance_transform_edt(~surface, return_distances=False, return_indices=True)
        pad = ~surface
        texture[pad] = texture[nearest[0][pad], nearest[1][pad]]
    return filled


def blend_textures(
    verts,
    faces,
    atlas: TexelMap,
    cameras,
    images,
    masks,
    *,
    flame_idx=None,
    face_masks=None,
    hair_probs=None,
    canon_verts=None,
    meta: dict | None = None,
):
    """FitResult kameralarıyla yüz, saç ve 360° kafa renklerini 2-bant (Burt-Adelson) Lab'da dikişsiz harmanlar."""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces)
    normals = compute_normals(verts, faces, weld=flame_idx)
    shape = atlas.triangle.shape
    surface = atlas.triangle >= 0

    w_lo_sum = np.zeros(shape, dtype=np.float32)
    w_hi_sum = np.zeros(shape, dtype=np.float32)
    low_sum = np.zeros((*shape, 3), dtype=np.float32)
    high_sum = np.zeros((*shape, 3), dtype=np.float32)
    hair_a_sum = np.zeros(shape, dtype=np.float32)

    ref_weight_sum = np.zeros(shape, dtype=np.float32)
    ref_lab_sum = np.zeros((*shape, 3), dtype=np.float32)
    ref_hair_a_sum = np.zeros(shape, dtype=np.float32)

    front_rgb = None
    front_lab = None
    front_weight = None
    front_eff = None
    front_hair_a = None
    front_skin_mu = None

    # Gerçek FLAME kafa koordinat haritaları (x_rel kafa genişliğine göre, omuz hariç!)
    is_full_head = len(verts) > 100 and surface.any()
    x_rel_map = y_rel_map = z_rel_map = None
    ear_any_mask = None
    if is_full_head:
        v_ref = np.asarray(canon_verts, dtype=np.float32) if canon_verts is not None else verts
        y_min, y_max = float(v_ref[:, 1].min()), float(v_ref[:, 1].max())
        z_min, z_max = float(v_ref[:, 2].min()), float(v_ref[:, 2].max())
        y_span = max(y_max - y_min, 1e-6)
        z_span = max(z_max - z_min, 1e-6)
        head_v = (v_ref[:, 1] - y_min) / y_span > 0.45
        if head_v.any():
            x_head = max(abs(float(v_ref[head_v, 0].min())), abs(float(v_ref[head_v, 0].max())), 1e-6)
        else:
            x_head = max(abs(float(v_ref[:, 0].min())), abs(float(v_ref[:, 0].max())), 1e-6)
        sy_s, sx_s = np.nonzero(surface)
        sc_s = faces[atlas.triangle[sy_s, sx_s]]
        p_s = (atlas.barycentric[sy_s, sx_s, :, None] * v_ref[sc_s]).sum(axis=1)
        x_rel_map = np.zeros(shape, dtype=np.float32)
        y_rel_map = np.zeros(shape, dtype=np.float32)
        z_rel_map = np.zeros(shape, dtype=np.float32)
        x_rel_map[sy_s, sx_s] = p_s[:, 0] / x_head
        y_rel_map[sy_s, sx_s] = (p_s[:, 1] - y_min) / y_span
        z_rel_map[sy_s, sx_s] = (p_s[:, 2] - z_min) / z_span
        ear_any_mask = (
            surface
            & (
                (
                    (np.abs(x_rel_map) >= 0.77)
                    & (y_rel_map >= 0.47) & (y_rel_map <= 0.67)
                    & (z_rel_map >= 0.348) & (z_rel_map <= 0.478)
                )
                | (
                    (np.abs(x_rel_map) >= 0.62)
                    & (y_rel_map >= 0.495) & (y_rel_map <= 0.635)
                    & (z_rel_map >= 0.385) & (z_rel_map <= 0.480)
                )
            )
        )

    def _spatial_gate(cam, tier: int) -> tuple[np.ndarray | None, float]:
        """Her görünümün 3B kafada boyayabileceği bölgeyi geniş ve pürüzsüz örtüşme bantlarıyla sınırlar."""
        if not is_full_head:
            return None, 1.0
        view = cam["view"]
        rx = float(np.asarray(cam["R"])[2, 0])
        rz = float(np.asarray(cam["R"])[2, 2])

        if tier == 0:
            return None, 1.0
        if tier == 3 or view == "back" or rz <= -0.80:
            # Kafa arkası: boyunda [0.14, 0.38], saçlı kafada [0.16, 0.46] geniş yumuşak geçiş
            scalp_w = _smoothstep(y_rel_map, 0.32, 0.56)
            z_start = 0.14 + 0.02 * scalp_w
            z_end = 0.38 + 0.08 * scalp_w
            gate = 1.0 - _smoothstep((z_rel_map - z_start) / np.maximum(z_end - z_start, 1e-4), 0.0, 1.0)
            return gate.astype(np.float32), 0.85
        if view in ("right_side", "left_side") or cam.get("silhouette"):
            # Silüetle hizalanmış 90° profiller: 45° ile geniş [0.34, 0.54] örtüşme (saçta 0.58);
            # burun/göz/ağız/ön yanağa (z_rel >= 0.54) ASLA dokunmaz.
            scalp_top = _smoothstep(y_rel_map, 0.68, 0.78)
            z_end = 0.54 + 0.04 * scalp_top
            z_gate = 1.0 - _smoothstep((z_rel_map - 0.34) / np.maximum(z_end - 0.34, 1e-4), 0.0, 1.0)
            x_gate = (1.0 - _smoothstep(x_rel_map, -0.05, 0.10)) if rx < 0 else _smoothstep(x_rel_map, -0.10, 0.05)
            return (z_gate * x_gate).astype(np.float32), 0.78
        if tier == 2 or view in ("right90", "left90") or abs(rx) >= 0.92:
            # Nokta hizalı 90° profiller: yanakta 45° üzerine çift kulak basmaması için [0.45, 0.53] kapısı
            z_gate = 1.0 - _smoothstep(z_rel_map, 0.45, 0.53)
            x_gate = (1.0 - _smoothstep(x_rel_map, -0.05, 0.10)) if rx < 0 else _smoothstep(x_rel_map, -0.10, 0.05)
            return (z_gate * x_gate).astype(np.float32), 0.85
        if abs(rx) >= 0.25:
            # 45° çapraz görünümler: yalnız kendi yarımküresini boyar
            x_gate = (1.0 - _smoothstep(x_rel_map, -0.02, 0.06)) if rx < 0 else _smoothstep(x_rel_map, -0.06, 0.02)
            return x_gate.astype(np.float32), 1.0
        return None, 1.0

    ordered = sorted(cameras, key=lambda c: (_view_tier(c), c["view"]))
    ref_frozen = False
    ref_hair_stats = None
    ref_skin_stats = None
    use_class_lab = bool(hair_probs)

    atlas_scale = float(min(shape)) / 2048.0
    sigma_band = max(4.0, float(min(shape)) * 0.014)
    lab_buf = np.zeros((*shape, 3), dtype=np.float32)
    prev_sy = prev_sx = None

    def _freeze_reference_stats():
        nonlocal ref_frozen, ref_hair_stats, ref_skin_stats
        if ref_frozen:
            return
        ref_frozen = True
        if not use_class_lab:
            return
        rv = ref_weight_sum > 0.05
        if rv.any():
            r_lab = ref_lab_sum[rv] / ref_weight_sum[rv, None]
            r_ha = ref_hair_a_sum[rv] / ref_weight_sum[rv]
            skin_sel = r_ha < 0.25
            hair_sel = r_ha > 0.78
            if skin_sel.sum() >= 64:
                ref_skin_stats = _robust_lab_stats(r_lab[skin_sel], lum_lo=15.0, lum_hi=88.0)
            if hair_sel.sum() >= 2000:
                ref_hair_stats = _robust_lab_stats(r_lab[hair_sel], lum_lo=10.0, lum_hi=90.0)
            else:
                hair_parts = [r_lab[hair_sel]] if hair_sel.sum() >= 32 else []
                for cv_cam in ordered:
                    if _view_tier(cv_cam) > 1:
                        continue
                    vname = cv_cam["view"]
                    hp = hair_probs.get(vname)
                    if hp is None:
                        continue
                    im_s = images[vname][::4, ::4]
                    ms_s = np.asarray(masks[vname], dtype=bool)[::4, ::4]
                    hp_s = hp[::4, ::4]
                    sel = ms_s & (hp_s > 0.82)
                    if sel.sum() >= 32:
                        hair_parts.append(_rgb_to_lab_flat(im_s[sel]))
                if hair_parts:
                    ref_hair_stats = _robust_lab_stats(np.concatenate(hair_parts, axis=0), lum_lo=10.0, lum_hi=90.0)

    for camera in ordered:
        view = camera["view"]
        tier = _view_tier(camera)
        if tier >= 2 and not ref_frozen:
            _freeze_reference_stats()

        # Katmana göre sıyırma açısı, düşük-frekans keskinlik üssü ve içe-doğru kenar yumuşatma (px @2048)
        if tier == 0:
            min_f, exp_w, feather_2k, fade_r = 0.26, 3.5, 14.0, 0.020
        elif tier == 1:
            min_f, exp_w, feather_2k, fade_r = 0.20, 2.4, 22.0, 0.026
        elif tier == 2:
            is_sil = view in ("right_side", "left_side") or bool(camera.get("silhouette"))
            min_f, exp_w, feather_2k, fade_r = (0.16, 1.8, 36.0, 0.038) if is_sil else (0.18, 1.8, 32.0, 0.034)
        else:
            min_f, exp_w, feather_2k, fade_r = 0.16, 1.6, 40.0, 0.045
        feather_px = feather_2k * atlas_scale

        colors = np.zeros((*shape, 3), dtype=np.uint8)
        weight = np.zeros(shape, dtype=np.float32)
        raw_eff = np.zeros(shape, dtype=np.float32) if tier == 0 else None
        hair_a = np.zeros(shape, dtype=np.float32) if (use_class_lab and view in hair_probs) else None

        fmask = face_masks.get(view) if face_masks else None
        hprob = hair_probs.get(view) if hair_probs else None
        for sample in _visible_samples(
            verts, faces, atlas, normals, images[view], rotation=camera["R"],
            scale=camera["s"], offset=camera["t"][:2], depth_tolerance=0.0018, mask=masks[view],
            min_facing=min_f, face_mask=fmask, ear_texels=ear_any_mask,
            mask_fade_ratio=fade_r, hair_prob=hprob,
        ):
            y, x, rgb, facing = sample[0], sample[1], sample[2], sample[3]
            colors[y, x] = rgb
            f_clip = np.clip(facing, 0.0, 1.0)
            weight[y, x] = f_clip ** exp_w
            if raw_eff is not None:
                raw_eff[y, x] = f_clip
            if hair_a is not None and len(sample) >= 5:
                hair_a[y, x] = sample[4]

        # 3B mekansal bölge kapısı
        gate_map, view_prio = _spatial_gate(camera, tier)
        if gate_map is not None:
            weight *= gate_map
        weight *= view_prio

        supported = weight > 1e-6
        if not supported.any():
            continue

        # İçe-doğru C1 sınır yumuşatması (eski /denom bulanıklaştırma uçurumunu tamamen ortadan kaldırır!)
        weight *= _inward_edge_ramp(supported, surface, feather_px)
        if raw_eff is not None:
            raw_eff = np.where(supported, raw_eff, 0.0)

        sy, sx = np.nonzero(supported)
        lab_v = _rgb_to_lab_flat(colors[sy, sx])
        w_v = weight[sy, sx]

        if tier == 0:
            front_rgb = colors
            front_lab = np.zeros((*shape, 3), dtype=np.float32)
            front_lab[sy, sx] = lab_v
            front_weight = weight
            front_eff = raw_eff
            front_hair_a = hair_a
            if is_full_head:
                f_mid = (
                    (np.abs(x_rel_map[sy, sx]) <= 0.55)
                    & (y_rel_map[sy, sx] >= 0.46) & (y_rel_map[sy, sx] <= 0.68)
                    & (z_rel_map[sy, sx] >= 0.60)
                )
                if hair_a is not None:
                    f_mid &= hair_a[sy, sx] < 0.25
                st0 = _robust_lab_stats(lab_v[f_mid], lum_lo=30.0, lum_hi=82.0) if f_mid.sum() >= 64 else None
                if st0 is not None:
                    front_skin_mu = st0[0]
        else:
            if use_class_lab and hair_a is not None:
                ha_v = hair_a[sy, sx]
                hair_params = None
                skin_params = None

                if tier == 1 and front_weight is not None and front_hair_a is not None:
                    ov = (w_v > 0.05) & (front_weight[sy, sx] > 0.05)
                    fha_ov = front_hair_a[sy, sx]
                    ov_skin = ov & (ha_v < 0.25) & (fha_ov < 0.25)
                    ov_hair = ov & (ha_v > 0.75) & (fha_ov > 0.75)
                    if ov_skin.sum() >= 256:
                        s_src = _robust_lab_stats(lab_v[ov_skin], lum_lo=15.0, lum_hi=88.0)
                        s_tgt = _robust_lab_stats(front_lab[sy[ov_skin], sx[ov_skin]], lum_lo=15.0, lum_hi=88.0)
                    else:
                        f_ok = (front_weight > 0.05) & (front_hair_a < 0.25)
                        s_src = _robust_lab_stats(lab_v[ha_v < 0.25], lum_lo=15.0, lum_hi=88.0)
                        s_tgt = _robust_lab_stats(front_lab[f_ok], lum_lo=15.0, lum_hi=88.0) if f_ok.sum() >= 64 else None
                    skin_params = _lab_transfer_params(
                        s_src, s_tgt,
                        gain_lo=(0.75, 0.75, 0.75), gain_hi=(1.30, 1.25, 1.25), shift_max=(45.0, 18.0, 18.0),
                    )
                    if ov_hair.sum() >= 256:
                        h_src = _robust_lab_stats(lab_v[ov_hair], lum_lo=10.0, lum_hi=90.0)
                        h_tgt = _robust_lab_stats(front_lab[sy[ov_hair], sx[ov_hair]], lum_lo=10.0, lum_hi=90.0)
                    else:
                        f_hk = (front_weight > 0.05) & (front_hair_a > 0.75)
                        h_src = _robust_lab_stats(lab_v[ha_v > 0.75], lum_lo=10.0, lum_hi=90.0)
                        h_tgt = _robust_lab_stats(front_lab[f_hk], lum_lo=10.0, lum_hi=90.0) if f_hk.sum() >= 64 else None
                    hair_params = _lab_transfer_params(
                        h_src, h_tgt,
                        gain_lo=(0.60, 0.70, 0.70), gain_hi=(1.40, 1.25, 1.25), shift_max=(65.0, 24.0, 24.0),
                    )
                else:
                    acc_w_v = w_lo_sum[sy, sx]
                    ov = (w_v > 0.04) & (acc_w_v > 0.04)
                    acc_ha_v = np.where(acc_w_v > 1e-6, hair_a_sum[sy, sx] / np.maximum(acc_w_v, 1e-6), 0.0)

                    def _acc_lab_at(sel_mask):
                        yy, xx = sy[sel_mask], sx[sel_mask]
                        return np.clip(
                            low_sum[yy, xx] / np.maximum(w_lo_sum[yy, xx, None], 1e-6)
                            + high_sum[yy, xx] / np.maximum(w_hi_sum[yy, xx, None], 1e-12),
                            0.0, 255.0,
                        )

                    # Saç dönüşümü
                    h_src = _robust_lab_stats(lab_v[ha_v > 0.65], lum_lo=10.0, lum_hi=90.0)
                    ov_h = ov & (ha_v > 0.65) & (acc_ha_v > 0.65)
                    min_ov_h = 500 if tier == 3 else 350
                    ov_h_tgt = _robust_lab_stats(_acc_lab_at(ov_h), lum_lo=10.0, lum_hi=90.0) if ov_h.sum() >= min_ov_h else None
                    w_ref = 0.70 if tier == 3 else 0.55
                    h_tgt = _blend_stats(ref_hair_stats, ov_h_tgt, w_ref)
                    hair_params = _lab_transfer_params(
                        h_src, h_tgt,
                        gain_lo=(0.72, 0.78, 0.78), gain_hi=(1.25, 1.18, 1.18), shift_max=(65.0, 20.0, 20.0),
                    )

                    if tier == 3:
                        # Kafa arkası (back): koyu ense saçını asla kızartma; yalnız gerçek açık ense derisini
                        # (ha_v < 0.15 & L > 75) komşu yan boyun tenine yumuşakça eşle, geri kalan tüm saç+ense tek ton.
                        bare_skin = (ha_v < 0.15) & (lab_v[:, 0] > 75.0)
                        s_src = _robust_lab_stats(lab_v[bare_skin], lum_lo=15.0, lum_hi=88.0) if bare_skin.sum() >= 64 else None
                        ov_s = ov & bare_skin & (acc_ha_v < 0.25)
                        if s_src is not None and ov_s.sum() >= 192:
                            ov_s_tgt = _robust_lab_stats(_acc_lab_at(ov_s), lum_lo=15.0, lum_hi=88.0)
                            skin_params = _lab_transfer_params(
                                s_src, ov_s_tgt,
                                gain_lo=(0.85, 0.88, 0.88), gain_hi=(1.18, 1.12, 1.12), shift_max=(24.0, 8.0, 8.0),
                            )
                            # Koyu ense saçında hair_params kullan, yalnız açık ense derisinde skin_params
                            ha_v = np.where(bare_skin, ha_v, 1.0)
                        else:
                            skin_params = hair_params
                    else:
                        s_src = _robust_lab_stats(lab_v[ha_v < 0.25], lum_lo=15.0, lum_hi=88.0)
                        ov_s = ov & (ha_v < 0.25) & (acc_ha_v < 0.25)
                        ov_s_tgt = _robust_lab_stats(_acc_lab_at(ov_s), lum_lo=15.0, lum_hi=88.0) if ov_s.sum() >= 256 else None
                        s_tgt = _blend_stats(ref_skin_stats, ov_s_tgt, 0.45)
                        skin_params = _lab_transfer_params(
                            s_src, s_tgt,
                            gain_lo=(0.78, 0.80, 0.80), gain_hi=(1.25, 1.20, 1.20), shift_max=(35.0, 12.0, 12.0),
                        )

                if hair_params is not None and skin_params is not None:
                    a = ha_v[:, None]
                    lab_v = a * _apply_affine_lab(lab_v, hair_params) + (1.0 - a) * _apply_affine_lab(lab_v, skin_params)
                elif hair_params is not None:
                    lab_v = _apply_affine_lab(lab_v, hair_params)
                elif skin_params is not None:
                    lab_v = _apply_affine_lab(lab_v, skin_params)
            else:
                ov_front = (front_weight is not None) & ((weight > 0.1) & (front_weight > 0.1) if front_weight is not None else False)
                if front_rgb is not None and np.count_nonzero(ov_front) >= 128:
                    matched = _match_overlap(colors, front_rgb, ov_front)
                    lab_v = _rgb_to_lab_flat(matched[sy, sx])
                elif w_lo_sum.any():
                    ov_acc = (w_v > 0.08) & (w_lo_sum[sy, sx] > 0.08)
                    if ov_acc.sum() >= 128:
                        yy, xx = sy[ov_acc], sx[ov_acc]
                        acc_lab = np.clip(
                            low_sum[yy, xx] / np.maximum(w_lo_sum[yy, xx, None], 1e-6)
                            + high_sum[yy, xx] / np.maximum(w_hi_sum[yy, xx, None], 1e-12),
                            0.0, 255.0,
                        )
                        src_st = _robust_lab_stats(lab_v[ov_acc])
                        tgt_st = _robust_lab_stats(acc_lab)
                        p = _lab_transfer_params(
                            src_st, tgt_st,
                            gain_lo=(0.75, 0.75, 0.75), gain_hi=(1.30, 1.25, 1.25), shift_max=(32.0, 18.0, 18.0),
                        )
                        lab_v = _apply_affine_lab(lab_v, p)

        # Alt boyunda (y_rel < 0.42, saç-dışı) parlak arka plan/yaka lekesini görünüm ağırlığında bastır
        skin_mu_ref = ref_skin_stats[0] if ref_skin_stats is not None else front_skin_mu
        if is_full_head and skin_mu_ref is not None:
            yr_v = y_rel_map[sy, sx]
            neck_m = yr_v < 0.42
            if neck_m.any():
                nl = lab_v[neck_m]
                nyr = yr_v[neck_m]
                n_zone = 1.0 - _smoothstep(nyr, 0.30, 0.42)
                non_h = (1.0 - _smoothstep(hair_a[sy[neck_m], sx[neck_m]], 0.20, 0.40)) if hair_a is not None else 1.0
                dL_hi = nl[:, 0] - skin_mu_ref[0]
                dL_lo = skin_mu_ref[0] - nl[:, 0]
                dC = np.hypot(nl[:, 1] - skin_mu_ref[1], nl[:, 2] - skin_mu_ref[2])
                bright_out = _smoothstep(dL_hi, 16.0, 28.0)
                chroma_out = _smoothstep(dC, 14.0, 25.0)
                dark_out = (1.0 - _smoothstep(nyr, 0.24, 0.31)) * _smoothstep(dL_lo, 42.0, 60.0)
                suppress = n_zone * non_h * np.maximum(np.maximum(bright_out, chroma_out), dark_out)
                w_v = w_v.copy()
                w_v[neck_m] *= (1.0 - 0.98 * suppress)

        # 2-bant Burt-Adelson ayrışımı: geniş alçak-frekans renk/ışık + keskin yüksek-frekans doku
        if prev_sy is not None:
            lab_buf[prev_sy, prev_sx] = 0.0
        lab_buf[sy, sx] = lab_v
        prev_sy, prev_sx = sy, sx
        low_img = _masked_lowpass_lab(lab_buf, supported, sigma_band)
        low_v = low_img[sy, sx]
        high_v = lab_v - low_v

        w_hi_v = (w_v ** 2.5) + 1e-5 * w_v
        low_sum[sy, sx] += low_v * w_v[:, None]
        w_lo_sum[sy, sx] += w_v
        high_sum[sy, sx] += high_v * w_hi_v[:, None]
        w_hi_sum[sy, sx] += w_hi_v
        if hair_a is not None:
            hair_a_sum[sy, sx] += hair_a[sy, sx] * w_v

        if tier <= 1:
            ref_lab_sum[sy, sx] += lab_v * w_v[:, None]
            ref_weight_sum[sy, sx] += w_v
            if hair_a is not None:
                ref_hair_a_sum[sy, sx] += hair_a[sy, sx] * w_v

    visible = w_lo_sum > 0
    texture = np.empty((*shape, 3), dtype=np.uint8)
    if visible.any():
        blended_lab_map = np.zeros((*shape, 3), dtype=np.float32)
        blended_lab_map[visible] = np.clip(
            low_sum[visible] / w_lo_sum[visible, None]
            + high_sum[visible] / np.maximum(w_hi_sum[visible, None], 1e-12),
            0.0, 255.0,
        )

        # Tek görünümün kaldığı alt boyun kenarında kalan münferit parlak duvar/yaka lekesini yerel boyun tonuna erit
        if is_full_head:
            acc_ha_map = (hair_a_sum / np.maximum(w_lo_sum, 1e-6)) if use_class_lab else None
            f_face = (
                visible & (np.abs(x_rel_map) <= 0.55)
                & (y_rel_map >= 0.46) & (y_rel_map <= 0.68) & (z_rel_map >= 0.60)
            )
            if acc_ha_map is not None:
                f_face &= acc_ha_map < 0.25
            if f_face.sum() >= 64:
                f_labs = blended_lab_map[f_face][::max(1, int(f_face.sum()) // 4096)]
                lo_f, hi_f = np.percentile(f_labs[:, 0], [35.0, 80.0])
                mid_f = (f_labs[:, 0] >= lo_f) & (f_labs[:, 0] <= hi_f)
                mu_face = np.median(f_labs[mid_f] if mid_f.sum() >= 16 else f_labs, axis=0).astype(np.float32)

                neck_reg = visible & (y_rel_map >= 0.16) & (y_rel_map <= 0.40)
                if acc_ha_map is not None:
                    neck_reg &= acc_ha_map < 0.35
                if neck_reg.sum() >= 64:
                    ny, nx = np.nonzero(neck_reg)
                    n_lab = blended_lab_map[ny, nx]
                    dC_f = np.hypot(n_lab[:, 1] - mu_face[1], n_lab[:, 2] - mu_face[2])
                    clean_n = (
                        (n_lab[:, 0] >= mu_face[0] - 42.0)
                        & (n_lab[:, 0] <= mu_face[0] + 12.0)
                        & (dC_f <= 16.0)
                    )
                    mu_neck = (
                        np.median(n_lab[clean_n], axis=0).astype(np.float32)
                        if clean_n.sum() >= 128
                        else (mu_face - np.array([6.0, 0.0, 0.0], dtype=np.float32))
                    )
                    yr_n = y_rel_map[ny, nx]
                    n_zone = 1.0 - _smoothstep(yr_n, 0.32, 0.40)
                    non_h = (1.0 - _smoothstep(acc_ha_map[ny, nx], 0.18, 0.35)) if acc_ha_map is not None else 1.0
                    dL_hi = n_lab[:, 0] - mu_neck[0]
                    dL_lo = mu_neck[0] - n_lab[:, 0]
                    dC = np.hypot(n_lab[:, 1] - mu_neck[1], n_lab[:, 2] - mu_neck[2])
                    speck_w = (
                        n_zone * non_h * np.maximum(
                            np.maximum(_smoothstep(dL_hi, 16.0, 28.0), _smoothstep(dC, 14.0, 24.0)),
                            (1.0 - _smoothstep(yr_n, 0.24, 0.30)) * _smoothstep(dL_lo, 38.0, 56.0),
                        )
                    ).astype(np.float32)
                    if (speck_w > 0.02).any():
                        clean_mask = np.zeros(shape, dtype=bool)
                        clean_mask[ny[clean_n], nx[clean_n]] = True
                        if clean_mask.sum() >= 128:
                            clean_buf = np.zeros((*shape, 3), dtype=np.float32)
                            clean_buf[clean_mask] = blended_lab_map[clean_mask]
                            local_neck = _masked_lowpass_lab(clean_buf, clean_mask, max(8.0, shape[0] * 0.016))
                            ln_v = local_neck[ny, nx]
                            tgt_n = np.where((ln_v[:, 0] > 1.0)[:, None], ln_v, mu_neck[None, :])
                        else:
                            tgt_n = np.broadcast_to(mu_neck, n_lab.shape)
                        blended_lab_map[ny, nx] = (1.0 - speck_w[:, None]) * n_lab + speck_w[:, None] * tgt_n

        blended_rgb = _lab_to_rgb_flat(blended_lab_map[visible])
        lum_all = blended_rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        p45, p80 = np.percentile(lum_all, [45, 80])
        skin_sel = (lum_all >= p45) & (lum_all <= p80)
        skin_fill = np.median(blended_rgb[skin_sel], axis=0).astype(np.float32) if skin_sel.any() else blended_rgb.mean(axis=0).astype(np.float32)
        texture[:] = np.rint(skin_fill).clip(0, 255).astype(np.uint8)
        texture[visible] = blended_rgb
    else:
        texture[:] = 128

    if front_rgb is not None and front_eff is not None:
        y, x = np.nonzero(front_eff > 0)
        if is_full_head:
            abs_x = np.abs(x_rel_map[y, x])
            zr = z_rel_map[y, x]
            lat_front = 1.0 - _smoothstep(abs_x, 0.56, 0.72)
            z_front = _smoothstep(zr, 0.50, 0.60)
            face_conf = _smoothstep(front_eff[y, x], 0.08, 0.34)
            alpha = (lat_front * z_front * face_conf)[:, None]
        else:
            corners = faces[atlas.triangle[y, x]]
            lateral = (atlas.barycentric[y, x] * verts[corners, 0]).sum(axis=1)
            half_width = max(np.ptp(verts[:, 0]) / 2, 1e-6)
            t = np.clip((0.64 - np.abs(lateral) / half_width) / 0.24, 0, 1)
            alpha = (t * t * (3 - 2 * t) * np.clip(front_weight[y, x] / 0.18, 0, 1))[:, None]
        texture[y, x] = np.rint(front_rgb[y, x] * alpha + texture[y, x] * (1.0 - alpha)).astype(np.uint8)

    if visible.any():
        visible = _finish_atlas(texture, visible, surface)

    if meta is not None and use_class_lab:
        hair_p = np.where(visible, hair_a_sum / np.maximum(w_lo_sum, 1e-6), 0.0).astype(np.float32)
        meta["hair_prob"] = hair_p
        meta["hair_mask"] = visible & (hair_p > 0.72)

    if meta is not None and is_full_head and face_masks:
        # Her iki yan için gerçek fotoğraf kulağının FLAME kulağına göre öne kayma ölçümü (z_back, behind_hair)
        ear_shift: list[tuple[float | None, float]] = []
        n_bins = 30
        z_lo_e, z_hi_e = 0.34, 0.64
        bin_w = (z_hi_e - z_lo_e) / n_bins
        for sign in (1.0, -1.0):
            strip = (
                surface
                & (sign * x_rel_map >= 0.72)
                & (y_rel_map >= 0.51) & (y_rel_map <= 0.61)
                & (z_rel_map >= z_lo_e) & (z_rel_map < z_hi_e)
            )
            st_y, st_x = np.nonzero(strip)
            if len(st_y) < 32:
                ear_shift.append((None, 0.0))
                continue
            step = max(1, len(st_y) // 3000)
            st_y, st_x = st_y[::step], st_x[::step]
            sc = faces[atlas.triangle[st_y, st_x]]
            sb = atlas.barycentric[st_y, st_x][:, :, None]
            p_st = (sb * verts[sc]).sum(axis=1)
            n_st = (sb * normals[sc]).sum(axis=1)
            n_st /= np.maximum(np.linalg.norm(n_st, axis=1, keepdims=True), 1e-6)
            bins = np.clip(((z_rel_map[st_y, st_x] - z_lo_e) / bin_w).astype(np.int32), 0, n_bins - 1)

            skin_num = np.zeros(n_bins, dtype=np.float64)
            hair_num = np.zeros(n_bins, dtype=np.float64)
            wt_den = np.zeros(n_bins, dtype=np.float64)
            for cam in ordered:
                c_tier = _view_tier(cam)
                if c_tier not in (1, 2) or cam.get("silhouette"):
                    continue
                vname = cam["view"]
                fm = face_masks.get(vname)
                if fm is None:
                    continue
                R_c = np.asarray(cam["R"], dtype=np.float64)
                rx_c = float(R_c[2, 0])
                if rx_c * sign <= 0.40:
                    continue
                c_w = 1.0 if c_tier == 1 else 0.5
                cam_n = n_st @ R_c[2]
                ok = cam_n > -0.15
                if not ok.any():
                    continue
                cp = p_st[ok] @ R_c.T
                s_c = float(cam["s"])
                t_c = cam["t"]
                ui = np.rint(s_c * cp[:, 0] + float(t_c[0])).astype(np.int32)
                vi = np.rint(-s_c * cp[:, 1] + float(t_c[1])).astype(np.int32)
                ih, iw = fm.shape[:2]
                in_im = (ui >= 0) & (ui < iw) & (vi >= 0) & (vi < ih)
                if not in_im.any():
                    continue
                ui, vi = ui[in_im], vi[in_im]
                b_ok = bins[ok][in_im]
                sf = fm[vi, ui].astype(np.float64)
                hp_im = hair_probs.get(vname) if hair_probs else None
                hf = hp_im[vi, ui].astype(np.float64) if hp_im is not None else np.zeros_like(sf)
                np.add.at(skin_num, b_ok, c_w * sf)
                np.add.at(hair_num, b_ok, c_w * hf)
                np.add.at(wt_den, b_ok, c_w)

            valid_b = wt_den >= 4.0
            if valid_b.sum() < 8:
                ear_shift.append((None, 0.0))
                continue
            s_frac = np.where(valid_b, skin_num / np.maximum(wt_den, 1e-6), np.nan)
            h_frac = np.where(valid_b, hair_num / np.maximum(wt_den, 1e-6), np.nan)
            # Boş binleri komşulardan doldurup [0.25, 0.5, 0.25] yumuşat
            idx_v = np.nonzero(valid_b)[0]
            s_interp = np.interp(np.arange(n_bins), idx_v, s_frac[idx_v])
            h_interp = np.interp(np.arange(n_bins), idx_v, h_frac[idx_v])
            s_sm = np.convolve(np.pad(s_interp, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            h_sm = np.convolve(np.pad(h_interp, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            z_back = None
            b_found = 0
            for b in range(n_bins - 2):
                if s_sm[b] >= 0.50 and (0.5 * (s_sm[b + 1] + s_sm[b + 2])) >= 0.55:
                    z_back = float(z_lo_e + (b + 0.5) * bin_w)
                    b_found = b
                    break
            behind_hair = float(np.mean(h_sm[:b_found])) if (z_back is not None and b_found > 0) else 0.0
            ear_shift.append((z_back, behind_hair))
        meta["ear_shift"] = ear_shift

    return texture, visible
