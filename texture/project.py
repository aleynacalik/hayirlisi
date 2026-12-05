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
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError("Yüz maskesi kaynak görüntüyle aynı boyutta olmalı")
        mask = mask.reshape(-1)

    camera = verts @ rotation.T
    pixels = camera[:, :2] * np.array([scale, -scale], dtype=np.float32) + offset
    facing = normals @ rotation[2]
    vertex_projection = np.column_stack((pixels, -camera[:, 2], facing))
    depth = np.full(height * width, np.inf, dtype=np.float32)
    for _, _, points, image_index in _projected_rows(atlas, faces, vertex_projection, height, width):
        np.minimum.at(depth, image_index, points[:, 2])

    for y, x, points, image_index in _projected_rows(atlas, faces, vertex_projection, height, width):
        keep = (points[:, 3] > 0) & (points[:, 2] <= depth[image_index] + depth_tolerance)
        if mask is not None:
            keep &= mask[image_index]
        yield y[keep], x[keep], _sample_rgb(image, points[keep, :2]), points[keep, 3]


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
    """Küçük doku boşluklarını kendi adasının renkleriyle onar, dışa 6 px pay bırak."""
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(surface.astype(np.uint8), connectivity=4)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for label in range(1, count):
        x, y, w, h, _ = boxes[label]
        rows = np.s_[y:y+h, x:x+w]
        island = labels[rows] == label
        known = seen[rows] & island
        if not known.any():
            continue
        closed = cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_CLOSE, kernel,
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        holes = island & ~known & (closed != 0)
        if holes.any():
            nearest = distance_transform_edt(~known, return_distances=False, return_indices=True)
            source = texture[rows][tuple(nearest)]
            texture[rows][holes] = cv2.inpaint(source, holes.astype(np.uint8), 3, cv2.INPAINT_TELEA)[holes]
    if surface.any():
        distance, nearest = distance_transform_edt(~surface, return_indices=True)
        pad = (~surface) & (distance <= 6)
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
            scale=camera["s"], offset=camera["t"][:2], depth_tolerance=0.001, mask=masks[view],
        ):
            colors[y, x] = rgb
            weight[y, x] = np.clip(facing, 0, 1) ** 4
        supported = weight > 0
        weight = cv2.GaussianBlur(weight, (0, 0), 2) * supported
        if view == "front":
            front, front_weight = colors, weight
        elif front is not None:
            colors = _match_overlap(colors, front, (weight > 0.1) & (front_weight > 0.1))
        color_sum += colors * weight[:, :, None]
        weight_sum += weight

    visible = weight_sum > 0
    texture = np.empty(color_sum.shape, dtype=np.uint8)
    colors = color_sum[visible] / weight_sum[visible, None]
    texture[:] = np.rint(colors.mean(axis=0)).clip(0, 255).astype(np.uint8) if colors.size else 128
    texture[visible] = np.rint(colors).clip(0, 255).astype(np.uint8)
    if front is not None:
        # Ön görünümde güvenle görünen orta yüzü koru. Yanaklara doğru yumuşak geç.
        y, x = np.nonzero(front_weight > 0)
        corners = faces[atlas.triangle[y, x]]
        lateral = (atlas.barycentric[y, x] * verts[corners, 0]).sum(axis=1)
        half_width = max(np.ptp(verts[:, 0]) / 2, 1e-6)
        t = np.clip((0.78 - np.abs(lateral) / half_width) / 0.26, 0, 1)
        alpha = (t*t*(3-2*t) * np.clip(front_weight[y, x] / 0.14, 0, 1))[:, None]
        texture[y, x] = np.rint(front[y, x]*alpha + texture[y, x]*(1-alpha)).astype(np.uint8)
    if visible.any():
        _finish_atlas(texture, visible, atlas.triangle >= 0)
    return texture, visible
