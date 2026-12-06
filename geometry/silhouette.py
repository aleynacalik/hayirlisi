"""Fotoğraf silüetinden kafa şekli düzeltmesi (shape-from-silhouette, yalnız dış hatlar).

Oturtma yalnız iç yüz noktalarını kullanır; kafatası, saç hacmi, ense ve çene altı ortalama kafada kalır.
Düz arka planlı fotoğraflarda kafanın gerçek silüeti (saç dahil) nettir. Bu modül:
  1. Her açıda arka planı kenar şeritlerinden öğrenip ön plan (kafa+saç) maskesini çıkarır.
  2. Modeli aynı ortografik kamerayla tarar, silüet örtüşmesini (IoU) ölçer.
  3. Model silüet kenarındaki köşeleri fotoğraf kenarına doğru (işaretli uzaklık) normal yönünde iter,
     yer değiştirmeyi ağ üzerinde yayar. Yalnız kafatası ve saç düzeltilir; yüz ortası, kulaklar ve
     çene/boyun kilitlidir (bkz. deform_weights). Birkaç tur tekrarlar.
Kamera: u = s·(R·X)x + tx, v = −s·(R·X)y + ty.

Test: python -m unittest geometry.test_silhouette (yapay geometri, gerçek yüz yok)
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import binary_fill_holes, distance_transform_edt

WORK_SIDE = 640                      # işlem çözünürlüğü (en uzun kenar)
SIL_VIEWS = ("front", "right45", "left45", "right90", "left90", "video_right", "video_left")


def _smooth(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _scaled(rgb, cam):
    h, w = rgb.shape[:2]
    k = min(1.0, WORK_SIDE / max(h, w))
    small = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else rgb
    c = dict(R=np.asarray(cam["R"], float), s=float(cam["s"]) * k, t=np.asarray(cam["t"], float)[:2] * k)
    return small, c, k


def project(verts, cam):
    return (np.asarray(verts, float) @ np.asarray(cam["R"], float).T)[:, :2] * [cam["s"], -cam["s"]] + np.asarray(cam["t"], float)[:2]


def foreground_mask(rgb, seed_xy):
    """Düz arka planlı fotoğrafta kafa+saç(+giysi) ön plan maskesi, ya da arka plan düz değilse None.

    Arka plan rengi üst şerit ve üst yarının yan şeritlerinden (Lab medyan) öğrenilir.
    seed_xy: ön plana kesin ait bir nokta (ör. burun ucu), bağlı bileşen seçimi için.
    """
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = max(3, int(0.04 * min(h, w)))
    # Üst ve üst yarının yan şeritleri; içinde başka nesne olan (düz olmayan) şerit atlanır
    strips = [lab[:b].reshape(-1, 3), lab[: h // 2, :b].reshape(-1, 3), lab[: h // 2, -b:].reshape(-1, 3)]
    kept = []
    for st in strips:
        med = np.median(st, axis=0)
        if np.percentile(np.linalg.norm(st - med, axis=1), 90) <= 22.0:
            kept.append(st)
    if not kept:                                       # hiçbir şerit düz değil: güvenilmez
        return None
    border = np.concatenate(kept)
    bg = np.median(border, axis=0)
    spread = float(np.percentile(np.linalg.norm(border - bg, axis=1), 90))
    if spread > 22.0:                                  # şeritler birbirinden farklı renkte: güvenilmez
        return None
    thr = max(14.0, 2.2 * spread)
    fg = (np.linalg.norm(lab - bg, axis=2) > thr).astype(np.uint8)
    k = max(3, int(0.008 * min(h, w)) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
    fg = binary_fill_holes(fg).astype(np.uint8)
    n, labels = cv2.connectedComponents(fg)
    sx, sy = int(np.clip(seed_xy[0], 0, w - 1)), int(np.clip(seed_xy[1], 0, h - 1))
    lab_id = labels[sy, sx]
    if lab_id == 0:
        return None
    mask = labels == lab_id
    # Üst şeridin çoğu ön plansa (saç kadrajı kesiyor ya da segmentasyon taştı) güvenilmez
    if mask[:b].mean() > 0.25:
        return None
    return mask


def model_mask(verts, faces, cam, shape):
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    tris = np.rint(project(verts, cam)).astype(np.int32)[np.asarray(faces)]
    for tri in tris:
        cv2.fillConvexPoly(m, tri, 1)
    return m.astype(bool)


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def deform_weights(template, nasion_index, ear_mask=None):
    """Köşe başına silüet düzeltme ağırlığı (0..1): yalnız kafatası ve saç.

    Kilitli: yüz ortası (göz, burun, ağız), kulaklar ve çevresi (FLAME ortalama kulağı fotoğraftaki
    kulağa uymaya zorlanınca şişiyor), kulak ortasının altı (çene, boyun: fotoğrafta giysiyle karışıyor;
    yüz genişliği zaten geometry.contour ile yüz noktalarından düzeltiliyor).
    """
    V = np.asarray(template, float)
    n = V[nasion_index]
    dx, dy, dz = np.abs(V[:, 0] - n[0]), V[:, 1] - n[1], V[:, 2] - n[2]
    side = _smooth(dx, 0.045, 0.065)               # yüz ortasından yana
    behind = _smooth(-dz, 0.03, 0.06)             # yüz düzleminin gerisi
    above = _smooth(dy, 0.025, 0.045)             # kaşların üstü (alın/saç)
    w = np.maximum.reduce([side, behind, above])
    w *= _smooth(dy, -0.02, 0.015)                 # yalnız kulak ortasının üstü: kafatası + saç
    # Kafanın arka-alt kısmı: 45° fotoğraflarda arkasında giysi (kapüşon) görünür; yalnız kulak üstü hizası serbest
    back = _smooth(-dz, 0.10, 0.13)
    w *= 1.0 - back * (1.0 - _smooth(dy, 0.0, 0.03))
    if ear_mask is not None and np.any(ear_mask):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(V[np.asarray(ear_mask, bool)]).query(V, k=1)
        w *= _smooth(d, 0.015, 0.035)              # kulak ve 1,5–3,5 cm çevresi kilitli
    return np.clip(w, 0.0, 1.0)


def deform_caps(template, nasion_index, *, default=0.04, back=0.015):
    """Köşe başına en çok yer değiştirme (metre). Kafanın arkası yalnız 45° silüetlerinde görünür ve oradaki
    ölçü kamera derinlik tahminine çok duyarlıdır; gerçek sette 35 mm'ye kadar itilip kutu gibi kafa yaptı."""
    V = np.asarray(template, float)
    dz = V[:, 2] - V[nasion_index, 2]
    return default - (default - back) * _smooth(-dz, 0.11, 0.14)


def jaw_region(template, nasion_index, ear_mask=None):
    """Yanak/çene hattı köşeleri (kulak ortası ile çene ucu arası, yüz ortasının yanı, kulak hariç).

    Bu bölge yalnız ön görünümden düzeltilir: önden çene kenarı düz duvarın önündedir; 45°/profil
    görünümlerde çenenin arkasında giysi (kapüşon) olduğundan silüet güvenilmez.
    """
    V = np.asarray(template, float)
    n = V[nasion_index]
    dx, dy, dz = np.abs(V[:, 0] - n[0]), V[:, 1] - n[1], V[:, 2] - n[2]
    m = (dx > 0.045) & (dy < 0.0) & (dy > -0.10) & (dz > -0.10)
    if ear_mask is not None and np.any(ear_mask):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(V[np.asarray(ear_mask, bool)]).query(V, k=1)
        m &= d > 0.02
    return m


def jaw_weights(template, nasion_index, ear_mask=None):
    """Çene hattı ağırlığı (0..1): yan yüzde tam, yüz ortasına, kulağa ve boyuna doğru söner."""
    V = np.asarray(template, float)
    n = V[nasion_index]
    dx, dy, dz = np.abs(V[:, 0] - n[0]), V[:, 1] - n[1], V[:, 2] - n[2]
    w = _smooth(dx, 0.045, 0.06) * (1.0 - _smooth(dy, -0.01, 0.01)) * (1.0 - _smooth(-dy, 0.095, 0.11))
    w *= 1.0 - _smooth(-dz, 0.09, 0.11)
    if ear_mask is not None and np.any(ear_mask):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(V[np.asarray(ear_mask, bool)]).query(V, k=1)
        w *= _smooth(d, 0.015, 0.035)
    return np.clip(w, 0.0, 1.0)


def fit_ears_lateral(verts, ear_mask, cam, mask, *, max_shift=0.014, falloff=(0.0, 0.03)):
    """Ön görünümde kulak hizasındaki silüet genişliğine göre her kulağı yatayda kaydırır.

    Kulak şekli değişmez (bütün halinde x kayması); çevresi 0–3 cm içinde yumuşakça takip eder.
    -> (yeni köşeler, {"sol_mm": kayma, "sag_mm": kayma})
    """
    V = np.asarray(verts, float).copy()
    ear = np.asarray(ear_mask, bool)
    P = project(V, cam)
    h, w = mask.shape
    out = {}
    from scipy.spatial import cKDTree
    for side, name in ((1.0, "sol_mm"), (-1.0, "sag_mm")):
        e = ear & (np.sign(V[:, 0] - V[:, 0].mean()) == side)
        if e.sum() < 10:
            continue
        rows = np.clip(np.rint(P[e, 1]).astype(int), 0, h - 1)
        r0, r1 = np.percentile(rows, [20, 80]).astype(int)
        if r1 <= r0:
            continue
        cols_model = P[e, 0]
        # Görüntüde kişinin sol kulağı sağda olabilir; model kulağın görüntüdeki yönünü kullan
        img_dir = np.sign(np.median(cols_model) - np.median(P[:, 0]))
        model_edge = cols_model.max() if img_dir > 0 else cols_model.min()
        photo_edges = []
        for r in range(r0, r1 + 1):
            xs = np.flatnonzero(mask[r])
            if xs.size:
                photo_edges.append(xs.max() if img_dir > 0 else xs.min())
        if not photo_edges:
            continue
        delta_px = (np.median(photo_edges) - model_edge) * img_dir      # + = dışa
        shift = float(np.clip(delta_px / cam["s"], -max_shift, max_shift))
        d, _ = cKDTree(V[e]).query(V, k=1)
        fall = 1.0 - _smooth(d, *falloff)
        fall[e] = 1.0
        side_sel = np.sign(V[:, 0] - V[:, 0].mean()) == side
        V[side_sel, 0] += side * shift * fall[side_sel]
        out[name] = round(shift * 1000, 1)
    return V.astype(np.float32), out


def _laplacian(faces, n):
    f = np.asarray(faces)
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    A = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    return sparse.diags(1.0 / np.maximum(deg, 1)) @ A


def _normals(V, faces):
    f = np.asarray(faces)
    fn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def roughness_mm(V, L, mask):
    """Yüzey topaklanması: köşenin komşu ortalamasından uzaklığı (mm, maskedeki köşelerin ortalaması)."""
    V = np.asarray(V, float)
    return float(np.linalg.norm(V - L @ V, axis=1)[mask].mean() * 1000) if np.any(mask) else 0.0


def fit_silhouettes(verts, faces, views, weights, *, iters=10, rate=0.6, step_max=0.006, total_max=0.04,
                    smooth_iters=12, relax=40, row_limits=None):
    """Silüet kenarındaki köşeleri fotoğraf silüetine doğru iter.

    views: [{"cam": kamera (işlem çözünürlüğünde), "mask": bool ön plan, "row_max": bu satırın altı yok sayılır}]
    relax: kenar değerleri yayıldıktan sonra tüm alana uygulanan serbest yumuşatma turu. Yalnız 3–5 açıdan
    bakıldığından tek tek kenar köşelerini itmek yüzeyde topak/basamak bırakır; yumuşatma yalnız büyük ölçekli
    şekil değişimini (kafa genişliği, saç hacmi) bırakır.
    -> (yeni köşeler, {"iou_before", "iou_after", "moved_mm", "max_mm", "rough_before", "rough_after"})
    """
    V0 = np.asarray(verts, float)
    V = V0.copy()
    w = np.asarray(weights, float)
    L = _laplacian(faces, len(V))
    total = np.zeros(len(V))

    def crop(m, view):
        r = view.get("row_max")
        if r is None:
            return m
        m = m.copy()
        m[int(r):] = False
        return m

    def ious(Vx):
        return [iou(crop(model_mask(Vx, faces, v["cam"], v["mask"].shape), v), crop(v["mask"], v)) for v in views]

    before = ious(V)
    sd = []
    for v in views:
        m = v["mask"]
        sd.append(distance_transform_edt(m) - distance_transform_edt(~m))   # içeride +, dışarıda −
    for _ in range(iters):
        N = _normals(V, faces)
        disp = np.zeros(len(V))
        hits = np.zeros(len(V))
        for v, sdist in zip(views, sd):
            cam = v["cam"]
            mm = model_mask(V, faces, cam, v["mask"].shape)
            # Model silüet kenarının iki yanındaki 2 piksellik bant (izdüşüm maskenin hemen dışına düşebilir)
            edge = (mm & (distance_transform_edt(mm) <= 2.0)) | (~mm & (distance_transform_edt(~mm) <= 2.0))
            P = project(V, cam)
            h, wd = mm.shape
            ui = np.clip(np.rint(P[:, 0]).astype(int), 0, wd - 1)
            vi = np.clip(np.rint(P[:, 1]).astype(int), 0, h - 1)
            # Kenar köşesi: izdüşümü model silüet kenarında ve normali bakış yönüne neredeyse dik
            view_dir = np.asarray(cam["R"], float)[2]               # dünya uzayında kameraya doğru
            facing = np.abs(N @ view_dir)
            on = edge[vi, ui] & (facing < 0.35) & (w > 0.05)
            if v.get("allow") is not None:
                on &= v["allow"]                                      # bu görünümde düzeltilebilecek köşeler
            r = v.get("row_max")
            if r is not None:
                on &= vi < r
            sdv = sdist[vi[on], ui[on]]
            sdv = np.where(np.abs(sdv) <= 1.0, 0.0, sdv - np.sign(sdv))   # 1 px ölü bölge: tarama gürültüsü
            disp[on] += sdv / cam["s"]
            hits[on] += 1
        has = hits > 0
        if not has.any():
            break
        d = np.zeros(len(V))
        d[has] = disp[has] / hits[has]
        # Kenar köşelerinin yer değiştirmesini ağ üzerinde komşulara yay (kenar değerleri sabit tutulur)
        field = d.copy()
        for _ in range(smooth_iters):
            field = L @ field
            field[has] = d[has]
        for _ in range(relax):
            field = 0.5 * field + 0.5 * (L @ field)
        step = np.clip(rate * field * w, -step_max, step_max)
        step = np.clip(total + step, -np.asarray(total_max), np.asarray(total_max)) - total   # köşe başına sınır olabilir
        total += step
        V = V + N * step[:, None]
    after = ious(V)
    moved = np.abs(total) * 1000
    free = w > 0.05
    return V.astype(np.float32), {"iou_before": before, "iou_after": after,
                                   "moved_mm": float(moved[free].mean()) if free.any() else 0.0,
                                   "max_mm": float(moved.max()),
                                   "rough_before": roughness_mm(V0, L, free), "rough_after": roughness_mm(V, L, free)}


def prepare_views(cams, images, observations, chin_index=152, nose_index=1):
    """Kamera + fotoğraflardan silüet görünümleri (işlem çözünürlüğünde). Güvenilmez açılar atlanır."""
    out, skipped = [], []
    for cam in cams:
        view = cam["view"]
        if view not in SIL_VIEWS or view not in images or view not in observations:
            continue
        small, c, k = _scaled(images[view], cam)
        lm = np.asarray(observations[view]["lm2d"], float) * k
        mask = foreground_mask(small, lm[nose_index])
        if mask is None:
            skipped.append(view)
            continue
        # Çene ucunun biraz altından sonrası (boyun/giysi) karşılaştırmaya girmez
        row_max = min(small.shape[0], lm[chin_index, 1] + 0.12 * (lm[chin_index, 1] - lm[nose_index, 1] + 1))
        out.append({"view": view, "cam": c, "mask": mask, "row_max": row_max})
    return out, skipped
