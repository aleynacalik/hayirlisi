"""Görüntü yükleme, MediaPipe Face Landmarker, FLAME yüzeyindeki 105 nokta, benzerlik (Umeyama).

Gizlilik: bu modül fotoğrafları diske yazmaz, noktaları/pikselleri ekrana basmaz.
"""
from pathlib import Path
import struct
import zipfile

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.interpolate import RBFInterpolator
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
TASK_PATH = REPO / "assets" / "face_landmarker.task"
MP2FLAME = REPO / "contract" / "mp2flame.npz"

# MediaPipe burun noktaları (mp2flame içindekilerden): burun kanatları, sırt, uç (simetrik 13 nokta)
NOSE_MP = {2, 4, 5, 6, 97, 98, 129, 168, 195, 197, 326, 327, 358}

# Dış burun yüzeyi için ek simetrik MediaPipe noktaları (sırt yanları, yan duvarlar, uç kubbesi, kanatlar, kolumella).
# Burun deliği içi karanlık/gürültülü noktalar bilinçli olarak hariçtir (LOOCV ortanca 0,72 mm, yüzey sapması <= 0,75 mm).
EXTRA_NOSE_MP = (
    1, 19, 94,
    122, 351, 196, 419, 3, 248, 51, 281, 45, 275, 44, 274,
    188, 412, 174, 399, 236, 456, 134, 363, 220, 440, 237, 457,
    217, 437, 198, 420, 131, 360, 115, 344, 218, 438, 219, 439,
)


def load_image(src, max_side=1600):
    """Yol veya bayt -> RGB uint8. EXIF döndürme düzeltilir, HEIC desteklenir."""
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    im = Image.open(src)
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    k = max(w, h) / max_side
    if k > 1:
        im = im.resize((round(w / k), round(h / k)), Image.LANCZOS)
    return np.asarray(im)


class Detector:
    """MediaPipe Face Landmarker (en çok 2 yüz; çoklu yüz uyarısı için). Süreç başında bir kez oluşturulur."""

    def __init__(self, task_path=TASK_PATH):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(task_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=2,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        # 75°–88° yan profiller için orta-düşük eşikli yedek dedektör (yalnız ana dedektör bulamazsa çalışır)
        profile_opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(task_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=2,
            min_face_detection_confidence=0.32,
            min_face_presence_confidence=0.32,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._lm_profile = vision.FaceLandmarker.create_from_options(profile_opts)

    def _run(self, landmarker, rgb):
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        return landmarker.detect(img)

    def detect(self, rgb):
        """-> None (yüz yok) veya dict: lm2d (478,2) px, lm3d (478,3) px (x,-y,-z yönü ham), blend, wh, n_faces."""
        h, w = rgb.shape[:2]
        pad_x = pad_y = 0
        pw, ph = w, h
        res = self._run(self._lm, rgb)
        if not res.face_landmarks:
            res = self._run(self._lm_profile, rgb)
        if not res.face_landmarks:
            # Kadraj kenarına yakın 85°–90° profiller için kenar payı ekleyip bir kez daha dene
            pad_x = max(24, int(round(w * 0.14)))
            pad_y = max(24, int(round(h * 0.14)))
            padded = np.pad(rgb, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
            ph, pw = padded.shape[:2]
            res = self._run(self._lm_profile, padded)
        if not res.face_landmarks:
            return None
        n_faces = len(res.face_landmarks)
        best = 0
        if n_faces > 1:
            # Birden fazla yüz varsa kadrajda alanı en büyük olan ana yüzü seç
            areas = []
            for flm in res.face_landmarks:
                xs = [p.x for p in flm]
                ys = [p.y for p in flm]
                areas.append((max(xs) - min(xs)) * (max(ys) - min(ys)))
            best = int(np.argmax(areas))
        pts = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[best]], dtype=np.float64)
        xs_px = pts[:, 0] * pw - pad_x
        ys_px = pts[:, 1] * ph - pad_y
        lm2d = np.stack([xs_px, ys_px], axis=1)
        # MediaPipe'ta z, x ile aynı ölçekte; küçük z = kameraya yakın
        lm3d = np.stack([xs_px, -ys_px, -pts[:, 2] * pw], axis=1)
        blend = {}
        if res.face_blendshapes and best < len(res.face_blendshapes):
            blend = {c.category_name: float(c.score) for c in res.face_blendshapes[best]}
        return dict(lm2d=lm2d, lm3d=lm3d, blend=blend, wh=(w, h), n_faces=n_faces)


class Embedded:
    """mp2flame.npz: 105 MediaPipe noktasının FLAME üçgeni + barisentrik koordinatı."""

    def __init__(self, faces, path=MP2FLAME, device="cpu"):
        d = np.load(path)
        self.mp_idx = d["mp_idx"].astype(np.int64)
        self.tri = torch.as_tensor(d["tri"].astype(np.int64), device=device)
        self.bary = torch.as_tensor(d["bary"], dtype=torch.float32, device=device)
        self.faces = torch.as_tensor(faces.astype(np.int64), device=device)
        self.nose = torch.as_tensor([int(i) in NOSE_MP for i in self.mp_idx], device=device)

    def points(self, V):
        """V (...,5023,3) -> (...,105,3)"""
        tv = V[..., self.faces[self.tri], :]            # (...,105,3,3)
        return (tv * self.bary[..., None]).sum(-2)

    def normals(self, V):
        tv = V[..., self.faces[self.tri], :]
        n = torch.cross(tv[..., 1, :] - tv[..., 0, :], tv[..., 2, :] - tv[..., 0, :], dim=-1)
        return torch.nn.functional.normalize(n, dim=-1)


def _load_mp_canonical(task_path=TASK_PATH):
    """face_landmarker.task içindeki resmi 468 noktalı MediaPipe kanonik 3D yüz modelini okur."""
    with zipfile.ZipFile(task_path) as z:
        raw = z.read("geometry_pipeline_metadata_landmarks.binarypb")

    def read_varint(b, pos):
        val, shift = 0, 0
        while True:
            c = b[pos]
            pos += 1
            val |= (c & 0x7F) << shift
            if not (c & 0x80):
                break
            shift += 7
        return val, pos

    _, i = read_varint(raw, 0)
    ln, i = read_varint(raw, i)
    sub = raw[i:i + ln]

    pos = 0
    verts_f = []
    while pos < len(sub):
        t, pos = read_varint(sub, pos)
        fn, wt = t >> 3, t & 7
        if wt == 0:
            _, pos = read_varint(sub, pos)
        elif wt == 5:
            v = struct.unpack("<f", sub[pos:pos + 4])[0]
            pos += 4
            if fn == 3:
                verts_f.append(v)
        elif wt == 2:
            l, pos = read_varint(sub, pos)
            if fn == 3:
                verts_f = np.frombuffer(sub[pos:pos + l], dtype="<f4")
            pos += l
        else:
            break
    return np.asarray(verts_f, dtype=np.float64).reshape(-1, 5)[:, :3]


def _closest_point_on_mesh(points, V, F):
    """Her 3D nokta için FLAME üçgen ağı üzerindeki en yakın (tri, bary) konumunu bulur."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    centroids = (A + B + C) / 3.0
    tris, barys = [], []
    for p in points:
        cand = np.argsort(((centroids - p) ** 2).sum(axis=1))[:48]
        best_d2, best_tri, best_b = 1e9, 0, np.array([1.0, 0.0, 0.0])
        for ti in cand:
            a, b, c_ = A[ti], B[ti], C[ti]
            ab, ac, ap = b - a, c_ - a, p - a
            d1, d2 = ab @ ap, ac @ ap
            if d1 <= 0 and d2 <= 0:
                bary = np.array([1.0, 0.0, 0.0])
            else:
                bp = p - b
                d3, d4 = ab @ bp, ac @ bp
                if d3 >= 0 and d4 <= d3:
                    bary = np.array([0.0, 1.0, 0.0])
                else:
                    vc = d1 * d4 - d3 * d2
                    if vc <= 0 and d1 >= 0 and d3 <= 0:
                        t = d1 / (d1 - d3)
                        bary = np.array([1.0 - t, t, 0.0])
                    else:
                        cp = p - c_
                        d5, d6 = ab @ cp, ac @ cp
                        if d6 >= 0 and d5 <= d6:
                            bary = np.array([0.0, 0.0, 1.0])
                        else:
                            vb = d5 * d2 - d1 * d6
                            if vb <= 0 and d2 >= 0 and d6 <= 0:
                                t = d2 / (d2 - d6)
                                bary = np.array([1.0 - t, 0.0, t])
                            else:
                                va = d3 * d6 - d5 * d4
                                if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
                                    t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                                    bary = np.array([0.0, 1.0 - t, t])
                                else:
                                    den = 1.0 / (va + vb + vc)
                                    vv, ww = vb * den, vc * den
                                    bary = np.array([1.0 - vv - ww, vv, ww])
            q = bary[0] * a + bary[1] * b + bary[2] * c_
            dist2 = float(((p - q) ** 2).sum())
            if dist2 < best_d2:
                best_d2, best_tri, best_b = dist2, int(ti), bary
        tris.append(best_tri)
        barys.append(best_b)
    return np.asarray(tris, dtype=np.int64), np.asarray(barys, dtype=np.float32)


class DenseNoseEmbedded:
    """Burun ince ayarı için yoğun 52 noktalı dış-burun eşlemesi (13 resmi + 39 TPS transfer).
    Resmi 105 noktalı mp2flame.npz'yi değiştirmeden yalnız refine_nose için daha yüksek burun detayı sağlar."""

    def __init__(self, verts, faces, base_emb, task_path=TASK_PATH, device="cpu"):
        V_fl = np.asarray(verts, dtype=np.float64)
        F_fl = np.asarray(faces, dtype=np.int64)
        V_mp = _load_mp_canonical(task_path)

        mp_idx = np.asarray(base_emb.mp_idx, dtype=np.int64)
        tri_b = base_emb.tri.detach().cpu().numpy().astype(np.int64)
        bary_b = base_emb.bary.detach().cpu().numpy().astype(np.float32)

        P_fl = (V_fl[F_fl[tri_b]] * bary_b[:, :, None]).sum(1)
        P_mp = V_mp[mp_idx]
        rbf = RBFInterpolator(P_mp, P_fl, kernel="thin_plate_spline", smoothing=1e-4)

        existing = set(int(x) for x in mp_idx)
        extra = [k for k in EXTRA_NOSE_MP if k not in existing]
        tri_e, bary_e = _closest_point_on_mesh(rbf(V_mp[extra]), V_fl, F_fl)

        keep_off = np.array([int(m) in NOSE_MP for m in mp_idx])
        self.mp_idx = np.concatenate([mp_idx[keep_off], np.asarray(extra, dtype=np.int64)])
        self.tri = torch.as_tensor(np.concatenate([tri_b[keep_off], tri_e]), dtype=torch.int64, device=device)
        self.bary = torch.as_tensor(np.concatenate([bary_b[keep_off], bary_e]), dtype=torch.float32, device=device)
        self.faces = torch.as_tensor(F_fl, dtype=torch.int64, device=device)
        self.nose = torch.ones(len(self.mp_idx), dtype=torch.bool, device=device)

    def points(self, V):
        tv = V[..., self.faces[self.tri], :]
        return (tv * self.bary[..., None]).sum(-2)

    def normals(self, V):
        tv = V[..., self.faces[self.tri], :]
        n = torch.cross(tv[..., 1, :] - tv[..., 0, :], tv[..., 2, :] - tv[..., 0, :], dim=-1)
        return torch.nn.functional.normalize(n, dim=-1)


def similarity_fit(P, Q):
    """Umeyama: Q ≈ s·R·P + t (yansıma yok). P,Q (N,3) -> R(3,3), s, t(3)."""
    mp_, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp_, Q - mq
    U, S, Vt = np.linalg.svd(Qc.T @ Pc / len(P))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / Pc.var(0).sum()
    t = mq - s * R @ mp_
    return R, float(s), t


def euler_yxz_deg(R):
    """Kameraya göre baş açıları (derece): (yaw, pitch, roll).
    yaw + = kişinin SAĞ yanağı görünür (right45), pitch + = yukarı/aşağı eğim, roll = yana yatma."""
    yaw, pitch, roll = Rotation.from_matrix(R).as_euler("yxz", degrees=True)
    return float(yaw), float(pitch), float(roll)


def yaw_deg(R):
    """Kameraya göre baş yaw'ı. + = burun görüntünün sağına dönük = kişinin SAĞ yanağı görünür (right45)."""
    return float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
