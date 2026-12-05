"""Görüntü yükleme, MediaPipe Face Landmarker, FLAME yüzeyindeki 105 nokta, benzerlik (Umeyama).

Gizlilik: bu modül fotoğrafları diske yazmaz, noktaları/pikselleri ekrana basmaz.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
TASK_PATH = REPO / "assets" / "face_landmarker.task"
MP2FLAME = REPO / "contract" / "mp2flame.npz"

# MediaPipe burun noktaları (mp2flame içindekilerden): burun kanatları, sırt, uç
NOSE_MP = {2, 4, 5, 6, 97, 98, 129, 168, 195, 197, 327, 358}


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
    """MediaPipe Face Landmarker (tek yüz). Süreç başında bir kez oluşturulur."""

    def __init__(self, task_path=TASK_PATH):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(task_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)

    def detect(self, rgb):
        """-> None (yüz yok) veya dict: lm2d (478,2) px, lm3d (478,3) px (x,-y,-z yönü ham), blend, wh."""
        h, w = rgb.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._lm.detect(img)
        if not res.face_landmarks:
            return None
        pts = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float64)
        lm2d = pts[:, :2] * [w, h]
        # MediaPipe'ta z, x ile aynı ölçekte; küçük z = kameraya yakın
        lm3d = np.stack([pts[:, 0] * w, -pts[:, 1] * h, -pts[:, 2] * w], axis=1)
        blend = {}
        if res.face_blendshapes:
            blend = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
        return dict(lm2d=lm2d, lm3d=lm3d, blend=blend, wh=(w, h))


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


def yaw_deg(R):
    """Kameraya göre baş yaw'ı. + = burun görüntünün sağına dönük = kişinin SAĞ yanağı görünür (right45)."""
    return float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
