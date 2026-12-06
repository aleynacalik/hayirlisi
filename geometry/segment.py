"""MediaPipe Image Segmenter (selfie_multiclass_256x256, Apache 2.0) sarmalayıcısı.

Sınıflar (selfie_multiclass_256x256.tflite):
    0 = background (arka plan)
    1 = hair       (saç)
    2 = body_skin  (boyun / vücut teni)
    3 = face_skin  (yüz + kulak teni)
    4 = clothes    (kıyafet)
    5 = others     (aksesuar / diğer)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SEGMENTER_PATH = REPO / "assets" / "selfie_multiclass_256x256.tflite"

CLASS_NAMES = ("background", "hair", "body_skin", "face_skin", "clothes", "others")


class Segmenter:
    """selfie_multiclass_256x256 ile her fotoğrafta saç, yüz-ten, boyun-ten ve arka plan maskeleri çıkarır."""

    def __init__(self, model_path: Path = SEGMENTER_PATH):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Segmentasyon modeli bulunamadı: {model_path.name}. "
                "assets/selfie_multiclass_256x256.tflite indirilmelidir."
            )
        opts = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            output_category_mask=False,
            output_confidence_masks=True,
        )
        self._seg = mp.tasks.vision.ImageSegmenter.create_from_options(opts)

    def segment(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        """RGB uint8 (H, W, 3) -> tam çözünürlükte yumuşak olasılık ve ikili sınıf maskeleri."""
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._seg.segment(mp_img)
        confs = res.confidence_masks
        # Olasılık haritalarını doğrusal büyüt -> 256x256 merdiven basamağı olmadan pürüzsüz sınır
        probs = np.empty((len(confs), h, w), dtype=np.float32)
        for i, cm in enumerate(confs):
            arr = cm.numpy_view()
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            if arr.shape != (h, w):
                arr = cv2.resize(arr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            probs[i] = arr

        cls = np.argmax(probs, axis=0)
        out: dict[str, np.ndarray] = {name: (cls == idx) for idx, name in enumerate(CLASS_NAMES)}
        out["head_fg"] = out["face_skin"] | out["hair"] | out["body_skin"]
        out["face_hair"] = out["face_skin"] | out["hair"]
        out["face_hair_prob"] = probs[1] + probs[3]
        out["head_fg_prob"] = probs[1] + probs[2] + probs[3]
        out["hair_prob"] = probs[1]
        out["face_prob"] = probs[3]
        out["bg_prob"] = probs[0] + probs[4]
        return out
