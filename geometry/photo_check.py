"""F2: fotoğraf kontrolü. Sade Türkçe uyarılar, yuva (slot) otomatik düzeltme.

check_photo(rgb, slot, detector) ->
    {"ok": bool, "slot_detected": str|None, "yaw": float|None, "warnings": [str]}

Yaw işareti: + = kişinin SAĞ yanağı görünür (right45), - = SOL yanağı görünür (left45).
(Gerçek fotoğrafta işaretin doğruluğu K4'ün setiyle teyit edilmeli.)
"""
import cv2
import numpy as np
import torch

from .flame import FlameLinear
from .landmarks import Embedded, similarity_fit, yaw_deg

_P0 = None


def _template_points():
    global _P0
    if _P0 is None:
        fl = FlameLinear(device="cpu")
        emb = Embedded(fl.faces)
        with torch.no_grad():
            _P0 = (emb.points(fl()).numpy()[0].astype(np.float64), emb.mp_idx)
    return _P0


# Yuva -> kabul edilen yaw aralığı (derece)
SLOT_RANGES = {
    "front": (-12, 12),
    "right45": (25, 65),
    "left45": (-65, -25),
    "right90": (65, 110),
    "left90": (-110, -65),
}


def _slot_from_yaw(yaw):
    for name, (lo, hi) in SLOT_RANGES.items():
        if lo <= yaw <= hi:
            return name
    return None


def _friendly(slot):
    return {"front": "ön", "right45": "sağ çapraz", "left45": "sol çapraz",
            "right90": "sağ profil", "left90": "sol profil"}.get(slot, slot)


def check_photo(rgb, slot, detector):
    warnings = []
    det = detector.detect(rgb)
    if det is None:
        return dict(ok=False, slot_detected=None, yaw=None, warnings=["Yüz bulunamadı"])

    h, w = rgb.shape[:2]
    P0, ii = _template_points()
    R, _, _ = similarity_fit(P0, det["lm3d"][ii])
    yaw = yaw_deg(R)
    detected = _slot_from_yaw(yaw)

    if detected is None:
        warnings.append("Baş açısı beklenen pozlardan farklı, yüzünüzü ön, 45° ya da profil çekin")
    elif detected != slot:
        warnings.append(f"Bu fotoğraf {_friendly(detected)} gibi görünüyor, "
                        f"{_friendly(slot)} alanına yüklendi; otomatik düzeltildi")

    # yüzün kadrajdaki payı ve kenara taşma
    xy = det["lm2d"]
    x0, y0 = xy.min(0)
    x1, y1 = xy.max(0)
    if (y1 - y0) / h < 0.25:
        warnings.append("Yüz çok küçük, kameraya biraz yaklaşın")
    if x0 < 0.01 * w or y0 < 0.01 * h or x1 > 0.99 * w or y1 > 0.99 * h:
        warnings.append("Yüz kadrajdan taşıyor, biraz uzaklaşın")

    # bulanıklık ve ışık (yüz kutusunda)
    xa, xb = int(max(x0, 0)), int(min(x1, w))
    ya, yb = int(max(y0, 0)), int(min(y1, h))
    crop = rgb[ya:yb, xa:xb]
    if crop.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (256, 256))
        if cv2.Laplacian(gray, cv2.CV_64F).var() < 40:
            warnings.append("Fotoğraf bulanık, net bir fotoğraf çekin")
        m = float(gray.mean())
        if m < 60:
            warnings.append("Fotoğraf çok karanlık, daha aydınlık ortamda çekin")
        elif m > 200:
            warnings.append("Fotoğraf çok parlak, doğrudan ışıktan kaçının")

    # ifade
    b = det["blend"]
    smile = (b.get("mouthSmileLeft", 0) + b.get("mouthSmileRight", 0)) / 2
    if smile > 0.35 or b.get("jawOpen", 0) > 0.25:
        warnings.append("Nötr ifadeyle çekin (gülümsemeyin, ağzınızı kapalı tutun)")

    return dict(ok=True, slot_detected=detected, yaw=round(yaw, 1), warnings=warnings)
