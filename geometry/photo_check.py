"""F2: fotoğraf kontrolü. Sade Türkçe uyarılar ve poz/ışık/netlik doğrulaması.

check_photo(rgb, slot, detector) ->
    {"ok": bool, "slot_detected": str|None, "yaw": float|None, "warnings": [str]}

Yaw işareti (ayna testiyle doğrulandı):
    + = kişinin SAĞ yanağı kameraya dönük (right45)
    - = kişinin SOL yanağı kameraya dönük (left45)
"""
import cv2
import numpy as np
import torch

from .flame import FlameLinear
from .landmarks import Embedded, euler_yxz_deg, similarity_fit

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
    "front": (-15, 15),
    "right45": (20, 68),
    "left45": (-68, -20),
    "right90": (68, 115),
    "left90": (-115, -68),
}


def _slot_from_yaw(yaw):
    for name, (lo, hi) in SLOT_RANGES.items():
        if lo <= yaw <= hi:
            return name
    return None


def _friendly(slot):
    return {"front": "ön", "right45": "sağ çapraz", "left45": "sol çapraz",
            "right90": "sağ profil", "left90": "sol profil",
            "right_side": "sağ dik", "left_side": "sol dik", "back": "kafa arkası"}.get(slot, slot)


def _check_head_by_segmenter(rgb, slot, segmenter):
    """Sağ dik, sol dik ve kafa arkası kutucukları için yüz aramadan segmenter tabanlı kontrol."""
    h, w = rgb.shape[:2]
    seg = segmenter.segment(rgb)
    fg = seg["face_hair"] if seg["face_hair"].any() else seg["head_fg"]
    fg_ratio = float(fg.mean())
    if fg_ratio < 0.04:
        msg = (
            "Fotoğrafta kafa görünmüyor, kafa arkasını kadraja ortalayarak çekin"
            if slot == "back"
            else "Fotoğrafta baş profili görünmüyor, başınızı kadraja ortalayarak tekrar çekin"
        )
        return dict(ok=False, slot_detected=None, yaw=None, warnings=[msg])

    warnings = []
    ys, xs = np.nonzero(fg)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    head_ratio = float((y1 - y0) / max(h, 1))
    if head_ratio < 0.22:
        warnings.append("Baş kadrajda çok küçük, kameraya biraz yaklaşın")

    crop = rgb[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)]
    sharpness = 0.0
    if crop.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (256, 256))
        m = float(gray.mean())
        scale = 128.0 / max(m, 8.0)
        gray_norm = np.clip(gray.astype(np.float64) * scale, 0.0, 255.0)
        sharpness = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
        if sharpness < 25:
            warnings.append("Fotoğraf bulanık, daha net bir fotoğraf çekin")
        if m < 45:
            warnings.append("Fotoğraf çok karanlık, daha aydınlık ortamda çekin")
        elif m > 210:
            warnings.append("Fotoğraf çok parlak, doğrudan ışıktan kaçının")

    default_yaw = 180.0 if slot == "back" else (90.0 if slot == "right_side" else -90.0)
    return dict(
        ok=True,
        slot_detected=slot,
        yaw=default_yaw,
        pitch=0.0,
        face_ratio=round(head_ratio, 3),
        sharpness=round(sharpness, 1),
        warnings=warnings,
    )


def check_photo(rgb, slot, detector, segmenter=None):
    # Yeni 3 kafa-tamamlama kutusu (sağ dik, sol dik, kafa arkası): yüz algılama zorunlu değil
    if slot in ("right_side", "left_side", "back"):
        if segmenter is not None:
            return _check_head_by_segmenter(rgb, slot, segmenter)
        default_yaw = 180.0 if slot == "back" else (90.0 if slot == "right_side" else -90.0)
        return dict(ok=True, slot_detected=slot, yaw=default_yaw, pitch=0.0, warnings=[])

    warnings = []
    det = detector.detect(rgb)
    if det is None:
        return dict(
            ok=False,
            slot_detected=None,
            yaw=None,
            warnings=["Yüz bulunamadı. Yüzünüzün kadrajda yeterince büyük ve net olduğundan emin olun"],
        )

    if det.get("n_faces", 1) > 1:
        warnings.append("Fotoğrafta birden fazla yüz var, tek kişiyle tekrar çekin")

    h, w = rgb.shape[:2]
    P0, ii = _template_points()
    R, _, _ = similarity_fit(P0, det["lm3d"][ii])
    yaw, pitch, roll = euler_yxz_deg(R)
    detected = _slot_from_yaw(yaw)

    if detected is None:
        if slot == "front":
            warnings.append("Başınız hafif dönük, tam karşıya bakacak şekilde düzeltin")
        elif slot in ("right45", "left45"):
            warnings.append("Baş açısı 45° için ara bölgede, başınızı biraz daha çevirin")
        else:
            warnings.append("Baş açısı beklenen pozlardan farklı, yüzünüzü ön, 45° ya da profil çekin")
    elif detected != slot:
        warnings.append(
            f"Bu fotoğraf {_friendly(detected)} gibi görünüyor ({_friendly(slot)} alanına yüklendi). "
            "Sonuç etkilenmez, ancak doğru alana yüklemeniz önerilir"
        )

    if abs(roll) > 12.0:
        warnings.append("Baş yana yatık, başınızı dik tutup tekrar çekin")
    if abs(pitch) > 12.0:
        warnings.append("Baş yukarı veya aşağı eğik, tam karşıya bakarak çekin")

    # yüzün kadrajdaki payı ve kenara taşma
    xy = det["lm2d"]
    x0, y0 = xy.min(0)
    x1, y1 = xy.max(0)
    face_ratio = float((y1 - y0) / max(h, 1))
    if face_ratio < 0.25:
        warnings.append("Yüz çok küçük, kameraya biraz yaklaşın")
    if x0 < 0.01 * w or y0 < 0.01 * h or x1 > 0.99 * w or y1 > 0.99 * h:
        warnings.append("Yüz kadrajdan taşıyor, biraz uzaklaşın")

    # bulanıklık ve ışık (yüz kutusunda)
    xa, xb = int(max(x0, 0)), int(min(x1, w))
    ya, yb = int(max(y0, 0)), int(min(y1, h))
    crop = rgb[ya:yb, xa:xb]
    sharpness = 0.0
    if crop.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (256, 256))
        m = float(gray.mean())
        # Parlaklığa göre normalize Laplacian varyansı: karanlık net fotoğrafta yanlış "bulanık" alarmı vermez
        scale = 128.0 / max(m, 8.0)
        gray_norm = np.clip(gray.astype(np.float64) * scale, 0.0, 255.0)
        sharpness = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
        if sharpness < 40:
            warnings.append("Fotoğraf bulanık, net bir fotoğraf çekin")
        if m < 60:
            warnings.append("Fotoğraf çok karanlık, daha aydınlık ortamda çekin")
        elif m > 190 or float((gray >= 245).mean()) > 0.15:
            warnings.append("Fotoğraf çok parlak, doğrudan ışıktan kaçının")

    # ifade
    b = det["blend"]
    smile = (b.get("mouthSmileLeft", 0) + b.get("mouthSmileRight", 0)) / 2
    if smile > 0.35 or b.get("jawOpen", 0) > 0.25:
        warnings.append("Nötr ifadeyle çekin (gülümsemeyin, ağzınızı kapalı tutun)")

    return dict(
        ok=True,
        slot_detected=detected,
        yaw=round(yaw, 1),
        pitch=round(pitch, 1),
        face_ratio=round(face_ratio, 3),
        sharpness=round(sharpness, 1),
        warnings=warnings,
    )
