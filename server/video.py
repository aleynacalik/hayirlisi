"""Kısa videodan açı seçimi.

- select_video_views: fotoğrafları tamamlayan en fazla iki ek açı seçer (fotoğraf + video).
- select_video_slots: yalnız video verildiğinde ön, sağ çapraz ve sol çapraz karelerini seçer.
"""
from io import BufferedReader

import cv2
import numpy as np

from geometry.landmarks import similarity_fit, yaw_deg

# Yalnız video modunda zorunlu yuvalar: hedef yaw ve kabul edilen aralık (derece, + = sağ çapraz).
SLOT_TARGETS = {
    "front": (0.0, (-15.0, 15.0)),
    "right45": (45.0, (25.0, 70.0)),
    "left45": (-45.0, (-70.0, -25.0)),
}


def _yaw_function(fitter):
    template = fitter.emb.points(fitter.flame())[0].detach().cpu().numpy()

    def yaw(detection):
        rot, _, _ = similarity_fit(template, detection["lm3d"][fitter.emb.mp_idx])
        return yaw_deg(rot)

    return yaw


def _frames(stream, detector, yaw, count):
    """Videodan eşit aralıklı `count` kare okur; yüzü bulunan, net ve iyi pozlanmış kareleri verir.

    -> (rgb, detection, yaw_derece, netlik) üreteci. MP4/MOV değilse ya da açılamazsa hiçbir şey vermez.
    """
    signature = stream.read(12)
    stream.seek(0)
    # MP4/MOV kapsayıcısını yerel bayt akışından aç.
    if signature[4:8] != b"ftyp":
        return
    capture = cv2.VideoCapture()
    reader = BufferedReader(stream)
    try:
        if not capture.open(reader, cv2.CAP_FFMPEG, []):
            return
        length = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        size = capture.get(cv2.CAP_PROP_FRAME_WIDTH) * capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not np.isfinite(length) or not 1 <= length or not 0 < size <= 4096*2160:
            return
        for index in np.unique(np.linspace(0, length-1, count).astype(np.int64)):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                continue
            ok, bgr = capture.read()
            if not ok:
                continue
            scale = min(1, 1280 / max(bgr.shape[:2]))
            if scale < 1:
                bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            detection = detector.detect(rgb)
            if detection is None:
                continue
            x, y, w, h = cv2.boundingRect(detection["lm2d"].astype(np.float32))
            crop = bgr[max(0,y):max(0,y+h), max(0,x):max(0,x+w)]
            if not crop.size:
                continue
            gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (256, 256))
            focus = cv2.Laplacian(gray, cv2.CV_32F).var()
            if focus < 40 or not 60 <= gray.mean() <= 200:
                continue
            yield rgb, detection, yaw(detection), focus
    except (cv2.error, OSError, np.linalg.LinAlgError):
        # Bozuk/eksik video çökme yerine "kare bulunamadı" olarak sonuçlanır.
        return
    finally:
        capture.release()
        reader.detach()


def select_video_views(stream, detector, fitter, observations):
    yaw = _yaw_function(fitter)
    existing = [yaw(obs) for obs in observations.values()]
    best = {}
    for rgb, detection, angle, focus in _frames(stream, detector, yaw, 16):
        gap = min(abs(angle-a) for a in existing)
        if not 18 <= abs(angle) <= 95 or gap < 12:
            continue
        key = "video_right" if angle > 0 else "video_left"
        score = gap * np.log1p(focus)
        if key not in best or score > best[key][0]:
            best[key] = (score, rgb, detection)
    return {key: (rgb, detection) for key, (_, rgb, detection) in best.items()}


def select_video_slots(stream, detector, fitter, count=32):
    """Yalnız video modu: her zorunlu yuva için hedef açıya en yakın net kareyi seçer.

    -> {"front"|"right45"|"left45": (rgb, detection)}; aralığında kare bulunamayan yuva eksik kalır.
    """
    yaw = _yaw_function(fitter)
    best = {}
    for rgb, detection, angle, focus in _frames(stream, detector, yaw, count):
        for slot, (target, (low, high)) in SLOT_TARGETS.items():
            if not low <= angle <= high:
                continue
            # Hedefe yakınlık öncelikli; eşit yakınlıkta daha net kare kazanır.
            score = -abs(angle - target) + 2.0 * np.log1p(focus)
            if slot not in best or score > best[slot][0]:
                best[slot] = (score, rgb, detection)
    return {slot: (rgb, detection) for slot, (_, rgb, detection) in best.items()}
