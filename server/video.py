"""İsteğe bağlı kısa videodan fotoğrafları tamamlayan en fazla iki açı seçer."""
from io import BufferedReader

import cv2
import numpy as np

from geometry.landmarks import similarity_fit, yaw_deg


def select_video_views(stream, detector, fitter, observations):
    signature = stream.read(12)
    stream.seek(0)
    # MP4/MOV kapsayıcısını yerel bayt akışından aç.
    if signature[4:8] != b"ftyp":
        return {}
    template = fitter.emb.points(fitter.flame())[0].detach().cpu().numpy()

    def yaw(detection):
        rot, _, _ = similarity_fit(template, detection["lm3d"][fitter.emb.mp_idx])
        return yaw_deg(rot)

    existing = [yaw(obs) for obs in observations.values()]
    best = {}
    capture = cv2.VideoCapture()
    reader = BufferedReader(stream)
    try:
        if not capture.open(reader, cv2.CAP_FFMPEG, []):
            return {}
        length = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        size = capture.get(cv2.CAP_PROP_FRAME_WIDTH) * capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not np.isfinite(length) or not 1 <= length or not 0 < size <= 4096*2160:
            return {}
        for index in np.unique(np.linspace(0, length-1, 16).astype(np.int64)):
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
            angle = yaw(detection)
            gap = min(abs(angle-a) for a in existing)
            if not 18 <= abs(angle) <= 95 or gap < 12:
                continue
            x, y, w, h = cv2.boundingRect(detection["lm2d"].astype(np.float32))
            crop = bgr[max(0,y):max(0,y+h), max(0,x):max(0,x+w)]
            if not crop.size:
                continue
            gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (256, 256))
            focus = cv2.Laplacian(gray, cv2.CV_32F).var()
            if focus < 40 or not 60 <= gray.mean() <= 200:
                continue
            key = "video_right" if angle > 0 else "video_left"
            score = gap * np.log1p(focus)
            if key not in best or score > best[key][0]:
                best[key] = (score, rgb, detection)
    except (cv2.error, OSError, np.linalg.LinAlgError):
        # Bozuk/eksik video, kullanılabilir fotoğrafların işlenmesini engellemez.
        pass
    finally:
        capture.release()
        reader.detach()
    return {key: (rgb, detection) for key, (_, rgb, detection) in best.items()}
