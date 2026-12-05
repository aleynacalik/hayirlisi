"""Gerçek fotoğraf seti için SAYISAL özet (görüntü/landmark yazdırmaz).

Kullanım: python -m geometry.eval_photos C:\\hack_data\\photos
Her kişi klasöründe front, right45, left45 (jpg/jpeg/jfif/png/heic) aranır.
Basılan: yuva, algılanan yuva, yaw, uyarılar, izdüşüm hatası (px), süre (sn).
"""
import sys
import time
from pathlib import Path

from .fit import Fitter
from .landmarks import Detector, load_image
from .nose import refine_nose
from .photo_check import check_photo

SLOTS = ("front", "right45", "left45")
EXTS = (".jpg", ".jpeg", ".jfif", ".png", ".heic")


def main(root):
    det = Detector()
    fitter = Fitter()
    for person in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        print(f"\n=== {person.name} ===")
        files = {s: next((f for f in person.iterdir() if f.stem.lower() == s and f.suffix.lower() in EXTS), None)
                 for s in SLOTS}
        images, obs = {}, {}
        for s, f in files.items():
            if f is None:
                print(f"  {s:8s}: dosya yok")
                continue
            rgb = load_image(f)
            c = check_photo(rgb, s, det)
            print(f"  {s:8s}: yaw={c['yaw']}  algılanan={c['slot_detected']}  ok={c['ok']}  boyut={rgb.shape[1]}x{rgb.shape[0]}")
            for w in c["warnings"]:
                print(f"           uyarı: {w}")
            d = det.detect(rgb)
            if d is not None:
                images[s], obs[s] = rgb, d
        if "front" not in obs:
            print("  -> ön fotoğrafta yüz yok, oturtma atlandı")
            continue
        t0 = time.time()
        res = fitter.fit_observations(obs, images)
        t1 = time.time()
        res2 = refine_nose(fitter, res, obs)
        t2 = time.time()
        for v, e in res.reproj_px.items():
            print(f"  oturtma  {v:8s}: tüm {e['all']:.2f} px, burun {e['nose']:.2f} px")
        for v, e in res2.reproj_px.items():
            print(f"  ince ayar {v:8s}: burun {e['nose']:.2f} px")
        print(f"  süre: oturtma {t1 - t0:.1f} sn, burun {t2 - t1:.1f} sn  | ölçek k={res.scale_k:.4f} | ofset: {res2.nose_info}")


if __name__ == "__main__":
    main(sys.argv[1])
