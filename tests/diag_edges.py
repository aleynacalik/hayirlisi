#!/usr/bin/env python
"""Kenar/silüet teşhis betiği (Adım 0).

MediaPipe Image Segmenter (selfie_multiclass_256x256) ile saç, yüz-ten ve arka plan
maskelerini çıkarır; oturtulmuş FLAME mesh'inin her görünümdeki izdüşüm silüetiyle
karşılaştırır.

Görüntü kaydetmez veya göstermez — yalnızca sayısal metrikler yazdırır.
IoU < 0.90 -> sorun ağırlıkla geometride.
IoU >= 0.90 ama kenarlar kötüyse -> sorun ağırlıkla dokuda.

Kullanım:
  python tests/diag_edges.py --photos /yol/klasor_veya_dosyalar...
  python tests/diag_edges.py --front f.jpg --right45 r.jpg --left45 l.jpg [--right90 r90.jpg]
  python tests/diag_edges.py --synth    # gerçek yüz olmadan yapay FLAME doğrulaması
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from geometry.fit import Fitter
from geometry.landmarks import Detector, load_image, similarity_fit, yaw_deg
from geometry.nose import refine_nose
from geometry.segment import Segmenter
from server.reconstruction import assign_slots, prepare_view_masks

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}


def rasterize_flame_silhouette(shape: tuple[int, int], camera: dict, verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Oturtulmuş FLAME kafasının tam çözünürlüklü içbükey izdüşüm silüeti (bool HxW)."""
    h, w = shape[:2]
    proj = (verts @ camera["R"].T)[:, :2] * np.array([camera["s"], -camera["s"]], dtype=np.float64) + camera["t"][:2]
    pts = np.rint(proj).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    tris = pts[faces]
    for tri in tris:
        cv2.fillConvexPoly(mask, tri, 1)
    return mask != 0


def _region_masks_3d(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FLAME kanonik kafa üzerinde çene hattı ve kulak köşe maskeleri."""
    y = verts[:, 1]
    z = verts[:, 2]
    x_abs = np.abs(verts[:, 0])
    y_min, y_max = float(y.min()), float(y.max())
    z_min, z_max = float(z.min()), float(z.max())
    y_span = max(y_max - y_min, 1e-4)
    z_span = max(z_max - z_min, 1e-4)
    z_mid = z_min + 0.48 * z_span
    x_half = max(abs(float(verts[:, 0].min())), abs(float(verts[:, 0].max())), 1e-4)

    # Çene ve alt yanak konturu (yüzün alt yarısı, boyun üstü, ön-yan)
    jaw = (
        (y >= y_min + 0.16 * y_span)
        & (y <= y_min + 0.48 * y_span)
        & (z >= z_mid + 0.02 * z_span)
    )
    # Kulak kepçesi (dış yanda |x| > 0.78 * x_half, orta yükseklik, orta derinlik)
    ear = (
        (x_abs >= 0.78 * x_half)
        & (y >= y_min + 0.36 * y_span)
        & (y <= y_min + 0.64 * y_span)
        & (z >= z_mid - 0.10 * z_span)
        & (z <= z_mid + 0.16 * z_span)
    )
    return jaw, ear


def _boundary_pixels(mask: np.ndarray) -> np.ndarray:
    u8 = mask.astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    er = cv2.erode(u8, k)
    return (u8 ^ er) != 0


def _distance_to_boundary(mask: np.ndarray) -> np.ndarray:
    """Her pikselin verilen maskenin dış sınırına Öklid uzaklığı (px)."""
    bnd = _boundary_pixels(mask)
    if not bnd.any():
        return np.full(mask.shape, np.nan, dtype=np.float32)
    return cv2.distanceTransform((~bnd).astype(np.uint8), cv2.DIST_L2, 5)


def evaluate_view(
    view: str,
    camera: dict,
    verts: np.ndarray,
    faces: np.ndarray,
    seg: dict[str, np.ndarray],
) -> dict:
    """Tek görünüm için silüet IoU, taşma/eksik oranları ve çene/kulak sınır mesafeleri."""
    h, w = seg["face_skin"].shape
    flame_sil = rasterize_flame_silhouette((h, w), camera, verts, faces)

    # FLAME baş+üst-boyun dikey aralığı (gövde/omuz pikselleri IoU'yu çarpıtmasın)
    fy, fx = np.nonzero(flame_sil)
    if not len(fy):
        return {"view": view, "error": "boş silüet"}
    y_top = max(0, int(fy.min()) - int(0.08 * (fy.max() - fy.min())))
    y_bot = min(h, int(fy.max()) + 1)
    head_roi = np.zeros((h, w), dtype=bool)
    head_roi[y_top:y_bot, :] = True

    fg_head = seg["head_fg"] & head_roi          # yüz-ten + saç + boyun-ten (baş bölgesi)
    fg_fh = seg["face_hair"] & head_roi          # yüz-ten + saç
    fg_face = seg["face_skin"] & head_roi        # yalnız yüz-ten

    inter = (flame_sil & fg_head).sum()
    union = (flame_sil | fg_head).sum()
    iou_head = float(inter / max(union, 1))

    # Saçsız üst-kafa dışındaki saf yüz+saç bölgesi IoU (çene altındaki boyun/yaka hariç)
    inter_fh = (flame_sil & fg_fh).sum()
    union_fh = (flame_sil | fg_fh).sum()
    iou_fh = float(inter_fh / max(union_fh, 1))

    flame_area = max(int(flame_sil.sum()), 1)
    overflow_pct = 100.0 * float((flame_sil & ~fg_head).sum()) / flame_area
    underflow_head_pct = 100.0 * float((fg_head & ~flame_sil).sum()) / max(int(fg_head.sum()), 1)
    underflow_face_pct = 100.0 * float((fg_face & ~flame_sil).sum()) / max(int(fg_face.sum()), 1)

    # Çene ve kulak bölgelerinde FLAME dış sınırının gerçek maske sınırına ortalama uzaklığı (px)
    jaw_v, ear_v = _region_masks_3d(verts)
    proj = (verts @ camera["R"].T)[:, :2] * np.array([camera["s"], -camera["s"]], dtype=np.float64) + camera["t"][:2]
    cam_z = (verts @ camera["R"].T)[:, 2]

    # FLAME dış kenar pikselleri
    flame_bnd = _boundary_pixels(flame_sil)
    dist_fg_bnd = _distance_to_boundary(fg_head)
    dist_face_bnd = _distance_to_boundary(fg_face) if fg_face.any() else dist_fg_bnd

    def region_bnd_dist(v_mask: np.ndarray, dist_map: np.ndarray) -> float:
        # Bölge köşelerinin projeksiyonu etrafında (r=5px) FLAME dış sınırına düşen pikselleri al
        pts = np.rint(proj[v_mask]).astype(np.int32)
        inb = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        pts = pts[inb]
        if not len(pts):
            return float("nan")
        reg = np.zeros((h, w), dtype=np.uint8)
        for px, py in pts:
            cv2.circle(reg, (int(px), int(py)), 5, 1, -1)
        sel = flame_bnd & (reg != 0)
        if not sel.any():
            # Bölge köşeleri dış silüette değilse (ör. önden kulak kısmen örtük) doğrudan köşe uzaklığı
            vals = dist_map[pts[:, 1], pts[:, 0]]
            return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
        vals = dist_map[sel]
        return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")

    jaw_px = region_bnd_dist(jaw_v, dist_face_bnd)
    # Kulak: kameraya dönük taraftaki kulağı ölç (ön görünümde her iki kulak)
    ydeg = float(yaw_deg(camera["R"]))
    if abs(ydeg) > 20.0:
        # +yaw (sağ çapraz) kameraya kişinin sol (+X) veya sağ (-X) tarafını gösterir -> cam_z yüksek olan kulak
        ear_vis = ear_v & (cam_z >= np.median(cam_z[ear_v]) if ear_v.any() else True)
    else:
        ear_vis = ear_v
    ear_px = region_bnd_dist(ear_vis, dist_fg_bnd)

    return {
        "view": view,
        "yaw": ydeg,
        "iou_head": iou_head,
        "iou_fh": iou_fh,
        "overflow_pct": overflow_pct,
        "underflow_head_pct": underflow_head_pct,
        "underflow_face_pct": underflow_face_pct,
        "jaw_px": jaw_px,
        "ear_px": ear_px,
    }


def _load_photo_inputs(args) -> dict[str, np.ndarray]:
    images: dict[str, np.ndarray] = {}
    named = {
        "front": args.front,
        "right45": args.right45,
        "left45": args.left45,
        "right90": args.right90,
        "left90": args.left90,
        "up": args.up,
        "down": args.down,
    }
    for slot, p in named.items():
        if p:
            images[slot] = load_image(Path(p))
    if args.photos:
        paths: list[Path] = []
        for raw in args.photos:
            p = Path(raw)
            if p.is_dir():
                paths.extend(sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTS))
            elif p.is_file():
                paths.append(p)
        for idx, p in enumerate(paths):
            stem = p.stem.lower()
            key = None
            for cand in ("front", "right45", "left45", "right90", "left90", "up", "down"):
                if cand in stem:
                    key = cand
                    break
            if key is None:
                if "on" in stem or "ön" in stem:
                    key = "front"
                elif "sag90" in stem or "sağ90" in stem or "profil" in stem:
                    key = "right90"
                elif "sol90" in stem:
                    key = "left90"
                elif "sag" in stem or "sağ" in stem:
                    key = "right45"
                elif "sol" in stem:
                    key = "left45"
                else:
                    key = f"photo_{idx}"
            if key not in images:
                images[key] = load_image(p)
    return images


def _run_synth() -> int:
    """Gerçek fotoğraf olmadan yapay FLAME küresi/kafasıyla betiğin çalıştığını doğrular."""
    t0 = time.perf_counter()
    seg = Segmenter()
    t_load = time.perf_counter() - t0
    dummy = np.full((256, 256, 3), 180, dtype=np.uint8)
    t1 = time.perf_counter()
    m = seg.segment(dummy)
    t_seg = time.perf_counter() - t1

    with np.load(REPO / "assets" / "flame" / "flame.npz", allow_pickle=False) as d:
        verts = d["v_template"].astype(np.float32)
        faces = d["f"].astype(np.int64)

    cam = {
        "view": "front",
        "R": np.eye(3, dtype=np.float64),
        "t": np.array([128.0, 128.0, 0.0]),
        "s": 700.0,
        "img_wh": (256, 256),
    }
    sil = rasterize_flame_silhouette((256, 256), cam, verts, faces)
    # Yapay olarak 3 px kaydırılmış maske ile metrik kontrolü
    shifted = np.roll(sil, 3, axis=1)
    fake_seg = {
        "face_skin": shifted,
        "hair": np.zeros_like(shifted),
        "body_skin": np.zeros_like(shifted),
        "head_fg": shifted,
        "face_hair": shifted,
    }
    row = evaluate_view("synth_front", cam, verts, faces, fake_seg)
    print(f"Segmenter yükleme: {t_load*1000:.0f} ms | tek kare segmentasyon: {t_seg*1000:.1f} ms")
    print(f"Sınıflar: {[k for k in m if k in ('background','hair','body_skin','face_skin','clothes','others')]}")
    print(
        f"Yapay test (3 px kayma): IoU={row['iou_head']:.3f}  taşma={row['overflow_pct']:.1f}%  "
        f"maske_dışta={row['underflow_head_pct']:.1f}%  çene={row['jaw_px']:.2f}px  kulak={row['ear_px']:.2f}px"
    )
    assert 0.85 < row["iou_head"] < 1.0
    assert 1.5 < row["jaw_px"] < 5.0
    print("SONUÇ: GEÇTİ (diag_edges.py yapay doğrulaması başarılı)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FLAME silüeti vs MediaPipe segmentasyon kenar teşhisi.")
    ap.add_argument("--photos", nargs="*", help="Fotoğraf klasörü veya dosya yolları")
    ap.add_argument("--front", help="Ön fotoğraf")
    ap.add_argument("--right45", help="Sağ 45° fotoğraf")
    ap.add_argument("--left45", help="Sol 45° fotoğraf")
    ap.add_argument("--right90", help="Sağ 90° profil")
    ap.add_argument("--left90", help="Sol 90° profil")
    ap.add_argument("--up", help="Yukarıdan açı")
    ap.add_argument("--down", help="Aşağıdan açı")
    ap.add_argument("--no-nose", action="store_true", help="Burun ince ayarını atla (yalnız FLAME fit ölç)")
    ap.add_argument("--synth", action="store_true", help="Gerçek fotoğraf olmadan yapay doğrulama çalıştır")
    args = ap.parse_args(argv)

    if args.synth:
        return _run_synth()

    images = _load_photo_inputs(args)
    if not images:
        ap.error("--photos veya --front/--right45/--left45 ya da --synth verin")

    t_all = time.perf_counter()
    detector = Detector()
    fitter = Fitter()
    segmenter = Segmenter()
    template_pts = fitter.emb.points(fitter.flame())[0].detach().cpu().numpy()

    t0 = time.perf_counter()
    obs = {}
    kept_imgs = {}
    for view, rgb in images.items():
        det = detector.detect(rgb)
        if det is None:
            print(f"[uyarı] {view}: yüz bulunamadı, atlandı")
            continue
        obs[view] = det
        kept_imgs[view] = rgb

    # İsimsiz veya karışık isimli fotoğrafları ölçülen yaw açısına göre doğru yuvaya ata
    yaws_all = {}
    for v, det in obs.items():
        rot, _, _ = similarity_fit(template_pts, det["lm3d"][fitter.emb.mp_idx])
        yaws_all[v] = float(yaw_deg(rot))
    if any(v.startswith("photo_") for v in obs):
        # Tam otomatik yaw tabanlı eşleme
        rem = list(obs.keys())
        reassigned_imgs, reassigned_obs = {}, {}
        if rem:
            front_v = min(rem, key=lambda k: abs(yaws_all[k]))
            reassigned_imgs["front"] = kept_imgs[front_v]
            reassigned_obs["front"] = obs[front_v]
            rem.remove(front_v)
        for v in sorted(rem, key=lambda k: abs(yaws_all[k])):
            ya = yaws_all[v]
            if ya > 0:
                slot = "right90" if ya >= 68.0 and "right90" not in reassigned_obs else (
                    "right45" if "right45" not in reassigned_obs else f"extra_r_{v}"
                )
            else:
                slot = "left90" if ya <= -68.0 and "left90" not in reassigned_obs else (
                    "left45" if "left45" not in reassigned_obs else f"extra_l_{v}"
                )
            reassigned_imgs[slot] = kept_imgs[v]
            reassigned_obs[slot] = obs[v]
        kept_imgs, obs = reassigned_imgs, reassigned_obs
    else:
        slot_cands = {v: yaws_all[v] for v in obs if v in ("front", "right45", "left45")}
        if slot_cands:
            mapping = assign_slots(slot_cands)
            kept_imgs = {mapping.get(v, v): im for v, im in kept_imgs.items()}
            obs = {mapping.get(v, v): d for v, d in obs.items()}
    t_det = time.perf_counter() - t0

    t0 = time.perf_counter()
    segs = {v: segmenter.segment(rgb) for v, rgb in kept_imgs.items()}
    t_seg = time.perf_counter() - t0

    t0 = time.perf_counter()
    profile_views = [v for v in ("right90", "left90") if v in obs]
    core_obs = {v: d for v, d in obs.items() if v not in ("right90", "left90")}
    fit = fitter.fit_observations(core_obs, kept_imgs)
    for pv in profile_views:
        cam_p, rep_p = fitter.fit_camera_for_view(fit.verts, pv, obs[pv])
        fit.cams.append(cam_p)
        fit.reproj_px[pv] = rep_p
    t_fit = time.perf_counter() - t0

    t_nose = 0.0
    if not args.no_nose:
        t0 = time.perf_counter()
        faces = fitter.flame.faces
        mask_caches = {
            c["view"]: prepare_view_masks(
                kept_imgs[c["view"]], obs[c["view"]], c, fit.verts,
                faces=faces, segmenter=segmenter,
            )
            for c in fit.cams
        }
        sil_masks = {v: mc["sil"] for v, mc in mask_caches.items()}
        fit = refine_nose(fitter, fit, obs, sil_masks=sil_masks, images=kept_imgs)
        t_nose = time.perf_counter() - t0

    faces = fitter.flame.faces
    print(f"\nSüreler: tespit={t_det:.2f}s  segment={t_seg:.2f}s  fit={t_fit:.2f}s  burun={t_nose:.2f}s  toplam={time.perf_counter()-t_all:.2f}s\n")
    hdr = (
        f"{'görünüm':<10}{'yaw':>7}{'IoU(baş)':>10}{'IoU(y+s)':>10}"
        f"{'taşma%':>9}{'maskDış%':>10}{'tenDış%':>9}{'çene(px)':>10}{'kulak(px)':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    ious = []
    for cam in fit.cams:
        v = cam["view"]
        r = evaluate_view(v, cam, fit.verts, faces, segs[v])
        ious.append(r["iou_head"])
        print(
            f"{r['view']:<10}{r['yaw']:>+6.1f}°{r['iou_head']:>10.3f}{r['iou_fh']:>10.3f}"
            f"{r['overflow_pct']:>8.1f}%{r['underflow_head_pct']:>9.1f}%{r['underflow_face_pct']:>8.1f}%"
            f"{r['jaw_px']:>10.2f}{r['ear_px']:>11.2f}"
        )
    mean_iou = float(np.mean(ious)) if ious else 0.0
    print("-" * len(hdr))
    print(f"Ortalama baş silüet IoU: {mean_iou:.3f}")
    if mean_iou < 0.90:
        print("TEŞHİS: IoU < 0.90 -> Ana sorun GEOMETRİ/silüet oturtmada (Adım 2 + Adım 1 birlikte gerekir).")
    else:
        print("TEŞHİS: IoU >= 0.90 -> Geometri iyi; kenarlar yine kötüyse ana sorun DOKUDA (Adım 1 öncelikli).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
