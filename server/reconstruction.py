"""K1'in kafa ve kamera çıktısını dokulu GLB'ye dönüştürür."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from geometry.contour import front_silhouette_region, width_ratios
from geometry.silhouette import (deform_caps, deform_weights, fit_ears_lateral, fit_silhouettes, iou, jaw_region, jaw_weights,
                                 model_mask, prepare_views)
from geometry.subdivide import loop_subdivide, vertex_parents
from texture.ears_hair import (ear_texel_weight, ear_vertex_mask, estimate_hair_thickness, fix_ear_texture,
                               hair_weights, inflate_hair, inpaint_lower_face)
from texture.fill_head import fill_head
from texture.glb import compute_normals, read_glb, write_glb
from texture.make_flame_template import build_template
from texture.occlusion import apply_occlusion, shade_factor, vertex_openness
from texture.project import TexelMap, blend_textures
from texture.tshirt import TShirtOverlay


REPO = Path(__file__).resolve().parents[1]
FLAME_PATH = REPO / "assets" / "flame" / "flame.npz"
EMBEDDING_PATH = REPO / "contract" / "mp2flame.npz"
LANDMARKER_PATH = REPO / "assets" / "face_landmarker.task"
REGIONS_PATH = REPO / "contract" / "nose_regions.json"
UV_DIR = REPO / "outputs" / "flame"
REQUIRED_ASSETS = (FLAME_PATH, EMBEDDING_PATH, LANDMARKER_PATH)
# Çıktı GLB'sinin Loop alt bölme turu: 0 = kapalı (5023 köşe), 1 = ~23 bin, 2 = ~86 bin köşe.
SUBDIVIDE_ITERATIONS = int(os.environ.get("HAYIRLISI_SUBDIVIDE", "2"))
VIEW_LABELS = {
    "front": "Ön fotoğraf", "right45": "Sağ çapraz fotoğraf", "left45": "Sol çapraz fotoğraf",
    "right90": "Sağ profil fotoğrafı", "left90": "Sol profil fotoğrafı",
    "up": "Yukarıdan açı fotoğrafı", "down": "Aşağıdan açı fotoğrafı",
}


SLOT_NAMES = {"front": "ön", "right45": "sağ çapraz", "left45": "sol çapraz"}


class BadPhoto(ValueError):
    """Fotoğraf yükleme ekranında gösterilebilecek bir girdi hatası."""


def write_model(dest, verts, faces, uv, texture, flame_idx, iterations: int | None = None):
    """Modeli GLB'ye yazar; `iterations` tur Loop alt bölmeyle yoğunlaştırır (varsayılan SUBDIVIDE_ITERATIONS).

    FLAME'in 5023 köşesi burun ucunu birkaç üçgenle çizer (köşeli/çizgili görünür). Doku UV uzayında
    olduğundan alt bölmeden sonra aynen geçerli kalır. Yeni köşelerin araç ağırlığını web, ebeveyn
    numaralarından türetir (_FLAME_PA/_FLAME_PB, bkz. web/src/deform.js).
    """
    iterations = SUBDIVIDE_ITERATIONS if iterations is None else iterations
    parents = None
    if iterations > 0:
        verts, faces, uv, flame_idx, history = loop_subdivide(
            verts, faces, uv, flame_idx, iterations=iterations, return_parents=True)
        parents = vertex_parents(flame_idx, history)
    return write_glb(dest, verts, faces, uv, texture, flame_idx, parents=parents)


def assign_slots(yaws: dict) -> dict:
    """Ön ve çapraz yuvaları ölçülen yaw'a göre yeniden dağıtır: {yüklenen yuva: kullanılacak yuva}.

    0°'a en yakın fotoğraf ön olur; yaw + olan sağ çapraz, - olan sol çapraz (landmarks.yaw_deg).
    İki çapraz aynı yana dönükse daha çok dönmüş olan kendi yanını alır, diğeri boş kalan yuvayı.
    Profil yuvaları (right90, left90) bu dağıtıma girmez.
    """
    views = [v for v in SLOT_NAMES if v in yaws]
    if not views:
        return {}
    front = min(views, key=lambda v: abs(yaws[v]))
    mapping = {front: "front"}
    free = ["right45", "left45"]
    for view in sorted((v for v in views if v != front), key=lambda v: -abs(yaws[v])):
        wanted = "right45" if yaws[view] > 0 else "left45"
        target = wanted if wanted in free else free[0]
        free.remove(target)
        mapping[view] = target
    return mapping


def profile_anchors(verts, anchors: dict) -> dict:
    """Profil açıları için ek noktalar (metre, kanonik poz): glabella ve üst dudak.

    contract'taki noktalara dokunmadan, oturtulmuş kafanın orta çizgisinden seçilir:
    - glabella: nasion'un 9–15 mm üstünde en öndeki nokta (alın–burun açısı)
    - labrale_sup: subnasale'nin 4–20 mm altında en öndeki nokta (burun–dudak açısı)
    Bulunamayan nokta döndürülmez; arayüz o açıyı göstermez.
    """
    V = np.asarray(verts, dtype=np.float64) * 1000.0
    need = ("nasion", "pronasale", "subnasale")
    if any(name not in anchors for name in need):
        return {}
    nasion, subnasale = V[anchors["nasion"]], V[anchors["subnasale"]]
    mid = np.abs(V[:, 0] - nasion[0]) < 2.0
    out = {}

    def most_anterior(mask):
        idx = np.flatnonzero(mask)
        return int(idx[np.argmax(V[idx, 2])]) if idx.size else None

    # Ortalama yüzde alın nasion'dan yukarı düzgünce geriye eğilir; geniş bantta "en önde" alt sınıra
    # yapışır. Tipik yumuşak doku glabella yüksekliği olan dar bantta en öndeki nokta seçilir.
    i = most_anterior(mid & (V[:, 1] >= nasion[1] + 9.0) & (V[:, 1] <= nasion[1] + 15.0))
    if i is not None:
        out["glabella"] = i
    i = most_anterior(mid & (V[:, 1] <= subnasale[1] - 4.0) & (V[:, 1] >= subnasale[1] - 20.0)
                      & (V[:, 2] > subnasale[2] - 15.0))
    if i is not None:
        out["labrale_sup"] = i
    return {name: (V[i] / 1000.0).tolist() for name, i in out.items()}


PHOTO_VIEW_MAX_SIDE = 1024
VIDEO_VIEW_LABELS = {"video_right": "Video karesi (sağ)", "video_left": "Video karesi (sol)"}
PHOTO_VIEW_ORDER = ("front", "right45", "left45", "right90", "left90", "video_right", "video_left", "up", "down")


def photo_views(cams, images) -> list[dict]:
    """Fotoğraf–model üst üste görünümü için her açının kamerası ve görüntüsü.

    Kamera ortografiktir: u = s·(R·X)x + tx, v = −s·(R·X)y + ty (piksel, v aşağı). Görüntü en uzun kenarı
    PHOTO_VIEW_MAX_SIDE olacak şekilde küçültülür; s ve t aynı oranda ölçeklenir. Görüntü yalnız yanıtta
    (base64 JPEG) gider, diske yazılmaz.
    """
    out = []
    for cam in sorted(cams, key=lambda c: PHOTO_VIEW_ORDER.index(c["view"])
                      if c["view"] in PHOTO_VIEW_ORDER else len(PHOTO_VIEW_ORDER)):
        rgb = images.get(cam["view"])
        R, s, t = np.asarray(cam["R"], dtype=np.float64), float(cam["s"]), np.asarray(cam["t"], dtype=np.float64)
        if rgb is None or not (np.isfinite(R).all() and np.isfinite(t).all() and np.isfinite(s) and s > 0):
            continue
        h, w = rgb.shape[:2]
        k = min(1.0, PHOTO_VIEW_MAX_SIDE / max(h, w))
        if k < 1.0:
            rgb = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            continue
        out.append({
            "view": cam["view"],
            "label": VIEW_LABELS.get(cam["view"]) or VIDEO_VIEW_LABELS.get(cam["view"], cam["view"]),
            "R": R.tolist(), "s": s * k, "t": (t[:2] * k).tolist(),
            "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
            "image": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode("ascii"),
        })
    return out


def decode_photo(file):
    from geometry.landmarks import load_image

    try:
        return load_image(file)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise BadPhoto("Fotoğraf açılamadı. JPEG, PNG veya HEIC deneyin.") from error


def _grabcut_foreground(rgb, core, outline, points):
    """256 px GrabCut ile baş+saç+burun ön-plan maskesini çıkarır (duvar ve yaka hariç)."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 256.0 / max(h, w))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small_rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    small_core = cv2.resize(core, (sw, sh), interpolation=cv2.INTER_NEAREST)
    small_out = cv2.resize(outline, (sw, sh), interpolation=cv2.INTER_NEAREST)
    # Geniş saç hacmi ve burun silüeti için dış duvar koridorunu %16 geniş bırak
    k_dil = max(7, int(round(min(sw, sh) * 0.16)) | 1)
    small_outer = cv2.dilate(small_out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)))

    chin_y = int(round(float(points[:, 1].max()) * scale))
    brow_y = int(round(float(points[:, 1].min()) * scale))
    face_h = max(16.0, float(chin_y - brow_y))
    ys_small = np.arange(sh)[:, None]
    above_chin = ys_small < chin_y

    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[(small_outer == 0) & above_chin] = cv2.GC_BGD   # yalnız baş/duvar bölgesi kesin arka plan
    gc_mask[small_out != 0] = cv2.GC_PR_FGD
    gc_mask[small_core != 0] = cv2.GC_FGD

    fg_sil = np.zeros((h, w), np.uint8)
    fg_tex = np.zeros((h, w), np.uint8)
    if (gc_mask == cv2.GC_FGD).any() and (gc_mask == cv2.GC_BGD).any():
        try:
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(small_rgb, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            gc_fg = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
            gc_fg = cv2.morphologyEx(gc_fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            # Çene altından itibaren kıyafet/kapüşon yakasını GrabCut'tan çıkar (boyun teni skin maskesinden gelir)
            collar_y = int(round(chin_y - 0.04 * face_h))
            gc_fg[max(0, collar_y):, :] = 0
            # Silüet maskesi: yumuşak büyütme (256px merdiven basamağı burunda çıkıntı yapmasın)
            fg_sil_f = cv2.resize(gc_fg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            fg_sil = (cv2.GaussianBlur(fg_sil_f, (0, 0), 3.0) > 0.5).astype(np.uint8)
            # Doku maskesi: dış kenardaki 2 px duvar halesini temizle
            gc_tex = cv2.erode(gc_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            fg_tex = cv2.resize(gc_tex, (w, h), interpolation=cv2.INTER_NEAREST)
        except cv2.error:
            pass
    return fg_tex, fg_sil


def _skin_and_core(rgb, detection):
    h, w = rgb.shape[:2]
    points = np.rint(detection["lm2d"]).astype(np.int32)
    core = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(core, cv2.convexHull(points), 1)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    skin = lab[::4, ::4][core[::4, ::4] != 0]
    if len(skin) < 32:
        return core, np.zeros_like(core), points
    low, high = np.percentile(skin, [15, 85], axis=0)
    margin = np.array([18, 5, 5])
    skin_matches = (cv2.inRange(lab, np.clip(low - margin, 0, 255), np.clip(high + margin, 0, 255)) != 0).astype(np.uint8)
    return core, skin_matches, points


def _head_outline(shape, camera, verts, faces=None):
    """Gerçek içbükey FLAME kafasının projeksiyon maskesi (alın-burun arası havayı köprülemez)."""
    h, w = shape[:2]
    projected = (verts @ camera["R"].T)[:, :2] * [camera["s"], -camera["s"]] + camera["t"][:2]
    if faces is not None:
        scale = min(1.0, 256.0 / max(h, w))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        small = np.zeros((sh, sw), np.uint8)
        pts = np.rint(projected * scale).astype(np.int32)
        tris = pts[faces]
        for tri in tris:
            cv2.fillConvexPoly(small, tri, 1)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    outline = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(outline, cv2.convexHull(np.rint(projected).astype(np.int32)), 1)
    return outline


def _connected_to_core(mask, core):
    _, labels = cv2.connectedComponents(mask)
    core_labels = labels[core != 0]
    if not len(core_labels):
        return mask
    return (labels == core_labels[0]).astype(np.uint8)


def prepare_view_masks(rgb, detection, camera, verts, faces=None):
    """GrabCut'ı bir kez çalıştırır; içbükey kafa maskesiyle alın-burun boşluğunu korur."""
    core, skin_matches, points = _skin_and_core(rgb, detection)
    outline = _head_outline(rgb.shape[:2], camera, verts, faces=faces)
    # GrabCut kesin ön-planı: içbükey kafanın içi (alın-burun ucu arasındaki boş havayı ASLA işaretlemez)
    k_er = max(5, int(round(min(rgb.shape[:2]) * 0.015)) | 1)
    safe_core = (core & cv2.erode(outline, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er)))).astype(np.uint8)
    if safe_core.sum() < 64:
        safe_core = core
    fg_tex, fg_sil = _grabcut_foreground(rgb, safe_core, outline, points)
    sil_mask = _connected_to_core((fg_sil | (outline & skin_matches)).astype(np.uint8), safe_core)
    return dict(core=safe_core, skin=skin_matches, fg_tex=fg_tex, sil=sil_mask)


def finalize_texture_mask(cache, camera, verts, faces=None):
    """İnce ayar sonrası gerçek içbükey kafa/burun konturuna göre son doku maskesini üretir."""
    outline = _head_outline(cache["core"].shape, camera, verts, faces=faces)
    combined = (cache["core"] | (outline & (cache["skin"] | cache["fg_tex"]))).astype(np.uint8)
    return _connected_to_core(combined, cache["core"])


def texture_mask(rgb, detection, camera, verts, faces=None):
    """Yüz, saç, kulak ve boynu kapsayan; arka plan duvarını dışlayan ön-plan maskesi."""
    cache = prepare_view_masks(rgb, detection, camera, verts, faces=faces)
    return finalize_texture_mask(cache, camera, verts, faces=faces)


class Reconstructor:
    def __init__(self):
        from geometry.fit import Fitter
        from geometry.landmarks import Detector

        self.fitter = Fitter()
        self.detector = Detector()
        self.lock = Lock()
        self.template_points = self.fitter.emb.points(self.fitter.flame())[0].detach().cpu().numpy()
        self.anchor_ids = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))["anchors"]

        glb_path = UV_DIR / "template.glb"
        atlas_path = UV_DIR / "texel_map.npz"
        if not glb_path.is_file() or not atlas_path.is_file():
            build_template(FLAME_PATH, UV_DIR)
        mesh = read_glb(glb_path)
        self.faces = mesh["faces"]
        self.flame_idx = mesh["flame_idx"]
        self.uv = mesh["uv"]
        if not np.array_equal(self.flame_idx[self.faces], self.fitter.flame.faces):
            raise ValueError("UV şablonu FLAME topolojisiyle uyuşmuyor. Şablonu yeniden üretin.")
        with np.load(atlas_path, allow_pickle=False) as data:
            self.atlas = TexelMap(data["triangle"], data["barycentric"])
        canon_verts = self.fitter.flame.template.detach().cpu().numpy().astype(np.float32)[self.flame_idx]
        self.tshirt = TShirtOverlay.build(self.atlas, self.faces, canon_verts)
        # Kulak kepçesi köşeleri (FLAME şablonundan bir kez) ve dokudaki karşılığı
        template = self.fitter.flame.template.detach().cpu().numpy()
        ear_vmask = ear_vertex_mask(template, self.anchor_ids["nasion"])
        self.ear_texel_w = ear_texel_weight(self.atlas, self.faces, self.flame_idx, ear_vmask)
        # Ön yüz silüetine aday köşeler (kulak ve kafa arkası hariç): yüz çevresi düzeltmesi için
        self.front_region = front_silhouette_region(template, self.anchor_ids["nasion"], ear_vmask)
        # Silüet düzeltmesi ağırlıkları: yalnız kafatası ve saç; yüz ortası, kulaklar, çene/boyun kilitli
        nasion_i = self.anchor_ids["nasion"]
        self.sil_weights = np.maximum(deform_weights(template, nasion_i, ear_vmask),
                                      jaw_weights(template, nasion_i, ear_vmask))
        self.sil_jaw = jaw_region(template, nasion_i, ear_vmask)    # yalnız ön görünümden düzeltilir
        self.sil_caps = deform_caps(template, nasion_i)              # kafa arkası en çok 15 mm
        self.ear_vmask = ear_vmask

    def check(self, file, slot):
        from geometry.photo_check import check_photo

        rgb = decode_photo(file)
        with self.lock:
            return check_photo(rgb, slot, self.detector)

    def yaw(self, detection) -> float:
        """Baş yaw'ı (derece); işaret landmarks.yaw_deg ile aynı: + = sağ çapraz."""
        from geometry.landmarks import similarity_fit, yaw_deg

        rotation, _, _ = similarity_fit(self.template_points, detection["lm3d"][self.fitter.emb.mp_idx])
        return yaw_deg(rotation)

    def reconstruct(self, files, dest: Path, video=None) -> dict:
        from geometry.nose import nose_mask, refine_nose

        images = {}
        observations = {}
        warnings = []
        with self.lock:
            started = perf_counter()
            for view, file in files.items():
                try:
                    rgb = decode_photo(file)
                    detection = self.detector.detect(rgb)
                    if detection is None:
                        raise BadPhoto("Yüz bulunamadı")
                except BadPhoto as error:
                    message = f"{VIEW_LABELS[view]}: {error}"
                    if view == "front":
                        raise BadPhoto(message) from error
                    warnings.append(message)
                    continue
                images[view] = rgb
                observations[view] = detection
            # Fotoğraf yanlış alana yüklendiyse ölçülen açıya göre doğru yuvada kullan.
            yaws = {view: self.yaw(det) for view, det in observations.items() if view in SLOT_NAMES}
            mapping = assign_slots(yaws)
            for old, new in mapping.items():
                if old != new:
                    warnings.append(f"{SLOT_NAMES[old].capitalize()} alanına yüklenen fotoğraf "
                                    f"{SLOT_NAMES[new]} olarak kullanıldı.")
            images = {mapping.get(view, view): image for view, image in images.items()}
            observations = {mapping.get(view, view): det for view, det in observations.items()}
            video_only = video is not None and not observations
            if video_only:
                # Yalnız video modu: zorunlu üç açıyı videodan seç.
                from server.video import select_video_slots

                slots = select_video_slots(video, self.detector, self.fitter)
                if "front" not in slots:
                    raise BadPhoto("Videoda kameraya düz bakan net bir kare bulunamadı. "
                                   "Videoya düz bakarak başlayın, iyi ışıkta ve yavaşça çekin.")
                for view in ("right45", "left45"):
                    if view not in slots:
                        warnings.append(f"Videoda net bir {SLOT_NAMES[view]} açı bulunamadı; "
                                        "başı her iki yana da yaklaşık 45° ve daha fazla çevirin.")
                for view, (image, detection) in slots.items():
                    images[view] = image
                    observations[view] = detection
                video.seek(0)
            if video is not None:
                from server.video import select_video_views

                selected = select_video_views(video, self.detector, self.fitter, observations)
                for view, (image, detection) in selected.items():
                    images[view] = image
                    observations[view] = detection
                if not selected and not video_only:
                    warnings.append("Videodan ek bir net açı seçilemedi. Fotoğraflar kullanıldı.")
            checked = perf_counter() - started
            try:
                # 90° tam yan profil fotoğrafları ve aşırı yan (≥70°) video kareleri genel yüz şeklini
                # (beta/psi) bozmaması için önce temel açılarla kafayı oturt, ardından onları sabit kafaya hizala.
                profile_views = [
                    v for v, det in observations.items()
                    if v in ("right90", "left90")
                    or (v.startswith("video_") and abs(self.yaw(det)) >= 70.0)
                ]
                profile_set = set(profile_views)
                core_obs = {v: d for v, d in observations.items() if v not in profile_set}
                fit = self.fitter.fit_observations(core_obs, images)
                for pv in profile_views:
                    cam_p, rep_p = self.fitter.fit_camera_for_view(fit.verts, pv, observations[pv])
                    if (
                        np.isfinite(cam_p["R"]).all()
                        and np.isfinite(cam_p["t"]).all()
                        and np.isfinite(cam_p["s"])
                        and cam_p["s"] > 0
                    ):
                        fit.cams.append(cam_p)
                        fit.reproj_px[pv] = rep_p
            except np.linalg.LinAlgError as error:
                raise BadPhoto("Kamera açısı hesaplanamadı. Fotoğrafları değiştirip tekrar deneyin.") from error

            cameras_valid = all(
                np.isfinite(camera["R"]).all() and np.isfinite(camera["t"]).all()
                and np.isfinite(camera["s"]) and camera["s"] > 0
                for camera in fit.cams
            )
            if not np.isfinite(fit.verts).all() or not cameras_valid:
                raise BadPhoto("Yüz modeli hesaplanamadı. Başka açılardan çekilmiş fotoğraflarla deneyin.")

            started = perf_counter()
            flame_faces = self.fitter.flame.faces
            mask_caches = {
                c["view"]: prepare_view_masks(
                    images[c["view"]], observations[c["view"]], c, fit.verts, faces=flame_faces
                )
                for c in fit.cams
            }
            sil_masks = {v: mc["sil"] for v, mc in mask_caches.items()}
            # Tam çözünürlüklü Lab Viterbi 1:1 yan profil konturu + pürüzsüz 3D difüzyon
            refined = refine_nose(
                self.fitter, fit, observations,
                sil_masks=sil_masks, images=images,
            )
            nose_seconds = perf_counter() - started
            if np.isfinite(refined.verts).all():
                fit = refined
                ni = getattr(refined, "nose_info", {}) or {}
                from geometry.landmarks import yaw_deg as _yaw_deg
                yaws_dbg = {c["view"]: round(float(_yaw_deg(c["R"])), 1) for c in fit.cams}
                print(
                    f"[nose] yaws={yaws_dbg} n_sil={ni.get('n_sil_pts', 0)} "
                    f"tip_du={ni.get('tip_du_mm', 0.0):+.2f}mm round={ni.get('round_w', 0.0):.2f} "
                    f"max_move={ni.get('max_move_mm', 0.0):.2f}mm",
                    flush=True,
                )
            else:
                warnings.append("Burun ince ayarı uygulanamadı. İlk yüz modeli kullanıldı.")

        # Yüz çevresi genişlik oranı (teşhis amaçlı, şekle uygulanmaz).
        try:
            front_cam = next((c for c in fit.cams if c["view"] == "front"), None)
            if front_cam is not None and "front" in observations:
                samples = width_ratios(fit.verts, front_cam, observations["front"]["lm2d"], self.front_region)
                # Yalnız teşhis: MediaPipe yüz çevresi noktaları gerçek silüetin içinde kaldığından oranlar
                # sistematik olarak düşük çıkıyor (gerçek sette hepsi alt sınıra takıldı); şekle uygulanmaz.
                print(f"[contour] (yalnız ölçüm) oranlar={[round(r, 3) for _, r, _ in samples] or 'yok'}", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"[contour] atlandı: {type(error).__name__}", flush=True)

        # Kafa şekli: fotoğrafların silüetine (saç dahil) göre kafatası ve saç hacmi (kulak, çene, boyun kilitli).
        # Herhangi bir açıda örtüşme kötüleşirse geri alınır.
        try:
            good_cams = [c for c in fit.cams
                         if c["view"] in SLOT_NAMES or fit.reproj_px.get(c["view"], {}).get("nose", 0.0) <= 6.5]
            sil_views, sil_skipped = prepare_views(good_cams, images, observations)
            for v in sil_views:
                if v["view"] != "front":
                    v["allow"] = ~self.sil_jaw          # çene hattının arkasında giysi: yalnız önden düzelt
            if sil_views:
                shaped, st = fit_silhouettes(fit.verts, self.fitter.flame.faces, sil_views, self.sil_weights,
                                             total_max=self.sil_caps)
                before, after = np.array(st["iou_before"]), np.array(st["iou_after"])
                ok = (np.isfinite(shaped).all() and (after >= before - 0.005).all()
                      and after.mean() > before.mean() + 0.002)
                if ok:
                    fit.verts = shaped
                    # Doku maskeleri eski (küçük) kafa şekline göre çıkarılmıştı; yeni saç bölgesi de
                    # fotoğraftan dokulansın diye yeni şekle göre yeniden hesapla.
                    mask_caches = {
                        c["view"]: prepare_view_masks(images[c["view"]], observations[c["view"]], c, fit.verts,
                                                      faces=self.fitter.flame.faces)
                        for c in fit.cams
                    }
                # Kulak konumu: ön görünümde kulak hizasındaki silüete göre her kulağı yatayda kaydır
                front_v = next((v for v in sil_views if v["view"] == "front"), None)
                if front_v is not None:
                    def _front_iou(Vx):
                        mm = model_mask(Vx, self.fitter.flame.faces, front_v["cam"], front_v["mask"].shape)
                        ph = front_v["mask"].copy()
                        r = int(front_v["row_max"])
                        mm[r:] = False
                        ph[r:] = False
                        return iou(mm, ph)
                    eared, shifts = fit_ears_lateral(fit.verts, self.ear_vmask, front_v["cam"], front_v["mask"])
                    i0, i1 = _front_iou(fit.verts), _front_iou(eared)
                    if np.isfinite(eared).all() and i1 >= i0:
                        fit.verts = eared
                    print(f"[ears] kayma={shifts} ön IoU {i0:.3f} -> {i1:.3f} {'uygulandı' if i1 >= i0 else 'geri alındı'}",
                          flush=True)
                names = [v["view"] for v in sil_views]
                print(f"[silhouette] {'uygulandı' if ok else 'geri alındı'} "
                      f"IoU {dict(zip(names, before.round(3)))} -> {dict(zip(names, after.round(3)))} "
                      f"ort={st['moved_mm']:.1f}mm en çok={st['max_mm']:.1f}mm "
                      f"pürüz {st['rough_before']:.2f}->{st['rough_after']:.2f}mm atlanan={sil_skipped}", flush=True)
            else:
                print(f"[silhouette] uygun açı yok (düz arka plan gerekli) atlanan={sil_skipped}", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"[silhouette] atlandı: {type(error).__name__}: {error}", flush=True)

        started = perf_counter()
        # Kamerası zayıf hizalanmış isteğe bağlı ek açılar (ör. 90° profil) burun dokusunda çiftleme yapmasın.
        tex_cams = [
            c for c in fit.cams
            if c["view"] in SLOT_NAMES or fit.reproj_px.get(c["view"], {}).get("nose", 0.0) <= 6.5
        ]
        if not tex_cams:
            tex_cams = fit.cams
        flame_faces = self.fitter.flame.faces
        masks = {
            c["view"]: finalize_texture_mask(mask_caches[c["view"]], c, fit.verts, faces=flame_faces)
            for c in tex_cams
        }

        verts = fit.verts[self.flame_idx]
        texture, visible = blend_textures(
            verts, self.faces, self.atlas, tex_cams, fit.images, masks, flame_idx=self.flame_idx,
        )
        if not visible.any():
            raise BadPhoto("Fotoğraflar modele yansıtılamadı. Yüzü kadrajın ortasına alıp tekrar deneyin.")
        # Kulak: saç/duvar düşen pikselleri ele, elenen ve görünmeyen kulağı ten rengine boya
        texture, visible, ear_stats = fix_ear_texture(
            texture, visible, verts, self.faces, self.atlas, self.ear_texel_w)
        print(f"[ear] piksel={ear_stats['ear']} elenen={ear_stats['gated']} boyanan={ear_stats['painted']}", flush=True)
        # Çene altı vb. hiçbir fotoğrafta görünmeyen ön-alt yüz: düz ten lekesi yerine yakın sakal/ten dokusu
        texture, visible, n_low = inpaint_lower_face(
            texture, visible, verts, self.faces, self.atlas, float(fit.verts[self.anchor_ids["subnasale"], 1]))
        print(f"[lowerface] doldurulan={n_low}", flush=True)
        # Fotoğrafta görünmeyen kafa tepesi, arkası ve enseyi 3D saç dokusuyla yumuşakça tamamla.
        texture = fill_head(texture, visible, verts=verts, faces=self.faces, atlas=self.atlas)
        # Kalıp modelin boyun altı ve omuz kısmına her örnekte sabit siyah bisiklet yaka tişört giydir.
        texture = self.tshirt.apply(texture)
        # Burun deliğinin içi fotoğraflarda görünmez; ten rengiyle dolup ışıkta parlamasın.
        nose_region = np.zeros(len(fit.verts), bool)
        nose_region[nose_mask(fit.verts.astype(np.float64))[0]] = True
        openness = vertex_openness(fit.verts, self.fitter.flame.faces, nose_region)
        apply_occlusion(texture, self.atlas, self.faces, shade_factor(openness)[self.flame_idx])
        textured = perf_counter() - started

        started = perf_counter()
        out_verts = verts
        try:
            # Saç hacmi: FLAME kel kafa yüzeyidir; ön fotoğraftaki saç üst sınırına göre kafa tepesini dışa it.
            front_cam = next((c for c in fit.cams if c["view"] == "front"), None)
            thickness = (estimate_hair_thickness(fit.verts, front_cam, images["front"])
                         if front_cam is not None and "front" in images else None)
            if thickness is not None and thickness >= 0.004:
                w = hair_weights(fit.verts, fit.verts[self.anchor_ids["nasion"]])
                normals = compute_normals(fit.verts, self.fitter.flame.faces)
                out_verts = inflate_hair(fit.verts, normals, w, thickness)[self.flame_idx]
            print(f"[hair] kalinlik={'yok' if thickness is None else f'{thickness * 1000:.1f}mm'}", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"[hair] atlandı: {type(error).__name__}", flush=True)
            out_verts = verts
        write_model(dest, out_verts, self.faces, self.uv, texture, self.flame_idx)
        try:
            # Ek görünüm; hata verirse model yine teslim edilir, yalnız üst üste görünüm kapalı kalır.
            overlay_views = photo_views(fit.cams, images)
        except Exception as error:  # noqa: BLE001
            print(f"[photo_views] atlandı: {type(error).__name__}", flush=True)
            overlay_views = []
        return {
            "anchors": {
                **{name: fit.verts[index].tolist() for name, index in self.anchor_ids.items()},
                **profile_anchors(fit.verts, self.anchor_ids),
            },
            "seconds": {"check": checked, "fit": fit.seconds, "nose": nose_seconds,
                        "texture": textured, "glb": perf_counter() - started},
            "warnings": warnings + fit.warnings,
            "photo_views": overlay_views,
        }
