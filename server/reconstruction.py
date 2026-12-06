"""K1'in kafa ve kamera çıktısını dokulu GLB'ye dönüştürür."""
from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from geometry.segment import SEGMENTER_PATH, Segmenter
from geometry.subdivide import loop_subdivide, vertex_parents
from texture.ears import ear_texel_weight, ear_vertex_mask, fix_ear_texture
from texture.fill_head import fill_head
from texture.glb import read_glb, write_glb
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


def prepare_view_masks(rgb, detection, camera, verts, faces=None, segmenter=None):
    """Ön-plan ve doku maskelerini çıkarır; MediaPipe multiclass segmenter varsa onu kullanır."""
    core, skin_matches, points = _skin_and_core(rgb, detection)
    outline = _head_outline(rgb.shape[:2], camera, verts, faces=faces)
    h, w = rgb.shape[:2]
    # İçbükey kafanın güvenli içi (alın-burun ucu arasındaki boş havayı ASLA işaretlemez)
    k_er = max(5, int(round(min(h, w) * 0.015)) | 1)
    safe_core = (core & cv2.erode(outline, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er)))).astype(np.uint8)
    if safe_core.sum() < 64:
        safe_core = core

    if segmenter is not None:
        seg = segmenter.segment(rgb)
        # Yüz-ten + saç + boyun-ten; arka plan (0) ve kıyafet (4) kesinlikle dışlanır.
        fg_raw = seg["head_fg"].astype(np.uint8)
        # Silüet maskesi (burun ince ayarı için aşındırılmamış, gerçek sınır)
        sil_mask = _connected_to_core(fg_raw, safe_core)
        # Doku maskesi: 4-6 px aşındırma -> kenar duvar/arka plan bulaşmasını sıfırlar
        erode_px = int(np.clip(round(min(h, w) * 0.0055), 4, 6))
        k_tex = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        fg_eroded = cv2.erode(fg_raw, k_tex)
        fg_tex = _connected_to_core(fg_eroded, safe_core)
        return dict(core=safe_core, skin=skin_matches, fg_tex=fg_tex, sil=sil_mask, seg_mode=True)

    fg_tex, fg_sil = _grabcut_foreground(rgb, safe_core, outline, points)
    sil_mask = _connected_to_core((fg_sil | (outline & skin_matches)).astype(np.uint8), safe_core)
    return dict(core=safe_core, skin=skin_matches, fg_tex=fg_tex, sil=sil_mask, seg_mode=False)


def finalize_texture_mask(cache, camera, verts, faces=None):
    """İnce ayar sonrası gerçek içbükey kafa/burun konturuna göre son doku maskesini üretir."""
    outline = _head_outline(cache["core"].shape, camera, verts, faces=faces)
    if cache.get("seg_mode"):
        # MediaPipe segmentasyon maskesi (4-6 px aşındırılmış): kaba Lab ten kutusunu geri ekleme!
        # Yalnız FLAME kafasına hafif genişletilmiş alanla sınırla (arka plandaki başka kişileri at).
        h, w = outline.shape[:2]
        k_pad = max(9, int(round(min(h, w) * 0.025)) | 1)
        head_zone = cv2.dilate(outline, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_pad, k_pad)))
        combined = (cache["fg_tex"] & head_zone).astype(np.uint8)
        if combined.sum() < 64:
            combined = cache["fg_tex"]
        return _connected_to_core(combined, cache["core"])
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
        self.segmenter = Segmenter() if SEGMENTER_PATH.is_file() else None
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
        self.ear_texel_w = ear_texel_weight(
            self.atlas, self.faces, self.flame_idx, ear_vertex_mask(template, self.anchor_ids["nasion"]))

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
                    images[c["view"]], observations[c["view"]], c, fit.verts,
                    faces=flame_faces, segmenter=self.segmenter,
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
        # Kulak: saç/duvar düşen pikselleri ele; elenen ve görünmeyen kulağı (saç rengiyle dolmasın diye)
        # görünen en yakın kulak dokusundan ya da ten renginden tamamla. Hata olursa doku olduğu gibi kalır.
        try:
            texture, visible, ear_stats = fix_ear_texture(
                texture, visible, verts, self.faces, self.atlas, self.ear_texel_w)
            print(f"[ear] piksel={ear_stats['ear']} elenen={ear_stats['gated']} tamamlanan={ear_stats['painted']}",
                  flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"[ear] atlandı: {type(error).__name__}", flush=True)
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
        write_model(dest, verts, self.faces, self.uv, texture, self.flame_idx)
        return {
            "anchors": {name: fit.verts[index].tolist() for name, index in self.anchor_ids.items()},
            "seconds": {"check": checked, "fit": fit.seconds, "nose": nose_seconds,
                        "texture": textured, "glb": perf_counter() - started},
            "warnings": warnings + fit.warnings,
        }
