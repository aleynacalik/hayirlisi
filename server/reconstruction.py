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
from texture.ear import EarSynthesizer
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
    "right_side": "Sağ dik profil fotoğrafı", "left_side": "Sol dik profil fotoğrafı",
    "back": "Kafa arkası fotoğrafı",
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


def _confident_head_tex_mask(seg: dict[str, np.ndarray], h: int, w: int) -> np.ndarray:
    """256x256 segmentasyon kenarındaki duvar/yaka bulaşmasını olasılık eşiği + ölçekli erozyonla temizler."""
    fg_raw = seg["head_fg"].astype(np.uint8)
    fg_conf = (
        seg["head_fg"]
        & (seg["head_fg_prob"] >= 0.65)
        & (seg["bg_prob"] <= 0.25)
        & (~(seg["body_skin"] & (seg["bg_prob"] > 0.12)))
    ).astype(np.uint8)
    if fg_conf.sum() < max(256, int(0.35 * fg_raw.sum())):
        fg_conf = fg_raw
    erode_px = int(np.clip(round(min(h, w) * 0.0065), 4, 12))
    k_tex = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    fg_er = cv2.erode(fg_conf, k_tex)
    if fg_er.sum() < 256:
        k_fb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        fg_er = cv2.erode(fg_raw, k_fb)
    return fg_er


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
        # Doku maskesi: yüksek güven + çözünürlüğe ölçekli erozyon -> boyun/yaka/duvar bulaşmasını sıfırlar
        fg_eroded = _confident_head_tex_mask(seg, h, w)
        fg_tex = _connected_to_core(fg_eroded, safe_core)
        if fg_tex.sum() < 256:
            fg_tex = _connected_to_core(fg_raw, safe_core)
        # Kulak koruması için yüz-ten maskesi ve Lab saç-ten ayrımı için yumuşak saç olasılığı
        k_face = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        face_skin_tex = cv2.erode(seg["face_skin"].astype(np.uint8), k_face) != 0
        hair_prob = np.clip(seg["hair_prob"] / np.maximum(seg["head_fg_prob"], 1e-4), 0.0, 1.0).astype(np.float32)
        return dict(
            core=safe_core, skin=skin_matches, fg_tex=fg_tex, sil=sil_mask,
            face_skin=face_skin_tex, hair_prob=hair_prob, seg_mode=True,
        )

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


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """En büyük bağlı bileşeni döndürür (uzaktaki gürültü/kişi parçalarını atar)."""
    u8 = mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    if count <= 1:
        return u8 != 0
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == best


def _fit_silhouette_camera(verts: np.ndarray, view: str, seg: dict[str, np.ndarray], img_wh: tuple[int, int]):
    """Yüz noktası aranmayan sağ dik, sol dik ve kafa arkası fotoğraflarını FLAME silüetine hizalar."""
    from scipy.spatial.transform import Rotation

    is_right = view in ("right90", "right_side")
    yaw = 180.0 if view == "back" else (90.0 if is_right else -90.0)
    R = Rotation.from_euler("y", yaw, degrees=True).as_matrix().astype(np.float64)
    w, h = img_wh

    y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    y_span = max(y_max - y_min, 1e-4)
    z_span = max(z_max - z_min, 1e-4)
    y_rel = (verts[:, 1] - y_min) / y_span
    z_rel = (verts[:, 2] - z_min) / z_span

    if view == "back":
        fg = seg["hair"] | seg["face_skin"]
        if fg.mean() < 0.02:
            fg = seg["head_fg"]
        if fg.mean() < 0.02:
            return None
        fg = _largest_component(fg)
        ys, xs = np.nonzero(fg)
        y_top = float(ys.min())
        y_bot = float(ys.max())
        # Uzun saç aşağı sarksa bile kafa genişliğini üst kafa bandından güvenle ölç (2 tur)
        upper = ys <= (y_top + 0.55 * max(y_bot - y_top, 1.0))
        x_lo, x_hi = float(np.percentile(xs[upper], 1)), float(np.percentile(xs[upper], 99))
        w_est = max(x_hi - x_lo, 20.0)
        head_band = (ys >= y_top + 0.12 * w_est) & (ys <= y_top + 0.95 * w_est)
        if head_band.sum() >= 64:
            x_lo, x_hi = float(np.percentile(xs[head_band], 1)), float(np.percentile(xs[head_band], 99))
            w_est = max(x_hi - x_lo, 20.0)

        head_v = verts[y_rel > 0.38]
        c = head_v @ R.T
        u_min, u_max = float(np.percentile(c[:, 0], 1)), float(np.percentile(c[:, 0], 99))
        v_top = float((-c[:, 1]).min())
        v_nape = float((-c[:, 1]).max())
        s_width = (w_est * 0.99) / max(u_max - u_min, 1e-4)

        # Kısa/orta saçta ense derisi (body_skin) görünüyorsa saç alt sınırını doğal enseye (y_rel≈0.38) hizala;
        # böylece arka saç boyun altına/yakaya kadar sarkmaz. Uzun saçta yalnız kafa genişliği kullanılır.
        s = s_width
        if seg["hair"].mean() >= 0.02 and seg["body_skin"].mean() >= 0.008:
            hy, hx = np.nonzero(_largest_component(seg["hair"]))
            by, _ = np.nonzero(seg["body_skin"])
            h_bot = float(np.percentile(hy, 96))
            # Ense derisi saçın altında görünüyorsa kısa/orta saçtır
            if float(np.percentile(by, 60)) > h_bot - 0.12 * w_est:
                h_span = h_bot - y_top
                if 0.80 * w_est <= h_span <= 1.45 * w_est:
                    s_nape = h_span / max(v_nape - v_top, 1e-4)
                    s = 0.45 * s_width + 0.55 * s_nape

        tx = 0.5 * (x_lo + x_hi) - s * 0.5 * (u_min + u_max)
        ty = (y_top + 0.015 * w_est) - s * v_top
    else:
        # 90° tam yan profil: öncelikle saç hacminden etkilenmeyen face_skin (alın-burun-çene-kulak) ile hizala
        fmask = seg["face_skin"]
        if fmask.mean() >= 0.015:
            fmask = _largest_component(fmask)
            ys, xs = np.nonzero(fmask)
            # Yanlış yöne dönük (ters) profil yüklenmişse kafa/saç ters yapışmasın
            if seg["hair"].mean() >= 0.025:
                hx_mean = float(np.nonzero(seg["hair"])[1].mean())
                fx_mean = float(xs.mean())
                if is_right and (fx_mean < hx_mean - 0.08 * w):
                    return None
                if (not is_right) and (fx_mean > hx_mean + 0.08 * w):
                    return None
            fx0, fx1 = float(xs.min()), float(xs.max())
            fy0, fy1 = float(ys.min()), float(ys.max())
            face_v = verts[(y_rel >= 0.34) & (y_rel <= 0.84) & (z_rel >= 0.34)]
            c = face_v @ R.T
            u_min, u_max = float(c[:, 0].min()), float(c[:, 0].max())
            v_min, v_max = float((-c[:, 1]).min()), float((-c[:, 1]).max())
            sv = (fy1 - fy0) / max(v_max - v_min, 1e-4)
            su = (fx1 - fx0) / max(u_max - u_min, 1e-4)
            s = 0.65 * sv + 0.35 * su
            ty = 0.5 * (fy0 + fy1) - s * 0.5 * (v_min + v_max)
            # Ön profil ucuna (burun/yüz önü) ve merkeze dengeli hizala -> kulak gerçek kulağa oturur
            tx_ctr = 0.5 * (fx0 + fx1) - s * 0.5 * (u_min + u_max)
            tx_front = (fx1 - s * u_max) if is_right else (fx0 - s * u_min)
            tx = 0.5 * tx_ctr + 0.5 * tx_front
        else:
            fg = seg["face_hair"] if seg["face_hair"].mean() >= 0.02 else seg["head_fg"]
            if fg.mean() < 0.02:
                return None
            fg = _largest_component(fg)
            ys, xs = np.nonzero(fg)
            x0, x1 = float(xs.min()), float(xs.max())
            y0, y1 = float(ys.min()), float(ys.max())
            head_v = verts[y_rel > 0.36]
            c = head_v @ R.T
            u_min, u_max = float(c[:, 0].min()), float(c[:, 0].max())
            v_min, v_max = float((-c[:, 1]).min()), float((-c[:, 1]).max())
            s = min((x1 - x0) / max(u_max - u_min, 1e-4), (y1 - y0) / max(v_max - v_min, 1e-4)) * 0.95
            tx = 0.5 * (x0 + x1) - s * 0.5 * (u_min + u_max)
            ty = (y0 + 0.02 * (y1 - y0)) - s * v_min

    if not (np.isfinite(s) and s > 0 and np.isfinite(tx) and np.isfinite(ty)):
        return None
    return dict(view=view, R=R, t=np.array([tx, ty, 0.0], dtype=np.float64), s=float(s), img_wh=(w, h))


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
        flame_template = self.fitter.flame.template.detach().cpu().numpy().astype(np.float32)
        self.canon_verts = flame_template[self.flame_idx]
        self.tshirt = TShirtOverlay.build(self.atlas, self.faces, self.canon_verts)
        self.ear_synth = EarSynthesizer.build(
            self.atlas, self.faces, self.canon_verts, flame_template, self.fitter.flame.faces,
            flame_idx=self.flame_idx,
        )

    def check(self, file, slot):
        from geometry.photo_check import check_photo

        rgb = decode_photo(file)
        with self.lock:
            return check_photo(rgb, slot, self.detector, segmenter=self.segmenter)

    def yaw(self, detection) -> float:
        """Baş yaw'ı (derece); işaret landmarks.yaw_deg ile aynı: + = sağ çapraz."""
        from geometry.landmarks import similarity_fit, yaw_deg

        rotation, _, _ = similarity_fit(self.template_points, detection["lm3d"][self.fitter.emb.mp_idx])
        return yaw_deg(rotation)

    def reconstruct(self, files, dest: Path, video=None) -> dict:
        from geometry.nose import nose_mask, refine_nose

        images = {}
        observations = {}
        sil_only_images = {}  # Kafa arkası (back) ve yüz noktası bulunamayan 90° profiller (yalnız doku)
        warnings = []
        with self.lock:
            started = perf_counter()
            for view, file in files.items():
                try:
                    rgb = decode_photo(file)
                except BadPhoto as error:
                    message = f"{VIEW_LABELS.get(view, view)}: {error}"
                    if view == "front":
                        raise BadPhoto(message) from error
                    warnings.append(message)
                    continue
                if view in ("right_side", "left_side", "back"):
                    sil_only_images[view] = rgb
                    continue
                detection = self.detector.detect(rgb)
                if detection is None:
                    message = f"{VIEW_LABELS.get(view, view)}: Yüz bulunamadı"
                    if view == "front":
                        raise BadPhoto(message)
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
                from server.video import PROFILE_MIN_YAW

                if not any(abs(self.yaw(det)) >= PROFILE_MIN_YAW for det in observations.values()):
                    warnings.append("Burun profilini gösteren net bir yan kare bulunamadı; burun şekli yaklaşık "
                                    "kaldı. Videoda başınızı iki yana da yavaşça tam yana (90°'ye yakın) çevirin.")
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
        # Kamerası zayıf hizalanmış ek açılar (ör. 90°/video) yüz/burun dokusunda çiftleme yapmasın.
        def _keep_tex_cam(c):
            v = c["view"]
            if v in SLOT_NAMES:
                return True
            rep = fit.reproj_px.get(v, {})
            nose_err = rep.get("nose", 0.0)
            all_err = rep.get("all", 0.0)
            if v in ("right90", "left90") or abs(float(np.asarray(c["R"])[2, 0])) >= 0.85:
                return nose_err <= 5.5 and all_err <= 7.5
            return nose_err <= 3.8 and all_err <= 5.0

        tex_cams = [c for c in fit.cams if _keep_tex_cam(c)]
        if not tex_cams:
            tex_cams = fit.cams
        flame_faces = self.fitter.flame.faces
        tex_images = dict(fit.images)
        masks = {
            c["view"]: finalize_texture_mask(mask_caches[c["view"]], c, fit.verts, faces=flame_faces)
            for c in tex_cams
        }
        face_masks = {
            c["view"]: mask_caches[c["view"]].get("face_skin")
            for c in tex_cams
            if mask_caches[c["view"]].get("face_skin") is not None
        }
        hair_probs = {
            c["view"]: mask_caches[c["view"]].get("hair_prob")
            for c in tex_cams
            if mask_caches[c["view"]].get("hair_prob") is not None
        }

        # Kafa arkası (back) ve Sağ/Sol Dik: nokta-hizalı 90° yoksa segmenter silüetiyle hizalanıp yalnız
        # yan-arka kafa/saç bölgesini boyar (burun/göz/ön yanağa kesinlikle dokunmaz).
        existing_views = {c["view"] for c in tex_cams}
        if sil_only_images and self.segmenter is not None:
            for sview, srgb in sil_only_images.items():
                if sview == "right_side" and "right90" in existing_views:
                    continue
                if sview == "left_side" and "left90" in existing_views:
                    continue
                sh, sw = srgb.shape[:2]
                with self.lock:
                    seg = self.segmenter.segment(srgb)
                scam = _fit_silhouette_camera(fit.verts, sview, seg, (sw, sh))
                if scam is None:
                    continue
                scam["silhouette"] = True
                fg_er = _largest_component(_confident_head_tex_mask(seg, sh, sw)).astype(np.uint8)
                tex_cams.append(scam)
                tex_images[sview] = srgb
                masks[sview] = fg_er
                k_face = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                face_masks[sview] = cv2.erode(seg["face_skin"].astype(np.uint8), k_face) != 0
                hair_probs[sview] = np.clip(
                    seg["hair_prob"] / np.maximum(seg["head_fg_prob"], 1e-4), 0.0, 1.0
                ).astype(np.float32)

        verts = fit.verts[self.flame_idx]
        blend_meta = {}
        texture, visible = blend_textures(
            verts, self.faces, self.atlas, tex_cams, tex_images, masks,
            flame_idx=self.flame_idx, face_masks=face_masks or None,
            hair_probs=hair_probs or None, canon_verts=self.canon_verts, meta=blend_meta,
        )
        if not visible.any():
            raise BadPhoto("Fotoğraflar modele yansıtılamadı. Yüzü kadrajın ortasına alıp tekrar deneyin.")
        # Fotoğrafta görünmeyen kafa tepesi, arkası ve enseyi 3D saç dokusuyla yumuşakça tamamla.
        texture = fill_head(
            texture, visible, verts=verts, faces=self.faces, atlas=self.atlas,
            hair_mask=blend_meta.get("hair_mask"),
        )
        # Her iki kulağı 3B geometriye %100 hizalı sıcak alt-yüzey AO + eğrilik + yerel yanak teniyle tamamla.
        texture = self.ear_synth.apply(
            texture,
            visible,
            fit.verts,
            self.flame_idx,
            hair_mask=blend_meta.get("hair_mask"),
            hair_prob=blend_meta.get("hair_prob"),
            ear_shift=blend_meta.get("ear_shift"),
        )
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
