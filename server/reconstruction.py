"""K1'in kafa ve kamera çıktısını dokulu GLB'ye dönüştürür."""
from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from texture.glb import read_glb, write_glb
from texture.make_flame_template import build_template
from texture.occlusion import apply_occlusion, shade_factor, vertex_openness
from texture.project import TexelMap, blend_textures


REPO = Path(__file__).resolve().parents[1]
FLAME_PATH = REPO / "assets" / "flame" / "flame.npz"
EMBEDDING_PATH = REPO / "contract" / "mp2flame.npz"
LANDMARKER_PATH = REPO / "assets" / "face_landmarker.task"
REGIONS_PATH = REPO / "contract" / "nose_regions.json"
UV_DIR = REPO / "outputs" / "flame"
REQUIRED_ASSETS = (FLAME_PATH, EMBEDDING_PATH, LANDMARKER_PATH)
VIEW_LABELS = {
    "front": "Ön fotoğraf", "right45": "Sağ çapraz fotoğraf", "left45": "Sol çapraz fotoğraf",
    "right90": "Sağ profil fotoğrafı", "left90": "Sol profil fotoğrafı",
}


SLOT_NAMES = {"front": "ön", "right45": "sağ çapraz", "left45": "sol çapraz"}


class BadPhoto(ValueError):
    """Fotoğraf yükleme ekranında gösterilebilecek bir girdi hatası."""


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


def texture_mask(rgb, detection, camera, verts):
    points = np.rint(detection["lm2d"]).astype(np.int32)
    core = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(core, cv2.convexHull(points), 1)
    # Kulak ve boyun için yalnız izdüşümün içindeki, yüze bitişik teni kabul et.
    projected = (verts @ camera["R"].T)[:, :2] * [camera["s"], -camera["s"]] + camera["t"][:2]
    outline = np.zeros_like(core)
    cv2.fillConvexPoly(outline, cv2.convexHull(np.rint(projected).astype(np.int32)), 1)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    skin = lab[::4, ::4][core[::4, ::4] != 0]
    if len(skin) < 32:
        return core
    low, high = np.percentile(skin, [15, 85], axis=0)
    margin = np.array([18, 5, 5])
    matches = cv2.inRange(lab, np.clip(low-margin, 0, 255), np.clip(high+margin, 0, 255))
    connected = core | (outline & (matches != 0))
    _, labels = cv2.connectedComponents(connected)
    return (labels == labels[core != 0][0]).astype(np.uint8)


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
            if video is not None:
                from server.video import select_video_views

                selected = select_video_views(video, self.detector, self.fitter, observations)
                for view, (image, detection) in selected.items():
                    images[view] = image
                    observations[view] = detection
                if not selected:
                    warnings.append("Videodan ek bir net açı seçilemedi. Fotoğraflar kullanıldı.")
            checked = perf_counter() - started
            try:
                fit = self.fitter.fit_observations(observations, images)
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
            # Seyrek burun noktalarına otururken uçta tek köşelik bir çıkıntı oluşmasını azalt.
            refined = refine_nose(self.fitter, fit, observations, lam_l=1.0)
            nose_seconds = perf_counter() - started
            if np.isfinite(refined.verts).all():
                fit = refined
            else:
                warnings.append("Burun ince ayarı uygulanamadı. İlk yüz modeli kullanıldı.")

        started = perf_counter()
        masks = {
            c["view"]: texture_mask(images[c["view"]], observations[c["view"]], c, fit.verts)
            for c in fit.cams
        }

        verts = fit.verts[self.flame_idx]
        texture, visible = blend_textures(
            verts, self.faces, self.atlas, fit.cams, fit.images, masks, flame_idx=self.flame_idx,
        )
        if not visible.any():
            raise BadPhoto("Fotoğraflar modele yansıtılamadı. Yüzü kadrajın ortasına alıp tekrar deneyin.")
        # Burun deliğinin içi fotoğraflarda görünmez; ten rengiyle dolup ışıkta parlamasın.
        nose_region = np.zeros(len(fit.verts), bool)
        nose_region[nose_mask(fit.verts.astype(np.float64))[0]] = True
        openness = vertex_openness(fit.verts, self.fitter.flame.faces, nose_region)
        apply_occlusion(texture, self.atlas, self.faces, shade_factor(openness)[self.flame_idx])
        textured = perf_counter() - started

        started = perf_counter()
        write_glb(dest, verts, self.faces, self.uv, texture, self.flame_idx)
        return {
            "anchors": {name: fit.verts[index].tolist() for name, index in self.anchor_ids.items()},
            "seconds": {"check": checked, "fit": fit.seconds, "nose": nose_seconds,
                        "texture": textured, "glb": perf_counter() - started},
            "warnings": warnings + fit.warnings,
        }
