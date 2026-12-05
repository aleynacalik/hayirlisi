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


class BadPhoto(ValueError):
    """Fotoğraf yükleme ekranında gösterilebilecek bir girdi hatası."""


def decode_photo(file):
    from geometry.landmarks import load_image

    try:
        return load_image(file)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise BadPhoto("Fotoğraf açılamadı. JPEG, PNG veya HEIC deneyin.") from error


class Reconstructor:
    def __init__(self):
        from geometry.fit import Fitter
        from geometry.landmarks import Detector

        self.fitter = Fitter()
        self.detector = Detector()
        self.lock = Lock()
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

    def reconstruct(self, files, dest: Path) -> dict:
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
        masks = {}
        for view, detection in observations.items():
            outline = cv2.convexHull(np.rint(detection["lm2d"]).astype(np.int32))
            mask = np.zeros(fit.images[view].shape[:2], dtype=np.uint8)
            cv2.fillConvexPoly(mask, outline, 1)
            masks[view] = mask

        verts = fit.verts[self.flame_idx]
        texture, visible = blend_textures(
            verts, self.faces, self.atlas, fit.cams, fit.images, masks, flame_idx=self.flame_idx,
        )
        if not visible.any():
            raise BadPhoto("Fotoğraflar modele yansıtılamadı. Yüzü kadrajın ortasına alıp tekrar deneyin.")
        textured = perf_counter() - started

        started = perf_counter()
        write_glb(dest, verts, self.faces, self.uv, texture, self.flame_idx)
        return {
            "anchors": {name: fit.verts[index].tolist() for name, index in self.anchor_ids.items()},
            "seconds": {"check": checked, "fit": fit.seconds, "nose": 0.0,
                        "texture": textured, "glb": perf_counter() - started},
            "warnings": warnings + fit.warnings,
        }
