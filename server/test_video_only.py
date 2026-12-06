"""Yalnız video modu: zorunlu açıların videodan seçilmesi (yapay desen, gerçek yüz yok)."""
from io import BytesIO
from pathlib import Path
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from server.video import _yaw_function, select_video_slots, select_video_views

POINTS = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, -1, 0]], np.float32)
TILES = (np.indices((96, 96)).sum(axis=0) // 5 % 2 * 75).astype(np.uint8)
# Karenin baskın rengi sahte dedektöre baş açısını söyler: gri = ön, kırmızı = sağ, mavi = sol.
COLORS = {"front": [85, 85, 85], "right": [50, 85, 118], "left": [118, 85, 50]}


def observation(angle):
    r = Rotation.from_euler("y", angle, degrees=True).as_matrix()
    return {"lm2d": np.array([[8, 8], [90, 8], [90, 90], [8, 90]]), "lm3d": POINTS @ r.T}


def fake_models(angles):
    emb = SimpleNamespace(points=lambda x: x, mp_idx=np.arange(4))
    fitter = SimpleNamespace(flame=lambda: torch.from_numpy(POINTS[None]), emb=emb)

    def detect(frame):
        b, r = frame[:, :, 2].mean(), frame[:, :, 0].mean()   # frame RGB
        if r - b > 20:
            return observation(angles["right"])
        if b - r > 20:
            return observation(angles["left"])
        return observation(angles["front"])

    return fitter, SimpleNamespace(detect=detect)


def make_video(groups, frames_each=12):
    with TemporaryDirectory() as d:
        path = Path(d) / "pattern.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 96))
        assert writer.isOpened()
        for group in groups:
            for _ in range(frames_each):
                writer.write(TILES[:, :, None] + np.array(COLORS[group], dtype=np.uint8))
        writer.release()
        return path.read_bytes()


class VideoOnlyTests(unittest.TestCase):
    def test_picks_front_and_both_diagonals(self):
        fitter, detector = fake_models({"front": 3, "right": 48, "left": -44})
        data = make_video(["right", "front", "left"])
        for spool_limit in (1, len(data) + 1):
            with SpooledTemporaryFile(max_size=spool_limit) as upload:
                upload.write(data)
                upload.seek(0)
                slots = select_video_slots(upload, detector, fitter)
                self.assertEqual(set(slots), {"front", "right45", "left45"})
                self.assertFalse(upload.closed)
                # Aynı akış ikinci kez (ek açı seçimi için) okunabilmeli.
                upload.seek(0)
                extra = select_video_views(upload, detector, fitter,
                                           {k: det for k, (_, det) in slots.items()})
                self.assertEqual(extra, {})   # ±45 zaten seçildi, yeni açı yok

    def test_out_of_range_angles_leave_slots_empty(self):
        # Yalnız 80° profiller: hiçbir zorunlu yuvanın aralığına girmez.
        fitter, detector = fake_models({"front": 80, "right": 80, "left": -80})
        slots = select_video_slots(BytesIO(make_video(["right", "left"])), detector, fitter)
        self.assertEqual(slots, {})

    def test_missing_side_is_reported_by_absence(self):
        fitter, detector = fake_models({"front": 0, "right": 45, "left": -45})
        slots = select_video_slots(BytesIO(make_video(["front", "right"])), detector, fitter)
        self.assertEqual(set(slots), {"front", "right45"})

    def test_profile_frame_beats_mid_angle_frame(self):
        # Sağda 30° ve 60° kareler; ±45 zaten var. Burun profili için 60° seçilmeli.
        fitter, detector = fake_models({"front": 30, "right": 60, "left": -44})
        supplied = {k: observation(a) for k, a in {"front": 0, "right45": 45, "left45": -45}.items()}
        extra = select_video_views(BytesIO(make_video(["front", "right", "front"])), detector, fitter, supplied)
        self.assertEqual(set(extra), {"video_right"})
        self.assertAlmostEqual(_yaw_function(fitter)(extra["video_right"][1]), 60, delta=1)

    def test_profile_close_to_diagonal_is_still_used(self):
        # 58° kare mevcut 47° çaprazdan yalnız 11° uzak; eskiden atılırdı, artık profil olarak alınır.
        fitter, detector = fake_models({"front": 0, "right": 58, "left": -47})
        supplied = {k: observation(a) for k, a in {"front": 0, "right45": 47, "left45": -47}.items()}
        extra = select_video_views(BytesIO(make_video(["right", "front", "left"])), detector, fitter, supplied)
        self.assertEqual(set(extra), {"video_right"})

    def test_invalid_container(self):
        fitter, detector = fake_models({"front": 0, "right": 45, "left": -45})
        self.assertEqual(select_video_slots(BytesIO(b"not a video"), detector, fitter), {})


if __name__ == "__main__":
    unittest.main()
