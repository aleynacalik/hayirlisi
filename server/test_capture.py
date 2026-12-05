from io import BytesIO
from pathlib import Path
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from server.reconstruction import texture_mask
from server.video import select_video_views


class CaptureTests(unittest.TestCase):
    def test_mask_extends_only_to_connected_skin(self):
        image = np.full((100, 120, 3), [10, 80, 180], np.uint8)
        image[20:80, 20:95] = [160, 110, 85]
        det = {"lm2d": np.array([[30, 30], [30, 65], [60, 65], [60, 30]])}
        verts = np.array([[15, -15, 0], [15, -90, 0], [100, -90, 0], [100, -15, 0]])
        mask = texture_mask(image, det, dict(R=np.eye(3), s=1, t=np.zeros(3)), verts)
        self.assertTrue(mask[40, 85])
        self.assertTrue(mask[75, 48])
        self.assertFalse(mask[40, 98])

    def test_video_adds_distinct_views_and_rejects_repeated_angles(self):
        points = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, -1, 0]], np.float32)
        emb = SimpleNamespace(points=lambda x: x, mp_idx=np.arange(4))
        fitter = SimpleNamespace(flame=lambda: torch.from_numpy(points[None]), emb=emb)
        def observation(angle):
            r = Rotation.from_euler("y", angle, degrees=True).as_matrix()
            return {"lm2d": np.array([[8, 8], [90, 8], [90, 90], [8, 90]]),
                    "lm3d": points @ r.T}
        def detect(frame):
            return observation(75 if frame[:, :, 0].mean() > frame[:, :, 2].mean() else -70)
        detector = SimpleNamespace(detect=detect)
        supplied = {str(i): observation(i) for i in [0, 42, -42]}
        tiles = (np.indices((96, 96)).sum(axis=0) // 5 % 2 * 75).astype(np.uint8)
        with TemporaryDirectory() as d:
            path = Path(d) / "pattern.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 96))
            self.assertTrue(writer.isOpened())
            for i in range(16):
                color = [118, 85, 50] if i < 8 else [50, 85, 118]
                writer.write(tiles[:, :, None] + np.array(color, dtype=np.uint8))
            writer.release()
            data = path.read_bytes()
        # FastAPI UploadFile.file bir SpooledTemporaryFile'dır. Hem RAM hem disk yolunu dene.
        for spool_limit in (1, len(data) + 1):
            with SpooledTemporaryFile(max_size=spool_limit) as upload:
                upload.write(data)
                upload.seek(0)
                selected = select_video_views(upload, detector, fitter, supplied)
                self.assertEqual(set(selected), {"video_left", "video_right"})
                self.assertFalse(upload.closed)
        self.assertEqual(set(selected), {"video_left", "video_right"})
        supplied.update({k: obs for k, (_, obs) in selected.items()})
        self.assertFalse(select_video_views(BytesIO(data), detector, fitter, supplied))
        self.assertFalse(select_video_views(BytesIO(b"invalid"), detector, fitter, supplied))
