"""Fotoğraf–model üst üste görünümü: kamera küçültmeyle tutarlı ölçeklenir (yapay görüntü, gerçek yüz yok)."""
import base64
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from server.reconstruction import photo_views


def project(view, X):
    R, s, t = np.array(view["R"]), view["s"], np.array(view["t"])
    c = R @ X
    return np.array([s * c[0] + t[0], -s * c[1] + t[1]])


class PhotoViewTests(unittest.TestCase):
    def test_downscale_keeps_projection_consistent(self):
        h, w = 1600, 1200
        R = Rotation.from_euler("y", 30, degrees=True).as_matrix()
        cam = dict(view="right45", R=R, s=3000.0, t=np.array([600.0, 700.0, 0.0]))
        X = np.array([0.01, -0.02, 0.08])          # örnek 3D nokta (metre)
        img = np.zeros((h, w, 3), np.uint8)
        u, v = project(dict(R=R, s=cam["s"], t=cam["t"][:2]), X).round().astype(int)
        cv2.circle(img, (u, v), 12, (255, 255, 255), -1)

        (view,) = photo_views([cam], {"right45": img})
        self.assertEqual(max(view["width"], view["height"]), 1024)
        self.assertEqual(view["label"], "Sağ çapraz fotoğraf")
        # Küçültülmüş görüntüde beyaz noktanın merkezi, küçültülmüş kameranın izdüşümüyle aynı yerde olmalı.
        jpg = base64.b64decode(view["image"].split(",", 1)[1])
        small = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
        ys, xs = np.nonzero(small > 128)
        np.testing.assert_allclose([xs.mean(), ys.mean()], project(view, X), atol=1.0)

    def test_skips_views_without_image_or_bad_camera(self):
        good = dict(view="front", R=np.eye(3), s=1000.0, t=np.zeros(3))
        bad = dict(view="left45", R=np.eye(3), s=float("nan"), t=np.zeros(3))
        img = np.zeros((10, 10, 3), np.uint8)
        views = photo_views([bad, good, dict(good, view="right45")], {"front": img, "left45": img})
        self.assertEqual([v["view"] for v in views], ["front"])


if __name__ == "__main__":
    unittest.main()
