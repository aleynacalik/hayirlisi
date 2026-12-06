"""Silüetten şekil düzeltmesi: yapay küre kafa ve yapay maskelerle (gerçek yüz yok)."""
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from geometry.silhouette import fit_ears_lateral, fit_silhouettes, foreground_mask, iou, model_mask


def uv_sphere(r=0.08, n_th=40, n_ph=80):
    th = np.linspace(0, np.pi, n_th)
    ph = np.linspace(0, 2 * np.pi, n_ph, endpoint=False)
    V = [(0.0, r, 0.0)]
    for t in th[1:-1]:
        for p in ph:
            V.append((r * np.sin(t) * np.cos(p), r * np.cos(t), r * np.sin(t) * np.sin(p)))
    V.append((0.0, -r, 0.0))
    V = np.array(V)
    F, rings = [], n_th - 2
    idx = lambda i, j: 1 + i * n_ph + (j % n_ph)
    for j in range(n_ph):
        F.append((0, idx(0, j + 1), idx(0, j)))
        F.append((len(V) - 1, idx(rings - 1, j), idx(rings - 1, j + 1)))
    for i in range(rings - 1):
        for j in range(n_ph):
            a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j), idx(i + 1, j + 1)
            F += [(a, b, d), (a, d, c)]
    return V, np.array(F)


def circle_view(R, r_photo, s=1500.0, size=400):
    cam = dict(R=R, s=s, t=np.array([size / 2, size / 2]))
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(round(r_photo * s)), 1, -1)
    return {"cam": cam, "mask": mask.astype(bool), "row_max": None}


class SilhouetteFitTests(unittest.TestCase):
    def test_grows_toward_larger_photo_silhouette(self):
        V, F = uv_sphere(0.08)
        views = [circle_view(np.eye(3), 0.095),
                 circle_view(Rotation.from_euler("y", 90, degrees=True).as_matrix(), 0.095)]
        w = np.ones(len(V))
        w[V[:, 2] > 0.06] = 0.0                           # "yüz ortası" kilitli
        V2, st = fit_silhouettes(V, F, views, w, iters=8)
        for b, a in zip(st["iou_before"], st["iou_after"]):
            self.assertGreater(a, b + 0.08)
        r = np.linalg.norm(V2, axis=1)
        side = (np.abs(V[:, 1]) < 0.02) & (np.abs(V[:, 0]) > 0.07)
        self.assertGreater(r[side].mean(), 0.088)        # 8 cm → 9,5 cm'ye doğru
        np.testing.assert_allclose(V2[w == 0], V[w == 0], atol=1e-6)

    def test_does_not_move_when_already_matching(self):
        V, F = uv_sphere(0.08)
        views = [circle_view(np.eye(3), 0.08)]
        V2, st = fit_silhouettes(V, F, views, np.ones(len(V)), iters=4)
        self.assertLess(st["max_mm"], 2.0)
        self.assertGreater(st["iou_after"][0], 0.95)

    def test_foreground_mask_on_plain_wall(self):
        img = np.full((300, 240, 3), (232, 230, 226), np.uint8)
        cv2.ellipse(img, (120, 150), (70, 95), 0, 0, 360, (40, 30, 28), -1)      # saç/kafa
        cv2.ellipse(img, (120, 175), (55, 65), 0, 0, 360, (200, 150, 120), -1)   # yüz
        m = foreground_mask(img, (120, 175))
        ref = np.zeros((300, 240), np.uint8)
        cv2.ellipse(ref, (120, 150), (70, 95), 0, 0, 360, 1, -1)
        self.assertGreater(iou(m, ref.astype(bool)), 0.95)

    def test_foreground_mask_rejects_busy_background(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
        self.assertIsNone(foreground_mask(img, (100, 100)))

    def test_model_mask_matches_projection(self):
        V, F = uv_sphere(0.08)
        m = model_mask(V, F, dict(R=np.eye(3), s=1500.0, t=np.array([200.0, 200.0])), (400, 400))
        ref = np.zeros((400, 400), np.uint8)
        cv2.circle(ref, (200, 200), 120, 1, -1)
        self.assertGreater(iou(m, ref.astype(bool)), 0.97)


class EarShiftTests(unittest.TestCase):
    def test_ears_move_inward_to_photo_edge(self):
        # Kafa: x ∈ [−0.07, 0.07]; kulak noktaları x = ±0.09; fotoğrafta kulak kenarı ±0.082'de
        V = np.array([[x, y, 0.0] for x in np.linspace(-0.07, 0.07, 15) for y in np.linspace(-0.05, 0.05, 11)]
                     + [[sx * 0.09, y, -0.02] for sx in (-1, 1) for y in np.linspace(-0.02, 0.02, 12)])
        ear = np.zeros(len(V), bool)
        ear[-24:] = True
        cam = dict(R=np.eye(3), s=1000.0, t=np.array([200.0, 200.0]))
        mask = np.zeros((400, 400), bool)
        mask[100:300, 200 - 82:200 + 82 + 1] = True
        V2, sh = fit_ears_lateral(V, ear, cam, mask)
        self.assertAlmostEqual(sh["sol_mm"], -8.0, delta=1.0)
        self.assertAlmostEqual(sh["sag_mm"], -8.0, delta=1.0)
        self.assertAlmostEqual(float(np.abs(V2[ear, 0]).max()), 0.082, delta=0.001)
        np.testing.assert_allclose(V2[:, 1:], V[:, 1:], atol=1e-6)      # yalnız yatay kayma


if __name__ == "__main__":
    unittest.main()
