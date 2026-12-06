"""Yüz çevresi düzeltmesi: yapay elipsoid kafa ile (gerçek yüz yok)."""
import unittest

import numpy as np

from geometry.contour import OVAL_PAIRS, widen_face, width_ratios

A, B, C = 0.07, 0.11, 0.09          # elipsoid yarı eksenleri (x, y, z), metre
CAM = dict(R=np.eye(3), s=2000.0, t=np.array([400.0, 450.0, 0.0]))
NASION = np.array([0.0, 0.02, C])


def ellipsoid(n_th=90, n_ph=180):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n_th), np.linspace(-np.pi, np.pi, n_ph))
    return np.stack([A * np.sin(th) * np.cos(ph), B * np.cos(th), C * np.sin(th) * np.sin(ph)], -1).reshape(-1, 3)


def photo_landmarks(widen):
    """Yüz çevresi çiftlerini, modelin `widen` katı genişlikte ve y ∈ [−6, +3] cm aralığında yerleştir."""
    lm = np.zeros((478, 2))
    for (a, b), y in zip(OVAL_PAIRS, np.linspace(0.03, -0.06, len(OVAL_PAIRS))):
        half = A * np.sqrt(1 - (y / B) ** 2) * widen
        v = CAM["t"][1] - CAM["s"] * y
        lm[a] = (CAM["t"][0] - CAM["s"] * half, v)
        lm[b] = (CAM["t"][0] + CAM["s"] * half, v)
    return lm


class ContourTests(unittest.TestCase):
    def setUp(self):
        self.V = ellipsoid()
        self.front = (self.V[:, 2] - NASION[2]) > -0.09          # ön yarı

    def test_measures_ratio(self):
        samples = width_ratios(self.V, CAM, photo_landmarks(1.15), self.front)
        self.assertGreaterEqual(len(samples), 8)
        for _, r, _ in samples:
            self.assertAlmostEqual(r, 1.15, delta=0.03)

    def test_widened_silhouette_matches_photo_and_mid_face_is_fixed(self):
        lm = photo_landmarks(1.15)
        V2, used = widen_face(self.V, NASION, width_ratios(self.V, CAM, lm, self.front))
        self.assertTrue(used)
        for _, r, _ in width_ratios(V2, CAM, lm, self.front):
            self.assertAlmostEqual(r, 1.0, delta=0.04)
        mid = np.abs(self.V[:, 0]) < 0.025
        np.testing.assert_allclose(V2[mid], self.V[mid], atol=1e-6)            # burun/ağız bandı sabit
        np.testing.assert_allclose(V2[:, 1:], self.V[:, 1:], atol=1e-6)        # yalnız x değişir

    def test_clamps_and_needs_enough_samples(self):
        V2, used = widen_face(self.V, NASION, [(0.0, 1.5, 0.07)] * 3)
        self.assertEqual(used, [])
        np.testing.assert_allclose(V2, self.V, atol=1e-6)
        samples = width_ratios(self.V, CAM, photo_landmarks(2.0), self.front)
        _, used = widen_face(self.V, NASION, samples)
        self.assertLessEqual(max(used), 1.25 + 1e-9)


if __name__ == "__main__":
    unittest.main()
