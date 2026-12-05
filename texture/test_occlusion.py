"""Burun AO testleri: yalnız FLAME şablonu ve yapay doku (gerçek yüz yok).
Kullanım: python -m unittest texture.test_occlusion"""
import unittest
from pathlib import Path

import numpy as np

from texture.occlusion import apply_occlusion, shade_factor, vertex_openness
from texture.project import TexelMap

FLAME = Path(__file__).resolve().parents[1] / "assets" / "flame" / "flame.npz"


class OcclusionTests(unittest.TestCase):
    def test_factor_range(self):
        f = shade_factor(np.array([0.0, 0.15, 0.4, 0.6, 1.0]))
        self.assertAlmostEqual(f[0], f[1])
        self.assertTrue(np.all(np.diff(f) >= 0))
        self.assertEqual(f[-1], 1.0)
        self.assertEqual(f[-2], 1.0)

    def test_texels_and_padding_follow_vertex_factor(self):
        # İki üçgen: sol köşeleri açık (1), sağ köşeleri kapalı (0.25).
        triangle = np.full((4, 8), -1, np.int32)
        triangle[1:3, 1:3] = 0
        triangle[1:3, 5:7] = 1
        bary = np.full((4, 8, 3), 1 / 3, np.float32)
        atlas = TexelMap(triangle, bary)
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        factor = np.array([1, 1, 1, 0.25, 0.25, 0.25])
        tex = np.full((4, 8, 3), 200, np.uint8)
        apply_occlusion(tex, atlas, faces, factor, pad=1)
        self.assertEqual(tex[1, 1, 0], 200)
        self.assertEqual(tex[1, 5, 0], 50)
        self.assertEqual(tex[1, 7, 0], 50)        # pay en yakın yüzeyi izler
        self.assertEqual(tex[1, 0, 0], 200)

    @unittest.skipUnless(FLAME.is_file(), "FLAME varlığı yok")
    def test_template_nostrils_closed_tip_open(self):
        from geometry.fit import Fitter
        from geometry.nose import nose_mask

        fitter = Fitter(device="cpu")
        verts = fitter.flame()[0].detach().cpu().numpy().astype(np.float64)
        region = np.zeros(len(verts), bool)
        region[nose_mask(verts)[0]] = True
        openness = vertex_openness(verts, fitter.flame.faces, region)
        self.assertTrue(np.all(openness[~region] == 1))
        self.assertGreater(openness[3564], 0.8)   # burun ucu
        self.assertGreater(openness[3521], 0.8)   # burun sırtı
        closed = (openness[region] < 0.3).sum()
        self.assertTrue(40 <= closed <= 150, closed)


if __name__ == "__main__":
    unittest.main()
