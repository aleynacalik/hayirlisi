"""Kulak dokusu ve saç hacmi: yapay geometri ve desenle (gerçek yüz yok)."""
import unittest

import cv2
import numpy as np

from texture.ears_hair import (ear_texel_weight, ear_vertex_mask, estimate_hair_thickness, fix_ear_texture,
                                hair_top_row, inpaint_lower_face)
from texture.project import TexelMap

SKIN = (200, 150, 120)


def synthetic_head():
    """Kutu biçimli kafa: köşeler + yüz ortası ve kulak üçgenleri (metre)."""
    corners = [(x, y, z) for x in (-0.08, 0.08) for y in (-0.12, 0.12) for z in (-0.10, 0.10)]
    face = [(-0.02, 0.0, 0.10), (0.02, 0.0, 0.10), (0.0, 0.03, 0.10)]          # yüz ortası (ten örneği)
    ear = [(0.079, -0.01, -0.05), (0.079, 0.01, -0.05), (0.079, 0.0, -0.04)]   # kulak kepçesi
    verts = np.array(corners + face + ear, np.float32)
    faces = np.array([[8, 9, 10], [11, 12, 13]])
    return verts, faces


class EarFixTests(unittest.TestCase):
    def setUp(self):
        self.verts, self.faces = synthetic_head()
        h, w = 40, 40
        tri = np.full((h, w), -1, np.int64)
        tri[:, :20] = 0                       # sol yarı: yüz
        tri[:, 20:] = 1                       # sağ yarı: kulak
        self.atlas = TexelMap(tri, np.full((h, w, 3), 1 / 3, np.float32))
        ear_v = np.zeros(len(self.verts), bool)
        ear_v[11:14] = True
        self.ear_w = ear_texel_weight(self.atlas, self.faces, np.arange(len(self.verts)), ear_v)

    def test_off_skin_and_unseen_ear_texels_become_skin(self):
        tex = np.zeros((40, 40, 3), np.uint8)
        tex[:, :] = SKIN
        tex[:10, 20:] = (25, 20, 20)          # saç gibi koyu
        tex[10:20, 20:] = (235, 235, 232)     # duvar gibi açık
        vis = np.ones((40, 40), bool)
        vis[30:, 20:] = False                 # fotoğrafta hiç görünmeyen kulak
        out, vis2, stats = fix_ear_texture(tex, vis, self.verts, self.faces, self.atlas, self.ear_w)
        self.assertEqual(stats["ear"], 40 * 20)
        self.assertEqual(stats["gated"], 20 * 20)
        self.assertEqual(stats["painted"], 20 * 20 + 10 * 20)
        self.assertTrue(vis2.all())                                   # boyananlar görünür sayılır
        ear_px = out[:, 20:].reshape(-1, 3).astype(float)
        self.assertLess(np.abs(ear_px - np.array(SKIN) * 0.96).max(), 16)   # kulak tamamen ten tonunda
        np.testing.assert_array_equal(out[:, :20], tex[:, :20])       # yüz hiç değişmez
        np.testing.assert_array_equal(out[20:30, 20:], tex[20:30, 20:])  # tene benzeyen foto pikseli kalır

    def test_template_ear_mask_is_symmetric_and_lateral(self):
        # Yapay "kafa": nasion önde, iki yanda kulak noktaları
        V = np.array([[0, 0, 0], [0.085, -0.02, -0.11], [-0.085, -0.02, -0.11], [0.05, -0.02, -0.11],
                      [0.085, 0.05, -0.11]], np.float64)
        np.testing.assert_array_equal(ear_vertex_mask(V, 0), [False, True, True, False, False])


class LowerFaceInpaintTests(unittest.TestCase):
    def test_unseen_chin_takes_nearby_beard_colour(self):
        verts, faces = synthetic_head()
        # Yüz üçgenini çene altına taşı (y < y_cut, önde)
        verts = verts.copy()
        verts[8:11, 1] -= 0.08
        tri = np.full((20, 20), -1, np.int64)
        tri[:, :] = 0
        atlas = TexelMap(tri, np.full((20, 20, 3), 1 / 3, np.float32))
        atlas.barycentric[:, :, :] = np.linspace(0, 1, 20)[None, :, None] * [1, 0, 0] +             np.linspace(1, 0, 20)[None, :, None] * [0, 1, 0]
        tex = np.full((20, 20, 3), 200, np.uint8)            # görünmeyen: düz ten (eski davranış)
        tex[:, :10] = (60, 45, 40)                            # görünen sakal
        vis = np.zeros((20, 20), bool)
        vis[:, :10] = True
        out, vis2, n = inpaint_lower_face(tex, vis, verts, faces, atlas, y_cut=-0.03)
        self.assertEqual(n, 20 * 10)
        self.assertTrue(vis2.all())
        self.assertLess(np.abs(out[:, 10:].astype(int) - [60, 45, 40]).max(), 2)   # sakal rengi devam eder
        np.testing.assert_array_equal(out[:, :10], tex[:, :10])


class HairThicknessTests(unittest.TestCase):
    def test_measures_hair_cap_above_skull(self):
        # Yarıçapı 9 cm küre "kafatası"; fotoğrafta saç 2 cm daha yukarıda biter.
        th, ph = np.meshgrid(np.linspace(0, np.pi, 60), np.linspace(0, 2 * np.pi, 120))
        r = 0.09
        verts = np.stack([r * np.sin(th) * np.cos(ph), r * np.cos(th), r * np.sin(th) * np.sin(ph)], -1).reshape(-1, 3)
        s, t = 2000.0, np.array([400.0, 450.0, 0.0])
        cam = dict(R=np.eye(3), s=s, t=t)
        img = np.full((900, 800, 3), 235, np.uint8)
        cv2.circle(img, (400, 450), int(round((r + 0.02) * s)), (30, 25, 25), -1)   # saç
        cv2.circle(img, (400, 450), int(round(r * s)), SKIN, -1)                    # kafa
        self.assertAlmostEqual(estimate_hair_thickness(verts, cam, img), 0.02, delta=0.002)

    def test_unreliable_when_hair_touches_frame_top(self):
        img = np.full((300, 300, 3), 30, np.uint8)       # arka plan yok: saç kadrajı dolduruyor
        self.assertIsNone(hair_top_row(img, 100, 200))


if __name__ == "__main__":
    unittest.main()
