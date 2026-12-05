"""server.reconstruction.write_model testi: alt bölünmüş GLB sözleşmeye uyuyor mu? Gerçek yüz yok, yalnızca FLAME şablonu.

Kullanım: python -m unittest server.test_write_model
"""
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from server.reconstruction import UV_DIR, write_model
from texture.glb import read_glb

TEMPLATE = UV_DIR / "template.glb"


@unittest.skipUnless(TEMPLATE.is_file(), "outputs/flame/template.glb yok (Reconstructor ilk açılışta üretir)")
class WriteModelTest(unittest.TestCase):
    def setUp(self):
        self.m = read_glb(TEMPLATE)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, iterations):
        out = Path(self.tmp.name) / f"m{iterations}.glb"
        t0 = time.perf_counter()
        write_model(out, self.m["verts"], self.m["faces"], self.m["uv"], self.m["texture"], self.m["flame_idx"], iterations)
        return read_glb(out), time.perf_counter() - t0

    def test_off_keeps_old_format(self):
        out, _ = self.write(0)
        self.assertEqual(len(out["verts"]), len(self.m["verts"]))
        self.assertNotIn("flame_pa", out)

    def test_two_iterations(self):
        out, seconds = self.write(2)
        n = len(out["verts"])
        self.assertEqual(len(out["faces"]), 16 * len(self.m["faces"]))
        self.assertEqual(out["uv"].shape, (n, 2))
        self.assertTrue(np.isfinite(out["verts"]).all())
        self.assertGreaterEqual(out["uv"].min(), -1e-4)
        self.assertLessEqual(out["uv"].max(), 1 + 1e-4)
        self.assertEqual(out["flame_pa"].shape, (n,))
        # Orijinal FLAME köşeleri (numara < 5023) kendi ebeveyni, yenilerin ebeveyni küçük numaralı
        old = out["flame_idx"] < 5023
        self.assertTrue((out["flame_pa"][old] == out["flame_idx"][old]).all())
        self.assertTrue((out["flame_pa"][~old] < out["flame_idx"][~old]).all())
        # Dikiş kopyaları aynı konumda
        ids, inv = np.unique(out["flame_idx"], return_inverse=True)
        mean = np.zeros((len(ids), 3))
        np.add.at(mean, inv, out["verts"])
        mean /= np.bincount(inv)[:, None]
        self.assertLess(np.abs(out["verts"] - mean[inv]).max() * 1000, 1e-3)  # mm
        self.assertLess(seconds, 5.0)
        print(f"  2 tur: {n} köşe, {seconds:.2f} sn, {len(ids)} benzersiz numara")


if __name__ == "__main__":
    unittest.main()
