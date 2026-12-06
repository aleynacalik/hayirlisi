"""Profil açısı noktaları (glabella, üst dudak) yapay bir orta çizgi profiliyle sınanır; gerçek yüz yok."""
import unittest

import numpy as np

from server.reconstruction import profile_anchors


def synthetic_profile():
    """Orta çizgide (x=0) mm cinsinden basit bir profil + yana kaçık gürültü noktaları; metre döner."""
    pts = {
        "nasion": (0, 0, 0),
        "pronasale": (0, -38, 24),
        "subnasale": (0, -56, 8),
    }
    extra = [
        (0, 5, 1), (0, 10, 3), (0, 12, 4), (0, 14, 3.5), (0, 20, 2),   # alın: en önde y=+12
        (0, -60, 9), (0, -64, 12), (0, -68, 10), (0, -74, 6),         # üst dudak: en önde y=-64
        (15, -64, 30),                                                 # orta çizgi dışı: seçilmemeli
    ]
    names = list(pts)
    V = np.array([pts[n] for n in names] + extra, dtype=np.float64) / 1000.0
    return V, {n: i for i, n in enumerate(names)}


class ProfileAnchorTests(unittest.TestCase):
    def test_picks_most_anterior_midline_points(self):
        V, anchors = synthetic_profile()
        out = profile_anchors(V, anchors)
        np.testing.assert_allclose(np.array(out["glabella"]) * 1000, [0, 12, 4], atol=1e-6)
        np.testing.assert_allclose(np.array(out["labrale_sup"]) * 1000, [0, -64, 12], atol=1e-6)

    def test_missing_contract_anchor_returns_nothing(self):
        V, anchors = synthetic_profile()
        anchors.pop("subnasale")
        self.assertEqual(profile_anchors(V, anchors), {})


if __name__ == "__main__":
    unittest.main()
