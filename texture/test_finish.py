import unittest
from unittest.mock import patch

import numpy as np

from texture.project import TexelMap, _finish_atlas, _match_overlap, blend_textures


class TextureTests(unittest.TestCase):
    def test_overlap_color_balance(self):
        ramp = np.arange(64, dtype=np.uint8)[None, :, None]
        front = np.tile(ramp + np.array([95, 71, 60], np.uint8), (32, 1, 1))
        side = front + 22
        overlap = np.ones(front.shape[:2], bool)
        result = _match_overlap(side, front, overlap)
        self.assertLess(np.abs(result.astype(float) - front).mean(), 2)
        np.testing.assert_array_equal(_match_overlap(side, front, ~overlap), side)

    def test_front_priority_and_missing_front_sample(self):
        # Üç teksel: merkez, yanak, ön fotoğrafta kapalı merkez.
        ids = np.array([[0, 1, 0]])
        atlas = TexelMap(ids, np.full((1, 3, 3), 1 / 3))
        verts = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1],
                          [1, 0, 0], [1, 1, 0], [1, 0, 1]], np.float32)
        faces = np.arange(6).reshape(2, 3)
        def samples(*args, mask, **kwargs):
            x = np.flatnonzero(mask)
            yield np.zeros(len(x), int), x, args[4][0, x], np.ones(len(x))
        views = ("side", "front")
        cams = [dict(view=v, R=np.eye(3), s=1, t=[0, 0]) for v in views]
        images = {k: np.full((1, 3, 3), val, np.uint8) for k, val in zip(views, [70, 170])}
        masks = {"side": [1, 1, 1], "front": [1, 1, 0]}
        with patch("texture.project._visible_samples", samples):
            tex, seen = blend_textures(verts, faces, atlas, cams, images, masks)
        self.assertTrue(seen.all())
        self.assertEqual(tex[0, 0, 0], 170)
        self.assertTrue(70 < tex[0, 1, 0] < 170)
        self.assertEqual(tex[0, 2, 0], 70)

    def test_hole_and_padding_stay_with_their_island(self):
        surface = np.zeros((42, 60), bool)
        surface[8:34, 5:25] = surface[8:34, 31:51] = True
        seen = surface.copy()
        seen[18:20, 14:16] = False
        tex = np.full((42, 60, 3), 110, np.uint8)
        tex[seen & (np.indices(seen.shape)[1] < 27)] = [190, 50, 40]
        tex[seen & (np.indices(seen.shape)[1] > 27)] = [35, 60, 210]
        _finish_atlas(tex, seen, surface)
        np.testing.assert_allclose(tex[19, 14], [190, 50, 40], atol=3)
        np.testing.assert_array_equal(tex[19, 25], [190, 50, 40])
        np.testing.assert_array_equal(tex[19, 30], [35, 60, 210])
