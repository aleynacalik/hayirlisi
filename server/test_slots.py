"""Yuva yeniden dağıtımı (K1-01): yalnız yaw sayılarıyla, fotoğraf yok.
Kullanım: python -m unittest server.test_slots"""
import unittest

from server.reconstruction import assign_slots


class AssignSlotsTests(unittest.TestCase):
    def test_correct_upload_unchanged(self):
        m = assign_slots({"front": -3.6, "right45": 47.8, "left45": -36.3})
        self.assertEqual(m, {"front": "front", "right45": "right45", "left45": "left45"})

    def test_sides_swapped(self):
        m = assign_slots({"front": -3.6, "right45": -36.3, "left45": 47.8})
        self.assertEqual(m, {"front": "front", "right45": "left45", "left45": "right45"})

    def test_side_photo_in_front_slot(self):
        m = assign_slots({"front": 44.0, "right45": 2.0, "left45": -40.0})
        self.assertEqual(m, {"right45": "front", "front": "right45", "left45": "left45"})

    def test_both_sides_same_direction_keep_unique_slots(self):
        m = assign_slots({"front": 1.0, "right45": 30.0, "left45": 45.0})
        self.assertEqual(m["front"], "front")
        self.assertEqual(m["left45"], "right45")      # daha çok dönmüş olan kendi yanını alır
        self.assertEqual(m["right45"], "left45")
        self.assertEqual(len(set(m.values())), 3)

    def test_missing_side_and_profiles_ignored(self):
        m = assign_slots({"front": 40.0, "left45": 0.5, "right90": 85.0})
        self.assertEqual(m, {"left45": "front", "front": "right45"})


if __name__ == "__main__":
    unittest.main()
