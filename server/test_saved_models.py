"""Model kaydetme/listeleme/açma/silme (yapay GLB baytı; gerçek yüz yok)."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from fastapi import HTTPException
from pydantic import ValidationError

import server.main as api


class SavedModelTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.models = Path(self._tmp.name)
        patcher = mock.patch.object(api, "MODELS_DIR", self.models)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def make_model(self, model_id, anchors=None):
        folder = self.models / model_id
        folder.mkdir()
        (folder / "model.glb").write_bytes(b"glTF-yapay")
        if anchors is not None:
            (folder / "result.json").write_text(json.dumps({"anchors": anchors}), encoding="utf-8")

    def test_save_list_open_delete(self):
        self.make_model("aaaaaaaaaaaa", {"pronasale": [0.0, 0.0, 0.1]})
        self.make_model("bbbbbbbbbbbb")   # kaydedilmemiş: listede görünmez
        self.assertEqual(api.list_models(), [])

        api.save_model("aaaaaaaaaaaa", api.SavedModel(label="Hasta 3", values={"dorsum_hump": -1.5}))
        listed = api.list_models()
        self.assertEqual([(m["id"], m["label"]) for m in listed], [("aaaaaaaaaaaa", "Hasta 3")])

        opened = api.open_model("aaaaaaaaaaaa")
        self.assertEqual(opened["model_url"], "/models/aaaaaaaaaaaa/model.glb")
        self.assertEqual(opened["anchors"], {"pronasale": [0.0, 0.0, 0.1]})
        self.assertEqual(opened["values"], {"dorsum_hump": -1.5})

        # Yeniden kaydetme üzerine yazar, ikinci kayıt oluşturmaz.
        api.save_model("aaaaaaaaaaaa", api.SavedModel(label="Hasta 3b", values={}))
        self.assertEqual([m["label"] for m in api.list_models()], ["Hasta 3b"])

        api.delete_model("aaaaaaaaaaaa")
        self.assertFalse((self.models / "aaaaaaaaaaaa").exists())
        self.assertEqual(api.list_models(), [])

    def test_rejects_bad_ids_and_missing_models(self):
        for bad in ("../../etc", "AAAAAAAAAAAA", "cccccccccccc"):
            with self.assertRaises(HTTPException) as ctx:
                api.open_model(bad)
            self.assertEqual(ctx.exception.status_code, 404)
            with self.assertRaises(HTTPException):
                api.delete_model(bad)

    def test_label_and_values_validated(self):
        with self.assertRaises(ValidationError):
            api.SavedModel(label="", values={})
        with self.assertRaises(ValidationError):
            api.SavedModel(label="x" * 61, values={})
        with self.assertRaises(ValidationError):
            api.SavedModel(label="Hasta", values={"a": float("nan")})


if __name__ == "__main__":
    unittest.main()
