"""Vérifie que la conversion YOLO de validation laisse le test fermé."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

import detection


class TestPreparationYolo(unittest.TestCase):
    def test_validation_ignore_les_fichiers_du_test(self):
        with TemporaryDirectory() as dossier:
            racine = Path(dossier)
            source = racine / "NEU"
            source.mkdir()
            Image.new("RGB", (8, 8)).save(source / "crazing_val.jpg")
            (source / "crazing_val.xml").write_text(
                "<annotation><size><width>8</width><height>8</height></size></annotation>",
                encoding="utf-8",
            )
            # Un XML invalide ferait échouer le convertisseur s'il ouvrait le test.
            (source / "crazing_test.xml").write_text("XML invalide", encoding="utf-8")
            (source / "crazing_test.jpg").touch()
            parties = {"crazing_val": "val", "crazing_test": "test"}
            with patch.object(detection.tp, "DONNEES", racine), patch.object(
                detection, "decoupage_neu", return_value=parties
            ):
                config = detection.preparer_jeu_yolo("complet")
            self.assertTrue(config.is_file())
            self.assertTrue((config.parent / "images/val/crazing_val.jpg").is_file())
            self.assertFalse((config.parent / "images/test").exists())
