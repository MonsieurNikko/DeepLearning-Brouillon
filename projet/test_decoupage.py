"""Vérifications du journal du test (voir projet/journal_test.md).

Trois questions, sans jamais mesurer un modèle sur le test : on ne lit que des noms d'images, des annotations
et les informations enregistrées dans les fichiers de poids.

1. Une image peut-elle être dans deux parties (entraînement, validation, test) ?
2. Le scénario rare garde-t-il 15 images de craquelures, les mêmes pour le classifieur et pour YOLO ?
3. D'où viennent les poids YOLO sauvegardés ?

À lancer depuis la racine du dépôt, avec NEU-DET dans donnees/NEU/ :

    uv run python -m unittest discover -s projet -p "test_decoupage.py" -v
"""
import unittest
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import torch

from commun import (CLASSE_RARE, CLASSES, GRAINE, N_RARE, N_TEST, N_VAL, SAUVEGARDES, decoupage_neu,
                    images_rares_gardees, jeux_neu, tp)
from detection import VARIANTES, YOLO_EPOQUES, YOLO_TAILLE

# NEU-DET a 300 images par type : il en reste 180 pour l'entraînement une fois le test et la validation retirés.
N_TRAIN = 300 - N_TEST - N_VAL
# Première lecture connue du test : le 10/12/2026, le pipeline a tourné de 13 h 16 à 13 h 22 (journal_test.md).
PREMIERE_LECTURE_TEST = datetime.fromisoformat("2026-12-10T13:16:00+01:00")


class TestDecoupage(unittest.TestCase):
    def test_chaque_image_dans_une_seule_partie(self):
        # Découpage vu par la détection : un dictionnaire {nom d'image : "train", "val" ou "test"}.
        parties = decoupage_neu()
        # Découpage vu par la classification : trois listes de chemins d'images.
        jeux = jeux_neu()
        tous_les_noms = []
        for partie in ("train", "val", "test"):
            chemins = jeux[partie][0]
            for chemin in chemins:
                # Le classifieur et le détecteur doivent ranger l'image dans la même partie. Sinon une image
                # d'entraînement de l'un pourrait servir au test de l'autre.
                self.assertEqual(parties[chemin.stem], partie, chemin.stem)
                tous_les_noms.append(chemin.stem)
        # Aucun nom n'apparaît deux fois, et aucune image du dictionnaire n'est oubliée.
        self.assertEqual(len(tous_les_noms), len(set(tous_les_noms)))
        self.assertEqual(set(tous_les_noms), set(parties))
        # Chaque type a 180 images d'entraînement, 20 de validation et 100 de test.
        for classe in CLASSES:
            compte = {"train": 0, "val": 0, "test": 0}
            for nom, partie in parties.items():
                if nom.startswith(classe):
                    compte[partie] += 1
            self.assertEqual(compte, {"train": N_TRAIN, "val": N_VAL, "test": N_TEST}, classe)

    def test_scenario_rare_15_images(self):
        gardees = set(images_rares_gardees())
        self.assertEqual(len(gardees), N_RARE)

        # Détection : dans l'entraînement du scénario rare, les seules craquelures sont les 15 gardées.
        complet = decoupage_neu()
        rare = decoupage_neu(rare=True)
        craquelures_yolo = set()
        for nom, partie in rare.items():
            if partie == "train" and nom.startswith(CLASSE_RARE):
                craquelures_yolo.add(nom)
        self.assertEqual(craquelures_yolo, gardees)
        # Tout le reste est inchangé : la validation et le test sont complets (sinon on ne pourrait plus mesurer
        # ce que vaut le système sur les craquelures) et les autres types gardent tout leur entraînement.
        for nom, partie in complet.items():
            if partie != "train" or not nom.startswith(CLASSE_RARE):
                self.assertEqual(rare.get(nom), partie, nom)

        # Classification : les mêmes 15 images, la même validation et le même test.
        jeux_complets = jeux_neu()
        jeux_rares = jeux_neu(rare=True)
        craquelures_classifieur = set()
        for chemin in jeux_rares["train"][0]:
            if chemin.stem.startswith(CLASSE_RARE):
                craquelures_classifieur.add(chemin.stem)
        self.assertEqual(craquelures_classifieur, gardees)
        self.assertEqual(len(jeux_rares["train"][0]), len(jeux_complets["train"][0]) - (N_TRAIN - N_RARE))
        self.assertEqual(jeux_rares["val"][0], jeux_complets["val"][0])
        self.assertEqual(jeux_rares["test"][0], jeux_complets["test"][0])

        # Les 15 images font partie du jeu à 30 images par type : les tailles de la courbe d'apprentissage
        # s'emboîtent, donc on compare bien les mêmes images avec plus ou moins de données.
        trente = set()
        for chemin in jeux_neu(n_par_classe=30)["train"][0]:
            trente.add(chemin.stem)
        self.assertTrue(gardees <= trente)

    def test_craquelures_absentes_des_autres_types(self):
        # Une image peut porter des défauts de plusieurs types. Si une image d'un autre type contenait une
        # craquelure annotée, YOLO verrait plus de 15 images de craquelures dans le scénario rare.
        for annotation in (tp.DONNEES / "NEU").rglob("*.xml"):
            if annotation.stem.startswith(CLASSE_RARE):
                continue
            for objet in ET.parse(annotation).getroot().iter("object"):
                self.assertNotEqual(objet.findtext("name"), CLASSE_RARE, annotation.name)


class TestOriginePoids(unittest.TestCase):
    def test_poids_yolo(self):
        for variante in VARIANTES:
            # Ultralytics enregistre dans le fichier de poids la date et les réglages de l'entraînement.
            poids = torch.load(SAUVEGARDES / f"neu_yolo_{variante}.pt", map_location="cpu", weights_only=False)
            reglages = poids["train_args"]
            # Entraîné sur le jeu de sa variante (le dossier porte son nom), avec les réglages écrits dans le code.
            self.assertEqual(Path(reglages["data"]).parent.name, f"neu-yolo-projet-{variante}")
            self.assertEqual(reglages["epochs"], YOLO_EPOQUES)
            self.assertEqual(reglages["imgsz"], YOLO_TAILLE)
            self.assertEqual(reglages["seed"], GRAINE)
            # Entraîné avant la première lecture connue du test : les poids n'ont pas été refaits après l'avoir vu.
            # Si cette ligne échoue, les poids ont été réentraînés : il faut mettre journal_test.md à jour.
            self.assertLess(datetime.fromisoformat(poids["date"]), PREMIERE_LECTURE_TEST, variante)


if __name__ == "__main__":
    unittest.main()
