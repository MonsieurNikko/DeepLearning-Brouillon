"""Robustesse du système d'inspection à des conditions dégradées (facultatif dans le sujet).

Une caméra de ligne ne voit pas toujours aussi bien que les photos de NEU-DET : mise au point qui dérive,
éclairage qui baisse ou sature, capteur bruité. On applique ces dégradations aux images de TEST et on mesure le
système FIGÉ (mêmes modèles, mêmes seuils, choisis sur la validation) : aucune décision n'est prise ici, c'est
une mesure des limites. Les références sans deep learning sont mesurées de la même façon.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
from PIL import Image, ImageFilter

import classification as clf
import detection as det
from commun import GRAINE, RESULTATS, Chrono, ecrire_resultats, jeux_neu, pourcent, tp

DEGRADATIONS = {
    "aucune": lambda im, rng: im,
    "flou (mise au point, σ = 1,5 px)": lambda im, rng: im.filter(ImageFilter.GaussianBlur(1.5)),
    "sous-éclairage (x 0,6)": lambda im, rng: Image.eval(im, lambda v: int(v * 0.6)),
    "sur-éclairage (x 1,4, saturé)": lambda im, rng: Image.eval(im, lambda v: min(255, int(v * 1.4))),
    "bruit du capteur (σ = 12 niveaux)": lambda im, rng: Image.fromarray(np.clip(
        np.asarray(im, np.float32) + rng.normal(0, 12, np.asarray(im).shape), 0, 255).astype(np.uint8)),
}


def lancer() -> dict:
    print("\n=== Robustesse : système figé, images de test dégradées ===")
    choix_clf = json.loads((RESULTATS / "classification.json").read_text())
    choix_det = json.loads((RESULTATS / "detection.json").read_text())
    jeux = jeux_neu()
    (tr, ytr), (te, yte) = jeux["train"], jeux["test"]
    deep = choix_clf["retenu_deep"]
    comb = choix_clf["retenu_classique"]["combinaison"]
    # Les deux classifieurs de la partie 1, entraînés sur les images intactes (comme en service)
    m_deep = clf.regression_logistique(deep["C"]).fit(clf.embeddings(deep["extracteur"], tr), ytr)
    m_classique = clf.svm(choix_clf["retenu_classique"]["C"]).fit(clf.descripteurs_classiques(tr, comb), ytr)
    images_test, verites_test = det.images_et_verites("complet", "test")
    poids = det.entrainer_yolo("complet")
    dossier = tp.SORTIES / "robustesse"
    lignes = []
    with Chrono("mesures sur images dégradées"):
        for k, (nom, degrader) in enumerate(DEGRADATIONS.items()):
            rng = np.random.default_rng(GRAINE + k)
            # Classification
            images = [degrader(Image.open(p).convert("L"), rng).convert("RGB") for p in te]
            pred_deep = m_deep.predict(clf.calculer_embeddings(deep["extracteur"], images))
            X_c = np.stack([np.concatenate([clf.composantes_classiques(im)[c] for c in comb]) for im in images])
            pred_c = m_classique.predict(X_c)
            # Détection : les images dégradées sont écrites sur disque pour YOLO (sorties/, non versionné)
            sous = dossier / f"d{k}"
            shutil.rmtree(sous, ignore_errors=True)
            sous.mkdir(parents=True)
            chemins = []
            for p in images_test:
                chemin = sous / f"{p.stem}.png"      # PNG : sans perte (un JPEG recompressé fausserait la ligne « aucune »)
                degrader(Image.open(p).convert("L"), rng).save(chemin)
                chemins.append(chemin)
            b_yolo = det.bilan_localisation(det.predire(poids, chemins), verites_test, choix_det["seuil_yolo"])
            b_base = det.bilan_localisation([det.baseline_fond_local(c, *choix_det["reglage_baseline"]) for c in chemins],
                                            verites_test, 0.0)
            lignes.append({"dégradation": nom,
                           "type : deep": pourcent(float(np.mean(pred_deep == yte))),
                           "type : référence": pourcent(float(np.mean(pred_c == yte))),
                           "localisation YOLO : rappel": pourcent(b_yolo["rappel"]),
                           "YOLO : tôles sans alerte": f"{b_yolo['toles_ratees']}/{b_yolo['n_toles']}",
                           "YOLO : coût par tôle": f"{b_yolo['cout_par_tole']:.0f} €",
                           "référence : rappel": pourcent(b_base["rappel"]),
                           "référence : coût par tôle": f"{b_base['cout_par_tole']:.0f} €"})
    ecrire_resultats("robustesse", {
        "Principe": __doc__.strip().split("\n\n")[1],
        "Test : système figé sur images dégradées": lignes})
    print(f"   Résultats : {RESULTATS / 'robustesse.md'}")
    return {"lignes": lignes}


if __name__ == "__main__":
    lancer()
