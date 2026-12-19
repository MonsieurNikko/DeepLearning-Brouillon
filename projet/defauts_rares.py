"""Partie 2 — Défauts rares : que faire d'un type de défaut dont on n'a que 15 images ?

Prolonge l'étape 8 du TD 4 (piste A : retrouver les défauts similaires avec un foundation model), avec la même
exigence que la partie 1. La classe rare est `commun.CLASSE_RARE` (les craquelures, choisies avant toute
expérience) ; elle est réduite à 15 images dans l'ENTRAÎNEMENT seulement : validation et test gardent toutes
leurs images, sinon on ne pourrait plus mesurer ce que le système vaut sur ce défaut.

Pour chaque composant du système, on mesure :
- ce que vaut le système avec toutes les images (la cible) ;
- ce qu'il perd quand la classe rare n'a que 15 images (« sans solution ») ;
- ce que les solutions lui font regagner, choisies sur la validation puis mesurées une fois sur le test.

Solutions testées :
1. Type de défaut (classifieur) :
   - rééquilibrer les classes (chaque image rare pèse davantage dans l'apprentissage) ;
   - augmentation classique des 15 images rares (rotations d'un quart de tour, miroirs, contraste) ;
   - représentations de foundation models (DINOv2, auto-supervisé sur images ; CLIP, appris avec du texte),
     réputées robustes avec peu d'exemples.
   La référence sans deep learning (descripteurs de texture + SVM) reçoit les mêmes solutions classiques.
2. Recherche de défauts similaires (piste A du TD 4) : l'opérateur photographie un défaut, le système lui
   montre les 5 cas les plus proches de l'historique. Précision à 5, type par type.
3. Localisation (détecteur) : YOLO entraîné avec 15 images rares, avec et sans suréchantillonnage de ces images.
"""
from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageOps

import classification as clf
import detection as det
from commun import (CLASSE_RARE, CLASSES, COUTS_TOLES, N_RARE, RESULTATS, SAUVEGARDES, Chrono, ecrire_resultats,
                    images_rares_gardees, intervalle_wilson, jeux_neu, pourcent, tp)

K = CLASSES.index(CLASSE_RARE)
FICHIER_AUGMENTEES = SAUVEGARDES / "neu_embeddings_augmentees.npz"
REPRESENTATIONS = {           # nom -> description lisible
    "classique": "descripteurs de texture (référence sans deep learning)",
    "effnet_bas": "EfficientNet-B0, activations basses",
    "effnet": "EfficientNet-B0, dernière couche",
    "dino": "DINOv2 ViT-S/14 (foundation model, images seules)",
    "clip": "CLIP ViT-B/32 (foundation model, images et textes)",
}


# ==================================================================================================
# 1. Augmentation classique des images rares
# ==================================================================================================
def variantes(image: Image.Image) -> list[Image.Image]:
    """9 variantes d'une image : les 7 autres rotations/miroirs du carré, et deux variations de contraste.
    Une tôle tournée d'un quart de tour ou vue en miroir reste une tôle ; le contraste imite l'éclairage."""
    image = image.convert("L")
    sorties = []
    for miroir in (False, True):
        base = ImageOps.mirror(image) if miroir else image
        for quart in range(4):
            if miroir or quart:
                sorties.append(base.rotate(90 * quart))
    for gamma in (0.7, 1.4):
        sorties.append(Image.eval(image, lambda v, g=gamma: int(255 * (v / 255) ** g)))
    return [s.convert("RGB") for s in sorties]


_cache_augmentees: dict = {}


def x_augmentees(representation: str, combinaison=None, classe: str = CLASSE_RARE) -> np.ndarray:
    """Représentations des variantes des 15 images gardées de la classe rare (9 x 15 = 135 lignes), en cache."""
    cle = f"{classe}_{representation}"
    if not _cache_augmentees and FICHIER_AUGMENTEES.exists():
        donnees = np.load(FICHIER_AUGMENTEES)
        _cache_augmentees.update({k: donnees[k] for k in donnees.files})
    if cle not in _cache_augmentees:
        gardees = set(images_rares_gardees(classe))
        rares = sorted(p for p in tp._neu_images()[0] if p.stem in gardees)
        images = [v for p in rares for v in variantes(Image.open(p))]
        if representation == "classique":     # toutes les familles, la combinaison est choisie plus bas
            comps = [clf.composantes_classiques(im) for im in images]
            for famille in comps[0]:
                _cache_augmentees[f"{cle}_{famille}"] = np.stack([c[famille] for c in comps]).astype(np.float32)
            _cache_augmentees[cle] = np.zeros(0)
        else:
            _cache_augmentees[cle] = clf.calculer_embeddings(representation, images).astype(np.float32)
        np.savez_compressed(FICHIER_AUGMENTEES, **_cache_augmentees)
    if representation == "classique":
        return np.concatenate([_cache_augmentees[f"{cle}_{f}"] for f in combinaison], axis=1)
    return _cache_augmentees[cle]


# ==================================================================================================
# 2. Classifieur : pertes et solutions
# ==================================================================================================
def representer(representation: str, chemins, combinaison) -> np.ndarray:
    return clf.descripteurs_classiques(chemins, combinaison) if representation == "classique" \
        else clf.embeddings(representation, chemins)


def modele(representation: str, C: float, equilibre: bool):
    return clf.svm(C, equilibre) if representation == "classique" else clf.regression_logistique(C, equilibre)


def mesurer(pred, y, classe: str = CLASSE_RARE) -> dict:
    """Accuracy globale, rappel et précision de la classe rare."""
    k = CLASSES.index(classe)
    vrais_rares = y == k
    predits_rares = pred == k
    return {"acc": float(np.mean(pred == y)),
            "rappel_rare": float(np.mean(pred[vrais_rares] == k)),
            "precision_rare": float(np.mean(y[predits_rares] == k)) if predits_rares.any() else 0.0,
            "n_ok_rare": int((pred[vrais_rares] == k).sum()), "n_rare": int(vrais_rares.sum())}


def solutions_classifieur(choix_p1: dict, classe: str = CLASSE_RARE, representations=tuple(REPRESENTATIONS)) -> list[dict]:
    """Toutes les configurations (représentation, rééquilibrage, augmentation, C) mesurées sur la validation,
    entraînées sur le scénario où `classe` n'a que 15 images."""
    rare, val = jeux_neu(rare=True, classe_rare=classe), jeux_neu()["val"]
    comb = choix_p1["retenu_classique"]["combinaison"]
    k = CLASSES.index(classe)
    essais = []
    for rep in representations:
        Xtr, Xva = representer(rep, rare["train"][0], comb), representer(rep, val[0], comb)
        Xaug = x_augmentees(rep, comb, classe)
        grille_C = (1, 10, 100) if rep == "classique" else (0.01, 0.1, 1.0, 10.0)
        for equilibre in (False, True):
            for augmentation in (False, True):
                X = np.vstack([Xtr, Xaug]) if augmentation else Xtr
                y = np.concatenate([rare["train"][1], np.full(len(Xaug), k)]) if augmentation else rare["train"][1]
                for C in grille_C:
                    pred = modele(rep, C, equilibre).fit(X, y).predict(Xva)
                    essais.append({"representation": rep, "equilibre": equilibre, "augmentation": augmentation,
                                   "C": C, **mesurer(pred, val[1], classe)})
    return essais


def entrainer_et_predire(config: dict, jeu_train, chemins_eval, comb, classe: str = CLASSE_RARE) -> np.ndarray:
    if config.get("famille") == "fine-tuning":
        return clf.entrainer_classifieur(config, *jeu_train).predict(chemins_eval)
    rep = config["representation"]
    X, y = representer(rep, jeu_train[0], comb), jeu_train[1]
    if config["augmentation"]:
        Xaug = x_augmentees(rep, comb, classe)
        X, y = np.vstack([X, Xaug]), np.concatenate([y, np.full(len(Xaug), CLASSES.index(classe))])
    return modele(rep, config["C"], config["equilibre"]).fit(X, y).predict(representer(rep, chemins_eval, comb))


def nom_config(c: dict) -> str:
    if c.get("famille") == "fine-tuning":
        return c["nom"]
    morceaux = [REPRESENTATIONS[c["representation"]]]
    if c["equilibre"]:
        morceaux.append("classes rééquilibrées")
    if c["augmentation"]:
        morceaux.append("augmentation des images rares")
    return ", ".join(morceaux) + f" (C = {c['C']})"


# ==================================================================================================
# 3. Recherche de défauts similaires (piste A du TD 4)
# ==================================================================================================
def precision_a_5(X_hist, y_hist, X_req, y_req, k: int = 5) -> np.ndarray:
    """Précision à k de chaque requête : part des k plus proches voisins (cosinus, après standardisation apprise
    sur l'historique) qui ont le même type de défaut."""
    from sklearn.preprocessing import StandardScaler

    s = StandardScaler().fit(X_hist)
    h, r = s.transform(X_hist), s.transform(X_req)
    h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-8
    r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-8
    voisins = np.argsort(-(r @ h.T), axis=1)[:, :k]
    return (y_hist[voisins] == y_req[:, None]).mean(1)


def recherche(partie: str, comb) -> list[dict]:
    """Précision à 5 par type, historique = entraînement complet ou rare, requêtes = validation ou test."""
    jeux, rare = jeux_neu(), jeux_neu(rare=True)
    req, y_req = jeux[partie]
    lignes = []
    for rep, nom in REPRESENTATIONS.items():
        ligne = {"représentation": nom}
        for scenario, (hist, y_hist) in (("complet", jeux["train"]), ("rare", rare["train"])):
            p = precision_a_5(representer(rep, hist, comb), y_hist, representer(rep, req, comb), y_req)
            ligne[f"P@5 moyenne ({scenario})"] = round(float(p.mean()), 3)
            ligne[f"P@5 {CLASSE_RARE} ({scenario})"] = round(float(p[y_req == K].mean()), 3)
        lignes.append(ligne)
    return lignes


def sensibilite(choix_p1: dict, base_classique: dict, base_deep: dict, comb, cible_deep) -> list[dict]:
    """Et si un AUTRE type était le défaut rare ? Chaque type est réduit à son tour à 15 images d'entraînement.
    Pour la référence et pour le deep de la partie 1 : rappel de ce type sur le test avec 180 images, avec 15
    images sans solution, et avec 15 images et la solution choisie SUR LA VALIDATION pour ce type (même grille et
    même critère que pour la classe rare principale). Dit à l'usine quels défauts deviendraient difficiles s'ils
    étaient rares, et ce que les solutions récupèrent quand il y a quelque chose à récupérer."""
    te, yte = jeux_neu()["test"]
    # La grille de solutions deep porte sur les représentations gelées.
    representations = ("classique", base_deep["representation"]) if "representation" in base_deep else tuple(REPRESENTATIONS)
    pred_cible = cible_deep.predict(te)
    cle = lambda e: (e["acc"], e["rappel_rare"], -e["augmentation"], -e["equilibre"])
    lignes = []
    for k, classe in enumerate(CLASSES):
        complet, rare = jeux_neu()["train"], jeux_neu(rare=True, classe_rare=classe)["train"]
        essais = solutions_classifieur(choix_p1, classe, representations)
        ligne = {"type rendu rare": classe}
        for nom, base in (("référence", base_classique), ("deep", base_deep)):
            meilleure = max((e for e in essais if (e["representation"] == "classique") == (nom == "référence")), key=cle)
            for scenario, config, jeu in (("180 images", base, complet), ("15, sans solution", base, rare),
                                          ("15, avec solution", meilleure, rare)):
                pred = pred_cible if nom == "deep" and scenario == "180 images" else entrainer_et_predire(config, jeu, te, comb, classe)
                ligne[f"{nom} : {scenario}"] = f"{int((pred[yte == k] == k).sum())}/{int((yte == k).sum())}"
            ligne[f"{nom} : solution choisie (val)"] = nom_config(meilleure)
        lignes.append(ligne)
    return lignes


# ==================================================================================================
# 4. Pipeline
# ==================================================================================================
def lancer(reentrainer: bool = False, test: bool = False) -> dict:
    print(f"\n=== Partie 2 : défauts rares ({CLASSE_RARE} réduit à {N_RARE} images d'entraînement) ===")
    choix_p1 = json.loads((RESULTATS / "classification.json").read_text(encoding="utf-8"))
    choix_det = json.loads((RESULTATS / "detection.json").read_text(encoding="utf-8"))
    comb = choix_p1["retenu_classique"]["combinaison"]
    jeux, rare = jeux_neu(), jeux_neu(rare=True)
    va, yva = jeux["val"]

    # Les deux configurations retenues en partie 1, telles quelles (même C, sans aucune solution)
    base_classique = {"representation": "classique", "equilibre": False, "augmentation": False,
                      "C": choix_p1["retenu_classique"]["C"]}
    d = choix_p1["retenu_deep"]
    rare_finetune = None
    if d["famille"] == "fine-tuning":
        # On reprend les réglages retenus et on réduit seulement la classe rare dans l'entraînement.
        base_deep = d
        with Chrono("fine-tuning (entraînement du scénario rare)"):
            rare_finetune = clf.entrainer_classifieur(d, *rare["train"])
    else:
        base_deep = {"representation": d["extracteur"], "equilibre": False, "augmentation": False, "C": d["C"]}

    # ---- Classifieur : solutions, sur la validation ----------------------------------------------------------
    with Chrono("classifieur : solutions (validation)"):
        essais = solutions_classifieur(choix_p1)
    # Critère : accuracy de validation (classes équilibrées en validation : c'est le rappel moyen par type),
    # puis rappel de la classe rare, puis la solution la plus simple (sans augmentation, sans rééquilibrage).
    cle = lambda e: (e["acc"], e["rappel_rare"], -e["augmentation"], -e["equilibre"])
    meilleure_classique = max((e for e in essais if e["representation"] == "classique"), key=cle)
    meilleure_deep = max((e for e in essais if e["representation"] != "classique"), key=cle)
    trouver = lambda c: next(e for e in essais if all(e[k] == c[k] for k in ("representation", "equilibre", "augmentation", "C")))
    lignes_val = []
    for nom, c in (("Référence classique, sans solution", base_classique),
                   ("Référence classique, meilleure solution", meilleure_classique),
                   ("Deep (partie 1), sans solution", base_deep),
                   ("Deep, meilleure solution", meilleure_deep)):
        if c is base_deep and rare_finetune is not None:
            e = mesurer(rare_finetune.predict(va), yva)
        else:
            e = trouver(c)
        lignes_val.append({"système": nom, "configuration": nom_config(c), "accuracy (val)": pourcent(e["acc"]),
                           f"rappel {CLASSE_RARE} (val)": f"{e['n_ok_rare']}/{e['n_rare']}",
                           f"précision {CLASSE_RARE} (val)": pourcent(e["precision_rare"])})
    # Effet de chaque solution, représentation par représentation (meilleur C pour chaque ligne)
    lignes_effets = []
    for rep in REPRESENTATIONS:
        for equilibre in (False, True):
            for augmentation in (False, True):
                e = max((x for x in essais if x["representation"] == rep and x["equilibre"] == equilibre
                         and x["augmentation"] == augmentation), key=cle)
                lignes_effets.append({"représentation": REPRESENTATIONS[rep], "rééquilibrage": "oui" if equilibre else "non",
                                      "augmentation": "oui" if augmentation else "non", "C": e["C"],
                                      "accuracy (val)": pourcent(e["acc"]),
                                      f"rappel {CLASSE_RARE} (val)": f"{e['n_ok_rare']}/{e['n_rare']}"})

    # ---- Recherche de défauts similaires, sur la validation --------------------------------------------------
    with Chrono("recherche de défauts similaires (validation)"):
        lignes_recherche_val = recherche("val", comb)

    # ---- Détecteur : YOLO rare, avec ou sans suréchantillonnage, sur la validation -------------------------
    detecteurs = {}
    with Chrono("détecteurs (validation)"):
        images_val, verites_val = det.images_et_verites("complet", "val")
        rares_val = np.array([tp._classe_neu(p) == CLASSE_RARE for p in images_val])
        for variante in det.VARIANTES:
            if variante == "complet":
                poids = SAUVEGARDES / choix_det.get("fichier_poids_yolo", "neu_yolo_complet.pt")
            else:
                poids = det.entrainer_yolo(variante, reentrainer)
            pred = det.predire(poids, images_val)
            if variante == "complet":
                # La référence complète garde le seuil choisi par detection.py.
                seuil = choix_det["seuil_yolo"]
                choix = det.bilan_localisation(pred, verites_val, seuil) | {"seuil": seuil}
            else:
                choix = det.choisir_seuil(pred, verites_val)
            # Le type d'une tôle rare selon le détecteur SEUL (classe de sa boîte la plus sûre) : c'est là que la
            # rareté devrait coûter, car la localisation, elle, ne dépend pas du type.
            types = np.array([det.type_par_detecteur(x, choix["seuil"]) for x in pred])
            detecteurs[variante] = {"poids": poids, "seuil": choix["seuil"], "val": choix,
                                    "type_rare_val": float(np.mean(types[rares_val] == K)),
                                    "ap_rare_val": det.map_par_classe(poids, "complet", "val")["par_classe"].get(CLASSE_RARE)}
    lignes_det_val = [{"détecteur": f"YOLO {v}", "seuil (val)": f"{x['seuil']:.2f}",
                       f"rappel de localisation {CLASSE_RARE} (val)": pourcent(x["val"]["rappel_par_classe"][K]),
                       f"AP@0,5 {CLASSE_RARE} (val, type compris)": round(x["ap_rare_val"], 3),
                       f"type juste par le détecteur seul, tôles {CLASSE_RARE} (val)": pourcent(x["type_rare_val"]),
                       "rappel tous types (val)": pourcent(x["val"]["rappel"]),
                       # Les deux erreurs qui font le coût : elles expliquent pourquoi deux détecteurs au rappel
                       # proche ne coûtent pas pareil.
                       "défauts manqués (val)": x["val"]["fn"], "fausses alertes (val)": x["val"]["fp"],
                       "coût par tôle (val)": f"{x['val']['cout_par_tole']:.0f} €"} for v, x in detecteurs.items()]

    # ---- Référence sans deep learning (écart au fond local), sur la validation ----------------------------
    # La référence n'apprend rien : n'avoir que 15 craquelures à l'entraînement ne change rien pour elle. On
    # reprend donc ses réglages choisis en partie 1 (detection.py) et on la mesure sur les mêmes images de
    # validation que les YOLO. L'étoile passe les quatre réglages (flou, seuil, fermeture, aire) à la fonction.
    pred_ref = []
    for chemin in images_val:
        pred_ref.append(det.baseline_fond_local(chemin, *choix_det["reglage_baseline"]))
    # Même appariement IoU et mêmes coûts que pour YOLO. Seuil 0.0 : la référence ne donne pas de confiance,
    # donc on garde toutes ses boîtes (comme dans detection.py).
    bilan_ref = det.bilan_localisation(pred_ref, verites_val, 0.0)
    # La référence ne donne ni confiance ni type : trois colonnes n'ont pas de valeur pour elle.
    lignes_det_val.insert(0, {"détecteur": "Référence : écart au fond local", "seuil (val)": "sans objet",
                              f"rappel de localisation {CLASSE_RARE} (val)": pourcent(bilan_ref["rappel_par_classe"][K]),
                              f"AP@0,5 {CLASSE_RARE} (val, type compris)": "sans objet",
                              f"type juste par le détecteur seul, tôles {CLASSE_RARE} (val)": "sans objet",
                              "rappel tous types (val)": pourcent(bilan_ref["rappel"]),
                              "défauts manqués (val)": bilan_ref["fn"], "fausses alertes (val)": bilan_ref["fp"],
                              "coût par tôle (val)": f"{bilan_ref['cout_par_tole']:.0f} €"})

    variante_retenue = min(("rare", "rare_sur"), key=lambda v: (detecteurs[v]["val"]["cout_par_tole"], v != "rare"))

    sections = {
        "Scénario": f"- Classe rare : {CLASSE_RARE}, réduite à {N_RARE} images d'entraînement (sur 180) ; "
                    f"validation : {int((yva == K).sum())} images.\n"
                    f"- Images rares gardées : {', '.join(images_rares_gardees())}",
        "Validation : classifieur, avant et après solutions (scénario rare)": lignes_val,
        "Validation : effet de chaque solution": lignes_effets,
        "Validation : recherche de défauts similaires (précision à 5)": lignes_recherche_val,
        "Validation : détecteurs": lignes_det_val
            + [{"détecteur": f"retenu pour le scénario rare : YOLO {variante_retenue}"}],
    }
    resultat = {"meilleure_classique": meilleure_classique, "meilleure_deep": meilleure_deep,
                "detecteur_rare": variante_retenue, "essais": essais, "seuils_yolo": {}}
    for variante, mesures in detecteurs.items():
        resultat["seuils_yolo"][variante] = mesures["seuil"]

    # ---- Mesure UNIQUE sur le test --------------------------------------------------------------------------
    if test:
        te, yte = jeux["test"]
        cible_deep = clf.classifieur_retenu()
        lignes_test = []
        for nom, config, jeu in (("Deep, toutes les images (cible)", base_deep, jeux["train"]),
                                 ("Référence classique, 15 images rares, sans solution", base_classique, rare["train"]),
                                 ("Référence classique, 15 images rares, meilleure solution", meilleure_classique, rare["train"]),
                                 ("Deep, 15 images rares, sans solution", base_deep, rare["train"]),
                                 ("Deep, 15 images rares, meilleure solution", meilleure_deep, rare["train"])):
            if jeu is jeux["train"]:
                pred = cible_deep.predict(te)
            elif config is base_deep and rare_finetune is not None:
                pred = rare_finetune.predict(te)
            else:
                pred = entrainer_et_predire(config, jeu, te, comb)
            m = mesurer(pred, yte)
            lignes_test.append({"système": nom, "accuracy (test)": pourcent(m["acc"]),
                                f"rappel {CLASSE_RARE} (test)": f"{m['n_ok_rare']}/{m['n_rare']} "
                                f"({pourcent(m['rappel_rare'], intervalle_wilson(m['n_ok_rare'], m['n_rare']))})",
                                f"précision {CLASSE_RARE} (test)": pourcent(m["precision_rare"])})
            resultat.setdefault("test", {})[nom] = m
        images_test, verites_test = det.images_et_verites("complet", "test")
        rares_test = np.array([tp._classe_neu(p) == CLASSE_RARE for p in images_test])
        lignes_det_test = []
        for v in ("complet", "rare", variante_retenue):
            pred = det.predire(detecteurs[v]["poids"], images_test)
            b = det.bilan_localisation(pred, verites_test, detecteurs[v]["seuil"])
            b_rare = det.bilan_localisation([p for p, r in zip(pred, rares_test) if r],
                                            [t for t, r in zip(verites_test, rares_test) if r], detecteurs[v]["seuil"])
            types = np.array([det.type_par_detecteur(x, detecteurs[v]["seuil"]) for x in pred])
            ap_rare = det.map_par_classe(detecteurs[v]["poids"], "complet", "test")["par_classe"].get(CLASSE_RARE)
            lignes_det_test.append({"détecteur": f"YOLO {v}" + (" (retenu)" if v == variante_retenue and v != "rare" else ""),
                                    f"rappel de localisation {CLASSE_RARE} (test)": pourcent(b["rappel_par_classe"][K]),
                                    f"AP@0,5 {CLASSE_RARE} (test)": round(ap_rare, 3),
                                    f"type juste par le détecteur seul, tôles {CLASSE_RARE}": pourcent(float(np.mean(types[rares_test] == K))),
                                    f"tôles {CLASSE_RARE} sans alerte": f"{b_rare['toles_ratees']}/{b_rare['n_toles']}",
                                    f"coût par tôle {CLASSE_RARE}": f"{b_rare['cout_par_tole']:.0f} €",
                                    "coût par tôle, tous types": f"{b['cout_par_tole']:.0f} €"})
            resultat["test"][f"yolo_{v}"] = {"tous": b, "rares": b_rare}
            if v == variante_retenue:
                break
        sections["Test (mesuré une seule fois) : type de défaut"] = lignes_test
        sections["Test : localisation"] = lignes_det_test
        sections["Test : recherche de défauts similaires (précision à 5)"] = recherche("test", comb)
        sections["Test : sensibilité, si chacun des types était le défaut rare (rappel de ce type)"] = \
            sensibilite(choix_p1, base_classique, base_deep, comb, cible_deep)
    ecrire_resultats("defauts_rares", sections, donnees=resultat)
    print(f"   Résultats : {RESULTATS / 'defauts_rares.md'}")
    return resultat


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="mesurer aussi le test final")
    lancer(test=parser.parse_args().test)
