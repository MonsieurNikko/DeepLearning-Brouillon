"""Partie 1 (suite) — Localiser les défauts sur la tôle, et assembler le système d'inspection (NEU-DET).

Prolonge l'étape 11 du TD 2. Démarche :

1. Détecteur : YOLOv8n pré-entraîné sur COCO, fine-tuné sur l'entraînement du découpage commun (60 époques,
   256 px, sur CPU). Le meilleur point de l'entraînement est choisi par Ultralytics sur la VALIDATION.
2. Référence sans deep learning : seuiller l'écart de chaque pixel au fond local de la tôle (l'image très
   floutée), comme au TD 2, avec une grille de réglages plus large (flou, seuil, fermeture, aire minimale),
   choisie sur la validation.
3. Même mesure pour les deux : une boîte est juste si son IoU avec un défaut annoté atteint 0,3, quel que soit
   le type (la référence ne sait pas le nommer). Critère assoupli car les contours des défauts sont flous ; fixé à
   l'avance.
4. Seuil de confiance : celui qui minimise, sur la validation, le coût par tôle tiré de `commun.COUTS_TOLES`
   (tôle sans aucune alerte, zone défectueuse non encadrée, zone signalée pour rien).
5. Le système complet : trois candidats, la référence classique (fond local + classifieur classique), YOLO seul
   (le type est la classe de sa boîte la plus sûre) et l'hybride (YOLO + classifieur de la partie 1). On retient
   le moins cher sur la validation, au coût de bout en bout (localisation + mauvais type).
6. Test mesuré une seule fois, avec les réglages figés : coût par tôle, et résultats type par type.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from commun import (CLASSE_RARE, CLASSES, COUTS_TOLES, GRAINE, RESULTATS, SAUVEGARDES, Chrono, decoupage_neu,
                    ecrire_resultats, images_rares_gardees, intervalle_wilson, jeux_neu, pourcent, tp)

YOLO_EPOQUES, YOLO_TAILLE = 60, 256
SEUIL_IOU = 0.3
SURECHANTILLONNAGE = 8        # variante « rare_sur » : chaque image rare est vue 8 fois par époque
VARIANTES = ("complet", "rare", "rare_sur")


# ==================================================================================================
# 1. Jeux de données YOLO et entraînement
# ==================================================================================================
def preparer_jeu_yolo(variante: str, test: bool = False):
    """Convertit NEU-DET au format YOLO selon le découpage commun.

    - "complet"  : tout l'entraînement ;
    - "rare"     : la classe rare réduite à 15 images d'entraînement (validation et test intacts) ;
    - "rare_sur" : comme "rare", mais les 15 images rares sont recopiées SURECHANTILLONNAGE fois, pour qu'elles
                   pèsent davantage dans l'entraînement (une des solutions testées dans `defauts_rares.py`).
    """
    suffixe = "" if test else "-validation"
    cible = tp.DONNEES / f"neu-yolo-projet-{variante}{suffixe}"
    config = cible / "config.yaml"
    if config.exists():
        return config
    parties = decoupage_neu(rare=variante != "complet")
    source = tp.DONNEES / "NEU"
    # Le convertisseur du TD 2 ouvre tous les XML qu'il reçoit. On filtre les fichiers avant l'appel.
    with TemporaryDirectory(dir=tp.DONNEES) as dossier:
        entree = Path(dossier) / "source"
        entree.mkdir()
        sortie = entree.with_name("yolo")
        for p in source.rglob("*"):
            partie = parties.get(p.stem)
            if partie is None or (partie == "test" and not test):
                continue
            if p.suffix.lower() not in {".xml", ".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            # Les sous-dossiers conservent les éventuels doublons comme dans l'archive.
            destination = entree / p.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, destination)
        tp.voc_vers_yolo(entree, sortie, CLASSES, parties=parties)
        if variante == "rare_sur":
            for nom in images_rares_gardees():
                image = next((sortie / "images" / "train").glob(f"{nom}.*"))
                label = sortie / "labels" / "train" / f"{nom}.txt"
                for k in range(1, SURECHANTILLONNAGE):
                    shutil.copy(image, image.with_name(f"{nom}_copie{k}{image.suffix}"))
                    shutil.copy(label, label.with_name(f"{nom}_copie{k}.txt"))
        tp._ecrire_config_yolo(sortie / "config.yaml", cible, CLASSES)
        # Un dossier cible incomplet (lancement interrompu) bloquerait le renommage : on le supprime d'abord.
        shutil.rmtree(cible, ignore_errors=True)
        sortie.rename(cible)
    return config


def entrainer_yolo(variante: str, reentrainer: bool = False):
    """Fine-tune YOLOv8n sur une variante du jeu et sauvegarde le meilleur point (choisi sur la validation)."""
    sauvegarde = SAUVEGARDES / f"neu_yolo_{variante}.pt"
    if sauvegarde.exists() and not reentrainer:
        return sauvegarde
    config = preparer_jeu_yolo(variante)
    modele = tp.charger_yolo("yolov8n.pt")
    debut = time.perf_counter()
    # Sur CPU (plus rapide que l'accélération MPS du Mac pour ce petit réseau, et identique à une machine de
    # l'école). flipud : une tôle retournée reste une tôle ; les autres augmentations sont celles d'Ultralytics.
    modele.train(data=str(config), epochs=YOLO_EPOQUES, imgsz=YOLO_TAILLE, batch=16, workers=0, device="cpu",
                 plots=False, amp=False, seed=GRAINE, deterministic=True, flipud=0.5, verbose=False,
                 project=str(tp.SORTIES / "yolo_projet"), name=variante, exist_ok=True)
    duree = time.perf_counter() - debut
    shutil.copy(tp.SORTIES / "yolo_projet" / variante / "weights" / "best.pt", sauvegarde)
    (SAUVEGARDES / f"neu_yolo_{variante}.json").write_text(json.dumps(
        {"epoques": YOLO_EPOQUES, "taille": YOLO_TAILLE, "duree_s": round(duree), "materiel": "CPU"}, indent=2))
    return sauvegarde


# ==================================================================================================
# 2. Mesure commune : appariement des boîtes à IoU >= 0,3, sans tenir compte du type
# ==================================================================================================
def iou(a, b) -> float:
    """IoU entre deux boîtes [x1, y1, x2, y2] (fonction du TD 2, avec une garde contre une union nulle)."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def apparier(boites, scores, verites, seuil_iou: float = SEUIL_IOU):
    """Appariement glouton du TD 2 : les boîtes, de la plus sûre à la moins sûre, prennent chacune le défaut
    annoté libre de plus forte IoU, si elle atteint le seuil. Renvoie (vrai positif par boîte, défaut trouvé)."""
    ordre = np.argsort(-np.asarray(scores)) if len(scores) else []
    trouve = np.zeros(len(verites), bool)
    juste = np.zeros(len(boites), bool)
    for i in ordre:
        meilleure, j_best = -1.0, -1
        for j, v in enumerate(verites):
            if not trouve[j]:
                x = iou(boites[i], v)
                if x > meilleure:
                    meilleure, j_best = x, j
        if j_best >= 0 and meilleure >= seuil_iou:
            juste[i], trouve[j_best] = True, True
    return juste, trouve


def bilan_localisation(predictions: list, verites: list, seuil: float) -> dict:
    """Bilan sur une liste d'images au seuil de confiance donné.

    predictions[i] = (boîtes (n, 4), scores (n,), classes (n,)) ; verites[i] = (boîtes (m, 4), classes (m,)).
    Coût par tôle (COUTS_TOLES) : tôle sans aucune alerte ; zone défectueuse non encadrée sur une tôle signalée ;
    zone signalée sans défaut."""
    c = COUTS_TOLES
    n_vp = n_fp = n_fn = toles_ratees = 0
    trouves_par_classe = np.zeros(len(CLASSES))
    total_par_classe = np.zeros(len(CLASSES))
    cout = 0.0
    for (b, s, _), (vb, vc) in zip(predictions, verites):
        garde = s >= seuil
        juste, trouve = apparier(b[garde], s[garde], vb)
        vp, fp, fn = int(juste.sum()), int((~juste).sum()), int((~trouve).sum())
        n_vp, n_fp, n_fn = n_vp + vp, n_fp + fp, n_fn + fn
        np.add.at(trouves_par_classe, vc[trouve], 1)
        np.add.at(total_par_classe, vc, 1)
        if garde.sum() == 0:                       # rien signalé sur une tôle défectueuse
            toles_ratees += 1
            cout += c["defaut_non_vu"] + c["fausse_alerte"] * fp
        else:
            cout += c["zone_manquee"] * fn + c["fausse_alerte"] * fp
    return {"vp": n_vp, "fp": n_fp, "fn": n_fn,
            "precision": n_vp / max(1, n_vp + n_fp), "rappel": n_vp / max(1, n_vp + n_fn),
            "toles_ratees": toles_ratees, "n_toles": len(predictions), "cout_par_tole": cout / len(predictions),
            "rappel_par_classe": (trouves_par_classe / np.maximum(1, total_par_classe)).tolist(),
            "defauts_par_classe": total_par_classe.astype(int).tolist()}


def choisir_seuil(predictions: list, verites: list, candidats=None) -> dict:
    """Seuil de confiance de coût minimal sur les images données (la validation)."""
    candidats = np.round(np.arange(0.02, 0.96, 0.02), 2) if candidats is None else candidats
    bilans = [{**bilan_localisation(predictions, verites, s), "seuil": float(s)} for s in candidats]
    return min(bilans, key=lambda b: (b["cout_par_tole"], -b["seuil"]))


# ==================================================================================================
# 3. Référence sans deep learning : écart au fond local
# ==================================================================================================
def boites_depuis_masque(masque, aire_min: int) -> list:
    """Une boîte [x1, y1, x2, y2] par composante connexe d'au moins aire_min pixels (fonction du TD 2)."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
    return [[x, y, x + w, y + h] for x, y, w, h, aire in stats[1:] if aire >= aire_min]


def baseline_fond_local(chemin, sigma: float, k: float, fermeture: int, aire: int):
    """Pixels qui s'écartent du fond local (flou gaussien d'écart-type sigma) de plus de k écarts-types, fermeture
    morphologique (relie les morceaux d'un même défaut), puis une boîte par composante. Le score d'une boîte est
    l'écart moyen de ses pixels (pour pouvoir lui appliquer, si besoin, un seuil comme à YOLO)."""
    gris = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    ecart = np.abs(gris - cv2.GaussianBlur(gris, (0, 0), sigma))
    masque = (ecart > ecart.mean() + k * ecart.std()).astype(np.uint8)
    if fermeture > 1:
        masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, np.ones((fermeture, fermeture), np.uint8))
    boites = np.array(boites_depuis_masque(masque, aire), dtype=np.float32).reshape(-1, 4)
    scores = np.array([ecart[int(y1):int(y2), int(x1):int(x2)].mean() for x1, y1, x2, y2 in boites], np.float32)
    return boites, scores, np.zeros(len(boites), int)


GRILLE_BASELINE = [(s, k, f, a) for s in (5, 10, 25) for k in (1.0, 1.5, 2.0, 2.5)
                   for f in (1, 9, 15) for a in (50, 150, 400, 1000)]


# ==================================================================================================
# 4. Pipeline
# ==================================================================================================
def images_et_verites(variante: str, partie: str):
    dossier = preparer_jeu_yolo(variante, test=partie == "test").parent
    images = tp.lister_images(dossier, partie)
    return images, [tp.lire_annotations(p) for p in images]


def predire(chemin_poids, images):
    """Prédictions YOLO (NMS agnostique : on ne garde qu'une boîte par zone, quel que soit son type)."""
    modele = tp.charger_yolo(str(chemin_poids))
    return tp.predictions_yolo(modele, images, conf=0.01, taille=YOLO_TAILLE, agnostique=True)


def type_par_detecteur(pred, seuil: float):
    """Type de la tôle selon le détecteur seul : classe de sa boîte la plus sûre (ou -1 si aucune boîte)."""
    b, s, c = pred
    return int(c[np.argmax(s)]) if (s >= seuil).any() else -1


def map_par_classe(chemin_poids, variante: str, partie: str) -> dict:
    """mAP@0,5 par classe (métrique standard de la détection, qui tient compte du type)."""
    modele = tp.charger_yolo(str(chemin_poids))
    config = preparer_jeu_yolo(variante, test=partie == "test")
    r = modele.val(data=str(config), split=partie, imgsz=YOLO_TAILLE, workers=0, plots=False,
                   verbose=False, device="cpu", project=str(tp.SORTIES / "yolo_projet"),
                   name=f"{partie}_{variante}", exist_ok=True)
    return {"mAP50": float(r.box.map50), "par_classe": {CLASSES[int(i)]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap50)}}


def lancer(reentrainer: bool = False, test: bool = False, classifieur=None) -> dict:
    """classifieur : fonction chemins -> types prédits (le classifieur retenu par classification.py)."""
    print("\n=== Partie 1 (localisation) : détection des défauts (NEU-DET) ===")
    if classifieur is None:
        from classification import classifieur_retenu

        # Le choix du classifieur vient du résultat de la première étape.
        classifieur = classifieur_retenu()
    poids = entrainer_yolo("complet", reentrainer)
    images_val, verites_val = images_et_verites("complet", "val")
    y_val = np.array([CLASSES.index(tp._classe_neu(p)) for p in images_val])

    # ---- Réglages sur la validation --------------------------------------------------------------------------
    with Chrono("YOLO : prédictions et seuil (validation)"):
        pred_val = predire(poids, images_val)
        choix_yolo = choisir_seuil(pred_val, verites_val)
    with Chrono("référence : grille de réglages (validation)"):
        essais = []
        for reglage in GRILLE_BASELINE:
            pred = [baseline_fond_local(p, *reglage) for p in images_val]
            # la référence donne des boîtes sans confiance utile : son seul « seuil » est sa grille de réglages
            essais.append({**bilan_localisation(pred, verites_val, 0.0), "reglage": reglage})
        choix_base = min(essais, key=lambda e: e["cout_par_tole"])
    map_val = map_par_classe(poids, "complet", "val")

    # Qui donne le type de la tôle ? Deux sources possibles avec YOLO, mesurées sur la validation.
    types_det_val = np.array([type_par_detecteur(p, choix_yolo["seuil"]) for p in pred_val])
    acc_type_det = float(np.mean(types_det_val == y_val))
    types_clf_val = classifieur(images_val)
    acc_type_clf = float(np.mean(types_clf_val == y_val))

    # ---- Choix du système complet, au coût de bout en bout, sur la validation --------------------------------
    # Un système complet localise les défauts ET donne le type de la tôle. Son coût par tôle est le coût de
    # localisation (calculé plus haut) plus COUTS_TOLES["mauvais_type"] par tôle signalée avec un mauvais type.
    # Une tôle sans aucune boîte n'est pas recomptée ici : elle coûte déjà « defaut_non_vu » dans la localisation.
    with Chrono("systèmes complets : coût de bout en bout (validation)"):
        # La référence complète, sans deep learning : ses boîtes avec les réglages retenus, et le type donné par
        # le classifieur classique retenu en partie 1 (réentraîné ici sur les images d'entraînement).
        from classification import entrainer_classifieur

        choix_classique = json.loads((RESULTATS / "classification.json").read_text(encoding="utf-8"))["retenu_classique"]
        types_classique_val = entrainer_classifieur(choix_classique, *jeux_neu()["train"]).predict(images_val)
        pred_base_val = []
        for chemin in images_val:
            pred_base_val.append(baseline_fond_local(chemin, *choix_base["reglage"]))
        # Les trois candidats, du plus simple au plus complexe : (nom, boîtes, seuil, bilan de localisation, types).
        candidats = [("Référence classique (fond local + classifieur classique)", pred_base_val, 0.0, choix_base, types_classique_val),
                     ("YOLO seul", pred_val, choix_yolo["seuil"], choix_yolo, types_det_val),
                     ("Hybride (YOLO + classifieur de la partie 1)", pred_val, choix_yolo["seuil"], choix_yolo, types_clf_val)]
        systemes = []
        for nom, predictions, seuil, bilan, types in candidats:
            n_mal_types = 0
            for pred, type_annonce, type_vrai in zip(predictions, types, y_val):
                signalee = (pred[1] >= seuil).any()          # au moins une boîte gardée sur cette tôle
                if signalee and type_annonce != type_vrai:
                    n_mal_types += 1
            cout = bilan["cout_par_tole"] + COUTS_TOLES["mauvais_type"] * n_mal_types / len(y_val)
            systemes.append({"nom": nom, "cout_localisation": bilan["cout_par_tole"], "mal_types": n_mal_types, "cout": cout})
    # Le système retenu est le moins cher. À coût égal, min() garde le premier de la liste, donc le plus simple.
    retenu = min(systemes, key=lambda s: s["cout"])
    # La suite du pipeline (test, défauts rares, robustesse) localise avec YOLO : elle ne sait pas faire tourner
    # la référence comme système retenu. Dans ce cas, mieux vaut s'arrêter que continuer avec un autre système.
    if retenu is systemes[0]:
        raise NotImplementedError("La référence classique coûte le moins : le pipeline n'est écrit que pour YOLO.")
    source_type = "détecteur" if retenu is systemes[1] else "classifieur"
    lignes_systemes = []
    for s in systemes:
        lignes_systemes.append({"système": s["nom"] + (" (retenu : coût minimal)" if s is retenu else ""),
                                "coût de localisation par tôle": f"{s['cout_localisation']:.1f} €",
                                "tôles signalées avec un mauvais type": f"{s['mal_types']}/{len(y_val)}",
                                "coût de bout en bout par tôle": f"{s['cout']:.1f} €"})

    lignes_val = [
        {"méthode": f"Référence : écart au fond local (flou {choix_base['reglage'][0]}, seuil {choix_base['reglage'][1]} "
                    f"écarts-types, fermeture {choix_base['reglage'][2]}, aire {choix_base['reglage'][3]} px)",
         "précision": pourcent(choix_base["precision"]), "rappel": pourcent(choix_base["rappel"]),
         "tôles sans alerte": f"{choix_base['toles_ratees']}/{choix_base['n_toles']}",
         "coût par tôle": f"{choix_base['cout_par_tole']:.0f} €"},
        {"méthode": f"YOLOv8n, seuil de confiance {choix_yolo['seuil']:.2f} (coût minimal)",
         "précision": pourcent(choix_yolo["precision"]), "rappel": pourcent(choix_yolo["rappel"]),
         "tôles sans alerte": f"{choix_yolo['toles_ratees']}/{choix_yolo['n_toles']}",
         "coût par tôle": f"{choix_yolo['cout_par_tole']:.0f} €"}]
    # Pour comparer : le seuil qui maximise le F1 (choix « par défaut » sans réflexion sur les coûts)
    f1 = lambda b: 2 * b["vp"] / max(1, 2 * b["vp"] + b["fp"] + b["fn"])
    choix_f1 = max((bilan_localisation(pred_val, verites_val, s) | {"seuil": float(s)}
                    for s in np.round(np.arange(0.02, 0.96, 0.02), 2)), key=f1)
    lignes_val.append({"méthode": f"YOLOv8n, seuil {choix_f1['seuil']:.2f} (F1 maximal, pour comparaison)",
                       "précision": pourcent(choix_f1["precision"]), "rappel": pourcent(choix_f1["rappel"]),
                       "tôles sans alerte": f"{choix_f1['toles_ratees']}/{choix_f1['n_toles']}",
                       "coût par tôle": f"{choix_f1['cout_par_tole']:.0f} €"})

    sections = {
        "Hypothèses de coût (par tôle)": "\n".join(f"- {k} : {v} €" for k, v in COUTS_TOLES.items()),
        "Validation : localisation (IoU ≥ 0,3, type ignoré)": lignes_val,
        "Validation : mAP@0,5 de YOLO par type": [{"type": k, "AP@0,5": round(v, 3)} for k, v in map_val["par_classe"].items()]
                                                 + [{"type": "moyenne", "AP@0,5": round(map_val["mAP50"], 3)}],
        "Validation : qui donne le type de la tôle ?": [
            {"source du type": "détecteur seul (classe de la boîte la plus sûre)", "type juste (val)": pourcent(acc_type_det)},
            {"source du type": "classifieur de la partie 1", "type juste (val)": pourcent(acc_type_clf)}],
        "Validation : coût de bout en bout des systèmes complets": lignes_systemes,
    }
    resultat = {"seuil_yolo": choix_yolo["seuil"], "reglage_baseline": choix_base["reglage"], "source_type": source_type,
                "fichier_poids_yolo": poids.name, "systeme_retenu": retenu["nom"],
                "val": {"yolo": choix_yolo, "baseline": choix_base, "map": map_val, "systemes": systemes,
                        "type_detecteur": acc_type_det, "type_classifieur": acc_type_clf}}

    # ---- Mesure UNIQUE sur le test --------------------------------------------------------------------------
    if test:
        images_test, verites_test = images_et_verites("complet", "test")
        y_test = np.array([CLASSES.index(tp._classe_neu(p)) for p in images_test])
        pred_test = predire(poids, images_test)
        b_yolo = bilan_localisation(pred_test, verites_test, choix_yolo["seuil"])
        pred_base = [baseline_fond_local(p, *choix_base["reglage"]) for p in images_test]
        b_base = bilan_localisation(pred_base, verites_test, 0.0)
        map_test = map_par_classe(poids, "complet", "test")
        types = (classifieur(images_test) if source_type == "classifieur"
                 else np.array([type_par_detecteur(p, choix_yolo["seuil"]) for p in pred_test]))
        mauvais_type = (types != y_test) & (np.array([(p[1] >= choix_yolo["seuil"]).any() for p in pred_test]))
        cout_systeme = b_yolo["cout_par_tole"] + COUTS_TOLES["mauvais_type"] * mauvais_type.mean()
        lignes_test = []
        for nom, b in (("Référence (écart au fond local)", b_base), ("YOLOv8n", b_yolo)):
            ic_r = intervalle_wilson(b["vp"], b["vp"] + b["fn"])
            lignes_test.append({"méthode": nom, "précision": pourcent(b["precision"]),
                                "rappel": pourcent(b["rappel"], ic_r),
                                "tôles sans alerte": f"{b['toles_ratees']}/{b['n_toles']}",
                                "coût de localisation par tôle": f"{b['cout_par_tole']:.0f} €"})
        lignes_classes = [{"type": CLASSES[k], "défauts annotés": b_yolo["defauts_par_classe"][k],
                           "rappel YOLO": pourcent(b_yolo["rappel_par_classe"][k]),
                           "rappel référence": pourcent(b_base["rappel_par_classe"][k]),
                           "AP@0,5 YOLO": round(map_test["par_classe"].get(CLASSES[k], float("nan")), 3),
                           "tôles mal typées": f"{int(mauvais_type[y_test == k].sum())}/{int((y_test == k).sum())}"}
                          for k in range(len(CLASSES))]
        sections["Test (mesuré une seule fois) : localisation"] = lignes_test
        sections["Test : type par type"] = lignes_classes
        sections["Test : système complet"] = (
            f"- Localisation par YOLO (seuil {choix_yolo['seuil']:.2f}), type donné par le {source_type}.\n"
            f"- Tôles sans aucune alerte : {b_yolo['toles_ratees']}/{b_yolo['n_toles']} ; "
            f"tôles signalées avec un mauvais type : {int(mauvais_type.sum())}/{len(y_test)}.\n"
            f"- Coût moyen par tôle défectueuse : {cout_systeme:.1f} € (localisation {b_yolo['cout_par_tole']:.1f} €, "
            f"type {COUTS_TOLES['mauvais_type'] * mauvais_type.mean():.1f} €).\n"
            f"- mAP@0,5 (test) : {map_test['mAP50']:.3f}.")
        resultat["test"] = {"yolo": b_yolo, "baseline": b_base, "map": map_test, "cout_systeme": cout_systeme,
                            "mauvais_type": int(mauvais_type.sum())}
        _figure_exemples(images_test, pred_test, verites_test, choix_yolo["seuil"], b_yolo)
        sections["Figure"] = "![exemples de détections sur le test](detection_exemples_test.png)"

    duree = json.loads((SAUVEGARDES / "neu_yolo_complet.json").read_text()) if (SAUVEGARDES / "neu_yolo_complet.json").exists() else {}
    sections["Coût de calcul"] = (f"- Entraînement YOLO : {duree.get('duree_s', '?')} s sur {duree.get('materiel', '?')} "
                                  f"({YOLO_EPOQUES} époques, {YOLO_TAILLE} px).")
    ecrire_resultats("detection", sections, donnees=resultat)
    print(f"   Résultats : {RESULTATS / 'detection.md'}")
    return resultat


def _figure_exemples(images, predictions, verites, seuil, bilan, n=8):
    """Quelques images de test : annotations (vert) et détections retenues (rouge), dont les pires cas."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(GRAINE)
    choix = rng.choice(len(images), n, replace=False)
    fig, axes = plt.subplots(2, n // 2, figsize=(3 * n // 2, 6.4))
    for ax, i in zip(axes.ravel(), choix):
        img = tp.lire_image_rgb(images[i])
        ax.imshow(img)
        for x1, y1, x2, y2 in verites[i][0]:
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="lime", lw=1.5))
        b, s, c = predictions[i]
        for (x1, y1, x2, y2), sc, cl in zip(b[s >= seuil], s[s >= seuil], c[s >= seuil]):
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", lw=1.2))
            ax.text(x1, y1, f"{CLASSES[cl][:6]} {sc:.2f}", color="red", fontsize=6)
        ax.set_title(images[i].stem, fontsize=8)
        ax.axis("off")
    fig.suptitle("Test : annotations (vert), détections YOLO retenues (rouge)", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTATS / "detection_exemples_test.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--entrainer", nargs="*", default=None, help="variantes à entraîner seulement")
    mode.add_argument("--test", action="store_true", help="mesurer aussi le test final")
    args = parser.parse_args()
    if args.entrainer is not None:
        for v in args.entrainer or VARIANTES:
            with Chrono(f"entraînement YOLO {v}"):
                entrainer_yolo(v)
    else:
        lancer(test=args.test)
