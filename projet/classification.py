"""Partie 1 — Reconnaître le type de défaut d'une tôle (classification NEU-DET, 6 types).

Prolonge l'étape 11 du TD 1. Démarche :

1. Référence sans deep learning, réglée sérieusement : descripteurs de texture (HOG, LBP multi-échelle,
   histogramme d'intensité ; les histogrammes de couleur du TD 1 sont inutiles sur des images en niveaux de
   gris) et SVM. La combinaison de descripteurs et le C du SVM sont choisis sur la validation.
2. Deep learning, avec des approches adaptées à « peu de données, domaine éloigné » (grille du cours) :
   - EfficientNet-B0 pré-entraîné, gelé, + régression logistique sur sa dernière couche ;
   - la piste de CS231n : régression logistique sur des activations plus basses (`features[:6]`), plus
     génériques (textures), donc plus proches de l'acier ;
   - fine-tuning d'EfficientNet-B0 avec 0, 1 ou 2 étages dégelés.
   Tout est comparé et réglé sur la validation (20 images par type) ; le test (100 par type) ne sert qu'une fois.
3. Courbe d'apprentissage (validation) : 10, 30, 100 puis 180 images par type, référence contre deep learning.
4. Test : accuracy avec son intervalle, résultats type par type, matrice de confusion, et Grad-CAM sur les erreurs.

Le module expose aussi ce dont les autres parties ont besoin : les embeddings mis en cache, les descripteurs
classiques, et le classifieur retenu (utilisé par le système d'inspection et par la partie défauts rares).
"""
from __future__ import annotations

import json
import time
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from commun import (CLASSES, GRAINE, RESULTATS, SAUVEGARDES, Chrono, ecrire_resultats, fixer_graine,
                    intervalle_wilson, jeux_neu, pourcent, tp)

TAILLE = 224
MOYENNE, ECART = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
FICHIER_EMBEDDINGS = SAUVEGARDES / "neu_embeddings.npz"
POIDS_FINE_TUNING = "neu_classifieur_finetune.pt"
_cache_embeddings: dict = {}
_embeddings_calcules: dict = {}


# ==================================================================================================
# 1. Descripteurs classiques
# ==================================================================================================
def composantes_classiques(chemin_ou_image) -> dict:
    """Les descripteurs classiques d'une image (chemin ou image PIL), par famille (on les combine ensuite selon
    la configuration)."""
    from skimage.feature import hog, local_binary_pattern

    image = chemin_ou_image if isinstance(chemin_ou_image, Image.Image) else Image.open(chemin_ou_image)
    gris = np.asarray(image.convert("L"), dtype=np.float32)
    petit = np.asarray(image.convert("L").resize((128, 128)), dtype=np.float32)
    # HOG : orientation des contours par cellule (forme des rayures, des inclusions allongées)
    f_hog = hog(petit, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    # LBP « uniforme » à trois échelles : la micro-texture (craquelures, piqûres, calamine)
    lbp = []
    for rayon, points in ((1, 8), (2, 16), (3, 24)):
        codes = local_binary_pattern(gris.astype(np.uint8), points, rayon, method="uniform")
        h, _ = np.histogram(codes, bins=points + 2, range=(0, points + 2))
        lbp.append(h / h.sum())
    # histogramme d'intensité (16 niveaux) : plaques sombres, zones claires
    hist, _ = np.histogram(gris, bins=16, range=(0, 256))
    return {"HOG": f_hog, "LBP": np.concatenate(lbp), "histogramme": hist / hist.sum()}


COMBINAISONS = (("HOG", "histogramme"), ("HOG", "LBP"), ("LBP", "histogramme"), ("HOG", "LBP", "histogramme"))
FICHIER_CLASSIQUES = SAUVEGARDES / "neu_descripteurs_classiques.npz"
_cache_classique: dict = {}


def _charger_classiques() -> dict:
    """Relit les descripteurs sauvegardés, s'ils existent."""
    if not _cache_classique:
        if FICHIER_CLASSIQUES.exists():
            with np.load(FICHIER_CLASSIQUES) as donnees:
                for k in donnees.files:
                    _cache_classique[k] = donnees[k]
        _cache_classique["index"] = {}
        for i, n in enumerate(_cache_classique.get("noms", ())):
            _cache_classique["index"][n] = i
    return _cache_classique


@lru_cache(maxsize=None)
def _calculer_classiques(chemin):
    with Image.open(chemin) as image:
        return composantes_classiques(image)


def descripteurs_classiques(chemins, combinaison) -> np.ndarray:
    """Matrice (n, d) des descripteurs classiques choisis, pour des images de NEU (par leur nom)."""
    cache = _charger_classiques()
    lignes = []
    for p in chemins:
        # Si le cache est absent, seule l'image demandée est ouverte.
        i = cache["index"].get(p.stem)
        morceaux = []
        for k in combinaison:
            morceaux.append(cache[k][i] if i is not None else _calculer_classiques(p)[k])
        lignes.append(np.concatenate(morceaux, dtype=np.float32))
    return np.stack(lignes)


def svm(C: float, equilibre: bool = False):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", class_weight="balanced" if equilibre else None))


def regression_logistique(C: float, equilibre: bool = False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000,
                                                              class_weight="balanced" if equilibre else None))


# ==================================================================================================
# 2. Embeddings de réseaux pré-entraînés (calculés une fois pour les 1 800 images, sauvegardés)
# ==================================================================================================
def transformation(augmentation: bool = False):
    """Image redimensionnée en 224 x 224 SANS recadrage (un défaut peut toucher le bord), normalisée ImageNet."""
    from torchvision import transforms as T

    etapes = [T.Resize((TAILLE, TAILLE))]
    if augmentation:
        # une tôle retournée ou vue en miroir reste une tôle ; légères variations d'éclairage
        etapes += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ColorJitter(0.2, 0.2)]
    return T.Compose(etapes + [T.ToTensor(), T.Normalize(MOYENNE, ECART)])


class EfficientNetBas(nn.Module):
    """Les 6 premiers étages d'EfficientNet-B0, moyennés : des activations « de texture » (112 valeurs)."""

    def __init__(self, base):
        super().__init__()
        self.features = base.features[:6]

    def forward(self, x):
        return self.features(x).mean(dim=(2, 3))


def charger_extracteur(nom: str):
    """Renvoie (réseau, transformation) pour : effnet, effnet_bas, dino, clip."""
    if nom in ("effnet", "effnet_bas"):
        base = tp.charger_modele("efficientnet_b0")
        if nom == "effnet":
            base.classifier = nn.Identity()
            return base.eval(), transformation()
        return EfficientNetBas(base).eval(), transformation()
    if nom == "dino":
        modele, _ = tp.charger_dino()
        return modele.eval(), transformation()
    if nom == "clip":
        modele, pre, _ = tp.charger_clip()
        return modele.visual.eval(), lambda im: pre(im.convert("RGB"))
    raise ValueError(nom)


@torch.no_grad()
def calculer_embeddings(nom: str, images, taille_lot: int = 64) -> np.ndarray:
    """Embeddings d'une liste d'images PIL (sur l'accélérateur disponible)."""
    modele, transfo = charger_extracteur(nom)
    dev = tp.appareil()
    modele = modele.to(dev)
    sorties = []
    for i in range(0, len(images), taille_lot):
        x = torch.stack([transfo(im.convert("RGB")) for im in images[i:i + taille_lot]]).to(dev)
        sorties.append(modele(x).float().cpu())
    return torch.cat(sorties).numpy()


def embeddings(nom: str, chemins) -> np.ndarray:
    """Relit la sauvegarde et calcule les embeddings manquants pour les seules images demandées."""
    cache = _cache_embeddings
    if not cache and FICHIER_EMBEDDINGS.exists():
        with np.load(FICHIER_EMBEDDINGS, allow_pickle=False) as donnees:
            for k in donnees.files:
                cache[k] = donnees[k]
    if "index" not in cache:
        cache["index"] = {}
        for i, n in enumerate(cache.get("noms", ())):
            cache["index"][n] = i
    index = cache["index"] if nom in cache else {}
    calcules = _embeddings_calcules.setdefault(nom, {})
    manquants, images = [], []
    for p in chemins:
        if p.stem not in index and p not in calcules:
            manquants.append(p)
            with Image.open(p) as image:
                images.append(image.convert("RGB"))
    if images:
        calcules.update(zip(manquants, calculer_embeddings(nom, images)))
    lignes = []
    for p in chemins:
        lignes.append(cache[nom][index[p.stem]] if p.stem in index else calcules[p])
    return np.stack(lignes)


# ==================================================================================================
# 3. Fine-tuning d'EfficientNet-B0 (fonctions du TD 1, recopiées)
# ==================================================================================================
def construire_efficientnet(n_classes: int = len(CLASSES), preentraine: bool = True):
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    # La sauvegarde contient déjà tous les poids du réseau.
    poids = EfficientNet_B0_Weights.IMAGENET1K_V1 if preentraine and not tp.MODE_TEST else None
    m = efficientnet_b0(weights=poids)
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, n_classes))
    return m


def geler_backbone(modele, n_etages_degeles: int):
    """Gèle tout sauf les n derniers étages de modele.features et la tête (TD 1, TODO 3)."""
    for p in modele.parameters():
        p.requires_grad = False
    if n_etages_degeles > 0:
        for p in modele.features[-n_etages_degeles:].parameters():
            p.requires_grad = True
    for p in modele.classifier.parameters():
        p.requires_grad = True
    return modele


def creer_optimiseur(modele, lr_tete: float, lr_backbone: float):
    """AdamW avec un learning rate pour la tête et un plus faible pour le backbone dégelé (TD 1, TODO 4)."""
    groupes = [{"params": [p for p in modele.classifier.parameters() if p.requires_grad], "lr": lr_tete}]
    backbone = [p for p in modele.features.parameters() if p.requires_grad]
    if backbone:
        groupes.append({"params": backbone, "lr": lr_backbone})
    return torch.optim.AdamW(groupes, weight_decay=1e-4)


class _Jeu(torch.utils.data.Dataset):
    def __init__(self, chemins, y, transfo):
        self.images = [Image.open(p).convert("RGB") for p in chemins]
        self.y, self.transfo = list(y), transfo

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transfo(self.images[i]), int(self.y[i])


@torch.no_grad()
def predire_reseau(modele, chemins) -> np.ndarray:
    """Probabilités (n, 6) d'un réseau de classification."""
    dev = next(modele.parameters()).device
    jeu = _Jeu(chemins, np.zeros(len(chemins)), transformation())
    modele.eval()
    return torch.cat([torch.softmax(modele(x.to(dev)), 1).cpu()
                      for x, _ in torch.utils.data.DataLoader(jeu, batch_size=64)]).numpy()


def fine_tuner(chemins, y, n_etages: int, epoques: int = 8, lr_tete: float = 1e-3, lr_backbone: float = 1e-4,
               poids_classes=None):
    """Fine-tuning d'EfficientNet-B0 (entropie croisée avec label smoothing, comme au TD 1)."""
    fixer_graine(GRAINE)
    dev = tp.appareil()
    modele = geler_backbone(construire_efficientnet(), n_etages).to(dev)
    opt = creer_optimiseur(modele, lr_tete, lr_backbone)
    poids = None if poids_classes is None else torch.tensor(poids_classes, dtype=torch.float32, device=dev)
    critere = nn.CrossEntropyLoss(weight=poids, label_smoothing=0.1)
    chargeur = torch.utils.data.DataLoader(_Jeu(chemins, y, transformation(augmentation=True)), batch_size=32,
                                           shuffle=True, generator=torch.Generator().manual_seed(GRAINE))
    for _ in range(epoques):
        modele.train()
        for x, cible in chargeur:
            opt.zero_grad()
            perte = critere(modele(x.to(dev)), cible.to(dev))
            perte.backward()
            opt.step()
    return modele.eval()


# ==================================================================================================
# 4. Le classifieur retenu, sous une forme réutilisable
# ==================================================================================================
class Classifieur:
    """Classifieur de type de défaut : soit un modèle scikit-learn sur des descripteurs (classiques ou
    embeddings), soit un réseau fine-tuné. predict(chemins) -> types ; proba(chemins) -> (n, 6)."""

    def __init__(self, description: dict, modele):
        self.description, self.modele = description, modele

    def _x(self, chemins):
        d = self.description
        return descripteurs_classiques(chemins, d["combinaison"]) if d["famille"] == "classique" \
            else embeddings(d["extracteur"], chemins)

    def predict(self, chemins) -> np.ndarray:
        if self.description["famille"] == "fine-tuning":
            return predire_reseau(self.modele, chemins).argmax(1)
        return self.modele.predict(self._x(chemins))

    __call__ = predict


def predire_depuis_images(clf: Classifieur, chemins) -> np.ndarray:
    """Même prédiction que clf.predict, mais calculée depuis les fichiers image, sans les caches de descripteurs
    ni d'embeddings : c'est ce que ferait le système en production, donc ce qu'il faut chronométrer."""
    d = clf.description
    if d["famille"] == "fine-tuning":
        return clf.predict(chemins)                       # le réseau fine-tuné lit déjà les images
    if d["famille"] == "classique":
        x = np.stack([np.concatenate([composantes_classiques(p)[k] for k in d["combinaison"]]) for p in chemins])
    else:
        x = calculer_embeddings(d["extracteur"], [Image.open(p) for p in chemins])
    return clf.modele.predict(x)


def entrainer_classifieur(description: dict, chemins, y, equilibre: bool = False) -> Classifieur:
    """Entraîne la configuration décrite sur les images données."""
    f = description["famille"]
    if f == "classique":
        m = svm(description["C"], equilibre).fit(descripteurs_classiques(chemins, description["combinaison"]), y)
    elif f == "embeddings":
        m = regression_logistique(description["C"], equilibre).fit(embeddings(description["extracteur"], chemins), y)
    else:
        poids = None
        if equilibre:
            comptes = np.bincount(y, minlength=len(CLASSES))
            poids = len(y) / (len(CLASSES) * np.maximum(1, comptes))
        m = fine_tuner(chemins, y, description["etages"], poids_classes=poids)
    return Classifieur(description, m)


def classifieur_retenu(reentrainer: bool = False) -> Classifieur:
    """Le classifieur de deep learning retenu sur la validation (lit resultats/classification.json)."""
    choix = json.loads((RESULTATS / "classification.json").read_text(encoding="utf-8"))["retenu_deep"]
    if choix["famille"] == "fine-tuning" and not reentrainer:
        modele = construire_efficientnet(preentraine=False)
        poids = choix.get("fichier_poids", POIDS_FINE_TUNING)
        modele.load_state_dict(torch.load(SAUVEGARDES / poids, map_location="cpu", weights_only=True))
        return Classifieur(choix, modele.to(tp.appareil()).eval())
    return entrainer_classifieur(choix, *jeux_neu()["train"])


# ==================================================================================================
# 5. Pipeline
# ==================================================================================================
def accuracy(clf_ou_pred, chemins, y) -> float:
    pred = clf_ou_pred if isinstance(clf_ou_pred, np.ndarray) else clf_ou_pred.predict(chemins)
    return float(np.mean(pred == y))


def lancer(reentrainer: bool = False, test: bool = False) -> dict:
    print("\n=== Partie 1 (type de défaut) : classification (NEU-DET) ===")
    jeux = jeux_neu()
    (tr, ytr), (va, yva) = jeux["train"], jeux["val"]
    print(f"   {len(tr)} images d'entraînement, {len(va)} de validation")
    essais = []

    # ---- Référence classique : combinaison de descripteurs et C, sur la validation ---------------------------
    with Chrono("référence classique (grille sur la validation)"):
        for comb in COMBINAISONS:
            Xtr, Xva = descripteurs_classiques(tr, comb), descripteurs_classiques(va, comb)
            for C in (1, 10, 100):
                acc = accuracy(svm(C).fit(Xtr, ytr).predict(Xva), va, yva)
                essais.append({"famille": "classique", "combinaison": list(comb), "C": C, "acc_val": acc,
                               "nom": f"{' + '.join(comb)} + SVM (C = {C})"})

    # ---- Embeddings + régression logistique ------------------------------------------------------------------
    with Chrono("embeddings + régression logistique (validation)"):
        for ext, nom in (("effnet", "EfficientNet-B0 gelé (dernière couche)"),
                         ("effnet_bas", "EfficientNet-B0 gelé, activations basses (features[:6])")):
            Xtr, Xva = embeddings(ext, tr), embeddings(ext, va)
            for C in (0.01, 0.1, 1.0, 10.0):
                acc = accuracy(regression_logistique(C).fit(Xtr, ytr).predict(Xva), va, yva)
                essais.append({"famille": "embeddings", "extracteur": ext, "C": C, "acc_val": acc,
                               "nom": f"{nom} + régression logistique (C = {C})"})

    # ---- Fine-tuning : 0, 1 ou 2 étages dégelés (résultats et meilleur modèle sauvegardés) -------------------
    fichier_ft = SAUVEGARDES / "neu_finetune_validation.json"
    if fichier_ft.exists() and (SAUVEGARDES / POIDS_FINE_TUNING).exists() and not reentrainer:
        essais_ft = json.loads(fichier_ft.read_text(encoding="utf-8"))
    else:
        essais_ft, meilleur = [], None
        for n in (0, 1, 2):
            with Chrono(f"fine-tuning, {n} étage(s) dégelé(s)") as c:
                modele = fine_tuner(tr, ytr, n)
            acc = accuracy(predire_reseau(modele, va).argmax(1), va, yva)
            essais_ft.append({"famille": "fine-tuning", "etages": n, "acc_val": acc, "duree_s": round(c.duree),
                              "nom": f"EfficientNet-B0 fine-tuné, {n} étage(s) dégelé(s), 8 époques"})
            if meilleur is None or acc > meilleur[0]:
                meilleur = (acc, modele)
                torch.save(modele.state_dict(), SAUVEGARDES / POIDS_FINE_TUNING)
        # on ne garde que le meilleur réseau : c'est lui qui serait retenu parmi les fine-tunings
        meilleur_n = max(essais_ft, key=lambda e: e["acc_val"])["etages"]
        for e in essais_ft:
            e["sauvegarde"] = e["etages"] == meilleur_n
        fichier_ft.write_text(json.dumps(essais_ft, indent=2, ensure_ascii=False), encoding="utf-8")
    essais += [e for e in essais_ft if e.get("sauvegarde")] + [
        {**e, "nom": e["nom"] + " (non sauvegardé)"} for e in essais_ft if not e.get("sauvegarde")]

    # ---- Choix sur la validation -----------------------------------------------------------------------------
    # À accuracy égale, on préfère la méthode la moins coûteuse (embeddings < fine-tuning) et la plus simple.
    cout = {"classique": 0, "embeddings": 1, "fine-tuning": 2}
    retenu_classique = max((e for e in essais if e["famille"] == "classique"), key=lambda e: (e["acc_val"], -e["C"]))
    retenu_deep = max((e for e in essais if e["famille"] != "classique" and (e["famille"] != "fine-tuning" or e.get("sauvegarde"))),
                      key=lambda e: (e["acc_val"], -cout[e["famille"]], -e.get("C", 0)))
    if retenu_deep["famille"] == "fine-tuning":
        retenu_deep["fichier_poids"] = POIDS_FINE_TUNING
    lignes_val = [{"méthode": e["nom"], "accuracy (val)": pourcent(e["acc_val"])}
                  for e in sorted(essais, key=lambda e: -e["acc_val"])]

    # ---- Courbe d'apprentissage (validation) -----------------------------------------------------------------
    courbe = []
    with Chrono("courbe d'apprentissage (validation)"):
        for n in (10, 30, 100, 180):
            sous = jeux_neu(n_par_classe=n)["train"]
            Xc_tr = descripteurs_classiques(sous[0], retenu_classique["combinaison"])
            Xc_va = descripteurs_classiques(va, retenu_classique["combinaison"])
            acc_c = max(accuracy(svm(C).fit(Xc_tr, sous[1]).predict(Xc_va), va, yva) for C in (1, 10, 100))
            ext = retenu_deep.get("extracteur", "effnet")
            Xd_tr, Xd_va = embeddings(ext, sous[0]), embeddings(ext, va)
            acc_d = max(accuracy(regression_logistique(C).fit(Xd_tr, sous[1]).predict(Xd_va), va, yva)
                        for C in (0.01, 0.1, 1.0, 10.0))
            courbe.append({"images par type": n, "référence classique (val)": pourcent(acc_c),
                           f"embeddings {ext} + rég. logistique (val)": pourcent(acc_d), "_c": acc_c, "_d": acc_d})
    _figure_courbe(courbe)

    sections = {
        "Validation : toutes les configurations": lignes_val,
        "Retenus sur la validation": f"- Référence classique : {retenu_classique['nom']}\n- Deep learning : {retenu_deep['nom']}",
        "Validation : courbe d'apprentissage (meilleur réglage pour chaque taille)": [
            {k: v for k, v in c.items() if not k.startswith("_")} for c in courbe],
        "Figure : courbe d'apprentissage": "![courbe](classification_courbe.png)",
    }
    resultat = {"retenu_classique": retenu_classique, "retenu_deep": retenu_deep, "essais": essais,
                "courbe": [{k: v for k, v in c.items()} for c in courbe]}
    (RESULTATS / "classification.json").write_text(
        json.dumps(resultat, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    # ---- Mesure UNIQUE sur le test ---------------------------------------------------------------------------
    if test:
        te, yte = jeux["test"]
        clf_c = entrainer_classifieur(retenu_classique, tr, ytr)
        clf_d = classifieur_retenu()
        pred_c, pred_d = clf_c.predict(te), clf_d.predict(te)
        # Temps d'inférence : chronométré depuis les fichiers image (predict lit les caches, il serait trop
        # optimiste). Un premier passage sur 8 images charge le réseau et n'est pas compté.
        temps = {}
        for nom, c, pred in (("modèle retenu (deep)", clf_d, pred_d), ("référence classique", clf_c, pred_c)):
            predire_depuis_images(c, te[:8])
            debut = time.perf_counter()
            pred_images = predire_depuis_images(c, te)
            materiel = "CPU" if c.description["famille"] == "classique" else f"réseau sur {tp.appareil()}"
            temps[nom] = ((time.perf_counter() - debut) / len(te) * 1000, int((pred_images == pred).sum()), materiel)
        lignes_test = []
        for nom, pred in (("Référence : " + retenu_classique["nom"], pred_c), ("Deep : " + retenu_deep["nom"], pred_d)):
            n_ok = int((pred == yte).sum())
            lignes_test.append({"méthode": nom, "accuracy (test)": pourcent(n_ok / len(yte), intervalle_wilson(n_ok, len(yte))),
                                "erreurs": f"{len(yte) - n_ok}/{len(yte)}"})
        from sklearn.metrics import precision_recall_fscore_support

        p_c, r_c, _, _ = precision_recall_fscore_support(yte, pred_c, labels=range(len(CLASSES)), zero_division=0)
        p_d, r_d, _, _ = precision_recall_fscore_support(yte, pred_d, labels=range(len(CLASSES)), zero_division=0)
        lignes_classes = [{"type": CLASSES[k], "rappel référence": pourcent(r_c[k]), "rappel deep": pourcent(r_d[k]),
                           "précision deep": pourcent(p_d[k])} for k in range(len(CLASSES))]
        confusions = _paires_confondues(yte, pred_d)
        sections["Test (mesuré une seule fois)"] = lignes_test
        sections["Test : type par type"] = lignes_classes
        sections["Test : confusions du modèle retenu"] = confusions or "Aucune erreur."
        sections["Figures"] = ("![matrice de confusion](classification_confusion_test.png)\n\n"
                               "![Grad-CAM](classification_gradcam_test.png)")
        sections["Coût de calcul"] = "\n".join(
            f"- Inférence, {nom} : {ms:.1f} ms par image, lecture de l'image comprise ({materiel}) ; "
            f"prédictions identiques à celles du pipeline sur {n_id}/{len(te)} images."
            for nom, (ms, n_id, materiel) in temps.items())
        _, figure = tp.matrice_confusion(yte, pred_d, CLASSES, taille=6)
        figure.savefig(RESULTATS / "classification_confusion_test.png", dpi=110)
        _figure_gradcam(clf_d, te, yte, pred_d)
        resultat["test"] = {"acc_classique": float(np.mean(pred_c == yte)), "acc_deep": float(np.mean(pred_d == yte)),
                            "rappel_classique": r_c.tolist(), "rappel_deep": r_d.tolist(),
                            "ms_par_image": {nom: t[0] for nom, t in temps.items()}}
    ecrire_resultats("classification", sections, donnees=resultat)
    print(f"   Résultats : {RESULTATS / 'classification.md'}")
    return resultat


def _paires_confondues(y, pred) -> list[dict]:
    paires = {}
    for a, b in zip(y, pred):
        if a != b:
            paires[(a, b)] = paires.get((a, b), 0) + 1
    return [{"type réel": CLASSES[a], "prédit": CLASSES[b], "nombre": n}
            for (a, b), n in sorted(paires.items(), key=lambda kv: -kv[1])]


def _figure_courbe(courbe):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.2))
    n = [c["images par type"] for c in courbe]
    ax.plot(n, [c["_c"] for c in courbe], marker="o", label="référence classique")
    ax.plot(n, [c["_d"] for c in courbe], marker="o", label="embeddings + régression logistique")
    ax.set_xscale("log")
    ax.set_xticks(n, [str(v) for v in n])
    ax.set_xlabel("images d'entraînement par type")
    ax.set_ylabel("accuracy (validation)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTATS / "classification_courbe.png", dpi=110)
    plt.close(fig)


# ---- Grad-CAM (TD 1, TODO 7) --------------------------------------------------------------------------------
def grad_cam(modele, couche, image, classe=None):
    """image : tenseur (1, 3, H, W). Carte (h, w) dans [0, 1] des zones qui ont poussé vers `classe`."""
    activations = []
    crochet = couche.register_forward_hook(lambda m, e, s: activations.append(s))
    try:
        modele.eval()
        scores = modele(image)
        A = activations[0]
        A.retain_grad()
        classe = int(scores[0].argmax()) if classe is None else classe
        scores[0, classe].backward()
    finally:
        crochet.remove()
    poids = A.grad[0].mean(dim=(1, 2))
    carte = torch.relu((poids[:, None, None] * A.detach()[0]).sum(0))
    return ((carte - carte.min()) / (carte.max() - carte.min() + 1e-8)).cpu().numpy()


def reseau_pour_gradcam(clf: Classifieur):
    """Un réseau PyTorch équivalent au classifieur retenu, et la couche à observer.

    Pour « embeddings + régression logistique », la normalisation et la régression sont repliées en une couche
    linéaire posée sur le backbone : les prédictions sont identiques, et Grad-CAM devient possible."""
    d = clf.description
    if d["famille"] == "fine-tuning":
        m = clf.modele.cpu()
        return m, m.features[-1]
    extracteur, _ = charger_extracteur(d["extracteur"])
    echelle, regression = clf.modele[0], clf.modele[1]
    lineaire = nn.Linear(regression.coef_.shape[1], regression.coef_.shape[0])
    with torch.no_grad():
        W = torch.tensor(regression.coef_ / echelle.scale_, dtype=torch.float32)
        lineaire.weight.copy_(W)
        lineaire.bias.copy_(torch.tensor(regression.intercept_, dtype=torch.float32) - W @ torch.tensor(echelle.mean_, dtype=torch.float32))
    reseau = nn.Sequential(extracteur, lineaire)
    couche = extracteur.features[-1]
    return reseau, couche


def _figure_gradcam(clf, chemins, y, pred, n=8):
    """Grad-CAM sur des erreurs du test (et des réussites s'il y a peu d'erreurs)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if clf.description["famille"] == "classique":
        return
    reseau, couche = reseau_pour_gradcam(clf)
    for p in reseau.parameters():
        p.requires_grad_(True)
    rng = np.random.default_rng(GRAINE)
    erreurs = list(rng.permutation(np.flatnonzero(pred != y)))[:n]
    justes = list(rng.permutation(np.flatnonzero(pred == y)))[:n - len(erreurs)]
    transfo = transformation()
    fig, axes = plt.subplots(2, n // 2, figsize=(2.6 * n // 2, 6))
    for ax, i in zip(axes.ravel(), erreurs + justes):
        x = transfo(Image.open(chemins[i]).convert("RGB"))[None]
        carte = grad_cam(reseau, couche, x)
        ax.imshow(tp.superposer(tp.denormaliser(x[0]), carte))
        ax.set_title(f"{'ERREUR' if pred[i] != y[i] else 'juste'}\nréel {CLASSES[y[i]]}\nprédit {CLASSES[pred[i]]}", fontsize=7)
        ax.axis("off")
    fig.suptitle("Grad-CAM du modèle retenu sur le test (erreurs d'abord)", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTATS / "classification_gradcam_test.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="mesurer aussi le test final")
    lancer(test=parser.parse_args().test)
