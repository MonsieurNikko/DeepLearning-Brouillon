"""Maintenance des pompes : l'autoencodeur (deep learning), comparé à la référence PCA / Isolation Forest.

Ce script :
1. prépare les fenêtres avec les fonctions de pompes_donnees.py (même découpage que la référence) ;
2. entraîne l'autoencodeur sur le fonctionnement normal (enregistrement sans anomalie) ;
3. compare plusieurs réglages sur la VALIDATION, avec le même critère que la référence : le coût mensuel ;
4. sauvegarde les poids du meilleur réglage dans projet/sauvegardes/, pour les recharger sans réentraîner ;
5. écrit les scores de validation dans resultats/pompes_autoencodeur.json (clé "scores"), que lit
   pompes_comparaison.py.

Deux modes :
    uv run python projet/pompes_autoencodeur.py               entraîne, compare les réglages, sauvegarde
    uv run python projet/pompes_autoencodeur.py --recharger   recharge les poids sauvegardés, sans entraîner

Le test n'est jamais touché ici.
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from commun import tp, GRAINE, SAUVEGARDES, ecrire_resultats, RESULTATS
from pompes_donnees import decouper_skab, calculer_statistiques, preparer_partie
from pompes_alertes import choisir_seuil, evaluer_seuil

# Fichier des poids retenus
CHEMIN_POIDS = SAUVEGARDES / "pompes_autoencodeur.pt"


class AutoencodeurConv(nn.Module):
    """Autoencodeur convolutif, repris de l'étape 5 du TD 3 (seul changement : la taille du code est un paramètre)."""

    def __init__(self, canaux, code=8):
        super().__init__()
        # L'encodeur réduit la fenêtre (32 pas, canaux) à un code de (8 pas, `code` canaux)
        self.encodeur = nn.Sequential(
            nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(),   # longueur divisée par 2
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),       # encore divisée par 2
            nn.Conv1d(32, code, 3, padding=1))
        # Le décodeur reconstruit la fenêtre à partir de ce code
        self.decodeur = nn.Sequential(
            nn.ConvTranspose1d(code, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(16, canaux, 3, padding=1))

    def forward(self, x):                      # x : (lot, temps, canaux)
        code = self.encodeur(x.transpose(1, 2))
        return self.decodeur(code).transpose(1, 2)


def erreur_reconstruction(modele, X):
    """Score d'anomalie : une erreur quadratique moyenne par fenêtre (reprise du TD 3, TODO 7)."""
    appareil = next(modele.parameters()).device
    Xt = torch.as_tensor(X, dtype=torch.float32).to(appareil)
    with torch.no_grad():
        erreurs = ((modele(Xt) - Xt) ** 2).mean(dim=(1, 2))   # moyenne sur le temps et les capteurs
    return erreurs.cpu().numpy()


def calculer_scores(modele, donnees):
    """Un score par fenêtre, pour chaque expérience (même format que pompes_classiques.calculer_scores)."""
    scores = {}
    for nom, experience in donnees.items():
        scores[nom] = erreur_reconstruction(modele, experience["X"])
    return scores


def entrainer(X_train, code, epoques):
    """Entraîne un autoencodeur sur les fenêtres normales. La graine rend l'entraînement reproductible."""
    tp.fixer_graine(GRAINE)
    modele = AutoencodeurConv(X_train.shape[2], code=code)
    modele, pertes = tp.entrainer_autoencodeur(modele, X_train, epoques=epoques)
    return modele, pertes


def sauvegarder(modele, code, epoques, seuil, statistiques):
    """Enregistre les poids et tout ce qui permet de les réutiliser sans réentraîner."""
    moyenne, ecart_type = statistiques
    torch.save(
        {
            "etat": modele.state_dict(),            # les poids
            "code": code,                           # taille du code (pour recréer l'architecture)
            "epoques": epoques,
            "seuil": float(seuil),                  # seuil exact choisi sur la validation
            "graine": GRAINE,
            "capteurs": list(tp.SKAB_CAPTEURS),     # ordre des 8 canaux
            "moyenne": moyenne.tolist(),            # statistiques de normalisation (train seul)
            "ecart_type": ecart_type.tolist(),
        },
        CHEMIN_POIDS,
    )


def charger():
    """Recrée l'autoencodeur à partir des poids sauvegardés, sans réentraîner. Renvoie (modèle, sauvegarde)."""
    sauvegarde = torch.load(CHEMIN_POIDS, map_location="cpu")
    modele = AutoencodeurConv(len(sauvegarde["capteurs"]), code=sauvegarde["code"])
    modele.load_state_dict(sauvegarde["etat"])
    modele = modele.to(tp.appareil())
    return modele.eval(), sauvegarde


def scores_en_listes(scores, validation):
    """Convertit les scores en listes (format JSON), après avoir vérifié qu'il y en a un par fenêtre."""
    scores_json = {}
    for nom, valeurs in scores.items():
        # Un score fini par fenêtre, dans l'ordre des fenêtres de la validation
        assert len(valeurs) == len(validation[nom]["X"])
        assert np.isfinite(valeurs).all()
        scores_json[nom] = valeurs.tolist()
    return scores_json


def main(recharger=None):
    # Appelé par pipeline.py avec recharger=True/False ; lancé seul, on lit l'option --recharger
    if recharger is None:
        recharger = "--recharger" in sys.argv

    skab = tp.charger_skab()

    # Même découpage et mêmes statistiques que la référence : seuls les modèles changent
    parties = decouper_skab(skab)
    statistiques = calculer_statistiques(parties)
    train = preparer_partie(parties["train"], statistiques)
    validation = preparer_partie(parties["val"], statistiques)
    X_train = train["anomaly-free/anomaly-free"]["X"]

    if recharger:
        # Mode pipeline : pas d'entraînement, on recharge les poids et on recalcule les scores
        modele, sauvegarde = charger()
        scores = calculer_scores(modele, validation)
        bilan = evaluer_seuil(scores, validation, parties["val"], sauvegarde["seuil"])
        print(f"Poids rechargés (code={sauvegarde['code']}, époques={sauvegarde['epoques']}).")
        print(f"Coût mensuel sur la validation : {bilan['cout_mensuel']:.2f} €")
        retenu = {"code": sauvegarde["code"], "epoques": sauvegarde["epoques"], "bilan": bilan}
        (RESULTATS / "pompes_autoencodeur.json").write_text(
            json.dumps({"scores": scores_en_listes(scores, validation), "retenu": retenu},
                       indent=2, ensure_ascii=False, default=float),
            encoding="utf-8")
        return

    # Réglages comparés : taille du code (nombre de canaux) et nombre d'époques.
    # Ordre du plus simple au plus complexe : en cas d'égalité de coût, le premier de la liste est gardé
    # (code le plus petit, puis le moins d'époques, donc l'entraînement le moins long).
    configurations = []
    for code in (4, 8, 16):
        for epoques in (15, 30, 60):
            configurations.append((code, epoques))

    resultats = []
    meilleur = None

    for code, epoques in configurations:
        print(f"Autoencodeur : code={code}, époques={epoques}")

        debut = time.perf_counter()
        modele, pertes = entrainer(X_train, code, epoques)
        duree = time.perf_counter() - debut
        scores = calculer_scores(modele, validation)

        # Le seuil se choisit sur la validation, au coût le plus bas (comme pour la référence)
        bilan = choisir_seuil(scores, validation, parties["val"])

        resultats.append({
            "Taille du code": code,
            "Époques": epoques,
            "Entraînement (s)": round(duree, 1),
            "Perte finale (train)": round(pertes[-1], 4),
            "Seuil": bilan["seuil"],
            "Anomalies à temps": bilan["a_temps"],
            "Anomalies tardives": bilan["tardives"],
            "Anomalies manquées": bilan["manquees"],
            "Fausses alertes": bilan["fausses_alertes"],
            "Fausses alertes/h": round(bilan["fausses_alertes_par_heure"], 4),
            "Coût mensuel (€)": round(bilan["cout_mensuel"], 2),
        })
        print(f"Coût mensuel : {bilan['cout_mensuel']:.2f} €")

        # Strictement inférieur : en cas d'égalité, on garde la configuration déjà retenue (la plus simple)
        if meilleur is None or bilan["cout_mensuel"] < meilleur["bilan"]["cout_mensuel"]:
            meilleur = {"code": code, "epoques": epoques, "duree": duree, "bilan": bilan,
                        "modele": modele, "scores": scores}

    # Sauvegarde du meilleur réglage, sans réentraînement après la sélection
    sauvegarder(meilleur["modele"], meilleur["code"], meilleur["epoques"], meilleur["bilan"]["seuil"], statistiques)

    # Vérification : le modèle rechargé donne exactement les mêmes scores, sans réentraînement
    recharge, _ = charger()
    scores_recharges = calculer_scores(recharge, validation)
    for nom in meilleur["scores"]:
        np.testing.assert_allclose(meilleur["scores"][nom], scores_recharges[nom], rtol=1e-4, atol=1e-6)
    print("Rechargement vérifié : scores identiques.")

    retenu = {
        "code": meilleur["code"],
        "epoques": meilleur["epoques"],
        "graine": GRAINE,
        "duree_entrainement_s": meilleur["duree"],
        "bilan": meilleur["bilan"],
    }
    chemin = ecrire_resultats(
        "pompes_autoencodeur",
        {
            "Comparaison sur la validation": resultats,
            "Réglage retenu": f"code = {meilleur['code']}, époques = {meilleur['epoques']}",
        },
        {
            # La clé "scores" est lue telle quelle par pompes_comparaison.py
            "scores": scores_en_listes(meilleur["scores"], validation),
            "comparaison": resultats,
            "retenu": retenu,
        },
    )
    print("Résultats :", chemin)


if __name__ == "__main__":
    main()
