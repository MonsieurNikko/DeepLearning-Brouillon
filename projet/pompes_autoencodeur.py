"""Maintenance des pompes : l'autoencodeur (deep learning), comparé à la référence PCA / Isolation Forest.

Ce script :
1. prépare les fenêtres avec les fonctions de pompes_donnees.py (même découpage que la référence) ;
2. entraîne l'autoencodeur sur le fonctionnement normal (enregistrement sans anomalie) ;
3. compare plusieurs réglages sur la VALIDATION, avec le même critère que la référence : le coût mensuel ;
4. sauvegarde les poids du meilleur réglage dans projet/sauvegardes/, pour les recharger sans réentraîner.

Le test n'est jamais touché ici.
"""
import torch
import torch.nn as nn
import numpy as np

from commun import tp, GRAINE, SAUVEGARDES, ecrire_resultats
from pompes_donnees import decouper_skab, calculer_statistiques, preparer_partie
from pompes_alertes import choisir_seuil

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


def sauvegarder(modele, code, epoques):
    """Enregistre les poids et le réglage qui permet de recréer le modèle."""
    torch.save(
        {"etat": modele.state_dict(), "code": code, "epoques": epoques, "canaux": len(tp.SKAB_CAPTEURS)},
        CHEMIN_POIDS,
    )


def charger():
    """Recrée l'autoencodeur à partir des poids sauvegardés, sans réentraîner."""
    sauvegarde = torch.load(CHEMIN_POIDS, map_location="cpu")
    modele = AutoencodeurConv(sauvegarde["canaux"], code=sauvegarde["code"])
    modele.load_state_dict(sauvegarde["etat"])
    return modele.eval()


def main():
    skab = tp.charger_skab()

    # Même découpage et mêmes statistiques que la référence : seuls les modèles changent
    parties = decouper_skab(skab)
    statistiques = calculer_statistiques(parties)
    train = preparer_partie(parties["train"], statistiques)
    validation = preparer_partie(parties["val"], statistiques)
    X_train = train["anomaly-free/anomaly-free"]["X"]

    # Réglages comparés : taille du code (nombre de canaux) et nombre d'époques
    configurations = []
    for code in (4, 8, 16):
        for epoques in (30, 60):
            configurations.append((code, epoques))

    resultats = []
    meilleur = None

    for code, epoques in configurations:
        print(f"Autoencodeur : code={code}, époques={epoques}")

        modele, pertes = entrainer(X_train, code, epoques)
        scores = calculer_scores(modele, validation)

        # Le seuil se choisit sur la validation, au coût le plus bas (comme pour la référence)
        bilan = choisir_seuil(scores, validation, parties["val"])

        resultats.append({
            "Taille du code": code,
            "Époques": epoques,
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

        if meilleur is None or bilan["cout_mensuel"] < meilleur["bilan"]["cout_mensuel"]:
            meilleur = {"code": code, "epoques": epoques, "bilan": bilan, "modele": modele, "scores": scores}

    # Sauvegarde du meilleur réglage
    sauvegarder(meilleur["modele"], meilleur["code"], meilleur["epoques"])

    # Vérification : le modèle rechargé donne exactement les mêmes scores, sans réentraînement
    recharge = charger()
    scores_recharges = calculer_scores(recharge, validation)
    for nom in meilleur["scores"]:
        np.testing.assert_allclose(meilleur["scores"][nom], scores_recharges[nom], rtol=1e-4, atol=1e-6)
    print("Rechargement vérifié : scores identiques.")

    chemin = ecrire_resultats(
        "pompes_autoencodeur",
        {
            "Comparaison sur la validation": resultats,
            "Réglage retenu": f"code = {meilleur['code']}, époques = {meilleur['epoques']}",
        },
        {
            "comparaison": resultats,
            "retenu": {"code": meilleur["code"], "epoques": meilleur["epoques"], "bilan": meilleur["bilan"]},
        },
    )
    print("Résultats :", chemin)


if __name__ == "__main__":
    main()
