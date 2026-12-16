"""Outils partagés par les quatre parties du pipeline du projet Usine 4.0.

On y trouve :
- les chemins (données, sauvegardes versionnées, résultats) ;
- les HYPOTHÈSES DE COÛT, écrites une seule fois ici : tous les seuils du projet en découlent ;
- de petites fonctions utilitaires (graine, chronomètre, intervalles de confiance, écriture des résultats).

Les fonctions fournies par le cours (`outils/tp_utils.py`) sont importées sous le nom `tp`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------------------------------
PROJET = Path(__file__).resolve().parent          # .../projet
RACINE = PROJET.parent                            # racine du dépôt (là où sont outils/, donnees/, ...)
sys.path.insert(0, str(RACINE / "outils"))
import tp_utils as tp  # noqa: E402  (import après la modification de sys.path, volontairement)

# Sauvegardes VERSIONNÉES (poids des modèles retenus, résultats des calculs longs) : c'est ce qui permet de
# relancer le pipeline en moins de 15 minutes sans tout réentraîner. modeles/, cache/ et sorties/ à la racine
# ne sont pas versionnés, d'où ce dossier propre au projet.
SAUVEGARDES = PROJET / "sauvegardes"
# Résultats produits à chaque exécution (tableaux, figures) : ce sont eux que cite le rapport.
RESULTATS = PROJET / "resultats"
for _d in (SAUVEGARDES, RESULTATS):
    _d.mkdir(exist_ok=True)

GRAINE = 0

# --------------------------------------------------------------------------------------------------
# Hypothèses de coût (en euros). Elles sont fixées AVANT de regarder les résultats, et les seuils en
# découlent. Ce sont des ordres de grandeur raisonnables pour une aciérie, à faire valider par l'usine :
# le pipeline les lit ici, il suffit de les changer pour recalculer tous les seuils.
# --------------------------------------------------------------------------------------------------
COUTS_TOLES = {
    # Tôle défectueuse sur laquelle le système ne signale RIEN : elle part chez le client (réclamation, tôle
    # refusée, renvoi et remplacement, image de marque).
    "defaut_non_vu": 2_000,
    # Tôle bien signalée, mais une zone défectueuse n'est pas encadrée : l'opérateur, qui contrôle les zones
    # signalées, la rate environ une fois sur dix (0,1 x 2 000 €).
    "zone_manquee": 200,
    # Zone signalée sans défaut : un opérateur va la vérifier pour rien (environ 5 minutes, ligne non arrêtée).
    "fausse_alerte": 20,
    # Tôle signalée avec le mauvais type de défaut : le tri vers la bonne filière (refonte, meulage,
    # déclassement) est à refaire à la main.
    "mauvais_type": 100,
}

COUTS_POMPES = {
    # Panne non anticipée : arrêt de la pompe en production, réparation en urgence, production perdue.
    "panne": 20_000,
    # Intervention préventive déclenchée à temps (on paye l'intervention, mais on évite la panne).
    "intervention": 1_000,
    # Fausse alerte : déplacement et diagnostic d'un technicien, environ deux heures à deux personnes.
    "fausse_alerte": 300,
    # Une alerte n'est « à temps » que si elle arrive dans ce délai (en secondes) après le début de l'anomalie.
    # Dans SKAB, la vanne se ferme en une minute environ : au-delà de deux minutes, on considère la panne
    # installée et l'intervention trop tardive.
    "delai_max_s": 120,
    # Fréquence supposée des anomalies en service réel, et durée de fonctionnement d'une pompe par mois :
    # elles servent à ramener le coût à un mois de service, où le fonctionnement normal domine très largement
    # (dans SKAB, une expérience dure 20 minutes et contient une anomalie, ce qui n'est pas représentatif).
    "anomalies_par_mois": 1,
    "heures_par_mois": 720,
}


# --------------------------------------------------------------------------------------------------
# NEU-DET : un seul découpage pour tout le projet, et le scénario « défaut rare »
# --------------------------------------------------------------------------------------------------
CLASSES = tp.NEU_CLASSES
N_VAL, N_TEST = 20, 100          # images par type en validation et en test (paramètres de tp.decoupage_neu)

# Classe rare : les craquelures. Choisie AVANT toute expérience, pour trois raisons :
# - une craquelure est un défaut structurel grave : c'est exactement le cas « rare et coûteux » qui inquiète l'usine ;
# - elle n'apparaît dans aucune image d'un autre type (contrairement aux inclusions, présentes dans 82 images de
#   rayures, de plaques...) : la réduire à 15 images est donc exact, pour le classifieur comme pour le détecteur ;
# - c'est le défaut le moins contrasté et aux contours les plus flous : un test exigeant.
CLASSE_RARE = "crazing"
N_RARE = 15


def decoupage_neu(rare: bool = False) -> dict:
    """{nom d'image : "train" / "val" / "test"} pour tout le projet (classification ET détection).

    Avec rare=True, seules N_RARE images de la classe rare restent dans l'entraînement : les autres en sont
    retirées (elles n'existent pas dans ce scénario). Validation et test gardent TOUTES leurs images, pour
    pouvoir mesurer ce que le système vaut sur ce défaut.
    """
    parties = tp.decoupage_neu(n_test_par_classe=N_TEST, n_val_par_classe=N_VAL, graine=GRAINE)
    if rare:
        gardees = set(images_rares_gardees())
        parties = {nom: p for nom, p in parties.items()
                   if not (p == "train" and nom.startswith(CLASSE_RARE) and nom not in gardees)}
    return parties


def images_rares_gardees(classe: str = CLASSE_RARE) -> list[str]:
    """Les N_RARE images d'entraînement de la classe rare conservées dans le scénario rare.

    Ce sont les premières du tirage de tp.charger_neu (graine fixe) : elles sont incluses dans les jeux à 30 ou
    100 images par type, ce qui rend les comparaisons emboîtées."""
    tr, ytr, *_ = tp.charger_neu(n_train_par_classe=N_RARE, n_val_par_classe=N_VAL, n_test_par_classe=N_TEST,
                                 graine=GRAINE)
    k = CLASSES.index(classe)
    return [p.stem for p, y in zip(tr, ytr) if y == k]


def jeux_neu(rare: bool = False, n_par_classe: int | None = None, classe_rare: str = CLASSE_RARE):
    """Chemins et étiquettes (type de défaut) de l'entraînement, de la validation et du test.

    n_par_classe limite l'entraînement à n images par type (courbe d'apprentissage) ; rare=True réduit la classe
    rare (par défaut CLASSE_RARE ; une autre pour l'analyse de sensibilité) à N_RARE images. Renvoie {"train": (chemins, y), "val": (...), "test": (...)}."""
    n = 10_000 if n_par_classe is None else n_par_classe
    tr, ytr, va, yva, te, yte, _ = tp.charger_neu(n_train_par_classe=n, n_val_par_classe=N_VAL,
                                                  n_test_par_classe=N_TEST, graine=GRAINE)
    if rare:
        gardees = set(images_rares_gardees(classe_rare))
        k = CLASSES.index(classe_rare)
        garder = [y != k or p.stem in gardees for p, y in zip(tr, ytr)]
        tr = [p for p, g in zip(tr, garder) if g]
        ytr = [y for y, g in zip(ytr, garder) if g]
    return {"train": (tr, np.asarray(ytr)), "val": (va, np.asarray(yva)), "test": (te, np.asarray(yte))}


# --------------------------------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------------------------------
def fixer_graine(graine: int = GRAINE) -> None:
    """Rend les tirages aléatoires (numpy, torch, random) reproductibles."""
    tp.fixer_graine(graine)


class Chrono:
    """Mesure la durée d'un bloc : `with Chrono("étape") as c: ...` puis `c.duree`."""

    def __init__(self, nom: str):
        self.nom = nom
        self.duree = 0.0

    def __enter__(self):
        self.debut = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.duree = time.perf_counter() - self.debut
        print(f"   [{self.nom} : {self.duree:.1f} s]")


def intervalle_wilson(succes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance à 95 % d'une proportion (méthode de Wilson, correcte même pour de petits n)."""
    if n == 0:
        return 0.0, 1.0
    p = succes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    demi = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, centre - demi)), float(min(1.0, centre + demi))


def pourcent(p: float, ic: tuple[float, float] | None = None) -> str:
    """Formate une proportion (et éventuellement son intervalle) en pourcentage lisible."""
    texte = f"{100 * p:.1f} %"
    if ic is not None:
        texte += f" [{100 * ic[0]:.1f} ; {100 * ic[1]:.1f}]"
    return texte


def tableau_md(lignes: list[dict]) -> str:
    """Transforme une liste de dictionnaires en tableau Markdown."""
    if not lignes:
        return "(aucune ligne)\n"
    colonnes = list(lignes[0])
    texte = "| " + " | ".join(colonnes) + " |\n|" + "---|" * len(colonnes) + "\n"
    for ligne in lignes:
        texte += "| " + " | ".join(str(ligne.get(c, "")) for c in colonnes) + " |\n"
    return texte


def ecrire_resultats(nom: str, sections: dict[str, str | list[dict]], donnees: dict | None = None) -> Path:
    """Écrit resultats/<nom>.md (lisible) et, si donné, resultats/<nom>.json (chiffres bruts)."""
    texte = ""
    for titre, contenu in sections.items():
        texte += f"## {titre}\n\n"
        texte += (tableau_md(contenu) if isinstance(contenu, list) else str(contenu).strip() + "\n") + "\n"
    chemin = RESULTATS / f"{nom}.md"
    chemin.write_text(texte, encoding="utf-8")
    if donnees is not None:
        (RESULTATS / f"{nom}.json").write_text(json.dumps(donnees, indent=2, ensure_ascii=False, default=float),
                                               encoding="utf-8")
    return chemin
