"""Commande unique du projet : relance tout, des données jusqu'aux résultats.

    uv run python projet/pipeline.py                  validation seulement, repart des sauvegardes
    uv run python projet/pipeline.py --reentrainer    refait aussi les entraînements
    uv run python projet/pipeline.py --test           ajoute la mesure sur le test (UNE seule fois, voir #16)

Ordre : tôles (classification, détection), défauts rares, pompes (données, références, autoencodeur,
comparaison), robustesse. Chaque étape écrit ses résultats dans projet/resultats/.
"""
import argparse

from commun import Chrono


def lancer_toles(reentrainer, test):
    """Partie 1 : type du défaut (classification), puis localisation (détection)."""
    import classification
    import detection

    classification.lancer(reentrainer=reentrainer, test=test)
    # La détection relit elle-même le classifieur retenu en classification (resultats/classification.json)
    detection.lancer(reentrainer=reentrainer, test=test)


def lancer_defauts_rares(reentrainer, test):
    """Partie 2 : défaut rare réduit à 15 images, et solutions pour le rattraper."""
    import defauts_rares

    defauts_rares.lancer(reentrainer=reentrainer, test=test)


def lancer_pompes(reentrainer):
    """Partie 3 : pompes (SKAB). Les scores de validation de chaque méthode sont écrits dans resultats/."""
    import pompes
    import pompes_autoencodeur
    import pompes_classiques
    import pompes_comparaison
    import pompes_donnees

    pompes.main()                # description des expériences
    pompes_donnees.main()        # découpage, normalisation, fenêtres
    pompes_classiques.main()     # références PCA et Isolation Forest
    # Par défaut, l'autoencodeur est rechargé depuis projet/sauvegardes/ ; --reentrainer le réentraîne
    pompes_autoencodeur.main(recharger=not reentrainer)
    pompes_comparaison.main()    # autoencodeur contre références, expérience par expérience


def lancer_robustesse():
    """Facultatif dans le sujet : le système d'inspection figé, sur des images dégradées."""
    import robustesse

    robustesse.lancer()


def main():
    parser = argparse.ArgumentParser(description="Relance le pipeline du projet Usine 4.0.")
    parser.add_argument("--reentrainer", action="store_true", help="refaire les entraînements")
    parser.add_argument("--test", action="store_true", help="mesurer aussi le test (une seule fois, passage final)")
    args = parser.parse_args()

    if args.test:
        print("ATTENTION : le test est mesuré. Ne le faire qu'une fois, avec tous les choix figés.")

    with Chrono("tôles : classification et détection"):
        lancer_toles(args.reentrainer, args.test)
    with Chrono("défauts rares"):
        lancer_defauts_rares(args.reentrainer, args.test)
    with Chrono("pompes"):
        lancer_pompes(args.reentrainer)
    # La robustesse mesure toujours sur le test : on ne la lance qu'au passage final
    if args.test:
        with Chrono("robustesse"):
            lancer_robustesse()


if __name__ == "__main__":
    main()
