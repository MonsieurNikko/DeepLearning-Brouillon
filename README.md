# Projet deep learning appliqué (Usine 4.0)

Projet du module Applications et Modèles en IA, ING3 IA, CY Tech (enseignant : Franklin Brasa).

On étudie deux besoins d'une aciérie : l'inspection des tôles (NEU-DET) avec le cas des défauts rares, et la surveillance des pompes à partir de leurs capteurs (SKAB). Le sujet complet est dans [projet/SUJET.md](projet/SUJET.md).

## Membres du groupe

| Membre | GitHub | Dossier des TD |
|---|---|---|
| Emine Ould Agatt | EmineOA | `emine_ould_agatt/` |
| Anthusan Srikaran | Anthusan | `anthusan_srikaran/` |
| Simon Huang | Opthelf | `simon_huang/` |
| Duy Huynh | MonsieurNikko | `duy_huynh/` |
| Jalis Klingler | birdyy667 | `jalis_klingler/` |

## Installation

Il faut juste git et uv (uv installe lui même la bonne version de Python).

1. Installer uv (une fois par ordinateur, pas besoin d'être administrateur), puis fermer et rouvrir le terminal :

   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   # macOS et Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Cloner le dépôt et créer l'environnement :

   ```bash
   git clone https://github.com/birdyy667/Projet-deep-learning-applique
   cd Projet-deep-learning-applique
   uv sync
   ```

   `uv sync` installe exactement les versions de `uv.lock` (PyTorch en version CPU). On n'a rien ajouté au `pyproject.toml` du cours.

## Données

| Données | Pour quoi | Comment les obtenir |
|---|---|---|
| NEU-DET (défauts de surface d'acier, 6 types) | Inspection des tôles et défauts rares | À télécharger à la main sur Kaggle (voir plus bas) |
| SKAB (capteurs d'une pompe) | Maintenance des pompes | Rien à faire : téléchargé automatiquement au premier lancement par `tp.charger_skab()` |

Pour NEU-DET :

1. Se connecter à [Kaggle](https://www.kaggle.com) (compte gratuit) et chercher « NEU-DET ».
2. Prendre une version qui contient les images et les annotations `.xml`, sinon on n'a pas les boîtes pour la détection.
3. Décompresser l'archive dans `donnees/NEU/` à la racine du dépôt. Pas besoin de réorganiser les sous dossiers de l'archive, les images sont retrouvées toutes seules.

Pour vérifier que les images sont bien trouvées :

```bash
uv run python -c "import sys; sys.path.insert(0, 'outils'); import tp_utils as tp; print(len(tp.decoupage_neu()), 'images NEU trouvées')"
```

Ça doit afficher `1800 images NEU trouvées`. Si ça donne l'erreur « Aucune image NEU trouvée », c'est que le dossier n'est pas au bon endroit.

Les dossiers `donnees/`, `cache/`, `sorties/` et `modeles/` ne sont pas versionnés (voir `.gitignore`). Les sauvegardes dont le pipeline a besoin sont dans `projet/sauvegardes/`.

## Organisation du dépôt

```
README.md            ce fichier
projet/              le pipeline (fichiers .py), ses résultats et le rapport
    sauvegardes/     poids des modèles retenus et calculs longs
    resultats/       résultats écrits par le pipeline (.md et .json)
    rapport/         sections du rapport, assemblées dans projet/rapport.pdf
prenom_nom/          les TD de chaque membre, avec leurs .html dans __marimo__/
outils/              code fourni par le cours (non modifié)
```

## Lancer le pipeline

À compléter quand la commande unique sera prête (durée mesurée et où trouver les résultats).

## Usage des outils d'IA

À compléter à la fin du projet.
