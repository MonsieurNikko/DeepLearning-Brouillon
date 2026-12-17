# AGENTS.md

Dépôt brouillon du projet Usine 4.0 (sujet : `projet/SUJET.md`). Ce fichier et `docs/agents/` restent sur le brouillon et ne sont jamais poussés sur le dépôt officiel.

Points de départ : les TD des membres dans `<prenom_nom>/` (TD 3 pour les pompes). Recopier les fonctions dans `projet/`, ne pas les importer (sujet, « Données et outils »).

## Modes de travail

Avant chaque tâche, l'agent demande le mode et attend la réponse. Par défaut : apprentissage.

### Mode apprentissage (défaut)
- L'agent n'écrit pas le code de l'issue. Il explique le but, découpe en petites
  étapes, pose des questions et donne des indices (skill `apprendre-simple`).
- Il peut montrer un court exemple sur un autre cas, jamais la solution de l'issue.
- Il relit le code écrit par l'étudiant et pointe les erreurs (fichier, ligne, pourquoi).
- Fin de tâche : l'étudiant sait expliquer chaque ligne avec ses mots.

### Mode fait
- L'agent écrit le code de l'issue.
- Style ponytail : le minimum qui marche, outils du cours (`outils/tp_utils.py`,
  dépendances de `pyproject.toml`), pas d'abstraction.
- Exception : les boucles s'écrivent en entier sur plusieurs lignes,
  pas de compréhension de liste ni de boucle en une ligne.
- Code commenté en français : ce que fait chaque partie et pourquoi (sujet, « Usage des outils d'IA »).
- L'étudiant relit et comprend avant de committer. L'usage est noté
  pour la ligne IA du README et du rapport.

## Agent skills

### Issue tracker

Issues GitHub en double : brouillon (MonsieurNikko/DeepLearning-Brouillon) pour travailler, officiel (birdyy667/Projet-deep-learning-applique) pour le rendu. See `docs/agents/issue-tracker.md`.

### Triage labels

Deux états seulement : `ready` / `not-ready` (+ `wontfix` natif de GitHub). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context. See `docs/agents/domain.md`.
