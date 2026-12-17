# AGENTS.md

Dépôt brouillon du projet Usine 4.0 (sujet : `projet/SUJET.md`). Ce fichier, `CLAUDE.md` et `docs/agents/` restent sur le brouillon et ne sont jamais poussés sur le dépôt officiel.

## Suivre les TD

Avant de coder une issue, ouvrir les TD des membres dans `<prenom_nom>/` et repartir de ce qu'ils ont fait :
- tôles, classification : `tp1_vision.py`
- tôles, localisation : `tp2_detection.py`
- pompes (SKAB) : `tp3_series_temporelles.py`

Recopier les fonctions utiles dans `projet/` avec un commentaire qui dit d'où elles viennent. Ne jamais les importer depuis un dossier de TD (sujet, « Données et outils »). Les fonctions de `outils/tp_utils.py` s'utilisent directement.

## Règles du sujet à ne jamais casser

- Tout choix (modèle, réglage, seuil) se fait sur la validation. Le test ne sert qu'une fois, au passage final (issue dédiée). Le test de NEU-DET a déjà été consulté une fois le 15/12 : ne pas le relancer pour décider quoi que ce soit.
- SKAB : découpage dans le temps, statistiques et seuils calculés sur l'entraînement seul.
- Seuils tirés des coûts de `projet/commun.py`, pas du meilleur F1.
- Ne pas toucher à `outils/`, `pyproject.toml`, `uv.lock`.

## Modes de travail

Avant chaque issue, l'agent rappelle en une phrase le but de l'issue, puis pose cette question et attend la réponse avant de faire quoi que ce soit :

> Quel mode pour cette issue ?
> 1. **Apprentissage** (par défaut) : je te guide pas à pas, c'est toi qui écris le code. Tu comprends tout et tu sauras l'expliquer à l'oral.
> 2. **Fait** : j'écris le code, simple et commenté, puis tu le relis et tu dois le comprendre avant de committer.

Sans réponse claire : mode apprentissage.

### Mode apprentissage (défaut)
- L'agent n'écrit pas le code de l'issue. Il explique le but, découpe en petites
  étapes, pose des questions et donne des indices. Mots simples, messages courts,
  un exemple concret de ce qu'on met dans chaque variable.
- Il peut montrer un court exemple sur un autre cas, jamais la solution de l'issue.
- Il relit le code écrit par l'étudiant et pointe les erreurs (fichier, ligne, pourquoi).
- Fin de tâche : l'étudiant sait expliquer chaque ligne avec ses mots.

### Mode fait
- L'agent écrit le code de l'issue.
- Le minimum qui marche, dans cet ordre : ce qui existe déjà dans `projet/` ou
  `outils/tp_utils.py`, puis la bibliothèque standard, puis les dépendances de
  `pyproject.toml`. Pas de nouvelle dépendance, pas de classe ni de fonction
  « pour plus tard », le diff le plus court.
- Exception : les boucles s'écrivent en entier sur plusieurs lignes,
  pas de compréhension de liste ni de boucle en une ligne.
- Code commenté en français : ce que fait chaque partie et pourquoi (sujet, « Usage des outils d'IA »).
- L'étudiant relit et comprend avant de committer. L'usage est noté
  pour la ligne IA du README et du rapport.

## Rédaction (issues, commits, comptes rendus, README, rapport)

Tout texte lu par quelqu'un passe par deux skills, dans cet ordre, avant d'être committé ou publié :
1. `humanizer` (https://github.com/blader/humanizer)
2. `no-ai-slop` (https://github.com/petergyang/no-ai-slop)

Pour les installer, copier le dossier qui contient `SKILL.md` (la racine du dépôt pour humanizer, `skills/no-ai-slop/` pour no-ai-slop) dans le dossier de skills de son agent : `~/.claude/skills/<nom>/` pour Claude Code, `~/.codex/skills/<nom>/` pour Codex. Si un skill n'est pas installé, l'agent le dit et applique au moins les règles ci-dessous.

Phrases courtes et précises, avec des chiffres quand il y en a. À éviter : les tirets longs, le gras partout, les listes de trois par réflexe, « non seulement… mais aussi », les phrases de conclusion qui répètent, les mots creux (« crucial », « robuste », « essentiel », « en somme »). Pas de mention d'outil ni d'agent dans les issues et les commits.

## Agent skills

### Issue tracker

Issues GitHub en double : brouillon (MonsieurNikko/DeepLearning-Brouillon) pour travailler, officiel (birdyy667/Projet-deep-learning-applique) pour le rendu. See `docs/agents/issue-tracker.md`.

### Triage labels

Deux états seulement : `ready` / `not-ready` (+ `wontfix` natif de GitHub). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context. See `docs/agents/domain.md`.
