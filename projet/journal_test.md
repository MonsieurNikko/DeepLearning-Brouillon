# Journal du test NEU-DET

Le test, ce sont 600 images (100 par type) que `tp.decoupage_neu()` met de côté. Le sujet demande de ne le mesurer
qu'une fois, à la fin. On note ici chaque lecture du test, c'est-à-dire chaque lancement du pipeline qui a mesuré
un modèle dessus.

## Lectures du test

| Date | Où | Ce qui a tourné | Trace |
|---|---|---|---|
| 10/12/2026, 13 h 16 à 13 h 22 | Dossier de TD de Simon, avant le dépôt du groupe | Pipeline complet, test compris | Dates des fichiers de résultats |
| 15/12/2026, 21 h 48 à 21 h 53 | Clone du dépôt du groupe, à partir des sauvegardes | Pipeline complet, test compris | Commit `4fc7ff5` (22 h 08) |

On a lu le test au moins deux fois avant le passage final, alors qu'on pensait ne l'avoir lu qu'une fois, le 15/12.

Les deux lectures donnent les mêmes chiffres. `detection.md`, `defauts_rares.md` et `robustesse.md` sont identiques
à l'octet près. `classification.md` ne diffère que par les lignes du temps d'inférence. Entre les deux lectures,
le code n'a changé que pour chronométrer l'inférence : aucun modèle, seuil ou coût n'a bougé.

Depuis le 15/12, `classification.md` et `robustesse.md` n'ont pas changé. On a régénéré `defauts_rares.md` et
`detection.md` le 19/12 sur la validation seule, pour y ajouter la référence de localisation et le choix du
système au coût : leurs tableaux du test restent dans le commit `4fc7ff5`. Le code ne lit plus le test qu'avec
l'option `--test` (commit `1dd556d`).

## Ce qu'on ne sait pas

L'ancien lanceur (`lancer.py`, jamais versionné) lisait le test par défaut. Il fallait `--sans-test` pour l'éviter.
Le 10/12, `robustesse.py`, `classification.py` et `defauts_rares.py` ont été modifiés entre 13 h 03 et 13 h 14.
Le pipeline a écrit deux caches à 13 h 10 et 13 h 12, donc il avait déjà tourné ce jour-là avant 13 h 16.
Le 15/12, un premier lancement a eu lieu vers 21 h 43. On ne sait pas combien de ces lancements ont lu le test,
ni s'il y en a eu avant le 10/12.

## Ce qui a été vu

| Fichier | Sur le test |
|---|---|
| `classification.md` | Référence 98,2 % (11 erreurs sur 600), deep 99,8 % (1 erreur). Rappel par type, matrice de confusion, Grad-CAM des erreurs. |
| `detection.md` | YOLO : rappel 88,1 %, 6 tôles sur 600 sans alerte, 113 € par tôle. Référence : rappel 38,9 %, 320 € par tôle. mAP@0,5 de 0,728 et résultats par type. |
| `defauts_rares.md` | Les trois variantes de YOLO : complet 113 €, rare 98 €, rare_sur 97 € par tôle. Rappel des craquelures du classifieur (100 sur 100), recherche de défauts similaires, sensibilité pour les six types. |
| `robustesse.md` | Flou, sous-éclairage, sur-éclairage et bruit du capteur sur les 600 images. Avec le bruit, 172 tôles sans alerte et 716 € par tôle. |

## Ce qui était fixé avant la première lecture connue

Les dates viennent des fichiers du dossier de TD de Simon et de ce qu'Ultralytics écrit dans les poids.

| Poids | Date notée dans le fichier | Images d'entraînement |
|---|---|---|
| `neu_yolo_complet.pt` | 09/12 à 16 h 25 | 1080 |
| `neu_yolo_rare.pt` | 09/12 à 16 h 44 | 915, dont 15 craquelures |
| `neu_yolo_rare_sur.pt` | 10/12 à 12 h 50 | 915, plus 105 copies des 15 craquelures |

- Les trois YOLO (YOLOv8n, 60 époques, 256 px, graine 0, CPU) datent d'avant la lecture du 10/12. Les fichiers
  n'ont pas changé depuis.
- Leurs trois jeux d'entraînement sont encore sur le disque de Simon. Ils contiennent exactement les images
  d'entraînement du découpage actuel, et aucune image de validation ou de test.
- `detection.py` n'a pas changé entre le 09/12 à 16 h 03, juste avant le premier entraînement, et le commit du
  15/12. Époques, taille, seuil d'IoU, suréchantillonnage et grille de la référence étaient fixés avant le premier
  résultat de YOLO. Le commit `1dd556d` n'a touché à aucun de ces réglages.
- `commun.py` (coûts, classe rare, graine) n'a pas changé depuis le 09/12 à 16 h 16.
- `neu_classifieur_finetune.pt` date du 09/12 à 16 h 09. Le classifieur retenu est un autre modèle, une régression
  logistique réentraînée à chaque lancement sur les images d'entraînement.

## Vérifications

Cette commande relance les quatre vérifications :

    uv run python -m unittest discover -s projet -p "test_decoupage.py" -v

Elles lisent seulement des noms d'images, des annotations et les informations enregistrées dans les poids, sans
mesurer de modèle sur le test. Le 19/12/2026, les quatre passent.

| Vérification | Ce qu'elle garantit |
|---|---|
| `test_chaque_image_dans_une_seule_partie` | Le classifieur et le détecteur rangent les 1800 images dans les mêmes parties : 1080 en entraînement, 120 en validation, 600 en test. |
| `test_scenario_rare_15_images` | Le scénario rare garde 15 craquelures à l'entraînement, les mêmes pour le classifieur et pour YOLO. La validation et le test restent complets. |
| `test_craquelures_absentes_des_autres_types` | Aucune des 3495 annotations des autres types n'est une craquelure. YOLO voit donc 15 images de craquelures, pas plus. |
| `test_poids_yolo` | Chaque poids YOLO a été entraîné sur le jeu de sa variante, avec les réglages du code, avant le 10/12 à 13 h 16. |

## Jusqu'au passage final

- La prochaine lecture du test sera le passage final (`--test`), lancé une seule fois quand tous les choix
  seront figés. On l'ajoutera au tableau du haut.
- `projet/robustesse.py` lit toujours le test. On ne le lance qu'au passage final.
- Les choix qui restent se font sur la validation. On a vu les trois variantes de YOLO sur le test : la variante
  retenue reste celle choisie sur la validation, rare_sur, à 88 € par tôle.
- Si quelqu'un réentraîne des poids, `test_poids_yolo` échoue. Il faut alors mettre ce journal à jour.
- Le rapport dira qu'on avait lu le test au moins deux fois avant le passage final.
