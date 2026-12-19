## Hypothèses de coût (par tôle)

- defaut_non_vu : 2000 €
- zone_manquee : 200 €
- fausse_alerte : 20 €
- mauvais_type : 100 €

## Validation : localisation (IoU ≥ 0,3, type ignoré)

| méthode | précision | rappel | tôles sans alerte | coût par tôle |
|---|---|---|---|---|
| Référence : écart au fond local (flou 5, seuil 2.0 écarts-types, fermeture 9, aire 400 px) | 43.1 % | 42.0 % | 0/120 | 290 € |
| YOLOv8n, seuil de confiance 0.10 (coût minimal) | 51.9 % | 88.3 % | 0/120 | 91 € |
| YOLOv8n, seuil 0.24 (F1 maximal, pour comparaison) | 77.2 % | 71.5 % | 14/120 | 330 € |

## Validation : mAP@0,5 de YOLO par type

| type | AP@0,5 |
|---|---|
| crazing | 0.343 |
| inclusion | 0.756 |
| patches | 0.964 |
| pitted_surface | 0.833 |
| rolled-in_scale | 0.464 |
| scratches | 0.852 |
| moyenne | 0.702 |

## Validation : qui donne le type de la tôle ?

| source du type | type juste (val) |
|---|---|
| détecteur seul (classe de la boîte la plus sûre) | 97.5 % |
| classifieur de la partie 1 | 100.0 % |

## Validation : coût de bout en bout des systèmes complets

| système | coût de localisation par tôle | tôles signalées avec un mauvais type | coût de bout en bout par tôle |
|---|---|---|---|
| Référence classique (fond local + classifieur classique) | 290.3 € | 1/120 | 291.2 € |
| YOLO seul | 90.7 € | 3/120 | 93.2 € |
| Hybride (YOLO + classifieur de la partie 1) (retenu : coût minimal) | 90.7 € | 0/120 | 90.7 € |

## Coût de calcul

- Entraînement YOLO : 1375 s sur CPU (60 époques, 256 px).

