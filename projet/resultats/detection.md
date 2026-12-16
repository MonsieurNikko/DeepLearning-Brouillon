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
| retenu : classifieur |  |

## Test (mesuré une seule fois) : localisation

| méthode | précision | rappel | tôles sans alerte | coût de localisation par tôle |
|---|---|---|---|---|
| Référence (écart au fond local) | 40.1 % | 38.9 % [36.4 ; 41.4] | 1/600 | 320 € |
| YOLOv8n | 51.6 % | 88.1 % [86.3 ; 89.7] | 6/600 | 113 € |

## Test : type par type

| type | défauts annotés | rappel YOLO | rappel référence | AP@0,5 YOLO | tôles mal typées |
|---|---|---|---|---|---|
| crazing | 230 | 61.3 % | 34.8 % | 0.374 | 0/100 |
| inclusion | 350 | 91.1 % | 33.7 % | 0.81 | 1/100 |
| patches | 313 | 97.8 % | 15.0 % | 0.947 | 0/100 |
| pitted_surface | 145 | 89.0 % | 64.1 % | 0.834 | 0/100 |
| rolled-in_scale | 202 | 89.1 % | 47.0 % | 0.481 | 0/100 |
| scratches | 187 | 97.3 % | 65.2 % | 0.922 | 0/100 |

## Test : système complet

- Localisation par YOLO (seuil 0.10), type donné par le classifieur.
- Tôles sans aucune alerte : 6/600 ; tôles signalées avec un mauvais type : 1/600.
- Coût moyen par tôle défectueuse : 113.5 € (localisation 113.3 €, type 0.2 €).
- mAP@0,5 (test) : 0.728.

## Figure

![exemples de détections sur le test](detection_exemples_test.png)

## Coût de calcul

- Entraînement YOLO : 1375 s sur CPU (60 époques, 256 px).

