## Scénario

- Classe rare : crazing, réduite à 15 images d'entraînement (sur 180) ; validation (20 images) et test (100) intacts.
- Images rares gardées : crazing_140, crazing_146, crazing_181, crazing_189, crazing_219, crazing_32, crazing_60, crazing_63, crazing_98, crazing_251, crazing_260, crazing_268, crazing_275, crazing_286, crazing_294

## Validation : classifieur, avant et après solutions (scénario rare)

| système | configuration | accuracy (val) | rappel crazing (val) | précision crazing (val) |
|---|---|---|---|---|
| Référence classique, sans solution | descripteurs de texture (référence sans deep learning) (C = 10) | 99.2 % | 20/20 | 100.0 % |
| Référence classique, meilleure solution | descripteurs de texture (référence sans deep learning) (C = 10) | 99.2 % | 20/20 | 100.0 % |
| Deep (partie 1), sans solution | EfficientNet-B0, activations basses (retenu en partie 1) (C = 10.0) | 100.0 % | 20/20 | 100.0 % |
| Deep, meilleure solution | EfficientNet-B0, activations basses (retenu en partie 1) (C = 10.0) | 100.0 % | 20/20 | 100.0 % |

## Validation : effet de chaque solution

| représentation | rééquilibrage | augmentation | C | accuracy (val) | rappel crazing (val) |
|---|---|---|---|---|---|
| descripteurs de texture (référence sans deep learning) | non | non | 10 | 99.2 % | 20/20 |
| descripteurs de texture (référence sans deep learning) | non | oui | 10 | 99.2 % | 20/20 |
| descripteurs de texture (référence sans deep learning) | oui | non | 10 | 98.3 % | 20/20 |
| descripteurs de texture (référence sans deep learning) | oui | oui | 10 | 99.2 % | 20/20 |
| EfficientNet-B0, activations basses (retenu en partie 1) | non | non | 10.0 | 100.0 % | 20/20 |
| EfficientNet-B0, activations basses (retenu en partie 1) | non | oui | 0.1 | 99.2 % | 20/20 |
| EfficientNet-B0, activations basses (retenu en partie 1) | oui | non | 10.0 | 100.0 % | 20/20 |
| EfficientNet-B0, activations basses (retenu en partie 1) | oui | oui | 0.1 | 99.2 % | 20/20 |
| EfficientNet-B0, dernière couche | non | non | 10.0 | 99.2 % | 20/20 |
| EfficientNet-B0, dernière couche | non | oui | 10.0 | 100.0 % | 20/20 |
| EfficientNet-B0, dernière couche | oui | non | 1.0 | 99.2 % | 20/20 |
| EfficientNet-B0, dernière couche | oui | oui | 10.0 | 100.0 % | 20/20 |
| DINOv2 ViT-S/14 (foundation model, images seules) | non | non | 10.0 | 100.0 % | 20/20 |
| DINOv2 ViT-S/14 (foundation model, images seules) | non | oui | 0.1 | 100.0 % | 20/20 |
| DINOv2 ViT-S/14 (foundation model, images seules) | oui | non | 10.0 | 100.0 % | 20/20 |
| DINOv2 ViT-S/14 (foundation model, images seules) | oui | oui | 0.1 | 100.0 % | 20/20 |
| CLIP ViT-B/32 (foundation model, images et textes) | non | non | 10.0 | 100.0 % | 20/20 |
| CLIP ViT-B/32 (foundation model, images et textes) | non | oui | 10.0 | 100.0 % | 20/20 |
| CLIP ViT-B/32 (foundation model, images et textes) | oui | non | 10.0 | 100.0 % | 20/20 |
| CLIP ViT-B/32 (foundation model, images et textes) | oui | oui | 1.0 | 100.0 % | 20/20 |

## Validation : recherche de défauts similaires (précision à 5)

| représentation | P@5 moyenne (complet) | P@5 crazing (complet) | P@5 moyenne (rare) | P@5 crazing (rare) |
|---|---|---|---|---|
| descripteurs de texture (référence sans deep learning) | 0.917 | 1.0 | 0.913 | 0.96 |
| EfficientNet-B0, activations basses (retenu en partie 1) | 0.977 | 1.0 | 0.98 | 1.0 |
| EfficientNet-B0, dernière couche | 0.978 | 1.0 | 0.975 | 0.97 |
| DINOv2 ViT-S/14 (foundation model, images seules) | 0.982 | 1.0 | 0.978 | 0.97 |
| CLIP ViT-B/32 (foundation model, images et textes) | 0.993 | 0.99 | 0.99 | 0.97 |

## Validation : détecteurs

| détecteur | seuil (val) | rappel de localisation crazing (val) | AP@0,5 crazing (val, type compris) | type juste par le détecteur seul, tôles crazing (val) | rappel tous types (val) | coût par tôle (val) |
|---|---|---|---|---|---|---|
| YOLO complet | 0.10 | 77.3 % | 0.343 | 100.0 % | 88.3 % | 91 € |
| YOLO rare | 0.10 | 90.9 % | 0.257 | 100.0 % | 93.1 % | 97 € |
| YOLO rare_sur | 0.12 | 72.7 % | 0.347 | 100.0 % | 89.1 % | 88 € |
| retenu pour le scénario rare : YOLO rare_sur |  |  |  |  |  |  |

## Test (mesuré une seule fois) : type de défaut

| système | accuracy (test) | rappel crazing (test) | précision crazing (test) |
|---|---|---|---|
| Deep, toutes les images (cible) | 99.8 % | 100/100 (100.0 % [96.3 ; 100.0]) | 100.0 % |
| Référence classique, 15 images rares, sans solution | 98.0 % | 98/100 (98.0 % [93.0 ; 99.4]) | 100.0 % |
| Référence classique, 15 images rares, meilleure solution | 98.0 % | 98/100 (98.0 % [93.0 ; 99.4]) | 100.0 % |
| Deep, 15 images rares, sans solution | 99.8 % | 100/100 (100.0 % [96.3 ; 100.0]) | 100.0 % |
| Deep, 15 images rares, meilleure solution | 99.8 % | 100/100 (100.0 % [96.3 ; 100.0]) | 100.0 % |

## Test : localisation

| détecteur | rappel de localisation crazing (test) | AP@0,5 crazing (test) | type juste par le détecteur seul, tôles crazing | tôles crazing sans alerte | coût par tôle crazing | coût par tôle, tous types |
|---|---|---|---|---|---|---|
| YOLO complet | 61.3 % | 0.374 | 89.0 % | 5/100 | 291 € | 113 € |
| YOLO rare | 80.9 % | 0.164 | 94.0 % | 1/100 | 219 € | 98 € |
| YOLO rare_sur (retenu) | 69.6 % | 0.206 | 98.0 % | 1/100 | 200 € | 97 € |

## Test : recherche de défauts similaires (précision à 5)

| représentation | P@5 moyenne (complet) | P@5 crazing (complet) | P@5 moyenne (rare) | P@5 crazing (rare) |
|---|---|---|---|---|
| descripteurs de texture (référence sans deep learning) | 0.94 | 0.998 | 0.929 | 0.914 |
| EfficientNet-B0, activations basses (retenu en partie 1) | 0.991 | 1.0 | 0.991 | 1.0 |
| EfficientNet-B0, dernière couche | 0.984 | 1.0 | 0.983 | 0.996 |
| DINOv2 ViT-S/14 (foundation model, images seules) | 0.993 | 1.0 | 0.99 | 0.97 |
| CLIP ViT-B/32 (foundation model, images et textes) | 0.992 | 0.996 | 0.988 | 0.97 |

## Test : sensibilité, si chacun des types était le défaut rare (rappel de ce type)

| type rendu rare | référence : 180 images | référence : 15, sans solution | référence : 15, avec solution | référence : solution choisie (val) | deep : 180 images | deep : 15, sans solution | deep : 15, avec solution | deep : solution choisie (val) |
|---|---|---|---|---|---|---|---|---|
| crazing | 100/100 | 98/100 | 98/100 | aucune (C = 10) | 100/100 | 100/100 | 100/100 | aucune (C = 10.0) |
| inclusion | 97/100 | 60/100 | 84/100 | augmentation (C = 1) | 99/100 | 93/100 | 97/100 | augmentation (C = 0.01) |
| patches | 98/100 | 83/100 | 93/100 | augmentation (C = 10) | 100/100 | 100/100 | 100/100 | aucune (C = 10.0) |
| pitted_surface | 99/100 | 78/100 | 81/100 | augmentation (C = 10) | 100/100 | 98/100 | 98/100 | aucune (C = 1.0) |
| rolled-in_scale | 100/100 | 98/100 | 98/100 | aucune (C = 10) | 100/100 | 100/100 | 100/100 | aucune (C = 10.0) |
| scratches | 95/100 | 65/100 | 77/100 | augmentation (C = 1) | 100/100 | 97/100 | 95/100 | aucune (C = 1.0) |

