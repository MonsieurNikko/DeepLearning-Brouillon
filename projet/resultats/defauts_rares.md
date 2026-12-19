## Scénario

- Classe rare : crazing, réduite à 15 images d'entraînement (sur 180) ; validation : 20 images.
- Images rares gardées : crazing_140, crazing_146, crazing_181, crazing_189, crazing_219, crazing_32, crazing_60, crazing_63, crazing_98, crazing_251, crazing_260, crazing_268, crazing_275, crazing_286, crazing_294

## Validation : classifieur, avant et après solutions (scénario rare)

| système | configuration | accuracy (val) | rappel crazing (val) | précision crazing (val) |
|---|---|---|---|---|
| Référence classique, sans solution | descripteurs de texture (référence sans deep learning) (C = 10) | 99.2 % | 20/20 | 100.0 % |
| Référence classique, meilleure solution | descripteurs de texture (référence sans deep learning) (C = 10) | 99.2 % | 20/20 | 100.0 % |
| Deep (partie 1), sans solution | EfficientNet-B0, activations basses (C = 10.0) | 100.0 % | 20/20 | 100.0 % |
| Deep, meilleure solution | EfficientNet-B0, activations basses (C = 10.0) | 100.0 % | 20/20 | 100.0 % |

## Validation : effet de chaque solution

| représentation | rééquilibrage | augmentation | C | accuracy (val) | rappel crazing (val) |
|---|---|---|---|---|---|
| descripteurs de texture (référence sans deep learning) | non | non | 10 | 99.2 % | 20/20 |
| descripteurs de texture (référence sans deep learning) | non | oui | 10 | 99.2 % | 20/20 |
| descripteurs de texture (référence sans deep learning) | oui | non | 10 | 98.3 % | 20/20 |
| descripteurs de texture (référence sans deep learning) | oui | oui | 10 | 99.2 % | 20/20 |
| EfficientNet-B0, activations basses | non | non | 10.0 | 100.0 % | 20/20 |
| EfficientNet-B0, activations basses | non | oui | 0.1 | 99.2 % | 20/20 |
| EfficientNet-B0, activations basses | oui | non | 10.0 | 100.0 % | 20/20 |
| EfficientNet-B0, activations basses | oui | oui | 0.1 | 99.2 % | 20/20 |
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
| EfficientNet-B0, activations basses | 0.977 | 1.0 | 0.98 | 1.0 |
| EfficientNet-B0, dernière couche | 0.978 | 1.0 | 0.975 | 0.97 |
| DINOv2 ViT-S/14 (foundation model, images seules) | 0.982 | 1.0 | 0.978 | 0.97 |
| CLIP ViT-B/32 (foundation model, images et textes) | 0.993 | 0.99 | 0.99 | 0.97 |

## Validation : détecteurs

| détecteur | seuil (val) | rappel de localisation crazing (val) | AP@0,5 crazing (val, type compris) | type juste par le détecteur seul, tôles crazing (val) | rappel tous types (val) | défauts manqués (val) | fausses alertes (val) | coût par tôle (val) |
|---|---|---|---|---|---|---|---|---|
| Référence : écart au fond local | sans objet | 47.7 % | sans objet | sans objet | 42.0 % | 159 | 152 | 290 € |
| YOLO complet | 0.10 | 77.3 % | 0.343 | 100.0 % | 88.3 % | 32 | 224 | 91 € |
| YOLO rare | 0.10 | 90.9 % | 0.257 | 100.0 % | 93.1 % | 19 | 391 | 97 € |
| YOLO rare_sur | 0.12 | 72.7 % | 0.347 | 100.0 % | 89.1 % | 30 | 228 | 88 € |
| retenu pour le scénario rare : YOLO rare_sur |  |  |  |  |  |  |  |  |

