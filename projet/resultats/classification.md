## Validation : toutes les configurations

| méthode | accuracy (val) |
|---|---|
| EfficientNet-B0 gelé, activations basses (features[:6]) + régression logistique (C = 10.0) | 100.0 % |
| EfficientNet-B0 fine-tuné, 2 étage(s) dégelé(s), 8 époques | 100.0 % |
| LBP + histogramme + SVM (C = 10) | 99.2 % |
| LBP + histogramme + SVM (C = 100) | 99.2 % |
| EfficientNet-B0 gelé (dernière couche) + régression logistique (C = 1.0) | 99.2 % |
| EfficientNet-B0 gelé (dernière couche) + régression logistique (C = 10.0) | 99.2 % |
| EfficientNet-B0 gelé, activations basses (features[:6]) + régression logistique (C = 0.1) | 99.2 % |
| EfficientNet-B0 gelé, activations basses (features[:6]) + régression logistique (C = 1.0) | 99.2 % |
| EfficientNet-B0 gelé (dernière couche) + régression logistique (C = 0.01) | 98.3 % |
| EfficientNet-B0 gelé (dernière couche) + régression logistique (C = 0.1) | 98.3 % |
| EfficientNet-B0 gelé, activations basses (features[:6]) + régression logistique (C = 0.01) | 98.3 % |
| EfficientNet-B0 fine-tuné, 0 étage(s) dégelé(s), 8 époques (non sauvegardé) | 97.5 % |
| EfficientNet-B0 fine-tuné, 1 étage(s) dégelé(s), 8 époques (non sauvegardé) | 97.5 % |
| HOG + LBP + SVM (C = 10) | 96.7 % |
| HOG + LBP + SVM (C = 100) | 96.7 % |
| LBP + histogramme + SVM (C = 1) | 96.7 % |
| HOG + LBP + histogramme + SVM (C = 10) | 96.7 % |
| HOG + LBP + histogramme + SVM (C = 100) | 96.7 % |
| HOG + LBP + histogramme + SVM (C = 1) | 95.0 % |
| HOG + LBP + SVM (C = 1) | 93.3 % |
| HOG + histogramme + SVM (C = 10) | 91.7 % |
| HOG + histogramme + SVM (C = 100) | 91.7 % |
| HOG + histogramme + SVM (C = 1) | 90.0 % |

## Retenus sur la validation

- Référence classique : LBP + histogramme + SVM (C = 10)
- Deep learning : EfficientNet-B0 gelé, activations basses (features[:6]) + régression logistique (C = 10.0)

## Validation : courbe d'apprentissage (meilleur réglage pour chaque taille)

| images par type | référence classique (val) | embeddings effnet_bas + rég. logistique (val) |
|---|---|---|
| 10 | 84.2 % | 97.5 % |
| 30 | 94.2 % | 96.7 % |
| 100 | 97.5 % | 100.0 % |
| 180 | 99.2 % | 100.0 % |

## Figure : courbe d'apprentissage

![courbe](classification_courbe.png)

## Test (mesuré une seule fois)

| méthode | accuracy (test) | erreurs |
|---|---|---|
| Référence : LBP + histogramme + SVM (C = 10) | 98.2 % [96.7 ; 99.0] | 11/600 |
| Deep : EfficientNet-B0 gelé, activations basses (features[:6]) + régression logistique (C = 10.0) | 99.8 % [99.1 ; 100.0] | 1/600 |

## Test : type par type

| type | rappel référence | rappel deep | précision deep |
|---|---|---|---|
| crazing | 100.0 % | 100.0 % | 100.0 % |
| inclusion | 97.0 % | 99.0 % | 100.0 % |
| patches | 98.0 % | 100.0 % | 100.0 % |
| pitted_surface | 99.0 % | 100.0 % | 100.0 % |
| rolled-in_scale | 100.0 % | 100.0 % | 100.0 % |
| scratches | 95.0 % | 100.0 % | 99.0 % |

## Test : confusions du modèle retenu

| type réel | prédit | nombre |
|---|---|---|
| inclusion | scratches | 1 |

## Figures

![matrice de confusion](classification_confusion_test.png)

![Grad-CAM](classification_gradcam_test.png)

## Coût de calcul

- Inférence, modèle retenu (deep) : 3.9 ms par image, lecture de l'image comprise (réseau sur mps) ; prédictions identiques à celles du pipeline sur 600/600 images.
- Inférence, référence classique : 15.3 ms par image, lecture de l'image comprise (CPU) ; prédictions identiques à celles du pipeline sur 600/600 images.

