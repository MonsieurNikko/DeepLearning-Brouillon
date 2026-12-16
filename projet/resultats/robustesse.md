## Principe

Une caméra de ligne ne voit pas toujours aussi bien que les photos de NEU-DET : mise au point qui dérive,
éclairage qui baisse ou sature, capteur bruité. On applique ces dégradations aux images de TEST et on mesure le
système FIGÉ (mêmes modèles, mêmes seuils, choisis sur la validation) : aucune décision n'est prise ici, c'est
une mesure des limites. Les références sans deep learning sont mesurées de la même façon.

## Test : système figé sur images dégradées

| dégradation | type : deep | type : référence | localisation YOLO : rappel | YOLO : tôles sans alerte | YOLO : coût par tôle | référence : rappel | référence : coût par tôle |
|---|---|---|---|---|---|---|---|
| aucune | 99.8 % | 98.2 % | 88.1 % | 6/600 | 113 € | 38.9 % | 320 € |
| flou (mise au point, σ = 1,5 px) | 87.5 % | 16.7 % | 63.4 % | 0/600 | 202 € | 31.0 % | 401 € |
| sous-éclairage (x 0,6) | 99.5 % | 83.8 % | 86.5 % | 11/600 | 132 € | 38.7 % | 320 € |
| sur-éclairage (x 1,4, saturé) | 96.3 % | 65.3 % | 88.4 % | 5/600 | 110 € | 40.6 % | 331 € |
| bruit du capteur (σ = 12 niveaux) | 72.7 % | 20.7 % | 43.7 % | 172/600 | 716 € | 20.2 % | 404 € |

