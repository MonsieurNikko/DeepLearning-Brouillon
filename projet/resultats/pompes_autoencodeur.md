## Comparaison sur la validation

| Taille du code | Époques | Perte finale (train) | Seuil | Anomalies à temps | Anomalies tardives | Anomalies manquées | Fausses alertes | Fausses alertes/h | Coût mensuel (€) |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 30 | 0.281 | 741.320803833008 | 3 | 2 | 12 | 0 | 0.0 | 16647.06 |
| 4 | 60 | 0.2621 | 456.99053344726644 | 2 | 1 | 14 | 0 | 0.0 | 17764.71 |
| 8 | 30 | 0.1777 | 807.3779846191406 | 5 | 2 | 10 | 0 | 0.0 | 14411.76 |
| 8 | 60 | 0.1531 | 945.7325317382813 | 5 | 2 | 10 | 0 | 0.0 | 14411.76 |
| 16 | 30 | 0.1333 | 461.2447723388675 | 2 | 2 | 13 | 0 | 0.0 | 17764.71 |
| 16 | 60 | 0.059 | 615.2691711425782 | 2 | 2 | 13 | 0 | 0.0 | 17764.71 |

## Réglage retenu

code = 8, époques = 30

