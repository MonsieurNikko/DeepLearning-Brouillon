## Surveillance des pompes

### Données et méthodes

SKAB contient 35 expériences sur une pompe équipée de huit capteurs : vibrations, courant, pression, température, thermocouple, tension et débit. Une expérience est consacrée au fonctionnement normal. Elle constitue notre seul ensemble d'entraînement. Les 34 autres sont réparties entre 17 expériences de validation et 17 de test, en partageant chaque groupe d'anomalies. Les expériences restent entières et les mesures conservent leur ordre chronologique. Deux fenêtres voisines ne peuvent donc pas se retrouver dans des ensembles différents.

Nous calculons les moyennes et écarts-types des capteurs sur l'entraînement seul, puis les appliquons aux autres ensembles. Les fenêtres contiennent 32 mesures consécutives, avec un pas de quatre mesures. Le score est disponible à la fin de la fenêtre, sans utiliser de mesures futures.

Nous comparons deux méthodes classiques et un autoencodeur convolutif repris du TD 3. La PCA reconstruit les fenêtres en conservant une partie de leur variance ; une grande erreur de reconstruction indique un écart au fonctionnement normal. L'Isolation Forest repère les fenêtres atypiques à l'aide d'arbres. L'autoencodeur apprend à reconstruire les fenêtres normales et utilise l'erreur quadratique moyenne comme score d'anomalie. Après comparaison de six configurations classiques et neuf configurations de l'autoencodeur sur la validation, nous retenons la PCA à 80 % de variance comme référence et l'autoencodeur avec un code de 8 canaux et 30 époques. Ses poids sont sauvegardés et peuvent être rechargés sans entraînement.

### Règle d'alerte et résultats sur la validation

Pour chaque méthode, des fenêtres consécutives dépassant le seuil produisent une seule alerte. Une alerte est à temps si elle intervient pendant l'anomalie, moins de 120 secondes après son début. Une détection tardive ou manquée est comptée comme une panne non anticipée (20 000 €), contre 1 000 € pour une intervention préventive. Une fausse alerte coûte 300 €. Le coût mensuel estimé suppose une anomalie et 720 heures de fonctionnement par mois. Nous choisissons le seuil qui minimise ce coût sur la validation, parmi 101 quantiles des scores et le cas sans alerte. Les seuils restent ensuite fixés pour le test.

| Méthode | Seuil | À temps | Tardives | Manquées | Fausses alertes/h | Coût estimé par mois |
|---|---:|---:|---:|---:|---:|---:|---:|
| PCA | 341,54129 | 1 | 0 | 16 | 0 | 18 882,35 € |
| Isolation Forest | 0,70151 | 1 | 0 | 16 | 0 | 18 882,35 € |
| Autoencodeur | 807,377985 | 5 | 2 | 10 | 0 | 14 411,76 € |

Sur les 17 anomalies de validation, l'autoencodeur en détecte cinq à temps contre une pour la PCA. Le coût mensuel estimé baisse de 4 470,59 €, soit 23,7 % par rapport à la référence retenue. Le bilan par expérience montre toutefois des limites : dans `valve2/0`, l'autoencodeur alerte après 304 secondes, trop tard, alors que l'Isolation Forest alerte après 70 secondes. Dans `other/5`, les trois méthodes ne réagissent pas de la même façon : la PCA et l'autoencodeur alertent après 7 et 16 secondes, tandis que l'Isolation Forest manque l'anomalie.

Malgré ce gain, 12 anomalies sur 17 échappent encore au délai de 120 secondes avec l'autoencodeur. Aucune fausse alerte n'est observée sur les quelque 3,38 heures de fonctionnement normal de la validation, ce qui ne suffit pas pour garantir un faible taux de fausses alertes en usine. Nous retenons l'autoencodeur sur la base de cette validation, mais ces résultats ne justifient pas un déploiement autonome. L'évaluation finale devra confirmer ou infirmer l'amélioration sans modifier les seuils ni les réglages.

Les tableaux complets et les seuils exacts sont disponibles dans `projet/resultats/pompes_comparaison.md` et `pompes_comparaison.json`.

