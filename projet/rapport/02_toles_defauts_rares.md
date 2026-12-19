## Inspection des tôles et défauts rares

### Données et protocole

NEU-DET contient 1 800 photos de tôles, 300 pour chacun des six types de défaut : craquelures, inclusions, plaques, piqûres, calamine incrustée et rayures. Chaque photo est annotée avec le type du défaut et sa position. Nous avons découpé ces photos une seule fois, et toutes les méthodes utilisent ce découpage : 1 080 tôles pour l'entraînement, 120 pour la validation et 600 pour le test. Des vérifications automatiques (`projet/test_decoupage.py`) contrôlent qu'aucune photo n'apparaît dans deux parties. Tous les choix de cette section reposent sur les 120 tôles de validation. Les résultats sur le test sont dans la partie « Résultats sur le test et limites ».

Pour chaque tôle, l'usine a besoin de la position du défaut, qui dit à l'opérateur où regarder, et de son type, qui décide de la filière. Nous avons traité ces deux tâches séparément, puis comparé trois systèmes complets.

### Reconnaître le type

La référence sans deep learning décrit la texture de la photo par des mesures calculées à la main (motifs locaux et répartition des niveaux de gris), puis un classifieur SVM en déduit le type. Sur 12 réglages essayés, le meilleur reconnaît 119 tôles de validation sur 120.

Pour le deep learning, nous partons d'EfficientNet-B0, un réseau déjà entraîné sur des photos courantes. Sur 11 variantes essayées, deux reconnaissent les 120 tôles. À égalité, nous retenons la moins coûteuse à entraîner : elle garde les couches intermédiaires du réseau telles quelles, parce qu'elles décrivent des textures, et n'entraîne qu'un petit classifieur par-dessus.

Avec 180 photos par type, l'écart entre les deux méthodes est d'une tôle sur 120. Il grandit quand les photos manquent :

| Photos d'entraînement par type | Référence | Deep learning |
|---:|---:|---:|
| 10 | 84,2 % | 97,5 % |
| 30 | 94,2 % | 96,7 % |
| 100 | 97,5 % | 100,0 % |
| 180 | 99,2 % | 100,0 % |

Avec 10 photos par type, la référence se trompe sur 19 tôles de validation et le deep learning sur 3.

### Localiser les défauts

La référence signale les zones qui tranchent avec leur voisinage (méthode de l'écart au fond local). Elle n'apprend rien. Nous avons choisi ses quatre réglages parmi 144 combinaisons. Le détecteur de deep learning est YOLOv8n, un réseau déjà entraîné que nous avons réentraîné sur nos 1 080 tôles. Pour chaque zone qu'il signale, il donne un type et un score de confiance, et nous gardons les zones dont le score dépasse un seuil.

Nous réglons les deux méthodes de la même façon : nous retenons le réglage qui coûte le moins par tôle sur la validation, avec les coûts de la section précédente. Un défaut compte comme encadré quand une zone signalée le recouvre assez (indice de recouvrement d'au moins 0,3). Les 120 tôles de validation portent 274 défauts.

| Méthode | Défauts encadrés | Tôles sans aucune alerte | Coût par tôle |
|---|---:|---:|---:|
| Référence | 42,0 % | 0 sur 120 | 290 € |
| YOLO, seuil 0,10 (coût minimal) | 88,3 % | 0 sur 120 | 91 € |
| YOLO, seuil 0,24 (F1 maximal) | 71,5 % | 14 sur 120 | 330 € |

Au seuil retenu, YOLO encadre 242 défauts sur 274, contre 115 pour la référence. Il signale aussi 224 zones saines, soit 4 480 € de vérifications à 20 €, et aucune tôle ne part sans alerte. Le seuil qui maximise le F1 signale moins de zones saines, mais laisse passer 14 tôles défectueuses sur 120, soit 28 000 € à 2 000 € la tôle. Le coût par tôle passe de 91 € à 330 €.

La référence encadre 71 % des rayures, fines et nettes, et 11 % des plaques : une grande tache se confond avec son voisinage.

### Le système complet

Nous avons comparé trois systèmes sur la validation. Leur coût ajoute au coût de localisation 100 € par tôle signalée avec un mauvais type.

| Système | Localisation | Type | Tôles au mauvais type | Coût par tôle |
|---|---|---|---:|---:|
| Référence classique | Référence | Classifieur de référence | 1 sur 120 | 291,2 € |
| YOLO seul | YOLO | YOLO (sa zone la plus sûre) | 3 sur 120 | 93,2 € |
| Hybride (retenu) | YOLO | Classifieur deep learning | 0 sur 120 | 90,7 € |

Nous retenons l'hybride, le moins cher des trois. Son avance sur YOLO seul est de 2,50 € par tôle et tient à 3 tôles mal typées. L'écart avec la référence, environ 200 € par tôle, vient de la localisation.

### Défauts rares : 15 photos de craquelures

Nous avons choisi les craquelures avant toute expérience : c'est un défaut de structure, le moins contrasté des six, et aucune photo d'un autre type n'en contient. Il ne reste que 15 de leurs 180 photos d'entraînement. La validation et le test gardent toutes leurs craquelures, sinon le système ne pourrait plus être mesuré sur ce défaut.

Pour le type, la validation ne montre aucune perte. Avec 15 photos, la référence et le classifieur retenu reconnaissent les 20 craquelures de validation et n'appellent « craquelure » aucune autre tôle. Nous avons essayé trois solutions : donner plus de poids aux photos rares, les multiplier par rotations, miroirs et changements de contraste, et utiliser deux modèles de fondation (DINOv2 et CLIP). Les 20 configurations reconnaissent toutes les 20 craquelures, donc la validation ne les départage pas, et nous gardons le classifieur tel quel. Le deep learning reconnaissait déjà 97,5 % des tôles avec 10 photos par type. La validation ne compte que 20 craquelures, donc elle ne peut pas montrer une perte de moins de 5 points.

Pour la localisation, nous comparons trois YOLO : entraîné avec 180 craquelures, avec 15, et avec 15 craquelures montrées 8 fois à chaque passage. L'AP, entre 0 et 1, note la position et le type des zones que le détecteur appelle « craquelure ».

| Détecteur | Craquelures encadrées (sur 44) | AP craquelures | Défauts manqués (sur 274) | Fausses alertes | Coût par tôle |
|---|---:|---:|---:|---:|---:|
| Référence | 21 | sans objet | 159 | 152 | 290 € |
| YOLO, 180 craquelures | 34 | 0,343 | 32 | 224 | 91 € |
| YOLO, 15 craquelures | 40 | 0,257 | 19 | 391 | 97 € |
| YOLO, 15 craquelures montrées 8 fois | 32 | 0,347 | 30 | 228 | 88 € |

Avec 15 craquelures, YOLO encadre plus de craquelures (40 sur 44, contre 34), mais ses réponses sont moins sûres : l'AP tombe de 0,343 à 0,257 et il signale 391 zones saines au lieu de 224. Les 13 défauts encadrés en plus font gagner 2 600 €, les 167 fausses alertes en plus coûtent 3 340 €, et le coût monte de 6 € par tôle. Le nombre de défauts encadrés aurait fait choisir ce détecteur. Le coût le classe dernier des trois YOLO.

Montrer 8 fois chaque photo rare ramène l'AP à 0,347 et les fausses alertes à 228. Ce détecteur coûte 88 € par tôle et nous le retenons pour le scénario rare, bien qu'il encadre moins de craquelures (32 sur 44). Son avance de 3 € sur le YOLO entraîné avec toutes les photos tient à 2 défauts sur 274, trop peu pour dire qu'il est meilleur. Avec 15 ou 180 craquelures, YOLO coûte entre 88 € et 97 € par tôle, contre 290 € pour la référence.

Le système peut aussi montrer à l'opérateur les 5 cas passés les plus proches d'un défaut qu'il photographie. Avec 15 craquelures dans l'historique, les 5 cas proposés pour chacune des 20 craquelures de validation sont tous des craquelures.

Les tableaux complets sont dans `projet/resultats/classification.md`, `detection.md` et `defauts_rares.md`.
