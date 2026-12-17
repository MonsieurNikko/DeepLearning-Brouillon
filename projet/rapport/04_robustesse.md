## Robustesse en conditions dégradées

Sur la ligne, la caméra ne verra pas toujours aussi bien que sur les photos de NEU-DET : la mise au point peut dériver, l'éclairage baisser ou saturer, le capteur devenir bruité. Nous avons appliqué ces dégradations aux images de test et mesuré le système tel quel, sans rien régler de nouveau. Toutes les tôles du test ont au moins un défaut, donc une tôle « sans alerte » est un défaut qui part chez le client.

| Dégradation | Type de défaut reconnu | Défauts localisés | Tôles sans alerte | Coût par tôle |
|---|---|---|---|---|
| Aucune | 99,8 % | 88,1 % | 6 / 600 | 113 € |
| Flou (mise au point) | 87,5 % | 63,4 % | 0 / 600 | 202 € |
| Sous-éclairage | 99,5 % | 86,5 % | 11 / 600 | 132 € |
| Sur-éclairage (saturé) | 96,3 % | 88,4 % | 5 / 600 | 110 € |
| Bruit du capteur | 72,7 % | 43,7 % | 172 / 600 | 716 € |

L'éclairage change peu de chose (132 € et 110 € par tôle, contre 113 € sans dégradation). Le flou fait rater plus de zones, mais chaque tôle défectueuse reçoit encore une alerte. Avec un capteur bruité, 172 tôles défectueuses sur 600 passent sans aucune alerte et le coût par tôle est multiplié par six (716 € au lieu de 113 €). Dans ce cas, la méthode sans deep learning coûte même moins cher (404 € par tôle). Si l'usine déploie le système, elle doit donc contrôler régulièrement le bruit de la caméra.
