# Rapport : comment on l'écrit

Le rendu est `projet/rapport.pdf`, 10 pages maximum, écrit pour la direction de l'usine.
Chaque section est un fichier à part, pour que deux personnes n'écrivent jamais dans le même fichier.
Le commentaire en haut de chaque fichier dit ce qu'il faut couvrir ; on le supprime quand la section est finie.

## Plan et budget de pages

| Fichier | Section | Pages | Issue |
|---|---|---|---|
| `00_resume.md` | Résumé pour la direction | 0,5 | #26 |
| `01_besoins_couts.md` | Les deux besoins et ce que coûte une erreur | 1 | #20 |
| `02_toles_defauts_rares.md` | Inspection des tôles et défauts rares | 2,5 | #21 |
| `03_pompes.md` | Surveillance des pompes | 1,5 | #22 |
| `04_robustesse.md` | Robustesse en conditions dégradées | 0,5 | #23 |
| `05_resultats_limites.md` | Résultats sur le test et limites | 1,5 | #25 |
| `06_cas_echec.md` | Cas d'échec et leur coût | 1 | #24 |
| `07_recommandations.md` | Recommandations | 1 | #26 |
| `08_ligne_ia.md` | Ligne sur l'usage des outils d'IA | 1 ligne | #26 |
| | **Total** | **9,5** | 0,5 page de marge |

## Règles d'écriture

- Écrit par nous, avec nos mots (sujet, « Usage des outils d'IA »).
- La direction n'est pas technique : chaque chiffre dit ce qu'il veut dire pour l'usine (euros, tôles ratées, pannes évitées).
- Uniquement des chiffres qui sortent d'une exécution du pipeline, recopiés depuis `projet/resultats/`.
- Figures dans `projet/rapport/figures/`, appelées avec `![légende](figures/nom.png)`.

## Voir le rapport assemblé

Avec pandoc, depuis `projet/rapport/` :

```
pandoc -s --metadata title="Projet Usine 4.0" 0*.md -o rapport.html
```

Puis ouvrir `rapport.html` dans le navigateur et imprimer en PDF. L'export final (`projet/rapport.pdf`) se fait dans l'issue #27.
