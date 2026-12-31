# Peut-on lancer un essai de réapprovisionnement ?

Release brief – Operations & Decisions Portfolio

**Auteur :** Thom CHHUN (415499), travail individuel   |   **Tag / commit :** `à compléter au moment du rendu`

**Dépôt GitHub :** https://github.com/Blueberry012/Capstone_Thom_Chhun

> **Décision : attendre (HOLD).** Les résultats sont encourageants, mais les deux évaluations de l’enseignant sur données cachées ne sont pas encore revenues. Si elles confirment nos résultats, je recommande un essai limité et supervisé : la prévision aide le responsable à décider, et la politique apprise par Q-learning tourne sans passer de commande.

## 1. Contexte et limites

Un distributeur livre une monture de vue à des opticiens d’Île-de-France. Chaque jour, il doit choisir combien commander. S’il commande trop peu, il perd des ventes ; s’il commande trop, il paie du stockage. Le distributeur est fictif et les données sont synthétiques, fournies par le cours.

Deux outils ont été construits séparément pendant les TD :

- **une prévision de la demande** sur 28 jours, du 4 au 31 décembre 2026 (preuve TS-01) ;
- **une politique de commande** apprise par Q-learning dans un simulateur de stock (preuve RL-01).

**Ces deux outils n’ont jamais été testés ensemble.** La prévision n’est pas utilisée par la politique de commande. Ce rapport les juge donc séparément et ne dit rien de leur performance combinée. Aucun modèle n’a été réentraîné ni modifié pour ce rapport.

## 2. La prévision de la demande (TS-01)

**Méthode.** Le TD1 a retenu une référence simple : prévoir la même demande que le même jour de la semaine précédente. Le TD2 l’a comparée à deux modèles, ETS et SARIMA, à trois dates différentes. À chaque date, le modèle ne connaît que le passé et prévoit les 14 jours suivants. L’erreur (MAE) est l’écart moyen, en unités par jour, entre la prévision et la réalité.

*Tableau 1 – Erreur moyenne (MAE, unités par jour) ; plus c’est bas, mieux c’est*

| Période testée | Référence simple | ETS | SARIMA |
| --- | ---: | ---: | ---: |
| 4 au 17 juin 2026 | 6,14 | 5,07 | **5,04** |
| 3 au 16 août 2026 | 8,79 | 6,04 | **6,01** |
| 2 au 15 octobre 2026 | **6,93** | 7,40 | 7,18 |
| **Moyenne** | 7,29 | 6,17 | **6,08** |

**Résultat.** SARIMA a l’erreur moyenne la plus basse, environ 17 % de moins que la référence simple. Il respecte la règle fixée à l’avance (être à moins de 5 % du meilleur modèle). C’est donc lui qui produit la prévision finale. Son avance sur ETS est toutefois très faible.

**Période d’échec.** En octobre, la référence simple fait mieux que SARIMA. Le modèle n’est donc pas le meilleur à chaque fois.

**Incertitude.** L’intervalle à 80 % a contenu la vraie demande dans 86 % des cas, mais seulement 79 % en octobre. L’intervalle à 95 % l’a contenue dans tous les cas. Ces chiffres reposent sur 42 jours seulement. De plus, l’ajustement de SARIMA n’a pas convergé correctement pour la période d’août.

**Évaluation de l’enseignant sur les 28 jours cachés :** `reçu en attente – résultat à ajouter`

## 3. La politique de commande (RL-01)

**Méthode.** Le TD3 a défini le simulateur et deux politiques de comparaison : commander au hasard, ou suivre une **règle à seuil** (remonter le stock à 2 unités si la demande est faible, à 4 si elle est forte). Le TD4 a entraîné le Q-learning, puis l’a figé. Le TDo2 a comparé les trois politiques sur les mêmes 5 épisodes de 40 jours, jamais vus pendant l’entraînement.

Le **coût** additionne commandes, stockage et ventes manquées. Le **taux de service** est la part de la demande servie ; c’est notre mesure de sécurité, avec un minimum fixé à 98 %.

*Tableau 2 – Résultats moyens sur 5 épisodes publics*

| Politique | Coût moyen | Intervalle à 95 % | Taux de service | Pire épisode (service) |
| --- | ---: | ---: | ---: | ---: |
| Hasard | 75,33 | 57,3 – 93,4 | 88,8 % | 80,8 % |
| Règle à seuil | 39,03 | 35,0 – 43,1 | 98,7 % | 97,5 % |
| Q-learning | 38,22 | 32,5 – 44,0 | 98,5 % | 96,7 % |

**Résultat.** Le Q-learning fait bien mieux que le hasard et respecte la règle fixée à l’avance : service d’au moins 98 % et coût inférieur ou égal à 1,05 fois celui de la règle à seuil (ici 0,98 fois).

**Mais il n’est pas prouvé qu’il soit meilleur que la règle à seuil.** L’écart de coût est de 2 % et les intervalles se chevauchent largement. Sur les épisodes du TD4, il était même légèrement plus cher (42,8 contre 42,5). Il garde aussi un peu moins de stock, donc moins de marge : dans son pire épisode, le service tombe sous 98 %.

**Évaluation de l’enseignant sur les épisodes cachés :** `reçu en attente – résultat à ajouter`

## 4. Décision et solution de repli (OPS-01)

La décision s’appuie sur TS-01 et RL-01, jugés chacun avec ses propres critères.

*Tableau 3 – Règle de décision*

| Décision | Prévision SARIMA | Q-learning |
| --- | --- | --- |
| **Attendre** (aujourd’hui) | Reçu de l’enseignant absent. | Reçu de l’enseignant absent. |
| **Essai limité** | Le reçu confirme que SARIMA reste devant la référence simple. La prévision aide alors le responsable, qui valide chaque commande. | Le reçu donne un service ≥ 98 % et un coût ≤ 1,05 fois celui de la règle à seuil. La politique tourne alors en parallèle, dans le simulateur, sans passer de commande. |
| **Refus** | Le reçu contredit nos résultats, ou un nouvel ajustement ne converge pas. | L’une des deux conditions n’est pas remplie. |

**Solution de repli.** La règle à seuil reste la méthode de commande, avec validation humaine. Elle est simple à expliquer et fait presque jeu égal avec le Q-learning. Ses seuils (2 et 4) ne valent que pour le simulateur : le responsable devra les adapter au vrai volume de ventes. Si SARIMA est retiré, on utilise ETS, puis la référence simple.

**Pourquoi être prudent ?** Dans le simulateur, une vente manquée coûte 3,00, soit autant que 10 jours de stockage d’une unité (0,30 par jour). Une petite baisse du service peut donc effacer le gain obtenu sur le stock.

**Responsable de la décision :** Thom CHHUN, dans le rôle de responsable des approvisionnements.

## 5. Risques, refus et prochaine preuve

**Principaux risques**

- **Peu de preuves :** trois périodes pour la prévision, cinq épisodes et un seul entraînement pour le Q-learning.
- **Demande sous-estimée :** pendant 32 jours de rupture, on n’observe que les ventes réalisées, pas la vraie demande. SARIMA n’utilise pas non plus les promotions ni les fêtes, alors que la prévision porte sur décembre.
- **Simulateur trop simple :** livraison immédiate et stock de 8 unités maximum, alors que l’historique tourne autour de 90 unités par jour.
- **Durée limitée :** la prévision figée s’arrête au 31 décembre 2026. Un essai après cette date demandera une nouvelle prévision, contrôlée de la même façon.

**Ce que je refuse d’affirmer**

- que le Q-learning est meilleur que la règle à seuil ;
- que les deux outils fonctionnent ensemble ou font économiser de l’argent à une vraie entreprise ;
- que le système peut commander seul, ou être utilisé pour d’autres produits.

**Prochaine preuve minimale.** Après les deux reçus, il faudra tester la chaîne complète : la prévision alimente la politique de commande, dans un simulateur réglé sur l’historique des ventes et avec un délai de livraison. La comparaison se fera avec la règle à seuil, sur les mêmes épisodes.

## Traçabilité

Les preuves détaillées sont dans claims_evidence.csv (TS-01, RL-01, OPS-01). Les fichiers figés sont artifacts/final_forecast.csv et artifacts/q_table.npy. Le contrôle rapide du 13 décembre 2026 a réussi pour les deux parties (evidence/quick_replay_receipt.json) ; il relit les erreurs d’ETS et de SARIMA sans les recalculer. Les contributions sont dans CONTRIBUTIONS.csv.
