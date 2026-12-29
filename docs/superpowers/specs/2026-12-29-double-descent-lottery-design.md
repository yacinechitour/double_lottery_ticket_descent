# Double descente et élagage (lottery tickets) : conception

Groupe : Yacine, Yani, Toma, Davy. Durée : 13 jours.

## Intention

Nakkiran et al. (2019) montrent que l'erreur de test atteint un pic au seuil d'interpolation, le moment où le réseau arrive tout juste à avoir ~0 erreur sur un jeu d'entraînement bruité (EMC ≈ n). Ils rendent le réseau plus petit en réduisant sa largeur. Nous le rendons plus petit en l'élaguant, avec la méthode de Frankle & Carbin (2019) : élagage itératif par magnitude et retour aux poids de départ.

Question : quand on élague, le pic d'erreur de test suit-il le nombre de poids (comme pour les réseaux denses), ou le seuil d'interpolation du réseau élagué ?

Suite au retour de la prof :
- Nous ne calculons pas l'EMC. Nous mesurons le seuil d'interpolation, c'est-à-dire le plus petit réseau dont l'erreur d'entraînement finale est ≤ 1 %. Avec n fixé à 10 000, c'est le point où EMC ≈ n.
- La méthode principale est l'élagage avec retour aux poids de départ (le lottery ticket). La réinitialisation aléatoire est un groupe témoin, comme dans Frankle & Carbin.
- Résultats minimaux : 3 figures.

## Objectifs, non-objectifs

- Objectif : figure 1 (double descente dense), figure 2 (erreur le long de l'élagage, ticket contre témoin), figure 3 (les deux chemins superposés, en nombre de poids puis en nombre de poids divisé par le seuil d'interpolation).
- Objectif : dépôt GitHub propre, reproductible en quelques commandes, avec un notebook `results.ipynb` qui montre tout.
- Non-objectif : calculer l'EMC, data augmentation, autres jeux de données, Transformers.
- Anti-objectif : affirmer plus que ce que les courbes montrent.

## Décisions fixées

| Élément | Valeur |
|---|---|
| Données | CIFAR-10, 10 000 images d'entraînement tirées avec `data_seed = 0`, test complet (10 000 images, labels propres) |
| Bruit | 20 % des labels d'entraînement remplacés par une autre classe tirée uniformément, tirage fixé par `data_seed` |
| Data augmentation | aucune (seulement normalisation) |
| Modèle | CNN à 5 couches de Nakkiran : 4 blocs Conv3×3 (padding 1, sans biais) + BatchNorm + ReLU, largeurs [k, 2k, 4k, 8k], MaxPool de taille [1, 2, 2, 8] après chaque bloc, puis Linear(8k, 10) |
| Entraînement | Adam, lr = 1e-3 constant, batch 128, 200 epochs, cross-entropy |
| Largeurs denses | 1, 2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64 |
| Élagage | global sur les poids des Conv et du Linear (pas les biais ni BatchNorm), 20 % des poids restants par tour, 20 tours, départ largeur 64 |
| Retour | aux poids d'initialisation (itération 0) |
| Témoin | mêmes masques, poids réinitialisés avec `reinit_seed = 100 + seed` |
| Graines | graine 0 : tout ; graine 1 : dense + élagage ; témoin : graine 0 seulement |
| Seuil d'interpolation | erreur d'entraînement finale (labels bruités) ≤ 0,01 |

Les valeurs lr et epochs sont à confirmer au jour 4 : si la largeur 64 n'atteint pas ≤ 1 % d'erreur d'entraînement en 200 epochs, passer à 300.

## Approches considérées

1. Reproduction seule : plus sûr, mais peu original (rejeté).
2. Reproduction + élagage avec retour + témoin (choisi) : relie les deux papiers et répond à une question nette.
3. Autre domaine (texte, finance) : trop risqué en 13 jours (rejeté).

## Laissé à l'implémenteur

Le style du code, le nom des variables internes, la mise en page des figures.
