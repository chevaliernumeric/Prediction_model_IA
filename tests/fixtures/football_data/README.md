# Fixtures football-data.co.uk

Petits extraits pour les tests, sans accès réseau.

## E0_2021_sample.csv (en-tête réel de la saison 2020/21)
- Lignes 2 à 4 : vrais matchs, copiés tels quels (Fulham-Arsenal 12/09/2020,
  Crystal Palace-Southampton 12/09/2020, Burnley-Everton 05/12/2020).
- Lignes 5 à 9 : **FICTIVES**, construites à partir d'un vrai match modifié,
  pour tester les rejets :
  - 5 : équipe inconnue (« Equipe Fictive ») ;
  - 6 : heure manquante ;
  - 7 : cotes invalides (B365H = 0, B365CH = « abc ») et PSH vide ;
  - 8 : doublon de la ligne 2 ;
  - 9 : score incomplet.

## F1_2627_sample.csv (en-tête réel de la saison 2026/27 : xG, Paddy Power, SKB, pas de Pinnacle)
- Lignes 2 et 3 : vrais matchs (Marseille-Strasbourg 21/08/2026,
  Strasbourg-Auxerre 01/11/2026).

Régénérer : extraire de nouvelles lignes de data/raw/football_data/.
