# Projet : IA de prédiction de matchs de football

## Objectif
Avant chaque journée de matchs, estimer la probabilité de chaque issue
(1X2, plus/moins de 2,5 buts), la comparer aux cotes des bookmakers et
signaler uniquement les paris dont l'avantage estimé (probabilité x cote - 1)
dépasse un seuil. Usage personnel.
Phase actuelle : observation (paris fictifs). Aucun pari réel automatisé.

## Mode observation (depuis le 07/12/2026)
- Plus de développement prévu, sauf l'image de production + le guide VPS (tâche
  séparée) et les pronostics de toutes les issues (rouvert par l'utilisateur le
  09/12/2026 : étape A buts, puis étape B corners, toutes deux faites le
  12/12/2026 ; étape C cartons, ajoutée et faite le 13/12/2026 ; ancrage sur Pinnacle,
  option A validée le 16/12/2026 ; étape D buts de la 1re mi-temps, validée et
  faite le 22/12/2026 ; voir
  « Pronostics de toutes les issues ») ; backtest pinnacle_gap de 5 championnats
  (22/12/2026, voir « Cotes en retard sur Pinnacle »), puis B1, N1, T1 en paris
  fictifs 1X2 (plan validé le 22/12/2026, voir « Périmètre »). Le reste :
  corrections de pannes seulement, après accord.
- Chaque semaine dans /bilan, pour chaque stratégie (modèle, cotes en retard
  sur Pinnacle, recherche Serie B) :
  - « Alertes par marché » (5 marchés) : état de la décision du lundi, paris
    réglés avec CLV de référence / 50, CLV de référence moyen, IC 99,9 % ;
  - persistance de l'écart à + 5 / + 15 min (stratégies Pinnacle) ;
  - CLV de référence (clôture moyenne AvgC football-data, marge retirée), à
    comparer aux -2,99 % du backtest ; autres clôtures pour information ;
  - paris réglés / en attente, bankroll fictive, ROI (bruité, pas un critère) ;
  - « Dernier passage réussi des tâches » : toutes de moins de 24 h (le
    réentraînement : de moins de 7 jours), et aucune alerte de tâche manquée.
- Règle (validée le 07/12/2026, remplace le seuil de 200 paris) : décision
  chaque lundi 6 h 30 ; au moins 50 paris fictifs réglés avec CLV de référence ;
  IC 99,9 % bootstrap par blocs championnat x relevé football-data du CLV
  moyen : borne basse > 0 = « actif », borne haute < 0 = « abandonné »
  (définitif), sinon « en observation ». Un marché actif n'envoie AUCUNE alerte
  avant la commande /activer <marché> de l'utilisateur (alerts.market_gate,
  src/betting/alert_gate.py). Ne pas baisser ces seuils.
- En direct, pas de remise à zéro par saison : les paris fictifs s'accumulent
  depuis betting.paper_start (décision de l'utilisateur, 07/12/2026).

## Périmètre
- Championnats suivis en direct : Premier League (E0), Ligue 1 (F1),
  Bundesliga (D1), Serie A (I1), Liga (SP1). D1/I1/SP1 ajoutés le 04/12/2026.
- Divisions inférieures en base pour la recherche seulement (live: false, aucun
  crédit The Odds API) : E2, E3, D2, SP2, F2 (ajoutées le 04/12/2026, avec I2 et E1,
  suivies en direct depuis, voir ci-dessous).
  settings.live_leagues = championnats live ; les tâches direct (calendrier,
  cotes, règlement, réentraînement) n'utilisent qu'eux. Collecte football-data
  et backtests : tous les championnats.
- Portugal (P1) et Arabie saoudite (SA, en forecasts depuis, voir ci-dessous) ajoutés
  le 07/12/2026, en live_mode minimums : cotes minimum de 7 h seulement (mention « non validée par
  le backtest »), aucun pari fictif, aucune tâche H-1 h / clôture / règlement.
  leagues.<code>.live_mode : full (modèle + Pinnacle + minimums), gap (Pinnacle
  + minimums), minimums. settings.model_leagues / gap_leagues / history_leagues.
  SA absent de football-data (football_data: false) : pas d'historique, noms
  canoniques = The Odds API.
- Arabie saoudite (SA) passée de minimums à forecasts le 01/01/2027 (plan validé par
  l'utilisateur), même mode que la Ligue Conférence : pronostics de buts déduits des
  cotes, un relevé par jour de match (2 crédits, ~22/mois, total attendu ~470 / 500),
  aucun pari fictif, plus de cotes minimum. Ni historique ni résultats : méthode non
  validée, fiabilité non mesurée. Relevé test du 01/01 : Pinnacle présent sur 4
  matchs sur 4, ligne de buts 2,75 à 3,75 (jamais 2,5 : version +ligne attendue le plus
  souvent ; lignes au-delà de 3 peu contrôlées). Ne pas ajouter d'autre championnat
  avec le forfait gratuit sans revoir le budget.
- Ligue Conférence (UECL) ajoutée le 17/12/2026 (option A validée par
  l'utilisateur), live_mode forecasts (settings.forecast_only_leagues) :
  pronostics de buts déduits des seules cotes, aucun pari fictif, aucune alerte
  de pari, pas de cotes minimum. Voir « Pronostics de toutes les issues ».
- Serie B (I2) en live_mode research depuis le 07/12/2026 : règles de
  pinnacle_gap, stratégie séparée gap_research (bankroll, plafonds et marché
  « recherche-1x2 » à part), 1X2 seulement, relevés premier + tardif (pas de
  H - 45 min), pas de cotes minimum, résultats et AvgC par football-data.
  settings.research_leagues / snapshot_leagues / minimums_leagues. Alias
  odds_api des 20 équipes ajoutés à la main depuis /events (07/12/2026). Au
  backtest, I2 reste dans les « divisions inférieures ».
- Championship (E1) en live_mode research depuis le 01/01/2027 (option A validée par
  l'utilisateur), mêmes règles que la Serie B : pronostics de 7 h (buts, mi-temps,
  corners, cartons), paris fictifs gap_research 1X2 comptés dans recherche-1x2 avec I2,
  ~30 crédits/mois (total attendu ~450 / 500). Pas d'ancrage sur Pinnacle, pas de paris
  du modèle (mode full déconseillé : test de compétence -0,50 point). 24 alias odds_api
  ajoutés à la main depuis /events. Modèle sur E1 (2021/22-2024/25, 2 208 matchs) : log
  loss 1X2 1,0437 contre 1,0334 pour le marché avant-match et 1,0725 pour les
  fréquences fixes. Calibration (validation 2023/24-2024/25, 1 104 matchs,
  information) : buts 37/38 issues avec |z| <= 2, mi-temps 16/16, corners 22/23, jaunes
  18/19 (extérieur +0,5 sous-estimé, z +3,1), rouges 3/3 ; total de corners et de
  jaunes pas meilleur que la moyenne du championnat en 2024/25.
- Backtest Pinnacle P1 seul (07/12/2026, mêmes règles et critères,
  `python -m src.backtest.pinnacle_gap --leagues P1`, rapport_P1.txt) : 78 paris,
  CLV +1,45 % [+0,00 ; +2,88], 4/6 saisons, ROI -27,5 % : NON retenu (trop peu
  de paris, IC non > 0). P1 reste en minimums.
- N1 (Pays-Bas), B1 (Belgique), SC0 (Écosse), T1 (Turquie), G1 (Grèce) ajoutés
  le 22/12/2026 pour le backtest pinnacle_gap (voir « Cotes en retard sur
  Pinnacle »). Équipes = orthographe football-data ; 7 clubs déjà listés pour la
  Ligue Conférence ont reçu leur nom football-data. SC0 et G1 : historique
  seulement (live: false). B1, N1, T1 en direct (plan validé le 22/12/2026) :
  live_mode gap + light: true (leagues.<code>.light, settings.light_leagues) =
  paris fictifs pinnacle_gap 1X2 seulement, comptés dans gap-1x2 avec le top 5
  (choix de l'utilisateur), relevés H - 90 min et H - 12 min en 1X2 (1 crédit
  chacun), pas de H - 45 min, pas de pronostics de buts ; cotes minimum de 7 h
  (1X2) seulement si gap-1x2 devient actif et activé. Alias odds_api de B1 et N1
  ajoutés à la main depuis /events (18 + 18) ; T1 sans événement le 22/12 (alias
  à ajouter à sa reprise : la tâche de 7 h signalera les équipes inconnues).
- Rencontres répétées (22/12/2026, migration 0013, src/collect/meetings.py) :
  matches.meeting (1, 2, 3...) dans uq_matches_fixture. Une ligne football-data
  ou un événement The Odds API va à la rencontre de la même paire au coup
  d'envoi le plus proche, à 30 jours au plus (MAX_GAP), sinon devient la
  rencontre suivante ; une seule rencontre non terminée et une seule ligne :
  rattachées quel que soit l'écart (match reporté) ; un événement à venir ne va
  jamais vers une rencontre terminée. Même paire le même jour = ligne en double
  (rejetée). Rechargement : 1 234 rencontres ajoutées (SC0 624, G1 395, B1 215),
  autres championnats 0 ajouté / 0 modifié, 37 paris et matchs des autres
  championnats identiques (empreintes). Ligue Conférence inchangée (matchs
  laissés SCHEDULED : une 2e rencontre réutilise toujours la 1re).
- Historique : au moins 5 saisons complètes.
- Fuseau horaire de référence : Africa/Dakar (UTC+0).

## Stack
Python 3.12, pandas, numpy, scipy, statsmodels, scikit-learn,
SQLAlchemy, SQLite (PostgreSQL plus tard), APScheduler,
python-telegram-bot, Streamlit, pytest, ruff. LightGBM plus tard.

## Structure
config/  data/  src/collect/  src/features/  src/models/  src/betting/
src/backtest/  src/alerts/  jobs/  dashboard/  reports/  tests/

## Règles absolues
1. Aucune fuite de données : toute fonction de calcul reçoit une date
   limite as_of et n'utilise que des données disponibles avant ce moment.
2. Validation chronologique uniquement, jamais de mélange aléatoire des matchs.
3. Ne jamais inventer de données, de cotes ou de résultats. Une donnée
   manquante est signalée ou marquée manquante, jamais devinée.
4. Chaque prédiction est enregistrée avec la version du modèle, la date
   de calcul et les cotes utilisées.
5. Les secrets vont dans .env, jamais dans le code ni dans Git.
6. Respecter les conditions d'utilisation des sources : API plutôt que
   scraping, délai entre les requêtes, cache des réponses.
7. Le code ne passe jamais de pari réel. Il produit des recommandations
   et un journal de paris fictifs.
8. Chaque module a ses tests pytest. ruff passe sans erreur.

## Conventions
- Cotes au format décimal. Probabilités implicites avec retrait
  proportionnel de la marge du bookmaker.
- Noms d'équipes normalisés via la table team_aliases.
- Code et commentaires en anglais, textes visibles par l'utilisateur
  (alertes, tableau de bord) en français.
- Avant un changement important, présenter un plan et attendre ma validation.

## Décisions prises
- Sources : football-data.co.uk (historique + fixtures.csv, cotes de clôture
  depuis 2019/20) et The Odds API (cotes fraîches, clé ODDS_API_KEY, quota
  gratuit 500 requêtes/mois).
- Paramètres non secrets dans config/settings.yaml, chargés par src/config.py.
- Imports depuis la racine : `from src.collect import ...`.
- Docker : PostgreSQL 18 (postgres:18-alpine) dès maintenant, application
  en python:3.12-slim (pas Alpine : pyarrow/LightGBM sans wheels musl).
  Port Windows 5433 (5432 est pris par un autre projet). SQLite reste pour
  les tests rapides ; les tests tournent sur les deux bases.
- Tests et ruff : `docker compose run --rm app pytest` (Python 3.12).
- Tests PostgreSQL uniquement sur la base prediction_test.
- Avancement par étapes validées : 0 socle, 1 données, 2 modèles (marché,
  Elo, Dixon-Coles), 3 backtest glissant, 4 paris fictifs, 5 automatisation.
- Schéma géré par Alembic (migrations/) : tout changement de src/db.py
  passe par une nouvelle migration ; tests/test_migrations.py vérifie
  qu'elle correspond aux modèles.
- odds.source distingue la provenance (football_data, odds_api...).
- Noms d'équipes : config/team_aliases.yaml (nom canonique = orthographe
  football-data pour l'instant). Aucune correspondance approximative.

## Faits vérifiés sur football-data.co.uk (04/12/2026)
- Heures en heure de Londres, y compris pour la Ligue 1 (vérifié sur les
  créneaux). captured_at des cotes avant-match inconnu (« vendredi ou mardi
  après-midi ») : laissé vide.
- Une cote à 0 signifie « absente » : ignorée, jamais corrigée.
- Pinnacle (PS/P) absent de la moitié de 2025/26 et de 2026/27 : la
  référence de marché commune à toutes les saisons est AvgC (clôture moyenne).
- SKB (2026/27) n'est pas documenté dans notes.txt : code gardé tel quel.
- D1, I1, SP1 (vérifié le 04/12/2026) : colonne Time dès 2019/20, heures de
  Londres (créneaux 14:30/17:30/19:30, 14:00/19:45, 13:00/15:15/20:00),
  AvgC 100 %, PSC absent comme pour E0/F1, HST/AST 100 %, 0 ligne rejetée.
- E1, E2, E3, D2, I2, SP2, F2 (vérifié le 04/12/2026) : Time dès 2019/20,
  heures de Londres, AvgC ~100 %, HST/AST 100 %, 0 ligne rejetée ; marge de
  clôture 1X2 5,3-6,8 % (E0 : 4,0 %). Noms canoniques = football-data (ex.
  « Preußen Münster », fichiers lus en UTF-8).
- P1 (vérifié le 07/12/2026) : Time dès 2019/20, AvgC et PS/PSC 100 % jusqu'en
  2024/25 (PS absent en 2026/27), HST/AST 97-99 %, 0 ligne rejetée, 29 équipes.
  Aves (2019/20) et AVS (dès 2024/25) sont deux clubs distincts.
- Tirs cadrés HST/AST sur toutes les saisons (match_stats, migration 0004).
  xG (HxG/AxG) seulement depuis 2026/27 : inutilisables pour entraîner.
- 2017/18 et 2018/19 n'ont pas de colonne Time : non chargées (pas d'heure
  inventée). Historique en base : 2019/20 à aujourd'hui.

## Features et modèles
- Un résultat est réputé connu 3 h après le coup d'envoi
  (features.result_delay_hours). Coupure effective = min(as_of, coup d'envoi).
- build_features / build_features_at (src/features/build.py) : seule porte
  d'entrée des features ; tests/test_features.py contient le test anti-fuite.
- Prédictions de backtest : as_of = coup d'envoi - 24 h, stockées dans
  reports/ (CSV), pas dans la table predictions (réservée au réel).
- Découpage : rodage Elo 2019/20-2020/21 ; entraînement 2021/22-2023/24 ;
  validation 2024/25 ; 2025/26 réservée au test final (--final-test).
- Référence au 04/12/2026 (elo_logit-0.1, 2024/25) : log loss 0,9796
  contre 0,9618 pour la clôture moyenne et 1,0699 pour le naïf.
- Dixon-Coles (src/models/dixon_coles.py) : somme des attaques = 0 ET somme
  des défenses = 0 (sinon non identifiable avec mu). Promus : a priori
  gaussien vers la moyenne des relégués (sd 0,3). Réajusté chaque jour à
  00:00 UTC en backtest.
- dixon_coles-0.2 (04/12/2026) : cible goals_sot = 0,5 x buts + 0,5 x tirs
  cadrés convertis en buts (taux de conversion du championnat, pondéré, calculé
  sur les matchs connus à as_of), rho ajusté sur les vrais scores, xi = 0,003.
  Réglage commun aux 5 championnats par src.backtest.tune_dixon_coles (choix
  sur 2021/22-2023/24, contrôle 2024/25). Les xi par championnat suivaient le
  bruit (moins bons au contrôle) : non retenus. Paramètres par championnat
  possibles via models.dixon_coles.leagues.<code>.
- Référence au 04/12/2026 sur 2024/25 (686 matchs), log loss 1X2 :
  Dixon-Coles 0,9737 ; Elo 0,9796 ; clôture moyenne 0,9618 ; Pinnacle 0,9613.
  Plus/moins 2,5 : Dixon-Coles 0,6815 ; clôture moyenne 0,6737.

## Backtest (src/backtest/, rapport : python -m src.backtest.report)
- Journée = matchs d'un même relevé football-data (mardi ou vendredi 12:00 UTC,
  au moins 1 h avant le coup d'envoi) ; as_of = ce relevé ; réajustement à chaque
  relevé (backtest.refit: snapshot) ou le vendredi seulement (weekly).
- Cotes « avant-match » football-data à la place des cotes d'ouverture (absentes).
  Meilleur prix : bookmakers nommés hors Max, Avg, BFE. CLV contre la clôture
  Pinnacle, sinon moyenne de clôture, marge retirée.
- Plafonds : mises du jour <= 5 %, de la semaine <= 10 % de la bankroll courante
  (pari au plus faible avantage écarté d'abord) ; arrêt définitif à -20 %.
- Calibration logistique (log-probabilités) entraînée sur les saisons précédentes
  (>= 500 prédictions) ; l'isotonique (option) dégradait le 1X2 (marches à 0).
- Test final : saison réservée calculée seulement avec --final-test ; première
  consultation et empreinte des paramètres dans la table final_test_views.
- Résultats au 04/12/2026 (validation 2021/22-2024/25, 2892 matchs, 2025/26 non
  consultée) : Dixon-Coles log loss 1X2 brute 0,9824, retenue (calibrée) 0,9844,
  avant-match 0,9645, clôture 0,9620. Paris mise fixe : 754 paris, ROI +0,5 %,
  CLV moyen -2,98 %. Elo : 215 paris, ROI +1,5 %, CLV -2,44 %. Critères non
  atteints (log loss, CLV) : pas d'argent réel.
- Résultats au 04/12/2026, 5 championnats (2021/22-2024/25, 7156 matchs) :
  log loss 1X2 brute 0,9867 (0.1) -> 0,9841 (0.2), avant-match 0,9689 ;
  OU2,5 0,6825 -> 0,6762, avant-match 0,6701. CLV des paris candidats
  -3,25 % -> -2,99 %. Le ROI « officiel » est faussé par l'arrêt à -20 %
  atteint tôt : juger sur le CLV de tous les candidats.
- Constat clé (04/12/2026) : les paris choisis par le modèle ont le même CLV
  que n'importe quelle sélection de même plage de cotes (1X2 -2,27 % contre
  -2,24 % ; OU -2,93 % contre -2,92 %), corrélation avantage/CLV ~0,02-0,04.
  Le modèle n'apporte pas d'information au-delà du marché.
- Combinaison modèle + marché avant-match (régression logistique, saisons
  précédentes) testée : log loss égale au marché (0,9665 contre 0,9660),
  CLV des paris -2,62 %. Non intégrée.

## Test de compétence (src/backtest/skill.py)
- `python -m src.backtest.skill <predictions.csv>` : par championnat, CLV des
  paris du modèle contre une base « au hasard » de même avance de cote (déciles
  de meilleure cote x probabilité avant-match - 1), IC 95 % par bootstrap sur
  les matchs, corrélation désaccord modèle/marché avant-match -> mouvement
  vers la clôture. Retenu si gain >= +1 point, IC > 0 et corrélation > 0.
- Pourquoi une base appariée sur la cote : l'avantage croît mécaniquement avec
  la cote ; une base naïve (tous les paris) faisait passer un modèle aléatoire.
- Résultats au 04/12/2026 (v0.2, 2022/23-2024/25), aucun championnat retenu :
  top 5 gain total -0,27 point (corrélation -0,01) ; divisions inférieures
  +0,16 (D2 +0,71, E2 +0,52, SP2 +0,78 avec IC > 0 mais sous +1 point ;
  E1 -0,50). Même là, le CLV absolu des paris reste ~-2,5 % : pas de profit.
- Backtest des divisions inférieures : reports/research_lower/ (ne remplace
  pas les tranches utilisées en direct).

## Cotes en retard sur Pinnacle (src/backtest/pinnacle_gap.py, 05/12/2026)
- Sans modèle : probabilité juste = Pinnacle avant-match (marge retirée) ; pari
  chez un bookmaker « mou » (hors PS, Max, Avg, BFE, BF, BFD) si cote x proba
  juste - 1 >= 2 %, cotes 1,30-4,00, un pari par match et marché. CLV contre la
  clôture Pinnacle. Critères fixés avant les résultats : >= 300 paris, CLV > 0
  avec IC 95 % > 0, >= 4 saisons positives sur 6.
- PS et PSC présents ~99 % des matchs 2019/20-2024/25 (top 5).
- Résultat (2019/20-2024/25, top 5) : 536 paris, CLV +3,45 % [+2,83 ; +4,04],
  6/6 saisons, ROI +7,9 % [-5,6 ; +21,1] : RETENU. Contrôles a posteriori
  (ne changent pas le verdict) : retrait « puissance » +3,05 %, Shin +3,28 %,
  sans 1XB +2,75 % (307 paris) ; paris au hasard de même cote -5,3 %.
  Divisions inférieures (information) : 1436 paris, CLV +2,32 %, ROI -2,6 %.
- Paris surtout à cotes 3-4 (environ 1 sur 3 gagne) ; ~70-90 paris/saison
  hors 1XB. Limites : comptes limités par les bookmakers, relevé football-data
  unique (vendredi/mardi), à confirmer en direct par des paris fictifs.
- Rapport : reports/research_pinnacle/rapport.txt (+ CSV des paris).
- CLV de référence AvgC au backtest (ajouté au rapport le 07/12/2026, sans
  changer le verdict) : tous 536 paris +1,62 % ; 1xBet (1X2, 2024/25
  seulement) 234 paris +3,40 % [IC 99,9 % +2,53 ; +4,31] ; autres bookmakers
  1X2 +0,98 % (IC 95 % > 0, IC 99,9 % contient 0), +/-2,5 -2,36 %. Règles
  (+2 %, 1,30-4,00, tous bookmakers mous) fixées avant les résultats sur 6
  saisons ; 1xBet choisi pour le direct après avoir vu 2024/25 : sous-groupe a
  posteriori, optimiste. Divisions inférieures : 1xBet +0,72 % (IC contient 0).
- En direct (05/12/2026) : src/betting/gap.py (règles partagées avec le
  backtest via pick_best ; test de cohérence), réglages live.gap (référence
  pinnacle, bookmaker de l'utilisateur onexbet = 1xBet ; cotes API = 1xBet
  international, d'où la « cote minimum à vérifier » dans l'alerte).
  Paris fictifs strategy = pinnacle_gap (bets.strategy, migration 0006 ;
  unicité par stratégie ; bankroll, plafonds et arrêt séparés du modèle).
  Prédiction enregistrée : model_version pinnacle_gap-0.1, probabilités
  justes Pinnacle, cotes 1xBet. closing_price = clôture de référence AvgC
  (voir « Clôtures et rattrapage »). Passage au réel : >= 100 paris
  fictifs réglés et CLV moyen > 0 (live.gap).
- Critères du backtest pour le tableau de bord :
  reports/backtests/pinnacle_gap_criteria.json (écrit par le backtest).
- Championnats de recherche (22/12/2026, demandé et validé par l'utilisateur ;
  `python -m src.backtest.pinnacle_gap --leagues N1 B1 SC0 T1 G1`,
  reports/research_pinnacle/rapport_B1_G1_N1_SC0_T1.txt). Critères fixés avant
  les résultats : verdict du groupe = critères du top 5 ; par championnat
  (5 testés ensemble, Bonferroni) candidat si l'IC 99 % du CLV Pinnacle est > 0
  (per_league, PER_LEAGUE_LEVEL). Couverture vérifiée : Time dès 2019/20, PS/PSC
  et AvgC 92-100 %, PS absent en 2026/27 comme pour le top 5 ; The Odds API :
  N1, B1, SC0, G1 actifs, T1 inactif le 22/12. Groupe : 540 paris, CLV +2,64 %
  [+1,82 ; +3,46], 6/6 saisons, ROI +7,7 % [-5,0 ; +20,2] : RETENU ; AvgC
  +1,93 % [IC 99,9 % +0,73 ; +3,20] ; 1X2 506 paris +2,83 %, +/-2,5 34 paris
  -0,16 %. Par championnat (IC 99 %, CLV Pinnacle ; AvgC) : B1 141 paris +3,50 %
  [+1,17 ; +5,72], AvgC +3,06 % [+0,93 ; +5,10] CANDIDAT ; T1 184 +2,71 %
  [+0,70 ; +4,65], AvgC +1,76 % [-0,03 ; +3,55] CANDIDAT ; N1 71 +3,09 %
  [+0,13 ; +6,66], AvgC +2,67 % [-0,01 ; +5,96] CANDIDAT ; G1 118 +1,67 %
  [-0,49 ; +3,62] non retenu ; SC0 26 +0,66 % [-2,21 ; +3,08] non retenu (peu
  de matchs gardés à ce moment-là). Le lancement par défaut range ces
  championnats hors direct avec les divisions inférieures (information).
  Confirmation sur les données complètes (rencontres répétées comprises, mêmes
  critères, fixés avant) : groupe 605 paris, CLV +2,86 % [+2,01 ; +3,72], 6/6,
  AvgC +2,11 % ; B1 149 paris +3,53 % [IC 99 % +1,50 ; +5,68], 6/6, AvgC
  +3,08 % [+1,24 ; +4,94] ; N1 et T1 inchangés (candidats) ; G1 157 paris
  +2,47 % [+0,45 ; +4,84] devient candidat (AvgC +1,50 % [-0,33 ; +3,56]) mais
  n'était pas dans le plan validé : resté hors direct ; SC0 44 paris non retenu.
  B1, N1, T1 en direct (voir Périmètre).
- Cotes minimum (06/12/2026) : à 7 h, un message Telegram par championnat
  donne pour chaque issue des matchs des 24 h la cote minimum = (1 + 2 %) /
  probabilité juste Pinnacle (seulement si elle est entre 1,30 et 4,00).
  Comparaison manuelle avec les bookmakers absents de l'API ; rien n'est
  enregistré (live.gap.daily_minimums, minimums_window_hours).
- Linebet (bookmaker principal de l'utilisateur, 06/12/2026) : absent de
  The Odds API. linebet.com bloque les IP néerlandaises (sortie du PC via
  WorldStream NL, page /en/block) : aucune lecture automatique pour l'instant.
  Sans VPN (Sonatel, Dakar), son flux public service-api/LineFeed/Get1x2_VZip
  donne les mêmes cotes que 1xBet dans The Odds API (06/12/2026, 4 matchs,
  1X2 et +/-2,5 identiques à l'arrondi près) : pas de lecteur Linebet construit,
  les alertes 1xBet valent pour Linebet.

## Direct (jobs/, src/collect/fixtures.py)
- Un championnat en échec sur The Odds API est signalé et ignoré ; les autres
  continuent (SourceError seulement si tous échouent).
- Coût : un appel /odds = 2 crédits (1X2 + +/-2,5, 1 région) par championnat,
  quel que soit le nombre de matchs ; /events gratuit.
- Bookmakers The Odds API (10 = 1 région) : pinnacle, onexbet (obligatoires),
  williamhill, paddypower, betfair_sb_uk, winamax_fr, betclic_fr, unibet_fr,
  marathonbet, betfair_ex_eu. betvictor retiré (marges 1X2 15-16 %) ; sport888
  remplacé par betfair_ex_eu le 07/12/2026 (sources.odds_api.exchanges : jamais
  meilleure cote ni moyenne « Marché », pas de contrôle de marge 1X2,
  information seulement ; live_price_exclusions dans src/betting/value.py).
- Répartition des relevés (07/12/2026, quota gratuit 500 crédits/mois, ~370
  prévus ; mesuré : 248 crédits du 1er au 22/12/2026, ~340/mois ; B1, N1, T1
  en 1X2 léger ajoutés le 22/12 : ~27 crédits/mois chacun d'après la Serie B,
  ~420/mois au total) : les cotes sont relevées juste avant le coup d'envoi, là où elles
  bougent le plus (jobs/planning.py, live.snapshots), pour les championnats à
  paris (full/gap) seulement :
  first = H - 90 min avant le 1er match de chaque journée-championnat (un appel
  pour tous ses matchs du jour, paris fictifs du modèle et de pinnacle_gap) ;
  pre_match = H - 45 min par créneau (réserve : seulement si le budget le
  permet) ; late = H - 12 min par créneau (dernier relevé, clôture « en direct »
  car <= 15 min, derniers paris fictifs) ; closing = H - 5 min, marque la
  clôture sans crédit. Chaque appel couvre le championnat du coup d'envoi à la
  fin du jour local. Marchés (live.snapshots, 07/12/2026) : +/-2,5 seulement
  au premier relevé ; H - 45 min et H - 12 min en 1X2 seul (1 crédit) ;
  championnats de recherche en 1X2 seul.
  Relevés de suivi (src/betting/followups.py, table gap_followups, migration
  0008) : après un pari fictif des stratégies Pinnacle, nouveau relevé du
  championnat à + 5 et + 15 min (live.gap.followups), seulement avant le coup
  d'envoi, seulement le(s) marché(s) du pari, sans cache ; jamais de pari créé ;
  prix du même bookmaker et proba juste Pinnacle -> persistance de l'écart
  (/bilan, message de passage en actif, `python -m src.betting.followups`).
  Plafond 6 crédits/jour (app_state followup_credits) + priorité followup
  (followup_min_daily_budget 12), jamais sous min_remaining_requests.
  7 h : calendrier (/events, gratuit) ; cotes seulement si
  les cotes minimum sont actives (marché pinnacle_gap actif), sinon aucun
  crédit (Portugal, Arabie saoudite compris). Plus de /scores
  (live.scores_from_odds_api: false) : règlement par football-data à 6 h (1 à
  4 jours plus tard, alerte de résultat manquant après 120 h) ; pas de tâche
  settle le soir.
- Services compose (profil services) : scheduler, bot, dashboard ;
  `docker compose up -d scheduler bot dashboard`.

## Paris fictifs (src/betting/)
- value.py (marge retirée, avantage, meilleure cote hors Max/Avg/BFE),
  filters.py (seuil, cotes 1,50-2,50 incluses, avantage > 25 % = « à vérifier »
  jamais misé, tranches de calibration, paris simples uniquement, un pari par
  match et marché), staking.py (mise fixe = 1 % de la bankroll initiale ; quart
  de Kelly plafonné à 2 % de la bankroll courante ; plafonds 5 %/jour et
  10 %/semaine ISO ; arrêt définitif à -20 %), paper.py (table bets, PENDING).
- Le backtest (betting_sim.py) utilise exactement ces règles.
- Tranches de calibration : reports/backtests/<modèle>_calibration_bins.json,
  écrit par le rapport (saisons de validation seulement). Tranche utilisable si
  n >= 100 et écart <= min(0,05 ; 2 erreurs-types). Fichier absent ou version de
  modèle différente : aucune recommandation. En backtest, tranches calculées sur
  les saisons antérieures seulement (donc aucun pari la première saison).
- Bankroll fictive = 100 + pnl des paris réglés créés depuis betting.paper_start ;
  pour reprendre après un arrêt, changer volontairement cette date.

## Bot Telegram et tableau de bord (05/12/2026)
- src/alerts/telegram_bot.py : un message par pari misé (format fixé par
  l'utilisateur ; « Marché » = moyenne des bookmakers marge retirée ; mise en %
  de la bankroll fictive courante). /bilan, /pause, /reprise ; handlers limités
  à TELEGRAM_CHAT_ID (autres chats : aucune réponse). Service compose `bot`.
- Pause : table app_state (migration 0005), clé telegram_paused. En pause,
  Notifier.info (paris, bilans) n'est pas envoyé mais reste journalisé ;
  Notifier.alert (pannes) toujours envoyé. Les paris fictifs sont toujours
  enregistrés.
- Envoi Telegram (09/12/2026, connexion du PC vers api.telegram.org instable) :
  3 essais par message (alerts.telegram_retries, 3 s d'écart ; 1 seul essai dans
  la minute qui suit un échec). Échec = file d'attente (app_state
  telegram_outbox, src/alerts/state.py Outbox, 50 messages, 24 h au plus),
  renvoyée « (envoi différé : message du ...) » après le prochain envoi réussi et
  à chaque passage de la surveillance. Un message info en file n'est pas renvoyé
  pendant /pause. Câblé dans jobs/scheduler.py make_context (le bot répond par
  python-telegram-bot, sans cette file). Démarrage du bot (23/12/2026) : 10
  nouveaux essais si Telegram ne répond pas (alerts.telegram_bootstrap_retries,
  bootstrap_retries de run_polling), puis arrêt et relance par Docker.
- src/betting/journal.py : journal et statistiques partagés (/bilan, tableau
  de bord). CLV = cote prise / clôture de référence (AvgC juste) - 1.
- dashboard/app.py (Streamlit, service compose `dashboard`, port 8501 local) ;
  calculs dans src/dashboard/data.py. Calibration backtest : la saison du test
  final n'est jamais lue.
- Critères de passage au réel : backtest.go_live_criteria (dont min_paper_bets
  = 200 paris fictifs réglés) ; critères du backtest écrits dans
  reports/backtests/<modèle>_criteria.json par le rapport et le réentraînement.
- Alertes par marché (07/12/2026, src/betting/alert_gate.py, alerts.market_gate) :
  marché = stratégie (model, pinnacle_gap, gap_research) x marché (1X2, OU25 ;
  recherche : 1X2), codes gap-1x2, gap-ou25, modele-1x2, modele-ou25,
  recherche-1x2. Décision hebdomadaire (tâche decision, lundi 6 h 30, rattrapée
  au démarrage + 2 min et par la surveillance ; table market_decisions, une
  ligne par marché et semaine ISO) : paris réglés avec CLV de référence depuis
  betting.paper_start ; < min_bets = 50 : observation ; sinon IC
  confidence = 99,9 % (bootstrap_samples 20 000, blocs championnat x relevé :
  mardi = coups d'envoi mardi-jeudi, vendredi = vendredi-lundi) : borne basse
  > 0 actif, borne haute < 0 abandonné (définitif). Simulé sur le backtest :
  0,2-0,3 % des saisons activées à tort sous CLV vrai = 0 (1,5-4 % à 99 %).
  Passage d'un état à l'autre : un message (n, CLV moyen, IC, persistance
  + 5 / + 15 min). Un message de pari part seulement si le marché est actif ET
  activé par /activer <code> (app_state alerts_on:<stratégie>:<marché>, effacé
  quand le marché quitte « actif ») ; /desactiver <code> coupe. Sinon : paris
  fictifs proposés et enregistrés comme avant, résumé « N pari(s) fictif(s)
  enregistré(s) sans alerte (alertes non activées : ...) », aucun message de
  pari. /bilan affiche état, n / 50, CLV moyen, IC, paris enregistrés. Direct seulement :
  filters.py et le backtest inchangés. Validé par l'utilisateur (07/12/2026) : les
  cotes en retard sur Pinnacle restent coupées tant que leurs paris fictifs n'ont
  pas fait leurs preuves en direct, malgré le bon backtest. Cotes minimum de 7 h :
  envoyées seulement pour les marchés actifs et activés de pinnacle_gap
  (aucune tant que tout est en observation). État au 07/12/2026 : tous les
  marchés en observation (12 paris fictifs, aucune cote de clôture relevée).
- Clôtures et rattrapage (07/12/2026, src/betting/closing.py, live.closing,
  migration 0007) : une seule clôture de référence pour la règle d'envoi, /bilan
  et le journal, les deux stratégies et tous les marchés = clôture moyenne AvgC
  de football-data, marge retirée (comme le backtest, comparable aux -2,99 %).
  bets.closing_price + bets.closing_source (« football_data:AvgC marge
  retirée »), remplie quand football-data la publie, jamais devinée (sélection
  manquante = pas de référence). Pour information seulement (table bet_closings,
  une ligne par type, avec sa source) : même bookmaker (football_data:<code>C,
  correspondance live.closing.same_bookmaker), Betfair Exchange
  (football_data:BFEC, brute), relevé en direct (odds_api:<bookmaker>, dernier
  prix pris <= 15 min avant le coup d'envoi, captured_at gardé). /bilan : CLV de
  référence, puis « Autres clôtures (information) ». settle_bets ne remplit plus
  closing_price ; fill_closings (idempotent) est appelé par la tâche résultats.
- Tâche résultats = rattrapage (6 h, au démarrage du planificateur + 10 s, et
  par la surveillance si le passage de 6 h a été manqué) : football-data (et
  scores The Odds API des 3 derniers jours seulement si
  live.scores_from_odds_api), clôtures, règlement (résumé « (rattrapage) »).
- Surveillance (jobs/watchdog.py, jobs/planning.py, table job_runs) : chaque
  tâche lancée par guarded() est enregistrée (running, ok, failed). Toutes les
  30 min (live.jobs.watchdog_minutes) et 5 min après le démarrage : une tâche
  prévue (fixe ou de match) sans passage dans les 20 min est notée « missed » une
  seule fois et signalée par une alerte (envoyée même en pause), fenêtre 48 h,
  à partir du premier démarrage (app_state watchdog_since). /bilan affiche le
  dernier passage réussi de chaque tâche. Cause : le PC se met en veille la nuit.
- Sauvegarde de la base (07/12/2026, jobs/backup.py, live.jobs.backup*) : pg_dump
  -Fc chaque jour à 5 h 30, au démarrage si le passage du jour manque, et par la
  surveillance si le passage est manqué ; fichier vérifié (non vide, pg_restore
  --list, données de bets) puis backups/prediction_auto_AAAAMMJJ_HHMMUTC.dump ; les
  7 dernières automatiques gardées, sauvegardes manuelles jamais supprimées ; échec
  = alerte, rien supprimé. backups/ hors Git. Mot de passe via PGPASSWORD. Image
  app : postgresql-client-18 (dépôt apt.postgresql.org). Les tests redirigent
  backups/ vers un dossier temporaire (conftest, autouse). Restauration (arrêter
  d'abord scheduler, bot, dashboard) :
  `docker compose exec -T db sh -c 'pg_restore -U "$POSTGRES_USER" -d
  "$POSTGRES_DB" --clean --if-exists --no-owner' < backups/<fichier>.dump`.
  Restauration testée le 07/12/2026 dans une base temporaire
  prediction_restore_test (createdb, pg_restore --exit-on-error, dropdb) : 12
  tables, mêmes nombres de lignes que la vraie base (seul écart : 1 job_runs
  postérieur à la sauvegarde).
- Docker : ne plus lancer de commande docker compose qui touche au service db
  sans prévenir l'utilisateur ; lancer l'app avec `docker compose run --rm
  --no-deps app ...` (la base recréée le 07/12/2026 à 16:57, sans perte).

## Distribution des scores (src/backtest/score_experiments.py, depuis le 07/12/2026)
- CONSTAT PRINCIPAL (07/12/2026) : sur 2 384 paris candidats du backtest
  Dixon-Coles 0.2 (2022/23 à 2024/25, 5 championnats), le CLV est négatif dans
  tous les groupes, autour de -3 % (-2,99 % [-3,27 ; -2,72] au total). Le modèle
  ne bat pas le marché sur ces championnats.
- Objectif : améliorer la distribution des scores exacts et des totaux de buts
  de Dixon-Coles. Mesures dans src/backtest/score_metrics.py (mesure principale :
  log score du score exact). Challengers dans src/models/scores/.
- Saisons (top 5) : sélection 2021/22-2022/23 (réglages, choix par famille) ;
  validation 2023/24-2024/25 (décision, aucun réglage) ; 2025/26 = test final,
  jamais lu. Rodage 2019/20-2020/21.
- Règles : une modification à la fois ; chaque essai dans reports/experiments.csv ;
  30 essais au maximum. Remplacement de Dixon-Coles seulement si le log score du
  score exact ET la log loss du total de buts s'améliorent sur chacune des deux
  saisons de validation ET si l'IC 95 % (bootstrap apparié par blocs championnat x
  journée) de la différence est entièrement favorable pour les deux. « Prometteur » :
  amélioration sur les deux saisons sans IC entièrement favorable -> ne remplace
  pas, peut tourner en mode fantôme (prédictions enregistrées, jamais utilisées
  pour les paris).
- Sans xG (seulement depuis 2026/27), sans xG hors penalties ni absences (aucune
  source) : le challenger « cible buts + xG » est supprimé ; le lambda enrichi
  utilise les tirs cadrés récents, l'écart Elo et les jours de repos.
- Si un essai dépasse 30 minutes, tous les modèles (référence comprise) passent
  au réajustement hebdomadaire avec démarrage à chaud ; signalé dans le rapport.
- Marché +/-2,5 : aucune recommandation ne part en alerte tant que la règle de
  décision ne l'a pas déclaré actif et que l'utilisateur ne l'a pas activé (les
  paris fictifs continuent). Géré pour tous les marchés par
  src/betting/alert_gate.py (voir « Bot Telegram »).
- Référence (07/12/2026, essais 1-2, réajustement quotidien, ~1 min par essai) :
  Dixon-Coles 0.2, log score exact 2,9145 (sélection) / 2,9164 (validation) ;
  log loss total 1,7124 / 1,7001 ; +/-2,5 modèle 0,6706 contre avant-match 0,6654
  et clôture 0,6618 (validation). 0-0 surestimé (7,2 % prédit, 6,1 % observé,
  z -2,5) ; nuls bien calibrés. Début 2021/22 faussé par les matchs sans public :
  avantage domicile estimé 0,10-0,15 (log) contre 0,25 observé d'août à octobre,
  buts à domicile sous-estimés de 0,09 par match ; corrigé dès novembre.
  Rapport : reports/scores/rapport_scores.html.
- Avantage du terrain sans public : pas de correction (même effet pour tous les
  modèles, validation non touchée) ; la note reste dans le rapport.
- Famille (b) (inflation de la diagonale) supprimée le 07/12/2026 : nuls bien
  calibrés, 0-0 déjà surestimé. Ses 3 essais passent dans la réserve.
- Diagnostics sans essai (sélection, src/backtest/score_diagnostics.py) :
  rho ajusté moyen -0,070 contre -0,039 optimal dans l'échantillon [IC -0,076 ;
  0,001] ; trop négatif en E0, I1, SP1, juste en D1, F1. Un rho corrigé ne règle
  pas les petits scores (0-0 7,37 -> 7,05 %, observé 6,49 % ; 1-0 sous-estimé même
  avec rho = 0) : l'asymétrie 1-0 / 0-1 vient des buts à domicile sous-estimés
  (moyennes lambda), pas de rho. Dispersion conforme à Poisson (total 0,98,
  p = 0,44) sauf I1 (0,90, extérieur 0,84). Corrélation résiduelle domicile /
  extérieur nulle (+0,011 ± 0,032), SP1 seul positif (+0,10).
- 1-0 sous-estimé aussi hors août-octobre 2021 (8,73 % contre 9,90 %, z 2,3) :
  défaut durable, pas l'effet des matchs sans public.
- Famille (d) (src/models/scores/enriched.py, covariables dans log lambda avec
  ridge, calculées par build_features_at à coup d'envoi - 24 h ; forme aux tirs
  cadrés ajoutée à src/features/form.py, sot_windows) : essais 3-7. Écart Elo
  seul retenu en sélection (-0,0009 / -0,0004) ; tirs cadrés récents et repos
  n'ajoutent rien ; ridge 10 moins bon que 1. Validation (essai 7) : score exact
  +0,0010 [-0,0001 ; +0,0022] (moins bon les deux saisons), total -0,00003 :
  NON retenu. Petits scores inchangés (0-0 7,39 %, 1-1 11,73 %).
- rho commun aux 5 championnats (src/models/scores/shared_rho.py, essai 8,
  sélection) : -0,00014 / -0,00008 : abandonné en sélection, effet nul.
- Correction 0-0 / 1-1 séparée (diagnostic dans l'échantillon, sans essai) :
  gain de vraisemblance 0,0006 par match, 1-1 corrigé, 0-0 6,72 %, 0-1 dégradé.
  Option refusée par l'utilisateur (07/12/2026).
- Règle de sélection (fixée le 07/12/2026, essais >= 9, GATE_FROM_TRIAL) : un
  challenger ne passe en validation que s'il améliore le log score exact ET la
  log loss du total de buts sur CHACUNE des deux saisons de sélection. Les essais
  1-8 portent la mention « règle a posteriori » dans le rapport.
- Famille (a), Poisson bivarié (src/models/scores/bivariate.py : moyennes de
  Dixon-Coles 0.2, l3 à la place de rho, ajusté sur les vrais scores, plafonné à
  0,9 x min(lambda)) : essai 9 l3 constant (exact -0,00165 / +0,00034, total
  +0,00114 en 2022/23) et essai 10 l3 selon l'écart de force (exact -0,00113 /
  -0,00004, total +0,00109 en 2022/23) : abandonnés en sélection. l3 = 0 en D1
  et E0 (aucune corrélation positive), 0,04 F1, 0,13 I1 et SP1.
- Diagnostic des buts à domicile (sélection, sans essai, section du rapport) :
  buts à domicile sous-estimés de +0,036 par match et par saison (se 0,031),
  buts à l'extérieur surestimés (-0,03 / -0,06). D1 +0,08, E0 +0,09, F1 +0,04,
  SP1 +0,05, I1 -0,07. Par force Elo de l'équipe à domicile : faible +0,00,
  moyen +0,03, fort +0,08 (E0 fort +0,26, F1 fort +0,19, I1 fort -0,13).
  Avantage du terrain de Dixon-Coles 0.2 : un seul h commun par championnat et
  par réajustement (pas propre à l'équipe).
  Tirs cadrés dans la cible : conversion domicile 31,9 % contre extérieur 31,1 %,
  biais de la cible sur les buts à domicile -0,008 seulement. En revanche les
  équipes fortes convertissent 35,3 % (taux du championnat 31,5 %) : la cible
  sous-évalue leurs buts de 0,11 par match (faibles : +0,04) et elles concèdent
  moins de buts par tir cadré subi (29,4 % contre 33,1 %).
  Explication proposée : le taux de conversion unique du championnat dans
  goals_sot comprime les écarts de force ; les fortes équipes à domicile sont
  sous-estimées, d'où le 1-0 sous-estimé. Piste restante : xG à la place des
  tirs cadrés.
- Famille (f) (src/models/scores/team_conversion.py, paramètre sot_team_shrink
  = k de src/models/dixon_coles.py) : taux de conversion propre à l'équipe qui
  tire = (buts + k x taux du championnat) / (tirs cadrés + k), pondérés dans le
  temps, matchs connus à as_of. Grille k = 100 / 300 / 1000 fixée d'après les
  saisons de rodage (k optimal estimé 190-820). Essais 11-13 : abandonnés en
  sélection, d'autant plus mauvais que k est petit (k = 100 : exact +0,0022
  [+0,0003 ; +0,0041], total +0,0018 [+0,0004 ; +0,0032] ; k = 1000 :
  +0,0002 / +0,0002). Biais par tiers (sans essai) : fort 0,079 -> 0,026
  (k = 100), mais faible 0,002 -> 0,033, ensemble 0,036 -> 0,031 : le biais est
  déplacé, pas corrigé ; le taux d'une équipe est surtout du bruit.
- Paris du backtest contre les équipes fortes à domicile (src/backtest/bet_tiers.py,
  sans essai, 2384 candidats DC 0.2, 2022/23-2024/25, mise fixe 1 unité, résultat
  recalculé du score car « won » n'est rempli que pour les paris misés) : 280
  contre (11,7 % ; extérieur 13, moins de 2,5 267, aucun nul candidat) CLV
  -2,64 % [-3,45 ; -1,79], ROI -1,9 % ; autres -2,89 %, ROI -4,6 % ; pour elles
  (domicile, plus de 2,5) 430, CLV -3,59 %, ROI -12,4 %. Pas de fausse valeur
  visible contre les équipes fortes. Sortie : reports/scores/paris_equipes_fortes.csv.

### Clôture de la phase (07/12/2026) : Dixon-Coles 0.2 reste le modèle
- Fin de la phase de modélisation (décision de l'utilisateur, 07/12/2026) :
  aucun autre challenger pour l'instant.
- 13 essais sur 30. Rapport : reports/scores/rapport_scores.html (conclusions en
  tête), journal reports/experiments.csv.
- Testé et rejeté : (d) covariables dans log lambda (Elo, tirs cadrés récents,
  repos, ridge 10 ; essai 7 en validation non retenu) ; rho commun (abandonné en
  sélection, effet nul) ; (a) Poisson bivarié constant et selon l'écart de force
  (abandonnés en sélection) ; (f) taux de conversion par équipe (3 réglages,
  abandonné en sélection) ; correction 0-0 / 1-1 séparée (refusée sans essai).
- Supprimé sans essai : (b) inflation de la diagonale (nuls bien calibrés) ;
  (e) cible buts + xG (pas de xG historiques). Non testé : (c) dispersion
  (Poisson conforme sauf I1, écart trop faible).
- xG : voir « Tâches en attente ».

## Pronostics de toutes les issues (depuis le 09/12/2026)
- Demande de l'utilisateur : prédire toutes les issues (nul, nombre de buts,
  corners), affichées sur Telegram ET au tableau de bord. Information seulement :
  aucun pari fictif, aucune alerte de pari, rien ne passe par filters.py.
- Étape A (buts, faite le 09/12/2026) : src/models/goal_markets.py définit chaque
  issue comme un événement sur le score final (1X2, double chance, nul 0-0 / nul
  avec buts, exactement 0..5 et 6+ buts, +/-0,5 à 4,5, les deux marquent, buts
  par équipe, clean sheet, écart de 2 buts ou plus...), calculée sur la matrice
  des scores de Dixon-Coles 0.2 (probabilités brutes, non calibrées).
  src/models/forecasts.py : ajustement à as_of = maintenant par championnat live
  avec historique football-data (top 5 + P1 + I2 ; SA impossible), table
  score_forecasts (migration 0009 ; matrice JSON, version, computed_at, kind
  goals | corners). Tâche de 7 h : pronostics des 24 h (live.forecasts) enregistrés
  puis un message par championnat (src/alerts/forecast_messages.py), échec =
  alerte sans bloquer le reste. /pronos : derniers pronostics enregistrés.
  Tableau de bord : page dashboard/pages/1_Pronostics.py. P1 et I2 portent la
  mention « hors backtest du modèle ». À la main :
  `python -m src.models.forecasts [--hours N] [--send]`.
- Fiabilité (src/backtest/goal_markets_check.py, passage E02 de validation,
  2023/24-2024/25, 3 504 matchs, 24 h avant) : reports/scores/calibration_marches.csv.
  Conformes (|z| <= 2) : nul, totaux 1 à 6+, +/-1,5, +/-2,5. Écarts moyens : 0-0
  surestimé (7,2 % prédit, 6,1 % observé), nul avec buts sous-estimé (17,7 % contre
  19,6 %), les deux marquent sous-estimé (53,7 % contre 55,5 %), l'équipe à
  l'extérieur marque plus souvent que prévu (69,8 % contre 71,8 %), victoire à
  domicile par 2 buts ou plus surestimée (23,7 % contre 22,0 %). Le critère « pire
  tranche > 5 points » (tranches de 100 matchs et plus) est bruité : à revoir.
  Aucune cote historique pour ces marchés : rien ne dit qu'ils battent les
  bookmakers.
- Étape B (corners, faite le 12/12/2026) : HC/AC chargés dans match_stats
  (corners_home/away, migration 0010, > 99,9 % des matchs ; 9,4-10,3 corners par
  match ; total plus dispersé que Poisson, corrélation domicile/extérieur
  négative ~-0,25). src/models/corners.py : log lambda = mu + h + att - dfn,
  pondération exp(-xi x jours), a priori N(0 ; 0,2) sur chaque équipe, promus
  vers les relégués (0,3), résultats connus à as_of seulement (anti-fuite testé).
  Loi « split » : total binomiale négative (phi_total) + part du domicile
  bêta-binomiale (split_icc), seule à reproduire dispersion ET corrélation
  négative. Issues : src/models/corner_markets.py (qui a le plus de corners,
  total +/-7,5 à 12,5, par équipe). Réglages models.corners (corners-0.1).
- Backtest des corners (src/backtest/corners_eval.py, protocole fixé le 09/12
  avant tout résultat ; rapports reports/corners/) : sélection 2021/22-2022/23,
  grille {poisson, negbin, split} x xi {0,001 ; 0,002 ; 0,004} : split, xi 0,002
  (log score exact 4,6239 contre 4,7039 pour le meilleur Poisson). Validation
  2023/24-2024/25 contre la moyenne du championnat : exact -0,084 [-0,100 ;
  -0,067], total -0,006 [-0,014 ; +0,001], meilleur les deux saisons : effets
  d'équipe RETENUS. Calibration top 5 : 23/23 issues avec |z| <= 2 (critère
  « pire tranche > 5 points » bruité, comme pour les buts). Information : I2
  23/23 conformes ; P1 11/23 seulement (total surestimé, +9,5 z -3,0) : corners
  du Portugal peu fiables.
- En direct : la tâche de 7 h, /pronos et `python -m src.models.forecasts`
  calculent aussi les corners (score_forecasts kind = corners, rho vide) ; deux
  lignes par match dans le message (corners attendus, +8,5 à +11,5, qui en aura
  le plus). Tableau de bord : section Corners (issues, total) et fiabilité.
  Aucune cote de corners historique : rien ne dit que ces pronostics battent les
  bookmakers. Information seulement, jamais de pari fictif.
- Corners en direct (bilan du 30/12/2026, 113 matchs du 09 au 30/12) : lignes de
  total calibrées (+9,5 : 49 % prédit, 53 % observé), « qui a le plus » meilleur que
  la moyenne du championnat (log loss 0,777 contre 0,860, IC < 0), mais le total
  attendu de chaque match ne porte aucune information (corrélation +0,01 avec le
  total observé ; log loss du total 2,618 contre 2,589 pour la moyenne).
- corners-0.2 testé (demandé et validé par l'utilisateur le 30/12/2026, protocole
  fixé avant tout résultat, src/backtest/corners_total_eval.py,
  reports/corners/total_weight/) : total ramené vers la moyenne du championnat,
  niveau^(1 - w) x total^w, part domicile inchangée (CornersParams.total_weight,
  shrink_total). Sélection : w = 0,5 (exact 4,6168 contre 4,6239 ; total 2,5919
  contre 2,5991). Validation contre corners-0.1 : exact = total (part inchangée)
  -0,0034 [-0,0072 ; +0,0002], meilleur les deux saisons (-0,0019 / -0,0049) mais
  IC non entièrement < 0 : NON retenu, corners-0.1 gardé (total_weight absent des
  réglages). Direct (information) : total 2,618 -> 2,596, moyenne 2,589.
- Étape C (cartons, demandée et validée par l'utilisateur le 13/12/2026, faite le
  13/12) : HY/AY/HR/AR chargés dans match_stats (yellow_*/red_*, migration 0011,
  qui ajoute aussi les types yellows / reds à score_forecasts). Comptage
  football-data (peut différer des règles des bookmakers ; notes.txt non lu :
  football-data a répondu 429). Arbitre absent (seulement E0, et après le match) :
  non utilisé. Jaunes par match 3,6 (E0) à 5,2 (P1), niveaux qui changent d'une
  saison à l'autre (I1 5,1 en 2019/20, 3,2 en 2026/27) ; jaunes domicile /
  extérieur corrélés positivement (+0,12 à +0,24).
  Modèle : src/models/corners.py généralisé (CountModel, colonnes en paramètre ;
  options xi_level = niveau du championnat réestimé avec un oubli rapide, et
  closeness = |écart Elo| / 400 du match calculé par build_features_at ; toutes
  deux désactivées pour corners-0.1). src/models/cards.py : colonnes, issues
  (jaunes : total +/-2,5 à 6,5, par équipe +0,5 à 2,5, qui en prend le plus ;
  rouges : au moins un, par équipe), calcul de l'écart Elo.
- Backtest des cartons (src/backtest/cards_eval.py, protocole fixé le 13/12 avant
  tout résultat ; reports/cards/) : jaunes, sélection : split, xi 0,004 (negbin =
  Poisson, pas de surdispersion par équipe) ; xi_level 0,01 meilleur en moyenne
  mais pas sur chaque saison : non retenu ; match serré RETENU (exact 3,3500 ->
  3,3442). Validation contre la moyenne du championnat : exact -0,038 [-0,048 ;
  -0,027], total -0,023 [-0,031 ; -0,014], les deux saisons : effets d'équipe
  RETENUS (yellows-0.1). Calibration : totaux +/-2,5 à 6,5 conformes sauf +5,5
  (z -2,2) ; « autant de jaunes » sous-estimé (19,9 % prédit, 23,3 % observé,
  z +5,0) et « domicile en prend plus » surestimé (34,8 % contre 32,2 %) : les
  arbitres équilibrent les cartons plus qu'une répartition binomiale (le modèle
  ne sait pas faire une part sous-dispersée) ; extérieur +0,5 / +1,5 un peu
  sous-estimés. I2 13/19 conformes (+6,5 surestimé, z -3,2), P1 18/19.
  Rouges : Poisson, xi 0,002 ; effets d'équipe pas meilleurs en 2023/24 : moyenne
  du championnat seulement (reds-0.1) ; « au moins un rouge » conforme (17,3 %
  prédit, 16,5 % observé) mais pas mieux qu'une fréquence fixe.
- En direct : tâche de 7 h, /pronos, `python -m src.models.forecasts` et tableau
  de bord (section Cartons, fiabilité jaunes et rouges) ; deux lignes par match
  (jaunes attendus, +2,5 à +5,5 ; qui en prend le plus, au moins un rouge).
  Aucune cote de cartons historique. Information seulement.
- Ancrage sur Pinnacle (option A, validée par l'utilisateur le 16/12/2026 après
  un bilan des 39 premiers pronostics en direct : modèle 1,055 contre clôture
  1,074 en log loss 1X2, écart non significatif ; « échecs » = semaine à
  surprises) : src/models/market_anchor.py garde le rho de Dixon-Coles et choisit
  les deux buts attendus qui reproduisent le 1X2 et le +/-2,5 de Pinnacle (marge
  retirée, entropie croisée). Backtest src/backtest/market_anchor_eval.py
  (protocole et règle de compare_runs fixés avant résultat, passages E01/E02
  réutilisés, PS avant-match football-data ; reports/scores/market_anchor/) :
  1X2 + +/-2,5 RETENU (validation : score exact -0,024 [-0,030 ; -0,018], total
  -0,0065 [-0,0105 ; -0,0028], les deux saisons ; log loss 1X2 0,9599 contre
  0,9790) ; 1X2 seul NON retenu (règle de sélection : total pas meilleur), donc
  pas d'ancrage pour la Serie B. Calibration de l'ancré : mêmes écarts de forme
  que Dixon-Coles (nul avec buts, les deux marquent, clean sheet, victoire par 2+).
  En direct (live.forecasts.anchor, top 5) : au premier relevé (H - 90 min),
  anchor_upcoming (src/models/forecasts.py) part du pronostic de 7 h (sinon
  Dixon-Coles recalculé), prix Pinnacle odds_api <= max_price_age_minutes, les
  deux marchés obligatoires, version dixon_coles-0.2+pinnacle-0.1, message
  « Pronostics mis à jour » (jobs/tasks.py send_anchored_forecasts) ; /pronos et
  le tableau de bord prennent le dernier pronostic. Aucun crédit en plus, jamais
  de pari fictif. LIMITE constatée le 16/12 : The Odds API ne donne que la ligne
  principale de Pinnacle, 2,5 dans 21 % des réponses seulement (sinon 3, 3,25,
  2,75, 2,25...). Repli (demandé par l'utilisateur le 16/12, protocole fixé avant
  résultat, `--variants 1x2_avg_ou25,1x2_b365_ou25`, rapport_repli.txt) : 1X2
  Pinnacle + +/-2,5 moyen du marché (C, Avg) ou d'un seul bookmaker (D, B365),
  les deux RETENUS (validation : score exact -0,0247 / -0,0248, total -0,0072 /
  -0,0074, IC < 0, les deux saisons). En direct (ou_fallback) : prix moyen des
  autres bookmakers ayant la ligne 2,5 (hors Pinnacle, Max/Avg/BFE, bourses ;
  en pratique 1xBet et Marathonbet), marge retirée (market_over25), version
  dixon_coles-0.2+pinnacle-0.1+ou_marche. Couverture attendue ~50 % des matchs
  au lieu de ~21 % (cache du 16/12) ; sans aucune ligne 2,5 : autre ligne de Pinnacle
  (voir ci-dessous), sinon Dixon-Coles gardé.
- Toutes les lignes de buts (plan validé le 30/12/2026, any_line) : sans ligne 2,5
  nulle part, l'ancrage lit la ligne principale de Pinnacle (3, 2,75, 2,25...), mises
  remboursées et demi-mises comprises (market_anchor.over_probability). Table
  total_lines (migration 0014), séparée de odds : paris fictifs, clôtures et règles
  Pinnacle ne la lisent jamais. Ordre : Pinnacle 2,5, moyenne du marché 2,5, autre
  ligne Pinnacle (version +ligne, mention « non validé par le backtest » :
  football-data n'a que la ligne 2,5). Couverture attendue ~98 % du top 5 (113 / 115
  matchs du cache) au lieu de 53 % ; aussi pour la Ligue Conférence. Contrôle avant
  mise en service (src/backtest/total_lines_check.py, seuils fixés avant : écart moyen
  <= 1 point, absolu moyen <= 2,5) : P(+2,5) déduite contre marché, 40 matchs, -0,28 et
  1,00 : RETENU (cohérence avec le marché, pas qualité des prédictions ; 2,25 : -1,34
  sur 11 matchs, à surveiller). Qualité mesurée à part dans /fiabilite.
- Panne corrigée le 30/12/2026 : « goals_ht-0.1/...+ou_marche » (51 caractères)
  dépassait score_forecasts.model_version (50) ; aucun pronostic ancré enregistré du
  22 au 30/12 (échecs les 26, 27 et 29). Colonne portée à 100 (migration 0014). SQLite
  n'applique pas les longueurs : test dédié sur PostgreSQL. latest() départage aussi
  deux pronostics de même heure (le dernier enregistré).
- Ligue Conférence (17/12/2026) : absente de football-data, clubs d'une trentaine
  de pays, dont environ un tiers sans historique trouvé ; Dixon-Coles (un ajustement par
  championnat) inapplicable. Pronostics de buts par la même méthode que l'ancrage
  (1X2 Pinnacle + +/-2,5 Pinnacle ou moyen du marché), rho = moyenne des derniers
  rho de Dixon-Coles des 5 championnats (mean_rho) ; versions
  pinnacle-0.1+rho_moyen[+ou_marche]. NON validé par un backtest sur cette
  compétition (aucune cote historique). Un seul relevé par jour de match, H - 90
  min avant le premier coup d'envoi (2 crédits, tâche first) ; pas de relevé
  tardif, clôture ni règlement. Sans les deux marchés : aucun pronostic, signalé.
  Pas de corners ni de cartons. Résultats non collectés (matchs laissés SCHEDULED) :
  fiabilité non mesurée. Si deux clubs se retrouvent dans la même saison avec le
  même club à domicile, la ligne du premier match est réutilisée (uq_matches_fixture).
  Noms des 36 clubs ajoutés à la main depuis /events. Vrai modèle européen
  (option B : une quinzaine de championnats + coupes, niveau commun) : non retenu
  pour l'instant. openfootball : scores 2021/22-2024/25 seulement au 17/12/2026.
  Ligue Europa non ajoutée (même code possible, soccer_uefa_europa_league).

- Étape D (buts de la 1re mi-temps, demandée et validée par l'utilisateur le
  22/12/2026, faite le 22/12) : HTHG/HTAG chargés dans match_stats
  (ht_goals_home/away, migration 0012, qui ajoute aussi le type goals_ht à
  score_forecasts ; sauvegarde backups/prediction_manuel_avant_0012_mi_temps.dump),
  100 % des matchs terminés, 0 incohérent. 44-46 % des buts en 1re mi-temps (top
  5), égalité à la pause 37-45 %. Corners de la 1re mi-temps : AUCUNE donnée
  (football-data ne donne que le total ; TotalCorner / Sportmonks annoncent des
  corners par période, non vérifiés) : non faits, rien d'inventé.
  src/models/half_time.py : méthode share = buts attendus de chaque équipe lus sur
  la matrice du match x part de ses buts marqués en 1re mi-temps dans le
  championnat (pondérée exp(-xi x jours), matchs connus à as_of ; anti-fuite
  testé), puis Poisson indépendants ; méthode count = modèle de comptage de
  src/models/corners.py sur les buts de 1re mi-temps. Issues : résultat et double
  chance à la pause, 0-0, +/-0,5 à 2,5, les deux marquent, chaque équipe marque.
- Backtest (src/backtest/half_time_eval.py, protocole fixé le 22/12 avant tout
  résultat ; reports/half_time/) : sélection 2021/22-2022/23, share (matrices
  Dixon-Coles E01) x xi {0,001 ; 0,002 ; 0,004} contre count (mêmes xi) : share,
  xi 0,001 (log score exact 1re MT 2,0538 contre 2,0659 pour le meilleur count).
  Validation 2023/24-2024/25 contre la moyenne du championnat : exact -0,066
  [-0,077 ; -0,056], total -0,012 [-0,017 ; -0,007], 1N2 à la pause -0,047, les
  deux saisons : RETENU (goals_ht-0.1). Calibration : 16/16 issues |z| <= 2
  (égalité à la pause 40,0 % prédit, 39,9 % observé ; +0,5 but 71,4 % contre
  72,4 %) ; +/-1,5 « écart dans une tranche » (critère bruité, comme ailleurs).
  Information : parts appliquées aux matrices ancrées sur Pinnacle encore
  meilleures (exact -0,009). I2 et P1 non contrôlés (pas de passage Dixon-Coles
  au backtest pour eux).
- En direct (models.goals_ht) : à 7 h, parts du championnat x pronostic de buts
  de Dixon-Coles ; au premier relevé, recalcul sur le pronostic ancré sur Pinnacle
  (un échec ne bloque pas les buts ancrés, il est signalé). Version
  « goals_ht-0.1/<version des buts> ». Ligne « 1re mi-temps : 1 · X · 2 · +0,5 ·
  +1,5 · +2,5 » dans les messages et /pronos ; section « Première mi-temps » et
  fiabilité au tableau de bord. Ligue Conférence : pas d'historique, pas de
  mi-temps. Aucune cote de mi-temps historique : rien ne dit que ces pronostics
  battent les bookmakers. Information seulement, jamais de pari fictif.

- Fiabilité en direct (plan validé le 30/12/2026, règles fixées avant le calcul ;
  src/models/forecast_review.py, live.forecasts.review) : dernier pronostic calculé
  avant le coup d'envoi, par match et par type, contre le résultat (calibration()
  du backtest). Buts : log loss 1X2 et +/-2,5 contre la clôture AvgC (marge
  retirée), et ancré contre Dixon-Coles sur les mêmes matchs. Moins de 100 matchs
  (min_matches) : « trop tôt » ; « à surveiller » si |z| >= 3 (watch_z ; environ 90
  issues examinées chaque semaine). Résultat ou statistique absents : comptés, jamais
  devinés ; Ligue Conférence : non mesurée. Affichage : /fiabilite, page
  dashboard/pages/2_Fiabilite.py, message du lundi après la décision des marchés
  (jobs/tasks.py send_review ; un échec ne bloque pas la décision). À la main :
  `python -m src.models.forecast_review`. Information seulement : aucun réglage
  changé automatiquement, aucun crédit, aucune migration.

## Combinés fictifs à grosse cote (demandés et validés par l'utilisateur le 01/01/2027)
- Étude seulement (src/models/combos.py, live.combos, table combos, migration 0015) :
  séparés de bets (bankroll, CLV et décisions des marchés ne les voient pas), aucun
  crédit. Cotes ESTIMÉES : 1 / (p x 1,05) par match. Championnats : top 5 + E1.
- Deux combinés au plus par jour, cote estimée >= 100, un pari par match, règles fixées
  avant tout résultat : draws = 4 nuls (l'ensemble le plus probable qui atteint 100) ;
  favourites = issues les plus probables entre 45 et 60 %, de la plus probable à la
  moins probable jusqu'à 100 (10 matchs au plus). Pas assez de matchs : rien.
- Message Telegram à 7 h après les pronostics, commande /combines (dernier jour + bilan :
  gagnés contre attendus, à un match près, solde fictif, réussite par match). Résultats
  lus dans matches (football-data, 1 à 4 jours) ; match reporté ou déplacé = annulé.
  À la main : `python -m src.models.combos --day AAAA-MM-JJ [--send]`.
- Chance de passer < 1 % par combiné : juger sur la réussite par match, pas sur les gains.
- Ticket « Confiance » (demandé et validé par l'utilisateur le 01/01/2027, live.combos.confidence,
  kind confidence, migration 0016) : un par jour au plus, cote estimée de 3 à 4 ; par match,
  l'issue de buts la plus probable entre 55 et 65 % (1X2, double chance, +1,5, -3,5,
  +/-2,5, les deux marquent), de la plus probable à la moins probable jusqu'à 3 ; au-delà
  de 4 : rien. Message à part, même tâche, même /combines, bilan séparé.
  Simulation (Dixon-Coles E01 + E02, top 5, 2021/22-2024/25, un ticket par jour, cotes
  estimées) : 134 gagnés sur 482 (27,8 %, prévu 25,5 %), solde -6 % des mises : aucun
  gain prouvé. Plafond de 4 ajouté après une première simulation sans plafond (147 / 543).
  Cote 4 : 16 % de tickets gagnés ; cote 10 : 6,5 % ; issues à 60-80 % : 6 matchs pour
  atteindre 3, 21 %.

## Production sur VPS (plan validé le 30/12/2026)
- compose.prod.yaml complété (bot, tableau de bord, volume backups/) ; versions figées
  dans constraints.txt. Guide : README, « Serveur (VPS) ». Un seul planificateur et un
  seul bot actifs à la fois, PC ou VPS.
- Réentraînement du lundi 3 h jamais passé sur le PC (manqué les 14, 21 et 28/12, veille) :
  tranches de calibration du 05/12. Sur le VPS (1 processeur, 2 Go) : ~2 min, ~515 Mo.

## Tâches en attente
- xG historiques (décision du 07/12/2026) : pas d'achat Sportmonks pour le
  moment ; on laisse les xG de football-data s'accumuler depuis 2026/27 ; on
  revérifiera les conditions d'Understat quand le site reviendra. Understat
  vérifié le 07/12/2026 sans rien télécharger : en maintenance (« We will come
  back soon » sur toutes les pages, robots.txt et /terms compris), ni conditions
  d'utilisation, ni API, ni export lisibles. FBref n'a plus les xG Opta depuis le
  20/01/2026. Ne rien lancer sans validation.
- Historique The Odds API (décision du 07/12/2026, option B) : l'utilisateur
  prend lui-même un forfait payant (20 000 crédits à 30 $ pour un appel test,
  ou 5 M à 119 $ pour un mois ; non remboursable) et met la clé dans .env.
  Ensuite : un appel test (20 crédits, E0 en 2020/21 et 2024/25 : Pinnacle et
  1xBet présents ?), puis plan séparé (collecteur historique avec cache, 2025/26
  exclue, backtest pinnacle_gap à H - 6 h, -3 h, -90, -60, -30, -15 min, mêmes
  règles et critères fixés d'avance). Ne rien payer ni s'inscrire soi-même.
