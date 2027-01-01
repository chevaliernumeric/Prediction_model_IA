# Prédiction de matchs de football (E0, F1, D1, I1, SP1 + divisions inférieures)

Outil personnel : probabilités 1X2 et plus/moins de 2,5 buts, comparaison
aux cotes, journal de paris fictifs. Aucun pari réel. Voir CLAUDE.md.

## Démarrage avec Docker (recommandé)

Base PostgreSQL 18 (image Alpine) et application Python 3.12 (image slim).

```powershell
copy .env.example .env        # puis choisir POSTGRES_PASSWORD (lettres et chiffres)
docker compose build app
docker compose up -d db       # base accessible sur Windows : localhost:5433
```

## Base de données

Le schéma est géré par Alembic (dossier migrations/).

```powershell
docker compose run --rm app alembic upgrade head      # créer / mettre à jour le schéma
```

## Collecte historique (football-data.co.uk)

```powershell
docker compose run --rm app python -m src.collect.football_data --leagues E0 F1 D1 I1 SP1
docker compose run --rm app python -m src.collect.football_data --leagues E1 E2 E3 D2 I2 SP2 F2
```

7 saisons complètes (2019/20 à 2025/26) + la saison en cours ; 2019/20 est la
première saison avec les heures de coup d'envoi. Copies brutes dans data/raw/football_data/
(une saison terminée n'est téléchargée qu'une fois). `--offline` : copies locales
uniquement. Relancer la commande ne crée aucun doublon. Un nom d'équipe inconnu
est listé dans le résumé : l'ajouter à la main dans config/team_aliases.yaml.

## Modèle de référence Elo

```powershell
docker compose run --rm app python -m src.backtest.elo_baseline
```

Entraîne sur 2021/22 à 2023/24 (2019/20 et 2020/21 : rodage Elo), prédit 2024/25
avec les données connues 24 h avant chaque match, et compare aux cotes de clôture.
La saison 2025/26 est réservée au test final (`--final-test`). Résultats dans reports/.

## Dixon-Coles

```powershell
docker compose run --rm app python -m src.backtest.dixon_coles_eval
```

Règle xi sur la saison de validation (grille dans config/settings.yaml), puis compare
Dixon-Coles, Elo et cotes de clôture (1X2 et plus/moins 2,5). Résultats dans reports/.

## Réglage de Dixon-Coles par championnat

```powershell
docker compose run --rm app python -m src.backtest.tune_dixon_coles
```

Essaie chaque combinaison de la grille (models.dixon_coles.tuning_grid : cible
buts ou buts + tirs cadrés, poids des tirs cadrés, xi) avec le backtest glissant,
choisit sur 2021/22-2023/24 et affiche le contrôle sur 2024/25 (jamais la saison
du test final). Environ 1 à 2 minutes par calcul ; chaque résultat est ajouté à
reports/dixon_coles_tuning.csv et une relance reprend là où elle s'est arrêtée
(`--restart` pour repartir de zéro).

## Test de compétence (CLV contre le hasard)

```powershell
docker compose run --rm app python -m src.backtest.skill reports/backtests/dixon_coles_2021-08-01_predictions.csv
```

Par championnat : les paris que le modèle choisirait battent-ils la clôture
mieux que des paris au hasard de même avance de cote ? Un championnat n'est
suivi en direct (`live: true` dans config/settings.yaml) que s'il passe ce
test. Les divisions inférieures (E2, E3, D2, SP2, F2) sont en base pour la
recherche, en `live: false` : aucun crédit The Odds API. La Serie B (I2) et la
Championship (E1) sont suivies en mode `research` : pronostics et paris fictifs de
recherche, sans paris du modèle.

## Backtest glissant

```powershell
docker compose run --rm app python -m src.backtest.report --model dixon_coles --from 2021-08-01
```

Prédit chaque journée avec les seuls résultats connus au relevé de cotes (mardi et
vendredi 12:00 UTC), calibre sur les saisons précédentes, simule les paris fictifs
(mise fixe 1 % et quart de Kelly) et écrit `reports/backtest_<modèle>_<date>.html`
avec l'état des critères de passage à l'argent réel ; CSV dans reports/backtests/.
`--model elo` pour le modèle de référence. La dernière saison complète (test final)
n'est calculée qu'avec `--final-test` : la date de première consultation est alors
enregistrée en base et affichée à part. Ne plus rien régler après l'avoir regardée.

## Paris fictifs

`src/betting/` calcule l'avantage (p × cote − 1) à la meilleure cote, applique les
filtres (seuil, cotes 1,50–2,50, tranches de probabilité bien calibrées d'après le
dernier rapport de backtest, avantage > 25 % « à vérifier ») et les mises (fixe ou
quart de Kelly plafonné, limites journalière et hebdomadaire, arrêt à −20 %), puis
enregistre les paris fictifs dans la table bets. Aucun pari réel n'est jamais passé.

## Matchs du jour (direct)

```powershell
docker compose run --rm app python -m jobs.scheduler --run morning   # calendrier, cotes, prédictions, paris fictifs
docker compose run --rm app python -m jobs.scheduler --run settle    # scores du jour et règlement
docker compose run --rm app python -m jobs.scheduler --run retrain   # backtest, tranches, calibrateur live
```

Nécessite ODDS_API_KEY dans .env. Le calendrier (/events) est gratuit ; le
relevé de cotes coûte environ 2 crédits par championnat ayant des matchs. Un
nom d'équipe inconnu de The Odds API est signalé : l'ajouter à la main dans
config/team_aliases.yaml (source odds_api).

## Cotes en retard sur Pinnacle (stratégie principale)

```powershell
docker compose run --rm app python -m src.backtest.pinnacle_gap   # backtest 2019/20-2024/25
```

Sans modèle : quand 1xBet propose une cote au moins 2 % au-dessus du prix
juste de Pinnacle (marge retirée), cotes 1,30-4,00, un pari fictif est
enregistré (stratégie `pinnacle_gap`, bankroll séparée) et une alerte part sur
Telegram avec la cote minimum à vérifier dans l'application 1xBet. Réglages :
`live.gap` dans config/settings.yaml.

## Tâches automatiques

```powershell
docker compose up -d scheduler bot dashboard
```

Le planificateur lance chaque jour (heure de Dakar) les résultats à 6 h, le
relevé du matin à 7 h (calendrier, cotes, paris fictifs des deux stratégies),
les relevés avant-match si le budget de crédits le permet, la clôture des
créneaux ayant un pari en attente, et le réentraînement le lundi à 3 h.

## Bot Telegram

1. Sur Telegram, écrire à @BotFather, commande `/newbot` : il donne le token.
2. Écrire un message à votre bot, puis ouvrir
   `https://api.telegram.org/bot<TOKEN>/getUpdates` : votre identifiant est
   `message.chat.id`.
3. Mettre `TELEGRAM_BOT_TOKEN` et `TELEGRAM_CHAT_ID` dans `.env`, puis :

```powershell
docker compose up -d bot
```

Chaque pari de valeur arrive dans un message (championnat, match, heure de
Dakar, cote, probabilités du modèle et du marché, avantage, mise en % de la
bankroll fictive). Commandes : `/combines` (combinés fictifs à grosse cote et ticket Confiance), `/bilan` (ROI, CLV, bankroll fictive, par stratégie),
`/fiabilite` (pronostics enregistrés comparés aux résultats réels), `/pause`
(plus de messages de paris ni de bilans ; les paris fictifs restent enregistrés
et les alertes de panne arrivent toujours), `/reprise`. Le bot ne répond qu'à
`TELEGRAM_CHAT_ID`.

## Tableau de bord

```powershell
docker compose up -d dashboard     # puis http://localhost:8501
```

Bankroll fictive, journal des paris (filtres championnat, marché, période), CLV
moyen par semaine, courbe de calibration (direct ou backtest de validation,
jamais la saison du test final) et critères de passage à l'argent réel en vert
ou rouge : au moins 200 paris fictifs réglés, CLV et ROI fictifs positifs, plus
les critères du dernier backtest (`reports/backtests/<modèle>_criteria.json`,
écrit par `python -m src.backtest.report` et le réentraînement du lundi).

## Vérifications

```powershell
docker compose run --rm app pytest              # SQLite + PostgreSQL
docker compose run --rm app ruff check .
docker compose run --rm app ruff format --check .
```

Le code est monté dans le conteneur : pas besoin de reconstruire l'image après
une modification, seulement après un changement de dépendances (pyproject.toml).

Les tests PostgreSQL utilisent la base séparée `prediction_test`, jamais la
base principale. Hors Docker (`pytest` sous Windows), ils sont ignorés.

## Serveur (VPS)

Code dans `/opt/prediction`, commande `pred` = `docker compose` avec `compose.yaml` et
`compose.prod.yaml`. Base jamais exposée ; tableau de bord en local seulement.

**Un seul planificateur et un seul bot à la fois** : ne jamais les démarrer sur le PC tant
qu'ils tournent sur le VPS (crédits The Odds API en double, conflit Telegram).

```bash
pred --profile services up -d scheduler bot dashboard   # démarrer
pred --profile services stop scheduler bot dashboard    # arrêter
pred logs --tail 50 scheduler                           # journaux
pred --profile tools run --rm --no-deps app alembic current
```

Tableau de bord depuis le PC : `ssh -L 8502:127.0.0.1:8501 root@<adresse>`, puis
http://localhost:8502.

Mise à jour : sauvegarde, `git pull --ff-only`, `pred --profile services build scheduler`,
`alembic upgrade head` si une migration est nouvelle, puis la commande de démarrage. Les
bibliothèques sont figées dans `constraints.txt`.

`data`, `logs`, `reports` et `backups` doivent appartenir à l'utilisateur 1000. Les
sauvegardes de 5 h 30 restent sur le VPS : en garder une copie ailleurs.

## Arrêter

```powershell
docker compose down           # garde les données (volume pgdata)
docker compose down -v        # SUPPRIME aussi les données de la base
```
